r"""IMEX-CNAB finite-difference solver for European and American options under Kou and Kou-SEJ.

Coordinates: :math:`x=\ln S`, :math:`\tau = T-t`, :math:`u(x,\tau) = V(e^x, T-\tau)`.  PIDE
:math:`u_\tau = \mathcal L u = \mathcal D u + \mathcal J u` with

.. math::

    \mathcal D u = \tfrac12\sigma^2u_{xx} + (r-q-\lambda\kappa-\tfrac12\sigma^2)u_x - (r+\lambda)u,\qquad
    \mathcal J u = \lambda\int_{\mathbb R} u(x+y)f_Y(y)\,dy \quad(\text{a correlation}).

Grid
    :math:`x_i = x_c + (i-M/2)\Delta x`, :math:`i=0,\dots,M`, half-width
    :math:`L = 6\sigma\sqrt T + 4/\min(\eta_1,\eta_2)\,[\lambda>0] + 6/\min(\eta_{1,E},\eta_{2,E})\,[\text{announcement}]`.
    If :math:`x_c\ne\ln K` the payoff kink is put on a node: when :math:`\ln K` lies less than one step from
    :math:`x_c` the center moves to :math:`\ln K`; otherwise the step is rescaled to
    :math:`|\ln K - x_c|/m` with :math:`m` the nearest integer to :math:`|\ln K - x_c|/\Delta x`, which changes
    :math:`\Delta x` and :math:`L` by a factor between 0.75 and 1.5.

Space
    second-order central differences for :math:`\mathcal D` (tridiagonal); the jump integral uses the exact
    integrals of :math:`f_Y` against the hat (P1) basis functions ("hat weights", Toivanen 2008)

    .. math:: w_k = \int_{\mathbb R}\Lambda\!\left(\frac{y-k\Delta x}{\Delta x}\right) f_Y(y)\,dy,\qquad
              (\mathcal J u)_i \approx \lambda\sum_j w_{j-i}u_j + \text{analytic tails},

    which conserve mass exactly for every :math:`\Delta x` (the trapezoid alternative has relative mass error
    :math:`\approx(\eta\Delta x)^2/12`, which acts as a spurious growth rate).  Outside the grid :math:`u` is
    replaced by its asymptote (put: :math:`Ke^{-r\tau}-Se^{-q\tau}` or :math:`K-S` for the American put when
    larger; call: :math:`Se^{-q\tau}-Ke^{-r\tau}`) and the remaining integral is evaluated in closed form.
    The on-grid correlation is evaluated densely, by FFT (reversed kernel, zero padding to
    :math:`n_{\mathrm{fft}} \ge 3M+1`), or by Toivanen's :math:`O(M)` recursion (two IIR filters).

Time
    CNAB: Crank-Nicolson for :math:`\mathcal D`, second-order Adams-Bashforth for :math:`\mathcal J`,

    .. math:: (I - \tfrac{\Delta\tau}{2}D)\mathbf V^{n+1} = (I + \tfrac{\Delta\tau}{2}D)\mathbf V^{n}
              + \Delta\tau(\tfrac32 J\mathbf V^{n} - \tfrac12 J\mathbf V^{n-1}),

    started with Rannacher IMEX-Euler half steps :math:`(I-\tfrac{\Delta\tau}{2}D)\mathbf V^{n+1/2} =
    \mathbf V^n + \tfrac{\Delta\tau}{2}J\mathbf V^n`.  The explicit jump treatment is stable for
    :math:`\lambda\Delta\tau\le 1` for every jump symbol in the closed unit disc and every real nonnegative implicit
    symbol (Schur-Cohn on the scalar amplification polynomial); whether it is stable beyond depends on the parameters
    and the grid (``cnab_stability_scan_kernel``).

American constraint
    Ikonen-Toivanen operator splitting (default, one tridiagonal solve per step)

    .. math:: (I-\tfrac{\Delta\tau}{2}D)\tilde{\mathbf V}^{n+1} = \mathbf{rhs}^n + \Delta\tau\,\boldsymbol\mu^n,\quad
              \mathbf V^{n+1} = \max(\tilde{\mathbf V}^{n+1} - \Delta\tau\,\boldsymbol\mu^n, \varphi),\quad
              \boldsymbol\mu^{n+1} = \max(\boldsymbol\mu^n + (\mathbf V^{n+1}-\tilde{\mathbf V}^{n+1})/\Delta\tau, 0),

    Brennan-Schwartz (exact for a connected exercise region, i.e. the vanilla put; the call is handled by
    mirroring), or PSOR with a max-norm stopping test.

Scheduled announcement
    at :math:`\tau_E = T - t_E` the jump condition :math:`u(x,\tau_E^+) = \int u(x+z-\kappa_E,\tau_E^-)f_E(z)\,dz`
    is applied once as a dense (or FFT) hat-weight quadrature of the shifted density :math:`f_E(\cdot+\kappa_E)`
    plus analytic tails, followed by :math:`\max(\cdot,\varphi)` for American options; the CNAB history and the
    Ikonen-Toivanen multiplier are reset and the second leg restarts with Rannacher half steps.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.signal import lfilter

from .model import Kou, KouSEJ, ScheduledJump, normalize_kind

__all__ = ["Option", "Grid", "FDResult", "IMEXCNABSolver", "JumpOperator", "AnnouncementOperator",
           "price_fd", "hat_weights", "trapezoid_weights", "psor_lcp", "brennan_schwartz_lcp",
           "greeks_on_grid", "richardson", "observed_orders", "cnab_stability_scan",
           "cnab_stability_scan_kernel", "LCP_METHODS", "JUMP_METHODS", "QUADRATURES"]

LCP_METHODS = ("it", "bs", "psor")
JUMP_METHODS = ("dense", "fft", "recursion")
QUADRATURES = ("hat", "trap")
SCHEME_VARIANTS = ("correct", "rhs_wrong_sign", "time_reversed")


# =============================================================================
# Problem description
# =============================================================================
@dataclass(frozen=True)
class Option:
    """Vanilla option: strike ``K``, maturity ``T`` (same time unit as the model), ``kind`` put/call."""

    K: float
    T: float
    kind: str = "put"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", normalize_kind(self.kind))
        if not (self.K > 0.0):
            raise ValueError("Option: K must be positive")
        if not (self.T > 0.0):
            raise ValueError("Option: T must be positive")

    @property
    def is_put(self) -> bool:
        """True for a put, False for a call."""
        return self.kind == "put"

    def payoff(self, S):
        """Exercise value :math:`(K-S)^+` (put) or :math:`(S-K)^+` (call), elementwise, as an ndarray."""
        S = np.asarray(S, dtype=float)
        return np.maximum(self.K - S, 0.0) if self.is_put else np.maximum(S - self.K, 0.0)


@dataclass(frozen=True)
class Grid:
    r"""Uniform log-price grid with ``M`` intervals (even) and ``N`` time steps.

    ``L`` is the half-width (default: the rule in the module docstring), ``x_center`` the center
    (default :math:`\ln K`); with ``fit_strike`` the kink :math:`\ln K` is put on a node: the center moves to
    :math:`\ln K` when that is less than one step away, otherwise the step is rescaled (by a factor between
    0.75 and 1.5) so that :math:`\ln K` is a node.  The solution can be evaluated (``FDResult.price``) only
    inside the grid, :math:`S\in[e^{x_0}, e^{x_M}]`.
    """

    M: int
    N: int
    L: Optional[float] = None
    x_center: Optional[float] = None
    fit_strike: bool = True

    def __post_init__(self) -> None:
        if self.M % 2 != 0 or self.M < 4:
            raise ValueError("Grid: use an even number of intervals M >= 4 so that the center is a node")
        if self.N < 1:
            raise ValueError("Grid: N must be >= 1")


# =============================================================================
# Quadrature weights for the correlation integral
# =============================================================================
def hat_weights(Phi0, Phi1, dx: float, lags, shift: float = 0.0):
    r"""Exact hat-function weights for the kernel :math:`f(\cdot + s)` with partial moments ``Phi0``/``Phi1``.

    For lag :math:`k` (:math:`y=k\Delta x`) the weight is :math:`\int \Lambda((u-y)/\Delta x) f(u+s)\,du`, split
    into the left half :math:`[y-\Delta x, y]` and the right half :math:`[y,y+\Delta x]`:

    .. math:: w^{\mathrm L}_k = \frac{G_1(y-\Delta x,y) - (y-\Delta x)G_0(y-\Delta x,y)}{\Delta x},\qquad
              w^{\mathrm R}_k = \frac{(y+\Delta x)G_0(y,y+\Delta x) - G_1(y,y+\Delta x)}{\Delta x},

    with :math:`G_0(a,b)=\int_a^b f(u+s)\,du` and :math:`G_1(a,b)=\int_a^b u f(u+s)\,du`.
    Returns ``(full, left, right)``.
    """
    y = np.asarray(lags, dtype=float) * dx
    ym, yp = y - dx, y + dx

    def G0(a, b):
        return Phi0(b + shift) - Phi0(a + shift)

    def G1(a, b):
        return (Phi1(b + shift) - Phi1(a + shift)) - shift * G0(a, b)

    G0a, G1a = G0(ym, y), G1(ym, y)
    G0b, G1b = G0(y, yp), G1(y, yp)
    left = (G1a - ym * G0a) / dx
    right = (yp * G0b - G1b) / dx
    return left + right, left, right


def trapezoid_weights(model: Kou, dx: float, lags):
    r"""Piecewise-trapezoid weights :math:`w_k = \Delta x\,f_Y(k\Delta x)`, :math:`w_0 = \Delta x(f(0^+)+f(0^-))/2`."""
    lags = np.asarray(lags)
    y = lags * dx
    w = dx * model.pdf(y)
    w = np.where(lags == 0, 0.5 * dx * (model.p * model.eta1 + (1 - model.p) * model.eta2), w)
    return w, 0.5 * w, 0.5 * w


# =============================================================================
# Jump operator  J V = lambda * int V(x + y) f_Y(y) dy  (on-grid part + analytic tails)
# =============================================================================
class JumpOperator:
    """Discrete :math:`\\mathcal J` on a uniform grid with dense / FFT / recursion evaluation and analytic tails."""

    def __init__(self, model: Kou, x: np.ndarray, dx: float, option: Option, american: bool,
                 quadrature: str = "hat", method: str = "dense") -> None:
        if quadrature not in QUADRATURES:
            raise ValueError(f"quadrature must be one of {QUADRATURES}")
        if method not in JUMP_METHODS:
            raise ValueError(f"jump method must be one of {JUMP_METHODS}")
        self.m, self.x, self.option, self.american = model, np.asarray(x, dtype=float), option, american
        self.quadrature, self.method = quadrature, method
        self.M = len(x) - 1
        self.dx = float(dx)           # the exact grid step (x[1] - x[0] differs from it by rounding)
        self.S = np.exp(self.x)
        self.K = option.K
        self._build()

    def _weights(self, lags):
        if self.quadrature == "trap":
            return trapezoid_weights(self.m, self.dx, lags)
        return hat_weights(self.m.Phi0, self.m.Phi1, self.dx, lags)

    def _build(self) -> None:
        m, M, lam = self.m, self.M, self.m.lam
        i = np.arange(M + 1)
        W, _, _ = self._weights(np.arange(-M, M + 1))
        _, _, e0 = self._weights(-i)          # column j = 0 : right half of the hat / half trapezoid
        _, eM, _ = self._weights(M - i)       # column j = M : left half
        self.W, self.edge0, self.edgeM = lam * W, lam * e0, lam * eM
        if self.method == "dense":
            idx = (i[None, :] - i[:, None]) + M
            J = self.W[idx]
            J[:, 0] = self.edge0
            J[:, M] = self.edgeM
            self.J = J
        elif self.method == "fft":
            self.nfft = 1 << int(math.ceil(math.log2(3 * M + 1)))
            self.FW = np.fft.rfft(self.W[::-1], self.nfft)
            self.corr0 = self.edge0 - self.W[M - i]
            self.corrM = self.edgeM - self.W[2 * M - i]
        else:
            # Toivanen (2008) O(M) recursion: for both quadratures the weight at lag k is exactly
            # geometric for k >= 1 (A1 rho1^k) and k <= -1 (A2 rho2^|k|) because the kernel is a pure
            # exponential on each side of 0; only lag 0 and the two edge columns are special.
            self.rho1, self.rho2 = math.exp(-m.eta1 * self.dx), math.exp(-m.eta2 * self.dx)
            W1, l1, _ = self._weights(np.array([1]))
            Wm1, _, rm1 = self._weights(np.array([-1]))
            W0, l0, r0 = self._weights(np.array([0]))
            self.A1, self.A2 = lam * float(W1[0]) / self.rho1, lam * float(Wm1[0]) / self.rho2
            self.e_rec = np.ones(M + 1)
            self.e_rec[0] = float(rm1[0] / Wm1[0])     # column 0 carries only the right half of its hat
            self.e_rec[-1] = float(l1[0] / W1[0])      # column M only the left half
            self.diag_rec = np.full(M + 1, lam * float(W0[0]))
            self.diag_rec[0], self.diag_rec[-1] = lam * float(r0[0]), lam * float(l0[0])
        # analytic tails (V replaced by its asymptote A - B S outside the grid)
        cp, cm = m.p * m.eta1, (1 - m.p) * m.eta2
        a_lo = self.x[0] - self.x          # <= 0
        a_hi = self.x[-1] - self.x         # >= 0
        self.tail_lo_A = lam * cm * np.exp(m.eta2 * a_lo) / m.eta2
        self.tail_lo_B = lam * cm * math.exp(self.x[0]) * np.exp(m.eta2 * a_lo) / (m.eta2 + 1.0)
        self.tail_hi_B = lam * cp * math.exp(self.x[-1]) * np.exp(-m.eta1 * a_hi) / (m.eta1 - 1.0)
        self.tail_hi_A = lam * cp * np.exp(-m.eta1 * a_hi) / m.eta1
        self.tail_const = lam * (cm * np.exp(m.eta2 * a_lo) / m.eta2 + cp * np.exp(-m.eta1 * a_hi) / m.eta1)

    def tail(self, tau: float):
        r""":math:`\lambda\int_{\text{outside grid}} u_{\mathrm{asym}}(x_i+y)f_Y(y)\,dy` at time-to-maturity ``tau``."""
        m, K = self.m, self.K
        A_e, B_e = K * math.exp(-m.r * tau), math.exp(-m.q * tau)
        if self.option.is_put:
            A, B = A_e, B_e
            if self.american and (K - self.S[0]) > (A_e - B_e * self.S[0]):
                A, B = K, 1.0
            return A * self.tail_lo_A - B * self.tail_lo_B
        A, B = A_e, B_e
        if self.american and (self.S[-1] - K) > (B_e * self.S[-1] - A_e):
            A, B = K, 1.0
        return B * self.tail_hi_B - A * self.tail_hi_A

    def matvec(self, V: np.ndarray) -> np.ndarray:
        r"""On-grid part :math:`\lambda\sum_j w_{j-i}V_j`."""
        M = self.M
        if self.method == "dense":
            return self.J @ V
        if self.method == "fft":
            full = np.fft.irfft(np.fft.rfft(V, self.nfft) * self.FW, self.nfft)
            return full[M:2 * M + 1] + self.corr0 * V[0] + self.corrM * V[M]
        hV = self.e_rec * V
        U = lfilter([0.0, self.rho1], [1.0, -self.rho1], hV[::-1])[::-1]   # sum_{j>i} hV_j rho1^(j-i)
        Lw = lfilter([0.0, self.rho2], [1.0, -self.rho2], hV)              # sum_{j<i} hV_j rho2^(i-j)
        return self.A1 * U + self.A2 * Lw + self.diag_rec * V

    def apply(self, V: np.ndarray, tau: float) -> np.ndarray:
        r""":math:`(\mathcal J V)_i` at time-to-maturity ``tau``: the on-grid part plus the analytic tails."""
        return self.matvec(V) + self.tail(tau)

    def mass_check(self) -> float:
        r""":math:`\max_i|(J\mathbf 1)_i + \text{tails} - \lambda|` (constant extension); exactly 0 for hat weights."""
        tot = self.matvec(np.ones(self.M + 1)) + self.tail_const
        return float(np.max(np.abs(tot - self.m.lam)))

    def orientation_check(self) -> Tuple[float, float, float]:
        r"""Return ``(got, correct, reflected)`` with ``got`` :math:`=(Je^x)_{M/2}/(\lambda e^{x_{M/2}})`.

        The correlation gives :math:`\mathbb E[e^Y] = 1+\kappa`; a reflected (convolution) kernel would give
        :math:`\mathbb E[e^{-Y}] = p\eta_1/(\eta_1+1) + (1-p)\eta_2/(\eta_2-1)`.
        """
        m = self.m
        ex = np.exp(self.x)
        jv = self.matvec(ex) + self.tail_lo_B + self.tail_hi_B
        got = float(jv[self.M // 2] / (m.lam * ex[self.M // 2]))
        refl = m.p * m.eta1 / (m.eta1 + 1) + (1 - m.p) * m.eta2 / (m.eta2 - 1) if m.eta2 != 1.0 else math.inf
        return got, 1.0 + m.kappa, refl


# =============================================================================
# Announcement (jump-condition) operator  (P V)(x) = int V(x + z - kappa_E) f_E(z) dz
# =============================================================================
class AnnouncementOperator:
    r"""Hat-weight quadrature of the shifted density :math:`f_E(u+\kappa_E)` plus analytic tails.

    ``(P V)_i ~ int I_h[V](x_i + u) f_E(u + kappa_E) du + tails``, with ``I_h`` the P1 interpolant.  The
    shift is applied inside the weights (exact), not as a grid-snapped translation.  Edge columns carry only
    the half hat inside the grid; outside, the option's asymptote is used.
    """

    def __init__(self, x: np.ndarray, jump: ScheduledJump, option: Option, american: bool, r: float, q: float,
                 compensated: bool = True, method: str = "dense") -> None:
        if method not in ("dense", "fft"):
            raise ValueError("AnnouncementOperator: method must be 'dense' or 'fft'")
        self.x = np.asarray(x, dtype=float)
        self.M = len(x) - 1
        self.dx = float(x[1] - x[0])  # grid-difference step, as in the reference implementation
        self.jump, self.option, self.american, self.r, self.q = jump, option, american, r, q
        self.K = option.K
        self.method = method
        self.kE = jump.kappa_E if compensated else 0.0
        kE, M = self.kE, self.M
        i = np.arange(M + 1)
        W, _, _ = hat_weights(jump.Phi0, jump.Phi1, self.dx, np.arange(-M, M + 1), shift=kE)
        _, _, e0 = hat_weights(jump.Phi0, jump.Phi1, self.dx, -i, shift=kE)
        _, eM, _ = hat_weights(jump.Phi0, jump.Phi1, self.dx, M - i, shift=kE)
        self.W, self.edge0, self.edgeM = W, e0, eM
        if method == "dense":
            idx = (i[None, :] - i[:, None]) + M
            P = W[idx]
            P[:, 0] = e0
            P[:, M] = eM
            self.P = P
        else:
            self.nfft = 1 << int(math.ceil(math.log2(3 * M + 1)))
            self.FW = np.fft.rfft(W[::-1], self.nfft)
            self.corr0 = e0 - W[M - i]
            self.corrM = eM - W[2 * M - i]
        a_lo = self.x[0] - self.x          # <= 0
        a_hi = self.x[-1] - self.x         # >= 0
        ex = np.exp(self.x)
        self.tail_lo_A = jump.cdf(a_lo + kE)                                        # int_{u<a_lo} ft
        self.tail_lo_B = ex * math.exp(-kE) * jump.Eexp_below(a_lo + kE)            # e^{x_i} int_{u<a_lo} e^u ft
        self.tail_hi_A = 1.0 - jump.cdf(a_hi + kE)
        self.tail_hi_B = ex * math.exp(-kE) * (jump.E_expZ - jump.Eexp_below(a_hi + kE))

    def matvec(self, V: np.ndarray) -> np.ndarray:
        r"""On-grid part of the jump condition, :math:`\sum_j P_{ij}V_j` (dense matrix or FFT correlation)."""
        if self.method == "dense":
            return self.P @ V
        M = self.M
        full = np.fft.irfft(np.fft.rfft(V, self.nfft) * self.FW, self.nfft)
        return full[M:2 * M + 1] + self.corr0 * V[0] + self.corrM * V[M]

    def tail(self, tau: float):
        """Contribution of the part of the density that falls outside the grid, with the option's asymptote there
        (put: below the grid; call: above it) at time-to-maturity ``tau``; an ndarray over the nodes."""
        K, S = self.K, np.exp(self.x)
        A_e, B_e = K * math.exp(-self.r * tau), math.exp(-self.q * tau)
        if self.option.is_put:
            A, B = A_e, B_e
            if self.american and (K - S[0]) > (A_e - B_e * S[0]):
                A, B = K, 1.0
            return A * self.tail_lo_A - B * self.tail_lo_B
        A, B = A_e, B_e
        if self.american and (S[-1] - K) > (B_e * S[-1] - A_e):
            A, B = K, 1.0
        return B * self.tail_hi_B - A * self.tail_hi_A

    def apply(self, V: np.ndarray, tau: float) -> np.ndarray:
        r"""Continuation value just before the announcement: :math:`\int V(x_i+z-\kappa_E)f_E(z)\,dz` on the grid."""
        return self.matvec(V) + self.tail(tau)

    def mass_check(self) -> float:
        """``max |P 1 + tails - 1|`` (constant extension)."""
        tot = self.matvec(np.ones(self.M + 1)) + self.tail_lo_A + self.tail_hi_A
        return float(np.max(np.abs(tot - 1.0)))

    def martingale_check(self) -> Tuple[float, float]:
        r"""``(max |(P e^x + tails)/e^x - 1|, value at the center node)``; the ratio is
        :math:`\mathbb E[e^{Z-\kappa_E}] = 1` if compensated, :math:`\mathbb E[e^Z]` otherwise, up to the
        :math:`O(\Delta x^2)` P1-interpolation error of :math:`e^x`.  A reflected kernel would give
        :math:`\mathbb E[e^{Z}]\mathbb E[e^{-Z}]=e^{\kappa_E}\mathbb E[e^{-Z}]`, a deviation of about
        :math:`\mathrm{Var}\,Z` for every law."""
        ex = np.exp(self.x)
        tot = (self.matvec(ex) + self.tail_lo_B + self.tail_hi_B) / ex
        return float(np.max(np.abs(tot - 1.0))), float(tot[self.M // 2])


# =============================================================================
# LCP solvers for one time step:  B V >= rhs, V >= g, (B V - rhs)(V - g) = 0  (B tridiagonal, const. bands)
# =============================================================================
def psor_lcp(Blo: float, Bdg: float, Bup: float, rhs: np.ndarray, g: np.ndarray, V0: np.ndarray,
             omega: float = 1.3, tol: float = 1e-10, maxit: int = 20000) -> Tuple[np.ndarray, int]:
    r"""Projected SOR (Cryer 1971) with the max-norm stopping test :math:`\|V^{(k+1)}-V^{(k)}\|_\infty < \mathrm{tol}`.

    Rows 0 and M are Dirichlet (kept from ``V0``).  Returns ``(V, sweeps)``.
    """
    M = len(rhs) - 1
    V = V0.tolist()
    rl = rhs.tolist()
    gl = g.tolist()
    it = 0
    for it in range(1, maxit + 1):
        err = 0.0
        for i in range(1, M):
            y = (rl[i] - Blo * V[i - 1] - Bup * V[i + 1]) / Bdg
            vn = V[i] + omega * (y - V[i])
            if vn < gl[i]:
                vn = gl[i]
            d = abs(vn - V[i])
            if d > err:
                err = d
            V[i] = vn
        if not (err < math.inf):  # nan / inf
            break
        if err < tol:
            break
    return np.array(V), it


def brennan_schwartz_pivots(Blo: float, Bdg: float, Bup: float, M: int, kind: str) -> List[float]:
    r"""Eliminated diagonal :math:`b'_i` of the Brennan-Schwartz sweep (depends on the bands only).

    Put: eliminate the super-diagonal from the top, :math:`b'_{M-1}=b`, :math:`b'_i = b - c\,a/b'_{i+1}`.
    Call: eliminate the sub-diagonal from the bottom, :math:`b'_1 = b`, :math:`b'_i = b - a\,c/b'_{i-1}`.
    """
    bp = [0.0] * (M + 1)
    if kind == "put":
        bp[M - 1] = Bdg
        for i in range(M - 2, 0, -1):
            bp[i] = Bdg - Bup * Blo / bp[i + 1]
    else:
        bp[1] = Bdg
        for i in range(2, M):
            bp[i] = Bdg - Blo * Bup / bp[i - 1]
    return bp


def brennan_schwartz_lcp(Blo: float, Bdg: float, Bup: float, rhs: np.ndarray, g: np.ndarray, lo: float, hi: float,
                         kind: str, bp: Optional[Sequence[float]] = None) -> np.ndarray:
    r"""Brennan-Schwartz (1977) algorithm for the LCP of one time step.

    For a put the exercise region is :math:`\{i \le i^*\}`: eliminate the super-diagonal downwards from the
    top boundary, then substitute upwards from the bottom applying :math:`V_i = \max((r'_i - a V_{i-1})/b'_i, g_i)`.
    Jaillet, Lamberton and Lapeyre (1990) prove that this returns the exact LCP solution when the exercise
    region is a connected interval at the lower end.  Calls are handled by mirroring the sweep direction.
    ``lo``/``hi`` are the Dirichlet values at the two boundary nodes.
    """
    M = len(rhs) - 1
    if bp is None:
        bp = brennan_schwartz_pivots(Blo, Bdg, Bup, M, kind)
    rl = rhs.tolist()
    gl = g.tolist()
    V = [0.0] * (M + 1)
    V[0], V[M] = lo, hi
    rp = [0.0] * (M + 1)
    if kind == "put":
        rp[M - 1] = rl[M - 1] - Bup * hi
        for i in range(M - 2, 0, -1):
            rp[i] = rl[i] - (Bup / bp[i + 1]) * rp[i + 1]
        v = lo
        for i in range(1, M):
            v = (rp[i] - Blo * v) / bp[i]
            if v < gl[i]:
                v = gl[i]
            V[i] = v
    else:
        rp[1] = rl[1] - Blo * lo
        for i in range(2, M):
            rp[i] = rl[i] - (Blo / bp[i - 1]) * rp[i - 1]
        v = hi
        for i in range(M - 1, 0, -1):
            v = (rp[i] - Bup * v) / bp[i]
            if v < gl[i]:
                v = gl[i]
            V[i] = v
    return np.array(V)


# =============================================================================
# Result container
# =============================================================================
@dataclass
class FDResult:
    """Grid solution at :math:`\\tau = T` (today) with interpolation and Greeks."""

    x: np.ndarray
    S: np.ndarray
    V: np.ndarray
    dx: float
    dt: float
    L: float
    M: int
    N: int
    lam_dt: float
    runtime: float
    option: Optional[Option] = None
    american: bool = False
    psor_iters: List[int] = field(default_factory=list)
    boundary: List[Tuple[float, float]] = field(default_factory=list)   # (tau, S*) pairs
    mu: Optional[np.ndarray] = None
    V_prev: Optional[np.ndarray] = None                                  # grid values one full step earlier
    info: Dict[str, object] = field(default_factory=dict)                # announcement diagnostics

    # --- interpolation -------------------------------------------------------------------
    def _interp(self, values: np.ndarray, xs: np.ndarray, S_eval):
        """Values at ``S_eval``: the node value where ``ln S_eval`` is a node of ``xs``, else the cubic spline in
        :math:`x`.  A float for a scalar ``S_eval``, else an ndarray of its shape.  Raises ``ValueError`` for a point
        outside ``[exp(xs[0]), exp(xs[-1])]`` (the spline would extrapolate)."""
        scalar = np.ndim(S_eval) == 0
        S_arr = np.asarray(S_eval, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            xe = np.log(S_arr).ravel()
        tol = 1e-12 * max(1.0, abs(float(xs[0])), abs(float(xs[-1])))
        outside = ~((xe >= xs[0] - tol) & (xe <= xs[-1] + tol))
        if outside.any():
            raise ValueError(f"S = {S_arr.ravel()[outside][:3].tolist()} lies outside the grid "
                             f"[{math.exp(xs[0]):.6g}, {math.exp(xs[-1]):.6g}]; increase Grid.L or center the grid "
                             f"nearer S (Grid.x_center)")
        out = np.empty_like(xe)
        cs = None
        for k, xv in enumerate(xe):
            i = int(np.argmin(np.abs(xs - xv)))
            if abs(xs[i] - xv) < 1e-10 * max(1.0, abs(xv)):
                out[k] = values[i]
            else:
                if cs is None:
                    cs = CubicSpline(xs, values)
                out[k] = cs(xv)
        return float(out[0]) if scalar else out.reshape(S_arr.shape)

    def price(self, S_eval):
        """Value at ``S_eval`` (inside the grid): exact node value if ``S_eval`` is a node, else cubic spline in
        :math:`x`; a float for a scalar, an ndarray for an array."""
        return self._interp(self.V, self.x, S_eval)

    # --- Greeks on the grid ------------------------------------------------------------
    def greeks(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""``(S, delta, gamma)`` at the interior nodes from central differences in :math:`x`:
        :math:`\Delta = u_x/S`, :math:`\Gamma = (u_{xx}-u_x)/S^2`."""
        return greeks_on_grid(self)

    def delta(self, S_eval):
        r""":math:`\partial V/\partial S` at ``S_eval`` (inside the interior nodes), from central differences on
        the grid and the spline between nodes; float for a scalar, ndarray otherwise."""
        Sg, d, _ = self.greeks()
        return self._interp(d, np.log(Sg), S_eval)

    def gamma(self, S_eval):
        r""":math:`\partial^2 V/\partial S^2` at ``S_eval`` (inside the interior nodes), as ``delta``."""
        Sg, _, g = self.greeks()
        return self._interp(g, np.log(Sg), S_eval)

    @property
    def theta_grid(self) -> Optional[np.ndarray]:
        r"""Calendar theta :math:`\partial V/\partial t \approx -(\mathbf V^N - \mathbf V^{N-1})/\Delta\tau` (first order)."""
        if self.V_prev is None:
            return None
        return -(self.V - self.V_prev) / self.dt

    def theta(self, S_eval):
        r"""Calendar theta :math:`\partial V/\partial t` (per unit of the model's time) at ``S_eval``, first order
        in the last time step; ``ValueError`` if the previous time level was not recorded."""
        th = self.theta_grid
        if th is None:
            raise ValueError("theta needs the previous time level (not recorded)")
        return self._interp(th, self.x, S_eval)

    # --- exercise boundary ---------------------------------------------------------------
    def exercise_boundary(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(tau, S*)`` arrays recorded during the march (requires ``record_boundary=True``)."""
        if not self.boundary:
            return np.array([]), np.array([])
        b = np.asarray(self.boundary, dtype=float)
        return b[:, 0], b[:, 1]


def greeks_on_grid(res: FDResult) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""``(S, delta, gamma)`` at the interior nodes of ``res``: :math:`\Delta = u_x/S`,
    :math:`\Gamma = (u_{xx}-u_x)/S^2` with second-order central differences in :math:`x`."""
    V, S, dx = res.V, res.S, res.dx
    Vx = (V[2:] - V[:-2]) / (2 * dx)
    Vxx = (V[2:] - 2 * V[1:-1] + V[:-2]) / dx ** 2
    delta = Vx / S[1:-1]
    gamma = (Vxx - Vx) / S[1:-1] ** 2
    return S[1:-1], delta, gamma


# =============================================================================
# The solver
# =============================================================================
class IMEXCNABSolver:
    """IMEX-CNAB solver with Rannacher start, three LCP solvers and an optional scheduled announcement.

    Parameters
    ----------
    model : :class:`Kou` or :class:`KouSEJ` (whose jump is used unless ``announcement`` is given).
    option : :class:`Option`.
    grid : :class:`Grid`.
    american : solve the LCP instead of the PIDE.  The default here is ``False`` (European); the front end
        :func:`price_fd` defaults to ``True``.  Pass it explicitly in new code.
    announcement : :class:`ScheduledJump` or ``None``; applied only if ``0 < t_E < T``.
    rannacher_half_steps : number of IMEX-Euler half steps at the start of every leg (even; 0 disables).
    quadrature : ``'hat'`` (exact P1 weights, default) or ``'trap'``.
    jump_method : ``'dense'`` | ``'fft'`` | ``'recursion'`` for :math:`\\mathcal J`; the announcement operator
        uses ``'fft'`` when this is ``'fft'`` and dense otherwise.
    lcp_method : ``'it'`` (Ikonen-Toivanen, default) | ``'bs'`` (Brennan-Schwartz) | ``'psor'``.
    psor_omega, psor_tol, psor_maxit : PSOR parameters (max-norm test).
    scheme_variant : ``'correct'`` or the deliberately wrong ``'rhs_wrong_sign'`` / ``'time_reversed'`` (sign tests).
    record_boundary : record :math:`(\\tau, S^*(\\tau))` after every full step.
    jump_reach : grid extension :math:`6/\\min(\\eta_{1,E},\\eta_{2,E})` multiplier for the announcement.
    compensated : apply the :math:`-\\kappa_E` shift in the announcement (``False`` only for diagnostics).
    """

    def __init__(self, model, option: Option, grid: Grid, american: bool = False,
                 announcement: Optional[ScheduledJump] = None, *, rannacher_half_steps: int = 4,
                 quadrature: str = "hat", jump_method: str = "dense", lcp_method: str = "it",
                 psor_omega: float = 1.3, psor_tol: float = 1e-10, psor_maxit: int = 20000,
                 scheme_variant: str = "correct", record_boundary: bool = False, jump_reach: float = 6.0,
                 compensated: bool = True) -> None:
        if isinstance(model, KouSEJ):
            base = model.base
            if announcement is None:
                announcement = model.jump
        elif isinstance(model, Kou):
            base = model
        else:
            raise TypeError("model must be a Kou or KouSEJ instance")
        if not isinstance(option, Option):
            raise TypeError("option must be an Option instance")
        if not isinstance(grid, Grid):
            raise TypeError("grid must be a Grid instance")
        if quadrature not in QUADRATURES:
            raise ValueError(f"quadrature must be one of {QUADRATURES}")
        if jump_method not in JUMP_METHODS:
            raise ValueError(f"jump_method must be one of {JUMP_METHODS}")
        if lcp_method not in LCP_METHODS:
            raise ValueError(f"lcp_method must be one of {LCP_METHODS}")
        if scheme_variant not in SCHEME_VARIANTS:
            raise ValueError(f"scheme_variant must be one of {SCHEME_VARIANTS}")
        nh = int(rannacher_half_steps)
        if nh % 2 != 0 or nh < 0:
            raise ValueError("rannacher_half_steps must be an even non-negative integer")
        self.m: Kou = base
        self.option, self.grid, self.american = option, grid, bool(american)
        self.K, self.T, self.M, self.N = float(option.K), float(option.T), int(grid.M), int(grid.N)
        self.nh = nh
        self.quadrature, self.jump_method, self.lcp_method = quadrature, jump_method, lcp_method
        self.psor_omega, self.psor_tol, self.psor_maxit = psor_omega, psor_tol, psor_maxit
        self.variant = scheme_variant
        self.record_boundary = record_boundary
        self.compensated = compensated
        self.jump = announcement
        self.in_life = announcement is not None and announcement.in_life(self.T)
        self.tau_E = self.T - announcement.t_E if self.in_life else None
        self._build_grid(jump_reach)
        self._build_space_operators()
        self._build_legs()

    # ------------------------------------------------------------------ grid
    def _build_grid(self, jump_reach: float) -> None:
        m, K, T, M, grid = self.m, self.K, self.T, self.M, self.grid
        L = grid.L
        if L is None:
            L = 6.0 * m.sigma * math.sqrt(T)
            if m.lam > 0:
                L += 4.0 / min(m.eta1, m.eta2)
            if self.in_life:
                L += jump_reach / min(self.jump.eta1, self.jump.eta2)
        xc = math.log(K) if grid.x_center is None else float(grid.x_center)
        dx = 2.0 * L / M
        dist = math.log(K) - xc
        if grid.fit_strike and abs(dist) > 1e-12:
            if abs(dist) < dx:
                # ln K is less than one step from the center: move the center there (the step and L are kept).
                # Rescaling the step instead would shrink the domain to |dist| M / 2 (a few per cent of L).
                xc, dist = math.log(K), 0.0
            else:
                mm = int(round(abs(dist) / dx))       # >= 1, so the step changes by a factor in [0.75, 1.5]
                dx = abs(dist) / mm
                L = dx * M / 2.0
        x = xc + (np.arange(M + 1) - M // 2) * dx
        ks = M // 2 + int(round(dist / dx))
        if 0 <= ks <= M and abs(x[ks] - math.log(K)) < 1e-9:
            x[ks] = math.log(K)  # kink exactly on a node
        self.x, self.dx, self.L, self.xc = x, dx, L, xc
        self.S = np.exp(x)
        self.g = np.maximum(K - self.S, 0.0) if self.option.is_put else np.maximum(self.S - K, 0.0)

    # ------------------------------------------------------------- operators
    def _build_space_operators(self) -> None:
        m, dx = self.m, self.dx
        s2, b = m.sigma ** 2, m.drift_x
        self.D_lo = 0.5 * s2 / dx ** 2 - b / (2 * dx)
        self.D_dg = -s2 / dx ** 2 - (m.r + m.lam)
        self.D_up = 0.5 * s2 / dx ** 2 + b / (2 * dx)
        self.has_jumps = m.lam > 0
        self.Jop: Optional[JumpOperator] = None
        if self.has_jumps:
            self.Jop = JumpOperator(m, self.x, self.dx, self.option, self.american, self.quadrature, self.jump_method)
        self.Pop: Optional[AnnouncementOperator] = None
        if self.in_life:
            self.Pop = AnnouncementOperator(self.x, self.jump, self.option, self.american, m.r, m.q,
                                            self.compensated, method="fft" if self.jump_method == "fft" else "dense")

    def _set_dt(self, dt: float) -> None:
        """Time-step dependent part: the banded matrix :math:`B = I - \\tfrac{\\Delta\\tau}{2}D` and its variants."""
        M = self.M
        self.dt = dt
        h = 0.5 * dt
        lhs_sign = -1.0 if self.variant == "time_reversed" else 1.0  # LHS = I - lhs_sign*h*D
        self.rhs_sign = 1.0 if self.variant == "correct" else -1.0   # RHS = (I + rhs_sign*h*D) V
        self.B_lo = -lhs_sign * h * self.D_lo
        self.B_dg = 1.0 - lhs_sign * h * self.D_dg
        self.B_up = -lhs_sign * h * self.D_up
        ab = np.zeros((3, M + 1))
        ab[1, :] = 1.0
        ab[1, 1:M] = self.B_dg
        ab[0, 2:M + 1] = self.B_up      # a[i, i+1] for i = 1..M-1
        ab[2, 0:M - 1] = self.B_lo      # a[i, i-1] for i = 1..M-1
        self.ab = ab
        self._bs_pivots = None
        if self.american and self.lcp_method == "bs":
            self._bs_pivots = brennan_schwartz_pivots(self.B_lo, self.B_dg, self.B_up, M, self.option.kind)

    def _build_legs(self) -> None:
        """Time legs: one for plain Kou, two (``[0, tau_E]`` and ``[tau_E, T]``) with an announcement."""
        half = max(1, self.nh // 2)
        if self.in_life:
            T, tau_E, N = self.T, self.tau_E, self.N
            N_A = max(half, int(round(N * tau_E / T)))
            N_B = max(half, int(round(N * (T - tau_E) / T)))
            self.legs = [(N_A, float(tau_E) / N_A), (N_B, float(T - tau_E) / N_B)]
        else:
            if self.nh // 2 > self.N:
                raise ValueError("N must be at least rannacher_half_steps / 2")
            self.legs = [(self.N, self.T / self.N)]
        self._set_dt(self.legs[0][1])

    def _apply_D(self, V: np.ndarray) -> np.ndarray:
        out = np.zeros_like(V)
        out[1:-1] = self.D_lo * V[:-2] + self.D_dg * V[1:-1] + self.D_up * V[2:]
        return out

    def _jump(self, V: np.ndarray, tau: float) -> np.ndarray:
        if not self.has_jumps:
            return np.zeros_like(V)
        return self.Jop.apply(V, tau)

    # -------------------------------------------------------------- stepping
    def _bc(self, tau: float) -> Tuple[float, float]:
        m, K = self.m, self.K
        dr, dq = math.exp(-m.r * tau), math.exp(-m.q * tau)
        if self.option.is_put:
            lo, hi = K * dr - self.S[0] * dq, 0.0
            if self.american:
                lo = max(lo, K - self.S[0])
        else:
            lo, hi = 0.0, self.S[-1] * dq - K * dr
            if self.american:
                hi = max(hi, self.S[-1] - K)
        return lo, hi

    def _advance(self, rhs: np.ndarray, step: float, tau_new: float, mu: np.ndarray, V_old: np.ndarray):
        lo, hi = self._bc(tau_new)
        rhs = rhs.copy()
        rhs[0], rhs[-1] = lo, hi
        g = self.g
        if not self.american:
            return solve_banded((1, 1), self.ab, rhs), mu
        if self.lcp_method == "it":
            rhs[1:-1] += step * mu[1:-1]
            Vt = solve_banded((1, 1), self.ab, rhs)
            V = np.maximum(Vt - step * mu, g)
            V[0], V[-1] = lo, hi
            mu_new = np.maximum(mu + (V - Vt) / step, 0.0)
            mu_new[0] = mu_new[-1] = 0.0
            return V, mu_new
        if self.lcp_method == "bs":
            V = brennan_schwartz_lcp(self.B_lo, self.B_dg, self.B_up, rhs, g, lo, hi, self.option.kind,
                                     self._bs_pivots)
            return V, mu
        V0 = np.maximum(V_old, g)
        V0[0], V0[-1] = lo, hi
        V, iters = psor_lcp(self.B_lo, self.B_dg, self.B_up, rhs, g, V0,
                            self.psor_omega, self.psor_tol, self.psor_maxit)
        self._psor_iters.append(iters)
        return V, mu

    def _run_leg(self, V: np.ndarray, mu: np.ndarray, tau: float, n_steps: int, dt: float, boundary: list):
        """March ``n_steps`` of size ``dt`` from ``(V, mu, tau)``: Rannacher half steps, then CNAB."""
        self._set_dt(dt)
        n_half = self.nh
        if n_half // 2 > n_steps:
            raise ValueError("a leg has fewer steps than Rannacher half steps / 2")
        V, mu = V.copy(), mu.copy()
        V_full = [V.copy()]
        for s in range(n_half):                       # IMEX-Euler half steps (Rannacher start-up)
            JV = self._jump(V, tau)
            rhs = V + 0.5 * dt * JV
            V, mu = self._advance(rhs, 0.5 * dt, tau + 0.5 * dt, mu, V)
            tau += 0.5 * dt
            if s % 2 == 1:
                V_full.append(V.copy())
                self._record(boundary, tau, V)
        n_done = n_half // 2
        JV_prev = self._jump(V_full[-2], tau - dt) if n_done >= 1 else None
        V_prev = V_full[-2] if n_done >= 1 else None
        for _ in range(n_done, n_steps):              # CNAB
            JV = self._jump(V, tau)
            Jterm = JV if JV_prev is None else 1.5 * JV - 0.5 * JV_prev
            rhs = V + self.rhs_sign * 0.5 * dt * self._apply_D(V) + dt * Jterm
            V_prev = V
            V, mu = self._advance(rhs, dt, tau + dt, mu, V)
            JV_prev = JV
            tau += dt
            self._record(boundary, tau, V)
        return V, mu, tau, V_prev

    def solve(self) -> FDResult:
        r"""March from the payoff at :math:`\tau=0` to :math:`\tau=T` (with the announcement step if
        :math:`0<t_E<T`) and return the grid solution today as an :class:`FDResult`."""
        t0 = time.perf_counter()
        self._psor_iters: List[int] = []
        boundary: List[Tuple[float, float]] = []
        g = self.g
        V, mu = g.copy(), np.zeros(self.M + 1)
        n_A, dt_A = self.legs[0]
        V, mu, tau, V_prev = self._run_leg(V, mu, 0.0, n_A, dt_A, boundary)
        info: Dict[str, object] = {}
        dt_last = dt_A
        if self.in_life:
            tau = self.tau_E
            V_pre = V.copy()                              # u(x, tau_E^-) = V(x, t_E^+) in calendar time
            V_cont = self.Pop.apply(V, tau)               # continuation value V(x, t_E^-)
            V = np.maximum(V_cont, g) if self.american else V_cont
            mu = np.zeros(self.M + 1)
            if self.american and self.record_boundary:
                self._record(boundary, tau, V)            # boundary at tau_E^+ (just before the announcement)
            info = dict(V_pre=V_pre, V_cont=V_cont, V_post=V.copy(), tau_E=tau)
            n_B, dt_B = self.legs[1]
            V, mu, tau, V_prev = self._run_leg(V, mu, tau, n_B, dt_B, boundary)
            dt_last = dt_B
        N_tot = sum(n for n, _ in self.legs)
        return FDResult(x=self.x, S=self.S, V=V, dx=self.dx, dt=dt_last, L=self.L, M=self.M, N=N_tot,
                        lam_dt=self.m.lam * dt_A, runtime=time.perf_counter() - t0, option=self.option,
                        american=self.american, psor_iters=self._psor_iters, boundary=boundary, mu=mu,
                        V_prev=V_prev, info=info)

    def _record(self, boundary: list, tau: float, V: np.ndarray) -> None:
        if not (self.american and self.record_boundary):
            return
        if self.option.is_put:
            idx = np.where((V <= self.g + 1e-10) & (self.S < self.K))[0]
            boundary.append((tau, float(self.S[idx.max()]) if idx.size else math.nan))
        else:
            idx = np.where((V <= self.g + 1e-10) & (self.S > self.K))[0]
            boundary.append((tau, float(self.S[idx.min()]) if idx.size else math.nan))

    # ------------------------------------------------------------- diagnostics
    def mass_check(self) -> float:
        """Mass error of the background jump operator (:meth:`JumpOperator.mass_check`); 0 without jumps."""
        return self.Jop.mass_check() if self.Jop is not None else 0.0

    def jump_matvec(self, V: np.ndarray) -> np.ndarray:
        """On-grid part of the background jump operator applied to ``V`` (zeros without jumps)."""
        if self.Jop is None:
            return np.zeros_like(V)
        return self.Jop.matvec(V)


# =============================================================================
# Convenience front end
# =============================================================================
def price_fd(model, option: Option, grid: Grid, american: bool = True,
             announcement: Optional[ScheduledJump] = None, **solver_kwargs) -> FDResult:
    """Build an :class:`IMEXCNABSolver` and solve it.  ``solver_kwargs`` are forwarded verbatim.

    ``american`` defaults to ``True`` here and to ``False`` in :class:`IMEXCNABSolver`; pass it explicitly."""
    return IMEXCNABSolver(model, option, grid, american=american, announcement=announcement,
                          **solver_kwargs).solve()


# =============================================================================
# Helpers
# =============================================================================
def richardson(v_coarse: float, v_fine: float, order: int = 2) -> float:
    r"""Richardson extrapolation :math:`(2^p v_{\mathrm{fine}} - v_{\mathrm{coarse}})/(2^p-1)` for a halved step."""
    return (2 ** order * v_fine - v_coarse) / (2 ** order - 1)


def observed_orders(errs, hs) -> List[float]:
    r"""Observed orders :math:`\log(e_k/e_{k+1})/\log(h_k/h_{k+1})` along a refinement ladder."""
    errs, hs = np.asarray(errs, float), np.asarray(hs, float)
    out = []
    for k in range(len(errs) - 1):
        if errs[k] > 0 and errs[k + 1] > 0:
            out.append(math.log(errs[k] / errs[k + 1]) / math.log(hs[k] / hs[k + 1]))
        else:
            out.append(math.nan)
    return out


def cnab_stability_scan(lam_dt_values, a_dt=None, n_theta: int = 720) -> np.ndarray:
    r"""Max root modulus of the CNAB amplification polynomial
    :math:`(1+\alpha/2)z^2 - (1-\alpha/2+3\beta/2)z + \beta/2`, :math:`\alpha=(a+\lambda)\Delta\tau`,
    :math:`\beta=\lambda\theta\Delta\tau`, over :math:`a\ge 0` and :math:`|\theta|=1` (``theta = 1`` excluded)."""
    if a_dt is None:
        a_dt = np.concatenate([[0.0], np.logspace(-3, 4, 60)])
    phi = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)[1:]
    theta = np.exp(1j * phi)
    out = []
    for mu in lam_dt_values:
        worst = 0.0
        for a in a_dt:
            alpha = a + mu
            beta = mu * theta
            A = 1.0 + 0.5 * alpha
            B = -(1.0 - 0.5 * alpha + 1.5 * beta)
            C = 0.5 * beta
            disc = np.sqrt(B * B - 4 * A * C)
            z1, z2 = (-B + disc) / (2 * A), (-B - disc) / (2 * A)
            worst = max(worst, float(np.max(np.abs(z1))), float(np.max(np.abs(z2))))
        out.append(worst)
    return np.array(out)


def cnab_stability_scan_kernel(solver: IMEXCNABSolver, lam_dt_values, n_xi: int = 400,
                               with_drift: bool = True) -> np.ndarray:
    r"""Same polynomial with the discrete symbols of the operators actually used:
    :math:`a(\xi) = \sigma^2(1-\cos\xi\Delta x)/\Delta x^2 + (r+\lambda) - \mathrm i b\sin(\xi\Delta x)/\Delta x`
    and :math:`\theta(\xi) = \lambda^{-1}\sum_k w_k e^{\mathrm i k\xi\Delta x}`."""
    m, dx, M = solver.m, solver.dx, solver.M
    xi = np.linspace(0.0, math.pi / dx, n_xi)[1:]
    a = m.sigma ** 2 * (1 - np.cos(xi * dx)) / dx ** 2 + (m.r + m.lam)
    if with_drift:
        a = a - 1j * m.drift_x * np.sin(xi * dx) / dx
    k = np.arange(-M, M + 1)
    W = solver.Jop.W / m.lam
    theta = np.exp(1j * np.outer(xi, k) * dx) @ W
    out = []
    for mu in lam_dt_values:
        dt = mu / m.lam
        alpha, beta = dt * a, dt * m.lam * theta
        A, B, C = 1.0 + 0.5 * alpha, -(1.0 - 0.5 * alpha + 1.5 * beta), 0.5 * beta
        disc = np.sqrt(B * B - 4 * A * C)
        z1, z2 = (-B + disc) / (2 * A), (-B - disc) / (2 * A)
        out.append(float(max(np.max(np.abs(z1)), np.max(np.abs(z2)))))
    return np.array(out)
