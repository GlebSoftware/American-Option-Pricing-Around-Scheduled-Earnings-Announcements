# -*- coding: utf-8 -*-
r"""
kou_imex_reference.py
=====================

Self-contained REFERENCE implementation and verification suite for pricing
European and American options under Kou's (2002) double-exponential
jump-diffusion model with an IMEX-CNAB finite-difference scheme on a uniform
log-price grid.  numpy / scipy / matplotlib only.

It was written independently of the kousej package and before it;
code/tests/test_reference_bitwise.py compares every solver path of the package
with this module (1e-12 relative).

Run:   python kou_imex_reference.py
Writes results_reference.txt and PNG figures next to this file.

-----------------------------------------------------------------------------
MODEL (risk-neutral, dividend yield q)
-----------------------------------------------------------------------------
  dS_t / S_{t-} = (r - q - lambda*kappa) dt + sigma dW_t + (e^{Y} - 1) dN_t
  f_Y(y) = p*eta1*e^{-eta1*y} 1_{y>=0} + (1-p)*eta2*e^{eta2*y} 1_{y<0},  eta1 > 1, eta2 > 0
  kappa  = E[e^Y] - 1 = p/(eta1 - 1) - (1-p)/(eta2 + 1)

PIDE in x = ln S and time-to-maturity tau = T - t:
  V_tau = A V + J V,
  A V   = 1/2 sigma^2 V_xx + (r - q - lambda*kappa - 1/2 sigma^2) V_x - (r + lambda) V
  J V   = lambda * int_R V(x + y) f_Y(y) dy        (a CORRELATION, not a convolution)
American: LCP  V_tau - A V - J V >= 0,  V >= g,  (V_tau - A V - J V)(V - g) = 0.

-----------------------------------------------------------------------------
DISCRETIZATION
-----------------------------------------------------------------------------
Grid: x_i = x_c + (i - M/2) dx, i = 0..M, half-width L = 6 sigma sqrt(T) + 4/min(eta1,eta2)
(the second term is the "jump reach"; both are parameters).  If x_c != ln K the
step dx is snapped so that ln K is a grid node (kink on a node).
Second-order central differences for A (tridiagonal D).
Jump integral: J_ij = lambda * w_{j-i}, w_k = quadrature weight for lag k*dx
  'hat'  : (default) exact integral of f against the hat (P1) basis function, i.e.
           J V = lambda * int I_h[V](x+y) f(y) dy with I_h the piecewise-linear
           interpolant (Toivanen 2008); conserves mass exactly, needs no kernel
           resolution condition
  'trap' : piecewise trapezoid, w_k = dx f(k dx), w_0 = dx (f(0+)+f(0-))/2; relative
           mass error ~ (eta dx)^2/12, which acts as a spurious growth rate
           lambda (eta dx)^2/12 -- harmless when eta dx << 1, fatal when not
Evaluation: dense (M+1)^2 matrix, FFT correlation (zero padding, reflected kernel,
dx scaling) or Toivanen's O(M) recursion (IIR filters); the three agree to 1e-16.
plus the ANALYTIC tail integral over the part of the real line outside the grid,
where V is replaced by its asymptote (put: K e^{-r tau} - S e^{-q tau} below /
K - S for the American put; call: S e^{-q tau} - K e^{-r tau} above).

Time stepping (CNAB = Crank-Nicolson for A, 2nd-order Adams-Bashforth for J):
  (I - dt/2 D) V^{n+1} = (I + dt/2 D) V^n + dt (3/2 J V^n - 1/2 J V^{n-1}),
started with `rannacher_half_steps` IMEX-Euler half steps
  (I - dt/2 D) V^{n+1/2} = V^n + dt/2 J V^n
(Rannacher 1984 start-up; damps the Crank-Nicolson ringing from the kink).
Stability of the explicit jump treatment: the scalar Fourier test problem
v' = -(a + lambda) v + lambda*theta*v  (a >= 0 diffusion symbol, |theta| <= 1 the
characteristic function of Y) gives the CNAB amplification polynomial
  (1 + alpha/2) z^2 - (1 - alpha/2 + 3 beta/2) z + beta/2 = 0,
  alpha = (a + lambda) dt, beta = lambda*theta*dt.
By the Schur-Cohn (Jury) conditions its roots lie in the closed unit disk for all
a >= 0 and all |theta| <= 1 iff lambda*dt <= 1 (the binding case is a = 0,
theta = -1); this is the SUFFICIENT condition relied on here (all production runs
have lambda*dt <= 5e-4).  Salmi & Toivanen (Appl. Numer. Math. 84, 2014, 33-45)
carry out the Fourier stability analysis of the IMEX-CNAB / BDF2 / midpoint
families; their constant is not restated here and should be taken from the
paper.  The bound is not
necessary: for real theta in [0, 1] the same Jury conditions hold for every
lambda*dt, and the double-exponential law has Re phi_Y(xi) = p eta1^2/(eta1^2+xi^2)
+ (1-p) eta2^2/(eta2^2+xi^2) > 0 with a small imaginary part, so for the Kou kernel
the explicit treatment is stable far beyond lambda*dt = 1 (functions
cnab_stability_scan, generic, and cnab_stability_scan_kernel, discrete symbols of
the operators actually used; and the numerical demonstration in T5).

American constraint: Ikonen-Toivanen operator splitting (2004, 2009):
  (I - dt/2 D) \tilde V^{n+1} = RHS^n + dt mu^n
  V^{n+1} = max(\tilde V^{n+1} - dt mu^n, g),   mu^{n+1} = mu^n + (V^{n+1} - \tilde V^{n+1})/dt
(one tridiagonal solve per step, no iteration); cross-checked against PSOR.

Benchmarks implemented independently: Black-Scholes closed form, CRR binomial,
COS method (Fang & Oosterlee 2008) with the Kou characteristic function.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.signal import lfilter
from scipy.stats import norm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# fixed-order categorical palette (validated CVD-safe set), one axis per panel
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


# =============================================================================
# Model
# =============================================================================
@dataclass(frozen=True)
class Kou:
    sigma: float
    lam: float
    p: float
    eta1: float
    eta2: float
    r: float
    q: float = 0.0

    def __post_init__(self):
        if self.lam > 0:
            assert self.eta1 > 1.0, "eta1 > 1 needed for E[e^Y] < inf"
            assert self.eta2 > 0.0, "eta2 > 0 needed for a density"
            assert 0.0 <= self.p <= 1.0

    @property
    def kappa(self) -> float:
        return self.p / (self.eta1 - 1.0) - (1.0 - self.p) / (self.eta2 + 1.0)

    @property
    def drift_x(self) -> float:
        """Coefficient of V_x in the log-price PIDE."""
        return self.r - self.q - self.lam * self.kappa - 0.5 * self.sigma ** 2

    def pdf(self, y):
        y = np.asarray(y, dtype=float)
        pos = self.p * self.eta1 * np.exp(-self.eta1 * np.maximum(y, 0.0))
        neg = (1.0 - self.p) * self.eta2 * np.exp(self.eta2 * np.minimum(y, 0.0))
        return np.where(y >= 0.0, pos, neg)

    def cf_jump(self, u):
        u = np.asarray(u, dtype=complex)
        return self.p * self.eta1 / (self.eta1 - 1j * u) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)

    def cf_logreturn(self, u, T):
        """Characteristic function of ln(S_T / S_0)."""
        u = np.asarray(u, dtype=complex)
        mu = self.drift_x
        return np.exp(T * (1j * u * mu - 0.5 * self.sigma ** 2 * u ** 2 + self.lam * (self.cf_jump(u) - 1.0)))

    def cumulants(self, T):
        p, e1, e2, lam = self.p, self.eta1, self.eta2, self.lam
        c1 = T * (self.drift_x + lam * (p / e1 - (1 - p) / e2))
        c2 = T * (self.sigma ** 2 + 2 * lam * (p / e1 ** 2 + (1 - p) / e2 ** 2))
        c4 = T * 24 * lam * (p / e1 ** 4 + (1 - p) / e2 ** 4)
        return c1, c2, c4


# =============================================================================
# Benchmarks
# =============================================================================
def bs_price(S, K, T, r, q, sigma, option="put"):
    S = np.asarray(S, dtype=float)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def cos_price(model: Kou, S0, K, T, option="put", N=2 ** 12, Lc=10.0, call_via_parity=True):
    """Fang & Oosterlee (2008) COS method, cumulant-based truncation [a,b] = c1 -+ Lc sqrt(c2 + sqrt(c4)).
    Calls are priced through put-call parity by default (the direct cosine expansion of the
    exponentially growing call payoff loses ~1e-3 on [a,b]; Fang & Oosterlee recommend parity)."""
    S0 = np.atleast_1d(np.asarray(S0, dtype=float))
    if option == "call" and call_via_parity:
        put = cos_price(model, S0, K, T, "put", N, Lc)
        val = np.atleast_1d(put) + S0 * math.exp(-model.q * T) - K * math.exp(-model.r * T)
        return val if val.size > 1 else float(val[0])
    c1, c2, c4 = model.cumulants(T)
    half = Lc * math.sqrt(c2 + math.sqrt(c4))
    a, b = c1 - half, c1 + half
    k = np.arange(N)
    u = k * math.pi / (b - a)

    def chi(c, d):
        return (np.cos(u * (d - a)) * math.exp(d) - np.cos(u * (c - a)) * math.exp(c)
                + u * np.sin(u * (d - a)) * math.exp(d) - u * np.sin(u * (c - a)) * math.exp(c)) / (1.0 + u ** 2)

    def psi(c, d):
        out = np.empty(N)
        out[0] = d - c
        out[1:] = (np.sin(u[1:] * (d - a)) - np.sin(u[1:] * (c - a))) / u[1:]
        return out

    if option == "put":
        Vk = 2.0 / (b - a) * K * (-chi(a, 0.0) + psi(a, 0.0))
    else:
        Vk = 2.0 / (b - a) * K * (chi(0.0, b) - psi(0.0, b))
    phi = model.cf_logreturn(u, T)
    x = np.log(S0 / K)
    E = np.exp(1j * np.outer(x - a, u))  # (nS, N)
    terms = np.real(E * phi[None, :]) * Vk[None, :]
    terms[:, 0] *= 0.5
    val = math.exp(-model.r * T) * terms.sum(axis=1)
    return val if val.size > 1 else float(val[0])


def crr_american_put(S0, K, T, r, q, sigma, n):
    """Cox-Ross-Rubinstein binomial tree, vectorized backward induction."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    pu = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(n + 1)
    S = S0 * u ** (2 * j - n)
    V = np.maximum(K - S, 0.0)
    for _ in range(n):
        S = S[:-1] * u
        V = np.maximum(disc * (pu * V[1:] + (1.0 - pu) * V[:-1]), K - S)
    return float(V[0])


# =============================================================================
# PSOR for the LCP  B V >= rhs, V >= g  (tridiagonal B with constant bands)
# =============================================================================
def psor_lcp(Blo, Bdg, Bup, rhs, g, V0, omega=1.3, tol=1e-10, maxit=20000):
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


# =============================================================================
# The IMEX-CNAB solver
# =============================================================================
@dataclass
class FDResult:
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
    psor_iters: list = field(default_factory=list)
    boundary: list = field(default_factory=list)   # (tau, S*) pairs
    mu: np.ndarray | None = None

    def price(self, S_eval):
        """Value at S_eval: exact node value if S_eval is a node, else cubic spline."""
        S_eval = np.atleast_1d(np.asarray(S_eval, dtype=float))
        xe = np.log(S_eval)
        out = np.empty_like(xe)
        cs = None
        for k, xv in enumerate(xe):
            i = int(np.argmin(np.abs(self.x - xv)))
            if abs(self.x[i] - xv) < 1e-10 * max(1.0, abs(xv)):
                out[k] = self.V[i]
            else:
                if cs is None:
                    cs = CubicSpline(self.x, self.V)
                out[k] = cs(xv)
        return out if out.size > 1 else float(out[0])


class KouIMEXSolver:
    def __init__(self, model: Kou, K, T, M, N, option="put", american=False, L=None,
                 x_center=None, fit_strike=True, rannacher_half_steps=4,
                 quadrature="hat", jump_method="dense", lcp_method="it",
                 psor_omega=1.3, psor_tol=1e-10, psor_maxit=20000,
                 scheme_variant="correct", record_boundary=False):
        assert M % 2 == 0, "use an even number of intervals so that the center is a node"
        assert option in ("put", "call")
        assert quadrature in ("trap", "hat")
        assert jump_method in ("dense", "fft", "recursion")
        assert lcp_method in ("it", "psor")
        assert scheme_variant in ("correct", "rhs_wrong_sign", "time_reversed")
        self.m, self.K, self.T, self.M, self.N = model, float(K), float(T), int(M), int(N)
        self.option, self.american = option, american
        self.rannacher_half_steps = rannacher_half_steps
        self.quadrature, self.jump_method, self.lcp_method = quadrature, jump_method, lcp_method
        self.psor_omega, self.psor_tol, self.psor_maxit = psor_omega, psor_tol, psor_maxit
        self.variant = scheme_variant
        self.record_boundary = record_boundary
        self._build_grid(L, x_center, fit_strike)
        self._build_operators()

    # ------------------------------------------------------------------ grid
    def _build_grid(self, L, x_center, fit_strike):
        m, K, T, M = self.m, self.K, self.T, self.M
        if L is None:
            L = 6.0 * m.sigma * math.sqrt(T) + (4.0 / min(m.eta1, m.eta2) if m.lam > 0 else 0.0)
        xc = math.log(K) if x_center is None else float(x_center)
        dx = 2.0 * L / M
        dist = math.log(K) - xc
        if fit_strike and abs(dist) > 1e-12:
            mm = max(1, int(round(abs(dist) / dx)))
            dx = abs(dist) / mm
            L = dx * M / 2.0
        x = xc + (np.arange(M + 1) - M // 2) * dx
        ks = M // 2 + int(round(dist / dx))
        if 0 <= ks <= M and abs(x[ks] - math.log(K)) < 1e-9:
            x[ks] = math.log(K)  # kink exactly on a node
        self.x, self.dx, self.L, self.xc = x, dx, L, xc
        self.S = np.exp(x)
        self.dt = T / self.N
        self.g = np.maximum(K - self.S, 0.0) if self.option == "put" else np.maximum(self.S - K, 0.0)

    # ------------------------------------------------------------- operators
    def _build_operators(self):
        m, dx, dt, M = self.m, self.dx, self.dt, self.M
        s2, b = m.sigma ** 2, m.drift_x
        self.D_lo = 0.5 * s2 / dx ** 2 - b / (2 * dx)
        self.D_dg = -s2 / dx ** 2 - (m.r + m.lam)
        self.D_up = 0.5 * s2 / dx ** 2 + b / (2 * dx)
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
        self.has_jumps = m.lam > 0
        if self.has_jumps:
            self._build_jump_operator()

    def _apply_D(self, V):
        out = np.zeros_like(V)
        out[1:-1] = self.D_lo * V[:-2] + self.D_dg * V[1:-1] + self.D_up * V[2:]
        return out

    # ------------------------------------------------------------ jump part
    def _Phi0(self, y):
        """int_0^y f(s) ds (signed)."""
        m = self.m
        cp, cm = m.p * m.eta1, (1 - m.p) * m.eta2
        pos = (cp / m.eta1) * (1.0 - np.exp(-m.eta1 * np.maximum(y, 0.0)))
        neg = -(cm / m.eta2) * (1.0 - np.exp(m.eta2 * np.minimum(y, 0.0)))
        return np.where(y >= 0, pos, neg)

    def _Phi1(self, y):
        """int_0^y s f(s) ds (signed)."""
        m = self.m
        cp, cm = m.p * m.eta1, (1 - m.p) * m.eta2
        yp, yn = np.maximum(y, 0.0), np.minimum(y, 0.0)
        pos = cp * (1.0 / m.eta1 ** 2 - (yp / m.eta1 + 1.0 / m.eta1 ** 2) * np.exp(-m.eta1 * yp))
        neg = cm * (1.0 / m.eta2 ** 2 + (yn / m.eta2 - 1.0 / m.eta2 ** 2) * np.exp(m.eta2 * yn))
        return np.where(y >= 0, pos, neg)

    def _weights(self, lags):
        """Quadrature weights (full, left-half, right-half) for integer lags k (y = k dx)."""
        dx, m = self.dx, self.m
        lags = np.asarray(lags)
        y = lags * dx
        if self.quadrature == "trap":
            w = dx * m.pdf(y)
            w = np.where(lags == 0, 0.5 * dx * (m.p * m.eta1 + (1 - m.p) * m.eta2), w)
            return w, 0.5 * w, 0.5 * w
        ym, yp = y - dx, y + dx
        G0a, G1a = self._Phi0(y) - self._Phi0(ym), self._Phi1(y) - self._Phi1(ym)
        G0b, G1b = self._Phi0(yp) - self._Phi0(y), self._Phi1(yp) - self._Phi1(y)
        left = (G1a - ym * G0a) / dx
        right = (yp * G0b - G1b) / dx
        return left + right, left, right

    def _build_jump_operator(self):
        m, M, lam = self.m, self.M, self.m.lam
        i = np.arange(M + 1)
        W, _, _ = self._weights(np.arange(-M, M + 1))
        _, _, e0 = self._weights(-i)          # column j = 0 : right half of the hat / half trapezoid
        _, eM, _ = self._weights(M - i)       # column j = M : left half
        self.W, self.edge0, self.edgeM = lam * W, lam * e0, lam * eM
        if self.jump_method == "dense":
            idx = (i[None, :] - i[:, None]) + M
            J = self.W[idx]
            J[:, 0] = self.edge0
            J[:, M] = self.edgeM
            self.J = J
        elif self.jump_method == "fft":
            self.nfft = 1 << int(math.ceil(math.log2(3 * M + 1)))
            self.FW = np.fft.rfft(self.W[::-1], self.nfft)
            self.corr0 = self.edge0 - self.W[M - i]
            self.corrM = self.edgeM - self.W[2 * M - i]
        else:
            # Toivanen (2008) O(M) recursion.  For both quadratures the weight at lag k is
            # exactly geometric for k >= 1 (A1 rho1^k) and k <= -1 (A2 rho2^|k|), because the
            # kernel is a pure exponential on each side of 0; only lag 0 and the two edge
            # columns (half weights) are special.  The geometric sums are IIR filters.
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
        # analytic tails (V replaced by its asymptote outside the grid)
        cp, cm = m.p * m.eta1, (1 - m.p) * m.eta2
        a_lo = self.x[0] - self.x          # <= 0
        a_hi = self.x[-1] - self.x         # >= 0
        self.tail_lo_A = lam * cm * np.exp(m.eta2 * a_lo) / m.eta2
        self.tail_lo_B = lam * cm * math.exp(self.x[0]) * np.exp(m.eta2 * a_lo) / (m.eta2 + 1.0)
        self.tail_hi_B = lam * cp * math.exp(self.x[-1]) * np.exp(-m.eta1 * a_hi) / (m.eta1 - 1.0)
        self.tail_hi_A = lam * cp * np.exp(-m.eta1 * a_hi) / m.eta1
        self.tail_const = lam * (cm * np.exp(m.eta2 * a_lo) / m.eta2 + cp * np.exp(-m.eta1 * a_hi) / m.eta1)

    def _tail(self, tau):
        """lambda * int_{outside grid} V_asymptote(x_i + y) f(y) dy."""
        m, K = self.m, self.K
        A_e, B_e = K * math.exp(-m.r * tau), math.exp(-m.q * tau)
        if self.option == "put":
            A, B = A_e, B_e
            if self.american and (K - self.S[0]) > (A_e - B_e * self.S[0]):
                A, B = K, 1.0
            return A * self.tail_lo_A - B * self.tail_lo_B
        A, B = A_e, B_e
        if self.american and (self.S[-1] - K) > (B_e * self.S[-1] - A_e):
            A, B = K, 1.0
        return B * self.tail_hi_B - A * self.tail_hi_A

    def jump_matvec(self, V):
        """lambda * sum_j w_{j-i} V_j (on-grid part only)."""
        M = self.M
        if self.jump_method == "dense":
            return self.J @ V
        if self.jump_method == "fft":
            full = np.fft.irfft(np.fft.rfft(V, self.nfft) * self.FW, self.nfft)
            return full[M:2 * M + 1] + self.corr0 * V[0] + self.corrM * V[M]
        hV = self.e_rec * V
        U = lfilter([0.0, self.rho1], [1.0, -self.rho1], hV[::-1])[::-1]   # sum_{j>i} hV_j rho1^(j-i)
        Lw = lfilter([0.0, self.rho2], [1.0, -self.rho2], hV)              # sum_{j<i} hV_j rho2^(i-j)
        return self.A1 * U + self.A2 * Lw + self.diag_rec * V

    def _jump(self, V, tau):
        if not self.has_jumps:
            return np.zeros_like(V)
        return self.jump_matvec(V) + self._tail(tau)

    def mass_check(self):
        """J applied to V == 1 (with constant extension) should return lambda exactly."""
        if not self.has_jumps:
            return 0.0
        tot = self.jump_matvec(np.ones(self.M + 1)) + self.tail_const
        return float(np.max(np.abs(tot - self.m.lam)))

    # -------------------------------------------------------------- stepping
    def _bc(self, tau):
        m, K = self.m, self.K
        dr, dq = math.exp(-m.r * tau), math.exp(-m.q * tau)
        if self.option == "put":
            lo, hi = K * dr - self.S[0] * dq, 0.0
            if self.american:
                lo = max(lo, K - self.S[0])
        else:
            lo, hi = 0.0, self.S[-1] * dq - K * dr
            if self.american:
                hi = max(hi, self.S[-1] - K)
        return lo, hi

    def _advance(self, rhs, step, tau_new, mu, V_old):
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
        V0 = np.maximum(V_old, g)
        V0[0], V0[-1] = lo, hi
        V, iters = psor_lcp(self.B_lo, self.B_dg, self.B_up, rhs, g, V0,
                            self.psor_omega, self.psor_tol, self.psor_maxit)
        self._psor_iters.append(iters)
        return V, mu

    def solve(self) -> FDResult:
        t0 = time.perf_counter()
        M, N, dt = self.M, self.N, self.dt
        self._psor_iters = []
        boundary = []
        V = self.g.copy()
        mu = np.zeros(M + 1)
        tau = 0.0
        n_half = int(self.rannacher_half_steps)
        assert n_half % 2 == 0 and n_half // 2 <= N
        V_full = [V.copy()]
        for s in range(n_half):  # IMEX-Euler half steps
            JV = self._jump(V, tau)
            rhs = V + 0.5 * dt * JV
            V, mu = self._advance(rhs, 0.5 * dt, tau + 0.5 * dt, mu, V)
            tau += 0.5 * dt
            if s % 2 == 1:
                V_full.append(V.copy())
                self._record(boundary, tau, V)
        n_done = n_half // 2
        if n_done >= 1:
            V_prev = V_full[-2]
            JV_prev = self._jump(V_prev, tau - dt)
        else:
            JV_prev = None
        for n in range(n_done, N):
            JV = self._jump(V, tau)
            if JV_prev is None:          # no start-up: first step with explicit Euler for J
                Jterm = JV
            else:
                Jterm = 1.5 * JV - 0.5 * JV_prev
            rhs = V + self.rhs_sign * 0.5 * dt * self._apply_D(V) + dt * Jterm
            V, mu = self._advance(rhs, dt, tau + dt, mu, V)
            JV_prev = JV
            tau += dt
            self._record(boundary, tau, V)
        return FDResult(x=self.x, S=self.S, V=V, dx=self.dx, dt=dt, L=self.L, M=M, N=N,
                        lam_dt=self.m.lam * dt, runtime=time.perf_counter() - t0,
                        psor_iters=self._psor_iters, boundary=boundary, mu=mu)

    def _record(self, boundary, tau, V):
        if not (self.american and self.record_boundary):
            return
        if self.option == "put":
            idx = np.where((V <= self.g + 1e-10) & (self.S < self.K))[0]
            boundary.append((tau, float(self.S[idx.max()]) if idx.size else math.nan))
        else:
            idx = np.where((V <= self.g + 1e-10) & (self.S > self.K))[0]
            boundary.append((tau, float(self.S[idx.min()]) if idx.size else math.nan))


# =============================================================================
# Helpers
# =============================================================================
def greeks_on_grid(res: FDResult):
    V, S, dx = res.V, res.S, res.dx
    Vx = (V[2:] - V[:-2]) / (2 * dx)
    Vxx = (V[2:] - 2 * V[1:-1] + V[:-2]) / dx ** 2
    delta = Vx / S[1:-1]
    gamma = (Vxx - Vx) / S[1:-1] ** 2
    return S[1:-1], delta, gamma


def cnab_stability_scan(lam_dt_values, a_dt=None, n_theta=720):
    """Max root modulus of the CNAB amplification polynomial over a >= 0, |theta| = 1
    (theta = 1 excluded: that is the neutral constant mode with root z = 1)."""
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


def cnab_stability_scan_kernel(solver: "KouIMEXSolver", lam_dt_values, n_xi=400, with_drift=True):
    """Same amplification polynomial, but with the DISCRETE symbols of the operators actually
    used: a(xi) = sigma^2 (1 - cos(xi dx))/dx^2 + (r + lambda) [- i b sin(xi dx)/dx] and
    theta(xi) = (1/lambda) sum_k w_k e^{i k xi dx} (the quadrature weights' Fourier series)."""
    m, dx, M = solver.m, solver.dx, solver.M
    xi = np.linspace(0.0, math.pi / dx, n_xi)[1:]
    a = m.sigma ** 2 * (1 - np.cos(xi * dx)) / dx ** 2 + (m.r + m.lam)
    if with_drift:
        a = a - 1j * m.drift_x * np.sin(xi * dx) / dx
    k = np.arange(-M, M + 1)
    W = solver.W / m.lam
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


def richardson(v_coarse, v_fine, order=2):
    return (2 ** order * v_fine - v_coarse) / (2 ** order - 1)


def observed_orders(errs, hs):
    errs, hs = np.asarray(errs, float), np.asarray(hs, float)
    out = []
    for k in range(len(errs) - 1):
        if errs[k] > 0 and errs[k + 1] > 0:
            out.append(math.log(errs[k] / errs[k + 1]) / math.log(hs[k] / hs[k + 1]))
        else:
            out.append(math.nan)
    return out


LADDER = [(100, 50), (200, 100), (400, 200), (800, 400)]
LADDER2 = LADDER + [(1600, 800), (3200, 1600), (6400, 3200)]
TOIVANEN = Kou(sigma=0.15, lam=0.1, p=0.3445, eta1=3.0465, eta2=3.0775, r=0.05, q=0.0)
# Literature values for the Toivanen (2008) Kou test case, NOT verified against the
# paper -- treat them as unverified.
UNVERIFIED_TOIVANEN_AMERICAN_PUT = {90.0: 10.005071, 100.0: 2.807879, 110.0: 0.561876}


# =============================================================================
# Test driver
# =============================================================================
class Report:
    def __init__(self, path):
        self.path = path
        self.lines = []

    def __call__(self, s=""):
        print(s)
        sys.stdout.flush()
        self.lines.append(str(s))

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def fmt(v, nd=6):
    return f"{v:.{nd}f}" if np.isfinite(v) else str(v)


def run_all():
    out = Report(os.path.join(HERE, "results_reference.txt"))
    T_start = time.perf_counter()
    out("kou_imex_reference.py -- verification run")
    out(f"numpy {np.__version__}, python {sys.version.split()[0]}")
    out("")

    # ------------------------------------------------------------------ T1
    out("=" * 78)
    out("T1  lambda = 0: IMEX-CNAB (reduces to CN + Rannacher) vs Black-Scholes")
    out("    S0=K=100, r=0.05, q=0, sigma=0.3, T=0.5, 4 implicit-Euler half steps")
    out("=" * 78)
    bs_model = Kou(sigma=0.3, lam=0.0, p=0.5, eta1=3.0, eta2=3.0, r=0.05, q=0.0)
    T1 = {}
    for option in ("put", "call"):
        exact = float(bs_price(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, option))
        out(f"  {option}: BS = {exact:.8f}")
        errs, hs, vals = [], [], []
        for (M, N) in LADDER:
            res = KouIMEXSolver(bs_model, 100.0, 0.5, M, N, option=option).solve()
            v = res.price(100.0)
            errs.append(abs(v - exact)); hs.append(res.dx); vals.append(v)
            out(f"    M={M:4d} N={N:4d} dx={res.dx:.5f} dt={res.dt:.5f}  V={v:.8f}  |err|={abs(v-exact):.3e}  ({res.runtime:.2f}s)")
        ords = observed_orders(errs, hs)
        out(f"    observed orders: {[round(o, 2) for o in ords]}")
        T1[option] = dict(exact=exact, errs=errs, vals=vals, orders=ords)
    out("")

    # ------------------------------------------------------------------ T2
    out("=" * 78)
    out("T2  Kou European put vs COS (Toivanen parameters)")
    out("    sigma=0.15 lambda=0.1 p=0.3445 eta1=3.0465 eta2=3.0775 r=0.05 q=0 K=100 T=0.25")
    out("=" * 78)
    out(f"  kappa = {TOIVANEN.kappa:.12f}")
    out(f"  martingale check |phi(-i) - e^{{(r-q)T}}| = {abs(TOIVANEN.cf_logreturn(-1j, 0.25) - math.exp(0.05*0.25)):.2e}")
    S_eval = [90.0, 100.0, 110.0]
    cos_ref = cos_price(TOIVANEN, S_eval, 100.0, 0.25, "put", N=2 ** 12, Lc=10.0)
    cos_ref14 = cos_price(TOIVANEN, S_eval, 100.0, 0.25, "put", N=2 ** 14, Lc=12.0)
    cos_call_direct = cos_price(TOIVANEN, S_eval, 100.0, 0.25, "call", N=2 ** 12, Lc=10.0, call_via_parity=False)
    cos_call = cos_price(TOIVANEN, S_eval, 100.0, 0.25, "call", N=2 ** 12, Lc=10.0)
    out("  COS put  (N=2^12,L=10): " + "  ".join(f"{v:.8f}" for v in cos_ref))
    out("  COS put  (N=2^14,L=12): " + "  ".join(f"{v:.8f}" for v in cos_ref14))
    out("  COS call via parity:    " + "  ".join(f"{v:.8f}" for v in cos_call))
    out("  COS call direct cosine expansion minus parity value: " + "  ".join(f"{v:+.1e}" for v in (cos_call_direct - cos_call))
        + "   (direct call expansion is the inaccurate one; calls are priced via parity)")
    # COS vs BS at lambda = 0
    bs0 = Kou(sigma=0.15, lam=0.0, p=0.3445, eta1=3.0465, eta2=3.0775, r=0.05)
    cos0 = cos_price(bs0, S_eval, 100.0, 0.25, "put")
    bs0v = bs_price(np.array(S_eval), 100.0, 0.25, 0.05, 0.0, 0.15, "put")
    out("  COS(lambda=0) - BS: " + "  ".join(f"{v:.1e}" for v in (cos0 - bs0v)))
    # operator self-checks on one grid
    out("  operator self-checks (M=400, N=200, center ln K):")
    rng = np.random.default_rng(0)
    for quad in ("trap", "hat"):
        sd = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 400, 200, quadrature=quad, jump_method="dense")
        sf = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 400, 200, quadrature=quad, jump_method="fft")
        v = rng.standard_normal(401)
        d_fft = np.max(np.abs(sd.jump_matvec(v) - sf.jump_matvec(v)))
        sr = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 400, 200, quadrature=quad, jump_method="recursion")
        d_rec = np.max(np.abs(sd.jump_matvec(v) - sr.jump_matvec(v)))
        out(f"    quadrature={quad:4s}: mass error max|J1 + tail - lambda| = {sd.mass_check():.2e}; |dense - FFT| = {d_fft:.1e}; |dense - O(M) recursion| = {d_rec:.1e}")
        # orientation check: J e^{x} = lambda e^{x} E[e^{Y}] = lambda e^{x} (1 + kappa) for the
        # correlation int V(x+y) f(y) dy.  A reflected (convolution) kernel would give
        # lambda e^{x} E[e^{-Y}] = lambda e^x (p eta1/(eta1+1) + (1-p) eta2/(eta2-1)) instead.
        ex = np.exp(sd.x)
        jv = sd.jump_matvec(ex) + sd.tail_lo_B + sd.tail_hi_B   # tails for the e^{x} extension
        got = jv[200] / (TOIVANEN.lam * ex[200])
        refl = TOIVANEN.p * TOIVANEN.eta1 / (TOIVANEN.eta1 + 1) + (1 - TOIVANEN.p) * TOIVANEN.eta2 / (TOIVANEN.eta2 - 1)
        out(f"      orientation: (J e^x)(lnK)/(lambda e^lnK) = {got:.6f}; correct 1+kappa = {1+TOIVANEN.kappa:.6f}; "
            f"reflected kernel would give {refl:.6f}")
    out("  CNAB stability (scalar Fourier model, see docstring):")
    out("    generic bound, theta anywhere on the unit circle: max|z| at lambda*dt = 0.5, 0.9, 0.99, 1.01, 1.1, 1.5 -> "
        + ", ".join(f"{z:.4f}" for z in cnab_stability_scan([0.5, 0.9, 0.99, 1.01, 1.1, 1.5])))
    sk = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 400, 200)
    out("    Kou kernel on the (400,200) grid (discrete symbols of D and J, drift included): max|z| at lambda*dt = 0.5, 1, 2, 4, 8 -> "
        + ", ".join(f"{z:.4f}" for z in cnab_stability_scan_kernel(sk, [0.5, 1.0, 2.0, 4.0, 8.0])))
    out("    (Re phi_Y(xi) > 0 for the double-exponential law, so the theta = -1 worst case of the generic bound is never attained)")
    T2 = {}
    ladder2 = LADDER2
    for S0, ref in zip(S_eval, cos_ref14):
        out(f"  S0 = {S0:.0f}  COS reference = {ref:.8f}  (grid centered at ln S0, dx snapped so ln K is a node)")
        errs, hs, vals = [], [], []
        for (M, N) in ladder2:
            jm = "recursion" if M >= 3200 else "dense"
            res = KouIMEXSolver(TOIVANEN, 100.0, 0.25, M, N, option="put", x_center=math.log(S0),
                                quadrature="trap", jump_method=jm).solve()
            v = res.price(S0)
            errs.append(abs(v - ref)); hs.append(res.dx); vals.append(v)
            out(f"    M={M:4d} N={N:4d} dx={res.dx:.5f} L={res.L:.3f} lam*dt={res.lam_dt:.1e}  V={v:.8f}  |err|={abs(v-ref):.3e}  ({res.runtime:.2f}s)")
        ords = observed_orders(errs, hs)
        out(f"    observed orders (hat quadrature): {[round(o, 2) for o in ords]}")
        T2[S0] = dict(ref=ref, errs=errs, vals=vals, orders=ords, hs=hs)
        if S0 == 100.0:
            errs_h = []
            for (M, N) in LADDER:
                res = KouIMEXSolver(TOIVANEN, 100.0, 0.25, M, N, option="put", quadrature="trap").solve()
                errs_h.append(abs(res.price(100.0) - ref))
            out(f"    'trap' quadrature errors on the same ladder: {['%.3e' % e for e in errs_h]}  orders {[round(o,2) for o in observed_orders(errs_h, [h for h in hs[:4]])]}")
            # error split: refine time only / space only
            r_t = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 800, 3200).solve()
            r_s = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 6400, 400, jump_method="recursion").solve()
            out(f"    error split at (800,400): |err|={errs[3]:.3e}; (800,3200) |err|={abs(r_t.price(100.0)-ref):.3e} (time refined); "
                f"(6400,400) |err|={abs(r_s.price(100.0)-ref):.3e} (space refined); dx/(sigma sqrt T) at M=800 = {hs[3]/(0.15*0.5):.3f}")
            # domain truncation check (same dx, L doubled)
            r1 = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 400, 200).solve()
            r2 = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 800, 200, L=2 * r1.L).solve()
            out(f"    domain check at dx fixed: L={r1.L:.3f} -> {2*r1.L:.3f} changes V(100) by {r2.price(100.0)-r1.price(100.0):+.2e}")
            # start-up variants
            for nh in (0, 2, 4):
                res = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 400, 200, rannacher_half_steps=nh).solve()
                out(f"    rannacher_half_steps={nh}: |err| at (400,200) = {abs(res.price(100.0)-ref):.3e}")
    out("")

    # ------------------------------------------------------------------ T3
    out("=" * 78)
    out("T3  lambda = 0 American put: IMEX-CNAB + Ikonen-Toivanen splitting vs CRR")
    out("=" * 78)
    T3 = {}
    for case, (sig, T) in enumerate([(0.3, 0.5), (0.2, 1.0)], 1):
        mdl = Kou(sigma=sig, lam=0.0, p=0.5, eta1=3.0, eta2=3.0, r=0.05, q=0.0)
        t0 = time.perf_counter()
        crr = {n: crr_american_put(100.0, 100.0, T, 0.05, 0.0, sig, n) for n in (5000, 5001, 10000)}
        out(f"  case {case}: S0=K=100 r=0.05 sigma={sig} T={T}")
        out(f"    CRR(5000) = {crr[5000]:.6f}  CRR(5001) = {crr[5001]:.6f}  CRR(10000) = {crr[10000]:.6f}  ({time.perf_counter()-t0:.1f}s)")
        vals, hs = [], []
        for (M, N) in LADDER + [(1600, 800)]:
            res = KouIMEXSolver(mdl, 100.0, T, M, N, american=True).solve()
            v = res.price(100.0); vals.append(v); hs.append(res.dx)
            out(f"    M={M:4d} N={N:4d}  V_IT={v:.6f}  V-CRR5000={v-crr[5000]:+.2e}  ({res.runtime:.2f}s)")
        rich = richardson(vals[-2], vals[-1])
        diffs = np.diff(vals)
        out(f"    successive differences: {['%.2e' % d for d in diffs]}  ratios: {[round(float(diffs[k]/diffs[k+1]),2) for k in range(len(diffs)-1)]}")
        out(f"    Richardson(1600,800;800,400) = {rich:.6f}; CRR(5000)-Richardson = {crr[5000]-rich:+.2e}; CRR(10000)-Richardson = {crr[10000]-rich:+.2e}")
        # PSOR cross-check on a small grid
        s_it = KouIMEXSolver(mdl, 100.0, T, 200, 100, american=True).solve()
        s_ps = KouIMEXSolver(mdl, 100.0, T, 200, 100, american=True, lcp_method="psor").solve()
        out(f"    (200,100) IT vs PSOR: V(100) {s_it.price(100.0):.6f} vs {s_ps.price(100.0):.6f}, max|diff| on grid = {np.max(np.abs(s_it.V-s_ps.V)):.2e}, PSOR iters mean/max = {np.mean(s_ps.psor_iters):.1f}/{max(s_ps.psor_iters)}")
        T3[case] = dict(crr=crr, vals=vals, rich=rich, hs=hs)
    out("")

    # ------------------------------------------------------------------ T4
    out("=" * 78)
    out("T4  Kou American put (Toivanen parameters) at S = 90, 100, 110")
    out("=" * 78)
    T4 = {}
    boundary_res = None
    for S0 in S_eval:
        vals, hs, rts = [], [], []
        lad = ladder2 + ([(12800, 6400)] if S0 == 90.0 else [])   # S=90 is 0.5 above the exercise boundary
        for (M, N) in lad:
            jm = "recursion" if M >= 3200 else "dense"
            res = KouIMEXSolver(TOIVANEN, 100.0, 0.25, M, N, american=True, x_center=math.log(S0),
                                jump_method=jm, record_boundary=(S0 == 100.0 and M == 1600)).solve()
            if S0 == 100.0 and M == 1600:
                boundary_res = res
            vals.append(res.price(S0)); hs.append(res.dx); rts.append(res.runtime)
        diffs = np.diff(vals)
        ratios = [diffs[k] / diffs[k + 1] if diffs[k + 1] != 0 else math.nan for k in range(len(diffs) - 1)]
        rich = richardson(vals[-2], vals[-1])
        out(f"  S0 = {S0:.0f}")
        for (M, N), v, h, rt in zip(lad, vals, hs, rts):
            out(f"    M={M:4d} N={N:4d} dx={h:.5f}  V_IT={v:.8f}  ({rt:.2f}s)")
        out(f"    successive differences: {['%.2e' % d for d in diffs]}  ratios (4 = 2nd order): {[round(float(x),2) for x in ratios]}")
        out(f"    Richardson-extrapolated value: {rich:.6f}   (error estimate ~ {abs(vals[-1]-rich):.1e})")
        rec = UNVERIFIED_TOIVANEN_AMERICAN_PUT[S0]
        out(f"    Toivanen (2008) literature value (UNVERIFIED): {rec:.6f}; Richardson - literature value = {rich-rec:+.2e}")
        T4[S0] = dict(vals=vals, hs=hs, rich=rich, unverified=rec)
    # IT vs PSOR
    tb, Sb = boundary_res.boundary[-1]
    out(f"  early-exercise boundary at tau = T on the (1600,800) grid: S*(T) = {Sb:.3f} (dx = {boundary_res.dx:.5f}, i.e. +-{Sb*boundary_res.dx:.2f} in S); "
        f"S = 90 lies {90.0 - Sb:+.2f} above it, which is why its convergence is irregular")
    out("  Ikonen-Toivanen splitting vs PSOR (same grid):")
    for (M, N) in [(200, 100), (400, 200), (800, 400)]:
        s_it = KouIMEXSolver(TOIVANEN, 100.0, 0.25, M, N, american=True).solve()
        s_ps = KouIMEXSolver(TOIVANEN, 100.0, 0.25, M, N, american=True, lcp_method="psor", psor_omega=1.3).solve()
        pr_it, pr_ps = s_it.price(S_eval), s_ps.price(S_eval)
        out(f"    (M,N)=({M},{N}): IT   {' '.join('%.6f' % v for v in pr_it)}")
        out(f"                  PSOR {' '.join('%.6f' % v for v in pr_ps)}   max|IT-PSOR| on grid = {np.max(np.abs(s_it.V - s_ps.V)):.2e}; PSOR iters mean/max = {np.mean(s_ps.psor_iters):.1f}/{max(s_ps.psor_iters)} ({s_ps.runtime:.1f}s)")
    # European for the plot
    eur_res = KouIMEXSolver(TOIVANEN, 100.0, 0.25, 1600, 800).solve()
    out("")

    # ------------------------------------------------------------------ T5
    out("=" * 78)
    out("T5  Volatility sweep: lambda=0.3 p=0.4 eta1=25 eta2=20 T=9/252 S0=K=100 r=0.05")
    out("=" * 78)
    T5 = {}
    T5T = 9.0 / 252.0
    for sig in (0.3, 0.6, 1.0, 1.5):
        mdl = Kou(sigma=sig, lam=0.3, p=0.4, eta1=25.0, eta2=20.0, r=0.05, q=0.0)
        cosv = cos_price(mdl, 100.0, 100.0, T5T, "put", N=2 ** 12, Lc=10.0)
        cosv14 = cos_price(mdl, 100.0, 100.0, T5T, "put", N=2 ** 14, Lc=12.0)
        eu = KouIMEXSolver(mdl, 100.0, T5T, 800, 200).solve()
        am = KouIMEXSolver(mdl, 100.0, T5T, 800, 200, american=True).solve()
        am_ps = KouIMEXSolver(mdl, 100.0, T5T, 200, 50, american=True, lcp_method="psor").solve()
        am_it_small = KouIMEXSolver(mdl, 100.0, T5T, 200, 50, american=True).solve()
        bound = np.maximum(100.0 * math.exp(-0.05 * T5T) - eu.S, 0.0)
        neg_tv_eu = max(0.0, float(np.max(bound - eu.V)))
        neg_tv_am = max(0.0, float(np.max(np.maximum(100.0 - am.S, 0.0) - am.V)))
        mono_eu = float(np.max(np.diff(eu.V)))   # a put must be non-increasing in S -> should be <= 0
        mono_am = float(np.max(np.diff(am.V)))
        mass_t = KouIMEXSolver(mdl, 100.0, T5T, 800, 200, quadrature="trap").mass_check()
        mass_h = KouIMEXSolver(mdl, 100.0, T5T, 800, 200).mass_check()
        out(f"  sigma={sig:.1f}: dx={eu.dx:.5f} dt={eu.dt:.2e} lambda*dt={eu.lam_dt:.2e} sigma^2 dt/dx^2={sig**2*eu.dt/eu.dx**2:.2f} L={eu.L:.3f} "
            f"eta2*dx={20*eu.dx:.3f} mass error hat={mass_h:.1e} / trap={mass_t:.1e}")
        out(f"    European put FD(800,200) = {eu.price(100.0):.6f}   COS = {cosv:.6f} (2^14,L=12: {cosv14:.6f})   FD-COS = {eu.price(100.0)-cosv:+.2e}")
        out(f"    American put IT(800,200) = {am.price(100.0):.6f}   IT(200,50) = {am_it_small.price(100.0):.6f}   PSOR(200,50) = {am_ps.price(100.0):.6f}   |IT-PSOR|(200,50) max on grid = {np.max(np.abs(am_it_small.V-am_ps.V)):.2e}")
        out(f"    min V_eu = {eu.V.min():+.2e}; max(bound - V_eu) = {neg_tv_eu:.2e}; max(payoff - V_am) = {neg_tv_am:.2e}; "
            f"max increase of V between adjacent nodes: eu {mono_eu:+.2e}, am {mono_am:+.2e}")
        out(f"    PSOR iterations per step (200,50): mean {np.mean(am_ps.psor_iters):.1f}, max {max(am_ps.psor_iters)}")
        T5[sig] = dict(eu=eu.price(100.0), cos=cosv, am=am.price(100.0), neg_eu=neg_tv_eu, mono_eu=mono_eu, mono_am=mono_am,
                       lam_dt=eu.lam_dt, psor_mean=float(np.mean(am_ps.psor_iters)), psor_max=int(max(am_ps.psor_iters)))
    # kernel-resolution demonstration: trapezoid vs exact hat weights when eta*dx is not small
    p0 = 24.0 / 45.0  # gives kappa = 0 for eta1 = 25, eta2 = 20, so the drift stays small
    out("  Kernel-resolution demonstration (lambda=40, p=24/45 so kappa=0, eta1=25, eta2=20, sigma=0.1, T=1, K=100, L=3, N=200, European put):")
    mdl40 = Kou(sigma=0.1, lam=40.0, p=p0, eta1=25.0, eta2=20.0, r=0.05)
    cos40 = cos_price(mdl40, 100.0, 100.0, 1.0, "put", N=2 ** 14, Lc=12.0)
    out(f"    COS reference V(100) = {cos40:.6f}")
    for quad, M in [("trap", 200), ("hat", 200), ("trap", 800), ("hat", 800)]:
        s = KouIMEXSolver(mdl40, 100.0, 1.0, M, 200, L=3.0, quadrature=quad)
        res = s.solve()
        out(f"    {quad:4s} M={M}: eta2*dx = {20*s.dx:.2f}, mass error = {s.mass_check():.2e} (relative {s.mass_check()/40:.1e}), "
            f"V(100) = {res.price(100.0):.4f}, error = {res.price(100.0)-cos40:+.2e}, max V = {res.V.max():.2f} (K = 100)")
    # stability demonstration with an artificially large lambda*dt (hat weights, kappa = 0, Peclet number small)
    out("  Stability demonstration (lambda=400, p=24/45, eta1=25, eta2=20, sigma=0.1, T=1, K=100, M=200, L=3, hat weights, no Rannacher):")
    mdl400 = Kou(sigma=0.1, lam=400.0, p=p0, eta1=25.0, eta2=20.0, r=0.05)
    cos400 = cos_price(mdl400, 100.0, 100.0, 1.0, "put", N=2 ** 14, Lc=12.0)
    s = KouIMEXSolver(mdl400, 100.0, 1.0, 200, 500, L=3.0)
    out(f"    COS reference V(100) = {cos400:.6f}; cell Peclet number |b| dx / sigma^2 = {abs(mdl400.drift_x)*s.dx/mdl400.sigma**2:.3f}")
    Ns = (1000, 500, 300, 200, 100)
    scan = cnab_stability_scan_kernel(s, [400.0 / N for N in Ns])
    for N, mz in zip(Ns, scan):
        with np.errstate(all="ignore"):
            res = KouIMEXSolver(mdl400, 100.0, 1.0, 200, N, rannacher_half_steps=0, L=3.0).solve()
        out(f"    N={N:4d}: lambda*dt = {res.lam_dt:.3f}  kernel-specific max|z| = {mz:.4f}  V(100) = {res.price(100.0):.6g}  "
            f"max|V| = {np.nanmax(np.abs(res.V)):.3e}  min V = {np.nanmin(res.V):+.3e}  nan count = {int(np.isnan(res.V).sum())}")
    out("    (no blow-up even at lambda*dt > 1, as predicted by the kernel-specific scan; the generic bound lambda*dt < 1 is sufficient, not necessary)")
    out("")

    # ------------------------------------------------------------------ T6
    out("=" * 78)
    out("T6  Sign / time-direction sanity on T1's smallest grid (M=100, N=50, no Rannacher)")
    out("=" * 78)
    exact_put = float(bs_price(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, "put"))
    for variant, desc in [("correct", "LHS (I - dt/2 D), RHS (I + dt/2 D) V  [correct]"),
                          ("rhs_wrong_sign", "LHS (I - dt/2 D), RHS (I - dt/2 D) V  [differential terms with the wrong sign on the RHS]"),
                          ("time_reversed", "LHS (I + dt/2 D), RHS (I - dt/2 D) V  [backward PIDE marched forward = anti-diffusion]")]:
        out(f"  {desc}")
        with np.errstate(all="ignore"):
            eu = KouIMEXSolver(bs_model, 100.0, 0.5, 100, 50, rannacher_half_steps=0, scheme_variant=variant).solve()
            am = KouIMEXSolver(bs_model, 100.0, 0.5, 100, 50, american=True, rannacher_half_steps=0, scheme_variant=variant).solve()
            ps = KouIMEXSolver(bs_model, 100.0, 0.5, 100, 50, american=True, rannacher_half_steps=0, scheme_variant=variant,
                               lcp_method="psor", psor_maxit=200).solve()
        g = np.maximum(100.0 - eu.S, 0.0)
        out(f"    European put: V(100) = {eu.price(100.0):.6g} (BS {exact_put:.6f}); max|V| = {np.nanmax(np.abs(eu.V)):.3e}; nan = {int(np.isnan(eu.V).sum())}; max|V - payoff| = {np.nanmax(np.abs(eu.V-g)):.3e}")
        out(f"    American put IT: V(100) = {am.price(100.0):.6g}; max|V - payoff| = {np.nanmax(np.abs(am.V-g)):.3e}")
        Bdg = KouIMEXSolver(bs_model, 100.0, 0.5, 100, 50, scheme_variant=variant).B_dg
        out(f"    American put PSOR(maxit=200): V(100) = {ps.price(100.0):.6g}; max|V - payoff| = {np.nanmax(np.abs(ps.V-g)):.3e}; iters mean/max = {np.mean(ps.psor_iters):.1f}/{max(ps.psor_iters)}; "
            f"LHS diagonal = {Bdg:+.4f} (an M-matrix needs a positive, dominant diagonal)")
    out("")

    # ------------------------------------------------------------------ T7
    out("=" * 78)
    out("T7  Greeks along the grid (T2 parameters, European put, center ln K) with/without Rannacher")
    out("    reference: COS prices at the grid nodes passed through the same FD stencil")
    out("=" * 78)
    T7 = {}
    for (M, N) in [(400, 200), (800, 25)]:
        T7[(M, N)] = {}
        for nh in (0, 4):
            res = KouIMEXSolver(TOIVANEN, 100.0, 0.25, M, N, rannacher_half_steps=nh).solve()
            Sg, dlt, gam = greeks_on_grid(res)
            ref = FDResult(x=res.x, S=res.S, V=cos_price(TOIVANEN, res.S, 100.0, 0.25, "put", N=2 ** 13, Lc=12.0),
                           dx=res.dx, dt=res.dt, L=res.L, M=M, N=N, lam_dt=0.0, runtime=0.0)
            _, dlt_r, gam_r = greeks_on_grid(ref)
            win = (Sg > 90.0) & (Sg < 110.0)
            osc = np.max(np.abs(np.diff(gam[win], 2)))
            osc_r = np.max(np.abs(np.diff(gam_r[win], 2)))
            out(f"  (M,N)=({M},{N}) sigma^2 dt/dx^2={0.15**2*res.dt/res.dx**2:.2f} rannacher_half_steps={nh}: "
                f"max|delta-ref| = {np.max(np.abs(dlt[win]-dlt_r[win])):.2e}, max|gamma-ref| = {np.max(np.abs(gam[win]-gam_r[win])):.2e}, "
                f"gamma second-difference max (FD/ref) = {osc:.2e}/{osc_r:.2e}, gamma at K: FD {gam[np.argmin(np.abs(Sg-100))]:.6f} ref {gam_r[np.argmin(np.abs(Sg-100))]:.6f}, min gamma = {gam[win].min():+.2e}")
            T7[(M, N)][nh] = (Sg, gam, gam_r)
    out("")

    # ------------------------------------------------------------- figures
    out.save()  # results are on disk even if plotting fails (e.g. transient MemoryError)
    try:
        make_figures(T1, T2, T3, T4, T5, T7, boundary_res, eur_res, out)
    except Exception as exc:  # noqa: BLE001
        out(f"  FIGURES FAILED: {exc!r}")
    out(f"total runtime {time.perf_counter() - T_start:.1f} s")
    out.save()
    print(f"\nwrote {out.path}")


def _save_fig(fig, name, out, tries=5):
    import gc
    path = os.path.join(HERE, name)
    for k in range(tries):
        try:
            fig.tight_layout()
            fig.savefig(path, dpi=160)
            plt.close(fig)
            out(f"  saved {name}")
            return
        except MemoryError:
            gc.collect()
            time.sleep(1.0 + k)
    plt.close(fig)
    out(f"  could not save {name} (MemoryError after {tries} tries)")


def make_figures(T1, T2, T3, T4, T5, T7, am_res, eur_res, out):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.6})
    # ---- convergence
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    Ms = [m for m, _ in LADDER]
    ax.loglog(Ms, T1["put"]["errs"], "o-", color=COLORS[0], label="T1 BS put (vs closed form)", ms=5)
    ax.loglog(Ms, T1["call"]["errs"], "s--", color=COLORS[0], label="T1 BS call (vs closed form)", ms=5, alpha=0.7)
    Ms2 = [m for m, _ in LADDER2]
    ax.loglog(Ms2, T2[100.0]["errs"], "o-", color=COLORS[1], label="T2 Kou Eur. put S=100 (vs COS)", ms=5)
    v4 = T4[100.0]["vals"]
    ax.loglog(Ms2[:len(v4) - 1], np.abs(np.array(v4[:-1]) - T4[100.0]["rich"]), "o-", color=COLORS[2], label="T4 Kou Am. put S=100 (vs Richardson)", ms=5)
    v3 = T3[1]["vals"]
    ax.loglog(Ms2[:len(v3) - 1], np.abs(np.array(v3[:-1]) - T3[1]["rich"]), "o-", color=COLORS[3], label="T3 BS Am. put (vs Richardson)", ms=5)
    ref = np.array(Ms2, float)
    ax.loglog(ref, 0.5 * (ref / 100.0) ** -2, "k:", lw=1, label="slope -2")
    ax.set_xlabel("M (space intervals; N = M/2 time steps)")
    ax.set_ylabel("|error| at S = K = 100")
    ax.set_title("IMEX-CNAB + Rannacher: convergence")
    ax.legend(fontsize=7.5, frameon=False)
    _save_fig(fig, "fig_convergence.png", out)

    # ---- price and early-exercise boundary
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    S = am_res.S
    sel = (S > 50) & (S < 160)
    a1.plot(S[sel], np.maximum(100 - S[sel], 0), color="#777777", lw=1, label="payoff (K - S)+")
    a1.plot(eur_res.S[(eur_res.S > 50) & (eur_res.S < 160)], eur_res.V[(eur_res.S > 50) & (eur_res.S < 160)], color=COLORS[0], label="European (IMEX-CNAB)")
    a1.plot(S[sel], am_res.V[sel], color=COLORS[1], label="American (IMEX-CNAB + Ikonen-Toivanen)")
    a1.set_xlabel("S"); a1.set_ylabel("put value at tau = T = 0.25")
    a1.set_title("Kou put, Toivanen parameters, K = 100")
    a1.legend(frameon=False, fontsize=8)
    tau = np.array([b[0] for b in am_res.boundary]); Sb = np.array([b[1] for b in am_res.boundary])
    a2.plot(tau, Sb, color=COLORS[1], label="Kou (lambda = 0.1)")
    bs_b = KouIMEXSolver(Kou(0.15, 0.0, 0.5, 3.0, 3.0, 0.05), 100.0, 0.25, 1600, 800, american=True, record_boundary=True,
                         L=am_res.L).solve()
    a2.plot([b[0] for b in bs_b.boundary], [b[1] for b in bs_b.boundary], color=COLORS[0], label="Black-Scholes (lambda = 0), same sigma")
    a2.set_xlabel("time to maturity tau"); a2.set_ylabel("early-exercise boundary S*(tau)")
    a2.set_title("Early-exercise boundary (grid resolution dx = %.4f)" % am_res.dx)
    a2.legend(frameon=False, fontsize=8)
    _save_fig(fig, "fig_price_boundary.png", out)

    # ---- gamma with / without Rannacher
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, key in zip(axes, [(400, 200), (800, 25)]):
        Sg, gam0, gam_r = T7[key][0]
        _, gam4, _ = T7[key][4]
        win = (Sg > 85) & (Sg < 115)
        ax.plot(Sg[win], gam_r[win], color="#777777", lw=1.0, label="COS reference (same stencil)")
        ax.plot(Sg[win], gam0[win], color=COLORS[1], label="CN, no start-up")
        ax.plot(Sg[win], gam4[win], color=COLORS[0], ls="--", label="CN + 4 Rannacher half steps")
        ax.set_title(f"Gamma, (M,N)=({key[0]},{key[1]})")
        ax.set_xlabel("S"); ax.set_ylabel("gamma")
        ax.legend(frameon=False, fontsize=8)
    _save_fig(fig, "fig_gamma_rannacher.png", out)


if __name__ == "__main__":
    run_all()
