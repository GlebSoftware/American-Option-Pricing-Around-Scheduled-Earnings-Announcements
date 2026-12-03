# -*- coding: utf-8 -*-
r"""
kou_scheduled_jump.py
=====================

Scheduled ("earnings") jump variant of the Kou IMEX-CNAB reference solver.
Imports the solver, benchmarks and helpers from kou_imex_reference.py (same
folder) and does NOT modify it.

Written independently of the kousej package; code/tests/test_reference_bitwise.py
compares the package's scheduled-jump solver with this module (1e-12 relative).

Run:   python kou_scheduled_jump.py
Writes results_scheduled.txt and fig_scheduled_*.png next to this file.

-----------------------------------------------------------------------------
MODEL (risk-neutral, dividend yield q)
-----------------------------------------------------------------------------
Between announcements the stock follows Kou (2002) exactly as in the reference
module (background Poisson jumps with intensity lambda may be switched off):
  dS_t / S_{t-} = (r - q - lambda*kappa) dt + sigma dW_t + (e^{Y} - 1) dN_t .
At the KNOWN announcement time t_E in (0, T) the price additionally jumps once:
  S_{t_E} = S_{t_E^-} * e^{Z} / E[e^{Z}],      Z ~ f_E (double exponential, p_E, eta1_E, eta2_E)
  f_E(z) = p_E eta1_E e^{-eta1_E z} 1_{z>=0} + (1-p_E) eta2_E e^{eta2_E z} 1_{z<0}
  E[e^{Z}] = p_E eta1_E/(eta1_E - 1) + (1-p_E) eta2_E/(eta2_E + 1) = 1 + kappa_E^{lin},
  kappa_E := ln E[e^{Z}]   (log compensator).
Why the division by E[e^Z]: no calendar time elapses across the announcement, so
the Q-martingale property of e^{-(r-q)t} S_t requires E[S_{t_E} | F_{t_E^-}] =
S_{t_E^-}, i.e. E[e^{Z - kappa_E}] = 1.  The announcement redistributes
probability mass without adding drift.  In the Poisson-Kou model the same role is
played by the continuous drift correction -lambda*kappa dt; integrated over a
horizon with lambda*T = 1 expected jump it equals -kappa ~ -kappa_E.  Without the
compensator the forward is wrong by S0 (E[e^Z] - 1) and put-call parity fails by
exactly that amount (demonstrated in S1).

In log price x = ln S and time-to-maturity tau = T - t, with tau_E = T - t_E:
  V_tau = A V + J V        for tau != tau_E   (the PIDE of the reference module)
  V(x, tau_E^+) = int_R V(x + z - kappa_E, tau_E^-) f_E(z) dz        (jump condition)
in calendar time:   V(x, t_E^-) = int_R V(x + z - kappa_E, t_E^+) f_E(z) dz,
American:           V(x, t_E^-) = max{ g(x), int_R V(x + z - kappa_E, t_E^+) f_E(z) dz }.
If t_E is outside (0, T) the condition is never applied and the model is plain Kou.

-----------------------------------------------------------------------------
DISCRETIZATION
-----------------------------------------------------------------------------
Two IMEX-CNAB legs on the SAME uniform log grid: tau in [0, tau_E] and
[tau_E, T], each started with Rannacher IMEX-Euler half steps (the CNAB history
is invalid across the condition).  The jump condition is applied ONCE as a dense
(M+1)^2 quadrature matrix built with the hat-basis (P1) weights of the reference
module, for the SHIFTED density f_E(u + kappa_E) (so the shift is exact, not a
grid-snapped translation), plus the analytic tail integral where V is replaced by
its asymptote outside the grid (put: K e^{-r tau} - S e^{-q tau}, or K - S for
the American put when that is larger at the grid edge; call: S e^{-q tau} -
K e^{-r tau}).  Mass check: P 1 + tails = 1 to machine precision (the hat weights
integrate the density exactly).  Martingale check: P e^x + tails = e^x up to the
P1-interpolation error of e^x, O(dx^2) (E[e^{Z - kappa_E}] = 1) -- this is also an
ORIENTATION check: a reflected kernel (law of -Z) gives e^x E[e^{-Z}]/E[e^Z] != e^x
for asymmetric Z, an O(1) deviation.
For American options the projection V = max(V, g) is applied after the
condition and the Ikonen-Toivanen multiplier is reset to zero (the first IMEX
Euler half step of the next leg recomputes it exactly).

Benchmark: COS (Fang & Oosterlee 2008, the reference module's implementation)
with the exact characteristic function of ln(S_T/S_0),
  phi(u) = exp{ T [ i u mu - sigma^2 u^2 / 2 + lambda (phi_Y(u) - 1) ] } * e^{-i u kappa_E} phi_Z(u),
  phi_Z(u) = p_E eta1_E/(eta1_E - i u) + (1-p_E) eta2_E/(eta2_E + i u),
  mu = r - q - lambda kappa - sigma^2/2,      (last factor only if 0 < t_E < T)
and, for lambda = 0, the mixture representation V = int BS(S0 e^{z - kappa_E}) f_E(z) dz
by adaptive quadrature (the European price does not depend on WHERE in (0, T) the
announcement sits; only its terminal law matters).
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kou_imex_reference import (  # noqa: E402
    COLORS, FDResult, Kou, KouIMEXSolver, Report, _save_fig, bs_price, cos_price, observed_orders,
)


# =============================================================================
# Scheduled jump law
# =============================================================================
@dataclass(frozen=True)
class ScheduledJump:
    """One jump of log-size Z ~ double exponential (p, eta1, eta2) at the KNOWN time t_E."""
    t_E: float
    p: float
    eta1: float
    eta2: float

    def __post_init__(self):
        assert self.eta1 > 1.0, "eta1_E > 1 needed for E[e^Z] < inf"
        assert self.eta2 > 0.0, "eta2_E > 0 needed for a density"
        assert 0.0 <= self.p <= 1.0

    # --- constants
    @property
    def cp(self) -> float:
        return self.p * self.eta1

    @property
    def cm(self) -> float:
        return (1.0 - self.p) * self.eta2

    @property
    def E_expZ(self) -> float:
        return self.p * self.eta1 / (self.eta1 - 1.0) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1.0)

    @property
    def kappa_lin(self) -> float:
        """E[e^Z] - 1 (same algebraic form as Kou's kappa)."""
        return self.p / (self.eta1 - 1.0) - (1.0 - self.p) / (self.eta2 + 1.0)

    @property
    def kappa_E(self) -> float:
        """ln E[e^Z]: the log compensator."""
        return math.log(self.E_expZ)

    @property
    def mean_abs(self) -> float:
        return self.p / self.eta1 + (1.0 - self.p) / self.eta2

    def moment(self, n: int) -> float:
        return math.factorial(n) * (self.p / self.eta1 ** n + (1.0 - self.p) * (-1.0) ** n / self.eta2 ** n)

    def cumulants(self):
        m1, m2, m3, m4 = (self.moment(n) for n in (1, 2, 3, 4))
        k1 = m1
        k2 = m2 - m1 ** 2
        k3 = m3 - 3 * m2 * m1 + 2 * m1 ** 3
        k4 = m4 - 4 * m3 * m1 - 3 * m2 ** 2 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4
        return k1, k2, k3, k4

    @property
    def var(self) -> float:
        return self.cumulants()[1]

    def mirrored(self) -> "ScheduledJump":
        """Law of -Z (what a reflected / convolution-instead-of-correlation kernel implements)."""
        return ScheduledJump(self.t_E, 1.0 - self.p, self.eta2, self.eta1)

    # --- density, distribution function, partial moments
    def pdf(self, z):
        z = np.asarray(z, dtype=float)
        pos = self.cp * np.exp(-self.eta1 * np.maximum(z, 0.0))
        neg = self.cm * np.exp(self.eta2 * np.minimum(z, 0.0))
        return np.where(z >= 0.0, pos, neg)

    def cdf(self, z):
        z = np.asarray(z, dtype=float)
        pos = 1.0 - self.p * np.exp(-self.eta1 * np.maximum(z, 0.0))
        neg = (1.0 - self.p) * np.exp(self.eta2 * np.minimum(z, 0.0))
        return np.where(z >= 0.0, pos, neg)

    def Phi0(self, y):
        """int_0^y f(s) ds (signed)."""
        y = np.asarray(y, dtype=float)
        pos = self.p * (1.0 - np.exp(-self.eta1 * np.maximum(y, 0.0)))
        neg = -(1.0 - self.p) * (1.0 - np.exp(self.eta2 * np.minimum(y, 0.0)))
        return np.where(y >= 0.0, pos, neg)

    def Phi1(self, y):
        """int_0^y s f(s) ds (signed)."""
        y = np.asarray(y, dtype=float)
        yp, yn = np.maximum(y, 0.0), np.minimum(y, 0.0)
        e1, e2 = self.eta1, self.eta2
        pos = self.cp * (1.0 / e1 ** 2 - (yp / e1 + 1.0 / e1 ** 2) * np.exp(-e1 * yp))
        neg = self.cm * (1.0 / e2 ** 2 + (yn / e2 - 1.0 / e2 ** 2) * np.exp(e2 * yn))
        return np.where(y >= 0.0, pos, neg)

    def Eexp_below(self, c):
        """int_{-inf}^{c} e^s f(s) ds."""
        c = np.asarray(c, dtype=float)
        e1, e2 = self.eta1, self.eta2
        below = self.cm * np.exp((e2 + 1.0) * np.minimum(c, 0.0)) / (e2 + 1.0)
        above = self.cm / (e2 + 1.0) + self.cp * (1.0 - np.exp(-(e1 - 1.0) * np.maximum(c, 0.0))) / (e1 - 1.0)
        return np.where(c <= 0.0, below, above)

    # --- characteristic function
    def cf(self, u):
        u = np.asarray(u, dtype=complex)
        return self.p * self.eta1 / (self.eta1 - 1j * u) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)

    def cf_compensated(self, u):
        """CF of Z - kappa_E (the log-price increment across the announcement)."""
        u = np.asarray(u, dtype=complex)
        return np.exp(-1j * u * self.kappa_E) * self.cf(u)


class ScheduledModel:
    """Duck-typed stand-in for `Kou` in kou_imex_reference.cos_price: exact CF and cumulants of
    ln(S_T/S_0) for Kou background + one compensated scheduled jump at t_E in (0, T)."""

    def __init__(self, base: Kou, jump: ScheduledJump):
        self.base, self.jump = base, jump
        self.r, self.q = base.r, base.q

    def in_life(self, T) -> bool:
        return 0.0 < self.jump.t_E < T

    def cf_logreturn(self, u, T):
        phi = self.base.cf_logreturn(u, T)
        if self.in_life(T):
            phi = phi * self.jump.cf_compensated(u)
        return phi

    def cumulants(self, T):
        c1, c2, c4 = self.base.cumulants(T)
        if self.in_life(T):
            k1, k2, _, k4 = self.jump.cumulants()
            c1, c2, c4 = c1 + k1 - self.jump.kappa_E, c2 + k2, c4 + k4
        return c1, c2, c4

    def total_log_variance(self, T) -> float:
        return self.cumulants(T)[1]


def mixture_price_bs(jump: ScheduledJump, S0, K, T, r, q, sigma, option="put", compensated=True):
    """lambda = 0 benchmark: V = int BS(S0 e^{z - kappa_E}, K, T) f_E(z) dz (adaptive quadrature, split at 0)."""
    kE = jump.kappa_E if compensated else 0.0

    def integrand(z):
        return float(bs_price(S0 * math.exp(z - kE), K, T, r, q, sigma, option)) * float(jump.pdf(z))

    zmax = 50.0 / min(jump.eta1, jump.eta2)       # tail mass beyond is e^{-50}
    lo, elo = quad(integrand, -zmax, 0.0, epsabs=1e-13, epsrel=1e-12, limit=400)
    hi, ehi = quad(integrand, 0.0, zmax, epsabs=1e-13, epsrel=1e-12, limit=400)
    return lo + hi, elo + ehi


def implied_vol(price, S, K, T, r, q, option="put"):
    fwd = S * math.exp(-q * T) - K * math.exp(-r * T)
    intrinsic = max(0.0, fwd if option == "call" else -fwd)
    if not np.isfinite(price) or price <= intrinsic + 1e-12:
        return math.nan
    f = lambda s: float(bs_price(S, K, T, r, q, s, option)) - price  # noqa: E731
    try:
        return brentq(f, 1e-6, 20.0, xtol=1e-12, maxiter=500)
    except ValueError:
        return math.nan


# =============================================================================
# Jump-condition operator (dense hat-basis quadrature for the SHIFTED density)
# =============================================================================
class JumpConditionOperator:
    r"""(P V)_i ~ int I_h[V](x_i + u) f_E(u + kappa_E) du + tails,  I_h = P1 interpolant on the grid.
    Weight for lag k = j - i (y = k dx): int hat((u - y)/dx) ft(u) du, ft(u) = f_E(u + kappa_E),
    split into the left half [y - dx, y] and the right half [y, y + dx]; edge columns j = 0 / j = M
    carry only the half of their hat that lies inside the grid (outside, the asymptote is used)."""

    def __init__(self, x, jump: ScheduledJump, K, option, american, r, q, compensated=True):
        self.x = np.asarray(x, dtype=float)
        self.M = len(x) - 1
        self.dx = float(x[1] - x[0])
        self.jump, self.K, self.option, self.american, self.r, self.q = jump, float(K), option, american, r, q
        self.kE = jump.kappa_E if compensated else 0.0
        kE, dx, M = self.kE, self.dx, self.M

        def G0(a, b):
            return jump.Phi0(b + kE) - jump.Phi0(a + kE)

        def G1(a, b):
            return (jump.Phi1(b + kE) - jump.Phi1(a + kE)) - kE * G0(a, b)

        def weights(lags):
            y = np.asarray(lags, dtype=float) * dx
            ym, yp = y - dx, y + dx
            G0a, G1a = G0(ym, y), G1(ym, y)
            G0b, G1b = G0(y, yp), G1(y, yp)
            left = (G1a - ym * G0a) / dx
            right = (yp * G0b - G1b) / dx
            return left + right, left, right

        i = np.arange(M + 1)
        W, _, _ = weights(np.arange(-M, M + 1))
        _, _, e0 = weights(-i)
        _, eM, _ = weights(M - i)
        idx = (i[None, :] - i[:, None]) + M
        P = W[idx]
        P[:, 0] = e0
        P[:, M] = eM
        self.P, self.W = P, W
        a_lo = self.x[0] - self.x          # <= 0
        a_hi = self.x[-1] - self.x         # >= 0
        ex = np.exp(self.x)
        self.tail_lo_A = jump.cdf(a_lo + kE)                                        # int_{u<a_lo} ft
        self.tail_lo_B = ex * math.exp(-kE) * jump.Eexp_below(a_lo + kE)            # e^{x_i} int_{u<a_lo} e^u ft
        self.tail_hi_A = 1.0 - jump.cdf(a_hi + kE)
        self.tail_hi_B = ex * math.exp(-kE) * (jump.E_expZ - jump.Eexp_below(a_hi + kE))

    def _tail(self, tau):
        K, S = self.K, np.exp(self.x)
        A_e, B_e = K * math.exp(-self.r * tau), math.exp(-self.q * tau)
        if self.option == "put":
            A, B = A_e, B_e
            if self.american and (K - S[0]) > (A_e - B_e * S[0]):
                A, B = K, 1.0
            return A * self.tail_lo_A - B * self.tail_lo_B
        A, B = A_e, B_e
        if self.american and (S[-1] - K) > (B_e * S[-1] - A_e):
            A, B = K, 1.0
        return B * self.tail_hi_B - A * self.tail_hi_A

    def apply(self, V, tau):
        return self.P @ V + self._tail(tau)

    def mass_check(self):
        """P 1 + tails (constant extension) must be 1."""
        tot = self.P @ np.ones(self.M + 1) + self.tail_lo_A + self.tail_hi_A
        return float(np.max(np.abs(tot - 1.0)))

    def martingale_check(self):
        """(P e^x + tails)/e^x (exponential extension) must be E[e^{Z - kE}] = 1 if compensated."""
        ex = np.exp(self.x)
        tot = (self.P @ ex + self.tail_lo_B + self.tail_hi_B) / ex
        return float(np.max(np.abs(tot - 1.0))), float(tot[self.M // 2])


# =============================================================================
# Solver: two IMEX-CNAB legs + the jump condition
# =============================================================================
class LegSolver(KouIMEXSolver):
    """The reference solver with a time-stepping loop that can start from an arbitrary (V, mu, tau)."""

    def run_leg(self, V, mu, tau, n_steps, n_half):
        dt = self.dt
        assert n_half % 2 == 0 and n_half // 2 <= n_steps
        if not hasattr(self, "_psor_iters"):
            self._psor_iters = []
        V, mu = V.copy(), mu.copy()
        boundary = []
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
        for _ in range(n_done, n_steps):              # CNAB
            JV = self._jump(V, tau)
            Jterm = JV if JV_prev is None else 1.5 * JV - 0.5 * JV_prev
            rhs = V + self.rhs_sign * 0.5 * dt * self._apply_D(V) + dt * Jterm
            V, mu = self._advance(rhs, dt, tau + dt, mu, V)
            JV_prev = JV
            tau += dt
            self._record(boundary, tau, V)
        return V, mu, tau, boundary


class ScheduledJumpSolver:
    def __init__(self, model: Kou, jump: ScheduledJump, K, T, M, N, option="put", american=False,
                 L=None, x_center=None, rannacher_half_steps=4, lcp_method="it", quadrature="hat",
                 jump_method="dense", record_boundary=False, jump_reach=6.0, compensated=True):
        self.m, self.jump, self.K, self.T, self.M, self.N = model, jump, float(K), float(T), int(M), int(N)
        self.option, self.american, self.nh = option, american, int(rannacher_half_steps)
        self.in_life = 0.0 < jump.t_E < T
        self.tau_E = T - jump.t_E
        if L is None:
            L = 6.0 * model.sigma * math.sqrt(T)
            if model.lam > 0:
                L += 4.0 / min(model.eta1, model.eta2)
            if self.in_life:
                L += jump_reach / min(jump.eta1, jump.eta2)
        kw = dict(option=option, american=american, L=L, x_center=x_center, fit_strike=True,
                  rannacher_half_steps=rannacher_half_steps, quadrature=quadrature, jump_method=jump_method,
                  lcp_method=lcp_method, record_boundary=record_boundary)
        half = max(1, self.nh // 2)
        if self.in_life:
            N_A = max(half, int(round(N * self.tau_E / T)))
            N_B = max(half, int(round(N * (T - self.tau_E) / T)))
            self.sA = LegSolver(model, K, self.tau_E, M, N_A, **kw)          # dt_A = tau_E / N_A
            self.sB = LegSolver(model, K, T - self.tau_E, M, N_B, **kw)      # dt_B = (T - tau_E) / N_B
            assert np.allclose(self.sA.x, self.sB.x) and abs(self.sA.dx - self.sB.dx) < 1e-14
            self.P = JumpConditionOperator(self.sA.x, jump, K, option, american, model.r, model.q, compensated)
        else:
            self.sA = LegSolver(model, K, T, M, N, **kw)
            self.sB, self.P = None, None
        self.L, self.dx = self.sA.L, self.sA.dx

    def solve(self) -> FDResult:
        t0 = time.perf_counter()
        sA, nh = self.sA, self.nh
        g = sA.g
        V, mu = g.copy(), np.zeros(self.M + 1)
        V, mu, tau, boundary = sA.run_leg(V, mu, 0.0, sA.N, nh)
        info = {}
        if self.in_life:
            tau = self.tau_E
            V_pre = V.copy()                              # V(x, tau_E^-) = V(x, t_E^+) in calendar time
            V_cont = self.P.apply(V, tau)                 # continuation value V(x, t_E^-)
            V = np.maximum(V_cont, g) if self.american else V_cont
            mu = np.zeros(self.M + 1)
            if self.american and self.sB.record_boundary:
                self.sB._record(boundary, tau, V)         # boundary at tau_E^+ (just before the announcement)
            info = dict(V_pre=V_pre, V_cont=V_cont, V_post=V.copy(), tau_E=tau)
            V, mu, tau, bndB = self.sB.run_leg(V, mu, tau, self.sB.N, nh)
            boundary += bndB
            N_tot = sA.N + self.sB.N
        else:
            N_tot = sA.N
        res = FDResult(x=sA.x, S=sA.S, V=V, dx=sA.dx, dt=sA.dt, L=sA.L, M=self.M, N=N_tot,
                       lam_dt=self.m.lam * sA.dt, runtime=time.perf_counter() - t0, boundary=boundary, mu=mu)
        res.info = info
        return res


# =============================================================================
# Helpers for the tests
# =============================================================================
def density_from_cf(cf, y, umax=1200.0, du=0.25):
    """f(y) = (1/2pi) int e^{-iuy} phi(u) du by trapezoid on a symmetric u grid (smooth phi, fast decay)."""
    u = np.arange(-umax, umax + du, du)
    phi = cf(u)
    out = np.empty_like(y)
    chunk = 256
    for s in range(0, len(y), chunk):
        yy = y[s:s + chunk]
        E = np.exp(-1j * np.outer(yy, u))
        out[s:s + chunk] = np.real(E @ phi) * du / (2 * math.pi)
    return out


def straddle(S0, put, call):
    return put + call


LADDER_S = [(200, 100), (400, 200), (800, 400), (1600, 800), (3200, 1600)]

# base case: earnings week, 9 business days, announcement mid-week
T_BASE = 9.0 / 252.0
BASE = Kou(sigma=0.25, lam=0.0, p=0.5, eta1=12.0, eta2=12.0, r=0.04, q=0.0)
JUMP_SYM = ScheduledJump(t_E=T_BASE / 2.0, p=0.5, eta1=12.0, eta2=12.0)
JUMP_ASYM = ScheduledJump(t_E=T_BASE / 2.0, p=0.3, eta1=20.0, eta2=10.0)


def fmtv(v, nd=6):
    return f"{v:.{nd}f}" if (isinstance(v, (float, int)) and np.isfinite(v)) else str(v)


# =============================================================================
# Test driver
# =============================================================================
def run_all():
    out = Report(os.path.join(HERE, "results_scheduled.txt"))
    T_start = time.perf_counter()
    out("kou_scheduled_jump.py -- scheduled earnings jump: verification run")
    out(f"numpy {np.__version__}, python {sys.version.split()[0]}")
    out("")
    S0, K, T, r, q = 100.0, 100.0, T_BASE, BASE.r, BASE.q
    FIG = {}

    # ------------------------------------------------------------------ S1
    out("=" * 78)
    out("S1  European call/put, sigma=0.25, no background jumps, scheduled jump at t_E = T/2")
    out("    T=9/252, S0=K=100, r=0.04, q=0, p_E=0.5, eta1_E=eta2_E=12")
    out("=" * 78)
    jm = JUMP_SYM
    sm = ScheduledModel(BASE, jm)
    out(f"  E|Z| = {jm.mean_abs:.6f}  sd(Z) = {math.sqrt(jm.var):.6f}  E[e^Z] = {jm.E_expZ:.8f}  "
        f"kappa_E = ln E[e^Z] = {jm.kappa_E:.8f}  (linear kappa_E = {jm.kappa_lin:.8f})")
    c1, c2, c4 = sm.cumulants(T)
    out(f"  cumulants of ln(S_T/S0): c1={c1:+.6f} c2={c2:.6f} (sigma^2 T = {BASE.sigma**2*T:.6f}, Var Z = {jm.var:.6f}) c4={c4:.3e}")
    mart = sm.cf_logreturn(-1j, T)
    out(f"  martingale check |phi(-i) - e^{{(r-q)T}}| = {abs(complex(mart) - math.exp((r-q)*T)):.2e}")
    S1 = {}
    for option in ("put", "call"):
        cos12 = float(cos_price(sm, S0, K, T, option, N=2 ** 12, Lc=10.0))
        cos14 = float(cos_price(sm, S0, K, T, option, N=2 ** 14, Lc=12.0))
        mix, mix_err = mixture_price_bs(jm, S0, K, T, r, q, BASE.sigma, option)
        bsv = float(bs_price(S0, K, T, r, q, BASE.sigma, option))
        out(f"  {option}: COS(2^12,L=10) = {cos12:.8f}  COS(2^14,L=12) = {cos14:.8f}  mixture quadrature = {mix:.8f} (+-{mix_err:.0e})  "
            f"|COS-mixture| = {abs(cos14-mix):.1e};  BS without the event = {bsv:.8f}  (event premium {cos14-bsv:+.6f})")
        ref = cos14
        errs, hs, vals, rts = [], [], [], []
        for (M, N) in LADDER_S:
            res = ScheduledJumpSolver(BASE, jm, K, T, M, N, option=option).solve()
            v = float(res.price(S0))
            errs.append(abs(v - ref)); hs.append(res.dx); vals.append(v); rts.append(res.runtime)
            out(f"    M={M:4d} N={N:4d} dx={res.dx:.5f} L={res.L:.3f}  V={v:.8f}  |err|={abs(v-ref):.3e}  ({res.runtime:.2f}s)")
        ords = observed_orders(errs, hs)
        out(f"    observed orders: {[round(o, 2) for o in ords]}")
        S1[option] = dict(ref=ref, errs=errs, vals=vals, orders=ords, hs=hs)
    # parity
    pc = S1["call"]["vals"][-2] - S1["put"]["vals"][-2]
    out(f"  put-call parity at (1600,800): C - P = {pc:.8f}; S0 - K e^(-rT) = {S0 - K*math.exp(-r*T):.8f}; diff = {pc - (S0 - K*math.exp(-r*T)):+.2e}")
    # operator self checks
    out("  jump-condition operator self-checks (grid centered at ln K):")
    for M in (200, 400, 800, 1600):
        s = ScheduledJumpSolver(BASE, jm, K, T, M, M // 2, option="put")
        mc = s.P.mass_check(); me, mv = s.P.martingale_check()
        # quadrature accuracy: apply P to the exact European put value at tau_E and compare with the mixture integral
        tauE = s.tau_E
        Vexact = bs_price(s.sA.S, K, tauE, r, q, BASE.sigma, "put")
        PV = s.P.apply(Vexact, tauE)
        mix_tauE, _ = mixture_price_bs(jm, S0, K, tauE, r, q, BASE.sigma, "put")
        i0 = int(np.argmin(np.abs(s.sA.x - math.log(S0))))
        out(f"    M={M:4d} dx={s.dx:.5f} eta*dx={12*s.dx:.3f}: mass error {mc:.1e}; martingale (P e^x)/e^x - 1 max {me:.1e}; "
            f"|P[BS(tau_E)](lnK) - mixture| = {abs(PV[i0]-mix_tauE):.2e}")
    # orientation / compensation diagnostics
    s_asym = ScheduledJumpSolver(BASE, JUMP_ASYM, K, T, 800, 400, option="put")
    me_a, mv_a = s_asym.P.martingale_check()
    s_unc = ScheduledJumpSolver(BASE, jm, K, T, 800, 400, option="put", compensated=False)
    me_u, mv_u = s_unc.P.martingale_check()
    out(f"  asymmetric law (p=0.3, eta1=20, eta2=10): (P e^x)/e^x at lnK = {mv_a:.8f} (must be 1); a reflected kernel would give "
        f"E[e^-Z]/E[e^Z] = {JUMP_ASYM.mirrored().E_expZ/JUMP_ASYM.E_expZ:.6f}")
    out(f"  UNCOMPENSATED condition (kappa_E dropped), symmetric law: (P e^x)/e^x = {mv_u:.8f} = E[e^Z] = {jm.E_expZ:.8f}")
    vu_p = float(ScheduledJumpSolver(BASE, jm, K, T, 800, 400, option="put", compensated=False).solve().price(S0))
    vu_c = float(ScheduledJumpSolver(BASE, jm, K, T, 800, 400, option="call", compensated=False).solve().price(S0))
    out(f"    uncompensated (800,400): put {vu_p:.6f} call {vu_c:.6f}; C - P = {vu_c-vu_p:.6f} vs parity {S0 - K*math.exp(-r*T):.6f}: "
        f"violation {vu_c-vu_p-(S0-K*math.exp(-r*T)):+.4f} ~ S0 (E[e^Z]-1) = {S0*jm.kappa_lin:+.4f}; "
        f"compensated (800,400): put {S1['put']['vals'][2]:.6f} call {S1['call']['vals'][2]:.6f}")
    # t_E independence of the European price
    out("  European price must not depend on WHERE the announcement sits in (0,T) [(800,400) grid]:")
    for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
        jj = ScheduledJump(frac * T, 0.5, 12.0, 12.0)
        v = float(ScheduledJumpSolver(BASE, jj, K, T, 800, 400, option="put").solve().price(S0))
        out(f"    t_E/T = {frac:.2f}: V_put = {v:.8f}  (COS {S1['put']['ref']:.8f}, diff {v - S1['put']['ref']:+.2e})")
    # domain check
    r1 = ScheduledJumpSolver(BASE, jm, K, T, 800, 400, option="put")
    r2 = ScheduledJumpSolver(BASE, jm, K, T, 1600, 400, option="put", L=2 * r1.L)
    v1, v2 = float(r1.solve().price(S0)), float(r2.solve().price(S0))
    out(f"  domain check at dx fixed: L={r1.L:.3f} -> {r2.L:.3f} changes V_put(100) by {v2-v1:+.2e}")
    for jr in (4.0, 6.0, 8.0):
        rr = ScheduledJumpSolver(BASE, jm, K, T, 800, 400, option="put", jump_reach=jr)
        out(f"    jump_reach={jr:.0f}/eta at M=800 (dx changes with L): L={rr.L:.3f} dx={rr.dx:.5f} V={float(rr.solve().price(S0)):.8f} (err {float(rr.solve().price(S0))-S1['put']['ref']:+.2e})")
    out("")

    # ------------------------------------------------------------------ S2
    out("=" * 78)
    out("S2  Asymmetric announcement law p_E=0.3, eta1_E=20, eta2_E=10 (down-moves larger and likelier)")
    out("    implied-vol skew sign from FD vs COS; mirrored law (what a reflected kernel computes) for contrast")
    out("=" * 78)
    ja = JUMP_ASYM
    out(f"  E[Z] = {ja.cumulants()[0]:+.6f}  P(Z<0) = {1-ja.p:.2f}  mean down-move {1/ja.eta2:.3f}, mean up-move {1/ja.eta1:.3f}; "
        f"E[e^Z] = {ja.E_expZ:.6f}  kappa_E = {ja.kappa_E:+.6f}  skewness = {ja.cumulants()[2]/ja.cumulants()[1]**1.5:+.3f}")
    strikes = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
    S2 = {}
    for label, jj in (("correct (law of Z)", ja), ("mirrored (law of -Z)", ja.mirrored())):
        smj = ScheduledModel(BASE, jj)
        rows = []
        for Kk in strikes:
            opt = "put" if Kk <= 100.0 else "call"
            fd = float(ScheduledJumpSolver(BASE, jj, Kk, T, 800, 400, option=opt, x_center=math.log(S0)).solve().price(S0))
            cs = float(cos_price(smj, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
            rows.append((Kk, opt, fd, cs, implied_vol(fd, S0, Kk, T, r, q, opt), implied_vol(cs, S0, Kk, T, r, q, opt)))
        S2[label] = rows
        out(f"  {label}:  kappa_E = {jj.kappa_E:+.6f}")
        out("    K     type   FD(800,400)   COS           FD-COS     IV_FD    IV_COS")
        for Kk, opt, fd, cs, ivf, ivc in rows:
            out(f"    {Kk:5.0f} {opt:4s}  {fd:11.6f}  {cs:11.6f}  {fd-cs:+.2e}  {ivf:.5f}  {ivc:.5f}")
        iv = {row[0]: row[4] for row in rows}
        out(f"    skew IV(90 put) - IV(110 call) = {iv[90.0]-iv[110.0]:+.5f};  IV(95) - IV(105) = {iv[95.0]-iv[105.0]:+.5f}  "
            f"({'puts richer: negative skew, consistent with likelier/larger down-moves' if iv[90.0] > iv[110.0] else 'calls richer: POSITIVE skew'})")
    # also the symmetric law for reference
    rows = []
    for Kk in strikes:
        opt = "put" if Kk <= 100.0 else "call"
        cs = float(cos_price(sm, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
        rows.append((Kk, opt, math.nan, cs, math.nan, implied_vol(cs, S0, Kk, T, r, q, opt)))
    S2["symmetric (p=0.5, eta=12), COS only"] = rows
    out("  symmetric law for reference (COS): IV(90) = %.5f IV(100) = %.5f IV(110) = %.5f  (smile, no skew beyond the tiny drift effect)"
        % (rows[1][5], rows[3][5], rows[5][5]))
    out("")

    # ------------------------------------------------------------------ S3
    out("=" * 78)
    out("S3  American put with the scheduled jump vs European: early-exercise premium and boundary")
    out("    base case (sigma=0.25, r=0.04, T=9/252, t_E=T/2, p_E=0.5, eta_E=12), grid (1600,800)")
    out("=" * 78)
    S3 = {}
    cases = [("base r=0.04", BASE, jm),
             ("r=0.10 (visible premium)", Kou(sigma=0.25, lam=0.0, p=0.5, eta1=12.0, eta2=12.0, r=0.10, q=0.0), jm)]
    for label, mdl, jj in cases:
        am = ScheduledJumpSolver(mdl, jj, K, T, 1600, 800, option="put", american=True, record_boundary=True).solve()
        eu = ScheduledJumpSolver(mdl, jj, K, T, 1600, 800, option="put").solve()
        am_bs = ScheduledJumpSolver(mdl, ScheduledJump(-1.0, 0.5, 12.0, 12.0), K, T, 1600, 800, option="put",
                                    american=True, record_boundary=True, L=am.L).solve()
        eu_bs = float(bs_price(S0, K, T, mdl.r, q, mdl.sigma, "put"))
        eep = am.V - eu.V
        sel = (am.S > 60) & (am.S < 140)
        i_max = int(np.argmax(np.where(sel, eep, -1)))
        tau_b = np.array([b[0] for b in am.boundary]); Sb = np.array([b[1] for b in am.boundary])
        iE = np.where(np.abs(tau_b - am.info["tau_E"]) < 1e-12)[0]
        S_minus = Sb[iE[0]] if iE.size else math.nan   # last record of leg A: tau_E^- (calendar t_E^+)
        S_plus = Sb[iE[-1]] if iE.size > 1 else math.nan  # record after the condition: tau_E^+ (calendar t_E^-)
        tau_bs = np.array([b[0] for b in am_bs.boundary]); Sb_bs = np.array([b[1] for b in am_bs.boundary])
        out(f"  {label}:")
        out(f"    ATM: European {float(eu.price(S0)):.6f} (COS {float(cos_price(ScheduledModel(mdl, jj), S0, K, T, 'put', N=2**14, Lc=12.0)):.6f})  "
            f"American {float(am.price(S0)):.6f}  EEP {float(am.price(S0)-eu.price(S0)):.6f};  no-event BS put {eu_bs:.6f}, no-event American {float(am_bs.price(S0)):.6f} "
            f"(EEP {float(am_bs.price(S0))-eu_bs:.6f})")
        for Sx in (85.0, 90.0, 95.0, 100.0, 105.0):
            out(f"    S={Sx:5.1f}: V_eu {float(eu.price(Sx)):9.6f}  V_am {float(am.price(Sx)):9.6f}  EEP {float(am.price(Sx)-eu.price(Sx)):.6f}   "
                f"no-event EEP {float(am_bs.price(Sx)) - float(bs_price(Sx, K, T, mdl.r, q, mdl.sigma, 'put')):.6f}")
        out(f"    EEP at S=60 (exercise region at t=0): {float(am.price(60.0)-eu.price(60.0)):.6f}; deep-ITM asymptote K(1-e^(-rT)) - embedded call = {K*(1-math.exp(-mdl.r*T)):.6f} - ...")
        out(f"    exercise boundary S*(tau) [grid resolution dx = {am.dx:.5f} -> +-{S0*am.dx:.2f} in S; grid floor S_min = {am.S[0]:.2f}]:")
        out(f"      tau = T (today, t=0):            S* = {Sb[-1]:.3f}   (no-event American: {Sb_bs[-1]:.3f})")
        out(f"      tau_E^+ (t_E^-, just BEFORE announcement): S* = {S_plus:.3f}  (nan = exercise region empty on the grid)")
        out(f"      tau_E^- (t_E^+, just AFTER announcement):  S* = {S_minus:.3f}   (no-event at the same tau: {Sb_bs[np.argmin(np.abs(tau_bs - am.info['tau_E']))]:.3f})")
        # continuation vs payoff at tau_E
        Vc, Vp = am.info["V_cont"], am.info["V_pre"]
        gg = np.maximum(K - am.S, 0.0)
        exer = np.where(Vc < gg - 1e-12)[0]
        out(f"      at t_E^- the continuation value is below the payoff for S <= {am.S[exer.max()]:.3f}" if exer.size else
            "      at t_E^- the continuation value is nowhere below the payoff: min over the grid of (V_cont - g) = %+.2e" % float(np.min(Vc - gg)))
        out("      (expected: V(.,t_E^+) >= (K - S)^+ is convex and E[S_{t_E} | S_{t_E^-}] = S_{t_E^-} (compensated jump), so by Jensen")
        out("       E[V(S_{t_E}, t_E^+)] >= K - S_{t_E^-}: the projection AT the announcement instant is never active for a vanilla put/call;")
        out("       exercise before the announcement happens only in the interval where forgone interest r K dt beats the event optionality,")
        out("       which is why S*(t) falls to the grid floor as t -> t_E^- and jumps back to the no-event boundary at t_E^+)")
        out(f"      V(t_E^-) - V(t_E^+) at S=100: {Vc[1600//2] - Vp[1600//2]:+.6f} (value of the announcement optionality at the ATM node)")
        S3[label] = dict(am=am, eu=eu, am_bs=am_bs, tau_b=tau_b, Sb=Sb, tau_bs=tau_bs, Sb_bs=Sb_bs, mdl=mdl)
    # American convergence ladder (base case) with the restart after the jump condition
    out("  American put convergence (base case, ATM), Ikonen-Toivanen splitting restarted with 4 Rannacher half steps after the condition:")
    vals, hs = [], []
    for (M, N) in LADDER_S:
        res = ScheduledJumpSolver(BASE, jm, K, T, M, N, option="put", american=True).solve()
        vals.append(float(res.price(S0))); hs.append(res.dx)
        out(f"    M={M:4d} N={N:4d}  V_am = {vals[-1]:.8f}  ({res.runtime:.2f}s)")
    diffs = np.diff(vals)
    out(f"    successive differences: {['%.2e' % d for d in diffs]}  ratios (4 = 2nd order): {[round(float(diffs[k]/diffs[k+1]), 2) for k in range(len(diffs)-1)]}")
    rich = (4 * vals[-1] - vals[-2]) / 3
    out(f"    Richardson(3200,1600;1600,800) = {rich:.6f}; PSOR cross-check at (400,200): "
        f"{float(ScheduledJumpSolver(BASE, jm, K, T, 400, 200, option='put', american=True, lcp_method='psor').solve().price(S0)):.6f} vs IT {vals[1]:.6f}")
    out("")

    # ------------------------------------------------------------------ S4
    out("=" * 78)
    out("S4  Price dependence on t_E placement and on the announcement-move scale (ATM, grid (1600,800))")
    out("=" * 78)
    out("  (a) t_E placement, symmetric law eta_E=12. 'past' = announcement before the option's life, 'after expiry' = t_E > T.")
    out("      t_E (days)  in life  Eur put FD   Eur put ref   Eur call FD   Am put FD   EEP       IV(eu put)  event prem.(eu put)")
    bs_put = float(bs_price(S0, K, T, r, q, BASE.sigma, "put"))
    S4a = []
    for tE_days in (-1.0, 0.5, 1.0, 2.0, 4.5, 7.0, 8.5, 10.0, 12.0):
        jj = ScheduledJump(tE_days / 252.0, 0.5, 12.0, 12.0)
        smj = ScheduledModel(BASE, jj)
        ep = float(ScheduledJumpSolver(BASE, jj, K, T, 1600, 800, option="put").solve().price(S0))
        ec = float(ScheduledJumpSolver(BASE, jj, K, T, 1600, 800, option="call").solve().price(S0))
        ap = float(ScheduledJumpSolver(BASE, jj, K, T, 1600, 800, option="put", american=True).solve().price(S0))
        ref = float(cos_price(smj, S0, K, T, "put", N=2 ** 14, Lc=12.0)) if smj.in_life(T) else bs_put
        iv = implied_vol(ep, S0, K, T, r, q, "put")
        inl = "yes" if smj.in_life(T) else "no "
        out(f"      {tE_days:6.1f}      {inl}    {ep:10.6f}   {ref:10.6f}    {ec:10.6f}   {ap:10.6f}  {ap-ep:.6f}  {iv:.5f}     {ep-bs_put:+.6f}")
        S4a.append((tE_days, ep, ref, ec, ap, iv))
    out(f"      (BS without event: put {bs_put:.6f}, IV = sigma = {BASE.sigma:.4f}; the European price is flat in t_E inside (0,T) and equals BS outside)")
    out("  (b) announcement-move scale at t_E = T/2 (symmetric law): 1/eta_E = mean |move|")
    out("      eta_E   E|Z|    sd(Z)   kappa_E     Eur put     Eur call    straddle  straddle/S0  IV(ATM)  Am put     EEP       straddle/(S0 E|Z|)")
    S4b = []
    for eta in (math.inf, 50.0, 25.0, 12.0, 8.0, 6.0):
        if math.isinf(eta):
            ep, ec = bs_put, float(bs_price(S0, K, T, r, q, BASE.sigma, "call"))
            ap = float(ScheduledJumpSolver(BASE, ScheduledJump(-1.0, 0.5, 12.0, 12.0), K, T, 1600, 800, option="put", american=True).solve().price(S0))
            mabs, sdz, kE = 0.0, 0.0, 0.0
        else:
            jj = ScheduledJump(T / 2, 0.5, eta, eta)
            ep = float(ScheduledJumpSolver(BASE, jj, K, T, 1600, 800, option="put").solve().price(S0))
            ec = float(ScheduledJumpSolver(BASE, jj, K, T, 1600, 800, option="call").solve().price(S0))
            ap = float(ScheduledJumpSolver(BASE, jj, K, T, 1600, 800, option="put", american=True).solve().price(S0))
            mabs, sdz, kE = jj.mean_abs, math.sqrt(jj.var), jj.kappa_E
        iv = implied_vol(ep, S0, K, T, r, q, "put")
        st = ep + ec
        ratio = st / (S0 * mabs) if mabs > 0 else math.nan
        out(f"      {eta:5.0f}  {mabs:.4f}  {sdz:.4f}  {kE:+.6f}  {ep:10.6f}  {ec:10.6f}  {st:9.6f}  {st/S0:.5f}     {iv:.5f}  {ap:9.6f}  {ap-ep:.6f}  {ratio:.4f}")
        S4b.append((eta, mabs, ep, ec, iv, ap))
    out("      (for a pure diffusion ATM straddle/S0 ~ 0.8 sigma sqrt(T); the straddle-implied move 'straddle/S0' is the market's E|move| proxy)")
    out("")

    # ------------------------------------------------------------------ S5
    out("=" * 78)
    out("S5  Same total variance of ln S_T: (a) scheduled jump, (b) Poisson-Kou with lambda T = 1, (c) BS with inflated sigma")
    out("=" * 78)
    lam_b = 1.0 / T
    kou_b = Kou(sigma=BASE.sigma, lam=lam_b, p=0.5, eta1=12.0, eta2=12.0, r=r, q=q)
    var_a = sm.total_log_variance(T)
    var_b = kou_b.cumulants(T)[1]
    sig_c = math.sqrt(var_a / T)
    bs_c = Kou(sigma=sig_c, lam=0.0, p=0.5, eta1=12.0, eta2=12.0, r=r, q=q)
    out(f"  (a) sigma={BASE.sigma}, one jump Z~DE(0.5,12,12) at t_E=T/2:  Var ln S_T = {var_a:.6f}  (sigma^2 T = {BASE.sigma**2*T:.6f} + Var Z = {jm.var:.6f}); c4 = {sm.cumulants(T)[2]:.3e}")
    out(f"  (b) Kou sigma={BASE.sigma}, lambda = 1/T = {lam_b:.3f}/yr (lambda T = 1), same DE law:  Var ln S_T = {var_b:.6f}; c4 = {kou_b.cumulants(T)[2]:.3e};  "
        f"P(0 jumps) = {math.exp(-1):.3f}, P(1) = {math.exp(-1):.3f}, P(>=2) = {1-2*math.exp(-1):.3f}; kappa = {kou_b.kappa:.6f}")
    out(f"  (c) Black-Scholes with sigma_inflated = sqrt(Var/T) = {sig_c:.6f}; c4 = 0")
    excess_a = sm.cumulants(T)[2] / var_a ** 2
    excess_b = kou_b.cumulants(T)[2] / var_b ** 2
    out(f"  excess kurtosis of ln S_T: (a) {excess_a:.3f}  (b) {excess_b:.3f}  (c) 0   [(b)-(a) = {excess_b-excess_a:.3f}: the Poisson count adds variance-of-variance]")
    out("  European (COS / closed form) and American (FD (1600,800), Ikonen-Toivanen) prices and BS implied vols, S0 = 100:")
    out("      K    type   (a) sched. jump      (b) Poisson-Kou      (c) BS inflated      | American put FD: (a)      (b)      (c)     [EEP a/b/c]")
    out("                  price     IV         price     IV         price     IV")
    S5 = {}
    smiles = {"a": [], "b": [], "c": []}
    for Kk, opt in ((90.0, "put"), (100.0, "put"), (100.0, "call"), (110.0, "call")):
        pa = float(cos_price(sm, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
        pb = float(cos_price(kou_b, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
        pcx = float(bs_price(S0, Kk, T, r, q, sig_c, opt))
        iva, ivb, ivc = (implied_vol(v, S0, Kk, T, r, q, opt) for v in (pa, pb, pcx))
        # FD European cross-checks for (a) and (b)
        fa = float(ScheduledJumpSolver(BASE, jm, Kk, T, 1600, 800, option=opt, x_center=math.log(S0)).solve().price(S0))
        fb = float(KouIMEXSolver(kou_b, Kk, T, 1600, 800, option=opt, x_center=math.log(S0), L=sm_L(kou_b, T)).solve().price(S0))
        line = f"    {Kk:5.0f}  {opt:4s}  {pa:9.6f}  {iva:.5f}   {pb:9.6f}  {ivb:.5f}   {pcx:9.6f}  {ivc:.5f}"
        if opt == "put":
            aa = float(ScheduledJumpSolver(BASE, jm, Kk, T, 1600, 800, option="put", american=True, x_center=math.log(S0)).solve().price(S0))
            ab = float(KouIMEXSolver(kou_b, Kk, T, 1600, 800, option="put", american=True, x_center=math.log(S0), L=sm_L(kou_b, T)).solve().price(S0))
            ac = float(KouIMEXSolver(bs_c, Kk, T, 1600, 800, option="put", american=True, x_center=math.log(S0)).solve().price(S0))
            line += f"   | {aa:9.6f} {ab:9.6f} {ac:9.6f}  [{aa-pa:.4f}/{ab-pb:.4f}/{ac-pcx:.4f}]"
        out(line)
        out(f"           FD European cross-check: (a) FD-COS {fa-pa:+.1e}  (b) FD-COS {fb-pb:+.1e}")
        S5[(Kk, opt)] = dict(a=(pa, iva), b=(pb, ivb), c=(pcx, ivc))
    # smiles across strikes (European, COS/BS)
    Ks = np.arange(80.0, 120.01, 1.0)
    for Kk in Ks:
        opt = "put" if Kk <= S0 else "call"
        smiles["a"].append(implied_vol(float(cos_price(sm, S0, Kk, T, opt, N=2 ** 14, Lc=12.0)), S0, Kk, T, r, q, opt))
        smiles["b"].append(implied_vol(float(cos_price(kou_b, S0, Kk, T, opt, N=2 ** 14, Lc=12.0)), S0, Kk, T, r, q, opt))
        smiles["c"].append(sig_c)
    out(f"  IV smile (European, COS): K=80/90/100/110/120 -> (a) {' '.join('%.4f' % smiles['a'][int(k)] for k in (0, 10, 20, 30, 40))}; "
        f"(b) {' '.join('%.4f' % smiles['b'][int(k)] for k in (0, 10, 20, 30, 40))}; (c) flat {sig_c:.4f}")
    # terminal densities of ln(S_T/S0)
    y = np.linspace(-1.0, 1.0, 2001)
    fa = density_from_cf(lambda u: sm.cf_logreturn(u, T), y)
    fb = density_from_cf(lambda u: kou_b.cf_logreturn(u, T), y)
    fc = density_from_cf(lambda u: bs_c.cf_logreturn(u, T), y)
    i0 = int(np.argmin(np.abs(y)))

    def prob(f, lo, hi):      # P(lo < Y < hi) by trapezoid on the contiguous slice
        m = (y >= lo) & (y <= hi)
        return float(np.trapezoid(f[m], y[m]))

    out(f"  terminal densities (CF inversion on [-1,1]) integrate to: (a) {prob(fa,-1,1):.5f} (b) {prob(fb,-1,1):.5f} (c) {prob(fc,-1,1):.5f}; "
        f"density at 0: (a) {fa[i0]:.3f} (b) {fb[i0]:.3f} (c) {fc[i0]:.3f}")
    for thr in (0.05, 0.10, 0.20):
        out(f"  P(|ln S_T/S0| > {thr:.2f}): (a) {prob(fa,-1,-thr)+prob(fa,thr,1):.4f} (b) {prob(fb,-1,-thr)+prob(fb,thr,1):.4f} (c) {prob(fc,-1,-thr)+prob(fc,thr,1):.4f}")
    out(f"  P(|ln S_T/S0| < 0.02): (a) {prob(fa,-0.02,0.02):.4f} (b) {prob(fb,-0.02,0.02):.4f} (c) {prob(fc,-0.02,0.02):.4f}")
    out("  reading: (b) spends e^-1 = 37% of its mass on 'no earnings move' (narrow diffusion core) and 26% on two or more moves (fat shoulders);")
    out("           (a) has exactly one move: a single Laplace-like hump; (c) spreads the same variance as a Gaussian -> highest ATM, thinnest tails.")
    out("")

    # ------------------------------------------------------------- figures
    out.save()
    try:
        make_figures(S1, S2, S3, S4b, smiles, Ks, (y, fa, fb, fc), sig_c, out)
    except Exception as exc:  # noqa: BLE001
        import traceback
        out(f"  FIGURES FAILED: {exc!r}")
        out(traceback.format_exc())
    out(f"total runtime {time.perf_counter() - T_start:.1f} s")
    out.save()
    print(f"\nwrote {out.path}")


def sm_L(model: Kou, T):
    """Grid half-width used for the Poisson-Kou comparison runs (reference default)."""
    return 6.0 * model.sigma * math.sqrt(T) + (4.0 / min(model.eta1, model.eta2) if model.lam > 0 else 0.0)


def make_figures(S1, S2, S3, S4b, smiles, Ks, dens, sig_c, out):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.8,
                         "axes.spines.top": False, "axes.spines.right": False})
    # ---- S1 convergence
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    Ms = [m for m, _ in LADDER_S]
    ax.loglog(Ms, S1["put"]["errs"], "o-", color=COLORS[0], label="European put", ms=5)
    ax.loglog(Ms, S1["call"]["errs"], "s-", color=COLORS[1], label="European call", ms=5)
    ref = np.array(Ms, float)
    ax.loglog(ref, S1["put"]["errs"][0] * (ref / Ms[0]) ** -2, "k:", lw=1, label="slope -2")
    ax.set_xlabel("M (space intervals; N = M/2 time steps, two legs)")
    ax.set_ylabel("|FD - COS| at S = K = 100")
    ax.set_title("Scheduled jump at t_E = T/2: IMEX-CNAB convergence")
    ax.legend(frameon=False)
    _save_fig(fig, "fig_scheduled_convergence.png", out)

    # ---- S2 skew
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for k, (label, rows) in enumerate(S2.items()):
        Kk = [row[0] for row in rows]
        ivc = [row[5] for row in rows]
        ivf = [row[4] for row in rows]
        ax.plot(Kk, ivc, "-", color=COLORS[k], label=f"{label} (COS)")
        if np.all(np.isfinite(ivf)):
            ax.plot(Kk, ivf, "o", color=COLORS[k], ms=6, mfc="white", label=f"{label} (FD 800x400)")
    ax.set_xlabel("strike K (S0 = 100); puts for K <= 100, calls above")
    ax.set_ylabel("Black-Scholes implied volatility")
    ax.set_title("Announcement law p=0.3, eta1=20, eta2=10: skew orientation")
    ax.legend(frameon=False, fontsize=8)
    _save_fig(fig, "fig_scheduled_skew.png", out)

    # ---- S3 American
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.4))
    for row, (label, d) in zip(axes, S3.items()):
        am, eu, am_bs = d["am"], d["eu"], d["am_bs"]
        a1, a2 = row
        S = am.S
        sel = (S > 70) & (S < 130)
        a1.plot(S[sel], am.V[sel] - eu.V[sel], color=COLORS[1], label="with scheduled jump")
        bsv = bs_price(S[sel], 100.0, T_BASE, d["mdl"].r, 0.0, d["mdl"].sigma, "put")
        a1.plot(S[sel], am_bs.V[sel] - bsv, color=COLORS[0], ls="--", label="no event (same sigma)")
        a1.set_xlabel("S (t = 0)"); a1.set_ylabel("early-exercise premium  V_am - V_eu")
        a1.set_title(f"EEP, {label}")
        a1.legend(frameon=False, fontsize=8)
        t_cal = T_BASE - d["tau_b"]
        a2.plot(t_cal * 252, d["Sb"], ".", color=COLORS[1], ms=3, label="with scheduled jump")
        a2.plot((T_BASE - d["tau_bs"]) * 252, d["Sb_bs"], "-", color=COLORS[0], lw=1.2, label="no event")
        a2.axvline(JUMP_SYM.t_E * 252, color="#777777", lw=1, ls=":")
        a2.text(JUMP_SYM.t_E * 252, np.nanmin(d["Sb"]) if np.any(np.isfinite(d["Sb"])) else 90, "  t_E", color="#555555")
        a2.set_xlabel("calendar time t (business days from today)")
        a2.set_ylabel("early-exercise boundary S*(t)")
        a2.set_title(f"Exercise boundary, {label} (dx = {am.dx:.4f})")
        a2.legend(frameon=False, fontsize=8)
    _save_fig(fig, "fig_scheduled_american.png", out)

    # ---- S5 densities and smiles
    y, fa, fb, fc = dens
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    a1.plot(y, fa, color=COLORS[0], label="(a) scheduled jump")
    a1.plot(y, fb, color=COLORS[1], label="(b) Poisson-Kou, lambda T = 1")
    a1.plot(y, fc, color=COLORS[2], label=f"(c) BS, sigma = {sig_c:.3f}")
    a1.set_xlim(-0.35, 0.35)
    a1.set_xlabel("ln(S_T / S0)"); a1.set_ylabel("density")
    a1.set_title("Terminal log-return density, same variance")
    a1.legend(frameon=False, fontsize=8)
    a2.plot(Ks, smiles["a"], color=COLORS[0], label="(a) scheduled jump")
    a2.plot(Ks, smiles["b"], color=COLORS[1], label="(b) Poisson-Kou, lambda T = 1")
    a2.plot(Ks, smiles["c"], color=COLORS[2], label="(c) BS inflated sigma")
    a2.set_xlabel("strike K (S0 = 100)"); a2.set_ylabel("Black-Scholes implied volatility")
    a2.set_title("European implied-vol smile, T = 9/252")
    a2.legend(frameon=False, fontsize=8)
    _save_fig(fig, "fig_scheduled_models.png", out)


if __name__ == "__main__":
    run_all()
