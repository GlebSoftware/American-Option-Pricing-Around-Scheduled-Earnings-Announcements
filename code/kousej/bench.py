r"""Benchmarks: Black-Scholes price and Greeks, CRR binomial, Dubinsky-Johannes event-variance price,
Black-Scholes implied volatility, and the :math:`\lambda=0` mixture benchmark for the scheduled jump.

All functions take rates per year and times in years (any consistent unit works), a continuous dividend
yield ``q``, and accept ``'put'``/``'call'`` case-insensitively.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from .model import ScheduledJump, normalize_kind

__all__ = ["bs_price", "bs_greeks", "implied_vol", "crr_price", "crr_american", "dj_price", "dj_decompose",
           "mixture_price_bs"]


# =============================================================================
# Black-Scholes
# =============================================================================
def _d1d2(S, K, T, r, q, sigma):
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    return S, K, sigma, sqT, d1, d2


def bs_price(S, K, T: float, r: float, q: float, sigma, kind: str = "put"):
    r"""Black-Scholes(-Merton) price with dividend yield,

    .. math:: C = Se^{-qT}\Phi(d_1) - Ke^{-rT}\Phi(d_2),\qquad P = Ke^{-rT}\Phi(-d_2) - Se^{-qT}\Phi(-d_1),

    :math:`d_{1,2} = [\ln(S/K) + (r-q\pm\sigma^2/2)T]/(\sigma\sqrt T)`.  Vectorized over ``S``, ``K``, ``sigma``.
    The argument order is ``S, K, T, r, q, sigma, kind``; the vectorized ``kousej.data.bs_price`` takes
    ``S, K, T, r, sigma, is_call, q`` instead (``kousej.data.bs_price_vec`` takes them as keywords).
    """
    kind = normalize_kind(kind)
    S = np.asarray(S, dtype=float)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T: float, r: float, q: float, sigma, kind: str = "put") -> Dict[str, np.ndarray]:
    r"""Black-Scholes price and Greeks (``delta``, ``gamma``, ``vega``, ``theta``, ``rho``) with dividend yield.

    ``theta`` is :math:`\partial V/\partial t` (per year, negative for long vanilla positions), ``vega`` and
    ``rho`` are per unit of :math:`\sigma` and :math:`r` (not per percent).
    """
    kind = normalize_kind(kind)
    S, K, sigma, sqT, d1, d2 = _d1d2(S, K, T, r, q, sigma)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    pdf1 = norm.pdf(d1)
    gamma = eq * pdf1 / (S * sigma * sqT)
    vega = S * eq * pdf1 * sqT
    if kind == "call":
        price = S * eq * norm.cdf(d1) - K * er * norm.cdf(d2)
        delta = eq * norm.cdf(d1)
        theta = (-S * eq * pdf1 * sigma / (2 * sqT) - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1))
        rho = K * T * er * norm.cdf(d2)
    else:
        price = K * er * norm.cdf(-d2) - S * eq * norm.cdf(-d1)
        delta = -eq * norm.cdf(-d1)
        theta = (-S * eq * pdf1 * sigma / (2 * sqT) + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1))
        rho = -K * T * er * norm.cdf(-d2)
    return dict(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float = 0.0, kind: str = "put",
                lo: float = 1e-6, hi: float = 20.0) -> float:
    """Black-Scholes implied volatility by Brent's method on ``[lo, hi]``.

    Returns ``nan`` when the price is at or below the European lower bound (no root) or no bracket exists.
    """
    kind = normalize_kind(kind)
    fwd = S * math.exp(-q * T) - K * math.exp(-r * T)
    intrinsic = max(0.0, fwd if kind == "call" else -fwd)
    if not np.isfinite(price) or price <= intrinsic + 1e-12:
        return math.nan

    def f(s):
        return float(bs_price(S, K, T, r, q, s, kind)) - price

    try:
        return brentq(f, lo, hi, xtol=1e-12, maxiter=500)
    except ValueError:
        return math.nan


# =============================================================================
# CRR binomial tree
# =============================================================================
def crr_price(S0: float, K: float, T: float, r: float, q: float, sigma: float, n: int, kind: str = "put",
              american: bool = True) -> float:
    r"""Cox-Ross-Rubinstein binomial price, vectorized backward induction over the tree levels.

    :math:`u = e^{\sigma\sqrt{\Delta t}}`, :math:`d = 1/u`, :math:`p_u = (e^{(r-q)\Delta t} - d)/(u-d)`; at each node
    the American value is :math:`\max(e^{-r\Delta t}[p_uV_u + (1-p_u)V_d],\ \varphi(S))`.
    """
    kind = normalize_kind(kind)
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    pu = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(n + 1)
    S = S0 * u ** (2 * j - n)
    if kind == "put":
        V = np.maximum(K - S, 0.0)
        for _ in range(n):
            S = S[:-1] * u
            cont = disc * (pu * V[1:] + (1.0 - pu) * V[:-1])
            V = np.maximum(cont, K - S) if american else cont
    else:
        V = np.maximum(S - K, 0.0)
        for _ in range(n):
            S = S[:-1] * u
            cont = disc * (pu * V[1:] + (1.0 - pu) * V[:-1])
            V = np.maximum(cont, S - K) if american else cont
    return float(V[0])


def crr_american(S0: float, K: float, T: float, r: float, q: float, sigma: float, n: int,
                 kind: str = "put") -> float:
    """American CRR price (``crr_price`` with ``american=True``)."""
    return crr_price(S0, K, T, r, q, sigma, n, kind, american=True)


# =============================================================================
# Dubinsky-Johannes: Black-Scholes with an announcement variance
# =============================================================================
def dj_price(S, K, T: float, r: float, q: float, sigma: float, sigma_J: float, kind: str = "put"):
    r"""Dubinsky-Johannes price: Black-Scholes with total variance :math:`\sigma^2T + \sigma_J^2`,
    i.e. with :math:`\sigma_{\mathrm{tot}} = \sqrt{\sigma^2 + \sigma_J^2/T}` (a normally distributed
    announcement jump of variance :math:`\sigma_J^2` inside the option's life)."""
    sig_tot = math.sqrt(sigma ** 2 + sigma_J ** 2 / T)
    return bs_price(S, K, T, r, q, sig_tot, kind)


def dj_decompose(iv_short: float, T_short: float, iv_long: float, T_long: float, *,
                 return_var: bool = False):
    r"""Two-expiry decomposition of implied variances into diffusion and event components,

    .. math:: \sigma^2 = \frac{\sigma_{L}^2T_L - \sigma_{S}^2T_S}{T_L - T_S},\qquad
              \sigma_J^2 = \sigma_S^2T_S - \sigma^2T_S ,

    both expiries containing the announcement.  Returns ``(sigma, sigma_J2)`` (with ``return_var=True``:
    ``(sigma, sigma_J2, var)``, ``var`` the signed diffusion variance of the first formula).

    Convention.  ``sigma_J2`` is computed from the signed ``var``, so ``var * T_short + sigma_J2 ==
    iv_short**2 * T_short`` holds exactly; ``sigma = sqrt(max(var, 0))``.  ``var`` is negative only when the total
    implied variance falls with maturity (:math:`\sigma_L^2T_L < \sigma_S^2T_S`, a calendar arbitrage in the
    quotes); then ``sigma`` is 0 and ``sigma**2 * T_short + sigma_J2`` exceeds ``iv_short**2 * T_short`` by
    ``|var| * T_short``.  ``sigma_J2`` itself is negative when the short expiry carries less variance per unit of
    time than the long one.  The caller decides how to treat either case.
    """
    if T_long <= T_short:
        raise ValueError("T_long must exceed T_short")
    var = (iv_long ** 2 * T_long - iv_short ** 2 * T_short) / (T_long - T_short)
    sigma = math.sqrt(max(var, 0.0))
    sigma_J2 = iv_short ** 2 * T_short - var * T_short
    if return_var:
        return sigma, sigma_J2, var
    return sigma, sigma_J2


# =============================================================================
# lambda = 0 benchmark for the scheduled jump: mixture of Black-Scholes prices
# =============================================================================
def mixture_price_bs(jump: ScheduledJump, S0: float, K: float, T: float, r: float, q: float, sigma: float,
                     kind: str = "put", compensated: bool = True) -> tuple[float, float]:
    r"""European price with one scheduled jump and no background jumps,

    .. math:: V = \int_{\mathbb R} \mathrm{BS}(S_0e^{z-\kappa_E}, K, T)\, f_E(z)\,dz,

    by adaptive quadrature split at :math:`z=0`.  Returns ``(value, quadrature error estimate)``.
    """
    kind = normalize_kind(kind)
    kE = jump.kappa_E if compensated else 0.0

    def integrand(z):
        return float(bs_price(S0 * math.exp(z - kE), K, T, r, q, sigma, kind)) * float(jump.pdf(z))

    zmax = 50.0 / min(jump.eta1, jump.eta2)       # tail mass beyond is e^{-50}
    lo, elo = quad(integrand, -zmax, 0.0, epsabs=1e-13, epsrel=1e-12, limit=400)
    hi, ehi = quad(integrand, 0.0, zmax, epsabs=1e-13, epsrel=1e-12, limit=400)
    return lo + hi, elo + ehi
