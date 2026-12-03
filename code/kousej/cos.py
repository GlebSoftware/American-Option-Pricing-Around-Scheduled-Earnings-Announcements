r"""COS European pricer (Fang and Oosterlee, 2008) for any model exposing ``cf_logreturn`` and ``cumulants``.

With :math:`x=\ln(S_0/K)`, truncation range :math:`[a,b] = c_1 \mp L_c\sqrt{c_2+\sqrt{c_4}}` and
:math:`u_k = k\pi/(b-a)`, the European put is

.. math::

    V(S_0) \approx e^{-rT}\sum_{k=0}^{N-1}{}' \,\mathrm{Re}\!\left[\phi(u_k)\,e^{\mathrm i u_k(x-a)}\right] V_k,
    \qquad V_k = \frac{2K}{b-a}\bigl(-\chi_k(a,0) + \psi_k(a,0)\bigr),

where :math:`\chi_k,\psi_k` are the cosine coefficients of :math:`e^y` and :math:`1` on an interval and the
prime halves the :math:`k=0` term.  Calls are priced through put-call parity
:math:`C = P + S_0e^{-qT} - Ke^{-rT}` because the direct cosine expansion of the exponentially growing call
payoff loses about :math:`10^{-3}` on the truncated interval (Fang and Oosterlee recommend parity).

The pricer is vectorized over spots and strikes (broadcast against each other).  The characteristic
function is evaluated once per call; only the strike-dependent factor :math:`K e^{\mathrm i u_k x}` varies.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .model import normalize_kind

__all__ = ["cos_price", "cos_truncation", "density_from_cf"]


def cos_truncation(model, T: float, Lc: float = 10.0) -> tuple[float, float]:
    r"""Cumulant-based truncation interval :math:`[a,b] = c_1 \mp L_c\sqrt{c_2+\sqrt{c_4}}`."""
    c1, c2, _, c4 = model.cumulants(T)
    half = Lc * math.sqrt(c2 + math.sqrt(c4))
    return c1 - half, c1 + half


def cos_price(model, S0, K, T: float, kind: str = "put", N: int = 2 ** 12, Lc: float = 10.0,
              call_via_parity: bool = True):
    r"""European option price by the COS method.

    Parameters
    ----------
    model : object with ``cf_logreturn(u, T)``, ``cumulants(T) -> (c1, c2, c3, c4)``, ``r`` and ``q``
        (:class:`~kousej.model.Kou`, :class:`~kousej.model.KouSEJ`, or any duck-typed stand-in).
    S0, K : spot(s) and strike(s); scalars or arrays that broadcast against each other.
    T : time to maturity (same unit as the model's rates).
    kind : ``'put'`` or ``'call'`` (case-insensitive).
    N : number of cosine terms.
    Lc : truncation width multiplier.
    call_via_parity : price calls as ``put + S0 e^{-qT} - K e^{-rT}`` (recommended).

    Returns
    -------
    float if both ``S0`` and ``K`` are scalars, else ``ndarray`` of the broadcast shape.
    """
    kind = normalize_kind(kind)
    S0a = np.asarray(S0, dtype=float)
    Ka = np.asarray(K, dtype=float)
    scalar = S0a.ndim == 0 and Ka.ndim == 0
    S0b, Kb = np.broadcast_arrays(np.atleast_1d(S0a), np.atleast_1d(Ka))
    shape = S0b.shape
    S0f, Kf = S0b.ravel(), Kb.ravel()

    if kind == "call" and call_via_parity:
        put = cos_price(model, S0f, Kf, T, "put", N, Lc)
        val = np.atleast_1d(put) + S0f * math.exp(-model.q * T) - Kf * math.exp(-model.r * T)
        return float(val[0]) if scalar else val.reshape(shape)

    a, b = cos_truncation(model, T, Lc)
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

    if kind == "put":
        base = -chi(a, 0.0) + psi(a, 0.0)
    else:
        base = chi(0.0, b) - psi(0.0, b)
    Vk = (2.0 / (b - a) * Kf)[:, None] * base[None, :]          # (n, N): K-scaled payoff coefficients
    phi = model.cf_logreturn(u, T)
    x = np.log(S0f / Kf)
    E = np.exp(1j * np.outer(x - a, u))                          # (n, N)
    terms = np.real(E * phi[None, :]) * Vk
    terms[:, 0] *= 0.5
    val = math.exp(-model.r * T) * terms.sum(axis=1)
    return float(val[0]) if scalar else val.reshape(shape)


def density_from_cf(cf: Callable, y, umax: float = 1200.0, du: float = 0.25):
    r"""Density by Fourier inversion, :math:`f(y) = \frac{1}{2\pi}\int e^{-\mathrm i u y}\phi(u)\,du`,
    trapezoid rule on a symmetric ``u`` grid (adequate for smooth, fast-decaying :math:`\phi`)."""
    y = np.asarray(y, dtype=float)
    u = np.arange(-umax, umax + du, du)
    phi = cf(u)
    out = np.empty_like(y)
    chunk = 256
    for s in range(0, len(y), chunk):
        yy = y[s:s + chunk]
        E = np.exp(-1j * np.outer(yy, u))
        out[s:s + chunk] = np.real(E @ phi) * du / (2 * math.pi)
    return out
