r"""Model definitions: Kou jump-diffusion, scheduled announcement jump, and their composition.

Risk-neutral dynamics away from the announcement (dividend yield :math:`q`)

.. math::

    \frac{dS_t}{S_{t-}} = (r - q - \lambda\kappa)\,dt + \sigma\,dW_t + d\sum_{k\le N_t}(e^{Y_k}-1),
    \qquad Y \sim \mathrm{DE}(p,\eta_1,\eta_2),

with density :math:`f_Y(y) = p\eta_1 e^{-\eta_1 y}\mathbf 1_{y\ge 0} + (1-p)\eta_2 e^{\eta_2 y}\mathbf 1_{y<0}`,
:math:`\eta_1>1`, :math:`\eta_2>0`, and :math:`\kappa = \mathbb E[e^Y]-1 = p/(\eta_1-1) - (1-p)/(\eta_2+1)`.

Scheduled announcement at the known time :math:`t_E`:

.. math::

    S_{t_E} = S_{t_E-}\exp(Z - \kappa_E),\qquad Z\sim\mathrm{DE}(p_E,\eta_{1,E},\eta_{2,E}),\qquad
    \kappa_E = \ln\mathbb E[e^Z],

so that :math:`\mathbb E[S_{t_E}\mid\mathcal F_{t_E-}] = S_{t_E-}` (no calendar time elapses across the
announcement, so the discounted price must stay a martingale through it).

All rates are per year and time is measured in trading years (the formulas are homogeneous of degree
zero in the time unit once :math:`\sigma,r,q,\lambda` are rescaled consistently, which the tests check).

The module has no global state; every object is a frozen dataclass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

__all__ = ["Kou", "ScheduledJump", "KouSEJ", "de_validate", "Cumulants", "normalize_kind"]

Cumulants = Tuple[float, float, float, float]

_KINDS = {"put": "put", "p": "put", "call": "call", "c": "call"}


def normalize_kind(kind: str) -> str:
    """Map an option-type string to ``'put'`` or ``'call'``, case-insensitively.

    Accepts ``'put'``, ``'Put'``, ``'P'``, ``'call'``, ``'Call'``, ``'C'`` (any case, surrounding
    whitespace ignored).  Anything else raises ``ValueError``.
    """
    if not isinstance(kind, str):
        raise ValueError(f"option kind must be a string, got {type(kind).__name__}")
    key = kind.strip().lower()
    if key not in _KINDS:
        raise ValueError(f"unknown option kind {kind!r}; use 'put' or 'call'")
    return _KINDS[key]


def de_validate(p: float, eta1: float, eta2: float, where: str = "DE law") -> None:
    """Raise ``ValueError`` unless ``0 <= p <= 1``, ``eta1 > 1`` and ``eta2 > 0``.

    ``eta1 > 1`` is needed for :math:`\\mathbb E[e^{Y}] < \\infty` (finite mean of the price jump),
    ``eta2 > 0`` for the density to integrate to one.
    """
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"{where}: p must lie in [0, 1], got {p!r}")
    if not (eta1 > 1.0):
        raise ValueError(f"{where}: eta1 must exceed 1 (finite E[e^Y]), got {eta1!r}")
    if not (eta2 > 0.0):
        raise ValueError(f"{where}: eta2 must be positive, got {eta2!r}")


# =============================================================================
# Kou (2002) double-exponential jump-diffusion
# =============================================================================
@dataclass(frozen=True)
class Kou:
    r"""Parameters of the Kou jump-diffusion under :math:`\mathbb Q`.

    Parameters
    ----------
    sigma : diffusion volatility (per sqrt-year), ``> 0``.
    r : continuously compounded short rate (per year).
    q : continuous dividend yield (per year).
    lam : jump intensity :math:`\lambda` (per year), ``>= 0``.  ``lam = 0`` gives Black-Scholes.
    p : probability of an upward jump, in ``[0, 1]``.
    eta1 : rate of the upward exponential, ``> 1``.
    eta2 : rate of the downward exponential, ``> 0``.

    Notes
    -----
    ``kappa`` is :math:`\mathbb E[e^Y] - 1`; ``drift_x`` is the coefficient of :math:`u_x` in the
    log-price PIDE :math:`u_\tau = \tfrac12\sigma^2 u_{xx} + (r-q-\lambda\kappa-\tfrac12\sigma^2)u_x
    - (r+\lambda)u + \lambda\int u(x+y)f_Y(y)\,dy`.
    """

    sigma: float
    r: float
    q: float = 0.0
    lam: float = 0.0
    p: float = 0.5
    eta1: float = 10.0
    eta2: float = 10.0

    def __post_init__(self) -> None:
        if not (self.sigma > 0.0):
            raise ValueError(f"Kou: sigma must be positive, got {self.sigma!r}")
        if not (self.lam >= 0.0):
            raise ValueError(f"Kou: lam must be non-negative, got {self.lam!r}")
        de_validate(self.p, self.eta1, self.eta2, "Kou")

    # --- scalar constants -------------------------------------------------
    @property
    def kappa(self) -> float:
        r""":math:`\kappa = \mathbb E[e^Y]-1 = p/(\eta_1-1) - (1-p)/(\eta_2+1)`."""
        return self.p / (self.eta1 - 1.0) - (1.0 - self.p) / (self.eta2 + 1.0)

    @property
    def drift_x(self) -> float:
        r"""Coefficient of :math:`u_x`: :math:`r - q - \lambda\kappa - \tfrac12\sigma^2`."""
        return self.r - self.q - self.lam * self.kappa - 0.5 * self.sigma ** 2

    @property
    def has_jumps(self) -> bool:
        """True when the background jump intensity ``lam`` is positive."""
        return self.lam > 0.0

    # --- jump law -----------------------------------------------------------
    def pdf(self, y):
        r"""Density :math:`f_Y(y)` of the log jump size."""
        y = np.asarray(y, dtype=float)
        pos = self.p * self.eta1 * np.exp(-self.eta1 * np.maximum(y, 0.0))
        neg = (1.0 - self.p) * self.eta2 * np.exp(self.eta2 * np.minimum(y, 0.0))
        return np.where(y >= 0.0, pos, neg)

    def cdf(self, y):
        r"""Distribution function :math:`F_Y(y)`."""
        y = np.asarray(y, dtype=float)
        pos = 1.0 - self.p * np.exp(-self.eta1 * np.maximum(y, 0.0))
        neg = (1.0 - self.p) * np.exp(self.eta2 * np.minimum(y, 0.0))
        return np.where(y >= 0.0, pos, neg)

    def cf_jump(self, u):
        r"""Characteristic function :math:`\phi_Y(u) = \frac{p\eta_1}{\eta_1 - \mathrm i u} + \frac{(1-p)\eta_2}{\eta_2 + \mathrm i u}`."""
        u = np.asarray(u, dtype=complex)
        return self.p * self.eta1 / (self.eta1 - 1j * u) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)

    def Phi0(self, y):
        r"""Signed partial mass :math:`\int_0^y f_Y(s)\,ds` (used by the hat-function quadrature)."""
        y = np.asarray(y, dtype=float)
        cp, cm = self.p * self.eta1, (1 - self.p) * self.eta2
        pos = (cp / self.eta1) * (1.0 - np.exp(-self.eta1 * np.maximum(y, 0.0)))
        neg = -(cm / self.eta2) * (1.0 - np.exp(self.eta2 * np.minimum(y, 0.0)))
        return np.where(y >= 0, pos, neg)

    def Phi1(self, y):
        r"""Signed partial first moment :math:`\int_0^y s f_Y(s)\,ds`."""
        y = np.asarray(y, dtype=float)
        cp, cm = self.p * self.eta1, (1 - self.p) * self.eta2
        yp, yn = np.maximum(y, 0.0), np.minimum(y, 0.0)
        pos = cp * (1.0 / self.eta1 ** 2 - (yp / self.eta1 + 1.0 / self.eta1 ** 2) * np.exp(-self.eta1 * yp))
        neg = cm * (1.0 / self.eta2 ** 2 + (yn / self.eta2 - 1.0 / self.eta2 ** 2) * np.exp(self.eta2 * yn))
        return np.where(y >= 0, pos, neg)

    # --- log-return law ------------------------------------------------------
    def cf_logreturn(self, u, T: float):
        r"""Characteristic function of :math:`\ln(S_T/S_0)`,

        .. math:: \phi(u) = \exp\{T[\mathrm i u\mu - \tfrac12\sigma^2u^2 + \lambda(\phi_Y(u)-1)]\},
                  \quad \mu = r-q-\lambda\kappa-\tfrac12\sigma^2 .
        """
        u = np.asarray(u, dtype=complex)
        mu = self.drift_x
        return np.exp(T * (1j * u * mu - 0.5 * self.sigma ** 2 * u ** 2 + self.lam * (self.cf_jump(u) - 1.0)))

    def cumulants(self, T: float) -> Cumulants:
        r"""Cumulants :math:`(c_1,c_2,c_3,c_4)` of :math:`\ln(S_T/S_0)`.

        .. math::
            c_1 = T[\mu + \lambda(p/\eta_1 - (1-p)/\eta_2)],\quad
            c_2 = T[\sigma^2 + 2\lambda(p/\eta_1^2 + (1-p)/\eta_2^2)],\quad
            c_3 = 6\lambda T(p/\eta_1^3 - (1-p)/\eta_2^3),\quad
            c_4 = 24\lambda T(p/\eta_1^4 + (1-p)/\eta_2^4).
        """
        p, e1, e2, lam = self.p, self.eta1, self.eta2, self.lam
        c1 = T * (self.drift_x + lam * (p / e1 - (1 - p) / e2))
        c2 = T * (self.sigma ** 2 + 2 * lam * (p / e1 ** 2 + (1 - p) / e2 ** 2))
        c3 = T * 6 * lam * (p / e1 ** 3 - (1 - p) / e2 ** 3)
        c4 = T * 24 * lam * (p / e1 ** 4 + (1 - p) / e2 ** 4)
        return c1, c2, c3, c4

    def total_log_variance(self, T: float) -> float:
        r"""Variance of :math:`\ln(S_T/S_0)` (the second cumulant), in units of log-return squared."""
        return self.cumulants(T)[1]

    def with_(self, **changes) -> "Kou":
        """Return a copy with the given fields replaced (``dataclasses.replace``)."""
        from dataclasses import replace

        return replace(self, **changes)


# =============================================================================
# Scheduled (announcement) jump
# =============================================================================
@dataclass(frozen=True)
class ScheduledJump:
    r"""One jump of log-size :math:`Z\sim\mathrm{DE}(p,\eta_1,\eta_2)` at the known time ``t_E``.

    The price multiplier is :math:`e^{Z-\kappa_E}` with :math:`\kappa_E=\ln\mathbb E[e^Z]`, so that the
    announcement redistributes probability without adding drift.  ``t_E`` is measured in the same time
    unit as the option maturity; the jump is in the option's life iff ``0 < t_E < T``.
    """

    t_E: float
    p: float
    eta1: float
    eta2: float

    def __post_init__(self) -> None:
        de_validate(self.p, self.eta1, self.eta2, "ScheduledJump")

    # --- constructors -------------------------------------------------------------
    @classmethod
    def symmetric_from_variance(cls, t_E: float, var: float) -> "ScheduledJump":
        r"""Symmetric law (:math:`p=\tfrac12`, :math:`\eta_1=\eta_2=\eta`) with :math:`\mathrm{Var}\,Z = 2/\eta^2`."""
        if not var > 0.0:
            raise ValueError("variance must be positive")
        eta = math.sqrt(2.0 / var)
        if eta <= 1.0:
            raise ValueError("variance too large for eta > 1 (var must be < 2)")
        return cls(t_E, 0.5, eta, eta)

    # --- constants -------------------------------------------------------------------
    @property
    def cp(self) -> float:
        r"""Coefficient :math:`p\eta_1` of the upward branch of the density."""
        return self.p * self.eta1

    @property
    def cm(self) -> float:
        r"""Coefficient :math:`(1-p)\eta_2` of the downward branch of the density."""
        return (1.0 - self.p) * self.eta2

    @property
    def E_expZ(self) -> float:
        r""":math:`\mathbb E[e^Z] = p\eta_1/(\eta_1-1) + (1-p)\eta_2/(\eta_2+1)`."""
        return self.p * self.eta1 / (self.eta1 - 1.0) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1.0)

    @property
    def kappa_lin(self) -> float:
        r""":math:`\mathbb E[e^Z]-1` (the same algebraic form as Kou's :math:`\kappa`)."""
        return self.p / (self.eta1 - 1.0) - (1.0 - self.p) / (self.eta2 + 1.0)

    @property
    def kappa_E(self) -> float:
        r"""Log compensator :math:`\kappa_E = \ln\mathbb E[e^Z]`."""
        return math.log(self.E_expZ)

    @property
    def mean_abs(self) -> float:
        r""":math:`\mathbb E|Z| = p/\eta_1 + (1-p)/\eta_2`."""
        return self.p / self.eta1 + (1.0 - self.p) / self.eta2

    def moment(self, n: int) -> float:
        r"""Raw moment :math:`\mathbb E[Z^n] = n!\,(p/\eta_1^n + (1-p)(-1)^n/\eta_2^n)`."""
        return math.factorial(n) * (self.p / self.eta1 ** n + (1.0 - self.p) * (-1.0) ** n / self.eta2 ** n)

    def cumulants(self) -> Cumulants:
        r"""Cumulants :math:`(k_1,k_2,k_3,k_4)` of :math:`Z` (not of :math:`Z-\kappa_E`)."""
        m1, m2, m3, m4 = (self.moment(n) for n in (1, 2, 3, 4))
        k1 = m1
        k2 = m2 - m1 ** 2
        k3 = m3 - 3 * m2 * m1 + 2 * m1 ** 3
        k4 = m4 - 4 * m3 * m1 - 3 * m2 ** 2 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4
        return k1, k2, k3, k4

    @property
    def var(self) -> float:
        r"""Variance of :math:`Z` (log-size squared)."""
        return self.cumulants()[1]

    @property
    def sd(self) -> float:
        """Standard deviation of :math:`Z` (log size)."""
        return math.sqrt(self.var)

    @property
    def skewness(self) -> float:
        """Skewness :math:`k_3/k_2^{3/2}` of :math:`Z` (dimensionless)."""
        k = self.cumulants()
        return k[2] / k[1] ** 1.5

    @property
    def excess_kurtosis(self) -> float:
        """Excess kurtosis :math:`k_4/k_2^2` of :math:`Z` (dimensionless)."""
        k = self.cumulants()
        return k[3] / k[1] ** 2

    def in_life(self, T: float) -> bool:
        """True iff the announcement falls strictly inside ``(0, T)``."""
        return 0.0 < self.t_E < T

    def mirrored(self) -> "ScheduledJump":
        r"""Law of :math:`-Z`.  A reflected (convolution instead of correlation) announcement kernel built from the
        shifted weights implements :math:`-Z+\kappa_E`, i.e. this law with the compensator of :math:`Z` of the wrong
        sign."""
        return ScheduledJump(self.t_E, 1.0 - self.p, self.eta2, self.eta1)

    def with_(self, **changes) -> "ScheduledJump":
        """Return a copy with the given fields replaced (``dataclasses.replace``)."""
        from dataclasses import replace

        return replace(self, **changes)

    # --- density, distribution function, partial moments -----------------------------
    def pdf(self, z):
        r"""Density :math:`f_E(z)` of the log jump size (elementwise, ndarray)."""
        z = np.asarray(z, dtype=float)
        pos = self.cp * np.exp(-self.eta1 * np.maximum(z, 0.0))
        neg = self.cm * np.exp(self.eta2 * np.minimum(z, 0.0))
        return np.where(z >= 0.0, pos, neg)

    def cdf(self, z):
        r"""Distribution function :math:`F_E(z)` of the log jump size (elementwise, ndarray)."""
        z = np.asarray(z, dtype=float)
        pos = 1.0 - self.p * np.exp(-self.eta1 * np.maximum(z, 0.0))
        neg = (1.0 - self.p) * np.exp(self.eta2 * np.minimum(z, 0.0))
        return np.where(z >= 0.0, pos, neg)

    def Phi0(self, y):
        r"""Signed partial mass :math:`\int_0^y f_E(s)\,ds`."""
        y = np.asarray(y, dtype=float)
        pos = self.p * (1.0 - np.exp(-self.eta1 * np.maximum(y, 0.0)))
        neg = -(1.0 - self.p) * (1.0 - np.exp(self.eta2 * np.minimum(y, 0.0)))
        return np.where(y >= 0.0, pos, neg)

    def Phi1(self, y):
        r"""Signed partial first moment :math:`\int_0^y s f_E(s)\,ds`."""
        y = np.asarray(y, dtype=float)
        yp, yn = np.maximum(y, 0.0), np.minimum(y, 0.0)
        e1, e2 = self.eta1, self.eta2
        pos = self.cp * (1.0 / e1 ** 2 - (yp / e1 + 1.0 / e1 ** 2) * np.exp(-e1 * yp))
        neg = self.cm * (1.0 / e2 ** 2 + (yn / e2 - 1.0 / e2 ** 2) * np.exp(e2 * yn))
        return np.where(y >= 0.0, pos, neg)

    def Eexp_below(self, c):
        r"""Partial exponential moment :math:`\int_{-\infty}^{c} e^s f_E(s)\,ds`."""
        c = np.asarray(c, dtype=float)
        e1, e2 = self.eta1, self.eta2
        below = self.cm * np.exp((e2 + 1.0) * np.minimum(c, 0.0)) / (e2 + 1.0)
        above = self.cm / (e2 + 1.0) + self.cp * (1.0 - np.exp(-(e1 - 1.0) * np.maximum(c, 0.0))) / (e1 - 1.0)
        return np.where(c <= 0.0, below, above)

    # --- characteristic functions ----------------------------------------------------
    def cf(self, u):
        r""":math:`\phi_Z(u) = \frac{p\eta_1}{\eta_1-\mathrm i u} + \frac{(1-p)\eta_2}{\eta_2+\mathrm i u}`."""
        u = np.asarray(u, dtype=complex)
        return self.p * self.eta1 / (self.eta1 - 1j * u) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)

    def cf_compensated(self, u):
        r"""CF of :math:`Z-\kappa_E`, the log-price increment across the announcement."""
        u = np.asarray(u, dtype=complex)
        return np.exp(-1j * u * self.kappa_E) * self.cf(u)


# =============================================================================
# Kou with a scheduled earnings jump (Kou-SEJ)
# =============================================================================
@dataclass(frozen=True)
class KouSEJ:
    r"""Kou background plus one compensated scheduled jump: the "Kou-SEJ" model.

    Exposes the COS interface (``cf_logreturn``, ``cumulants``, ``r``, ``q``).  The terminal law is

    .. math:: \phi(u) = \phi_{\mathrm{Kou}}(u;T)\, e^{-\mathrm i u\kappa_E}\phi_Z(u)
              \quad\text{if } 0<t_E<T,\qquad \phi_{\mathrm{Kou}}(u;T)\text{ otherwise}.

    The European price therefore does not depend on where in :math:`(0,T)` the announcement sits.
    """

    base: Kou
    jump: ScheduledJump

    @property
    def r(self) -> float:
        """Short rate of the background model (per year)."""
        return self.base.r

    @property
    def q(self) -> float:
        """Dividend yield of the background model (per year)."""
        return self.base.q

    @property
    def sigma(self) -> float:
        """Diffusion volatility of the background model (per square-root year)."""
        return self.base.sigma

    @property
    def t_E(self) -> float:
        """Announcement time (same unit as the maturities)."""
        return self.jump.t_E

    def in_life(self, T: float) -> bool:
        """True iff the announcement falls strictly inside ``(0, T)``."""
        return self.jump.in_life(T)

    def cf_logreturn(self, u, T: float):
        r"""Characteristic function of :math:`\ln(S_T/S_0)`: the Kou CF times that of :math:`Z-\kappa_E` if
        :math:`0<t_E<T` (complex ndarray over ``u``)."""
        phi = self.base.cf_logreturn(u, T)
        if self.in_life(T):
            phi = phi * self.jump.cf_compensated(u)
        return phi

    def cumulants(self, T: float) -> Cumulants:
        r"""Cumulants :math:`(c_1,\dots,c_4)` of :math:`\ln(S_T/S_0)`: Kou's plus those of :math:`Z-\kappa_E` if
        the announcement is in the option's life."""
        c1, c2, c3, c4 = self.base.cumulants(T)
        if self.in_life(T):
            k1, k2, k3, k4 = self.jump.cumulants()
            c1, c2, c3, c4 = c1 + k1 - self.jump.kappa_E, c2 + k2, c3 + k3, c4 + k4
        return c1, c2, c3, c4

    def total_log_variance(self, T: float) -> float:
        r"""Variance of :math:`\ln(S_T/S_0)` including the announcement jump."""
        return self.cumulants(T)[1]

    def excess_kurtosis(self, T: float) -> float:
        r"""Excess kurtosis :math:`c_4/c_2^2` of :math:`\ln(S_T/S_0)` (dimensionless)."""
        c = self.cumulants(T)
        return c[3] / c[1] ** 2
