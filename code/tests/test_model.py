"""Model layer: validation, compensators, characteristic functions, cumulants, option-kind parsing."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from kousej import Kou, KouSEJ, ScheduledJump, normalize_kind

TOI = Kou(sigma=0.15, r=0.05, q=0.0, lam=0.1, p=0.3445, eta1=3.0465, eta2=3.0775)


def test_kou_validation():
    with pytest.raises(ValueError):
        Kou(sigma=0.2, r=0.01, lam=1.0, eta1=1.0)      # eta1 must exceed 1
    with pytest.raises(ValueError):
        Kou(sigma=0.2, r=0.01, lam=1.0, eta2=0.0)      # eta2 must be positive
    with pytest.raises(ValueError):
        Kou(sigma=0.2, r=0.01, lam=1.0, p=1.2)         # p in [0, 1]
    with pytest.raises(ValueError):
        Kou(sigma=0.0, r=0.01)
    with pytest.raises(ValueError):
        Kou(sigma=0.2, r=0.01, lam=-1.0)
    with pytest.raises(ValueError):
        ScheduledJump(0.01, 0.5, 0.9, 12.0)
    Kou(sigma=0.2, r=0.01)                              # Black-Scholes special case is fine


def test_kappa_matches_numerical_expectation():
    m = TOI
    num = quad(lambda y: math.exp(y) * float(m.pdf(y)), -60.0, 0.0)[0] + quad(lambda y: math.exp(y) * float(m.pdf(y)), 0.0, 60.0)[0]
    assert abs((1.0 + m.kappa) - num) < 1e-10
    assert abs(m.kappa - 0.007575913955) < 1e-12          # reference value


def test_cf_martingale_and_density_normalisation():
    T = 0.25
    assert abs(complex(TOI.cf_logreturn(-1j, T)) - math.exp((TOI.r - TOI.q) * T)) < 1e-13
    mass = quad(lambda y: float(TOI.pdf(y)), -80, 0)[0] + quad(lambda y: float(TOI.pdf(y)), 0, 80)[0]
    assert abs(mass - 1.0) < 1e-10
    assert abs(float(TOI.cdf(0.0)) - (1 - TOI.p)) < 1e-15


def test_cumulants_against_cf_derivatives():
    """Cumulants from the CF by finite differences of log phi."""
    T, h = 0.5, 1e-3
    u = np.array([-2 * h, -h, 0.0, h, 2 * h])
    lp = np.log(TOI.cf_logreturn(u, T))
    c1, c2, c3, c4 = TOI.cumulants(T)
    d1 = (lp[3] - lp[1]) / (2 * h)
    d2 = (lp[3] - 2 * lp[2] + lp[1]) / h ** 2
    assert abs(d1.imag - c1) < 1e-6
    assert abs(-d2.real - c2) < 1e-6
    # fourth cumulant from the fourth difference
    d4 = (lp[4] - 4 * lp[3] + 6 * lp[2] - 4 * lp[1] + lp[0]) / h ** 4
    assert abs(d4.real - c4) < 1e-3 * max(1.0, abs(c4))


def test_scheduled_jump_moments():
    j = ScheduledJump(0.5, 0.5, 12.0, 12.0)
    assert abs(j.mean_abs - 1 / 12) < 1e-15
    assert abs(j.var - 2 / 144) < 1e-15
    assert abs(j.E_expZ - 1.00699301) < 1e-8
    assert abs(j.kappa_E - 0.00696867) < 1e-8
    assert abs(j.skewness) < 1e-12
    # compensated CF has unit exponential moment: E[e^{Z - kappa_E}] = 1
    assert abs(complex(j.cf_compensated(-1j)) - 1.0) < 1e-14
    asym = ScheduledJump(0.5, 0.3, 20.0, 10.0)
    assert asym.skewness < 0
    assert asym.mirrored().skewness == pytest.approx(-asym.skewness)
    num = quad(lambda z: float(asym.pdf(z)), -50, 0)[0] + quad(lambda z: float(asym.pdf(z)), 0, 50)[0]
    assert abs(num - 1.0) < 1e-10
    # partial moments agree with quadrature
    for c in (-0.3, -0.05, 0.0, 0.07, 0.4):
        lo = -50.0
        ref = quad(lambda z: math.exp(z) * float(asym.pdf(z)), lo, min(c, 0.0))[0]
        if c > 0:
            ref += quad(lambda z: math.exp(z) * float(asym.pdf(z)), 0.0, c)[0]
        assert abs(float(asym.Eexp_below(c)) - ref) < 1e-10
        ref0 = quad(lambda z: float(asym.pdf(z)), 0.0, c)[0]
        assert abs(float(asym.Phi0(c)) - ref0) < 1e-10
        ref1 = quad(lambda z: z * float(asym.pdf(z)), 0.0, c)[0]
        assert abs(float(asym.Phi1(c)) - ref1) < 1e-10


def test_symmetric_from_variance():
    j = ScheduledJump.symmetric_from_variance(0.02, 0.013888888888888888)
    assert j.eta1 == pytest.approx(12.0) and j.eta2 == pytest.approx(12.0) and j.p == 0.5


def test_kousej_cf_and_cumulants():
    base = Kou(sigma=0.25, r=0.04)
    T = 9 / 252
    j = ScheduledJump(T / 2, 0.5, 12.0, 12.0)
    sm = KouSEJ(base, j)
    assert abs(complex(sm.cf_logreturn(-1j, T)) - math.exp(base.r * T)) < 1e-13   # martingale through the event
    c = sm.cumulants(T)
    assert abs(c[1] - (base.sigma ** 2 * T + j.var)) < 1e-15
    assert abs(c[1] - 0.016121) < 1e-6
    # outside the life the model is plain Kou
    out = KouSEJ(base, ScheduledJump(-1.0, 0.5, 12.0, 12.0))
    assert np.allclose(out.cf_logreturn(np.array([0.5, 2.0]), T), base.cf_logreturn(np.array([0.5, 2.0]), T))


@pytest.mark.parametrize("s,expected", [("put", "put"), ("PUT", "put"), ("Put", "put"), ("p", "put"), (" P ", "put"),
                                        ("call", "call"), ("CALL", "call"), ("Call", "call"), ("c", "call")])
def test_normalize_kind(s, expected):
    assert normalize_kind(s) == expected


def test_normalize_kind_rejects_garbage():
    with pytest.raises(ValueError):
        normalize_kind("straddle")
    with pytest.raises(ValueError):
        normalize_kind(1)  # type: ignore[arg-type]
