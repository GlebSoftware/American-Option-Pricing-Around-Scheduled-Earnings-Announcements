"""COS pricer and benchmarks."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kousej import (Kou, KouSEJ, ScheduledJump, bs_greeks, bs_price, crr_price, dj_decompose, dj_price, implied_vol,
                    mixture_price_bs, price_european_cos)

TOI = Kou(sigma=0.15, r=0.05, q=0.0, lam=0.1, p=0.3445, eta1=3.0465, eta2=3.0775)
BASE = Kou(sigma=0.25, r=0.04)
T9 = 9.0 / 252.0
JUMP = ScheduledJump(T9 / 2, 0.5, 12.0, 12.0)


def test_cos_lambda0_equals_black_scholes():
    m = Kou(sigma=0.15, r=0.05, q=0.01)
    S = np.array([90.0, 100.0, 110.0])
    for kind in ("put", "call"):
        cos = price_european_cos(m, S, 100.0, 0.25, kind)
        bs = bs_price(S, 100.0, 0.25, 0.05, 0.01, 0.15, kind)
        assert np.max(np.abs(cos - bs)) < 1e-12


def test_cos_reference_numbers_toivanen():
    """T2 reference: COS put with N=2^14, L_c=20 at S = 90/100/110 = 9.43045738, 2.73125890, 0.55236304, which
    agrees with N=2^16, L_c=30 to 1e-9; the narrower setting L_c=12 (the reference before the revision) is off by
    up to 6e-7 and is kept as a check of that setting."""
    v = price_european_cos(TOI, [90.0, 100.0, 110.0], 100.0, 0.25, "put", N=2 ** 14, Lc=20.0)
    assert np.allclose(v, [9.43045738, 2.73125890, 0.55236304], atol=6e-9, rtol=0)
    w = price_european_cos(TOI, [90.0, 100.0, 110.0], 100.0, 0.25, "put", N=2 ** 16, Lc=30.0)
    assert np.max(np.abs(v - w)) < 1e-9
    v12 = price_european_cos(TOI, [90.0, 100.0, 110.0], 100.0, 0.25, "put", N=2 ** 14, Lc=12.0)
    assert np.allclose(v12, [9.43045679, 2.73125847, 0.55236272], atol=6e-9, rtol=0)
    c = price_european_cos(TOI, [90.0, 100.0, 110.0], 100.0, 0.25, "call", N=2 ** 12, Lc=10.0)
    assert np.allclose(c, [0.67267036, 3.97347380, 11.79457922], atol=6e-9, rtol=0)


def test_cos_vectorised_over_strikes_and_spots():
    Ks = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    v = price_european_cos(TOI, 100.0, Ks, 0.25, "Put")
    loop = np.array([price_european_cos(TOI, 100.0, k, 0.25, "put") for k in Ks])
    assert v.shape == Ks.shape and np.max(np.abs(v - loop)) == 0.0
    S = np.array([[95.0], [105.0]])
    w = price_european_cos(TOI, S, Ks, 0.25, "call")
    assert w.shape == (2, 5)
    assert w[0, 0] == pytest.approx(price_european_cos(TOI, 95.0, 80.0, 0.25, "call"))
    assert isinstance(price_european_cos(TOI, 100.0, 100.0, 0.25), float)


def test_cos_put_call_parity_and_call_ne_put():
    for m in (TOI, KouSEJ(BASE, JUMP)):
        T = 0.25 if m is TOI else T9
        for K in (90.0, 100.0, 110.0):
            p = price_european_cos(m, 100.0, K, T, "put")
            c = price_european_cos(m, 100.0, K, T, "call")
            assert abs((c - p) - (100.0 * math.exp(-m.q * T) - K * math.exp(-m.r * T))) < 1e-10
            assert c != p


def test_cos_sej_independent_of_tE_and_matches_mixture():
    refs = []
    for frac in (0.1, 0.5, 0.9):
        sm = KouSEJ(BASE, ScheduledJump(frac * T9, 0.5, 12.0, 12.0))
        refs.append(price_european_cos(sm, 100.0, 100.0, T9, "put", N=2 ** 14, Lc=12.0))
    assert max(refs) - min(refs) == 0.0
    mix, err = mixture_price_bs(JUMP, 100.0, 100.0, T9, BASE.r, BASE.q, BASE.sigma, "put")
    assert abs(refs[0] - mix) < 1e-10
    assert abs(refs[0] - 4.61125402) < 6e-9       # S1 reference


def test_bs_greeks_against_finite_differences():
    S, K, T, r, q, sig = 100.0, 95.0, 0.5, 0.03, 0.01, 0.3
    for kind in ("put", "call"):
        g = bs_greeks(S, K, T, r, q, sig, kind)
        h = 1e-3
        d_num = (bs_price(S + h, K, T, r, q, sig, kind) - bs_price(S - h, K, T, r, q, sig, kind)) / (2 * h)
        g_num = (bs_price(S + h, K, T, r, q, sig, kind) - 2 * bs_price(S, K, T, r, q, sig, kind)
                 + bs_price(S - h, K, T, r, q, sig, kind)) / h ** 2
        v_num = (bs_price(S, K, T, r, q, sig + h, kind) - bs_price(S, K, T, r, q, sig - h, kind)) / (2 * h)
        th_num = -(bs_price(S, K, T + h, r, q, sig, kind) - bs_price(S, K, T - h, r, q, sig, kind)) / (2 * h)
        rho_num = (bs_price(S, K, T, r + h, q, sig, kind) - bs_price(S, K, T, r - h, q, sig, kind)) / (2 * h)
        assert abs(g["delta"] - d_num) < 1e-6
        assert abs(g["gamma"] - g_num) < 1e-5
        assert abs(g["vega"] - v_num) < 1e-4
        assert abs(g["theta"] - th_num) < 1e-4
        assert abs(g["rho"] - rho_num) < 1e-4
        assert abs(g["price"] - bs_price(S, K, T, r, q, sig, kind)) < 1e-13


def test_implied_vol_round_trip_and_bounds():
    for kind in ("put", "call"):
        p = float(bs_price(100.0, 105.0, 0.3, 0.02, 0.01, 0.42, kind))
        assert abs(implied_vol(p, 100.0, 105.0, 0.3, 0.02, 0.01, kind) - 0.42) < 1e-9
    assert math.isnan(implied_vol(0.0, 100.0, 100.0, 0.3, 0.02, 0.0, "call"))


def test_crr_european_matches_bs_and_american_above_european():
    S, K, T, r, q, sig = 100.0, 100.0, 0.5, 0.05, 0.0, 0.3
    eu = crr_price(S, K, T, r, q, sig, 4000, "put", american=False)
    assert abs(eu - float(bs_price(S, K, T, r, q, sig, "put"))) < 2e-3
    am = crr_price(S, K, T, r, q, sig, 5000, "put")
    assert abs(am - 7.393821) < 6e-7                   # T3 reference CRR(5000)
    assert am > eu
    # call without dividends: no early exercise
    ce = crr_price(S, K, T, r, q, sig, 2000, "Call", american=False)
    ca = crr_price(S, K, T, r, q, sig, 2000, "Call", american=True)
    assert abs(ca - ce) < 1e-9


def test_dj_price_and_decomposition():
    S, K, T, r, q, sig, sJ = 100.0, 100.0, 10 / 252, 0.03, 0.0, 0.25, 0.08
    sig_tot = math.sqrt(sig ** 2 + sJ ** 2 / T)
    assert abs(dj_price(S, K, T, r, q, sig, sJ, "put") - bs_price(S, K, T, r, q, sig_tot, "put")) < 1e-13
    iv_s = math.sqrt(sig ** 2 + sJ ** 2 / T)
    T2 = 40 / 252
    iv_l = math.sqrt(sig ** 2 + sJ ** 2 / T2)
    s_hat, sJ2 = dj_decompose(iv_s, T, iv_l, T2)
    assert abs(s_hat - sig) < 1e-10 and abs(sJ2 - sJ ** 2) < 1e-10


def test_dj_decompose_inverted_term_structure_convention():
    """Total variance falling with maturity: sigma is clipped at 0, sigma_J2 comes from the signed variance."""
    iv_s, T_s, iv_l, T_l = 0.5, 0.02, 0.2, 0.1
    sig, sJ2, var = dj_decompose(iv_s, T_s, iv_l, T_l, return_var=True)
    assert var < 0 and sig == 0.0
    assert abs(var * T_s + sJ2 - iv_s ** 2 * T_s) < 1e-15
    assert dj_decompose(iv_s, T_s, iv_l, T_l) == (sig, sJ2)
