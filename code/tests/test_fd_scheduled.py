"""Scheduled announcement jump: non-regression against S1, European t_E independence, parity, continuation
value at the announcement, mass/martingale checks, uncompensated variant, KouSEJ model path."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kousej import (Grid, IMEXCNABSolver, Kou, KouSEJ, Option, ScheduledJump, bs_price, implied_vol, price_european_cos,
                    price_fd)

BASE = Kou(sigma=0.25, r=0.04)
T9 = 9.0 / 252.0
JUMP = ScheduledJump(T9 / 2, 0.5, 12.0, 12.0)
ASYM = ScheduledJump(T9 / 2, 0.3, 20.0, 10.0)
LADDER_S = [(200, 100), (400, 200), (800, 400), (1600, 800)]
TOL8 = 6e-9


@pytest.mark.parametrize("kind,cos_ref,ref", [
    ("put", 4.61125402, [4.61064991, 4.61110319, 4.61121632, 4.61124459]),
    ("call", 4.75400917, [4.75391735, 4.75398642, 4.75400349, 4.75400775]),
])
def test_S1_european_ladder_vs_product_cf_cos(kind, cos_ref, ref):
    sm = KouSEJ(BASE, JUMP)
    cos = price_european_cos(sm, 100.0, 100.0, T9, kind, N=2 ** 14, Lc=12.0)
    assert abs(cos - cos_ref) < TOL8
    vals = [price_fd(BASE, Option(100.0, T9, kind), Grid(M, N), american=False, announcement=JUMP).price(100.0)
            for M, N in LADDER_S]
    assert np.allclose(vals, ref, atol=TOL8, rtol=0)
    errs = np.abs(np.array(vals) - cos)
    orders = np.log(errs[:-1] / errs[1:]) / np.log(2)
    assert np.all(np.abs(orders - 2.0) < 0.1)


def test_kousej_model_path_equals_explicit_announcement():
    sm = KouSEJ(BASE, JUMP)
    a = price_fd(sm, Option(100.0, T9, "put"), Grid(400, 200), american=True)
    b = price_fd(BASE, Option(100.0, T9, "put"), Grid(400, 200), american=True, announcement=JUMP)
    assert np.max(np.abs(a.V - b.V)) == 0.0
    assert abs(a.price(100.0) - 4.63395961) < TOL8     # S3 ladder value at (400,200)


def test_european_price_independent_of_tE_placement():
    vals = []
    for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
        j = ScheduledJump(frac * T9, 0.5, 12.0, 12.0)
        vals.append(price_fd(BASE, Option(100.0, T9, "put"), Grid(400, 200), american=False, announcement=j).price(100.0))
    assert max(vals) - min(vals) < 1e-7
    # outside the life the announcement is ignored and the price is Black-Scholes (up to FD error)
    for tE in (-1.0 / 252, T9 + 1.0 / 252):
        v = price_fd(BASE, Option(100.0, T9, "put"), Grid(400, 200), american=False,
                     announcement=ScheduledJump(tE, 0.5, 12.0, 12.0)).price(100.0)
        assert abs(v - float(bs_price(100.0, 100.0, T9, 0.04, 0.0, 0.25, "put"))) < 1e-3


def test_put_call_parity_with_announcement_and_uncompensated_violation():
    K, S0 = 100.0, 100.0
    p = price_fd(BASE, Option(K, T9, "put"), Grid(800, 400), american=False, announcement=JUMP).price(S0)
    c = price_fd(BASE, Option(K, T9, "call"), Grid(800, 400), american=False, announcement=JUMP).price(S0)
    parity = S0 - K * math.exp(-0.04 * T9)
    assert abs((c - p) - parity) < 5e-5
    pu = price_fd(BASE, Option(K, T9, "put"), Grid(800, 400), american=False, announcement=JUMP, compensated=False).price(S0)
    cu = price_fd(BASE, Option(K, T9, "call"), Grid(800, 400), american=False, announcement=JUMP, compensated=False).price(S0)
    viol = (cu - pu) - parity
    assert abs(viol - S0 * JUMP.kappa_lin) < 1e-3      # violation ~ S0 (E[e^Z] - 1) = 0.6993
    assert abs(pu - 4.285398) < 6e-7 and abs(cu - 5.127486) < 6e-7


def test_announcement_operator_mass_martingale_orientation():
    for M in (200, 400, 800):
        s = IMEXCNABSolver(BASE, Option(100.0, T9, "put"), Grid(M, M // 2), announcement=JUMP)
        assert s.Pop.mass_check() < 1e-12
        me, mv = s.Pop.martingale_check()
        assert me < 1e-5 * (200 / M) ** 2 * 1.2
    s_asym = IMEXCNABSolver(BASE, Option(100.0, T9, "put"), Grid(800, 400), announcement=ASYM)
    _, mv = s_asym.Pop.martingale_check()
    assert abs(mv - 1.0) < 1e-6                        # correctly oriented and compensated
    refl = ASYM.E_expZ * ASYM.mirrored().E_expZ
    assert abs(refl - 1.0) > 1e-3                      # a reflected kernel is off by about Var Z
    P = s_asym.Pop                                     # the index-reversed operator applied to e^x
    refl_op = float(np.sum(P.W * np.exp(-np.arange(-P.M, P.M + 1) * P.dx)))
    assert abs(refl_op - refl) < 1e-5
    s_unc = IMEXCNABSolver(BASE, Option(100.0, T9, "put"), Grid(800, 400), announcement=JUMP, compensated=False)
    _, mu = s_unc.Pop.martingale_check()
    assert abs(mu - JUMP.E_expZ) < 1e-6
    # FFT application equals the dense one
    s_fft = IMEXCNABSolver(BASE, Option(100.0, T9, "put"), Grid(800, 400), announcement=JUMP, jump_method="fft")
    v = np.random.default_rng(1).standard_normal(801)
    assert np.max(np.abs(s_fft.Pop.matvec(v) - s.Pop.matvec(v) if False else s_fft.Pop.matvec(v)
                         - IMEXCNABSolver(BASE, Option(100.0, T9, "put"), Grid(800, 400), announcement=JUMP).Pop.matvec(v))) < 1e-12


def test_continuation_value_ge_payoff_at_announcement():
    for mdl in (BASE, Kou(sigma=0.25, r=0.10)):
        am = price_fd(mdl, Option(100.0, T9, "put"), Grid(800, 400), american=True, announcement=JUMP,
                      record_boundary=True)
        g = np.maximum(100.0 - am.S, 0.0)
        assert np.min(am.info["V_cont"] - g) > 0.0      # Jensen: projection never active at t_E for a vanilla
        assert np.max(np.abs(am.info["V_post"] - am.info["V_cont"])) == 0.0
        tau, Sb = am.exercise_boundary()
        iE = np.where(np.abs(tau - am.info["tau_E"]) < 1e-12)[0]
        assert iE.size == 2 and math.isnan(Sb[iE[-1]])  # exercise region empty just before the announcement
        assert np.isfinite(Sb[iE[0]])                  # ... and present just after it


def test_american_ge_european_with_announcement_and_eep_positive():
    eu = price_fd(BASE, Option(100.0, T9, "put"), Grid(800, 400), american=False, announcement=JUMP)
    am = price_fd(BASE, Option(100.0, T9, "put"), Grid(800, 400), american=True, announcement=JUMP)
    assert np.all(am.V >= eu.V - 1e-10)
    assert am.price(100.0) - eu.price(100.0) > 0.02
    assert abs(am.price(100.0) - 4.63414120) < TOL8
    ps = price_fd(BASE, Option(100.0, T9, "put"), Grid(400, 200), american=True, announcement=JUMP, lcp_method="psor")
    it = price_fd(BASE, Option(100.0, T9, "put"), Grid(400, 200), american=True, announcement=JUMP)
    assert abs(ps.price(100.0) - it.price(100.0)) < 1e-4
    bsl = price_fd(BASE, Option(100.0, T9, "put"), Grid(400, 200), american=True, announcement=JUMP, lcp_method="bs")
    assert np.max(np.abs(bsl.V - ps.V)) < 1e-8


def test_S2_skew_sign_correct_vs_mirrored():
    """Asymmetric law with likelier/larger down-moves: puts must be richer (negative skew) and the mirrored law
    must flip the sign.  FD(800,400) put at K=100 must reproduce the S2 reference 4.305848."""
    fd100 = price_fd(BASE, Option(100.0, T9, "put"), Grid(800, 400), american=False, announcement=ASYM).price(100.0)
    assert abs(fd100 - 4.305848) < 6e-7
    for law, sign in ((ASYM, +1), (ASYM.mirrored(), -1)):
        sm = KouSEJ(BASE, law)
        iv90 = implied_vol(price_european_cos(sm, 100.0, 90.0, T9, "put", N=2 ** 14, Lc=12.0), 100.0, 90.0, T9, 0.04, 0.0, "put")
        iv110 = implied_vol(price_european_cos(sm, 100.0, 110.0, T9, "call", N=2 ** 14, Lc=12.0), 100.0, 110.0, T9, 0.04, 0.0, "call")
        assert sign * (iv90 - iv110) > 0.1


def test_dimensional_invariance_with_announcement():
    c = 252.0
    yr = Kou(sigma=0.25, r=0.04, lam=2.0, p=0.5, eta1=15.0, eta2=15.0)
    dy = Kou(sigma=0.25 / math.sqrt(c), r=0.04 / c, lam=2.0 / c, p=0.5, eta1=15.0, eta2=15.0)
    jy, jd = ScheduledJump(T9 / 2, 0.4, 14.0, 11.0), ScheduledJump(9.0 / 2, 0.4, 14.0, 11.0)
    for american in (False, True):
        a = price_fd(yr, Option(100.0, T9, "put"), Grid(400, 200), american=american, announcement=jy).price(100.0)
        b = price_fd(dy, Option(100.0, 9.0, "put"), Grid(400, 200), american=american, announcement=jd).price(100.0)
        assert abs(a - b) < 1e-10
    a = price_european_cos(KouSEJ(yr, jy), 100.0, 100.0, T9, "call")
    b = price_european_cos(KouSEJ(dy, jd), 100.0, 100.0, 9.0, "call")
    assert abs(a - b) < 1e-10
