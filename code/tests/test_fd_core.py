"""IMEX-CNAB solver under Kou: non-regression against the reference numbers (T1-T4), structural properties,
LCP solvers, jump operator, dimensional invariance, Greeks, option-kind strings."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kousej import (Grid, IMEXCNABSolver, Kou, Option, bs_price, crr_american, greeks_on_grid, price_european_cos,
                    price_fd, richardson)

TOI = Kou(sigma=0.15, r=0.05, q=0.0, lam=0.1, p=0.3445, eta1=3.0465, eta2=3.0775)
BSM = Kou(sigma=0.3, r=0.05)
LADDER = [(100, 50), (200, 100), (400, 200), (800, 400)]
TOL8 = 6e-9     # reference numbers are printed with 8 decimals (half-ulp 5e-9)
TOL6 = 6e-7


# --------------------------------------------------------------------------- T1
@pytest.mark.parametrize("kind,exact,ref", [
    ("put", 7.16586783, [7.15084739, 7.16212055, 7.16493150, 7.16563378]),
    ("call", 9.63487663, [9.61999255, 9.63116344, 9.63394882, 9.63464471]),
])
def test_T1_lambda0_european_vs_black_scholes(kind, exact, ref):
    bs = float(bs_price(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, kind))
    assert abs(bs - exact) < TOL8
    vals = [price_fd(BSM, Option(100.0, 0.5, kind), Grid(M, N), american=False).price(100.0) for M, N in LADDER]
    assert np.allclose(vals, ref, atol=TOL8, rtol=0)
    errs = np.abs(np.array(vals) - bs)
    orders = np.log(errs[:-1] / errs[1:]) / np.log(2)
    assert np.all(np.abs(orders - 2.0) < 0.1)                 # second order observed
    assert abs(richardson(vals[-2], vals[-1]) - bs) < 2e-5    # Richardson removes the leading error term


# --------------------------------------------------------------------------- T2
@pytest.mark.parametrize("S0,ref", [
    (90.0, [9.42544905, 9.42883208, 9.43002758, 9.43034843]),
    (100.0, [2.64733513, 2.71105673, 2.72624907, 2.73000885]),
    (110.0, [0.53853403, 0.54708942, 0.55124729, 0.55208281]),
])
def test_T2_kou_european_put_ladder(S0, ref):
    """The reference T2 ladder was run with the trapezoid quadrature (its printout says 'hat'); the hat
    ladder is checked separately for second-order convergence to COS."""
    vals = [price_fd(TOI, Option(100.0, 0.25, "put"), Grid(M, N, x_center=math.log(S0)), american=False,
                     quadrature="trap").price(S0) for M, N in LADDER]
    assert np.allclose(vals, ref, atol=TOL8, rtol=0)
    cos = price_european_cos(TOI, S0, 100.0, 0.25, "put", N=2 ** 14, Lc=20.0)
    hat = [price_fd(TOI, Option(100.0, 0.25, "put"), Grid(M, N, x_center=math.log(S0)), american=False).price(S0)
           for M, N in LADDER]
    errs = np.abs(np.array(hat) - cos)
    assert errs[-1] < 2e-3 and np.all(np.diff(errs) < 0)
    orders = np.log(errs[:-1] / errs[1:]) / np.log(2)
    assert abs(orders[-1] - 2.0) < 0.15


def test_T2_jump_methods_agree_and_mass_orientation():
    opt, grid = Option(100.0, 0.25, "put"), Grid(400, 200)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(401)
    sols = {jm: IMEXCNABSolver(TOI, opt, grid, jump_method=jm) for jm in ("dense", "fft", "recursion")}
    ref = sols["dense"].jump_matvec(v)
    assert np.max(np.abs(sols["fft"].jump_matvec(v) - ref)) < 1e-14
    assert np.max(np.abs(sols["recursion"].jump_matvec(v) - ref)) < 1e-12
    # mass conservation: J 1 + tails == lambda exactly for hat weights, O((eta dx)^2/12) for the trapezoid
    assert sols["dense"].mass_check() < 1e-13
    trap = IMEXCNABSolver(TOI, opt, grid, quadrature="trap").mass_check()
    assert 1e-5 < trap < 1e-3
    # orientation: (J e^x)/(lambda e^x) = E[e^Y] = 1 + kappa (a reflected kernel gives E[e^-Y] = 1.230)
    got, correct, refl = sols["dense"].Jop.orientation_check()
    assert abs(got - correct) < 1e-5
    assert abs(got - refl) > 0.2
    # the same holds for the FFT and recursion paths
    for jm in ("fft", "recursion"):
        g2, _, _ = sols[jm].Jop.orientation_check()
        assert abs(g2 - correct) < 1e-5


def test_T2_european_price_independent_of_jump_method():
    vals = [price_fd(TOI, Option(100.0, 0.25, "put"), Grid(400, 200), american=False, jump_method=jm).price(100.0)
            for jm in ("dense", "fft", "recursion")]
    assert max(vals) - min(vals) < 1e-11


# --------------------------------------------------------------------------- T3
@pytest.mark.parametrize("sig,T,ref,crr5000,crr10000", [
    (0.3, 0.5, [7.376343, 7.389512, 7.392896, 7.393753], 7.393821, 7.393931),
    (0.2, 1.0, [6.075032, 6.086692, 6.089515, 6.090192], 6.090219, 6.090295),
])
def test_T3_lambda0_american_vs_crr(sig, T, ref, crr5000, crr10000):
    m = Kou(sigma=sig, r=0.05)
    vals = [price_fd(m, Option(100.0, T, "put"), Grid(M, N), american=True).price(100.0) for M, N in LADDER]
    assert np.allclose(vals, ref, atol=TOL6, rtol=0)
    c5 = crr_american(100.0, 100.0, T, 0.05, 0.0, sig, 5000)
    assert abs(c5 - crr5000) < TOL6
    assert abs(vals[-1] - c5) < 1e-4
    assert abs(crr10000 - crr5000) < 2e-4


# --------------------------------------------------------------------------- T4
@pytest.mark.parametrize("S0,ref", [
    (90.0, [10.00000000, 10.00000000, 10.00273248, 10.00488567]),
    (100.0, [2.71663364, 2.78521354, 2.80212595, 2.80641644]),
    (110.0, [0.54775217, 0.55635068, 0.56065213, 0.56155562]),
])
def test_T4_kou_american_put_ladder(S0, ref):
    vals = [price_fd(TOI, Option(100.0, 0.25, "put"), Grid(M, N, x_center=math.log(S0)), american=True).price(S0)
            for M, N in LADDER]
    assert np.allclose(vals, ref, atol=TOL8, rtol=0)


def test_T4_it_vs_psor_reference_numbers():
    opt, grid = Option(100.0, 0.25, "put"), Grid(200, 100)
    it = price_fd(TOI, opt, grid, american=True, lcp_method="it")
    ps = price_fd(TOI, opt, grid, american=True, lcp_method="psor")
    S = [90.0, 100.0, 110.0]
    assert np.allclose(it.price(S), [10.000737, 2.785214, 0.557094], atol=TOL6, rtol=0)
    assert np.allclose(ps.price(S), [10.000735, 2.785147, 0.557083], atol=TOL6, rtol=0)
    assert np.max(np.abs(it.V - ps.V)) < 2e-4
    assert np.mean(ps.psor_iters) == pytest.approx(16.3, abs=0.1) and max(ps.psor_iters) == 19


# --------------------------------------------------------------------------- structure
def test_american_ge_european_ge_intrinsic_and_call_ne_put():
    for m in (TOI, BSM):
        T = 0.25 if m is TOI else 0.5
        for kind in ("put", "call"):
            opt = Option(100.0, T, kind)
            eu = price_fd(m, opt, Grid(400, 200), american=False)
            am = price_fd(m, opt, Grid(400, 200), american=True)
            intrinsic = opt.payoff(eu.S)
            assert np.all(am.V >= eu.V - 1e-10)
            assert np.all(am.V >= intrinsic - 1e-12)
            assert np.all(eu.V >= -1e-12)
        put = price_fd(m, Option(100.0, T, "put"), Grid(400, 200), american=True).price(100.0)
        call = price_fd(m, Option(100.0, T, "call"), Grid(400, 200), american=True).price(100.0)
        assert call != put
        assert abs(call - put) > 0.1


def test_european_put_call_parity_fd():
    for m in (TOI, Kou(sigma=0.3, r=0.05, q=0.02)):
        T, K = 0.25, 100.0
        for S0 in (90.0, 100.0, 110.0):
            p = price_fd(m, Option(K, T, "put"), Grid(800, 400, x_center=math.log(S0)), american=False).price(S0)
            c = price_fd(m, Option(K, T, "call"), Grid(800, 400, x_center=math.log(S0)), american=False).price(S0)
            parity = S0 * math.exp(-m.q * T) - K * math.exp(-m.r * T)
            assert abs((c - p) - parity) < 2e-4         # discretization error of two independent solves


def test_psor_terminates_and_agrees_with_it():
    cases = [(TOI, 0.25, (200, 100)), (TOI, 0.25, (400, 200)), (BSM, 0.5, (400, 200))]
    for m, T, (M, N) in cases:
        opt = Option(100.0, T, "put")
        it = price_fd(m, opt, Grid(M, N), american=True)
        ps = price_fd(m, opt, Grid(M, N), american=True, lcp_method="psor", psor_maxit=20000)
        assert len(ps.psor_iters) == N + 2            # 4 half steps + (N - 2) full steps
        assert max(ps.psor_iters) < 100               # far below the cap of 20000
        for S0 in (90.0, 100.0, 110.0):
            assert abs(it.price(S0) - ps.price(S0)) < 1e-3


def test_brennan_schwartz_matches_psor():
    for m, T, kind in ((TOI, 0.25, "put"), (BSM, 0.5, "put"), (Kou(sigma=0.3, r=0.05, q=0.08), 0.5, "call")):
        opt = Option(100.0, T, kind)
        ps = price_fd(m, opt, Grid(200, 100), american=True, lcp_method="psor", psor_tol=1e-12)
        bs = price_fd(m, opt, Grid(200, 100), american=True, lcp_method="bs")
        assert np.max(np.abs(ps.V - bs.V)) < 1e-8     # both solve the same LCP exactly
        it = price_fd(m, opt, Grid(200, 100), american=True, lcp_method="it")
        assert abs(it.price(100.0) - bs.price(100.0)) < 2e-3


def test_dimensional_invariance_annual_vs_trading_days():
    """Rescaling the time unit (years -> trading days) must leave the price unchanged."""
    yr = Kou(sigma=0.3, r=0.05, q=0.01, lam=3.0, p=0.4, eta1=25.0, eta2=20.0)
    T_yr = 9.0 / 252.0
    c = 252.0
    dy = Kou(sigma=0.3 / math.sqrt(c), r=0.05 / c, q=0.01 / c, lam=3.0 / c, p=0.4, eta1=25.0, eta2=20.0)
    T_dy = 9.0
    for american in (False, True):
        for kind in ("put", "call"):
            a = price_fd(yr, Option(100.0, T_yr, kind), Grid(400, 100), american=american).price(100.0)
            b = price_fd(dy, Option(100.0, T_dy, kind), Grid(400, 100), american=american).price(100.0)
            assert abs(a - b) < 1e-10
    a = price_european_cos(yr, 100.0, [95.0, 100.0, 105.0], T_yr, "put")
    b = price_european_cos(dy, 100.0, [95.0, 100.0, 105.0], T_dy, "put")
    assert np.max(np.abs(a - b)) < 1e-10


def test_option_kind_strings_case_insensitive():
    for s in ("put", "PUT", "Put", "p", "P"):
        assert Option(100.0, 0.25, s).kind == "put"
    for s in ("call", "CALL", "Call", "c", "C"):
        assert Option(100.0, 0.25, s).kind == "call"
    v1 = price_fd(BSM, Option(100.0, 0.5, "Put"), Grid(100, 50), american=False).price(100.0)
    v2 = price_fd(BSM, Option(100.0, 0.5, "put"), Grid(100, 50), american=False).price(100.0)
    assert v1 == v2
    with pytest.raises(ValueError):
        Option(100.0, 0.25, "straddle")


def test_greeks_on_grid_against_black_scholes():
    from kousej import bs_greeks

    res = price_fd(BSM, Option(100.0, 0.5, "put"), Grid(800, 400), american=False)
    S, d, g = greeks_on_grid(res)
    win = (S > 85) & (S < 115)
    ref = bs_greeks(S[win], 100.0, 0.5, 0.05, 0.0, 0.3, "put")
    assert np.max(np.abs(d[win] - ref["delta"])) < 2e-4
    assert np.max(np.abs(g[win] - ref["gamma"])) < 2e-4
    assert abs(res.delta(100.0) - float(bs_greeks(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, "put")["delta"])) < 2e-4
    th = res.theta(100.0)
    assert abs(th - float(bs_greeks(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, "put")["theta"])) < 5e-2


def test_exercise_boundary_recorded_and_monotone():
    res = price_fd(TOI, Option(100.0, 0.25, "put"), Grid(400, 200), american=True, record_boundary=True)
    tau, Sb = res.exercise_boundary()
    assert len(tau) == 200 and np.all(np.diff(tau) > 0)
    assert 80.0 < Sb[-1] < 95.0                        # S*(T) ~ 89.6 on the fine grid
    assert np.all(np.diff(Sb[10:]) <= 1e-9)            # the boundary falls as tau grows (grid-step jumps)


def test_sign_variants_fail_as_expected():
    with np.errstate(all="ignore"):
        wrong = price_fd(BSM, Option(100.0, 0.5, "put"), Grid(100, 50), american=False, rannacher_half_steps=0,
                         scheme_variant="rhs_wrong_sign")
        rev = price_fd(BSM, Option(100.0, 0.5, "put"), Grid(100, 50), american=False, rannacher_half_steps=0,
                       scheme_variant="time_reversed")
    assert abs(wrong.price(100.0)) < 1e-6              # the wrong sign collapses the solution to ~0
    assert np.nanmax(np.abs(rev.V)) > 1e50              # anti-diffusion blows up


# --------------------------------------------------------------------------- grid placement and evaluation range
@pytest.mark.parametrize("S0", [100.0001, 100.01, 100.3])
def test_centre_within_one_step_of_strike_keeps_the_domain(S0):
    """x_center within one step of ln K: the center moves to ln K instead of the step shrinking (the domain once
    collapsed to |ln K - x_center| M / 2, e.g. L = 0.02 and a price of 0.0145 instead of 4.64 at S0 = 100.01)."""
    m = Kou(sigma=0.2, r=0.04)
    res = price_fd(m, Option(100.0, 0.5, "put"), Grid(400, 200, x_center=math.log(S0)), american=False)
    L0 = price_fd(m, Option(100.0, 0.5, "put"), Grid(400, 200), american=False).L
    assert res.L >= 0.75 * L0
    assert abs(res.price(S0) - float(bs_price(S0, 100.0, 0.5, 0.04, 0.0, 0.2, "put"))) < 1e-3


def test_rescaled_step_stays_within_factor_bounds():
    m = Kou(sigma=0.2, r=0.04)
    L0 = price_fd(m, Option(100.0, 0.5, "put"), Grid(400, 200), american=False).L
    for S0 in (100.5, 101.0, 103.0, 110.0, 90.0):
        s = IMEXCNABSolver(m, Option(100.0, 0.5, "put"), Grid(400, 200, x_center=math.log(S0)))
        assert 0.75 * L0 * (1 - 1e-12) <= s.L <= 1.5 * L0
        assert np.min(np.abs(s.x - math.log(100.0))) == 0.0          # the kink is a node


def test_evaluation_outside_the_grid_raises_and_return_types():
    res = price_fd(BSM, Option(100.0, 0.02, "put"), Grid(400, 200), american=True)
    with pytest.raises(ValueError):
        res.price(float(res.S[-1]) * 1.01)
    with pytest.raises(ValueError):
        res.price([100.0, float(res.S[0]) * 0.99])
    assert isinstance(res.price(100.0), float)
    one = res.price([100.0])
    assert isinstance(one, np.ndarray) and one.shape == (1,) and one[0] == res.price(100.0)
    assert res.price(np.full((2, 3), 100.0)).shape == (2, 3)
    assert res.price(float(res.S[0])) == pytest.approx(float(res.V[0]))   # the edge nodes are inside
