"""Bitwise non-regression against the independently written reference implementation (skipped if absent).

Where the algorithms are identical the package must reproduce the reference grid values to 1e-12 relative
(in practice exactly).  The reference modules are looked for in the folder named by ``KOUSEJ_REFERENCE_DIR``, then
in ``code/reference/`` (where the repository keeps them), then in ``code/tests/reference/`` (their earlier
location); see ``conftest.REFERENCE_DIR``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kousej import Grid, IMEXCNABSolver, Kou, KouSEJ, Option, ScheduledJump, price_european_cos, price_fd

TOI = Kou(sigma=0.15, r=0.05, q=0.0, lam=0.1, p=0.3445, eta1=3.0465, eta2=3.0775)
BSM = Kou(sigma=0.3, r=0.05)
RTOL = 1e-12


def _close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.allclose(a, b, rtol=RTOL, atol=1e-13)


def test_T1_T2_european_bitwise(reference_modules):
    R, _ = reference_modules
    RBS = R.Kou(sigma=0.3, lam=0.0, p=0.5, eta1=3.0, eta2=3.0, r=0.05, q=0.0)
    for kind in ("put", "call"):
        for M, N in R.LADDER:
            r1 = R.KouIMEXSolver(RBS, 100.0, 0.5, M, N, option=kind).solve()
            r2 = price_fd(BSM, Option(100.0, 0.5, kind), Grid(M, N), american=False)
            assert _close(r1.V, r2.V)
    for S0 in (90.0, 100.0, 110.0):
        for M, N in R.LADDER:
            for jm in ("dense", "fft", "recursion"):
                r1 = R.KouIMEXSolver(R.TOIVANEN, 100.0, 0.25, M, N, option="put", x_center=math.log(S0),
                                     jump_method=jm).solve()
                r2 = price_fd(TOI, Option(100.0, 0.25, "put"), Grid(M, N, x_center=math.log(S0)), american=False,
                              jump_method=jm)
                assert _close(r1.V, r2.V)
    r1 = R.KouIMEXSolver(R.TOIVANEN, 100.0, 0.25, 400, 200, quadrature="trap").solve()
    r2 = price_fd(TOI, Option(100.0, 0.25), Grid(400, 200), american=False, quadrature="trap")
    assert _close(r1.V, r2.V)
    assert _close(R.cos_price(R.TOIVANEN, [90.0, 100.0, 110.0], 100.0, 0.25, "put"),
                  price_european_cos(TOI, [90.0, 100.0, 110.0], 100.0, 0.25, "put"))


def test_T3_T4_american_bitwise(reference_modules):
    R, _ = reference_modules
    for sig, T in [(0.3, 0.5), (0.2, 1.0)]:
        m1 = R.Kou(sigma=sig, lam=0.0, p=0.5, eta1=3.0, eta2=3.0, r=0.05, q=0.0)
        m2 = Kou(sigma=sig, r=0.05)
        for M, N in R.LADDER:
            r1 = R.KouIMEXSolver(m1, 100.0, T, M, N, american=True).solve()
            r2 = price_fd(m2, Option(100.0, T), Grid(M, N), american=True)
            assert _close(r1.V, r2.V)
        r1 = R.KouIMEXSolver(m1, 100.0, T, 200, 100, american=True, lcp_method="psor").solve()
        r2 = price_fd(m2, Option(100.0, T), Grid(200, 100), american=True, lcp_method="psor")
        assert _close(r1.V, r2.V) and r1.psor_iters == r2.psor_iters
    for S0 in (90.0, 100.0, 110.0):
        for M, N in R.LADDER:
            r1 = R.KouIMEXSolver(R.TOIVANEN, 100.0, 0.25, M, N, american=True, x_center=math.log(S0),
                                 record_boundary=True).solve()
            r2 = price_fd(TOI, Option(100.0, 0.25), Grid(M, N, x_center=math.log(S0)), american=True,
                          record_boundary=True)
            assert _close(r1.V, r2.V)
            assert r1.boundary == r2.boundary
    r1 = R.KouIMEXSolver(R.TOIVANEN, 100.0, 0.25, 200, 100, american=True, lcp_method="psor").solve()
    r2 = price_fd(TOI, Option(100.0, 0.25), Grid(200, 100), american=True, lcp_method="psor")
    assert _close(r1.V, r2.V)


def test_T6_variants_bitwise(reference_modules):
    R, _ = reference_modules
    RBS = R.Kou(sigma=0.3, lam=0.0, p=0.5, eta1=3.0, eta2=3.0, r=0.05, q=0.0)
    for v in ("correct", "rhs_wrong_sign", "time_reversed"):
        with np.errstate(all="ignore"):
            r1 = R.KouIMEXSolver(RBS, 100.0, 0.5, 100, 50, rannacher_half_steps=0, scheme_variant=v).solve()
            r2 = price_fd(BSM, Option(100.0, 0.5), Grid(100, 50), american=False, rannacher_half_steps=0,
                          scheme_variant=v)
        a, b = np.nan_to_num(r1.V, posinf=1e300, neginf=-1e300), np.nan_to_num(r2.V, posinf=1e300, neginf=-1e300)
        assert np.array_equal(a, b)


def test_scheduled_bitwise(reference_modules):
    R, RS = reference_modules
    BASE = Kou(sigma=0.25, r=0.04)
    jm = ScheduledJump(t_E=RS.T_BASE / 2, p=0.5, eta1=12.0, eta2=12.0)
    for kind in ("put", "call"):
        for M, N in RS.LADDER_S[:4]:
            r1 = RS.ScheduledJumpSolver(RS.BASE, RS.JUMP_SYM, 100.0, RS.T_BASE, M, N, option=kind).solve()
            r2 = price_fd(BASE, Option(100.0, RS.T_BASE, kind), Grid(M, N), american=False, announcement=jm)
            assert _close(r1.V, r2.V)
    r1 = RS.ScheduledJumpSolver(RS.BASE, RS.JUMP_SYM, 100.0, RS.T_BASE, 800, 400, option="put", american=True,
                                record_boundary=True).solve()
    r2 = price_fd(BASE, Option(100.0, RS.T_BASE), Grid(800, 400), american=True, announcement=jm, record_boundary=True)
    assert _close(r1.V, r2.V) and r1.boundary == r2.boundary
    assert _close(r1.info["V_cont"], r2.info["V_cont"])
    # asymmetric law, call, x_center at ln S0 (S2 setting)
    ja = ScheduledJump(RS.T_BASE / 2, 0.3, 20.0, 10.0)
    r1 = RS.ScheduledJumpSolver(RS.BASE, RS.JUMP_ASYM, 110.0, RS.T_BASE, 800, 400, option="call",
                                x_center=math.log(100.0)).solve()
    r2 = price_fd(BASE, Option(110.0, RS.T_BASE, "call"), Grid(800, 400, x_center=math.log(100.0)), american=False,
                  announcement=ja)
    assert _close(r1.V, r2.V)
    # product-CF COS
    sm = KouSEJ(BASE, jm)
    assert _close(RS.cos_price(RS.ScheduledModel(RS.BASE, RS.JUMP_SYM), 100.0, 100.0, RS.T_BASE, "put", N=2 ** 14, Lc=12.0),
                  price_european_cos(sm, 100.0, 100.0, RS.T_BASE, "put", N=2 ** 14, Lc=12.0))
    # uncompensated variant
    r1 = RS.ScheduledJumpSolver(RS.BASE, RS.JUMP_SYM, 100.0, RS.T_BASE, 400, 200, option="put", compensated=False).solve()
    r2 = price_fd(BASE, Option(100.0, RS.T_BASE), Grid(400, 200), american=False, announcement=jm, compensated=False)
    assert _close(r1.V, r2.V)
