#!/usr/bin/env python
r"""verify_core.py -- regenerate the core verification results of the IMEX-CNAB solver (Kou model).

Writes
  tables/verif_bs.tex        (tab:verif-bs)        lambda = 0 European vs Black-Scholes
  tables/verif_cos.tex       (tab:verif-cos)       Kou European put vs COS, Toivanen parameters
  tables/verif_american.tex  (tab:verif-american)  American puts: binomial (BBSR) reference, literature values,
                                                   splitting against the exact LCP (Brennan-Schwartz) and PSOR
  tables/verif_highvol.tex   (tab:verif-highvol)   sigma sweep 0.3 .. 1.5 with background jumps
  tables/verif_sign.tex      (tab:verif-sign)      sign / time-direction variants
  tables/verif_timing.tex    (tab:verif-timing)    jump-operator and LCP-solver timings, work and precision
  tables/verif_temporal.tex, tables/verif_calls.tex   jointly with verify_scheduled.py (fixed-dx temporal ladders;
                                                   American calls with a dividend yield), when both JSON files exist
  figures/fig_convergence.pdf, fig_boundary.pdf, fig_gamma.pdf, fig_kernel.pdf (fig_* also use the
  scheduled-jump results when output/verification_scheduled.json exists)
  output/verification_core.json, output/verification.json, output/verification_core_log.txt,
  output/verification_log.txt

Usage:  python code/scripts/verify_core.py [--fast] [--workers W]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify_common import (COLORS, JSON_CORE, LOG_CORE, PAPER, TABLES, Log, default_workers, fint, fnum, fsci,  # noqa: E402
                           fsigned, load_json, pmap, render_figures, render_joint_tables, save_json, wrap_tex,
                           write_table)
from kousej import (Grid, IMEXCNABSolver, JumpOperator, Kou, Option, bs_price, cnab_stability_scan,  # noqa: E402
                    cnab_stability_scan_kernel, crr_american, greeks_on_grid, observed_orders, price_european_cos,
                    price_fd, richardson)
from kousej.fd import FDResult  # noqa: E402

TOI = Kou(sigma=0.15, r=0.05, q=0.0, lam=0.1, p=0.3445, eta1=3.0465, eta2=3.0775)
BSM = Kou(sigma=0.3, r=0.05)
LADDER = [(100, 50), (200, 100), (400, 200), (800, 400)]
LADDER2 = LADDER + [(1600, 800), (3200, 1600), (6400, 3200)]
S_EVAL = [90.0, 100.0, 110.0]
# Reference prices for the Kou test case of Toivanen (2008), as listed in Salmi and Toivanen (2011), Appl.
# Numer. Math. 61, Table 1 ("Reference prices used for numerical experiments"), p. 828, where they are
# attributed to Toivanen (2008); checked digit by digit against that printed table.  Toivanen's own table
# was not consulted.
LIT_TOIVANEN = {90.0: 10.005071, 100.0: 2.807879, 110.0: 0.561876}            # American put
LIT_TOIVANEN_EUROPEAN = {90.0: 9.430457, 100.0: 2.731259, 110.0: 0.552363}   # European put, same table
LIT_SOURCE = "salmi2011 Table 1 (p. 828), attributed there to toivanen2008"
# COS settings: the default, the reference of the Toivanen-case ladders, and the self-check of the reference.
# At L_c = 12 the cumulant interval cuts off the rare large jumps of this case (lambda T = 0.025, mean jump
# size about 1/3) and the value is off by about 6e-7; L_c = 20 settles it.
COS_DEFAULT = dict(N=2 ** 12, Lc=10.0)
COS_REF = dict(N=2 ** 14, Lc=20.0)
COS_CHECK = dict(N=2 ** 16, Lc=30.0)
# Fixed-dx temporal ladders (Kou American put): space intervals, time-step counts, and the deeper time
# ladders of the exact LCP solver from which the time-converged reference is built.
TL_M = 3200
TL_N = (25, 50, 100, 200, 400, 800, 1600, 3200)
TL_DEEP = {3200: (6400, 12800, 25600), 6400: (3200, 6400, 12800, 25600)}
TL_DEEP_S = (100.0, 110.0)
# Binomial references of Panel A: BBSR (binomial Black-Scholes with Richardson) and Richardson on the
# even-step CRR tree, whose error at S0 = K (a node) is a smooth c/n.
BBSR_N = (10000, 20000, 40000)
CRR_RICH_N = (20000, 40000)
# American calls with a continuous dividend yield (lambda = 0): the case of Panel A with q > 0 and two short
# maturities near the money, as in the dividend calls of the empirical study.
CALL_CASES = [dict(sigma=0.3, r=0.05, q=0.08, T=0.5, S0=100.0, K=100.0),
              dict(sigma=0.4, r=0.04, q=0.06, T=20.0 / 252.0, S0=105.0, K=100.0),
              dict(sigma=0.35, r=0.05, q=0.10, T=30.0 / 252.0, S0=95.0, K=100.0)]
CALL_GRIDS = [(400, 200), (800, 400), (1600, 800)]
TIMING_REPS = 50


# =============================================================================
# Worker functions (module level so that they pickle under multiprocessing)
# =============================================================================
def _solve_point(args):
    """One FD solve; returns a small dict (prices at S_eval, grid data, optional boundary)."""
    model, K, T, M, N, kind, american, x_center, jm, quad, record_boundary, S_eval, L = args
    res = price_fd(model, Option(K, T, kind), Grid(M, N, L=L, x_center=x_center), american=american, jump_method=jm,
                   quadrature=quad, record_boundary=record_boundary)
    out = dict(M=M, N=N, dx=res.dx, dt=res.dt, L=res.L, lam_dt=res.lam_dt, runtime=res.runtime,
               prices=[float(res.price(s)) for s in S_eval])
    if record_boundary:
        out["boundary"] = res.boundary
    return out


def _jm_for(M: int) -> str:
    return "recursion" if M >= 3200 else "dense"


def _solve_kw(args):
    """One FD solve with arbitrary solver keywords: (model, K, T, kind, M, N, x_center, S_eval, kw)."""
    model, K, T, kind, M, N, x_center, S_eval, kw = args
    res = price_fd(model, Option(K, T, kind), Grid(M, N, x_center=x_center), **kw)
    return dict(M=M, N=N, dx=res.dx, dt=res.dt, runtime=res.runtime, prices=[float(res.price(s)) for s in S_eval])


def _solve_it_bs(args):
    """The American put by the splitting and by Brennan-Schwartz on the same grid: prices at S_eval and the
    largest difference over the grid."""
    model, K, T, M, N, x_center, jm, S_eval = args
    g = Grid(M, N, x_center=x_center)
    it = price_fd(model, Option(K, T), g, american=True, jump_method=jm, quadrature="hat")
    bs = price_fd(model, Option(K, T), g, american=True, jump_method=jm, quadrature="hat", lcp_method="bs")
    return dict(M=M, N=N, it=[float(it.price(s)) for s in S_eval], bs=[float(bs.price(s)) for s in S_eval],
                max_grid_it_minus_bs=float(np.max(np.abs(it.V - bs.V))), time_it=it.runtime, time_bs=bs.runtime)


def _ratios(vals):
    """Successive differences of a ladder and the ratios of successive differences (None where undefined)."""
    d = [None] + [float(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
    q = [None, None] + [(d[i - 1] / d[i]) if (d[i] and d[i - 1]) else None for i in range(2, len(vals))]
    return d, q


def bbs_price(S0: float, K: float, T: float, r: float, q: float, sigma: float, n: int, kind: str = "put") -> float:
    """Binomial Black-Scholes price of an American option (Broadie and Detemple 1996): the CRR tree of n steps
    whose continuation value at the last step before expiry is the Black-Scholes European value over one step."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    pu = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    S = S0 * u ** (2.0 * np.arange(n) - (n - 1))

    def pay(s):
        return np.maximum(K - s, 0.0) if kind == "put" else np.maximum(s - K, 0.0)

    V = np.maximum(bs_price(S, K, dt, r, q, sigma, kind), pay(S))
    for _ in range(n - 1):
        S = S[:-1] * u
        V = np.maximum(disc * (pu * V[1:] + (1.0 - pu) * V[:-1]), pay(S))
    return float(V[0])


def binomial_refs(S0: float, K: float, T: float, r: float, q: float, sigma: float, kind: str = "put") -> dict:
    """BBSR values 2 BBS(n) - BBS(n/2) at the step counts BBSR_N[1:] and the first-order Richardson value
    2 CRR(2n) - CRR(n) of the even-step tree; the reference is the BBSR value at the largest n."""
    bbs = {n: bbs_price(S0, K, T, r, q, sigma, n, kind) for n in BBSR_N}
    bbsr = {n: 2.0 * bbs[n] - bbs[n // 2] for n in BBSR_N[1:]}
    crr = {n: crr_american(S0, K, T, r, q, sigma, n, kind) for n in CRR_RICH_N}
    n1, n2 = CRR_RICH_N
    crr_rich = 2.0 * crr[n2] - crr[n1]
    ref = bbsr[BBSR_N[-1]]
    return dict(bbs={str(n): v for n, v in bbs.items()}, bbsr={str(n): v for n, v in bbsr.items()},
                crr={str(n): v for n, v in crr.items()}, crr_rich=crr_rich, ref=ref,
                bbsr_change=bbsr[BBSR_N[-1]] - bbsr[BBSR_N[-2]], ref_minus_crr_rich=ref - crr_rich)


# =============================================================================
# T1  lambda = 0 European vs Black-Scholes
# =============================================================================
def run_T1(log: Log, ladder):
    log.section("T1  lambda = 0: IMEX-CNAB (reduces to CN + Rannacher) vs Black-Scholes\n"
                "    S0=K=100, r=0.05, q=0, sigma=0.3, T=0.5, 4 implicit-Euler half steps")
    out = {}
    for kind in ("put", "call"):
        exact = float(bs_price(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, kind))
        rows = []
        for M, N in ladder:
            res = price_fd(BSM, Option(100.0, 0.5, kind), Grid(M, N), american=False)
            v = float(res.price(100.0))
            rows.append(dict(M=M, N=N, dx=res.dx, dt=res.dt, V=v, err=abs(v - exact), runtime=res.runtime))
            log(f"  {kind}: M={M:4d} N={N:4d} dx={res.dx:.5f} dt={res.dt:.5f}  V={v:.8f}  |err|={abs(v-exact):.3e}")
        orders = observed_orders([r["err"] for r in rows], [r["dx"] for r in rows])
        for r, o in zip(rows[1:], orders):
            r["order"] = o
        rows[0]["order"] = None
        log(f"  {kind}: BS = {exact:.8f}; observed orders {[round(o, 2) for o in orders]}")
        out[kind] = dict(exact=exact, rows=rows, richardson=richardson(rows[-2]["V"], rows[-1]["V"]))
    return out


def table_T1(T1):
    rows = []
    for kind in ("put", "call"):
        d = T1[kind]
        rows.append(("panel", f"European {kind}, Black--Scholes value {d['exact']:.8f}"))
        for r in d["rows"]:
            rows.append([fint(r["M"]), fint(r["N"]), fnum(r["dx"], 5), fnum(r["dt"], 5), fnum(r["V"], 8),
                         fsci(r["err"]), fnum(r["order"], 2) if r["order"] is not None else "--"])
        rows.append(["\\multicolumn{4}{l}{Richardson from the two finest grids}", fnum(d["richardson"], 8),
                     fsci(abs(d["richardson"] - d["exact"])), "--"])
    write_table("verif_bs.tex",
                r"IMEX-CNAB with four Rannacher half steps at $\lambda=0$ against the Black--Scholes closed form: "
                r"$S_0=K=100$, $r=0.05$, $q=0$, $\sigma=0.3$, $T=0.5$.  The error is $|V_{\mathrm{FD}}(S_0)-V_{\BS}(S_0)|$; "
                r"the observed order is $\log_2$ of the ratio of successive errors.",
                "tab:verif-bs", "rrrrrrr",
                [["$\\Mx$", "$\\Nt$", "$\\dx$", "$\\dtau$", "$V_{\\mathrm{FD}}$", "$|$error$|$", "order"]],
                rows,
                notes=r"Grid centered at $\ln K$ with half-width $6\sigma\sqrt T$; time steps $\Nt=\Mx/2$ so that "
                      r"$\dtau/\dx^2$ is not fixed.  Richardson extrapolation assumes order two in $\dx$ and $\dtau$ jointly.")


# =============================================================================
# T2  Kou European put vs COS
# =============================================================================
def run_T2(log: Log, ladder, workers):
    log.section("T2  Kou European put vs COS (Toivanen parameters)\n"
                "    sigma=0.15 lambda=0.1 p=0.3445 eta1=3.0465 eta2=3.0775 r=0.05 q=0 K=100 T=0.25")
    out = {}
    out["kappa"] = TOI.kappa
    out["martingale_check"] = abs(complex(TOI.cf_logreturn(-1j, 0.25)) - math.exp(0.05 * 0.25))
    cos12 = price_european_cos(TOI, S_EVAL, 100.0, 0.25, "put", **COS_DEFAULT)
    cos14 = price_european_cos(TOI, S_EVAL, 100.0, 0.25, "put", **COS_REF)
    cos_chk = price_european_cos(TOI, S_EVAL, 100.0, 0.25, "put", **COS_CHECK)
    cos_old = price_european_cos(TOI, S_EVAL, 100.0, 0.25, "put", N=2 ** 14, Lc=12.0)
    cos_call = price_european_cos(TOI, S_EVAL, 100.0, 0.25, "call", **COS_DEFAULT)
    from kousej.cos import cos_price
    cos_call_direct = cos_price(TOI, S_EVAL, 100.0, 0.25, "call", call_via_parity=False, **COS_DEFAULT)
    bs0 = Kou(sigma=0.15, r=0.05)
    cos0 = price_european_cos(bs0, S_EVAL, 100.0, 0.25, "put")
    bs0v = bs_price(np.array(S_EVAL), 100.0, 0.25, 0.05, 0.0, 0.15, "put")
    lit_eu = [LIT_TOIVANEN_EUROPEAN[s] for s in S_EVAL]
    out.update(cos_put_12=list(cos12), cos_put_ref=list(cos14), cos_put_check=list(cos_chk),
               cos_ref_setting=dict(COS_REF), cos_check_setting=dict(COS_CHECK), cos_default_setting=dict(COS_DEFAULT),
               cos_ref_selfdiff=float(np.max(np.abs(cos14 - cos_chk))),
               cos_put_14_Lc12=list(cos_old), cos_Lc12_minus_ref=list(cos_old - cos14),
               cos_call_parity=list(cos_call), cos_call_direct_minus_parity=list(cos_call_direct - cos_call),
               cos0_minus_bs=list(cos0 - bs0v), literature_european=lit_eu, literature_source=LIT_SOURCE,
               cos_ref_minus_literature=[float(c - l) for c, l in zip(cos14, lit_eu)])
    log(f"  kappa = {TOI.kappa:.12f}; martingale check {out['martingale_check']:.2e}")
    log("  COS put (2^12,L=10): " + "  ".join(f"{v:.8f}" for v in cos12))
    log("  COS put (2^14,L=20) reference: " + "  ".join(f"{v:.10f}" for v in cos14)
        + f"; (2^16,L=30) differs by at most {out['cos_ref_selfdiff']:.1e}")
    log("  COS put (2^14,L=12): " + "  ".join(f"{v:.10f}" for v in cos_old) + " (truncation cuts off the large jumps)")
    log("  COS reference minus the European values of Salmi-Toivanen (2011) Table 1: "
        + "  ".join(f"{v:+.1e}" for v in out["cos_ref_minus_literature"]))
    log("  COS call via parity: " + "  ".join(f"{v:.8f}" for v in cos_call) + "; direct expansion minus parity: "
        + "  ".join(f"{v:+.1e}" for v in (cos_call_direct - cos_call)))
    log("  COS(lambda=0) - BS: " + "  ".join(f"{v:.1e}" for v in (cos0 - bs0v)))
    # operator self-checks
    checks = {}
    rng = np.random.default_rng(0)
    v = rng.standard_normal(401)
    for quad in ("trap", "hat"):
        sd = IMEXCNABSolver(TOI, Option(100.0, 0.25), Grid(400, 200), quadrature=quad, jump_method="dense")
        sf = IMEXCNABSolver(TOI, Option(100.0, 0.25), Grid(400, 200), quadrature=quad, jump_method="fft")
        sr = IMEXCNABSolver(TOI, Option(100.0, 0.25), Grid(400, 200), quadrature=quad, jump_method="recursion")
        d_fft = float(np.max(np.abs(sd.jump_matvec(v) - sf.jump_matvec(v))))
        d_rec = float(np.max(np.abs(sd.jump_matvec(v) - sr.jump_matvec(v))))
        got, correct, refl = sd.Jop.orientation_check()
        checks[quad] = dict(mass_error=sd.mass_check(), dense_fft=d_fft, dense_recursion=d_rec, orientation=got,
                            orientation_correct=correct, orientation_reflected=refl)
        log(f"  quadrature={quad}: mass error {sd.mass_check():.2e}; |dense-FFT| {d_fft:.1e}; |dense-recursion| {d_rec:.1e}; "
            f"orientation (J e^x)/(lambda e^x) = {got:.6f} (1+kappa = {correct:.6f}; reflected kernel {refl:.6f})")
    out["operator_checks"] = checks
    out["stability_generic"] = dict(lam_dt=[0.5, 0.9, 0.99, 1.01, 1.1, 1.5],
                                    max_root=list(cnab_stability_scan([0.5, 0.9, 0.99, 1.01, 1.1, 1.5])))
    sk = IMEXCNABSolver(TOI, Option(100.0, 0.25), Grid(400, 200))
    out["stability_kernel"] = dict(lam_dt=[0.5, 1.0, 2.0, 4.0, 8.0],
                                   max_root=list(cnab_stability_scan_kernel(sk, [0.5, 1.0, 2.0, 4.0, 8.0])))
    log("  CNAB stability, generic bound max|z| at lambda*dt = 0.5..1.5: " + ", ".join(f"{z:.4f}" for z in out["stability_generic"]["max_root"]))
    log("  CNAB stability, Kou kernel (400,200) max|z| at lambda*dt = 0.5..8: " + ", ".join(f"{z:.4f}" for z in out["stability_kernel"]["max_root"]))
    # convergence ladders (hat quadrature, default), grid centered at ln S0
    tasks = [(TOI, 100.0, 0.25, M, N, "put", False, math.log(S0), _jm_for(M), "hat", False, [S0], None)
             for S0 in S_EVAL for (M, N) in ladder]
    results = pmap(_solve_point, tasks, workers)
    out["ladder"] = {}
    k = 0
    for S0, ref in zip(S_EVAL, cos14):
        rows = []
        for (M, N) in ladder:
            r = results[k]
            k += 1
            v = r["prices"][0]
            rows.append(dict(M=M, N=N, dx=r["dx"], L=r["L"], lam_dt=r["lam_dt"], V=v, err=abs(v - ref), runtime=r["runtime"]))
            log(f"  S0={S0:.0f} M={M:5d} N={N:5d} dx={r['dx']:.5f} L={r['L']:.3f} lam*dt={r['lam_dt']:.1e}  V={v:.8f}  |err|={abs(v-ref):.3e}  ({r['runtime']:.2f}s)")
        orders = observed_orders([r["err"] for r in rows], [r["dx"] for r in rows])
        rows[0]["order"] = None
        for r, o in zip(rows[1:], orders):
            r["order"] = o
        log(f"  S0={S0:.0f}: COS reference {ref:.8f}; observed orders {[round(o, 2) for o in orders]}")
        out["ladder"][str(int(S0))] = dict(ref=float(ref), rows=rows)
    # trapezoid quadrature on the same ladder (S0 = 100) for comparison
    ref100 = float(cos14[1])
    trap_rows = []
    for (M, N) in ladder[:4]:
        res = price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=False, quadrature="trap")
        trap_rows.append(dict(M=M, N=N, V=float(res.price(100.0)), err=abs(float(res.price(100.0)) - ref100)))
    out["trap_ladder_100"] = trap_rows
    log("  trapezoid quadrature errors (S0=100): " + ", ".join(f"{r['err']:.3e}" for r in trap_rows))
    # error split and domain check (S0 = 100)
    e_base = out["ladder"]["100"]["rows"][3]["err"] if len(ladder) >= 4 else None
    r_t = price_fd(TOI, Option(100.0, 0.25), Grid(800, 3200), american=False)
    r_s = price_fd(TOI, Option(100.0, 0.25), Grid(6400, 400), american=False, jump_method="recursion")
    out["error_split"] = dict(err_800_400=e_base, err_800_3200=abs(float(r_t.price(100.0)) - ref100),
                              err_6400_400=abs(float(r_s.price(100.0)) - ref100))
    log(f"  error split at (800,400): {e_base}; time refined (800,3200): {out['error_split']['err_800_3200']:.3e}; "
        f"space refined (6400,400): {out['error_split']['err_6400_400']:.3e}")
    r1 = price_fd(TOI, Option(100.0, 0.25), Grid(400, 200), american=False)
    r2 = price_fd(TOI, Option(100.0, 0.25), Grid(800, 200, L=2 * r1.L), american=False)
    out["domain_check"] = dict(L=r1.L, L2=2 * r1.L, change=float(r2.price(100.0) - r1.price(100.0)))
    log(f"  domain check at dx fixed: L={r1.L:.3f} -> {2*r1.L:.3f} changes V(100) by {out['domain_check']['change']:+.2e}")
    ran = {}
    for nh in (0, 2, 4):
        res = price_fd(TOI, Option(100.0, 0.25), Grid(400, 200), american=False, rannacher_half_steps=nh)
        ran[str(nh)] = abs(float(res.price(100.0)) - ref100)
    out["rannacher_variants_400_200"] = ran
    log("  Rannacher half steps 0/2/4, |err| at (400,200): " + ", ".join(f"{v:.3e}" for v in ran.values()))
    return out


def table_T2(T2):
    rows = []
    rs = T2["cos_ref_setting"]
    for S0 in ("90", "100", "110"):
        d = T2["ladder"][S0]
        rows.append(("panel", f"$S_0={S0}$, COS reference ($N=2^{{{int(round(math.log2(rs['N'])))}}}$, $L_c={rs['Lc']:g}$) "
                              f"$= {d['ref']:.8f}$"))
        for r in d["rows"]:
            rows.append([fint(r["M"]), fint(r["N"]), fnum(r["dx"], 5), fsci(r["lam_dt"], 1), fnum(r["V"], 8),
                         fsci(r["err"]), fnum(r["order"], 2) if r["order"] is not None else "--"])
    cs = T2["cos_check_setting"]
    lit_max = max(abs(v) for v in T2["cos_ref_minus_literature"])
    notes = (r"Hat-function (P1) quadrature weights, grid centered at $\ln S_0$ with $\dx$ snapped so that $\ln K$ is a node; "
             r"dense jump operator for $\Mx<3200$ and the $O(\Mx)$ recursion above.  The COS reference changes by at most "
             f"{fsci(T2['cos_ref_selfdiff'], 1)} when $N$ is raised to $2^{{{int(round(math.log2(cs['N'])))}}}$ and $L_c$ to "
             f"{cs['Lc']:g}; the European values that \\citet{{salmi2011}} list in their Table~1 for this test case of "
             f"\\citet{{toivanen2008}} ({', '.join(f'{v:.6f}' for v in T2['literature_european'])}) agree with it to within "
             f"{fsci(lit_max, 1)}, the "
             r"rounding of their six decimals.  The operator self-checks, the error split and the domain check are reported "
             r"in Section~\ref{sec:verif-cos} and Appendix~\ref{app:verif-checks}.")
    write_table("verif_cos.tex",
                r"Kou European put against the COS benchmark, Toivanen parameters ($\sigma=0.15$, $\lambda=0.1$, $p=0.3445$, "
                r"$\eta_1=3.0465$, $\eta_2=3.0775$, $r=0.05$, $q=0$, $K=100$, $T=0.25$).",
                "tab:verif-cos", "rrrrrrr",
                [["$\\Mx$", "$\\Nt$", "$\\dx$", "$\\lambda\\dtau$", "$V_{\\mathrm{FD}}(S_0)$", "$|$error$|$", "order"]],
                rows, notes=notes, size=r"\footnotesize")


# =============================================================================
# T3  lambda = 0 American put vs CRR;  T4  Kou American put vs literature; IT vs PSOR
# =============================================================================
def run_T3(log: Log, ladder):
    log.section("T3  lambda = 0 American put: IMEX-CNAB + Ikonen-Toivanen splitting vs a converged binomial reference\n"
                f"    reference: BBSR (binomial Black-Scholes with Richardson) at n = {BBSR_N[-1]}; cross-check: "
                f"2 CRR({CRR_RICH_N[1]}) - CRR({CRR_RICH_N[0]})")
    out = {}
    for case, (sig, T) in enumerate([(0.3, 0.5), (0.2, 1.0)], 1):
        mdl = Kou(sigma=sig, r=0.05)
        t0 = time.perf_counter()
        bref = binomial_refs(100.0, 100.0, T, 0.05, 0.0, sig, "put")
        ref = bref["ref"]
        log(f"  case {case}: sigma={sig} T={T}: BBSR " + ", ".join(f"n={n}: {v:.8f}" for n, v in bref["bbsr"].items())
            + f"; CRR Richardson {bref['crr_rich']:.8f} (difference {bref['ref_minus_crr_rich']:+.1e}) "
            f"({time.perf_counter()-t0:.1f}s)")
        rows, rows_bs, rows_4 = [], [], []
        for (M, N) in ladder:
            res = price_fd(mdl, Option(100.0, T), Grid(M, N), american=True)
            rb = price_fd(mdl, Option(100.0, T), Grid(M, N), american=True, lcp_method="bs")
            r4 = price_fd(mdl, Option(100.0, T), Grid(M, 8 * N), american=True)
            v, vb, v4 = float(res.price(100.0)), float(rb.price(100.0)), float(r4.price(100.0))
            rows.append(dict(M=M, N=N, dx=res.dx, V=v, err=v - ref, runtime=res.runtime))
            rows_bs.append(dict(M=M, N=N, V=vb, err=vb - ref))
            rows_4.append(dict(M=M, N=8 * N, V=v4, err=v4 - ref))
            log(f"    M={M:4d} N={N:4d} V_IT={v:.8f} V-ref={v-ref:+.3e} | BS {vb:.8f} ({vb-ref:+.3e}) | "
                f"IT with N={8*N}: {v4:.8f} ({v4-ref:+.3e})")
        for rr in (rows, rows_bs, rows_4):
            d, q = _ratios([r["V"] for r in rr])
            for r, dd, qq in zip(rr, d, q):
                r["diff"], r["ratio"] = dd, qq
        orders = observed_orders([abs(r["err"]) for r in rows], [r["dx"] for r in rows])
        rows[0]["order"] = None
        for r, o in zip(rows[1:], orders):
            r["order"] = o
        vals = [r["V"] for r in rows]
        rich = richardson(vals[-2], vals[-1])
        rich4 = richardson(rows_4[-2]["V"], rows_4[-1]["V"])
        s_it = price_fd(mdl, Option(100.0, T), Grid(200, 100), american=True)
        s_ps = price_fd(mdl, Option(100.0, T), Grid(200, 100), american=True, lcp_method="psor")
        s_bs = price_fd(mdl, Option(100.0, T), Grid(200, 100), american=True, lcp_method="bs")
        out[f"case{case}"] = dict(sigma=sig, T=T, binomial=bref, ref=ref, rows=rows, rows_bs=rows_bs, rows_time8=rows_4,
                                  richardson=rich, richardson_minus_ref=rich - ref,
                                  richardson_time8=rich4, richardson_time8_minus_ref=rich4 - ref,
                                  psor_200_100=dict(it=float(s_it.price(100.0)), psor=float(s_ps.price(100.0)), bs=float(s_bs.price(100.0)),
                                                    max_grid_diff=float(np.max(np.abs(s_it.V - s_ps.V))),
                                                    bs_psor_grid_diff=float(np.max(np.abs(s_bs.V - s_ps.V))),
                                                    sweeps_mean=float(np.mean(s_ps.psor_iters)), sweeps_max=int(max(s_ps.psor_iters))))
        log(f"    IT ratios {[round(r['ratio'], 2) for r in rows if r['ratio'] is not None]}; observed orders vs reference "
            f"{[round(o, 2) for o in orders]}; Richardson {rich:.8f} (minus reference {rich-ref:+.2e})")
        log(f"    BS ratios {[round(r['ratio'], 2) for r in rows_bs if r['ratio'] is not None]}; IT with 8x the time steps: ratios "
            f"{[round(r['ratio'], 2) for r in rows_4 if r['ratio'] is not None]}, Richardson {rich4:.8f} ({rich4-ref:+.2e})")
        p = out[f"case{case}"]["psor_200_100"]
        log(f"    (200,100): IT {p['it']:.6f} PSOR {p['psor']:.6f} BS {p['bs']:.6f}; max|IT-PSOR| {p['max_grid_diff']:.2e}; max|BS-PSOR| {p['bs_psor_grid_diff']:.2e}; sweeps {p['sweeps_mean']:.1f}/{p['sweeps_max']}")
    return out


def run_T4(log: Log, ladder, workers, fast: bool):
    log.section("T4  Kou American put (Toivanen parameters) at S = 90, 100, 110")
    out = {"literature_values": LIT_TOIVANEN, "literature_source": LIT_SOURCE,
           "literature_values_checked_against": "salmi2011 Table 1 (p. 828), digit by digit",
           "toivanen2008_table_consulted": False}
    tasks = []
    lads = {}
    for S0 in S_EVAL:
        lad = list(ladder) + ([(12800, 6400)] if (S0 == 90.0 and not fast) else [])
        lads[S0] = lad
        for (M, N) in lad:
            tasks.append((TOI, 100.0, 0.25, M, N, "put", True, math.log(S0), _jm_for(M), "hat",
                          (S0 == 100.0 and M == ladder[-1][0]), [S0], None))
    results = pmap(_solve_point, tasks, workers)
    k = 0
    boundary = None
    boundary_dx = None
    for S0 in S_EVAL:
        rows = []
        for (M, N) in lads[S0]:
            r = results[k]
            k += 1
            rows.append(dict(M=M, N=N, dx=r["dx"], V=r["prices"][0], runtime=r["runtime"]))
            if "boundary" in r:
                boundary, boundary_dx = r["boundary"], r["dx"]
            log(f"  S0={S0:.0f} M={M:5d} N={N:5d} dx={r['dx']:.5f}  V_IT={r['prices'][0]:.8f}  ({r['runtime']:.2f}s)")
        vals = [r["V"] for r in rows]
        diffs = np.diff(vals)
        for i, r in enumerate(rows):
            r["diff"] = float(diffs[i - 1]) if i >= 1 else None
            r["ratio"] = float(diffs[i - 2] / diffs[i - 1]) if i >= 2 and diffs[i - 1] != 0 and diffs[i - 2] != 0 else None
        rich = richardson(vals[-2], vals[-1])
        lit = LIT_TOIVANEN[S0]
        out[str(int(S0))] = dict(rows=rows, richardson=rich, error_estimate=abs(vals[-1] - rich), literature=lit,
                                 richardson_minus_literature=rich - lit)
        log(f"  S0={S0:.0f}: differences {['%.2e' % d for d in diffs]}; Richardson {rich:.6f} (error est. {abs(vals[-1]-rich):.1e}); "
            f"literature {lit:.6f}; Richardson - literature {rich-lit:+.2e}")
    if boundary is not None:
        tb, Sb = boundary[-1]
        Mb, Nb = ladder[-1]
        out["boundary_1600_800"] = dict(S_star_T=Sb, dx=boundary_dx, M=Mb, N=Nb, tau=[b[0] for b in boundary], S=[b[1] for b in boundary])
        log(f"  exercise boundary at tau=T on ({Mb},{Nb}): S*(T) = {Sb:.3f} (dx={boundary_dx:.5f}); S=90 lies {90-Sb:+.2f} above it")
    # The exact discrete LCP (Brennan-Schwartz) on the grids of the ladders, next to the splitting
    tasks = [(TOI, 100.0, 0.25, M, N, math.log(S0), _jm_for(M), [S0]) for S0 in S_EVAL for (M, N) in ladder]
    results = pmap(_solve_it_bs, tasks, workers)
    k = 0
    for S0 in S_EVAL:
        d4 = out[str(int(S0))]
        rows = []
        for (M, N) in ladder:
            r = results[k]
            k += 1
            it_lad = next(x["V"] for x in d4["rows"] if (x["M"], x["N"]) == (M, N))
            if abs(r["it"][0] - it_lad) > 1e-12:
                log(f"  warning: IT value of the BS comparison at ({M},{N}) differs from the ladder by {r['it'][0]-it_lad:+.1e}")
            rows.append(dict(M=M, N=N, V=r["bs"][0], it_minus_bs=r["it"][0] - r["bs"][0],
                             max_grid_it_minus_bs=r["max_grid_it_minus_bs"], time_bs=r["time_bs"]))
        d, q = _ratios([x["V"] for x in rows])
        for x, dd, qq in zip(rows, d, q):
            x["diff"], x["ratio"] = dd, qq
        gq = [None] + [rows[i - 1]["max_grid_it_minus_bs"] / rows[i]["max_grid_it_minus_bs"] for i in range(1, len(rows))]
        for x, g in zip(rows, gq):
            x["max_grid_factor"] = g
        vals = [x["V"] for x in rows]
        rich_bs = richardson(vals[-2], vals[-1])
        lit = LIT_TOIVANEN[S0]
        d4["bs_rows"] = rows
        d4["bs_richardson"] = rich_bs
        d4["bs_richardson_minus_literature"] = rich_bs - lit
        d4["it_minus_bs_richardson"] = d4["richardson"] - rich_bs
        log(f"  S0={S0:.0f} Brennan-Schwartz ladder: " + " ".join(f"{v:.8f}" for v in vals)
            + f"; ratios {[round(x['ratio'], 2) for x in rows if x['ratio'] is not None]}; Richardson {rich_bs:.8f} "
            f"(minus literature {rich_bs-lit:+.2e}); IT-BS at S0 " + " ".join(f"{x['it_minus_bs']:+.2e}" for x in rows)
            + "; max|IT-BS| over the grid " + " ".join(f"{x['max_grid_it_minus_bs']:.2e}" for x in rows))
    # IT vs PSOR vs Brennan-Schwartz
    cmp_rows = []
    for (M, N) in [(200, 100), (400, 200), (800, 400)]:
        s_it = price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=True)
        s_ps = price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=True, lcp_method="psor")
        s_bs = price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=True, lcp_method="bs")
        row = dict(M=M, N=N, it=[float(v) for v in s_it.price(S_EVAL)], psor=[float(v) for v in s_ps.price(S_EVAL)],
                   bs=[float(v) for v in s_bs.price(S_EVAL)], max_grid_diff=float(np.max(np.abs(s_it.V - s_ps.V))),
                   bs_psor_grid_diff=float(np.max(np.abs(s_bs.V - s_ps.V))), sweeps_mean=float(np.mean(s_ps.psor_iters)),
                   sweeps_max=int(max(s_ps.psor_iters)), time_it=s_it.runtime, time_psor=s_ps.runtime, time_bs=s_bs.runtime)
        cmp_rows.append(row)
        log(f"  ({M},{N}): IT {' '.join('%.6f' % v for v in row['it'])} | PSOR {' '.join('%.6f' % v for v in row['psor'])} | BS {' '.join('%.6f' % v for v in row['bs'])} "
            f"| max|IT-PSOR| {row['max_grid_diff']:.2e} max|BS-PSOR| {row['bs_psor_grid_diff']:.2e} sweeps {row['sweeps_mean']:.1f}/{row['sweeps_max']} ({s_ps.runtime:.1f}s)")
    out["it_vs_psor"] = cmp_rows
    return out


# =============================================================================
# T8  Fixed-dx temporal ladders of the Kou put; time-converged exact-LCP reference; American error split
# =============================================================================
def run_T8(log: Log, workers, fast: bool):
    tl_M = 800 if fast else TL_M
    tl_N = TL_N[:6] if fast else TL_N
    deep = {800: (1600, 3200), 1600: (800, 1600, 3200)} if fast else TL_DEEP
    split_grids = ((400, 200), (400, 1600), (3200, 200)) if fast else ((800, 400), (800, 3200), (6400, 400))
    log.section(f"T8  Kou put (Toivanen parameters): fixed-dx temporal ladders at M={tl_M}, N={tl_N[0]}..{tl_N[-1]}, for the\n"
                "    European put, the splitting (IT) and the exact LCP (Brennan-Schwartz, BS); deeper BS time ladders at\n"
                f"    M={', '.join(str(m) for m in deep)} build a time-converged reference; error split of the American put at "
                f"{split_grids[0]}")
    methods = {"eu": dict(american=False), "it": dict(american=True), "bs": dict(american=True, lcp_method="bs")}
    tasks, keys = [], []
    for S0 in TL_DEEP_S:                                       # heavy tasks first
        for M, Ns in deep.items():
            for N in Ns:
                tasks.append((TOI, 100.0, 0.25, "put", M, N, math.log(S0), [S0],
                              dict(american=True, lcp_method="bs", jump_method=_jm_for(M))))
                keys.append(("deep", S0, M, N))
    for S0 in S_EVAL:
        for meth, kw in methods.items():
            for N in tl_N:
                tasks.append((TOI, 100.0, 0.25, "put", tl_M, N, math.log(S0), [S0], dict(kw, jump_method=_jm_for(tl_M))))
                keys.append(("tl", S0, meth, N))
    for (M, N) in split_grids:
        for meth in ("it", "bs"):
            tasks.append((TOI, 100.0, 0.25, "put", M, N, math.log(100.0), [100.0], dict(methods[meth], jump_method=_jm_for(M))))
            keys.append(("split", meth, M, N))
    res = dict(zip(keys, pmap(_solve_kw, tasks, workers)))
    out = dict(M=tl_M, N=list(tl_N), ladders={}, deep={}, reference={}, split={})
    for S0 in S_EVAL:
        out["ladders"][str(int(S0))] = {}
        for meth in methods:
            vals = [res[("tl", S0, meth, N)]["prices"][0] for N in tl_N]
            d, q = _ratios(vals)
            out["ladders"][str(int(S0))][meth] = dict(V=vals, diff=d, ratio=q,
                                                       order=[math.log2(x) if (x is not None and x > 0) else None for x in q])
            log(f"  S0={S0:.0f} {meth}: V " + " ".join(f"{v:.8f}" for v in vals))
            log(f"           time ratios " + ", ".join("--" if x is None else f"{x:.2f}" for x in q[2:]))
    for S0 in TL_DEEP_S:
        dd = {}
        for M, Ns in deep.items():
            Nall = sorted(set(([n for n in tl_N] if M == tl_M else []) + list(Ns)))
            vals = [res[("tl", S0, "bs", N)]["prices"][0] if (M == tl_M and N in tl_N) else res[("deep", S0, M, N)]["prices"][0]
                    for N in Nall]
            d, q = _ratios(vals)
            rho = q[-1]
            tail = d[-1] / (rho - 1.0) if (rho is not None and rho > 1.0) else None
            dd[str(M)] = dict(N=Nall, V=vals, diff=d, ratio=q, tail=tail, V_last=vals[-1],
                              V_extrap=(vals[-1] + tail) if tail is not None else None)
            log(f"  S0={S0:.0f} BS deep time ladder M={M}: N {Nall}; V " + " ".join(f"{v:.9f}" for v in vals)
                + "; ratios " + ", ".join("--" if x is None else f"{x:.2f}" for x in q[2:]) + f"; tail estimate {tail:+.2e}")
        out["deep"][str(int(S0))] = dd
        Ms = sorted(int(m) for m in dd)
        v1, v2 = dd[str(Ms[0])], dd[str(Ms[1])]
        ref = richardson(v1["V_last"], v2["V_last"])
        ref_x = richardson(v1["V_extrap"], v2["V_extrap"])
        lit = LIT_TOIVANEN[S0]
        out["reference"][str(int(S0))] = dict(value=ref, value_tail_corrected=ref_x, tail_effect=ref_x - ref,
                                              minus_literature=ref - lit, M=Ms, N_last=v1["N"][-1])
        log(f"  S0={S0:.0f}: time-converged exact-LCP reference (space Richardson of the N={v1['N'][-1]} values) {ref:.9f}; "
            f"with the geometric tail {ref_x:.9f}; minus literature {ref-lit:+.2e}")
    ref100 = out["reference"]["100"]["value"]
    for meth in ("it", "bs"):
        out["split"][meth] = []
        for (M, N) in split_grids:
            v = res[("split", meth, M, N)]["prices"][0]
            out["split"][meth].append(dict(M=M, N=N, V=v, err=v - ref100))
        log(f"  American error split ({meth}) at S0=100 against the reference: "
            + "; ".join(f"({x['M']},{x['N']}) {x['err']:+.3e}" for x in out["split"][meth]))
    # temporal part of the error on the ladder grid (tl_M, tl_M/2) at S0 = 100
    lad = out["ladders"]["100"]
    iN = tl_N.index(tl_M // 2) if (tl_M // 2) in tl_N else None
    if iN is not None:
        v_inf = out["deep"]["100"][str(tl_M)]["V_extrap"]
        out["share_ladder_grid"] = {
            meth: dict(M=tl_M, N=tl_M // 2, total=lad[meth]["V"][iN] - ref100, temporal=lad[meth]["V"][iN] - v_inf)
            for meth in ("it", "bs")}
        for meth, x in out["share_ladder_grid"].items():
            log(f"  ({tl_M},{tl_M//2}) {meth}: error {x['total']:+.3e}, of which temporal {x['temporal']:+.3e}")
    return out


# =============================================================================
# T9  American calls with a continuous dividend yield (lambda = 0) against binomial references
# =============================================================================
def run_T9(log: Log, workers, fast: bool):
    grids = CALL_GRIDS[:2] if fast else CALL_GRIDS
    log.section("T9  American calls with a dividend yield q > 0 (lambda = 0): FD against BBSR; put-call symmetry\n"
                "    C(S,K,r,q) = P(K,S,q,r) with the put solved on the mirrored problem")
    tasks, keys = [], []
    for c, cs in enumerate(CALL_CASES):
        mdl = Kou(sigma=cs["sigma"], r=cs["r"], q=cs["q"])
        dual = Kou(sigma=cs["sigma"], r=cs["q"], q=cs["r"])
        for (M, N) in grids:
            for am in (True, False):
                tasks.append((mdl, cs["K"], cs["T"], "call", M, N, math.log(cs["S0"]), [cs["S0"]], dict(american=am)))
                keys.append((c, "call", am, M))
            tasks.append((dual, cs["S0"], cs["T"], "put", M, N, math.log(cs["K"]), [cs["K"]], dict(american=True)))
            keys.append((c, "dual_put", True, M))
    res = dict(zip(keys, pmap(_solve_kw, tasks, workers)))
    out = dict(cases=[])
    for c, cs in enumerate(CALL_CASES):
        bref = binomial_refs(cs["S0"], cs["K"], cs["T"], cs["r"], cs["q"], cs["sigma"], "call")
        eu = float(bs_price(cs["S0"], cs["K"], cs["T"], cs["r"], cs["q"], cs["sigma"], "call"))
        rows = []
        for (M, N) in grids:
            am = res[(c, "call", True, M)]["prices"][0]
            e = res[(c, "call", False, M)]["prices"][0]
            dp = res[(c, "dual_put", True, M)]["prices"][0]
            rows.append(dict(M=M, N=N, dx=res[(c, "call", True, M)]["dx"], am=am, eu=e, err_am=am - bref["ref"],
                             err_eu=e - eu, eep_fd=am - e, eep_err=(am - e) - (bref["ref"] - eu), dual_put=dp,
                             call_minus_dual_put=am - dp))
        orders = observed_orders([abs(r["err_am"]) for r in rows], [r["dx"] for r in rows])
        rows[0]["order"] = None
        for r, o in zip(rows[1:], orders):
            r["order"] = o
        case = dict(cs, binomial=bref, ref=bref["ref"], bs_european=eu, eep_ref=bref["ref"] - eu, rows=rows)
        out["cases"].append(case)
        log(f"  case {c+1}: sigma={cs['sigma']} r={cs['r']} q={cs['q']} T={cs['T']:.6f} S0={cs['S0']} K={cs['K']}: BBSR "
            f"{bref['ref']:.8f} (CRR Richardson {bref['crr_rich']:.8f}); BS European {eu:.8f}; EEP {bref['ref']-eu:.6f}")
        for r in rows:
            log(f"    ({r['M']},{r['N']}): Am call {r['am']:.8f} (err {r['err_am']:+.2e}); Eu {r['eu']:.8f} (err {r['err_eu']:+.2e}); "
                f"EEP err {r['eep_err']:+.2e}; dual put {r['dual_put']:.8f} (call - dual put {r['call_minus_dual_put']:+.2e})")
        log(f"    observed orders {[round(o, 2) for o in orders]}")
    return out


AM_WRAP = 100         # characters of LaTeX source per full-width text row of Table verif-american; the rows
                      # are zero-width \rlap boxes, so they never widen the last column of a panel


def table_T34(T3, T4, T8=None):
    """Table tab:verif-american: one float with three panels, each its own full-width tabular, so that Panel B
    can show the three ladders side by side (rows = grids, one (V, Delta, ratio) triple per S_0) without
    widening the columns of Panels A and C."""
    def r2(x):
        return fnum(x, 2) if x is not None else "--"

    # Panel A
    c1, c2 = T3["case1"], T3["case2"]
    A = [["$\\Mx$", "$\\Nt$", "$V_{\\mathrm{IT}}$ (1)", "$V-V_{\\mathrm{ref}}$", "ratio", "order", "$V_{\\mathrm{IT}}$ (2)",
          "$V-V_{\\mathrm{ref}}$", "ratio", "order"], "midrule"]
    for ra, rb in zip(c1["rows"], c2["rows"]):
        A.append([fint(ra["M"]), fint(ra["N"]), fnum(ra["V"], 6), fsci(ra["err"], 2, True), r2(ra["ratio"]), r2(ra["order"]),
                  fnum(rb["V"], 6), fsci(rb["err"], 2, True), r2(rb["ratio"]), r2(rb["order"])])
    nb = BBSR_N[-1]
    A.append(("text", f"$V_{{\\mathrm{{ref}}}}$ (BBSR, $n={nb}$): {fnum(c1['ref'], 7)} / {fnum(c2['ref'], 7)}; Richardson of the two finest "
                      f"grids {fnum(c1['richardson'], 6)} / {fnum(c2['richardson'], 6)} ({fsci(c1['richardson_minus_ref'], 1, True)} / "
                      f"{fsci(c2['richardson_minus_ref'], 1, True)} from $V_{{\\mathrm{{ref}}}}$)"))
    A.append(("text", "Ratios with Brennan--Schwartz: "
                      + ", ".join(r2(r["ratio"]) for r in c1["rows_bs"][2:]) + " / "
                      + ", ".join(r2(r["ratio"]) for r in c2["rows_bs"][2:])
                      + "; splitting with $\\Nt=4\\Mx$: "
                      + ", ".join(r2(r["ratio"]) for r in c1["rows_time8"][2:]) + " / "
                      + ", ".join(r2(r["ratio"]) for r in c2["rows_time8"][2:])
                      + f", Richardson {fsci(c1['richardson_time8_minus_ref'], 1, True)} / "
                      + f"{fsci(c2['richardson_time8_minus_ref'], 1, True)} from $V_{{\\mathrm{{ref}}}}$"))
    # Panel B: the three ladders side by side (a grid missing from a ladder leaves its cells empty)
    svals = ("90", "100", "110")
    B = [("raw", " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$S_0={s}$}}" for s in svals) + r" \\"),
         ("raw", "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(svals)))),
         ["$\\Mx$", "$\\Nt$"] + ["$V_{\\mathrm{IT}}$", "$\\Delta$", "ratio"] * len(svals), "midrule"]
    grids = []
    for s in svals:
        for r in T4[s]["rows"]:
            if (r["M"], r["N"]) not in grids:
                grids.append((r["M"], r["N"]))
    for (M, N) in grids:
        cells = [fint(M), fint(N)]
        for s in svals:
            r = next((x for x in T4[s]["rows"] if (x["M"], x["N"]) == (M, N)), None)
            if r is None:
                cells += ["", "", ""]
            else:
                cells += [fnum(r["V"], 8), fsci(r["diff"], 2) if r["diff"] is not None else "--", r2(r["ratio"])]
        B.append(cells)
    B.append(("text", "Richardson (error estimate) at $S_0=90$, $100$, $110$: "
                      + ", ".join(f"{fnum(T4[s]['richardson'], 6)} ({fsci(T4[s]['error_estimate'], 1)})" for s in svals)
                      + "; literature values " + ", ".join(fnum(T4[s]["literature"], 6) for s in svals)
                      + "; Richardson $-$ literature "
                      + ", ".join(fsci(T4[s]["richardson_minus_literature"], 1, True) for s in svals)))
    if all("bs_rows" in T4[s] for s in svals):
        B.append(("text", "Brennan--Schwartz on the same grids: ratios at $S_0=100$ "
                          + ", ".join(r2(x["ratio"]) for x in T4["100"]["bs_rows"][2:])
                          + "; Richardson " + ", ".join(fnum(T4[s]["bs_richardson"], 7) for s in svals)
                          + ", minus literature " + ", ".join(fsci(T4[s]["bs_richardson_minus_literature"], 1, True) for s in svals)))
    if T8:
        rf = T8["reference"]
        B.append(("text", f"Time-converged exact-LCP reference (Brennan--Schwartz with $\\Nt={rf['100']['N_last']}$ on "
                          f"$\\Mx={rf['100']['M'][0]}$ and ${rf['100']['M'][1]}$, Richardson in space): "
                          + ", ".join(f"$S_0={s}$: {fnum(rf[s]['value'], 7)} ({fsci(rf[s]['minus_literature'], 1, True)} "
                                      f"from the literature)" for s in ("100", "110") if s in rf)))
    # Panel C: splitting against the exact LCP on the grids of Panel B; PSOR on the three coarsest
    psor = {(r["M"], r["N"]): r for r in T4["it_vs_psor"]}
    C = [["$\\Mx$", "$\\Nt$", "IT$-$BS (90)", "IT$-$BS (100)", "IT$-$BS (110)", "$\\max_i|\\mathrm{IT}-\\mathrm{BS}|$", "factor",
          "$\\max_i|\\mathrm{BS}-\\mathrm{PSOR}|$", "sweeps"], "midrule"]
    bs100 = [x for x in T4["100"].get("bs_rows", []) if x["M"] >= 200]
    for k, x in enumerate(bs100):
        M, N = x["M"], x["N"]
        cells = [fint(M), fint(N)]
        for s in svals:
            y = next((z for z in T4[s]["bs_rows"] if (z["M"], z["N"]) == (M, N)), None)
            cells.append(fsci(y["it_minus_bs"], 2, True) if y else "")
        cells += [fsci(x["max_grid_it_minus_bs"]), r2(x["max_grid_factor"]) if k > 0 else "--"]
        p = psor.get((M, N))
        cells += [fsci(p["bs_psor_grid_diff"], 1), f"{p['sweeps_mean']:.1f}/{p['sweeps_max']}"] if p else ["", ""]
        C.append(cells)
    panels = [
        (r"Panel A: $\lambda=0$ American put, $S_0=K=100$, $r=0.05$; case 1: $\sigma=0.3$, $T=0.5$; case 2: $\sigma=0.2$, $T=1$",
         10, A),
        (r"Panel B: Kou American put, Toivanen parameters, $K=100$, $T=0.25$ (grid centered at $\ln S_0$)", 11, B),
        (r"Panel C: Ikonen--Toivanen splitting (IT) against the exact discrete LCP (Brennan--Schwartz, BS) and PSOR", 9, C),
    ]
    b = T4.get("boundary_1600_800")
    bnote = (f"On the $({b['M']},{b['N']})$ grid the exercise boundary at $\\tau=T$ is $S^*(T)={b['S_star_T']:.3f}$ "
             f"($\\dx={b['dx']:.5f}$, i.e. $\\pm{b['S_star_T']*b['dx']:.2f}$ in $S$); $S_0=90$ lies ${90-b['S_star_T']:+.2f}$ above it, "
             "which is why its convergence is irregular.  ") if b else ""
    notes = (r"$\Delta$ is the difference between successive grid values and ``ratio'' the ratio of successive $\Delta$ (4 for second order); "
             r"``order'' is $\log_2$ of the ratio of successive $|V-V_{\mathrm{ref}}|$.  Richardson uses the two finest grids with order two.  "
             r"$V_{\mathrm{ref}}$ in Panel A is the binomial Black--Scholes price with Richardson extrapolation (BBSR) of "
             r"\citet{broadiedetemple1996}.  The literature values of Panel B are the reference prices that \citet{salmi2011} list in their "
             r"Table~1 for this test case of \citet{toivanen2008}; Toivanen's own table was not consulted.  "
             + bnote +
             r"In Panel C, IT$-$BS is taken at $S_0$ on the grid of Panel B and $\max_i$ over the grid centered at $\ln K$, "
             r"``factor'' is the ratio of successive maxima, and PSOR ($\sorw=1.3$, max-norm tolerance $10^{-10}$) runs on the "
             r"three coarsest grids, ``sweeps'' being its mean/maximum number of sweeps per time step.  PSOR and BS solve the LCP of each step to the stopping "
             r"tolerance (their difference is the PSOR stopping error), whereas IT carries a splitting error that vanishes "
             r"as $\dtau\to0$ on a fixed grid (Section~\ref{sec:lcp}).")
    write_american_table(
        r"American puts: $\lambda=0$ against a converged binomial reference (Panel A), the Kou test case "
        r"of \citet{toivanen2008} at $S_0=90,100,110$ (Panel B), and the Ikonen--Toivanen splitting against the exact discrete "
        r"LCP (Panel C).",
        "tab:verif-american", panels, notes)


def write_american_table(caption: str, label: str, panels, notes: str) -> Path:
    """Writer of tables/verif_american.tex with the booktabs conventions of verify_common.write_table (italic
    panel titles, full-width text rows, a note minipage).  Each panel is its own tabular* of width \\linewidth
    (columns spread evenly), stacked in one float and joined by the rules, so panels with 8 and 11 columns do
    not share column widths.  Placement [tbp]: the float is more than half a page tall."""
    out = [f"% generated by code/scripts/{Path(sys.argv[0]).name if sys.argv else 'verify_core.py'} -- do not edit by hand",
           r"\begin{table}[tbp]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\footnotesize",
           r"\setlength{\tabcolsep}{3pt}"]
    for k, (title, ncol, rows) in enumerate(panels):
        out.append(f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{'r' * ncol}}}")
        out.append(r"\toprule" if k == 0 else r"\midrule")
        for line in wrap_tex(title, AM_WRAP):
            out.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\rlap{{\\emph{{{line}}}}}}} \\\\")
        out.append(r"\addlinespace[2pt]")
        for row in rows:
            if isinstance(row, str) and row == "midrule":
                out.append(r"\midrule")
            elif isinstance(row, tuple) and row[0] == "text":
                for line in wrap_tex(row[1], AM_WRAP):
                    out.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\rlap{{{line}}}}} \\\\")
            elif isinstance(row, tuple) and row[0] == "raw":
                out.append(row[1])
            else:
                assert len(row) == ncol, row
                out.append(" & ".join(str(c) for c in row) + r" \\")
        if k == len(panels) - 1:
            out.append(r"\bottomrule")
        out.append(r"\end{tabular*}")
        if k < len(panels) - 1:
            out.append(r"\par\nointerlineskip")
    out += [r"\par\smallskip", r"\begin{minipage}{0.96\linewidth}\footnotesize", notes, r"\end{minipage}", r"\end{table}"]
    path = TABLES / "verif_american.tex"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


# =============================================================================
# T5  Volatility sweep + kernel-resolution and stability demonstrations
# =============================================================================
def run_T5(log: Log, kernel_Ms):
    log.section("T5  Volatility sweep: lambda=0.3 p=0.4 eta1=25 eta2=20 T=9/252 S0=K=100 r=0.05")
    out = {"sigma_rows": []}
    T5T = 9.0 / 252.0
    for sig in (0.3, 0.6, 1.0, 1.5):
        mdl = Kou(sigma=sig, r=0.05, lam=0.3, p=0.4, eta1=25.0, eta2=20.0)
        cosv = price_european_cos(mdl, 100.0, 100.0, T5T, "put", N=2 ** 12, Lc=10.0)
        cosv14 = price_european_cos(mdl, 100.0, 100.0, T5T, "put", N=2 ** 14, Lc=12.0)
        eu = price_fd(mdl, Option(100.0, T5T), Grid(800, 200), american=False)
        am = price_fd(mdl, Option(100.0, T5T), Grid(800, 200), american=True)
        am_ps = price_fd(mdl, Option(100.0, T5T), Grid(200, 50), american=True, lcp_method="psor")
        am_it_small = price_fd(mdl, Option(100.0, T5T), Grid(200, 50), american=True)
        bound = np.maximum(100.0 * math.exp(-0.05 * T5T) - eu.S, 0.0)
        row = dict(sigma=sig, dx=eu.dx, dt=eu.dt, lam_dt=eu.lam_dt, sig2dtdx2=sig ** 2 * eu.dt / eu.dx ** 2, L=eu.L,
                   eta2_dx=20 * eu.dx,
                   mass_hat=IMEXCNABSolver(mdl, Option(100.0, T5T), Grid(800, 200)).mass_check(),
                   mass_trap=IMEXCNABSolver(mdl, Option(100.0, T5T), Grid(800, 200), quadrature="trap").mass_check(),
                   eu_fd=float(eu.price(100.0)), cos=float(cosv), cos14=float(cosv14), fd_minus_cos=float(eu.price(100.0) - cosv),
                   am_it=float(am.price(100.0)), am_it_small=float(am_it_small.price(100.0)), am_psor_small=float(am_ps.price(100.0)),
                   it_psor_grid_diff=float(np.max(np.abs(am_it_small.V - am_ps.V))),
                   min_V_eu=float(eu.V.min()), max_bound_minus_eu=max(0.0, float(np.max(bound - eu.V))),
                   max_payoff_minus_am=max(0.0, float(np.max(np.maximum(100.0 - am.S, 0.0) - am.V))),
                   mono_eu=float(np.max(np.diff(eu.V))), mono_am=float(np.max(np.diff(am.V))),
                   psor_mean=float(np.mean(am_ps.psor_iters)), psor_max=int(max(am_ps.psor_iters)))
        out["sigma_rows"].append(row)
        log(f"  sigma={sig}: dx={row['dx']:.5f} lam*dt={row['lam_dt']:.2e} sig^2dt/dx^2={row['sig2dtdx2']:.2f} eta2*dx={row['eta2_dx']:.3f} "
            f"mass hat/trap {row['mass_hat']:.1e}/{row['mass_trap']:.1e}")
        log(f"    Eur FD(800,200) {row['eu_fd']:.6f} COS {row['cos']:.6f} ({row['cos14']:.6f}) FD-COS {row['fd_minus_cos']:+.2e}; "
            f"Am IT(800,200) {row['am_it']:.6f}; IT(200,50) {row['am_it_small']:.6f} PSOR(200,50) {row['am_psor_small']:.6f} |IT-PSOR| {row['it_psor_grid_diff']:.2e}")
        log(f"    min V_eu {row['min_V_eu']:+.2e}; max(bound-V_eu) {row['max_bound_minus_eu']:.2e}; max(payoff-V_am) {row['max_payoff_minus_am']:.2e}; "
            f"max increase eu/am {row['mono_eu']:+.2e}/{row['mono_am']:+.2e}; PSOR sweeps {row['psor_mean']:.1f}/{row['psor_max']}")
    # kernel-resolution demonstration: trapezoid vs hat when eta*dx is not small
    p0 = 24.0 / 45.0  # kappa = 0 for eta1 = 25, eta2 = 20
    mdl40 = Kou(sigma=0.1, r=0.05, lam=40.0, p=p0, eta1=25.0, eta2=20.0)
    cos40 = price_european_cos(mdl40, 100.0, 100.0, 1.0, "put", N=2 ** 14, Lc=12.0)
    log(f"  kernel-resolution demonstration (lambda=40, p=24/45, eta1=25, eta2=20, sigma=0.1, T=1, L=3, N=200): COS = {cos40:.6f}")
    kern = dict(cos=float(cos40), M=[], eta_dx=[], mass_rel_trap=[], mass_rel_hat=[], V_trap=[], V_hat=[], err_trap=[], err_hat=[], maxV_trap=[], maxV_hat=[],
                N_fixed=200, N_joint=[], V_hat_joint=[], err_hat_joint=[])
    for M in kernel_Ms:
        vals = {}
        for quad in ("trap", "hat"):
            s = IMEXCNABSolver(mdl40, Option(100.0, 1.0), Grid(M, 200, L=3.0), quadrature=quad)
            res = s.solve()
            vals[quad] = (s.mass_check() / 40.0, float(res.price(100.0)), float(res.V.max()), s.dx)
        rj = price_fd(mdl40, Option(100.0, 1.0), Grid(M, M // 2, L=3.0), american=False)      # space and time together
        kern["N_joint"].append(M // 2)
        kern["V_hat_joint"].append(float(rj.price(100.0)))
        kern["err_hat_joint"].append(abs(float(rj.price(100.0)) - cos40))
        kern["M"].append(M)
        kern["eta_dx"].append(20 * vals["hat"][3])
        kern["mass_rel_trap"].append(vals["trap"][0])
        kern["mass_rel_hat"].append(vals["hat"][0])
        kern["V_trap"].append(vals["trap"][1])
        kern["V_hat"].append(vals["hat"][1])
        kern["err_trap"].append(abs(vals["trap"][1] - cos40))
        kern["err_hat"].append(abs(vals["hat"][1] - cos40))
        kern["maxV_trap"].append(vals["trap"][2])
        kern["maxV_hat"].append(vals["hat"][2])
        log(f"    M={M:5d} eta2*dx={20*vals['hat'][3]:.3f}: trap mass rel {vals['trap'][0]:.1e} V {vals['trap'][1]:.4f} (err {vals['trap'][1]-cos40:+.2e}, max V {vals['trap'][2]:.1f}); "
            f"hat mass rel {vals['hat'][0]:.1e} V {vals['hat'][1]:.4f} (err {vals['hat'][1]-cos40:+.2e})")
    out["kernel_demo"] = kern
    # stability demonstration with lambda*dt > 1 (hat weights, no Rannacher)
    mdl400 = Kou(sigma=0.1, r=0.05, lam=400.0, p=p0, eta1=25.0, eta2=20.0)
    cos400 = price_european_cos(mdl400, 100.0, 100.0, 1.0, "put", N=2 ** 14, Lc=12.0)
    s = IMEXCNABSolver(mdl400, Option(100.0, 1.0), Grid(200, 500, L=3.0))
    Ns = (1000, 500, 300, 200, 100)
    scan = cnab_stability_scan_kernel(s, [400.0 / N for N in Ns])
    stab = dict(cos=float(cos400), peclet=abs(mdl400.drift_x) * s.dx / mdl400.sigma ** 2, rows=[])
    log(f"  stability demonstration (lambda=400, M=200, L=3, hat weights, no Rannacher): COS {cos400:.6f}; cell Peclet {stab['peclet']:.3f}")
    for N, mz in zip(Ns, scan):
        with np.errstate(all="ignore"):
            res = price_fd(mdl400, Option(100.0, 1.0), Grid(200, N, L=3.0), american=False, rannacher_half_steps=0)
        row = dict(N=N, lam_dt=res.lam_dt, max_root=float(mz), V=float(res.price(100.0)), maxabsV=float(np.nanmax(np.abs(res.V))),
                   minV=float(np.nanmin(res.V)), nan_count=int(np.isnan(res.V).sum()))
        stab["rows"].append(row)
        log(f"    N={N:4d}: lambda*dt={row['lam_dt']:.3f} max|z|={mz:.4f} V(100)={row['V']:.6g} max|V|={row['maxabsV']:.3e} nan={row['nan_count']}")
    out["stability_demo"] = stab
    return out


def table_T5(T5):
    rows = [("panel", r"Panel A: European and American put prices, $(\Mx,\Nt)=(800,200)$"),
            ["$\\sigma$", "$\\dx$", "$\\lambda\\dtau$", "$\\sigma^2\\dtau/\\dx^2$", "$V_{\\mathrm{eu}}^{\\mathrm{FD}}$", "$V_{\\mathrm{eu}}^{\\COS}$",
             "FD$-$COS", "$V_{\\mathrm{am}}^{\\mathrm{IT}}$"]]
    for r in T5["sigma_rows"]:
        rows.append([fnum(r["sigma"], 1), fnum(r["dx"], 5), fsci(r["lam_dt"]), fnum(r["sig2dtdx2"], 2), fnum(r["eu_fd"], 6),
                     fnum(r["cos"], 6), fsci(r["fd_minus_cos"], 2, True), fnum(r["am_it"], 6)])
    rows.append(("panel", r"Panel B: diagnostics; IT and PSOR on the $(200,50)$ grid, monotonicity on the $(800,200)$ grid"))
    rows.append(["$\\sigma$", "IT$(200,50)$", "PSOR$(200,50)$", "$\\max|$IT$-$PSOR$|$", "sweeps", "$\\max\\Delta_i V_{\\mathrm{eu}}$",
                 "$\\max\\Delta_i V_{\\mathrm{am}}$", "mass err.\\ trap"])
    for r in T5["sigma_rows"]:
        rows.append([fnum(r["sigma"], 1), fnum(r["am_it_small"], 6), fnum(r["am_psor_small"], 6), fsci(r["it_psor_grid_diff"]),
                     f"{r['psor_mean']:.1f}/{r['psor_max']}", fsci(r["mono_eu"], 2, True), fsci(r["mono_am"], 2, True), fsci(r["mass_trap"], 1)])
    k = T5["kernel_demo"]
    kd = ", ".join(f"$\\Mx={M}$: {fsci(mt, 1)} vs {fsci(mh, 1)}" for M, mt, mh in zip(k["M"], k["mass_rel_trap"], k["mass_rel_hat"]))
    ke = ", ".join(f"$\\Mx={M}$: {fsci(et, 1)} vs {fsci(eh, 1)}" for M, et, eh in zip(k["M"], k["err_trap"], k["err_hat"]))
    if k.get("err_hat_joint"):
        ke += ("; hat weights with $\\Nt=\\Mx/2$ instead of $\\Nt=200$: "
               + ", ".join(f"{fsci(e, 1)}" for e in k["err_hat_joint"]))
    st = T5["stability_demo"]
    sd = ", ".join(f"$\\lambda\\dtau={r['lam_dt']:.1f}$: $\\max|z|={r['max_root']:.4f}$, $V(100)={r['V']:.4f}$" for r in st["rows"])
    notes = (r"$\lambda=0.3$, $p=0.4$, $\eta_1=25$, $\eta_2=20$, $T=9/252$, $S_0=K=100$, $r=0.05$, $q=0$.  $\max\Delta_i V$ is the largest "
             r"increase of the put value between adjacent nodes (a put is non-increasing in $S$, so a non-positive value is correct); "
             r"the payoff constraint $V_{\mathrm{am}}\ge\payoff$ and the European lower bound hold on every grid (maximum violations "
             + ", ".join(fsci(max(r["max_payoff_minus_am"], r["max_bound_minus_eu"]), 1) for r in T5["sigma_rows"]) +
             r").  The hat-weight mass error is below $10^{-13}$ in all four cases; the trapezoid value is listed.  "
             r"Kernel-resolution demonstration ($\lambda=40$, $p=24/45$ so $\kappa=0$, $\eta_1=25$, $\eta_2=20$, $\sigma=0.1$, $T=1$, "
             f"$L=3$, $\\Nt=200$, COS value {k['cos']:.6f}): relative mass error trapezoid vs hat {kd}; price error {ke}.  "
             f"Stability demonstration ($\\lambda=400$, $\\Mx=200$, no Rannacher, COS value {st['cos']:.6f}): {sd}; no blow-up at "
             r"$\lambda\dtau>1$, as the kernel-specific scan predicts.")
    write_table("verif_highvol.tex",
                r"Volatility sweep with background jumps: FD against COS for the European put, Ikonen--Toivanen against PSOR for the "
                r"American put, monotonicity and constraint checks, and $\lambda\dtau$.",
                "tab:verif-highvol", "rrrrrrrr", [], rows, notes=notes, size=r"\footnotesize", colsep="3pt")


# =============================================================================
# T6  sign / time-direction variants
# =============================================================================
def run_T6(log: Log):
    log.section("T6  Sign / time-direction sanity on T1's smallest grid (M=100, N=50, no Rannacher)")
    exact_put = float(bs_price(100.0, 100.0, 0.5, 0.05, 0.0, 0.3, "put"))
    out = dict(bs_put=exact_put, variants=[])
    for variant, desc in [("correct", r"correct: $(I-\tfrac{\dtau}{2}D)\Vn{n+1}=(I+\tfrac{\dtau}{2}D)\Vn{n}$"),
                          ("rhs_wrong_sign", r"wrong RHS sign: $(I-\tfrac{\dtau}{2}D)\Vn{n+1}=(I-\tfrac{\dtau}{2}D)\Vn{n}$"),
                          ("time_reversed", r"time reversed: $(I+\tfrac{\dtau}{2}D)\Vn{n+1}=(I-\tfrac{\dtau}{2}D)\Vn{n}$")]:
        with np.errstate(all="ignore"):
            eu = price_fd(BSM, Option(100.0, 0.5), Grid(100, 50), american=False, rannacher_half_steps=0, scheme_variant=variant)
            am = price_fd(BSM, Option(100.0, 0.5), Grid(100, 50), american=True, rannacher_half_steps=0, scheme_variant=variant)
            ps = price_fd(BSM, Option(100.0, 0.5), Grid(100, 50), american=True, rannacher_half_steps=0, scheme_variant=variant,
                          lcp_method="psor", psor_maxit=200)
            Bdg = IMEXCNABSolver(BSM, Option(100.0, 0.5), Grid(100, 50), scheme_variant=variant).B_dg
        g = np.maximum(100.0 - eu.S, 0.0)
        row = dict(variant=variant, desc=desc, eu=float(eu.price(100.0)), eu_maxabs=float(np.nanmax(np.abs(eu.V))),
                   eu_nan=int(np.isnan(eu.V).sum()), eu_maxdev=float(np.nanmax(np.abs(eu.V - g))), am_it=float(am.price(100.0)),
                   am_it_maxdev=float(np.nanmax(np.abs(am.V - g))), am_psor=float(ps.price(100.0)),
                   psor_mean=float(np.mean(ps.psor_iters)), psor_max=int(max(ps.psor_iters)), lhs_diag=float(Bdg))
        out["variants"].append(row)
        log(f"  {variant}: Eur V(100)={row['eu']:.6g} max|V|={row['eu_maxabs']:.3e} nan={row['eu_nan']}; Am IT {row['am_it']:.6g}; "
            f"PSOR {row['am_psor']:.6g} sweeps {row['psor_mean']:.1f}/{row['psor_max']}; LHS diagonal {row['lhs_diag']:+.4f}")
    return out


def table_T6(T6):
    def g(x):
        if not math.isfinite(x):
            return "--"
        return fnum(x, 5) if 1e-3 < abs(x) < 1e4 else fsci(x, 2, True)

    rows = []
    labels = {"correct": "correct", "rhs_wrong_sign": "wrong RHS sign", "time_reversed": "time reversed"}
    for r in T6["variants"]:
        rows.append([labels[r["variant"]], g(r["eu"]), fsci(r["eu_maxabs"], 1), g(r["am_it"]), g(r["am_psor"]),
                     f"{r['psor_mean']:.1f}/{r['psor_max']}", fnum(r["lhs_diag"], 4)])
    schemes = "; ".join(r["desc"] for r in T6["variants"])
    write_table("verif_sign.tex",
                r"Sign and time-direction variants of the Crank--Nicolson step on the coarsest grid of Table~\ref{tab:verif-bs} "
                f"($\\Mx=100$, $\\Nt=50$, no Rannacher start, $\\lambda=0$; Black--Scholes put value {T6['bs_put']:.6f}).",
                "tab:verif-sign", "lrrrrrr",
                [["variant", "Eur.\\ $V(100)$", "$\\max|V|$", "Am.\\ IT $V(100)$", "Am.\\ PSOR $V(100)$", "sweeps", "LHS diag."]],
                rows,
                notes=f"Schemes: {schemes}.  "
                      r"The wrong RHS sign cancels the differential terms and collapses the European solution to zero (and the American "
                      r"one to the payoff); the time-reversed scheme is anti-diffusive and blows up.  PSOR capped at 200 sweeps; "
                      r"an M-matrix needs a positive, dominant diagonal.",
                size=r"\footnotesize")


# =============================================================================
# T7  Greeks with / without Rannacher  (figure data)
# =============================================================================
def run_T7(log: Log):
    log.section("T7  Greeks along the grid (T2 parameters, European put) with/without Rannacher")
    out = {}
    fig_data = {}
    for (M, N) in [(400, 200), (800, 25)]:
        key = f"{M}_{N}"
        out[key] = {}
        store = {}
        for nh in (0, 4):
            res = price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=False, rannacher_half_steps=nh)
            Sg, dlt, gam = greeks_on_grid(res)
            ref = FDResult(x=res.x, S=res.S, V=price_european_cos(TOI, res.S, 100.0, 0.25, "put", N=2 ** 13, Lc=COS_REF["Lc"]),
                           dx=res.dx, dt=res.dt, L=res.L, M=M, N=N, lam_dt=0.0, runtime=0.0)
            _, dlt_r, gam_r = greeks_on_grid(ref)
            win = (Sg > 90.0) & (Sg < 110.0)
            row = dict(sig2dtdx2=0.15 ** 2 * res.dt / res.dx ** 2, max_delta_err=float(np.max(np.abs(dlt[win] - dlt_r[win]))),
                       max_gamma_err=float(np.max(np.abs(gam[win] - gam_r[win]))),
                       gamma_osc=float(np.max(np.abs(np.diff(gam[win], 2)))), gamma_osc_ref=float(np.max(np.abs(np.diff(gam_r[win], 2)))),
                       gamma_K=float(gam[np.argmin(np.abs(Sg - 100))]), gamma_K_ref=float(gam_r[np.argmin(np.abs(Sg - 100))]),
                       min_gamma=float(gam[win].min()))
            out[key][str(nh)] = row
            store[nh] = (Sg, gam, gam_r)
            log(f"  (M,N)=({M},{N}) sig^2dt/dx^2={row['sig2dtdx2']:.2f} rannacher={nh}: max|delta-ref| {row['max_delta_err']:.2e} "
                f"max|gamma-ref| {row['max_gamma_err']:.2e} gamma 2nd-diff max FD/ref {row['gamma_osc']:.2e}/{row['gamma_osc_ref']:.2e} "
                f"gamma at K {row['gamma_K']:.6f} (ref {row['gamma_K_ref']:.6f})")
        Sg, gam0, gam_r = store[0]
        _, gam4, _ = store[4]
        w = (Sg > 85) & (Sg < 115)
        fig_data[key] = dict(M=M, N=N, S=Sg[w], ref=gam_r[w], plain=gam0[w], rannacher=gam4[w])
    return out, fig_data


# =============================================================================
# Timing
# =============================================================================
def run_timing(log: Log, Ms, reps: int = TIMING_REPS, ref100=None, wp_grids=((200, 100), (400, 200), (800, 400), (1600, 800))):
    """Timings in this process alone, after every pooled run of the script has finished: the median of ``reps``
    evaluations of the jump operator, the median of five full American pricings per LCP solver, and a
    work-precision comparison of the splitting and Brennan-Schwartz at S0 = 100.  The system-wide processor load
    (other processes included) is sampled over the pass when psutil is available."""
    log.section(f"Timing (single process, after the pooled runs): jump-operator evaluation (median of {reps}), full "
                "American pricing per LCP solver (median of 5), work-precision of IT and BS")
    try:
        import psutil
        psutil.cpu_percent(interval=None)
    except ImportError:            # pragma: no cover
        psutil = None
    out = dict(jump=[], lcp=[], work_precision=[], reps=reps, lcp_reps=5)
    for M in Ms:
        row = dict(M=M)
        opt = Option(100.0, 0.25)
        x = IMEXCNABSolver(TOI, opt, Grid(M, 10), jump_method="recursion")  # grid only
        V = np.exp(-(x.x - math.log(100.0)) ** 2)
        for method in ("dense", "fft", "recursion"):
            try:
                t0 = time.perf_counter()
                J = JumpOperator(TOI, x.x, x.dx, opt, False, "hat", method)
                t_build = time.perf_counter() - t0
                J.matvec(V)                                   # warm-up
                ts = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    J.matvec(V)
                    ts.append(time.perf_counter() - t0)
                row[f"build_{method}"] = t_build
                row[f"apply_{method}"] = float(np.median(ts))
                if method == "dense":
                    row["dense_MB"] = J.J.nbytes / 2 ** 20
                del J
            except MemoryError:
                row[f"build_{method}"] = None
                row[f"apply_{method}"] = None
        out["jump"].append(row)
        log(f"  M={M:5d}: apply dense {row.get('apply_dense')} s, fft {row.get('apply_fft')} s, recursion {row.get('apply_recursion')} s; "
            f"build dense {row.get('build_dense')} s, fft {row.get('build_fft')} s, rec {row.get('build_recursion')} s")
    for (M, N) in [(200, 100), (400, 200)]:
        for method in ("it", "bs", "psor"):
            runs = [price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=True, lcp_method=method) for _ in range(out["lcp_reps"])]
            res = runs[0]
            row = dict(M=M, N=N, method=method, time=float(np.median([x.runtime for x in runs])), V100=float(res.price(100.0)),
                       sweeps_mean=float(np.mean(res.psor_iters)) if res.psor_iters else None,
                       sweeps_max=int(max(res.psor_iters)) if res.psor_iters else None)
            out["lcp"].append(row)
            log(f"  ({M},{N}) {method}: {row['time']:.3f} s, V(100) = {row['V100']:.6f}" + (f", sweeps {row['sweeps_mean']:.1f}/{row['sweeps_max']}" if res.psor_iters else ""))
    if ref100 is not None:
        for (M, N) in wp_grids:
            for method in ("it", "bs"):
                runs = [price_fd(TOI, Option(100.0, 0.25), Grid(M, N), american=True, lcp_method=method) for _ in range(3)]
                v = float(runs[0].price(100.0))
                row = dict(M=M, N=N, method=method, time=float(np.median([x.runtime for x in runs])), V100=v, err=v - ref100)
                out["work_precision"].append(row)
                log(f"  work-precision ({M},{N}) {method}: {row['time']:.3f} s, V(100)-ref = {row['err']:+.3e}")
    if psutil is not None:
        out["cpu_load_percent"] = float(psutil.cpu_percent(interval=None))
        out["logical_processors"] = os.cpu_count()
        log(f"  system-wide processor load over the timing pass (all processes): {out['cpu_load_percent']:.0f} percent "
            f"of {os.cpu_count()} logical processors")
    return out


def table_timing(TM, T2=None):
    def ms(x):
        return "--" if x is None else f"{1e3 * x:.2f}"

    reps = TM.get("reps", 10)
    rows = [("panel", f"Panel A: one evaluation of the discrete jump operator $\\Jop$ (milliseconds, median of {reps}; build time "
                      "in parentheses)"),
            ["$\\Mx$", "dense", "FFT", "recursion", "dense matrix (MB)", ""]]
    for r in TM["jump"]:
        rows.append([fint(r["M"]), f"{ms(r.get('apply_dense'))} ({ms(r.get('build_dense'))})", f"{ms(r.get('apply_fft'))} ({ms(r.get('build_fft'))})",
                     f"{ms(r.get('apply_recursion'))} ({ms(r.get('build_recursion'))})",
                     fnum(r.get("dense_MB"), 1) if r.get("dense_MB") is not None else "--", ""])
    rows.append(("panel", f"Panel B: full American put pricing (Toivanen parameters, dense $\\Jop$), seconds (median of "
                          f"{TM.get('lcp_reps', 3)})"))
    rows.append(["$\\Mx$", "$\\Nt$", "LCP solver", "time (s)", "$V(100)$", "PSOR sweeps"])
    names = dict(it="Ikonen--Toivanen", bs="Brennan--Schwartz", psor="PSOR")
    for r in TM["lcp"]:
        rows.append([fint(r["M"]), fint(r["N"]), names[r["method"]], fnum(r["time"], 3), fnum(r["V100"], 6),
                     f"{r['sweeps_mean']:.1f}/{r['sweeps_max']}" if r["sweeps_mean"] is not None else "--"])
    wp = TM.get("work_precision") or []
    if wp:
        rows.append(("panel", r"Panel C: work and precision at $S_0=100$, error against the time-converged exact-LCP reference"))
        rows.append(["$\\Mx$", "$\\Nt$", "IT time (s)", "IT error", "BS time (s)", "BS error"])
        for (M, N) in sorted({(r["M"], r["N"]) for r in wp}):
            a = next(r for r in wp if (r["M"], r["N"], r["method"]) == (M, N, "it"))
            b = next(r for r in wp if (r["M"], r["N"], r["method"]) == (M, N, "bs"))
            rows.append([fint(M), fint(N), fnum(a["time"], 3), fsci(a["err"], 2, True), fnum(b["time"], 3), fsci(b["err"], 2, True)])
    agree = ""
    if T2 is not None:
        ch = T2["operator_checks"]["hat"]
        worst = max(ch["dense_fft"], ch["dense_recursion"])
        agree = f"; all three agree to $10^{{{math.ceil(math.log10(worst))}}}$ (Table~\\ref{{tab:verif-cos}})"
    load = ""
    if TM.get("cpu_load_percent") is not None:
        load = (f"  The system-wide processor load during the timing pass, all processes included, was "
                f"{TM['cpu_load_percent']:.0f} percent of {TM['logical_processors']} logical processors.")
    write_table("verif_timing.tex",
                r"Wall-clock timings (single process, numpy/scipy; the PSOR and Brennan--Schwartz sweeps are pure-Python loops).",
                "tab:verif-timing", "rrrrrr", [], rows, colsep="3pt",
                notes=r"Panel A: the dense evaluation is an $(\Mx+1)^2$ matrix--vector product, the FFT evaluation a zero-padded "
                      r"circular correlation of length $\ge 3\Mx+1$ with the reversed kernel, and the recursion two first-order "
                      r"recursive filters (Toivanen 2008)" + agree + r".  Panel B: timings include the "
                      r"operator set-up; the LCP solvers share the same tridiagonal factorization cost." + load,
                size=r"\footnotesize")


# =============================================================================
# main
# =============================================================================
def tables_only() -> int:
    """Re-write tables/verif_{bs,cos,american,highvol,sign,timing}.tex and the tables written jointly with
    verify_scheduled.py from the stored results of the last run (output/verification_core.json); no solver is
    called, and no JSON, log or figure is written.  The JSON keeps every number the tables print (the long
    boundary arrays live in figure_data only), so a table changes only if its layout code changed."""
    J = load_json(JSON_CORE)
    if not J:
        raise SystemExit(f"{JSON_CORE} not found: run verify_core.py first")
    if J.get("mode") != "full":
        print(f"note: {JSON_CORE.name} holds a {J.get('mode')} run")
    table_T1(J["T1"])
    table_T2(J["T2"])
    table_T34(J["T3"], J["T4"], J.get("T8"))
    table_T5(J["T5"])
    table_T6(J["T6"])
    table_timing(J["timing"], J["T2"])
    render_joint_tables()
    print("tables re-written from " + JSON_CORE.name + ": verif_bs, verif_cos, verif_american, verif_highvol, "
          "verif_sign, verif_timing, and the joint tables")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="smaller ladders (quick check)")
    ap.add_argument("--workers", type=int, default=default_workers(), help="process-pool size for the ladders")
    ap.add_argument("--tables-only", action="store_true",
                    help="re-write the tables from output/verification_core.json without solving anything")
    args = ap.parse_args(argv)
    if args.tables_only:
        return tables_only()
    fast, workers = args.fast, args.workers
    log = Log(LOG_CORE)
    T_start = time.perf_counter()
    log(f"verify_core.py -- {'FAST' if fast else 'FULL'} run; numpy {np.__version__}, python {sys.version.split()[0]}; workers={workers}")
    ladder = LADDER if fast else LADDER2
    ladder3 = LADDER if fast else LADDER + [(1600, 800)]
    kernel_Ms = [100, 200, 400, 800] if fast else [100, 200, 400, 800, 1600]
    timing_Ms = [200, 400, 800, 1600] if fast else [200, 400, 800, 1600, 3200, 6400]

    T1 = run_T1(log, LADDER)
    table_T1(T1)
    T2 = run_T2(log, ladder, workers)
    table_T2(T2)
    T3 = run_T3(log, ladder3)
    T4 = run_T4(log, ladder, workers, fast)
    T8 = run_T8(log, workers, fast)
    table_T34(T3, T4, T8)
    T9 = run_T9(log, workers, fast)
    T5 = run_T5(log, kernel_Ms)
    table_T5(T5)
    T6 = run_T6(log)
    table_T6(T6)
    T7, gamma_fig = run_T7(log)
    # the timings come last, in this process alone, after every pooled run has finished
    TM = run_timing(log, timing_Ms, ref100=T8["reference"]["100"]["value"],
                    wp_grids=((200, 100), (400, 200)) if fast else ((200, 100), (400, 200), (800, 400), (1600, 800)))
    table_timing(TM, T2)

    # figure data: errors against the independent references (binomial for Panel A, the time-converged
    # exact-LCP value for the Kou American put)
    conv = {}
    conv["T1_put"] = dict(M=[r["M"] for r in T1["put"]["rows"]], err=[r["err"] for r in T1["put"]["rows"]])
    conv["T2_100"] = dict(M=[r["M"] for r in T2["ladder"]["100"]["rows"]], err=[r["err"] for r in T2["ladder"]["100"]["rows"]])
    conv["T3_case1"] = dict(M=[r["M"] for r in T3["case1"]["rows"]], err=[abs(r["err"]) for r in T3["case1"]["rows"]])
    ref100 = T8["reference"]["100"]["value"]
    conv["T4_100"] = dict(M=[r["M"] for r in T4["100"]["rows"]], err=[abs(r["V"] - ref100) for r in T4["100"]["rows"]])
    fig_data = dict(convergence=conv, gamma=gamma_fig, kernel=T5["kernel_demo"])
    if "boundary_1600_800" in T4:
        b = T4["boundary_1600_800"]
        bs_b = price_fd(Kou(sigma=0.15, r=0.05), Option(100.0, 0.25),
                        Grid(b["M"], b["N"], L=IMEXCNABSolver(TOI, Option(100.0, 0.25), Grid(b["M"], b["N"])).L),
                        american=True, record_boundary=True)
        fig_data["boundary"] = dict(tau_kou=b["tau"], S_kou=b["S"], tau_bs=[x[0] for x in bs_b.boundary], S_bs=[x[1] for x in bs_b.boundary])
    data = dict(mode="fast" if fast else "full", runtime_s=time.perf_counter() - T_start, T1=T1, T2=T2, T3=T3, T4=T4, T5=T5, T6=T6,
                T7=T7, T8=T8, T9=T9, timing=TM, figure_data=fig_data)
    # the boundary arrays are long; keep them in figure_data only
    data["T4"] = {k: (v if k != "boundary_1600_800" else {kk: vv for kk, vv in v.items() if kk in ("S_star_T", "dx", "M", "N")})
                  for k, v in T4.items()}
    save_json(JSON_CORE, data)
    render_figures(log)
    render_joint_tables(log)
    log(f"total runtime {time.perf_counter() - T_start:.1f} s")
    log.save()
    print(f"wrote {Path(LOG_CORE).relative_to(PAPER).as_posix()} and {Path(JSON_CORE).relative_to(PAPER).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
