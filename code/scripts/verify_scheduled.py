#!/usr/bin/env python
r"""verify_scheduled.py -- regenerate the verification results for the scheduled announcement jump (Kou-SEJ).

Writes
  tables/verif_sej.tex           (tab:verif-sej)           S1 European convergence vs product-CF COS, parity
  tables/verif_sej_models.tex    (tab:verif-sej-models)    S5 same-variance comparison: scheduled jump / Poisson-Kou / BS
  tables/verif_sej_american.tex  (tab:verif-sej-american)  S3/S4 early-exercise premium, boundary, dependence on t_E
  tables/verif_ls.tex            (tab:verif-ls)            S8 American puts with background jumps and an announcement
                                                           against Table 4 of Leung and Santoli (arXiv:1412.8414v2)
  tables/verif_temporal.tex, tables/verif_calls.tex       jointly with verify_core.py (S6 temporal ladders and the
                                                           early-exercise premium; S7 calls with an announcement)
  S9 (Greeks with the announcement) is written to the JSON only
  figures/fig_skew.pdf, fig_models.pdf, and (jointly with verify_core.py) fig_convergence.pdf, fig_boundary.pdf
  output/verification_scheduled.json, output/verification.json, output/verification_scheduled_log.txt,
  output/verification_log.txt

Usage:  python code/scripts/verify_scheduled.py [--fast] [--workers W]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify_common import (JSON_SCHED, LOG_SCHED, PAPER, Log, default_workers, fint, fnum, fsci, fsigned, pmap,  # noqa: E402
                           render_figures, render_joint_tables, save_json, write_table)
from kousej import (Grid, IMEXCNABSolver, Kou, KouSEJ, Option, ScheduledJump, bs_price, density_from_cf,  # noqa: E402
                    greeks_on_grid, implied_vol, mixture_price_bs, observed_orders, price_european_cos, price_fd,
                    richardson)
from kousej.fd import FDResult  # noqa: E402

T_BASE = 9.0 / 252.0
BASE = Kou(sigma=0.25, r=0.04)
JUMP_SYM = ScheduledJump(t_E=T_BASE / 2.0, p=0.5, eta1=12.0, eta2=12.0)
JUMP_ASYM = ScheduledJump(t_E=T_BASE / 2.0, p=0.3, eta1=20.0, eta2=10.0)
LADDER_S = [(200, 100), (400, 200), (800, 400), (1600, 800), (3200, 1600)]
S0, K = 100.0, 100.0


def _solve_point(args):
    model, jump, K_, T, M, N, kind, american, x_center, S_eval, extra = args
    kw = dict(extra or {})
    res = price_fd(model, Option(K_, T, kind), Grid(M, N, x_center=x_center), american=american, announcement=jump, **kw)
    out = dict(M=M, N=N, dx=res.dx, L=res.L, runtime=res.runtime, prices=[float(res.price(s)) for s in S_eval])
    if kw.get("record_boundary"):
        out["boundary"] = res.boundary
        out["tau_E"] = res.info.get("tau_E")
    return out


def _grid_L(model: Kou, T: float) -> float:
    """Half-width used by the reference for the Poisson-Kou comparison runs (no announcement term)."""
    return 6.0 * model.sigma * math.sqrt(T) + (4.0 / min(model.eta1, model.eta2) if model.lam > 0 else 0.0)


# =============================================================================
# S1  European convergence vs product-CF COS; parity; operator checks; t_E independence
# =============================================================================
def run_S1(log: Log, ladder, workers):
    log.section("S1  European call/put, sigma=0.25, no background jumps, scheduled jump at t_E = T/2\n"
                "    T=9/252, S0=K=100, r=0.04, q=0, p_E=0.5, eta1_E=eta2_E=12")
    jm, T, r, q = JUMP_SYM, T_BASE, BASE.r, BASE.q
    sm = KouSEJ(BASE, jm)
    out = dict(E_absZ=jm.mean_abs, sd_Z=jm.sd, E_expZ=jm.E_expZ, kappa_E=jm.kappa_E, kappa_lin=jm.kappa_lin)
    c1, c2, c3, c4 = sm.cumulants(T)
    out["cumulants"] = dict(c1=c1, c2=c2, c3=c3, c4=c4, sigma2T=BASE.sigma ** 2 * T, varZ=jm.var)
    out["martingale_check"] = abs(complex(sm.cf_logreturn(-1j, T)) - math.exp((r - q) * T))
    log(f"  E|Z|={jm.mean_abs:.6f} sd(Z)={jm.sd:.6f} E[e^Z]={jm.E_expZ:.8f} kappa_E={jm.kappa_E:.8f} (linear {jm.kappa_lin:.8f})")
    log(f"  cumulants c1={c1:+.6f} c2={c2:.6f} (sigma^2 T={BASE.sigma**2*T:.6f} + Var Z={jm.var:.6f}) c4={c4:.3e}; martingale check {out['martingale_check']:.2e}")
    tasks = [(BASE, jm, K, T, M, N, kind, False, None, [S0], None) for kind in ("put", "call") for (M, N) in ladder]
    results = pmap(_solve_point, tasks, workers)
    k = 0
    for kind in ("put", "call"):
        cos12 = price_european_cos(sm, S0, K, T, kind, N=2 ** 12, Lc=10.0)
        cos14 = price_european_cos(sm, S0, K, T, kind, N=2 ** 14, Lc=12.0)
        cos_chk = price_european_cos(sm, S0, K, T, kind, N=2 ** 16, Lc=30.0)      # self-check of the reference
        mix, mix_err = mixture_price_bs(jm, S0, K, T, r, q, BASE.sigma, kind)
        bsv = float(bs_price(S0, K, T, r, q, BASE.sigma, kind))
        log(f"  {kind}: COS(2^12,L=10)={cos12:.8f} COS(2^14,L=12)={cos14:.8f} mixture={mix:.8f} (+-{mix_err:.0e}) |COS-mixture|={abs(cos14-mix):.1e}; "
            f"BS without event {bsv:.8f} (event premium {cos14-bsv:+.6f})")
        rows = []
        for (M, N) in ladder:
            rr = results[k]
            k += 1
            v = rr["prices"][0]
            rows.append(dict(M=M, N=N, dx=rr["dx"], L=rr["L"], V=v, err=abs(v - cos14), runtime=rr["runtime"]))
            log(f"    M={M:4d} N={N:4d} dx={rr['dx']:.5f} L={rr['L']:.3f}  V={v:.8f}  |err|={abs(v-cos14):.3e}  ({rr['runtime']:.2f}s)")
        orders = observed_orders([x["err"] for x in rows], [x["dx"] for x in rows])
        rows[0]["order"] = None
        for x, o in zip(rows[1:], orders):
            x["order"] = o
        log(f"    observed orders {[round(o, 2) for o in orders]}")
        out[kind] = dict(cos12=cos12, cos14=cos14, cos_check=cos_chk, cos_check_minus_ref=cos_chk - cos14, mixture=mix,
                         mixture_err=mix_err, bs_no_event=bsv, event_premium=cos14 - bsv, rows=rows)
        log(f"    COS (2^16, L=30) minus the reference (2^14, L=12): {cos_chk-cos14:+.1e}")
    # parity on the second-finest grid
    ip = max(0, len(ladder) - 2)
    pc = out["call"]["rows"][ip]["V"] - out["put"]["rows"][ip]["V"]
    par = S0 - K * math.exp(-r * T)
    out["parity"] = dict(M=ladder[ip][0], N=ladder[ip][1], C_minus_P=pc, parity=par, diff=pc - par)
    log(f"  put-call parity at {ladder[ip]}: C-P={pc:.8f}; S0-Ke^-rT={par:.8f}; diff={pc-par:+.2e}")
    # operator self-checks
    checks = []
    for M in (200, 400, 800, 1600):
        s = IMEXCNABSolver(BASE, Option(K, T, "put"), Grid(M, M // 2), announcement=jm)
        mc = s.Pop.mass_check()
        me, mv = s.Pop.martingale_check()
        tauE = s.tau_E
        Vexact = bs_price(s.S, K, tauE, r, q, BASE.sigma, "put")
        PV = s.Pop.apply(Vexact, tauE)
        mix_tauE, _ = mixture_price_bs(jm, S0, K, tauE, r, q, BASE.sigma, "put")
        i0 = int(np.argmin(np.abs(s.x - math.log(S0))))
        checks.append(dict(M=M, dx=s.dx, eta_dx=12 * s.dx, mass_error=mc, martingale_error=me, quad_error=abs(float(PV[i0]) - mix_tauE)))
        log(f"  M={M:4d} dx={s.dx:.5f} eta*dx={12*s.dx:.3f}: mass error {mc:.1e}; martingale max|(P e^x)/e^x - 1| {me:.1e}; |P[BS(tau_E)](lnK) - mixture| {abs(float(PV[i0])-mix_tauE):.2e}")
    out["operator_checks"] = checks
    s_asym = IMEXCNABSolver(BASE, Option(K, T, "put"), Grid(800, 400), announcement=JUMP_ASYM)
    _, mv_a = s_asym.Pop.martingale_check()
    s_unc = IMEXCNABSolver(BASE, Option(K, T, "put"), Grid(800, 400), announcement=jm, compensated=False)
    _, mv_u = s_unc.Pop.martingale_check()
    # the reflected (index-reversed) operator applied to e^x at an interior node: sum_k w_k e^{-k dx}, which is
    # E[e^{-(Z - kappa_E)}] = E[e^Z] E[e^-Z] up to the grid error (closed form recorded alongside)
    _Pa = s_asym.Pop
    refl_op = float(np.sum(_Pa.W * np.exp(-np.arange(-_Pa.M, _Pa.M + 1) * _Pa.dx)))
    out["orientation"] = dict(asym_ratio_at_lnK=mv_a, reflected_would_give=refl_op,
                              reflected_closed_form=JUMP_ASYM.E_expZ * JUMP_ASYM.mirrored().E_expZ,
                              uncompensated_ratio=mv_u, E_expZ=jm.E_expZ)
    log(f"  asymmetric law: (P e^x)/e^x at lnK = {mv_a:.8f} (must be 1); reflected kernel would give {out['orientation']['reflected_would_give']:.6f}")
    log(f"  uncompensated: (P e^x)/e^x = {mv_u:.8f} = E[e^Z] = {jm.E_expZ:.8f}")
    vu_p = float(price_fd(BASE, Option(K, T, "put"), Grid(800, 400), american=False, announcement=jm, compensated=False).price(S0))
    vu_c = float(price_fd(BASE, Option(K, T, "call"), Grid(800, 400), american=False, announcement=jm, compensated=False).price(S0))
    ic = min(2, len(ladder) - 1)
    out["uncompensated_800_400"] = dict(put=vu_p, call=vu_c, C_minus_P=vu_c - vu_p, parity=par, violation=vu_c - vu_p - par,
                                        S0_kappa_lin=S0 * jm.kappa_lin,
                                        compensated_put=out["put"]["rows"][ic]["V"], compensated_call=out["call"]["rows"][ic]["V"])
    log(f"  uncompensated (800,400): put {vu_p:.6f} call {vu_c:.6f}; C-P={vu_c-vu_p:.6f} vs parity {par:.6f}: violation {vu_c-vu_p-par:+.4f} ~ S0(E[e^Z]-1)={S0*jm.kappa_lin:+.4f}")
    # t_E independence (European)
    te = []
    for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
        jj = ScheduledJump(frac * T, 0.5, 12.0, 12.0)
        v = float(price_fd(BASE, Option(K, T, "put"), Grid(800, 400), american=False, announcement=jj).price(S0))
        te.append(dict(frac=frac, V=v, diff=v - out["put"]["cos14"]))
        log(f"  t_E/T={frac:.2f}: V_put={v:.8f} (COS {out['put']['cos14']:.8f}, diff {v-out['put']['cos14']:+.2e})")
    out["tE_independence_800_400"] = te
    r1 = IMEXCNABSolver(BASE, Option(K, T, "put"), Grid(800, 400), announcement=jm)
    r2 = IMEXCNABSolver(BASE, Option(K, T, "put"), Grid(1600, 400, L=2 * r1.L), announcement=jm)
    v1, v2 = float(r1.solve().price(S0)), float(r2.solve().price(S0))
    out["domain_check"] = dict(L=r1.L, L2=r2.L, change=v2 - v1)
    log(f"  domain check at dx fixed: L={r1.L:.3f} -> {r2.L:.3f} changes V_put by {v2-v1:+.2e}")
    jr_rows = []
    for jr in (4.0, 6.0, 8.0):
        rr = IMEXCNABSolver(BASE, Option(K, T, "put"), Grid(800, 400), announcement=jm, jump_reach=jr)
        v = float(rr.solve().price(S0))
        jr_rows.append(dict(jump_reach=jr, L=rr.L, dx=rr.dx, V=v, err=v - out["put"]["cos14"]))
        log(f"  jump_reach={jr:.0f}/eta at M=800: L={rr.L:.3f} dx={rr.dx:.5f} V={v:.8f} (err {v-out['put']['cos14']:+.2e})")
    out["jump_reach_800"] = jr_rows
    return out


def table_S1(S1):
    rows = []
    rows.append(["", "", "", r"\multicolumn{3}{c}{European put}", r"\multicolumn{3}{c}{European call}"])
    rows.append(["$\\Mx$", "$\\Nt$", "$\\dx$", "$V_{\\mathrm{FD}}$", "$|$error$|$", "order", "$V_{\\mathrm{FD}}$", "$|$error$|$", "order"])
    rows.append("midrule")
    for rp, rc in zip(S1["put"]["rows"], S1["call"]["rows"]):
        rows.append([fint(rp["M"]), fint(rp["N"]), fnum(rp["dx"], 5), fnum(rp["V"], 8), fsci(rp["err"]),
                     fnum(rp["order"], 2) if rp["order"] is not None else "--", fnum(rc["V"], 8), fsci(rc["err"]),
                     fnum(rc["order"], 2) if rc["order"] is not None else "--"])
    rows.append("midrule")
    rows.append(["\\multicolumn{3}{l}{COS, product CF}", fnum(S1["put"]["cos14"], 8), "", "", fnum(S1["call"]["cos14"], 8), "", ""])
    rows.append(["\\multicolumn{3}{l}{mixture (BS)}", fnum(S1["put"]["mixture"], 8), "", "", fnum(S1["call"]["mixture"], 8), "", ""])
    rows.append(["\\multicolumn{3}{l}{BS, no event}", fnum(S1["put"]["bs_no_event"], 8), "", "", fnum(S1["call"]["bs_no_event"], 8), "", ""])
    rows.append(["\\multicolumn{3}{l}{event premium}", fsigned(S1["put"]["event_premium"], 6), "", "", fsigned(S1["call"]["event_premium"], 6), "", ""])
    p, u = S1["parity"], S1["uncompensated_800_400"]
    rows.append(("panel", "Put--call parity"))
    rows.append(("text", f"compensated, grid $({p['M']},{p['N']})$: $C-P = {p['C_minus_P']:.8f}$, $S_0-Ke^{{-rT}} = {p['parity']:.8f}$, "
                         f"difference {fsci(p['diff'], 2, True)}"))
    rows.append(("text", f"uncompensated ($\\kE$ dropped), grid $(800,400)$: put {fnum(u['put'], 6)}, call {fnum(u['call'], 6)}, "
                         f"$C-P = {u['C_minus_P']:.6f}$, parity violation {fsigned(u['violation'], 4)}"))
    ch = S1["operator_checks"]
    oc = "; ".join(f"$\\Mx={c['M']}$: mass {fsci(c['mass_error'], 1)}, martingale {fsci(c['martingale_error'], 1)}, quadrature {fsci(c['quad_error'], 2)}" for c in ch)
    te = S1["tE_independence_800_400"]
    te_s = ", ".join(f"{t['frac']:.2f}" for t in te)
    te_v = max(t["V"] for t in te) - min(t["V"] for t in te)
    o = S1["orientation"]
    notes = (r"$\sigma=0.25$, $r=0.04$, $q=0$, $T=9/252$, $S_0=K=100$, one compensated jump $Z\sim\DE(0.5,12,12)$ at $t_E=T/2$ "
             f"($\\E|Z|={S1['E_absZ']:.6f}$, $\\mathrm{{sd}}(Z)={S1['sd_Z']:.6f}$, $\\kE={S1['kappa_E']:.8f}$); two IMEX-CNAB legs with "
             r"Rannacher restarts on the same grid; the error is against the product-CF COS value ($N=2^{14}$, $L_c=12$).  "
             r"``mixture (BS)'' is the adaptive quadrature of Black--Scholes prices over the jump law, ``BS, no event'' the Black--Scholes "
             r"value without the announcement, and ``event premium'' their difference COS $-$ BS.  "
             f"Jump-condition operator self-checks (grid centered at $\\ln K$; mass $=\\max|P\\mathbf 1+\\text{{tails}}-1|$, martingale "
             f"$=\\max|(Pe^x+\\text{{tails}})/e^x-1|$, quadrature $=|P[V_{{\\BS}}(\\cdot,\\tauE)](\\ln K)-\\text{{mixture}}|$): {oc}.  "
             f"Asymmetric law $(0.3,20,10)$: $(Pe^x)/e^x$ at $\\ln K$ is {o['asym_ratio_at_lnK']:.8f} (a reflected kernel would give "
             f"{o['reflected_would_give']:.6f} $=\\E[e^{{Z}}]\\E[e^{{-Z}}]$); without compensation the ratio is {o['uncompensated_ratio']:.8f} $=\\E[e^Z]$.  "
             f"The uncompensated parity violation {fsigned(u['violation'], 4)} equals $S_0(\\E[e^Z]-1)={u['S0_kappa_lin']:+.4f}$.  "
             f"Moving $t_E/T$ over $\\{{{te_s}\\}}$ changes the European put on the $(800,400)$ grid by at most {fsci(te_v, 1)}; "
             f"doubling the domain half-width changes it by {fsci(S1['domain_check']['change'], 1, True)}.")
    write_table("verif_sej.tex",
                r"Scheduled announcement jump, European options: IMEX-CNAB with the jump condition against the product-CF COS benchmark, "
                r"put--call parity, and the parity violation of the uncompensated variant.",
                "tab:verif-sej", "rrrrrrrrr", [], rows, notes=notes, size=r"\footnotesize")


# =============================================================================
# S2  Asymmetric law: skew orientation (figure)
# =============================================================================
def run_S2(log: Log, workers):
    log.section("S2  Asymmetric announcement law p_E=0.3, eta1_E=20, eta2_E=10: skew sign; mirrored law for contrast")
    ja, T, r, q = JUMP_ASYM, T_BASE, BASE.r, BASE.q
    out = dict(E_Z=ja.cumulants()[0], P_down=1 - ja.p, mean_down=1 / ja.eta2, mean_up=1 / ja.eta1, E_expZ=ja.E_expZ,
               kappa_E=ja.kappa_E, skewness=ja.skewness, laws={})
    log(f"  E[Z]={out['E_Z']:+.6f} P(Z<0)={1-ja.p:.2f} mean down {1/ja.eta2:.3f} up {1/ja.eta1:.3f}; E[e^Z]={ja.E_expZ:.6f} kappa_E={ja.kappa_E:+.6f} skewness={ja.skewness:+.3f}")
    strikes = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
    fig = {}
    for label, jj in (("correct (law of $Z$)", ja), ("mirrored (law of $-Z$)", ja.mirrored())):
        smj = KouSEJ(BASE, jj)
        tasks = [(BASE, jj, Kk, T, 800, 400, "put" if Kk <= 100.0 else "call", False, math.log(S0), [S0], None) for Kk in strikes]
        res = pmap(_solve_point, tasks, workers)
        rows = []
        for Kk, rr in zip(strikes, res):
            opt = "put" if Kk <= 100.0 else "call"
            fd = rr["prices"][0]
            cs = float(price_european_cos(smj, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
            rows.append(dict(K=Kk, kind=opt, fd=fd, cos=cs, fd_minus_cos=fd - cs, iv_fd=implied_vol(fd, S0, Kk, T, r, q, opt),
                             iv_cos=implied_vol(cs, S0, Kk, T, r, q, opt)))
        iv = {x["K"]: x["iv_fd"] for x in rows}
        out["laws"][label] = dict(kappa_E=jj.kappa_E, rows=rows, skew_90_110=iv[90.0] - iv[110.0], skew_95_105=iv[95.0] - iv[105.0])
        log(f"  {label}: kappa_E={jj.kappa_E:+.6f}")
        for x in rows:
            log(f"    K={x['K']:5.0f} {x['kind']:4s} FD {x['fd']:11.6f} COS {x['cos']:11.6f} FD-COS {x['fd_minus_cos']:+.2e} IV_FD {x['iv_fd']:.5f} IV_COS {x['iv_cos']:.5f}")
        log(f"    skew IV(90)-IV(110) = {iv[90.0]-iv[110.0]:+.5f}; IV(95)-IV(105) = {iv[95.0]-iv[105.0]:+.5f}")
        fig[label] = dict(K=strikes, iv_cos=[x["iv_cos"] for x in rows], iv_fd=[x["iv_fd"] for x in rows])
    sm = KouSEJ(BASE, JUMP_SYM)
    sym = [implied_vol(float(price_european_cos(sm, S0, Kk, T, "put" if Kk <= 100 else "call", N=2 ** 14, Lc=12.0)), S0, Kk, T, r, q,
                       "put" if Kk <= 100 else "call") for Kk in strikes]
    out["symmetric_cos_iv"] = dict(K=strikes, iv=sym)
    fig["symmetric (0.5, 12, 12)"] = dict(K=strikes, iv_cos=sym, iv_fd=None)
    log(f"  symmetric law (COS): IV(90)={sym[1]:.5f} IV(100)={sym[3]:.5f} IV(110)={sym[5]:.5f}")
    return out, fig


# =============================================================================
# S3  American put: early-exercise premium and boundary;  S4  dependence on t_E and on the move scale
# =============================================================================
def run_S3(log: Log, grid_MN, ladder, workers):
    M, N = grid_MN
    log.section(f"S3  American put with the scheduled jump vs European: EEP and boundary, grid ({M},{N})")
    T, q = T_BASE, BASE.q
    out = dict(grid=dict(M=M, N=N), cases={})
    boundary_fig = None
    for label, mdl in (("base", BASE), ("r=0.10", Kou(sigma=0.25, r=0.10))):
        am = price_fd(mdl, Option(K, T, "put"), Grid(M, N), american=True, announcement=JUMP_SYM, record_boundary=True)
        eu = price_fd(mdl, Option(K, T, "put"), Grid(M, N), american=False, announcement=JUMP_SYM)
        am_bs = price_fd(mdl, Option(K, T, "put"), Grid(M, N, L=am.L), american=True, record_boundary=True)
        # the no-event European put on the same grid: both premiums are FD American minus FD European
        eu_bs_fd = price_fd(mdl, Option(K, T, "put"), Grid(M, N, L=am.L), american=False)
        eu_bs = float(bs_price(S0, K, T, mdl.r, q, mdl.sigma, "put"))
        cos_eu = float(price_european_cos(KouSEJ(mdl, JUMP_SYM), S0, K, T, "put", N=2 ** 14, Lc=12.0))
        tau_b, Sb = am.exercise_boundary()
        iE = np.where(np.abs(tau_b - am.info["tau_E"]) < 1e-12)[0]
        S_after = float(Sb[iE[0]]) if iE.size else math.nan      # tau_E^- : calendar t_E^+ (just after)
        S_before = float(Sb[iE[-1]]) if iE.size > 1 else math.nan  # tau_E^+ : calendar t_E^- (just before)
        tau_bs, Sb_bs = am_bs.exercise_boundary()
        S_noevent_tauE = float(Sb_bs[np.argmin(np.abs(tau_bs - am.info["tau_E"]))])
        Vc, Vp = am.info["V_cont"], am.info["V_pre"]
        gg = np.maximum(K - am.S, 0.0)
        by_S = []
        for Sx in (85.0, 90.0, 95.0, 100.0, 105.0):
            by_S.append(dict(S=Sx, V_eu=float(eu.price(Sx)), V_am=float(am.price(Sx)), EEP=float(am.price(Sx) - eu.price(Sx)),
                             EEP_noevent=float(am_bs.price(Sx)) - float(eu_bs_fd.price(Sx)),
                             eu_noevent_fd_minus_exact=float(eu_bs_fd.price(Sx)) - float(bs_price(Sx, K, T, mdl.r, q, mdl.sigma, "put"))))
        case = dict(r=mdl.r, eu_atm=float(eu.price(S0)), cos_atm=cos_eu, am_atm=float(am.price(S0)), EEP_atm=float(am.price(S0) - eu.price(S0)),
                    bs_noevent=eu_bs, eu_noevent_fd=float(eu_bs_fd.price(S0)), am_noevent=float(am_bs.price(S0)),
                    EEP_noevent=float(am_bs.price(S0)) - float(eu_bs_fd.price(S0)),
                    EEP_S60=float(am.price(60.0) - eu.price(60.0)), K_1_minus_erT=K * (1 - math.exp(-mdl.r * T)),
                    dx=am.dx, S_min=float(am.S[0]), S_star_today=float(Sb[-1]), S_star_today_noevent=float(Sb_bs[-1]),
                    S_star_before=S_before, S_star_after=S_after, S_star_noevent_at_tE=S_noevent_tauE,
                    min_cont_minus_payoff=float(np.min(Vc - gg)), announcement_value_atm=float(Vc[M // 2] - Vp[M // 2]), by_S=by_S)
        out["cases"][label] = case
        log(f"  {label} (r={mdl.r}): ATM European {case['eu_atm']:.6f} (COS {cos_eu:.6f}) American {case['am_atm']:.6f} EEP {case['EEP_atm']:.6f}; "
            f"no-event BS {eu_bs:.6f} American {case['am_noevent']:.6f} (EEP {case['EEP_noevent']:.6f})")
        for b in by_S:
            log(f"    S={b['S']:5.1f}: V_eu {b['V_eu']:9.6f} V_am {b['V_am']:9.6f} EEP {b['EEP']:.6f} no-event EEP {b['EEP_noevent']:.6f}")
        log(f"    boundary: S*(t=0)={case['S_star_today']:.3f} (no event {case['S_star_today_noevent']:.3f}); just before t_E: {S_before}; "
            f"just after t_E: {S_after:.3f} (no event {S_noevent_tauE:.3f}); min(V_cont - g) = {case['min_cont_minus_payoff']:+.2e}; "
            f"V(t_E^-)-V(t_E^+) at ATM = {case['announcement_value_atm']:+.6f}")
        if label == "base":
            boundary_fig = dict(t_days_event=list((T - tau_b) * 252), S_event=list(Sb), t_days_noevent=list((T - tau_bs) * 252),
                                S_noevent=list(Sb_bs), tE_days=JUMP_SYM.t_E * 252)
    # convergence of the American price (restart after the condition) + PSOR cross-check
    tasks = [(BASE, JUMP_SYM, K, T, Mm, Nn, "put", True, None, [S0], None) for (Mm, Nn) in ladder]
    res = pmap(_solve_point, tasks, workers)
    rows = []
    for (Mm, Nn), rr in zip(ladder, res):
        rows.append(dict(M=Mm, N=Nn, V=rr["prices"][0], runtime=rr["runtime"]))
        log(f"  American ladder M={Mm:4d} N={Nn:4d} V_am={rr['prices'][0]:.8f} ({rr['runtime']:.2f}s)")
    vals = [x["V"] for x in rows]
    diffs = np.diff(vals)
    for i, x in enumerate(rows):
        x["diff"] = float(diffs[i - 1]) if i >= 1 else None
        x["ratio"] = float(diffs[i - 2] / diffs[i - 1]) if i >= 2 and diffs[i - 1] != 0 else None
    rich = richardson(vals[-2], vals[-1])
    ps = float(price_fd(BASE, Option(K, T, "put"), Grid(400, 200), american=True, announcement=JUMP_SYM, lcp_method="psor").price(S0))
    bsl = float(price_fd(BASE, Option(K, T, "put"), Grid(400, 200), american=True, announcement=JUMP_SYM, lcp_method="bs").price(S0))
    it400 = next((x["V"] for x in rows if x["M"] == 400), None)
    out["ladder"] = dict(rows=rows, richardson=rich, psor_400_200=ps, bs_400_200=bsl, it_400_200=it400)
    log(f"  differences {['%.2e' % d for d in diffs]} ratios {[round(x['ratio'],2) for x in rows if x['ratio'] is not None]}; Richardson {rich:.6f}; "
        f"PSOR (400,200) {ps:.6f}, BS {bsl:.6f} vs IT {it400}")
    return out, boundary_fig


def run_S4(log: Log, grid_MN, workers):
    M, N = grid_MN
    log.section(f"S4  Price dependence on t_E placement and on the announcement-move scale (ATM, grid ({M},{N}))")
    T, r, q = T_BASE, BASE.r, BASE.q
    bs_put = float(bs_price(S0, K, T, r, q, BASE.sigma, "put"))
    bs_call = float(bs_price(S0, K, T, r, q, BASE.sigma, "call"))
    out = dict(bs_put=bs_put, bs_call=bs_call, placement=[], scale=[])
    tE_days = (-1.0, 0.5, 1.0, 2.0, 4.5, 7.0, 8.5, 10.0, 12.0)
    tasks = []
    for d in tE_days:
        jj = ScheduledJump(d / 252.0, 0.5, 12.0, 12.0)
        tasks += [(BASE, jj, K, T, M, N, "put", False, None, [S0], None), (BASE, jj, K, T, M, N, "call", False, None, [S0], None),
                  (BASE, jj, K, T, M, N, "put", True, None, [S0], None)]
    res = pmap(_solve_point, tasks, workers)
    for i, d in enumerate(tE_days):
        jj = ScheduledJump(d / 252.0, 0.5, 12.0, 12.0)
        smj = KouSEJ(BASE, jj)
        ep, ec, ap = (res[3 * i + k]["prices"][0] for k in range(3))
        ref = float(price_european_cos(smj, S0, K, T, "put", N=2 ** 14, Lc=12.0)) if smj.in_life(T) else bs_put
        row = dict(tE_days=d, in_life=smj.in_life(T), eu_put=ep, eu_put_ref=ref, eu_call=ec, am_put=ap, EEP=ap - ep,
                   iv_eu_put=implied_vol(ep, S0, K, T, r, q, "put"), event_premium=ep - bs_put)
        out["placement"].append(row)
        log(f"  t_E={d:5.1f}d in_life={row['in_life']!s:5s} Eur put {ep:.6f} (ref {ref:.6f}) call {ec:.6f} Am put {ap:.6f} EEP {ap-ep:.6f} IV {row['iv_eu_put']:.5f} premium {ep-bs_put:+.6f}")
    etas = (math.inf, 50.0, 25.0, 12.0, 8.0, 6.0)
    tasks = []
    for eta in etas:
        jj = ScheduledJump(-1.0, 0.5, 12.0, 12.0) if math.isinf(eta) else ScheduledJump(T / 2, 0.5, eta, eta)
        tasks += [(BASE, jj, K, T, M, N, "put", False, None, [S0], None), (BASE, jj, K, T, M, N, "call", False, None, [S0], None),
                  (BASE, jj, K, T, M, N, "put", True, None, [S0], None)]
    res = pmap(_solve_point, tasks, workers)
    for i, eta in enumerate(etas):
        if math.isinf(eta):
            ep, ec, ap = bs_put, bs_call, res[3 * i + 2]["prices"][0]
            mabs, sdz, kE = 0.0, 0.0, 0.0
        else:
            jj = ScheduledJump(T / 2, 0.5, eta, eta)
            ep, ec, ap = (res[3 * i + k]["prices"][0] for k in range(3))
            mabs, sdz, kE = jj.mean_abs, jj.sd, jj.kappa_E
        st = ep + ec
        row = dict(eta=None if math.isinf(eta) else eta, E_absZ=mabs, sd_Z=sdz, kappa_E=kE, eu_put=ep, eu_call=ec, straddle=st,
                   straddle_over_S0=st / S0, iv_atm=implied_vol(ep, S0, K, T, r, q, "put"), am_put=ap, EEP=ap - ep,
                   straddle_over_S0_EabsZ=(st / (S0 * mabs) if mabs > 0 else None))
        out["scale"].append(row)
        log(f"  eta={eta:5}: E|Z| {mabs:.4f} sd {sdz:.4f} kappa_E {kE:+.6f} put {ep:.6f} call {ec:.6f} straddle {st:.6f} ({st/S0:.5f} S0) IV {row['iv_atm']:.5f} "
            f"Am {ap:.6f} EEP {ap-ep:.6f}")
    return out


def table_S34(S3, S4):
    M, N = S3["grid"]["M"], S3["grid"]["N"]
    rows = []
    rows.append(("panel", f"Panel A: early-exercise premium $V_{{\\mathrm{{am}}}}-V_{{\\mathrm{{eu}}}}$ by spot, grid $({M},{N})$, announcement at $t_E=T/2$"))
    rows.append(["$S$", r"\multicolumn{4}{c}{base case $r=0.04$}", r"\multicolumn{4}{c}{$r=0.10$}"])
    rows.append(["", "$V_{\\mathrm{eu}}$", "$V_{\\mathrm{am}}$", "EEP", "EEP, no ev.", "$V_{\\mathrm{eu}}$", "$V_{\\mathrm{am}}$", "EEP", "EEP, no ev."])
    b, h = S3["cases"]["base"], S3["cases"]["r=0.10"]
    for rb, rh in zip(b["by_S"], h["by_S"]):
        rows.append([fnum(rb["S"], 0), fnum(rb["V_eu"], 6), fnum(rb["V_am"], 6), fnum(rb["EEP"], 6), fnum(rb["EEP_noevent"], 6),
                     fnum(rh["V_eu"], 6), fnum(rh["V_am"], 6), fnum(rh["EEP"], 6), fnum(rh["EEP_noevent"], 6)])
    rows.append(("panel", r"Panel B: exercise boundary $S^*$ (grid resolution $\pm S\,\dx$) and the continuation value at the announcement"))
    rows.append(["case", "$S^*_0$", "$S^*_0$ no ev.", "$S^*(t_E^-)$", "$S^*(t_E^+)$",
                 r"$\min(V_{\mathrm{c}}-\payoff)$", r"$\Delta V(S_0,t_E)$", "", ""])
    for lab, c in (("$r=0.04$", b), ("$r=0.10$", h)):
        sb = "--" if (c["S_star_before"] is None or not math.isfinite(c["S_star_before"])) else fnum(c["S_star_before"], 3)
        rows.append([lab, fnum(c["S_star_today"], 3), fnum(c["S_star_today_noevent"], 3), sb, fnum(c["S_star_after"], 3),
                     fsci(c["min_cont_minus_payoff"], 2, True), fsigned(c["announcement_value_atm"], 6), "", ""])
    rows.append(("panel", f"Panel C: dependence on the announcement time $t_E$ (trading days from today), ATM, grid $({M},{N})$"))
    rows.append(["$t_E$ (d)", "in life", "Eur.\\ put", "ref.", "Eur.\\ call", "Am.\\ put", "EEP", "IV", "premium"])
    for r in S4["placement"]:
        rows.append([fnum(r["tE_days"], 1), "yes" if r["in_life"] else "no", fnum(r["eu_put"], 6), fnum(r["eu_put_ref"], 6), fnum(r["eu_call"], 6),
                     fnum(r["am_put"], 6), fnum(r["EEP"], 6), fnum(r["iv_eu_put"], 5), fsigned(r["event_premium"], 6)])
    rows.append(("panel", r"Panel D: American put convergence with the Rannacher restart after the condition (base case, ATM)"))
    rows.append(["$\\Mx$", "$\\Nt$", "$V_{\\mathrm{am}}$", "$\\Delta$", "ratio", "", "", "", ""])
    for r in S3["ladder"]["rows"]:
        rows.append([fint(r["M"]), fint(r["N"]), fnum(r["V"], 8), fsci(r["diff"], 2) if r["diff"] is not None else "--",
                     fnum(r["ratio"], 2) if r["ratio"] is not None else "--", "", "", "", ""])
    L = S3["ladder"]
    rows.append(["\\multicolumn{2}{l}{Richardson}", fnum(L["richardson"], 6), "", "", "", "", "", ""])
    rows.append(["\\multicolumn{2}{l}{$(400,200)$: IT / PSOR / BS}", fnum(L["it_400_200"], 6), fnum(L["psor_400_200"], 6), fnum(L["bs_400_200"], 6), "", "", "", ""])
    notes = (r"$\sigma=0.25$, $T=9/252$, $K=100$, $Z\sim\DE(0.5,12,12)$ compensated.  Both premiums are finite-difference American minus "
             r"finite-difference European values on the same grid: ``EEP'' with the announcement, ``EEP, no ev.'' without it at the same "
             r"$\sigma$ and half-width.  Panel B: $S^*_0$ is the boundary today ($\tau=T$), with and "
             r"without the event; $\min(V_{\mathrm c}-\payoff)$ is the smallest value over the grid of the continuation value minus the payoff "
             r"at $t_E$; $\Delta V(S_0,t_E)=V(S_0,t_E^-)-V(S_0,t_E^+)$ is the value of the announcement optionality at the money.  "
             r"$t_E^-$ is the instant just before the announcement (a dash means the exercise region is empty on the grid, grid floor "
             f"$S_{{\\min}}={b['S_min']:.2f}$) and $t_E^+$ just after it (no-event boundary at the same time: {b['S_star_noevent_at_tE']:.3f} and "
             f"{h['S_star_noevent_at_tE']:.3f}).  The continuation value at $t_E$ never falls below the payoff (Jensen: $V(\\cdot,t_E^+)$ is convex "
             r"and the compensated jump has $\E[S_{t_E}\mid S_{t_E-}]=S_{t_E-}$), so the projection at the announcement instant is never active for "
             r"a vanilla; exercise before the announcement happens only where the forgone interest beats the event optionality.  Panel C: the "
             r"European price is flat in $t_E$ inside $(0,T)$ and equals Black--Scholes outside; ``ref.'' is the product-CF COS value inside the "
             f"life and the Black--Scholes value {S4['bs_put']:.6f} outside; ``IV'' is the implied volatility of the European put and "
             r"``premium'' the European put price minus its no-event Black--Scholes value.")
    write_table("verif_sej_american.tex",
                r"American put with the scheduled announcement: early-exercise premium with and without the event, exercise boundary around "
                r"$t_E$, dependence on the announcement time, and convergence of the two-leg solver.",
                "tab:verif-sej-american", "lrrrrrrrr", [], rows, notes=notes, size=r"\scriptsize", colsep="2.5pt")


# =============================================================================
# S5  Same total variance: scheduled jump / Poisson-Kou / BS
# =============================================================================
def run_S5(log: Log, grid_MN, workers):
    M, N = grid_MN
    log.section("S5  Same total variance of ln S_T: (a) scheduled jump, (b) Poisson-Kou with lambda T = 1, (c) BS with inflated sigma")
    T, r, q = T_BASE, BASE.r, BASE.q
    sm = KouSEJ(BASE, JUMP_SYM)
    lam_b = 1.0 / T
    kou_b = Kou(sigma=BASE.sigma, r=r, q=q, lam=lam_b, p=0.5, eta1=12.0, eta2=12.0)
    var_a, var_b = sm.total_log_variance(T), kou_b.cumulants(T)[1]
    sig_c = math.sqrt(var_a / T)
    bs_c = Kou(sigma=sig_c, r=r, q=q)
    out = dict(var_a=var_a, var_b=var_b, sigma_c=sig_c, lam_b=lam_b, c4_a=sm.cumulants(T)[3], c4_b=kou_b.cumulants(T)[3],
               excess_kurtosis=dict(a=sm.cumulants(T)[3] / var_a ** 2, b=kou_b.cumulants(T)[3] / var_b ** 2, c=0.0),
               P0=math.exp(-1), P1=math.exp(-1), P2plus=1 - 2 * math.exp(-1), kappa_b=kou_b.kappa, grid=dict(M=M, N=N), rows=[])
    log(f"  (a) Var ln S_T = {var_a:.6f} (sigma^2 T {BASE.sigma**2*T:.6f} + Var Z {JUMP_SYM.var:.6f}); c4 {out['c4_a']:.3e}")
    log(f"  (b) Kou lambda={lam_b:.3f}/yr: Var {var_b:.6f}; c4 {out['c4_b']:.3e}; P(0)={math.exp(-1):.3f} P(1)={math.exp(-1):.3f} P(>=2)={1-2*math.exp(-1):.3f}; kappa {kou_b.kappa:.6f}")
    log(f"  (c) BS sigma_inflated = {sig_c:.6f}; excess kurtosis a/b/c = {out['excess_kurtosis']['a']:.3f}/{out['excess_kurtosis']['b']:.3f}/0")
    cases = [(90.0, "put"), (100.0, "put"), (100.0, "call"), (110.0, "call")]
    tasks = []
    for Kk, opt in cases:
        tasks.append((BASE, JUMP_SYM, Kk, T, M, N, opt, False, math.log(S0), [S0], None))
        tasks.append((kou_b, None, Kk, T, M, N, opt, False, math.log(S0), [S0], None))
        if opt == "put":
            tasks.append((BASE, JUMP_SYM, Kk, T, M, N, "put", True, math.log(S0), [S0], None))
            tasks.append((kou_b, None, Kk, T, M, N, "put", True, math.log(S0), [S0], None))
            tasks.append((bs_c, None, Kk, T, M, N, "put", True, math.log(S0), [S0], None))
    # the Poisson-Kou runs use the reference half-width rule without the announcement term (L passed explicitly)
    tasks2 = []
    for t in tasks:
        model, jump = t[0], t[1]
        if jump is None and model.lam > 0:
            tasks2.append(t[:-1] + (dict(),))
        else:
            tasks2.append(t)
    res = pmap(_solve_point_L, [(t, _grid_L(t[0], T) if (t[1] is None and t[0].lam > 0) else None) for t in tasks2], workers)
    k = 0
    for Kk, opt in cases:
        pa = float(price_european_cos(sm, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
        pb = float(price_european_cos(kou_b, S0, Kk, T, opt, N=2 ** 14, Lc=12.0))
        pcx = float(bs_price(S0, Kk, T, r, q, sig_c, opt))
        iva, ivb, ivc = (implied_vol(v, S0, Kk, T, r, q, opt) for v in (pa, pb, pcx))
        fa, fb = res[k]["prices"][0], res[k + 1]["prices"][0]
        k += 2
        row = dict(K=Kk, kind=opt, price_a=pa, iv_a=iva, price_b=pb, iv_b=ivb, price_c=pcx, iv_c=ivc, fd_a_minus_cos=fa - pa, fd_b_minus_cos=fb - pb)
        if opt == "put":
            row.update(am_a=res[k]["prices"][0], am_b=res[k + 1]["prices"][0], am_c=res[k + 2]["prices"][0])
            row.update(EEP_a=row["am_a"] - pa, EEP_b=row["am_b"] - pb, EEP_c=row["am_c"] - pcx)
            k += 3
        out["rows"].append(row)
        log(f"  K={Kk:5.0f} {opt:4s} (a) {pa:9.6f} IV {iva:.5f} (b) {pb:9.6f} IV {ivb:.5f} (c) {pcx:9.6f} IV {ivc:.5f}; FD-COS (a) {fa-pa:+.1e} (b) {fb-pb:+.1e}"
            + (f"; American (a) {row['am_a']:.6f} (b) {row['am_b']:.6f} (c) {row['am_c']:.6f}" if opt == "put" else ""))
    Ks = np.arange(80.0, 120.01, 1.0)
    smiles = {"a": [], "b": [], "c": []}
    for Kk in Ks:
        opt = "put" if Kk <= S0 else "call"
        smiles["a"].append(implied_vol(float(price_european_cos(sm, S0, Kk, T, opt, N=2 ** 14, Lc=12.0)), S0, Kk, T, r, q, opt))
        smiles["b"].append(implied_vol(float(price_european_cos(kou_b, S0, Kk, T, opt, N=2 ** 14, Lc=12.0)), S0, Kk, T, r, q, opt))
        smiles["c"].append(sig_c)
    out["smile_points"] = {f"{int(Kk)}": dict(a=smiles["a"][i], b=smiles["b"][i], c=sig_c) for i, Kk in enumerate(Ks) if int(Kk) in (80, 90, 100, 110, 120)}
    log("  IV smile K=80/90/100/110/120: (a) " + " ".join("%.4f" % smiles["a"][i] for i in (0, 10, 20, 30, 40)) + "; (b) "
        + " ".join("%.4f" % smiles["b"][i] for i in (0, 10, 20, 30, 40)) + f"; (c) flat {sig_c:.4f}")
    y = np.linspace(-1.0, 1.0, 2001)
    fa = density_from_cf(lambda u: sm.cf_logreturn(u, T), y)
    fb = density_from_cf(lambda u: kou_b.cf_logreturn(u, T), y)
    fc = density_from_cf(lambda u: bs_c.cf_logreturn(u, T), y)
    i0 = int(np.argmin(np.abs(y)))

    def prob(f, lo, hi):
        m = (y >= lo) & (y <= hi)
        return float(np.trapezoid(f[m], y[m]))

    out["density"] = dict(mass=dict(a=prob(fa, -1, 1), b=prob(fb, -1, 1), c=prob(fc, -1, 1)), at_zero=dict(a=float(fa[i0]), b=float(fb[i0]), c=float(fc[i0])),
                          tails={}, core={})
    for thr in (0.05, 0.10, 0.20):
        out["density"]["tails"][f"{thr:.2f}"] = dict(a=prob(fa, -1, -thr) + prob(fa, thr, 1), b=prob(fb, -1, -thr) + prob(fb, thr, 1), c=prob(fc, -1, -thr) + prob(fc, thr, 1))
    out["density"]["core"]["0.02"] = dict(a=prob(fa, -0.02, 0.02), b=prob(fb, -0.02, 0.02), c=prob(fc, -0.02, 0.02))
    log(f"  densities integrate to (a) {out['density']['mass']['a']:.5f} (b) {out['density']['mass']['b']:.5f} (c) {out['density']['mass']['c']:.5f}; at 0: "
        f"(a) {fa[i0]:.3f} (b) {fb[i0]:.3f} (c) {fc[i0]:.3f}")
    for thr, d in out["density"]["tails"].items():
        log(f"  P(|ln S_T/S0| > {thr}): (a) {d['a']:.4f} (b) {d['b']:.4f} (c) {d['c']:.4f}")
    d = out["density"]["core"]["0.02"]
    log(f"  P(|ln S_T/S0| < 0.02): (a) {d['a']:.4f} (b) {d['b']:.4f} (c) {d['c']:.4f}")
    sel = np.abs(y) <= 0.4
    fig = dict(y=y[sel], fa=fa[sel], fb=fb[sel], fc=fc[sel], K=Ks, smile_a=smiles["a"], smile_b=smiles["b"], smile_c=smiles["c"], sigma_c=sig_c)
    return out, fig


def _solve_point_L(args):
    """Worker that forwards an explicit half-width ``L`` (None = default rule)."""
    t, L = args
    model, jump, K_, T, M, N, kind, american, x_center, S_eval, extra = t
    kw = dict(extra or {})
    res = price_fd(model, Option(K_, T, kind), Grid(M, N, L=L, x_center=x_center), american=american, announcement=jump, **kw)
    return dict(M=M, N=N, dx=res.dx, L=res.L, runtime=res.runtime, prices=[float(res.price(s)) for s in S_eval])


def table_S5(S5):
    rows = [("panel", r"Panel A: European prices (COS / closed form) and Black--Scholes implied volatilities, $S_0=100$"),
            ["$K$", "type", "(a) price", "(a) IV", "(b) price", "(b) IV", "(c) price", "(c) IV", "FD$-$COS(a)", "FD$-$COS(b)"]]
    for r in S5["rows"]:
        rows.append([fnum(r["K"], 0), r["kind"], fnum(r["price_a"], 6), fnum(r["iv_a"], 5), fnum(r["price_b"], 6), fnum(r["iv_b"], 5),
                     fnum(r["price_c"], 6), fnum(r["iv_c"], 5), fsci(r["fd_a_minus_cos"], 1, True), fsci(r["fd_b_minus_cos"], 1, True)])
    M, N = S5["grid"]["M"], S5["grid"]["N"]
    rows.append(("panel", f"Panel B: American put, FD $({M},{N})$ with Ikonen--Toivanen splitting, and early-exercise premium"))
    rows.append(["$K$", "type", "(a) $V_{\\mathrm{am}}$", "(a) EEP", "(b) $V_{\\mathrm{am}}$", "(b) EEP", "(c) $V_{\\mathrm{am}}$", "(c) EEP", "", ""])
    for r in S5["rows"]:
        if r["kind"] == "put":
            rows.append([fnum(r["K"], 0), "put", fnum(r["am_a"], 6), fnum(r["EEP_a"], 4), fnum(r["am_b"], 6), fnum(r["EEP_b"], 4),
                         fnum(r["am_c"], 6), fnum(r["EEP_c"], 4), "", ""])
    rows.append(("panel", r"Panel C: moments and terminal-density probabilities of $\ln(S_T/S_0)$"))
    rows.append(["", "", "(a)", "(b)", "(c)", "", "", "", "", ""])
    ek = S5["excess_kurtosis"]
    rows.append(["\\multicolumn{2}{l}{variance $c_2$}", fnum(S5["var_a"], 6), fnum(S5["var_b"], 6), fnum(S5["var_a"], 6), "", "", "", "", ""])
    rows.append(["\\multicolumn{2}{l}{excess kurtosis $c_4/c_2^2$}", fnum(ek["a"], 3), fnum(ek["b"], 3), fnum(ek["c"], 3), "", "", "", "", ""])
    d = S5["density"]
    rows.append(["\\multicolumn{2}{l}{density at 0}", fnum(d["at_zero"]["a"], 3), fnum(d["at_zero"]["b"], 3), fnum(d["at_zero"]["c"], 3), "", "", "", "", ""])
    for thr, t in d["tails"].items():
        rows.append([f"\\multicolumn{{2}}{{l}}{{$\\Prob(|\\ln S_T/S_0|>{thr})$}}", fnum(t["a"], 4), fnum(t["b"], 4), fnum(t["c"], 4), "", "", "", "", ""])
    c = d["core"]["0.02"]
    rows.append(["\\multicolumn{2}{l}{$\\Prob(|\\ln S_T/S_0|<0.02)$}", fnum(c["a"], 4), fnum(c["b"], 4), fnum(c["c"], 4), "", "", "", "", ""])
    sp = S5["smile_points"]
    smile = "; ".join(f"$K={k}$: {v['a']:.4f} / {v['b']:.4f} / {v['c']:.4f}" for k, v in sp.items())
    notes = (r"All three models have the same variance of $\ln S_T$ over $T=9/252$ ($\sigma=0.25$, $r=0.04$, $q=0$): (a) one compensated jump "
             r"$Z\sim\DE(0.5,12,12)$ at $t_E=T/2$; (b) Kou with $\lambda=1/T$ "
             f"($={S5['lam_b']:.3f}$ per year, so $\\lambda T=1$; $\\Prob(0\\text{{ jumps}})={S5['P0']:.3f}$, $\\Prob(\\ge 2)={S5['P2plus']:.3f}$) and the same "
             f"jump law; (c) Black--Scholes with $\\sigma={S5['sigma_c']:.6f}$.  European smile (COS), (a) / (b) / (c): {smile}.  "
             r"Terminal densities by Fourier inversion of the characteristic function on $[-1,1]$ "
             f"(masses {d['mass']['a']:.5f}, {d['mass']['b']:.5f}, {d['mass']['c']:.5f}).  Reading: (b) spends $e^{{-1}}$ of its mass on ``no "
             r"earnings move'' (narrow diffusion core) and $1-2e^{-1}$ on two or more moves (fat shoulders); (a) has exactly one move; (c) spreads "
             r"the same variance as a Gaussian, with the highest at-the-money value and the thinnest tails.")
    write_table("verif_sej_models.tex",
                r"Same-variance comparison of the scheduled jump (a), a Poisson--Kou model with one expected jump (b), and Black--Scholes "
                r"with inflated volatility (c): prices, implied volatilities, kurtosis and tail probabilities.",
                "tab:verif-sej-models", "rlrrrrrrrr", [], rows, notes=notes, size=r"\footnotesize", colsep="3pt")


# =============================================================================
# S6  Temporal ladders at fixed dx, the time-converged exact-LCP reference, and the early-exercise premium
# =============================================================================
TL_M_S = 1600
TL_N_S = (25, 50, 100, 200, 400, 800, 1600, 3200)
TL_DEEP_S = {1600: (6400, 12800), 3200: (3200, 6400, 12800)}


def _ratios(vals):
    """Successive differences of a ladder and the ratios of successive differences (None where undefined)."""
    d = [None] + [float(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
    q = [None, None] + [(d[i - 1] / d[i]) if (d[i] and d[i - 1]) else None for i in range(2, len(vals))]
    return d, q


def _log2_ratio(a, b):
    return math.log2(abs(a) / abs(b)) if (a and b) else None


def run_S6(log: Log, ladder, workers, fast: bool):
    tl_M = 400 if fast else TL_M_S
    tl_N = TL_N_S[:6] if fast else TL_N_S
    deep = {400: (1600, 3200), 800: (800, 1600, 3200)} if fast else TL_DEEP_S
    log.section(f"S6  Base case (S0=K=100): fixed-dx temporal ladders at M={tl_M}, N={tl_N[0]}..{tl_N[-1]} for the European put,\n"
                "    the splitting (IT) and the exact LCP (Brennan-Schwartz, BS); joint ladders of the early-exercise premium\n"
                "    EEP = FD American - FD European; time-converged exact-LCP reference from deeper BS time ladders")
    T = T_BASE
    am_flag = {"eu": False, "it": True, "bs": True}
    extra = {"eu": None, "it": None, "bs": dict(lcp_method="bs")}
    tasks, keys = [], []
    for M, Ns in deep.items():
        for N in Ns:
            tasks.append((BASE, JUMP_SYM, K, T, M, N, "put", True, None, [S0], dict(lcp_method="bs")))
            keys.append(("deep", M, N))
    for meth in am_flag:
        for N in tl_N:
            tasks.append((BASE, JUMP_SYM, K, T, tl_M, N, "put", am_flag[meth], None, [S0], extra[meth]))
            keys.append(("tl", meth, N))
        for (M, N) in ladder:
            tasks.append((BASE, JUMP_SYM, K, T, M, N, "put", am_flag[meth], None, [S0], extra[meth]))
            keys.append(("joint", meth, M))
    res = dict(zip(keys, pmap(_solve_point, tasks, workers)))
    cos_ref = float(price_european_cos(KouSEJ(BASE, JUMP_SYM), S0, K, T, "put", N=2 ** 14, Lc=12.0))
    out = dict(M=tl_M, N=list(tl_N), cos_ref=cos_ref, ladders={}, deep={}, joint={})
    for meth in am_flag:
        vals = [res[("tl", meth, N)]["prices"][0] for N in tl_N]
        d, q = _ratios(vals)
        out["ladders"][meth] = dict(V=vals, diff=d, ratio=q, order=[math.log2(x) if (x is not None and x > 0) else None for x in q])
        log(f"  temporal {meth}: V " + " ".join(f"{v:.8f}" for v in vals))
        log("           ratios " + ", ".join("--" if x is None else f"{x:.2f}" for x in q[2:]))
    for M, Ns in deep.items():
        Nall = sorted(set((list(tl_N) if M == tl_M else []) + list(Ns)))
        vals = [res[("tl", "bs", N)]["prices"][0] if (M == tl_M and N in tl_N) else res[("deep", M, N)]["prices"][0] for N in Nall]
        d, q = _ratios(vals)
        rho = q[-1]
        tail = d[-1] / (rho - 1.0) if (rho is not None and rho > 1.0) else None
        out["deep"][str(M)] = dict(N=Nall, V=vals, diff=d, ratio=q, tail=tail, V_last=vals[-1],
                                   V_extrap=(vals[-1] + tail) if tail is not None else None)
        log(f"  BS deep time ladder M={M}: N {Nall}; V " + " ".join(f"{v:.9f}" for v in vals)
            + "; ratios " + ", ".join("--" if x is None else f"{x:.2f}" for x in q[2:]) + f"; tail estimate {tail:+.2e}")
    Ms = sorted(int(m) for m in out["deep"])
    v1, v2 = out["deep"][str(Ms[0])], out["deep"][str(Ms[1])]
    ref = richardson(v1["V_last"], v2["V_last"])
    ref_x = richardson(v1["V_extrap"], v2["V_extrap"])
    out["reference"] = dict(value=ref, value_tail_corrected=ref_x, tail_effect=ref_x - ref, M=Ms, N_last=v1["N"][-1],
                            eep=ref - cos_ref)
    log(f"  time-converged exact-LCP reference {ref:.9f} (with the geometric tails {ref_x:.9f}); EEP reference {ref-cos_ref:.9f}")
    # temporal part of the error on the ladder grid (tl_M, tl_M/2)
    eu = out["ladders"]["eu"]["V"]
    eu_inf = richardson(eu[-2], eu[-1])                       # the European time error is second order
    am_inf = out["deep"][str(tl_M)]["V_extrap"]
    iN = tl_N.index(tl_M // 2)
    share = {}
    for meth in ("eu", "it", "bs"):
        v = out["ladders"][meth]["V"][iN]
        if meth == "eu":
            share[meth] = dict(total=v - cos_ref, temporal=v - eu_inf)
        else:
            share[meth] = dict(total=v - ref, temporal=v - am_inf)
            e = v - eu[iN]
            share["eep_" + meth] = dict(total=e - (ref - cos_ref), temporal=e - (am_inf - eu_inf))
    for k_, x in share.items():
        x["share"] = abs(x["temporal"]) / abs(x["total"]) if x["total"] else None
        log(f"  ({tl_M},{tl_M//2}) {k_}: error {x['total']:+.3e}, temporal part {x['temporal']:+.3e} ({100*x['share']:.0f} percent)")
    out["share_ladder_grid"] = dict(M=tl_M, N=tl_M // 2, **share)
    # joint ladders and the EEP
    jl = {meth: [res[("joint", meth, M)]["prices"][0] for (M, N) in ladder] for meth in am_flag}
    rows = []
    for i, (M, N) in enumerate(ladder):
        rows.append(dict(M=M, N=N, eu=jl["eu"][i], it=jl["it"][i], bs=jl["bs"][i], eep_it=jl["it"][i] - jl["eu"][i],
                         eep_bs=jl["bs"][i] - jl["eu"][i]))
    for key, refv in (("eu", cos_ref), ("it", ref), ("bs", ref), ("eep_it", ref - cos_ref), ("eep_bs", ref - cos_ref)):
        vals = [x[key] for x in rows]
        d, q = _ratios(vals)
        errs = [v - refv for v in vals]
        orders = [None] + [_log2_ratio(errs[i - 1], errs[i]) for i in range(1, len(errs))]
        out["joint"][key] = dict(V=vals, diff=d, ratio=q, err=errs, order=orders)
        log(f"  joint {key}: V " + " ".join(f"{v:.8f}" for v in vals) + "; ratios "
            + ", ".join("--" if x is None else f"{x:.2f}" for x in q[2:]) + "; errors " + " ".join(f"{e:+.2e}" for e in errs)
            + "; orders " + ", ".join("--" if x is None else f"{x:.2f}" for x in orders[1:]))
    out["joint"]["grids"] = [list(g) for g in ladder]
    return out


# =============================================================================
# S7  American and European calls with a dividend yield and an asymmetric announcement: put-call symmetry
# =============================================================================
SYM_CASE = dict(sigma=0.3, r=0.04, q=0.08, T=20.0 / 252.0, tE=3.0 / 252.0, p=0.4, eta1=15.0, eta2=10.0)
SYM_S = (95.0, 100.0, 105.0)
SYM_GRIDS = ((400, 200), (800, 400), (1600, 800))


def dual_law(j: ScheduledJump) -> ScheduledJump:
    r"""Law of :math:`-Z` under the measure tilted by :math:`e^{Z}/\mathbb E[e^Z]`: for :math:`Z\sim\DE(p,\eta_1,\eta_2)`
    it is :math:`\DE(p^*,\eta_2+1,\eta_1-1)` with :math:`p^*=(1-p)\eta_2/((\eta_2+1)\mathbb E[e^Z])`."""
    ps = (1.0 - j.p) * j.eta2 / ((j.eta2 + 1.0) * j.E_expZ)
    return ScheduledJump(j.t_E, ps, j.eta2 + 1.0, j.eta1 - 1.0)


def run_S7(log: Log, workers, fast: bool):
    grids = SYM_GRIDS[:2] if fast else SYM_GRIDS
    c = SYM_CASE
    T = c["T"]
    m = Kou(sigma=c["sigma"], r=c["r"], q=c["q"])
    md = Kou(sigma=c["sigma"], r=c["q"], q=c["r"])
    j = ScheduledJump(c["tE"], c["p"], c["eta1"], c["eta2"])
    jd = dual_law(j)
    log.section("S7  Calls with a dividend yield and an asymmetric announcement law: C(S,K,r,q;Z) = P(K,S,q,r;Z*), where Z* is\n"
                f"    the law of -Z under the share measure, DE({jd.p:.6f},{jd.eta1:g},{jd.eta2:g}) for Z ~ DE({j.p},{j.eta1:g},{j.eta2:g});"
                f" sigma={c['sigma']} r={c['r']} q={c['q']} T={T:.6f} t_E={c['tE']:.6f}")
    tasks, keys = [], []
    for S in SYM_S:
        for (M, N) in grids:
            for am in (True, False):
                tasks.append((m, j, K, T, M, N, "call", am, math.log(S), [S], None))
                keys.append((S, M, "call", am))
                tasks.append((md, jd, S, T, M, N, "put", am, math.log(K), [K], None))
                keys.append((S, M, "dual_put", am))
    res = dict(zip(keys, pmap(_solve_point, tasks, workers)))
    out = dict(case=c, dual=dict(p=jd.p, eta1=jd.eta1, eta2=jd.eta2), spots=[])
    for S in SYM_S:
        cc = float(price_european_cos(KouSEJ(m, j), S, K, T, "call", N=2 ** 14, Lc=12.0))
        cd = float(price_european_cos(KouSEJ(md, jd), K, S, T, "put", N=2 ** 14, Lc=12.0))
        rows = []
        for (M, N) in grids:
            ac, ec = res[(S, M, "call", True)]["prices"][0], res[(S, M, "call", False)]["prices"][0]
            ap, ep = res[(S, M, "dual_put", True)]["prices"][0], res[(S, M, "dual_put", False)]["prices"][0]
            rows.append(dict(M=M, N=N, am_call=ac, eu_call=ec, am_dual_put=ap, eu_dual_put=ep, eu_call_minus_cos=ec - cc,
                             am_call_minus_dual=ac - ap, eu_call_minus_dual=ec - ep, eep_call=ac - ec, eep_dual=ap - ep))
        out["spots"].append(dict(S=S, cos_call=cc, cos_dual_put=cd, cos_call_minus_dual=cc - cd, rows=rows))
        log(f"  S={S:.0f}: COS call {cc:.8f}, COS dual put {cd:.8f} (difference {cc-cd:+.1e})")
        for r in rows:
            log(f"    ({r['M']},{r['N']}): Am call {r['am_call']:.8f} vs dual put {r['am_dual_put']:.8f} ({r['am_call_minus_dual']:+.2e}); "
                f"Eu call - COS {r['eu_call_minus_cos']:+.2e}; EEP call {r['eep_call']:.6f}")
    return out


# =============================================================================
# S8  The published benchmark with background jumps and an announcement: Leung and Santoli, Table 4
# =============================================================================
# Leung and Santoli, "Accounting for earnings announcements in the pricing of equity options", arXiv:1412.8414v2,
# Table 4, p. 22: American puts by a Fourier transform method ("FST") under the Kou model with a double-exponential
# announcement jump, T = 3 months, S = 100, r = 0.02, no dividend, for three announcement dates Te (T - 2 days,
# 1.5 months, 3 days), and the European put ("EU").  Their kappa is the intensity of the Poisson jumps (lambda
# here), their (lambda1, lambda2) the Kou rates (eta1, eta2 here), and their (u, eta1, eta2) the announcement law
# (p_E, eta_E1, eta_E2 here); their model (3.1) compensates the announcement jump by log E[e^Ze], as here.  Values
# transcribed from the printed table, two decimals.
LS_SOURCE = "leung2014, arXiv:1412.8414v2, Table 4, p. 22"
LS_K = (80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0)
LS_TE = ("T-2D", "1.5M", "3D")
LS_SETS = {
    "1": dict(sigma=0.2, lam=252.0, p=0.5, eta1=300.0, eta2=300.0, pE=0.5, etaE1=30.0, etaE2=30.0,
              fst={"T-2D": (0.10, 0.37, 1.02, 2.30, 4.40, 7.35, 11.07, 15.36, 20.06),
                   "1.5M": (0.10, 0.37, 1.02, 2.31, 4.42, 7.39, 11.11, 15.40, 20.07),
                   "3D": (0.10, 0.37, 1.02, 2.31, 4.43, 7.40, 11.14, 15.45, 20.14)},
              eu=(0.10, 0.37, 1.02, 2.29, 4.38, 7.32, 10.98, 15.20, 19.77)),
    "2": dict(sigma=0.07, lam=200.0, p=0.5, eta1=350.0, eta2=350.0, pE=0.5, etaE1=25.0, etaE2=25.0,
              fst={"T-2D": (0.01, 0.05, 0.22, 0.84, 2.54, 5.68, 10.01, 15.00, 20.00),
                   "1.5M": (0.01, 0.05, 0.22, 0.86, 2.60, 5.81, 10.10, 15.00, 20.00),
                   "3D": (0.01, 0.05, 0.23, 0.87, 2.63, 5.91, 10.28, 15.08, 20.01)},
              eu=(0.01, 0.05, 0.22, 0.84, 2.53, 5.66, 9.87, 14.57, 19.45)),
}
LS_T, LS_R, LS_S0 = 0.25, 0.02, 100.0
LS_GRIDS = ((1600, 800), (3200, 1600))
LS_TOL = 0.005                     # half a unit in the last printed digit


def ls_tE(label: str, day: float) -> float:
    return {"T-2D": LS_T - 2.0 * day, "1.5M": LS_T / 2.0, "3D": 3.0 * day}[label]


def _jm(M: int) -> str:
    return "recursion" if M >= 3200 else "dense"


def run_S8(log: Log, workers, fast: bool):
    grids = ((400, 200), (800, 400)) if fast else LS_GRIDS
    log.section(f"S8  {LS_SOURCE}: American puts with Kou background jumps and a DE announcement; grids {grids}; Richardson\n"
                "    of the two grids against the printed two-decimal values; one trading day = 1/252 year (1/365 as a check)")
    tasks, keys = [], []
    for sid, ps in LS_SETS.items():
        mdl = Kou(sigma=ps["sigma"], r=LS_R, q=0.0, lam=ps["lam"], p=ps["p"], eta1=ps["eta1"], eta2=ps["eta2"])
        for Kk in LS_K:
            for te in LS_TE:
                jj = ScheduledJump(ls_tE(te, 1.0 / 252.0), ps["pE"], ps["etaE1"], ps["etaE2"])
                for (M, N) in grids:
                    tasks.append((mdl, jj, Kk, LS_T, M, N, "put", True, math.log(LS_S0), [LS_S0], dict(jump_method=_jm(M))))
                    keys.append((sid, Kk, te, M, "am"))
                if te != "1.5M":
                    j365 = ScheduledJump(ls_tE(te, 1.0 / 365.0), ps["pE"], ps["etaE1"], ps["etaE2"])
                    M, N = grids[0]
                    tasks.append((mdl, j365, Kk, LS_T, M, N, "put", True, math.log(LS_S0), [LS_S0], dict(jump_method=_jm(M))))
                    keys.append((sid, Kk, te, M, "am365"))
            jj = ScheduledJump(LS_T / 2.0, ps["pE"], ps["etaE1"], ps["etaE2"])
            for (M, N) in grids:
                tasks.append((mdl, jj, Kk, LS_T, M, N, "put", False, math.log(LS_S0), [LS_S0], dict(jump_method=_jm(M))))
                keys.append((sid, Kk, "1.5M", M, "eu"))
    res = dict(zip(keys, pmap(_solve_point, tasks, workers)))
    M1, M2 = grids[0][0], grids[1][0]
    out = dict(source=LS_SOURCE, grids=[list(g) for g in grids], tol=LS_TOL, day="1/252", sets={})
    devs, devs_fine, devs_cos, sens, mono_fd, mono_ls, eu_fd = [], [], [], [], [], [], []
    for sid, ps in LS_SETS.items():
        mdl = Kou(sigma=ps["sigma"], r=LS_R, q=0.0, lam=ps["lam"], p=ps["p"], eta1=ps["eta1"], eta2=ps["eta2"])
        rows = []
        for i, Kk in enumerate(LS_K):
            row = dict(K=Kk, eu_ls=ps["eu"][i])
            jj = ScheduledJump(LS_T / 2.0, ps["pE"], ps["etaE1"], ps["etaE2"])
            row["eu_cos"] = float(price_european_cos(KouSEJ(mdl, jj), LS_S0, Kk, LS_T, "put", N=2 ** 14, Lc=12.0))
            row["eu_fd"] = {str(M): res[(sid, Kk, "1.5M", M, "eu")]["prices"][0] for (M, N) in grids}
            row["eu_fd_minus_cos"] = {k: v - row["eu_cos"] for k, v in row["eu_fd"].items()}
            devs_cos.append(row["eu_cos"] - row["eu_ls"])
            eu_fd.extend(row["eu_fd_minus_cos"].values())
            for te in LS_TE:
                v1, v2 = res[(sid, Kk, te, M1, "am")]["prices"][0], res[(sid, Kk, te, M2, "am")]["prices"][0]
                rich = richardson(v1, v2)
                d = dict(fst=ps["fst"][te][i], V={str(M1): v1, str(M2): v2}, richardson=rich, dev=rich - ps["fst"][te][i],
                         dev_fine=v2 - ps["fst"][te][i])
                if te != "1.5M":
                    d["day365_change"] = res[(sid, Kk, te, M1, "am365")]["prices"][0] - v1
                    sens.append(d["day365_change"])
                row[te] = d
                devs.append(d["dev"])
                devs_fine.append(d["dev_fine"])
            fd_seq = [row[te]["V"][str(M2)] for te in LS_TE]          # finer grid; T-2D, 1.5M, 3D: earlier announcement last
            ls_seq = [row[te]["fst"] for te in LS_TE]
            mono_fd.append(all(fd_seq[k] <= fd_seq[k + 1] + 1e-12 for k in range(2)))
            mono_ls.append(all(ls_seq[k] <= ls_seq[k + 1] for k in range(2)))
            rows.append(row)
            log(f"  set {sid} K={Kk:5.1f}: " + "; ".join(f"{te} FST {row[te]['fst']:.2f} FD {row[te]['V'][str(M2)]:.4f} "
                                                        f"Rich {row[te]['richardson']:.4f} ({row[te]['dev']:+.4f})" for te in LS_TE)
                + f"; EU {row['eu_ls']:.2f} COS {row['eu_cos']:.4f} FD-COS {row['eu_fd_minus_cos'][str(M2)]:+.1e}")
        out["sets"][sid] = dict({k: v for k, v in ps.items() if k not in ("fst", "eu")}, rows=rows)
    n = len(devs)
    out["summary"] = dict(n_american=n, max_abs_dev=max(abs(x) for x in devs),
                          n_within=sum(abs(x) <= LS_TOL + 1e-9 for x in devs),
                          max_abs_dev_fine=max(abs(x) for x in devs_fine),
                          n_within_fine=sum(abs(x) <= LS_TOL + 1e-9 for x in devs_fine),
                          n_european=len(devs_cos), max_abs_dev_cos=max(abs(x) for x in devs_cos),
                          n_within_cos=sum(abs(x) <= LS_TOL + 1e-9 for x in devs_cos),
                          max_abs_day365=max(abs(x) for x in sens), max_abs_eu_fd_minus_cos=max(abs(x) for x in eu_fd),
                          max_abs_eu_fd_minus_cos_fine=max(abs(r["eu_fd_minus_cos"][str(M2)]) for s in out["sets"].values()
                                                           for r in s["rows"]),
                          monotone_fd=all(mono_fd), monotone_ls=all(mono_ls))
    s = out["summary"]
    log(f"  American: max |Richardson - FST| {s['max_abs_dev']:.4f}, {s['n_within']}/{n} within {LS_TOL}; finest grid "
        f"{s['max_abs_dev_fine']:.4f}, {s['n_within_fine']}/{n}; European COS vs EU: max {s['max_abs_dev_cos']:.4f}, "
        f"{s['n_within_cos']}/{s['n_european']}; FD European - COS max {s['max_abs_eu_fd_minus_cos']:.1e}; 1/365 day changes "
        f"the values by at most {s['max_abs_day365']:.1e}; monotone in t_E: FD {s['monotone_fd']}, published {s['monotone_ls']}")
    return out


def table_S8(S8):
    M1, M2 = S8["grids"][0][0], S8["grids"][1][0]
    rows = []
    for sid, st in S8["sets"].items():
        rows.append(("panel", f"Set {sid}: $\\sigma={st['sigma']:g}$, $\\lambda={st['lam']:g}$, $p={st['p']:g}$, "
                              f"$\\eta_1=\\eta_2={st['eta1']:g}$; announcement $\\DE({st['pE']:g},{st['etaE1']:g},{st['etaE2']:g})$"))
        rows.append(["$K$", "LS, $T-2$d", "FD", "LS, $T/2$", "FD", "LS, $3$d", "FD", "LS, Eu.", "COS"])
        for r in st["rows"]:
            rows.append([fnum(r["K"], 0)] + [x for te in LS_TE for x in (fnum(r[te]["fst"], 2), fnum(r[te]["richardson"], 4))]
                        + [fnum(r["eu_ls"], 2), fnum(r["eu_cos"], 4)])
    s = S8["summary"]
    notes = (r"LS: the values of Table~4 of the arXiv version of \citet{leung2014} (Fourier transform method for the American put, "
             r"``EU'' for the European put), two decimals.  Parameters in the notation of this paper: $S_0=100$, $r=0.02$, $q=0$, "
             r"$T=0.25$; their jump intensity $\kappa$ is $\lambda$ here, their rates $\lambda_1,\lambda_2$ are $\eta_1,\eta_2$, and "
             r"their announcement law $(u,\eta_1,\eta_2)$ is $(\pE,\etaE{1},\etaE{2})$; the announcement is $2$ trading days before "
             r"expiry, at $T/2$, or $3$ trading days from today, with one trading day $=1/252$ year.  FD: Richardson extrapolation of "
             f"the $({M1},{M1 // 2})$ and $({M2},{M2 // 2})$ grids (centered at $\\ln S_0$, splitting).  COS: the product "
             r"characteristic function, $N=2^{14}$, $L_c=12$.  "
             f"Largest $|$FD$-$LS$|$ {s['max_abs_dev']:.4f} ({s['n_within']} of {s['n_american']} within $0.005$); "
             f"largest $|$COS$-$LS$|$ {s['max_abs_dev_cos']:.4f}; finite-difference European minus COS at most "
             f"{fsci(s['max_abs_eu_fd_minus_cos_fine'], 1)} on the finer grid; a day of $1/365$ year changes the American values "
             f"by at most {fsci(s['max_abs_day365'], 1)}.")
    write_table("verif_ls.tex",
                r"The published benchmark with background jumps and an announcement: American and European puts against "
                r"\citet{leung2014}.",
                "tab:verif-ls", "rrrrrrrrr", [], rows, notes=notes, size=r"\footnotesize", colsep="4pt")


# =============================================================================
# S9  Greeks with the announcement: European against the COS stencil, American by self-convergence
# =============================================================================
def run_S9(log: Log, ladder, fast: bool):
    log.section("S9  Delta, gamma and theta with the announcement at t_E = T/2 (base case): European put against the COS\n"
                "    reference differentiated with the same stencil, with 0 and 4 Rannacher half steps at the start of each leg;\n"
                "    American put at S = K by self-convergence")
    T, jm = T_BASE, JUMP_SYM
    sm = KouSEJ(BASE, jm)
    out = dict(european={}, american=[])
    grids_eu = ((400, 200), (400, 25)) if fast else ((800, 400), (800, 25))
    for (M, N) in grids_eu:
        key = f"{M}_{N}"
        out["european"][key] = {}
        for nh in (0, 4):
            res = price_fd(BASE, Option(K, T, "put"), Grid(M, N), american=False, announcement=jm, rannacher_half_steps=nh)
            Sg, dlt, gam = greeks_on_grid(res)
            Vc = np.asarray(price_european_cos(sm, res.S, K, T, "put", N=2 ** 14, Lc=12.0), float)
            ref = FDResult(x=res.x, S=res.S, V=Vc, dx=res.dx, dt=res.dt, L=res.L, M=M, N=N, lam_dt=0.0, runtime=0.0)
            _, dlt_r, gam_r = greeks_on_grid(ref)
            sm_dt = KouSEJ(BASE, ScheduledJump(jm.t_E - res.dt, jm.p, jm.eta1, jm.eta2))
            Vc_prev = np.asarray(price_european_cos(sm_dt, res.S, K, T - res.dt, "put", N=2 ** 14, Lc=12.0), float)
            th = res.theta_grid
            th_r = -(Vc - Vc_prev) / res.dt
            win = (Sg > 90.0) & (Sg < 110.0)
            winx = (res.S > 90.0) & (res.S < 110.0)
            row = dict(sig2dtdx2=BASE.sigma ** 2 * res.dt / res.dx ** 2, max_delta_err=float(np.max(np.abs(dlt[win] - dlt_r[win]))),
                       max_gamma_err=float(np.max(np.abs(gam[win] - gam_r[win]))),
                       max_theta_err=float(np.max(np.abs(th[winx] - th_r[winx]))),
                       gamma_osc=float(np.max(np.abs(np.diff(gam[win], 2)))), gamma_osc_ref=float(np.max(np.abs(np.diff(gam_r[win], 2)))),
                       gamma_K=float(gam[np.argmin(np.abs(Sg - K))]), gamma_K_ref=float(gam_r[np.argmin(np.abs(Sg - K))]),
                       theta_K=float(th[np.argmin(np.abs(res.S - K))]), theta_K_ref=float(th_r[np.argmin(np.abs(res.S - K))]))
            out["european"][key][str(nh)] = row
            log(f"  European ({M},{N}) sig^2dt/dx^2={row['sig2dtdx2']:.2f} half steps {nh}: max|delta err| {row['max_delta_err']:.2e} "
                f"max|gamma err| {row['max_gamma_err']:.2e} max|theta err| {row['max_theta_err']:.2e}; gamma 2nd diff FD/ref "
                f"{row['gamma_osc']:.2e}/{row['gamma_osc_ref']:.2e}")
    for (M, N) in ladder[1:]:
        res = price_fd(BASE, Option(K, T, "put"), Grid(M, N), american=True, announcement=jm)
        Sg, dlt, gam = greeks_on_grid(res)
        i = int(np.argmin(np.abs(Sg - K)))
        ix = int(np.argmin(np.abs(res.S - K)))
        out["american"].append(dict(M=M, N=N, delta=float(dlt[i]), gamma=float(gam[i]), theta=float(res.theta_grid[ix])))
    for key in ("delta", "gamma", "theta"):
        vals = [x[key] for x in out["american"]]
        d, q = _ratios(vals)
        for x, dd, qq in zip(out["american"], d, q):
            x[f"{key}_diff"], x[f"{key}_ratio"] = dd, qq
        log(f"  American at S=K, {key}: " + " ".join(f"{v:.6f}" for v in vals) + "; differences "
            + " ".join("--" if v is None else f"{v:+.1e}" for v in d[1:]))
    return out


# =============================================================================
# main
# =============================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="smaller ladders and grids (quick check)")
    ap.add_argument("--workers", type=int, default=default_workers(), help="process-pool size")
    args = ap.parse_args(argv)
    fast, workers = args.fast, args.workers
    log = Log(LOG_SCHED)
    T_start = time.perf_counter()
    log(f"verify_scheduled.py -- {'FAST' if fast else 'FULL'} run; numpy {np.__version__}, python {sys.version.split()[0]}; workers={workers}")
    ladder = LADDER_S[:3] if fast else LADDER_S
    grid = (800, 400) if fast else (1600, 800)

    S1 = run_S1(log, ladder, workers)
    table_S1(S1)
    S2, skew_fig = run_S2(log, workers)
    S3, boundary_fig = run_S3(log, grid, ladder, workers)
    S4 = run_S4(log, grid, workers)
    table_S34(S3, S4)
    S5, models_fig = run_S5(log, grid, workers)
    table_S5(S5)
    S6 = run_S6(log, ladder, workers, fast)
    S7 = run_S7(log, workers, fast)
    S8 = run_S8(log, workers, fast)
    table_S8(S8)
    S9 = run_S9(log, ladder, fast)
    conv = dict(S1_put=dict(M=[r["M"] for r in S1["put"]["rows"]], err=[r["err"] for r in S1["put"]["rows"]]),
                S1_call=dict(M=[r["M"] for r in S1["call"]["rows"]], err=[r["err"] for r in S1["call"]["rows"]]))
    data = dict(mode="fast" if fast else "full", runtime_s=time.perf_counter() - T_start, S1=S1, S2=S2, S3=S3, S4=S4, S5=S5,
                S6=S6, S7=S7, S8=S8, S9=S9,
                figure_data=dict(convergence=conv, skew=skew_fig, boundary=boundary_fig, models=models_fig))
    save_json(JSON_SCHED, data)
    render_figures(log)
    render_joint_tables(log)
    log(f"total runtime {time.perf_counter() - T_start:.1f} s")
    log.save()
    print(f"wrote {Path(LOG_SCHED).relative_to(PAPER).as_posix()} and {Path(JSON_SCHED).relative_to(PAPER).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
