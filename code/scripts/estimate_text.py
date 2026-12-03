#!/usr/bin/env python
r"""estimate_text.py -- the numbers that Section 6 and Appendix C quote and that estimate_mc.py and
estimate_firms.py do not write: estimator inputs of the main-study pricing, the firm histories behind them, and
an analytic check of the two-expiry Monte Carlo.

(a) Firm histories (data/derived/events.parquet, primary-sample events with a finite move): the number of prior
    announcements n_past of the events that the history-based models can price (n_past >= 4), by development and
    holdout sample, so that the Monte Carlo sample sizes of Table est-delaw can be read against the data.
(b) Estimator inputs of the main study (data/derived/results_events.parquet and output/results_price_summary.json,
    written by results_price.py from the specification frozen on the development sample; read only):
    Kou-SEJ-P (events priced, events not priced because the diffusion-corrected prior second moment is not
    positive, the fitted announcement laws, near-degenerate sign splits, corrected over raw prior variance);
    Kou-SEJ-Q (exact ATM calibrations, residuals, the source of the announcement shape, calibrated over
    decomposition variance and background); the pre-registered variant Kou-SEJ-Q-prereg (skew fits inside the
    admissible range of p and clipped ones, fitted p).
(c) Delta-method standard error of the two-expiry decomposition under the quote-noise design of estimate_mc.py
    (output/estimation_mc.json), against the Monte Carlo standard errors of Table est-twoexp.

Outputs: tables/est_text_macros.tex (input by sections/06_estimation.tex), output/estimation_text.json (every
number, with definitions), output/estimation_text_log.txt.  Read-only with respect to every other file; about ten
seconds on one process.  Run from the paper folder:

    python code/scripts/estimate_text.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
CODE = HERE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

SCRIPT = "code/scripts/estimate_text.py"
EVENTS = PAPER / "data" / "derived" / "events.parquet"
RES_EVENTS = PAPER / "data" / "derived" / "results_events.parquet"
RES_SUMMARY = PAPER / "output" / "results_price_summary.json"
MC_JSON = PAPER / "output" / "estimation_mc.json"
OUT_JSON = PAPER / "output" / "estimation_text.json"
OUT_LOG = PAPER / "output" / "estimation_text_log.txt"
MACROS = PAPER / "tables" / "est_text_macros.tex"

MIN_PAST = 4                 # DJ-hist and Kou-SEJ-P need >= 4 prior announcements (results_price.MIN_PAST)
DEGENERATE_RATE = 1000.0     # a rate above 1000 (mean jump below 0.1%) marks a near-degenerate sign split
ETA1_FLOOR = 1.5             # floor of recent_price.scaled_law
SPLITS = ("dev", "holdout", "all")
TAG = {"dev": "Dev", "holdout": "Hold", "all": "All"}

LINES: list[str] = []


def log(msg: str) -> None:
    LINES.append(msg)
    print(msg, flush=True)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class Macros:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []

    def add(self, name: str, value: str, desc: str) -> None:
        assert name.isalpha() and name.startswith("Est"), name
        assert name not in {n for n, _, _ in self.items}, name
        v = str(value)
        if len(v) > 1 and v[0] == "-" and v[1].isdigit():
            v = r"\ensuremath{-}" + v[1:]
        self.items.append((name, v, desc))

    def write(self, path: Path) -> None:
        out = [f"% Written by {SCRIPT} -- do not edit by hand.  Numbers quoted in Section 6 and Appendix C that",
               "% tables/est_macros.tex does not carry (output/estimation_text.json).  Input by sections/06_estimation.tex."]
        out += [f"\\newcommand{{\\{n}}}{{{v}}}% {d}" for n, v, d in self.items]
        path.write_text("\n".join(out) + "\n", encoding="utf-8")


def f(x, nd=1) -> str:
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fi(x) -> str:
    return f"{int(x):,}"


def pct(a, b, nd=1) -> str:
    return f(100.0 * a / b, nd) if b else "--"


def split_mask(df: pd.DataFrame, s: str) -> np.ndarray:
    if s == "dev":
        return df["is_dev"].to_numpy(bool)
    if s == "holdout":
        return df["is_holdout"].to_numpy(bool)
    return (df["is_dev"] | df["is_holdout"]).to_numpy(bool)


# ------------------------------------------------------------------------------------------------ (a) histories
def histories(M: Macros) -> dict:
    ev = pd.read_parquet(EVENTS, columns=["event_id", "is_dev", "is_holdout", "in_sample", "realized_log_move",
                                          "n_past"])
    ev = ev[ev["in_sample"] & ev["realized_log_move"].notna()]
    out = {}
    for s in SPLITS:
        d = ev[split_mask(ev, s)]
        h = d[d["n_past"] >= MIN_PAST]["n_past"]
        out[s] = dict(events=int(len(d)), events_npast_ge4=int(len(h)), share_npast_ge4=len(h) / len(d),
                      npast_median=float(h.median()), npast_p10=float(h.quantile(0.10)),
                      npast_p90=float(h.quantile(0.90)), npast_max=int(h.max()))
        t = TAG[s]
        M.add(f"EstNpastMed{t}", f"{h.median():.0f}", f"median n_past of primary-sample events with n_past >= 4, {s}")
        M.add(f"EstNpastMax{t}", fi(h.max()), f"largest n_past of primary-sample events, {s}")
        M.add(f"EstNpastShare{t}", pct(len(h), len(d), 0), f"percent of primary-sample events with n_past >= 4, {s}")
        log(f"(a) {s}: {len(d):,} primary-sample events with a move, {len(h):,} with n_past >= 4 "
            f"({100 * len(h) / len(d):.1f}%), n_past median {h.median():.0f} (p10 {h.quantile(.1):.0f}, "
            f"p90 {h.quantile(.9):.0f}, max {h.max()})")
    return out


# ------------------------------------------------------------------------------------------------ (b) pricing inputs
def pricing_inputs(M: Macros) -> dict:
    E = pd.read_parquet(RES_EVENTS)
    S = json.loads(RES_SUMMARY.read_text(encoding="utf-8"))
    st = S["settings"]
    assert S["complete"]["dev"]["complete"] and S["complete"]["holdout"]["complete"], "pricing incomplete"
    out = {"spec_hash": S.get("spec_hash"), "settings_used": {k: st[k] for k in (
        "calib_tol", "calib_max_nfev", "pool_min", "prereg_p_bounds", "prereg_eta1_min", "min_past")}}
    # settings quoted in the text
    M.add("EstCalTolExp", f"{round(math.log10(st['calib_tol'])):d}",
          "exponent of the tolerance of an exact Kou-SEJ-Q calibration (max abs IV residual < 10^x)")
    M.add("EstCalPoolMin", fi(st["pool_min"]), "minimum number of standardized moves of a pooled shape")
    M.add("EstRegPLo", f"{st['prereg_p_bounds'][0]:.2f}", "lower bound of p, pre-registered variant")
    M.add("EstRegPHi", f"{st['prereg_p_bounds'][1]:.2f}", "upper bound of p, pre-registered variant")
    M.add("EstRegEtaMin", f"{st['prereg_eta1_min']:.1f}", "lower bound of eta1, pre-registered variant")
    M.add("EstCalMaxNfev", fi(st["calib_max_nfev"]), "maximum function evaluations of the calibration")
    # floors of the pricing estimator, read off recent_price.scaled_law itself (a huge variance drives both rates
    # to their floors)
    from recent_price import scaled_law
    _, f1, f2 = scaled_law(0.5, 1.0, 1.0, 1e12)
    assert abs(f1 - ETA1_FLOOR) < 1e-12, f1
    M.add("EstKPEtaOneFloor", f"{f1:.1f}", "floor of eta1 in the pricing estimator (recent_price.scaled_law)")
    M.add("EstKPEtaTwoFloorExp", f"{round(math.log10(f2)):d}", "exponent of the floor of eta2 in the pricing estimator")
    M.add("EstDegenRate", fi(DEGENERATE_RATE), "rate above which a sign-split law counts as near-degenerate")
    out["floors"] = dict(eta1=f1, eta2=f2)

    for s in SPLITS:
        t = TAG[s]
        d = E[split_mask(E, s)].copy()
        r: dict = {"events": int(len(d))}
        M.add(f"EstMainEvents{t}", fi(len(d)), f"main-study events with a kept quote, {s}")
        # ---- Kou-SEJ-P
        sp = d["status_Kou-SEJ-P"]
        n_hist = int((d["n_past"] >= MIN_PAST).sum())
        ok = d[sp == "ok"]
        nonpos = int((sp == "var_P_le_0").sum())
        rate_max = np.maximum(ok["eta1P"], ok["eta2P"])
        degen = int((rate_max > DEGENERATE_RATE).sum())
        floor1 = int((ok["eta1P"] <= ETA1_FLOOR + 1e-9).sum())
        ratio_var = (ok["var_P"] / ok["hist_sigma_J"] ** 2).to_numpy()
        r["kou_p"] = dict(events_npast_ge4=n_hist, priced=int(len(ok)), var_le_0=nonpos,
                          share_var_le_0_of_npast_ge4=nonpos / n_hist if n_hist else None,
                          no_sigma_hv=int((sp == "no_sigma_hv").sum()), n_past_lt_4=int((sp == "n_past_lt_4").sum()),
                          median_p=float(ok["pP"].median()), median_eta1=float(ok["eta1P"].median()),
                          median_eta2=float(ok["eta2P"].median()), median_sdZ=float(ok["sdZ_P"].median()),
                          median_EabsZ=float(ok["EabsZ_P"].median()), degenerate=degen,
                          share_degenerate=degen / len(ok), eta1_at_floor=floor1,
                          median_var_corrected_over_raw=float(np.median(ratio_var)),
                          p10_var_corrected_over_raw=float(np.quantile(ratio_var, 0.10)))
        M.add(f"EstKPPriced{t}", fi(len(ok)), f"events priced by Kou-SEJ-P, {s}")
        M.add(f"EstKPHistN{t}", fi(n_hist), f"events with n_past >= 4, {s}")
        M.add(f"EstKPNonPos{t}", fi(nonpos), f"events with n_past >= 4 whose corrected prior second moment <= 0, {s}")
        M.add(f"EstKPNonPosPct{t}", pct(nonpos, n_hist), f"same, percent of the events with n_past >= 4, {s}")
        M.add(f"EstKPMedP{t}", f"{ok['pP'].median():.2f}", f"median p_E of the Kou-SEJ-P law, {s}")
        M.add(f"EstKPMedEtaOne{t}", f(ok["eta1P"].median()), f"median eta1 of the Kou-SEJ-P law, {s}")
        M.add(f"EstKPMedEtaTwo{t}", f(ok["eta2P"].median()), f"median eta2 of the Kou-SEJ-P law, {s}")
        M.add(f"EstKPMedSd{t}", f(100 * ok["sdZ_P"].median(), 2), f"median sd(Z) of the Kou-SEJ-P law (%), {s}")
        M.add(f"EstKPDegen{t}", fi(degen), f"Kou-SEJ-P laws with a rate above 1000, {s}")
        M.add(f"EstKPDegenPct{t}", pct(degen, len(ok)), f"same, percent of the priced events, {s}")
        M.add(f"EstKPVarRatio{t}", f"{np.median(ratio_var):.2f}",
              f"median corrected prior variance over the mean squared prior move (Kou-SEJ-P over DJ-hist), {s}")
        log(f"(b) {s} Kou-SEJ-P: {len(ok):,} priced of {n_hist:,} with n_past >= 4 ({nonpos} corrected second moment "
            f"<= 0); median p {ok['pP'].median():.3f}, eta1 {ok['eta1P'].median():.1f}, eta2 {ok['eta2P'].median():.1f}, "
            f"sd(Z) {100 * ok['sdZ_P'].median():.2f}%; rate > {DEGENERATE_RATE:g}: {degen} ({100 * degen / len(ok):.2f}%); "
            f"eta1 at floor: {floor1}; median var_P / hist_sigma_J^2 {np.median(ratio_var):.3f} "
            f"(p10 {np.quantile(ratio_var, .1):.3f})")
        # ---- Kou-SEJ-Q calibration
        sq = d["status_Kou-SEJ-Q"]
        att = d[sq.isin(["ok", "ok_calib_not_exact"])]
        exact = att[att["calib_ok"].astype(bool)]
        res = np.maximum(att["calib_resid1"].abs(), att["calib_resid2"].abs()).to_numpy()
        src = att["shape_src_Q"].value_counts().to_dict()
        ex_pos = exact[exact["dj_sigma_J2"] > 0]
        ratio_J = (ex_pos["J2_Q"] / ex_pos["dj_sigma_J2"]).to_numpy()
        bgpos = exact[exact["dj_sigma_bg2"] > 0]
        ratio_bg = (bgpos["sig_bg_Q"] / bgpos["dj_sigma_bg"]).to_numpy()
        by_src = {}
        for k in ("firm", "pooled", "symmetric"):
            g = ex_pos[ex_pos["shape_src_Q"] == k]
            by_src[k] = dict(n=int(len(g)), median_J2_ratio=float(np.median(g["J2_Q"] / g["dj_sigma_J2"]))
                             if len(g) else None)
        r["kou_q"] = dict(attempted=int(len(att)), exact=int(len(exact)), share_exact=len(exact) / len(att),
                          resid_quantiles_vol_points={q: float(100 * np.quantile(res, q)) for q in (0.5, 0.9, 0.99, 1.0)},
                          shape_source=src, shape_source_share={k: v / len(att) for k, v in src.items()},
                          median_J2_calibrated_over_decomposition=float(np.median(ratio_J)),
                          p10_J2_ratio=float(np.quantile(ratio_J, 0.10)), p90_J2_ratio=float(np.quantile(ratio_J, 0.90)),
                          median_bg_calibrated_over_decomposition=float(np.median(ratio_bg)),
                          J2_ratio_by_shape_source=by_src,
                          median_sigma_J_Q=float(np.sqrt(ex_pos["J2_Q"]).median()),
                          median_sigma_J_decomposition=float(ex_pos["dj_sigma_J"].median()))
        M.add(f"EstCalAtt{t}", fi(len(att)), f"events with a Kou-SEJ-Q calibration (decomposition pair), {s}")
        M.add(f"EstCalExact{t}", fi(len(exact)), f"exact Kou-SEJ-Q calibrations, {s}")
        M.add(f"EstCalExactPct{t}", pct(len(exact), len(att)), f"percent exact Kou-SEJ-Q calibrations, {s}")
        M.add(f"EstCalResNinetyNine{t}", f(100 * np.quantile(res, 0.99), 2),
              f"99th percentile of the larger ATM IV residual (vol points), {s}")
        for k, nm in (("firm", "Firm"), ("pooled", "Pool"), ("symmetric", "Sym")):
            M.add(f"EstCalShape{nm}Pct{t}", pct(src.get(k, 0), len(att), 0),
                  f"percent of Kou-SEJ-Q calibrations with the {k} announcement shape, {s}")
        M.add(f"EstCalJRatio{t}", f"{np.median(ratio_J):.2f}",
              f"median calibrated announcement variance over the decomposition variance (exact, sJ2 > 0), {s}")
        M.add(f"EstCalJRatioLo{t}", f"{np.quantile(ratio_J, 0.10):.2f}", f"10th percentile of the same ratio, {s}")
        M.add(f"EstCalJRatioHi{t}", f"{np.quantile(ratio_J, 0.90):.2f}", f"90th percentile of the same ratio, {s}")
        M.add(f"EstCalBgRatio{t}", f"{np.median(ratio_bg):.3f}",
              f"median calibrated background sigma over the decomposition background sigma, {s}")
        M.add(f"EstCalSigJ{t}", f(100 * np.sqrt(ex_pos["J2_Q"]).median(), 2),
              f"median calibrated announcement sd (%), {s}")
        M.add(f"EstCalSigJDJ{t}", f(100 * ex_pos["dj_sigma_J"].median(), 2),
              f"median decomposition announcement sd on the same events (%), {s}")
        log(f"(b) {s} Kou-SEJ-Q: {len(exact):,} exact of {len(att):,} ({100 * len(exact) / len(att):.1f}%); residual "
            f"quantiles (vol pts) " + ", ".join(f"{q}: {100 * np.quantile(res, q):.2e}" for q in (0.5, 0.9, 0.99, 1.0))
            + f"; shape source {src}; median J2_Q/dj_J2 {np.median(ratio_J):.3f} [p10 {np.quantile(ratio_J, .1):.3f}, "
            f"p90 {np.quantile(ratio_J, .9):.3f}]; by source " + ", ".join(
                f"{k}: {v['median_J2_ratio']:.3f} (n={v['n']})" for k, v in by_src.items() if v["n"])
            + f"; median sig_bg_Q/dj_sigma_bg {np.median(ratio_bg):.4f}")
        # ---- pre-registered variant
        sr = d["status_Kou-SEJ-Q-prereg"]
        pr = d[sr.isin(["ok", "ok_clipped"])]
        clipped = int((pr["skew_flag"] == "clipped").sum())
        cl = pr[pr["skew_flag"] == "clipped"]
        steeper = int((cl["skew_b_mkt"] < cl["skew_b_model"]).sum())   # market slope more negative than the model's
        p_lo_hit = int((pr["p_prereg"] <= 0.05 + 1e-6).sum())
        p_hi_hit = int((pr["p_prereg"] >= 0.95 - 1e-6).sum())
        r["prereg"] = dict(priced=int(len(pr)), clipped=clipped, share_clipped=clipped / len(pr),
                           clipped_market_steeper=steeper,
                           median_slope_market_clipped=float(cl["skew_b_mkt"].median()),
                           median_slope_model_clipped=float(cl["skew_b_model"].median()),
                           median_p=float(pr["p_prereg"].median()),
                           median_p_ok=float(pr.loc[pr["skew_flag"] == "ok", "p_prereg"].median()),
                           median_p_clipped=float(pr.loc[pr["skew_flag"] == "clipped", "p_prereg"].median()),
                           p_at_upper_bound=p_hi_hit, p_at_lower_bound=p_lo_hit,
                           skew_kind=pr["skew_kind"].value_counts().to_dict(),
                           dj_sigma_J2_le_0=int((sr == "dj_sigma_J2_le_0").sum()),
                           dj_sigma_bg2_le_0=int((sr == "dj_sigma_bg2_le_0").sum()))
        M.add(f"EstRegPriced{t}", fi(len(pr)), f"events priced by Kou-SEJ-Q-prereg, {s}")
        M.add(f"EstRegClipped{t}", fi(clipped), f"Kou-SEJ-Q-prereg skew fits clipped, {s}")
        M.add(f"EstRegClippedPct{t}", pct(clipped, len(pr), 0), f"percent clipped, {s}")
        M.add(f"EstRegSteepPct{t}", pct(steeper, clipped, 0),
              f"percent of clipped fits in which the market skew slope is more negative than the closest model's, {s}")
        M.add(f"EstRegMedP{t}", f"{pr['p_prereg'].median():.2f}", f"median p of Kou-SEJ-Q-prereg, {s}")
        M.add(f"EstRegPHiPct{t}", pct(p_hi_hit, len(pr), 0), f"percent of Kou-SEJ-Q-prereg fits with p at the upper bound, {s}")
        log(f"(b) {s} Kou-SEJ-Q-prereg: {len(pr):,} priced, {clipped:,} clipped ({100 * clipped / len(pr):.1f}%); "
            f"median p {pr['p_prereg'].median():.3f} (ok {r['prereg']['median_p_ok']:.3f}, clipped "
            f"{r['prereg']['median_p_clipped']:.3f}); clipped with the market slope steeper: {steeper} (median slope "
            f"market {cl['skew_b_mkt'].median():.4f}, model {cl['skew_b_model'].median():.4f}); "
            f"p at upper bound {p_hi_hit}, at lower bound {p_lo_hit}; "
            f"skew kind {r['prereg']['skew_kind']}")
        out[s] = r
    # consistency with the pricer's own summary
    for s in ("dev", "holdout"):
        kq = S["by_split"][s]["kou_q_calibration"]
        assert kq["attempted"] == out[s]["kou_q"]["attempted"] and kq["exact"] == out[s]["kou_q"]["exact"], s
        # the pricer counts the shape source over every event, including those without a decomposition pair
        src_all = E.loc[split_mask(E, s), "shape_src_Q"].value_counts().to_dict()
        assert kq["shape_source"] == src_all, (s, kq["shape_source"], src_all)
        assert S["by_split"][s]["prereg_skew"]["flag"].get("clipped", 0) == out[s]["prereg"]["clipped"], s
    log("(b) attempted / exact / shape-source / clipped counts agree with output/results_price_summary.json")
    return out


# ------------------------------------------------------------------------------------------------ (c) delta method
def delta_method(M: Macros) -> dict:
    from kousej.bench import bs_greeks
    J = json.loads(MC_JSON.read_text(encoding="utf-8"))["twoexp"]
    D = J["design"]
    T1, T2, sbg, r, S0, K = D["T1"], D["T2"], D["sigma_bg"], D["r"], D["S0"], D["K"]
    A = T1 * T2 / (T2 - T1)
    rows = []
    for sj in D["sigma_J"]:
        cell = J["results"][f"{sj:g}"] if f"{sj:g}" in J["results"] else J["results"][str(sj)]
        J2 = sj ** 2
        iv = [math.sqrt(sbg ** 2 + J2 / T) for T in (T1, T2)]
        assert abs(iv[0] - cell["iv1_true"]) < 1e-10 and abs(iv[1] - cell["iv2_true"]) < 1e-10
        cv, pv = [], []
        for T, s_ in zip((T1, T2), iv):
            gc = bs_greeks(S0, K, T, r, 0.0, s_, "call")
            gp = bs_greeks(S0, K, T, r, 0.0, s_, "put")
            cv.append(float(gc["price"]) / float(gc["vega"]))   # d IV per unit relative mid error, call
            pv.append(float(gp["price"]) / float(gp["vega"]))   # same, put
        for sp in D["spreads"]:
            var_eps = sp ** 2 / 12.0                              # uniform on +-sp/2
            # sigma_J^2 = A (IV1^2 - IV2^2);  d(IV^2) = 2 IV dIV;  dIV = (P/vega) eps
            v1 = (2 * A) ** 2 * var_eps * sum((iv[i] * cv[i]) ** 2 for i in (0, 1))
            v2 = (2 * A) ** 2 * var_eps * sum(iv[i] ** 2 * (cv[i] ** 2 + pv[i] ** 2) / 4.0 for i in (0, 1))
            mc = cell["spreads"][f"{sp:g}"] if f"{sp:g}" in cell["spreads"] else cell["spreads"][str(sp)]
            se1, se2 = mc["1 quote"]["sigma_J2"]["rel_se"], mc["2 quotes"]["sigma_J2"]["rel_se"]
            neg1 = mc["1 quote"]["sigma_J2"]["share_negative"]
            rows.append(dict(sigma_J=sj, spread=sp, lin_rel_se_1=math.sqrt(v1) / J2, mc_rel_se_1=se1,
                             lin_rel_se_2=math.sqrt(v2) / J2, mc_rel_se_2=se2, mc_share_negative_1=neg1,
                             lin_prob_negative_1=float(norm.cdf(-J2 / math.sqrt(v1)))))
    R = pd.DataFrame(rows)
    R["ratio1"] = R.lin_rel_se_1 / R.mc_rel_se_1
    R["ratio2"] = R.lin_rel_se_2 / R.mc_rel_se_2
    small = R[R.mc_share_negative_1 < 0.01]
    out = dict(definition="sigma_J^2 = A (IV1^2 - IV2^2), A = T1 T2/(T2 - T1); dIV_i = (P_i/vega_i) eps_i with eps_i "
                          "uniform on +-s/2 (variance s^2/12), independent across expirations; one quote: the ATM call; "
                          "two quotes: the mean of the call and put IVs, each with its own error; SE = 2 A sqrt(var_eps "
                          "sum_i IV_i^2 (P_i/vega_i)^2) for one quote",
               cells=R.to_dict(orient="records"),
               max_abs_rel_diff_1_all=float((R.ratio1 - 1).abs().max()),
               max_abs_rel_diff_2_all=float((R.ratio2 - 1).abs().max()),
               max_abs_rel_diff_1_small_neg=float((small.ratio1 - 1).abs().max()),
               max_abs_rel_diff_2_small_neg=float((small.ratio2 - 1).abs().max()),
               cells_small_neg=int(len(small)))
    base = R[(R.sigma_J == 0.04) & (R.spread == 0.05)].iloc[0]
    M.add("EstLinSEFourFive", f"{100 * base.lin_rel_se_1:.1f}", "delta-method SE/truth (%), sJ=0.04, spread 5%, 1 quote")
    M.add("EstLinSETwoFourFive", f"{100 * base.lin_rel_se_2:.1f}", "delta-method SE/truth (%), sJ=0.04, spread 5%, 2 quotes")
    M.add("EstLinMCFourFive", f"{100 * base.mc_rel_se_1:.1f}", "Monte Carlo SE/truth (%), sJ=0.04, spread 5%, 1 quote")
    M.add("EstLinMaxDiff", f"{100 * out['max_abs_rel_diff_1_all']:.1f}",
          "largest |delta-method SE / MC SE - 1| (%), one quote, all 12 cells")
    M.add("EstLinMaxDiffTwo", f"{100 * out['max_abs_rel_diff_2_all']:.1f}",
          "largest |delta-method SE / MC SE - 1| (%), two quotes, all 12 cells")
    worst = R.loc[(R.mc_share_negative_1 - R.lin_prob_negative_1).abs().idxmax()]
    M.add("EstLinNegLin", f"{100 * worst.lin_prob_negative_1:.1f}",
          "normal approximation of P(sigma_J^2 estimate < 0) (%), cell with the largest discrepancy")
    M.add("EstLinNegMC", f"{100 * worst.mc_share_negative_1:.1f}", "Monte Carlo share negative (%), same cell")
    for _, row in R.iterrows():
        log(f"(c) sJ={row.sigma_J:.2f} s={row.spread:.2f}: lin {100 * row.lin_rel_se_1:6.1f}% vs MC "
            f"{100 * row.mc_rel_se_1:6.1f}% (1 quote), lin {100 * row.lin_rel_se_2:6.1f}% vs MC "
            f"{100 * row.mc_rel_se_2:6.1f}% (2 quotes); P(neg) lin {100 * row.lin_prob_negative_1:5.1f}% vs MC "
            f"{100 * row.mc_share_negative_1:5.1f}%")
    log(f"(c) max |lin/MC - 1|: one quote {100 * out['max_abs_rel_diff_1_small_neg']:.1f}% over {len(small)} cells with "
        f"< 1% negative estimates ({100 * out['max_abs_rel_diff_1_all']:.1f}% over all 12); two quotes "
        f"{100 * out['max_abs_rel_diff_2_small_neg']:.1f}% ({100 * out['max_abs_rel_diff_2_all']:.1f}%)")
    return out


# ------------------------------------------------------------------------------------------------ (d) design constants
def design_constants(M: Macros) -> dict:
    """Design constants of the Monte Carlo studies, read from output/estimation_mc.json so that the text quotes
    the values that were simulated."""
    J = json.loads(MC_JSON.read_text(encoding="utf-8"))
    th, de, te, ml = J["threshold"]["designs"], J["delaw"], J["twoexp"]["design"], J["mle"]
    g, k, a = th["gauss"], th["kou"], th["announce"]
    tr, ct = de["truth"], de["contamination"]
    M.add("EstDesThSd", f"{100 * g['sigma_daily']:.0f}", "daily sd of the jump-free threshold design (%)")
    M.add("EstDesKouSigma", f"{k['sigma']:.2f}", "Kou design sigma")
    M.add("EstDesKouLamDay", f"{k['lam_day']:.1f}", "Kou design intensity per trading day")
    M.add("EstDesKouLamYear", f"{k['lam_true_per_year']:.1f}", "Kou design intensity per year")
    M.add("EstDesKouP", f"{k['p']:.1f}", "Kou design p")
    M.add("EstDesKouEtaOne", f"{k['eta1']:.0f}", "Kou design eta1")
    M.add("EstDesKouEtaTwo", f"{k['eta2']:.0f}", "Kou design eta2")
    M.add("EstDesAnnGauss", f"{a['n'] - round(a['share_event_days'] * a['n']):d}", "ordinary days of design (iii)")
    M.add("EstDesAnnEvents", f"{round(a['share_event_days'] * a['n']):d}", "announcement days of design (iii)")
    M.add("EstDesAnnSd", f"{100 * a['ann_sd']:.0f}", "sd of the announcement jump of design (iii) (%)")
    M.add("EstDesDeP", f"{tr['p']:.2f}", "p_E of the DE-law design")
    M.add("EstDesDeEtaOne", f"{tr['eta1']:.0f}", "eta_1,E of the DE-law design")
    M.add("EstDesDeEtaTwo", f"{tr['eta2']:.0f}", "eta_2,E of the DE-law design")
    M.add("EstDesDeSd", f"{100 * tr['sdZ']:.2f}", "sd(Z) of the DE-law design (%)")
    M.add("EstDesDeUp", f"{100 * tr['mean_up']:.2f}", "mean up move of the DE-law design (%)")
    M.add("EstDesDeDown", f"{100 * tr['mean_down']:.2f}", "mean down move of the DE-law design (%)")
    M.add("EstDesContK", f"{ct['k']:d}", "trading days of diffusion in the contaminated design")
    M.add("EstDesContSigmaD", f"{100 * ct['sigma_d']:.0f}", "daily diffusion sd of the contaminated design (%)")
    M.add("EstDesTwoTOne", f"{te['T1_days']:d}", "shorter maturity of the two-expiry design (trading days)")
    M.add("EstDesTwoTTwo", f"{te['T2_days']:d}", "longer maturity of the two-expiry design (trading days)")
    M.add("EstDesTwoSigma", f"{te['sigma_bg']:.2f}", "background sigma of the two-expiry design")
    M.add("EstDesTwoRate", f"{te['r']:.2f}", "interest rate of the two-expiry design")
    M.add("EstDesMleGridSpacing", f"{ml['dr'] * 1e4:.1f}", "spacing of the FFT grid of the likelihood (x 1e-4)")
    M.add("EstDesMleMaxiter", fi(ml["nm_maxiter"]), "Nelder-Mead iteration limit")
    dc = ml["density_checks"]
    M.add("EstDesMleDensErr", f"{dc['kou_direct_vs_fft_max_rel_err'] * 1e5:.1f}",
          "largest relative error of the FFT density against direct inversion at seven points (x 1e-5)")
    return dict(threshold=th, delaw_truth=tr, contamination=ct, twoexp=te,
                mle=dict(nfft=ml["nfft"], dr=ml["dr"], nm_maxiter=ml["nm_maxiter"], density_checks=dc))


def clash_check(path: Path) -> dict:
    mine = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", path.read_text(encoding="utf-8")))
    files = [PAPER / "sections" / "notation.tex", PAPER / "main.tex"] + sorted((PAPER / "tables").glob("*macros*.tex"))
    clashes = {}
    for fpath in files:
        if fpath.resolve() == path.resolve() or not fpath.exists():
            continue
        txt = fpath.read_text(encoding="utf-8", errors="replace")
        defs = set(re.findall(r"\\(?:newcommand|providecommand|renewcommand|def)\*?\{?\\([A-Za-z]+)", txt))
        defs |= set(re.findall(r"\\DeclareMathOperator\*?\{\\([A-Za-z]+)\}", txt))
        both = sorted(mine & defs)
        if both:
            clashes[fpath.relative_to(PAPER).as_posix()] = both
    return clashes


def premium_statements(ef: dict) -> dict:
    """Statements that Sections 6.3, 6.4 and 6.7 and Appendix C make in words about the post-freeze, exploratory
    analyses of output/estimation_firms.json (the clock and the placebos of the premium ratio, the firm-matched AIC
    simulation, the option-implied predictive law).  Every entry must be True; main() stops otherwise."""
    pm, ck, pl = ef["premium"], ef["premium"]["clock"], ef["premium"]["placebo"]
    S2 = ("dev", "holdout")
    st = {}
    # 6.7: the trading clock lowers the ratio and raises the share of negative decompositions in both samples
    st["trading_clock_lowers_ratio"] = all(ck["overall"][s]["ratio"] < pm["overall"][s]["ratio"] for s in S2)
    st["trading_clock_raises_negative_share"] = all(
        ck["overall"][s]["share_J2_negative"] > pm["overall"][s]["share_J2_negative"] for s in S2)
    st["trading_clock_smaller_for_most_events"] = ck["share_trading_below_calendar"] > 0.5
    st["trading_clock_raises_T1_over_gap_for_most_pairs"] = ck["share_ratio_T1_over_gap_trading_above_calendar"] > 0.5
    # 6.7: the holdout interval with week clusters on the trading clock contains one; every development interval
    # excludes one
    w = ck["week_clusters"]
    st["holdout_trading_week_interval_contains_one"] = w["trading"]["holdout"]["lo"] <= 1.0 <= w["trading"]["holdout"]["hi"]
    st["holdout_calendar_week_interval_excludes_one"] = w["calendar"]["holdout"]["lo"] > 1.0
    st["dev_intervals_exclude_one"] = all(d["lo"] > 1.0 for d in (pm["overall"]["dev"], ck["overall"]["dev"],
                                                                 w["calendar"]["dev"], w["trading"]["dev"]))
    st["week_intervals_wider_than_event_intervals"] = all(
        w[c][s]["hi"] - w[c][s]["lo"] > e[s]["hi"] - e[s]["lo"]
        for c, e in (("calendar", pm["overall"]), ("trading", ck["overall"])) for s in S2)
    # 6.7: both placebos are positive on average on both clocks in both samples; R - 1 on the events of each
    # placebo exceeds the placebo in the development sample and falls short of it in the holdout, on both clocks
    st["placebos_positive"] = all(pl[k][c][s]["ratio"] > 0 for k in ("post", "bg") for c in ("calendar", "trading")
                                  for s in S2)
    st["dev_excess_above_both_placebos"] = all(
        pl[k]["R_same_events"][c]["dev"]["ratio"] - 1 > pl[k][c]["dev"]["ratio"]
        for k in ("post", "bg") for c in ("calendar", "trading"))
    st["holdout_excess_below_both_placebos"] = all(
        pl[k]["R_same_events"][c]["holdout"]["ratio"] - 1 < pl[k][c]["holdout"]["ratio"]
        for k in ("post", "bg") for c in ("calendar", "trading"))
    st["most_holdout_placebo1_values_positive"] = pl["post"]["calendar"]["holdout"]["share_J2_positive"] > 0.5
    # 6.7: placebo 1 rises across the VIX terciles of the development sample, and its top-minus-bottom difference
    # is smaller than that of the ratio
    v = pl["post"]["by_vix"]["calendar"]["dev"]
    st["dev_placebo1_rises_with_vix"] = v["1"]["ratio"] < v["2"]["ratio"] < v["3"]["ratio"]
    st["dev_placebo1_gradient_below_ratio_gradient"] = (
        0 < pl["post"]["vix_high_minus_low"]["calendar"]["dev"]["ratio"]
        < ck["vix_high_minus_low"]["calendar"]["dev"]["ratio"])
    # 6.3 and C.3: the firm-matched AIC simulation; the observed DE share of the development firms is closer to the
    # DE truth than to the Gaussian truth, and that of the holdout firms closer to the Gaussian truth
    ok_sim = True
    for s, closer in (("dev", "DE"), ("holdout", "Gaussian")):
        fm = ef["pooled"][s]["firms"]
        obs, sim = fm["aic_share"]["DE"], fm["aic_sim"]["picks"]
        d_de, d_g = abs(obs - sim["DE"]["DE"]), abs(obs - sim["Gaussian"]["DE"])
        ok_sim &= (d_de < d_g) if closer == "DE" else (d_g < d_de)
    st["aic_sim_dev_closer_to_DE_holdout_closer_to_Gaussian"] = bool(ok_sim)
    fh = ef["pooled"]["holdout"]["firms"]
    st["aic_holdout_observed_DE_below_gaussian_truth"] = (
        fh["aic_share"]["DE"] < fh["aic_sim"]["picks"]["Gaussian"]["DE"])
    # 6.4 and C.7: the option-implied Gaussian beats the corrected Gaussian in both samples (intervals exclude
    # zero), its holdout interval against the Gaussian contains zero, and in the holdout it scores below the t4 law
    q = {s: ef["predictive"]["samples"][s]["QG"] for s in S2}
    st["qgauss_beats_corrected_gaussian"] = all(q[s]["diff_vs_gauss_corrected"]["lo"] > 0 for s in S2)
    st["qgauss_holdout_vs_gaussian_contains_zero"] = q["holdout"]["lo"] <= 0 <= q["holdout"]["hi"]
    st["qgauss_dev_vs_gaussian_excludes_zero"] = q["dev"]["lo"] > 0
    st["qgauss_holdout_below_t4"] = q["holdout"]["diff_vs_T4"]["mean"] < 0
    st["corrected_gaussian_below_gaussian"] = all(
        ef["predictive"]["samples"][s]["GP"]["diff_vs_gauss"] < 0 for s in S2)
    return st


def main() -> None:
    t0 = time.time()
    M = Macros()
    log(f"{SCRIPT}: started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out = dict(script=SCRIPT, inputs=[p.relative_to(PAPER).as_posix() for p in (EVENTS, RES_EVENTS, RES_SUMMARY, MC_JSON)],
               definitions=dict(
                   histories="primary-sample events (events.parquet in_sample: at least one primary expiration) with a finite realized move; n_past is the "
                             "number of prior announcements of the same firm (sample_events.py)",
                   kou_p="results_events.parquet, status_Kou-SEJ-P; var_P is the diffusion-corrected prior second "
                         "moment mean(x^2 - sigma_hv^2 dd/252) of recent_price.hist_law, hist_sigma_J^2 the mean "
                         "squared prior move (DJ-hist); a law is near-degenerate when max(eta1, eta2) > 1000",
                   kou_q="results_events.parquet: calibrations attempted = status ok or ok_calib_not_exact; exact = "
                         "calib_ok (larger ATM IV residual < calib_tol); J2 ratio = J2_Q / dj_sigma_J2 over exact "
                         "calibrations with dj_sigma_J2 > 0; background ratio = sig_bg_Q / dj_sigma_bg (calendar clock)",
                   prereg="results_events.parquet: priced = status ok or ok_clipped; clipped = skew_flag 'clipped' "
                          "(no p in the admissible range matches the market's skew slope; the closest is used)"))
    # statements of Section 6 and Appendix C in words: after the spot-consistency screen of sample_events.py, the
    # firm-level data screen of estimate_firms.py flags no move ("none of the remaining moves exceeded that bound",
    # "flags none of the others"); stop if that no longer holds
    ef = json.loads((PAPER / "output" / "estimation_firms.json").read_text(encoding="utf-8"))
    n_flag = len(ef["premium"]["screen"]["flagged"])
    out["statement_checks"] = {"firm_level_screen_flags_no_move": n_flag == 0}
    log(f"statement check: the firm-level data screen flags {n_flag} moves (the text says none)")
    if n_flag:
        raise SystemExit("sections/06_estimation.tex (paragraph after the per-firm laws) and sections/C_estimation.tex "
                         "(prior sets) say that the firm-level data screen flags no move, but it flags "
                         f"{n_flag}; revise both sentences and this check")
    st = premium_statements(ef)
    out["statement_checks"].update(st)
    bad = [k for k, v in st.items() if not v]
    log("statement checks (Sections 6.3, 6.4, 6.7, Appendix C): " + ("all hold" if not bad else "FAIL: " + ", ".join(bad)))
    if bad:
        raise SystemExit("statements of sections/06_estimation.tex and sections/C_estimation.tex no longer hold: "
                         + ", ".join(bad) + "; revise the text and premium_statements()")
    out["histories"] = histories(M)
    out["pricing_inputs"] = pricing_inputs(M)
    out["two_expiry_delta_method"] = delta_method(M)
    out["design_constants"] = design_constants(M)
    M.write(MACROS)
    out["macro_clashes"] = clash_check(MACROS)
    log(f"macro clash check: {'none' if not out['macro_clashes'] else out['macro_clashes']}")
    out["n_macros"] = len(M.items)
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(jsonable(out), indent=1), encoding="utf-8")
    log(f"wrote {MACROS.relative_to(PAPER).as_posix()} ({len(M.items)} macros), "
        f"{OUT_JSON.relative_to(PAPER).as_posix()}; {out['runtime_s']} s")
    OUT_LOG.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    if out["macro_clashes"]:
        raise SystemExit("macro clash")


if __name__ == "__main__":
    main()
