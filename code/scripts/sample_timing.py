"""sample_timing.py -- the announcements without a timing flag: a diagnostic and a post-freeze sensitivity check.

Exploratory: written after the specification freeze and not pre-registered.  It changes no price, no parameter and
no pre-registered verdict; it only re-evaluates the frozen prices on a smaller set of announcements.

The design (output/preregistration.md; Section 7.2 of the paper) treats an announcement whose earnings-calendar row
has no timing flag as made after the close.  If such a report in fact came before the open, the pre-event snapshot
d_pre is a close after the release, and the pre-event quotes already reflect the news.  The script

  (1) compares the in-sample announcements (events.parquet, in_sample: a primary expiration after the spot rules)
      with an imputed timing with those whose timing is flagged, on three statistics that such a mis-timing moves:
        - the change of the at-the-money implied volatility of the nearest expiration from d_pre to d_post
          (atm_iv_pre_near - atm_iv_post_near, volatility points), which falls when the announcement lies between
          the two snapshots: its median, and the share of events in which it did not fall (<= 0);
        - the share of negative two-expiry decompositions (dj_negative among dj_available);
        - the root-mean-square realized move ln((S_post + D) / S_pre) (percent);
      and the median change by development-sample tercile of the spot (tercile_price), so that the contrast is not
      only a contrast of price levels;
  (2) repeats the headline evaluation of results_analysis.py without the imputed-timing announcements: the
      event-average RMSE of the nine models on the common sample under both metrics (the pre-registered
      vega-scaled error and the implied-volatility difference), the components and verdicts of P1 and P5 under the
      pre-registered rule, and the earnings variance premium ratio of equation (premium) on the in-sample
      announcements with a decomposition.  It uses the functions of results_analysis.py (load, masks, Sample,
      judge, overall, premium_block) and first checks that on the full sample they reproduce the values stored in
      output/results_summary.json (point estimates and intervals to 1e-6, verdicts exactly); it stops otherwise.

Statements that sections/07_data.tex and sections/D_data.tex make in words about these numbers are checked at the
end (STATEMENTS); the script stops if one no longer holds.

Reads   data/derived/results_priced.parquet, results_events.parquet, events.parquet (results_analysis.load and the
        when_imputed flag), output/results_summary.json
Writes  tables/sample_timing_macros.tex   \\providecommand{\\DatTim...}{...}: the numbers quoted in sections/07_data.tex
                                          and sections/D_data.tex (input by sections/07_data.tex)
        output/sample_timing.json         every number written above, the reproduction check and the statements
Run (from the paper folder): python code/scripts/sample_timing.py      (about a minute)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

import results_analysis as ra  # noqa: E402  (the evaluation functions of the main study, used unchanged)

T0 = time.time()
ROOT = kd.PAPER_DIR
OUT = kd.OUTPUT_DIR
TAB = kd.TABLES_DIR
F_EVENTS = kd.DATA_DERIVED / "events.parquet"
F_SUMMARY = OUT / "results_summary.json"
F_JSON = OUT / "sample_timing.json"
F_MACROS = TAB / "sample_timing_macros.tex"
HEADER = ("% Written by code/scripts/sample_timing.py -- do not edit by hand.  Input by sections/07_data.tex.\n"
          "% Post-freeze, not pre-registered: the announcements without a timing flag (diagnostic and sensitivity "
          "check).")
TOL = 1e-6                 # reproduction tolerance (results_summary.json stores six decimals)
EVAL_SPLITS = ("dev", "holdout")
PREDS = ("P1", "P5")

MACROS: dict[str, str] = {}
NUMBERS: dict = {}


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def mac(name: str, value: str, raw=None) -> None:
    if not re.fullmatch(r"DatTim[A-Za-z]+", name):
        raise ValueError(f"macro name must be DatTim + letters: {name}")
    if re.fullmatch(r"-[\d.,]+", value):
        value = "$-$" + value[1:]
    if name in MACROS and MACROS[name] != value:
        raise ValueError(f"macro {name} defined twice with different values")
    MACROS[name] = value
    NUMBERS[name] = raw if raw is not None else value


def fint(x) -> str:
    return f"{int(round(float(x))):,}"


def fnum(x, nd=1) -> str:
    s = f"{float(x):.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def fpct(x, nd=1) -> str:
    return fnum(100.0 * float(x), nd)


# ------------------------------------------------------------------------------------------------ (1) diagnostic
def diagnostic(EV: pd.DataFrame) -> dict:
    s = EV[EV.in_sample.astype(bool)].copy()
    s["fall"] = (s.atm_iv_pre_near - s.atm_iv_post_near) * 100.0
    s["grp"] = np.where(s.when_imputed.astype(bool), "imputed", "flagged")

    def stats(g: pd.DataFrame) -> dict:
        f = g.fall.dropna()
        dj = g[g.dj_available.astype(bool)]
        mv = g.realized_log_move.dropna()
        return dict(n=int(len(g)), n_fall=int(len(f)), fall_median=float(f.median()),
                    no_fall_share=float((f <= 0).mean()), n_dj=int(len(dj)),
                    dj_negative_share=float(dj.dj_negative.astype(bool).mean()), n_move=int(len(mv)),
                    rms_move=float(np.sqrt(np.mean(mv.to_numpy(float) ** 2))))

    out = {k: stats(g) for k, g in s.groupby("grp")}
    out["flagged_by_kind"] = {k: stats(g) for k, g in s[s.grp == "flagged"].groupby("when_kind")}
    out["fall_median_by_price_tercile"] = {
        str(int(t)): {k: float(g.fall.dropna().median()) for k, g in gt.groupby("grp")}
        for t, gt in s.groupby("tercile_price")}
    out["n_in_sample"] = int(len(s))
    return out


# ------------------------------------------------------------------------------------------------ (2) evaluation
def var_of(m: str) -> str:
    return "primary" if m == "Kou-SEJ-Q" else ("literal" if m == "Kou-SEJ-Q-prereg" else "both")


def components(S, P, metric: str) -> list[dict]:
    """The P1 and P5 components of results_analysis.predictions_block, with its rules (kinds, bounds, variants)."""
    pre, post = ra.METRICS[metric]["pre"], ra.METRICS[metric]["post"]
    C = []

    def add(pred, key, st, kind, a=0.0, b=None, var="both", n=None):
        C.append(dict(pred=pred, key=key, stat=st, kind=kind, a=a, b=b, var=var, n_events=S.n if n is None else n))

    for m in ra.JUMP4 + ["Kou-SEJ-Q-prereg"]:
        add("P1", f"pre_{m}", S.red(m, "BS-HV", pre=pre).scale(100), "ge", 30.0, var=var_of(m))
    for m in ra.JUMP4 + ["Kou-SEJ-Q-prereg"]:
        add("P1", f"post_{m}", P.red(m, "BS-HV", pre=post).scale(100), "within", -5.0, 5.0, var=var_of(m), n=P.n)
    add("P5", "dj", S.red("DJ-implied", "DJ-hist", pre=pre).scale(100), "gt")
    for m in ("Kou-SEJ-Q", "Kou-SEJ-Q-prereg"):
        add("P5", f"kou_{m}", S.red(m, "Kou-SEJ-P", pre=pre).scale(100), "gt", var=var_of(m))
    for c in C:
        c["verdict"] = ra.judge(c["stat"], c["kind"], c["a"], c["b"], c["n_events"])
    return C


def overall(C: list[dict]) -> dict:
    agg = {}
    for p in PREDS:
        agg[p] = ra.overall([c["verdict"] for c in C if c["pred"] == p and c["var"] in ("both", "primary")])
        agg[p + "_literal"] = ra.overall([c["verdict"] for c in C if c["pred"] == p and c["var"] in ("both", "literal")])
    return agg


def evaluate(O: pd.DataFrame, Mk: dict, keep: np.ndarray, EVp: pd.DataFrame, E: pd.DataFrame) -> dict:
    res: dict = {"errors": {}, "predictions": {}, "counts": {}}
    for s in EVAL_SPLITS:
        sm = ra.split_mask(O, s) & keep
        S = ra.Sample(O[Mk["common"] & sm], f"common_{s}")
        P = ra.Sample(O[Mk["post"] & sm], f"post_{s}")
        res["counts"][s] = dict(events=int(S.n), quotes=int(S.nq), post_events=int(P.n))
        res["errors"][s] = {m: dict(rmse_ev=S.rmse(m), rmse_vega_ev=S.rmse(m, pre="ev_")) for m in ra.MODELS}
        res["predictions"][s] = {}
        for metric, key in (("vega", "predictions"), ("iv", "predictions_iv")):
            C = components(S, P, metric)
            res["predictions"][s][key] = dict(components=C, overall=overall(C))
    R2: dict = {}
    ra.premium_block(EVp, E, R2, {})
    res["premium"] = {s: R2["premium"][s]["overall"] for s in EVAL_SPLITS}
    return res


def reproduce(full: dict, J: dict) -> dict:
    """Full-sample values of this script against output/results_summary.json."""
    diffs, bad = [], []
    for s in EVAL_SPLITS:
        for m in ra.MODELS:
            for k in ("rmse_ev", "rmse_vega_ev"):
                a, b = full["errors"][s][m][k], J["errors"][s]["models"][m][k]
                for f, x in (("pt", a.pt), ("lo", a.lo), ("hi", a.hi)):
                    d = abs(x - b[f])
                    diffs.append(d)
                    if d > TOL:
                        bad.append(f"{s} {m} {k} {f}: {x} vs {b[f]}")
        for key in ("predictions", "predictions_iv"):
            stored = {c["key"]: c for c in J[key][s]["components"] if c["pred"] in PREDS}
            mine = full["predictions"][s][key]
            for c in mine["components"]:
                o = stored.get(c["key"])
                if o is None:
                    bad.append(f"{s} {key} {c['key']}: not in results_summary.json")
                    continue
                for f, x in (("pt", c["stat"].pt), ("lo", c["stat"].lo), ("hi", c["stat"].hi)):
                    d = abs(x - o["stat"][f])
                    diffs.append(d)
                    if d > TOL:
                        bad.append(f"{s} {key} {c['key']} {f}: {x} vs {o['stat'][f]}")
                if c["verdict"] != o["verdict"]:
                    bad.append(f"{s} {key} {c['key']} verdict: {c['verdict']} vs {o['verdict']}")
            if len(stored) != len(mine["components"]):
                bad.append(f"{s} {key}: {len(stored)} stored P1/P5 components, {len(mine['components'])} here")
            for p, v in mine["overall"].items():
                if J[key][s]["overall"][p] != v:
                    bad.append(f"{s} {key} overall {p}: {v} vs {J[key][s]['overall'][p]}")
        a, b = full["premium"][s], J["premium"][s]["overall"]
        for f in ("ratio", "lo", "hi", "n"):
            d = abs(a[f] - b[f])
            diffs.append(d)
            if d > TOL:
                bad.append(f"{s} premium {f}: {a[f]} vs {b[f]}")
    return dict(comparisons=len(diffs), max_abs_diff=float(max(diffs)), failures=bad,
                verdict="pass" if not bad else "fail")


def jsonable(o):
    if isinstance(o, ra.Stat):
        return o.d()
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def existing_macro_names() -> set:
    names = set()
    pat = re.compile(r"\\(?:newcommand|providecommand|renewcommand|DeclareMathOperator\*?)\{?\\([A-Za-z]+)")
    for f in list(TAB.glob("*.tex")) + list((ROOT / "sections").glob("*.tex")) + [ROOT / "main.tex"]:
        if f.name == F_MACROS.name:
            continue
        names |= set(pat.findall(f.read_text(encoding="utf-8", errors="ignore")))
    return names


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    log(f"sample_timing.py start, script sha256 {kd.sha256_file(Path(__file__).resolve())[:12]}")
    EVall = pd.read_parquet(F_EVENTS)
    D = diagnostic(EVall)
    log(f"diagnostic: imputed {D['imputed']}, flagged {D['flagged']}")
    imputed_ids = set(EVall.loc[EVall.when_imputed.astype(bool), "event_id"].astype(int))

    O, E, EV, _ = ra.load()
    Mk = ra.masks(O)
    J = json.loads(F_SUMMARY.read_text(encoding="utf-8"))
    imp_q = O.event_id.astype(int).isin(imputed_ids).to_numpy()
    if not np.array_equal(imp_q, O.when_imputed.astype(bool).to_numpy()):
        raise SystemExit("when_imputed of results_priced.parquet differs from events.parquet")
    EV_x = EV[~EV.event_id.astype(int).isin(imputed_ids)]

    full = evaluate(O, Mk, np.ones(len(O), bool), EV, E)
    rep = reproduce(full, J)
    log(f"full-sample reproduction of results_summary.json: {rep['verdict']} ({rep['comparisons']} comparisons, "
        f"max abs diff {rep['max_abs_diff']:.2e})")
    if rep["verdict"] != "pass":
        raise SystemExit("the functions of results_analysis.py no longer reproduce output/results_summary.json; "
                         "re-run results_analysis.py first:\n  " + "\n  ".join(rep["failures"][:20]))
    excl = evaluate(O, Mk, ~imp_q, EV_x, E)
    log(f"without imputed timing: counts {excl['counts']}")

    # ---------------------------------------------------------------- macros: diagnostic
    di, df_ = D["imputed"], D["flagged"]
    mac("DatTimFallImp", fnum(di["fall_median"], 1), di["fall_median"])
    mac("DatTimFallFlag", fnum(df_["fall_median"], 1), df_["fall_median"])
    mac("DatTimNoFallImpPct", fpct(di["no_fall_share"], 0), di["no_fall_share"])
    mac("DatTimNoFallFlagPct", fpct(df_["no_fall_share"], 0), df_["no_fall_share"])
    mac("DatTimNegImpPct", fpct(di["dj_negative_share"], 1), di["dj_negative_share"])
    mac("DatTimNegFlagPct", fpct(df_["dj_negative_share"], 1), df_["dj_negative_share"])
    mac("DatTimRmsImpPct", fpct(di["rms_move"], 1), di["rms_move"])
    mac("DatTimRmsFlagPct", fpct(df_["rms_move"], 1), df_["rms_move"])
    mac("DatTimInSampleImp", fint(di["n"]))
    mac("DatTimInSampleFlag", fint(df_["n"]))
    fb = D["fall_median_by_price_tercile"]

    def frange(vals) -> str:
        lo, hi = fnum(min(vals), 1), fnum(max(vals), 1)
        return lo if lo == hi else f"{lo}--{hi}"

    mac("DatTimFallImpTerc", frange([fb[t]["imputed"] for t in fb]))
    mac("DatTimFallFlagTerc", frange([fb[t]["flagged"] for t in fb]))
    bk = D["flagged_by_kind"]
    mac("DatTimFallAMC", fnum(bk["AMC"]["fall_median"], 1), bk["AMC"]["fall_median"])
    mac("DatTimFallBMO", fnum(bk["BMO"]["fall_median"], 1), bk["BMO"]["fall_median"])

    # ---------------------------------------------------------------- macros: evaluation without imputed timing
    cf, cx = full["counts"], excl["counts"]
    n_all = sum(cf[s]["events"] for s in EVAL_SPLITS)
    n_imp = {s: cf[s]["events"] - cx[s]["events"] for s in EVAL_SPLITS}
    mac("DatTimCommonAll", fint(n_all))
    mac("DatTimCommonImp", fint(sum(n_imp.values())))
    mac("DatTimCommonImpDev", fint(n_imp["dev"]))
    mac("DatTimCommonImpHold", fint(n_imp["holdout"]))
    rd = []
    for s in EVAL_SPLITS:
        for m in ra.MODELS:
            for k in ("rmse_ev", "rmse_vega_ev"):
                rd.append(dict(split=s, model=m, metric=k, full=full["errors"][s][m][k].pt,
                               excl=excl["errors"][s][m][k].pt,
                               diff=excl["errors"][s][m][k].pt - full["errors"][s][m][k].pt))
    big = max(rd, key=lambda r: abs(r["diff"]))
    mac("DatTimRmseMaxDiff", fnum(abs(big["diff"]), 2), abs(big["diff"]))
    for m, tag in (("BS-HV", "BSHV"), ("DJ-hist", "DJhist"), ("DJ-implied", "DJimpl"), ("Kou-SEJ-P", "KouP"),
                   ("Kou-SEJ-Q", "KouQ")):
        for s, st in (("dev", "Dev"), ("holdout", "Hold")):
            mac(f"DatTimRmseVega{tag}{st}Full", fnum(full["errors"][s][m]["rmse_vega_ev"].pt, 2))
            mac(f"DatTimRmseVega{tag}{st}", fnum(excl["errors"][s][m]["rmse_vega_ev"].pt, 2))
    pdiff = []
    for s in EVAL_SPLITS:
        for key in ("predictions", "predictions_iv"):
            cfull = {c["key"]: c for c in full["predictions"][s][key]["components"]}
            for c in excl["predictions"][s][key]["components"]:
                o = cfull[c["key"]]
                pdiff.append(dict(split=s, metric=key, key=c["key"], full=o["stat"].pt, excl=c["stat"].pt,
                                  diff=c["stat"].pt - o["stat"].pt, verdict_full=o["verdict"],
                                  verdict_excl=c["verdict"]))
    pv = [r for r in pdiff if r["metric"] == "predictions"]
    bigp = max(pv, key=lambda r: abs(r["diff"]))
    mac("DatTimPredMaxDiff", fnum(abs(bigp["diff"]), 1), abs(bigp["diff"]))
    for s, st in (("dev", "Dev"), ("holdout", "Hold")):
        cx_ = {c["key"]: c for c in excl["predictions"][s]["predictions"]["components"]}
        cfu = {c["key"]: c for c in full["predictions"][s]["predictions"]["components"]}
        mac(f"DatTimPOneDJhist{st}Full", fnum(cfu["pre_DJ-hist"]["stat"].pt, 1))
        mac(f"DatTimPOneDJhist{st}", fnum(cx_["pre_DJ-hist"]["stat"].pt, 1))
        mac(f"DatTimPFiveKouQ{st}Full", fnum(cfu["kou_Kou-SEJ-Q"]["stat"].pt, 1))
        mac(f"DatTimPFiveKouQ{st}", fnum(cx_["kou_Kou-SEJ-Q"]["stat"].pt, 1))
        pf, px = full["premium"][s], excl["premium"][s]
        mac(f"DatTimPrem{st}Full", fnum(pf["ratio"], 2), pf["ratio"])
        mac(f"DatTimPrem{st}", fnum(px["ratio"], 2), px["ratio"])
        mac(f"DatTimPrem{st}CI", f"[{fnum(px['lo'], 2)}, {fnum(px['hi'], 2)}]")
        mac(f"DatTimPrem{st}N", fint(px["n"]))
        mac(f"DatTimPremImp{st}", fint(pf["n"] - px["n"]))

    # ---------------------------------------------------------------- statements made in words
    ov = {s: {k: (full["predictions"][s][k]["overall"], excl["predictions"][s][k]["overall"])
              for k in ("predictions", "predictions_iv")} for s in EVAL_SPLITS}
    stmt = {
        "07/D: the median fall of the near ATM IV was smaller with an imputed timing than with a flag, than with "
        "either flag, and in every price tercile":
            di["fall_median"] < min(df_["fall_median"], bk["AMC"]["fall_median"], bk["BMO"]["fall_median"])
            and all(fb[t]["imputed"] < fb[t]["flagged"] for t in fb),
        "07/D: the near ATM IV did not fall in a larger share of the imputed-timing events":
            di["no_fall_share"] > df_["no_fall_share"],
        "07/D: the decomposition was negative more often with an imputed timing": di["dj_negative_share"]
            > df_["dj_negative_share"],
        "07/D: the RMS realized move was smaller with an imputed timing": di["rms_move"] < df_["rms_move"],
        "07/D: without the imputed-timing events no overall verdict of P1 or P5 changed, under either metric and "
        "for the primary and the literal variant":
            all(a == b for s in EVAL_SPLITS for k in ov[s] for a, b in [(ov[s][k][0], ov[s][k][1])]),
        "D: without them no component verdict of P1 or P5 changed (pre-registered metric)":
            all(r["verdict_full"] == r["verdict_excl"] for r in pv),
        "D: the premium ratio stayed above one in both samples, with intervals excluding one":
            all(excl["premium"][s]["lo"] > 1 for s in EVAL_SPLITS),
    }
    bad = [k for k, v in stmt.items() if not v]
    names = existing_macro_names()
    clash = sorted(set(MACROS) & names)
    if clash:
        raise SystemExit(f"macro names already defined elsewhere: {clash}")

    # \providecommand, so that a second input of the file is harmless; clashes are excluded by the check above
    lines = [HEADER] + [f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
    F_MACROS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    rec = dict(generated_utc=kd.utc_now_iso(), script_sha256=kd.sha256_file(Path(__file__).resolve()),
               status="post-freeze, not pre-registered (exploratory); no price, parameter or verdict changed",
               diagnostic=D, n_imputed_events_total=len(imputed_ids),
               counts=dict(full=cf, without_imputed=cx), reproduction_of_results_summary=rep,
               rmse_changes=rd, largest_rmse_change=big, prediction_components=pdiff, largest_component_change=bigp,
               overall_verdicts={s: {k: dict(full=v[0], without_imputed=v[1]) for k, v in ov[s].items()}
                                 for s in EVAL_SPLITS},
               premium=dict(full=full["premium"], without_imputed=excl["premium"]),
               statements=stmt, macros=MACROS, numbers=NUMBERS, runtime_s=round(time.time() - T0, 1))
    kd.write_json(F_JSON, jsonable(rec))
    log(f"wrote {F_MACROS.relative_to(ROOT).as_posix()} ({len(MACROS)} macros) and "
        f"{F_JSON.relative_to(ROOT).as_posix()}")
    if bad:
        raise SystemExit("a statement of sections/07_data.tex / D_data.tex about the imputed timing no longer "
                         "holds; revise the text and this check: " + "; ".join(bad))
    log("all statements hold")


if __name__ == "__main__":
    main()
