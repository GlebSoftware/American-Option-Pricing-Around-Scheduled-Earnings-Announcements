#!/usr/bin/env python
r"""Write tables/results_text_macros.tex: numbers of the main study that the running text of the Results section
(sections/08_results.tex, with the secondary results in Appendix F, sections/F_results.tex) quotes and that
tables/results_macros.tex does not carry as macros.

results_analysis.py writes every number of the main study to output/results_summary.json and the most-quoted ones
to tables/results_macros.tex (prefix \Res).  The text also quotes cells of the pre-registered cut tables (RMSE,
vega-scaled RMSE, bias, mispricing captured and event counts by |delta| bin, days to expiration and terciles), the
Diebold--Mariano statistics of the vega-scaled loss (Panel C of Table res-tests), a few ratios derived from the cut
cells, the dates of the pre-registration and of the specification freeze, and settings of the verdict rule.  This
script defines those as macros with the prefix \Rtx.  It computes no statistic of its own: every macro is a rounding
of a JSON value written by results_analysis.py, of the freeze record written by results_price.py, or of the date
line of output/preregistration.md; the two derived ratios state their arithmetic in the comment of their line.

Sources
  output/results_summary.json    cuts.<split>.<cut>.rows[*].{n_events, rmse, rmse_vega, bias, mc_vs_bshv},
                                 tests_vega.<split>[*], settings, calib_not_exact_common,
                                 checks.verdicts_other_bootstrap_draws
  output/spec_freeze.json        frozen_utc
  output/preregistration.md      the line '**Written:** <date>, ...'

Naming.  \Rtx<Cut><Level><Stat><Model><Split>, for example \RtxDeltaWingRMSEKouQDev (event-average RMSE in IV
points of Kou-SEJ-Q for |delta| in 0.15-0.35, development sample).  Cut tags: Delta (levels Wing, ATM, Deep),
DTE (Short 5-15, Mid 16-30, Long 31-45 days), Past, Ratio, VIX, Spread, Price (terciles One, Two, Three),
Timing (AMC, BMO); Stat: RMSE (IV difference), RMSEvega (pre-registered metric), Bias (mean signed IV error),
MC (mispricing captured vs BS-HV); \Rtx<Cut><Level>N<Split> is the number of events in the cell.  Model tags as
in results_macros.tex (BSHV CRRHV BSIVlong MktATM DJhist DJimpl KouP KouQ KouQpre); split tags Dev, Hold, All.
Cut cells are written for the development and holdout samples and for the models of CUT_MODELS only.
Vega-loss Diebold--Mariano t: \RtxDMvegat<Model>vs<Bench><Split>.  Negative numbers are typeset as $-$x, like the
\Res macros.  Every value is also written to output/results_text_macros.json.

Usage (from the paper folder):  python code/scripts/results_text_macros.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
TAB = ROOT / "tables"



def main() -> None:
    R = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    F = json.loads((OUT / "spec_freeze.json").read_text(encoding="utf-8"))
    PRE = (OUT / "preregistration.md").read_text(encoding="utf-8")

    SPLITS = {"dev": "Dev", "holdout": "Hold", "all": "All"}
    MODELS = {"BS-HV": "BSHV", "CRR-HV": "CRRHV", "BS-IVlong": "BSIVlong", "Mkt-ATM": "MktATM", "DJ-hist": "DJhist",
              "DJ-implied": "DJimpl", "Kou-SEJ-P": "KouP", "Kou-SEJ-Q": "KouQ", "Kou-SEJ-Q-prereg": "KouQpre"}
    CUTS = {"delta": ("Delta", {"0.15--0.35": "Wing", "0.35--0.65": "ATM", "0.65--0.85": "Deep"}),
            "dte": ("DTE", {"5--15": "Short", "16--30": "Mid", "31--45": "Long"}),
            "past": ("Past", None), "ratio": ("Ratio", None), "vix": ("VIX", None), "spread": ("Spread", None),
            "price": ("Price", None), "timing": ("Timing", {"AMC": "AMC", "BMO": "BMO"})}
    TERC = {"T1": "One", "T2": "Two", "T3": "Three"}
    STATS = {"rmse": ("RMSE", 2), "rmse_vega": ("RMSEvega", 2), "bias": ("Bias", 2), "mc_vs_bshv": ("MC", 2)}
    # models carried for each statistic of the cut cells (the text quotes no other cell)
    CUT_MODELS = {"rmse": ("BS-HV", "Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg"),
                  "bias": ("BS-HV", "Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg"),
                  "mc_vs_bshv": ("DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q"),
                  "rmse_vega": ("BS-HV", "DJ-implied", "Kou-SEJ-Q")}
    CUT_SPLITS = ("dev", "holdout")

    MAC: dict[str, str] = {}      # name -> LaTeX value
    SRC: dict[str, str] = {}      # name -> source (JSON path or arithmetic)
    RAW: dict[str, object] = {}   # name -> unrounded value


    def fm(x: float, d: int = 2) -> str:
        """Fixed decimals with a typographic minus, as results_analysis.fm."""
        if x is None or not math.isfinite(float(x)):
            return "--"
        s = f"{float(x):.{d}f}"
        if s.startswith("-"):
            s = s[1:] if float(s) == 0 else "$-$" + s[1:]
        return s


    def fint(n: int) -> str:
        return f"{int(n):,}"


    def put(name: str, value: str, src: str, raw: object = None) -> None:
        if not re.fullmatch(r"Rtx[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} is not letters only")
        if name in MAC:
            raise ValueError(f"duplicate macro {name}")
        MAC[name], SRC[name], RAW[name] = value, src, raw


    # ---------------------------------------------------------------- cells of the pre-registered cut tables
    for split in CUT_SPLITS:
        stag = SPLITS[split]
        for key, (ctag, levmap) in CUTS.items():
            cut = R["cuts"][split].get(key)
            if cut is None:
                continue
            for i, row in enumerate(cut["rows"]):
                lab = str(row["label"])
                ltag = (levmap or TERC).get(lab)
                if ltag is None:
                    raise KeyError(f"unknown level {lab!r} of cut {key}")
                base = f"Rtx{ctag}{ltag}"
                path = f"cuts.{split}.{key}.rows[{i}]"
                put(f"{base}N{stag}", fint(row["n_events"]), f"{path}.n_events", row["n_events"])
                for skey, (st, nd) in STATS.items():
                    for m in CUT_MODELS[skey]:
                        mtag = MODELS[m]
                        v = (row.get(skey) or {}).get(m)
                        if v is None:
                            continue
                        put(f"{base}{st}{mtag}{stag}", fm(v["pt"], nd), f"{path}.{skey}.{m}.pt", v["pt"])

    # ---------------------------------------------------------------- derived: BS-HV wing / ATM RMSE under both metrics
    for split, stag in SPLITS.items():
        rows = {r["label"]: r for r in R["cuts"][split]["delta"]["rows"]}
        w, a = rows["0.15--0.35"], rows["0.35--0.65"]
        for skey, tag in (("rmse_vega", "Vega"), ("rmse", "IV")):
            x = w[skey]["BS-HV"]["pt"] / a[skey]["BS-HV"]["pt"]
            put(f"RtxBSHVWingOverATM{tag}{stag}", fm(x, 2),
                f"cuts.{split}.delta: {skey} BS-HV, row 0.15--0.35 / row 0.35--0.65", x)

    # ---------------------------------------------------------------- Diebold--Mariano on the vega-scaled loss (Panel C)
    for split, stag in SPLITS.items():
        for i, t in enumerate(R["tests_vega"][split]):
            if t.get("subset", "all") != "all" or t["model"] not in MODELS or t["bench"] not in MODELS:
                continue
            name = f"RtxDMvegat{MODELS[t['model']]}vs{MODELS[t['bench']]}{stag}"
            val = t.get("t")
            put(name, fm(val, 2) if val is not None else "--", f"tests_vega.{split}[{i}].t", val)

    # ---------------------------------------------------------------- weekly settlement payoffs (secondary sample, P8)
    for split, stag in SPLITS.items():
        pq = R["p_vs_q"][split]
        for skey, tag in (("weekly_payoff_rmse", "RMSE"), ("weekly_payoff_bias", "Bias")):
            for m, v in (pq.get(skey) or {}).items():
                if m in MODELS and v is not None:
                    put(f"RtxWeeklyPayoff{tag}{MODELS[m]}{stag}", fm(v["pt"], 2), f"p_vs_q.{split}.{skey}.{m}.pt", v["pt"])
        w = {m: v["pt"] for m, v in (pq.get("weekly_payoff_rmse") or {}).items() if v is not None}
        if w:
            best = min(w, key=w.get)
            put(f"RtxWeeklyPayoffBest{stag}", best, f"argmin p_vs_q.{split}.weekly_payoff_rmse", best)

    # ---------------------------------------------------------------- MCS: block-length sensitivity (IV-difference loss)
    blocks = None
    for split, stag in SPLITS.items():
        mc = R["mcs"][split]
        bs = mc["block_sensitivity"]
        # the text says: the other block lengths give the same 90% set
        assert all(sorted(v) == sorted(mc["included"]) for v in bs.values()), split
        b = sorted(int(k) for k in bs)
        blocks = b if blocks is None else blocks
        assert b == blocks
    words = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 8: "eight", 12: "twelve"}
    bw = [words.get(x, str(x)) for x in blocks]
    put("RtxMCSBlockAlt", ", ".join(bw[:-1]) + " and " + bw[-1] if len(bw) > 1 else bw[0],
        "keys of mcs.<split>.block_sensitivity (weeks)", blocks)

    # ---------------------------------------------------------------- calibration, verdict-rule settings, bootstrap check
    for split, stag in SPLITS.items():
        n = R["calib_not_exact_common"][split]
        put(f"RtxCalibNotExact{stag}", fint(n), f"calib_not_exact_common.{split}", n)
    st = R["settings"]
    put("RtxMinEvents", fint(st["min_events_verdict"]), "settings.min_events_verdict", st["min_events_verdict"])
    tie = float(st["tie_tolerance_vol_points"])
    put("RtxTieTol", f"$10^{{{int(round(math.log10(tie)))}}}$", "settings.tie_tolerance_vol_points", tie)
    chk = R["checks"]["verdicts_other_bootstrap_draws"]
    nseeds = len(chk["seeds"])
    changed = sorted({c for lst in chk["changed"].values() for c in lst})
    put("RtxSeedCheckNseeds", {1: "one", 2: "two", 3: "three"}.get(nseeds, str(nseeds)),
        "len(checks.verdicts_other_bootstrap_draws.seeds)", nseeds)
    put("RtxSeedCheckNchanged", {0: "no", 1: "one", 2: "two", 3: "three"}.get(len(changed), str(len(changed))),
        "distinct component changes in checks.verdicts_other_bootstrap_draws.changed (both metrics)", len(changed))

    # ---------------------------------------------------------------- dates of the pre-registration and of the freeze
    m = re.search(r"\*\*Written:\*\*\s*([0-9]{1,2} [A-Z][a-z]+ [0-9]{4})", PRE)
    if not m:
        raise ValueError("no '**Written:** <day> <Month> <year>' line in output/preregistration.md")
    put("RtxPreregDate", m.group(1), "output/preregistration.md, line '**Written:**'", m.group(1))
    fz = dt.datetime.strptime(F["frozen_utc"], "%Y-%m-%dT%H:%M:%SZ")
    put("RtxFreezeDate", f"{fz.day} {fz:%B %Y}", "spec_freeze.json frozen_utc (date)", F["frozen_utc"])
    put("RtxFreezeTime", f"{fz:%H:%M}~UTC", "spec_freeze.json frozen_utc (time)", F["frozen_utc"])
    NUMWORDS = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
                15: "fifteen", 20: "twenty"}
    dv = next(d for d in F["deviations"] if d["item"] == "Kou-SEJ-P estimator")
    m = re.search(r"at most (\d+) announcements per firm, below the (\d+)", dv["reason"])
    if not m:
        raise ValueError("Kou-SEJ-P deviation reason no longer states the two counts")
    for nm, g in (("RtxDevMaxPast", 1), ("RtxMLEMinMoves", 2)):
        n = int(m.group(g))
        put(nm, NUMWORDS.get(n, str(n)), "spec_freeze.json deviations['Kou-SEJ-P estimator'].reason", n)
    put("RtxNdeviations", NUMWORDS.get(len(F["deviations"]), str(len(F["deviations"]))), "len(spec_freeze.json deviations)",
        len(F["deviations"]))
    ct = float(F["settings"]["calib_tol"])
    put("RtxCalibTol", f"$10^{{{int(round(math.log10(ct)))}}}$", "spec_freeze.json settings.calib_tol", ct)
    yr_rows = R["cuts"]["holdout"]["year"]["rows"]
    ymax = max(yr_rows, key=lambda r: r["rmse"]["Kou-SEJ-Q"]["pt"])
    put("RtxYearMaxKouQHold", str(ymax["label"]), "argmax over cuts.holdout.year.rows of rmse.Kou-SEJ-Q.pt", ymax["label"])
    # the plan file: its SHA-256 (the text says that the hash attests the content, not the time of writing)
    pre_sha = hashlib.sha256((OUT / "preregistration.md").read_bytes()).hexdigest()
    put("RtxPreregSha", pre_sha[:16], "sha256 of output/preregistration.md (first 16 hex digits)", pre_sha)

    # ---------------------------------------------------------------- recent study (sections/08b_recent.tex)
    REC = {k: v for k, v in re.findall(r"\\providecommand\{\\(Rec[A-Za-z]+)\}\{([^}]*)\}",
                                        (TAB / "recent_macros.tex").read_text(encoding="utf-8"))}
    # the shape comparison as the increase of the RMSE of Kou-SEJ-Q over that of DJ-implied, in percent of the latter:
    # minus the gain 1 - RMSE(Kou-SEJ-Q) / RMSE(DJ-implied) that recent_price.py writes
    for k in ("Wing", "ATM"):
        v = -float(REC[f"RecShape{k}"])
        put(f"RtxRecShape{k}Worse", fm(v, 1), f"minus tables/recent_macros.tex RecShape{k}", v)
    # recent macros that hold a negative number, typeset with a math minus (recent_price.py writes a plain hyphen)
    for k, v in REC.items():
        # every macro with a negative number, and always the two that sections/08b_recent.tex quotes this way
        if re.search(r"(?<![\w$\\])-(?=\d)", v) or k in ("RecBiasBSHV", "RecMCLKouQ"):
            put("RtxRec" + k[3:], re.sub(r"(?<![\w$\\])-(?=\d)", "$-$", v), f"tables/recent_macros.tex {k}", v)
    # when the recent study was first priced: the first 'exante' record of output/recent_price_log.txt (the console
    # output of the runs of recent_price.py, appended run after run)
    m = re.search(r"exante \{.*?'stamp': '([^']+)'", (OUT / "recent_price_log.txt").read_text(encoding="utf-8",
                                                                                          errors="replace"))
    if not m:
        raise ValueError("no run of recent_price.py recorded in output/recent_price_log.txt")
    rp_t = dt.datetime.fromisoformat(m.group(1)).astimezone(dt.timezone.utc)
    put("RtxRecentPricedDate", f"{rp_t.day} {rp_t:%B %Y}", "first exante stamp of output/recent_price_log.txt", m.group(1))
    put("RtxRecentPricedTime", f"{rp_t:%H:%M}~UTC", "first exante stamp of output/recent_price_log.txt", m.group(1))
    DAT = {k: v for k, v in re.findall(r"\\(?:new|provide)command\{\\(Dat[A-Za-z]+)\}\{([^}]*)\}",
                                        (TAB / "data_macros.tex").read_text(encoding="utf-8"))}

    # ---------------------------------------------------------------- statements the text relies on
    # sections/08_results.tex and Appendix F (sections/F_results.tex) state some results in words (orderings, signs,
    # verdict patterns).  Each such statement is checked here; if a re-run of results_analysis.py no longer supports
    # one, this script stops and names it, so the text cannot silently disagree with the numbers.
    FAILED: list[str] = []


    def claim(ok: bool, text: str) -> None:
        if not ok:
            FAILED.append(text)


    def pt(x):
        return x["pt"] if isinstance(x, dict) else x


    def cutrow(split, key, label):
        return next(r for r in R["cuts"][split][key]["rows"] if str(r["label"]) == label)


    EJ = ("DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q")
    for split in ("dev", "holdout"):
        em = R["errors"][split]["models"]
        rm = {m: em[m]["rmse_ev"]["pt"] for m in em}
        rv = {m: em[m]["rmse_vega_ev"]["pt"] for m in em}
        bias = {m: em[m]["bias_ev"]["pt"] for m in em}
        # Section res-errors
        claim(all(rm[m] > rm["DJ-implied"] and rv[m] > rv["DJ-implied"] for m in ("Kou-SEJ-Q",)),
              f"{split}: Kou-SEJ-Q worse than DJ-implied under both metrics")
        claim(rm["BS-IVlong"] < min(rm["DJ-hist"], rm["Kou-SEJ-P"]) and rv["BS-IVlong"] < min(rv["DJ-hist"], rv["Kou-SEJ-P"]),
              f"{split}: BS-IVlong closer to the market than DJ-hist and Kou-SEJ-P")
        claim(bias["Kou-SEJ-Q-prereg"] < 0 and abs(bias["Kou-SEJ-Q-prereg"]) > abs(bias["Kou-SEJ-Q"]),
              f"{split}: Kou-SEJ-Q-prereg biased low, more than Kou-SEJ-Q")
        claim(bias["BS-HV"] < 0 and all(abs(bias[m]) < abs(bias["BS-HV"]) / 2 for m in ("DJ-hist", "Kou-SEJ-P")),
              f"{split}: historical announcement variance removes most of the BS-HV bias")
        oos = R["alt_samples"][split]["oos"]["rmse"]
        claim(pt(oos["Kou-SEJ-Q"]) < pt(oos["DJ-implied"]), f"{split}: out of calibration Kou-SEJ-Q below DJ-implied")
        # Section res-mc
        mc = R["mc"][split]
        claim(all(pt(mc[m]["vs_ivlong"]) < 0 for m in ("DJ-hist", "Kou-SEJ-P")) and pt(mc["Kou-SEJ-Q"]["vs_ivlong"]) > 0,
              f"{split}: MC vs BS-IVlong negative for the historical models, positive for Kou-SEJ-Q")
        claim(pt(mc["CRR-HV"]["vs_bshv"]) > 0, f"{split}: CRR-HV captures a positive share")
        # Section res-cuts
        w, a = cutrow(split, "delta", "0.15--0.35"), cutrow(split, "delta", "0.35--0.65")
        claim(abs(pt(w["bias"]["Kou-SEJ-Q"])) < abs(pt(w["bias"]["DJ-implied"])) and
              pt(w["rmse"]["Kou-SEJ-Q"]) > pt(w["rmse"]["DJ-implied"]),
              f"{split}: wing bin, Kou-SEJ-Q smaller mean error but larger RMSE than DJ-implied")
        claim(all(pt(a["rmse"][m]) < pt(w["rmse"][m]) for m in ("Mkt-ATM", "DJ-implied", "Kou-SEJ-Q")),
              f"{split}: the ATM bin has the smallest errors of the option-implied models")
        deep = cutrow(split, "delta", "0.65--0.85")
        claim(all(pt(deep["rmse"][m]) > max(pt(w["rmse"][m]), pt(a["rmse"][m])) for m in deep["rmse"]),
              f"{split}: deep bin largest for every model")
        d = {r["label"]: pt(r["rmse"]["BS-HV"]) for r in R["cuts"][split]["dte"]["rows"]}
        claim(d["5--15"] == max(d.values()) and d["31--45"] == min(d.values()), f"{split}: BS-HV error falls with DTE")
        p1, p3 = cutrow(split, "past", "T1"), cutrow(split, "past", "T3")
        claim(pt(p3["rmse"]["BS-HV"]) > pt(p1["rmse"]["BS-HV"]), f"{split}: BS-HV error rises with past moves")
        claim(all(pt(p3["mc_vs_bshv"][m]) > pt(p1["mc_vs_bshv"][m]) for m in ("DJ-implied", "Kou-SEJ-Q")),
              f"{split}: option-implied MC rises with past moves")
        v1, v2, v3 = (cutrow(split, "vix", t) for t in ("T1", "T2", "T3"))
        claim(pt(v3["rmse"]["Kou-SEJ-Q"]) > max(pt(v1["rmse"]["Kou-SEJ-Q"]), pt(v2["rmse"]["Kou-SEJ-Q"])),
              f"{split}: Kou-SEJ-Q error largest in the top VIX tercile")
        s2, s3 = cutrow(split, "spread", "T2"), cutrow(split, "spread", "T3")
        claim(pt(s3["rmse"]["Kou-SEJ-Q"]) < pt(s2["rmse"]["Kou-SEJ-Q"]), f"{split}: Kou-SEJ-Q spread T3 below T2")
        am, bm = cutrow(split, "timing", "AMC"), cutrow(split, "timing", "BMO")
        claim(pt(am["rmse"]["BS-HV"]) > pt(bm["rmse"]["BS-HV"]), f"{split}: BS-HV AMC above BMO")
        # Section res-tests
        T = {(t["model"], t["bench"], t.get("subset", "all")): t for t in R["tests"][split]}
        TV = {(t["model"], t["bench"], t.get("subset", "all")): t for t in R["tests_vega"][split]}
        claim(all(T[(m, "BS-HV", "all")]["t"] < -3 for m in R["models"] if m != "BS-HV"),
              f"{split}: every model beats BS-HV with |t| > 3 (IV loss)")
        claim(abs(T[("Kou-SEJ-Q", "DJ-implied", "all")]["t"]) < 2, f"{split}: Kou-SEJ-Q vs DJ-implied not significant (IV)")
        claim(T[("Kou-SEJ-Q", "DJ-implied", "wing")]["t"] > 3, f"{split}: Kou-SEJ-Q worse on wing quotes (IV)")
        claim(TV[("Kou-SEJ-Q", "DJ-implied", "all")]["t"] > 3, f"{split}: Kou-SEJ-Q worse under the vega loss")
        hv = [m for m in R["models"] if m != "BS-HV" and abs(TV[(m, "BS-HV", "all")]["t"]) < 3]
        claim(hv == (["DJ-hist"] if split == "dev" else []), f"{split}: models missing the hurdle vs BS-HV (vega): {hv}")
        for mm, bb in (("Kou-SEJ-Q", "Kou-SEJ-P"), ("DJ-implied", "DJ-hist")):
            tt = T[(mm, bb, "all")]["t"]
            claim(tt < 0 and ((abs(tt) > 3) if split == "dev" else (abs(tt) < 3)), f"{split}: {mm} vs {bb} t pattern")
        if split == "holdout":
            claim(abs(T[("Kou-SEJ-Q", "DJ-implied", "oos")]["t"]) < 2 and T[("Kou-SEJ-Q", "DJ-implied", "oos")]["mean"] < 0,
                  "holdout: out-of-calibration DM not significant, Kou-SEJ-Q smaller loss")
            claim(all(pt(em[m]["rmse_pool"]) > 2 * pt(em[m]["rmse_ev"]) for m in ("DJ-hist", "Kou-SEJ-P")),
                  "holdout: pooled RMSE of the historical models more than twice the event average")
            claim(min(oos, key=lambda m: pt(oos[m])) == "Mkt-ATM", "holdout: Mkt-ATM lowest out of calibration")
        M = R["mcs"][split]
        claim("Mkt-ATM" in M["included"] and "Mkt-ATM" in M["vega_loss"]["included"], f"{split}: Mkt-ATM in both MCS")
        claim("Kou-SEJ-Q" in M["included"] and "Kou-SEJ-Q" not in M["vega_loss"]["included"],
              f"{split}: Kou-SEJ-Q in the IV MCS, not in the vega MCS")
        claim(all(m in ("Mkt-ATM", "DJ-implied", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg") for m in M["included"]),
              f"{split}: the MCS holds only models that use the ATM quotes")
        G = R["regress"][split]
        for key, var, sign in (("KouQ_minus_BSHV_mse", "Past move T3", -1), ("KouQ_minus_BSHV_mse", "Var.\\ ratio T3", -1),
                               ("KouQ_minus_DJimpl_mse", "Past move T3", 1)):
            g = G[key]
            i = g["vars"].index(var)
            claim(sign * g["beta"][i] > 0 and abs(g["beta"][i] / g["se"][i]) > 2, f"{split}: {key} {var} sign and |t| > 2")
        # Section res-post
        P = R["post"][split]
        claim(all(pt(P["post_red_vs_bshv"][m]) == 0 for m in ("DJ-hist", "Kou-SEJ-P")), f"{split}: post DJ-hist = BS-HV")
        claim(all(pt(P["post_red_vs_bshv"][m]) > 5 for m in ("DJ-implied", "Kou-SEJ-Q")), f"{split}: post reductions > 5%")
        C = P["atm_crush"]
        mk = C["market_mean"]
        claim(all(C["models"][m]["mean_pred"] > mk for m in ("DJ-implied", "Kou-SEJ-Q")),
              f"{split}: DJ-implied and Kou-SEJ-Q over-predict the crush")
        fc = {m: abs(C["models"][m]["mean_pred"] - mk) for m in ("DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q",
                                                                  "Kou-SEJ-Q-prereg")}
        claim(min(fc, key=fc.get) == "Kou-SEJ-Q-prereg", f"{split}: Kou-SEJ-Q-prereg closest mean crush")
        claim(all(C["models"][m]["mz_b"] < 1 for m in fc), f"{split}: MZ slopes below one")
        # Section res-errors: broad and core samples, the option-implied models come first
        for alt in ("broad", "core"):
            ra = {m: pt(v) for m, v in R["alt_samples"][split][alt]["rmse"].items() if v is not None and pt(v) is not None}
            top = sorted(ra, key=ra.get)[:3]
            claim(set(top) == {"Mkt-ATM", "DJ-implied", "Kou-SEJ-Q"}, f"{split}: {alt} sample top three {top}")
        # Section res-cuts: price level (holdout) and year (holdout)
        if split == "holdout":
            pr1 = cutrow(split, "price", "T1")
            others = [cutrow(split, "price", t) for t in ("T2", "T3")]
            claim(all(pt(pr1["rmse"][m]) > max(pt(o["rmse"][m]) for o in others) for m in pr1["rmse"]),
                  "holdout: lowest price tercile has the largest RMSE of every model")
            yr = {str(r["label"]): r for r in R["cuts"][split]["year"]["rows"]}
            for m in ("Mkt-ATM", "DJ-implied", "Kou-SEJ-Q"):
                claim(max(yr, key=lambda y: pt(yr[y]["rmse"][m])) == MAC["RtxYearMaxKouQHold"],
                      f"holdout: {m} has its largest error in the year of Kou-SEJ-Q's largest error")
        # Section res-tests, Panel B: Mincer--Zarnowitz slopes
        mz = R["mz_pre"][split]
        b = {m: mz[m]["b"] for m in mz}
        claim(all(abs(b[m] - 1) < 0.06 for m in ("Mkt-ATM", "DJ-implied", "Kou-SEJ-Q")) and
              all(b[m] < 0.7 for m in ("BS-HV", "DJ-hist", "Kou-SEJ-P")), f"{split}: MZ slopes pattern {b}")
        # Section res-eep
        pe = R["eep"][split]["FD Kou-SEJ-Q"]["put_errors"]
        claim(pt(pe["div_red"]) > 0, f"{split}: the American price helps for dividend calls")
        if split == "holdout":
            bins = {k: pt(pe[k]) for k in ("red_bin1", "red_bin2", "red_bin3") if k in pe}
            claim(pt(pe["red"]) < 0 and min(bins, key=bins.get) == "red_bin2" and pt(pe["bias_am"]) > pt(pe["bias_eu"]),
                  f"holdout: American Kou-SEJ-Q worse on puts, mostly at the money, bias up {bins}")
        # Section res-premium: the ratio rises with the VIX in the development period
        if split == "dev":
            bv = R["premium"][split]["by_vix"]
            claim(bv["1"]["ratio"] < bv["2"]["ratio"] < bv["3"]["ratio"], "dev: premium ratio rises with the VIX")
        # Section res-premium and P8
        Q = R["p_vs_q"][split]
        claim(pt(Q["post_mid_red_P_vs_Q"]) < 0, f"{split}: post-event mid favors Kou-SEJ-Q")
        claim(abs(pt(Q["mae_absmove_P"]) - pt(Q["mae_absmove_Q"])) < 0.15, f"{split}: MAE of E|Z| about equal")
        if split == "holdout":
            wp = {m: pt(v) for m, v in Q["weekly_payoff_rmse"].items()}
            claim(min(wp, key=wp.get) == "BS-HV" and wp["Kou-SEJ-P"] < wp["Kou-SEJ-Q"], "holdout: weekly payoff ordering")
            claim(Q["mean_absmove"] > Q["mean_EabsZ_Q"] > Q["mean_EabsZ_P"], "holdout: realized > Q > P mean |move|")
    pr = R["premium"]
    claim(pr["dev"]["vix_high_minus_low"]["lo"] > 0, "dev: VIX difference interval above zero")
    claim(pr["holdout"]["priced"]["lo"] < 1 < pr["holdout"]["priced"]["hi"],
          "holdout: premium ratio on the priced events has an interval that contains one")
    claim(pr["holdout"]["vix_high_minus_low"]["lo"] < 0 < pr["holdout"]["vix_high_minus_low"]["pt"],
          "holdout: VIX difference positive, interval contains zero")
    am_d, bm_d = cutrow("dev", "timing", "AMC"), cutrow("dev", "timing", "BMO")
    am_h, bm_h = cutrow("holdout", "timing", "AMC"), cutrow("holdout", "timing", "BMO")
    for m in ("DJ-implied", "Kou-SEJ-Q"):
        dd = pt(am_d["rmse"][m]) - pt(bm_d["rmse"][m])
        dh = pt(am_h["rmse"][m]) - pt(bm_h["rmse"][m])
        claim(dd * dh < 0 and max(abs(dd), abs(dh)) < 0.5, f"{m}: AMC minus BMO small and of opposite sign ({dd}, {dh})")
    # sections/08b_recent.tex: the relation paragraph compares the recent out-of-sample expiration with the main
    # sample's out-of-calibration quotes
    claim(float(REC["RecRMSEKouQ"]) > float(REC["RecRMSEDJimpl"]), "recent: Kou-SEJ-Q slightly behind DJ-implied")
    claim(RAW["RtxRecShapeWingWorse"] > 0 and RAW["RtxRecShapeATMWorse"] > 0,
          "recent: the double-exponential shape raised the RMSE in the wings and at the money")
    claim(RAW["RtxRecShapeATMWorse"] > 5 and -RAW["RtxRecShapeWingWorse"] > -RAW["RtxRecShapeATMWorse"],
          "recent P6: the ATM clause fails (outside 5%), the wing-minus-ATM clause holds")
    claim(REC["RecVerdictPF"] == "fails", "recent P6 fails")
    claim(rp_t < dt.datetime.strptime(F["frozen_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc),
          "the recent study was priced before the freeze of the main specification")
    claim(REC["RecExN"] == DAT["DatRecUpcoming"], "Appendix E: every scheduled announcement is priced")

    # post-freeze review additions (results_analysis.py REVIEW_ADDITIONS), as sections/08_results.tex and F_results.tex
    # describe them
    CS = R["cluster_sensitivity"]
    wkc, fmc = CS["week"], CS["firm"]
    wfl = {s: sorted(f"{f['pred']} {f['key']}: {f['verdict_event']} -> {f['verdict_cluster']}"
                     for f in wkc["predictions_flips"][s] if f["counted"]) for s in ("dev", "holdout")}
    claim(wfl == {"dev": ["P6 atm_Kou-SEJ-Q: inconclusive -> fails"], "holdout": ["P1 post_Kou-SEJ-Q: fails -> inconclusive"]},
          f"week-cluster bootstrap: component verdicts that change {wfl}")
    claim(not any(wkc["predictions_overall_differences"][s] for s in SPLITS), "week-cluster bootstrap: no overall change")
    claim(not any(f["counted"] for s in SPLITS for f in fmc["predictions_flips"][s]), "firm bootstrap: no component change")
    claim(all(fmc["width_ratio"][s]["predictions_median"] <= wkc["width_ratio"][s]["predictions_median"] and
              wkc["width_ratio"][s]["predictions_median"] > 1 for s in ("dev", "holdout")),
          "week-clustered intervals wider than the event ones; firm-clustered widen less")
    cw = {c["key"]: c for c in wkc["predictions"]["holdout"]["components"]}
    claim(cw["post_DJ-implied"]["verdict"] == "fails", "holdout P1: DJ-implied post component still fails with week clusters")
    cd6 = {c["key"]: c for c in R["predictions"]["dev"]["components"]}
    claim(cd6["wing_Kou-SEJ-Q"]["verdict"] == "fails", "dev P6 fails through its wing component")
    for split in ("dev", "holdout"):
        p7 = R["p7_shape"][split]
        claim(pt(p7["puts_vs_same"]) < 0 < pt(p7["calls_vs_same"]) and pt(p7["aggregate"]) < 0
              and pt(p7["post_aggregate"]) < 0 and pt(p7["change_pre_minus_post"]) >= 0 and p7["put_share_wing"] > 50,
              f"{split}: P7 breakdown (put skew; same sign after the announcement; pre not more negative)")
        comp = {c["key"]: c for c in R["predictions"][split]["components"]}
        claim(comp["wing_Kou-SEJ-Q-prereg"]["verdict"] == "holds" and all(comp[f"wing_{m}"]["verdict"] == "fails" for m in EJ),
              f"{split}: P2 wing component holds only for Kou-SEJ-Q-prereg")
        w_, a_ = cutrow(split, "delta", "0.15--0.35"), cutrow(split, "delta", "0.35--0.65")
        claim(pt(w_["rmse"]["Kou-SEJ-Q-prereg"]) < pt(a_["rmse"]["Kou-SEJ-Q-prereg"]),
              f"{split}: Kou-SEJ-Q-prereg has its smallest error in the wing bin")
        claim(abs(pt(w_["rmse"]["Kou-SEJ-Q-prereg"]) - pt(w_["rmse"]["Kou-SEJ-Q"])) < 0.25 * pt(w_["rmse"]["Kou-SEJ-Q"])
              and pt(a_["rmse"]["Kou-SEJ-Q-prereg"]) > 1.3 * pt(a_["rmse"]["Kou-SEJ-Q"]),
              f"{split}: Kou-SEJ-Q-prereg wing RMSE close to Kou-SEJ-Q's, ATM RMSE much larger")
        pu = R["post_unfiltered"][split]
        claim(pu["median_move_over_sJQ_with"] < pu["median_move_over_sJQ_without"] and pu["share_with_post"] < 100,
              f"{split}: post-event sample selected on smaller moves")
        rq = pu["red_vega_vs_bshv"]["Kou-SEJ-Q"]
        claim(rq["lo"] > 5, f"{split}: unfiltered post-event reduction of Kou-SEJ-Q outside +-5%")
        claim(all(pu["atm_crush"][m] > pu["atm_crush"]["market_mean"] for m in ("DJ-implied", "Kou-SEJ-Q")),
              f"{split}: unfiltered crush over-predicted")
        ee = R["eep"][split]
        g = ee["FD Kou-SEJ-Q"]["groups"]
        claim(g["calls with a dividend"]["share_gt_half_spread"] > g["puts"]["share_gt_half_spread"]
              and g["puts"]["share_gt_half_spread"] < 5, f"{split}: premium above the half-spread rarely, more for dividend calls")
        claim(ee["fd_vs_crr_premium"]["calls with a dividend"]["corr"] > 0.9
              and pt(ee["CRR-HV"]["put_errors"]["div_red"]) > 0, f"{split}: FD and CRR premia of dividend calls agree")
    claim(R["eep"]["dev"]["FD Kou-SEJ-Q"]["groups"]["puts"]["share_gt_half_spread"] == 0,
          "dev: no put premium above the half-spread")
    po = R["p3_oos_atm"]
    claim(po["dev"]["n_events_oos_atm"] < st["min_events_verdict"] <= po["holdout"]["n_events_oos_atm"]
          and po["dev"]["n_events_nonzero_diff"] == po["dev"]["n_events_oos_atm"], "P3: the events that can move DJ-implied")
    GH = R["regress"]["holdout"]
    tcrit = None
    for lk in ("mse", "rmse", "vega_mse", "vega_rmse"):
        gq = GH[f"KouQ_minus_DJimpl_{lk}"]
        gb = GH[f"KouQ_minus_BSHV_{lk}"]
        i = gq["vars"].index("Past move T3")
        from scipy import stats as _st
        tcrit = float(_st.t.ppf(0.975, gq["quarters"] - 1))
        ts = [gq["beta"][i] / gq["se"][i], gq["beta"][i] / gq["se_firm_only"][i],
              gq["quarter_fe_firm_cluster"]["Past move T3"]["t"]]
        claim(min(ts) > tcrit and gq["wild_cluster"]["Past move T3"]["p"] < 0.01,
              f"holdout {lk}: Kou-SEJ-Q minus DJ-implied, past-move T3 significant under every inference {ts}")
        for v in ("Past move T3", "Var.\\ ratio T3"):
            j = gb["vars"].index(v)
            claim(gb["beta"][j] < 0 and gb["wild_cluster"][v]["p"] < 0.01, f"holdout {lk}: Kou-SEJ-Q minus BS-HV {v}")
    tv = {lk: GH[f"KouQ_minus_DJimpl_{lk}"] for lk in ("mse", "rmse", "vega_mse", "vega_rmse")}
    iv3 = tv["mse"]["vars"].index("VIX T3")
    claim(tv["mse"]["beta"][iv3] / tv["mse"]["se"][iv3] > tcrit and
          tv["mse"]["beta"][iv3] / tv["mse"]["se_firm_only"][iv3] > tcrit and
          all(abs(tv[lk]["beta"][iv3] / tv[lk]["se"][iv3]) < tcrit for lk in ("rmse", "vega_mse", "vega_rmse")) and
          abs(tv["mse"]["quarter_fe_firm_cluster"]["VIX T3"]["t"]) < tcrit,
          "holdout: the VIX T3 coefficient appears only with the squared IV loss")
    ip = tv["mse"]["vars"].index("Past move T3")
    t2w = {lk: tv[lk]["beta"][ip] / tv[lk]["se"][ip] for lk in tv}
    claim(min(t2w, key=t2w.get) == "mse" and max(t2w, key=t2w.get) == "vega_mse",
          f"holdout: range of the past-move two-way t runs from the squared IV to the squared vega loss {t2w}")
    claim(float(REC["RecRMSEKouQAm"]) < float(REC["RecRMSEKouQ"]), "recent: the American premium lowers the error")
    claim(REC["RecVerdictPA"] == "holds" and REC["RecVerdictPH"] == "fails" and REC["RecVerdictPD"] == "fails",
          "recent: verdicts of P1, P4 and P8 as described")

    # verdicts (pre-registered metric; IV difference as a sensitivity check)
    EXPECT = {"dev": dict(P1="fails", P2="fails", P3="fails", P4="fails", P5="holds", P6="fails", P7="holds",
                          P8="inconclusive"),
              "holdout": dict(P1="fails", P2="fails", P3="holds", P4="fails", P5="holds", P6="fails", P7="holds",
                              P8="holds")}
    for split, ex in EXPECT.items():
        for blk in ("predictions", "predictions_iv"):
            ov = R[blk][split]["overall"]
            for p, v in ex.items():
                claim(ov[p] == v, f"{split} {blk}: {p} is {ov[p]}, text says {v}")
                lit = "holds" if p == "P4" else v
                claim(ov[p + "_literal"] == lit, f"{split} {blk}: {p} literal is {ov[p + '_literal']}, text says {lit}")
        comp = {c["key"]: c for c in R["predictions"][split]["components"] if c["pred"] in ("P1", "P2", "P4", "P6")}
        compiv = {c["key"]: c for c in R["predictions_iv"][split]["components"]}
        V = lambda k: comp[k]["verdict"]  # noqa: E731
        claim(all(V(f"pre_{m}") == ("inconclusive" if split == "dev" and m in ("DJ-hist", "Kou-SEJ-P") else "holds")
                  for m in EJ), f"{split}: P1 pre-event component pattern")
        claim(all(V(f"post_{m}") == ("fails" if m in ("DJ-implied", "Kou-SEJ-Q") else "holds") for m in EJ),
              f"{split}: P1 post-event component pattern")
        claim(all(pt(comp[f"wing_{m}"]["stat"]) < 0 for m in EJ), f"{split}: P2 wing components negative (vega)")
        claim(all(pt(compiv[f"wing_{m}"]["stat"]) > 0 for m in ("DJ-hist", "Kou-SEJ-P")),
              f"{split}: P2 wing components positive for the historical models (IV)")
        claim(all(V(f"past_{m}") == ("fails" if split == "dev" and m == "DJ-hist" else "holds") for m in EJ),
              f"{split}: P2 past-move component pattern")
        claim(V("VIX_Kou-SEJ-Q") == "holds" and V("relative-spread_Kou-SEJ-Q") == "fails", f"{split}: P4 pattern")
        claim(V("wing_Kou-SEJ-Q") == "fails" and V("atm_Kou-SEJ-Q") == ("inconclusive" if split == "dev" else "fails"),
              f"{split}: P6 pattern")
    for sgn, models in ((1, ("BS-HV", "CRR-HV", "DJ-hist", "Kou-SEJ-P", "Kou-SEJ-Q-prereg")), (-1, ("Kou-SEJ-Q",))):
        for m in models:
            vals = [pt(next(c for c in R["predictions"][s]["components"] if c["key"] == f"all_relative-spread_{m}")["stat"])
                    for s in ("dev", "holdout")]
            claim(all(sgn * v > 0 for v in vals), f"P4 spread detail sign of {m}: {vals}")
    p3 = {s: next(c for c in R["predictions"][s]["components"] if c["pred"] == "P3" and c["counted"]) for s in ("dev", "holdout")}
    claim(all(p3[s]["key"] == "min_atm" and p3[s]["note"] == "DJ-impl." for s in p3), "P3 minimum attained by DJ-implied")
    claim(pt(p3["dev"]["stat"]) < 0 < pt(p3["holdout"]["stat"]), "P3 minimum negative in dev, positive in holdout")
    flips = R["metric_comparison"]
    fl = {s: sorted(c["key"] for c in flips[s]["component_flips"] if c["counted"]) for s in ("dev", "holdout")}
    claim(fl["dev"] == sorted(["pre_DJ-hist", "wing_DJ-hist", "wing_Kou-SEJ-P", "past_DJ-hist"]) and
          fl["holdout"] == sorted(["wing_DJ-hist", "wing_Kou-SEJ-P"]), f"component verdicts that differ by metric: {fl}")
    claim(all(not flips[s]["overall_differences"] for s in ("dev", "holdout")), "overall verdicts equal under both metrics")
    claim(changed == ["dev P6 atm_Kou-SEJ-Q: inconclusive -> fails"], f"bootstrap-seed check: {changed}")
    claim(R["eep"]["holdout"]["mcs_with_american"]["included"] == ["Kou-SEJ-Q-Am"], "holdout American MCS")

    # ---------------------------------------------------------------- deviation (viii): before and after the data correction
    # No JSON of the analysis of the first holdout pricing survives; its log block in output/results_analysis_log.txt
    # (the last run before the data-correction amendment of spec_freeze.json) is the only record.  Its counts, RMSEs,
    # verdicts and model confidence sets are compared with the current results_summary.json.
    LOGTXT = (OUT / "results_analysis_log.txt").read_text(encoding="utf-8").splitlines()
    corr = next(a for a in F["amendments"] if str(a.get("reason", "")).startswith("data-error correction"))
    t_corr = corr["time_utc"]
    starts = [i for i, ln in enumerate(LOGTXT) if "results_analysis.py start" in ln and ln[1:21] < t_corr]
    i0 = starts[-1]
    i1 = next((i for i in range(i0 + 1, len(LOGTXT)) if "results_analysis.py start" in LOGTXT[i]), len(LOGTXT))
    BLK = LOGTXT[i0:i1]
    pre_counts = json.loads(next(ln for ln in BLK if "] sample counts: " in ln).split("] sample counts: ", 1)[1])
    pre_rmse, pre_verd, pre_mcs = {}, {}, {}
    for ln in BLK:
        m = re.search(r"\] \[(dev|holdout|all)\] common: \d+ events, \d+ quotes; RMSE (.*)$", ln)
        if m:
            pre_rmse[m.group(1)] = {k: float(v) for k, v in re.findall(r"([A-Za-z-]+(?:-[A-Za-z]+)*) ([\d.]+)", m.group(2))}
        m = re.search(r"\] \[(dev|holdout|all)\] verdicts \((pre-registered vega-scaled metric|IV difference)\): (\{.*\})$", ln)
        if m:
            pre_verd[(m.group(1), m.group(2))] = eval(m.group(3), {}, {})   # noqa: S307  (a dict literal of our own log)
        m = re.search(r"\] \[(dev|holdout|all)\] MCS 90%: (\[.*\])$", ln)
        if m:
            pre_mcs[m.group(1)] = eval(m.group(2), {}, {})   # noqa: S307
    claim(any("record_time_utc" in ln and "2026-10-14T23:50:23Z" in ln for ln in BLK),
          "pre-correction log block: input check against the first input-hash record")
    sc = R["sample_counts"]
    put("RtxPreCorrHoldEvents", fint(pre_counts["common"]["holdout"]["events"]), "results_analysis_log.txt, last block "
        "before the data correction: sample counts.common.holdout.events", pre_counts["common"]["holdout"]["events"])
    put("RtxPreCorrHoldQuotes", fint(pre_counts["common"]["holdout"]["quotes"]), "same block: common.holdout.quotes",
        pre_counts["common"]["holdout"]["quotes"])
    put("RtxPreCorrAmEvents", fint(pre_counts["american"]["holdout"]["events"]), "same block: american.holdout.events",
        pre_counts["american"]["holdout"]["events"])
    put("RtxPreCorrAmQuotes", fint(pre_counts["american"]["holdout"]["quotes"]), "same block: american.holdout.quotes",
        pre_counts["american"]["holdout"]["quotes"])
    put("RtxPostCorrAmEvents", fint(sc["american"]["holdout"]["events"]), "sample_counts.american.holdout.events",
        sc["american"]["holdout"]["events"])
    put("RtxPostCorrAmQuotes", fint(sc["american"]["holdout"]["quotes"]), "sample_counts.american.holdout.quotes",
        sc["american"]["holdout"]["quotes"])
    claim(pre_counts["common"]["dev"] == sc["common"]["dev"], "data correction: development common sample unchanged")
    gain_ev = sc["common"]["holdout"]["events"] - pre_counts["common"]["holdout"]["events"]
    gain_q = sc["common"]["holdout"]["quotes"] - pre_counts["common"]["holdout"]["quotes"]
    diffs = [abs(round(R["errors"][s]["models"][m]["rmse_ev"]["pt"], 2) - pre_rmse[s][m])
             for s in ("dev", "holdout", "all") for m in pre_rmse[s]]
    put("RtxPreCorrMaxDiff", fm(max(diffs), 2), "max over splits and models of |RMSE (IV difference) now - RMSE in the "
        "pre-correction log block|, two decimals as logged", max(diffs))
    claim(len(diffs) == 27 and max(diffs) <= 0.011, f"data correction: logged RMSEs moved by at most {max(diffs)}")
    for s in ("dev", "holdout", "all"):
        claim(pre_verd[(s, "pre-registered vega-scaled metric")] == R["predictions"][s]["overall"],
              f"data correction: {s} verdicts (pre-registered metric) unchanged")
        claim(pre_verd[(s, "IV difference")] == R["predictions_iv"][s]["overall"],
              f"data correction: {s} verdicts (IV difference) unchanged")
        claim(pre_mcs[s] == R["mcs"][s]["included"], f"data correction: {s} 90% MCS unchanged")
    # why the holdout common sample gained events: the corrected sigma_HV of two announcements (the amendment's record)
    # entered the diffusion correction z^2 = x^2 - sigma_HV^2 d/252 of the later announcements' Kou-SEJ-P law, whose mean
    # was negative (law undefined, Kou-SEJ-P not priced) with the uncorrected values
    import pandas as pd  # noqa: E402
    mm = re.search(r"(\w+) (\d{4}-\d\d-\d\d) and (\d{4}-\d\d-\d\d): sigma_hv ([\d.]+) -> ([\d.]+) and ([\d.]+) -> ([\d.]+)",
                   corr["diff_summary"])
    claim(mm is not None, "data correction: the amendment records the corrected sigma_HV values")
    firm, d1, d2 = mm.group(1), pd.Timestamp(mm.group(2)), pd.Timestamp(mm.group(3))
    old_hv = {d1: float(mm.group(4)), d2: float(mm.group(6))}
    EVT = pd.read_parquet(ROOT / "data" / "derived" / "events.parquet",
                          columns=["event_id", "act_symbol", "E", "in_sample", "is_dev", "sigma_hv", "diffusion_days",
                                   "realized_log_move"])
    fe = EVT[(EVT.act_symbol == firm)].sort_values("E").reset_index(drop=True)
    claim(all(abs(float(fe.loc[fe.E == d, "sigma_hv"].iloc[0]) - float(v)) < 5e-4
              for d, v in ((d1, mm.group(5)), (d2, mm.group(7)))), "data correction: corrected sigma_HV as recorded")
    prior = fe[fe.in_sample.astype(bool) & fe.realized_log_move.notna()]
    QQ = pd.read_parquet(ROOT / "data" / "derived" / "results_priced.parquet",
                         columns=["event_id", "is_dev"] + [f"IV_{m}" for m in MODELS])
    QQ["common"] = QQ[[f"IV_{m}" for m in MODELS]].notna().all(axis=1)
    gained = []
    for _, e in fe[~fe.is_dev.astype(bool)].iterrows():
        pr_ = prior[prior.E < e.E]
        if len(pr_) < 4:
            continue
        hv_old = pr_.apply(lambda r: old_hv.get(r.E, r.sigma_hv), axis=1)
        z_new = (pr_.realized_log_move ** 2 - pr_.sigma_hv ** 2 * pr_.diffusion_days / 252).mean()
        z_old = (pr_.realized_log_move ** 2 - hv_old ** 2 * pr_.diffusion_days / 252).mean()
        nq = int(QQ[(QQ.event_id == e.event_id) & QQ.common].shape[0])
        if z_old <= 0 < z_new and nq > 0:
            gained.append((int(e.event_id), nq))
    put("RtxPreCorrSSDFirm", firm, "spec_freeze.json, data-correction amendment (the firm whose sigma_HV was corrected)",
        firm)
    _WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    put("RtxPreCorrGainEvents", _WORDS.get(len(gained), fint(len(gained))),
        "holdout events of that firm in the common sample whose mean diffusion-corrected squared past move was <= 0 with "
        "the uncorrected sigma_HV and is > 0 now", len(gained))
    put("RtxPreCorrGainQuotes", fint(sum(q for _, q in gained)), "their common-sample quotes", sum(q for _, q in gained))
    claim(len(gained) == gain_ev and sum(q for _, q in gained) == gain_q,
          f"data correction: the gain of the holdout common sample ({gain_ev} events, {gain_q} quotes) is the "
          f"{firm} events {gained}")

    # ---------------------------------------------------------------- exploratory: variance against shape, ATM-IV delta bins
    GPB = R["gauss_p"]
    for key in ("iv", "vega"):
        h, d = GPB["holdout"][key]["all"], GPB["dev"][key]["all"]
        claim(h["variance_part"]["lo"] > 0 and h["shape_part"]["lo"] > 0 and pt(h["variance_part"]) > pt(h["shape_part"]),
              f"holdout ({key}): Gauss-P lies between DJ-hist and Kou-SEJ-P, most of the gap is the variance")
        claim(d["shape_part"]["hi"] < 0, f"dev ({key}): the double-exponential shape lowered the RMSE of Kou-SEJ-P")
    DBA = R["atm_delta_bins"]
    for split in ("dev", "holdout"):
        a = DBA[split]["by_bin"]
        for m in ("Kou-SEJ-Q", "DJ-implied"):
            dp, at, wg = (pt(a[b]["rmse_atm"][m]) for b in ("deep", "atm", "wing"))
            claim(dp < pt(a["deep"]["rmse_own"][m]) and dp > max(at, wg) and DBA[split]["deep_minus_atm_atm_bins"][m]["lo"] > 0,
                  f"{split} {m}: with ATM-IV delta bins the in-the-money RMSE is lower but still the largest")
            own_ex = pt(a["deep"]["rmse_own"][m]) - pt(a["atm"]["rmse_own"][m])
            claim(pt(DBA[split]["deep_minus_atm_atm_bins"][m]) > 0.5 * own_ex,
                  f"{split} {m}: most of the in-the-money excess remains with ATM-IV delta bins")
    # results introduction: the literal variant was also worse in the wings than DJ-implied
    for split in ("dev", "holdout"):
        w_ = cutrow(split, "delta", "0.15--0.35")
        claim(pt(w_["rmse"]["Kou-SEJ-Q-prereg"]) > pt(w_["rmse"]["DJ-implied"]),
              f"{split}: Kou-SEJ-Q-prereg worse than DJ-implied in the wing bin")
    # Section 8.8: the trading clock and the placebo (est_macros.tex, written by estimate_firms.py)
    EST = {k: v for k, v in re.findall(r"\\(?:new|provide)command\{\\(Est[A-Za-z]+)\}\{([^}]*)\}",
                                       (TAB / "est_macros.tex").read_text(encoding="utf-8"))}
    fe_ = lambda k: float(EST[k].replace("$-$", "-").replace(",", ""))  # noqa: E731
    claim(fe_("EstPremTrWkHoldLo") <= 1 <= fe_("EstPremTrWkHoldHi"),
          "8.8: holdout trading-clock interval with week clusters contains one")
    claim(fe_("EstPlacPostVixDiffDevLo") > 0 and fe_("EstPlacPostVixDiffHoldLo") > 0, "8.8: the placebo rose with the VIX")
    claim(fe_("EstPremTrDev") < fe_("EstPremDev") and fe_("EstPremTrHold") < fe_("EstPremHold"),
          "8.8: the trading clock lowers the premium ratio")
    for split in ("dev", "holdout"):
        trs = {c["key"]: c for c in R["predictions"][split]["components"] if c["pred"] == "P8"}
        claim(trs["ratio_tr"]["verdict"] == trs["ratio"]["verdict"] and
              trs["ratio_vix_tr"]["verdict"] == trs["ratio_vix"]["verdict"] and not trs["ratio_tr"]["counted"],
              f"{split}: P8 premium components on the trading clock give the same verdicts and are not counted")
    if FAILED:
        raise SystemExit("statements of sections/08_results.tex or F_results.tex no longer supported:\n  " + "\n  ".join(FAILED))

    # ---------------------------------------------------------------- write
    lines = ["% Written by code/scripts/results_text_macros.py -- do not edit by hand.  Input once, by",
             "% sections/08_results.tex.  Source of each value in the comment of its line (output/results_summary.json",
             f"% generated {R.get('generated_utc', '?')}).",
             ]
    for k in MAC:
        lines.append(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}% {SRC[k]}")
    (TAB / "results_text_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "results_text_macros.json").write_text(json.dumps(
        {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "results_summary_generated_utc": R.get("generated_utc"),
         "n_macros": len(MAC),
         "macros": {k: {"tex": MAC[k], "value": RAW[k], "source": SRC[k]} for k in MAC}}, indent=1), encoding="utf-8")
    print(f"wrote {len(MAC)} macros to tables/results_text_macros.tex and output/results_text_macros.json")


if __name__ == "__main__":
    main()
