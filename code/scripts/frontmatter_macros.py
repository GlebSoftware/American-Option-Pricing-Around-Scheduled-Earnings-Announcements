#!/usr/bin/env python
r"""Write tables/front_macros.tex: the numbers and word lists that the abstract, the introduction, the discussion
and the conclusion (sections/00_abstract.tex, 01_introduction.tex, 09_discussion.tex, 10_conclusion.tex) quote and
that no macro file loaded at that point carries, and check every statement those four sections make in words.

The abstract and the introduction come before Sections 6 and 7, which input tables/est_text_macros.tex and
tables/sample_macros.tex, so the few values of those files that the front matter needs are defined again here
(from the same JSON outputs, not from the .tex files).  The discussion quotes, in addition, a few cells of the
moneyness figure of the Results section and derived differences of the pre-registered cut tables, and the conclusion
the range of one verification ladder.  The script computes no statistic of its own: every macro is a rounding of a
JSON value written by another script, a difference of two such values, or the smallest or largest of a few values of a
script-written macro file, whose arithmetic the comment of its line states.

Statements in words.  Each sentence of the four sections that states a result in words (an ordering, a sign, a
verdict pattern, `about as much', `nearly symmetric') has a check below.  If a re-run of the pipeline no longer
supports one, this script stops before writing anything and names the statement, so that the text is revised
rather than the check.

Sources
  output/results_summary.json     predictions.<split>.overall, errors, mc, cuts, post, premium, p_vs_q,
                                  fig_moneyness, settings, alt_samples, eep, metric_comparison
  output/sample_summary.json      funnel.events.firms_kept
  output/estimation_text.json     histories.<split>.npast_median, npast_max
  tables/verif_macros.tex, est_macros.tex, est_text_macros.tex, data_macros.tex, recent_macros.tex,
  amcal_macros.tex                values read for the checks only (written by verif_macros.py, estimate_mc.py /
                                  estimate_firms.py, estimate_text.py, data_sample_tables.py, recent_price.py,
                                  results_amcal.py)

Outputs: tables/front_macros.tex (input by main.tex), output/front_macros.json (every value with its source).

Usage (from the paper folder):  python code/scripts/frontmatter_macros.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
TAB = ROOT / "tables"



def main() -> None:
    R = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    S = json.loads((OUT / "sample_summary.json").read_text(encoding="utf-8"))
    E = json.loads((OUT / "estimation_text.json").read_text(encoding="utf-8"))

    SPLITS = {"dev": "Dev", "holdout": "Hold"}
    WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine", 10: "ten"}

    MAC: dict[str, str] = {}
    SRC: dict[str, str] = {}
    RAW: dict[str, object] = {}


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
        if not re.fullmatch(r"Fr[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} is not letters only")
        if name in MAC:
            raise ValueError(f"duplicate macro {name}")
        MAC[name], SRC[name], RAW[name] = value, src, raw


    def tex_values(fname: str) -> dict[str, str]:
        """name -> value text of the one-line \\newcommand / \\providecommand definitions of a script-written file."""
        txt = (TAB / fname).read_text(encoding="utf-8")
        pat = r"\\(?:new|provide)command\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}"
        return {m.group(1): m.group(2) for m in re.finditer(pat, txt)}


    def num(v: str) -> float:
        """Numeric value of a macro text such as '1.14', '$-$0.52', '\\ensuremath{-}0.886', '+0.059', '1,281'."""
        s = v.replace("\\ensuremath{-}", "-").replace("$-$", "-").replace("\\ensuremath", "")
        s = s.replace("{", "").replace("}", "").replace("$", "").replace(",", "").replace("+", "").strip()
        m = re.match(r"^-?[0-9]*\.?[0-9]+", s)
        if not m:
            raise ValueError(f"not a number: {v!r}")
        return float(m.group(0))


    def ci(v: str) -> tuple[float, float, float]:
        """(point, lo, hi) of a macro text 'x [lo, hi]'."""
        parts = re.split(r"\s*\[\s*|\s*,\s*|\s*\]\s*", v.replace("$-$", "-").strip())
        vals = [float(p) for p in parts if p not in ("",)]
        return vals[0], vals[1], vals[2]


    VER = tex_values("verif_macros.tex")
    EST = {**tex_values("est_macros.tex"), **tex_values("est_text_macros.tex")}
    DAT = tex_values("data_macros.tex")
    REC = tex_values("recent_macros.tex")
    AMC = tex_values("amcal_macros.tex")
    RES = tex_values("results_macros.tex")

    # ---------------------------------------------------------------- sample sizes the abstract and introduction quote
    fk = S["funnel"]["events"]["firms_kept"]
    put("FrFirmsKept", fint(fk["all"]), "sample_summary.json funnel.events.firms_kept.all", fk["all"])
    put("FrFirmsKeptDev", fint(fk["dev"]), "sample_summary.json funnel.events.firms_kept.dev", fk["dev"])
    put("FrFirmsKeptHold", fint(fk["holdout"]), "sample_summary.json funnel.events.firms_kept.holdout", fk["holdout"])
    H = E["histories"]
    put("FrNpastMedHold", fint(H["holdout"]["npast_median"]), "estimation_text.json histories.holdout.npast_median",
        H["holdout"]["npast_median"])
    put("FrNpastMaxAll", fint(H["all"]["npast_max"]), "estimation_text.json histories.all.npast_max",
        H["all"]["npast_max"])

    # ---------------------------------------------------------------- verdict pattern of P1-P8 (pre-registered metric)
    OV = {s: R["predictions"][s]["overall"] for s in SPLITS}
    preds = sorted({k for k in OV["dev"] if re.fullmatch(r"P\d", k)}, key=lambda k: int(k[1:]))


    def plist(ps: list[str]) -> str:
        return ps[0] if len(ps) == 1 else ", ".join(ps[:-1]) + " and " + ps[-1]


    hold_both = [p for p in preds if OV["dev"][p] == "holds" and OV["holdout"][p] == "holds"]
    hold_only = [p for p in preds if OV["dev"][p] != "holds" and OV["holdout"][p] == "holds"]
    fail_both = [p for p in preds if OV["dev"][p] == "fails" and OV["holdout"][p] == "fails"]
    rest = [p for p in preds if p not in hold_both + hold_only + fail_both]
    put("FrNpredWords", WORDS[len(preds)], "number of predictions in results_summary.json predictions.dev.overall",
        len(preds))
    for nm, lst, what in (("HoldBoth", hold_both, "holds in dev and holdout"),
                          ("HoldOnly", hold_only, "holds in the holdout, not in dev"),
                          ("FailBoth", fail_both, "fails in dev and holdout")):
        if not lst:
            raise SystemExit(f"no prediction {what}: the sentences that list them must be rewritten")
        put(f"FrPred{nm}", plist(lst), f"predictions.<split>.overall: {what}", lst)
        put(f"FrN{nm}Words", WORDS[len(lst)], f"len of the list above ({what})", len(lst))

    # ---------------------------------------------------------------- moneyness figure: market and Kou-SEJ-Q against flat
    edges = R["settings"]["moneyness_bins"]
    inner, outer = edges[5], edges[6]                  # the bin [0.6, 1.0) and its mirror [-1.0, -0.6)
    put("FrMnyInner", f"{inner:.1f}", "settings.moneyness_bins[5]", inner)
    put("FrMnyOuter", f"{outer:.1f}", "settings.moneyness_bins[6]", outer)
    TILT = {}
    for split, stag in SPLITS.items():
        f = R["fig_moneyness"][split]["by_moneyness"]
        c = f["DJ-implied"]["center"]
        lo_i = min(range(len(c)), key=lambda i: abs(c[i] + (inner + outer) / 2))
        hi_i = min(range(len(c)), key=lambda i: abs(c[i] - (inner + outer) / 2))
        assert abs(c[hi_i] - (inner + outer) / 2) < 1e-9 and abs(c[lo_i] + (inner + outer) / 2) < 1e-9
        dj, q = f["DJ-implied"]["mean"], f["Kou-SEJ-Q"]["mean"]
        vals = {"MktFlatLow": -dj[lo_i], "MktFlatHigh": -dj[hi_i],
                "QFlatLow": q[lo_i] - dj[lo_i], "QFlatHigh": q[hi_i] - dj[hi_i]}
        TILT[split] = vals
        for k, v in vals.items():
            side = "lower" if k.endswith("Low") else "upper"
            how = ("minus mean error of DJ-implied (market minus flat level)" if k.startswith("Mkt") else
                   "mean error of Kou-SEJ-Q minus that of DJ-implied (model minus flat level)")
            put(f"Fr{k}{stag}", fm(v, 2), f"fig_moneyness.{split}.by_moneyness, {side} bin centered at "
                f"{c[lo_i] if side == 'lower' else c[hi_i]}: {how}", v)

    # ---------------------------------------------------------------- maturity profile: 5-15 minus 31-45 days RMSE


    def cutrow(split, key, label):
        return next(r for r in R["cuts"][split][key]["rows"] if str(r["label"]) == label)


    GAP = {}
    for split, stag in SPLITS.items():
        sh, lg = cutrow(split, "dte", "5--15"), cutrow(split, "dte", "31--45")
        for m, mt in (("BS-HV", "BSHV"), ("DJ-hist", "DJhist"), ("Kou-SEJ-P", "KouP"), ("Kou-SEJ-Q", "KouQ")):
            g = sh["rmse"][m]["pt"] - lg["rmse"][m]["pt"]
            GAP[(split, m)] = g
            put(f"FrDTEGap{mt}{stag}", fm(g, 1),
                f"cuts.{split}.dte: rmse.{m}.pt of row 5--15 minus that of row 31--45", g)

    # ---------------------------------------------------------------- American ladder through the announcement step
    # conclusion: range of the ratios of successive differences of Table verif-sej-american, Panel D (written by
    # verif_macros.py as VerSejLadRatioC..E from scheduled.S3.ladder.rows[2..4].ratio), rounded to one decimal
    lad = [num(VER[f"VerSejLadRatio{k}"]) for k in "CDE"]
    put("FrSejLadRatioMin", f"{min(lad):.1f}", "min of VerSejLadRatioC, D, E (tables/verif_macros.tex), one decimal",
        min(lad))
    put("FrSejLadRatioMax", f"{max(lad):.1f}", "max of VerSejLadRatioC, D, E (tables/verif_macros.tex), one decimal",
        max(lad))

    # ---------------------------------------------------------------- statements in words
    FAILED: list[str] = []


    def claim(ok: bool, text: str) -> None:
        if not ok:
            FAILED.append(text)


    def pt(x):
        return x["pt"] if isinstance(x, dict) else x


    # abstract and conclusion: observed orders as worded ("order two", "from the second refinement on")
    claim(num(VER["VerKouOrdAtmFineMin"]) >= 2.0 and num(VER["VerKouOrdAtmFineMax"]) < 2.1
          and num(VER["VerSejOrdMin"]) >= 2.0 and num(VER["VerSejOrdMax"]) < 2.1,
          "abstract: observed orders from the second refinement on are two (at least 2.00, below 2.1)")
    claim(num(VER["VerKouOrdOffFineMin"]) < num(VER["VerKouOrdAtmFineMin"]),
          "conclusion: off the money the observed orders reach below the at-the-money minimum")
    claim(3.5 < num(VER["VerAmRatioMin"]) and num(VER["VerAmRatioMax"]) < 4.6 and 3.5 < min(lad) and max(lad) < 4.6,
          "conclusion: American ratios of successive differences correspond to joint order about two")

    for split in SPLITS:
        em = R["errors"][split]["models"]
        mc = R["mc"][split]
        w, a, d = (cutrow(split, "delta", lab) for lab in ("0.15--0.35", "0.35--0.65", "0.65--0.85"))
        # abstract, introduction, conclusion
        claim(pt(mc["Mkt-ATM"]["vs_bshv"]) >= pt(mc["Kou-SEJ-Q"]["vs_bshv"]),
              f"{split}: the flat market ATM volatility removes at least as much of BS-HV's error as Kou-SEJ-Q")
        claim(all(pt(em["Mkt-ATM"][k]) <= pt(em["Kou-SEJ-Q"][k]) for k in ("rmse_ev", "rmse_vega_ev")),
              f"{split}: the flat market ATM volatility has an RMSE no larger than Kou-SEJ-Q's (both metrics)")
        claim(all(pt(em[m]["rmse_vega_ev"]) < pt(em["BS-HV"]["rmse_vega_ev"]) for m in ("DJ-hist", "Kou-SEJ-P")),
              f"{split}: the historical announcement variance lowers BS-HV's RMSE")
        claim(all(pt(w[k]["Kou-SEJ-Q"]) > pt(w[k]["DJ-implied"]) for k in ("rmse", "rmse_vega")),
              f"{split}: away from the money (wing bin) Kou-SEJ-Q fits worse than DJ-implied, both metrics")
        claim(pt(em["Kou-SEJ-Q"]["rmse_ev"]) > pt(em["DJ-implied"]["rmse_ev"]) and
              pt(em["Kou-SEJ-Q"]["rmse_vega_ev"]) > pt(em["DJ-implied"]["rmse_vega_ev"]),
              f"{split}: Kou-SEJ-Q worse than DJ-implied over all quotes, both metrics")
        claim(R["premium"][split]["overall"]["lo"] > 1, f"{split}: premium ratio interval above one")
        claim(pt(em["BS-HV"]["bias_ev"]) < 0 and pt(em["BS-HV"]["bias_vega_ev"]) < 0, f"{split}: BS-HV under-prices")
        # discussion: what the scheduled jump buys
        P = R["post"][split]
        claim(all(pt(P["post_red_vs_bshv"][m]) == 0 for m in ("DJ-hist", "Kou-SEJ-P")),
              f"{split}: after the announcement DJ-hist and Kou-SEJ-P coincide with BS-HV")
        claim(GAP[(split, "BS-HV")] > 0
              and all(0 < GAP[(split, m)] < GAP[(split, "BS-HV")] / 2 for m in ("DJ-hist", "Kou-SEJ-P"))
              and 0 < GAP[(split, "Kou-SEJ-Q")] < min(GAP[(split, "DJ-hist")], GAP[(split, "Kou-SEJ-P")]),
              f"{split}: the maturity gaps of DJ-hist and Kou-SEJ-P are less than half that of BS-HV (most of the "
              f"dependence removed), Kou-SEJ-Q's smaller still")
        # introduction, conclusion: on the quotes outside the two calibration expirations Kou-SEJ-Q is slightly
        # (less than 5 percent) better than DJ-implied
        oq, od = num(RES[f"ResRMSEOosKouQ{SPLITS[split]}"]), num(RES[f"ResRMSEOosDJimpl{SPLITS[split]}"])
        claim(0 < od - oq < 0.05 * od, f"{split}: out of calibration Kou-SEJ-Q slightly better than DJ-implied")
        # discussion: the VIX half of P4 holds for Kou-SEJ-Q
        p4 = {c["key"]: c["verdict"] for c in R["predictions"][split]["components"] if c["pred"] == "P4"}
        claim(p4.get("VIX_Kou-SEJ-Q") == "holds", f"{split}: the VIX half of P4 holds for Kou-SEJ-Q")
        C = P["atm_crush"]
        claim(all(abs(C["models"][m]["mean_pred"]) < 1 for m in ("BS-HV", "CRR-HV", "BS-IVlong")),
              f"{split}: models without an announcement predict a crush of less than one volatility point")
        ANN = ("DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg")
        claim(all(C["models"][m]["mean_pred"] > C["market_mean"] for m in ("DJ-implied", "Kou-SEJ-Q")) and
              all(C["models"][m]["mz_b"] < 1 for m in ANN),
              f"{split}: the calibrated option-implied models (DJ-implied, Kou-SEJ-Q) over-predict the crush; MZ slopes "
              f"below one")
        claim(all(0.5 * C["market_mean"] < C["models"][m]["mean_pred"] < 2 * C["market_mean"] for m in ANN),
              f"{split}: every announcement model predicts a crush of the market's order (between half and twice it)")
        claim(C["market_mean"] > 1, f"{split}: the market's ATM volatility falls across the announcement")
        # discussion: premium or mispricing
        claim(abs(pt(em["DJ-hist"]["bias_vega_ev"])) < 0.2 * pt(em["DJ-hist"]["rmse_vega_ev"]),
              f"{split}: DJ-hist's mean error is less than a fifth of its RMSE (dispersion, not level)")
        # discussion: where the residual is largest
        claim(all(pt(d["rmse"][m]) > max(pt(w["rmse"][m]), pt(a["rmse"][m])) for m in d["rmse"]),
              f"{split}: the in-the-money bin has the largest RMSE for every model")
        v = [cutrow(split, "vix", t) for t in ("T1", "T2", "T3")]
        claim(all(pt(v[2]["rmse"][m]) > max(pt(v[0]["rmse"][m]), pt(v[1]["rmse"][m]))
                  for m in ("Mkt-ATM", "DJ-implied", "Kou-SEJ-Q")),
              f"{split}: the option-implied models' errors largest in the top VIX tercile")
        pst = [cutrow(split, "past", t) for t in ("T1", "T2", "T3")]
        mcp = [pt(r["mc_vs_bshv"]["Kou-SEJ-Q"]) for r in pst]
        claim(mcp[0] < mcp[1] < mcp[2], f"{split}: Kou-SEJ-Q's share captured rises across past-move terciles {mcp}")
        comp = {c["key"]: c["verdict"] for c in R["predictions"][split]["components"] if c["pred"] == "P2"}
        claim(all(comp[f"wing_{m}"] == "fails" for m in ("DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q")) and
              all(comp[f"past_{m}"] == ("fails" if (split == "dev" and m == "DJ-hist") else "holds")
                  for m in ("DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q")),
              f"{split}: P2 wing half fails for every event-jump model; past half holds except DJ-hist in dev")
        prem = R["premium"][split]
        claim(prem["priced"]["ratio"] < prem["overall"]["ratio"],
              f"{split}: premium ratio on the priced events below that on all in-sample events")
        dte = [cutrow(split, "dte", lab) for lab in ("5--15", "16--30", "31--45")]
        mcq = [pt(r["mc_vs_bshv"]["Kou-SEJ-Q"]) for r in dte]
        claim(mcq[0] > mcq[1] > mcq[2], f"{split}: Kou-SEJ-Q's share captured falls with days to expiration {mcq}")
        mcd = [pt(r["mc_vs_bshv"]["Kou-SEJ-Q"]) for r in (w, a, d)]
        claim(mcd[1] == max(mcd) and mcd[2] == min(mcd), f"{split}: Kou-SEJ-Q's share captured largest at the money, "
              f"smallest in the money {mcd}")
        # discussion: the shape (moneyness figure)
        t = TILT[split]
        claim(t["MktFlatLow"] > 0 > t["MktFlatHigh"], f"{split}: market smile above the flat level below the forward "
              f"and below it above the forward, inner bins {t}")
        claim(t["QFlatLow"] > 0 and t["QFlatHigh"] > t["QFlatLow"],
              f"{split}: Kou-SEJ-Q raises both sides of the smile, the upper side more {t}")
        # discussion: early exercise (American subsample; frozen and post-freeze)
        sg = AMC
        stag = SPLITS[split]
        claim(num(sg[f"AmcBiasPutWingKouQ{stag}"]) < 0 and num(sg[f"AmcBiasCallDeepKouQ{stag}"]) < 0 and
              num(sg[f"AmcBiasPutDeepKouQ{stag}"]) > 0 and num(sg[f"AmcBiasCallWingKouQ{stag}"]) > 0,
              f"{split}: European Kou-SEJ-Q under-prices calls and puts below the forward and over-prices both above it")
        # discussion: pre-registration (literal variant differs from the primary only in P4, which holds with it)
        lit = [p for p in preds if OV[split][p] != OV[split][p + "_literal"]]
        claim(lit == ["P4"] and OV[split]["P4_literal"] == "holds",
              f"{split}: the literal variant changes only P4, to holds ({lit})")
        claim(not R["metric_comparison"][split]["overall_differences"], f"{split}: overall verdicts equal by metric")
        claim(OV[split]["P1"] == "fails" and OV[split]["P2"] == "fails" and OV[split]["P6"] == "fails",
              f"{split}: P1, P2 and P6 fail")

    # discussion and conclusion: development-only patterns of P3 and P8
    p3 = next(c for c in R["predictions"]["dev"]["components"] if c["pred"] == "P3" and c["counted"])
    claim(OV["dev"]["P3"] == "fails" and -0.01 < pt(p3["stat"]) < 0, "dev: P3 fails on a negative difference of less "
          "than 0.01 points")
    claim(OV["dev"]["P8"] == "inconclusive" and OV["holdout"]["P8"] == "holds", "P8: dev inconclusive, holdout holds")
    claim(num(RES["ResPQweeklyNDev"]) < float(R["settings"]["min_events_verdict"]),
          "dev: fewer weekly events than the minimum of a judged component")
    claim(num(RES["ResNeventsOosHold"]) < 100, "holdout: out-of-calibration quotes come from few events (< 100)")
    claim(abs(num(RES["ResDMtKouQvsDJimplOosHold"])) < 1.96,
          "holdout: out of calibration the difference between Kou-SEJ-Q and DJ-implied is not significant")

    # discussion: premium on the priced events, recent study
    pp = R["premium"]["holdout"]["priced"]
    claim(pp["lo"] < 1 < pp["hi"], "holdout: premium on the priced events has an interval that contains one")
    rp = ci(REC["RecPremRatio"])
    claim(rp[1] < 1 < rp[2], "recent: ratio of implied to realized announcement sd has an interval that contains one")
    claim(num(REC["RecRMSEKouQ"]) >= num(REC["RecRMSEDJimpl"]) and num(REC["RecShapeWing"]) < 0
          and num(REC["RecShapeATM"]) < 0, "recent: the double-exponential shape does not beat the Gaussian")
    claim(num(REC["RecRMSEKouQ"]) - num(REC["RecRMSEDJimpl"]) < 0.05 * num(REC["RecRMSEDJimpl"]),
          "recent: on the out-of-sample expiration Kou-SEJ-Q is only slightly (less than 5 percent) worse")
    claim(num(REC["RecRMSEKouQAm"]) < num(REC["RecRMSEKouQ"]), "recent: the American premium lowers the error")
    rq, rl = ci(REC["RecMCLKouQ"]), ci(REC["RecMCKouQ"])
    claim(rq[1] < 0 < rq[2] and rl[1] > 0, "recent: gain over BS-IVlong has an interval containing zero")

    # discussion: estimation section (shape of the announcement law under P)
    claim(num(EST["EstSignDispPAll"]) > 0.05, "estimation: homogeneity of the up share not rejected at 5%")
    claim(-0.5 < num(EST["EstStdSkewAll"]) < 0 and 0.9 < num(EST["EstStdUpDownAll"]) < 1.1,
          "estimation: pooled law slightly negatively skewed, mean up and down moves of nearly equal size")
    for sp in ("Dev", "Hold"):
        claim(num(EST[f"EstPredTfour{sp}DiffLo"]) > 0 and num(EST[f"EstPredLap{sp}DiffLo"]) > 0,
              f"estimation {sp}: Student t4 and Laplace beat the Gaussian with intervals above zero")
        claim(num(EST[f"EstPredDEP{sp}VsGPLo"]) < 0 < num(EST[f"EstPredDEP{sp}VsGPHi"]),
              f"estimation {sp}: firm-shape Kou-SEJ-P law indistinguishable from the corrected Gaussian")
        claim(num(EST[f"EstPredDEPPool{sp}VsDEPLo"]) > 0, f"estimation {sp}: pooled shape beats the firm shape")
        claim(num(EST[f"EstPredDEPPool{sp}VsGPLo"]) > 0, f"estimation {sp}: pooled shape beats the corrected Gaussian")
        claim(num(EST[f"EstPredDE{sp}MedDiff"]) < 0, f"estimation {sp}: sign-split DE loses to the Gaussian in median")
    claim(num(EST["EstRegSteepPctAll"]) > 50 and num(EST["EstRegClippedPctAll"]) > 25,
          "estimation: clipped prereg fits common, and in most the market skew is steeper than the family allows")
    claim(num(EST["EstCalJRatioLoAll"]) > 1, "estimation: Kou-SEJ-Q needs more variance than the decomposition "
          "(10th percentile above one)")
    claim(num(EST["EstRegMedPAll"]) > num(EST["EstKPMedPAll"]) + 0.1 and num(EST["EstRegMedPAll"]) > 0.5,
          "estimation: the zero-mean law fitted to the skew has a larger up share than the historical laws")
    claim(num(EST["EstPremHoldLo"]) > 1 and num(EST["EstPremDevLo"]) > 1, "estimation: premium intervals above one")
    claim(num(EST["EstDeSigJSdTwelve"]) >= 0.3, "estimation: at twelve moves the variance is known only to within a "
          "large fraction of its size")
    MC_ROWS = {"Eight": 8, "Twelve": 12, "Twenty": 20, "Forty": 40}     # the n of the EstDeSigJSd<n> rows of Table est-delaw
    assert all(f"EstDeSigJSd{k}" in EST for k in MC_ROWS)
    claim(min(MC_ROWS.values(), key=lambda n: (abs(n - H["holdout"]["npast_median"]), n)) == 12,
          "estimation: n = 12 is the Monte Carlo history length nearest the median holdout history")
    claim(num(EST["EstDeSigJSdTwelve"]) > num(RES["ResPremHold"]) - 1,
          "the noise of a twelve-move history (sd / truth) exceeds the holdout premium (ratio - 1)")
    claim(num(EST["EstAicDEtrueDETwenty"]) < 50, "estimation: AIC picks the true DE law in fewer than half the samples of 20")
    claim(num(EST["EstRidgeAtBoundTwoFifty"]) > 50, "estimation: background intensity at the search bound in most samples")
    claim(num(EST["EstImplOverHistDev"]) < 1 < num(EST["EstImplOverHistHold"]) and
          num(EST["EstHistOverRealDev"]) > 1 > num(EST["EstHistOverRealHold"]),
          "estimation: the history errs in both directions (Panel F)")
    claim(num(EST["EstPremVixHighDev"]) > num(EST["EstPremVixMidDev"]) > num(EST["EstPremVixLowDev"]) and
          num(EST["EstPremPastHighHold"]) < num(EST["EstPremPastLowHold"]),
          "estimation: premium rises with the VIX in dev and falls with the past move in the holdout")
    claim(num(EST["EstAbsHistPAll"]) < num(EST["EstAbsRealAll"]) < num(EST["EstAbsImplGaussAll"]),
          "estimation: median expected |move|: Kou-SEJ-P law < realized < option-implied Gaussian")

    # discussion: early exercise
    claim(num(RES["ResEEPFDPutMedDev"]) < 0.005, "dev: median put premium negligible")
    claim(num(RES["ResEEPFDPutMedPctHold"]) < 1, "holdout: median put premium below one percent of the European price")
    claim(num(RES["ResEEPFDPutRedDev"]) <= 0.5, "dev: the American price does not help puts")
    claim(num(REC["RecEvents"]) > num(RES["ResNeventsOosHold"]), "recent: more chains than the main out-of-calibration test")
    claim(ci(RES["ResEEPFDDivRedHold"] + " " + RES["ResEEPFDDivRedHoldCI"])[1] > 0 and
          ci(RES["ResEEPFDDivRedDev"] + " " + RES["ResEEPFDDivRedDevCI"])[1] > 0,
          "American price helps dividend calls in both samples")
    claim(num(RES["ResEEPFDPutRedHold"]) < 0, "holdout: frozen American Kou-SEJ-Q worse on puts")
    sr = ci(AMC["AmcShareRemovedPutAllbinsAmCalHold"] + " " + AMC["AmcShareRemovedPutAllbinsAmCalHoldCI"])
    claim(0 < sr[1] and sr[2] < 50, "holdout: the consistent calibration removes part (less than half) of the put rise")
    rp_iv = ci(AMC["AmcRedPutAllbinsAmCalvsKouQHold"] + " " + AMC["AmcRedPutAllbinsAmCalvsKouQHoldCI"])
    rp_v = ci(AMC["AmcRedvegaPutAmCalvsKouQHold"] + " " + AMC["AmcRedvegaPutAmCalvsKouQHoldCI"])
    claim(rp_iv[0] < 0 and rp_iv[1] < 0 < rp_iv[2] and rp_v[2] < 0,
          "holdout: consistently calibrated American price does not help puts (IV: interval contains zero; vega: worse)")
    rc = ci(AMC["AmcRedCallDivAllbinsAmCalvsKouQHold"] + " " + AMC["AmcRedCallDivAllbinsAmCalvsKouQHoldCI"])
    claim(rc[1] > 0, "holdout: consistently calibrated American price helps dividend calls")
    claim(num(AMC["AmcBiasPutDeepKouQHold"]) > 0, "holdout: European Kou-SEJ-Q over-prices in-the-money puts")

    # limitations: after the freeze, the edits of frozen files are a caption, non-numerical code (the code releases) and
    # the ex-ante bug fix; one data correction; the re-pricings after the code edits reproduced every frozen price
    FZ = json.loads((OUT / "spec_freeze.json").read_text(encoding="utf-8"))
    code_edits = [a for a in FZ.get("amendments", []) if a.get("files")]
    claim(len(code_edits) >= 1 and all(str(a.get("reason", "")).startswith(
              ("caption string only", "code release", "bug fix of the ex-ante block")) for a in code_edits),
          "freeze: the later edits of frozen files are a caption, the code releases (non-numerical code) and the ex-ante "
          f"bug fix ({[str(a.get('reason', ''))[:40] for a in code_edits]})")
    claim(sum(str(a.get("reason", "")).startswith("data-error correction") for a in FZ.get("amendments", [])) == 1,
          "freeze: one data-error correction recorded")
    ih = [a for a in FZ.get("amendments", []) if a.get("kind") == "input_hashes"]
    t_corr_fz = next(a["time_utc"] for a in FZ["amendments"] if str(a.get("reason", "")).startswith("data-error correction"))
    post_corr = [a for a in ih if a["time_utc"] > t_corr_fz]
    PRICED = "data/derived/results_priced.parquet"
    claim(len(post_corr) >= 2 and post_corr[-1]["time_utc"] > max(a["time_utc"] for a in code_edits) and
          len({a["inputs"][PRICED]["sha256"] for a in post_corr}) == 1,
          "freeze: the re-pricings after the code edits reproduced the priced quotes of the re-pricing after the data "
          "correction (one sha256 of results_priced.parquet in every input-hash record since then)")

    # discussion and limitations added after the review: trading clock, placebo, week clusters, early exercise
    claim(num(EST["EstPremTrDev"]) < num(EST["EstPremDev"]) and num(EST["EstPremTrHold"]) < num(EST["EstPremHold"]),
          "discussion: the trading clock lowers the premium ratio in both samples")
    claim(num(EST["EstPremTrWkHoldLo"]) <= 1 <= num(EST["EstPremTrWkHoldHi"]),
          "abstract/discussion: holdout trading-clock interval with announcement-week clusters contains one")
    claim(num(EST["EstPlacPostVixDiffDevLo"]) > 0 and num(EST["EstPlacPostVixDiffHoldLo"]) > 0,
          "discussion: the placebo decomposition rose with the VIX")
    claim(num(EST["EstPremDev"]) - 1 > max(num(EST["EstPlacPostDev"]), num(EST["EstPlacBgDev"])) and
          num(EST["EstPremHold"]) - 1 < min(num(EST["EstPlacPostHold"]), num(EST["EstPlacBgHold"])),
          "discussion: the development premium exceeds both placebos, the holdout one does not")
    CSW = R["cluster_sensitivity"]["week"]
    claim(all(len([f for f in CSW["predictions_flips"][s] if f["counted"]]) == 1 for s in ("dev", "holdout"))
          and not any(CSW["predictions_overall_differences"][s] for s in ("dev", "holdout")),
          "limitations: with announcement weeks resampled one component verdict changes in each sample, no prediction")
    claim(num(RES["ResEEPFDPutShareHSHold"]) < 5 and num(RES["ResEEPFDDivShareHSHold"]) < 50,
          "discussion: the premium rarely exceeded the half-spread")
    claim(num(VER["VerModEEPA"]) / num(VER["VerModPutA"]) < 0.01, "discussion/Section 5: the premia are a fraction of a "
          "percent of the price in the verification study")
    GPh = R["gauss_p"]["holdout"]["iv"]["all"]
    claim(GPh["variance_part"]["lo"] > 0 and GPh["variance_part"]["pt"] > GPh["shape_part"]["pt"],
          "discussion: a Gaussian law with Kou-SEJ-P's variance puts most of the holdout difference on the variance")
    for s_ in ("dev", "holdout"):
        ab_ = R["atm_delta_bins"][s_]["by_bin"]
        for m_ in ("Kou-SEJ-Q", "DJ-implied"):
            claim(ab_["deep"]["rmse_atm"][m_]["pt"] > max(ab_["atm"]["rmse_atm"][m_]["pt"], ab_["wing"]["rmse_atm"][m_]["pt"]),
                  f"discussion/conclusion {s_}: with ATM-IV delta bins the in-the-money residual of {m_} is still the largest")

    # limitations: selection toward liquid, higher-priced names; decomposition rarely negative
    claim(num(DAT["DatKeptPriceOnePct"]) < num(DAT["DatKeptPriceTwoPct"]) < num(DAT["DatKeptPriceThreePct"]) and
          num(DAT["DatKeptSpreadOnePct"]) > num(DAT["DatKeptSpreadTwoPct"]) > num(DAT["DatKeptSpreadThreePct"]),
          "data: kept share rises with the price tercile and falls with the spread tercile")
    claim(num(DAT["DatDJNegKeptPct"]) < 5, "data: the decomposition is negative for few kept events")

    if FAILED:
        raise SystemExit("statements of the abstract, introduction, discussion or conclusion no longer supported:\n  "
                         + "\n  ".join(FAILED))

    # ---------------------------------------------------------------- clashes with the other macro files
    others = {}
    for f in sorted(TAB.glob("*macros*.tex")):
        if f.name == "front_macros.tex":
            continue
        for k in tex_values(f.name):
            others[k] = f.name
    clash = sorted(k for k in MAC if k in others)
    if clash:
        raise SystemExit(f"macro names already defined elsewhere: {clash}")
    notation = (ROOT / "sections" / "notation.tex").read_text(encoding="utf-8")
    clash = sorted(k for k in MAC if re.search(r"\\" + k + r"(?![A-Za-z])", notation))
    if clash:
        raise SystemExit(f"macro names used in sections/notation.tex: {clash}")

    # ---------------------------------------------------------------- write
    lines = ["% Written by code/scripts/frontmatter_macros.py -- do not edit by hand.  Input once, by main.tex.",
             "% Values quoted by sections/00_abstract.tex, 01_introduction.tex, 09_discussion.tex and 10_conclusion.tex;",
             f"% source of each value in the comment of its line (output/results_summary.json generated "
             f"{R.get('generated_utc', '?')}).",
             ]
    for k in MAC:
        lines.append(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}% {SRC[k]}")
    (TAB / "front_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "front_macros.json").write_text(json.dumps(
        {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "results_summary_generated_utc": R.get("generated_utc"),
         "n_macros": len(MAC), "statements_checked": "all passed",
         "macros": {k: {"tex": MAC[k], "value": RAW[k], "source": SRC[k]} for k in MAC}}, indent=1), encoding="utf-8")
    print(f"wrote {len(MAC)} macros to tables/front_macros.tex and output/front_macros.json; every statement holds")


if __name__ == "__main__":
    main()
