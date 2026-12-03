"""data_sample_tables.py -- numbers and appendix tables for the Data section (Section 7) and Appendix D.

Reads only files written by the other scripts (no network, no read of the options database):
  output/data_summary.json, output/coverage_stats.json, output/rates_summary.json   (data_*.py)
  output/sample_events_summary.json                                               (sample_events.py)
  output/sample_summary.json                                                      (sample_quotes.py)
  output/recent_data_summary.json, data/raw/recent_universe.csv,
  data/raw/recent_upcoming_events.csv                                             (data_recent.py)
  data/raw/MANIFEST.json, data/raw/MANIFEST_recent.json                           (retrieval dates)
  data/derived/snapshots.parquet, data/derived/coverage.parquet (presence only),
  data/derived/sample_calendar_clean.parquet, data/derived/events.parquet,
  data/derived/sample_quotes.parquet (event_id, keep, has_dividend_pre only)

Writes
  tables/data_macros.tex        \\newcommand{\\Dat...}{...}: every number quoted in sections/07_data.tex and
                                sections/D_data.tex that is not already a macro of tables/sample_macros.tex
                                (loaded once by main.tex)
  tables/data_snapshots.tex     tab:data-snapshots   snapshot regimes, cleaning rules and anomalies
  tables/data_events.tex        tab:data-events      calendar cleaning, snapshot matching, lags
  tables/data_renames.tex       tab:data-renames     linked ticker changes, unlinked ones, reused tickers
  tables/data_parity_rule.tex   tab:data-parity-rule parity tolerance rule against the plain 1% rule
  tables/data_filters.tex       tab:data-filters     single-filter failures, bound diagnostics, post-event
                                                     link, weekly settlement spots
  tables/data_terciles.tex      tab:data-terciles    development-sample tercile cut points, kept shares
  tables/data_inputs.tex        tab:data-inputs      event-level inputs at d_pre of the kept events
  output/data_sample_tables.json  every number written above

Run:  python code/scripts/data_sample_tables.py      (about 10 s)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

T0 = time.time()
OUT = kd.OUTPUT_DIR
TAB = kd.TABLES_DIR
HEADER = "% Written by code/scripts/data_sample_tables.py -- do not edit by hand."
ABSENT_DAYS = 30            # an unmatched announcement whose symbol has no snapshot within this many calendar days


# --------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------
def fint(x) -> str:
    return f"{int(round(float(x))):,}"


def fnum(x, nd=1) -> str:
    return f"{float(x):.{nd}f}"


def fpct(x, nd=1) -> str:
    """share in [0, 1] -> percent string without the sign."""
    return f"{100.0 * float(x):.{nd}f}"


def fdate(s) -> str:
    ts = pd.Timestamp(s)
    return f"{ts.day} {ts.strftime('%B')} {ts.year}"


def iso(s) -> str:
    return str(pd.Timestamp(s).date())


def frange(vals, nd=1, scale=1.0) -> str:
    """'a' if all values round to the same string, else 'a--b'."""
    v = [float(x) * scale for x in vals]
    lo, hi = f"{min(v):.{nd}f}", f"{max(v):.{nd}f}"
    return lo if lo == hi else f"{lo}--{hi}"


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#").replace("$", r"\$"))


def load(p: Path) -> dict:
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


MACROS: dict[str, str] = {}
NUMBERS: dict = {}


def mac(name: str, value: str, raw=None) -> None:
    if not re.fullmatch(r"Dat[A-Za-z]+", name):
        raise ValueError(f"macro name must be Dat + letters: {name}")
    if re.fullmatch(r"-[\d.,]+", value):          # typographic minus for negative numbers
        value = "$-$" + value[1:]
    if name in MACROS and MACROS[name] != value:
        raise ValueError(f"macro {name} defined twice with different values")
    MACROS[name] = value
    NUMBERS[name] = raw if raw is not None else value


def table(label: str, caption: str, body: list[str], colspec: str, size: str = r"\small", colsep: str = "4pt",
          resize: bool = True, extra_after: list[str] | None = None) -> str:
    lines = [HEADER, r"\begin{table}[tbp]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
             f"\\setlength{{\\tabcolsep}}{{{colsep}}}"]
    if resize:
        lines.append(r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{colspec}}}")
    lines += body
    lines.append(r"\end{tabular}" + ("}" if resize else ""))
    if extra_after:
        lines += extra_after
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write(name: str, text: str) -> None:
    (TAB / name).write_text(text, encoding="utf-8")
    print(f"  wrote tables/{name}")


# --------------------------------------------------------------------------------------
def main() -> None:
    ds = load(OUT / "data_summary.json")
    cs = load(OUT / "coverage_stats.json")
    rs = load(OUT / "rates_summary.json")
    se = load(OUT / "sample_events_summary.json")
    sq = load(OUT / "sample_summary.json")
    rd = load(OUT / "recent_data_summary.json")
    man = load(kd.DATA_RAW / "MANIFEST.json")
    man_rec = load(kd.DATA_RAW / "MANIFEST_recent.json")
    print("inputs loaded")

    snap = pd.read_parquet(kd.DATA_DERIVED / "snapshots.parquet")
    snap["date"] = pd.to_datetime(snap["date"])
    snap["effective_date"] = pd.to_datetime(snap["effective_date"])
    cal = pd.read_parquet(kd.DATA_DERIVED / "sample_calendar_clean.parquet")
    for c in ("E", "d_pre", "d_post"):
        cal[c] = pd.to_datetime(cal[c])
    ev = pd.read_parquet(kd.DATA_DERIVED / "events.parquet")
    for c in ("E", "d_pre", "d_post"):
        ev[c] = pd.to_datetime(ev[c])
    q = pd.read_parquet(kd.DATA_DERIVED / "sample_quotes.parquet", columns=["event_id", "keep", "has_dividend_pre"])
    kept_ids = set(q.loc[q["keep"], "event_id"].unique())
    ev["kept"] = ev["event_id"].isin(kept_ids)
    div_ev = q[q["keep"]].groupby("event_id")["has_dividend_pre"].any()
    ev["kept_dividend_in_life"] = ev["event_id"].map(div_ev).fillna(False).astype(bool)
    print(f"events {len(ev)}, kept events {int(ev['kept'].sum())}")

    tot = ds["coverage_stats"]["totals"]
    # ============================================================ design parameters (from the scripts' JSON)
    pe, pq_ = se["parameters"], sq["parameters"]
    mac("DatWindowFirst", fdate(pe["window"][0]))
    mac("DatWindowLast", fdate(pe["window"][1]))
    mac("DatDevLast", fdate(pe["dev_end"]))
    mac("DatHoldFirst", fdate(pd.Timestamp(pe["dev_end"]) + pd.Timedelta(days=1)))
    mac("DatMaxLag", str(pe["max_lag_tdays"]))
    mac("DatDTEMin", str(pe["dte_min"]))
    mac("DatDTEMax", str(pe["dte_max"]))
    mac("DatWeeklyMaxDays", str(pe["weekly_max_days_after_E"]))
    mac("DatHVWindow", str(pe["hv_window_tdays"]))
    mac("DatHVMaxGap", str(pe["hv_max_gap_tdays"]))
    mac("DatEventPad", str(pe["event_pad_tdays"]))
    mac("DatMinPast", str(pe["min_past_for_dj_hist"]))
    mac("DatProjStep", str(pe["projection_step_days"]))
    mac("DatClusterDays", str(pe["cluster_days"]))
    mac("DatSpreadMax", fpct(pq_["spread_max"], 0))
    mac("DatSpreadCore", fpct(pq_["spread_core"], 0))
    mac("DatMidMin", f"{pq_['mid_min']:.2f}")
    mac("DatDeltaLo", f"{pq_['delta_range'][0]:.2f}")
    mac("DatDeltaHi", f"{pq_['delta_range'][1]:.2f}")
    mac("DatIVLo", f"{pq_['iv_range_open'][0]:.2f}")
    mac("DatIVHi", f"{pq_['iv_range_open'][1]:g}")
    mac("DatMinStrikes", str(pq_["min_strikes_per_side"]))
    mac("DatAbsentDays", str(ABSENT_DAYS))

    # ============================================================ retrieval dates
    ret_dates = sorted({iso(v["retrieved_utc"]) for v in man["files"].values()})
    if len(ret_dates) != 1:
        print(f"  note: several retrieval dates {ret_dates}; the macro states the range")
    mac("DatRetrieved", fdate(ret_dates[0]) if len(ret_dates) == 1 else f"{fdate(ret_dates[0])}--{fdate(ret_dates[-1])}")
    mac("DatRetrievedRecent", fdate(man_rec["last_call_utc"]))

    # ============================================================ option database
    mac("DatOptRows", fint(tot["n"]))
    mac("DatOptSymbols", fint(tot["n_symbols"]))
    mac("DatOptDates", fint(tot["n_dates"]))
    mac("DatOptFirst", fdate(tot["dmin"]))
    mac("DatOptLast", fdate(tot["dmax"]))
    mac("DatOptLastExp", fdate(tot["emax"]))
    mac("DatOptZeroBidPct", fpct(tot["zero_bid_share"]))
    mac("DatOptVendorMissingPct", fpct(tot["vol_missing_share"]))
    mac("DatOptMedSpreadPct", fpct(tot["med_rel_spread"]))
    eff_total = int(snap.loc[~snap["is_redundant"], "effective_date"].nunique())
    mac("DatEffectiveDays", fint(eff_total))
    mac("DatSymbolsGeHundred", fint(cs["symbols"]["n_with_ge_100_snapshots"]))

    # regimes
    reg = cs["regimes"]
    for key, nm in (("weekly (Saturday label)", "Weekly"), ("Mon/Wed/Fri", "MWF"), ("daily", "Daily")):
        mac(f"DatReg{nm}N", fint(reg[key]["n"]))
        mac(f"DatReg{nm}First", fdate(reg[key]["first"]))
        mac(f"DatReg{nm}Last", fdate(reg[key]["last"]))
    # share of NYSE trading days covered inside the Mon/Wed/Fri regime (pooled)
    td = kd.nyse_trading_days()
    a, b = pd.Timestamp(reg["Mon/Wed/Fri"]["first"]), pd.Timestamp(reg["Mon/Wed/Fri"]["last"])
    td_mwf = td[(td >= a - pd.Timedelta(days=1)) & (td <= b)]
    eff_mwf = snap.loc[(~snap["is_redundant"]) & (snap["effective_date"] >= td_mwf.min()) & (snap["effective_date"] <= b),
                       "effective_date"].nunique()
    cov_mwf = eff_mwf / len(td_mwf)
    mac("DatCoveredMWFPct", fpct(cov_mwf, 0), cov_mwf)
    td_d = td[(td >= pd.Timestamp(reg["daily"]["first"])) & (td <= pd.Timestamp(reg["daily"]["last"]))]
    eff_d = snap.loc[(~snap["is_redundant"]) & (snap["effective_date"] >= td_d.min()), "effective_date"].nunique()
    mac("DatCoveredDailyPct", fpct(eff_d / len(td_d), 0), eff_d / len(td_d))

    # snapshot anomalies
    nt = snap[~snap["is_trading_day"]]
    mac("DatNonTradingLabels", fint(len(nt)))
    mac("DatRedundant", fint(int(snap["is_redundant"].sum())))
    nt_keep = nt[~nt["is_redundant"]]
    mac("DatNonTradingKept", fint(len(nt_keep)))
    sat_keep = nt_keep[nt_keep["weekday"] == "Sat"]
    mac("DatSaturdayKept", fint(len(sat_keep)))
    mac("DatDupTwentyPairs", fint(int(snap["dup20_prev"].sum())))
    mac("DatDupFullPairs", fint(int(snap["dup_full_prev"].sum())))
    mac("DatPartial", fint(int(snap["is_partial"].sum())))
    mac("DatStaleNegRows", fint(cs["negative_dte_rows_total"]))
    mac("DatStaleNegDates", fint(len(cs["negative_dte_dates"])))
    mac("DatZeroDteRows", fint(cs["zero_dte_rows_total"]))
    s_ne = snap[~snap["is_redundant"]].sort_values("effective_date").reset_index(drop=True)
    gi = s_ne["gap_tdays_prev_effective"].idxmax()
    gap_next, gap_prev = s_ne.loc[gi, "effective_date"], s_ne.loc[gi - 1, "effective_date"]
    mac("DatGapLast", fdate(gap_prev))
    mac("DatGapNext", fdate(gap_next))
    mac("DatGapTdays", fint(s_ne.loc[gi, "gap_tdays_prev_effective"]))

    # expirations per symbol-date (pooled over years, weights = symbol-dates)
    epy = cs["expirations_per_symbol_date_by_year"]
    yrs = [y for y in epy if int(y) >= 2020]
    w = np.array([epy[y]["n_symbol_dates"] for y in yrs], float)
    exp_mean = float(np.sum(w * np.array([epy[y]["mean"] for y in yrs])) / w.sum())
    exp3 = float(np.sum(w * np.array([epy[y]["share_3plus"] for y in yrs])) / w.sum())
    mac("DatExpMean", fnum(exp_mean, 2), exp_mean)
    mac("DatExpShareThreePct", fpct(exp3, 0), exp3)
    fe = cs["first_expiration_by_year"]
    mac("DatNearDTE", frange([fe[y]["median_dte1"] for y in yrs], 0))
    wk = cs["expirations_by_type"]["weekly"]
    mo = cs["expirations_by_type"]["monthly"]
    mac("DatWeeklyInsidePct", fpct(wk["share_inside_11"]))
    mac("DatWeeklyLastDTE", fint(wk["median_dte_last"]))
    mac("DatMonthlyInsidePct", fpct(mo["share_inside_11"]))
    mac("DatMonthlyLastDTE", fint(mo["median_dte_last"]))
    shw = ds["table_data_coverage"]["rows"]["share_weekly"]["values"]
    mac("DatWeeklyCellPct", frange([shw[y] for y in shw if int(y) >= 2020], 0, 100.0))

    # parity spot (all symbol-dates)
    pr = ds["parity_runtime"]
    mac("DatParityRows", fint(pr["parity_rows"]))
    mac("DatParityMedPairs", fint(pr["median_n_pairs_valid"]))
    mac("DatParityMedDispPct", fpct(pr["median_dispersion"], 2))
    mac("DatParityPNinetyDispPct", fpct(pr["p90_dispersion"], 1))
    mac("DatParityOkPct", fpct(pr["parity_ok_share"]))
    pc = ds["parity_check"]
    mac("DatPChkSymbols", fint(pc["n_symbols"]))
    mac("DatPChkN", fint(pc["overall"]["n"]))
    mac("DatPChkMedPct", fpct(pc["overall"]["median_abs_dev"], 2))
    mac("DatPChkPNinetyFivePct", fpct(pc["overall"]["p95_abs_dev"], 2))
    mac("DatPChkWithinPct", fpct(pc["overall"]["share_within_1pct"]))
    mac("DatPChkSplitLike", fint(pc["overall"]["n_split_like"]))
    mac("DatPChkMaxMonthlyPct", fnum(ds["fig_parity"]["max_monthly_p95_pct"], 1))
    worst = min(pc["by_year"], key=lambda y: pc["by_year"][y]["share_within_1pct"])
    mac("DatPChkWorstYear", str(worst))
    mac("DatPChkWorstYearPct", fpct(pc["by_year"][worst]["share_within_1pct"]))
    pvc = pd.read_parquet(kd.DATA_DERIVED / "parity_vs_close.parquet", columns=["effective_date", "abs_dev"])
    pvc["month"] = pd.to_datetime(pvc["effective_date"]).dt.to_period("M")
    p95m = pvc.groupby("month")["abs_dev"].quantile(0.95)
    mmax = p95m.idxmax()
    mac("DatPChkMaxMonth", f"{mmax.to_timestamp().strftime('%B')} {mmax.year}")
    mac("DatPChkMaxMonthPct", fpct(p95m.max(), 1))
    mac("DatEtfNoEarnings", fint(len(ds["earnings"]["etf_flag_without_earnings"])))

    # rates, VIX, dividends, splits
    mac("DatRateMinPct", fpct(rs["r_1m_min"], 2))
    mac("DatRateMaxPct", fpct(rs["r_1m_max"], 2))
    mac("DatRateFfill", fint(rs["trading_days_r1m_forward_filled"]))
    mac("DatRateFred", fint(rs["n_fred_fallback_days"]))
    mac("DatVixMin", fnum(rs["vix_min"], 2))
    mac("DatVixMax", fnum(rs["vix_max"], 2))
    mf = man["files"]
    mac("DatDivRows", fint(mf["data/raw/dividends.parquet"]["rows"]))
    mac("DatDivSymbols", fint(mf["data/raw/dividends.parquet"]["n_symbols_with_rows"]))
    mac("DatSplitRows", fint(mf["data/raw/splits.parquet"]["rows"]))
    mac("DatSplitSymbols", fint(mf["data/raw/splits.parquet"]["n_symbols_with_rows"]))
    mac("DatSplitDupDropped", fint(se["splits_deduplicated_rows_dropped"]))
    mac("DatTreasuryRows", fint(mf["data/raw/us_treasury.parquet"]["rows"]))
    mac("DatOhlcvRows", fint(mf["data/raw/ohlcv_subset.parquet"]["rows"]))
    mac("DatOhlcvRequests", fint(mf["data/raw/ohlcv_subset.parquet"]["n_requests"]))

    # ============================================================ earnings calendar
    ea = ds["earnings"]
    mac("DatCalRows", fint(ea["rows"]))
    mac("DatCalSymbols", fint(ea["symbols"]))
    mac("DatCalFirst", fdate(ea["date_min"]))
    mac("DatCalLast", fdate(ea["date_max"]))
    mac("DatCalAMC", fint(ea["when_counts"]["After market close"]))
    mac("DatCalBMO", fint(ea["when_counts"]["Before market open"]))
    mac("DatCalNull", fint(ea["when_counts"]["<NULL>"]))
    mac("DatCalNullPct", fpct(ea["when_null_share"]))
    mac("DatCalNullWindowPct", fpct(ea["rows_options_symbols_window_when_null_share"]))
    mac("DatCalRollRows", fint(ea["consecutive_gap_lt_30d"]))
    mac("DatCalRollNullPct", fpct(ea["consecutive_gap_lt_30d_share_null_when"], 0))
    mac("DatOptSymbolsNoCal", fint(ea["options_symbols_without_any_earnings_row"]))
    mac("DatEtfFlagWithEarnings", fint(len(ea["etf_flag_but_has_earnings_in_window"])))
    cf = se["calendar_funnel"]
    mac("DatCalOptRows", fint(cf["rows_option_symbols"]))
    mac("DatCalOptSymbols", fint(cf["option_symbols_with_rows"]))
    mac("DatCalWeekend", fint(cf["rows_weekend_dropped"]))
    mac("DatCalRowsWindow", fint(cf["rows_in_window_before_collapse"]))
    # rolled projections inside the window: events built from more than one calendar row
    multi = cal["n_cluster_rows"] > 1
    mac("DatCalMultiRowEvents", fint(int(multi.sum())))
    mac("DatCalChosenNotLast", fint(cf["clusters_where_chosen_not_last"]))
    mac("DatEventsClean", fint(cf["events_in_window"]))
    fu = se["funnel"]
    mac("DatEventsCleanDev", fint(fu["cleaned_events"]["dev"]))
    mac("DatEventsCleanHold", fint(fu["cleaned_events"]["holdout"]))
    mac("DatEventsSymbols", fint(cf["events_symbols"]))
    mac("DatEventsAMC", fint(cf["events_amc"]))
    mac("DatEventsBMO", fint(cf["events_bmo"]))
    mac("DatWhenImputed", fint(cf["events_when_imputed"]))
    mac("DatWhenImputedPct", fpct(cf["events_when_imputed"] / cf["events_in_window"]))
    fis = se["flags_in_sample"]
    mac("DatWhenImputedSample", fint(fis["when_imputed"]))
    mac("DatWhenImputedKept", fint(sq["kept_sample"]["when_imputed_events"]))
    mac("DatFirmsClean", fint(cal["firm_id"].nunique()))
    mac("DatENotTradingDay", fint(fis["E_not_trading_day"]))

    # renames
    mac("DatRenamesAccepted", fint(len(se["renames_accepted"])))
    mac("DatRenamesRejected", fint(len(se["renames_rejected"])))
    mac("DatRenamesExcluded", fint(len(se["renames_excluded_by_design"])))
    mac("DatReuseSplits", fint(len(se["reuse_splits"])))

    # ============================================================ matching
    mac("DatMatched", fint(cf["events_matched"]))
    mac("DatMatchedDev", fint(fu["matched"]["dev"]))
    mac("DatMatchedHold", fint(fu["matched"]["holdout"]))
    unm = cf["events_unmatched_by_reason"]
    both_key = "no snapshot within 3 trading days on either side"
    mac("DatUnmatched", fint(sum(unm.values())))
    mac("DatUnmatchedBoth", fint(unm.get(both_key, 0)))
    mac("DatUnmatchedNoPre", fint(unm.get("no pre-event snapshot", 0)))
    mac("DatUnmatchedNoPost", fint(unm.get("no post-event snapshot", 0)))
    # how many of the 'either side' failures are announcements of a symbol the vendor did not quote at the time
    cov = pd.read_parquet(kd.DATA_DERIVED / "coverage.parquet", columns=["effective_date", "act_symbol", "is_redundant"])
    cov = cov[~cov["is_redundant"]].drop_duplicates(["effective_date", "act_symbol"])
    cov["effective_date"] = pd.to_datetime(cov["effective_date"]).astype("datetime64[ns]")
    pres = {s: np.sort(g["effective_date"].to_numpy()) for s, g in cov.groupby("act_symbol")}
    ub = cal[cal["fail_reason"] == both_key]

    def quoted_near(sym, E) -> bool:
        arr = pres.get(sym)
        if arr is None:
            return False
        e = np.datetime64(pd.Timestamp(E).to_datetime64(), "ns")
        lo, hi = e - np.timedelta64(ABSENT_DAYS, "D"), e + np.timedelta64(ABSENT_DAYS, "D")
        i = np.searchsorted(arr, lo)
        return bool(i < len(arr) and arr[i] <= hi)

    near = np.array([quoted_near(s, e) for s, e in zip(ub["act_symbol"], ub["E"])], dtype=bool)
    mac("DatUnmatchedAbsent", fint(int((~near).sum())))
    mac("DatUnmatchedNear", fint(int(near.sum())))
    mac("DatGapEvents", fint(cf["events_in_2024_07_29_gap"]))
    mac("DatGapUnmatched", fint(cf["events_in_2024_07_29_gap_unmatched"]))
    # unmatched announcements of symbols that were quoted around the date, and how many of them fall in the gap
    absent_mask = pd.Series(False, index=cal.index)
    absent_mask.loc[ub.index] = ~near
    others = (~cal["matched"].astype(bool)) & (~absent_mask)
    in_gap = (cal["E"] >= "2024-07-26") & (cal["E"] <= "2024-08-12")
    mac("DatUnmatchedOthers", fint(int(others.sum())))
    mac("DatGapOthers", fint(int((others & in_gap).sum())))

    # lags (in-sample events, as in sample_events_summary.json)
    lg = se["lags"]
    lp = {int(float(k)): v for k, v in lg["lag_pre_counts"].items()}
    lq = {int(float(k)): v for k, v in lg["lag_post_counts"].items()}
    dd = {int(float(k)): v for k, v in lg["diffusion_days_counts"].items()}
    n_ins = sum(lp.values())
    mac("DatLagN", fint(n_ins))
    mac("DatLagPreZeroPct", fpct(lp.get(0, 0) / n_ins))
    mac("DatLagPostZeroPct", fpct(lq.get(0, 0) / n_ins))
    mac("DatLagPreLeOnePct", fpct((lp.get(0, 0) + lp.get(1, 0)) / n_ins))
    mac("DatLagPostLeOnePct", fpct((lq.get(0, 0) + lq.get(1, 0)) / n_ins))
    mac("DatDiffZeroPct", fpct(dd.get(0, 0) / n_ins))
    mac("DatDiffOnePct", fpct(dd.get(1, 0) / n_ins))
    mac("DatDiffMax", fint(max(dd)))

    # ============================================================ spot, parity rule
    pa = se["parity"]
    mac("DatSpotBoth", fint(pa["with_spot_both"]))
    mac("DatParityAdj", fint(pa["ok_adjusted_rule"]))
    mac("DatParityPlain", fint(pa["ok_plain_1pct_rule"]))
    mac("DatParityAdjNotPlain", fint(pa["ok_adjusted_not_plain"]))
    mac("DatParityPlainNotAdj", fint(pa["ok_plain_not_adjusted"]))
    mac("DatHalfSpreadMed", fnum(pa["median_half_spread_atm_pre"], 2))
    mac("DatTolMedPct", fpct(pa["median_tol_over_S_pre"], 2))
    ps = se["parity_sensitivity"]
    mac("DatInSamplePlain", fint(ps["in_sample_under_plain_rule"]))
    mac("DatInSampleAdj", fint(ps["in_sample_under_adjusted_rule"]))
    pt = se["parity_sensitivity_by_price_tercile"]
    for t, nm in (("1", "Low"), ("2", "Mid"), ("3", "High")):
        mac(f"DatPlainFail{nm}Pct", fpct(pt[t]["would_fail_plain_1pct"] / pt[t]["n"], 0))
    mac("DatPlainFailAll", fint(pt["all"]["would_fail_plain_1pct"]))
    kev = ev[ev["kept"]]
    kfail = int((~kev["parity_ok_plain"].astype(bool)).sum())
    mac("DatKeptFailPlain", fint(kfail))
    mac("DatKeptFailPlainPct", fpct(kfail / len(kev), 0))
    mac("DatSpotPreOk", fint(int(ev["parity_ok_pre"].sum())))
    mac("DatSpotPostOk", fint(int(ev["parity_ok_post"].sum())))

    # ============================================================ spot-consistency screen (sample_events.py)
    sc = se["spot_screen"]
    mac("DatScreenFactor", f"{sc['factor']:g}")
    mac("DatScreenSpots", fint(sc["spots"]))
    mac("DatScreenSpotsTested", fint(sc["spots_tested"]))
    mac("DatScreenFail", fint(sc["spots_failing"]))
    mac("DatScreenBelowTwoPct", fpct(1.0 - sc["stat_counts_above"]["0.2"] / sc["spots_tested"], 2))
    mac("DatScreenGapLo", fnum(sc["largest_passing_stat"], 2))
    mac("DatScreenGapHi", fnum(sc["smallest_failing_stat"], 2))
    mac("DatScreenFactorLo", fnum(sc["largest_passing_factor"], 2))
    mac("DatScreenFactorHi", fnum(sc["smallest_failing_factor"], 2))
    mac("DatScreenThresh", fnum(sc["log_threshold"], 2))
    mac("DatScreenPctile", fnum(sc["stat_quantiles"]["0.9999"], 2))
    fs = sc["failing_spots"]
    if fs:
        mac("DatScreenGapMax", fnum(max(f["stat"] for f in fs), 2))
    mac("DatScreenHVSeries", fint(se.get("hv_series_rows_failing_screen", 0)))
    same = [f for f in fs if f["same_spot_symbols"]]
    mac("DatScreenSame", fint(len(same)))
    syms = sorted({s for f in same for s in f["same_spot_symbols"].split(",")})
    mac("DatScreenSameSym", ", ".join(syms) if syms else "none")
    mac("DatScreenRuns", fint(len(sc["reverting_runs_2_to_5_snapshots"])))
    lp0 = sc["largest_passing_spots"][0]
    mac("DatScreenGapLoSym", tex_escape(lp0["symbol"]))
    mac("DatScreenGapLoDate", fdate(lp0["date"]))
    mac("DatScreenGapLoDispPct", fpct(lp0["dispersion"], 0))
    fev = sc["events_failing"]
    mac("DatScreenEvents", fint(len(fev)))
    mac("DatScreenEventsTol", fint(sum(1 for e in fev if e["parity_ok"])))
    rem = sc["events_removed_from_primary_sample"]
    mac("DatScreenRemoved", fint(len(rem)))
    if len(rem) == 1:
        e0 = next(e for e in fev if e["event_id"] == rem[0]["event_id"])
        mac("DatScreenRemovedSym", tex_escape(e0["symbol"]))
        mac("DatScreenRemovedDate", fdate(e0["E"]))
        mac("DatScreenRemovedSpotPre", fnum(e0["S_pre"], 2))
        mac("DatScreenRemovedSpotPost", fnum(e0["S_post"], 2))
        f0 = next(f for f in fs if f["symbol"] == e0["symbol"] and f["date"] == (e0["d_post"] if e0["side"] == "post"
                                                                                  else e0["d_pre"]))
        mac("DatScreenRemovedSpotNext", fnum(f0["S_next"] if e0["side"] == "post" else f0["S_prev"], 2))
        mac("DatScreenRemovedSame", tex_escape(f0["same_spot_symbols"] or "none"))
        mac("DatScreenRemovedMove", fnum(np.log(e0["S_post"] / e0["S_pre"]), 3))
        # later events of the firm whose prior set (sample_events.py rule) held the removed move
        r_ev = ev[ev["event_id"] == e0["event_id"]].iloc[0]
        later = ev[(ev["firm_id"] == r_ev["firm_id"]) & (ev["E"] > r_ev["E"]) & (ev["d_pre"] >= r_ev["d_post"])]
        mac("DatScreenRemovedLater", fint(len(later)))
        mac("DatScreenRemovedLaterKept", fint(int(later["kept"].sum())))
    mac("DatScreenRunMax", str(int(re.search(r"^SCREEN_RUN_MAX = (\d+)", (Path(__file__).resolve().parent
                                                                         / "sample_events.py").read_text(
        encoding="utf-8"), re.M).group(1))))
    hvc = sc["sigma_hv_changed"]
    mac("DatScreenHVEvents", fint(len(hvc)))
    if hvc:
        mac("DatScreenHVSym", tex_escape(", ".join(sorted({d["symbol"] for d in hvc}))))
        mac("DatScreenHVOld", frange([d["sigma_hv_without_screen"] for d in hvc], 0, 100.0))
        mac("DatScreenHVNew", frange([d["sigma_hv"] for d in hvc], 0, 100.0))
        mac("DatScreenHVKept", fint(int(ev[ev["event_id"].isin([d["event_id"] for d in hvc])]["kept"].sum())))
    # statements of sections/07_data.tex and D_data.tex about the screen, in words: stop if one no longer holds
    stmt = {
        "06/07/D: exactly one announcement with a failing spot had passed the tolerance rule (the one named; "
        "Section 6 says the screen removed one move)":
            len(rem) == 1 and sum(1 for e in fev if e["parity_ok"]) == 1,
        "D: the other announcements with a failing spot had already failed the tolerance rule (one of them)":
            sum(1 for e in fev if not e["parity_ok"]) == 1,
        "D: none of the quotes of the removed announcement was kept":
            len(rem) == 1 and not bool(ev.loc[ev["event_id"] == rem[0]["event_id"], "kept"].iloc[0])
            and not bool(q.loc[q["event_id"] == rem[0]["event_id"], "keep"].any()),
        "D: the screen lowered sigma_HV of every announcement whose sigma_HV it changed":
            all(d["sigma_hv"] < d["sigma_hv_without_screen"] for d in hvc),
        "D: no reverting run of two to SCREEN_RUN_MAX snapshots": len(sc["reverting_runs_2_to_5_snapshots"]) == 0,
        "D: the spot that passes with the largest statistic is computed from two pairs": lp0["n_pairs_valid"] == 2,
    }
    NUMBERS["screen_statements"] = stmt
    bad_s = [k for k, v in stmt.items() if not v]
    if bad_s:
        raise SystemExit("a sentence about the spot-consistency screen no longer holds; revise sections/07_data.tex / "
                         "D_data.tex and this check: " + "; ".join(bad_s))
    ins = ev[ev["in_sample"].astype(bool)]
    for t, nm in ((1, "Low"), (3, "High")):
        g = ins[ins["tercile_price"] == t]
        mac(f"DatHalfSpreadRel{nm}Pct", fpct((g["half_spread_atm_pre"] / g["S_pre"]).median(), 2))
    # design constants of the parity spot, read from the script that applies them
    import importlib.util
    spec = importlib.util.spec_from_file_location("data_parity_spot", Path(__file__).resolve().parent / "data_parity_spot.py")
    dps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dps)
    mac("DatParityPairsN", str(dps.N_ATM_PAIRS))
    mac("DatParityMinPairs", str(dps.MIN_PAIRS))
    mac("DatParityDispMaxPct", f"{100 * dps.DISP_MAX:g}")
    mac("DatTopSymbols", fint(len(cs["top20_symbols"])))
    m_inside = re.search(r"share_inside_(\d+)", " ".join(cs["expirations_by_type"]["weekly"].keys()))
    mac("DatInsideDays", m_inside.group(1))

    # dev / holdout contrasts of the kept events (as in tab:data-inputs)
    kdv, khd = kev[kev["is_dev"].astype(bool)], kev[kev["is_holdout"].astype(bool)]
    minp = int(pe["min_past_for_dj_hist"])
    mac("DatPastFourDevPct", fpct((kdv["n_past"] >= minp).mean(), 0))
    mac("DatPastFourHoldPct", fpct((khd["n_past"] >= minp).mean(), 0))
    mac("DatPastMedDev", fint(kdv["n_past"].median()))
    mac("DatPastMedHold", fint(khd["n_past"].median()))
    dja = kev[kev["dj_available"].astype(bool)]
    mac("DatDJNegKeptPct", fpct(dja["dj_negative"].astype(bool).mean(), 1))
    mac("DatDJAvailKeptPct", fpct(kev["dj_available"].astype(bool).mean(), 1))
    mac("DatHVAvailKeptPct", fpct(kev["sigma_hv"].notna().mean(), 1))
    mac("DatRateMedDevPct", fpct(kdv["r_1m"].median(), 2))
    mac("DatRateMedHoldPct", fpct(khd["r_1m"].median(), 2))
    mac("DatVixMedDev", fnum(kdv["vix"].median(), 1))
    mac("DatVixMedHold", fnum(khd["vix"].median(), 1))
    mac("DatHVMedDevPct", fpct(kdv["sigma_hv"].median(), 0))
    mac("DatHVMedHoldPct", fpct(khd["sigma_hv"].median(), 0))
    mac("DatKeptDivEventPct", fpct(kev["kept_dividend_in_life"].mean(), 0))

    # ============================================================ event-level inputs
    hv = se["hv"]
    mac("DatHVAvail", fint(hv["available"]))
    mac("DatHVMedianPct", fpct(hv["median_sigma_hv"], 0))
    mac("DatHVMedianN", fint(hv["median_n_returns"]))
    mac("DatHVProj", fint(hv["events_with_projected_windows"]))
    mac("DatHVBeforeCal", fint(hv["events_window_before_calendar_start"]))
    mac("DatHVSeriesRows", fint(se["hv_series_rows"]))
    mac("DatDJAvailSample", fint(fis["dj_available"]))
    mac("DatDJNegSample", fint(fis["dj_negative"]))
    mac("DatHistAvailSample", fint(fis["hist_sigma_J_available"]))
    mac("DatHVAvailSample", fint(fis["sigma_hv_available"]))
    mac("DatPrePartialSample", fint(fis["pre_partial_snapshot"]))
    mac("DatPostPartialSample", fint(fis["post_partial_snapshot"]))
    mac("DatDivBetweenSample", fint(fis["dividend_between_pre_post"]))
    mac("DatSplitBetweenSample", fint(fis["split_between_pre_post"]))
    # sections/07_data.tex states in words that no sample event had a split between d_pre and d_post
    if int(fis["split_between_pre_post"]) != 0:
        raise SystemExit("a sample event has a split between d_pre and d_post; revise the splits sentence of "
                         "sections/07_data.tex (Section 7.3), which says that none has")
    mac("DatSecondaryEvents", fint(fu["secondary_sample_events"]["all"]))

    # ============================================================ quotes (beyond tables/sample_macros.tex)
    ks = sq["kept_sample"]
    mac("DatKeptDivPct", fpct(ks["has_dividend_share"], 0))
    mac("DatKeptTwoExp", fint(ks["events_with_two_kept_expirations"]))
    mac("DatKeptMonthlyPct", fpct(ks["monthly_share_of_kept_pairs"], 0))
    mac("DatKeptLogmLo", fnum(ks["logm_quantiles"]["0.01"], 2))
    mac("DatKeptLogmHi", fnum(ks["logm_quantiles"]["0.99"], 2))
    mac("DatKeptAMC", fint(ks["by_when_kind"]["AMC"]))
    mac("DatKeptBMO", fint(ks["by_when_kind"]["BMO"]))
    st = sq["funnel"]["quotes"]["steps"]
    mac("DatEventsQuoteOk", fint(st["f_delta"]["events"]["all"]))
    mac("DatQuotesQuoteOk", fint(st["f_delta"]["quotes"]["all"]))
    mm = sq["funnel"]["quotes"]["memo"]
    mac("DatOwnSideQuotes", fint(mm["own_side"]["quotes"]["all"]))
    mac("DatOwnSideEvents", fint(mm["own_side"]["events"]["all"]))
    mac("DatSpreadSurvivePct", fpct(st["f_spread"]["quotes"]["all"] / st["f_ask"]["quotes"]["all"], 0))
    vc = sq["vendor_comparison"]
    mac("DatVendorCalMedAbsDiff", fnum(100 * vc["kept_pre_calendar_time"]["median_abs_diff"], 2))
    mac("DatVendorCalMedDiff", fnum(100 * vc["kept_pre_calendar_time"]["median_diff_own_minus_vendor"], 2))
    mac("DatVendorAllCorr", fnum(vc["all_pre_with_own_iv"]["pearson"], 2))
    lb = sq["below_euro_lb_diagnostics"]
    mac("DatLBPutAskPct", fpct(lb["puts"]["share_ask_at_or_above_bound"], 0))
    mac("DatLBCallAskPct", fpct(lb["calls"]["share_ask_at_or_above_bound"], 0))
    mac("DatLBPutShortfall", fnum(lb["puts"]["median_shortfall_over_half_spread"], 2))
    mac("DatLBCallShortfall", fnum(lb["calls"]["median_shortfall_over_half_spread"], 2))
    mac("DatLBPutDivPct", fpct(lb["puts"]["share_with_dividend_in_life"], 0))
    mac("DatLBPutLogm", fnum(lb["puts"]["median_logm"], 2))
    mac("DatLBCallLogm", fnum(lb["calls"]["median_logm"], 2))
    mac("DatLBPutVendorDeltaPct", fpct(lb["puts"]["share_inside_delta_range_at_vendor_delta"], 0))
    mac("DatLBCallVendorDeltaPct", fpct(lb["calls"]["share_inside_delta_range_at_vendor_delta"], 0))
    mac("DatAboveUB", fint(mm["above_ub_any"]["quotes"]["all"]))
    mac("DatIVChangeMed", fnum(100 * ks["iv_change_median_kept_linked"], 1))
    po = sq["post"]
    mac("DatPostOnlyContracts", fint(po["post_only_contracts"]))
    # composition by development-sample tercile
    kc = sq["kept_composition_by_tercile"]
    for var, nm in (("tercile_price", "Price"), ("tercile_spread", "Spread"), ("tercile_vix", "Vix"),
                    ("tercile_past_move", "Move")):
        for t, tn in (("1", "One"), ("2", "Two"), ("3", "Three")):
            mac(f"DatKept{nm}{tn}Pct", fpct(kc[var][t]["kept_share"], 0))
    tc = se["tercile_cuts_dev"]
    mac("DatCutPriceLo", fnum(tc["tercile_price"]["q1"], 2))
    mac("DatCutPriceHi", fnum(tc["tercile_price"]["q2"], 2))
    mac("DatCutSpreadLo", fpct(tc["tercile_spread"]["q1"], 1))
    mac("DatCutSpreadHi", fpct(tc["tercile_spread"]["q2"], 1))
    mac("DatCutVixLo", fnum(tc["tercile_vix"]["q1"], 2))
    mac("DatCutVixHi", fnum(tc["tercile_vix"]["q2"], 2))
    mac("DatCutMoveLo", fpct(tc["tercile_past_move"]["q1"], 2))
    mac("DatCutMoveHi", fpct(tc["tercile_past_move"]["q2"], 2))
    # weekly settlement
    ws = sq["weekly_settlement"]["event_expirations_by_source"]
    mac("DatSettleParity", fint(ws.get("parity_expiration_day", 0)))
    mac("DatSettlePrev", fint(ws.get("parity_previous_trading_day", 0)))
    mac("DatSettleUnval", fint(ws.get("parity_expiration_day_unvalidated", 0)))
    mac("DatSettleNone", fint(ws.get("none", 0)))
    mac("DatSettleNoSnap", fint(sq["weekly_settlement"]["none_no_snapshot_either_day"]))
    mac("DatSettleNoneTwentyTwo", fint(sq["weekly_settlement"]["none_by_year"].get("2022", 0)))

    # ============================================================ recent data
    uni = pd.read_csv(kd.DATA_RAW / "recent_universe.csv")
    up = pd.read_csv(kd.DATA_RAW / "recent_upcoming_events.csv")
    mac("DatRecSeed", fint(len(uni)))
    mac("DatRecUniverse", fint(int(uni["in_universe"].sum())))
    mac("DatRecIndex", fint(rd["n_events_index"]))
    mac("DatRecBoth", fint(rd["n_events_ok"]))
    mac("DatRecNoSnap", fint(rd["n_events_no_snapshot"]))
    mac("DatRecFirst", fdate(rd["event_window"][0]))
    mac("DatRecLast", fdate(rd["event_window"][1]))
    mac("DatRecUpcoming", fint(len(up)))
    snapcol = [c for c in up.columns if "snapshot" in c.lower()]
    if snapcol:
        sdates = sorted(set(str(x)[:10] for x in up[snapcol[0]].dropna()))
        mac("DatRecSnapshot", fdate(sdates[-1]))
    mac("DatRecPChkMedPct", fpct(rd["ohlcv_crosscheck"]["median_abs_parity_vs_close_pre"], 2))
    mac("DatRecPChkMaxPct", fpct(rd["ohlcv_crosscheck"]["max_abs_parity_vs_close_pre"], 1))

    # ============================================================ tables
    print("tables")
    write("data_snapshots.tex", table_snapshots(snap, cs, reg, gap_prev, gap_next, s_ne.loc[gi, "gap_tdays_prev_effective"]))
    write("data_events.tex", table_events(se, cal, ev, near, ABSENT_DAYS))
    write("data_renames.tex", table_renames(se))
    write("data_parity_rule.tex", table_parity_rule(se, ev))
    write("data_filters.tex", table_filters(sq))
    write("data_terciles.tex", table_terciles(se, sq))
    write("data_inputs.tex", table_inputs(ev, se))

    # ============================================================ checks (second route to the key numbers)
    CHECKS.update(run_checks(se, sq, cal, ev, cov, ub, near))
    bad = [k for k, v in CHECKS.items() if not v["ok"]]
    print(f"checks: {len(CHECKS) - len(bad)} of {len(CHECKS)} agree" + (f"; DISAGREE: {bad}" if bad else ""))
    mac("DatChecksN", fint(len(CHECKS)))
    mac("DatChecksAgree", fint(len(CHECKS) - len(bad)))

    # ============================================================ macros
    lines = [HEADER + "  Loaded once by main.tex (\\InputIfFileExists{tables/data_macros}{}{})."]
    for k, v in MACROS.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (TAB / "data_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote tables/data_macros.tex ({len(MACROS)} macros)")
    kd.write_json(OUT / "data_sample_tables.json", {"generated_utc": kd.utc_now_iso(), "macros": MACROS,
                                                     "raw": NUMBERS, "tables": TABLE_NUMBERS, "checks": CHECKS,
                                                     "runtime_s": round(time.time() - T0, 1)})
    print(f"done in {time.time() - T0:.1f} s")


TABLE_NUMBERS: dict = {}
CHECKS: dict = {}


def run_checks(se, sq, cal, ev, cov, ub, near) -> dict:
    """Re-compute key counts from the parquet files (not from the JSON summaries) and compare."""
    out: dict = {}

    def chk(name, a, b, tol=0.0) -> None:
        a_, b_ = float(a), float(b)
        ok = abs(a_ - b_) <= tol * max(1.0, abs(b_))
        out[name] = {"recomputed": a_, "reported": b_, "ok": bool(ok)}

    fu = se["funnel"]
    chk("cleaned_events", len(cal), fu["cleaned_events"]["all"])
    chk("matched_events", int(cal["matched"].astype(bool).sum()), fu["matched"]["all"])
    chk("parity_ok_events", int(ev["parity_ok"].astype(bool).sum()), fu["parity_ok"]["all"])
    chk("spot_screen_ok_events", int((ev["parity_ok"].astype(bool) & ev["spot_screen_ok"].astype(bool)).sum()),
        fu["spot_screen_ok"]["all"])
    chk("in_sample_events", int(ev["in_sample"].astype(bool).sum()), fu["kept_expiration"]["all"])
    # the spot-consistency screen by a second route: consecutive log differences of each ticker's parity series
    # (np.diff instead of grouped shifts; series by ticker and re-use date only), a spike = two consecutive
    # differences of opposite sign, both larger than ln(factor) in absolute value
    par = pd.read_parquet(kd.DATA_DERIVED / "parity_spot.parquet",
                          columns=["effective_date", "act_symbol", "S_parity", "n_pairs_valid"])
    par = par[(par["n_pairs_valid"] >= 2) & (par["S_parity"] > 0)].copy()
    par["effective_date"] = pd.to_datetime(par["effective_date"])
    # a re-used ticker starts a new series at its split date (the literal REUSE_SPLITS and SCREEN_FACTOR of
    # sample_events.py, read from its source so that this check does not import that script)
    import ast
    src = (Path(__file__).resolve().parent / "sample_events.py").read_text(encoding="utf-8")
    reuse = ast.literal_eval(re.search(r"^REUSE_SPLITS = (\{.*?\})", src, re.S | re.M).group(1))
    factor = float(re.search(r"^SCREEN_FACTOR = ([0-9.]+)", src, re.M).group(1))
    par["seg"] = par["act_symbol"].astype(str)
    for s_, d_ in reuse.items():
        m_ = (par["act_symbol"] == s_) & (par["effective_date"] < pd.Timestamp(d_))
        par.loc[m_, "seg"] = s_ + "@pre"
    par = par.sort_values(["seg", "effective_date"]).reset_index(drop=True)
    ls_ = np.log(par["S_parity"].to_numpy())
    seg = par["seg"].to_numpy()
    d_in = np.r_[np.nan, np.diff(ls_)]
    d_in[np.r_[True, seg[1:] != seg[:-1]]] = np.nan
    d_out = np.r_[d_in[1:], np.nan]
    thr = np.log(factor)
    spike = (np.sign(d_in) == -np.sign(d_out)) & (np.abs(d_in) > thr) & (np.abs(d_out) > thr)
    mine = set(zip(par.loc[spike, "act_symbol"].astype(str), par.loc[spike, "effective_date"].dt.strftime("%Y-%m-%d")))
    scr = pd.read_parquet(kd.DATA_DERIVED / "spot_screen.parquet", columns=["act_symbol", "effective_date"])
    theirs = set(zip(scr["act_symbol"].astype(str), pd.to_datetime(scr["effective_date"]).dt.strftime("%Y-%m-%d")))
    chk("spot_screen_failing_spots", len(mine), len(theirs))
    chk("spot_screen_failing_spots_same_set", int(mine == theirs), 1)
    # events with a failing spot at d_pre or d_post, from the second route
    n_ev = int(sum(1 for r in ev.itertuples() if (str(r.act_symbol), r.d_pre.strftime("%Y-%m-%d")) in mine
                   or (str(r.act_symbol), r.d_post.strftime("%Y-%m-%d")) in mine))
    chk("spot_screen_failing_events", n_ev, int((~ev["spot_screen_ok"].astype(bool)).sum()))
    q = pd.read_parquet(kd.DATA_DERIVED / "sample_quotes.parquet", columns=["event_id", "firm_id", "keep", "is_dev"])
    k = q[q["keep"]]
    chk("kept_quotes", len(k), sq["kept_sample"]["quotes"])
    chk("kept_events", k["event_id"].nunique(), sq["kept_sample"]["events"])
    chk("kept_firms", k["firm_id"].nunique(), sq["funnel"]["events"]["firms_kept"]["all"])
    chk("kept_quotes_dev", int(k["is_dev"].sum()), sq["funnel"]["quotes"]["steps"]["f_strikes"]["quotes"]["dev"])
    by_year = sum(r["kept_quotes"] for r in sq["by_year"] if r["label"].isdigit())
    chk("kept_quotes_sum_of_years", by_year, sq["kept_sample"]["quotes"])
    # unmatched announcements of symbols absent from the vendor's list: merge_asof instead of searchsorted
    pres = cov[["act_symbol", "effective_date"]].sort_values("effective_date")
    u = ub[["act_symbol", "E"]].copy()
    u["E"] = pd.to_datetime(u["E"]).astype("datetime64[ns]")
    u = u.sort_values("E").reset_index()
    nearest = pd.merge_asof(u, pres.rename(columns={"effective_date": "d"}), left_on="E", right_on="d",
                            by="act_symbol", direction="nearest")
    gap_days = (nearest["d"] - nearest["E"]).abs().dt.days
    absent2 = int((gap_days.isna() | (gap_days > ABSENT_DAYS)).sum())
    chk("unmatched_absent_symbols", absent2, int((~near).sum()))
    # tercile cut points from the event table
    dev = ev[ev["in_sample"].astype(bool) & ev["is_dev"].astype(bool)]
    for col, name in (("S_pre", "tercile_price"), ("vix", "tercile_vix"), ("spread_pre_median", "tercile_spread"),
                      ("past_abs_move_mean", "tercile_past_move")):
        x = dev[col].dropna()
        chk(f"cut_{name}_q1", x.quantile(1 / 3), se["tercile_cuts_dev"][name]["q1"], tol=1e-12)
        chk(f"cut_{name}_q2", x.quantile(2 / 3), se["tercile_cuts_dev"][name]["q2"], tol=1e-12)
    # plain-rule failures among in-sample events, by price tercile
    ins = ev[ev["in_sample"].astype(bool)]
    for t in (1, 2, 3):
        m = ins["tercile_price"] == t
        chk(f"plain_fail_tercile_{t}", int((m & ~ins["parity_ok_plain"].astype(bool)).sum()),
            se["parity_sensitivity_by_price_tercile"][str(t)]["would_fail_plain_1pct"])
    return out


# --------------------------------------------------------------------------------------
def table_snapshots(snap, cs, reg, gap_prev, gap_next, gap_td) -> str:
    nt = snap[~snap["is_trading_day"]]
    red = snap[snap["is_redundant"]].sort_values("date")
    keep_nt = nt[~nt["is_redundant"]].sort_values("date")
    keep_nt_other = keep_nt[keep_nt["weekday"] != "Sat"]
    sat_keep = keep_nt[keep_nt["weekday"] == "Sat"]
    part = snap[snap["is_partial"]].sort_values("date")
    dup20 = snap[snap["dup20_prev"]]
    red_dup20 = int((red["dup20_prev"]).sum())
    TABLE_NUMBERS["snapshots"] = {"non_trading": len(nt), "redundant": len(red), "kept_non_trading": len(keep_nt),
                                  "kept_saturdays": len(sat_keep), "partial": len(part), "dup20": len(dup20),
                                  "redundant_and_dup20": red_dup20}
    red_list = ", ".join(iso(d) for d in red["date"])
    kept_list = "; ".join(f"{iso(r.date)} $\\to$ {iso(r.effective_date)}" for r in keep_nt_other.itertuples())
    part_list = "; ".join(f"{iso(r.date)} ({int(r.n_symbols):,} symbols, {tex_escape(r.symbol_min)}--{tex_escape(r.symbol_max)})"
                          for r in part.itertuples())
    neg = cs["negative_dte_dates"]
    body = [
        r"\toprule",
        r"Item & $n$ & Dates and rule \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\emph{A. Cadence regimes (snapshot labels)}} \\",
    ]
    for key, lab in (("weekly (Saturday label)", "Weekly, Saturday-dated"), ("Mon/Wed/Fri", "Monday, Wednesday, Friday"),
                     ("daily", "Every trading day")):
        body.append(f"{lab} & {reg[key]['n']:,} & {iso(reg[key]['first'])} to {iso(reg[key]['last'])} \\\\")
    body += [
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\emph{B. Labels that are not NYSE trading days}} \\",
        f"All such labels & {len(nt):,} & effective date = previous NYSE trading day \\\\",
        f"\\quad dropped as redundant & {len(red):,} & the effective date already has a snapshot: {red_list} \\\\",
        f"\\quad kept, Saturday-dated & {len(sat_keep):,} & the Friday chain (2019 regime and {iso(sat_keep['date'].max())}) \\\\",
        f"\\quad kept, other & {len(keep_nt_other):,} & {kept_list} \\\\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\emph{C. Other anomalies}} \\",
        f"Bit-identical to the previous snapshot (20 most-quoted symbols) & {len(dup20):,} & "
        f"{red_dup20:,} of them are among the redundant labels \\\\",
        f"Partial snapshots & {len(part):,} & symbols $<0.6\\times$ trailing median of the previous 10: {part_list} \\\\",
        f"Rows with expiration before the label & {cs['negative_dte_rows_total']:,} & on {len(neg)} non-trading-day or "
        r"copied labels; excluded (DTE $\geq 1$ from the effective date) \\",
        f"Rows expiring on the label date & {cs['zero_dte_rows_total']:,} & excluded (DTE $\\geq 1$ from the effective date) \\\\",
        f"Longest gap between effective snapshots & {int(gap_td)} & trading days, {iso(gap_prev)} to {iso(gap_next)} \\\\",
        r"\bottomrule",
    ]
    cap = (r"Snapshot calendar of the option-quote database: cadence regimes, the treatment of labels that are not "
           r"trading days, and the anomalies found.  A snapshot is identified by its label (the database's "
           r"\texttt{date} column); a label that is not an NYSE trading day carries the closing quotes of the previous "
           r"trading day (its effective date).  Bit identity is tested on a fingerprint of all quote fields of the 20 "
           r"most-quoted symbols.  Counts are snapshot labels unless stated otherwise.")
    return table("tab:data-snapshots", cap, body,
                 r"@{}>{\raggedright\arraybackslash}p{0.30\linewidth}r>{\raggedright\arraybackslash}p{0.56\linewidth}@{}",
                 size=r"\footnotesize",
                 colsep="4pt", resize=False)


def table_events(se, cal, ev, near, absent_days) -> str:
    cf, fu, lg = se["calendar_funnel"], se["funnel"], se["lags"]
    is_dev_c = cal["E"] <= pd.Timestamp(se["parameters"]["dev_end"])

    def dh(mask_dev, mask_all) -> tuple[str, str, str]:
        a = int(mask_all.sum())
        d = int((mask_all & mask_dev).sum())
        return f"{d:,}", f"{a - d:,}", f"{a:,}"

    both_key = "no snapshot within 3 trading days on either side"
    ub_mask = cal["fail_reason"] == both_key
    absent = pd.Series(False, index=cal.index)
    absent.loc[cal.index[ub_mask]] = ~near
    in_gap = (cal["E"] >= "2024-07-26") & (cal["E"] <= "2024-08-12")
    rows_a = [
        ("Calendar rows, all symbols", "", "", f"{cf['calendar_rows']:,}"),
        ("\\quad of symbols in the options database", "", "", f"{cf['rows_option_symbols']:,}"),
        ("\\quad dated on a weekend (dropped)", "", "", f"{cf['rows_weekend_dropped']:,}"),
        ("\\quad in the window, before merging rolled dates", "", "", f"{cf['rows_in_window_before_collapse']:,}"),
        ("Announcements in the window", *dh(is_dev_c, pd.Series(True, index=cal.index))),
        ("\\quad merged from more than one calendar row", *dh(is_dev_c, cal["n_cluster_rows"] > 1)),
        ("\\quad after market close", *dh(is_dev_c, cal["when_kind"] == "AMC")),
        ("\\quad before market open", *dh(is_dev_c, cal["when_kind"] == "BMO")),
        ("\\quad timing missing, treated as after close", *dh(is_dev_c, cal["when_imputed"].astype(bool))),
        ("\\quad date not a trading day", *dh(is_dev_c, ~cal["E_is_trading_day"].astype(bool))),
    ]
    rows_b = [
        ("Matched to $d_{\\mathrm{pre}}$ and $d_{\\mathrm{post}}$", *dh(is_dev_c, cal["matched"].astype(bool))),
        ("Unmatched: no snapshot within the lag on either side", *dh(is_dev_c, ub_mask)),
        (f"\\quad symbol not quoted within {absent_days} calendar days", *dh(is_dev_c, absent)),
        ("Unmatched: no pre-event snapshot only", *dh(is_dev_c, cal["fail_reason"] == "no pre-event snapshot")),
        ("Unmatched: no post-event snapshot only", *dh(is_dev_c, cal["fail_reason"] == "no post-event snapshot")),
        ("Announcements 2024-07-26 to 2024-08-12 (snapshot gap)", *dh(is_dev_c, in_gap)),
        ("\\quad of which unmatched", *dh(is_dev_c, in_gap & ~cal["matched"].astype(bool))),
    ]
    TABLE_NUMBERS["events"] = {"panel_a": rows_a, "panel_b": rows_b}
    body = [r"\toprule", r" & Dev. & Holdout & All \\", r"\midrule",
            r"\multicolumn{4}{@{}l}{\emph{A. Earnings calendar}} \\"]
    body += [f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows_a]
    body += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{B. Snapshot matching (lag at most "
             f"{se['parameters']['max_lag_tdays']}" r" trading days)}} \\"]
    body += [f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows_b]
    # panel C: lags of the primary-sample events
    lp = {int(float(k)): v for k, v in lg["lag_pre_counts"].items()}
    lq = {int(float(k)): v for k, v in lg["lag_post_counts"].items()}
    dd = {int(float(k)): v for k, v in lg["diffusion_days_counts"].items()}
    n = sum(lp.values())
    body.append(r"\bottomrule")
    # Panel C as a second tabular in the same float: one column per lag value
    ks = sorted(set(lp) | set(lq) | set(dd))
    pc = [r"\par\medskip",
          r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
          r"\begin{tabular}{@{}l" + "r" * len(ks) + r"@{}}",
          r"\toprule",
          r"\multicolumn{" f"{len(ks) + 1}" r"}{@{}l}{\emph{C. Events with a primary expiration (" f"{n:,}"
          r"), by lag in trading days}} \\",
          r"Lag & " + " & ".join(str(k) for k in ks) + r" \\",
          r"\midrule"]
    for lab, cnt in (("$d_{\\mathrm{pre}}$ before $T_{\\mathrm{pre}}$", lp),
                     ("$d_{\\mathrm{post}}$ after $T_{\\mathrm{post}}$", lq),
                     ("Ordinary trading days between the snapshots", dd)):
        pc.append(f"{lab} & " + " & ".join(f"{cnt[k]:,}" if k in cnt else "" for k in ks) + r" \\")
    pc += [r"\bottomrule", r"\end{tabular}}"]
    TABLE_NUMBERS["events"]["panel_c"] = {"lag_pre": lp, "lag_post": lq, "diffusion_days": dd}
    cap = (r"From the earnings calendar to matched announcements.  Panel~A cleans the calendar (rows of one symbol "
           r"less than " f"{se['parameters']['cluster_days']}" r" days apart are one announcement; the last date is kept, "
           r"preferring a row with a non-missing timing flag).  Panel~B matches the pre-event snapshot "
           r"$d_{\mathrm{pre}}$ (latest snapshot on or before $T_{\mathrm{pre}}$) and the post-event snapshot "
           r"$d_{\mathrm{post}}$ (earliest on or after $T_{\mathrm{post}}$), where $T_{\mathrm{pre}}$ and "
           r"$T_{\mathrm{post}}$ are the last close before and the first close after the announcement.  Panel~C "
           r"gives the distribution of the lags and of the number of ordinary trading-day returns between "
           r"$d_{\mathrm{pre}}$ and $d_{\mathrm{post}}$ besides the announcement return.  "
           r"Development: announcements in 2020--2021; holdout: 2022 to 22 April 2025.")
    return table("tab:data-events", cap, body, r"@{}lrrr@{}", size=r"\small", colsep="5pt", extra_after=pc)


def table_renames(se) -> str:
    acc = sorted(se["renames_accepted"], key=lambda r: r["firm_effective_date"])
    ncol = 3
    nrow = int(np.ceil(len(acc) / ncol))
    cells = [[] for _ in range(nrow)]
    for i, r in enumerate(acc):
        cells[i % nrow].append(f"{tex_escape(r['old'])} & {tex_escape(r['new'])} & {r['firm_effective_date']}")
    body = [r"\toprule",
            " & ".join(["Old & New & Linked from"] * ncol) + r" \\",
            "".join(f"\\cmidrule(lr){{{3 * k + 1}-{3 * k + 3}}}" for k in range(ncol)),
            ]
    for row in cells:
        row = row + [" & & "] * (ncol - len(row))
        body.append(" & ".join(row) + r" \\")
    excl = "; ".join(f"{tex_escape(r['old'])}$\\to${tex_escape(r['new'])} ({tex_escape(r['reason'])})"
                     for r in se["renames_excluded_by_design"])
    rej = "; ".join(f"{tex_escape(r['old'])}$\\to${tex_escape(r['new'])} ({tex_escape(r['reason'])})"
                    for r in se["renames_rejected"])
    reuse = "; ".join(f"{tex_escape(k)} before {v}" for k, v in se["reuse_splits"].items())
    body += [r"\midrule",
             f"\\multicolumn{{{3 * ncol}}}{{@{{}}p{{0.97\\linewidth}}@{{}}}}{{\\emph{{Not linked}} "
             f"({len(se['renames_excluded_by_design'])}): {excl}.  \\emph{{Rejected}} ({len(se['renames_rejected'])}): {rej}.}} \\\\",
             r"\addlinespace",
             f"\\multicolumn{{{3 * ncol}}}{{@{{}}p{{0.97\\linewidth}}@{{}}}}{{\\emph{{Reused tickers}} "
             f"({len(se['reuse_splits'])}): the rows of the symbol before the date belong to a different firm: {reuse}.}} \\\\",
             r"\bottomrule"]
    TABLE_NUMBERS["renames"] = {"accepted": len(acc), "excluded": len(se["renames_excluded_by_design"]),
                                "rejected": len(se["renames_rejected"]), "reuse": len(se["reuse_splits"])}
    cap = (r"Ticker changes linked into one firm history (" f"{len(acc)}" r").  The earnings calendar and the option "
           r"database key each announcement by the ticker in force at the time, so events match under their own "
           r"symbol; the link only joins the firm's past announcements and its trailing return series.  A change is "
           r"linked when the old holders kept their shares one for one and the surviving company is predominantly the "
           r"old one; the link date is the day after the old ticker's last snapshot.  Mergers of near-equals and "
           r"spin-offs are not linked.")
    return table("tab:data-renames", cap, body, r"@{}lll" + "lll" * (ncol - 1) + r"@{}", size=r"\footnotesize",
                 colsep="3.5pt")


def table_parity_rule(se, ev) -> str:
    pa, pt = se["parity"], se["parity_sensitivity_by_price_tercile"]
    ins = ev[ev["in_sample"].astype(bool)]
    kept = ev[ev["kept"]]
    rows = []
    for t in ("1", "2", "3"):
        m_ins = ins["tercile_price"] == int(t)
        m_k = kept["tercile_price"] == int(t)
        rows.append({
            "t": t, "S_lo": pt[t]["S_range"][0], "S_hi": pt[t]["S_range"][1], "n": pt[t]["n"],
            "fail": pt[t]["would_fail_plain_1pct"],
            "hs_med": float(ins.loc[m_ins, "half_spread_atm_pre"].median()),
            "hs_rel_med": float((ins.loc[m_ins, "half_spread_atm_pre"] / ins.loc[m_ins, "S_pre"]).median()),
            "disp_med": float(ins.loc[m_ins, "disp_pre"].median()),
            "n_kept": int(m_k.sum()), "fail_kept": int((m_k & ~kept["parity_ok_plain"].astype(bool)).sum()),
        })
    allr = {"n": pt["all"]["n"], "fail": pt["all"]["would_fail_plain_1pct"],
            "hs_med": float(ins["half_spread_atm_pre"].median()),
            "hs_rel_med": float((ins["half_spread_atm_pre"] / ins["S_pre"]).median()),
            "disp_med": float(ins["disp_pre"].median()),
            "n_kept": int(len(kept)), "fail_kept": int((~kept["parity_ok_plain"].astype(bool)).sum())}
    TABLE_NUMBERS["parity_rule"] = {"by_tercile": rows, "all": allr, "event_level": pa}
    body = [r"\toprule",
            r" & \multicolumn{3}{c}{Price tercile at $d_{\mathrm{pre}}$} & \\",
            r"\cmidrule(lr){2-4}",
            r" & 1 (low) & 2 & 3 (high) & All \\",
            r"\midrule",
            r"Spot range (USD) & " + " & ".join(f"{r['S_lo']:,.2f}--{r['S_hi']:,.2f}" for r in rows) + r" & \\",
            r"Events with a primary expiration & " + " & ".join(f"{r['n']:,}" for r in rows) + f" & {allr['n']:,} \\\\",
            r"\quad median ATM half-spread (USD) & " + " & ".join(f"{r['hs_med']:.2f}" for r in rows)
            + f" & {allr['hs_med']:.2f} \\\\",
            r"\quad median ATM half-spread / spot (\%) & " + " & ".join(f"{100 * r['hs_rel_med']:.2f}" for r in rows)
            + f" & {100 * allr['hs_rel_med']:.2f} \\\\",
            r"\quad median dispersion of the parity spots (\%) & " + " & ".join(f"{100 * r['disp_med']:.2f}" for r in rows)
            + f" & {100 * allr['disp_med']:.2f} \\\\",
            r"\quad fail the plain 1\% rule & " + " & ".join(f"{r['fail']:,}" for r in rows) + f" & {allr['fail']:,} \\\\",
            r"\quad fail the plain 1\% rule (\%) & " + " & ".join(f"{100 * r['fail'] / r['n']:.1f}" for r in rows)
            + f" & {100 * allr['fail'] / allr['n']:.1f} \\\\",
            r"Events with $\geq 1$ kept quote & " + " & ".join(f"{r['n_kept']:,}" for r in rows) + f" & {allr['n_kept']:,} \\\\",
            r"\quad fail the plain 1\% rule & " + " & ".join(f"{r['fail_kept']:,}" for r in rows)
            + f" & {allr['fail_kept']:,} \\\\",
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\emph{Matched announcements (" f"{pa['matched_events']:,}" r")}} \\",
            r"Parity spot on both dates & \multicolumn{4}{r}{" f"{pa['with_spot_both']:,}" r"} \\",
            r"Tolerance rule on both dates & \multicolumn{4}{r}{" f"{pa['ok_adjusted_rule']:,}" r"} \\",
            r"\quad and the spot-consistency screen on both dates & \multicolumn{4}{r}{"
            f"{se['funnel']['spot_screen_ok']['all']:,}" r"} \\",
            r"Plain 1\% rule on both dates & \multicolumn{4}{r}{" f"{pa['ok_plain_1pct_rule']:,}" r"} \\",
            r"Pass the tolerance rule, fail the plain rule & \multicolumn{4}{r}{" f"{pa['ok_adjusted_not_plain']:,}" r"} \\",
            r"Pass the plain rule, fail the tolerance rule & \multicolumn{4}{r}{" f"{pa['ok_plain_not_adjusted']:,}" r"} \\",
            r"\bottomrule"]
    cap = (r"The parity tolerance rule against the plain 1\% rule.  At each snapshot the spot is the median of "
           r"$C_{\mathrm{mid}}-P_{\mathrm{mid}}+Ke^{-rT}$ over the three call--put pairs nearest the money of the "
           r"nearest expiration with at least two valid pairs; the dispersion is the range of the three values over "
           r"their median.  The plain rule requires at least two pairs and dispersion $\leq 1\%$; the tolerance rule "
           r"requires at least two pairs and dispersion $\times S\leq\max(1\%\,S,\ 2\times$ ATM half-spread$)$, the "
           r"ATM half-spread being the mean half-spread of the call and put quotes of the three pairs.  Upper panel: "
           r"events with a primary expiration (tolerance rule and spot-consistency screen at both dates), by "
           r"development-sample price tercile; "
           r"half-spreads and dispersions at $d_{\mathrm{pre}}$; `fail' counts events that fail the plain rule at "
           r"$d_{\mathrm{pre}}$ or $d_{\mathrm{post}}$.")
    return table("tab:data-parity-rule", cap, body, r"@{}lrrrr@{}", size=r"\small", colsep="5pt")


def table_filters(sq) -> str:
    pq_ = sq["parameters"]
    f1 = sq["funnel"]["quotes"]["fail_single_filter"]
    st = sq["funnel"]["quotes"]["steps"]
    mm = sq["funnel"]["quotes"]["memo"]
    wk = sq["funnel"]["weekly"]
    lb = sq["below_euro_lb_diagnostics"]
    lo, hi = pq_["delta_range"]
    labels = [("f_bid", r"bid $>0$"), ("f_ask", r"ask $>$ bid"),
              ("f_spread", r"relative spread $\leq " f"{100 * pq_['spread_max']:.0f}" r"\%$"),
              ("f_mid", r"mid $\geq \$" f"{pq_['mid_min']:.2f}" r"$"),
              ("f_ivcomp", r"mid inside the European no-arbitrage bounds"),
              ("f_ivrange", r"implied volatility in $(" f"{pq_['iv_range_open'][0]:.2f}, {pq_['iv_range_open'][1]:g}" r")$"),
              ("f_delta", f"${lo:.2f}" r"\leq\abs{\Delta_{\mathrm{BS}}}\leq " f"{hi:.2f}" r"$ at own IV"),
              ("f_strikes", r"$\geq " f"{pq_['min_strikes_per_side']}" r"$ strikes per side and expiration")]
    pulled = st["pulled"]["quotes"]

    def r3(d) -> str:
        return f"{d['dev']:,} & {d['holdout']:,} & {d['all']:,}"

    body = [r"\toprule", r" & Dev. & Holdout & All \\", r"\midrule",
            r"\multicolumn{4}{@{}l}{\emph{A. Pre-event quotes failing each filter (each filter on its own)}} \\",
            f"Pulled quotes (all strikes, calls and puts) & {r3(pulled)} \\\\"]
    for k, lab in labels:
        body.append(f"\\quad {lab} & {r3(f1[k])} \\\\")
    body += [r"\midrule",
             r"\multicolumn{4}{@{}l}{\emph{B. European bounds, pulled quotes}} \\",
             f"Mid at or below the European lower bound, puts & {r3(mm['below_lb_put_any']['quotes'])} \\\\",
             f"Mid at or below the European lower bound, calls & {r3(mm['below_lb_call_any']['quotes'])} \\\\",
             f"Mid at or above the upper bound & {r3(mm['above_ub_any']['quotes'])} \\\\",
             r"\multicolumn{4}{@{}l}{\quad after the first four filters (puts / calls):} \\",
             f"\\quad quotes & \\multicolumn{{3}}{{r}}{{{mm['below_lb_put']['quotes']['all']:,} / {mm['below_lb_call']['quotes']['all']:,}}} \\\\",
             f"\\quad median $\\ln(K/S)$ & \\multicolumn{{3}}{{r}}{{${lb['puts']['median_logm']:.2f}$ / ${lb['calls']['median_logm']:.2f}$}} \\\\",
             f"\\quad median shortfall below the bound / half-spread & \\multicolumn{{3}}{{r}}{{{lb['puts']['median_shortfall_over_half_spread']:.2f} / {lb['calls']['median_shortfall_over_half_spread']:.2f}}} \\\\",
             f"\\quad ask at or above the bound (\\%) & \\multicolumn{{3}}{{r}}{{{100 * lb['puts']['share_ask_at_or_above_bound']:.1f} / {100 * lb['calls']['share_ask_at_or_above_bound']:.1f}}} \\\\",
             f"\\quad ex-dividend date in the option's life (\\%) & \\multicolumn{{3}}{{r}}{{{100 * lb['puts']['share_with_dividend_in_life']:.1f} / {100 * lb['calls']['share_with_dividend_in_life']:.1f}}} \\\\",
             f"\\quad inside the delta range at the vendor's delta (\\%) & \\multicolumn{{3}}{{r}}{{{100 * lb['puts']['share_inside_delta_range_at_vendor_delta']:.1f} / {100 * lb['calls']['share_inside_delta_range_at_vendor_delta']:.1f}}} \\\\",
             r"\midrule",
             r"\multicolumn{4}{@{}l}{\emph{C. Kept pre-event quotes at $d_{\mathrm{post}}$}} \\",
             f"Kept quotes & {r3(st['f_strikes']['quotes'])} \\\\",
             f"\\quad same contract quoted at $d_{{\\mathrm{{post}}}}$ & {r3(mm['linked']['quotes'])} \\\\",
             f"\\quad post-event quote passes the quote filters & {r3(mm['post_ok']['quotes'])} \\\\",
             r"\midrule",
             r"\multicolumn{4}{@{}l}{\emph{D. Earnings-week weeklies}} \\",
             f"Quotes pulled & {r3(wk['pulled']['quotes'])} \\\\",
             f"\\quad kept & {r3(wk['kept']['quotes'])} \\\\",
             f"\\quad kept, relative spread $\\leq {100 * pq_['spread_core']:.0f}\\%$ & {r3(wk['kept_core']['quotes'])} \\\\",
             f"\\quad kept, validated settlement spot & {r3(wk['kept_settled']['quotes'])} \\\\"]
    ws = sq["weekly_settlement"]["event_expirations_by_source"]
    src = [("parity_expiration_day", "parity spot on the expiration day"),
           ("parity_previous_trading_day", "parity spot one trading day earlier"),
           ("parity_expiration_day_unvalidated", "expiration-day spot failing the tolerance rule"),
           ("none", "none")]
    txt = "; ".join(f"{lab} {ws.get(k, 0):,}" for k, lab in src)
    body += [r"\bottomrule"]
    TABLE_NUMBERS["filters"] = {"fail_single": f1, "memo": mm, "weekly": wk, "settlement": ws}
    cap = (r"Quote filters in detail.  Panel~A counts the pre-event quotes of the primary expirations that fail each "
           r"filter whatever the others do (the cumulative counts are in Table~\ref{tab:sample-funnel}).  Panel~B "
           r"describes the quotes whose mid lies at or below the European lower bound (discounted intrinsic value "
           r"with the dividend yield), for which no European implied volatility exists.  Panel~C links each kept "
           r"quote to the same contract at $d_{\mathrm{post}}$.  Panel~D is the secondary sample; the settlement "
           r"spot uses the tolerance rule of Table~\ref{tab:data-parity-rule}.  Settlement spot by source, in "
           r"(event, weekly expiration) pairs: " f"{txt}.")
    return table("tab:data-filters", cap, body, r"@{}lrrr@{}", size=r"\small", colsep="5pt")


def table_terciles(se, sq) -> str:
    tc = se["tercile_cuts_dev"]
    kc = sq["kept_composition_by_tercile"]
    spec = [("tercile_price", "Spot $S_{\\mathrm{pre}}$ (USD)", lambda v: f"{v:.2f}"),
            ("tercile_past_move", "Mean past $\\abs{\\text{move}}$ (\\%)", lambda v: f"{100 * v:.2f}"),
            ("tercile_vix", "VIX at $d_{\\mathrm{pre}}$", lambda v: f"{v:.2f}"),
            ("tercile_spread", "Median relative spread (\\%)", lambda v: f"{100 * v:.1f}")]
    body = [r"\toprule",
            r" & \multicolumn{3}{c}{Development cut points} & \multicolumn{3}{c}{Kept (\%)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
            r"Variable & $q_{1/3}$ & $q_{2/3}$ & $n$ & \multicolumn{1}{c}{T1} & \multicolumn{1}{c}{T2} & "
            r"\multicolumn{1}{c}{T3} \\", r"\midrule"]
    out = {}
    for key, lab, f in spec:
        c = tc[key]
        sh = [kc[key][t]["kept_share"] for t in ("1", "2", "3")]
        body.append(f"{lab} & {f(c['q1'])} & {f(c['q2'])} & {c['n_dev']:,} & "
                    + " & ".join(f"{100 * s:.0f}" for s in sh) + r" \\")
        out[key] = {"cuts": c, "kept_share": sh, "events_primary": [kc[key][t]["events_primary"] for t in ("1", "2", "3")]}
    body.append(r"\bottomrule")
    TABLE_NUMBERS["terciles"] = out
    cap = (r"Tercile cut points of the pre-registered cuts, fixed on the development sample (events with a primary "
           r"expiration announced in 2020--2021; $n$ is the number with the variable available) and applied "
           r"unchanged to the holdout.  A value at or below $q_{1/3}$ is tercile~1 (T1), above $q_{2/3}$ tercile~3 "
           r"(T3).  The last three columns give, for each tercile, the share of events with a primary expiration "
           r"(both samples) that keep at least one quote after the filters.  Variables: the parity spot at "
           r"$d_{\mathrm{pre}}$; the mean absolute realized move of the firm's earlier announcements in the sample "
           r"(at least one needed); the VIX close at $d_{\mathrm{pre}}$; the median over the event's primary "
           r"expirations of the median relative spread of the expiration's quotes at $d_{\mathrm{pre}}$.")
    return table("tab:data-terciles", cap, body, r"@{}lrrrrrr@{}", size=r"\small", colsep="6pt")


def table_inputs(ev, se) -> str:
    k = ev[ev["kept"]].copy()
    min_past = int(se["parameters"]["min_past_for_dj_hist"])
    groups =[("Dev.", k[k["is_dev"].astype(bool)]), ("Holdout", k[k["is_holdout"].astype(bool)]), ("All", k)]

    def pct(m) -> float:
        return float(np.mean(m)) if len(m) else float("nan")

    rows = [
        ("Events", lambda g: f"{len(g):,}"),
        ("Firms", lambda g: f"{g['firm_id'].nunique():,}"),
        ("After market close (\\%)", lambda g: f"{100 * pct(g['when_kind'] == 'AMC'):.1f}"),
        ("Timing missing, treated as after close (\\%)", lambda g: f"{100 * pct(g['when_imputed'].astype(bool)):.1f}"),
        ("$d_{\\mathrm{pre}}=T_{\\mathrm{pre}}$ (\\%)", lambda g: f"{100 * pct(g['lag_pre'] == 0):.1f}"),
        ("$d_{\\mathrm{post}}=T_{\\mathrm{post}}$ (\\%)", lambda g: f"{100 * pct(g['lag_post'] == 0):.1f}"),
        ("Median spot $S_{\\mathrm{pre}}$ (USD)", lambda g: f"{g['S_pre'].median():.2f}"),
        ("Median 1-month rate at $d_{\\mathrm{pre}}$ (\\%)", lambda g: f"{100 * g['r_1m'].median():.2f}"),
        ("Median VIX at $d_{\\mathrm{pre}}$", lambda g: f"{g['vix'].median():.2f}"),
        ("Ex-dividend date in a kept option's life (\\%)", lambda g: f"{100 * pct(g['kept_dividend_in_life']):.1f}"),
        ("$\\sigma_{\\mathrm{HV}}$ available (\\%)", lambda g: f"{100 * pct(g['sigma_hv'].notna()):.1f}"),
        ("\\quad median $\\sigma_{\\mathrm{HV}}$ (\\%)", lambda g: f"{100 * g['sigma_hv'].median():.1f}"),
        ("\\quad median returns in the window", lambda g: f"{g.loc[g['sigma_hv'].notna(), 'hv_n_returns'].median():.0f}"),
        ("\\quad median returns excluded around past announcements",
         lambda g: f"{g.loc[g['sigma_hv'].notna(), 'hv_excluded_returns'].median():.0f}"),
        ("Two-expiry decomposition available (\\%)", lambda g: f"{100 * pct(g['dj_available'].astype(bool)):.1f}"),
        ("\\quad negative implied announcement variance (\\% of available)",
         lambda g: f"{100 * pct(g.loc[g['dj_available'].astype(bool), 'dj_negative'].astype(bool)):.1f}"),
        (f"At least {min_past} past announcements (\\%)", lambda g: f"{100 * pct(g['n_past'] >= min_past):.1f}"),
        ("\\quad median number of past announcements", lambda g: f"{g['n_past'].median():.0f}"),
    ]
    body = [r"\toprule", " & " + " & ".join(n for n, _ in groups) + r" \\", r"\midrule"]
    out = {}
    for lab, f in rows:
        vals = [f(g) for _, g in groups]
        out[lab] = vals
        body.append(f"{lab} & " + " & ".join(vals) + r" \\")
    body.append(r"\bottomrule")
    TABLE_NUMBERS["inputs"] = out
    cap = (r"Event-level inputs at $d_{\mathrm{pre}}$ for the announcements with at least one kept quote.  "
           r"$\sigma_{\mathrm{HV}}$ is the background volatility from the firm's parity-implied spot returns over "
           r"the trailing " f"{se['parameters']['hv_window_tdays']}" r" trading days, excluding returns that overlap a past announcement "
           r"(Appendix~\ref{app:data-hv}).  The two-expiry decomposition uses the ATM implied volatilities of the "
           r"two shortest expirations that contain the announcement.  Past announcements are the firm's earlier "
           r"matched announcements whose post-event snapshot precedes $d_{\mathrm{pre}}$ and whose realized move is "
           r"defined (spot within tolerance on both dates); the historical announcement variance needs "
           r"at least " f"{se['parameters']['min_past_for_dj_hist']}" r".")
    return table("tab:data-inputs", cap, body, r"@{}lrrr@{}", size=r"\small", colsep="6pt")


if __name__ == "__main__":
    main()
