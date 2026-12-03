"""data_tables.py -- tables, figures, the number registry and the data notes for the Data section.

Inputs (all produced by the other data_*.py scripts)
  output/coverage_stats.json, data/derived/snapshots.parquet, data/derived/coverage.parquet,
  data/derived/expirations.parquet, data/derived/parity_spot.parquet, data/derived/atm_iv.parquet,
  output/parity_runtime.json, output/parity_check.json, data/derived/parity_vs_close.parquet,
  data/raw/earnings_calquet, data/raw/symbol_master.parquet, data/raw/MANIFEST.json
Outputs
  tables/data_coverage.tex        (tab:data-coverage)
  figures/fig_coverage.pdf        (fig:coverage)   DTE histograms per year + snapshots per month
  figures/fig_parity.pdf          (fig:parity)     parity spot vs OHLCV close
  output/data_summary.json        every number used in the tables and notes
  output/data_notes.md            plain-English summary of the data
Run:  python code/scripts/data_tables.py [--tables-only]
      (--tables-only re-writes tables/data_coverage.tex from the JSON inputs and nothing else)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd, CODE_DIR  # noqa: E402

try:
    from kousej.plotting import set_paper_style, SERIES, INK2, TEXT_WIDTH_IN, plt
except Exception:  # package __init__ may import unfinished modules
    import importlib.util
    _spec = importlib.util.spec_from_file_location("kousej_plotting", CODE_DIR / "kousej" / "plotting.py")
    _pl = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_pl)
    set_paper_style, SERIES, INK2, TEXT_WIDTH_IN, plt = _pl.set_paper_style, _pl.SERIES, _pl.INK2, _pl.TEXT_WIDTH_IN, _pl.plt

YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]


def savefig(fig, name: str) -> None:
    """Vector PDF into figures/; a 300-dpi PNG preview too when KOUSEJ_FIG_PNG_DIR is set."""
    fig.savefig(kd.FIGURES_DIR / f"{name}.pdf")
    png_dir = os.environ.get("KOUSEJ_FIG_PNG_DIR")
    if png_dir:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=200)


def d10(x) -> str:
    """'2019-02-09 00:00:00' / Timestamp -> '2019-02-09'."""
    return str(x)[:10]


def load_json(p: Path) -> dict | None:
    return json.load(open(p, "r", encoding="utf-8")) if p.exists() else None


def fmt(x, nd=1, pct=False, thousands=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if pct:
        x = 100.0 * x
    if thousands:
        x = x / 1000.0
    if nd == 0:
        return f"{x:,.0f}"
    return f"{x:,.{nd}f}"


# --------------------------------------------------------------------------------------
def coverage_table(st: dict, pr: dict | None) -> dict:
    """Returns the registry of numbers shown in tab:data-coverage and writes the .tex file."""
    sby, cby, qby, eby, fby = (st["snapshots_by_year"], st["coverage_by_year"], st["quotes_by_year"],
                               st["expirations_per_symbol_date_by_year"], st["first_expiration_by_year"])
    exp_type = {(int(r["year"]), bool(r["is_monthly"])): r for r in st["expirations_by_year_type"]}
    ys = [str(y) for y in YEARS]
    reg: dict = {"years": YEARS, "rows": {}}

    def row(label, key, vals, nd=1, pct=False, thousands=False, total=None):
        reg["rows"][key] = {"label": label, "values": {str(y): v for y, v in zip(YEARS, vals)}, "total": total}
        cells = [fmt(v, nd, pct, thousands) for v in vals]
        cells.append(fmt(total, nd, pct, thousands) if total is not None else "")
        return label + " & " + " & ".join(cells) + r" \\"

    g = lambda d, y, k: (d.get(str(y)) or d.get(y) or {}).get(k)  # noqa: E731
    tot = st["totals"]
    n_eff_total = sum(g(sby, y, "effective") or 0 for y in YEARS)
    lines = [
        r"\begin{table}[tbp]", r"\centering",
        r"\caption{Structure of the option-quote database by snapshot year. Snapshots are end-of-day chains; "
        r"`effective' counts distinct trading days after mapping weekend- and holiday-dated snapshots to the "
        r"preceding trading day and dropping bit-identical copies. DTE is calendar days from the snapshot label to "
        r"expiration; shares are of (date, symbol, expiration) cells. Weeklies are expirations that are not the "
        r"standard third-Friday monthly. Spreads are $(\mathrm{ask}-\mathrm{bid})/\mathrm{mid}$ over quotes with "
        r"bid $>0$; `core' restricts to $0.15\le\abs{\Delta}\le 0.85$ and mid $\ge 0.20$ (vendor delta). "
        r"The 2019 snapshots are weekly (Saturday-dated); 2025 ends on 22 April.}",
        r"\label{tab:data-coverage}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "r" * len(YEARS) + "r}", r"\toprule",
        " & " + " & ".join(ys) + r" & All \\", r"\midrule",
        r"\multicolumn{9}{l}{\emph{Snapshots}} \\",
        row("Snapshot dates", "snapshots", [g(sby, y, "snapshots") for y in YEARS], 0, total=st["snapshots_total"]),
        row("Effective trading days", "effective", [g(sby, y, "effective") for y in YEARS], 0, total=n_eff_total),
        row("Holiday/weekend copies dropped", "redundant", [g(sby, y, "redundant") for y in YEARS], 0,
            total=sum(g(sby, y, "redundant") or 0 for y in YEARS)),
        row("Trading days covered (\\%)", "share_covered", [g(sby, y, "share_trading_days_covered") for y in YEARS], 1, pct=True),
        row("Symbols per snapshot (median)", "median_symbols", [g(sby, y, "median_symbols") for y in YEARS], 0),
        row("Quotes per snapshot (median, 000s)", "median_rows", [g(sby, y, "median_rows") for y in YEARS], 1, thousands=True),
        r"\midrule", r"\multicolumn{9}{l}{\emph{Expirations per (symbol, date)}} \\",
        row("Mean", "exp_mean", [g(eby, y, "mean") for y in YEARS], 2),
        row("Share with 3 or more (\\%)", "exp_share3", [g(eby, y, "share_3plus") for y in YEARS], 1, pct=True),
        row("Nearest expiration: median DTE", "dte1_median", [g(fby, y, "median_dte1") for y in YEARS], 0),
        r"\midrule", r"\multicolumn{9}{l}{\emph{DTE of quoted expirations (\% of cells)}} \\",
        row("0--7", "b_0_7", [g(cby, y, "b_0_7") for y in YEARS], 1, pct=True),
        row("8--14", "b_8_14", [g(cby, y, "b_8_14") for y in YEARS], 1, pct=True),
        row("15--30", "b_15_30", [g(cby, y, "b_15_30") for y in YEARS], 1, pct=True),
        row("31--45", "b_31_45", [g(cby, y, "b_31_45") for y in YEARS], 1, pct=True),
        row("46--60", "b_46_60", [g(cby, y, "b_46_60") for y in YEARS], 1, pct=True),
        row("61--90", "b_61_90", [g(cby, y, "b_61_90") for y in YEARS], 1, pct=True),
        row("Weeklies, share of cells (\\%)", "share_weekly", [g(cby, y, "share_weekly") for y in YEARS], 1, pct=True),
        row("Weeklies quoted inside 11 DTE (\\%)", "weekly_inside11",
            [exp_type.get((y, False), {}).get("share_inside_11") for y in YEARS], 1, pct=True),
        row("Monthlies quoted inside 11 DTE (\\%)", "monthly_inside11",
            [exp_type.get((y, True), {}).get("share_inside_11") for y in YEARS], 1, pct=True),
        r"\midrule", r"\multicolumn{9}{l}{\emph{Quotes}} \\",
        row("Median relative spread, all (\\%)", "spread_all", [g(qby, y, "med_rel_spread") for y in YEARS], 1, pct=True,
            total=tot["med_rel_spread"]),
        row("Median relative spread, core (\\%)", "spread_core", [g(qby, y, "med_rel_spread_core") for y in YEARS], 1, pct=True),
        row("Zero-bid quotes (\\%)", "zero_bid", [g(qby, y, "zero_bid_share") for y in YEARS], 1, pct=True,
            total=tot["zero_bid_share"]),
        row("Vendor IV missing (\\%)", "vol_missing", [(g(qby, y, "vol_neg_share") or 0) + (g(qby, y, "vol_zero_share") or 0)
                                                        for y in YEARS], 1, pct=True, total=tot["vol_missing_share"]),
    ]
    if pr:
        pby = pr["by_year"]
        lines += [r"\midrule", r"\multicolumn{9}{l}{\emph{Parity-implied spot (per symbol-date)}} \\",
                  row("Valid call--put pairs, nearest expiry (median)", "pairs_median",
                      [g(pby, y, "median_n_pairs_valid") for y in YEARS], 0, total=pr["median_n_pairs_valid"]),
                  row("Pass filter ($\\geq 2$ pairs, dispersion $\\leq 1\\%$) (\\%)", "parity_ok",
                      [g(pby, y, "parity_ok_share") for y in YEARS], 1, pct=True, total=pr["parity_ok_share"])]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (kd.TABLES_DIR / "data_coverage.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reg


# --------------------------------------------------------------------------------------
def fig_coverage(st: dict, con) -> dict:
    set_paper_style()
    snap = pd.read_parquet(kd.DATA_DERIVED / "snapshots.parquet")
    cov = (kd.DATA_DERIVED / "coverage.parquet").as_posix()
    hist = con.execute(f"""
        SELECT year, dte, is_monthly, COUNT(*) AS n FROM parquet_scan('{cov}')
        WHERE NOT is_redundant AND dte BETWEEN 0 AND 100 GROUP BY 1, 2, 3 ORDER BY 1, 2, 3""").df()
    month = snap.groupby([snap["date"].dt.to_period("M"), "regime"]).size().rename("n").reset_index()
    month["t"] = month["date"].dt.to_timestamp()
    regimes = ["weekly (Saturday label)", "Mon/Wed/Fri", "daily"]
    colors = dict(zip(regimes, SERIES[:3]))

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.6))
    gs = fig.add_gridspec(2, 7, height_ratios=[1.0, 1.35], hspace=0.55, wspace=0.12)
    ax0 = fig.add_subplot(gs[0, :])
    for rg in regimes:
        m = month[month["regime"] == rg]
        if len(m):
            ax0.bar(m["t"], m["n"], width=24, color=colors[rg], label=rg, linewidth=0)
    ax0.set_ylabel("snapshots per month")
    ax0.set_xlim(pd.Timestamp("2019-01-01"), pd.Timestamp("2025-06-01"))
    ax0.legend(ncol=3, loc="upper left", title=None)
    ax0.set_title("(a) Snapshot cadence", loc="left")
    ax0.grid(axis="x", visible=False)

    axes = []
    ymax = 0.0
    edges = np.arange(0, 106, 7)  # 7-day bins: 1-day bins show the Mon/Wed/Fri sampling comb, not the term structure
    handles = None
    for i, y in enumerate(YEARS):
        ax = fig.add_subplot(gs[1, i], sharey=axes[0] if axes else None)
        h = hist[hist["year"] == y]
        tot = h["n"].sum()
        if tot == 0:
            continue
        mo = np.histogram(h.loc[h["is_monthly"], "dte"], bins=edges, weights=h.loc[h["is_monthly"], "n"])[0] / tot * 100
        wk = np.histogram(h.loc[~h["is_monthly"], "dte"], bins=edges, weights=h.loc[~h["is_monthly"], "n"])[0] / tot * 100
        b1 = ax.bar(edges[:-1], mo, width=6.0, align="edge", color=SERIES[0], linewidth=0, label="monthly (third Friday)")
        b2 = ax.bar(edges[:-1], wk, width=6.0, align="edge", bottom=mo, color=SERIES[1], linewidth=0, label="weekly")
        handles = [b1, b2]
        ax.axvline(11, color=INK2, linestyle=":", linewidth=0.8)
        ax.text(0.97, 0.95, str(y), transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        ax.set_xlim(-1, 106)
        ax.set_xticks([0, 30, 60, 90])
        if i > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        ymax = max(ymax, float((mo + wk).max()))
        axes.append(ax)
    axes[0].set_ylabel("share of cells (%)")
    axes[3].set_xlabel("days to expiration (calendar) at the snapshot, 7-day bins;  dotted line: 11 DTE")
    pos = axes[0].get_position()
    fig.text(pos.x0, pos.y1 + 0.025, "(b) Quoted expirations by DTE", fontsize=8.5, va="bottom")
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    savefig(fig, "fig_coverage")
    plt.close(fig)
    return {"months": int(len(month)), "regime_colors": colors, "hist_cells": int(hist["n"].sum()),
            "max_bin_share_pct": ymax}


def fig_parity(con) -> dict | None:
    p = kd.DATA_DERIVED / "parity_vs_close.parquet"
    if not p.exists():
        return None
    set_paper_style()
    m = pd.read_parquet(p)
    m = m[m["close"] > 0]
    rng = np.random.default_rng(42)
    sub = m.sample(min(len(m), 20000), random_state=42) if len(m) > 20000 else m
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.9), gridspec_kw={"wspace": 0.35})
    ax1.scatter(sub["close"], sub["S_parity"], s=3, color=SERIES[0], alpha=0.35, linewidths=0, rasterized=True)
    lo, hi = float(m["close"].min()) * 0.8, float(m["close"].max()) * 1.2
    ax1.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, linestyle="--")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("daily close (DoltHub OHLCV), USD"); ax1.set_ylabel("parity-implied spot, USD")
    ax1.set_title(f"(a) {len(m):,} symbol-dates" + (", 20,000 drawn" if len(m) > 20000 else ""), loc="left")
    mm = m.copy()
    mm["ym"] = mm["effective_date"].dt.to_period("M").dt.to_timestamp()
    agg = mm.groupby("ym")["abs_dev"].agg(median="median", p95=lambda s: s.quantile(0.95)).reset_index()
    ax2.plot(agg["ym"], 100 * agg["median"], color=SERIES[0], label="median")
    ax2.plot(agg["ym"], 100 * agg["p95"], color=SERIES[1], label="95th percentile")
    ax2.set_ylabel(r"$|S_{\mathrm{parity}}/\mathrm{close}-1|$ (%)")
    ax2.set_title("(b) Monthly deviation", loc="left")
    ax2.legend(loc="upper left")
    ax2.set_ylim(bottom=0)
    import matplotlib.dates as mdates
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    savefig(fig, "fig_parity")
    plt.close(fig)
    return {"n_pairs": int(len(m)), "n_shown": int(len(sub)), "months": int(len(agg)),
            "max_monthly_p95_pct": float(100 * agg["p95"].max()), "max_monthly_median_pct": float(100 * agg["median"].max())}


# --------------------------------------------------------------------------------------
def earnings_facts() -> dict:
    p = kd.DATA_RAW / "earnings_calendar.parquet"
    if not p.exists():
        return {}
    e = pd.read_parquet(p)
    sm = pd.read_parquet(kd.DATA_RAW / "symbol_master.parquet") if (kd.DATA_RAW / "symbol_master.parquet").exists() else None
    # the symbols of the options database, from its coverage index (data_coverage.py), so that this step runs
    # without the database; when the database is present its own symbol list is compared with the index
    con = kd.duckdb_connect()
    opt_syms = set(r[0] for r in con.execute(
        f"SELECT DISTINCT act_symbol FROM parquet_scan('{(kd.DATA_DERIVED / 'coverage.parquet').as_posix()}')").fetchall())
    if kd.OPTIONS_PARQUET.exists():
        db_syms = set(r[0] for r in con.execute(f"SELECT DISTINCT act_symbol FROM {kd.opt_scan()}").fetchall())
        if db_syms != opt_syms:
            raise SystemExit(f"data_tables.py: the symbols of coverage.parquet ({len(opt_syms)}) differ from those of the "
                             f"options database ({len(db_syms)}): re-run data_coverage.py")
    con.close()
    e2 = e.sort_values(["act_symbol", "date"]).copy()
    e2["gap"] = e2.groupby("act_symbol")["date"].diff().dt.days
    es = e[e["act_symbol"].isin(opt_syms)]
    win = es[(es["date"] >= "2020-01-22") & (es["date"] <= "2025-04-22")]
    etfs = set(sm.loc[sm["is_etf"] == 1, "act_symbol"]) if sm is not None else set()
    has_earn = set(win["act_symbol"])
    reused = sorted(etfs & opt_syms & has_earn)          # flagged ETF today but announced earnings in the window: reused ticker
    true_etf = sorted((etfs & opt_syms) - has_earn)
    no_rows = sorted(opt_syms - set(es["act_symbol"]))
    # candidate renames: symbol A last quoted on snapshot d, symbol B first quoted on the next snapshot
    con = kd.duckdb_connect()
    fl = con.execute(f"SELECT act_symbol, MIN(date) AS first, MAX(date) AS last, COUNT(DISTINCT date) AS nd "
                     f"FROM parquet_scan('{(kd.DATA_DERIVED / 'coverage.parquet').as_posix()}') GROUP BY 1").df()
    con.close()
    snaps = sorted(pd.read_parquet(kd.DATA_DERIVED / "snapshots.parquet")["date"])
    nxt = {snaps[i]: snaps[i + 1] for i in range(len(snaps) - 1)}
    dmax = max(snaps)
    ended = fl[(fl["last"] < dmax) & (fl["nd"] >= 20)]
    started = fl[(fl["first"] > min(snaps)) & (fl["nd"] >= 20)]
    names = dict(zip(sm["act_symbol"], sm["security_name"])) if sm is not None else {}
    # the vendor adds and removes symbols in blocks; a rename shows up as an isolated end/start pair
    n_end = ended.groupby("last").size()
    n_start = started.groupby("first").size()
    cands = []
    for r in ended.itertuples():
        n = nxt.get(pd.Timestamp(r.last))
        if n is None or n_end.get(r.last, 0) > 3 or n_start.get(n, 0) > 3:
            continue
        for q in started[started["first"] == n].itertuples():
            cands.append({"old": r.act_symbol, "old_last": str(pd.Timestamp(r.last).date()), "new": q.act_symbol,
                          "new_first": str(pd.Timestamp(q.first).date()), "old_name": names.get(r.act_symbol),
                          "new_name": names.get(q.act_symbol)})
    kd.write_json(kd.OUTPUT_DIR / "symbol_transitions_candidates.json", {
        "note": "symbol A last quoted on a snapshot and symbol B first quoted on the next snapshot (>= 20 snapshots each), "
                "keeping only snapshots on which at most three symbols end and at most three start (the vendor changes its "
                "universe in blocks); coincidences remain possible, verify by security name / earnings continuity",
        "n_candidates": len(cands), "candidates": cands,
        "symbols_ended_before_last_snapshot": int(len(ended)), "symbols_started_after_first_snapshot": int(len(started))})
    return {
        "etf_flag_but_has_earnings_in_window": reused, "etf_flag_without_earnings": true_etf,
        "options_symbols_without_any_earnings_row": len(no_rows),
        "n_symbols_ended_before_last_snapshot": int(len(ended)), "n_symbols_started_after_first_snapshot": int(len(started)),
        "n_rename_candidates": len(cands),
        "rows": int(len(e)), "symbols": int(e["act_symbol"].nunique()),
        "date_min": str(e["date"].min().date()), "date_max": str(e["date"].max().date()),
        "when_counts": {str(k): int(v) for k, v in e["when"].fillna("<NULL>").value_counts().items()},
        "when_null_share": float(e["when"].isna().mean()),
        "weekend_dates": int(e["date"].dt.weekday.ge(5).sum()),
        "consecutive_gap_lt_30d": int((e2["gap"] < 30).sum()),
        "consecutive_gap_lt_30d_share_null_when": float(e2.loc[e2["gap"] < 30, "when"].isna().mean()),
        "options_symbols_with_rows": int(len(opt_syms & set(e["act_symbol"]))), "options_symbols": int(len(opt_syms)),
        "rows_options_symbols_2020-01-22_2025-04-22": int(len(win)),
        "rows_options_symbols_window_when_null_share": float(win["when"].isna().mean()),
        "n_etf_in_options_db": int(len(etfs & opt_syms)),
        "etfs_in_options_db": sorted(etfs & opt_syms),
    }


def write_notes(summary: dict) -> None:
    st, pr, pc, ef = summary["coverage_stats"], summary.get("parity_runtime"), summary.get("parity_check"), summary.get("earnings")
    tot = st["totals"]
    reg = st["regimes"]
    L = []
    a = L.append
    a("# Data notes for the Data section (generated by code/scripts/data_tables.py)\n")
    a("All numbers below are read from output/data_summary.json; do not retype them elsewhere.\n")
    a("## 1. The option-quote database\n")
    a(f"* File `options_chain_04_22_2025.parquet`: {int(tot['n']):,} rows, {int(tot['n_symbols']):,} symbols, "
      f"{int(tot['n_dates'])} snapshot dates from {d10(tot['dmin'])} to {d10(tot['dmax'])}, expirations {d10(tot['emin'])}..{d10(tot['emax'])}. "
      f"Columns: date, act_symbol, expiration, strike, call_put ('Call'/'Put'), bid, ask, vol, delta, gamma, theta, vega, rho. "
      f"Calls and puts are balanced ({int(tot['n_calls']):,} calls).")
    a("* Each row is an end-of-day quote (bid/ask) of one listed contract; there is no last-trade price, no volume, no open "
      "interest and no underlying price. The underlying must be inferred (parity-implied spot, Section 3 below).")
    a(f"* The vendor column `vol` is a Black-Scholes implied volatility (annualised, decimal; median {st['quotes_by_year'][str(2024)]['median_vendor_vol']:.3f} in 2024) "
      f"and `delta`..`rho` are the matching Black-Scholes Greeks. `vol` carries a sentinel for failed inversions: -1 in "
      f"2019-2023 (mostly zero-bid or arbitrage-violating quotes) and 0 from 2024 on; overall {100 * tot['vol_missing_share']:.2f}% of rows. "
      "The paper uses its own inversion (from mid, parity spot, 1-month Treasury) and keeps the vendor value only for comparison"
      + (f": at the ATM strike the vendor IV exceeds the own call IV by a median factor "
         f"{pr['vendor_vol_vs_own_atm']['median_ratio_call']:.3f} (median absolute gap {pr['vendor_vol_vs_own_atm']['median_abs_diff_call']:.4f})." if pr else "."))
    a("\n## 2. Cadence and calendar rules discovered\n")
    for k, v in reg.items():
        a(f"* Regime `{k}`: {v['n']} snapshots, {v['first']} .. {v['last']}.")
    a(f"* A snapshot dated on a non-trading day carries the previous trading day's closing quotes: the {st['n_saturday_labels']} "
      "Saturday-dated snapshots of 2019 contain the Friday chain (including contracts that expired that Friday, which appear "
      f"with DTE = -1), and the holiday-dated snapshots are bit-identical copies of the preceding business day for the 20 "
      f"most-quoted symbols ({len(st['dup20_pairs'])} such pairs; e.g. "
      + ", ".join(f"{d['date']} ({d['holiday']})" for d in st['dup20_pairs'][:4] if d.get('holiday')) + ", ...). "
      f"Rule applied: effective_date = previous NYSE trading day; a non-trading-day snapshot whose effective date already has a "
      f"snapshot is `is_redundant` ({len(st['redundant_dates'])} dates) and is dropped from every derived table. "
      f"Non-trading-day snapshots that are NOT redundant are kept under their effective date: "
      + "; ".join(f"{d10(d['date'])} -> {d10(d['effective_date'])}" for d in st['non_trading_day_labels_not_redundant']) + " and the 2019 Saturdays.")
    a(f"* 2025-01-09 (Carter day of mourning) is a stale copy of 2025-01-08 for the first two expirations but with a re-selected third "
      "expiration, so the bit-identity test alone does not catch it; the trading-day calendar does.")
    a(f"* Partial snapshots ({len(st['partial_snapshots'])}): " + "; ".join(
        f"{d10(d['date'])} ({d['n_symbols']} symbols, {d['symbol_min']}..{d['symbol_max']})" for d in st['partial_snapshots'])
      + ". Two of them are alphabetical halves of one chain collected over two days (2021-05-26/27, 2021-06-14/15); "
        "2024-12-26 contains only symbols from DOCS onwards. Event matching should work symbol by symbol (a symbol is either "
        "quoted on a date or not) and must not assume every symbol is present on every snapshot date.")
    a(f"* Stale rows: {st['negative_dte_rows_total']:,} quotes have expiration < snapshot date (on {len(st['negative_dte_dates'])} dates, all "
      f"non-trading-day labels or holiday copies) and {st['zero_dte_rows_total']:,} have expiration = snapshot date (expiring at that close). "
      "Both are excluded from the parity/IV calculations (DTE >= 1 from the effective date).")
    a(f"* NYSE calendar: hard-coded holiday list 2019-2025 in code/kousej/data.py (source: NYSE Holidays and Trading Hours), "
      "including Good Fridays, Juneteenth from 2022 and the 2025-01-09 closure.")
    a("\n## 3. Which expirations are quoted\n")
    et = st["expirations_by_type"]
    a(f"* The vendor quotes only two or three expirations per symbol and date (mean "
      f"{st['expirations_per_symbol_date_by_year']['2022']['mean']:.2f} in 2022; never more than five), not the whole listed term "
      f"structure; the longest quoted DTE is about 100 days. The nearest quoted expiration has median DTE "
      f"{st['first_expiration_by_year']['2022']['median_dte1']:.0f} days (2022).")
    a(f"* Weeklies (expirations other than the third Friday) make up {100 * st['coverage_by_year']['2022']['share_weekly']:.1f}% of "
      f"(date, symbol, expiration) cells in 2022, but they are dropped from the feed once they are inside roughly 11 calendar days: "
      f"only {100 * et['weekly']['share_inside_11']:.1f}% of weekly (symbol, expiration) series are ever quoted at DTE < 11 "
      f"(median DTE at the last quote {et['weekly']['median_dte_last']:.0f} days), against {100 * et['monthly']['share_inside_11']:.1f}% "
      f"of monthlies (median last DTE {et['monthly']['median_dte_last']:.0f}). The expiration immediately after an announcement is "
      "therefore usually quoted only before the event, which is why PLAN.md treats earnings-week weeklies as a secondary sample "
      "evaluated on the settlement payoff.")
    a(f"* Monthly flag: third Friday of the month, or the Thursday before it when that Friday is an exchange holiday "
      "(2019-04-18, 2022-04-14, 2025-04-17).")
    a("\n## 4. Quote quality\n")
    q22 = st["quotes_by_year"]["2022"]
    a(f"* Zero bids: {100 * tot['zero_bid_share']:.1f}% of all quotes; crossed/locked (ask <= bid): {100 * q22['crossed_or_locked_share']:.2f}% in 2022. "
      f"Median relative spread over quotes with bid > 0 is {100 * tot['med_rel_spread']:.1f}% overall and "
      f"{100 * q22['med_rel_spread_core']:.1f}% in 2022 for the core (|delta| in [0.15, 0.85], mid >= 0.20). "
      f"Share of quotes with mid >= 0.20: {100 * q22['share_mid_ge_020']:.1f}% (2022).")
    a(f"* Strikes per (date, symbol, expiration): median {st['coverage_by_year']['2022']['median_strikes']:.0f} (2022); "
      f"{100 * st['coverage_by_year']['2022']['share_ge2_pairs']:.1f}% of cells have at least two call/put pairs with positive bids.")
    a("\n## 5. Parity-implied spot and ATM implied volatility\n")
    if pr:
        a(f"* For each non-redundant (date, symbol): nearest expiration (DTE >= 1 from the effective date) with >= 2 call/put pairs "
          f"(both bids > 0, ask > bid); the 3 pairs nearest the money (smallest |C - P|) give S_k = C_mid - P_mid + K e^(-rT); "
          f"S = median, dispersion = (max - min)/median. {pr['parity_rows']:,} symbol-dates; median valid pairs "
          f"{pr['median_n_pairs_valid']:.0f}; median dispersion {100 * pr['median_dispersion']:.3f}%, 90th percentile "
          f"{100 * pr['p90_dispersion']:.2f}%; {100 * pr['parity_ok_share']:.1f}% pass the PLAN filter (>= 2 pairs, dispersion <= 1%). "
          f"Rate: 1-month CMT on the effective date (decimal), T = DTE/365, q = 0 (no dividend adjustment; American early-exercise premium ignored).")
        a(f"* ATM implied volatility per (date, symbol, expiration): strike nearest S, European Black-Scholes bisection on the call and "
          f"the put mid separately, averaged. {pr['atm_iv_rows']:,} cells, {pr['atm_iv_valid_rows']:,} with a valid IV; median "
          f"{pr['atm_iv_median']:.3f}; {100 * pr['atm_iv_share_in_005_3']:.1f}% inside (0.05, 3). Runtime {pr['wall_seconds']:.0f}s with "
          f"{pr['workers']} processes ({pr['mean_total_seconds_per_date']:.2f}s per date, of which {pr['mean_read_seconds_per_date']:.2f}s duckdb read).")
    if pc:
        o = pc["overall"]
        a(f"* Cross-check against DoltHub OHLCV closes for the 60 most-quoted symbols ({pc['date_min']}..{pc['date_max']}, "
          f"{o['n']:,} symbol-dates): median |S/close - 1| = {100 * o['median_abs_dev']:.2f}%, 95th percentile {100 * o['p95_abs_dev']:.2f}%, "
          f"{100 * o['share_within_1pct']:.1f}% within 1%; {o['n_split_like']} split-like discrepancies (ratio outside [2/3, 3/2]). "
          "Note the OHLCV closes are as stored by DoltHub (checked for split adjustment in the comparison).")
    a("\n## 6. Earnings calendar, symbol master, dividends, splits (DoltHub)\n")
    if ef:
        a(f"* earnings_calendar: {ef['rows']:,} rows for {ef['symbols']:,} symbols, {ef['date_min']}..{ef['date_max']} (the table starts on "
          f"2020-01-22; nothing exists for 2019-10-01..2020-01-21). `when` counts: {ef['when_counts']}; NULL share {100 * ef['when_null_share']:.1f}%. "
          f"{ef['options_symbols_with_rows']} of {ef['options_symbols']} option symbols have at least one row; "
          f"{ef['rows_options_symbols_2020-01-22_2025-04-22']:,} rows fall in the sample window 2020-01-22..2025-04-22 for option symbols "
          f"(NULL `when` share {100 * ef['rows_options_symbols_window_when_null_share']:.1f}%).")
        a(f"* Pitfalls: {ef['consecutive_gap_lt_30d']:,} consecutive rows of the same symbol are less than 30 days apart "
          f"({100 * ef['consecutive_gap_lt_30d_share_null_when']:.0f}% of them with NULL `when`): the calendar keeps superseded projected dates "
          f"that rolled week by week. {ef['weekend_dates']} rows fall on a weekend.")
        a(f"* Ticker re-use and renames: the current symbol master flags {ef['n_etf_in_options_db']} option symbols as ETFs, but "
          f"{len(ef['etf_flag_but_has_earnings_in_window'])} of them announced earnings in the window "
          f"({', '.join(ef['etf_flag_but_has_earnings_in_window'][:10])}, ...): the ticker was re-used by an ETF after the company "
          f"delisted or was renamed (FB -> META in June 2022, for instance), so is_etf is not usable historically. The usable rule is "
          f"'no earnings row in the window': {ef['options_symbols_without_any_earnings_row']} option symbols have no row at all, "
          f"{len(ef['etf_flag_without_earnings'])} of them ETF-flagged (e.g. {', '.join(ef['etf_flag_without_earnings'][:6])}). "
          f"{ef['n_symbols_ended_before_last_snapshot']} symbols stop being quoted before the last snapshot and "
          f"{ef['n_symbols_started_after_first_snapshot']} start after the first; the {ef['n_rename_candidates']} isolated "
          f"end/start coincidences in output/symbol_transitions_candidates.json are weak evidence (block changes of the vendor's "
          f"universe dominate), so renames of large names must be curated by hand.")
    a("* symbol_master (stocks.symbol): listing exchange, market category, ETF flag, round lot, financial status, last_seen; "
      "no sector/industry/market-cap field (size proxies must come from price level or option activity, as PLAN.md anticipates). "
      "The table is current, not point-in-time.")
    a("* dividends (stocks.dividend): cash dividends by ex-date 2019-01-01..2025-06-30 for the option symbols; splits (stocks.split): "
      "all split events (some duplicated announcement/effective rows, e.g. AMZN 2022-05-26 and 2022-06-06; de-duplicate by symbol and factor within 60 days).")
    a("\n## 7. Rates\n")
    rs = summary.get("rates") or {}
    if rs:
        a(f"* 1-month Treasury CMT from DoltHub rates.us_treasury ({rs['treasury_rows']} rows 2019-01-02..2025-06-30), FRED DGS1MO as fallback, "
          f"forward-filled to calendar days ({rs['trading_days_r1m_forward_filled']} trading days needed the fill); range "
          f"{100 * rs['r_1m_min']:.2f}%..{100 * rs['r_1m_max']:.2f}%. VIX close (FRED VIXCLS) range {rs['vix_min']:.2f}..{rs['vix_max']:.2f}.")
    (kd.OUTPUT_DIR / "data_notes.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    st = load_json(kd.OUTPUT_DIR / "coverage_stats.json")
    if st is None:
        raise SystemExit("run data_coverage.py first")
    pr = load_json(kd.OUTPUT_DIR / "parity_runtime.json")
    if "--tables-only" in sys.argv[1:]:
        # re-write tables/data_coverage.tex only (from the JSON files above); no figure, JSON or notes file
        coverage_table(st, pr)
        print("tables/data_coverage.tex written (--tables-only)")
        return
    pc = load_json(kd.OUTPUT_DIR / "parity_check.json")
    rs = load_json(kd.OUTPUT_DIR / "rates_summary.json")
    con = kd.duckdb_connect()
    reg = coverage_table(st, pr)
    fc = fig_coverage(st, con)
    fp = fig_parity(con)
    con.close()
    ef = earnings_facts()
    manifest = kd.manifest_load()
    summary = {
        "generated_utc": kd.utc_now_iso(),
        "table_data_coverage": reg,
        "table_data_parity": pc,
        "fig_coverage": fc, "fig_parity": fp,
        "coverage_stats": st, "parity_runtime": pr, "parity_check": pc, "rates": rs, "earnings": ef,
        "manifest_files": {k: {kk: v.get(kk) for kk in ("rows", "sha256", "retrieved_utc", "n_requests")}
                           for k, v in manifest.get("files", {}).items()},
    }
    kd.write_json(kd.OUTPUT_DIR / "data_summary.json", summary)
    write_notes(summary)
    print("tables/data_coverage.tex, figures/fig_coverage.pdf, "
          + ("figures/fig_parity.pdf, " if fp else "(no parity figure: comparison missing), ")
          + "output/data_summary.json, output/data_notes.md written")


if __name__ == "__main__":
    main()
