"""data_coverage.py -- structure of the options database (duckdb only; no full load into pandas).

(a) Snapshot calendar                      -> data/derived/snapshots.parquet
    one row per snapshot date: weekday, rows, symbols, expirations, NYSE trading-day flag,
    effective trading date (previous trading day for a non-trading-day label), fingerprint
    duplicates (20 most-quoted symbols, and the full snapshot) against the previous snapshot,
    redundant flag (non-trading-day label whose effective date already has a snapshot),
    partial-snapshot flag, stale rows (expiration < date), cadence regime, gap to the previous
    effective snapshot in trading days.
(b) Coverage index                         -> data/derived/coverage.parquet
    one row per (date, act_symbol, expiration): n_quotes, n_calls, n_puts, n_strikes, n_pairs,
    strike_min/max, dte (calendar days from the label), dte_eff (from the effective date),
    med_rel_spread (median (ask-bid)/mid over quotes with bid>0, ask>bid), zero_bid_share,
    vol_missing_share (vendor vol <= 0), n_valid, is_monthly (third Friday or the Thursday before
    a Good-Friday third Friday), effective_date, is_redundant.
(c) Per-expiration summary                 -> data/derived/expirations.parquet
    one row per (act_symbol, expiration): first/last quote date, DTE at first/last quote,
    n_snapshots, n_quotes, is_monthly, quoted_inside_11 (last quote at DTE < 11).
Statistics used by tables/figures           -> output/coverage_stats.json

NYSE calendar: hard-coded holidays 2019-2025 in kousej/data.py (source: NYSE Holidays and
Trading Hours).  Run:  python code/scripts/data_coverage.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

OPT = kd.opt_scan()
HASH_COLS = "hash(act_symbol, expiration, strike, call_put, bid, ask, vol, delta)"


def snapshot_calendar(con) -> tuple[pd.DataFrame, list[str]]:
    t0 = time.time()
    top20 = [r[0] for r in con.execute(
        f"SELECT act_symbol FROM {OPT} GROUP BY 1 ORDER BY COUNT(*) DESC, 1 LIMIT 20").fetchall()]
    snap = con.execute(f"""
        SELECT date, COUNT(*) AS n_rows, COUNT(DISTINCT act_symbol) AS n_symbols,
               COUNT(DISTINCT expiration) AS n_expirations,
               MIN(act_symbol) AS symbol_min, MAX(act_symbol) AS symbol_max,
               SUM(CASE WHEN expiration < date THEN 1 ELSE 0 END) AS n_neg_dte_rows,
               SUM(CASE WHEN expiration = date THEN 1 ELSE 0 END) AS n_zero_dte_rows,
               bit_xor({HASH_COLS}) AS fp_full
        FROM {OPT} GROUP BY 1 ORDER BY 1""").df()
    fp20 = con.execute(f"""
        SELECT date, COUNT(*) AS n_rows20, bit_xor({HASH_COLS}) AS fp20
        FROM {OPT} WHERE act_symbol IN {kd.sql_in_list(top20)} GROUP BY 1 ORDER BY 1""").df()
    snap = snap.merge(fp20, on="date", how="left")
    snap["date"] = pd.to_datetime(snap["date"])
    snap["weekday"] = snap["date"].dt.day_name().str[:3]
    snap["is_trading_day"] = kd.is_trading_day(snap["date"])
    prev_td = kd.previous_trading_day(snap["date"], strict=True)
    snap["effective_date"] = np.where(snap["is_trading_day"], snap["date"].values, prev_td.values)
    snap["effective_date"] = pd.to_datetime(snap["effective_date"])
    # duplicates of the previous snapshot (bit-identical rows)
    snap["dup20_prev"] = (snap["n_rows20"].eq(snap["n_rows20"].shift()) & snap["fp20"].eq(snap["fp20"].shift()))
    snap["dup_full_prev"] = (snap["n_rows"].eq(snap["n_rows"].shift()) & snap["fp_full"].eq(snap["fp_full"].shift()))
    snap.loc[0, ["dup20_prev", "dup_full_prev"]] = False
    dates = set(snap["date"])
    snap["is_redundant"] = (~snap["is_trading_day"]) & snap["effective_date"].isin(dates)
    # partial snapshots: far fewer symbols than the trailing median of the 10 previous snapshots
    med_prev = snap["n_symbols"].shift().rolling(10, min_periods=3).median()
    snap["n_symbols_trailing_median"] = med_prev
    snap["is_partial"] = snap["n_symbols"] < 0.6 * med_prev
    snap["alpha_truncated"] = (snap["symbol_min"] > "B") | (snap["symbol_max"] < "Y")
    # cadence regime, by calendar month
    ym = snap["date"].dt.to_period("M")
    wd = snap["date"].dt.weekday  # Mon=0 .. Sun=6
    reg = {}
    for p, g in snap.groupby(ym):
        w = wd[g.index]
        if (w >= 5).mean() >= 0.5:
            reg[p] = "weekly (Saturday label)"
        elif g.shape[0] >= 15 and w[w < 5].nunique() >= 5 and ((w == 1) | (w == 3)).mean() > 0.25:
            reg[p] = "daily"
        else:
            reg[p] = "Mon/Wed/Fri"
    snap["regime"] = ym.map(reg)
    # gap (in NYSE trading days) between consecutive effective, non-redundant snapshots
    eff = snap.loc[~snap["is_redundant"], "effective_date"].drop_duplicates().sort_values()
    td = kd.nyse_trading_days()
    pos = pd.Series(np.searchsorted(td.values, eff.values), index=eff.values)
    gap = pos.diff()
    snap["gap_tdays_prev_effective"] = snap["effective_date"].map(gap)
    snap["year"] = snap["date"].dt.year
    cols = ["date", "weekday", "year", "regime", "n_rows", "n_symbols", "n_expirations", "symbol_min", "symbol_max",
            "is_trading_day", "effective_date", "is_redundant", "dup20_prev", "dup_full_prev", "is_partial",
            "alpha_truncated", "n_symbols_trailing_median", "n_neg_dte_rows", "n_zero_dte_rows",
            "gap_tdays_prev_effective", "n_rows20", "fp20", "fp_full"]
    snap = snap[cols]
    out = kd.DATA_DERIVED / "snapshots.parquet"
    snap.to_parquet(out, index=False)
    print(f"(a) snapshots: {len(snap)} dates, {int((~snap['is_trading_day']).sum())} non-trading-day labels, "
          f"{int(snap['is_redundant'].sum())} redundant, {int(snap['dup20_prev'].sum())} dup20, "
          f"{int(snap['dup_full_prev'].sum())} full duplicates, {int(snap['is_partial'].sum())} partial; "
          f"{time.time() - t0:.0f}s")
    return snap, top20


def coverage_index(con, snap: pd.DataFrame) -> None:
    t0 = time.time()
    out = kd.DATA_DERIVED / "coverage.parquet"
    # The grouped median over all 79.6M quotes at once spills several GiB to disk; the file is
    # sorted by date, so one month at a time (row-group pruning) stays in memory.
    tmp_dir = kd.DATA_DERIVED / "_coverage_parts"
    tmp_dir.mkdir(exist_ok=True)
    for p in tmp_dir.glob("*.parquet"):
        p.unlink()
    months = sorted(set(pd.Timestamp(d).to_period("M") for d in snap["date"]))
    for i, m in enumerate(months):
        a, b = m.start_time.date(), m.end_time.date()
        part = tmp_dir / f"part_{m}.parquet"
        con.execute(f"""
            COPY (
              SELECT date, act_symbol, expiration,
                     COUNT(*) AS n_quotes,
                     SUM(CASE WHEN call_put = 'Call' THEN 1 ELSE 0 END) AS n_calls,
                     SUM(CASE WHEN call_put = 'Put' THEN 1 ELSE 0 END) AS n_puts,
                     COUNT(DISTINCT strike) AS n_strikes,
                     COUNT(DISTINCT CASE WHEN call_put = 'Call' THEN strike END)
                       + COUNT(DISTINCT CASE WHEN call_put = 'Put' THEN strike END)
                       - COUNT(DISTINCT strike) AS n_pairs,
                     MIN(strike) AS strike_min, MAX(strike) AS strike_max,
                     datediff('day', date, expiration) AS dte,
                     quantile_cont(CASE WHEN bid > 0 AND ask > bid THEN (ask - bid) / ((ask + bid) / 2) END, 0.5)
                       AS med_rel_spread,
                     AVG(CASE WHEN bid = 0 THEN 1.0 ELSE 0.0 END) AS zero_bid_share,
                     AVG(CASE WHEN vol <= 0 THEN 1.0 ELSE 0.0 END) AS vol_missing_share,
                     SUM(CASE WHEN bid > 0 AND ask > bid THEN 1 ELSE 0 END) AS n_valid
              FROM {OPT}
              WHERE date BETWEEN DATE '{a}' AND DATE '{b}'
              GROUP BY 1, 2, 3
            ) TO '{part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
        if (i + 1) % 12 == 0 or i == len(months) - 1:
            print(f"    {i + 1}/{len(months)} months aggregated ({time.time() - t0:.0f}s)", flush=True)
    tmp = tmp_dir / "*.parquet"
    exps = con.execute(f"SELECT DISTINCT expiration FROM parquet_scan('{tmp.as_posix()}') ORDER BY 1").df()
    exps["expiration"] = pd.to_datetime(exps["expiration"])
    exps["is_monthly"] = kd.is_monthly_expiration(exps["expiration"])
    exps["exp_weekday"] = exps["expiration"].dt.day_name().str[:3]
    con.register("exps", exps)
    s = snap[["date", "effective_date", "is_redundant", "is_trading_day"]].copy()
    con.register("snaps", s)
    con.execute(f"""
        COPY (
          SELECT c.*, e.is_monthly, e.exp_weekday, s.effective_date, s.is_redundant, s.is_trading_day,
                 datediff('day', s.effective_date, c.expiration) AS dte_eff,
                 year(c.date) AS year
          FROM parquet_scan('{tmp.as_posix()}') c
          LEFT JOIN exps e ON c.expiration = e.expiration
          LEFT JOIN snaps s ON c.date = s.date
          ORDER BY c.date, c.act_symbol, c.expiration
        ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    for p in tmp_dir.glob("*.parquet"):
        p.unlink()
    tmp_dir.rmdir()
    n = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{out.as_posix()}')").fetchone()[0]
    print(f"(b) coverage: {n} (date, symbol, expiration) rows; {time.time() - t0:.0f}s")


def expiration_summary(con) -> None:
    t0 = time.time()
    cov = (kd.DATA_DERIVED / "coverage.parquet").as_posix()
    out = kd.DATA_DERIVED / "expirations.parquet"
    con.execute(f"""
        COPY (
          SELECT act_symbol, expiration, ANY_VALUE(is_monthly) AS is_monthly, ANY_VALUE(exp_weekday) AS exp_weekday,
                 MIN(date) AS first_date, MAX(date) AS last_date,
                 MAX(dte) AS dte_first, MIN(dte) AS dte_last,
                 MIN(CASE WHEN NOT is_redundant THEN dte_eff END) AS dte_last_eff,
                 COUNT(*) AS n_snapshots, SUM(CASE WHEN NOT is_redundant THEN 1 ELSE 0 END) AS n_snapshots_effective,
                 SUM(n_quotes) AS n_quotes, MAX(n_strikes) AS n_strikes_max,
                 (MIN(dte) < 11) AS quoted_inside_11, (MIN(dte) <= 7) AS quoted_inside_7
          FROM parquet_scan('{cov}') WHERE dte >= 0
          GROUP BY 1, 2 ORDER BY 1, 2
        ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    n = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{out.as_posix()}')").fetchone()[0]
    print(f"(c) expirations: {n} (symbol, expiration) rows; {time.time() - t0:.0f}s")


def statistics(con, snap: pd.DataFrame, top20: list[str]) -> None:
    t0 = time.time()
    cov = (kd.DATA_DERIVED / "coverage.parquet").as_posix()
    exp = (kd.DATA_DERIVED / "expirations.parquet").as_posix()
    st: dict = {"top20_symbols": top20}
    # ---- snapshots by year
    td = kd.nyse_trading_days()
    by = {}
    for y, g in snap.groupby("year"):
        tdy = td[(td.year == y) & (td <= snap["date"].max())]
        eff = set(g.loc[~g["is_redundant"], "effective_date"])
        by[int(y)] = {
            "snapshots": int(len(g)), "non_trading_day_labels": int((~g["is_trading_day"]).sum()),
            "redundant": int(g["is_redundant"].sum()), "effective": int(len(eff)),
            "dup20_prev": int(g["dup20_prev"].sum()), "dup_full_prev": int(g["dup_full_prev"].sum()),
            "partial": int(g["is_partial"].sum()),
            "trading_days_through_last_snapshot": int(len(tdy)),
            "share_trading_days_covered": float(len(eff.intersection(set(tdy))) / max(len(tdy), 1)),
            "median_symbols": float(g["n_symbols"].median()), "median_rows": float(g["n_rows"].median()),
            "max_gap_tdays": float(g["gap_tdays_prev_effective"].max()),
            "regimes": g["regime"].value_counts().to_dict(),
        }
    st["snapshots_by_year"] = by
    st["snapshots_total"] = int(len(snap))
    st["dates_min"] = str(snap["date"].min().date())
    st["dates_max"] = str(snap["date"].max().date())
    st["dup20_pairs"] = [{"prev": str(p.date()), "date": str(d.date()), "holiday": kd.NYSE_HOLIDAYS.get(str(d.date()))}
                         for p, d in zip(snap["date"].shift()[snap["dup20_prev"]], snap["date"][snap["dup20_prev"]])]
    st["redundant_dates"] = [str(d.date()) for d in snap.loc[snap["is_redundant"], "date"]]
    st["non_trading_day_labels_not_redundant"] = [
        {"date": str(r.date), "effective_date": str(r.effective_date.date()), "weekday": r.weekday}
        for r in snap.loc[(~snap["is_trading_day"]) & (~snap["is_redundant"])].itertuples()
        if r.weekday != "Sat"]
    st["n_saturday_labels"] = int((snap["weekday"] == "Sat").sum())
    st["partial_snapshots"] = [{"date": str(r.date), "n_symbols": int(r.n_symbols), "symbol_min": r.symbol_min,
                                "symbol_max": r.symbol_max} for r in snap.loc[snap["is_partial"]].itertuples()]
    st["negative_dte_dates"] = [{"date": str(r.date), "rows": int(r.n_neg_dte_rows)}
                                for r in snap.loc[snap["n_neg_dte_rows"] > 0].itertuples()]
    st["zero_dte_rows_total"] = int(snap["n_zero_dte_rows"].sum())
    st["negative_dte_rows_total"] = int(snap["n_neg_dte_rows"].sum())
    # ---- regime boundaries
    reg = snap.groupby("regime")["date"].agg(["min", "max", "count"])
    st["regimes"] = {k: {"first": str(v["min"].date()), "last": str(v["max"].date()), "n": int(v["count"])}
                     for k, v in reg.iterrows()}
    # ---- coverage rows by year
    q = con.execute(f"""
        SELECT year, COUNT(*) AS n_rows, COUNT(DISTINCT act_symbol) AS n_symbols,
               AVG(CASE WHEN is_monthly THEN 1.0 ELSE 0.0 END) AS share_monthly,
               AVG(CASE WHEN dte < 0 THEN 1.0 ELSE 0.0 END) AS b_neg,
               AVG(CASE WHEN dte BETWEEN 0 AND 7 THEN 1.0 ELSE 0.0 END) AS b_0_7,
               AVG(CASE WHEN dte BETWEEN 8 AND 14 THEN 1.0 ELSE 0.0 END) AS b_8_14,
               AVG(CASE WHEN dte BETWEEN 15 AND 30 THEN 1.0 ELSE 0.0 END) AS b_15_30,
               AVG(CASE WHEN dte BETWEEN 31 AND 45 THEN 1.0 ELSE 0.0 END) AS b_31_45,
               AVG(CASE WHEN dte BETWEEN 46 AND 60 THEN 1.0 ELSE 0.0 END) AS b_46_60,
               AVG(CASE WHEN dte BETWEEN 61 AND 90 THEN 1.0 ELSE 0.0 END) AS b_61_90,
               AVG(CASE WHEN dte > 90 THEN 1.0 ELSE 0.0 END) AS b_gt90,
               AVG(CASE WHEN dte < 11 AND NOT is_monthly THEN 1.0 ELSE 0.0 END) AS share_weekly_lt11,
               AVG(CASE WHEN NOT is_monthly THEN 1.0 ELSE 0.0 END) AS share_weekly,
               quantile_cont(med_rel_spread, 0.5) AS median_of_med_rel_spread,
               AVG(zero_bid_share) AS mean_zero_bid_share,
               quantile_cont(n_strikes, 0.5) AS median_strikes, quantile_cont(n_pairs, 0.5) AS median_pairs,
               AVG(CASE WHEN n_pairs >= 2 THEN 1.0 ELSE 0.0 END) AS share_ge2_pairs
        FROM parquet_scan('{cov}') WHERE NOT is_redundant GROUP BY 1 ORDER BY 1""").df()
    st["coverage_by_year"] = {int(r["year"]): {k: (float(v) if k != "year" else int(v)) for k, v in r.items()}
                              for _, r in q.iterrows()}
    # expirations per (date, symbol)
    q = con.execute(f"""
        SELECT year, ne, COUNT(*) AS n FROM (
            SELECT year, date, act_symbol, COUNT(*) AS ne FROM parquet_scan('{cov}')
            WHERE NOT is_redundant AND dte >= 0 GROUP BY 1, 2, 3) GROUP BY 1, 2 ORDER BY 1, 2""").df()
    epd = {}
    for y, g in q.groupby("year"):
        tot = g["n"].sum()
        epd[int(y)] = {"n_symbol_dates": int(tot), "share_1": float(g.loc[g["ne"] == 1, "n"].sum() / tot),
                       "share_2": float(g.loc[g["ne"] == 2, "n"].sum() / tot),
                       "share_3plus": float(g.loc[g["ne"] >= 3, "n"].sum() / tot),
                       "mean": float((g["ne"] * g["n"]).sum() / tot)}
    st["expirations_per_symbol_date_by_year"] = epd
    # first (nearest) expiration DTE by year
    q = con.execute(f"""
        SELECT year, quantile_cont(dte1, 0.5) AS median_dte1,
               AVG(CASE WHEN dte1 < 11 THEN 1.0 ELSE 0.0 END) AS share_dte1_lt11,
               AVG(CASE WHEN dte1 <= 7 THEN 1.0 ELSE 0.0 END) AS share_dte1_le7
        FROM (SELECT year, date, act_symbol, MIN(dte) AS dte1 FROM parquet_scan('{cov}')
              WHERE NOT is_redundant AND dte >= 0 GROUP BY 1, 2, 3) GROUP BY 1 ORDER BY 1""").df()
    st["first_expiration_by_year"] = {int(r["year"]): {k: float(v) for k, v in r.items() if k != "year"}
                                      for _, r in q.iterrows()}
    # per-expiration: weeklies quoted inside 11 DTE
    q = con.execute(f"""
        SELECT year(expiration) AS year, is_monthly, COUNT(*) AS n,
               AVG(CASE WHEN quoted_inside_11 THEN 1.0 ELSE 0.0 END) AS share_inside_11,
               AVG(CASE WHEN quoted_inside_7 THEN 1.0 ELSE 0.0 END) AS share_inside_7,
               quantile_cont(dte_last, 0.5) AS median_dte_last, quantile_cont(dte_first, 0.5) AS median_dte_first,
               quantile_cont(n_snapshots_effective, 0.5) AS median_snapshots
        FROM parquet_scan('{exp}') GROUP BY 1, 2 ORDER BY 1, 2""").df()
    st["expirations_by_year_type"] = [{k: (float(v) if k not in ("year", "n") else int(v)) if k != "is_monthly" else bool(v)
                                       for k, v in r.items()} for _, r in q.iterrows()]
    q = con.execute(f"""
        SELECT is_monthly, COUNT(*) AS n, AVG(CASE WHEN quoted_inside_11 THEN 1.0 ELSE 0.0 END) AS share_inside_11,
               AVG(CASE WHEN quoted_inside_7 THEN 1.0 ELSE 0.0 END) AS share_inside_7,
               quantile_cont(dte_last, 0.5) AS median_dte_last, quantile_cont(dte_first, 0.5) AS median_dte_first
        FROM parquet_scan('{exp}') GROUP BY 1 ORDER BY 1""").df()
    st["expirations_by_type"] = {("monthly" if bool(r["is_monthly"]) else "weekly"): {
        "n": int(r["n"]), "share_inside_11": float(r["share_inside_11"]), "share_inside_7": float(r["share_inside_7"]),
        "median_dte_last": float(r["median_dte_last"]), "median_dte_first": float(r["median_dte_first"])}
        for _, r in q.iterrows()}
    # ---- quote-level statistics, one scan per year (a single grouped median spills to disk)
    years = sorted(snap["year"].unique())
    qby = {}
    hist_parts = []
    for y in years:
        a, b = f"{y}-01-01", f"{y}-12-31"
        r = con.execute(f"""
            SELECT COUNT(*) AS n_quotes,
                   quantile_cont(CASE WHEN bid > 0 AND ask > bid THEN (ask - bid) / ((ask + bid) / 2) END, 0.5) AS med_rel_spread,
                   quantile_cont(CASE WHEN bid > 0 AND ask > bid AND (ask + bid) / 2 >= 0.20 THEN (ask - bid) / ((ask + bid) / 2) END, 0.5)
                     AS med_rel_spread_mid_ge_020,
                   quantile_cont(CASE WHEN bid > 0 AND ask > bid AND ABS(delta) BETWEEN 0.15 AND 0.85 AND (ask + bid) / 2 >= 0.20
                                      THEN (ask - bid) / ((ask + bid) / 2) END, 0.5) AS med_rel_spread_core,
                   AVG(CASE WHEN bid = 0 THEN 1.0 ELSE 0.0 END) AS zero_bid_share,
                   AVG(CASE WHEN ask <= bid THEN 1.0 ELSE 0.0 END) AS crossed_or_locked_share,
                   AVG(CASE WHEN vol < 0 THEN 1.0 ELSE 0.0 END) AS vol_neg_share,
                   AVG(CASE WHEN vol = 0 THEN 1.0 ELSE 0.0 END) AS vol_zero_share,
                   quantile_cont(CASE WHEN vol > 0 THEN vol END, 0.5) AS median_vendor_vol,
                   AVG(CASE WHEN (ask + bid) / 2 >= 0.20 THEN 1.0 ELSE 0.0 END) AS share_mid_ge_020
            FROM {OPT} WHERE date BETWEEN DATE '{a}' AND DATE '{b}'""").df().iloc[0]
        qby[int(y)] = {k: float(v) for k, v in r.items()}
        hist_parts.append(con.execute(f"""
            SELECT round((ask - bid) / ((ask + bid) / 2), 4) AS bin, COUNT(*) AS n
            FROM {OPT} WHERE date BETWEEN DATE '{a}' AND DATE '{b}' AND bid > 0 AND ask > bid GROUP BY 1""").df())
        print(f"    quote statistics {y} done ({time.time() - t0:.0f}s)", flush=True)
    st["quotes_by_year"] = qby
    hist = pd.concat(hist_parts).groupby("bin")["n"].sum().sort_index()
    cum = hist.cumsum()
    overall_median_spread = float(hist.index[np.searchsorted(cum.values, cum.iloc[-1] / 2.0)])
    tot = con.execute(f"""
        SELECT COUNT(*) AS n, COUNT(DISTINCT act_symbol) AS n_symbols, COUNT(DISTINCT date) AS n_dates,
               COUNT(DISTINCT expiration) AS n_expirations, MIN(date) AS dmin, MAX(date) AS dmax,
               MIN(expiration) AS emin, MAX(expiration) AS emax,
               SUM(CASE WHEN call_put = 'Call' THEN 1 ELSE 0 END) AS n_calls,
               AVG(CASE WHEN bid = 0 THEN 1.0 ELSE 0.0 END) AS zero_bid_share,
               AVG(CASE WHEN vol <= 0 THEN 1.0 ELSE 0.0 END) AS vol_missing_share
        FROM {OPT}""").df().iloc[0]
    st["totals"] = {k: (str(v) if hasattr(v, "year") else (int(v) if k.startswith("n") else float(v)))
                    for k, v in tot.items()}
    st["totals"]["med_rel_spread"] = overall_median_spread
    st["totals"]["med_rel_spread_note"] = "overall median from a 1e-4-resolution histogram of (ask-bid)/mid over quotes with bid>0, ask>bid"
    # symbols: number of snapshots per symbol
    q = con.execute(f"SELECT act_symbol, COUNT(DISTINCT date) AS nd, MIN(date) AS first, MAX(date) AS last "
                    f"FROM parquet_scan('{cov}') GROUP BY 1").df()
    st["symbols"] = {"n": int(len(q)), "n_with_ge_100_snapshots": int((q["nd"] >= 100).sum()),
                     "n_with_ge_500_snapshots": int((q["nd"] >= 500).sum()),
                     "n_with_lt_10_snapshots": int((q["nd"] < 10).sum()),
                     "with_dot_or_dash": sorted(s for s in q["act_symbol"] if "." in s or "-" in s or "/" in s)}
    st["runtime_s"] = round(time.time() - t0, 1)
    kd.write_json(kd.OUTPUT_DIR / "coverage_stats.json", st)
    print(f"statistics written ({time.time() - t0:.0f}s)")


def main() -> None:
    t0 = time.time()
    con = kd.duckdb_connect()
    snap, top20 = snapshot_calendar(con)
    coverage_index(con, snap)
    expiration_summary(con)
    statistics(con, snap, top20)
    con.close()
    kd.write_json(kd.OUTPUT_DIR / "coverage_runtime.json", {"wall_seconds": round(time.time() - t0, 1)})
    print(f"data_coverage.py done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
