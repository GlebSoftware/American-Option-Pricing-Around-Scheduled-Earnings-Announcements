"""data_ohlcv_subset.py -- daily OHLCV for the 60 most-quoted option symbols, and the
parity-spot cross-check against the close.

DoltHub stocks.ohlcv has primary key (date, act_symbol).  A per-symbol query with a date range
runs into the server's ~55 s deadline (probe: 'context deadline exceeded' after 54 s, with
PARTIAL rows returned under status 'Error'); a single-date query with a 60-symbol IN list
answers in ~0.3-1 s.  The script therefore issues one request per NYSE trading day
2019-01-01 .. 2025-06-30 (~1,630 requests, sequential, cached), stops at --max-minutes and
saves whatever completed (re-running resumes from the cache).

Outputs
  data/raw/ohlcv_subset.parquet            (date, act_symbol, open, high, low, close, volume)
  data/raw/ohlcv_subset_requests.jsonl     one line per request
  output/ohlcv_symbols.json                the 60 symbols and their quote counts
  if data/derived/parity_spot.parquet exists:
  data/derived/parity_vs_close.parquet     join of parity spot and close on (effective_date, symbol)
  tables/data_parity_check.tex             tab:data-parity
  output/parity_check.json                 the numbers in the table

Run:  python code/scripts/data_ohlcv_subset.py [--max-minutes 60] [--compare-only]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

START, END = "2019-01-01", "2025-06-30"
N_SYMBOLS = 60


def top_symbols(n: int) -> pd.DataFrame:
    con = kd.duckdb_connect()
    df = con.execute(f"SELECT act_symbol, COUNT(*) AS n_quotes, COUNT(DISTINCT date) AS n_snapshots "
                     f"FROM {kd.opt_scan()} GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {n}").df()
    con.close()
    return df


def fetch(symbols: list[str], max_minutes: float) -> tuple[pd.DataFrame, list[dict], dict]:
    days = kd.nyse_trading_days(START, END)
    inlist = kd.sql_in_list(symbols)
    log: list[dict] = []
    frames = []
    t0 = time.time()
    n_done = n_cache = 0
    stopped_early = False
    for i, d in enumerate(days):
        if (time.time() - t0) / 60.0 > max_minutes:
            stopped_early = True
            print(f"time cap of {max_minutes} min reached after {i} of {len(days)} dates", flush=True)
            break
        ds = d.strftime("%Y-%m-%d")
        sql = (f"SELECT `date`, `act_symbol`, `open`, `high`, `low`, `close`, `volume` FROM ohlcv "
               f"WHERE `date` = '{ds}' AND `act_symbol` IN {inlist} ORDER BY `act_symbol`")
        try:
            res = kd.dolt_query("stocks", sql, timeout=120, max_retries=4)
        except kd.DoltError as e:
            print(f"  {ds}: FAILED {e}", flush=True)
            log.append({"date": ds, "url": kd.dolt_url("stocks", sql), "retrieved_utc": kd.utc_now_iso(),
                        "rows": 0, "status": "failed", "from_cache": False})
            continue
        log.append({"date": ds, "url": res["url"], "retrieved_utc": res["retrieved_utc"], "rows": len(res["rows"]),
                    "elapsed_s": round(res["elapsed_s"], 3), "status": res["status"], "from_cache": res["from_cache"]})
        n_done += 1
        n_cache += int(res["from_cache"])
        if res["rows"]:
            frames.append(pd.DataFrame(res["rows"]))
        if (i + 1) % 50 == 0 or i == len(days) - 1:
            el = time.time() - t0
            print(f"  {i + 1}/{len(days)} dates, {el / 60:.1f} min, {n_cache} from cache, "
                  f"last {ds}: {len(res['rows'])} rows ({res['elapsed_s']:.1f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["date", "act_symbol", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(["date", "act_symbol"]).drop_duplicates(["date", "act_symbol"]).reset_index(drop=True)
    info = {"n_trading_days_in_range": int(len(days)), "n_dates_requested": n_done,
            "n_dates_from_cache": n_cache, "stopped_early": stopped_early,
            "wall_minutes": round((time.time() - t0) / 60.0, 2)}
    return df, log, info


def save_fetch(df: pd.DataFrame, log: list[dict], info: dict, symbols: pd.DataFrame) -> None:
    out = kd.DATA_RAW / "ohlcv_subset.parquet"
    df.to_parquet(out, index=False)
    logp = kd.DATA_RAW / "ohlcv_subset_requests.jsonl"
    with open(logp, "w", encoding="utf-8") as f:
        for e in log:
            f.write(pd.Series(e).to_json() + "\n")
    kd.write_json(kd.OUTPUT_DIR / "ohlcv_symbols.json", {
        "selection": f"the {N_SYMBOLS} symbols with the most quotes in the options database",
        "symbols": symbols.to_dict(orient="records")})
    n_sym_days = df.groupby("act_symbol").size()
    kd.manifest_record(kd.rel(out), {
        "source": "DoltHub post-no-preference/stocks, table ohlcv, branch master, SQL API",
        "url_template": kd.dolt_url("stocks", "<SQL>"),
        "query": "SELECT `date`, `act_symbol`, `open`, `high`, `low`, `close`, `volume` FROM ohlcv WHERE `date` = "
                 "'<trading day>' AND `act_symbol` IN (<60 symbols>) ORDER BY `act_symbol`  -- one request per NYSE "
                 f"trading day {START}..{END}",
        "why_per_date": "per-symbol date-range queries exceed the server deadline (~55 s) and return partial rows "
                        "with status 'Error'; single-date queries answer in ~0.3-1 s",
        "n_requests": len(log), "requests_log": kd.rel(logp), "symbols_file": "output/ohlcv_symbols.json",
        "retrieved_utc": max(e["retrieved_utc"] for e in log) if log else None,
        "rows": int(len(df)), "sha256": kd.sha256_file(out),
        "date_min": str(df["date"].min().date()) if len(df) else None,
        "date_max": str(df["date"].max().date()) if len(df) else None,
        "n_symbols": int(df["act_symbol"].nunique()) if len(df) else 0,
        "rows_per_symbol_min": int(n_sym_days.min()) if len(df) else 0,
        "rows_per_symbol_max": int(n_sym_days.max()) if len(df) else 0,
        "fetch_info": info,
        "notes": "Prices are as stored by the vendor (no adjustment applied here); see splits.parquet.",
    })
    print(f"ohlcv_subset: {len(df)} rows, {df['act_symbol'].nunique() if len(df) else 0} symbols, "
          f"{df['date'].min().date() if len(df) else None}..{df['date'].max().date() if len(df) else None}; {info}")


def compare_with_parity() -> None:
    pp = kd.DATA_DERIVED / "parity_spot.parquet"
    op = kd.DATA_RAW / "ohlcv_subset.parquet"
    if not pp.exists() or not op.exists():
        print("parity_spot.parquet or ohlcv_subset.parquet missing: comparison skipped")
        return
    par = pd.read_parquet(pp)
    oh = pd.read_parquet(op)[["date", "act_symbol", "close"]].rename(columns={"date": "effective_date"})
    par["effective_date"] = pd.to_datetime(par["effective_date"])
    oh["effective_date"] = pd.to_datetime(oh["effective_date"])
    m = par.merge(oh, on=["effective_date", "act_symbol"], how="inner")
    m = m[m["close"].notna() & (m["close"] > 0) & m["S_parity"].notna()].copy()
    m["ratio"] = m["S_parity"] / m["close"]
    m["abs_dev"] = (m["ratio"] - 1.0).abs()
    m["year"] = m["effective_date"].dt.year
    # split-like discrepancies (ratio near an integer factor or its inverse) are reported separately
    m["split_like"] = (m["ratio"] > 1.5) | (m["ratio"] < 1 / 1.5)
    out = kd.DATA_DERIVED / "parity_vs_close.parquet"
    m.to_parquet(out, index=False)

    def stats(g: pd.DataFrame) -> dict:
        ok = g[g["parity_ok"]] if "parity_ok" in g else g
        return {"n": int(len(g)), "n_parity_ok": int(len(ok)),
                "median_abs_dev": float(g["abs_dev"].median()), "p95_abs_dev": float(g["abs_dev"].quantile(0.95)),
                "median_abs_dev_ok": float(ok["abs_dev"].median()) if len(ok) else None,
                "p95_abs_dev_ok": float(ok["abs_dev"].quantile(0.95)) if len(ok) else None,
                "share_within_1pct": float((g["abs_dev"] <= 0.01).mean()),
                "share_within_1pct_ok": float((ok["abs_dev"] <= 0.01).mean()) if len(ok) else None,
                "n_split_like": int(g["split_like"].sum())}

    res = {"overall": stats(m), "by_year": {int(y): stats(g) for y, g in m.groupby("year")},
           "n_symbols": int(m["act_symbol"].nunique()),
           "date_min": str(m["effective_date"].min().date()), "date_max": str(m["effective_date"].max().date()),
           "definition": "abs_dev = |S_parity / close - 1| on common (effective trading date, symbol); "
                         "'ok' restricts to parity_ok (>= 2 pairs, dispersion <= 1%)"}
    kd.write_json(kd.OUTPUT_DIR / "parity_check.json", res)

    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Parity-implied spot versus the daily close (DoltHub OHLCV) for the 60 most-quoted symbols. "
        r"The deviation is $\abs{S_{\mathrm{parity}}/\mathrm{Close}-1}$ on common trading dates; "
        r"`filtered' keeps the (date, symbol) pairs that pass the plain parity filter ($\geq 2$ pairs, dispersion $\leq 1\%$).}",
        r"\label{tab:data-parity}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{All pairs} & \multicolumn{3}{c}{Filtered} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
        r"Year & $n$ & Median (\%) & P95 (\%) & $\leq 1\%$ (\%) & $n$ & Median (\%) & P95 (\%) \\",
        r"\midrule",
    ]
    for y in sorted(res["by_year"]):
        s = res["by_year"][y]
        lines.append(f"{y} & {s['n']:,} & {100 * s['median_abs_dev']:.2f} & {100 * s['p95_abs_dev']:.2f} & "
                     f"{100 * s['share_within_1pct']:.1f} & {s['n_parity_ok']:,} & "
                     f"{100 * (s['median_abs_dev_ok'] or float('nan')):.2f} & {100 * (s['p95_abs_dev_ok'] or float('nan')):.2f} \\\\")
    s = res["overall"]
    lines += [r"\midrule",
              f"All & {s['n']:,} & {100 * s['median_abs_dev']:.2f} & {100 * s['p95_abs_dev']:.2f} & "
              f"{100 * s['share_within_1pct']:.1f} & {s['n_parity_ok']:,} & "
              f"{100 * (s['median_abs_dev_ok'] or float('nan')):.2f} & {100 * (s['p95_abs_dev_ok'] or float('nan')):.2f} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (kd.TABLES_DIR / "data_parity_check.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"parity check: {s['n']} pairs, median |dev| {100 * s['median_abs_dev']:.3f}%, "
          f"p95 {100 * s['p95_abs_dev']:.3f}%, split-like {s['n_split_like']}; table written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()
    if not args.compare_only:
        symbols = top_symbols(N_SYMBOLS)
        print("symbols:", ", ".join(symbols["act_symbol"]))
        df, log, info = fetch(list(symbols["act_symbol"]), args.max_minutes)
        save_fetch(df, log, info, symbols)
    compare_with_parity()


if __name__ == "__main__":
    main()
