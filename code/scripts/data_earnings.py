"""data_earnings.py -- earnings calendar, symbol master, dividends and splits from DoltHub.

  1. earnings.earnings_calendar, all symbols, date 2019-10-01 .. 2025-06-30
       -> data/raw/earnings_calendar.parquet   (act_symbol, date, when)
     Keyset pagination on the primary key (act_symbol, date), 1,000 rows per request,
     sequential requests with retries/backoff; every response cached in data/raw/cache/dolt/.
  2. stocks.symbol for the symbols present in the options database
       -> data/raw/symbol_master.parquet  (security_name, listing_exchange, market_category,
          is_etf, round_lot_size, financial_status, last_seen ...).  No sector or market-cap
          field exists in the table; the symbol master only gives exchange / ETF flags.
  3. stocks.dividend for the same symbols, ex_date 2019-01-01 .. 2025-06-30
       -> data/raw/dividends.parquet (act_symbol, ex_date, amount)
  4. stocks.split for the same symbols (all dates) -> data/raw/splits.parquet
Everything is recorded in data/raw/MANIFEST.json (URL template, query, UTC time, rows, sha256,
per-request logs as JSONL next to the parquet files).

Run:  python code/scripts/data_earnings.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

EARN_START, EARN_END = "2019-10-01", "2025-06-30"
DIV_START, DIV_END = "2019-01-01", "2025-06-30"


def write_log(path: Path, log: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in log:
            f.write(pd.Series(e).to_json() + "\n")


def options_symbols() -> list[str]:
    con = kd.duckdb_connect()
    syms = [r[0] for r in con.execute(
        f"SELECT DISTINCT act_symbol FROM {kd.opt_scan()} ORDER BY 1").fetchall()]
    con.close()
    return syms


def download_earnings() -> pd.DataFrame:
    t0 = time.time()
    log: list[dict] = []
    where = f"`date` BETWEEN '{EARN_START}' AND '{EARN_END}'"
    rows = list(kd.dolt_keyset("earnings", "`act_symbol`, `date`, `when`", "earnings_calendar", where,
                               ["act_symbol", "date"], log=log))
    df = pd.DataFrame(rows, columns=["act_symbol", "date", "when"])
    df["date"] = pd.to_datetime(df["date"])
    df["when"] = df["when"].astype("string")
    n_dup = int(df.duplicated(["act_symbol", "date"]).sum())
    df = df.drop_duplicates(["act_symbol", "date"]).sort_values(["act_symbol", "date"]).reset_index(drop=True)
    out = kd.DATA_RAW / "earnings_calendar.parquet"
    df.to_parquet(out, index=False)
    logp = kd.DATA_RAW / "earnings_calendar_requests.jsonl"
    write_log(logp, log)
    when_counts = df["when"].fillna("<NULL>").value_counts().to_dict()
    kd.manifest_record(kd.rel(out), {
        "source": "DoltHub post-no-preference/earnings, table earnings_calendar, branch master, SQL API",
        "url_template": kd.dolt_url("earnings", "<SQL>"),
        "query": f"SELECT `act_symbol`, `date`, `when` FROM earnings_calendar WHERE {where} "
                 f"[AND (`act_symbol`,`date`) > (last)] ORDER BY `act_symbol`, `date` LIMIT 1000",
        "pagination": "keyset on primary key (act_symbol, date); 1,000 rows per request",
        "n_requests": len(log), "requests_log": kd.rel(logp),
        "retrieved_utc": max(e["retrieved_utc"] for e in log),
        "rows": int(len(df)), "duplicates_dropped": n_dup, "sha256": kd.sha256_file(out),
        "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
        "n_symbols": int(df["act_symbol"].nunique()), "when_counts": {str(k): int(v) for k, v in when_counts.items()},
        "notes": "The table starts on 2020-01-22; no rows exist for 2019-10-01..2020-01-21 even though the "
                 "query range includes them. 'when' is NULL for a sizeable share of rows.",
    })
    print(f"earnings_calendar: {len(df)} rows, {df['act_symbol'].nunique()} symbols, "
          f"{df['date'].min().date()}..{df['date'].max().date()}, {len(log)} requests, "
          f"{time.time() - t0:.0f}s; when counts: {when_counts}")
    return df


def download_symbol_master(syms: list[str]) -> pd.DataFrame:
    t0 = time.time()
    log: list[dict] = []
    frames = []
    chunk = 300  # < 1,000 rows per request by construction (primary key act_symbol)
    for i in range(0, len(syms), chunk):
        part = syms[i:i + chunk]
        sql = f"SELECT * FROM symbol WHERE `act_symbol` IN {kd.sql_in_list(part)} ORDER BY `act_symbol`"
        res = kd.dolt_query("stocks", sql)
        if res["status"] != "Success":
            raise kd.DoltError(f"symbol chunk {i}: status {res['status']}")
        log.append({"url": res["url"], "sql": sql[:200] + "...", "retrieved_utc": res["retrieved_utc"],
                    "rows": len(res["rows"]), "elapsed_s": round(res["elapsed_s"], 3), "from_cache": res["from_cache"]})
        frames.append(kd.rows_to_frame(res["rows"], res["schema"]))
        print(f"  [stocks.symbol] chunk {i // chunk + 1}: {len(res['rows'])} rows ({res['elapsed_s']:.1f}s)", flush=True)
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    for c in ("is_etf", "is_test_issue", "is_next_shares", "round_lot_size"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "last_seen" in df.columns:
        df["last_seen"] = pd.to_datetime(df["last_seen"], errors="coerce")
    df = df.sort_values("act_symbol").reset_index(drop=True)
    missing = sorted(set(syms) - set(df["act_symbol"]))
    out = kd.DATA_RAW / "symbol_master.parquet"
    df.to_parquet(out, index=False)
    logp = kd.DATA_RAW / "symbol_master_requests.jsonl"
    write_log(logp, log)
    kd.write_json(kd.OUTPUT_DIR / "symbols_missing_in_symbol_master.json", missing)
    kd.manifest_record(kd.rel(out), {
        "source": "DoltHub post-no-preference/stocks, table symbol, branch master, SQL API",
        "url_template": kd.dolt_url("stocks", "<SQL>"),
        "query": "SELECT * FROM symbol WHERE `act_symbol` IN (<300 options-database symbols>) ORDER BY `act_symbol`",
        "n_requests": len(log), "requests_log": kd.rel(logp),
        "retrieved_utc": max(e["retrieved_utc"] for e in log),
        "rows": int(len(df)), "sha256": kd.sha256_file(out),
        "n_options_symbols_requested": len(syms), "n_missing": len(missing),
        "missing_list": "output/symbols_missing_in_symbol_master.json",
        "columns": list(df.columns),
        "notes": "Current (not point-in-time) symbol master: listing_exchange, market_category, is_etf, "
                 "round_lot_size, financial_status, last_seen. No sector, industry or market-cap field.",
    })
    print(f"symbol_master: {len(df)} of {len(syms)} symbols found ({len(missing)} missing), "
          f"{len(log)} requests, {time.time() - t0:.0f}s; is_etf=1: {int((df['is_etf'] == 1).sum())}")
    return df


def download_keyed_table(db: str, table: str, syms: list[str], select: str, key_cols: list[str],
                         date_col: str | None, start: str | None, end: str | None, out_name: str,
                         chunk: int, notes: str) -> pd.DataFrame:
    t0 = time.time()
    log: list[dict] = []
    rows: list[dict] = []
    for i in range(0, len(syms), chunk):
        part = syms[i:i + chunk]
        where = f"`act_symbol` IN {kd.sql_in_list(part)}"
        if date_col and start and end:
            where += f" AND `{date_col}` BETWEEN '{start}' AND '{end}'"
        n0 = len(rows)
        rows.extend(kd.dolt_keyset(db, select, table, where, key_cols, log=log, verbose=False))
        print(f"  [{db}.{table}] chunk {i // chunk + 1}/{(len(syms) + chunk - 1) // chunk}: "
              f"{len(rows) - n0} rows (requests so far {len(log)})", flush=True)
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=[c.strip('` ') for c in select.split(',')])
    for c in df.columns:
        if c.endswith("date"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
        elif c not in ("act_symbol",):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(key_cols).sort_values(key_cols).reset_index(drop=True)
    out = kd.DATA_RAW / out_name
    df.to_parquet(out, index=False)
    logp = kd.DATA_RAW / (out.stem + "_requests.jsonl")
    write_log(logp, log)
    kd.manifest_record(kd.rel(out), {
        "source": f"DoltHub post-no-preference/{db}, table {table}, branch master, SQL API",
        "url_template": kd.dolt_url(db, "<SQL>"),
        "query": f"SELECT {select} FROM {table} WHERE `act_symbol` IN (<{chunk} options-database symbols>)"
                 + (f" AND `{date_col}` BETWEEN '{start}' AND '{end}'" if date_col and start else "")
                 + f" ORDER BY {', '.join(key_cols)} LIMIT 1000 (keyset pagination on {key_cols})",
        "n_requests": len(log), "requests_log": kd.rel(logp),
        "retrieved_utc": max(e["retrieved_utc"] for e in log) if log else None,
        "rows": int(len(df)), "sha256": kd.sha256_file(out),
        "n_symbols_requested": len(syms), "n_symbols_with_rows": int(df["act_symbol"].nunique()) if len(df) else 0,
        "notes": notes,
    })
    print(f"{out_name}: {len(df)} rows for {df['act_symbol'].nunique() if len(df) else 0} symbols, "
          f"{len(log)} requests, {time.time() - t0:.0f}s")
    return df


def main() -> None:
    t0 = time.time()
    download_earnings()
    syms = options_symbols()
    print(f"{len(syms)} distinct symbols in the options database")
    download_symbol_master(syms)
    download_keyed_table("stocks", "dividend", syms, "`act_symbol`, `ex_date`, `amount`",
                         ["act_symbol", "ex_date"], "ex_date", DIV_START, DIV_END, "dividends.parquet",
                         chunk=100, notes="Cash dividends by ex-dividend date; amount in USD per share.")
    download_keyed_table("stocks", "split", syms, "`act_symbol`, `ex_date`, `to_factor`, `for_factor`",
                         ["act_symbol", "ex_date"], None, None, None, "splits.parquet",
                         chunk=300, notes="Stock splits (to_factor for for_factor), all dates in the table.")
    print(f"data_earnings.py done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
