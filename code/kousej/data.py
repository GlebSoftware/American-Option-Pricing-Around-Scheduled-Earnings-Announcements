"""Shared data-layer utilities for the Kou-SEJ paper.

Contents
--------
* Paths of the paper folder and of the (external) options database (``options_db_path``: the environment
  variable ``KOUSEJ_OPTIONS_DB``, else ``data/external/options_chain_04_22_2025.parquet`` in the paper folder,
  else the same file name next to the paper folder).  ``ensure_dirs()`` creates the output folders; importing
  the module creates nothing.
* ``dolt_query``: DoltHub SQL API client (post-no-preference/<db>, master branch) with
  retries + exponential backoff, a politeness delay, and an on-disk cache of every raw
  response under data/raw/cache/dolt/<db>/.  Partial responses (status 'Error' with rows)
  are never accepted.
* ``dolt_keyset``: keyset pagination (``WHERE (k1,k2) > (v1,v2) ORDER BY k1,k2 LIMIT n``)
  around the 1,000-row hard limit of the API.
* ``fred_csv``: FRED fredgraph.csv download with cache.
* MANIFEST.json bookkeeping (``manifest_record``): URL/query, UTC retrieval time, rows, sha256.
* NYSE trading calendar 2019-2025 (hard-coded holiday list, source: NYSE 'Holidays and
  Trading Hours', https://www.nyse.com/markets/hours-calendars; special closure 2025-01-09
  National Day of Mourning for President Carter).
* Vectorized Black-Scholes price / vega / delta / implied volatility (bisection, NaN outside the
  no-arbitrage bounds): ``bs_price_vec``, ``bs_vega_vec``, ``bs_delta_vec``, ``implied_vol_vec`` take
  ``sigma``, ``is_call`` and ``q`` as keywords.  The positional names ``bs_price``, ``bs_vega``, ``bs_delta``
  and ``implied_vol`` are kept for the scripts; their argument order (``S, K, T, r, sigma, is_call, q``)
  differs from ``kousej.bench.bs_price`` (``S, K, T, r, q, sigma, kind``).

Nothing here touches the network unless a function with 'dolt' or 'fred' in its name is
called, and every network response is cached so that re-runs are offline.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
# The paper folder (the repository root): two levels above this file, unless KOUSEJ_PAPER_DIR names another one.
PAPER_DIR = Path(os.environ.get("KOUSEJ_PAPER_DIR") or Path(__file__).resolve().parents[2])
DATA_RAW = PAPER_DIR / "data" / "raw"
DATA_DERIVED = PAPER_DIR / "data" / "derived"
CACHE_DIR = DATA_RAW / "cache"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"
OUTPUT_DIR = PAPER_DIR / "output"
MANIFEST_PATH = DATA_RAW / "MANIFEST.json"

# The options database is not distributed with the code (code/README.md, "Obtaining the options database").
OPTIONS_DB_ENV = "KOUSEJ_OPTIONS_DB"
OPTIONS_DB_ENV_OLD = "KOUSEJ_OPTIONS_PARQUET"          # earlier name of the variable, still honored
OPTIONS_DB_NAME = "options_chain_04_22_2025.parquet"
OPTIONS_DB_DEFAULT = PAPER_DIR / "data" / "external" / OPTIONS_DB_NAME


def options_db_path() -> Path:
    """Location of the options database (a parquet file).

    The first that applies: the environment variable ``KOUSEJ_OPTIONS_DB`` (or its earlier name
    ``KOUSEJ_OPTIONS_PARQUET``); ``data/external/options_chain_04_22_2025.parquet`` in the paper folder if that
    file exists; the same file name next to the paper folder if it exists there (the layout the paper was built
    in); otherwise the ``data/external`` default, so that an error names the documented place.
    """
    for var in (OPTIONS_DB_ENV, OPTIONS_DB_ENV_OLD):
        v = os.environ.get(var)
        if v:
            return Path(v)
    if OPTIONS_DB_DEFAULT.exists():
        return OPTIONS_DB_DEFAULT
    beside = PAPER_DIR.parent / OPTIONS_DB_NAME
    if beside.exists():
        return beside
    return OPTIONS_DB_DEFAULT


OPTIONS_PARQUET = options_db_path()


def ensure_dirs() -> None:
    """Create the data, cache, table, figure and output folders of the paper folder (no-op if they exist).

    Called by ``code/scripts/_bootstrap.py``; importing this module creates no folder."""
    for d in (DATA_RAW, DATA_DERIVED, CACHE_DIR, TABLES_DIR, FIGURES_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def opt_scan() -> str:
    """duckdb table expression for the options database; FileNotFoundError (with the remedy) if it is absent."""
    if not OPTIONS_PARQUET.exists():
        raise FileNotFoundError(
            f"options database not found at {OPTIONS_PARQUET}: place {OPTIONS_DB_NAME} in data/external/ of the "
            f"paper folder or set {OPTIONS_DB_ENV} to its path (code/README.md, 'Obtaining the options database')")
    return f"parquet_scan('{OPTIONS_PARQUET.as_posix()}')"


def duckdb_connect(threads: int | None = None, memory_limit: str | None = None):
    """In-memory duckdb connection without progress bar.  Threads and memory limit: the arguments, else the
    environment variables KOUSEJ_DUCKDB_THREADS and KOUSEJ_DUCKDB_MEMORY (e.g. '6GB'), else DuckDB's own defaults."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    if threads is None and os.environ.get("KOUSEJ_DUCKDB_THREADS"):
        threads = int(os.environ["KOUSEJ_DUCKDB_THREADS"])
    if memory_limit is None and os.environ.get("KOUSEJ_DUCKDB_MEMORY"):
        memory_limit = os.environ["KOUSEJ_DUCKDB_MEMORY"]
    if threads is not None:
        con.execute(f"SET threads={int(threads)}")
    if memory_limit is not None:
        con.execute(f"SET memory_limit='{memory_limit}'")
    return con


def utc_now_iso() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file, read in chunks of ``chunk`` bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path: Path | str, obj, indent: int = 2) -> None:
    """Write ``obj`` as UTF-8 JSON (creating the folder); numpy scalars and arrays, dates and paths are converted
    (a numpy NaN becomes null)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=_json_default, ensure_ascii=False)
        f.write("\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (dt.date, dt.datetime, pd.Timestamp)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


# --------------------------------------------------------------------------------------
# DoltHub SQL API
# --------------------------------------------------------------------------------------
DOLT_OWNER = "post-no-preference"
DOLT_BASE = "https://www.dolthub.com/api/v1alpha1/{owner}/{db}/master"
USER_AGENT = "kousej-research/0.1 (academic; sequential polite requests)"
_LAST_REQUEST_TIME = [0.0]


class DoltError(RuntimeError):
    """A DoltHub query failed (after the retries) or returned an error status."""


def dolt_url(db: str, sql: str) -> str:
    """URL of the DoltHub SQL API for ``sql`` on database ``db`` of the owner ``post-no-preference``."""
    return DOLT_BASE.format(owner=DOLT_OWNER, db=db) + "?q=" + urllib.parse.quote(sql, safe="")


def _dolt_cache_path(db: str, sql: str) -> Path:
    key = hashlib.sha256((db + "\n" + sql).encode("utf-8")).hexdigest()[:32]
    d = CACHE_DIR / "dolt" / db
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def dolt_query(
    db: str,
    sql: str,
    *,
    timeout: float = 90.0,
    max_retries: int = 6,
    cache: bool = True,
    min_interval: float = 0.25,
    accept_rowlimit: bool = True,
) -> dict:
    """Run one SQL statement against DoltHub and return a dict:

    {rows, schema, status, message, url, db, sql, retrieved_utc, elapsed_s, from_cache}

    * Responses are cached as raw JSON (plus request metadata) in data/raw/cache/dolt/<db>/.
    * HTTP errors, timeouts and 'Error' statuses are retried with exponential backoff
      (2, 4, 8, 16, 32, 64 s).  A response whose status is 'Error' is never accepted even if
      it carries rows (the API returns partial rows together with 'context deadline exceeded').
    * status 'RowLimit' (exactly 1,000 rows, truncated) is returned to the caller when
      ``accept_rowlimit`` is True so that paginators can react to it.
    """
    cpath = _dolt_cache_path(db, sql)
    if cache and cpath.exists():
        with open(cpath, "r", encoding="utf-8") as f:
            rec = json.load(f)
        resp = rec["response"]
        return {
            "rows": resp.get("rows", []),
            "schema": resp.get("schema", []),
            "status": resp.get("query_execution_status"),
            "message": resp.get("query_execution_message", ""),
            "url": rec["url"],
            "db": db,
            "sql": sql,
            "retrieved_utc": rec["retrieved_utc"],
            "elapsed_s": rec["elapsed_s"],
            "from_cache": True,
        }

    url = dolt_url(db, sql)
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        # politeness: sequential requests, at least ``min_interval`` seconds apart
        wait = _LAST_REQUEST_TIME[0] + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        retrieved = utc_now_iso()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            _LAST_REQUEST_TIME[0] = time.time()
            resp = json.loads(raw.decode("utf-8"))
            status = resp.get("query_execution_status")
            if status == "Success" or (status == "RowLimit" and accept_rowlimit):
                elapsed = time.time() - t0
                if cache:
                    with open(cpath, "w", encoding="utf-8") as f:
                        json.dump(
                            {"db": db, "sql": sql, "url": url, "retrieved_utc": retrieved,
                             "elapsed_s": elapsed, "response": resp},
                            f,
                        )
                return {
                    "rows": resp.get("rows", []),
                    "schema": resp.get("schema", []),
                    "status": status,
                    "message": resp.get("query_execution_message", ""),
                    "url": url,
                    "db": db,
                    "sql": sql,
                    "retrieved_utc": retrieved,
                    "elapsed_s": elapsed,
                    "from_cache": False,
                }
            last_err = DoltError(f"status={status}: {resp.get('query_execution_message', '')[:300]}")
            # a SQL syntax error will not fix itself
            msg = (resp.get("query_execution_message") or "").lower()
            if status == "Error" and ("syntax" in msg or "not found" in msg or "unknown column" in msg):
                raise last_err
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as e:
            _LAST_REQUEST_TIME[0] = time.time()
            last_err = e
        if attempt < max_retries:
            time.sleep(2.0 * (2 ** attempt))
    raise DoltError(f"DoltHub query failed after {max_retries + 1} attempts: {last_err}\nSQL: {sql[:400]}")


def _sql_literal(v) -> str:
    """SQL literal of one value: dates as 'YYYY-MM-DD', booleans as TRUE/FALSE, Python and numpy integers and
    floats as plain numbers (``np.float64(1.5)`` -> ``1.5``), anything else as a quoted, escaped string."""
    if isinstance(v, (dt.date, dt.datetime, pd.Timestamp)):
        return "'" + pd.Timestamp(v).strftime("%Y-%m-%d") + "'"
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    s = str(v).replace("\\", "\\\\").replace("'", "''")
    return "'" + s + "'"


def sql_in_list(values: Iterable) -> str:
    """Parenthesized SQL list of literals, e.g. ``('AAPL','O''R')`` (see ``_sql_literal``)."""
    return "(" + ",".join(_sql_literal(v) for v in values) + ")"


def dolt_keyset(
    db: str,
    select: str,
    table: str,
    where: str,
    key_cols: Sequence[str],
    *,
    page: int = 1000,
    log: list | None = None,
    verbose: bool = True,
) -> Iterator[dict]:
    """Yield rows of ``SELECT <select> FROM <table> WHERE <where>`` in key order, paging
    with ``(k1,...) > (v1,...) ORDER BY k1,... LIMIT page`` (keyset pagination).

    ``key_cols`` must be a unique key (the primary key).  Every request is appended to
    ``log`` as {url, sql, retrieved_utc, rows, elapsed_s, from_cache}.
    """
    keys = ", ".join(f"`{k}`" for k in key_cols)
    last = None
    n_pages = 0
    while True:
        cond = where
        if last is not None:
            tup = ", ".join(_sql_literal(last[k]) for k in key_cols)
            cond = f"({where}) AND ({keys}) > ({tup})"
        sql = f"SELECT {select} FROM {table} WHERE {cond} ORDER BY {keys} LIMIT {page}"
        res = dolt_query(db, sql)
        rows = res["rows"]
        n_pages += 1
        if log is not None:
            log.append({"url": res["url"], "sql": sql, "retrieved_utc": res["retrieved_utc"],
                        "rows": len(rows), "elapsed_s": round(res["elapsed_s"], 3),
                        "status": res["status"], "from_cache": res["from_cache"]})
        if verbose:
            print(f"  [{db}.{table}] page {n_pages}: {len(rows)} rows ({res['elapsed_s']:.1f}s"
                  f"{', cache' if res['from_cache'] else ''})", flush=True)
        for r in rows:
            yield r
        if len(rows) < page:
            break
        last = rows[-1]


def rows_to_frame(rows: list[dict], schema: list[dict] | None = None) -> pd.DataFrame:
    """DoltHub returns every value as a string (or None); convert using the schema."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    types = {c["columnName"]: c.get("columnType", "") for c in (schema or [])}
    for c in df.columns:
        t = types.get(c, "").lower()
        if t.startswith("date"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
        elif t.startswith(("decimal", "int", "bigint", "tinyint", "double", "float", "smallint")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# --------------------------------------------------------------------------------------
# FRED
# --------------------------------------------------------------------------------------
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def fred_csv(series_id: str, dest: Path | str, *, timeout: float = 60.0, max_retries: int = 5) -> dict:
    """Download fredgraph.csv for ``series_id`` to ``dest`` (raw bytes, unchanged) and return
    {url, retrieved_utc, rows, sha256, path}.  The file is re-used if it already exists."""
    dest = Path(dest)
    url = FRED_URL.format(sid=series_id)
    if dest.exists():
        n = sum(1 for _ in open(dest, "r", encoding="utf-8")) - 1
        meta_path = dest.with_suffix(dest.suffix + ".meta.json")
        retrieved = None
        if meta_path.exists():
            retrieved = json.load(open(meta_path, "r", encoding="utf-8")).get("retrieved_utc")
        return {"url": url, "retrieved_utc": retrieved, "rows": n, "sha256": sha256_file(dest),
                "path": str(dest), "from_cache": True}
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            retrieved = utc_now_iso()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            txt = raw.decode("utf-8")
            if not txt.startswith("observation_date"):
                raise ValueError("unexpected FRED payload: " + txt[:80])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(raw)
            with open(dest.with_suffix(dest.suffix + ".meta.json"), "w", encoding="utf-8") as f:
                json.dump({"url": url, "retrieved_utc": retrieved}, f)
            n = txt.count("\n") - (0 if txt.endswith("\n") else -1) - 1
            return {"url": url, "retrieved_utc": retrieved, "rows": n, "sha256": sha256_file(dest),
                    "path": str(dest), "from_cache": False}
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < max_retries:
                time.sleep(2.0 * (2 ** attempt))
    raise RuntimeError(f"FRED download failed for {series_id}: {last_err}")


def read_fred_csv(path: Path | str, name: str) -> pd.DataFrame:
    """Read a saved fredgraph.csv into columns ``date`` (datetime) and ``name`` (float; '.' -> NaN)."""
    df = pd.read_csv(path, na_values=[".", ""])
    df.columns = ["date", name]
    df["date"] = pd.to_datetime(df["date"])
    df[name] = pd.to_numeric(df[name], errors="coerce")
    return df


# --------------------------------------------------------------------------------------
# MANIFEST
# --------------------------------------------------------------------------------------
def manifest_load() -> dict:
    """Contents of data/raw/MANIFEST.json, or an empty manifest if the file does not exist."""
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"_about": "Every raw download of the Kou-SEJ paper. Keys are paths relative to the paper "
                      "folder. Timestamps are UTC. sha256 is of the saved file.", "files": {}}


def manifest_record(rel_path: str, entry: dict) -> None:
    """Insert/replace the manifest entry for ``rel_path`` (relative to the paper folder).
    ``entry`` should contain: source, url_or_query (str or list), retrieved_utc, rows, sha256,
    and optionally notes / requests_log / n_requests."""
    m = manifest_load()
    entry = dict(entry)
    entry.setdefault("recorded_utc", utc_now_iso())
    m["files"][rel_path] = entry
    write_json(MANIFEST_PATH, m)


def rel(path: Path | str) -> str:
    """``path`` relative to the paper folder, with forward slashes."""
    return Path(path).resolve().relative_to(PAPER_DIR.resolve()).as_posix()


# --------------------------------------------------------------------------------------
# NYSE trading calendar 2019-2025
# --------------------------------------------------------------------------------------
# Source: NYSE "Holidays and Trading Hours" (https://www.nyse.com/markets/hours-calendars),
# cross-checked against the exchange's published notices.  Rules applied by the exchange:
# New Year's Day, Martin Luther King Jr. Day, Washington's Birthday, Good Friday, Memorial Day,
# Juneteenth (observed from 2022), Independence Day, Labor Day, Thanksgiving Day, Christmas Day;
# a holiday falling on Saturday is observed on the preceding Friday (except New Year's Day,
# which is then not observed), one falling on Sunday on the following Monday.
NYSE_HOLIDAYS: dict[str, str] = {
    "2019-01-01": "New Year's Day", "2019-01-21": "Martin Luther King Jr. Day",
    "2019-02-18": "Washington's Birthday", "2019-04-19": "Good Friday",
    "2019-05-27": "Memorial Day", "2019-07-04": "Independence Day", "2019-09-02": "Labor Day",
    "2019-11-28": "Thanksgiving Day", "2019-12-25": "Christmas Day",
    "2020-01-01": "New Year's Day", "2020-01-20": "Martin Luther King Jr. Day",
    "2020-02-17": "Washington's Birthday", "2020-04-10": "Good Friday",
    "2020-05-25": "Memorial Day", "2020-07-03": "Independence Day (observed)",
    "2020-09-07": "Labor Day", "2020-11-26": "Thanksgiving Day", "2020-12-25": "Christmas Day",
    "2021-01-01": "New Year's Day", "2021-01-18": "Martin Luther King Jr. Day",
    "2021-02-15": "Washington's Birthday", "2021-04-02": "Good Friday",
    "2021-05-31": "Memorial Day", "2021-07-05": "Independence Day (observed)",
    "2021-09-06": "Labor Day", "2021-11-25": "Thanksgiving Day", "2021-12-24": "Christmas Day (observed)",
    "2022-01-17": "Martin Luther King Jr. Day", "2022-02-21": "Washington's Birthday",
    "2022-04-15": "Good Friday", "2022-05-30": "Memorial Day", "2022-06-20": "Juneteenth (observed)",
    "2022-07-04": "Independence Day", "2022-09-05": "Labor Day", "2022-11-24": "Thanksgiving Day",
    "2022-12-26": "Christmas Day (observed)",
    "2023-01-02": "New Year's Day (observed)", "2023-01-16": "Martin Luther King Jr. Day",
    "2023-02-20": "Washington's Birthday", "2023-04-07": "Good Friday", "2023-05-29": "Memorial Day",
    "2023-06-19": "Juneteenth", "2023-07-04": "Independence Day", "2023-09-04": "Labor Day",
    "2023-11-23": "Thanksgiving Day", "2023-12-25": "Christmas Day",
    "2024-01-01": "New Year's Day", "2024-01-15": "Martin Luther King Jr. Day",
    "2024-02-19": "Washington's Birthday", "2024-03-29": "Good Friday", "2024-05-27": "Memorial Day",
    "2024-06-19": "Juneteenth", "2024-07-04": "Independence Day", "2024-09-02": "Labor Day",
    "2024-11-28": "Thanksgiving Day", "2024-12-25": "Christmas Day",
    "2025-01-01": "New Year's Day", "2025-01-09": "National Day of Mourning (President Carter)",
    "2025-01-20": "Martin Luther King Jr. Day", "2025-02-17": "Washington's Birthday",
    "2025-04-18": "Good Friday", "2025-05-26": "Memorial Day", "2025-06-19": "Juneteenth",
    "2025-07-04": "Independence Day", "2025-09-01": "Labor Day", "2025-11-27": "Thanksgiving Day",
    "2025-12-25": "Christmas Day",
}
CALENDAR_START = pd.Timestamp("2019-01-01")
CALENDAR_END = pd.Timestamp("2025-12-31")


def nyse_holidays() -> pd.DataFrame:
    """The hard-coded NYSE holidays 2019-2025 as a frame with columns ``date`` and ``holiday``, sorted."""
    df = pd.DataFrame({"date": pd.to_datetime(list(NYSE_HOLIDAYS.keys())),
                       "holiday": list(NYSE_HOLIDAYS.values())}).sort_values("date")
    return df.reset_index(drop=True)


def nyse_trading_days(start=CALENDAR_START, end=CALENDAR_END) -> pd.DatetimeIndex:
    """NYSE trading days in ``[start, end]`` (weekdays minus the hard-coded holidays); 2019-2025 only."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < CALENDAR_START or end > CALENDAR_END:
        raise ValueError("NYSE calendar is hard-coded for 2019-01-01 .. 2025-12-31 only")
    bdays = pd.bdate_range(start, end)
    hol = pd.to_datetime(list(NYSE_HOLIDAYS.keys()))
    return bdays[~bdays.isin(hol)]


def is_trading_day(dates) -> np.ndarray:
    """Boolean array: is each date an NYSE trading day (2019-2025 calendar)?"""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    td = nyse_trading_days()
    return np.asarray(d.isin(td))


def previous_trading_day(dates, strict: bool = True) -> pd.DatetimeIndex:
    """For each date the last trading day strictly before it (strict=True) or on/before it."""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    td = nyse_trading_days().values
    side = "left" if strict else "right"
    idx = np.searchsorted(td, d.values, side=side) - 1
    if (idx < 0).any():
        raise ValueError("date before the start of the hard-coded calendar")
    return pd.DatetimeIndex(td[idx])


def next_trading_day(dates, strict: bool = True) -> pd.DatetimeIndex:
    """For each date the first trading day strictly after it (strict=True) or on/after it."""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    td = nyse_trading_days().values
    side = "right" if strict else "left"
    idx = np.searchsorted(td, d.values, side=side)
    if (idx >= len(td)).any():
        raise ValueError("date after the end of the hard-coded calendar")
    return pd.DatetimeIndex(td[idx])


def third_friday(year: int, month: int) -> pd.Timestamp:
    """The third Friday of the month (a holiday is not moved; see ``is_monthly_expiration``)."""
    first = pd.Timestamp(year=year, month=month, day=1)
    # weekday(): Monday=0 ... Friday=4
    offset = (4 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 14)


def is_monthly_expiration(dates) -> np.ndarray:
    """True when the expiration is the standard monthly expiration: the third Friday of its
    month, or the Thursday before it when that Friday is an exchange holiday (e.g. Good
    Friday 2022-04-15 -> 2022-04-14; 2019-04-19 -> 2019-04-18; 2025-04-18 -> 2025-04-17)."""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    hol = set(pd.to_datetime(list(NYSE_HOLIDAYS.keys())))
    out = np.zeros(len(d), dtype=bool)
    for i, x in enumerate(d):
        tf = third_friday(x.year, x.month)
        if tf in hol:
            out[i] = x == tf - pd.Timedelta(days=1)   # the holiday Friday itself is not an expiration
        else:
            out[i] = x == tf
    return out


# --------------------------------------------------------------------------------------
# Black-Scholes (European, continuous dividend yield q), vectorized
# --------------------------------------------------------------------------------------
# Every argument broadcasts (numpy arrays or scalars); rates per year, T in years, is_call boolean.
# The *_vec functions take sigma, is_call and q as keywords so that the argument order cannot be confused with
# kousej.bench.bs_price(S, K, T, r, q, sigma, kind); the positional names below them are kept for the scripts.
def bs_price_vec(S, K, T, r, *, sigma, is_call, q=0.0):
    """Black-Scholes(-Merton) price of a European call (``is_call`` True) or put, as a float ndarray."""
    S, K, T, r, sigma, q = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    is_call = np.asarray(is_call, dtype=bool)
    sig_sqrt = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sig_sqrt
        d2 = d1 - sig_sqrt
    dfq = np.exp(-q * T)
    dfr = np.exp(-r * T)
    call = S * dfq * ndtr(d1) - K * dfr * ndtr(d2)
    put = K * dfr * ndtr(-d2) - S * dfq * ndtr(-d1)
    return np.where(is_call, call, put)


def bs_vega_vec(S, K, T, r, *, sigma, q=0.0):
    """Black-Scholes vega dV/dsigma (per unit of sigma, the same for calls and puts), as a float ndarray."""
    S, K, T, r, sigma, q = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    sig_sqrt = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sig_sqrt
    return S * np.exp(-q * T) * np.sqrt(T) * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)


def bs_delta_vec(S, K, T, r, *, sigma, is_call, q=0.0):
    """Black-Scholes delta dV/dS of a European call or put (with the dividend factor e^{-qT}), as an ndarray."""
    S, K, T, r, sigma, q = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    is_call = np.asarray(is_call, dtype=bool)
    sig_sqrt = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sig_sqrt
    return np.where(is_call, np.exp(-q * T) * ndtr(d1), -np.exp(-q * T) * ndtr(-d1))


def implied_vol_vec(price, S, K, T, r, *, is_call, q=0.0, lo=1e-4, hi=5.0, n_iter=64):
    """Vectorized bisection for the Black-Scholes implied volatility in [lo, hi].

    Returns NaN where the price violates the European no-arbitrage bounds (below the
    discounted intrinsic value or above the upper bound), where T <= 0, or where the root
    lies outside [lo, hi].  Precision after 64 halvings of a 5-wide bracket is ~3e-19,
    far below the quote noise."""
    price, S, K, T, r, q = (np.asarray(x, dtype=float) for x in (price, S, K, T, r, q))
    is_call = np.asarray(is_call, dtype=bool)
    shape = np.broadcast(price, S, K, T, r, is_call, q).shape
    price, S, K, T, r, q, is_call = (np.broadcast_to(x, shape).astype(float if x is not is_call else bool)
                                      for x in (price, S, K, T, r, q, is_call))
    dfr, dfq = np.exp(-r * T), np.exp(-q * T)
    lower = np.where(is_call, np.maximum(S * dfq - K * dfr, 0.0), np.maximum(K * dfr - S * dfq, 0.0))
    upper = np.where(is_call, S * dfq, K * dfr)
    ok = (T > 0) & (price > lower) & (price < upper) & np.isfinite(price) & (S > 0) & (K > 0)
    a = np.full(shape, lo, dtype=float)
    b = np.full(shape, hi, dtype=float)
    # the price is increasing in sigma; check the bracket
    p_lo = bs_price_vec(S, K, T, r, sigma=a, is_call=is_call, q=q)
    p_hi = bs_price_vec(S, K, T, r, sigma=b, is_call=is_call, q=q)
    ok &= (p_lo <= price) & (p_hi >= price)
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        pm = bs_price_vec(S, K, T, r, sigma=m, is_call=is_call, q=q)
        go_up = pm < price
        a = np.where(go_up, m, a)
        b = np.where(go_up, b, m)
    out = 0.5 * (a + b)
    return np.where(ok, out, np.nan)


# Positional forms used by the scripts.  Note the order S, K, T, r, sigma, is_call, q: it is NOT the order of
# kousej.bench.bs_price / kousej.bs_price (S, K, T, r, q, sigma, kind).  New code should call the *_vec forms.
def bs_price(S, K, T, r, sigma, is_call, q=0.0):
    """Positional form of :func:`bs_price_vec` (order S, K, T, r, sigma, is_call, q; not that of kousej.bs_price)."""
    return bs_price_vec(S, K, T, r, sigma=sigma, is_call=is_call, q=q)


def bs_vega(S, K, T, r, sigma, q=0.0):
    """Positional form of :func:`bs_vega_vec` (order S, K, T, r, sigma, q)."""
    return bs_vega_vec(S, K, T, r, sigma=sigma, q=q)


def bs_delta(S, K, T, r, sigma, is_call, q=0.0):
    """Positional form of :func:`bs_delta_vec` (order S, K, T, r, sigma, is_call, q)."""
    return bs_delta_vec(S, K, T, r, sigma=sigma, is_call=is_call, q=q)


def implied_vol(price, S, K, T, r, is_call, q=0.0, lo=1e-4, hi=5.0, n_iter=64):
    """Positional form of :func:`implied_vol_vec` (order price, S, K, T, r, is_call, q; not that of
    kousej.implied_vol, which is the scalar Brent inversion of kousej.bench)."""
    return implied_vol_vec(price, S, K, T, r, is_call=is_call, q=q, lo=lo, hi=hi, n_iter=n_iter)


__all__ = [
    "PAPER_DIR", "DATA_RAW", "DATA_DERIVED", "CACHE_DIR", "TABLES_DIR", "FIGURES_DIR", "OUTPUT_DIR",
    "MANIFEST_PATH", "OPTIONS_DB_ENV", "OPTIONS_DB_DEFAULT", "OPTIONS_PARQUET", "options_db_path", "ensure_dirs",
    "opt_scan", "duckdb_connect", "utc_now_iso", "sha256_file",
    "write_json", "DoltError", "dolt_url", "dolt_query", "dolt_keyset", "sql_in_list", "rows_to_frame",
    "fred_csv", "read_fred_csv", "manifest_load", "manifest_record", "rel", "NYSE_HOLIDAYS",
    "nyse_holidays", "nyse_trading_days", "is_trading_day", "previous_trading_day", "next_trading_day",
    "third_friday", "is_monthly_expiration", "bs_price_vec", "bs_vega_vec", "bs_delta_vec", "implied_vol_vec",
    "bs_price", "bs_vega", "bs_delta", "implied_vol",
]
