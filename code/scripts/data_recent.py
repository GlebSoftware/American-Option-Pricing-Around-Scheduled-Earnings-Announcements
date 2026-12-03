r"""Collect recent (post-2025-04-22) option chains, earnings dates, volatility history and rates from DoltHub.

Implements the study of recent announcements by large firms with large past announcement moves and the ex-ante
forecasts (Section 8.10 and Appendix E of the paper).

Every API response is cached as JSON under data/raw/recent_api_cache/<db>/<sha256(db+sql)[:24]>.json, so a
rerun is free (no network call for a cached query) and the script is idempotent.  Requests are sequential with a
1 s pause and exponential backoff on errors.  Outputs are written only to the paper folder, under names with the
prefix ``recent_`` (plus tables/recent_universe.tex and figures/fig_recent_moves.pdf), never to data/raw/MANIFEST.json
or data/derived/* files written by other scripts.

Steps (flags; default = all, in this priority order):
  --universe-only  : seed list -> data/raw/recent_universe.csv (calendar presence, chain presence on 2026-10-09)
  --upcoming-only  : ex-ante snapshot chains for announcements 2026-10-13..2026-11-30 -> recent_upcoming_chains.parquet
  --events         : pre/post chains for announcements 2025-05-01..2026-10-10 -> recent_chains.parquet
  --volhist        : volatility_history 2025-04-01..latest for the universe -> recent_volhist.parquet
  --ohlcv          : (optional, slow) stocks.ohlcv closes around the events -> recent_ohlcv.parquet
  --summary        : local derived summary -> data/derived/recent_events.parquet, tables/recent_universe.tex,
                     figures/fig_recent_moves.pdf, output/recent_data_summary.json, output/recent_data_notes.md
  --manifest       : data/raw/MANIFEST_recent.json
  --deadline ISO   : absolute UTC deadline (e.g. 2026-10-13T21:10:00Z); network-heavy loops stop politely after it.

Usage:  python code/scripts/data_recent.py [flags]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import math
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "output"
TABLES = ROOT / "tables"
FIGS = ROOT / "figures"
CACHE = RAW / "recent_api_cache"


def ensure_dirs() -> None:
    """Create the output folders (called by main(); importing the module creates nothing)."""
    for _d in (RAW, DERIVED, OUT, TABLES, FIGS, CACHE):
        _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------------------------------
# Constants of the design
# --------------------------------------------------------------------------------------------------------------
SEED = ("TSLA NVDA AMD META NFLX AMZN GOOGL MSFT AAPL AVGO PLTR COIN MSTR SMCI ARM MU INTC UBER SHOP CRWD SNOW "
        "HOOD RIVN LULU DIS BA ORCL CRM ADBE PYPL ROKU DKNG AFRM CVNA SOFI MRNA ABNB NOW TTD SNAP").split()
PRIORITY = "TSLA NVDA META NFLX AMD AMZN GOOGL MSFT AAPL PLTR COIN MSTR AVGO".split()
EVENT_START, EVENT_END = "2025-05-01", "2026-10-10"          # recent-events window (announcement dates)
UPCOMING_START, UPCOMING_END = "2026-10-13", "2026-11-30"    # ex-ante window
UNIVERSE_PROBE_DATE = "2026-10-09"                           # chain-presence probe date for the universe rule
UPCOMING_SNAPSHOT_CANDIDATES = ("2026-10-12", "2026-10-09", "2026-10-08")
VOLHIST_START = "2025-04-01"
UPCOMING_VOLHIST_START = "2026-09-01"
RATES_START = "2025-04-01"
CALENDAR_START = "2025-05-01"
MAX_STEPS = 4                                                # snapshot probes per leg
R_FALLBACK = 0.04                                            # used only if no 1-month Treasury rate is available
TRADING_DAYS_PER_YEAR = 252

CHAIN_COLS = ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "vol", "delta", "gamma",
              "theta", "vega", "rho"]

F_UNIVERSE = RAW / "recent_universe.csv"
F_CALENDAR = RAW / "recent_earnings_calendar.csv"
F_UPCOMING = RAW / "recent_upcoming_chains.parquet"
F_UPCOMING_EVENTS = RAW / "recent_upcoming_events.csv"
F_UPCOMING_CAL = RAW / "recent_upcoming_calendar.csv"
F_CHAINS = RAW / "recent_chains.parquet"
F_EVENTS_INDEX = RAW / "recent_events_index.csv"
F_VOLHIST = RAW / "recent_volhist.parquet"
F_RATES = RAW / "recent_rates.parquet"
F_OHLCV = RAW / "recent_ohlcv.parquet"
F_MANIFEST = RAW / "MANIFEST_recent.json"
F_DERIVED = DERIVED / "recent_events.parquet"
F_TABLE = TABLES / "recent_universe.tex"
F_FIG = FIGS / "fig_recent_moves.pdf"
F_SUMMARY = OUT / "recent_data_summary.json"
F_NOTES = OUT / "recent_data_notes.md"
F_APILOG = OUT / "recent_api_calls.jsonl"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utcnow()}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------------------------
# DoltHub SQL API client with a JSON cache
# --------------------------------------------------------------------------------------------------------------
class Dolt:
    BASE = "https://www.dolthub.com/api/v1alpha1/post-no-preference/{db}/master?q={q}"

    def __init__(self, pause: float = 1.0, timeout: float = 80.0, deadline: dt.datetime | None = None,
                 hard_timeout: float = 95.0):
        self.pause = pause
        self.timeout = timeout          # socket timeout
        self.hard_timeout = hard_timeout  # wall-clock guard: a request is abandoned after this many seconds
        self.deadline = deadline
        self.n_calls = 0        # network calls made (including retries)
        self.n_cached = 0       # queries served from the cache
        self.n_failed = 0       # queries that failed after all retries
        self.t_network = 0.0    # seconds spent waiting on the network
        self.failures: list[dict] = []

    @staticmethod
    def cache_path(db: str, sql: str) -> Path:
        key = hashlib.sha256((db + "\n" + sql).encode("utf-8")).hexdigest()[:24]
        d = CACHE / db
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{key}.json"

    def past_deadline(self) -> bool:
        return self.deadline is not None and dt.datetime.now(dt.timezone.utc) >= self.deadline

    def _log(self, rec: dict) -> None:
        with open(F_APILOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _fetch(self, url: str) -> str:
        """GET in a daemon thread so that a request the server never finishes cannot stall the run
        (observed once: a connection held open for 37 minutes before a reset)."""
        result: dict = {}

        def run():
            try:
                req = urllib.request.Request(url, headers={"User-Agent":
                                                          "kousej-data-recent/0.1 (academic; sequential)"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    result["body"] = r.read().decode("utf-8")
            except BaseException as e:  # noqa: BLE001
                result["exc"] = e

        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(self.hard_timeout)
        if th.is_alive():
            raise TimeoutError(f"hard wall-clock timeout after {self.hard_timeout:.0f}s")
        if "exc" in result:
            raise result["exc"]
        return result["body"]

    def query(self, db: str, sql: str, max_tries: int = 4, accept_partial: bool = False,
              use_cache: bool = True) -> dict | None:
        """Return the cache entry {db, sql, retrieved_utc, elapsed_s, response, partial} or None on failure."""
        p = self.cache_path(db, sql)
        if use_cache and p.exists():
            with open(p, "r", encoding="utf-8") as f:
                entry = json.load(f)
            self.n_cached += 1
            return entry
        last_err = ""
        for attempt in range(max_tries):
            url = self.BASE.format(db=db, q=urllib.parse.quote(sql, safe=""))
            t0 = time.time()
            self.n_calls += 1
            try:
                body = self._fetch(url)
                el = time.time() - t0
                self.t_network += el
                resp = json.loads(body)
                status = resp.get("query_execution_status")
                rows = resp.get("rows", [])
                ok = status in ("Success", "RowLimit")
                partial = (not ok) and accept_partial and len(rows) > 0
                self._log({"t": utcnow(), "db": db, "sql": sql, "status": status, "rows": len(rows),
                           "elapsed_s": round(el, 2), "attempt": attempt + 1,
                           "msg": (resp.get("query_execution_message") or "")[:200]})
                if ok or partial:
                    entry = {"db": db, "sql": sql, "retrieved_utc": utcnow(), "elapsed_s": round(el, 3),
                             "partial": partial, "response": resp}
                    tmp = p.with_suffix(".tmp")
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(entry, f)
                    os.replace(tmp, p)
                    time.sleep(self.pause)
                    return entry
                last_err = f"status={status}: {resp.get('query_execution_message')}"
            except (urllib.error.URLError, socket.timeout, TimeoutError, http.client.HTTPException,
                    json.JSONDecodeError, ConnectionError) as e:
                el = time.time() - t0
                self.t_network += el
                last_err = f"{type(e).__name__}: {e}"
                self._log({"t": utcnow(), "db": db, "sql": sql, "status": "EXC", "elapsed_s": round(el, 2),
                           "attempt": attempt + 1, "msg": last_err[:200]})
            if attempt + 1 < max_tries:
                wait = min(2.0 ** (attempt + 1), 30.0)
                log(f"  retry {attempt + 1}/{max_tries} after {wait:.0f}s -- {last_err[:160]}")
                time.sleep(wait)
        self.n_failed += 1
        self.failures.append({"db": db, "sql": sql, "error": last_err[:300], "t": utcnow()})
        return None


def rows_to_frame(entry: dict) -> pd.DataFrame:
    """Convert a cached response to a typed DataFrame (decimal -> float, date -> datetime64, text -> str)."""
    resp = entry["response"]
    schema = resp.get("schema", [])
    rows = resp.get("rows", [])
    cols = [c["columnName"] for c in schema]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    for c in schema:
        name, typ = c["columnName"], (c.get("columnType") or "").lower()
        if name not in df.columns:
            continue
        if typ.startswith(("decimal", "double", "float", "int", "bigint", "tinyint", "smallint")):
            df[name] = pd.to_numeric(df[name], errors="coerce").astype("float64")
        elif typ.startswith(("date", "datetime", "timestamp")):
            df[name] = pd.to_datetime(df[name], errors="coerce")
        else:
            df[name] = df[name].astype("string")
    return df


def sql_in(symbols) -> str:
    return "(" + ",".join("'" + s.replace("'", "''") + "'" for s in symbols) + ")"


# --------------------------------------------------------------------------------------------------------------
# NYSE trading-day calendar (pandas holiday rules)
# --------------------------------------------------------------------------------------------------------------
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)


class NYSECalendar(AbstractHolidayCalendar):
    """NYSE full-day closures: New Year's Day (Sunday -> Monday; a Saturday Jan 1 is not observed), MLK Day,
    Washington's Birthday, Good Friday, Memorial Day, Juneteenth (observed), Independence Day (observed), Labor
    Day, Thanksgiving, Christmas (observed), plus ad hoc closures listed in NYSE_ADHOC_CLOSURES."""
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


NYSE_ADHOC_CLOSURES = ["2025-01-09"]  # National Day of Mourning (President Carter)


def nyse_trading_days(start="2019-01-01", end="2027-12-31") -> pd.DatetimeIndex:
    hol = NYSECalendar().holidays(pd.Timestamp(start), pd.Timestamp(end))
    hol = hol.union(pd.DatetimeIndex(pd.to_datetime(NYSE_ADHOC_CLOSURES)))
    return pd.bdate_range(start, end, freq="C", holidays=list(hol))


TD = nyse_trading_days()
TD_SET = set(TD)


def prev_td(d: pd.Timestamp, inclusive: bool) -> pd.Timestamp:
    """Last trading day <= d (inclusive) or < d."""
    pos = TD.searchsorted(d, side="right" if inclusive else "left") - 1
    return TD[pos]


def next_td(d: pd.Timestamp, inclusive: bool) -> pd.Timestamp:
    """First trading day >= d (inclusive) or > d."""
    pos = TD.searchsorted(d, side="left" if inclusive else "right")
    return TD[pos]


def shift_td(d: pd.Timestamp, k: int) -> pd.Timestamp:
    """d must be a trading day; move k trading days (k may be negative)."""
    pos = TD.searchsorted(d, side="left")
    return TD[pos + k]


def trading_days_between(d0: pd.Timestamp, d1: pd.Timestamp) -> int:
    """Number of trading days in (d0, d1]."""
    return int(TD.searchsorted(d1, side="right") - TD.searchsorted(d0, side="right"))


# --------------------------------------------------------------------------------------------------------------
# Query helpers
# --------------------------------------------------------------------------------------------------------------
def fetch_chain(api: Dolt, symbol: str, date: str, max_tries: int = 4) -> tuple[pd.DataFrame, str | None]:
    """Full option_chain for one (symbol, date), paginated.  Returns (frame, retrieved_utc or None on failure).
    An empty frame with a retrieved_utc means the snapshot date does not exist for the symbol."""
    frames, offset, retrieved = [], 0, None
    while True:
        sql = (f"SELECT * FROM option_chain WHERE act_symbol='{symbol}' AND date='{date}' "
               f"ORDER BY expiration, strike, call_put LIMIT 1000 OFFSET {offset}")
        entry = api.query("options", sql, max_tries=max_tries)
        if entry is None:
            return pd.DataFrame(columns=CHAIN_COLS), None
        retrieved = retrieved or entry["retrieved_utc"]
        df = rows_to_frame(entry)
        frames.append(df)
        if len(df) < 1000:
            break
        offset += 1000
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CHAIN_COLS)
    return out, retrieved


def fetch_chain_dates(api: Dolt, symbol: str, dates: list[str]) -> tuple[dict[str, pd.DataFrame], str | None]:
    """Full option_chain for one symbol on several dates in ONE paginated query (halves the call count when both
    legs of an event exist).  Returns ({date: frame}, retrieved_utc or None on failure); missing dates map to
    empty frames."""
    frames, offset, retrieved = [], 0, None
    while True:
        sql = (f"SELECT * FROM option_chain WHERE act_symbol='{symbol}' AND date IN {sql_in(dates)} "
               f"ORDER BY date, expiration, strike, call_put LIMIT 1000 OFFSET {offset}")
        entry = api.query("options", sql)
        if entry is None:
            return {}, None
        retrieved = retrieved or entry["retrieved_utc"]
        df = rows_to_frame(entry)
        frames.append(df)
        if len(df) < 1000:
            break
        offset += 1000
    allf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CHAIN_COLS)
    out = {}
    for d in dates:
        sub = allf[allf["date"] == pd.Timestamp(d)] if len(allf) else allf
        out[d] = sub.reset_index(drop=True)
    return out, retrieved


def fetch_calendar(api: Dolt, symbols, start: str) -> pd.DataFrame | None:
    """earnings_calendar rows for the symbols since `start` (paginated; the whole seed list fits in one page)."""
    frames, offset = [], 0
    while True:
        sql = (f"SELECT act_symbol, date, `when` FROM earnings_calendar WHERE act_symbol IN {sql_in(symbols)} "
               f"AND date >= '{start}' ORDER BY act_symbol, date LIMIT 1000 OFFSET {offset}")
        entry = api.query("earnings", sql)
        if entry is None:
            return None
        df = rows_to_frame(entry)
        frames.append(df)
        if len(df) < 1000:
            break
        offset += 1000
    cal = pd.concat(frames, ignore_index=True)
    cal["when"] = cal["when"].astype("object").where(cal["when"].notna(), None)
    return cal


def fetch_volhist(api: Dolt, symbol: str, start: str) -> pd.DataFrame | None:
    frames, offset = [], 0
    while True:
        sql = (f"SELECT * FROM volatility_history WHERE act_symbol='{symbol}' AND date >= '{start}' "
               f"ORDER BY date LIMIT 1000 OFFSET {offset}")
        entry = api.query("options", sql)
        if entry is None:
            return None
        df = rows_to_frame(entry)
        df["retrieved_utc"] = entry["retrieved_utc"]
        frames.append(df)
        if len(df) < 1000:
            break
        offset += 1000
    return pd.concat(frames, ignore_index=True)


def fetch_rates(api: Dolt, start: str) -> pd.DataFrame | None:
    frames, offset = [], 0
    while True:
        sql = f"SELECT * FROM us_treasury WHERE date >= '{start}' ORDER BY date LIMIT 1000 OFFSET {offset}"
        entry = api.query("rates", sql)
        if entry is None:
            return None
        df = rows_to_frame(entry)
        df["retrieved_utc"] = entry["retrieved_utc"]
        frames.append(df)
        if len(df) < 1000:
            break
        offset += 1000
    return pd.concat(frames, ignore_index=True)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, path)


def read_parquet_or_empty(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def load_universe() -> list[str]:
    if not F_UNIVERSE.exists():
        raise SystemExit("run --universe-only first (data/raw/recent_universe.csv missing)")
    u = pd.read_csv(F_UNIVERSE)
    return list(u.loc[u["in_universe"] == 1, "symbol"])


def ordered(symbols) -> list[str]:
    s = set(symbols)
    return [x for x in PRIORITY if x in s] + [x for x in SEED if x in s and x not in PRIORITY]


def load_calendar() -> pd.DataFrame:
    cal = pd.read_csv(F_CALENDAR, parse_dates=["date"])
    cal["when"] = cal["when"].astype("object").where(cal["when"].notna(), None)
    return cal


# --------------------------------------------------------------------------------------------------------------
# Step 1: universe
# --------------------------------------------------------------------------------------------------------------
def step_universe(api: Dolt) -> list[str]:
    log("STEP 1: universe")
    cal = fetch_calendar(api, SEED, CALENDAR_START)
    if cal is None:
        raise SystemExit("earnings_calendar query failed")
    cal.to_csv(F_CALENDAR, index=False)
    n_events = cal.groupby("act_symbol").size()

    # Chain presence on the probe date: try one grouped query for all seed symbols; fall back to per-symbol probes.
    counts: dict[str, int] = {}
    sql = (f"SELECT act_symbol, COUNT(*) AS n FROM option_chain WHERE date='{UNIVERSE_PROBE_DATE}' "
           f"AND act_symbol IN {sql_in(SEED)} GROUP BY act_symbol ORDER BY act_symbol")
    entry = api.query("options", sql, max_tries=1)
    if entry is not None:
        df = rows_to_frame(entry)
        counts = {s: int(n) for s, n in zip(df["act_symbol"], df["n"])}
        for s in SEED:
            counts.setdefault(s, 0)
        log(f"  grouped chain-presence probe succeeded in {entry['elapsed_s']} s")
    else:
        log("  grouped probe failed; probing one symbol at a time")
        for s in SEED:
            e = api.query("options", f"SELECT act_symbol, date FROM option_chain WHERE act_symbol='{s}' "
                                     f"AND date='{UNIVERSE_PROBE_DATE}' LIMIT 1")
            counts[s] = -1 if e is None else len(e["response"].get("rows", []))
    rows = []
    for s in SEED:
        ne = int(n_events.get(s, 0))
        rows.append({"symbol": s, "in_calendar": int(ne > 0), "has_chain_2026_10_09": int(counts.get(s, 0) > 0),
                     "n_events_since_2025_05": ne, "n_quotes_2026_10_09": counts.get(s, 0),
                     "in_universe": int(ne > 0 and counts.get(s, 0) > 0)})
    u = pd.DataFrame(rows)
    u.to_csv(F_UNIVERSE, index=False)
    final = list(u.loc[u["in_universe"] == 1, "symbol"])
    log(f"  universe: {len(final)}/{len(SEED)} symbols pass; dropped: {sorted(set(SEED) - set(final))}")
    return final


# --------------------------------------------------------------------------------------------------------------
# Step 2: ex-ante snapshot for upcoming announcements
# --------------------------------------------------------------------------------------------------------------
def step_upcoming(api: Dolt) -> None:
    log("STEP 2: ex-ante snapshot chains for upcoming announcements")
    universe = load_universe()
    cal = load_calendar()
    up = cal[(cal["act_symbol"].isin(universe)) & (cal["date"] >= UPCOMING_START) & (cal["date"] <= UPCOMING_END)]
    up = up.sort_values(["act_symbol", "date"])
    up_out = up.rename(columns={"act_symbol": "symbol", "date": "event_date", "when": "event_when"})
    up_out.to_csv(F_UPCOMING_CAL, index=False)
    first = up.groupby("act_symbol").first().reset_index()  # one snapshot per symbol, labeled with its next event
    existing = read_parquet_or_empty(F_UPCOMING)
    done = set(existing["act_symbol"].unique()) if existing is not None and len(existing) else set()
    frames = [existing] if existing is not None and len(existing) else []
    ev_rows = []
    if F_UPCOMING_EVENTS.exists():
        ev_rows = pd.read_csv(F_UPCOMING_EVENTS).to_dict("records")
        ev_rows = [r for r in ev_rows if r["symbol"] in done]
    for s in ordered(first["act_symbol"]):
        if s in done:
            continue
        if api.past_deadline():
            log("  deadline reached; stopping the upcoming loop")
            break
        r = first[first["act_symbol"] == s].iloc[0]
        e_date = r["date"].strftime("%Y-%m-%d")
        e_when = r["when"] if isinstance(r["when"], str) else None
        snap, df, retrieved = None, None, None
        for cand in UPCOMING_SNAPSHOT_CANDIDATES:
            df, retrieved = fetch_chain(api, s, cand)
            if retrieved is None:
                log(f"  {s}: query failed at {cand}")
                continue
            if len(df):
                snap = cand
                break
        n_extra = int((up["act_symbol"] == s).sum()) - 1
        if snap is None:
            log(f"  {s}: no snapshot found among {UPCOMING_SNAPSHOT_CANDIDATES}")
            ev_rows.append({"symbol": s, "event_date": e_date, "event_when": e_when, "snapshot_date": None,
                            "n_quotes": 0, "n_expirations": 0, "extra_events_in_window": n_extra})
            pd.DataFrame(ev_rows).to_csv(F_UPCOMING_EVENTS, index=False)
            continue
        df = df.copy()
        df["snapshot_date"] = pd.Timestamp(snap)
        df["event_date"] = pd.Timestamp(e_date)
        df["event_when"] = pd.Series([e_when] * len(df), dtype="string")
        df["retrieved_utc"] = retrieved
        frames.append(df)
        done.add(s)
        ev_rows.append({"symbol": s, "event_date": e_date, "event_when": e_when, "snapshot_date": snap,
                        "n_quotes": len(df), "n_expirations": int(df["expiration"].nunique()),
                        "extra_events_in_window": n_extra})
        write_parquet(pd.concat(frames, ignore_index=True), F_UPCOMING)
        pd.DataFrame(ev_rows).to_csv(F_UPCOMING_EVENTS, index=False)
        log(f"  {s}: event {e_date} ({e_when}); snapshot {snap}; {len(df)} quotes, "
            f"{df['expiration'].nunique()} expirations")
    # volatility_history for the upcoming symbols, 2026-09-01..latest (time-boxed; step 4 widens the range later)
    step_volhist(api, symbols=ordered(first["act_symbol"]), label="upcoming symbols", start=UPCOMING_VOLHIST_START,
                 budget_s=360)


# --------------------------------------------------------------------------------------------------------------
# Step 3: recent events, pre/post chains
# --------------------------------------------------------------------------------------------------------------
def event_candidates(E: pd.Timestamp, when: str | None) -> tuple[list[pd.Timestamp], list[pd.Timestamp], str]:
    """Snapshot candidates for the pre and post legs.  AMC/NULL: jump between close(E) and open(E+1);
    BMO: between close(E-1) and open(E)."""
    if when == "Before market open":
        pre0 = prev_td(E, inclusive=False)
        post0 = next_td(E, inclusive=True)
    else:
        pre0 = prev_td(E, inclusive=True)
        post0 = next_td(E, inclusive=False)
    pre = [shift_td(pre0, -k) for k in range(MAX_STEPS)]
    post = [shift_td(post0, +k) for k in range(MAX_STEPS)]
    kind = "BMO" if when == "Before market open" else ("AMC" if when == "After market close" else "AMC_assumed")
    return pre, post, kind


def step_events(api: Dolt) -> None:
    log("STEP 3: recent events (pre/post chains)")
    universe = load_universe()
    cal = load_calendar()
    ev = cal[(cal["act_symbol"].isin(universe)) & (cal["date"] >= EVENT_START) & (cal["date"] <= EVENT_END)].copy()
    other_when = ev[~ev["when"].isin(["After market close", "Before market open"]) & ev["when"].notna()]
    if len(other_when):
        log(f"  dropping {len(other_when)} events with unexpected `when` values: "
            f"{sorted(other_when['when'].unique())}")
    ev = ev[ev["when"].isin(["After market close", "Before market open"]) | ev["when"].isna()]
    ev = ev.drop_duplicates(["act_symbol", "date"])
    latest_snapshot = pd.Timestamp(UPCOMING_SNAPSHOT_CANDIDATES[0])

    existing = read_parquet_or_empty(F_CHAINS)
    frames = [existing] if existing is not None and len(existing) else []
    index_rows = pd.read_csv(F_EVENTS_INDEX).to_dict("records") if F_EVENTS_INDEX.exists() else []
    done = {(r["symbol"], r["event_date"]) for r in index_rows if r.get("status") in ("ok", "no_snapshot")}

    order = ordered(ev["act_symbol"].unique())
    ev["ord"] = ev["act_symbol"].map({s: i for i, s in enumerate(order)})
    ev = ev.sort_values(["ord", "date"])
    n_total = len(ev)
    for i, (_, r) in enumerate(ev.iterrows(), 1):
        s, E, when = r["act_symbol"], pd.Timestamp(r["date"]), r["when"]
        key = (s, E.strftime("%Y-%m-%d"))
        if key in done:
            continue
        if api.past_deadline():
            log(f"  deadline reached before event {i}/{n_total} ({s} {key[1]}); stopping")
            break
        pre_c, post_c, kind = event_candidates(E, when)
        legs = {}
        probes = {"pre": [], "post": []}
        failed = False
        start_idx = {"pre": 0, "post": 0}
        # First candidates of both legs in ONE query (when the post candidate is not beyond the latest snapshot).
        if post_c[0] <= latest_snapshot:
            d0, d1 = pre_c[0].strftime("%Y-%m-%d"), post_c[0].strftime("%Y-%m-%d")
            got, retrieved = fetch_chain_dates(api, s, [d0, d1])
            if retrieved is None:
                probes["pre"].append(d0 + ":FAIL")
                failed = True
            else:
                for leg, d, cand in (("pre", d0, pre_c[0]), ("post", d1, post_c[0])):
                    df = got[d]
                    probes[leg].append(d + f":{len(df)}")
                    if len(df):
                        legs[leg] = (cand, df, retrieved)
                start_idx = {"pre": 1, "post": 1}
        # Remaining candidates one (symbol, date) query at a time.
        if not failed:
            for leg, cands in (("pre", pre_c), ("post", post_c)):
                if leg in legs:
                    continue
                for cand in cands[start_idx[leg]:]:
                    if leg == "post" and cand > latest_snapshot:
                        probes[leg].append(cand.strftime("%Y-%m-%d") + ":beyond_latest")
                        break
                    df, retrieved = fetch_chain(api, s, cand.strftime("%Y-%m-%d"))
                    if retrieved is None:
                        probes[leg].append(cand.strftime("%Y-%m-%d") + ":FAIL")
                        failed = True
                        break
                    probes[leg].append(cand.strftime("%Y-%m-%d") + f":{len(df)}")
                    if len(df):
                        legs[leg] = (cand, df, retrieved)
                        break
                if failed:
                    break
        rec = {"symbol": s, "event_date": key[1], "event_when": when, "when_kind": kind,
               "d_pre": legs["pre"][0].strftime("%Y-%m-%d") if "pre" in legs else None,
               "d_post": legs["post"][0].strftime("%Y-%m-%d") if "post" in legs else None,
               "n_pre": len(legs["pre"][1]) if "pre" in legs else 0,
               "n_post": len(legs["post"][1]) if "post" in legs else 0,
               "probes_pre": ";".join(probes["pre"]), "probes_post": ";".join(probes["post"]),
               "status": "api_failure" if failed else ("ok" if ("pre" in legs and "post" in legs) else "no_snapshot"),
               "retrieved_utc": utcnow()}
        for leg in ("pre", "post"):
            if leg in legs:
                cand, df, retrieved = legs[leg]
                df = df.copy()
                df["event_date"] = E
                df["event_when"] = pd.Series([when] * len(df), dtype="string")
                df["leg"] = leg
                df["retrieved_utc"] = retrieved
                frames.append(df)
        index_rows = [x for x in index_rows if not (x["symbol"] == s and x["event_date"] == key[1])] + [rec]
        if frames:
            write_parquet(pd.concat(frames, ignore_index=True), F_CHAINS)
        pd.DataFrame(index_rows).to_csv(F_EVENTS_INDEX, index=False)
        log(f"  [{i}/{n_total}] {s} E={key[1]} {kind}: pre={rec['d_pre']} ({rec['n_pre']}) "
            f"post={rec['d_post']} ({rec['n_post']}) status={rec['status']}  "
            f"[calls={api.n_calls} cached={api.n_cached} failed={api.n_failed}]")


# --------------------------------------------------------------------------------------------------------------
# Step 4: volatility history (and rates)
# --------------------------------------------------------------------------------------------------------------
def step_volhist(api: Dolt, symbols=None, label="universe", start: str = VOLHIST_START,
                 budget_s: float | None = None) -> None:
    """volatility_history from `start` for the symbols.  A symbol counts as done for this range when the stored
    rows begin within 10 days of `start`; a wider range replaces a narrower one."""
    log(f"STEP 4: volatility_history for {label} from {start}")
    symbols = ordered(symbols if symbols is not None else load_universe())
    existing = read_parquet_or_empty(F_VOLHIST)
    if existing is not None and len(existing):
        mins = existing.groupby("act_symbol")["date"].min()
        done = set(mins[mins <= pd.Timestamp(start) + pd.Timedelta(days=10)].index)
    else:
        existing, done = None, set()
    t_start = time.time()
    for s in symbols:
        if s in done:
            continue
        if api.past_deadline() or (budget_s is not None and time.time() - t_start > budget_s):
            log("  deadline/budget reached; stopping the volhist loop")
            break
        t0 = time.time()
        df = fetch_volhist(api, s, start)
        if df is None:
            log(f"  {s}: volatility_history query failed")
            continue
        if existing is not None and len(existing):
            existing = existing[existing["act_symbol"] != s]
            existing = pd.concat([existing, df], ignore_index=True)
        else:
            existing = df
        done.add(s)
        write_parquet(existing, F_VOLHIST)
        log(f"  {s}: {len(df)} rows ({df['date'].min().date()}..{df['date'].max().date()}) in {time.time() - t0:.1f}s")
    if not F_RATES.exists():
        rates = fetch_rates(api, RATES_START)
        if rates is not None:
            write_parquet(rates, F_RATES)
            log(f"  rates.us_treasury: {len(rates)} rows ({rates['date'].min().date()}..{rates['date'].max().date()})")


# --------------------------------------------------------------------------------------------------------------
# Step 5: OHLCV (optional)
# --------------------------------------------------------------------------------------------------------------
def step_ohlcv(api: Dolt) -> None:
    log("STEP 5: OHLCV closes around the events (optional, slow)")
    if not F_EVENTS_INDEX.exists():
        log("  no events index; skipping")
        return
    idx = pd.read_csv(F_EVENTS_INDEX)
    idx = idx[idx["status"] == "ok"]
    existing = read_parquet_or_empty(F_OHLCV)
    frames = [existing] if existing is not None and len(existing) else []

    def have(sym: str, d: str) -> bool:
        if not frames:
            return False
        allf = pd.concat(frames, ignore_index=True)
        return bool(((allf["act_symbol"] == sym) & (allf["date"] == pd.Timestamp(d))).any())

    # stocks.ohlcv is slow when filtered by symbol over a date range (a per-symbol range query hit the ~55 s server
    # deadline and came back partial), but a single-date filter with an act_symbol IN (...) list is fast (PLAN.md).
    # The events share far fewer distinct dates than (symbol, date) pairs, so query one date at a time.
    needs: dict[str, set] = {}
    for _, r in idx.iterrows():
        for d in (r["d_pre"], r["event_date"], r["d_post"]):
            needs.setdefault(d, set()).add(r["symbol"])
    # order: the priority symbols' dates first, then the rest, so that the most useful rows arrive first
    def rank(sym: str) -> int:
        return PRIORITY.index(sym) if sym in PRIORITY else 100 + (SEED.index(sym) if sym in SEED else 999)

    first_sym = {d: min(rank(s) for s in syms) for d, syms in needs.items()}
    for d in sorted(needs, key=lambda x: (first_sym[x], x)):
        if api.past_deadline():
            log("  deadline reached; stopping the OHLCV loop")
            break
        syms = sorted(s for s in needs[d] if not have(s, d))
        if not syms:
            continue
        sql = (f"SELECT date, act_symbol, open, high, low, close, volume FROM ohlcv WHERE date='{d}' "
               f"AND act_symbol IN {sql_in(syms)} ORDER BY act_symbol LIMIT 100")
        entry = api.query("stocks", sql, max_tries=1, accept_partial=True)
        if entry is None:
            log(f"  {d}: OHLCV date query failed ({len(syms)} symbols)")
            continue
        df = rows_to_frame(entry)
        df["partial"] = bool(entry.get("partial", False))
        df["retrieved_utc"] = entry["retrieved_utc"]
        frames.append(df)
        write_parquet(pd.concat(frames, ignore_index=True).drop_duplicates(["act_symbol", "date"]), F_OHLCV)
        log(f"  {d}: {len(df)}/{len(syms)} OHLCV rows ({entry['elapsed_s']} s, partial={bool(entry.get('partial', False))})")


# --------------------------------------------------------------------------------------------------------------
# Step 6: derived summary (local only)
# --------------------------------------------------------------------------------------------------------------
def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_price(S: float, K: float, T: float, r: float, sigma: float, kind: str) -> float:
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if kind == "Call" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "Call":
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def implied_vol(price: float, S: float, K: float, T: float, r: float, kind: str) -> float:
    """Black-Scholes implied volatility by bisection on [1e-4, 5]; NaN if the price is outside no-arbitrage bounds."""
    if not (price > 0) or T <= 0 or S <= 0 or K <= 0:
        return float("nan")
    lo_price = bs_price(S, K, T, r, 1e-4, kind)
    hi_price = bs_price(S, K, T, r, 5.0, kind)
    if price <= lo_price or price >= hi_price:
        return float("nan")
    lo, hi = 1e-4, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, r, mid, kind) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-7:
            break
    return 0.5 * (lo + hi)


def rate_on(rates: pd.DataFrame | None, d: pd.Timestamp) -> tuple[float, str]:
    """1-month Treasury CMT (decimal) on the last available date <= d; fallback R_FALLBACK."""
    if rates is None or not len(rates):
        return R_FALLBACK, "fallback_4pct"
    sub = rates[(rates["date"] <= d) & rates["1_month"].notna()]
    if not len(sub):
        return R_FALLBACK, "fallback_4pct"
    return float(sub.iloc[-1]["1_month"]) / 100.0, "us_treasury_1m"


def _mid_pivot(chain: pd.DataFrame, expiration: pd.Timestamp) -> pd.DataFrame | None:
    sub = chain[(chain["expiration"] == expiration) & (chain["bid"] > 0) & (chain["ask"] >= chain["bid"])].copy()
    if not len(sub):
        return None
    sub["mid"] = 0.5 * (sub["bid"] + sub["ask"])
    piv = sub.pivot_table(index="strike", columns="call_put", values="mid", aggfunc="first")
    if "Call" not in piv.columns or "Put" not in piv.columns:
        return None
    piv = piv.dropna()
    return piv if len(piv) else None


def parity_spot(chain: pd.DataFrame, expiration: pd.Timestamp, T: float, r: float, n_pairs: int = 3):
    """Parity-implied spot from the ATM call/put pairs of one expiration: S = C - P + K e^{-rT} (q = 0), median
    over the n_pairs strikes nearest the strike where |C - P| is smallest.  Returns (spot, n_pairs_used, strikes)."""
    piv = _mid_pivot(chain, expiration)
    if piv is None or len(piv) < 2:
        return float("nan"), 0, []
    k0 = (piv["Call"] - piv["Put"]).abs().idxmin()
    order = (piv.index.to_series() - k0).abs().sort_values().index[:n_pairs]
    sel = piv.loc[order]
    spots = sel["Call"].values - sel["Put"].values + np.asarray(order, dtype=float) * math.exp(-r * T)
    return float(np.median(spots)), int(len(sel)), [float(k) for k in order]


def atm_quotes(chain: pd.DataFrame, expiration: pd.Timestamp, S: float):
    """Mids of the call and put at the strike nearest S for one expiration (None if either side is missing)."""
    piv = _mid_pivot(chain, expiration)
    if piv is None:
        return None
    k = piv.index[int(np.argmin(np.abs(piv.index.values.astype(float) - S)))]
    return float(k), float(piv.loc[k, "Call"]), float(piv.loc[k, "Put"])


def analyze_leg(chain: pd.DataFrame, d: pd.Timestamp, rates, min_dte_td: int = 1) -> dict:
    """Nearest expiration with at least min_dte_td trading days left at d; parity spot; ATM IV; straddle."""
    exps = sorted(pd.Timestamp(e) for e in chain["expiration"].unique()
                  if trading_days_between(d, pd.Timestamp(e)) >= min_dte_td)
    r, r_src = rate_on(rates, d)
    out = {"n_quotes": int(len(chain)), "n_expirations": int(chain["expiration"].nunique()), "r": r, "r_source": r_src,
           "nearest_exp": pd.NaT, "dte_cal": np.nan, "dte_td": np.nan, "spot": float("nan"), "spot_pairs": 0,
           "atm_strike": float("nan"), "atm_call_mid": float("nan"), "atm_put_mid": float("nan"),
           "atm_iv_call": float("nan"), "atm_iv_put": float("nan"), "atm_iv": float("nan"),
           "straddle_mid": float("nan")}
    if not exps:
        return out
    exp = exps[0]
    dte_td = trading_days_between(d, exp)
    T = dte_td / TRADING_DAYS_PER_YEAR
    S, npairs, _ = parity_spot(chain, exp, T, r)
    out.update({"nearest_exp": exp, "dte_cal": int((exp - d).days), "dte_td": int(dte_td), "spot": S,
                "spot_pairs": npairs})
    if not (S > 0):
        return out
    q = atm_quotes(chain, exp, S)
    if q is None:
        return out
    k, c, p = q
    ivc = implied_vol(c, S, k, T, r, "Call")
    ivp = implied_vol(p, S, k, T, r, "Put")
    ivs = [v for v in (ivc, ivp) if not math.isnan(v)]
    out.update({"atm_strike": k, "atm_call_mid": c, "atm_put_mid": p, "atm_iv_call": ivc, "atm_iv_put": ivp,
                "atm_iv": float(np.mean(ivs)) if ivs else float("nan"), "straddle_mid": c + p})
    return out


def iv_on_expiration(chain: pd.DataFrame, d: pd.Timestamp, exp: pd.Timestamp, S: float, r: float) -> float:
    T = trading_days_between(d, exp) / TRADING_DAYS_PER_YEAR
    q = atm_quotes(chain, exp, S)
    if q is None or T <= 0:
        return float("nan")
    k, c, p = q
    ivs = [v for v in (implied_vol(c, S, k, T, r, "Call"), implied_vol(p, S, k, T, r, "Put")) if not math.isnan(v)]
    return float(np.mean(ivs)) if ivs else float("nan")


def step_summary() -> None:
    log("STEP 6: derived summary")
    if not F_CHAINS.exists() or not F_EVENTS_INDEX.exists():
        log("  no chains yet; skipping summary")
        return
    chains = pd.read_parquet(F_CHAINS)
    idx = pd.read_csv(F_EVENTS_INDEX)
    rates = read_parquet_or_empty(F_RATES)
    universe = pd.read_csv(F_UNIVERSE)
    rows = []
    for _, r in idx.iterrows():
        E = pd.Timestamp(r["event_date"])
        rec = {"symbol": r["symbol"], "E": E, "when": r["event_when"] if isinstance(r["event_when"], str) else None,
               "when_kind": r["when_kind"], "status": r["status"],
               "d_pre": pd.Timestamp(r["d_pre"]) if isinstance(r["d_pre"], str) else pd.NaT,
               "d_post": pd.Timestamp(r["d_post"]) if isinstance(r["d_post"], str) else pd.NaT}
        if r["status"] != "ok":
            rows.append(rec)
            continue
        sub = chains[(chains["act_symbol"] == r["symbol"]) & (chains["event_date"] == E)]
        pre = sub[sub["leg"] == "pre"]
        post = sub[sub["leg"] == "post"]
        a_pre = analyze_leg(pre, rec["d_pre"], rates)
        a_post = analyze_leg(post, rec["d_post"], rates)
        # post-event ATM IV on the pre-event nearest expiration when it still has >= 1 trading day at d_post
        iv_post_same = float("nan")
        if pd.notna(a_pre["nearest_exp"]) and trading_days_between(rec["d_post"], a_pre["nearest_exp"]) >= 1 \
                and a_post["spot"] > 0:
            iv_post_same = iv_on_expiration(post, rec["d_post"], a_pre["nearest_exp"], a_post["spot"], a_post["r"])
        for leg, a in (("pre", a_pre), ("post", a_post)):
            for k2, v in a.items():
                rec[f"{k2}_{leg}"] = v
        rec["atm_iv_post_same_exp"] = iv_post_same
        rec["atm_iv_post_used"] = iv_post_same if not math.isnan(iv_post_same) else a_post["atm_iv"]
        rec["realized_log_move"] = (math.log(a_post["spot"] / a_pre["spot"])
                                    if a_pre["spot"] > 0 and a_post["spot"] > 0 else float("nan"))
        rec["straddle_implied_move"] = (a_pre["straddle_mid"] / a_pre["spot"]
                                        if a_pre["spot"] > 0 and a_pre["straddle_mid"] > 0 else float("nan"))
        cols = ["expiration", "strike", "call_put", "bid", "ask"]
        rec["same_snapshot_pre_post"] = bool(len(pre) == len(post) and len(pre) > 0 and
                                             pre[cols].reset_index(drop=True).equals(post[cols].reset_index(drop=True)))
        rows.append(rec)
    ev = pd.DataFrame(rows)
    ev["year"] = ev["E"].dt.year
    # Optional OHLCV cross-check of the parity-implied spots (closes on d_pre, E, d_post when available).
    ohlcv_stats = {"available": False}
    ohlcv = read_parquet_or_empty(F_OHLCV)
    if ohlcv is not None and len(ohlcv):
        px = ohlcv.drop_duplicates(["act_symbol", "date"]).set_index(["act_symbol", "date"])["close"]

        def close_at(sym, d):
            try:
                return float(px.loc[(sym, pd.Timestamp(d))]) if pd.notna(d) else float("nan")
            except KeyError:
                return float("nan")

        ev["close_pre"] = [close_at(s, d) for s, d in zip(ev["symbol"], ev["d_pre"])]
        ev["close_post"] = [close_at(s, d) for s, d in zip(ev["symbol"], ev["d_post"])]
        ev["close_E"] = [close_at(s, d) for s, d in zip(ev["symbol"], ev["E"])]
        with np.errstate(divide="ignore", invalid="ignore"):
            ev["realized_log_move_close"] = np.log(ev["close_post"] / ev["close_pre"])
            ev["parity_vs_close_pre"] = ev["spot_pre"] / ev["close_pre"] - 1.0 if "spot_pre" in ev else np.nan
        both = ev.dropna(subset=["parity_vs_close_pre"]) if "parity_vs_close_pre" in ev else ev.iloc[0:0]
        ohlcv_stats = {"available": True, "n_events_with_close_pre": int(len(both)),
                       "median_abs_parity_vs_close_pre": float(both["parity_vs_close_pre"].abs().median()) if len(both) else None,
                       "max_abs_parity_vs_close_pre": float(both["parity_vs_close_pre"].abs().max()) if len(both) else None,
                       "n_partial_responses": int(ohlcv["partial"].sum()) if "partial" in ohlcv else 0}
    ev.to_parquet(F_DERIVED, index=False)
    ok = ev[ev["status"] == "ok"].copy()
    ok["abs_realized"] = ok["realized_log_move"].abs()

    # ---- table ----
    g = ok.groupby("symbol")
    tab = pd.DataFrame({
        "n_events": g.size(),
        "med_straddle": g["straddle_implied_move"].median(),
        "med_abs_realized": g["abs_realized"].median(),
        "med_iv_pre": g["atm_iv_pre"].median(),
        "med_iv_post": g["atm_iv_post_used"].median(),
    })
    tab = tab.reindex([s for s in ordered(universe.loc[universe["in_universe"] == 1, "symbol"]) if s in tab.index])
    all_row = pd.Series({"n_events": len(ok), "med_straddle": ok["straddle_implied_move"].median(),
                         "med_abs_realized": ok["abs_realized"].median(), "med_iv_pre": ok["atm_iv_pre"].median(),
                         "med_iv_post": ok["atm_iv_post_used"].median()}, name="All")

    def fmt_pct(x):
        return "--" if pd.isna(x) else f"{100 * x:.1f}"

    def fmt_iv(x):
        return "--" if pd.isna(x) else f"{100 * x:.0f}"

    lines = [
        "% Written by code/scripts/data_recent.py -- do not edit by hand.",
        "\\begin{table}[tbp]",
        "\\centering",
        "\\caption{Recent announcements (" + EVENT_START + " to " + EVENT_END + ") with pre- and post-event chains: "
        "number of events, median straddle-implied move (ATM straddle mid of the nearest expiration at $d_{\\mathrm{pre}}$ "
        "divided by the parity-implied spot, \\%), median absolute realized log move between the parity-implied spots at "
        "$d_{\\mathrm{pre}}$ and $d_{\\mathrm{post}}$ (\\%), and median ATM implied volatility of the nearest expiration "
        "(about two weeks to expiry) at $d_{\\mathrm{pre}}$ and at $d_{\\mathrm{post}}$ (\\%, annualized, trading-day "
        "convention). The nearest expiration in the source rolls with the snapshot date, so the post-event figure is a "
        "constant-tenor quantity rather than the same contract.}",
        "\\label{tab:recent-universe}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Symbol & Events & Straddle move & $|$Realized$|$ & ATM IV pre & ATM IV post \\\\",
        "\\midrule",
    ]
    for s, r in tab.iterrows():
        lines.append(f"{s} & {int(r['n_events'])} & {fmt_pct(r['med_straddle'])} & {fmt_pct(r['med_abs_realized'])} & "
                     f"{fmt_iv(r['med_iv_pre'])} & {fmt_iv(r['med_iv_post'])} \\\\")
    lines += ["\\midrule",
              f"All & {int(all_row['n_events'])} & {fmt_pct(all_row['med_straddle'])} & "
              f"{fmt_pct(all_row['med_abs_realized'])} & {fmt_iv(all_row['med_iv_pre'])} & {fmt_iv(all_row['med_iv_post'])} \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    F_TABLE.write_text("\n".join(lines), encoding="utf-8")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "pdf.fonttype": 42})
    palette = {2025: "#0072B2", 2026: "#D55E00", 2024: "#009E73", 2027: "#CC79A7"}  # Okabe-Ito, fixed order
    markers = {2025: "o", 2026: "s", 2024: "^", 2027: "D"}
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    pts = ok.dropna(subset=["straddle_implied_move", "abs_realized"])
    lim = float(max(0.05, 1.05 * max(pts["straddle_implied_move"].max(), pts["abs_realized"].max()))) if len(pts) else 0.3
    ax.plot([0, lim], [0, lim], color="0.55", lw=0.8, ls="--", zorder=1, label="45$^\\circ$ line")
    for y in sorted(pts["year"].unique()):
        d = pts[pts["year"] == y]
        ax.scatter(d["straddle_implied_move"], d["abs_realized"], s=16, marker=markers.get(y, "o"),
                   facecolors="none", edgecolors=palette.get(y, "k"), linewidths=0.9, label=str(y), zorder=3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Straddle-implied move at $d_{\\mathrm{pre}}$")
    ax.set_ylabel("$|\\ln(S_{\\mathrm{post}}/S_{\\mathrm{pre}})|$")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(True, color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    # the legend below the axes, so that it covers no point
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, handletextpad=0.3,
              columnspacing=0.9)
    fig.tight_layout()
    fig.savefig(F_FIG, format="pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- summary JSON ----
    def clean(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, pd.Timestamp):
                out[k] = None if pd.isna(v) else v.strftime("%Y-%m-%d")
            elif isinstance(v, (np.floating, float)):
                out[k] = None if pd.isna(v) else float(v)
            elif isinstance(v, (np.integer,)):
                out[k] = int(v)
            else:
                out[k] = v
        return out

    by_symbol = {s: {**clean(r.to_dict()), "n_events": int(r["n_events"])} for s, r in tab.iterrows()}
    all_clean = {**clean(all_row.to_dict()), "n_events": int(all_row["n_events"])}
    summary = {
        "generated_utc": utcnow(),
        "event_window": [EVENT_START, EVENT_END],
        "n_events_index": int(len(ev)),
        "n_events_ok": int(len(ok)),
        "n_events_no_snapshot": int((ev["status"] == "no_snapshot").sum()),
        "n_events_api_failure": int((ev["status"] == "api_failure").sum()),
        "n_events_when_missing": int(ev["when"].isna().sum()),
        "n_same_snapshot_pre_post": int(ok["same_snapshot_pre_post"].sum()) if len(ok) else 0,
        "rate_source": ("DoltHub rates.us_treasury 1_month on the snapshot date (last available <= date)"
                        if rates is not None else f"constant r = {R_FALLBACK}"),
        "spot_method": "parity-implied spot, median over the 3 ATM call/put pairs of the nearest expiration with >= 1 "
                       "trading day to expiry, q = 0, American quotes treated as European for parity",
        "iv_method": "own Black-Scholes bisection on mids at the strike nearest the parity spot; mean of call and put IV; "
                     "T = trading days / 252",
        "table": {"All": all_clean, "by_symbol": by_symbol},
        "ohlcv_crosscheck": ohlcv_stats,
        "figure_points": int(len(pts)),
        "by_year": {int(y): {"n": int((ok["year"] == y).sum()),
                             "med_straddle": clean({"v": ok.loc[ok["year"] == y, "straddle_implied_move"].median()})["v"],
                             "med_abs_realized": clean({"v": ok.loc[ok["year"] == y, "abs_realized"].median()})["v"]}
                    for y in sorted(ok["year"].unique())} if len(ok) else {},
    }
    F_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_notes(ev, ok, idx, universe, rates, chains)
    log(f"  summary: {len(ok)} events ok of {len(ev)}; table {F_TABLE.name}; figure {F_FIG.name}")


def write_notes(ev, ok, idx, universe, rates, chains=None) -> None:
    lines = ["# Recent-data collection notes (data_recent.py)", "", f"Generated {utcnow()}.", ""]
    lines += ["## Source and cadence", "",
              "* DoltHub `post-no-preference/options` `option_chain` (live; the frozen parquet ends 2025-04-22). Snapshots "
              "are end-of-day quotes on trading days; weekends and holidays have no rows. The latest snapshot probed and "
              f"found is {UPCOMING_SNAPSHOT_CANDIDATES[0]} (2026-10-13 was probed and empty at run time).",
              "* Each (symbol, date) snapshot carries a handful of expirations (typically 4), so a full chain is 200-600 "
              "rows and almost always fits one 1,000-row page; pagination is still applied (ORDER BY expiration, strike, "
              "call_put LIMIT 1000 OFFSET k).",
              "* NYSE calendar: pandas holiday rules (New Year's, MLK, Washington's Birthday, Good Friday, Memorial Day, "
              "Juneteenth, Independence Day, Labor Day, Thanksgiving, Christmas, observed per NYSE) plus the ad hoc "
              f"closure(s) {NYSE_ADHOC_CLOSURES}.",
              "* Rates: `rates.us_treasury` 1-month CMT on the snapshot date "
              f"({'available, used as r' if rates is not None else 'NOT available; r = 4% used'}).",
              ""]
    if len(ev):
        n_when_missing = int(ev["when"].isna().sum())
        lines += ["## Events", "",
                  f"* Events in the index: {len(ev)}; both legs captured: {len(ok)}; no snapshot within {MAX_STEPS} "
                  f"trading-day probes: {int((ev['status'] == 'no_snapshot').sum())}; API failures: "
                  f"{int((ev['status'] == 'api_failure').sum())}.",
                  f"* Events with missing `when` (treated as after close and flagged `AMC_assumed`): {n_when_missing}.",
                  f"* Events whose pre and post chains are identical (holiday-duplicate snapshot suspicion): "
                  f"{int(ok['same_snapshot_pre_post'].sum()) if len(ok) else 0}.",
                  ""]
        stepped = idx[(idx["status"] == "ok") & (idx["probes_pre"].astype(str).str.contains(";") |
                                                 idx["probes_post"].astype(str).str.contains(";"))]
        if len(stepped):
            lines += ["* Events where the first candidate snapshot was missing and a later one was used:"]
            for _, r in stepped.iterrows():
                lines.append(f"  - {r['symbol']} {r['event_date']}: pre `{r['probes_pre']}`, post `{r['probes_post']}`")
            lines.append("")
        if len(ok):
            dte = ok["dte_cal_pre"].value_counts().sort_index()
            fri = ok.dropna(subset=["nearest_exp_pre"]).groupby("year")["nearest_exp_pre"].apply(
                lambda s: float((pd.to_datetime(s).dt.dayofweek == 4).mean()))
            lines += [f"* Calendar days from d_pre to the nearest expiration used: {dte.to_dict()}; share of nearest "
                      f"expirations falling on a Friday, by year: { {int(k): round(v, 2) for k, v in fri.items()} }. "
                      f"The nearest expiration in the source is always about two weeks out ({int(dte.index.min())}-"
                      f"{int(dte.index.max())} calendar days); in 2026 it is typically exactly 14 days after the snapshot "
                      "and rolls with it onto non-Friday weekdays, which is consistent with a vendor constant-tenor "
                      "series rather than a listed contract. Either way the event-week weekly is NOT in the data, so the "
                      "straddle-implied move contains about two weeks of diffusion on top of the announcement jump.",
                      f"* Events whose ATM call and put implied volatilities at d_pre differ by more than 5 points "
                      f"(parity tension from early-exercise premium, dividends, or stale quotes): "
                      f"{int(((ok['atm_iv_call_pre'] - ok['atm_iv_put_pre']).abs() > 0.05).sum())} of {len(ok)}; "
                      f"the reported ATM IV is the call/put average.",
                      f"* Events where the pre-event nearest expiration is absent (or unusable) at d_post, so the post "
                      f"ATM IV is taken from the nearest expiration at d_post instead: "
                      f"{int(ok['atm_iv_post_same_exp'].isna().sum())} of {len(ok)}.", ""]
            if "close_pre" in ok.columns:
                cc = ok.dropna(subset=["close_pre"])
                if len(cc):
                    dev = (cc["spot_pre"] / cc["close_pre"] - 1).abs()
                    lines += [f"* OHLCV cross-check: closes available for {len(cc)} of {len(ok)} events at d_pre; "
                              f"median |parity spot / close - 1| = {100 * dev.median():.2f}%, max = {100 * dev.max():.2f}%.", ""]
            bad = ok[ok["spot_pre"].isna() | ok["spot_post"].isna() | ok["atm_iv_pre"].isna() |
                     ok["atm_iv_post_used"].isna()]
            if len(bad):
                lines += [f"* Events with a missing parity spot or ATM IV on one leg: {len(bad)} "
                          f"({', '.join(bad['symbol'] + ' ' + bad['E'].dt.strftime('%Y-%m-%d'))}).", ""]
            gap = ok[(ok["d_post"] - ok["d_pre"]).dt.days > 4]
            if len(gap):
                lines += [f"* Events with more than 4 calendar days between d_pre and d_post: {len(gap)} "
                          f"({', '.join(gap['symbol'] + ' ' + gap['E'].dt.strftime('%Y-%m-%d'))}).", ""]
    if chains is not None and len(chains):
        wd = pd.to_datetime(chains["expiration"]).dt.day_name().value_counts()
        n_dup = int(chains.duplicated(["act_symbol", "date", "expiration", "strike", "call_put", "event_date", "leg"]).sum())
        per_snap = chains.groupby(["act_symbol", "date"]).size()
        n_exp = chains.groupby(["act_symbol", "date"])["expiration"].nunique()
        lines += ["## Chain structure", "",
                  f"* Quotes per (symbol, snapshot): median {int(per_snap.median())}, min {int(per_snap.min())}, "
                  f"max {int(per_snap.max())}; expirations per snapshot: {sorted(n_exp.unique().tolist())}.",
                  f"* Expiration weekdays (quote-weighted): {wd.to_dict()} -- non-Friday expirations exist, so the "
                  "nearest expiration is taken literally from the data rather than assumed to be a Friday.",
                  f"* Duplicate (symbol, date, expiration, strike, call_put) rows within an event leg: {n_dup}.",
                  f"* Rows with bid = 0: {int((chains['bid'] <= 0).sum())} of {len(chains)}; rows with ask < bid: "
                  f"{int((chains['ask'] < chains['bid']).sum())}.", ""]
    dropped = universe[universe["in_universe"] == 0]
    lines += ["## Universe", "",
              f"* Rule: a seed symbol is kept if it has >= 1 earnings_calendar event since {CALENDAR_START} and >= 1 "
              f"option_chain row on {UNIVERSE_PROBE_DATE}. Kept {int(universe['in_universe'].sum())} of {len(universe)}.",
              f"* Dropped: {', '.join(dropped['symbol']) if len(dropped) else 'none'}.",
              "* Ticker changes: none of the seed symbols changed ticker in the window as far as the calendar shows "
              "(SQ -> XYZ is not in the seed list).", ""]
    if F_UPCOMING_EVENTS.exists():
        upe = pd.read_csv(F_UPCOMING_EVENTS)
        lines += ["## Ex-ante snapshot", "",
                  f"* {int((upe['n_quotes'] > 0).sum())} symbols with a snapshot; snapshot dates used: "
                  f"{sorted(upe['snapshot_date'].dropna().unique().tolist())}; symbols with more than one event in the "
                  f"window: {', '.join(upe.loc[upe['extra_events_in_window'] > 0, 'symbol']) or 'none'}.", ""]
    F_NOTES.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------
# Step 7: manifest
# --------------------------------------------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def step_manifest(api: Dolt | None = None) -> None:
    log("STEP 7: manifest")
    files = {
        F_UNIVERSE: "Seed list with calendar presence (earnings_calendar since 2025-05-01) and option_chain presence on "
                    "2026-10-09; in_universe = both.",
        F_CALENDAR: "earnings.earnings_calendar(act_symbol, date, when) for the seed symbols, date >= 2025-05-01.",
        F_UPCOMING: "Full option_chain at the latest available snapshot (probe order 2026-10-12, 2026-10-09, 2026-10-08) "
                    "for universe symbols with an announcement 2026-10-13..2026-11-30; + snapshot_date, event_date, "
                    "event_when, retrieved_utc.",
        F_UPCOMING_EVENTS: "One row per upcoming symbol: next event, snapshot date used, quote and expiration counts.",
        F_UPCOMING_CAL: "All earnings_calendar events of universe symbols 2026-10-13..2026-11-30.",
        F_CHAINS: "Full option_chain at d_pre and d_post for every universe announcement 2025-05-01..2026-10-10; "
                  "+ event_date, event_when, leg, retrieved_utc.",
        F_EVENTS_INDEX: "One row per event: when kind, d_pre/d_post found, quote counts, probe trail, status.",
        F_VOLHIST: "options.volatility_history for universe symbols, date >= 2025-04-01 (daily hv_*, iv_*).",
        F_RATES: "rates.us_treasury (CMT curve) date >= 2025-04-01; 1_month used as r.",
        F_OHLCV: "stocks.ohlcv rows between d_pre and d_post (inclusive) per event; optional/partial.",
        F_APILOG: "Append-only log of every network call (UTC time, db, SQL, status, rows, elapsed).",
    }
    entries = []
    for p, desc in files.items():
        if not p.exists():
            continue
        rec = {"file": str(p.relative_to(ROOT)).replace("\\", "/"), "description": desc, "bytes": p.stat().st_size,
               "sha256": sha256_file(p), "modified_utc": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc)
               .strftime("%Y-%m-%dT%H:%M:%SZ")}
        try:
            if p.suffix == ".parquet":
                df = pd.read_parquet(p)
                rec["rows"] = int(len(df))
                rec["columns"] = list(map(str, df.columns))
                if "retrieved_utc" in df.columns and len(df):
                    rec["retrieved_utc_min"] = str(df["retrieved_utc"].min())
                    rec["retrieved_utc_max"] = str(df["retrieved_utc"].max())
                for c in ("date", "snapshot_date", "event_date"):
                    if c in df.columns and len(df):
                        rec[f"{c}_min"] = str(pd.to_datetime(df[c]).min().date())
                        rec[f"{c}_max"] = str(pd.to_datetime(df[c]).max().date())
            elif p.suffix == ".csv":
                df = pd.read_csv(p)
                rec["rows"] = int(len(df))
                rec["columns"] = list(map(str, df.columns))
            elif p.suffix == ".jsonl":
                with open(p, "r", encoding="utf-8") as f:
                    rec["rows"] = sum(1 for _ in f)
        except Exception as e:  # noqa: BLE001
            rec["read_error"] = f"{type(e).__name__}: {e}"
        entries.append(rec)
    cache_files = list(CACHE.rglob("*.json"))
    n_calls_logged = 0
    first_t, last_t = None, None
    if F_APILOG.exists():
        with open(F_APILOG, "r", encoding="utf-8") as f:
            for line in f:
                n_calls_logged += 1
                t = json.loads(line)["t"]
                first_t = t if first_t is None else min(first_t, t)
                last_t = t if last_t is None else max(last_t, t)
    manifest = {
        "generated_utc": utcnow(),
        "source": "DoltHub SQL API https://www.dolthub.com/api/v1alpha1/post-no-preference/<db>/master?q=<sql>, "
                  "db in {options, earnings, rates, stocks}, branch master",
        "script": "code/scripts/data_recent.py",
        "cache": {"dir": "data/raw/recent_api_cache", "n_responses": len(cache_files),
                  "bytes": int(sum(p.stat().st_size for p in cache_files))},
        "api_calls_logged": n_calls_logged, "first_call_utc": first_t, "last_call_utc": last_t,
        "files": entries,
    }
    if api is not None:
        manifest["this_run"] = {"network_calls": api.n_calls, "cached_queries": api.n_cached,
                                "failed_queries": api.n_failed, "network_seconds": round(api.t_network, 1),
                                "failures": api.failures}
    F_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"  manifest: {len(entries)} files")


# --------------------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe-only", action="store_true")
    ap.add_argument("--upcoming-only", action="store_true")
    ap.add_argument("--events", action="store_true")
    ap.add_argument("--volhist", action="store_true")
    ap.add_argument("--ohlcv", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--deadline", type=str, default=None, help="absolute UTC deadline, e.g. 2026-10-13T21:10:00Z")
    ap.add_argument("--pause", type=float, default=1.0)
    args = ap.parse_args(argv)
    ensure_dirs()
    deadline = None
    if args.deadline:
        deadline = dt.datetime.strptime(args.deadline, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    api = Dolt(pause=args.pause, deadline=deadline)
    any_flag = any([args.universe_only, args.upcoming_only, args.events, args.volhist, args.ohlcv, args.summary,
                    args.manifest])
    t0 = time.time()
    try:
        if args.universe_only or not any_flag:
            step_universe(api)
        if args.upcoming_only or not any_flag:
            step_upcoming(api)
        if args.events or not any_flag:
            step_events(api)
        if args.volhist or not any_flag:
            step_volhist(api)
        if args.ohlcv:
            step_ohlcv(api)
        if args.summary or not any_flag:
            step_summary()
        if args.manifest or not any_flag:
            step_manifest(api)
    finally:
        log(f"done in {(time.time() - t0) / 60:.1f} min; network calls {api.n_calls}, cached {api.n_cached}, "
            f"failed {api.n_failed}, network time {api.t_network / 60:.1f} min")
        if api.failures:
            log("failures:\n" + "\n".join(json.dumps(f) for f in api.failures))


if __name__ == "__main__":
    main()
