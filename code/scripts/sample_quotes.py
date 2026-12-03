"""sample_quotes.py -- the option-quote sample of the main study (announcements 2020-01-22 .. 2025-04-22).

Inputs (all produced by earlier scripts)
  data/derived/events.parquet              matched events (in_sample = primary sample, in_secondary = weekly sample)
  data/derived/sample_expirations.parquet  one row per (event, expiration); use == True and sample in
                                           {'primary', 'secondary'}; T_pre_trading, T_post_trading, q_pre, q_post, ...
  data/derived/snapshots.parquet           snapshot labels (the database `date` column) and effective trading dates
  data/derived/sample_calendar_clean.parquet  the cleaned calendar (first rows of the funnel)
  data/derived/parity_spot.parquet         parity-implied spot per (snapshot, symbol): settlement spot of the weeklies
  data/raw/ohlcv_subset.parquet            DoltHub closes of 60 symbols (settlement fallback)
  data/raw/splits.parquet                  split events (weekly payoff in pre-split units)
  the options database (duckdb, one key-table join per calendar year of the snapshot label)

Steps
  1. Verify that date_label_pre / date_label_post of every event are snapshot labels whose effective trading date is
     d_pre / d_post and that none of them is a redundant (holiday or weekend copy) snapshot.
  2. Pull every quote (calls and puts, all strikes) of each primary expiration at d_pre and at d_post, and of each
     secondary (earnings-week weekly) expiration at d_pre: a key table (label date, symbol, expiration, event, leg) is
     registered in duckdb and joined to the database once per calendar year of the label date (resumable chunks in
     data/derived/cache_sample_quotes/).  The vendor `vol` and `delta` columns are kept for a sanity comparison only.
  3. Per quote: mid, relative spread (ask - bid)/mid, European Black-Scholes implied volatility of the mid, the bid
     and the ask (vectorized bisection, kousej.data.implied_vol; S = parity spot of the snapshot, r = 1-month
     Treasury of that date, q from sample_expirations, T in trading years), BS delta and vega at the own IV,
     ln(K/S) and ln(K/F).
  4. Filters as boolean flags (nothing is dropped silently): bid > 0; ask > bid; relative spread <= 20% (core flag
     <= 10%); mid >= 0.20; mid strictly inside the European no-arbitrage bounds (IV computable; quotes at or below
     the European lower bound are recorded separately -- American puts can legitimately sit there); IV in (0.05, 3);
     0.15 <= |delta_BS| <= 0.85 at the own IV; at least 2 strikes per side (calls and puts) per (event, expiration)
     after the other filters.  keep = all flags.
  5. Link each pre-event quote to the same contract (expiration, strike, call/put) at d_post: post mid, bid, ask,
     IV (S_post, r_1m_post, q_post, T_post_trading), delta, the same flags evaluated at d_post.
  6. Weeklies: settlement spot on the expiration date (parity spot of that snapshot if it passes the 1% parity rule;
     else the snapshot one trading day earlier; else the DoltHub close; else the unvalidated parity spot of the
     expiration date, flagged; else NaN, flagged) and the payoff (pre-split units when a split falls in the option's
     life).
  7. Checks: three randomly drawn events re-derived from raw rows with an independent scalar implementation
     (kousej.bench: Brent implied volatility, closed-form Greeks, per-row filter logic); own IV against the vendor
     `vol` column; uniqueness of events and contracts; counts.

Outputs
  data/derived/sample_quotes.parquet    primary sample, one row per pre-event quote with linked post fields
  data/derived/sample_weekly.parquet    secondary sample, pre-event weekly quotes with settlement spot and payoff
  tables/sample_funnel.tex              events and quotes through each filter (development / holdout / all)
  tables/sample_summary.tex             by-year summary of the kept sample
  tables/sample_macros.tex              numbers quoted in running text (providecommand definitions)
  figures/fig_sample.pdf                events per quarter, kept quotes by moneyness and DTE, ln(K/S) distribution
  output/sample_summary.json            every number produced here
  output/sample_notes.md                plain-language description of every step and count
Run:  python code/scripts/sample_quotes.py [--max-minutes M] [--force-pull]
      --figure-only redraws figures/fig_sample.pdf from the written parquet files; --tables-only re-writes
      tables/sample_funnel.tex and tables/sample_summary.tex from output/sample_summary.json (nothing else)
No model pricing errors are computed here.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd, CODE_DIR  # noqa: E402

T0 = time.time()
LOG: list[str] = []

DEV_END = pd.Timestamp("2021-12-31")
SPREAD_MAX, SPREAD_CORE = 0.20, 0.10
MID_MIN = 0.20
DELTA_LO, DELTA_HI = 0.15, 0.85
IV_LO, IV_HI = 0.05, 3.0
MIN_STRIKES_PER_SIDE = 2
IV_BRACKET = (1e-4, 10.0)
SEED = 20261014
N_CHECK_EVENTS = 3
CACHE = kd.DATA_DERIVED / "cache_sample_quotes"
FLAG_ORDER = ["f_bid", "f_ask", "f_spread", "f_mid", "f_ivcomp", "f_ivrange", "f_delta", "f_strikes"]
FLAG_LABEL = {
    "f_bid": r"bid $>0$",
    "f_ask": r"ask $>$ bid",
    "f_spread": r"relative spread $\le 20\%$",
    "f_mid": r"mid $\ge \$0.20$",
    "f_ivcomp": r"mid inside European no-arbitrage bounds",
    "f_ivrange": r"implied volatility in $(0.05, 3)$",
    "f_delta": r"$0.15\le\abs{\Delta_{\mathrm{BS}}}\le 0.85$ at own IV",
    "f_strikes": r"$\ge 2$ strikes per side and expiration",
}


def log(s: str = "") -> None:
    print(s, flush=True)
    LOG.append(s)


def d10(x) -> str:
    return str(x)[:10]


def to_ns(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


# --------------------------------------------------------------------------------------
# plotting import (same fallback as data_tables.py)
# --------------------------------------------------------------------------------------
def _plotting():
    try:
        from kousej.plotting import set_paper_style, SERIES, INK, INK2, SEQ_BLUE, TEXT_WIDTH_IN, plt
    except Exception:  # noqa: BLE001
        import importlib.util
        spec = importlib.util.spec_from_file_location("kousej_plotting", CODE_DIR / "kousej" / "plotting.py")
        pl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pl)  # type: ignore
        set_paper_style, SERIES, INK, INK2, SEQ_BLUE, TEXT_WIDTH_IN, plt = (
            pl.set_paper_style, pl.SERIES, pl.INK, pl.INK2, pl.SEQ_BLUE, pl.TEXT_WIDTH_IN, pl.plt)
    return set_paper_style, SERIES, INK, INK2, SEQ_BLUE, TEXT_WIDTH_IN, plt


def _bench():
    try:
        from kousej import bench  # type: ignore
    except Exception:  # noqa: BLE001
        import importlib.util
        spec = importlib.util.spec_from_file_location("kousej.bench", CODE_DIR / "kousej" / "bench.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)  # type: ignore
    return bench


# --------------------------------------------------------------------------------------
# Trading-day helpers
# --------------------------------------------------------------------------------------
TD = kd.nyse_trading_days()
TD_VALUES = TD.values.astype("datetime64[ns]")


def tdidx(dates) -> np.ndarray:
    d = pd.DatetimeIndex(pd.to_datetime(dates)).values.astype("datetime64[ns]")
    return np.searchsorted(TD_VALUES, d, side="right") - 1


# --------------------------------------------------------------------------------------
# 1. inputs and the label check
# --------------------------------------------------------------------------------------
def load_inputs():
    ev = to_ns(pd.read_parquet(kd.DATA_DERIVED / "events.parquet"),
               ["E", "d_pre", "d_post", "date_label_pre", "date_label_post", "T_pre", "T_post"])
    ex = to_ns(pd.read_parquet(kd.DATA_DERIVED / "sample_expirations.parquet"),
               ["E", "d_pre", "d_post", "T_post", "expiration"])
    snap = to_ns(pd.read_parquet(kd.DATA_DERIVED / "snapshots.parquet",
                                 columns=["date", "effective_date", "is_redundant", "is_partial"]),
                 ["date", "effective_date"])
    return ev, ex, snap


def check_labels(ev: pd.DataFrame, snap: pd.DataFrame) -> dict:
    s = snap.rename(columns={"date": "lab", "effective_date": "eff"})
    out = {}
    for side in ("pre", "post"):
        m = ev[["event_id", f"date_label_{side}", f"d_{side}"]].merge(
            s, left_on=f"date_label_{side}", right_on="lab", how="left")
        n_missing = int(m["lab"].isna().sum())
        n_mismatch = int((m["eff"] != m[f"d_{side}"]).sum())
        n_redundant = int(m["is_redundant"].fillna(False).astype(bool).sum())
        n_label_differs = int((m[f"date_label_{side}"] != m[f"d_{side}"]).sum())
        out[side] = {"events": int(len(m)), "label_not_a_snapshot": n_missing,
                     "effective_date_mismatch": n_mismatch, "redundant_snapshot": n_redundant,
                     "label_differs_from_effective_date": n_label_differs,
                     "partial_snapshot": int(m["is_partial"].fillna(False).astype(bool).sum())}
        if n_missing or n_mismatch or n_redundant:
            raise RuntimeError(f"snapshot label check failed for d_{side}: {out[side]}")
    return out


# --------------------------------------------------------------------------------------
# 2. pull (one key-table join per calendar year of the label date; resumable)
# --------------------------------------------------------------------------------------
def build_keys(ev: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    lab = ev[["event_id", "date_label_pre", "date_label_post"]]
    prim = ex[(ex["sample"] == "primary") & ex["use"]][["event_id", "act_symbol", "expiration"]].merge(lab, on="event_id")
    sec = ex[(ex["sample"] == "secondary") & ex["use"]][["event_id", "act_symbol", "expiration"]].merge(lab, on="event_id")
    k_pre = prim.rename(columns={"date_label_pre": "date"}).assign(leg="pre")
    k_post = prim.rename(columns={"date_label_post": "date"}).assign(leg="post")
    k_wk = sec.rename(columns={"date_label_pre": "date"}).assign(leg="wk")
    keys = pd.concat([k[["date", "act_symbol", "expiration", "event_id", "leg"]] for k in (k_pre, k_post, k_wk)],
                     ignore_index=True)
    keys["year"] = keys["date"].dt.year
    return keys


def pull_quotes(keys: pd.DataFrame, max_minutes: float, force: bool) -> tuple[pd.DataFrame | None, dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    info: dict = {"chunks": {}}
    years = sorted(keys["year"].unique())
    con = None
    for y in years:
        path = CACHE / f"raw_{y}.parquet"
        ky = keys[keys["year"] == y]
        if path.exists() and not force:
            meta = pd.read_parquet(path, columns=["event_id"])
            info["chunks"][str(y)] = {"keys": int(len(ky)), "rows": int(len(meta)), "from_cache": True}
            continue
        if elapsed_min() > max_minutes:
            log(f"  time budget of {max_minutes} min reached before chunk {y}; re-invoke to continue")
            if con is not None:
                con.close()
            return None, info
        if con is None:
            con = kd.duckdb_connect()
        t = time.time()
        kdf = ky[["date", "act_symbol", "expiration", "event_id", "leg"]].copy()
        con.register("kdf", kdf)
        con.execute("CREATE OR REPLACE TEMP TABLE kk AS SELECT CAST(date AS DATE) AS date, act_symbol, "
                    "CAST(expiration AS DATE) AS expiration, event_id, leg FROM kdf")
        con.unregister("kdf")
        lo, hi = d10(kdf["date"].min()), d10(kdf["date"].max())
        df = con.execute(f"""
            SELECT kk.event_id, kk.leg, o.date, o.act_symbol, o.expiration, o.strike, o.call_put,
                   o.bid, o.ask, o.vol, o.delta
            FROM {kd.opt_scan()} o
            JOIN kk ON o.date = kk.date AND o.act_symbol = kk.act_symbol AND o.expiration = kk.expiration
            WHERE o.date >= DATE '{lo}' AND o.date <= DATE '{hi}'""").df()
        df.to_parquet(path, index=False)
        info["chunks"][str(y)] = {"keys": int(len(ky)), "rows": int(len(df)), "seconds": round(time.time() - t, 1),
                                  "from_cache": False}
        log(f"  chunk {y}: {len(ky)} keys -> {len(df)} rows in {time.time() - t:.1f}s")
    if con is not None:
        con.close()
    raw = pd.concat([pd.read_parquet(CACHE / f"raw_{y}.parquet") for y in years], ignore_index=True)
    raw = to_ns(raw, ["date", "expiration"])
    # a cached chunk may hold rows of keys that are no longer in the sample (an event that left it after the chunk
    # was pulled); keep the rows of the current keys only
    kk = keys[["event_id", "leg", "date", "act_symbol", "expiration"]].drop_duplicates()
    n0 = len(raw)
    raw = raw.merge(kk, on=["event_id", "leg", "date", "act_symbol", "expiration"], how="inner")
    info["cached_rows_not_in_current_keys"] = int(n0 - len(raw))
    return raw, info


# --------------------------------------------------------------------------------------
# 3. quote-level quantities (vectorized)
# --------------------------------------------------------------------------------------
def iv_vec(price, S, K, T, r, q, is_call, chunk: int = 400_000) -> np.ndarray:
    n = len(price)
    out = np.full(n, np.nan)
    for i in range(0, n, chunk):
        sl = slice(i, min(n, i + chunk))
        out[sl] = kd.implied_vol(price[sl], S[sl], K[sl], T[sl], r[sl], is_call[sl], q[sl],
                                 lo=IV_BRACKET[0], hi=IV_BRACKET[1])
    return out


def quote_block(bid, ask, K, is_call, S, r, q, T) -> dict:
    bid, ask, K, S, r, q, T = (np.asarray(x, dtype=float) for x in (bid, ask, K, S, r, q, T))
    is_call = np.asarray(is_call, dtype=bool)
    mid = 0.5 * (bid + ask)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(mid > 0, (ask - bid) / mid, np.nan)
        dfr, dfq = np.exp(-r * T), np.exp(-q * T)
        lb = np.where(is_call, np.maximum(S * dfq - K * dfr, 0.0), np.maximum(K * dfr - S * dfq, 0.0))
        ub = np.where(is_call, S * dfq, K * dfr)
        valid_in = np.isfinite(S) & (S > 0) & np.isfinite(T) & (T > 0) & np.isfinite(r) & np.isfinite(q)
        inside = valid_in & np.isfinite(mid) & (mid > lb) & (mid < ub)
        below_lb = valid_in & np.isfinite(mid) & (mid > 0) & (mid <= lb)
        above_ub = valid_in & np.isfinite(mid) & (mid >= ub)
        iv = iv_vec(mid, S, K, T, r, q, is_call)
        iv_bid = iv_vec(np.where(bid > 0, bid, np.nan), S, K, T, r, q, is_call)
        iv_ask = iv_vec(np.where(ask > 0, ask, np.nan), S, K, T, r, q, is_call)
        delta = kd.bs_delta(S, K, T, r, iv, is_call, q)
        vega = kd.bs_vega(S, K, T, r, iv, q)
        logm = np.log(K / S)
        logm_fwd = logm - (r - q) * T
    return {"mid": mid, "rel_spread": rel, "lb_euro": lb, "inside_bounds": inside, "below_euro_lb": below_lb,
            "above_euro_ub": above_ub, "iv": iv, "iv_bid": iv_bid, "iv_ask": iv_ask, "delta_bs": delta,
            "vega_bs": vega, "logm": logm, "logm_fwd": logm_fwd}


def add_flags(df: pd.DataFrame, sfx: str = "") -> pd.DataFrame:
    """Quote-level filter flags (columns f_*{sfx}), quote_ok{sfx}, the strikes-per-side rule and keep{sfx}."""
    g = lambda c: df[c + sfx].to_numpy()  # noqa: E731
    bid, ask, mid, rel, iv, dl = g("bid"), g("ask"), g("mid"), g("rel_spread"), g("iv"), g("delta_bs")
    with np.errstate(invalid="ignore"):
        df["f_bid" + sfx] = np.nan_to_num(bid, nan=-1) > 0
        df["f_ask" + sfx] = np.nan_to_num(ask, nan=-1) > np.nan_to_num(bid, nan=np.inf)
        df["f_spread" + sfx] = np.nan_to_num(rel, nan=np.inf) <= SPREAD_MAX
        df["f_spread_core" + sfx] = np.nan_to_num(rel, nan=np.inf) <= SPREAD_CORE
        df["f_mid" + sfx] = np.nan_to_num(mid, nan=-1) >= MID_MIN
        df["f_ivcomp" + sfx] = df["inside_bounds" + sfx].to_numpy()
        ivn = np.nan_to_num(iv, nan=-1)
        df["f_ivrange" + sfx] = (ivn > IV_LO) & (ivn < IV_HI)
        ad = np.abs(np.nan_to_num(dl, nan=-9))
        df["f_delta" + sfx] = (ad >= DELTA_LO) & (ad <= DELTA_HI)
    ok = np.ones(len(df), dtype=bool)
    for f in FLAG_ORDER[:-1]:
        ok &= df[f + sfx].to_numpy()
    df["quote_ok" + sfx] = ok
    # strikes per side among quotes passing every other filter
    cnt = (df.loc[ok].groupby(["event_id", "expiration", "call_put"]).size().unstack("call_put")
           .reindex(columns=["Call", "Put"]).fillna(0).astype(int))
    cnt.columns = ["n_calls_ok" + sfx, "n_puts_ok" + sfx]
    df = df.drop(columns=[c for c in cnt.columns if c in df.columns])
    df = df.merge(cnt.reset_index(), on=["event_id", "expiration"], how="left")
    df["n_calls_ok" + sfx] = df["n_calls_ok" + sfx].fillna(0).astype(int)
    df["n_puts_ok" + sfx] = df["n_puts_ok" + sfx].fillna(0).astype(int)
    df["f_strikes" + sfx] = ((df["n_calls_ok" + sfx] >= MIN_STRIKES_PER_SIDE)
                             & (df["n_puts_ok" + sfx] >= MIN_STRIKES_PER_SIDE))
    df["keep" + sfx] = df["quote_ok" + sfx] & df["f_strikes" + sfx]
    df["keep_core" + sfx] = df["keep" + sfx] & df["f_spread_core" + sfx]
    # sensitivity only (not used by `keep`): the strikes rule applied to the quote's own side
    own = np.where(df["call_put"].to_numpy() == "Call", df["n_calls_ok" + sfx].to_numpy(), df["n_puts_ok" + sfx].to_numpy())
    df["keep_own_side" + sfx] = df["quote_ok" + sfx].to_numpy() & (own >= MIN_STRIKES_PER_SIDE)
    return df


def compute_leg(q: pd.DataFrame, S, r, qq, T, sfx: str = "") -> pd.DataFrame:
    is_call = (q["call_put"] == "Call").to_numpy()
    blk = quote_block(q["bid"].to_numpy(), q["ask"].to_numpy(), q["strike"].to_numpy(), is_call, S, r, qq, T)
    for k, v in blk.items():
        q[k + sfx] = v
    return q


# --------------------------------------------------------------------------------------
# 6. weekly settlement
# --------------------------------------------------------------------------------------
SETTLE_INFO: dict = {}


def settlement(wk_ex: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """wk_ex: one row per (event, weekly expiration). Adds settle_spot, settle_source, settle_date, settle_lag_tdays,
    split_log_factor_life."""
    par = to_ns(pd.read_parquet(kd.DATA_DERIVED / "parity_spot.parquet",
                                columns=["date", "effective_date", "act_symbol", "S_parity", "dispersion",
                                         "n_pairs_valid", "parity_ok", "expiration_used", "strike_atm_lo",
                                         "strike_atm_hi"]), ["date", "effective_date", "expiration_used"])
    par = par.sort_values(["act_symbol", "effective_date"]).drop_duplicates(["act_symbol", "effective_date"], keep="last")
    oh = to_ns(pd.read_parquet(kd.DATA_RAW / "ohlcv_subset.parquet", columns=["date", "act_symbol", "close"]), ["date"])
    oh = oh.drop_duplicates(["act_symbol", "date"], keep="last")
    w = wk_ex.copy()
    w["exp_eff"] = pd.DatetimeIndex(TD_VALUES[tdidx(w["expiration"])])   # trading day on/before the expiration
    w["prev_td"] = pd.DatetimeIndex(TD_VALUES[tdidx(w["expiration"]) - 1])
    # the tolerance rule of the event spots (sample_events.py): n_pairs_valid >= 2 and
    # dispersion * S <= max(1% S, 2 x exact ATM half-spread of the parity pairs)
    cells = pd.concat([w[["exp_eff", "act_symbol"]].rename(columns={"exp_eff": "effective_date"}),
                       w[["prev_td", "act_symbol"]].rename(columns={"prev_td": "effective_date"})]).drop_duplicates()
    pc = cells.merge(par, on=["effective_date", "act_symbol"], how="inner")
    # parity spots that fail the spot-consistency screen (sample_events.py) cannot serve as a settlement spot
    scr = to_ns(pd.read_parquet(kd.DATA_DERIVED / "spot_screen.parquet", columns=["effective_date", "act_symbol"]),
                ["effective_date"])
    fail = (pc.merge(scr.assign(_scr=1), on=["effective_date", "act_symbol"], how="left")["_scr"]
            .fillna(0).to_numpy() == 1)
    SETTLE_INFO["cells_failing_spot_screen"] = [f"{a} {d10(d)}" for a, d in
                                                 zip(pc.loc[fail, "act_symbol"], pc.loc[fail, "effective_date"])]
    pc = pc[~fail].reset_index(drop=True)
    hs = atm_half_spread_cells(pc)
    pc = pc.merge(hs, on=["date", "act_symbol"], how="left")
    pc["tol"] = np.maximum(0.01 * pc["S_parity"], 2.0 * pc["half_spread_atm"].fillna(0.0))
    pc["parity_ok_adj"] = ((pc["n_pairs_valid"] >= 2) & (pc["S_parity"] > 0)
                           & (pc["dispersion"] * pc["S_parity"] <= pc["tol"]))
    pc = pc[["effective_date", "act_symbol", "S_parity", "dispersion", "n_pairs_valid", "parity_ok", "parity_ok_adj"]]
    a = pc.rename(columns={"effective_date": "exp_eff", "S_parity": "S_a", "parity_ok_adj": "ok_a",
                           "parity_ok": "ok1_a", "dispersion": "disp_a", "n_pairs_valid": "np_a"})
    b = pc.rename(columns={"effective_date": "prev_td", "S_parity": "S_b", "parity_ok_adj": "ok_b",
                           "parity_ok": "ok1_b", "dispersion": "disp_b", "n_pairs_valid": "np_b"})
    c = oh.rename(columns={"date": "exp_eff", "close": "S_c"})
    w = w.merge(a, on=["exp_eff", "act_symbol"], how="left").merge(b, on=["prev_td", "act_symbol"], how="left")
    w = w.merge(c, on=["exp_eff", "act_symbol"], how="left")
    ok_a = w["ok_a"].fillna(False).astype(bool) & (w["S_a"] > 0)
    ok_b = w["ok_b"].fillna(False).astype(bool) & (w["S_b"] > 0)
    ok_c = w["S_c"].notna() & (w["S_c"] > 0)
    ok_d = w["S_a"].notna() & (w["S_a"] > 0)
    w["settle_source"] = np.select([ok_a, ok_b, ok_c, ok_d],
                                   ["parity_expiration_day", "parity_previous_trading_day", "ohlcv_close",
                                    "parity_expiration_day_unvalidated"], default="none")
    w["settle_spot"] = np.select([ok_a, ok_b, ok_c, ok_d], [w["S_a"], w["S_b"], w["S_c"], w["S_a"]], default=np.nan)
    w["settle_date"] = np.where(ok_b & ~ok_a, w["prev_td"], w["exp_eff"])
    w["settle_date"] = pd.to_datetime(w["settle_date"]).where(w["settle_source"] != "none")
    w["settle_lag_tdays"] = np.where(ok_b & ~ok_a, 1, np.where(w["settle_source"] == "none", np.nan, 0))
    w["settle_validated"] = w["settle_source"].isin(["parity_expiration_day", "parity_previous_trading_day",
                                                     "ohlcv_close"])
    src = w["settle_source"]
    use_a = src.isin(["parity_expiration_day", "parity_expiration_day_unvalidated"])
    use_b = src == "parity_previous_trading_day"
    w["settle_dispersion"] = np.where(use_a, w["disp_a"], np.where(use_b, w["disp_b"], np.nan))
    w["settle_parity_ok_1pct"] = np.where(use_a, w["ok1_a"].fillna(False).astype(bool),
                                          np.where(use_b, w["ok1_b"].fillna(False).astype(bool), False))
    # splits in (d_pre, expiration]: payoff in pre-split units
    spl = to_ns(pd.read_parquet(kd.DATA_RAW / "splits.parquet"), ["ex_date"]).sort_values(["act_symbol", "ex_date"])
    dup = spl.groupby(["act_symbol", "to_factor", "for_factor"])["ex_date"].diff().dt.days <= 60
    spl = spl[~dup.fillna(False)].copy()
    spl["log_factor"] = np.log(spl["to_factor"] / spl["for_factor"])
    sp = w[["event_id", "expiration", "act_symbol", "d_pre"]].merge(spl, on="act_symbol", how="inner")
    sp = sp[(sp["ex_date"] > sp["d_pre"]) & (sp["ex_date"] <= sp["expiration"])]
    lf = sp.groupby(["event_id", "expiration"])["log_factor"].sum().rename("split_log_factor_life").reset_index()
    w = w.merge(lf, on=["event_id", "expiration"], how="left")
    w["split_log_factor_life"] = w["split_log_factor_life"].fillna(0.0)
    w["split_in_life"] = w["split_log_factor_life"] != 0
    w["settle_spot_adj"] = w["settle_spot"] * np.exp(w["split_log_factor_life"])
    return w.drop(columns=["S_a", "S_b", "S_c", "ok_a", "ok_b", "ok1_a", "ok1_b", "disp_a", "disp_b", "np_a", "np_b",
                           "prev_td"])


def atm_half_spread_cells(pc: pd.DataFrame) -> pd.DataFrame:
    """Exact ATM half-spread of the parity pairs for (snapshot label, symbol) cells (same definition as
    sample_events.py): mean over the strikes in [strike_atm_lo, strike_atm_hi] of the parity expiration of the average
    call/put half-spread, quotes with bid > 0 and ask > bid.  One key-table join; cached."""
    path = CACHE / "settlement_atm_half_spread.parquet"
    k = pc[["date", "act_symbol", "expiration_used", "strike_atm_lo", "strike_atm_hi"]].drop_duplicates(["date", "act_symbol"])
    if path.exists():
        hs = to_ns(pd.read_parquet(path), ["date"])
        if set(zip(k["date"], k["act_symbol"])) <= set(zip(hs["date"], hs["act_symbol"])):
            return hs
    con = kd.duckdb_connect()
    con.register("kdf", k)
    con.execute("CREATE OR REPLACE TEMP TABLE kh AS SELECT CAST(date AS DATE) AS date, act_symbol, "
                "CAST(expiration_used AS DATE) AS expiration_used, strike_atm_lo, strike_atm_hi FROM kdf")
    con.unregister("kdf")
    q = con.execute(f"""
        SELECT o.date, o.act_symbol, o.strike, o.call_put, o.bid, o.ask
        FROM {kd.opt_scan()} o JOIN kh ON o.date = kh.date AND o.act_symbol = kh.act_symbol
             AND o.expiration = kh.expiration_used AND o.strike >= kh.strike_atm_lo AND o.strike <= kh.strike_atm_hi
        WHERE o.date >= DATE '{d10(k["date"].min())}' AND o.date <= DATE '{d10(k["date"].max())}'""").df()
    con.close()
    q = to_ns(q, ["date"])
    q = q[(q["bid"] > 0) & (q["ask"] > q["bid"])].copy()
    q["hs"] = 0.5 * (q["ask"] - q["bid"])
    wd = q.pivot_table(index=["date", "act_symbol", "strike"], columns="call_put", values="hs", aggfunc="first")
    wd = wd.dropna(subset=[c for c in ("Call", "Put") if c in wd.columns])
    wd["hs_pair"] = 0.5 * (wd["Call"] + wd["Put"])
    hs = wd.groupby(["date", "act_symbol"]).agg(half_spread_atm=("hs_pair", "mean"),
                                                 n_atm_pairs=("hs_pair", "size")).reset_index()
    out = k[["date", "act_symbol"]].merge(hs, on=["date", "act_symbol"], how="left")
    out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------------------
# 7. checks
# --------------------------------------------------------------------------------------
def rederive_events(sq: pd.DataFrame, ev: pd.DataFrame, ex: pd.DataFrame) -> dict:
    """Re-derive N_CHECK_EVENTS random events from raw rows with an independent scalar implementation."""
    bench = _bench()
    rng = np.random.default_rng(SEED)
    cand = np.sort(sq.loc[sq["keep"], "event_id"].unique())
    pick = [int(x) for x in rng.choice(cand, size=N_CHECK_EVENTS, replace=False)]
    # the raw chains of the re-derivation are cached in data/derived/cache_sample_quotes/rederive_raw.parquet: read
    # from the options database when it is present (and compared with the cache), from the cache otherwise
    path = CACHE / "rederive_raw.parquet"
    cached = to_ns(pd.read_parquet(path), ["date", "expiration"]) if path.exists() else None
    use_db = kd.OPTIONS_PARQUET.exists()
    if not use_db and cached is None:
        raise SystemExit(f"rederive_events: neither the options database nor {path.name} is available")
    con = kd.duckdb_connect() if use_db else None
    fetched = []
    out = []
    for eid in pick:
        e = ev.loc[ev["event_id"] == eid].iloc[0]
        exps = ex[(ex["event_id"] == eid) & (ex["sample"] == "primary") & ex["use"]].set_index("expiration")
        rows = {}
        for side, lab in (("pre", e["date_label_pre"]), ("post", e["date_label_post"])):
            if use_db:
                raw = con.execute(
                    f"SELECT * FROM {kd.opt_scan()} WHERE date = DATE '{d10(lab)}' AND act_symbol = ?",
                    [str(e["act_symbol"])]).df()
                raw = to_ns(raw, ["date", "expiration"])
                fetched.append(raw)
            else:
                raw = cached[(cached["date"] == pd.Timestamp(lab)) & (cached["act_symbol"] == str(e["act_symbol"]))]
                raw = raw.reset_index(drop=True)
            raw = raw[raw["expiration"].isin(exps.index)]
            rows[side] = raw
        S = {"pre": float(e["S_pre"]), "post": float(e["S_post"])}
        r = {"pre": float(e["r_1m"]), "post": float(e["r_1m_post"])}
        res_side = {}
        recs = {}
        for side in ("pre", "post"):
            recs[side] = {}
            for rr in rows[side].itertuples(index=False):
                x = exps.loc[rr.expiration]
                T = float(x["T_pre_trading"] if side == "pre" else x["T_post_trading"])
                q = float(x["q_pre"] if side == "pre" else x["q_post"])
                kind = "call" if rr.call_put == "Call" else "put"
                bid, ask = float(rr.bid), float(rr.ask)
                mid = 0.5 * (bid + ask)
                rel = (ask - bid) / mid if mid > 0 else math.nan
                fwd = S[side] * math.exp(-q * T) - rr.strike * math.exp(-r[side] * T)
                lower = max(0.0, fwd) if kind == "call" else max(0.0, -fwd)
                upper = S[side] * math.exp(-q * T) if kind == "call" else rr.strike * math.exp(-r[side] * T)
                inside = lower < mid < upper
                iv = bench.implied_vol(mid, S[side], rr.strike, T, r[side], q, kind) if inside else math.nan
                dl = (float(bench.bs_greeks(S[side], rr.strike, T, r[side], q, iv, kind)["delta"])
                      if np.isfinite(iv) else math.nan)
                ok = (bid > 0 and ask > bid and (rel <= SPREAD_MAX if np.isfinite(rel) else False) and mid >= MID_MIN
                      and inside and np.isfinite(iv) and IV_LO < iv < IV_HI and np.isfinite(dl)
                      and DELTA_LO <= abs(dl) <= DELTA_HI)
                recs[side][(rr.expiration, float(rr.strike), rr.call_put)] = dict(mid=mid, iv=iv, delta=dl, ok=ok)
            # strikes per side
            cnt: dict = {}
            for (xp, k, cp), v in recs[side].items():
                if v["ok"]:
                    cnt[(xp, cp)] = cnt.get((xp, cp), 0) + 1
            for (xp, k, cp), v in recs[side].items():
                v["keep"] = v["ok"] and cnt.get((xp, "Call"), 0) >= 2 and cnt.get((xp, "Put"), 0) >= 2
        mine = sq[sq["event_id"] == eid]
        key_mine = {(a, float(b), c) for a, b, c in zip(mine["expiration"], mine["strike"], mine["call_put"])}
        key_ref = set(recs["pre"].keys())
        mp = mine.set_index(["expiration", "strike", "call_put"])
        d_mid, d_iv, d_dl, d_iv_post = [], [], [], []
        agree_keep = agree_keep_post = agree_link = 0
        for key, v in recs["pre"].items():
            if key not in key_mine:
                continue
            m = mp.loc[key]
            d_mid.append(abs(m["mid"] - v["mid"]))
            if np.isfinite(v["iv"]) and np.isfinite(m["iv"]) and v["iv"] < IV_HI:
                d_iv.append(abs(m["iv"] - v["iv"]))
                d_dl.append(abs(m["delta_bs"] - v["delta"]))
            agree_keep += int(bool(m["keep"]) == bool(v["keep"]))
            vp = recs["post"].get(key)
            agree_link += int(bool(m["post_linked"]) == (vp is not None))
            if vp is not None:
                agree_keep_post += int(bool(m["keep_post"]) == bool(vp["keep"]))
                if np.isfinite(vp["iv"]) and np.isfinite(m["iv_post"]) and vp["iv"] < IV_HI:
                    d_iv_post.append(abs(m["iv_post"] - vp["iv"]))
        n_post_ref = sum(1 for k in key_ref if k in recs["post"])
        res_side = {
            "event_id": eid, "act_symbol": str(e["act_symbol"]), "E": d10(e["E"]), "when_kind": str(e["when_kind"]),
            "date_label_pre": d10(e["date_label_pre"]), "date_label_post": d10(e["date_label_post"]),
            "expirations": [d10(x) for x in exps.index],
            "raw_rows_pre": int(len(rows["pre"])), "raw_rows_post": int(len(rows["post"])),
            "sample_rows": int(len(mine)), "contract_sets_equal": key_mine == key_ref,
            "pre_rows_with_post_contract_raw": int(n_post_ref), "post_linked_in_sample": int(mine["post_linked"].sum()),
            "max_abs_mid_diff": float(max(d_mid)) if d_mid else None,
            "max_abs_iv_diff": float(max(d_iv)) if d_iv else None,
            "max_abs_delta_diff": float(max(d_dl)) if d_dl else None,
            "max_abs_iv_post_diff": float(max(d_iv_post)) if d_iv_post else None,
            "keep_agree": int(agree_keep), "keep_post_agree": int(agree_keep_post), "link_agree": int(agree_link),
            "kept_sample": int(mine["keep"].sum()),
            "kept_reference": int(sum(v["keep"] for v in recs["pre"].values())),
        }
        res_side["passed"] = bool(
            res_side["contract_sets_equal"] and res_side["keep_agree"] == len(mine)
            and res_side["link_agree"] == len(mine) and res_side["pre_rows_with_post_contract_raw"] == res_side["post_linked_in_sample"]
            and res_side["keep_post_agree"] == res_side["post_linked_in_sample"]
            and (res_side["max_abs_mid_diff"] or 0.0) < 1e-12 and (res_side["max_abs_iv_diff"] or 0.0) < 1e-6
            and (res_side["max_abs_delta_diff"] or 0.0) < 1e-6 and (res_side["max_abs_iv_post_diff"] or 0.0) < 1e-6)
        out.append(res_side)
        log(f"  re-derivation event {eid} {e['act_symbol']} {d10(e['E'])}: rows {len(mine)} / raw {len(rows['pre'])}, "
            f"kept {res_side['kept_sample']} / {res_side['kept_reference']}, max |dIV| {res_side['max_abs_iv_diff']}, "
            f"passed {res_side['passed']}")
    source = "cache"
    if use_db:
        con.close()
        new = pd.concat(fetched, ignore_index=True)
        keycols = ["date", "act_symbol", "expiration", "strike", "call_put"]
        same = (cached is not None and len(cached) == len(new) and
                cached.sort_values(keycols).reset_index(drop=True).equals(new.sort_values(keycols).reset_index(drop=True)))
        if not same:
            new.to_parquet(path, index=False)
        source = "options database (" + ("identical to the cache" if same else "cache written") + ")"
    log(f"  re-derivation raw chains: {source}")
    return {"seed": SEED, "events": out, "all_passed": bool(all(o["passed"] for o in out)), "raw_source": source}


def vendor_compare(df: pd.DataFrame, mask: np.ndarray) -> dict:
    v = df["vendor_vol"].to_numpy()
    iv = df["iv"].to_numpy()
    m = mask & np.isfinite(v) & (v > 0) & np.isfinite(iv)
    a, b = iv[m], v[m]
    vd = df["vendor_delta"].to_numpy()
    dl = df["delta_bs"].to_numpy()
    md = mask & np.isfinite(vd) & np.isfinite(dl)
    from scipy.stats import spearmanr
    return {
        "n": int(m.sum()), "n_vendor_missing": int((mask & ~(np.isfinite(v) & (v > 0))).sum()),
        "pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b).statistic),
        "median_abs_diff": float(np.median(np.abs(a - b))), "median_diff_own_minus_vendor": float(np.median(a - b)),
        "p90_abs_diff": float(np.quantile(np.abs(a - b), 0.9)), "median_ratio_own_over_vendor": float(np.median(a / b)),
        "delta_n": int(md.sum()), "delta_pearson": float(np.corrcoef(dl[md], vd[md])[0, 1]),
        "delta_median_abs_diff": float(np.median(np.abs(dl[md] - vd[md]))),
    }


# --------------------------------------------------------------------------------------
# tables, figure, macros, notes
# --------------------------------------------------------------------------------------
def fi(x) -> str:
    return f"{int(x):,}"


def ff(x, nd=1) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{x:,.{nd}f}"


def sci(x: float) -> str:
    """LaTeX scientific notation, e.g. 3.1e-15 -> 3 x 10^-15 in math mode (0 -> $0$)."""
    if not x:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10 ** e)
    if m == 10:
        m, e = 1, e + 1
    return "$" + f"{m:d}" + r"\times 10^{" + f"{e:d}" + "}$"


def write_funnel_tex(F: dict) -> None:
    def row3(d):
        return " & ".join(fi(d[k]) for k in ("dev", "holdout", "all"))

    L = []
    L.append(r"% Written by code/scripts/sample_quotes.py -- do not edit by hand.")
    L.append(r"\begin{table}[tbp]")
    L.append(r"\centering")
    L.append(r"\caption{Construction of the main sample (announcements 2020-01-22 to 2025-04-22). Panel~A follows "
             r"announcements from the cleaned earnings calendar to the primary sample; a primary expiration has "
             r"$5\le$ DTE $\le 45$ at $d_{\mathrm{pre}}$ and is quoted at both $d_{\mathrm{pre}}$ and "
             r"$d_{\mathrm{post}}$. Panel~B applies the quote filters cumulatively, in the order listed, to every "
             r"pre-event quote of the primary expirations; each row gives the quotes and the events with at least one "
             r"quote left after that filter; the strikes rule requires at least two strikes on each of the call and "
             r"the put side of an (event, expiration) pair. Implied volatilities and deltas are European "
             r"Black--Scholes values at "
             r"the parity-implied spot, the 1-month Treasury rate and $T$ in trading years. Panel~C is the secondary "
             r"sample of earnings-week weeklies quoted only before the announcement. Development: 2020--2021; "
             r"holdout: 2022 to 22 April 2025.}")
    L.append(r"\label{tab:sample-funnel}")
    L.append(r"\small")
    L.append(r"\setlength{\tabcolsep}{4pt}")
    L.append(r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%")
    L.append(r"\begin{tabular}{@{}lrrrrrr@{}}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{3}{c}{Quotes} & \multicolumn{3}{c}{Events} \\")
    L.append(r"\cmidrule(lr){2-4}\cmidrule(l){5-7}")
    L.append(r" & Dev. & Holdout & All & Dev. & Holdout & All \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{@{}l}{\emph{A. Announcements}} \\")
    for lab, key in [("Cleaned announcements in the window", "cleaned"),
                     ("Matched to a pre- and a post-event snapshot", "matched"),
                     ("Parity spot on both dates", "spot_both"),
                     ("Parity spot within tolerance on both dates", "parity_ok"),
                     (r"\quad and consistent with the neighboring snapshots", "spot_screen_ok"),
                     (r"With $\ge 1$ primary expiration", "in_sample"),
                     (r"\quad primary (event, expiration) pairs", "event_exp"),
                     (r"With $\ge 1$ quote in the database at $d_{\mathrm{pre}}$", "with_quotes"),
                     (r"With $\ge 1$ kept quote", "with_kept"),
                     (r"\quad (event, expiration) pairs with $\ge 1$ kept quote", "event_exp_kept"),
                     (r"\quad firms with $\ge 1$ kept quote", "firms_kept")]:
        L.append(f"{lab} & & & & {row3(F['events'][key])} \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{@{}l}{\emph{B. Pre-event quotes of the primary expirations (cumulative filters)}} \\")
    steps = F["quotes"]["steps"]
    L.append(f"All strikes, calls and puts & {row3(steps['pulled']['quotes'])} & {row3(steps['pulled']['events'])} \\\\")
    for f in FLAG_ORDER:
        lab = FLAG_LABEL[f]
        if f == "f_strikes":
            lab = lab + r" = \textbf{kept}"
        L.append(f"\\quad {lab} & {row3(steps[f]['quotes'])} & {row3(steps[f]['events'])} \\\\")
    mm = F["quotes"]["memo"]
    L.append(r"\addlinespace")
    L.append(f"Memo: kept, relative spread $\\le 10\\%$ (core) & {row3(mm['core']['quotes'])} & {row3(mm['core']['events'])} \\\\")
    L.append(f"Memo: kept, same contract quoted at $d_{{\\mathrm{{post}}}}$ & {row3(mm['linked']['quotes'])} & {row3(mm['linked']['events'])} \\\\")
    L.append(f"Memo: kept, post-event quote passes filters & {row3(mm['post_ok']['quotes'])} & {row3(mm['post_ok']['events'])} \\\\")
    L.append(f"Memo: strikes rule on the own side only & {row3(mm['own_side']['quotes'])} & {row3(mm['own_side']['events'])} \\\\")
    L.append(f"Memo: mid $\\le$ European lower bound, puts & {row3(mm['below_lb_put']['quotes'])} & & & \\\\")
    L.append(f"Memo: mid $\\le$ European lower bound, calls & {row3(mm['below_lb_call']['quotes'])} & & & \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{@{}l}{\emph{C. Earnings-week weeklies (pre-event quotes, settlement payoff)}} \\")
    W = F["weekly"]
    L.append(f"(Event, weekly expiration) pairs & & & & {row3(W['event_exp'])} \\\\")
    L.append(f"Quotes, all strikes & {row3(W['pulled']['quotes'])} & {row3(W['pulled']['events'])} \\\\")
    L.append(f"\\quad kept (same filters as Panel~B) & {row3(W['kept']['quotes'])} & {row3(W['kept']['events'])} \\\\")
    L.append(f"\\quad kept, with a validated settlement spot & {row3(W['kept_settled']['quotes'])} & {row3(W['kept_settled']['events'])} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}}")
    L.append(r"\end{table}")
    (kd.TABLES_DIR / "sample_funnel.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_summary_tex(Y: list[dict]) -> None:
    L = [r"% Written by code/scripts/sample_quotes.py -- do not edit by hand.",
         r"\begin{table}[tbp]", r"\centering",
         r"\caption{The kept primary sample by announcement year. Events and firms with at least one kept "
         r"pre-event quote. DTE (calendar days from $d_{\mathrm{pre}}$ to expiration) and the relative spread "
         r"$(\mathrm{ask}-\mathrm{bid})/\mathrm{mid}$ are medians over kept quotes. ATM IV and the straddle-implied "
         r"move (ATM call mid plus put mid over spot) are medians over events, taken from the shortest kept "
         r"expiration at $d_{\mathrm{pre}}$. The realized move is $\abs{\ln(S_{\mathrm{post}}/S_{\mathrm{pre}})}$ "
         r"with parity-implied spots, adjusted for dividends and splits. 2025 ends on 22 April.}",
         r"\label{tab:sample-summary}", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
         r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & & & Kept & \multicolumn{5}{c}{Median} \\", r"\cmidrule(l){5-9}",
         r"Year & Events & Firms & quotes & DTE & spread (\%) & ATM IV (\%) & straddle (\%) & $\abs{\text{move}}$ (\%) \\",
         r"\midrule"]
    for y in Y:
        if y["label"] == "Development":
            L.append(r"\midrule")
        L.append(f"{y['label']} & {fi(y['events'])} & {fi(y['firms'])} & {fi(y['kept_quotes'])} & "
                 f"{ff(y['median_dte'], 0)} & {ff(y['median_spread_pct'])} & {ff(y['median_atm_iv_pct'])} & "
                 f"{ff(y['median_straddle_pct'])} & {ff(y['median_abs_move_pct'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (kd.TABLES_DIR / "sample_summary.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_macros(M: dict) -> None:
    L = [r"% Written by code/scripts/sample_quotes.py -- do not edit by hand.  \input{tables/sample_macros} once."]
    for k, v in M.items():
        L.append(f"\\providecommand{{\\{k}}}{{{v}}}")
    (kd.TABLES_DIR / "sample_macros.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def savefig(fig, name: str) -> None:
    fig.savefig(kd.FIGURES_DIR / f"{name}.pdf")
    png_dir = os.environ.get("KOUSEJ_FIG_PNG_DIR")
    if png_dir:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=200)


def make_figure(sq: pd.DataFrame, ev_kept: pd.DataFrame) -> dict:
    set_paper_style, SERIES, INK, INK2, SEQ_BLUE, TEXT_WIDTH_IN, plt = _plotting()
    from matplotlib.colors import LinearSegmentedColormap
    set_paper_style()
    # panel (b) is wider than (c) so that its three DTE tick labels do not run into each other
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.35),
                             gridspec_kw={"width_ratios": [1.7, 1.2, 0.95], "wspace": 0.6})
    # (a) events per quarter
    ax = axes[0]
    qs = pd.period_range("2020Q1", "2025Q2", freq="Q")
    cnt = ev_kept.groupby(ev_kept["E"].dt.to_period("Q")).size().reindex(qs, fill_value=0)
    x = np.arange(len(qs))
    is_dev = np.array([p.end_time <= DEV_END + pd.Timedelta(days=1) for p in qs])
    ax.bar(x[is_dev], cnt.values[is_dev], width=0.8, color=SERIES[0], label="Development")
    ax.bar(x[~is_dev], cnt.values[~is_dev], width=0.8, color=SERIES[1], label="Holdout")
    # ticks at the start of each year (uniform spacing; 2025 has two quarters, the second partial)
    ax.set_xticks([i - 0.5 for i, p in enumerate(qs) if p.quarter == 1])
    ax.set_xticklabels([str(p.year) for p in qs if p.quarter == 1], fontsize=6.5)
    ax.set_xlim(-0.8, len(qs) - 0.2)
    ax.set_ylabel("Events with kept quotes")
    ax.set_title("(a) Events per quarter", loc="left")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.0), handlelength=1.0, columnspacing=0.8)
    ax.set_ylim(0, cnt.max() * 1.25)
    ax.grid(axis="x", visible=False)
    # (b) kept quotes by |delta| bin and DTE bin
    ax = axes[1]
    k = sq[sq["keep"]]
    tab = (k.groupby(["delta_bin", "dte_bin"]).size().unstack("dte_bin")
           .reindex(index=[1, 2, 3], columns=[1, 2, 3]).fillna(0))
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    vals = tab.values / 1000.0
    ax.imshow(vals, cmap=cmap, aspect="auto", vmin=0, vmax=vals.max())
    for i in range(3):
        for j in range(3):
            v = vals[i, j]
            ax.text(j, i, f"{v:,.1f}k" if v < 10 else f"{v:,.0f}k", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 * vals.max() else INK)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["5–15", "16–30", "31–45"], fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["0.15–0.35", "0.35–0.65", "0.65–0.85"], fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("DTE at $d_{pre}$ (days)")
    ax.set_ylabel(r"$|\Delta_{BS}|$ at own IV", labelpad=1)
    ax.set_title("(b) Kept quotes", loc="left")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    # (c) ln(K/S) of kept quotes, calls and puts
    ax = axes[2]
    bins = np.linspace(-0.5, 0.5, 51)
    for cp, col, lab in (("Call", SERIES[0], "Calls"), ("Put", SERIES[1], "Puts")):
        v = k.loc[k["call_put"] == cp, "logm"].to_numpy()
        h, _ = np.histogram(np.clip(v, bins[0], bins[-1]), bins=bins)
        ax.step(bins[:-1], h / 1000.0, where="post", color=col, label=lab, linewidth=1.3)
    ax.set_xlabel(r"$\ln(K/S_{pre})$")
    ax.set_ylabel("Kept quotes (000s)")
    ax.set_title("(c) Moneyness", loc="left")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.8)
    savefig(fig, "fig_sample")
    plt.close(fig)
    return {"events_per_quarter": {str(p): int(c) for p, c in cnt.items()},
            "kept_by_delta_dte_bin": {f"delta{i}_dte{j}": int(tab.loc[i, j]) for i in (1, 2, 3) for j in (1, 2, 3)}}


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=9.0,
                    help="stop pulling new chunks after this many minutes (re-invoke to resume)")
    ap.add_argument("--force-pull", action="store_true", help="re-pull every chunk from the database")
    ap.add_argument("--figure-only", action="store_true", help="redraw figures/fig_sample.pdf from the written parquet")
    ap.add_argument("--tables-only", action="store_true",
                    help="re-write tables/sample_funnel.tex and tables/sample_summary.tex from output/sample_summary.json")
    args = ap.parse_args()
    if args.tables_only:
        import json
        J = json.loads((kd.OUTPUT_DIR / "sample_summary.json").read_text(encoding="utf-8"))
        write_funnel_tex(J["funnel"])
        write_summary_tex(J["by_year"])
        log("tables re-written from output/sample_summary.json (sample_funnel.tex, sample_summary.tex)")
        return
    if args.figure_only:
        sq = pd.read_parquet(kd.DATA_DERIVED / "sample_quotes.parquet",
                             columns=["event_id", "keep", "delta_bin", "dte_bin", "call_put", "logm"])
        ev = to_ns(pd.read_parquet(kd.DATA_DERIVED / "events.parquet", columns=["event_id", "E"]), ["E"])
        make_figure(sq, ev[ev["event_id"].isin(sq.loc[sq["keep"], "event_id"].unique())])
        log("figure redrawn")
        return

    S: dict = {"generated_utc": kd.utc_now_iso(), "parameters": {
        "spread_max": SPREAD_MAX, "spread_core": SPREAD_CORE, "mid_min": MID_MIN, "delta_range": [DELTA_LO, DELTA_HI],
        "iv_range_open": [IV_LO, IV_HI], "min_strikes_per_side": MIN_STRIKES_PER_SIDE, "iv_bracket": list(IV_BRACKET),
        "iv_method": "European Black-Scholes, vectorized bisection (kousej.data.implied_vol), 64 halvings",
        "time_unit": "trading years (trading days / 252)", "seed": SEED,
        "duckdb_settings": "kousej.data.duckdb_connect() defaults (no thread or memory setting in this script)"}}

    log("loading inputs")
    ev, ex, snap = load_inputs()
    S["label_check"] = check_labels(ev, snap)
    log(f"  snapshot labels verified: {S['label_check']}")
    # uniqueness of events
    S["event_uniqueness"] = {"event_id_unique": bool(ev["event_id"].is_unique),
                             "duplicated_firm_E": int(ev.duplicated(["firm_id", "E"]).sum()),
                             "duplicated_symbol_E": int(ev.duplicated(["act_symbol", "E"]).sum())}
    if not S["event_uniqueness"]["event_id_unique"] or S["event_uniqueness"]["duplicated_firm_E"]:
        raise RuntimeError(f"duplicated events: {S['event_uniqueness']}")

    # ---------------------------------------------------------------- 2. pull
    keys = build_keys(ev, ex)
    S["keys"] = keys.groupby("leg").size().to_dict()
    log(f"pulling quotes: {S['keys']} keys")
    raw, pull_info = pull_quotes(keys, args.max_minutes, args.force_pull)
    S["pull"] = pull_info
    if raw is None:
        kd.write_json(kd.OUTPUT_DIR / "sample_summary_partial.json", S)
        log("incomplete pull; exiting (re-invoke)")
        return
    raw = raw.rename(columns={"vol": "vendor_vol", "delta": "vendor_delta"})
    raw["vendor_vol"] = raw["vendor_vol"].where(raw["vendor_vol"] > 0)   # -1 (2019-23) / 0 (2024-) sentinels
    dupc = int(raw.duplicated(["leg", "event_id", "expiration", "strike", "call_put"]).sum())
    S["pull"]["duplicated_contract_rows"] = dupc
    if dupc:
        raise RuntimeError(f"{dupc} duplicated contract rows in the pull")
    S["pull"]["rows_by_leg"] = raw.groupby("leg").size().to_dict()
    log(f"  rows by leg: {S['pull']['rows_by_leg']} ({elapsed_min():.1f} min)")

    # ---------------------------------------------------------------- event / expiration metadata
    evc = ["event_id", "firm_id", "act_symbol", "E", "when", "when_kind", "when_imputed", "is_dev", "is_holdout",
           "year", "quarter", "tercile_price", "tercile_past_move", "tercile_vix", "tercile_spread", "d_pre", "d_post",
           "date_label_pre", "date_label_post", "lag_pre", "lag_post", "diffusion_days", "S_pre", "S_post",
           "r_1m", "r_1m_post", "vix", "pre_is_partial_snapshot", "post_is_partial_snapshot",
           "split_between_pre_post"]
    exc = ["event_id", "expiration", "sample", "dte_pre", "dte_post", "T_pre_trading", "T_post_trading", "q_pre",
           "q_post", "has_dividend_pre", "exp_rank_pre", "is_monthly", "atm_iv_pre", "atm_iv_post",
           "straddle_implied_move_pre", "n_strikes_pre"]
    meta = ex[ex["use"]][exc].merge(ev[evc], on="event_id", how="left")
    meta = meta.rename(columns={"r_1m": "r", "r_1m_post": "r_post", "q_pre": "q", "T_pre_trading": "T",
                                "T_post_trading": "T_post", "dte_pre": "dte"})

    # ---------------------------------------------------------------- 3-4. pre-event primary quotes
    log("quote-level quantities and filters (pre-event, primary)")
    base_cols = ["event_id", "expiration", "strike", "call_put", "bid", "ask", "vendor_vol", "vendor_delta"]
    pre = raw[raw["leg"] == "pre"][base_cols].merge(meta[meta["sample"] == "primary"], on=["event_id", "expiration"],
                                                    how="left")
    if pre["S_pre"].isna().any():
        raise RuntimeError("pre-event quotes without event metadata")
    pre = compute_leg(pre, pre["S_pre"].to_numpy(), pre["r"].to_numpy(), pre["q"].to_numpy(), pre["T"].to_numpy())
    pre = add_flags(pre)
    log(f"  {len(pre)} pre-event quotes, kept {int(pre['keep'].sum())} ({elapsed_min():.1f} min)")

    # ---------------------------------------------------------------- 5. post-event quotes and the link
    log("post-event quotes and the link")
    post = raw[raw["leg"] == "post"][base_cols].merge(
        meta[meta["sample"] == "primary"][["event_id", "expiration", "S_post", "r_post", "q_post", "T_post"]],
        on=["event_id", "expiration"], how="left")
    post = post.rename(columns={c: c + "_post" for c in ["bid", "ask", "vendor_vol", "vendor_delta"]})
    pb = quote_block(post["bid_post"].to_numpy(), post["ask_post"].to_numpy(), post["strike"].to_numpy(),
                     (post["call_put"] == "Call").to_numpy(), post["S_post"].to_numpy(), post["r_post"].to_numpy(),
                     post["q_post"].to_numpy(), post["T_post"].to_numpy())
    for k, v in pb.items():
        post[k + "_post"] = v
    post = add_flags(post, "_post")
    pkey = ["event_id", "expiration", "strike", "call_put"]
    post_only = post.merge(pre[pkey], on=pkey, how="left", indicator=True)
    S["post"] = {"quotes_pulled": int(len(post)), "post_only_contracts": int((post_only["_merge"] == "left_only").sum()),
                 "post_quote_ok": int(post["quote_ok_post"].sum()), "post_keep": int(post["keep_post"].sum())}
    pcols = pkey + ["bid_post", "ask_post", "mid_post", "rel_spread_post", "iv_post", "iv_bid_post", "iv_ask_post",
                    "delta_bs_post", "vega_bs_post", "logm_post", "logm_fwd_post", "inside_bounds_post",
                    "below_euro_lb_post", "vendor_vol_post", "vendor_delta_post"] + \
        [f + "_post" for f in FLAG_ORDER] + ["f_spread_core_post", "quote_ok_post", "keep_post", "keep_core_post",
                                             "n_calls_ok_post", "n_puts_ok_post"]
    post["vendor_vol_post"] = post["vendor_vol_post"].where(post["vendor_vol_post"] > 0)
    sq = pre.merge(post[pcols], on=pkey, how="left", indicator=True)
    sq["post_linked"] = sq["_merge"] == "both"
    sq = sq.drop(columns=["_merge"])
    for c in [f + "_post" for f in FLAG_ORDER] + ["f_spread_core_post", "quote_ok_post", "keep_post", "keep_core_post",
                                                  "inside_bounds_post", "below_euro_lb_post"]:
        sq[c] = sq[c].astype("boolean").fillna(False).astype(bool)
    # a split between d_pre and d_post would change the contract terms; none occurs in the primary sample
    S["post"]["events_with_split_between_pre_post"] = int(sq.loc[sq["split_between_pre_post"], "event_id"].nunique())
    sq.loc[sq["split_between_pre_post"], "post_linked"] = False

    # bins of the pre-registered cuts
    ad = sq["delta_bs"].abs()
    sq["delta_bin"] = np.select([(ad >= 0.15) & (ad < 0.35), (ad >= 0.35) & (ad <= 0.65), (ad > 0.65) & (ad <= 0.85)],
                                [1, 2, 3], default=0)
    sq["dte_bin"] = np.select([sq["dte"] <= 15, sq["dte"] <= 30, sq["dte"] <= 45], [1, 2, 3], default=0)
    sq["is_call"] = sq["call_put"] == "Call"
    sq = sq.sort_values(["event_id", "expiration", "call_put", "strike"]).reset_index(drop=True)
    if sq.duplicated(pkey).any():
        raise RuntimeError("duplicated contracts in sample_quotes")

    # ---------------------------------------------------------------- 6. weeklies
    log("weekly (secondary) quotes and settlement")
    wk = raw[raw["leg"] == "wk"][base_cols].merge(meta[meta["sample"] == "secondary"], on=["event_id", "expiration"],
                                                  how="left")
    wk = compute_leg(wk, wk["S_pre"].to_numpy(), wk["r"].to_numpy(), wk["q"].to_numpy(), wk["T"].to_numpy())
    wk = add_flags(wk)
    wexp = meta[meta["sample"] == "secondary"][["event_id", "expiration", "act_symbol", "d_pre", "E"]].drop_duplicates()
    wset = settlement(wexp, ev)
    wk = wk.merge(wset.drop(columns=["act_symbol", "d_pre", "E"]), on=["event_id", "expiration"], how="left")
    callm = wk["call_put"] == "Call"
    wk["payoff"] = np.where(callm, np.maximum(wk["settle_spot_adj"] - wk["strike"], 0.0),
                            np.maximum(wk["strike"] - wk["settle_spot_adj"], 0.0))
    wk.loc[wk["settle_spot_adj"].isna(), "payoff"] = np.nan
    wk["log_move_to_settle"] = np.log(wk["settle_spot_adj"] / wk["S_pre"])
    ad = wk["delta_bs"].abs()
    wk["delta_bin"] = np.select([(ad >= 0.15) & (ad < 0.35), (ad >= 0.35) & (ad <= 0.65), (ad > 0.65) & (ad <= 0.85)],
                                [1, 2, 3], default=0)
    wk["is_call"] = callm
    wk = wk.sort_values(["event_id", "expiration", "call_put", "strike"]).reset_index(drop=True)
    if wk.duplicated(pkey).any():
        raise RuntimeError("duplicated contracts in sample_weekly")
    S["weekly_settlement"] = {
        "cells_failing_spot_screen": SETTLE_INFO.get("cells_failing_spot_screen", []),
        "event_expirations_by_source": wset["settle_source"].value_counts().to_dict(),
        "event_expirations_with_split_in_life": int(wset["split_in_life"].sum()),
        "event_expirations_without_quotes": int(len(wexp) - wk[["event_id", "expiration"]].drop_duplicates().shape[0]),
    }
    eff_dates = pd.DatetimeIndex(snap.loc[~snap["is_redundant"], "effective_date"]).values.astype("datetime64[ns]")
    nn = wset[wset["settle_source"] == "none"]
    prev = TD_VALUES[tdidx(nn["expiration"]) - 1]
    no_snap = ~np.isin(nn["exp_eff"].values.astype("datetime64[ns]"), eff_dates) & ~np.isin(prev, eff_dates)
    S["weekly_settlement"].update({
        "none_total": int(len(nn)), "none_no_snapshot_either_day": int(no_snap.sum()),
        "none_by_year": {str(y): int(n) for y, n in nn["expiration"].dt.year.value_counts().sort_index().items()}})

    # ---------------------------------------------------------------- funnel
    log("funnel, tables, figure")
    dev_q = sq["is_dev"].to_numpy()

    def c3(mask, frame=sq, unit="quotes"):
        mask = np.asarray(mask, dtype=bool)
        d = frame["is_dev"].to_numpy().astype(bool)
        if unit == "quotes":
            return {"dev": int((mask & d).sum()), "holdout": int((mask & ~d).sum()), "all": int(mask.sum())}
        e = frame.loc[mask, ["event_id", "is_dev"]].drop_duplicates("event_id")
        return {"dev": int(e["is_dev"].sum()), "holdout": int((~e["is_dev"]).sum()), "all": int(len(e))}

    def e3(mask_ev):
        m = np.asarray(mask_ev, dtype=bool)
        d = ev["is_dev"].to_numpy()
        return {"dev": int((m & d).sum()), "holdout": int((m & ~d).sum()), "all": int(m.sum())}

    cal = to_ns(pd.read_parquet(kd.DATA_DERIVED / "sample_calendar_clean.parquet", columns=["E"]), ["E"])
    cd = (cal["E"] <= DEV_END).to_numpy()
    prim_use = ex[(ex["sample"] == "primary") & ex["use"]]
    kept_pairs = sq.loc[sq["keep"], ["event_id", "expiration", "is_dev"]].drop_duplicates(["event_id", "expiration"])
    kept_firms = sq.loc[sq["keep"], ["firm_id", "is_dev"]]
    F = {"events": {
        "cleaned": {"dev": int(cd.sum()), "holdout": int((~cd).sum()), "all": int(len(cal))},
        "matched": e3(np.ones(len(ev), dtype=bool)),
        "spot_both": e3(ev["has_spot_pre"] & ev["has_spot_post"]),
        "parity_ok": e3(ev["parity_ok"]),
        "spot_screen_ok": e3(ev["parity_ok"] & ev["spot_screen_ok"]),
        "in_sample": e3(ev["in_sample"]),
        "event_exp": {"dev": int(prim_use["is_dev"].sum()), "holdout": int((~prim_use["is_dev"]).sum()),
                      "all": int(len(prim_use))},
        "with_quotes": c3(np.ones(len(sq), dtype=bool), unit="events"),
        "with_kept": c3(sq["keep"], unit="events"),
        "event_exp_kept": {"dev": int(kept_pairs["is_dev"].sum()), "holdout": int((~kept_pairs["is_dev"]).sum()),
                           "all": int(len(kept_pairs))},
        "firms_kept": {"dev": int(kept_firms.loc[kept_firms["is_dev"], "firm_id"].nunique()),
                       "holdout": int(kept_firms.loc[~kept_firms["is_dev"], "firm_id"].nunique()),
                       "all": int(kept_firms["firm_id"].nunique())},
    }}
    steps = {"pulled": {"quotes": c3(np.ones(len(sq), dtype=bool)),
                        "events": c3(np.ones(len(sq), dtype=bool), unit="events")}}
    cum = np.ones(len(sq), dtype=bool)
    for f in FLAG_ORDER:
        cum = cum & sq[f].to_numpy()
        steps[f] = {"quotes": c3(cum), "events": c3(cum, unit="events")}
    assert (cum == sq["keep"].to_numpy()).all()
    # quotes failing each filter on its own (not cumulative), for the notes
    single = {f: c3(~sq[f].to_numpy()) for f in FLAG_ORDER}
    pre4 = sq["f_bid"] & sq["f_ask"] & sq["f_spread"] & sq["f_mid"]
    memo = {
        "core": {"quotes": c3(sq["keep_core"]), "events": c3(sq["keep_core"], unit="events")},
        "linked": {"quotes": c3(sq["keep"] & sq["post_linked"]),
                   "events": c3(sq["keep"] & sq["post_linked"], unit="events")},
        "post_ok": {"quotes": c3(sq["keep"] & sq["post_linked"] & sq["quote_ok_post"]),
                    "events": c3(sq["keep"] & sq["post_linked"] & sq["quote_ok_post"], unit="events")},
        "own_side": {"quotes": c3(sq["keep_own_side"]), "events": c3(sq["keep_own_side"], unit="events")},
        "below_lb_put": {"quotes": c3(pre4 & sq["below_euro_lb"] & ~sq["is_call"])},
        "below_lb_call": {"quotes": c3(pre4 & sq["below_euro_lb"] & sq["is_call"])},
        "below_lb_put_any": {"quotes": c3(sq["below_euro_lb"] & ~sq["is_call"])},
        "below_lb_call_any": {"quotes": c3(sq["below_euro_lb"] & sq["is_call"])},
        "above_ub_any": {"quotes": c3(sq["above_euro_ub"])},
    }
    F["quotes"] = {"steps": steps, "memo": memo, "fail_single_filter": single}
    wd = wk["is_dev"].to_numpy()
    settled = wk["keep"] & wk["settle_validated"]
    wpairs = meta[meta["sample"] == "secondary"]
    F["weekly"] = {
        "event_exp": {"dev": int(wpairs["is_dev"].sum()), "holdout": int((~wpairs["is_dev"]).sum()), "all": int(len(wpairs))},
        "pulled": {"quotes": c3(np.ones(len(wk), dtype=bool), wk), "events": c3(np.ones(len(wk), dtype=bool), wk, "events")},
        "kept": {"quotes": c3(wk["keep"], wk), "events": c3(wk["keep"], wk, "events")},
        "kept_settled": {"quotes": c3(settled, wk), "events": c3(settled, wk, "events")},
        "kept_core": {"quotes": c3(wk["keep_core"], wk)},
    }
    S["funnel"] = F
    write_funnel_tex(F)

    # ---------------------------------------------------------------- by-year summary
    k = sq[sq["keep"]]
    ev_kept_ids = k["event_id"].unique()
    evk = ev[ev["event_id"].isin(ev_kept_ids)].copy()
    # shortest kept expiration per event: its ATM IV and straddle move at d_pre
    sk = (k[["event_id", "expiration", "atm_iv_pre", "straddle_implied_move_pre"]].drop_duplicates(["event_id", "expiration"])
          .sort_values(["event_id", "expiration"]).groupby("event_id").first().reset_index())
    evk = evk.merge(sk[["event_id", "atm_iv_pre", "straddle_implied_move_pre"]], on="event_id", how="left")

    def yrow(label, qmask, emask):
        kk = k[qmask]
        ee = evk[emask]
        return {"label": label, "events": int(ee["event_id"].nunique()), "firms": int(kk["firm_id"].nunique()),
                "kept_quotes": int(len(kk)), "median_dte": float(kk["dte"].median()),
                "median_spread_pct": float(100 * kk["rel_spread"].median()),
                "median_atm_iv_pct": float(100 * ee["atm_iv_pre"].median()),
                "median_straddle_pct": float(100 * ee["straddle_implied_move_pre"].median()),
                "median_abs_move_pct": float(100 * ee["abs_realized_move"].median())}

    Y = [yrow(str(y), k["year"] == y, evk["year"] == y) for y in range(2020, 2026)]
    Y.append(yrow("Development", k["is_dev"], evk["is_dev"]))
    Y.append(yrow("Holdout", ~k["is_dev"], ~evk["is_dev"]))
    Y.append(yrow("All", np.ones(len(k), dtype=bool), np.ones(len(evk), dtype=bool)))
    S["by_year"] = Y
    write_summary_tex(Y)

    # ---------------------------------------------------------------- descriptive extras
    per_ev = k.groupby("event_id").size()
    per_pair = k.groupby(["event_id", "expiration"]).size()
    S["kept_sample"] = {
        "quotes": int(len(k)), "calls": int(k["is_call"].sum()), "puts": int((~k["is_call"]).sum()),
        "events": int(len(per_ev)), "event_expirations": int(len(per_pair)),
        "kept_quotes_per_event_median": float(per_ev.median()),
        "kept_quotes_per_event_expiration_median": float(per_pair.median()),
        "events_with_two_kept_expirations": int((k.groupby("event_id")["expiration"].nunique() >= 2).sum()),
        "by_delta_bin": {str(b): int(n) for b, n in k["delta_bin"].value_counts().sort_index().items()},
        "by_dte_bin": {str(b): int(n) for b, n in k["dte_bin"].value_counts().sort_index().items()},
        "by_when_kind": {str(b): int(n) for b, n in k.drop_duplicates("event_id")["when_kind"].value_counts().items()},
        "monthly_share_of_kept_pairs": float(k.drop_duplicates(["event_id", "expiration"])["is_monthly"].mean()),
        "logm_quantiles": {str(p): float(k["logm"].quantile(p)) for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "iv_quantiles": {str(p): float(k["iv"].quantile(p)) for p in (0.01, 0.25, 0.5, 0.75, 0.99)},
        "rel_spread_quantiles": {str(p): float(k["rel_spread"].quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "mid_quantiles": {str(p): float(k["mid"].quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "has_dividend_share": float(k["has_dividend_pre"].mean()),
        "pre_partial_snapshot_events": int(k.loc[k["pre_is_partial_snapshot"], "event_id"].nunique()),
        "post_partial_snapshot_events": int(k.loc[k["post_is_partial_snapshot"], "event_id"].nunique()),
        "when_imputed_events": int(k.loc[k["when_imputed"], "event_id"].nunique()),
        "bid_iv_finite_share": float(np.isfinite(k["iv_bid"]).mean()),
        "post_linked_share": float(k["post_linked"].mean()),
        "post_quote_ok_share": float((k["post_linked"] & k["quote_ok_post"]).mean()),
        "post_keep_share": float((k["post_linked"] & k["keep_post"]).mean()),
        "iv_change_median_kept_linked": float((k["iv_post"] - k["iv"])[k["post_linked"]].median()),
    }
    # composition of the kept events relative to the primary sample (pre-registered tercile variables)
    allev = sq.drop_duplicates("event_id")
    kev = k.drop_duplicates("event_id")
    comp = {}
    for tcol in ("tercile_price", "tercile_past_move", "tercile_vix", "tercile_spread"):
        a = allev[tcol].value_counts().sort_index()
        b = kev[tcol].value_counts().reindex(a.index, fill_value=0)
        comp[tcol] = {str(int(t)): {"events_primary": int(a[t]), "events_kept": int(b[t]),
                                    "kept_share": float(b[t] / a[t])} for t in a.index}
    S["kept_composition_by_tercile"] = comp
    S["kept_composition_by_when"] = {w: {"events_primary": int((allev["when_kind"] == w).sum()),
                                         "events_kept": int((kev["when_kind"] == w).sum())} for w in ("AMC", "BMO")}
    # strike coverage relative to the coverage index
    pulled_strikes = sq.groupby(["event_id", "expiration"])["strike"].nunique()
    cov_strikes = prim_use.set_index(["event_id", "expiration"])["n_strikes_pre"]
    joined = pd.concat([pulled_strikes.rename("pulled"), cov_strikes.rename("coverage")], axis=1)
    S["coverage_consistency"] = {
        "primary_pairs": int(len(cov_strikes)), "pairs_with_quotes": int(joined["pulled"].notna().sum()),
        "pairs_without_quotes": int(joined["pulled"].isna().sum()),
        "pairs_strike_count_equal": int((joined["pulled"] == joined["coverage"]).sum()),
        "median_pulled_minus_coverage": float((joined["pulled"] - joined["coverage"]).median()),
    }

    # ---------------------------------------------------------------- vendor comparison
    S["vendor_comparison"] = {"kept_pre": vendor_compare(sq, sq["keep"].to_numpy()),
                              "all_pre_with_own_iv": vendor_compare(sq, np.isfinite(sq["iv"].to_numpy()))}
    vk = S["vendor_comparison"]["kept_pre"]
    # the same comparison with the own IV re-inverted in calendar time (T = DTE/365), to isolate the time convention
    kk = sq[sq["keep"]]
    iv_cal = iv_vec(kk["mid"].to_numpy(), kk["S_pre"].to_numpy(), kk["strike"].to_numpy(), kk["dte"].to_numpy() / 365.0,
                    kk["r"].to_numpy(), kk["q"].to_numpy(), kk["is_call"].to_numpy())
    vv = kk["vendor_vol"].to_numpy()
    mc = np.isfinite(iv_cal) & np.isfinite(vv)
    S["vendor_comparison"]["kept_pre_calendar_time"] = {
        "n": int(mc.sum()), "pearson": float(np.corrcoef(iv_cal[mc], vv[mc])[0, 1]),
        "median_abs_diff": float(np.median(np.abs(iv_cal[mc] - vv[mc]))),
        "median_diff_own_minus_vendor": float(np.median(iv_cal[mc] - vv[mc]))}
    log(f"  vendor vol vs own IV (kept): corr {vk['pearson']:.4f}, median |diff| {vk['median_abs_diff']:.4f}; "
        f"calendar-time own IV: median |diff| {S['vendor_comparison']['kept_pre_calendar_time']['median_abs_diff']:.4f}")
    # quotes at or below the European lower bound (after the first four filters): where they sit
    lbd = {}
    for side, cm in (("calls", sq["is_call"]), ("puts", ~sq["is_call"])):
        d = sq[pre4 & sq["below_euro_lb"] & cm]
        hs = 0.5 * (d["ask"] - d["bid"])
        lbd[side] = {"n": int(len(d)), "median_logm": float(d["logm"].median()),
                     "share_ask_at_or_above_bound": float((d["ask"] >= d["lb_euro"]).mean()),
                     "median_shortfall_over_half_spread": float(((d["lb_euro"] - d["mid"]) / hs).median()),
                     "share_with_dividend_in_life": float(d["has_dividend_pre"].mean()),
                     "share_inside_delta_range_at_vendor_delta": float(d["vendor_delta"].abs().between(DELTA_LO, DELTA_HI).mean())}
    S["below_euro_lb_diagnostics"] = lbd

    # ---------------------------------------------------------------- write parquet
    drop = ["sample", "lb_euro", "n_strikes_pre"]
    sq_out = sq.drop(columns=[c for c in drop if c in sq.columns])
    sq_out.to_parquet(kd.DATA_DERIVED / "sample_quotes.parquet", index=False)
    wk_out = wk.drop(columns=[c for c in drop if c in wk.columns])
    wk_out.to_parquet(kd.DATA_DERIVED / "sample_weekly.parquet", index=False)
    S["rows"] = {"sample_quotes": int(len(sq_out)), "sample_quotes_columns": int(sq_out.shape[1]),
                 "sample_weekly": int(len(wk_out)), "sample_weekly_columns": int(wk_out.shape[1])}
    log(f"  wrote sample_quotes.parquet ({len(sq_out)} rows) and sample_weekly.parquet ({len(wk_out)} rows)")

    # ---------------------------------------------------------------- checks
    log("checks: re-derivation of random events from raw rows")
    S["rederivation"] = rederive_events(sq, ev, ex)
    S["uniqueness"] = {
        "sample_quotes_duplicated_contracts": int(sq_out.duplicated(pkey).sum()),
        "sample_weekly_duplicated_contracts": int(wk_out.duplicated(pkey).sum()),
        "events_in_quotes_not_in_sample": int((~sq_out["event_id"].isin(ev.loc[ev["in_sample"], "event_id"])).sum()),
        "events_in_weekly_not_in_secondary": int((~wk_out["event_id"].isin(ev.loc[ev["in_secondary"], "event_id"])).sum()),
        "firm_E_pairs_duplicated_in_quotes": int(sq_out.drop_duplicates("event_id").duplicated(["firm_id", "E"]).sum()),
        "event_ids_with_two_symbols": int((sq_out.groupby("event_id")["act_symbol"].nunique() > 1).sum()),
    }
    log(f"  uniqueness: {S['uniqueness']}")

    # ---------------------------------------------------------------- figure
    S["figure"] = make_figure(sq, evk)

    # ---------------------------------------------------------------- macros
    def pct(a, b, nd=1):
        return ff(100.0 * a / b, nd) if b else ""

    st = F["quotes"]["steps"]
    M = {
        "SampEventsInSample": fi(F["events"]["in_sample"]["all"]),
        "SampEventsWithQuotes": fi(F["events"]["with_quotes"]["all"]),
        "SampEventsKept": fi(F["events"]["with_kept"]["all"]),
        "SampEventsKeptDev": fi(F["events"]["with_kept"]["dev"]),
        "SampEventsKeptHold": fi(F["events"]["with_kept"]["holdout"]),
        "SampFirmsKept": fi(F["events"]["firms_kept"]["all"]),
        "SampFirmsKeptDev": fi(F["events"]["firms_kept"]["dev"]),
        "SampFirmsKeptHold": fi(F["events"]["firms_kept"]["holdout"]),
        "SampEventExpPrimary": fi(F["events"]["event_exp"]["all"]),
        "SampEventExpKept": fi(F["events"]["event_exp_kept"]["all"]),
        "SampQuotesPulled": fi(st["pulled"]["quotes"]["all"]),
        "SampQuotesPulledPost": fi(S["post"]["quotes_pulled"]),
        "SampQuotesKept": fi(st["f_strikes"]["quotes"]["all"]),
        "SampQuotesKeptDev": fi(st["f_strikes"]["quotes"]["dev"]),
        "SampQuotesKeptHold": fi(st["f_strikes"]["quotes"]["holdout"]),
        "SampQuotesKeptPct": pct(st["f_strikes"]["quotes"]["all"], st["pulled"]["quotes"]["all"]),
        "SampQuotesCore": fi(memo["core"]["quotes"]["all"]),
        "SampCallsKept": fi(S["kept_sample"]["calls"]), "SampPutsKept": fi(S["kept_sample"]["puts"]),
        "SampZeroBidPct": pct(single["f_bid"]["all"], st["pulled"]["quotes"]["all"]),
        "SampBelowLBPuts": fi(memo["below_lb_put"]["quotes"]["all"]),
        "SampBelowLBCalls": fi(memo["below_lb_call"]["quotes"]["all"]),
        "SampKeptPerEvent": ff(S["kept_sample"]["kept_quotes_per_event_median"], 0),
        "SampKeptPerPair": ff(S["kept_sample"]["kept_quotes_per_event_expiration_median"], 0),
        "SampPostLinkedPct": ff(100 * S["kept_sample"]["post_linked_share"]),
        "SampPostOkPct": ff(100 * S["kept_sample"]["post_quote_ok_share"]),
        "SampPostKeepPct": ff(100 * S["kept_sample"]["post_keep_share"]),
        "SampVendorCorr": ff(vk["pearson"], 3),
        "SampVendorMedAbsDiff": ff(100 * vk["median_abs_diff"], 2),
        "SampVendorMedDiff": ff(100 * vk["median_diff_own_minus_vendor"], 2),
        "SampVendorDeltaCorr": ff(vk["delta_pearson"], 3),
        "SampMedianDTE": ff(Y[-1]["median_dte"], 0),
        "SampMedianSpread": ff(Y[-1]["median_spread_pct"]),
        "SampMedianATMIV": ff(Y[-1]["median_atm_iv_pct"]),
        "SampMedianStraddle": ff(Y[-1]["median_straddle_pct"]),
        "SampMedianAbsMove": ff(Y[-1]["median_abs_move_pct"]),
        "SampWeeklyEventExp": fi(F["weekly"]["event_exp"]["all"]),
        "SampWeeklyQuotesPulled": fi(F["weekly"]["pulled"]["quotes"]["all"]),
        "SampWeeklyQuotesKept": fi(F["weekly"]["kept"]["quotes"]["all"]),
        "SampWeeklyEventsKept": fi(F["weekly"]["kept"]["events"]["all"]),
        "SampWeeklySettledPct": pct(F["weekly"]["kept_settled"]["quotes"]["all"], F["weekly"]["kept"]["quotes"]["all"]),
        "SampCheckEvents": str(N_CHECK_EVENTS),
        "SampCheckMaxIVDiff": sci(max((o['max_abs_iv_diff'] or 0.0) for o in S['rederivation']['events'])),
    }
    S["macros"] = M
    write_macros(M)

    # ---------------------------------------------------------------- notes
    S["runtime_s"] = round(time.time() - T0, 1)
    write_notes(S)
    S["log"] = LOG
    kd.write_json(kd.OUTPUT_DIR / "sample_summary.json", S)
    part = kd.OUTPUT_DIR / "sample_summary_partial.json"
    if part.exists():
        part.unlink()
    log(f"done in {S['runtime_s']}s")


def write_notes(S: dict) -> None:
    F = S["funnel"]
    E, Q, W = F["events"], F["quotes"], F["weekly"]
    st, mm, sg = Q["steps"], Q["memo"], Q["fail_single_filter"]
    ks, vc = S["kept_sample"], S["vendor_comparison"]["kept_pre"]
    va = S["vendor_comparison"]["all_pre_with_own_iv"]
    vcal = S["vendor_comparison"]["kept_pre_calendar_time"]
    lbd = S["below_euro_lb_diagnostics"]
    wsn = S["weekly_settlement"]

    def t3(d):
        return f"{d['all']:,} ({d['dev']:,} development / {d['holdout']:,} holdout)"

    L = ["# Option-quote sample of the main study (generated by code/scripts/sample_quotes.py)", "",
         "All numbers are read from output/sample_summary.json; the LaTeX macros are in tables/sample_macros.tex "
         "(`\\input{tables/sample_macros}` before use). Development = announcements 2020-01-22..2021-12-31, holdout = "
         "2022-01-01..2025-04-22.", "",
         "## 1. Starting point", "",
         f"* The event sample (code/scripts/sample_events.py) has {t3(E['cleaned'])} cleaned announcements, of which "
         f"{t3(E['matched'])} are matched to a pre-event snapshot d_pre and a post-event snapshot d_post (within 3 "
         f"trading days of the announcement boundary), {t3(E['parity_ok'])} have a parity-implied spot that passes the "
         f"tolerance rule on both dates, {t3(E['spot_screen_ok'])} of these also pass the spot-consistency screen "
         f"(no spot more than a factor of three above or below both neighboring parity spots of the ticker), and "
         f"{t3(E['in_sample'])} have at least one primary expiration (5 to 45 "
         f"calendar days to expiration at d_pre, quoted at both d_pre and d_post, expiring after the announcement). "
         f"These are {E['event_exp']['all']:,} (event, expiration) pairs.",
         f"* Snapshot labels: the database `date` column is a snapshot label; a weekend- or holiday-dated label carries "
         f"the previous trading day's quotes. For every event, date_label_pre and date_label_post were checked against "
         f"data/derived/snapshots.parquet: each is a snapshot label whose effective trading date equals d_pre / d_post, "
         f"and none is a redundant holiday or weekend copy "
         f"({S['label_check']['pre']['label_differs_from_effective_date']:,} pre-event and "
         f"{S['label_check']['post']['label_differs_from_effective_date']:,} post-event labels differ from their "
         f"effective date; {S['label_check']['pre']['partial_snapshot']:,} matched events use a partial snapshot at "
         f"d_pre and {S['label_check']['post']['partial_snapshot']:,} at d_post, in which the symbol is nevertheless "
         f"quoted).", "",
         "## 2. Pulling the quotes", "",
         f"* A key table of (snapshot label, symbol, expiration, event, leg) rows was joined to the options database "
         f"once per calendar year of the label (duckdb): {S['keys'].get('pre', 0):,} pre-event and "
         f"{S['keys'].get('post', 0):,} post-event keys for the primary expirations and {S['keys'].get('wk', 0):,} keys "
         f"for the earnings-week weeklies. The join returned {S['pull']['rows_by_leg'].get('pre', 0):,} pre-event, "
         f"{S['pull']['rows_by_leg'].get('post', 0):,} post-event and {S['pull']['rows_by_leg'].get('wk', 0):,} weekly "
         f"quotes (calls and puts, all strikes); no contract appears twice.",
         f"* {S['coverage_consistency']['pairs_without_quotes']:,} of the {S['coverage_consistency']['primary_pairs']:,} "
         f"primary pairs return no quote; for {S['coverage_consistency']['pairs_strike_count_equal']:,} pairs the "
         f"number of strikes pulled equals the strike count of the coverage index.",
         "* The vendor columns `vol` and `delta` are kept only for the comparison in Section 7 below; no model uses them. "
         "Their failed-inversion sentinels (-1 in 2019-2023, 0 from 2024) are set to missing.", "",
         "## 3. Quote-level quantities", "",
         "* mid = (bid + ask)/2; relative spread = (ask - bid)/mid.",
         "* Implied volatility: European Black-Scholes, inverted by vectorized bisection (64 halvings of the bracket "
         "[0.0001, 10]) from the mid, from the bid (when positive) and from the ask. Inputs: S = parity-implied spot of "
         "the snapshot, r = 1-month Treasury of that date (continuously compounded use of the quoted decimal yield), "
         "q = dividend yield of the option's life from sample_expirations (zero unless an ex-dividend date falls in "
         "the option's life; then q = D/(S T)), T = trading days from the snapshot to expiration divided by 252. The "
         "options are American; the European inversion is a quoting convention (it defines the implied-volatility "
         "units, the delta used by the filters and the vega used to convert price errors), not a pricing model.",
         "* BS delta and vega at the own implied volatility; log-moneyness ln(K/S) and ln(K/F) with F = S e^{(r-q)T}.", "",
         "## 4. Filters (flags; keep = all of them)", "",
         f"Applied cumulatively in this order to the {st['pulled']['quotes']['all']:,} pre-event quotes "
         f"({st['pulled']['events']['all']:,} events):", ""]
    names = {"f_bid": "bid > 0", "f_ask": "ask > bid", "f_spread": "relative spread <= 20%", "f_mid": "mid >= $0.20",
             "f_ivcomp": "mid strictly inside the European no-arbitrage bounds (IV computable)",
             "f_ivrange": "implied volatility in (0.05, 3)", "f_delta": "0.15 <= |delta_BS| <= 0.85 at the own IV",
             "f_strikes": ">= 2 strikes per side (calls and puts) per (event, expiration) after all other filters"}
    for f in FLAG_ORDER:
        L.append(f"* {names[f]}: {st[f]['quotes']['all']:,} quotes left ({st[f]['quotes']['dev']:,} dev / "
                 f"{st[f]['quotes']['holdout']:,} holdout) in {st[f]['events']['all']:,} events; failing this filter "
                 f"on its own: {sg[f]['all']:,} quotes.")
    L += ["",
          f"* Kept: {st['f_strikes']['quotes']['all']:,} quotes ({ks['calls']:,} calls, {ks['puts']:,} puts) in "
          f"{E['with_kept']['all']:,} events ({E['with_kept']['dev']:,} dev / {E['with_kept']['holdout']:,} holdout), "
          f"{E['event_exp_kept']['all']:,} (event, expiration) pairs and {E['firms_kept']['all']:,} firms. Median "
          f"{ks['kept_quotes_per_event_median']:.0f} kept quotes per event and "
          f"{ks['kept_quotes_per_event_expiration_median']:.0f} per pair; {ks['events_with_two_kept_expirations']:,} events "
          f"have two or more kept expirations.",
          f"* Core flag (kept and relative spread <= 10%): {mm['core']['quotes']['all']:,} quotes in "
          f"{mm['core']['events']['all']:,} events.",
          f"* The strikes rule binds hard: {st['f_delta']['events']['all']:,} events have a quote passing every "
          f"quote-level filter, {st['f_strikes']['events']['all']:,} keep at least one (event, expiration) pair with two "
          f"or more such strikes on both the call and the put side. Applying the rule to the quote's own side only "
          f"(flag keep_own_side, a sensitivity, not used by keep) would leave {mm['own_side']['quotes']['all']:,} quotes "
          f"in {mm['own_side']['events']['all']:,} events.",
          "* Composition: the relative-spread filter removes most quotes of low-priced and illiquid names, so the kept "
          "sample tilts toward higher-priced firms. Share of primary-sample events that keep at least one quote, by "
          "development-sample tercile (1 = low): " + "; ".join(
              f"{t.replace('tercile_', '')} " + ", ".join(f"{kk} {100 * vv['kept_share']:.0f}%" for kk, vv in d.items())
              for t, d in S["kept_composition_by_tercile"].items()) + ".",
          f"* European lower bound: among quotes passing the first four filters, {mm['below_lb_put']['quotes']['all']:,} "
          f"puts and {mm['below_lb_call']['quotes']['all']:,} calls have a mid at or below the European lower bound "
          f"(discounted intrinsic value), so no European implied volatility exists. They are deep in the money "
          f"(median ln(K/S) {lbd['puts']['median_logm']:.2f} for puts, {lbd['calls']['median_logm']:.2f} for calls) and "
          f"sit close to the bound: the median shortfall of the mid below the bound is "
          f"{lbd['puts']['median_shortfall_over_half_spread']:.2f} (puts) and "
          f"{lbd['calls']['median_shortfall_over_half_spread']:.2f} (calls) of the half-spread, and the ask is at or "
          f"above the bound for {100 * lbd['puts']['share_ask_at_or_above_bound']:.1f}% of the puts and "
          f"{100 * lbd['calls']['share_ask_at_or_above_bound']:.1f}% of the calls. For puts a mid below the European "
          f"bound is what an early-exercise premium allows; "
          f"{100 * lbd['puts']['share_with_dividend_in_life']:.0f}% of these puts and "
          f"{100 * lbd['calls']['share_with_dividend_in_life']:.0f}% of these calls have an ex-dividend date in the "
          f"option's life. By the vendor's delta only {100 * lbd['puts']['share_inside_delta_range_at_vendor_delta']:.0f}% "
          f"(puts) and {100 * lbd['calls']['share_inside_delta_range_at_vendor_delta']:.0f}% (calls) would pass the "
          f"delta filter, so the bound check removes few quotes the delta filter would keep. "
          f"They are flagged (`below_euro_lb`) and fail `f_ivcomp`. Over all pulled quotes the counts are "
          f"{mm['below_lb_put_any']['quotes']['all']:,} puts and {mm['below_lb_call_any']['quotes']['all']:,} calls; "
          f"{mm['above_ub_any']['quotes']['all']:,} "
          f"quotes are at or above the upper bound.",
          f"* Pre-registered cut bins are stored with every quote: delta_bin (|delta| 0.15-0.35, 0.35-0.65, 0.65-0.85 -> "
          f"1, 2, 3; kept counts {ks['by_delta_bin']}) and dte_bin (5-15, 16-30, 31-45 days -> 1, 2, 3; kept counts "
          f"{ks['by_dte_bin']}).", "",
          "## 5. Post-event link", "",
          f"* {S['post']['quotes_pulled']:,} post-event quotes were pulled for the same (event, expiration) pairs; "
          f"{S['post']['post_only_contracts']:,} of them are contracts not quoted at d_pre and are not used. Each "
          f"pre-event quote is linked to the same contract (expiration, strike, call/put) at d_post; the post-event IV "
          f"uses S_post, the 1-month rate on d_post, q_post and T_post (trading days from d_post to expiration / 252), "
          f"and the same flags are evaluated at d_post (suffix _post; the strikes-per-side rule is counted over all "
          f"post-event quotes of the pair).",
          f"* Of the kept pre-event quotes, {100 * ks['post_linked_share']:.1f}% have the same contract quoted at d_post, "
          f"{100 * ks['post_quote_ok_share']:.1f}% have a post-event quote passing all quote filters and "
          f"{100 * ks['post_keep_share']:.1f}% pass all filters including the strikes rule at d_post. Median change in "
          f"implied volatility from d_pre to d_post on linked kept quotes: "
          f"{100 * ks['iv_change_median_kept_linked']:.1f} vol points (consistent with the announcement variance "
          f"leaving the option's remaining life).",
          f"* No primary event has a split between d_pre and d_post "
          f"({S['post']['events_with_split_between_pre_post']} events), so the same strike is the same contract.", "",
          "## 6. Secondary sample: earnings-week weeklies", "",
          f"* {W['event_exp']['all']:,} (event, weekly expiration) pairs (expirations within 7 calendar days after the "
          f"announcement that are quoted at d_pre but are not primary): {W['pulled']['quotes']['all']:,} pre-event "
          f"quotes, {W['kept']['quotes']['all']:,} kept by the same filters in {W['kept']['events']['all']:,} events.",
          f"* Settlement spot at expiration, by source (pairs): {S['weekly_settlement']['event_expirations_by_source']}. "
          f"Order of preference: parity spot of the expiration-day snapshot passing the tolerance rule of the event "
          f"spots (>= 2 valid call-put pairs and dispersion x S <= max(1% S, 2 x the exact ATM half-spread of the "
          f"parity pairs)); the same for the snapshot one trading day earlier; the DoltHub close (60 symbols); the "
          f"expiration-day parity spot that fails the rule (flagged, settle_validated = False); otherwise missing: of "
          f"the {wsn['none_total']} pairs without a settlement spot, {wsn['none_no_snapshot_either_day']} have no "
          f"snapshot on the expiration day or the trading day before (by year {wsn['none_by_year']}) and the others "
          f"are not quoted on those days. settle_parity_ok_1pct records the plain 1% rule. "
          f"{W['kept_settled']['quotes']['all']:,} kept quotes have a validated settlement spot.",
          f"* Payoff max(S_T - K, 0) or max(K - S_T, 0) with S_T in pre-split units "
          f"({S['weekly_settlement']['event_expirations_with_split_in_life']} pairs have a split in the option's life).", "",
          "## 7. Checks", "",
          f"* Re-derivation from raw rows of {len(S['rederivation']['events'])} randomly drawn events (seed {SEED}) "
          f"with an independent scalar implementation (Brent implied volatility and closed-form Greeks from "
          f"kousej.bench, per-row filter logic): all passed = {S['rederivation']['all_passed']}."]
    for o in S["rederivation"]["events"]:
        L.append(f"  * event {o['event_id']} ({o['act_symbol']}, {o['E']}, {o['when_kind']}; labels "
                 f"{o['date_label_pre']} / {o['date_label_post']}): {o['raw_rows_pre']} raw pre-event rows = "
                 f"{o['sample_rows']} sample rows (same contracts: {o['contract_sets_equal']}), kept "
                 f"{o['kept_sample']} = {o['kept_reference']}, max |mid diff| {o['max_abs_mid_diff']}, max |IV diff| "
                 f"{o['max_abs_iv_diff']}, max |delta diff| {o['max_abs_delta_diff']}, linked post rows "
                 f"{o['post_linked_in_sample']} = {o['pre_rows_with_post_contract_raw']}, max |post IV diff| "
                 f"{o['max_abs_iv_post_diff']}.")
    L += [f"* Own implied volatility against the vendor `vol` column, kept quotes (n = {vc['n']:,}; vendor value "
          f"missing for {vc['n_vendor_missing']:,}): Pearson correlation {vc['pearson']:.4f}, Spearman "
          f"{vc['spearman']:.4f}, median absolute difference {100 * vc['median_abs_diff']:.2f} vol points (90th "
          f"percentile {100 * vc['p90_abs_diff']:.2f}), median own minus vendor {100 * vc['median_diff_own_minus_vendor']:.2f} "
          f"vol points, median ratio {vc['median_ratio_own_over_vendor']:.4f}. Delta: correlation "
          f"{vc['delta_pearson']:.4f}, median absolute difference {vc['delta_median_abs_diff']:.4f}. Re-inverting the "
          f"own IV in calendar time (T = DTE/365) moves the median difference to "
          f"{100 * vcal['median_diff_own_minus_vendor']:.2f} vol points and the median absolute difference to "
          f"{100 * vcal['median_abs_diff']:.2f} (correlation {vcal['pearson']:.4f}), consistent with the vendor quoting "
          f"implied volatility in calendar time; most of the gap is that convention, the rest reflects the spot (the "
          f"vendor's underlying price against the parity-implied spot) and the rate and dividend inputs. All "
          f"pre-event quotes with an own IV: "
          f"n = {va['n']:,}, correlation {va['pearson']:.4f}, median absolute difference {100 * va['median_abs_diff']:.2f} "
          f"vol points.",
          f"* Uniqueness: {S['uniqueness']}; event table: {S['event_uniqueness']}.", "",
          "## 8. By-year summary (tables/sample_summary.tex)", ""]
    for y in S["by_year"]:
        L.append(f"* {y['label']}: {y['events']:,} events, {y['firms']:,} firms, {y['kept_quotes']:,} kept quotes, "
                 f"median DTE {y['median_dte']:.0f}, median relative spread {y['median_spread_pct']:.1f}%, median ATM "
                 f"IV {y['median_atm_iv_pct']:.1f}%, median straddle-implied move {y['median_straddle_pct']:.1f}%, "
                 f"median |realized move| {y['median_abs_move_pct']:.1f}%.")
    epq = S["figure"]["events_per_quarter"]
    try:
        import json
        sev = json.load(open(kd.OUTPUT_DIR / "sample_events_summary.json", "r", encoding="utf-8"))
        gap = sev["calendar_funnel"].get("events_in_2024_07_29_gap_unmatched")
    except Exception:  # noqa: BLE001
        gap = None
    L += ["", "## 9. Figure (figures/fig_sample.pdf)", "",
          "* (a) Events with at least one kept quote per announcement quarter, development (2020-2021) and holdout "
          f"(2022 on) shaded differently; the smallest full quarters are 2020Q2 ({epq.get('2020Q2')}) and 2024Q3 "
          f"({epq.get('2024Q3')}; the database has no snapshots from 2024-07-29 to 2024-08-09, and "
          f"{gap if gap is not None else 'several'} announcements in that window could not be matched), and 2025Q2 "
          f"({epq.get('2025Q2')}) covers 1 to 22 April only.",
          "* (b) Kept quotes by the pre-registered |delta| bins (rows) and DTE bins (columns), in thousands.",
          "* (c) Distribution of ln(K/S_pre) of kept calls and puts (the delta filter keeps strikes within about "
          f"+/-0.2 of the spot: 1st and 99th percentiles {ks['logm_quantiles']['0.01']:.2f} and "
          f"{ks['logm_quantiles']['0.99']:.2f})."]
    L += ["", "## 10. Files", "",
          "* data/derived/sample_quotes.parquet: one row per pre-event quote of the primary expirations (all quotes, "
          "with flags; use `keep`), event metadata (event_id, firm_id, act_symbol, E, when_kind, is_dev, is_holdout, "
          "year, quarter, terciles, S_pre, S_post, r, r_post, q, q_post, T, T_post, dte, dte_post, exp_rank_pre, "
          "is_monthly, atm_iv_pre, atm_iv_post), quote fields (mid, rel_spread, iv, iv_bid, iv_ask, delta_bs, vega_bs, "
          "logm, logm_fwd, vendor_vol, vendor_delta), flags (f_*, quote_ok, keep, keep_core, below_euro_lb) and the "
          "linked post-event fields (suffix _post, post_linked).",
          "* data/derived/sample_weekly.parquet: the same for the weekly expirations at d_pre, plus settle_spot, "
          "settle_spot_adj, settle_source, settle_validated, settle_date, settle_lag_tdays, split_in_life, payoff, "
          "log_move_to_settle.",
          "* data/derived/cache_sample_quotes/raw_<year>.parquet: the raw pulled rows (re-used on re-runs; "
          "`--force-pull` refreshes them).",
          f"* Runtime {S['runtime_s']:.0f} s."]
    (kd.OUTPUT_DIR / "sample_notes.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
