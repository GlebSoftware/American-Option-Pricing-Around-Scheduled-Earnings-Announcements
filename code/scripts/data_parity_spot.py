"""data_parity_spot.py -- parity-implied spot and ATM implied volatility per snapshot.

For every non-redundant snapshot date d (see data/derived/snapshots.parquet) and symbol:
  * pairs = strikes with both a call and a put quote with bid > 0 and ask > bid, in expirations
    with DTE >= 1 calendar day measured from the EFFECTIVE trading date of the snapshot;
  * the nearest expiration with >= 2 valid pairs is used; among its pairs the 3 nearest the
    money (smallest |C_mid - P_mid|) give S_k = C_mid - P_mid + K e^{-rT}; S_parity = median(S_k),
    dispersion = (max S_k - min S_k) / median(S_k); n_pairs_valid = pairs in that expiration;
    parity_ok = n_pairs_valid >= 2 and dispersion <= 1% (the filter in PLAN.md);
  * r = 1-month Treasury CMT (decimal p.a.) on the effective date (DoltHub us_treasury, FRED DGS1MO
    fallback, forward-filled), T = DTE/365 (calendar-day convention for quotes), q = 0;
  * ATM implied volatility for every expiration of the symbol: strike nearest S_parity, Black-Scholes
    (European) bisection on the call mid and on the put mid separately; atm_iv = mean of the valid
    ones; the vendor's 'vol' at the same strike is stored for comparison.
Early-exercise premia and dividends are ignored in the parity relation (American quotes); the
dispersion statistic and the OHLCV cross-check (data_ohlcv_subset.py) measure the consequence.

Outputs: data/derived/parity_spot.parquet, data/derived/atm_iv.parquet, output/parity_runtime.json.
Parallel over dates with multiprocessing (one duckdb connection per task, date-filtered scan).
Run:  python code/scripts/data_parity_spot.py [--workers 10] [--limit N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

N_ATM_PAIRS = 3
MIN_PAIRS = 2
DISP_MAX = 0.01

_RATES: dict = {}
_SNAP: dict = {}


def _init(rates: dict, snap: dict) -> None:
    global _RATES, _SNAP
    _RATES, _SNAP = rates, snap


def process_date(date_str: str):
    t0 = time.time()
    import duckdb

    date = pd.Timestamp(date_str)
    eff, _ = _SNAP[date_str]
    eff = pd.Timestamp(eff)
    r = float(_RATES[eff.strftime("%Y-%m-%d")])
    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET enable_progress_bar=false")
    df = con.execute(
        f"SELECT act_symbol, expiration, strike, call_put, bid, ask, vol FROM {kd.opt_scan()} WHERE date = ?",
        [date.to_pydatetime().date()]).df()
    con.close()
    t_read = time.time() - t0
    df["expiration"] = pd.to_datetime(df["expiration"])
    df["dte"] = (df["expiration"] - eff).dt.days
    df = df[df["dte"] >= 1].copy()
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["valid"] = (df["bid"] > 0) & (df["ask"] > df["bid"])
    base = ["act_symbol", "expiration", "strike"]
    calls = df[df["call_put"] == "Call"][base + ["dte", "mid", "valid", "vol"]]
    puts = df[df["call_put"] == "Put"][base + ["mid", "valid", "vol"]]
    pairs = calls.merge(puts, on=base, suffixes=("_c", "_p"))
    pv = pairs[pairs["valid_c"] & pairs["valid_p"]].copy()
    empty_par = pd.DataFrame()
    empty_iv = pd.DataFrame()
    if pv.empty:
        return empty_par, empty_iv, {"date": date_str, "t_read": t_read, "t_total": time.time() - t0}
    cnt = pv.groupby(["act_symbol", "expiration"]).size().rename("n_pairs_valid").reset_index()
    elig = cnt[cnt["n_pairs_valid"] >= MIN_PAIRS].sort_values(["act_symbol", "expiration"])
    first = elig.groupby("act_symbol", as_index=False).first()  # nearest eligible expiration
    sel = pv.merge(first, on=["act_symbol", "expiration"])
    sel["T"] = sel["dte"] / 365.0
    sel["S_k"] = sel["mid_c"] - sel["mid_p"] + sel["strike"] * np.exp(-r * sel["T"])
    sel["atm_dist"] = (sel["mid_c"] - sel["mid_p"]).abs()
    s_all = sel.groupby("act_symbol")["S_k"].median().rename("S_all_pairs_median")
    sel = sel.sort_values(["act_symbol", "atm_dist", "strike"])
    top = sel.groupby("act_symbol").head(N_ATM_PAIRS)
    g = top.groupby("act_symbol")
    par = g.agg(S_parity=("S_k", "median"), S_min=("S_k", "min"), S_max=("S_k", "max"),
                n_pairs_used=("S_k", "size"), expiration_used=("expiration", "first"),
                dte_used=("dte", "first"), n_pairs_valid=("n_pairs_valid", "first"),
                strike_atm_lo=("strike", "min"), strike_atm_hi=("strike", "max")).reset_index()
    par = par.merge(s_all.reset_index(), on="act_symbol", how="left")
    par["dispersion"] = (par["S_max"] - par["S_min"]) / par["S_parity"]
    par["parity_ok"] = (par["n_pairs_valid"] >= MIN_PAIRS) & (par["dispersion"] <= DISP_MAX) & (par["S_parity"] > 0)
    par["r_1m"] = r
    par.insert(0, "effective_date", eff)
    par.insert(0, "date", date)

    # ---- ATM implied volatility for every expiration of each symbol with a parity spot
    q = df[df["valid"]].merge(par[["act_symbol", "S_parity"]], on="act_symbol")
    q = q[q["S_parity"] > 0].copy()
    if q.empty:
        return par, empty_iv, {"date": date_str, "t_read": t_read, "t_total": time.time() - t0}
    nvalid = q.groupby(["act_symbol", "expiration"]).size().rename("n_valid_quotes").reset_index()
    q["dist"] = (q["strike"] - q["S_parity"]).abs()
    katm = (q.sort_values(["act_symbol", "expiration", "dist", "strike"])
             .groupby(["act_symbol", "expiration"], as_index=False).first()[["act_symbol", "expiration", "strike"]]
             .rename(columns={"strike": "strike_atm"}))
    q2 = q.merge(katm, left_on=["act_symbol", "expiration", "strike"], right_on=["act_symbol", "expiration", "strike_atm"])
    q2["T"] = q2["dte"] / 365.0
    q2["iv"] = kd.implied_vol(q2["mid"].values, q2["S_parity"].values, q2["strike"].values, q2["T"].values,
                              r, (q2["call_put"] == "Call").values)
    q2["cp"] = np.where(q2["call_put"] == "Call", "call", "put")
    wide = q2.pivot_table(index=["act_symbol", "expiration", "dte", "T", "S_parity", "strike_atm"], columns="cp",
                          values=["iv", "vol", "mid"], aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for c in ("iv_call", "iv_put", "vol_call", "vol_put", "mid_call", "mid_put"):
        if c not in wide.columns:
            wide[c] = np.nan
    wide = wide.rename(columns={"vol_call": "vendor_vol_call", "vol_put": "vendor_vol_put"})
    wide["atm_iv"] = wide[["iv_call", "iv_put"]].mean(axis=1, skipna=True)
    wide["log_moneyness"] = np.log(wide["strike_atm"] / wide["S_parity"])
    wide = wide.merge(nvalid, on=["act_symbol", "expiration"], how="left")
    wide = wide.merge(cnt, on=["act_symbol", "expiration"], how="left")
    wide["n_pairs_valid"] = wide["n_pairs_valid"].fillna(0).astype(int)
    wide["r_1m"] = r
    wide.insert(0, "effective_date", eff)
    wide.insert(0, "date", date)
    return par, wide, {"date": date_str, "t_read": t_read, "t_total": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--limit", type=int, default=0, help="process only the first N dates (testing)")
    args = ap.parse_args()
    t0 = time.time()
    snap = pd.read_parquet(kd.DATA_DERIVED / "snapshots.parquet")
    rates = pd.read_parquet(kd.DATA_DERIVED / "rates_daily.parquet")
    rates_d = {d.strftime("%Y-%m-%d"): float(r) for d, r in zip(rates["date"], rates["r_1m"])}
    use = snap[~snap["is_redundant"]].sort_values("date")
    snap_d = {d.strftime("%Y-%m-%d"): (e.strftime("%Y-%m-%d"), bool(x))
              for d, e, x in zip(snap["date"], snap["effective_date"], snap["is_redundant"])}
    dates = [d.strftime("%Y-%m-%d") for d in use["date"]]
    if args.limit:
        dates = dates[: args.limit]
    print(f"{len(dates)} non-redundant snapshots ({int(snap['is_redundant'].sum())} redundant skipped), "
          f"{args.workers} workers", flush=True)
    pars, ivs, timings = [], [], []
    with Pool(processes=args.workers, initializer=_init, initargs=(rates_d, snap_d)) as pool:
        for i, (par, iv, tm) in enumerate(pool.imap_unordered(process_date, dates, chunksize=2)):
            if len(par):
                pars.append(par)
            if len(iv):
                ivs.append(iv)
            timings.append(tm)
            if (i + 1) % 100 == 0 or i == len(dates) - 1:
                print(f"  {i + 1}/{len(dates)} dates, {time.time() - t0:.0f}s elapsed", flush=True)
    par = pd.concat(pars, ignore_index=True).sort_values(["date", "act_symbol"]).reset_index(drop=True)
    iv = pd.concat(ivs, ignore_index=True).sort_values(["date", "act_symbol", "expiration"]).reset_index(drop=True)
    par.to_parquet(kd.DATA_DERIVED / "parity_spot.parquet", index=False)
    iv.to_parquet(kd.DATA_DERIVED / "atm_iv.parquet", index=False)
    wall = time.time() - t0
    tmd = pd.DataFrame(timings)
    summary = {
        "n_dates": len(dates), "workers": args.workers, "wall_seconds": round(wall, 1),
        "sum_worker_seconds": round(float(tmd["t_total"].sum()), 1),
        "mean_read_seconds_per_date": round(float(tmd["t_read"].mean()), 3),
        "mean_total_seconds_per_date": round(float(tmd["t_total"].mean()), 3),
        "parity_rows": int(len(par)), "parity_ok_rows": int(par["parity_ok"].sum()),
        "parity_ok_share": float(par["parity_ok"].mean()),
        "median_n_pairs_valid": float(par["n_pairs_valid"].median()),
        "median_dispersion": float(par["dispersion"].median()),
        "p90_dispersion": float(par["dispersion"].quantile(0.9)),
        "share_dispersion_le_1pct": float((par["dispersion"] <= 0.01).mean()),
        "median_dte_used": float(par["dte_used"].median()),
        "atm_iv_rows": int(len(iv)), "atm_iv_valid_rows": int(iv["atm_iv"].notna().sum()),
        "atm_iv_median": float(iv["atm_iv"].median()),
        "atm_iv_share_in_005_3": float(((iv["atm_iv"] > 0.05) & (iv["atm_iv"] < 3)).mean()),
        "vendor_vol_vs_own_atm": {
            "n": int((iv["atm_iv"].notna() & (iv["vendor_vol_call"] > 0)).sum()),
            "median_ratio_call": float((iv["vendor_vol_call"] / iv["iv_call"])[(iv["vendor_vol_call"] > 0) & iv["iv_call"].notna()].median()),
            "median_abs_diff_call": float((iv["vendor_vol_call"] - iv["iv_call"]).abs()[(iv["vendor_vol_call"] > 0) & iv["iv_call"].notna()].median()),
            "median_ratio_put": float((iv["vendor_vol_put"] / iv["iv_put"])[(iv["vendor_vol_put"] > 0) & iv["iv_put"].notna()].median()),
            "median_abs_diff_put": float((iv["vendor_vol_put"] - iv["iv_put"]).abs()[(iv["vendor_vol_put"] > 0) & iv["iv_put"].notna()].median()),
        },
        "by_year": {int(y): {"n": int(len(g)), "parity_ok_share": float(g["parity_ok"].mean()),
                             "median_dispersion": float(g["dispersion"].median()),
                             "median_n_pairs_valid": float(g["n_pairs_valid"].median())}
                    for y, g in par.groupby(par["date"].dt.year)},
    }
    kd.write_json(kd.OUTPUT_DIR / "parity_runtime.json", summary)
    print(f"parity_spot: {len(par)} rows ({summary['parity_ok_share']:.1%} parity_ok); atm_iv: {len(iv)} rows "
          f"({summary['atm_iv_valid_rows']} valid); wall {wall:.0f}s with {args.workers} workers "
          f"(mean {summary['mean_total_seconds_per_date']:.2f}s per date, read {summary['mean_read_seconds_per_date']:.2f}s)")


if __name__ == "__main__":
    main()
