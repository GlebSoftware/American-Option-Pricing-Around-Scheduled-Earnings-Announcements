r"""Announcement-move history (2020-2025, frozen parquet) for the 31 names of the recent case study.

For every earnings announcement of the recent-universe symbols in data/raw/earnings_calendar.parquet whose
pre- and post-event trading days lie inside the frozen options database (2019-02-09 .. 2025-04-22), the
parity-implied spots of data/derived/parity_spot.parquet are matched with the PLAN.md rule

    AMC : d_pre = latest snapshot <= E      (within 3 trading days),  d_post = earliest snapshot >= E+1 (within 3)
    BMO : d_pre = latest snapshot <= E-1    (within 3 trading days),  d_post = earliest snapshot >= E   (within 3)
    unknown 'when' -> treated as AMC and flagged.

Output: data/derived/recent_history_moves.parquet, one row per matched announcement with
    symbol, E, when, when_kind, when_assumed, d_pre, d_post, S_pre, S_post, log_move, diffusion_days
    (trading days in (d_pre, d_post]), bg_var_daily (background daily log-return variance from the parity-spot
    series over the trailing 120 trading days before d_pre, announcement intervals excluded, sum r^2 / sum n_days),
    bg_sigma_ann (= sqrt(252 * bg_var_daily)), n_bg_days, move2_corrected (= log_move^2 - bg_var_daily *
    diffusion_days: the squared move net of the diffusion variance accumulated between the two snapshots).
and output/recent_history_summary.json.

Usage:  python code/scripts/recent_history.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from kousej.data import nyse_trading_days, utc_now_iso, write_json  # noqa: E402

F_UNIVERSE = ROOT / "data" / "raw" / "recent_universe.csv"
F_CALENDAR = ROOT / "data" / "raw" / "earnings_calendar.parquet"
F_PARITY = ROOT / "data" / "derived" / "parity_spot.parquet"
F_SNAPSHOTS = ROOT / "data" / "derived" / "snapshots.parquet"
F_SPLITS = ROOT / "data" / "raw" / "splits.parquet"
F_OUT = ROOT / "data" / "derived" / "recent_history_moves.parquet"
F_SUMMARY = ROOT / "output" / "recent_history_summary.json"

MAX_STEPS = 3            # snapshot search window in trading days (PLAN.md)
BG_WINDOW_TD = 120       # trailing window for the background variance (trading days)
BG_MIN_DAYS = 40         # minimum number of trading days covered by the background returns
BG_OUTLIER = 0.20        # |log return| above this outside an announcement interval is treated as a data artifact
FROZEN_END = pd.Timestamp("2025-04-22")


def when_kind(w) -> tuple[str, bool]:
    if isinstance(w, str):
        if w.strip().lower().startswith("after"):
            return "AMC", False
        if w.strip().lower().startswith("before"):
            return "BMO", False
    return "AMC", True


def main() -> None:
    uni = pd.read_csv(F_UNIVERSE)
    symbols = sorted(uni.loc[uni["in_universe"] == 1, "symbol"].tolist())
    cal = pd.read_parquet(F_CALENDAR)
    cal = cal[cal["act_symbol"].isin(symbols)].copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal[cal["date"] <= FROZEN_END + pd.Timedelta(days=10)].sort_values(["act_symbol", "date"])

    par = pd.read_parquet(F_PARITY, filters=[("act_symbol", "in", symbols)])
    snaps = pd.read_parquet(F_SNAPSHOTS)[["date", "is_redundant", "is_trading_day"]]
    par = par.merge(snaps, on="date", how="left")
    par = par[par["parity_ok"] & ~par["is_redundant"].fillna(False).astype(bool)]
    par["effective_date"] = pd.to_datetime(par["effective_date"])
    # one spot per (symbol, effective trading day): keep the latest snapshot date
    par = par.sort_values(["act_symbol", "effective_date", "date"]).drop_duplicates(
        ["act_symbol", "effective_date"], keep="last")
    spots = {s: g.set_index("effective_date")["S_parity"].sort_index() for s, g in par.groupby("act_symbol")}

    splits = pd.read_parquet(F_SPLITS)
    splits["ex_date"] = pd.to_datetime(splits["ex_date"])
    split_dates = {s: sorted(g["ex_date"].tolist()) for s, g in splits.groupby("act_symbol")}
    n_outliers = 0
    n_split_intervals = 0

    td = nyse_trading_days()
    td_pos = {d: i for i, d in enumerate(td)}

    def tdays_between(d0: pd.Timestamp, d1: pd.Timestamp) -> int:
        """Trading days in (d0, d1]."""
        return int(td.searchsorted(d1, side="right") - td.searchsorted(d0, side="right"))

    rows = []
    unmatched = []
    for sym, g in cal.groupby("act_symbol"):
        if sym not in spots:
            for _, ev in g.iterrows():
                unmatched.append({"symbol": sym, "E": ev["date"], "reason": "symbol absent from frozen parquet"})
            continue
        sp = spots[sym]
        avail = set(sp.index)
        ann_dates = sorted(g["date"].tolist())
        sym_splits = split_dates.get(sym, [])
        for _, ev in g.iterrows():
            E = pd.Timestamp(ev["date"])
            kind, assumed = when_kind(ev["when"])
            # trading-day anchors
            if kind == "AMC":
                pre_anchor = td[td.searchsorted(E, side="right") - 1]        # last trading day <= E
                post_anchor = td[td.searchsorted(E, side="right")] if td.searchsorted(E, side="right") < len(td) else None
            else:
                pre_anchor = td[td.searchsorted(E, side="left") - 1]         # last trading day < E
                post_anchor = td[td.searchsorted(E, side="left")] if td.searchsorted(E, side="left") < len(td) else None
            if post_anchor is None or post_anchor > FROZEN_END:
                unmatched.append({"symbol": sym, "E": E, "reason": "post window beyond frozen data"})
                continue
            i_pre = td_pos[pre_anchor]
            i_post = td_pos[post_anchor]
            d_pre = next((td[i_pre - k] for k in range(MAX_STEPS) if i_pre - k >= 0 and td[i_pre - k] in avail), None)
            d_post = next((td[i_post + k] for k in range(MAX_STEPS) if i_post + k < len(td) and td[i_post + k] in avail), None)
            if d_pre is None or d_post is None:
                unmatched.append({"symbol": sym, "E": E, "reason": "no snapshot within 3 trading days",
                                  "pre_found": d_pre is not None, "post_found": d_post is not None})
                continue
            S_pre, S_post = float(sp[d_pre]), float(sp[d_post])
            move = float(np.log(S_post / S_pre))
            ndiff = tdays_between(d_pre, d_post)
            # background variance: parity-spot returns over the trailing window, announcement intervals excluded
            w0 = td[max(0, td_pos[d_pre] - BG_WINDOW_TD)]
            win = sp[(sp.index >= w0) & (sp.index <= d_pre)]
            n_days_tot, ss = 0, 0.0
            if len(win) >= 2:
                idx = win.index
                vals = np.log(win.values)
                for a, b, ra, rb in zip(idx[:-1], idx[1:], vals[:-1], vals[1:]):
                    # exclude intervals (a, b] that contain any announcement day E' or the following day
                    hit = any((a < A + pd.Timedelta(days=1)) and (b >= A - pd.Timedelta(days=1)) for A in ann_dates)
                    if hit:
                        continue
                    if any(a < X <= b for X in sym_splits):          # stock split between the two snapshots
                        n_split_intervals += 1
                        continue
                    nd = tdays_between(a, b)
                    if nd <= 0:
                        continue
                    if abs(rb - ra) > BG_OUTLIER:                     # parity-spot artifact outside an announcement
                        n_outliers += 1
                        continue
                    ss += (rb - ra) ** 2
                    n_days_tot += nd
            bg_var = ss / n_days_tot if n_days_tot >= BG_MIN_DAYS else np.nan
            rows.append({
                "symbol": sym, "E": E, "when": ev["when"] if isinstance(ev["when"], str) else None,
                "when_kind": kind, "when_assumed": assumed, "d_pre": d_pre, "d_post": d_post,
                "S_pre": S_pre, "S_post": S_post, "log_move": move, "diffusion_days": ndiff,
                "bg_var_daily": bg_var, "bg_sigma_ann": float(np.sqrt(252.0 * bg_var)) if np.isfinite(bg_var) else np.nan,
                "n_bg_days": int(n_days_tot),
                "move2_corrected": move ** 2 - (bg_var * ndiff if np.isfinite(bg_var) else 0.0),
                "bg_available": bool(np.isfinite(bg_var)),
            })
    out = pd.DataFrame(rows).sort_values(["symbol", "E"]).reset_index(drop=True)
    F_OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(F_OUT, index=False)

    by_sym = out.groupby("symbol").agg(n=("E", "size"), first=("E", "min"), last=("E", "max"),
                                       mean_abs_move=("log_move", lambda s: float(np.mean(np.abs(s)))),
                                       rms_move=("log_move", lambda s: float(np.sqrt(np.mean(s ** 2)))),
                                       rms_corrected=("move2_corrected", lambda s: float(np.sqrt(max(np.mean(s), 0.0)))),
                                       med_diff_days=("diffusion_days", "median"))
    summary = {
        "generated_utc": utc_now_iso(),
        "rule": "AMC: d_pre = latest parity-spot day <= E, d_post = earliest >= E+1, both within 3 trading days; "
                "BMO: d_pre <= E-1, d_post >= E; unknown when -> AMC (flagged)",
        "n_symbols_universe": len(symbols),
        "symbols_in_frozen": sorted(spots.keys()),
        "symbols_absent_from_frozen": sorted(set(symbols) - set(spots.keys())),
        "n_calendar_events": int(len(cal)),
        "n_matched": int(len(out)),
        "n_unmatched": int(len(unmatched)),
        "unmatched_reasons": pd.Series([u["reason"] for u in unmatched]).value_counts().to_dict() if unmatched else {},
        "n_when_assumed": int(out["when_assumed"].sum()),
        "n_bg_unavailable": int((~out["bg_available"]).sum()),
        "n_bg_intervals_dropped_split": int(n_split_intervals),
        "n_bg_intervals_dropped_outlier": int(n_outliers),
        "bg_outlier_threshold": BG_OUTLIER,
        "diffusion_days_counts": out["diffusion_days"].value_counts().sort_index().to_dict(),
        "all": {
            "mean_abs_move": float(np.mean(np.abs(out["log_move"]))),
            "rms_move": float(np.sqrt(np.mean(out["log_move"] ** 2))),
            "rms_corrected": float(np.sqrt(max(np.mean(out["move2_corrected"]), 0.0))),
            "median_bg_sigma_ann": float(out["bg_sigma_ann"].median()),
        },
        "by_symbol": {s: {k: (v.isoformat() if isinstance(v, pd.Timestamp) else (float(v) if isinstance(v, (float, np.floating)) else int(v)))
                          for k, v in r.items()} for s, r in by_sym.iterrows()},
    }
    write_json(F_SUMMARY, summary)
    print(f"matched {len(out)} announcements for {out['symbol'].nunique()} symbols; unmatched {len(unmatched)}; "
          f"absent from frozen data: {summary['symbols_absent_from_frozen']}")
    print(by_sym.to_string())


if __name__ == "__main__":
    main()
