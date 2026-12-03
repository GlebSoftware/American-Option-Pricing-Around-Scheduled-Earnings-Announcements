"""sample_events.py -- the event sample of the main study (announcements 2020-01-22 .. 2025-04-22).

Inputs (all produced by the data_*.py scripts)
  data/raw/earnings_calendar.parquet          act_symbol, date, when
  data/derived/snapshots.parquet              date (label), effective_date, is_redundant, is_partial
  data/derived/coverage.parquet               (date, symbol, expiration) cells with n_pairs, dte_eff, is_monthly, ...
  data/derived/parity_spot.parquet            S_parity, dispersion, n_pairs_valid, expiration_used, ATM strikes
  data/derived/atm_iv.parquet                 ATM implied vol per (date, symbol, expiration), ATM call/put mids
  data/derived/rates_daily.parquet            r_1m, vix
  data/raw/dividends.parquet, data/raw/splits.parquet
  the options database (duckdb, key-filtered read of the ATM quotes only, for the exact ATM half-spread)

Steps
  1. Clean the calendar: option symbols only; drop weekend dates; collapse rolling projections (per symbol,
     chain dates <= 30 days apart, keep the LAST date of the chain, preferring rows with a non-NULL `when`);
     NULL `when` -> 'After market close' with when_imputed = True; restrict to the window.
  2. Firm identifiers: a hand-curated rename map (RENAMES) links the histories of renamed tickers (FB -> META,
     JEC -> J, ...); REUSE_SPLITS separates the histories of re-used tickers (COR = CoreSite before Cencora, ...).
     The calendar keys announcements by the ticker in force at the time, so events match under their own symbol
     and the firm id is only used for past-announcement histories and the trailing-volatility window.
  3. Event time stamps: AMC -> jump between close(E) and open(E+1): T_pre = last trading day <= E,
     T_post = first trading day > E; BMO -> T_pre = last trading day < E, T_post = first trading day >= E.
     d_pre = latest non-redundant snapshot (effective date) <= T_pre with the symbol present and at most 3 trading
     days before T_pre; d_post = earliest snapshot >= T_post with the symbol present and at most 3 trading days
     after T_post.  lag_pre / lag_post are those trading-day distances; diffusion_days = tdays(d_pre, d_post) - 1.
  4. Spot: S_parity at d_pre and d_post.  Tolerance rule: n_pairs_valid >= 2 and dispersion * S <= tol with
     tol = max(1% S, 2 x ATM half-spread), the ATM half-spread being the mean half-spread of the call and put
     quotes of the parity pairs (exact, read from the database).  The plain 1% rule (parity_ok) is kept for the
     sensitivity analysis.
     Spot-consistency screen (added after the main-study pricing, as a data-error correction; see SCREEN_FACTOR):
     every parity spot of a ticker (within one firm identity) is compared with the previous and the next parity
     spot of the same ticker; it fails when it lies more than a factor SCREEN_FACTOR above both neighbors or more
     than that factor below both (min(|ln(S/S_prev)|, |ln(S/S_next)|) > ln SCREEN_FACTOR with ln(S/S_prev) and
     ln(S/S_next) of the same sign: a jump that reverts at the next snapshot).  The first and last spot of a
     series are not tested.  An event whose d_pre or d_post spot fails leaves the primary sample (spot_screen_ok
     False, sample_fail_reason) and has no realized move, so the move enters no later event's past moves; an event
     whose d_pre spot fails also leaves the secondary sample; a failing spot leaves the return series of the
     background HV (the return runs between its neighbors) and cannot serve as a weekly settlement spot
     (sample_quotes.py reads data/derived/spot_screen.parquet).
  5. Expirations present at d_pre and d_post with 5 <= dte_eff(d_pre) <= 45 and expiration >= T_post (primary);
     expirations present at d_pre with T_post <= expiration <= E + 7 calendar days that are not primary
     (earnings-week expiries quoted only before the event) form the secondary sample.
  6. Rates r_1m and VIX on d_pre; q = dividend / (S T) when an ex-dividend date falls in (d_pre, expiration].
  7. Realized log move ln(S_post / S_pre) adjusted for splits and dividends in (d_pre, d_post].
  8. Background HV from the firm's parity-spot log returns over the trailing 120 trading days before d_pre,
     excluding returns overlapping [T_pre - 1, T_post + 1] trading days of past announcements (known ones from the
     cleaned calendar, and 91-day backward projections of the first known announcement for windows that reach
     before the calendar start 2020-01-22) and returns spanning > 10 trading days; annualised by actual gaps.
  9. Two-expiry Dubinsky-Johannes decomposition at d_pre from the two shortest expirations containing the event.
 10. Past announcement log moves (prior events of the same firm from this table, expanding window), n_past,
     hist sigma_J (RMS, NaN if n_past < 4); terciles fixed on the development sample (2020-2021).

Outputs
  data/derived/events.parquet               one row per matched event (d_pre and d_post found), flags for the later stages
  data/derived/sample_expirations.parquet   one row per (event, expiration) in the primary or secondary sample
  data/derived/sample_calendar_clean.parquet  the cleaned calendar (all events in the window, with fail reasons)
  data/derived/spot_screen.parquet          the parity spots that fail the spot-consistency screen, with their
                                            neighbors and the symbols whose parity spot of the same date is equal
  output/sample_events_summary.json         funnel counts, rename log, tercile cut points, the screen, runtime
Run:  python code/scripts/sample_events.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

WINDOW_START = pd.Timestamp("2020-01-22")
WINDOW_END = pd.Timestamp("2025-04-22")
DEV_END = pd.Timestamp("2021-12-31")
CLUSTER_DAYS = 30          # calendar rows of one symbol closer than this are one (rolled) announcement
MAX_LAG = 3                # trading days between the event boundary and the snapshot used
DTE_MIN, DTE_MAX = 5, 45   # calendar days to expiration at d_pre (primary sample)
WEEKLY_MAX_DAYS = 7        # secondary sample: expiration within 7 calendar days after E
HV_WINDOW = 120            # trading days
HV_MAX_GAP = 10            # returns spanning more gap than this are excluded from HV
EVENT_PAD = 1              # trading days excluded on either side of a past announcement window
MIN_PAST_DJ = 4            # DJ-hist needs >= 4 past announcements
PROJ_STEP_DAYS = 91        # backward projection step for announcements before the calendar start
# Spot-consistency screen.  A parity spot fails when it lies more than SCREEN_FACTOR above (or below) both the
# previous and the next parity spot of the same ticker.  The factor was set from the distribution of the reversal
# statistic min(|ln(S/S_prev)|, |ln(S/S_next)|) (same-sign log ratios) over all 1.24 million testable parity spots
# of 2019-2025, before the re-run of the sample: 99.98% lie below 0.2; the largest values below the gap are 0.93
# (a two-pair spot with a 31% dispersion) and 0.60 to 0.69 (low-priced stocks in the crash of March-April 2020 and
# a squeeze in 2023); the next values, 1.33 to 1.80, are spots computed from another underlying's chain filed under
# the ticker (two of them equal the SPY parity spot of the same day, the third has a 76% dispersion).  A factor of
# three (ln 3 = 1.10) lies in that gap; every factor between 2.53 and 3.80 flags the same three spots.  The summary
# records the gap (largest_passing_stat, smallest_failing_stat) so that a change in the data that closes it shows.
SCREEN_FACTOR = 3.0
SCREEN_SAME_SPOT_RTOL = 1e-6   # another symbol's parity spot of the same date within this relative distance
SCREEN_RUN_MAX = 5             # diagnostic only: reverting runs of 2..5 snapshots beyond the factor are listed

# Hand-curated renames (old ticker -> new ticker).  Verified against the database (both tickers quoted, the old
# one ends when the new one starts, parity spot continuous up to the market move over the vendor's gap).
# Only ticker changes in which the old shareholders kept their shares one-for-one and the surviving company is
# predominantly (>= roughly two thirds) the old one are linked; mergers of near-equals and spin-offs are not
# (see EXCLUDED_RENAMES, listed for the record).  The effective date is data-driven: the day after the old
# ticker's last snapshot (the vendor switches tickers at month ends).
RENAMES = [
    ("FB", "META", "Meta Platforms, ticker change 2022-06-09"),
    ("JEC", "J", "Jacobs Engineering -> Jacobs Solutions, 2019-12-10"),
    ("ANTM", "ELV", "Anthem -> Elevance Health, 2022-06-28"),
    ("CTL", "LUMN", "CenturyLink -> Lumen Technologies, 2020-09-18"),
    ("WLTW", "WTW", "Willis Towers Watson, 2022-01-05"),
    ("FBHS", "FBIN", "Fortune Brands Home & Security -> Fortune Brands Innovations, 2022-12-15"),
    ("TBK", "TFIN", "Triumph Bancorp -> Triumph Financial, 2022-12-01"),
    ("PKI", "RVTY", "PerkinElmer -> Revvity, 2023-05-16 (vendor gap 2023-05..2023-11)"),
    ("ABC", "COR", "AmerisourceBergen -> Cencora, 2023-08-30 (COR re-used: CoreSite until 2021-12)"),
    ("FISV", "FI", "Fiserv, 2023-06-06 (vendor gap 2023-06..2023-11)"),
    ("FLT", "CPAY", "FleetCor -> Corpay, 2024-03-25"),
    ("GPS", "GAP", "Gap Inc., 2024-08-22"),
    ("VIAC", "PARA", "ViacomCBS -> Paramount Global, 2022-02-16"),
    ("BLL", "BALL", "Ball Corporation, 2022-05"),
    ("RE", "EG", "Everest Re -> Everest Group, 2023-07"),
    ("CDAY", "DAY", "Ceridian -> Dayforce, 2024-02-01"),
    ("PEAK", "DOC", "Healthpeak (acquirer, 77%) took the DOC ticker 2024-03-04 (DOC re-used: Physicians Realty before)"),
    ("HCP", "PEAK", "HCP Inc. -> Healthpeak, 2019-10-30"),
    ("NLOK", "GEN", "NortonLifeLock -> Gen Digital, 2022-11-08"),
    ("SYMC", "NLOK", "Symantec -> NortonLifeLock, 2019-11-05"),
    ("CREE", "WOLF", "Cree -> Wolfspeed, 2021-10-04"),
    ("AAXN", "AXON", "Axon Enterprise ticker change, 2021-01"),
    ("HFC", "DINO", "HollyFrontier -> HF Sinclair (holding company, 73%), 2022-03-14"),
    ("BHGE", "BKR", "Baker Hughes, 2019-10-18"),
    ("MLHR", "MLKN", "Herman Miller -> MillerKnoll, 2021-11-01"),
    ("RCII", "UPBD", "Rent-A-Center -> Upbound Group, 2023-02-27"),
    ("NYCB", "FLG", "New York Community Bancorp -> Flagstar Financial, 2024-10-28"),
    ("PNM", "TXNM", "PNM Resources -> TXNM Energy, 2024-08-12"),
    ("BCOR", "AVTA", "Blucora -> Avantax, 2023-01-26"),
    ("CRY", "AORT", "CryoLife -> Artivion, 2022-01-24"),
    ("WTR", "WTRG", "Aqua America -> Essential Utilities, 2020-02-03"),
    ("SGMS", "LNW", "Scientific Games -> Light & Wonder, 2022-04-28"),
    ("CTRP", "TCOM", "Ctrip -> Trip.com, 2019-11-05"),
    ("IRET", "CSR", "Investors Real Estate Trust -> Centerspace, 2020-12"),
    ("INT", "WKC", "World Fuel Services -> World Kinect, 2023-06 (vendor gap 2023-06..2023-11)"),
    ("ETH", "ETD", "Ethan Allen ticker change, 2021-08"),
    ("ADS", "BFH", "Alliance Data Systems -> Bread Financial, 2022-03-23"),
    ("WYND", "TNL", "Wyndham Destinations -> Travel + Leisure, 2021-02-18"),
    ("ROLL", "RBC", "RBC Bearings ticker change ROLL -> RBC, 2021-11-01 (RBC re-used: Regal Beloit before)"),
]
EXCLUDED_RENAMES = [
    ("LB", "BBWI", "spin-off of Victoria's Secret on the renaming day"),
    ("UTX", "RTX", "spin-offs of Carrier and Otis plus merger with Raytheon"),
    ("RTN", "RTX", "merger"), ("DISCA", "WBD", "merger, Discovery holders 29%"),
    ("MYL", "VTRS", "merger with Upjohn, Mylan holders 43%"), ("BCEI", "CIVI", "merger of near-equals"),
    ("BBT", "TFC", "merger of near-equals"), ("COG", "CTRA", "merger of near-equals"),
    ("IR", "TT", "spin-off; the IR ticker passed to Gardner Denver"), ("ARNC", "HWM", "spin-off of the new Arconic"),
    ("AAN", "PRG", "spin-off of the new Aaron's"), ("DISH", "SATS", "merger"), ("WRK", "SW", "merger"),
    ("VIAB", "VIAC", "merger"), ("INFO", "SPGI", "merger"), ("RBC", "RRX", "merger, Regal holders 61%"),
    ("TOT", "TTE", "new ticker not in the database"), ("RDS.A", "SHEL", "new ticker not in the database"),
    ("SNE", "SONY", "new ticker not in the database"), ("SQ", "XYZ", "neither ticker in the database"),
]
# Ticker re-use: rows of the symbol before the date belong to a different company.
REUSE_SPLITS = {
    "COR": "2023-08-29",   # CoreSite Realty (acquired 2021-12) -> Cencora
    "DOC": "2024-03-02",   # Physicians Realty -> Healthpeak
    "IR": "2020-03-02",    # Ingersoll-Rand (now Trane) -> Gardner Denver as Ingersoll Rand
    "ARNC": "2020-04-01",  # Arconic Inc. (now Howmet) -> the new Arconic
    "AAN": "2020-12-01",   # Aaron's Inc. (now PROG Holdings) -> the new Aaron's Company
    "RBC": "2021-11-01",   # Regal Beloit (now RRX) -> RBC Bearings
    "CHK": "2021-02-10",   # Chesapeake Energy emerged from Chapter 11 with new equity
    "VAL": "2021-05-01",   # Valaris emerged from Chapter 11 with new equity
}

T0 = time.time()
LOG: list[str] = []


def log(s: str = "") -> None:
    print(s, flush=True)
    LOG.append(s)


def d10(x) -> str:
    return str(x)[:10]


def to_ns(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Normalize datetime columns to datetime64[ns] so that merges across parquet/duckdb sources line up."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


# --------------------------------------------------------------------------------------
# Trading-day index helpers
# --------------------------------------------------------------------------------------
TD = kd.nyse_trading_days()
TD_VALUES = TD.values.astype("datetime64[ns]")


def tdidx(dates) -> np.ndarray:
    """Index in the trading-day calendar of the last trading day <= date."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).values.astype("datetime64[ns]")
    return np.searchsorted(TD_VALUES, d, side="right") - 1


def td_from_idx(idx) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(TD_VALUES[np.asarray(idx, dtype=int)])


# --------------------------------------------------------------------------------------
# 1. Calendar cleaning
# --------------------------------------------------------------------------------------
def clean_calendar(ec: pd.DataFrame, option_symbols: set) -> tuple[pd.DataFrame, dict]:
    f: dict = {"calendar_rows": int(len(ec)), "calendar_symbols": int(ec["act_symbol"].nunique())}
    ec = ec.copy()
    ec["date"] = pd.to_datetime(ec["date"])
    ec["when"] = ec["when"].astype("object").where(ec["when"].notna(), None)
    ec = ec[ec["act_symbol"].isin(option_symbols)].copy()
    f["rows_option_symbols"] = int(len(ec))
    f["option_symbols_with_rows"] = int(ec["act_symbol"].nunique())
    wk = ec["date"].dt.weekday >= 5
    f["rows_weekend_dropped"] = int(wk.sum())
    ec = ec[~wk].sort_values(["act_symbol", "date"]).reset_index(drop=True)
    # clustering of rolled projections (whole calendar, then the window)
    gap = ec.groupby("act_symbol")["date"].diff().dt.days
    new_cluster = gap.isna() | (gap > CLUSTER_DAYS)
    ec["cluster"] = new_cluster.cumsum()
    ec["has_when"] = ec["when"].notna()
    grp = ec.groupby("cluster")
    n_rows = grp["date"].transform("size")
    any_when = grp["has_when"].transform("any")
    # candidate = rows with `when` if the cluster has any, else all rows; keep the last candidate by date
    cand = ec[(ec["has_when"]) | (~any_when)]
    keep_idx = cand.groupby("cluster")["date"].idxmax()
    ev = ec.loc[keep_idx.values].copy()
    ev["n_cluster_rows"] = n_rows.loc[keep_idx.values].values
    ev["cluster_first_date"] = grp["date"].min().loc[ev["cluster"]].values
    ev["cluster_last_date"] = grp["date"].max().loc[ev["cluster"]].values
    ev["chosen_is_last_in_cluster"] = ev["date"].values == ev["cluster_last_date"].values
    f["rows_in_window_before_collapse"] = int(((ec["date"] >= WINDOW_START) & (ec["date"] <= WINDOW_END)).sum())
    f["clusters_total"] = int(len(ev))
    f["clusters_with_more_than_one_row"] = int((ev["n_cluster_rows"] > 1).sum())
    f["clusters_where_chosen_not_last"] = int((~ev["chosen_is_last_in_cluster"]).sum())
    ev = ev[(ev["date"] >= WINDOW_START) & (ev["date"] <= WINDOW_END)].copy()
    f["events_in_window"] = int(len(ev))
    f["events_symbols"] = int(ev["act_symbol"].nunique())
    ev["when_imputed"] = ~ev["has_when"]
    ev["when_kind"] = np.where(ev["when"].astype(str).str.startswith("Before"), "BMO", "AMC")
    f["events_when_imputed"] = int(ev["when_imputed"].sum())
    f["events_bmo"] = int((ev["when_kind"] == "BMO").sum())
    f["events_amc"] = int((ev["when_kind"] == "AMC").sum())
    ev = ev.rename(columns={"date": "E"})[["act_symbol", "E", "when", "when_kind", "when_imputed", "n_cluster_rows",
                                           "cluster_first_date", "cluster_last_date", "chosen_is_last_in_cluster"]]
    ev["E"] = pd.to_datetime(ev["E"])
    return ev.sort_values(["act_symbol", "E"]).reset_index(drop=True), f


# --------------------------------------------------------------------------------------
# 2. Firm identifiers
# --------------------------------------------------------------------------------------
def build_firm_map(symbol_range: pd.DataFrame) -> tuple[dict, list, list]:
    """symbol_range: index act_symbol, columns first_eff, last_eff (non-redundant snapshots).
    Returns (rename_eff: {old: (new, eff_date)}, accepted list, rejected list)."""
    accepted, rejected = [], []
    rename_eff: dict = {}
    for old, new, note in RENAMES:
        if old not in symbol_range.index or new not in symbol_range.index:
            rejected.append({"old": old, "new": new, "note": note, "reason": "ticker not in the options database"})
            continue
        old_last = pd.Timestamp(symbol_range.loc[old, "last_eff"])
        new_first = pd.Timestamp(symbol_range.loc[new, "first_eff"])
        eff = old_last + pd.Timedelta(days=1)
        if new in REUSE_SPLITS:
            eff = max(eff, pd.Timestamp(REUSE_SPLITS[new]))
            # a re-used ticker is quoted before the rename; the split date, not new_first, is what matters
            ok = True
        else:
            ok = new_first > old_last
        if not ok:
            rejected.append({"old": old, "new": new, "note": note, "reason": "new ticker quoted before the old one ended",
                             "old_last": d10(old_last), "new_first": d10(new_first)})
            continue
        rename_eff[old] = (new, eff)
        accepted.append({"old": old, "new": new, "note": note, "old_last_snapshot": d10(old_last),
                         "new_first_snapshot": d10(new_first), "firm_effective_date": d10(eff)})
    return rename_eff, accepted, rejected


def firm_id_of(symbols: pd.Series, dates: pd.Series, rename_eff: dict) -> pd.Series:
    """Canonical firm id for (symbol, date) rows: follow the rename chain to its end; rows of a re-used ticker
    before its split date get the suffix '@pre'."""
    sym = symbols.astype(str).to_numpy(copy=True).astype(object)
    out = sym.copy()
    dts = pd.to_datetime(dates).to_numpy()
    # re-use splits first (apply to the raw symbol)
    for s, dstr in REUSE_SPLITS.items():
        m = (sym == s) & (dts < np.datetime64(pd.Timestamp(dstr)))
        out[m] = s + "@pre"
    # rename chains: old -> new (possibly -> newer)
    for _ in range(4):
        changed = False
        for old, (new, eff) in rename_eff.items():
            m = out == old
            if m.any():
                out[m] = new
                changed = True
        if not changed:
            break
    return pd.Series(out, index=symbols.index, dtype=object)


# --------------------------------------------------------------------------------------
# 4b. Spot-consistency screen
# --------------------------------------------------------------------------------------
def spot_screen(par: pd.DataFrame, rename_eff: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Reversal statistic of every parity spot against the previous and the next parity spot of the same ticker
    within one firm identity (a renamed ticker starts a new series; a re-used ticker is split at its date).
    Returns (all tested spots with the statistic, the failing spots with details, summary)."""
    thr = float(np.log(SCREEN_FACTOR))
    s = par.loc[(par["n_pairs_valid"] >= 2) & (par["S_parity"] > 0) & np.isfinite(par["S_parity"]),
                ["effective_date", "act_symbol", "S_parity", "n_pairs_valid", "dispersion", "strike_atm_lo",
                 "strike_atm_hi", "expiration_used"]].copy()
    s["firm_id"] = firm_id_of(s["act_symbol"], s["effective_date"], rename_eff)
    s = s.sort_values(["act_symbol", "firm_id", "effective_date"]).reset_index(drop=True)
    g = s.groupby(["act_symbol", "firm_id"], sort=False)
    s["S_prev"], s["S_next"] = g["S_parity"].shift(1), g["S_parity"].shift(-1)
    s["d_prev"], s["d_next"] = g["effective_date"].shift(1), g["effective_date"].shift(-1)
    l1 = np.log(s["S_parity"] / s["S_prev"]).to_numpy()
    l2 = np.log(s["S_parity"] / s["S_next"]).to_numpy()
    tested = np.isfinite(l1) & np.isfinite(l2)
    stat = np.where(np.sign(l1) == np.sign(l2), np.minimum(np.abs(l1), np.abs(l2)), 0.0)
    s["screen_stat"] = np.where(tested, stat, np.nan)
    s["screen_fail"] = np.nan_to_num(s["screen_stat"].to_numpy(), nan=-1.0) > thr
    x = s.loc[tested, "screen_stat"]
    below, above = x[x <= thr], x[x > thr]
    # failing spots: details and the symbols whose parity spot of the same date is the same number
    fl = s[s["screen_fail"]].copy()
    same = []
    for r in fl.itertuples(index=False):
        o = par[(par["effective_date"] == r.effective_date) & (par["act_symbol"] != r.act_symbol)]
        rel = (o["S_parity"] / r.S_parity - 1.0).abs()
        same.append(",".join(sorted(o.loc[rel < SCREEN_SAME_SPOT_RTOL, "act_symbol"].astype(str))))
    fl["same_spot_symbols"] = same
    # diagnostic: reverting runs of 2..SCREEN_RUN_MAX snapshots (each inner spot beyond the factor from both anchors,
    # the anchors within a factor 1.5 of each other); not screened, listed for inspection
    runs = []
    ls_ = np.log(s["S_parity"].to_numpy())
    key = (s["act_symbol"].astype(str) + "|" + s["firm_id"].astype(str)).to_numpy()
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(s)]
    jump = np.r_[np.nan, np.diff(ls_)]
    for a, b in zip(starts[:-1], starts[1:]):
        for i in np.flatnonzero(np.abs(jump[a + 1:b]) > thr) + a + 1:
            for L in range(2, SCREEN_RUN_MAX + 1):
                if i + L >= b:
                    break
                inner = ls_[i:i + L]
                if (np.all(np.abs(inner - ls_[i - 1]) > thr) and np.all(np.abs(inner - ls_[i + L]) > thr)
                        and abs(ls_[i + L] - ls_[i - 1]) < np.log(1.5)):
                    runs.append(dict(symbol=str(s.at[i, "act_symbol"]), first=d10(s.at[i, "effective_date"]), length=L,
                                     spots=[round(float(v), 4) for v in np.exp(inner)]))
                    break
    summary = {
        "rule": (f"a parity spot fails when it lies more than a factor {SCREEN_FACTOR:g} above both the previous and the "
                 f"next parity spot of the same ticker (within one firm identity) or more than that factor below both: "
                 f"min(|ln(S/S_prev)|, |ln(S/S_next)|) > ln {SCREEN_FACTOR:g} with log ratios of the same sign; the "
                 f"first and last spot of a series are not tested"),
        "factor": SCREEN_FACTOR, "log_threshold": thr,
        "spots": int(len(s)), "spots_tested": int(tested.sum()), "spots_failing": int(len(fl)),
        "stat_quantiles": {str(q): float(x.quantile(q)) for q in (0.5, 0.9, 0.99, 0.999, 0.9999)},
        "stat_counts_above": {f"{c:g}": int((x > c).sum()) for c in (0.1, 0.2, 0.3, 0.5, float(np.log(2.0)), thr, 1.5)},
        "largest_passing_stat": float(below.max()) if len(below) else None,
        "largest_passing_factor": float(np.exp(below.max())) if len(below) else None,
        "smallest_failing_stat": float(above.min()) if len(above) else None,
        "smallest_failing_factor": float(np.exp(above.min())) if len(above) else None,
        "largest_passing_spots": [dict(symbol=str(r.act_symbol), date=d10(r.effective_date), S=float(r.S_parity),
                                       S_prev=float(r.S_prev), S_next=float(r.S_next), stat=float(r.screen_stat),
                                       n_pairs_valid=int(r.n_pairs_valid), dispersion=float(r.dispersion))
                                  for r in s.loc[s["screen_stat"] <= thr].nlargest(5, "screen_stat").itertuples()],
        "failing_spots": [dict(symbol=str(r.act_symbol), firm_id=str(r.firm_id), date=d10(r.effective_date),
                               S=float(r.S_parity), S_prev=float(r.S_prev), date_prev=d10(r.d_prev),
                               S_next=float(r.S_next), date_next=d10(r.d_next), stat=float(r.screen_stat),
                               n_pairs_valid=int(r.n_pairs_valid), dispersion=float(r.dispersion),
                               strikes_atm=[float(r.strike_atm_lo), float(r.strike_atm_hi)],
                               expiration_used=d10(r.expiration_used), same_spot_symbols=r.same_spot_symbols)
                          for r in fl.itertuples()],
        "reverting_runs_2_to_5_snapshots": runs,
    }
    cols = ["effective_date", "act_symbol", "firm_id", "S_parity", "S_prev", "d_prev", "S_next", "d_next",
            "screen_stat", "n_pairs_valid", "dispersion", "strike_atm_lo", "strike_atm_hi", "expiration_used",
            "same_spot_symbols"]
    return s[["effective_date", "act_symbol", "screen_stat", "screen_fail"]], fl[cols].reset_index(drop=True), summary


# --------------------------------------------------------------------------------------
# 3. Matching
# --------------------------------------------------------------------------------------
def match_events(ev: pd.DataFrame, presence: pd.DataFrame) -> pd.DataFrame:
    """presence: act_symbol, effective_date (non-redundant snapshots where the symbol has quotes), date (label)."""
    ev = ev.copy()
    E = ev["E"]
    is_amc = ev["when_kind"].values == "AMC"
    e_idx_le = tdidx(E)                                  # last trading day <= E
    is_td = td_from_idx(e_idx_le) == pd.DatetimeIndex(E)
    ev["E_is_trading_day"] = np.asarray(is_td)
    # AMC: T_pre = last td <= E ; T_post = first td > E
    # BMO: T_pre = last td <  E ; T_post = first td >= E
    t_pre_idx = np.where(is_amc, e_idx_le, np.where(is_td, e_idx_le - 1, e_idx_le))
    t_post_idx = np.where(is_amc, e_idx_le + 1, np.where(is_td, e_idx_le, e_idx_le + 1))
    ev["T_pre_idx"], ev["T_post_idx"] = t_pre_idx, t_post_idx
    ev["T_pre"], ev["T_post"] = td_from_idx(t_pre_idx), td_from_idx(t_post_idx)

    pres = presence.copy()
    pres["ti"] = tdidx(pres["effective_date"])
    pres = pres.sort_values(["act_symbol", "ti"])
    groups = {s: (g["ti"].to_numpy(), g["effective_date"].to_numpy(), g["date"].to_numpy())
              for s, g in pres.groupby("act_symbol", sort=False)}
    n = len(ev)
    d_pre = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    d_post = d_pre.copy()
    lab_pre, lab_post = d_pre.copy(), d_pre.copy()
    lag_pre = np.full(n, np.nan)
    lag_post = np.full(n, np.nan)
    syms = ev["act_symbol"].to_numpy()
    for i in range(n):
        g = groups.get(syms[i])
        if g is None:
            continue
        ti, eff, lab = g
        j = np.searchsorted(ti, t_pre_idx[i], side="right") - 1
        if j >= 0 and t_pre_idx[i] - ti[j] <= MAX_LAG:
            d_pre[i], lab_pre[i], lag_pre[i] = eff[j], lab[j], t_pre_idx[i] - ti[j]
        k = np.searchsorted(ti, t_post_idx[i], side="left")
        if k < len(ti) and ti[k] - t_post_idx[i] <= MAX_LAG:
            d_post[i], lab_post[i], lag_post[i] = eff[k], lab[k], ti[k] - t_post_idx[i]
    ev["d_pre"], ev["d_post"] = d_pre, d_post
    ev["date_label_pre"], ev["date_label_post"] = lab_pre, lab_post
    ev["lag_pre"], ev["lag_post"] = lag_pre, lag_post
    ev["symbol_in_database"] = ev["act_symbol"].isin(groups.keys())
    ev["matched"] = ev["d_pre"].notna() & ev["d_post"].notna()
    ev["fail_reason"] = np.select(
        [~ev["symbol_in_database"], ev["d_pre"].isna() & ev["d_post"].isna(), ev["d_pre"].isna(), ev["d_post"].isna()],
        ["symbol never quoted", "no snapshot within 3 trading days on either side", "no pre-event snapshot",
         "no post-event snapshot"], default="")
    ok = ev["matched"].values
    dp_idx = np.where(ok, tdidx(ev["d_pre"].fillna(WINDOW_START)), -1)
    dq_idx = np.where(ok, tdidx(ev["d_post"].fillna(WINDOW_START)), -1)
    ev["d_pre_idx"], ev["d_post_idx"] = dp_idx, dq_idx
    ev["diffusion_days"] = np.where(ok, dq_idx - dp_idx - 1, np.nan)
    return ev


# --------------------------------------------------------------------------------------
# 4. Exact ATM half-spread for the parity pairs (key-filtered duckdb read)
# --------------------------------------------------------------------------------------
CACHE_HS = kd.DATA_DERIVED / "cache_sample_events" / "atm_half_spread.parquet"


def atm_half_spread(keys: pd.DataFrame) -> pd.DataFrame:
    """keys: date (label), act_symbol, expiration_used, strike_atm_lo, strike_atm_hi.
    Returns date, act_symbol, half_spread_atm (mean over the pairs' strikes of the average call/put half-spread),
    n_atm_pairs.  The result for every key (missing where no pair is valid) is cached in
    data/derived/cache_sample_events/atm_half_spread.parquet; the options database is read only when the cache is
    missing or does not cover every key, so that the step runs from the replication archive without the database."""
    keys = keys.drop_duplicates(["date", "act_symbol"]).copy()
    keys["date"] = pd.to_datetime(keys["date"])
    keys["expiration_used"] = pd.to_datetime(keys["expiration_used"])
    if CACHE_HS.exists():
        c = to_ns(pd.read_parquet(CACHE_HS), ["date"])
        have = set(zip(c["date"], c["act_symbol"]))
        want = set(zip(keys["date"], keys["act_symbol"]))
        if want <= have:
            c = c[[k in want for k in zip(c["date"], c["act_symbol"])]]
            hs = c.dropna(subset=["half_spread_atm"]).sort_values(["date", "act_symbol"]).reset_index(drop=True)
            hs["n_atm_pairs"] = hs["n_atm_pairs"].astype("int64")
            log(f"    ATM half-spreads of {len(want):,} keys from the cache {CACHE_HS.name}")
            return hs[["date", "act_symbol", "half_spread_atm", "n_atm_pairs"]]
    con = kd.duckdb_connect()
    out = []
    months = sorted(set(keys["date"].dt.to_period("M")))
    for i, m in enumerate(months):
        k = keys[keys["date"].dt.to_period("M") == m]
        con.register("k", k)
        df = con.execute(f"""
            SELECT o.date, o.act_symbol, o.strike, o.call_put, o.bid, o.ask
            FROM {kd.opt_scan()} o JOIN k ON o.date = k.date AND o.act_symbol = k.act_symbol
                 AND o.expiration = k.expiration_used AND o.strike >= k.strike_atm_lo AND o.strike <= k.strike_atm_hi
            WHERE o.date >= DATE '{m.start_time.date()}' AND o.date <= DATE '{m.end_time.date()}'""").df()
        con.unregister("k")
        if len(df):
            out.append(df)
        if (i + 1) % 12 == 0:
            log(f"    ATM half-spread read: {i + 1}/{len(months)} months, {time.time() - T0:.0f}s")
    con.close()
    q = to_ns(pd.concat(out, ignore_index=True), ["date"])
    q = q[(q["bid"] > 0) & (q["ask"] > q["bid"])]
    q["hs"] = 0.5 * (q["ask"] - q["bid"])
    w = q.pivot_table(index=["date", "act_symbol", "strike"], columns="call_put", values="hs", aggfunc="first")
    w = w.dropna(subset=["Call", "Put"])
    w["hs_pair"] = 0.5 * (w["Call"] + w["Put"])
    agg = w.groupby(["date", "act_symbol"]).agg(half_spread_atm=("hs_pair", "mean"), n_atm_pairs=("hs_pair", "size"))
    agg = agg.reset_index()
    CACHE_HS.parent.mkdir(parents=True, exist_ok=True)
    keys[["date", "act_symbol"]].merge(agg, on=["date", "act_symbol"], how="left").to_parquet(CACHE_HS, index=False)
    return agg


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main() -> None:
    summary: dict = {"generated_utc": kd.utc_now_iso(), "parameters": {
        "window": [d10(WINDOW_START), d10(WINDOW_END)], "dev_end": d10(DEV_END), "cluster_days": CLUSTER_DAYS,
        "max_lag_tdays": MAX_LAG, "dte_min": DTE_MIN, "dte_max": DTE_MAX, "weekly_max_days_after_E": WEEKLY_MAX_DAYS,
        "hv_window_tdays": HV_WINDOW, "hv_max_gap_tdays": HV_MAX_GAP, "event_pad_tdays": EVENT_PAD,
        "min_past_for_dj_hist": MIN_PAST_DJ, "projection_step_days": PROJ_STEP_DAYS}}

    # ---------------------------------------------------------------- inputs
    log("loading inputs")
    snap = pd.read_parquet(kd.DATA_DERIVED / "snapshots.parquet")
    cov = pd.read_parquet(kd.DATA_DERIVED / "coverage.parquet",
                          columns=["date", "act_symbol", "expiration", "n_pairs", "n_strikes", "med_rel_spread",
                                   "is_monthly", "effective_date", "is_redundant", "dte_eff"])
    cov = cov[~cov["is_redundant"]].copy()
    cov = to_ns(cov, ["date", "expiration", "effective_date"])
    cov = cov[cov["dte_eff"] >= 1]
    par = to_ns(pd.read_parquet(kd.DATA_DERIVED / "parity_spot.parquet"), ["date", "effective_date", "expiration_used"])
    iv = to_ns(pd.read_parquet(kd.DATA_DERIVED / "atm_iv.parquet",
                               columns=["effective_date", "act_symbol", "expiration", "dte", "T", "S_parity", "strike_atm",
                                        "atm_iv", "mid_call", "mid_put"]), ["effective_date", "expiration"])
    snap = to_ns(snap, ["date", "effective_date"])
    rates = to_ns(pd.read_parquet(kd.DATA_DERIVED / "rates_daily.parquet")[["date", "r_1m", "vix"]], ["date"])
    ec = to_ns(pd.read_parquet(kd.DATA_RAW / "earnings_calendar.parquet"), ["date"])
    div = to_ns(pd.read_parquet(kd.DATA_RAW / "dividends.parquet"), ["ex_date"]).drop_duplicates(["act_symbol", "ex_date"])
    spl = to_ns(pd.read_parquet(kd.DATA_RAW / "splits.parquet"), ["ex_date"])
    spl = spl.sort_values(["act_symbol", "ex_date"])
    # de-duplicate announcement/effective rows of the same split within 60 days
    dup = (spl.groupby(["act_symbol", "to_factor", "for_factor"])["ex_date"].diff().dt.days <= 60)
    spl = spl[~dup.fillna(False)].copy()
    spl["log_factor"] = np.log(spl["to_factor"] / spl["for_factor"])
    summary["splits_deduplicated_rows_dropped"] = int(dup.fillna(False).sum())

    presence = cov[["act_symbol", "effective_date", "date"]].drop_duplicates(["act_symbol", "effective_date"])
    symbol_range = presence.groupby("act_symbol")["effective_date"].agg(first_eff="min", last_eff="max")
    option_symbols = set(symbol_range.index)
    summary["option_symbols_in_database"] = len(option_symbols)

    # ---------------------------------------------------------------- 1. calendar
    log("cleaning the calendar")
    ev, funnel = clean_calendar(ec, option_symbols)
    summary["calendar_funnel"] = funnel
    log(f"  {funnel['calendar_rows']} rows -> {funnel['rows_option_symbols']} option-symbol rows -> "
        f"{funnel['events_in_window']} cleaned events in the window ({funnel['events_symbols']} symbols)")

    # ---------------------------------------------------------------- 2. firm ids
    rename_eff, accepted, rejected = build_firm_map(symbol_range)
    summary["renames_accepted"] = accepted
    summary["renames_rejected"] = rejected
    summary["renames_excluded_by_design"] = [{"old": o, "new": n, "reason": r} for o, n, r in EXCLUDED_RENAMES]
    summary["reuse_splits"] = REUSE_SPLITS
    ev["firm_id"] = firm_id_of(ev["act_symbol"], ev["E"], rename_eff)

    # ---------------------------------------------------------------- 4b. spot-consistency screen (every parity spot)
    log("spot-consistency screen of the parity-spot series")
    scr_all, scr_fail, scr_sum = spot_screen(par, rename_eff)
    summary["spot_screen"] = scr_sum
    log(f"  {scr_sum['spots_tested']:,} of {scr_sum['spots']:,} parity spots tested; {scr_sum['spots_failing']} fail "
        f"(factor {SCREEN_FACTOR:g}); largest passing statistic {scr_sum['largest_passing_stat']:.3f}, smallest "
        f"failing {scr_sum['smallest_failing_stat']}: " + "; ".join(
            f"{f['symbol']} {f['date']} S={f['S']:.2f} (prev {f['S_prev']:.2f}, next {f['S_next']:.2f}; same spot as "
            f"{f['same_spot_symbols'] or 'no other symbol'})" for f in scr_sum["failing_spots"]))
    scr_fail_keys = set(zip(pd.to_datetime(scr_fail["effective_date"]), scr_fail["act_symbol"].astype(str)))
    log(f"  renames accepted {len(accepted)}, rejected {len(rejected)}; firms {ev['firm_id'].nunique()}")
    # duplicates of one announcement under two tickers (the calendar carries both for a few renamed firms)
    dupe = ev.duplicated(["firm_id", "E"], keep=False)
    summary["calendar_funnel"]["events_duplicated_across_tickers"] = int(dupe.sum())

    # ---------------------------------------------------------------- 3. matching
    log("matching d_pre / d_post")
    ev = match_events(ev, presence)
    # resolve cross-ticker duplicates: keep the matched one (or the first)
    ev = ev.sort_values(["firm_id", "E", "matched"], ascending=[True, True, False])
    dup2 = ev.duplicated(["firm_id", "E"], keep="first")
    summary["calendar_funnel"]["events_dropped_as_cross_ticker_duplicates"] = int(dup2.sum())
    ev = ev[~dup2].sort_values(["act_symbol", "E"]).reset_index(drop=True)
    summary["calendar_funnel"]["events_after_duplicate_removal"] = int(len(ev))
    ev["year"] = ev["E"].dt.year
    ev["quarter"] = ev["E"].dt.year.astype(str) + "Q" + ev["E"].dt.quarter.astype(str)
    ev["is_dev"] = ev["E"] <= DEV_END
    ev["is_holdout"] = ~ev["is_dev"]
    # the 2024-07-29 .. 2024-08-09 snapshot gap
    in_gap = (ev["E"] >= "2024-07-26") & (ev["E"] <= "2024-08-12")
    summary["calendar_funnel"]["events_in_2024_07_29_gap"] = int(in_gap.sum())
    summary["calendar_funnel"]["events_in_2024_07_29_gap_unmatched"] = int((in_gap & ~ev["matched"]).sum())
    summary["calendar_funnel"]["events_matched"] = int(ev["matched"].sum())
    summary["calendar_funnel"]["events_unmatched_by_reason"] = ev.loc[~ev["matched"], "fail_reason"].value_counts().to_dict()
    log(f"  matched {int(ev['matched'].sum())} of {len(ev)}; unmatched reasons: "
        f"{summary['calendar_funnel']['events_unmatched_by_reason']}")
    cal_clean = ev.copy()

    # partial-snapshot flags
    partial_dates = set(pd.to_datetime(snap.loc[snap["is_partial"], "effective_date"]))
    ev["pre_is_partial_snapshot"] = ev["d_pre"].isin(partial_dates)
    ev["post_is_partial_snapshot"] = ev["d_post"].isin(partial_dates)

    ev = ev[ev["matched"]].copy().reset_index(drop=True)
    ev["event_id"] = np.arange(len(ev))

    # ---------------------------------------------------------------- 4. spot
    log("parity spots and exact ATM half-spreads")
    pcols = ["effective_date", "act_symbol", "date", "S_parity", "dispersion", "n_pairs_valid", "parity_ok",
             "expiration_used", "dte_used", "strike_atm_lo", "strike_atm_hi"]
    pp = par[pcols].rename(columns={"date": "date_label"})
    keys = pd.concat([
        ev[["d_pre", "act_symbol"]].rename(columns={"d_pre": "effective_date"}),
        ev[["d_post", "act_symbol"]].rename(columns={"d_post": "effective_date"})]).drop_duplicates()
    pk = keys.merge(pp, on=["effective_date", "act_symbol"], how="inner")
    hs = atm_half_spread(pk.rename(columns={"date_label": "date"})[["date", "act_symbol", "expiration_used",
                                                                      "strike_atm_lo", "strike_atm_hi"]])
    pk = pk.merge(hs.rename(columns={"date": "date_label"}), on=["date_label", "act_symbol"], how="left")
    pk["tol"] = np.maximum(0.01 * pk["S_parity"], 2.0 * pk["half_spread_atm"].fillna(0.0))
    pk["parity_ok_adj"] = (pk["n_pairs_valid"] >= 2) & (pk["dispersion"] * pk["S_parity"] <= pk["tol"]) & (pk["S_parity"] > 0)
    pk["parity_ok_plain"] = pk["parity_ok"].astype(bool)

    def attach(side: str) -> None:
        nonlocal ev
        cols = {"S_parity": f"S_{side}", "dispersion": f"disp_{side}", "n_pairs_valid": f"n_pairs_{side}",
                "parity_ok_plain": f"parity_ok_plain_{side}", "parity_ok_adj": f"parity_ok_{side}",
                "half_spread_atm": f"half_spread_atm_{side}", "tol": f"parity_tol_{side}",
                "expiration_used": f"parity_expiration_{side}", "dte_used": f"parity_dte_{side}"}
        t = pk[["effective_date", "act_symbol"] + list(cols)].rename(columns=cols)
        ev = ev.merge(t, left_on=[f"d_{side}", "act_symbol"], right_on=["effective_date", "act_symbol"], how="left")
        ev = ev.drop(columns=["effective_date"])
        ev[f"parity_ok_{side}"] = ev[f"parity_ok_{side}"].fillna(False).astype(bool)
        ev[f"parity_ok_plain_{side}"] = ev[f"parity_ok_plain_{side}"].fillna(False).astype(bool)

    attach("pre")
    attach("post")
    ev["parity_ok"] = ev["parity_ok_pre"] & ev["parity_ok_post"]
    ev["parity_ok_plain"] = ev["parity_ok_plain_pre"] & ev["parity_ok_plain_post"]
    # the screen's verdict on the two event spots (an untested spot -- first or last of its series -- passes)
    for side in ("pre", "post"):
        t = scr_all.rename(columns={"effective_date": f"d_{side}", "screen_stat": f"spot_screen_stat_{side}",
                                    "screen_fail": "_fail"})
        ev = ev.merge(t, on=[f"d_{side}", "act_symbol"], how="left")
        ev[f"spot_screen_ok_{side}"] = ~ev["_fail"].astype("boolean").fillna(False).astype(bool)
        ev = ev.drop(columns=["_fail"])
    ev["spot_screen_ok"] = ev["spot_screen_ok_pre"] & ev["spot_screen_ok_post"]
    fe = ev[~ev["spot_screen_ok"]]
    summary["spot_screen"]["events_failing"] = [
        dict(event_id=int(r.event_id), symbol=str(r.act_symbol), E=d10(r.E), d_pre=d10(r.d_pre), d_post=d10(r.d_post),
             side="pre" if not r.spot_screen_ok_pre else "post", S_pre=float(r.S_pre), S_post=float(r.S_post),
             stat_pre=float(r.spot_screen_stat_pre), stat_post=float(r.spot_screen_stat_post),
             parity_ok=bool(r.parity_ok), is_dev=bool(r.E <= DEV_END))
        for r in fe.itertuples(index=False)]
    summary["spot_screen"]["events_failing_n"] = int(len(fe))
    summary["spot_screen"]["events_failing_with_parity_ok"] = int(fe["parity_ok"].sum())
    log(f"  matched events with a failing spot: {len(fe)} ({int(fe['parity_ok'].sum())} of them pass the tolerance "
        f"rule): " + "; ".join(f"{r.act_symbol} {r.E:%Y-%m-%d}" for r in fe.itertuples()))
    ev["has_spot_pre"] = ev["S_pre"].notna()
    ev["has_spot_post"] = ev["S_post"].notna()
    summary["parity"] = {
        "matched_events": int(len(ev)),
        "with_spot_both": int((ev["has_spot_pre"] & ev["has_spot_post"]).sum()),
        "ok_adjusted_rule": int(ev["parity_ok"].sum()), "ok_plain_1pct_rule": int(ev["parity_ok_plain"].sum()),
        "ok_adjusted_not_plain": int((ev["parity_ok"] & ~ev["parity_ok_plain"]).sum()),
        "ok_plain_not_adjusted": int((ev["parity_ok_plain"] & ~ev["parity_ok"]).sum()),
        "median_half_spread_atm_pre": float(ev["half_spread_atm_pre"].median()),
        "median_tol_over_S_pre": float((ev["parity_tol_pre"] / ev["S_pre"]).median()),
    }
    log(f"  parity ok (adjusted) {summary['parity']['ok_adjusted_rule']}, plain 1% {summary['parity']['ok_plain_1pct_rule']}")

    # ---------------------------------------------------------------- rates
    ev = ev.merge(rates.rename(columns={"date": "d_pre"}), on="d_pre", how="left")
    ev = ev.merge(rates.rename(columns={"date": "d_post", "r_1m": "r_1m_post", "vix": "vix_post"}), on="d_post", how="left")

    # ---------------------------------------------------------------- 5. expirations
    log("expirations")
    ccols = ["effective_date", "act_symbol", "expiration", "dte_eff", "n_pairs", "n_strikes", "med_rel_spread", "is_monthly"]
    cpre = cov[ccols].rename(columns={"effective_date": "d_pre", "dte_eff": "dte_pre", "n_pairs": "n_pairs_cov_pre",
                                      "n_strikes": "n_strikes_pre", "med_rel_spread": "med_rel_spread_pre"})
    cpost = cov[ccols].drop(columns=["is_monthly"]).rename(
        columns={"effective_date": "d_post", "dte_eff": "dte_post", "n_pairs": "n_pairs_cov_post",
                 "n_strikes": "n_strikes_post", "med_rel_spread": "med_rel_spread_post"})
    ex = ev[["event_id", "act_symbol", "E", "d_pre", "d_post", "T_post", "d_pre_idx", "d_post_idx", "S_pre", "S_post",
             "r_1m", "r_1m_post"]].merge(cpre, on=["d_pre", "act_symbol"], how="inner")
    ex = ex.merge(cpost, on=["d_post", "act_symbol", "expiration"], how="left")
    ex["present_post"] = ex["dte_post"].notna()
    ex["contains_event"] = ex["expiration"] >= ex["T_post"]
    ex["primary"] = (ex["present_post"] & ex["contains_event"] & (ex["dte_pre"] >= DTE_MIN) & (ex["dte_pre"] <= DTE_MAX))
    ex["secondary"] = (~ex["primary"] & ex["contains_event"]
                       & ((ex["expiration"] - ex["E"]).dt.days <= WEEKLY_MAX_DAYS))
    ex["sample"] = np.select([ex["primary"], ex["secondary"]], ["primary", "secondary"], default="")
    ex = ex[ex["sample"] != ""].copy()
    # trading-year maturities
    ex["exp_idx"] = tdidx(ex["expiration"])
    ex["tdays_pre"] = ex["exp_idx"] - ex["d_pre_idx"]
    ex["tdays_post"] = np.where(ex["present_post"], ex["exp_idx"] - ex["d_post_idx"], np.nan)
    ex["T_pre_trading"] = ex["tdays_pre"] / 252.0
    ex["T_post_trading"] = ex["tdays_post"] / 252.0
    # dividends in (d_pre, expiration] and in (d_post, expiration]
    dv = ex[["event_id", "act_symbol", "expiration", "d_pre", "d_post"]].merge(div, on="act_symbol", how="inner")
    dv_pre = dv[(dv["ex_date"] > dv["d_pre"]) & (dv["ex_date"] <= dv["expiration"])]
    dv_post = dv[(dv["ex_date"] > dv["d_post"]) & (dv["ex_date"] <= dv["expiration"])]
    ex = ex.merge(dv_pre.groupby(["event_id", "expiration"])["amount"].sum().rename("div_pre").reset_index(),
                  on=["event_id", "expiration"], how="left")
    ex = ex.merge(dv_post.groupby(["event_id", "expiration"])["amount"].sum().rename("div_post").reset_index(),
                  on=["event_id", "expiration"], how="left")
    ex["div_pre"] = ex["div_pre"].fillna(0.0)
    ex["div_post"] = ex["div_post"].fillna(0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ex["q_pre"] = np.where(ex["div_pre"] > 0, ex["div_pre"] / (ex["S_pre"] * ex["T_pre_trading"]), 0.0)
        ex["q_post"] = np.where(ex["div_post"] > 0, ex["div_post"] / (ex["S_post"] * ex["T_post_trading"]), 0.0)
    ex["has_dividend_pre"] = ex["div_pre"] > 0
    # ATM IV pre / post for the expiration
    ivp = iv.rename(columns={"effective_date": "d_pre", "atm_iv": "atm_iv_pre", "mid_call": "atm_mid_call_pre",
                             "mid_put": "atm_mid_put_pre", "strike_atm": "strike_atm_pre"})[
        ["d_pre", "act_symbol", "expiration", "atm_iv_pre", "atm_mid_call_pre", "atm_mid_put_pre", "strike_atm_pre"]]
    ivq = iv.rename(columns={"effective_date": "d_post", "atm_iv": "atm_iv_post", "mid_call": "atm_mid_call_post",
                             "mid_put": "atm_mid_put_post"})[["d_post", "act_symbol", "expiration", "atm_iv_post",
                                                             "atm_mid_call_post", "atm_mid_put_post"]]
    ex = ex.merge(ivp, on=["d_pre", "act_symbol", "expiration"], how="left")
    ex = ex.merge(ivq, on=["d_post", "act_symbol", "expiration"], how="left")
    ex["straddle_implied_move_pre"] = (ex["atm_mid_call_pre"] + ex["atm_mid_put_pre"]) / ex["S_pre"]
    ex = ex.sort_values(["event_id", "expiration"]).reset_index(drop=True)
    ex["exp_rank_pre"] = ex.groupby("event_id").cumcount()
    ex = ex.drop(columns=["d_pre_idx", "d_post_idx", "exp_idx", "r_1m", "r_1m_post", "S_pre", "S_post"])

    prim = ex[ex["sample"] == "primary"]
    gp = prim.groupby("event_id")
    agg = gp.agg(n_kept_expirations=("expiration", "size"), spread_pre_median=("med_rel_spread_pre", "median"),
                 any_dividend_in_life=("has_dividend_pre", "any"))
    agg["kept_expirations"] = gp["expiration"].apply(lambda s: [d10(x) for x in s])
    agg["kept_dte"] = gp["dte_pre"].apply(lambda s: [int(x) for x in s])
    agg["kept_is_monthly"] = gp["is_monthly"].apply(lambda s: [bool(x) for x in s])
    agg = agg.reset_index()
    ev = ev.merge(agg, on="event_id", how="left")
    ev["n_kept_expirations"] = ev["n_kept_expirations"].fillna(0).astype(int)
    ev["n_secondary_expirations"] = ev["event_id"].map(ex[ex["sample"] == "secondary"].groupby("event_id").size()).fillna(0).astype(int)
    # nearest expiration containing the event at d_pre (any sample), its ATM IV pre/post and straddle move
    near = (ex[ex["contains_event"]].sort_values(["event_id", "expiration"]).groupby("event_id").first()
            [["expiration", "dte_pre", "atm_iv_pre", "atm_iv_post", "straddle_implied_move_pre", "present_post"]]
            .rename(columns={"expiration": "near_expiration", "dte_pre": "near_dte_pre", "atm_iv_pre": "atm_iv_pre_near",
                             "atm_iv_post": "atm_iv_post_near", "straddle_implied_move_pre": "straddle_implied_move",
                             "present_post": "near_present_post"}).reset_index())
    ev = ev.merge(near, on="event_id", how="left")
    # ATM IV at d_pre / d_post of the shortest *kept* expiration (same contract both days)
    kn = (prim.sort_values(["event_id", "expiration"]).groupby("event_id").first()
          [["expiration", "dte_pre", "atm_iv_pre", "atm_iv_post"]]
          .rename(columns={"expiration": "kept_near_expiration", "dte_pre": "kept_near_dte",
                           "atm_iv_pre": "atm_iv_pre_kept", "atm_iv_post": "atm_iv_post_kept"}).reset_index())
    ev = ev.merge(kn, on="event_id", how="left")

    # ---------------------------------------------------------------- 9. DJ decomposition at d_pre
    log("Dubinsky-Johannes two-expiry decomposition")
    cand = ev[["event_id", "act_symbol", "d_pre", "T_post"]].merge(
        iv[["effective_date", "act_symbol", "expiration", "dte", "T", "atm_iv"]].rename(columns={"effective_date": "d_pre"}),
        on=["d_pre", "act_symbol"], how="inner")
    cand = cand[(cand["expiration"] >= cand["T_post"]) & cand["atm_iv"].notna() & (cand["atm_iv"] > 0.05) & (cand["atm_iv"] < 3)]
    cand = cand.sort_values(["event_id", "expiration"])
    cand["rk"] = cand.groupby("event_id").cumcount()
    two = cand[cand["rk"] <= 1].pivot_table(index="event_id", columns="rk", values=["T", "atm_iv", "dte"], aggfunc="first")
    two.columns = [f"{a}_{b}" for a, b in two.columns]
    two = two.dropna(subset=["T_1"]) if "T_1" in two.columns else two.iloc[0:0]
    dj = pd.DataFrame(index=two.index)
    if len(two):
        tS, tL, ivS, ivL = two["T_0"], two["T_1"], two["atm_iv_0"], two["atm_iv_1"]
        var_bg = (ivL**2 * tL - ivS**2 * tS) / (tL - tS)
        dj["dj_sigma_bg2"] = var_bg
        dj["dj_sigma_J2"] = ivS**2 * tS - var_bg * tS
        dj["dj_sigma_bg"] = np.sqrt(np.maximum(var_bg, 0.0))
        dj["dj_sigma_J"] = np.sqrt(np.maximum(dj["dj_sigma_J2"], 0.0))
        dj["dj_negative"] = dj["dj_sigma_J2"] < 0
        dj["dj_dte_short"] = two["dte_0"]
        dj["dj_dte_long"] = two["dte_1"]
        dj["dj_iv_short"] = ivS
        dj["dj_iv_long"] = ivL
    ev = ev.merge(dj.reset_index(), on="event_id", how="left")
    ev["dj_available"] = ev["dj_sigma_J2"].notna()
    ev["dj_negative"] = ev["dj_negative"].fillna(False).astype(bool)
    summary["dj"] = {"available": int(ev["dj_available"].sum()), "negative_sigma_J2": int(ev["dj_negative"].sum())}

    # ---------------------------------------------------------------- 7. realized move
    log("realized moves")
    sp = ev[["event_id", "act_symbol", "d_pre", "d_post"]].merge(spl, on="act_symbol", how="inner")
    sp = sp[(sp["ex_date"] > sp["d_pre"]) & (sp["ex_date"] <= sp["d_post"])]
    ev = ev.merge(sp.groupby("event_id")["log_factor"].sum().rename("split_log_factor").reset_index(), on="event_id", how="left")
    ev["split_log_factor"] = ev["split_log_factor"].fillna(0.0)
    ev["split_between_pre_post"] = ev["split_log_factor"] != 0
    dw = ev[["event_id", "act_symbol", "d_pre", "d_post"]].merge(div, on="act_symbol", how="inner")
    dw = dw[(dw["ex_date"] > dw["d_pre"]) & (dw["ex_date"] <= dw["d_post"])]
    ev = ev.merge(dw.groupby("event_id")["amount"].sum().rename("div_between_pre_post").reset_index(), on="event_id", how="left")
    ev["div_between_pre_post"] = ev["div_between_pre_post"].fillna(0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ev["realized_log_move"] = np.where(
            ev["parity_ok"] & ev["spot_screen_ok"],
            np.log((ev["S_post"] + ev["div_between_pre_post"]) / ev["S_pre"]) + ev["split_log_factor"], np.nan)
    ev["abs_realized_move"] = ev["realized_log_move"].abs()

    # ---------------------------------------------------------------- 8. parity-spot series per firm, HV
    log("background HV from the firm's parity-spot series")
    ser = par[["effective_date", "act_symbol", "S_parity", "dispersion", "n_pairs_valid", "expiration_used"]].copy()
    ser = ser.merge(iv[["effective_date", "act_symbol", "expiration", "mid_call", "mid_put"]].rename(
        columns={"expiration": "expiration_used"}), on=["effective_date", "act_symbol", "expiration_used"], how="left")
    ser = ser.merge(cov[["effective_date", "act_symbol", "expiration", "med_rel_spread"]].rename(
        columns={"expiration": "expiration_used"}), on=["effective_date", "act_symbol", "expiration_used"], how="left")
    approx_hs = 0.5 * ser["med_rel_spread"].fillna(0.0) * 0.5 * (ser["mid_call"].fillna(0.0) + ser["mid_put"].fillna(0.0))
    ser["tol"] = np.maximum(0.01 * ser["S_parity"], 2.0 * approx_hs)
    ser = ser[(ser["n_pairs_valid"] >= 2) & (ser["S_parity"] > 0) & (ser["dispersion"] * ser["S_parity"] <= ser["tol"])]
    summary["hv_series_rows"] = int(len(ser))
    ser["firm_id"] = firm_id_of(ser["act_symbol"], ser["effective_date"], rename_eff)
    ser = ser.sort_values(["firm_id", "effective_date"]).drop_duplicates(["firm_id", "effective_date"], keep="last")
    ser["ti"] = tdidx(ser["effective_date"])
    # spots that fail the spot-consistency screen leave the series (the return then runs between their neighbors)
    in_fail = np.array([(d, a) in scr_fail_keys for d, a in zip(pd.to_datetime(ser["effective_date"]),
                                                                  ser["act_symbol"].astype(str))], dtype=bool)
    summary["hv_series_rows_failing_screen"] = int(in_fail.sum())

    def return_groups(sr: pd.DataFrame) -> dict:
        """Per firm: (ti_prev, ti, return, gap) of consecutive spots, adjusted for dividends and splits."""
        sr = sr.copy()
        # splits / dividends in (d_{i-1}, d_i] -- attach by symbol then sum per interval
        sr["S_prev"] = sr.groupby("firm_id")["S_parity"].shift(1)
        sr["ti_prev"] = sr.groupby("firm_id")["ti"].shift(1)
        sr["d_prev"] = sr.groupby("firm_id")["effective_date"].shift(1)
        sr = sr[sr["S_prev"].notna()].copy()
        sr["gap"] = (sr["ti"] - sr["ti_prev"]).astype(int)
        # dividends: join on symbol and interval (vectorized via merge_asof-like trick: merge then filter)
        dd = sr[["firm_id", "act_symbol", "d_prev", "effective_date"]].reset_index().merge(div, on="act_symbol", how="inner")
        dd = dd[(dd["ex_date"] > dd["d_prev"]) & (dd["ex_date"] <= dd["effective_date"])]
        dadj = dd.groupby("index")["amount"].sum()
        ss = sr[["firm_id", "act_symbol", "d_prev", "effective_date"]].reset_index().merge(spl, on="act_symbol", how="inner")
        ss = ss[(ss["ex_date"] > ss["d_prev"]) & (ss["ex_date"] <= ss["effective_date"])]
        sadj = ss.groupby("index")["log_factor"].sum()
        sr["div_in_interval"] = dadj.reindex(sr.index).fillna(0.0).values if len(dadj) else 0.0
        sr["split_in_interval"] = sadj.reindex(sr.index).fillna(0.0).values if len(sadj) else 0.0
        sr["ret"] = np.log((sr["S_parity"] + sr["div_in_interval"]) / sr["S_prev"]) + sr["split_in_interval"]
        return {f: (g["ti_prev"].to_numpy().astype(int), g["ti"].to_numpy(), g["ret"].to_numpy(), g["gap"].to_numpy())
                for f, g in sr.groupby("firm_id")}

    # past-announcement windows per firm: all cleaned events (matched or not) + backward projections
    ew = cal_clean[["firm_id", "E", "T_pre_idx", "T_post_idx"]].copy()
    proj_rows = []
    first_E = ew.groupby("firm_id")["E"].min()
    data_start = pd.Timestamp("2019-02-08")
    for fid, e0 in first_E.items():
        k = 1
        while True:
            pe = e0 - pd.Timedelta(days=PROJ_STEP_DAYS * k)
            if pe < data_start:
                break
            i0 = int(tdidx([pe])[0])
            proj_rows.append((fid, pe, i0 - 1, i0 + 1, True))
            k += 1
    ew["projected"] = False
    ew = pd.concat([ew, pd.DataFrame(proj_rows, columns=["firm_id", "E", "T_pre_idx", "T_post_idx", "projected"])],
                   ignore_index=True)
    ew["lo"] = ew["T_pre_idx"] - EVENT_PAD
    ew["hi"] = ew["T_post_idx"] + EVENT_PAD
    windows = {f: (g["lo"].to_numpy(), g["hi"].to_numpy(), g["projected"].to_numpy()) for f, g in ew.groupby("firm_id")}
    cal_start_idx = int(tdidx([WINDOW_START])[0])
    fids = ev["firm_id"].to_numpy()
    dpi = ev["d_pre_idx"].to_numpy()

    def hv_loop(ser_groups: dict) -> tuple:
        n = len(ev)
        hv = np.full(n, np.nan)
        hv_n = np.zeros(n, dtype=int)
        hv_sumgap = np.zeros(n, dtype=int)
        hv_excl_events = np.zeros(n, dtype=int)
        hv_uses_proj = np.zeros(n, dtype=bool)
        hv_before_cal = np.zeros(n, dtype=bool)
        for i in range(n):
            g = ser_groups.get(fids[i])
            if g is None:
                continue
            tprev, tcur, ret, gap = g
            lo_w = dpi[i] - HV_WINDOW
            m = (tcur <= dpi[i]) & (tprev >= lo_w) & (gap <= HV_MAX_GAP)
            if not m.any():
                continue
            tp, tc, rr, gg = tprev[m], tcur[m], ret[m], gap[m]
            w = windows.get(fids[i])
            excl = np.zeros(len(tp), dtype=bool)
            used_proj = False
            if w is not None:
                lo, hi, pj = w
                # the return over (tp, tc] overlaps the closed trading-day window [lo, hi] iff tp < hi + 1 and
                # tc > lo - 1, i.e. tp <= hi and tc >= lo
                ov = (tp[:, None] <= hi[None, :]) & (tc[:, None] >= lo[None, :])
                # exclude windows of the current event itself (lo > d_pre) -- they are after the window anyway
                excl = ov.any(axis=1)
                used_proj = bool((ov & pj[None, :]).any())
            rr2, gg2 = rr[~excl], gg[~excl]
            hv_excl_events[i] = int(excl.sum())
            hv_uses_proj[i] = used_proj
            hv_before_cal[i] = lo_w < cal_start_idx
            if len(rr2) >= 10 and gg2.sum() >= 20:
                hv[i] = np.sqrt(252.0 * np.sum(rr2**2) / np.sum(gg2))
                hv_n[i] = len(rr2)
                hv_sumgap[i] = int(gg2.sum())
        return hv, hv_n, hv_sumgap, hv_excl_events, hv_uses_proj, hv_before_cal

    hv, hv_n, hv_sumgap, hv_excl_events, hv_uses_proj, hv_before_cal = hv_loop(return_groups(ser[~in_fail]))
    # the same estimator on the series with the failing spots, for the record of what the screen changed
    hv_u, hv_n_u = hv_loop(return_groups(ser))[:2]
    chg = ~((hv == hv_u) | (np.isnan(hv) & np.isnan(hv_u))) | (hv_n != hv_n_u)
    summary["spot_screen"]["sigma_hv_changed"] = [
        dict(event_id=int(ev.at[i, "event_id"]), symbol=str(ev.at[i, "act_symbol"]), E=d10(ev.at[i, "E"]),
             sigma_hv=float(hv[i]), sigma_hv_without_screen=float(hv_u[i]), n_returns=int(hv_n[i]),
             n_returns_without_screen=int(hv_n_u[i]))
        for i in np.flatnonzero(chg)]
    log(f"  sigma_hv changed by the screen for {int(chg.sum())} events: " + "; ".join(
        f"{d['symbol']} {d['E']} {d['sigma_hv_without_screen']:.3f} -> {d['sigma_hv']:.3f}"
        for d in summary["spot_screen"]["sigma_hv_changed"]))
    ev["sigma_hv"] = hv
    ev["hv_n_returns"] = hv_n
    ev["hv_sum_gaps"] = hv_sumgap
    ev["hv_excluded_returns"] = hv_excl_events
    ev["hv_uses_projected_windows"] = hv_uses_proj
    ev["hv_window_before_calendar_start"] = hv_before_cal
    summary["hv"] = {"available": int(np.isfinite(hv).sum()), "median_sigma_hv": float(np.nanmedian(hv)),
                     "median_n_returns": float(np.median(hv_n[hv_n > 0])) if (hv_n > 0).any() else None,
                     "events_with_projected_windows": int(hv_uses_proj.sum()),
                     "events_window_before_calendar_start": int(hv_before_cal.sum())}

    # ---------------------------------------------------------------- 10. past announcement moves
    log("past announcement moves")
    ev = ev.sort_values(["firm_id", "E"]).reset_index(drop=True)
    past_moves: list = [None] * len(ev)
    n_past = np.zeros(len(ev), dtype=int)
    hist_sj = np.full(len(ev), np.nan)
    past_abs_mean = np.full(len(ev), np.nan)
    for fid, g in ev.groupby("firm_id", sort=False):
        idx = g.index.to_numpy()
        moves = g["realized_log_move"].to_numpy()
        dpost = g["d_post_idx"].to_numpy()
        dpre = g["d_pre_idx"].to_numpy()
        for a, i in enumerate(idx):
            prior = [moves[b] for b in range(a) if np.isfinite(moves[b]) and dpost[b] <= dpre[a]]
            past_moves[i] = [float(x) for x in prior]
            n_past[i] = len(prior)
            if prior:
                arr = np.asarray(prior)
                past_abs_mean[i] = float(np.mean(np.abs(arr)))
                if len(prior) >= MIN_PAST_DJ:
                    hist_sj[i] = float(np.sqrt(np.mean(arr**2)))
    ev["past_moves"] = past_moves
    ev["n_past"] = n_past
    ev["hist_sigma_J"] = hist_sj
    ev["past_abs_move_mean"] = past_abs_mean

    # ---------------------------------------------------------------- final sample flag and terciles
    ev["in_sample"] = ev["parity_ok"] & ev["spot_screen_ok"] & (ev["n_kept_expirations"] >= 1)
    ev["in_secondary"] = ev["parity_ok_pre"] & ev["spot_screen_ok_pre"] & (ev["n_secondary_expirations"] >= 1)
    ev["sample_fail_reason"] = np.select(
        [~ev["parity_ok"], ~ev["spot_screen_ok"], ev["n_kept_expirations"] < 1],
        ["parity spot outside the tolerance rule", "parity spot fails the spot-consistency screen",
         "no primary expiration"], default="")
    summary["spot_screen"]["events_removed_from_primary_sample"] = [
        dict(event_id=int(r.event_id), symbol=str(r.act_symbol), E=d10(r.E))
        for r in ev[ev["parity_ok"] & ~ev["spot_screen_ok"] & (ev["n_kept_expirations"] >= 1)].itertuples()]
    dev = ev[ev["in_sample"] & ev["is_dev"]]
    cuts: dict = {}

    def tercile(col: str, name: str) -> None:
        x = dev[col].dropna()
        q1, q2 = float(x.quantile(1 / 3)), float(x.quantile(2 / 3))
        cuts[name] = {"q1": q1, "q2": q2, "n_dev": int(len(x))}
        v = ev[col]
        ev[name] = np.where(v.isna(), np.nan, np.where(v <= q1, 1, np.where(v <= q2, 2, 3)))

    tercile("S_pre", "tercile_price")
    tercile("past_abs_move_mean", "tercile_past_move")
    tercile("vix", "tercile_vix")
    tercile("spread_pre_median", "tercile_spread")
    summary["tercile_cuts_dev"] = cuts

    # ---------------------------------------------------------------- funnel
    def counts(mask) -> dict:
        return {"all": int(mask.sum()), "dev": int((mask & ev["is_dev"]).sum()), "holdout": int((mask & ev["is_holdout"]).sum())}

    cc = cal_clean
    summary["funnel"] = {
        "cleaned_events": {"all": int(len(cc)), "dev": int((cc["E"] <= DEV_END).sum()), "holdout": int((cc["E"] > DEV_END).sum())},
        "matched": counts(pd.Series(True, index=ev.index)),
        "spot_both": counts(ev["has_spot_pre"] & ev["has_spot_post"]),
        "parity_ok": counts(ev["parity_ok"]),
        "parity_ok_plain": counts(ev["parity_ok_plain"]),
        "spot_screen_ok": counts(ev["parity_ok"] & ev["spot_screen_ok"]),
        "kept_expiration": counts(ev["in_sample"]),
        "secondary_sample_events": counts(ev["in_secondary"]),
        "firms_in_sample": {"all": int(ev.loc[ev["in_sample"], "firm_id"].nunique()),
                            "dev": int(ev.loc[ev["in_sample"] & ev["is_dev"], "firm_id"].nunique()),
                            "holdout": int(ev.loc[ev["in_sample"] & ev["is_holdout"], "firm_id"].nunique())},
        "primary_event_expirations": int((ex["sample"] == "primary").sum()),
        "secondary_event_expirations": int((ex["sample"] == "secondary").sum()),
    }
    # sensitivity of the 1% rule by price tercile (in-sample events under the adjusted rule)
    ins = ev[ev["in_sample"]]
    sens = {}
    for t in (1, 2, 3):
        m = ins["tercile_price"] == t
        sens[str(t)] = {"n": int(m.sum()), "would_fail_plain_1pct": int((m & ~ins["parity_ok_plain"]).sum()),
                        "S_range": [float(ins.loc[m, "S_pre"].min()) if m.any() else None,
                                    float(ins.loc[m, "S_pre"].max()) if m.any() else None]}
    sens["all"] = {"n": int(len(ins)), "would_fail_plain_1pct": int((~ins["parity_ok_plain"]).sum())}
    summary["parity_sensitivity_by_price_tercile"] = sens
    # events that pass the plain rule but fail the adjusted rule are the ones where a wide ATM spread does not
    # help; count them too
    summary["parity_sensitivity"] = {
        "events_pass_adjusted_fail_plain": int((ev["parity_ok"] & ~ev["parity_ok_plain"]).sum()),
        "events_pass_plain_fail_adjusted": int((ev["parity_ok_plain"] & ~ev["parity_ok"]).sum()),
        "in_sample_under_plain_rule": int((ev["parity_ok_plain"] & ev["spot_screen_ok"]
                                           & (ev["n_kept_expirations"] >= 1)).sum()),
        "in_sample_under_adjusted_rule": int(ev["in_sample"].sum()),
    }
    # lags
    summary["lags"] = {
        "lag_pre_counts": ev.loc[ev["in_sample"], "lag_pre"].value_counts().sort_index().to_dict(),
        "lag_post_counts": ev.loc[ev["in_sample"], "lag_post"].value_counts().sort_index().to_dict(),
        "diffusion_days_counts": ev.loc[ev["in_sample"], "diffusion_days"].value_counts().sort_index().to_dict(),
    }
    summary["flags_in_sample"] = {
        "when_imputed": int(ins["when_imputed"].sum()), "E_not_trading_day": int((~ins["E_is_trading_day"]).sum()),
        "pre_partial_snapshot": int(ins["pre_is_partial_snapshot"].sum()),
        "post_partial_snapshot": int(ins["post_is_partial_snapshot"].sum()),
        "split_between_pre_post": int(ins["split_between_pre_post"].sum()),
        "dividend_between_pre_post": int((ins["div_between_pre_post"] > 0).sum()),
        "dj_available": int(ins["dj_available"].sum()), "dj_negative": int(ins["dj_negative"].sum()),
        "sigma_hv_available": int(ins["sigma_hv"].notna().sum()),
        "hist_sigma_J_available": int(ins["hist_sigma_J"].notna().sum()),
        "n_past_ge4": int((ins["n_past"] >= 4).sum()),
    }

    # ---------------------------------------------------------------- write
    ev = ev.sort_values(["E", "act_symbol"]).reset_index(drop=True)
    ex = ex.merge(ev[["event_id", "in_sample", "in_secondary", "is_dev", "firm_id"]], on="event_id", how="left")
    ex["use"] = np.where(ex["sample"] == "primary", ex["in_sample"], ex["in_secondary"])
    drop_cols = ["T_pre_idx", "T_post_idx", "d_pre_idx", "d_post_idx"]
    ev_out = ev.drop(columns=[c for c in drop_cols if c in ev.columns])
    ev_out.to_parquet(kd.DATA_DERIVED / "events.parquet", index=False)
    ex.to_parquet(kd.DATA_DERIVED / "sample_expirations.parquet", index=False)
    scr_fail.to_parquet(kd.DATA_DERIVED / "spot_screen.parquet", index=False)
    cal_clean.drop(columns=[c for c in drop_cols if c in cal_clean.columns]).to_parquet(
        kd.DATA_DERIVED / "sample_calendar_clean.parquet", index=False)
    summary["rows"] = {"events": int(len(ev_out)), "sample_expirations": int(len(ex)), "calendar_clean": int(len(cal_clean)),
                       "spot_screen_failing_spots": int(len(scr_fail))}
    summary["runtime_s"] = round(time.time() - T0, 1)
    summary["log"] = LOG
    kd.write_json(kd.OUTPUT_DIR / "sample_events_summary.json", summary)
    log(f"events.parquet: {len(ev_out)} matched events, {int(ev['in_sample'].sum())} in the primary sample "
        f"({summary['funnel']['kept_expiration']['dev']} dev / {summary['funnel']['kept_expiration']['holdout']} holdout); "
        f"{summary['funnel']['primary_event_expirations']} event-expirations; runtime {summary['runtime_s']}s")


if __name__ == "__main__":
    main()
