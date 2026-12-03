"""results_price.py -- model prices of the 2020-2025 main study (announcements 2020-01-22 .. 2025-04-22).

Every pre-event quote with keep == True in data/derived/sample_quotes.parquet is priced at its pre-event snapshot
d_pre with information available at d_pre only.  The same contract at d_post (post_linked) is priced with each
model's background diffusion only, because the announcement has passed.  No pricing error, metric or table is
computed here; results_analysis.py does that.

Models (European unless stated; S = parity spot S_pre, r = 1-month Treasury at d_pre, q = D/(S T) of the quote's
expiration, T = trading days / 252; option-implied volatilities in the inputs are calendar-time quantities, see
"Clocks" below)
  BS-HV             Black-Scholes, sigma = sigma_hv (trailing 120-day parity-spot volatility, events.parquet)
  CRR-HV            American CRR binomial with sigma_hv, control variate: BS-HV + [CRR_am(n) - CRR_eu(n)] on one tree
                    (puts, and calls whose life holds an ex-dividend date; other calls equal BS-HV)
  BS-IVlong         Black-Scholes with the ATM IV of the longer expiration of the decomposition pair (dj_iv_long)
  Mkt-ATM           Black-Scholes with the ATM IV of the quote's own expiration (atm_iv_pre): the efficiency reference
  DJ-hist           Black-Scholes with total variance sigma_hv^2 T + hist_sigma_J^2 (n_past >= 4)
  DJ-implied        Black-Scholes with background dj_sigma_bg and announcement variance dj_sigma_J^2 (two-expiry
                    decomposition of events.parquet; priced when both are positive)
  Kou-SEJ-P         Kou-SEJ, lambda = 0, background sigma_hv, double-exponential announcement law fitted to the firm's
                    prior announcement moves by the estimator of recent_price.hist_law / scaled_law (shape from the
                    sign-split means, scale from the diffusion-corrected second moment mean(x^2 - sigma_hv^2 dd/252));
                    n_past >= 4, otherwise not priced
  Kou-SEJ-Q         primary, the specification of the recent study (recent_price.calib_q): announcement shape (p_E,
                    eta ratio) from the firm's history (the pooled-sample shape when the firm law is undefined),
                    background sigma and announcement variance chosen by least squares so that the model's ATM IVs of
                    the two expirations of the decomposition pair equal the market's
  Kou-SEJ-Q-prereg  the literal pre-registered variant: announcement variance dj_sigma_J^2, background dj_sigma_bg,
                    asymmetry from the pre-event skew of the near expiration (rule in prereg_skew below)
  Kou-SEJ-Q-Am      American Kou-SEJ-Q on a stratified 10% subsample of events (strata year x tercile_past_move):
                    COS European price + early-exercise premium EEP = FD American - FD European on the same grid
                    (puts, and calls whose life holds an ex-dividend date)

Clocks.  sigma_hv is estimated from trading-day returns and accrues over T (trading years).  Every option-implied
volatility input (atm_iv_pre, atm_iv_post, dj_iv_long, dj_sigma_bg; atm_iv.parquet uses T = DTE/365 and q = 0) is
a calendar-time volatility: it accrues over the quote's calendar life DTE/365 and enters the trading-time pricer as
sigma_eff = sigma_cal sqrt((DTE/365)/T).  The Kou-SEJ-Q background is calibrated in the same calendar clock, so
DJ-implied, Kou-SEJ-Q and Kou-SEJ-Q-prereg differ only in the announcement law.  Announcement variances are
unit-free.  The announcement time is t_E = (lag_pre + 0.01)/252 (only the American FD depends on it).

Post-event leg (post_linked quotes, at S_post, r_1m_post, q_post, T_post): BS-HV, CRR-HV, DJ-hist and Kou-SEJ-P use
sigma_hv; DJ-implied and Kou-SEJ-Q-prereg use dj_sigma_bg; Kou-SEJ-Q and Kou-SEJ-Q-Am its calibrated background;
BS-IVlong dj_iv_long; Mkt-ATM the post-event ATM IV of the same expiration (atm_iv_post).  American post prices
(CRR-HV, Kou-SEJ-Q-Am) by the CRR control variate.

Every model price is inverted to a Black-Scholes implied volatility at the quote's own S, r, q, T (the convention of
the market IVs in sample_quotes.parquet, kousej.data.implied_vol, bracket (1e-4, 10)).

Pre-registration discipline.  The specification is developed on --split dev only.  --freeze writes
output/spec_freeze.json (UTC time, sha256 of this file, recent_price.py and code/kousej/*.py, every setting) and only
then may --split holdout run; it refuses to run if a pricing file changed after the freeze unless --amend records
the change (time, reason, diff summary) in spec_freeze.json; --amend-files limits an amendment to the files it
covers, so that changes made at the same time by another revision are left to their own amendment (and listed as
'changed_not_covered').

Engineering.  Events are priced in chunks of CHUNK_EVENTS by up to --workers processes; each chunk is written to
data/derived/_results_chunks/ under the hash of the pricing code and skipped when present, so the script can be
re-invoked until done (--max-minutes stops submitting new chunks).  Failures are recorded per event and model with a
reason; nothing is dropped.  Progress goes to output/results_price_log.txt.

Outputs
  data/derived/results_priced.parquet   one row per kept pre-event quote: identifiers, event metadata, quote fields,
                                        P_<model>, IV_<model>, P_<model>_post, IV_<model>_post, in_calib, skew_used,
                                        fd_sub, EEP_CRR(_post), EEP_KouQ, FD prices, calibrated parameters per event
  data/derived/results_events.parquet   one row per event: inputs, calibrated and fitted parameters, status per model
  output/results_price_summary.json     counts by model and split, failures by reason, runtime, input checks
  output/results_price_checks.json      development-sample checks (--checks) and the FD grid study (--fd-check)
  output/spec_freeze.json               the frozen specification (--freeze), amendments (--amend)
Run (from the paper folder):
  python code/scripts/results_price.py --split dev [--workers W] [--max-minutes M] [--limit N]
  python code/scripts/results_price.py --fd-check | --checks | --freeze | --split holdout
  python code/scripts/results_price.py --amend "reason" --amend-diff "summary" [--amend-files F ...]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd, CODE_DIR  # noqa: E402
from kousej.model import Kou, ScheduledJump, KouSEJ  # noqa: E402
from kousej import price_european_cos, mixture_price_bs, crr_price  # noqa: E402
from kousej.fd import price_fd, Option, Grid  # noqa: E402

from recent_price import hist_law, scaled_law, de_abs_mean  # noqa: E402  (the recent study's estimator)

# ------------------------------------------------------------------------------------------------ settings
SEED = 20261014
TD_YEAR = 252.0
CAL_YEAR = 365.0
MIN_PAST = 4                 # DJ-hist and Kou-SEJ-P need >= 4 prior announcements
POOL_MIN = 250               # minimum standardized prior moves for the pooled shape (as estimate_firms.py)
COS_N, COS_L = 4096, 10.0    # COS terms and truncation width
CRR_STEPS = 500              # CRR control variate steps (relative error checked on the development sample)
FD_GRID = (400, 200)         # (M, N) of the American FD (choice documented by --fd-check on the development sample)
FD_FRACTION = 0.10           # stratified subsample of events for the American FD
CALIB_TOL = 1e-4             # Kou-SEJ-Q calibration counts as exact when max |model - market ATM IV| < CALIB_TOL
CALIB_MAX_NFEV = 200
PREREG_P_BOUNDS = (0.05, 0.95)
PREREG_ETA_MIN = 1.5         # eta_1 >= 1.5 in the pre-registered zero-mean family (the floor of scaled_law)
PREREG_GRID = 9              # grid points of the bracketing scan before Brent's method
IV_LO, IV_HI = 1e-4, 10.0    # implied-volatility bracket (as sample_quotes.py)
CHUNK_EVENTS = 100
DEV_END = pd.Timestamp("2021-12-31")

MODELS = ["BS-HV", "CRR-HV", "BS-IVlong", "Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q",
          "Kou-SEJ-Q-prereg", "Kou-SEJ-Q-Am"]

ROOT = kd.PAPER_DIR
DER, OUT = kd.DATA_DERIVED, kd.OUTPUT_DIR
CHUNKS = DER / "_results_chunks"
F_EVENTS = DER / "events.parquet"
F_QUOTES = DER / "sample_quotes.parquet"
F_ATM = DER / "atm_iv.parquet"
F_EXP = DER / "sample_expirations.parquet"
F_EVLAWS = DER / "event_laws.parquet"
F_DIV = kd.DATA_RAW / "dividends.parquet"
F_PRICED = DER / "results_priced.parquet"
F_EVOUT = DER / "results_events.parquet"
F_SUMMARY = OUT / "results_price_summary.json"
F_CHECKS = OUT / "results_price_checks.json"
F_FREEZE = OUT / "spec_freeze.json"
F_LOG = OUT / "results_price_log.txt"
SCRIPT = Path(__file__).resolve()
RECENT = CODE_DIR / "scripts" / "recent_price.py"
PRICING_MODULES = ["__init__.py", "model.py", "cos.py", "fd.py", "bench.py", "data.py"]

# quote columns carried into the output (identifiers, event metadata, quote fields, post fields)
QCOLS = ["event_id", "act_symbol", "firm_id", "E", "when_kind", "when_imputed", "year", "quarter", "is_dev",
         "is_holdout", "tercile_price", "tercile_past_move", "tercile_vix", "tercile_spread", "d_pre", "d_post", "vix",
         "expiration", "strike", "call_put", "is_call", "dte", "T", "q", "r", "S_pre", "has_dividend_pre",
         "exp_rank_pre", "is_monthly", "atm_iv_pre", "atm_iv_post", "straddle_implied_move_pre", "bid", "ask", "mid",
         "rel_spread", "iv", "iv_bid", "iv_ask", "delta_bs", "vega_bs", "logm", "logm_fwd", "delta_bin", "dte_bin",
         "keep", "keep_core", "keep_own_side", "below_euro_lb", "post_linked", "dte_post", "T_post", "q_post", "r_post",
         "S_post", "bid_post", "ask_post", "mid_post", "rel_spread_post", "iv_post", "iv_bid_post", "iv_ask_post",
         "delta_bs_post", "vega_bs_post", "logm_post", "logm_fwd_post", "inside_bounds_post", "below_euro_lb_post",
         "quote_ok_post", "keep_post", "keep_core_post"]

SETTINGS = dict(
    seed=SEED, trading_days_per_year=TD_YEAR, calendar_days_per_year=CAL_YEAR, min_past=MIN_PAST, pool_min=POOL_MIN,
    cos_terms=COS_N, cos_truncation_L=COS_L, crr_steps=CRR_STEPS, crr_method="control variate BS + (CRR_am - CRR_eu)",
    fd_grid=list(FD_GRID), fd_fraction=FD_FRACTION, fd_strata="year x tercile_past_move (missing tercile = own stratum)",
    fd_selection="per stratum the max(1, round(0.10 n)) events with the smallest U(0,1) draw of "
                 "default_rng(seed).random(max_event_id + 1)[event_id]",
    fd_lcp="Ikonen-Toivanen (kousej.fd default), Rannacher start, dense announcement operator",
    calib_tol=CALIB_TOL, calib_max_nfev=CALIB_MAX_NFEV, calib_targets="ATM call and put IVs (strike_atm of "
    "atm_iv.parquet) of the two shortest expirations containing the event with ATM IV in (0.05, 3) (the "
    "decomposition pair of sample_events.py), mean of the valid call/put IVs, inverted at S_pre, r, q of the "
    "expiration, T trading years", calib_params="log background sigma (calendar clock), log announcement variance",
    q_shape="firm sign-split shape of recent_price.hist_law when it is defined; else the pooled shape of the event's "
            "calendar quarter (standardized prior moves x / hist_sigma_J of events with n_past >= 4 that settled "
            "before the quarter, >= 250 moves, estimate_firms.py rule); else symmetric",
    prereg_family="zero-mean double exponential: p/eta1 = (1-p)/eta2, variance dj_sigma_J^2, one free parameter p",
    prereg_p_bounds=list(PREREG_P_BOUNDS), prereg_eta1_min=PREREG_ETA_MIN,
    prereg_skew_rule="near expiration = shortest kept expiration of the event; OTM kept quotes (calls with "
                     "ln(K/F) >= 0, puts with ln(K/F) < 0), or all kept quotes of that expiration when the OTM ones "
                     "have < 2 distinct strikes; OLS of IV on k = ln(K/F)/(sigma_ATM sqrt(T)) and k^2 (>= 4 quotes, "
                     "k < 0 and k >= 0 both present, >= 3 distinct k) or on k alone (>= 2 distinct k); p solves "
                     "slope_model(p) = slope_market on the same strikes and kinds (grid scan of 9 points, then "
                     "Brent); no sign change -> the p closest to the market slope (bounded 1-D minimization around "
                     "the best grid point, flag clipped); no slope -> p = 0.5 (flag no_skew)",
    t_E="(lag_pre + 0.01)/252 trading years", iv_bracket=[IV_LO, IV_HI],
    clocks="sigma_hv per trading year over T; option-implied vols per calendar year over DTE/365, "
           "sigma_eff = sigma_cal sqrt((DTE/365)/T)",
    dj_implied_rule="priced when dj_available and dj_sigma_bg2 > 0 and dj_sigma_J2 > 0 (events.parquet values)",
    kou_p_rule="recent_price.hist_law on prior moves with z2 = x^2 - sigma_hv_prior^2 dd/252 (missing prior "
               "sigma_hv -> the current event's sigma_hv), recent_price.scaled_law (eta1 >= 1.5, eta2 >= 1e-3)",
    post_rule="background diffusion only (see module docstring)",
    universe="sample_quotes.parquet keep == True",
)


# ------------------------------------------------------------------------------------------------ small helpers
def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    line = f"[{utc()}] {msg}"
    print(line, flush=True)
    with open(F_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def to_ns(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pricing_files() -> list[Path]:
    return [SCRIPT, RECENT] + [CODE_DIR / "kousej" / m for m in PRICING_MODULES]


def all_spec_files() -> list[Path]:
    return [SCRIPT, RECENT] + sorted((CODE_DIR / "kousej").glob("*.py"))


def spec_hash() -> str:
    h = hashlib.sha256()
    for p in pricing_files():
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


TDV = kd.nyse_trading_days().values.astype("datetime64[ns]")


def tdidx(dates) -> np.ndarray:
    d = pd.DatetimeIndex(pd.to_datetime(dates)).values.astype("datetime64[ns]")
    return np.searchsorted(TDV, d, side="right") - 1


def ivinv(price, S, K, T, r, ic, q):
    """Black-Scholes implied volatility of model prices (kousej.data.implied_vol, NaN outside the bounds)."""
    price = np.atleast_1d(np.asarray(price, float))
    shp = price.shape
    S, K, T, r, q = (np.broadcast_to(np.asarray(a, float), shp) for a in (S, K, T, r, q))
    ic = np.broadcast_to(np.asarray(ic, bool), shp)
    out = np.full(shp, np.nan)
    g = np.isfinite(price) & (price > 0)
    if g.any():
        out[g] = kd.implied_vol(price[g], S[g], K[g], T[g], r[g], ic[g], q[g], lo=IV_LO, hi=IV_HI)
    return out


def bsv(S, K, T, r, sig, ic, q):
    return kd.bs_price(S, K, T, r, sig, ic, q)


def cos_vec(model, S, K, T, ic):
    """COS prices for a vector of strikes of one expiration (calls via put-call parity, as kousej.cos)."""
    out = np.empty(len(K))
    for kind, m in (("call", ic), ("put", ~ic)):
        if m.any():
            out[m] = np.atleast_1d(price_european_cos(model, S, K[m], T, kind, N=COS_N, Lc=COS_L))
    return out


def crr_vec(S0, K, T, r, q, sigma, n, is_call):
    """American and European CRR prices for several strikes on one tree (identical recursion to
    kousej.bench.crr_price, vectorized over strikes)."""
    K = np.asarray(K, float)
    ic = np.asarray(is_call, bool)
    dtt = T / n
    u = math.exp(sigma * math.sqrt(dtt))
    d = 1.0 / u
    pu = (math.exp((r - q) * dtt) - d) / (u - d)
    disc = math.exp(-r * dtt)
    S = S0 * u ** (2 * np.arange(n + 1) - n)
    sgn = np.where(ic, 1.0, -1.0)[:, None]
    A = np.maximum(sgn * (S[None, :] - K[:, None]), 0.0)
    E = A.copy()
    a, b = disc * pu, disc * (1.0 - pu)
    for _ in range(n):
        S = S[:-1] * u
        E = a * E[:, 1:] + b * E[:, :-1]
        A = np.maximum(a * A[:, 1:] + b * A[:, :-1], np.maximum(sgn * (S[None, :] - K[:, None]), 0.0))
    return A[:, 0], E[:, 0]


def crr_eep(S0, K, T, r, q, sigma, is_call, n=CRR_STEPS):
    A, E = crr_vec(S0, K, T, r, q, sigma, n, is_call)
    return A - E


def zero_mean_de(V: float, p: float) -> tuple[float, float, float]:
    """Zero-mean double exponential with variance V: p/eta1 = (1-p)/eta2 = m, V = 2 m^2/(p(1-p))."""
    m = math.sqrt(V * p * (1.0 - p) / 2.0)
    return p, p / m, (1.0 - p) / m


def prereg_p_bounds(V: float) -> tuple[float, float]:
    c = (PREREG_ETA_MIN ** 2) * V / 2.0          # eta1 >= ETA_MIN  <=>  p/(1-p) >= ETA_MIN^2 V / 2
    return max(PREREG_P_BOUNDS[0], c / (1.0 + c)), PREREG_P_BOUNDS[1]


# ------------------------------------------------------------------------------------------------ inputs
def load_inputs(splits: tuple[str, ...], limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Event table (one row per event with >= 1 kept quote of the requested splits) with every input the pricer
    needs, the kept quotes, and the input checks."""
    t0 = time.time()
    chk: dict = {}
    ev = to_ns(pd.read_parquet(F_EVENTS), ["E", "d_pre", "d_post", "T_pre", "T_post"])
    Q = pd.read_parquet(F_QUOTES, columns=QCOLS, filters=[("keep", "==", True)])
    Q = to_ns(Q, ["E", "d_pre", "d_post", "expiration"])
    Q["split"] = np.where(Q.is_dev, "dev", "holdout")
    chk["kept_quotes_all"] = int(len(Q))
    chk["kept_events_all"] = int(Q.event_id.nunique())
    ids_all = np.sort(Q.event_id.unique())
    evk_all = ev[ev.event_id.isin(ids_all)].copy()

    # FD subsample over ALL kept events (so the draw does not depend on the split being run)
    evk_all["stratum"] = (evk_all.year.astype(str) + "_t" +
                          evk_all.tercile_past_move.fillna(0).astype(int).astype(str))
    u = np.random.default_rng(SEED).random(int(ev.event_id.max()) + 1)
    evk_all["u_fd"] = u[evk_all.event_id.to_numpy()]
    sub = []
    for s, g in evk_all.groupby("stratum"):
        k = max(1, int(round(FD_FRACTION * len(g))))
        sub.extend(g.nsmallest(k, "u_fd").event_id.tolist())
    evk_all["fd_sub"] = evk_all.event_id.isin(sub)
    chk["fd_subsample"] = {"events": int(evk_all.fd_sub.sum()),
                           "by_stratum": {s: [int(g.fd_sub.sum()), int(len(g))] for s, g in evk_all.groupby("stratum")}}

    split_of = Q.groupby("event_id").split.first()
    evk_all["split"] = evk_all.event_id.map(split_of)
    evk = evk_all[evk_all.split.isin(splits)].copy()
    if limit:
        evk = evk.sort_values("event_id").head(limit)
    Q = Q[Q.event_id.isin(evk.event_id)].copy()

    # ---- prior announcement moves (sample_events.py rule) and the Kou-SEJ-P inputs
    pri = ev[ev.realized_log_move.notna()][["event_id", "firm_id", "E", "d_pre", "d_post", "realized_log_move",
                                            "sigma_hv", "diffusion_days"]].sort_values(["firm_id", "E"])
    groups = {f: g for f, g in pri.groupby("firm_id", sort=False)}
    px, pz, nmis, mism = {}, {}, 0, 0
    for r_ in evk[["event_id", "firm_id", "E", "d_pre", "sigma_hv", "past_moves", "n_past"]].itertuples(index=False):
        g = groups.get(r_.firm_id)
        if g is None:
            x = np.array([])
            z2 = np.array([])
        else:
            m = (g.E.to_numpy() < np.datetime64(r_.E)) & (g.d_post.to_numpy() <= np.datetime64(r_.d_pre))
            x = g.realized_log_move.to_numpy()[m]
            sg = g.sigma_hv.to_numpy()[m]
            sg = np.where(np.isfinite(sg), sg, r_.sigma_hv)
            z2 = x ** 2 - sg ** 2 * g.diffusion_days.to_numpy()[m] / TD_YEAR
        ref = np.asarray(r_.past_moves if r_.past_moves is not None else [], float)
        if len(ref) != len(x) or (len(x) and np.max(np.abs(ref - x)) > 0):
            mism += 1
        nmis += int(len(x) != r_.n_past)
        px[r_.event_id], pz[r_.event_id] = x, z2
    chk["prior_moves_vs_events_past_moves"] = {"events": int(len(evk)), "mismatched_lists": mism,
                                               "n_past_mismatch": nmis}

    # ---- pooled shape per calendar quarter (estimate_firms.py rule)
    pool = ev[ev.realized_log_move.notna() & (ev.n_past >= MIN_PAST) & (ev.hist_sigma_J > 0)][
        ["d_post", "realized_log_move", "hist_sigma_J"]]
    pu_ = (pool.realized_log_move / pool.hist_sigma_J).to_numpy()
    pd_ = pool.d_post.to_numpy()
    qstart = pd.PeriodIndex(evk.quarter, freq="Q").start_time
    evk["qstart"] = np.asarray(qstart, dtype="datetime64[ns]")
    shp = {}
    for qs in np.unique(evk.qstart.to_numpy()):
        uu = pu_[pd_ < qs]
        if len(uu) >= POOL_MIN:
            up, dn = uu[uu > 0], -uu[uu < 0]
            shp[qs] = (len(uu), len(up) / len(uu), float(up.mean()), float(dn.mean()))
        else:
            shp[qs] = (len(uu), np.nan, np.nan, np.nan)
    evk["pool_n"] = [shp[x][0] for x in evk.qstart.to_numpy()]
    evk["pool_p"] = [shp[x][1] for x in evk.qstart.to_numpy()]
    evk["pool_mu"] = [shp[x][2] for x in evk.qstart.to_numpy()]
    evk["pool_md"] = [shp[x][3] for x in evk.qstart.to_numpy()]
    if F_EVLAWS.exists():
        el = pd.read_parquet(F_EVLAWS, columns=["event_id", "pool_p", "pool_mu", "pool_md", "pP", "eta1P", "eta2P",
                                                "vc", "n"])
        m_ = evk[["event_id", "pool_p", "pool_mu", "pool_md"]].merge(el, on="event_id", suffixes=("", "_est"))
        m_ = m_.dropna(subset=["pool_p", "pool_p_est"])
        chk["pooled_shape_vs_event_laws"] = {
            "events": int(len(m_)),
            "max_abs_diff": float(max((m_[c] - m_[c + "_est"]).abs().max() for c in ("pool_p", "pool_mu", "pool_md")))
            if len(m_) else None}

    # ---- the decomposition pair at d_pre (sample_events.py rule) with the ATM quotes of both expirations
    syms = sorted(evk.act_symbol.unique())
    iv = pd.read_parquet(F_ATM, columns=["effective_date", "act_symbol", "expiration", "dte", "T", "strike_atm",
                                         "mid_call", "mid_put", "atm_iv"], filters=[("act_symbol", "in", syms)])
    iv = to_ns(iv, ["effective_date", "expiration"])
    cand = evk[["event_id", "act_symbol", "d_pre", "T_post"]].merge(
        iv.rename(columns={"effective_date": "d_pre"}), on=["d_pre", "act_symbol"], how="inner")
    del iv
    cand = cand[(cand.expiration >= cand.T_post) & cand.atm_iv.notna() & (cand.atm_iv > 0.05) & (cand.atm_iv < 3)]
    cand = cand.sort_values(["event_id", "expiration"])
    cand["rk"] = cand.groupby("event_id").cumcount()
    a = cand[cand.rk == 0].set_index("event_id")
    b = cand[cand.rk == 1].set_index("event_id")
    cols = ["expiration", "dte", "T", "strike_atm", "mid_call", "mid_put", "atm_iv"]
    pair = a[cols].add_suffix("1").join(b[cols].add_suffix("2"), how="inner")
    vb = (pair.atm_iv2 ** 2 * pair.T2 - pair.atm_iv1 ** 2 * pair.T1) / (pair.T2 - pair.T1)
    pair["J2_recomputed"] = pair.atm_iv1 ** 2 * pair.T1 - vb * pair.T1
    evk = evk.merge(pair.reset_index(), on="event_id", how="left")
    d_ = (evk.J2_recomputed - evk.dj_sigma_J2).abs()
    chk["decomposition_recomputed_vs_events"] = {
        "events_with_pair": int(evk.expiration1.notna().sum()), "dj_available": int(evk.dj_available.sum()),
        "max_abs_diff_J2": float(d_.max()) if d_.notna().any() else None,
        "pair_without_dj": int((evk.expiration1.notna() & ~evk.dj_available).sum()),
        "dj_without_pair": int((evk.expiration1.isna() & evk.dj_available).sum())}
    # trading-year maturities and dividend yields of the pair expirations
    dpi = tdidx(evk.d_pre)
    div = to_ns(pd.read_parquet(F_DIV), ["ex_date"]).drop_duplicates(["act_symbol", "ex_date"])
    for j in (1, 2):
        has = evk[f"expiration{j}"].notna().to_numpy()
        tt = np.full(len(evk), np.nan)
        tt[has] = (tdidx(evk.loc[has, f"expiration{j}"]) - dpi[has]) / TD_YEAR
        evk[f"Ttr{j}"] = tt
        dv = evk.loc[has, ["event_id", "act_symbol", "d_pre", f"expiration{j}"]].merge(div, on="act_symbol")
        dv = dv[(dv.ex_date > dv.d_pre) & (dv.ex_date <= dv[f"expiration{j}"])]
        D = evk.event_id.map(dv.groupby("event_id").amount.sum()).fillna(0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            evk[f"q{j}"] = np.where(D > 0, D / (evk.S_pre * evk[f"Ttr{j}"]), 0.0)
    sx = to_ns(pd.read_parquet(F_EXP, columns=["event_id", "expiration", "q_pre", "T_pre_trading"]), ["expiration"])
    cq = []
    for j in (1, 2):
        m_ = evk[["event_id", f"expiration{j}", f"q{j}", f"Ttr{j}"]].merge(
            sx, left_on=["event_id", f"expiration{j}"], right_on=["event_id", "expiration"])
        cq.append((len(m_), float((m_[f"q{j}"] - m_.q_pre).abs().max()) if len(m_) else 0.0,
                   float((m_[f"Ttr{j}"] - m_.T_pre_trading).abs().max()) if len(m_) else 0.0))
    chk["pair_q_T_vs_sample_expirations"] = {"matched_rows": int(sum(c[0] for c in cq)),
                                             "max_abs_diff_q": max(c[1] for c in cq),
                                             "max_abs_diff_T": max(c[2] for c in cq)}
    # Mkt-ATM uses the quote's own atm_iv_pre; check it is the atm_iv.parquet value of that expiration
    evk["px"] = evk.event_id.map(px)
    evk["pz2"] = evk.event_id.map(pz)
    chk["load_seconds"] = round(time.time() - t0, 1)
    return evk.reset_index(drop=True), Q, chk


# ------------------------------------------------------------------------------------------------ Kou-SEJ-Q calibration
def calib_q_main(shape, t_E, S, r, tg, th0):
    """Least squares on (log background sigma in the calendar clock, log announcement variance) so that the model's
    ATM IVs (mean of the call and put IVs that are valid in the market) equal the market's at both pair expirations.
    tg: list of (K, T, dte, q, valid_mask[call, put], target IV)."""
    from scipy.optimize import least_squares

    def jump_of(J2):
        p, e1, e2 = scaled_law(*shape, J2)
        return ScheduledJump(t_E, p, e1, e2)

    def model_at(sig_cal, jump, T, dte, q):
        return KouSEJ(Kou(sigma=sig_cal * math.sqrt((dte / CAL_YEAR) / T), r=r, q=q), jump)

    def ivs_at(th):
        sig_cal, J2 = math.exp(th[0]), math.exp(th[1])
        jump = jump_of(J2)
        out = []
        for K, T, dte, q, valid, a in tg:
            put = float(price_european_cos(model_at(sig_cal, jump, T, dte, q), S, K, T, "put", N=COS_N, Lc=COS_L))
            call = put + S * math.exp(-q * T) - K * math.exp(-r * T)
            iv2 = ivinv(np.array([call, put]), S, K, T, r, np.array([True, False]), q)
            out.append(float(np.nanmean(iv2[valid])) if np.isfinite(iv2[valid]).any() else np.nan)
        return np.array(out)

    def res(th):
        try:
            v = ivs_at(th) - np.array([t[5] for t in tg])
        except (ValueError, OverflowError, ZeroDivisionError):
            return np.full(len(tg), 1.0)
        return np.nan_to_num(v, nan=1.0)

    sol = least_squares(res, th0, xtol=1e-12, ftol=1e-12, max_nfev=CALIB_MAX_NFEV)
    th = sol.x
    sig_cal, J2 = math.exp(th[0]), math.exp(th[1])
    resid = res(th)
    return dict(sig_cal=sig_cal, J2=J2, jump=jump_of(J2), resid=resid, ok=bool(np.max(np.abs(resid)) < CALIB_TOL),
                nfev=int(sol.nfev), model_iv=ivs_at(th))


# ------------------------------------------------------------------------------------------------ pre-registered skew rule
def skew_design(k: np.ndarray, both_sides: bool):
    nk = np.unique(np.round(k, 12)).size
    if len(k) >= 4 and both_sides and nk >= 3:
        return np.vstack([np.ones_like(k), k, k ** 2]).T, "quad"
    if nk >= 2:
        return np.vstack([np.ones_like(k), k]).T, "lin"
    return None, "none"


def prereg_skew(S, r, t_E, J2, sig_eff, qn, Tn, Kn, icn, ivn, kn, both):
    """p of the zero-mean DE announcement law (variance J2) whose IV slope in standardized moneyness on the near
    expiration's OTM kept quotes equals the market's.  Returns (p, eta1, eta2, info)."""
    from scipy.optimize import brentq
    X, kind = skew_design(kn, both)
    info = dict(skew_n=int(len(kn)), skew_kind=kind, skew_b_mkt=np.nan, skew_b_model=np.nan, skew_flag="no_skew")
    p_lo, p_hi = prereg_p_bounds(J2)
    if X is None or p_lo >= p_hi:
        if p_lo >= p_hi:
            info["skew_flag"] = "p_bounds_empty"
        p = min(max(0.5, p_lo), p_hi)
        return (*zero_mean_de(J2, p), info)
    b_mkt = float(np.linalg.lstsq(X, ivn, rcond=None)[0][1])
    info["skew_b_mkt"] = b_mkt

    def b_model(p):
        pp, e1, e2 = zero_mean_de(J2, p)
        m = KouSEJ(Kou(sigma=sig_eff, r=r, q=qn), ScheduledJump(t_E, pp, e1, e2))
        ivm = ivinv(cos_vec(m, S, Kn, Tn, icn), S, Kn, Tn, r, icn, qn)
        if not np.isfinite(ivm).all():
            return np.nan
        return float(np.linalg.lstsq(X, ivm, rcond=None)[0][1])

    grid = np.linspace(p_lo, p_hi, PREREG_GRID)
    f = np.array([b_model(p) - b_mkt for p in grid])
    p_star, flag = np.nan, "clipped"
    for i in range(len(grid) - 1):
        if np.isfinite(f[i]) and np.isfinite(f[i + 1]) and f[i] * f[i + 1] <= 0:
            if f[i] == 0:
                p_star = grid[i]
            elif f[i + 1] == 0:
                p_star = grid[i + 1]
            else:
                p_star = brentq(lambda p: b_model(p) - b_mkt, grid[i], grid[i + 1], xtol=1e-7, maxiter=60)
            flag = "ok"
            break
    if not np.isfinite(p_star):
        if not np.isfinite(f).any():
            p_star, flag = 0.5, "model_iv_nan"
        else:
            from scipy.optimize import minimize_scalar
            i = int(np.nanargmin(np.abs(f)))
            a_, b_ = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
            rr = minimize_scalar(lambda p: abs(b_model(p) - b_mkt) if np.isfinite(b_model(p)) else 1e9,
                                 bounds=(a_, b_), method="bounded", options=dict(xatol=1e-5))
            p_star = float(rr.x) if rr.fun <= abs(f[i]) else float(grid[i])
    info["skew_b_model"] = b_model(p_star)
    info["skew_flag"] = flag
    return (*zero_mean_de(J2, p_star), info)


# ------------------------------------------------------------------------------------------------ one event
def price_event(e: dict, Q: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    n = len(Q)
    S, hv = float(e["S_pre"]), float(e["sigma_hv"])
    t_E = (float(e["lag_pre"]) + 0.01) / TD_YEAR
    K = Q["strike"].to_numpy(float)
    ic = Q["is_call"].to_numpy(bool)
    T = Q["T"].to_numpy(float)
    Tc = Q["dte"].to_numpy(float) / CAL_YEAR
    q = Q["q"].to_numpy(float)
    r = Q["r"].to_numpy(float)
    xp = Q["expiration"].to_numpy()
    Sp = float(e["S_post"])
    Tp = Q["T_post"].to_numpy(float)
    Tcp = Q["dte_post"].to_numpy(float) / CAL_YEAR
    qp = Q["q_post"].to_numpy(float)
    rp = Q["r_post"].to_numpy(float)
    lk = Q["post_linked"].to_numpy(bool) & np.isfinite(Tp) & (Tp > 0) & np.isfinite(Sp) & (Sp > 0)
    need_am = (~ic) | (q > 0)
    need_am_p = (~ic) | (qp > 0)
    groups = [(x, np.flatnonzero(xp == x)) for x in np.unique(xp)]
    P = {m: np.full(n, np.nan) for m in MODELS}
    PP = {m: np.full(n, np.nan) for m in MODELS}
    X = {k: np.full(n, np.nan) for k in ("EEP_CRR", "EEP_CRR_post", "EEP_KouQ", "FDam_KouQ", "FDeu_KouQ",
                                         "EEP_KouQ_post")}
    st: dict = {}
    info: dict = dict(event_id=int(e["event_id"]), t_E=t_E, n_quotes=n, n_expirations=len(groups),
                      n_post_linked=int(lk.sum()))
    errs: list = []

    def post_bs(sig_post):
        out = np.full(n, np.nan)
        g = lk & np.isfinite(sig_post) & (sig_post > 0)
        if g.any():
            out[g] = bsv(Sp, K[g], Tp[g], rp[g], sig_post[g], ic[g], qp[g])
        return out

    def american_cv(base, sig, post=False):
        """EEP by the CRR control variate for the quotes that need it (per expiration, one tree)."""
        eep = np.zeros(n)
        need = (need_am_p & lk) if post else need_am
        for _, idx in groups:
            a = idx[need[idx] & np.isfinite(sig[idx]) & (sig[idx] > 0) & np.isfinite(base[idx])]
            if len(a) == 0:
                continue
            if post:
                eep[a] = crr_eep(Sp, K[a], Tp[a][0], rp[a][0], qp[a][0], float(sig[a][0]), ic[a])
            else:
                eep[a] = crr_eep(S, K[a], T[a][0], r[a][0], q[a][0], float(sig[a][0]), ic[a])
        out = base + eep
        if post:
            out[~lk] = np.nan
        return out, np.where(np.isfinite(base), eep, np.nan)

    hv_ok = np.isfinite(hv) and hv > 0
    # ---- BS-HV and CRR-HV
    if hv_ok:
        P["BS-HV"] = bsv(S, K, T, r, hv, ic, q)
        sg = np.full(n, hv)
        PP["BS-HV"] = post_bs(sg)
        try:
            P["CRR-HV"], X["EEP_CRR"] = american_cv(P["BS-HV"], sg)
            PP["CRR-HV"], X["EEP_CRR_post"] = american_cv(PP["BS-HV"], sg, post=True)
            st["CRR-HV"] = "ok"
        except Exception as exc:  # noqa: BLE001
            st["CRR-HV"] = f"error:{type(exc).__name__}"
            errs.append(traceback.format_exc(limit=2))
        st["BS-HV"] = "ok"
    else:
        st["BS-HV"] = st["CRR-HV"] = "no_sigma_hv"

    # ---- BS-IVlong
    sL = float(e["dj_iv_long"]) if e["dj_iv_long"] is not None else np.nan
    if np.isfinite(sL) and sL > 0:
        P["BS-IVlong"] = bsv(S, K, T, r, sL * np.sqrt(Tc / T), ic, q)
        PP["BS-IVlong"] = post_bs(sL * np.sqrt(Tcp / Tp))
        st["BS-IVlong"] = "ok"
    else:
        st["BS-IVlong"] = "no_decomposition_pair"

    # ---- Mkt-ATM
    a_pre = Q["atm_iv_pre"].to_numpy(float)
    a_post = Q["atm_iv_post"].to_numpy(float)
    sig_mkt = a_pre * np.sqrt(Tc / T)
    gm = np.isfinite(sig_mkt) & (sig_mkt > 0)
    if gm.any():
        P["Mkt-ATM"][gm] = bsv(S, K[gm], T[gm], r[gm], sig_mkt[gm], ic[gm], q[gm])
    PP["Mkt-ATM"] = post_bs(a_post * np.sqrt(Tcp / Tp))
    st["Mkt-ATM"] = "ok" if gm.all() else ("partial_no_atm_iv" if gm.any() else "no_atm_iv")

    # ---- DJ-hist
    hsJ = float(e["hist_sigma_J"]) if e["hist_sigma_J"] is not None else np.nan
    if not hv_ok:
        st["DJ-hist"] = "no_sigma_hv"
    elif int(e["n_past"]) < MIN_PAST or not np.isfinite(hsJ):
        st["DJ-hist"] = "n_past_lt_4"
    else:
        P["DJ-hist"] = bsv(S, K, T, r, np.sqrt(hv ** 2 + hsJ ** 2 / T), ic, q)
        PP["DJ-hist"] = post_bs(np.full(n, hv))
        st["DJ-hist"] = "ok"

    # ---- DJ-implied
    bg2, J2 = float(e["dj_sigma_bg2"]), float(e["dj_sigma_J2"])
    dj_valid = bool(e["dj_available"]) and np.isfinite(bg2) and np.isfinite(J2) and bg2 > 0 and J2 > 0
    if not bool(e["dj_available"]) or not (np.isfinite(bg2) and np.isfinite(J2)):
        st["DJ-implied"] = "no_decomposition_pair"
    elif J2 <= 0:
        st["DJ-implied"] = "dj_sigma_J2_le_0"
    elif bg2 <= 0:
        st["DJ-implied"] = "dj_sigma_bg2_le_0"
    else:
        P["DJ-implied"] = bsv(S, K, T, r, np.sqrt((bg2 * Tc + J2) / T), ic, q)
        PP["DJ-implied"] = post_bs(np.sqrt(bg2 * Tcp / Tp))
        st["DJ-implied"] = "ok"

    # ---- Kou-SEJ-P (firm law)
    px, pz2 = np.asarray(e["px"], float), np.asarray(e["pz2"], float)
    law = hist_law(pd.DataFrame({"move": px, "z2": pz2})) if len(px) >= MIN_PAST else None
    info.update(n_hist=int(len(px)), var_P=np.nan if law is None else law["var"],
                rms_hist=np.nan if law is None else law["rms"])
    if law is not None:
        pP, e1P, e2P = scaled_law(law["p"], law["mu"], law["md"], law["var"])
        jP = ScheduledJump(t_E, pP, e1P, e2P)
        info.update(pP=pP, eta1P=e1P, eta2P=e2P, EabsZ_P=de_abs_mean(pP, e1P, e2P), sdZ_P=jP.sd,
                    mu_hist=law["mu"], md_hist=law["md"], p_hist=law["p"])
    if not hv_ok:
        st["Kou-SEJ-P"] = "no_sigma_hv"
    elif len(px) < MIN_PAST:
        st["Kou-SEJ-P"] = "n_past_lt_4"
    elif law is None:
        st["Kou-SEJ-P"] = "var_P_le_0"
    else:
        try:
            for _, idx in groups:
                mP = KouSEJ(Kou(sigma=hv, r=float(r[idx][0]), q=float(q[idx][0])), jP)
                P["Kou-SEJ-P"][idx] = cos_vec(mP, S, K[idx], float(T[idx][0]), ic[idx])
            PP["Kou-SEJ-P"] = post_bs(np.full(n, hv))
            st["Kou-SEJ-P"] = "ok"
        except Exception as exc:  # noqa: BLE001
            st["Kou-SEJ-P"] = f"error:{type(exc).__name__}"
            errs.append(traceback.format_exc(limit=2))

    # ---- Kou-SEJ-Q (calibrated to the pair's ATM IVs)
    in_calib = np.zeros(n, bool)
    have_pair = e["expiration1"] is not None and not pd.isna(e["expiration1"])
    mQ_by_exp: dict = {}
    sigQ = np.nan
    if law is not None:
        shape, shape_src = (law["p"], law["mu"], law["md"]), "firm"
    elif np.isfinite(e["pool_p"]):
        shape, shape_src = (float(e["pool_p"]), float(e["pool_mu"]), float(e["pool_md"])), "pooled"
    else:
        shape, shape_src = (0.5, 1.0, 1.0), "symmetric"
    info["shape_src_Q"] = shape_src
    if not have_pair:
        st["Kou-SEJ-Q"] = "no_decomposition_pair"
    else:
        try:
            ex1, ex2 = np.datetime64(e["expiration1"]), np.datetime64(e["expiration2"])
            in_calib = (xp == ex1) | (xp == ex2)
            rr = float(e["r_1m"])
            tg, tgt = [], []
            for j in (1, 2):
                Kj, Tj, dj, qj = float(e[f"strike_atm{j}"]), float(e[f"Ttr{j}"]), float(e[f"dte{j}"]), float(e[f"q{j}"])
                mids = np.array([e[f"mid_call{j}"], e[f"mid_put{j}"]], float)
                ivm = ivinv(mids, S, Kj, Tj, rr, np.array([True, False]), qj)
                valid = np.isfinite(ivm)
                tgt.append(float(np.nanmean(ivm)) if valid.any() else np.nan)
                if valid.any() and Tj > 0:
                    tg.append((Kj, Tj, dj, qj, valid, tgt[-1]))
            info.update(calib_target1=tgt[0], calib_target2=tgt[1])
            if len(tg) < 2:
                st["Kou-SEJ-Q"] = "no_target_iv"
            else:
                if dj_valid:
                    th0 = np.log([math.sqrt(bg2), J2])
                else:
                    s0 = 0.7 * min(tg[0][5], tg[1][5])
                    th0 = np.log([s0, max(tg[0][5] ** 2 * tg[0][1] - s0 ** 2 * tg[0][2] / CAL_YEAR, 1e-4)])
                cq = calib_q_main(shape, t_E, S, rr, tg, th0)
                jQ, sigQ = cq["jump"], cq["sig_cal"]
                info.update(sig_bg_Q=sigQ, J2_Q=cq["J2"], var_Q=jQ.var, pQ=jQ.p, eta1Q=jQ.eta1, eta2Q=jQ.eta2,
                            EabsZ_Q=jQ.mean_abs, calib_ok=cq["ok"], calib_resid1=float(cq["resid"][0]),
                            calib_resid2=float(cq["resid"][1]), calib_nfev=cq["nfev"],
                            calib_model_iv1=float(cq["model_iv"][0]), calib_model_iv2=float(cq["model_iv"][1]))
                for x, idx in groups:
                    Tx, Tcx = float(T[idx][0]), float(Tc[idx][0])
                    m = KouSEJ(Kou(sigma=sigQ * math.sqrt(Tcx / Tx), r=float(r[idx][0]), q=float(q[idx][0])), jQ)
                    mQ_by_exp[x] = m
                    P["Kou-SEJ-Q"][idx] = cos_vec(m, S, K[idx], Tx, ic[idx])
                PP["Kou-SEJ-Q"] = post_bs(sigQ * np.sqrt(Tcp / Tp))
                st["Kou-SEJ-Q"] = "ok" if cq["ok"] else "ok_calib_not_exact"
        except Exception as exc:  # noqa: BLE001
            st["Kou-SEJ-Q"] = f"error:{type(exc).__name__}"
            errs.append(traceback.format_exc(limit=3))

    # ---- Kou-SEJ-Q-prereg (literal pre-registered variant)
    skew_used = np.zeros(n, bool)
    if not dj_valid:
        st["Kou-SEJ-Q-prereg"] = st["DJ-implied"]
    else:
        try:
            xn = min(x for x, _ in groups)
            idn = np.flatnonzero(xp == xn)
            kf = Q["logm_fwd"].to_numpy(float)[idn]
            ivq = Q["iv"].to_numpy(float)[idn]
            icn = ic[idn]
            fin = np.isfinite(ivq)
            otm = ((icn & (kf >= 0)) | (~icn & (kf < 0))) & fin
            Tn, Tcn = float(T[idn][0]), float(Tc[idn][0])
            sref = float(sig_mkt[idn][0]) if np.isfinite(sig_mkt[idn][0]) else float(np.nanmedian(ivq))
            use, skew_set = otm, "otm"
            if np.unique(np.round(kf[otm], 12)).size < 2:     # OTM coverage too thin: all kept quotes of the expiration
                use, skew_set = fin, "otm_and_itm"
            sel = idn[use]
            skew_used[sel] = True
            kn = kf[use] / (sref * math.sqrt(Tn))
            both = bool((kn < 0).any() and (kn >= 0).any())
            sig_eff_n = math.sqrt(bg2 * Tcn / Tn)
            pE, e1E, e2E, sk = prereg_skew(S, float(r[idn][0]), t_E, J2, sig_eff_n, float(q[idn][0]), Tn, K[sel],
                                           ic[sel], ivq[use], kn, both)
            jR = ScheduledJump(t_E, pE, e1E, e2E)
            info.update(p_prereg=pE, eta1_prereg=e1E, eta2_prereg=e2E, var_prereg=jR.var, skew_exp=xn,
                        skew_set=skew_set, **sk)
            for x, idx in groups:
                Tx, Tcx = float(T[idx][0]), float(Tc[idx][0])
                m = KouSEJ(Kou(sigma=math.sqrt(bg2 * Tcx / Tx), r=float(r[idx][0]), q=float(q[idx][0])), jR)
                P["Kou-SEJ-Q-prereg"][idx] = cos_vec(m, S, K[idx], Tx, ic[idx])
            PP["Kou-SEJ-Q-prereg"] = post_bs(np.sqrt(bg2 * Tcp / Tp))
            st["Kou-SEJ-Q-prereg"] = "ok" if sk["skew_flag"] == "ok" else f"ok_{sk['skew_flag']}"
        except Exception as exc:  # noqa: BLE001
            st["Kou-SEJ-Q-prereg"] = f"error:{type(exc).__name__}"
            errs.append(traceback.format_exc(limit=3))

    # ---- Kou-SEJ-Q-Am (American FD on the subsample)
    info["fd_sub"] = bool(e["fd_sub"])
    if not bool(e["fd_sub"]):
        st["Kou-SEJ-Q-Am"] = "not_in_subsample"
    elif not mQ_by_exp:
        st["Kou-SEJ-Q-Am"] = "kou_q_not_priced"
    else:
        nfail = 0
        eep = np.where(np.isfinite(P["Kou-SEJ-Q"]), 0.0, np.nan)
        for x, idx in groups:
            m = mQ_by_exp[x]
            Tx = float(T[idx][0])
            for i in idx[need_am[idx]]:
                try:
                    opt = Option(float(K[i]), Tx, "call" if ic[i] else "put")
                    am = float(np.asarray(price_fd(m, opt, Grid(*FD_GRID), american=True).price(S)))
                    eu = float(np.asarray(price_fd(m, opt, Grid(*FD_GRID), american=False).price(S)))
                    X["FDam_KouQ"][i], X["FDeu_KouQ"][i], eep[i] = am, eu, am - eu
                except Exception:  # noqa: BLE001
                    eep[i] = np.nan
                    nfail += 1
        X["EEP_KouQ"] = eep
        P["Kou-SEJ-Q-Am"] = P["Kou-SEJ-Q"] + eep
        sgp = sigQ * np.sqrt(Tcp / Tp)
        PP["Kou-SEJ-Q-Am"], X["EEP_KouQ_post"] = american_cv(PP["Kou-SEJ-Q"], sgp, post=True)
        info["fd_failures"] = nfail
        st["Kou-SEJ-Q-Am"] = "ok" if nfail == 0 else "ok_some_fd_failed"

    # ---- implied volatilities at the quote's own S, r, q, T (pre) and S_post, r_post, q_post, T_post (post)
    out = Q.copy()
    for m in MODELS:
        out["P_" + m] = P[m]
        out["IV_" + m] = ivinv(P[m], S, K, T, r, ic, q)
        pp = np.where(lk, PP[m], np.nan)
        ivp = np.full(n, np.nan)
        if lk.any():
            ivp[lk] = ivinv(pp[lk], Sp, K[lk], Tp[lk], rp[lk], ic[lk], qp[lk])
        out["P_" + m + "_post"] = pp
        out["IV_" + m + "_post"] = ivp
    for k_, v in X.items():
        out[k_] = v
    out["in_calib"] = in_calib
    out["skew_used"] = skew_used
    out["fd_sub"] = bool(e["fd_sub"])
    out["post_priced"] = lk
    for m in MODELS:
        info["status_" + m] = st.get(m, "not_reached")
    info["errors"] = " | ".join(x.strip().splitlines()[-1] for x in errs) if errs else ""
    info["runtime_s"] = time.perf_counter() - t0
    return out, info


def price_chunk(task: dict) -> dict:
    """Price one chunk of events and write its two parquet files (atomically)."""
    t0 = time.time()
    Qc, evs = task["quotes"], task["events"]
    Qc = Qc.sort_values(["event_id", "expiration", "call_put", "strike"])
    by = {k: g for k, g in Qc.groupby("event_id", sort=False)}
    outs, infos = [], []
    for e in evs:
        Qe = by[e["event_id"]]
        meta = {k: e[k] for k in EV_PASS}
        try:
            o, inf = price_event(e, Qe)
            inf = {**meta, **inf}
        except Exception as exc:  # noqa: BLE001  (an event never disappears: its quotes stay with NaN prices)
            o = Qe.copy()
            for m in MODELS:
                for c in ("P_", "IV_"):
                    o[c + m] = np.nan
                    o[c + m + "_post"] = np.nan
            inf = dict(meta, n_quotes=len(Qe), errors=f"event_error:{type(exc).__name__}:{str(exc)[:160]}")
            for m in MODELS:
                inf["status_" + m] = "event_error"
        outs.append(o)
        infos.append(inf)
    O = pd.concat(outs, ignore_index=True)
    I = pd.DataFrame(infos)
    for path, df in ((task["path_q"], O), (task["path_e"], I)):
        tmp = Path(str(path) + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return dict(chunk=task["chunk"], n_events=len(evs), n_quotes=len(O), seconds=time.time() - t0,
                errors=int((I.get("errors", pd.Series(dtype=str)).fillna("") != "").sum()))


# ------------------------------------------------------------------------------------------------ chunk bookkeeping
EV_PASS = ["event_id", "act_symbol", "firm_id", "E", "quarter", "year", "is_dev", "is_holdout", "split", "when_kind",
           "lag_pre", "d_pre", "d_post", "S_pre", "S_post", "r_1m", "r_1m_post", "vix", "sigma_hv", "diffusion_days",
           "dj_available", "dj_negative", "dj_sigma_bg2", "dj_sigma_J2", "dj_sigma_bg", "dj_sigma_J", "dj_iv_short",
           "dj_iv_long", "dj_dte_short", "dj_dte_long", "n_past", "hist_sigma_J", "past_abs_move_mean",
           "realized_log_move", "straddle_implied_move", "tercile_price", "tercile_past_move", "tercile_vix",
           "tercile_spread", "stratum", "fd_sub", "pool_n", "pool_p", "pool_mu", "pool_md", "expiration1",
           "expiration2", "dte1", "dte2", "Ttr1", "Ttr2", "strike_atm1", "strike_atm2", "mid_call1", "mid_put1",
           "mid_call2", "mid_put2", "atm_iv1", "atm_iv2", "q1", "q2", "n_kept_expirations", "kept_near_expiration"]


def chunk_paths(split: str, h: str, k: int) -> tuple[Path, Path]:
    return CHUNKS / f"{split}_{h}_{k:04d}_q.parquet", CHUNKS / f"{split}_{h}_{k:04d}_e.parquet"


def make_tasks(evk: pd.DataFrame, Q: pd.DataFrame, split: str, h: str) -> list[dict]:
    E_ = evk[evk.split == split].sort_values("event_id")
    tasks = []
    ids = E_.event_id.to_numpy()
    recs = E_[EV_PASS + ["px", "pz2"]].to_dict("records")
    Qs = Q[Q.event_id.isin(ids)]
    qb = {k: g for k, g in Qs.groupby("event_id", sort=False)}
    for k in range(0, len(recs), CHUNK_EVENTS):
        chunk = recs[k:k + CHUNK_EVENTS]
        pq_, pe_ = chunk_paths(split, h, k // CHUNK_EVENTS)
        tasks.append(dict(chunk=k // CHUNK_EVENTS, split=split, path_q=pq_, path_e=pe_, events=chunk,
                          quotes=pd.concat([qb[c["event_id"]] for c in chunk])))
    return tasks


def run_split(split: str, workers: int, max_minutes: float, limit: int | None, t_start: float) -> dict:
    h = spec_hash()[:12]
    tag = split if not limit else f"{split}test{limit}"
    evk, Q, chk = load_inputs((split,), limit)
    log(f"{tag}: {len(evk)} events, {len(Q)} kept quotes; inputs loaded in {chk['load_seconds']}s; spec hash {h}")
    log(f"  input checks: {json.dumps({k: v for k, v in chk.items() if k != 'fd_subsample'}, default=str)}")
    evk = evk.assign(split=tag) if limit else evk
    tasks = make_tasks(evk, Q.assign(split=tag) if limit else Q, tag, h)
    todo = [t for t in tasks if not (t["path_q"].exists() and t["path_e"].exists())]
    log(f"  {len(tasks)} chunks of <= {CHUNK_EVENTS} events, {len(tasks) - len(todo)} already done, {len(todo)} to do "
        f"with {workers} workers")
    done = []
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {}
            it = iter(todo)
            stop = False

            def submit_next():
                t = next(it, None)
                if t is not None:
                    pending[pool.submit(price_chunk, t)] = t["chunk"]
                return t is not None

            for _ in range(workers):
                if not submit_next():
                    break
            while pending:
                fin, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for f in fin:
                    c = pending.pop(f)
                    try:
                        rres = f.result()
                        done.append(rres)
                        log(f"  chunk {tag}/{c:04d}: {rres['n_events']} events, {rres['n_quotes']} quotes, "
                            f"{rres['seconds']:.0f}s, {rres['errors']} events with errors; "
                            f"{len(tasks) - len(todo) + len(done)}/{len(tasks)} done, "
                            f"{(time.time() - t_start) / 60:.1f} min elapsed")
                    except Exception as exc:  # noqa: BLE001
                        log(f"  chunk {tag}/{c:04d} FAILED: {type(exc).__name__}: {exc}")
                    if not stop and (time.time() - t_start) / 60.0 > max_minutes:
                        stop = True
                        log(f"  --max-minutes {max_minutes} reached: no new chunks submitted")
                    if not stop:
                        submit_next()
    n_done = sum(1 for t in tasks if t["path_q"].exists() and t["path_e"].exists())
    return dict(split=tag, hash=h, chunks=len(tasks), chunks_done=n_done, complete=n_done == len(tasks),
                input_checks=chk, seconds_this_run=round(time.time() - t_start, 1),
                compute_seconds_this_run=round(sum(d["seconds"] for d in done), 1))


def collect(split: str, h: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    fq = sorted(CHUNKS.glob(f"{split}_{h}_*_q.parquet"))
    fe = sorted(CHUNKS.glob(f"{split}_{h}_*_e.parquet"))
    if not fq:
        return None, None
    return (pd.concat([pd.read_parquet(f) for f in fq], ignore_index=True),
            pd.concat([pd.read_parquet(f) for f in fe], ignore_index=True))


def expected_chunks(split: str) -> int:
    Qe = pd.read_parquet(F_QUOTES, columns=["event_id", "is_dev"], filters=[("keep", "==", True)])
    n = Qe[Qe.is_dev == (split == "dev")].event_id.nunique()
    return int(math.ceil(n / CHUNK_EVENTS))


# ------------------------------------------------------------------------------------------------ assembly and summary
def assemble(run_info: list[dict]) -> dict:
    h = spec_hash()[:12]
    parts_q, parts_e, complete = [], [], {}
    for split in ("dev", "holdout"):
        nexp = expected_chunks(split)
        nhave = len(list(CHUNKS.glob(f"{split}_{h}_*_q.parquet")))
        complete[split] = dict(chunks_expected=nexp, chunks_present=nhave, complete=nhave == nexp)
        if nhave == nexp and nexp > 0:
            q_, e_ = collect(split, h)
            parts_q.append(q_)
            parts_e.append(e_)
    if not parts_q:
        log("assemble: no complete split for the current spec hash; nothing written")
        return dict(complete=complete)
    O = pd.concat(parts_q, ignore_index=True).sort_values(["event_id", "expiration", "call_put", "strike"])
    EVO = pd.concat(parts_e, ignore_index=True).sort_values("event_id").reset_index(drop=True)
    chk = {}
    prev = json.loads(F_SUMMARY.read_text(encoding="utf-8")) if F_SUMMARY.exists() else {}
    for r_ in prev.get("runs", []) + run_info:
        if r_.get("hash") == h and r_.get("input_checks"):
            chk[r_["split"]] = r_["input_checks"]
    # per-event parameters onto the quote rows
    par_cols = ["sig_bg_Q", "J2_Q", "var_Q", "pQ", "eta1Q", "eta2Q", "calib_ok", "shape_src_Q", "pP", "eta1P", "eta2P",
                "var_P", "n_hist", "p_prereg", "eta1_prereg", "eta2_prereg", "skew_flag", "t_E", "expiration1",
                "expiration2", "sigma_hv", "dj_sigma_bg", "dj_sigma_J2", "dj_iv_long", "hist_sigma_J", "n_past",
                "stratum", "realized_log_move"]
    O = O.merge(EVO[["event_id"] + [c for c in par_cols if c in EVO.columns]], on="event_id", how="left")
    O.to_parquet(F_PRICED, index=False)
    EVO.to_parquet(F_EVOUT, index=False)
    log(f"assemble: wrote {F_PRICED.name} ({len(O):,} quotes, {O.event_id.nunique():,} events) and {F_EVOUT.name} "
        f"({len(EVO):,} events)")
    S = summarize(O, EVO, complete, chk, run_info, h)
    return S


def summarize(O, EVO, complete, chk, run_info, h) -> dict:
    prev = {}
    if F_SUMMARY.exists():
        try:
            prev = json.loads(F_SUMMARY.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prev = {}
    runs = [r for r in prev.get("runs", []) if r.get("hash") == h] + run_info
    S: dict = dict(generated_utc=utc(), spec_hash=h, complete=complete, settings=SETTINGS, models=MODELS,
                   input_checks=chk, runs=runs)
    by = {}
    for split, g in O.groupby(O.is_dev.map({True: "dev", False: "holdout"})):
        ge = EVO[EVO.split == split]
        d = dict(events=int(g.event_id.nunique()), quotes=int(len(g)), post_linked=int(g.post_linked.sum()),
                 post_priced=int(g.post_priced.sum()), keep_post=int(g.keep_post.sum()),
                 in_calib_quotes=int(g.in_calib.sum()), skew_used_quotes=int(g.skew_used.sum()),
                 fd_sub_events=int(ge.fd_sub.sum()), fd_sub_quotes=int(g.fd_sub.sum()),
                 fd_eep_quotes=int(g.EEP_KouQ.notna().sum()) if "EEP_KouQ" in g else 0,
                 fd_american_solved=int(g.FDam_KouQ.notna().sum()) if "FDam_KouQ" in g else 0,
                 compute_seconds=float(ge.runtime_s.sum()) if "runtime_s" in ge else None, models={})
        for m in MODELS:
            pe = g.groupby("event_id")["P_" + m].apply(lambda s: bool(np.isfinite(s).any()))
            d["models"][m] = dict(
                events_priced=int(pe.sum()), quotes_priced=int(np.isfinite(g["P_" + m]).sum()),
                quotes_with_iv=int(np.isfinite(g["IV_" + m]).sum()),
                post_priced=int(np.isfinite(g["P_" + m + "_post"]).sum()),
                post_with_iv=int(np.isfinite(g["IV_" + m + "_post"]).sum()),
                status=ge["status_" + m].value_counts().to_dict() if "status_" + m in ge else {})
        if "calib_ok" in ge:
            cr = np.maximum(ge.calib_resid1.abs(), ge.calib_resid2.abs())
            d["kou_q_calibration"] = dict(attempted=int(ge.calib_ok.notna().sum()), exact=int((ge.calib_ok == True).sum()),  # noqa: E712
                                          max_abs_resid_quantiles={str(qq): float(cr.quantile(qq)) for qq in
                                                                   (0.5, 0.9, 0.95, 0.99, 1.0)} if cr.notna().any() else {},
                                          shape_source=ge.shape_src_Q.value_counts().to_dict())
        if "skew_flag" in ge:
            d["prereg_skew"] = dict(flag=ge.skew_flag.value_counts().to_dict(),
                                    kind=ge.skew_kind.value_counts().to_dict() if "skew_kind" in ge else {})
        d["event_errors"] = int((ge.errors.fillna("") != "").sum()) if "errors" in ge else 0
        by[split] = d
    S["by_split"] = by
    if F_CHECKS.exists():
        S["checks_file"] = F_CHECKS.relative_to(ROOT).as_posix()
    if F_FREEZE.exists():
        fz = json.loads(F_FREEZE.read_text(encoding="utf-8"))
        S["spec_freeze"] = dict(frozen_utc=fz.get("frozen_utc"), amendments=len(fz.get("amendments", [])))
    S["columns"] = dict(
        per_model=["P_<model>", "IV_<model>", "P_<model>_post", "IV_<model>_post"],
        extra=["EEP_CRR", "EEP_CRR_post", "EEP_KouQ", "FDam_KouQ", "FDeu_KouQ", "EEP_KouQ_post", "in_calib",
               "skew_used", "fd_sub", "post_priced"])
    kd.write_json(F_SUMMARY, S)
    log(f"summary written: {F_SUMMARY.name}")
    return S


# ------------------------------------------------------------------------------------------------ freeze / amend
def freeze(args) -> None:
    if F_FREEZE.exists() and not args.force_freeze:
        raise SystemExit("spec_freeze.json exists; use --amend for a post-freeze change")
    dev_ok = expected_chunks("dev") == len(list(CHUNKS.glob(f"dev_{spec_hash()[:12]}_*_q.parquet")))
    rec = dict(
        frozen_utc=utc(), note="Specification frozen on the development sample (2020-01-22..2021-12-31) before any "
                               "holdout (2022-01-01..2025-04-22) quote was priced.",
        dev_run_complete_under_this_hash=dev_ok, spec_hash=spec_hash(),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in all_spec_files()},
        pricing_files=[p.relative_to(ROOT).as_posix() for p in pricing_files()],
        settings=SETTINGS, models=MODELS,
        deviations=[
            dict(item="Kou-SEJ-P estimator", plan="DE fit by MLE (PLAN.md)",
                 used="sign-split moment estimator of the recent study (recent_price.hist_law / scaled_law)",
                 reason="the same estimator as the recent study; the development sample has at most 8 announcements "
                        "per firm, below the 12 that estimate_firms.py requires for a per-firm DE MLE"),
            dict(item="Kou-SEJ-Q primary specification", plan="announcement variance from the two-expiry "
                 "decomposition, asymmetry from the pre-event skew (preregistration.md)",
                 used="the recent study's calibration (shape from the firm history, background and announcement "
                      "variance fitted to the pair's ATM IVs); the literal pre-registered variant is priced as "
                      "Kou-SEJ-Q-prereg and reported alongside",
                 reason="keeps the main study and the recent study on one specification"),
            dict(item="clock of option-implied inputs", plan="time in trading years (PLAN.md)",
                 used="calendar-time accrual for option-implied volatilities (sigma_eff = sigma_cal sqrt((DTE/365)/T))",
                 reason="the decomposition in events.parquet (shared announcement variance) is computed with "
                        "T = DTE/365; one clock keeps DJ-implied, Kou-SEJ-Q and Kou-SEJ-Q-prereg comparable"),
            dict(item="CRR-HV", plan="American CRR binomial", used="CRR control variate BS + (CRR_am - CRR_eu), "
                 f"{CRR_STEPS} steps", reason="relative error < 1e-3 at a few hundred steps (checked on dev)"),
            dict(item="post-event leg", plan="the same metrics at d_post", used="each model's background "
                 "diffusion at S_post, r_post, q_post, T_post", reason="the announcement has passed"),
        ],
        amendments=[])
    if F_CHECKS.exists():
        c = json.loads(F_CHECKS.read_text(encoding="utf-8"))
        rec["dev_checks_summary"] = {k: v.get("verdict") if isinstance(v, dict) else None for k, v in c.items()}
    kd.write_json(F_FREEZE, rec)
    log(f"spec frozen: {F_FREEZE.name} (spec hash {rec['spec_hash'][:12]}, dev complete {dev_ok})")


def verify_freeze() -> dict:
    if not F_FREEZE.exists():
        raise SystemExit("holdout refused: output/spec_freeze.json does not exist (run --freeze after the dev run)")
    fz = json.loads(F_FREEZE.read_text(encoding="utf-8"))
    cur = {p.relative_to(ROOT).as_posix(): sha(p) for p in pricing_files()}
    last = dict(fz["files"])
    for a in fz.get("amendments", []):
        last.update(a.get("files", {}))
    changed = [k for k, v in cur.items() if last.get(k) != v]
    if changed:
        raise SystemExit(f"holdout refused: pricing files changed after the freeze without an amendment: {changed}")
    other = {p.relative_to(ROOT).as_posix(): sha(p) for p in all_spec_files() if p not in pricing_files()}
    oc = [k for k, v in other.items() if last.get(k) not in (None, v)]
    if oc:
        log(f"  note: non-pricing files changed since the freeze (not used by the pricer): {oc}")
    return fz


def amend(reason: str, diff_summary: str, only: list[str] | None = None) -> None:
    """Record a post-freeze change.  only: the specification files this amendment covers (paths relative to the
    paper folder); the other changed files are left to their own amendment and listed as not covered."""
    fz = json.loads(F_FREEZE.read_text(encoding="utf-8"))
    last = dict(fz["files"])
    for a in fz.get("amendments", []):
        last.update(a.get("files", {}))
    cur = {p.relative_to(ROOT).as_posix(): sha(p) for p in all_spec_files()}
    changed = {k: v for k, v in cur.items() if last.get(k) != v}
    rec = dict(time_utc=utc(), reason=reason, diff_summary=diff_summary, files=changed, spec_hash=spec_hash())
    if only:
        unknown = [k for k in only if k not in cur]
        if unknown:
            raise SystemExit(f"--amend-files: not specification files: {unknown}")
        rec["files"] = {k: v for k, v in changed.items() if k in only}
        rec["changed_not_covered"] = sorted(k for k in changed if k not in only)
    fz.setdefault("amendments", []).append(rec)
    kd.write_json(F_FREEZE, fz)
    log(f"amendment recorded in {F_FREEZE.name}: {reason} (files {list(rec['files'])}"
        + (f"; changed, not covered: {rec['changed_not_covered']}" if only else "") + ")")


# ------------------------------------------------------------------------------------------------ development checks
def load_checks() -> dict:
    if F_CHECKS.exists():
        return json.loads(F_CHECKS.read_text(encoding="utf-8"))
    return {}


def save_checks(c: dict) -> None:
    kd.write_json(F_CHECKS, c)


def fd_check(workers: int) -> None:
    """Grid study for the American FD on development-sample subsample quotes: EEP at (400,200), (800,400),
    (1600,800) against (3200,1600), with Kou-SEJ-Q parameters of the event (calibrated here)."""
    evk, Q, _ = load_inputs(("dev",))
    rng = np.random.default_rng(SEED)
    sub = evk[evk.fd_sub].sample(n=min(12, int(evk.fd_sub.sum())), random_state=SEED)
    jobs = []
    for e in sub[EV_PASS + ["px", "pz2"]].to_dict("records"):
        Qe = Q[Q.event_id == e["event_id"]]
        o, inf = price_event({**e, "fd_sub": False}, Qe)
        if not np.isfinite(inf.get("sig_bg_Q", np.nan)):
            continue
        puts = o[~o.is_call].reset_index(drop=True)
        if puts.empty:
            continue
        pick = puts.iloc[np.sort(rng.choice(len(puts), size=min(4, len(puts)), replace=False))]
        jQ = ScheduledJump(inf["t_E"], inf["pQ"], inf["eta1Q"], inf["eta2Q"])
        for i in pick.index:
            rw = pick.loc[i]
            sg = inf["sig_bg_Q"] * math.sqrt((rw["dte"] / CAL_YEAR) / rw["T"])
            for case, rr in (("dev", float(rw["r"])), ("rate_stress_5.5pct", 0.055)):
                m = KouSEJ(Kou(sigma=sg, r=rr, q=float(rw["q"])), jQ)
                cosp = float(price_european_cos(m, float(e["S_pre"]), float(rw["strike"]), float(rw["T"]), "put",
                                                N=COS_N, Lc=COS_L))
                jobs.append((case, int(e["event_id"]), float(rw["strike"]), float(rw["T"]), float(e["S_pre"]), m,
                             cosp, float(rw["mid"]), float(rw["ask"] - rw["bid"])))
    grids = [(400, 200), (800, 400), (1600, 800), (3200, 1600)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_fd_grid_job, [(j, grids) for j in jobs]))
    Rall = pd.DataFrame(res)
    out = dict(grids=[list(g) for g in grids], note="dev: development-sample quotes with their own rates (about "
               "0-0.1% in 2020-2021); rate_stress_5.5pct: the same quotes and Kou-SEJ-Q parameters with r = 5.5%, "
               "where the early-exercise premium is large (no holdout data used)")
    ok_all = True
    for case, R in Rall.groupby("case"):
        ref = R["eep_3200x1600"]
        o = dict(n_quotes=int(len(R)), n_events=int(R.event_id.nunique()))
        for g in grids[:-1]:
            c = f"eep_{g[0]}x{g[1]}"
            o[c] = dict(max_abs_err=float((R[c] - ref).abs().max()), median_abs_err=float((R[c] - ref).abs().median()),
                        max_rel_err_price=float(((R[c] - ref).abs() / (R.cos + ref)).max()),
                        max_err_over_half_spread=float(((R[c] - ref).abs() / (0.5 * R.spread)).max()),
                        seconds_per_solve=float(R[f"sec_{g[0]}x{g[1]}"].mean()))
            o[c + "_eu_vs_cos_max_abs"] = float((R[f"eu_{g[0]}x{g[1]}"] - R.cos).abs().max())
        o["eep_ref"] = dict(median=float(ref.median()), max=float(ref.max()),
                            median_pct_of_price=float((ref / R.cos).median() * 100),
                            max_pct_of_price=float((ref / R.cos).max() * 100))
        choice = next((g for g in grids[:-1] if o[f"eep_{g[0]}x{g[1]}"]["max_rel_err_price"] < 1e-3
                       and o[f"eep_{g[0]}x{g[1]}"]["max_err_over_half_spread"] < 0.01), grids[-2])
        o["chosen_grid"] = list(choice)
        cur = o[f"eep_{FD_GRID[0]}x{FD_GRID[1]}"]
        ok_all &= cur["max_rel_err_price"] < 1e-3 and cur["max_err_over_half_spread"] < 0.01
        out[case] = o
    out["rule"] = "coarsest grid with max |EEP - EEP_ref| / American price < 1e-3 and < 1% of the half-spread"
    out["grid_in_settings"] = list(FD_GRID)
    out["verdict"] = "pass" if ok_all else "settings grid too coarse"
    out["rows"] = Rall.to_dict("records")
    c = load_checks()
    c["fd_grid_convergence"] = out
    save_checks(c)
    for case in ("dev", "rate_stress_5.5pct"):
        o = out[case]
        log(f"fd-check [{case}]: {o['n_quotes']} quotes, median EEP {o['eep_ref']['median']:.2e}; " + "; ".join(
            f"{g[0]}x{g[1]} max|dEEP| {o[f'eep_{g[0]}x{g[1]}']['max_abs_err']:.2e} rel "
            f"{o[f'eep_{g[0]}x{g[1]}']['max_rel_err_price']:.2e} ({o[f'eep_{g[0]}x{g[1]}']['seconds_per_solve'] * 1e3:.0f} ms)"
            for g in grids[:-1]) + f"; chosen {o['chosen_grid']}, settings {FD_GRID}")
    log(f"fd-check verdict: {out['verdict']}")


def _fd_grid_job(arg):
    (case, eid, K, T, S, m, cosp, mid, spread), grids = arg
    out = dict(case=case, event_id=eid, K=K, T=T, S=S, cos=cosp, mid=mid, spread=spread)
    for M, N in grids:
        t = time.perf_counter()
        am = float(np.asarray(price_fd(m, Option(K, T, "put"), Grid(M, N), american=True).price(S)))
        eu = float(np.asarray(price_fd(m, Option(K, T, "put"), Grid(M, N), american=False).price(S)))
        out[f"eep_{M}x{N}"] = am - eu
        out[f"eu_{M}x{N}"] = eu
        out[f"sec_{M}x{N}"] = (time.perf_counter() - t) / 2
    return out


def dev_checks() -> None:
    """Sanity checks on the development run (results_priced.parquet dev rows)."""
    O = pd.read_parquet(F_PRICED)
    O = O[O.is_dev].copy()
    EVO = pd.read_parquet(F_EVOUT)
    EVO = EVO[EVO.split == "dev"].copy()
    c = load_checks()
    rng = np.random.default_rng(SEED)
    # 1. Kou-SEJ-Q reproduces the calibration ATM IVs
    cr = np.maximum(EVO.calib_resid1.abs(), EVO.calib_resid2.abs())
    c["calibration"] = dict(attempted=int(EVO.calib_ok.notna().sum()), exact=int((EVO.calib_ok == True).sum()),  # noqa: E712
                            share_exact=float((EVO.calib_ok == True).mean()),  # noqa: E712
                            resid_quantiles={str(qq): float(cr.quantile(qq)) for qq in (0.5, 0.9, 0.99, 1.0)},
                            not_exact_dj_negative=int(((EVO.calib_ok == False) & (EVO.dj_sigma_J2 <= 0)).sum()),  # noqa: E712
                            not_exact_total=int((EVO.calib_ok == False).sum()))  # noqa: E712
    # independent re-pricing of the calibration targets from the stored parameters
    ok = EVO[EVO.calib_ok == True]  # noqa: E712
    pick = ok.sample(n=min(40, len(ok)), random_state=SEED)
    dd = []
    for e in pick.itertuples(index=False):
        jQ = ScheduledJump(e.t_E, e.pQ, e.eta1Q, e.eta2Q)
        for j in (1, 2):
            K_, T_, dte_, q_ = getattr(e, f"strike_atm{j}"), getattr(e, f"Ttr{j}"), getattr(e, f"dte{j}"), getattr(e, f"q{j}")
            sg = e.sig_bg_Q * math.sqrt((dte_ / CAL_YEAR) / T_)
            pv = [mixture_price_bs(jQ, e.S_pre, K_, T_, e.r_1m, q_, sg, kind)[0] for kind in ("call", "put")]
            ivm = ivinv(np.array(pv), e.S_pre, K_, T_, e.r_1m, np.array([True, False]), q_)
            mk = ivinv(np.array([getattr(e, f"mid_call{j}"), getattr(e, f"mid_put{j}")]), e.S_pre, K_, T_, e.r_1m,
                       np.array([True, False]), q_)
            v = np.isfinite(mk)
            dd.append(abs(np.nanmean(ivm[v]) - np.nanmean(mk[v])))
    c["calibration"]["requadrature_max_abs_iv_diff"] = float(np.max(dd))
    c["calibration"]["verdict"] = "pass" if np.max(dd) < 2 * CALIB_TOL else "fail"
    # 2. COS against an independent European method (adaptive quadrature over the announcement law) and parity
    evs = EVO[(EVO["status_Kou-SEJ-Q"].str.startswith("ok")) & (EVO["status_Kou-SEJ-P"] == "ok")
              & (EVO["status_Kou-SEJ-Q-prereg"].str.startswith("ok"))].sample(n=8, random_state=SEED)
    dq, dpar = [], []
    for e in evs.itertuples(index=False):
        g = O[O.event_id == e.event_id]
        for i in g.index:
            rw = g.loc[i]
            S_, K_, T_, r_, q_ = (float(rw[col]) for col in ("S_pre", "strike", "T", "r", "q"))
            Tc_ = float(rw["dte"]) / CAL_YEAR
            for mname, jump, sg in (
                    ("Kou-SEJ-P", ScheduledJump(e.t_E, e.pP, e.eta1P, e.eta2P), e.sigma_hv),
                    ("Kou-SEJ-Q", ScheduledJump(e.t_E, e.pQ, e.eta1Q, e.eta2Q), e.sig_bg_Q * math.sqrt(Tc_ / T_)),
                    ("Kou-SEJ-Q-prereg", ScheduledJump(e.t_E, e.p_prereg, e.eta1_prereg, e.eta2_prereg),
                     math.sqrt(e.dj_sigma_bg2 * Tc_ / T_))):
                cp = [mixture_price_bs(jump, S_, K_, T_, r_, q_, sg, k)[0] for k in ("call", "put")]
                dq.append(abs(float(rw["P_" + mname]) - (cp[0] if rw["is_call"] else cp[1])))
                fwd = S_ * math.exp(-q_ * T_) - K_ * math.exp(-r_ * T_)
                dpar.append(abs(cp[0] - cp[1] - fwd))          # parity of the independent quadrature prices
                m = KouSEJ(Kou(sigma=sg, r=r_, q=q_), jump)     # the other kind by COS against quadrature
                other = "put" if rw["is_call"] else "call"
                dq.append(abs(float(price_european_cos(m, S_, K_, T_, other, N=COS_N, Lc=COS_L))
                              - (cp[1] if rw["is_call"] else cp[0])))
    c["cos_vs_quadrature"] = dict(events=int(len(evs)), comparisons=len(dq), max_abs_diff=float(np.max(dq)),
                                  verdict="pass" if np.max(dq) < 1e-6 else "fail")
    # parity of the model prices: COS prices both kinds (calls through parity) and matches the quadrature on both
    # kinds, so the quadrature parity violation bounds the model's; BS-type models: price the other kind on all quotes
    bsp = []
    for m in ("BS-HV", "BS-IVlong", "Mkt-ATM", "DJ-hist", "DJ-implied"):
        g = O[np.isfinite(O["IV_" + m])]
        sgm = g["IV_" + m].to_numpy()
        S_, K_, T_, r_, q_ = (g[col].to_numpy(float) for col in ("S_pre", "strike", "T", "r", "q"))
        cc = bsv(S_, K_, T_, r_, sgm, True, q_)
        pp = bsv(S_, K_, T_, r_, sgm, False, q_)
        bsp.append(float(np.max(np.abs(cc - pp - (S_ * np.exp(-q_ * T_) - K_ * np.exp(-r_ * T_))))))
    c["put_call_parity_european"] = dict(comparisons=len(dpar), max_abs_violation_quadrature=float(np.max(dpar)),
                                         max_abs_violation_bs_models=float(np.max(bsp)),
                                         verdict="pass" if max(np.max(dpar), np.max(bsp)) < 1e-6 else "fail")
    # 3. COS vs FD European on the subsample
    s = O[O.FDeu_KouQ.notna()]
    de = (s.FDeu_KouQ - s["P_Kou-SEJ-Q"]).abs()
    c["cos_vs_fd_european"] = dict(quotes=int(len(s)), events=int(s.event_id.nunique()), max_abs_diff=float(de.max()),
                                   median_abs_diff=float(de.median()),
                                   max_over_half_spread=float((de / (0.5 * (s.ask - s.bid))).max()),
                                   verdict="pass" if (de / (0.5 * (s.ask - s.bid))).max() < 0.05 else "fail")
    # 4. NaN / range
    nan = {}
    for m in MODELS:
        ok_ev = EVO.loc[EVO["status_" + m].astype(str).str.startswith("ok"), "event_id"]
        g = O[O.event_id.isin(ok_ev)]
        p = g["P_" + m]
        nan[m] = dict(quotes_in_ok_events=int(len(g)), nan_price=int((~np.isfinite(p)).sum()),
                      nan_iv=int((~np.isfinite(g["IV_" + m])).sum()), negative=int((p < 0).sum()),
                      above_spot_or_strike=int(((g.is_call & (p > g.S_pre)) | (~g.is_call & (p > g.strike))).sum()),
                      post_nan_where_linked=int((g.post_priced & ~np.isfinite(g["P_" + m + "_post"])).sum()))
    c["nan_and_range"] = dict(by_model=nan, verdict="pass" if all(v["nan_price"] == 0 and v["negative"] == 0 for v in
                                                                 nan.values()) else "check")
    # 5. BS-HV IVs equal sigma_hv (the inversion is checked where it is well conditioned: BS vega at sigma_hv
    #    above 1e-5 S; below that the price carries no information about the volatility at double precision)
    vg = pd.Series(kd.bs_vega(O.S_pre, O.strike, O["T"], O.r, O.sigma_hv, O.q), index=O.index)
    vgp = pd.Series(kd.bs_vega(O.S_post, O.strike, O.T_post, O.r_post, O.sigma_hv, O.q_post), index=O.index)
    g = O[np.isfinite(O["IV_BS-HV"])]
    d1 = (g["IV_BS-HV"] - g.sigma_hv).abs()
    w1 = vg.loc[g.index] > 1e-5 * g.S_pre
    g2 = O[np.isfinite(O["IV_BS-HV_post"])]
    d2 = (g2["IV_BS-HV_post"] - g2.sigma_hv).abs()
    w2 = vgp.loc[g2.index] > 1e-5 * g2.S_post
    c["bshv_iv_equals_sigma_hv"] = dict(
        quotes=int(len(g)), well_conditioned=int(w1.sum()), max_abs_diff_well_conditioned=float(d1[w1].max()),
        max_abs_diff_all=float(d1.max()), post_quotes=int(len(g2)), post_well_conditioned=int(w2.sum()),
        post_max_abs_diff_well_conditioned=float(d2[w2].max()), post_max_abs_diff_all=float(d2.max()),
        verdict="pass" if max(d1[w1].max(), d2[w2].max()) < 1e-8 else "fail")
    # 5b. the Kou-SEJ-P law against the Estimation job's independent vectorized re-implementation (event_laws)
    if F_EVLAWS.exists():
        el = pd.read_parquet(F_EVLAWS, columns=["event_id", "pP", "eta1P", "eta2P", "vc", "n"])
        m_ = EVO[["event_id", "pP", "eta1P", "eta2P", "var_P", "n_hist"]].merge(el, on="event_id", suffixes=("", "_est"))
        m_ = m_.dropna(subset=["eta1P", "eta1P_est"])
        rel = lambda a, b: float(((m_[a] - m_[b]).abs() / m_[b].abs()).max()) if len(m_) else None  # noqa: E731
        c["kou_p_law_vs_event_laws"] = dict(events=int(len(m_)), max_rel_diff_var=rel("var_P", "vc"),
                                            max_rel_diff_eta1=rel("eta1P", "eta1P_est"),
                                            max_rel_diff_eta2=rel("eta2P", "eta2P_est"),
                                            max_abs_diff_p=float((m_.pP - m_.pP_est).abs().max()) if len(m_) else None,
                                            n_mismatch=int((m_.n_hist != m_.n).sum()))
        c["kou_p_law_vs_event_laws"]["verdict"] = "pass" if len(m_) and max(
            c["kou_p_law_vs_event_laws"]["max_rel_diff_eta1"], c["kou_p_law_vs_event_laws"]["max_rel_diff_eta2"],
            c["kou_p_law_vs_event_laws"]["max_rel_diff_var"]) < 1e-9 else "fail"
    # 6. CRR control variate accuracy
    need = O[(~O.is_call | (O.q > 0)) & np.isfinite(O["P_CRR-HV"])].reset_index(drop=True)
    pk = need.iloc[np.sort(rng.choice(len(need), size=min(300, len(need)), replace=False))]
    rel, same = [], []
    for i in pk.index:
        rw = pk.loc[i]
        a_ = (float(rw["S_pre"]), [float(rw["strike"])], float(rw["T"]), float(rw["r"]), float(rw["q"]),
              float(rw["sigma_hv"]))
        bs = float(bsv(a_[0], a_[1][0], a_[2], a_[3], a_[5], bool(rw["is_call"]), a_[4]))
        A, E = crr_vec(*a_, 4000, [bool(rw["is_call"])])
        ref = bs + float(A[0] - E[0])
        rel.append(abs(float(rw["P_CRR-HV"]) / ref - 1))
        if len(same) < 20:
            A, E = crr_vec(*a_, CRR_STEPS, [bool(rw["is_call"])])
            b = crr_price(a_[0], a_[1][0], a_[2], a_[3], a_[4], a_[5], CRR_STEPS,
                          "call" if rw["is_call"] else "put", True)
            same.append(abs(float(A[0]) - b))
    c["crr_control_variate"] = dict(quotes=len(rel), steps=CRR_STEPS, reference_steps=4000,
                                    max_rel_err=float(np.max(rel)), p99_rel_err=float(np.quantile(rel, 0.99)),
                                    vectorised_vs_bench_max_abs=float(np.max(same)),
                                    verdict="pass" if np.max(rel) < 1e-3 and np.max(same) < 1e-10 else "fail")
    # 7. Mkt-ATM reproduces the market ATM IV at the ATM strike (strike nearest S_pre)
    O["kd"] = (O.strike - O.S_pre).abs()
    atm = O[O.kd == O.groupby(["event_id", "expiration"]).kd.transform("min")]
    da = (atm["IV_Mkt-ATM"] - atm.iv).abs()
    dpair = atm.groupby(["event_id", "expiration"]).apply(
        lambda g: abs(g["IV_Mkt-ATM"].iloc[0] - g.iv.mean()) if g.call_put.nunique() == 2 else np.nan,
        include_groups=False).dropna()
    c["mkt_atm_at_atm_strike"] = dict(quotes=int(len(atm)), median_abs_diff_quote=float(da.median()),
                                      pairs_both_kinds=int(len(dpair)), median_abs_diff_pair_mean=float(dpair.median()),
                                      p95_abs_diff_pair_mean=float(dpair.quantile(0.95)),
                                      verdict="pass" if dpair.median() < 1e-3 else "check")
    # 8. development diagnostics: event-average RMSE in IV points, common sample (every European model defined)
    eu = [m for m in MODELS if m != "Kou-SEJ-Q-Am"]
    C = O.dropna(subset=["IV_" + m for m in eu])
    diag = {}
    for subset, g in (("all", C), ("not_in_calib", C[~C.in_calib]), ("in_calib", C[C.in_calib])):
        if g.empty:
            continue
        diag[subset] = dict(events=int(g.event_id.nunique()), quotes=int(len(g)), rmse_ev={m: float(
            (((g["IV_" + m] - g.iv) ** 2).groupby(g.event_id).mean() ** 0.5).mean() * 100) for m in eu},
            bias={m: float((g["IV_" + m] - g.iv).mean() * 100) for m in eu})
    c["dev_diagnostics_iv_points"] = diag
    c["generated_utc"] = utc()
    save_checks(c)
    for k, v in c.items():
        if isinstance(v, dict) and "verdict" in v:
            log(f"check {k}: {v['verdict']} " + json.dumps({a: b for a, b in v.items() if a not in ("rows", "by_model",
                                                                                                    "verdict")})[:400])
    for subset, d in diag.items():
        log(f"dev diagnostics [{subset}] {d['events']} events, {d['quotes']} quotes: " + ", ".join(
            f"{m} {d['rmse_ev'][m]:.2f}" for m in eu))


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], default=None)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--limit", type=int, default=0, help="price only the first N events (test run, own chunk tag)")
    ap.add_argument("--fd-check", action="store_true")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--force-freeze", action="store_true")
    ap.add_argument("--amend", default=None, help="reason for a post-freeze change")
    ap.add_argument("--amend-diff", default="", help="diff summary for --amend")
    ap.add_argument("--amend-files", nargs="*", default=None,
                    help="specification files the amendment covers (default: every changed file)")
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, 8))
    CHUNKS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.amend:
        amend(args.amend, args.amend_diff, args.amend_files)
        return
    if args.freeze:
        freeze(args)
        return
    if args.fd_check:
        fd_check(args.workers)
        return
    if args.checks:
        dev_checks()
        return
    runs = []
    if args.split:
        if args.split == "holdout" and not args.limit:
            fz = verify_freeze()
            log(f"holdout run under the freeze of {fz['frozen_utc']} ({len(fz.get('amendments', []))} amendments)")
        if args.split == "holdout" and args.limit:
            raise SystemExit("test runs (--limit) are allowed on the development sample only")
        info = run_split(args.split, args.workers, args.max_minutes, args.limit or None, t0)
        info["finished_utc"] = utc()
        runs.append(info)
        log(f"{info['split']}: {info['chunks_done']}/{info['chunks']} chunks done, complete {info['complete']}, "
            f"{info['seconds_this_run']}s this run")
        if args.limit:
            return
    if args.split or args.assemble:
        assemble(runs)


if __name__ == "__main__":
    main()
