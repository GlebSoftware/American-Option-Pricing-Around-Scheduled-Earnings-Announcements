#!/usr/bin/env python
r"""estimate_firms.py -- announcement-move laws, out-of-sample predictive comparison of announcement laws and the
earnings variance premium on the 2020-2025 primary sample (data/derived/events.parquet, ``in_sample``: the events
with at least one primary expiration, development and holdout together).

(a) Announcement-move distribution.  Realized announcement log moves x = ln(S_post/S_pre) (split- and dividend-
    adjusted, parity-implied spots at d_pre and d_post) pooled and per firm; diffusion correction of the second
    moment z^2 = x^2 - sigma_hv^2 * diffusion_days/252 (the shared definition); the double-exponential law fitted
    with the closed-form estimator of the pricing code (shape p, mean up move, mean down move from the sign split of
    the raw moves; scale rescaled so that the law's variance equals the diffusion-corrected second moment; the same
    floors eta1 >= 1.5, eta2 >= 1e-3) and, for firms with at least 12 announcements, by exact maximum likelihood of
    the DE law convolved with the Gaussian diffusion of each move; Gaussian and Student-t comparison (AIC with the
    parameter counts of the Monte Carlo study, and pooled log-likelihoods of firm-standardized moves); a
    firm-matched simulation of the AIC picks under a double-exponential and a Gaussian truth with each firm's own
    number of announcements and diffusion share (post-freeze, exploratory).
(b) Out-of-sample predictive comparison (post-freeze, exploratory; not pre-registered).  For every primary-sample
    event with n_past >= 4 prior announcements of the
    same firm (the prior set of sample_events.py: matched events with a finite move whose d_post <= the current
    d_pre), the log predictive density and the probability integral transform of the realized move under laws
    fitted on the prior moves only: Gaussian, Student-t(4) and Laplace with the firm's second moment, the DE law
    with the firm's sign-split shape (raw and diffusion-corrected scale, the latter convolved with the event's own
    diffusion: the Kou-SEJ-P announcement law), and pooled-shape variants (t with a pooled degree of freedom, DE
    with a pooled shape) whose shape is re-estimated each calendar quarter from the standardized moves of events
    that settled before the quarter began.  Means by development and holdout sample, paired differences against
    the Gaussian law with 90% event-bootstrap intervals.  A move flagged by the data screen (|x| > 20 x the RMS of
    the firm's other primary-sample moves; a probable spot error) is neither a target nor a firm-history prior move
    here; the pooled shapes keep the pricer's standardization by events.hist_sigma_J (sensitivity reported).
    This firm-level screen is a second line behind the spot-consistency screen of sample_events.py, which removes
    the moves of events whose parity spot is inconsistent with the neighboring snapshots before this script runs;
    when it flags no move, the tables carry no 'without flagged moves' rows and their notes say so.
(c) Earnings variance premium (shared definition): mean(dj_sigma_J^2) / mean(z^2) over primary-sample events with
    dj_available and a finite z^2, 1,000-draw event bootstrap (events ordered by event_id, multinomial weights from
    numpy.random.default_rng(20261014), 5th/95th percentiles); dev / holdout / all, by year and by VIX, past-move
    and price tercile; option-implied versus historical announcement variance (events.hist_sigma_J, and as a
    sensitivity without the flagged moves in the prior sets); option-implied versus historical expected absolute
    moves (medians).  Post-freeze, exploratory checks of the ratio (tables/est_premium_ts.tex): the decomposition on
    the trading clock (CLOCK_DEF), intervals from bootstrap draws of announcement weeks (WEEKS_DEF), and two placebo
    decompositions over pairs of expirations without an announcement, from data/derived/atm_iv.parquet
    (PLACEBO_DEF).
(d) Firm table for the 20 firms with the most primary-sample announcements (ties broken by the tighter median pre-event
    relative spread).

Outputs: data/derived/firm_laws.parquet (one row per firm and sample), data/derived/event_laws.parquet (one row
per predictive event), data/derived/premium_events.parquet (one row per event of the premium ratio: sigma_J^2 on
both clocks, z^2 and the placebo variances), tables/est_moves.tex, tables/est_firms.tex, tables/est_predictive.tex, tables/est_premium.tex,
tables/est_premium_ts.tex, figures/fig_est_moves.pdf, figures/fig_est_premium.pdf, output/estimation_firms.json, tables/est_macros.tex
(every number Section 6 quotes, from this script and from output/estimation_mc.json).

Inputs: data/derived/events.parquet, data/derived/atm_iv.parquet (placebos only), output/estimation_mc.json.
Run from the paper folder after estimate_mc.py (a few minutes, single process):

    python code/scripts/estimate_firms.py
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, log_ndtr, ndtr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import verify_common as vc  # noqa: E402  (paths, figure style, JSON helpers)
import estimate_mc as em  # noqa: E402  (closed-form DE MLE, Gaussian and t4 log-likelihoods of the MC study)
from kousej import data as kd  # noqa: E402  (NYSE trading-day calendar)

SCRIPT = "code/scripts/estimate_firms.py"
EVENTS = vc.PAPER / "data" / "derived" / "events.parquet"
ATM_IV = vc.PAPER / "data" / "derived" / "atm_iv.parquet"
FIRM_LAWS = vc.PAPER / "data" / "derived" / "firm_laws.parquet"
EVENT_LAWS = vc.PAPER / "data" / "derived" / "event_laws.parquet"
PREMIUM_EVENTS = vc.PAPER / "data" / "derived" / "premium_events.parquet"
JSON_PATH = vc.OUTPUT / "estimation_firms.json"
MC_JSON = vc.OUTPUT / "estimation_mc.json"
LOG_PATH = vc.OUTPUT / "estimation_firms_log.txt"
MACROS = vc.TABLES / "est_macros.tex"

SEED_BOOT = 20261014
NBOOT = 1000
MIN_PAST = 4            # DJ-hist / Kou-SEJ-P need >= 4 prior announcements
MIN_FIRM = 4            # per-firm laws
MIN_FIRM_STD = 8        # firms whose moves enter the pooled standardized sample
MIN_FIRM_MLE = 12       # DE-with-diffusion MLE and AIC comparison per firm
MIN_FIRM_MLE_DEV = 8    # the development sample has at most 8 announcements per firm
N_TOP = 20
POOL_MIN = 250          # minimum number of standardized prior moves for a pooled shape
SCREEN_U = 20.0         # data screen: move > 20 x the RMS of the firm's other moves
ETA1_FLOOR, ETA2_FLOOR = 1.5, 1e-3     # floors of the pricing estimator (recent_price.scaled_law)
ETA_CAP = 2000.0
DEGEN_RATE = 1000.0     # a sign-split rate above this (mean jump below 0.1%) marks a near-degenerate fit
NU_MAX = 200.0
FILL_RULES = {
    "pooled": "pooled moves (est_moves panel A: diffusion-corrected sigma_J and diffusion share): moves without "
              "sigma_hv are left out",
    "firm": "per-firm laws (est_moves panel C, est_firms, firm_laws.parquet; descriptive full-sample fits): a missing "
            "sigma_hv takes the median sigma_hv of the firm's other events in the same sample",
    "predictive": "predictive comparison: a prior event without sigma_hv takes the current event's sigma_hv "
                  "(information available at d_pre); the current event needs its own sigma_hv",
    "premium": "premium (shared definition): an event without sigma_hv has no z2 and is left out",
}
# post-freeze, exploratory checks of the premium ratio (clock and background term structure)
IV_LO, IV_HI = 0.05, 3.0        # admissible ATM implied volatility of the decomposition (sample_events.py, step 9)
PLACEBO_LAG_TD = 20             # placebo 2: first option snapshot at least 20 trading days after d_post ...
PLACEBO_TOL_DAYS = 7            # ... with expirations within 7 calendar days of the maturities of the event's pair
# firm-matched AIC simulation (Table est-moves, Panel C): replications per firm and seed (the Monte Carlo seed of
# estimate_mc.py, 20261013, plus 4, an offset that estimate_mc.py does not use)
AIC_SIM_REPS = 100
SEED_AIC_SIM = 20261017
DIFF_SHARE_MAX = 0.9            # cap on a firm's diffusion share in the simulation
SAMPLES = ("dev", "holdout", "all")
N_FLAGGED = [0]         # moves flagged by the firm-level data screen (set after load_events; read by the table notes)
CLOCK_CHECK: Dict[str, float] = {}   # recomputation check of the calendar-clock decomposition (set by load_events)
PREM_EV: List[Optional[pd.DataFrame]] = [None]   # per-event premium inputs on both clocks and placebos (premium())
SAMPLE_LABEL = {"dev": "Development 2020--2021", "holdout": "Holdout 2022--2025", "all": "All"}


# ----------------------------------------------------------------------------------------------------------------
# Logging and small helpers
# ----------------------------------------------------------------------------------------------------------------
class Log(em.Log):
    pass


@functools.lru_cache(maxsize=3)
def _boot_weights(n: int, nb: int, seed: int) -> np.ndarray:
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=nb).astype(float)
    W.setflags(write=False)
    return W


def boot_weights(n: int, nb: int = NBOOT, seed: int = SEED_BOOT) -> np.ndarray:
    """Event-bootstrap weights: row b holds the multiplicity of each event in draw b (same construction as the
    pricing scripts, with the estimation seed).  The weights depend only on (n, nb, seed), so the last few are
    cached (read-only)."""
    return _boot_weights(int(n), int(nb), int(seed))


def in_sample_mask(df: pd.DataFrame, sample: str) -> np.ndarray:
    if sample == "dev":
        return df["is_dev"].to_numpy(bool)
    if sample == "holdout":
        return df["is_holdout"].to_numpy(bool)
    return np.ones(len(df), bool)


def fnum(x, nd=2, signed=False) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def fint(x) -> str:
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{int(x):,}"


def fci(d: Optional[dict], nd=2, key="ratio") -> str:
    if not d or d.get(key) is None or not np.isfinite(d[key]):
        return "--"
    return f"{d[key]:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


# ----------------------------------------------------------------------------------------------------------------
# The pricing estimator (re-implemented vectorized; checked against recent_price.hist_law / scaled_law)
# ----------------------------------------------------------------------------------------------------------------
def sign_split(moves: np.ndarray) -> tuple:
    """(n, p, mean up move, mean |down move|) of raw moves; symmetric fallback (p = 0.5, both means = mean |x|)
    when one side is empty, exactly as recent_price.hist_law."""
    mv = np.asarray(moves, float)
    n = len(mv)
    up, dn = mv[mv > 0], -mv[mv < 0]
    if len(up) and len(dn):
        return n, len(up) / n, float(up.mean()), float(dn.mean())
    a = float(np.abs(mv).mean()) if n else np.nan
    return n, 0.5, a, a


def scaled_law_vec(p, mu, md, var):
    """recent_price.scaled_law, vectorized: the DE law with the sign-split shape rescaled to variance ``var``."""
    p, mu, md, var = (np.asarray(a, float) for a in (p, mu, md, var))
    EZ = p * mu - (1 - p) * md
    v = 2 * p * mu ** 2 + 2 * (1 - p) * md ** 2 - EZ ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.sqrt(var / v)
        e1 = np.maximum(1.0 / (c * mu), ETA1_FLOOR)
        e2 = np.maximum(1.0 / (c * md), ETA2_FLOOR)
    bad = ~(np.isfinite(var) & (var > 0) & np.isfinite(v) & (v > 0))
    return p, np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)


def de_abs_mean(p, e1, e2):
    return p / e1 + (1 - p) / e2


def de_m2(p, e1, e2):
    return 2 * p / e1 ** 2 + 2 * (1 - p) / e2 ** 2


def check_pricing_estimator(prior: pd.DataFrame, log: Log) -> dict:
    """Re-computation check: the vectorized estimator against recent_price.hist_law / scaled_law."""
    out = {"checked": 0, "max_abs_diff_eta1": None, "max_abs_diff_eta2": None, "max_abs_diff_p": None,
           "status": "skipped"}
    try:
        from recent_price import hist_law, scaled_law  # noqa: WPS433
    except Exception as exc:  # noqa: BLE001
        out["status"] = f"recent_price not importable ({type(exc).__name__})"
        log(f"  pricing-estimator check skipped: {out['status']}")
        return out
    rng = np.random.default_rng(7)
    ids = prior["event_id"].unique()
    pick = rng.choice(ids, size=min(400, len(ids)), replace=False)
    d1, d2, dp = [], [], []
    for eid in pick:
        g = prior[prior.event_id == eid]
        H = pd.DataFrame({"move": g.x.to_numpy(), "z2": g.z2.to_numpy()})
        law = hist_law(H)
        n, p, mu, md = sign_split(g.x.to_numpy())
        var = float(g.z2.mean())                      # pandas mean skips NaN, as hist_law does
        if law is None:
            ok = not (np.isfinite(var) and var > 0 and n >= 4)
            d1.append(0.0 if ok else np.inf)
            continue
        pr, e1r, e2r = scaled_law(law["p"], law["mu"], law["md"], law["var"])
        pv, e1v, e2v = scaled_law_vec(p, mu, md, var)
        d1.append(abs(float(e1v) - e1r))
        d2.append(abs(float(e2v) - e2r))
        dp.append(abs(float(pv) - pr))
    out.update(checked=int(len(pick)), max_abs_diff_eta1=float(np.max(d1)), max_abs_diff_eta2=float(np.max(d2)),
               max_abs_diff_p=float(np.max(dp)), status="ok" if max(np.max(d1), np.max(d2), np.max(dp)) < 1e-9
               else "MISMATCH")
    log(f"  pricing-estimator re-computation check on {len(pick)} events: max |d eta1| {out['max_abs_diff_eta1']:.2e}, "
        f"|d eta2| {out['max_abs_diff_eta2']:.2e}, |d p| {out['max_abs_diff_p']:.2e} -> {out['status']}")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Densities and distribution functions (vectorized)
# ----------------------------------------------------------------------------------------------------------------
V_FLOOR = 1e-14


def de_conv_logpdf(x, p, e1, e2, v):
    r"""log density of Z + eps, Z ~ DE(p, eta1, eta2), eps ~ N(0, v) (mixture of two exponential-Gaussian convolutions);
    v = 0 gives the DE density."""
    x, p, e1, e2, v = np.broadcast_arrays(*(np.asarray(a, float) for a in (x, p, e1, e2, v)))
    v = np.maximum(v, V_FLOOR)
    s = np.sqrt(v)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = np.log(p) + np.log(e1) + 0.5 * e1 ** 2 * v - e1 * x + log_ndtr((x - e1 * v) / s)
        b = np.log1p(-p) + np.log(e2) + 0.5 * e2 ** 2 * v + e2 * x + log_ndtr((-x - e2 * v) / s)
    return np.logaddexp(a, b)


def de_conv_cdf(x, p, e1, e2, v):
    x, p, e1, e2, v = np.broadcast_arrays(*(np.asarray(a, float) for a in (x, p, e1, e2, v)))
    v = np.maximum(v, V_FLOOR)
    s = np.sqrt(v)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        A = np.exp(0.5 * e1 ** 2 * v - e1 * x + log_ndtr((x - e1 * v) / s))
        B = np.exp(0.5 * e2 ** 2 * v + e2 * x + log_ndtr((-x - e2 * v) / s))
    return np.clip(ndtr(x / s) - p * A + (1 - p) * B, 0.0, 1.0)


def gauss_logpdf(x, var):
    return -0.5 * np.log(2 * np.pi * var) - 0.5 * x ** 2 / var


def gauss_cdf(x, var):
    return ndtr(x / np.sqrt(var))


def t_logpdf(x, var, nu):
    c = np.sqrt(var * (nu - 2.0) / nu)
    return stats.t.logpdf(x / c, nu) - np.log(c)


def t_cdf(x, var, nu):
    c = np.sqrt(var * (nu - 2.0) / nu)
    return stats.t.cdf(x / c, nu)


def laplace_logpdf(x, var):
    b = np.sqrt(var / 2.0)
    return -np.log(2 * b) - np.abs(x) / b


def laplace_cdf(x, var):
    b = np.sqrt(var / 2.0)
    return np.where(x < 0, 0.5 * np.exp(x / b), 1.0 - 0.5 * np.exp(-x / b))


# ----------------------------------------------------------------------------------------------------------------
# Maximum likelihood fits
# ----------------------------------------------------------------------------------------------------------------
P_LO, P_HI = 0.01, 0.99      # admissible sign probability of the DE-with-diffusion MLE
MEAN_JUMP_MAX_RMS = 5.0      # a mean jump of one sign may not exceed 5 x the RMS of the data


def fit_de_conv(x: np.ndarray, v: np.ndarray, start: Sequence[float], kou: bool = True) -> dict:
    """MLE of DE(p, eta1, eta2) from x_i = Z_i + N(0, v_i).  p in [P_LO, P_HI]; each rate between eta_min and
    ETA_CAP, eta_min = max(1 / (MEAN_JUMP_MAX_RMS * RMS(x)), 1 if ``kou`` else 0) (eta1 > 1 is the Kou condition
    for raw log moves); parameters (logit of the rescaled p, log(eta - eta_min)); Nelder-Mead from the closed-form
    start.  Without the bounds the likelihood has a degenerate ridge (p -> 1, eta2 -> 0: a down jump of vanishing
    probability and unbounded size) on samples whose moves the diffusion alone explains."""
    x = np.asarray(x, float)
    v = np.asarray(v, float)
    rms = float(np.sqrt(np.mean(x ** 2)))
    emin = max(1.0 / (MEAN_JUMP_MAX_RMS * rms), 1.0 if kou else 0.0)

    def unpack(th):
        p = P_LO + (P_HI - P_LO) * float(expit(th[0]))
        return p, emin + math.exp(min(th[1], 20.0)), emin + math.exp(min(th[2], 20.0))

    def nll(th):
        p, e1, e2 = unpack(th)
        if e1 > ETA_CAP or e2 > ETA_CAP:
            return 1e12
        ll = de_conv_logpdf(x, p, e1, e2, v)
        return float(-np.sum(ll)) if np.all(np.isfinite(ll)) else 1e12

    p0, e10, e20 = start
    q0 = min(max((p0 - P_LO) / (P_HI - P_LO), 0.02), 0.98)
    th0 = np.array([math.log(q0 / (1 - q0)), math.log(max(e10 - emin, 0.05 * emin + 1e-3)),
                    math.log(max(e20 - emin, 0.05 * emin + 1e-3))])
    res = optimize.minimize(nll, th0, method="Nelder-Mead",
                            options=dict(maxiter=4000, maxfev=8000, xatol=1e-7, fatol=1e-9, adaptive=True))
    p, e1, e2 = unpack(res.x)
    at_bound = bool(p <= P_LO + 1e-3 or p >= P_HI - 1e-3 or min(e1, e2) <= 1.01 * emin
                    or max(e1, e2) >= 0.99 * ETA_CAP)
    return dict(p=p, eta1=e1, eta2=e2, loglik=-float(res.fun), converged=bool(res.success),
                at_cap=bool(max(e1, e2) >= 0.99 * ETA_CAP), at_bound=at_bound, eta_min=emin)


def fit_t_scale(u: np.ndarray) -> dict:
    """MLE of a location-zero Student-t with free scale and degrees of freedom nu in (2, NU_MAX]."""
    u = np.asarray(u, float)

    def unpack(th):
        return 2.0 + min(math.exp(th[0]), NU_MAX - 2.0), math.exp(th[1])

    def nll(th):
        nu, c = unpack(th)
        return float(-np.sum(stats.t.logpdf(u / c, nu) - math.log(c)))

    sd = float(np.sqrt(np.mean(u ** 2)))
    best = None
    for nu0 in (3.0, 5.0, 10.0):
        th0 = np.array([math.log(nu0 - 2.0), math.log(sd * math.sqrt((nu0 - 2) / nu0))])
        r = optimize.minimize(nll, th0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=2000))
        if best is None or r.fun < best.fun:
            best = r
    nu, c = unpack(best.x)
    return dict(nu=nu, scale=c, loglik=-float(best.fun), at_cap=bool(nu >= NU_MAX - 1e-6))


# ----------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------
TD_NS = kd.nyse_trading_days().values.astype("datetime64[ns]")


def tdidx(dates) -> np.ndarray:
    """Index in the NYSE trading-day calendar of the last trading day <= date (sample_events.tdidx)."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).values.astype("datetime64[ns]")
    return np.searchsorted(TD_NS, d, side="right") - 1


def twoexp_J2(iv1, iv2, dte1, dte2, t1, t2) -> np.ndarray:
    """Announcement variance of the two-expiry decomposition (eq. twoexp) with the total implied variances
    w_j = IV_j^2 DTE_j/365, which do not depend on the clock, and the maturities t_j on a chosen clock:
    sigma_J^2 = w1 - (w2 - w1) t1/(t2 - t1).  With t_j = DTE_j/365 it is T1 T2/(T2 - T1) (IV1^2 - IV2^2)."""
    iv1, iv2, dte1, dte2, t1, t2 = (np.asarray(a, float) for a in (iv1, iv2, dte1, dte2, t1, t2))
    w1, w2 = iv1 ** 2 * dte1 / 365.0, iv2 ** 2 * dte2 / 365.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((t2 > t1) & (t1 > 0), w1 - (w2 - w1) * t1 / (t2 - t1), np.nan)


def load_events(log: Log) -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS)
    # the firm's next announcement in the cleaned calendar (every row, matched or not): placebo 2 of the premium
    ev = ev.sort_values(["firm_id", "E"])
    ev["E_next"] = ev.groupby("firm_id")["E"].shift(-1)
    ev = ev[ev["matched"]].sort_index().copy()
    ev["x"] = ev["realized_log_move"]
    ev["vdiff"] = ev["sigma_hv"] ** 2 * ev["diffusion_days"] / 252.0
    ev["z2"] = ev["x"] ** 2 - ev["vdiff"]
    ev["qstart"] = pd.PeriodIndex(ev["quarter"], freq="Q").start_time
    log(f"  events.parquet: {len(ev):,} matched events, {int(ev['x'].notna().sum()):,} with a finite move, "
        f"{int(ev['in_sample'].sum()):,} in the primary sample")
    # the decomposition on the trading clock (post-freeze, exploratory): the same two expirations and implied
    # volatilities, with the maturities counted in NYSE trading days from d_pre over 252 (the convention of
    # T_pre_trading in sample_events.py) instead of DTE/365
    ev["dj_sigma_J2_tr"] = np.nan
    m = ev["dj_available"].to_numpy(bool)
    s = ev.loc[m]
    d0 = pd.to_datetime(s["d_pre"])
    i0 = tdidx(d0)
    t1 = (tdidx(d0 + pd.to_timedelta(s["dj_dte_short"], unit="D")) - i0) / 252.0
    t2 = (tdidx(d0 + pd.to_timedelta(s["dj_dte_long"], unit="D")) - i0) / 252.0
    args = (s["dj_iv_short"], s["dj_iv_long"], s["dj_dte_short"], s["dj_dte_long"])
    ev.loc[m, "dj_sigma_J2_tr"] = twoexp_J2(*args, t1, t2)
    ev.loc[m, "dj_tdays_short"] = t1 * 252.0
    ev.loc[m, "dj_tdays_long"] = t2 * 252.0
    cal = twoexp_J2(*args, s["dj_dte_short"] / 365.0, s["dj_dte_long"] / 365.0)
    CLOCK_CHECK["calendar_recomputed_max_abs_diff"] = float(np.nanmax(np.abs(cal - s["dj_sigma_J2"].to_numpy())))
    CLOCK_CHECK["trading_undefined"] = int(np.isnan(ev.loc[m, "dj_sigma_J2_tr"]).sum())
    log(f"  decomposition recomputed from dj_iv_* and dj_dte_*: calendar clock max |diff| against dj_sigma_J2 "
        f"{CLOCK_CHECK['calendar_recomputed_max_abs_diff']:.1e}; trading clock defined for "
        f"{int(m.sum()) - CLOCK_CHECK['trading_undefined']:,} of {int(m.sum()):,} events")
    # data screen: a primary-sample move larger than SCREEN_U times the RMS of the same firm's other primary-sample
    # moves (firms with >= MIN_FIRM_STD such moves) is flagged as a probable spot error
    s = ev["in_sample"] & ev["x"].notna()
    cnt = ev.loc[s].groupby("firm_id")["x"].transform("size")
    ssq = (ev.loc[s, "x"] ** 2).groupby(ev.loc[s, "firm_id"]).transform("sum")
    loo = np.sqrt((ssq - ev.loc[s, "x"] ** 2) / (cnt - 1))
    ev["u_loo"] = np.nan
    ev.loc[s, "u_loo"] = np.where(cnt >= MIN_FIRM_STD, ev.loc[s, "x"] / loo, np.nan)
    ev["flag_suspect"] = ev["u_loo"].abs() > SCREEN_U
    fl = ev[ev["flag_suspect"]]
    log(f"  data screen (|x| > {SCREEN_U:g} x leave-one-out firm RMS): {len(fl)} flagged: " + "; ".join(
        f"{r.act_symbol} {r.E:%Y-%m-%d} x={r.x:+.3f} (S_pre {r.S_pre:.2f}, S_post {r.S_post:.2f}, u={r.u_loo:+.1f})"
        for r in fl.itertuples()))
    return ev


def prior_sets(ev: pd.DataFrame, targets: pd.DataFrame, log: Log) -> tuple:
    """Prior announcements of each target event: same firm, earlier in (firm, E) order, finite move, d_post <=
    the target's d_pre (the rule of sample_events.py).  Returns the long table of (event_id, prior event_id,
    prior x, prior sigma_hv, prior diffusion days, prior flag of the data screen) and a check of the prior counts
    and moves against events.parquet (n_past, past_moves), which contain every prior move including flagged ones."""
    g = ev[ev["x"].notna()].sort_values(["firm_id", "E"])
    by_firm = {f: (d["E"].to_numpy(), d["d_post"].to_numpy(), d["x"].to_numpy(), d["sigma_hv"].to_numpy(),
                   d["diffusion_days"].to_numpy(), d["event_id"].to_numpy(), d["flag_suspect"].to_numpy(bool))
               for f, d in g.groupby("firm_id", sort=False)}
    rows_e, rows_pid, rows_x, rows_s, rows_dd, rows_fl = [], [], [], [], [], []
    n_bad_count, n_bad_moves = 0, 0
    for t in targets.itertuples(index=False):
        F = by_firm.get(t.firm_id)
        if F is None:
            continue
        E_, dpost, x, s, dd, pid, fl = F
        m = (E_ < np.datetime64(t.E)) & (dpost <= np.datetime64(t.d_pre))
        k = int(m.sum())
        if k != int(t.n_past):
            n_bad_count += 1
        else:
            pm = np.asarray(t.past_moves, float)
            if len(pm) != k or (k and np.max(np.abs(np.sort(pm) - np.sort(x[m]))) > 1e-12):
                n_bad_moves += 1
        rows_e.append(np.full(k, t.event_id))
        rows_pid.append(pid[m])
        rows_x.append(x[m])
        rows_s.append(s[m])
        rows_dd.append(dd[m])
        rows_fl.append(fl[m])
    P = pd.DataFrame({"event_id": np.concatenate(rows_e), "prior_event_id": np.concatenate(rows_pid),
                      "x": np.concatenate(rows_x), "sigma_hv": np.concatenate(rows_s), "dd": np.concatenate(rows_dd),
                      "prior_flag": np.concatenate(rows_fl).astype(bool)})
    chk = dict(targets=int(len(targets)), prior_rows=int(len(P)), count_mismatch=int(n_bad_count),
               move_mismatch=int(n_bad_moves), prior_rows_flagged=int(P["prior_flag"].sum()),
               targets_with_flagged_prior=int(P.loc[P["prior_flag"], "event_id"].nunique()))
    log(f"  prior sets: {len(P):,} prior moves for {len(targets):,} events; mismatches against events.parquet: "
        f"count {n_bad_count}, moves {n_bad_moves}; {chk['prior_rows_flagged']} prior moves flagged by the data "
        f"screen, in the prior sets of {chk['targets_with_flagged_prior']} events")
    return P, chk


def screened_history(P: pd.DataFrame) -> pd.DataFrame:
    """Per event: number and mean square of the prior moves with all prior moves (n_all, s2_all; sqrt(s2_all) is
    events.hist_sigma_J) and without the moves flagged by the data screen (n_scr, s2_scr)."""
    sq = P.assign(x2=P["x"] ** 2)
    a = sq.groupby("event_id").agg(n_all=("x2", "size"), s2_all=("x2", "mean"))
    b = sq[~sq["prior_flag"]].groupby("event_id").agg(n_scr=("x2", "size"), s2_scr=("x2", "mean"))
    H = a.join(b, how="left")
    H["n_scr"] = H["n_scr"].fillna(0).astype(int)
    H["n_dropped"] = H["n_all"] - H["n_scr"]
    return H


# ----------------------------------------------------------------------------------------------------------------
# (b) predictive comparison
# ----------------------------------------------------------------------------------------------------------------
LAWS = [
    # key, label (table), short description (JSON), family
    ("G", "Gaussian", "N(0, s2), s2 = mean of squared prior moves (the DJ-hist variance)", "firm"),
    ("T4", r"Student $t_4$", "location 0, variance s2, 4 degrees of freedom", "firm"),
    ("LAP", "Laplace", "symmetric DE with variance s2", "firm"),
    ("DE", r"$\DE$, sign split", "DE with the firm's sign-split shape rescaled to variance s2", "firm"),
    ("GP", "Gaussian, corrected", "N(0, vc + v), vc = mean prior z2 (diffusion corrected), v = the event's own "
                                  "diffusion variance sigma_hv^2 diffusion_days/252", "firm"),
    ("DEP", r"$\DE$-P (Kou-SEJ-P law)", "DE with the firm's sign-split shape rescaled to variance vc, convolved "
                                        "with N(0, v): the Kou-SEJ-P announcement law", "firm"),
    ("TPOOL", r"$t_{\hat\nu}$, pooled $\nu$", "Student-t with variance s2 and the pooled degree of freedom of the "
                                              "quarter", "pooled"),
    ("DEPOOL", r"$\DE$, pooled shape", "DE with the pooled shape of the quarter rescaled to variance s2", "pooled"),
    ("DEPPOOL", r"$\DE$-P, pooled shape", "DE with the pooled shape rescaled to variance vc, convolved with N(0, v)",
     "pooled"),
    ("QG", "Option-implied Gaussian", "N(0, sigma_J^2 + sigma_bg^2 diffusion_days/252) from the two-expiry "
                                      "decomposition at d_pre (risk-neutral; events with sigma_J^2 > 0)", "q"),
    ("QDE", r"Option-implied $\DE$", "DE with the firm's sign-split shape rescaled to the option-implied "
                                     "sigma_J^2, convolved with the option-implied diffusion", "q"),
]
LAW_KEYS = [k for k, *_ in LAWS]


def pooled_shapes(ev: pd.DataFrame, H: Optional[pd.DataFrame], quarters: Sequence[pd.Timestamp], log: Log,
                  screened: bool = False) -> pd.DataFrame:
    """Pooled shape per calendar quarter from the standardized moves u = x / hist_sigma_J of events (matched,
    finite move, n_past >= 4) that settled (d_post) before the quarter began: the rule of the pricer
    (results_price.py), whose pooled shapes must agree with these.  ``screened``: the sensitivity in which
    sigma_J,hist leaves out the moves flagged by the data screen and flagged moves do not enter the pool."""
    if screened:
        pool = ev[ev["x"].notna() & ~ev["flag_suspect"]][["event_id", "d_post", "x"]].merge(
            H[["n_scr", "s2_scr"]], left_on="event_id", right_index=True, how="inner")
        pool = pool[(pool["n_scr"] >= MIN_PAST) & (pool["s2_scr"] > 0)].copy()
        pool["u"] = pool["x"] / np.sqrt(pool["s2_scr"])
    else:
        pool = ev[ev["x"].notna() & (ev["n_past"] >= MIN_PAST) & (ev["hist_sigma_J"] > 0)][
            ["d_post", "x", "hist_sigma_J"]].copy()
        pool["u"] = pool["x"] / pool["hist_sigma_J"]
    rows = []
    for q in sorted(set(quarters)):
        u = pool.loc[pool["d_post"] < q, "u"].to_numpy()
        r = dict(qstart=q, n_pool=int(len(u)), p=np.nan, mu=np.nan, md=np.nan, nu=np.nan, nu_at_cap=False)
        if len(u) >= POOL_MIN:
            n, p, mu, md = sign_split(u)
            ft = fit_t_scale(u)
            r.update(p=p, mu=mu, md=md, nu=ft["nu"], nu_at_cap=ft["at_cap"], scale_u=ft["scale"])
        rows.append(r)
    S = pd.DataFrame(rows)
    ok = S[S.n_pool >= POOL_MIN]
    if len(ok):
        log(f"  pooled shapes{' (screened sensitivity)' if screened else ''} for {len(ok)}/{len(S)} quarters "
            f"(first usable {ok.qstart.min():%Y-%m-%d}); nu "
            f"{ok.nu.min():.2f}-{ok.nu.max():.2f}, p {ok.p.min():.3f}-{ok.p.max():.3f}, mu/md "
            f"{(ok.mu / ok.md).min():.3f}-{(ok.mu / ok.md).max():.3f}")
    return S


def predictive(ev: pd.DataFrame, P_all: pd.DataFrame, H: pd.DataFrame, log: Log) -> tuple:
    tg = ev[ev["in_sample"] & ev["x"].notna() & (ev["n_past"] >= MIN_PAST) & ~ev["flag_suspect"]].copy()
    P = P_all[P_all["event_id"].isin(set(tg["event_id"]))].copy()
    # moves flagged by the data screen (probable spot errors) are dropped from the prior sets as well; a target
    # left with fewer than MIN_PAST prior moves is not evaluated
    Hd = H.reindex(tg["event_id"].to_numpy())
    drop_chk = dict(targets=int(len(tg)), targets_with_flagged_prior=int((Hd["n_dropped"] > 0).sum()),
                    targets_below_min_after_drop=int(((Hd["n_dropped"] > 0) & (Hd["n_scr"] < MIN_PAST)).sum()),
                    prior_moves_dropped=int(P["prior_flag"].sum()))
    P = P[~P["prior_flag"]].copy()
    log(f"  predictive targets: {len(tg):,}; {drop_chk['targets_with_flagged_prior']} have a flagged move in their "
        f"prior set (dropped from it), of these fewer than {MIN_PAST} prior moves remain for {drop_chk['targets_below_min_after_drop']}")
    # prior sigma_hv missing -> the current event's sigma_hv (information available at d_pre)
    P = P.merge(tg[["event_id", "sigma_hv"]].rename(columns={"sigma_hv": "sig_now"}), on="event_id", how="left")
    P["sig_used"] = P["sigma_hv"].fillna(P["sig_now"])
    P["z2"] = P["x"] ** 2 - P["sig_used"] ** 2 * P["dd"] / 252.0
    est_check = check_pricing_estimator(P, log)
    agg = P.groupby("event_id").agg(n=("x", "size"), s2=("x", lambda a: float(np.mean(np.asarray(a) ** 2))),
                                    vc=("z2", "mean"), mean_abs_prior=("x", lambda a: float(np.mean(np.abs(a)))))
    sp = P.groupby("event_id")["x"].apply(lambda a: sign_split(a.to_numpy())[1:])
    agg["p"] = [t[0] for t in sp.reindex(agg.index)]
    agg["mu"] = [t[1] for t in sp.reindex(agg.index)]
    agg["md"] = [t[2] for t in sp.reindex(agg.index)]
    T = tg.set_index("event_id").join(agg, how="inner")
    T = T[T["n"] >= MIN_PAST].copy()
    T["n_dropped"] = Hd["n_dropped"].reindex(T.index).fillna(0).astype(int).to_numpy()
    drop_chk["targets_vc_nonpositive_after_drop"] = int(((T["n_dropped"] > 0) & ~(T["vc"] > 0)).sum())
    # re-computation check on the events whose prior set has no flagged move: sqrt(s2) = events.hist_sigma_J
    T["hist_check"] = np.where(T["n_dropped"] == 0, np.abs(np.sqrt(T["s2"]) - T["hist_sigma_J"]), np.nan)
    log(f"  sqrt(s2) vs events.hist_sigma_J on the {int((T['n_dropped'] == 0).sum()):,} events without a flagged "
        f"prior move: max abs diff {np.nanmax(T['hist_check']):.2e}; {int((T['n_dropped'] > 0).sum())} evaluated "
        f"events use a screened prior set")
    x = T["x"].to_numpy()
    s2 = T["s2"].to_numpy()
    vc_ = T["vc"].to_numpy()
    v = T["vdiff"].to_numpy()
    p, mu, md = (T[c].to_numpy() for c in ("p", "mu", "md"))
    # firm-history laws
    pR, e1R, e2R = scaled_law_vec(p, mu, md, s2)                 # raw scale
    pP, e1P, e2P = scaled_law_vec(p, mu, md, vc_)                # diffusion-corrected scale (pricing law)
    okP = np.isfinite(e1P) & np.isfinite(v)
    LS, PIT = {}, {}
    LS["G"], PIT["G"] = gauss_logpdf(x, s2), gauss_cdf(x, s2)
    LS["T4"], PIT["T4"] = t_logpdf(x, s2, 4.0), t_cdf(x, s2, 4.0)
    LS["LAP"], PIT["LAP"] = laplace_logpdf(x, s2), laplace_cdf(x, s2)
    LS["DE"], PIT["DE"] = de_conv_logpdf(x, pR, e1R, e2R, 0.0), de_conv_cdf(x, pR, e1R, e2R, 0.0)
    vtot = np.where(okP, vc_ + v, np.nan)
    LS["GP"], PIT["GP"] = gauss_logpdf(x, vtot), gauss_cdf(x, vtot)
    LS["DEP"] = np.where(okP, de_conv_logpdf(x, pP, e1P, e2P, np.nan_to_num(v)), np.nan)
    PIT["DEP"] = np.where(okP, de_conv_cdf(x, pP, e1P, e2P, np.nan_to_num(v)), np.nan)
    # pooled-shape laws
    S = pooled_shapes(ev, H, T["qstart"].unique(), log)
    S_scr = pooled_shapes(ev, H, T["qstart"].unique(), log, screened=True)
    both = S.set_index("qstart")[["p", "mu", "md", "nu"]].join(
        S_scr.set_index("qstart")[["p", "mu", "md", "nu"]], rsuffix="_scr").dropna()
    pool_sens = dict(rule="pooled shapes use events.hist_sigma_J (the pricer's rule); sensitivity: flagged moves "
                          "left out of the pool and of the prior sets that standardize it",
                     quarters=int(len(both)),
                     max_abs_diff_p_mu_md=float(max((both[c] - both[c + "_scr"]).abs().max()
                                                     for c in ("p", "mu", "md"))) if len(both) else None,
                     max_abs_diff_nu=float((both["nu"] - both["nu_scr"]).abs().max()) if len(both) else None)
    log(f"  pooled shapes, screened sensitivity: max |diff| of p, mean up, mean down {pool_sens['max_abs_diff_p_mu_md']:.2e}, "
        f"of nu {pool_sens['max_abs_diff_nu']:.2e}")
    Sq = S.set_index("qstart").reindex(T["qstart"].to_numpy())
    nu = Sq["nu"].to_numpy()
    okQ = np.isfinite(nu)
    nu_safe = np.where(okQ, nu, 5.0)
    LS["TPOOL"] = np.where(okQ, t_logpdf(x, s2, nu_safe), np.nan)
    PIT["TPOOL"] = np.where(okQ, t_cdf(x, s2, nu_safe), np.nan)
    pq, e1q, e2q = scaled_law_vec(Sq["p"].to_numpy(), Sq["mu"].to_numpy(), Sq["md"].to_numpy(), s2)
    LS["DEPOOL"] = np.where(okQ, de_conv_logpdf(x, pq, e1q, e2q, 0.0), np.nan)
    PIT["DEPOOL"] = np.where(okQ, de_conv_cdf(x, pq, e1q, e2q, 0.0), np.nan)
    pqP, e1qP, e2qP = scaled_law_vec(Sq["p"].to_numpy(), Sq["mu"].to_numpy(), Sq["md"].to_numpy(), vc_)
    okQP = okQ & okP & np.isfinite(e1qP)
    LS["DEPPOOL"] = np.where(okQP, de_conv_logpdf(x, pqP, e1qP, e2qP, np.nan_to_num(v)), np.nan)
    PIT["DEPPOOL"] = np.where(okQP, de_conv_cdf(x, pqP, e1qP, e2qP, np.nan_to_num(v)), np.nan)
    # option-implied (risk-neutral) reference laws
    J2 = T["dj_sigma_J2"].to_numpy()
    bg2 = np.clip(T["dj_sigma_bg2"].to_numpy(), 0.0, None)
    vq = bg2 * T["diffusion_days"].to_numpy() / 252.0
    okJ = np.isfinite(J2) & (J2 > 0) & np.isfinite(vq)
    LS["QG"] = np.where(okJ, gauss_logpdf(x, J2 + vq), np.nan)
    PIT["QG"] = np.where(okJ, gauss_cdf(x, J2 + vq), np.nan)
    pJ, e1J, e2J = scaled_law_vec(p, mu, md, np.where(okJ, J2, np.nan))
    okJD = okJ & np.isfinite(e1J)
    LS["QDE"] = np.where(okJD, de_conv_logpdf(x, pJ, e1J, e2J, np.nan_to_num(vq)), np.nan)
    PIT["QDE"] = np.where(okJD, de_conv_cdf(x, pJ, e1J, e2J, np.nan_to_num(vq)), np.nan)

    EL = T[["firm_id", "act_symbol", "E", "d_pre", "d_post", "quarter", "year", "is_dev", "is_holdout", "x", "n",
            "s2", "vc", "vdiff", "mean_abs_prior", "p", "mu", "md", "dj_sigma_J2", "hist_sigma_J"]].copy()
    EL["hist_sigma_J_screened"] = np.sqrt(s2)
    EL["n_dropped_flagged"] = T["n_dropped"].to_numpy()
    EL["eta1R"], EL["eta2R"] = e1R, e2R
    EL["pP"], EL["eta1P"], EL["eta2P"] = pP, e1P, e2P
    EL["EabsZ_P"] = de_abs_mean(pP, e1P, e2P)
    EL["sdZ_P"] = np.sqrt(de_m2(pP, e1P, e2P) - (pP / e1P - (1 - pP) / e2P) ** 2)
    EL["pool_p"], EL["pool_mu"], EL["pool_md"], EL["pool_nu"] = (Sq["p"].to_numpy(), Sq["mu"].to_numpy(),
                                                                  Sq["md"].to_numpy(), nu)
    EL["pJ"], EL["eta1J"], EL["eta2J"] = pJ, e1J, e2J
    EL["EabsZ_J"] = np.where(okJD, de_abs_mean(pJ, e1J, e2J), np.nan)
    for k in LAW_KEYS:
        EL["ls_" + k] = LS[k]
        EL["pit_" + k] = PIT[k]
    EL = EL.reset_index()
    return EL, S, dict(screen_in_prior_sets=drop_chk, estimator_check=est_check, n_targets=int(len(T)),
                       hist_check_max=float(np.nanmax(T["hist_check"])),
                       hist_check_events=int((T["n_dropped"] == 0).sum()), pooled_shape_screen_sensitivity=pool_sens)


def summarize_predictive(EL: pd.DataFrame, log: Log) -> dict:
    """Mean log score, paired difference against the Gaussian law with 90% event-bootstrap intervals, and the
    coverage of the central 90% predictive interval; the firm-history laws are compared on the common set where
    every firm-history law is defined, each pooled or option-implied law on its own subset."""
    firm_keys = [k for k, _, _, fam in LAWS if fam == "firm"]
    base_ok = np.all(np.isfinite(EL[["ls_" + k for k in firm_keys]].to_numpy()), axis=1)
    out = {"laws": {k: dict(label=l, description=d, family=f) for k, l, d, f in LAWS}, "samples": {},
           "common_rule": "firm-history laws: events where every firm-history law is defined (at least 4 prior "
                          "moves after the moves flagged by the data screen are dropped from the prior sets, "
                          "diffusion-corrected prior second moment > 0, sigma_hv at d_pre available); pooled laws: "
                          "the common set intersected with quarters that have a pooled shape; option-implied laws: "
                          "the common set intersected with sigma_J^2 > 0"}
    for smp in SAMPLES:
        m0 = base_ok & in_sample_mask(EL, smp)
        res = {}
        for k, lab, desc, fam in LAWS:
            m = m0 & np.isfinite(EL["ls_" + k].to_numpy())
            d = EL.loc[m].sort_values("event_id")
            n = len(d)
            if n < 30:
                res[k] = dict(n=n)
                continue
            W = boot_weights(n)
            s = d["ls_" + k].to_numpy()
            dif = s - d["ls_G"].to_numpy()
            bs = (W @ dif) / n
            pit = d["pit_" + k].to_numpy()
            r = dict(n=n, mean_ls=float(s.mean()), mean_ls_gauss=float(d["ls_G"].mean()),
                     diff_vs_gauss=float(dif.mean()), lo=float(np.percentile(bs, 5)), hi=float(np.percentile(bs, 95)),
                     cov90=float(np.mean((pit >= 0.05) & (pit <= 0.95))),
                     tail_lo5=float(np.mean(pit < 0.05)), tail_hi5=float(np.mean(pit > 0.95)),
                     share_better_than_gauss=float(np.mean(dif > 0)), median_diff_vs_gauss=float(np.median(dif)),
                     n_screened_prior=int((d["n_dropped_flagged"] > 0).sum()),
                     p01_diff_vs_gauss=float(np.percentile(dif, 1)), min_ls=float(s.min()))
            if k in ("DEP", "DEPPOOL"):
                dg = s - d["ls_GP"].to_numpy()
                bg = (W @ dg) / n
                r["diff_vs_gauss_corrected"] = dict(mean=float(dg.mean()), lo=float(np.percentile(bg, 5)),
                                                    hi=float(np.percentile(bg, 95)))
            if k == "DEPPOOL":
                dd_ = s - d["ls_DEP"].to_numpy()
                bd = (W @ dd_) / n
                r["diff_vs_DEP"] = dict(mean=float(dd_.mean()), lo=float(np.percentile(bd, 5)),
                                        hi=float(np.percentile(bd, 95)))
            if k in ("QG", "QDE"):
                dq = s - d["ls_GP"].to_numpy()
                bq = (W @ dq) / n
                r["diff_vs_gauss_corrected"] = dict(mean=float(dq.mean()), lo=float(np.percentile(bq, 5)),
                                                    hi=float(np.percentile(bq, 95)))
                # the option-implied law against the best firm-history law of the table, on the same events
                dt4 = s - d["ls_T4"].to_numpy()
                bt4 = (W @ dt4) / n
                r["diff_vs_T4"] = dict(mean=float(dt4.mean()), lo=float(np.percentile(bt4, 5)),
                                       hi=float(np.percentile(bt4, 95)))
            if k == "DE":
                # influence of near-degenerate sign-split fits (one tiny prior move on one side -> a huge rate)
                e1r, e2r = d["eta1R"].to_numpy(), d["eta2R"].to_numpy()
                rate = np.fmax(e1r, e2r)
                big = rate > DEGEN_RATE
                n_side = np.where(e1r >= e2r, d["p"].to_numpy() * d["n"].to_numpy(),
                                  (1 - d["p"].to_numpy()) * d["n"].to_numpy())
                j = int(np.argmin(dif))
                r["degenerate"] = dict(
                    rate_threshold=DEGEN_RATE, n_rate_above=int(big.sum()), max_rate=float(np.nanmax(rate)),
                    n_rate_above_single_move_side=int(np.sum(big & (np.rint(n_side) == 1))),
                    prior_moves_on_side_of_big=[int(v) for v in np.rint(n_side[big])],
                    worst_diff=float(dif[j]), worst_symbol=str(d["act_symbol"].iloc[j]),
                    worst_E=str(pd.Timestamp(d["E"].iloc[j]).date()), worst_rate=float(rate[j]),
                    worst_contribution_to_mean=float(dif[j] / n),
                    mean_diff_without_big=float(dif[~big].mean()) if (~big).any() else None,
                    mean_ls_without_big=float(s[~big].mean()) if (~big).any() else None,
                    mean_ls_gauss_without_big=float(d["ls_G"].to_numpy()[~big].mean()) if (~big).any() else None,
                    mean_diff_without_worst=float(np.delete(dif, j).mean()))
            res[k] = r
        out["samples"][smp] = res
        log(f"  predictive [{smp}] n={res['G'].get('n')}: " + "; ".join(
            f"{k} {res[k]['mean_ls']:.3f} ({res[k]['diff_vs_gauss']:+.3f} [{res[k]['lo']:+.3f},{res[k]['hi']:+.3f}],"
            f" cov {100 * res[k]['cov90']:.1f}%)" for k in LAW_KEYS if res[k].get("mean_ls") is not None))
    return out


# ----------------------------------------------------------------------------------------------------------------
# (c) earnings variance premium
# ----------------------------------------------------------------------------------------------------------------
PREMIUM_DEF = ("ratio = mean(dj_sigma_J2) / mean(z2) over primary-sample events with dj_available and a finite z2 = "
               "realized_log_move^2 - sigma_hv^2 diffusion_days/252 (pooled means, nothing floored per event; "
               "negative dj_sigma_J2 kept); 90% interval from 1,000 event-bootstrap draws: events ordered by "
               "event_id, weights numpy.random.default_rng(20261014).multinomial(n, [1/n]*n, size=1000), "
               "ratio_b = (w_b . dj_sigma_J2)/(w_b . z2), 5th and 95th percentiles; every subsample is "
               "bootstrapped on its own with the same seed")


def premium_ratio(d: pd.DataFrame, num_col: str = "dj_sigma_J2") -> Optional[dict]:
    d = d[np.isfinite(d[num_col].to_numpy(float))].sort_values("event_id")
    n = len(d)
    if n < 30:
        return None
    num = d[num_col].to_numpy(float)
    den = d["z2"].to_numpy()
    W = boot_weights(n)
    b = (W @ num) / (W @ den)
    pt = float(num.mean() / den.mean())
    return dict(n=int(n), ratio=pt, lo=float(np.percentile(b, 5)), hi=float(np.percentile(b, 95)),
                mean_J2=float(num.mean()), mean_z2=float(den.mean()), mean_x2=float((d["x"] ** 2).mean()),
                sd_ratio=float(math.sqrt(pt)) if pt > 0 else None, share_J2_negative=float(np.mean(num < 0)),
                share_J2_positive=float(np.mean(num > 0)))


def week_of(E) -> pd.Series:
    """Monday of the calendar week of the announcement date (the cluster of the pre-registered tests)."""
    E = pd.to_datetime(pd.Series(E))
    return (E - pd.to_timedelta(E.dt.weekday, unit="D")).dt.normalize()


def premium_ratio_weeks(d: pd.DataFrame, num_col: str = "dj_sigma_J2") -> Optional[dict]:
    """The ratio with a 90% interval from 1,000 bootstrap draws of announcement weeks: the weeks (sorted) receive
    multinomial weights numpy.random.default_rng(20261014).multinomial(G, [1/G]*G), and every event the weight of
    its week."""
    d = d[np.isfinite(d[num_col].to_numpy(float))].sort_values("event_id")
    if len(d) < 30:
        return None
    codes, uniq = pd.factorize(week_of(d["E"]).to_numpy(), sort=True)
    G = len(uniq)
    W = np.random.default_rng(SEED_BOOT).multinomial(G, np.full(G, 1.0 / G), size=NBOOT).astype(float)[:, codes]
    num, den = d[num_col].to_numpy(float), d["z2"].to_numpy()
    b = (W @ num) / (W @ den)
    return dict(n=int(len(d)), n_weeks=int(G), ratio=float(num.mean() / den.mean()),
                lo=float(np.percentile(b, 5)), hi=float(np.percentile(b, 95)))


def vix_high_minus_low(d: pd.DataFrame, num_col: str = "dj_sigma_J2") -> Optional[dict]:
    """Ratio in the top VIX tercile minus the ratio in the bottom one, with a joint event bootstrap over the sample
    (the construction of results_analysis.premium_block)."""
    d = d[np.isfinite(d[num_col].to_numpy(float))].sort_values("event_id")
    if len(d) < 30:
        return None
    W = boot_weights(len(d))
    num, den, tv = d[num_col].to_numpy(float), d["z2"].to_numpy(), d["tercile_vix"].to_numpy(float)
    r, b = {}, {}
    for t in (1, 3):
        mk = (tv == t).astype(float)
        r[t] = num[mk > 0].mean() / den[mk > 0].mean()
        b[t] = (W @ (num * mk)) / (W @ (den * mk))
    bd = b[3] - b[1]
    return dict(n=int(len(d)), ratio=float(r[3] - r[1]), lo=float(np.percentile(bd, 5)),
                hi=float(np.percentile(bd, 95)))


CLOCK_DEF = ("post-freeze, exploratory: sigma_J^2 of eq. twoexp from the same two expirations and implied volatilities "
             "with the maturities counted in NYSE trading days from d_pre over 252 (the convention of T_pre_trading in "
             "sample_events.py) instead of DTE/365; total variances IV^2 DTE/365 unchanged; the denominator z2 is the "
             "same (its diffusion term is on the trading clock already)")
WEEKS_DEF = ("post-freeze, exploratory: 90% interval of a ratio of pooled means from 1,000 bootstrap draws of "
             "announcement weeks (Monday-dated calendar week of E, the clusters of the pre-registered tests): the "
             "sorted weeks receive multinomial weights numpy.random.default_rng(20261014).multinomial(G, [1/G]*G, "
             "size=1000), every event the weight of its week, events ordered by event_id; 5th and 95th percentiles")
PLACEBO_DEF = (
    "post-freeze, exploratory: eq. twoexp applied to pairs of expirations that contain no announcement, divided by "
    "mean(z2) of the same events (both means pooled, nothing floored); ATM IVs from data/derived/atm_iv.parquet with "
    f"{IV_LO:g} < IV < {IV_HI:g} (the filter of the decomposition); placebo 1 ('post'): the event's own two "
    "expirations at d_post, when the announcement is in the past (dte at d_post >= 1); placebo 2 ('bg'): at the first "
    f"option snapshot at least {PLACEBO_LAG_TD} NYSE trading days after d_post, among the expirations of the ticker "
    "that expire before the firm's next announcement date (E_next of the cleaned calendar) with dte >= 1, the one "
    f"closest in calendar days to dj_dte_short and, among the longer ones, the one closest to dj_dte_long, each "
    f"within {PLACEBO_TOL_DAYS} calendar days (ties: the shorter); both on the calendar clock (DTE/365) and on the "
    "trading clock (NYSE trading days from the snapshot over 252), with total variances IV^2 DTE/365")


def placebo_decompositions(d0: pd.DataFrame, log: Log) -> pd.DataFrame:
    """Post-freeze, exploratory.  The two-expiry decomposition where the pair of expirations contains no
    announcement (PLACEBO_DEF).  Returns, per event of d0, the placebo variances on both clocks."""
    syms = set(d0["act_symbol"])
    iv = pd.read_parquet(ATM_IV, columns=["effective_date", "act_symbol", "expiration", "dte", "atm_iv"])
    iv = iv[iv["act_symbol"].isin(syms) & (iv["atm_iv"] > IV_LO) & (iv["atm_iv"] < IV_HI)].copy()
    iv["effective_date"] = pd.to_datetime(iv["effective_date"]).astype("datetime64[ns]")
    iv["expiration"] = pd.to_datetime(iv["expiration"]).astype("datetime64[ns]")
    n_dup = int(iv.duplicated(["effective_date", "act_symbol", "expiration"]).sum())
    iv = iv.drop_duplicates(["effective_date", "act_symbol", "expiration"])
    if n_dup:
        log(f"  atm_iv.parquet: {n_dup} duplicate (date, ticker, expiration) rows dropped")
    out = pd.DataFrame(index=pd.Index(d0["event_id"].to_numpy(), name="event_id"))
    # placebo 1: the same expirations at d_post
    p = d0[["event_id", "act_symbol", "d_pre", "d_post", "dj_dte_short", "dj_dte_long"]].copy()
    p["d_post"] = pd.to_datetime(p["d_post"]).astype("datetime64[ns]")
    dpre = pd.to_datetime(p["d_pre"]).astype("datetime64[ns]")
    p["exp1"] = dpre + pd.to_timedelta(p["dj_dte_short"], unit="D")
    p["exp2"] = dpre + pd.to_timedelta(p["dj_dte_long"], unit="D")
    for j in (1, 2):
        p = p.merge(iv.rename(columns={"effective_date": "d_post", "expiration": f"exp{j}", "atm_iv": f"iv{j}",
                                       "dte": f"dte{j}"}), on=["d_post", "act_symbol", f"exp{j}"], how="left")
    ok = p["iv1"].notna() & p["iv2"].notna() & (p["dte1"] >= 1)
    p = p[ok].copy()
    j0 = tdidx(p["d_post"])
    a = (p["iv1"], p["iv2"], p["dte1"], p["dte2"])
    p["plac_post_cal"] = twoexp_J2(*a, p["dte1"] / 365.0, p["dte2"] / 365.0)
    p["plac_post_tr"] = twoexp_J2(*a, (tdidx(p["exp1"]) - j0) / 252.0, (tdidx(p["exp2"]) - j0) / 252.0)
    out = out.join(p.set_index("event_id")[["plac_post_cal", "plac_post_tr"]])
    # placebo 2: a matched pair before the next announcement, PLACEBO_LAG_TD trading days after d_post
    dates = np.sort(iv["effective_date"].unique())
    didx = tdidx(dates)
    q = d0[["event_id", "act_symbol", "d_post", "E_next", "dj_dte_short", "dj_dte_long"]].copy()
    k = np.searchsorted(didx, tdidx(q["d_post"]) + PLACEBO_LAG_TD, side="left")
    okk = k < len(dates)
    q["snap"] = pd.NaT
    q.loc[okk, "snap"] = dates[k[okk]]
    q["snap"] = pd.to_datetime(q["snap"]).astype("datetime64[ns]")
    q["E_next"] = pd.to_datetime(q["E_next"]).astype("datetime64[ns]")
    q = q.dropna(subset=["snap", "E_next"])
    c = q.merge(iv.rename(columns={"effective_date": "snap"}), on=["snap", "act_symbol"], how="inner")
    c = c[(c["expiration"] < c["E_next"]) & (c["dte"] >= 1)].copy()
    c["e1"] = (c["dte"] - c["dj_dte_short"]).abs()
    leg1 = (c[c["e1"] <= PLACEBO_TOL_DAYS].sort_values(["event_id", "e1", "dte"]).groupby("event_id")
            [["snap", "expiration", "dte", "atm_iv"]].first().rename(columns={"expiration": "exp1", "dte": "dte1",
                                                                              "atm_iv": "iv1"}))
    c = c.merge(leg1[["dte1"]], left_on="event_id", right_index=True, how="inner")
    c = c[c["dte"] > c["dte1"]].copy()
    c["e2"] = (c["dte"] - c["dj_dte_long"]).abs()
    leg2 = (c[c["e2"] <= PLACEBO_TOL_DAYS].sort_values(["event_id", "e2", "dte"]).groupby("event_id")
            [["expiration", "dte", "atm_iv"]].first().rename(columns={"expiration": "exp2", "dte": "dte2",
                                                                      "atm_iv": "iv2"}))
    g = leg1.join(leg2, how="inner")
    s0 = tdidx(g["snap"])
    a = (g["iv1"], g["iv2"], g["dte1"], g["dte2"])
    g["plac_bg_cal"] = twoexp_J2(*a, g["dte1"] / 365.0, g["dte2"] / 365.0)
    g["plac_bg_tr"] = twoexp_J2(*a, (tdidx(g["exp1"]) - s0) / 252.0, (tdidx(g["exp2"]) - s0) / 252.0)
    g["plac_bg_lag_td"] = s0 - tdidx(q.set_index("event_id").loc[g.index, "d_post"])
    out = out.join(g[["plac_bg_cal", "plac_bg_tr", "plac_bg_lag_td"]])
    log(f"  placebo 1 (same pair at d_post): {int(out['plac_post_cal'].notna().sum()):,} of {len(out):,} events; "
        f"placebo 2 (matched pair {PLACEBO_LAG_TD} trading days later, before the next announcement): "
        f"{int(out['plac_bg_cal'].notna().sum()):,} (snapshot lag median "
        f"{np.nanmedian(out['plac_bg_lag_td']):.0f}, max {np.nanmax(out['plac_bg_lag_td']):.0f} trading days)")
    return out.reset_index()


def premium(ev: pd.DataFrame, EL: pd.DataFrame, H: pd.DataFrame, log: Log) -> dict:
    base = ev[ev["in_sample"] & ev["dj_available"]]
    d0 = base[base["z2"].notna()].copy()
    out = {"definition": PREMIUM_DEF, "n_in_sample_dj_available": int(len(base)),
           "n_dropped_z2_missing": int(base["z2"].isna().sum()), "overall": {}, "by_vix": {}, "by_past_move": {},
           "by_price": {}, "by_year": {}}
    for smp in SAMPLES:
        out["overall"][smp] = premium_ratio(d0[in_sample_mask(d0, smp)])
        for col, key in (("tercile_vix", "by_vix"), ("tercile_past_move", "by_past_move"),
                         ("tercile_price", "by_price")):
            out[key].setdefault(smp, {})
            for t in (1, 2, 3):
                dd = d0[in_sample_mask(d0, smp) & (d0[col] == t)]
                out[key][smp][str(t)] = premium_ratio(dd)
    for y in sorted(d0["year"].unique()):
        out["by_year"][str(int(y))] = premium_ratio(d0[d0["year"] == y])
    # post-freeze, exploratory: the clock of the decomposition, announcement-week clusters and two placebos
    gap_cal = (d0["dj_dte_long"] - d0["dj_dte_short"]).to_numpy(float)
    gap_tr = (d0["dj_tdays_long"] - d0["dj_tdays_short"]).to_numpy(float)
    ck = {"definition": CLOCK_DEF, "week_clusters_definition": WEEKS_DEF, "check": dict(CLOCK_CHECK), "overall": {}, "by_vix": {}, "week_clusters": {"calendar": {}, "trading": {}},
          "vix_high_minus_low": {"calendar": {}, "trading": {}},
          "share_trading_below_calendar": float(np.mean(d0["dj_sigma_J2_tr"] < d0["dj_sigma_J2"])),
          "share_ratio_T1_over_gap_trading_above_calendar": float(np.mean(
              d0["dj_tdays_short"] / (d0["dj_tdays_long"] - d0["dj_tdays_short"])
              > d0["dj_dte_short"] / (d0["dj_dte_long"] - d0["dj_dte_short"]))),
          "median_gap_calendar_days": float(np.median(gap_cal)), "median_gap_trading_days": float(np.median(gap_tr)),
          "share_diffusion_days": {str(int(k)): float(v) for k, v in
                                   d0["diffusion_days"].value_counts(normalize=True).sort_index().items()}}
    for smp in SAMPLES:
        dd = d0[in_sample_mask(d0, smp)]
        ck["overall"][smp] = premium_ratio(dd, "dj_sigma_J2_tr")
        ck["by_vix"][smp] = {str(t): premium_ratio(dd[dd["tercile_vix"] == t], "dj_sigma_J2_tr") for t in (1, 2, 3)}
        for clk, col in (("calendar", "dj_sigma_J2"), ("trading", "dj_sigma_J2_tr")):
            ck["week_clusters"][clk][smp] = premium_ratio_weeks(dd, col)
            ck["vix_high_minus_low"][clk][smp] = vix_high_minus_low(dd, col)
    out["clock"] = ck
    PL = placebo_decompositions(d0, log)
    dp = d0.merge(PL, on="event_id", how="left")
    pl = {"definition": PLACEBO_DEF, "post": {}, "bg": {}}
    for key in ("post", "bg"):
        blk = {"n_events": {}, "calendar": {}, "trading": {}, "R_same_events": {"calendar": {}, "trading": {}},
               "by_vix": {"calendar": {}, "trading": {}}, "vix_high_minus_low": {"calendar": {}, "trading": {}}}
        for smp in SAMPLES:
            dd = dp[in_sample_mask(dp, smp) & dp[f"plac_{key}_cal"].notna().to_numpy()]
            blk["n_events"][smp] = int(len(dd))
            for clk, col, rcol in (("calendar", f"plac_{key}_cal", "dj_sigma_J2"),
                                   ("trading", f"plac_{key}_tr", "dj_sigma_J2_tr")):
                blk[clk][smp] = premium_ratio(dd, col)
                blk["R_same_events"][clk][smp] = premium_ratio(dd[dd[col].notna()], rcol)
                blk["by_vix"][clk][smp] = {str(t): premium_ratio(dd[dd["tercile_vix"] == t], col) for t in (1, 2, 3)}
                blk["vix_high_minus_low"][clk][smp] = vix_high_minus_low(dd, col)
        pl[key] = blk
    if PL["plac_bg_lag_td"].notna().any():
        pl["bg"]["snapshot_lag_trading_days"] = dict(median=float(np.nanmedian(PL["plac_bg_lag_td"])),
                                                     max=float(np.nanmax(PL["plac_bg_lag_td"])))
    out["placebo"] = pl
    PREM_EV[0] = dp[["event_id", "act_symbol", "E", "is_dev", "is_holdout", "tercile_vix", "dj_sigma_J2",
                     "dj_sigma_J2_tr", "z2", "dj_dte_short", "dj_dte_long", "dj_tdays_short", "dj_tdays_long",
                     "plac_post_cal", "plac_post_tr", "plac_bg_cal", "plac_bg_tr"]].sort_values("event_id")
    log("  trading clock: " + "; ".join(f"{s} {fci(ck['overall'][s], 3)}" for s in SAMPLES)
        + f"; trading below calendar for {100 * ck['share_trading_below_calendar']:.1f}% of events; median gap "
        f"{ck['median_gap_calendar_days']:.0f} calendar / {ck['median_gap_trading_days']:.0f} trading days")
    log("  week clusters: " + "; ".join(f"{clk} {s} [{v[s]['lo']:.3f}, {v[s]['hi']:.3f}] ({v[s]['n_weeks']} weeks)"
                                        for clk, v in ck["week_clusters"].items() for s in SAMPLES))
    for key in ("post", "bg"):
        log(f"  placebo {key}: " + "; ".join(
            f"{s} cal {fci(pl[key]['calendar'][s], 3)} tr {fci(pl[key]['trading'][s], 3)} positive "
            f"{100 * pl[key]['calendar'][s]['share_J2_positive']:.1f}% (n={pl[key]['n_events'][s]:,})"
            for s in SAMPLES if pl[key]["calendar"][s]))
    # sensitivity: without the moves flagged by the data screen
    out["screen"] = {"rule": f"|x| > {SCREEN_U:g} x RMS of the firm's other primary-sample moves (firms with >= "
                             f"{MIN_FIRM_STD} moves)",
                     "flagged": [dict(event_id=int(r.event_id), symbol=r.act_symbol, E=str(r.E.date()), x=float(r.x),
                                      S_pre=float(r.S_pre), S_post=float(r.S_post), u_loo=float(r.u_loo),
                                      in_premium_sample=bool(r.event_id in set(d0["event_id"])))
                                 for r in ev[ev["flag_suspect"]].itertuples()],
                     "screened": {smp: premium_ratio(d0[in_sample_mask(d0, smp) & ~d0["flag_suspect"].to_numpy()])
                                  for smp in SAMPLES},
                     "screened_by_vix": {smp: {str(t): premium_ratio(d0[in_sample_mask(d0, smp)
                                                                       & ~d0["flag_suspect"].to_numpy()
                                                                       & (d0["tercile_vix"] == t).to_numpy()])
                                               for t in (1, 2, 3)} for smp in SAMPLES},
                     "screened_by_year": {str(int(y)): premium_ratio(d0[(d0["year"] == y).to_numpy()
                                                                        & ~d0["flag_suspect"].to_numpy()])
                                          for y in sorted(d0["year"].unique())}}
    # sensitivity: the alternative reading in which the two means are taken over their own non-missing events
    alt = {}
    for smp in SAMPLES:
        b = base[in_sample_mask(base, smp)]
        alt[smp] = float(b["dj_sigma_J2"].mean() / b["z2"].mean())
    out["alternative_separate_means"] = alt
    # historical variance on the same events (n_past >= 4): shared definition (events.hist_sigma_J, every prior
    # move) and, as a sensitivity, without the moves flagged by the data screen (as target and in the prior sets)
    def hist_block(hh: pd.DataFrame, H2: np.ndarray) -> dict:
        n = len(hh)
        W = boot_weights(n)
        J2, z2 = (hh[c].to_numpy() for c in ("dj_sigma_J2", "z2"))
        r1, r2 = (W @ J2) / (W @ H2), (W @ H2) / (W @ z2)
        return dict(
            n=int(n), implied_over_hist=dict(ratio=float(J2.mean() / H2.mean()), lo=float(np.percentile(r1, 5)),
                                             hi=float(np.percentile(r1, 95))),
            hist_over_realized=dict(ratio=float(H2.mean() / z2.mean()), lo=float(np.percentile(r2, 5)),
                                    hi=float(np.percentile(r2, 95))),
            implied_over_realized=premium_ratio(hh))

    h = d0[d0["n_past"] >= MIN_PAST]
    hs = h[~h["flag_suspect"]].merge(H[["n_scr", "s2_scr", "n_dropped"]], left_on="event_id", right_index=True,
                                     how="left")
    hs = hs[hs["n_scr"] >= MIN_PAST]
    out["historical"], out["historical_screened"] = {}, {}
    for smp in SAMPLES:
        hh = h[in_sample_mask(h, smp)].sort_values("event_id")
        out["historical"][smp] = hist_block(hh, hh["hist_sigma_J"].to_numpy() ** 2)
        hh = hs[in_sample_mask(hs, smp)].sort_values("event_id")
        out["historical_screened"][smp] = dict(**hist_block(hh, hh["s2_scr"].to_numpy()),
                                               n_with_screened_prior_set=int((hh["n_dropped"] > 0).sum()))
    out["historical_screened"]["rule"] = ("events with n_past >= 4, without the flagged events, sigma_J,hist^2 = mean "
                                          "squared prior move without the flagged moves, at least 4 prior moves left")
    out["historical_screened"]["n_flagged_events_in_shared_panel"] = int(h["flag_suspect"].sum())
    aff = h[h["event_id"].isin(H.index[H["n_dropped"] > 0])]
    out["historical_screened"]["n_events_with_flagged_prior_in_shared_panel"] = int(len(aff))
    out["historical_screened"]["n_events_with_flagged_prior_by_sample"] = {
        smp: int(in_sample_mask(aff, smp).sum()) for smp in SAMPLES}
    out["historical_screened"]["n_affected_below_min_after_screen"] = int(
        (H.reindex(aff["event_id"])["n_scr"] < MIN_PAST).sum())
    if len(aff):
        hs_aff = np.sqrt(H.loc[aff["event_id"], "s2_scr"].to_numpy())
        out["historical_screened"]["affected_hist_sigma_J_range"] = [float(aff["hist_sigma_J"].min()),
                                                                     float(aff["hist_sigma_J"].max())]
        out["historical_screened"]["affected_hist_sigma_J_screened_range"] = [float(np.nanmin(hs_aff)),
                                                                              float(np.nanmax(hs_aff))]
    # expected absolute moves (medians), on events where every measure is defined
    A = EL.merge(ev[["event_id", "dj_available", "straddle_implied_move", "dj_sigma_J", "z2", "in_sample",
                     "past_abs_move_mean"]], on="event_id", how="left", suffixes=("", "_ev"))
    A = A[A["dj_available"] & A["z2"].notna() & np.isfinite(A["EabsZ_P"]) & A["straddle_implied_move"].notna()]
    A = A.assign(EabsZ_Qgauss=A["dj_sigma_J"] * math.sqrt(2 / math.pi),
                 EabsZ_Pgauss=np.sqrt(np.clip(A["vc"], 0, None)) * math.sqrt(2 / math.pi),
                 absx=A["x"].abs())
    out["abs_moves"] = {}
    for smp in SAMPLES:
        a = A[in_sample_mask(A, smp)]
        q = lambda c: float(np.nanmedian(a[c].to_numpy())) if len(a) else None  # noqa: E731
        rat = (a["EabsZ_Qgauss"] / a["mean_abs_prior"]).to_numpy()
        out["abs_moves"][smp] = dict(
            n=int(len(a)), realized_abs=q("absx"), straddle_implied=q("straddle_implied_move"),
            implied_gauss=q("EabsZ_Qgauss"), implied_de=q("EabsZ_J") if a["EabsZ_J"].notna().any() else None,
            hist_mean_abs=q("mean_abs_prior"), hist_de_P=q("EabsZ_P"), hist_gauss_corrected=q("EabsZ_Pgauss"),
            median_ratio_implied_over_hist=float(np.nanmedian(rat)),
            share_implied_above_hist=float(np.nanmean(rat > 1)),
            mean_realized_abs=float(a["absx"].mean()), mean_implied_gauss=float(a["EabsZ_Qgauss"].mean()),
            mean_hist_mean_abs=float(a["mean_abs_prior"].mean()))
    o = out["overall"]
    log("  premium ratio: " + "; ".join(f"{s} {fci(o[s], 3)} (n={o[s]['n']})" for s in SAMPLES))
    log("  by VIX tercile (all): " + "; ".join(f"T{t} {fci(out['by_vix']['all'][str(t)], 3)}" for t in (1, 2, 3)))
    log("  by year: " + "; ".join(f"{y} {fci(v, 3)}" for y, v in out["by_year"].items()))
    log(f"  alternative (separate means): " + ", ".join(f"{k} {v:.4f}" for k, v in alt.items()))
    for key in ("historical", "historical_screened"):
        log(f"  panel F {key}: " + "; ".join(
            f"{s} n={out[key][s]['n']} impl/hist {fci(out[key][s]['implied_over_hist'], 3)} hist/real "
            f"{fci(out[key][s]['hist_over_realized'], 3)}" for s in SAMPLES))
    return out


# ----------------------------------------------------------------------------------------------------------------
# (a, d) firm laws and the pooled distribution
# ----------------------------------------------------------------------------------------------------------------
def firm_laws(ev: pd.DataFrame, log: Log) -> pd.DataFrame:
    S = ev[ev["in_sample"] & ev["x"].notna() & ~ev["flag_suspect"]].copy()
    rows = []
    for smp in SAMPLES:
        d = S[in_sample_mask(S, smp)]
        thr_mle = MIN_FIRM_MLE_DEV if smp == "dev" else MIN_FIRM_MLE
        for f, g in d.groupby("firm_id"):
            n = len(g)
            if n < MIN_FIRM:
                continue
            x = g["x"].to_numpy()
            sig = g["sigma_hv"].to_numpy()
            # descriptive full-sample law: a missing sigma_hv takes the median sigma_hv of the firm's events in the
            # same sample (FILL_RULES["firm"]); the pooled panel uses only moves with sigma_hv, the predictive part the
            # current event's sigma_hv
            n_fill = int((~np.isfinite(sig)).sum())
            sig = np.where(np.isfinite(sig), sig, np.nanmedian(sig) if np.isfinite(sig).any() else 0.0)
            vdf = sig ** 2 * g["diffusion_days"].to_numpy() / 252.0
            z2 = x ** 2 - vdf
            _, p, mu, md = sign_split(x)
            var_c = float(np.mean(z2))
            pc, e1c, e2c = (float(a) for a in scaled_law_vec(p, mu, md, var_c))
            X = x[None, :]
            cf = em.de_closed_form(X)
            r = dict(firm_id=f, sample=smp, n=n, n_up=int(np.sum(x > 0)), n_sigma_filled=n_fill, p=p, mu=mu, md=md,
                     mean_abs=float(np.mean(np.abs(x))), rms=float(np.sqrt(np.mean(x ** 2))), var_c=var_c,
                     sJ_c=float(np.sqrt(var_c)) if var_c > 0 else np.nan,
                     diff_share=float(np.mean(vdf) / np.mean(x ** 2)), p_cf=pc, eta1_cf=e1c, eta2_cf=e2c,
                     EabsZ_cf=float(de_abs_mean(pc, e1c, e2c)) if np.isfinite(e1c) else np.nan,
                     eta1_raw=float(cf["eta1"][0]), eta2_raw=float(cf["eta2"][0]),
                     ll_de_raw=float(cf["loglik"][0]), ll_gauss=float(em.gaussian_loglik(X)[0]),
                     ll_t4=float(em.student_t4_loglik(X)[0]),
                     sJ_Q_median=float(np.nanmedian(g["dj_sigma_J"])) if g["dj_available"].any() else np.nan,
                     straddle_median=float(np.nanmedian(g["straddle_implied_move"])),
                     spread_median=float(np.nanmedian(g["spread_pre_median"])),
                     price_median=float(np.nanmedian(g["S_pre"])), act_symbol_last=str(g["act_symbol"].iloc[-1]))
            both = r["n_up"] > 0 and r["n_up"] < n
            if both:
                aic = np.array([2 * 3 - 2 * r["ll_de_raw"], 2 * 2 - 2 * r["ll_gauss"], 2 * 2 - 2 * r["ll_t4"]])
                r["aic_pick"] = ["DE", "Gaussian", "t4"][int(np.argmin(aic))]
            else:
                r["aic_pick"] = None
            # the firm's own premium ratio, on the events of the shared definition (z2 with the event's sigma_hv)
            mq = g["dj_available"].to_numpy(bool) & g["z2"].notna().to_numpy()
            r["n_premium"] = int(mq.sum())
            r["premium_ratio"] = (float(g["dj_sigma_J2"].to_numpy()[mq].mean() / g["z2"].to_numpy()[mq].mean())
                                  if mq.sum() >= 8 else np.nan)
            if n >= thr_mle and both:
                st = (pc, e1c, e2c) if np.isfinite(e1c) else (p, 1 / mu, 1 / md)
                ml = fit_de_conv(x, vdf, st)
                r.update(p_ml=ml["p"], eta1_ml=ml["eta1"], eta2_ml=ml["eta2"], ll_de_conv=ml["loglik"],
                         ml_converged=ml["converged"], ml_at_cap=ml["at_cap"], ml_at_bound=ml["at_bound"],
                         sdZ_ml=float(np.sqrt(de_m2(ml["p"], ml["eta1"], ml["eta2"])
                                              - (ml["p"] / ml["eta1"] - (1 - ml["p"]) / ml["eta2"]) ** 2)))
            rows.append(r)
    F = pd.DataFrame(rows)
    for smp in SAMPLES:
        f = F[F["sample"] == smp]
        log(f"  firm laws [{smp}]: {len(f)} firms with n >= {MIN_FIRM}; DE-with-diffusion MLE for "
            f"{int(f['eta1_ml'].notna().sum()) if 'eta1_ml' in f else 0}; {int(f['n_sigma_filled'].sum())} of "
            f"{int(f['n'].sum()):,} moves take the firm's median sigma_hv")
    return F


AIC_SIM_DEF = (
    "firm-matched simulation of the AIC picks of est_moves Panel C (post-freeze, exploratory): for every firm of the "
    f"panel, {AIC_SIM_REPS} samples of the firm's own number n of moves, each move Z + N(0, v) with Z from the truth "
    "law (the double-exponential law of Table est-delaw, or a Gaussian with mean zero and the same standard "
    "deviation) and v set so that v / (E Z^2 + v) equals the firm's diffusion share mean(sigma_hv^2 d/252) / "
    f"mean(x^2) (capped at {DIFF_SHARE_MAX:g}); the AIC of the panel (k = 3, 2, 2) on each sample; samples whose moves "
    "all have one sign are left out, as the panel leaves out such firms; shares over all remaining samples; "
    f"generator numpy.random.default_rng({SEED_AIC_SIM} + j) with j = 0, 1, 2 for the development, holdout and "
    "full samples, firms ordered by firm_id within each sample")


def aic_firm_sim(fm: pd.DataFrame, truth: Optional[dict], seed: int) -> Optional[dict]:
    """AIC_SIM_DEF.  fm: the firms of Panel C (columns firm_id, n, diff_share)."""
    if truth is None or not len(fm):
        return None
    rng = np.random.default_rng(seed)
    p, e1, e2 = truth["p"], truth["eta1"], truth["eta2"]
    m2_de = 2 * p / e1 ** 2 + 2 * (1 - p) / e2 ** 2
    sd_de = float(math.sqrt(m2_de - (p / e1 - (1 - p) / e2) ** 2))
    f = fm.sort_values("firm_id")
    sh = np.clip(f["diff_share"].to_numpy(float), 0.0, DIFF_SHARE_MAX)
    res = {}
    for truth_name in ("DE", "Gaussian"):
        picks = []
        for n in sorted(f["n"].unique()):
            mk = (f["n"] == n).to_numpy()
            s = np.repeat(sh[mk], AIC_SIM_REPS)
            rows = len(s)
            if truth_name == "DE":
                up = rng.random((rows, n)) < p
                Z = np.where(up, rng.exponential(1.0 / e1, (rows, n)), -rng.exponential(1.0 / e2, (rows, n)))
                m2 = m2_de
            else:
                Z = sd_de * rng.standard_normal((rows, n))
                m2 = sd_de ** 2
            X = Z + np.sqrt(s / (1.0 - s) * m2)[:, None] * rng.standard_normal((rows, n))
            npos = (X > 0).sum(1)
            keep = (npos > 0) & (npos < n)
            X = X[keep]
            A = np.column_stack([6 - 2 * em.de_closed_form(X)["loglik"], 4 - 2 * em.gaussian_loglik(X),
                                 4 - 2 * em.student_t4_loglik(X)])
            picks.append(A.argmin(axis=1))
        pk = np.concatenate(picks)
        res[truth_name] = {"DE": float(np.mean(pk == 0)), "Gaussian": float(np.mean(pk == 1)),
                           "t4": float(np.mean(pk == 2)), "samples": int(len(pk))}
    return dict(n_firms=int(len(f)), reps_per_firm=AIC_SIM_REPS, seed=seed, median_n=float(f["n"].median()),
                median_diffusion_share=float(np.median(sh)), truth_sd=sd_de, picks=res)


def pooled_distribution(ev: pd.DataFrame, F: pd.DataFrame, log: Log) -> dict:
    S = ev[ev["in_sample"] & ev["x"].notna() & ~ev["flag_suspect"]].copy()
    mcj = vc.load_json(MC_JSON)
    de_truth = (mcj or {}).get("delaw", {}).get("truth")
    out = {}
    for smp in SAMPLES:
        d = S[in_sample_mask(S, smp)].copy()
        x = d["x"].to_numpy()
        vdf = d["vdiff"].to_numpy()
        okv = np.isfinite(vdf)
        r = dict(n=int(len(d)), n_firms=int(d["firm_id"].nunique()), share_up=float(np.mean(x > 0)),
                 mean_up=float(x[x > 0].mean()), mean_down=float(-x[x < 0].mean()), mean_abs=float(np.abs(x).mean()),
                 rms=float(np.sqrt(np.mean(x ** 2))), median_abs=float(np.median(np.abs(x))),
                 sJ_corrected=float(np.sqrt(np.mean(x[okv] ** 2 - vdf[okv]))),
                 diffusion_share=float(np.mean(vdf[okv]) / np.mean(x[okv] ** 2)), n_diffusion=int(okv.sum()),
                 skew_raw=float(stats.skew(x)), exkurt_raw=float(stats.kurtosis(x)))
        # firm-standardized moves (firms with >= MIN_FIRM_STD events in the sample)
        # leave-one-out scale: the RMS of the firm's OTHER moves in the sample (self-normalization by an RMS that
        # contains the move itself would bound |u| by sqrt(n_f) and remove the tails)
        cnt = d.groupby("firm_id")["x"].transform("size")
        ssq = (d["x"] ** 2).groupby(d["firm_id"]).transform("sum")
        rms_f = np.sqrt((ssq - d["x"] ** 2) / (cnt - 1))
        keep = (cnt >= MIN_FIRM_STD).to_numpy() & (rms_f > 0).to_numpy()
        u = (d["x"] / rms_f).to_numpy()[keep]
        vu = (d["vdiff"] / rms_f ** 2).to_numpy()[keep]
        vu = np.where(np.isfinite(vu), vu, 0.0)
        nU = len(u)
        r["std"] = dict(n=int(nU), n_firms=int(d.loc[keep, "firm_id"].nunique()), skew=float(stats.skew(u)),
                        exkurt=float(stats.kurtosis(u)), q01=float(np.quantile(u, 0.01)),
                        q99=float(np.quantile(u, 0.99)), share_abs_gt3=float(np.mean(np.abs(u) > 3)),
                        q99_abs=float(np.quantile(np.abs(u), 0.99)), share_abs_gt5=float(np.mean(np.abs(u) > 5)),
                        max_abs=float(np.max(np.abs(u))),
                        gauss_share_abs_gt3=float(2 * (1 - stats.norm.cdf(3))))
        mu_g, s2_g = float(u.mean()), float(u.var())
        ll_g = float(np.sum(gauss_logpdf(u - mu_g, s2_g)))
        b = float(np.mean(np.abs(u)))
        ll_lap = float(np.sum(-np.log(2 * b) - np.abs(u) / b))
        ft = fit_t_scale(u)
        cf = em.de_closed_form(u[None, :])
        ll_de = float(cf["loglik"][0])
        n_, pp, mu_u, md_u = sign_split(u)
        ml = fit_de_conv(u, vu, (pp, 1 / mu_u, 1 / md_u), kou=False)
        r["std"]["fits"] = {
            "gaussian": dict(k=2, loglik=ll_g, per_event_vs_gauss=0.0, aic=4 - 2 * ll_g),
            "laplace": dict(k=1, loglik=ll_lap, per_event_vs_gauss=(ll_lap - ll_g) / nU, aic=2 - 2 * ll_lap),
            "t": dict(k=2, loglik=ft["loglik"], nu=ft["nu"], scale=ft["scale"], nu_at_cap=ft["at_cap"],
                      per_event_vs_gauss=(ft["loglik"] - ll_g) / nU, aic=4 - 2 * ft["loglik"]),
            "de_sign_split": dict(k=3, loglik=ll_de, p=float(cf["p"][0]), eta1=float(cf["eta1"][0]),
                                  eta2=float(cf["eta2"][0]), per_event_vs_gauss=(ll_de - ll_g) / nU,
                                  aic=6 - 2 * ll_de),
            "de_with_diffusion_mle": dict(k=3, loglik=ml["loglik"], p=ml["p"], eta1=ml["eta1"], eta2=ml["eta2"],
                                          per_event_vs_gauss=(ml["loglik"] - ll_g) / nU, aic=6 - 2 * ml["loglik"],
                                          converged=ml["converged"]),
        }
        r["std"]["mean_up_over_mean_down"] = float(mu_u / md_u)
        r["_u"] = u
        # per-firm statistics
        f = F[F["sample"] == smp]
        thr = MIN_FIRM_MLE_DEV if smp == "dev" else MIN_FIRM_MLE
        fm = f[(f["n"] >= thr) & f["aic_pick"].notna()]
        r["firms"] = dict(threshold=thr, n_firms=int(len(fm)),
                          aic_share={k: float(np.mean(fm["aic_pick"] == k)) for k in ("DE", "Gaussian", "t4")},
                          median_n=float(fm["n"].median()) if len(fm) else None,
                          n_moves_sigma_filled=int(f["n_sigma_filled"].sum()), n_moves_in_firm_laws=int(f["n"].sum()))
        r["firms"]["aic_sim"] = aic_firm_sim(fm, de_truth, SEED_AIC_SIM + SAMPLES.index(smp))
        if r["firms"]["aic_sim"]:
            a_ = r["firms"]["aic_sim"]["picks"]
            log(f"  firm-matched AIC simulation [{smp}] ({len(fm)} firms, median n {fm['n'].median():.0f}, median "
                f"diffusion share {100 * r['firms']['aic_sim']['median_diffusion_share']:.1f}%): truth DE -> "
                + "/".join(f"{100 * a_['DE'][k]:.1f}" for k in ("DE", "Gaussian", "t4")) + "; truth Gaussian -> "
                + "/".join(f"{100 * a_['Gaussian'][k]:.1f}" for k in ("DE", "Gaussian", "t4"))
                + "; observed " + "/".join(f"{100 * r['firms']['aic_share'][k]:.1f}" for k in ("DE", "Gaussian", "t4")))
        if "eta1_ml" in fm and fm["eta1_ml"].notna().any():
            g0 = fm[fm["eta1_ml"].notna()]
            g = g0[~g0["ml_at_bound"].astype(bool)]           # interior MLEs; boundary fits are counted, not used
            r["firms"].update(
                n_mle=int(len(g0)), n_mle_interior=int(len(g)), share_ml_at_bound=float(g0["ml_at_bound"].mean()),
                median_eta1_cf=float(g["eta1_cf"].median()), median_eta2_cf=float(g["eta2_cf"].median()),
                median_eta1_ml=float(g["eta1_ml"].median()), median_eta2_ml=float(g["eta2_ml"].median()),
                median_p_ml=float(g["p_ml"].median()), share_ml_at_cap=float(g0["ml_at_cap"].mean()),
                share_ml_converged=float(g0["ml_converged"].mean()),
                corr_sd_cf_ml=float(np.corrcoef(np.sqrt(g["var_c"].clip(lower=0)), g["sdZ_ml"])[0, 1]),
                median_sd_ml_over_cf=float(np.median(g["sdZ_ml"] / np.sqrt(g["var_c"].clip(lower=1e-12)))),
                median_lr_conv_vs_raw=float(np.median(g["ll_de_conv"] - g["ll_de_raw"])))
        # dispersion of the sign share across firms against binomial sampling noise
        fb = f[f["n"] >= thr]
        if len(fb) > 10:
            pbar = float(fb["n_up"].sum() / fb["n"].sum())
            chi2 = float(np.sum((fb["n_up"] - fb["n"] * pbar) ** 2 / (fb["n"] * pbar * (1 - pbar))))
            dfree = len(fb) - 1
            r["firms"]["sign_dispersion"] = dict(
                n_firms=int(len(fb)), pbar=pbar, chi2=chi2, df=int(dfree), p_value=float(stats.chi2.sf(chi2, dfree)),
                var_ratio=float(np.var(fb["n_up"] / fb["n"], ddof=1) / np.mean(pbar * (1 - pbar) / fb["n"])))
            # same test for the up/down size asymmetry: log(mu/md) against its permutation null within firm
            lr = np.log(fb["mu"] / fb["md"]).to_numpy()
            r["firms"]["size_asymmetry"] = dict(median_mu_over_md=float(np.exp(np.median(lr))),
                                                sd_log_mu_over_md=float(np.std(lr, ddof=1)))
        out[smp] = r
        log(f"  pooled [{smp}] n={r['n']}: up {100 * r['share_up']:.1f}%, mean up {100 * r['mean_up']:.2f}%, down "
            f"{100 * r['mean_down']:.2f}%, RMS {100 * r['rms']:.2f}%, corrected sJ {100 * r['sJ_corrected']:.2f}%, "
            f"diffusion share {100 * r['diffusion_share']:.1f}%; standardized ex. kurtosis {r['std']['exkurt']:.2f}, "
            f"t nu {r['std']['fits']['t']['nu']:.2f}; AIC picks {r['firms']['aic_share']}")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------
def write_blocks(name: str, caption: str, label: str, blocks: Sequence[dict], notes: str,
                 size: str = r"\footnotesize", colsep: str = "3.5pt", panel_space: str = "3pt",
                 block_sep: str = r"\par\medskip") -> Path:
    out = [f"% Written by {SCRIPT} -- do not edit by hand", r"\begin{table}[tbp]", r"\centering",
           f"\\caption{{{caption}}}", f"\\label{{{label}}}", size, f"\\setlength{{\\tabcolsep}}{{{colsep}}}"]
    for k, b in enumerate(blocks):
        ncol = len(b["colspec"].replace("@{}", ""))
        if k:
            out.append(block_sep)
        if b.get("title"):
            out.append(rf"\par\noindent\emph{{{b['title']}}}\par\smallskip")
        out.append(f"\\begin{{tabular}}{{{b['colspec']}}}")
        out.append(r"\toprule")
        for j, h in enumerate(b["header"]):
            out.append(" & ".join(h) + r" \\")
            if j == 0 and b.get("cmidrules"):
                out.extend(b["cmidrules"])
        out.append(r"\midrule")
        first = True
        for row in b["rows"]:
            if isinstance(row, str) and row == "midrule":
                out.append(r"\midrule")
            elif isinstance(row, tuple) and row[0] == "text":
                out.append(f"\\multicolumn{{{ncol}}}{{l}}{{{row[1]}}} \\\\")
            elif isinstance(row, tuple) and row[0] == "panel":
                if not first:
                    out.append(rf"\addlinespace[{panel_space}]")
                out.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{row[1]}}}}} \\\\")
            else:
                out.append(" & ".join(str(c) for c in row) + r" \\")
            first = False
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}")
    out += [r"\par\smallskip", r"\begin{minipage}{0.97\linewidth}\footnotesize", notes, r"\end{minipage}",
            r"\end{table}"]
    path = vc.TABLES / name
    path.write_text("\n".join(em.tabular_minus(out)) + "\n", encoding="utf-8")
    return path


def pc(x, nd=2):
    return fnum(100 * x, nd) if x is not None and np.isfinite(x) else "--"


NOTE_MOVE = (r"$x$ is the realized announcement log move between the pre- and post-event snapshots (parity-implied "
             r"spots, split and dividend adjusted); $z^2=x^2-\sigma_{\mathrm{HV}}^2\,d/252$ removes the diffusion of "
             r"the $d$ non-announcement trading days between the snapshots, with $\sigma_{\mathrm{HV}}$ the trailing "
             r"background volatility.  ")
NOTE_EST = (r"The pricing estimator takes the sign split of the raw moves ($\hat p_E$, mean up and mean down move) "
            r"and rescales both rates so that the variance of the law equals $\overline{z^2}$, with "
            r"$\etaE{1}\ge1.5$; the MLE maximizes the exact likelihood of $Z+\mathcal N(0,\sigma_{\mathrm{HV}}^2d/252)$, "
            r"$Z\sim\DE(\pE,\etaE{1},\etaE{2})$.  ")
NOTE_SRC = r"Written by \texttt{code/scripts/estimate\_firms.py}; numbers in \texttt{output/estimation\_firms.json}."


def table_moves(pool: dict) -> Path:
    hdr = [["", SAMPLE_LABEL["dev"], SAMPLE_LABEL["holdout"], SAMPLE_LABEL["all"]]]
    P = {s: pool[s] for s in SAMPLES}
    row = lambda lab, f: [lab] + [f(P[s]) for s in SAMPLES]  # noqa: E731
    fit = lambda r, k: r["std"]["fits"][k]["per_event_vs_gauss"]  # noqa: E731

    def etas(r, a, b):
        fm = r["firms"]
        return f"{fm[a]:.1f} / {fm[b]:.1f}" if fm.get(a) is not None else "--"

    def disp(r):
        sd = r["firms"].get("sign_dispersion")
        return f"{sd['var_ratio']:.2f} ({sd['p_value']:.2f})" if sd else "--"

    def sim(r):
        a = r["firms"].get("aic_sim")
        return " / ".join(pc(a["picks"][t]["DE"], 0) for t in ("DE", "Gaussian")) if a else "--"

    rows = [("panel", "A. Pooled announcement moves (primary-sample events)"),
            row("events / firms", lambda r: f"{r['n']:,} / {r['n_firms']:,}"),
            row(r"share of positive moves (\%)", lambda r: pc(r["share_up"], 1)),
            row(r"mean up move / mean down move (\%)", lambda r: f"{pc(r['mean_up'])} / {pc(r['mean_down'])}"),
            row(r"mean $|x|$ / RMS of $x$ (\%)", lambda r: f"{pc(r['mean_abs'])} / {pc(r['rms'])}"),
            row(r"diffusion-corrected $\sigma_J=(\overline{z^2})^{1/2}$ (\%)", lambda r: pc(r["sJ_corrected"])),
            row(r"diffusion share of $\overline{x^2}$ (\%)", lambda r: pc(r["diffusion_share"], 1)),
            ("panel", rf"B. Standardized moves $u=x/\mathrm{{RMS}}_{{f,-i}}$ (firms with at least {MIN_FIRM_STD} "
                      r"events)"),
            row("events / firms", lambda r: f"{r['std']['n']:,} / {r['std']['n_firms']:,}"),
            row(r"99th percentile of $|u|$ (Gaussian 2.58)", lambda r: f"{r['std']['q99_abs']:.2f}"),
            row(r"share $|u|>3$ / $|u|>5$ (\%; Gauss.\ 0.27 / 0.00)",
                lambda r: f"{pc(r['std']['share_abs_gt3'])} / {pc(r['std']['share_abs_gt5'])}"),
            row(r"log-lik.\ per event minus Gaussian: Laplace", lambda r: fnum(fit(r, "laplace"), 3, True)),
            row(r"\quad Student $t_{\hat\nu}$ ($\hat\nu$)",
                lambda r: f"{fnum(fit(r, 't'), 3, True)} ({r['std']['fits']['t']['nu']:.1f})"),
            row(r"\quad $\DE$, sign split", lambda r: fnum(fit(r, "de_sign_split"), 3, True)),
            row(r"\quad $\DE$ with diffusion, MLE", lambda r: fnum(fit(r, "de_with_diffusion_mle"), 3, True)),
            row(r"mean up / mean down move of $u$", lambda r: f"{r['std']['mean_up_over_mean_down']:.3f}"),
            ("panel", "C. Per-firm laws"),
            row("firms (minimum number of events)", lambda r: f"{r['firms']['n_firms']:,} ({r['firms']['threshold']})"),
            row(r"AIC picks $\DE$ / Gaussian / $t_4$ (\%)",
                lambda r: " / ".join(pc(r["firms"]["aic_share"][k], 0) for k in ("DE", "Gaussian", "t4"))),
            row(r"\quad $\DE$ picks if truth $\DE$ / Gaussian (\%)$^{\dagger}$", sim),
            row(r"median $\hat\eta_{1,E}$ / $\hat\eta_{2,E}$, pricing estimator",
                lambda r: etas(r, "median_eta1_cf", "median_eta2_cf")),
            row(r"median $\hat\eta_{1,E}$ / $\hat\eta_{2,E}$, MLE with diffusion",
                lambda r: etas(r, "median_eta1_ml", "median_eta2_ml")),
            row(r"MLE on a parameter bound (\%)", lambda r: pc(r["firms"].get("share_ml_at_bound"), 1)),
            row(r"sign share: dispersion ratio ($p$-value)", disp)]
    miss_a = " / ".join(f"{P[s]['n'] - P[s]['n_diffusion']:,}" for s in SAMPLES)
    fill_c = " / ".join(f"{P[s]['firms']['n_moves_sigma_filled']:,}" for s in SAMPLES)
    notes = (NOTE_MOVE + r"Missing $\sigma_{\mathrm{HV}}$: in A the diffusion-corrected $\sigma_J$ and the diffusion "
             rf"share use only the moves with $\sigma_{{\mathrm{{HV}}}}$ ({miss_a} moves lack it in the three columns); "
             rf"in C a missing $\sigma_{{\mathrm{{HV}}}}$ ({fill_c} moves) takes the median $\sigma_{{\mathrm{{HV}}}}$ of "
             r"the firm's other events in the same sample, which is admissible for these descriptive full-sample fits "
             r"(the predictive comparison of Table~\ref{tab:est-predictive} uses the current event's "
             r"$\sigma_{\mathrm{HV}}$ instead).  "
             r"B: each move divided by the root mean square of the other moves of its firm in the same "
             r"sample; log-likelihood differences against a Gaussian with free mean and variance; the Student $t$ "
             r"and Laplace laws have location zero.  C: " + NOTE_EST +
             rf"Per-firm MLE and AIC for firms with at least {MIN_FIRM_MLE} events ({MIN_FIRM_MLE_DEV} in the "
             rf"development sample, which has at most eight per firm); the MLE keeps $\pE\in[{P_LO:g},{P_HI:g}]$ and "
             rf"each mean jump below {MEAN_JUMP_MAX_RMS:g} times the RMS of the firm's moves, and both median-rate "
             r"rows use the firms whose MLE is interior; AIC $=2k-2\loglik$ with $k=3$ ($\DE$, "
             r"closed-form MLE), 2 (Gaussian), 2 ($t_4$, location and scale), as in Table~\ref{tab:est-delaw}.  "
             r"$^{\dagger}$Post-freeze: share of $\DE$ picks if every firm had the law of Table~\ref{tab:est-delaw} "
             rf"or a Gaussian law with its standard deviation, given its own $n$ and diffusion share ({AIC_SIM_REPS} "
             r"samples per firm).  The "
             r"dispersion ratio is the cross-firm variance of the share of positive moves over its binomial sampling "
             r"variance under a common share, with the $p$-value of the $\chi^2$ homogeneity test.  "
             + (r"Moves flagged by the data screen of Table~\ref{tab:est-premium} are left out.  " if N_FLAGGED[0]
                else "") + NOTE_SRC)
    return write_blocks("est_moves.tex", "Announcement moves, 2020--2025: pooled distribution and per-firm "
                        "double-exponential laws.", "tab:est-moves", [dict(colspec="lrrr", header=hdr, rows=rows)],
                        notes)


def table_firms(top: pd.DataFrame) -> Path:
    # the group headers are stacked on two lines: on one line they are wider than the three numeric columns they
    # span, and LaTeX would widen the last column of each group
    hdr = [["", "", "", r"\multicolumn{2}{c}{$\sigma_J$ (\%)}", r"\multicolumn{3}{c}{\shortstack{pricing\\estimator}}",
            r"\multicolumn{3}{c}{\shortstack{MLE with\\diffusion}}", "", ""],
           ["Firm", "$n$", r"$\overline{|x|}$ (\%)", "RMS", "corr.", r"$\hat p_E$", r"$\hat\eta_{1,E}$",
            r"$\hat\eta_{2,E}$", r"$\hat p_E$", r"$\hat\eta_{1,E}$", r"$\hat\eta_{2,E}$", r"$\sigma_J^{Q}$ (\%)",
            "ratio"]]
    cm = [r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}"]
    rows = []
    n_bound = 0
    for r in top.itertuples():
        vb = getattr(r, "ml_at_bound", False)
        bnd = bool(pd.notna(vb) and bool(vb))
        n_bound += bnd
        star = r"$^{*}$" if bnd else ""
        rows.append([r.act_symbol_last.replace("_", r"\_"), str(r.n), pc(r.mean_abs, 1), pc(r.rms, 1), pc(r.sJ_c, 1),
                     fnum(r.p_cf, 2), fnum(r.eta1_cf, 1), fnum(r.eta2_cf, 1), fnum(getattr(r, "p_ml", np.nan), 2) + star,
                     fnum(getattr(r, "eta1_ml", np.nan), 1), fnum(getattr(r, "eta2_ml", np.nan), 1),
                     pc(r.sJ_Q_median, 1), fnum(r.premium_ratio, 2)])
    n_fill, n_mv = int(top["n_sigma_filled"].sum()), int(top["n"].sum())
    fill_txt = (rf"A missing $\sigma_{{\mathrm{{HV}}}}$ ({n_fill} of the {n_mv:,} moves in the table) takes the median "
                r"$\sigma_{\mathrm{HV}}$ of the firm's other events (descriptive full-sample fits).  " if n_fill else
                r"Every move in the table has its $\sigma_{\mathrm{HV}}$.  ")
    notes = (NOTE_MOVE + r"Firms ranked by the number of announcements in the primary sample 2020--2025, ties broken by the "
             r"tighter median pre-event relative spread; latest ticker shown.  RMS: root mean square of $x$; corr.: "
             r"$(\overline{z^2})^{1/2}$.  " + fill_txt + NOTE_EST + r"$\sigma_J^{Q}$: median two-expiry implied announcement "
             r"standard deviation at the pre-event snapshot; ratio: the firm's $\overline{\sigma_J^{2,Q}}/"
             r"\overline{z^2}$ (Table~\ref{tab:est-premium}).  "
             + (r"$^{*}$MLE on a parameter bound (Table~\ref{tab:est-moves}).  " if n_bound else "") + NOTE_SRC)
    return write_blocks("est_firms.tex", f"The {len(top)} firms with the most announcements in the primary sample: "
                        "announcement moves and double-exponential laws.", "tab:est-firms",
                        [dict(colspec="lrrrrrrrrrrrr", header=hdr, cmidrules=cm, rows=rows)], notes,
                        colsep="3pt")


def table_predictive(pr: dict) -> Path:
    hdr = [["Law", "$n$", "score", r"$\Delta$ vs Gaussian [90\% CI]", r"median $\Delta$", r"better (\%)",
            r"coverage (\%)"]]
    rows = []
    groups = [("laws fitted on the firm's prior moves", "firm"),
              ("pooled shape, firm scale", "pooled"),
              ("option-implied (risk-neutral reference)", "q")]
    for j, smp in enumerate(("dev", "holdout")):
        rows.append(("panel", f"{'AB'[j]}. {SAMPLE_LABEL[smp]}"))
        for title, fam in groups:
            rows.append(("text", rf"\quad\textit{{{title}}}"))
            for k, lab, _, f in LAWS:
                if f != fam:
                    continue
                r = pr["samples"][smp].get(k, {})
                if r.get("mean_ls") is None:
                    rows.append([lab] + ["--"] * 6)
                    continue
                if k == "G":
                    rows.append([lab, f"{r['n']:,}", f"{r['mean_ls']:.3f}", "0", "0", "--", f"{100 * r['cov90']:.1f}"])
                    continue
                rows.append([lab, f"{r['n']:,}", f"{r['mean_ls']:.3f}",
                             f"{r['diff_vs_gauss']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]",
                             f"{r['median_diff_vs_gauss']:+.3f}", f"{100 * r['share_better_than_gauss']:.1f}",
                             f"{100 * r['cov90']:.1f}"])
    sc = pr.get("checks", {}).get("screen_in_prior_sets", {})
    n_scr_ev = {s: int(pr["samples"][s].get("G", {}).get("n_screened_prior", 0)) for s in ("dev", "holdout")}
    nlow, nvc = sc.get("targets_below_min_after_drop", 0), sc.get("targets_vc_nonpositive_after_drop", 0)
    screen_txt = "" if not N_FLAGGED[0] else (
                  r"Moves flagged by the data screen of Table~\ref{tab:est-premium} are neither evaluated nor used in "
                  rf"a firm's prior set: {sc.get('targets_with_flagged_prior', 0)} events have such a move removed from "
                  rf"their prior set; of these, {nlow} {'falls' if nlow == 1 else 'fall'} below {MIN_PAST} prior moves, "
                  rf"{nvc} {'leaves' if nvc == 1 else 'leave'} the common set because the diffusion-corrected prior "
                  rf"second moment is no longer positive, and {n_scr_ev['dev']} (A) and {n_scr_ev['holdout']} (B) "
                  r"are evaluated.  ")
    ps_ = pr.get("checks", {}).get("pooled_shape_screen_sensitivity", {})
    if N_FLAGGED[0] and ps_.get("max_abs_diff_p_mu_md") is not None:
        screen_txt += (r"The pooled shapes standardize by the historical $\sigma_J$ of the pricing models, which "
                       r"contains every prior move; leaving the flagged moves out would change the pooled $\hat p_E$ "
                       rf"and mean moves by at most {ps_['max_abs_diff_p_mu_md']:.4f} and $\hat\nu$ by at most "
                       rf"{ps_['max_abs_diff_nu']:.3f}.  ")
    degen = []
    for j, smp in enumerate(("dev", "holdout")):
        g = pr["samples"][smp].get("DE", {}).get("degenerate")
        if not g:
            continue
        degen.append(rf"in {'AB'[j]}, {g['n_rate_above']} events have a sign-split rate above "
                     rf"{g['rate_threshold']:,.0f} ({g['n_rate_above_single_move_side']} of them with a single prior "
                     rf"move on that side; largest rate {vc.fsci(g['max_rate'], 1)}), the worst event "
                     rf"({g['worst_symbol']}, {g['worst_E']}) scores {-g['worst_diff']:,.0f} nats below the Gaussian and "
                     rf"contributes ${g['worst_contribution_to_mean']:+.3f}$ to the mean difference, and without the "
                     rf"{g['n_rate_above']} events the mean difference is ${g['mean_diff_without_big']:+.3f}$ "
                     rf"against a median of ${pr['samples'][smp]['DE']['median_diff_vs_gauss']:+.3f}$")
    degen_txt = (r"The mean difference of the sign-split $\DE$ law is not a typical loss: it is pulled down by a few "
                 r"near-degenerate fits, in which "
                 r"the prior moves on one side are few and small, so that the fitted mean jump on that side is close "
                 r"to zero: " + "; ".join(degen)
                 + ".  ") if degen else ""
    notes = (r"Post-freeze, exploratory: this comparison was not pre-registered, includes the holdout and was computed "
             r"after the specification freeze; the pricing models do not use it.  "
             r"Score: mean log predictive density of the realized announcement move (nats per event) for primary-sample "
             rf"events with at least {MIN_PAST} prior announcements of the same firm; every law uses information "
             r"available at the pre-event snapshot only.  $\Delta$: per-event log score minus that of the Gaussian "
             r"law on the same events (positive: better than Gaussian), mean with the 5th and 95th percentiles of "
             r"1,000 event-bootstrap draws, median, and the share of events with a positive difference.  Coverage: "
             r"share of realized moves inside the central 90\% predictive interval (nominal 90).  Firm-history laws: "
             r"$s^2$ is the mean squared prior move (the DJ-hist variance), shared by the Gaussian, Student $t_4$, "
             r"Laplace and sign-split $\DE$ laws; ``corrected'' laws use the diffusion-corrected prior second moment "
             r"$\overline{z^2}$ for the announcement and add the event's own diffusion $\sigma_{\mathrm{HV}}^2d/252$; "
             r"$\DE$-P is the announcement law of Kou-SEJ-P (pricing estimator, Table~\ref{tab:est-moves}).  Pooled "
             r"shape: the degree of freedom $\hat\nu$, or $\hat p_E$ and the ratio of mean up to mean down move, "
             r"estimated from the moves of events settled before the quarter, each standardized by its own "
             rf"historical $\sigma_J$ (at least {POOL_MIN} moves).  Option-implied: $\sigma_J^2$ from the two-expiry "
             r"decomposition at the pre-event snapshot (events with $\sigma_J^2>0$) and the decomposition's "
             r"background variance for the diffusion.  " + screen_txt + degen_txt + NOTE_SRC)
    return write_blocks("est_predictive.tex", "Out-of-sample predictive comparison of announcement laws: log "
                        "scores of the realized announcement move (post-freeze, exploratory).", "tab:est-predictive",
                        [dict(colspec="lrrlrrr", header=hdr, rows=rows)], notes)


def vc_write(name, caption, label, colspec, header, rows, notes, cmidrules=None, size=r"\footnotesize") -> Path:
    blk = dict(colspec=colspec, header=header, rows=rows, cmidrules=cmidrules)
    return write_blocks(name, caption, label, [blk], notes, size=size)


def table_premium(pm: dict) -> Path:
    hdr = [["", r"\multicolumn{2}{c}{" + SAMPLE_LABEL["dev"] + "}", r"\multicolumn{2}{c}{" + SAMPLE_LABEL["holdout"] + "}",
            r"\multicolumn{2}{c}{" + SAMPLE_LABEL["all"] + "}"],
           ["", "$n$", r"ratio [90\% CI]", "$n$", r"ratio [90\% CI]", "$n$", r"ratio [90\% CI]"]]
    cm = [r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"]

    def cells(getter):
        out = []
        for s in SAMPLES:
            d = getter(s)
            out += ([fint(d["n"]), fci(d)] if d else ["--", "--"])
        return out

    rows = [("panel", r"A. Ratio $\overline{\sigma_J^{2,Q}}/\overline{z^2}$, all events of the sample")]
    rows.append(["all events"] + cells(lambda s: pm["overall"][s]))
    rows.append([r"\quad trading clock$^{\dagger}$"] + cells(lambda s: pm["clock"]["overall"][s]))
    nflag = len(pm["screen"]["flagged"])
    if nflag:
        rows.append([r"without flagged moves$^{a}$"] + cells(lambda s: pm["screen"]["screened"][s]))
    for key, title, labs in (("by_vix", "B. By VIX tercile at the pre-event snapshot", ("low", "middle", "high")),
                             ("by_past_move", "C. By tercile of the firm's mean absolute past move", ("low", "middle", "high")),
                             ("by_price", "D. By tercile of the share price", ("low", "middle", "high"))):
        rows.append(("panel", title))
        for t, lab in zip((1, 2, 3), labs):
            rows.append([lab] + cells(lambda s, t=t, key=key: pm[key][s][str(t)]))

    rows.append(("panel", "E. By calendar year"))
    for y, d in pm["by_year"].items():
        yy = int(y)
        smp = "dev" if yy <= 2021 else "holdout"
        c = []
        for s in SAMPLES:
            c += ([fint(d["n"]), fci(d)] if (d and (s == smp or s == "all")) else ["", ""])
        rows.append([str(yy) + (" (to 22 Apr.)" if yy == 2025 else "")] + c)
    rows.append(("panel", r"F. Option-implied versus historical (events with $n_{\mathrm{past}}\ge4$)"))
    hsc = pm["historical_screened"]
    show_b = bool(hsc.get("n_flagged_events_in_shared_panel", 0)
                  or hsc.get("n_events_with_flagged_prior_in_shared_panel", 0))
    rows.append([r"$\overline{\sigma_J^{2,Q}}/\overline{\sigma_J^{2,\mathrm{hist}}}$"] +
                cells(lambda s: dict(n=pm["historical"][s]["n"], **pm["historical"][s]["implied_over_hist"])))
    if show_b:
        rows.append([r"\quad without flagged moves$^{b}$"] +
                    cells(lambda s: dict(n=hsc[s]["n"], **hsc[s]["implied_over_hist"])))
    rows.append([r"$\overline{\sigma_J^{2,\mathrm{hist}}}/\overline{z^2}$"] +
                cells(lambda s: dict(n=pm["historical"][s]["n"], **pm["historical"][s]["hist_over_realized"])))
    if show_b:
        rows.append([r"\quad without flagged moves$^{b}$"] +
                    cells(lambda s: dict(n=hsc[s]["n"], **hsc[s]["hist_over_realized"])))
    rows.append([r"$\overline{\sigma_J^{2,Q}}/\overline{z^2}$"] +
                cells(lambda s: pm["historical"][s]["implied_over_realized"]))
    blk1 = dict(colspec="lrlrlrl", header=hdr, cmidrules=cm, rows=rows)
    hdr2 = [["Median (\\%)", SAMPLE_LABEL["dev"], SAMPLE_LABEL["holdout"], SAMPLE_LABEL["all"]]]
    am = pm["abs_moves"]
    r2 = [["events", *[fint(am[s]["n"]) for s in SAMPLES]],
          [r"realized $|x|$", *[pc(am[s]["realized_abs"]) for s in SAMPLES]],
          [r"ATM straddle / spot, nearest expiration", *[pc(am[s]["straddle_implied"]) for s in SAMPLES]],
          [r"option-implied $\E|Z|$, Gaussian: $\sigma_J^{Q}\sqrt{2/\pi}$", *[pc(am[s]["implied_gauss"]) for s in SAMPLES]],
          [r"option-implied $\E|Z|$, firm $\DE$ shape", *[pc(am[s]["implied_de"]) for s in SAMPLES]],
          [r"historical mean $|x|$ of prior moves", *[pc(am[s]["hist_mean_abs"]) for s in SAMPLES]],
          [r"historical $\E|Z|$, Kou-SEJ-P law", *[pc(am[s]["hist_de_P"]) for s in SAMPLES]],
          [r"median of implied / historical (ratio)", *[fnum(am[s]["median_ratio_implied_over_hist"], 2) for s in SAMPLES]],
          [r"share with implied $>$ historical (\%)", *[pc(am[s]["share_implied_above_hist"], 1) for s in SAMPLES]]]
    blk2 = dict(colspec="lrrr", header=hdr2, rows=r2, title="G. Expected absolute announcement move")
    na = hsc.get("n_events_with_flagged_prior_in_shared_panel", 0)
    nb_s = hsc.get("n_events_with_flagged_prior_by_sample", {})
    rng_txt = ""
    if hsc.get("affected_hist_sigma_J_range"):
        a0, a1 = hsc["affected_hist_sigma_J_range"]
        b0, b1 = hsc["affected_hist_sigma_J_screened_range"]
        rng_txt = (rf", where it raises $\sigma_J^{{\mathrm{{hist}}}}$ to between {100 * a0:.0f}\% and "
                   rf"{100 * a1:.0f}\% (between {100 * b0:.1f}\% and {100 * b1:.1f}\% without it)")
    nlow = hsc.get("n_affected_below_min_after_screen", 0)
    low_txt = (f", and {nlow} of them, left with fewer than {MIN_PAST} prior moves, "
               f"{'is' if nlow == 1 else 'are'} dropped" if nlow else "")
    note_b = (r"  $^{b}$Without the flagged moves both as events and inside the prior sets: the flagged move is a "
              rf"prior move of {na} later events of the same firm in this panel ({nb_s.get('dev', 0)} development, "
              rf"{nb_s.get('holdout', 0)} holdout){rng_txt}; for them $\sigma_J^{{2,\mathrm{{hist}}}}$ is recomputed "
              rf"from the remaining prior moves{low_txt}.") if show_b else ""
    if nflag:
        note_a = (r"$^{a}$Without the moves flagged by the data screen (a move larger than "
                  rf"{SCREEN_U:g} times the root mean square of the same firm's other primary-sample moves): "
                  + "; ".join(rf"{f['symbol']} {f['E']}, $x={f['x']:+.3f}$ (spot {f['S_pre']:.2f} before, "
                              rf"{f['S_post']:.2f} after)" for f in pm["screen"]["flagged"]) + ".  ")
    else:
        note_a = (r"Data screens: the primary sample leaves out the events whose parity-implied spot fails the "
                  r"spot-consistency screen of Section~\ref{sec:data-spot}; of the remaining moves of firms with at "
                  rf"least {MIN_FIRM_STD} primary-sample moves, none is larger than {SCREEN_U:g} times the root mean "
                  r"square of the same firm's other primary-sample moves.  ")
    notes = (r"Ratio of the mean option-implied announcement variance $\sigma_J^{2,Q}$ (two-expiry decomposition at "
             r"the pre-event snapshot, negative values kept) to the mean diffusion-corrected realized second moment "
             r"$z^2=x^2-\sigma_{\mathrm{HV}}^2d/252$, over primary-sample events with both defined; under a flat "
             r"background term structure a ratio above one is an earnings variance risk premium (a statement about the "
             r"risk-neutral and physical announcement laws, not about mispricing).  The maturities of the "
             r"decomposition are in calendar time, as in the priced models; $^{\dagger}$the trading-clock row counts "
             r"them in NYSE trading days over 252 with the same total variances $\mathrm{IV}_j^2\,\mathrm{DTE}_j/365$ "
             r"(post-freeze, exploratory; by VIX tercile, with week-clustered intervals and with two placebo "
             r"decompositions in Table~\ref{tab:est-premium-ts}).  90\% intervals: 5th and 95th percentiles of 1,000 event-bootstrap "
             r"draws (seed 20261014), each subsample bootstrapped on its own.  Terciles use the cut points of the "
             r"development sample.  " + note_a
             + r"F: $\sigma_J^{2,\mathrm{hist}}$ is the mean squared prior announcement move "
             r"(DJ-hist), over every prior move as in the pricing models." + note_b +
             r"  G: medians over events where every measure is defined; the straddle measure includes the "
             r"diffusion to expiration.  Written by \texttt{code/scripts/estimate\_firms.py}; numbers in "
             r"\texttt{output/estimation\_firms.json}.")
    return write_blocks("est_premium.tex", "The earnings variance premium: option-implied over realized "
                        "announcement variance, 2020--2025.", "tab:est-premium", [blk1, blk2], notes,
                        panel_space="1pt", block_sep=r"\par\smallskip")


def table_premium_ts(pm: dict) -> Path:
    """Post-freeze, exploratory: the premium ratio on both clocks with event and week-clustered intervals, and the
    two placebo decompositions (tables/est_premium_ts.tex)."""
    hdr = [["", r"\multicolumn{2}{c}{" + SAMPLE_LABEL["dev"] + "}", r"\multicolumn{2}{c}{" + SAMPLE_LABEL["holdout"] + "}",
            r"\multicolumn{2}{c}{" + SAMPLE_LABEL["all"] + "}"],
           ["", "$n$", r"ratio [90\% CI]", "$n$", r"ratio [90\% CI]", "$n$", r"ratio [90\% CI]"]]
    cm = [r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"]
    ck, pl = pm["clock"], pm["placebo"]

    def cells(getter, nkey="n"):
        out = []
        for s in SAMPLES:
            d = getter(s)
            out += ([fint(d[nkey]), fci(d)] if d else ["--", "--"])
        return out

    def pair(getter, key, nd=1, scale=100.0):
        out = []
        for s in SAMPLES:
            a, b = getter(s, "calendar"), getter(s, "trading")
            out += ([fint(a["n"]), f"{fnum(scale * a[key], nd)} / {fnum(scale * b[key], nd)}"] if a and b
                    else ["--", "--"])
        return out

    rows = [("panel", r"A. The ratio $\overline{\sigma_J^{2,Q}}/\overline{z^2}$ on two clocks"),
            ["calendar clock (as priced)"] + cells(lambda s: pm["overall"][s]),
            [r"\quad week clusters ($n$: weeks)"]
            + cells(lambda s: ck["week_clusters"]["calendar"][s], "n_weeks"),
            ["trading clock"] + cells(lambda s: ck["overall"][s]),
            [r"\quad week clusters ($n$: weeks)"]
            + cells(lambda s: ck["week_clusters"]["trading"][s], "n_weeks"),
            ("text", r"\quad\textit{trading clock by VIX tercile}"),
            [r"\quad low"] + cells(lambda s: ck["by_vix"][s]["1"]),
            [r"\quad middle"] + cells(lambda s: ck["by_vix"][s]["2"]),
            [r"\quad high"] + cells(lambda s: ck["by_vix"][s]["3"]),
            ["VIX top minus bottom, calendar"] + cells(lambda s: ck["vix_high_minus_low"]["calendar"][s]),
            [r"\quad trading clock"] + cells(lambda s: ck["vix_high_minus_low"]["trading"][s]),
            [r"$\sigma_J^{2,Q}<0$ (\%), cal.\ / trad."]
            + pair(lambda s, c: pm["overall"][s] if c == "calendar" else ck["overall"][s], "share_J2_negative")]
    for key, title in (("post", r"B. Placebo 1: the same two expirations at the post-event snapshot"),
                       ("bg", rf"C. Placebo 2: matched expirations {PLACEBO_LAG_TD} trading days later")):
        b = pl[key]
        rows.append(("panel", title))
        rows.append(["calendar clock"] + cells(lambda s, b=b: b["calendar"][s]))
        rows.append(["trading clock"] + cells(lambda s, b=b: b["trading"][s]))
        rows.append([r"positive (\%), cal.\ / trad."]
                    + pair(lambda s, c, b=b: b[c][s], "share_J2_positive"))
        rows.append([r"$R$, same events, cal.\ / trad."]
                    + pair(lambda s, c, b=b: b["R_same_events"][c][s], "ratio", nd=2, scale=1.0))
        if key == "post":
            for clk in ("calendar", "trading"):
                rows.append(("text", rf"\quad\textit{{by VIX tercile, {clk} clock}}"))
                for t, lab in zip((1, 2, 3), ("low", "middle", "high")):
                    rows.append([rf"\quad {lab}"] + cells(lambda s, t=t, clk=clk, b=b: b["by_vix"][clk][s][str(t)]))
                rows.append([r"\quad top minus bottom"]
                            + cells(lambda s, clk=clk, b=b: b["vix_high_minus_low"][clk][s]))
    blk = dict(colspec="lrlrlrl", header=hdr, cmidrules=cm, rows=rows)
    lag = pl["bg"].get("snapshot_lag_trading_days", {})
    notes = (r"Post-freeze, exploratory analyses, not pre-registered; the priced models use the calendar-clock "
             r"decomposition of Table~\ref{tab:est-premium}.  $R$ is the ratio \eqref{eq:premium}; cal.\ and trad.\ "
             r"are the calendar and the trading clock; intervals are from the event bootstrap unless the row says week "
             r"clusters.  Trading clock: \eqref{eq:twoexp} with the same "
             r"expirations and total implied variances $\mathrm{IV}_j^2\,\mathrm{DTE}_j/365$ and the maturities $T_j$ "
             r"counted in NYSE trading days from the snapshot over 252; the denominator $\overline{z^2}$ is the same on "
             r"both clocks.  Event bootstrap as in Table~\ref{tab:est-premium}; announcement-week clusters: 1,000 "
             r"draws of multinomial weights over the announcement weeks (Monday-dated calendar week of the "
             r"announcement date, the clusters of the pre-registered tests), each event weighted by its week (seed "
             r"20261014).  Top minus bottom VIX tercile: joint event bootstrap over the sample.  Placebos: "
             r"\eqref{eq:twoexp} applied to two expirations that contain no announcement, with at-the-money implied "
             rf"volatilities between {IV_LO:g} and {IV_HI:g} as in the decomposition; the rows of Panels B and C "
             r"divide the mean placebo variance by the mean of $z^2$ of the same events (the rows $R$ give the ratio "
             r"itself on those events), and under a flat background term structure both placebos have mean zero.  "
             r"Placebo 1 uses the "
             r"event's own two expirations at the post-event snapshot, after the announcement; it also contains the "
             r"elevated volatility that follows an announcement.  Placebo 2 uses the first option snapshot at least "
             rf"{PLACEBO_LAG_TD} trading days after the post-event snapshot (median lag {lag.get('median', 0):.0f}, at "
             rf"most {lag.get('max', 0):.0f} trading days) and, among the expirations that end before the firm's next "
             rf"announcement, the two closest in calendar maturity to those of the event's pair (within "
             rf"{PLACEBO_TOL_DAYS} days each); events without such a pair, or without a next announcement in the "
             r"calendar, are left out.  Neither placebo measures the background slope before the announcement, so "
             r"neither is subtracted from the ratio.  " + NOTE_SRC)
    return write_blocks("est_premium_ts.tex", "The premium ratio on two clocks and two placebo decompositions "
                        "(post-freeze, exploratory).", "tab:est-premium-ts", [blk], notes, panel_space="1pt", colsep="3pt")


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------
def fig_moves(pool: dict, F: pd.DataFrame, log: Log) -> Path:
    plt = vc.setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(vc.FIG_W, 2.9))
    r = pool["all"]
    u = r["_u"]
    edges = np.linspace(-6, 6, 61)
    h, _ = np.histogram(u, bins=edges, density=True)
    xc = 0.5 * (edges[1:] + edges[:-1])
    m = h > 0
    a1.semilogy(xc[m], h[m], "o", ms=2.6, color=vc.GRAY, label=f"moves ($n={len(u):,}$)", zorder=3)
    xx = np.linspace(-6, 6, 400)
    fit = r["std"]["fits"]
    mu_g = float(u.mean())
    a1.semilogy(xx, np.exp(gauss_logpdf(xx - mu_g, float(u.var()))), color=vc.COLORS[0], label="Gaussian")
    b = float(np.mean(np.abs(u)))
    a1.semilogy(xx, np.exp(-np.log(2 * b) - np.abs(xx) / b), color=vc.COLORS[1], ls="--", label="Laplace")
    t_ = fit["t"]
    a1.semilogy(xx, stats.t.pdf(xx / t_["scale"], t_["nu"]) / t_["scale"], color=vc.COLORS[2], ls="-.",
                label=rf"Student $t_{{{t_['nu']:.1f}}}$")
    de = fit["de_sign_split"]
    a1.semilogy(xx, np.exp(de_conv_logpdf(xx, de["p"], de["eta1"], de["eta2"], 0.0)), color=vc.COLORS[3], ls=":",
                lw=1.6, label=r"DE (sign split)")
    a1.set_ylim(1e-4, 30)
    a1.set_xlim(-6, 6)
    a1.set_xlabel(r"move over the leave-one-out firm RMS, $u = x/\mathrm{RMS}_{f,-i}$")
    a1.set_ylabel("density (log scale)")
    a1.set_title("(a) pooled standardized moves", loc="left")
    a1.legend(loc="upper left", fontsize=6.0, ncol=2)
    # (b) per-firm share of positive moves against the binomial null
    f = F[(F["sample"] == "all") & (F["n"] >= MIN_FIRM_MLE)]
    sd = pool["all"]["firms"].get("sign_dispersion", {})
    pbar = sd.get("pbar", float(f["n_up"].sum() / f["n"].sum()))
    rng = np.random.default_rng(SEED_BOOT)
    sim = (rng.binomial(np.repeat(f["n"].to_numpy(), 200), pbar) / np.repeat(f["n"].to_numpy(), 200))
    bins = np.linspace(0, 1, 26)
    a2.hist(f["n_up"] / f["n"], bins=bins, density=True, color=vc.COLORS[0], alpha=0.55,
            label=f"firms with $n\\geq{MIN_FIRM_MLE}$ ({len(f):,})")
    a2.hist(sim, bins=bins, density=True, histtype="step", color="black", lw=1.0,
            label=rf"binomial, common $p={pbar:.3f}$")
    a2.set_xlabel(r"share of positive announcement moves $\hat p_E$")
    a2.set_ylabel("density across firms")
    a2.set_title("(b) asymmetry across firms", loc="left")
    a2.legend(loc="upper left", fontsize=6.3)
    return vc.save_fig(fig, "fig_est_moves.pdf", log)


def fig_premium(ev: pd.DataFrame, pm: dict, log: Log) -> Path:
    plt = vc.setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(vc.FIG_W, 2.9))
    d0 = ev[ev["in_sample"] & ev["dj_available"] & ev["z2"].notna()].copy()
    # (a) calibration of the implied announcement variance: deciles of sigma_J^Q
    d0["dec"] = pd.qcut(d0["dj_sigma_J2"].rank(method="first"), 10, labels=False)
    for k, smp in enumerate(("dev", "holdout")):
        d = d0[in_sample_mask(d0, smp)]
        g = d.groupby("dec").agg(J2=("dj_sigma_J2", "mean"), z2=("z2", "mean"))
        keep = (g["J2"] > 0) & (g["z2"] > 0)
        if (~keep).any():
            log(f"  fig_est_premium (a), {smp}: {int((~keep).sum())} decile(s) with a non-positive mean omitted "
                f"(log axes): " + ", ".join(f"decile {i + 1}: mean sJ2_Q {r.J2:.5f}, mean z2 {r.z2:.5f}"
                                            for i, r in g[~keep].iterrows()))
        g = g[keep]
        a1.plot(100 * np.sqrt(g["J2"]), 100 * np.sqrt(g["z2"]),
                marker=vc.MARKERS[k], color=vc.COLORS[k], label=SAMPLE_LABEL[smp].replace("--", "-"))
    lim = [2, 30]
    a1.plot(lim, lim, ":", color="black", lw=1.0, label="45-degree line")
    a1.set_xscale("log")
    a1.set_yscale("log")
    vc.plain_log_ticks(a1, [2, 5, 10, 20], "x", "{:g}")
    vc.plain_log_ticks(a1, [2, 5, 10, 20], "y", "{:g}")
    a1.set_xlim(*lim)
    a1.set_ylim(*lim)
    a1.set_xlabel(r"implied $\sqrt{\overline{\sigma_J^{2,Q}}}$ by decile (%)")
    a1.set_ylabel(r"realized $\sqrt{\overline{z^2}}$ (%)")
    a1.set_title("(a) implied vs realized, deciles", loc="left")
    a1.legend(loc="upper left", fontsize=6.3)
    # (b) ratio by VIX tercile (dev, holdout) and by year
    labs, xs = [], []
    for k, smp in enumerate(("dev", "holdout")):
        for t in (1, 2, 3):
            d = pm["by_vix"][smp][str(t)]
            if not d:
                continue
            x = t + (k - 0.5) * 0.25
            a2.errorbar([x], [d["ratio"]], yerr=[[d["ratio"] - d["lo"]], [d["hi"] - d["ratio"]]], fmt=vc.MARKERS[k],
                        color=vc.COLORS[k], capsize=2, label=SAMPLE_LABEL[smp].replace("--", "-") if t == 1 else None)
    yrs = list(pm["by_year"].keys())
    for j, y in enumerate(yrs):
        d = pm["by_year"][y]
        x = 4.5 + j * 0.55
        a2.errorbar([x], [d["ratio"]], yerr=[[d["ratio"] - d["lo"]], [d["hi"] - d["ratio"]]], fmt="D",
                    color=vc.COLORS[2], capsize=2, label="by year" if j == 0 else None)
    a2.axhline(1.0, color="black", ls=":", lw=1.0)
    a2.set_xticks([1, 2, 3] + [4.5 + j * 0.55 for j in range(len(yrs))])
    a2.set_xticklabels(["VIX low", "mid", "high"] + [f"'{y[2:]}" for y in yrs], fontsize=6.5)
    a2.set_ylabel(r"$\overline{\sigma_J^{2,Q}}/\overline{z^2}$ (90% CI)")
    a2.set_title("(b) premium ratio", loc="left")
    tops = [d["hi"] for smp in ("dev", "holdout") for d in pm["by_vix"][smp].values() if d] + [d["hi"] for d in pm["by_year"].values() if d]
    a2.set_ylim(top=1.3 * max(tops))
    a2.legend(loc="upper right", fontsize=6.3)
    return vc.save_fig(fig, "fig_est_premium.pdf", log)


# ----------------------------------------------------------------------------------------------------------------
# Macros
# ----------------------------------------------------------------------------------------------------------------
_NUMW = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight",
         9: "Nine", 10: "Ten", 12: "Twelve", 20: "Twenty", 40: "Forty", 80: "Eighty", 250: "TwoFifty",
         1000: "Thousand", 2520: "TwoFiveTwenty", 24: "TwentyFour", 72: "SeventyTwo"}
_YEARW = {2020: "Twenty", 2021: "TwentyOne", 2022: "TwentyTwo", 2023: "TwentyThree", 2024: "TwentyFour",
          2025: "TwentyFive"}


class Macros:
    def __init__(self) -> None:
        self.items: List[tuple] = []

    def add(self, name: str, value, desc: str) -> None:
        assert name.isalpha() and name.startswith("Est"), name
        assert name not in {n for n, _, _ in self.items}, name
        v = str(value)
        if len(v) > 1 and v[0] == "-" and v[1].isdigit():
            v = r"\ensuremath{-}" + v[1:]          # a minus sign in text and in math mode
        self.items.append((name, v, desc))

    def write(self, path: Path) -> None:
        lines = [f"% Written by {SCRIPT} -- do not edit by hand.  Numbers quoted in Section 6, from",
                 "% output/estimation_firms.json and output/estimation_mc.json.  Load once in main.tex:",
                 "%   \\InputIfFileExists{tables/est_macros}{}{}"]
        for n, v, d in self.items:
            lines.append(f"\\newcommand{{\\{n}}}{{{v}}}% {d}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def p1(x):
    return fnum(100 * x, 1)


def p2(x):
    return fnum(100 * x, 2)


def build_macros(M: Macros, pool: dict, pr: dict, pm: dict, F: pd.DataFrame, ex: dict) -> None:
    sl = {"dev": "Dev", "holdout": "Hold", "all": "All"}
    # (c) premium
    for s in SAMPLES:
        d = pm["overall"][s]
        M.add(f"EstPrem{sl[s]}", f"{d['ratio']:.2f}", f"premium ratio mean sJ2_Q / mean z2, {s}")
        M.add(f"EstPrem{sl[s]}Lo", f"{d['lo']:.2f}", f"5th percentile, {s}")
        M.add(f"EstPrem{sl[s]}Hi", f"{d['hi']:.2f}", f"95th percentile, {s}")
        M.add(f"EstPrem{sl[s]}N", f"{d['n']:,}", f"primary-sample events with both sJ2_Q and z2, {s}")
        M.add(f"EstPrem{sl[s]}SdRatio", f"{d['sd_ratio']:.2f}", f"square root of the premium ratio, {s}")
        M.add(f"EstPrem{sl[s]}NegShare", p1(d["share_J2_negative"]), f"percent of events with sJ2_Q < 0, {s}")
        for t, w in ((1, "Low"), (2, "Mid"), (3, "High")):
            v = pm["by_vix"][s][str(t)]
            if v:
                M.add(f"EstPremVix{w}{sl[s]}", f"{v['ratio']:.2f}", f"premium ratio, VIX tercile {t}, {s}")
                M.add(f"EstPremVix{w}{sl[s]}Lo", f"{v['lo']:.2f}", f"5th pct, VIX tercile {t}, {s}")
                M.add(f"EstPremVix{w}{sl[s]}Hi", f"{v['hi']:.2f}", f"95th pct, VIX tercile {t}, {s}")
            for key, nm in (("by_past_move", "Past"), ("by_price", "Price")):
                v = pm[key][s][str(t)]
                if v:
                    M.add(f"EstPrem{nm}{w}{sl[s]}", f"{v['ratio']:.2f}", f"premium ratio, {key} tercile {t}, {s}")
        h = pm["historical"][s]
        M.add(f"EstImplOverHist{sl[s]}", f"{h['implied_over_hist']['ratio']:.2f}", f"mean sJ2_Q / mean hist sJ2, {s}")
        M.add(f"EstHistOverReal{sl[s]}", f"{h['hist_over_realized']['ratio']:.2f}", f"mean hist sJ2 / mean z2, {s}")
        M.add(f"EstHistN{sl[s]}", f"{h['n']:,}", f"events in panel F (n_past >= 4), {s}")
        hs_ = pm["historical_screened"][s]
        for key, nm in (("implied_over_hist", "ImplOverHist"), ("hist_over_realized", "HistOverReal")):
            M.add(f"Est{nm}Screen{sl[s]}", f"{hs_[key]['ratio']:.2f}", f"{key} without flagged moves (events and prior sets), {s}")
            M.add(f"Est{nm}Screen{sl[s]}Lo", f"{hs_[key]['lo']:.2f}", f"5th pct, {key} without flagged moves, {s}")
            M.add(f"Est{nm}Screen{sl[s]}Hi", f"{hs_[key]['hi']:.2f}", f"95th pct, {key} without flagged moves, {s}")
        M.add(f"EstHistScreenN{sl[s]}", f"{hs_['n']:,}", f"events in the panel F rows without flagged moves, {s}")
        M.add(f"EstHistScreenAffected{sl[s]}", f"{pm['historical_screened']['n_events_with_flagged_prior_by_sample'][s]}",
              f"panel F events with the flagged move in their prior set, {s}")
        a = pm["abs_moves"][s]
        M.add(f"EstAbsReal{sl[s]}", p2(a["realized_abs"]), f"median realized |x| (%), {s}")
        M.add(f"EstAbsStraddle{sl[s]}", p2(a["straddle_implied"]), f"median ATM straddle / spot (%), {s}")
        M.add(f"EstAbsImplGauss{sl[s]}", p2(a["implied_gauss"]), f"median implied E|Z| Gaussian (%), {s}")
        M.add(f"EstAbsImplDE{sl[s]}", p2(a["implied_de"]), f"median implied E|Z| firm DE shape (%), {s}")
        M.add(f"EstAbsHist{sl[s]}", p2(a["hist_mean_abs"]), f"median historical mean |x| (%), {s}")
        M.add(f"EstAbsHistP{sl[s]}", p2(a["hist_de_P"]), f"median E|Z| of the Kou-SEJ-P law (%), {s}")
        M.add(f"EstAbsRatio{sl[s]}", f"{a['median_ratio_implied_over_hist']:.2f}", f"median implied/historical E|Z|, {s}")
        M.add(f"EstAbsN{sl[s]}", f"{a['n']:,}", f"events in the absolute-move comparison, {s}")
    for y, v in pm["by_year"].items():
        if v:
            M.add(f"EstPremYear{_YEARW[int(y)]}", f"{v['ratio']:.2f}", f"premium ratio, year {y}")
            M.add(f"EstPremYear{_YEARW[int(y)]}Lo", f"{v['lo']:.2f}", f"5th pct, year {y}")
            M.add(f"EstPremYear{_YEARW[int(y)]}Hi", f"{v['hi']:.2f}", f"95th pct, year {y}")
    M.add("EstPremDroppedZ", f"{pm['n_dropped_z2_missing']:,}", "dj_available events without sigma_hv (z2 missing)")
    # post-freeze, exploratory: clock, week clusters, placebos (Table est-premium-ts)
    ck, pl = pm["clock"], pm["placebo"]
    M.add("EstPremTrBelowPct", p1(ck["share_trading_below_calendar"]),
          "percent of events whose trading-clock sJ2_Q is below the calendar-clock one")
    M.add("EstPremTrRatioUpPct", p1(ck["share_ratio_T1_over_gap_trading_above_calendar"]),
          "percent of pairs whose T1/(T2-T1) is larger on the trading clock than on the calendar clock")
    M.add("EstPremGapCal", f"{ck['median_gap_calendar_days']:.0f}", "median calendar days between the two expirations")
    M.add("EstPremGapTr", f"{ck['median_gap_trading_days']:.0f}", "median trading days between the two expirations")
    for s in SAMPLES:
        t = sl[s]
        d = ck["overall"][s]
        M.add(f"EstPremTr{t}", f"{d['ratio']:.2f}", f"premium ratio on the trading clock, {s}")
        M.add(f"EstPremTr{t}Lo", f"{d['lo']:.2f}", f"5th pct, trading clock, {s}")
        M.add(f"EstPremTr{t}Hi", f"{d['hi']:.2f}", f"95th pct, trading clock, {s}")
        M.add(f"EstPremTr{t}NegShare", p1(d["share_J2_negative"]), f"percent of events with sJ2_Q < 0, trading clock, {s}")
        for clk, nm in (("calendar", ""), ("trading", "Tr")):
            w_ = ck["week_clusters"][clk][s]
            M.add(f"EstPrem{nm}Wk{t}Lo", f"{w_['lo']:.2f}", f"5th pct, announcement-week clusters, {clk} clock, {s}")
            M.add(f"EstPrem{nm}Wk{t}Hi", f"{w_['hi']:.2f}", f"95th pct, announcement-week clusters, {clk} clock, {s}")
            if not nm:
                M.add(f"EstPremWk{t}Weeks", f"{w_['n_weeks']:,}", f"announcement weeks, {s}")
            v = ck["vix_high_minus_low"][clk][s]
            M.add(f"EstPrem{nm}VixDiff{t}", f"{v['ratio']:.2f}", f"premium ratio top minus bottom VIX tercile, {clk} clock, {s}")
            M.add(f"EstPrem{nm}VixDiff{t}Lo", f"{v['lo']:.2f}", f"5th pct, top minus bottom VIX tercile, {clk} clock, {s}")
            M.add(f"EstPrem{nm}VixDiff{t}Hi", f"{v['hi']:.2f}", f"95th pct, top minus bottom VIX tercile, {clk} clock, {s}")
        for tt, w in ((1, "Low"), (2, "Mid"), (3, "High")):
            v = ck["by_vix"][s][str(tt)]
            if v:
                M.add(f"EstPremTrVix{w}{t}", f"{v['ratio']:.2f}", f"premium ratio, trading clock, VIX tercile {tt}, {s}")
                M.add(f"EstPremTrVix{w}{t}Lo", f"{v['lo']:.2f}", f"5th pct, trading clock, VIX tercile {tt}, {s}")
                M.add(f"EstPremTrVix{w}{t}Hi", f"{v['hi']:.2f}", f"95th pct, trading clock, VIX tercile {tt}, {s}")
        for key, nm in (("post", "Post"), ("bg", "Bg")):
            b = pl[key]
            M.add(f"EstPlac{nm}N{t}", f"{b['n_events'][s]:,}", f"events with placebo {key}, {s}")
            for clk, cn in (("calendar", ""), ("trading", "Tr")):
                v = b[clk][s]
                M.add(f"EstPlac{nm}{cn}{t}", f"{v['ratio']:.2f}", f"mean placebo {key} / mean z2, {clk} clock, {s}")
                M.add(f"EstPlac{nm}{cn}{t}Lo", f"{v['lo']:.2f}", f"5th pct, placebo {key}, {clk} clock, {s}")
                M.add(f"EstPlac{nm}{cn}{t}Hi", f"{v['hi']:.2f}", f"95th pct, placebo {key}, {clk} clock, {s}")
                M.add(f"EstPlac{nm}{cn}Pos{t}", p1(v["share_J2_positive"]), f"percent positive placebo {key}, {clk} clock, {s}")
                M.add(f"EstPlac{nm}{cn}R{t}", f"{b['R_same_events'][clk][s]['ratio']:.2f}",
                      f"premium ratio on the events of placebo {key}, {clk} clock, {s}")
                if key == "post":
                    for tt, w in ((1, "Low"), (2, "Mid"), (3, "High")):
                        v = b["by_vix"][clk][s][str(tt)]
                        if v:
                            M.add(f"EstPlac{nm}{cn}Vix{w}{t}", f"{v['ratio']:.2f}",
                                  f"placebo {key} / z2, {clk} clock, VIX tercile {tt}, {s}")
                    v = b["vix_high_minus_low"][clk][s]
                    M.add(f"EstPlac{nm}{cn}VixDiff{t}", f"{v['ratio']:.2f}", f"placebo {key}, top minus bottom VIX tercile, {clk} clock, {s}")
                    M.add(f"EstPlac{nm}{cn}VixDiff{t}Lo", f"{v['lo']:.2f}", f"5th pct, same, {s}")
                    M.add(f"EstPlac{nm}{cn}VixDiff{t}Hi", f"{v['hi']:.2f}", f"95th pct, same, {s}")
    M.add("EstPlacBgLag", f"{PLACEBO_LAG_TD}", "placebo 2: minimum trading days after d_post")
    M.add("EstPlacBgTol", f"{PLACEBO_TOL_DAYS}", "placebo 2: largest calendar-day distance to the event pair's maturities")
    sc = pm["screen"]
    M.add("EstScreenN", f"{len(sc['flagged'])}", "moves flagged by the data screen")
    M.add("EstScreenMult", f"{SCREEN_U:g}", "screen multiple of the leave-one-out firm RMS")
    M.add("EstScreenMinMoves", f"{MIN_FIRM_STD}", "firms with at least this many primary-sample moves are screened")
    if sc["flagged"]:
        f0 = sc["flagged"][0]
        M.add("EstScreenFirstSym", f0["symbol"], "ticker of the first flagged move")
        M.add("EstScreenFirstDate", f0["E"], "announcement date of the first flagged move")
        M.add("EstScreenFirstMove", f"{f0['x']:.3f}", "log move of the first flagged event")
    for s in SAMPLES:
        d = sc["screened"][s]
        M.add(f"EstPremScreen{sl[s]}", f"{d['ratio']:.2f}", f"premium ratio without flagged moves, {s}")
        M.add(f"EstPremScreen{sl[s]}Lo", f"{d['lo']:.2f}", f"5th pct without flagged moves, {s}")
        M.add(f"EstPremScreen{sl[s]}Hi", f"{d['hi']:.2f}", f"95th pct without flagged moves, {s}")
        for t, w in ((1, "Low"), (2, "Mid"), (3, "High")):
            v = sc["screened_by_vix"][s][str(t)]
            if v:
                M.add(f"EstPremScreenVix{w}{sl[s]}", f"{v['ratio']:.2f}", f"premium ratio without flagged moves, VIX tercile {t}, {s}")
                M.add(f"EstPremScreenVix{w}{sl[s]}Lo", f"{v['lo']:.2f}", f"5th pct, without flagged moves, VIX tercile {t}, {s}")
                M.add(f"EstPremScreenVix{w}{sl[s]}Hi", f"{v['hi']:.2f}", f"95th pct, without flagged moves, VIX tercile {t}, {s}")
    for y, v in sc["screened_by_year"].items():
        if v:
            M.add(f"EstPremScreenYear{_YEARW[int(y)]}", f"{v['ratio']:.2f}", f"premium ratio without flagged moves, {y}")
    # (a) pooled moves
    for s in SAMPLES:
        r = pool[s]
        M.add(f"EstMovesN{sl[s]}", f"{r['n']:,}", f"primary-sample events with a move, {s}")
        M.add(f"EstMovesFirms{sl[s]}", f"{r['n_firms']:,}", f"firms, {s}")
        M.add(f"EstMovesUp{sl[s]}", p1(r["share_up"]), f"percent positive moves, {s}")
        M.add(f"EstMovesMeanUp{sl[s]}", p2(r["mean_up"]), f"mean up move (%), {s}")
        M.add(f"EstMovesMeanDown{sl[s]}", p2(r["mean_down"]), f"mean down move (%), {s}")
        M.add(f"EstMovesMeanAbs{sl[s]}", p2(r["mean_abs"]), f"mean |x| (%), {s}")
        M.add(f"EstMovesRMS{sl[s]}", p2(r["rms"]), f"RMS of x (%), {s}")
        M.add(f"EstMovesSJc{sl[s]}", p2(r["sJ_corrected"]), f"sqrt mean z2 (%), {s}")
        M.add(f"EstMovesDiffShare{sl[s]}", p1(r["diffusion_share"]), f"diffusion share of mean x2 (%), {s}")
        M.add(f"EstMovesNoSigma{sl[s]}", f"{r['n'] - r['n_diffusion']:,}", f"moves without sigma_hv, left out of the corrected sigma_J, {s}")
        M.add(f"EstFirmsSigmaFilled{sl[s]}", f"{r['firms']['n_moves_sigma_filled']:,}", f"moves whose sigma_hv takes the firm median in the per-firm laws, {s}")
        st = r["std"]
        M.add(f"EstStdKurt{sl[s]}", f"{st['exkurt']:.2f}", f"excess kurtosis of firm-standardized moves, {s}")
        M.add(f"EstStdSkew{sl[s]}", f"{st['skew']:.2f}", f"skewness of firm-standardized moves, {s}")
        M.add(f"EstStdNu{sl[s]}", f"{st['fits']['t']['nu']:.1f}", f"ML t degrees of freedom, standardized, {s}")
        M.add(f"EstStdLapGain{sl[s]}", f"{st['fits']['laplace']['per_event_vs_gauss']:.3f}", f"Laplace minus Gaussian log-lik per event, {s}")
        M.add(f"EstStdTGain{sl[s]}", f"{st['fits']['t']['per_event_vs_gauss']:.3f}", f"t minus Gaussian log-lik per event, {s}")
        M.add(f"EstStdDEGain{sl[s]}", f"{st['fits']['de_sign_split']['per_event_vs_gauss']:.3f}", f"DE minus Gaussian log-lik per event, {s}")
        M.add(f"EstStdDENGain{sl[s]}", f"{st['fits']['de_with_diffusion_mle']['per_event_vs_gauss']:.3f}", f"DE-with-diffusion MLE minus Gaussian, {s}")
        M.add(f"EstStdUpDown{sl[s]}", f"{st['mean_up_over_mean_down']:.3f}", f"mean up / mean down standardized move, {s}")
        M.add(f"EstStdTail{sl[s]}", p2(st["share_abs_gt3"]), f"percent |u| > 3, {s}")
        fm = r["firms"]
        M.add(f"EstFirmsAIC{sl[s]}N", f"{fm['n_firms']:,}", f"firms in the AIC comparison, {s}")
        M.add(f"EstFirmsAIC{sl[s]}Min", f"{fm['threshold']}", f"minimum events per firm for AIC/MLE, {s}")
        for k, w in (("DE", "DE"), ("Gaussian", "Gauss"), ("t4", "T")):
            M.add(f"EstFirmsAIC{w}{sl[s]}", fnum(100 * fm["aic_share"][k], 0), f"percent of firms where AIC picks {k}, {s}")
            M.add(f"EstFirmsAICOne{w}{sl[s]}", fnum(100 * fm["aic_share"][k], 1),
                  f"percent of firms where AIC picks {k}, one decimal, {s}")
        if fm.get("aic_sim"):
            a_ = fm["aic_sim"]
            M.add(f"EstFirmsAICMedN{sl[s]}", f"{fm['median_n']:.0f}", f"median number of announcements of the AIC firms, {s}")
            M.add(f"EstFirmsSimDiffShare{sl[s]}", p1(a_["median_diffusion_share"]),
                  f"median diffusion share of the AIC firms (%), {s}")
            for tn, tw in (("DE", "DEtrue"), ("Gaussian", "Gtrue")):
                for k, w in (("DE", "DE"), ("Gaussian", "Gauss"), ("t4", "T")):
                    M.add(f"EstFirmsSim{tw}{w}{sl[s]}", fnum(100 * a_["picks"][tn][k], 1),
                          f"firm-matched simulation: AIC picks {k} when {tn} is true (%), {s}")
        if fm.get("median_eta1_ml") is not None:
            M.add(f"EstFirmsEtaOneCF{sl[s]}", f"{fm['median_eta1_cf']:.1f}", f"median eta1 pricing estimator, {s}")
            M.add(f"EstFirmsEtaTwoCF{sl[s]}", f"{fm['median_eta2_cf']:.1f}", f"median eta2 pricing estimator, {s}")
            M.add(f"EstFirmsEtaOneML{sl[s]}", f"{fm['median_eta1_ml']:.1f}", f"median eta1 MLE with diffusion, {s}")
            M.add(f"EstFirmsEtaTwoML{sl[s]}", f"{fm['median_eta2_ml']:.1f}", f"median eta2 MLE with diffusion, {s}")
            M.add(f"EstFirmsMLN{sl[s]}", f"{fm['n_mle']:,}", f"firms with the DE-with-diffusion MLE, {s}")
            M.add(f"EstFirmsMLInterior{sl[s]}", f"{fm['n_mle_interior']:,}", f"firms with an interior MLE, {s}")
            M.add(f"EstFirmsMLBound{sl[s]}", p1(fm["share_ml_at_bound"]), f"percent of MLEs on a bound, {s}")
            M.add(f"EstFirmsSdCorr{sl[s]}", f"{fm['corr_sd_cf_ml']:.2f}", f"corr of sd(Z): pricing estimator vs MLE, {s}")
        if fm.get("sign_dispersion"):
            M.add(f"EstSignDisp{sl[s]}", f"{fm['sign_dispersion']['var_ratio']:.2f}", f"dispersion ratio of p_E across firms, {s}")
            M.add(f"EstSignDispP{sl[s]}", f"{fm['sign_dispersion']['p_value']:.2f}", f"chi2 homogeneity p-value, {s}")
            M.add(f"EstSignPbar{sl[s]}", f"{fm['sign_dispersion']['pbar']:.3f}", f"common share of positive moves, {s}")
    # (b) predictive
    for s in SAMPLES:
        for k in LAW_KEYS:
            r = pr["samples"][s].get(k, {})
            if r.get("mean_ls") is None:
                continue
            nm = {"G": "Gauss", "T": "T", "T4": "Tfour", "LAP": "Lap", "DE": "DE", "GP": "GaussP", "DEP": "DEP",
                  "TPOOL": "TPool", "DEPOOL": "DEPool", "DEPPOOL": "DEPPool", "QG": "QGauss", "QDE": "QDE"}[k]
            M.add(f"EstPred{nm}{sl[s]}", f"{r['mean_ls']:.3f}", f"mean log score, {k}, {s}")
            M.add(f"EstPred{nm}{sl[s]}Cov", fnum(100 * r["cov90"], 1), f"90% interval coverage (%), {k}, {s}")
            if k != "G":
                M.add(f"EstPred{nm}{sl[s]}Diff", f"{r['diff_vs_gauss']:+.3f}", f"log score minus Gaussian, {k}, {s}")
                M.add(f"EstPred{nm}{sl[s]}DiffLo", f"{r['lo']:+.3f}", f"5th pct, {k}, {s}")
                M.add(f"EstPred{nm}{sl[s]}DiffHi", f"{r['hi']:+.3f}", f"95th pct, {k}, {s}")
                M.add(f"EstPred{nm}{sl[s]}MedDiff", f"{r['median_diff_vs_gauss']:+.3f}",
                      f"median per-event log score minus Gaussian, {k}, {s}")
                M.add(f"EstPred{nm}{sl[s]}Better", fnum(100 * r["share_better_than_gauss"], 1),
                      f"percent of events with a higher log score than Gaussian, {k}, {s}")
            if k in ("DEP", "DEPPOOL", "QG", "QDE") and r.get("diff_vs_gauss_corrected"):
                q = r["diff_vs_gauss_corrected"]
                M.add(f"EstPred{nm}{sl[s]}VsGP", f"{q['mean']:+.3f}", f"log score minus corrected Gaussian, {k}, {s}")
                M.add(f"EstPred{nm}{sl[s]}VsGPLo", f"{q['lo']:+.3f}", f"5th pct, {k}, {s}")
                M.add(f"EstPred{nm}{sl[s]}VsGPHi", f"{q['hi']:+.3f}", f"95th pct, {k}, {s}")
            if k == "QG" and r.get("diff_vs_T4"):
                q = r["diff_vs_T4"]
                M.add(f"EstPred{nm}{sl[s]}VsTfour", f"{q['mean']:+.3f}", f"option-implied Gaussian minus Student t4, {s}")
                M.add(f"EstPred{nm}{sl[s]}VsTfourLo", f"{q['lo']:+.3f}", f"5th pct, {s}")
                M.add(f"EstPred{nm}{sl[s]}VsTfourHi", f"{q['hi']:+.3f}", f"95th pct, {s}")
            if k == "DEPPOOL" and r.get("diff_vs_DEP"):
                q = r["diff_vs_DEP"]
                M.add(f"EstPred{nm}{sl[s]}VsDEP", f"{q['mean']:+.3f}", f"pooled-shape minus firm-shape Kou-SEJ-P law, {s}")
                M.add(f"EstPred{nm}{sl[s]}VsDEPLo", f"{q['lo']:+.3f}", f"5th pct, {s}")
                M.add(f"EstPred{nm}{sl[s]}VsDEPHi", f"{q['hi']:+.3f}", f"95th pct, {s}")
        M.add(f"EstPredN{sl[s]}", f"{pr['samples'][s]['G']['n']:,}", f"events in the predictive comparison, {s}")
        M.add(f"EstPredScreened{sl[s]}", f"{pr['samples'][s]['G'].get('n_screened_prior', 0)}",
              f"evaluated events whose prior set lost a flagged move, {s}")
        g = pr["samples"][s].get("DE", {}).get("degenerate")
        if g:
            M.add(f"EstPredDEDegenN{sl[s]}", f"{g['n_rate_above']}", f"events with a sign-split rate above {DEGEN_RATE:g}, {s}")
            M.add(f"EstPredDEDegenMaxRate{sl[s]}", r"\ensuremath{" + vc.fsci(g["max_rate"], 1).strip("$") + "}", f"largest sign-split rate, {s}")
            M.add(f"EstPredDEWorst{sl[s]}", f"{g['worst_diff']:,.0f}", f"worst per-event log score difference vs Gaussian, DE, {s}")
            M.add(f"EstPredDEWorstShare{sl[s]}", f"{g['worst_contribution_to_mean']:+.3f}", f"worst event's contribution to the mean difference, {s}")
            M.add(f"EstPredDEDiffNoDegen{sl[s]}", f"{g['mean_diff_without_big']:+.3f}", f"mean difference vs Gaussian without the near-degenerate fits, {s}")
            M.add(f"EstPredDEScoreNoDegen{sl[s]}", f"{g['mean_ls_without_big']:.3f}", f"mean DE log score without the near-degenerate fits, {s}")
            M.add(f"EstPredGaussScoreNoDegen{sl[s]}", f"{g['mean_ls_gauss_without_big']:.3f}", f"mean Gaussian log score on the same events, {s}")
    ps = ex.get("pooled_shapes", {})
    if ps:
        M.add("EstPoolNuMin", f"{ps['nu_min']:.1f}", "smallest quarterly pooled t degree of freedom")
        M.add("EstPoolNuMax", f"{ps['nu_max']:.1f}", "largest quarterly pooled t degree of freedom")
        M.add("EstPoolQuarters", f"{ps['n_quarters']}", "quarters with a pooled shape")
        M.add("EstPoolFirst", ps["first_quarter"], "first quarter with a pooled shape")
    M.add("EstTopN", f"{ex['n_top']}", "firms in the firm table")
    M.add("EstFirmsSimReps", f"{AIC_SIM_REPS}", "simulated samples per firm in the firm-matched AIC simulation")


def mc_macros(M: Macros, J: Optional[dict]) -> None:
    """Numbers of the Monte Carlo study (output/estimation_mc.json) that Section 6 quotes."""
    if not J:
        return
    th, de, te, mle = J["threshold"], J["delaw"], J["twoexp"], J.get("mle")
    M.add("EstMCFast", "yes" if J.get("fast") else "no", "whether estimation_mc.json comes from a --fast run")
    lim = th["gaussian_null_limits"]
    M.add("EstThReps", f"{th['replications']:,}", "replications, threshold study")
    M.add("EstThLamInf", f"{lim['lam_per_day']:.3f}", "large-sample limit of lambda_hat on jump-free data, per day")
    M.add("EstThLamInfYear", f"{lim['lam_per_year']:.1f}", "same, per year")
    M.add("EstThEtaInf", f"{lim['eta']:.1f}", "large-sample limit of eta_hat, Gaussian null")
    M.add("EstThVarRatioInf", f"{lim['var_ratio']:.2f}", "large-sample variance ratio, Gaussian null")
    M.add("EstThVolRatioInf", f"{lim['vol_ratio']:.2f}", "large-sample volatility ratio, Gaussian null")
    M.add("EstThEZ", f"{lim['E_Z_given_Z_gt_1']:.3f}", "E[Z | Z > 1]")
    M.add("EstThJumpEvery", f"{lim['one_jump_every_days']:.2f}", "one flagged jump every ... days on jump-free data")
    for n in (80, 2520):
        g = th["results"]["gauss"][str(n)]
        k = th["results"]["kou"][str(n)]
        w = _NUMW[n]
        M.add(f"EstThGaussLam{w}", f"{g['lam']['mean']:.3f}", f"mean lambda_hat, Gaussian design, n={n}")
        M.add(f"EstThGaussVarRatio{w}", f"{g['var_ratio']['mean']:.2f}", f"mean variance ratio, Gaussian design, n={n}")
        M.add(f"EstThKouLam{w}", f"{k['lam']['mean']:.3f}", f"mean lambda_hat, Kou design, n={n}")
        M.add(f"EstThKouEtaOne{w}", f"{k['eta1']['mean']:.1f}", f"mean eta1_hat, Kou design, n={n}")
        M.add(f"EstThKouEtaTwo{w}", f"{k['eta2']['mean']:.1f}", f"mean eta2_hat, Kou design, n={n}")
        M.add(f"EstThKouSigma{w}", f"{k['sigma']['mean']:.3f}", f"mean sigma_hat, Kou design, n={n}")
        M.add(f"EstThKouVarRatio{w}", f"{k['var_ratio']['mean']:.2f}", f"mean variance ratio, Kou design, n={n}")
    a = th["results"]["announce"]["80"]
    M.add("EstThAnnLam", f"{a['lam']['mean']:.3f}", "mean lambda_hat, 72 Gaussian + 8 announcement days")
    M.add("EstThAnnLamLo", f"{a['lam']['p05']:.3f}", "5th pct")
    M.add("EstThAnnLamHi", f"{a['lam']['p95']:.3f}", "95th pct")
    M.add("EstThAnnEventShare", fnum(100 * a["share_flagged_that_are_events"], 0), "percent of flagged days that are announcement days")
    M.add("EstThAnnEventsFlagged", fnum(100 * a["share_events_flagged"], 0), "percent of announcement days flagged")
    M.add("EstThAnnVarRatio", f"{a['var_ratio']['mean']:.2f}", "mean variance ratio, announcement design")
    M.add("EstThKouTotalVol", f"{th['designs']['kou']['true_total_vol_annual']:.3f}", "true total volatility, Kou design")
    if mle:
        M.add("EstMleNfft", f"{mle['nfft']:,}", "FFT grid points of the likelihood")
        for n in (80, 250, 1000, 2520):
            d = mle["kou"][str(n)]
            w = {80: "Eighty", 250: "TwoFifty", 1000: "Thousand", 2520: "TwoFiveTwenty"}[n]
            P = d["params"]
            M.add(f"EstMleReps{w}", f"{d['replications']}", f"MLE replications, n={n}")
            M.add(f"EstMleLamMed{w}", f"{P['lam']['p50']:.1f}", f"median lambda_hat per year, n={n}")
            M.add(f"EstMleLamLo{w}", f"{P['lam']['p05']:.1f}", f"5th pct lambda_hat, n={n}")
            M.add(f"EstMleLamHi{w}", f"{P['lam']['p95']:.1f}", f"95th pct lambda_hat, n={n}")
            M.add(f"EstMleSigmaMed{w}", f"{P['sigma']['p50']:.3f}", f"median sigma_hat, n={n}")
            M.add(f"EstMleEtaOneMed{w}", f"{P['eta1']['p50']:.1f}", f"median eta1_hat, n={n}")
            M.add(f"EstMleEtaTwoMed{w}", f"{P['eta2']['p50']:.1f}", f"median eta2_hat, n={n}")
            M.add(f"EstMleLamSE{w}", fnum(P["lam"]["median_se_over_truth"], 2), f"median SE/truth of lambda, n={n}")
            M.add(f"EstMleLamMCsd{w}", fnum(P["lam"]["mc_sd_over_truth"], 2), f"MC sd/truth of lambda, n={n}")
            M.add(f"EstMleJumpShare{w}", f"{d['derived']['jump_var_share']['p50']:.3f}", f"median jump share of variance, n={n}")
            M.add(f"EstMleTotVol{w}", f"{d['derived']['total_vol_annual']['p50']:.4f}", f"median total vol, n={n}")
            M.add(f"EstMleHessOK{w}", fnum(100 * d["diagnostics"]["share_hessian_ok"], 1), f"percent Hessian invertible, n={n}")
            M.add(f"EstMleAtLamBound{w}", fnum(100 * d["diagnostics"]["share_at_lam_bound"], 1), f"percent at lambda bound, n={n}")
            dg = d["diagnostics"]
            M.add(f"EstMleAtSigmaBound{w}", fnum(100 * dg["share_at_sigma_lower_bound"], 1), f"percent with sigma_hat at its lower bound, n={n}")
            if "share_any_bound" in dg:
                M.add(f"EstMleAnyBound{w}", fnum(100 * dg["share_any_bound"], 1), f"percent with any estimate on a bound, n={n}")
                M.add(f"EstMleHessFail{w}", f"{dg['n_hessian_not_invertible']}", f"samples without an invertible Hessian, n={n}")
                M.add(f"EstMleHessFailBound{w}", f"{dg['n_hessian_not_invertible_on_bound']}", f"of which with an estimate on a bound, n={n}")
        tr = mle["kou"]["2520"]["derived"]
        M.add("EstMleJumpShareTrue", f"{tr['jump_var_share']['truth']:.3f}", "true jump share of variance")
        M.add("EstMleTotVolTrue", f"{tr['total_vol_annual']['truth']:.4f}", "true total volatility")
        for n in (250, 2520):
            d = mle["ridge"][str(n)]
            w = {250: "TwoFifty", 2520: "TwoFiveTwenty"}[n]
            M.add(f"EstRidgeLamMed{w}", f"{d['lam']['p50']:.0f}", f"median lambda_hat on jump-free data, n={n}")
            M.add(f"EstRidgeLamLo{w}", f"{d['lam']['p05']:.1f}", f"5th pct, n={n}")
            M.add(f"EstRidgeAtBound{w}", fnum(100 * d["share_at_lam_bound"], 0), f"percent at the lambda bound, n={n}")
            M.add(f"EstRidgeLamBig{w}", fnum(100 * d["share_lam_gt_252"], 0), f"percent lambda_hat > 252, n={n}")
            M.add(f"EstRidgeJumpShare{w}", f"{d['jump_var_share']['p50']:.3f}", f"median jump share, jump-free, n={n}")
            M.add(f"EstRidgeJumpShareHi{w}", f"{d['jump_var_share']['p95']:.3f}", f"95th pct jump share, n={n}")
            M.add(f"EstRidgeTotVol{w}", f"{d['total_vol_over_true']['p50']:.4f}", f"median total vol / truth, n={n}")
            M.add(f"EstRidgeTotVolLo{w}", f"{d['total_vol_over_true']['p05']:.4f}", f"5th pct total vol / truth, n={n}")
            M.add(f"EstRidgeTotVolHi{w}", f"{d['total_vol_over_true']['p95']:.4f}", f"95th pct total vol / truth, n={n}")
            M.add(f"EstRidgeLR{w}", f"{d['lr_vs_gaussian']['p50']:.2f}", f"median LR statistic vs Gaussian, n={n}")
            M.add(f"EstRidgeLRsmall{w}", fnum(100 * d["share_lr_lt_2"], 0), f"percent LR < 2, n={n}")
        pr_ = mle.get("profile")
        if pr_:
            M.add("EstProfileRange", f"{pr_['range_of_profile_median']:.2f}", "median range of the profile log-likelihood")
    for n in (8, 12, 20, 40):
        d = de["clean"][str(n)]
        c = de["contaminated"][str(n)]
        w = _NUMW[n]
        # rates: the unconditional mean and variance are infinite (delaw.moments_note); every rate macro states
        # its conditioning: Cond = mean given n+- >= 2 (bias) or n+- >= 3 (sd, RMSE), Exact = exact clean value
        e1, e2, u1 = d["eta1"], d["eta2"], d["eta1"]["unbiased"]
        M.add(f"EstDeEtaOneBiasCond{w}", fnum(100 * e1["rel_bias_given_k2"], 1), f"relative bias eta1 MLE given n+ >= 2, MC (%), n={n}")
        M.add(f"EstDeEtaOneBiasExact{w}", fnum(100 * e1["exact"]["rel_bias_given_k2"], 1), f"exact relative bias eta1 MLE given n+ >= 2 (%), n={n}")
        M.add(f"EstDeEtaOneBiasMed{w}", fnum(100 * e1["rel_bias_median"], 1), f"median relative bias eta1 MLE (%), n={n}")
        M.add(f"EstDeEtaTwoBiasCond{w}", fnum(100 * e2["rel_bias_given_k2"], 1), f"relative bias eta2 MLE given n- >= 2, MC (%), n={n}")
        M.add(f"EstDeEtaTwoBiasExact{w}", fnum(100 * e2["exact"]["rel_bias_given_k2"], 1), f"exact relative bias eta2 MLE given n- >= 2 (%), n={n}")
        M.add(f"EstDeEtaOneBiasUCond{w}", fnum(100 * u1["rel_bias_given_k2"], 1), f"relative bias of the corrected eta1 given n+ >= 2, MC (%), n={n}")
        M.add(f"EstDeEtaOneBiasUMed{w}", fnum(100 * u1["rel_bias_median"], 1), f"median relative bias of the corrected eta1 (%), n={n}")
        M.add(f"EstDeSdBias{w}", fnum(100 * d["sdZ"]["rel_bias"], 1), f"relative bias sd(Z) (%), n={n}")
        M.add(f"EstDeEtaOneSdCond{w}", fnum(e1["sd_over_truth_given_k3"], 2), f"MC sd/truth eta1 MLE given n+ >= 3, n={n}")
        M.add(f"EstDeEtaOneSdExact{w}", fnum(e1["exact"]["sd_over_truth_given_k3"], 2), f"exact sd/truth eta1 MLE given n+ >= 3, n={n}")
        M.add(f"EstDeEtaOneSdUCond{w}", fnum(u1["sd_over_truth_given_k3"], 2), f"MC sd/truth corrected eta1 given n+ >= 3, n={n}")
        M.add(f"EstDeEtaOneSdUExact{w}", fnum(u1["exact"]["sd_over_truth_given_k3"], 2), f"exact sd/truth corrected eta1 given n+ >= 3, n={n}")
        M.add(f"EstDeShareKleOne{w}", fnum(100 * e1["share_k_le_1"], 1), f"percent of samples with n+ <= 1, n={n}")
        M.add(f"EstDeShareKleTwo{w}", fnum(100 * e1["share_k_le_2"], 1), f"percent of samples with n+ <= 2, n={n}")
        M.add(f"EstDeProbKleOne{w}", fnum(100 * e1["exact"]["P_k_le_1"], 1), f"exact P(n+ <= 1) (%), n={n}")
        M.add(f"EstDeProbKleTwo{w}", fnum(100 * e1["exact"]["P_k_le_2"], 1), f"exact P(n+ <= 2) (%), n={n}")
        M.add(f"EstDeSigJSd{w}", f"{d['sigmaJ2_rms']['mc_sd_over_truth']:.2f}", f"MC sd/truth of sigma_J^2 = mean z^2, n={n}")
        M.add(f"EstDeCovWald{w}", fnum(100 * d["eta1"]["coverage_wald_90"], 1), f"Wald coverage eta1 (%), n={n}")
        M.add(f"EstDeCovExact{w}", fnum(100 * d["eta1"]["coverage_exact_90"], 1), f"exact coverage eta1 (%), n={n}")
        M.add(f"EstDeCovP{w}", fnum(100 * d["p"]["coverage_exact_90"], 1), f"Clopper-Pearson coverage p (%), n={n}")
        M.add(f"EstDeContSdNaive{w}", fnum(100 * c["sdZ"]["rel_bias"], 1), f"contaminated sd(Z) bias, naive (%), n={n}")
        M.add(f"EstDeContSdCorr{w}", fnum(100 * c["corrected"]["sdZ"]["rel_bias"], 1), f"contaminated sd(Z) bias, corrected (%), n={n}")
        M.add(f"EstDeContSigNaive{w}", fnum(100 * c["naive_sigmaJ2"]["rel_bias"], 1), f"contaminated sigma_J^2 bias, naive (%), n={n}")
        M.add(f"EstDeContSigCorr{w}", fnum(100 * c["corrected"]["sigmaJ2"]["rel_bias"], 1), f"contaminated sigma_J^2 bias, corrected (%), n={n}")
        M.add(f"EstDeContEtaOneNaiveCond{w}", fnum(100 * c["eta1"]["rel_bias_given_k2"], 1), f"contaminated eta1 bias given n+ >= 2, naive (%), n={n}")
        M.add(f"EstDeContEtaOneCorrCond{w}", fnum(100 * c["corrected"]["eta1"]["rel_bias_given_k2"], 1), f"contaminated eta1 bias given n+ >= 2, corrected (%), n={n}")
        M.add(f"EstDeContEtaOneNaiveMed{w}", fnum(100 * c["eta1"]["rel_bias_median"], 1), f"contaminated eta1 median relative bias, naive (%), n={n}")
        M.add(f"EstDeContEtaOneCorrMed{w}", fnum(100 * c["corrected"]["eta1"]["rel_bias_median"], 1), f"contaminated eta1 median relative bias, corrected (%), n={n}")
        a_ = de["aic"][str(n)]
        M.add(f"EstAicDEtrueDE{w}", fnum(100 * a_["DE"]["DE"], 1), f"AIC picks DE when DE is true (%), n={n}")
        M.add(f"EstAicDEtrueGauss{w}", fnum(100 * a_["DE"]["Gaussian"], 1), f"AIC picks Gaussian when DE is true (%), n={n}")
        M.add(f"EstAicDEtrueT{w}", fnum(100 * a_["DE"]["t4"], 1), f"AIC picks t4 when DE is true (%), n={n}")
        M.add(f"EstAicGtrueGauss{w}", fnum(100 * a_["Gaussian"]["Gaussian"], 1), f"AIC picks Gaussian when Gaussian is true (%), n={n}")
        M.add(f"EstAicGtrueDE{w}", fnum(100 * a_["Gaussian"]["DE"], 1), f"AIC picks DE when Gaussian is true (%), n={n}")
        M.add(f"EstAicGtrueT{w}", fnum(100 * a_["Gaussian"]["t4"], 1), f"AIC picks t4 when Gaussian is true (%), n={n}")
    M.add("EstDeReps", f"{de['replications']:,}", "replications, DE-law study")
    M.add("EstDeNoiseShare", fnum(100 * de["contamination"]["noise_var_over_m2"], 0), "diffusion noise as percent of E Z^2")
    for sj in (0.04, 0.06, 0.08, 0.10):
        r = te["results"][f"{sj:g}"]
        wsj = {0.04: "Four", 0.06: "Six", 0.08: "Eight", 0.10: "Ten"}[sj]
        for s in (0.05, 0.10, 0.20):
            q = r["spreads"][f"{s:g}"]
            ws = {0.05: "Five", 0.10: "Ten", 0.20: "Twenty"}[s]
            M.add(f"EstTwoSE{wsj}{ws}", fnum(100 * q["1 quote"]["sigma_J2"]["rel_se"], 0), f"SE of sigma_J^2 / truth (%), sJ={sj}, spread={s}")
            M.add(f"EstTwoNeg{wsj}{ws}", fnum(100 * q["1 quote"]["sigma_J2"]["share_negative"], 1), f"percent negative sigma_J^2, sJ={sj}, spread={s}")
            M.add(f"EstTwoSETwo{wsj}{ws}", fnum(100 * q["2 quotes"]["sigma_J2"]["rel_se"], 0), f"SE/truth with 2 quotes (%), sJ={sj}, spread={s}")
            M.add(f"EstTwoBias{wsj}{ws}", fnum(100 * q["1 quote"]["sigma_J2"]["rel_bias"], 1), f"relative bias of sigma_J^2 (%), sJ={sj}, spread={s}")
    M.add("EstTwoReps", f"{te['replications']:,}", "replications, two-expiry study")
    rm = J.get("rmse")
    if rm:
        for n in (8, 12, 20, 40):
            d = rm["delaw"][str(n)]
            w = _NUMW[n]
            M.add(f"EstRmseDeEtaOneCond{w}", fnum(100 * d["eta1_given_k3"], 0), f"RMSE/truth of eta1 MLE given n+ >= 3, MC (%), n={n}")
            M.add(f"EstRmseDeEtaOneExact{w}", fnum(100 * d["eta1_given_k3_exact"], 0), f"exact RMSE/truth of eta1 MLE given n+ >= 3 (%), n={n}")
            M.add(f"EstRmseDeEtaOneUCond{w}", fnum(100 * d["eta1_unbiased_given_k3"], 0), f"RMSE/truth of the corrected eta1 given n+ >= 3, MC (%), n={n}")
            M.add(f"EstRmseDeEtaOneUExact{w}", fnum(100 * d["eta1_unbiased_given_k3_exact"], 0), f"exact RMSE/truth of the corrected eta1 given n+ >= 3 (%), n={n}")
            M.add(f"EstRmseDeSd{w}", fnum(100 * d["sdZ"], 0), f"RMSE/truth of sd(Z) (%), n={n}")
            M.add(f"EstRmseDeSigJ{w}", fnum(100 * d["sigmaJ2"], 0), f"RMSE/truth of sigma_J^2 = mean z^2 (%), n={n}")
        if rm.get("mle"):
            for n in (80, 250, 1000, 2520):
                d = rm["mle"][str(n)]
                w = {80: "Eighty", 250: "TwoFifty", 1000: "Thousand", 2520: "TwoFiveTwenty"}[n]
                M.add(f"EstRmseMleLam{w}", fnum(100 * d["lam"], 0), f"RMSE/truth of lambda_hat (%), n={n}")
                M.add(f"EstRmseMleSigma{w}", fnum(100 * d["sigma"], 0), f"RMSE/truth of sigma_hat (%), n={n}")
                M.add(f"EstRmseMleTotVol{w}", fnum(100 * d["total_vol"], 1), f"RMSE/truth of total vol (%), n={n}")
        for sj in (0.04, 0.06, 0.08, 0.10):
            wsj = {0.04: "Four", 0.06: "Six", 0.08: "Eight", 0.10: "Ten"}[sj]
            for s in (0.05, 0.10, 0.20):
                ws = {0.05: "Five", 0.10: "Ten", 0.20: "Twenty"}[s]
                q = rm["twoexp"][f"{sj:g}"][f"{s:g}"]["1 quote"]
                M.add(f"EstRmseTwo{wsj}{ws}", fnum(100 * q["sigma_J2_rel"], 0), f"RMSE/truth of sigma_J^2 (%), sJ={sj}, spread={s}")
        for n in (80, 2520):
            k = rm["threshold"][str(n)]
            M.add(f"EstRmseThKouLam{_NUMW[n]}", fnum(100 * k["kou"]["lam_rel"], 0), f"RMSE/truth of lambda_hat, Kou design (%), n={n}")
            M.add(f"EstRmseThKouSigma{_NUMW[n]}", fnum(100 * k["kou"]["sigma_rel"], 0), f"RMSE/truth of sigma_hat, Kou design (%), n={n}")


def check_macro_clashes(path: Path, log: Log) -> dict:
    import re
    mine = {n for n in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", path.read_text(encoding="utf-8"))}
    clashes = {}
    files = [vc.PAPER / "sections" / "notation.tex", vc.PAPER / "main.tex"] + sorted(vc.TABLES.glob("*macros*.tex"))
    for f in files:
        if f.resolve() == path.resolve() or not f.exists():
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        defs = set(re.findall(r"\\(?:newcommand|providecommand|renewcommand|def)\*?\{?\\([A-Za-z]+)", txt))
        defs |= set(re.findall(r"\\DeclareMathOperator\*?\{\\([A-Za-z]+)\}", txt))
        both = sorted(mine & defs)
        if both:
            clashes[f.relative_to(vc.PAPER).as_posix()] = both
    log(f"  macro clash check against notation.tex, main.tex and tables/*macros*.tex: "
        f"{'none' if not clashes else clashes}")
    return clashes


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    t0 = time.perf_counter()
    log = Log(LOG_PATH)
    log(f"estimate_firms.py  bootstrap seed={SEED_BOOT}  python {sys.version.split()[0]}  numpy {np.__version__}  "
        f"pandas {pd.__version__}")
    log.section("data")
    ev = load_events(log)
    N_FLAGGED[0] = int(ev["flag_suspect"].sum())
    log.section("prior sets")
    cand = ev[ev["x"].notna() & (ev["n_past"] >= MIN_PAST)]
    P_all, prior_chk = prior_sets(ev, cand, log)
    H = screened_history(P_all)
    hj = cand.set_index("event_id")["hist_sigma_J"].reindex(H.index)
    prior_chk["max_abs_diff_rms_vs_hist_sigma_J"] = float(np.nanmax(np.abs(np.sqrt(H["s2_all"]) - hj)))
    log(f"  RMS of all prior moves vs events.hist_sigma_J over {len(H):,} events: max abs diff "
        f"{prior_chk['max_abs_diff_rms_vs_hist_sigma_J']:.2e}")
    log.section("(b) predictive comparison of announcement laws")
    with np.errstate(all="ignore"):
        EL, SH, pchk = predictive(ev, P_all, H, log)
    pr = summarize_predictive(EL, log)
    pr["checks"] = dict(prior_check=prior_chk, **pchk)
    shp = SH[SH["n_pool"] >= POOL_MIN]
    pr["pooled_shapes"] = SH.assign(qstart=SH["qstart"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")
    log.section("(c) earnings variance premium")
    pm = premium(ev, EL, H, log)
    log.section("(a, d) firm laws and the pooled distribution")
    F = firm_laws(ev, log)
    pool = pooled_distribution(ev, F, log)
    fa = F[F["sample"] == "all"].copy()
    top = fa.sort_values(["n", "spread_median", "firm_id"], ascending=[False, True, True]).head(N_TOP)
    log(f"  firm table: {', '.join(top.act_symbol_last)}")

    log.section("outputs")
    F.to_parquet(FIRM_LAWS, index=False)
    EL.to_parquet(EVENT_LAWS, index=False)
    PREM_EV[0].to_parquet(PREMIUM_EVENTS, index=False)
    log(f"  wrote {PREMIUM_EVENTS.relative_to(vc.PAPER).as_posix()} ({len(PREM_EV[0]):,} rows: the events of the "
        f"premium ratio with sigma_J^2 on both clocks and the placebo variances)")
    log(f"  wrote {FIRM_LAWS.relative_to(vc.PAPER).as_posix()} ({len(F):,} rows), "
        f"{EVENT_LAWS.relative_to(vc.PAPER).as_posix()} ({len(EL):,} rows)")
    for p in (table_moves(pool), table_firms(top), table_predictive(pr), table_premium(pm), table_premium_ts(pm)):
        log(f"  wrote {p.relative_to(vc.PAPER).as_posix()}")
    fig_moves(pool, F, log)
    fig_premium(ev, pm, log)
    ex = {"n_top": int(len(top)),
          "pooled_shapes": dict(n_quarters=int(len(shp)), nu_min=float(shp["nu"].min()), nu_max=float(shp["nu"].max()),
                                first_quarter=str(pd.Timestamp(shp["qstart"].min()).to_period("Q"))) if len(shp) else {}}
    mcj = vc.load_json(MC_JSON)
    M = Macros()
    build_macros(M, pool, pr, pm, F, ex)
    mc_macros(M, mcj)
    M.write(MACROS)
    log(f"  wrote {MACROS.relative_to(vc.PAPER).as_posix()} ({len(M.items)} macros; Monte Carlo part "
        f"{'from a --fast run' if (mcj or {}).get('fast') else 'included' if mcj else 'missing'})")
    clashes = check_macro_clashes(MACROS, log)
    pool_json = {s: {k: v for k, v in pool[s].items() if k != "_u"} for s in SAMPLES}
    data = {
        "script": SCRIPT,
        "written": {"tables": ["tables/est_moves.tex", "tables/est_firms.tex", "tables/est_predictive.tex",
                               "tables/est_premium.tex", "tables/est_premium_ts.tex", "tables/est_macros.tex"],
                    "figures": ["figures/fig_est_moves.pdf", "figures/fig_est_premium.pdf"],
                    "data": ["data/derived/firm_laws.parquet", "data/derived/event_laws.parquet",
                             "data/derived/premium_events.parquet"],
                    "labels": {"tab:est-moves": "tables/est_moves.tex", "tab:est-firms": "tables/est_firms.tex",
                               "tab:est-predictive": "tables/est_predictive.tex",
                               "tab:est-premium": "tables/est_premium.tex",
                               "tab:est-premium-ts": "tables/est_premium_ts.tex"}},
        "bootstrap": {"seed": SEED_BOOT, "draws": NBOOT,
                                        "scheme": "events ordered by event_id; numpy.random.default_rng(seed)."
                                                  "multinomial(n, [1/n]*n, size=draws); 5th/95th percentiles"},
        "definitions": {
            "move": "x = realized_log_move (events.parquet), primary-sample events (in_sample: at least one primary "
                    "expiration; development and holdout)",
            "z2": "x^2 - sigma_hv^2 * diffusion_days / 252 (shared definition)",
            "pricing_estimator": "shape from the sign split of the raw moves (p = n+/n, mean up move, mean |down "
                                 "move|; symmetric fallback when one side is empty), both rates rescaled so that the "
                                 "variance of the DE law equals the diffusion-corrected second moment mean(z2); "
                                 "eta1 >= 1.5, eta2 >= 1e-3 (recent_price.hist_law / scaled_law)",
            "mle_with_diffusion": "exact likelihood of x_i = Z_i + N(0, v_i), v_i = sigma_hv^2 diffusion_days/252, "
                                  "Z ~ DE(p, eta1, eta2) (fit_de_conv); p restricted to "
                                  f"[{P_LO:g}, {P_HI:g}] through p = {P_LO:g} + {P_HI - P_LO:g} logistic(theta_0); "
                                  "each rate eta_j = eta_min + exp(theta_j) with eta_min = max(1/("
                                  f"{MEAN_JUMP_MAX_RMS:g} RMS(x)), 1) (the Kou condition eta1 > 1 for raw moves; the "
                                  "lower limit 1 is dropped for the standardized pooled moves) and eta_j <= "
                                  f"{ETA_CAP:g}; Nelder-Mead from the closed-form (pricing-estimator) start; a fit "
                                  "within 1e-3 of a p limit, within 1% of eta_min or of the cap is flagged as on a "
                                  f"bound; firms with n >= {MIN_FIRM_MLE} ({MIN_FIRM_MLE_DEV} in dev) and moves on "
                                  "both sides",
            "premium": PREMIUM_DEF,
            "premium_clock": CLOCK_DEF,
            "premium_week_clusters": WEEKS_DEF,
            "premium_placebo": PLACEBO_DEF,
            "aic_firm_simulation": AIC_SIM_DEF,
            "exploratory": ("post-freeze and not pre-registered: the predictive comparison (b), the trading-clock "
                            "decomposition, the week-clustered intervals and the placebos of the premium, and the "
                            "firm-matched AIC simulation; none of them enters a priced model"),
            "prior_set": "same firm, earlier (firm, E) order, finite move, d_post <= current d_pre (sample_events.py); "
                         "a prior event without sigma_hv uses the current event's sigma_hv for its diffusion term; "
                         "in the firm-history laws of the predictive comparison and the 'without flagged moves' rows "
                         "of premium panel F, moves flagged by the data screen are dropped from the prior sets "
                         f"(events left with fewer than {MIN_PAST} prior moves are not used)",
            "pooled_shape": f"quarterly, from u = x / hist_sigma_J of matched events with n_past >= {MIN_PAST} and "
                            f"d_post before the quarter start; at least {POOL_MIN} moves (the rule of the pricer, "
                            "results_price.py, kept so that both pooled shapes agree; the screened sensitivity is in "
                            "predictive.checks.pooled_shape_screen_sensitivity)",
            "data_screen": f"a primary-sample move with |x| > {SCREEN_U:g} x the RMS of the same firm's other "
                           f"primary-sample moves (firms with >= {MIN_FIRM_STD} such moves) is flagged as a probable "
                           "spot error; "
                           "flagged moves are left out of the descriptive and predictive parts as events, and out of "
                           "the firm-history prior sets of the predictive part; the pooled shapes keep the pricer's "
                           "rule (sensitivity in predictive.checks); the shared premium definition keeps them, with "
                           "'without flagged moves' rows as sensitivity",
            "sigma_hv_fill_rules": FILL_RULES,
            "degenerate_sign_split": f"a sign-split rate above {DEGEN_RATE:g} (mean jump below {100 / DEGEN_RATE:g}%) "
                                     "marks a near-degenerate firm-history DE fit in the predictive comparison",
        },
        "upstream_data_note": ("events.parquet (sample_events.py) applies the spot-consistency screen before this "
                               "script runs: an event whose parity spot at d_pre or d_post lies more than a factor of "
                               "three above or below both neighboring parity spots of the ticker has no realized move "
                               "and is not in the sample, so its move is in no later event's past_moves, "
                               "hist_sigma_J, past_abs_move_mean or tercile_past_move (output/sample_events_summary.json, "
                               "spot_screen); the firm-level data screen of this script is applied after it and "
                               f"flags {N_FLAGGED[0]} moves"),
        "text_notes": [
            "DE-law Monte Carlo (estimation_mc.json delaw): the rate estimators have no finite unconditional mean "
            "or variance; quote only the conditional macros (EstDeEtaOneBiasCond*, EstDeEtaOneSdCond*, "
            "EstRmseDeEtaOneCond*, given n+ >= 2 for means and n+ >= 3 for sd/RMSE), their Exact counterparts or "
            "the medians (EstDeEtaOneBiasMed*); the (n+ - 1) correction removes the bias conditional on n+ >= 2, "
            "while its median relative bias is negative (EstDeEtaOneBiasUMed*).",
            "Predictive comparison: the mean log-score difference of the sign-split DE law is pulled down by a few "
            "near-degenerate fits (EstPredDEDegenN*, EstPredDEWorstShare*); quote it with the median difference "
            "(EstPredDEDevMedDiff, EstPredDEHoldMedDiff) and the mean without those fits (EstPredDEDiffNoDegen*).",
            ("Premium panel F: the shared-definition rows use events.hist_sigma_J; the moves flagged by the "
             "firm-level data screen are in it, so quote the 'without flagged moves' rows (EstImplOverHistScreen*, "
             "EstHistOverRealScreen*) alongside" if N_FLAGGED[0] else
             "Premium panel F: the firm-level data screen flags no move after the spot-consistency screen of "
             "sample_events.py, so the 'without flagged moves' rows equal the shared rows and are not printed") +
            "; hist/realized dev/holdout/all: shared rows " +
            "/".join(f"{pm['historical'][s]['hist_over_realized']['ratio']:.2f}" for s in SAMPLES) +
            ", without flagged moves " +
            "/".join(f"{pm['historical_screened'][s]['hist_over_realized']['ratio']:.2f}" for s in SAMPLES) +
            "; implied/hist: shared rows " +
            "/".join(f"{pm['historical'][s]['implied_over_hist']['ratio']:.2f}" for s in SAMPLES) +
            ", without flagged moves " +
            "/".join(f"{pm['historical_screened'][s]['implied_over_hist']['ratio']:.2f}" for s in SAMPLES) + ".",
        ],
        "predictive": pr, "premium": pm, "pooled": pool_json,
        "firm_table": top.drop(columns=[c for c in top.columns if top[c].dtype == object and c not in
                                         ("firm_id", "act_symbol_last", "aic_pick")]).to_dict(orient="records"),
        "n_firm_rows": int(len(F)), "macros": {n: dict(value=v, meaning=d) for n, v, d in M.items},
        "macro_clashes": clashes, "mc_json_fast": (mcj or {}).get("fast"),
        "runtime_s": time.perf_counter() - t0,
    }
    JSON_PATH.write_text(json.dumps(vc._jsonable(data), indent=1, default=str), encoding="utf-8")
    log(f"  wrote {JSON_PATH.relative_to(vc.PAPER).as_posix()}")
    log(f"total runtime {time.perf_counter() - t0:.0f} s")
    log.save()


if __name__ == "__main__":
    main()
