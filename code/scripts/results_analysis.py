"""results_analysis.py -- statistical evaluation of the 2020-2025 main study.

Reads the model prices written by results_price.py (data/derived/results_priced.parquet, results_events.parquet) and
evaluates them exactly as output/preregistration.md specifies, always separately for the development sample
(announcements 2020-01-22..2021-12-31, is_dev), the holdout (2022-01-01..2025-04-22, is_holdout) and both together.
Nothing here changes a model or a parameter: every price is the frozen one of results_price.py, except the
earnings-week weeklies of the secondary sample (sample_weekly.parquet), which results_price.py does not price and
which are priced here from the frozen per-event parameters with the same kousej functions (no re-calibration).

Samples (one row = one kept pre-event quote; unit of inference = the announcement event)
  common     quotes where every European model (BS-HV, CRR-HV, BS-IVlong, Mkt-ATM, DJ-hist, DJ-implied, Kou-SEJ-P,
             Kou-SEJ-Q, Kou-SEJ-Q-prereg) has a finite implied volatility: the main evaluation sample
  broad      quotes where every model except the two historical-variance models (DJ-hist, Kou-SEJ-P, which need four
             prior announcements) is defined: a sensitivity sample that keeps 2020
  oos        common-sample quotes outside the two calibration expirations (in_calib == False)
  core       common-sample quotes with keep_core (relative spread <= 10%)
  post       quotes whose contract is quoted at d_post and passes the filters there (keep_post), every model's post
             IV finite
  change     post-sample quotes that are also in the common sample (pre-to-post IV change)
  american   common-sample quotes of the stratified 10% subsample with the Kou-SEJ-Q-Am price
  realized   common-sample quotes whose contract has a two-sided or ask-only quote at d_post (post-event mid as the
             realized value of the contract; no post-event filter, so the sample is not selected on the move)
  weekly     kept weeklies with a validated settlement spot, every weekly model defined

Metrics (errors are model minus market)
  pre-registered primary metric: the price error divided by the Black-Scholes vega at the quote's own IV, in vol
  points 100 x (P_model - mid) / vega_bs (post-event: at d_post with vega_bs_post); every P1-P8 verdict uses it.
  IV difference 100 x (IV_model - IV_mid), both inverted at the quote's own S, r, q, T: the exact counterpart, the
  metric of the descriptive tables and of the recent-events study (a deviation in presentation, labeled as such);
  the P1-P8 components are also computed with it and reported as a sensitivity check.
  per event: RMSE in both metrics, mean signed error, RMSE and MAE in dollars, MAPE over mids >= $1, share of model
  prices inside [bid, ask]; each averaged over events.  Pooled RMSE over quotes as a second number.
  MC(model, bench) = 1 - sum|V_model - mid| / sum|V_bench - mid| (ratio of sums over quotes).
  90% intervals: 5th and 95th percentiles of 1,000 event-bootstrap draws (events resampled with all their quotes;
  weights default_rng(20261014).multinomial(n, [1/n]*n, size=1000) over the sample's events sorted by event_id).
  Statistics of one sample share the same draws, so differences across bins or models have joint intervals.
Tests
  Diebold-Mariano on per-event loss differentials (loss = per-event mean squared IV error, vol points^2), standard
  error clustered by announcement week (Monday-dated week of E), G/(G-1) correction, normal p-value; Holm adjustment
  within each split.  Giacomini-White conditional test of E[d | h] = 0 with h = (1, VIX at d_pre, mean loss
  differential of the previous announcement week), Wald statistic with week-clustered uncentered covariance, chi2(3).
  Model Confidence Set (Hansen, Lunde and Nason 2011), T_max statistic, elimination of argmax t_i, MCS p-values as
  running maxima, 10% level, moving-block bootstrap of consecutive announcement weeks (block 4 weeks, 1,000 draws,
  seed 20261014), event-weighted mean losses.
  Two-way (firm, quarter) clustered OLS (Cameron-Gelbach-Miller, negative eigenvalues of the variance clipped to 0)
  of per-event loss differentials (Kou-SEJ-Q minus BS-HV, Kou-SEJ-Q minus DJ-implied) on the pre-registered
  characteristics.  Mincer-Zarnowitz regressions with week-clustered standard errors.
Pre-registered predictions P1-P8 with the failure rule of preregistration.md; see judge() for the
operationalization (holds / inconclusive / fails) and the aggregation over components.  These rules were coded after
the headline RMSEs of both samples had been displayed (coding them changed no price or parameter); see
REVISION_CHANGES.
Post-freeze review additions (REVIEW_ADDITIONS, not pre-registered, no reported verdict changes): cluster bootstrap
of the intervals (announcement weeks; firms) with the verdicts it would give (cluster_sensitivity), a breakdown of the
P7 clause by side and after the announcement (p7_shape), regression sensitivity (Table res-regress-alt), the
post-event sample without post-event filters (post_unfiltered), the early-exercise premium against the half-spread,
the P3 count of out-of-calibration ATM events (p3_oos_atm) and Holm markers in res-tests.
Units in the JSON: errors in vol points; every reduction ('red' in a key) in percent; MC as a fraction (see 'units').

Outputs: tables/res_*.tex (except res_amcal.tex, written by results_amcal.py), figures/fig_res_*.pdf, tables/results_macros.tex, output/results_summary.json,
output/results_notes.md, output/results_analysis_log.txt, data/derived/results_event_metrics.parquet.
Run (from the paper folder): python code/scripts/results_analysis.py [--nboot 1000] [--no-figures]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sst  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd, CODE_DIR  # noqa: E402
from kousej.model import Kou, ScheduledJump, KouSEJ  # noqa: E402
from kousej import mixture_price_bs  # noqa: E402

from results_price import cos_vec, ivinv, CAL_YEAR, TD_YEAR  # noqa: E402  (the pricer's own functions)

# ------------------------------------------------------------------------------------------------ settings
SEED = 20261014
NBOOT = 1000
MCS_ALPHA = 0.10
MCS_BLOCK_WEEKS = 4
MIN_EVENTS_VERDICT = 30
TIE_TOL = 1e-6                      # vol points: |RMSE difference| below this is a tie (floating point)
KBINS = [-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4]   # standardized moneyness bins of the figure
MODELS = ["BS-HV", "CRR-HV", "BS-IVlong", "Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q",
          "Kou-SEJ-Q-prereg"]
AM = "Kou-SEJ-Q-Am"
# post-freeze exploratory pseudo-model (not one of the frozen models, not in MODELS): Black-Scholes with total variance
# sigma_HV^2 T + var_P, a Gaussian announcement law with Kou-SEJ-P's diffusion-corrected variance
GP = "Gauss-P"
JUMP4 =["DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q"]
BROAD = [m for m in MODELS if m not in ("DJ-hist", "Kou-SEJ-P")]
# models whose pre-to-post IV change contains an announcement component (the others predict a crush of about zero,
# from early exercise or the clock only, and get no Mincer-Zarnowitz regression)
MZ_CRUSH_MODELS = ["Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg"]
WEEKLY_MODELS = ["BS-HV", "Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg"]
TAG = {"BS-HV": "BSHV", "CRR-HV": "CRRHV", "BS-IVlong": "BSIVlong", "Mkt-ATM": "MktATM", "DJ-hist": "DJhist",
       "DJ-implied": "DJimpl", "Kou-SEJ-P": "KouP", "Kou-SEJ-Q": "KouQ", "Kou-SEJ-Q-prereg": "KouQpre",
       "Kou-SEJ-Q-Am": "KouQAm", GP: "GaussP"}
SHORT = {"BS-HV": "BS-HV", "CRR-HV": "CRR-HV", "BS-IVlong": "BS-IVlong", "Mkt-ATM": "Mkt-ATM",
         "DJ-hist": "DJ-hist", "DJ-implied": "DJ-impl.", "Kou-SEJ-P": "Kou-SEJ-P", "Kou-SEJ-Q": "Kou-SEJ-Q",
         "Kou-SEJ-Q-prereg": "Q-prereg", "Kou-SEJ-Q-Am": "Kou-SEJ-Q-Am"}
SPLITS = ["dev", "holdout", "all"]
STAG = {"dev": "Dev", "holdout": "Hold", "all": "All"}
# Labels of samples of announcements (primary-sample events: res_premium Panel A, fig_res_premium, the broad sample)
SLAB_EVENTS = {"dev": "Development 2020--2021", "holdout": "Holdout 2022--2025", "all": "All 2020--2025"}
# Labels of the common sample: replaced in main() by the announcement years the common sample actually covers
# (DJ-hist and Kou-SEJ-P need four prior announcements, so no 2020 event enters it)
SLAB = dict(SLAB_EVENTS)
SLAB_SHORT = {"dev": "Dev.", "holdout": "Holdout", "all": "All"}
SNAME = {"dev": "Development", "holdout": "Holdout", "all": "All"}
LAB: dict = {}       # sample key -> split -> 'Development 2021' etc. (set in main)
YRS: dict = {}       # sample key -> split -> span of announcement years '2021', '2022--2025'
CAPX: dict = {}      # caption fragments computed from the data (set in main)
# metric of the P1-P8 verdicts: the pre-registered vega-scaled error; the IV difference is the sensitivity check
METRICS = {"vega": dict(pre="ev_", post="evp_", name="price error / BS vega at the quote's own IV (pre-registered)"),
           "iv": dict(pre="e_", post="ep_", name="IV difference (sensitivity check)")}

ROOT = kd.PAPER_DIR
DER, OUT, TAB, FIG = kd.DATA_DERIVED, kd.OUTPUT_DIR, kd.TABLES_DIR, kd.FIGURES_DIR
F_PRICED = DER / "results_priced.parquet"
F_EVOUT = DER / "results_events.parquet"
F_EVENTS = DER / "events.parquet"
F_WEEKLY = DER / "sample_weekly.parquet"
F_EVMET = DER / "results_event_metrics.parquet"
F_SUMMARY = OUT / "results_summary.json"
F_NOTES = OUT / "results_notes.md"
F_LOG = OUT / "results_analysis_log.txt"
F_MACROS = TAB / "results_macros.tex"
F_ESTJSON = OUT / "estimation_firms.json"
F_PREMEV = DER / "premium_events.parquet"   # estimate_firms.py: the decomposition on the trading clock, per event
SCRIPT = Path(__file__).resolve()
HEADER = "% Written by code/scripts/results_analysis.py -- do not edit by hand."
CAP = {"nb": f"{NBOOT:,}"}     # bootstrap draws quoted in captions (set from --nboot in main)

SETTINGS = dict(
    seed=SEED, nboot=NBOOT, interval="5th and 95th percentiles of the event-bootstrap draws",
    bootstrap="events of the sample sorted by event_id; weights default_rng(seed).multinomial(n, [1/n]*n, size=nboot)",
    error_units="vol points, 100 x (model IV - market IV), both inverted at the quote's own S, r, q, T "
                "(descriptive tables); vega-scaled: 100 x (model price - mid) / BS vega at the quote's own IV",
    verdict_metric="pre-registered primary metric: price error / BS vega at the quote's own IV (vega_bs; post-event "
                   "vega_bs_post); the P1-P8 components with the IV difference are a sensitivity check",
    loss="per-event mean squared IV error (vol points^2); the MCS and DM are also run on the vega-scaled loss",
    dm="mean per-event loss differential / week-clustered s.e. (G/(G-1)), normal p-value, Holm within split",
    gw="instruments (1, VIX at d_pre standardized, mean differential of the previous announcement week "
       "standardized); Wald S'(sum_w S_w S_w')^-1 S, chi2(3)",
    mcs=f"Hansen-Lunde-Nason T_max, alpha {MCS_ALPHA}, moving-block bootstrap of {MCS_BLOCK_WEEKS} consecutive "
        "announcement weeks (circular), event-weighted means, seed 20261014",
    regressions="OLS, two-way (firm, quarter) clustered variance V1 + V2 - V12 with G/(G-1)(N-1)/(N-K) factors; "
                "negative eigenvalues clipped to 0",
    week="Monday of the calendar week of the announcement date E",
    terciles="cut points of the development sample (sample_events.py); implied/historical variance ratio "
             "dj_sigma_J2 / hist_sigma_J^2 cut on development primary-sample events with dj_available and n_past >= 4",
    moneyness_bins=KBINS, standardized_moneyness="ln(K/F) / (atm_iv_pre sqrt(DTE/365))",
    min_events_verdict=MIN_EVENTS_VERDICT, tie_tolerance_vol_points=TIE_TOL,
    premium="mean(dj_sigma_J2) / mean(z2) over primary-sample events with dj_available and finite z2 = x^2 - sigma_hv^2 "
            "diffusion_days/252 (estimate_firms.py definition and bootstrap; difference of terciles by a joint "
            "event bootstrap over the split)",
    weekly="kept weeklies with settle_validated; prices from the frozen per-event parameters (results_events), "
           "European COS / Black-Scholes, t_E capped at T/2 when the stored t_E is not inside the weekly's life; "
           "realized value = settlement payoff x exp(-r T)",
    realized_post="post-event mid of the same contract (post_linked, ask_post > 0), error in % of S_pre",
)
# Changes made after the first full run of this script (recorded for transparency; none changes the definition of a
# statistic that enters a P1-P8 verdict, and no model, parameter or price was changed)
POST_FIRST_RUN_CHANGES = [
    "Mincer-Zarnowitz regressions of the ATM crush restricted to models with an announcement component (the other "
    "models predict a crush of about zero, so their slopes carried no information)",
    "weekly settlement-payoff comparisons require finite model prices instead of finite model IVs (one quote more in "
    "each sample; the P8 verdicts are unchanged)",
    "early-exercise analysis: rows for all quotes and for calls with a dividend, and a Model Confidence Set that "
    "includes Kou-SEJ-Q-Am on the American subsample, added",
    "P3: the per-model rows moved from the table to the JSON, a secondary row (minimum over models other than "
    "DJ-implied) added, four decimals shown",
    "Diebold-Mariano / Giacomini-White tests on subsets with fewer than 30 events not computed; firm-only clustered "
    "standard errors added to the regressions",
    "table layout (post-event and crush tables re-arranged, captions), figure titles and tick labels",
]
# Changes made after an independent re-computation of the first complete version (2026-10-14).  The first one
# changes the statistic behind the P1-P8 verdicts: it restores the metric the pre-registration names.  No price,
# parameter or model changed, and the verdict rules themselves (judge(), the 30-event minimum, the tie tolerance and
# the statistic of each prediction) are unchanged.
REVISION_CHANGES = [
    "P1-P8 verdicts recomputed on the pre-registered primary metric (price error / BS vega at the quote's own IV; "
    "post-event with the vega at d_post); the first version had used the IV difference without labeling it as a deviation; the "
    "IV-difference components and verdicts are kept as a sensitivity check (predictions_iv) and the component verdicts "
    "that differ between the two metrics are listed",
    "table labels: the development common sample contains 2021 announcements only (no 2020 event has four prior "
    "announcements), so the tables built on the common, post-event and American samples are labeled with the years "
    "they cover",
    "captions: share of quotes inside the calibration expirations, the vega-scaled RMSE in Table res-errors, the "
    "clipped skew fits of Kou-SEJ-Q-prereg, the known-dividend assumption, the primary Kou-SEJ-Q as a recorded "
    "deviation, the Mkt-ATM wording of Table res-errors-alt",
    "P4 components for all nine models reported (not counted); MCS and Diebold-Mariano tests also on the vega-scaled "
    "loss (reported)",
    "JSON units: every reduction in percent (post.*.post_red_vs_bshv and alt_samples.*.broad.red_vs_bshv were "
    "fractions); 'units' key added",
    "input files of the pricer and of this analysis hashed in spec_freeze.json (results_inputs.py) and verified here",
]
# Additions after the review of 15 October 2026.  All are post-freeze and not pre-registered; none changes a price,
# a parameter, a model, a verdict rule or a reported verdict, and each is labeled in its table or in the text as a
# sensitivity check or an exploratory analysis.
REVIEW_ADDITIONS = [
    "cluster bootstrap (announcement weeks, the clusters of the Diebold-Mariano tests; and firms) of the intervals of "
    "Tables res-errors, res-mc, res-premium and res-predictions, with the component and overall verdicts that the "
    "failure rule gives with those intervals; the pre-registered event bootstrap stays the basis of every verdict",
    "P7: exploratory breakdown of the DJ-implied wing-minus-ATM clause by side (OTM calls, OTM puts), its "
    "counterpart after the announcement (flat post-event ATM model on post-event delta bins) and the pre-minus-post "
    "difference on the same contracts",
    "regressions: the key coefficients with firm-only and quarter-only clustered errors, a wild cluster restricted "
    "bootstrap by quarter, quarter fixed effects with firm clusters, and the per-event RMSE and vega-scaled losses "
    "(Table res-regress-alt); no inference from the four-quarter development regressions",
    "post-event comparisons: the selection of the post-event sample on the realized move described, and the RMSE "
    "reductions and the at-the-money crush recomputed on the post-linked contracts without the post-event filters",
    "early exercise: share of quotes whose premium exceeds the half-spread, median premium over the half-spread, and "
    "the correlation of the finite-difference and binomial premia on the same quotes",
    "P3: count of the events with out-of-calibration at-the-money quotes, the only quotes on which DJ-implied can "
    "differ from Mkt-ATM",
    "Table res-tests marks the Holm-adjusted p-values; captions shortened (the common-sample conventions stated once, "
    "in Table res-errors) and cross-references corrected",
    "variance against shape: Black-Scholes with total variance sigma_HV^2 T + var_P (a Gaussian announcement law with "
    "Kou-SEJ-P's diffusion-corrected variance; pseudo-model 'Gauss-P', not one of the frozen models), from the stored "
    "inputs, which splits the difference between DJ-hist and Kou-SEJ-P into a variance and a shape part",
    "delta bins: the |delta| bins recomputed with the delta at the at-the-money implied volatility of the quote's "
    "expiration (the volatility of Mkt-ATM) instead of the quote's own, and the wing, at-the-money and in-the-money "
    "RMSEs of Kou-SEJ-Q and DJ-implied in those bins",
    "premium on the trading clock: the ratio of Panel A of Table res-premium with the announcement variance of the "
    "decomposition on the trading clock (data/derived/premium_events.parquet, estimate_firms.py), its high-minus-low "
    "VIX difference and its value on the priced events, and two P8 components on that clock, reported and not counted; "
    "the VIX tercile rows of Panel A, which repeat Table est-premium, are dropped from the table",
]


# ------------------------------------------------------------------------------------------------ helpers
def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def freeze_amendments() -> list[dict]:
    """Time, kind and the first words of the reason of every amendment of output/spec_freeze.json, and for the input
    records the files last written after the freeze."""
    fz = json.loads((OUT / "spec_freeze.json").read_text(encoding="utf-8"))
    out = []
    for a in fz.get("amendments", []):
        reason = a.get("reason", "")
        kind = a.get("kind") or ("data_correction" if reason.startswith("data-error correction") else
                                 "caption" if reason.startswith("caption string only") else "code")
        d = dict(time_utc=a.get("time_utc"), kind=kind, reason=reason[:160], files=sorted(a.get("files", {})),
                 spec_hash=str(a.get("spec_hash", ""))[:12])
        if a.get("inputs"):
            d["inputs_written_after_freeze"] = sorted(k for k, v in a["inputs"].items()
                                                      if v.get("written_before_freeze") is False)
        out.append(d)
    return out


def log(msg: str) -> None:
    line = f"[{utc()}] {msg}"
    print(line, flush=True)
    with open(F_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def boot_weights(n: int, nb: int = NBOOT, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=nb).astype(float)


# Cluster bootstrap (post-freeze sensitivity check, not pre-registered): the pre-registered intervals resample events
# as independent draws; announcements cluster in weeks with shared market news and within firms.  Clusters are the
# announcement week (Monday-dated week of E, the week of the Diebold--Mariano clusters) or the firm (firm_id).
CLUSTER_COL = {"week": "week", "firm": "firm_id"}


def cluster_weights(keys, nb: int = NBOOT, seed: int = SEED) -> np.ndarray:
    """Weights of a cluster bootstrap: multinomial draws over the distinct clusters (sorted), each event weighted by
    the draw count of its cluster.  keys: the cluster of each event of the sample, in the order of the events."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(keys)).astype(str), sort=True)
    G = len(uniq)
    if G == 0:
        return np.zeros((nb, 0))
    C = np.random.default_rng(seed).multinomial(G, np.full(G, 1.0 / G), size=nb).astype(float)
    return C[:, codes]


def pctl(b) -> tuple[float, float]:
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if not len(b):
        return (np.nan, np.nan)
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


class Stat:
    """A point estimate with its bootstrap draws (same draws for every statistic of one sample)."""
    __slots__ = ("pt", "b")

    def __init__(self, pt, b):
        self.pt = float(pt) if pt is not None and np.isfinite(pt) else np.nan
        self.b = np.asarray(b, float)

    @property
    def lo(self):
        return pctl(self.b)[0]

    @property
    def hi(self):
        return pctl(self.b)[1]

    def __sub__(self, o):
        return Stat(self.pt - o.pt, self.b - o.b)

    def scale(self, c):
        return Stat(self.pt * c, self.b * c)

    def d(self, nd=6) -> dict:
        lo, hi = pctl(self.b)
        r = lambda x: None if not np.isfinite(x) else round(float(x), nd)  # noqa: E731
        return dict(pt=r(self.pt), lo=r(lo), hi=r(hi))


def fm(x, d=2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = s[1:] if float(s) == 0 else "$-$" + s[1:]
    return s


def fci(s: Stat | dict, d=2, brackets=True) -> str:
    if isinstance(s, dict):
        pt, lo, hi = s["pt"], s["lo"], s["hi"]
    else:
        pt, lo, hi = s.pt, s.lo, s.hi
    pt, lo, hi = (np.nan if v is None else v for v in (pt, lo, hi))
    if not np.isfinite(pt):
        return "--"
    return f"{fm(pt, d)} [{fm(lo, d)}, {fm(hi, d)}]" if brackets else fm(pt, d)


def fciw(s, d=2) -> str:
    """Interval only, '[lo, hi]'."""
    if isinstance(s, dict):
        lo, hi = s["lo"], s["hi"]
    else:
        lo, hi = s.lo, s.hi
    lo, hi = (np.nan if v is None else v for v in (lo, hi))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "--"
    return f"[{fm(lo, d)}, {fm(hi, d)}]"


def fint(n) -> str:
    return f"{int(n):,}"


def span(years) -> str:
    """'2021' or '2022--2025' from a collection of announcement years."""
    y = sorted({int(v) for v in years if v is not None and np.isfinite(float(v))})
    if not y:
        return "--"
    return str(y[0]) if y[0] == y[-1] else f"{y[0]}--{y[-1]}"


def jsonable(o):
    if isinstance(o, Stat):
        return o.d()
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o)[:10]
    return o


# ------------------------------------------------------------------------------------------------ the sample object
class Sample:
    """Quotes of one evaluation sample with the event index, the event-level frame and the bootstrap weights."""

    def __init__(self, Q: pd.DataFrame, name: str, nboot: int = NBOOT, seed: int = SEED, cluster: str | None = None):
        self.name = name
        self.Q = Q.sort_values(["event_id", "expiration", "call_put", "strike"]).reset_index(drop=True)
        self.ids = np.unique(self.Q.event_id.to_numpy())
        self.n = len(self.ids)
        self.pos = np.searchsorted(self.ids, self.Q.event_id.to_numpy())
        self.cluster = cluster
        self.n_clusters = self.n
        if cluster and self.n:
            keys = self.Q.groupby("event_id", sort=True)[CLUSTER_COL[cluster]].first().loc[self.ids].to_numpy()
            self.n_clusters = int(pd.Series(keys).astype(str).nunique())
            self.W = cluster_weights(keys, nboot, seed)
        else:
            self.W = boot_weights(self.n, nboot, seed) if self.n else np.zeros((nboot, 0))
        self.nq = len(self.Q)
        self.all = np.ones(self.nq, bool)

    def col(self, c) -> np.ndarray:
        return self.Q[c].to_numpy(float)

    def bc(self, x, mask) -> np.ndarray:
        m = mask & np.isfinite(x)
        return np.bincount(self.pos[m], weights=x[m], minlength=self.n)

    def cnt(self, mask) -> np.ndarray:
        return np.bincount(self.pos[mask], minlength=self.n).astype(float)

    def evmean(self, v, ind) -> Stat:
        v = np.where(ind, v, 0.0)
        w = ind.astype(float)
        if w.sum() == 0:
            return Stat(np.nan, np.full(self.W.shape[0], np.nan))
        with np.errstate(divide="ignore", invalid="ignore"):
            return Stat(v.sum() / w.sum(), (self.W @ v) / (self.W @ w))

    def per_event(self, c, mask=None, fn="rms"):
        mask = self.all if mask is None else mask
        x = self.col(c)
        m = mask & np.isfinite(x)
        n = self.cnt(m)
        with np.errstate(divide="ignore", invalid="ignore"):
            if fn == "rms":
                v = np.sqrt(self.bc(x ** 2, m) / n)
            elif fn == "mean":
                v = self.bc(x, m) / n
            elif fn == "ms":
                v = self.bc(x ** 2, m) / n
            else:
                raise ValueError(fn)
        return v, n > 0

    def rmse(self, m, mask=None, pre="e_") -> Stat:
        return self.evmean(*self.per_event(pre + m, mask, "rms"))

    def mean(self, c, mask=None) -> Stat:
        return self.evmean(*self.per_event(c, mask, "mean"))

    def pooled_rmse(self, m, mask=None, pre="e_") -> float:
        mask = self.all if mask is None else mask
        x = self.col(pre + m)[mask]
        x = x[np.isfinite(x)]
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan

    def red(self, m, b, mask=None, pre="e_") -> Stat:
        """1 - (event-average RMSE of m) / (event-average RMSE of b) over events where both are defined."""
        vm, im = self.per_event(pre + m, mask, "rms")
        vb, ib = self.per_event(pre + b, mask, "rms")
        ind = im & ib
        if not ind.any():
            return Stat(np.nan, np.full(self.W.shape[0], np.nan))
        a, c = np.where(ind, vm, 0.0), np.where(ind, vb, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return Stat(1 - a.sum() / c.sum(), 1 - (self.W @ a) / (self.W @ c))

    def mc(self, m, b, mask=None) -> Stat:
        mask = self.all if mask is None else mask
        am, ab = self.col("ae_" + m), self.col("ae_" + b)
        mm = mask & np.isfinite(am) & np.isfinite(ab)
        sm, sb = self.bc(am, mm), self.bc(ab, mm)
        if sb.sum() == 0:
            return Stat(np.nan, np.full(self.W.shape[0], np.nan))
        with np.errstate(divide="ignore", invalid="ignore"):
            return Stat(1 - sm.sum() / sb.sum(), 1 - (self.W @ sm) / (self.W @ sb))

    def ev_frame(self, cols) -> pd.DataFrame:
        g = self.Q.groupby("event_id", sort=True)[cols].first()
        return g.loc[self.ids]


# ------------------------------------------------------------------------------------------------ data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    t0 = time.time()
    O = pd.read_parquet(F_PRICED)
    E = pd.read_parquet(F_EVOUT)
    EV = pd.read_parquet(F_EVENTS, columns=["event_id", "firm_id", "E", "is_dev", "is_holdout", "in_sample",
                                            "dj_available",
                                            "dj_sigma_J2", "hist_sigma_J", "n_past", "realized_log_move", "sigma_hv",
                                            "diffusion_days", "tercile_vix", "tercile_past_move", "tercile_price",
                                            "year"])
    info = {}
    # implied / historical announcement-variance ratio and its development-sample terciles
    ok = EV.dj_available.astype(bool) & (EV.n_past >= 4) & (EV.hist_sigma_J > 0)
    EV["var_ratio"] = np.where(ok, EV.dj_sigma_J2 / EV.hist_sigma_J ** 2, np.nan)
    dv = EV.loc[EV.in_sample.astype(bool) & EV.is_dev.astype(bool), "var_ratio"].dropna()
    q1, q2 = float(dv.quantile(1 / 3)), float(dv.quantile(2 / 3))
    v = EV.var_ratio
    EV["tercile_ratio"] = np.where(v.isna(), np.nan, np.where(v <= q1, 1, np.where(v <= q2, 2, 3)))
    info["tercile_ratio_cuts_dev"] = dict(q1=q1, q2=q2, n_dev=int(len(dv)))
    E = E.merge(EV[["event_id", "var_ratio", "tercile_ratio"]], on="event_id", how="left")
    E["week"] = (E.E - pd.to_timedelta(E.E.dt.weekday, unit="D")).dt.normalize()
    O = O.merge(E[["event_id", "var_ratio", "tercile_ratio", "week", "EabsZ_P", "EabsZ_Q", "lag_pre"]],
                on="event_id", how="left")
    O["split"] = np.where(O.is_dev, "dev", "holdout")
    mid, bid, ask = O.mid.to_numpy(float), O.bid.to_numpy(float), O.ask.to_numpy(float)
    iv, ivp = O.iv.to_numpy(float), O.iv_post.to_numpy(float)
    vg = O.vega_bs.to_numpy(float)
    vgp = O.vega_bs_post.to_numpy(float)
    S = O.S_pre.to_numpy(float)
    midp = O.mid_post.to_numpy(float)
    new = {}
    for m in MODELS + [AM]:
        P = O["P_" + m].to_numpy(float)
        Pp = O["P_" + m + "_post"].to_numpy(float)
        IV = O["IV_" + m].to_numpy(float)
        IVp = O["IV_" + m + "_post"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            new["evp_" + m] = (Pp - midp) / vgp * 100     # post-event, vega at the post quote's own IV
        fin = np.isfinite(P)
        new["e_" + m] = (IV - iv) * 100
        new["ae_" + m] = np.abs(P - mid)
        new["d_" + m] = P - mid
        new["in_" + m] = np.where(fin, ((P >= bid) & (P <= ask)).astype(float), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            new["ape_" + m] = np.where(mid >= 1, np.abs(P - mid) / mid * 100, np.nan)
            new["ev_" + m] = (P - mid) / vg * 100
        new["ep_" + m] = (IVp - ivp) * 100
        new["ec_" + m] = ((IVp - IV) - (ivp - iv)) * 100
        new["rv_" + m] = (P - midp) / S * 100
    O = pd.concat([O, pd.DataFrame(new, index=O.index)], axis=1)
    # post-freeze exploratory additions (REVIEW_ADDITIONS), from the stored inputs; no frozen price is touched
    Sv, Kv, Tv, rv, qv = (O[c].to_numpy(float) for c in ("S_pre", "strike", "T", "r", "q"))
    icv = O.is_call.to_numpy(bool)
    hv, vP, hJ = (O[c].to_numpy(float) for c in ("sigma_hv", "var_P", "hist_sigma_J"))
    with np.errstate(divide="ignore", invalid="ignore"):
        # the pricer's DJ-hist recomputed from its inputs (a check of the convention used for Gauss-P below)
        sd_dj = np.sqrt(hv ** 2 + hJ ** 2 / Tv)
        ok_dj = np.isfinite(O["P_DJ-hist"].to_numpy(float)) & np.isfinite(sd_dj)
        info["djhist_recomputed_max_abs_diff"] = float(np.max(np.abs(
            kd.bs_price(Sv[ok_dj], Kv[ok_dj], Tv[ok_dj], rv[ok_dj], sd_dj[ok_dj], icv[ok_dj], qv[ok_dj])
            - O["P_DJ-hist"].to_numpy(float)[ok_dj]))) if ok_dj.any() else None
        # Gauss-P: a Gaussian announcement law with Kou-SEJ-P's diffusion-corrected variance var_P
        okg = np.isfinite(hv) & (hv > 0) & np.isfinite(vP) & (vP > 0) & (Tv > 0)
        sg = np.where(okg, np.sqrt(hv ** 2 + np.where(okg, vP, 0.0) / Tv), np.nan)
        Pg = np.full(len(O), np.nan)
        Pg[okg] = kd.bs_price(Sv[okg], Kv[okg], Tv[okg], rv[okg], sg[okg], icv[okg], qv[okg])
    IVg = ivinv(Pg, Sv, Kv, Tv, rv, icv, qv)
    O["P_" + GP], O["IV_" + GP] = Pg, IVg
    O["e_" + GP] = (IVg - iv) * 100
    with np.errstate(divide="ignore", invalid="ignore"):
        O["ev_" + GP] = (Pg - mid) / vg * 100
    O["ae_" + GP] = np.abs(Pg - mid)
    # |delta| bins at the at-the-money implied volatility of the quote's expiration (calendar-time IV accrued over
    # DTE/365, the volatility of Mkt-ATM) instead of the quote's own implied volatility
    with np.errstate(divide="ignore", invalid="ignore"):
        sa = O.atm_iv_pre.to_numpy(float) * np.sqrt((O.dte.to_numpy(float) / CAL_YEAR) / Tv)
        oka = np.isfinite(sa) & (sa > 0) & (Tv > 0)
        da = np.full(len(O), np.nan)
        da[oka] = np.abs(kd.bs_delta(Sv[oka], Kv[oka], Tv[oka], rv[oka], sa[oka], icv[oka], qv[oka]))
    O["delta_bin_atm"] = np.select([(da >= 0.15) & (da < 0.35), (da >= 0.35) & (da <= 0.65), (da > 0.65) & (da <= 0.85)],
                                   [1, 2, 3], default=0)
    O["k_std"] = O.logm_fwd / (O.atm_iv_pre * np.sqrt(O.dte / CAL_YEAR))
    O["absm"] = O.logm_fwd.abs()
    info["load_seconds"] = round(time.time() - t0, 1)
    return O, E, EV, info


def masks(O: pd.DataFrame) -> dict:
    fin = lambda cols: np.logical_and.reduce([np.isfinite(O[c].to_numpy(float)) for c in cols])  # noqa: E731
    pre = fin(["IV_" + m for m in MODELS])
    broad = fin(["IV_" + m for m in BROAD])
    post = (O.keep_post.to_numpy(bool) & O.post_priced.to_numpy(bool) & np.isfinite(O.iv_post.to_numpy(float))
            & fin(["IV_" + m + "_post" for m in MODELS]))
    realized = (pre & O.post_linked.to_numpy(bool) & np.isfinite(O.mid_post.to_numpy(float))
                & (O.ask_post.to_numpy(float) > 0))
    amer = pre & O.fd_sub.to_numpy(bool) & np.isfinite(O["IV_" + AM].to_numpy(float))
    return dict(common=pre, broad=broad, post=post, change=post & pre, realized=realized, american=amer,
                oos=pre & ~O.in_calib.to_numpy(bool), core=pre & O.keep_core.to_numpy(bool))


def split_mask(O, s) -> np.ndarray:
    if s == "dev":
        return O.is_dev.to_numpy(bool)
    if s == "holdout":
        return ~O.is_dev.to_numpy(bool)
    return np.ones(len(O), bool)


# ------------------------------------------------------------------------------------------------ inference tools
def ols_cluster(y, X, groups: list):
    """OLS with one- or two-way clustered variance (Cameron, Gelbach and Miller 2011)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ (X.T @ y)
    u = y - X @ beta

    def meat(g):
        codes, uniq = pd.factorize(pd.Series(g).astype(str), sort=True)
        G = len(uniq)
        Sg = np.zeros((G, k))
        np.add.at(Sg, codes, X * u[:, None])
        c = G / (G - 1) * (n - 1) / (n - k) if G > 1 else 1.0
        return c * (Sg.T @ Sg), G

    if len(groups) == 1:
        M, G = meat(groups[0])
        V = XtXi @ M @ XtXi
        Gs = [G]
    else:
        M1, G1 = meat(groups[0])
        M2, G2 = meat(groups[1])
        g12 = pd.Series(groups[0]).astype(str) + "|" + pd.Series(groups[1]).astype(str)
        M12, G12 = meat(g12.to_numpy())
        V = XtXi @ (M1 + M2 - M12) @ XtXi
        w, Q = np.linalg.eigh((V + V.T) / 2)
        if (w < 0).any():
            V = Q @ np.diag(np.clip(w, 0, None)) @ Q.T
        Gs = [G1, G2, G12]
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((u ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    return dict(beta=beta, se=se, V=V, n=n, k=k, clusters=Gs, r2=r2)


def dm_gw(d, week, vix) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    codes, uniq = pd.factorize(pd.Series(pd.to_datetime(week)), sort=True)
    G = len(uniq)
    dbar = float(d.mean())
    Sw = np.bincount(codes, weights=d - dbar, minlength=G)
    se = math.sqrt(G / (G - 1) * float((Sw ** 2).sum())) / n if G > 1 else np.nan
    t = dbar / se if se and se > 0 else np.nan
    p = float(2 * sst.norm.sf(abs(t))) if np.isfinite(t) else np.nan
    wk = np.bincount(codes, weights=d, minlength=G) / np.bincount(codes, minlength=G)
    lag = np.r_[0.0, wk[:-1]][codes]
    vz = np.asarray(vix, float)
    vz = (vz - np.nanmean(vz)) / (np.nanstd(vz) or 1.0)
    vz = np.nan_to_num(vz)
    lz = lag / (np.std(lag) or 1.0)
    h = np.column_stack([np.ones(n), vz, lz])
    Z = h * d[:, None]
    S_w = np.zeros((G, h.shape[1]))
    np.add.at(S_w, codes, Z)
    Ssum = S_w.sum(0)
    try:
        wald = float(Ssum @ np.linalg.solve(S_w.T @ S_w, Ssum))
        p_gw = float(sst.chi2.sf(wald, h.shape[1]))
    except np.linalg.LinAlgError:
        wald, p_gw = np.nan, np.nan
    return dict(n=n, weeks=G, mean=dbar, se=se, t=t, p=p, gw_wald=wald, gw_p=p_gw)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    m = int(np.isfinite(p).sum())
    adj = np.full(len(p), np.nan)
    run = 0.0
    for rank, i in enumerate(order):
        if not np.isfinite(p[i]):
            continue
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def mcs(L: np.ndarray, week_codes: np.ndarray, names: list, nboot: int = NBOOT, block: int = MCS_BLOCK_WEEKS,
        alpha: float = MCS_ALPHA, seed: int = SEED) -> dict:
    """Model Confidence Set, T_max statistic, moving-block bootstrap of consecutive weeks."""
    n, m = L.shape
    G = int(week_codes.max()) + 1
    rng = np.random.default_rng(seed)
    nblk = int(math.ceil(G / block))
    C = np.zeros((nboot, G))
    for b in range(nboot):
        st = rng.integers(0, G, nblk)
        idx = ((st[:, None] + np.arange(block)[None, :]) % G).ravel()[:G]
        C[b] = np.bincount(idx, minlength=G)
    Wev = C[:, week_codes]
    Lbar = L.mean(0)
    Lb = (Wev @ L) / Wev.sum(1)[:, None]
    alive = list(range(m))
    pv, steps, pmax = {}, [], 0.0
    while len(alive) > 1:
        a = np.array(alive)
        dbar = Lbar[a] - Lbar[a].mean()
        db = Lb[:, a] - Lb[:, a].mean(1, keepdims=True)
        var = ((db - dbar) ** 2).mean(0)
        t = dbar / np.sqrt(var)
        Tmax = float(t.max())
        Tb = ((db - dbar) / np.sqrt(var)).max(1)
        p = float((Tb >= Tmax).mean())
        pmax = max(pmax, p)
        worst = int(a[int(np.argmax(t))])
        pv[worst] = pmax
        steps.append(dict(eliminated=names[worst], t_max=Tmax, p=p, mcs_p=pmax, set_size=len(alive)))
        alive.remove(worst)
    pv[alive[0]] = 1.0
    out = dict(models=names, mean_loss={names[i]: float(Lbar[i]) for i in range(m)},
               mcs_p={names[i]: float(pv[i]) for i in range(m)},
               included=[names[i] for i in range(m) if pv[i] >= alpha], steps=steps, n_events=int(n), weeks=G,
               block_weeks=block, alpha=alpha, nboot=nboot)
    return out


def judge(st: Stat, kind: str, a: float = 0.0, b: float | None = None, n_events: int | None = None) -> str:
    """Pre-registered failure rule: a prediction fails if the point estimate has the opposite sign, or if the 90%
    bootstrap interval excludes the predicted magnitude by more than its own width.  'holds' = the point estimate
    satisfies the prediction; 'inconclusive' = neither.  kind: 'ge' (x >= a > 0 predicted, positive sign),
    'gt' (x > 0), 'lt' (x < 0), 'within' (a <= x <= b, no sign)."""
    if n_events is not None and n_events < MIN_EVENTS_VERDICT:
        return "too few events"
    pt, lo, hi = st.pt, st.lo, st.hi
    if not np.isfinite(pt):
        return "not evaluable"
    w = (hi - lo) if (np.isfinite(lo) and np.isfinite(hi)) else 0.0
    if kind == "ge":
        if pt >= a:
            return "holds"
        if pt < 0 or (np.isfinite(hi) and (a - hi) > w):
            return "fails"
        return "inconclusive"
    if kind == "gt":
        if pt > 0:
            return "holds"
        return "fails" if pt < 0 else "inconclusive"
    if kind == "lt":
        if pt < 0:
            return "holds"
        return "fails" if pt > 0 else "inconclusive"
    if kind == "within":
        if a <= pt <= b:
            return "holds"
        dist = max(a - hi, lo - b, 0.0) if np.isfinite(lo) and np.isfinite(hi) else np.inf
        return "fails" if dist > w else "inconclusive"
    raise ValueError(kind)


def overall(verdicts: list[str]) -> str:
    v = [x for x in verdicts if x not in ("too few events", "not evaluable")]
    if not v:
        return "not evaluable"
    if "fails" in v:
        return "fails"
    if all(x == "holds" for x in v) and len(v) == len(verdicts):
        return "holds"
    return "inconclusive"


# ------------------------------------------------------------------------------------------------ tables
def table_lines(caption, label, colspec, head, body, note=None, size="\\footnotesize", star=False) -> list:
    env = "table*" if star else "table"
    L = [f"\\begin{{{env}}}[tbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
         "\\setlength{\\tabcolsep}{4pt}",
         "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
         f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"] + head + ["\\midrule"] + body + [
         "\\bottomrule", "\\end{tabular}}"]
    if note:
        L += ["\\par\\smallskip", "\\begin{minipage}{\\linewidth}\\footnotesize " + note + "\\end{minipage}"]
    return L + [f"\\end{{{env}}}"]


def write_table(name, caption, label, colspec, head, body, note=None, size="\\footnotesize", star=False):
    L = [HEADER] + table_lines(caption, label, colspec, head, body, note, size, star)
    (TAB / name).write_text("\n".join(L) + "\n", encoding="utf-8")
    return TAB / name


def row(cells) -> str:
    return " & ".join(cells) + " \\\\"


def panel(text, ncol) -> str:
    return f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{text}}}}} \\\\"


# ------------------------------------------------------------------------------------------------ analysis blocks
def errors_block(Ss: dict, R: dict) -> None:
    out = {}
    for s, S in Ss.items():
        d = {}
        for m in MODELS:
            d[m] = dict(
                rmse_ev=S.rmse(m), rmse_pool=S.pooled_rmse(m), bias_ev=S.mean("e_" + m),
                rmse_usd_ev=S.evmean(*S.per_event("d_" + m, None, "rms")),
                mae_usd_ev=S.mean("ae_" + m), mape_ev=S.mean("ape_" + m), inside_ev=S.mean("in_" + m).scale(100),
                rmse_vega_ev=S.rmse(m, pre="ev_"), bias_vega_ev=S.mean("ev_" + m),
                rmse_vega_pool=S.pooled_rmse(m, pre="ev_"), bias_pool=float(np.nanmean(S.col("e_" + m))))
        out[s] = dict(n_events=S.n, n_quotes=S.nq, n_firms=int(S.Q.firm_id.nunique()),
                      n_in_calib=int(S.Q.in_calib.sum()), models=d,
                      ranking_iv=sorted(MODELS, key=lambda m: d[m]["rmse_ev"].pt),
                      ranking_vega=sorted(MODELS, key=lambda m: d[m]["rmse_vega_ev"].pt))
    R["errors"] = out


def caption_facts(Ss: dict, E: pd.DataFrame, O: pd.DataFrame, R: dict) -> None:
    """Facts quoted in captions and notes: calibration overlap, clipped skew fits of Kou-SEJ-Q-prereg (common-sample
    events), quotes with a known dividend."""
    ev = E.set_index("event_id")
    sk, dv = {}, {}
    for s, S in Ss.items():
        f = ev.loc[S.ids, "skew_flag"].astype(object).fillna("missing").astype(str)
        vc = f.value_counts().to_dict()
        sk[s] = dict(n_events=int(S.n), clipped=int(vc.get("clipped", 0)), ok=int(vc.get("ok", 0)),
                     other={k: int(v) for k, v in vc.items() if k not in ("clipped", "ok")},
                     share_clipped=float(vc.get("clipped", 0) / S.n * 100) if S.n else np.nan)
        km = split_mask(O, s)
        dv[s] = dict(kept_quotes=int(km.sum()), kept_quotes_dividend=int((km & (O.q.to_numpy(float) > 0)).sum()),
                     common_quotes=int(S.nq), common_quotes_dividend=int((S.Q.q.to_numpy(float) > 0).sum()))
    R["prereg_skew"] = sk
    R["dividends"] = dict(rule="q = sum of the dividends with an ex-date in (d_pre, expiration] in the realized "
                               "dividend table (data/raw/dividends.parquet) / (S T): a known-dividend assumption, since "
                               "declaration dates are not in the data; the same q enters the model and the market IVs",
                          counts=dv)
    e = R["errors"]
    sh = {s: e[s]["n_in_calib"] / e[s]["n_quotes"] * 100 for s in SPLITS}
    nx = int((ev.loc[Ss["all"].ids, "calib_ok"].astype(object) != True).sum())  # noqa: E712
    R["calib_not_exact_common"] = {s: int((ev.loc[Ss[s].ids, "calib_ok"].astype(object) != True).sum())  # noqa: E712
                                   for s in SPLITS}
    CAPX["calib"] = (f"{fm(sh['dev'], 1)}\\% (development) and {fm(sh['holdout'], 1)}\\% (holdout) of the quotes belong "
                     "to the two expirations whose ATM IVs Mkt-ATM, DJ-implied and Kou-SEJ-Q reproduce by construction "
                     f"(Kou-SEJ-Q to within $10^{{-4}}$ in IV in all but {fint(nx)} of the "
                     f"{fint(Ss['all'].n)} events), "
                     "so their differences from BS-HV, DJ-hist and Kou-SEJ-P largely measure the value of the ATM "
                     "implied level and their differences from each other measure the smile away from the money; "
                     "out-of-calibration results are in Table~\\ref{tab:res-errors-alt} in "
                     "Appendix~\\ref{app:res-alt}.")
    CAPX["skew"] = (f"In {fint(sk['all']['clipped'])} of the {fint(sk['all']['n_events'])} common-sample events "
                    f"({fm(sk['all']['share_clipped'], 0)}\\%; development {fint(sk['dev']['clipped'])} of "
                    f"{fint(sk['dev']['n_events'])}, holdout {fint(sk['holdout']['clipped'])} of "
                    f"{fint(sk['holdout']['n_events'])}) the zero-mean double-exponential family of Kou-SEJ-Q-prereg "
                    "cannot match the market's skew slope, and $p$ is set to the value whose slope is closest.")
    CAPX["skew_short"] = (f"In {fint(sk['all']['clipped'])} of the {fint(sk['all']['n_events'])} common-sample events "
                          f"({fm(sk['all']['share_clipped'], 0)}\\%) its zero-mean double-exponential family cannot "
                          "match the market's skew slope, and $p$ is set to the value whose slope is closest.")
    d = dv["all"]
    CAPX["div"] = (f"The dividend yield $q$ of a quote sums the dividends with an ex-date in "
                   "$(d_{\\mathrm{pre}},\\,$expiration$]$ in the realized dividend table, a known-dividend assumption "
                   f"(declaration dates are not in the data; {fint(d['kept_quotes_dividend'])} of the "
                   f"{fint(d['kept_quotes'])} kept quotes); the same $q$ enters the model and the market IVs.")
    y = YRS["common"]["dev"]
    CAPX["dev2021"] = ("" if y.startswith("2020") else
                       f"The development common sample contains announcements of {y} only: DJ-hist and Kou-SEJ-P "
                       "need four prior announcements of the firm and the sample starts in January 2020, so no 2020 "
                       "event enters; the broad sample of Table~\\ref{tab:res-errors-alt} covers 2020.")


def wkc(R, *path, cl="week"):
    """The cluster-bootstrap counterpart (review addition) of a statistic of R, or None when it was not computed."""
    o = R.get("cluster_sensitivity", {}).get(cl)
    for k in path:
        o = o.get(k) if isinstance(o, dict) else None
    return o


def wk_note(R) -> str:
    n = {s: wkc(R, "n_clusters", s) for s in ("dev", "holdout")}
    return ("Week-cl.: 90\\% interval from a bootstrap that resamples announcement weeks (Monday-dated week of the "
            f"announcement, the clusters of the Diebold--Mariano tests; {n['dev']} development and {n['holdout']} "
            "holdout weeks) instead of events, a post-freeze sensitivity check, not pre-registered.")


def write_errors_table(R):
    body = []
    for s in SPLITS:
        e = R["errors"][s]
        body.append(panel(f"{'ABC'[SPLITS.index(s)]}. {SLAB[s]} (common sample): {fint(e['n_events'])} events, "
                          f"{fint(e['n_firms'])} firms, {fint(e['n_quotes'])} quotes", 10))
        for m in MODELS:
            x = e["models"][m]
            w = wkc(R, "errors", s, m, "rmse_vega_ev")
            body.append(row([m, fci(x["rmse_vega_ev"]), fciw(w) if w is not None else "--", fci(x["rmse_ev"]),
                             fm(x["rmse_pool"]), fm(x["bias_ev"].pt), fm(x["rmse_usd_ev"].pt, 3),
                             fm(x["mae_usd_ev"].pt, 3), fm(x["mape_ev"].pt, 1), fm(x["inside_ev"].pt, 1)]))
        if s != SPLITS[-1]:
            body.append("\\midrule")
    head = [row(["", "\\multicolumn{2}{c}{Pre-registered}", "\\multicolumn{3}{c}{Implied-volatility difference}",
                 "\\multicolumn{4}{c}{Price}"]),
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-10}",
            row(["Model", "RMSE vega [90\\% CI]", "Week-cl.", "RMSE [90\\% CI]", "RMSE pooled", "Bias", "RMSE (\\$)",
                 "MAE (\\$)", "MAPE (\\%)", "Inside (\\%)"])]
    wb = {s: next(r for r in R["cuts"][s]["delta"]["rows"] if r["label"] == "0.15--0.35") for s in ("dev", "holdout")}
    wingtxt = (" (BS-HV's RMSE for $|\\Delta|$ 0.15--0.35 is " + " and ".join(
        f"{fm(wb[s]['rmse_vega']['BS-HV'].pt)} vega-scaled against {fm(wb[s]['rmse']['BS-HV'].pt)} "
        f"({'development' if s == 'dev' else 'holdout'})" for s in ("dev", "holdout")) + ")"
               if all(wb[s]["rmse_vega"]["BS-HV"].pt < wb[s]["rmse"]["BS-HV"].pt for s in ("dev", "holdout")) else "")
    write_table("res_errors.tex",
                "Pre-event pricing errors of the main study, common sample (kept quotes at $d_{\\mathrm{pre}}$ for "
                "which every model of Section~\\ref{sec:res-design} is defined). Errors are model minus market in "
                "vol.\\ points, per event and averaged over events, with 90\\% event-bootstrap intervals "
                f"({CAP['nb']} draws). RMSE vega, the pre-registered primary metric (price error over the "
                "Black--Scholes vega at the quote's own IV), decides the verdicts of "
                "Tables~\\ref{tab:res-predictions} and~\\ref{tab:res-predictions-b}; the other columns use the "
                "implied-volatility difference, a deviation in presentation (see the note).",
                "tab:res-errors", "l" + "r" * 9, head, body,
                note=CAPX["calib"] + " " + CAPX["dev2021"] + " " + wk_note(R) + " Implied-volatility difference: "
                     "both IVs inverted at the quote's own $S$, $r$, $q$, $T$; it is the metric of the recent-events "
                     "study and of the other tables, and the exact inversion avoids the first-order vega "
                     "approximation, which misstates errors of several vol.\\ points away from the money, where the "
                     "price is convex in volatility" + wingtxt + ". RMSE pooled is over quotes; bias is the event "
                     "average of the mean signed IV error; RMSE and MAE in dollars, MAPE (mids of at least \\$1) and "
                     "the share of model prices inside the bid--ask spread are event averages. The other tables of "
                     "this section use the same common sample and conventions. Models as defined in "
                     "Section~\\ref{sec:res-design}; the primary Kou-SEJ-Q is a deviation from the pre-registration "
                     "recorded in \\texttt{output/spec\\_freeze.json}, and Kou-SEJ-Q-prereg is the literal "
                     "pre-registered variant. " + CAPX["skew_short"] + " " + CAPX["div"])


def alt_block(Sb: dict, So: dict, Sc: dict, R: dict) -> None:
    out = {}
    for s in SPLITS:
        out[s] = dict(
            broad=dict(n_events=Sb[s].n, n_quotes=Sb[s].nq, rmse={m: Sb[s].rmse(m) for m in BROAD},
                       rmse_vega={m: Sb[s].rmse(m, pre="ev_") for m in BROAD},
                       bias={m: Sb[s].mean("e_" + m) for m in BROAD},
                       red_vs_bshv={m: Sb[s].red(m, "BS-HV").scale(100) for m in BROAD if m != "BS-HV"},
                       mc_vs_bshv={m: Sb[s].mc(m, "BS-HV") for m in BROAD if m != "BS-HV"}),
            oos=dict(n_events=So[s].n, n_quotes=So[s].nq, rmse={m: So[s].rmse(m) for m in MODELS},
                     rmse_vega={m: So[s].rmse(m, pre="ev_") for m in MODELS},
                     bias={m: So[s].mean("e_" + m) for m in MODELS},
                     mc_vs_bshv={m: So[s].mc(m, "BS-HV") for m in MODELS if m != "BS-HV"}),
            core=dict(n_events=Sc[s].n, n_quotes=Sc[s].nq, rmse={m: Sc[s].rmse(m) for m in MODELS}))
    R["alt_samples"] = out


def write_alt_table(R):
    A = R["alt_samples"]
    head = [row(["", "\\multicolumn{3}{c}{Broad sample}", "\\multicolumn{3}{c}{Out-of-calibration quotes}",
                 "\\multicolumn{3}{c}{Core quotes (spread $\\le$10\\%)}"]),
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
            row(["Model"] + [SLAB_SHORT[s] for s in SPLITS] * 3),
            row([""] + [YRS[k][s] for k in ("broad", "oos", "core") for s in SPLITS])]
    body = [row(["Events"] + [fint(A[s][k]["n_events"]) for k in ("broad", "oos", "core") for s in SPLITS]),
            row(["Quotes"] + [fint(A[s][k]["n_quotes"]) for k in ("broad", "oos", "core") for s in SPLITS]),
            "\\midrule"]
    for m in MODELS:
        cells = [m]
        for k in ("broad", "oos", "core"):
            for s in SPLITS:
                st = A[s][k]["rmse"].get(m)
                cells.append(fm(st.pt) if st is not None else "--")
        body.append(row(cells))
    write_table("res_errors_alt.tex",
                "Pre-event RMSE in implied-volatility points (event averages) in three other samples; the second "
                "header row gives the announcement years each column covers. Broad: every model except DJ-hist and "
                "Kou-SEJ-P (which need four prior announcements) defined, so 2020 is included. Out-of-calibration: "
                "common-sample quotes whose expiration is not one of the two expirations of the decomposition pair, "
                "to which DJ-implied and Kou-SEJ-Q are fitted at the money; Mkt-ATM uses the ATM IV of each quote's "
                "own expiration, out-of-calibration expirations included. Core: common-sample quotes with a relative "
                "spread of at most 10\\%. Out-of-calibration and core quotes are subsets of the common sample, whose "
                "development part has no 2020 event.", "tab:res-errors-alt", "l" + "r" * 9, head, body)


def mc_block(Ss: dict, R: dict) -> None:
    out = {}
    for s, S in Ss.items():
        d = {}
        for m in MODELS:
            if m == "BS-HV":
                continue
            am, ab = S.col("ae_" + m), S.col("ae_BS-HV")
            d[m] = dict(vs_bshv=S.mc(m, "BS-HV"), vs_crr=S.mc(m, "CRR-HV") if m != "CRR-HV" else None,
                        vs_ivlong=S.mc(m, "BS-IVlong") if m != "BS-IVlong" else None,
                        closer_than_bshv=float(np.mean(am < ab) * 100),
                        red_vs_bshv=S.red(m, "BS-HV").scale(100),
                        red_vega_vs_bshv=S.red(m, "BS-HV", pre="ev_").scale(100))
        out[s] = d
    R["mc"] = out


def write_mc_table(R):
    body = []
    for s in SPLITS:
        body.append(panel(f"{'ABC'[SPLITS.index(s)]}. {SLAB[s]} (common sample)", 8))
        for m in MODELS[1:]:
            x = R["mc"][s][m]
            w = wkc(R, "mc", s, m, "vs_bshv")
            body.append(row([m, fci(x["vs_bshv"]), fciw(w) if w is not None else "--",
                             fci(x["vs_crr"]) if x["vs_crr"] else "--",
                             fci(x["vs_ivlong"]) if x["vs_ivlong"] else "--", fci(x["red_vs_bshv"], 1),
                             fm(x["red_vega_vs_bshv"].pt, 1), fm(x["closer_than_bshv"], 1)]))
        if s != SPLITS[-1]:
            body.append("\\midrule")
    head = [row(["", "\\multicolumn{4}{c}{Mispricing captured relative to}",
                 "\\multicolumn{2}{c}{RMSE reduction vs BS-HV (\\%)}", "Closer than"]),
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
            row(["Model", "BS-HV", "Week-cl.", "CRR-HV", "BS-IVlong", "IV diff.\\ [90\\% CI]", "vega", "BS-HV (\\%)"])]
    write_table("res_mc.tex",
                "Mispricing captured, $\\mathrm{MC}=1-\\sum|V_{\\mathrm{model}}-\\mathrm{mid}|/\\sum|V_{\\mathrm{bench}}"
                "-\\mathrm{mid}|$ (ratio of sums over quotes), the reduction of the event-average RMSE relative to "
                "BS-HV, "
                "$1-\\overline{\\mathrm{RMSE}}_{\\mathrm{model}}/\\overline{\\mathrm{RMSE}}_{\\mathrm{BS\\text{-}HV}}$, "
                "with the implied-volatility difference and with the pre-registered vega-scaled error (the statistic "
                "of P1 in Table~\\ref{tab:res-predictions}), and the share of quotes on which the model is closer to "
                f"the mid than BS-HV. Brackets: 90\\% event-bootstrap intervals ({CAP['nb']} draws); Week-cl.: the "
                "interval of MC relative to BS-HV from the bootstrap of announcement weeks of "
                "Table~\\ref{tab:res-errors} (sensitivity check). Common sample and conventions as in "
                "Table~\\ref{tab:res-errors}.", "tab:res-mc", "lllllllr", head, body)


def tests_block(Ss: dict, R: dict) -> None:
    pairs = [(m, "BS-HV") for m in MODELS[1:]] + [
        ("Kou-SEJ-Q", "DJ-implied"), ("Kou-SEJ-Q", "Mkt-ATM"), ("Kou-SEJ-Q", "Kou-SEJ-P"), ("DJ-implied", "DJ-hist"),
        ("Kou-SEJ-Q", "BS-IVlong"), ("Kou-SEJ-Q-prereg", "DJ-implied"), ("Kou-SEJ-Q-prereg", "Kou-SEJ-Q")]
    sub = [("Kou-SEJ-Q", "DJ-implied", "wing"), ("Kou-SEJ-Q", "DJ-implied", "oos")]
    out, mz, vout = {}, {}, {}
    for s, S in Ss.items():
        evf = S.ev_frame(["week", "vix"])
        L = {m: S.per_event("e_" + m, None, "ms")[0] for m in MODELS}
        res = []
        for a, b in pairs:
            r = dm_gw(L[a] - L[b], evf.week.to_numpy(), evf.vix.to_numpy(float))
            res.append(dict(model=a, bench=b, subset="all", **r))
        for a, b, k in sub:
            mk = (S.Q.delta_bin.to_numpy() == 1) if k == "wing" else ~S.Q.in_calib.to_numpy(bool)
            la, ia = S.per_event("e_" + a, mk, "ms")
            lb, ib = S.per_event("e_" + b, mk, "ms")
            ii = ia & ib
            if ii.sum() >= MIN_EVENTS_VERDICT:
                r = dm_gw((la - lb)[ii], evf.week.to_numpy()[ii], evf.vix.to_numpy(float)[ii])
            else:
                r = dict(n=int(ii.sum()), weeks=None, mean=float(np.mean((la - lb)[ii])) if ii.any() else np.nan,
                         se=np.nan, t=np.nan, p=np.nan, gw_wald=np.nan, gw_p=np.nan)
            res.append(dict(model=a, bench=b, subset=k, **r))
        adj = holm([r["p"] for r in res])
        for r, p in zip(res, adj):
            r["p_holm"] = p
            r["abs_t_gt_3"] = bool(np.isfinite(r["t"]) and abs(r["t"]) > 3)
        out[s] = res
        # the same tests on the pre-registered vega-scaled loss (reported in the JSON and the notes)
        Lv = {m: S.per_event("ev_" + m, None, "ms")[0] for m in MODELS}
        rv = []
        for a, b in pairs:
            r = dm_gw(Lv[a] - Lv[b], evf.week.to_numpy(), evf.vix.to_numpy(float))
            rv.append(dict(model=a, bench=b, subset="all", **r))
        for r, p in zip(rv, holm([r["p"] for r in rv])):
            r["p_holm"] = p
            r["abs_t_gt_3"] = bool(np.isfinite(r["t"]) and abs(r["t"]) > 3)
        vout[s] = rv
        # Mincer-Zarnowitz: market IV on model IV, quote level, week clusters
        z = {}
        wk = S.Q.week.astype(str).to_numpy()
        for m in MODELS:
            y = S.col("iv") * 100
            x = S.col("IV_" + m) * 100
            X = np.column_stack([np.ones(len(x)), x])
            o = ols_cluster(y, X, [wk])
            z[m] = dict(a=float(o["beta"][0]), b=float(o["beta"][1]), se_a=float(o["se"][0]), se_b=float(o["se"][1]),
                        r2=o["r2"], n=o["n"], weeks=o["clusters"][0])
        mz[s] = z
    R["tests"] = out
    R["tests_vega"] = vout
    R["mz_pre"] = mz


def write_tests_table(R):
    body = [panel("A. Loss differential $d=L_{\\mathrm{model}}-L_{\\mathrm{bench}}$ (vol.\\ points$^2$), Diebold--"
                  "Mariano $t$ (announcement-week clusters) and Giacomini--White $p$", 10)]
    for i, r0 in enumerate(R["tests"]["dev"]):
        lab = f"{SHORT[r0['model']]} vs {SHORT[r0['bench']]}"
        if r0["subset"] == "wing":
            lab += " ($|\\Delta|<0.35$)"
        elif r0["subset"] == "oos":
            lab += " (out of calib.)"
        cells = [lab]
        for s in SPLITS:
            r = R["tests"][s][i]
            t = fm(r["t"])
            if r["abs_t_gt_3"]:
                t += "$^{\\dagger}$"
            if r.get("p_holm") is not None and np.isfinite(r["p_holm"]) and r["p_holm"] < 0.05:
                t += "$^{\\ddagger}$"
            cells += [fm(r["mean"]), t, fm(r["gw_p"], 3)]
        body.append(row(cells))
    body += ["\\midrule", panel("B. Mincer--Zarnowitz regression of the market IV on the model IV (quote level, "
                                "vol.\\ points): intercept, slope, $R^2$", 10)]
    for m in MODELS:
        cells = [m]
        for s in SPLITS:
            z = R["mz_pre"][s][m]
            cells += [fm(z["a"]), fm(z["b"], 3), fm(z["r2"], 3)]
        body.append(row(cells))
    body += ["\\midrule", panel("C. Panel A with the pre-registered vega-scaled loss (squared price error over the BS "
                                "vega at the quote's own IV): $\\bar d$, $t_{\\mathrm{DM}}$, $p_{\\mathrm{GW}}$", 10)]
    for i, r0 in enumerate(R["tests_vega"]["dev"]):
        cells = [f"{SHORT[r0['model']]} vs {SHORT[r0['bench']]}"]
        for s in SPLITS:
            r = R["tests_vega"][s][i]
            t = fm(r["t"]) + ("$^{\\dagger}$" if r["abs_t_gt_3"] else "")
            if r.get("p_holm") is not None and np.isfinite(r["p_holm"]) and r["p_holm"] < 0.05:
                t += "$^{\\ddagger}$"
            cells += [fm(r["mean"]), t, fm(r["gw_p"], 3)]
        body.append(row(cells))
    head = [row([""] + [f"\\multicolumn{{3}}{{c}}{{{SLAB[s]}}}" for s in SPLITS]),
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
            row(["Comparison"] + ["$\\bar d$ / $a$", "$t_{\\mathrm{DM}}$ / $b$", "$p_{\\mathrm{GW}}$ / $R^2$"] * 3)]
    write_table("res_tests.tex",
                "Tests of equal predictive accuracy on the common sample of Table~\\ref{tab:res-errors}. The loss of "
                "an event is the mean squared IV error of its quotes; $\\bar d<0$ favors the first model. "
                "Diebold--Mariano $t$ \\citep{dieboldmariano1995}: mean differential over its standard error "
                "clustered by announcement week; $^{\\dagger}$ marks $|t|>3$, the hurdle of \\citet{harveyliuzhu2016}. "
                "Giacomini--White \\citep{giacominiwhite2006}: conditional test with instruments (1, VIX at "
                "$d_{\\mathrm{pre}}$, mean differential of the previous announcement week), $\\chi^2_3$ $p$-value. "
                "$^{\\ddagger}$ marks a Holm-adjusted $p$-value below 0.05, the adjustment of the plan over the "
                "comparisons of a panel within a split (adjusted values in \\texttt{output/results\\_summary.json}). "
                "Panel C repeats Panel A with the pre-registered vega-scaled loss. The Mincer--Zarnowitz slopes of "
                "Mkt-ATM, DJ-implied and Kou-SEJ-Q are close to one largely by construction, since these models are "
                "fitted to the at-the-money level of the expirations of most quotes. Common sample and conventions "
                "as in Table~\\ref{tab:res-errors}.", "tab:res-tests",
                "l" + "r" * 9, head, body)


def mcs_block(Ss: dict, R: dict, nboot: int) -> None:
    out = {}
    for s, S in Ss.items():
        evf = S.ev_frame(["week"])
        codes, _ = pd.factorize(pd.Series(pd.to_datetime(evf.week.to_numpy())), sort=True)
        L = np.column_stack([S.per_event("e_" + m, None, "ms")[0] for m in MODELS])
        out[s] = mcs(L, codes, MODELS, nboot=nboot)
        # block-length sensitivity
        out[s]["block_sensitivity"] = {str(bl): mcs(L, codes, MODELS, nboot=nboot, block=bl)["included"]
                                       for bl in (1, 2, 8)}
        # the same MCS on the pre-registered vega-scaled loss
        Lv = np.column_stack([S.per_event("ev_" + m, None, "ms")[0] for m in MODELS])
        o = mcs(Lv, codes, MODELS, nboot=nboot)
        out[s]["vega_loss"] = dict(included=o["included"], mcs_p=o["mcs_p"], mean_loss=o["mean_loss"])
    R["mcs"] = out


def write_mcs_table(R):
    head = [row([""] + [f"\\multicolumn{{4}}{{c}}{{{SLAB[s]}}}" for s in SPLITS]),
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
            row(["Model"] + ["Loss", "$p_{\\mathrm{MCS}}$", "In", "In$_{v}$"] * 3)]
    body = []
    for m in MODELS:
        cells = [m]
        for s in SPLITS:
            o = R["mcs"][s]
            cells += [fm(o["mean_loss"][m], 1), fm(o["mcs_p"][m], 3), "\\checkmark" if m in o["included"] else "",
                      "\\checkmark" if m in o["vega_loss"]["included"] else ""]
        body.append(row(cells))
    body += ["\\midrule", row(["Events / weeks"] + [f"\\multicolumn{{4}}{{c}}{{{fint(R['mcs'][s]['n_events'])} / "
                                                   f"{R['mcs'][s]['weeks']}}}" for s in SPLITS])]
    write_table("res_mcs.tex",
                "The 90\\% Model Confidence Set (10\\% level) \\citep{hansen2011}. Loss: event average of the "
                "per-event mean squared IV error (vol.\\ points$^2$). $T_{\\max}$ statistic, elimination of "
                "the model with the largest standardized excess loss, MCS $p$-values as running maxima, " + CAP["nb"] + " "
                "moving-block bootstrap draws of four consecutive announcement weeks. In: the model belongs to the "
                "90\\% MCS; In$_{v}$: the same with the pre-registered vega-scaled loss (squared price error over the "
                "BS vega at the quote's own IV). Common sample and conventions as in Table~\\ref{tab:res-errors}.",
                "tab:res-mcs",
                "l" + "rrcc" * 3, head, body)


REG_VARS = ["Intercept", "BMO", "Past move T2", "Past move T3", "Var.\\ ratio T2", "Var.\\ ratio T3", "VIX T2",
            "VIX T3", "Spread T2", "Spread T3", "Price T2", "Price T3", "Wing share", "Deep share",
            "Mean DTE (10 days)"]


WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
REG_KEY_VARS = ["Past move T3", "Var.\\ ratio T3", "VIX T2", "VIX T3"]
REG_BOOT = 999
# losses of the regressions: the per-event mean squared IV error (the pre-registered regression table), and, as a
# post-freeze sensitivity check, the per-event RMSE in IV points and the pre-registered vega-scaled error, squared and
# as an RMSE.  Keys of the IV loss keep their names (KouQ_minus_BSHV_mse, ..._rmse).
REG_LOSSES = {"mse": ("e_", "ms"), "rmse": ("e_", "rms"), "vega_mse": ("ev_", "ms"), "vega_rmse": ("ev_", "rms")}


def _cluster_parts(groups: list, n: int, k: int):
    """Sparse group-indicator matrices and small-sample factors of the two-way variance (V1 + V2 - V12)."""
    from scipy import sparse
    g12 = pd.Series(groups[0]).astype(str) + "|" + pd.Series(groups[1]).astype(str)
    parts = []
    for g, sign in ((groups[0], 1.0), (groups[1], 1.0), (g12.to_numpy(), -1.0)):
        codes, uniq = pd.factorize(pd.Series(g).astype(str), sort=True)
        G = len(uniq)
        D = sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(G, n))
        c = G / (G - 1) * (n - 1) / (n - k) if G > 1 else 1.0
        parts.append((D, sign * c))
    return parts


def _twoway_t(beta_j, h, U, parts):
    """Two-way clustered t of one coefficient for each column of U (residuals): V_jj = sum of signed, scaled
    sums over groups of (sum_i h_i u_i)^2, with h = row j of (X'X)^-1 X' (no eigenvalue clipping)."""
    H = h[:, None] * U
    v = np.zeros(U.shape[1])
    for D, c in parts:
        v += c * (np.asarray(D @ H) ** 2).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, beta_j / np.sqrt(np.where(v > 0, v, 1.0)), np.nan)


def wild_cluster_p(y, X, j, groups: list, boot_codes, nb: int = REG_BOOT, seed: int = SEED) -> dict:
    """Wild cluster restricted bootstrap (Webb six-point weights drawn at the level of boot_codes, the clustering
    dimension with fewer clusters) of the two-way clustered t of coefficient j; H0: beta_j = 0."""
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    P = XtXi @ X.T
    beta = P @ y
    parts = _cluster_parts(groups, n, k)
    h = P[j]
    t0 = float(_twoway_t(np.array([beta[j]]), h, (y - X @ beta)[:, None], parts)[0])
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fit_r, u_r = Xr @ br, y - Xr @ br
    codes, uniq = pd.factorize(pd.Series(boot_codes).astype(str), sort=True)
    G = len(uniq)
    rng = np.random.default_rng(seed)
    V = WEBB[rng.integers(0, 6, size=(G, nb))]
    Ys = fit_r[:, None] + u_r[:, None] * V[codes]
    Bs = P @ Ys
    Us = Ys - X @ Bs
    ts = _twoway_t(Bs[j], h, Us, parts)
    ok = np.isfinite(ts)
    p = float(np.mean(np.abs(ts[ok]) >= abs(t0))) if ok.any() and np.isfinite(t0) else np.nan
    return dict(t=t0, p=p, draws=int(ok.sum()), clusters=G)


def regress_block(Ss: dict, R: dict) -> None:
    out = {}
    for s, S in Ss.items():
        ev = S.ev_frame(["firm_id", "quarter", "when_kind", "tercile_past_move", "tercile_ratio", "tercile_vix",
                         "tercile_spread", "tercile_price"])
        n_q = S.cnt(S.all)
        wing = S.cnt(S.Q.delta_bin.to_numpy() == 1) / n_q
        deep = S.cnt(S.Q.delta_bin.to_numpy() == 3) / n_q
        dte = S.bc(S.col("dte"), S.all) / n_q / 10
        X = [np.ones(S.n), (ev.when_kind.astype(str).to_numpy() == "BMO").astype(float)]
        for c in ("tercile_past_move", "tercile_ratio", "tercile_vix", "tercile_spread", "tercile_price"):
            v = ev[c].to_numpy(float)
            X += [(v == 2).astype(float), (v == 3).astype(float)]
        X += [wing, deep, dte]
        X = np.column_stack(X)
        okr = np.isfinite(X).all(1) & np.all([np.isfinite(ev[c].to_numpy(float)) for c in
                                              ("tercile_past_move", "tercile_ratio", "tercile_vix",
                                               "tercile_spread", "tercile_price")], axis=0)
        res = {}
        for lk, (pre, fn) in REG_LOSSES.items():
            L = {m: S.per_event(pre + m, None, fn)[0] for m in ("Kou-SEJ-Q", "BS-HV", "DJ-implied")}
            for dk, b in (("BSHV", "BS-HV"), ("DJimpl", "DJ-implied")):
                key = f"KouQ_minus_{dk}_{lk}"
                y = L["Kou-SEJ-Q"] - L[b]
                k = okr & np.isfinite(y)
                # drop regressors without variation in this split (e.g. a tercile with no events)
                keep = [0] + [j for j in range(1, X.shape[1]) if np.std(X[k, j]) > 0]
                gf, gq = ev.firm_id.astype(str).to_numpy()[k], ev.quarter.astype(str).to_numpy()[k]
                Xk, yk = X[:, keep][k], y[k]
                o = ols_cluster(yk, Xk, [gf, gq])
                o1 = ols_cluster(yk, Xk, [gf])
                oq = ols_cluster(yk, Xk, [gq])
                beta, se, se1, seq = (np.full(X.shape[1], np.nan) for _ in range(4))
                beta[keep], se[keep], se1[keep], seq[keep] = o["beta"], o["se"], o1["se"], oq["se"]
                Gq = o["clusters"][1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    tt = beta / se
                p_t = [float(2 * sst.t.sf(abs(x), Gq - 1)) if np.isfinite(x) and Gq > 1 else np.nan for x in tt]
                # post-freeze sensitivity of the key coefficients: wild cluster restricted bootstrap (Webb weights by
                # quarter) and quarter fixed effects with firm-clustered standard errors
                wcr, qfe = {}, {}
                qd = pd.get_dummies(pd.Series(gq), dtype=float).to_numpy()
                for v in REG_KEY_VARS:
                    jj = REG_VARS.index(v)
                    if jj not in keep:
                        continue
                    wcr[v] = wild_cluster_p(yk, Xk, keep.index(jj), [gf, gq], gq)
                    Xf = np.column_stack([Xk[:, 1:], qd])
                    of = ols_cluster(yk, Xf, [gf])
                    jf = keep.index(jj) - 1
                    bf, sf = float(of["beta"][jf]), float(of["se"][jf])
                    qfe[v] = dict(beta=bf, se=sf, t=bf / sf if sf > 0 else np.nan)
                res[key] = dict(vars=REG_VARS, beta=beta.tolist(), se=se.tolist(), se_firm_only=se1.tolist(),
                                se_quarter_only=seq.tolist(), p_t_quarters_minus_one=p_t, n=o["n"],
                                firms=o["clusters"][0], quarters=Gq, r2=o["r2"], mean_y=float(np.mean(yk)),
                                loss=lk, wild_cluster=wcr, quarter_fe_firm_cluster=qfe)
        out[s] = res
    R["regress"] = out


def fpw(p) -> str:
    """Bootstrap p-value: $<$0.001 when no draw reached the statistic (999 draws)."""
    return "$<$0.001" if p == 0 else fm(p, 3)


def write_regress_table(R):
    keys = ["KouQ_minus_BSHV_mse", "KouQ_minus_DJimpl_mse"]
    head = [row([""] + [f"\\multicolumn{{2}}{{c}}{{{SLAB[s]}}}" for s in SPLITS]),
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
            row(["Regressor"] + ["Q $-$ BS-HV", "Q $-$ DJ-impl."] * 3)]
    body = []
    for j, v in enumerate(REG_VARS):
        cb, cs = [v], [""]
        for s in SPLITS:
            for k in keys:
                o = R["regress"][s][k]
                b, se = o["beta"][j], o["se"][j]
                cb.append(fm(b, 2))
                cs.append(f"({fm(se, 2)})" if np.isfinite(se) else "")
        body += [row(cb), row(cs)]
    body.append("\\midrule")
    for lab, f in (("Mean of $d$", lambda o: fm(o["mean_y"], 2)), ("Events", lambda o: fint(o["n"])),
                   ("Firms / quarters", lambda o: f"{o['firms']} / {o['quarters']}"), ("$R^2$", lambda o: fm(o["r2"], 3))):
        body.append(row([lab] + [f(R["regress"][s][k]) for s in SPLITS for k in keys]))
    nq = {s: R["regress"][s]["KouQ_minus_BSHV_mse"]["quarters"] for s in SPLITS}
    write_table("res_regress.tex",
                "Regressions of per-event loss differentials (mean squared IV error, IV points$^2$; not the "
                "pre-registered vega-scaled metric) on the pre-registered characteristics, common sample. Q $-$ BS-HV: "
                "Kou-SEJ-Q minus BS-HV; Q $-$ DJ-impl.: Kou-SEJ-Q minus DJ-implied; negative coefficients favor "
                "Kou-SEJ-Q. Tercile dummies (T1 omitted) use the development-sample cut points; wing and deep shares "
                "are the event's shares of quotes with $|\\Delta|$ in 0.15--0.35 and 0.65--0.85. Standard errors in "
                "parentheses, two-way clustered by firm and calendar quarter \\citep{cameron2011}. The development "
                f"sample has only {nq['dev']} quarter clusters (the holdout {nq['holdout']}), so its standard errors "
                "are not used for inference; Table~\\ref{tab:res-regress-alt} gives, for the key coefficients, "
                "wild-cluster bootstrap $p$-values and the same regressions with other losses.", "tab:res-regress",
                "l" + "r" * 6, head, body, size="\\scriptsize")
    # post-freeze sensitivity table: key coefficients under four losses and four kinds of inference
    lab_loss = {"mse": "IV, squared", "rmse": "IV, RMSE", "vega_mse": "vega, squared", "vega_rmse": "vega, RMSE"}
    lab_var = {"Past move T3": "Past move T3", "Var.\\ ratio T3": "Var.\\ ratio T3", "VIX T2": "VIX T2",
               "VIX T3": "VIX T3"}
    head2 = [row(["", "", f"\\multicolumn{{2}}{{c}}{{{SLAB['dev']}}}", f"\\multicolumn{{5}}{{c}}{{{SLAB['holdout']}}}"]),
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-9}",
             row(["Regressor", "Loss", "Coef.", "$p_{\\mathrm{WCR}}$", "Coef.", "$t_{\\mathrm{2w}}$",
                  "$t_{\\mathrm{firm}}$", "$t_{\\mathrm{FE}}$", "$p_{\\mathrm{WCR}}$"])]
    body2 = []
    for dk, title, vars_ in (("DJimpl", "A. Kou-SEJ-Q minus DJ-implied", ["Past move T3", "VIX T2", "VIX T3"]),
                             ("BSHV", "B. Kou-SEJ-Q minus BS-HV", ["Past move T3", "Var.\\ ratio T3"])):
        if body2:
            body2.append("\\midrule")
        body2.append(panel(title, 9))
        for v in vars_:
            for lk in REG_LOSSES:
                cells = [lab_var[v] if lk == "mse" else "", lab_loss[lk]]
                for s in ("dev", "holdout"):
                    o = R["regress"][s][f"KouQ_minus_{dk}_{lk}"]
                    j = REG_VARS.index(v)
                    b, se, se1 = o["beta"][j], o["se"][j], o["se_firm_only"][j]
                    w = o["wild_cluster"].get(v, {})
                    f = o["quarter_fe_firm_cluster"].get(v, {})
                    if s == "dev":
                        cells += [fm(b), fpw(w.get("p", np.nan))]
                    else:
                        cells += [fm(b), fm(b / se if se else np.nan), fm(b / se1 if se1 else np.nan),
                                  fm(f.get("t", np.nan)), fpw(w.get("p", np.nan))]
                body2.append(row(cells))
    write_table("res_regress_alt.tex",
                "Post-freeze sensitivity check of Table~\\ref{tab:res-regress} (not pre-registered): the key "
                "coefficients of the loss-differential regressions with four per-event losses (IV difference or the "
                "pre-registered vega-scaled error, as the mean squared error or as the RMSE of the event) and four kinds "
                "of inference. $t_{\\mathrm{2w}}$: two-way (firm, quarter) clustered, as in "
                "Table~\\ref{tab:res-regress}; $t_{\\mathrm{firm}}$: clustered by firm only; $t_{\\mathrm{FE}}$: with "
                "calendar-quarter fixed effects and standard errors clustered by firm, which absorb most of the "
                "variation of the VIX terciles and so test a within-quarter effect; $p_{\\mathrm{WCR}}$: wild cluster "
                f"restricted bootstrap $p$-value of the two-way $t$ ({REG_BOOT} draws of Webb's six-point weights by "
                f"calendar quarter, the dimension with fewer clusters: {nq['dev']} in the development sample, "
                f"{nq['holdout']} in the holdout). With {nq['dev']} clusters the development $p$-values are coarse, and "
                "no development standard error is used for inference.", "tab:res-regress-alt", "ll" + "r" * 7, head2,
                body2, size="\\scriptsize")


CUTS = [("year", "Year", "year", None), ("timing", "Timing", "when_kind", ["AMC", "BMO"]),
        ("delta", "$|\\Delta|$ bin", "delta_bin", [1, 2, 3]), ("dte", "DTE bin (days)", "dte_bin", [1, 2, 3]),
        ("past", "Past $|$move$|$ tercile", "tercile_past_move", [1, 2, 3]),
        ("ratio", "Implied/hist.\\ variance tercile", "tercile_ratio", [1, 2, 3]),
        ("vix", "VIX tercile", "tercile_vix", [1, 2, 3]), ("spread", "Spread tercile", "tercile_spread", [1, 2, 3]),
        ("price", "Price tercile", "tercile_price", [1, 2, 3])]
LEVEL_LAB = {"delta": {1: "0.15--0.35", 2: "0.35--0.65", 3: "0.65--0.85"}, "dte": {1: "5--15", 2: "16--30", 3: "31--45"}}


def cut_levels(S, key, col, levels):
    if levels is None:
        levels = sorted(pd.unique(S.Q[col].dropna()).tolist())
    out = []
    for lv in levels:
        v = S.Q[col]
        mk = (v.astype(str).to_numpy() == str(lv)) if key == "timing" else (v.to_numpy(float) == float(lv))
        lab = LEVEL_LAB.get(key, {}).get(lv, f"T{int(lv)}" if key not in ("year", "timing") else str(lv))
        out.append((lv, lab, mk))
    return out


def cuts_block(Ss: dict, R: dict) -> None:
    out = {}
    for s, S in Ss.items():
        d = {}
        for key, title, col, levels in CUTS:
            rows_ = []
            for lv, lab, mk in cut_levels(S, key, col, levels):
                ne = int((S.cnt(mk) > 0).sum())
                rows_.append(dict(level=jsonable(lv), label=lab, n_events=ne, n_quotes=int(mk.sum()),
                                  rmse={m: S.rmse(m, mk) for m in MODELS},
                                  rmse_vega={m: S.rmse(m, mk, pre="ev_") for m in MODELS},
                                  bias={m: S.mean("e_" + m, mk) for m in MODELS},
                                  mc_vs_bshv={m: S.mc(m, "BS-HV", mk) for m in MODELS if m != "BS-HV"},
                                  red_vs_bshv={m: S.red(m, "BS-HV", mk).scale(100) for m in MODELS if m != "BS-HV"}))
            d[key] = dict(title=title, rows=rows_)
        out[s] = d
    R["cuts"] = out


def write_cuts_tables(R):
    for s in SPLITS:
        head = [row(["Cut", "Events"] + [SHORT[m] for m in MODELS])]
        body = []
        for key, title, col, levels in CUTS:
            c = R["cuts"][s][key]
            body.append(panel(title, 11))
            for r in c["rows"]:
                body.append(row(["\\quad " + r["label"], fint(r["n_events"])] + [fm(r["rmse"][m].pt) for m in MODELS]))
        where = {"dev": f"development sample (announcements of {YRS['common']['dev']} only: no 2020 event has the "
                        "four prior announcements that DJ-hist and Kou-SEJ-P need)",
                 "holdout": f"holdout sample ({YRS['common']['holdout']})",
                 "all": f"both samples ({YRS['common']['all']})"}[s]
        if s == "dev" and YRS["common"]["dev"].startswith("2020"):
            where = f"development sample ({YRS['common']['dev']})"
        write_table(f"res_cuts_{s}.tex",
                    f"Pre-event RMSE in implied-volatility points (event averages) by the pre-registered cuts, "
                    f"{where}, common sample. Quote-level cuts ($|\\Delta|$ at the quote's own IV, days to expiration) average "
                    "the per-event RMSE over the event's quotes in the bin; event-level cuts use terciles fixed on "
                    "the development sample (implied/historical variance: $\\sigma_J^{2,Q}/\\sigma_J^{2,"
                    "\\mathrm{hist}}$). Events: events with quotes in the cell.", f"tab:res-cuts-{s}",
                    "lr" + "r" * len(MODELS), head, body, size="\\scriptsize")


def post_block(Sp: dict, Sx: dict, R: dict) -> None:
    out = {}
    for s in SPLITS:
        P, X = Sp[s], Sx[s]
        d = dict(n_events_post=P.n, n_quotes_post=P.nq, n_events_change=X.n, n_quotes_change=X.nq,
                 post_rmse={m: P.rmse(m, pre="ep_") for m in MODELS},
                 post_rmse_vega={m: P.rmse(m, pre="evp_") for m in MODELS},
                 post_bias={m: P.mean("ep_" + m) for m in MODELS},
                 post_red_vs_bshv={m: P.red(m, "BS-HV", pre="ep_").scale(100) for m in MODELS if m != "BS-HV"},
                 post_red_vega_vs_bshv={m: P.red(m, "BS-HV", pre="evp_").scale(100) for m in MODELS
                                        if m != "BS-HV"},
                 change_rmse={m: X.rmse(m, pre="ec_") for m in MODELS},
                 change_bias={m: X.mean("ec_" + m) for m in MODELS})
        # ATM crush: per (event, expiration) the contract nearest the forward
        Q = X.Q.copy()
        Q["r_"] = Q.groupby(["event_id", "expiration"]).absm.rank(method="first")
        A = Q[Q.r_ == 1].copy()
        A["mkt"] = (A.iv - A.iv_post) * 100
        cr = {}
        wk = A.week.astype(str).to_numpy()
        for m in MODELS:
            A["pr_" + m] = (A["IV_" + m] - A["IV_" + m + "_post"]) * 100
            pr, mk = A["pr_" + m].to_numpy(float), A.mkt.to_numpy(float)
            ok = np.isfinite(pr) & np.isfinite(mk)
            ev_err = pd.Series((pr - mk)[ok] ** 2).groupby(A.event_id.to_numpy()[ok]).mean() ** 0.5
            ent = dict(mean_pred=float(pd.Series(pr[ok]).groupby(A.event_id.to_numpy()[ok]).mean().mean()),
                       rmse=float(ev_err.mean()))
            if m in MZ_CRUSH_MODELS:
                o = ols_cluster(mk[ok], np.column_stack([np.ones(ok.sum()), pr[ok]]), [wk[ok]])
                ent.update(mz_a=float(o["beta"][0]), mz_b=float(o["beta"][1]), mz_se_b=float(o["se"][1]),
                           mz_r2=o["r2"])
            else:
                ent.update(mz_a=None, mz_b=None, mz_se_b=None, mz_r2=None)
            cr[m] = ent
        d["atm_crush"] = dict(n_pairs=int(len(A)), n_events=int(A.event_id.nunique()),
                              market_mean=float(A.groupby("event_id").mkt.mean().mean()), models=cr)
        out[s] = d
    R["post"] = out


def write_post_tables(R):
    head = [row([""] + [f"\\multicolumn{{3}}{{c}}{{{LAB['post'][s]}}}" for s in SPLITS]),
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
            row(["Model"] + ["RMSE", "Red.\\ vs BS-HV (\\%)", "Red.\\ vega (\\%)"] * 3)]
    body = [row(["Events"] + sum([[fint(R["post"][s]["n_events_post"]), "", ""] for s in SPLITS], [])),
            row(["Quotes"] + sum([[fint(R["post"][s]["n_quotes_post"]), "", ""] for s in SPLITS], [])), "\\midrule"]
    for m in MODELS:
        cells = [m]
        for s in SPLITS:
            p = R["post"][s]
            red = p["post_red_vs_bshv"].get(m)
            rv = p["post_red_vega_vs_bshv"].get(m)
            cells += [fm(p["post_rmse"][m].pt), fci(red, 1) if red is not None else "--",
                      fm(rv.pt, 1) if rv is not None else "--"]
        body.append(row(cells))
    write_table("res_post.tex",
                "Post-event pricing errors: event-average RMSE in implied-volatility points at $d_{\\mathrm{post}}$ of "
                "the contracts quoted at $d_{\\mathrm{pre}}$ (quotes passing the filters at $d_{\\mathrm{post}}$), "
                "each model priced with its background diffusion only, and the reduction relative to BS-HV with 90\\% "
                "event-bootstrap interval; Red.\\ vega: the reduction with the pre-registered vega-scaled error (price "
                "error over the BS vega at the post-event quote's own IV), the statistic of P1. DJ-hist and Kou-SEJ-P "
                "share the BS-HV background, so their post-event prices equal BS-HV's. Mkt-ATM at "
                "$d_{\\mathrm{post}}$ uses the post-event ATM IV (information of $d_{\\mathrm{post}}$): it is a "
                "reference, not a forecast." + ("" if YRS["post"]["dev"].startswith("2020") else
                                                 " The development post-event sample, like the common sample, has "
                                                 "no 2020 event."), "tab:res-post", "l" + "rlr" * 3, head, body)
    head = [row([""] + [f"\\multicolumn{{4}}{{c}}{{{LAB['change'][s]}}}" for s in SPLITS]),
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
            row(["Model"] + ["Change", "Crush", "RMSE", "MZ"] * 3)]
    body = [row(["Market crush"] + sum([["", fm(R["post"][s]["atm_crush"]["market_mean"]), "", ""] for s in SPLITS],
                                       [])),
            row(["Events"] + sum([[fint(R["post"][s]["n_events_change"]), fint(R["post"][s]["atm_crush"]["n_events"]),
                                   "", ""] for s in SPLITS], [])),
            "\\midrule"]
    for m in MODELS:
        cells = [m]
        for s in SPLITS:
            c = R["post"][s]["atm_crush"]["models"][m]
            cells += [fm(R["post"][s]["change_rmse"][m].pt), fm(c["mean_pred"]), fm(c["rmse"]),
                      fm(c["mz_b"], 2) if c["mz_b"] is not None else "--"]
        body.append(row(cells))
    write_table("res_crush.tex",
                "The pre-to-post change in implied volatility. Change: event-average RMSE of the predicted minus the "
                "market change in IV from $d_{\\mathrm{pre}}$ to $d_{\\mathrm{post}}$, quotes passing the filters on "
                "both dates. Crush at the money: for each event and expiration the contract closest to the forward; "
                "market crush $\\mathrm{IV}_{\\mathrm{pre}}-\\mathrm{IV}_{\\mathrm{post}}$ (event average) against the "
                "crush each model predicts (its pre-event IV minus its post-event IV); RMSE: event average of the "
                "per-event RMSE of predicted minus market crush; MZ: slope of the regression of the market crush on "
                "the predicted crush (announcement-week clusters; -- for the models without an announcement "
                "component, whose predicted crush is close to zero). All in vol.\\ points. Mkt-ATM uses the "
                "post-event ATM IV and is a reference, not a forecast.", "tab:res-crush", "l" + "rrrr" * 3, head,
                body)



def eep_block(Sa: dict, Ss: dict, R: dict) -> None:
    out = {}
    for s in SPLITS:
        A, C = Sa[s], Ss[s]
        d = {}
        for meth, S_, col, base, am in (("FD Kou-SEJ-Q", A, "EEP_KouQ", "Kou-SEJ-Q", AM),
                                        ("CRR-HV", C, "EEP_CRR", "BS-HV", "CRR-HV")):
            Q = S_.Q
            need = (~Q.is_call) | (Q.q > 0)
            g = {}
            for lab, mk in (("puts", ~Q.is_call), ("puts, |delta| 0.15-0.35", (~Q.is_call) & (Q.delta_bin == 1)),
                            ("puts, |delta| 0.35-0.65", (~Q.is_call) & (Q.delta_bin == 2)),
                            ("puts, |delta| 0.65-0.85", (~Q.is_call) & (Q.delta_bin == 3)),
                            ("calls with a dividend", Q.is_call & (Q.q > 0))):
                x = Q.loc[mk & need, col].to_numpy(float)
                pe = Q.loc[mk & need, "P_" + base].to_numpy(float)
                ivd = ((Q.loc[mk & need, "IV_" + am] - Q.loc[mk & need, "IV_" + base]) * 100).to_numpy(float)
                hs = 0.5 * (Q.loc[mk & need, "ask"] - Q.loc[mk & need, "bid"]).to_numpy(float)
                ok = np.isfinite(x)
                x, pe, ivd, hs = x[ok], pe[ok], ivd[ok], hs[ok]
                if not len(x):
                    g[lab] = dict(n=0)
                    continue
                pct = x / pe * 100
                # the premium against the half-spread of the quote (review addition): how often early exercise is
                # large enough to matter against the cost of trading the option
                g[lab] = dict(n=int(len(x)), median=float(np.median(x)), p90=float(np.quantile(x, 0.9)),
                              median_pct=float(np.nanmedian(pct)), p90_pct=float(np.nanquantile(pct, 0.9)),
                              median_iv=float(np.nanmedian(ivd)), p90_iv=float(np.nanquantile(ivd, 0.9)),
                              share_pos=float(np.mean(x > 1e-12) * 100),
                              share_gt_half_spread=float(np.mean(x > hs) * 100),
                              median_over_half_spread=float(np.median(x / hs)))
            puts = (~S_.Q.is_call).to_numpy()
            eff = dict(rmse_eu=S_.rmse(base, puts), rmse_am=S_.rmse(am, puts), red=S_.red(am, base, puts).scale(100),
                       bias_eu=S_.mean("e_" + base, puts), bias_am=S_.mean("e_" + am, puts),
                       all_rmse_eu=S_.rmse(base), all_rmse_am=S_.rmse(am), all_red=S_.red(am, base).scale(100),
                       all_bias_eu=S_.mean("e_" + base), all_bias_am=S_.mean("e_" + am))
            dc = (S_.Q.is_call & (S_.Q.q > 0)).to_numpy()
            nc = (S_.Q.is_call & (S_.Q.q == 0)).to_numpy()
            eff.update(div_rmse_eu=S_.rmse(base, dc), div_rmse_am=S_.rmse(am, dc), div_red=S_.red(am, base, dc).scale(100),
                       div_bias_eu=S_.mean("e_" + base, dc), div_bias_am=S_.mean("e_" + am, dc),
                       nodiv_rmse_eu=S_.rmse(base, nc), nodiv_rmse_am=S_.rmse(am, nc),
                       nodiv_red=S_.red(am, base, nc).scale(100), n_div_calls=int(dc.sum()))
            for b in (1, 2, 3):
                mk = puts & (S_.Q.delta_bin.to_numpy() == b)
                eff[f"red_bin{b}"] = S_.red(am, base, mk).scale(100)
                eff[f"rmse_eu_bin{b}"] = S_.rmse(base, mk)
                eff[f"rmse_am_bin{b}"] = S_.rmse(am, mk)
            d[meth] = dict(groups=g, put_errors=eff, n_events=S_.n, n_quotes=S_.nq)
        # the finite-difference and the binomial premium on the same quotes of the American subsample (review
        # addition): a high correlation means that the gain for dividend calls comes from American exercise under
        # the continuous yield, which both methods share, not from the solver
        QA = A.Q
        cor = {}
        for lab, mk in (("puts", ~QA.is_call), ("calls with a dividend", QA.is_call & (QA.q > 0))):
            a_, b_ = QA.loc[mk, "EEP_KouQ"].to_numpy(float), QA.loc[mk, "EEP_CRR"].to_numpy(float)
            ok = np.isfinite(a_) & np.isfinite(b_)
            cor[lab] = dict(n=int(ok.sum()), corr=float(np.corrcoef(a_[ok], b_[ok])[0, 1]) if ok.sum() > 2 else np.nan)
        d["fd_vs_crr_premium"] = cor
        # Model Confidence Set on the American subsample, with Kou-SEJ-Q-Am among the models
        evf = A.ev_frame(["week"])
        codes, _ = pd.factorize(pd.Series(pd.to_datetime(evf.week.to_numpy())), sort=True)
        L = np.column_stack([A.per_event("e_" + m, None, "ms")[0] for m in MODELS + [AM]])
        d["mcs_with_american"] = mcs(L, codes, MODELS + [AM], nboot=A.W.shape[0])
        out[s] = d
    R["eep"] = out


def write_eep_table(R):
    head = [row(["", ""] + [f"\\multicolumn{{6}}{{c}}{{{LAB['american'][s]}}}" for s in ("dev", "holdout")]),
            "\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}",
            row(["Method", "Quotes"] + ["$n$", "Median (\\$)", "P90 (\\$)", "Median (\\%)", "$>$HS (\\%)",
                                        "Med./HS"] * 2)]
    body = [panel("A. Early-exercise premium (American minus European price)", 14)]
    for meth in ("FD Kou-SEJ-Q", "CRR-HV"):
        for lab in ("puts", "puts, |delta| 0.15-0.35", "puts, |delta| 0.35-0.65", "puts, |delta| 0.65-0.85",
                    "calls with a dividend"):
            cells = [meth if lab == "puts" else "", lab.replace("|delta|", "$|\\Delta|$").replace("0.15-0.35", "0.15--0.35")
                     .replace("0.35-0.65", "0.35--0.65").replace("0.65-0.85", "0.65--0.85")]
            for s in ("dev", "holdout"):
                g = R["eep"][s][meth]["groups"][lab]
                if not g.get("n"):
                    cells += ["0", "--", "--", "--", "--", "--"]
                else:
                    cells += [fint(g["n"]), fm(g["median"], 3), fm(g["p90"], 3), fm(g["median_pct"], 2),
                              fm(g["share_gt_half_spread"], 1), fm(g["median_over_half_spread"], 2)]
            body.append(row(cells))
    body += ["\\midrule", panel("B. Errors of the European and the American model: events, RMSE in IV points "
                                "(event average) European, American, and the reduction (\\%) with 90\\% interval", 14)]
    for meth, eu, am in (("FD Kou-SEJ-Q", "Kou-SEJ-Q", "Kou-SEJ-Q-Am"), ("CRR-HV", "BS-HV", "CRR-HV")):
        for lab, k in (("all quotes", "all"), ("calls with a dividend", "div"), ("all puts", ""),
                       ("puts, $|\\Delta|$ 0.15--0.35", "_bin1"), ("puts, $|\\Delta|$ 0.35--0.65", "_bin2"),
                       ("puts, $|\\Delta|$ 0.65--0.85", "_bin3")):
            cells = [f"{am} vs {eu}" if k == "all" else "", lab]
            for s in ("dev", "holdout"):
                e = R["eep"][s][meth]["put_errors"]
                if k in ("all", "div"):
                    ru, ra, rd = e[k + "_rmse_eu"], e[k + "_rmse_am"], e[k + "_red"]
                else:
                    ru, ra, rd = e["rmse_eu" + k], e["rmse_am" + k], e["red" + k]
                cells += [fint(R["eep"][s][meth]["n_events"]) if k == "all" else "", fm(ru.pt), fm(ra.pt),
                          f"\\multicolumn{{3}}{{r}}{{{fci(rd, 1)}}}"]
            body.append(row(cells))
    write_table("res_eep.tex",
                "Early exercise. Panel A: distribution of the early-exercise premium of the American Kou-SEJ-Q "
                "(finite differences, stratified 10\\% subsample of events) and of CRR-HV (binomial control variate, "
                "all quotes), for puts by $|\\Delta|$ bin and for calls whose life holds an ex-dividend date; median "
                "(\\%) is relative to the European price; $>$HS: share of quotes whose premium exceeds the half-spread "
                "$(\\mathrm{ask}-\\mathrm{bid})/2$ of the quote, and Med./HS the median ratio of the premium to the "
                "half-spread (post-freeze additions, descriptive). Panel B: event-average RMSE in implied-volatility points "
                "under the European and the American model (second and third column of each block) and the reduction "
                "from using the American price, with 90\\% event-bootstrap intervals; Kou-SEJ-Q-Am on the subsample "
                "with its own price, CRR-HV on the common sample. Market IVs are European inversions of American "
                "quotes; Kou-SEJ-Q is calibrated to such IVs at the money.", "tab:res-eep", "ll" + "rrrrrr" * 2, head,
                body, size="\\scriptsize")


# ------------------------------------------------------------------------------------------------ premium and P vs Q
def premium_block(EV: pd.DataFrame, E: pd.DataFrame, R: dict, chk: dict, cluster: str | None = None) -> None:
    """Earnings variance premium.  cluster=None: the pre-registered event bootstrap; 'week' / 'firm': the cluster
    bootstrap of the post-freeze sensitivity check (same statistics, other draws)."""
    d0 = EV[EV.in_sample.astype(bool) & EV.dj_available.astype(bool)].copy()
    d0["z2"] = d0.realized_log_move ** 2 - d0.sigma_hv ** 2 * d0.diffusion_days / TD_YEAR
    d0["week"] = (d0.E - pd.to_timedelta(d0.E.dt.weekday, unit="D")).dt.normalize()
    n_drop = int(d0.z2.isna().sum())
    d0 = d0[d0.z2.notna()].sort_values("event_id")
    # post-freeze exploratory: the announcement variance of the same decomposition on the trading clock
    # (estimate_firms.py, data/derived/premium_events.parquet); the calendar-clock statistics are unchanged
    tr = pd.read_parquet(F_PREMEV, columns=["event_id", "dj_sigma_J2_tr", "z2"])
    d0 = d0.merge(tr.rename(columns={"z2": "z2_premev"}), on="event_id", how="left").sort_values("event_id")
    if cluster is None:
        chk["premium_events_match"] = dict(
            events=int(len(d0)), missing_trading=int(d0.dj_sigma_J2_tr.isna().sum()),
            max_abs_diff_z2=float((d0.z2 - d0.z2_premev).abs().max()),
            verdict="pass" if (d0.dj_sigma_J2_tr.notna().all() and float((d0.z2 - d0.z2_premev).abs().max()) < 1e-12)
            else "fail")

    def weights(d):
        if cluster:
            return cluster_weights(d[CLUSTER_COL[cluster]].to_numpy())
        return boot_weights(len(d))

    def ratio(d, col="dj_sigma_J2"):
        d = d.sort_values("event_id")
        n = len(d)
        if n < MIN_EVENTS_VERDICT:
            return None
        num, den = d[col].to_numpy(float), d.z2.to_numpy(float)
        W = weights(d)
        b = (W @ num) / (W @ den)
        return dict(n=n, ratio=float(num.mean() / den.mean()), lo=pctl(b)[0], hi=pctl(b)[1],
                    mean_J2=float(num.mean()), mean_z2=float(den.mean()))

    out = dict(n_dropped_z2_missing=n_drop)
    for s in SPLITS:
        ds = d0 if s == "all" else d0[d0.is_dev.astype(bool) == (s == "dev")]
        o = dict(overall=ratio(ds), by_vix={str(t): ratio(ds[ds.tercile_vix == t]) for t in (1, 2, 3)},
                 priced=ratio(ds[ds.event_id.isin(E.event_id)]))
        o["overall_tr"] = ratio(ds, "dj_sigma_J2_tr")
        o["priced_tr"] = ratio(ds[ds.event_id.isin(E.event_id)], "dj_sigma_J2_tr")
        # joint bootstrap of the high-minus-low VIX difference
        ds = ds.sort_values("event_id")
        W = weights(ds)
        den = ds.z2.to_numpy(float)
        tv = ds.tercile_vix.to_numpy(float)
        for col, sfx in (("dj_sigma_J2", ""), ("dj_sigma_J2_tr", "_tr")):
            num = ds[col].to_numpy(float)
            rt = {}
            for t in (1, 3):
                mk = (tv == t).astype(float)
                rt[t] = Stat(num[mk > 0].mean() / den[mk > 0].mean(), (W @ (num * mk)) / (W @ (den * mk)))
            o["vix_high_minus_low" + sfx] = rt[3] - rt[1]
            o["overall_stat" + sfx] = Stat(o["overall" + sfx]["ratio"], (W @ num) / (W @ den))
        out[s] = o
    # agreement with the Estimation job's numbers (shared definition)
    if F_ESTJSON.exists() and cluster is None:
        ej = json.loads(F_ESTJSON.read_text(encoding="utf-8")).get("premium", {})
        diffs = []
        for s in SPLITS:
            a, b = out[s]["overall"], ej.get("overall", {}).get(s)
            if a and b:
                diffs.append(max(abs(a["ratio"] - b["ratio"]), abs(a["lo"] - b["lo"]), abs(a["hi"] - b["hi"]),
                                 abs(a["n"] - b["n"])))
            for t in ("1", "2", "3"):
                a, b = out[s]["by_vix"][t], ej.get("by_vix", {}).get(s, {}).get(t)
                if a and b:
                    diffs.append(max(abs(a["ratio"] - b["ratio"]), abs(a["lo"] - b["lo"]), abs(a["hi"] - b["hi"]),
                                     abs(a["n"] - b["n"])))
        chk["premium_vs_estimation_job"] = dict(comparisons=len(diffs), max_abs_diff=float(max(diffs)) if diffs else None,
                                                verdict="pass" if diffs and max(diffs) < 1e-10 else "fail")
        dtr = []
        for s in SPLITS:
            a, b = out[s]["overall_tr"], ej.get("clock", {}).get("overall", {}).get(s)
            if a and b:
                dtr.append(max(abs(a["ratio"] - b["ratio"]), abs(a["lo"] - b["lo"]), abs(a["hi"] - b["hi"]),
                               abs(a["n"] - b["n"])))
        chk["premium_trading_clock_vs_estimation_job"] = dict(
            comparisons=len(dtr), max_abs_diff=float(max(dtr)) if dtr else None,
            verdict="pass" if len(dtr) == len(SPLITS) and max(dtr) < 1e-10 else "fail")
    R["premium"] = out


def price_weekly(E: pd.DataFrame, chk: dict) -> pd.DataFrame:
    W = pd.read_parquet(F_WEEKLY)
    W = W[W.keep.astype(bool) & W.settle_validated.fillna(False).astype(bool) & W.payoff.notna()].copy()
    cols = ["event_id", "sigma_hv", "hist_sigma_J", "n_past", "dj_available", "dj_sigma_bg2", "dj_sigma_J2", "t_E",
            "pP", "eta1P", "eta2P", "sig_bg_Q", "pQ", "eta1Q", "eta2Q", "p_prereg", "eta1_prereg", "eta2_prereg",
            "EabsZ_P", "EabsZ_Q"]
    W = W.merge(E[cols + ["week"]], on="event_id", how="inner")
    W = W.sort_values(["event_id", "expiration", "call_put", "strike"]).reset_index(drop=True)
    for m in WEEKLY_MODELS:
        W["P_" + m] = np.nan
    n_cap = 0
    for (eid, x), g in W.groupby(["event_id", "expiration"], sort=False):
        idx = g.index.to_numpy()
        e = g.iloc[0]
        S, T, r, q, dte = float(e.S_pre), float(e["T"]), float(e.r), float(e.q), float(e.dte)
        Tc = dte / CAL_YEAR
        K, ic = g.strike.to_numpy(float), g.is_call.to_numpy(bool)
        if not (T > 0):
            continue
        tE = float(e.t_E)
        if not (0 < tE < T):
            tE, n_cap = 0.5 * T, n_cap + len(idx)
        hv = float(e.sigma_hv)
        if np.isfinite(hv) and hv > 0:
            W.loc[idx, "P_BS-HV"] = kd.bs_price(S, K, T, r, hv, ic, q)
            if int(e.n_past) >= 4 and np.isfinite(e.hist_sigma_J):
                W.loc[idx, "P_DJ-hist"] = kd.bs_price(S, K, T, r, math.sqrt(hv ** 2 + e.hist_sigma_J ** 2 / T), ic, q)
            if np.isfinite(e.eta1P):
                m = KouSEJ(Kou(sigma=hv, r=r, q=q), ScheduledJump(tE, float(e.pP), float(e.eta1P), float(e.eta2P)))
                W.loc[idx, "P_Kou-SEJ-P"] = cos_vec(m, S, K, T, ic)
        a = float(e.atm_iv_pre)
        if np.isfinite(a) and a > 0:
            W.loc[idx, "P_Mkt-ATM"] = kd.bs_price(S, K, T, r, a * math.sqrt(Tc / T), ic, q)
        bg2, J2 = float(e.dj_sigma_bg2), float(e.dj_sigma_J2)
        djv = bool(e.dj_available) and np.isfinite(bg2) and np.isfinite(J2) and bg2 > 0 and J2 > 0
        if djv:
            W.loc[idx, "P_DJ-implied"] = kd.bs_price(S, K, T, r, math.sqrt((bg2 * Tc + J2) / T), ic, q)
            if np.isfinite(e.p_prereg):
                m = KouSEJ(Kou(sigma=math.sqrt(bg2 * Tc / T), r=r, q=q),
                           ScheduledJump(tE, float(e.p_prereg), float(e.eta1_prereg), float(e.eta2_prereg)))
                W.loc[idx, "P_Kou-SEJ-Q-prereg"] = cos_vec(m, S, K, T, ic)
        if np.isfinite(e.sig_bg_Q):
            m = KouSEJ(Kou(sigma=float(e.sig_bg_Q) * math.sqrt(Tc / T), r=r, q=q),
                       ScheduledJump(tE, float(e.pQ), float(e.eta1Q), float(e.eta2Q)))
            W.loc[idx, "P_Kou-SEJ-Q"] = cos_vec(m, S, K, T, ic)
    W["disc_payoff"] = W.payoff * np.exp(-W.r * W["T"])
    Sv, Kv, Tv, rv, qv = (W[c].to_numpy(float) for c in ("S_pre", "strike", "T", "r", "q"))
    icv = W.is_call.to_numpy(bool)
    for m in WEEKLY_MODELS:
        P = W["P_" + m].to_numpy(float)
        W["IV_" + m] = ivinv(P, Sv, Kv, Tv, rv, icv, qv)
        W["e_" + m] = (W["IV_" + m] - W.iv) * 100
        W["ae_" + m] = (W["P_" + m] - W.mid).abs()
        W["pe_" + m] = (W["P_" + m] - W.disc_payoff) / W.S_pre * 100
        W["pd_" + m] = (W["P_" + m] - W.disc_payoff)
    # independent re-pricing of a few weekly Kou-SEJ-Q / Kou-SEJ-P prices by quadrature over the announcement law
    rng = np.random.default_rng(SEED)
    sub = W[np.isfinite(W["P_Kou-SEJ-P"]) & np.isfinite(W["P_Kou-SEJ-Q"])]
    pick = sub.iloc[np.sort(rng.choice(len(sub), size=min(40, len(sub)), replace=False))] if len(sub) else sub
    dq = []
    for _, w in pick.iterrows():
        T, Tc = float(w["T"]), float(w.dte) / CAL_YEAR
        tE = float(w.t_E) if 0 < float(w.t_E) < T else 0.5 * T
        kind = "call" if w.is_call else "put"
        jP = ScheduledJump(tE, float(w.pP), float(w.eta1P), float(w.eta2P))
        jQ = ScheduledJump(tE, float(w.pQ), float(w.eta1Q), float(w.eta2Q))
        vP = mixture_price_bs(jP, float(w.S_pre), float(w.strike), T, float(w.r), float(w.q), float(w.sigma_hv), kind)[0]
        vQ = mixture_price_bs(jQ, float(w.S_pre), float(w.strike), T, float(w.r), float(w.q),
                              float(w.sig_bg_Q) * math.sqrt(Tc / T), kind)[0]
        dq += [abs(vP - w["P_Kou-SEJ-P"]), abs(vQ - w["P_Kou-SEJ-Q"])]
    chk["weekly_cos_vs_quadrature"] = dict(comparisons=len(dq), max_abs_diff=float(max(dq)) if dq else None,
                                           verdict="pass" if dq and max(dq) < 1e-6 else "fail",
                                           t_E_capped_quotes=int(n_cap))
    return W


def pq_block(Ss: dict, Sv: dict, Wk: pd.DataFrame, R: dict, nboot: int, cluster: str | None = None) -> dict:
    """P vs Q: fit to mids, realized payoffs (weekly settlement; post-event mid), expected absolute move.
    cluster: bootstrap of the weekly sample (None = events, the pre-registered draws)."""
    out = {}
    # payoff comparisons need finite prices only (requiring finite IVs would select on the price level)
    wcommon = np.logical_and.reduce([np.isfinite(Wk["P_" + m].to_numpy(float)) for m in WEEKLY_MODELS])
    Ks = {}
    for s in SPLITS:
        S = Ss[s]
        d = dict(fit_red_Q_vs_P=S.red("Kou-SEJ-Q", "Kou-SEJ-P").scale(100),
                 fit_red_Qpre_vs_P=S.red("Kou-SEJ-Q-prereg", "Kou-SEJ-P").scale(100),
                 fit_rmse_P=S.rmse("Kou-SEJ-P"), fit_rmse_Q=S.rmse("Kou-SEJ-Q"))
        # expected absolute announcement move against the realized absolute move (events of the common sample)
        ev = S.ev_frame(["EabsZ_P", "EabsZ_Q", "realized_log_move"])
        x = ev.realized_log_move.abs().to_numpy(float)
        aP = np.abs(ev.EabsZ_P.to_numpy(float) - x) * 100
        aQ = np.abs(ev.EabsZ_Q.to_numpy(float) - x) * 100
        ok = np.isfinite(aP) & np.isfinite(aQ)
        sP, sQ = S.evmean(aP, ok), S.evmean(aQ, ok)
        d.update(mae_absmove_P=sP, mae_absmove_Q=sQ,
                 absmove_red_P_vs_Q=Stat(1 - sP.pt / sQ.pt, 1 - sP.b / sQ.b).scale(100),
                 mean_EabsZ_P=float(np.nanmean(ev.EabsZ_P)) * 100, mean_EabsZ_Q=float(np.nanmean(ev.EabsZ_Q)) * 100,
                 mean_absmove=float(np.nanmean(x)) * 100)
        # realized value: post-event mid of the same contract
        V = Sv[s]
        d.update(post_mid_n_events=V.n, post_mid_n_quotes=V.nq,
                 post_mid_rmse={m: V.rmse(m, pre="rv_") for m in MODELS},
                 post_mid_bias={m: V.mean("rv_" + m) for m in MODELS},
                 post_mid_red_P_vs_Q=V.red("Kou-SEJ-P", "Kou-SEJ-Q", pre="rv_").scale(100))
        # weekly settlement payoffs
        wm = wcommon & (Wk.is_dev.astype(bool).to_numpy() if s == "dev" else
                        (~Wk.is_dev.astype(bool).to_numpy() if s == "holdout" else np.ones(len(Wk), bool)))
        K = Sample(Wk[wm], f"weekly_{s}", nboot, SEED, cluster)
        Ks[s] = K
        if K.n:
            ivok = np.logical_and.reduce([np.isfinite(K.col("e_" + m)) for m in WEEKLY_MODELS])
            d.update(weekly_n_events=K.n, weekly_n_quotes=K.nq, weekly_n_quotes_iv=int(ivok.sum()),
                     weekly_years=span(K.Q.year.to_numpy(float)),
                     weekly_payoff_rmse={m: K.rmse(m, pre="pe_") for m in WEEKLY_MODELS},
                     weekly_payoff_bias={m: K.mean("pe_" + m) for m in WEEKLY_MODELS},
                     weekly_payoff_red_P_vs_Q=K.red("Kou-SEJ-P", "Kou-SEJ-Q", pre="pe_").scale(100),
                     weekly_payoff_red_P_vs_Qpre=K.red("Kou-SEJ-P", "Kou-SEJ-Q-prereg", pre="pe_").scale(100),
                     weekly_fit_rmse={m: K.rmse(m, ivok) for m in WEEKLY_MODELS},
                     weekly_fit_red_Q_vs_P=K.red("Kou-SEJ-Q", "Kou-SEJ-P", ivok).scale(100),
                     weekly_mean_payoff_pct=float(np.mean(K.col("disc_payoff") / K.col("S_pre")) * 100))
        else:
            d.update(weekly_n_events=0, weekly_n_quotes=0)
        out[s] = d
    R["p_vs_q"] = out
    return Ks


def write_premium_table(R):
    P, Q = R["premium"], R["p_vs_q"]
    head = [row([""] + [f"\\multicolumn{{2}}{{c}}{{{SNAME[s]}}}" for s in SPLITS]),
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
            row([""] + ["$n$", "Estimate [90\\% CI]"] * 3)]
    yev = " / ".join(SLAB_EVENTS[s].split(" ", 1)[1] for s in SPLITS)
    ycm = " / ".join(YRS["common"][s] for s in SPLITS)
    body = [panel("A. Earnings variance premium $\\overline{\\sigma_J^{2,Q}}/\\overline{z^2}$, primary-sample "
                  f"announcements of {yev}", 7)]

    def pr(o):
        return [fint(o["n"]), f"{fm(o['ratio'])} [{fm(o['lo'])}, {fm(o['hi'])}]"] if o else ["", "--"]
    body.append(row(["All primary-sample events"] + sum([pr(P[s]["overall"]) for s in SPLITS], [])))

    def wkrow(lab, key):
        cells = []
        for s in SPLITS:
            w = wkc(R, "premium", s, key)
            cells += ["", fciw(w) if w else "--"]
        return row([f"\\quad week-clustered interval{lab}"] + cells)
    body.append(wkrow("", "overall"))
    # the VIX terciles themselves are in Table est-premium (the same numbers); the P8 statistic is their difference
    body.append(row(["High minus low VIX tercile"] + sum([["", fci(P[s]["vix_high_minus_low"])] for s in SPLITS], [])))
    body.append(wkrow("", "vix_high_minus_low"))
    body.append(row(["Events of the priced sample"] + sum([pr(P[s]["priced"]) for s in SPLITS], [])))
    # post-freeze exploratory: the trading clock (Appendix app:est-premium-ts)
    body.append(row(["Trading clock$^{\\dagger}$, all primary-sample events"]
                    + sum([pr(P[s].get("overall_tr")) for s in SPLITS], [])))
    body.append(row(["\\quad high minus low VIX tercile"]
                    + sum([["", fci(P[s]["vix_high_minus_low_tr"]) if P[s].get("vix_high_minus_low_tr") else "--"]
                           for s in SPLITS], [])))
    body.append(row(["\\quad events of the priced sample"] + sum([pr(P[s].get("priced_tr")) for s in SPLITS], [])))
    body += ["\\midrule", panel(f"B. Risk-neutral (Q) against historical (P) announcement law, common sample "
                                f"({ycm}) and its subsets", 7)]
    body.append(row(["Pre-event RMSE, Kou-SEJ-P (IV pts)"] + sum([[fint(R["errors"][s]["n_events"]),
                                                                  fci(Q[s]["fit_rmse_P"])] for s in SPLITS], [])))
    body.append(row(["Pre-event RMSE, Kou-SEJ-Q (IV pts)"] + sum([["", fci(Q[s]["fit_rmse_Q"])] for s in SPLITS], [])))
    body.append(row(["\\quad reduction Q vs P (\\%)"] + sum([["", fci(Q[s]["fit_red_Q_vs_P"], 1)] for s in SPLITS], [])))
    body.append(row(["Weekly payoff RMSE, Kou-SEJ-P (\\% of $S$)"] + sum(
        [[fint(Q[s]["weekly_n_events"]), fci(Q[s]["weekly_payoff_rmse"]["Kou-SEJ-P"]) if Q[s]["weekly_n_events"] else "--"]
         for s in SPLITS], [])))
    body.append(row(["Weekly payoff RMSE, Kou-SEJ-Q (\\% of $S$)"] + sum(
        [["", fci(Q[s]["weekly_payoff_rmse"]["Kou-SEJ-Q"]) if Q[s]["weekly_n_events"] else "--"] for s in SPLITS], [])))
    body.append(row(["\\quad reduction P vs Q (\\%)"] + sum(
        [["", fci(Q[s]["weekly_payoff_red_P_vs_Q"], 1) if Q[s]["weekly_n_events"] else "--"] for s in SPLITS], [])))
    body.append(row(["Post-event mid RMSE, Kou-SEJ-P (\\% of $S$)"] + sum(
        [[fint(Q[s]["post_mid_n_events"]), fci(Q[s]["post_mid_rmse"]["Kou-SEJ-P"])] for s in SPLITS], [])))
    body.append(row(["Post-event mid RMSE, Kou-SEJ-Q (\\% of $S$)"] + sum(
        [["", fci(Q[s]["post_mid_rmse"]["Kou-SEJ-Q"])] for s in SPLITS], [])))
    body.append(row(["\\quad reduction P vs Q (\\%)"] + sum([["", fci(Q[s]["post_mid_red_P_vs_Q"], 1)] for s in SPLITS],
                                                             [])))
    body.append(row(["MAE of $\\E|Z|$ vs $|x|$, Kou-SEJ-P (\\%)"] + sum(
        [[fint(R["errors"][s]["n_events"]), fci(Q[s]["mae_absmove_P"])] for s in SPLITS], [])))
    body.append(row(["MAE of $\\E|Z|$ vs $|x|$, Kou-SEJ-Q (\\%)"] + sum([["", fci(Q[s]["mae_absmove_Q"])]
                                                                        for s in SPLITS], [])))
    write_table("res_premium.tex",
                "The earnings variance premium and the comparison of the risk-neutral and historical announcement "
                "laws. Panel A: ratio of the mean option-implied announcement variance (two-expiry decomposition) "
                "to the mean diffusion-corrected squared realized move $z^2=x^2-\\sigma_{\\mathrm{HV}}^2d/252$ over "
                "primary-sample events (the definition of Table~\\ref{tab:est-premium}, which also gives the ratio by "
                "VIX tercile); under a flat background term structure a ratio above one is a variance risk premium, a "
                "statement about the two laws, not about mispricing. $^{\\dagger}$Trading clock: the same "
                "decomposition with maturities counted in NYSE trading days (Appendix~\\ref{app:est-premium-ts}), a "
                "post-freeze exploratory addition. Panel B: fit to pre-event mids "
                "(common sample); RMSE of the model price against the realized value of the contract, the "
                "discounted settlement payoff of earnings-week weeklies (secondary sample, priced from the frozen "
                "event parameters) or the post-event mid of the same contract; mean absolute error of the model's "
                "expected absolute announcement move against the realized absolute move. Panel A covers the "
                "primary-sample announcements of each sample period; Panel B is built on the common sample of "
                f"Table~\\ref{{tab:res-errors}}, so in the development column Panel A covers "
                f"{SLAB_EVENTS['dev'].split(' ', 1)[1]} and Panel B {YRS['common']['dev']} (weeklies: "
                f"{Q['dev'].get('weekly_years', '--')}). The pre-event RMSEs of "
                "Panel B are in IV-difference points; the P8 verdict uses the vega-scaled error "
                "(Table~\\ref{tab:res-predictions-b}). Brackets: 90\\% event-bootstrap intervals; week-clustered "
                "interval: the same statistic with announcement weeks resampled instead of events (sensitivity "
                "check, not pre-registered).", "tab:res-premium",
                "lrlrlrl", head, body, size="\\scriptsize")


# ------------------------------------------------------------------------------------------------ predictions
def predictions_block(Ss: dict, Sp: dict, R: dict, metric: str = "vega") -> dict:
    """Components of P1-P8 under one error metric: 'vega' = the pre-registered primary metric (price error / BS vega
    at the quote's own IV; post-event with the vega at d_post), 'iv' = the IV difference (sensitivity check).
    var: 'both' (no Kou-SEJ-Q variant involved), 'primary' (the frozen primary Kou-SEJ-Q), 'literal' (the literal
    pre-registered variant Kou-SEJ-Q-prereg, in place of the primary), 'secondary' (a second measure, reported and
    not counted), 'detail' (per-model rows, reported and not counted).  Overall verdict: primary = components 'both'
    + 'primary'; literal = 'both' + 'literal'.  metric_dep = False for the components that use no pricing error
    (premium ratios, payoff comparisons), which are the same under both metrics."""
    pre, post = METRICS[metric]["pre"], METRICS[metric]["post"]
    out = {}
    for s in SPLITS:
        S, P = Ss[s], Sp[s]
        db = S.Q.delta_bin.to_numpy()
        wing, atm, deep = db == 1, db == 2, db == 3
        pm = S.Q.tercile_past_move.to_numpy(float)
        vx = S.Q.tercile_vix.to_numpy(float)
        sp = S.Q.tercile_spread.to_numpy(float)
        ne = S.n
        C = []

        def var_of(m):
            return "primary" if m == "Kou-SEJ-Q" else ("literal" if m == "Kou-SEJ-Q-prereg" else "both")

        def add(pred, key, label, st, kind, a=0.0, b=None, var="both", n=None, unit="%", note="", md=True):
            C.append(dict(pred=pred, key=key, label=label, stat=st, kind=kind, a=a, b=b, var=var,
                          counted=var in ("both", "primary"), n_events=ne if n is None else int(n), unit=unit,
                          note=note, metric=metric if md else "none", metric_dep=md))

        for m in JUMP4 + ["Kou-SEJ-Q-prereg"]:
            add("P1", f"pre_{m}", f"pre-event RMSE reduction vs BS-HV, {m}", S.red(m, "BS-HV", pre=pre).scale(100),
                "ge", 30.0, var=var_of(m))
        for m in JUMP4 + ["Kou-SEJ-Q-prereg"]:
            add("P1", f"post_{m}", f"post-event RMSE reduction vs BS-HV, {m}", P.red(m, "BS-HV", pre=post).scale(100),
                "within", -5.0, 5.0, var=var_of(m), n=P.n)
        for m in JUMP4 + ["Kou-SEJ-Q-prereg"]:
            add("P2", f"wing_{m}", f"reduction wing minus ATM, {m}",
                (S.red(m, "BS-HV", wing, pre=pre) - S.red(m, "BS-HV", atm, pre=pre)).scale(100), "gt", var=var_of(m),
                unit="pp")
        t3, t1 = pm == 3, pm == 1
        for m in JUMP4 + ["Kou-SEJ-Q-prereg"]:
            add("P2", f"past_{m}", f"reduction top minus bottom past-move tercile, {m}",
                (S.red(m, "BS-HV", t3, pre=pre) - S.red(m, "BS-HV", t1, pre=pre)).scale(100), "gt", var=var_of(m),
                n=min((S.cnt(t3) > 0).sum(), (S.cnt(t1) > 0).sum()), unit="pp")
        # P3: no model below Mkt-ATM at the money: minimum over models of the difference (joint draws); ties within
        # TIE_TOL (DJ-implied equals Mkt-ATM inside the calibration expirations by construction) count as zero
        ref = S.rmse("Mkt-ATM", atm, pre=pre)
        diffs = {}
        for m in MODELS:
            if m == "Mkt-ATM":
                continue
            st = S.rmse(m, atm, pre=pre) - ref
            if abs(st.pt) < TIE_TOL:
                st = Stat(0.0, np.where(np.abs(st.b) < TIE_TOL, 0.0, st.b))
            diffs[m] = st
        mname = min(diffs, key=lambda k: diffs[k].pt)
        st3 = Stat(min(st.pt for st in diffs.values()), np.min(np.vstack([st.b for st in diffs.values()]), axis=0))
        add("P3", "min_atm", "min over models of ATM RMSE minus Mkt-ATM", st3, "nonneg", unit="vol4",
            note=SHORT[mname])
        oth = {m: st for m, st in diffs.items() if m != "DJ-implied"}
        mo = min(oth, key=lambda k: oth[k].pt)
        add("P3", "min_atm_exdj", "min over models other than DJ-implied of ATM RMSE minus Mkt-ATM",
            Stat(oth[mo].pt, np.min(np.vstack([st.b for st in oth.values()]), axis=0)), "nonneg", var="secondary",
            unit="vol4", note=SHORT[mo])
        for m, st in diffs.items():
            C.append(dict(pred="P3", key=f"atm_{m}", label=f"ATM RMSE minus Mkt-ATM, {m}", stat=st, kind="nonneg",
                          a=0.0, b=None, var="detail", counted=False, n_events=ne, unit="vol4", note="",
                          metric=metric, metric_dep=True))
        # P4: residuals largest in the top VIX and top spread terciles; judged on Kou-SEJ-Q (literal: Q-prereg), and
        # reported for every model (detail rows, not counted)
        nt = {lab: min((S.cnt(tv == t) > 0).sum() for t in (1, 2, 3)) for lab, tv in (("VIX", vx),
                                                                                    ("relative-spread", sp))}
        p4 = {}
        for m in MODELS:
            for lab, tv in (("VIX", vx), ("relative-spread", sp)):
                r_ = {t: S.rmse(m, tv == t, pre=pre) for t in (1, 2, 3)}
                p4[(lab, m)] = Stat(r_[3].pt - max(r_[1].pt, r_[2].pt), r_[3].b - np.maximum(r_[1].b, r_[2].b))
        for m in ("Kou-SEJ-Q", "Kou-SEJ-Q-prereg"):
            for lab in ("VIX", "relative-spread"):
                add("P4", f"{lab}_{m}", f"{m} RMSE, top {lab} tercile minus the larger of the others", p4[(lab, m)],
                    "gt", var=var_of(m), n=nt[lab], unit="vol")
        for m in MODELS:
            for lab in ("VIX", "relative-spread"):
                add("P4", f"all_{lab}_{m}", f"{m} RMSE, top {lab} tercile minus the larger of the others",
                    p4[(lab, m)], "gt", var="detail", n=nt[lab], unit="vol")
                C[-1]["counted"] = False
        # P5
        add("P5", "dj", "RMSE reduction DJ-implied vs DJ-hist", S.red("DJ-implied", "DJ-hist", pre=pre).scale(100),
            "gt")
        for m in ("Kou-SEJ-Q", "Kou-SEJ-Q-prereg"):
            add("P5", f"kou_{m}", f"RMSE reduction {m} vs Kou-SEJ-P", S.red(m, "Kou-SEJ-P", pre=pre).scale(100), "gt",
                var=var_of(m))
        # P6
        for m in ("Kou-SEJ-Q", "Kou-SEJ-Q-prereg"):
            iw, ia = S.red(m, "DJ-implied", wing, pre=pre), S.red(m, "DJ-implied", atm, pre=pre)
            add("P6", f"wing_{m}", f"shape gain vs DJ-implied, wing minus ATM, {m}", (iw - ia).scale(100), "gt",
                var=var_of(m), unit="pp")
            add("P6", f"atm_{m}", f"shape gain vs DJ-implied at the money, {m}", ia.scale(100), "within", -5.0, 5.0,
                var=var_of(m))
        # P7
        for b, mk in (("wing", wing), ("ATM", atm), ("deep", deep)):
            add("P7", f"bshv_{b}", f"BS-HV mean IV error, {b} bin", S.mean(pre + "BS-HV", mk), "lt", unit="vol")
        add("P7", "dj_wing_atm", "DJ-implied mean IV error, wing minus ATM",
            S.mean(pre + "DJ-implied", wing) - S.mean(pre + "DJ-implied", atm), "lt", unit="vol")
        # P8
        pr = R["premium"][s]
        add("P8", "ratio", "premium ratio minus one", Stat(pr["overall_stat"].pt - 1, pr["overall_stat"].b - 1), "gt",
            n=pr["overall"]["n"], unit="ratio", md=False)
        add("P8", "ratio_vix", "premium ratio, high minus low VIX tercile", pr["vix_high_minus_low"], "gt",
            n=min(pr["by_vix"]["1"]["n"], pr["by_vix"]["3"]["n"]), unit="ratio", md=False)
        # post-freeze exploratory: the same two components on the trading clock (reported, not counted)
        if pr.get("overall_tr"):
            add("P8", "ratio_tr", "premium ratio minus one, trading clock",
                Stat(pr["overall_stat_tr"].pt - 1, pr["overall_stat_tr"].b - 1), "gt", var="secondary",
                n=pr["overall_tr"]["n"], unit="ratio", md=False)
            add("P8", "ratio_vix_tr", "premium ratio, high minus low VIX tercile, trading clock",
                pr["vix_high_minus_low_tr"], "gt", var="secondary",
                n=min(pr["by_vix"]["1"]["n"], pr["by_vix"]["3"]["n"]), unit="ratio", md=False)
        q = R["p_vs_q"][s]
        add("P8", "fit_Kou-SEJ-Q", "fit to mids: RMSE reduction Kou-SEJ-Q vs Kou-SEJ-P",
            S.red("Kou-SEJ-Q", "Kou-SEJ-P", pre=pre).scale(100), "gt", var="primary")
        add("P8", "fit_Kou-SEJ-Q-prereg", "fit to mids: RMSE reduction Kou-SEJ-Q-prereg vs Kou-SEJ-P",
            S.red("Kou-SEJ-Q-prereg", "Kou-SEJ-P", pre=pre).scale(100), "gt", var="literal")
        if q.get("weekly_n_events"):
            add("P8", "weekly_Kou-SEJ-Q", "settlement payoffs (weeklies): RMSE reduction Kou-SEJ-P vs Kou-SEJ-Q",
                q["weekly_payoff_red_P_vs_Q"], "gt", var="primary", n=q["weekly_n_events"], md=False)
            add("P8", "weekly_Kou-SEJ-Q-prereg",
                "settlement payoffs (weeklies): RMSE reduction Kou-SEJ-P vs Kou-SEJ-Q-prereg",
                q["weekly_payoff_red_P_vs_Qpre"], "gt", var="literal", n=q["weekly_n_events"], md=False)
        add("P8", "postmid", "post-event mid: RMSE reduction Kou-SEJ-P vs Kou-SEJ-Q", q["post_mid_red_P_vs_Q"], "gt",
            var="secondary", n=q["post_mid_n_events"], md=False)
        for c in C:
            if c["kind"] == "nonneg":   # P3: predicted >= 0; a negative point estimate is the opposite sign
                c["verdict"] = ("too few events" if c["n_events"] < MIN_EVENTS_VERDICT else
                                "not evaluable" if not np.isfinite(c["stat"].pt) else
                                "holds" if c["stat"].pt >= 0 else "fails")
            else:
                c["verdict"] = judge(c["stat"], c["kind"], c["a"], c["b"], c["n_events"])
        agg = {}
        for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
            agg[p] = overall([c["verdict"] for c in C if c["pred"] == p and c["var"] in ("both", "primary")])
            agg[p + "_literal"] = overall([c["verdict"] for c in C if c["pred"] == p and c["var"] in ("both", "literal")])
        out[s] = dict(metric=METRICS[metric]["name"], components=C, overall=agg)
    return out


def metric_comparison(R: dict) -> dict:
    """Component and overall verdicts that differ between the pre-registered metric and the IV difference."""
    out = {}
    for s in SPLITS:
        V, I = R["predictions"][s], R["predictions_iv"][s]
        ci = {(c["pred"], c["key"]): c for c in I["components"]}
        flips = []
        for c in V["components"]:
            d = ci.get((c["pred"], c["key"]))
            if d is None or not c["metric_dep"] or c["var"] == "detail":
                continue
            if d["verdict"] != c["verdict"]:
                flips.append(dict(pred=c["pred"], key=c["key"], label=c["label"], var=c["var"], counted=c["counted"],
                                  vega=c["stat"], vega_verdict=c["verdict"], iv=d["stat"], iv_verdict=d["verdict"]))
        ov = {p: dict(vega=V["overall"][p], iv=I["overall"][p]) for p in V["overall"] if V["overall"][p] !=
              I["overall"][p]}
        out[s] = dict(component_flips=flips, overall_differences=ov)
    return out


PRED_TEXT = {
    "P1": "Event-jump models cut the pre-event RMSE vs BS-HV by $\\ge$30\\%; at $d_{\\mathrm{post}}$ the reduction is "
          "within $\\pm$5\\%",
    "P2": "The reduction is larger for $|\\Delta|$ 0.15--0.35 than at the money, and in the top past-move tercile",
    "P3": "No model has a lower ATM RMSE than the same-expiry market IV (Mkt-ATM)",
    "P4": "Residual errors are largest in the top VIX and top relative-spread terciles",
    "P5": "Option-implied announcement variance beats historical (DJ-implied, Kou-SEJ-Q vs DJ-hist, Kou-SEJ-P)",
    "P6": "The DE shape (Kou-SEJ-Q vs DJ-implied) helps more in the wings; $<$5\\% at the money",
    "P7": "BS-HV under-prices in every $|\\Delta|$ bin; DJ-implied under-prices the wings relative to the money",
    "P8": "Implied announcement variance exceeds realized, more so in high VIX; Q fits mids, P forecasts payoffs",
}
PRED_LABEL = {"ge": "$\\ge$", "gt": "$>0$", "lt": "$<0$", "within": "in", "nonneg": "$\\ge0$"}


def short_label(c) -> str:
    lab = c["label"]
    rep = [("pre-event RMSE reduction vs BS-HV, ", "pre: "), ("post-event RMSE reduction vs BS-HV, ", "post: "),
           ("reduction wing minus ATM, ", "wing $-$ ATM: "),
           ("reduction top minus bottom past-move tercile, ", "past-move T3 $-$ T1: "),
           ("min over models of ATM RMSE minus Mkt-ATM", "min over models: ATM RMSE $-$ Mkt-ATM"),
           ("min over models other than DJ-implied of ATM RMSE minus Mkt-ATM",
            "the same, models other than DJ-impl."),
           ("ATM RMSE minus Mkt-ATM, ", "ATM RMSE $-$ Mkt-ATM: "),
           (" RMSE, top VIX tercile minus the larger of the others", ": VIX T3 $-$ max(T1, T2)"),
           (" RMSE, top relative-spread tercile minus the larger of the others", ": spread T3 $-$ max(T1, T2)"),
           ("RMSE reduction ", ""), ("shape gain vs DJ-implied, wing minus ATM, ", "gain vs DJ-impl., wing $-$ ATM: "),
           ("shape gain vs DJ-implied at the money, ", "gain vs DJ-impl.\\ at the money: "),
           ("BS-HV mean IV error, ", "BS-HV bias, "),
           ("DJ-implied mean IV error, wing minus ATM", "DJ-impl.\\ bias, wing $-$ ATM"),
           ("premium ratio minus one", "premium ratio $-$ 1"),
           ("premium ratio, high minus low VIX tercile", "premium ratio, VIX T3 $-$ T1"),
           ("fit to mids: ", "mids: "), ("settlement payoffs (weeklies): ", "weekly payoffs: "),
           ("post-event mid: ", "post-event mids: "),
           ("Kou-SEJ-Q-prereg", "Q-prereg"), ("DJ-implied", "DJ-impl.")]
    for a, b in rep:
        lab = lab.replace(a, b)
    if c["var"] == "literal":
        lab += "$^{\\ast}$"
    elif c["var"] == "secondary":
        lab += "$^{\\dagger}$"
    return lab


def predicted_text(c) -> str:
    k = c["kind"]
    if k == "ge":
        return f"$\\ge${fm(c['a'], 0)}"
    if k == "within":
        return f"$\\pm${fm(c['b'], 0)}"
    return PRED_LABEL[k]


def ab(v: str) -> str:
    """A verdict as printed in the predictions tables (inconclusive abbreviated, as their caption says)."""
    return {"inconclusive": "inconcl.", "too few events": "too few"}.get(v, v)


def verdict_cell(R, s, p, key="predictions") -> str:
    o = R[key][s]["overall"]
    v = f"\\textbf{{{ab(o[p])}}}"
    if o[p + "_literal"] != o[p]:
        v += f" (lit.\\ {ab(o[p + '_literal'])})"
    return v


def adec(x, d: int, dmax: int = 4) -> int:
    """More decimals when a nonzero value would print as zero (a sign that decides a verdict must stay visible)."""
    if x is None or not np.isfinite(x) or x == 0:
        return d
    while d < dmax and round(abs(float(x)), d) == 0:
        d += 1
    return d


def comp_decimals(c) -> int:
    d = 2 if c["pred"] == "P1" else (1 if c["unit"] in ("%", "pp") else (4 if c["unit"] == "vol4" else 2))
    st = c["stat"]
    return adec(st.pt if isinstance(st, Stat) else st.get("pt"), d)


def p4_model_signs(R, key="predictions") -> dict:
    """Sign of the P4 components of every model (detail rows), by tercile kind: positive in both samples, negative
    in both, or mixed."""
    out = {}
    for lab in ("VIX", "relative-spread"):
        sg = {}
        for m in MODELS:
            v = [next(c for c in R[key][s]["components"] if c["key"] == f"all_{lab}_{m}")["stat"].pt
                 for s in ("dev", "holdout")]
            sg[m] = "positive" if all(x > 0 for x in v) else ("negative" if all(x < 0 for x in v) else "mixed")
        out[lab] = {k: [m for m in MODELS if sg[m] == k] for k in ("positive", "negative", "mixed")}
    return out


def write_predictions_table(R):
    head = [row(["", "", f"\\multicolumn{{4}}{{c}}{{{SLAB['dev']}}}", f"\\multicolumn{{4}}{{c}}{{{SLAB['holdout']}}}"]),
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
            row(["Prediction and component", "Pred.", "Estimate [90\\% CI]", "Week-cl.", "Verdict", "IV diff.",
                 "Estimate [90\\% CI]", "Week-cl.", "Verdict", "IV diff."])]
    bodies = {1: [], 2: []}
    Cd, Ch = R["predictions"]["dev"]["components"], R["predictions"]["holdout"]["components"]
    Id = {(c["pred"], c["key"]): c for c in R["predictions_iv"]["dev"]["components"]}
    Ih = {(c["pred"], c["key"]): c for c in R["predictions_iv"]["holdout"]["components"]}
    # the week-cluster bootstrap of the post-freeze sensitivity check (same statistics, other draws)
    Wd = {(c["pred"], c["key"]): c for c in (wkc(R, "predictions", "dev", "components") or [])}
    Wh = {(c["pred"], c["key"]): c for c in (wkc(R, "predictions", "holdout", "components") or [])}

    def wov(s, p):
        o = wkc(R, "predictions", s, "overall")
        if not o:
            return ""
        return ab(o[p]) if o[p] == R["predictions"][s]["overall"][p] else f"\\emph{{{ab(o[p])}}}"

    for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
        body = bodies[1 if p in ("P1", "P2", "P3", "P4") else 2]
        if body:
            body.append("\\addlinespace[3pt]")
        body.append(row([f"\\textbf{{{p}}} {PRED_TEXT[p]}", "", "", wov("dev", p), verdict_cell(R, "dev", p),
                         verdict_cell(R, "dev", p, "predictions_iv"), "", wov("holdout", p),
                         verdict_cell(R, "holdout", p), verdict_cell(R, "holdout", p, "predictions_iv")]))
        keys = [c["key"] for c in Cd if c["pred"] == p and c["var"] != "detail"] + [
            c["key"] for c in Ch if c["pred"] == p and c["var"] != "detail" and c["key"] not in {x["key"] for x in Cd}]
        for k in keys:
            cd = next((c for c in Cd if c["pred"] == p and c["key"] == k), None)
            ch = next((c for c in Ch if c["pred"] == p and c["key"] == k), None)
            c0 = cd or ch
            dd = comp_decimals(c0)
            same_note = bool(cd and ch and cd.get("note") and cd["note"] == ch["note"])

            def est(c, I, Wc):
                if c is None:
                    return ["--", "--", "--", "--"]
                d_ = max(dd, comp_decimals(c))
                e = fci(c["stat"], d_)
                if c.get("note") and not same_note:
                    e += f" ({c['note']})"
                wc = Wc.get((c["pred"], c["key"]))
                if wc is None:
                    wcell = "--"
                else:
                    wcell = fciw(wc["stat"], d_)
                    if wc["verdict"] != c["verdict"]:
                        wcell += f" \\emph{{{ab(wc['verdict'])}}}"
                ci = I.get((c["pred"], c["key"]))
                if not c["metric_dep"]:
                    iv = "same"
                elif ci is None:
                    iv = "--"
                else:
                    iv = f"{fm(ci['stat'].pt, max(dd, comp_decimals(ci)))} {ab(ci['verdict'])}"
                    if ci["verdict"] != c["verdict"]:
                        iv = f"\\emph{{{iv}}}"
                return [e, wcell, ab(c["verdict"]), iv]
            lab = short_label(c0) + (f" (lowest: {c0['note']})" if same_note else "")
            body.append(row(["\\quad " + lab, predicted_text(c0)] + est(cd, Id, Wd) + est(ch, Ih, Wh)))
    sg = p4_model_signs(R)["relative-spread"]
    lst = lambda L: ", ".join(L) if L else "none"  # noqa: E731
    p4txt = ("P4 is judged on the residuals of the primary Kou-SEJ-Q (Kou-SEJ-Q-prereg for the literal variant); "
             "the verdict depends on that choice: the spread component is positive in both samples for "
             f"{lst(sg['positive'])}, negative in both for {lst(sg['negative'])}"
             + (f" and of mixed sign for {lst(sg['mixed'])}" if sg["mixed"] else "")
             + " (all nine models in \\texttt{output/results\\_summary.json}).")
    po = R.get("p3_oos_atm", {})
    p3txt = ("" if not po else
             " P3: DJ-implied equals Mkt-ATM inside the calibration expirations, so its difference rests on the "
             f"out-of-calibration at-the-money quotes of {fint(po['dev']['n_events_oos_atm'])} (development) and "
             f"{fint(po['holdout']['n_events_oos_atm'])} (holdout) events; the minimum of {MIN_EVENTS_VERDICT} events "
             "counts the events of the component's sample, every event with at-the-money quotes.")
    cap1 = ("Pre-registered predictions P1--P4 (P5--P8 in Table~\\ref{tab:res-predictions-b}; "
            "\\texttt{output/preregistration.md}, written before any pricing error was computed), development and "
            "holdout separately. Estimates and verdicts use the pre-registered primary metric, the price error "
            "divided by the Black--Scholes vega at the quote's own IV (post-event: at $d_{\\mathrm{post}}$); IV diff.\\ "
            "repeats the point estimate and the verdict with the exact implied-volatility difference of the other "
            "tables, and Week-cl.\\ the interval with announcement weeks resampled, two sensitivity checks (in italics "
            "where the verdict differs). Bold: overall verdict of the prediction. Pre-registered failure rule: a "
            "component fails if the point estimate has the opposite sign or the 90\\% event-bootstrap interval "
            "excludes the predicted magnitude by more than its own width. $^{\\ast}$Literal pre-registered variant "
            "Kou-SEJ-Q-prereg in place of the primary Kou-SEJ-Q (overall verdict in parentheses when it differs); "
            "$^{\\dagger}$reported, not counted; inconcl.: inconclusive; too few: fewer than "
            f"{MIN_EVENTS_VERDICT} events, not judged. Notes below Table~\\ref{{tab:res-predictions-b}}.")
    cap2 = ("Pre-registered predictions P5--P8, continued from Table~\\ref{tab:res-predictions} (same conventions; "
            "same: the component uses no pricing error, so both metrics give it).")
    note = ("Notes to Tables~\\ref{tab:res-predictions} and~\\ref{tab:res-predictions-b}."
            " Reductions and gains in percent (pp: percentage points), errors and their differences in vol.\\ points, "
            "premium ratios unit-free. Operationalization of the failure rule: a component holds if the point "
            "estimate satisfies the prediction and is otherwise inconclusive; a prediction holds if every counted "
            "component holds and fails if any counted component fails; components with fewer than "
            f"{MIN_EVENTS_VERDICT} events are not judged. These rules and the statistic of each prediction were coded "
            "after the headline RMSEs of both samples had been displayed; afterwards no model or setting of the "
            "specification changed, the re-pricing after the data correction (deviation~(viii) of "
            "Section~\\ref{sec:res-design}) applied the frozen code to corrected inputs, and the re-pricings after "
            "later edits of non-numerical code reproduced every frozen price. The two P8 rows on the trading clock "
            "use the announcement variance of the same decomposition with maturities counted in trading days "
            "(Appendix~\\ref{app:est-premium-ts}), a post-freeze exploratory addition that is reported and not "
            "counted; no verdict depends on them. " + wk_note(R)
            + " Its column gives the interval and, in italics, the verdict the failure rule gives with it where that "
            "differs (in the row of a prediction, the overall verdict); every reported verdict uses the pre-registered "
            "event bootstrap." + p3txt + " The primary Kou-SEJ-Q (shape from the firm's history, ATM calibration) "
            "is a deviation from the pre-registration recorded in \\texttt{output/spec\\_freeze.json}. "
            + CAPX["skew"] + " " + p4txt + " Common sample and conventions as in Table~\\ref{tab:res-errors}.")
    colspec = ">{\\raggedright\\arraybackslash}p{4.0cm}lllllllll"
    L = [HEADER] + table_lines(cap1, "tab:res-predictions", colspec, head, bodies[1], size="\\scriptsize") + \
        table_lines(cap2, "tab:res-predictions-b", colspec, head, bodies[2], note=note, size="\\scriptsize")
    (TAB / "res_predictions.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ figures
def fig_moneyness(Ss: dict, R: dict):
    from kousej.plotting import set_paper_style, SERIES, INK2, plt
    set_paper_style()
    mods = ["BS-HV", "BS-IVlong", "DJ-hist", "Kou-SEJ-P", "DJ-implied", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg"]
    cols = {m: SERIES[i % len(SERIES)] for i, m in enumerate(mods)}
    mk = dict(zip(mods, "osD^vP<"))
    fig, axs = plt.subplots(2, 2, figsize=(6.27, 5.2), sharey="row")
    edges = np.array(KBINS)
    cent = (edges[:-1] + edges[1:]) / 2
    out = {}
    for j, s in enumerate(("dev", "holdout")):
        S = Ss[s]
        k = S.col("k_std")
        kb = np.digitize(k, edges) - 1
        ax = axs[0, j]
        od = {}
        for i, m in enumerate(mods):
            e = S.col("e_" + m)
            pts, los, his = [], [], []
            for b in range(len(cent)):
                mm = (kb == b) & np.isfinite(e)
                se_, n_ = S.bc(e, mm), S.cnt(mm)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pt = se_.sum() / n_.sum() if n_.sum() else np.nan
                    bb = (S.W @ se_) / (S.W @ n_)
                lo, hi = pctl(bb)
                pts.append(pt), los.append(lo), his.append(hi)
            pts, los, his = map(np.array, (pts, los, his))
            off = (i - 3) * 0.035
            ax.errorbar(cent + off, pts, yerr=[pts - los, his - pts], marker=mk[m], ms=3, lw=0.9, capsize=1.2,
                        color=cols[m], label=m)
            od[m] = dict(center=cent.tolist(), mean=pts.tolist(), lo=los.tolist(), hi=his.tolist())
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"({'ab'[j]}) {SLAB[s].replace('--', '–')}: mean IV error", loc="left")
        ax.set_xlabel(r"standardized moneyness $\ln(K/F)/(\sigma_{\mathrm{ATM}}\sqrt{\tau})$")
        if j == 0:
            ax.set_ylabel("model $-$ market IV (vol. points)")
        ax2 = axs[1, j]
        x = np.arange(3)
        ob = {}
        for i, m in enumerate(mods):
            v = [R["cuts"][s]["delta"]["rows"][b]["rmse"][m] for b in range(3)]
            pt = np.array([st.pt for st in v])
            lo = np.array([st.lo for st in v])
            hi = np.array([st.hi for st in v])
            ax2.errorbar(x + (i - 3) * 0.1, pt, yerr=[pt - lo, hi - pt], marker=mk[m], ms=3, lw=0, elinewidth=0.9,
                         capsize=1.2, color=cols[m], label=m)
            ob[m] = dict(rmse=pt.tolist(), lo=lo.tolist(), hi=hi.tolist())
        ax2.set_xticks(x, ["0.15–0.35", "0.35–0.65", "0.65–0.85"])
        ax2.set_xlabel(r"$|\Delta|$ at the quote's own IV")
        ax2.set_title(f"({'cd'[j]}) {SLAB[s].replace('--', '–')}: RMSE by $|\\Delta|$ bin", loc="left")
        if j == 0:
            ax2.set_ylabel("RMSE (vol. points, event average)")
        out[s] = dict(by_moneyness=od, by_delta=ob)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "fig_res_moneyness.pdf")
    plt.close(fig)
    R["fig_moneyness"] = out


def fig_mc_cuts(R: dict):
    from kousej.plotting import set_paper_style, SERIES, INK2, plt
    set_paper_style()
    mods = ["DJ-hist", "Kou-SEJ-P", "DJ-implied", "Kou-SEJ-Q"]
    labels = []
    for key, title, col, levels in CUTS:
        levs = []
        for s in ("dev", "holdout"):
            for r in R["cuts"][s][key]["rows"]:
                if (key, r["label"]) not in levs:
                    levs.append((key, r["label"]))
        labels += levs
    ttl = {k: t for k, t, _, _ in CUTS}
    fig, axs = plt.subplots(1, 2, figsize=(6.27, 6.4), sharey=True)
    y = np.arange(len(labels))[::-1]
    for j, s in enumerate(("dev", "holdout")):
        ax = axs[j]
        for i, m in enumerate(mods):
            pts, los, his = [], [], []
            for key, lab in labels:
                r = next((r for r in R["cuts"][s][key]["rows"] if r["label"] == lab), None)
                st = r["mc_vs_bshv"][m] if r else None
                pts.append(st.pt if st else np.nan), los.append(st.lo if st else np.nan), his.append(st.hi if st else np.nan)
            pts, los, his = map(np.array, (pts, los, his))
            ax.errorbar(pts, y + (i - 1.5) * 0.17, xerr=[pts - los, his - pts], fmt="osD^"[i], ms=2.6, lw=0,
                        elinewidth=0.8, capsize=1, color=SERIES[i], label=m)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(f"({'ab'[j]}) {SLAB[s].replace('--', '–')}", loc="left")
        ax.set_xlabel("mispricing captured vs BS-HV")
    ylabs = []
    prev = None
    for key, lab in labels:
        t = ttl[key].replace("\\ ", " ").replace("$|$", "|").replace("--", "–")
        ylabs.append(f"{t}: {lab.replace('--', '–')}" if key != prev else lab.replace("--", "–"))
        prev = key
    axs[0].set_yticks(y, ylabs)
    axs[0].tick_params(axis="y", labelsize=6.5)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig_res_mc_cuts.pdf")
    plt.close(fig)


def fig_showcase(Ss: dict, E: pd.DataFrame, R: dict):
    from kousej.plotting import set_paper_style, SERIES, INK, INK2, plt
    from matplotlib.ticker import MaxNLocator
    set_paper_style()
    picks = []
    for s in ("dev", "holdout"):
        S = Ss[s]
        Q = S.Q
        near = Q.groupby("event_id").expiration.transform("min")
        qn = Q[Q.expiration == near]
        g = qn.groupby("event_id").agg(n=("strike", "size"), nc=("is_call", "sum"))
        g["np_"] = g.n - g.nc
        ok_ev = g[(g.n >= 12) & (g.nc >= 3) & (g.np_ >= 3)].index
        rq, ind = S.per_event("e_Kou-SEJ-Q", None, "rms")
        med = float(np.median(rq[ind]))
        cand = pd.DataFrame(dict(event_id=S.ids, rmse=rq)).set_index("event_id").loc[lambda d: d.index.isin(ok_ev)]
        ev = E.set_index("event_id")
        cand = cand[ev.loc[cand.index, "calib_ok"].fillna(False).astype(bool).to_numpy()]
        cand["dist"] = (cand.rmse - med).abs()
        firms = set()
        for eid, r_ in cand.sort_values("dist").iterrows():
            f = ev.loc[eid, "firm_id"]
            if f in firms:
                continue
            firms.add(f)
            picks.append((s, int(eid), float(r_.rmse), med))
            if len(firms) == 2:
                break
    fig, axs = plt.subplots(2, 2, figsize=(6.27, 5.0))
    info = []
    ev = E.set_index("event_id")
    for ax, (s, eid, rq, med) in zip(axs.ravel(), picks):
        S = Ss[s]
        Q = S.Q[S.Q.event_id == eid]
        x0 = Q.expiration.min()
        q = Q[Q.expiration == x0]
        e = ev.loc[eid]
        Sx, T, r, qd, dte = float(e.S_pre), float(q["T"].iloc[0]), float(q.r.iloc[0]), float(q.q.iloc[0]), float(q.dte.iloc[0])
        Tc = dte / CAL_YEAR
        F = Sx * math.exp((r - qd) * T)
        kx = np.log(q.strike.to_numpy(float) / F)
        ivm = q.iv.to_numpy(float) * 100
        ivb = np.nan_to_num(q.iv_bid.to_numpy(float) * 100, nan=0.0)
        iva = q.iv_ask.to_numpy(float) * 100
        for call, mkr in ((True, "o"), (False, "^")):
            mm = q.is_call.to_numpy(bool) == call
            ax.errorbar(kx[mm], ivm[mm], yerr=[np.clip(ivm[mm] - ivb[mm], 0, None), np.clip(iva[mm] - ivm[mm], 0, None)],
                        fmt=mkr, ms=2.6, mfc="white", color=INK, lw=0, elinewidth=0.7, capsize=0,
                        label=f"market {'calls' if call else 'puts'} (bid-ask)")
        kk = np.linspace(kx.min() - 0.01, kx.max() + 0.01, 41)
        KK = F * np.exp(kk)
        icg = KK >= F
        curves = []
        if np.isfinite(e.sig_bg_Q):
            curves.append(("Kou-SEJ-Q", SERIES[0], "-", KouSEJ(Kou(sigma=float(e.sig_bg_Q) * math.sqrt(Tc / T), r=r, q=qd),
                                                               ScheduledJump(float(e.t_E), float(e.pQ), float(e.eta1Q),
                                                                             float(e.eta2Q)))))
        if np.isfinite(e.eta1P):
            curves.append(("Kou-SEJ-P", SERIES[1], "-.", KouSEJ(Kou(sigma=float(e.sigma_hv), r=r, q=qd),
                                                                ScheduledJump(float(e.t_E), float(e.pP), float(e.eta1P),
                                                                              float(e.eta2P)))))
        if np.isfinite(e.p_prereg) and e.dj_sigma_bg2 > 0:
            curves.append(("Kou-SEJ-Q-prereg", SERIES[2], ":", KouSEJ(Kou(sigma=math.sqrt(e.dj_sigma_bg2 * Tc / T), r=r, q=qd),
                                                                       ScheduledJump(float(e.t_E), float(e.p_prereg),
                                                                                     float(e.eta1_prereg),
                                                                                     float(e.eta2_prereg)))))
        for lab, col, ls, mod in curves:
            pr = cos_vec(mod, Sx, KK, T, icg)
            ax.plot(kk, ivinv(pr, Sx, KK, T, r, icg, qd) * 100, color=col, ls=ls, lw=1.2, label=lab)
        if e.dj_sigma_bg2 > 0 and e.dj_sigma_J2 > 0:
            ax.axhline(math.sqrt((e.dj_sigma_bg2 * Tc + e.dj_sigma_J2) / T) * 100, color=SERIES[3], ls="--", lw=0.9,
                       label="DJ-implied")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.axhline(float(e.sigma_hv) * 100, color=INK2, ls=(0, (1, 2)), lw=0.9, label="BS-HV")
        ax.set_title(f"{e.act_symbol} {pd.Timestamp(e.E):%Y-%m-%d} {e.when_kind}, {int(dte)} days, "
                     f"move {float(e.realized_log_move) * 100:+.1f}%", loc="left", fontsize=7.5)
        ax.set_xlabel(r"$\ln(K/F)$")
        ax.set_ylabel("implied volatility (%)")
        info.append(dict(split=s, event_id=eid, symbol=str(e.act_symbol), E=str(pd.Timestamp(e.E).date()),
                         when=str(e.when_kind), dte=int(dte), move=float(e.realized_log_move), rmse_KouQ=rq,
                         split_median_rmse_KouQ=med, n_quotes=int(len(q)),
                         near_is_calibration_expiration=bool(pd.Timestamp(x0) == pd.Timestamp(e.expiration1))))
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig_res_showcase.pdf")
    plt.close(fig)
    R["showcase"] = dict(rule="per sample (development, holdout): the two events (distinct firms) whose Kou-SEJ-Q "
                              "per-event RMSE is closest to the sample median, among common-sample events with an "
                              "exact Kou-SEJ-Q calibration and at least 12 kept quotes (3 calls, 3 puts) in the "
                              "nearest expiration", events=info)


def fig_premium(R: dict):
    from kousej.plotting import set_paper_style, SERIES, INK2, plt
    set_paper_style()
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(3)
    for i, s in enumerate(SPLITS):
        o = R["premium"][s]["by_vix"]
        pt = np.array([o[t]["ratio"] if o[t] else np.nan for t in ("1", "2", "3")])
        lo = np.array([o[t]["lo"] if o[t] else np.nan for t in ("1", "2", "3")])
        hi = np.array([o[t]["hi"] if o[t] else np.nan for t in ("1", "2", "3")])
        ax.errorbar(x + (i - 1) * 0.15, pt, yerr=[pt - lo, hi - pt], fmt="osD"[i], ms=3.5, lw=0, elinewidth=1,
                    capsize=1.5, color=SERIES[i], label=SLAB_EVENTS[s].replace("--", "–"))
    ax.axhline(1, color=INK2, lw=0.6, ls="--")
    ax.set_xticks(x, ["VIX tercile 1 (low)", "2", "3 (high)"])
    ax.set_ylabel(r"$\overline{\sigma_J^{2,Q}}\,/\,\overline{z^2}$")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_res_premium.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ macros
DIG = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
       "8": "Eight", "9": "Nine"}


class Macros:
    def __init__(self):
        self.M: dict[str, str] = {}
        self.desc: dict[str, str] = {}

    def add(self, name, value, desc=""):
        name = "".join(DIG.get(c, c) for c in name)
        name = "".join(c for c in name if c.isalpha())
        if not name.startswith("Res"):
            name = "Res" + name
        if name in self.M:
            raise SystemExit(f"duplicate macro {name}")
        self.M[name] = str(value)
        self.desc[name] = desc

    def stat(self, name, st: Stat, d=2, desc=""):
        self.add(name, fm(st.pt, d), desc)
        self.add(name + "CI", fciw(st, d), desc + " (90% interval)")


def existing_macro_names() -> set:
    names = set()
    pat = re.compile(r"\\(?:newcommand|providecommand|renewcommand|DeclareMathOperator\*?)\{?\\([A-Za-z]+)")
    for f in list(TAB.glob("*.tex")) + list((ROOT / "sections").glob("*.tex")) + [ROOT / "main.tex"]:
        if f.name == F_MACROS.name:
            continue
        try:
            names |= set(pat.findall(f.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            pass
    return names


def build_macros(R: dict) -> Macros:
    M = Macros()
    pc = R["priced_counts"]
    for s in SPLITS:
        t = STAG[s]
        e = R["errors"][s]
        M.add(f"Nevents{t}", fint(e["n_events"]), f"events, common sample, {s}")
        M.add(f"Nquotes{t}", fint(e["n_quotes"]), f"quotes, common sample, {s}")
        M.add(f"Nfirms{t}", fint(e["n_firms"]), f"firms, common sample, {s}")
        M.add(f"NeventsPriced{t}", fint(pc[s]["events"]), f"events with kept quotes, {s}")
        M.add(f"NquotesPriced{t}", fint(pc[s]["quotes"]), f"kept quotes priced, {s}")
        M.add(f"ShareCommon{t}", fm(e["n_events"] / pc[s]["events"] * 100, 0), f"% of priced events in common, {s}")
        a = R["alt_samples"][s]
        M.add(f"NeventsBroad{t}", fint(a["broad"]["n_events"]), f"events, broad sample, {s}")
        M.add(f"NquotesBroad{t}", fint(a["broad"]["n_quotes"]))
        M.add(f"NeventsOos{t}", fint(a["oos"]["n_events"]), f"events with out-of-calibration quotes, {s}")
        M.add(f"NquotesOos{t}", fint(a["oos"]["n_quotes"]))
        M.add(f"NquotesInCalib{t}", fint(e["n_in_calib"]))
        M.add(f"ShareInCalib{t}", fm(e["n_in_calib"] / e["n_quotes"] * 100, 1))
        sk = R["prereg_skew"][s]
        M.add(f"SkewClipped{t}", fint(sk["clipped"]), f"common-sample events with a clipped Kou-SEJ-Q-prereg skew fit, {s}")
        M.add(f"SkewClippedShare{t}", fm(sk["share_clipped"], 0), f"% of common-sample events, clipped skew fit, {s}")
        dv = R["dividends"]["counts"][s]
        M.add(f"NquotesDivPriced{t}", fint(dv["kept_quotes_dividend"]), f"kept quotes with q > 0, {s}")
        M.add(f"NquotesDivCommon{t}", fint(dv["common_quotes_dividend"]), f"common-sample quotes with q > 0, {s}")
        M.add(f"YearsSpan{t}", YRS["common"][s], f"announcement years of the common sample, {s}")
        for m in MODELS:
            g = TAG[m]
            x = e["models"][m]
            M.stat(f"RMSEvega{g}{t}", x["rmse_vega_ev"], 2, f"event-avg RMSE, vega-scaled (pre-registered) {m} {s}")
            M.add(f"Biasvega{g}{t}", fm(x["bias_vega_ev"].pt))
            M.stat(f"RMSE{g}{t}", x["rmse_ev"], 2, f"event-avg RMSE IV pts {m} {s}")
            M.add(f"RMSEpool{g}{t}", fm(x["rmse_pool"]))
            M.add(f"Bias{g}{t}", fm(x["bias_ev"].pt))
            M.add(f"MAE{g}{t}", fm(x["mae_usd_ev"].pt, 3))
            M.add(f"RMSEusd{g}{t}", fm(x["rmse_usd_ev"].pt, 3))
            M.add(f"MAPE{g}{t}", fm(x["mape_ev"].pt, 1))
            M.add(f"Inside{g}{t}", fm(x["inside_ev"].pt, 1))
            M.add(f"RMSEBroad{g}{t}", fm(a["broad"]["rmse"][m].pt) if m in a["broad"]["rmse"] else "--")
            M.add(f"RMSEOos{g}{t}", fm(a["oos"]["rmse"][m].pt))
            M.add(f"RMSECore{g}{t}", fm(a["core"]["rmse"][m].pt))
            if m != "BS-HV":
                c = R["mc"][s][m]
                M.stat(f"MC{g}{t}", c["vs_bshv"], 2, f"MC vs BS-HV {m} {s}")
                if c["vs_crr"]:
                    M.stat(f"MCcrr{g}{t}", c["vs_crr"], 2)
                if c["vs_ivlong"]:
                    M.stat(f"MCivl{g}{t}", c["vs_ivlong"], 2)
                M.stat(f"Red{g}{t}", c["red_vs_bshv"], 0, f"% RMSE reduction vs BS-HV {m} {s}")
                M.stat(f"Redvega{g}{t}", c["red_vega_vs_bshv"], 1, f"% vega-scaled RMSE reduction vs BS-HV {m} {s}")
                M.add(f"Closer{g}{t}", fm(c["closer_than_bshv"], 1))
            p = R["post"][s]
            M.add(f"PostRMSE{g}{t}", fm(p["post_rmse"][m].pt))
            M.add(f"PostRMSEvega{g}{t}", fm(p["post_rmse_vega"][m].pt))
            M.add(f"ChangeRMSE{g}{t}", fm(p["change_rmse"][m].pt))
            if m != "BS-HV":
                M.stat(f"PostRed{g}{t}", p["post_red_vs_bshv"][m], 0)
                M.stat(f"PostRedvega{g}{t}", p["post_red_vega_vs_bshv"][m], 1)
            cr = p["atm_crush"]["models"][m]
            M.add(f"CrushPred{g}{t}", fm(cr["mean_pred"]))
            M.add(f"CrushRMSE{g}{t}", fm(cr["rmse"]))
            M.add(f"CrushMZ{g}{t}", fm(cr["mz_b"], 2) if cr["mz_b"] is not None else "--")
            o = R["mcs"][s]
            M.add(f"MCSp{g}{t}", fm(o["mcs_p"][m], 3))
            M.add(f"Loss{g}{t}", fm(o["mean_loss"][m], 1))
        p = R["post"][s]
        M.add(f"NeventsPost{t}", fint(p["n_events_post"]))
        M.add(f"NquotesPost{t}", fint(p["n_quotes_post"]))
        M.add(f"CrushMkt{t}", fm(p["atm_crush"]["market_mean"]))
        M.add(f"MCSset{t}", ", ".join(R["mcs"][s]["included"]), f"members of the 90% MCS, {s}")
        M.add(f"MCSsize{t}", str(len(R["mcs"][s]["included"])))
        M.add(f"MCSvset{t}", ", ".join(R["mcs"][s]["vega_loss"]["included"]),
              f"members of the 90% MCS with the vega-scaled loss, {s}")
        for r in R["tests"][s]:
            nm = f"{TAG[r['model']]}vs{TAG[r['bench']]}{'' if r['subset'] == 'all' else r['subset'].capitalize()}{t}"
            M.add("DMt" + nm, fm(r["t"]), f"DM t {r['model']} vs {r['bench']} ({r['subset']}) {s}")
            M.add("DMd" + nm, fm(r["mean"], 1))
            M.add("GWp" + nm, fm(r["gw_p"], 3))
            M.add("DMholm" + nm, fm(r["p_holm"], 3))
        for k in ("KouQ_minus_BSHV_mse", "KouQ_minus_DJimpl_mse"):
            o = R["regress"][s][k]
            kt = "QB" if "BSHV" in k else "QD"
            M.add(f"Reg{kt}N{t}", fint(o["n"]))
            M.add(f"Reg{kt}Rsq{t}", fm(o["r2"], 3))
            for j, v in enumerate(REG_VARS):
                vv = "".join(ch for ch in v.replace("\\ ", "").replace("(10 days)", "") if ch.isalpha() or ch.isdigit())
                M.add(f"Reg{kt}{vv}{t}", fm(o["beta"][j], 2))
                M.add(f"Reg{kt}{vv}SE{t}", fm(o["se"][j], 2))
        pr = R["premium"][s]
        M.add(f"Prem{t}", fm(pr["overall"]["ratio"]))
        M.add(f"Prem{t}CI", f"[{fm(pr['overall']['lo'])}, {fm(pr['overall']['hi'])}]")
        M.add(f"PremN{t}", fint(pr["overall"]["n"]))
        for tt, w in (("1", "Low"), ("2", "Mid"), ("3", "High")):
            o = pr["by_vix"][tt]
            M.add(f"PremVix{w}{t}", fm(o["ratio"]) if o else "--")
            M.add(f"PremVix{w}{t}CI", f"[{fm(o['lo'])}, {fm(o['hi'])}]" if o else "--")
        M.stat(f"PremVixDiff{t}", pr["vix_high_minus_low"], 2)
        if pr["priced"]:
            M.add(f"PremPriced{t}", fm(pr["priced"]["ratio"]))
            M.add(f"PremPriced{t}CI", f"[{fm(pr['priced']['lo'])}, {fm(pr['priced']['hi'])}]")
        q = R["p_vs_q"][s]
        M.stat(f"PQfitRed{t}", q["fit_red_Q_vs_P"], 1)
        M.stat(f"PQmaeP{t}", q["mae_absmove_P"], 2)
        M.stat(f"PQmaeQ{t}", q["mae_absmove_Q"], 2)
        M.add(f"PQmeanAbsMove{t}", fm(q["mean_absmove"], 2))
        M.add(f"PQmeanEabsP{t}", fm(q["mean_EabsZ_P"], 2))
        M.add(f"PQmeanEabsQ{t}", fm(q["mean_EabsZ_Q"], 2))
        M.stat(f"PQpostRed{t}", q["post_mid_red_P_vs_Q"], 1)
        M.add(f"PQpostN{t}", fint(q["post_mid_n_events"]))
        M.add(f"PQweeklyN{t}", fint(q.get("weekly_n_events", 0)))
        M.add(f"PQweeklyQuotes{t}", fint(q.get("weekly_n_quotes", 0)))
        if q.get("weekly_n_events"):
            M.stat(f"PQweeklyRed{t}", q["weekly_payoff_red_P_vs_Q"], 1)
            M.stat(f"PQweeklyP{t}", q["weekly_payoff_rmse"]["Kou-SEJ-P"], 2)
            M.stat(f"PQweeklyQ{t}", q["weekly_payoff_rmse"]["Kou-SEJ-Q"], 2)
            M.add(f"PQweeklyBiasP{t}", fm(q["weekly_payoff_bias"]["Kou-SEJ-P"].pt, 2))
            M.add(f"PQweeklyBiasQ{t}", fm(q["weekly_payoff_bias"]["Kou-SEJ-Q"].pt, 2))
        # P1-P8: 'Pred'/'Verdict' = the pre-registered vega-scaled metric (counted); 'PredIV'/'VerdictIV' = the IV
        # difference (sensitivity check); components that use no pricing error get the primary macros only
        for key, pfx in (("predictions", ""), ("predictions_iv", "IV")):
            P = R[key][s]
            for p, v in P["overall"].items():
                M.add(f"Verdict{pfx}{p.replace('_literal', 'lit')}{t}", v, f"overall verdict {p} {s} ({key})")
            for c in P["components"]:
                if pfx and not c["metric_dep"]:
                    continue
                kn = c["key"]
                for m in sorted(TAG, key=len, reverse=True):
                    kn = kn.replace(m, TAG[m])
                kn = kn.replace("_", "")
                M.stat(f"Pred{pfx}{c['pred']}{kn}{t}", c["stat"], comp_decimals(c), c["label"])
                M.add(f"Pred{pfx}{c['pred']}{kn}V{t}", c["verdict"], c["label"] + " verdict")
                if c["kind"] == "ge":
                    M.add(f"Pred{pfx}{c['pred']}{kn}Margin{t}", fm(c["stat"].pt - c["a"], 3),
                          c["label"] + f" minus the threshold {c['a']}")
        mf = R["metric_comparison"][s]
        M.add(f"NverdictFlips{t}", str(len(mf["component_flips"])),
              f"component verdicts that differ between the vega-scaled and the IV-difference metric, {s}")
        M.add(f"NverdictFlipsCounted{t}", str(sum(1 for f in mf["component_flips"] if f["counted"])))
        for meth, kt in (("FD Kou-SEJ-Q", "FD"), ("CRR-HV", "CRR")):
            g = R["eep"][s][meth]["groups"]["puts"]
            if g.get("n"):
                M.add(f"EEP{kt}PutN{t}", fint(g["n"]))
                M.add(f"EEP{kt}PutMed{t}", fm(g["median"], 3))
                M.add(f"EEP{kt}PutPNinety{t}", fm(g["p90"], 3))
                M.add(f"EEP{kt}PutMedPct{t}", fm(g["median_pct"], 2))
                M.add(f"EEP{kt}PutPNinetyPct{t}", fm(g["p90_pct"], 2))
                M.add(f"EEP{kt}PutMedIV{t}", fm(g["median_iv"], 2))
            g3 = R["eep"][s][meth]["groups"]["puts, |delta| 0.65-0.85"]
            if g3.get("n"):
                M.add(f"EEP{kt}DeepMed{t}", fm(g3["median"], 3))
                M.add(f"EEP{kt}DeepMedPct{t}", fm(g3["median_pct"], 2))
            pe = R["eep"][s][meth]["put_errors"]
            M.stat(f"EEP{kt}AllRed{t}", pe["all_red"], 1)
            M.stat(f"EEP{kt}DivRed{t}", pe["div_red"], 1)
            M.add(f"EEP{kt}DivRMSEeu{t}", fm(pe["div_rmse_eu"].pt))
            M.add(f"EEP{kt}DivRMSEam{t}", fm(pe["div_rmse_am"].pt))
            M.add(f"EEP{kt}AllRMSEeu{t}", fm(pe["all_rmse_eu"].pt))
            M.add(f"EEP{kt}AllRMSEam{t}", fm(pe["all_rmse_am"].pt))
            M.add(f"EEP{kt}PutBiasEu{t}", fm(pe["bias_eu"].pt))
            M.add(f"EEP{kt}PutBiasAm{t}", fm(pe["bias_am"].pt))
            M.stat(f"EEP{kt}PutRed{t}", pe["red"], 1)
            M.stat(f"EEP{kt}DeepRed{t}", pe["red_bin3"], 1)
            M.add(f"EEP{kt}PutRMSEeu{t}", fm(pe["rmse_eu"].pt))
            M.add(f"EEP{kt}PutRMSEam{t}", fm(pe["rmse_am"].pt))
            M.add(f"EEP{kt}N{t}", fint(R["eep"][s][meth]["n_events"]))
        ma = R["eep"][s]["mcs_with_american"]
        M.add(f"MCSAmset{t}", ", ".join(ma["included"]), f"90% MCS on the American subsample, {s}")
        M.add(f"MCSAmN{t}", fint(ma["n_events"]))
        yrs = [r["label"] for r in R["cuts"][s]["year"]["rows"] if r["n_events"] > 0]
        M.add(f"Years{t}", ", ".join(yrs), f"announcement years in the common sample, {s}")
    M.add("TercRatioQOne", fm(R["info"]["tercile_ratio_cuts_dev"]["q1"], 2))
    M.add("TercRatioQTwo", fm(R["info"]["tercile_ratio_cuts_dev"]["q2"], 2))
    M.add("Nboot", fint(R["settings"]["nboot"]))
    M.add("MCSblock", str(MCS_BLOCK_WEEKS))
    M.add("Seed", str(SEED))
    for i, ev in enumerate(R["showcase"]["events"]):
        k = "ABCD"[i]
        M.add(f"Show{k}", f"{ev['symbol']} {ev['E']}")
    review_macros(R, M)
    return M


def comp_name(c) -> str:
    """Macro stem of a P1-P8 component (as in build_macros)."""
    kn = c["key"]
    for m in sorted(TAG, key=len, reverse=True):
        kn = kn.replace(m, TAG[m])
    return f"{c['pred']}{kn.replace('_', '')}"


def review_macros(R: dict, M: Macros) -> None:
    """Macros of the post-freeze review additions (REVIEW_ADDITIONS): cluster bootstrap, P7 breakdown, regression
    sensitivity, post-event selection, early exercise against the half-spread, P3 detail."""
    words = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine"}
    CS = R.get("cluster_sensitivity", {})
    for cl, pfx in (("week", "Wk"), ("firm", "Fm")):
        o = CS.get(cl)
        if not o:
            continue
        for s in SPLITS:
            t = STAG[s]
            M.add(f"{pfx}Nclusters{t}", fint(o["n_clusters"][s]), f"{cl} clusters of the common sample, {s}")
            wr = o["width_ratio"][s]
            M.add(f"{pfx}WidthRatio{t}", fm(wr["predictions_median"], 1),
                  f"median ratio of {cl}-cluster to event interval widths, counted P1-P8 components, {s}")
            M.add(f"{pfx}WidthRatioMin{t}", fm(wr["predictions_min"], 1))
            M.add(f"{pfx}WidthRatioMax{t}", fm(wr["predictions_max"], 1))
            M.add(f"{pfx}WidthRatioErr{t}", fm(wr["errors_rmse_vega_median"], 1),
                  f"median width ratio, vega RMSE of the nine models, {s}")
            fl = [f for f in o["predictions_flips"][s] if f["counted"]]
            M.add(f"{pfx}Nflips{t}", str(len(fl)), f"counted component verdicts that change with the {cl} bootstrap, {s}")
            M.add(f"{pfx}NflipsWord{t}", words.get(len(fl), str(len(fl))))
            M.add(f"{pfx}Noverall{t}", str(len(o["predictions_overall_differences"][s])),
                  f"overall verdicts that change with the {cl} bootstrap, {s}")
            for p, v in o["predictions"][s]["overall"].items():
                M.add(f"{pfx}Verdict{p.replace('_literal', 'lit')}{t}", v, f"overall verdict, {cl} bootstrap, {s}")
            for c in o["predictions"][s]["components"]:
                if c["var"] == "detail":
                    continue
                M.add(f"{pfx}Pred{comp_name(c)}{t}CI", fciw(c["stat"], comp_decimals(c)))
                M.add(f"{pfx}Pred{comp_name(c)}V{t}", c["verdict"])
            pr = o["premium"][s]
            M.add(f"{pfx}Prem{t}CI", fciw(pr["overall"]) if pr["overall"] else "--")
            M.add(f"{pfx}PremVixDiff{t}CI", fciw(pr["vix_high_minus_low"]))
            for m in MODELS:
                g = TAG[m]
                M.add(f"{pfx}RMSEvega{g}{t}CI", fciw(o["errors"][s][m]["rmse_vega_ev"]))
                if m != "BS-HV":
                    M.add(f"{pfx}MC{g}{t}CI", fciw(o["mc"][s][m]["vs_bshv"]))
                    M.add(f"{pfx}Redvega{g}{t}CI", fciw(o["mc"][s][m]["red_vega_vs_bshv"], 1))
            d = o["kouq_minus_djimpl"][s]["vega"]
            M.add(f"{pfx}QDdiffvega{t}CI", fciw(d, 3))
            M.add(f"{pfx}QDdiffvegaW{t}", fm(_width(d), 3))
    for s in SPLITS:
        t = STAG[s]
        e = R["errors"][s]["models"]
        d = e["Kou-SEJ-Q"]["rmse_vega_ev"] - e["DJ-implied"]["rmse_vega_ev"]
        M.stat(f"QDdiffvega{t}", d, 3, f"vega RMSE of Kou-SEJ-Q minus DJ-implied (event bootstrap), {s}")
        M.add(f"QDdiffvegaW{t}", fm(_width(d), 3))
        # P7 breakdown (exploratory)
        p7 = R.get("p7_shape", {}).get(s)
        if p7:
            for k, nm in (("aggregate", "Agg"), ("calls_vs_same", "CallsSame"), ("puts_vs_same", "PutsSame"),
                          ("calls_vs_pooled", "CallsPooled"), ("puts_vs_pooled", "PutsPooled"),
                          ("post_aggregate", "PostAgg"), ("post_calls_vs_same", "PostCalls"),
                          ("post_puts_vs_same", "PostPuts"), ("change_pre", "ChgPre"), ("change_post", "ChgPost"),
                          ("change_pre_minus_post", "ChgDiff")):
                M.stat(f"PSevenX{nm}{t}", p7[k], 2, f"P7 breakdown {k}, {s}")
            M.add(f"PSevenXPutShare{t}", fm(p7["put_share_wing"], 0), f"% of wing quotes that are puts, {s}")
            M.add(f"PSevenXPostN{t}", fint(p7["post_n_events"]))
            M.add(f"PSevenXChgN{t}", fint(p7["change_n_events"]))
        # post-event selection and the unfiltered post-event sample (sensitivity)
        pu = R.get("post_unfiltered", {}).get(s)
        if pu:
            M.add(f"PostSelShare{t}", fm(pu["share_with_post"], 0), f"% of common-sample events with a post quote, {s}")
            M.add(f"PostSelMoveWith{t}", fm(pu["median_abs_move_with"], 1))
            M.add(f"PostSelMoveWithout{t}", fm(pu["median_abs_move_without"], 1))
            M.add(f"PostSelZWith{t}", fm(pu["median_move_over_sJQ_with"], 2))
            M.add(f"PostSelZWithout{t}", fm(pu["median_move_over_sJQ_without"], 2))
            M.add(f"PostUnfN{t}", fint(pu["n_events"]))
            M.add(f"PostUnfNquotes{t}", fint(pu["n_quotes"]))
            for m in ("DJ-implied", "Kou-SEJ-Q"):
                M.stat(f"PostUnfRed{TAG[m]}{t}", pu["red_vs_bshv"][m], 1)
                M.stat(f"PostUnfRedvega{TAG[m]}{t}", pu["red_vega_vs_bshv"][m], 1)
                M.add(f"PostUnfCrush{TAG[m]}{t}", fm(pu["atm_crush"][m]))
            M.add(f"PostUnfCrushMkt{t}", fm(pu["atm_crush"]["market_mean"]))
        # P3 detail
        po = R.get("p3_oos_atm", {}).get(s)
        if po:
            M.add(f"NeventsOosAtm{t}", fint(po["n_events_oos_atm"]), f"events with out-of-calibration ATM quotes, {s}")
            M.add(f"NquotesOosAtm{t}", fint(po["n_quotes_oos_atm"]))
            M.add(f"PThreeNnonzero{t}", fint(po["n_events_nonzero_diff"]))
            M.add(f"PThreeNneg{t}", fint(po["n_nonzero_negative"]))
            M.add(f"PThreeNpos{t}", fint(po["n_nonzero_positive"]))
        # early exercise against the half-spread
        if s in R.get("eep", {}):
            for meth, kt in (("FD Kou-SEJ-Q", "FD"), ("CRR-HV", "CRR")):
                gg = R["eep"][s][meth]["groups"]
                for lab, nm in (("puts", "Put"), ("puts, |delta| 0.65-0.85", "Deep"), ("calls with a dividend", "Div")):
                    g = gg[lab]
                    if g.get("n"):
                        M.add(f"EEP{kt}{nm}ShareHS{t}", fm(g["share_gt_half_spread"], 1),
                              f"% of quotes whose premium exceeds the half-spread, {meth}, {lab}, {s}")
                        M.add(f"EEP{kt}{nm}MedHS{t}", fm(g["median_over_half_spread"], 2))
                        M.add(f"EEP{kt}{nm}Nq{t}", fint(g["n"]))
            fc = R["eep"][s].get("fd_vs_crr_premium", {})
            for lab, nm in (("puts", "Put"), ("calls with a dividend", "Div")):
                if lab in fc:
                    M.add(f"EEPCorrFDCRR{nm}{t}", fm(fc[lab]["corr"], 2),
                          f"correlation of FD and CRR premia, American subsample, {lab}, {s}")
    # regressions: key coefficients under four losses and four kinds of inference (sensitivity)
    ltag = {"mse": "Mse", "rmse": "Rmse", "vega_mse": "Vmse", "vega_rmse": "Vrmse"}
    for s in ("dev", "holdout"):
        t = STAG[s]
        o0 = R["regress"][s]["KouQ_minus_DJimpl_mse"]
        M.add(f"RegNquarters{t}", str(o0["quarters"]), f"calendar-quarter clusters, {s}")
        M.add(f"RegNfirms{t}", fint(o0["firms"]))
        M.add(f"RegTcrit{t}", fm(float(sst.t.ppf(0.975, o0["quarters"] - 1)), 2), f"t(G-1) 5% critical value, {s}")
        for dk, kt in (("DJimpl", "QD"), ("BSHV", "QB")):
            for lk, lt in ltag.items():
                o = R["regress"][s][f"KouQ_minus_{dk}_{lk}"]
                for v in REG_KEY_VARS:
                    j = REG_VARS.index(v)
                    vv = "".join(ch for ch in v.replace("\\ ", "") if ch.isalpha() or ch.isdigit())
                    b, se, se1, seq = o["beta"][j], o["se"][j], o["se_firm_only"][j], o["se_quarter_only"][j]
                    w = o["wild_cluster"].get(v, {})
                    f = o["quarter_fe_firm_cluster"].get(v, {})
                    nm = f"RegAlt{kt}{vv}{lt}"
                    M.add(f"{nm}Coef{t}", fm(b, 2))
                    M.add(f"{nm}Ttw{t}", fm(b / se if se else np.nan, 2))
                    M.add(f"{nm}Tfirm{t}", fm(b / se1 if se1 else np.nan, 2))
                    M.add(f"{nm}Tq{t}", fm(b / seq if seq else np.nan, 2))
                    M.add(f"{nm}Tfe{t}", fm(f.get("t", np.nan), 2))
                    pw = w.get("p", np.nan)
                    M.add(f"{nm}Pwcr{t}", "$<$0.001" if pw == 0 else fm(pw, 3))
    # variance against shape (Gauss-P) and the ATM-IV delta bins (exploratory)
    for s in SPLITS:
        t = STAG[s]
        g = R.get("gauss_p", {}).get(s)
        if g:
            for key, kt in (("iv", ""), ("vega", "vega")):
                for b, bt in (("all", ""), ("wing", "Wing"), ("atm", "ATM"), ("deep", "Deep")):
                    d = g[key][b]
                    for m in ("DJ-hist", GP, "Kou-SEJ-P"):
                        M.stat(f"GP{bt}RMSE{kt}{TAG[m]}{t}", d["rmse"][m], 2,
                               f"event-average RMSE ({key}), {b} bins, {m}, common sample, {s}")
                    M.stat(f"GP{bt}VarPart{kt}{t}", d["variance_part"], 2,
                           f"Gauss-P minus DJ-hist ({key}), {b} bins, {s}")
                    M.stat(f"GP{bt}ShapePart{kt}{t}", d["shape_part"], 2,
                           f"Kou-SEJ-P minus Gauss-P ({key}), {b} bins, {s}")
                for m in ("DJ-hist", GP, "Kou-SEJ-P"):
                    M.stat(f"GPRed{kt}{TAG[m]}{t}", g[key]["red_vs_bshv"][m], 1,
                           f"RMSE reduction vs BS-HV ({key}), {m}, {s}")
        a = R.get("atm_delta_bins", {}).get(s)
        if a:
            M.add(f"DbaShareMoved{t}", fm(a["share_moved"], 1), f"% of common-sample quotes whose |delta| bin changes "
                                                                 f"with the ATM-IV delta, {s}")
            M.add(f"DbaShareOut{t}", fm(a["share_outside"], 1), f"% of quotes outside 0.15-0.85 with the ATM-IV delta, {s}")
            for b, bt in (("wing", "Wing"), ("atm", "ATM"), ("deep", "Deep")):
                o = a["by_bin"][b]
                M.add(f"Dba{bt}Nq{t}", fint(o["n_quotes_atm"]))
                M.add(f"Dba{bt}NqOwn{t}", fint(o["n_quotes_own"]))
                for m in ("Kou-SEJ-Q", "DJ-implied"):
                    M.stat(f"Dba{bt}RMSE{TAG[m]}{t}", o["rmse_atm"][m], 2,
                           f"RMSE in the ATM-IV delta bin {b}, {m}, {s}")
            for m in ("Kou-SEJ-Q", "DJ-implied"):
                M.stat(f"DbaDeepMinusATM{TAG[m]}{t}", a["deep_minus_atm_atm_bins"][m], 2,
                       f"ATM-IV delta bins: deep minus ATM RMSE, {m}, {s}")


def write_macros(M: Macros) -> dict:
    clash = sorted(set(M.M) & existing_macro_names())
    if clash:
        raise SystemExit(f"macro names clash with existing definitions: {clash[:10]}")
    bad = [k for k in M.M if not re.fullmatch(r"Res[A-Za-z]+", k)]
    if bad:
        raise SystemExit(f"invalid macro names: {bad[:10]}")
    L = [HEADER + "  \\input{tables/results_macros} once (main.tex)."]
    for k, v in M.M.items():
        L.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    F_MACROS.write_text("\n".join(L) + "\n", encoding="utf-8")
    return dict(n=len(M.M), clashes=0)


# ------------------------------------------------------------------------------------------------ checks
def checks_block(O, Ss, R, chk):
    # 1. event-average RMSE by pandas groupby equals the bincount implementation
    S = Ss["dev"]
    mx = 0.0
    for m in MODELS:
        g = (S.Q["e_" + m] ** 2).groupby(S.Q.event_id).mean() ** 0.5
        mx = max(mx, abs(float(g.mean()) - R["errors"]["dev"]["models"][m]["rmse_ev"].pt))
    chk["rmse_groupby_vs_bincount"] = dict(max_abs_diff=mx, verdict="pass" if mx < 1e-10 else "fail")
    # 2. the development diagnostics of results_price.py (same common sample, same definition)
    pc = json.loads((OUT / "results_price_checks.json").read_text(encoding="utf-8"))
    dd = pc.get("dev_diagnostics_iv_points", {}).get("all", {})
    if dd:
        diffs = [abs(dd["rmse_ev"][m] - R["errors"]["dev"]["models"][m]["rmse_ev"].pt) for m in MODELS]
        chk["dev_diagnostics_of_pricing_job"] = dict(events_pricing_job=dd["events"], events_here=S.n,
                                                     max_abs_diff=float(max(diffs)),
                                                     verdict="pass" if max(diffs) < 1e-8 and dd["events"] == S.n
                                                     else "fail")
    # 3. DJ-implied equals Mkt-ATM inside the calibration expirations (by construction)
    ic = O.in_calib.to_numpy(bool)
    d = (O["IV_DJ-implied"] - O["IV_Mkt-ATM"]).abs().to_numpy()
    chk["dj_implied_equals_mkt_atm_in_calibration"] = dict(
        max_abs_iv_diff_in_calib=float(np.nanmax(d[ic])), median_abs_iv_diff_out_of_calib=float(np.nanmedian(d[~ic])),
        note="inside the two decomposition expirations DJ-implied is Black-Scholes at the market ATM IV, as Mkt-ATM")
    # 4. two-way clustered s.e.: each one-way component against statsmodels
    try:
        import statsmodels.api as sm
        rng = np.random.default_rng(SEED)
        S = Ss["holdout"]
        ev = S.ev_frame(["firm_id", "quarter", "vix"])
        y = S.per_event("e_Kou-SEJ-Q", None, "ms")[0] - S.per_event("e_BS-HV", None, "ms")[0]
        X = np.column_stack([np.ones(S.n), ev.vix.to_numpy(float), rng.normal(size=S.n)])
        mine = ols_cluster(y, X, [ev.firm_id.astype(str).to_numpy()])
        smr = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ev.firm_id.astype(str))[0]})
        rel = float(np.max(np.abs(mine["se"] - smr.bse) / smr.bse))
        dm = dm_gw(y, S.ev_frame(["week"]).week.to_numpy(), ev.vix.to_numpy(float))
        smd = sm.OLS(y, np.ones(S.n)).fit(cov_type="cluster",
                                          cov_kwds={"groups": pd.factorize(S.ev_frame(["week"]).week.astype(str))[0]})
        chk["cluster_se_vs_statsmodels"] = dict(oneway_firm_max_rel_diff=rel,
                                                dm_se_rel_diff=float(abs(dm["se"] - smd.bse[0]) / smd.bse[0]),
                                                verdict="pass" if rel < 1e-6 and abs(dm["se"] - smd.bse[0]) / smd.bse[0]
                                                < 1e-6 else "fail")
    except Exception as exc:  # noqa: BLE001
        chk["cluster_se_vs_statsmodels"] = dict(verdict=f"not run: {type(exc).__name__}: {exc}")
    # 5. bootstrap weights: rows sum to n
    chk["bootstrap_rows_sum_to_n"] = bool(all(np.allclose(S_.W.sum(1), S_.n) for S_ in Ss.values()))


def verdict_stability(O: pd.DataFrame, Mk: dict, R: dict, chk: dict, nboot: int, seeds=(SEED + 1, SEED + 2)) -> None:
    """Component and overall verdicts with other bootstrap draws (common and post-event samples redrawn; the
    premium components keep their draws), for both metrics."""
    res = {}
    for sd in seeds:
        Ss2 = {s: Sample(O[Mk["common"] & split_mask(O, s)], f"common_{s}", nboot, sd) for s in SPLITS}
        Sp2 = {s: Sample(O[Mk["post"] & split_mask(O, s)], f"post_{s}", nboot, sd) for s in SPLITS}
        for metric, key in (("vega", "predictions"), ("iv", "predictions_iv")):
            P2 = predictions_block(Ss2, Sp2, R, metric)
            diff = []
            for s in SPLITS:
                a = {(c["pred"], c["key"]): c["verdict"] for c in R[key][s]["components"] if c["var"] != "detail"}
                b = {(c["pred"], c["key"]): c["verdict"] for c in P2[s]["components"] if c["var"] != "detail"}
                diff += [f"{s} {k[0]} {k[1]}: {a[k]} -> {b.get(k)}" for k in a if a[k] != b.get(k)]
                diff += [f"{s} overall {p}: {R[key][s]['overall'][p]} -> {P2[s]['overall'][p]}"
                         for p in R[key][s]["overall"] if R[key][s]["overall"][p] != P2[s]["overall"][p]]
            res[f"seed_{sd}_{metric}"] = diff
    chk["verdicts_other_bootstrap_draws"] = dict(
        seeds=list(seeds), changed=res, verdict="pass" if not any(res.values()) else "verdicts change with the draws")


# ------------------------------------------------------------------------------------------------ post-freeze checks
def _width(st) -> float:
    lo, hi = (st["lo"], st["hi"]) if isinstance(st, dict) else (st.lo, st.hi)
    return float(hi - lo) if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi) else np.nan


def cluster_block(O: pd.DataFrame, Mk: dict, EV: pd.DataFrame, E: pd.DataFrame, Wk: pd.DataFrame, R: dict,
                  nboot: int, cluster: str) -> None:
    """Post-freeze sensitivity check, not pre-registered.  The intervals of Tables res-errors, res-mc, res-premium and
    res-predictions recomputed with a cluster bootstrap (announcement weeks or firms; same seed, same statistics) in
    place of the pre-registered event bootstrap, and the component and overall verdicts that the failure rule gives
    with those intervals.  The event bootstrap stays the basis of every reported verdict."""
    def mk(key):
        return {s: Sample(O[Mk[key] & split_mask(O, s)], f"{key}_{s}_{cluster}", nboot, SEED, cluster) for s in SPLITS}
    Ss, Sp, Sv = mk("common"), mk("post"), mk("realized")
    Rc: dict = {}
    premium_block(EV, E, Rc, {}, cluster=cluster)
    pq_block(Ss, Sv, Wk, Rc, nboot, cluster=cluster)
    out: dict = dict(cluster=cluster, rule=f"multinomial draws over the distinct {cluster}s of each sample, each event "
                                          f"weighted by the count of its {cluster} (seed {SEED}, {nboot} draws)",
                     n_clusters={s: Ss[s].n_clusters for s in SPLITS}, n_events={s: Ss[s].n for s in SPLITS})
    out["predictions"] = predictions_block(Ss, Sp, Rc, "vega")
    out["predictions_iv"] = predictions_block(Ss, Sp, Rc, "iv")
    out["errors"] = {s: {m: dict(rmse_vega_ev=Ss[s].rmse(m, pre="ev_"), rmse_ev=Ss[s].rmse(m)) for m in MODELS}
                     for s in SPLITS}
    out["mc"] = {s: {m: dict(vs_bshv=Ss[s].mc(m, "BS-HV"), red_vs_bshv=Ss[s].red(m, "BS-HV").scale(100),
                             red_vega_vs_bshv=Ss[s].red(m, "BS-HV", pre="ev_").scale(100)) for m in MODELS[1:]}
                 for s in SPLITS}
    out["premium"] = {s: {k: Rc["premium"][s][k] for k in ("overall", "by_vix", "vix_high_minus_low", "priced")}
                      for s in SPLITS}
    out["kouq_minus_djimpl"] = {s: dict(vega=Ss[s].rmse("Kou-SEJ-Q", pre="ev_") - Ss[s].rmse("DJ-implied", pre="ev_"),
                                        iv=Ss[s].rmse("Kou-SEJ-Q") - Ss[s].rmse("DJ-implied")) for s in SPLITS}
    for key in ("predictions", "predictions_iv"):
        flips, ovd = {}, {}
        for s in SPLITS:
            a = {(c["pred"], c["key"]): c for c in R[key][s]["components"] if c["var"] != "detail"}
            b = {(c["pred"], c["key"]): c for c in out[key][s]["components"] if c["var"] != "detail"}
            flips[s] = [dict(pred=k[0], key=k[1], label=a[k]["label"], var=a[k]["var"], counted=a[k]["counted"],
                             stat_event=a[k]["stat"], stat_cluster=b[k]["stat"], verdict_event=a[k]["verdict"],
                             verdict_cluster=b[k]["verdict"])
                        for k in a if k in b and a[k]["verdict"] != b[k]["verdict"]]
            ovd[s] = {p: dict(event=R[key][s]["overall"][p], cluster=out[key][s]["overall"][p])
                      for p in R[key][s]["overall"] if R[key][s]["overall"][p] != out[key][s]["overall"][p]}
        out[key + "_flips"] = flips
        out[key + "_overall_differences"] = ovd
    # typical widening: median over the counted components (pre-registered metric) of the ratio of interval widths
    wr = {}
    for s in SPLITS:
        a = {(c["pred"], c["key"]): c for c in R["predictions"][s]["components"] if c["counted"]}
        b = {(c["pred"], c["key"]): c for c in out["predictions"][s]["components"]}
        r_ = [_width(b[k]["stat"]) / _width(a[k]["stat"]) for k in a if k in b and _width(a[k]["stat"]) > 0]
        r_ = [x for x in r_ if np.isfinite(x)]
        e_ = [_width(out["errors"][s][m]["rmse_vega_ev"]) / _width(R["errors"][s]["models"][m]["rmse_vega_ev"])
              for m in MODELS]
        wr[s] = dict(predictions_median=float(np.median(r_)) if r_ else np.nan,
                     predictions_min=float(np.min(r_)) if r_ else np.nan,
                     predictions_max=float(np.max(r_)) if r_ else np.nan, n_components=len(r_),
                     errors_rmse_vega_median=float(np.nanmedian(e_)))
    out["width_ratio"] = wr
    R.setdefault("cluster_sensitivity", {})[cluster] = out


def p7_shape_block(Ss: dict, Sp: dict, Sx: dict, R: dict) -> None:
    """Post-freeze exploratory breakdown of the second P7 clause (not pre-registered; the verdict is unchanged).  The
    pre-registered statistic, DJ-implied mean error in the wing bin minus that in the ATM bin (pre-registered metric,
    pre-event delta bins), split by side (OTM calls, OTM puts; against the pooled and the same-side ATM bin); its
    counterpart after the announcement, the flat post-event ATM model (Mkt-ATM at d_post, metric evp_) on the bins of
    |delta| at d_post (pre-event bins are scrambled by the announcement move); and on the change sample (contracts in
    both) the pre-event value minus the post-event value, with joint draws."""
    out = {}
    for s in SPLITS:
        S, P, X = Ss[s], Sp[s], Sx[s]
        db, ic = S.Q.delta_bin.to_numpy(), S.Q.is_call.to_numpy(bool)
        w, a = db == 1, db == 2
        mean = lambda S_, c, m: S_.mean(c, m)  # noqa: E731
        d = dict(aggregate=mean(S, "ev_DJ-implied", w) - mean(S, "ev_DJ-implied", a),
                 calls_vs_pooled=mean(S, "ev_DJ-implied", w & ic) - mean(S, "ev_DJ-implied", a),
                 puts_vs_pooled=mean(S, "ev_DJ-implied", w & ~ic) - mean(S, "ev_DJ-implied", a),
                 calls_vs_same=mean(S, "ev_DJ-implied", w & ic) - mean(S, "ev_DJ-implied", a & ic),
                 puts_vs_same=mean(S, "ev_DJ-implied", w & ~ic) - mean(S, "ev_DJ-implied", a & ~ic),
                 put_share_wing=float((w & ~ic).sum() / max(w.sum(), 1) * 100))

        def pbins(S_):
            ad = np.abs(S_.Q.delta_bs_post.to_numpy(float))
            return (ad >= 0.15) & (ad < 0.35), (ad >= 0.35) & (ad <= 0.65)
        pw, pa = pbins(P)
        pc = P.Q.is_call.to_numpy(bool)
        d.update(post_aggregate=mean(P, "evp_Mkt-ATM", pw) - mean(P, "evp_Mkt-ATM", pa),
                 post_calls_vs_same=mean(P, "evp_Mkt-ATM", pw & pc) - mean(P, "evp_Mkt-ATM", pa & pc),
                 post_puts_vs_same=mean(P, "evp_Mkt-ATM", pw & ~pc) - mean(P, "evp_Mkt-ATM", pa & ~pc),
                 post_n_events=P.n)
        xdb = X.Q.delta_bin.to_numpy()
        xw, xa = pbins(X)
        pre_x = mean(X, "ev_DJ-implied", xdb == 1) - mean(X, "ev_DJ-implied", xdb == 2)
        post_x = mean(X, "evp_Mkt-ATM", xw) - mean(X, "evp_Mkt-ATM", xa)
        d.update(change_pre=pre_x, change_post=post_x, change_pre_minus_post=pre_x - post_x, change_n_events=X.n)
        out[s] = d
    R["p7_shape"] = out


def post_unfiltered_block(O: pd.DataFrame, Mk: dict, E: pd.DataFrame, Ss: dict, Sp: dict, R: dict,
                          nboot: int) -> None:
    """Post-freeze sensitivity check of the post-event comparisons (not pre-registered).  The post-event sample keeps
    a contract only if its d_post quote passes the delta and spread filters, so after a large move the original
    strikes drop out: the sample is selected on the realized move.  Here (1) the selection is described (events of the
    common sample with and without a post-event quote, their absolute move relative to sigma_J^Q), and (2) the
    post-event RMSE reductions and the ATM crush are recomputed on every post-linked contract with a post-event IV
    and every model's post-event IV, without the post-event filters."""
    fin = lambda cols: np.logical_and.reduce([np.isfinite(O[c].to_numpy(float)) for c in cols])  # noqa: E731
    allp = (O.post_priced.to_numpy(bool) & np.isfinite(O.iv_post.to_numpy(float))
            & np.isfinite(O.vega_bs_post.to_numpy(float)) & fin(["IV_" + m + "_post" for m in MODELS]))
    ev = E.set_index("event_id")
    out = {}
    for s in SPLITS:
        S = Ss[s]
        have = set(Sp[s].ids)
        inp = np.array([i in have for i in S.ids])
        x = np.abs(ev.loc[S.ids, "realized_log_move"].to_numpy(float))
        sj = np.sqrt(ev.loc[S.ids, "J2_Q"].to_numpy(float))
        z = x / sj
        med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan  # noqa: E731
        d = dict(n_common_events=int(S.n), n_with_post=int(inp.sum()), share_with_post=float(inp.mean() * 100),
                 median_abs_move_with=med(x[inp]) * 100, median_abs_move_without=med(x[~inp]) * 100,
                 median_move_over_sJQ_with=med(z[inp]), median_move_over_sJQ_without=med(z[~inp]))
        U = Sample(O[allp & split_mask(O, s)], f"post_unfiltered_{s}", nboot)
        d.update(n_events=U.n, n_quotes=U.nq,
                 red_vs_bshv={m: U.red(m, "BS-HV", pre="ep_").scale(100) for m in ("DJ-implied", "Kou-SEJ-Q")},
                 red_vega_vs_bshv={m: U.red(m, "BS-HV", pre="evp_").scale(100) for m in ("DJ-implied", "Kou-SEJ-Q")})
        Xc = O[allp & Mk["common"] & split_mask(O, s)].copy()
        Xc["r_"] = Xc.groupby(["event_id", "expiration"]).absm.rank(method="first")
        A = Xc[Xc.r_ == 1].copy()
        A["mkt"] = (A.iv - A.iv_post) * 100
        cr = dict(market_mean=float(A.groupby("event_id").mkt.mean().mean()), n_events=int(A.event_id.nunique()))
        for m in ("DJ-implied", "Kou-SEJ-Q"):
            pr = (A["IV_" + m] - A["IV_" + m + "_post"]) * 100
            cr[m] = float(pr.groupby(A.event_id).mean().mean())
        d["atm_crush"] = cr
        out[s] = d
    R["post_unfiltered"] = out


def oos_atm_block(Ss: dict, R: dict) -> None:
    """P3 detail (review addition): DJ-implied equals Mkt-ATM inside the calibration expirations, so the P3
    difference of DJ-implied rests on the out-of-calibration quotes of the at-the-money bin.  Count the common-sample
    events with such quotes and the per-event ATM RMSE differences of DJ-implied minus Mkt-ATM that are not zero
    (pre-registered metric)."""
    out = {}
    for s in SPLITS:
        S = Ss[s]
        atm = S.Q.delta_bin.to_numpy() == 2
        oos = ~S.Q.in_calib.to_numpy(bool)
        ev = np.unique(S.pos[atm & oos])
        vd, idd = S.per_event("ev_DJ-implied", atm, "rms")
        vm, im = S.per_event("ev_Mkt-ATM", atm, "rms")
        dd = np.where(idd & im, vd - vm, np.nan)
        nz = np.isfinite(dd) & (np.abs(dd) > TIE_TOL)
        out[s] = dict(n_events_oos_atm=int(len(ev)), n_quotes_oos_atm=int((atm & oos).sum()),
                      n_events_atm=int((idd & im).sum()), n_events_nonzero_diff=int(nz.sum()),
                      n_nonzero_negative=int((dd[nz] < 0).sum()), n_nonzero_positive=int((dd[nz] > 0).sum()))
    R["p3_oos_atm"] = out


def gauss_p_block(Ss: dict, R: dict) -> None:
    """Variance against shape (review addition, post-freeze, exploratory).  DJ-hist (the mean squared past move) and
    Kou-SEJ-P (a double-exponential law with the diffusion-corrected second moment var_P) differ in variance and in
    shape.  Gauss-P, Black-Scholes with total variance sigma_HV^2 T + var_P, is the Gaussian law with Kou-SEJ-P's
    variance: Gauss-P minus DJ-hist is the variance part, Kou-SEJ-P minus Gauss-P the shape part (event-average RMSEs
    on the common sample, joint draws of the event bootstrap)."""
    out = {}
    for s in SPLITS:
        S = Ss[s]
        db = S.Q.delta_bin.to_numpy()
        bins = dict(all=None, wing=db == 1, atm=db == 2, deep=db == 3)
        o = dict(n_events=S.n, n_quotes=S.nq,
                 n_quotes_defined=int(np.isfinite(S.col("IV_" + GP)).sum()))
        for pre, key in (("e_", "iv"), ("ev_", "vega")):
            d = {}
            for b, mk in bins.items():
                r_ = {m: S.rmse(m, mk, pre=pre) for m in ("DJ-hist", GP, "Kou-SEJ-P")}
                d[b] = dict(rmse=r_, variance_part=r_[GP] - r_["DJ-hist"], shape_part=r_["Kou-SEJ-P"] - r_[GP])
            d["red_vs_bshv"] = {m: S.red(m, "BS-HV", pre=pre).scale(100) for m in ("DJ-hist", GP, "Kou-SEJ-P")}
            o[key] = d
        out[s] = o
    R["gauss_p"] = out


def atm_delta_bins_block(Ss: dict, R: dict) -> None:
    """Delta bins at an ex-ante volatility (review addition, post-freeze, exploratory).  The pre-registered |delta|
    bins use the delta at the quote's own implied volatility, the quantity whose error is measured; here the delta is
    taken at the at-the-money implied volatility of the quote's expiration (the volatility of Mkt-ATM), and the
    event-average RMSEs of Kou-SEJ-Q and DJ-implied are recomputed in the new bins (common sample)."""
    out = {}
    lab = {1: "wing", 2: "atm", 3: "deep"}
    for s in SPLITS:
        S = Ss[s]
        dbo = S.Q.delta_bin.to_numpy()
        dba = S.Q.delta_bin_atm.to_numpy()
        o = dict(n_quotes=S.nq, share_moved=float(np.mean(dbo != dba)) * 100,
                 share_outside=float(np.mean(dba == 0)) * 100, by_bin={})
        for b, nm in lab.items():
            o["by_bin"][nm] = dict(
                n_quotes_own=int((dbo == b).sum()), n_quotes_atm=int((dba == b).sum()),
                n_events_atm=int(len(np.unique(S.pos[dba == b]))),
                rmse_own={m: S.rmse(m, dbo == b) for m in ("Kou-SEJ-Q", "DJ-implied")},
                rmse_atm={m: S.rmse(m, dba == b) for m in ("Kou-SEJ-Q", "DJ-implied")})
        o["deep_minus_atm_atm_bins"] = {m: o["by_bin"]["deep"]["rmse_atm"][m] - o["by_bin"]["atm"]["rmse_atm"][m]
                                       for m in ("Kou-SEJ-Q", "DJ-implied")}
        out[s] = o
    R["atm_delta_bins"] = out


# ------------------------------------------------------------------------------------------------ notes
def _n(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{d}f}"


def _ci(o, d=2):
    if not isinstance(o, dict) or o.get("pt") is None:
        return "n/a"
    return f"{_n(o['pt'], d)} [{_n(o['lo'], d)}, {_n(o['hi'], d)}]"


def notes_text(J: dict) -> str:
    """Plain-language digest of every result, for the author of the Results section (numbers from J only)."""
    E, MC, T, P = J["errors"], J["mc"], J["tests"], J["predictions"]
    A = J["alt_samples"]
    out = []
    w = out.append
    w("# Main study (2020-2025): statistical evaluation, digest for the Results section\n")
    w(f"Generated by `code/scripts/results_analysis.py` at {J['generated_utc']} ({J['settings']['nboot']} bootstrap "
      f"draws, seed {SEED}, run time {J.get('runtime_s', 'n/a')} s). Every number below is in "
      "`output/results_summary.json`; the ones the text will quote are LaTeX macros in `tables/results_macros.tex` "
      "(prefix `\\Res`, `\\input` it once; naming scheme in section 13). Development = announcements 2020-01-22 to "
      "2021-12-31 (`is_dev`), holdout = 2022-01-01 to 2025-04-22, all = both. The holdout was first priced after the "
      f"specification freeze of {J['inputs']['spec_freeze']} (`output/spec_freeze.json`)"
      + "".join(f"; after the data-error correction recorded as an amendment at {a['time_utc']} (the spot-consistency "
                "screen of sample_events.py; no code of the specification changed) both samples were re-priced from "
                "the corrected inputs under the same code, and every number here comes from that re-pricing"
                for a in J["inputs"].get("freeze_amendments", []) if a["kind"] == "data_correction")
      + "; this analysis changes no price and no parameter. Its design (samples, metrics, tests, verdict rules) is in the script (SETTINGS, "
      "recorded in the JSON). The verdict rules were coded after the headline RMSEs of both samples had been "
      "displayed (section 11). The changes made after the first full run are listed in section 11; those of the "
      "first round alter no verdict statistic; the revision after an independent re-computation moves every P1-P8 "
      "verdict to the metric the pre-registration names (price error / BS vega at the quote's own IV), with the "
      "IV-difference verdicts kept as a sensitivity check, and corrects labels and captions.\n")

    # 1 samples
    w("## 1. Samples, and what each comparison measures\n")
    pc = J["priced_counts"]
    w("* Priced by results_price.py (kept quotes): " + "; ".join(
        f"{s} {pc[s]['events']:,} events / {pc[s]['quotes']:,} quotes" for s in SPLITS) + ".")
    yrs = {s: [r["label"] for r in J["cuts"][s]["year"]["rows"] if r["n_events"] > 0] for s in SPLITS}
    w("* **Common sample** (all tables unless stated): quotes for which all nine models (eight European, one "
      "American) have an implied volatility. " + "; ".join(f"{s}: {E[s]['n_events']:,} events, {E[s]['n_firms']:,} firms, "
                                 f"{E[s]['n_quotes']:,} quotes" for s in SPLITS) +
      f". The development common sample contains announcement years {', '.join(yrs['dev'])} only: DJ-hist and "
      "Kou-SEJ-P need four prior announcements of the firm in the sample, which starts in January 2020, so no 2020 "
      "event qualifies. Say this whenever a development number is quoted; the broad sample below covers 2020. The "
      "tables built on the common, post-event and American samples are labeled with the years they cover "
      f"(`\\ResYearsSpanDev` = {J['sample_years']['common']['dev']}); Panel A of res-premium and the broad column of "
      "res-errors-alt cover 2020-2021.")
    w("* **Broad sample** (Table res-errors-alt): every model except DJ-hist and Kou-SEJ-P defined: " + "; ".join(
        f"{s} {A[s]['broad']['n_events']:,} events" for s in SPLITS) + ".")
    ic = {s: E[s]["n_in_calib"] / E[s]["n_quotes"] * 100 for s in SPLITS}
    w(f"* **Calibration overlap.** {_n(ic['dev'], 1)}% (development) and {_n(ic['holdout'], 1)}% (holdout) of the "
      "common-sample quotes belong to one of the two expirations of the decomposition pair. Inside those "
      "expirations DJ-implied is Black-Scholes at the market ATM IV of the quote's own expiration, exactly as "
      "Mkt-ATM (largest IV difference "
      f"{J['checks']['dj_implied_equals_mkt_atm_in_calibration']['max_abs_iv_diff_in_calib']:.1e}), and Kou-SEJ-Q "
      "is calibrated to the ATM quotes of the same two expirations. Comparisons among Mkt-ATM, DJ-implied and Kou-SEJ-Q therefore measure the shape "
      "of the smile away from the ATM strike (flat for the first two, the double-exponential smile for Kou-SEJ-Q), "
      "not the ATM level, which all three fit by construction. Out-of-calibration quotes are few: " + "; ".join(
        f"{s} {A[s]['oos']['n_quotes']:,} quotes in {A[s]['oos']['n_events']:,} events" for s in SPLITS) +
      ". BS-HV, CRR-HV, DJ-hist and Kou-SEJ-P use no option price and are out of sample everywhere; BS-IVlong uses "
      "the longer pair expiration's ATM IV. The differences of Mkt-ATM, DJ-implied and Kou-SEJ-Q from BS-HV, DJ-hist and Kou-SEJ-P are therefore "
      "largely the value of the ATM implied level; their differences from each other measure the smile away from "
      "the money. The captions of res-errors, res-mc, res-tests and res-mcs and the notes of res-predictions say so "
      "(`\\ResShareInCalibDev`, `\\ResShareInCalibHold`).")
    sk = J["prereg_skew"]
    w(f"* **Kou-SEJ-Q-prereg skew fit.** In {sk['all']['clipped']:,} of the {sk['all']['n_events']:,} common-sample "
      f"events ({_n(sk['all']['share_clipped'], 0)}%; development {sk['dev']['clipped']:,} of "
      f"{sk['dev']['n_events']:,}, holdout {sk['holdout']['clipped']:,} of {sk['holdout']['n_events']:,}) the "
      "zero-mean double-exponential family cannot match the market's skew slope and p is set to the value whose "
      "slope is closest (flag 'clipped'; `\\ResSkewClippedAll`). State this wherever a Kou-SEJ-Q-prereg verdict "
      "(literal variant) is quoted; the notes of Tables res-errors and res-predictions do.")
    dv = J["dividends"]["counts"]
    w(f"* **Dividends.** {J['dividends']['rule']}. Affected: {dv['all']['kept_quotes_dividend']:,} of the "
      f"{dv['all']['kept_quotes']:,} kept quotes ({dv['all']['common_quotes_dividend']:,} of the "
      f"{dv['all']['common_quotes']:,} common-sample quotes; `\\ResNquotesDivPricedAll`). No re-pricing is needed: "
      "PLAN.md sanctions the rule; the data and results text should name it a known-dividend assumption.")
    w("* **Metrics.** Errors are model minus market, in vol points. The pre-registered primary metric is the price "
      "error divided by the BS vega at the quote's own IV (100 x (P - mid) / vega_bs; post-event with vega_bs_post), "
      "and it decides every P1-P8 verdict. The descriptive tables use the IV difference (100 x (IV_model - IV_mid), "
      "both inverted at the quote's own S, r, q, T): a deviation in presentation, labeled in the res-errors caption "
      "(reasons: the recent-events study uses it, and the exact inversion avoids the first-order vega "
      "approximation, which misstates errors of several vol points away from the money where the price is convex "
      "in volatility). Per-event RMSE averaged over events; the bias is the event average of the mean signed error. "
      "90% intervals are event-bootstrap percentiles (events resampled with all their quotes); statistics of one "
      "sample share draws, so differences have joint intervals.\n")

    # 2 errors
    w("## 2. Pre-event pricing errors (Tables res-errors, res-errors-alt; Figure fig_res_moneyness)\n")
    w("IV difference (descriptive metric of the tables):\n")
    w("| model | " + " | ".join(f"{s} RMSE [90% CI]" for s in SPLITS) + " | dev bias | holdout bias | dev inside % | "
      "holdout inside % |")
    w("|---|" + "---|" * 7)
    for m in MODELS:
        w(f"| {m} | " + " | ".join(_ci(E[s]["models"][m]["rmse_ev"]) for s in SPLITS) + " | " +
          f"{_n(E['dev']['models'][m]['bias_ev']['pt'])} | {_n(E['holdout']['models'][m]['bias_ev']['pt'])} | "
          f"{_n(E['dev']['models'][m]['inside_ev']['pt'], 1)} | {_n(E['holdout']['models'][m]['inside_ev']['pt'], 1)} |")
    w("\nPre-registered primary metric (price error / BS vega at the quote's own IV), which decides the verdicts:\n")
    w("| model | " + " | ".join(f"{s} RMSE vega [90% CI]" for s in SPLITS) + " | dev bias | holdout bias |")
    w("|---|" + "---|" * 5)
    for m in MODELS:
        w(f"| {m} | " + " | ".join(_ci(E[s]["models"][m]["rmse_vega_ev"]) for s in SPLITS) + " | " +
          f"{_n(E['dev']['models'][m]['bias_vega_ev']['pt'])} | {_n(E['holdout']['models'][m]['bias_vega_ev']['pt'])} |")
    w("")
    rk = {s: E[s]["ranking_iv"] for s in SPLITS}
    rv = {s: E[s]["ranking_vega"] for s in SPLITS}
    w("* Ranking by event-average RMSE, IV difference: " + "; ".join(f"{s}: " + " < ".join(rk[s])
                                                                     for s in ("dev", "holdout")) + ".")
    w("* Ranking by event-average RMSE, vega-scaled: " + "; ".join(f"{s}: " + " < ".join(rv[s])
                                                                   for s in ("dev", "holdout")) + "."
      + ("" if all(rk[s] == rv[s] for s in ("dev", "holdout")) else
         " The two rankings differ " + "; ".join(
             f"in {s} at positions " + ", ".join(str(i + 1) for i in range(len(MODELS)) if rk[s][i] != rv[s][i])
             for s in ("dev", "holdout") if rk[s] != rv[s]) + "."))
    hist_r = [E[s]["models"][m]["rmse_ev"]["pt"] for s in ("dev", "holdout") for m in ("DJ-hist", "Kou-SEJ-P")]
    impl_r = [E[s]["models"][m]["rmse_ev"]["pt"] for s in ("dev", "holdout") for m in ("Mkt-ATM", "DJ-implied",
                                                                                       "Kou-SEJ-Q")]
    w("* BS-HV under-prices almost everything (bias "
      f"{_n(E['dev']['models']['BS-HV']['bias_ev']['pt'])} and {_n(E['holdout']['models']['BS-HV']['bias_ev']['pt'])} "
      "vol points): a background volatility estimated outside the event windows leaves out the announcement variance. "
      "Adding a historical announcement variance (DJ-hist, Kou-SEJ-P) removes most of the bias but leaves an RMSE of "
      f"{_n(min(hist_r))} to {_n(max(hist_r))} points, because the firm's past moves are a noisy guide to the "
      "variance the market prices for this announcement. The option-implied models (Mkt-ATM, DJ-implied, Kou-SEJ-Q) "
      f"are at {_n(min(impl_r))} to {_n(max(impl_r))} points.")
    kq, dj = E["holdout"]["models"]["Kou-SEJ-Q"]["rmse_ev"]["pt"], E["holdout"]["models"]["DJ-implied"]["rmse_ev"]["pt"]
    w(f"* Kou-SEJ-Q versus DJ-implied: {_n(E['dev']['models']['Kou-SEJ-Q']['rmse_ev']['pt'])} vs "
      f"{_n(E['dev']['models']['DJ-implied']['rmse_ev']['pt'])} (development) and {_n(kq)} vs {_n(dj)} (holdout). "
      "By |delta| bin (Table res-cuts), RMSE Kou-SEJ-Q / DJ-implied: " + "; ".join(
          f"{s} " + ", ".join(f"{r['label'].replace('--', '-')} {_n(r['rmse']['Kou-SEJ-Q']['pt'])}/"
                              f"{_n(r['rmse']['DJ-implied']['pt'])}" for r in J["cuts"][s]["delta"]["rows"])
          for s in ("dev", "holdout")) + ". Bias by bin (Kou-SEJ-Q / DJ-implied): " + "; ".join(
          f"{s} " + ", ".join(f"{r['label'].replace('--', '-')} {_n(r['bias']['Kou-SEJ-Q']['pt'])}/"
                              f"{_n(r['bias']['DJ-implied']['pt'])}" for r in J["cuts"][s]["delta"]["rows"])
          for s in ("dev", "holdout")) + ". Where Kou-SEJ-Q is worse than the flat DJ-implied IV away from the money, "
      "the double-exponential law (firm's historical shape scaled to the calibrated variance) produces a steeper "
      "smile than the market's.")
    kp = E["holdout"]["models"]["Kou-SEJ-Q-prereg"]
    w(f"* Kou-SEJ-Q-prereg (the literal pre-registered rule: decomposition variance and background, zero-mean DE "
      f"law, asymmetry from the skew) has holdout RMSE {_ci(kp['rmse_ev'])} and bias {_n(kp['bias_ev']['pt'])}: with "
      "the same total variance as DJ-implied, a fat-tailed announcement law puts less value at the money, so the "
      "model under-prices ATM options (the verification-study effect behind P7), and nothing recalibrates the level.")
    w("* Figure fig_res_moneyness, top panels: mean signed IV error by standardized moneyness. All models under-price "
      "the outer bins (|k| > 1). Part of this is selection by the delta filter: a strike far from the money stays in "
      "the 0.15-0.85 |delta| window only if its own IV is high, so the outer bins over-represent quotes with high "
      "market IVs. Bottom panels: RMSE by |delta| bin; the 0.65-0.85 bin (in-the-money) has the largest errors for "
      "every model (prices dominated by intrinsic value, early exercise and dividends).")
    w("* Sensitivity samples (Table res-errors-alt): " + "; ".join(
        f"{s} broad RMSE Kou-SEJ-Q {_n(A[s]['broad']['rmse']['Kou-SEJ-Q']['pt'])}, DJ-implied "
        f"{_n(A[s]['broad']['rmse']['DJ-implied']['pt'])}, BS-HV {_n(A[s]['broad']['rmse']['BS-HV']['pt'])}"
        for s in ("dev", "holdout")) + ". Out of calibration (few quotes): " + "; ".join(
        f"{s} Kou-SEJ-Q {_n(A[s]['oos']['rmse']['Kou-SEJ-Q']['pt'])}, DJ-implied "
        f"{_n(A[s]['oos']['rmse']['DJ-implied']['pt'])}, Mkt-ATM {_n(A[s]['oos']['rmse']['Mkt-ATM']['pt'])}"
        for s in ("dev", "holdout")) + ". Out of calibration Mkt-ATM still uses the ATM IV of the quote's own "
      "expiration, while DJ-implied and Kou-SEJ-Q extrapolate from the pair; that is why Mkt-ATM is lowest there.")
    rc = {s: sorted(MODELS, key=lambda m: A[s]["core"]["rmse"][m]["pt"]) for s in ("dev", "holdout")}
    w("* Core quotes (spread <= 10%): ranking " + ("the same as" if all(rc[s] == rk[s] for s in ("dev", "holdout"))
                                                   else "different from") + " the common sample's ("
      + "; ".join(f"{s}: " + " < ".join(rc[s]) for s in ("dev", "holdout")) + ").")
    mf = J["metric_comparison"]
    bw = {s: next(r for r in J["cuts"][s]["delta"]["rows"] if r["label"] == "0.15--0.35") for s in ("dev", "holdout")}
    w("* Metric. The pre-registration names the price error divided by the BS vega at the quote's own IV as the "
      "primary metric; the first version of this analysis judged P1-P8 on the IV difference without labeling it as a deviation. "
      "The verdicts now use the pre-registered metric, and the IV-difference verdicts are kept as a sensitivity "
      "check (`predictions_iv` in the JSON, column 'IV diff.' of res-predictions). The two metrics agree to first "
      "order, but they differ for errors of several vol points away from the money, where the price is convex in "
      "volatility. BS-HV's RMSE in the 0.15-0.35 |delta| bin is "
      + "; ".join(f"{_n(bw[s]['rmse_vega']['BS-HV']['pt'])} vega-scaled vs {_n(bw[s]['rmse']['BS-HV']['pt'])} IV "
                  f"difference ({s})" for s in ("dev", "holdout"))
      + (", so with the pre-registered metric the BS-HV benchmark is better in the wings and the event-jump models' "
         "reduction there is smaller (P2)" if all(bw[s]["rmse_vega"]["BS-HV"]["pt"] < bw[s]["rmse"]["BS-HV"]["pt"]
                                                  for s in ("dev", "holdout")) else "")
      + ". Component verdicts that differ between the metrics (vega / IV): "
      + "; ".join(f"{s}: " + (", ".join(f"{f['label']} {_n(f['vega']['pt'], 2)} {f['vega_verdict']} / "
                                         f"{_n(f['iv']['pt'], 2)} {f['iv_verdict']}"
                                         + ("" if f["counted"] else f" [{f['var']}, not counted]")
                                         for f in mf[s]["component_flips"]) or "none")
                  for s in ("dev", "holdout"))
      + ". Overall verdicts that differ: " + ("; ".join(
          f"{s}: " + ", ".join(f"{p} {v['vega']} / {v['iv']}" for p, v in mf[s]["overall_differences"].items())
          for s in ("dev", "holdout") if mf[s]["overall_differences"]) or "none") + ".\n")

    # 3 MC
    w("## 3. Mispricing captured (Table res-mc; Figure fig_res_mc_cuts)\n")
    for s in ("dev", "holdout"):
        w(f"* {s}: MC vs BS-HV: " + "; ".join(f"{m} {_ci(MC[s][m]['vs_bshv'])}" for m in MODELS[1:]) + ".")
    w("* MC is a ratio of sums of absolute dollar errors, so it weights high-priced options more than the "
      "event-average IV RMSE. Against BS-IVlong the historical-variance models have negative MC (they are worse than "
      "a flat longer-dated ATM IV); see the table.\n")

    # 4 tests
    w("## 4. Tests of equal accuracy and the Model Confidence Set (Tables res-tests, res-mcs)\n")
    for s in ("dev", "holdout"):
        rows_ = [r for r in T[s] if r["subset"] == "all" and (r["bench"] != "BS-HV")]
        w(f"* {s}: " + "; ".join(f"{r['model']} vs {r['bench']} d = {_n(r['mean'], 1)}, t = {_n(r['t'])}, "
                                 f"GW p = {_n(r['gw_p'], 3)}" for r in rows_) + ".")
    for s in ("dev", "holdout"):
        vb = [r for r in T[s] if r["subset"] == "all" and r["bench"] == "BS-HV"]
        weak = [f"{r['model']} (t = {_n(r['t'])})" for r in vb if not (np.isfinite(r["t"] or np.nan) and r["t"] < -3)]
        w(f"* {s}, against BS-HV: every model has a lower loss with t < -3"
          + (f" except {', '.join(weak)}" if weak else "") + ".")
    for s in ("dev", "holdout"):
        sub = [r for r in T[s] if r["subset"] != "all"]
        w(f"* {s}, Kou-SEJ-Q vs DJ-implied on subsets: " + "; ".join(
            f"{r['subset']} (n = {r['n']}) d = {_n(r['mean'], 1)}, t = {_n(r['t'])}" for r in sub) + ".")
    M_ = J["mcs"]
    w("* 90% Model Confidence Set (T_max, block bootstrap of 4 consecutive announcement weeks): " + "; ".join(
        f"{s}: {{{', '.join(M_[s]['included'])}}}" for s in SPLITS) + ". The same sets result with blocks of 1, 2 "
      "and 8 weeks" + ("" if all(M_[s]["block_sensitivity"][b] == M_[s]["included"] for s in SPLITS
                              for b in ("1", "2", "8")) else " except as recorded in `mcs.<split>.block_sensitivity`")
      + ". MCS p-values: " + "; ".join(f"{s}: " + ", ".join(f"{m} {_n(M_[s]['mcs_p'][m], 3)}" for m in MODELS)
                                       for s in ("dev", "holdout")) + ".")
    w("* The same MCS with the pre-registered vega-scaled loss (column In_v of res-mcs; `\\ResMCSvsetHold`): "
      + "; ".join(f"{s}: {{{', '.join(M_[s]['vega_loss']['included'])}}}" for s in SPLITS) + ".")
    TV = J["tests_vega"]
    for s in ("dev", "holdout"):
        rows_ = [r for r in TV[s] if r["bench"] != "BS-HV"]
        w(f"* {s}, Diebold-Mariano on the vega-scaled loss (JSON `tests_vega`, Panel C of res-tests): " + "; ".join(
            f"{r['model']} vs {r['bench']} d = {_n(r['mean'], 1)}, t = {_n(r['t'])}" for r in rows_) + ".")
    tq = {s: (next(r for r in T[s] if r["subset"] == "all" and r["model"] == "Kou-SEJ-Q" and r["bench"] == "DJ-implied"),
              next(r for r in TV[s] if r["model"] == "Kou-SEJ-Q" and r["bench"] == "DJ-implied")) for s in SPLITS}
    inq = {s: ("Kou-SEJ-Q" in M_[s]["included"], "Kou-SEJ-Q" in M_[s]["vega_loss"]["included"]) for s in SPLITS}
    w("* Kou-SEJ-Q against DJ-implied depends on the metric (positive t: Kou-SEJ-Q has the larger loss): "
      "Diebold-Mariano t with the IV difference / the vega-scaled loss " + "; ".join(
          f"{s} {_n(tq[s][0]['t'])} / {_n(tq[s][1]['t'])}" for s in ("dev", "holdout"))
      + "; Kou-SEJ-Q in the 90% MCS with the IV-difference loss: " + ", ".join(
          f"{s} {'yes' if inq[s][0] else 'no'}" for s in SPLITS) + "; with the vega-scaled loss: " + ", ".join(
          f"{s} {'yes' if inq[s][1] else 'no'}" for s in SPLITS) + ". The vega-scaled loss weights over-pricing "
      "errors away from the money more and under-pricing errors less than the IV difference (the price is convex "
      "in volatility there); the tests are not P1-P8 components, so no verdict depends on this, but quote both.")
    MA = {s: J["eep"][s]["mcs_with_american"] for s in SPLITS}
    w("* On the American subsample (stratified 10% of events), an MCS that includes Kou-SEJ-Q-Am: " + "; ".join(
        f"{s} ({MA[s]['n_events']} events): {{{', '.join(MA[s]['included'])}}}" for s in SPLITS) +
      ". The American price helps mainly through calls with an ex-dividend date (section 8).\n")

    # 5 regressions
    w("## 5. Regressions of loss differentials on characteristics (Table res-regress)\n")
    for s in ("dev", "holdout"):
        for k, lab in (("KouQ_minus_BSHV_mse", "Kou-SEJ-Q minus BS-HV"), ("KouQ_minus_DJimpl_mse",
                                                                          "Kou-SEJ-Q minus DJ-implied")):
            o = J["regress"][s][k]
            sig = [f"{v.replace(chr(92) + ' ', ' ')} {_n(b)} ({_n(se)})" for v, b, se in zip(o["vars"], o["beta"],
                                                                                          o["se"])
                   if v != "Intercept" and b is not None and se and abs(b) > 2 * se]
            w(f"* {s}, {lab} (N = {o['n']:,}, {o['firms']} firms, {o['quarters']} quarters, R2 = {_n(o['r2'], 3)}): "
              f"coefficients with |t| > 2: {'; '.join(sig) if sig else 'none'}.")
    neg = all(J["regress"][s]["KouQ_minus_BSHV_mse"]["beta"][REG_VARS.index(v)] <
              -2 * J["regress"][s]["KouQ_minus_BSHV_mse"]["se"][REG_VARS.index(v)]
              for s in ("dev", "holdout") for v in ("Past move T3", "Var.\\ ratio T3"))
    if neg:
        w("* Reading: in both samples the Kou-SEJ-Q gain over BS-HV is larger (negative coefficients, |t| > 2) for "
          "firms in the top past-move tercile and the top implied/historical variance tercile, i.e. where the "
          "announcement variance that BS-HV omits is largest.")
    w(f"* The development regressions have {J['regress']['dev']['KouQ_minus_BSHV_mse']['quarters']} calendar-quarter "
      "clusters, so their two-way standard "
      "errors are unreliable; firm-only clustered errors are in the JSON (`se_firm_only`). Per-event RMSE "
      "differentials (instead of MSE) are in `regress.<split>.*_rmse`.\n")

    # 6 cuts
    w("## 6. Pre-registered cuts (Tables res-cuts-dev, res-cuts-holdout, res-cuts-all; Figure fig_res_mc_cuts)\n")
    for s in ("dev", "holdout"):
        C = J["cuts"][s]
        parts = []
        for key in ("delta", "dte", "past", "vix", "spread", "price"):
            parts.append(f"{C[key]['title'].replace(chr(92), '').replace('$', '')}: " + ", ".join(
                f"{r['label'].replace('--', '-')} {_n(r['rmse']['Kou-SEJ-Q']['pt'])}/{_n(r['rmse']['DJ-implied']['pt'])}"
                f"/{_n(r['rmse']['BS-HV']['pt'])} ({r['n_events']:,} ev.)" for r in C[key]["rows"]))
        w(f"* {s}, RMSE Kou-SEJ-Q / DJ-implied / BS-HV by cut: " + "; ".join(parts) + ".")
    w("* The spread tercile 3 holds few events because the quote filters (relative spread <= 20%) remove most quotes "
      "of wide-spread names. The shortest DTE bin (5-15 days) has the largest BS-HV errors: the announcement "
      "variance is a larger share of the total variance when little time remains.\n")

    # 7 post
    w("## 7. Post-event errors and the IV crush (Tables res-post, res-crush)\n")
    for s in ("dev", "holdout"):
        p = J["post"][s]
        w(f"* {s} ({p['n_events_post']:,} events, {p['n_quotes_post']:,} quotes passing the filters at d_post): "
          "post-event RMSE " + ", ".join(f"{m} {_n(p['post_rmse'][m]['pt'])}" for m in MODELS) + ".")
        c = p["atm_crush"]
        w(f"  ATM crush (contract nearest the forward): market {_n(c['market_mean'])} vol points on average; predicted "
          + ", ".join(f"{m} {_n(c['models'][m]['mean_pred'])} (MZ slope {_n(c['models'][m]['mz_b'])})"
                      for m in MZ_CRUSH_MODELS) + ".")
    w("* After the announcement every model is priced with its background diffusion only. DJ-hist and Kou-SEJ-P "
      "share BS-HV's background, so their post-event errors equal BS-HV's by construction; DJ-implied, "
      "Kou-SEJ-Q-prereg and Kou-SEJ-Q use option-implied backgrounds, which are closer to the post-event IV level. "
      "The post-event reduction relative to BS-HV therefore measures the background volatility, not the "
      "announcement model.")
    big = all(J["post"][s]["atm_crush"]["models"][m]["mean_pred"] > J["post"][s]["atm_crush"]["market_mean"]
              for s in ("dev", "holdout") for m in ("DJ-implied", "Kou-SEJ-Q"))
    mzlow = all((J["post"][s]["atm_crush"]["models"][m]["mz_b"] or 1) < 1 for s in ("dev", "holdout")
                for m in ("DJ-implied", "Kou-SEJ-Q", "Kou-SEJ-Q-prereg"))
    if big:
        w("* DJ-implied and Kou-SEJ-Q predict a larger ATM crush than the market shows in both samples: their "
          "post-event (background) IV is below the market's post-event IV.")
    if mzlow:
        w("* The MZ slopes of the option-implied models are below one: the cross-section of predicted crushes is too "
          "dispersed relative to the realized one.")
    w("* Mkt-ATM at d_post uses the post-event ATM IV, information of d_post: a reference, not a forecast.\n")

    # 8 EEP
    w("## 8. Early exercise (Table res-eep)\n")
    for s in ("dev", "holdout"):
        for meth in ("FD Kou-SEJ-Q", "CRR-HV"):
            g = J["eep"][s][meth]["groups"]
            pe = J["eep"][s][meth]["put_errors"]
            w(f"* {s}, {meth}: put EEP median ${_n(g['puts'].get('median'), 3)} (p90 ${_n(g['puts'].get('p90'), 3)}), "
              f"{_n(g['puts'].get('median_pct'), 2)}% of the European price (p90 {_n(g['puts'].get('p90_pct'), 2)}%); "
              f"in-the-money puts median ${_n(g['puts, |delta| 0.65-0.85'].get('median'), 3)}; dividend calls median "
              f"${_n(g['calls with a dividend'].get('median'), 3)}. Using the American price changes the RMSE by "
              f"{_ci(pe['all_red'], 1)}% on all quotes, {_ci(pe['div_red'], 1)}% on calls with a dividend and "
              f"{_ci(pe['red'], 1)}% on puts (positive = improvement).")
    gH = J["eep"]["holdout"]["FD Kou-SEJ-Q"]["groups"]
    pct_rng = [gH[k]["median_pct"] for k in ("puts, |delta| 0.15-0.35", "puts, |delta| 0.35-0.65",
                                             "puts, |delta| 0.65-0.85") if gH[k].get("n")]
    w("* Development rates were close to zero, so the put premium is negligible there; in the holdout the median "
      f"put premium is {_n(min(pct_rng))}% to {_n(max(pct_rng))}% of the European price across the |delta| bins. "
      "The American price helps most for calls whose life holds an "
      "ex-dividend date. For puts the American Kou-SEJ-Q does worse than the European one at the money in the "
      "holdout: Kou-SEJ-Q is calibrated so that its European price matches the European-inverted IV of American "
      "ATM quotes, which already contain the premium; adding the FD premium counts it twice at the money (bias "
      f"{_n(J['eep']['holdout']['FD Kou-SEJ-Q']['put_errors']['bias_eu']['pt'])} -> "
      f"{_n(J['eep']['holdout']['FD Kou-SEJ-Q']['put_errors']['bias_am']['pt'])} vol points on puts). "
      "This is a property of the frozen specification (European calibration, American pricing), stated, not changed. "
      "The post-freeze exploratory recalibration of the American price to the American quotes (results_amcal.py, "
      "output/results_amcal.json; not pre-registered) confirms the double count at the calibration strikes of "
      "expirations without a dividend but removes only part of the rise of the put bias, which is largest for "
      "in-the-money puts; the double count explains only part of the put result. "
      "CRR-HV improves on BS-HV for in-the-money puts mainly because BS-HV under-prices everything.\n")

    # 9 premium
    w("## 9. Earnings variance premium and P versus Q (Table res-premium; Figure fig_res_premium)\n")
    for s in SPLITS:
        pr = J["premium"][s]
        o = pr["overall"]
        w(f"* {s}: premium ratio mean(dj_sigma_J^2)/mean(z^2) = {_n(o['ratio'])} [{_n(o['lo'])}, {_n(o['hi'])}] over "
          f"{o['n']:,} primary-sample events; VIX terciles " + ", ".join(
            f"T{t} {_n(pr['by_vix'][t]['ratio'])} [{_n(pr['by_vix'][t]['lo'])}, {_n(pr['by_vix'][t]['hi'])}]"
            for t in ("1", "2", "3")) + f"; high minus low {_ci(pr['vix_high_minus_low'])}; on the priced events "
          f"{_n(pr['priced']['ratio'])} [{_n(pr['priced']['lo'])}, {_n(pr['priced']['hi'])}].")
    w(f"* These equal the Estimation job's Table est-premium exactly (check `premium_vs_estimation_job`: "
      f"{J['checks']['premium_vs_estimation_job']['verdict']}). A ratio above one is a variance risk premium: a "
      "statement about the risk-neutral versus the physical announcement law, not mispricing.")
    for s in ("dev", "holdout"):
        q = J["p_vs_q"][s]
        wk = (f"weekly settlement payoffs ({q['weekly_n_events']} events, {q['weekly_n_quotes']} quotes): RMSE "
              f"(% of spot) Kou-SEJ-P {_ci(q['weekly_payoff_rmse']['Kou-SEJ-P'])}, Kou-SEJ-Q "
              f"{_ci(q['weekly_payoff_rmse']['Kou-SEJ-Q'])}, BS-HV {_n(q['weekly_payoff_rmse']['BS-HV']['pt'])}; mean "
              f"price minus discounted payoff Kou-SEJ-P {_n(q['weekly_payoff_bias']['Kou-SEJ-P']['pt'])}, Kou-SEJ-Q "
              f"{_n(q['weekly_payoff_bias']['Kou-SEJ-Q']['pt'])}") if q.get("weekly_n_events") else "no weekly events"
        w(f"* {s}: fit to mids, Kou-SEJ-Q reduces the RMSE of Kou-SEJ-P by {_ci(q['fit_red_Q_vs_P'], 1)}%; {wk}; "
          f"post-event mid of the same contract ({q['post_mid_n_events']:,} events): Kou-SEJ-P vs Kou-SEJ-Q RMSE "
          f"reduction {_ci(q['post_mid_red_P_vs_Q'], 1)}%; expected absolute move vs realized |x|: MAE Kou-SEJ-P "
          f"{_ci(q['mae_absmove_P'])}, Kou-SEJ-Q {_ci(q['mae_absmove_Q'])} (means: E|Z| P {_n(q['mean_EabsZ_P'])}%, "
          f"Q {_n(q['mean_EabsZ_Q'])}%, realized {_n(q['mean_absmove'])}%).")
    w("* The weekly options (expiring within a week after the announcement) are the pre-registered secondary sample "
      "'evaluated on settlement payoff'; results_price.py does not price them, so they are priced here from the "
      "frozen per-event parameters with the same kousej functions (independent re-pricing by quadrature agrees to "
      f"{J['checks']['weekly_cos_vs_quadrature']['max_abs_diff']:.1e}). The settlement-payoff comparison is the P8 "
      "component; the post-event-mid comparison was fixed in advance as a secondary measure, reported but not "
      "counted. Realized-payoff RMSEs are dominated by the realized move, so differences between models are small "
      "relative to the RMSE.")
    qh = J["p_vs_q"]["holdout"]
    if qh.get("weekly_n_events"):
        best = min(qh["weekly_payoff_rmse"], key=lambda m: qh["weekly_payoff_rmse"][m]["pt"])
        w(f"* Lowest holdout weekly payoff RMSE: {best} ({_n(qh['weekly_payoff_rmse'][best]['pt'])})"
          + ("; BS-HV under-prices on average, so a low payoff RMSE is not evidence of a correct law: the test "
             "has little power." if best == "BS-HV" else "."))
    nd = J["p_vs_q"]["dev"].get("weekly_n_events", 0)
    if nd < MIN_EVENTS_VERDICT:
        w(f"* The development weekly sample ({nd} events) is below the {MIN_EVENTS_VERDICT}-event minimum.")
    w("")

    # 10 predictions
    w("## 10. Pre-registered predictions P1-P8 (Table res-predictions)\n")
    PI = J["predictions_iv"]
    w("Rule (output/preregistration.md): a prediction fails if the point estimate has the opposite sign, or if the "
      "bootstrap 90% interval excludes the predicted magnitude by more than its own width. Operationalization used "
      "here (coded after the headline RMSEs of both samples had been displayed, see section 11): a component *holds* "
      "if its point estimate satisfies the prediction, *fails* under the rule above, and is *inconclusive* "
      "otherwise; a prediction holds if every counted component holds and fails if any fails. Primary = the frozen "
      "primary Kou-SEJ-Q; literal = with Kou-SEJ-Q-prereg in its place. Every verdict and estimate below uses the "
      "pre-registered metric (price error / BS vega at the quote's own IV); the IV-difference counterpart follows "
      "in brackets as 'IV:' (sensitivity check).\n")
    w("| | dev, vega (primary / literal) | dev, IV diff. (primary / literal) | holdout, vega (primary / literal) | "
      "holdout, IV diff. (primary / literal) |")
    w("|---|---|---|---|---|")
    for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
        w(f"| {p} | " + " | ".join(f"{X[s]['overall'][p]} / {X[s]['overall'][p + '_literal']}"
                                   for s in ("dev", "holdout") for X in (P, PI)) + " |")
    w("")

    def cp(s, p, key, X=None):
        X = P if X is None else X
        return next((c for c in X[s]["components"] if c["pred"] == p and c["key"] == key), None)

    def cv(s, p, key, d=0, X=None):
        c = cp(s, p, key, X)
        return _n(c["stat"]["pt"], d) if c else "n/a"

    def vv(s, p, key, X=None):
        c = cp(s, p, key, X)
        return c["verdict"] if c else "n/a"

    def both(p, key, d=0):
        def one(s):
            c, ci = cp(s, p, key), cp(s, p, key, PI)
            t = f"{cv(s, p, key, d)} ({s}, {vv(s, p, key)}"
            if c and c.get("metric_dep") and ci:
                t += f"; IV: {_n(ci['stat']['pt'], d)}, {ci['verdict']}"
            return t + ")"
        return f"{one('dev')} and {one('holdout')}"

    def pt(s, p, key, X=None):
        c = cp(s, p, key, X)
        return c["stat"]["pt"] if c and c["stat"]["pt"] is not None else np.nan

    near = []
    for X, nm in ((P, "vega"), (PI, "IV")):
        for s in ("dev", "holdout"):
            for c in X[s]["components"]:
                v = c["stat"]["pt"]
                if (c["kind"] in ("gt", "lt", "nonneg") and c["var"] in ("both", "primary", "literal") and v is not None
                        and abs(v) < 0.05 and (nm == "vega" or c.get("metric_dep"))):
                    near.append(f"{c['pred']} {c['label']} ({s}, {nm}) = {v:.4f} -> {c['verdict']}")
    w("Sign-only components whose point estimate lies within 0.05 of zero (the verdict rests on the sign of a number "
      "that is small relative to its interval; quote the value with it): " + ("; ".join(near) or "none") + ".\n")

    # P1: margins of the >= 30% components, post-event construction
    marg = []
    for X, nm in ((P, "vega"), (PI, "IV difference")):
        for s in ("dev", "holdout"):
            for m in JUMP4 + ["Kou-SEJ-Q-prereg"]:
                v = pt(s, "P1", "pre_" + m, X)
                if np.isfinite(v) and abs(v - 30) < 1.0:
                    marg.append(f"{m} {s} ({nm}) {v:.3f}, {v - 30:+.3f} pp from the 30% threshold, "
                                f"{vv(s, 'P1', 'pre_' + m, X)}")
    p1post = ("DJ-hist and Kou-SEJ-P are BS-HV after the announcement (same background), so their post-event "
              "reduction is zero by construction"
              + ("; DJ-implied and Kou-SEJ-Q use option-implied backgrounds, which beat sigma_HV after the "
                 "announcement" if all(pt(s, "P1", f"post_{m}") > 5 for s in ("dev", "holdout")
                                       for m in ("DJ-implied", "Kou-SEJ-Q")) else "")
              + ". The post-event half, as written, presumed a common background.")
    # P2: which models reduce the error more at the money than in the wings, under each metric
    negw = {nm: {s: [m for m in JUMP4 if pt(s, "P2", "wing_" + m, X) < 0] for s in ("dev", "holdout")}
            for X, nm in ((P, "vega"), (PI, "IV"))}
    pastok = all(pt(s, "P2", "past_" + m) > 0 for s in ("dev", "holdout") for m in JUMP4)
    dr = {s: {r["label"]: r for r in J["cuts"][s]["delta"]["rows"]} for s in ("dev", "holdout")}
    wr = {s: {k: dr[s]["0.15--0.35"][k]["BS-HV"]["pt"] / dr[s]["0.35--0.65"][k]["BS-HV"]["pt"]
              for k in ("rmse", "rmse_vega")} for s in ("dev", "holdout")}
    conv = all(wr[s]["rmse_vega"] < wr[s]["rmse"] for s in ("dev", "holdout"))
    p2txt = ("Event-jump models whose reduction is larger at the money than in the wings (negative wing minus ATM): "
             + "; ".join(f"{nm}: " + ", ".join(f"{s} {', '.join(negw[nm][s]) or 'none'}" for s in ("dev", "holdout"))
                         for nm in ("vega", "IV"))
             + "." + (" Under the pre-registered metric BS-HV's wing errors are smaller relative to its ATM errors "
                      "than under the IV difference (ratio of the wing to the ATM RMSE of BS-HV, vega / IV: "
                      + ", ".join(f"{s} {wr[s]['rmse_vega']:.2f} / {wr[s]['rmse']:.2f}" for s in ("dev", "holdout"))
                      + "; the price is convex in volatility away from the money), which lowers the wing reduction "
                        "of every event-jump model relative to BS-HV." if conv else "")
             + (" The past-move ordering goes the predicted way for all four models." if pastok else ""))
    sg4 = {lab: {nm: None for nm in ("vega", "IV")} for lab in ("VIX", "relative-spread")}
    for X, nm in ((P, "vega"), (PI, "IV")):
        for lab in ("VIX", "relative-spread"):
            vals = {m: [pt(s, "P4", f"all_{lab}_{m}", X) for s in ("dev", "holdout")] for m in MODELS}
            sg4[lab][nm] = vals
    p4txt = ("P4 is judged on the residuals of Kou-SEJ-Q (literal: Kou-SEJ-Q-prereg); the pre-registration says "
             "'residual errors (model vs mid)' without naming a model, so the same statistic for every model is "
             "reported (detail rows, not counted). Spread tercile 3 minus the larger of terciles 1 and 2 (vol points, "
             "dev / holdout): " + "; ".join(
                 f"{nm}: " + ", ".join(f"{m} {_n(v[0])} / {_n(v[1])}" for m, v in sg4["relative-spread"][nm].items())
                 for nm in ("vega", "IV"))
             + ". Models with a positive spread component in both samples (vega): "
             + (", ".join(m for m, v in sg4["relative-spread"]["vega"].items() if all(x > 0 for x in v)) or "none")
             + "; negative in both: "
             + (", ".join(m for m, v in sg4["relative-spread"]["vega"].items() if all(x < 0 for x in v)) or "none")
             + ". The 'fails' of the spread component therefore rests on the choice of Kou-SEJ-Q"
             + (" (positive for the models that use no option price)" if all(
                 all(x > 0 for x in sg4["relative-spread"]["vega"][m]) for m in ("BS-HV", "DJ-hist", "Kou-SEJ-P"))
                else "") + ". VIX component (vega, dev / holdout): " + ", ".join(
                 f"{m} {_n(v[0])} / {_n(v[1])}" for m, v in sg4["VIX"]["vega"].items()) + ".")
    p6lit = (pt("dev", "P6", "wing_Kou-SEJ-Q-prereg") > 0 and pt("holdout", "P6", "wing_Kou-SEJ-Q-prereg") > 0
             and pt("dev", "P6", "atm_Kou-SEJ-Q-prereg") < -5 and pt("holdout", "P6", "atm_Kou-SEJ-Q-prereg") < -5)
    p7ok = all(vv(s, "P7", k) == "holds" for s in ("dev", "holdout") for k in ("bshv_wing", "bshv_ATM", "bshv_deep",
                                                                                "dj_wing_atm"))
    CAPX_NOTES = {"skew": f"Literal-variant caveat: the zero-mean DE family cannot match the market's skew slope in "
                          f"{sk['dev']['clipped']:,} of {sk['dev']['n_events']:,} development and "
                          f"{sk['holdout']['clipped']:,} of {sk['holdout']['n_events']:,} holdout common-sample "
                          "events (p set to the closest value)."}

    expl = {
        "P1": "Pre-event RMSE reduction vs BS-HV (%): " + "; ".join(f"{m} {both('P1', 'pre_' + m, 2)}" for m in JUMP4) +
              ". Post-event reduction (%): " + "; ".join(f"{m} {both('P1', 'post_' + m, 1)}" for m in JUMP4) +
              ". " + p1post + (" Components within 1 pp of the threshold: " + "; ".join(marg) + "." if marg else ""),
        "P2": "Reduction wing minus ATM (percentage points): " + "; ".join(
            f"{m} {both('P2', 'wing_' + m, 1)}" for m in JUMP4) + ". Top minus bottom past-move tercile: " + "; ".join(
            f"{m} {both('P2', 'past_' + m, 1)}" for m in JUMP4) + ". " + p2txt,
        "P3": f"Minimum over models of ATM RMSE minus Mkt-ATM (vol points): {both('P3', 'min_atm', 4)}; the minimum "
              f"is attained by {cp('dev', 'P3', 'min_atm')['note']} (dev) and {cp('holdout', 'P3', 'min_atm')['note']}"
              " (holdout). DJ-implied equals Mkt-ATM except on the out-of-calibration quotes, so this difference "
              "comes from those few quotes; under the literal rule a negative point estimate, however small, is the "
              "opposite sign. Every other model is worse than Mkt-ATM at the money (secondary rows).",
        "P4": f"Kou-SEJ-Q RMSE, top VIX tercile minus the larger of the others: {both('P4', 'VIX_Kou-SEJ-Q', 2)}; top "
              f"relative-spread tercile: {both('P4', 'relative-spread_Kou-SEJ-Q', 2)}. Literal variant: VIX "
              f"{both('P4', 'VIX_Kou-SEJ-Q-prereg', 2)}; spread {both('P4', 'relative-spread_Kou-SEJ-Q-prereg', 2)}. "
              + p4txt + " " + CAPX_NOTES.get("skew", ""),
        "P5": f"RMSE reduction DJ-implied vs DJ-hist (%): {both('P5', 'dj')}; Kou-SEJ-Q vs Kou-SEJ-P: "
              f"{both('P5', 'kou_Kou-SEJ-Q')}; Kou-SEJ-Q-prereg vs Kou-SEJ-P: {both('P5', 'kou_Kou-SEJ-Q-prereg')}.",
        "P6": f"Shape gain of Kou-SEJ-Q over DJ-implied, wing minus ATM (pp): {both('P6', 'wing_Kou-SEJ-Q', 1)}; at the "
              f"money (%): {both('P6', 'atm_Kou-SEJ-Q', 1)}. Literal variant: wing minus ATM "
              f"{both('P6', 'wing_Kou-SEJ-Q-prereg', 1)}; at the money {both('P6', 'atm_Kou-SEJ-Q-prereg', 1)}. A "
              "negative gain means the double-exponential smile is worse than the flat DJ-implied IV"
              + ("; the literal variant's large positive wing-minus-ATM number comes from its much worse ATM fit (it "
                 "does not refit the ATM level), not from better wings." if p6lit else ".")
              + " " + CAPX_NOTES.get("skew", ""),
        "P7": "BS-HV mean error by |delta| bin (vol points): " + "; ".join(
            f"{b} {both('P7', 'bshv_' + b, 2)}" for b in ("wing", "ATM", "deep")) +
              f"; DJ-implied wing minus ATM: {both('P7', 'dj_wing_atm', 2)}."
              + (" The sign pattern is the one the verification study predicts: omitting the announcement "
                 "under-prices everything, and a Gaussian announcement variance under-prices the wings relative to "
                 "the money." if p7ok else ""),
        "P8": f"Premium ratio minus one: {both('P8', 'ratio', 2)}; high minus low VIX tercile: "
              f"{both('P8', 'ratio_vix', 2)}; Q vs P on mids (%): {both('P8', 'fit_Kou-SEJ-Q', 1)}; P vs Q on weekly "
              f"settlement payoffs (%): {both('P8', 'weekly_Kou-SEJ-Q', 1)}; secondary, P vs Q on post-event mids "
              f"(%): {both('P8', 'postmid', 1)}. Components with fewer than {MIN_EVENTS_VERDICT} events are not "
              "judged ('too few events'), which makes the prediction inconclusive when no other component fails.",
    }
    for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
        w(f"### {p}: development {P['dev']['overall'][p]}, holdout {P['holdout']['overall'][p]} "
          f"(IV difference: {PI['dev']['overall'][p]}, {PI['holdout']['overall'][p]})\n")
        w(expl[p] + " Components (pre-registered metric; IV-difference counterpart in brackets):")
        for s in ("dev", "holdout"):
            comps = [c for c in P[s]["components"] if c["pred"] == p]
            parts = []
            for c in comps:
                d = comp_decimals(c)
                ci = cp(s, p, c["key"], PI)
                t = (f"{c['label']} = {_ci(c['stat'], d)}{' (' + c['note'] + ')' if c.get('note') else ''} -> "
                     f"{c['verdict']}{'' if c['counted'] else ' [' + c['var'] + ', not counted]'}")
                if c.get("metric_dep") and ci:
                    t += f" [IV: {_ci(ci['stat'], d)}{' (' + ci['note'] + ')' if ci.get('note') else ''} -> " \
                         f"{ci['verdict']}]"
                parts.append(t)
            w(f"* {s}: " + "; ".join(parts) + ".")
        w("")
    w("Check the explanatory sentences above against the component numbers before quoting them (they were written "
      "for the run that produced this file).\n")

    # 11 choices
    w("## 11. Operational choices and deviations (label them as such in the text)\n")
    tc = J["info"]["tercile_ratio_cuts_dev"]
    w("* **Deviation: primary specification.** Kou-SEJ-Q is the recent study's ATM calibration (deviation recorded "
      "in spec_freeze.json); every prediction involving Kou-SEJ-Q is also evaluated with the literal pre-registered "
      "variant Kou-SEJ-Q-prereg, reported alongside. The res-predictions caption says that the bold primary is a "
      "recorded deviation.")
    mf = J["metric_comparison"]
    w("* **Deviation: metric of the descriptive tables.** The pre-registered primary metric is the price error "
      "divided by the BS vega at the quote's own IV. Every P1-P8 verdict uses it. The descriptive tables (res-errors "
      "IV columns, res-mc, res-tests, res-mcs, res-cuts, res-post, res-crush, res-eep, res-regress) use the exact IV "
      "difference; reason: it is the metric of the recent-events study, and the exact inversion avoids the "
      "first-order vega approximation, which misstates errors of several vol points away from the money. "
      "Table res-errors gives the vega-scaled RMSE next to it, res-mc and res-post the vega-scaled reductions, "
      "res-mcs the MCS and res-tests (Panel C) the Diebold-Mariano tests under the vega-scaled loss. History: the first version judged P1-P8 on the IV difference "
      "and called that an operational choice giving 'the same ranking'; an independent re-computation showed that "
      "component verdicts differ between the metrics, so the verdicts were moved to the pre-registered metric and "
      "the IV-difference verdicts are reported as a sensitivity check. Component verdicts that differ: "
      + "; ".join(f"{s}: " + (", ".join(f"{f['label']} ({f['vega_verdict']} with the vega metric, "
                                         f"{f['iv_verdict']} with the IV difference)" for f in mf[s]["component_flips"])
                               or "none") for s in ("dev", "holdout"))
      + ". Overall verdicts that differ: " + ("; ".join(
          f"{s}: " + ", ".join(f"{p} ({v['vega']} / {v['iv']})" for p, v in mf[s]["overall_differences"].items())
          for s in ("dev", "holdout") if mf[s]["overall_differences"]) or "none") + ".")
    vs_ = J["checks"]["verdicts_other_bootstrap_draws"]
    w("* **Timing of the verdict rules (state it in the deviations paragraph of the Results section).** The "
      "verdict rules (judge(): three labels and the failure rule's reading; the aggregation over components; the "
      f"{MIN_EVENTS_VERDICT}-event minimum; the {TIE_TOL} tie tolerance; the statistic chosen for each prediction) "
      "were coded after the headline common-sample RMSEs of both samples had been displayed. No model or setting of "
      "the specification changed afterwards, the re-pricing after the data-error correction recorded in "
      "spec_freeze.json applied the frozen code to corrected inputs, and the re-pricings after later edits of "
      "non-numerical code reproduced every frozen price; the order of these steps cannot be verified "
      "from the files. With other bootstrap "
      "draws (seeds " + ", ".join(str(x) for x in vs_["seeds"]) + ") "
      + ("every component and overall verdict is unchanged under both metrics."
         if vs_["verdict"] == "pass" else
         "these component verdicts change: " + "; ".join(
             f"{k.replace('seed_', 'seed ').replace('_vega', ', vega metric').replace('_iv', ', IV difference')}: "
             f"{', '.join(v)}" for k, v in vs_["changed"].items() if v)
         + (" (no overall verdict changes)." if not any("overall" in x for v in vs_["changed"].values() for x in v)
            else "."))
      + " The move of the verdicts to the pre-registered metric came after all IV-difference verdicts had been "
      "seen; it restores the named metric rather than choosing among alternatives, and both sets are reported.")
    w("* **Known-dividend assumption.** " + J["dividends"]["rule"] + f" ({J['dividends']['counts']['all']['kept_quotes_dividend']:,} "
      f"of {J['dividends']['counts']['all']['kept_quotes']:,} kept quotes). Pre-event inputs are otherwise dated no "
      "later than d_pre; this is the one exception, sanctioned by PLAN.md. State it in the data or results text.")
    w(f"* **Clipped skew fits (literal variant).** {sk['all']['clipped']:,} of {sk['all']['n_events']:,} "
      "common-sample events (section 1); disclosed in the notes of res-errors and res-predictions.")
    ih = J["checks"].get("input_hashes_vs_freeze_record", {})
    w("* **Input files.** The freeze of results_price.py hashed code only. The sha256, size and last-write time of "
      "every input of the pricer (events, sample_quotes, atm_iv, sample_expirations, dividends; event_laws for "
      "checks only) and of this analysis are recorded as an amendment of kind 'input_hashes' in spec_freeze.json "
      "(code/scripts/results_inputs.py --record). "
      + (lambda recs: (f"Latest record {recs[-1]['time_utc']}: files last written after the freeze: "
                       + (", ".join(recs[-1]["inputs_written_after_freeze"]) or "none") + ". ") if recs else "")(
          [a for a in J["inputs"].get("freeze_amendments", []) if "inputs_written_after_freeze" in a])
      + "The first record found every pricing input written before the freeze; the data-error correction "
      "re-wrote events, sample_expirations, sample_quotes and sample_weekly after it (amendments in spec_freeze.json). "
      "results_analysis.py verifies the latest record on every run (check "
      f"input_hashes_vs_freeze_record: {ih.get('verdict', 'n/a')}"
      + (f"; check-only files rewritten since the record: {', '.join(ih['changed_check_only'])}"
         if ih.get("changed_check_only") else "") + "); run results_inputs.py --verify before any re-run "
      "of results_price.py. results_price.py itself does not verify input hashes: any edit to it would change the "
      "spec hash under which the priced chunks are stored.")
    w("* Common sample = all nine models defined; the development common sample is 2021 only (section 1). "
      "Event-average metrics everywhere (the pre-registered unit of inference); pooled RMSE as a second column.")
    w(f"* The implied/historical announcement-variance tercile (not built by the data job) is computed here: ratio "
      f"dj_sigma_J^2 / hist_sigma_J^2, cut points on development primary-sample events with dj_available and n_past >= 4 "
      f"(q1 = {_n(tc['q1'])}, q2 = {_n(tc['q2'])}, n = {tc['n_dev']:,}).")
    w("* Verdict operationalization (not spelled out in the pre-registration): three labels, aggregation over "
      f"components, components with fewer than {MIN_EVENTS_VERDICT} events not judged, RMSE ties below "
      f"{TIE_TOL} vol points count as zero (P3), and these statistics: P1 = 1 - mean RMSE_model / mean RMSE_BS-HV "
      "(>= 30% pre, within +/-5% post); P2 = difference of that reduction between bins/terciles (> 0); P3 = the "
      "minimum over models of RMSE_model - RMSE_Mkt-ATM in the 0.35-0.65 bin (>= 0); P4 = RMSE in tercile 3 minus "
      "the larger of terciles 1 and 2 (> 0); P5 = 1 - RMSE_implied / RMSE_historical (> 0); P6 = gain 1 - RMSE_Q / "
      "RMSE_DJ-implied, wing minus ATM (> 0) and at the money (within +/-5%); P7 = mean signed error (< 0) and its "
      "wing-minus-ATM difference for DJ-implied (< 0); P8 = premium ratio - 1 (> 0), high-minus-low VIX tercile "
      "(> 0), RMSE reduction of Q vs P on mids (> 0) and of P vs Q on weekly settlement payoffs (> 0). Every RMSE and "
      "mean error in these statistics is in the pre-registered vega-scaled metric (the IV difference for the "
      "sensitivity-check verdicts). Coded after the headline RMSEs had been displayed (see above).")
    w("* Tests: Diebold-Mariano with announcement-week clusters (G/(G-1) factor) and Holm adjustment within each "
      "split; Giacomini-White conditional test with instruments (1, VIX, previous week's mean differential); MCS of "
      "Hansen, Lunde and Nason with the T_max statistic and a moving-block bootstrap of 4 announcement weeks; "
      "two-way (firm, calendar quarter) clustered regressions (Cameron-Gelbach-Miller); |t| > 3 is flagged as the "
      "Harvey-Liu-Zhu hurdle. These choices were made with the verdict rules, after the headline RMSEs had been "
      "displayed; the later changes are listed below.")
    w("* Weekly secondary sample priced here from the frozen per-event parameters (no recalibration); realized value "
      "= settlement payoff x exp(-rT); post-event mids as a secondary realized value (no post-event filter, so the "
      "sample is not selected on the move).")
    w("* Changes after the first full run of this script (none alters a verdict statistic; no price, parameter or "
      "model changed): " + "; ".join(POST_FIRST_RUN_CHANGES) + ".")
    w("* Changes after an independent re-computation of the first complete version (the first one changes the "
      "statistic behind the verdicts; no price, parameter or model changed): " + "; ".join(REVISION_CHANGES) + ".")
    w("* JSON units: " + "; ".join(f"{k}: {v}" for k, v in J["units"].items()) + ".")
    w("* Figure moneyness bins (standardized moneyness ln(K/F)/(atm_iv_pre sqrt(DTE/365)), edges "
      f"{KBINS}) were fixed from the quantiles of that variable before any error by moneyness was computed. "
      "Showcase events: " + J["showcase"].get("rule", "") + ": " + ", ".join(
        f"{e_['symbol']} {e_['E']} ({e_['split']})" for e_ in J["showcase"].get("events", [])) + ".\n")

    # 12 checks
    w("## 12. Checks\n")
    for k, v in J["checks"].items():
        w(f"* {k}: {json.dumps(v)}")
    w("")
    # 13 macros
    w("## 13. Macro names (tables/results_macros.tex)\n")
    w("Pattern `\\Res<Quantity><Model><Split>`, split tag Dev / Hold / All, model tags BSHV CRRHV BSIVlong MktATM "
      "DJhist DJimpl KouP KouQ KouQpre KouQAm; digits are spelled out (P1 -> POne). A `CI` suffix gives the 90% "
      "interval '[lo, hi]'. Examples: `\\ResRMSEKouQHold` and `\\ResRMSEKouQHoldCI` (event-average RMSE), "
      "`\\ResBiasBSHVDev`, `\\ResMCKouQHold` (MC vs BS-HV; `MCcrr`, `MCivl` for the other benchmarks), "
      "`\\ResRedDJimplDev` (RMSE reduction vs BS-HV, %), `\\ResNeventsDev`, `\\ResNquotesHold`, `\\ResYearsDev`, "
      "`\\ResMCSsetHold`, `\\ResDMtKouQvsDJimplHold`, `\\ResPremDev` / `\\ResPremDevCI`, `\\ResPremVixHighHold`, "
      "`\\ResPQweeklyRedHold`, `\\ResEEPFDPutMedHold`, `\\ResEEPFDDivRedHold`, `\\ResPostRMSEKouQHold`, "
      "`\\ResCrushMkt Hold`.replace(' ', ''), and for P1-P8 `\\ResVerdictPOneDev` (primary), "
      "`\\ResVerdictPOnelitDev` (literal), component estimates `\\ResPredPOnepreKouQHold` (+ `CI`, `V` for the "
      "verdict, `Margin` for the distance from a >= threshold), all with the pre-registered vega-scaled metric; the "
      "IV-difference sensitivity-check versions carry `IV` after `Pred` / `Verdict` (`\\ResPredIVPOnepreDJhistDev`, "
      "`\\ResVerdictIVPTwoHold`). Vega-scaled descriptive numbers: `\\ResRMSEvegaKouQHold` (+ `CI`), "
      "`\\ResBiasvegaBSHVDev`, `\\ResRedvegaDJhistDev`, `\\ResPostRedvegaKouQHold`, `\\ResMCSvsetHold`. Captions and "
      "disclosures: `\\ResShareInCalibDev`, `\\ResSkewClippedAll` / `\\ResSkewClippedShareAll`, "
      "`\\ResNquotesDivPricedAll`, `\\ResYearsSpanDev`, `\\ResNverdictFlipsDev`. "
      f"{J['macros']['n']} macros in all; none clashes with notation.tex or another macro file.\n")
    # 14 review additions
    w("## 14. Post-freeze sensitivity checks and exploratory analyses (review of 15 October 2026; not pre-registered)\n")
    w("None of these changes a price, a parameter, a verdict rule or a reported verdict; label each in the text as a "
      "sensitivity check or an exploratory analysis. Additions: " + "; ".join(J.get("review_additions", [])) + ".")
    CS = J.get("cluster_sensitivity", {})
    for cl in ("week", "firm"):
        o = CS.get(cl)
        if not o:
            continue
        fl = {s: [f"{f['pred']} {f['label']} ({f['verdict_event']} -> {f['verdict_cluster']})"
                  for f in o["predictions_flips"][s] if f["counted"]] for s in ("dev", "holdout")}
        w(f"* **{cl.capitalize()}-cluster bootstrap** ({o['rule']}; clusters: " + ", ".join(
            f"{s} {o['n_clusters'][s]}" for s in SPLITS) + "). Median ratio of interval widths to the event "
          "bootstrap over the counted P1-P8 components: " + ", ".join(
            f"{s} {_n(o['width_ratio'][s]['predictions_median'], 2)} (range {_n(o['width_ratio'][s]['predictions_min'], 2)}"
            f"-{_n(o['width_ratio'][s]['predictions_max'], 2)})" for s in ("dev", "holdout"))
          + ". Counted component verdicts that change: " + "; ".join(
            f"{s}: " + (", ".join(fl[s]) or "none") for s in ("dev", "holdout"))
          + ". Overall verdicts that change: " + (json.dumps(o["predictions_overall_differences"])
                                                  if any(o["predictions_overall_differences"].values()) else "none")
          + ".")
    P7 = J.get("p7_shape", {})
    if P7:
        w("* **P7 breakdown (exploratory).** DJ-implied mean error (pre-registered metric), wing minus ATM: " + "; ".join(
            f"{s}: aggregate {_ci(P7[s]['aggregate'])}, OTM calls vs same-side ATM {_ci(P7[s]['calls_vs_same'])}, "
            f"OTM puts vs same-side ATM {_ci(P7[s]['puts_vs_same'])}, puts {_n(P7[s]['put_share_wing'], 0)}% of wing "
            f"quotes; after the announcement (Mkt-ATM at d_post, post-event delta bins) {_ci(P7[s]['post_aggregate'])}; "
            f"same contracts, pre minus post {_ci(P7[s]['change_pre_minus_post'])}" for s in ("dev", "holdout"))
          + ". Reading: the clause nets an under-pricing of OTM puts against an over-pricing of OTM calls (a put skew "
          "with some curvature), and the same sign appears after the announcement, so it measures the background "
          "equity smile, not the tails of the announcement law.")
    PU = J.get("post_unfiltered", {})
    if PU:
        w("* **Post-event selection (sensitivity).** Share of common-sample events with a post-event quote that passes "
          "the filters: " + ", ".join(f"{s} {_n(PU[s]['share_with_post'], 0)}%" for s in ("dev", "holdout"))
          + "; median |x| / sigma_J^Q with and without: " + ", ".join(
            f"{s} {_n(PU[s]['median_move_over_sJQ_with'])} vs {_n(PU[s]['median_move_over_sJQ_without'])}"
            for s in ("dev", "holdout"))
          + ". Without the post-event filters (every post-linked contract with a post-event IV): RMSE reduction vs "
          "BS-HV, vega-scaled, " + "; ".join(
            f"{s}: DJ-implied {_ci(PU[s]['red_vega_vs_bshv']['DJ-implied'], 1)}, Kou-SEJ-Q "
            f"{_ci(PU[s]['red_vega_vs_bshv']['Kou-SEJ-Q'], 1)} ({PU[s]['n_events']:,} events)" for s in ("dev", "holdout"))
          + ".")
    PO = J.get("p3_oos_atm", {})
    if PO:
        w("* **P3 detail.** Events with out-of-calibration ATM quotes (the only quotes on which DJ-implied can differ "
          "from Mkt-ATM): " + ", ".join(f"{s} {PO[s]['n_events_oos_atm']} ({PO[s]['n_quotes_oos_atm']} quotes; "
                                         f"non-zero per-event differences {PO[s]['n_events_nonzero_diff']}, of which "
                                         f"{PO[s]['n_nonzero_negative']} negative)" for s in ("dev", "holdout")) + ".")
    w("* **Regressions (sensitivity).** Table res-regress-alt: key coefficients under the IV and vega-scaled losses "
      "(squared and RMSE), two-way, firm-only and quarter fixed-effects t statistics and the wild cluster restricted "
      "bootstrap p-value (Webb weights by quarter). The development regressions have "
      f"{J['regress']['dev']['KouQ_minus_DJimpl_mse']['quarters']} quarter clusters and are not used for inference.\n")
    txt = "\n".join(out) + "\n"
    return txt.replace("`\\ResCrushMkt Hold`.replace(' ', '')", "`\\ResCrushMktHold`")


def write_notes(R: dict, path: Path) -> None:
    path.write_text(notes_text(jsonable(R)), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nboot", type=int, default=NBOOT)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=1e9, help="accepted for symmetry with the pricing script; "
                                                                     "the analysis runs in a few minutes")
    args = ap.parse_args()
    t0 = time.time()
    CAP["nb"] = f"{args.nboot:,}"
    log(f"results_analysis.py start, nboot {args.nboot}, script sha256 {kd.sha256_file(SCRIPT)[:12]}")
    chk: dict = {}
    try:
        from results_inputs import verify as verify_inputs
        chk["input_hashes_vs_freeze_record"] = verify_inputs()
    except Exception as exc:  # noqa: BLE001
        chk["input_hashes_vs_freeze_record"] = dict(verdict=f"not run: {type(exc).__name__}: {exc}")
    log(f"input files vs the freeze record: {chk['input_hashes_vs_freeze_record']}")
    O, E, EV, info = load()
    log(f"loaded {len(O):,} quotes, {O.event_id.nunique():,} events in {info['load_seconds']}s")
    Mk = masks(O)
    R: dict = dict(generated_utc=utc(), script_sha256=kd.sha256_file(SCRIPT), settings=dict(SETTINGS, nboot=args.nboot),
                   post_first_run_changes=POST_FIRST_RUN_CHANGES, revision_changes=REVISION_CHANGES,
                   review_additions=REVIEW_ADDITIONS,
                   units=dict(errors="vol points (IV difference x 100, or price error / BS vega x 100)",
                              reductions="percent: every key containing 'red' (1 - RMSE_a / RMSE_b) x 100",
                              differences_of_reductions="percentage points",
                              mc="fraction: 1 - sum|V_model - mid| / sum|V_bench - mid|",
                              loss="vol points^2 (per-event mean squared error)",
                              usd="dollars", payoff_errors="percent of S_pre", premium_ratio="unit-free"),
                   info=info, models=MODELS, inputs=dict(
                       results_priced=kd.sha256_file(F_PRICED)[:16], results_events=kd.sha256_file(F_EVOUT)[:16],
                       spec_freeze=json.loads((OUT / "spec_freeze.json").read_text(encoding="utf-8")).get("frozen_utc"),
                       freeze_amendments=freeze_amendments()))
    # labels: the announcement years each evaluation sample covers
    for k, v in Mk.items():
        LAB[k], YRS[k] = {}, {}
        for s in SPLITS:
            YRS[k][s] = span(O.year.to_numpy(float)[v & split_mask(O, s)])
            LAB[k][s] = f"{SNAME[s]} {YRS[k][s]}"
    SLAB.update(LAB["common"])
    R["sample_years"] = YRS
    log(f"sample labels: {LAB}")
    R["priced_counts"] = {s: dict(events=int(O[split_mask(O, s)].event_id.nunique()), quotes=int(split_mask(O, s).sum()))
                          for s in SPLITS}
    R["sample_counts"] = {k: {s: dict(quotes=int((v & split_mask(O, s)).sum()),
                                      events=int(O.event_id[v & split_mask(O, s)].nunique())) for s in SPLITS}
                          for k, v in Mk.items()}
    log("sample counts: " + json.dumps(R["sample_counts"]))

    def make(key):
        return {s: Sample(O[Mk[key] & split_mask(O, s)], f"{key}_{s}", args.nboot) for s in SPLITS}

    Ss = make("common")
    errors_block(Ss, R)
    caption_facts(Ss, E, O, R)
    for s in SPLITS:
        log(f"[{s}] common: {Ss[s].n} events, {Ss[s].nq} quotes; RMSE " + ", ".join(
            f"{m} {R['errors'][s]['models'][m]['rmse_ev'].pt:.2f}" for m in MODELS))
    Sb, So, Sc = make("broad"), make("oos"), make("core")
    alt_block(Sb, So, Sc, R)
    del Sb, Sc
    mc_block(Ss, R)
    tests_block(Ss, R)
    log("tests done")
    mcs_block(Ss, R, args.nboot)
    for s in SPLITS:
        log(f"[{s}] MCS 90%: {R['mcs'][s]['included']}")
    regress_block(Ss, R)
    cuts_block(Ss, R)
    log("cuts done")
    Sp, Sx = make("post"), make("change")
    post_block(Sp, Sx, R)
    Sa = make("american")
    eep_block(Sa, Ss, R)
    del Sa
    premium_block(EV, E, R, chk)
    Wk = price_weekly(E, chk)
    log(f"weekly priced: {len(Wk)} quotes, {Wk.event_id.nunique()} events; check {chk['weekly_cos_vs_quadrature']}")
    Sv = make("realized")
    pq_block(Ss, Sv, Wk, R, args.nboot)
    del Sv
    R["predictions"] = predictions_block(Ss, Sp, R, "vega")
    R["predictions_iv"] = predictions_block(Ss, Sp, R, "iv")
    R["metric_comparison"] = metric_comparison(R)
    for s in SPLITS:
        log(f"[{s}] verdicts (pre-registered vega-scaled metric): {R['predictions'][s]['overall']}")
        log(f"[{s}] verdicts (IV difference): {R['predictions_iv'][s]['overall']}")
        log(f"[{s}] component verdicts that differ: " + "; ".join(
            f"{f['label']}: {f['vega_verdict']} (vega) vs {f['iv_verdict']} (IV)"
            for f in R["metric_comparison"][s]["component_flips"]))
    checks_block(O, Ss, R, chk)
    verdict_stability(O, Mk, R, chk, args.nboot)
    log(f"verdict stability: {chk['verdicts_other_bootstrap_draws']}")
    # post-freeze sensitivity checks and exploratory analyses (REVIEW_ADDITIONS; no reported verdict changes)
    for cl in ("week", "firm"):
        cluster_block(O, Mk, EV, E, Wk, R, args.nboot, cl)
        cs = R["cluster_sensitivity"][cl]
        log(f"cluster bootstrap ({cl}; clusters {cs['n_clusters']}): component verdict changes "
            + json.dumps({s: [f"{f['pred']} {f['key']}: {f['verdict_event']} -> {f['verdict_cluster']}"
                              for f in cs["predictions_flips"][s] if f["counted"]] for s in SPLITS})
            + f"; overall changes {cs['predictions_overall_differences']}; width ratios "
            + json.dumps({s: round(cs['width_ratio'][s]['predictions_median'], 2) for s in SPLITS}))
    wk = R["cluster_sensitivity"]["week"]
    chk["verdicts_week_cluster"] = dict(
        component_changes={s: [f"{f['pred']} {f['key']}: {f['verdict_event']} -> {f['verdict_cluster']}"
                               for f in wk["predictions_flips"][s] if f["counted"]] for s in SPLITS},
        overall_changes=wk["predictions_overall_differences"],
        verdict="no overall verdict changes" if not any(wk["predictions_overall_differences"].values())
        else "overall verdicts change")
    p7_shape_block(Ss, Sp, Sx, R)
    del Sx
    post_unfiltered_block(O, Mk, E, Ss, Sp, R, args.nboot)
    oos_atm_block(Ss, R)
    gauss_p_block(Ss, R)
    atm_delta_bins_block(Ss, R)
    for s in SPLITS:
        g = R["gauss_p"][s]["iv"]["all"]["rmse"]
        a = R["atm_delta_bins"][s]["by_bin"]
        log(f"[{s}] variance against shape (IV RMSE): DJ-hist {g['DJ-hist'].pt:.2f}, {GP} {g[GP].pt:.2f}, "
            f"Kou-SEJ-P {g['Kou-SEJ-P'].pt:.2f}; ATM-IV delta bins, Kou-SEJ-Q wing/ATM/deep "
            + "/".join(f"{a[b]['rmse_atm']['Kou-SEJ-Q'].pt:.2f}" for b in ("wing", "atm", "deep"))
            + " (own-IV bins " + "/".join(f"{a[b]['rmse_own']['Kou-SEJ-Q'].pt:.2f}" for b in ("wing", "atm", "deep"))
            + ")")
    chk["djhist_recomputed_from_inputs"] = dict(max_abs_diff=info.get("djhist_recomputed_max_abs_diff"),
                                                verdict="pass" if (info.get("djhist_recomputed_max_abs_diff") or 1)
                                                < 1e-9 else "fail")
    R["checks"] = chk
    log("checks: " + json.dumps({k: (v.get("verdict") if isinstance(v, dict) else v) for k, v in chk.items()}))

    # tables
    write_errors_table(R)
    write_alt_table(R)
    write_mc_table(R)
    write_tests_table(R)
    write_mcs_table(R)
    write_regress_table(R)
    write_cuts_tables(R)
    write_post_tables(R)
    write_eep_table(R)
    write_premium_table(R)
    write_predictions_table(R)
    # figures
    if not args.no_figures:
        fig_moneyness(Ss, R)
        fig_mc_cuts(R)
        fig_showcase(Ss, E, R)
        fig_premium(R)
    else:
        R["showcase"] = dict(events=[])
    M = build_macros(R)
    R["macros"] = write_macros(M)
    R["macro_values"] = M.M
    # event-level metrics for later checks
    rows = []
    for s in ("dev", "holdout"):
        S = Ss[s]
        d = pd.DataFrame({"event_id": S.ids, "split": s})
        for m in MODELS:
            d["rmse_" + m] = S.per_event("e_" + m, None, "rms")[0]
            d["mse_" + m] = S.per_event("e_" + m, None, "ms")[0]
            d["sae_" + m] = S.bc(S.col("ae_" + m), S.all)
        d["n_quotes"] = S.cnt(S.all)
        rows.append(d)
    pd.concat(rows, ignore_index=True).to_parquet(F_EVMET, index=False)
    R["runtime_s"] = round(time.time() - t0, 1)
    kd.write_json(F_SUMMARY, jsonable(R))
    write_notes(R, F_NOTES)
    log(f"done in {R['runtime_s']}s: {len([q for q in TAB.glob('res_*.tex') if q.name != 'res_amcal.tex'])} tables, {R['macros']['n']} macros")


if __name__ == "__main__":
    main()
