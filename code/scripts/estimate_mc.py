#!/usr/bin/env python
r"""estimate_mc.py -- Monte Carlo studies of the estimators used in the estimation section.

Four studies, every number of which is written to ``output/estimation_mc.json``:

(a) the one-standard-deviation *threshold rule* (jump if |r| > sd(r); lambda = share flagged; eta = 1/mean|flagged|;
    sigma = sd(all) sqrt(252)) under (i) Gaussian returns without jumps, (ii) true Kou returns and (iii) 72 Gaussian
    days plus 8 scheduled announcement jumps -> ``tables/est_threshold.tex``, ``figures/fig_est_threshold.pdf``;
(b) the characteristic-function *maximum-likelihood* estimator of the Kou daily-return density (free drift,
    reparameterized constraints, Nelder-Mead then BFGS from several starts; density by FFT inversion of
    ``kousej.model.Kou.cf_logreturn`` on a fixed grid with interpolation) at n = 80, 250, 1000, 2520, and its ridge
    behavior on jump-free data -> ``tables/est_mle.tex``;
(c) the closed-form MLE of the double-exponential *announcement law* from n = 8, 12, 20, 40 announcement returns,
    with exact exponential standard errors, bias and 90% confidence-interval coverage, the diffusion-contamination
    case with a second-moment correction, and AIC model selection among DE, Gaussian and Student-t(4) laws
    -> ``tables/est_delaw.tex``, ``figures/fig_est_delaw.pdf``.  The rate estimators have no finite unconditional
    mean or variance (n+ = 1 and n+ = 2 have positive probability at every n), so their bias is reported
    conditional on n+- >= 2, their sd and RMSE conditional on n+- >= 3, with medians and, for clean data, the exact
    conditional values (RATE_MOMENTS_NOTE);
(d) the *two-expiry decomposition* sigma_J^2 = T1 IV1^2 - T1 (T2 IV2^2 - T1 IV1^2)/(T2 - T1) under quote noise
    -> ``tables/est_twoexp.tex``.

Run from the paper folder:

    python code/scripts/estimate_mc.py [--fast] [--workers W] [--skip-mle] [--max-minutes M]

``--fast`` shrinks every replication count (smoke test, about three minutes on 3 workers); the full run takes
roughly 80-100 minutes on 3 workers, almost all of it in study (b).  ``--workers 1`` disables the process pool.
Study (b) is resumable: every finished fit is appended to ``output/estimation_mc_chunks/mle_<design hash>.jsonl``
and skipped on the next invocation; with ``--max-minutes M`` the script stops submitting fits after M minutes,
saves what is done, writes nothing else and exits with status 3, so it can be re-invoked until the study is
complete (the tables, figures and JSON are written only by a complete run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats
from scipy.fft import fft
from scipy.optimize import minimize
from scipy.special import expit, gammaln

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import verify_common as vc  # noqa: E402  (paths, table writer, figure style)
from kousej.bench import bs_price, dj_decompose, implied_vol  # noqa: E402
from kousej.model import Kou  # noqa: E402

DT = 1.0 / 252.0
SQ252 = math.sqrt(252.0)
SEED = 20261013
JSON_PATH = vc.OUTPUT / "estimation_mc.json"
LOG_PATH = vc.OUTPUT / "estimation_mc_log.txt"
CHUNK_DIR = vc.OUTPUT / "estimation_mc_chunks"
SCRIPT = "code/scripts/estimate_mc.py"
SCRIPT_TEX = SCRIPT.replace("_", r"\_")
EXIT_INCOMPLETE = 3

# ----------------------------------------------------------------------------------------------------------------
# Designs (all fixed before any simulation was run; intensities of the threshold study are per trading day)
# ----------------------------------------------------------------------------------------------------------------
TH_N = [24, 80, 250, 2520]
GAUSS_SD = 0.02                                   # daily sd of the jump-free design (sigma = 0.3175 per sqrt-year)
KOU_TRUTH = dict(sigma=0.30, lam_day=0.3, p=0.4, eta1=25.0, eta2=20.0)
ANN_SD, ANN_N_GAUSS, ANN_N_EVENTS = 0.06, 72, 8   # design (iii): 72 Gaussian days + 8 announcement days
FIG_LAMS = [0.0, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]  # true daily intensities for fig:est-threshold
FIG_N = [80, 2520]

MLE_N = [80, 250, 1000, 2520]
MLE_REPS = {80: 200, 250: 200, 1000: 200, 2520: 50}
RIDGE_N = [250, 2520]
RIDGE_REPS = {250: 100, 2520: 50}
PROFILE_LAMS = [1.0, 5.0, 25.0, 75.6, 250.0, 750.0, 2520.0]   # per year
PROFILE_SAMPLES = 10

DE_TRUTH = dict(p=0.45, eta1=20.0, eta2=16.0)
DE_N = [8, 12, 20, 40]
DE_N_FIG = [6, 8, 10, 12, 16, 20, 30, 40, 60]
DE_REPS = 5000
CONTAM_K, CONTAM_SIGMA_D = 2, 0.02

TE_T1, TE_T2 = 14.0 / 252.0, 28.0 / 252.0
TE_SIGMA_BG = 0.30
TE_SIGJ = [0.04, 0.06, 0.08, 0.10]
TE_SPREADS = [0.05, 0.10, 0.20]
TE_REPS = 5000
TE_S0, TE_K, TE_R, TE_Q = 100.0, 100.0, 0.04, 0.0


# ----------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------
class Log:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lines: List[str] = []
        self.t0 = time.perf_counter()

    def __call__(self, s: str = "") -> None:
        print(s)
        sys.stdout.flush()
        self.lines.append(str(s))

    def section(self, title: str) -> None:
        self("")
        self("=" * 78)
        self(f"{title}   [t = {time.perf_counter() - self.t0:.0f} s]")
        self("=" * 78)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def summ(x) -> dict:
    """mean, 5th/50th/95th percentiles, sd and the share of finite values."""
    x = np.asarray(x, float).ravel()
    ok = np.isfinite(x)
    v = x[ok]
    if v.size == 0:
        return dict(mean=None, p05=None, p50=None, p95=None, sd=None, n=0, share_finite=0.0)
    return dict(mean=float(v.mean()), p05=float(np.percentile(v, 5)), p50=float(np.median(v)),
                p95=float(np.percentile(v, 95)), sd=float(v.std(ddof=1)) if v.size > 1 else 0.0,
                n=int(v.size), share_finite=float(ok.mean()))


def de_second_moment(p, eta1, eta2):
    r"""E[Z^2] = 2p/eta1^2 + 2(1-p)/eta2^2 (terms with p = 0 or 1 contribute 0 even if eta is undefined)."""
    p = np.asarray(p, float)
    e1 = np.asarray(eta1, float)
    e2 = np.asarray(eta2, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(p > 0, 2.0 * p / e1 ** 2, 0.0)
        t2 = np.where(p < 1, 2.0 * (1.0 - p) / e2 ** 2, 0.0)
    return t1 + t2


def de_mean(p, eta1, eta2):
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(p > 0, p / np.asarray(eta1, float), 0.0)
        t2 = np.where(p < 1, (1.0 - p) / np.asarray(eta2, float), 0.0)
    return t1 - t2


def de_var(p, eta1, eta2):
    return de_second_moment(p, eta1, eta2) - de_mean(p, eta1, eta2) ** 2


def sim_kou(rng, reps: int, n: int, sigma: float, lam_day: float, p: float, eta1: float, eta2: float,
            mu_d: Optional[float] = None) -> np.ndarray:
    """``reps`` x ``n`` matrix of daily Kou log returns (intensity per trading day); by default the drift
    removes the jump mean so that E[r] = 0."""
    if mu_d is None:
        mu_d = -lam_day * (p / eta1 - (1.0 - p) / eta2)
    z = rng.standard_normal((reps, n))
    r = mu_d + sigma * math.sqrt(DT) * z
    if lam_day > 0:
        N = rng.poisson(lam_day, (reps, n))
        tot = int(N.sum())
        if tot:
            up = rng.random(tot) < p
            Y = np.where(up, rng.exponential(1.0 / eta1, tot), -rng.exponential(1.0 / eta2, tot))
            idx = np.repeat(np.arange(reps * n), N.ravel())
            r = r + np.bincount(idx, weights=Y, minlength=reps * n).reshape(reps, n)
    return r


# ----------------------------------------------------------------------------------------------------------------
# (a) Threshold estimator
# ----------------------------------------------------------------------------------------------------------------
THRESHOLD_DEF = ("jump if |r_i| > sd(r) (population sd, ddof = 0); lambda_hat = (number flagged)/n, a share per "
                 "trading day; p_hat = share of flagged returns that are positive; eta1_hat = 1/mean(flagged "
                 "positive r); eta2_hat = 1/mean(|flagged negative r|); sigma_hat = sd(r) sqrt(252); the total "
                 "daily variance the pricer is handed is sd(r)^2 + lambda_hat (2 p_hat/eta1_hat^2 + "
                 "2 (1-p_hat)/eta2_hat^2) and the variance ratio divides it by the true mean daily variance of "
                 "the design.")


def threshold_estimator(R: np.ndarray) -> Dict[str, np.ndarray]:
    """Row-wise threshold estimator on a ``reps`` x ``n`` matrix."""
    R = np.asarray(R, float)
    n = R.shape[1]
    sd = R.std(axis=1, ddof=0)
    flag = np.abs(R) > sd[:, None]
    nflag = flag.sum(1)
    pos = flag & (R > 0)
    neg = flag & (R < 0)
    npos, nneg = pos.sum(1), neg.sum(1)
    spos = np.where(pos, R, 0.0).sum(1)
    sneg = np.where(neg, -R, 0.0).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = nflag / n
        p = np.where(nflag > 0, npos / np.maximum(nflag, 1), np.nan)
        eta1 = np.where(npos > 0, npos / spos, np.nan)
        eta2 = np.where(nneg > 0, nneg / sneg, np.nan)
    EY2 = de_second_moment(np.nan_to_num(p, nan=0.5), eta1, eta2)
    var_model = sd ** 2 + lam * EY2
    return dict(sigma=sd * SQ252, sigma_d=sd, lam=lam, p=p, eta1=eta1, eta2=eta2, var_model_daily=var_model)


def _th_summary(est: dict, true_var: float) -> dict:
    out = {k: summ(est[k]) for k in ("sigma", "lam", "p", "eta1", "eta2")}
    out["lam_per_year"] = summ(est["lam"] * 252.0)
    out["var_ratio"] = summ(est["var_model_daily"] / true_var)
    out["vol_ratio"] = summ(np.sqrt(est["var_model_daily"] / true_var))
    out["share_lam_gt_0.2"] = float(np.mean(est["lam"] > 0.2))
    out["share_lam_zero"] = float(np.mean(est["lam"] == 0))
    return out


def run_threshold(rng: np.random.Generator, reps: int, log: Log) -> dict:
    log.section("(a) threshold estimator")
    kt = KOU_TRUTH
    kou_var_daily = kt["sigma"] ** 2 * DT + kt["lam_day"] * de_second_moment(kt["p"], kt["eta1"], kt["eta2"])
    ann_eta = math.sqrt(2.0) / ANN_SD                      # symmetric DE with sd = ANN_SD
    ann_var_daily = GAUSS_SD ** 2 + ANN_N_EVENTS / (ANN_N_GAUSS + ANN_N_EVENTS) * ANN_SD ** 2
    # analytic large-sample limits under the Gaussian null
    lam_inf = 2.0 * (1.0 - stats.norm.cdf(1.0))
    m_exc = stats.norm.pdf(1.0) / (1.0 - stats.norm.cdf(1.0))      # E[Z | Z > 1]
    eta_inf = 1.0 / (GAUSS_SD * m_exc)
    ratio_inf = 1.0 + lam_inf * 2.0 * m_exc ** 2
    res = {
        "definition": THRESHOLD_DEF,
        "replications": reps,
        "designs": {
            "gauss": {"description": "i.i.d. Gaussian daily log returns, no jumps", "sigma_daily": GAUSS_SD,
                      "sigma_annual": GAUSS_SD * SQ252, "lam_true_per_day": 0.0, "true_var_daily": GAUSS_SD ** 2},
            "kou": {"description": "true Kou returns, intensity per trading day", **kt,
                    "lam_true_per_year": kt["lam_day"] * 252.0, "true_var_daily": float(kou_var_daily),
                    "true_total_vol_annual": float(math.sqrt(kou_var_daily * 252.0)),
                    "mean_up_jump": 1.0 / kt["eta1"], "mean_down_jump": 1.0 / kt["eta2"]},
            "announce": {"description": f"{ANN_N_GAUSS} Gaussian days (sd {GAUSS_SD}) plus {ANN_N_EVENTS} "
                                        f"announcement days with an added symmetric DE jump of sd {ANN_SD} "
                                        f"(eta = {ann_eta:.3f}); no Poisson jumps",
                         "n": ANN_N_GAUSS + ANN_N_EVENTS, "sigma_daily": GAUSS_SD, "ann_sd": ANN_SD,
                         "ann_eta": ann_eta, "lam_true_per_day": 0.0, "share_event_days": ANN_N_EVENTS / 80.0,
                         "true_var_daily": float(ann_var_daily)},
        },
        "gaussian_null_limits": {"lam_per_day": float(lam_inf), "lam_per_year": float(lam_inf * 252.0),
                                 "p": 0.5, "E_Z_given_Z_gt_1": float(m_exc), "eta": float(eta_inf),
                                 "eta_times_sigma_annual": float(eta_inf * GAUSS_SD * SQ252),
                                 "mean_flagged_size_over_sigma_d": float(m_exc),
                                 "var_ratio": float(ratio_inf), "vol_ratio": float(math.sqrt(ratio_inf)),
                                 "one_jump_every_days": float(1.0 / lam_inf)},
        "results": {"gauss": {}, "kou": {}, "announce": {}},
        "figure": {"n": FIG_N, "lam_true_per_day": FIG_LAMS, "lam_hat": {}, "var_ratio": {}, "eta1": {},
                   "eta2": {}, "sigma": {}},
    }
    log(f"  Gaussian-null limits: lam -> {lam_inf:.4f}/day, eta -> {eta_inf:.2f}, variance ratio -> {ratio_inf:.3f}")
    for n in TH_N:
        R = rng.standard_normal((reps, n)) * GAUSS_SD
        res["results"]["gauss"][str(n)] = _th_summary(threshold_estimator(R), GAUSS_SD ** 2)
        R = sim_kou(rng, reps, n, kt["sigma"], kt["lam_day"], kt["p"], kt["eta1"], kt["eta2"])
        res["results"]["kou"][str(n)] = _th_summary(threshold_estimator(R), kou_var_daily)
        for key in ("gauss", "kou"):
            d = res["results"][key][str(n)]
            log(f"  {key:8s} n={n:5d}: lam {d['lam']['mean']:.3f} [{d['lam']['p05']:.3f},{d['lam']['p95']:.3f}]"
                f"  eta1 {d['eta1']['mean']:.1f}  eta2 {d['eta2']['mean']:.1f}  sigma {d['sigma']['mean']:.3f}"
                f"  var ratio {d['var_ratio']['mean']:.3f}")
    # (iii) 72 Gaussian + 8 announcement days
    n = ANN_N_GAUSS + ANN_N_EVENTS
    R = rng.standard_normal((reps, n)) * GAUSS_SD
    up = rng.random((reps, ANN_N_EVENTS)) < 0.5
    Z = np.where(up, rng.exponential(1.0 / ann_eta, (reps, ANN_N_EVENTS)),
                 -rng.exponential(1.0 / ann_eta, (reps, ANN_N_EVENTS)))
    R[:, :ANN_N_EVENTS] += Z                                   # position is irrelevant to the estimator
    est = threshold_estimator(R)
    d = _th_summary(est, ann_var_daily)
    # how many of the flagged days are announcement days?
    sd = R.std(axis=1, ddof=0)
    flag = np.abs(R) > sd[:, None]
    d["share_flagged_that_are_events"] = float(np.mean(flag[:, :ANN_N_EVENTS].sum(1) / np.maximum(flag.sum(1), 1)))
    d["share_events_flagged"] = float(flag[:, :ANN_N_EVENTS].mean())
    d["share_gauss_days_flagged"] = float(flag[:, ANN_N_EVENTS:].mean())
    res["results"]["announce"][str(n)] = d
    log(f"  announce n={n}: lam {d['lam']['mean']:.3f} [{d['lam']['p05']:.3f},{d['lam']['p95']:.3f}]  eta1 "
        f"{d['eta1']['mean']:.1f}  eta2 {d['eta2']['mean']:.1f}  sigma {d['sigma']['mean']:.3f}  var ratio "
        f"{d['var_ratio']['mean']:.3f}; events among flagged {d['share_flagged_that_are_events']:.2f}")
    # figure data: lam_hat against the true intensity
    for n in FIG_N:
        for key in ("lam_hat", "var_ratio", "eta1", "eta2", "sigma"):
            res["figure"][key][str(n)] = []
        for tl in FIG_LAMS:
            R = sim_kou(rng, reps, n, kt["sigma"], tl, kt["p"], kt["eta1"], kt["eta2"])
            est = threshold_estimator(R)
            tv = kt["sigma"] ** 2 * DT + tl * de_second_moment(kt["p"], kt["eta1"], kt["eta2"])
            res["figure"]["lam_hat"][str(n)].append(summ(est["lam"]))
            res["figure"]["var_ratio"][str(n)].append(summ(est["var_model_daily"] / tv))
            res["figure"]["eta1"][str(n)].append(summ(est["eta1"]))
            res["figure"]["eta2"][str(n)].append(summ(est["eta2"]))
            res["figure"]["sigma"][str(n)].append(summ(est["sigma"]))
        s = ", ".join(f"{tl:g}->{d['mean']:.3f}" for tl, d in zip(FIG_LAMS, res["figure"]["lam_hat"][str(n)]))
        log(f"  figure n={n}: true lam -> mean lam_hat: {s}")
    return res


# ----------------------------------------------------------------------------------------------------------------
# (b) Characteristic-function MLE of the Kou daily-return density
# ----------------------------------------------------------------------------------------------------------------
NFFT, DU = 2 ** 14, 1.0
_KK = np.arange(NFFT)
_U = _KK * DU
_SW = (-1.0) ** _KK
_SW[0] *= 0.5
_DR = 2.0 * math.pi / (NFFT * DU)
_RGRID = -math.pi / DU + _KK * _DR
SIG_LO, SIG_HI, LAM_HI, ETA_HI, MU_HI = 0.02, 5.0, 2520.0, 5000.0, 0.05
MLE_DEF = ("parameters theta = (log sigma, log lambda, logit p, log(eta1 - 1), log eta2, mu_d) with lambda per "
           "year and mu_d the free daily drift of the log return; the density of the daily log return is the FFT "
           f"inversion of the Kou characteristic function (kousej.model.Kou.cf_logreturn at T = 1/252, drift "
           f"replaced by mu_d) on the fixed grid of {NFFT} points, du = {DU:g}, dr = {_DR:.3e}, r in "
           f"[-pi, pi), with the log density interpolated linearly at the observations; the negative "
           "log-likelihood is minimized by adaptive Nelder-Mead followed by BFGS from four starts (the threshold "
           "estimator; few large jumps; moderate jumps; many small jumps) and the best end point is kept; the "
           f"search is confined to sigma in [{SIG_LO}, {SIG_HI}], lambda <= {LAM_HI:g}/year, eta <= {ETA_HI:g}, "
           f"|mu_d| <= {MU_HI}; asymptotic standard errors are the square roots of the diagonal of the inverse "
           "numerical Hessian of the negative log-likelihood in the natural parameters.")


def kou_logpdf_grid(sigma, lam, p, eta1, eta2, mu_d) -> np.ndarray:
    """log density of the daily log return on ``_RGRID`` (``lam`` per year, ``mu_d`` the daily drift)."""
    m = Kou(sigma=float(sigma), r=0.0, q=0.0, lam=float(lam), p=float(p), eta1=float(eta1), eta2=float(eta2))
    phi = m.cf_logreturn(_U, DT) * np.exp(1j * _U * (mu_d - m.drift_x * DT))
    f = (DU / math.pi) * np.real(fft(_SW * phi))
    return np.log(np.maximum(f, 1e-300))


def to_nat(th) -> np.ndarray:
    ls, ll, lp, le1, le2, mu = th
    with np.errstate(over="ignore"):
        return np.array([math.exp(ls), math.exp(ll), float(expit(lp)), 1.0 + math.exp(le1), math.exp(le2), mu])


def from_nat(x) -> np.ndarray:
    s, l, p, e1, e2, mu = x
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return np.array([math.log(max(s, 1e-6)), math.log(max(l, 1e-8)), math.log(p / (1.0 - p)),
                     math.log(max(e1 - 1.0, 1e-6)), math.log(max(e2, 1e-6)), mu])


_BTOL = 1.0 + 1e-9      # relative tolerance on the upper bounds (exp(log(b)) may exceed b by one ulp)
PENALTY = 1e12


def _inside(x) -> bool:
    return (np.all(np.isfinite(x)) and SIG_LO <= x[0] <= SIG_HI * _BTOL and x[1] <= LAM_HI * _BTOL
            and x[3] <= ETA_HI * _BTOL and x[4] <= ETA_HI * _BTOL and abs(x[5]) <= MU_HI * _BTOL)


def nll_theta(th, r) -> float:
    x = to_nat(th)
    if not _inside(x):
        return PENALTY
    logf = kou_logpdf_grid(*x)
    return float(-np.sum(np.interp(r, _RGRID, logf)))


def nll_nat(x, r) -> float:
    if not _inside(x) or x[0] <= 0 or x[1] < 0 or not (0 < x[2] < 1) or x[3] <= 1 or x[4] <= 0:
        return PENALTY
    logf = kou_logpdf_grid(*x)
    return float(-np.sum(np.interp(r, _RGRID, logf)))


def num_hessian(fun, x, rel=1e-3, absmin=1e-5) -> np.ndarray:
    """Central-difference Hessian; all-NaN if any stencil point leaves the admissible region (the estimate sits
    on a bound, where the Hessian of the unconstrained likelihood is not defined)."""
    k = len(x)
    H = np.zeros((k, k))
    h = np.maximum(np.abs(x) * rel, absmin)
    f0 = fun(x)
    vals = [f0]

    def f(z):
        v = fun(z)
        vals.append(v)
        return v

    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (
                4 * h[i] * h[j])
    if max(vals) >= 0.5 * PENALTY:
        return np.full((k, k), np.nan)
    return H


def mle_starts(r: np.ndarray) -> List[np.ndarray]:
    sd, mean = float(r.std()), float(r.mean())
    th = threshold_estimator(r[None, :])
    s_th = [float(th["sigma"][0]), float(th["lam"][0]) * 252.0, float(np.nan_to_num(th["p"][0], nan=0.5)),
            float(np.nan_to_num(th["eta1"][0], nan=30.0)), float(np.nan_to_num(th["eta2"][0], nan=30.0)), mean]
    starts = [s_th,
              [0.9 * sd * SQ252, 5.0, 0.5, 15.0, 15.0, mean],
              [0.7 * sd * SQ252, 50.0, 0.5, 30.0, 30.0, mean],
              [0.5 * sd * SQ252, 500.0, 0.5, 80.0, 80.0, mean]]
    out = []
    for s in starts:
        s = list(s)
        s[0] = min(max(s[0], 0.03), 4.0)
        s[1] = min(max(s[1], 0.5), LAM_HI * 0.9)
        s[3] = min(max(s[3], 1.5), ETA_HI * 0.5)
        s[4] = min(max(s[4], 0.5), ETA_HI * 0.5)
        s[5] = min(max(s[5], -MU_HI * 0.5), MU_HI * 0.5)
        out.append(np.array(s))
    return out


def fit_kou_mle(r: np.ndarray, starts: Sequence[np.ndarray], nm_maxiter: int = 3000, hessian: bool = True) -> dict:
    best, best_idx, per_start = None, -1, []
    for k, s in enumerate(starts):
        th0 = from_nat(s)
        res = minimize(nll_theta, th0, args=(r,), method="Nelder-Mead",
                       options=dict(maxiter=nm_maxiter, maxfev=2 * nm_maxiter, xatol=1e-6, fatol=1e-8,
                                    adaptive=True))
        res2 = minimize(nll_theta, res.x, args=(r,), method="BFGS", options=dict(maxiter=300, gtol=1e-6))
        cand = res2 if res2.fun <= res.fun else res
        per_start.append(dict(nll=float(cand.fun), nfev=int(res.nfev + res2.nfev), nm_nll=float(res.fun),
                              bfgs_gain=float(res.fun - res2.fun)))
        if best is None or cand.fun < best.fun:
            best, best_idx = cand, k
    x = to_nat(best.x)
    se = np.full(6, np.nan)
    hess_ok = False
    if hessian:
        try:
            H = num_hessian(lambda z: nll_nat(z, r), x)
            if np.all(np.isfinite(H)):
                cov = np.linalg.inv(H)
                d = np.diag(cov)
                if np.all(np.isfinite(d)) and np.all(d > 0):
                    se = np.sqrt(d)
                    hess_ok = True
        except np.linalg.LinAlgError:
            pass
    at_bound = dict(sigma_lo=bool(x[0] <= SIG_LO * 1.01), lam_hi=bool(x[1] >= LAM_HI * 0.99),
                    eta1_hi=bool(x[3] >= ETA_HI * 0.99), eta2_hi=bool(x[4] >= ETA_HI * 0.99))
    nlls = np.array([d["nll"] for d in per_start])
    return dict(est=x, se=se, nll=float(best.fun), start_idx=best_idx, per_start=per_start, hess_ok=hess_ok,
                at_bound=at_bound, nll_spread=float(nlls.max() - nlls.min()),
                n_starts_within_1=int(np.sum(nlls - nlls.min() <= 1.0)))


def _mle_task(task: dict) -> dict:
    kind, n, seed = task["kind"], task["n"], task["seed"]
    rng = np.random.default_rng(seed)
    kt = KOU_TRUTH
    if kind == "kou":
        r = sim_kou(rng, 1, n, kt["sigma"], kt["lam_day"], kt["p"], kt["eta1"], kt["eta2"])[0]
    else:
        r = rng.standard_normal(n) * GAUSS_SD
    t0 = time.perf_counter()
    out = dict(kind=kind, n=n, seed=int(seed))
    if task.get("profile"):
        # profile likelihood over lambda (fixed), other five parameters free; two starts
        prof = []
        for lam_fix in PROFILE_LAMS:
            def nll_fixed(th5, r=r, lam_fix=lam_fix):
                th = np.insert(th5, 1, math.log(lam_fix))
                return nll_theta(th, r)
            best = None
            sd, mean = float(r.std()), float(r.mean())
            eta_guess = math.sqrt(2.0 * lam_fix * DT / max(sd ** 2 * 0.5, 1e-10))   # half the variance in jumps
            eta_guess = min(max(eta_guess, 2.0), ETA_HI * 0.5)
            for s in ([0.9 * sd * SQ252, lam_fix, 0.5, 20.0, 20.0, mean],
                      [0.7 * sd * SQ252, lam_fix, 0.5, eta_guess, eta_guess, mean]):
                th0 = np.delete(from_nat(s), 1)
                res = minimize(nll_fixed, th0, method="Nelder-Mead",
                               options=dict(maxiter=2500, maxfev=5000, xatol=1e-6, fatol=1e-8, adaptive=True))
                res2 = minimize(nll_fixed, res.x, method="BFGS", options=dict(maxiter=200, gtol=1e-6))
                cand = res2 if res2.fun <= res.fun else res
                if best is None or cand.fun < best.fun:
                    best = cand
            x5 = to_nat(np.insert(best.x, 1, math.log(lam_fix)))
            prof.append(dict(lam=lam_fix, nll=float(best.fun), sigma=float(x5[0]), p=float(x5[2]),
                             eta1=float(x5[3]), eta2=float(x5[4])))
        s2 = float(r.var())
        out.update(profile=prof, nll_gauss=0.5 * n * (math.log(2 * math.pi * s2) + 1.0),
                   runtime=time.perf_counter() - t0)
        return out
    fit = fit_kou_mle(r, mle_starts(r), nm_maxiter=int(task.get("nm_maxiter", 3000)))
    s2 = float(r.var())
    out.update(est=fit["est"].tolist(), se=fit["se"].tolist(), nll=fit["nll"], start_idx=fit["start_idx"],
               per_start=fit["per_start"], hess_ok=fit["hess_ok"], at_bound=fit["at_bound"],
               nll_spread=fit["nll_spread"], n_starts_within_1=fit["n_starts_within_1"],
               nll_gauss=0.5 * n * (math.log(2 * math.pi * s2) + 1.0), sample_sd_annual=math.sqrt(s2) * SQ252,
               runtime=time.perf_counter() - t0)
    return out


def _density_checks() -> dict:
    """Self-checks of the FFT density: unit mass, Gaussian limit, and agreement with direct quadrature."""
    kt = KOU_TRUTH
    out = {}
    lf0 = kou_logpdf_grid(GAUSS_SD * SQ252, 0.0, 0.5, 20.0, 20.0, 0.0)
    f0 = np.exp(lf0)
    out["gauss_mass"] = float(np.sum(f0) * _DR)
    out["gauss_max_abs_err"] = float(np.max(np.abs(f0 - stats.norm.pdf(_RGRID, 0.0, GAUSS_SD))))
    out["gauss_max_abs_logerr_core"] = float(np.max(np.abs(lf0 - stats.norm.logpdf(_RGRID, 0.0, GAUSS_SD))[
        np.abs(_RGRID) < 6 * GAUSS_SD]))
    lf1 = kou_logpdf_grid(kt["sigma"], kt["lam_day"] * 252.0, kt["p"], kt["eta1"], kt["eta2"], 0.0)
    f1 = np.exp(lf1)
    out["kou_mass"] = float(np.sum(f1) * _DR)
    m = Kou(sigma=kt["sigma"], r=0.0, q=0.0, lam=kt["lam_day"] * 252.0, p=kt["p"], eta1=kt["eta1"],
            eta2=kt["eta2"])
    # direct quadrature of the inversion integral at a few points (independent of the FFT bookkeeping)
    from kousej.cos import density_from_cf
    pts = np.array([-0.15, -0.05, -0.01, 0.0, 0.01, 0.05, 0.15])
    cf = lambda u: m.cf_logreturn(u, DT) * np.exp(-1j * u * m.drift_x * DT)  # noqa: E731
    f_direct = density_from_cf(cf, pts, umax=16000.0, du=0.5)
    f_fft = np.exp(np.interp(pts, _RGRID, lf1))
    out["kou_direct_vs_fft_max_rel_err"] = float(np.max(np.abs(f_fft / f_direct - 1.0)))
    out["kou_points"] = pts.tolist()
    out["kou_density_fft"] = f_fft.tolist()
    out["kou_density_direct"] = f_direct.tolist()
    # interpolation error of the log density at midpoints of the grid (Gaussian case, core)
    mid = _RGRID[:-1] + 0.5 * _DR
    core = np.abs(mid) < 4 * GAUSS_SD
    out["gauss_interp_max_abs_logerr_core"] = float(np.max(np.abs(np.interp(mid[core], _RGRID, lf0)
                                                                  - stats.norm.logpdf(mid[core], 0.0, GAUSS_SD))))
    return out


def _task_key(t: dict) -> str:
    return f"{t['kind']}|{t['n']}|{t['seed']}|{int(bool(t.get('profile')))}|{t['nm_maxiter']}"


def _design_hash(nm_maxiter: int) -> str:
    """Hash of every setting that changes a fit; a new design starts a new chunk file."""
    spec = json.dumps(dict(nfft=NFFT, du=DU, bounds=[SIG_LO, SIG_HI, LAM_HI, ETA_HI, MU_HI], truth=KOU_TRUTH,
                           gauss_sd=GAUSS_SD, profile_lams=PROFILE_LAMS, seed=SEED, nm=nm_maxiter, rev=2),
                      sort_keys=True)
    return hashlib.sha256(spec.encode()).hexdigest()[:12]


def _load_chunks(path: Path) -> Dict[str, dict]:
    done: Dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue                       # a line cut by an interrupted write is simply redone
            done[rec["key"]] = rec["result"]
    return done


def run_mle(reps_scale: float, workers: int, log: Log, nm_maxiter: int = 3000,
            deadline: Optional[float] = None) -> Optional[dict]:
    """Study (b).  Returns None (and leaves the finished fits in the chunk file) when ``deadline``
    (a ``time.perf_counter`` value) is reached before every fit is done."""
    log.section("(b) characteristic-function MLE of the Kou density")
    kt = KOU_TRUTH
    truth = dict(sigma=kt["sigma"], lam=kt["lam_day"] * 252.0, p=kt["p"], eta1=kt["eta1"], eta2=kt["eta2"],
                 mu_d=-kt["lam_day"] * (kt["p"] / kt["eta1"] - (1 - kt["p"]) / kt["eta2"]))
    names = ["sigma", "lam", "p", "eta1", "eta2", "mu_d"]
    checks = _density_checks()
    log("  density self-checks: " + ", ".join(f"{k}={v:.3e}" for k, v in checks.items()
                                                 if isinstance(v, float)))
    ss = np.random.SeedSequence(SEED + 1)
    tasks = []
    for n in MLE_N:
        reps = max(2, int(round(MLE_REPS[n] * reps_scale)))
        for child in ss.spawn(reps):
            tasks.append(dict(kind="kou", n=n, seed=int(child.generate_state(1)[0])))
    for n in RIDGE_N:
        reps = max(2, int(round(RIDGE_REPS[n] * reps_scale)))
        for child in ss.spawn(reps):
            tasks.append(dict(kind="gauss", n=n, seed=int(child.generate_state(1)[0])))
    nprof = max(1, int(round(PROFILE_SAMPLES * reps_scale)))
    for child in ss.spawn(nprof):
        tasks.append(dict(kind="gauss", n=2520, seed=int(child.generate_state(1)[0]), profile=True))
    for t in tasks:
        t["nm_maxiter"] = nm_maxiter
    # longest tasks first for load balance
    tasks.sort(key=lambda t: (-int(bool(t.get("profile"))), -t["n"], t["kind"]))
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    dh = _design_hash(nm_maxiter)
    chunk_path = CHUNK_DIR / f"mle_{dh}.jsonl"
    done = _load_chunks(chunk_path)
    todo = [t for t in tasks if _task_key(t) not in done]
    log(f"  {len(tasks)} fits in the design (hash {dh}); {len(tasks) - len(todo)} already in "
        f"{chunk_path.relative_to(vc.PAPER).as_posix()}; {len(todo)} to run on {workers} workers "
        f"(NM maxiter {nm_maxiter}) ...")
    t0 = time.perf_counter()
    fh = chunk_path.open("a", encoding="utf-8")

    def record(t: dict, res: dict) -> None:
        done[_task_key(t)] = res
        fh.write(json.dumps({"key": _task_key(t), "result": vc._jsonable(res)}) + "\n")
        fh.flush()

    n_new = 0
    stopped = False
    try:
        if workers > 1 and len(todo) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                it = iter(todo)
                running = {}
                for _ in range(2 * workers):
                    t = next(it, None)
                    if t is None:
                        break
                    running[ex.submit(_mle_task, t)] = t
                while running:
                    fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
                    for fu in fin:
                        t = running.pop(fu)
                        record(t, fu.result())
                        n_new += 1
                        if n_new % 25 == 0:
                            log(f"    {n_new}/{len(todo)} new fits done, {time.perf_counter() - t0:.0f} s")
                    if deadline is not None and time.perf_counter() > deadline:
                        stopped = True
                        continue                       # let the running fits finish, submit nothing new
                    for _ in range(len(fin)):
                        t = next(it, None)
                        if t is None:
                            break
                        running[ex.submit(_mle_task, t)] = t
        else:
            for t in todo:
                if deadline is not None and time.perf_counter() > deadline:
                    stopped = True
                    break
                record(t, _mle_task(t))
                n_new += 1
                if n_new % 10 == 0:
                    log(f"    {n_new}/{len(todo)} new fits done, {time.perf_counter() - t0:.0f} s")
    finally:
        fh.close()
    elapsed = time.perf_counter() - t0
    missing = [t for t in tasks if _task_key(t) not in done]
    if stopped or missing:
        log(f"  MLE study incomplete after {elapsed:.0f} s: {len(tasks) - len(missing)}/{len(tasks)} fits done; "
            f"re-invoke to continue")
        return None
    log(f"  MLE study complete ({n_new} new fits in {elapsed:.0f} s)")
    def _norm(r: dict) -> dict:
        r = dict(r)
        for k in ("est", "se"):
            if k in r:
                r[k] = [np.nan if v is None else float(v) for v in r[k]]
        if "profile" in r:
            r["profile"] = [{kk: (np.nan if vv is None else vv) for kk, vv in q.items()} for q in r["profile"]]
        return r

    results = [_norm(done[_task_key(t)]) for t in tasks]
    runtimes = [r.get("runtime", float("nan")) for r in results]
    elapsed = float(np.nansum(runtimes)) / max(workers, 1)

    out = {"definition": MLE_DEF, "truth": truth, "truth_lam_per_day": kt["lam_day"], "parameter_names": names,
           "density_checks": checks, "nfft": NFFT, "du": DU, "dr": _DR, "fit_cpu_s_total": float(np.nansum(runtimes)),
           "approx_wall_s_on_workers": elapsed, "workers": workers, "nm_maxiter": nm_maxiter,
           "kou": {}, "ridge": {}, "profile": {}}
    for n in MLE_N:
        rs = [r for r in results if r["kind"] == "kou" and r["n"] == n and not r.get("profile")]
        E = np.array([r["est"] for r in rs])
        S = np.array([r["se"] for r in rs])
        d = {"replications": len(rs), "params": {}}
        for j, nm in enumerate(names):
            tv = truth[nm]
            se = S[:, j]
            se = se[np.isfinite(se)]
            med_se = float(np.median(se)) if se.size else None
            d["params"][nm] = dict(truth=tv, **summ(E[:, j]), median_se=med_se,
                                   median_se_over_truth=(med_se / abs(tv) if (med_se is not None and tv) else None),
                                   mc_sd_over_truth=(float(np.std(E[:, j], ddof=1)) / abs(tv) if tv else None),
                                   share_within_50pct=float(np.mean(np.abs(E[:, j] / tv - 1) < 0.5)) if tv else None)
        # derived quantities
        jv = E[:, 1] * de_second_moment(E[:, 2], E[:, 3], E[:, 4])          # annual jump variance
        tot = E[:, 0] ** 2 + jv
        tv_jv = truth["lam"] * de_second_moment(truth["p"], truth["eta1"], truth["eta2"])
        d["derived"] = {
            "jump_var_share": dict(truth=float(tv_jv / (truth["sigma"] ** 2 + tv_jv)), **summ(jv / tot)),
            "total_vol_annual": dict(truth=float(math.sqrt(truth["sigma"] ** 2 + tv_jv)), **summ(np.sqrt(tot))),
            "mean_abs_jump": dict(truth=float(truth["p"] / truth["eta1"] + (1 - truth["p"]) / truth["eta2"]),
                                  **summ(E[:, 2] / E[:, 3] + (1 - E[:, 2]) / E[:, 4])),
            "lam_per_day": dict(truth=kt["lam_day"], **summ(E[:, 1] / 252.0)),
        }
        d["diagnostics"] = {
            "share_hessian_ok": float(np.mean([r["hess_ok"] for r in rs])),
            "start_wins": {str(k): int(sum(r["start_idx"] == k for r in rs)) for k in range(4)},
            "nll_spread_across_starts": summ([r["nll_spread"] for r in rs]),
            "share_all_starts_within_1_loglik": float(np.mean([r["n_starts_within_1"] == 4 for r in rs])),
            "share_at_lam_bound": float(np.mean([r["at_bound"]["lam_hi"] for r in rs])),
            "share_at_eta_bound": float(np.mean([r["at_bound"]["eta1_hi"] or r["at_bound"]["eta2_hi"] for r in rs])),
            "share_at_sigma_lower_bound": float(np.mean([r["at_bound"]["sigma_lo"] for r in rs])),
            "share_any_bound": float(np.mean([any(r["at_bound"].values()) for r in rs])),
            "n_hessian_not_invertible": int(sum(not r["hess_ok"] for r in rs)),
            "n_hessian_not_invertible_on_bound": int(sum((not r["hess_ok"]) and any(r["at_bound"].values())
                                                         for r in rs)),
            "n_hessian_not_invertible_sigma_bound": int(sum((not r["hess_ok"]) and r["at_bound"]["sigma_lo"]
                                                            for r in rs)),
            "lr_vs_gaussian": summ([2.0 * (r["nll_gauss"] - r["nll"]) for r in rs]),
            "runtime_per_fit_s": summ([r["runtime"] for r in rs]),
        }
        out["kou"][str(n)] = d
        log(f"  Kou truth, n={n} ({len(rs)} reps): " + "; ".join(
            f"{nm} med {d['params'][nm]['p50']:.4g} [{d['params'][nm]['p05']:.3g},{d['params'][nm]['p95']:.3g}]"
            f" SE/t {d['params'][nm]['median_se_over_truth'] if d['params'][nm]['median_se_over_truth'] is None else round(d['params'][nm]['median_se_over_truth'], 3)}"
            for nm in names[:5]))
        log(f"      jump variance share med {d['derived']['jump_var_share']['p50']:.3f} (truth "
            f"{d['derived']['jump_var_share']['truth']:.3f}); Hessian ok {d['diagnostics']['share_hessian_ok']:.2f};"
            f" start wins {d['diagnostics']['start_wins']}; at lam bound {d['diagnostics']['share_at_lam_bound']:.2f}")
    for n in RIDGE_N:
        rs = [r for r in results if r["kind"] == "gauss" and r["n"] == n and not r.get("profile")]
        E = np.array([r["est"] for r in rs])
        jv = E[:, 1] * de_second_moment(E[:, 2], E[:, 3], E[:, 4])
        tot = E[:, 0] ** 2 + jv
        lr = np.array([2.0 * (r["nll_gauss"] - r["nll"]) for r in rs])
        d = {"replications": len(rs), "sigma_true": GAUSS_SD * SQ252,
             "lam": summ(E[:, 1]), "lam_per_day": summ(E[:, 1] / 252.0), "sigma": summ(E[:, 0]),
             "eta1": summ(E[:, 3]), "eta2": summ(E[:, 4]), "p": summ(E[:, 2]),
             "jump_var_share": summ(jv / tot), "total_vol_over_true": summ(np.sqrt(tot) / (GAUSS_SD * SQ252)),
             "lr_vs_gaussian": summ(lr), "share_lr_lt_2": float(np.mean(lr < 2.0)),
             "share_lr_negative": float(np.mean(lr < -1e-6)),
             "share_at_lam_bound": float(np.mean([r["at_bound"]["lam_hi"] for r in rs])),
             "share_at_eta_bound": float(np.mean([r["at_bound"]["eta1_hi"] or r["at_bound"]["eta2_hi"] for r in rs])),
             "share_lam_gt_252": float(np.mean(E[:, 1] > 252.0)), "share_lam_lt_1": float(np.mean(E[:, 1] < 1.0)),
             "share_jump_var_share_gt_half": float(np.mean(jv / tot > 0.5)),
             "share_hessian_ok": float(np.mean([r["hess_ok"] for r in rs])),
             "nll_spread_across_starts": summ([r["nll_spread"] for r in rs]),
             "mean_abs_jump": summ(E[:, 2] / E[:, 3] + (1 - E[:, 2]) / E[:, 4]),
             "threshold_on_same_design": None}
        out["ridge"][str(n)] = d
        log(f"  jump-free, n={n} ({len(rs)} reps): lam med {d['lam']['p50']:.3g} [{d['lam']['p05']:.3g},"
            f"{d['lam']['p95']:.3g}]/yr; jump var share med {d['jump_var_share']['p50']:.3f} "
            f"[{d['jump_var_share']['p05']:.3f},{d['jump_var_share']['p95']:.3f}]; LR med {d['lr_vs_gaussian']['p50']:.2f}"
            f" (<2: {d['share_lr_lt_2']:.2f}); at lam bound {d['share_at_lam_bound']:.2f}; total vol/true "
            f"{d['total_vol_over_true']['p50']:.4f}")
    prs = [r for r in results if r.get("profile")]
    if prs:
        P = np.array([[q["nll"] for q in r["profile"]] for r in prs])      # samples x lams
        G = np.array([r["nll_gauss"] for r in prs])
        dev = P - G[:, None]                                                # NLL(lam) - NLL_gauss
        dev_min = P - P.min(axis=1, keepdims=True)                          # above the profile minimum
        out["profile"] = {"samples": len(prs), "n": 2520, "lams_per_year": PROFILE_LAMS,
                          "nll_minus_gauss_median": np.median(dev, axis=0).tolist(),
                          "nll_minus_gauss_p05": np.percentile(dev, 5, axis=0).tolist(),
                          "nll_minus_gauss_p95": np.percentile(dev, 95, axis=0).tolist(),
                          "nll_above_profile_min_median": np.median(dev_min, axis=0).tolist(),
                          "nll_above_profile_min_max": dev_min.max(axis=0).tolist(),
                          "sigma_median": np.median([[q["sigma"] for q in r["profile"]] for r in prs], axis=0).tolist(),
                          "eta1_median": np.median([[q["eta1"] for q in r["profile"]] for r in prs], axis=0).tolist(),
                          "range_of_profile_median": float(np.median(dev_min.max(axis=1)))}
        log("  profile (jump-free, n=2520): NLL(lam) - NLL_gauss, median over samples: " +
            ", ".join(f"{l:g}:{v:+.2f}" for l, v in zip(PROFILE_LAMS, out["profile"]["nll_minus_gauss_median"])))
    out["raw"] = [{k: v for k, v in r.items() if k != "per_start"} for r in results]
    return out


# ----------------------------------------------------------------------------------------------------------------
# (c) Double-exponential announcement law
# ----------------------------------------------------------------------------------------------------------------
DELAW_DEF = ("closed-form MLE from n announcement log returns z_1..z_n: p_hat = n+/n, eta1_hat = n+/sum(z_i; z_i > 0), "
             "eta2_hat = n-/sum(|z_i|; z_i < 0); bias-corrected variant eta_tilde = (n+- 1)/sum(z+) (exactly "
             "unbiased for n+ >= 2); asymptotic (Wald) standard errors eta_hat/sqrt(n+-), p_hat: sqrt(p(1-p)/n); "
             "exact 90% intervals from eta1 sum(z+) ~ Gamma(n+, 1) (and Clopper-Pearson for p); sd(Z) and E|Z| "
             "implied by the fitted law; sigma_J^2 = mean(z^2) is the DJ-hist estimator of the announcement "
             "variance; contamination: observed x_i = z_i + N(0, k sigma_d^2) with k = 2 trading days and "
             "sigma_d = 2%/day; corrected estimator: eta_tilde_j = eta_hat_j sqrt(m2/(m2 - k sigma_d^2)) with "
             "m2 = mean(x^2), and sigma_J^2 corrected = m2 - k sigma_d^2; AIC = 2k - 2 loglik with k = 3 (DE), "
             "2 (Gaussian), 2 (Student-t with 4 degrees of freedom, location and scale by EM); the rates have "
             "no finite unconditional mean or variance, so their bias is the bias of the mean given n+- >= 2 and "
             "their sd and RMSE are taken given n+- >= 3, with medians over all defined cases (moments_note).")


def de_closed_form(X: np.ndarray) -> Dict[str, np.ndarray]:
    n = X.shape[1]
    pos = X > 0
    npos = pos.sum(1)
    nneg = n - npos
    spos = np.where(pos, X, 0.0).sum(1)
    sneg = np.where(~pos, -X, 0.0).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = npos / n
        eta1 = np.where(npos > 0, npos / spos, np.nan)
        eta2 = np.where(nneg > 0, nneg / sneg, np.nan)
        eta1_u = np.where(npos > 1, (npos - 1) / spos, np.nan)
        eta2_u = np.where(nneg > 1, (nneg - 1) / sneg, np.nan)
        # log-likelihood at the MLE (0 log 0 = 0)
        ll = (np.where(npos > 0, npos * np.log(np.where(npos > 0, p * eta1, 1.0)) - npos, 0.0)
              + np.where(nneg > 0, nneg * np.log(np.where(nneg > 0, (1 - p) * eta2, 1.0)) - nneg, 0.0))
    return dict(p=p, eta1=eta1, eta2=eta2, eta1_u=eta1_u, eta2_u=eta2_u, npos=npos, nneg=nneg, spos=spos, sneg=sneg,
                loglik=ll)


def gaussian_loglik(X: np.ndarray) -> np.ndarray:
    n = X.shape[1]
    s2 = X.var(axis=1)
    return -0.5 * n * (np.log(2 * math.pi * s2) + 1.0)


def student_t4_loglik(X: np.ndarray, nu: float = 4.0, iters: int = 300) -> np.ndarray:
    """Location-scale Student-t with fixed ``nu`` by EM (vectorized over rows); returns the maximized log-lik."""
    n = X.shape[1]
    mu = np.median(X, axis=1, keepdims=True)
    s2 = np.maximum(X.var(axis=1, keepdims=True), 1e-12)
    for _ in range(iters):
        w = (nu + 1.0) / (nu + (X - mu) ** 2 / s2)
        mu = (w * X).sum(1, keepdims=True) / w.sum(1, keepdims=True)
        s2 = np.maximum((w * (X - mu) ** 2).sum(1, keepdims=True) / n, 1e-14)
    z2 = (X - mu) ** 2 / s2
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(nu * math.pi) - 0.5 * np.log(s2)
          - (nu + 1) / 2 * np.log1p(z2 / nu))
    return ll.sum(1)


RATE_MOMENTS_NOTE = (
    "eta_hat = n+/S+ with S+ | n+ ~ Gamma(n+, eta1) on clean data: E[eta_hat | n+ = 1] is infinite and "
    "Var(eta_hat | n+) is infinite for n+ <= 2, and the same holds for the bias-corrected rate (n+ - 1)/S+ (undefined "
    "at n+ = 1, infinite variance at n+ = 2) and for the contaminated rates (the density of a sum of n+ positive "
    "observed moves is positive near zero).  Since P(n+ <= 2) > 0 at every finite n, the unconditional mean and "
    "variance of every rate estimator do not exist, and Monte Carlo means and standard deviations over all samples do "
    "not converge (they change from seed to seed).  Rates are therefore summarized by: the relative bias of the mean "
    "conditional on n+- >= 2 ('rel_bias_given_k2'); the standard deviation and RMSE relative to the truth "
    "conditional on n+- >= 3 ('sd_over_truth_given_k3', 'rmse_over_truth_given_k3'); and the median relative bias "
    "over every sample where the rate is defined ('rel_bias_median').  For clean data the conditional moments are "
    "also computed exactly from n+- ~ Binomial(n, p) and the gamma law of the sums ('exact').  Conditions on n+ "
    "apply to eta1 and conditions on n- to eta2.")


def rate_stats(eh: np.ndarray, k: np.ndarray, tv: float) -> dict:
    """Summary of a rate estimator whose unconditional mean and variance are infinite (see RATE_MOMENTS_NOTE):
    quantiles over the defined cases, median relative bias, relative bias of the mean given k >= 2, and sd / RMSE
    relative to the truth given k >= 3 (k = number of observations on the rate's side)."""
    r = np.asarray(eh, float) / tv
    k = np.asarray(k)
    ok = np.isfinite(r)
    v2, v3 = r[ok & (k >= 2)], r[ok & (k >= 3)]
    q = np.asarray(eh, float)[ok]
    return dict(truth=tv, n_defined=int(ok.sum()), share_defined=float(ok.mean()),
                p05=float(np.percentile(q, 5)) if q.size else None, p50=float(np.median(q)) if q.size else None,
                p95=float(np.percentile(q, 95)) if q.size else None,
                rel_bias_median=float(np.median(r[ok]) - 1.0) if ok.any() else None,
                rel_bias_given_k2=float(v2.mean() - 1.0) if v2.size else None,
                rel_bias_given_k3=float(v3.mean() - 1.0) if v3.size else None,
                sd_over_truth_given_k3=float(v3.std(ddof=1)) if v3.size > 1 else None,
                rmse_over_truth_given_k3=float(np.sqrt(np.mean((v3 - 1.0) ** 2))) if v3.size else None,
                share_k_ge_2=float(np.mean(k >= 2)), share_k_ge_3=float(np.mean(k >= 3)))


def exact_rate_moments(n: int, q: float, corrected: bool = False) -> dict:
    """Exact conditional moments of eta_hat / eta for clean data: k ~ Binomial(n, q) observations on the rate's
    side, S | k ~ Gamma(k, eta), eta_hat = k / S (``corrected``: (k - 1) / S).  E[k/S | k] = eta k/(k-1) (k >= 2),
    E[(k/S)^2 | k] = eta^2 k^2/((k-1)(k-2)) (k >= 3); corrected: 1 and (k-1)/(k-2)."""
    k = np.arange(n + 1, dtype=float)
    P = stats.binom.pmf(k, n, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = np.where(k >= 2, np.ones_like(k) if corrected else k / (k - 1.0), np.nan)
        m2 = np.where(k >= 3, (k - 1.0) / (k - 2.0) if corrected else k ** 2 / ((k - 1.0) * (k - 2.0)), np.nan)
    a2, a3 = k >= 2, k >= 3
    e1_2 = float(np.sum(P[a2] * m1[a2]) / P[a2].sum())
    e1_3 = float(np.sum(P[a3] * m1[a3]) / P[a3].sum())
    e2_3 = float(np.sum(P[a3] * m2[a3]) / P[a3].sum())
    return dict(rel_bias_given_k2=e1_2 - 1.0, rel_bias_given_k3=e1_3 - 1.0,
                sd_over_truth_given_k3=math.sqrt(max(e2_3 - e1_3 ** 2, 0.0)),
                rmse_over_truth_given_k3=math.sqrt(max(e2_3 - 2.0 * e1_3 + 1.0, 0.0)),
                P_k_le_1=float(P[:2].sum()), P_k_le_2=float(P[:3].sum()))


def _coverage_block(est: dict, truth: dict, n: int, clean: bool = True) -> dict:
    """Bias and coverage statistics of the closed-form DE estimator (rate moments conditional, RATE_MOMENTS_NOTE)."""
    z90 = stats.norm.ppf(0.95)
    out = {}
    for side, nm in (("npos", "eta1"), ("nneg", "eta2")):
        eh, eu, k, s = est[nm], est[nm + "_u"], est[side], est["spos" if side == "npos" else "sneg"]
        tv = truth[nm]
        q_side = truth["p"] if side == "npos" else 1.0 - truth["p"]
        ok = np.isfinite(eh)
        se = np.where(ok, eh / np.sqrt(np.maximum(k, 1)), np.nan)
        wald = ok & (np.abs(eh - tv) <= z90 * se)
        # exact: tv * s ~ Gamma(k, 1)
        with np.errstate(invalid="ignore"):
            lo = stats.gamma.ppf(0.05, np.maximum(k, 1)) / np.where(s > 0, s, np.nan)
            hi = stats.gamma.ppf(0.95, np.maximum(k, 1)) / np.where(s > 0, s, np.nan)
        exact = ok & (lo <= tv) & (tv <= hi)
        ok_u = np.isfinite(eu)
        se_u = np.where(ok_u, eu / np.sqrt(np.maximum(k - 1, 1)), np.nan)
        wald_u = ok_u & (np.abs(eu - tv) <= z90 * se_u)
        se2 = se[ok & (k >= 2)]
        out[nm] = dict(**rate_stats(eh, k, tv),
                       exact_rel_bias_given_k=None,
                       mean_wald_se_over_truth_given_k2=float(se2.mean() / tv) if se2.size else None,
                       median_wald_se_over_truth=float(np.nanmedian(se) / tv),
                       coverage_wald_90=float(wald[ok].mean()), coverage_exact_90=float(exact[ok].mean()),
                       unbiased=dict(**rate_stats(eu, k, tv), coverage_wald_90=float(wald_u[ok_u].mean())),
                       mean_k=float(k.mean()), share_k_le_1=float(np.mean(k <= 1)), share_k_le_2=float(np.mean(k <= 2)))
        if clean:
            out[nm]["exact"] = exact_rate_moments(n, q_side)
            out[nm]["unbiased"]["exact"] = exact_rate_moments(n, q_side, corrected=True)
            # Rao-Blackwell check of the conditional bias: E[eta_hat | k] - 1 = 1/(k-1), averaged over the realized
            # k >= 2 of the simulated samples
            kk = k[k >= 2]
            out[nm]["exact_rel_bias_given_k"] = float(np.mean(1.0 / (kk - 1.0))) if kk.size else None
    p, tv = est["p"], truth["p"]
    se_p = np.sqrt(p * (1 - p) / n)
    wald_p = np.abs(p - tv) <= z90 * se_p
    k = est["npos"]
    lo = np.where(k > 0, stats.beta.ppf(0.05, k, n - k + 1), 0.0)
    hi = np.where(k < n, stats.beta.ppf(0.95, k + 1, n - k), 1.0)
    out["p"] = dict(truth=tv, **summ(p), bias=float(p.mean() - tv), coverage_wald_90=float(wald_p.mean()),
                    coverage_exact_90=float(((lo <= tv) & (tv <= hi)).mean()),
                    share_degenerate=float(np.mean((k == 0) | (k == n))))
    # implied moments
    sdZ_true = math.sqrt(de_var(truth["p"], truth["eta1"], truth["eta2"]))
    EabsZ_true = truth["p"] / truth["eta1"] + (1 - truth["p"]) / truth["eta2"]
    m2_true = de_second_moment(truth["p"], truth["eta1"], truth["eta2"])
    with np.errstate(invalid="ignore", divide="ignore"):
        sdZ = np.sqrt(de_var(p, est["eta1"], est["eta2"]))
        sdZ_u = np.sqrt(de_var(p, est["eta1_u"], est["eta2_u"]))
        EabsZ = np.where(p > 0, p / est["eta1"], 0.0) + np.where(p < 1, (1 - p) / est["eta2"], 0.0)
    out["sdZ"] = dict(truth=sdZ_true, **summ(sdZ), rel_bias=float(np.nanmean(sdZ) / sdZ_true - 1.0),
                      rel_bias_median=float(np.nanmedian(sdZ) / sdZ_true - 1.0),
                      mc_sd_over_truth=float(np.nanstd(sdZ, ddof=1) / sdZ_true),
                      unbiased=dict(**summ(sdZ_u), rel_bias=float(np.nanmean(sdZ_u) / sdZ_true - 1.0)))
    out["EabsZ"] = dict(truth=EabsZ_true, **summ(EabsZ), rel_bias=float(np.nanmean(EabsZ) / EabsZ_true - 1.0))
    return out, float(m2_true)


def run_delaw(rng: np.random.Generator, reps: int, log: Log) -> dict:
    log.section("(c) double-exponential announcement law")
    tr = DE_TRUTH
    sdZ_true = math.sqrt(de_var(tr["p"], tr["eta1"], tr["eta2"]))
    m2_true = float(de_second_moment(tr["p"], tr["eta1"], tr["eta2"]))
    noise_sd = CONTAM_SIGMA_D * math.sqrt(CONTAM_K)
    out = {"definition": DELAW_DEF, "replications": reps,
           "truth": dict(**tr, sdZ=sdZ_true, EabsZ=tr["p"] / tr["eta1"] + (1 - tr["p"]) / tr["eta2"],
                         m2=m2_true, mean_up=1 / tr["eta1"], mean_down=1 / tr["eta2"],
                         skewness=float((6 * (tr["p"] / tr["eta1"] ** 3 - (1 - tr["p"]) / tr["eta2"] ** 3)
                                         - 3 * m2_true * de_mean(tr["p"], tr["eta1"], tr["eta2"])
                                         + 2 * de_mean(tr["p"], tr["eta1"], tr["eta2"]) ** 3)
                                        / de_var(tr["p"], tr["eta1"], tr["eta2"]) ** 1.5)),
           "contamination": dict(k=CONTAM_K, sigma_d=CONTAM_SIGMA_D, noise_sd=noise_sd,
                                 noise_var_over_m2=noise_sd ** 2 / m2_true,
                                 observed_sd=math.sqrt(m2_true - de_mean(tr["p"], tr["eta1"], tr["eta2"]) ** 2
                                                       + noise_sd ** 2)),
           "moments_note": RATE_MOMENTS_NOTE,
           "clean": {}, "contaminated": {}, "aic": {}, "figure": {"n": DE_N_FIG, "clean": {}}}

    def draw_Z(nn):
        up = rng.random((reps, nn)) < tr["p"]
        return np.where(up, rng.exponential(1 / tr["eta1"], (reps, nn)), -rng.exponential(1 / tr["eta2"], (reps, nn)))

    all_n = sorted(set(DE_N) | set(DE_N_FIG))
    for n in all_n:
        Z = draw_Z(n)
        est = de_closed_form(Z)
        blk, _ = _coverage_block(est, tr, n)
        m2 = (Z ** 2).mean(1)
        blk["sigmaJ2_rms"] = dict(truth=m2_true, **summ(m2), rel_bias=float(m2.mean() / m2_true - 1.0),
                                  mc_sd_over_truth=float(m2.std(ddof=1) / m2_true),
                                  sd_of_sqrt_over_truth=float(np.sqrt(m2).std(ddof=1) / math.sqrt(m2_true)),
                                  rel_bias_sqrt=float(np.sqrt(m2).mean() / math.sqrt(m2_true) - 1.0))
        e1x, e2x = blk["eta1"]["exact"], blk["eta2"]["exact"]
        out["figure"]["clean"][str(n)] = {
            "eta1_rel_bias_given_k2": blk["eta1"]["rel_bias_given_k2"],
            "eta2_rel_bias_given_k2": blk["eta2"]["rel_bias_given_k2"],
            "eta1_rel_bias_exact_given_k2": e1x["rel_bias_given_k2"],
            "eta2_rel_bias_exact_given_k2": e2x["rel_bias_given_k2"],
            "eta1_rel_bias_median": blk["eta1"]["rel_bias_median"],
            "eta1_u_rel_bias_given_k2": blk["eta1"]["unbiased"]["rel_bias_given_k2"],
            "eta2_u_rel_bias_given_k2": blk["eta2"]["unbiased"]["rel_bias_given_k2"],
            "sdZ_rel_bias": blk["sdZ"]["rel_bias"], "sdZ_u_rel_bias": blk["sdZ"]["unbiased"]["rel_bias"],
            "sigmaJ2_rel_bias": blk["sigmaJ2_rms"]["rel_bias"],
            "eta1_cov_wald": blk["eta1"]["coverage_wald_90"], "eta1_cov_exact": blk["eta1"]["coverage_exact_90"],
            "eta2_cov_wald": blk["eta2"]["coverage_wald_90"], "eta2_cov_exact": blk["eta2"]["coverage_exact_90"],
            "p_cov_wald": blk["p"]["coverage_wald_90"], "p_cov_exact": blk["p"]["coverage_exact_90"],
            "eta1_u_cov_wald": blk["eta1"]["unbiased"]["coverage_wald_90"],
            "eta1_sd_over_truth_given_k3": blk["eta1"]["sd_over_truth_given_k3"],
            "eta1_sd_over_truth_exact_given_k3": e1x["sd_over_truth_given_k3"],
            "share_npos_le_1": blk["eta1"]["share_k_le_1"], "share_npos_le_2": blk["eta1"]["share_k_le_2"],
        }
        if n in DE_N:
            out["clean"][str(n)] = blk
            log(f"  clean n={n:3d}: eta1 bias given n+>=2 {100 * blk['eta1']['rel_bias_given_k2']:+.1f}% (exact "
                f"{100 * e1x['rel_bias_given_k2']:+.1f}%; median {100 * blk['eta1']['rel_bias_median']:+.1f}%), sd/truth "
                f"given n+>=3 {blk['eta1']['sd_over_truth_given_k3']:.3f} (exact {e1x['sd_over_truth_given_k3']:.3f}); "
                f"corrected: bias {100 * blk['eta1']['unbiased']['rel_bias_given_k2']:+.1f}%, sd/truth "
                f"{blk['eta1']['unbiased']['sd_over_truth_given_k3']:.3f} (exact "
                f"{blk['eta1']['unbiased']['exact']['sd_over_truth_given_k3']:.3f}); eta2 bias given n->=2 "
                f"{100 * blk['eta2']['rel_bias_given_k2']:+.1f}% (exact {100 * e2x['rel_bias_given_k2']:+.1f}%); "
                f"cover eta1 Wald {100 * blk['eta1']['coverage_wald_90']:.1f}% exact {100 * blk['eta1']['coverage_exact_90']:.1f}%,"
                f" sdZ bias {100 * blk['sdZ']['rel_bias']:+.1f}%, sigmaJ2 bias {100 * blk['sigmaJ2_rms']['rel_bias']:+.1f}%"
                f" (sd/truth {blk['sigmaJ2_rms']['mc_sd_over_truth']:.2f}), p degenerate {100 * blk['p']['share_degenerate']:.2f}%;"
                f" n+<=1 {100 * blk['eta1']['share_k_le_1']:.1f}% (exact {100 * e1x['P_k_le_1']:.1f}%), n+<=2 "
                f"{100 * blk['eta1']['share_k_le_2']:.1f}% (exact {100 * e1x['P_k_le_2']:.1f}%)")
            # --- contamination
            X = Z + noise_sd * rng.standard_normal((reps, n))
            est_c = de_closed_form(X)
            blk_c, _ = _coverage_block(est_c, tr, n, clean=False)
            m2x = (X ** 2).mean(1)
            m2c = m2x - noise_sd ** 2
            floored = m2c <= 0.25 * m2x
            m2c = np.where(floored, 0.25 * m2x, m2c)
            c = np.sqrt(m2x / m2c)
            eta1_c, eta2_c = est_c["eta1"] * c, est_c["eta2"] * c
            z90 = stats.norm.ppf(0.95)
            cov = {}
            for nm, e, k in (("eta1", eta1_c, est_c["npos"]), ("eta2", eta2_c, est_c["nneg"])):
                okk = np.isfinite(e)
                se = e / np.sqrt(np.maximum(k, 1))
                cov[nm] = float((okk & (np.abs(e - tr[nm]) <= z90 * se))[okk].mean())
            with np.errstate(invalid="ignore"):
                sdZ_c = np.sqrt(de_var(est_c["p"], eta1_c, eta2_c))
            blk_c["corrected"] = {
                "eta1": dict(**rate_stats(eta1_c, est_c["npos"], tr["eta1"]), coverage_wald_90=cov["eta1"]),
                "eta2": dict(**rate_stats(eta2_c, est_c["nneg"], tr["eta2"]), coverage_wald_90=cov["eta2"]),
                "sdZ": dict(truth=sdZ_true, **summ(sdZ_c), rel_bias=float(np.nanmean(sdZ_c) / sdZ_true - 1)),
                "sigmaJ2": dict(truth=m2_true, **summ(m2x - noise_sd ** 2),
                                rel_bias=float((m2x - noise_sd ** 2).mean() / m2_true - 1),
                                mc_sd_over_truth=float(m2x.std(ddof=1) / m2_true)),
                "share_floored": float(floored.mean()), "scale_factor": summ(c),
            }
            blk_c["naive_sigmaJ2"] = dict(truth=m2_true, **summ(m2x), rel_bias=float(m2x.mean() / m2_true - 1),
                                          mc_sd_over_truth=float(m2x.std(ddof=1) / m2_true))
            out["contaminated"][str(n)] = blk_c
            log(f"  contaminated n={n:3d}: eta1 bias given n+>=2 naive {100 * blk_c['eta1']['rel_bias_given_k2']:+.1f}% "
                f"corrected {100 * blk_c['corrected']['eta1']['rel_bias_given_k2']:+.1f}% (sd/truth given n+>=3 "
                f"{blk_c['eta1']['sd_over_truth_given_k3']:.2f} / {blk_c['corrected']['eta1']['sd_over_truth_given_k3']:.2f});"
                f" eta2 naive {100 * blk_c['eta2']['rel_bias_given_k2']:+.1f}% "
                f"corrected {100 * blk_c['corrected']['eta2']['rel_bias_given_k2']:+.1f}%; sdZ naive {100 * blk_c['sdZ']['rel_bias']:+.1f}%"
                f" corrected {100 * blk_c['corrected']['sdZ']['rel_bias']:+.1f}%; sigmaJ2 naive "
                f"{100 * blk_c['naive_sigmaJ2']['rel_bias']:+.1f}% corrected {100 * blk_c['corrected']['sigmaJ2']['rel_bias']:+.1f}%;"
                f" p bias {blk_c['p']['bias']:+.3f}; floored {100 * blk_c['corrected']['share_floored']:.1f}%")
            # --- AIC selection
            aic = {}
            for truth_name, Xs in (("DE", Z), ("Gaussian", rng.standard_normal((reps, n)) * sdZ_true)):
                ll_de = de_closed_form(Xs)["loglik"]
                ll_g = gaussian_loglik(Xs)
                ll_t = student_t4_loglik(Xs)
                A = np.column_stack([2 * 3 - 2 * ll_de, 2 * 2 - 2 * ll_g, 2 * 2 - 2 * ll_t])
                pick = A.argmin(axis=1)
                aic[truth_name] = {"DE": float(np.mean(pick == 0)), "Gaussian": float(np.mean(pick == 1)),
                                   "t4": float(np.mean(pick == 2)),
                                   "mean_aic_diff_DE_minus_Gauss": float(np.mean(A[:, 0] - A[:, 1])),
                                   "mean_aic_diff_DE_minus_t4": float(np.mean(A[:, 0] - A[:, 2]))}
            out["aic"][str(n)] = aic
            log(f"  AIC n={n:3d}: truth DE -> DE {100 * aic['DE']['DE']:.1f}% Gauss {100 * aic['DE']['Gaussian']:.1f}% "
                f"t4 {100 * aic['DE']['t4']:.1f}%;  truth Gaussian -> DE {100 * aic['Gaussian']['DE']:.1f}% Gauss "
                f"{100 * aic['Gaussian']['Gaussian']:.1f}% t4 {100 * aic['Gaussian']['t4']:.1f}%")
    return out


# ----------------------------------------------------------------------------------------------------------------
# (d) Two-expiry decomposition under quote noise
# ----------------------------------------------------------------------------------------------------------------
TWOEXP_DEF = ("sigma_J^2 = T1 IV1^2 - T1 (T2 IV2^2 - T1 IV1^2)/(T2 - T1) (kousej.bench.dj_decompose), i.e. the "
              "event variance left after the diffusion variance implied by the two maturities is removed; with "
              "T2 = 2 T1 this equals 2 T1 (IV1^2 - IV2^2); true IVs IV_i^2 = sigma_bg^2 + sigma_J^2/T_i at the "
              "money (Dubinsky-Johannes price); the observed mid of each expiry is the true price times (1 + e) "
              "with e ~ U(-s/2, s/2), s the relative bid-ask spread (a uniform mid error of at most half the "
              "spread), independently across expiries; the IV is inverted from the noisy mid by Brent's method; "
              "'2 quotes' averages the IVs of the ATM call and the ATM put, each with its own mid error; "
              "sigma_bg is clipped at zero while sigma_J^2 uses the signed diffusion variance "
              "(kousej.bench.dj_decompose).")


def run_twoexp(rng: np.random.Generator, reps: int, log: Log) -> dict:
    log.section("(d) two-expiry decomposition under quote noise")
    out = {"definition": TWOEXP_DEF, "replications": reps, "design": dict(T1=TE_T1, T2=TE_T2, T1_days=14, T2_days=28,
                                                                             sigma_bg=TE_SIGMA_BG, sigma_J=TE_SIGJ,
                                                                             spreads=TE_SPREADS, S0=TE_S0, K=TE_K,
                                                                             r=TE_R, q=TE_Q),
           "results": {}}
    for sJ in TE_SIGJ:
        iv1 = math.sqrt(TE_SIGMA_BG ** 2 + sJ ** 2 / TE_T1)
        iv2 = math.sqrt(TE_SIGMA_BG ** 2 + sJ ** 2 / TE_T2)
        prices = {}
        for kind in ("call", "put"):
            prices[kind] = (float(bs_price(TE_S0, TE_K, TE_T1, TE_R, TE_Q, iv1, kind)),
                            float(bs_price(TE_S0, TE_K, TE_T2, TE_R, TE_Q, iv2, kind)))
        # exact recovery without noise
        sig0, sJ2_0 = dj_decompose(iv1, TE_T1, iv2, TE_T2)
        res_s = {"iv1_true": iv1, "iv2_true": iv2, "call_prices": prices["call"], "put_prices": prices["put"],
                 "noise_free_recovery": dict(sigma_bg=sig0, sigma_J2=sJ2_0, sigma_J=math.sqrt(max(sJ2_0, 0))),
                 "spreads": {}}
        for s in TE_SPREADS:
            ivs = {}
            for kind in ("call", "put"):
                P1, P2 = prices[kind]
                e1 = rng.uniform(-s / 2, s / 2, reps)
                e2 = rng.uniform(-s / 2, s / 2, reps)
                iv_1 = np.array([implied_vol(P1 * (1 + e), TE_S0, TE_K, TE_T1, TE_R, TE_Q, kind) for e in e1])
                iv_2 = np.array([implied_vol(P2 * (1 + e), TE_S0, TE_K, TE_T2, TE_R, TE_Q, kind) for e in e2])
                ivs[kind] = (iv_1, iv_2)
            d = {}
            for label, (a1, a2) in (("1 quote", ivs["call"]),
                                    ("2 quotes", (0.5 * (ivs["call"][0] + ivs["put"][0]),
                                                  0.5 * (ivs["call"][1] + ivs["put"][1])))):
                ok = np.isfinite(a1) & np.isfinite(a2)
                dec = np.array([dj_decompose(x, TE_T1, y, TE_T2) for x, y in zip(a1[ok], a2[ok])])
                sig_bg, sJ2 = dec[:, 0], dec[:, 1]
                sJ_hat = np.sqrt(np.maximum(sJ2, 0.0))
                d[label] = dict(share_iv_failed=float(1 - ok.mean()),
                                sigma_J2=dict(truth=sJ ** 2, **summ(sJ2), bias=float(sJ2.mean() - sJ ** 2),
                                              rel_bias=float(sJ2.mean() / sJ ** 2 - 1), se=float(sJ2.std(ddof=1)),
                                              rel_se=float(sJ2.std(ddof=1) / sJ ** 2), share_negative=float(np.mean(sJ2 < 0))),
                                sigma_J=dict(truth=sJ, **summ(sJ_hat), bias=float(sJ_hat.mean() - sJ),
                                             bias_median=float(np.median(sJ_hat) - sJ), se=float(sJ_hat.std(ddof=1))),
                                sigma_bg=dict(truth=TE_SIGMA_BG, **summ(sig_bg), bias=float(sig_bg.mean() - TE_SIGMA_BG)),
                                iv1=dict(truth=iv1, **summ(a1[ok]), rel_sd=float(a1[ok].std(ddof=1) / iv1)),
                                iv2=dict(truth=iv2, **summ(a2[ok]), rel_sd=float(a2[ok].std(ddof=1) / iv2)))
            # linearized prediction of the sd of sigma_J2 (one quote, the call): with T2 = 2 T1,
            # d sigma_J2 = 2 T1 (2 IV1 dIV1 - 2 IV2 dIV2) and dIV_i = e_i P_i / vega_i, e_i independent with
            # sd s / sqrt(12)  =>  sd = 4 T1 (s/sqrt 12) sqrt((IV1 P1/vega1)^2 + (IV2 P2/vega2)^2)
            sd_e = s / math.sqrt(12.0)
            pv = []
            for T_, iv_ in ((TE_T1, iv1), (TE_T2, iv2)):
                h_ = 1e-5
                vega_ = (float(bs_price(TE_S0, TE_K, T_, TE_R, TE_Q, iv_ + h_, "call"))
                         - float(bs_price(TE_S0, TE_K, T_, TE_R, TE_Q, iv_ - h_, "call"))) / (2 * h_)
                pv.append(iv_ * float(bs_price(TE_S0, TE_K, T_, TE_R, TE_Q, iv_, "call")) / vega_)
            lin = 4.0 * TE_T1 * sd_e * math.sqrt(pv[0] ** 2 + pv[1] ** 2)
            d["linearized_rel_se_1quote"] = float(lin / sJ ** 2)
            res_s["spreads"][f"{s:g}"] = d
            q1, q2 = d["1 quote"]["sigma_J2"], d["2 quotes"]["sigma_J2"]
            log(f"  sigma_J={sJ:.2f} spread={s:.2f}: bias {100 * q1['rel_bias']:+.1f}%  SE/truth {q1['rel_se']:.3f} "
                f"(linearized {d['linearized_rel_se_1quote']:.3f})  negative {100 * q1['share_negative']:.1f}%  |  2 quotes:"
                f" SE/truth {q2['rel_se']:.3f} negative {100 * q2['share_negative']:.1f}%;  sigma_J bias "
                f"{100 * d['1 quote']['sigma_J']['bias']:+.2f} vol pts")
        out["results"][f"{sJ:g}"] = res_s
    return out


# ----------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------
def _cell(d: dict, nd: int, pct: bool = False) -> str:
    """``mean [p05, p95]`` cell."""
    if d is None or d.get("mean") is None:
        return "--"
    f = (lambda v: f"{100 * v:.{nd}f}") if pct else (lambda v: f"{v:.{nd}f}")
    return f"{f(d['mean'])} [{f(d['p05'])}, {f(d['p95'])}]"


def table_threshold(th: dict) -> Path:
    header = [["$n$", r"$\hat\lambda$ (per day)", r"$\hat\eta_1$", r"$\hat\eta_2$", r"$\hat\sigma$",
               r"variance ratio"]]
    rows = []
    g = th["designs"]
    lim = th["gaussian_null_limits"]
    rows.append(("panel", rf"(i) Gaussian returns, no jumps: $\sigma={g['gauss']['sigma_annual']:.4f}$ "
                          rf"($2\%$ per day), $\lambda=0$; large-sample limits $\hat\lambda\to{lim['lam_per_day']:.3f}$, "
                          rf"$\hat\eta\to{lim['eta']:.1f}$, ratio $\to{lim['var_ratio']:.2f}$"))
    for n in TH_N:
        d = th["results"]["gauss"][str(n)]
        rows.append([str(n), _cell(d["lam"], 3), _cell(d["eta1"], 1), _cell(d["eta2"], 1), _cell(d["sigma"], 3),
                     _cell(d["var_ratio"], 2)])
    k = g["kou"]
    rows.append(("panel", rf"(ii) Kou returns: $\sigma={k['sigma']:.2f}$, $\lambda={k['lam_day']:.1f}$ per day "
                          rf"($={k['lam_true_per_year']:.1f}$ per year), $p={k['p']:.1f}$, $\eta_1={k['eta1']:.0f}$, "
                          rf"$\eta_2={k['eta2']:.0f}$; total volatility ${k['true_total_vol_annual']:.4f}$"))
    for n in TH_N:
        d = th["results"]["kou"][str(n)]
        rows.append([str(n), _cell(d["lam"], 3), _cell(d["eta1"], 1), _cell(d["eta2"], 1), _cell(d["sigma"], 3),
                     _cell(d["var_ratio"], 2)])
    a = g["announce"]
    rows.append(("panel", rf"(iii) {ANN_N_GAUSS} Gaussian days ($2\%$) plus {ANN_N_EVENTS} announcement days with a "
                          rf"$\DE(0.5,{a['ann_eta']:.1f},{a['ann_eta']:.1f})$ jump (sd ${ANN_SD:.2f}$); no Poisson jumps"))
    d = th["results"]["announce"][str(a["n"])]
    rows.append([str(a["n"]), _cell(d["lam"], 3), _cell(d["eta1"], 1), _cell(d["eta2"], 1), _cell(d["sigma"], 3),
                 _cell(d["var_ratio"], 2)])
    notes = (rf"Each cell is the Monte Carlo mean followed by the 5th and 95th percentiles over "
             rf"{th['replications']:,} replications.  The rule flags a day as a jump when $|\ret_i|$ exceeds the sample "
             rf"standard deviation; $\hat\lambda$ is the share of flagged days, $\hat\eta_1$ and $\hat\eta_2$ the "
             rf"reciprocals of the mean flagged positive and negative returns, $\hat\sigma$ the standard deviation of "
             rf"all returns times $\sqrt{{252}}$, and the variance ratio is the total daily variance the pricer is "
             rf"handed, $\hat\sigma^2/252+\hat\lambda(2\hat p/\hat\eta_1^2+2(1-\hat p)/\hat\eta_2^2)$, divided by "
             rf"the true mean daily variance of the design.  In (i) the truth is $\lambda=0$ and no $\eta$ is defined; "
             rf"the limits are $\hat\lambda\to2(1-\Phi(1))$ and $\hat\eta\to1/(\sigma_d\,\E[Z\mid Z>1])$ with "
             rf"$\E[Z\mid Z>1]={lim['E_Z_given_Z_gt_1']:.3f}$.  In (iii) the eight announcement days make up "
             rf"{100 * d['share_flagged_that_are_events']:.0f}\% of the flagged days on average.  Written by "
             rf"\texttt{{{SCRIPT_TEX}}}; numbers in \texttt{{output/estimation\_mc.json}}.")
    return _dedupe_rules(vc.write_table("est_threshold.tex",
                          "Monte Carlo behavior of the one-standard-deviation threshold rule for the Kou "
                          "parameters.", "tab:est-threshold", "rrrrrr", header, rows, notes=notes,
                          size=r"\footnotesize"))


def table_mle(mle: dict) -> Path:
    header = [["", ""] + [rf"\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in MLE_N],
              ["quantity", "truth"] + ["median", r"5--95\%"] * len(MLE_N)]
    cmid = ["".join(rf"\cmidrule(lr){{{3 + 2 * k}-{4 + 2 * k}}}" for k in range(len(MLE_N)))]
    disp = {"sigma": r"$\sigma$", "lam": r"$\lambda$ (per year)", "p": "$p$", "eta1": r"$\eta_1$", "eta2": r"$\eta_2$"}
    fmt = {"sigma": 3, "lam": 0, "p": 2, "eta1": 1, "eta2": 1}

    def rng(q, nd):
        return f"{q['p05']:.{nd}f}--{q['p95']:.{nd}f}"

    rows = [("panel", "A. Kou truth")]
    K = {n: mle["kou"][str(n)] for n in MLE_N}
    for nm in ("sigma", "lam", "p", "eta1", "eta2"):
        nd = fmt[nm]
        tv = K[MLE_N[0]]["params"][nm]["truth"]
        row = [disp[nm], f"{tv:.{max(nd, 1)}f}"]
        for n in MLE_N:
            q = K[n]["params"][nm]
            row += [f"{q['p50']:.{nd}f}", rng(q, nd)]
        rows.append(row)
    for key, lab, nd in (("jump_var_share", "jump share of variance", 2), ("total_vol_annual", "total volatility", 3)):
        tv = K[MLE_N[0]]["derived"][key]["truth"]
        row = [lab, f"{tv:.{nd}f}"]
        for n in MLE_N:
            q = K[n]["derived"][key]
            row += [f"{q['p50']:.{nd}f}", rng(q, nd)]
        rows.append(row)
    row = [r"median SE / truth of $\hat\lambda$", ""]
    for n in MLE_N:
        v = K[n]["params"]["lam"]["median_se_over_truth"]
        row += ["--" if v is None else f"{v:.2f}", ""]
    rows.append(row)
    row = [r"MC sd / truth of $\hat\lambda$", ""]
    for n in MLE_N:
        row += [f"{K[n]['params']['lam']['mc_sd_over_truth']:.2f}", ""]
    rows.append(row)
    rows.append([r"Hessian invertible (\%)", ""] + sum(
        ([f"{100 * K[n]['diagnostics']['share_hessian_ok']:.1f}", ""] for n in MLE_N), []))
    rows.append([r"$\hat\sigma$ at its lower bound (\%)", ""] + sum(
        ([f"{100 * K[n]['diagnostics']['share_at_sigma_lower_bound']:.1f}", ""] for n in MLE_N), []))
    rows.append([r"$\hat\lambda$ at its bound (\%)", ""] + sum(
        ([f"{100 * K[n]['diagnostics']['share_at_lam_bound']:.1f}", ""] for n in MLE_N), []))
    rows.append(["replications", ""] + sum(([f"{K[n]['replications']}", ""] for n in MLE_N), []))
    Rg = mle["ridge"]
    sig_true = Rg[str(RIDGE_N[0])]["sigma_true"]
    rows.append(("panel", rf"B. Jump-free truth: Gaussian returns, $\sigma={sig_true:.3f}$, $\lambda=0$"))

    def ridge_row(lab, truth, getter):
        row = [lab, truth]
        for n in MLE_N:
            d = Rg.get(str(n))
            row += (["", ""] if d is None else getter(d))
        rows.append(row)

    ridge_row(r"$\hat\lambda$ (per year)", "0", lambda d: [f"{d['lam']['p50']:.0f}", rng(d["lam"], 0)])
    ridge_row(r"$\hat\sigma$", f"{sig_true:.3f}", lambda d: [f"{d['sigma']['p50']:.3f}", rng(d["sigma"], 3)])
    ridge_row("jump share of variance", "0", lambda d: [f"{d['jump_var_share']['p50']:.2f}", rng(d["jump_var_share"], 2)])
    ridge_row("total volatility / truth", "1", lambda d: [f"{d['total_vol_over_true']['p50']:.3f}",
                                                         rng(d["total_vol_over_true"], 3)])
    ridge_row(r"$2(\loglik_{\mathrm{Kou}}-\loglik_{\mathrm{Gauss}})$", "0",
              lambda d: [f"{d['lr_vs_gaussian']['p50']:.2f}", rng(d["lr_vs_gaussian"], 2)])
    ridge_row(r"$\hat\lambda$ at its bound (\%)", "", lambda d: [f"{100 * d['share_at_lam_bound']:.0f}", ""])
    ridge_row(r"$\hat\lambda>252$ (\%)", "", lambda d: [f"{100 * d['share_lam_gt_252']:.0f}", ""])
    ridge_row("replications", "", lambda d: [f"{d['replications']}", ""])
    pr = mle.get("profile", {})
    prof_txt = ""
    if pr:
        prof_txt = (r"  Profile likelihood on jump-free samples ($n=2520$, " + f"{pr['samples']} samples): with "
                    r"$\lambda$ fixed at " + ", ".join(f"{l:g}" for l in pr["lams_per_year"]) +
                    r" per year and the other parameters re-optimized, the median of $-\loglik(\lambda)+\loglik_{\mathrm{Gauss}}$ is " +
                    ", ".join(f"${v:+.2f}$" for v in pr["nll_minus_gauss_median"]) +
                    r"; the median range of the profile over this grid is " + f"{pr['range_of_profile_median']:.2f}" +
                    " log-likelihood units.")
    tr = mle["truth"]
    hess_parts = []
    for n in MLE_N:
        dg = K[n]["diagnostics"]
        nf = dg.get("n_hessian_not_invertible")
        if not nf:
            continue
        nb, ns_ = dg["n_hessian_not_invertible_on_bound"], dg["n_hessian_not_invertible_sigma_bound"]
        if nf == 1 and nb == 1:
            hess_parts.append(f"the one at $n={n}$" + (r" ($\hat\sigma$ at its lower bound)" if ns_ else ""))
        else:
            hess_parts.append(f"{nb} of the {nf} at $n={n}$ ({ns_} with $\\hat\\sigma$ at its lower bound)")
    hess_txt = ""
    if hess_parts:
        hess_txt = (r"  The Hessian is not computed when an estimate lies on a bound of the search region (an end point "
                    r"of the difference stencil would leave it); of the samples without an invertible Hessian, "
                    + " and ".join(hess_parts) + r" have an estimate on a bound.")
    notes = (r"Median and 5th--95th percentile range of the estimates across replications ($n$ daily returns per "
             r"sample; panel B is run for $n=" + "$ and $n=".join(str(n) for n in RIDGE_N) + r"$ only).  "
             rf"A: daily log returns simulated from the Kou law with $\sigma={tr['sigma']:.2f}$, $\lambda={tr['lam']:.1f}$ "
             rf"per year ($={mle['truth_lam_per_day']:.1f}$ per day), $p={tr['p']:.1f}$, $\eta_1={tr['eta1']:.0f}$, "
             rf"$\eta_2={tr['eta2']:.0f}$ and a drift that sets $\E\ret=0$.  The likelihood uses the density of the "
             rf"daily return obtained by FFT inversion of the characteristic function \eqref{{eq:cf}} (without the "
             rf"announcement factor, drift free) on a fixed grid of $2^{{14}}$ points with spacing "
             rf"{vc.fsci(mle['dr'], 1)}, the log density interpolated linearly; parameters $(\ln\sigma,\ln\lambda,"
             rf"\mathrm{{logit}}\,p,\ln(\eta_1-1),\ln\eta_2,\mu_d)$; adaptive Nelder--Mead followed by BFGS from four "
             rf"starts, best end point kept.  ``Median SE/truth'' is the median asymptotic standard error (inverse "
             rf"numerical Hessian) divided by the true value; ``MC sd/truth'' the Monte Carlo standard deviation of the "
             rf"estimates divided by the true value.  The jump share of variance is $\lambda\E[Y^2]/(\sigma^2+\lambda\E[Y^2])$.  "
             rf"The search is confined to $\sigma\ge{SIG_LO}$, $\lambda\le{LAM_HI:.0f}$ per year and $\eta\le{ETA_HI:.0f}$; "
             rf"``at its bound'' means within 1\% of the bound."
             + hess_txt + prof_txt + rf"  Written by \texttt{{{SCRIPT_TEX}}}; numbers in \texttt{{output/estimation\_mc.json}}.")
    return _dedupe_rules(vc.write_table("est_mle.tex",
                          "Monte Carlo behavior of the characteristic-function maximum-likelihood estimator of the "
                          "Kou daily-return law, and its ridge behavior on jump-free data.", "tab:est-mle",
                          "lr" + "rr" * len(MLE_N), header, rows, notes=notes, size=r"\scriptsize",
                          cmidrules=cmid, colsep="3pt"))


def _write_blocks(name: str, caption: str, label: str, blocks: Sequence[dict], notes: str,
                  size: str = r"\footnotesize") -> Path:
    out = [f"% Written by {SCRIPT} -- do not edit by hand", r"\begin{table}[t]", r"\centering",
           f"\\caption{{{caption}}}", f"\\label{{{label}}}", size, r"\setlength{\tabcolsep}{4pt}"]
    for b in blocks:
        ncol = len(b["colspec"].replace("@{}", ""))
        if b.get("title"):
            out.append(rf"\par\smallskip\noindent\emph{{{b['title']}}}\par\smallskip")
        out.append(f"\\begin{{tabular}}{{{b['colspec']}}}")
        out.append(r"\toprule")
        for k, h in enumerate(b["header"]):
            out.append(" & ".join(h) + r" \\")
            if k == 0 and b.get("cmidrules"):
                out.extend(b["cmidrules"])
        out.append(r"\midrule")
        for row in b["rows"]:
            if isinstance(row, str) and row == "midrule":
                out.append(r"\midrule")
            elif isinstance(row, tuple) and row[0] == "panel":
                out.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{row[1]}}}}} \\\\")
            else:
                out.append(" & ".join(str(c) for c in row) + r" \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}")
    out += [r"\par\smallskip", r"\begin{minipage}{0.96\linewidth}\footnotesize", notes, r"\end{minipage}",
            r"\end{table}"]
    path = vc.TABLES / name
    path.write_text("\n".join(tabular_minus(out)) + "\n", encoding="utf-8")
    return path


def table_delaw(de: dict) -> Path:
    pc = lambda v: "--" if v is None else ("0.0" if abs(100 * v) < 0.05 else f"{100 * v:+.1f}")  # noqa: E731
    pcu = lambda v: f"{100 * v:.1f}"  # noqa: E731
    f2 = lambda v: "--" if v is None else f"{v:.2f}"  # noqa: E731
    hdr = [["", r"\multicolumn{3}{c}{relative bias (\%)}", r"\multicolumn{2}{c}{sd/truth}",
            r"\multicolumn{3}{c}{90\% coverage (\%)}", r"\multicolumn{2}{c}{samples (\%)}"],
           ["$n$", r"$\hat\eta_{1,E}$", r"$\hat\eta_{2,E}$", r"$\widehat{\mathrm{sd}}(Z)$", r"$\hat\eta_{1,E}$",
            r"$\hat\sigma_J^2$", r"$\eta_{1,E}$ Wald", r"$\eta_{1,E}$ exact", r"$\pE$ exact", r"$n_+\le1$",
            r"$n_+\le2$"]]
    cmid = [r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}"]
    rows = []
    rows.append(("panel", "A. Announcement returns observed without diffusion noise: MLE"))
    for n in DE_N:
        d = de["clean"][str(n)]
        rows.append([str(n), pc(d["eta1"]["rel_bias_given_k2"]), pc(d["eta2"]["rel_bias_given_k2"]),
                     pc(d["sdZ"]["rel_bias"]), f2(d["eta1"]["sd_over_truth_given_k3"]),
                     f"{d['sigmaJ2_rms']['mc_sd_over_truth']:.2f}",
                     pcu(d["eta1"]["coverage_wald_90"]), pcu(d["eta1"]["coverage_exact_90"]),
                     pcu(d["p"]["coverage_exact_90"]), pcu(d["eta1"]["share_k_le_1"]), pcu(d["eta1"]["share_k_le_2"])])
    rows.append(("panel", r"B. As A, bias-corrected rates $\tilde\eta=(n_\pm-1)/\sum|z|$ (undefined when $n_\pm\le1$)"))
    for n in DE_N:
        d = de["clean"][str(n)]
        u1, u2 = d["eta1"]["unbiased"], d["eta2"]["unbiased"]
        rows.append([str(n), pc(u1["rel_bias_given_k2"]), pc(u2["rel_bias_given_k2"]),
                     pc(d["sdZ"]["unbiased"]["rel_bias"]), f2(u1["sd_over_truth_given_k3"]),
                     f"{d['sigmaJ2_rms']['mc_sd_over_truth']:.2f}", pcu(u1["coverage_wald_90"]),
                     "--", "--", pcu(d["eta1"]["share_k_le_1"]), pcu(d["eta1"]["share_k_le_2"])])
    c = de["contamination"]
    rows.append(("panel", rf"C. Observed move $=Z+$ diffusion noise, $\sigma_d\sqrt{{k}}={100 * c['noise_sd']:.2f}\%$: naive MLE"))
    for n in DE_N:
        d = de["contaminated"][str(n)]
        rows.append([str(n), pc(d["eta1"]["rel_bias_given_k2"]), pc(d["eta2"]["rel_bias_given_k2"]),
                     pc(d["sdZ"]["rel_bias"]), f2(d["eta1"]["sd_over_truth_given_k3"]),
                     f"{d['naive_sigmaJ2']['mc_sd_over_truth']:.2f}",
                     pcu(d["eta1"]["coverage_wald_90"]), pcu(d["eta1"]["coverage_exact_90"]),
                     pcu(d["p"]["coverage_exact_90"]), pcu(d["eta1"]["share_k_le_1"]), pcu(d["eta1"]["share_k_le_2"])])
    rows.append(("panel", r"D. As C, second-moment correction: $\tilde\eta_j=\hat\eta_j\sqrt{m_2/(m_2-k\sigma_d^2)}$, "
                          r"$\tilde\sigma_J^2=m_2-k\sigma_d^2$"))
    for n in DE_N:
        dc = de["contaminated"][str(n)]
        d = dc["corrected"]
        rows.append([str(n), pc(d["eta1"]["rel_bias_given_k2"]), pc(d["eta2"]["rel_bias_given_k2"]),
                     pc(d["sdZ"]["rel_bias"]), f2(d["eta1"]["sd_over_truth_given_k3"]),
                     f"{d['sigmaJ2']['mc_sd_over_truth']:.2f}", pcu(d["eta1"]["coverage_wald_90"]), "--", "--",
                     pcu(dc["eta1"]["share_k_le_1"]), pcu(dc["eta1"]["share_k_le_2"])])
    rows2_hdr = [["", r"\multicolumn{3}{c}{truth $\DE$: AIC picks (\%)}", r"\multicolumn{3}{c}{truth Gaussian: AIC picks (\%)}",
                  r"\multicolumn{2}{c}{$\hat\sigma_J^2$ bias (\%)}"],
                 ["$n$", r"$\DE$", "Gaussian", "$t_4$", r"$\DE$", "Gaussian", "$t_4$", "naive (C)", "corrected (D)"]]
    rows2 = []
    for n in DE_N:
        a = de["aic"][str(n)]
        d = de["contaminated"][str(n)]
        rows2.append([str(n), pcu(a["DE"]["DE"]), pcu(a["DE"]["Gaussian"]), pcu(a["DE"]["t4"]),
                      pcu(a["Gaussian"]["DE"]), pcu(a["Gaussian"]["Gaussian"]), pcu(a["Gaussian"]["t4"]),
                      pc(d["naive_sigmaJ2"]["rel_bias"]), pc(d["corrected"]["sigmaJ2"]["rel_bias"])])
    tr = de["truth"]
    cl = [de["clean"][str(n)] for n in DE_N]
    ex_b = ", ".join(f"{100 * d['eta1']['exact']['rel_bias_given_k2']:+.1f}" for d in cl)
    ex_s = ", ".join(f"{d['eta1']['exact']['sd_over_truth_given_k3']:.2f}" for d in cl)
    ex_su = ", ".join(f"{d['eta1']['unbiased']['exact']['sd_over_truth_given_k3']:.2f}" for d in cl)
    med = ", ".join(f"{100 * d['eta1']['rel_bias_median']:+.1f}" for d in cl)
    med_c = ", ".join(f"{100 * de['contaminated'][str(n)]['eta1']['rel_bias_median']:+.1f}" for n in DE_N)
    ns = ", ".join(str(n) for n in DE_N)
    fl_max = max(de["contaminated"][str(n)]["corrected"]["share_floored"] for n in DE_N)
    neg_le1 = 100 * cl[0]["eta2"]["share_k_le_1"]
    notes = (rf"{de['replications']:,} replications per row.  Truth $Z\sim\DE(\pE,\etaE{{1}},\etaE{{2}})=\DE({tr['p']:.2f},"
             rf"{tr['eta1']:.0f},{tr['eta2']:.0f})$: mean up move $1/\etaE{{1}}={100 / tr['eta1']:.1f}\%$, mean down move "
             rf"$1/\etaE{{2}}={100 / tr['eta2']:.2f}\%$, $\mathrm{{sd}}(Z)={100 * tr['sdZ']:.2f}\%$, $\E Z^2={tr['m2']:.5f}$.  "
             rf"Closed-form MLE $\hat\pE=n_+/n$, $\hat\eta_{{1,E}}=n_+/\sum_{{z_i>0}}z_i$, $\hat\eta_{{2,E}}=n_-/\sum_{{z_i<0}}|z_i|$; "
             rf"$\widehat{{\mathrm{{sd}}}}(Z)$ is the standard deviation implied by the fitted law and $\hat\sigma_J^2=n^{{-1}}\sum z_i^2$ "
             rf"the mean squared announcement return (the DJ-hist estimator), whose relative bias is zero in A and B by construction.  "
             rf"The rate estimators have no finite mean, because $n_\pm=1$ has positive probability at every $n$ and "
             rf"$\E[1/\sum z_i^+\mid n_+=1]=\infty$, and no finite variance, because $n_\pm=2$ has positive probability; "
             rf"Monte Carlo means and standard deviations over all samples therefore change from seed to seed.  The "
             rf"relative bias of a rate is the bias of its mean over the samples with $n_\pm\ge2$, and its sd/truth is "
             rf"computed over the samples with $n_\pm\ge3$ ($n_+$ for $\eta_{{1,E}}$, $n_-$ for $\eta_{{2,E}}$; the last "
             rf"two columns give the shares of samples left out for $\eta_{{1,E}}$; $n_-\le1$ occurs in "
             rf"{neg_le1:.1f}\% of the samples at $n={DE_N[0]}$).  Conditional on $n_+$ the relative bias of "
             rf"$\hat\eta_{{1,E}}$ is exactly $1/(n_+-1)$, and with the binomial law of $n_+$ the exact values for A at "
             rf"$n={ns}$ are a bias of ${ex_b}\%$ and an sd/truth of ${ex_s}$ (bias-corrected rate: bias 0, sd/truth "
             rf"${ex_su}$); at $n={DE_N[0]}$ the Monte Carlo sd is itself imprecise, because the fourth moment of the "
             rf"rate is finite only for $n_+\ge5$.  The median relative bias of $\hat\eta_{{1,E}}$ over all samples, "
             rf"which needs no conditioning, is ${med}\%$ in A and ${med_c}\%$ in C.  "
             rf"Wald intervals are $\hat\eta\pm1.645\,\hat\eta/\sqrt{{n_\pm}}$; exact intervals use $\etaE{{1}}\sum z_i^+\sim\Gamma(n_+,1)$ "
             rf"and, for $\pE$, Clopper--Pearson.  In C each observed move is $Z$ plus $\mathcal N(0,k\sigma_d^2)$ with $k={c['k']}$ "
             rf"trading days and $\sigma_d={100 * c['sigma_d']:.0f}\%$, which adds {100 * c['noise_var_over_m2']:.0f}\% to the second "
             rf"moment; in D the correction subtracts $k\sigma_d^2$ from $m_2=n^{{-1}}\sum x_i^2$ and rescales both rates "
             rf"($m_2-k\sigma_d^2$ is floored at $m_2/4$, which binds in at most {100 * fl_max:.1f}\% of the samples).  "
             rf"AIC $=2k-2\loglik$ with $k=3$ ($\DE$), $2$ (Gaussian), $2$ (Student $t$ with 4 degrees of freedom, location and scale); "
             rf"the Gaussian truth has the same standard deviation as $Z$.  Written by \texttt{{{SCRIPT_TEX}}}; numbers in "
             rf"\texttt{{output/estimation\_mc.json}}.")
    blocks = [dict(colspec="rrrrrrrrrrr", header=hdr, cmidrules=cmid, rows=rows),
              dict(colspec="rrrrrrrrr", header=rows2_hdr, cmidrules=[r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}"],
                   rows=rows2)]
    return _write_blocks("est_delaw.tex", "Monte Carlo behavior of the closed-form estimator of the "
                         "double-exponential announcement law from $n$ announcement returns, with diffusion "
                         "contamination and AIC model selection.", "tab:est-delaw", blocks, notes)


def table_twoexp(te: dict) -> Path:
    header = [["", "", "", "", r"\multicolumn{4}{c}{one quote per expiration (ATM call)}",
               r"\multicolumn{2}{c}{ATM call and put}"],
              ["$\\sigma_J$", "spread", r"$\mathrm{IV}_1$", r"$\mathrm{IV}_2$", r"bias (\%)", r"SE (\%)",
               r"$\hat\sigma_J^2<0$ (\%)", r"bias $\hat\sigma_J$ (pts)", r"SE (\%)", r"$\hat\sigma_J^2<0$ (\%)"]]
    cmid = [r"\cmidrule(lr){5-8}\cmidrule(lr){9-10}"]
    rows = []
    for sJ in TE_SIGJ:
        r = te["results"][f"{sJ:g}"]
        for k, s in enumerate(TE_SPREADS):
            d = r["spreads"][f"{s:g}"]
            q1, q2 = d["1 quote"], d["2 quotes"]
            rows.append([f"{sJ:.2f}" if k == 0 else "", f"{100 * s:.0f}\\%", f"{r['iv1_true']:.4f}" if k == 0 else "",
                         f"{r['iv2_true']:.4f}" if k == 0 else "",
                         f"{100 * q1['sigma_J2']['rel_bias']:+.1f}", f"{100 * q1['sigma_J2']['rel_se']:.1f}",
                         f"{100 * q1['sigma_J2']['share_negative']:.1f}", f"{100 * q1['sigma_J']['bias']:+.2f}",
                         f"{100 * q2['sigma_J2']['rel_se']:.1f}", f"{100 * q2['sigma_J2']['share_negative']:.1f}"])
        if sJ != TE_SIGJ[-1]:
            rows.append("midrule")
    dg = te["design"]
    nf_err = max(abs(te["results"][f"{sJ:g}"]["noise_free_recovery"]["sigma_J2"] - sJ ** 2) for sJ in TE_SIGJ)
    notes = (rf"{te['replications']:,} replications per row.  Two at-the-money expirations $T_1={dg['T1_days']}/252$ and "
             rf"$T_2={dg['T2_days']}/252$, background $\sigma={dg['sigma_bg']:.2f}$, $r={dg['r']:.2f}$, $q=0$, $S_0=K={dg['S0']:.0f}$; "
             rf"true implied variances $\mathrm{{IV}}_i^2=\sigma^2+\sigma_J^2/T_i$.  Each observed mid is the true price times "
             rf"$(1+\epsilon)$ with $\epsilon$ uniform on $\pm$ half the relative spread, independently across expirations; the implied "
             rf"volatility is inverted from the noisy mid and $\hat\sigma_J^2=T_1\mathrm{{IV}}_1^2-T_1(T_2\mathrm{{IV}}_2^2-T_1\mathrm{{IV}}_1^2)/(T_2-T_1)$, "
             rf"which for $T_2=2T_1$ equals $2T_1(\mathrm{{IV}}_1^2-\mathrm{{IV}}_2^2)$.  Bias and standard error (Monte Carlo standard "
             rf"deviation) of $\hat\sigma_J^2$ are in percent of the true $\sigma_J^2$; the bias of $\hat\sigma_J=\sqrt{{\max(\hat\sigma_J^2,0)}}$ "
             rf"is in volatility points (percent per $\sqrt{{\text{{event}}}}$).  ``2 quotes'' averages the implied volatilities of the ATM call "
             rf"and the ATM put, each with its own mid error.  Without noise the decomposition recovers $\sigma_J^2$ with a largest "
             rf"absolute error of {vc.fsci(nf_err, 1)}.  "
             rf"Written by \texttt{{{SCRIPT_TEX}}}; numbers in \texttt{{output/estimation\_mc.json}}.")
    return _dedupe_rules(vc.write_table("est_twoexp.tex", "Two-expiry decomposition of the announcement variance under quote noise.",
                          "tab:est-twoexp", "rrrrrrrrrr", header, rows, notes=notes, size=r"\footnotesize",
                          cmidrules=cmid))


_MINUS = __import__("re").compile(r"(?<![\w$\\{\-])-(?=\d)")


def tabular_minus(lines: Sequence[str]) -> List[str]:
    """Typeset negative numbers inside tabular bodies with a math minus ($-$) instead of a hyphen."""
    out, inside = [], False
    for ln in lines:
        if ln.startswith(r"\begin{tabular}"):
            inside = True
        elif ln.startswith(r"\end{tabular}"):
            inside = False
        elif inside:
            ln = _MINUS.sub("$-$", ln)
        out.append(ln)
    return out


def _dedupe_rules(path: Path) -> Path:
    """vc.write_table puts a rule before the first panel title as well as after the header; keep one.  Negative
    numbers in the table body get a math minus."""
    txt = path.read_text(encoding="utf-8").replace("\\midrule\n\\midrule\n", "\\midrule\n")
    path.write_text("\n".join(tabular_minus(txt.split("\n"))), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------
def fig_threshold(th: dict, log: Log) -> Path:
    plt = vc.setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(vc.FIG_W, 2.9))
    xs = np.arange(len(FIG_LAMS))
    for k, n in enumerate(FIG_N):
        L = th["figure"]["lam_hat"][str(n)]
        m = np.array([d["mean"] for d in L])
        lo = np.array([d["p05"] for d in L])
        hi = np.array([d["p95"] for d in L])
        a1.fill_between(xs, lo, hi, color=vc.COLORS[k], alpha=0.18, lw=0)
        a1.plot(xs, m, marker=vc.MARKERS[k], color=vc.COLORS[k], label=rf"$\hat\lambda$, $n={n}$ (mean, 5-95% band)")
        V = th["figure"]["var_ratio"][str(n)]
        m = np.array([d["mean"] for d in V])
        lo = np.array([d["p05"] for d in V])
        hi = np.array([d["p95"] for d in V])
        a2.fill_between(xs, lo, hi, color=vc.COLORS[k], alpha=0.18, lw=0)
        a2.plot(xs, m, marker=vc.MARKERS[k], color=vc.COLORS[k], label=rf"$n={n}$")
    a1.plot(xs, FIG_LAMS, ":", color="black", lw=1.0, label=r"truth $\hat\lambda=\lambda$")
    a1.set_ylim(0, 1.0)
    a1.set_xticks(xs)
    a1.set_xticklabels([f"{v:g}" for v in FIG_LAMS])
    a1.set_xlabel(r"true jump intensity $\lambda$ (per trading day)")
    a1.set_ylabel(r"$\hat\lambda$ = share of days flagged (per day)")
    a1.set_title("(a) estimated against true intensity", loc="left")
    a1.legend(loc="upper left", fontsize=6.5)
    a2.axhline(1.0, color="black", ls=":", lw=1.0, label="truth (ratio 1)")
    a2.set_xticks(xs)
    a2.set_xticklabels([f"{v:g}" for v in FIG_LAMS])
    a2.set_xlabel(r"true jump intensity $\lambda$ (per trading day)")
    a2.set_ylabel("model total variance / true variance")
    a2.set_title("(b) variance handed to the pricer", loc="left")
    a2.legend(loc="upper right", fontsize=6.5)
    return vc.save_fig(fig, "fig_est_threshold.pdf", log)


def fig_delaw(de: dict, log: Log) -> Path:
    plt = vc.setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(vc.FIG_W, 2.9))
    ns = np.array(DE_N_FIG, float)
    F = de["figure"]["clean"]
    get = lambda key: np.array([F[str(int(n))][key] for n in ns])  # noqa: E731
    b1 = 100 * get("eta1_rel_bias_given_k2")
    a1.plot(ns, b1, marker="o", ls="none", color=vc.COLORS[0], label=r"$\hat\eta_{1,E}$, mean | $n_+\geq2$")
    a1.plot(ns, 100 * get("eta1_rel_bias_exact_given_k2"), ls="-", lw=1.0, color=vc.COLORS[0],
            label=r"$\hat\eta_{1,E}$, exact")
    a1.plot(ns, 100 * get("eta2_rel_bias_given_k2"), marker="s", ls="none", color=vc.COLORS[1],
            label=r"$\hat\eta_{2,E}$, mean | $n_-\geq2$")
    a1.plot(ns, 100 * get("eta2_rel_bias_exact_given_k2"), ls="-", lw=1.0, color=vc.COLORS[1],
            label=r"$\hat\eta_{2,E}$, exact")
    a1.plot(ns, 100 * get("eta1_rel_bias_median"), marker="v", mfc="white", ls="-.", color=vc.COLORS[0],
            label=r"$\hat\eta_{1,E}$, median")
    a1.plot(ns, 100 * get("eta1_u_rel_bias_given_k2"), marker="o", mfc="white", ls="--", color=vc.COLORS[0],
            label=r"$\tilde\eta_{1,E}$, mean | $n_+\geq2$")
    a1.plot(ns, 100 * get("sdZ_rel_bias"), marker="D", color=vc.COLORS[2], label=r"$\widehat{\mathrm{sd}}(Z)$")
    a1.plot(ns, 100 * get("sigmaJ2_rel_bias"), marker="^", color=vc.COLORS[3], label=r"$\hat\sigma_J^2$")
    a1.axhline(0, color="black", ls=":", lw=1.0)
    a1.set_xscale("log")
    vc.plain_log_ticks(a1, ns, "x", "{:.0f}")
    a1.set_xlabel("number of announcement returns $n$")
    a1.set_ylabel("relative bias (percent of truth)")
    a1.set_title("(a) bias", loc="left")
    a1.set_ylim(-6, 1.15 * float(np.nanmax(b1)))
    a1.legend(loc="upper right", fontsize=5.6, ncol=2, handlelength=1.6, columnspacing=0.8)
    a2.plot(ns, 100 * get("eta1_cov_wald"), marker="o", color=vc.COLORS[0], label=r"$\eta_{1,E}$, Wald")
    a2.plot(ns, 100 * get("eta1_cov_exact"), marker="o", mfc="white", ls="--", color=vc.COLORS[0], label=r"$\eta_{1,E}$, exact")
    a2.plot(ns, 100 * get("eta2_cov_wald"), marker="s", color=vc.COLORS[1], label=r"$\eta_{2,E}$, Wald")
    a2.plot(ns, 100 * get("eta2_cov_exact"), marker="s", mfc="white", ls="--", color=vc.COLORS[1], label=r"$\eta_{2,E}$, exact")
    a2.plot(ns, 100 * get("p_cov_wald"), marker="D", color=vc.COLORS[2], label=r"$p_E$, Wald")
    a2.plot(ns, 100 * get("p_cov_exact"), marker="D", mfc="white", ls="--", color=vc.COLORS[2],
            label="$p_E$, Clopper–Pearson")
    a2.axhline(90, color="black", ls=":", lw=1.0, label="nominal 90")
    a2.set_xscale("log")
    vc.plain_log_ticks(a2, ns, "x", "{:.0f}")
    a2.set_xlabel("number of announcement returns $n$")
    a2.set_ylabel(r"coverage of the 90% interval (percent)")
    a2.set_title("(b) coverage", loc="left")
    a2.set_ylim(60, 99)
    a2.legend(loc="lower right", fontsize=5.6, ncol=2, handlelength=1.6, columnspacing=0.8)
    return vc.save_fig(fig, "fig_est_delaw.pdf", log)


# ----------------------------------------------------------------------------------------------------------------
# JSON
# ----------------------------------------------------------------------------------------------------------------
def _rmse(d: Optional[dict], truth: float, rel: bool = True) -> Optional[float]:
    """Root-mean-square error from a ``summ`` block (mean and sd over the finite estimates)."""
    if not d or d.get("mean") is None or d.get("sd") is None:
        return None
    r = math.sqrt((d["mean"] - truth) ** 2 + d["sd"] ** 2)
    return r / abs(truth) if (rel and truth) else r


def rmse_summary(th: dict, mle: Optional[dict], de: dict, te: dict) -> dict:
    """RMSE of every estimator studied (relative to the truth where the truth is non-zero), from the stored
    means and Monte Carlo standard deviations."""
    out: dict = {"definition": "sqrt((mean - truth)^2 + sd^2) over the finite estimates; divided by |truth| "
                               "('rel') when the truth is non-zero",
                 "threshold": {}, "mle": {}, "delaw": {}, "twoexp": {}}
    kt = KOU_TRUTH
    for n in TH_N:
        g, k = th["results"]["gauss"][str(n)], th["results"]["kou"][str(n)]
        out["threshold"][str(n)] = {
            "gauss": dict(lam_abs=_rmse(g["lam"], 0.0, rel=False), sigma_rel=_rmse(g["sigma"], GAUSS_SD * SQ252),
                          var_ratio_abs=_rmse(g["var_ratio"], 1.0, rel=False)),
            "kou": dict(lam_rel=_rmse(k["lam"], kt["lam_day"]), eta1_rel=_rmse(k["eta1"], kt["eta1"]),
                        eta2_rel=_rmse(k["eta2"], kt["eta2"]), p_rel=_rmse(k["p"], kt["p"]),
                        sigma_rel=_rmse(k["sigma"], kt["sigma"]), var_ratio_abs=_rmse(k["var_ratio"], 1.0, rel=False))}
    if mle:
        for n in MLE_N:
            P = mle["kou"][str(n)]["params"]
            out["mle"][str(n)] = {nm: _rmse(P[nm], P[nm]["truth"]) for nm in ("sigma", "lam", "p", "eta1", "eta2")}
            dv = mle["kou"][str(n)]["derived"]
            out["mle"][str(n)]["total_vol"] = _rmse(dv["total_vol_annual"], dv["total_vol_annual"]["truth"])
            out["mle"][str(n)]["jump_share_abs"] = _rmse(dv["jump_var_share"], dv["jump_var_share"]["truth"], rel=False)
    out["delaw_rate_definition"] = ("rates (eta1, eta2, corrected and contaminated variants): RMSE relative to the "
                                    "truth over the samples with n+- >= 3 (the unconditional RMSE is infinite, "
                                    "delaw.moments_note); '_exact' entries are the exact conditional values for "
                                    "clean data")
    for n in DE_N:
        c, cc = de["clean"][str(n)], de["contaminated"][str(n)]
        out["delaw"][str(n)] = dict(
            eta1_given_k3=c["eta1"]["rmse_over_truth_given_k3"], eta2_given_k3=c["eta2"]["rmse_over_truth_given_k3"],
            eta1_given_k3_exact=c["eta1"]["exact"]["rmse_over_truth_given_k3"],
            eta2_given_k3_exact=c["eta2"]["exact"]["rmse_over_truth_given_k3"],
            eta1_unbiased_given_k3=c["eta1"]["unbiased"]["rmse_over_truth_given_k3"],
            eta1_unbiased_given_k3_exact=c["eta1"]["unbiased"]["exact"]["rmse_over_truth_given_k3"],
            sdZ=_rmse(c["sdZ"], c["sdZ"]["truth"]), sigmaJ2=_rmse(c["sigmaJ2_rms"], c["sigmaJ2_rms"]["truth"]),
            p_abs=_rmse(c["p"], c["p"]["truth"], rel=False),
            contaminated_eta1_naive_given_k3=cc["eta1"]["rmse_over_truth_given_k3"],
            contaminated_eta1_corrected_given_k3=cc["corrected"]["eta1"]["rmse_over_truth_given_k3"],
            contaminated_sdZ_naive=_rmse(cc["sdZ"], cc["sdZ"]["truth"]),
            contaminated_sdZ_corrected=_rmse(cc["corrected"]["sdZ"], cc["corrected"]["sdZ"]["truth"]),
            contaminated_sigmaJ2_naive=_rmse(cc["naive_sigmaJ2"], cc["naive_sigmaJ2"]["truth"]),
            contaminated_sigmaJ2_corrected=_rmse(cc["corrected"]["sigmaJ2"], cc["corrected"]["sigmaJ2"]["truth"]))
    for sJ in TE_SIGJ:
        r = te["results"][f"{sJ:g}"]
        out["twoexp"][f"{sJ:g}"] = {}
        for s in TE_SPREADS:
            q = r["spreads"][f"{s:g}"]
            out["twoexp"][f"{sJ:g}"][f"{s:g}"] = {
                lab: dict(sigma_J2_rel=_rmse(q[lab]["sigma_J2"], sJ ** 2), sigma_J_abs=_rmse(q[lab]["sigma_J"], sJ, rel=False))
                for lab in ("1 quote", "2 quotes")}
    return out


def _notes(th: dict, mle: Optional[dict], de: dict, te: dict) -> List[str]:
    """Plain-language summary of the findings, every number taken from the result dictionaries."""
    g = th["results"]["gauss"]
    lim = th["gaussian_null_limits"]
    k = th["results"]["kou"]
    a = th["results"]["announce"][str(ANN_N_GAUSS + ANN_N_EVENTS)]
    notes = [
        f"THRESHOLD (i): on Gaussian returns without jumps the rule reports lambda_hat = {g['80']['lam']['mean']:.3f} per day "
        f"at n = 80 (5-95%: {g['80']['lam']['p05']:.3f}-{g['80']['lam']['p95']:.3f}) and {g['2520']['lam']['mean']:.3f} at n = 2520, "
        f"i.e. the analytic limit 2(1 - Phi(1)) = {lim['lam_per_day']:.4f} ('one jump every {lim['one_jump_every_days']:.2f} days' "
        f"with zero jumps, {lim['lam_per_year']:.1f} per year); eta_hat -> {lim['eta']:.1f} = {lim['eta_times_sigma_annual']:.2f}/sigma, "
        f"so the 'mean jump size' 1/eta is {lim['mean_flagged_size_over_sigma_d']:.3f} daily standard deviations whatever the data; "
        f"the pricer is handed {g['2520']['var_ratio']['mean']:.2f} times the true variance (volatility x{g['2520']['vol_ratio']['mean']:.2f}) "
        f"because sigma_hat already contains all the variance and the jump component is added on top (double counting).",
        f"THRESHOLD (ii): on true Kou data (lambda = {KOU_TRUTH['lam_day']}/day) the rule reports lambda_hat = "
        f"{k['2520']['lam']['mean']:.3f} at n = 2520, eta1_hat = {k['2520']['eta1']['mean']:.1f} (truth {KOU_TRUTH['eta1']:g}), "
        f"eta2_hat = {k['2520']['eta2']['mean']:.1f} (truth {KOU_TRUTH['eta2']:g}), sigma_hat = {k['2520']['sigma']['mean']:.3f} "
        f"(truth {KOU_TRUTH['sigma']:.2f}; sigma_hat estimates the total volatility "
        f"{th['designs']['kou']['true_total_vol_annual']:.4f}), variance ratio {k['2520']['var_ratio']['mean']:.2f}.",
        f"THRESHOLD (iii): with {ANN_N_GAUSS} Gaussian days and {ANN_N_EVENTS} scheduled announcement jumps the rule reports "
        f"lambda_hat = {a['lam']['mean']:.3f} per day [{a['lam']['p05']:.3f}, {a['lam']['p95']:.3f}] although there are no "
        f"Poisson jumps; {100 * a['share_flagged_that_are_events']:.0f}% of the flagged days are announcement days, "
        f"{100 * a['share_events_flagged']:.0f}% of the announcement days are flagged and "
        f"{100 * a['share_gauss_days_flagged']:.0f}% of the ordinary days are flagged.",
    ]
    for n in FIG_N:
        L = [d["mean"] for d in th["figure"]["lam_hat"][str(n)]]
        V = [d["mean"] for d in th["figure"]["var_ratio"][str(n)]]
        mono = bool(np.all(np.diff(L) > 0))
        notes.append(
            f"THRESHOLD figure, n = {n}: true lambda per day " + ", ".join(f"{v:g}" for v in FIG_LAMS) +
            " -> mean lambda_hat " + ", ".join(f"{v:.3f}" for v in L) +
            f" (range {min(L):.3f}-{max(L):.3f}; {'increasing' if mono else 'not monotone'} in the truth); mean variance "
            "ratio " + ", ".join(f"{v:.2f}" for v in V) + ".")
    if mle:
        for n in MLE_N:
            d = mle["kou"][str(n)]
            P = d["params"]
            notes.append(
                f"MLE n = {n}: median (5-95%) sigma {P['sigma']['p50']:.4f} ({P['sigma']['p05']:.4f}-{P['sigma']['p95']:.4f}), "
                f"lambda {P['lam']['p50']:.1f} ({P['lam']['p05']:.1f}-{P['lam']['p95']:.1f}) per year vs 75.6, "
                f"p {P['p']['p50']:.3f} ({P['p']['p05']:.3f}-{P['p']['p95']:.3f}), eta1 {P['eta1']['p50']:.1f} ({P['eta1']['p05']:.1f}-{P['eta1']['p95']:.1f}), "
                f"eta2 {P['eta2']['p50']:.1f} ({P['eta2']['p05']:.1f}-{P['eta2']['p95']:.1f}); median SE/truth: sigma "
                f"{P['sigma']['median_se_over_truth']}, lambda {P['lam']['median_se_over_truth']}, eta1 {P['eta1']['median_se_over_truth']}, "
                f"eta2 {P['eta2']['median_se_over_truth']}; jump share of variance median {d['derived']['jump_var_share']['p50']:.3f} "
                f"(truth {d['derived']['jump_var_share']['truth']:.3f}); total volatility median {d['derived']['total_vol_annual']['p50']:.4f} "
                f"(truth {d['derived']['total_vol_annual']['truth']:.4f}); Hessian invertible {100 * d['diagnostics']['share_hessian_ok']:.1f}% "
                f"(sigma_hat at its lower bound {SIG_LO} in {100 * d['diagnostics']['share_at_sigma_lower_bound']:.1f}%, any "
                f"estimate on a bound in {100 * d['diagnostics'].get('share_any_bound', float('nan')):.1f}%; a Hessian is not "
                f"computed on a bound); "
                f"all four starts within 1 log-lik unit in {100 * d['diagnostics']['share_all_starts_within_1_loglik']:.0f}% of samples.")
        for n in RIDGE_N:
            d = mle["ridge"][str(n)]
            notes.append(
                f"MLE ridge, jump-free n = {n}: lambda_hat median {d['lam']['p50']:.3g} per year (5-95%: {d['lam']['p05']:.3g}-{d['lam']['p95']:.3g}); "
                f"at the lambda bound in {100 * d['share_at_lam_bound']:.0f}%, lambda_hat > 252 in {100 * d['share_lam_gt_252']:.0f}%, "
                f"< 1 in {100 * d['share_lam_lt_1']:.0f}%; jump share of variance median {d['jump_var_share']['p50']:.3f} "
                f"({d['jump_var_share']['p05']:.3f}-{d['jump_var_share']['p95']:.3f}); total volatility / truth median "
                f"{d['total_vol_over_true']['p50']:.4f}; LR statistic 2(l_Kou - l_Gauss) median {d['lr_vs_gaussian']['p50']:.2f} "
                f"(below 2 in {100 * d['share_lr_lt_2']:.0f}%): the total variance is identified, its split is not.")
        if mle.get("profile"):
            pr = mle["profile"]
            notes.append("MLE profile (jump-free, n = 2520): with lambda fixed at " + ", ".join(f"{l:g}" for l in pr["lams_per_year"]) +
                         " per year the median excess of -loglik over the Gaussian fit is " +
                         ", ".join(f"{v:+.2f}" for v in pr["nll_minus_gauss_median"]) +
                         f"; median range over the grid {pr['range_of_profile_median']:.2f} log-lik units (flat ridge).")
    for n in DE_N:
        d = de["clean"][str(n)]
        c = de["contaminated"][str(n)]
        aic = de["aic"][str(n)]
        e1, u1 = d["eta1"], d["eta1"]["unbiased"]
        notes.append(
            f"DE LAW n = {n} (rates: the unconditional mean and variance are infinite, P(n+ <= 1) = "
            f"{100 * e1['exact']['P_k_le_1']:.2f}% and P(n+ <= 2) = {100 * e1['exact']['P_k_le_2']:.2f}%; do not quote an "
            f"unconditional mean, sd or RMSE of a rate): relative bias of eta1 given n+ >= 2 "
            f"{100 * e1['rel_bias_given_k2']:+.1f}% (exact {100 * e1['exact']['rel_bias_given_k2']:+.1f}%), median relative "
            f"bias {100 * e1['rel_bias_median']:+.1f}%, sd/truth given n+ >= 3 {e1['sd_over_truth_given_k3']:.2f} (exact "
            f"{e1['exact']['sd_over_truth_given_k3']:.2f}); eta2 given n- >= 2 {100 * d['eta2']['rel_bias_given_k2']:+.1f}% "
            f"(exact {100 * d['eta2']['exact']['rel_bias_given_k2']:+.1f}%); the (n+ - 1) correction removes the bias given "
            f"n+ >= 2 ({100 * u1['rel_bias_given_k2']:+.1f}%/{100 * d['eta2']['unbiased']['rel_bias_given_k2']:+.1f}%, exact 0) "
            f"and has sd/truth given n+ >= 3 {u1['sd_over_truth_given_k3']:.2f} (exact {u1['exact']['sd_over_truth_given_k3']:.2f}), "
            f"but its median relative bias is {100 * u1['rel_bias_median']:+.1f}%; sd(Z) from the fitted law "
            f"{100 * d['sdZ']['rel_bias']:+.1f}%; sigma_J^2 = mean z^2 bias {100 * d['sigmaJ2_rms']['rel_bias']:+.1f}% with sd/truth "
            f"{d['sigmaJ2_rms']['mc_sd_over_truth']:.2f}; coverage eta1 Wald {100 * d['eta1']['coverage_wald_90']:.1f}%, exact "
            f"{100 * d['eta1']['coverage_exact_90']:.1f}%, p exact {100 * d['p']['coverage_exact_90']:.1f}%, p Wald "
            f"{100 * d['p']['coverage_wald_90']:.1f}%; n+ <= 1 in {100 * d['eta1']['share_k_le_1']:.1f}% of the samples.  "
            f"Contaminated (rates given n+- >= 2): naive eta1 "
            f"{100 * c['eta1']['rel_bias_given_k2']:+.1f}%, eta2 {100 * c['eta2']['rel_bias_given_k2']:+.1f}%, sd(Z) {100 * c['sdZ']['rel_bias']:+.1f}%, "
            f"sigma_J^2 {100 * c['naive_sigmaJ2']['rel_bias']:+.1f}%; corrected eta1 {100 * c['corrected']['eta1']['rel_bias_given_k2']:+.1f}%, "
            f"eta2 {100 * c['corrected']['eta2']['rel_bias_given_k2']:+.1f}%, sd(Z) {100 * c['corrected']['sdZ']['rel_bias']:+.1f}%, sigma_J^2 "
            f"{100 * c['corrected']['sigmaJ2']['rel_bias']:+.1f}%.  AIC picks DE/Gauss/t4: truth DE {100 * aic['DE']['DE']:.1f}/"
            f"{100 * aic['DE']['Gaussian']:.1f}/{100 * aic['DE']['t4']:.1f}%; truth Gaussian {100 * aic['Gaussian']['DE']:.1f}/"
            f"{100 * aic['Gaussian']['Gaussian']:.1f}/{100 * aic['Gaussian']['t4']:.1f}%.")
    for sJ in TE_SIGJ:
        r = te["results"][f"{sJ:g}"]
        parts = []
        for s in TE_SPREADS:
            q = r["spreads"][f"{s:g}"]["1 quote"]["sigma_J2"]
            q2 = r["spreads"][f"{s:g}"]["2 quotes"]["sigma_J2"]
            parts.append(f"spread {100 * s:.0f}%: bias {100 * q['rel_bias']:+.1f}%, SE {100 * q['rel_se']:.0f}% of truth, "
                         f"negative {100 * q['share_negative']:.1f}% (2 quotes: SE {100 * q2['rel_se']:.0f}%, negative "
                         f"{100 * q2['share_negative']:.1f}%)")
        notes.append(f"TWO-EXPIRY sigma_J = {sJ:.2f} (IV1 {r['iv1_true']:.4f}, IV2 {r['iv2_true']:.4f}): " + "; ".join(parts) + ".")
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="smoke test with few replications")
    ap.add_argument("--workers", type=int, default=max(1, min(3, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--skip-mle", action="store_true", help="skip study (b) (reuse the previous JSON if present)")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop submitting MLE fits after this many minutes (resumable; exit status 3 if incomplete)")
    ap.add_argument("--tables-only", action="store_true",
                    help="re-render the tables and figures from output/estimation_mc.json without simulating")
    args = ap.parse_args()
    if args.tables_only:
        J = vc.load_json(JSON_PATH)
        if not J:
            sys.exit("output/estimation_mc.json not found")
        lg = Log(LOG_PATH.with_name("estimation_mc_tables_log.txt"))
        for p in (table_threshold(J["threshold"]), table_twoexp(J["twoexp"]), table_delaw(J["delaw"])):
            lg(f"  wrote {p.relative_to(vc.PAPER)}")
        if J.get("mle"):
            lg(f"  wrote {table_mle(J['mle']).relative_to(vc.PAPER)}")
        fig_threshold(J["threshold"], lg)
        fig_delaw(J["delaw"], lg)
        J["rmse"] = rmse_summary(J["threshold"], J.get("mle"), J["delaw"], J["twoexp"])
        # the definition strings are code constants: refresh them (a wording change does not touch a result)
        defs = {"threshold": THRESHOLD_DEF, "mle": MLE_DEF, "delaw": DELAW_DEF, "twoexp": TWOEXP_DEF}
        if isinstance(J.get("definitions"), dict):
            J["definitions"].update(defs)
        for k, v in defs.items():
            if isinstance(J.get(k), dict) and "definition" in J[k]:
                J[k]["definition"] = v
        JSON_PATH.write_text(json.dumps(vc._jsonable(J), indent=1), encoding="utf-8")
        lg(f"  added the RMSE block to {JSON_PATH.relative_to(vc.PAPER)}")
        return
    log = Log(LOG_PATH)
    log(f"estimate_mc.py  seed={SEED}  fast={args.fast}  workers={args.workers}  python {sys.version.split()[0]}  "
        f"numpy {np.__version__}")
    scale = 0.02 if args.fast else 1.0
    th_reps = 100 if args.fast else 2000
    de_reps = 400 if args.fast else DE_REPS
    te_reps = 200 if args.fast else TE_REPS
    t_start = time.perf_counter()
    deadline = None if args.max_minutes is None else t_start + 60.0 * args.max_minutes
    mle = None
    if args.skip_mle:
        prev = vc.load_json(JSON_PATH)
        if prev and prev.get("mle"):
            mle = prev["mle"]
            log("  (b) skipped; reusing the MLE results of the previous run")
    else:
        mle = run_mle(scale, args.workers, log, nm_maxiter=1500 if args.fast else 3000, deadline=deadline)
        if mle is None:
            log(f"incomplete: re-invoke the same command to continue (runtime {time.perf_counter() - t_start:.0f} s)")
            LOG_PATH.with_name(LOG_PATH.stem + "_partial.txt").write_text("\n".join(log.lines) + "\n",
                                                                         encoding="utf-8")
            sys.exit(EXIT_INCOMPLETE)
    rng = np.random.default_rng(SEED)
    th = run_threshold(rng, th_reps, log)
    de = run_delaw(np.random.default_rng(SEED + 2), de_reps, log)
    te = run_twoexp(np.random.default_rng(SEED + 3), te_reps, log)

    log.section("tables and figures")
    paths = [table_threshold(th), table_twoexp(te), table_delaw(de)]
    if mle:
        paths.append(table_mle(mle))
    for p in paths:
        log(f"  wrote {p.relative_to(vc.PAPER)}")
    fig_threshold(th, log)
    fig_delaw(de, log)

    data = {
        "script": SCRIPT, "seed": SEED, "fast": args.fast, "workers": args.workers,
        "runtime_s": time.perf_counter() - t_start,
        "written": {"tables": ["tables/est_threshold.tex", "tables/est_mle.tex", "tables/est_delaw.tex",
                               "tables/est_twoexp.tex"],
                    "figures": ["figures/fig_est_threshold.pdf", "figures/fig_est_delaw.pdf"],
                    "labels": {"tab:est-threshold": "tables/est_threshold.tex", "tab:est-mle": "tables/est_mle.tex",
                               "tab:est-delaw": "tables/est_delaw.tex", "tab:est-twoexp": "tables/est_twoexp.tex",
                               "fig:est-threshold": "figures/fig_est_threshold.pdf",
                               "fig:est-delaw": "figures/fig_est_delaw.pdf"}},
        "definitions": {"threshold": THRESHOLD_DEF, "mle": MLE_DEF, "delaw": DELAW_DEF, "twoexp": TWOEXP_DEF},
        "units": "lambda per trading day in the threshold study (share of days flagged) and per year in the MLE "
                 "study (truth 0.3/day = 75.6/year); sigma per sqrt-year; announcement rates eta per unit log return; "
                 "sigma_J per sqrt-event",
        "threshold": th, "mle": mle, "delaw": de, "twoexp": te,
    }
    data["notes"] = _notes(th, mle, de, te)
    data["rmse"] = rmse_summary(th, mle, de, te)
    JSON_PATH.write_text(json.dumps(vc._jsonable(data), indent=1), encoding="utf-8")
    log(f"  wrote {JSON_PATH.relative_to(vc.PAPER)}")
    log(f"total runtime {time.perf_counter() - t_start:.0f} s")
    log.save()


if __name__ == "__main__":
    main()
