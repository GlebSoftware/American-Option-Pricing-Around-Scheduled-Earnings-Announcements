"""results_amcal.py -- post-freeze exploratory analysis: a consistent American calibration of Kou-SEJ-Q.

Status.  NOT pre-registered.  Written after the holdout had been priced and analyzed (results_price.py,
results_analysis.py); it changes no price of results_price.py, no statistic of results_analysis.py and no P1-P8
verdict, and neither of those scripts is edited or imported for anything but its own functions.

Why.  The frozen Kou-SEJ-Q is calibrated so that its EUROPEAN prices reproduce the European-inverted implied
volatilities of the American at-the-money quotes of the decomposition pair; the frozen Kou-SEJ-Q-Am then adds the
finite-difference early-exercise premium (EEP) to that European price.  The market IVs already contain the premium
of the American quotes, so at the money the premium is counted twice (results_analysis.py, Table res-eep).

What, on the events of the stratified 10% American subsample of the frozen pricing (fd_sub of
data/derived/results_priced.parquet; the events with a Kou-SEJ-Q calibration):
  Kou-SEJ-Q-AmCal  announcement shape exactly as Kou-SEJ-Q (the firm's sign-split shape, else the pooled shape of the
                   calendar quarter, else symmetric; recent_price.scaled_law), background volatility (calendar clock,
                   sigma_eff = sigma_cal sqrt((DTE/365)/T)) and announcement variance chosen by least squares so that
                   the AMERICAN model's at-the-money implied volatilities of the two pair expirations equal the
                   market's.  Model and market prices go through the same transformation: Black-Scholes European
                   inversion at S_pre, r_1m, q of the expiration, T in trading years; per expiration the mean of the
                   call and put IVs that are valid in the market (the targets of the frozen calibration).
                   American price = the construction of the frozen Kou-SEJ-Q-Am: COS European price + EEP with
                   EEP = FD American - FD European on the same grid (kousej.fd.price_fd, Grid(400, 200), Ikonen-
                   Toivanen, Rannacher start), for puts and for calls whose life holds an ex-dividend date (q > 0);
                   other calls are European (no early exercise without dividends).
                   Solver: a fixed point on the premium.  Given the EEP of the current parameters, the two-parameter
                   least-squares problem with COS prices plus that EEP is solved (scipy least_squares with the
                   settings of results_price.calib_q_main), the EEP is recomputed at the new parameters, and so on
                   until the American residual (EEP recomputed) is below FP_TOL or the parameters move by less than
                   FP_DTH, at most FP_MAXIT times.  When the American residual still exceeds CALIB_TOL, a direct
                   least-squares polish with the FD premium inside the residual follows (finite-difference Jacobian,
                   POLISH_DIFF_STEP, POLISH_MAX_NFEV), and the better of the two is kept.  Start: the frozen
                   Kou-SEJ-Q parameters.  Every kept quote of the event is then priced American with the calibrated
                   parameters (COS + EEP, as the frozen Kou-SEJ-Q-Am).
  Kou-SEJ-Q-deAm   the de-Americanized alternative: every market ATM mid of the pair is inverted with the American
                   Black-Scholes model (the binomial control variate of CRR-HV, BS + CRR_am - CRR_eu with 500 steps;
                   calls without a dividend are European, so their European IV is used) to a European-equivalent IV;
                   the European Kou-SEJ-Q is calibrated to those IVs by results_price.calib_q_main (COS, the frozen
                   routine); every quote is then priced American (COS + EEP) with those parameters.
Evaluation: the American sample of results_analysis.py (common-sample quotes of the subsample events with a
Kou-SEJ-Q-Am price), restricted to quotes where both new models have an IV; errors model minus market in IV points
(IV difference, the descriptive metric of res-eep) and, in the JSON, the pre-registered vega-scaled error; per-event
RMSE and mean error averaged over events; 90% intervals from the event bootstrap of results_analysis.Sample (same
seed and draws as Table res-eep).  Checks: shape and target reconstruction against the frozen calibration, COS
re-pricing of the frozen Kou-SEJ-Q, re-computation of the frozen EEP on a few events, the calibrated American ATM
IVs against the priced quotes at the ATM strikes, the finer FD grids (800, 400) and (1600, 800) on a few events, and
the reproduction of the frozen Table res-eep numbers on this sample.  The statements of the subsection in
sections/F_results.tex (Appendix F) and of its summary in sections/08_results.tex that are made in words are
checked at the end; the script stops if one no longer holds.

Engineering.  Events are priced in chunks of CHUNK_EVENTS by up to --workers (<= 8) processes; each chunk is written
to data/derived/_amcal_chunks/ under a hash of PRICING_VERSION, the settings and the two input files, and skipped
when present, so the script can be re-invoked until done (--max-minutes stops submitting new chunks).  After a
complete assembly the chunk folder is removed (--keep-chunks keeps it).

Outputs
  data/derived/results_amcal.parquet   one row per kept quote of the subsample events: identifiers, market fields,
                                       the frozen Kou-SEJ-Q / Kou-SEJ-Q-Am prices, P_/IV_/Peu_/EEP_ of
                                       Kou-SEJ-Q-AmCal and Kou-SEJ-Q-deAm, and the calibrated parameters per event
  tables/res_amcal.tex                 errors by |delta| bin for puts and calls, development / holdout
  tables/amcal_macros.tex              \\Amc... macros for the text (letters only; checked for clashes)
  output/results_amcal.json            settings, inputs, calibration summary, checks, every statistic, statements
Run (from the paper folder):
  python code/scripts/results_amcal.py [--workers 8] [--max-minutes M] [--stage all|price|check|analyze]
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
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares, brentq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd, CODE_DIR  # noqa: E402,F401
from kousej.model import Kou, ScheduledJump, KouSEJ  # noqa: E402
from kousej import price_european_cos  # noqa: E402
from kousej.fd import price_fd, Option, Grid  # noqa: E402

from results_price import (ivinv, cos_vec, calib_q_main, crr_vec, COS_N, COS_L, CAL_YEAR, CRR_STEPS,  # noqa: E402
                           FD_GRID as FD_GRID_FROZEN, CALIB_TOL as CALIB_TOL_FROZEN, spec_hash)
from recent_price import scaled_law  # noqa: E402

# ------------------------------------------------------------------------------------------------ settings
PRICING_VERSION = "amcal-1"
SEED = 20261014
FD_GRID = tuple(FD_GRID_FROZEN)          # (400, 200), the grid of the frozen Kou-SEJ-Q-Am
CHECK_GRIDS = [(800, 400), (1600, 800)]  # finer grids of the check on a few events
N_CHECK_PER_SPLIT = 4
CALIB_TOL = CALIB_TOL_FROZEN             # 1e-4 in IV units: the calibration counts as exact below this
FP_TOL = 1e-6                            # fixed point stops when the American residual is below this (IV units)
FP_DTH = 1e-7                            # ... or when the log parameters move by less than this
FP_MAXIT = 12
LSQ_MAX_NFEV = 200                       # the COS subproblem (as results_price.CALIB_MAX_NFEV)
POLISH_MAX_NFEV = 30
POLISH_DIFF_STEP = 1e-4
DEAM_BRACKET = (0.01, 5.0)               # American Black-Scholes IV bracket of the de-Americanization
CHUNK_EVENTS = 25
NEW = ["Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm"]
TABLE_MODELS = ["Kou-SEJ-Q", "Kou-SEJ-Q-Am", "Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm", "CRR-HV"]
TABLE_LABEL = {"Kou-SEJ-Q": "Kou-SEJ-Q (European)", "Kou-SEJ-Q-Am": "Kou-SEJ-Q-Am (frozen)",
               "Kou-SEJ-Q-AmCal": "Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm": "Kou-SEJ-Q-deAm", "CRR-HV": "CRR-HV"}
MTAG = {"Kou-SEJ-Q": "KouQ", "Kou-SEJ-Q-Am": "KouQAm", "Kou-SEJ-Q-AmCal": "AmCal", "Kou-SEJ-Q-deAm": "deAm",
        "CRR-HV": "CRRHV"}
KEYS = ["event_id", "expiration", "call_put", "strike"]

ROOT = kd.PAPER_DIR
DER, OUT, TAB = kd.DATA_DERIVED, kd.OUTPUT_DIR, kd.TABLES_DIR
F_PRICED = DER / "results_priced.parquet"
F_EVOUT = DER / "results_events.parquet"
F_SUMMARY = OUT / "results_summary.json"
F_FREEZE = OUT / "spec_freeze.json"
F_OUT = DER / "results_amcal.parquet"
F_JSON = OUT / "results_amcal.json"
F_TABLE = TAB / "res_amcal.tex"
F_MACROS = TAB / "amcal_macros.tex"
CHUNKS = DER / "_amcal_chunks"
SCRIPT = Path(__file__).resolve()
HEADER = "% Written by code/scripts/results_amcal.py -- do not edit by hand."

SETTINGS = dict(
    status="post-freeze exploratory analysis; not pre-registered; changes no frozen price, statistic or verdict",
    pricing_version=PRICING_VERSION, seed=SEED, fd_grid=list(FD_GRID), check_grids=[list(g) for g in CHECK_GRIDS],
    n_check_events_per_split=N_CHECK_PER_SPLIT, calib_tol=CALIB_TOL, fp_tol=FP_TOL, fp_dth=FP_DTH,
    fp_maxit=FP_MAXIT, lsq_max_nfev=LSQ_MAX_NFEV, polish_max_nfev=POLISH_MAX_NFEV,
    polish_diff_step=POLISH_DIFF_STEP, deam_bracket=list(DEAM_BRACKET), crr_steps=CRR_STEPS,
    cos_terms=COS_N, cos_truncation_L=COS_L, chunk_events=CHUNK_EVENTS,
    universe="events with fd_sub (stratified 10% subsample of the frozen pricing) and a Kou-SEJ-Q calibration; "
             "every kept quote of those events",
    american_price="COS European + (FD American - FD European) on Grid(400, 200) for puts and calls with q > 0; "
                   "other calls European (the construction of the frozen Kou-SEJ-Q-Am)",
    amcal_targets="per pair expiration the mean of the European-inverted IVs (S_pre, r_1m, q of the expiration, T "
                  "trading years) of the market ATM call and put mids valid in the market (the frozen targets); the "
                  "model side: the same inversion of the American model prices of the same kinds",
    amcal_params="log background sigma (calendar clock), log announcement variance; shape exactly as Kou-SEJ-Q",
    amcal_solver="fixed point on the EEP with the COS least-squares subproblem, then a direct least-squares polish "
                 "with the FD premium inside the residual when the American residual exceeds calib_tol",
    deam_targets="American Black-Scholes IV (CRR control variate, crr_steps) of each market ATM mid; calls with q = 0 "
                 "use the European IV (American = European); per expiration the mean over valid kinds",
    deam_calibration="results_price.calib_q_main (European COS) on the de-Americanized targets; priced American",
    evaluation="results_analysis american sample (common sample, fd_sub, Kou-SEJ-Q-Am IV finite) with finite IVs of "
               "both new models; IV difference in vol points (and the vega-scaled error in the JSON); event-average "
               "RMSE and mean error; event bootstrap of results_analysis.Sample",
)


# ------------------------------------------------------------------------------------------------ helpers
def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc()}] {msg}", flush=True)


def sha(path: Path) -> str:
    return kd.sha256_file(path)


def to_ns(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def shape_of(e: dict) -> tuple[float, float, float]:
    """The announcement shape of the frozen Kou-SEJ-Q (results_price.price_event)."""
    src = e["shape_src_Q"]
    if src == "firm":
        return float(e["p_hist"]), float(e["mu_hist"]), float(e["md_hist"])
    if src == "pooled":
        return float(e["pool_p"]), float(e["pool_mu"]), float(e["pool_md"])
    return 0.5, 1.0, 1.0


def jump_of(shape, t_E: float, J2: float) -> ScheduledJump:
    p, e1, e2 = scaled_law(*shape, J2)
    return ScheduledJump(t_E, p, e1, e2)


def model_at(sig_cal: float, jump: ScheduledJump, T: float, dte: float, r: float, q: float) -> KouSEJ:
    return KouSEJ(Kou(sigma=sig_cal * math.sqrt((dte / CAL_YEAR) / T), r=r, q=q), jump)


def fd_eep(m: KouSEJ, K: float, T: float, kind: str, S: float, grid) -> tuple[float, float, float]:
    """(American, European, American - European) FD prices at S on one grid (the frozen Kou-SEJ-Q-Am call)."""
    opt = Option(float(K), float(T), kind)
    am = float(np.asarray(price_fd(m, opt, Grid(*grid), american=True).price(S)))
    eu = float(np.asarray(price_fd(m, opt, Grid(*grid), american=False).price(S)))
    return am, eu, am - eu


def cos_pair(m: KouSEJ, S: float, K: float, T: float, r: float, q: float) -> np.ndarray:
    """European (call, put) at one strike: put by COS, call by parity (as results_price.calib_q_main)."""
    put = float(price_european_cos(m, S, K, T, "put", N=COS_N, Lc=COS_L))
    call = put + S * math.exp(-q * T) - K * math.exp(-r * T)
    return np.array([call, put])


# ------------------------------------------------------------------------------------------------ calibration
class AmericanATM:
    """At-the-money targets of one event and the American model's ATM IVs as a function of the log parameters."""

    def __init__(self, shape, t_E, S, r, tg, grid):
        self.shape, self.t_E, self.S, self.r, self.tg, self.grid = shape, t_E, S, r, tg, grid
        self.tgt = np.array([t["target"] for t in tg])
        self.n_fd = 0

    def models(self, th):
        sig, J2 = math.exp(th[0]), math.exp(th[1])
        jump = jump_of(self.shape, self.t_E, J2)
        return [model_at(sig, jump, t["T"], t["dte"], self.r, t["q"]) for t in self.tg]

    def eep(self, th) -> list[np.ndarray]:
        """EEP of the ATM (call, put) of each target expiration; zero for a call without a dividend."""
        out = []
        for m, t in zip(self.models(th), self.tg):
            e = np.zeros(2)
            for k, (kind, need) in enumerate((("call", t["q"] > 0), ("put", True))):
                if need and t["valid"][k]:
                    e[k] = fd_eep(m, t["K"], t["T"], kind, self.S, self.grid)[2]
                    self.n_fd += 2
            out.append(e)
        return out

    def prices(self, th, EP) -> list[np.ndarray]:
        return [cos_pair(m, self.S, t["K"], t["T"], self.r, t["q"]) + ep
                for m, t, ep in zip(self.models(th), self.tg, EP)]

    def kind_ivs(self, th, EP) -> list[np.ndarray]:
        return [ivinv(P, self.S, t["K"], t["T"], self.r, np.array([True, False]), t["q"])
                for P, t in zip(self.prices(th, EP), self.tg)]

    def ivs(self, th, EP) -> np.ndarray:
        out = []
        for iv2, t in zip(self.kind_ivs(th, EP), self.tg):
            v = iv2[t["valid"]]
            out.append(float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
        return np.array(out)

    def resid_fixed(self, EP):
        def f(th):
            try:
                v = self.ivs(th, EP) - self.tgt
            except (ValueError, OverflowError, ZeroDivisionError):
                return np.full(len(self.tg), 1.0)
            return np.nan_to_num(v, nan=1.0)
        return f

    def resid_true(self, th):
        try:
            v = self.ivs(th, self.eep(th)) - self.tgt
        except (ValueError, OverflowError, ZeroDivisionError):
            return np.full(len(self.tg), 1.0)
        return np.nan_to_num(v, nan=1.0)


def calib_american(shape, t_E, S, r, tg, th0, grid) -> dict:
    """Kou-SEJ-Q-AmCal: least squares in IV units on the American ATM prices (fixed point on the EEP, then polish)."""
    A = AmericanATM(shape, t_E, S, r, tg, grid)
    th = np.asarray(th0, float)
    EP = A.eep(th)
    r0 = np.nan_to_num(A.ivs(th, EP) - A.tgt, nan=np.nan)       # the frozen parameters priced American
    r_true, it, dth, nfev = r0, 0, np.inf, 0
    for it in range(1, FP_MAXIT + 1):
        sol = least_squares(A.resid_fixed(EP), th, xtol=1e-12, ftol=1e-12, max_nfev=LSQ_MAX_NFEV)
        nfev += int(sol.nfev)
        dth = float(np.max(np.abs(sol.x - th)))
        th = sol.x
        EP = A.eep(th)
        r_true = A.ivs(th, EP) - A.tgt
        if np.all(np.isfinite(r_true)) and (np.max(np.abs(r_true)) < FP_TOL or dth < FP_DTH):
            break
    fp_conv = bool(np.all(np.isfinite(r_true)) and (np.max(np.abs(r_true)) < FP_TOL or dth < FP_DTH))
    polished, pol_nfev = False, 0
    cost_fp = float(np.sum(np.nan_to_num(r_true, nan=1.0) ** 2))
    if not (np.all(np.isfinite(r_true)) and np.max(np.abs(r_true)) < CALIB_TOL):
        sol = least_squares(A.resid_true, th, diff_step=POLISH_DIFF_STEP, xtol=1e-10, ftol=1e-10,
                            max_nfev=POLISH_MAX_NFEV)
        pol_nfev = int(sol.nfev)
        EPp = A.eep(sol.x)
        rp = A.ivs(sol.x, EPp) - A.tgt
        if float(np.sum(np.nan_to_num(rp, nan=1.0) ** 2)) < cost_fp:
            th, EP, r_true, polished = sol.x, EPp, rp, True
    kiv = A.kind_ivs(th, EP)
    P = A.prices(th, EP)
    sig, J2 = math.exp(th[0]), math.exp(th[1])
    jump = jump_of(shape, t_E, J2)
    ok = bool(np.all(np.isfinite(r_true)) and np.max(np.abs(r_true)) < CALIB_TOL)
    return dict(sig=sig, J2=J2, jump=jump, resid=np.asarray(r_true, float), ok=ok, fp_iter=it, fp_converged=fp_conv,
                polished=polished, cos_nfev=nfev, polish_nfev=pol_nfev, n_fd_calib=A.n_fd, frozen_am_resid=r0,
                EP=EP, kind_ivs=kiv, prices=P)


def amer_bs(S, K, T, r, q, sig, ic) -> float:
    """American Black-Scholes price by the CRR control variate of CRR-HV: BS + (CRR_am - CRR_eu), CRR_STEPS."""
    A, E = crr_vec(S, [K], T, r, q, sig, CRR_STEPS, [bool(ic)])
    return float(kd.bs_price(S, K, T, r, sig, bool(ic), q)) + float(A[0] - E[0])


def deam_iv(mid, S, K, T, r, q, ic, iv_eu) -> float:
    """European-equivalent IV of an American mid: the volatility at which the American Black-Scholes price equals it.
    A call without a dividend is European (its European IV is returned)."""
    if not (np.isfinite(mid) and mid > 0):
        return np.nan
    if ic and q <= 0:
        return float(iv_eu)
    f = lambda s: amer_bs(S, K, T, r, q, s, ic) - mid  # noqa: E731
    lo, hi = DEAM_BRACKET
    flo, fhi = f(lo), f(hi)
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo > 0 or fhi < 0:
        return np.nan
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


# ------------------------------------------------------------------------------------------------ one event
def price_event(e: dict, Q: pd.DataFrame, grid=FD_GRID, recheck_frozen: bool = False) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    n = len(Q)
    S, r1m, t_E = float(e["S_pre"]), float(e["r_1m"]), float(e["t_E"])
    K = Q["strike"].to_numpy(float)
    ic = Q["is_call"].to_numpy(bool)
    T = Q["T"].to_numpy(float)
    Tc = Q["dte"].to_numpy(float) / CAL_YEAR
    q = Q["q"].to_numpy(float)
    r = Q["r"].to_numpy(float)
    xp = Q["expiration"].to_numpy()
    need_am = (~ic) | (q > 0)
    groups = [(x, np.flatnonzero(xp == x)) for x in np.unique(xp)]
    info: dict = dict(event_id=int(e["event_id"]), grid=f"{grid[0]}x{grid[1]}", n_quotes=n, n_need_am=int(need_am.sum()))
    out = pd.DataFrame({k: Q[k].to_numpy() for k in KEYS})
    for mname in NEW:
        for c in ("P_", "IV_", "Peu_", "EEP_"):
            out[c + mname] = np.nan
    shape = shape_of(e)
    pq, a1, a2 = scaled_law(*shape, float(e["J2_Q"]))
    info["shape_check_max_rel"] = float(max(abs(pq - e["pQ"]), abs(a1 / e["eta1Q"] - 1), abs(a2 / e["eta2Q"] - 1)))
    # ---- the frozen Kou-SEJ-Q re-priced by COS from the stored parameters (reconstruction check)
    jF = ScheduledJump(t_E, float(e["pQ"]), float(e["eta1Q"]), float(e["eta2Q"]))
    dcos = []
    for x, idx in groups:
        mF = KouSEJ(Kou(sigma=float(e["sig_bg_Q"]) * math.sqrt(Tc[idx][0] / T[idx][0]), r=float(r[idx][0]),
                        q=float(q[idx][0])), jF)
        dcos.append(float(np.nanmax(np.abs(cos_vec(mF, S, K[idx], float(T[idx][0]), ic[idx])
                                            - Q["P_Kou-SEJ-Q"].to_numpy(float)[idx]))))
        if recheck_frozen:
            dfe = []
            for i in idx[need_am[idx]]:
                dfe.append(abs(fd_eep(mF, K[i], T[i], "call" if ic[i] else "put", S, FD_GRID)[2]
                               - float(Q["EEP_KouQ"].to_numpy(float)[i])))
            info.setdefault("frozen_eep_recomputed_max_abs", 0.0)
            if dfe:
                info["frozen_eep_recomputed_max_abs"] = max(info["frozen_eep_recomputed_max_abs"], float(max(dfe)))
    info["frozen_cos_recomputed_max_abs"] = float(max(dcos)) if dcos else np.nan
    # ---- targets
    tg, tgd = [], []
    for j in (1, 2):
        Kj, Tj, dj, qj = (float(e[f"strike_atm{j}"]), float(e[f"Ttr{j}"]), float(e[f"dte{j}"]), float(e[f"q{j}"]))
        mids = np.array([e[f"mid_call{j}"], e[f"mid_put{j}"]], float)
        ivm = ivinv(mids, S, Kj, Tj, r1m, np.array([True, False]), qj)
        valid = np.isfinite(ivm)
        tgt = float(np.nanmean(ivm)) if valid.any() else np.nan
        info[f"target{j}"] = tgt
        info[f"target{j}_vs_frozen"] = float(abs(tgt - float(e[f"calib_target{j}"])))
        if valid.any() and Tj > 0:
            tg.append(dict(K=Kj, T=Tj, dte=dj, q=qj, valid=valid, target=tgt, mids=mids, ivm=ivm, j=j,
                           expiration=np.datetime64(e[f"expiration{j}"])))
        # de-Americanized targets
        dv = np.array([deam_iv(mids[k], S, Kj, Tj, r1m, qj, k == 0, ivm[k]) for k in (0, 1)])
        info[f"deam_iv{j}_call"], info[f"deam_iv{j}_put"] = float(dv[0]), float(dv[1])
        vd = np.isfinite(dv)
        info[f"target{j}_deAm"] = float(np.nanmean(dv)) if vd.any() else np.nan
        if vd.any() and Tj > 0:
            tgd.append((Kj, Tj, dj, qj, vd, float(np.nanmean(dv))))
    th0 = np.log([float(e["sig_bg_Q"]), float(e["J2_Q"])])
    params = {}
    # ---- Kou-SEJ-Q-AmCal
    if len(tg) < 2:
        info["status_AmCal"] = "no_target_iv"
    else:
        try:
            ca = calib_american(shape, t_E, S, r1m, tg, th0, grid)
            params["Kou-SEJ-Q-AmCal"] = (ca["sig"], ca["jump"])
            jA = ca["jump"]
            info.update(sig_AmCal=ca["sig"], J2_AmCal=ca["J2"], var_AmCal=jA.var, p_AmCal=jA.p, eta1_AmCal=jA.eta1,
                        eta2_AmCal=jA.eta2, resid1_AmCal=float(ca["resid"][0]), resid2_AmCal=float(ca["resid"][1]),
                        ok_AmCal=ca["ok"], fp_iter=ca["fp_iter"], fp_converged=ca["fp_converged"],
                        polished=ca["polished"], cos_nfev=ca["cos_nfev"], polish_nfev=ca["polish_nfev"],
                        n_fd_calib=ca["n_fd_calib"],
                        frozen_am_resid1=float(ca["frozen_am_resid"][0]),
                        frozen_am_resid2=float(ca["frozen_am_resid"][1]))
            for t, kiv, P, ep in zip(tg, ca["kind_ivs"], ca["prices"], ca["EP"]):
                j = t["j"]
                kv = np.where(t["valid"], kiv, np.nan)        # kinds not valid in the market are not targets
                info.update({f"atm_K{j}": t["K"], f"atm_exp{j}": str(t["expiration"])[:10],
                             f"atm_iv_model{j}_call": float(kv[0]), f"atm_iv_model{j}_put": float(kv[1]),
                             f"atm_eep{j}_call": float(ep[0]), f"atm_eep{j}_put": float(ep[1]),
                             f"atm_P{j}_call": float(P[0]), f"atm_P{j}_put": float(P[1])})
            info["status_AmCal"] = "ok" if ca["ok"] else "ok_calib_not_exact"
        except Exception as exc:  # noqa: BLE001
            info["status_AmCal"] = f"error:{type(exc).__name__}"
            info["error_AmCal"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
    # ---- Kou-SEJ-Q-deAm
    if len(tgd) < 2:
        info["status_deAm"] = "no_target_iv"
    else:
        try:
            cd = calib_q_main(shape, t_E, S, r1m, tgd, th0)
            params["Kou-SEJ-Q-deAm"] = (cd["sig_cal"], cd["jump"])
            jD = cd["jump"]
            info.update(sig_deAm=cd["sig_cal"], J2_deAm=cd["J2"], var_deAm=jD.var, p_deAm=jD.p, eta1_deAm=jD.eta1,
                        eta2_deAm=jD.eta2, resid1_deAm=float(cd["resid"][0]), resid2_deAm=float(cd["resid"][1]),
                        ok_deAm=cd["ok"], nfev_deAm=cd["nfev"])
            info["status_deAm"] = "ok" if cd["ok"] else "ok_calib_not_exact"
        except Exception as exc:  # noqa: BLE001
            info["status_deAm"] = f"error:{type(exc).__name__}"
            info["error_deAm"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
    # ---- every kept quote priced American (COS + FD EEP)
    nfail = 0
    for mname, (sig, jump) in params.items():
        Peu, EEP = np.full(n, np.nan), np.zeros(n)
        for x, idx in groups:
            Tx, Tcx = float(T[idx][0]), float(Tc[idx][0])
            m = KouSEJ(Kou(sigma=sig * math.sqrt(Tcx / Tx), r=float(r[idx][0]), q=float(q[idx][0])), jump)
            Peu[idx] = cos_vec(m, S, K[idx], Tx, ic[idx])
            for i in idx[need_am[idx]]:
                try:
                    EEP[i] = fd_eep(m, K[i], Tx, "call" if ic[i] else "put", S, grid)[2]
                except Exception:  # noqa: BLE001
                    EEP[i] = np.nan
                    nfail += 1
        P = Peu + EEP
        out["Peu_" + mname] = Peu
        out["EEP_" + mname] = EEP
        out["P_" + mname] = P
        out["IV_" + mname] = ivinv(P, S, K, T, r, ic, q)
    info["fd_failures"] = nfail
    info["runtime_s"] = time.perf_counter() - t0
    return out, info


def price_chunk(task: dict) -> dict:
    t0 = time.time()
    Qc = task["quotes"].sort_values(KEYS)
    by = {k: g for k, g in Qc.groupby("event_id", sort=False)}
    outs, infos = [], []
    for e in task["events"]:
        Qe = by[e["event_id"]]
        try:
            o, inf = price_event(e, Qe)
        except Exception as exc:  # noqa: BLE001  (an event never disappears: its quotes stay with NaN prices)
            o = pd.DataFrame({k: Qe[k].to_numpy() for k in KEYS})
            for mname in NEW:
                for c in ("P_", "IV_", "Peu_", "EEP_"):
                    o[c + mname] = np.nan
            inf = dict(event_id=int(e["event_id"]), status_AmCal="event_error", status_deAm="event_error",
                       error_event=f"{type(exc).__name__}:{str(exc)[:160]}")
        outs.append(o)
        infos.append(inf)
    O = pd.concat(outs, ignore_index=True)
    I = pd.DataFrame(infos)
    for path, df in ((task["path_q"], O), (task["path_e"], I)):
        tmp = Path(str(path) + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return dict(chunk=task["chunk"], n_events=len(task["events"]), n_quotes=len(O), seconds=time.time() - t0)


def check_job(arg) -> dict:
    """Finer-grid check of one event: calibration and pricing on one grid (with the frozen EEP re-computed)."""
    e, Q, grid = arg
    o, inf = price_event(e, Q, grid=grid, recheck_frozen=(tuple(grid) == FD_GRID))
    return dict(event_id=int(e["event_id"]), grid=list(grid), quotes=o, info=inf)


# ------------------------------------------------------------------------------------------------ inputs
QCOLS = ["event_id", "expiration", "call_put", "strike", "is_call", "T", "dte", "q", "r", "S_pre", "mid", "bid",
         "ask", "iv", "iv_bid", "iv_ask", "delta_bin", "is_dev", "fd_sub", "in_calib", "P_Kou-SEJ-Q", "IV_Kou-SEJ-Q",
         "P_Kou-SEJ-Q-Am", "IV_Kou-SEJ-Q-Am", "EEP_KouQ", "P_CRR-HV", "IV_CRR-HV"]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    E = to_ns(pd.read_parquet(F_EVOUT), ["E", "d_pre", "d_post", "expiration1", "expiration2"])
    E = E.loc[:, ~E.columns.duplicated()]
    E = E[E.fd_sub.astype(bool)].copy()
    Q = to_ns(pd.read_parquet(F_PRICED, columns=QCOLS, filters=[("fd_sub", "==", True)]), ["expiration"])
    return E, Q


def run_hash() -> str:
    h = hashlib.sha256()
    h.update(PRICING_VERSION.encode())
    h.update(json.dumps(SETTINGS, sort_keys=True, default=str).encode())
    for p in (F_EVOUT, F_PRICED):
        h.update(sha(p).encode())
    return h.hexdigest()[:12]


def eligible(E: pd.DataFrame) -> pd.DataFrame:
    ok = E["status_Kou-SEJ-Q"].astype(str).str.startswith("ok") & E.sig_bg_Q.notna() & E.J2_Q.notna()
    return E[ok].sort_values("event_id")


def make_tasks(E: pd.DataFrame, Q: pd.DataFrame, h: str, tag: str) -> list[dict]:
    recs = E.to_dict("records")
    qb = {k: g for k, g in Q.groupby("event_id", sort=False)}
    tasks = []
    for k in range(0, len(recs), CHUNK_EVENTS):
        chunk = recs[k:k + CHUNK_EVENTS]
        c = k // CHUNK_EVENTS
        tasks.append(dict(chunk=c, events=chunk, quotes=pd.concat([qb[x["event_id"]] for x in chunk]),
                          path_q=CHUNKS / f"{tag}_{h}_{c:04d}_q.parquet", path_e=CHUNKS / f"{tag}_{h}_{c:04d}_e.parquet"))
    return tasks


def run_price(workers: int, max_minutes: float, limit: int, t_start: float) -> dict:
    E, Q = load_inputs()
    El = eligible(E)
    tag = "main" if not limit else f"test{limit}"
    if limit:
        El = El.head(limit)
    Q = Q[Q.event_id.isin(El.event_id)]
    h = run_hash()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    tasks = make_tasks(El, Q, h, tag)
    todo = [t for t in tasks if not (t["path_q"].exists() and t["path_e"].exists())]
    log(f"price: {len(El)} events ({len(E)} in the subsample), {len(Q)} quotes; run hash {h}; {len(tasks)} chunks, "
        f"{len(tasks) - len(todo)} done, {len(todo)} to do with {workers} workers")
    done = []
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending, it, stop = {}, iter(todo), False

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
                        rr = f.result()
                        done.append(rr)
                        log(f"  chunk {c:04d}: {rr['n_events']} events, {rr['n_quotes']} quotes, {rr['seconds']:.0f}s; "
                            f"{len(tasks) - len(todo) + len(done)}/{len(tasks)} done, "
                            f"{(time.time() - t_start) / 60:.1f} min")
                    except Exception as exc:  # noqa: BLE001
                        log(f"  chunk {c:04d} FAILED: {type(exc).__name__}: {exc}")
                    if not stop and (time.time() - t_start) / 60.0 > max_minutes:
                        stop = True
                        log(f"  --max-minutes {max_minutes} reached: no new chunks submitted")
                    if not stop:
                        submit_next()
    n_done = sum(1 for t in tasks if t["path_q"].exists() and t["path_e"].exists())
    return dict(tag=tag, hash=h, chunks=len(tasks), chunks_done=n_done, complete=n_done == len(tasks),
                events=int(len(El)), quotes=int(len(Q)), seconds_this_run=round(time.time() - t_start, 1),
                compute_seconds_this_run=round(sum(d["seconds"] for d in done), 1))


def assemble(keep_chunks: bool) -> dict:
    E, Q = load_inputs()
    El = eligible(E)
    h = run_hash()
    fq = sorted(CHUNKS.glob(f"main_{h}_*_q.parquet"))
    fe = sorted(CHUNKS.glob(f"main_{h}_*_e.parquet"))
    nexp = int(math.ceil(len(El) / CHUNK_EVENTS))
    if len(fq) != nexp or len(fe) != nexp:
        raise SystemExit(f"assemble: {len(fq)} of {nexp} chunks present for run hash {h}; run --stage price again")
    A = pd.concat([pd.read_parquet(f) for f in fq], ignore_index=True)
    I = pd.concat([pd.read_parquet(f) for f in fe], ignore_index=True).sort_values("event_id")
    A = to_ns(A, ["expiration"])
    O = Q.merge(A, on=KEYS, how="left", validate="one_to_one")
    ecols = [c for c in I.columns if c not in ("grid",)]
    O = O.merge(I[ecols].rename(columns={"n_quotes": "n_quotes_event"}), on="event_id", how="left")
    O = O.merge(E[["event_id", "split", "sig_bg_Q", "J2_Q", "var_Q", "calib_ok"]], on="event_id", how="left")
    O = O.sort_values(KEYS).reset_index(drop=True)
    O.to_parquet(F_OUT, index=False)
    log(f"assemble: wrote {F_OUT.name} ({len(O):,} quotes, {O.event_id.nunique():,} events; columns {len(O.columns)})")
    if not keep_chunks:
        shutil.rmtree(CHUNKS, ignore_errors=True)
        log(f"  removed {CHUNKS.name}/ (pass --keep-chunks to keep it)")
    return dict(hash=h, assembled_quotes=int(len(O)), assembled_events=int(O.event_id.nunique()),
                note="assembled rows: every kept quote of the subsample events, including events without a "
                     "Kou-SEJ-Q calibration (NaN prices); 'events'/'quotes' are those priced")


def run_check(workers: int) -> dict:
    """Finer FD grids on N_CHECK_PER_SPLIT events per split (frozen calibration exact, at least one put)."""
    E, Q = load_inputs()
    El = eligible(E)
    El = El[(El.calib_ok == True) & El.event_id.isin(Q.loc[~Q.is_call, "event_id"])]  # noqa: E712
    rng = np.random.default_rng(SEED)
    pick = []
    for s in ("dev", "holdout"):
        ids = El.loc[El.split == s, "event_id"].to_numpy()
        pick += sorted(rng.choice(ids, size=min(N_CHECK_PER_SPLIT, len(ids)), replace=False).tolist())
    ev = El.set_index("event_id").loc[pick].reset_index().to_dict("records")
    jobs = [(e, Q[Q.event_id == e["event_id"]].sort_values(KEYS), g) for e in ev for g in [FD_GRID] + CHECK_GRIDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(check_job, jobs))
    log(f"check: {len(pick)} events x {1 + len(CHECK_GRIDS)} grids in {time.time() - t0:.0f}s")
    A = pd.read_parquet(F_OUT) if F_OUT.exists() else None
    rows, out = [], dict(events=[int(x) for x in pick], grids=[list(FD_GRID)] + [list(g) for g in CHECK_GRIDS])
    base = {r_["event_id"]: r_ for r_ in res if r_["grid"] == list(FD_GRID)}
    det = []
    for r_ in res:
        b = base[r_["event_id"]]
        qb, qf = b["quotes"], r_["quotes"]
        Qe = Q[Q.event_id == r_["event_id"]].sort_values(KEYS).reset_index(drop=True)
        hs = 0.5 * (Qe.iv_ask - Qe.iv_bid).to_numpy(float)
        d = dict(event_id=r_["event_id"], grid=f"{r_['grid'][0]}x{r_['grid'][1]}",
                 split=str(E.loc[E.event_id == r_["event_id"], "split"].iloc[0]))
        for mname, tg in (("Kou-SEJ-Q-AmCal", "AmCal"), ("Kou-SEJ-Q-deAm", "deAm")):
            dv = (qf["IV_" + mname].to_numpy(float) - qb["IV_" + mname].to_numpy(float)) * 100
            d[f"max_abs_iv_diff_{tg}"] = float(np.nanmax(np.abs(dv)))
            d[f"max_iv_diff_over_half_spread_{tg}"] = float(np.nanmax(np.abs(dv) / 100 / hs))
        d["dlog_sig_AmCal"] = float(math.log(r_["info"]["sig_AmCal"] / b["info"]["sig_AmCal"]))
        d["dlog_J2_AmCal"] = float(math.log(r_["info"]["J2_AmCal"] / b["info"]["J2_AmCal"]))
        d["resid_max_AmCal"] = float(max(abs(r_["info"]["resid1_AmCal"]), abs(r_["info"]["resid2_AmCal"])))
        if r_["grid"] == list(FD_GRID):
            d["frozen_eep_recomputed_max_abs"] = r_["info"].get("frozen_eep_recomputed_max_abs", np.nan)
            if A is not None:   # determinism: the stored main run
                Am = A[A.event_id == r_["event_id"]].sort_values(KEYS).reset_index(drop=True)
                det.append(float(np.nanmax(np.abs(Am["P_Kou-SEJ-Q-AmCal"].to_numpy(float)
                                                  - qf["P_Kou-SEJ-Q-AmCal"].to_numpy(float)))))
        rows.append(d)
    R = pd.DataFrame(rows)
    for g in CHECK_GRIDS:
        gg = R[R.grid == f"{g[0]}x{g[1]}"]
        out[f"{g[0]}x{g[1]}"] = dict(
            max_abs_iv_diff_vol_points_AmCal=float(gg.max_abs_iv_diff_AmCal.max()),
            max_abs_iv_diff_vol_points_deAm=float(gg.max_abs_iv_diff_deAm.max()),
            max_iv_diff_over_half_spread_AmCal=float(gg.max_iv_diff_over_half_spread_AmCal.max()),
            max_abs_dlog_sig_AmCal=float(gg.dlog_sig_AmCal.abs().max()),
            max_abs_dlog_J2_AmCal=float(gg.dlog_J2_AmCal.abs().max()),
            max_resid_AmCal=float(gg.resid_max_AmCal.max()))
    out["frozen_eep_recomputed_max_abs"] = float(R.frozen_eep_recomputed_max_abs.max())
    out["main_run_reproduced_max_abs_price"] = float(max(det)) if det else None
    out["rows"] = R.to_dict("records")
    fin = out[f"{CHECK_GRIDS[-1][0]}x{CHECK_GRIDS[-1][1]}"]
    out["verdict"] = ("pass" if fin["max_iv_diff_over_half_spread_AmCal"] < 0.05 and out["frozen_eep_recomputed_max_abs"] < 1e-12
                      else "check")
    for g in CHECK_GRIDS:
        o = out[f"{g[0]}x{g[1]}"]
        log(f"check {g[0]}x{g[1]} vs {FD_GRID[0]}x{FD_GRID[1]}: max |dIV| AmCal {o['max_abs_iv_diff_vol_points_AmCal']:.2e} "
            f"deAm {o['max_abs_iv_diff_vol_points_deAm']:.2e} vol points, / half-spread "
            f"{o['max_iv_diff_over_half_spread_AmCal']:.2e}; |dlog sigma| {o['max_abs_dlog_sig_AmCal']:.2e}, "
            f"|dlog J2| {o['max_abs_dlog_J2_AmCal']:.2e}")
    log(f"check: frozen EEP re-computed max |diff| {out['frozen_eep_recomputed_max_abs']:.2e}; main run reproduced "
        f"{out['main_run_reproduced_max_abs_price']}; verdict {out['verdict']}")
    return out


# ------------------------------------------------------------------------------------------------ analysis
DIG = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
       "8": "Eight", "9": "Nine"}
# |delta| bins of the pre-registered cuts; "calib" = the ATM strikes of the two calibration expirations themselves
BINS = [(1, "Wing", "0.15--0.35"), (2, "ATM", "0.35--0.65"), (3, "Deep", "0.65--0.85"), ("calib", "Calib", "Calib."),
        (0, "Allbins", "All")]
KINDS = [("puts", "Put"), ("calls", "Call"), ("all", "All"), ("calls_div", "CallDiv"), ("calls_nodiv", "CallNoDiv"),
         ("puts_div", "PutDiv"), ("puts_nodiv", "PutNoDiv")]
SPL = [("dev", "Dev"), ("holdout", "Hold"), ("all", "All")]


class Macros:
    def __init__(self):
        self.M: dict[str, str] = {}
        self.desc: dict[str, str] = {}

    def add(self, name, value, desc=""):
        name = "".join(DIG.get(c, c) for c in name)
        name = "".join(c for c in name if c.isalpha())
        if not name.startswith("Amc"):
            name = "Amc" + name
        if name in self.M:
            raise SystemExit(f"duplicate macro {name}")
        self.M[name] = str(value)
        self.desc[name] = desc

    def stat(self, name, st, d=2, desc=""):
        from results_analysis import fm, fciw
        self.add(name, fm(st.pt, d), desc)
        self.add(name + "CI", fciw(st, d), desc + " (90% interval)")


def existing_macro_names() -> set:
    names = set()
    pat = re.compile(r"\\(?:newcommand|providecommand|renewcommand|DeclareMathOperator\*?|def)\{?\\([A-Za-z]+)")
    for f in list(TAB.glob("*.tex")) + list((ROOT / "sections").glob("*.tex")) + [ROOT / "main.tex"]:
        if f.name == F_MACROS.name:
            continue
        try:
            names |= set(pat.findall(f.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            pass
    return names


def kind_mask(Qs: pd.DataFrame, kind: str) -> np.ndarray:
    c = Qs.is_call.to_numpy(bool)
    qd = Qs.q.to_numpy(float) > 0
    return {"puts": ~c, "calls": c, "all": np.ones(len(Qs), bool), "calls_div": c & qd, "calls_nodiv": c & ~qd,
            "puts_div": ~c & qd, "puts_nodiv": ~c & ~qd}[kind]


def analyze(check: dict | None, run_info: dict | None) -> dict:
    import results_analysis as RA
    t0 = time.time()
    O, _, _, _ = RA.load()
    A = to_ns(pd.read_parquet(F_OUT), ["expiration"])
    O = to_ns(O, ["expiration"])
    newc = [c + m for m in NEW for c in ("P_", "IV_", "Peu_", "EEP_")]
    n0 = len(O)
    # the ATM strikes of the two calibration expirations (the quotes the calibrations are fitted to, when kept)
    cs = np.zeros(len(A), bool)
    for j in (1, 2):
        ex = pd.to_datetime(A[f"atm_exp{j}"]).to_numpy().astype("datetime64[ns]")
        cs |= (A.expiration.to_numpy() == ex) & (np.abs(A.strike.to_numpy(float) - A[f"atm_K{j}"].to_numpy(float)) < 1e-9)
    A["calib_strike"] = cs
    O = O.merge(A[KEYS + newc + ["calib_strike"]], on=KEYS, how="left", validate="one_to_one")
    O["calib_strike"] = O.calib_strike.fillna(False).astype(bool)
    assert len(O) == n0
    iv, mid, vg = O.iv.to_numpy(float), O.mid.to_numpy(float), O.vega_bs.to_numpy(float)
    for m in NEW:
        O["e_" + m] = (O["IV_" + m].to_numpy(float) - iv) * 100
        with np.errstate(divide="ignore", invalid="ignore"):
            O["ev_" + m] = (O["P_" + m].to_numpy(float) - mid) / vg * 100
    Mk = RA.masks(O)
    amer = Mk["american"]
    fin_new = np.logical_and.reduce([np.isfinite(O["IV_" + m].to_numpy(float)) for m in NEW])
    mask = amer & fin_new
    R: dict = dict(generated_utc=utc(), script_sha256=sha(SCRIPT), settings=SETTINGS)
    R["inputs"] = {p.relative_to(ROOT).as_posix(): sha(p) for p in (F_PRICED, F_EVOUT, F_OUT)}
    fz = json.loads(F_FREEZE.read_text(encoding="utf-8"))
    R["frozen_spec"] = dict(current_spec_hash=spec_hash()[:12],
                            latest_amendment_spec_hash=str(fz["amendments"][-1].get("spec_hash", ""))[:12]
                            if fz.get("amendments") else None, frozen_utc=fz.get("frozen_utc"))
    R["frozen_spec"]["pricing_code_unchanged"] = R["frozen_spec"]["current_spec_hash"] == R["frozen_spec"][
        "latest_amendment_spec_hash"]
    R["sample"] = dict(american_quotes=int(amer.sum()), american_events=int(O.loc[amer, "event_id"].nunique()),
                       dropped_quotes_new_iv_nan=int((amer & ~fin_new).sum()),
                       dropped_events=int(O.loc[amer, "event_id"].nunique() - O.loc[mask, "event_id"].nunique()))
    # ---- calibration summary (events of the subsample and of the evaluation sample)
    EVA = A.groupby("event_id").first()
    cal: dict = {}
    ev_eval = set(O.loc[mask, "event_id"].unique())
    for s, tag in SPL:
        g = EVA if s == "all" else EVA[EVA.split == s]
        ge = g[g.index.isin(ev_eval)]
        d = dict(events_subsample=int(len(g)), events_eval=int(len(ge)))
        for nm, gg in (("subsample", g), ("eval", ge)):
            ra = np.maximum(gg.resid1_AmCal.abs(), gg.resid2_AmCal.abs())
            rd = np.maximum(gg.resid1_deAm.abs(), gg.resid2_deAm.abs())
            fr = (gg.frozen_am_resid1 + gg.frozen_am_resid2) / 2 * 100
            frz = gg.calib_ok == True  # noqa: E712
            d[nm] = dict(
                exact_AmCal=int((gg.ok_AmCal == True).sum()), exact_deAm=int((gg.ok_deAm == True).sum()),  # noqa: E712
                exact_frozen=int(frz.sum()),
                exact_AmCal_where_frozen_exact=int(((gg.ok_AmCal == True) & frz).sum()),  # noqa: E712
                status_AmCal=gg.status_AmCal.value_counts().to_dict(), status_deAm=gg.status_deAm.value_counts().to_dict(),
                resid_AmCal_quantiles={str(x): float(ra.quantile(x)) for x in (0.5, 0.9, 0.99, 1.0)},
                resid_deAm_quantiles={str(x): float(rd.quantile(x)) for x in (0.5, 0.9, 0.99, 1.0)},
                fp_iter=gg.fp_iter.value_counts().sort_index().to_dict(), polished=int(gg.polished.sum()),
                fp_converged=int(gg.fp_converged.sum()),
                frozen_am_atm_resid_mean_vol_points=float(fr.mean()), frozen_am_atm_resid_median_vol_points=float(fr.median()),
                sig_change_pct=dict(median=float(((gg.sig_AmCal / gg.sig_bg_Q - 1) * 100).median()),
                                    p10=float(((gg.sig_AmCal / gg.sig_bg_Q - 1) * 100).quantile(0.1)),
                                    p90=float(((gg.sig_AmCal / gg.sig_bg_Q - 1) * 100).quantile(0.9))),
                J2_change_pct=dict(median=float(((gg.J2_AmCal / gg.J2_Q - 1) * 100).median()),
                                   p10=float(((gg.J2_AmCal / gg.J2_Q - 1) * 100).quantile(0.1)),
                                   p90=float(((gg.J2_AmCal / gg.J2_Q - 1) * 100).quantile(0.9))),
                sig_deAm_vs_AmCal_abs_pct_median=float(((gg.sig_deAm / gg.sig_AmCal - 1).abs() * 100).median()),
                sig_deAm_vs_AmCal_pct_median=float(((gg.sig_deAm / gg.sig_AmCal - 1) * 100).median()),
                not_exact_where_frozen_exact=dict(
                    n=int(((gg.ok_AmCal != True) & frz).sum()),  # noqa: E712
                    max_resid_vol_points=float(ra[(gg.ok_AmCal != True) & frz].max() * 100)  # noqa: E712
                    if ((gg.ok_AmCal != True) & frz).any() else None,  # noqa: E712
                    max_sig_AmCal=float(gg.sig_AmCal[(gg.ok_AmCal != True) & frz].max())  # noqa: E712
                    if ((gg.ok_AmCal != True) & frz).any() else None),  # noqa: E712
                J2_deAm_vs_AmCal_abs_pct_median=float(((gg.J2_deAm / gg.J2_AmCal - 1).abs() * 100).median()),
                atm_put_eep_median=float(pd.concat([gg.atm_eep1_put, gg.atm_eep2_put]).median()),
                fd_solves_calib_median=float(gg.n_fd_calib.median()),
                runtime_s_total=float(gg.runtime_s.sum()))
        cal[s] = d
    R["calibration"] = cal
    # ---- checks
    chk: dict = {}
    chk["shape_reconstruction"] = dict(max_rel=float(EVA.shape_check_max_rel.max()),
                                       verdict="pass" if EVA.shape_check_max_rel.max() < 1e-12 else "fail")
    tv = np.nanmax(np.r_[EVA.target1_vs_frozen.to_numpy(float), EVA.target2_vs_frozen.to_numpy(float)])
    chk["targets_vs_frozen_calibration"] = dict(max_abs=float(tv), verdict="pass" if tv < 1e-12 else "fail")
    cv = float(EVA.frozen_cos_recomputed_max_abs.max())
    chk["frozen_kou_q_cos_recomputed"] = dict(max_abs_price=cv, verdict="pass" if cv < 1e-10 else "fail")
    # calibrated American ATM IVs against the priced kept quotes at the ATM strikes
    dd = []
    for eid, e in EVA.iterrows():
        for j in (1, 2):
            if not isinstance(e.get(f"atm_exp{j}"), str):
                continue
            g = A[(A.event_id == eid) & (A.expiration == np.datetime64(e[f"atm_exp{j}"]))
                  & (np.abs(A.strike - e[f"atm_K{j}"]) < 1e-9)]
            for _, rw in g.iterrows():
                mv = e[f"atm_iv_model{j}_call"] if rw.is_call else e[f"atm_iv_model{j}_put"]
                if np.isfinite(mv) and np.isfinite(rw["IV_Kou-SEJ-Q-AmCal"]):
                    dd.append(abs(mv - rw["IV_Kou-SEJ-Q-AmCal"]))
    chk["atm_calibration_vs_priced_quotes"] = dict(
        comparisons=len(dd), max_abs_iv=float(max(dd)) if dd else None,
        note="kept quotes at the ATM strike of a calibration expiration: their Kou-SEJ-Q-AmCal IV against the "
             "calibrated American model IV of the same kind (kinds valid in the market)",
        verdict="pass" if dd and max(dd) < 1e-8 else "check")
    # reproduction of the frozen Table res-eep numbers on this sample (same events -> same draws)
    RS = json.loads(F_SUMMARY.read_text(encoding="utf-8"))
    rep = {}
    Ss = {}
    for s, tag in SPL:
        sm = RA.split_mask(O, s)
        Ss[s] = RA.Sample(O[mask & sm], f"amcal_{s}")
        Sa = RA.Sample(O[amer & sm], f"american_{s}")
        e_ = RS["eep"][s]["FD Kou-SEJ-Q"]
        pu_a = (~Sa.Q.is_call).to_numpy()
        rep[s] = dict(n_events_res_eep=int(e_["n_events"]), n_events_here=int(Ss[s].n),
                      rmse_put_eu_res_eep=e_["put_errors"]["rmse_eu"]["pt"],
                      rmse_put_eu_here=Sa.rmse("Kou-SEJ-Q", pu_a).pt,
                      rmse_put_am_res_eep=e_["put_errors"]["rmse_am"]["pt"], rmse_put_am_here=Sa.rmse(AM_, pu_a).pt,
                      bias_put_am_res_eep=e_["put_errors"]["bias_am"]["pt"],
                      bias_put_am_here=Sa.mean("e_" + AM_, pu_a).pt)
        rep[s]["max_abs_diff"] = float(max(abs(rep[s]["rmse_put_eu_res_eep"] - rep[s]["rmse_put_eu_here"]),
                                           abs(rep[s]["rmse_put_am_res_eep"] - rep[s]["rmse_put_am_here"]),
                                           abs(rep[s]["bias_put_am_res_eep"] - rep[s]["bias_put_am_here"])))
    chk["reproduces_res_eep"] = dict(by_split=rep, verdict="pass" if all(
        v["max_abs_diff"] < 1e-5 and v["n_events_res_eep"] == v["n_events_here"] for v in rep.values()) else "fail")
    if check is not None:
        chk["finer_grids"] = {k: v for k, v in check.items() if k != "rows"}
        chk["finer_grids_rows"] = check["rows"]
    elif F_JSON.exists():
        old = json.loads(F_JSON.read_text(encoding="utf-8")).get("checks", {})
        if "finer_grids" in old:
            chk["finer_grids"], chk["finer_grids_rows"] = old["finer_grids"], old.get("finer_grids_rows")
    R["checks"] = chk
    # ---- statistics
    stats: dict = {}
    for s, tag in SPL:
        S_ = Ss[s]
        st = dict(n_events=int(S_.n), n_quotes=int(S_.nq), years=RA.span(S_.Q.year.unique()))
        db = S_.Q.delta_bin.to_numpy()
        cs = S_.Q.calib_strike.to_numpy(bool)
        for kind, ktag in KINDS:
            km = kind_mask(S_.Q, kind)
            for b, btag, _ in BINS:
                mk = km & cs if b == "calib" else (km & (db == b) if b else km)
                cell = dict(n_quotes=int(mk.sum()), n_events=int((S_.cnt(mk) > 0).sum()))
                for m in TABLE_MODELS:
                    cell[m] = dict(rmse=S_.rmse(m, mk), bias=S_.mean("e_" + m, mk),
                                   rmse_vega=S_.rmse(m, mk, pre="ev_"), bias_vega=S_.mean("ev_" + m, mk))
                for a_, b_ in (("Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-Am"), ("Kou-SEJ-Q-AmCal", "Kou-SEJ-Q"),
                               ("Kou-SEJ-Q-deAm", "Kou-SEJ-Q-Am"), ("Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm")):
                    k_ = f"{a_} vs {b_}"
                    cell[k_] = dict(red=S_.red(a_, b_, mk).scale(100), bias_diff=cell[a_]["bias"] - cell[b_]["bias"],
                                    red_vega=S_.red(a_, b_, mk, pre="ev_").scale(100))
                # share (%) of the frozen American model's change of the mean error (relative to the European
                # Kou-SEJ-Q) that the recalibration removes: (bias_Am - bias_new) / (bias_Am - bias_Eu)
                for nm in ("Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm"):
                    num = cell["Kou-SEJ-Q-Am"]["bias"] - cell[nm]["bias"]
                    den = cell["Kou-SEJ-Q-Am"]["bias"] - cell["Kou-SEJ-Q"]["bias"]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        cell[f"share_removed {nm}"] = RA.Stat(num.pt / den.pt * 100 if den.pt else np.nan,
                                                              num.b / den.b * 100)
                cell["amer_change"] = cell["Kou-SEJ-Q-Am"]["bias"] - cell["Kou-SEJ-Q"]["bias"]
                st[f"{kind}|{b}"] = cell
        # largest |RMSE difference| among the three American variants over kinds and bins (puts, calls)
        st["max_abs_rmse_diff_american_variants"] = float(max(
            abs(st[f"{k}|{b}"][a]["rmse"].pt - st[f"{k}|{b}"][c]["rmse"].pt)
            for k in ("puts", "calls") for b, _, _ in BINS
            for a, c in (("Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-Am"), ("Kou-SEJ-Q-deAm", "Kou-SEJ-Q-Am"),
                         ("Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm"))))
        stats[s] = st
    R["stats"] = stats
    R["runtime_analysis_s"] = round(time.time() - t0, 1)
    if run_info:
        R["run"] = run_info
    log(f"analysis: {R['sample']}; reproduces res-eep: {chk['reproduces_res_eep']['verdict']}")
    return R


AM_ = "Kou-SEJ-Q-Am"


# ------------------------------------------------------------------------------------------------ table and macros
def write_table(R: dict) -> None:
    from results_analysis import fm, fint
    st = R["stats"]
    lab = {s: ("Development " if s == "dev" else "Holdout ") + st[s]["years"] for s in ("dev", "holdout")}
    L = [HEADER, "\\begin{table}[tbp]", "\\centering"]
    cap = ("Post-freeze exploratory analysis, not pre-registered: a consistent American calibration. Errors on the "
           "common-sample quotes of the stratified 10\\% American subsample (" + fint(st["dev"]["n_events"]) +
           " development and " + fint(st["holdout"]["n_events"]) + " holdout events), by $|\\Delta|$ bin (Black--Scholes "
           "delta at the quote's own implied volatility), for puts and calls. Kou-SEJ-Q (European) and Kou-SEJ-Q-Am "
           "(frozen) are the frozen prices: Kou-SEJ-Q-Am adds the finite-difference early-exercise premium to the "
           "European model calibrated to European-inverted IVs of the American at-the-money quotes. Kou-SEJ-Q-AmCal "
           "has the same announcement shape, with background volatility and announcement variance chosen so that its "
           "American at-the-money prices match the market's (both inverted to IVs in the same way). Kou-SEJ-Q-deAm is "
           "the European model calibrated to at-the-money IVs de-Americanized with the binomial American "
           "Black--Scholes model, priced American. Errors are model minus market implied volatility in volatility "
           "points (European inversions of model and market prices at the quote's own $S$, $r$, $q$, $T$); per-event "
           "RMSE and mean error averaged over events. `Calib.' holds the quotes at the at-the-money strike of each of "
           "the two calibration expirations, to whose mids the three calibrated models are fitted (where those quotes "
           "passed the filters); `All' covers every $|\\Delta|$ bin. `Quotes' rows give the number of quotes.")
    L += [f"\\caption{{{cap}}}", "\\label{tab:res-amcal}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
          "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
          "\\begin{tabular}{l" + "rrrrr" * 2 + "}", "\\toprule",
          " & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{lab[s]}}}" for s in ("dev", "holdout")) + " \\\\",
          "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
          "$|\\Delta|$ & " + " & ".join([b[2] for b in BINS] * 2) + " \\\\", "\\midrule"]
    for pnl, key, title in (("A", "rmse", "RMSE (IV points, event average)"),
                            ("B", "bias", "Mean error (IV points, event average)")):
        if pnl == "B":
            L.append("\\midrule")
        L.append(f"\\multicolumn{{11}}{{l}}{{\\emph{{{pnl}. {title}}}}} \\\\")
        for kind, klab in (("puts", "Puts"), ("calls", "Calls")):
            cells = [f"{klab}: quotes"]
            for s in ("dev", "holdout"):
                cells += [fint(st[s][f"{kind}|{b}"]["n_quotes"]) for b, _, _ in BINS]
            L.append(" & ".join(cells) + " \\\\")
            for m in TABLE_MODELS:
                cells = ["\\quad " + TABLE_LABEL[m]]
                for s in ("dev", "holdout"):
                    cells += [fm(st[s][f"{kind}|{b}"][m][key].pt) for b, _, _ in BINS]
                L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    F_TABLE.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"wrote {F_TABLE.relative_to(ROOT).as_posix()}")


def build_macros(R: dict) -> Macros:
    from results_analysis import fm, fint
    M = Macros()
    st, cal, chk = R["stats"], R["calibration"], R["checks"]
    M.add("GridM", str(FD_GRID[0]), "FD grid space intervals")
    M.add("GridN", str(FD_GRID[1]), "FD grid time steps")
    M.add("CheckGridMaxM", str(CHECK_GRIDS[-1][0]), "finest check grid, space")
    M.add("CheckGridMaxN", str(CHECK_GRIDS[-1][1]), "finest check grid, time")
    M.add("CRRSteps", str(CRR_STEPS), "binomial steps of the de-Americanization")
    M.add("NeventsSub", fint(cal["all"]["events_subsample"]), "subsample events calibrated")
    M.add("NdroppedQuotes", fint(R["sample"]["dropped_quotes_new_iv_nan"]), "american-sample quotes without a new IV")
    for s, tag in SPL:
        M.add(f"Nevents{tag}", fint(st[s]["n_events"]), f"events, evaluation sample, {s}")
        M.add(f"Nquotes{tag}", fint(st[s]["n_quotes"]), f"quotes, evaluation sample, {s}")
        ce = cal[s]["eval"]
        cs = cal[s]["subsample"]
        M.add(f"NexactAmCal{tag}", fint(ce["exact_AmCal"]), f"exact AmCal calibrations, evaluation events, {s}")
        M.add(f"NnotExactAmCal{tag}", fint(cal[s]["events_eval"] - ce["exact_AmCal"]), f"not exact, {s}")
        M.add(f"NexactFrozen{tag}", fint(ce["exact_frozen"]), f"exact frozen calibrations, evaluation events, {s}")
        M.add(f"NexactDeAm{tag}", fint(ce["exact_deAm"]), f"exact deAm calibrations, evaluation events, {s}")
        M.add(f"NexactAmCalSub{tag}", fint(cs["exact_AmCal"]), f"exact AmCal, subsample, {s}")
        M.add(f"NeventsSub{tag}", fint(cal[s]["events_subsample"]), f"subsample events, {s}")
        M.add(f"FrozenATMMiss{tag}", fm(ce["frozen_am_atm_resid_mean_vol_points"]),
              f"mean over events of the frozen Am ATM IV minus target (mean of the two expirations), vol points, {s}")
        M.add(f"SigChgMed{tag}", fm(ce["sig_change_pct"]["median"], 1), f"median % change of background vol, {s}")
        M.add(f"JChgMed{tag}", fm(ce["J2_change_pct"]["median"], 1), f"median % change of announcement variance, {s}")
        M.add(f"SigDeAmVsAmCalMed{tag}", fm(ce["sig_deAm_vs_AmCal_abs_pct_median"], 2),
              f"median |% difference| deAm vs AmCal background vol, {s}")
        M.add(f"JDeAmVsAmCalMed{tag}", fm(ce["J2_deAm_vs_AmCal_abs_pct_median"], 1),
              f"median |% difference| deAm vs AmCal announcement variance, {s}")
        M.add(f"ATMPutEEPMed{tag}", fm(ce["atm_put_eep_median"], 3), f"median ATM put EEP at AmCal, dollars, {s}")
        M.add(f"SigDeAmVsAmCalSignedMed{tag}", fm(ce["sig_deAm_vs_AmCal_pct_median"], 2),
              f"median % difference deAm vs AmCal background vol, {s}")
        ne = ce["not_exact_where_frozen_exact"]
        M.add(f"NotExactN{tag}", fint(ne["n"]), f"evaluation events with the frozen fit exact and AmCal not, {s}")
        M.add(f"NotExactMaxResid{tag}", fm(ne["max_resid_vol_points"]) if ne["n"] else "--",
              f"largest |AmCal residual| among them, vol points, {s}")
        for kind, ktag in KINDS:
            for b, btag, _ in BINS:
                c = st[s][f"{kind}|{b}"]
                M.add(f"N{ktag}{btag}{tag}", fint(c["n_quotes"]), f"quotes {kind} bin {b} {s}")
                for m in TABLE_MODELS:
                    mt = MTAG[m]
                    M.stat(f"RMSE{ktag}{btag}{mt}{tag}", c[m]["rmse"], 2, f"RMSE {m} {kind} bin {b} {s}")
                    M.stat(f"Bias{ktag}{btag}{mt}{tag}", c[m]["bias"], 2, f"mean error {m} {kind} bin {b} {s}")
                    if b == 0:
                        M.stat(f"RMSEvega{ktag}{mt}{tag}", c[m]["rmse_vega"], 2, f"vega-scaled RMSE {m} {kind} {s}")
                        M.stat(f"Biasvega{ktag}{mt}{tag}", c[m]["bias_vega"], 2, f"vega-scaled bias {m} {kind} {s}")
                for k_, nm in (("Kou-SEJ-Q-AmCal vs Kou-SEJ-Q-Am", "AmCalvsKouQAm"),
                               ("Kou-SEJ-Q-AmCal vs Kou-SEJ-Q", "AmCalvsKouQ"),
                               ("Kou-SEJ-Q-deAm vs Kou-SEJ-Q-Am", "deAmvsKouQAm"),
                               ("Kou-SEJ-Q-AmCal vs Kou-SEJ-Q-deAm", "AmCalvsdeAm")):
                    M.stat(f"Red{ktag}{btag}{nm}{tag}", c[k_]["red"], 1, f"RMSE reduction (%) {k_} {kind} bin {b} {s}")
                    M.stat(f"BiasDiff{ktag}{btag}{nm}{tag}", c[k_]["bias_diff"], 2,
                           f"mean-error difference {k_} {kind} bin {b} {s}")
                    if b == 0:
                        M.stat(f"Redvega{ktag}{nm}{tag}", c[k_]["red_vega"], 1, f"vega-scaled reduction {k_} {kind} {s}")
                M.stat(f"ShareRemoved{ktag}{btag}AmCal{tag}", c["share_removed Kou-SEJ-Q-AmCal"], 0,
                       f"% of the frozen American change of the mean error removed by AmCal, {kind} bin {b} {s}")
                M.stat(f"ShareRemoved{ktag}{btag}deAm{tag}", c["share_removed Kou-SEJ-Q-deAm"], 0,
                       f"% of the frozen American change of the mean error removed by deAm, {kind} bin {b} {s}")
                M.stat(f"AmerChange{ktag}{btag}{tag}", c["amer_change"], 2,
                       f"mean error Kou-SEJ-Q-Am minus Kou-SEJ-Q, {kind} bin {b} {s}")
        M.add(f"MaxRMSEDiffAmerVariants{tag}", fm(st[s]["max_abs_rmse_diff_american_variants"]),
              f"largest |RMSE difference| among the three American variants (puts, calls, every column), {s}")
    fg = chk.get("finer_grids")
    if fg:
        M.add("GridChkNevents", fint(len(fg["events"])), "events of the finer-grid check")
        g = fg[f"{CHECK_GRIDS[-1][0]}x{CHECK_GRIDS[-1][1]}"]
        M.add("GridChkMaxIV", fm(g["max_abs_iv_diff_vol_points_AmCal"], 4), "max |IV diff| finest vs main grid, vol pts")
        M.add("GridChkMaxSpread", fm(g["max_iv_diff_over_half_spread_AmCal"] * 100, 2),
              "max |IV diff| as % of the half-spread in IV")
    return M


def write_macros(M: Macros) -> dict:
    ex = existing_macro_names()
    clash = sorted(set(M.M) & ex)
    other_amc = sorted(n for n in ex if n.startswith("Amc"))
    if clash or other_amc:
        raise SystemExit(f"macro clash: {clash} {other_amc}")
    L = [HEADER + "  \\input{tables/amcal_macros} once (main.tex).  Post-freeze exploratory analysis."]
    for k, v in M.M.items():
        L.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    F_MACROS.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"wrote {F_MACROS.relative_to(ROOT).as_posix()} ({len(M.M)} macros, no clash with {len(ex)} existing names)")
    return dict(n=len(M.M), clash=clash, existing_checked=len(ex))


# ------------------------------------------------------------------------------------------------ statements
FAILED: list[str] = []


def claim(ok: bool, text: str) -> None:
    if not ok:
        FAILED.append(text)


def statements(R: dict) -> list[dict]:
    """The statements of the subsection 'Post-freeze exploratory analysis: a consistent American calibration' of
    sections/F_results.tex (summarized in sections/08_results.tex) that are made in words."""
    st, cal, chk = R["stats"], R["calibration"], R["checks"]

    def c(kind, b, s="holdout"):
        return st[s][f"{kind}|{b}"]

    out = []

    def cl(ok, text):
        ok = bool(ok)
        out.append(dict(statement=text, holds=ok))
        claim(ok, text)

    ce = cal["holdout"]["eval"]
    ne = ce["not_exact_where_frozen_exact"]
    cl(ne["n"] == cal["holdout"]["events_eval"] - ce["exact_AmCal"] and (ne["n"] == 0 or ne["max_sig_AmCal"] < 1e-3),
       "holdout: every event where Kou-SEJ-Q-AmCal is not exact had an exact frozen fit, and there the least-squares "
       "solution set the background volatility to (numerically) zero")
    fg = chk.get("finer_grids", {})
    cl(fg.get("verdict") == "pass", "the finer-grid check passes (the finest grid moves no quote IV materially)")
    cl(R["sample"]["dropped_quotes_new_iv_nan"] == 0 and chk["reproduces_res_eep"]["verdict"] == "pass",
       "the evaluation uses the quotes of Table res-eep (no quote dropped; the frozen numbers are reproduced)")
    a = c("puts_nodiv", "calib")
    cl(a["Kou-SEJ-Q-Am"]["bias"].lo > 0 and a["Kou-SEJ-Q-Am"]["bias"].pt < 0.5,
       "holdout: the frozen American model over-priced the no-dividend puts at the calibration strikes, by a small "
       "amount (mean error above zero with its interval, below 0.5 points)")
    pdv, cdv = c("puts_div", "calib"), c("calls_div", "calib")
    cl(all(pdv[m]["bias"].pt > 0 and cdv[m]["bias"].pt < 0
           for m in ("Kou-SEJ-Q", "Kou-SEJ-Q-Am", "Kou-SEJ-Q-AmCal", "Kou-SEJ-Q-deAm")),
       "holdout: with a dividend in the option's life every calibrated model missed the calibration strikes in "
       "opposite directions (puts above, calls below the market)")
    cl(ce["sig_change_pct"]["median"] < 0,
       "holdout: the recalibration lowered the model's level (median background volatility change negative)")
    b_ = c("calls_nodiv", "calib")
    cl(abs(a["Kou-SEJ-Q-AmCal"]["bias"].pt) < 0.5 * abs(a["Kou-SEJ-Q-Am"]["bias"].pt)
       and abs(a["Kou-SEJ-Q-AmCal"]["bias"].pt) < 0.15 and abs(b_["Kou-SEJ-Q-AmCal"]["bias"].pt) < 0.15,
       "holdout: Kou-SEJ-Q-AmCal brought the mean errors of no-dividend puts and calls at the calibration strikes "
       "close to zero (below 0.15 points, less than half the frozen put error)")
    p = c("puts", 0)
    cl(p["Kou-SEJ-Q-AmCal vs Kou-SEJ-Q-Am"]["bias_diff"].hi < 0,
       "holdout: over all puts Kou-SEJ-Q-AmCal lowered the mean error of the frozen Kou-SEJ-Q-Am (interval below 0)")
    cl(p["Kou-SEJ-Q-AmCal vs Kou-SEJ-Q-Am"]["red"].lo > 0,
       "holdout: Kou-SEJ-Q-AmCal reduced the put RMSE of Kou-SEJ-Q-Am (interval above 0)")
    cl(p["share_removed Kou-SEJ-Q-AmCal"].pt < 50,
       "holdout: the recalibration removed less than half of the rise of the mean put error (only part of it)")
    ch = {b: c("puts", b)["amer_change"].pt for b in (1, 2, 3, "calib")}
    cl(ch[3] > 2 * ch[2] and ch[3] > ch[1] and ch[3] > ch["calib"],
       "holdout: the rise of the mean put error under Kou-SEJ-Q-Am was largest in the 0.65-0.85 bin (more than twice "
       "the at-the-money bin's)")
    cl(c("puts", 3)["share_removed Kou-SEJ-Q-AmCal"].pt < 20,
       "holdout: in the 0.65-0.85 bin the recalibration took back only a small part (< 20%) of that rise")
    cl(c("puts", 3)["Kou-SEJ-Q"]["bias"].lo > 0,
       "holdout: in the 0.65-0.85 bin the European Kou-SEJ-Q already over-priced the puts (interval above 0)")
    cc = c("calls", 0)["Kou-SEJ-Q-AmCal vs Kou-SEJ-Q-Am"]["red"]
    cl(cc.hi < 0 and cc.pt > -5, "holdout: Kou-SEJ-Q-AmCal had a slightly higher call RMSE than Kou-SEJ-Q-Am (interval "
                                 "below 0, by less than 5%)")
    ca = c("all", 0)["Kou-SEJ-Q-AmCal vs Kou-SEJ-Q-Am"]["red"]
    cl(ca.lo < 0 < ca.hi, "holdout: over all quotes the RMSE of Kou-SEJ-Q-AmCal and Kou-SEJ-Q-Am did not differ "
                          "(interval contains 0)")
    for kind, b in (("puts", 0), ("puts_nodiv", "calib")):
        x = c(kind, b)
        cl(x["Kou-SEJ-Q-AmCal"]["bias"].pt < x["Kou-SEJ-Q-deAm"]["bias"].pt < x["Kou-SEJ-Q-Am"]["bias"].pt,
           f"holdout: the mean error of Kou-SEJ-Q-deAm lies between those of Kou-SEJ-Q-AmCal and Kou-SEJ-Q-Am "
           f"({kind}, {b})")
    cl(ce["sig_deAm_vs_AmCal_pct_median"] > 0,
       "holdout: the de-Americanized calibration kept a higher background volatility than Kou-SEJ-Q-AmCal (median)")
    cl(st["dev"]["max_abs_rmse_diff_american_variants"] < 0.1,
       "development: the three American variants differ by less than 0.1 points of RMSE in every column")
    pq = c("puts", 0)["Kou-SEJ-Q-AmCal vs Kou-SEJ-Q"]
    cl(pq["red"].pt <= 0 and pq["red_vega"].pt < 0,
       "holdout: even calibrated consistently, the American price did not lower the put RMSE of the European "
       "Kou-SEJ-Q (IV difference and vega-scaled)")
    cl(c("calls_div", 0)["Kou-SEJ-Q-AmCal vs Kou-SEJ-Q"]["red"].lo > 0,
       "holdout: for calls with a dividend Kou-SEJ-Q-AmCal still cut the RMSE of the European Kou-SEJ-Q")
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--limit", type=int, default=0, help="price only the first N events (test run, own chunk tag)")
    ap.add_argument("--stage", choices=["all", "price", "check", "analyze"], default="all")
    ap.add_argument("--keep-chunks", action="store_true")
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, 8))
    t0 = time.time()
    run_info, check = None, None
    if args.stage in ("all", "price"):
        run_info = run_price(args.workers, args.max_minutes, args.limit, t0)
        log(f"price: {run_info['chunks_done']}/{run_info['chunks']} chunks, complete {run_info['complete']}")
        if args.limit:
            return
        if not run_info["complete"]:
            log("not complete: re-run to continue")
            return
        run_info.update(assemble(args.keep_chunks))
        run_info["finished_utc"] = utc()
        prev = json.loads(F_JSON.read_text(encoding="utf-8")) if F_JSON.exists() else {}
        prev["run"] = run_info          # kept by later --stage check / analyze runs
        kd.write_json(F_JSON, prev)
    if args.stage in ("all", "check"):
        check = run_check(args.workers)
    if args.stage in ("all", "check", "analyze"):
        R = analyze(check, run_info)
        if run_info is None and F_JSON.exists():
            R["run"] = json.loads(F_JSON.read_text(encoding="utf-8")).get("run")
        write_table(R)
        M = build_macros(R)
        R["macros"] = write_macros(M)
        R["macro_values"] = M.M
        R["statements"] = statements(R)
        from results_analysis import jsonable
        kd.write_json(F_JSON, jsonable(R))
        log(f"wrote {F_JSON.relative_to(ROOT).as_posix()}")
        if FAILED:
            raise SystemExit("statements of sections/F_results.tex (post-freeze American calibration) no longer "
                             "supported:\n  " + "\n  ".join(FAILED))


if __name__ == "__main__":
    main()
