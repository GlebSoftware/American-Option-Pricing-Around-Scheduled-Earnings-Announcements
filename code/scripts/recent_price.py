"""recent_price.py -- price the recent announcements (May 2025 - Oct 2026) of 31 firms with large past announcement
moves and the 24 announcements scheduled after the 2026-10-12 snapshot (ex-ante), with information available at the
pre-event snapshot only.

Ex-ante block (amendment of 15 October 2026, a bug fix): only the expirations that contain the announcement enter
(price_event's rule), so the calibration pair is the two shortest such expirations, as in the recent study, and every
column of tables/exante_forecasts.tex refers to the first of them; the ATM straddle and the 25-delta quotes pass the
quote filters; a straddle with an undefined model price is printed as '--'.  The first version used the nearest
quoted expiration, which for most events ends before the announcement (archived by code/scripts/exante_stamp.py).
Tables print negative numbers with a math minus and no negative zero; nothing else of the recent study changed.

Models (European unless stated; q = 0):
  BS-HV       Black-Scholes, sigma = vendor hv_current at d_pre (background-volatility proxy)
  BS-IVlong   Black-Scholes, sigma = ATM IV of the longest quoted expiration at d_pre
  Mkt-ATM     Black-Scholes, sigma = ATM IV of the quote's own expiration (market reference)
  DJ-hist     BS with total variance hv^2 T + sJ2_hist (Dubinsky-Johannes with historical announcement variance)
  DJ-implied  BS with total variance sig_bg^2 T + sJ2 from the two-expiry decomposition at d_pre
  Kou-SEJ-P   Kou-SEJ: background hv, lambda = 0, DE announcement law fitted to the firm's prior announcement
              moves (shape from the sign-split MLE, scale from the diffusion-corrected second moment)
  Kou-SEJ-Q   Kou-SEJ: background and announcement variance from the two-expiry decomposition, shape from the
              firm's historical law (symmetric if no history)
  Kou-SEJ-Q-Am  Kou-SEJ-Q American: COS European price + early-exercise premium (FD American - FD European, puts)

Outputs: data/derived/recent_priced.parquet, data/derived/exante_forecasts.parquet, tables/recent_errors.tex,
tables/recent_mc.tex, tables/recent_byname.tex, tables/recent_predictions.tex, tables/exante_forecasts.tex,
tables/recent_macros.tex, figures/fig_recent_showcase.pdf, figures/fig_recent_errors.pdf,
output/recent_results.json, output/exante_hash.txt.
Run: python code/scripts/recent_price.py [--workers W] [--no-fd]
"""
from __future__ import annotations
import os, sys, json, hashlib, argparse, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from kousej.model import Kou, ScheduledJump, KouSEJ  # noqa: E402
from kousej import price_european_cos  # noqa: E402
from kousej.fd import price_fd, Option, Grid  # noqa: E402
from kousej import data as kd  # noqa: E402

D, TAB, FIG, OUT = ROOT / "data", ROOT / "tables", ROOT / "figures", ROOT / "output"
sys.path.insert(0, str(ROOT / "code" / "scripts"))
from data_recent import nyse_trading_days as _ntd_ext  # noqa: E402  (pandas holiday rules, 2019-2027)
TD = pd.DatetimeIndex(_ntd_ext("2019-01-01", "2027-12-31"))
TDv = TD.values.astype("datetime64[ns]")
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
MODELS = ["BS-HV", "BS-IVlong", "Mkt-ATM", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-Am"]
TAG = {"BS-HV": "BSHV", "BS-IVlong": "BSIVlong", "Mkt-ATM": "MktATM", "DJ-hist": "DJhist",
       "DJ-implied": "DJimpl", "Kou-SEJ-P": "KouP", "Kou-SEJ-Q": "KouQ", "Kou-SEJ-Q-Am": "KouQAm"}
RENAME = {"FB": "META"}
SNAP_UP = pd.Timestamp("2026-10-12")


def _ns(x):
    x = pd.to_datetime(x)
    if isinstance(x, pd.Timestamp):
        return np.datetime64(x.to_datetime64(), "ns")
    return pd.DatetimeIndex(x).values.astype("datetime64[ns]")


def ntd(a, b):
    """Trading days t with a < t <= b."""
    return np.searchsorted(TDv, _ns(b), "right") - np.searchsorted(TDv, _ns(a), "right")


def prev_td(d):
    return TD[np.searchsorted(TDv, _ns(d), "left") - 1]


def next_td(d):
    return TD[np.searchsorted(TDv, _ns(d), "right")]


def is_bmo(w):
    return isinstance(w, str) and w.lower().startswith("before")


# ------------------------------------------------------------------ announcement history
def history_moves(symbols, ev):
    syms = set(symbols) | {k for k, v in RENAME.items() if v in symbols}
    ec = pd.read_parquet(D / "raw" / "earnings_calendar.parquet")
    ec = ec[ec.act_symbol.isin(syms)].copy()
    ec["act_symbol"] = ec.act_symbol.replace(RENAME)
    ec = ec[(ec.date >= "2020-01-22") & (ec.date <= "2025-04-22")].sort_values(["act_symbol", "date"])
    ec["nxt"] = ec.groupby("act_symbol").date.shift(-1)
    ec = ec[ec.nxt.isna() | ((ec.nxt - ec.date).dt.days > 30)]
    ps = pd.read_parquet(D / "derived" / "parity_spot.parquet",
                         columns=["effective_date", "act_symbol", "S_parity", "parity_ok"],
                         filters=[("act_symbol", "in", sorted(syms))])
    ps = ps[ps.parity_ok].copy()
    ps["act_symbol"] = ps.act_symbol.replace(RENAME)
    ps = ps.groupby(["act_symbol", "effective_date"]).S_parity.median()
    iv = pd.read_parquet(D / "derived" / "atm_iv.parquet", columns=["effective_date", "act_symbol", "dte", "atm_iv"],
                         filters=[("act_symbol", "in", sorted(syms))])
    iv["act_symbol"] = iv.act_symbol.replace(RENAME)
    iv = iv[(iv.dte >= 7) & iv.atm_iv.notna()].sort_values("dte").groupby(["act_symbol", "effective_date"]).atm_iv.first()
    rows = []
    have = set(ps.index.get_level_values(0))
    for s, g in ec.groupby("act_symbol"):
        if s not in have:
            continue
        ss = ps.loc[s]
        dates = ss.index.values.astype("datetime64[ns]")
        for E, w in zip(g.date, g["when"]):
            bmo = is_bmo(w)
            pre_t = prev_td(E) if bmo else pd.Timestamp(E)
            post_t = pd.Timestamp(E) if bmo else next_td(E)
            i = np.searchsorted(dates, _ns(pre_t), "right") - 1
            j = np.searchsorted(dates, _ns(post_t), "left")
            if i < 0 or j >= len(dates):
                continue
            dpre, dpost = pd.Timestamp(dates[i]), pd.Timestamp(dates[j])
            if ntd(dpre, pre_t) > 3 or ntd(post_t, dpost) > 3:
                continue
            rows.append(dict(symbol=s, E=pd.Timestamp(E), d_pre=dpre, d_post=dpost,
                             move=float(np.log(ss.iloc[j] / ss.iloc[i])), gap=int(ntd(dpre, dpost)),
                             sig=float(iv.get((s, dpost), np.nan)), src="frozen"))
    for r in ev.itertuples():
        rows.append(dict(symbol=r.symbol, E=r.E, d_pre=r.d_pre, d_post=r.d_post, move=float(r.realized_log_move),
                         gap=int(ntd(r.d_pre, r.d_post)), sig=float(r.atm_iv_post_used), src="recent"))
    H = pd.DataFrame(rows)
    H["sig"] = H.sig.fillna(H.groupby("symbol").sig.transform("median"))
    H["z2"] = H.move ** 2 - H.sig ** 2 * H.gap / 252.0
    return H.sort_values(["symbol", "E"]).reset_index(drop=True)


def hist_law(Hs):
    n = len(Hs)
    if n < 4:
        return None
    var = float(np.mean(Hs.z2))
    if not np.isfinite(var) or var <= 0:
        return None
    mv = Hs.move.to_numpy()
    up, dn = mv[mv > 0], -mv[mv < 0]
    if len(up) and len(dn):
        p, mu, md = len(up) / n, up.mean(), dn.mean()
    else:
        p, mu, md = 0.5, np.abs(mv).mean(), np.abs(mv).mean()
    return dict(n=n, var=var, p=p, mu=mu, md=md, rms=float(np.sqrt(np.mean(mv ** 2))))


def scaled_law(p, mu, md, var):
    EZ = p * mu - (1 - p) * md
    v = 2 * p * mu ** 2 + 2 * (1 - p) * md ** 2 - EZ ** 2
    c = np.sqrt(var / v)
    return p, max(1.0 / (c * mu), 1.5), max(1.0 / (c * md), 1e-3)


def de_abs_mean(p, e1, e2):
    return p / e1 + (1 - p) / e2


# ------------------------------------------------------------------ chains
def prep(c, S, r, d):
    c = c.copy()
    c["T"] = ntd(d, c.expiration) / 252.0
    c["is_call"] = c.call_put.astype(str).str.lower().str.startswith("c").to_numpy()
    c["mid"] = (c.bid + c.ask) / 2
    c["rel_spread"] = (c.ask - c.bid) / c.mid
    K, T, ic = c.strike.to_numpy(float), c["T"].to_numpy(float), c.is_call.to_numpy(bool)
    ok_t = T > 0
    for col, px in (("iv_mkt", c.mid), ("iv_bid", c.bid), ("iv_ask", c.ask)):
        out = np.full(len(c), np.nan)
        m = ok_t & (px.to_numpy(float) > 0)
        if m.any():
            out[m] = kd.implied_vol(px.to_numpy(float)[m], S, K[m], T[m], r, ic[m])
        c[col] = out
    iv = c.iv_mkt.to_numpy(float)
    good = np.isfinite(iv) & ok_t
    dl, vg = np.full(len(c), np.nan), np.full(len(c), np.nan)
    dl[good] = kd.bs_delta(S, K[good], T[good], r, iv[good], ic[good])
    vg[good] = kd.bs_vega(S, K[good], T[good], r, iv[good])
    c["delta"], c["vega"] = dl, vg
    ad = np.abs(dl)
    c["ok"] = ((c.bid > 0) & (c.ask > c.bid) & (c.mid >= 0.20) & (c.rel_spread <= 0.20) & (iv > 0.05) & (iv < 3)
               & (ad >= 0.15) & (ad <= 0.85)).to_numpy()
    return c


def atm_iv(cx, S):
    if cx.empty:
        return np.nan
    k = cx.strike.to_numpy(float)
    ks = k[np.argmin(np.abs(k - S))]
    v = cx.loc[cx.strike == ks, "iv_mkt"].to_numpy(float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def parity_spot(c, r, d):
    for x in sorted(c.expiration.unique()):
        g = c[(c.expiration == x) & (c.bid > 0) & (c.ask > 0)]
        m = (g.bid + g.ask) / 2
        g = g.assign(mid=m)
        cp = g.pivot_table(index="strike", columns=g.call_put.astype(str).str.lower().str[0], values="mid")
        if not {"c", "p"} <= set(cp.columns):
            continue
        cp = cp.dropna()
        if len(cp) < 2:
            continue
        T = ntd(d, x) / 252.0
        if T <= 0:
            continue
        k = cp.index.to_numpy(float)
        near = np.argsort(np.abs(cp.c - cp.p).to_numpy())[:3]
        return float(np.median(cp.c.to_numpy()[near] - cp.p.to_numpy()[near] + k[near] * np.exp(-r * T)))
    return np.nan


def bsp(S, K, T, r, sig, ic):
    return kd.bs_price(S, K, T, r, sig, ic)


def cos_prices(model, S, K, T, ic):
    out = np.empty(len(K))
    for kind, m in (("call", ic), ("put", ~ic)):
        if m.any():
            out[m] = price_european_cos(model, S, K[m], T, kind)
    return out


def two_exp(v1, T1, a1, v2, T2, a2):
    """Solve v_i T_i = s2 T_i + a_i J2 for (s2, J2)."""
    if a1 and a2:
        s2 = (T2 * v2 - T1 * v1) / (T2 - T1)
        return s2, T1 * v1 - s2 * T1
    if (not a1) and a2:
        return v1, T2 * (v2 - v1)
    return np.nan, np.nan



def calib_q(shp, t_E, r, S, c, ex1, ex2, T_of, atm, s2, J2):
    """Q calibration: choose background sigma and announcement variance so that the Kou-SEJ ATM implied
    volatilities of the two shortest expirations equal the market's (shape from the historical law)."""
    from scipy.optimize import least_squares
    tg = []
    for x in (ex1, ex2):
        k = c[c.expiration == x].strike.to_numpy(float)
        tg.append((float(k[np.argmin(np.abs(k - S))]), T_of[x], atm[x]))

    def build(th):
        p, e1, e2 = scaled_law(*shp, float(np.exp(th[1])))
        return KouSEJ(Kou(sigma=float(np.exp(th[0])), r=r), ScheduledJump(t_E, p, e1, e2))

    def res(th):
        m, out = build(th), []
        for K, T, a in tg:
            ivs = []
            for kind, ic in (("call", True), ("put", False)):
                pr = np.atleast_1d(price_european_cos(m, S, np.array([K]), T, kind))
                ivs.append(kd.implied_vol(pr, S, np.array([K]), np.array([T]), r, np.array([ic]))[0])
            out.append(np.nanmean(ivs) - a)
        return np.nan_to_num(np.array(out), nan=1.0)

    th0 = np.log([np.sqrt(s2), J2])
    try:
        sol = least_squares(res, th0, xtol=1e-12, ftol=1e-12, max_nfev=200)
        th, ok = sol.x, bool(np.max(np.abs(sol.fun)) < 1e-4)
    except Exception:
        th, ok = th0, False
    return build(th), float(np.exp(th[0])), float(np.exp(th[1])), ok

# ------------------------------------------------------------------ one event
def price_event(eid, sym, E, bmo, d, S, r, hv, chain, Hprior, keep_all=False):
    c = prep(chain, S, r, d)
    exps = sorted(c.expiration.unique())
    contains = (lambda x: x >= E) if bmo else (lambda x: x > E)
    T_of = {x: ntd(d, x) / 252.0 for x in exps}
    atm = {x: atm_iv(c[c.expiration == x], S) for x in exps}
    cand = [x for x in exps if ntd(d, x) >= 5 and np.isfinite(atm[x])]
    info = dict(eid=eid, symbol=sym, E=E, d_pre=d, S=S, r=r, hv=hv, status="ok")
    if len(cand) < 2 or not contains(cand[1]):
        info["status"] = "no_two_expirations"
        return info, None, None
    ex1, ex2 = cand[0], cand[1]
    ex3 = cand[2] if len(cand) > 2 else None
    n = int(ntd(d, E)) - (1 if bmo else 0)
    t_E = (max(n, 0) + 0.01) / 252.0
    s2, J2 = two_exp(atm[ex1] ** 2, T_of[ex1], contains(ex1), atm[ex2] ** 2, T_of[ex2], contains(ex2))
    if not (np.isfinite(s2) and s2 > 0 and J2 > 0):
        J2b = T_of[ex1] * (atm[ex1] ** 2 - hv ** 2) if contains(ex1) else np.nan
        s2, J2, qflag = (hv ** 2, J2b, "fallback_hv") if (np.isfinite(J2b) and J2b > 0) else (np.nan, np.nan, "fail")
    else:
        qflag = "two_expiry"
    law = hist_law(Hprior)
    info.update(ex1=ex1, ex2=ex2, T1=T_of[ex1], T2=T_of[ex2], atm1=atm[ex1], atm2=atm[ex2], t_E=t_E,
                sig_bg_Q=np.sqrt(s2) if np.isfinite(s2) else np.nan, sJ_Q=np.sqrt(J2) if np.isfinite(J2) else np.nan,
                qflag=qflag, n_hist=0 if law is None else law["n"],
                sJ_P=np.nan if law is None else np.sqrt(law["var"]), rms_hist=np.nan if law is None else law["rms"])
    mP = mQ = None
    if law is not None:
        p, e1, e2 = scaled_law(law["p"], law["mu"], law["md"], law["var"])
        mP = KouSEJ(Kou(sigma=hv, r=r), ScheduledJump(t_E, p, e1, e2))
        info.update(EabsZ_P=de_abs_mean(p, e1, e2), pP=p)
    if np.isfinite(J2):
        shp = (law["p"], law["mu"], law["md"]) if law is not None else (0.5, 1.0, 1.0)
        mQ, sbQ, J2Q, okQ = calib_q(shp, t_E, r, S, c, ex1, ex2, T_of, atm, s2, J2)
        p, e1, e2 = mQ.jump.p, mQ.jump.eta1, mQ.jump.eta2
        info.update(EabsZ_Q=de_abs_mean(p, e1, e2), pQ=p, sig_bg_Qk=sbQ, sJ_Qk=np.sqrt(J2Q), calibQ=okQ)
    rows, fd_tasks = [], []
    for x in [e_ for e_ in (ex1, ex2, ex3) if e_ is not None]:
        q = c[(c.expiration == x) & (c.ok | keep_all)].copy()
        if q.empty:
            continue
        T, a = T_of[x], contains(x)
        K, ic = q.strike.to_numpy(float), q.is_call.to_numpy(bool)
        q["P_BS-HV"] = bsp(S, K, T, r, hv, ic)
        q["P_BS-IVlong"] = bsp(S, K, T, r, atm[exps[-1]], ic)
        q["P_Mkt-ATM"] = bsp(S, K, T, r, atm[x], ic)
        q["P_DJ-hist"] = bsp(S, K, T, r, np.sqrt((hv ** 2 * T + a * law["var"]) / T), ic) if law else np.nan
        q["P_DJ-implied"] = bsp(S, K, T, r, np.sqrt((s2 * T + a * J2) / T), ic) if np.isfinite(J2) else np.nan
        q["P_Kou-SEJ-P"] = cos_prices(mP, S, K, T, ic) if mP is not None else np.nan
        q["P_Kou-SEJ-Q"] = cos_prices(mQ, S, K, T, ic) if mQ is not None else np.nan
        q["P_Kou-SEJ-Q-Am"] = q["P_Kou-SEJ-Q"]
        q["exp_rank"] = {ex1: 1, ex2: 2, ex3: 3}[x]
        if mQ is not None:
            for idx, k_, c_ in zip(q.index, K, ic):
                if not c_:
                    fd_tasks.append((eid, idx, mQ, float(k_), float(T), float(S)))
        rows.append(q.assign(eid=eid, symbol=sym, E=E, d_pre=d, S=S, r=r))
    Q = pd.concat(rows) if rows else None
    info["models"] = (mP, mQ)
    return info, Q, fd_tasks


def _fd_task(t):
    eid, idx, model, K, T, S = t
    try:
        am = price_fd(model, Option(K, T, "put"), Grid(400, 200), american=True).price(S)
        eu = price_fd(model, Option(K, T, "put"), Grid(400, 200), american=False).price(S)
        return eid, idx, float(am) - float(eu)
    except Exception:
        return eid, idx, np.nan


# ------------------------------------------------------------------ metrics helpers
def add_model_ivs(Q):
    S, K, T, r = (Q[c].to_numpy(float) for c in ("S", "strike", "T", "r"))
    ic = Q.is_call.to_numpy(bool)
    for m in MODELS:
        p = Q["P_" + m].to_numpy(float)
        iv = np.full(len(Q), np.nan)
        g = np.isfinite(p) & (p > 0)
        iv[g] = kd.implied_vol(p[g], S[g], K[g], T[g], r[g], ic[g])
        Q["IV_" + m] = iv
        Q["E_" + m] = iv - Q.iv_mkt.to_numpy(float)
        Q["AE_" + m] = np.abs(p - Q.mid.to_numpy(float))
        Q["IN_" + m] = (p >= Q.bid.to_numpy(float)) & (p <= Q.ask.to_numpy(float))
    return Q


def boot_weights(n, nb=1000, seed=20261013):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=nb).astype(float)


def mc_stat(Q, m, b, W=None):
    s = Q.groupby("eid")[["AE_" + m, "AE_" + b]].sum()
    pt = 1 - s["AE_" + m].sum() / s["AE_" + b].sum()
    if W is None:
        W = boot_weights(len(s))
    bs = 1 - (W @ s["AE_" + m].to_numpy()) / (W @ s["AE_" + b].to_numpy())
    return pt, np.percentile(bs, 5), np.percentile(bs, 95)


def ev_rmse(Q, m):
    return Q.assign(e2=Q["E_" + m] ** 2).groupby("eid").e2.mean() ** 0.5


def rmse_red(Q, m, b, nb=1000):
    a, c = ev_rmse(Q, m), ev_rmse(Q, b)
    W = boot_weights(len(a), nb)
    pt = 1 - a.mean() / c.mean()
    bs = 1 - (W @ a.to_numpy()) / (W @ c.to_numpy())
    return pt, np.percentile(bs, 5), np.percentile(bs, 95)


def f2(x, d=2):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s   # no negative zero


def tcell(c):
    """Table cell: a hyphen that starts a number becomes a math minus (macros keep the plain hyphen)."""
    import re
    return re.sub(r"(?<![\w$\\])-(?=\d)", "$-$", c) if isinstance(c, str) else c


def fci(t, d=2):
    return f"{f2(t[0], d)} [{f2(t[1], d)}, {f2(t[2], d)}]"


def write_table(path, caption, label, header, rows, align, note=None, size="\\small", fit=True):
    L = ["% Written by code/scripts/recent_price.py -- do not edit by hand.", "\\begin{table}[tbp]", "\\centering",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}", size] + (["\\resizebox{\\linewidth}{!}{%"] if fit else []) + [
         f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    L += [r if isinstance(r, str) else " & ".join(tcell(c) for c in r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}" + ("}" if fit else "")]
    if note:
        L += ["\\par\\smallskip\\begin{minipage}{0.95\\linewidth}\\footnotesize " + note + "\\end{minipage}"]
    L += ["\\end{table}"]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8,
                         "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    return plt


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--no-fd", action="store_true")
    args = ap.parse_args()
    t0 = dt.datetime.now(dt.timezone.utc)

    ev = pd.read_parquet(D / "derived" / "recent_events.parquet")
    ev = ev[ev.status == "ok"].copy()
    ch = pd.read_parquet(D / "raw" / "recent_chains.parquet")
    vh = pd.read_parquet(D / "raw" / "recent_volhist.parquet")[["date", "act_symbol", "hv_current"]].dropna()
    vh = vh.sort_values("date")
    rt = pd.read_parquet(D / "raw" / "recent_rates.parquet")[["date", "1_month"]].dropna().sort_values("date")
    vix = pd.read_csv(D / "raw" / "fred_VIXCLS.csv", na_values=[".", ""]).dropna()
    vix["date"] = pd.to_datetime(vix.observation_date)
    vix = vix.set_index("date").VIXCLS.sort_index()
    upc = pd.read_parquet(D / "raw" / "recent_upcoming_chains.parquet")
    up_ev = pd.read_csv(D / "raw" / "recent_upcoming_events.csv", parse_dates=["event_date", "snapshot_date"])
    syms = sorted(set(ev.symbol) | set(up_ev.symbol))
    H = history_moves(syms, ev)

    def hv_at(s, d):
        g = vh[(vh.act_symbol == s) & (vh.date <= d)]
        return float(g.hv_current.iloc[-1]) if len(g) else np.nan

    def r_at(d):
        g = rt[rt.date <= d]
        return float(g["1_month"].iloc[-1]) / 100.0

    infos, Qs, tasks = [], [], []
    for i, e in enumerate(ev.itertuples()):
        hv = hv_at(e.symbol, e.d_pre)
        if not np.isfinite(hv):
            continue
        chain = ch[(ch.act_symbol == e.symbol) & (ch.event_date == e.E) & (ch.leg == "pre")]
        Hp = H[(H.symbol == e.symbol) & (H.E < e.E)]
        info, Q, ft = price_event(i, e.symbol, e.E, e.when_kind == "BMO", e.d_pre, float(e.spot_pre), r_at(e.d_pre),
                                  hv, chain, Hp)
        info.update(realized=float(e.realized_log_move), straddle_move=float(e.straddle_implied_move),
                    vix=float(vix.asof(e.d_pre)), d_post=e.d_post, spot_post=float(e.spot_post), year=int(e.year))
        infos.append(info)
        if Q is not None:
            Qs.append(Q)
            tasks += ft
    Q = pd.concat(Qs, ignore_index=False).reset_index(names="qidx")

    eep = {}
    if not args.no_fd and tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for eid, idx, v in pool.map(_fd_task, tasks, chunksize=8):
                eep[(eid, idx)] = v
        key = list(zip(Q.eid, Q.qidx))
        add = np.array([eep.get(k, 0.0) for k in key])
        Q["EEP"] = np.where(Q.is_call, 0.0, add)
        Q["P_Kou-SEJ-Q-Am"] = Q["P_Kou-SEJ-Q"] + np.nan_to_num(Q.EEP)
    else:
        Q["EEP"] = np.nan
    Q = add_model_ivs(Q)
    Q["absdelta"] = Q.delta.abs()
    Q["bin"] = pd.cut(Q.absdelta, [0.15, 0.35, 0.65, 0.85], labels=["wing", "atm", "deep"], include_lowest=True)
    Q["sm"] = np.log(Q.strike / Q.S) / (Q.groupby(["eid", "exp_rank"]).iv_mkt.transform("median") * np.sqrt(Q["T"]))
    I = pd.DataFrame([{k: v for k, v in d.items() if k != "models"} for d in infos])
    Q = Q.merge(I[["eid", "year", "vix", "sJ_P"]], on="eid", how="left")
    Q.drop(columns=[c for c in Q.columns if Q[c].dtype == object and c not in ("symbol", "call_put", "event_when", "leg")],
           errors="ignore").to_parquet(D / "derived" / "recent_priced.parquet")

    ALL = [m for m in MODELS]
    C0 = Q.dropna(subset=["IV_" + m for m in ALL]).copy()  # common sample: every model defined
    CA = C0[C0.exp_rank <= 2].copy()
    C = C0[C0.exp_rank == 3].copy()  # out-of-sample expiration: the main evaluation sample
    metA = {m: dict(rmse_ev=float(ev_rmse(CA, m).mean()) * 100, bias=float(CA["E_" + m].mean()) * 100,
                    inside=float(CA["IN_" + m].mean()) * 100) for m in ALL}
    nE, nQ, nF = C.eid.nunique(), len(C), C0.symbol.nunique()
    R = dict(n_events_ok=int(len(ev)), n_events_priced=int(Q.eid.nunique()), n_events_common=int(nE),
             n_quotes_all=int(len(Q)), n_quotes_common=int(nQ), n_firms_common=int(nF),
             qflag=I.qflag.value_counts().to_dict(), status=I.status.value_counts().to_dict(),
             n_hist_median=float(I.n_hist.median()))
    W = boot_weights(nE)

    # --- errors table
    rows, met = [], {}
    for m in ALL:
        e = C["E_" + m]
        mm = dict(rmse_pool=float(np.sqrt(np.mean(e ** 2))) * 100, rmse_ev=float(ev_rmse(C, m).mean()) * 100,
                  bias=float(e.mean()) * 100, mae=float(C["AE_" + m].mean()),
                  mape=float((C["AE_" + m] / C.mid)[C.mid >= 1].mean()) * 100, inside=float(C["IN_" + m].mean()) * 100)
        met[m] = mm
        rows.append([m, f2(mm["rmse_pool"]), f2(mm["rmse_ev"]), f2(mm["bias"]), f2(mm["mae"], 3), f2(mm["mape"], 1),
                     f2(mm["inside"], 1)])
    rows = ([r"\multicolumn{7}{l}{\emph{A. Third expiration (out of sample except for Mkt-ATM, and for BS-IVlong in "
             r"chains with three expirations)}} \\"]
            + rows + [r"\midrule", r"\multicolumn{7}{l}{\emph{B. Two shortest expirations (ATM fitted by Mkt-ATM, "
                      r"DJ-implied and Kou-SEJ-Q)}} \\"]
            + [[m, "", f2(metA[m]["rmse_ev"]), f2(metA[m]["bias"]), "", "", f2(metA[m]["inside"], 1)] for m in ALL])
    R["metrics"] = met
    R["metrics_fitted"] = metA
    R["n_events_B"], R["n_quotes_B"], R["n_quotes_A"] = int(C.eid.nunique()), int(len(C)), int(len(CA))
    write_table(TAB / "recent_errors.tex",
                f"Pre-event pricing errors for recent announcements of {nF} large firms with large past announcement "
                f"moves (May 2025 to October 2026). Panel A: {len(C):,} quotes of the third-shortest expiration in "
                f"{C.eid.nunique()} events, which no calibrated model uses; Mkt-ATM uses its ATM implied volatility, "
                "and so does BS-IVlong in the events whose chain has only three expirations, where the longest "
                "quoted expiration is the third. Panel B: "
                f"{len(CA):,} quotes of the two "
                "shortest expirations, whose ATM implied volatilities Mkt-ATM, DJ-implied and Kou-SEJ-Q fit by "
                "construction. Common sample in which every model is defined. Errors are model minus market, in implied-volatility points (RMSE pooled "
                "over quotes and averaged over per-event RMSEs; bias = mean signed error), in dollars (MAE), relative "
                "to the mid for mids of at least \\$1 (MAPE), and the share of model prices inside the bid--ask spread.",
                "tab:recent-errors", ["Model", "RMSE (pooled)", "RMSE (event avg.)", "Bias", "MAE (\\$)", "MAPE (\\%)",
                                      "Inside (\\%)"], rows, "lrrrrrr",
                note="BS-HV: vendor 30-day historical volatility at the pre-event close; BS-IVlong: ATM IV of the "
                     "longest quoted expiration; Mkt-ATM: ATM IV of the quote's own expiration; DJ: Black--Scholes "
                     "with announcement variance (historical or two-expiry implied); Kou-SEJ-P/Q: scheduled "
                     "double-exponential announcement jump with historical (P) or option-implied (Q) variance; -Am: "
                     "American (finite-difference early-exercise premium added to puts).")

    # --- mispricing captured
    rows, mcs = [], {}
    for m in ["DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Kou-SEJ-Q-Am", "Mkt-ATM"]:
        d = dict(vs_bshv=mc_stat(C, m, "BS-HV", W), vs_ivlong=mc_stat(C, m, "BS-IVlong", W))
        for b in ("wing", "atm"):
            Cb = C[C.bin == b]
            d["bshv_" + b] = mc_stat(Cb, m, "BS-HV", boot_weights(Cb.eid.nunique()))
        for y in (2025, 2026):
            Cy = C[C.year == y]
            d[f"bshv_{y}"] = mc_stat(Cy, m, "BS-HV", boot_weights(Cy.eid.nunique()))
        mcs[m] = d
        rows.append([m, fci(d["vs_bshv"]), fci(d["vs_ivlong"]), f2(d["bshv_wing"][0]), f2(d["bshv_atm"][0]),
                     f2(d["bshv_2025"][0]), f2(d["bshv_2026"][0])])
    R["mc"] = {m: {k: list(map(float, v)) for k, v in d.items()} for m, d in mcs.items()}
    write_table(TAB / "recent_mc.tex",
                "Mispricing captured, $\\mathrm{MC}=1-\\sum|V_{\\mathrm{model}}-\\mathrm{mid}|/\\sum|V_{\\mathrm{bench}}-"
                "\\mathrm{mid}|$, ratio of sums over the common sample of Table~\\ref{tab:recent-errors}, with 90\\% "
                "event block-bootstrap intervals (1,000 draws). Columns 4--7 use BS-HV as the benchmark within "
                "subsamples: wing quotes ($0.15\\le|\\Delta|<0.35$), at-the-money quotes ($0.35\\le|\\Delta|\\le0.65$), "
                "and announcement year.", "tab:recent-mc",
                ["Model", "vs BS-HV", "vs BS-IVlong", "Wing", "ATM", "2025", "2026"], rows, "lllrrrr")

    # --- by name
    rows = []
    for s, g in C.groupby("symbol"):
        e_ = ev[ev.symbol == s]
        rows.append([s, str(g.eid.nunique()), f2(ev_rmse(g, "BS-HV").mean() * 100, 1),
                     f2(ev_rmse(g, "DJ-implied").mean() * 100, 1), f2(ev_rmse(g, "Kou-SEJ-Q").mean() * 100, 1),
                     f2(e_.straddle_implied_move.median() * 100, 1), f2(e_.realized_log_move.abs().median() * 100, 1)])
    write_table(TAB / "recent_byname.tex",
                "Pre-event RMSE in implied-volatility points by firm (out-of-sample expiration, event average; Events: "
                "the firm's events in the common sample of Table~\\ref{tab:recent-errors}), and the median "
                "straddle-implied and absolute realized moves over all the firm's events of "
                "Table~\\ref{tab:recent-universe} (\\%).", "tab:recent-byname",
                ["Firm", "Events", "BS-HV", "DJ-implied", "Kou-SEJ-Q", "Implied move", "$|$Realized$|$"], rows,
                "lrrrrrr", size="\\footnotesize")

    # --- predictions (output/preregistration.md)
    red = {m: rmse_red(C, m, "BS-HV") for m in ["DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q"]}
    redb = {(m, b): rmse_red(C[C.bin == b], m, "BS-HV") for m in ["DJ-implied", "Kou-SEJ-Q"] for b in ("wing", "atm")}
    terc = pd.qcut(I.set_index("eid").sJ_P.rank(method="first"), 3, labels=[1, 2, 3])
    C["histT"] = C.eid.map(terc)
    redh = {t: rmse_red(C[C.histT == t], "Kou-SEJ-Q", "BS-HV") for t in (1, 3)}
    atm_rm = {m: float(ev_rmse(C[C.bin == "atm"], m).mean()) * 100 for m in ALL}
    vixT = pd.qcut(I.set_index("eid").vix.rank(method="first"), 3, labels=[1, 2, 3])
    C["vixT"] = C.eid.map(vixT)
    C["sprT"] = pd.qcut(C.rel_spread.rank(method="first"), 3, labels=[1, 2, 3])
    rv = {t: float(np.sqrt(np.mean(C[C.vixT == t]["E_Kou-SEJ-Q"] ** 2))) * 100 for t in (1, 2, 3)}
    rs = {t: float(np.sqrt(np.mean(C[C.sprT == t]["E_Kou-SEJ-Q"] ** 2))) * 100 for t in (1, 2, 3)}
    rm = {m: float(ev_rmse(C, m).mean()) * 100 for m in ALL}
    imp = {b: 1 - ev_rmse(C[C.bin == b], "Kou-SEJ-Q").mean() / ev_rmse(C[C.bin == b], "DJ-implied").mean()
           for b in ("wing", "atm")}
    bias_bin = {(m, b): float(C[C.bin == b]["E_" + m].mean()) * 100 for m in ("BS-HV", "DJ-implied")
                for b in ("wing", "atm", "deep")}
    Ie = I[I.status == "ok"].dropna(subset=["sJ_Q"])
    Wp = boot_weights(len(Ie))
    num, den = Ie.sJ_Q.to_numpy() ** 2, Ie.realized.to_numpy() ** 2
    ratio = (np.sqrt(num.mean() / den.mean()),
             *np.percentile(np.sqrt((Wp @ num) / (Wp @ den)), [5, 95]))
    vt = pd.qcut(Ie.vix.rank(method="first"), 3, labels=[1, 2, 3])
    ratio_v = {t: float(np.sqrt(Ie[vt == t].sJ_Q.pow(2).mean() / Ie[vt == t].realized.pow(2).mean())) for t in (1, 3)}
    Ib = Ie.dropna(subset=["EabsZ_P", "EabsZ_Q"])
    mae_P = float(np.mean(np.abs(Ib.EabsZ_P - Ib.realized.abs()))) * 100
    mae_Q = float(np.mean(np.abs(Ib.EabsZ_Q - Ib.realized.abs()))) * 100
    verdict = lambda ok: "holds" if ok else "fails"
    P = [
        ("P1", "Event-jump models cut pre-event RMSE vs BS-HV by $\\ge30\\%$",
         "; ".join(f"{m} {f2(red[m][0]*100,0)}\\%" for m in red), verdict(all(v[0] >= 0.30 for v in red.values())),
         "post-event leg not priced"),
        ("P2a", "Reduction larger in the wings than at the money",
         f"Kou-SEJ-Q wing {f2(redb[('Kou-SEJ-Q','wing')][0]*100,0)}\\%, ATM {f2(redb[('Kou-SEJ-Q','atm')][0]*100,0)}\\%",
         verdict(redb[("Kou-SEJ-Q", "wing")][0] > redb[("Kou-SEJ-Q", "atm")][0]), ""),
        ("P2b", "Reduction larger for high past-move firms",
         f"top tercile {f2(redh[3][0]*100,0)}\\%, bottom {f2(redh[1][0]*100,0)}\\%", verdict(redh[3][0] > redh[1][0]), ""),
        ("P3", "No model beats Mkt-ATM at the money",
         f"Mkt-ATM {f2(atm_rm['Mkt-ATM'])} vs best other {f2(min(v for k, v in atm_rm.items() if k != 'Mkt-ATM'))}",
         verdict(atm_rm["Mkt-ATM"] <= min(v for k, v in atm_rm.items() if k != "Mkt-ATM")), ""),
        ("P4", "Residuals largest in top VIX and top spread terciles",
         f"VIX {f2(rv[1])}/{f2(rv[2])}/{f2(rv[3])}; spread {f2(rs[1])}/{f2(rs[2])}/{f2(rs[3])}",
         verdict(rv[3] == max(rv.values()) and rs[3] == max(rs.values())), "Kou-SEJ-Q RMSE by tercile"),
        ("P5", "Implied announcement variance beats historical",
         f"DJ {f2(rm['DJ-implied'])} vs {f2(rm['DJ-hist'])}; Kou {f2(rm['Kou-SEJ-Q'])} vs {f2(rm['Kou-SEJ-P'])}",
         verdict(rm["DJ-implied"] < rm["DJ-hist"] and rm["Kou-SEJ-Q"] < rm["Kou-SEJ-P"]), ""),
        ("P6", "DE shape helps mainly in the wings; $<5\\%$ at the money",
         f"gain $1-$RMSE ratio, wing {f2(imp['wing']*100,1)}\\%, ATM {f2(imp['atm']*100,1)}\\%",
         verdict(imp["wing"] > imp["atm"] and abs(imp["atm"]) < 0.05),
         "Kou-SEJ-Q vs DJ-implied; negative: Kou-SEJ-Q worse"),
        ("P7", "BS-HV under-prices; DJ under-prices wings relative to ATM",
         f"BS-HV bias {f2(bias_bin[('BS-HV','wing')],1)}/{f2(bias_bin[('BS-HV','atm')],1)}/{f2(bias_bin[('BS-HV','deep')],1)}; "
         f"DJ wing$-$ATM {f2(bias_bin[('DJ-implied','wing')]-bias_bin[('DJ-implied','atm')],1)}",
         verdict(all(bias_bin[("BS-HV", b)] < 0 for b in ("wing", "atm", "deep"))
                 and bias_bin[("DJ-implied", "wing")] < bias_bin[("DJ-implied", "atm")]), "vol points"),
        ("P8", "Implied announcement sd exceeds realized; more so in high VIX; P forecasts moves better",
         f"ratio {fci(ratio)}; VIX low/high {f2(ratio_v[1])}/{f2(ratio_v[3])}; MAE P {f2(mae_P,1)} vs Q {f2(mae_Q,1)}",
         verdict(ratio[0] > 1 and ratio_v[3] > ratio_v[1] and mae_P < mae_Q), ""),
    ]
    write_table(TAB / "recent_predictions.tex",
                "Pre-registered predictions (output/preregistration.md, written before any pricing error was computed) "
                "evaluated on the out-of-sample expiration of the recent sample, with a simpler reading than "
                "Tables~\\ref{tab:res-predictions} and~\\ref{tab:res-predictions-b}: no intervals, and a prediction "
                "holds only if every stated component holds. RMSE in implied-volatility points, event averages unless "
                "stated; reductions relative to BS-HV. P2a, P2b, P4 and P6 are judged on Kou-SEJ-Q only (P2 of the "
                "main study on four models); the P2b terciles are those of the historical announcement s.d.\\ of the "
                "recent events. P4: Kou-SEJ-Q RMSE pooled over the quotes of each tercile, with VIX terciles of the "
                "recent events and relative-spread terciles of the recent quotes (the main study uses event averages "
                "and cut points of its development sample). P6: gain "
                "$1-\\overline{\\mathrm{RMSE}}_{\\text{Kou-SEJ-Q}}/\\overline{\\mathrm{RMSE}}_{\\text{DJ-implied}}$.",
                "tab:recent-predictions", ["", "Prediction", "Measured", "Verdict"],
                [[a, b, c + (f" ({e})" if e else ""), v] for a, b, c, v, e in P],
                "l>{\\raggedright\\arraybackslash}p{4.6cm}>{\\raggedright\\arraybackslash}p{7.0cm}l",
                size="\\footnotesize", fit=False)
    R["predictions"] = {a: dict(text=b, measured=c, verdict=v) for a, b, c, v, e in P}
    R.update(red={k: list(map(float, v)) for k, v in red.items()}, atm_rmse=atm_rm, rmse_ev=rm,
             premium_ratio=list(map(float, ratio)), premium_ratio_vix=ratio_v, mae_P=mae_P, mae_Q=mae_Q,
             shape_gain=imp, bias_bin={f"{k[0]}|{k[1]}": v for k, v in bias_bin.items()})
    pe = C[(~C.is_call) & C.EEP.notna()]
    R["eep"] = dict(n=int(len(pe)), median=float(pe.EEP.median()), p95=float(pe.EEP.quantile(.95)),
                    median_pct=float((pe.EEP / pe["P_Kou-SEJ-Q"]).median() * 100),
                    p95_pct=float((pe.EEP / pe["P_Kou-SEJ-Q"]).quantile(.95) * 100))

    # --- figures
    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    edges = np.arange(-2.0, 2.01, 0.5)
    C["smb"] = pd.cut(C.sm, edges)
    for k, m in enumerate(["BS-HV", "DJ-hist", "DJ-implied", "Kou-SEJ-P", "Kou-SEJ-Q", "Mkt-ATM"]):
        g = C.groupby(["smb", "eid"], observed=True)["E_" + m].mean().groupby(level=0, observed=True)
        mu, se = g.mean() * 100, g.std() / np.sqrt(g.count()) * 100
        xc = np.array([iv.mid for iv in mu.index])
        ax.errorbar(xc + (k - 2.5) * 0.04, mu.values, yerr=1.645 * se.values, marker="os^v<>"[k], ms=3.5, lw=1,
                    capsize=1.5, color=OKABE[[0, 1, 2, 3, 5, 6][k]], label=m)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel(r"standardized moneyness $\ln(K/S)/(\sigma_{\mathrm{ATM}}\sqrt{T})$")
    ax.set_ylabel("model $-$ market IV (vol. points)")
    ax.legend(ncol=3, frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIG / "fig_recent_errors.pdf")
    plt.close(fig)

    Iok = I[(I.status == "ok")].copy()
    Iok["absmove"] = Iok.realized.abs()
    nq1 = C0[C0.exp_rank == 1].groupby("eid").size()
    Iok = Iok[Iok.eid.map(nq1).fillna(0) >= 12].sort_values("absmove", ascending=False)
    show = Iok.drop_duplicates("symbol").head(8)
    fig, axs = plt.subplots(4, 2, figsize=(6.3, 7.6))
    for a_, (_, s) in zip(axs.ravel(), show.iterrows()):
        mP, mQ = next(d["models"] for d in infos if d["eid"] == s.eid)
        q = Q[(Q.eid == s.eid) & (Q.exp_rank == 1)]
        otm = q[(q.is_call & (q.strike >= s.S)) | (~q.is_call & (q.strike < s.S))]
        x = np.log(otm.strike / s.S)
        a_.errorbar(x, otm.iv_mkt * 100, yerr=[(otm.iv_mkt - otm.iv_bid).clip(lower=0) * 100,
                                               (otm.iv_ask - otm.iv_mkt).clip(lower=0) * 100],
                    fmt="o", ms=2.5, lw=0.6, color="0.25", label="market (bid–ask)")
        kk = s.S * np.exp(np.linspace(x.min(), x.max(), 40))
        T1 = s.T1
        for mod, lab, col in ((mP, "Kou-SEJ-P", OKABE[3]), (mQ, "Kou-SEJ-Q", OKABE[5])):
            if mod is None:
                continue
            ic = kk >= s.S
            pr = cos_prices(mod, s.S, kk, T1, ic)
            ivc = kd.implied_vol(pr, s.S, kk, np.full(len(kk), T1), s.r, ic)
            a_.plot(np.log(kk / s.S), ivc * 100, color=col, lw=1.2, label=lab)
        a_.axhline(s.hv * 100, color=OKABE[0], lw=0.8, ls=":", label="BS-HV")
        if np.isfinite(s.sJ_Q):
            a_.axhline(np.sqrt((s.sig_bg_Q ** 2 * T1 + s.sJ_Q ** 2) / T1) * 100, color=OKABE[2], lw=0.8, ls="--",
                       label="DJ-implied")
        po = ch[(ch.act_symbol == s.symbol) & (ch.event_date == s.E) & (ch.leg == "post")]
        if len(po):
            cpo = prep(po, s.spot_post, s.r, s.d_post)
            xp = sorted(x_ for x_ in cpo.expiration.unique() if ntd(s.d_post, x_) >= 3)[:1]
            if xp:
                g = cpo[(cpo.expiration == xp[0]) & cpo.ok]
                g = g[(g.is_call & (g.strike >= s.spot_post)) | (~g.is_call & (g.strike < s.spot_post))]
                a_.plot(np.log(g.strike / s.spot_post), g.iv_mkt * 100, "s", ms=2.2, mfc="none", color=OKABE[6],
                        label="market after")
        a_.set_title(f"{s.symbol}, {pd.Timestamp(s.E):%Y-%m-%d} (move {s.realized*100:+.1f}%)")
        a_.set_xlabel(r"$\ln(K/S)$")
        a_.set_ylabel("IV (%)")
        from matplotlib.ticker import MaxNLocator
        a_.xaxis.set_major_locator(MaxNLocator(5))
    # one legend for the figure, above the panels (a legend inside a panel covered its quotes)
    hl = {}
    for a_ in axs.ravel():
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    fig.legend(list(hl.values()), list(hl.keys()), loc="upper center", ncol=len(hl), frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "fig_recent_showcase.pdf")
    plt.close(fig)
    R["showcase"] = [dict(symbol=s.symbol, E=str(pd.Timestamp(s.E).date()), move=float(s.realized)) for _, s in show.iterrows()]

    # --- ex-ante forecasts
    xrows, xq = [], []
    for j, u in enumerate(up_ev.itertuples()):
        cu = upc[upc.act_symbol == u.symbol]
        if cu.empty:
            continue
        r_ = r_at(SNAP_UP)
        S = parity_spot(cu, r_, SNAP_UP)
        hv = hv_at(u.symbol, SNAP_UP)
        bmo = is_bmo(u.event_when)
        # only the expirations that contain the announcement (price_event's rule): the calibration pair is then the
        # two shortest such expirations, as in the recent study, and every column below refers to the first of them
        E_ = pd.Timestamp(u.event_date)
        cu_in = cu[(cu.expiration >= E_) if bmo else (cu.expiration > E_)]
        info, Qx, _ = price_event(10_000 + j, u.symbol, u.event_date, bmo, SNAP_UP, S, r_, hv, cu_in,
                                  H[H.symbol == u.symbol], keep_all=True)
        if Qx is None:
            xrows.append(dict(symbol=u.symbol, E=u.event_date, when=u.event_when, status=info["status"]))
            continue
        q1 = Qx[Qx.exp_rank == 1]
        q1ok = q1[q1.ok]
        # ATM straddle: the strike nearest the spot at which both the call and the put pass the quote filters
        both = q1ok.groupby("strike").is_call.agg(lambda v: bool(v.any() and (~v).any()))
        kb = both[both].index.to_numpy(float)
        atmq = q1ok[q1ok.strike == kb[np.argmin(np.abs(kb - S))]] if len(kb) else q1ok.iloc[0:0]
        strad = lambda col: float(atmq[col].sum(min_count=2)) / S if len(atmq) == 2 else np.nan
        mk = float(((atmq.bid + atmq.ask) / 2).sum(min_count=2)) / S if len(atmq) == 2 else np.nan
        q1v = q1ok[q1ok.iv_mkt.notna()]
        def wing(call):
            g = q1v[q1v.is_call == call]
            if g.empty:
                return np.nan, np.nan
            i_ = (g.delta.abs() - 0.25).abs().idxmin()
            row = g.loc[i_]
            p = row["P_Kou-SEJ-Q"]
            ivq = kd.implied_vol(np.array([p]), S, np.array([row.strike]), np.array([row["T"]]), r_, np.array([call]))[0] \
                if np.isfinite(p) else np.nan
            return float(row.iv_mkt), float(ivq)
        wp, wc = wing(False), wing(True)
        xrows.append(dict(symbol=u.symbol, E=u.event_date, when=u.event_when if isinstance(u.event_when, str) else "",
                          S=S, ex1=info["ex1"], dte=int(round(info["T1"] * 252)), atm1=info["atm1"], mkt_move=mk,
                          sJ_Q=info["sJ_Q"], sJ_P=info["sJ_P"], n_hist=info["n_hist"],
                          move_P=strad("P_Kou-SEJ-P"), move_HV=strad("P_BS-HV"), move_DJh=strad("P_DJ-hist"),
                          wing_put_mkt=wp[0], wing_put_Q=wp[1], wing_call_mkt=wc[0], wing_call_Q=wc[1], status="ok"))
        xq.append(Qx)
    X = pd.DataFrame(xrows)
    if xq:
        XQ = pd.concat(xq)
        XQ = XQ[[c for c in XQ.columns if not c.startswith(("IN_",)) and XQ[c].dtype != object or c in ("symbol", "call_put")]]
        XQ.to_parquet(D / "derived" / "exante_forecasts.parquet")
    rows = []
    for x in X.itertuples():
        if x.status != "ok":
            rows.append([x.symbol, f"{pd.Timestamp(x.E):%m-%d}",
                         "\\multicolumn{9}{l}{no two usable expirations containing the event}"])
            continue
        w = "B" if str(x.when).lower().startswith("before") else ("A" if x.when else "A*")
        rows.append([x.symbol, f"{pd.Timestamp(x.E):%m-%d} {w}", f2(x.S, 2),
                     f"{pd.Timestamp(x.ex1):%m-%d}/{int(x.dte)}",
                     f2(x.atm1 * 100, 1), f2(x.mkt_move * 100, 1), f2(x.sJ_Q * 100, 1), f2(x.sJ_P * 100, 1),
                     f2(x.move_P * 100, 1), f2((x.wing_put_Q - x.wing_put_mkt) * 100, 1),
                     f2((x.wing_call_Q - x.wing_call_mkt) * 100, 1)])
    write_table(TAB / "exante_forecasts.tex",
                f"Ex-ante model prices for announcements scheduled after the {SNAP_UP:%d %B %Y} close, computed from "
                "that snapshot only. Event: date and timing (A after close, B before open, A* timing not yet announced, "
                "treated as after close). Exp./DTE: nearest expiration containing the event, the shorter of the two "
                "calibration expirations (the two shortest that contain the event, as in Section~\\ref{sec:recent}), "
                "and trading days to it; every other column refers to that expiration. ATM IV: the at-the-money "
                "implied volatility the calibration uses (strike nearest the spot); Mkt move: straddle-implied move, "
                "mid of the ATM straddle / spot at the strike nearest the spot whose call and put both pass the quote "
                "filters of Section~\\ref{sec:recent} (-- if no strike does); $\\sigma_J^{Q}$: two-expiry implied "
                "announcement s.d.; $\\sigma_J^{P}$: diffusion-corrected historical announcement s.d.; P move: the "
                "same straddle / spot under Kou-SEJ-P (-- without a historical law); last two columns: Kou-SEJ-Q "
                "minus market IV at the 25-delta put and call among the quotes that pass the filters (vol.\\ points). "
                "All in \\%.", "tab:exante",
                ["Firm", "Event", "Spot", "Exp./DTE", "ATM IV", "Mkt move", "$\\sigma_J^{Q}$", "$\\sigma_J^{P}$",
                 "P move", "25$\\Delta$P", "25$\\Delta$C"], rows, "llrlrrrrrrr", size="\\scriptsize")
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    hs = []
    for f in (TAB / "exante_forecasts.tex", D / "derived" / "exante_forecasts.parquet"):
        if f.exists():
            hs.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT).as_posix()}")
    (OUT / "exante_hash.txt").write_text(f"# written {stamp} (snapshot {SNAP_UP.date()})\n" + "\n".join(hs) + "\n")
    R["exante"] = dict(n=int(len(X)), n_ok=int((X.status == "ok").sum()), stamp=stamp,
                       sha256_table=hs[0].split()[0] if hs else None,
                       median_mkt_move=float(X.mkt_move.median() * 100) if "mkt_move" in X else None,
                       median_move_P=float(X.move_P.median() * 100) if "move_P" in X else None)

    # --- macros
    M = {"RecEvents": nE, "RecFirms": nF, "RecQuotes": f"{nQ:,}", "RecEventsOk": len(ev),
         "RecEventsPriced": R["n_events_priced"], "RecQuotesFit": f"{len(CA):,}", "RecEventsFit": int(CA.eid.nunique()), "RecCalibOK": int(I.get("calibQ", pd.Series(dtype=bool)).fillna(False).sum()), "RecHistMedian": f"{R['n_hist_median']:.0f}",
         "RecEEPmed": f"{R['eep']['median']:.3f}", "RecEEPpNF": f"{R['eep']['p95']:.3f}",
         "RecEEPmedPct": f"{R['eep']['median_pct']:.2f}", "RecEEPpNFPct": f"{R['eep']['p95_pct']:.2f}",
         "RecPremRatio": fci(ratio), "RecPremLowVix": f2(ratio_v[1]), "RecPremHighVix": f2(ratio_v[3]),
         "RecMaeP": f2(mae_P, 1), "RecMaeQ": f2(mae_Q, 1), "RecShapeWing": f2(imp["wing"] * 100, 1),
         "RecShapeATM": f2(imp["atm"] * 100, 1), "RecExN": R["exante"]["n_ok"], "RecExStamp": stamp,
         "RecExHash": (R["exante"]["sha256_table"] or "")[:16]}
    for m in ALL:
        t = TAG[m]
        M[f"RecRMSE{t}"] = f2(met[m]["rmse_ev"])
        M[f"RecBias{t}"] = f2(met[m]["bias"])
        M[f"RecInside{t}"] = f2(met[m]["inside"], 1)
        M[f"RecFitRMSE{t}"] = f2(metA[m]["rmse_ev"])
    for m, d in mcs.items():
        M[f"RecMC{TAG[m]}"] = fci(d["vs_bshv"])
        M[f"RecMCL{TAG[m]}"] = fci(d["vs_ivlong"])
    for m, v in red.items():
        M[f"RecRed{TAG[m]}"] = f2(v[0] * 100, 0)
    for k_, v in R["predictions"].items():
        M["RecVerdict" + k_.replace("P", "P")] = v["verdict"]
    lines = ["% Written by code/scripts/recent_price.py -- do not edit by hand."]
    for k_, v in M.items():
        name = "".join(ch_ for ch_ in k_.translate(str.maketrans("0123456789", "ZABCDEFGHI")) if ch_.isalpha())
        lines.append(f"\\providecommand{{\\{name}}}{{{v}}}")
    (TAB / "recent_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    R["runtime_s"] = (dt.datetime.now(dt.timezone.utc) - t0).total_seconds()
    (OUT / "recent_results.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps({k: R[k] for k in ("n_events_priced", "n_events_common", "n_quotes_common", "qflag", "status",
                                         "runtime_s")}, default=str))
    for m in ALL:
        print(f"{m:14s} RMSE_ev {met[m]['rmse_ev']:6.2f}  bias {met[m]['bias']:6.2f}  inside {met[m]['inside']:5.1f}")
    for k_, v in R["predictions"].items():
        print(k_, v["verdict"], "|", v["measured"])
    print("EEP", R["eep"], "| exante", R["exante"])


if __name__ == "__main__":
    main()
