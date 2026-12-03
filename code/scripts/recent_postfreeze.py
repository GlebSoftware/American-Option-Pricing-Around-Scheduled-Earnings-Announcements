"""recent_postfreeze.py -- post-freeze analyses of the recent study (Section 8.10), not pre-registered.

recent_price.py priced the recent sample before the main-study specification was frozen, and its results informed
that specification (deviations (i), (ii) and (iv) of Section 8.1).  This script adds three analyses that the review of
15 October 2026 asked for.  It reads the stored prices (data/derived/recent_priced.parquet) and re-runs the frozen
decomposition of recent_price.py (price_event, imported, without the finite-difference premium) only to recover the
per-event announcement variance, which recent_price.py does not store; it changes no price and no verdict.

1. BS-IVlong split.  BS-IVlong uses the ATM implied volatility of the longest quoted expiration.  When a chain has
   only three expirations, that expiration is the third, the evaluation expiration, and BS-IVlong coincides with the
   in-sample reference Mkt-ATM.  The errors and the mispricing captured relative to BS-IVlong are reported separately
   for events whose chain has three expirations (P_BS-IVlong equal to P_Mkt-ATM on every third-expiration quote) and
   for events with a fourth, longer expiration, with the bootstrap of recent_price.py (events, seed 20261013).
2. Firm-cluster bootstrap.  The intervals of recent_price.py resample events; the sample has a few events per firm.
   The mispricing captured (relative to BS-HV and to BS-IVlong) and the double-exponential shape gain of Kou-SEJ-Q
   over DJ-implied (wing and ATM bins) with events and with firms resampled.
3. Premium as a variance ratio.  recent_price.py reports the ratio of the root mean squared option-implied
   announcement s.d. to the root mean squared realized move, a ratio of standard deviations.  The main study's ratio
   (eq. premium) is a ratio of mean variances with the realized move corrected for the diffusion between the
   snapshots.  Here: the uncorrected variance ratio (the square of the reported ratio, same draws) and the
   diffusion-corrected one, z^2 = x^2 - hv^2 g / 252 with the vendor's historical volatility at d_pre and g trading
   days between the snapshots.

Outputs: tables/recent_postfreeze_macros.tex (prefix \\RecPf), tables/recent_ivlong_split.tex,
output/recent_postfreeze.json.  Checks (the script stops if one fails): the common sample and the event-bootstrap
statistics reproduce output/recent_results.json; the recomputed s.d. ratio equals the stored one.
Run (from the paper folder): python code/scripts/recent_postfreeze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
import recent_price as rp  # noqa: E402  (the frozen recent pricer: helpers and the per-event decomposition)

D, TAB, OUT = ROOT / "data", ROOT / "tables", ROOT / "output"
SEED = 20261013          # the seed of recent_price.boot_weights
NB = 1000
MODELS = rp.MODELS
HEADER = "% Written by code/scripts/recent_postfreeze.py -- do not edit by hand."


def boot(n, nb=NB, seed=SEED):
    return rp.boot_weights(n, nb, seed)


def cluster_w(keys, nb=NB, seed=SEED):
    codes, uniq = pd.factorize(pd.Series(np.asarray(keys)).astype(str), sort=True)
    G = len(uniq)
    C = np.random.default_rng(seed).multinomial(G, np.full(G, 1.0 / G), size=nb).astype(float)
    return C[:, codes], G


def mc(Q, m, b, W):
    s = Q.groupby("eid")[["AE_" + m, "AE_" + b]].sum()
    pt = 1 - s["AE_" + m].sum() / s["AE_" + b].sum()
    bs = 1 - (W @ s["AE_" + m].to_numpy()) / (W @ s["AE_" + b].to_numpy())
    return [float(pt), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]


def shape_gain(Q, W=None, keys=None):
    """1 - mean_ev RMSE(Kou-SEJ-Q) / mean_ev RMSE(DJ-implied) on Q, with draws W over its events (sorted by eid)."""
    a, c = rp.ev_rmse(Q, "Kou-SEJ-Q"), rp.ev_rmse(Q, "DJ-implied")
    pt = 1 - a.mean() / c.mean()
    bs = 1 - (W @ a.to_numpy()) / (W @ c.to_numpy())
    return [float(pt), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]


def f(x, d=2):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = s[1:] if float(s) == 0 else "$-$" + s[1:]
    return s


def fci(t, d=2):
    return f"{f(t[0], d)} [{f(t[1], d)}, {f(t[2], d)}]"


def fciw(t, d=2):
    return f"[{f(t[1], d)}, {f(t[2], d)}]"


def event_info() -> pd.DataFrame:
    """Per-event inputs of recent_price.main(): the same loop, without the FD premium and the quote metrics."""
    ev = pd.read_parquet(D / "derived" / "recent_events.parquet")
    ev = ev[ev.status == "ok"].copy()
    ch = pd.read_parquet(D / "raw" / "recent_chains.parquet")
    vh = pd.read_parquet(D / "raw" / "recent_volhist.parquet")[["date", "act_symbol", "hv_current"]].dropna()
    vh = vh.sort_values("date")
    rt = pd.read_parquet(D / "raw" / "recent_rates.parquet")[["date", "1_month"]].dropna().sort_values("date")
    vix = pd.read_csv(D / "raw" / "fred_VIXCLS.csv", na_values=[".", ""]).dropna()
    vix["date"] = pd.to_datetime(vix.observation_date)
    vix = vix.set_index("date").VIXCLS.sort_index()
    up_ev = pd.read_csv(D / "raw" / "recent_upcoming_events.csv", parse_dates=["event_date", "snapshot_date"])
    H = rp.history_moves(sorted(set(ev.symbol) | set(up_ev.symbol)), ev)

    def hv_at(s, d):
        g = vh[(vh.act_symbol == s) & (vh.date <= d)]
        return float(g.hv_current.iloc[-1]) if len(g) else np.nan

    def r_at(d):
        g = rt[rt.date <= d]
        return float(g["1_month"].iloc[-1]) / 100.0

    rows = []
    for i, e in enumerate(ev.itertuples()):
        hv = hv_at(e.symbol, e.d_pre)
        if not np.isfinite(hv):
            continue
        chain = ch[(ch.act_symbol == e.symbol) & (ch.event_date == e.E) & (ch.leg == "pre")]
        Hp = H[(H.symbol == e.symbol) & (H.E < e.E)]
        info, Q, _ = rp.price_event(i, e.symbol, e.E, e.when_kind == "BMO", e.d_pre, float(e.spot_pre),
                                    r_at(e.d_pre), hv, chain, Hp)
        info.pop("models", None)
        n_exp = int(chain.expiration.nunique())
        info.update(realized=float(e.realized_log_move), vix=float(vix.asof(e.d_pre)), gap=int(rp.ntd(e.d_pre, e.d_post)),
                    n_expirations=n_exp)
        rows.append(info)
    return pd.DataFrame(rows)


def main() -> None:
    Rj = json.loads((OUT / "recent_results.json").read_text(encoding="utf-8"))
    Q = pd.read_parquet(D / "derived" / "recent_priced.parquet")
    C0 = Q.dropna(subset=["IV_" + m for m in MODELS]).copy()
    C = C0[C0.exp_rank == 3].copy()
    nE = C.eid.nunique()
    # check: the common sample and the event-bootstrap MC of recent_price.py
    if nE != Rj["n_events_common"] or len(C) != Rj["n_quotes_common"]:
        raise SystemExit("check failed: common sample differs from recent_results.json")
    W = boot(nE)
    for m in ("DJ-implied", "Kou-SEJ-Q"):
        a = mc(C, m, "BS-HV", W)
        if max(abs(x - y) for x, y in zip(a, Rj["mc"][m]["vs_bshv"])) > 1e-12:
            raise SystemExit(f"check failed: MC of {m} differs from recent_results.json")
    out = dict(note="post-freeze analyses of the recent study, not pre-registered; see the module docstring")

    # 1. BS-IVlong split
    g = C.assign(same=np.isclose(C["P_BS-IVlong"], C["P_Mkt-ATM"], rtol=0, atol=1e-12)).groupby("eid").same
    three = g.all()
    if not ((g.all() == g.any()).all()):
        raise SystemExit("check failed: BS-IVlong equals Mkt-ATM on part of an event's quotes")
    split = {}
    for k, ids in (("three", three[three].index), ("four", three[~three].index)):
        Cs = C[C.eid.isin(ids)]
        Wk = boot(Cs.eid.nunique())
        split[k] = dict(n_events=int(Cs.eid.nunique()), n_quotes=int(len(Cs)), n_firms=int(Cs.symbol.nunique()),
                        rmse_ev={m: float(rp.ev_rmse(Cs, m).mean()) * 100 for m in MODELS},
                        mc_vs_ivlong={m: mc(Cs, m, "BS-IVlong", Wk) for m in ("DJ-implied", "Kou-SEJ-Q",
                                                                               "Kou-SEJ-Q-Am", "DJ-hist", "Kou-SEJ-P")},
                        mc_vs_bshv={m: mc(Cs, m, "BS-HV", Wk) for m in ("DJ-implied", "Kou-SEJ-Q", "Kou-SEJ-Q-Am")})
    out["ivlong_split"] = split

    # 2. firm-cluster bootstrap of MC and of the shape gain
    firm_of = C.groupby("eid").symbol.first().sort_index()
    Wf, nF = cluster_w(firm_of.to_numpy())
    cl = dict(n_firms=int(nF), n_events=int(nE), mc={})
    for m in ("DJ-implied", "Kou-SEJ-Q", "Kou-SEJ-Q-Am"):
        cl["mc"][m] = dict(vs_bshv_event=mc(C, m, "BS-HV", W), vs_bshv_firm=mc(C, m, "BS-HV", Wf),
                           vs_ivlong_event=mc(C, m, "BS-IVlong", W), vs_ivlong_firm=mc(C, m, "BS-IVlong", Wf))
    sg = {}
    for b in ("wing", "atm"):
        Cb = C[C.bin == b]
        ids = np.sort(Cb.eid.unique())
        we = boot(len(ids))
        wf, _ = cluster_w(Cb.groupby("eid").symbol.first().loc[ids].to_numpy())
        sg[b] = dict(event=shape_gain(Cb, we), firm=shape_gain(Cb, wf), n_events=int(len(ids)))
        if abs(sg[b]["event"][0] - Rj["shape_gain"][b]) > 1e-12:
            raise SystemExit("check failed: shape gain differs from recent_results.json")
    cl["shape_gain"] = sg
    out["firm_cluster"] = cl

    # 3. premium as a ratio of mean variances
    I = event_info()
    Ie = I[I.status == "ok"].dropna(subset=["sJ_Q"])
    num, den = Ie.sJ_Q.to_numpy() ** 2, Ie.realized.to_numpy() ** 2
    Wp = boot(len(Ie))
    sd = (np.sqrt(num.mean() / den.mean()), *np.percentile(np.sqrt((Wp @ num) / (Wp @ den)), [5, 95]))
    if max(abs(x - y) for x, y in zip(sd, Rj["premium_ratio"])) > 1e-12:
        raise SystemExit(f"check failed: s.d. ratio {sd} differs from recent_results.json {Rj['premium_ratio']}")
    var = (num.mean() / den.mean(), *np.percentile((Wp @ num) / (Wp @ den), [5, 95]))
    z2 = den - Ie.hv.to_numpy() ** 2 * Ie.gap.to_numpy() / 252.0
    varc = (num.mean() / z2.mean(), *np.percentile((Wp @ num) / (Wp @ z2), [5, 95]))
    vt = pd.qcut(Ie.vix.rank(method="first"), 3, labels=[1, 2, 3]).to_numpy()
    by_vix = {int(t): dict(var=float(num[vt == t].mean() / den[vt == t].mean()),
                           var_corrected=float(num[vt == t].mean() / z2[vt == t].mean())) for t in (1, 3)}
    out["premium"] = dict(n_events=int(len(Ie)), sd_ratio=list(map(float, sd)), var_ratio=list(map(float, var)),
                          var_ratio_corrected=list(map(float, varc)), by_vix=by_vix,
                          n_events_three_expirations=int((I.n_expirations == 3).sum()))
    # the statements sections/08b_recent.tex and F_results.tex make about these numbers
    failed = []

    def claim(ok, text):
        if not ok:
            failed.append(text)
    claim(split["three"]["n_events"] + split["four"]["n_events"] == nE, "the split covers every event")
    claim(split["three"]["mc_vs_ivlong"]["Kou-SEJ-Q"][2] < 0 < split["four"]["mc_vs_ivlong"]["Kou-SEJ-Q"][1]
          and split["four"]["mc_vs_ivlong"]["DJ-implied"][1] > 0,
          "relative to BS-IVlong: negative in three-expiration chains, positive where BS-IVlong is a forecast")
    claim(split["four"]["rmse_ev"]["Kou-SEJ-Q"] < split["four"]["rmse_ev"]["BS-IVlong"]
          and split["four"]["rmse_ev"]["DJ-implied"] < split["four"]["rmse_ev"]["BS-IVlong"],
          "four-expiration chains: the announcement models below BS-IVlong")
    claim(sg["wing"]["event"][1] < 0 < sg["wing"]["event"][2] and sg["atm"]["event"][2] < 0,
          "shape: the wing interval contains zero, the ATM interval excludes it (event bootstrap)")
    for m in ("Kou-SEJ-Q",):
        for k in ("vs_bshv", "vs_ivlong"):
            we = cl["mc"][m][k + "_event"][2] - cl["mc"][m][k + "_event"][1]
            wf = cl["mc"][m][k + "_firm"][2] - cl["mc"][m][k + "_firm"][1]
            claim(0.67 < wf / we < 1.5, f"firm-cluster interval of MC {k} similar to the event one ({wf:.3f} vs {we:.3f})")
    claim(out["premium"]["var_ratio_corrected"][1] < 1 < out["premium"]["var_ratio_corrected"][2],
          "the corrected variance ratio is close to one")
    if failed:
        raise SystemExit("statements of sections/08b_recent.tex no longer supported:\n  " + "\n  ".join(failed))
    (OUT / "recent_postfreeze.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    # macros
    t3, t4 = split["three"], split["four"]
    M = {"RecPfNthree": t3["n_events"], "RecPfNfour": t4["n_events"], "RecPfNqThree": f"{t3['n_quotes']:,}",
         "RecPfNqFour": f"{t4['n_quotes']:,}"}
    for k, o in (("Three", t3), ("Four", t4)):
        for m in MODELS:
            M[f"RecPfRMSE{rp.TAG[m]}{k}"] = f(o["rmse_ev"][m])
        for m, v in o["mc_vs_ivlong"].items():
            M[f"RecPfMCL{rp.TAG[m]}{k}"] = fci(v)
        for m, v in o["mc_vs_bshv"].items():
            M[f"RecPfMC{rp.TAG[m]}{k}"] = fci(v)
    M["RecPfNfirms"] = cl["n_firms"]
    for m, v in cl["mc"].items():
        t = rp.TAG[m]
        M[f"RecPfMC{t}Ev"] = fci(v["vs_bshv_event"])
        M[f"RecPfMC{t}Firm"] = fciw(v["vs_bshv_firm"])
        M[f"RecPfMCL{t}Ev"] = fci(v["vs_ivlong_event"])
        M[f"RecPfMCL{t}Firm"] = fciw(v["vs_ivlong_firm"])
    for b, nm in (("wing", "Wing"), ("atm", "ATM")):
        M[f"RecPfShape{nm}Ev"] = fci([x * 100 for x in sg[b]["event"]], 1)
        M[f"RecPfShape{nm}Firm"] = fciw([x * 100 for x in sg[b]["firm"]], 1)
        M[f"RecPfShape{nm}WorseEv"] = f(-sg[b]["event"][0] * 100, 1)
        M[f"RecPfShape{nm}WorseEvCI"] = f"[{f(-sg[b]['event'][2] * 100, 1)}, {f(-sg[b]['event'][1] * 100, 1)}]"
        M[f"RecPfShape{nm}WorseFirmCI"] = f"[{f(-sg[b]['firm'][2] * 100, 1)}, {f(-sg[b]['firm'][1] * 100, 1)}]"
    pr = out["premium"]
    M.update(RecPfPremSd=fci(pr["sd_ratio"]), RecPfPremVar=fci(pr["var_ratio"]),
             RecPfPremVarCorr=fci(pr["var_ratio_corrected"]), RecPfPremVarLowVix=f(by_vix[1]["var"]),
             RecPfPremVarHighVix=f(by_vix[3]["var"]), RecPfPremN=pr["n_events"])
    L = [HEADER + "  Loaded by sections/08b_recent.tex."]
    for k, v in M.items():
        if not k.isalpha():
            raise SystemExit(f"invalid macro name {k}")
        L.append(f"\\providecommand{{\\{k}}}{{{v}}}")
    (TAB / "recent_postfreeze_macros.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # table: the third expiration by the length of the chain
    rows = []
    for m in MODELS:
        cells = [m, f(t3["rmse_ev"][m]), f(t4["rmse_ev"][m]),
                 fci(t3["mc_vs_ivlong"][m]) if m in t3["mc_vs_ivlong"] else "--",
                 fci(t4["mc_vs_ivlong"][m]) if m in t4["mc_vs_ivlong"] else "--"]
        rows.append(" & ".join(cells) + " \\\\")
    T = [HEADER, "\\begin{table}[tbp]", "\\centering",
         "\\caption{Post-freeze analysis of Table~\\ref{tab:recent-errors} (not pre-registered): the third expiration "
         f"by the length of the chain. Three expirations: {t3['n_events']} events ({t3['n_quotes']:,} quotes), in "
         "which the longest quoted expiration is the third, so BS-IVlong uses the ATM implied volatility of the "
         "evaluation expiration and coincides with Mkt-ATM; four expirations: "
         f"{t4['n_events']} events ({t4['n_quotes']:,} quotes), in which BS-IVlong uses a longer expiration. RMSE in "
         "implied-volatility points (event average) and mispricing captured relative to BS-IVlong with 90\\% event "
         "bootstrap intervals (1,000 draws, the bootstrap of Table~\\ref{tab:recent-mc}).}",
         "\\label{tab:recent-ivlong-split}", "\\footnotesize",
         "\\begin{tabular}{lrrll}", "\\toprule",
         " & \\multicolumn{2}{c}{RMSE (event avg.)} & \\multicolumn{2}{c}{MC relative to BS-IVlong} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "Model & Three exp. & Four exp. & Three exp. & Four exp. \\\\", "\\midrule"] + rows + [
         "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TAB / "recent_ivlong_split.tex").write_text("\n".join(T) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in M.items()}, indent=0))


if __name__ == "__main__":
    main()
