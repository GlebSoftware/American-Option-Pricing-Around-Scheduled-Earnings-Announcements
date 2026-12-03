"""Shared helpers for the verification scripts: paths, logging, LaTeX tables, JSON merging, figure style and
the figure renderers that combine data from ``verify_core.py`` and ``verify_scheduled.py``.

Every number that appears in a table is also written to ``output/verification.json`` (merged from the two
per-script JSON files) so that the text can quote it without retyping.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
PAPER = CODE.parent
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"
OUTPUT = PAPER / "output"
for _d in (TABLES, FIGURES, OUTPUT):
    _d.mkdir(parents=True, exist_ok=True)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

# Validated color-blind-safe categorical palette (fixed order; dataviz reference palette).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
GRAY = "#6f6e6a"
MARKERS = ["o", "s", "D", "^", "v", "P", "X"]
FIG_W = 5.2            # inches, suited to 0.8\textwidth with 1in margins on A4
JSON_CORE = OUTPUT / "verification_core.json"
JSON_SCHED = OUTPUT / "verification_scheduled.json"
JSON_ALL = OUTPUT / "verification.json"
LOG_CORE = OUTPUT / "verification_core_log.txt"
LOG_SCHED = OUTPUT / "verification_scheduled_log.txt"
LOG_ALL = OUTPUT / "verification_log.txt"


# =============================================================================
# Logging
# =============================================================================
class Log:
    """Print and collect lines; ``save`` writes them to ``path`` and rebuilds the merged log."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lines: List[str] = []
        self.t0 = time.perf_counter()

    def __call__(self, s: str = "") -> None:
        print(s)
        sys.stdout.flush()
        self.lines.append(str(s))

    def section(self, title: str) -> None:
        self("")
        self("=" * 78)
        self(title)
        self("=" * 78)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        rebuild_log()


def rebuild_log() -> None:
    parts = []
    for p in (LOG_CORE, LOG_SCHED):
        if p.exists():
            parts.append(p.read_text(encoding="utf-8"))
    if parts:
        LOG_ALL.write_text("\n".join(parts), encoding="utf-8")


# =============================================================================
# JSON
# =============================================================================
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(path: Path, data: dict) -> None:
    Path(path).write_text(json.dumps(_jsonable(data), indent=1), encoding="utf-8")
    merge_json()


def load_json(path: Path) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def merge_json() -> None:
    merged = {}
    for key, p in (("core", JSON_CORE), ("scheduled", JSON_SCHED)):
        d = load_json(p)
        if d is not None:
            merged[key] = {k: v for k, v in d.items() if k != "figure_data"}
    JSON_ALL.write_text(json.dumps(merged, indent=1), encoding="utf-8")


# =============================================================================
# Number formatting for LaTeX
# =============================================================================
def fnum(x, nd: int = 6) -> str:
    """Plain fixed-point number (``--`` for nan/None)."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}"


def fsci(x, nd: int = 2, signed: bool = False) -> str:
    r"""Scientific notation as ``$1.50\times10^{-2}$`` (``--`` for nan/None, ``0`` for exact zero)."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    if x == 0:
        return "$0$"
    s = f"{x:{'+' if signed else ''}.{nd}e}"
    mant, exp = s.split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def fint(x) -> str:
    return "--" if x is None else f"{int(x):d}"


def fsigned(x, nd: int = 6) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:+.{nd}f}"


# =============================================================================
# LaTeX tables (booktabs, plain numbers, caption + label)
# =============================================================================
def wrap_tex(text: str, width: int) -> List[str]:
    """Greedy line wrap at spaces that never breaks inside ``$...$`` or ``{...}`` groups."""
    tokens = text.split(" ")
    lines: List[str] = []
    cur: List[str] = []
    cur_len = 0
    open_math = False
    depth = 0
    for tok in tokens:
        glued = cur and (open_math or depth > 0)
        if cur and not glued and cur_len + 1 + len(tok) > width:
            lines.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(tok)
        cur_len += len(tok) + (1 if cur_len else 0)
        if tok.count("$") % 2 == 1:
            open_math = not open_math
        depth += tok.count("{") - tok.count("}")
    if cur:
        lines.append(" ".join(cur))
    return lines


_WRAP_WIDTH = {r"\small": 72, r"\footnotesize": 84, r"\scriptsize": 96}


def write_table(name: str, caption: str, label: str, colspec: str, header: Sequence[Sequence[str]],
                rows: Iterable, notes: Optional[str] = None, size: str = r"\small", placement: str = "t",
                cmidrules: Optional[Sequence[str]] = None, colsep: str = "4pt",
                generator: Optional[str] = None) -> Path:
    """Write ``tables/<name>`` (booktabs).

    ``header`` is a list of header rows (each a list of cell strings); ``rows`` is an iterable of either a list
    of cell strings, the string ``"midrule"``, ``("panel", text)`` for a full-width italic panel title, or
    ``("text", text)`` for a full-width plain text row.  ``cmidrules`` are raw ``\\cmidrule`` commands placed
    after the first header row; ``colsep`` sets ``\\tabcolsep`` inside the float.  ``generator`` names the
    writing script(s) in the first comment line (default: the running script); the joint tables pass both
    scripts, so that the file does not depend on which of the two wrote it last.
    """
    ncol = len(colspec.replace("@{}", "").replace("|", ""))
    who = generator or f"code/scripts/{Path(sys.argv[0]).name if sys.argv else 'verify'}"
    out = [f"% generated by {who} -- do not edit by hand",
           f"\\begin{{table}}[{placement}]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
           f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
           f"\\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    header = [h for h in header if any(str(c).strip() for c in h)]
    for k, h in enumerate(header):
        out.append(" & ".join(h) + r" \\")
        if k == 0 and cmidrules:
            out.extend(cmidrules)
    if header:
        out.append(r"\midrule")
    first_panel = not header
    for row in rows:
        if isinstance(row, str) and row == "midrule":
            out.append(r"\midrule")
        elif isinstance(row, tuple) and row and row[0] == "panel":
            if not first_panel:
                out.append(r"\midrule")
            first_panel = False
            for line in wrap_tex(row[1], _WRAP_WIDTH.get(size, 90)):
                out.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{line}}}}} \\\\")
            out.append(r"\addlinespace[2pt]")
        elif isinstance(row, tuple) and row and row[0] == "text":
            for line in wrap_tex(row[1], _WRAP_WIDTH.get(size, 90)):
                out.append(f"\\multicolumn{{{ncol}}}{{l}}{{{line}}} \\\\")
        else:
            out.append(" & ".join(str(c) for c in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        out += [r"\par\smallskip", r"\begin{minipage}{0.96\linewidth}\footnotesize", notes, r"\end{minipage}"]
    out.append(r"\end{table}")
    path = TABLES / name
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


# =============================================================================
# Parallel map (Windows-safe; falls back to serial)
# =============================================================================
def pmap(fn: Callable, items: Sequence, workers: int = 1) -> list:
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(it) for it in items]
    try:
        with ProcessPoolExecutor(max_workers=min(workers, len(items))) as ex:
            return list(ex.map(fn, items))
    except Exception as exc:  # noqa: BLE001  (pickling / sandbox issues -> serial)
        print(f"  [pmap] parallel execution failed ({exc!r}); running serially")
        return [fn(it) for it in items]


def default_workers() -> int:
    return max(1, min(6, (os.cpu_count() or 2) - 2))


# =============================================================================
# Figures
# =============================================================================
def setup_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "axes.prop_cycle": matplotlib.cycler(color=COLORS),
    })
    return plt


def plain_log_ticks(ax, values, axis: str = "x", fmt: str = "{:g}") -> None:
    """Put plain-number ticks at ``values`` on a logarithmic axis (no minor labels)."""
    import matplotlib.ticker as mt

    values = sorted(set(float(v) for v in values))
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(mt.FixedLocator(values))
    a.set_major_formatter(mt.FixedFormatter([fmt.format(v) for v in values]))
    a.set_minor_locator(mt.NullLocator())
    a.set_minor_formatter(mt.NullFormatter())


def save_fig(fig, name: str, log: Optional[Log] = None) -> Path:
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, format="pdf")
    import matplotlib.pyplot as plt

    plt.close(fig)
    if log is not None:
        log(f"  saved figures/{name}")
    return path


def render_figures(log: Optional[Log] = None) -> None:
    """Render every figure whose data are available in the two JSON files."""
    core = load_json(JSON_CORE)
    sched = load_json(JSON_SCHED)
    fc = (core or {}).get("figure_data", {})
    fs = (sched or {}).get("figure_data", {})
    plt = setup_style()
    if fc.get("convergence") or fs.get("convergence"):
        _fig_convergence(plt, fc.get("convergence", {}), fs.get("convergence", {}), log)
    if fc.get("boundary") or fs.get("boundary"):
        _fig_boundary(plt, fc.get("boundary"), fs.get("boundary"), log)
    if fc.get("gamma"):
        _fig_gamma(plt, fc["gamma"], log)
    if fc.get("kernel"):
        _fig_kernel(plt, fc["kernel"], log)
    if fs.get("skew"):
        _fig_skew(plt, fs["skew"], log)
    if fs.get("models"):
        _fig_models(plt, fs["models"], log)


def _fig_convergence(plt, c: dict, s: dict, log) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, 3.5))
    series = []
    if "T1_put" in c:
        series.append(("Black–Scholes European put, vs closed form", c["T1_put"]))
    if "T2_100" in c:
        series.append(("Kou European put, $S_0=100$, vs COS", c["T2_100"]))
    if "T3_case1" in c:
        series.append(("Black–Scholes American put, vs binomial reference (BBSR)", c["T3_case1"]))
    if "T4_100" in c:
        series.append(("Kou American put, $S_0=100$, vs time-converged exact-LCP value", c["T4_100"]))
    if "S1_put" in s:
        series.append(("Kou-SEJ European put, announcement at $t_E=T/2$, vs COS", s["S1_put"]))
    allM = []
    for k, (label, d) in enumerate(series):
        M = np.asarray(d["M"], float)
        e = np.asarray([v if v is not None else np.nan for v in d["err"]], float)
        ok = np.isfinite(e) & (e > 0)
        ax.loglog(M[ok], e[ok], marker=MARKERS[k % len(MARKERS)], color=COLORS[k % len(COLORS)], label=label)
        allM.extend(M[ok].tolist())
    if allM:
        ref = np.array([min(allM), max(allM)])
        anchor = None
        for _, d in series:
            e = [v for v in d["err"] if v is not None and v > 0]
            if e:
                anchor = (d["M"][0], e[0])
                break
        if anchor is not None:
            ax.loglog(ref, anchor[1] * (ref / anchor[0]) ** -2, ":", color="black", lw=1.0, label="reference slope $-2$")
    ax.set_xlabel(r"number of space intervals $M$ (time steps $N = M/2$)")
    ax.set_ylabel(r"$|V_{\mathrm{FD}} - V_{\mathrm{ref}}|$ at $S = K = 100$ (currency units)")
    if allM:
        plain_log_ticks(ax, allM, "x", "{:.0f}")
    ax.legend(loc="lower left")
    save_fig(fig, "fig_convergence.pdf", log)


def _fig_boundary(plt, c: Optional[dict], s: Optional[dict], log) -> None:
    n = int(c is not None) + int(s is not None)
    fig, axes = plt.subplots(1, n, figsize=(FIG_W, 2.9), squeeze=False)
    axes = axes[0]
    k = 0
    if c is not None:
        ax = axes[k]
        k += 1
        ax.plot(c["tau_kou"], c["S_kou"], color=COLORS[1], label=r"Kou, $\lambda=0.1$")
        ax.plot(c["tau_bs"], c["S_bs"], color=COLORS[0], ls="--", label=r"Black–Scholes, $\lambda=0$, same $\sigma$")
        ax.set_xlabel(r"time to maturity $\tau$ (years)")
        ax.set_ylabel(r"exercise boundary $S^*(\tau)$ (currency units)")
        ax.set_title(f"(a) Kou vs Black–Scholes, $K=100$, $T=0.25$", loc="left")
        ax.legend(loc="lower right")
    if s is not None:
        ax = axes[k]
        t_ev = np.asarray(s["t_days_event"], float)
        S_ev = np.asarray([v if v is not None else np.nan for v in s["S_event"]], float)
        ax.plot(s["t_days_noevent"], s["S_noevent"], color=COLORS[0], ls="--", label="no announcement")
        ax.plot(t_ev, S_ev, ".", color=COLORS[1], ms=2.5, label="with announcement")
        ax.axvline(s["tE_days"], color=GRAY, lw=0.8, ls=":")
        ax.text(s["tE_days"], 0.97, r" $t_E$", color=GRAY, va="top", ha="left",
                transform=ax.get_xaxis_transform())
        ax.set_xlabel(r"calendar time $t$ (trading days from today)")
        if k == 0:
            ax.set_ylabel(r"exercise boundary $S^*(t)$ (currency units)")
        ax.set_title("(b) scheduled announcement at $t_E=T/2$", loc="left")
        ax.legend(loc="lower left")
    save_fig(fig, "fig_boundary.pdf", log)


def _fig_gamma(plt, g: dict, log) -> None:
    keys = list(g.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(FIG_W, 2.8), squeeze=False)
    for ax, key in zip(axes[0], keys):
        d = g[key]
        S = np.asarray(d["S"], float)
        ax.plot(S, d["ref"], color=GRAY, lw=1.0, label="COS reference (same stencil)")
        ax.plot(S, d["plain"], color=COLORS[1], label="Crank-Nicolson, plain start")
        ax.plot(S, d["rannacher"], color=COLORS[0], ls="--", label="Crank-Nicolson + 4 Rannacher half steps")
        ax.set_xlabel(r"underlying price $S$ (currency units)")
        ax.set_ylabel(r"$\Gamma = \partial^2 V/\partial S^2$ (per currency unit$^2$)")
        ax.set_title(f"$(M,N)=({d['M']},{d['N']})$", loc="left")
    axes[0][0].legend(loc="lower center")
    save_fig(fig, "fig_gamma.pdf", log)


def _fig_kernel(plt, kd: dict, log) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    ex = np.asarray(kd["eta_dx"], float)
    trap = np.asarray(kd["mass_rel_trap"], float)
    hat = np.asarray(kd["mass_rel_hat"], float)
    a1.loglog(ex, trap, marker="o", color=COLORS[1], label="trapezoid")
    a1.loglog(ex, np.maximum(hat, 1e-17), marker="s", color=COLORS[0], label="hat weights (exact)")
    a1.loglog(ex, ex ** 2 / 12, ":", color="black", lw=1.0, label=r"$(\eta_2\Delta x)^2/12$")
    a1.set_xlabel(r"$\eta_2\,\Delta x$ (dimensionless)")
    a1.set_ylabel(r"relative mass error $|\sum_k w_k - 1|$")
    a1.set_title("(a) quadrature mass error", loc="left")
    plain_log_ticks(a1, ex, "x", "{:.3g}")
    a1.legend(loc="center left")
    M = np.asarray(kd["M"], float)
    a2.loglog(M, kd["err_trap"], marker="o", color=COLORS[1], label="trapezoid, $N=200$")
    a2.loglog(M, kd["err_hat"], marker="s", color=COLORS[0], label="hat weights, $N=200$")
    if kd.get("err_hat_joint"):
        a2.loglog(M, kd["err_hat_joint"], marker="D", color=COLORS[2], label="hat weights, $N=M/2$")
    a2.loglog(M, kd["err_hat"][0] * (M / M[0]) ** -2, ":", color="black", lw=1.0, label="reference slope $-2$")
    a2.set_xlabel(r"number of space intervals $M$")
    a2.set_ylabel(r"$|V_{\mathrm{FD}} - V_{\mathrm{COS}}|$ at $S=K$ (currency units)")
    a2.set_title(r"(b) price error, $\lambda=40$, $T=1$", loc="left")
    plain_log_ticks(a2, M, "x", "{:.0f}")
    a2.legend(loc="upper right")
    save_fig(fig, "fig_kernel.pdf", log)


def _fig_skew(plt, sk: dict, log) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, 3.3))
    for k, (label, d) in enumerate(sk.items()):
        K = np.asarray(d["K"], float)
        ax.plot(K, d["iv_cos"], "-", color=COLORS[k], label=f"{label}, COS")
        if d.get("iv_fd") and all(v is not None for v in d["iv_fd"]):
            ax.plot(K, d["iv_fd"], MARKERS[k], color=COLORS[k], mfc="white", ms=5, label=f"{label}, FD $(800,400)$")
    ax.set_xlabel(r"strike $K$ (currency units; puts for $K \leq 100$, calls above), $S_0=100$")
    ax.set_ylabel("Black–Scholes implied volatility (per $\\sqrt{\\mathrm{year}}$)")
    ax.legend(loc="upper center", ncol=1)
    save_fig(fig, "fig_skew.pdf", log)


def _fig_models(plt, md: dict, log) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 2.9))
    y = np.asarray(md["y"], float)
    labels = [r"(a) scheduled jump", r"(b) Poisson-Kou, $\lambda T=1$", r"(c) Black–Scholes, $\sigma=%.3f$" % md["sigma_c"]]
    for k, key in enumerate(("fa", "fb", "fc")):
        a1.plot(y, md[key], color=COLORS[k], label=labels[k], ls=["-", "--", ":"][k])
    a1.set_xlim(-0.35, 0.35)
    a1.set_xlabel(r"terminal log return $\ln(S_T/S_0)$ (dimensionless)")
    a1.set_ylabel("density (per unit log return)")
    a1.set_title("terminal density, equal variance", loc="left")
    a1.legend(loc="upper right")
    Ks = np.asarray(md["K"], float)
    for k, key in enumerate(("smile_a", "smile_b", "smile_c")):
        a2.plot(Ks, md[key], color=COLORS[k], label=labels[k], ls=["-", "--", ":"][k])
    a2.set_xlabel(r"strike $K$ (currency units), $S_0=100$")
    a2.set_ylabel("Black–Scholes implied volatility (per $\\sqrt{\\mathrm{year}}$)")
    a2.set_title(r"European smile, $T=9/252$", loc="left")
    save_fig(fig, "fig_models.pdf", log)


# =============================================================================
# Tables that combine results of verify_core.py and verify_scheduled.py (written by whichever runs last)
# =============================================================================
def _f2(x) -> str:
    if x is None:
        return "--"
    return f"${x:.2f}$" if x < 0 else f"{x:.2f}"


JOINT_GENERATOR = "code/scripts/verify_core.py and code/scripts/verify_scheduled.py (joint table)"


def _temporal_table(core: dict, sched: dict) -> Optional[Path]:
    T8, S6 = core.get("T8"), sched.get("S6")
    if not T8 or not S6:
        return None
    rows = []
    # Panel A: Kou put, fixed dx
    rows.append(("panel", f"Panel A: Kou put (Toivanen parameters), $\\Mx={T8['M']}$ fixed, grid centered at $\\ln S_0$; ratios of "
                          "successive differences in $\\Nt$"))
    rows.append(["$\\Nt$", "Eu.\\ (100)", "IT (90)", "IT (100)", "IT (110)", "BS (90)", "BS (100)", "BS (110)", ""])
    L = T8["ladders"]
    for i in range(2, len(T8["N"])):
        rows.append([fint(T8["N"][i]), _f2(L["100"]["eu"]["ratio"][i])] + [_f2(L[s]["it"]["ratio"][i]) for s in ("90", "100", "110")]
                    + [_f2(L[s]["bs"]["ratio"][i]) for s in ("90", "100", "110")] + [""])
    dp = T8["deep"]["100"]
    rows.append(("text", "Deeper BS time ladders at $S_0=100$: "
                 + "; ".join(f"$\\Mx={M}$, $\\Nt$ to {d['N'][-1]}: ratios "
                             + ", ".join(_f2(x) for x in d["ratio"][-3:] if x is not None) for M, d in dp.items())))
    # Panel B: scheduled jump, fixed dx
    rows.append(("panel", f"Panel B: scheduled jump (base case, $S_0=K=100$), $\\Mx={S6['M']}$ fixed; ratios of successive differences "
                          "in $\\Nt$"))
    rows.append(["$\\Nt$", "Eu.", "IT", "BS", "EEP (IT)", "EEP (BS)", "", "", ""])
    Ls = S6["ladders"]
    eep = {m: [a - b for a, b in zip(Ls[m]["V"], Ls["eu"]["V"])] for m in ("it", "bs")}
    eq = {m: _ratio_list(v) for m, v in eep.items()}
    for i in range(2, len(S6["N"])):
        rows.append([fint(S6["N"][i]), _f2(Ls["eu"]["ratio"][i]), _f2(Ls["it"]["ratio"][i]), _f2(Ls["bs"]["ratio"][i]),
                     _f2(eq["it"][i]), _f2(eq["bs"][i]), "", "", ""])
    # Panel C: joint ladders of the scheduled case
    J = S6["joint"]
    rows.append(("panel", r"Panel C: scheduled jump, $\Nt=\Mx/2$; ratios of successive differences and observed orders against the "
                          r"references"))
    rows.append(["$\\Mx$", "Eu.", "IT", "BS", "EEP (IT)", "EEP (BS)", "ord.\\ EEP (IT)", "ord.\\ EEP (BS)", "ord.\\ BS"])
    for i, (M, N) in enumerate(J["grids"]):
        if i < 1:
            continue
        rows.append([fint(M), _f2(J["eu"]["ratio"][i]), _f2(J["it"]["ratio"][i]), _f2(J["bs"]["ratio"][i]),
                     _f2(J["eep_it"]["ratio"][i]), _f2(J["eep_bs"]["ratio"][i]), _f2(J["eep_it"]["order"][i]),
                     _f2(J["eep_bs"]["order"][i]), _f2(J["bs"]["order"][i])])
    # Panel D: where the error comes from
    rows.append(("panel", "Panel D: temporal part of the error"))
    sp = T8["split"]
    for m, nm in (("it", "IT"), ("bs", "BS")):
        rows.append(("text", f"Kou American put, $S_0=100$, {nm}: error at $({sp[m][0]['M']},{sp[m][0]['N']})$ {fsci(sp[m][0]['err'], 3, True)}; "
                             f"time refined $({sp[m][1]['M']},{sp[m][1]['N']})$ {fsci(sp[m][1]['err'], 3, True)}; space refined "
                             f"$({sp[m][2]['M']},{sp[m][2]['N']})$ {fsci(sp[m][2]['err'], 3, True)}"))
    sh = T8.get("share_ladder_grid", {})
    if sh:
        rows.append(("text", f"Kou American put on $({sh['it']['M']},{sh['it']['N']})$: error (temporal part) IT "
                             f"{fsci(sh['it']['total'], 2, True)} ({fsci(sh['it']['temporal'], 2, True)}), BS {fsci(sh['bs']['total'], 2, True)} "
                             f"({fsci(sh['bs']['temporal'], 2, True)})"))
    ss = S6["share_ladder_grid"]
    rows.append(("text", f"Scheduled jump on $({ss['M']},{ss['N']})$, error (temporal part): "
                 + "; ".join(f"{nm} {fsci(ss[k]['total'], 2, True)} ({fsci(ss[k]['temporal'], 2, True)})"
                             for k, nm in (("eu", "Eu."), ("it", "IT"), ("bs", "BS"), ("eep_it", "EEP (IT)"), ("eep_bs", "EEP (BS)")))))
    rk, rs = T8["reference"], S6["reference"]
    notes = (r"IT is the operator splitting, BS the Brennan--Schwartz solution of the discrete LCP of each step, EEP the "
             r"finite-difference American minus the finite-difference European value on the same grid.  A ratio of four is "
             r"second order, two is first order.  The references are time-converged exact-LCP values: Brennan--Schwartz with "
             f"$\\Nt={rk['100']['N_last']}$ on $\\Mx={rk['100']['M'][0]}$ and ${rk['100']['M'][1]}$, extrapolated in space, "
             f"{rk['100']['value']:.7f} for the Kou put at $S_0=100$; with $\\Nt={rs['N_last']}$ on $\\Mx={rs['M'][0]}$ and "
             f"${rs['M'][1]}$, {rs['value']:.7f} for the scheduled-jump put, whose European reference is the COS value "
             f"{S6['cos_ref']:.7f}.  The temporal part is the difference between the value on the grid and the value at the same "
             r"$\Mx$ with the time step taken to zero (the deepest BS time ladder, extended by its last ratio).")
    return write_table("verif_temporal.tex",
                       r"The time step: fixed-$\dx$ temporal ladders, joint ladders of the early-exercise premium, and the temporal "
                       r"part of the error.",
                       "tab:verif-temporal", "rrrrrrrrr", [], rows, notes=notes, size=r"\footnotesize", colsep="3pt",
                       generator=JOINT_GENERATOR)


def _ratio_list(vals):
    d = [None] + [vals[i] - vals[i - 1] for i in range(1, len(vals))]
    return [None, None] + [(d[i - 1] / d[i]) if (d[i] and d[i - 1]) else None for i in range(2, len(vals))]


def _calls_table(core: dict, sched: dict) -> Optional[Path]:
    T9, S7 = core.get("T9"), sched.get("S7")
    if not T9 or not S7:
        return None
    rows = [("panel", r"Panel A: $\lambda=0$, no announcement; American call against the binomial reference (BBSR)"),
            ["case", "$\\Mx$", "$\\Nt$", "$C_{\\mathrm{am}}$", "error", "order", "EEP error", "$C-P^{*}$"]]
    for c, cs in enumerate(T9["cases"], 1):
        for k, r in enumerate(cs["rows"]):
            rows.append([str(c) if k == 0 else "", fint(r["M"]), fint(r["N"]), fnum(r["am"], 6), fsci(r["err_am"], 2, True),
                         _f2(r["order"]), fsci(r["eep_err"], 2, True), fsci(r["call_minus_dual_put"], 2, True)])
    sc = S7["case"]
    du = S7["dual"]
    rows.append(("panel", f"Panel B: announcement $\\DE({sc['p']:g},{sc['eta1']:g},{sc['eta2']:g})$ at $\\tE={sc['tE']*252:.0f}$ trading "
                          f"days, $\\sigma={sc['sigma']:g}$, $r={sc['r']:g}$, $q={sc['q']:g}$, $T={sc['T']*252:.0f}/252$, $K=100$"))
    rows.append(["$S_0$", "$\\Mx$", "$\\Nt$", "$C_{\\mathrm{am}}$", "$C_{\\mathrm{am}}-P^{*}_{\\mathrm{am}}$", "$C_{\\mathrm{eu}}-\\COS$",
                 "$C_{\\mathrm{eu}}-P^{*}_{\\mathrm{eu}}$", "EEP"])
    for sp in S7["spots"]:
        for k, r in enumerate(sp["rows"]):
            rows.append([fnum(sp["S"], 0) if k == 0 else "", fint(r["M"]), fint(r["N"]), fnum(r["am_call"], 6),
                         fsci(r["am_call_minus_dual"], 2, True), fsci(r["eu_call_minus_cos"], 2, True),
                         fsci(r["eu_call_minus_dual"], 2, True), fnum(r["eep_call"], 6)])
    cases = "; ".join(f"({c}) $\\sigma={x['sigma']:g}$, $r={x['r']:g}$, $q={x['q']:g}$, "
                      + (f"$T={x['T']:g}$" if x["T"] >= 0.25 else f"$T={x['T']*252:.0f}/252$")
                      + f", $S_0={x['S0']:g}$, $K={x['K']:g}$" for c, x in enumerate(T9["cases"], 1))
    cosd = max(abs(sp["cos_call_minus_dual"]) for sp in S7["spots"])
    notes = (f"Panel A cases: {cases}; grids centered at $\\ln S_0$.  The error is $C_{{\\mathrm{{am}}}}-V_{{\\mathrm{{ref}}}}$ with "
             r"$V_{\mathrm{ref}}$ the BBSR value; ``EEP error'' is the finite-difference premium (American minus European on the "
             r"same grid) minus the reference premium (BBSR minus the Black--Scholes call).  $P^{*}$ is the put of the symmetric "
             r"problem $P(K,S_0;\,r\leftrightarrow q)$, solved on its own grid: $C(S_0,K,r,q)=P(K,S_0,q,r)$.  Panel B: $P^{*}$ "
             r"carries the law of $-Z$ under the share measure, $\DE(p^*,\etaE{2}+1,\etaE{1}-1)$ with "
             r"$p^*=(1-\pE)\etaE{2}/((\etaE{2}+1)\E[e^{Z}])$, here "
             f"$\\DE({du['p']:.4f},{du['eta1']:g},{du['eta2']:g})$; the two COS values agree to {fsci(cosd, 1)}.  "
             r"Splitting (IT) throughout, as in the empirical study.")
    return write_table("verif_calls.tex",
                       r"American calls with a dividend yield: against a binomial reference, and the put--call symmetry with and "
                       r"without an announcement.",
                       "tab:verif-calls", "rrrrrrrr", [], rows, notes=notes, size=r"\footnotesize", colsep="3pt",
                       generator=JOINT_GENERATOR)


def render_joint_tables(log: Optional[Log] = None) -> None:
    """Write the tables that need results of both scripts (verif_temporal.tex, verif_calls.tex), when both JSON files
    hold them."""
    core, sched = load_json(JSON_CORE) or {}, load_json(JSON_SCHED) or {}
    for fn in (_temporal_table, _calls_table):
        p = fn(core, sched)
        if p is not None and log is not None:
            log(f"  wrote tables/{p.name}")
