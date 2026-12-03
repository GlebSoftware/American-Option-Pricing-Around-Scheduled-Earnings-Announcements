#!/usr/bin/env python
r"""Write tables/verif_macros.tex: the verification numbers quoted in the running text.

Every number that the running text of Section 5 (sections/05_verification.tex), Appendix B
(sections/B_numerics.tex), the verification sentence of the abstract and the first paragraph of
the conclusion quote from the verification suite is defined here as a macro ``\Ver...``.  The
tables tables/verif_*.tex are written by verify_core.py and verify_scheduled.py themselves and
are not touched by this script.

Sources
  output/verification.json            merged results of verify_core.py (core.*) and
                                      verify_scheduled.py (scheduled.*)
  output/verification_log.txt         wall-clock totals of the two scripts, their mode lines (python
                                      and numpy versions, worker count) and the jump intensity of the
                                      kernel-resolution demonstration
  output/verification_core.json,      the per-script files; checked to agree with the merged file (a
  output/verification_scheduled.json  warning is printed if they do not); the plotted smile of the
                                      model-comparison figure is read from figure_data.models of the
                                      second, which the merged file does not carry
  output/verification_env.json        written by verif_env.py: the machine (logical processors,
                                      memory, operating system), the scipy and matplotlib versions,
                                      and the run times of the two scripts in --fast mode
  output/results_price_checks.json    the grid study of the production configuration of the American model
                                      (fd_grid_convergence, written by results_price.py --fd-check), with
  output/spec_freeze.json,            the frozen fd_grid and the time of the data-error correction, the time
  output/results_price_log.txt,       of the last fd-check, and the priced sample, in which the events of the
  data/derived/results_priced.parquet study are looked up (read only; duckdb)
  verify_core.py, verify_scheduled.py imported for their parameter constants only (TOI, the Toivanen
                                      Kou parameters; T_BASE, BASE, JUMP_SYM, the scheduled-jump base
                                      case), and the solver class of kousej, whose time legs give the
                                      step counts quoted in Appendix B; nothing is solved

Each macro line carries a comment with its JSON path (or log line); the few derived numbers
(differences, ratios, extremes over rows) state the arithmetic.  The formatting is the one used
in the text: the same digits, an explicit sign where the text has one, and a\times10^{b} for
scientific notation.  Numeric macros are wrapped in \ensuremath, so they work in text and math
mode; the numbers written out in words and the version strings are plain text.  Statements in the
text that rely on several JSON values agreeing (for instance "2.00 at every level") are checked,
and the script stops with an error if the outputs no longer support them.

Usage (from the paper folder):  python code/scripts/verif_macros.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
TAB = ROOT / "tables"
sys.path.insert(0, str(Path(__file__).resolve().parent))



def main() -> None:
    V = json.loads((OUT / "verification.json").read_text(encoding="utf-8"))
    LOG = (OUT / "verification_log.txt").read_text(encoding="utf-8")
    ENV = json.loads((OUT / "verification_env.json").read_text(encoding="utf-8"))

    FIGDATA: dict[str, dict] = {}
    for _part, _fname in (("core", "verification_core.json"), ("scheduled", "verification_scheduled.json")):
        _p = OUT / _fname
        if _p.exists():
            _single = json.loads(_p.read_text(encoding="utf-8"))
            FIGDATA[_part] = _single.pop("figure_data", {})
            if _single != V.get(_part):
                print(f"verif_macros.py: warning: output/{_fname} differs from the '{_part}' part of "
                      "output/verification.json; the macros follow verification.json", file=sys.stderr)

    import verify_core as VC              # noqa: E402  (parameter constants only; main() is not run)
    import verify_scheduled as VS         # noqa: E402
    from kousej import Grid, IMEXCNABSolver, Option, ScheduledJump  # noqa: E402

    K_STRIKE = 100.0   # the strike of every run of the suite (Section 5, "Conventions")

    _PATH_TOKEN = re.compile(r"\['([^']*)'\]|\[(\d+)\]|\.?([^.\[\]]+)")


    def get(path: str, root: dict | None = None):
        """Value at a path such as core.T2.ladder.100.rows[0].err or scheduled.S3.cases['r=0.10'].r."""
        obj = V if root is None else root
        for m in _PATH_TOKEN.finditer(path):
            quoted, index, key = m.groups()
            if quoted is not None:
                obj = obj[quoted]
            elif index is not None:
                obj = obj[int(index)]
            else:
                obj = obj[key]
        return obj


    # ----------------------------------------------------------------------------- formatting
    def fix(v: float, d: int, sign: bool = False) -> str:
        """Fixed point with d decimals; sign=True writes an explicit + for positive values."""
        return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


    def sci(v: float, sig: int, sign: bool = False) -> str:
        """a\\times10^{b} with sig significant digits."""
        mant, exp = f"{v:.{sig - 1}e}".split("e")
        if sign and not mant.startswith("-"):
            mant = "+" + mant
        return f"{mant}\\times10^{{{int(exp)}}}"


    def pow10_ceil(v: float) -> str:
        """Smallest power of ten not below |v| (a bound written as 10^{b})."""
        return f"10^{{{math.ceil(math.log10(abs(v)))}}}"


    def pow10_floor(v: float) -> str:
        """Order of magnitude of |v| written as 10^{b}."""
        return f"10^{{{math.floor(math.log10(abs(v)))}}}"


    _ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
             "fifteen sixteen seventeen eighteen nineteen").split()
    _TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()


    def words(n: int) -> str:
        n = int(n)
        if not 0 <= n < 100:
            raise ValueError(f"words(): {n} out of range")
        if n < 20:
            return _ONES[n]
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else "-" + _ONES[o])


    # ----------------------------------------------------------------------------- registry
    ENTRIES: list[tuple[str | None, str, str]] = []
    _SEEN: set[str] = set()


    def heading(title: str) -> None:
        ENTRIES.append((None, "", title))


    def add(name: str, body: str, src: str, math_mode: bool = True) -> None:
        if not re.fullmatch(r"Ver[A-Za-z]+", name):
            raise SystemExit(f"verif_macros.py: bad macro name {name!r}")
        if name in _SEEN:
            raise SystemExit(f"verif_macros.py: duplicate macro {name}")
        _SEEN.add(name)
        ENTRIES.append((name, f"\\ensuremath{{{body}}}" if math_mode else body, src))


    def F(name: str, path: str, d: int, sign: bool = False) -> None:
        add(name, fix(get(path), d, sign), path)


    def S(name: str, path: str, sig: int, sign: bool = False) -> None:
        add(name, sci(get(path), sig, sign), path)


    def same(values: list[str], what: str) -> str:
        if len(set(values)) != 1:
            raise SystemExit(f"verif_macros.py: {what}: the text states one value, the outputs give {values}")
        return values[0]


    def require(cond: bool, what: str) -> None:
        if not cond:
            raise SystemExit(f"verif_macros.py: {what}")


    def log_runtime(script: str) -> float:
        m = re.search(re.escape(script) + r" -- .*?total runtime ([\d.]+) s", LOG, re.S)
        require(m is not None, f"no 'total runtime' line for {script} in verification_log.txt")
        return float(m.group(1))


    def all_runtimes(obj, path=""):
        """(path, runtime) of every ladder row that records one."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "runtime" and isinstance(v, (int, float)):
                    yield path, v
                else:
                    yield from all_runtimes(v, f"{path}.{k}" if path else k)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from all_runtimes(v, f"{path}[{i}]")


    LET = "ABCDEFGH"   # grid levels of a ladder: A = rows[0] (coarsest), B = rows[1], ...

    for part in ("core", "scheduled"):
        if V[part].get("mode") != "full":
            print(f"verif_macros.py: warning: {part} results are from a '{V[part].get('mode')}' run, "
                  "the text describes the full runs", file=sys.stderr)

    # ============================================================================ Section 5
    heading("Section 5, design of the suite: wall-clock totals and worker pool (also Appendix B)")
    rc, rs = log_runtime("verify_core.py"), log_runtime("verify_scheduled.py")
    add("VerRunCore", fix(rc, 0), f"verification_log.txt: verify_core.py 'total runtime {rc} s'")
    add("VerRunSched", fix(rs, 0), f"verification_log.txt: verify_scheduled.py 'total runtime {rs} s'")
    MODE = {}
    for _script in ("verify_core.py", "verify_scheduled.py"):
        _m = re.search(re.escape(_script) + r" -- (\w+) run; numpy ([\w.]+), python ([\w.]+); workers=(\d+)", LOG)
        require(_m is not None, f"no mode line for {_script} in verification_log.txt")
        MODE[_script] = dict(mode=_m.group(1), numpy=_m.group(2), python=_m.group(3), workers=int(_m.group(4)))
        require(MODE[_script]["mode"] == "FULL", f"verification_log.txt: {_script} was not a FULL run")
    add("VerRunWorkersWords", words(int(same([str(m["workers"]) for m in MODE.values()], "worker pool of the two runs"))),
        "verification_log.txt: 'workers=' of the verify_core.py and verify_scheduled.py mode lines, in words",
        math_mode=False)

    heading("Section 5.2, Black--Scholes limit (core.T1)")
    P, Cl = "core.T1.put", "core.T1.call"
    S("VerBSPutErrCoarse", P + ".rows[0].err", 3)
    S("VerBSPutErrFine", P + ".rows[3].err", 3)
    S("VerBSCallErrCoarse", Cl + ".rows[0].err", 3)
    S("VerBSCallErrFine", Cl + ".rows[3].err", 3)
    add("VerBSOrd", same([fix(r["order"], 2) for k in (P, Cl) for r in get(k + ".rows")[1:]],
                         "T1 orders 'at every level'"),
        "core.T1.put.rows[1:].order and core.T1.call.rows[1:].order (all equal at two decimals)")
    F("VerBSPutOrdA", P + ".rows[1].order", 3)
    F("VerBSPutOrdB", P + ".rows[2].order", 3)
    F("VerBSPutOrdC", P + ".rows[3].order", 3)
    F("VerBSPutRich", P + ".richardson", 8)
    F("VerBSPutExact", P + ".exact", 8)
    F("VerBSCallRich", Cl + ".richardson", 8)
    F("VerBSCallExact", Cl + ".exact", 8)
    add("VerBSRichResid", same([sci(get(k + ".richardson") - get(k + ".exact"), 2) for k in (P, Cl)],
                               "T1 Richardson residual 'in both cases'"),
        "derived: core.T1.put.richardson - .exact (= core.T1.call.richardson - .exact at two digits)")

    heading("Section 5.3, Kou European put against COS (core.T2)")
    T2 = "core.T2"
    F("VerKouKappa", T2 + ".kappa", 9)
    add("VerCosZeroLamMax", sci(max(abs(x) for x in get(T2 + ".cos0_minus_bs")), 1),
        "derived: max_i |core.T2.cos0_minus_bs[i]|")
    for i, nm in enumerate(("Ninety", "Atm", "OneTen")):
        add(f"VerCosSetDiff{nm}", sci(abs(get(T2 + ".cos_put_ref")[i] - get(T2 + ".cos_put_12")[i]), 2),
            f"derived: |core.T2.cos_put_ref[{i}] - core.T2.cos_put_12[{i}]| (the error of the default setting)")
    _cr, _cc, _cd = get(T2 + ".cos_ref_setting"), get(T2 + ".cos_check_setting"), get(T2 + ".cos_default_setting")
    require(_cd == {"N": 4096, "Lc": 10.0}, "core.T2.cos_default_setting is not N = 2^12, L_c = 10 (the text states it)")
    add("VerCosRefNExp", fix(math.log2(_cr["N"]), 0), "derived: log2 core.T2.cos_ref_setting.N")
    add("VerCosRefLc", fix(_cr["Lc"], 0), "core.T2.cos_ref_setting.Lc")
    add("VerCosCheckNExp", fix(math.log2(_cc["N"]), 0), "derived: log2 core.T2.cos_check_setting.N")
    add("VerCosCheckLc", fix(_cc["Lc"], 0), "core.T2.cos_check_setting.Lc")
    S("VerCosRefSelfDiff", T2 + ".cos_ref_selfdiff", 1)
    add("VerCosLcTwelveErrMax", sci(max(abs(x) for x in get(T2 + ".cos_Lc12_minus_ref")), 2),
        "derived: max_i |core.T2.cos_Lc12_minus_ref[i]| (COS at N = 2^14, L_c = 12 minus the reference)")
    add("VerCosLitEuroMax", sci(max(abs(x) for x in get(T2 + ".cos_ref_minus_literature")), 1),
        "derived: max_i |core.T2.cos_ref_minus_literature[i]| (against the European values of salmi2011 Table 1)")
    require(max(abs(x) for x in get(T2 + ".cos_ref_minus_literature")) < 5e-7,
            "the COS reference does not round to the published six-decimal European values")
    S("VerCosCallDirectNinety", T2 + ".cos_call_direct_minus_parity[0]", 2)
    S("VerCosCallDirectOneTen", T2 + ".cos_call_direct_minus_parity[2]", 2)
    LAD = T2 + ".ladder"
    for k in (0, 1, 2, 3, 6):
        S(f"VerKouErrAtm{LET[k]}", f"{LAD}.100.rows[{k}].err", 3)
    for spot, nm in (("100", "Atm"), ("110", "OneTen"), ("90", "Ninety")):
        for k in range(1, 7):
            F(f"VerKouOrd{nm}{LET[k]}", f"{LAD}.{spot}.rows[{k}].order", 2)
    L110 = [r["L"] for r in get(LAD + ".110.rows")]
    add("VerKouLOneTenMin", fix(min(L110), 2), "derived: min_k core.T2.ladder.110.rows[k].L")
    add("VerKouLOneTenMax", fix(max(L110), 2), "derived: max_k core.T2.ladder.110.rows[k].L")
    S("VerKouErrNinetyG", LAD + ".90.rows[6].err", 3)
    S("VerKouErrOneTenG", LAD + ".110.rows[6].err", 3)
    S("VerKouLamDtMax", LAD + ".100.rows[0].lam_dt", 2)
    S("VerKouLamDtMin", LAD + ".100.rows[6].lam_dt", 2)
    S("VerSplitErrBase", T2 + ".error_split.err_800_400", 3)
    S("VerSplitErrTime", T2 + ".error_split.err_800_3200", 3)
    S("VerSplitErrSpace", T2 + ".error_split.err_6400_400", 3)
    S("VerDomainChange", T2 + ".domain_check.change", 2)
    F("VerDomainL", T2 + ".domain_check.L", 2)
    S("VerRannErrZero", T2 + ".rannacher_variants_400_200.0", 4)
    S("VerRannErrTwo", T2 + ".rannacher_variants_400_200.2", 4)
    S("VerRannErrFour", T2 + ".rannacher_variants_400_200.4", 4)
    S("VerMassHat", T2 + ".operator_checks.hat.mass_error", 2)
    S("VerMassTrap", T2 + ".operator_checks.trap.mass_error", 2)
    for k in range(4):
        S(f"VerTrapErr{LET[k]}", f"{T2}.trap_ladder_100[{k}].err", 3)
    # "On these grids, where eta_2 dx falls from .. to .., the two quadratures are interchangeable": the
    # trapezoid and hat errors of the first four grids must agree to within one percent of the hat error.
    _tl, _hl = get(T2 + ".trap_ladder_100"), get(LAD + ".100.rows")
    require([r["M"] for r in _tl] == [r["M"] for r in _hl[:4]], "core.T2.trap_ladder_100 grids differ from the ladder")
    require(max(abs(t["err"] - h["err"]) / h["err"] for t, h in zip(_tl, _hl)) < 0.01,
            "trapezoid and hat errors on the first four grids differ by more than one percent")
    add("VerTrapEtaDxMax", fix(VC.TOI.eta2 * _hl[0]["dx"], 2),
        f"derived: eta2 * core.T2.ladder.100.rows[0].dx, eta2 = {VC.TOI.eta2} (verify_core.TOI)")
    add("VerTrapEtaDxMin", fix(VC.TOI.eta2 * _hl[3]["dx"], 3),
        f"derived: eta2 * core.T2.ladder.100.rows[3].dx, eta2 = {VC.TOI.eta2} (verify_core.TOI)")
    S("VerDenseFFT", T2 + ".operator_checks.hat.dense_fft", 2)
    S("VerDenseRec", T2 + ".operator_checks.hat.dense_recursion", 2)
    F("VerOrientHat", T2 + ".operator_checks.hat.orientation", 6)
    F("VerOrientExact", T2 + ".operator_checks.hat.orientation_correct", 6)
    F("VerOrientRefl", T2 + ".operator_checks.hat.orientation_reflected", 6)
    for k in range(6):
        F(f"VerStabGen{LET[k]}", f"{T2}.stability_generic.max_root[{k}]", 6 if k < 3 else 4)
    for k in range(5):
        F(f"VerStabKer{LET[k]}", f"{T2}.stability_kernel.max_root[{k}]", 4)

    heading("Section 5.4, American puts (core.T3, core.T4) and the boundary figure (also scheduled.S3)")
    F("VerKouBoundT", "core.T4.boundary_1600_800.S_star_T", 3)
    B3 = "scheduled.S3.cases.base"
    F("VerSejBoundToday", B3 + ".S_star_today", 3)
    F("VerSejBoundTodayNoEv", B3 + ".S_star_today_noevent", 3)
    F("VerSejGridFloor", B3 + ".S_min", 2)
    F("VerSejBoundAfter", B3 + ".S_star_after", 3)
    require(get(B3 + ".S_star_before") is None, "scheduled.S3.cases.base.S_star_before is not empty")
    require(abs(get(B3 + ".S_star_after") - get(B3 + ".S_star_noevent_at_tE")) < 5e-4,
            "boundary after the announcement does not rejoin the no-event boundary")
    for case, nm in (("case1", "One"), ("case2", "Two")):
        T3 = f"core.T3.{case}"
        for k in (2, 3, 4):
            F(f"VerAmCase{nm}Ratio{LET[k - 2]}", f"{T3}.rows[{k}].ratio", 2)
            F(f"VerAmCase{nm}RatioBS{LET[k - 2]}", f"{T3}.rows_bs[{k}].ratio", 2)
            F(f"VerAmCase{nm}RatioTimeEight{LET[k - 2]}", f"{T3}.rows_time8[{k}].ratio", 2)
        for k in (1, 2, 3, 4):
            F(f"VerAmCase{nm}Ord{LET[k]}", f"{T3}.rows[{k}].order", 2)
        F(f"VerAmCase{nm}Rich", T3 + ".richardson", 6)
        S(f"VerAmCase{nm}RichRef", T3 + ".richardson_minus_ref", 1, sign=True)
        S(f"VerAmCase{nm}RichTimeEight", T3 + ".richardson_time8_minus_ref", 1, sign=True)
        F(f"VerAmRef{nm}", T3 + ".ref", 7)
        S(f"VerAmCase{nm}ErrE", T3 + ".rows[4].err", 2, sign=True)
        # "the splitting's temporal error at N = M/2 is positive, the exact LCP's negative": on every grid beyond the
        # first the IT value at N = M/2 lies above the IT value with eight times the steps, and the BS value below it
        rr, rb, r8 = get(T3 + ".rows"), get(T3 + ".rows_bs"), get(T3 + ".rows_time8")
        if case == "case2":
            require(all(rb[k]["V"] < r8[k]["V"] < rr[k]["V"] for k in range(1, len(rr))),
                    "case 2: the signs of the temporal errors of IT and BS at N = M/2 are not as the text states")
    _t3 = [get(f"core.T3.{c}.binomial") for c in ("case1", "case2")]
    add("VerAmRefCRRDiffMax", sci(max(abs(b["ref_minus_crr_rich"]) for b in _t3), 1),
        "derived: max over core.T3.case1/2 of |binomial.ref_minus_crr_rich| (BBSR minus the CRR Richardson value)")
    add("VerAmRefUnc", sci(max(abs(b["bbsr_change"]) for b in _t3), 1),
        "derived: max over core.T3.case1/2 of |binomial.bbsr_change| (BBSR at 40000 minus at 20000 steps)")
    for case, nm in (("case1", "One"), ("case2", "Two")):
        S(f"VerAmPSORDiff{nm}", f"core.T3.{case}.psor_200_100.max_grid_diff", 3)
        S(f"VerAmBSPSOR{nm}", f"core.T3.{case}.psor_200_100.bs_psor_grid_diff", 2)
    add("VerAmPSORSweeps", same([fix(get(f"core.T3.{c}.psor_200_100.sweeps_mean"), 1) for c in ("case1", "case2")],
                                "Panel A PSOR sweeps 'on average'"),
        "core.T3.case1.psor_200_100.sweeps_mean (= case2 at one decimal)")
    T4 = "core.T4"
    for k in range(2, 7):
        F(f"VerKouAmRatioAtm{LET[k - 2]}", f"{T4}.100.rows[{k}].ratio", 2)
    F("VerKouAmRichAtm", T4 + ".100.richardson", 6)
    S("VerKouAmEstAtm", T4 + ".100.error_estimate", 2)
    F("VerKouAmLitAtm", T4 + ".100.literature", 6)
    S("VerKouAmRichLitAtm", T4 + ".100.richardson_minus_literature", 2, sign=True)
    for k in range(2, 7):
        F(f"VerKouAmRatioOneTen{LET[k - 2]}", f"{T4}.110.rows[{k}].ratio", 2)
    F("VerKouAmRichOneTen", T4 + ".110.richardson", 6)
    S("VerKouAmRichLitOneTen", T4 + ".110.richardson_minus_literature", 2, sign=True)
    S("VerKouAmEstOneTen", T4 + ".110.error_estimate", 2)
    add("VerKouAmNinetyGap", fix(90.0 - get(T4 + ".boundary_1600_800.S_star_T"), 2),
        "derived: 90 - core.T4.boundary_1600_800.S_star_T (S0 = 90 is the key of core.T4.90)")
    _sT = get(T4 + ".boundary_1600_800.S_star_T")
    require(0.0 < 90.0 - _sT < 0.01 * _sT, "S0 = 90 is not within one percent above the Kou boundary at tau = T")
    add("VerKouAmNinetyGapPct", fix(100.0 * (90.0 - _sT) / _sT, 2),
        "derived: 100 * (90 - core.T4.boundary_1600_800.S_star_T) / core.T4.boundary_1600_800.S_star_T")
    for k in (0, 1):
        dx = get(f"{T4}.90.rows[{k}].dx")
        add(f"VerKouAmNinetyDx{LET[k]}", fix(dx, 3), f"core.T4.90.rows[{k}].dx")
        add(f"VerKouAmNinetyDS{LET[k]}", fix(90.0 * dx, 1), f"derived: 90 * core.T4.90.rows[{k}].dx")
    require(all(r["V"] == K_STRIKE - 90.0 for r in get(T4 + ".90.rows")[:2]), "S0=90: coarse values are not the payoff")
    add("VerKouAmNinetyPayoff", same([fix(r["V"], 0) for r in get(T4 + ".90.rows")[:2]], "S0=90 coarse values"),
        "core.T4.90.rows[0..1].V (both equal to the payoff K - S0 = 100 - 90 exactly)")
    for k in range(2, 8):
        F(f"VerKouAmNinetyV{LET[k]}", f"{T4}.90.rows[{k}].V", 5)
    for k in range(3, 8):
        F(f"VerKouAmRatioNinety{LET[k - 3]}", f"{T4}.90.rows[{k}].ratio", 2)
    F("VerKouAmRichNinety", T4 + ".90.richardson", 6)
    F("VerKouAmLitNinety", T4 + ".90.literature", 6)
    S("VerKouAmRichLitNinety", T4 + ".90.richardson_minus_literature", 2, sign=True)
    S("VerKouAmEstNinety", T4 + ".90.error_estimate", 2)
    IP = T4 + ".it_vs_psor"
    for k in range(3):
        S(f"VerITPSOR{LET[k]}", f"{IP}[{k}].max_grid_diff", 3)
    for k in range(2):
        add(f"VerITPSORFactor{LET[k]}", fix(get(f"{IP}[{k}].max_grid_diff") / get(f"{IP}[{k + 1}].max_grid_diff"), 2),
            f"derived: core.T4.it_vs_psor[{k}].max_grid_diff / core.T4.it_vs_psor[{k + 1}].max_grid_diff")
    for k in range(3):
        S(f"VerBSPSOR{LET[k]}", f"{IP}[{k}].bs_psor_grid_diff", 2)
    for k in range(3):
        F(f"VerPSORSweeps{LET[k]}", f"{IP}[{k}].sweeps_mean", 1)
    add("VerPSORSweepsMax", fix(max(r["sweeps_max"] for r in get(IP)), 0),
        "derived: max_k core.T4.it_vs_psor[k].sweeps_max")
    require(get(T4 + ".literature_source").startswith("salmi2011 Table 1") and get(T4 + ".toivanen2008_table_consulted") is False,
            "core.T4 literature source is not the one the text names")
    # The exact discrete LCP (Brennan-Schwartz) on the ladder grids, and the time-converged exact-LCP reference (core.T8)
    for spot, nm in (("100", "Atm"), ("110", "OneTen"), ("90", "Ninety")):
        F(f"VerKouAmBSRich{nm}", f"{T4}.{spot}.bs_richardson", 7)
        S(f"VerKouAmBSRichLit{nm}", f"{T4}.{spot}.bs_richardson_minus_literature", 2, sign=True)
        S(f"VerKouAmITBSRich{nm}", f"{T4}.{spot}.it_minus_bs_richardson", 2, sign=True)
    for spot, nm in (("100", "Atm"), ("110", "OneTen")):
        F(f"VerKouAmRef{nm}", f"core.T8.reference.{spot}.value", 7)
        S(f"VerKouAmRefLit{nm}", f"core.T8.reference.{spot}.minus_literature", 1, sign=True)
        add(f"VerKouAmRefTail{nm}", sci(abs(get(f"core.T8.reference.{spot}.tail_effect")), 1),
            f"derived: |core.T8.reference.{spot}.tail_effect| (change of the reference when each time ladder is extended by its last ratio)")
    F("VerKouAmRefNt", "core.T8.reference.100.N_last", 0)
    add("VerKouAmRefMA", fix(get("core.T8.reference.100.M")[0], 0), "core.T8.reference.100.M[0]")
    add("VerKouAmRefMB", fix(get("core.T8.reference.100.M")[1], 0), "core.T8.reference.100.M[1]")
    # "Richardson removes neither error; the two have opposite signs and nearly cancel": the IT Richardson value minus the BS
    # Richardson value (the splitting residual) and the BS Richardson value minus the time-converged reference (the time
    # residual of the exact LCP) have opposite signs at S0 = 100
    _itbs, _bsref = get(T4 + ".100.it_minus_bs_richardson"), get(T4 + ".100.bs_richardson") - get("core.T8.reference.100.value")
    require(_itbs * _bsref < 0, "S0 = 100: the splitting and time residuals of the Richardson values do not have opposite signs")
    add("VerKouAmBSRichRefAtm", sci(_bsref, 1, sign=True),
        "derived: core.T4.100.bs_richardson - core.T8.reference.100.value")
    BR = T4 + ".100.bs_rows"
    _br = [x for x in get(BR) if x["M"] >= 200]
    _k0 = next(i for i, x in enumerate(get(BR)) if x["M"] == 200)
    require([(x["M"], x["N"]) for x in _br] == [(200, 100), (400, 200), (800, 400), (1600, 800), (3200, 1600), (6400, 3200)],
            "core.T4.100.bs_rows grids are not (200,100) .. (6400,3200)")
    for k, x in enumerate(_br):
        add(f"VerITBS{LET[k]}", sci(x["max_grid_it_minus_bs"], 2), f"{BR}[{_k0 + k}].max_grid_it_minus_bs")
    for k in range(1, len(_br)):
        add(f"VerITBSFactor{LET[k - 1]}", fix(_br[k]["max_grid_factor"], 2), f"{BR}[{_k0 + k}].max_grid_factor")
    add("VerITBSAtmA", sci(_br[0]["it_minus_bs"], 2, sign=True), f"{BR}[{_k0}].it_minus_bs")
    add("VerITBSAtmF", sci(_br[-1]["it_minus_bs"], 2, sign=True), f"{BR}[{_k0 + 5}].it_minus_bs")
    _itl = get(T4 + ".100.rows")
    require(all(x["max_grid_it_minus_bs"] < abs(next(r["diff"] for r in _itl if r["M"] == x["M"])) for x in _br),
            "the splitting error is not below the change between successive grids on every grid of Panel C")
    # joint ratios of the exact LCP and of the splitting at S0 = 100 (Panel B grids; rows[2..6])
    _bq = [x["ratio"] for x in get(BR)[2:]]
    _iq = [x["ratio"] for x in _itl[2:7]]
    F("VerJointBSKouFirst", BR + "[3].ratio", 2)
    F("VerJointBSKouLast", BR + "[6].ratio", 2)
    require(all(a >= b for a, b in zip(_bq[1:], _bq[2:])), "core.T4.100.bs_rows ratios from (800,400) on do not fall")
    F("VerJointITKouFirst", T4 + ".100.rows[3].ratio", 2)
    F("VerJointITKouLast", T4 + ".100.rows[6].ratio", 2)

    heading("Section 5.5, volatility sweep, kernel resolution and stability (core.T5)")
    KD = "core.T5.kernel_demo"
    add("VerKernMassHatBound", pow10_ceil(max(get(KD + ".mass_rel_hat"))),
        "derived: smallest power of ten above max_k core.T5.kernel_demo.mass_rel_hat[k]")
    F("VerKernCos", KD + ".cos", 6)
    F("VerKernTrapVA", KD + ".V_trap[0]", 0)
    F("VerKernTrapVB", KD + ".V_trap[1]", 1)
    F("VerKernCosShort", KD + ".cos", 1)
    F("VerKernHatErrA", KD + ".err_hat[0]", 2)
    S("VerKernHatErrE", KD + ".err_hat[4]", 2)
    SR = "core.T5.sigma_rows"
    rows5 = get(SR)
    F("VerHvParabMin", SR + "[0].sig2dtdx2", 1)
    F("VerHvParabMax", SR + "[3].sig2dtdx2", 1)
    for k in range(4):
        S(f"VerHvFdCos{LET[k]}", f"{SR}[{k}].fd_minus_cos", 3)
    add("VerHvFdCosAbsMax", sci(max(abs(r["fd_minus_cos"]) for r in rows5), 2), "derived: max_k |core.T5.sigma_rows[k].fd_minus_cos|")
    F("VerHvDxMin", SR + "[0].dx", 5)
    F("VerHvDxMax", SR + "[3].dx", 5)
    add("VerHvMassHatMax", sci(max(r["mass_hat"] for r in rows5), 2), "derived: max_k core.T5.sigma_rows[k].mass_hat")
    S("VerHvMassTrapMin", SR + "[0].mass_trap", 2)
    S("VerHvMassTrapMax", SR + "[3].mass_trap", 2)
    add("VerHvMono", same([sci(get(SR + "[0].mono_eu"), 2), sci(get(SR + "[0].mono_am"), 2)],
                          "monotonicity, European and American at sigma = 0.3"),
        "core.T5.sigma_rows[0].mono_eu (= .mono_am at two digits)")
    kb = max(range(len(rows5)), key=lambda k: rows5[k]["max_bound_minus_eu"])
    add("VerHvBoundMax", sci(rows5[kb]["max_bound_minus_eu"], 2), "derived: max_k core.T5.sigma_rows[k].max_bound_minus_eu")
    add("VerHvBoundMaxSigma", fix(rows5[kb]["sigma"], 1), f"core.T5.sigma_rows[{kb}].sigma (the row of that maximum)")
    require(all(r["max_payoff_minus_am"] <= 0.0 for r in rows5), "American value below the payoff in the sweep")
    d5 = [r["it_psor_grid_diff"] for r in rows5]
    add("VerHvITPSORMin", sci(min(d5), 2), "derived: min_k core.T5.sigma_rows[k].it_psor_grid_diff")
    add("VerHvITPSORMax", sci(max(d5), 2), "derived: max_k core.T5.sigma_rows[k].it_psor_grid_diff")
    s5 = [r["psor_mean"] for r in rows5]
    add("VerHvSweepsMin", fix(min(s5), 1), "derived: min_k core.T5.sigma_rows[k].psor_mean")
    add("VerHvSweepsMax", fix(max(s5), 1), "derived: max_k core.T5.sigma_rows[k].psor_mean")
    F("VerKernEtaDxMax", KD + ".eta_dx[0]", 1)
    F("VerKernEtaDxMin", KD + ".eta_dx[4]", 3)
    add("VerKernMassHatMax", sci(max(get(KD + ".mass_rel_hat")), 2), "derived: max_k core.T5.kernel_demo.mass_rel_hat[k]")
    for k, d in enumerate((3, 3, 3, 4, 4)):
        F(f"VerKernTrapMass{LET[k]}", f"{KD}.mass_rel_trap[{k}]", d)
    m_lam = re.search(r"kernel-resolution demonstration \(lambda=([\d.]+)", LOG)
    require(m_lam is not None, "no kernel-resolution line in verification_log.txt")
    lam_kd = float(m_lam.group(1))
    add("VerKernGrowth", fix(lam_kd * get(KD + ".mass_rel_trap[0]"), 0),
        f"derived: lambda * core.T5.kernel_demo.mass_rel_trap[0], lambda = {m_lam.group(1)} from verification_log.txt")
    F("VerKernTrapMaxV", KD + ".maxV_trap[0]", 0)
    _vh, _kc = get(KD + ".V_hat"), get(KD + ".cos")
    require(all(v > _kc for v in _vh[:-1]) and _vh[-1] < _kc,
            "kernel demonstration (N = 200): the hat-weight error does not change sign only on the finest grid")
    _eh = get(KD + ".err_hat")
    for k in range(len(_eh) - 1):
        add(f"VerKernHatFixedRatio{LET[k]}", fix(_eh[k] / _eh[k + 1], 1 if _eh[k] / _eh[k + 1] >= 10 else 2),
            f"derived: core.T5.kernel_demo.err_hat[{k}] / err_hat[{k + 1}] (N fixed at 200)")
    _ej = get(KD + ".err_hat_joint")
    _rng_j = [math.log2(_ej[k] / _ej[k + 1]) for k in range(len(_ej) - 1)]
    add("VerKernHatJointOrdMin", fix(min(_rng_j), 2), "derived: min_k log2(core.T5.kernel_demo.err_hat_joint[k] / [k+1]) (N = M/2)")
    add("VerKernHatJointOrdMax", fix(max(_rng_j), 2), "derived: max over the same")
    S("VerKernHatJointErrE", KD + f".err_hat_joint[{len(_ej) - 1}]", 2)
    F("VerKernHatJointErrA", KD + ".err_hat_joint[0]", 2)
    F("VerKernTrapVE", KD + ".V_trap[4]", 2)
    F("VerKernTrapErrE", KD + ".err_trap[4]", 2)
    SD = "core.T5.stability_demo"
    for k in range(5):
        F(f"VerStabDemoRoot{LET[k]}", f"{SD}.rows[{k}].max_root", 4)
    require(all(r["nan_count"] == 0 for r in get(SD + ".rows")), "stability demonstration produced NaNs")
    add("VerStabDemoMaxV", fix(max(r["maxabsV"] for r in get(SD + ".rows")), 1),
        "derived: max_k core.T5.stability_demo.rows[k].maxabsV")
    F("VerStabDemoVA", SD + ".rows[0].V", 4)
    F("VerStabDemoVE", SD + ".rows[4].V", 4)
    F("VerStabDemoCos", SD + ".cos", 6)
    F("VerStabDemoPeclet", SD + ".peclet", 3)

    heading("Section 5.6, sign and time direction (core.T6)")
    T6 = "core.T6.variants"
    require([v["variant"] for v in get(T6)] == ["correct", "rhs_wrong_sign", "time_reversed"],
            "core.T6.variants are not in the order correct / rhs_wrong_sign / time_reversed")
    F("VerSignEu", T6 + "[0].eu", 5)
    F("VerSignBSPut", "core.T6.bs_put", 6)
    F("VerSignAmIT", T6 + "[0].am_it", 5)
    F("VerSignAmPSOR", T6 + "[0].am_psor", 5)
    F("VerSignSweeps", T6 + "[0].psor_mean", 1)
    S("VerSignWrongEu", T6 + "[1].eu", 2)
    require(get(T6 + "[1].psor_max") == 1, "wrong-sign PSOR does not stop after one sweep")
    F("VerSignRevDiag", T6 + "[2].lhs_diag", 4)
    F("VerSignDiag", T6 + "[0].lhs_diag", 4)
    S("VerSignRevEu", T6 + "[2].eu", 3)
    S("VerSignRevMax", T6 + "[2].eu_maxabs", 2)
    _amr = get(T6 + "[2].am_it")
    require(_amr == get(T6 + "[2].am_psor") and float(_amr).is_integer() and _amr >= 0,
            "time-reversed American values of the two solvers differ or are not a whole number")
    add("VerSignRevAmAtmWords", words(int(_amr)),
        "core.T6.variants[2].am_it (= .am_psor exactly), in words", math_mode=False)
    S("VerSignRevAmMax", T6 + "[2].am_it_maxdev", 2)
    F("VerSignRevSweeps", T6 + "[2].psor_mean", 1)

    heading("Section 5.7, start-up and gamma (core.T7)")
    G4, G8 = "core.T7.400_200", "core.T7.800_25"
    F("VerGamParabFine", G4 + ".0.sig2dtdx2", 2)
    add("VerGamErrFine", same([sci(get(G4 + f".{r}.max_gamma_err"), 3) for r in ("0", "4")],
                              "gamma error on (400,200) 'with or without the start-up'"),
        "core.T7.400_200.0.max_gamma_err (= .4.max_gamma_err at three digits)")
    F("VerGamParabCoarse", G8 + ".0.sig2dtdx2", 1)
    S("VerGamErrPlain", G8 + ".0.max_gamma_err", 3)
    F("VerGamKPlain", G8 + ".0.gamma_K", 6)
    F("VerGamKRef", G8 + ".0.gamma_K_ref", 6)
    S("VerGamErrRann", G8 + ".4.max_gamma_err", 3)
    F("VerGamKRann", G8 + ".4.gamma_K", 6)
    add("VerGamOscFine", same([sci(get(G4 + f".{r}.gamma_osc"), 2) for r in ("0", "4")],
                              "gamma second difference on (400,200) 'in both'"),
        "core.T7.400_200.0.gamma_osc (= .4.gamma_osc at two digits)")
    S("VerGamOscRefFine", G4 + ".0.gamma_osc_ref", 2)
    add("VerGamKFine", same([fix(get(G4 + f".{r}.gamma_K"), 6) for r in ("0", "4")], "gamma at K on (400,200)"),
        "core.T7.400_200.0.gamma_K (= .4.gamma_K at six decimals)")
    F("VerGamKRefFine", G4 + ".0.gamma_K_ref", 6)
    S("VerGamOscPlain", G8 + ".0.gamma_osc", 3)
    S("VerGamOscRef", G8 + ".0.gamma_osc_ref", 3)
    S("VerGamOscRann", G8 + ".4.gamma_osc", 3)
    S("VerGamDeltaPlain", G8 + ".0.max_delta_err", 2)
    S("VerGamDeltaRann", G8 + ".4.max_delta_err", 2)

    heading("Section 5.8, run times (core.timing; seconds in the JSON, milliseconds in the text)")
    TJ = "core.timing.jump"
    jump = get(TJ)
    require([r["M"] for r in jump] == [200, 400, 800, 1600, 3200, 6400], "core.timing.jump grid sizes changed")


    def ms(path: str, d: int, name: str) -> None:
        add(name, fix(1000.0 * get(path), d), f"1000 * {path}")


    ms(TJ + "[5].apply_dense", 2, "VerTimeDenseApply")
    ms(TJ + "[5].apply_fft", 2, "VerTimeFFTApply")
    ms(TJ + "[5].apply_recursion", 2, "VerTimeRecApply")
    ms(TJ + "[5].build_dense", 0, "VerTimeDenseBuild")
    ms(TJ + "[5].build_fft", 0, "VerTimeFFTBuild")
    ms(TJ + "[5].build_recursion", 0, "VerTimeRecBuild")
    F("VerTimeDenseMB", TJ + "[5].dense_MB", 0)
    ms(TJ + "[2].apply_fft", 2, "VerTimeFFTEight")
    ms(TJ + "[2].apply_dense", 2, "VerTimeDenseEight")
    ms(TJ + "[1].apply_recursion", 2, "VerTimeRecFour")
    ms(TJ + "[1].apply_dense", 2, "VerTimeDenseFour")
    TL = "core.timing.lcp"
    require([(r["M"], r["method"]) for r in get(TL)[3:6]] == [(400, "it"), (400, "bs"), (400, "psor")],
            "core.timing.lcp rows 3..5 are not the (400,200) it / bs / psor runs")
    F("VerTimeLcpIT", TL + "[3].time", 3)
    F("VerTimeLcpBS", TL + "[4].time", 3)
    F("VerTimeLcpPSOR", TL + "[5].time", 3)
    ms(TJ + "[4].apply_recursion", 2, "VerTimeRecThirtyTwo")
    F("VerTimeReps", "core.timing.reps", 0)
    F("VerTimeLcpReps", "core.timing.lcp_reps", 0)
    F("VerTimeCPULoad", "core.timing.cpu_load_percent", 0)
    WP = get("core.timing.work_precision")
    require(sorted({(r["M"], r["N"]) for r in WP}) == [(200, 100), (400, 200), (800, 400), (1600, 800)],
            "core.timing.work_precision grids changed")
    _wp = {(r["M"], r["method"]): r for r in WP}
    require(all(abs(_wp[(M, "it")]["err"]) < abs(_wp[(M, "bs")]["err"]) for M in (200, 400, 800, 1600)),
            "work-precision: the splitting is not the more accurate on every grid")
    require(_wp[(1600, "it")]["time"] < _wp[(1600, "bs")]["time"], "work-precision: the splitting is not the faster at (1600,800)")
    _ap = {r["M"]: r for r in jump}
    require(_ap[800]["apply_fft"] < _ap[800]["apply_dense"] and _ap[400]["apply_fft"] >= _ap[400]["apply_dense"],
            "timing: the FFT does not overtake the dense form exactly from M = 800")
    require(_ap[400]["apply_recursion"] < _ap[400]["apply_dense"] and _ap[200]["apply_recursion"] >= _ap[200]["apply_dense"],
            "timing: the recursion does not overtake the dense form exactly from M = 400")
    add("VerWPITTimeFine", fix(_wp[(1600, "it")]["time"], 2), "core.timing.work_precision (1600,800) it .time")
    add("VerWPBSTimeFine", fix(_wp[(1600, "bs")]["time"], 2), "core.timing.work_precision (1600,800) bs .time")
    add("VerWPITErrFine", sci(abs(_wp[(1600, "it")]["err"]), 2), "derived: |core.timing.work_precision (1600,800) it .err|")
    add("VerWPBSErrFine", sci(abs(_wp[(1600, "bs")]["err"]), 2), "derived: |core.timing.work_precision (1600,800) bs .err|")

    heading("Section 5.9, scheduled jump: S1 (scheduled.S1)")
    S1 = "scheduled.S1"
    F("VerSejEAbsZ", S1 + ".E_absZ", 4)
    F("VerSejSdZ", S1 + ".sd_Z", 4)
    F("VerSejKappa", S1 + ".kappa_E", 8)
    F("VerSejKappaLin", S1 + ".kappa_lin", 8)
    require(get(S1 + ".kappa_lin") > get(S1 + ".kappa_E") > 0, "the linear compensator is not the larger of the two")
    add("VerSejKappaRelDiff", fix(100.0 * (get(S1 + ".kappa_lin") / get(S1 + ".kappa_E") - 1.0), 2),
        "derived: 100 * (scheduled.S1.kappa_lin / scheduled.S1.kappa_E - 1)")
    F("VerSejVar", S1 + ".cumulants.c2", 6)
    F("VerSejVarDiff", S1 + ".cumulants.sigma2T", 6)
    F("VerSejVarZ", S1 + ".cumulants.varZ", 6)
    add("VerSejVarShare", fix(100.0 * get(S1 + ".cumulants.varZ") / get(S1 + ".cumulants.c2"), 0),
        "derived: 100 * scheduled.S1.cumulants.varZ / scheduled.S1.cumulants.c2")
    add("VerSejCosPut", same([fix(get(S1 + ".put.cos12"), 8), fix(get(S1 + ".put.cos14"), 8)],
                             "S1 put: COS at 2^12 and 2^14 'the same to all digits shown'"),
        "scheduled.S1.put.cos14 (= .cos12 at eight decimals)")
    add("VerSejCosCheckMax", pow10_ceil(max(abs(get(S1 + f".{k}.cos_check_minus_ref")) for k in ("put", "call"))),
        "derived: smallest power of ten above max over put and call of |scheduled.S1.<kind>.cos_check_minus_ref|")
    F("VerSejMixPut", S1 + ".put.mixture", 8)
    S("VerSejMixErr", S1 + ".put.mixture_err", 1)
    add("VerSejCosMix", sci(abs(get(S1 + ".put.cos14") - get(S1 + ".put.mixture")), 2),
        "derived: |scheduled.S1.put.cos14 - scheduled.S1.put.mixture|")
    F("VerSejBSNoEv", S1 + ".put.bs_no_event", 8)
    add("VerSejPremium", same([fix(get(S1 + f".{k}.event_premium"), 6) for k in ("put", "call")],
                              "S1 event premium 'the same for the call'"),
        "scheduled.S1.put.event_premium (= scheduled.S1.call.event_premium at six decimals)")
    add("VerSejOrd", same([fix(r["order"], 2) for r in get(S1 + ".put.rows")[1:]], "S1 put orders 'at every level'"),
        "scheduled.S1.put.rows[1:].order (all equal at two decimals)")
    _o1 = [r["order"] for k in ("put", "call") for r in get(f"{S1}.{k}.rows")[1:]]
    require(fix(min(_o1), 2) != fix(max(_o1), 2),
            "S1 put and call orders are all equal at two decimals: the abstract's range should be one value")
    add("VerSejOrdMin", fix(min(_o1), 2), "derived: min of scheduled.S1.put.rows[1:].order and scheduled.S1.call.rows[1:].order")
    add("VerSejOrdMax", fix(max(_o1), 2), "derived: max over the same orders")
    S("VerSejPutErrA", S1 + ".put.rows[0].err", 3)
    S("VerSejPutErrE", S1 + ".put.rows[4].err", 3)
    S("VerSejCallErrA", S1 + ".call.rows[0].err", 3)
    S("VerSejCallErrE", S1 + ".call.rows[4].err", 3)
    for k in range(1, 5):
        F(f"VerSejCallOrd{LET[k]}", f"{S1}.call.rows[{k}].order", 2)
    S("VerSejParity", S1 + ".parity.diff", 2)
    oc = get(S1 + ".operator_checks")
    add("VerSejMassMax", sci(max(r["mass_error"] for r in oc), 2), "derived: max_k scheduled.S1.operator_checks[k].mass_error")
    for k in range(4):
        S(f"VerSejMart{LET[k]}", f"{S1}.operator_checks[{k}].martingale_error", 2)
    require([r["M"] for r in oc] == [200, 400, 800, 1600], "scheduled.S1.operator_checks grids are not M = 200..1600")
    add("VerSejMartFactor", same([fix(oc[k]["martingale_error"] / oc[k + 1]["martingale_error"], 2) for k in range(3)],
                                 "S1 martingale error 'falling by the same factor per halving'"),
        "derived: scheduled.S1.operator_checks[k].martingale_error / [k+1].martingale_error, k = 0..2 (all equal at two decimals)")
    for k in range(4):
        S(f"VerSejQuad{LET[k]}", f"{S1}.operator_checks[{k}].quad_error", 3)
    F("VerSejAsym", S1 + ".orientation.asym_ratio_at_lnK", 8)
    F("VerSejRefl", S1 + ".orientation.reflected_would_give", 6)
    _o = get(S1 + ".orientation")
    require(abs(_o["reflected_would_give"] - _o["reflected_closed_form"]) < 1e-5,
            "scheduled.S1: the reflected operator applied to e^x does not equal E[e^Z]E[e^-Z] (Appendix B states it does)")
    require(abs(_o["reflected_would_give"] - 1) > 1e4 * abs(_o["asym_ratio_at_lnK"] - 1),
            "scheduled.S1: the reflected deviation is not four orders of magnitude above the grid error (Appendix B)")
    F("VerSejUncompRatio", S1 + ".orientation.uncompensated_ratio", 8)
    U = S1 + ".uncompensated_800_400"
    F("VerSejUncompPut", U + ".put", 6)
    F("VerSejUncompCall", U + ".call", 6)
    F("VerSejUncompCP", U + ".C_minus_P", 6)
    F("VerSejUncompParity", U + ".parity", 6)
    F("VerSejViolation", U + ".violation", 4, sign=True)
    F("VerSejSkappa", U + ".S0_kappa_lin", 4, sign=True)
    tev = [r["V"] for r in get(S1 + ".tE_independence_800_400")]
    add("VerSejTESpread", sci(max(tev) - min(tev), 2), "derived: max_k - min_k scheduled.S1.tE_independence_800_400[k].V")
    S("VerSejDomain", S1 + ".domain_check.change", 2)
    for k in range(3):
        S(f"VerSejReachErr{LET[k]}", f"{S1}.jump_reach_800[{k}].err", 3)
    for k in range(3):
        F(f"VerSejReachDx{LET[k]}", f"{S1}.jump_reach_800[{k}].dx", 5)

    heading("Section 5.9, skew orientation: S2 (scheduled.S2) and its figure")
    S2 = "scheduled.S2"
    LC, LM = S2 + ".laws['correct (law of $Z$)']", S2 + ".laws['mirrored (law of $-Z$)']"
    F("VerSkewPDown", S2 + ".P_down", 2)
    F("VerSkewMeanDown", S2 + ".mean_down", 3)
    F("VerSkewMeanUp", S2 + ".mean_up", 3)
    F("VerSkewSkewness", S2 + ".skewness", 3)
    ivd = [abs(r["iv_fd"] - r["iv_cos"]) for law in (LC, LM) for r in get(law + ".rows")]
    add("VerSkewIVAgree", pow10_ceil(max(ivd)),
        "derived: smallest power of ten above max |iv_fd - iv_cos| over scheduled.S2.laws[*].rows[*]")
    F("VerSkewNinetyShort", LC + ".skew_90_110", 3, sign=True)
    F("VerSkewMirNinetyShort", LM + ".skew_90_110", 3, sign=True)
    sym = get(S2 + ".symmetric_cos_iv")
    require(sym["K"][sym["iv"].index(min(sym["iv"]))] == 100.0, "symmetric smile minimum not at the money")
    add("VerSkewSymMin", fix(min(sym["iv"]), 3), "derived: min_k scheduled.S2.symmetric_cos_iv.iv[k] (attained at K = 100)")
    F("VerSkewEZ", S2 + ".E_Z", 3)
    F("VerSkewEexpZ", S2 + ".E_expZ", 6)
    F("VerSkewKappa", S2 + ".kappa_E", 6)
    F("VerSkewNinety", LC + ".skew_90_110", 5, sign=True)
    F("VerSkewNinetyFive", LC + ".skew_95_105", 5, sign=True)
    F("VerSkewMirKappa", LM + ".kappa_E", 6, sign=True)
    F("VerSkewMirNinety", LM + ".skew_90_110", 5, sign=True)
    F("VerSkewMirNinetyFive", LM + ".skew_95_105", 5, sign=True)
    require(sym["K"][1] == 90.0 and sym["K"][3] == 100.0 and sym["K"][5] == 110.0, "symmetric_cos_iv strikes changed")
    F("VerSkewSymNinety", S2 + ".symmetric_cos_iv.iv[1]", 5)
    F("VerSkewSymAtm", S2 + ".symmetric_cos_iv.iv[3]", 5)
    F("VerSkewSymOneTen", S2 + ".symmetric_cos_iv.iv[5]", 5)
    fdc = [abs(r["fd_minus_cos"]) for law in (LC, LM) for r in get(law + ".rows")]
    add("VerSkewFdCosMax", sci(max(fdc), 2), "derived: max |fd_minus_cos| over scheduled.S2.laws[*].rows[*]")
    add("VerSkewNOptWords", words(len(fdc)),
        "derived: number of rows of scheduled.S2.laws[*].rows (both laws), the options of the maximum above, in words",
        math_mode=False)
    add("VerSkewIVDiffMax", sci(max(ivd), 1), "derived: max |iv_fd - iv_cos| over scheduled.S2.laws[*].rows[*]")

    heading("Section 5.9, American put with the announcement: S3, S4 (scheduled.S3, scheduled.S4)")
    HR = "scheduled.S3.cases['r=0.10']"
    F("VerSejAmEu", B3 + ".eu_atm", 6)
    F("VerSejAmCos", B3 + ".cos_atm", 6)
    F("VerSejAmAm", B3 + ".am_atm", 6)
    F("VerSejAmEEP", B3 + ".EEP_atm", 6)
    F("VerSejAmEEPNoEv", B3 + ".EEP_noevent", 6)
    require(get(B3 + ".by_S[4].S") == 105.0 and get(B3 + ".by_S[0].S") == 85.0, "scheduled.S3 by_S spots changed")
    add("VerSejAmEEPRatioWords", words(round(get(B3 + ".by_S[4].EEP") / get(B3 + ".by_S[4].EEP_noevent"))),
        "derived: round(scheduled.S3.cases.base.by_S[4].EEP / .EEP_noevent), in words", math_mode=False)
    add("VerSejAmEEPRatioAtm", fix(get(B3 + ".EEP_atm") / get(B3 + ".EEP_noevent"), 1),
        "derived: scheduled.S3.cases.base.EEP_atm / .EEP_noevent (both FD American minus FD European on the same grid)")
    require(get(B3 + ".by_S[0].EEP") < get(B3 + ".by_S[0].EEP_noevent"), "S = 85: the premium without the event is not the larger")
    require(all(get(HR + ".by_S")[i]["EEP"] > get(B3 + ".by_S")[i]["EEP"] and
                get(HR + ".by_S")[i]["EEP_noevent"] > get(B3 + ".by_S")[i]["EEP_noevent"] for i in range(5)),
            "r = 0.10 does not raise every premium of Panel A")
    F("VerSejAmEEPOneOFive", B3 + ".by_S[4].EEP", 6)
    F("VerSejAmEEPNoEvOneOFive", B3 + ".by_S[4].EEP_noevent", 6)
    F("VerSejAmEEPEightyFive", B3 + ".by_S[0].EEP", 6)
    F("VerSejAmEEPNoEvEightyFive", B3 + ".by_S[0].EEP_noevent", 6)
    F("VerSejAmEEPHiR", HR + ".EEP_atm", 6)
    F("VerSejAmEEPNoEvHiR", HR + ".EEP_noevent", 6)
    S("VerSejAmMinCont", B3 + ".min_cont_minus_payoff", 3, sign=True)
    S("VerSejAmMinContHiR", HR + ".min_cont_minus_payoff", 3, sign=True)
    F("VerSejBoundTodayHiR", HR + ".S_star_today", 3)
    F("VerSejBoundAfterHiR", HR + ".S_star_after", 3)
    F("VerSejAnnVal", B3 + ".announcement_value_atm", 6, sign=True)
    F("VerSejAnnValHiR", HR + ".announcement_value_atm", 6, sign=True)
    add("VerSejITMWords", words(round(100.0 * (1.0 - get(B3 + ".S_star_today") / 100.0))),
        "derived: round(100 * (1 - scheduled.S3.cases.base.S_star_today / K)), K = 100, in words", math_mode=False)
    PL = "scheduled.S4.placement"
    pl = get(PL)
    out = [k for k, r in enumerate(pl) if not r["in_life"]]
    inn = [k for k, r in enumerate(pl) if r["in_life"]]
    add("VerPlaceEuOut", same([fix(pl[k]["eu_put"], 6) for k in out], "S4 European put outside the life"),
        f"scheduled.S4.placement[{out[0]}].eu_put (all placements outside the life)")
    add("VerPlaceBSOut", fix(pl[out[0]]["eu_put_ref"], 6), f"scheduled.S4.placement[{out[0]}].eu_put_ref")
    add("VerPlaceIVOut", fix(pl[out[0]]["iv_eu_put"], 5), f"scheduled.S4.placement[{out[0]}].iv_eu_put")
    add("VerPlaceEuIn", same([fix(pl[k]["eu_put"], 6) for k in inn], "S4 European put 'at every placement' in the life"),
        f"scheduled.S4.placement[{inn[0]}..{inn[-1]}].eu_put (all equal at six decimals)")
    add("VerPlaceIVIn", same([fix(pl[k]["iv_eu_put"], 5) for k in inn], "S4 implied volatility in the life"),
        f"scheduled.S4.placement[{inn[0]}..{inn[-1]}].iv_eu_put (all equal at five decimals)")
    am_in = [pl[k]["am_put"] for k in inn]
    require(all(a > b for a, b in zip(am_in, am_in[1:])), "S4 American put is not monotone in t_E")
    add("VerPlaceAmFirst", fix(am_in[0], 6), f"scheduled.S4.placement[{inn[0]}].am_put")
    add("VerPlaceAmLast", fix(am_in[-1], 6), f"scheduled.S4.placement[{inn[-1]}].am_put")
    add("VerPlaceEEPFirst", fix(pl[inn[0]]["EEP"], 6), f"scheduled.S4.placement[{inn[0]}].EEP")
    add("VerPlaceEEPLast", fix(pl[inn[-1]]["EEP"], 6), f"scheduled.S4.placement[{inn[-1]}].EEP")
    # Placements are in trading days from today; the option expires at T_BASE * 252 = 9 trading days.
    T_DAYS = VS.T_BASE * 252.0
    require(abs(T_DAYS - round(T_DAYS)) < 1e-9, "verify_scheduled.T_BASE is not a whole number of trading days")
    T_DAYS = round(T_DAYS)
    require(all(r["in_life"] == (0.0 < r["tE_days"] < T_DAYS) for r in pl), "S4 in_life flags disagree with 0 < t_E < T")
    d_first, d_last = pl[0]["tE_days"], pl[-1]["tE_days"]
    require(d_first < 0 and float(d_first).is_integer(), "the first S4 placement is not a whole number of days before today")
    require(d_last > T_DAYS and float(d_last).is_integer(), "the last S4 placement is not a whole number of days after expiry")
    add("VerPlaceBeforeWords", words(int(-d_first)), "derived: -scheduled.S4.placement[0].tE_days, in words", math_mode=False)
    add("VerPlaceLastWords", words(int(d_last)), f"scheduled.S4.placement[{len(pl) - 1}].tE_days, in words", math_mode=False)
    add("VerPlaceAfterWords", words(int(d_last) - T_DAYS),
        f"derived: scheduled.S4.placement[{len(pl) - 1}].tE_days - 252 * T_BASE (T_BASE = 9/252, verify_scheduled), in words",
        math_mode=False)
    add("VerPlaceInFirstDays", fix(pl[inn[0]]["tE_days"], 1), f"scheduled.S4.placement[{inn[0]}].tE_days")
    add("VerPlaceInLastDays", fix(pl[inn[-1]]["tE_days"], 1), f"scheduled.S4.placement[{inn[-1]}].tE_days")
    SL = "scheduled.S3.ladder"
    for k in range(1, 5):
        S(f"VerSejLadDiff{LET[k]}", f"{SL}.rows[{k}].diff", 3)
    lr = [get(f"{SL}.rows[{k}].ratio") for k in range(2, 5)]
    for k in range(2, 5):
        F(f"VerSejLadRatio{LET[k]}", f"{SL}.rows[{k}].ratio", 2)
    add("VerSejLadOrder", same([fix(math.log2(sum(lr) / len(lr)), 1)] + [fix(math.log2(x), 1) for x in lr],
                               "S3 ladder order 'about'"),
        "derived: log2 of the mean of scheduled.S3.ladder.rows[2:].ratio (each log2 rounds the same)")
    F("VerSejLadRich", SL + ".richardson", 6)
    F("VerSejLadIT", SL + ".it_400_200", 6)
    F("VerSejLadPSOR", SL + ".psor_400_200", 6)
    F("VerSejLadBS", SL + ".bs_400_200", 6)
    add("VerSejLadSplitErr", sci(get(SL + ".it_400_200") - get(SL + ".psor_400_200"), 1),
        "derived: scheduled.S3.ladder.it_400_200 - .psor_400_200")
    S("VerSejLadDiffShort", SL + ".rows[1].diff", 2)
    SC = "scheduled.S4.scale"
    add("VerScaleStraddleMin", fix(100.0 * get(SC + "[0].straddle_over_S0"), 1), "100 * scheduled.S4.scale[0].straddle_over_S0")
    add("VerScaleStraddleMax", fix(100.0 * get(SC + "[5].straddle_over_S0"), 1), "100 * scheduled.S4.scale[5].straddle_over_S0")
    F("VerScaleIVMin", SC + "[0].iv_atm", 2)
    F("VerScaleIVMax", SC + "[5].iv_atm", 2)
    require(get(SC + "[0].E_absZ") == 0.0, "scheduled.S4.scale[0] is not the no-jump case")
    F("VerScaleEAbsZMax", SC + "[5].E_absZ", 3)

    heading("Section 5.9, same total variance, three models: S5 (scheduled.S5) and its figure")
    S5 = "scheduled.S5"
    F("VerModVar", S5 + ".var_a", 6)
    require(fix(get(S5 + ".var_a"), 6) == fix(get(S5 + ".var_b"), 6), "S5 variances of (a) and (b) differ")
    F("VerModSigmaCShort", S5 + ".sigma_c", 3)
    F("VerModDensB", S5 + ".density.at_zero.b", 3)
    F("VerModDensA", S5 + ".density.at_zero.a", 3)
    F("VerModDensC", S5 + ".density.at_zero.c", 3)
    # The caption quotes the at-the-money value of smile (a).  On the unit strike grid of the figure
    # (figure_data.models in verification_scheduled.json) the smile is lowest at K = 99, at 0.621.
    F("VerModIVAtmAShort", S5 + ".smile_points.100.a", 3)
    _fm = FIGDATA.get("scheduled", {}).get("models")
    require(_fm is not None, "figure_data.models missing from output/verification_scheduled.json")
    _iK = _fm["K"].index(100.0)
    require(abs(_fm["smile_a"][_iK] - get(S5 + ".smile_points.100.a")) < 5e-6,
            "plotted smile (a) at K = 100 disagrees with scheduled.S5.smile_points.100.a")
    _imin = min(range(len(_fm["K"])), key=lambda i: _fm["smile_a"][i])
    require(abs(_fm["K"][_imin] - K_STRIKE) <= 2.0, "plotted smile (a) is not lowest near the money")
    add("VerModSmileAMin", fix(_fm["smile_a"][_imin], 3),
        "derived: min_k figure_data.models.smile_a[k] (output/verification_scheduled.json), the plotted curve")
    add("VerModSmileAMinK", fix(_fm["K"][_imin], 0), "figure_data.models.K at that minimum")
    F("VerModIVAtmBShort", S5 + ".smile_points.100.b", 3)
    F("VerModSmileEightyB", S5 + ".smile_points.80.b", 3)
    F("VerModSmileOneTwentyB", S5 + ".smile_points.120.b", 3)
    F("VerModSmileEightyA", S5 + ".smile_points.80.a", 3)
    F("VerModSmileOneTwentyA", S5 + ".smile_points.120.a", 3)
    F("VerModPZero", S5 + ".P0", 3)
    F("VerModPTwoPlus", S5 + ".P2plus", 3)
    F("VerModSigmaC", S5 + ".sigma_c", 6)
    rows_m = get(S5 + ".rows")
    add("VerModFdCosA", sci(max(abs(r["fd_a_minus_cos"]) for r in rows_m), 2), "derived: max_k |scheduled.S5.rows[k].fd_a_minus_cos|")
    add("VerModFdCosB", sci(max(abs(r["fd_b_minus_cos"]) for r in rows_m), 2), "derived: max_k |scheduled.S5.rows[k].fd_b_minus_cos|")
    F("VerModKurtA", S5 + ".excess_kurtosis.a", 3)
    F("VerModKurtB", S5 + ".excess_kurtosis.b", 3)
    F("VerModKurtC", S5 + ".excess_kurtosis.c", 0)
    for m in "abc":
        F(f"VerModCore{m.upper()}", f"{S5}.density.core['0.02'].{m}", 3)
    for thr, nm in (("0.05", "Five"), ("0.10", "Ten"), ("0.20", "Twenty")):
        for m in "abc":
            F(f"VerModTail{nm}{m.upper()}", f"{S5}.density.tails['{thr}'].{m}", 3)
    require(rows_m[1]["K"] == 100.0 and rows_m[1]["kind"] == "put", "scheduled.S5.rows[1] is not the ATM put")
    for m in "abc":
        F(f"VerModPut{m.upper()}", f"{S5}.rows[1].price_{m}", 6)
    pa, pb, pc = (rows_m[1][f"price_{m}"] for m in "abc")
    add("VerModRatioB", fix(pb / pa, 2), "derived: scheduled.S5.rows[1].price_b / .price_a")
    add("VerModRatioC", fix(pc / pa, 2), "derived: scheduled.S5.rows[1].price_c / .price_a")
    for m in "abc":
        F(f"VerModIVAtm{m.upper()}", f"{S5}.rows[1].iv_{m}", 5)
    add("VerModBelowWords", words(round(100.0 * (1.0 - pb / pa))),
        "derived: round(100 * (1 - scheduled.S5.rows[1].price_b / .price_a)), in words", math_mode=False)
    add("VerModAboveWords", words(round(100.0 * (pc / pa - 1.0))),
        "derived: round(100 * (scheduled.S5.rows[1].price_c / .price_a - 1)), in words", math_mode=False)
    require(rows_m[0]["K"] == 90.0 and rows_m[3]["K"] == 110.0, "scheduled.S5.rows strikes changed")
    F("VerModIVNinetyB", S5 + ".rows[0].iv_b", 5)
    F("VerModIVNinetyA", S5 + ".rows[0].iv_a", 5)
    F("VerModIVOneTenB", S5 + ".rows[3].iv_b", 5)
    F("VerModIVOneTenA", S5 + ".rows[3].iv_a", 5)
    add("VerModIVGauss", same([fix(r["iv_c"], 5) for r in rows_m], "Gaussian implied volatility flat across strikes"),
        "scheduled.S5.rows[*].iv_c (all equal at five decimals)")
    F("VerModSmileEightyBLong", S5 + ".smile_points.80.b", 4)
    F("VerModSmileOneTwentyBLong", S5 + ".smile_points.120.b", 4)
    add("VerModSmileGaussLong", same([fix(get(f"{S5}.smile_points.{k}.c"), 4) for k in ("80", "120")], "Gaussian smile"),
        "scheduled.S5.smile_points.80.c (= .120.c at four decimals)")
    F("VerModSmileEightyALong", S5 + ".smile_points.80.a", 4)
    F("VerModSmileOneTwentyALong", S5 + ".smile_points.120.a", 4)
    for m in "abc":
        F(f"VerModEEP{m.upper()}", f"{S5}.rows[1].EEP_{m}", 4)
    add("VerModEEPRatioWords", words(int(round(rows_m[1]["EEP_a"] / rows_m[1]["EEP_b"] / 10.0)) * 10),
        "derived: scheduled.S5.rows[1].EEP_a / .EEP_b rounded to tens, in words", math_mode=False)

    heading("Section 5, the time step: fixed-dx temporal ladders and error splits (core.T8, scheduled.S6; Table verif-temporal)")
    es = get(T2 + ".error_split")
    add("VerSplitShareEu", fix(100.0 * (es["err_800_400"] - es["err_800_3200"]) / es["err_800_400"], 1),
        "derived: 100 * (core.T2.error_split.err_800_400 - .err_800_3200) / .err_800_400")
    T8 = "core.T8"
    require(get(T8 + ".M") == 3200 and get(T8 + ".N")[0] == 25 and get(T8 + ".N")[-1] == 3200,
            "core.T8 temporal ladder is not M = 3200, N = 25..3200")
    SPL = get(T8 + ".split")
    require([(x["M"], x["N"]) for x in SPL["it"]] == [(800, 400), (800, 3200), (6400, 400)], "core.T8.split grids changed")
    for meth, nm in (("it", "IT"), ("bs", "BS")):
        e0, et, esp = (SPL[meth][k]["err"] for k in range(3))
        add(f"VerSplitAm{nm}Base", sci(e0, 3, sign=True), f"core.T8.split.{meth}[0].err (800,400) against core.T8.reference.100")
        add(f"VerSplitAm{nm}Time", sci(et, 3, sign=True), f"core.T8.split.{meth}[1].err (800,3200)")
        add(f"VerSplitAm{nm}Space", sci(esp, 3, sign=True), f"core.T8.split.{meth}[2].err (6400,400)")
        add(f"VerSplitShareKou{nm}", fix(100.0 * abs(e0 - et) / abs(e0), 1),
            f"derived: 100 * |core.T8.split.{meth}[0].err - [1].err| / |[0].err| (temporal share at (800,400))")
    SH8 = get(T8 + ".share_ladder_grid")
    require((SH8["it"]["M"], SH8["it"]["N"]) == (3200, 1600), "core.T8.share_ladder_grid is not (3200,1600)")
    for meth, nm in (("it", "IT"), ("bs", "BS")):
        add(f"VerShareKou{nm}", fix(100.0 * abs(SH8[meth]["temporal"]) / abs(SH8[meth]["total"]), 0),
            f"derived: 100 * |core.T8.share_ladder_grid.{meth}.temporal / .total| at (3200,1600)")
        S(f"VerShareKou{nm}Temporal", f"{T8}.share_ladder_grid.{meth}.temporal", 1)
        S(f"VerShareKou{nm}Total", f"{T8}.share_ladder_grid.{meth}.total", 1)
    LT = get(T8 + ".ladders")


    def _rng(vals, d=2):
        v = [x for x in vals if x is not None]
        return fix(min(v), d), fix(max(v), d)


    def _rng_add(name, vals, src, d=2):
        lo, hi = _rng(vals, d)
        add(f"{name}Min", lo, f"derived: min of {src}")
        add(f"{name}Max", hi, f"derived: max of {src}")


    _rng_add("VerTLEuKou", LT["100"]["eu"]["ratio"][2:] + LT["90"]["eu"]["ratio"][2:] + LT["110"]["eu"]["ratio"][2:],
             "core.T8.ladders.{90,100,110}.eu.ratio[2:]")
    _rng_add("VerTLBSKou", LT["100"]["bs"]["ratio"][2:], "core.T8.ladders.100.bs.ratio[2:]")
    _rng_add("VerTLBSKouOneTen", LT["110"]["bs"]["ratio"][2:], "core.T8.ladders.110.bs.ratio[2:]")
    _rng_add("VerTLITKou", LT["100"]["it"]["ratio"][2:], "core.T8.ladders.100.it.ratio[2:]")
    _rng_add("VerTLITKouOneTen", LT["110"]["it"]["ratio"][2:], "core.T8.ladders.110.it.ratio[2:]")
    _rng_add("VerTLBSKouOrd", [math.log2(x) for x in LT["100"]["bs"]["ratio"][2:]],
             "log2 of core.T8.ladders.100.bs.ratio[2:]", 1)
    DP = get(T8 + ".deep.100")
    _dq = []
    for _m in DP.values():                       # ratios that involve a time step finer than the temporal ladder's
        for _i in range(2, len(_m["N"])):
            if _m["ratio"][_i] is not None and _m["N"][_i] > 3200:
                _dq.append(_m["ratio"][_i])
    _rng_add("VerTLDeepKou", _dq, "core.T8.deep.100.*.ratio[i] with N[i] > 3200")
    _rng_add("VerTLDeepKouOrd", [math.log2(x) for x in _dq], "log2 of the same ratios", 1)
    F("VerTLDeepN", T8 + ".reference.100.N_last", 0)
    S6 = "scheduled.S6"
    require(get(S6 + ".M") == 1600 and get(S6 + ".N")[-1] == 3200, "scheduled.S6 temporal ladder is not M = 1600, N to 3200")
    LS6 = get(S6 + ".ladders")
    _rng_add("VerTLEuSched", LS6["eu"]["ratio"][3:], "scheduled.S6.ladders.eu.ratio[3:]")
    F("VerTLEuSchedFirst", S6 + ".ladders.eu.ratio[2]", 2)
    _rng_add("VerTLBSSched", LS6["bs"]["ratio"][2:], "scheduled.S6.ladders.bs.ratio[2:]")
    _rng_add("VerTLITSched", LS6["it"]["ratio"][2:], "scheduled.S6.ladders.it.ratio[2:]")
    _rng_add("VerTLBSSchedOrd", [math.log2(x) for x in LS6["bs"]["ratio"][2:]], "log2 of scheduled.S6.ladders.bs.ratio[2:]", 1)
    SH6 = get(S6 + ".share_ladder_grid")
    require((SH6["M"], SH6["N"]) == (1600, 800), "scheduled.S6.share_ladder_grid is not (1600,800)")
    for key, nm in (("eu", "Eu"), ("it", "IT"), ("bs", "BS"), ("eep_it", "EEPIT"), ("eep_bs", "EEPBS")):
        add(f"VerShareSched{nm}", fix(100.0 * SH6[key]["share"], 0 if 100.0 * SH6[key]["share"] >= 1.0 else 1),
            f"derived: 100 * scheduled.S6.share_ladder_grid.{key}.share at (1600,800)")
    JS = get(S6 + ".joint")
    require(JS["grids"] == [[200, 100], [400, 200], [800, 400], [1600, 800], [3200, 1600]], "scheduled.S6.joint grids changed")
    F("VerJointBSSchedFirst", S6 + ".joint.bs.ratio[2]", 2)
    F("VerJointBSSchedLast", S6 + ".joint.bs.ratio[4]", 2)
    F("VerJointITSchedFirst", S6 + ".joint.it.ratio[2]", 2)
    F("VerJointITSchedLast", S6 + ".joint.it.ratio[4]", 2)
    require(JS["bs"]["ratio"][4] < JS["bs"]["ratio"][2], "scheduled.S6 exact-LCP joint ratios do not fall")
    for k in (2, 3, 4):
        F(f"VerEEPRatioIT{LET[k - 2]}", f"{S6}.joint.eep_it.ratio[{k}]", 2)
        F(f"VerEEPRatioBS{LET[k - 2]}", f"{S6}.joint.eep_bs.ratio[{k}]", 2)
    _rng_add("VerEEPOrd", [math.log2(x) for x in JS["eep_it"]["ratio"][2:] + JS["eep_bs"]["ratio"][2:]],
             "log2 of scheduled.S6.joint.eep_{it,bs}.ratio[2:]", 1)
    _rng_add("VerEEPOrdRef", JS["eep_it"]["order"][1:] + JS["eep_bs"]["order"][1:],
             "scheduled.S6.joint.eep_{it,bs}.order[1:] (observed orders against the EEP reference)", 1)
    F("VerSchedAmRef", S6 + ".reference.value", 6)
    F("VerSchedEEPRef", S6 + ".reference.eep", 6)

    heading("Section 5, American calls with a dividend yield (core.T9, scheduled.S7; Table verif-calls)")
    CA = get("core.T9.cases")
    require(len(CA) == 3 and all([r["M"] for r in c["rows"]] == [400, 800, 1600] for c in CA), "core.T9 cases or grids changed")
    add("VerCallErrMaxFine", sci(max(abs(c["rows"][-1]["err_am"]) for c in CA), 1),
        "derived: max over core.T9.cases of |rows[-1].err_am| (1600,800)")
    _rng_add("VerCallOrd", [r["order"] for c in CA for r in c["rows"][1:]], "core.T9.cases[*].rows[1:].order")
    add("VerCallEEPErrMaxFine", sci(max(abs(c["rows"][-1]["eep_err"]) for c in CA), 1),
        "derived: max over core.T9.cases of |rows[-1].eep_err|")
    add("VerCallSymMaxFine", sci(max(abs(c["rows"][-1]["call_minus_dual_put"]) for c in CA), 1),
        "derived: max over core.T9.cases of |rows[-1].call_minus_dual_put|")
    add("VerCallRefUnc", sci(max(abs(c["binomial"]["bbsr_change"]) for c in CA), 1),
        "derived: max over core.T9.cases of |binomial.bbsr_change|")
    _rng_add("VerCallEEP", [c["eep_ref"] for c in CA], "core.T9.cases[*].eep_ref", 3)
    S7 = get("scheduled.S7")
    require([x["S"] for x in S7["spots"]] == [95.0, 100.0, 105.0] and [r["M"] for r in S7["spots"][0]["rows"]] == [400, 800, 1600],
            "scheduled.S7 spots or grids changed")
    add("VerSymCosMax", sci(max(abs(x["cos_call_minus_dual"]) for x in S7["spots"]), 1),
        "derived: max over scheduled.S7.spots of |cos_call_minus_dual|")
    add("VerSymAmMaxCoarse", sci(max(abs(x["rows"][0]["am_call_minus_dual"]) for x in S7["spots"]), 1),
        "derived: max over scheduled.S7.spots of |rows[0].am_call_minus_dual| (400,200)")
    add("VerSymAmMaxFine", sci(max(abs(x["rows"][-1]["am_call_minus_dual"]) for x in S7["spots"]), 1),
        "derived: max over scheduled.S7.spots of |rows[-1].am_call_minus_dual| (1600,800)")
    add("VerSymEuCosMaxFine", sci(max(abs(x["rows"][-1]["eu_call_minus_cos"]) for x in S7["spots"]), 1),
        "derived: max over scheduled.S7.spots of |rows[-1].eu_call_minus_cos|")
    _rng_add("VerSymEEP", [x["rows"][-1]["eep_call"] for x in S7["spots"]], "scheduled.S7.spots[*].rows[-1].eep_call", 3)
    F("VerSymDualP", "scheduled.S7.dual.p", 4)
    _te7 = 252.0 * S7["case"]["tE"]
    require(abs(_te7 - round(_te7)) < 1e-9, "scheduled.S7.case.tE is not a whole number of trading days")
    add("VerSymTEDaysWords", words(round(_te7)), "derived: 252 * scheduled.S7.case.tE, in words", math_mode=False)
    F("VerSymQ", "scheduled.S7.case.q", 2)
    require(all(abs(x["rows"][-1]["am_call_minus_dual"]) < abs(x["rows"][0]["am_call_minus_dual"]) for x in S7["spots"]),
            "scheduled.S7: the American call and the symmetric put do not approach each other with the grid")

    heading("Section 5, the published benchmark with background jumps and an announcement (scheduled.S8; Table verif-ls)")
    S8 = get("scheduled.S8")
    LS_TOL_TEXT = S8["tol"] + 1e-9
    require(S8["grids"] == [[1600, 800], [3200, 1600]], "scheduled.S8 grids are not (1600,800) and (3200,1600)")
    require(S8["sets"]["1"]["lam"] == 252.0 and S8["sets"]["2"]["lam"] == 200.0, "scheduled.S8 intensities changed")
    s8 = S8["summary"]
    require(s8["monotone_fd"] and s8["monotone_ls"], "scheduled.S8: the values are not nonincreasing in t_E")
    add("VerLSNAm", fix(s8["n_american"], 0), "scheduled.S8.summary.n_american")
    add("VerLSNEu", fix(s8["n_european"], 0), "scheduled.S8.summary.n_european")
    add("VerLSNWithin", fix(s8["n_within"], 0), "scheduled.S8.summary.n_within (|Richardson - published| <= 0.005)")
    add("VerLSNWithinFine", fix(s8["n_within_fine"], 0), "scheduled.S8.summary.n_within_fine (finer grid alone)")
    add("VerLSNWithinCos", fix(s8["n_within_cos"], 0), "scheduled.S8.summary.n_within_cos")
    F("VerLSMaxDev", "scheduled.S8.summary.max_abs_dev", 4)
    F("VerLSMaxDevFine", "scheduled.S8.summary.max_abs_dev_fine", 4)
    F("VerLSCosMax", "scheduled.S8.summary.max_abs_dev_cos", 4)
    S("VerLSEuFdCos", "scheduled.S8.summary.max_abs_eu_fd_minus_cos_fine", 1)
    S("VerLSDaySens", "scheduled.S8.summary.max_abs_day365", 1)
    _worst = max(((sid, r["K"], te, r[te]["dev"]) for sid, st in S8["sets"].items() for r in st["rows"] for te in ("T-2D", "1.5M", "3D")),
                 key=lambda t: abs(t[3]))
    _d365 = [(r[te]["dev"] + r[te]["day365_change"]) for st in S8["sets"].values() for r in st["rows"] for te in ("T-2D", "3D")]
    add("VerLSDayN", fix(len(_d365), 0), "derived: number of scheduled.S8 cells whose date depends on the day length (T-2D, 3D)")
    add("VerLSDayFail", words(sum(abs(x) > LS_TOL_TEXT for x in _d365)),
        "derived: number of those cells with |dev + day365_change| > 0.005 (Richardson deviation shifted by the change at "
        "(1600,800) when a day is 1/365 year), in words", math_mode=False)
    add("VerLSWorstK", fix(_worst[1], 0), f"derived: strike of the largest |Richardson - published| (set {_worst[0]}, {_worst[2]})")
    add("VerLSWorstSet", fix(float(_worst[0]), 0), "derived: parameter set of that cell")

    heading("Appendix B, Greeks with the announcement (scheduled.S9)")
    G9 = "scheduled.S9.european"
    require(sorted(get(G9).keys()) == ["800_25", "800_400"], "scheduled.S9 European grids changed")
    for g, gn in (("800_400", "Fine"), ("800_25", "Coarse")):
        for nh, hn in (("0", "Zero"), ("4", "Four")):
            S(f"VerSejGreekDelta{gn}{hn}", f"{G9}.{g}.{nh}.max_delta_err", 2)
            S(f"VerSejGreekGamma{gn}{hn}", f"{G9}.{g}.{nh}.max_gamma_err", 2)
            S(f"VerSejGreekTheta{gn}{hn}", f"{G9}.{g}.{nh}.max_theta_err", 2)
        F(f"VerSejGreekParab{gn}", f"{G9}.{g}.0.sig2dtdx2", 1 if gn == "Coarse" else 2)
    F("VerSejGreekThetaK", G9 + ".800_400.4.theta_K_ref", 2)
    require(all(get(f"{G9}.800_25.4.max_{g}_err") > get(f"{G9}.800_25.0.max_{g}_err") for g in ("delta", "gamma", "theta")),
            "scheduled.S9 (800,25): four half steps do not give the larger Greek errors")
    S("VerSejGreekOscCoarseZero", G9 + ".800_25.0.gamma_osc", 2)
    S("VerSejGreekOscCoarseRef", G9 + ".800_25.0.gamma_osc_ref", 2)
    require(get(G9 + ".800_25.0.gamma_osc") < 3.0 * get(G9 + ".800_25.0.gamma_osc_ref"),
            "scheduled.S9 (800,25) without half steps: the gamma oscillates (the text says the convolution largely removes it)")
    add("VerGamOscPlainFactor", fix(get("core.T7.800_25.0.gamma_osc") / get("core.T7.800_25.0.gamma_osc_ref"), 0),
        "derived: core.T7.800_25.0.gamma_osc / .gamma_osc_ref (Kou European put, plain start, no announcement)")
    AG = get("scheduled.S9.american")
    require([x["M"] for x in AG] == [400, 800, 1600, 3200], "scheduled.S9.american grids are not M = 400 .. 3200")
    for key, nm, d in (("delta", "Delta", 6), ("gamma", "Gamma", 6), ("theta", "Theta", 3)):
        add(f"VerSejAm{nm}First", fix(AG[0][key], d), f"scheduled.S9.american[0].{key} (400,200)")
        add(f"VerSejAm{nm}Last", fix(AG[-1][key], d), f"scheduled.S9.american[3].{key} (3200,1600)")
        add(f"VerSejAm{nm}DiffLast", sci(abs(AG[-1][f"{key}_diff"]), 1), f"derived: |scheduled.S9.american[3].{key}_diff|")

    heading("Section 5, accuracy of the production configuration (output/results_price_checks.json, fd_grid_convergence)")
    _PC = json.loads((OUT / "results_price_checks.json").read_text(encoding="utf-8"))["fd_grid_convergence"]
    _SF = json.loads((OUT / "spec_freeze.json").read_text(encoding="utf-8"))
    require(_PC["verdict"] == "pass", "results_price_checks.json: the FD grid study did not pass")
    require(list(_PC["grid_in_settings"]) == list(_SF["settings"]["fd_grid"]) == [400, 200],
            "results_price_checks.json: the FD grid of the study is not the frozen fd_grid (400,200)")
    PCG = "results_price_checks.json: fd_grid_convergence"
    add("VerProdGridM", fix(_PC["grid_in_settings"][0], 0), f"{PCG}.grid_in_settings[0] (= spec_freeze.json settings.fd_grid)")
    add("VerProdGridN", fix(_PC["grid_in_settings"][1], 0), f"{PCG}.grid_in_settings[1]")
    add("VerProdRefM", fix(_PC["grids"][-1][0], 0), f"{PCG}.grids[-1][0] (the reference grid)")
    add("VerProdRefN", fix(_PC["grids"][-1][1], 0), f"{PCG}.grids[-1][1]")
    _pd, _ps = _PC["dev"], _PC["rate_stress_5.5pct"]
    require(_pd["n_quotes"] == _ps["n_quotes"] and _pd["n_events"] == _ps["n_events"], "the two cases of the FD grid study differ in size")
    add("VerProdNQuotes", fix(_pd["n_quotes"], 0), f"{PCG}.dev.n_quotes")
    add("VerProdNEvents", fix(_pd["n_events"], 0), f"{PCG}.dev.n_events")
    _rows = [r for r in _PC["rows"] if r["case"] == "dev"]
    require(len(_rows) == _pd["n_quotes"], "fd_grid_convergence rows do not match n_quotes")
    add("VerProdDTEMin", fix(min(round(252.0 * r["T"]) for r in _rows), 0), f"derived: min of 252 * {PCG}.rows[dev].T")
    add("VerProdDTEMax", fix(max(round(252.0 * r["T"]) for r in _rows), 0), f"derived: max of 252 * {PCG}.rows[dev].T")
    add("VerProdKSMin", fix(min(r["K"] / r["S"] for r in _rows), 2), f"derived: min of {PCG}.rows[dev].K / .S")
    add("VerProdKSMax", fix(max(r["K"] / r["S"] for r in _rows), 2), f"derived: max of {PCG}.rows[dev].K / .S")
    for case, cn in ((_pd, "Dev"), (_ps, "Stress")):
        c4 = case["eep_400x200"]
        add(f"VerProd{cn}Max", sci(c4["max_abs_err"], 1), f"{PCG}.{'dev' if cn == 'Dev' else 'rate_stress_5.5pct'}.eep_400x200.max_abs_err")
        add(f"VerProd{cn}Median", sci(c4["median_abs_err"], 1), f"... .eep_400x200.median_abs_err")
        add(f"VerProd{cn}Rel", sci(c4["max_rel_err_price"], 1), f"... .eep_400x200.max_rel_err_price (relative to the American price)")
        add(f"VerProd{cn}HalfSpread", sci(c4["max_err_over_half_spread"], 1), f"... .eep_400x200.max_err_over_half_spread")
        add(f"VerProd{cn}EEPMedian", sci(case["eep_ref"]["median"], 1), f"... .eep_ref.median (EEP on the reference grid)")
        add(f"VerProd{cn}EEPMax", sci(case["eep_ref"]["max"], 1), f"... .eep_ref.max")
        add(f"VerProd{cn}EuCos", sci(case["eep_400x200_eu_vs_cos_max_abs"], 1),
            f"... .eep_400x200_eu_vs_cos_max_abs (FD European minus COS at (400,200))")
        add(f"VerProd{cn}RatioA", fix(c4["max_abs_err"] / case["eep_800x400"]["max_abs_err"], 1),
            "derived: eep_400x200.max_abs_err / eep_800x400.max_abs_err")
        add(f"VerProd{cn}RatioB", fix(case["eep_800x400"]["max_abs_err"] / case["eep_1600x800"]["max_abs_err"], 1),
            "derived: eep_800x400.max_abs_err / eep_1600x800.max_abs_err")
    add("VerProdSeconds", fix(_pd["eep_400x200"]["seconds_per_solve"], 2), f"{PCG}.dev.eep_400x200.seconds_per_solve")
    _mrate = re.search(r"r = ([\d.]+)%", _PC["note"])
    require(_mrate is not None and "rate_stress_5.5pct" in _PC, "results_price_checks.json: the stress rate is not stated in the note")
    add("VerProdStressRate", _mrate.group(1), f"{PCG}.note ('r = {_mrate.group(1)}%')")
    _r10 = _pd["eep_400x200_eu_vs_cos_max_abs"] / _pd["eep_400x200"]["max_abs_err"]
    require(5.0 < _r10 < 20.0, "the FD European error is not 'about ten times' the premium error at (400,200)")
    # When was the study run, relative to the data-error correction of the freeze record?
    _plog = (OUT / "results_price_log.txt").read_text(encoding="utf-8")
    _fdt = re.findall(r"^\[([0-9T:\-]+Z)\] fd-check verdict", _plog, re.M)
    require(bool(_fdt), "results_price_log.txt has no 'fd-check verdict' line")
    _corr = [a["time_utc"] for a in _SF.get("amendments", []) if "data-error correction" in a.get("reason", "")]
    require(bool(_corr), "spec_freeze.json has no data-error correction amendment")
    _before = _fdt[-1] < _corr[0]
    _ids = sorted({r["event_id"] for r in _rows})
    _in_sub = None
    try:
        import duckdb  # noqa: E402
        _q = (f"select count(distinct event_id) from '{(ROOT / 'data' / 'derived' / 'results_priced.parquet').as_posix()}' "
              f"where event_id in ({','.join(str(i) for i in _ids)}) and \"P_Kou-SEJ-Q-Am\" is not null")
        _in_sub = duckdb.connect().execute(_q).fetchone()[0] == len(_ids)
    except Exception as _exc:  # noqa: BLE001
        print(f"verif_macros.py: warning: could not check the events of the FD grid study against the priced sample ({_exc})",
              file=sys.stderr)
    if _before:
        require(_in_sub is True, "the FD grid study predates the data correction and its events could not be confirmed in the "
                                 "corrected Kou-SEJ-Q-Am subsample; the text needs another sentence")
        _prov = ("The grid study was computed before the data correction of deviation~(viii) in "
                 f"Section~\\ref{{sec:res-design}}; all {words(len(_ids))} of its events remain in the corrected subsample "
                 "of Kou-SEJ-Q-Am.")
    else:
        _prov = "The grid study was computed on the corrected inputs of deviation~(viii) in Section~\\ref{sec:res-design}."
    add("VerProdProvenance", _prov,
        f"derived: last 'fd-check verdict' of results_price_log.txt ({_fdt[-1]}) against the data-error correction amendment of "
        f"spec_freeze.json ({_corr[0]}); events checked in data/derived/results_priced.parquet", math_mode=False)

    # ============================================================================ abstract and conclusion
    heading("Abstract and conclusion (ranges over the ladders of Section 5)")
    o100 = [get(f"{LAD}.100.rows[{k}].order") for k in range(2, 7)]
    add("VerKouOrdAtmFineMin", fix(min(o100), 2), "derived: min_k core.T2.ladder.100.rows[k].order, k = 2..6")
    add("VerKouOrdAtmFineMax", fix(max(o100), 2), "derived: max_k core.T2.ladder.100.rows[k].order, k = 2..6")
    ooff = ([get(f"{LAD}.90.rows[{k}].order") for k in range(2, 7)]
            + [get(f"{LAD}.110.rows[{k}].order") for k in range(2, 7)])
    require(all(1.85 < o < 2.15 for o in ooff), "off the money the orders from the second refinement on are not close to two")
    add("VerKouOrdOffFineMin", fix(min(ooff), 1),
        "derived: min of core.T2.ladder.90.rows[2..6].order and core.T2.ladder.110.rows[2..6].order")
    add("VerKouOrdOffFineMax", fix(max(ooff), 1), "derived: max over the same orders")
    _obs = [r["order"] for k in (P, Cl, S1 + ".put", S1 + ".call") for r in get(k + ".rows")[1:]]
    require(fix(min(_obs), 2) != fix(max(_obs), 2),
            "conclusion: the orders against the closed form and the product CF are one value; quote it as such")
    add("VerBSSejOrdMin", fix(min(_obs), 2),
        "derived: min of core.T1.{put,call}.rows[1:].order and scheduled.S1.{put,call}.rows[1:].order")
    add("VerBSSejOrdMax", fix(max(_obs), 2), "derived: max over the same orders")
    amr = ([get(f"core.T3.{c}.rows[{k}].ratio") for c in ("case1", "case2") for k in range(2, 5)]
           + [get(f"{T4}.100.rows[{k}].ratio") for k in range(2, 7)]
           + [get(f"{T4}.110.rows[{k}].ratio") for k in range(4, 7)]
           + [get(f"{SL}.rows[{k}].ratio") for k in range(2, 5)])
    add("VerAmRatioMin", fix(min(amr), 1),
        "derived: min of the ratios of core.T3.case1/2.rows[2..4], core.T4.100.rows[2..6], core.T4.110.rows[4..6] "
        "(nested grids) and scheduled.S3.ladder.rows[2..4]; S0 = 90 lies at the exercise boundary")
    add("VerAmRatioMax", fix(max(amr), 1), "derived: max over the same ratios")
    r100 = [get(f"{T4}.100.rows[{k}].ratio") for k in range(2, 7)]
    add("VerKouAmRatioAtmMin", fix(min(r100), 1), "derived: min_k core.T4.100.rows[k].ratio, k = 2..6")
    add("VerKouAmRatioAtmMax", fix(max(r100), 1), "derived: max_k core.T4.100.rows[k].ratio, k = 2..6")
    fine = [abs(get(f"{T4}.{s}.rows")[-1]["V"] - get(f"{T4}.{s}.literature")) for s in ("90", "100", "110")]
    add("VerKouAmFineLitMax", sci(max(fine), 2),
        "derived: max over S0 = 90, 100, 110 of |core.T4.<S0>.rows[-1].V - core.T4.<S0>.literature|")
    add("VerKouAmRichLitMax", sci(max(abs(get(f"{T4}.{s}.richardson_minus_literature")) for s in ("90", "100", "110")), 2),
        "derived: max over S0 = 90, 100, 110 of |core.T4.<S0>.richardson_minus_literature|")

    # ============================================================================ Appendix B
    heading("Appendix B (the run totals, the operator agreement and the dense size are defined above)")
    require((get("core.T4.90.rows[7].M"), get("core.T4.90.rows[7].N")) == (12800, 6400),
            "core.T4.90.rows[7] is not the (12800,6400) put at S0 = 90")
    F("VerRunMaxSolve", "core.T4.90.rows[7].runtime", 1)

    # Machine and software (output/verification_env.json, written by verif_env.py).  The record must come
    # from the interpreter of the full runs: its python and numpy versions must equal those of the mode lines.
    for _script, _m in MODE.items():
        require(_m["python"] == ENV["python"] and _m["numpy"] == ENV["packages"]["numpy"]["version"],
                f"verification_env.json (python {ENV['python']}, numpy {ENV['packages']['numpy']['version']}) is not "
                f"from the interpreter of the {_script} run (python {_m['python']}, numpy {_m['numpy']})")
    _t_runs = dt.datetime.fromtimestamp((OUT / "verification.json").stat().st_mtime).astimezone()
    for _pkg in ("scipy", "matplotlib"):
        _inst = ENV["packages"][_pkg]["installed"]
        if _inst is None or dt.datetime.fromisoformat(_inst) > _t_runs:
            print(f"verif_macros.py: warning: {_pkg} {ENV['packages'][_pkg]['version']} was installed at {_inst}, "
                  f"after output/verification.json was written ({_t_runs.isoformat(timespec='seconds')}); "
                  "the version quoted may not be the one of the runs", file=sys.stderr)
    add("VerEnvPython", same([m["python"] for m in MODE.values()], "python version of the two runs"),
        "verification_log.txt: 'python' of the two mode lines (= verification_env.json python)", math_mode=False)
    add("VerEnvNumpy", same([m["numpy"] for m in MODE.values()], "numpy version of the two runs"),
        "verification_log.txt: 'numpy' of the two mode lines (= verification_env.json packages.numpy)", math_mode=False)
    add("VerEnvScipy", ENV["packages"]["scipy"]["version"], "verification_env.json: packages.scipy.version", math_mode=False)
    add("VerEnvMatplotlib", ENV["packages"]["matplotlib"]["version"], "verification_env.json: packages.matplotlib.version",
        math_mode=False)
    add("VerEnvOS", f"{ENV['os']['system']}~{ENV['os']['release']}", "verification_env.json: os.system, os.release",
        math_mode=False)
    add("VerEnvCPUWords", words(ENV["logical_processors"]), "verification_env.json: logical_processors, in words",
        math_mode=False)
    add("VerEnvMem", fix(ENV["memory_GiB"], 1), "verification_env.json: memory_GiB (units of 2^30 bytes)")
    _fast = ENV["fast"]
    require(all(_fast[s]["mode"] == "fast" for s in ("verify_core.py", "verify_scheduled.py")),
            "verification_env.json: the timed runs are not --fast runs")
    add("VerFastCore", fix(_fast["verify_core.py"]["total_runtime_s"], 1),
        "verification_env.json: fast['verify_core.py'].total_runtime_s (its log's 'total runtime', one decimal as logged)")
    add("VerFastSched", fix(_fast["verify_scheduled.py"]["total_runtime_s"], 1),
        "verification_env.json: fast['verify_scheduled.py'].total_runtime_s (its log's 'total runtime', one decimal as logged)")
    add("VerFastWorkersWords", words(int(same([str(_fast[s]["workers"]) for s in ("verify_core.py", "verify_scheduled.py")],
                                              "worker pool of the two fast runs"))),
        "verification_env.json: fast[*].workers (the default pool), in words", math_mode=False)

    # Step counts of the two time legs on the grid of the American scheduled-jump runs (scheduled.S3.grid),
    # from the solver itself (IMEXCNABSolver.legs; nothing is solved): announcement at T/2 and at the first
    # in-life placement of Panel C (scheduled.S4.placement).
    _g = get("scheduled.S3.grid")


    def _legs(jump) -> list[int]:
        s = IMEXCNABSolver(VS.BASE, Option(K_STRIKE, VS.T_BASE, "put"), Grid(_g["M"], _g["N"]), american=True,
                           announcement=jump)
        return [n for n, _ in s.legs]


    _mid = _legs(VS.JUMP_SYM)
    _early = _legs(ScheduledJump(pl[inn[0]]["tE_days"] / 252.0, VS.JUMP_SYM.p, VS.JUMP_SYM.eta1, VS.JUMP_SYM.eta2))
    require(len(_mid) == 2 and len(_early) == 2, "the solver did not build two legs")
    require(sum(_mid) == _g["N"] and sum(_early) == _g["N"], "the two legs do not add up to N on this grid")
    add("VerLegNt", fix(_g["N"], 0), "scheduled.S3.grid.N")
    add("VerLegHalfA", fix(_mid[0], 0), "IMEXCNABSolver.legs[0] at t_E = T/2 on scheduled.S3.grid (verify_scheduled.JUMP_SYM)")
    add("VerLegHalfB", fix(_mid[1], 0), "IMEXCNABSolver.legs[1] at t_E = T/2 on scheduled.S3.grid")
    add("VerLegEarlyA", fix(_early[0], 0),
        f"IMEXCNABSolver.legs[0] at t_E = scheduled.S4.placement[{inn[0]}].tE_days on scheduled.S3.grid")
    add("VerLegEarlyB", fix(_early[1], 0),
        f"IMEXCNABSolver.legs[1] at t_E = scheduled.S4.placement[{inn[0]}].tE_days on scheduled.S3.grid")

    # ----------------------------------------------------------------------------- write
    lines = [
        "% Written by code/scripts/verif_macros.py -- do not edit by hand.",
        "% Verification numbers quoted in the running text of Section 5, Appendix B, the abstract and the",
        "% conclusion.  Sources: output/verification.json (paths core.* and scheduled.*),",
        "% output/verification_log.txt, output/verification_env.json and the figure data of",
        "% output/verification_scheduled.json; parameter constants and the solver's time legs from the code.",
        "% Numeric macros use \\ensuremath and work in text and math mode.",
    ]
    width = max(len(f"\\newcommand{{\\{n}}}{{{b}}}") for n, b, _ in ENTRIES if n)
    for name, body, src in ENTRIES:
        if name is None:
            lines.append(f"% --- {src}")
        else:
            defn = f"\\newcommand{{\\{name}}}{{{body}}}"
            lines.append(f"{defn:<{width}}  % {src}")
    target = TAB / "verif_macros.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"verif_macros.py: wrote {target.relative_to(ROOT)} with {len(_SEEN)} macros")


if __name__ == "__main__":
    main()
