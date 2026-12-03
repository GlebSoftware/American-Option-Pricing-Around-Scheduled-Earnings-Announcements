#!/usr/bin/env python
r"""build_all.py -- rerun the whole chain of the paper, from the frozen raw data to the compiled PDF.

Every table, figure and number of the paper is written by one of the scripts in code/scripts/.  This script runs
them in dependency order (verification, data, sample, estimation, the frozen main-study pricing, the recent study,
the analysis, the post-freeze American calibration, the text macros, LaTeX), records what each stage read and
wrote, and can check that a re-run reproduces the files on disk.

Stages (``--list`` prints them with their status)
  raw        downloads: data_rates.py, data_earnings.py, data_ohlcv_subset.py, data_recent.py.  Run only with
             --refresh-raw.  Without it nothing is downloaded: every stage runs with network access blocked (a
             guard installed in each Python process the build starts) and reads the frozen files in data/raw/
             (the DoltHub responses are also cached under data/raw/cache/ and data/raw/recent_api_cache/).
  verify     pytest, verify_core.py, verify_scheduled.py, verif_env.py, verif_macros.py
  data       the derived data: rates (rates_daily.parquet from the frozen raw files, by data_rates.build_daily),
             data_coverage.py, data_parity_spot.py, data_ohlcv_subset.py --compare-only, data_tables.py,
             data_recent.py --summary, recent_history.py
  sample     sample_events.py, sample_quotes.py, data_sample_tables.py
  estimate   estimate_mc.py (Monte Carlo, about 1-1.5 h; re-invoked until complete), estimate_mc.py --tables-only,
             estimate_firms.py
  price      results_price.py --split dev, --checks, --fd-check, --split holdout (refused by results_price.py itself
             if a pricing file changed after the freeze in output/spec_freeze.json without an amendment), --assemble;
             results_inputs.py --verify.  Chunks are cached under data/derived/_results_chunks/ by the hash of the
             pricing code only, so before any pricing stage this script compares the pricing inputs with the latest
             input-hash record of spec_freeze.json and stops if they differ (--reprice moves the stale chunks aside).
  recent     recent_price.py (re-running it rewrites the time stamp of output/exante_hash.txt; the table hash is
             reported before and after)
  analysis   results_analysis.py, results_text_macros.py, estimate_text.py
  american   results_amcal.py --stage price, --stage check, --stage analyze (post-freeze, exploratory)
  front      frontmatter_macros.py
  tex        latexmk -pdf into --outdir (default build/)

Options
  --list               the stages, their class (light / heavy / raw), command, rough run time and status against
                       output/build_manifest.json; scripts in code/scripts/ that no stage runs are named
  --only S[,S...]      run only these stages (ids or group names)
  --from S             run from stage S (id or group) to the end
  --workers W          process count passed to the stages that take one (default 4)
  --skip-heavy         skip a heavy stage when its outputs exist and the sha256 of its code, inputs and outputs equal
                       the record of its last run (or adoption) in output/build_manifest.json
  --check              re-run the light stages (with --from: the light ones from that stage on; with --only: exactly
                       the named stages, heavy ones included) one at a time against the files
                       on disk and compare each output with the version on disk: byte-identical, identical except for
                       time stamps (JSON keys of run times and dates, the PDF creation date), numerically identical
                       (parquet with the same values), or different.  Every output is restored afterwards (content
                       and modification time), also after an interruption.  Any other file of tables/, figures/,
                       output/ or data/ that changes during a stage's run fails that stage; it is left as it is
                       (another process may have written it) and, for the first three folders, its version from
                       before the run is kept in build/check_undeclared/.  So a check changes nothing in the paper
                       folder but output/build_log.txt and output/build_manifest.json unless it reports such a file
  --fast               for the stages whose script has a --fast mode (verify_core, verify_scheduled, estimate_mc):
                       run that smoke test in a temporary copy of code/, so no file of the paper is touched, and run
                       the other selected stages normally
  --refresh-raw        run the raw stages first and allow network access
  --reprice            allow pricing after a change of the pricing inputs (moves the stale chunks to
                       data/derived/_results_chunks_superseded/<UTC time>/; record the change with
                       results_price.py --amend and results_inputs.py --record)
  --adopt              record the current files of the selected stages (default: the heavy ones) in the manifest
                       without running them, marked as adopted, so that --skip-heavy can skip them
  --outdir DIR         LaTeX output folder (default build)
  --keep-going         continue after a failed stage (the exit status still reports it)
  --dry-run            print the commands only

Exit status: 0 when every selected stage ran (and, with --check, reproduced its outputs); 1 when a stage failed, a
script or a declared input was missing, the pricing guard refused, or (with --check) a stage wrote a file it does
not declare; 2 when every stage ran but --check found an output that differs from the file on disk.  The last line
of the log block ends with " -- FAILED (stages)" or " -- DIFFERS (stages)" accordingly.

The options database (code/README.md, "Obtaining the options database") is the file kousej.data.OPTIONS_PARQUET:
the environment variable KOUSEJ_OPTIONS_DB, else data/external/options_chain_04_22_2025.parquet, else the same file
next to the paper folder.  The stages that read it are listed with the input "<options database>"; without the file
they stop with a message, and --skip-heavy compares the other inputs only.

Log: output/build_log.txt (appended; one block per stage with the command, exit status, run time and the tail of its
output; local paths are written relative to the paper folder, the home folder as ~).  Record:
output/build_manifest.json (per stage: time, run time, command, sha256 of code, inputs and outputs; the results of
--check runs).

Run from the paper folder (any Python 3 interpreter with the packages of requirements.txt; the stages run under
the same interpreter):
  python code/scripts/build_all.py --list
  python code/scripts/build_all.py --check
  python code/scripts/build_all.py --skip-heavy --workers 4
  python code/scripts/build_all.py                  (everything; several hours)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import difflib
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2]
CODE = PAPER / "code"
SCRIPTS = CODE / "scripts"
PY = sys.executable
MANIFEST = PAPER / "output" / "build_manifest.json"
BUILD_LOG = PAPER / "output" / "build_log.txt"
FREEZE = PAPER / "output" / "spec_freeze.json"
CHUNKS = PAPER / "data" / "derived" / "_results_chunks"
# the options database: one rule, kousej.data.options_db_path(); the stages inherit the resolved path through
# KOUSEJ_OPTIONS_DB (Runner.env)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from kousej.data import OPTIONS_PARQUET as OPTIONS_DB, OPTIONS_DB_ENV  # noqa: E402
OPTIONS_KEY = "<options database>"
README_DB = "code/README.md, section 'Obtaining the options database'"
# stages whose script checks sentences of the text against its outputs (a failure there means: revise the sentence)
STATEMENT_CHECKS = {"verif_macros", "data_sample_tables", "text_macros", "estimate_text", "amcal_analyze",
                    "sample_timing", "recent_postfreeze", "front_macros"}
DEFAULT_WORKERS = 4

K_ALL = ["code/kousej/*.py"]
K_DATA = ["code/kousej/data.py", "code/kousej/plotting.py", "code/scripts/_bootstrap.py"]
VC = ["code/scripts/verify_common.py"]
PRICING_CODE = ["code/scripts/results_price.py", "code/scripts/recent_price.py", "code/scripts/data_recent.py",
                "code/scripts/_bootstrap.py"] + K_ALL
PRICING_INPUTS = ["data/derived/events.parquet", "data/derived/sample_quotes.parquet", "data/derived/atm_iv.parquet",
                  "data/derived/sample_expirations.parquet", "data/raw/dividends.parquet",
                  "data/derived/event_laws.parquet", "output/spec_freeze.json"]
PRICING_OUTPUTS = ["data/derived/results_priced.parquet", "data/derived/results_events.parquet",
                   "output/results_price_summary.json", "output/results_price_log.txt"]
FIG_VERIF = ["figures/fig_convergence.pdf", "figures/fig_boundary.pdf", "figures/fig_gamma.pdf",
             "figures/fig_kernel.pdf", "figures/fig_skew.pdf", "figures/fig_models.pdf"]
RES_TABLES = [f"tables/res_{n}.tex" for n in ("crush", "cuts_all", "cuts_dev", "cuts_holdout", "eep", "errors",
                                               "errors_alt", "mc", "mcs", "post", "predictions", "premium",
                                               "regress", "regress_alt", "tests")]
TEX_INPUTS = ["main.tex", "refs.bib", "sections/*.tex", "tables/*.tex", "figures/*.pdf"]

# JSON keys whose values are run times, dates of writing or run logs: differences there are expected on a re-run
VOLATILE_KEY = re.compile(r"(?i)(runtime|seconds|elapsed|wall|generated|started|finished|_utc$|^utc|stamp|duration|"
                          r"^runs$|^run$|^log$|^lines$|this_run|modified|last_written|^timing$|^time$|^time_|"
                          r"^build_|^apply_|written_at|^date_run$)")
ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?")
RUN_TIME = re.compile(r"(?i)\b(run ?time|runtime)\s*[:=]?\s*[\d.]+\s*(s|sec|seconds|min|minutes)\b")


@dataclass
class Stage:
    id: str
    group: str
    cmd: list                   # arguments after the interpreter; "{W}" -> workers; "@name" -> internal command
    klass: str = "light"        # light | heavy | raw
    minutes: str = "<1"
    code: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    volatile: list = field(default_factory=list)       # outputs (globs) whose content legitimately differs per run
    volatile_keys: str = ""                            # extra JSON key regex (volatile values)
    volatile_lines: str = ""                           # text lines (regex) that report run times
    fast: bool = False          # the script has a --fast smoke-test mode
    tee: str = ""               # a file (paper-relative) to which the stage's console output is appended
    retry_exit: int | None = None   # re-invoke while the script exits with this status (resumable stages)
    note: str = ""


def S(*a, **k) -> Stage:
    return Stage(*a, **k)


STAGES: list[Stage] = [
    # ---------------------------------------------------------------- raw downloads (network; --refresh-raw only)
    S("raw_rates", "raw", ["code/scripts/data_rates.py"], "raw", "1",
      code=["code/scripts/data_rates.py"] + K_DATA,
      outputs=["data/raw/us_treasury.parquet", "data/raw/us_treasury_requests.jsonl", "data/raw/fred_DGS1MO.csv",
               "data/raw/fred_VIXCLS.csv", "data/raw/MANIFEST.json", "data/derived/rates_daily.parquet",
               "output/rates_summary.json"],
      note="DoltHub rates.us_treasury and FRED DGS1MO/VIXCLS (cached responses are re-used)"),
    S("raw_earnings", "raw", ["code/scripts/data_earnings.py"], "raw", "15",
      code=["code/scripts/data_earnings.py"] + K_DATA, inputs=[OPTIONS_KEY],
      outputs=["data/raw/earnings_calendar.parquet", "data/raw/symbol_master.parquet", "data/raw/dividends.parquet",
               "data/raw/splits.parquet", "data/raw/*_requests.jsonl", "data/raw/MANIFEST.json"],
      note="DoltHub earnings calendar, symbol table, dividends, splits"),
    S("raw_ohlcv", "raw", ["code/scripts/data_ohlcv_subset.py", "--max-minutes", "120"], "raw", "30",
      code=["code/scripts/data_ohlcv_subset.py"] + K_DATA, inputs=[OPTIONS_KEY],
      outputs=["data/raw/ohlcv_subset.parquet", "data/raw/ohlcv_subset_requests.jsonl", "output/ohlcv_symbols.json",
               "data/raw/MANIFEST.json"],
      note="DoltHub stocks.ohlcv closes of the 60 most-quoted symbols, one request per trading day"),
    S("raw_recent", "raw", ["code/scripts/data_recent.py"], "raw", "90",
      code=["code/scripts/data_recent.py"],
      outputs=["data/raw/recent_*", "data/raw/MANIFEST_recent.json", "output/recent_api_calls.jsonl"],
      note="live DoltHub option_chain, volatility_history, rates and calendar for the recent study"),
    # ---------------------------------------------------------------- verification
    S("tests", "verify", ["-m", "pytest", "code/tests", "-q", "-p", "no:cacheprovider"], "light", "1",
      code=["code/tests/*.py"] + K_ALL, note="the package tests"),
    S("verify_core", "verify", ["code/scripts/verify_core.py", "--workers", "{W}"], "light", "10-30",
      code=["code/scripts/verify_core.py"] + VC + K_ALL, inputs=["output/verification_scheduled.json"],
      outputs=[f"tables/verif_{n}.tex" for n in ("bs", "cos", "american", "highvol", "sign", "timing", "temporal",
                                                  "calls")] + FIG_VERIF
      + ["output/verification_core.json", "output/verification.json", "output/verification_core_log.txt",
         "output/verification_log.txt"],
      volatile=["tables/verif_timing.tex", "output/verification_core_log.txt", "output/verification_log.txt"],
      fast=True, note="tables 1-4 of Section 5 and the timing table (wall-clock timings differ per run)"),
    S("verify_scheduled", "verify", ["code/scripts/verify_scheduled.py", "--workers", "{W}"], "light", "4-15",
      code=["code/scripts/verify_scheduled.py"] + VC + K_ALL, inputs=["output/verification_core.json"],
      outputs=["tables/verif_sej.tex", "tables/verif_sej_american.tex", "tables/verif_sej_models.tex",
               "tables/verif_ls.tex", "tables/verif_temporal.tex", "tables/verif_calls.tex"] + FIG_VERIF
      + ["output/verification_scheduled.json", "output/verification.json", "output/verification_scheduled_log.txt",
         "output/verification_log.txt"],
      volatile=["output/verification_scheduled_log.txt", "output/verification_log.txt"], fast=True),
    S("verif_env", "verify", ["code/scripts/verif_env.py"], "heavy", "2",
      code=["code/scripts/verif_env.py", "code/scripts/verify_core.py", "code/scripts/verify_scheduled.py"] + VC + K_ALL,
      outputs=["output/verification_env.json"], volatile=["output/verification_env.json"],
      note="machine, package versions and measured --fast run times (differ per run; the --fast scripts use their "
           "default pool of up to 6 processes); not part of --check"),
    # ---------------------------------------------------------------- data (raw -> derived)
    S("rates", "data", ["@rates_offline"], "light", "<1",
      code=["code/scripts/data_rates.py", "code/scripts/build_all.py"] + K_DATA,
      inputs=["data/raw/us_treasury.parquet", "data/raw/fred_DGS1MO.csv", "data/raw/fred_VIXCLS.csv"],
      outputs=["data/derived/rates_daily.parquet", "output/rates_summary.json"],
      note="data_rates.build_daily on the frozen raw files (no download)"),
    S("coverage", "data", ["code/scripts/data_coverage.py"], "heavy", "5",
      code=["code/scripts/data_coverage.py"] + K_DATA, inputs=[OPTIONS_KEY],
      outputs=["data/derived/snapshots.parquet", "data/derived/coverage.parquet", "data/derived/expirations.parquet",
               "output/coverage_stats.json", "output/coverage_runtime.json"],
      volatile=["output/coverage_runtime.json"], note="scans the whole options database"),
    S("parity", "data", ["code/scripts/data_parity_spot.py", "--workers", "{W}"], "heavy", "8",
      code=["code/scripts/data_parity_spot.py"] + K_DATA,
      inputs=[OPTIONS_KEY, "data/derived/snapshots.parquet", "data/derived/rates_daily.parquet"],
      outputs=["data/derived/parity_spot.parquet", "data/derived/atm_iv.parquet", "output/parity_runtime.json"],
      volatile_keys=r"^(workers|sum_worker_seconds|mean_read_seconds_per_date|mean_total_seconds_per_date)$"),
    S("ohlcv_compare", "data", ["code/scripts/data_ohlcv_subset.py", "--compare-only"], "light", "<1",
      code=["code/scripts/data_ohlcv_subset.py"] + K_DATA,
      inputs=["data/raw/ohlcv_subset.parquet", "data/derived/parity_spot.parquet", "data/derived/snapshots.parquet"],
      outputs=["data/derived/parity_vs_close.parquet", "tables/data_parity_check.tex", "output/parity_check.json"]),
    S("data_tables", "data", ["code/scripts/data_tables.py"], "light", "1",
      code=["code/scripts/data_tables.py"] + K_DATA,
      inputs=[                                 # the options database, when present, is a cross-check only
              "output/coverage_stats.json", "output/parity_runtime.json", "output/parity_check.json",
              "output/rates_summary.json", "data/derived/snapshots.parquet", "data/derived/coverage.parquet",
              "data/derived/parity_vs_close.parquet", "data/raw/earnings_calendar.parquet",
              "data/raw/symbol_master.parquet", "data/raw/MANIFEST.json"],
      outputs=["tables/data_coverage.tex", "figures/fig_coverage.pdf", "figures/fig_parity.pdf",
               "output/data_summary.json", "output/data_notes.md", "output/symbol_transitions_candidates.json"],
      note="the candidate list of symbol_transitions_candidates.json comes in database order (may vary per run)"),
    S("recent_summary", "data", ["code/scripts/data_recent.py", "--summary"], "light", "<1",
      code=["code/scripts/data_recent.py"],
      inputs=["data/raw/recent_universe.csv", "data/raw/recent_earnings_calendar.csv", "data/raw/recent_chains.parquet",
              "data/raw/recent_events_index.csv", "data/raw/recent_volhist.parquet", "data/raw/recent_rates.parquet",
              "data/raw/recent_ohlcv.parquet", "data/raw/recent_upcoming_chains.parquet",
              "data/raw/recent_upcoming_events.csv", "data/raw/recent_upcoming_calendar.csv"],
      outputs=["data/derived/recent_events.parquet", "tables/recent_universe.tex", "figures/fig_recent_moves.pdf",
               "output/recent_data_summary.json", "output/recent_data_notes.md", "output/recent_run.log"],
      volatile=["output/recent_run.log"], note="local summary of the recent-study downloads (no network)"),
    S("recent_history", "data", ["code/scripts/recent_history.py"], "light", "<1",
      code=["code/scripts/recent_history.py", "code/kousej/data.py"],
      inputs=["data/raw/recent_universe.csv", "data/raw/earnings_calendar.parquet", "data/derived/parity_spot.parquet",
              "data/derived/snapshots.parquet", "data/raw/splits.parquet"],
      outputs=["data/derived/recent_history_moves.parquet", "output/recent_history_summary.json"]),
    # ---------------------------------------------------------------- sample
    S("sample_events", "sample", ["code/scripts/sample_events.py"], "light", "5",
      code=["code/scripts/sample_events.py"] + K_DATA,
      inputs=["data/raw/earnings_calendar.parquet", "data/derived/snapshots.parquet",   # database: cached reads
              "data/derived/coverage.parquet", "data/derived/parity_spot.parquet", "data/derived/atm_iv.parquet",
              "data/derived/rates_daily.parquet", "data/raw/dividends.parquet", "data/raw/splits.parquet",
              "data/derived/cache_sample_events/*.parquet"],
      outputs=["data/derived/events.parquet", "data/derived/sample_expirations.parquet",
               "data/derived/sample_calendar_clean.parquet", "data/derived/spot_screen.parquet",
               "output/sample_events_summary.json"]),
    S("sample_quotes", "sample", ["code/scripts/sample_quotes.py", "--max-minutes", "120"], "light", "10",
      code=["code/scripts/sample_quotes.py"] + K_ALL + ["code/scripts/_bootstrap.py"],
      inputs=["data/derived/events.parquet", "data/derived/sample_expirations.parquet",   # database: cached reads
              "data/derived/snapshots.parquet", "data/derived/sample_calendar_clean.parquet",
              "data/derived/parity_spot.parquet", "data/derived/spot_screen.parquet", "data/raw/ohlcv_subset.parquet",
              "data/raw/splits.parquet", "data/derived/cache_sample_quotes/*.parquet"],
      outputs=["data/derived/sample_quotes.parquet", "data/derived/sample_weekly.parquet", "tables/sample_funnel.tex",
               "tables/sample_summary.tex", "tables/sample_macros.tex", "figures/fig_sample.pdf",
               "output/sample_summary.json", "output/sample_notes.md"],
      volatile_lines=r"^\* Runtime \d",
      note="the database reads (quote pull per year, settlement half-spreads, re-derivation chains) are cached in "
           "data/derived/cache_sample_quotes/; the options database is read only where a cache is missing"),
    S("data_sample_tables", "sample", ["code/scripts/data_sample_tables.py"], "light", "<1",
      code=["code/scripts/data_sample_tables.py"] + K_DATA,
      inputs=["output/data_summary.json", "output/coverage_stats.json", "output/rates_summary.json",
              "output/sample_events_summary.json", "output/sample_summary.json", "output/recent_data_summary.json",
              "data/raw/recent_universe.csv", "data/raw/recent_upcoming_events.csv", "data/raw/MANIFEST.json",
              "data/raw/MANIFEST_recent.json", "data/derived/snapshots.parquet", "data/derived/coverage.parquet",
              "data/derived/sample_calendar_clean.parquet", "data/derived/events.parquet",
              "data/derived/sample_quotes.parquet", "data/derived/parity_spot.parquet",
              "data/derived/parity_vs_close.parquet", "data/derived/spot_screen.parquet"],
      outputs=["tables/data_macros.tex"] + [f"tables/data_{n}.tex" for n in ("snapshots", "events", "renames",
                                                                          "parity_rule", "filters", "terciles",
                                                                          "inputs")]
      + ["output/data_sample_tables.json"]),
    # ---------------------------------------------------------------- estimation
    S("estimate_mc", "estimate", ["code/scripts/estimate_mc.py", "--workers", "{W}", "--max-minutes", "55"], "heavy",
      "60-100", code=["code/scripts/estimate_mc.py"] + VC + K_ALL,
      outputs=["tables/est_threshold.tex", "tables/est_mle.tex", "tables/est_delaw.tex", "tables/est_twoexp.tex",
               "figures/fig_est_threshold.pdf", "figures/fig_est_delaw.pdf", "output/estimation_mc.json",
               "output/estimation_mc_log.txt"],
      volatile=["output/estimation_mc_log.txt"], fast=True, retry_exit=3,
      note="resumable (output/estimation_mc_chunks/); re-invoked until complete"),
    S("estimate_mc_tables", "estimate", ["code/scripts/estimate_mc.py", "--tables-only"], "light", "<1",
      code=["code/scripts/estimate_mc.py"] + VC + K_ALL, inputs=["output/estimation_mc.json"],
      outputs=["tables/est_threshold.tex", "tables/est_mle.tex", "tables/est_delaw.tex", "tables/est_twoexp.tex",
               "figures/fig_est_threshold.pdf", "figures/fig_est_delaw.pdf", "output/estimation_mc.json"]),
    S("estimate_firms", "estimate", ["code/scripts/estimate_firms.py"], "light", "5-15",
      code=["code/scripts/estimate_firms.py", "code/scripts/estimate_mc.py"] + VC + K_ALL,
      inputs=["data/derived/events.parquet", "output/estimation_mc.json", "data/derived/atm_iv.parquet"],
      outputs=["data/derived/firm_laws.parquet", "data/derived/event_laws.parquet", "data/derived/premium_events.parquet",
               "tables/est_moves.tex", "tables/est_firms.tex", "tables/est_predictive.tex", "tables/est_premium.tex",
               "tables/est_premium_ts.tex", "tables/est_macros.tex",
               "figures/fig_est_moves.pdf", "figures/fig_est_premium.pdf", "output/estimation_firms.json",
               "output/estimation_firms_log.txt"],
      volatile=["output/estimation_firms_log.txt"]),
    # ---------------------------------------------------------------- main-study pricing (frozen specification)
    S("price_dev", "price", ["code/scripts/results_price.py", "--split", "dev", "--workers", "{W}"], "heavy", "8",
      code=PRICING_CODE, inputs=PRICING_INPUTS, outputs=PRICING_OUTPUTS, volatile=["output/results_price_log.txt"],
      note="development sample; chunks cached under the hash of the pricing code"),
    S("price_checks", "price", ["code/scripts/results_price.py", "--checks"], "light", "1",
      code=PRICING_CODE, inputs=PRICING_INPUTS + ["data/derived/results_priced.parquet",
                                                  "data/derived/results_events.parquet"],
      outputs=["output/results_price_checks.json", "output/results_price_log.txt"],
      volatile=["output/results_price_log.txt"], note="development-sample checks of the pricer"),
    S("price_fd_check", "price", ["code/scripts/results_price.py", "--fd-check", "--workers", "{W}"], "heavy", "10",
      code=PRICING_CODE, inputs=PRICING_INPUTS,
      outputs=["output/results_price_checks.json", "output/results_price_log.txt"],
      volatile=["output/results_price_log.txt"], note="the FD grid study (development quotes)"),
    S("price_holdout", "price", ["code/scripts/results_price.py", "--split", "holdout", "--workers", "{W}"], "heavy",
      "25", code=PRICING_CODE, inputs=PRICING_INPUTS, outputs=PRICING_OUTPUTS,
      volatile=["output/results_price_log.txt"],
      note="results_price.py refuses if a pricing file changed after the freeze without an amendment"),
    S("price_assemble", "price", ["code/scripts/results_price.py", "--assemble"], "light", "1",
      code=PRICING_CODE, inputs=PRICING_INPUTS + ["data/derived/_results_chunks/*.parquet"], outputs=PRICING_OUTPUTS,
      volatile=["output/results_price_log.txt"],
      volatile_keys=r"^amendments$",   # the summary counts the amendments of spec_freeze.json at its writing time
      note="re-assembles both splits from the chunks priced under the current spec hash (prices nothing)"),
    S("inputs_verify", "price", ["code/scripts/results_inputs.py", "--verify"], "light", "<1",
      code=["code/scripts/results_inputs.py"] + PRICING_CODE,
      inputs=PRICING_INPUTS + ["data/derived/results_priced.parquet", "data/derived/results_events.parquet",
                               "data/derived/sample_weekly.parquet", "output/estimation_firms.json",
                               "output/results_price_checks.json"],
      note="the inputs against the latest input-hash record of spec_freeze.json (read only)"),
    S("verif_macros", "verify", ["code/scripts/verif_macros.py"], "light", "<1",
      code=["code/scripts/verif_macros.py", "code/scripts/verify_core.py", "code/scripts/verify_scheduled.py"] + VC
      + K_ALL,
      inputs=["output/verification.json", "output/verification_log.txt", "output/verification_core.json",
              "output/verification_scheduled.json", "output/verification_env.json",
              "output/results_price_checks.json", "output/spec_freeze.json", "output/results_price_log.txt",
              "data/derived/results_priced.parquet"],
      outputs=["tables/verif_macros.tex"],
      note="after the pricing stages: Section 5.6 quotes the FD grid study of results_price.py --fd-check"),
    # ---------------------------------------------------------------- recent study
    S("recent_price", "recent", ["code/scripts/recent_price.py", "--workers", "{W}"], "heavy", "4",
      code=["code/scripts/recent_price.py", "code/scripts/data_recent.py"] + K_ALL,
      inputs=["data/raw/earnings_calendar.parquet", "data/derived/parity_spot.parquet", "data/derived/atm_iv.parquet",
              "data/derived/recent_events.parquet", "data/raw/recent_chains.parquet", "data/raw/recent_volhist.parquet",
              "data/raw/recent_rates.parquet", "data/raw/fred_VIXCLS.csv", "data/raw/recent_upcoming_chains.parquet",
              "data/raw/recent_upcoming_events.csv", "data/derived/recent_history_moves.parquet"],
      outputs=["data/derived/recent_priced.parquet", "data/derived/exante_forecasts.parquet",
               "tables/recent_errors.tex", "tables/recent_mc.tex", "tables/recent_byname.tex",
               "tables/recent_predictions.tex", "tables/exante_forecasts.tex", "tables/recent_macros.tex",
               "figures/fig_recent_showcase.pdf", "figures/fig_recent_errors.pdf", "output/recent_results.json",
               "output/exante_hash.txt", "output/recent_price_log.txt"],
      volatile=["output/exante_hash.txt", "tables/recent_macros.tex", "output/recent_price_log.txt"],
      tee="output/recent_price_log.txt",
      note="a re-run rewrites the 'written at' stamp of the ex-ante table (exante_hash.txt, \\RecExStamp) and appends its "
           "console output to output/recent_price_log.txt, whose 'exante' records exante_stamp.py reads"),
    S("recent_postfreeze", "recent", ["code/scripts/recent_postfreeze.py"], "light", "4",
      code=["code/scripts/recent_postfreeze.py", "code/scripts/recent_price.py", "code/scripts/data_recent.py"] + K_ALL,
      inputs=["data/derived/recent_priced.parquet", "output/recent_results.json", "data/derived/recent_events.parquet",
              "data/raw/recent_chains.parquet", "data/raw/recent_volhist.parquet", "data/raw/recent_rates.parquet",
              "data/raw/fred_VIXCLS.csv", "data/raw/recent_upcoming_events.csv", "data/raw/earnings_calendar.parquet",
              "data/derived/parity_spot.parquet", "data/derived/atm_iv.parquet"],
      outputs=["tables/recent_postfreeze_macros.tex", "tables/recent_ivlong_split.tex", "output/recent_postfreeze.json"],
      note="post-freeze, not pre-registered: the recent study split by chain length, firm-cluster intervals, the "
           "premium as a variance ratio"),
    S("exante_stamp", "recent", ["code/scripts/exante_stamp.py"], "light", "<1",
      code=["code/scripts/exante_stamp.py"],
      inputs=["tables/exante_forecasts.tex", "output/exante_hash.txt", "output/recent_price_log.txt",
              "output/recent_results.json", "data/raw/recent_upcoming_events.csv"],
      outputs=["tables/exante_stamp_macros.tex", "output/exante_stamp.json"],
      note="the time the current ex-ante table was first written (from every recorded run of recent_price.py)"),
    # ---------------------------------------------------------------- analysis
    S("analysis", "analysis", ["code/scripts/results_analysis.py"], "light", "2",
      code=["code/scripts/results_analysis.py", "code/scripts/results_inputs.py"] + PRICING_CODE,
      inputs=["data/derived/results_priced.parquet", "data/derived/results_events.parquet",
              "data/derived/events.parquet", "data/derived/sample_weekly.parquet", "output/estimation_firms.json",
              "data/derived/premium_events.parquet", "output/results_price_checks.json", "output/spec_freeze.json",
              "output/preregistration.md"],
      outputs=RES_TABLES + ["tables/results_macros.tex", "figures/fig_res_mc_cuts.pdf", "figures/fig_res_moneyness.pdf",
                            "figures/fig_res_premium.pdf", "figures/fig_res_showcase.pdf",
                            "output/results_summary.json", "output/results_notes.md",
                            "output/results_analysis_log.txt", "data/derived/results_event_metrics.parquet"],
      volatile=["output/results_analysis_log.txt"]),
    S("sample_timing", "analysis", ["code/scripts/sample_timing.py"], "light", "<1",
      code=["code/scripts/sample_timing.py", "code/scripts/results_analysis.py"] + PRICING_CODE,
      inputs=["data/derived/results_priced.parquet", "data/derived/results_events.parquet",
              "data/derived/events.parquet", "output/results_summary.json"],
      outputs=["tables/sample_timing_macros.tex", "output/sample_timing.json"],
      note="post-freeze, not pre-registered: the announcements without a timing flag; statement checks"),
    S("text_macros", "analysis", ["code/scripts/results_text_macros.py"], "light", "<1",
      code=["code/scripts/results_text_macros.py"],
      inputs=["output/results_summary.json", "output/spec_freeze.json", "output/preregistration.md",
              "tables/recent_macros.tex", "output/recent_price_log.txt", "tables/data_macros.tex",
              "tables/est_macros.tex", "output/results_analysis_log.txt", "data/derived/events.parquet",
              "data/derived/results_priced.parquet"],
      outputs=["tables/results_text_macros.tex", "output/results_text_macros.json"]),
    S("estimate_text", "analysis", ["code/scripts/estimate_text.py"], "light", "<1",
      code=["code/scripts/estimate_text.py"] + K_ALL,
      inputs=["data/derived/events.parquet", "data/derived/results_events.parquet", "output/results_price_summary.json",
              "output/estimation_mc.json", "output/estimation_firms.json", "sections/notation.tex", "main.tex"],
      outputs=["tables/est_text_macros.tex", "output/estimation_text.json", "output/estimation_text_log.txt"],
      volatile=["output/estimation_text_log.txt"]),
    # ---------------------------------------------------------------- post-freeze American calibration
    S("amcal_price", "american", ["code/scripts/results_amcal.py", "--stage", "price", "--workers", "{W}"], "heavy",
      "12", code=["code/scripts/results_amcal.py", "code/scripts/results_analysis.py"] + PRICING_CODE,
      inputs=["data/derived/results_priced.parquet", "data/derived/results_events.parquet", "output/spec_freeze.json"],
      outputs=["data/derived/results_amcal.parquet", "output/results_amcal.json"],
      volatile=["output/results_amcal.json"],   # rewritten by amcal_analyze, a light stage, in every build
      note="not pre-registered; changes no frozen price or verdict"),
    S("amcal_check", "american", ["code/scripts/results_amcal.py", "--stage", "check", "--workers", "{W}"], "heavy",
      "5", code=["code/scripts/results_amcal.py", "code/scripts/results_analysis.py"] + PRICING_CODE,
      inputs=["data/derived/results_priced.parquet", "data/derived/results_events.parquet",
              "data/derived/results_amcal.parquet", "output/results_summary.json", "output/spec_freeze.json"],
      outputs=["tables/res_amcal.tex", "tables/amcal_macros.tex", "output/results_amcal.json"],
      volatile=["output/results_amcal.json"],   # rewritten by amcal_analyze, a light stage, in every build
      volatile_keys=r"^existing_checked$",   # macro names of the other macro files (clash check)
      note="finer FD grids on a few events, then the analysis"),
    S("amcal_analyze", "american", ["code/scripts/results_amcal.py", "--stage", "analyze"], "light", "1",
      code=["code/scripts/results_amcal.py", "code/scripts/results_analysis.py"] + PRICING_CODE,
      inputs=["data/derived/results_priced.parquet", "data/derived/results_events.parquet",
              "data/derived/results_amcal.parquet", "data/derived/sample_weekly.parquet",
              "output/results_summary.json", "output/spec_freeze.json"],
      outputs=["tables/res_amcal.tex", "tables/amcal_macros.tex", "output/results_amcal.json"],
      volatile_keys=r"^existing_checked$",   # macro names of the other macro files (clash check)
      note="the statistics, table and macros (keeps the stored finer-grid checks)"),
    # ---------------------------------------------------------------- front matter, LaTeX
    S("front_macros", "front", ["code/scripts/frontmatter_macros.py"], "light", "<1",
      code=["code/scripts/frontmatter_macros.py"],
      inputs=["output/results_summary.json", "output/sample_summary.json", "output/estimation_text.json",
              "output/spec_freeze.json", "tables/verif_macros.tex", "tables/est_macros.tex", "tables/est_text_macros.tex", "tables/data_macros.tex",
              "tables/recent_macros.tex", "tables/amcal_macros.tex"],
      outputs=["tables/front_macros.tex", "output/front_macros.json"]),
    S("latex", "tex", ["@latex"], "light", "1", inputs=TEX_INPUTS, note="latexmk -pdf into --outdir"),
]
BY_ID = {s.id: s for s in STAGES}
GROUPS = list(dict.fromkeys(s.group for s in STAGES))
NOT_STAGES = {"_bootstrap.py", "verify_common.py", "build_all.py"}   # modules, not steps


# ==================================================================================================== utilities
def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PAPER).as_posix()
    except ValueError:
        return p.as_posix()


def expand(patterns) -> list[Path]:
    """Paths of a stage's list: globs relative to the paper folder; OPTIONS_KEY is the options database."""
    out: list[Path] = []
    for pat in patterns:
        if pat == OPTIONS_KEY:
            out.append(OPTIONS_DB)
        elif any(ch in pat for ch in "*?["):
            out.extend(sorted(p for p in PAPER.glob(pat) if p.is_file() and "__pycache__" not in p.parts))
        else:
            out.append(PAPER / pat)
    return list(dict.fromkeys(out))


_HASH: dict = {}


def sha256(p: Path) -> str | None:
    if not p.exists():
        return None
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _HASH:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
        _HASH[key] = h.hexdigest()
    return _HASH[key]


def key_of(p: Path) -> str:
    return OPTIONS_KEY if p == OPTIONS_DB else rel(p)


def hashes(patterns) -> dict:
    return {key_of(p): sha256(p) for p in expand(patterns)}


def is_volatile(stage: Stage, path_rel: str) -> bool:
    return any(fnmatch.fnmatch(path_rel, pat) for pat in stage.volatile)


def _path_masks() -> list[tuple[str, str]]:
    """(local folder, placeholder) pairs, longest first, so that the log shows no local absolute path: the paper
    folder becomes '.', the system temporary folder <TEMP>, the package folders <site-packages>, the interpreter's
    folder <python>, the home folder ~."""
    import site
    import sysconfig

    pairs: list[tuple[str, str]] = [(str(PAPER), "."), (tempfile.gettempdir(), "<TEMP>"),
                                    (sys.base_prefix, "<python>"), (sys.prefix, "<python>")]
    for key in ("purelib", "platlib"):
        pairs.append((sysconfig.get_paths().get(key, ""), "<site-packages>"))
    try:
        pairs += [(p, "<site-packages>") for p in site.getsitepackages()] + [(site.getusersitepackages(),
                                                                            "<site-packages>")]
    except Exception:  # noqa: BLE001  (virtual environments without these functions)
        pass
    pairs.append((str(Path.home()), "~"))
    out: dict[str, str] = {}
    for p, tag in pairs:
        if not p or len(p) < 4:
            continue
        for q in {p, os.path.realpath(p)}:
            for form in {q, q.replace("\\", "/")}:
                out.setdefault(form, tag)
    return sorted(out.items(), key=lambda kv: len(kv[0]), reverse=True)


_MASKS: list | None = None


def mask_paths(text: str) -> str:
    """``text`` with the local folders of ``_path_masks`` replaced by their placeholders (case-insensitive)."""
    global _MASKS
    if _MASKS is None:
        _MASKS = [(re.compile(re.escape(p), re.IGNORECASE), tag) for p, tag in _path_masks()]
    for rx, tag in _MASKS:
        text = rx.sub(lambda _m, t=tag: t, text)
    return text


class Log:
    def __init__(self, to_file: bool = True) -> None:
        self.f = None
        if to_file:
            BUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(BUILD_LOG, "a", encoding="utf-8")

    def __call__(self, msg: str = "", echo: bool = True) -> None:
        if self.f is not None:
            self.f.write(mask_paths(msg) + "\n")
            self.f.flush()
        if echo:
            print(msg, flush=True)

    def close(self) -> None:
        if self.f is not None:
            self.f.close()


def load_manifest() -> dict:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"_about": "Written by code/scripts/build_all.py: per stage, the last run (or adoption) with the sha256 of "
                      "its code, inputs and outputs; the results of --check runs.  Paths are relative to the paper "
                      "folder; '<options database>' is the frozen options parquet.", "stages": {}, "checks": []}


def save_manifest(m: dict) -> None:
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=1, sort_keys=False), encoding="utf-8")
    os.replace(tmp, MANIFEST)


# ==================================================================================================== running
GUARD = r'''# sitecustomize for one run of code/scripts/build_all.py (temporary folder, removed after the run)
import os
if os.environ.get("KOUSEJ_BUILD_OFFLINE") == "1":
    import socket

    def _offline(*args, **kwargs):
        raise OSError("network access is disabled: build_all.py runs offline from the frozen raw files "
                      "(pass --refresh-raw to download)")

    socket.socket.connect = _offline
    socket.socket.connect_ex = _offline
    socket.create_connection = _offline
    socket.getaddrinfo = _offline
'''


class Runner:
    def __init__(self, args, log: Log) -> None:
        self.args = args
        self.log = log
        self.guard_dir = Path(tempfile.mkdtemp(prefix="kousej_build_guard_"))
        (self.guard_dir / "sitecustomize.py").write_text(GUARD, encoding="utf-8")

    def close(self) -> None:
        shutil.rmtree(self.guard_dir, ignore_errors=True)

    def env(self, offline: bool) -> dict:
        e = dict(os.environ)
        e["PYTHONIOENCODING"] = "utf-8"
        e["PYTHONUTF8"] = "1"
        e[OPTIONS_DB_ENV] = str(OPTIONS_DB)      # every stage reads the database this build resolved
        if offline:
            e["KOUSEJ_BUILD_OFFLINE"] = "1"
            e["PYTHONPATH"] = str(self.guard_dir) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
        else:
            e.pop("KOUSEJ_BUILD_OFFLINE", None)
        return e

    def command(self, st: Stage, workers: int) -> list[str]:
        if st.cmd[0] == "@latex":
            return ["latexmk", "-pdf", "-interaction=nonstopmode", f"-outdir={self.args.outdir}", "main.tex"]
        if st.cmd[0].startswith("@"):
            return [PY, str(Path(__file__).resolve()), "--internal", st.cmd[0][1:]]
        return [PY] + [str(workers) if a == "{W}" else a for a in st.cmd]

    def run(self, cmd: list[str], cwd: Path, offline: bool, tail: int = 40,
            tee: Path | None = None) -> tuple[int, list[str], float]:
        t0 = time.time()
        lines: collections.deque = collections.deque(maxlen=400)
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=self.env(offline), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert proc.stdout is not None
        fh = open(tee, "a", encoding="utf-8") if tee else None
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                lines.append(line)
                print("    | " + line, flush=True)
                if fh:
                    fh.write(mask_paths(line) + "\n")
        finally:
            if fh:
                fh.close()
        rc = proc.wait()
        return rc, list(lines), time.time() - t0


# ==================================================================================================== comparison
def _strip_pdf_dates(b: bytes) -> bytes:
    return re.sub(rb"/(CreationDate|ModDate) \(D:[^)]*\)", b"/\\1 ()", b)


def _pdf_pixels_equal(a: Path, b: Path) -> bool | None:
    try:
        import fitz  # PyMuPDF
    except Exception:  # noqa: BLE001
        return None
    da, db = fitz.open(a), fitz.open(b)
    if len(da) != len(db):
        return False
    for pa, pb in zip(da, db):
        xa = pa.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).samples
        xb = pb.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).samples
        if xa != xb:
            return False
    return True


def _json_diff(a, b, path="", out=None, vol=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append((p, "key only in " + ("new" if k in b else "old"), bool(vol(str(k)))))
            else:
                if vol(str(k)):
                    if a[k] != b[k]:
                        out.append((p, "value", True))
                else:
                    _json_diff(a[k], b[k], p, out, vol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"list length {len(a)} -> {len(b)}", False))
        elif a != b and sorted(json.dumps(x, sort_keys=True) for x in a) == sorted(json.dumps(y, sort_keys=True)
                                                                                   for y in b):
            out.append((path, "same elements in another order", "order"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _json_diff(x, y, f"{path}[{i}]", out, vol)
    elif a != b:
        if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
            return out
        out.append((path, f"{str(a)[:60]} -> {str(b)[:60]}", False))
    return out


def _parquet_compare(a: Path, b: Path) -> tuple[str, str]:
    import numpy as np
    import pandas as pd
    A, B = pd.read_parquet(a), pd.read_parquet(b)
    if list(A.columns) != list(B.columns):
        return "differs", f"columns differ: {sorted(set(A.columns) ^ set(B.columns))[:8]}"
    if A.shape != B.shape:
        return "differs", f"shape {A.shape} -> {B.shape}"
    bad = []
    for c in A.columns:
        x, y = A[c], B[c]
        if str(x.dtype) != str(y.dtype):
            bad.append(f"{c}: dtype {x.dtype} -> {y.dtype}")
            continue
        try:
            if pd.api.types.is_float_dtype(x.dtype):
                xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
                if not np.array_equal(xv, yv, equal_nan=True):
                    d = np.nanmax(np.abs(xv - yv)) if np.isfinite(xv - yv).any() else float("nan")
                    bad.append(f"{c}: max |diff| {d:.3g}")
            elif not x.equals(y):
                bad.append(f"{c}: {int((x.astype(str) != y.astype(str)).sum())} cells")
        except Exception as exc:  # noqa: BLE001
            if not x.astype(str).equals(y.astype(str)):
                bad.append(f"{c}: differs ({type(exc).__name__})")
    if bad:
        return "differs", "; ".join(bad[:6]) + (f"; ... ({len(bad)} columns)" if len(bad) > 6 else "")
    return "numerically identical", "same columns, dtypes and values; the bytes differ"


def compare_file(stage: Stage, old: Path | None, new: Path, path_rel: str) -> tuple[str, str]:
    """Verdicts: identical | identical except time stamps | numerically identical | volatile | differs |
    created | removed."""
    if old is None:
        return ("created", "did not exist before the run") if new.exists() else ("absent", "not written")
    if not new.exists():
        return "removed", "existed before the run, missing after it"
    a, b = old.read_bytes(), new.read_bytes()
    if a == b:
        return "identical", ""
    vol = is_volatile(stage, path_rel)
    suffix = new.suffix.lower()
    if suffix == ".pdf":
        if _strip_pdf_dates(a) == _strip_pdf_dates(b):
            return "identical except time stamps", "PDF creation date only"
        eq = _pdf_pixels_equal(old, new)
        if eq:
            return "identical except time stamps", "PDF bytes differ, every page renders identically"
        return ("volatile" if vol else "differs"), "PDF renders differently" if eq is False else "PDF bytes differ"
    if suffix == ".json":
        try:
            ja, jb = json.loads(a.decode("utf-8")), json.loads(b.decode("utf-8"))
        except Exception:  # noqa: BLE001
            ja = jb = None
        if ja is not None:
            extra = re.compile(stage.volatile_keys) if stage.volatile_keys else None
            volf = lambda k: bool(VOLATILE_KEY.search(k) or (extra and extra.search(k)))  # noqa: E731
            d = _json_diff(ja, jb, vol=volf)
            real = [x for x in d if x[2] is False]
            if not real:
                order = sorted({x[0] for x in d if x[2] == "order"})
                keys = sorted({x[0].split("[")[0] for x in d if x[2] is True})[:6]
                if order:
                    return "identical except order", ("lists with the same elements in another order: "
                                                      + ", ".join(order[:4]) + ("; time-stamp keys differ" if keys else ""))
                return "identical except run records", ("keys of run times, dates or run bookkeeping: "
                                                        + ", ".join(keys)) if keys else ""
            msg = "; ".join(f"{p}: {w}" for p, w, _ in real[:5]) + (f"; ... ({len(real)} paths)" if len(real) > 5 else "")
            return ("volatile" if vol else "differs"), msg
    if suffix == ".parquet":
        v, msg = _parquet_compare(old, new)
        return v, msg
    if suffix in (".tex", ".md", ".txt", ".csv", ".log", ".jsonl", ".bib"):
        la = a.decode("utf-8", "replace").splitlines()
        lb = b.decode("utf-8", "replace").splitlines()
        def norm(x: str) -> str:
            return RUN_TIME.sub("<run time>", ISO_TIME.sub("<time>", x))

        if [norm(x) for x in la] == [norm(x) for x in lb]:
            return "identical except time stamps", "lines differ only in date-times of writing and run times"
        if stage.volatile_lines:
            rx = re.compile(stage.volatile_lines)
            if [norm(x) for x in la if not rx.search(x)] == [norm(x) for x in lb if not rx.search(x)]:
                return "identical except time stamps", "only the run-time lines differ"
        diff = [x for x in difflib.unified_diff(la, lb, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("---", "+++")]
        msg = f"{len(diff)} changed lines; first: " + " | ".join(x[:110] for x in diff[:2])
        return ("volatile" if vol else "differs"), msg
    return ("volatile" if vol else "differs"), f"{len(a)} -> {len(b)} bytes"


WATCH_DIRS = ["tables", "figures", "output", "data/derived", "data/raw"]
RESTORE_DIRS = ["tables", "figures", "output"]     # small folders a --check backs up in full before each stage
WATCH_SKIP = {"output/build_log.txt", "output/build_manifest.json", "output/build_manifest.json.tmp"}


# ==================================================================================================== stage actions
def internal(name: str) -> int:
    if name == "rates_offline":
        sys.path.insert(0, str(SCRIPTS))
        import data_rates as dr  # noqa: E402  (its own build_daily, on the frozen raw files)
        import pandas as pd
        kd = dr.kd
        tsy = pd.read_parquet(kd.DATA_RAW / "us_treasury.parquet")
        fred = {sid: kd.read_fred_csv(kd.DATA_RAW / f"fred_{sid}.csv", sid) for sid in ("DGS1MO", "VIXCLS")}
        dr.build_daily(tsy, fred)
        print("rates_daily.parquet and rates_summary.json rebuilt from data/raw/ (no download)")
        return 0
    raise SystemExit(f"unknown internal command {name}")


def latest_input_record() -> dict | None:
    if not FREEZE.exists():
        return None
    fz = json.loads(FREEZE.read_text(encoding="utf-8"))
    recs = [a for a in fz.get("amendments", []) if a.get("kind") == "input_hashes"]
    return recs[-1] if recs else None


def spec_hash12() -> str:
    """The first 12 characters of results_price.spec_hash(), the key of the priced chunks, computed by the pricer's
    own definition (a separate interpreter imports results_price.py), so this script holds no copy of it."""
    code = ("import sys, warnings; sys.path.insert(0, 'code/scripts'); warnings.simplefilter('ignore'); "
            "import results_price as rp; print(rp.spec_hash()[:12])")
    proc = subprocess.run([PY, "-c", code], cwd=str(PAPER), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    h = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    if proc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{12}", h):
        raise RuntimeError("could not compute the spec hash of results_price.py: " + mask_paths(proc.stderr[-400:]))
    return h


def pricing_guard(st: Stage, args, log: Log) -> str | None:
    """Stale-chunk guard: the chunks are keyed by the pricing code only, so pricing after a change of the pricing
    inputs would re-use prices of the old inputs.  Returns an error message, or None when pricing may proceed."""
    rec = latest_input_record()
    if rec is None:
        return None
    changed = [k for k, v in rec["inputs"].items() if v.get("role") == "pricing"
               and sha256(PAPER / k) != v.get("sha256")]
    if not changed:
        return None
    h = spec_hash12()
    chunks = sorted(CHUNKS.glob(f"*_{h}_*.parquet")) if CHUNKS.exists() else []
    if not chunks:
        log(f"  note: pricing inputs changed since the input-hash record of {rec['time_utc']} ({', '.join(changed)}); "
            f"no chunk of spec hash {h} exists, so everything is priced afresh")
        return None
    if not args.reprice:
        return (f"pricing inputs changed since the input-hash record of {rec['time_utc']} ({', '.join(changed)}), "
                f"but {len(chunks)} chunk files of spec hash {h} priced from the old inputs exist in "
                f"data/derived/_results_chunks/.  Record the change (results_price.py --amend, after the re-run "
                f"results_inputs.py --record) and re-run with --reprice, which moves those chunks aside.")
    dest = PAPER / "data" / "derived" / "_results_chunks_superseded" / utc().replace(":", "")
    dest.mkdir(parents=True, exist_ok=True)
    for c in chunks:
        shutil.move(str(c), str(dest / c.name))
    log(f"  --reprice: moved {len(chunks)} stale chunk files to {rel(dest)}")
    return None


def latex_report(outdir: Path) -> dict:
    lg = outdir / "main.log"
    if not lg.exists():
        return {"log": "missing"}
    t = lg.read_text(encoding="latin-1", errors="replace")
    m = re.search(r"Output written on .*?\((\d+) pages", t)
    return dict(pages=int(m.group(1)) if m else None,
                errors=len(re.findall(r"^! ", t, flags=re.M)),
                undefined_references=len(re.findall(r"LaTeX Warning: Reference .* undefined", t)),
                undefined_citations=len(re.findall(r"Citation .* undefined", t)),
                float_too_large=len(re.findall(r"Float too large", t)),
                overfull_hbox=len(re.findall(r"^Overfull \\hbox", t, flags=re.M)))


def record_stage(m: dict, st: Stage, source: str, cmd: str, seconds: float | None, note: str = "") -> None:
    m["stages"][st.id] = dict(source=source, time_utc=utc(), seconds=None if seconds is None else round(seconds, 1),
                              command=cmd, code=hashes(st.code), inputs=hashes(st.inputs),
                              outputs=hashes(st.outputs), note=note)


def up_to_date(m: dict, st: Stage) -> tuple[bool, str]:
    """Is the stage's last record (run or adoption) equal to the current sha256 of its code, inputs and outputs?
    Without the options database its input is not compared (the note says so)."""
    r = m.get("stages", {}).get(st.id)
    if not r:
        return False, "no record"
    if hashes(st.code) != r.get("code"):
        return False, "code changed"
    cur, old = hashes(st.inputs), dict(r.get("inputs", {}))
    note = ""
    if OPTIONS_KEY in cur and not OPTIONS_DB.exists():
        cur.pop(OPTIONS_KEY)
        old.pop(OPTIONS_KEY, None)
        note = "; options database absent, not compared"
    if cur != old:
        ch = [k for k in set(cur) | set(old) if cur.get(k) != old.get(k)]
        return False, "inputs changed: " + ", ".join(sorted(ch)[:4]) + note
    cur = hashes(st.outputs)
    if any(v is None for v in cur.values()):
        return False, "outputs missing"
    ch = [k for k, v in cur.items() if v != r.get("outputs", {}).get(k) and not is_volatile(st, k)]
    if ch:
        return False, "outputs changed since the record: " + ", ".join(sorted(ch)[:4])
    return True, f"{r.get('source')} {r.get('time_utc')}{note}"


PRODUCER = {}   # declared output (relative path) -> id of the stage that writes it
for _s in STAGES:
    for _o in _s.outputs:
        PRODUCER.setdefault(_o, _s.id)


def missing_inputs(st: Stage) -> list[str]:
    """Declared inputs (no globs, not the options database) that do not exist, each with its producer."""
    out = []
    for pat in st.inputs:
        if pat == OPTIONS_KEY or any(ch in pat for ch in "*?["):
            continue
        if not (PAPER / pat).exists():
            src = PRODUCER.get(pat)
            out.append(f"{pat} (written by stage {src}, or shipped in the data archive)" if src
                       else f"{pat} (shipped in the data archive or the repository)")
    return out


def snapshot_files(dirs) -> dict:
    """{relative path: (size, mtime_ns)} of the files under ``dirs`` (the build's own record files excluded)."""
    out = {}
    for d in dirs:
        base = PAPER / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                r = rel(p)
                if r not in WATCH_SKIP and not r.startswith("data/raw/cache/") \
                        and not r.startswith("data/raw/recent_api_cache/"):
                    s = p.stat()
                    out[r] = (s.st_size, s.st_mtime_ns)
    return out


def restore_after_check(st: Stage, backup: Path, before: dict, existed: dict) -> tuple[list[str], str]:
    """Undo a --check run of one stage: put back the declared outputs (content and modification time) and delete the
    ones it created.  A file of RESTORE_DIRS that changed during the run without being declared is left as it is
    (another process may have written it) and its version from before the run is kept in
    build/check_undeclared/<UTC time>/ for a manual restore.  Returns (those files, the folder)."""
    declared = set()
    for p in expand(st.outputs):
        r = rel(p)
        declared.add(r)
        if existed.get(r):
            shutil.copy2(backup / r, p)
        elif p.exists():
            p.unlink()
    after = snapshot_files(RESTORE_DIRS)
    changed = [r for r in sorted(set(after) | {k for k in before if k.split("/")[0] in RESTORE_DIRS})
               if r not in declared and before.get(r) != after.get(r)]
    keep = PAPER / "build" / "check_undeclared" / f"{utc().replace(':', '')}_{st.id}"
    for r in changed:
        src = backup / "_dirs" / r
        if src.exists():
            (keep / r).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, keep / r)
    return changed, (rel(keep) if changed and keep.exists() else "")


# ==================================================================================================== main
def select(args) -> list[Stage]:
    names = [s.id for s in STAGES]

    def resolve(tok: str) -> list[str]:
        if tok in BY_ID:
            return [tok]
        if tok in GROUPS:
            return [s.id for s in STAGES if s.group == tok]
        raise SystemExit(f"unknown stage or group '{tok}'; --list shows them")

    if args.only:
        want = []
        for tok in args.only.split(","):
            want += resolve(tok.strip())
        return [BY_ID[n] for n in names if n in want]
    sel = list(STAGES)
    if args.from_:
        first = resolve(args.from_)[0]
        sel = sel[names.index(first):]
    if not args.refresh_raw:
        sel = [s for s in sel if s.klass != "raw"]
    if args.check:
        sel = [s for s in sel if s.klass == "light"]
    return sel


def verify_files(m: dict) -> int:
    """Compare every input and output file recorded in the manifest (latest record per stage, volatile outputs
    left out) with its sha256.  Prints the counts per folder and the files that differ or are missing.  Exit status
    1 if a file under data/ (the archive) differs; a missing file is reported but not counted (the tiers of the
    data section of code/README.md ship different subsets), and differences elsewhere are informational (the
    light stages rewrite those files in every build)."""
    rec: dict[str, str] = {}
    for sid, r in sorted(m.get("stages", {}).items(), key=lambda kv: kv[1].get("time_utc") or ""):
        st = BY_ID.get(sid)
        for part in ("inputs", "outputs"):
            for k, v in (r.get(part) or {}).items():
                if v and not (part == "outputs" and st is not None and is_volatile(st, k)):
                    rec[k] = v                       # the most recent record of each file wins
    by: dict = collections.defaultdict(lambda: collections.Counter())
    bad, missing = [], []
    for k, v in sorted(rec.items()):
        p = OPTIONS_DB if k == OPTIONS_KEY else PAPER / k
        top = k if k == OPTIONS_KEY else k.split("/")[0] + ("/" + k.split("/")[1] if k.startswith("data/") else "")
        cur = sha256(p)
        if cur is None:
            by[top]["missing"] += 1
            missing.append(k)
        elif cur == v:
            by[top]["identical"] += 1
        else:
            by[top]["different"] += 1
            bad.append(k)
    for top, c in sorted(by.items()):
        print(f"{top:28s} identical {c['identical']:4d}  different {c['different']:3d}  missing {c['missing']:3d}")
    for k in bad:
        print(f"  different: {k}")
    if missing:
        print(f"  missing ({len(missing)}): " + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""))
    print("A file rewritten by a stage after that stage's last record shows as different; --list names the stages "
          "whose files no longer match their record.")
    return 1 if any(k.startswith("data/") for k in bad) else 0


def do_list(m: dict) -> None:
    print(f"{'stage':20s} {'group':9s} {'class':6s} {'min':>7s}  status / command")
    last_check = {}
    for c in m.get("checks", []):
        for sid, res in c.get("stages", {}).items():
            last_check[sid] = f"last --check {c.get('time_utc')}: {res.get('verdict')}"
    for s in STAGES:
        ok, why = up_to_date(m, s) if s.cmd[0] != "@latex" else (False, "always runs")
        status = ("up to date (" + why + ")") if ok else why
        if s.id in last_check and not ok:
            status = last_check[s.id] if why == "no record" else f"{why}; {last_check[s.id]}"
        cmd = " ".join(s.cmd).replace("{W}", "W")
        print(f"{s.id:20s} {s.group:9s} {s.klass:6s} {s.minutes:>7s}  {status}")
        print(f"{'':46s}{cmd}" + (f"   [{s.note}]" if s.note else ""))
    covered = set()
    for s in STAGES:
        for a in s.cmd:
            if a.endswith(".py"):
                covered.add(Path(a).name)
    extra = sorted(p.name for p in SCRIPTS.glob("*.py") if p.name not in covered | NOT_STAGES)
    if extra:
        print("\nscripts in code/scripts/ that no stage runs: " + ", ".join(extra))
    print("\nClasses: light stages run in every build and in --check; heavy stages run in a build unless --skip-heavy "
          "finds them up to date; raw stages download and run only with --refresh-raw.  W = --workers.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--from", dest="from_", default=None)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--skip-heavy", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--refresh-raw", action="store_true")
    ap.add_argument("--reprice", action="store_true")
    ap.add_argument("--adopt", action="store_true")
    ap.add_argument("--outdir", default="build")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-files", action="store_true")
    ap.add_argument("--internal", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.internal:
        return internal(args.internal)
    os.chdir(PAPER)
    m = load_manifest()
    if args.list:
        do_list(m)
        return 0
    if args.verify_files:
        return verify_files(m)
    if args.adopt:
        sel = select(args) if (args.only or args.from_) else [s for s in STAGES if s.klass == "heavy"]
        for s in sel:
            missing = [k for k, v in hashes(s.outputs).items() if v is None]
            outs = ([p for p in expand(s.outputs) if p.exists() and not is_volatile(s, rel(p))]
                    or [p for p in expand(s.outputs) if p.exists()])
            out_mt = min((p.stat().st_mtime for p in outs), default=0)
            newer = [rel(p) for p in expand(s.code) if p.exists() and p.stat().st_mtime > out_mt]
            note = ("adopted: the files on disk, not produced by build_all.py; "
                    + (f"missing outputs {missing}; " if missing else "")
                    + (("code files written after the oldest output: " + ", ".join(newer)) if newer else
                       "every code file is older than every output"))
            record_stage(m, s, "adopted", " ".join(s.cmd), None, note)
            print(f"{s.id}: {note}")
        save_manifest(m)
        return 0

    log = Log(to_file=not args.dry_run)     # --dry-run prints the commands only and writes nothing
    sel = select(args)
    mode = "check" if args.check else ("dry-run" if args.dry_run else "build")
    log("")
    log("=" * 110)
    log(f"build_all.py {mode} started {utc()} | argv: {' '.join(sys.argv[1:]) or '(none)'}")
    log(f"python {platform.python_version()} ({Path(PY).name}); {platform.system()} {platform.release()}; "
        f"workers {args.workers}; network {'allowed (--refresh-raw)' if args.refresh_raw else 'blocked'}; "
        f"stages: {', '.join(s.id for s in sel)}")
    if any(OPTIONS_KEY in s.inputs for s in sel):
        log(f"options database: {OPTIONS_DB}" + ("" if OPTIONS_DB.exists() else
                                                 f" -- NOT FOUND: the stages that read it stop ({README_DB})"))
    runner = Runner(args, log)
    results = {}
    failed_ids: list[str] = []      # stages that failed (exit status != 0, missing script or input, refused)
    differs_ids: list[str] = []     # --check: stages that ran but did not reproduce an output
    stop = False
    t_all = time.time()

    def fail(st_id: str, verdict: str, message: str = "") -> None:
        nonlocal stop
        results[st_id] = dict(results.get(st_id, {}), verdict=verdict)
        failed_ids.append(st_id)
        if message:
            log("  " + message)
        if not args.keep_going:
            stop = True

    try:
        for st in sel:
            if stop:
                break
            cmd = runner.command(st, args.workers)
            shown = " ".join(rel(Path(c)) if c.endswith(".py") else c for c in (cmd[1:] if cmd[0] == PY else cmd))
            script = PAPER / st.cmd[0] if st.cmd[0].endswith(".py") else None
            log(f"\n--- [{st.id}] ({st.group}, {st.klass}) {utc()}  {shown}")
            if script is not None and not script.exists():
                fail(st.id, "script missing", f"script missing: {rel(script)} -- stage not run")
                continue
            if args.dry_run:
                results[st.id] = dict(verdict="dry run")
                continue
            if args.fast and st.fast:
                tmp = Path(tempfile.mkdtemp(prefix="kousej_fast_"))
                try:
                    shutil.copytree(CODE, tmp / "code", ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
                    fcmd = [PY, str(tmp / st.cmd[0]), "--fast", "--workers", str(args.workers)]
                    rc, lines, secs = runner.run(fcmd, tmp, offline=not args.refresh_raw)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
                log(f"  --fast smoke test in a temporary copy of code/ (no paper file touched): exit {rc}, {secs:.0f}s")
                for ln in lines[-15:]:
                    log("    " + ln, echo=False)
                results[st.id] = dict(verdict="fast ok" if rc == 0 else f"fast failed ({rc})", seconds=round(secs, 1))
                if rc != 0:
                    fail(st.id, f"fast failed ({rc})")
                continue
            if args.skip_heavy and st.klass == "heavy" and not args.check:
                ok, why = up_to_date(m, st)
                if ok:
                    log(f"  skipped (--skip-heavy): up to date with the record ({why})")
                    results[st.id] = dict(verdict="skipped, up to date")
                    continue
                log(f"  not skipped: {why}")
            if OPTIONS_KEY in st.inputs and not OPTIONS_DB.exists():
                fail(st.id, "options database missing",
                     f"STOP: stage {st.id} reads the options database, which is not at {OPTIONS_DB} "
                     f"(set {OPTIONS_DB_ENV} or see {README_DB})")
                continue
            miss = missing_inputs(st)
            if miss:
                fail(st.id, "input missing", f"STOP: stage {st.id}: missing input " + "; ".join(miss))
                continue
            if st.group == "price" and st.id in ("price_dev", "price_holdout", "price_assemble", "price_fd_check"):
                try:
                    err = pricing_guard(st, args, log)
                except RuntimeError as exc:
                    err = str(exc)
                if err:
                    fail(st.id, "refused (stale chunks)", "STOP: " + err)
                    continue
            # ---- check mode: back up the declared outputs and the small folders, run, compare, restore
            backup, before, existed = None, None, {}
            outdir_tmp = None
            if args.check:
                backup = Path(tempfile.mkdtemp(prefix="kousej_check_"))
                before = snapshot_files(WATCH_DIRS)
                for d in RESTORE_DIRS:
                    if (PAPER / d).exists():
                        shutil.copytree(PAPER / d, backup / "_dirs" / d, ignore=shutil.ignore_patterns("__pycache__"))
                for p in expand(st.outputs):
                    r = rel(p)
                    existed[r] = p.exists()
                    if p.exists():
                        (backup / r).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, backup / r)
            try:
                if st.cmd[0] == "@latex" and args.check:
                    outdir_tmp = Path(tempfile.mkdtemp(prefix="kousej_tex_"))
                    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", f"-outdir={outdir_tmp}", "main.tex"]
                attempts = 0
                while True:
                    attempts += 1
                    rc, lines, secs = runner.run(cmd, PAPER, offline=not args.refresh_raw,
                                                 tee=(PAPER / st.tee) if st.tee and not args.check else None)
                    if st.retry_exit is not None and rc == st.retry_exit and attempts < 30:
                        log(f"  exit {rc} after {secs:.0f}s (incomplete, resumable): re-invoking (attempt {attempts + 1})")
                        continue
                    break
                tail = lines[-40:] if rc == 0 else lines[-200:]
                for ln in tail:
                    log("    " + ln, echo=False)
                log(f"  exit {rc}, {secs:.0f}s" + (f" ({attempts} invocations)" if attempts > 1 else ""))
                res: dict = dict(exit=rc, seconds=round(secs, 1))
                if st.cmd[0] == "@latex":
                    rep = latex_report(outdir_tmp if outdir_tmp else PAPER / args.outdir)
                    res["latex"] = rep
                    log(f"  LaTeX: {json.dumps(rep)}")
                if args.check:
                    files = {}
                    for p in expand(st.outputs):
                        r = rel(p)
                        old = (backup / r) if existed.get(r) else None
                        v, msg = compare_file(st, old, p, r)
                        files[r] = dict(verdict=v, detail=msg)
                    after = snapshot_files(WATCH_DIRS)
                    declared = {rel(p) for p in expand(st.outputs)}
                    undeclared = sorted(k for k in set(after) | set(before)
                                        if k not in declared and before.get(k) != after.get(k))
                    bad = {k: v for k, v in files.items() if v["verdict"] in ("differs", "removed")}
                    if rc != 0:
                        verdict = f"failed (exit {rc})"
                    elif undeclared:
                        verdict = "wrote undeclared files"
                    elif not files:
                        verdict = "compiled" if st.cmd[0] == "@latex" else "ran, exit 0 (no output files)"
                    elif bad:
                        verdict = "differs"
                    else:
                        kinds = {v["verdict"] for v in files.values()} - {"identical", "absent"}
                        if "volatile" in kinds:
                            verdict = "reproduced; volatile outputs (run times, logs) differ as expected"
                        elif kinds:
                            verdict = "reproduced (" + ", ".join(sorted(kinds)) + ")"
                        else:
                            verdict = "identical"
                    res.update(verdict=verdict, files=files, undeclared_writes=undeclared)
                    for r, v in files.items():
                        if v["verdict"] != "identical":
                            log(f"    {v['verdict']:30s} {r}  {v['detail']}")
                    ni = sum(1 for v in files.values() if v["verdict"] == "identical")
                    log(f"  CHECK {st.id}: {verdict}; {ni} of {len(files)} outputs byte-identical"
                        + (f"; written but not declared (the stage fails): {', '.join(undeclared)}" if undeclared
                           else ""))
                    results[st.id] = res
                    if rc != 0 or undeclared:
                        fail(st.id, verdict)
                    elif bad:
                        differs_ids.append(st.id)
                else:
                    res["verdict"] = "ok" if rc == 0 else f"failed (exit {rc})"
                    if rc == 0 and st.cmd[0] != "@latex":
                        record_stage(m, st, "run", shown, secs)
                        save_manifest(m)
                    results[st.id] = res
                    if rc != 0:
                        advice = ("a script that checks a statement of the text stops with a message: revise the "
                                  "sentence and its check so that the text is true, never weaken the check"
                                  if st.id in STATEMENT_CHECKS else "see the tail of its output above")
                        fail(st.id, res["verdict"], f"STOP: stage {st.id} failed ({advice})")
            finally:
                if outdir_tmp:
                    shutil.rmtree(outdir_tmp, ignore_errors=True)
                if args.check and backup is not None:
                    left, kept = restore_after_check(st, backup, before, existed)
                    shutil.rmtree(backup, ignore_errors=True)
                    log("  outputs restored" + (f"; undeclared changes left in place: {', '.join(left)}"
                                                + (f" (their versions before the run: {kept}/)" if kept else "")
                                                if left else ""))
    finally:
        runner.close()
        marker = (" -- FAILED (" + ", ".join(failed_ids) + ")" if failed_ids else
                  " -- DIFFERS (" + ", ".join(differs_ids) + ")" if differs_ids else "")
        log(f"\n{mode} finished {utc()} in {(time.time() - t_all) / 60:.1f} min" + marker)
        log("summary: " + ", ".join(f"{k}: {v.get('verdict')}" for k, v in results.items()))
        if args.check and not args.dry_run:
            m = load_manifest()
            m.setdefault("checks", []).append(dict(time_utc=utc(), argv=sys.argv[1:], workers=args.workers,
                                                   stages=results))
            m["checks"] = m["checks"][-10:]
            save_manifest(m)
        log.close()
    return 1 if failed_ids else (2 if differs_ids else 0)


if __name__ == "__main__":
    sys.exit(main())
