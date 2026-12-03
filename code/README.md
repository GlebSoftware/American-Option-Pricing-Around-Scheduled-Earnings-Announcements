# `kousej` -- Kou jump-diffusion with a scheduled earnings jump

Python package, verification scripts and the empirical pipeline of *American Option Pricing Around Scheduled
Earnings Announcements: A Kou Jump-Diffusion with an Event Jump, an IMEX Finite-Difference Solver, and Evidence
from 2020-2025 Equity Option Chains* (Gleb Alikhver).  Repository:
<https://github.com/GlebSoftware/American-Option-Pricing-Around-Scheduled-Earnings-Announcements>.  The frozen
derived inputs and the replication archive of the version used for the paper will be deposited at Zenodo; the DOI
will be added in a later version (see the data and code availability statement of the paper).

All commands below are run from the repository root (the paper folder, which holds `main.tex`); `python` is any
interpreter with the packages of `requirements.txt`.  The scripts put `code/` on `sys.path` themselves, and
`build_all.py` runs every stage with the interpreter that runs it.

## Installation

```
python -m pip install -r requirements.txt     # the versions the paper was built with
python -m pip install -e code                 # optional: the package alone (numpy, scipy), importable anywhere
```

The package `kousej` needs only numpy and scipy (matplotlib for the figures); the empirical scripts also need
pandas, pyarrow, duckdb and statsmodels, and the statement checks PyMuPDF.  The paper was built and tested with
Python 3.14.3 only and the versions pinned in `requirements.txt` (numpy 2.4.2, scipy 1.17.1, pandas 3.0.1, pyarrow
23.0.1, duckdb 1.5.6, statsmodels 0.15.0, matplotlib 3.10.8, PyMuPDF 1.27.2.2, pytest 9.0.2); the scripts use
syntax of Python 3.12 and later, and pandas 3 and NumPy 2 differ from earlier majors in defaults the code relies on.

**DuckDB settings.**  The scripts that read the options database open DuckDB with `kousej.data.duckdb_connect()`,
which uses DuckDB's own defaults (all cores, 80% of the memory) unless the environment variables
`KOUSEJ_DUCKDB_THREADS` (an integer) and `KOUSEJ_DUCKDB_MEMORY` (for example `6GB`) set the thread count and the
memory limit; the outputs do not depend on them.

**LaTeX.**  `main.tex` compiles with pdfLaTeX, BibTeX (natbib) and `latexmk` (`latexmk -pdf main.tex`; on Windows
`latexmk` needs Perl).  Besides the packages loaded in the preamble of `main.tex`, a minimal TeX installation such
as TinyTeX needs `tlmgr install newfloat grfext cm-super` (the `algorithm` float, `epstopdf` under `graphicx`, and
scalable T1 fonts for `microtype`).

## Data: what is in the repository, what is in the archive, what is not distributed

* **In the repository**: the code (with the independent reference implementation in `code/reference/`), the LaTeX
  sources (`main.tex`, `sections/`, `refs.bib`), every table and figure of the paper (`tables/`, `figures/`), the
  compiled paper (`paper.pdf`), the summaries and logs in `output/` (JSON, text), the pre-registration
  (`output/preregistration.md`) and the freeze record (`output/spec_freeze.json`), and `data/raw/`: every frozen
  download with its two manifests (`data/raw/MANIFEST.json`, `data/raw/MANIFEST_recent.json`: query or URL,
  retrieval time, rows, sha256 of every file), the request logs and the cached API responses.  The terms of each
  source are in `data/README.md`.  `.gitignore` keeps `data/derived/`, the options database and the build folders
  out of Git; several derived files are larger than GitHub accepts (`data/derived/atm_iv.parquet` is 134 MB).
* **In the archive** of the version used for the paper (to be deposited at Zenodo, with its DOI in a later
  version): `data/derived/` (518 MB, including `_results_chunks/`, so that `price_assemble` runs without
  re-pricing, and the caches of the database reads; `data/derived/README.md`).  Unpack it into the repository root
  and run `python code/scripts/build_all.py --verify-files`, which compares every file the build manifest records
  with its sha256 (`output/build_manifest.json`).
* **Not distributed**: the options database (next section and `data/external/README.md`).

What each tier makes runnable (`--only` takes these stage ids; `--list` shows all of them):

| you have | stages |
|---|---|
| the repository | `tests`, `verify_core`, `verify_scheduled`, `verif_env`, `estimate_mc` (1-1.5 h), `estimate_mc_tables`, `rates` and `recent_summary` (from `data/raw/`), `exante_stamp`, `front_macros`, `latex` |
| + the archive | also `ohlcv_compare`, `data_tables`, `recent_history`, `sample_events` and `sample_quotes` (from their caches of the database reads, `data/derived/cache_sample_events/` and `cache_sample_quotes/`), `data_sample_tables`, `estimate_firms`, the pricing stages `price_dev`, `price_checks`, `price_fd_check`, `price_holdout`, `price_assemble`, `inputs_verify`, `verif_macros` (it reads the priced sample), `recent_price`, `recent_postfreeze`, the analysis stages `analysis`, `sample_timing`, `text_macros`, `estimate_text`, and `amcal_price`, `amcal_check`, `amcal_analyze` |
| + the options database | also `coverage`, `parity` (they scan it); `sample_events` and `sample_quotes` read it where their caches are missing or incomplete, and `data_tables` then also compares the symbol list of `coverage.parquet` with the database |

## Obtaining the options database

The option quotes are the table `option_chain` of the public DoltHub database `post-no-preference/options`, in the
state of 22 April 2025: 79,614,858 rows, end-of-day snapshots from 9 February 2019 to 22 April 2025, columns
`date, act_symbol, expiration, strike, call_put, bid, ask, vol, delta, gamma, theta, vega, rho`.  The paper used one
frozen parquet file, `options_chain_04_22_2025.parquet` (1,345,714,675 bytes, sha256
`dcd18670efc9f43b741f6c4c39cc8978eb738e6b01728b371c4b9e3e9bb9ef9e`, recorded under `<options database>` in
`output/build_manifest.json`).  It was made from two CSV exports of the table: the export of 16 April 2025, written
to parquet with duckdb (`COPY (SELECT * FROM read_csv_auto(...)) TO ... (FORMAT PARQUET, COMPRESSION ZSTD)`),
followed, with `UNION ALL`, by the rows dated after 16 April 2025 of the export of 22 April 2025.  A new export of
the same state (for example `dolt sql -r csv -q "SELECT * FROM option_chain AS OF 'o5bhrr6g6a5mhg77mvanq19eo84d8pmq'
WHERE date <= '2025-04-22'"` on a clone of the database, the commit "option_chain 2025-04-22 update", converted the
same way) holds the same rows, but its bytes, and so its sha256, will in general differ; the snapshot dates and
the row count identify the state.

The code finds the file at, in this order: the environment variable `KOUSEJ_OPTIONS_DB` (the earlier name
`KOUSEJ_OPTIONS_PARQUET` is still honored); `data/external/options_chain_04_22_2025.parquet` in the repository;
the same file name next to the repository folder (the layout the paper was built in).  The rule is
`kousej.data.options_db_path()`; `build_all.py` uses it and passes the resolved path to every stage.  A stage that
reads the database stops with a message naming the path when the file is absent.  `data/external/README.md` gives
the steps (a clone of the database, the commit of that state, the export and its conversion with DuckDB) and the
checks of the result.

## Reproducing the paper

`code/scripts/build_all.py` reruns the whole chain in dependency order and records what every stage read and wrote
(sha256) in `output/build_manifest.json`; its log is `output/build_log.txt` (local paths are written relative to
the repository root, the home folder as `~`).

```
python code/scripts/build_all.py --list                  # stages, classes, status
python code/scripts/build_all.py --check                 # re-run the light stages, compare, restore (needs the archive)
python code/scripts/build_all.py --check --only tests,verify_core,verify_scheduled,rates,recent_summary,estimate_mc_tables,exante_stamp,front_macros,latex
python code/scripts/build_all.py --skip-heavy            # build; skip heavy stages that are up to date
python code/scripts/build_all.py                         # everything (about 3 hours with 4 workers)
python code/scripts/build_all.py --only analysis,text_macros,latex
python code/scripts/build_all.py --from price_assemble
python code/scripts/build_all.py --verify-files          # the files on disk against the manifest's sha256
```

* **Exit status.**  0: every selected stage ran (with `--check`: and reproduced its outputs).  1: a stage failed, a
  script or a declared input file was missing, the options database was absent for a stage that reads it, the
  pricing guard refused, or (with `--check`) a stage wrote a file it does not declare.  2: everything ran, but
  `--check` found an output that differs from the file on disk.  `--keep-going` continues after a failure; the exit
  status still reports it.  The last line of the run's log block ends with ` -- FAILED (stages)` or
  ` -- DIFFERS (stages)`.
* **Offline by default.**  Nothing is downloaded unless `--refresh-raw` is given: the raw downloads in `data/raw/`
  are the frozen inputs (with `data/raw/MANIFEST.json` and `data/raw/MANIFEST_recent.json`), and every Python
  process the build starts has its network access blocked.  The DoltHub responses are also cached
  (`data/raw/cache/dolt/`, `data/raw/recent_api_cache/`), so `--refresh-raw` re-uses cached queries.
* **Classes.**  *light* stages (seconds to a few minutes) run in every build and in `--check`; *heavy* stages (the
  database scans, the Monte Carlo study, the pricing, the post-freeze American calibration, the recent-study pricing)
  run in a build unless `--skip-heavy` finds the sha256 of their code, inputs and outputs equal to the record of
  their last run (without the options database its input is not compared); *raw* stages download and run only with
  `--refresh-raw`.  `--adopt` records the current files of the heavy stages as their state (marked `adopted`), so that
  `--skip-heavy` can be used without re-running them.
* **`--check`** without `--only` needs `data/derived/` from the archive; with the repository alone, name the stages
  of the first row of the table above, as in the second `--check` command (about 10-45 minutes, most of it the
  verification study).  It re-runs each selected stage against the files on disk, compares every output with the version on
  disk (byte-identical; identical except for time stamps of writing, run times or list order; numerically identical
  parquet; different) and restores every output afterwards (content and modification time), also when the run is
  interrupted; so a check changes nothing but the log and the manifest.  Any other file of `tables/`, `figures/`,
  `output/` or `data/` that changes while a stage runs fails that stage: it is left in place, since another process
  may have written it, and for the first three folders its version from before the run is kept in
  `build/check_undeclared/`.  Run-time tables and logs (`tables/verif_timing.tex`, `output/*_log.txt`) are expected
  to differ.
* **`--fast`** runs the `--fast` smoke tests of `verify_core.py`, `verify_scheduled.py` and `estimate_mc.py` in a
  temporary copy of `code/`, so no table of the paper is overwritten by a reduced run.
* **The freeze.**  The pricing stages call `results_price.py`, which refuses the holdout if a pricing file changed
  after `output/spec_freeze.json` without an amendment.  Priced chunks are cached by the hash of the pricing code
  only, so before pricing `build_all.py` compares the pricing inputs with the latest input-hash record of the freeze
  file and stops if they changed; `--reprice` then moves the stale chunks to
  `data/derived/_results_chunks_superseded/`.  Record such a change with `results_price.py --amend` and, after the
  re-run, `results_inputs.py --record`.  The spec hash is computed by `results_price.spec_hash()` itself.
* **Statement checks.**  `verif_macros.py`, `results_text_macros.py`, `estimate_text.py`, `data_sample_tables.py`,
  `results_amcal.py`, `sample_timing.py`, `recent_postfreeze.py` and `frontmatter_macros.py` check the sentences of the text that state a result in words and
  stop with a message when an output no longer supports one; the build stops there.  Revise the sentence (and its
  check) so the text is true; do not weaken the check.

## Scripts

Run times are wall-clock times measured on the development machine (12 logical processors); "W" is `--workers`.

### Verification (Section 5, Appendix B)

| script | reads | writes | time |
|---|---|---|---|
| `verify_core.py [--fast] [--workers W] [--tables-only]` | the package | `tables/verif_{bs,cos,american,highvol,sign,timing}.tex`, the joint tables `verif_{temporal,calls}.tex`, `figures/fig_{convergence,boundary,gamma,kernel}.pdf` (with the scheduled-jump data when present), `output/verification_core.json`, `verification.json`, `verification_core_log.txt`, `verification_log.txt` | 10-30 min (W = 4; 28 min on a fully loaded machine: fixed-step temporal ladders, the binomial reference at 40,000 steps); `--fast` about 8 min; `--tables-only` re-writes the tables from `verification_core.json` in a second |
| `verify_scheduled.py [--fast] [--workers W]` | the package, `output/verification_core.json` (figures) | `tables/verif_{sej,sej_american,sej_models,ls}.tex`, the joint tables `verif_{temporal,calls}.tex`, `figures/fig_{skew,models}.pdf` and the combined figures, `output/verification_scheduled.json`, the merged JSON and logs | 4-12 min (W = 4) |
| `verif_env.py` | both verification scripts (run with `--fast` in a temporary copy of `code/`) | `output/verification_env.json` (machine, package versions, `--fast` run times) | 1-2 min |
| `verif_macros.py` | `output/verification*.json`, `verification_log.txt`, `verification_env.json`; for Section 5.6 the FD grid study of `output/results_price_checks.json`, `spec_freeze.json`, `results_price_log.txt` and `data/derived/results_priced.parquet` | `tables/verif_macros.tex` (`\Ver...`), with statement checks | seconds |
| `verify_common.py` | -- | module: paths, table writer, figure style, JSON helpers | -- |

Run `verify_core.py` before `verify_scheduled.py`: the convergence and boundary figures combine both and are
re-rendered by whichever runs last; the joint tables `verif_temporal` and `verif_calls` combine both as well.  The
tests: `python -m pytest code/tests -q` (under a minute; `test_compile.py` compiles every file of `code/` with
warnings turned into errors).

### Data (Section 7, Appendix D)

| script | reads | writes | time |
|---|---|---|---|
| `data_rates.py` | DoltHub `rates.us_treasury`, FRED DGS1MO and VIXCLS (cached) | `data/raw/us_treasury.parquet`, `fred_*.csv`, `MANIFEST.json`; `data/derived/rates_daily.parquet`, `output/rates_summary.json` | 1 min (cached: seconds) |
| `data_earnings.py` | DoltHub `earnings.earnings_calendar`, `stocks.symbol`, `stocks.dividend`, `stocks.split` (cached); the options database (symbol list) | `data/raw/earnings_calendar.parquet`, `symbol_master.parquet`, `dividends.parquet`, `splits.parquet`, request logs, `MANIFEST.json` | about 15 min first time |
| `data_coverage.py` | the options database | `data/derived/snapshots.parquet`, `coverage.parquet`, `expirations.parquet`, `output/coverage_stats.json`, `coverage_runtime.json` | 5 min |
| `data_parity_spot.py [--workers W]` | the options database, `snapshots.parquet`, `rates_daily.parquet` | `data/derived/parity_spot.parquet`, `atm_iv.parquet`, `output/parity_runtime.json` | 5 min (W = 6) |
| `data_ohlcv_subset.py [--max-minutes M] [--compare-only]` | DoltHub `stocks.ohlcv` (cached, one request per trading day), `parity_spot.parquet` | `data/raw/ohlcv_subset.parquet`, its request log, `output/ohlcv_symbols.json`; `data/derived/parity_vs_close.parquet`, `tables/data_parity_check.tex`, `output/parity_check.json` | 30-60 min first time; `--compare-only` seconds |
| `data_tables.py [--tables-only]` | `output/coverage_stats.json`, `parity_runtime.json`, `parity_check.json`, `rates_summary.json`, `snapshots.parquet`, `coverage.parquet` (also the symbol list of the database), `parity_vs_close.parquet`, the earnings calendar, the symbol table, `MANIFEST.json`; the options database, when present, as a cross-check of the symbol list | `tables/data_coverage.tex`, `figures/fig_coverage.pdf`, `fig_parity.pdf`, `output/data_summary.json`, `data_notes.md`, `symbol_transitions_candidates.json` | seconds; `--tables-only` writes the table only |
| `data_recent.py [steps]` | the live DoltHub `options.option_chain`, `volatility_history`, the rates and earnings databases (cached in `data/raw/recent_api_cache/`) | `data/raw/recent_*` (chains, upcoming chains, calendar, volatility history, rates, closes), `MANIFEST_recent.json`, `output/recent_api_calls.jsonl`; `--summary`: `data/derived/recent_events.parquet`, `tables/recent_universe.tex`, `figures/fig_recent_moves.pdf`, `output/recent_data_summary.json`, `recent_data_notes.md` | 1.5 h of network first time; `--summary` seconds |
| `recent_history.py` | `data/raw/recent_universe.csv`, the earnings calendar, `parity_spot.parquet`, `snapshots.parquet`, splits | `data/derived/recent_history_moves.parquet`, `output/recent_history_summary.json` | seconds |
| `_bootstrap.py` | -- | module: puts `code/` on the path, exposes `kousej.data` as `kd`, creates the data, table, figure and output folders if missing | -- |

### Sample (Section 7, Appendix D)

| script | reads | writes | time |
|---|---|---|---|
| `sample_events.py` | the earnings calendar, `snapshots`, `coverage`, `parity_spot`, `atm_iv`, `rates_daily`, dividends, splits, the options database for the ATM half-spreads (cached in `data/derived/cache_sample_events/`; read only when the cache does not cover every key) | `data/derived/events.parquet`, `sample_expirations.parquet`, `sample_calendar_clean.parquet`, `spot_screen.parquet`, `output/sample_events_summary.json` | 5 min |
| `sample_quotes.py [--max-minutes M] [--force-pull] [--figure-only] [--tables-only]` | `events`, `sample_expirations`, `snapshots`, `sample_calendar_clean`, `parity_spot`, `spot_screen`, the OHLCV subset, splits, the options database (one key-table join per year, the settlement half-spreads and the raw chains of the re-derivation check, all cached in `data/derived/cache_sample_quotes/`; without the database the caches are used) | `data/derived/sample_quotes.parquet`, `sample_weekly.parquet`, `tables/sample_funnel.tex`, `sample_summary.tex`, `sample_macros.tex`, `figures/fig_sample.pdf`, `output/sample_summary.json`, `sample_notes.md` | 10 min with the caches; `--figure-only` / `--tables-only` seconds |
| `data_sample_tables.py` | the data and sample summaries, `MANIFEST*.json`, the recent-study summary, `events`, `sample_quotes`, `sample_calendar_clean`, `spot_screen` | `tables/data_macros.tex` (`\Dat...`), `tables/data_{snapshots,events,renames,parity_rule,filters,terciles,inputs}.tex`, `output/data_sample_tables.json`; statement checks and an independent re-computation of the counts | 10 s |

### Estimation (Section 6, Appendix C)

| script | reads | writes | time |
|---|---|---|---|
| `estimate_mc.py [--fast] [--workers W] [--max-minutes M] [--skip-mle] [--tables-only]` | the package | `tables/est_{threshold,mle,delaw,twoexp}.tex`, `figures/fig_est_{threshold,delaw}.pdf`, `output/estimation_mc.json`, `estimation_mc_log.txt`; resumable fits in `output/estimation_mc_chunks/` (exit status 3 while incomplete) | 80-100 min (W = 3); `--fast` 3 min; `--tables-only` seconds |
| `estimate_firms.py` | `events.parquet`, `output/estimation_mc.json`, `atm_iv.parquet` (the placebo decompositions) | `data/derived/firm_laws.parquet`, `event_laws.parquet`, `premium_events.parquet` (the decomposition on both clocks and the placebos, per event), `tables/est_{moves,firms,predictive,premium,premium_ts}.tex`, `tables/est_macros.tex`, `figures/fig_est_{moves,premium}.pdf`, `output/estimation_firms.json`, `estimation_firms_log.txt`; the post-freeze exploratory additions (trading clock, announcement-week clusters, placebos, firm-matched AIC simulation) are labeled in the outputs | 5-15 min |
| `estimate_text.py` | `events`, `results_events.parquet`, `output/results_price_summary.json`, `estimation_mc.json`, `estimation_firms.json` | `tables/est_text_macros.tex`, `output/estimation_text.json`, `estimation_text_log.txt`; statement checks | seconds |

### Main study: pricing and analysis (Section 8)

| script | reads | writes | time |
|---|---|---|---|
| `results_price.py --split dev\|holdout [--workers W] [--max-minutes M]`, `--checks`, `--fd-check`, `--freeze`, `--amend REASON [--amend-diff TEXT] [--amend-files F ...]` (`--amend-files` limits an amendment to the files it covers), `--assemble` | `events`, `sample_quotes`, `atm_iv`, `sample_expirations`, dividends; `event_laws` (checks); `output/spec_freeze.json` | `data/derived/results_priced.parquet`, `results_events.parquet` (chunks in `data/derived/_results_chunks/`), `output/results_price_summary.json`, `results_price_checks.json`, `results_price_log.txt`, `spec_freeze.json` (`--freeze`, `--amend`) | dev 6 min, holdout 10 min (W = 8; 42 and 75 min of compute); `--assemble` under a minute |
| `results_inputs.py --record\|--verify` | the pricing and analysis inputs, `spec_freeze.json` | `--record` appends an input-hash amendment to `spec_freeze.json`; `--verify` reads only | seconds |
| `results_analysis.py [--nboot N] [--no-figures]` | `results_priced`, `results_events`, `events`, `sample_weekly`, `premium_events`, `estimation_firms.json`, `results_price_checks.json`, `spec_freeze.json` | `tables/res_*.tex` (15 tables, among them `res_regress_alt.tex`); the post-freeze additions of `REVIEW_ADDITIONS` (cluster bootstrap, P7 breakdown, regression sensitivity, post-event selection, early exercise against the half-spread, P3 detail, the Gaussian law with the variance of Kou-SEJ-P, delta bins at the at-the-money volatility, the premium on the trading clock) under their own keys of `results_summary.json`; `tables/results_macros.tex` (`\Res...`), `figures/fig_res_{mc_cuts,moneyness,premium,showcase}.pdf`, `output/results_summary.json`, `results_notes.md`, `results_analysis_log.txt`, `data/derived/results_event_metrics.parquet` | 1.5 min |
| `results_text_macros.py` | `output/results_summary.json`, `spec_freeze.json`, `preregistration.md`, `tables/recent_macros.tex`, `data_macros.tex`, `est_macros.tex`, `output/recent_price_log.txt`, `results_analysis_log.txt` (the analysis of the first holdout pricing, deviation (viii)), `events`, `results_priced` | `tables/results_text_macros.tex` (`\Rtx...`), `output/results_text_macros.json`; statement checks | seconds |
| `results_amcal.py [--stage all\|price\|check\|analyze] [--workers W]` | `results_priced`, `results_events`, `results_summary.json`, `spec_freeze.json` | `data/derived/results_amcal.parquet`, `tables/res_amcal.tex`, `tables/amcal_macros.tex` (`\Amc...`), `output/results_amcal.json`; statement checks.  Post-freeze, exploratory: changes no frozen price or verdict | price 6 min (W = 8; 43 min of compute), check a few minutes, analyze 1 min |
| `sample_timing.py` | `results_priced`, `results_events`, `events`, `output/results_summary.json` (through the functions of `results_analysis.py`) | `tables/sample_timing_macros.tex` (`\DatTim...`), `output/sample_timing.json`; the post-freeze check of the announcements without a timing flag, with a reproduction check of `results_summary.json` and statement checks | 1 min |

### Recent announcements and ex-ante forecasts (Section 8, Appendix E)

| script | reads | writes | time |
|---|---|---|---|
| `recent_postfreeze.py` | `recent_priced`, `output/recent_results.json`, `recent_events`, the recent raw chains, volatility history and rates, VIXCLS, the upcoming events, the earnings calendar, `parity_spot`, `atm_iv` | `tables/recent_postfreeze_macros.tex`, `tables/recent_ivlong_split.tex`, `output/recent_postfreeze.json`; post-freeze analyses of the recent study (split by chain length, firm-cluster intervals, the premium as a variance ratio) with their own checks | 4 min |
| `exante_stamp.py [--archive]` | `tables/exante_forecasts.tex`, `output/exante_hash.txt`, `output/recent_price_log.txt`, `recent_results.json`, the upcoming events | `tables/exante_stamp_macros.tex`, `output/exante_stamp.json`: the time the current ex-ante table was first written, from every recorded run of `recent_price.py`; `--archive` keeps a superseded table under `output/exante_superseded/` | seconds |
| `recent_price.py [--workers W] [--no-fd]` | `data/derived/recent_events.parquet`, `recent_history_moves.parquet`, `data/raw/recent_*`, the earnings calendar, `parity_spot`, `atm_iv`, FRED VIXCLS | `data/derived/recent_priced.parquet`, `exante_forecasts.parquet`, `tables/recent_{errors,mc,byname,predictions}.tex`, `tables/exante_forecasts.tex`, `tables/recent_macros.tex` (`\Rec...`), `figures/fig_recent_{showcase,errors}.pdf`, `output/recent_results.json`, `output/exante_hash.txt` | 2.5 min |

`recent_price.py` is a pricing file of the freeze (its functions price the main study too).  Each run rewrites the
"written at" time stamp of `output/exante_hash.txt` and `\RecExStamp`; the sha256 of the ex-ante table is the
check that its content is unchanged (the first writing time is in `output/recent_price_log.txt`, to which
`build_all.py` appends the console output of every run; `exante_stamp.py` reads its `exante` records).  To confirm that
the current code reproduces it without rewriting the stamp, run `build_all.py --check --only recent_price`.

### Front matter and the build

| script | reads | writes | time |
|---|---|---|---|
| `frontmatter_macros.py` | `output/results_summary.json`, `sample_summary.json`, `estimation_text.json`, the macro files of the other scripts | `tables/front_macros.tex`, `output/front_macros.json`; statement checks of the abstract, introduction, discussion and conclusion | seconds |
| `build_all.py` | every script above | `output/build_manifest.json`, `output/build_log.txt`, the PDF in `--outdir` (default `build/`) | about 3 h in full with W = 4 (Monte Carlo 1-1.5 h, pricing 30 min, American calibration 15 min, database scans 10 min); `--check` about 15 min; `--skip-heavy` with nothing changed about 15 min |

## Quick start (the package)

```python
import sys; sys.path.insert(0, "code")      # from the repository root (or: python -m pip install -e code)
from kousej import Kou, ScheduledJump, KouSEJ, Option, Grid, price_european_cos, price_fd, implied_vol

base = Kou(sigma=0.25, r=0.04, q=0.0)                      # lambda = 0: Black-Scholes background
jump = ScheduledJump(t_E=4.5 / 252, p=0.5, eta1=12.0, eta2=12.0)   # announcement in 4.5 trading days
model = KouSEJ(base, jump)
T = 9.0 / 252

eu = price_european_cos(model, 100.0, [90.0, 100.0, 110.0], T, "put")      # vectorized over strikes
res = price_fd(model, Option(K=100.0, T=T, kind="Put"), Grid(M=800, N=400), american=True)
am = res.price(100.0); delta = res.delta(100.0); gamma = res.gamma(100.0)
iv = implied_vol(am, 100.0, 100.0, T, 0.04, 0.0, "put")
```

All rates are per year and times in (trading) years; option kinds are case-insensitive (`put`, `Put`, `P`,
`call`, `Call`, `C`).  The results are invariant to the time unit if `sigma, r, q, lam` and the times are rescaled
consistently (tested).

## Module map

| module | contents |
|---|---|
| `kousej/model.py` | `Kou(sigma, r, q, lam, p, eta1, eta2)` with validation (`eta1 > 1`, `eta2 > 0`, `0 <= p <= 1`), `kappa`, density/CDF/CF, `cf_logreturn(u, T)`, `cumulants(T)`; `ScheduledJump(t_E, p, eta1, eta2)` with pdf/cdf, partial moments, `kappa_E = ln E[e^Z]`, CF, cumulants, `mirrored()`, `symmetric_from_variance()`; `KouSEJ(base, jump)` composite exposing the product CF; `normalize_kind()` |
| `kousej/cos.py` | `cos_price(model, S0, K, T, kind, N, Lc)` Fang-Oosterlee COS for any object with `cf_logreturn`/`cumulants`/`r`/`q`; puts by cosine expansion, calls by parity; broadcasts over `S0` and `K`; `density_from_cf` |
| `kousej/fd.py` | `Option`, `Grid`, `FDResult`; `JumpOperator` (closed-form hat weights or trapezoid, analytic tails, dense / FFT with reflected kernel and zero padding `>= 3M+1` / Toivanen O(M) recursion); `AnnouncementOperator` (jump condition with the shifted density, tails); `IMEXCNABSolver` (CNAB with Rannacher start, LCP by `'it'` Ikonen-Toivanen, `'bs'` Brennan-Schwartz, `'psor'` with max-norm test; two legs with restart around the announcement; `scheme_variant` sign tests); `price_fd`; `greeks_on_grid`, `richardson`, `observed_orders`, CNAB stability scans |
| `kousej/bench.py` | `bs_price`, `bs_greeks` (with dividend yield), `implied_vol` (Brent), `crr_price`/`crr_american` (vectorized backward induction), `dj_price` (Black-Scholes with event variance), `dj_decompose` (two-expiry decomposition; `return_var=True` also returns the signed diffusion variance), `mixture_price_bs` (lambda = 0 benchmark by quadrature) |
| `kousej/__init__.py` | the public API: `price_european_cos`, `price_fd`, `implied_vol`, the classes above |
| `kousej/data.py`, `kousej/plotting.py` | data layer (paths, `options_db_path()`, `ensure_dirs()`, DoltHub and FRED clients with on-disk cache, manifest, NYSE calendar, vectorized Black-Scholes `bs_price_vec`, `bs_vega_vec`, `bs_delta_vec`, `implied_vol_vec` with keyword arguments `sigma`, `is_call`, `q`) and the shared plotting style.  Importing `kousej.data` creates no folder; `KOUSEJ_PAPER_DIR` overrides the paper folder it assumes (two levels above the file) |

`kousej.bs_price(S, K, T, r, q, sigma, kind)` and the positional `kousej.data.bs_price(S, K, T, r, sigma, is_call,
q)` order their arguments differently; new code should use the keyword forms `kousej.data.*_vec`.

## Public API

```python
price_european_cos(model, S0, K, T, kind="put", N=4096, Lc=10.0) -> float | ndarray
price_fd(model, option: Option, grid: Grid, american=True, announcement: ScheduledJump | None = None,
         *, rannacher_half_steps=4, quadrature="hat", jump_method="dense", lcp_method="it",
         psor_omega=1.3, psor_tol=1e-10, psor_maxit=20000, scheme_variant="correct",
         record_boundary=False, jump_reach=6.0, compensated=True) -> FDResult
implied_vol(price, S, K, T, r, q=0.0, kind="put") -> float          # nan below the arbitrage bound
```

`model` is a `Kou` or a `KouSEJ` (whose jump is used unless `announcement` is passed).  `price_fd` defaults to
`american=True`, the solver class `IMEXCNABSolver` to `american=False`; pass the argument explicitly.  `FDResult`
has `.V`, `.S`, `.x` (grid), `.price(S)`, `.delta(S)`, `.gamma(S)`, `.theta(S)` (a float for a scalar `S`, an array
for an array; `ValueError` for an `S` outside the grid, where the spline would extrapolate), `.exercise_boundary()`,
`.psor_iters`, `.info` (`V_pre`, `V_cont`, `V_post`, `tau_E` at the announcement), `.runtime`.  With
`Grid(..., x_center=...)` the strike is put on a node: the center moves to `ln K` when that is less than one grid
step away, otherwise the step is rescaled by a factor between 0.75 and 1.5.

## Tests

```
python -m pytest code/tests -q
```

`test_reference_bitwise.py` (four tests) compares every solver path against an independently written reference
implementation used during development (1e-12 relative).  The reference is the two modules of `code/reference/`,
`kou_imex_reference.py` (Kou model, IMEX-CNAB solver, COS and binomial benchmarks) and `kou_scheduled_jump.py`
(the scheduled jump), which need only numpy, scipy and matplotlib; run as scripts
(`python code/reference/kou_imex_reference.py`, then `kou_scheduled_jump.py`), they also repeat their own
verification runs and write `results_*.txt` and PNG figures next to themselves.  The tests look for the two files
in the folder named by the environment variable `KOUSEJ_REFERENCE_DIR`, if set, then in `code/reference/`, then in
`code/tests/reference/` (the earlier location), and are skipped when none holds them.  The remaining tests carry
the reference numbers (T1-T4, S1-S3) as literals.
