# Derived data (not included)

`data/derived/` holds the files the scripts compute from `data/raw/` and the options database: the coverage index,
the parity-implied spots, the at-the-money implied volatilities, the event sample and its quotes, the announcement
laws, the priced sample and the analysis files.  The folder is not part of the repository (518 MB for the version
of the paper, one file of 134 MB; `.gitignore` keeps it out except this README).  Two ways to get it:

* **The replication archive** of the paper's version, to be deposited at Zenodo with its DOI added in a later
  version of the paper, holds `data/derived/` as used for the paper, including the priced chunks
  (`_results_chunks/`) and the caches of the database reads (`cache_sample_events/`, `cache_sample_quotes/`).
  Unpack it into the repository root and run `python code/scripts/build_all.py --verify-files`, which compares
  every file with the sha256 that `output/build_manifest.json` records.
* **Regenerate it** with `code/scripts/build_all.py`.  This needs the options database (`data/external/README.md`)
  for the stages marked "database" below; the stages that read only `data/raw/` run with this repository alone.

## What `build_all.py` writes here

Times are wall-clock times on the development machine (12 logical processors) with `--workers 4` unless noted;
`python code/scripts/build_all.py --list` prints every stage with its time and status.

| stage (script) | files in `data/derived/` | needs | time |
|---|---|---|---|
| `rates` (`data_rates.build_daily`) | `rates_daily.parquet` | `data/raw/` | seconds |
| `recent_summary` (`data_recent.py --summary`) | `recent_events.parquet` | `data/raw/` | seconds |
| `coverage` (`data_coverage.py`) | `snapshots.parquet`, `coverage.parquet`, `expirations.parquet` | database | 5 min |
| `parity` (`data_parity_spot.py`) | `parity_spot.parquet`, `atm_iv.parquet` | database, `rates_daily` | 5-8 min |
| `ohlcv_compare` (`data_ohlcv_subset.py --compare-only`) | `parity_vs_close.parquet` | `parity_spot`, `data/raw/ohlcv_subset.parquet` | seconds |
| `recent_history` (`recent_history.py`) | `recent_history_moves.parquet` | `parity_spot`, `snapshots` | seconds |
| `sample_events` (`sample_events.py`) | `events.parquet`, `sample_expirations.parquet`, `sample_calendar_clean.parquet`, `spot_screen.parquet`, `cache_sample_events/` | the files above; database for the ATM half-spreads unless the cache covers them | 5 min |
| `sample_quotes` (`sample_quotes.py`) | `sample_quotes.parquet`, `sample_weekly.parquet`, `cache_sample_quotes/` | the files above; database unless the caches cover the reads | 10 min with the caches, longer without |
| `estimate_firms` (`estimate_firms.py`) | `firm_laws.parquet`, `event_laws.parquet`, `premium_events.parquet` | `events`, `atm_iv`, `output/estimation_mc.json` | 5-15 min |
| `price_dev`, `price_holdout`, `price_assemble` (`results_price.py`) | `_results_chunks/`, `results_priced.parquet`, `results_events.parquet` | the sample files, `event_laws`, `output/spec_freeze.json` | about 17 min for both samples with `--workers 8` on an idle machine (42 and 75 min of compute); assembling under a minute |
| `recent_price` (`recent_price.py`) | `recent_priced.parquet`, `exante_forecasts.parquet` | `data/raw/recent_*`, `parity_spot`, `atm_iv`, `recent_events`, `recent_history_moves` | 3-4 min |
| `analysis` (`results_analysis.py`) | `results_event_metrics.parquet` | the priced sample | 1.5-2 min |
| `amcal_price` (`results_amcal.py --stage price`) | `results_amcal.parquet` | the priced sample | 6-12 min (`--workers 8`) |

Regenerating the whole folder from the database takes roughly 1.5 to 2 hours with four workers (the sum of the
times above); a full `build_all.py` run, which also repeats the verification and the Monte Carlo study of Section 6
(1-1.5 hours), takes about 3 hours.

Two guards apply.  The pricing of the main study is frozen (`output/spec_freeze.json`): before any pricing stage,
`build_all.py` compares the pricing inputs with the latest input-hash record of the freeze file and stops if one of
them changed, and `results_price.py` refuses the holdout if a pricing file changed after the freeze without a
recorded amendment.  And re-running `recent_price.py` rewrites the "written at" stamp of the ex-ante table
(`output/exante_hash.txt`); its sha256 shows whether the content changed, and `build_all.py --check --only
recent_price` confirms a reproduction without changing the record.
