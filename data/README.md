# Data

The data of the paper come in three tiers.

| folder | what | in this repository |
|---|---|---|
| `data/raw/` | every download the paper uses, frozen on 13 October 2026, with its manifest | yes |
| `data/external/` | the options database of the main study (1.3 GB) | no: see [`external/README.md`](external/README.md) |
| `data/derived/` | the files the scripts compute from the two above | no: see [`derived/README.md`](derived/README.md) |

The MIT license of the repository covers the code only.  Every file in `data/raw/` keeps the terms of its source,
listed below.

## `data/raw/`: the frozen downloads

Two manifests record every file: `MANIFEST.json` (the downloads of `data_rates.py`, `data_earnings.py` and
`data_ohlcv_subset.py`) and `MANIFEST_recent.json` (those of `data_recent.py`, the recent study).  For each file
they give the source, the SQL query or URL, the retrieval time (UTC), the row count, the date range and the sha256
of the saved file.  The request logs (`*_requests.jsonl`, `output/recent_api_calls.jsonl`) list every request with
its time, status and row count, and the raw JSON responses of the DoltHub SQL API are kept in `cache/dolt/<db>/`
(1,790 responses) and `recent_api_cache/<db>/` (495 responses), so that `build_all.py --refresh-raw` re-uses them
instead of querying again.  Without `--refresh-raw` nothing is downloaded: the build reads these files with network
access blocked.

| file | source | retrieved (UTC) | rows |
|---|---|---|---|
| `earnings_calendar.parquet` | DoltHub `post-no-preference/earnings`, table `earnings_calendar` (symbol, date, before-open/after-close flag), 2019-10-01..2025-06-30 | 2026-10-13 18:27 | 95,112 |
| `symbol_master.parquet` | DoltHub `post-no-preference/stocks`, table `symbol` (current, not point-in-time), the 2,183 symbols of the options database | 2026-10-13 19:07 | 2,183 |
| `dividends.parquet` | DoltHub `post-no-preference/stocks`, table `dividend`, ex-dates 2019-01-01..2025-06-30 | 2026-10-13 19:09 | 29,429 |
| `splits.parquet` | DoltHub `post-no-preference/stocks`, table `split` | 2026-10-13 19:09 | 348 |
| `ohlcv_subset.parquet` | DoltHub `post-no-preference/stocks`, table `ohlcv`, closes of the 60 most-quoted symbols (cross-check of the parity-implied spot), one request per trading day 2019-01-02..2025-06-30 | 2026-10-13 20:09 | 97,862 |
| `us_treasury.parquet` | DoltHub `post-no-preference/rates`, table `us_treasury` (constant-maturity yields), 2019-01-02..2025-06-30 | 2026-10-13 18:23 | 1,611 |
| `fred_DGS1MO.csv` | FRED series DGS1MO (one-month Treasury constant maturity, Board of Governors of the Federal Reserve System, release H.15), full history | 2026-10-13 18:23 | 6,573 |
| `fred_VIXCLS.csv` | FRED series VIXCLS (Cboe Volatility Index, daily close), full history | 2026-10-13 18:23 | 9,595 |
| `recent_chains.parquet` | DoltHub `post-no-preference/options`, live table `option_chain`: the chains before and after each announcement of the recent study, 2025-05-01..2026-09-30 | 2026-10-13 19:37 | 50,116 |
| `recent_upcoming_chains.parquet` | the same table on the latest snapshot (2026-10-12), for the announcements of 2026-10-20..2026-11-18 (the ex-ante forecasts) | 2026-10-13 19:12 | 4,230 |
| `recent_volhist.parquet` | DoltHub `post-no-preference/options`, table `volatility_history`, from 2025-04-01 | 2026-10-13 19:47 | 11,419 |
| `recent_rates.parquet` | DoltHub `post-no-preference/rates`, table `us_treasury`, from 2025-04-01 | 2026-10-13 19:13 | 382 |
| `recent_ohlcv.parquet` | DoltHub `post-no-preference/stocks`, table `ohlcv`, between the two chain dates of each recent announcement | 2026-10-13 19:54 | 335 |
| `recent_earnings_calendar.csv`, `recent_upcoming_calendar.csv` | DoltHub `post-no-preference/earnings`, table `earnings_calendar`, the 40 seed symbols from 2025-05-01 | 2026-10-13 18:25, 19:09 | 260, 24 |
| `recent_universe.csv`, `recent_events_index.csv`, `recent_upcoming_events.csv` | written by `data_recent.py` from the queries above (seed list with presence flags; one row per announcement with the chain dates found; one row per upcoming announcement) | 2026-10-13 | 40, 176, 24 |
| `*.csv.meta.json`, `*_requests.jsonl`, `cache/`, `recent_api_cache/` | the URL and time of each FRED download; the request logs; the raw API responses | 2026-10-13 | |

The per-file details (queries, columns, units, sha256) are in the two manifests; `output/data_notes.md`,
`output/recent_data_notes.md` and Section 7 and Appendix D of the paper describe what the data contain and the
rules applied to them.

## Terms of the sources

* **DoltHub databases of `post-no-preference`** (`options`, `earnings`, `stocks`, `rates`;
  <https://www.dolthub.com/repositories/post-no-preference>).  Each of the four databases carries the license
  Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) in its `LICENSE.md` document (checked
  through the DoltHub SQL API, table `dolt_docs`, on 15 October 2026).  The files taken from them are
  redistributed here under that license: attribute the database (owner `post-no-preference`, database and table
  name, DoltHub; the entries `dolthuboptions`, `dolthubearnings`, `dolthubstocks` and `dolthubrates` of `refs.bib`),
  and distribute data you derive from them, such as the files of `data/derived/` when you regenerate them, under
  CC BY-SA 4.0 or a compatible license.
* **FRED, DGS1MO.**  Data of the Board of Governors of the Federal Reserve System (H.15 release), served by the
  Federal Reserve Bank of St. Louis; U.S. government data without a third-party copyright notice.  FRED asks users
  to cite the source and FRED (entry `freddgs1mo` of `refs.bib`).
* **FRED, VIXCLS.**  Cboe data.  FRED shows the series with a copyright notice of Cboe, and FRED's legal notice
  (<https://fred.stlouisfed.org/legal/>) says that a series with a copyright notice may be used beyond personal
  use only with the permission of its owner.  `fred_VIXCLS.csv` is included so that the build runs offline; if you
  reuse or redistribute it, obtain the data from Cboe or FRED under their terms.  Entry `fredvixcls` of `refs.bib`.

These notes describe the terms as I found them; they are not legal advice, and the terms of each source as
published by its owner govern.
