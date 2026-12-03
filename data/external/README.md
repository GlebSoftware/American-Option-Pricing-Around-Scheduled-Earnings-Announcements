# The options database (not distributed)

The option quotes of the main study are the table `option_chain` of the public DoltHub database
[`post-no-preference/options`](https://www.dolthub.com/repositories/post-no-preference/options) (license CC BY-SA
4.0, see `data/README.md`).  The paper used one frozen parquet file of that table in its state of 22 April 2025.
The file is not in this repository: it is 1.3 GB, far above what GitHub accepts, and the maintainer of the database
distributes it.

| | |
|---|---|
| file name the code expects | `options_chain_04_22_2025.parquet` |
| rows | 79,614,858 |
| snapshot dates | 927, from 2019-02-09 to 2025-04-22 |
| symbols | 2,183 |
| columns | `date` (date), `act_symbol` (string), `expiration` (date), `strike` (double), `call_put` (`'Call'` or `'Put'`), `bid`, `ask`, `vol`, `delta`, `gamma`, `theta`, `vega`, `rho` (double) |
| size of the paper's file | 1,345,714,675 bytes |
| sha256 of the paper's file | `dcd18670efc9f43b741f6c4c39cc8978eb738e6b01728b371c4b9e3e9bb9ef9e` |

The row count, dates and symbol count are those of `output/data_summary.json` and `output/coverage_stats.json`; the
sha256 is recorded under `<options database>` in `output/build_manifest.json`.  The paper's file was made from two
CSV exports of the table: the export of 16 April 2025, written to parquet with DuckDB, followed (`UNION ALL`) by the
rows dated after 16 April 2025 of the export of 22 April 2025.  A new export of the same state holds the same rows,
but its bytes, and so its sha256, will in general differ: the snapshot dates and the row count identify the state.
Only `data_coverage.py`, `data_parity_spot.py` (they scan it), the download scripts `data_earnings.py` and
`data_ohlcv_subset.py` (symbol lists; run only with `--refresh-raw`) and, where their caches in the replication
archive are missing, `sample_events.py` and `sample_quotes.py` read the file; `data_tables.py` uses it as a
cross-check of the symbol list when it is present.

## Where the code looks for it

`kousej.data.options_db_path()` takes the first of

1. the path in the environment variable `KOUSEJ_OPTIONS_DB` (the earlier name `KOUSEJ_OPTIONS_PARQUET` is still
   honored);
2. `data/external/options_chain_04_22_2025.parquet`, that is, this folder;
3. `options_chain_04_22_2025.parquet` in the folder that contains the repository folder (the layout in which the
   paper was built).

`code/scripts/build_all.py` uses the same rule and passes the resolved path to every stage; a stage that needs the
file stops with a message naming the path when it is absent.  To see which path the code will use:

```
python -c "import sys; sys.path.insert(0, 'code'); from kousej.data import options_db_path; print(options_db_path())"
```

`.gitignore` keeps `data/external/*.parquet` out of Git.

## Route 1: a clone of the database (the whole table)

1. Install Dolt (<https://docs.dolthub.com/introduction/installation>) and clone the database into a folder
   outside the repository folder (`.gitignore` does not cover a clone).  The clone holds the full history of the
   live table, which has grown since 2025; check the size on the DoltHub page first.

   ```
   dolt clone post-no-preference/options
   cd options
   ```

2. The state the paper used is the commit `o5bhrr6g6a5mhg77mvanq19eo84d8pmq`, message `option_chain 2025-04-22
   update`, made on 23 April 2025; the next commit with an `option_chain` message is the update for 23 April 2025.
   The maintainer commits the table once per trading day, with messages of this form, so the clone shows it with

   ```
   dolt log --oneline | grep "option_chain 2025-04-22"
   ```

   On 16 October 2026 four chains queried at this commit (SPY on 2019-02-09, AAPL on 2024-01-19, TSLA on 2025-04-17,
   AAPL on 2025-04-22) had the same row counts and the same sums of `bid`, `ask` and `vol` as the paper's file.

3. Export that state up to 22 April 2025 as CSV into `data/external/` of the repository (several GB; `.gitignore`
   keeps `data/external/*.csv` out of Git).  In the clone folder, with `<repository>` the path of the repository
   folder (in Git Bash or the Command Prompt; the `>` of Windows PowerShell 5.1 would write the file as UTF-16):

   ```
   dolt sql -r csv -q "SELECT * FROM option_chain AS OF 'o5bhrr6g6a5mhg77mvanq19eo84d8pmq' WHERE date <= '2025-04-22'" > "<repository>/data/external/option_chain.csv"
   ```

   Then convert it with DuckDB, as the paper's file was made, by running this from the repository root (or write
   the parquet file anywhere and set `KOUSEJ_OPTIONS_DB` to it):

   ```python
   import duckdb
   duckdb.sql("""
   COPY (SELECT CAST(date AS DATE) AS date, act_symbol, CAST(expiration AS DATE) AS expiration,
                CAST(strike AS DOUBLE) AS strike, call_put, CAST(bid AS DOUBLE) AS bid, CAST(ask AS DOUBLE) AS ask,
                CAST(vol AS DOUBLE) AS vol, CAST(delta AS DOUBLE) AS delta, CAST(gamma AS DOUBLE) AS gamma,
                CAST(theta AS DOUBLE) AS theta, CAST(vega AS DOUBLE) AS vega, CAST(rho AS DOUBLE) AS rho
         FROM read_csv_auto('data/external/option_chain.csv'))
   TO 'data/external/options_chain_04_22_2025.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
   """)
   ```

   The casts give the column types of the paper's file (dates as `date32`, prices and Greeks as `double`).  The CSV
   can be deleted afterwards.

4. Check the state:

   ```python
   import duckdb
   print(duckdb.sql("""SELECT COUNT(*), MIN(date), MAX(date), COUNT(DISTINCT date), COUNT(DISTINCT act_symbol)
                       FROM 'data/external/options_chain_04_22_2025.parquet'""").fetchall())
   ```

   should print `79614858`, `2019-02-09`, `2025-04-22`, `927` and `2183`.  A stronger check:
   `python code/scripts/build_all.py --check --only coverage` (one to two minutes) scans the file again and
   compares `output/coverage_stats.json` with the version in the repository, then restores every file.  Every count
   and date must agree.  Run on the paper's own file (16 October 2026), the check ended with `DIFFERS` (exit status
   2) only because two means (`mean_zero_bid_share` of 2022 and 2023) changed in the sixteenth and seventeenth
   significant digits, since DuckDB sums in parallel; a new export can show the same.

Because the sha256 of a new export differs from the recorded one, `build_all.py --skip-heavy` treats the stages that
read the database as changed and re-runs them; their outputs, compared by `--check` or by the sha256 in
`output/build_manifest.json` (`build_all.py --verify-files`), show whether the state is the same.

## Route 2: the DoltHub SQL API (spot checks)

The database answers SQL over HTTPS without an account:

```
https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master?q=<URL-encoded SQL>
```

The response is JSON with the keys `schema`, `rows` and `query_execution_status` (`Success`, `RowLimit` or
`Error`); a call returns at most 1,000 rows, and a query that scans much of the table times out, so the whole table
(about 80,000 calls) cannot reasonably be fetched this way.  It serves to compare single chains with the file, for
example

```
SELECT * FROM option_chain AS OF 'o5bhrr6g6a5mhg77mvanq19eo84d8pmq'
WHERE date = '2024-01-19' AND act_symbol = 'AAPL' ORDER BY expiration, strike, call_put
```

(a symbol and a date per query take some seconds; a count over a whole date already times out).  The live table has
changed since 22 April 2025 (rows after that date, possibly revisions), so query the state of the paper with
`AS OF '<commit>'` after the table name, as above, with the commit of step 2 of route 1; the URL itself takes a
branch name (`master`), not a commit hash.  `kousej.data` contains the client the scripts use (`dolt_query`, with an
on-disk cache, retries and back-off); `data_recent.py` applies it to the live table for the recent study.
