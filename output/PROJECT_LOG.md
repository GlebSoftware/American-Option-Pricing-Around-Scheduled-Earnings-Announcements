# Project log

The working log of the paper project, kept during the work as `output/STATUS.md` and copied here as a record
of what was run, checked and changed; times are UTC.  The author's list of remaining tasks is left out of
this copy.  Paths are relative to the paper folder, whose layout this repository mirrors (`../Release/` is
the folder next to it in which the arXiv bundle and this repository were prepared).  The reproducible record
is `output/build_manifest.json` with `output/spec_freeze.json`; `code/README.md` documents the scripts.

## Final checks (16 October 2026, 00:10-00:55 UTC)

* *Paper.*  `sections/B_numerics.tex` (Appendix B) now says that the earlier independent implementation is included
  in `code/reference/` of the public repository (it said that the implementation was not public).  Official build
  of 00:15:51 UTC: 150 pages, no error or warning; a word diff against the build of 15 October, 22:52 UTC changes
  page 98 only, by this sentence; no number changed.  `paper.pdf` is that build (sha256 `fdd13581d845a2e7...`); the
  arXiv bundle was rebuilt from it and compiled again.
* *Line ends.*  184 text files have CRLF line ends, 7 both kinds, the rest LF, and the sha256 values recorded in the
  paper, in `output/` and in `data/raw/MANIFEST*.json` are those of these bytes.  `.gitattributes` now holds
  `* -text`, so Git stores and checks out every file byte for byte.  With the earlier `* text=auto`, a test clone
  with Linux settings differed from the folder in 191 files, among them `tables/exante_forecasts.tex`, whose sha256
  is the one published in `output/exante_hash.txt`; with the new rule, test clones with Linux and with Windows
  settings were identical to the folder, and the spec hash of the pricing files in them is the frozen
  `b5ed8104f847...`.
* *Checks on a fresh copy of the repository.*  `pytest code/tests`: 124 passed.  `build_all.py --list` and
  `--dry-run`: exit 0.  `--check --only tests,verify_core,verify_scheduled,rates,recent_summary,estimate_mc_tables,
  exante_stamp,front_macros,latex`: exit 0 in 10.7 minutes, every stage reproduced.  `--check --only coverage` with
  the paper's options file: every count and date equal; two means of `output/coverage_stats.json` differ in the
  sixteenth and seventeenth significant digits (DuckDB sums in parallel), so the stage reports `DIFFERS`.  Both
  reference scripts of `code/reference/` run as documented.  `CITATION.cff` passes the CFF 1.2.0 schema.
* *Options database.*  The DoltHub commit of the state of 22 April 2025 is `o5bhrr6g6a5mhg77mvanq19eo84d8pmq`
  ("option_chain 2025-04-22 update"); four chains queried `AS OF` it have the row counts and the sums of bid, ask
  and vol of the paper's file.  `data/external/README.md` gives the export from that commit.

## arXiv bundle (15 October 2026, evening; done)

Target folder `../Release/arXiv/` (next to the paper folder): `arxiv_source/` (main.tex, sections/, tables/, the
figures that `build/main.fls` lists, main.bbl from `build/`, every LaTeX comment stripped),
`arxiv_submission.zip` (the folder's contents, main.tex at the root), `arxiv_metadata.txt`; the PDF copied to
`../Release/Alikhver_2026_American_Option_Pricing_Around_Earnings.pdf`.  Source of the bundle: the official build
of 22:52 UTC (150 pages; no source file newer than `build/main.pdf`).  Used by the build: all 20 files of
`sections/`, all 68 of `tables/`, 19 of the 20 figures (`fig_res_premium.pdf` is not included by any section).
Floats (from `build/main.aux`): 19 figures, 56 tables, 1 algorithm.  The title page prints `\today`, so a compile
on arXiv prints the date of arXiv's compile.

* *Done (23:05 UTC).*  `arxiv_source/`: 109 files (main.tex, main.bbl, 20 sections, 68 tables, 19 figures), LF line
  ends.  Comments stripped from every `.tex`: 339 comment-only lines removed (blank lines kept, so paragraph breaks
  are unchanged); 721 inline comments after white space removed with that white space; 2,500 inline comments right
  after text (mostly the `\newcommand{...}{...}% source` lines of the macro files) cut to a bare `%`, so the line end
  still gives no space; no `\%`, URL or verbatim content touched (there is no verbatim content).  Zip: 109 members,
  main.tex at the root, equal to the folder byte for byte, no `.bib`.
* *Zip test (23:06 UTC).*  Unzipped into a fresh temporary folder, `pdflatex -interaction=nonstopmode` three times,
  no BibTeX: exit 0 each time; the third log has no error, no LaTeX or package warning, no undefined or multiply
  defined reference or citation, no rerun request, no missing file, no overfull or underfull box (the same as the
  official log); 150 pages; the files read equal the 109 bundle files with the exact case of their names (arXiv's
  file system is case-sensitive); `fitz` text of all 150 pages identical to `build/main.pdf`.  Temporary folder
  deleted.  Scan of every zip member (the figure PDFs: metadata, page text and every object and stream): none of the
  forbidden terms of the binding rules, no personal or temporary path, no `TODO`, no `<<` (outside PDF dictionary
  syntax).
* *Metadata (23:08 UTC).*  `arxiv_metadata.txt`: title; author; the abstract as one line of plain ASCII text
  (every macro replaced by its value from the macro files, $2.3\times10^{-5}$ written `2.3 x 10^-5`, dashes as
  hyphens), checked against the rendered abstract on page 1 of `build/main.pdf`, 1,916 characters (limit 1,920);
  comments "150 pages, 19 figures, 56 tables. Code and data: <repository URL>"; primary q-fin.CP, cross-lists
  q-fin.PR, q-fin.ST; MSC 91G20, 91G60, 65M06, 65M12, 45K05; JEL C63, G13, C58 (arXiv has no JEL field); a note
  on the two license options.  `build/main.pdf` copied to
  `../Release/Alikhver_2026_American_Option_Pricing_Around_Earnings.pdf` (same sha256, `1cd702cb...`).  A scan of
  every file under `../Release/` found only two false positives in the PDF (the text extraction of the matrix block
  $A_I$ of Appendix A, and the kerned author name in a content stream).
* Rebuild the bundle after any change of the paper: new official build first, then the bundle (same rules: the
  files of `build/main.fls`, comments stripped, the zip test above).
* *Superseded on 16 October, 00:16 UTC:* PDF and bundle rebuilt after the fix of `sections/B_numerics.tex` (see
  "Final checks" above).

## Review round of 15 October 2026 (eight fix groups, then the rebuild)

The findings of the review were worked through in eight groups (front matter and discussion; model, pricing and
method; verification; estimation; data; results; bibliography; code release).  The rebuild then applied the edits
that the work on one group required in the files of another, re-ran every statement check and built the paper.

* **Frozen code.**  Amendments after the data correction, all non-numerical: 12:42:09 UTC (kousej package release:
  portable paths and interfaces), 12:45:56 UTC (bug fix of the ex-ante block of `recent_price.py`, non-numerical
  text of both scripts), 14:20:08 UTC (docstrings: the reflected announcement kernel gives E[e^Z]E[e^-Z]; stability
  of the explicit jump treatment; `KOUSEJ_DUCKDB_*`; default `--workers`; usage lines), 18:24:05 UTC (American
  spelling of docstrings and comments in `kousej/__init__.py`, `bench.py`, `cos.py`, `data.py` and
  `results_price.py`).  After each code amendment both samples were re-priced (`build_all.py --only
  price_dev,price_holdout,price_assemble --workers 8`, 17 min each on an idle machine): `results_priced.parquet` is
  byte-identical to the file priced after the data correction (sha256 458079acca4883fe... in every input-hash
  record since 01:53:13 UTC), `results_events.parquet` differs only in `runtime_s`.  Input hashes recorded again
  at 17:58:16 and 18:50:28 UTC (`results_inputs.py --record`, now also listing `data/derived/premium_events.parquet` as an analysis
  input); `--verify`: pass.  `frontmatter_macros.py` checks both facts (the reasons of the code amendments, one
  sha256 of the priced quotes since the data correction).
* **New script outputs** (post-freeze, labeled exploratory in the text and the outputs; no reported verdict
  changed): `results_analysis.py` adds a Gaussian announcement law with Kou-SEJ-P's diffusion-corrected variance
  (pseudo-model `Gauss-P`; the holdout gap between DJ-hist and Kou-SEJ-P is mostly variance, 0.40 of 0.49 IV points),
  delta bins at the at-the-money implied volatility of the expiration (the in-the-money RMSE of Kou-SEJ-Q falls from
  6.36 to 4.52 in the holdout and stays the largest bin), the premium ratio on the trading clock in Panel A of Table
  res-premium and as two P8 components reported and not counted (verdicts unchanged); the VIX tercile rows of Panel A
  (a repeat of Table est-premium) were dropped.  `results_text_macros.py` parses the analysis of the first holdout
  pricing from `output/results_analysis_log.txt` for deviation (viii): before the correction the holdout common
  sample had 5,504 events and 87,502 quotes; the three SSD holdout announcements (14 quotes) joined it because the
  corrected sigma_HV of the two SSD announcements of 2021 made their Kou-SEJ-P law defined; no logged RMSE moved by
  more than 0.01, verdicts and model confidence sets unchanged (each fact checked).  `verify_scheduled.py` records
  the action of the actual reflected kernel on e^x (1.012608 = E[e^Z]E[e^-Z]; was 1.116934, a wrong formula).
  `estimate_firms.py` (G4): trading clock, announcement-week clusters, two placebo decompositions, firm-matched AIC
  simulation, `tables/est_premium_ts.tex`, `data/derived/premium_events.parquet`.  `sample_timing.py` (G5): the
  announcements without a timing flag.  `recent_postfreeze.py`, `exante_stamp.py` (G6).
* **Code hygiene.**  `verif_macros.py`, `results_text_macros.py` and `frontmatter_macros.py` do their work in
  `main()` (importing them does nothing; outputs byte-identical); `data_recent.py` creates its folders in
  `ensure_dirs()`; usage lines say `python`; `verify_*.py` print paper-relative paths; `verif_env.py` records the
  interpreter's file name only; the absolute paths in `output/recent_price_log.txt` were made relative;
  `data_tables.py` takes the symbol list from `coverage.parquet` (the database, when present, is a cross-check);
  `sample_events.py` caches the ATM half-spreads (`data/derived/cache_sample_events/`) and `sample_quotes.py` the raw
  chains of its re-derivation check; `code/tests/test_compile.py` compiles every file with warnings as errors;
  British spellings removed from code and docs.  `build_all.py`: stages `recent_postfreeze`, `exante_stamp`,
  `sample_timing`; `verif_macros` after the pricing stages; declared inputs and outputs completed; the console
  output of `recent_price.py` is appended to `output/recent_price_log.txt` (`tee`).

* **Rebuild, finishing pass (15 October, 22:00-22:35 UTC): final check results.**
  * *The interrupted check.*  The light `--check --workers 4` of 19:49 UTC was cut off during `data_tables` (no
    `checks` record was written).  `--check` backs up, before each stage, the stage's declared outputs and the whole of
    `tables/`, `figures/` and `output/` into a folder `kousej_check_*` of the system temporary folder and restores
    them in a `finally` block; the network loss killed the process before that block ran, so the backup of
    `data_tables` was left there.  The six `data_tables` outputs on disk equalled that backup byte for byte with the
    same modification times, and the three folders equalled its full-folder copy: the stage was killed before it
    wrote anything.  The leftover backup was deleted.  Stages that had finished before the cut: `tests` (120 passed,
    4 skipped: the bitwise comparison with the reference implementation), `verify_core` (reproduced; only
    `verif_timing.tex`, logs, run-time fields and PDF creation dates differ), `rates`, `ohlcv_compare` (identical,
    `tables/data_parity_check.tex` included), and `verify_scheduled`, reported "differs" only in the first comment
    line of the joint tables `verif_temporal.tex` and `verif_calls.tex`, which named the script that wrote them last.
    Fixed: both writers now put the same line (`verify_common.JOINT_GENERATOR`); the two tables were re-rendered from
    the JSON files (only line 1 changed).
  * *`--check --from data_tables --workers 4`* (22:06-22:19 UTC, 21 stages, exit 2).  Reproduced (byte-identical, or
    identical except creation dates of PDF figures, time stamps, run-time fields, logs and the order of the 30 symbol
    candidates): `data_tables` (`data_coverage.tex` and `data_notes.md` byte-identical), `recent_summary`,
    `recent_history`, `sample_events`, `sample_quotes`, `data_sample_tables`, `estimate_mc_tables`, `estimate_firms`,
    `price_checks`, `price_assemble` (both parquet files byte-identical), `inputs_verify` (pass), `verif_macros`,
    `recent_postfreeze`, `sample_timing`, `text_macros`, `estimate_text`, `amcal_analyze`, `front_macros`, `latex`
    (150 pages, no error, undefined reference or citation, overfull box or float too large).  Differed, with reasons:
    `exante_stamp` (the `source` field of a record of `output/exante_stamp.json` grew on every run because a stored
    record's joined sources were not split before de-duplication; fixed in `exante_stamp.py`, macros unchanged) and
    `analysis` (`output/results_summary.json` on disk was written at 17:58:31 UTC, before the amendment of 18:24:05,
    the re-pricing after it and the input-hash record of 18:50:28: its input hashes, amendment list and script hash
    were out of date; every `res_*` table, `results_macros.tex` and `results_event_metrics.parquet` byte-identical).
  * *Real runs* (22:20-22:26 UTC): `results_analysis.py` (rewrote `results_summary.json`; only provenance fields
    changed), then every statement check, all passing: `verif_macros.py`, `data_sample_tables.py` (25 of 25),
    `recent_postfreeze.py`, `exante_stamp.py`, `sample_timing.py` ("all statements hold"), `results_text_macros.py`,
    `estimate_text.py`, `results_amcal.py --stage analyze`, `frontmatter_macros.py` ("every statement holds");
    `results_inputs.py --verify`: pass; `pytest code/tests`: 120 passed, 4 skipped.  Every table and figure equals
    its earlier version except the comment line of `front_macros.tex` and `results_text_macros.tex` that names the
    generation time of `results_summary.json`, and the creation dates of the four `fig_res_*` figures; no number
    changed.  A second run of `exante_stamp.py` changed only `generated_utc` (now idempotent).
  * *Confirmation* `--check --only verify_scheduled,exante_stamp,analysis,sample_timing,text_macros,front_macros`
    (22:27-22:32 UTC): exit 0, every stage reproduced (the joint tables now byte-identical).
  * *`build_all.py`*: `sample_timing` and `recent_postfreeze` added to the statement-check stages (the advice printed on
    a failure), as `code/README.md` lists them.
  * *Official build* `latexmk -pdf -interaction=nonstopmode -outdir=build main.tex` (22:26 UTC): 150 pages, 0 errors,
    no LaTeX or package warning, no overfull or underfull box, no undefined or multiply defined reference or
    citation, no float too large; BibTeX 0 warnings.  PDF text scan: no `??`, `<<`, `nan`, or printed macro name (the
    only hits are the words "inf" and "undefined" in the text).  `build_rebuild0`, `build_rebuild1`, `build_rebuild2`
    deleted (no other `build_*` folder).
  * *Page map* (`build/main.pdf`, 150 pages; the page on which each part begins, most of them mid-page): title and
    abstract p. 1; 1 Introduction p. 1; 2 Model p. 6; 3 Pricing problem p. 9; 4 Numerical method p. 12;
    5 Verification p. 18; 6 Estimation p. 30; 7 Data p. 39; 8 Results p. 44; 9 Discussion and limitations p. 60;
    10 Conclusion p. 68; Acknowledgments, Funding, Disclaimer, Data and code availability p. 69; References pp.
    70-75.  Appendices: A (proofs) p. 75; B (implementation and further verification) p. 81; C (estimation) p. 98;
    D (data) p. 116; E (ex-ante prices) p. 129, its Table 40 on p. 130; F (additional empirical results) p. 129, to
    the last page, 150.  Main text pp. 1-69.
  * *Text scans.*  No mention of the forbidden terms in `sections/`, `code/`, `output/`, `tables/`, `refs.bib`, the
    README files, `PLAN.md` or this file (the only hit, `USER_AGENT` in `kousej/data.py`, is the HTTP header); no
    temporary-folder path and no absolute personal path (the build log writes the home folder as `~`).
  * *Still open* (unchanged): the heavy stages show "code changed" or "inputs changed" in `--list` (the
    non-numerical amendments of `kousej/` and the input-hash record appended to `spec_freeze.json` after the
    re-pricing); `build_all.py --adopt` records their current files so that `--skip-heavy` can skip them.

* **Regression read of build/main.pdf (15 October, 22:40-23:00 UTC, after the rebuild).**  The whole PDF (150 pages)
  was read against the fix list.  Problems found and fixed: (1) Section 6.3, Appendix C.3 and C.16 refer to rows
  "simulated" of Table est-moves, Panel C, whose row is labeled "DE picks if truth DE / Gaussian (%)" with a
  dagger; (2) Section 7.2 says "nine European models" (the nine models include the American CRR-HV; same wording
  in the docstring of `sample_timing.py` and in `output/results_notes.md`, written by `results_analysis.py`);
  (3) Section 5.6: the sentence `\VerProdProvenance` ("It was computed ...") follows "One solve takes about 0.04
  seconds", so "It" reads as the solve (`verif_macros.py`); (4) Section 8.10: "itself ... itself" in one sentence
  and "that reference" without a referent; (5) `refs.bib` dolthubstocks lists tables ohlcv and dividend, while the
  availability statement and Section 7.3 also use the split table; (6) Appendix E places `output/exante_hash.txt`
  in the replication archive only, while the file is part of the code repository too.  Checked and in order:
  every table and figure reference names the right appendix; acknowledgments; availability statement and both PDF
  links (exact repository URL); Appendix E times, hashes and superseded version (equal to
  `output/exante_stamp.json` and the sha256 of the files); no duplicated paragraph; the figure glyphs that text
  extraction garbles (Figures 17-19) render correctly.
  * *Fixes.*  (1) `sections/06_estimation.tex`, `C_estimation.tex` (two places): "the row of Panel C marked
    $\dagger$".  (2) `07_data.tex`: "Over the nine models of the common sample"; the docstring of
    `sample_timing.py` and the two notes lines of `results_analysis.py` ("nine models (eight European, one
    American)").  (3) `verif_macros.py`: `\VerProdProvenance` now begins "The grid study was computed ..." (both
    branches).  (4) `08b_recent.tex`: "uses the at-the-money volatility of the third expiration and so remains a
    reference fitted to the evaluated expiration"; "against ... points for the reference Mkt-ATM".  (5) `refs.bib`
    dolthubstocks: tables ohlcv, dividend and split.  (6) `E_exante.tex`: `output/exante_hash.txt` "of the code
    repository and of the replication archive".
  * *Re-runs.*  `verif_macros.py`; `results_analysis.py` (92 s; checks pass; every `res_*` table,
    `results_macros.tex`, `results_event_metrics.parquet` and `results_priced.parquet` byte-identical; changed:
    `results_notes.md` wording, `results_summary.json` provenance, the log, PDF creation dates of the four
    `fig_res_*`); statement checks all pass: `data_sample_tables.py` (25 of 25), `exante_stamp.py` (only
    `generated_utc` changes), `sample_timing.py` ("all statements hold"), `results_text_macros.py`, `estimate_text.py`
    ("all hold"), `recent_postfreeze.py`, `results_amcal.py --stage analyze`, `frontmatter_macros.py` ("every
    statement holds"); `results_inputs.py --verify`: pass; `pytest code/tests`: 120 passed, 4 skipped.
  * *Build.*  `latexmk -pdf -interaction=nonstopmode -outdir=build main.tex`: 150 pages, no error, no LaTeX or
    package warning, no overfull or underfull box, no undefined reference or citation, no float too large; BibTeX 0
    warnings; page map unchanged.  A word diff of the PDF text before and after shows only the edits above (no
    number changed).  PDF text scan: no `??`, `<<`, `nan` or printed macro name.  Forbidden-term and
    temporary-path scans: clean.
  * *Confirmation.*  `build_all.py --check --only verif_macros,analysis,...` (22:54 UTC): `verif_macros` identical;
    `analysis` stopped as "wrote undeclared files" only because this file (`output/STATUS.md`) was edited during the
    stage (the copy the check set aside in `build/check_undeclared/` was deleted afterwards).  Re-run without edits,
    `--check --only analysis,sample_timing,text_macros,front_macros` (22:56-22:59 UTC): exit 0, all four stages
    reproduced (only run records, time stamps and PDF creation dates differ).

## Final state (15 October 2026)

### Done

* **Paper.**  Every section and appendix exists (00-10, 08b, A-F, availability) and `main.tex` compiles with
  `latexmk -pdf main.tex`.  Every number in the text is a macro or a table written by a script
  (`tables/*_macros.tex`, `tables/*.tex`, `figures/*.pdf`); the scripts that write macros also check the
  statements the text makes in words and stop if one no longer holds.
* **Verification** (Section 5, Appendix B): `verify_core.py`, `verify_scheduled.py`, `verif_env.py`,
  `verif_macros.py`; package tests `code/tests` pass.
* **Data and sample** (Section 7, Appendix D): raw downloads frozen in `data/raw/` (retrieved 13 October 2026, see
  `MANIFEST.json`, `MANIFEST_recent.json`); derived files in `data/derived/`; the spot-consistency screen of
  `sample_events.py` (a post-freeze data-error correction, recorded as an amendment in `spec_freeze.json`).
* **Estimation** (Section 6, Appendix C): `estimate_mc.py` (full Monte Carlo run), `estimate_firms.py`,
  `estimate_text.py`.
* **Main study** (Section 8): pricing frozen on the development sample (`spec_freeze.json`; spec hash
  b5ed8104f847 after the non-numerical amendments of 15 October, see "Review round" below), both samples priced,
  re-priced after the data correction and re-priced after every later code amendment with byte-identical prices,
  `results_inputs.py` input-hash records, `results_analysis.py` with every pre-registered test P1-P8 reported
  (failures included), `results_text_macros.py`.  Post-freeze, labeled exploratory: `results_amcal.py` (consistent
  American calibration).
* **Recent announcements and ex-ante forecasts** (Section 8, Appendix E): `recent_price.py`; the ex-ante table and
  its sha256 in `output/exante_hash.txt`.
* **Reproducibility**: `code/scripts/build_all.py` (the whole chain in order; offline unless `--refresh-raw`;
  `--list`, `--check`, `--skip-heavy`, `--only`, `--from`, `--fast`, `--adopt`), with `output/build_manifest.json`
  and `output/build_log.txt`; `code/README.md` documents every script.  Latest `--check` results: the finishing
  pass of the review round above (earlier run: "Reproducibility check" below).
* **Availability statement** (`sections/availability.tex`): retrieval dates from the manifests (macros), the
  public GitHub repository, and a replication archive (frozen derived inputs, pre-registration, freeze record,
  ex-ante hash) to be deposited at Zenodo with its DOI in a later version.  `refs.bib`: the five data entries carry
  "retrieved 13 October 2026".

### Open technical items (not blocking)

* The FD grid study in `output/results_price_checks.json` (`results_price.py --fd-check`) was refreshed on the
  corrected inputs (05:59 UTC) and reproduced, apart from timings, at 11:34 UTC on 15 October; Section 5.6 quotes it
  through `verif_macros.py`.
* `tables/sample_funnel.tex`, `sample_summary.tex` and `data_coverage.tex` are now written with placement `[tbp]`;
  the local wrappers (`\VerFloatAnywhere`, `\EstFloatAnywhere`, `\DataFloatAnywhere`) remain only for the tables
  that their scripts still write as `[t]` (verif_cos, verif_sej_american, verif_sej_models, verif_bs, verif_highvol,
  verif_sign, verif_sej, verif_timing, est_delaw, est_threshold, est_mle, est_twoexp, data_parity_check).  The
  float-placement parameters are set in the `main.tex` preamble.  `tables/verif_american.tex` was re-laid out (Panel B side by side; one page) by
  `verify_core.py --tables-only` without changing any number, and a full re-run of `verify_core.py` reproduces it
  byte for byte.
* `output/symbol_transitions_candidates.json` (data_tables.py) lists its 30 candidates in database order, which can
  change between runs; the set is the same.
* `tables/amcal_macros.tex` holds about 5,000 generated macros of which the text uses about 50 (compiles fine).

### Reproducibility check

`build_all.py --check --workers 4` on 15 October 2026 (03:12-03:22 UTC, 22 light stages, 9.9 min; seven stages
re-checked after the comparison learned to ignore run-time lines, ISO time stamps in text and list order).  Every
light stage reproduced the files on disk; every output was restored afterwards.  Details (`output/build_log.txt`,
`output/build_manifest.json` under "checks"):

* `tests`: 69 passed.  `verify_core`, `verify_scheduled`: the nine verification tables byte-identical except
  `verif_timing.tex` (wall-clock timings); figures identical except the PDF creation date; JSON identical except
  run-time fields.  `verif_macros`, `rates` (from the frozen raw files, no download), `ohlcv_compare`:
  byte-identical.
* `data_tables`: table byte-identical; `symbol_transitions_candidates.json` holds the same 30 candidates in
  another order.  `recent_summary`, `recent_history`: identical except time stamps.
* `sample_events`: the four parquet files (events, sample_expirations, sample_calendar_clean, spot_screen)
  byte-identical.  `sample_quotes`: `sample_quotes.parquet`, `sample_weekly.parquet`, both tables and the macros
  byte-identical (quotes from the per-year cache).  `data_sample_tables`: the eight tables and macros byte-identical.
* `estimate_mc_tables`, `estimate_firms`: every table, macro file and parquet byte-identical.
* `price_checks`: every development check identical.  `price_assemble`: `results_priced.parquet` and
  `results_events.parquet` byte-identical when re-assembled from the 101 chunks of spec hash 9add41f09af4; the
  summary JSON differs only in time fields and in the number of freeze amendments it records (3 when it was
  written, 4 now: the input-hash record was appended after it).  `inputs_verify`: pass.
* `analysis`: the 14 `res_*` tables, `results_macros.tex` and `results_event_metrics.parquet` byte-identical.
  `text_macros`, `estimate_text`, `front_macros`: the macro files byte-identical.  `amcal_analyze`: `res_amcal.tex`
  and `amcal_macros.tex` byte-identical (the JSON's count of macro names checked for clashes grew because other
  macro files grew).  `latex`: compiled without errors.
* Not re-run (heavy): `coverage`, `parity`, `estimate_mc`, `price_dev`, `price_holdout`, `recent_price`,
  `amcal_price`, `amcal_check`, `verif_env`.  Their current files are recorded in the manifest as *adopted*, with a
  note naming any code file written after the oldest output (`estimate_mc.py`, edited after the last Monte Carlo
  run, whose tables `--tables-only` reproduces byte for byte; `results_amcal.py`; `kousej/plotting.py` for the
  coverage files; `verify_core.py` for `verif_env`, a change of the American table layout only).
  `price_fd_check` is not adopted: its FD grid study predates the data correction, so `--skip-heavy` re-runs it.

### Integration check (15 October 2026, after the edits of the data fix, the American calibration, the front matter, the reproducibility work and the restructuring)

* Official build `latexmk -pdf -interaction=nonstopmode -outdir=build main.tex`: 130 pages, no LaTeX or package
  warning, no overfull or underfull box, no undefined or multiply defined label or citation, BibTeX without
  warnings.  Main text pp. 1-59 (Acknowledgments p. 59, Disclaimer and availability p. 60, References pp. 60-64),
  Appendices A-F pp. 65-130.
* Statement checks all pass: `verif_macros.py`, `results_text_macros.py`, `estimate_text.py`,
  `data_sample_tables.py` (25 of 25), `frontmatter_macros.py`, `results_amcal.py --stage analyze` (21 of 21);
  `results_inputs.py --verify`: pass; `pytest code/tests`: 69 passed.  Re-running `results_analysis.py` reproduced
  every `res_*` table and `results_macros.tex` byte for byte, apart from the two changes below.
* Text aligned across these edits: Section 8 deviation (ii) now says a development firm had at most eight
  announcements (not eight past ones; Section 6 states at most seven prior ones per event); deviation (v) and the
  notes of Table res-predictions (written by `results_analysis.py`) no longer say that no price changed after the
  verdict rules were fixed, but that no model or setting changed and that the one re-pricing applied the frozen code
  to corrected inputs; the conclusion and Section 8 now say that the code and the pre-registration will be released
  and archived, as the availability statement does; the Discussion names the appendix of every appendix float it
  cites, and Appendix F points to the Discussion's reading of the over-priced in-the-money puts;
  `output/results_notes.md` (section 8) now carries the qualification of the post-freeze American calibration; the
  comments of `results_text_macros.py` and `results_amcal.py` name `sections/F_results.tex`, where part of the
  statements they check now stand.  The predictions table's first column is set ragged right (removes an underfull box); long URLs may
  stretch in the bibliography (`\Urlmuskip`); the float-placement parameters moved from `sections/02_model.tex` to
  the `main.tex` preamble (same output).
* `build_all.py`: the log names the system temporary folder `<TEMP>` instead of its local path (applied to the
  existing `output/build_log.txt` as well); `output/results_amcal.json` is volatile for the heavy stages
  `amcal_price` and `amcal_check`, because the light stage `amcal_analyze` rewrites it in every build; both stages
  re-adopted after the comment edits of `results_amcal.py` and `results_analysis.py`.  Known limitation: `amcal_check`
  lists `output/results_summary.json` as an input, whose time stamp changes in every build, so `--skip-heavy`
  re-runs that stage (a few minutes).

### Code release (15 October 2026)

* **Portable code.**  The options database is found by `kousej.data.options_db_path()`: the environment variable
  `KOUSEJ_OPTIONS_DB` (the earlier `KOUSEJ_OPTIONS_PARQUET` still works), else
  `data/external/options_chain_04_22_2025.parquet`, else the file next to the paper folder (this machine's layout,
  so nothing has to move).  `build_all.py` uses the same rule and passes the resolved path to every stage; no
  absolute personal path is left in the code, `PLAN.md` or `output/build_log.txt` (the log now writes the paper
  folder as `.`, the home folder as `~`, the interpreter and package folders as `<python>` and `<site-packages>`).
  Importing `kousej.data` creates no folder (`ensure_dirs()`, called by `code/scripts/_bootstrap.py`).
* **Package fixes** (amendment of 12:42:09 UTC in `output/spec_freeze.json`, no number changed): `Grid(x_center=...)`
  within one step of the strike no longer collapses the domain; `FDResult.price/delta/gamma/theta` raise outside the
  grid instead of extrapolating and return a float only for a scalar; SQL literals of numpy scalars; keyword forms
  `bs_price_vec`, `bs_vega_vec`, `bs_delta_vec`, `implied_vol_vec`; `dj_decompose` documents its convention for an
  inverted term structure (`return_var=True`); docstrings of every public member.  The two scripts of the freeze were
  amended separately at 12:45:56 UTC (ex-ante block of `recent_price.py`, non-numerical text).
* **Confirmation.**  Both samples were re-priced under the resulting spec hash 89a015b9f64c (`build_all.py --only
  price_dev,price_holdout,price_assemble --workers 8`, 64 min): `results_priced.parquet` is byte-identical to the file
  priced under 9add41f09af4, `results_events.parquet` identical in every column except `runtime_s` (seconds per
  event), `results_price_summary.json` identical except the spec hash and the amendment count.  The input hashes were
  recorded again (`results_inputs.py --record`, 13:58:22 UTC); `--verify`: pass.  A run of `recent_price.py` in a
  temporary copy reproduced `recent_priced.parquet` byte for byte.  `verify_core.py` and `verify_scheduled.py`, run
  with the new and with the previous solver behavior on the same scripts, wrote identical tables and JSON.  Tests:
  78 passed with the reference implementation (`KOUSEJ_REFERENCE_DIR`), 74 passed and 4 skipped without it.
* **Build.**  `build_all.py` exit status: 0 ok, 1 failure (also under `--keep-going`; missing script, input or options
  database; pricing guard; a write a stage does not declare), 2 `--check` differences; the log ends with
  ` -- FAILED (...)` or ` -- DIFFERS (...)`.  A missing declared input stops the stage with the stage that writes it;
  the statement-check advice is printed only for the statement-check stages; the spec hash of the stale-chunk guard
  comes from `results_price.spec_hash()` itself.  `--check` restores the declared outputs also after an
  interruption; a file that changes without being declared fails the stage and is left in place (its earlier
  version is kept in `build/check_undeclared/`), because another process may have written it.  `--verify-files`
  compares the files on disk with the sha256 the manifest records (for an unpacked data archive).
* **Repository files.**  `README.md` (root), `requirements.txt` (the tested versions), `code/pyproject.toml`
  (`pip install -e code`), `CITATION.cff`, `.gitignore` (data, caches, build folders and the working notes stay out),
  `.gitattributes`; `code/README.md` has sections on installation, LaTeX packages, the data tiers and how to obtain
  the options database.  No `LICENSE` yet (added with the repository folder, last section).
* **Open.**  (a) The heavy stages whose code changed (`coverage`, `parity`, `estimate_mc`, `recent_price`, `amcal_price`, `amcal_check`, `price_fd_check`) show "code changed" in `--list`; run `build_all.py --adopt` (or re-run them) so that `--skip-heavy` can skip them.  (b) The old
  chunks of spec hash 9add41f09af4 remain in `data/derived/_results_chunks/` (unused); the archive needs only those
  of the current hash.  (c) The bitwise comparison with the reference implementation runs only with
  `KOUSEJ_REFERENCE_DIR` set (the `tests` stage of `build_all.py` skips it otherwise; since 23:10 UTC the reference
  is in `code/reference/`, where the tests find it).  (d) Done in the rebuild: the Discussion's sentence on the later edits of frozen files and its check in `frontmatter_macros.py` were revised together.

## GitHub repository folder (15 October 2026, evening; done)

Target `../Release/American-Option-Pricing-Around-Scheduled-Earnings-Announcements/` (no git run there; the author
commits and pushes).  Progress notes, newest last:

* *23:10 UTC.*  The reference implementation (`kou_imex_reference.py`, `kou_scheduled_jump.py`, written before
  the package) copied to `code/reference/` of the paper folder and of the repository folder, with only comments,
  docstrings and printed text changed (interpreter path, British spellings, wording of the unverified Toivanen values; the constant
  `RECALLED_TOIVANEN_AMERICAN_PUT` renamed `UNVERIFIED_TOIVANEN_AMERICAN_PUT`).  `code/tests/conftest.py` looks for
  it in `KOUSEJ_REFERENCE_DIR`, then `code/reference/`, then `code/tests/reference/`; `pytest code/tests` in the paper
  folder: 124 passed (the four bitwise tests included).  Open: `sections/B_numerics.tex` still says the reference
  implementation "is not part of the public repository, so the comparison is skipped there" (not edited, because
  the arXiv bundle is built from the current `build/main.pdf`).  *Fixed on 16 October, 00:15 UTC:* the sentence
  now reads "that implementation is included in \path{code/reference/} of the public repository"; the paper
  (`paper.pdf`, 150 pages, only page 98 changed) and the arXiv bundle were rebuilt and tested.
* *23:28 UTC.*  Repository folder filled: `main.tex`, `sections/`, `tables/`, `figures/`, `refs.bib`, `PLAN.md`,
  `.gitattributes`, `code/` (no caches), `data/raw/` (all files, with the API caches), `output/` (all but
  `STATUS.md`, `INSTALLS.md` and `estimation_mc_chunks/`; in the copy of `build_log.txt` the TeX folder is written
  `<tex>`), `paper.pdf` (= `build/main.pdf` of 22:52 UTC).  New there: `README.md`, `LICENSE` (MIT), `CITATION.cff`,
  `requirements.txt`, `.gitignore`, `data/README.md` (sources and terms: the four DoltHub databases are CC BY-SA 4.0
  by their `LICENSE.md`, checked through the SQL API; FRED VIXCLS is Cboe data), `data/external/README.md`,
  `data/derived/README.md`.  `code/README.md` (here and there): the repository now holds `data/raw/` and
  `code/reference/`; the tier table corrected after a `--check --only` run in a temporary copy of the repository
  folder (with the repository alone `rates`, `recent_summary`, `exante_stamp`, `front_macros` run; `verif_macros`
  and `text_macros` stop on missing derived inputs).
* *23:33 UTC, checks of the repository folder.*  `output/PROJECT_LOG.md`: this file with a new heading and preface,
  without the author's list of remaining tasks.  `pytest code/tests` there: 124 passed (bitwise tests included; with
  the reference removed they skip, and `code/tests/reference/` works as the fallback).  `build_all.py --list`: exit 0,
  writes nothing.  `latexmk -pdf -outdir=build_tmpcheck main.tex` there: 150 pages, no error or warning, BibTeX 0
  warnings, page text identical to `paper.pdf` (folder deleted afterwards).  `CITATION.cff` checked against the CFF
  1.2.0 keys and types.  2,545 files, 69.2 MB, the largest 2.5 MB (`data/raw/ohlcv_subset.parquet`); no file that the
  `.gitignore` rules would leave out; no `__pycache__`, build folder or temporary path.  Scan of every file (PDF text,
  metadata and bytes included) for the forbidden terms, personal paths and secrets: only a two-letter ticker symbol in
  a cached earnings response, matrix entries `a_i` in the PDF text and the company name "Victoria's Secret".  Open for the
  author: (1) the sentence of `sections/B_numerics.tex` on the reference implementation (above; fixed since); (2) `fred_VIXCLS.csv`
  is Cboe data, which FRED's notice says needs the owner's permission beyond personal use (`data/README.md`);
  (3) `CITATION.cff` gives `date-released: 2026-10-15`; change it if the push is later.
