# Recent-data collection notes (data_recent.py)

Generated 2026-10-15T18:18:35Z.

## Source and cadence

* DoltHub `post-no-preference/options` `option_chain` (live; the frozen parquet ends 2025-04-22). Snapshots are end-of-day quotes on trading days; weekends and holidays have no rows. The latest snapshot probed and found is 2026-10-12 (2026-10-13 was probed and empty at run time).
* Each (symbol, date) snapshot carries a handful of expirations (typically 4), so a full chain is 200-600 rows and almost always fits one 1,000-row page; pagination is still applied (ORDER BY expiration, strike, call_put LIMIT 1000 OFFSET k).
* NYSE calendar: pandas holiday rules (New Year's, MLK, Washington's Birthday, Good Friday, Memorial Day, Juneteenth, Independence Day, Labor Day, Thanksgiving, Christmas, observed per NYSE) plus the ad hoc closure(s) ['2025-01-09'].
* Rates: `rates.us_treasury` 1-month CMT on the snapshot date (available, used as r).

## Events

* Events in the index: 176; both legs captured: 165; no snapshot within 4 trading-day probes: 11; API failures: 0.
* Events with missing `when` (treated as after close and flagged `AMC_assumed`): 0.
* Events whose pre and post chains are identical (holiday-duplicate snapshot suspicion): 0.

* Events where the first candidate snapshot was missing and a later one was used:
  - AAPL 2026-04-30: pre `2026-04-30:192`, post `2026-05-01:0;2026-05-04:192`
  - PLTR 2026-05-04: pre `2026-05-04:192`, post `2026-05-05:0;2026-05-06:138`
  - MRNA 2026-02-13: pre `2026-02-12:0;2026-02-11:178`, post `2026-02-13:174`
  - MRNA 2026-05-01: pre `2026-04-30:168`, post `2026-05-01:0;2026-05-04:118`

* Calendar days from d_pre to the nearest expiration used: {8.0: 1, 11.0: 15, 13.0: 3, 14.0: 21, 15.0: 49, 16.0: 44, 17.0: 32}; share of nearest expirations falling on a Friday, by year: {2025: 1.0, 2026: 0.71}. The nearest expiration in the source is always about two weeks out (8-17 calendar days); in 2026 it is typically exactly 14 days after the snapshot and rolls with it onto non-Friday weekdays, which is consistent with a vendor constant-tenor series rather than a listed contract. Either way the event-week weekly is NOT in the data, so the straddle-implied move contains about two weeks of diffusion on top of the announcement jump.
* Events whose ATM call and put implied volatilities at d_pre differ by more than 5 points (parity tension from early-exercise premium, dividends, or stale quotes): 8 of 165; the reported ATM IV is the call/put average.
* Events where the pre-event nearest expiration is absent (or unusable) at d_post, so the post ATM IV is taken from the nearest expiration at d_post instead: 32 of 165.

* OHLCV cross-check: closes available for 165 of 165 events at d_pre; median |parity spot / close - 1| = 0.12%, max = 3.77%.

## Chain structure

* Quotes per (symbol, snapshot): median 146, min 44, max 216; expirations per snapshot: [3, 4].
* Expiration weekdays (quote-weighted): {'Friday': 45302, 'Thursday': 3314, 'Wednesday': 1398, 'Monday': 102} -- non-Friday expirations exist, so the nearest expiration is taken literally from the data rather than assumed to be a Friday.
* Duplicate (symbol, date, expiration, strike, call_put) rows within an event leg: 0.
* Rows with bid = 0: 495 of 50116; rows with ask < bid: 4.

## Universe

* Rule: a seed symbol is kept if it has >= 1 earnings_calendar event since 2025-05-01 and >= 1 option_chain row on 2026-10-09. Kept 31 of 40.
* Dropped: MSTR, ARM, SHOP, SNOW, RIVN, DKNG, AFRM, SOFI, SNAP.
* Ticker changes: none of the seed symbols changed ticker in the window as far as the calendar shows (SQ -> XYZ is not in the seed list).

## Ex-ante snapshot

* 24 symbols with a snapshot; snapshot dates used: ['2026-10-12']; symbols with more than one event in the window: none.
