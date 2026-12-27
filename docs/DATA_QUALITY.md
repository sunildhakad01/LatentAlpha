# Data quality report

Measured on 2026-12-27 from the full dataset, version `3+d9317c8fb2d6`. The machine-readable reports are [`research.json`](../artifacts/data_quality/research.json) and [`demo.json`](../artifacts/data_quality/demo.json), written by `latentalpha-data build`.

**Result: no critical failure remains in the panel.** The main limits are in the source itself and cannot be fixed: no delisted companies, and no dividends before March 2011. See [data sources](DATA_SOURCES.md).

## Size and coverage

| Item | Value |
|---|---|
| Raw rows | 14,887,665 |
| Rows in panel | 14,887,394 |
| Rows quarantined | 271 |
| Securities with data | 7,163 of 7,195 files; 32 are empty |
| Sessions | 14,063, from 1962-01-02 to 2017-11-10 |
| Build time | 15 to 20 seconds on 4 cores |
| Peak memory | About 5 GB |
| Parquet store | About 250 MB per profile |
| Raw archive and extracted files | About 1.3 GB |

Two consecutive builds produced byte-identical Parquet files.

## Critical checks

All are zero in the panel. Any failure stops the build and keeps the previous store.

| Check | In raw data | In panel |
|---|---|---|
| Duplicate security and date | 0 | 0 |
| Prices inconsistent with high and low | 109 | 0 |
| Low or high off by a factor of eight or more | 77 | 0 |
| Date is not an NYSE session | 57 | 0 |
| Zero or negative price | 28 | 0 |
| Negative volume or missing value | 0 | 0 |
| Security and symbol not one-to-one | 0 | 0 |
| Wrong availability time | Not applicable | 0 |

## Warnings

Counted and kept, because many are real events.

| Check | Count |
|---|---|
| Security-days missing inside a listing | 372,478, across 5,189 securities |
| Securities with a gap of more than 5 sessions | 904 |
| Securities with under 252 rows | 984 |
| Rows with no trading volume | 24,624 |
| Daily moves above 50% | 3,588 |
| Securities whose traded value shifted tenfold | 210 |

Missing prices stay missing. Most gaps are in thinly traded securities: inside the research universe, 78 of 496,000 member-days have no price and 137 have no volume.

## Research universe

| | Research | Demo |
|---|---|---|
| Members at each formation | 200 | 30 |
| Formations | 40, every 63 sessions | 20 |
| Membership dates | 2006-02-27 to 2015-12-31 | 2011-01-03 to 2015-12-31 |
| Different stocks over time | 452 | 62 |
| Lowest median traded value | $80 million a day | $444 million a day |

Later membership is not formed until the final holdout evaluation.

Checks made on the real data:

- A separate SQL query on the raw CSV files gave the same 200 members for 2011-02-25.
- Deleting all prices after 2011-02-25 changed no universe up to that date.
- All ten daily moves above 50% inside the universe fall between November 2007 and January 2009, in financial stocks and other companies hit by the crisis.

The 1,344 ETFs are excluded using the source's own folders. Another 540 files are excluded as preferred shares, warrants, units or called issues, based on ticker suffixes. Foreign listings such as Baidu and Vale remain eligible, because the files do not identify them.

## How large is the survivorship effect?

Over the development period (2006-02-27 to 2015-12-31), an equal-weighted portfolio of universe members returned about 5.9% a year, against 7.2% for the French market factor. The daily correlation was 0.985.

This does not show that the bias is absent. The universe leaves out dividends before March 2011 while the French figure includes them, and it holds only very large, heavily traded stocks. The two effects cannot be separated with this data.

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

## Other sources

| Source | Result |
|---|---|
| Kenneth French three factors | 26,360 daily rows, 1926-07-01 to 2026-10-30. No publication times, so ex-post use only |
| SEC company facts | 3,482 values for Apple, Microsoft and Johnson & Johnson, filed from July 2009. A bounded trial, not joined to prices |
| SPY | Included as a like-for-like benchmark. One session, 2011-02-17, is missing |
