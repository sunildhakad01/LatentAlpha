# Data card

What the data are, what they can support, and what they cannot. Evidence and tests are in [data sources](DATA_SOURCES.md); all counts are in [data quality](DATA_QUALITY.md).

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

## Summary

| | |
|---|---|
| Main source | "Huge Stock Market Dataset", Kaggle, version 3, by Boris Marjanovic |
| Fixed version | SHA-256 `d9317c8f…`; dataset version `3+d9317c8fb2d6` |
| Content | Daily open, high, low, close and volume of US securities |
| Size | 14,887,665 raw rows in 7,195 files; 14,887,394 accepted, 271 set aside |
| Coverage | 1962-01-02 to 2017-11-10; 7,163 securities. Only 365 begin before 2005-02-25 |
| Period used | From 2005-02-25. Decisions from 2006-02-27 |
| Size in a study | 200 stocks at a time, 452 different ones to 2015. 444,248 model rows to 2014 |
| Updates | None. The file is frozen |

## Other data

| Source | Used for | Not used for |
|---|---|---|
| Kenneth French library, daily | Risk-free rate and risk factors after the fact | Model inputs. It is revised later and has no publication times |
| SPY, from the same Kaggle file | Benchmark, beta, market regimes | |
| SEC company facts | A small trial of the adapter, three companies | Any result. Tickers cannot be matched safely to companies |

## How to get the data

No account or key is needed. The commands check the file and refuse any other version.

```bash
uv run latentalpha-data acquire
```

```bash
uv run latentalpha-data factors
```

If Kaggle is blocked or the file is gone, add `--archive path/to/archive.zip` to the first command with your own copy. The French files are the current edition, so attribution can change slightly when that library is revised. SEC data needs `LATENTALPHA_SEC_USER_AGENT` and is optional.

## From files to universe

1. Rows with impossible prices, misplaced decimal points or dates without trading are set aside. Nothing is repaired or filled.
2. ETFs, preferred shares, warrants and units are removed by folder and ticker ending. One share class per company is kept.
3. Every 63 sessions, the 200 stocks with the highest median traded value over the past 63 sessions become the universe, from the next session. They need a year of history.
4. Each row is marked with the time it became known: the close of its session.

## Known defects

| Defect | Consequence | Handling |
|---|---|---|
| **No company that stopped trading before June 2017** | Returns are too good by an unknown amount. This uses knowledge of 2017 and breaks the rule against future information | Cannot be fixed with approved data. Warning on every result |
| Prices are adjusted for later splits and dividends | A price level contains the future | Factors ignore the scale of prices, tested for all 60 |
| Dividends are missing before 2011-03-11 | Earlier returns are too low, more so for high-yield stocks | Rows marked; risk attribution starts on that date |
| Volume adjusted twice for BRK-B and AIG | Wrong liquidity rank | Sessions count as untraded |
| Reverse splits after the period shrink old volumes to a few units | Rank depends on rounding | Median volume of at least 100 units |
| Tickers of 2017, no permanent identifiers | Unsafe to join with other sources | No joins |
| Foreign listings and closed-end funds are not marked | Some may be in the universe | Not removed; disclosed |

**Traded value is safe to use.** The vendor scaled volume against price for dividends as well as splits, so their product holds no later information. Checked in Stage 11 against a second vendor on 13 days:

| | Price ÷ second vendor | Volume ÷ second vendor, inverted |
|---|---|---|
| XOM, June 2009 | 0.809 | 0.811 |
| XOM, June 2014 | 0.880 | 0.880 |
| KO, June 2009 | 0.816 | 0.816 |

Close × volume differed by at most 0.2% on each day, so the adjustment cancels. This covers two securities, and Stage 02 checked 14 more on one date in 2008. It is assumed for the rest.

## Licence

The uploader declares CC0 but names no original source, so the right to give that licence is **unresolved**. The French library forbids redistribution. Therefore:

- No raw price, stock-level result or French factor is committed, cached in CI or released.
- Published files hold totals only. Tests and the release tool search them for stock identifiers and prices.

## Suitable and unsuitable uses

- **Suitable:** comparing methods on the same stocks, testing a research process, teaching.
- **Unsuitable:** estimating returns somebody could have earned, studying failures or distress, crisis behaviour, today's market, or any trading decision.
