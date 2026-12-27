# Backtest assumptions

Every choice that turns a score into a return, and which way it is likely to err. The rules were fixed in the [research protocol](RESEARCH_PROTOCOL.md) before the first simulation. Settings are in [`configs/portfolio.yaml`](../configs/portfolio.yaml).

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

## Timing

| Step | Assumption |
|---|---|
| Decision | After the close of the last session of each week, from data up to that close |
| Trade | At the next session's open, all orders at once |
| Value | At each close |
| Missing open | No trade in that stock; other targets shrink so that no debt arises |
| Missing close | Last known price, counted as stale |

## Money

| Item | Value | Basis |
|---|---|---|
| Starting capital | $1,000,000 | Convention. It has no effect, because market impact is not modelled |
| Trading cost | 10 bps of each trade, one way. Also 0, 5, 20, 25 and 50 | **Assumption.** The data have no spreads |
| Borrowing stocks | 0.5% a year | Assumption |
| Borrowing cash | 3% a year | Assumption. Never needed by long-only portfolios |
| Interest on cash | 0% | Conservative; matters little when fully invested |
| Units | Fractions of adjusted shares | Not real share counts |
| Splits and dividends | Already in the adjusted price, dividends from 2011-03-11. Never booked again | [Data card](DATA_CARD.md) |

Weights are set after costs: costs lower the equity, and the equity sets the trade sizes. The program repeats this until it settles.

## Likely direction of error

| Simplification | Effect on the published return |
|---|---|
| Only surviving companies | Too high, size unknown |
| No bankruptcies or delisting losses | Too high |
| No market impact or order size limit | Too high for a large account. The stocks trade at least $80 million a day |
| One cost for all stocks and years | Too high in turbulent weeks |
| All shorts available at one rate | Too high. **Long-short results are theoretical** and could not be selected |
| No taxes or margin rules | Too high for most people |
| No dividends before 2011-03-11 | Slightly too low for the first two months |
| No interest on cash | Slightly too low |

Most of these flatter the strategy, and it still trailed the universe in the holdout.

## Comparisons

- **All eligible stocks, equal weight, weekly.** The main benchmark, because it has the same survivors.
- **SPY, bought once.** Same prices, dates and costs, but a real fund without survivorship bias.
- **Three and six risk factors** from the French library, with Newey–West errors over 10 lags.

## Measures

A year has 252 sessions. Volatility scales with the square root of time. Turnover is half of all trades divided by equity. VaR and CVaR are daily, historical, at 95%. A measure without enough data is left empty, not set to zero.

## How the engine was checked

| Check | Result |
|---|---|
| Hand-worked cases for costs, splits, missing prices, shorts and ruin | Exact (`tests/unit/test_engine.py`) |
| All 26 books of 2011 to 2014 rebuilt separately in Stage 06 | Within 0.00001% |
| Holdout books of the top 10, top 20 and universe rebuilt separately in Stage 07 | Within 0.000006% |
| Strategy rebuilt again in Stage 11 from the CSV files, with new code | 1,001 daily values within 0.000002% |
| Returns, Sharpe ratios, drawdowns and six-factor alphas of 25 portfolios in three periods, recalculated from the published curves in Stage 11 | Largest gap 0.0000004 |
| Prices after a date changed | No earlier weight changes (`tests/leakage/test_portfolio.py`) |
