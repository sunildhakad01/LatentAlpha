# Negative controls

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

Development period only. The last session loaded is 2014-12-31.

## Changing the future

All later prices, volumes and memberships were rewritten. Nothing decided earlier may change.

| Changed after | Training rows compared | Rows identical | Factor choices identical | Scores identical | Decisions compared | Largest weight gap |
|---|---|---|---|---|---|---|
| 2010-12-31 | 243,176 | yes | yes | yes | 0 | 0 |
| 2012-06-29 | 318,458 | yes | yes | yes | 78 | 0 |
| 2014-03-14 | 403,848 | yes | yes | yes | 167 | 0 |

## Random features

Every factor was replaced by a random signal. Selection and both models then ran as usual.

| Model | Real IC | Control IC, average | Control IC, range | Controls with \|t\| > 1.96 | Controls at least as good |
|---|---|---|---|---|---|
| Ridge | 0.0117 | 0.0004 | -0.0068 to 0.0075 | 0 of 20 | 0 of 20 |
| LightGBM, tuned | 0.0253 | -0.0010 | -0.0089 to 0.0077 | 3 of 20 | 0 of 20 |

## Permuted labels

Whole return paths were swapped between stocks inside blocks of 63 sessions.

| Model | Real IC | Control IC, average | Control IC, range | Controls with \|t\| > 1.96 | Controls at least as good |
|---|---|---|---|---|---|
| Ridge | 0.0117 | -0.0006 | -0.0060 to 0.0072 | 0 of 20 | 0 of 20 |
| LightGBM, tuned | 0.0253 | 0.0003 | -0.0049 to 0.0066 | 0 of 20 | 0 of 20 |

## Are the significance tests honest?

Random signals on the real returns of 2011 to 2014. The tests are too lenient for signals that change slowly, as momentum, volatility and beta do.

| Signal changes over | Standard deviation of mean IC | Share with \|t\| > 1.96 (5% expected) | Share with \|t\| > 3 (0.3% expected) |
|---|---|---|---|
| none | 0.0022 | 5.0% | 0.8% |
| about a week | 0.0042 | 8.2% | 1.2% |
| about a month | 0.0049 | 8.5% | 1.2% |
| about a year | 0.0054 | 11.2% | 2.2% |

## Is momentum more than luck?

- **IC.** 12-1 month momentum had a mean IC of 0.0385. Of 1,000 random signals that change as slowly, 95% lay between -0.0100 and 0.0094; 0.1% did as well.
- **Portfolio.** 300 portfolios of ten random stocks, with similar turnover and the same costs:

| Measure | Momentum top 10 | Random portfolios, middle 95% | Median | Share of random at least as good |
|---|---|---|---|---|
| CAGR | 23.1% | 0.6% to 18.6% | 9.5% | 0.3% |
| Sharpe, no risk-free rate for random | 0.91 | 0.13 to 0.99 | 0.57 | 5.0% |

**This is a low bar.** Random signals treat every stock separately. Momentum bets on groups of similar stocks that rise and fall together, so its result is far less certain than these shares suggest. The usual test, with t near 2.7 for the IC, allows for that and is the stricter one here. Momentum was also picked as the best of many candidates.

## Invented markets

**Synthetic data, not market research.** Shows what the software can detect in four years of data. 200 invented stocks on the real calendar, 5 markets for each effect size.

| Planted effect per day | IC of the hidden signal | Ridge IC | Ridge t > 3 | LightGBM IC | LightGBM t > 3 |
|---|---|---|---|---|---|
| 0 bps | 0.0006 | 0.0037 | 0 of 5 | 0.0025 | 0 of 5 |
| 2 bps | 0.0186 | 0.0136 | 2 of 5 | 0.0112 | 1 of 5 |
| 5 bps | 0.0455 | 0.0368 | 5 of 5 | 0.0362 | 5 of 5 |
