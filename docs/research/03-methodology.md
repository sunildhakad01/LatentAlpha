# Experimental methodology

## 1. Timing

| Step | Time |
|---|---|
| Compute features | After the close on day *t*, using data up to *t* |
| Trade | At the open on day *t+1* |
| Measure return | Open of *t+1* to open of *t+6* |

Trading at the same close used to compute the signal is not allowed.

## 2. Sample design

| Period | Use |
|---|---|
| 2012–2017 | First training window and design choices |
| 2018–2023 | Walk-forward out-of-sample tests; primary evidence |
| 2024 to the freeze date | Locked holdout, opened once |
| After the freeze date | Forward test on predictions recorded in advance |

- Retrain once a year on an expanding window, with a rolling five-year window as a sensitivity check.
- Tune only inside each training window.
- Remove training rows whose labels overlap the test period, then leave a further five-day gap.
- Fit scaling, imputation, feature selection and formula search inside the training window only.

**The forward test is the strongest evidence available.** Its universe is known when the predictions are made, so it has no survivorship bias.

## 3. Factors

About 20 factors, each recorded with its formula, rationale, expected sign, lookback and source *before* testing.

| Family | Examples |
|---|---|
| Momentum | 12-month return excluding the latest month; 6-month return; closeness to 52-week high |
| Reversal | 5-day and 21-day return |
| Risk | 21-day and 63-day volatility; market beta; downside volatility |
| Liquidity | Amihud illiquidity; average traded value |
| Volume | Volume surprise; price–volume correlation |
| Range | High–low range; close position within the range |

Processing on each date: limit outliers, convert to ranks, and optionally remove sector averages. Today's sector labels applied to the past are a form of look-ahead, so results are reported with and without this step.

## 4. Models

1. Equal-weighted factor composite
2. 12-month momentum alone
3. Ridge or elastic net (the baseline for H2)
4. LightGBM, with a tuning budget fixed in advance (30 configurations per window†)

All models use identical rows, features and dates. LightGBM runs with five seeds and predictions are averaged.

## 5. Symbolic discovery

- **Building blocks:** price, volume and return series, with arithmetic, rank, delay, rolling mean, rolling deviation and rolling correlation. Operators cannot look forward.
- **Limits:** depth of 5 or less†, a complexity penalty, and a fixed evaluation budget per training window.
- **Fitness:** improvement over the existing factors, with penalties for turnover and complexity.
- **Selection:** candidates must work in a later slice of the *training* window. At most five formulas move forward†.
- **Controls:** run the same search on shuffled returns. If it finds formulas that look equally good, the search is finding noise.
- **Repeat runs:** at least 10 seeds, reporting the average and spread, never only the best run. AlphaGen's tests found run-to-run variation as large as the average result.
- **Comparison:** random search with the same budget, to test whether evolution itself helps.

## 6. Statistics

| Need | Method |
|---|---|
| Main tests | Non-overlapping weekly IC |
| Uncertainty | Block bootstrap; Newey–West as a cross-check |
| Many engineered factors | Benjamini–Yekutieli false-discovery control |
| Four main hypotheses | Holm correction |
| Selected strategies | Deflated Sharpe Ratio and Probability of Backtest Overfitting |

**Trial log.** Each run records the code version, data fingerprint, settings, seed, number of candidates evaluated and result. Failed and abandoned runs stay in the log.

## 7. Portfolio and costs

**Main portfolio:** long-only, top 10 of 50, equal weight, 15% cap per stock†, weekly review. A holding is sold only when it leaves the top 20†, which limits turnover. A monthly version is also reported.

**Comparison:** the equal-weight universe is the main benchmark, because it shares much of the same survivorship bias. That reduces the bias in relative results but does not remove it. NIFTY 50 Total Return is shown for context.

**Statutory and exchange costs, delivery trades (secondary sources; verify before use):**

| Item | Buy | Sell |
|---|---|---|
| Securities transaction tax | 10.0 bps | 10.0 bps |
| Stamp duty | 1.5 bps | 0 |
| Exchange charge, SEBI fee and GST | 0.37 bps | 0.37 bps |
| **Total** | **11.9 bps** | **10.4 bps** |

That is **about 22 bps per round trip** before slippage, brokerage and depository charges. Historical rates differed, so the final model needs a dated cost table.

| Slippage per side | Annual cost, 20% weekly turnover | Annual cost, 50% weekly turnover |
|---|---|---|
| 5 bps | 3.4% | 8.4% |
| 10 bps (base case†) | 4.4% | 11.0% |
| 20 bps (stress†) | 6.5% | 16.2% |

Turnover control matters at least as much as model choice. Capital gains tax is excluded, and this will be stated beside every result.

## 8. Checks before believing a result

- Shuffled labels give an IC near zero.
- Delaying the signal by one extra day weakens it gradually, not totally.
- A deliberately leaked feature is caught by the test suite.
- Removing any single stock or year does not reverse the conclusion.
- Momentum resembles the independent IIM Ahmedabad series, allowing for the different universe.
