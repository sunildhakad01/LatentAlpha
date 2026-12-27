# Research problem and hypotheses

## Research problem

> Using only information available at the time, can price and volume factors rank large Indian stocks by their next-week relative return, well enough to survive realistic costs and an honest account of how many ideas were tried?

**Unit of study:** stock and week. **Target:** each stock's open-to-open return over five trading days, ranked across the universe on that date.

**Why weekly?** Monthly data gives too few independent observations: with 50 stocks, eight years of it detects only ICs above about 0.038 to 0.053. Daily trading would be dominated by costs.

## Verdicts

Every hypothesis receives one of three verdicts:

- **Supported:** every criterion is met.
- **Not supported:** the evidence points against it, or the confidence interval rules out the minimum useful effect.
- **Inconclusive:** the data cannot tell.

Failure to support a hypothesis is a valid result. Criteria are frozen before the holdout is opened.

## Hypotheses and acceptance criteria

Thresholds marked † are project choices, not values taken from the literature.

| | Hypothesis | Measurement | Supported if |
|---|---|---|---|
| **H1** | Engineered factors contain out-of-sample predictive information | Mean weekly rank IC of the linear composite | Mean IC ≥ 0.02†, one-sided adjusted p < 0.05, positive in at least 4 of 6 years†, and above the 95th percentile of shuffled-signal runs |
| **H2** | Nonlinear models beat a regularised linear baseline | Paired weekly IC difference, LightGBM minus linear, same features and dates | Difference ≥ 0.005†, and the adjusted 95% block-bootstrap interval excludes zero |
| **H3** | Symbolic discovery adds incremental value | Paired IC difference with and without discovered factors | Same test as H2, and at least one formula has t > 3.0 after removing the effect of existing factors |
| **H4** | Discovered factors are stable across regimes | IC by market trend (above or below the 200-day average) and India VIX (above or below its trailing median) | Same IC sign in all four groups, and no group below half the overall IC† |
| **H5** | The advantage survives realistic costs | Long-only return minus the equal-weight universe, after costs | Positive net excess return with adjusted p < 0.05, positive at double slippage, and Deflated Sharpe probability > 0.95 |
| **H6** | Factor effectiveness declines over time | Slope of weekly IC on calendar time, plus the IC half-life by horizon | Negative slope whose 95% interval excludes zero |

H1, H2, H3 and H5 are confirmatory, with a Holm correction across the four. H4 and H6 are descriptive because each regime or year contains little data.

## Can the data answer these questions?

Smallest effect detectable with 80% probability, before correcting for multiple tests. "Effective stocks" is lower than the actual count because stocks move together; the range is an assumption to be measured in Phase 1.

| Effective stocks | Mean IC, 2018–23 | Model difference, 2018–23 | Mean IC, 2024–26 holdout |
|---|---|---|---|
| 25 | 0.030 | 0.023 | 0.042 |
| 50 | 0.021 | 0.017 | 0.030 |
| 100 | 0.016 | 0.012 | 0.022 |
| 250 | 0.011 | 0.009 | 0.016 |

- **H1 is borderline** on NIFTY 50.
- **H2 and H3 are probably underpowered** on NIFTY 50. Even 250 effective stocks could not reliably detect a 0.005 difference.
- **The holdout cannot confirm a small effect alone.** It checks that the result does not collapse.

The calculation assumes true IC varies with a standard deviation of 0.05, and that competing models' ICs correlate at 0.7. Run [planning_calculations.py](planning_calculations.py) to reproduce it.
