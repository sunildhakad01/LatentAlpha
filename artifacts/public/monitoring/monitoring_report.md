# Monitoring report

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

**This is a historical simulation, not live monitoring.** The data are frozen and end on 2017-11-10. Factors are studied to the end of 2015 and models to the end of 2014. Prices from 2016 were not loaded again. Nothing here changed the frozen strategy or the conclusions on H1 to H5.

## In short

- **Skill over time:** 0 of 60 factors have a significant trend after correction. Their ICs change sign about as often as noise.
- **Drift:** 2.3% of comparisons were flagged, and no model reached a shift warning. The usual PSI rule of thumb would have flagged 28%.
- **Regimes:** 5 of 60 factors seem to depend on the market, but a placebo matches that in 9% of tries.
- **Deterioration:** the selected momentum model was flagged at 9 of 77 month-ends. The alarm is unreliable; see below.
- **Promotion:** no model qualifies.

## Does skill fade with the horizon?

This compares holding periods over the same years. Mean IC of the models, 2011 to 2014:

| Model | 5 sessions | 10 sessions | 20 sessions | p, all horizons equal |
|---|---|---|---|---|
| 12-1 month momentum | 0.0385 | 0.0457 | 0.0560 | 0.446 |
| Ridge | 0.0117 | 0.0032 | -0.0001 | 0.383 |
| Elastic Net | 0.0191 | 0.0094 | 0.0082 | 0.443 |
| LightGBM regression, tuned | 0.0253 | 0.0160 | 0.0154 | 0.459 |
| LightGBM ranking, tuned | -0.0074 | -0.0173 | -0.0256 | 0.171 |
| Random scores (control) | -0.0001 | 0.0021 | -0.0009 | 0.207 |

Median factor in each family, 2006 to 2015, with signs turned so that the expected direction is positive:

| Family | 5 sessions | 10 sessions | 20 sessions |
|---|---|---|---|
| Momentum | 0.0083 | 0.0050 | 0.0032 |
| Mean reversion | 0.0111 | 0.0063 | 0.0037 |
| Volatility | 0.0130 | 0.0134 | 0.0185 |
| Volume and liquidity | -0.0002 | 0.0003 | -0.0014 |
| Statistical | 0.0009 | 0.0014 | 0.0016 |

0 of 60 factors show a difference between horizons after correction. A longer horizon contains the shorter one, so these ICs overlap.

## Does skill deteriorate over the years?

This compares years at a fixed horizon. It is a different question: a signal can fade within weeks and still work every year.

| Horizon | Median IC, first half | Median IC, second half | Trend with p < 5% | After correction | Smallest corrected p |
|---|---|---|---|---|---|
| 5 sessions | 0.0018 | 0.0071 | 10 of 60 | 0 | 0.17 |
| 10 sessions | 0.0027 | 0.0035 | 3 of 60 | 0 | 0.22 |
| 20 sessions | 0.0009 | 0.0020 | 5 of 60 | 0 | 0.29 |

The five steepest trends at 5 sessions:

| Factor | IC, first half | IC, second half | Trend t | p | Corrected p |
|---|---|---|---|---|---|
| `vwapdev_5` | -0.0340 | -0.0098 | 2.54 | 0.011 | 0.167 |
| `rev_1` | 0.0239 | 0.0092 | -2.53 | 0.012 | 0.167 |
| `rev_3` | 0.0321 | 0.0091 | -2.51 | 0.012 | 0.167 |
| `bbpos_20` | -0.0215 | 0.0088 | 2.46 | 0.014 | 0.167 |
| `mom_5` | -0.0341 | -0.0064 | 2.37 | 0.018 | 0.167 |

Short-term reversal looks weaker in the second half, but no trend survives the correction for 60 factors.

**Sign changes.** Between separate windows of 63 sessions, factor ICs changed sign 46% of the time, and 49% for 126 sessions. Pure noise gives about 50%.

**How fast signals change.** Median rank correlation of a factor with itself, and share of the top and bottom fifth replaced each week:

| Family | After 1 session | 5 | 20 | Weekly turnover |
|---|---|---|---|---|
| Momentum | 0.98 | 0.90 | 0.63 | 24% |
| Mean reversion | 0.73 | 0.12 | 0.01 | 73% |
| Volatility | 0.99 | 0.94 | 0.77 | 17% |
| Volume and liquidity | 0.95 | 0.73 | 0.06 | 39% |
| Statistical | 0.98 | 0.90 | 0.63 | 18% |

Rolling 63- and 126-session means and information ratios for every factor and model are in `rolling_ic.parquet`. Each value is dated when its last label was complete, not when the decision was made.

## Do the inputs still look like the training data?

Each month-end from 2011 to 2014, the last 63 sessions of raw factor values are compared with the values in the training window then in force. That gives 2,880 comparisons; none had missing or constant data that prevented a distance.

| Family | Median PSI | PSI usual within training | Median Wasserstein | PSI above 0.25 | Flagged |
|---|---|---|---|---|---|
| Momentum | 0.17 | 0.43 | 0.26 | 33% | 1% |
| Mean reversion | 0.06 | 0.26 | 0.16 | 7% | 1% |
| Volatility | 0.49 | 2.14 | 0.53 | 71% | 3% |
| Volume and liquidity | 0.04 | 0.21 | 0.12 | 15% | 3% |
| Statistical | 0.08 | 0.17 | 0.17 | 14% | 4% |

**The rule of thumb raises false alarms.** PSI above 0.25 is often read as a major shift. It occurred in 28% of comparisons, but some quarters *inside* the training window differ just as much, because volatility comes in waves. Requiring more than the usual training level leaves 2.3%.

**The models themselves hardly see this drift.** Their inputs are ranks within each session, which always have the same spread. The largest PSI of any ranked input is 0.0003. What can still change for them is how factors move together.

**Cross-factor correlations** in each 126-session window against all earlier sessions; the four largest changes of 17:

| Window | Mean absolute change | Pairs moving more than 0.2 | Largest change | From, to |
|---|---|---|---|---|
| 2009-02-27 to 2009-08-26 | 0.094 | 11% | `mom_252_21`, `beta_120` | 0.08 to -0.65 |
| 2008-08-27 to 2009-02-26 | 0.080 | 9% | `mom_252_21`, `beta_120` | 0.20 to -0.48 |
| 2011-08-26 to 2012-02-27 | 0.070 | 9% | `mom_120_20`, `beta_60` | 0.03 to -0.56 |
| 2012-02-28 to 2012-08-24 | 0.063 | 9% | `mom_252_21`, `beta_120` | 0.04 to -0.50 |

**Drift did not foretell weak skill.** Rank correlation between a model's share of flagged inputs and its IC in the following month:

| Model | Months | Correlation |
|---|---|---|
| 12-1 month momentum | 48 | never varied |
| Ridge | 48 | -0.02 |
| Elastic Net | 48 | 0.01 |
| LightGBM regression, tuned | 48 | -0.03 |
| LightGBM ranking, tuned | 48 | -0.24 |

With 48 months this is weak evidence either way. A drift flag is a reason to look, not proof that a model failed.

*Method.* PSI: 10 bins with equal shares of the training values, open at both ends, tied edges merged, shares floored at 0.0001. Wasserstein distance: from 1,000 quantiles, divided by the training interquartile range. The usual level is the 95% quantile over training blocks. It includes 2008, so only a shift larger than most of that crisis stands out in volatility factors.

## Does skill depend on the market?

Each session gets one label after its close, from SPY prices up to that day:

1. **High volatility:** 20-session volatility at or above the 80th percentile of the 756 sessions before it.
2. Otherwise **bullish** if the 60-session return is above 5%, **bearish** below -5%, and **sideways** in between.

| Regime | Sessions, 2005 to 2015 | Separate episodes |
|---|---|---|
| High volatility | 616 | 26 |
| Bullish | 802 | 74 |
| Bearish | 91 | 16 |
| Sideways | 950 | 94 |

273 sessions have no label, nearly all in the first year, before enough history exists.

**Models, 2011 to 2014.** Mean IC with its t-statistic in brackets. † marks fewer than 60 sessions or 3 episodes:

| Model | High volatility | Bullish | Bearish | Sideways | p, all equal |
|---|---|---|---|---|---|
| 12-1 month momentum | 0.097 (1.7) † | 0.037 (1.7) | -0.042 (-1.1) † | 0.042 (2.1) | 0.226 |
| Ridge | 0.116 (2.5) † | 0.002 (0.2) | 0.046 (0.9) † | 0.007 (0.5) | 0.093 |
| Elastic Net | 0.152 (3.5) † | 0.010 (1.1) | 0.039 (0.8) † | 0.012 (0.8) | 0.017 |
| LightGBM regression, tuned | 0.167 (5.0) † | 0.015 (1.6) | 0.041 (1.0) † | 0.020 (1.5) | <0.001 |
| LightGBM ranking, tuned | 0.059 (1.6) † | -0.015 (-1.2) | -0.005 (-0.1) † | -0.008 (-0.6) | 0.314 |
| Random scores (control) | 0.008 (1.3) † | -0.001 (-0.2) | -0.012 (-1.2) † | 0.001 (0.4) | 0.346 |

LightGBM's high IC in turbulent markets rests on 45 sessions. It is a lead for new data, not a finding.

**Factors, 2006 to 2015.** The six with the smallest p of 60:

| Factor | High volatility | Bullish | Bearish | Sideways | p, all equal | Corrected p | Placebo p |
|---|---|---|---|---|---|---|---|
| `mom_60` | 0.011 (0.6) | -0.025 (-2.4) | -0.087 (-1.8) | 0.032 (2.8) | <0.001 | 0.018 | 0.010 |
| `corrinstab_60` | -0.023 (-2.1) | 0.012 (1.1) | -0.094 (-3.6) | -0.001 (-0.1) | 0.001 | 0.025 | 0.010 |
| `ramom_60` | 0.011 (0.6) | -0.019 (-1.7) | -0.079 (-1.9) | 0.032 (2.9) | 0.001 | 0.025 | 0.010 |
| `resmom_60` | 0.018 (1.0) | -0.018 (-1.5) | -0.065 (-1.6) | 0.033 (2.9) | 0.002 | 0.031 | 0.010 |
| `obv_60` | 0.013 (0.9) | -0.018 (-1.8) | -0.050 (-1.5) | 0.022 (2.4) | 0.004 | 0.045 | 0.020 |
| `madev_100` | 0.014 (0.7) | -0.018 (-1.7) | -0.087 (-1.8) | 0.029 (2.3) | 0.005 | 0.053 | 0.010 |

5 of 60 factors differ between regimes after correction. **A placebo weakens this.** The regime calendar was moved against the ICs 100 times, which destroys any real link. The test still gave p < 5% in 11% of cases instead of 5%, and in 9% of the shifts at least as many factors passed. The result is suggestive at most. The smallest placebo p that 100 shifts can give is 0.010.

## Monthly checks, replayed

| Finding | Condition |
|---|---|
| Data freshness warning | Data more than 1 session old, or under 95% of members with a price |
| Distribution shift warning | At least 25% of a model's inputs flagged at 2 month-ends in a row |
| Sustained IC deterioration | 63- and 126-session mean IC both below zero at 3 month-ends in a row |
| Candidate retraining | Either of the two warnings above, or the yearly refit. Trains a challenger, replaces nothing |
| Promotion | All of: data never used before, enough sessions, better than the selected model, own IC above zero, tests passed, owner's approval |

**Freshness:** 0 warnings; every member had a price at each check from 2011 to 2014. In the replay the data are always current. Against today's date they are not: they end on 2017-11-10.

**Distribution shift:** 0 warnings from 2011 to 2014. Later months were not checked, because that would mean loading holdout prices again.

**Sustained deterioration**, month-ends with a warning, out of those with 126 sessions of known results:

| Model | 2011-2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|
| 12-1 month momentum | 1 of 43 | 0 of 12 | 4 of 12 | 4 of 10 |
| Ridge | 1 of 43 | 0 of 12 | 3 of 12 | 1 of 10 |
| Elastic Net | 0 of 43 | 0 of 12 | 3 of 12 | 4 of 10 |
| LightGBM regression, tuned | 0 of 43 | 0 of 12 | 2 of 12 | 0 of 10 |
| LightGBM ranking, tuned | 7 of 43 | 8 of 12 | 3 of 12 | 3 of 10 |

From 2015 on this uses the published holdout ICs. The rules were written after the holdout result was known, so the warnings of 2016 and 2017 are an illustration, not a successful forecast.

**This alarm is weak.** On simulated four-year histories built from real daily variation, it fired this often:

| True IC | At least one warning in four years |
|---|---|
| 0.00 throughout | 98% |
| 0.01 throughout | 92% |
| 0.02 throughout | 83% |
| 0.04 throughout | 48% |
| 0.04, then 0 after two years | 89% |

Even a steady and unusually good signal would be flagged in 48% of four-year histories. When skill really vanished, a warning came within a year in 58%. An alarm should start a review and nothing more.

**Promotion.** The rule applied to the four trained models, on 2016 to 2017:

| Challenger | IC gain over momentum | 97.5% interval | Conditions not met | May be promoted |
|---|---|---|---|---|
| Ridge | 0.0088 | -0.0153 to 0.0354 | data never used before, better than the selected model, own IC above zero, owner's approval | no |
| Elastic Net | -0.0005 | -0.0162 to 0.0187 | data never used before, better than the selected model, own IC above zero, owner's approval | no |
| LightGBM regression, tuned | 0.0099 | -0.0187 to 0.0433 | data never used before, better than the selected model, own IC above zero, owner's approval | no |
| LightGBM ranking, tuned | 0.0068 | -0.0470 to 0.0780 | data never used before, better than the selected model, own IC above zero, owner's approval | no |

Every data period has been used, so no model can be promoted without new data, whatever it scores. The code has no function that replaces the selected model.

## Limits

- The universe holds only survivors. Real monitoring would also see companies fail.
- A 63-session window holds only about a dozen independent weekly outcomes. Rolling ICs swing widely without any real change.
- All thresholds are conventions. None was tuned, and none proves that a model failed.
- The regime labels use price returns that lack dividends before March 2011, which lowers 60-session returns slightly.
- Trend and regime tests share the leniency for slow signals found in the [audit](../../../docs/RESEARCH_AUDIT.md).

## Run

93 seconds, 1,526 MB peak memory. Mean ICs match the published factor and model results (largest gap 0). Version 1.0.0, commit `3146533`. Sizes and checksums are in `monitoring_manifest.json`. What the models used is in the [explanation report](../explainability/explainability_report.md).
