# Holdout report

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

The holdout was opened once, on 2026-12-27, after everything was fixed in `artifacts/final_evaluation_manifest.json`. Nothing was changed afterwards.

| Hypothesis | 2011 to 2014 | 2016 to 2017 | Conclusion |
|---|---|---|---|
| H1: factors predict returns | a factor passes: no | a factor passes: no | Not supported |
| H2: LightGBM adds value | LightGBM beats all baselines: no | LightGBM beats all baselines: no | Not supported |
| H3: symbolic factors help | adds to other factors: no; short expression matches the best factor: no | adds to other factors: no; short expression matches the best factor: no | Not supported |
| H4: effects vary by horizon or regime | calm against turbulent: no; 5, 10 and 20 sessions: no | calm against turbulent: no; 5, 10 and 20 sessions: no | Not supported |
| H5: costs and risk erode gains | costs: yes; risk exposure: no | costs: yes; risk exposure: yes | Partially supported |

## 2016 to 2017 (untouched)

Traded sessions 2016-01-11 to 2017-11-10. Models trained up to 2015-11-20 for 2016, 2016-11-21 for 2017.

**The frozen strategy was contradicted.** 12-1 month momentum: top 10, equal weight, weekly, 10 bps one way.

| Condition | Met |
|---|---|
| 95% interval of the mean IC above zero | no |
| IC above 97.5% of random signals | no |
| 95% interval of return above the universe over zero | no |
| Six-factor alpha with t above 2 | no |

- Mean IC -0.0095 (95% interval -0.0489 to 0.0257). Among 1000 random signals that change as slowly, a share of 0.895 did as well.
- Return above the universe -2.0% a year (95% interval -17.7% to 17.3%).
- Six-factor alpha -2.6% a year, t = -0.26.

| Portfolio | Total return | Volatility | Sharpe | Max drawdown | Beta |
|---|---|---|---|---|---|
| 12-1 month momentum: top 10, equal weight | 28.9% | 22.4% | 0.73 | -19.4% | 1.33 |
| All eligible stocks, equal weight | 38.1% | 12.4% | 1.47 | -8.6% | 1.16 |
| SPY, buy and hold | 38.4% | 10.4% | 1.75 | -5.6% | 1.00 |

### Models

| Model | Mean IC | 95% interval |
|---|---|---|
| random | -0.0041 | -0.0111 to 0.0014 |
| momentum_20 | -0.0137 | -0.0503 to 0.0106 |
| momentum_12_1 | -0.0095 | -0.0489 to 0.0257 |
| equal_weight | 0.0106 | -0.0212 to 0.0387 |
| ridge | -0.0007 | -0.0317 to 0.0281 |
| elastic_net | -0.0100 | -0.0427 to 0.0214 |
| lgbm_regressor_tuned | 0.0004 | -0.0243 to 0.0259 |
| lgbm_ranker_tuned | -0.0027 | -0.0269 to 0.0319 |
| elastic_net, manual | -0.0100 | -0.0427 to 0.0214 |
| elastic_net, combined | -0.0087 | -0.0395 to 0.0206 |
| lgbm_regressor, manual | 0.0100 | -0.0092 to 0.0279 |
| lgbm_regressor, combined | 0.0112 | -0.0076 to 0.0286 |

Factors that pass H1's rule here: 0 of 60. 40 of 60 have the same sign as in development.

### All 24 portfolios

Reported for completeness. None may replace the frozen strategy. Long-short results are theoretical.

| Portfolio | Total return | Sharpe | Above universe | Six-factor alpha t |
|---|---|---|---|---|
| Ridge: top 20, inverse volatility | 26.3% | 1.13 | -4.9% | -0.76 |
| Ridge: top 20, equal weight | 27.7% | 1.08 | -4.2% | -0.69 |
| Ridge: top 20, minimum variance | 23.3% | 1.08 | -6.3% | -0.68 |
| LightGBM: top 20, minimum variance | 21.7% | 1.00 | -7.0% | -0.91 |
| LightGBM: top 20, inverse volatility | 20.4% | 0.87 | -7.4% | -1.38 |
| LightGBM: top 10, equal weight | 24.4% | 0.86 | -5.3% | -0.91 |
| Symbolic expression: top 10, equal weight | 28.1% | 0.79 | -2.9% | -1.00 |
| Ridge: top 10, equal weight | 20.0% | 0.77 | -7.4% | -1.08 |
| LightGBM: top 20, equal weight | 18.7% | 0.76 | -8.1% | -1.51 |
| 12-1 month momentum: top 20, equal weight | 24.4% | 0.74 | -4.8% | -0.94 |
| Symbolic expression: top 20, inverse volatility | 18.4% | 0.74 | -8.2% | -2.57 |
| 12-1 month momentum: top 20, minimum variance | 20.7% | 0.73 | -6.8% | -0.99 |
| 12-1 month momentum: top 10, equal weight | 28.9% | 0.73 | -2.0% | -0.26 |
| 12-1 month momentum: top 20, inverse volatility | 19.0% | 0.65 | -7.4% | -1.58 |
| Symbolic expression: top 20, equal weight | 16.1% | 0.56 | -8.8% | -2.42 |
| Symbolic expression: top 20, minimum variance | 7.2% | 0.38 | -13.8% | -2.97 |
| 12-1 month momentum: long-short, dollar and beta neutral | 2.3% | 0.17 | -16.5% | 1.08 |
| LightGBM: long-short, dollar and beta neutral | -3.4% | -0.18 | -19.8% | 0.37 |
| 12-1 month momentum: long-short, dollar neutral | -11.0% | -0.43 | -23.8% | 0.01 |
| LightGBM: long-short, dollar neutral | -14.7% | -0.70 | -26.2% | -0.43 |
| Ridge: long-short, dollar and beta neutral | -13.0% | -0.92 | -25.5% | -1.20 |
| Ridge: long-short, dollar neutral | -17.3% | -0.97 | -28.1% | -1.13 |
| Symbolic expression: long-short, dollar neutral | -16.1% | -1.41 | -27.5% | -2.99 |
| Symbolic expression: long-short, dollar and beta neutral | -15.8% | -2.27 | -27.5% | -4.04 |

## 2015 (seen in factor statistics)

Traded sessions 2015-01-05 to 2015-12-31. Models trained up to 2014-11-20 for 2015.

**The frozen strategy was not confirmed.** 12-1 month momentum: top 10, equal weight, weekly, 10 bps one way.

| Condition | Met |
|---|---|
| 95% interval of the mean IC above zero | no |
| IC above 97.5% of random signals | yes |
| 95% interval of return above the universe over zero | no |
| Six-factor alpha with t above 2 | no |

- Mean IC 0.0648 (95% interval -0.0132 to 0.1447). Among 1000 random signals that change as slowly, a share of <0.001 did as well.
- Return above the universe 2.6% a year (95% interval -25.9% to 28.4%).
- Six-factor alpha -14.6% a year, t = -1.26.

| Portfolio | Total return | Volatility | Sharpe | Max drawdown | Beta |
|---|---|---|---|---|---|
| 12-1 month momentum: top 10, equal weight | -3.3% | 22.8% | -0.03 | -16.7% | 1.14 |
| All eligible stocks, equal weight | -4.6% | 16.7% | -0.20 | -16.4% | 1.06 |
| SPY, buy and hold | 1.8% | 15.3% | 0.19 | -11.9% | 1.00 |

### Models

| Model | Mean IC | 95% interval |
|---|---|---|
| random | 0.0074 | -0.0007 to 0.0173 |
| momentum_20 | 0.0213 | -0.0331 to 0.0784 |
| momentum_12_1 | 0.0648 | -0.0132 to 0.1447 |
| equal_weight | -0.0042 | -0.0373 to 0.0258 |
| ridge | 0.0222 | -0.0064 to 0.0553 |
| elastic_net | 0.0409 | -0.0035 to 0.0862 |
| lgbm_regressor_tuned | 0.0465 | 0.0074 to 0.0920 |
| lgbm_ranker_tuned | -0.0482 | -0.0964 to -0.0111 |
| elastic_net, manual | 0.0409 | -0.0035 to 0.0862 |
| elastic_net, combined | 0.0407 | -0.0017 to 0.0846 |
| lgbm_regressor, manual | 0.0360 | 0.0071 to 0.0670 |
| lgbm_regressor, combined | 0.0317 | -0.0001 to 0.0659 |

Factors that pass H1's rule here: 0 of 60. 45 of 60 have the same sign as in development.

### All 24 portfolios

Reported for completeness. None may replace the frozen strategy. Long-short results are theoretical.

| Portfolio | Total return | Sharpe | Above universe | Six-factor alpha t |
|---|---|---|---|---|
| LightGBM: long-short, dollar neutral | 15.1% | 1.12 | 18.4% | -0.07 |
| 12-1 month momentum: long-short, dollar neutral | 15.8% | 1.02 | 19.3% | -0.47 |
| LightGBM: top 10, equal weight | 18.7% | 0.97 | 22.5% | 1.07 |
| Ridge: top 10, equal weight | 11.6% | 0.65 | 16.4% | 0.65 |
| 12-1 month momentum: long-short, dollar and beta neutral | 5.4% | 0.53 | 9.3% | -1.11 |
| Ridge: long-short, dollar neutral | 3.6% | 0.43 | 7.3% | -0.55 |
| 12-1 month momentum: top 20, minimum variance | 4.7% | 0.35 | 9.5% | -0.83 |
| LightGBM: top 20, equal weight | 4.7% | 0.34 | 9.7% | -0.07 |
| LightGBM: top 20, inverse volatility | 4.0% | 0.31 | 8.9% | -0.08 |
| Ridge: top 20, inverse volatility | 3.2% | 0.27 | 8.1% | 0.13 |
| Ridge: top 20, equal weight | 2.4% | 0.22 | 7.5% | -0.01 |
| 12-1 month momentum: top 20, inverse volatility | -0.7% | 0.06 | 4.4% | -1.59 |
| 12-1 month momentum: top 20, equal weight | -1.3% | 0.03 | 4.0% | -1.38 |
| 12-1 month momentum: top 10, equal weight | -3.3% | -0.03 | 2.6% | -1.26 |
| LightGBM: top 20, minimum variance | -2.2% | -0.06 | 2.4% | -0.86 |
| Ridge: top 20, minimum variance | -2.2% | -0.06 | 2.4% | -0.57 |
| LightGBM: long-short, dollar and beta neutral | -1.2% | -0.11 | 2.5% | -1.30 |
| Symbolic expression: top 10, equal weight | -12.8% | -0.46 | -7.5% | -0.43 |
| Symbolic expression: top 20, minimum variance | -9.2% | -0.51 | -5.0% | -1.70 |
| Symbolic expression: top 20, inverse volatility | -12.5% | -0.64 | -8.3% | -1.76 |
| Ridge: long-short, dollar and beta neutral | -4.4% | -0.76 | -1.0% | -1.67 |
| Symbolic expression: top 20, equal weight | -18.0% | -0.84 | -14.4% | -1.49 |
| Symbolic expression: long-short, dollar and beta neutral | -6.6% | -1.71 | -3.4% | -1.95 |
| Symbolic expression: long-short, dollar neutral | -12.9% | -1.83 | -10.2% | -1.72 |
