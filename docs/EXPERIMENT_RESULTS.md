# Experiment results

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

**No tested method showed a reliable advantage.** The one strategy taken to the holdout, the ten stocks with the best 12-1 month momentum, returned less than simply holding every eligible stock.

## Conclusions

The labels follow the [rules written before the holdout was opened](RESEARCH_PROTOCOL.md#holdout).

| Hypothesis | Development | Holdout, 2016 to 2017 | Conclusion |
|---|---|---|---|
| **H1** Factors predict | 0 of 60 pass | 0 of 60 pass | **Not supported** |
| **H2** LightGBM adds value | Below momentum by 0.013 IC; clearly better than ridge only | No reliable gap to any baseline | **Not supported** |
| **H3** Symbolic factors help | Added 0.000 and 0.003 IC, both uncertain; short expression 0.038 below momentum | Added 0.001 twice, both uncertain; short expression too uncertain to call a match | **Not supported** |
| **H4** Effects vary | Regimes p = 0.14; horizons p = 0.45 | p = 0.24; p = 0.60 | **Not supported** |
| **H5** Costs and risk erode gains | Costs: yes. Risk exposure: no | Both: yes | **Partially supported** |

*Not supported* means that no evidence was found. It does not prove that an effect is absent: the holdout has only 464 usable decisions, and the [negative controls](../artifacts/public/audit/negative_controls_report.md) show that an IC near 0.02 is usually missed even in four years.

H5 is the weakest kind of support. Costs can only reduce a return, so that part is almost certain. The other part mainly says that most of the return above cash came with market risk.

## The frozen strategy

12-1 month momentum, top 10, equal weight, weekly, 10 bps one way.

| | 2011 to 2014 (development) | 2015 (seen before) | 2016 to 2017 (untouched) |
|---|---|---|---|
| Sessions traded | 1,001 | 251 | 465 |
| Mean IC | 0.0385 | 0.0648 | **-0.0095** |
| 95% interval | 0.012 to 0.069 | -0.013 to 0.145 | -0.049 to 0.026 |
| Total return | 128.3% | -3.3% | 28.9% |
| Universe, same period | 56.9% | -4.6% | **38.1%** |
| SPY, same period | 76.1% | 1.8% | 38.4% |
| Return above universe, a year | 11.4% | 2.6% | **-2.0%** |
| 95% interval | -4.8% to 28.7% | -25.9% to 28.4% | -17.7% to 17.3% |
| Sharpe ratio | 0.91 | -0.03 | 0.73 |
| Sharpe ratio, universe | 0.73 | -0.20 | 1.47 |
| Maximum drawdown | -32.5% | -16.7% | -19.4% |
| Six-factor alpha, a year (t) | 6.6% (0.89) | -14.6% (-1.26) | -2.6% (-0.26) |

**Verdict: contradicted.** All four conditions failed, and both the IC and the return above the universe were negative. By calendar year, it earned 23.6% in 2016, against 20.2% for the universe, and 4.3% in 2017 up to 10 November, against 14.9%.

The intervals are wide. The holdout does not show that momentum fails. It removes the reason to believe that the development result was real.

## Other results in the holdout

- **Models.** No model had an interval above zero in 2016 to 2017. The largest IC was 0.011, for LightGBM with expressions added. Momentum, the candidate from development, had -0.0095.
- **Factors.** 40 of 60 kept their development sign. Factors overlap heavily, so this is not 40 separate confirmations. The largest \|t\| was 1.8.
- **Portfolios.** All 24 trailed the universe after costs. The best Sharpe ratio, 1.13 for ridge, was below the universe's 1.47.
- **Costs.** Without any cost the frozen strategy would have earned 16.7% a year, against 14.7% at 10 bps. The universe earned 19.1%.

Full tables: [holdout report](../artifacts/public/holdout/holdout_report.md).

## Development experiments

| Stage | Tried | Result |
|---|---|---|
| Factors | 60 | None passes. 12-1 month momentum is closest: IC 0.039, t = 3.2, corrected p = 0.07 |
| Models | 53 configurations | Momentum 0.0385, LightGBM 0.0253, Elastic Net 0.0191, ridge 0.0117 |
| Expressions | 2,060 in the main search; 57,680 in all 28 | Average IC of the best 20 fell from 0.024 in search years to 0.004 afterwards |
| Portfolios | 24 | None has a reliable alpha after correction. Probability of overfitting 31% |

These figures come from the corrected data. See the [audit](RESEARCH_AUDIT.md) for the earlier ones. Reports: [factors](../artifacts/public/factors/factor_research_report.md), [models](../artifacts/public/models/model_comparison_report.md), [expressions](../artifacts/public/discovery/symbolic_discovery_report.md), [portfolios](../artifacts/public/portfolio/portfolio_report.md).

## How the holdout was run

1. The rules and [manifest](../artifacts/final_evaluation_manifest.json) were committed and pushed as `4ce2285`, and all checks passed there.
2. `latentalpha-holdout open` ran once, on that commit. Its output was committed unchanged.
3. A separate calculation from the vendor's CSV files, without project code, gave the same 11 universes from 2015 to 2017, the same IC, and the same daily value of the top 10, top 20 and universe portfolios (largest gap 0.000006%).
4. Afterwards only the layout of the report changed: a character that broke a table, and total returns in place of yearly ones, which are undefined for 2015. No result was recalculated.

**How independent is it?** No model, factor choice, expression or portfolio rule had seen 2016 or 2017. Three smaller contacts are disclosed. Data-quality checks counted large price moves over all dates. The rule against tiny volumes was written knowing that DryShips split in 2016 and 2017. The source contains only companies that survived to 2017, which no protocol can repair.

The holdout is now used. Any further idea needs new data for a fair test.
