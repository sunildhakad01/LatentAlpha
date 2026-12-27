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
| Universe, same period | 56.8% | -4.6% | **38.1%** |
| SPY, same period | 76.1% | 1.8% | 38.4% |
| Return above universe, a year | 11.4% | 2.6% | **-2.0%** |
| 95% interval | -4.8% to 28.7% | -25.9% to 28.4% | -17.7% to 17.3% |
| Sharpe ratio | 0.91 | -0.03 | 0.73 |
| Sharpe ratio, universe | 0.73 | -0.20 | 1.47 |
| Maximum drawdown | -32.5% | -16.7% | -19.4% |
| Six-factor alpha, a year (t) | 6.6% (0.89) | -14.6% (-1.26) | -2.6% (-0.26) |

**Verdict: contradicted.** All four conditions failed, and both the IC and the return above the universe were negative. By calendar year, it earned 23.6% in 2016, against 20.2% for the universe, and 4.3% in 2017 up to 10 November, against 14.9%.

The intervals are wide. The holdout does not show that momentum fails. It removes the reason to believe that the development result was real.

### What this strategy is exposed to

Six-factor attribution of daily returns above cash. In all periods it is mostly a bet on the market, on momentum, and against cheap and profitable companies.

| Factor | 2011 to 2014 | 2016 to 2017 |
|---|---|---|
| Market | 1.11 | 1.44 |
| Size (small) | 0.15 | 0.21 |
| Value | -0.44 | -0.64 |
| Profitability | -0.90 | -0.61 |
| Investment | -0.74 | 0.44 |
| Momentum | 0.71 | 0.81 |
| Share of variation explained | 76% | 63% |

### Sensitivity to costs

| One-way cost | Return a year, 2011 to 2014 | Sharpe | Return a year, 2016 to 2017 | Sharpe |
|---|---|---|---|---|
| 0 bps | 25.4% | 0.98 | 16.7% | 0.80 |
| 5 bps | 24.2% | 0.95 | 15.7% | 0.76 |
| 10 bps | 23.1% | 0.91 | 14.7% | 0.73 |
| 20 bps | 20.9% | 0.85 | 12.8% | 0.65 |
| 25 bps | 19.8% | 0.81 | 11.9% | 0.62 |
| 50 bps | 14.4% | 0.64 | 7.3% | 0.43 |

In 2016 to 2017 it trailed the universe even without costs, so cheaper trading would not have saved it.

## Other results in the holdout

- **Models.** No model had an interval above zero in 2016 to 2017. The largest IC was 0.011, for LightGBM with expressions added. Momentum, the candidate from development, had -0.0095.
- **Factors.** 40 of 60 kept their development sign. Factors overlap heavily, so this is not 40 separate confirmations. The largest \|t\| was 1.8.
- **Portfolios.** All 24 trailed the universe after costs. The best Sharpe ratio, 1.13 for ridge, was below the universe's 1.47.

Full tables: [holdout report](../artifacts/public/holdout/holdout_report.md).

## Development experiments

| Stage | Tried | Result |
|---|---|---|
| Factors | 60 | None passes. 12-1 month momentum is closest: IC 0.039, t = 3.2, corrected p = 0.07 |
| Models | 53 tuning settings, 25 more variants | Momentum 0.0385, LightGBM 0.0253, Elastic Net 0.0191, ridge 0.0117 |
| Expressions | 2,060 in the main search; 57,680 in all 28 | Average IC of the best 20 fell from 0.024 in search years to 0.004 afterwards |
| Portfolios | 24 | None has a reliable alpha after correction. Probability of overfitting 31% |

**Two results looked better than the summary suggests.** They are given here because leaving them out would be selective.

- Seven LightGBM variants had an IC with t above 3 in 2011 to 2014, up to t = 4.9 with mean-reversion factors only (IC 0.027). None had a higher IC than momentum, and beating it was the test. In the holdout, tuned LightGBM had an IC of 0.0004.
- One-day reversal (`rev_1`) reached t = 4.8 over 2006 to 2015, but 2.9 in the test windows that decide H1. It breaks even at about 4 bps a trade there.

## How many attempts there were

| Tried | Number |
|---|---|
| Factors | 60 |
| Model settings in tuning | 53 |
| Expressions in the main search | 2,060 |
| Portfolios | 24 |
| **Counted in the published reports** | **2,197** |
| Further models scored on 2011 to 2014: factor sets, untuned LightGBM, equal weight, with expressions | 25 |
| Expressions in eight repeats with other penalty weights, search years only | 16,480 |
| **All attempts on real returns** | **18,702** |

The published reports call 2,197 "all trials". That was wrong: the last two groups were run and published, but not counted. The final review found this. The chance that momentum's advantage is more than luck (deflated Sharpe ratio) becomes smaller:

| Attempts | Chance |
|---|---|
| 2,197 | 0.9% |
| 18,702 | 0.2% |

No conclusion changes. The frozen reports are left as they were, with this correction beside them. Not included: 19 searches on shuffled returns, repeats after corrections with the same settings, 64 portfolios made later for the terminal, and one run to test the workflow.

These figures come from the corrected data. See the [audit](RESEARCH_AUDIT.md) for the earlier ones. Reports: [factors](../artifacts/public/factors/factor_research_report.md), [models](../artifacts/public/models/model_comparison_report.md), [expressions](../artifacts/public/discovery/symbolic_discovery_report.md), [portfolios](../artifacts/public/portfolio/portfolio_report.md).

## How the holdout was run

1. The rules and [manifest](../artifacts/final_evaluation_manifest.json) were committed and pushed as `4ce2285`, and all checks passed there.
2. `latentalpha-holdout open` ran once, on that commit. Its output was committed unchanged.
3. A separate calculation from the vendor's CSV files, without project code, gave the same 11 universes from 2015 to 2017, the same IC, and the same daily value of the top 10, top 20 and universe portfolios (largest gap 0.000006%).
4. Afterwards only the layout of the report changed: a character that broke a table, and total returns in place of yearly ones, which are undefined for 2015. No result was recalculated.

**How independent is it?** No model, factor choice, expression or portfolio rule had seen 2016 or 2017. Three smaller contacts are disclosed. Data-quality checks counted large price moves over all dates. The rule against tiny volumes was written knowing that DryShips split in 2016 and 2017. The source contains only companies that survived to 2017, which no protocol can repair.

The holdout is now used. Any further idea needs new data for a fair test.
