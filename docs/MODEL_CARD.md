# Model card

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

## Status

**No model here is fit for use with money.** The selected score was contradicted by the holdout. The models remain as evidence and are not updated.

| | |
|---|---|
| Selected score | 12-1 month momentum: price 21 sessions ago ÷ price 252 sessions ago − 1. Nothing is trained |
| Selected portfolio | The ten best stocks, equal weight, weekly |
| Compared with it | Ridge, Elastic Net, LightGBM regression and LambdaRank, evolved expressions |
| Published version | `momentum_12_1+39470f8fd14f` |
| Output | An order of stocks within one day. **Not an expected return** |

## Inputs and target

- **Inputs:** up to 60 factors from price and volume, as ranks among the 200 stocks of the day. No fundamentals, news or sector data.
- **Target:** the rank of the return from the next open to the open five sessions later. LambdaRank uses five levels.
- **Factor choice:** made again inside each training window, by fixed rules.

## Training

| | |
|---|---|
| Windows | Expanding. Each year is predicted by a model trained on earlier years only |
| Gap | Rows with an unfinished target are dropped, and 21 more sessions are left out |
| Tuning | 53 settings on 2008 to 2010, before every comparison year |
| Comparison | 2011 to 2014, 1,000 sessions |
| Holdout | 2016 to November 2017, 464 sessions, opened once |
| Random seed | 20171110. A full run on another machine gave identical tables |
| Cost | 6 minutes and 1.6 GB on four cores; no GPU |

## Results

Mean daily rank correlation (IC) with the next week's return, and its 95% interval:

| Model | Development IC | 95% interval | Holdout IC | 95% interval |
|---|---|---|---|---|
| 12-1 month momentum | 0.0385 | 0.012 to 0.069 | -0.0095 | -0.049 to 0.026 |
| Ridge | 0.0117 | -0.006 to 0.028 | -0.0007 | -0.032 to 0.028 |
| Elastic Net | 0.0191 | -0.000 to 0.037 | -0.0100 | -0.043 to 0.021 |
| LightGBM regression, tuned | 0.0253 | 0.007 to 0.043 | 0.0004 | -0.024 to 0.026 |
| LightGBM LambdaRank, tuned | -0.0074 | -0.027 to 0.013 | -0.0027 | -0.027 to 0.032 |

- LightGBM regression had an IC reliably above zero in development, but not above plain momentum. In the holdout nothing was left.
- As a forecast of the exact rank, every model is useless: the best explains 0.1% of the variation.
- Tests for slow scores such as momentum are too lenient ([audit](RESEARCH_AUDIT.md)).

## What the models use

Short-term reversal and momentum inputs carry most of LightGBM's score. In 2013 and 2014, when 12-1 month momentum was among its inputs, no other input mattered as much. Details are in the [explainability report](../artifacts/public/explainability/explainability_report.md). A contribution shows how a model used an input, not that the input moves prices.

## Monitoring

Skill, input drift and market regimes are replayed month by month on the historical data. There is no live monitoring, because there is no live data. A new model could replace the selected one only on data never used before and with the owner's approval. The deterioration rule is noisy: it fires in 48% of simulated four-year histories although the skill never changes ([report](../artifacts/public/monitoring/monitoring_report.md)).

## Risks of misuse

- Reading a high rank as advice to buy. Rankings of real stocks are therefore not published.
- Quoting the 23.1% a year of 2011 to 2014 without the holdout's shortfall.
- Loading LightGBM model files from strangers: the library has a known weakness there ([deployment](DEPLOYMENT.md#security)). Files are never shared or loaded from outside this project.
