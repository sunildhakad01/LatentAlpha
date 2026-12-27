# What the models used

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

Validation years 2011 to 2014. The last session loaded is 2014-12-31.

**These are associations, not causes.** A contribution shows how a model used an input. It does not show that the input moves prices. Correlated inputs share credit in arbitrary ways, and a model can lean on noise. None of these models was selected: the frozen strategy is 12-1 month momentum, whose score is simply the stock's own past return and needs no explanation.

## Can the explanations be trusted?

| Check | Result |
|---|---|
| Saved scores reproduced before explaining | 799,488 scores, largest gap 0 |
| Published yearly IC reproduced | largest gap 0 |
| Base plus contributions equals the score | largest gap 3e-09 |
| Importance order in two halves of the sample | rank correlation 0.98 or higher |

Each model and year is explained on up to 2,000 rows: 50 evenly spaced sessions with 40 random stocks each. LightGBM uses SHAP TreeExplainer. Ridge and Elastic Net use coefficient times standardised input.

## Stability from year to year

| Model | Mean IC | 95% interval | Importance order, average agreement | Lowest pair of years | Shared top-5 inputs | Inputs with a constant direction |
|---|---|---|---|---|---|---|
| Ridge | 0.0117 | -0.0062 to 0.0281 | 0.53 | 0.39 | 63% | 9 of 9 |
| Elastic Net | 0.0191 | -0.0004 to 0.0373 | 0.29 | -0.03 | 56% | 6 of 6 |
| LightGBM regression, tuned | 0.0253 | 0.0070 to 0.0425 | 0.46 | 0.31 | 47% | 7 of 9 |
| LightGBM ranking, tuned | -0.0074 | -0.0273 to 0.0126 | 0.50 | 0.21 | 64% | 6 of 9 |

Agreement is a rank correlation between years; 1 is perfect. An input that a year did not use counts as zero. Each year selects its own inputs from earlier data, which lowers agreement.

## Importance by model

The yearly columns show each input's share of all contributions; a dash means the input was not selected that year. *IC lost* is the drop in daily IC when the input is shuffled among the stocks of each session, over the years that used it. Shuffling one of several similar inputs understates it, because the others stand in.

### Ridge

Its own IC cannot be told from zero, so the IC lost says little.

| Input | 2011 | 2012 | 2013 | 2014 | A high value | IC lost | 95% interval |
|---|---|---|---|---|---|---|---|
| `vwapdev_5` | 21% | 23% | 20% | 16% | lowers | 0.0018 | -0.0019 to 0.0055 |
| `mom_5` | 21% | 23% | 19% | 15% | lowers | 0.0002 | -0.0040 to 0.0041 |
| `rev_1` | 14% | 17% | 14% | 11% | raises | 0.0008 | -0.0007 to 0.0023 |
| `mom_252_21` | – | – | 21% | 20% | raises | 0.0114 | -0.0020 to 0.0242 |
| `pvcorr_60` | 9% | 8% | 8% | 6% | lowers | -0.0010 | -0.0025 to 0.0006 |
| `vwapdev_20` | – | 13% | 8% | 6% | lowers | -0.0026 | -0.0048 to -0.0006 |

### Elastic Net

Its own IC cannot be told from zero, so the IC lost says little.

| Input | 2011 | 2012 | 2013 | 2014 | A high value | IC lost | 95% interval |
|---|---|---|---|---|---|---|---|
| `vwapdev_5` | 39% | 38% | 36% | 37% | lowers | 0.0036 | -0.0038 to 0.0101 |
| `mom_5` | 37% | 54% | 23% | 18% | lowers | -0.0003 | -0.0070 to 0.0063 |
| `mom_252_21` | – | – | 37% | 42% | raises | 0.0194 | -0.0015 to 0.0403 |
| `corrinstab_60` | 13% | – | – | 3% | lowers | -0.0007 | -0.0044 to 0.0032 |
| `pvcorr_60` | 10% | 0% | 4% | 0% | lowers | -0.0002 | -0.0010 to 0.0008 |
| `rev_1` | 1% | 8% | 0% | 0% | raises | 0.0002 | -0.0001 to 0.0005 |

### LightGBM regression, tuned

Its own IC is above zero, so the IC lost carries some information.

| Input | 2011 | 2012 | 2013 | 2014 | A high value | IC lost | 95% interval |
|---|---|---|---|---|---|---|---|
| `mom_5` | 29% | 48% | 21% | 16% | lowers | 0.0022 | -0.0049 to 0.0095 |
| `vwapdev_5` | 23% | 31% | 26% | 25% | lowers | 0.0053 | 0.0002 to 0.0103 |
| `mom_252_21` | – | – | 27% | 28% | raises | 0.0242 | 0.0058 to 0.0418 |
| `rev_1` | 5% | 10% | 8% | 8% | raises | 0.0019 | 0.0008 to 0.0030 |
| `pvcorr_60` | 10% | 1% | 9% | 5% | lowers | -0.0004 | -0.0019 to 0.0010 |
| `corrinstab_60` | 13% | – | – | 5% | lowers | -0.0014 | -0.0058 to 0.0031 |

### LightGBM ranking, tuned

Its own IC cannot be told from zero, so the IC lost says little.

| Input | 2011 | 2012 | 2013 | 2014 | A high value | IC lost | 95% interval |
|---|---|---|---|---|---|---|---|
| `mom_5` | 12% | 27% | 19% | 14% | lowers | -0.0021 | -0.0065 to 0.0018 |
| `rev_1` | 12% | 27% | 16% | 10% | raises | -0.0031 | -0.0067 to 0.0002 |
| `vwapdev_5` | 11% | 15% | 14% | 11% | lowers | -0.0005 | -0.0033 to 0.0021 |
| `mom_252_21` | – | – | 17% | 18% | raises | 0.0010 | -0.0080 to 0.0115 |
| `vwapdev_20` | – | 10% | 10% | 14% | lowers | -0.0039 | -0.0078 to -0.0003 |
| `pvcorr_60` | 10% | 6% | 8% | 7% | lowers | 0.0004 | -0.0015 to 0.0028 |

**Large contributions are not the same as useful ones.** In the only model with skill above zero, `mom_5` moves the scores most (29% on average) and losing it costs 0.0022 of IC. Losing `mom_252_21` costs 0.0242, in the 2 years that used it.

## Two single predictions

LightGBM regression, 2014, from the middle session of the sample. Cases are chosen by a fixed rule, not for their looks. Values are shown as bands from 1 (lowest) to 10 (highest), because single-stock data may not be published.

**Highest score of 200 stocks.** Base 0.0000, raised by 0.0208, lowered by 0.0030, giving 0.0178. The six largest parts:

| Input | Value band | Contribution |
|---|---|---|
| `mom_252_21` | 10 of 10 | +0.0113 |
| `vwapdev_5` | 1 of 10 | +0.0043 |
| `mom_5` | 2 of 10 | +0.0039 |
| `rev_1` | 10 of 10 | -0.0026 |
| `relvol_1_20` | 8 of 10 | +0.0006 |
| `corrinstab_60` | 5 of 10 | +0.0005 |

**Lowest score of 200 stocks.** Base 0.0000, raised by 0.0054, lowered by 0.0373, giving -0.0319. The six largest parts:

| Input | Value band | Contribution |
|---|---|---|
| `mom_252_21` | 1 of 10 | -0.0217 |
| `vwapdev_5` | 9 of 10 | -0.0038 |
| `rev_1` | 1 of 10 | -0.0036 |
| `corrinstab_60` | 9 of 10 | -0.0033 |
| `pvcorr_60` | 1 of 10 | +0.0031 |
| `mom_5` | 8 of 10 | -0.0018 |

All 48 cases are in `local_explanations.json`.

## Run

42 seconds, 1,127 MB peak memory. Version 1.0.0, commit `3146533`.
