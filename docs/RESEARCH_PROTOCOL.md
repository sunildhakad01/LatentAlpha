# Research protocol

**Status: draft.** It is frozen, with a dated commit, before any Stage 03 model is fitted. Later changes are listed as amendments.

## Question and scope

Among US stocks that survived to 2017, do factors and models rank next-week returns out of sample, and does the ranking keep value after costs and known risk exposures?

Survivorship limits what may be claimed. Conclusions apply to this survivor sample only. See [data sources](DATA_SOURCES.md).

## Sample design

| Item | Choice | Reason |
|---|---|---|
| Sample | 2005-02-25 to 2017-11-10 | First date with a broad cross-section |
| Universe | Top 200 by trailing 63-day median dollar volume | Liquid names; uses past data only |
| Eligibility | 252 days of history and a price on the formation date, allowing 3 missing days; no preferred shares, warrants, units or ETFs; one share class per company | Supports one-year factors |
| First membership | 2006-02-27 | After one year of history |
| Re-formation | Every 63 trading days | Limits turnover from membership changes |
| Label | Return from close *t+1* to close *t+1+h* | A signal at close *t* cannot trade at that close |
| Horizons | 1, 5 and 21 days; **5 is primary** | Tests H4 without choosing the best horizon afterwards |
| Label for ranking | Cross-sectional rank within date | Removes market direction and tames outliers |
| Holdout | From 2016-01-04 (470 trading days) | Opened once |

## Validation

Expanding walk-forward. Training stops 43 trading days before each test window: a 22-day label span (1-day lag plus 21-day horizon) and a 21-day embargo. The last 22 days before the holdout are dropped so that no label uses holdout prices.

Folds on the actual trading calendar, before the first year is lost to factor warm-up:

| Profile | Fold | Last training day | Test window |
|---|---|---|---|
| Research | 1 | 2009-09-25 | 2009-11-27 to 2011-05-27 |
| Research | 2 | 2011-03-28 | 2011-05-31 to 2012-11-28 |
| Research | 3 | 2012-09-25 | 2012-11-29 to 2014-06-02 |
| Research | 4 | 2014-03-31 | 2014-06-03 to 2015-11-30 |
| Demo | 1 | 2013-09-27 | 2013-11-29 to 2014-11-28 |
| Demo | 2 | 2014-09-29 | 2014-12-01 to 2015-11-30 |

Factor selection, preprocessing, Optuna tuning and genetic search all happen inside each training window, using a later part of that window for inner validation. Test windows only score.

**Known gap:** the 2008 crisis falls in training data only. H4 can compare calm and volatile periods, but cannot test crisis behaviour out of sample.

## Return convention

Returns exclude dividends before 2011-03-11 and include them afterwards ([details](DATA_SOURCES.md)). So:

- Rank IC (H1 to H4) is reported for all test dates and separately on each side of that date. The missing dividends are small next to weekly price moves, but they fall more on high-yield stocks.
- Risk-adjusted alpha (H5) uses test dates from 2011-03-11 only, because the French factors include dividends throughout.
- SPY has the same convention as the stocks, so it is a valid like-for-like comparison. It is **not** a total-return benchmark before that date.

## Hypotheses and decision rules

The primary metric is the mean daily Spearman rank correlation (IC) between score and 5-day forward return, pooled over the research test windows. Standard errors allow for overlapping labels (Newey–West, at least 5 lags), with a block bootstrap as a check.

| | Supported if | Rejected or unproven if |
|---|---|---|
| **H1** Factors predict | At least one factor has \|t\| > 3 and passes a 5% false-discovery-rate test across **all** factors tried, with the same sign in at least 3 of 4 folds | No factor meets all three |
| **H2** LightGBM adds value | IC gain over **both** ridge/elastic net and 12-1 month momentum has a 95% bootstrap interval above zero | The interval includes zero for either baseline |
| **H3** Symbolic factors help | Adding them raises model IC (95% interval above zero), **or** a single expression of at most 7 nodes matches the best manual factor within a pre-set margin of 0.005 IC | Neither holds |
| **H4** Effects vary | A joint test rejects equal IC across horizons or volatility regimes at 5%, after correction | Not rejected. This does not prove effects are constant |
| **H5** Costs and risk erode gains | Net return at 10 bps one way, or five-factor-plus-momentum alpha, is significantly below the gross result | Both remain close to gross |

Regimes use trailing 63-day market volatility, split at the training-window median.

Also reported, whatever the result: probability of backtest overfitting, number of trials, turnover, and costs at 0, 5, 10 and 20 bps one way. The costs are assumptions, because the data has no bid-ask spreads.

### Statistical power

A lower bound on noise is the sampling error of a rank correlation, 1/√(N−1) per date. Real ICs vary more, so doubling it is a rough working guess. Non-overlapping 5-day periods needed for t = 3:

| Profile | Stocks | Test periods | Smallest detectable mean IC, best case | At twice the noise |
|---|---|---|---|---|
| Research | 200 | 302 | 0.012 | 0.024 |
| Demo | 30 | 100 | 0.056 | 0.111 |

**The demo profile shows that the pipeline runs. It cannot support or reject any hypothesis.**

## Factor rules

1. Rolling windows end at *t*. No centred windows and no backfilling.
2. Factors must not change if a stock's whole price history is multiplied by a constant. This removes the leak from later price adjustment, and a test will enforce it.
3. Cross-sectional ranking and winsorising use one date at a time.
4. Initial families: momentum, reversal, volatility, liquidity, volume, price range and market beta. No fundamentals.

## Symbolic search

Expressions use a closed list of typed operators, at most depth 4, and are interpreted node by node. Fitness is training-window IC less penalties for size and for correlation with existing factors. Every evaluated expression counts as a trial: up to about 2,000 per search (100 × 20).

## Holdout

Opened once, after the protocol, features, models and parameters are frozen and tagged. The result is published whatever it shows. The threshold for success is not adjusted afterwards.

## What the literature changes here

| Source | Decision it drives |
|---|---|
| Gu, Kelly, Xiu (2020), *Review of Financial Studies* 33(5), 2223–2273. [doi:10.1093/rfs/hhaa009](https://doi.org/10.1093/rfs/hhaa009) | Reports gains from trees through nonlinear interactions, and that momentum, liquidity and volatility signals dominate. We test trees against regularised linear models and start with those families. Their sample is far broader, so their effect sizes are not expected here |
| Fama, French (1993), *Journal of Financial Economics* 33(1), 3–56. [doi:10.1016/0304-405X(93)90023-5](https://doi.org/10.1016/0304-405X%2893%2990023-5) | H5 regresses strategy returns on published risk factors rather than reporting raw returns |
| Kakushadze (2016), *101 Formulaic Alphas*. [arXiv:1601.00991](https://arxiv.org/abs/1601.00991) | Model for the operator grammar. Average holding periods of 0.6 to 6.4 days motivate the 1- and 5-day horizons and make costs central. Formulas needing industry codes, market value or VWAP cannot be reproduced |
| López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ISBN 9781119482086, ch. 7 | Purging and embargo |
| Bailey, Borwein, López de Prado, Zhu, *The Probability of Backtest Overfitting*, *Journal of Computational Finance*. [doi:10.21314/JCF.2016.322](https://doi.org/10.21314/JCF.2016.322) | Record the return series of every trial so overfitting probability can be computed by symmetric cross-validation. The paper warns that a holdout alone is unreliable |
| Harvey, Liu, Zhu (2016), *Review of Financial Studies* 29(1), 5–68. [doi:10.1093/rfs/hhv059](https://doi.org/10.1093/rfs/hhv059) | Threshold of \|t\| > 3 instead of 2, plus correction across all factors tried |

**How far these were checked.** The arXiv record was opened directly. For the others, titles, authors, venues and DOIs were confirmed through search results from publishers, NBER, RePEc and university repositories; DOI links could not be opened from the development environment and full texts were not read. Sources give 2016 or 2017 for the Bailey et al. issue. Formulas must be checked against the originals when implemented.
