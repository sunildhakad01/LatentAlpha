# Research protocol

**Status: frozen on 2026-12-27, before any factor was evaluated.** The Git commit that adds this line contains the factor definitions and evaluation code. Later changes are listed under [amendments](#amendments).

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
| Label | Open(*t+1+h*) / Open(*t+1*) − 1 | A signal known at close *t* can first trade at the next open |
| Horizons | 5, 10 and 20 sessions; **5 is primary** | Tests H4 without choosing the best horizon afterwards |
| Label for ranking | Cross-sectional rank within date, and five even levels from 0 to 4 | Removes market direction and tames outliers |
| Holdout | From 2016-01-04 (470 trading days); for models, from 2015-01-02 | Opened once, on 2026-12-27 |

## Validation

Expanding walk-forward. Training stops 42 trading days before each test window: a 21-day label span (1-day lag plus 20-day horizon) and a 21-day embargo. The last 21 days before the holdout are dropped so that no label uses holdout prices.

Folds on the actual trading calendar, before the first year is lost to factor warm-up:

| Profile | Fold | Last training day | Test window |
|---|---|---|---|
| Research | 1 | 2009-09-29 | 2009-11-30 to 2011-05-31 |
| Research | 2 | 2011-03-30 | 2011-06-01 to 2012-11-29 |
| Research | 3 | 2012-09-27 | 2012-11-30 to 2014-06-03 |
| Research | 4 | 2014-04-02 | 2014-06-04 to 2015-12-01 |
| Demo | 1 | 2013-10-01 | 2013-12-02 to 2014-12-01 |
| Demo | 2 | 2014-10-01 | 2014-12-02 to 2015-12-01 |

Factor selection, preprocessing, Optuna tuning and genetic search all happen inside each training window, using a later part of that window for inner validation. Test windows only score.

**Known gap:** the 2008 crisis falls in training data only. H4 can compare calm and volatile periods, but cannot test crisis behaviour out of sample.

## Return convention

Returns exclude dividends before 2011-03-11 and include them afterwards ([details](DATA_SOURCES.md)). So:

- Rank IC (H1 to H4) is reported for all test dates and separately on each side of that date. The missing dividends are small next to weekly price moves, but they fall more on high-yield stocks.
- Risk-adjusted alpha (H5) uses test dates from 2011-03-11 only, because the French factors include dividends throughout.
- SPY has the same convention as the stocks, so it is a valid like-for-like comparison. It is **not** a total-return benchmark before that date.

## Hypotheses and decision rules

The primary metric is the mean daily Spearman rank correlation (IC) between score and 5-day forward return, pooled over the research test windows. Standard errors use Newey–West with max(2h, ⌊4(T/100)^(2/9)⌋) lags, with a moving-block bootstrap (blocks of at least 4h) as a check.

| | Supported if | Rejected or unproven if |
|---|---|---|
| **H1** Factors predict | At least one factor has \|t\| > 3 and passes a 5% false-discovery-rate test across **all** factors tried, with the same sign in at least 3 of 4 folds | No factor meets all three |
| **H2** LightGBM adds value | For the tuned regressor or the tuned ranker, the IC gain over ridge, Elastic Net **and** 12-1 month momentum has a 97.5% bootstrap interval above zero each time | Any of the three intervals includes zero, for both models |
| **H3** Symbolic factors help | Adding them raises the IC of Elastic Net or LightGBM (97.5% interval above zero), **or** a single expression of at most 7 nodes matches the best manual factor within a pre-set margin of 0.005 IC | Neither holds |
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
4. The 60 initial factors are those in `latentalpha.factors.registry` version 1.0.0. No fundamentals.
5. A window needs 90% of its observations. Missing prices are never filled. Statistics drop missing pairs; a neutral score may be used only as a model input.

## Factor evaluation

**Development period:** universe sessions from 2006-02-27, stopping 21 sessions before the holdout. Descriptive statistics use all of it.

**H1** uses only the pooled test windows and the 5-session horizon, with the three conditions in the table above. The multiple-testing family is all 60 factors. Benjamini–Yekutieli values are shown as a stricter check but do not decide H1.

**Selection** applies these rules in order, to one window of history:

| Rule | Threshold |
|---|---|
| Coverage of universe members | At least 90% |
| Newey–West \|t\| of mean IC | At least 1. Loose on purpose: models combine weak signals |
| Sign of mean IC across four equal subperiods | At least 3 agree with the whole window |
| Rank correlation with an already chosen, stronger factor | At most 0.8 in size |

Turnover, and whether the sign matches the stated rationale, are reported but do not exclude a factor. Selection runs separately inside each training window; models use those lists. A list from the full development period is kept for the final model.

**Family stability** is the median, across a family's factors, of the share of calendar years whose mean IC has the sign of the whole period. Ties go to the higher median absolute IC divided by its standard deviation.

## Model comparison

**Windows.** Models are scored on 2011, 2012, 2013 and 2014. Each year is predicted by models trained on all earlier sessions from 2006-02-27; 2005 only supplies factor history. A training session is dropped if its label is not complete before the validation year, using the label's own exit date, and a further 21 sessions are left out as an embargo. The [split manifest](../artifacts/public/models/split_manifest.json) records the exact dates, and the experiment refuses to run if they change.

**Holdout for models: from 2015-01-02.** Modelling code never loads later prices. Stage 03 had already used 2015 in factor statistics, so the final evaluation reports 2015 separately, and only 2016 onwards counts as untouched.

**Inputs and target.** Inputs are factor percentile ranks within each session. The factor list is chosen inside each training window by the rules above. The regression target is the rank of the 5-session forward return within the session; LambdaRank uses the five relevance levels.

**Models.** Random, 20-session momentum, 12-1 month momentum, equal-weight factor ranks (signs from training), ridge, Elastic Net, and LightGBM regression and LambdaRank, each with starting values and tuned.

**Tuning.** One search per family, only on 2008, 2009 and 2010 (to 2010-11-22) as inner validation years, so no tried configuration can profit from the years used for comparison. Ridge has 5 settings, Elastic Net 8, and each LightGBM family 20 seeded TPE trials, the first being the starting values. The score is the average of half-yearly mean ICs minus 0.5 × their standard deviation. Tuned LightGBM models choose their number of trees by early stopping on the last 126 training sessions, then refit on the whole window with at least 20 trees.

**Candidate rule.** Keep the simple model (either momentum, equal weight, ridge or Elastic Net) with the highest penalised IC: mean of yearly ICs minus 0.5 × their standard deviation. Replace it with a tuned LightGBM model only if that model passes H2.

**Descriptive only.** Comparisons of feature sets (selected, approved, PCA keeping 95% of variance, each family, all factors) use ridge and LightGBM with starting values. They do not change the candidate.

**Error measures.** MAE, RMSE and out-of-sample R² are in rank units, against always predicting the middle rank. They are not computed for LambdaRank, whose scores have no units.

## Symbolic search

**Window.** The search sees decisions from 2006-02-27 to 2010-11-22 only, the training window of the first validation year. Its expressions are then frozen and tested on 2011 to 2014. Using those years for fitness would make the comparison with models meaningless.

**Inputs.** The factors approved on that same window, as percentile ranks within each session. All rolling calculations happen in the registry. A factor that looked weak before 2011, such as 12-1 month momentum, is not added by hand.

**Language.** add, subtract, multiply, protected_divide, absolute, negate, protected_log, minimum, maximum and constants from -1 to 1. Denominators and logarithm inputs are kept at least 0.01 in size. Trees have at most depth 4 and 25 nodes. They are interpreted node by node; no text is ever run as code. Outputs are ranked again within each session.

**Search.** One main search: population 100, 20 generations after the first population, tournament 3, crossover 0.7, mutation 0.2, two elites. At most 2,060 candidates, all counted.

**Fitness.** Mean of the five yearly ICs (2006 to 2010), minus:

| Penalty | Weight | Scale |
|---|---|---|
| Instability | 0.25 | Standard deviation of the yearly ICs |
| Complexity | 0.005 | Nodes ÷ 25 |
| Turnover | 0.02 | Mean change in percentile rank over 5 sessions ÷ ⅓, the value for unrelated ranks; at most 1 |
| Redundancy | 0.02 | Largest absolute rank correlation with an input factor |

The weights are starting assumptions. Their effect is shown by repeating the search with each weight removed and doubled, on the search years only.

**Rejected:** more than 10% missing values, any infinite value, no variation in more than 1% of sessions, more than 25 nodes, or a standard deviation of yearly ICs above 0.06. A repeated structure is counted but not scored again.

**Retained:** up to 20 accepted expressions with a positive mean IC, by fitness, skipping any whose rank correlation with a better one exceeds 0.8.

**Noise controls.** The whole search is repeated 19 times on permuted returns: within each 63-session block, every stock receives another stock's return path. The share of controls that do at least as well as the real search is reported as a p-value. It informs the conclusion but does not decide H3.

**Tests of H3** on 2011 to 2014:

- *Added value:* the IC of Elastic Net or the LightGBM regressor with manual and symbolic factors, minus the same model with manual factors. Parameters are those of the model comparison (LightGBM with starting values). Supported if a 97.5% interval lies above zero for either.
- *Short expression:* the fittest retained expression with 2 to 7 nodes and at least one two-input operator, against the manual factor with the highest absolute IC in those years. It matches if the lower end of the 95% interval of the difference is above -0.005.

The candidate changes only if a combined model beats 12-1 month momentum with a 97.5% interval above zero. Ridge and symbolic-only models are descriptive.

## Portfolios and backtest

**Window.** Scores from 2011 to 2014, the years no model or search was trained on. The first decision is 2011-01-07 and the first trade 2011-01-10. The last valuation is 2014-12-31. Prices from 2015 are not loaded.

**Scores.** 12-1 month momentum (the candidate), tuned ridge, tuned LightGBM regression, and the fittest symbolic expression (`sym_01`). Models are refitted on the same windows as before and score every universe member. The saved out-of-fold file holds only stocks whose later return is known, so it is not used.

**Timing.** Decide after the close of the last session of each week. Trade at the next session's open. Both come from the exchange calendar. A stock is eligible if it is in the universe, has a score and has a closing price that day. Ties keep the order of the security list.

**Portfolios**, for each score:

| Name | Rule |
|---|---|
| Top 10, top 20 | 1/10 or 1/20 each. Unfilled places stay in cash |
| Inverse volatility | Top 20, weights proportional to 1 ÷ 63-session volatility, at most 10% each |
| Minimum variance | Top 20, lowest variance under Ledoit–Wolf covariance over 252 sessions, at most 10% each. Fallback: inverse volatility |
| Long-short | Best 20 at +50% and worst 20 at -50% of equity, equal weights. Net exposure zero, gross 100% |
| Long-short, beta neutral | The same 40 stocks at minimum variance, net zero, gross 100%, at most 10% each, 252-session beta within ±0.01. Fallback: equal weights |

Four scores and six rules make 24 portfolios. All are counted and reported. A turnover limit is available in the optimiser but not used.

**Accounting.** Prices are back-adjusted, so fills at the adjusted open are research proxies, not historical orders. Quantity times adjusted price already contains splits, and dividends from 2011-03-11; none is booked as cash. With a missing open there is no trade. With a missing close the last known price is used and counted. Weights are set after costs, so a long-only portfolio never borrows. If equity reaches zero, the simulation ends.

**Costs.** 0, 5, 10, 20, 25 and 50 bps one way on traded notional; **10 is primary**. Borrowing costs 0.5% a year on short value, negative cash 3%, and idle cash earns nothing. All are assumptions.

**Benchmarks**, over the same sessions and with the same costs: all eligible stocks at equal weight, reset weekly (the main benchmark, because it has the same survivorship), and SPY bought once.

**Choice of strategy.** Among the four long-only momentum portfolios, the one with the highest Sharpe ratio after 10 bps goes to the holdout. The score was already chosen on IC and is not chosen again here. Long-short portfolios are theoretical and cannot be chosen.

**Attribution.** Daily returns above the risk-free rate, from 2011-03-11, on three Fama–French factors, and on five factors plus momentum. Newey–West errors. BH correction over the 24 portfolios.

**H4** uses the candidate score on 2011 to 2014. One test compares IC between calm and turbulent sessions; the other compares mean IC across 5, 10 and 20 sessions. Each must have p < 1%. On simulated noise with overlapping labels, that threshold gave 2.7% to 3.0% false positives per test, close to the intended 2.5%.

**H5** uses the chosen portfolio. It is supported if the 95% interval of net minus gross return, or of six-factor alpha after costs minus gross return above cash, lies below zero. The first is nearly certain, because costs only subtract. The report therefore gives the size, and says whether risk exposure alone supports H5.

**Overfitting.** Probability of backtest overfitting over the 24 portfolios with 16 blocks, for the Sharpe ratio and for return above the universe. The deflated Sharpe ratio is given for 24 trials and for all trials since Stage 03.

## Holdout

Opened once, with `latentalpha-holdout open`, after `artifacts/final_evaluation_manifest.json` is committed. The command refuses to run if code, settings, data or development results differ from the manifest, or if the holdout was opened before. The result is published whatever it shows. The threshold for success is not adjusted afterwards.

**Periods.** 2016-01-04 to 2017-11-10 is the primary period. 2015 is reported separately and decides nothing, because Stage 03 used it in factor statistics.

**What is fixed.** The strategy (the best long-only momentum portfolio by the Stage 06 rule), model parameters, the 20 expressions, the factor list, construction, timing, costs and seed. Models are refitted each January on earlier data only, and factors are selected again inside each training window, as in development.

**Pass rule for the strategy**, in the primary period at 10 bps. It is *confirmed* only if all four hold:

1. The 95% bootstrap interval of the mean IC lies above zero.
2. The mean IC beats 97.5% of 1,000 random signals that change as slowly. The usual tests are too lenient for slow signals ([audit](RESEARCH_AUDIT.md)). This adds to condition 1 and is not enough by itself, because random signals do not bet on groups of similar stocks.
3. The 95% interval of the annual return above the equal-weight universe lies above zero.
4. The six-factor alpha has t > 2.

It is *contradicted* if the mean IC or the return above the universe is negative, and *not confirmed* otherwise. Even a pass would not prove an edge, because the universe holds only survivors.

**Hypotheses.** Each part gets a yes or no in development (2011 to 2014; H1 on its own test windows) and in the primary period:

| | Part | Yes in the primary period if |
|---|---|---|
| H1 | One factor | \|t\| > 3, passes the 5% false-discovery test over all 60, and has the development sign in both years |
| H2 | One | The same rule as in development |
| H3 | Added value | The same rule |
| H3 | Short expression | The same rule, against the factor that was best in development |
| H4 | Regimes; horizons | The same two tests, each at 1% |
| H5 | Costs; risk exposure | The 95% interval of net minus gross return, or of six-factor alpha minus gross return, lies below zero |

| Conclusion | Rule |
|---|---|
| Supported by observed evidence | Every part is yes in both periods |
| Partially supported | At least one part, but not all, is yes in both |
| Not supported | Every part is no in both |
| Inconclusive | The periods disagree and no part is yes in both |

*Not supported* means that no evidence was found, not that the hypothesis is false.

**Power.** About 460 usable decisions are few. With a daily IC deviation near 0.2 and overlapping labels, the standard error of the mean IC is about 0.02. An IC as large as momentum's in development would give t near 2 at best, so a real effect of that size could easily fail to be confirmed.

## Monitoring and explanation

Written before the first run on real data, but after the holdout was opened. It decides nothing about H1 to H5 and changes no model. Settings are in `configs/monitoring.yaml`. All thresholds are conventions, not tuned or proven values.

**Data.** Factors are studied to the end of 2015 and models to the end of 2014, as before. Prices from 2016 on are not loaded again. After 2014, checks use only the daily ICs already published with the holdout results.

**Explanations.** The two tuned LightGBM models are explained with SHAP, ridge and Elastic Net with coefficient times standardised input. Each model must first reproduce its saved out-of-fold scores. The sample per model and year is 50 evenly spaced sessions with 40 random stocks. Permutation importance shuffles one input among the stocks of each validation session, five times. It is called informative only if the 95% interval of the model's own IC lies above zero.

**Decay by horizon** compares the mean IC at 5, 10 and 20 sessions. **Decay over time** looks at one horizon through the years: rolling 63- and 126-session means, sign changes, and a linear trend with HAC errors. Rolling values are dated when the last label was complete. Tests are corrected over all 60 factors within a horizon (Benjamini-Hochberg, 5%).

**Drift.** Raw factor values of the last 63 sessions are compared with the values in the model's training window. PSI uses ten bins of equal reference share, open at both ends, with a floor of 0.0001. Wasserstein distance is divided by the reference interquartile range. An input is flagged if PSI is above 0.25 **and** above the 95th percentile of what 63-session blocks inside the training window reach, or if its missing share rises by more than 5 points.

**Regimes**, known after each close, from SPY:

1. *High volatility* if 20-session volatility is at or above the 80th percentile of its previous 756 sessions (at least 252). The day itself is not in the comparison.
2. Otherwise *bullish* if the 60-session return is above 5%, *bearish* below -5%, and *sideways* in between.

A regime with fewer than 60 sessions or three separate episodes is marked as too thin.

**Monthly checks:**

| Finding | Condition |
|---|---|
| Data freshness warning | Data more than one session old, or under 95% of members with a price |
| Distribution shift warning | At least 25% of the model's inputs flagged at two month-ends in a row |
| Sustained IC deterioration | 63- and 126-session mean IC both below zero at three month-ends in a row |
| Candidate retraining | Either warning on shift or deterioration, or the yearly refit. It trains a challenger and replaces nothing |
| Promotion | All of: data never used before, at least 252 sessions, 97.5% interval of the IC gain over the selected model above zero, own IC interval above zero, tests passed, owner's approval |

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

## Amendments

The first four changes were made before freezing and before any result was seen. Those marked Stage 04 came after the factor results, but before any model was fitted. Those marked Stage 05 came after the model results, but before any search. Those marked Stage 06 came after the search, but before any portfolio was simulated.

| Date | Change | Reason |
|---|---|---|
| 2026-12-27 | Label moved from close-to-close to open-to-open | Owner's Stage 03 specification |
| 2026-12-27 | Horizons changed from 1, 5 and 21 to 5, 10 and 20 sessions | Owner's Stage 03 specification |
| 2026-12-27 | Results split at 2011-03-11, and H5 limited to later dates | Missing dividends found in Stage 02 |
| 2026-12-27 | Factor evaluation, selection and stability rules added | Needed before the first evaluation |
| 2026-12-27, Stage 04 | Models use yearly validation windows from 2011 to 2014 and a holdout from 2015-01-02 | Owner's Stage 04 specification |
| 2026-12-27, Stage 04 | H2 made precise: which models, which baselines, and 97.5% intervals because two models are tested | Needed before the first model |
| 2026-12-27, Stage 04 | Model comparison section added | Needed before the first model |
| 2026-12-27, Stage 05 | Symbolic search section made precise: search window, fitness, controls and H3 tests. Interval for added value changed from 95% to 97.5% because two models are tested | Owner's Stage 05 specification; written before the first search on real data |
| 2026-12-27, Stage 05, after the first run | Expression values are now ranked among all universe members. The first run ranked only stocks with a known forward return, which let missing future prices affect a value on 19 sessions. The search, its rules and its winners are unchanged. The report also compares the search with its own inputs and warns that the noise controls are generous | Independent check of the first run, in which H3 already failed. Its result was: LightGBM -0.0012, Elastic Net -0.0021, short expression -0.0373 |
| 2026-12-27, Stage 06 | Portfolio and backtest section added, with H4 and H5 made precise. Cost levels of 25 and 50 bps added. H4 thresholds set to 1% after a check on simulated noise. A three-factor model is reported next to the six-factor one | Owner's Stage 06 specification; written before the first simulation on real data |
| 2026-12-27, Stage 07 | Universe: the median volume over the 63 days must be at least 100 adjusted units, and sessions with a volume known to be wrong (BRK-B before 2010-01-21, AIG from 2008-09-15 to 2009-06-30) count as untraded. Rows whose low or high is off by a factor of eight or more are quarantined | Defects D1, D2 and D5 in the [audit](RESEARCH_AUDIT.md). Every development experiment is run again under unchanged rules, and the holdout uses the corrected results |
| 2026-12-27, Stage 07 | Holdout section made precise: periods, pass rule, conclusions and the check against random signals | Written before the holdout was opened |
| 2026-12-27, Stage 07, after the holdout | None to rules, models or parameters. Only the layout of the generated report was corrected | See [experiment results](EXPERIMENT_RESULTS.md) |
| 2026-12-27, Stage 08 | Section on monitoring and explanation added | Owner's Stage 08 specification; written before the first run, knowing the holdout result |
| 2026-12-27, Stage 08, after the first run | The regime test is repeated with the regime calendar shifted against the ICs (100 circular shifts). Episodes are counted only where a model has ICs. No threshold changed | The first run flagged 5 of 60 factors. Market spells are long, so the test may see patterns in noise |
| 2026-12-27, Stage 09 | 80 portfolios for the terminal's Backtesting Studio: four scores, 10 to 50 names, weekly or monthly, three weightings. Development window only. 16 repeat published ones; 64 are new and add to the number of configurations tried | Owner's Stage 09 specification. Exploration only: no hypothesis, model or strategy is decided with them |
| 2026-12-27, Stage 10 | Runs from the research workflow may use other horizons and a single model family. They are exploratory, decide no hypothesis and are logged below | Owner's Stage 10 specification |
| 2026-12-27, Stage 11 | None to rules, models, results or thresholds. The number of trials behind the deflated Sharpe ratio was found to be too low; the corrected figure stands beside the frozen one | Final review, finding F2 in the [audit](RESEARCH_AUDIT.md#final-review-stage-11) |

## Log of exploratory workflow runs

Add a line for every run whose settings differ from the published ones, whatever its result.

| Date | Run | Settings | Purpose and result |
|---|---|---|---|
| 2026-12-27 | [52157441347](https://github.com/sunildhakad01/LatentAlpha/actions/runs/52157441347) | demo, 10 sessions, linear models, symbolic search | Test of the workflow. It finished. Its figures were not read and support nothing |
