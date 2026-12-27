# Research audit

Stage 07. The code, data and published results were reviewed as if they were wrong. Checks used source code, raw vendor files and separate recalculations, not the existing documentation. Development data only. The holdout was opened later, once the defects below were fixed.

**Outcome.** Six defects confirmed, all fixed. One was serious for the research design, though its effect on results was small. No look-ahead was found in features, labels, models, portfolio decisions or fills. One weakness in the significance tests remains and is now measured.

## Confirmed defects

| Id | Severity | Defect | File and function |
|---|---|---|---|
| D1 | High | Later reverse splits decided whether DryShips was in the universe | `data/universe.py::form_universe` |
| D2 | High | Berkshire Hathaway B ranked near the top of the universe on a volume 50 times too high | `data/universe.py::form_universe`, `data/kaggle_us.py` |
| D3 | Low | The optimiser crashed when no stock was eligible | `portfolio/construction.py::covariance` |
| D4 | Medium | The tests could not notice several serious mistakes | `tests/factor_data.py` and others |
| D5 | Low | Misplaced decimal points in the low or high passed cleaning | `data/panel.py::row_violations` |
| D6 | Low | Machine-readable results lacked the survivorship warning | `write_public` in four modules |

For every defect in the code, a regression test was written first and seen to fail.

### D1. Future splits decided universe membership

- **Evidence.** The vendor divides old volumes by later splits and rounds to whole numbers. After its 2016 and 2017 reverse splits, DryShips shows volumes of 0 to 7 in 2009. It met the "traded on 60 of 63 days" rule only when rounding did not give zero, and was a member for four quarters.
- **Reproduce.** Read `drys.us.txt` for 2009, or run `test_a_stock_whose_volume_was_rounded_away_cannot_qualify` on the commit before the fix.
- **Impact.** Future information entered training and search years. Its volume factors were noise. No portfolio from 2011 to 2014 was affected directly.
- **Correction.** The median volume over the 63 days must be at least 100 units. What remains: excluding such a stock also depends on later splits. Only unadjusted data could remove that.

### D2. A known data error shaped the universe

- **Evidence.** Traded value of BRK-B drops 40-fold on 2010-01-21, the day of its 50-for-1 split, because the vendor adjusted earlier volumes twice. It ranked 1st to 4th in 17 quarters. Its true turnover was near $50 million a day, below the entry level. AIG has the opposite error from September 2008 to June 2009. Both were documented before this audit but left in place.
- **Reproduce.** Compare close × volume on 2010-01-20 and 2010-01-21, or run `test_sessions_with_wrong_volume_do_not_count` before the fix.
- **Impact.** 17 of 40 universes held a stock that did not qualify. Training and search years only.
- **Correction.** The sessions concerned count as untraded. A scan for lasting steps in traded value, over all actively traded securities from 2005 to 2015, found no third case.

### D3. No eligible stock caused a crash

- **Evidence.** Found while removing prices at random. `ledoit_wolf` rejects an empty table, although the protocol says to hold cash.
- **Reproduce.** `test_no_eligible_stock_means_cash`.
- **Impact.** None on published results.
- **Correction.** The fallback now applies.

### D4. Tests that could not fail

- **Evidence.** 32 mistakes were planted one at a time in copies of the code, and the tests were run. At first, eleven went unnoticed. In the invented test market every stock was always a member, so ignoring membership changed nothing. Other gaps: later prices could go missing without a check, and the risk-free rate, the cost of the benchmark, and the volatility threshold were not tested end to end.
- **Impact.** The published code had none of these mistakes. A later change could have introduced one silently.
- **Correction.** Membership in the test market now changes every 63 sessions, twelve outsiders with extreme returns test for contamination (`tests/leakage/test_membership.py`), and separate calculations check attribution and regimes. All planted mistakes are now caught except one that has no effect, because labels are masked again later.

### D5. Misplaced decimal points

- **Evidence.** Example: BXP on 2007-01-17 with open 90.1, high 90.4, low 0.8874, close 90.0. Such rows are consistent, so they passed. Six such rows since 2005 belong to stocks that are members at some time.
- **Reproduce.** `test_bad_rows_are_quarantined_with_a_reason`.
- **Impact.** Distorts the range-based factors of one stock for up to 60 sessions. None of the six rows falls in the model test years 2011 to 2014.
- **Correction.** Rows are quarantined when the low is under one eighth of both open and close, or the high over eight times both. Real falls within a day, such as May 2010, stay.

### D6. Missing warnings

The reports had the survivorship warning, but the JSON records did not. They do now.

## One prediction, followed from raw data to return

Four decisions (2011-02-25, 2012-08-31, 2013-10-18 and 2014-12-19) were rebuilt from the vendor's CSV files with separate pandas code that cannot see later rows. Example for the third:

| Step | Date and time | Check |
|---|---|---|
| Universe formed | 2013-08-28 close | Used from 2013-08-29; 200 members |
| Last model training decision | 2012-11-20 | Its return was known 21 sessions before 2013 began |
| Early-stopping split | Inside the training window | Purged in the same way |
| Factors calculated | 2013-10-18 close (20:00 UTC) | Raw history cut at that row; all nine model inputs agree |
| Model score | After the close | Saved LightGBM file on the rebuilt inputs gives the stored scores and the same top ten |
| Portfolio decided | After the close | Same ten stocks |
| Trade | 2013-10-21 open (13:30 UTC) | Fill price equals the raw open; cost is 10.0 bps of the traded amount |
| Label | Opens of 2013-10-21 and 2013-10-28 | Identical ranks |
| Reported return | Daily close | Whole equity curve rebuilt separately; same yearly return |

Two inputs differed at first for one stock, Pioneer (PXD). The separate code had used a vendor row that the pipeline had rejected for a misplaced decimal point. After removing that row they agree.

## Adversarial checks

| Check | Result |
|---|---|
| Look-ahead bias | None found. Raw files were scrambled after 2012-06-29 and 2014-03-14 and the whole pipeline rebuilt (the second date again after the corrections): membership, up to 160,800 scores per model and all portfolio weights up to those dates were identical |
| Survivorship bias | **Present and not removable.** Only securities still listed in 2017 exist in the source |
| Future universe selection | D1 and D2. Otherwise formed from trailing data and used from the next session |
| Cross-sectional leakage | None. Ranks use members of the same day only |
| Rolling calculations | Match direct formulas; a planted one-day shift is caught |
| Overlapping labels | Handled by lags of at least 10 sessions and blocks of at least 20 |
| Purging | Correct for training, tuning and early stopping; every planted error is caught |
| Preprocessing leakage | None. Scaling and PCA are fitted on training rows |
| Hyperparameter overfitting | Tuning uses 2008 to 2010 only, before every test year |
| Symbolic contamination | None. The search window ends 2010-11-22 |
| Multiple testing | Counted: 60 factors, 53 model configurations, 2,060 expressions, 24 portfolios. Stage 11 found this count [incomplete](#final-review-stage-11) |
| Adjusted prices | Factors do not depend on price or volume level. Dividends are missing before 2011-03-11 |
| Delisting returns | **Missing.** No source provides them |
| Short selling | **Unrealistic.** A flat 0.5% borrow rate and full availability. Marked theoretical and barred from selection |
| Portfolio accounting | All 26 books rebuilt separately in Stage 06, to within 0.00001%; hand-worked cases in `test_engine.py` |
| Benchmark | Universe and SPY use the same sessions, costs and prices. SPY also lacks dividends before 2011-03-11 |
| Unsupported significance | **Partly.** See below |

## Negative controls

Details are in the [control report](../artifacts/public/audit/negative_controls_report.md). `latentalpha-audit` repeats them.

| Control | Expected | Observed |
|---|---|---|
| Everything after three dates rewritten | No earlier value changes | No change in 403,848 training rows, all scores and 167 weekly decisions |
| 20 sets of random features | IC near zero | Ridge 0.0004 and LightGBM -0.0010 on average, against 0.0117 and 0.0253 with real factors |
| 20 label sets with return paths swapped in 63-session blocks | IC near zero | -0.0006 and 0.0003 |
| Invented markets without an effect | Nothing found | 0 of 10 fits with t above 3 |
| Invented markets, strong effect (IC 0.046) | Found | 10 of 10 fits with t above 3, at about 80% of the possible IC |
| Invented markets, weak effect (IC 0.019) | Often missed | 3 of 10 fits with t above 3 |
| Hand-worked accounting cases | Exact | Exact (`tests/unit/test_engine.py`) |

**What this says about the results.** The pipeline does not create skill from nothing. LightGBM's IC of 0.025 is more than noise. The weak-effect markets show the other side: in four years of data, a true IC near 0.02 is usually missed.

**The significance tests are too lenient for slow signals.** Among random signals that change over about a year, 11.2% had \|t\| above 1.96 instead of 5%, and 2.2% had \|t\| above 3 instead of 0.3%. The lags cover overlapping labels, not rankings that hardly move. No claim in this project rests on such a test, so no published conclusion changes. The correction would only make H1, which already fails, harder to pass.

**Momentum against luck.** Its IC of 0.0385 beat all 1,000 random signals of equal speed. That is a low bar: such signals do not bet on groups of similar stocks, as momentum does. Its Sharpe ratio was matched by 5% of 300 random ten-stock portfolios. Neither figure allows for momentum being the best of many candidates.

## Effect of the corrections

Every development experiment was run again under unchanged rules. 22 of 8,000 membership entries changed, all before June 2010.

| Result | Before | After |
|---|---|---|
| Largest change in any factor's IC (test windows) | | 0.0003 |
| Factors passing H1 | 0 of 60 | 0 of 60 |
| Tuned LightGBM, IC | 0.0244 | 0.0253 |
| LightGBM minus momentum, IC (97.5% interval) | -0.0141 (-0.050 to 0.015) | -0.0132 (-0.049 to 0.016) |
| Best 20 expressions, average IC in search years and after | 0.028 and 0.003 | 0.024 and 0.004 |
| Gain from adding expressions: Elastic Net, LightGBM | -0.0020, 0.0005 | 0.0004, 0.0033 |
| Chosen portfolio | Momentum, top 10 | The same, with identical returns |
| Probability of overfitting (Sharpe) | 37% | 31% |
| Chance of beating luck, all trials counted | 2% | 1% |
| H1 to H5 | No, no, no, no, costs only | The same |

The momentum portfolio did not change because it needs no training and its universe was correct from 2011. The search found almost the same best expression, with one input replaced by a close relative.

## Final review, Stage 11

The finished project was reviewed again: the code behind the results was read, headline figures were recalculated with new code, and a fresh copy was installed and run as a newcomer would. **No critical or high defect was found.** The generated results were right, except that their count of all trials was too low. One number copied by hand was wrong (F8).

| Id | Severity | Defect | Outcome |
|---|---|---|---|
| F1 | Medium | The README and the terminal told readers to write their own results over the frozen ones. The files then fail their checksums, which stops the terminal's pages and the tests | Fixed: `scripts/reproduce.sh` writes to `data/runs/`; a test guards the instructions |
| F2 | Medium | 16,505 attempts were run and published but left out of "all trials" | Corrected in [experiment results](EXPERIMENT_RESULTS.md#how-many-attempts-there-were), with a test. The frozen reports keep the old count of 2,197. The correction weakens the case for momentum |
| F3 | Low | Seven LightGBM variants with t above 3 and the strongest reading of one-day reversal were in the detailed reports but not in the summary | Added to the summary |
| F4 | Low | The scale test assumes that the vendor adjusted volume for dividends. Nobody had written this down or checked it | Checked on 13 days for two stocks: true within 0.2% ([data card](DATA_CARD.md)) |
| F5 | Low | No instructions for the demo pipeline; several measured budgets and risk states were out of date | Fixed |
| F6 | Low | LightGBM 4.7.0 and Pillow 13.0.0 have published weaknesses without a fix | Neither can be reached from outside ([deployment](DEPLOYMENT.md#security)). No automatic scan exists |
| F7 | Low | Some modules import private helpers of others, such as `_git` in `models/experiment.py` | Open. No effect on results, and changing frozen research code has a cost |
| F8 | Low | The summary gave the universe's total return for 2011 to 2014 as 56.9%. The result is 56.8% | Fixed. Tests now compare the main tables in the summary with the results |

A suspicion that proved wrong: later dividends might have reached the liquidity ranking and the `amihud` factors through adjusted prices. They do not, because of F4.

**Recalculated without project code:**

| What | Largest gap |
|---|---|
| Return, volatility, Sharpe ratio, drawdown and six-factor alpha with its t-value, for 25 portfolios in three periods | 0.0000004 |
| The strategy's daily value from 2011 to 2014, from the CSV files | 0.000002% |
| Momentum's IC in the same years, from the CSV files | 0.0001: the published model table gives stocks without a value the middle rank |
| Interval of the holdout IC, with another random seed | -0.048 to 0.025, against -0.049 to 0.026 |
| Probability of overfitting, on every tenth split | 30%, against 31% |

**Test coverage:** 91% of lines and branches. The weakest parts are the command that repeats the negative controls (46%), the builder of the terminal files (55%) and the holdout command (77%). Their results are checked by other tests, but part of the code only runs by hand.

## Limitations that are not defects

1. **Survivorship.** The size of the bias is unknown. It favours risky stocks that recovered, which is what a momentum portfolio holds.
2. **Vendor data.** One unofficial, adjusted source. Rounded prices and volumes, 2017 tickers, dividends only from 2011.
3. **The candidate and the portfolio were chosen on the same four years.** Development results are therefore optimistic.
4. **2015 is not untouched**, because Stage 03 used it in factor statistics.
5. **No crisis in the test years.** Only 2011 was turbulent.
6. **The factor list comes from published research**, whose authors had already seen this period.
7. **Market impact, spreads, margin and taxes are not modelled.**
8. **Factor returns** come from a recent file that has been revised since.
