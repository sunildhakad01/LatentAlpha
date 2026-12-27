# Failure analysis

Why nothing worked, how sure that is, and what went wrong on the way. Figures are from [experiment results](EXPERIMENT_RESULTS.md) and carry the same survivorship warning.

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

## Why each idea failed

### Momentum looked good and then did not hold

- **It was picked as the best of many.** It had the highest IC among 60 factors and all models, and the portfolio was the best of its group. The best of many is flattered by luck. The deflated Sharpe ratio had put the chance of beating luck at 1%, and at 0.2% once [every attempt](EXPERIMENT_RESULTS.md#how-many-attempts-there-were) is counted.
- **Its development return was mostly known risk.** Beta was 1.32. With six risk factors the alpha was 6.6% a year with t = 0.89. In the holdout it was -2.6%.
- **It depended on the period.** IC by year ran 0.033, 0.048, 0.053, 0.019 in 2011 to 2014, 0.065 in 2015, then -0.046 in 2016 and 0.033 in 2017.
- **Concentration made it risky for no gain.** In the holdout it had nearly twice the universe's volatility and a lower return.

One reading is that momentum is real but irregular, and that 2016 was a bad year for it. This data cannot separate that from pure luck.

### LightGBM did not beat one simple factor

- The usable signal is weak. In development, ridge reached an IC of 0.012 with the same inputs, and LightGBM 0.025.
- LightGBM learns something: random features and swapped labels gave it an IC near zero. It does not learn enough. In 2016 to 2017 its IC was 0.0004.
- Ranking (LambdaRank) did worst in development, with an IC of -0.007.
- Every trained model ranked stocks worse than momentum alone in development. Stage 08 showed part of the reason: the yearly factor selection admitted 12-1 month momentum in 2013 and 2014 but not in 2011 and 2012. In the two years that used it, shuffling it cost LightGBM 0.024 of IC, far more than any other input. That is not the whole reason. The LightGBM variant with all 60 factors had momentum every year and still reached a mean IC of only 0.027, against 0.039 for momentum alone. Weighing many weak factors may have diluted the strongest one, which was not tested.

### Evolved expressions memorised their search years

- Average IC fell from 0.024 to 0.004 once the search window ended.
- The best expression used three factors already in the list. The search recombined inputs rather than finding a new effect.
- 3 of 19 searches on swapped returns reached a fitness at least as good as the real one.

### Regimes and horizons could not be told apart

Turbulent sessions had a lower IC in all three periods. The gap was never close to significant: the periods have 138, 128 and 89 such sessions, and neighbouring ones are almost the same observation.

## Could the pipeline have missed a real effect?

Yes, a small one. With an effect planted in invented markets:

| True IC | Found with t > 3 |
|---|---|
| 0.046 | 10 of 10 |
| 0.019 | 3 of 10 |

Realistic single-factor effects are closer to the second row. Four years and 200 stocks are too little to confirm them. That is a limit of the design, not evidence that they do not exist.

## What went wrong in the work

| Failure | Found in | How | Lesson |
|---|---|---|---|
| Dividends missing before March 2011 | Stage 02 | Comparison with a second source | Test the vendor's claims on both ends of the sample |
| Expressions ranked only stocks with a later price | Stage 05 | Separate recalculation | Whether a value exists can leak the future too |
| Two known volume errors documented, not corrected | Stage 07 | Review of the universe | A documented defect is still a defect |
| Universe membership decided by later splits | Stage 07 | Looking at the smallest volumes | Adjusted data carries the future in its rounding |
| Tests that could not fail | Stage 07 | Mistakes planted on purpose | Passing tests prove little until something makes them fail |
| Significance tests too lenient for slow signals | Stage 07 | Random signals on real returns | Check the test on data where the answer is known |

| 16,505 attempts left out of the trial count | Stage 11 | Comparing the count with the published tables | Count from the records, not from memory |
| A total return of 56.9% instead of 56.8% in the summary | Stage 11 | A new test on hand-written tables | Test every number that is copied by hand |
| Instructions that overwrote the frozen results | Stage 11 | Following the README in a fresh copy | Test the instructions, not only the code |

None of these changed a conclusion. They could have, had any result been close to its threshold.

## What would be needed to learn more

1. **Data with delisted companies and unadjusted prices.** Without it, no positive result could be trusted. The free sources examined do not provide it, and paid data needs the owner's approval.
2. **A longer or wider sample.** More stocks and years are the only cure for low power.
3. **A new holdout.** 2015 to 2017 has been used.
4. **Fewer, better-founded candidates.** Every extra attempt raises the bar for all others.

Changing the strategy because of these results, and testing it again on the same years, would prove nothing.
