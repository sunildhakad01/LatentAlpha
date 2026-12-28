# Release notes

## v1.0.0 (proposed, not published)

The first complete version of latentAlpha: research, evidence and terminal.

**Finding.** Factors, machine learning and evolved formulas gave no reliable advantage in ranking US stocks by next week's return. The one strategy fixed beforehand earned 14.7% a year in 2016 to November 2017; an equal holding of all eligible stocks earned 19.1%. Four of five hypotheses are not supported. The fifth, that costs reduce gains, is partly supported.

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

**Contents**

- Data checks, 60 factors, four model types, symbolic search, backtest, risk attribution, a single-use holdout, explanations and monitoring.
- Published totals with checksums, and a nine-page terminal that reads them, at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/). The public address has not been checked by the review.
- One command that repeats the study and compares it with the published tables.

**Corrections since the results were frozen**

- 18,702 attempts were made on real returns, not 2,197. The chance that momentum's advantage was more than luck falls from 0.9% to 0.2%.
- The universe's total return for 2011 to 2014 is 56.8%, not 56.9%.
- Instructions no longer lead readers to overwrite the frozen results.

**Known limits.** Only companies that still traded in 2017. Assumed costs. 22 months of holdout. Data end in 2017. Linux and Python 3.11 only. No code licence chosen. See the [acceptance report](ACCEPTANCE_REPORT.md).

**Not included:** market data, results for single stocks and trained models.

To publish, the owner approves this text and the tag. The tag belongs on a commit of `main` whose checks have passed. The bundle is made by the release workflow, described in [deployment](DEPLOYMENT.md).
