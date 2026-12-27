# Implementation plan

Each stage ends with a review. No stage starts until the previous exit criteria are met.

| Stage | Work | Exit criteria |
|---|---|---|
| **01 Foundation** | Specification, configuration, splits, CI, feasibility | Tests pass; blockers reported |
| **02 Data** | Download and hash check, cleaning, security-type filter, point-in-time universe, French loader, labels, holdout guard | Extended dollar-volume check; large moves reviewed; removing future rows changes no past universe |
| **03 Factors and baselines** | 20 then 60 factors, IC statistics, momentum and linear models | Protocol frozen; price-scale and truncation tests pass for every factor; H1 reported |
| **04 LightGBM** | Regression and ranking, bounded tuning, SHAP | H2 reported; trial log complete |
| **05 Symbolic discovery** | Grammar, interpreter, evolution | No code execution path; H3 reported |
| **06 Portfolio** | Constraints, costs, risk attribution, overfitting probability | H4 and H5 reported |
| **07 Holdout and release** | One holdout run, public dashboard | Tagged commit; result published whatever it shows |

## Stage 02 starts with

1. Compare dollar volume with a second source for about 20 stocks, including some with large dividends or several splits.
2. Define the common-stock filter and check the top 200 by hand at several dates.
3. Test how much survivorship matters: compare the equal-weighted universe with the French market return over development dates only.
