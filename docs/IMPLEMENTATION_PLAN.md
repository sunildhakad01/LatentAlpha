# Implementation plan

Each stage ends with a review. No stage starts until the previous exit criteria are met.

| Stage | Work | Exit criteria |
|---|---|---|
| **01 Foundation** | Specification, configuration, splits, CI, feasibility | Tests pass; blockers reported |
| **02 Data** (done) | Download and hash check, cleaning, security-type filter, point-in-time universe, French and SEC loaders, holdout guard | Met: traded value checked on 14 more stocks; large universe moves reviewed; removing future rows changes no past universe |
| **03 Factors and baselines** | Forward-return labels, 20 then 60 factors, IC statistics, momentum and linear models | Protocol frozen; price-scale and truncation tests pass for every factor; H1 reported |
| **04 LightGBM** | Regression and ranking, bounded tuning, SHAP | H2 reported; trial log complete |
| **05 Symbolic discovery** | Grammar, interpreter, evolution | No code execution path; H3 reported |
| **06 Portfolio** | Constraints, costs, risk attribution, overfitting probability | H4 and H5 reported |
| **07 Holdout and release** | One holdout run, public dashboard | Tagged commit; result published whatever it shows |

## Stage 03 starts with

1. Build labels with the 1-day lag, leaving a label empty when either price is missing.
2. Add a test that multiplies each stock's price history by a constant and checks that no factor changes.
3. Freeze the research protocol before fitting any model.
