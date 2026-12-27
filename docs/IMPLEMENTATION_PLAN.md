# Implementation plan

Each stage ends with a review. No stage starts until the previous exit criteria are met.

| Stage | Work | Exit criteria |
|---|---|---|
| **01 Foundation** | Specification, configuration, splits, CI, feasibility | Tests pass; blockers reported |
| **02 Data** (done) | Download and hash check, cleaning, security-type filter, point-in-time universe, French and SEC loaders, holdout guard | Met: traded value checked on 14 more stocks; large universe moves reviewed; removing future rows changes no past universe |
| **03 Factors** (done) | Forward-return labels, 60 factors, IC statistics, selection | Met: protocol frozen first; leakage tests pass for every factor; H1 reported (not supported) |
| **04 Baselines and LightGBM** (done) | Momentum and linear models, LightGBM regression and ranking, bounded tuning, feature-set comparison | Met: H2 reported (not supported); trial log complete. SHAP moved to stage 07, because no LightGBM model was kept |
| **05 Symbolic discovery** (done) | Grammar, interpreter, evolution, noise controls, comparison with models | Met: no code execution path; H3 reported (not supported); every attempt counted |
| **06 Portfolio** | Constraints, costs, risk attribution, overfitting probability | H4 and H5 reported |
| **07 Holdout and release** | One holdout run, public dashboard | Tagged commit; result published whatever it shows |

## Stage 06 starts with

1. The candidate is 12-1 month momentum. No model or expression replaced it.
2. The overfitting probability must cover all configurations tried so far: 60 factors, 53 model configurations and 57,680 search attempts, of which 2,060 could supply an expression.
3. Before any new search, hold inputs in double precision so that ties are exact while scoring.
