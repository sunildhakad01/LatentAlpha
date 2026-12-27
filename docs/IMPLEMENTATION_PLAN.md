# Implementation plan

Each stage ends with a review. No stage starts until the previous exit criteria are met.

| Stage | Work | Exit criteria |
|---|---|---|
| **01 Foundation** | Specification, configuration, splits, CI, feasibility | Tests pass; blockers reported |
| **02 Data** (done) | Download and hash check, cleaning, security-type filter, point-in-time universe, French and SEC loaders, holdout guard | Met: traded value checked on 14 more stocks; large universe moves reviewed; removing future rows changes no past universe |
| **03 Factors** (done) | Forward-return labels, 60 factors, IC statistics, selection | Met: protocol frozen first; leakage tests pass for every factor; H1 reported (not supported) |
| **04 Baselines and LightGBM** (done) | Momentum and linear models, LightGBM regression and ranking, bounded tuning, feature-set comparison | Met: H2 reported (not supported); trial log complete. SHAP moved to stage 07, because no LightGBM model was kept |
| **05 Symbolic discovery** | Grammar, interpreter, evolution | No code execution path; H3 reported |
| **06 Portfolio** | Constraints, costs, risk attribution, overfitting probability | H4 and H5 reported |
| **07 Holdout and release** | One holdout run, public dashboard | Tagged commit; result published whatever it shows |

## Stage 05 starts with

1. Compare symbolic factors with 12-1 month momentum, the current candidate, as well as with models.
2. Search only inside training windows, on the windows in `split_manifest.json`.
3. Count every evaluated expression as a trial.
