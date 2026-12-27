# Implementation plan

Each stage ends with a review. No stage starts until the previous exit criteria are met.

| Stage | Work | Exit criteria |
|---|---|---|
| **01 Foundation** | Specification, configuration, splits, CI, feasibility | Tests pass; blockers reported |
| **02 Data** (done) | Download and hash check, cleaning, security-type filter, point-in-time universe, French and SEC loaders, holdout guard | Met: traded value checked on 14 more stocks; large universe moves reviewed; removing future rows changes no past universe |
| **03 Factors** (done) | Forward-return labels, 60 factors, IC statistics, selection | Met: protocol frozen first; leakage tests pass for every factor; H1 reported (not supported) |
| **04 Baselines and LightGBM** (done) | Momentum and linear models, LightGBM regression and ranking, bounded tuning, feature-set comparison | Met: H2 reported (not supported); trial log complete. SHAP moved to stage 07, because no LightGBM model was kept |
| **05 Symbolic discovery** (done) | Grammar, interpreter, evolution, noise controls, comparison with models | Met: no code execution path; H3 reported (not supported); every attempt counted |
| **06 Portfolio** (done) | Backtest engine, six portfolio rules, costs, benchmarks, risk attribution, overfitting probability | Met: design frozen first; every equity curve reproduced by a separate calculation; H4 (not supported) and H5 (supported through costs only) reported |
| **07 Holdout and release** | One holdout run, SHAP, public dashboard | Tagged commit; result published whatever it shows |

## Stage 07 starts with

1. The strategy for the holdout is 12-1 month momentum: top 10, equal weight, weekly, 10 bps one way. Nothing about it may change after the holdout is opened.
2. Before opening it, write down the pass rule. The development result is not significant, so a good holdout year alone should not count as proof.
3. Loading prices from 2015 needs an explicit switch in the backtest command, which refuses them today.
