# Implementation plan

Each stage ends with a review. No stage starts until the previous exit criteria are met.

| Stage | Work | Exit criteria |
|---|---|---|
| **01 Foundation** | Specification, configuration, splits, CI, feasibility | Tests pass; blockers reported |
| **02 Data** (done) | Download and hash check, cleaning, security-type filter, point-in-time universe, French and SEC loaders, holdout guard | Met: traded value checked on 14 more stocks; large universe moves reviewed; removing future rows changes no past universe |
| **03 Factors** (done) | Forward-return labels, 60 factors, IC statistics, selection | Met: protocol frozen first; leakage tests pass for every factor; H1 reported (not supported) |
| **04 Baselines and LightGBM** (done) | Momentum and linear models, LightGBM regression and ranking, bounded tuning, feature-set comparison | Met: H2 reported (not supported); trial log complete. SHAP followed in stage 08 |
| **05 Symbolic discovery** (done) | Grammar, interpreter, evolution, noise controls, comparison with models | Met: no code execution path; H3 reported (not supported); every attempt counted |
| **06 Portfolio** (done) | Backtest engine, six portfolio rules, costs, benchmarks, risk attribution, overfitting probability | Met: design frozen first; every equity curve reproduced by a separate calculation; H4 (not supported) and H5 (supported through costs only) reported |
| **07 Audit and holdout** (done) | Adversarial audit, negative controls, corrections, protocol freeze, one holdout run | Met: six defects fixed; freeze committed before opening; result published although negative |
| **08 Explanations and monitoring** (done) | SHAP and linear contributions, decay, drift, market regimes, warnings and promotion rules, dashboard page | Met: published scores reproduced exactly before explaining; no holdout prices reloaded; false-alarm rates measured; page loads files only |
| **09 Research terminal** (done) | Nine pages in Streamlit, precomputed exploratory portfolios, checks of every file | Met: every control tested; loss of any single file handled; 16 studio portfolios equal the published ones; memory below 250 MB |
| **10 Automation and deployment** | CI in four jobs, research and release workflows, bundles with manifests, deployment guide | Workflows run on GitHub, where a full run reproduced all 13 published tables exactly; the clean start is tested. App live at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/), as reported by the owner. **Open: checks of the public address** |
| **11 Final evaluation** | Second look at all of it, reproduction from a fresh copy, data and model cards, acceptance report | Met: no critical defect; eight smaller ones, six corrected; figures recalculated; [acceptance report](ACCEPTANCE_REPORT.md) written. [v1.0.0](https://github.com/sunildhakad01/LatentAlpha/releases/tag/v1.0.0) released |

## What is left

1. The public terminal is at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/). Its [checks](DEPLOYMENT.md#check-the-result) have not been recorded yet.
2. Further research needs data with delisted companies and a new holdout. See the [failure analysis](FAILURE_ANALYSIS.md).
