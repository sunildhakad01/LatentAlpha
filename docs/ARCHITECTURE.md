# Architecture

Research runs offline and writes small aggregate artifacts. The public app only reads them.

```
Kaggle zip ─┐
            ├─► data ─► factors ─► models ──────┐
French CSV ─┘    │         ▲                    ├─► portfolio ─► backtesting
                 │     discovery ◄──────────────┘         │
                 └─► validation (splits used by all)      ▼
                              statistics, explainability, monitoring
                                                          │
                              reviewed aggregates ─► artifacts/public ─► dashboard
```

## Modules

| Module | Responsibility | Exists now |
|---|---|---|
| `config` | Strict typed settings and fingerprint | Yes |
| `data` | Acquisition, panel, quality checks, universe, DuckDB access, French and SEC adapters | Yes |
| `validation` | Purged walk-forward splits, holdout protection, negative controls | Yes |
| `factors`, `discovery` | Engineered factors; closed-grammar symbolic search | Yes |
| `models` | Momentum, linear and LightGBM models | Yes |
| `statistics` | IC inference, multiple testing, regimes, overfitting | Yes |
| `portfolio`, `backtesting` | Constrained weights; cost-aware simulation, metrics, attribution | Yes |
| `explainability` | SHAP and linear contributions, stability, permutation importance | Yes |
| `monitoring` | Decay, drift, market regimes, warnings and promotion rules | Yes |
| `terminal` | Exploratory portfolios and small files for the research terminal | Yes |

## Factor study

`latentalpha-factors` reads the store and never loads holdout prices.

| Output | Contents | Location |
|---|---|---|
| `factor_values.parquet`, `labels.parquet`, `factor_ic_daily.parquet` | Factor values, targets with entry and exit times, daily IC | `data/research/<profile>/`, local only |
| `factor_registry.json` | Definitions, rationale, selection result for every factor | `artifacts/public/factors/` |
| `factor_statistics`, `_quantiles`, `_correlations`, `_decay`, `_rolling_ic` (Parquet) | Aggregate results | `artifacts/public/factors/` |
| `factor_research_report.md` | Generated report | `artifacts/public/factors/` |

The research profile takes about 30 seconds on 4 threads, with 2.7 GB of memory.

## Model comparison

`latentalpha-models split` writes the split manifest. `latentalpha-models run` refuses to start if it differs, and never loads prices from 2015 or later.

| Output | Contents | Location |
|---|---|---|
| `oof_predictions.parquet`, `trial_daily_ic.parquet`, `models/*.txt` | Out-of-fold scores, daily IC of every tuning trial, native LightGBM files | `data/research/<profile>/`, local only |
| `experiment.json` | Parameters, feature order, windows, seed, commit and result of every model; all trials | `artifacts/public/models/` |
| `model_metrics`, `model_comparisons`, `model_daily` (Parquet) | Aggregate results | `artifacts/public/models/` |
| `model_comparison_report.md` | Generated report | `artifacts/public/models/` |

The research profile takes about 7 minutes and 1.7 GB of memory. LightGBM uses two threads, with two searches side by side.

## Data store

Built by `latentalpha-data` under `data/`, which Git ignores.

| Path | Contents |
|---|---|
| `raw/` | Verified archive, `manifest.json` with provenance, cached SEC responses |
| `extracted/<checksum>/` | Source CSV files |
| `store/<profile>/panel/year=*/` | Daily panel, sorted by security and date within each year |
| `store/<profile>/securities.parquet` | One row per source file, with type and coverage |
| `store/<profile>/universe.parquet` | Membership periods, up to the holdout |
| `store/<profile>/quarantine.parquet` | Rejected rows and reasons |
| `store/<profile>/benchmark.parquet` | SPY, in the same schema |
| `store/french/`, `store/fundamentals.parquet` | Risk factors; SEC facts |

`latentalpha.data.store.connect` opens these as DuckDB views and hides the holdout. A build replaces the previous store only after every critical check passes.

`available_at` is the session's closing time in UTC, including early closes. Decisions made at that moment trade no earlier than the next session.

## Rules between layers

- Polars is used up to the model matrix. Pandas appears only where a model library needs it.
- Panels are keyed by `(date, ticker)` and stored as Parquet; DuckDB queries them in place.
- `dashboard/` never imports `latentalpha` and never downloads data.
- Every run records its configuration fingerprint, Git commit, lockfile hash and source file hashes.

## Measured budgets

Measured on 4 cores and 16 GB, the same shape as a public GitHub runner. The benchmark uses random noise, not market data (`scripts/benchmark_budget.py`).

| Item | Measured |
|---|---|
| Kaggle archive | 516 MB zipped; about 1.6 GB extracted, half of it duplicates |
| All stocks in memory | 674 MB |
| All stocks as Parquet | 231 MB |
| Reading and auditing every file | 7 seconds |
| Model matrix, 520,000 rows × 60 factors | 125 MB |
| One LightGBM ranking fit, 100 trees, 4 threads | 7.4 seconds; 521 MB peak |
| Research environment installed | About 1.1 GB |
| Dashboard environment installed | About 440 MB |
| Dashboard server memory after one visit | About 100 MB |

**Estimated research run:** 20 trials × 4 folds at 300 trees is under 30 minutes per model and horizon, so two model types and three horizons need roughly 2 to 3 hours. That fits the 5-hour limit in `research.yaml` and GitHub's 6-hour job limit. It is an estimate until Stage 03 measures it.

## Artifact limits

| Limit | Value | Basis |
|---|---|---|
| One published file | 5 MB | Fast loading; GitHub warns at 50 MiB and blocks at 100 MiB |
| All published artifacts | 25 MB | Keeps clones and app start fast |
| Dashboard memory target | 500 MB | Streamlit lists 690 MB guaranteed and 2.7 GB maximum |
| Research peak memory | 12 GB | 16 GB runner, with headroom |

## Platforms

**GitHub Actions.** Standard runners are [free for public repositories](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), with 4 vCPUs, 16 GB of memory and 14 GB of disk. Jobs stop after [6 hours](https://docs.github.com/en/actions/reference/limits). CI downloads no market data. Workflows, limits and recovery are described in [deployment](DEPLOYMENT.md). If the repository becomes private, runners drop to 2 vCPUs and 8 GB and use paid minutes after the free allowance.

**Streamlit Community Cloud.** Its [documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud) (source read at commit `d2e93fa`) sets these requirements:

- Entrypoint: `dashboard/app.py`.
- Choose **Python 3.11** in advanced settings, because it is not the default.
- Dependency files beside the entrypoint take priority over the root, so `dashboard/requirements.txt` is used and `uv.lock` is not.
- The person deploying needs admin rights on the repository.
- Apps sleep after 12 hours without visitors. Resource limits are dated February 2024 and may change.

## Symbolic discovery

`latentalpha-discover` needs the split manifest and model parameters from the model comparison. It searches the first training window, freezes the result, then compares on the validation years.

| Output | Contents | Location |
|---|---|---|
| `symbolic_factor_values.parquet` | Value of each kept expression for every stock and session | `data/research/<profile>/`, local only |
| `discovered_expressions.json` | Kept expressions with their metrics, search settings, counts, controls and the H3 decision | `artifacts/public/discovery/` |
| `candidate_statistics`, `evolution_history`, `symbolic_model_metrics` (Parquet) | Every distinct candidate; progress of all 28 searches; model comparison | `artifacts/public/discovery/` |
| `symbolic_discovery_report.md` | Generated report | `artifacts/public/discovery/` |

It takes 9 to 11 minutes with four single-threaded workers: about 1.9 GB for the main process and 1.4 GB per worker. The main search alone takes about a minute.

## Portfolios and backtest

`latentalpha-backtest` needs the results of the model comparison and symbolic discovery, and the French tables. It refits the models, scores every universe member, and simulates 24 portfolios and two benchmarks at six cost levels. It never loads prices from 2015 or later. Settings are in `configs/portfolio.yaml`.

| Output | Contents | Location |
|---|---|---|
| `portfolio_weights.parquet`, `trades.parquet` | Target and executed weight, and every trade, by stock | `data/research/<profile>/`, local only |
| `equity_curves.parquet` | Daily value, cash, exposure, returns before and after costs, notional and charges | Same folder; returns and growth only, without SPY, in `artifacts/public/portfolio/` |
| `risk_metrics.json`, `factor_attribution.json`, `cost_sensitivity.parquet` | Metrics, H4, H5 and overfitting; factor regressions; results at each cost | `artifacts/public/portfolio/` |
| `portfolio_report.md` | Generated report | `artifacts/public/portfolio/` |

It takes about a minute and 1.6 GB of memory.

## Audit and holdout

`latentalpha-audit` repeats the negative controls on development data and invented markets. It writes `negative_controls.json` and `negative_controls_report.md` to `artifacts/public/audit/`.

`latentalpha-holdout` has three actions:

| Action | What it does |
|---|---|
| `rehearse` | Repeats 2011 to 2014 through the holdout code and compares with the published results. Loads nothing from 2015 |
| `freeze` | Writes `artifacts/final_evaluation_manifest.json`: settings, choices, commit, and hashes of code, data and results |
| `open` | Checks the committed manifest, extends the universe to 2017-11-10, runs once and writes to `artifacts/public/holdout/`. Refuses if anything changed or if results exist |

Security-level weights and trades of the holdout stay in `data/research/holdout_*/`.

## Explanations and monitoring

Two commands, run in this order. Settings are in `configs/monitoring.yaml`.

`latentalpha-explain` needs the saved models from `latentalpha-models run`. It never loads prices from 2015 or later. It writes to `artifacts/public/explainability/`:

| File | Content |
|---|---|
| `global_importance.parquet` | Contribution share, positive and negative parts, and permutation loss per model, year and input |
| `contribution_by_value.parquet` | Mean contribution in each tenth of an input |
| `local_explanations.json` | 48 single predictions without stock or date |
| `explainability.json`, `explainability_report.md` | Record, checks and report |

`latentalpha-monitor` never loads prices from 2016 or later. It writes to `artifacts/public/monitoring/`:

| File | Content |
|---|---|
| `rolling_ic.parquet`, `decay_summary.parquet` | Skill by horizon and over time |
| `signal_behaviour.parquet`, `correlation_changes.parquet` | Turnover, autocorrelation, links between factors |
| `feature_drift.parquet`, `feature_distributions.parquet` | Comparison with the training data |
| `market_regimes.parquet`, `regime_performance.parquet` | Labels and skill per regime |
| `monthly_checks.parquet` | The warnings, replayed month by month |
| `model_metadata.json`, `monitoring_manifest.json` | Model versions; size and checksum of every file |
| `monitoring.json`, `monitoring_report.md` | Record and report |

## Research terminal

`latentalpha-terminal` takes about 70 seconds and 1.9 GB. It loads no price from 2015 or later. Settings are in `configs/terminal.yaml`.

| File | Content | Location |
|---|---|---|
| `studio_returns.parquet` | Daily returns before costs and shares traded of 80 portfolios and the universe | `artifacts/public/terminal/` |
| `concentration.parquet`, `rolling_beta.parquet` | Concentration after each trade; beta to SPY at month-ends | same |
| `terminal.json`, `terminal_manifest.json` | Record of the run; checksum of every artifact | same |
| `decisions`, `contributions`, `prices` (Parquet) | Rankings, explanations and prices of single stocks | `data/terminal/`, local only |

The app in `dashboard/` reads these and the other published files. It never imports `latentalpha`.

| Module | Role |
|---|---|
| `app.py` | Navigation, brand and survivorship notice |
| `views/` | One file per page; only the open page runs |
| `terminal/data.py` | DuckDB queries with named columns and filters, checksums, caching, errors for the reader |
| `terminal/compute.py` | Costs, drawdowns and risk measures on at most 1,000 daily returns |
| `terminal/charts.py`, `terminal/ui.py` | Plotly style; headings, guarded sections, source lines |

Measured on 27 December 2026 in a clean environment with only `dashboard/requirements.txt`, on the 4-core development container:

| | |
|---|---|
| Server ready | 0.5 s (1.4 s the first time) |
| First page in a browser | 1.3 to 2.3 s |
| Change of page | 0.1 to 0.5 s |
| Memory at rest / after every page twice / with five visitors | 78 / 248 / 242 MB |

`LATENTALPHA_ARTIFACTS` and `LATENTALPHA_STOCK_FILES` point the app at other folders.
