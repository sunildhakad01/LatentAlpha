# latentAlpha

A reproducible research engine for discovering and testing cross-sectional alpha factors in US equities. It asks whether factors, stock-ranking models and evolved symbolic expressions predict *relative* returns out of sample, and whether anything survives trading costs.

It is not a price predictor or a trading system. It never sends orders.

**Status: Stage 10, automation and deployment. The research is complete, and no reliable advantage was found.** The terminal is ready for Streamlit Community Cloud but not deployed yet.

| Hypothesis | Conclusion |
|---|---|
| H1: single factors predict returns | Not supported: 0 of 60 passed, in development and in the holdout |
| H2: LightGBM adds value over simple models | Not supported |
| H3: evolved expressions help | Not supported: average IC fell from 0.024 in the search years to 0.004 afterwards |
| H4: effects vary by horizon or volatility | Not supported |
| H5: costs and risk erode gains | Partially supported; the cost part passes almost by construction |

One strategy was frozen for the holdout: each week, the ten stocks with the best 12-1 month momentum. Returns after costs of 10 bps:

| | Strategy, a year | All eligible stocks | SPY |
|---|---|---|---|
| 2011 to 2014, development | 23.1% | 12.0% | 15.3% |
| 2016 to November 2017, holdout | **14.7%** | **19.1%** | 19.3% |

Its ranking skill was also slightly negative in the holdout (IC -0.0095, 95% interval -0.049 to 0.026). The good development result did not hold.

Read more: [results](docs/EXPERIMENT_RESULTS.md), [why it failed](docs/FAILURE_ANALYSIS.md), [audit](docs/RESEARCH_AUDIT.md), [holdout report](artifacts/public/holdout/holdout_report.md), [monitoring](artifacts/public/monitoring/monitoring_report.md), [what the models used](artifacts/public/explainability/explainability_report.md).

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

> **Read this before using any result.** The source dataset holds only companies still trading in 2017. Failed and acquired companies are missing, so results describe survivors and are not achievable historical returns. See [data sources](docs/DATA_SOURCES.md).

## Research terminal

![Research Overview](docs/images/terminal-overview.png)

Nine pages show the published results, each with the file and version behind it. The Backtesting Studio combines a score, a number of stocks, a timetable, weights and costs on 2011 to 2014. It is for exploration and supports no conclusion.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 if needed.

```bash
uv sync --locked
```

```bash
uv run pytest
```

```bash
uv run streamlit run dashboard/app.py
```

No account, API key or market data is needed for any of these.

## Build the data

About 2 GB of disk and 5 GB of memory are needed. The first command downloads 516 MB from Kaggle without a login.

```bash
uv run latentalpha-data acquire
```

```bash
uv run latentalpha-data build
```

```bash
uv run latentalpha-factors
```

The last command evaluates the factors in about 30 seconds. The model comparison takes about 7 minutes:

```bash
uv run latentalpha-models run --publish artifacts/public/models
```

The symbolic search needs the model results and takes about 10 minutes:

```bash
uv run latentalpha-discover --models artifacts/public/models --publish artifacts/public/discovery
```

The backtest needs both sets of results and the Kenneth French factors. It takes about a minute:

```bash
uv run latentalpha-data factors
```

```bash
uv run latentalpha-backtest --publish artifacts/public/portfolio
```

The negative controls take about 20 minutes. The rehearsal repeats the development results through the holdout code in about 4 minutes:

```bash
uv run latentalpha-audit
```

```bash
uv run latentalpha-holdout rehearse
```

`latentalpha-holdout open` was run once and refuses to run again.

Explain the models and replay the monitoring, about two minutes together:

```bash
uv run latentalpha-explain
```

```bash
uv run latentalpha-monitor
```

Prepare the terminal, about 70 seconds. This also creates the rankings and prices of single stocks, which stay on your computer because the price source does not clearly allow them to be republished:

```bash
uv run latentalpha-terminal
```

After any other change to `artifacts/`, refresh the checksums that the terminal compares:

```bash
uv run latentalpha-terminal --manifest-only
```

If the download is blocked, get the zip yourself and add `--archive path/to/archive.zip` to the first command. An optional extra is `latentalpha-data fundamentals <CIK>`, which needs `LATENTALPHA_SEC_USER_AGENT` set to identify you to the SEC.

## Documentation

| Document | Contents |
|---|---|
| [Research protocol](docs/RESEARCH_PROTOCOL.md) | Hypotheses, tests, validation design, literature |
| [Experiment results](docs/EXPERIMENT_RESULTS.md) | Every result and the conclusion on each hypothesis |
| [Failure analysis](docs/FAILURE_ANALYSIS.md) | Why nothing worked, and what would be needed |
| [Research audit](docs/RESEARCH_AUDIT.md) | Defects found and fixed, negative controls, limitations |
| [Data sources](docs/DATA_SOURCES.md) | What was verified, licences, known defects |
| [Data quality](docs/DATA_QUALITY.md) | Measured size, coverage, failures and universe |
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, compute and storage budgets |
| [Decisions](docs/DECISIONS.md) | Engineering decisions and reasons |
| [Deployment](docs/DEPLOYMENT.md) | Workflows, releases, hosting, rollback and limits |
| [Risk register](docs/RISK_REGISTER.md) | Risks and controls |
| [Implementation plan](docs/IMPLEMENTATION_PLAN.md) | Stages and exit criteria |
| [AGENTS.md](AGENTS.md) | Rules for every contributor, human or AI |

## Reproducing the data audit

Download the archive from the address in [data sources](docs/DATA_SOURCES.md), extract it to a new folder under `data/` (ignored by Git), then run:

```bash
uv run python scripts/audit_kaggle.py data/kaggle artifacts/feasibility/kaggle_us_stocks_audit.json
```

## Licence

No code licence has been chosen, so default copyright applies. Market data is not included in this repository.
