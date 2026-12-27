# latentAlpha

A reproducible research engine for discovering and testing cross-sectional alpha factors in US equities. It asks whether factors, stock-ranking models and evolved symbolic expressions predict *relative* returns out of sample, and whether anything survives trading costs.

It is not a price predictor or a trading system. It never sends orders.

**Status: Stage 06, portfolios and backtest.** All five hypotheses have been tested on development data. No reliable advantage was found:

- **H1, single factors: not supported.** None of 60 factors passed. Twelve-month momentum came closest. [Factor report](artifacts/public/factors/factor_research_report.md)
- **H2, LightGBM adds value: not supported.** Plain 12-1 month momentum ranked stocks better than every model in 2011 to 2014, though not by a statistically clear margin over LightGBM regression. It stays as the candidate. [Model report](artifacts/public/models/model_comparison_report.md)
- **H3, evolved expressions help: not supported.** The best 20 of 2,060 candidates averaged an IC of 0.028 in the search years and 0.003 in 2011 to 2014. Adding them improved no model. [Discovery report](artifacts/public/discovery/symbolic_discovery_report.md)

- **H4, effects vary by horizon or volatility: not supported.** The signal looked weaker in turbulent markets, but there were too few such days to be sure. [Portfolio report](artifacts/public/portfolio/portfolio_report.md)
- **H5, costs and risk erode gains: supported**, but only on the cost part, which passes almost by construction. Costs took 1.8% a year from the chosen portfolio.

The chosen portfolio, the top 10 stocks by 12-1 month momentum, returned 23.1% a year after costs in 2011 to 2014. Holding every eligible stock returned 12.0% and SPY 15.3%. That gap is not statistically reliable (95% interval -4.8% to 28.7% a year above the universe). Its Sharpe ratio was below SPY's, 0.91 against 1.00, and known risk factors explain most of its excess return.

The final holdout has not been opened.

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

> **Read this before trusting any future result.** The source dataset holds only companies still trading in 2017. Failed and acquired companies are missing, so results describe survivors and are not achievable historical returns. See [data sources](docs/DATA_SOURCES.md).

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

If the download is blocked, get the zip yourself and add `--archive path/to/archive.zip` to the first command. An optional extra is `latentalpha-data fundamentals <CIK>`, which needs `LATENTALPHA_SEC_USER_AGENT` set to identify you to the SEC.

## Documentation

| Document | Contents |
|---|---|
| [Research protocol](docs/RESEARCH_PROTOCOL.md) | Hypotheses, tests, validation design, literature |
| [Data sources](docs/DATA_SOURCES.md) | What was verified, licences, known defects |
| [Data quality](docs/DATA_QUALITY.md) | Measured size, coverage, failures and universe |
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, compute and storage budgets |
| [Decisions](docs/DECISIONS.md) | Engineering decisions and reasons |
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
