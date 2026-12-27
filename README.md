# latentAlpha

A reproducible research engine for discovering and testing cross-sectional alpha factors in US equities. It asks whether factors, stock-ranking models and evolved symbolic expressions predict *relative* returns out of sample, and whether anything survives trading costs.

It is not a price predictor or a trading system. It never sends orders.

**Status: Stage 01, foundation.** There are no research results yet. The data pipeline starts in Stage 02.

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

## Documentation

| Document | Contents |
|---|---|
| [Research protocol](docs/RESEARCH_PROTOCOL.md) | Hypotheses, tests, validation design, literature |
| [Data sources](docs/DATA_SOURCES.md) | What was verified, licences, known defects |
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
