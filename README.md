# latentAlpha

A reproducible research engine that asks one question: can factors, machine learning or evolved formulas rank US stocks by next week's return, well enough to survive costs? **On this data, no reliable advantage was found.**

It is not a price predictor or a trading system, and it never sends orders.

**Live app: [latentalpha.streamlit.app](https://latentalpha.streamlit.app/)**

![Research Overview](docs/images/terminal-overview.png)

## What this project contributes

- **A test that could fail, and did.** Rules, models and one strategy were fixed in a committed manifest. The final years were then opened once.
- **An honest count.** All 18,702 attempts on real returns are listed, including 16,505 that the first reports left out.
- **Checks that the pipeline can find a signal, and does not invent one.** It found effects planted in invented markets and found nothing in noise.
- **Results that anybody can repeat.** One command downloads the data, runs the study and compares it with the published tables.

It does not contribute a profitable strategy or a new method.

## Findings

| Hypothesis | Conclusion |
|---|---|
| H1: single factors predict returns | Not supported: 0 of 60 passed, in development and in the holdout |
| H2: LightGBM adds value over simple models | Not supported |
| H3: evolved expressions help | Not supported: average IC fell from 0.024 in the search years to 0.004 afterwards |
| H4: effects vary by horizon or volatility | Not supported |
| H5: costs and risk erode gains | Partially supported; the cost part passes almost by construction |

The frozen strategy buys the ten stocks with the best 12-1 month momentum each week. Returns after costs of 10 bps:

| | Strategy, a year | All eligible stocks | SPY |
|---|---|---|---|
| 2011 to 2014, development | 23.1% | 12.0% | 15.3% |
| 2016 to November 2017, holdout | **14.7%** | **19.1%** | 19.3% |

Its ranking skill was also slightly negative in the holdout (IC -0.0095, 95% interval -0.049 to 0.026). All 24 portfolios trailed the universe there.

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

Read more: [all results](docs/EXPERIMENT_RESULTS.md), [why it failed](docs/FAILURE_ANALYSIS.md), [audit](docs/RESEARCH_AUDIT.md), [acceptance report](docs/ACCEPTANCE_REPORT.md).

## Method

| Step | What is done |
|---|---|
| Data | 14.9 million daily rows of 7,163 US securities, 1962 to 2017, fixed by checksum |
| Universe | The 200 most traded stocks, chosen again every 63 sessions from earlier data |
| Factors | 60 from price and volume, each with a formula, a reason and an expected direction |
| Models | Ridge, Elastic Net, LightGBM regression and LambdaRank, against simple scores |
| Symbolic search | DEAP evolves formulas from 19 factors. An interpreter with a fixed list of operators runs them; nothing is executed as code |
| Validation | Expanding windows in time order, with a gap for unfinished returns. No shuffling |
| Backtest | Decide at the close, trade at the next open, pay costs, value daily |
| Statistics | Newey–West errors, block bootstrap, false-discovery control, overfitting probability, deflated Sharpe ratio |
| Holdout | 2016 to November 2017, opened once on 27 December 2026 |

The rules are in the [research protocol](docs/RESEARCH_PROTOCOL.md) and the [backtest assumptions](docs/BACKTEST_ASSUMPTIONS.md).

## Architecture

```mermaid
flowchart LR
    K[Kaggle prices<br/>downloaded, never republished] --> P[Checked panel<br/>and universe]
    P --> F[60 factors]
    F --> M[Models]
    F --> S[Symbolic search]
    M --> B[Backtest]
    S --> B
    R[French risk factors] --> B
    B --> A[Published totals<br/>artifacts/public]
    A --> T[Streamlit terminal]
```

The research package `src/latentalpha` makes the results. The app in `dashboard/` only reads the published totals and does not import the package, so it needs about 230 MB of memory. Details are in [architecture](docs/ARCHITECTURE.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 if needed. These need no account, key or market data:

```bash
uv sync --locked
```

```bash
uv run pytest
```

```bash
uv run streamlit run dashboard/app.py
```

## Reproduce the research

Both commands download 516 MB from Kaggle without a login, and write only to `data/`. The demo uses 30 stocks and takes about 2 minutes:

```bash
bash scripts/reproduce.sh demo
```

The full study uses 200 stocks and takes about 15 minutes on four cores. It needs 5 GB of memory and 4 GB of free disk. At the end it compares its 13 tables with the published ones:

```bash
bash scripts/reproduce.sh research
```

It covers the factors, models, symbolic search and portfolios. The holdout is not repeated: `latentalpha-holdout open` ran once and refuses to run again. If Kaggle is blocked, see the [data card](docs/DATA_CARD.md#how-to-get-the-data).

The remaining steps repeat the controls, explanations and monitoring. They need the full study in `data/research/` and **write over files in `artifacts/`**, so they are for maintainers: `latentalpha-audit` (20 minutes), `latentalpha-holdout rehearse` (4 minutes), `latentalpha-explain`, `latentalpha-monitor` and `latentalpha-terminal` (one to two minutes each). After any change to `artifacts/`, run `uv run latentalpha-terminal --manifest-only`.

## Research terminal

Nine pages show the published results, each with the file and version behind it. The Backtesting Studio and the Alpha Monitor:

![Backtesting Studio](docs/images/terminal-studio.png)

![Alpha Monitor](docs/images/terminal-monitor.png)

The app runs on Streamlit Community Cloud at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/). It may take a moment to wake up after 12 hours without visitors. Setup and checks are in [deployment](docs/DEPLOYMENT.md).

## Limitations

- **Only survivors.** Companies that failed or were bought before 2017 are missing, and no approved source fills the gap. Returns are too good by an unknown amount.
- **Little power.** Four comparison years and 22 months of holdout cannot rule out a small effect. "Not supported" does not mean "proven absent".
- **The strongest candidate is an old one.** Momentum was already well known, so finding it says little.
- **Costs are assumed,** because the data have no spreads. Market impact is left out.
- **The data end in 2017** and hold only prices and volume.
- **The review was not independent.** The same author built and checked this work. The formulas for overfitting were tested on known cases but not compared with the original papers.

## Documentation

| Document | Contents |
|---|---|
| [Research protocol](docs/RESEARCH_PROTOCOL.md) | Hypotheses, tests, validation design, literature |
| [Experiment results](docs/EXPERIMENT_RESULTS.md) | Every result and the conclusion on each hypothesis |
| [Failure analysis](docs/FAILURE_ANALYSIS.md) | Why nothing worked, and what would be needed |
| [Research audit](docs/RESEARCH_AUDIT.md) | Defects found and fixed, negative controls, limitations |
| [Acceptance report](docs/ACCEPTANCE_REPORT.md) | Every requirement: status, evidence and what remains |
| [Data card](docs/DATA_CARD.md) | The data in brief: size, defects, licence, suitable uses |
| [Model card](docs/MODEL_CARD.md) | The models in brief: training, results, risks |
| [Backtest assumptions](docs/BACKTEST_ASSUMPTIONS.md) | Timing, costs and which way each choice errs |
| [Data sources](docs/DATA_SOURCES.md) | What was verified, licences, known defects |
| [Data quality](docs/DATA_QUALITY.md) | Measured size, coverage, failures and universe |
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, compute and storage budgets |
| [Decisions](docs/DECISIONS.md) | Engineering decisions and reasons |
| [Deployment](docs/DEPLOYMENT.md) | Workflows, releases, hosting, rollback and limits |
| [Release notes](docs/RELEASE_NOTES.md) | What version 1.0.0 contains |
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
