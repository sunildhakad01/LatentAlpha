# Final acceptance report

State of every major requirement on 27 December 2026. Checks marked *Stage 11* were made in a fresh copy of the repository on a four-core Linux machine with 15 GB of memory.

> *Universe: securities still trading in 2017, applied to earlier dates. Failed and acquired companies are missing. Results are affected by survivorship bias and are not achievable historical returns.*

## Requirements

**A** = Implemented and verified. **B** = Implemented but partially verified. **C** = Blocked. **D** = Deferred.

### Data and time

| Requirement | Status | Source | Verified by | Result | What remains |
|---|---|---|---|---|---|
| Free, versioned price data | A | `data/acquire.py`, `data/kaggle_us.py` | Downloaded again in Stage 11 | Checksum matched | Depends on Kaggle keeping the file |
| Data checks and quarantine | A | `data/quality.py`, `data/panel.py` | Unit tests; full rebuild | 271 of 14,887,665 rows set aside | Two known volume defects, handled |
| Universe from past data only | B | `data/universe.py` | `tests/leakage/test_data.py` | Later data change nothing | **Only companies alive in 2017.** Not fixable with approved sources |
| Factors without future information | A | `factors/registry.py` | Every factor tested against changed later prices and changed scale | All 60 pass | Vendor's volume scaling checked for 16 stocks |
| Company fundamentals | D | `data/edgar.py` | Adapter tried on three companies | Works | Tickers cannot be matched safely; no result uses them |

### Models and discovery

| Requirement | Status | Source | Verified by | Result | What remains |
|---|---|---|---|---|---|
| Validation in time order with a gap | A | `validation/splits.py`, `models/dataset.py` | `tests/leakage/` | No label crosses a boundary | |
| Simple and linear models | A | `models/estimators.py` | Full rerun | Tables identical | |
| LightGBM regression and ranking | A | `models/estimators.py`, `models/tuning.py` | Full rerun; planted signals | Tables identical | 20 tuning trials each |
| Symbolic search without running code | A | `discovery/expression.py`, `discovery/evolution.py` | Security tests; source scan; full rerun | Only listed operators; tables identical | |
| Every attempt counted | B | `backtesting/holdout.py` | `tests/regression/test_documented_claims.py` | 18,702, not the published 2,197 | Frozen reports keep the old number; correction is beside them |

### Portfolios, statistics and holdout

| Requirement | Status | Source | Verified by | Result | What remains |
|---|---|---|---|---|---|
| Backtest with costs and next-open trading | A | `backtesting/engine.py` | Worked cases; rebuilt from the CSV files with new code | Daily values within 0.000002% | No spreads, impact or delistings |
| Risk attribution | A | `backtesting/attribution.py` | Recalculated in Stage 11 | 25 portfolios in three periods agree | French factors get revised |
| Intervals, false discovery, overfitting | B | `statistics/` | Known cases, simulations, recalculation | Agree | Formulas not compared with the original papers. t-values too lenient for slow signals |
| Holdout opened once after freezing | A | `backtesting/holdout.py` | Manifest checksums; repeat refused | Contradicted the strategy | 22 months only; 2015 had been seen before |
| H1 to H5 decided by fixed rules | A | [Protocol](RESEARCH_PROTOCOL.md) | Regression tests | Four not supported, one partly | |

### Explanation, monitoring, terminal

| Requirement | Status | Source | Verified by | Result | What remains |
|---|---|---|---|---|---|
| Explanations | A | `explainability/` | Contributions add up to each score | Gap below 0.00000001 | Associations, not causes |
| Decay, drift and regimes | A | `monitoring/` | Tests on planted changes; simulated false alarms | Rule fires in 48% of unchanged histories | Replay of history; no live data |
| Nine-page terminal | A | `dashboard/` | Tests; every page in a real browser | No errors; warning on each page | Pages about single stocks are off in public |

### Engineering

| Requirement | Status | Source | Verified by | Result | What remains |
|---|---|---|---|---|---|
| Locked installation | A | `uv.lock` | `uv sync --locked` in a fresh copy | Python 3.11.18, 1.4 GB | Linux only. Python 3.11 ends in October 2027 |
| Tests | A | `tests/` | Full run | 816 passed, 1 skipped by design | 91% coverage, lower for three commands |
| CI | A | `.github/workflows/ci.yml` | Runs on `main` | Four jobs pass | |
| Research on GitHub | A | `research.yml` | Run 52161686131 | 13 of 13 tables identical, 15 minutes | Demo and research only; no holdout |
| Release bundle | A | `release.py`, `release.yml` | Built and verified by the workflow | [v1.0.0](https://github.com/sunildhakad01/LatentAlpha/releases/tag/v1.0.0) published with the owner's approval | |
| Public deployment | B | `dashboard/requirements.txt` | Clean local installation; the owner reports the app live at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/) | Local copy runs within limits | The public address was not opened in this review: the development environment cannot reach Streamlit. The [checks](DEPLOYMENT.md#check-the-result) are still to be done |
| Security | B | [Deployment](DEPLOYMENT.md#security) | History searched; packages compared with advisories | No secrets; two advisories out of reach | No automatic scan |
| No paid service, broker or orders | A | [AGENTS.md](../AGENTS.md) | Source scan in the tests | None | |
| Code licence | C | – | – | None chosen | Decision of the owner. Until then nobody else may reuse the code |

## Reproduction by a new developer

| Step | Command | Result |
|---|---|---|
| 1 Clone | `git clone https://github.com/sunildhakad01/LatentAlpha` | Under 1 second |
| 2 Install | `uv sync --locked` | Works; under 1 second with packages already cached, longer the first time |
| 3 Test | `uv run pytest` | 816 passed, 1 skipped by design; 2 to 4 minutes |
| 4 Demo | `bash scripts/reproduce.sh demo` | Every step works; 54 seconds with the download already present, about 2 minutes with it |
| 5 Artifacts | Last step of the script | Bundle of 24 files, accepted by `latentalpha-release verify` |
| 6 Research | `bash scripts/reproduce.sh research` | **13 of 13 tables identical** to the published ones, same model version; 15 minutes 30 seconds |
| 7 Terminal | `uv run streamlit run dashboard/app.py` | Nine pages without errors in Chromium; ready after 0.5 seconds |

Outside data: 516 MB from Kaggle and four small files from the Kenneth French library, both free and without login. Neither may be republished from here.

## Research in numbers

| | |
|---|---|
| Rows, securities, sessions | 14,887,394; 7,163; 14,063 (1962-01-02 to 2017-11-10) |
| Eligible at a time; ever, to 2015 | 200; 452 |
| Factors evaluated | 60, none passed H1 |
| Symbolic candidates | 2,060 tried, 853 different, 835 valid; 57,680 in all 28 searches |
| Best simple score, 2011 to 2014 | Momentum, IC 0.0385 (0.012 to 0.069) |
| Best trained model, 2011 to 2014 | Tuned LightGBM, IC 0.0253 (0.007 to 0.043); not above momentum |
| Ablation | No family or combination of factors beat momentum |
| Holdout, strategy against universe | 14.7% against 19.1% a year; IC -0.0095 (-0.049 to 0.026) |
| Six-factor alpha | 6.6% a year (t = 0.89), then -2.6% (t = -0.26) |
| Costs | 25.4% without, 23.1% at 10 bps, 14.4% at 50 bps, 2011 to 2014 |
| Full research run | 11.5 minutes on GitHub; at most 5.3 GB of memory |
| Terminal | 3 MB of data, 228 MB of memory, pages within 0.2 seconds when cached |

Tables with every model, cost and factor are in [experiment results](EXPERIMENT_RESULTS.md).

## Assessment

**Scientific contribution: modest, and honest.** The study shows no new effect. Its value is a clear negative result: a strategy with 23% a year in development trailed its own universe once the final years were opened. The method finds planted signals and stays quiet on noise, so the empty result is informative. It cannot rule out small effects, and it describes survivors only.

**Engineering quality: high for a research project.** Every published table can be rebuilt with one command. Time order is tested, not promised. The weak points are three commands with little test coverage, some private functions shared between modules, and no automatic security scan.

**What limits everything is the data.** Better models would not repair the missing companies. The next useful step is a source with delisted stocks, which needs a budget or a university licence.
