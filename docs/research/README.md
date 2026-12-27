# latentAlpha: Stage 01 research and feasibility

**Status:** awaiting review. No application code has been written.
**Date:** 27 December 2026

## Recommendation

Go ahead with the MVP, on three conditions:

1. **Treat NIFTY 50 as the place to prove the pipeline, not to settle the research questions.** With 50 stocks, six years of weekly out-of-sample data can detect a mean Information Coefficient (IC) of roughly 0.021 to 0.030. It can only detect a *difference between two models* of about 0.017 to 0.023. Qlib's published linear and LightGBM results on China's CSI 300 differ by less than 0.001 in rank IC. "Inconclusive" is therefore the most likely result for "do nonlinear models win?", and the protocol allows for it.
2. **Keep raw market data on your own computer.** Yahoo's terms restrict automated collection and redistribution. The public app should show derived, aggregate results only.
3. **Label the universe honestly.** Until historical membership is verified, every result carries the label "current constituents, survivorship-biased".

### Essential, deferred and excluded

| Decision | Feature | Why |
|---|---|---|
| **Essential** | Data validation and an independent check of corporate-action adjustments | One missed demerger looks like a crash of 50% or more and corrupts every factor that uses it |
| **Essential** | Purged walk-forward validation, a trial log and a locked holdout | Without these, no later result can be trusted |
| **Essential** | About 20 documented price and volume factors, with IC analysis | The smallest set that tests H1 |
| **Essential** | Ridge or elastic net baseline, plus one LightGBM model | The smallest set that tests H2 |
| **Essential** | Long-only portfolio with Indian costs | Overnight cash shorting is impractical for most investors, and costs may decide the outcome |
| **Essential, last in the MVP** | Small, budgeted genetic-programming search | It is central to the project, but plain genetic programming scored below a simple tree model in the one directly relevant test read, and it creates the greatest overfitting risk |
| **Defer** | NIFTY 100, then NIFTY 500 | Adds statistical power, but needs verified membership and data for departed companies |
| **Defer** | Fundamentals | No free point-in-time source was confirmed |
| **Defer** | Macro factors | Release-date history is needed; FRED's API terms rule it out |
| **Defer** | Deep learning, reinforcement-learning or LLM alpha search | Little data, high cost and weak evidence of benefit at this scale |
| **Exclude** | Live trading, or public rankings of named stocks | Regulatory exposure, and not needed for the research |

## Decision made

- **Data source: `yfinance`** (27 December 2026). No demat account is required. This replaces an earlier choice of Upstox, and is subject to the [Phase 1 data check](08-phase-1-data-check.md).

## Decisions still needed

1. **Public or private app.** The recommendation is a public app without named current-stock rankings. A private app could show more.
2. **Your status as a researcher.** Are you a student or affiliated with an academic institution? NSE's data policy has a route for non-commercial researchers, with possible fee reductions.
3. **Universe.** Do you accept NIFTY 50 as a pipeline test, with NIFTY 100 as the first research-grade target?

## Documents

| File | Contents |
|---|---|
| [01-literature-review.md](01-literature-review.md) | Evidence, sources, relevance and limits for India |
| [02-problem-and-hypotheses.md](02-problem-and-hypotheses.md) | Research problem, six hypotheses, acceptance criteria |
| [03-methodology.md](03-methodology.md) | Experimental protocol |
| [04-data-feasibility.md](04-data-feasibility.md) | Dataset matrix, survivorship design, publication limits |
| [05-deployment-and-architecture.md](05-deployment-and-architecture.md) | Hosting matrix and recommended architecture |
| [06-risk-register.md](06-risk-register.md) | Risks, impact and mitigation |
| [07-scope-and-roadmap.md](07-scope-and-roadmap.md) | MVP, expanded scope, phases and gates |
| [08-phase-1-data-check.md](08-phase-1-data-check.md) | yfinance test plan and pass conditions |
| [planning_calculations.py](planning_calculations.py) | Reproduces the power, selection-bias and cost figures |

## How far the evidence was checked

Seven documents from NSE, NSE Indices and arXiv, plus the hosting platforms' documentation, were opened directly. SSRN, SEBI, journal and broker sites were not reachable, and the main NSE website failed to load. Each source therefore carries an evidence grade:

| Grade | Meaning |
|---|---|
| **A** | Original document opened and the relevant passages read |
| **B** | Official page, abstract or paper excerpt seen through search results; full document not opened |
| **C** | Secondary source only, such as news, a broker blog or a forum |
| **D** | Background knowledge; not checked in this stage |

**No academic paper was read in full.** Three arXiv papers were opened for specific passages; the rest are limited to abstracts and excerpts. All licensing and regulatory points are a researcher's reading, not legal advice.
