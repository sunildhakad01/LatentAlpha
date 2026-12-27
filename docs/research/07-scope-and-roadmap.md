# Scope and roadmap

## MVP

**Included**

- NIFTY 50 current constituents, daily data, weekly predictions
- Data validation with a corporate-action exceptions table
- About 20 price and volume factors
- Linear baseline and LightGBM
- One budgeted formula search with noise controls
- Long-only backtest with Indian costs
- Trial log and verdicts for H1 to H6
- Streamlit dashboard of aggregate results, plus a static report

**Not included:** fundamentals, macro data, intraday data, deep learning, live trading, and stock recommendations.

**The MVP succeeds if** the protocol runs from start to finish, passes its leakage checks and gives an honest verdict on each hypothesis. **Finding a profitable strategy is not a success criterion.**

## Expanded research

In priority order:

1. Rebuilt historical NIFTY 50 membership
2. NIFTY 100, once data for departed companies is verified
3. Comparison of genetic, random and reinforcement-learning search
4. Point-in-time fundamentals, if lawful access is found
5. Release-dated macro indicators
6. NIFTY 500, with a stronger liquidity and cost model

## Phases and gates

Phases are ordered by dependency. No calendar estimate is given because it depends on your available time and on Gate 1.

| Phase | Work | Gate to continue |
|---|---|---|
| **0. Review** | Settle the open decisions in the README; accept the data-terms risk | Protocol approved |
| **1. [Data check](08-phase-1-data-check.md)** | Local `yfinance` download; test 10 stocks with known splits, bonuses and demergers; hand-check a sample | **Gate 1:** all known events handled, and at least 98 of 100 sampled closing prices match NSE within 10 bps† |
| **2. Foundation** | Repository, tests, data pipeline, publication filter; begin rebuilding membership | **Gate 2:** leakage tests catch planted errors; no price data in public outputs |
| **3. Baselines** | Factors, IC analysis, linear model, LightGBM | **Gate 3:** shuffled data shows no signal; power table updated |
| **4. Portfolio** | Costs, turnover control, stress tests | **Gate 4:** hand-calculated example matches exactly |
| **5. Discovery** | Budgeted formula search and noise controls | **Gate 5:** full trial log; at most five formulas selected |
| **6. Holdout** | Freeze everything, then open the holdout once | **Gate 6:** verdicts recorded, whatever they show |
| **7. Release** | App, report, monitoring and forward test | **Gate 7:** licensing and publication checklist passed |

† Project choice.

**If Gate 1 fails:** stop and choose between a licensed NSE research request, a paid source, or a different market. No other free source without a brokerage account was confirmed.

**If H1 is not supported:** still complete the work on H5 and H6 for the record, but limit formula search to its noise-control experiment. Searching harder after a failed baseline mostly increases false discoveries.

## Open items to verify

| Item | Why it matters |
|---|---|
| yfinance: Indian history, adjustments, departed companies and VIX start date | Decides Gate 1 |
| Yahoo: full text of the current terms | Confirms the size of the terms risk |
| SEBI circular of 8 May 2026, original text | Decides what the app may show |
| Written permission from NSE Indices to compile membership from press releases | Its terms bar copying without consent |
| NSE research-data enquiry: eligibility, cost and conditions | Could provide a properly licensed source |
| Dated history of Indian transaction costs | Needed for the backtest |
| Third-party constituent datasets: contents and licence | Could shorten Phase 2 |
| Full text of the core papers | Current review rests on abstracts and excerpts |
