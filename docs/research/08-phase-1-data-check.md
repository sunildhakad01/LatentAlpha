# Phase 1 plan: yfinance data check

**Status:** proposed; not started. **Purpose:** decide whether `yfinance` data is good enough to build on (Gate 1).

## Setup

- No demat account, broker, API key or payment is needed.
- Downloads run **on your own computer**. Yahoo often throttles shared cloud servers, including GitHub's.
- Prices are saved once as a dated snapshot in a folder that Git ignores. All research uses that snapshot, not fresh downloads.
- Requests are few and spaced out: about 50 stocks and two indices, fetched once and then updated weekly.

## Test stocks

Events are from background knowledge (grade **D**); confirm each date against an exchange notice before use.

| Stock | Event to check | What it tests |
|---|---|---|
| Reliance | Jio Financial demerger, 2023; bonus, 2024 | Demerger and bonus |
| ITC | ITC Hotels demerger, 2025 | Demerger |
| Tata Motors | Demerger, 2025 | Demerger and symbol change |
| Nestlé India | Split, 2024 | Large split |
| Tata Steel | Split, 2022 | Split |
| Infosys | Bonus, 2018 | Older bonus |
| Bajaj Finance | Split and bonus, 2025 | Two events together |
| HDFC Bank | Split, 2019; HDFC merger, 2023 | Split; merger as the acquirer |
| HDFC Ltd | Merged and delisted, 2023 | Whether departed companies are available |
| Hindustan Unilever | No major event selected | Control |

Also test the NIFTY 50 index (`^NSEI`) and India VIX (`^INDIAVIX`) for start date and gaps.

## Checks

| Check | Pass condition |
|---|---|
| Coverage | Daily history from January 2012, or from listing |
| Completeness | No unexplained missing trading days |
| Validity | High and low contain open and close; no negative values or duplicate dates |
| Corporate actions | Every confirmed event is adjusted correctly, or fixable with a documented factor |
| Large moves | Every daily move above 20% is explained |
| **Accuracy sample** | At least 98 of 100 randomly chosen stock-days match the official NSE closing price within 10 bps, after undoing split and bonus adjustments. Checked by hand |
| Opening prices | Same sample; result reported separately, because trades are assumed at the open |
| Automatic repair | Compare results with and without yfinance's `repair` option; list every change |
| Stability | Two downloads on different days match, or every change is explained |
| Delisted companies | Result recorded. Failure does not block the MVP, but limits the Phase 2 universe |

**Why check by hand?** No second free source with long Indian history and no brokerage account was confirmed. Kaggle datasets may themselves come from Yahoo, so agreement with them would prove little. A hand-checked sample against the exchange is slower, but independent.

## Outcome

| Result | Next step |
|---|---|
| All pass | Start Phase 2 |
| Only demergers fail | Continue with a hand-checked exceptions table |
| Opening prices are unreliable | Assume trades at the next *close* and state the change |
| Coverage or accuracy fails | Stop, and choose between a licensed NSE research request, a paid source, or a different market |
