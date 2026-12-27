# Phase 1 plan: Upstox data check

**Status:** proposed; not started. **Purpose:** decide whether Upstox data is good enough to build on (Gate 1).

## What you need to do first

1. Open an Upstox account, if you do not have one.
2. Create a read-only [Analytics Token](https://upstox.com/developer/api-documentation/analytics-token/) from the Analytics tab of the Developer Apps page. It lasts one year and cannot place orders.
3. **Do not paste the token into chat, code or this repository.** It is entered through a secure form when Phase 1 starts.
4. Send Upstox the questions below and keep the written reply.

### Questions for Upstox

> I am building a personal, non-commercial research project using the Upstox API with my own account.
>
> 1. May I store historical candles in a private GitHub repository that only I can access, and process them on GitHub's servers?
> 2. May I publish aggregate research statistics calculated from the data, such as weekly correlation figures and portfolio-level returns, without showing any security's prices, volumes or signals?
> 3. Are daily historical candles adjusted for splits, bonuses, rights issues, dividends and demergers? When are past values revised?
> 4. Is history available for delisted or merged companies, and for the India VIX and NIFTY 50 Total Return indices?

**Until question 1 is answered, data stays on your own computer. Until question 2 is answered, no results based on it are published.**

## Test stocks

Chosen to cover different corporate actions. Events are from background knowledge (grade **D**); confirm each date against an exchange notice before use.

| Stock | Event to check | What it tests |
|---|---|---|
| Reliance | Jio Financial demerger, 2023; bonus, 2024 | Demerger and bonus |
| ITC | ITC Hotels demerger, 2025 | Demerger |
| Tata Motors | Demerger, 2025 | Demerger and identifier change |
| Nestlé India | Split, 2024 | Large split |
| Tata Steel | Split, 2022 | Split |
| Infosys | Bonus, 2018 | Older bonus |
| Bajaj Finance | Split and bonus, 2025 | Two events together |
| HDFC Bank | Split, 2019; HDFC merger, 2023 | Split; merger as the acquirer |
| HDFC Ltd | Merged and delisted, 2023 | Whether departed companies are available |
| Hindustan Unilever | No major event selected | Control |

## Checks

| Check | Pass condition |
|---|---|
| Coverage | Daily history from January 2012, or from listing |
| Completeness | No unexplained missing trading days |
| Validity | High and low contain open and close; no negative values or duplicate dates |
| Corporate actions | Every confirmed event is adjusted correctly or fixable with a documented factor |
| Large moves | Every daily move above 20% is explained |
| Agreement | At least 99% of daily returns within 10 bps of `yfinance`, after excluding explained differences |
| Stability | Two downloads on different days match, or every change is explained |
| Delisted companies | Result recorded. Failure does not block the MVP, but does affect the Phase 2 universe |

Agreement between two sources is not proof: both can share an error. Disputed events are settled by exchange notices.

## Outcome

| Result | Next step |
|---|---|
| All pass | Start Phase 2 |
| Only demergers fail | Continue with a hand-checked exceptions table |
| Coverage or agreement fails | Investigate Angel One before building further |
| Upstox refuses private cloud storage | Keep data and research runs on your computer |
| Upstox refuses publication of statistics | Keep the app private, or publish the method without results |
