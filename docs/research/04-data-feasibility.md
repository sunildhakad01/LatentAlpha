# Dataset feasibility

Grades A to D are defined in the [README](README.md#how-far-the-evidence-was-checked). **No market data was downloaded in this stage**, so data quality ratings are expectations to test in Phase 1.

## Main findings

1. **Upstox is the best free automated price source found.** Daily candles are documented from January 2000, and a read-only token lasts one year. Its policy permits private storage but bars showing the data to other people.
2. **Do not scrape NSE.** Its website terms prohibit automated collection.
3. **Do not use the FRED API.** Its terms prohibit machine-learning use, storage and caching.
4. **Survivorship bias is large here.** Only [11 of the original 50 companies](https://niftyindices.com/docs/default-source/indices/nifty-50/nifty-50-whitepaper_2026.pdf) (A) were still in the NIFTY 50 in February 2026.
5. **Historical membership probably can be rebuilt**, but no dataset has been verified.
6. **NSE has a research route.** Its [data policy](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/NSE_Data_Sharing%26Usage_Policy.pdf) (A) covers students and researchers, but each request needs approval, documentation and a confidentiality declaration.

## Price and volume sources

| Source | Coverage | Quality and point-in-time | Terms | Access and limits | Cost | Automation | Verdict |
|---|---|---|---|---|---|---|---|
| **[Upstox API](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/)** B | Daily from Jan 2000 | Adjustment method and delisted coverage undocumented | [Private storage allowed; display to others barred](https://upstox.com/developer/api-documentation/api-usage-policy/) B | [2,000 requests per 30 min](https://upstox.com/developer/api-documentation/rate-limiting/) B; [one-year read-only token](https://upstox.com/developer/api-documentation/analytics-token/) B | Free with an account | Good, using a stored secret | **Primary, subject to Gate 1** |
| **[yfinance](https://github.com/ranaroussi/yfinance)** A | Long, varies by stock | Unofficial; mismatches with NSE reported (C) | README: Yahoo's API is "intended for personal use only" | No published limit or service guarantee | Free | Fragile | **Cross-check or fallback** |
| **NSE website files** B | Long history; file format changed July 2024 | Official; unadjusted prices | [Automated collection prohibited](https://www.nseindia.com/static/nse-terms-of-use) | No authorised free API found | Free to view | **Not permitted** | Manual reference only |
| **NSE Data & Analytics** A | Official | Expected to be best | Licensed; no redistribution unless agreed; research use must not be for trading or profit | Request goes through NSE's Economic Policy Research Department | Price not found; reductions or waivers possible for non-commercial users | By contract | **Worth one enquiry**; do not depend on it |
| **[Zerodha Kite Connect](https://support.zerodha.com/category/trading-and-markets/general-kite/kite-api/articles/what-are-the-charges-for-kite-apis)** B | Not checked | Demerger gaps reported by users (C) | Not reviewed | Free plan excludes historical data | ₹500 per month | Possible | Excluded by the no-paid-API rule |
| **Angel One SmartAPI** C | Depth of daily data unclear | Not verified | Not reviewed | Reported 2,000 days per request | Reported free | Not verified | Backup to investigate |
| **Kaggle and similar** C | Varies | Provenance often unclear | A stated licence may not override exchange rights | Download | Free | Easy | Not for headline results |

## Other data

| Need | Candidate | Availability | Point-in-time | Verdict |
|---|---|---|---|---|
| **Corporate actions** | Upstox adjusted prices, checked against Yahoo events and manual NSE lookups | Splits and bonuses likely; demergers are the [known weak spot](https://kite.trade/forum/discussion/6111/historical-data-of-arvind-limited-49409-is-not-adjusted-for-demerger) (C, another broker) | Ex-dates are usable | Essential. Keep a hand-checked exceptions table |
| **Index membership** | [NSE Indices press releases](https://niftyindices.com/resources/index-rebalancing-schedule) B | Reviewed twice a year with four weeks' notice, plus unscheduled changes for mergers and demergers ([methodology](https://nsearchives.nseindia.com/content/indices/Nifty_Broad_Market_Indices_Methodology.pdf), A) | Yes, if the announcement and effective dates are kept | Rebuild by hand in Phase 2, **with written permission**: the [site terms](https://niftyindices.com/terms-of-use) (A) bar automated collection, and copying without consent |
| **Index membership, third party** | [index-constituents](https://github.com/jamesdlow/index-constituents), [nifty-indices-datasets](https://github.com/vishalvx/nifty-indices-datasets) C | Described as covering 2008 onwards | Claimed | **Contents and licences not inspected.** Cross-check only |
| **Sectors** | [NSE four-level classification](https://www.nseindia.com/static/products-services/industry-classification) B | Current list | No history found | Use as a static label, with the bias disclosed |
| **Benchmark** | NIFTY 50 price index via broker; [Total Return index](https://www.nseindia.com/static/resources/historical-reports-capital-market-daily-monthly-archives) from NSE B | Long history | Yes | Equal-weight universe is primary; Total Return for context |
| **India VIX** | NSE historical page B; broker index candles, not verified | NSE page lists history; one study starts in May 2008 | Yes, a daily market value | MVP regime label |
| **Fundamentals** | [CMIE Prowess](https://library.iimcal.ac.in/cmie-prowessdx/) B, exchange filings, Yahoo | Prowess is institutional; a [2021 invoice](https://bhavansvc.ac.in/NAAC/criteria/criteria%203/3.5.2/CMIE%20Software(2020-21).pdf) shows ₹2.55 lakh a year | Not confirmed for any free source | **Defer** |
| **Macro** | RBI and MoSPI releases D; [FRED](https://fred.stlouisfed.org/legal/) B | Not evaluated; FRED ruled out by terms | Needs release dates and original values | **Defer** |

## Survivorship bias

Using today's NIFTY 50 for past years means selecting companies already known to have succeeded. This inflates absolute returns and can distort factor results: a reversal strategy looks safer when the companies that never recovered are missing. With 39 of the original 50 since replaced, this is a central limitation.

| Stage | Universe | What may be claimed |
|---|---|---|
| **MVP** | Current constituents on a recorded date | Pipeline works; *relative* signal behaviour in surviving large companies |
| **Phase 2** | Membership rebuilt from official releases, including departed companies | Historical results with much lower bias |
| **Forward test** | Membership known when each prediction is recorded | Free of survivorship bias |

Every MVP chart and table must carry this label:

> *Universe: NIFTY 50 constituents as of [date], applied to past data. Results are affected by survivorship bias and must not be read as achievable historical returns.*

**MVP sensitivity checks:** show how many stocks have data each year; repeat the tests on stocks listed throughout; and compare with the Phase 2 universe once available. The rebuilt universe is only complete if prices for merged and delisted companies can also be found.

## What may be published

**Data licensing.** Prices must not appear in the public repository, its caches, its build artifacts, or the public app. Whether aggregate statistics such as weekly IC count as "market data" is unclear, and NSE's own definition is broad: it includes "any figures, statistics, numbers" relating to securities. **Get written confirmation from Upstox before launch.**

**Regulation.** SEBI reportedly set a [30-day lag](https://www.outlookmoney.com/invest/sebi-revises-norms-for-sharing-and-usage-of-price-data-for-educational-purposes) (C) on price data used for education, effective 1 July 2026. Commentary also says an "educational purposes" disclaimer does not protect content that amounts to a recommendation. The original circular was not opened.

**Safe default for the public app:**

- Show factor-level and portfolio-level statistics only.
- Do not show current rankings, signals or target prices for named stocks.
- Delay any stock-level example by well over 30 days, and get advice before including one.
