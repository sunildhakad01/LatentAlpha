# Literature review

Grades A to D are defined in the [README](README.md#how-far-the-evidence-was-checked). No paper was read in full; those marked **A** were opened for the passages cited.

## What the evidence implies

- Return prediction signals are small. Any strong result should first be treated as a possible bug.
- Trees and neural networks beat linear models in large US panels. A 50-stock universe is a very different setting.
- Indian evidence supports testing momentum, reversal, size and value. Some of the momentum premium may sit in less liquid stocks.
- In the one directly comparable test read, plain genetic programming performed worse than XGBoost and varied widely between runs.
- Searching many formulas produces impressive backtests by chance, so search effort must be recorded and penalised.

## 1. Cross-sectional return prediction and ML ranking

| Source | Finding | Use in latentAlpha | Limits for India |
|---|---|---|---|
| [Gu, Kelly and Xiu (2020), RFS 33(5)](https://www.nber.org/papers/w25398) **B** | Trees and neural networks performed best. Monthly stock-level out-of-sample R² was 0.16% for a three-factor linear benchmark and peaked at 0.40% for a three-layer network | Sets expectations; justifies a linear baseline and a tree model | US panel with 900+ predictors and far more stocks. One [thesis](https://thesis.eur.nl/pub/59944/513098rh-thesis.pdf) replication got negative R² for neural networks |
| [Lewellen (2015), Critical Finance Review 4(1)](https://nowpublishers.com/article/Details/CFR-0024) **B** | Rolling Fama–MacBeth forecasts from 15 characteristics predicted returns, with a slope of 0.74 | Shows that simple linear combinations are serious competitors | US data; many characteristics need accounting data |
| [Lalwani and Meshram (2022), Applied Economics 54(16)](https://econpapers.repec.org/RePEc:taf:applec:v:54:y:2022:i:16:p:1814-1828) **B** | ML forecasts beat OLS using 35 characteristics on listed Indian firms, 1994–2019 | Closest precedent for H2 | Covers all listed firms, not large caps. Results after costs and for large stocks were not confirmed |
| [Leippold, Wang and Zhou (2022), JFE 145](https://econpapers.repec.org/RePEc:eee:jfinec:v:145:y:2022:i:2:p:64-82) **B** | In China, liquidity and fundamentals mattered most and price trends less; results survived costs | Emerging markets may not mirror the US | China's market structure and investor mix differ from India's |
| [Avramov, Cheng and Metzker (2023), Management Science 69(5)](https://papers.ssrn.com/abstract=3450322) **B** | Excluding microcaps, distressed stocks or volatile periods sharply reduces ML profits; costs reduce them further | Strong reason to be cautious about H2 and H5 in large caps | US data, but the logic applies directly to NIFTY 50 |

**Recommendation:** ridge or elastic net as the baseline, LightGBM as the single challenger, both predicting cross-sectional ranks. Neural networks are deferred.

## 2. Factor research

| Source | Finding | Use in latentAlpha | Limits for India |
|---|---|---|---|
| [Fama and French (2015), JFE 116(1)](https://doi.org/10.1016/j.jfineco.2014.10.010) **D** | Adds profitability and investment to market, size and value | Vocabulary for factor families | Needs fundamentals, so not usable in the MVP |
| [Agarwalla, Jacob and Varma, IIM Ahmedabad](https://www.iima.ac.in/publication/four-factor-model-indian-equities-market) **B** | Indian market, size, value and momentum factors with a survivorship correction and a public [data library](https://faculty.iima.ac.in/iffm/legacy/drawdown.php) | Independent check on our momentum factor | Reported premia changed greatly between paper versions. Library update status and reuse terms not confirmed |
| [Testing factor models in India, BSE-500, 1999–2020](https://ideas.repec.org/a/eme/ijmfpp/ijmf-05-2021-0245.html) **B** | Value significant; investment factor redundant beside profitability | US factor results do not transfer automatically | Broader universe than NIFTY 50 |
| [Cross-sectional predictability in India, SSRN 3838938](https://dx.doi.org/10.2139/ssrn.3838938) **B** | Size, short-term reversal, momentum and cash-flow-to-price predict returns | Reversal and momentum can be tested from prices alone | Large-cap robustness not confirmed |
| [Freefincal turnover study, NIFTY 500](https://freefincal.com/does-factor-investing-outperformance-fail-for-high-turnover-stocks/) **C** | Momentum premium concentrated in illiquid stocks; low volatility was not | Suggests weaker momentum in NIFTY 50 | Blog, not peer reviewed |
| [Jensen, Kelly and Pedersen, replication study](https://www.cbs.dk/en/node/548035) **B** | Most of 153 factors replicate across 93 countries | Counterweight to pure scepticism | Global average says little about 50 Indian stocks |

**Recommendation:** start with momentum, reversal, volatility, liquidity and volume factors, each with a stated rationale and expected sign before testing.

## 3. Formulaic alphas and symbolic discovery

| Source | Finding | Use in latentAlpha | Limits for India |
|---|---|---|---|
| [Kakushadze (2016), 101 Formulaic Alphas](https://arxiv.org/abs/1601.00991) **A** | Published formulas; average holding period 0.6 to 6.4 days; mean pairwise correlation 15.9%; statistics cover 2010–2013 | Source for operators and a small reference set | Short holding periods are costly with delivery taxes. The formulas are proprietary to WorldQuant, so reuse needs care. Many need VWAP or industry data |
| [Allen and Karjalainen (1999), JFE 51](https://doi.org/10.1016/S0304-405X(98)00052-X) **B** | Genetic rules on the S&P 500 did not beat buy-and-hold consistently after costs; earlier drafts looked more favourable | Key warning for H3 and H5 | Index timing, not stock ranking |
| [Yu et al. (2023), AlphaGen](https://arxiv.org/abs/2306.12964) **A** | Searches for formulas that work well *together*, not singly. See the results below | Reward improvement over the existing model, not standalone IC | Chinese equities, 20-day returns, two-year test; reinforcement learning is costly |
| [AlphaEval (2025)](https://arxiv.org/abs/2508.13174) **A** | Most alpha-mining systems are closed source, which hinders comparison | Do not promise parity with published figures | None specific |
| [gplearn](https://gplearn.readthedocs.io/en/stable/) **B** | Python genetic programming with a complexity penalty | Candidate MVP engine | Not panel-aware: time-series operators and per-date fitness need custom work. DEAP is the fallback |

**AlphaGen's results on CSI 300, 2020–2021 test period** (mean and standard deviation over 10 runs):

| Method | Rank IC | Variation between runs |
|---|---|---|
| Genetic programming, best formulas | 0.016 | 0.027 |
| Genetic programming, filtered for similarity | 0.030 | 0.023 |
| LightGBM | 0.032 | Not reported |
| XGBoost | 0.058 | Not reported |
| AlphaGen (authors' method) | 0.081 | 0.011 |

Two lessons follow. Plain genetic programming depends heavily on the random seed, so a single good run means little. Rewarding formulas for their *combined* contribution appears to matter more than searching harder. The authors tested their own method and report the best-performing combination size, so its advantage may be overstated.

**Recommendation:** a small search with limited expression depth, a fixed budget, and fitness measured as added value over existing factors. No cited study shows it will work in Indian large caps.

## 4. Factor evaluation with IC

The IC is the correlation, on each date, between a factor and later returns. The Spearman (rank) version is less sensitive to outliers.

- **Benchmark scale.** [Qlib's benchmark table](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/README.md) **A** reports these CSI 300 rank ICs with Alpha158 features: Linear 0.0472, LightGBM 0.0469, XGBoost 0.0505, DoubleEnsemble 0.0502. These are Chinese stocks with a six-times larger universe, so they are context, not targets.
- **Standard errors.** Overlapping returns make ordinary t-statistics too large. Newey–West helps, but [one study](https://openaccess.city.ac.uk/id/eprint/15212/1/JBFA%20Overlapping%20observations%20with%20BrittenJones.pdf) **B** finds it can still be severely biased.
- **Our simulation agrees.** With 5-day labels sampled daily and a persistent signal, a nominal 5% test falsely rejected 21% of the time without correction, 8.5% with Newey–West at 4 lags, and 4.8% using non-overlapping weeks.

**Recommendation:** use non-overlapping weekly ICs for all formal tests. Treat daily ICs as diagnostics.

## 5. Decay and non-stationarity

- [McLean and Pontiff (2016), Journal of Finance 71(1)](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32) **B**: returns to 97 published predictors weakened after publication. The commonly quoted declines, 26% out of sample and 58% after publication, could not be confirmed here (**D**).
- **Relevance:** latentAlpha will mostly test published ideas, so weaker recent performance is expected.
- **Limit:** a US study. Decay in India may follow a different timetable.

**Recommendation:** separate *horizon decay* (IC falling as the forecast horizon lengthens) from *calendar decay* (IC falling over the years). They have different causes and need different tests.

## 6. Backtest overfitting and multiple testing

| Source | Finding | Use in latentAlpha | Limits |
|---|---|---|---|
| [Bailey et al. (2017), Probability of Backtest Overfitting](https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf) **B** | Ordinary holdouts can be unreliable for investment backtests; proposes combinatorially symmetric cross-validation | Estimate overfitting across all logged candidates | Needs the full set of trials, including failures |
| [Bailey and López de Prado (2014), Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551) **B** | Adjusts a Sharpe ratio for the number of trials and non-normal returns | Portfolio-level check for H5 | Depends on an honest trial count and an estimate of effective independent trials |
| [Harvey, Liu and Zhu (2016), RFS 29(1)](https://www.nber.org/papers/w20592) **B** | New factors should clear a t-statistic above 3.0 | Hurdle for discovered formulas | Hard to reach with 50 stocks |
| [Benjamini and Yekutieli (2001)](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-4/The-control-of-the-false-discovery-rate-in-multiple-testing/10.1214/aos/1013699998.pdf) **B** | Controls false discoveries under dependence | Screening the engineered factors | Conservative |
| [Arnott, Harvey and Markowitz, Backtesting Protocol](https://people.duke.edu/~charvey/Research/Published_Papers/P138_A_backtesting_protocol.pdf) **B** | Begin with an economic hypothesis; track what was tried | Basis for our trial log | A process guide, not a statistical guarantee |

**Scale of the problem.** Among 1,000 independent strategies with no skill, the best would be expected to show an annual Sharpe ratio of about 1.15 over eight years. A genetic search can easily evaluate more than that, although its candidates are correlated.

## 7. Leakage prevention

López de Prado's *Advances in Financial Machine Learning* (2018) **D** proposes removing training rows whose labels overlap the test period (purging) and adding a gap after it (embargo). A [comparison paper, SSRN 4778909](https://www.scribd.com/document/725401650/SSRN-id4778909) **C** reports that combinatorial purged cross-validation gave lower overfitting estimates than walk-forward testing.

**Recommendation:** use purged *walk-forward* testing for headline results, because it matches how the model would have been used. Use combinatorial methods only to diagnose overfitting. This departs from that comparison paper, and the reason is realism: combinatorial splits train on data that comes after some test periods.

## 8. Portfolio construction and costs in India

- [SEBI's framework](https://taxguru.in/sebi/sebi-circular-short-selling-framework-indian-securities-market.html) **C** allows all investor classes to short sell but bans naked shorting; positions held overnight need borrowed stock. SEBI announced a [review in November 2025](https://www.newsonair.gov.in/sebi-to-review-short-selling-and-securities-lending-frameworks-to-align-with-global-best-practices) **C**.
- Delivery trades carry 0.1% securities transaction tax on *both* sides, plus 0.015% stamp duty on purchases ([Zerodha](https://zerodha.com/charges/)) **C**.
- NIFTY 50 stocks must show an average impact cost of 0.50% or less for a ₹10 crore basket ([methodology](https://nsearchives.nseindia.com/content/indices/Nifty_Broad_Market_Indices_Methodology.pdf)) **A**. That is an eligibility ceiling, not an estimate of typical cost.

**Recommendation:** long-only is the main portfolio. Report long-short spreads only as a signal diagnostic.

## 9. Open-source frameworks

| Framework | Assessment |
|---|---|
| [Microsoft Qlib](https://github.com/microsoft/qlib) **A** | Strong reference for workflow and benchmarks, with a point-in-time database design. The README says its official dataset is temporarily disabled, and its built-in regions are China and the US. **Borrow ideas; do not depend on it** |
| Alphalens, vectorbt, Zipline and similar **D** | Not evaluated. Core IC and portfolio logic is small enough to write and test directly |
