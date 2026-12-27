# Risk register

Likelihood (L) and impact (I) are judgements before controls: H high, M medium, L low.

| ID | Risk | L | I | Control | State |
|---|---|---|---|---|---|
| R1 | Survivorship bias inflates results | Certain | H | Notice on every result; no absolute performance claims; prefer model comparisons | **Open: cannot be fixed with approved data** |
| R2 | Adjusted prices leak later splits and dividends | H | H | Factors must ignore price scale; no price-level filters | Controlled: tested for every factor. The test relies on the vendor scaling volume against price, checked for dividends in Stage 11 ([data card](DATA_CARD.md)) |
| R3 | Overlapping labels leak between periods | H | H | Purge and embargo, with leakage tests | Controlled |
| R4 | Holdout used for tuning | M | H | Shared fixed date; opened once; hidden by default in DuckDB | Controlled by default; raw files can still be read directly |
| R5 | False discoveries from many trials | H | H | t > 3, false-discovery control, overfitting probability, trial log | Controlled. The published trial count was too low; corrected in [experiment results](EXPERIMENT_RESULTS.md#how-many-attempts-there-were) |
| R6 | Kaggle licence invalid at origin | M | H | No raw or per-security data published | Controlled for data; origin unresolved |
| R7 | French data redistributed by accident | M | M | Run-time download; ignored by Git; test on tracked files | Controlled |
| R8 | Preferred shares, funds or duplicate share classes enter the universe | M | M | Suffix filter, issuer de-duplication, manual check of names | Mostly controlled; foreign listings remain |
| R9 | Bad prints or missed splits create false signals | M | H | 271 rows quarantined; large universe moves reviewed | Controlled inside the universe; 3,588 large moves elsewhere not reviewed |
| R10 | Kaggle removes or changes the file | L | H | SHA-256 recorded; keep a private copy | Hash recorded; copy is the owner's task |
| R11 | Python 3.11 and capped libraries go out of support | Certain | M | Move to 3.12 | Decision needed |
| R12 | 2008 is not in any test window | Certain | M | Stated limit on H4 | Accepted |
| R13 | Assumed costs are wrong | M | H | Six cost levels; break-even cost reported | Accepted: no spreads in the data |
| R14 | Market data leaks through CI logs, caches or artifacts | L | H | CI downloads none; file-type test | Controlled |
| R15 | Research exceeds runner time or memory | L | M | Capped budgets; measured benchmark | Controlled: a full run takes about 12 minutes |
| R16 | Streamlit limits change | M | L | Small aggregate files; light dependencies | Controlled |
| R17 | Data ends in 2017, so findings may not hold today | Certain | M | Stated in all output | Accepted |
| R18 | Dividends missing before March 2011 bias returns and alpha | Certain | M | Rows labelled; H5 limited to later dates; IC reported on both sides | Accepted; cannot be fixed with approved data |
| R19 | Volume adjusted twice for some splits misranks liquidity | L | M | Shift check in the quality report; AIG and BRK-B sessions count as untraded; minimum median volume | Controlled since Stage 07 (audit D1, D2) |
| R20 | Wrong company joined to fundamentals | H | H | Fundamentals cannot be enabled | Controlled |
| R21 | Short-term reversal is lost to trading costs | H | H | Costs are part of H5; break-even shown in the factor report | Open: for `rev_1`, break-even is about 9 bps one way over the development period but only 4 in the test windows |
| R22 | Factors come from published research already filtered for success | H | M | Untouched holdout; no claim beyond the correction made | Accepted |
| R23 | The momentum candidate benefits from survivorship | M | H | Warning on every figure; later stages compare against it, not against zero | Open: cannot be measured with this data |
| R24 | NDCG rewards models that merely pick volatile stocks | H | M | NDCG is supplementary; the report shows best and worst shares of the top decile | Observed with LambdaRank |
| R25 | Evolutionary search fits noise or one market regime | Certain | H | Search years separate from test years; noise controls; all attempts counted | Observed: average IC fell from 0.024 to 0.004 |
| R26 | A value depends on whether later data exists, not on its content | L | H | Values computed for the whole universe; test covers members without a label | Found and fixed in Stage 05 (ADR-042) |
| R27 | Simulated fills at adjusted opens are read as real orders | M | H | Labelled in every report; no share counts claimed; no market impact modelled | Accepted |
| R28 | The chosen portfolio is the best of several by luck | H | H | 24 portfolios and 2,173 earlier trials counted; overfitting probability and deflated Sharpe reported | Observed: 31% overfitting probability; 1% chance of beating luck once all trials are counted. The holdout contradicted the choice |
| R29 | Long-short results are taken as attainable | M | H | Marked theoretical; cannot be chosen; borrow availability, margin and recalls stated as missing | Controlled |
| R30 | Tests pass although the code is wrong | M | H | Mistakes planted on purpose; test market with outsiders and changing members | Found and fixed in Stage 07 (audit D4) |
| R31 | Significance tests are too lenient for slow signals | Certain | M | Comparison with random signals of the same speed; required by the holdout pass rule | Measured in Stage 07: 2.2% instead of 0.3% beyond \|t\| = 3 for yearly signals |
| R32 | A monitoring warning is taken as proof that a model failed | H | M | Limits stated in the report and on the page; false-alarm rates simulated and published | Measured in Stage 08: 48% of four-year histories raise a warning at a steady IC of 0.04 |
| R33 | Contributions are read as causes of returns | M | H | Stated in the report and on the page; permutation loss shown beside the contribution | Controlled |
| R34 | The historical replay is mistaken for live monitoring | M | M | Labelled everywhere; data end date shown | Controlled |
| R35 | Visitors pick the best portfolio in the studio and believe it | H | H | Labelled exploratory; development years only; 64 portfolios counted as tried; frozen holdout result on the same page | Controlled |
| R36 | Rankings of real stocks are read as advice | M | H | Kept off the public site; local view labelled as historical, with the later return beside each score | Controlled |
| R37 | The terminal shows files from different research versions | L | H | Checksums and version checks before use; test compares the manifest with the repository | Controlled |
| R38 | A release contains restricted data | L | H | List of permitted files, search of contents, draft read by a person | Controlled |
| R39 | Repeated runs from the workflow become an uncounted search for a good result | M | H | Started by hand; marked exploratory; each run logged in the protocol | Depends on the owner logging runs |
| R40 | A changed package breaks the public server | M | M | Every package pinned from the lock; clean start tested in CI | Controlled |
| R41 | Kaggle or the French library is offline during a run | M | L | Checksum; run stops with an error; private copy can be used | Accepted |
| R42 | An input or a third-party action runs unwanted code | L | H | Inputs are fixed choices and never placed in scripts; actions pinned to commits; read-only rights | Controlled |
| R43 | A dependency has a known weakness | M | M | Versions pinned; advisories checked by hand in Stage 11 | Two without a fix, neither reachable ([deployment](DEPLOYMENT.md#security)). No automatic scan |
| R44 | Somebody overwrites the frozen results while reproducing them | M | M | `scripts/reproduce.sh` writes to `data/`; checksums reveal changes; test on the instructions | Found and fixed in Stage 11 |
