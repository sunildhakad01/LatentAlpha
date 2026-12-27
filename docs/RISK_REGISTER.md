# Risk register

Likelihood (L) and impact (I) are judgements before controls: H high, M medium, L low.

| ID | Risk | L | I | Control | State |
|---|---|---|---|---|---|
| R1 | Survivorship bias inflates results | Certain | H | Notice on every result; no absolute performance claims; prefer model comparisons | **Open: cannot be fixed with approved data** |
| R2 | Adjusted prices leak later splits and dividends | H | H | Factors must ignore price scale; no price-level filters | Rule set; test due Stage 02 |
| R3 | Overlapping labels leak between periods | H | H | Purge and embargo, with leakage tests | Controlled |
| R4 | Holdout used for tuning | M | H | Shared fixed date; opened once; access guard | Date enforced; guard due Stage 02 |
| R5 | False discoveries from many trials | H | H | t > 3, false-discovery control, overfitting probability, trial log | Designed |
| R6 | Kaggle licence invalid at origin | M | H | No raw or per-security data published | Controlled for data; origin unresolved |
| R7 | French data redistributed by accident | M | M | Run-time download; ignored by Git; test on tracked files | Controlled |
| R8 | Preferred shares, funds or duplicate share classes enter the universe | H | M | Suffix filter, issuer de-duplication, manual check of top names | Due Stage 02 |
| R9 | Bad prints or missed splits create false signals | M | H | Integrity flags; review of 3,657 moves above 50% | Flags exist; review due Stage 02 |
| R10 | Kaggle removes or changes the file | L | H | SHA-256 recorded; keep a private copy | Hash recorded; copy is the owner's task |
| R11 | Python 3.11 and capped libraries go out of support | Certain | M | Move to 3.12 | Decision needed |
| R12 | 2008 is not in any test window | Certain | M | Stated limit on H4 | Accepted |
| R13 | Assumed costs are wrong | M | H | Four cost levels; break-even cost reported | Designed |
| R14 | Market data leaks through CI logs, caches or artifacts | L | H | CI downloads none; file-type test | Controlled |
| R15 | Research exceeds runner time or memory | L | M | Capped budgets; measured benchmark | Estimated to fit |
| R16 | Streamlit limits change | M | L | Small aggregate files; light dependencies | Controlled |
| R17 | Data ends in 2017, so findings may not hold today | Certain | M | Stated in all output | Accepted |
