# Risk register

Likelihood and impact are judgements **before** mitigation: H high, M medium, L low.

| ID | Risk | Class | L | I | Potential impact | Mitigation | Evidence it is controlled |
|---|---|---|---|---|---|---|---|
| R1 | **Look-ahead bias** | Validity | H | H | Results that cannot be achieved | Trade at the next open; backward-looking operators only; fit all processing inside training windows | Changing future data leaves past features unchanged |
| R2 | **Survivorship bias** | Validity | Certain in MVP | H | Inflated returns; distorted factors | Mandatory label; equal-weight benchmark; rebuilt membership; forward test. Only 11 of the original 50 remain | Label present on every output; coverage by year published |
| R3 | **Data snooping** | Statistical | H | H | Protocol slowly fits the test period | Frozen settings; holdout opened once; changes logged | Holdout access recorded in the trial log |
| R4 | **Multiple-testing bias** | Statistical | H | H | Chance findings reported as discoveries | Log every trial; false-discovery control; Holm; Deflated Sharpe | Trial count beside each result |
| R5 | **Overlapping labels** | Statistical | H | H | Overstated significance; train–test leakage | Weekly non-overlapping tests; purge and embargo | Test confirms no label crosses a split |
| R6 | **Wrong corporate-action adjustment** | Data | H | H | False crashes and momentum signals | Review every daily move above 20%†; hand-check a sample against NSE; exceptions table | No unexplained large moves |
| R7 | **Unrealistic execution** | Validity | M | H | Paper profits vanish in practice | Next-open trades; dated costs; double-slippage stress; long-only | Gross and net shown together |
| R8 | **Overfitting** | Statistical | H | H | Good backtest, poor forward results | Simple baselines; fixed tuning budgets; complexity penalty; shuffled-data control | Overfitting probability reported |
| R9 | **Data licensing breach** | Legal | M | H | Blocked access, takedown or legal claim | Data stays local; low request volume; publication filter; licensed source before any commercial use | Filter tests pass; no price data in the repository |
| R10 | **Regulatory exposure** | Legal | M | H | App treated as unregistered research or advice | No named current rankings; delayed examples; professional advice | Release checklist completed |
| R11 | **Computational limits** | Operational | M | M | Jobs time out; app crashes | Fixed search budget; resumable jobs; small result files | Job under 5 hours; app under 1 GB† |
| R12 | **Reproducibility failure** | Operational | M | H | Results cannot be checked | Lock file; seeds; data fingerprints; versioned results | A clean rerun matches |
| R13 | **Low statistical power** | Statistical | H | H | Real effects missed, or noise overinterpreted | "Inconclusive" verdict; publish detectable effects; expand the universe | Power table updated with real data |
| R14 | **Provider or platform change** | Operational | H | H | Pipeline or app stops | One interface per data source; saved snapshots; downloads run locally; static report fallback | Fallback tested |
| R15 | **Snapshot loss or silent revision** | Operational | M | H | Results cannot be reproduced because Yahoo changes past prices | Dated snapshots; private backup; fingerprints in the repository | Snapshot matches its recorded fingerprint |
| R16 | **Market regime change** | Validity | H | M | Past relationships fade | Yearly retraining; regime reporting; decay monitoring | Rolling IC published |

† Project choice.

**Public reproducibility has a limit.** Outsiders cannot rerun the study without their own data access. The project will publish the code, synthetic test data, data fingerprints and fetch instructions, and will say this openly.

**The most serious risks are R2, R4 and R13 together:** a biased, small universe searched by a powerful algorithm. That combination is likely to produce convincing false discoveries, which is why formula search comes last in the MVP.
