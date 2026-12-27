# Decisions

Each entry gives the choice, the reason and what would change it.

### ADR-001: Selected stack
Use the stack fixed in the project brief. No database server, message queue, GPU framework or paid API. All 17 libraries install together, and the test suite uses each of them (mainly `tests/integration/test_stack.py`).

### ADR-002: Python 3.11, with capped scientific libraries
Python 3.11 is required by the brief and works today. However, current NumPy, SciPy, scikit-learn and SHAP releases have **dropped it**, so those four are held at the last compatible series. They will receive no further updates here, and Python 3.11 itself reaches end of life in October 2027, after which Streamlit Cloud will not run it.
*Revisit:* moving to 3.12 is recommended before Stage 03. It needs owner approval.

### ADR-003: One package and one lockfile
Research and development share `uv.lock`. CI installs with `--locked`, so an outdated lock fails.

### ADR-004: Strict configuration
Pydantic models reject unknown keys and unsafe values. Shuffled validation, a zero execution lag, zero-cost-only reporting and budgets above the agreed caps cannot be expressed. Each configuration has a SHA-256 fingerprint.

### ADR-005: Kaggle data accepted for development, with limited claims
It is the only approved price source, downloads without login and passes integrity checks well enough to use. It contains no delisted companies, so absolute performance claims are barred. *Needs owner confirmation.*

### ADR-006: Separate dashboard dependencies
Streamlit Cloud would otherwise install the full research environment from the root `uv.lock`. A three-package `dashboard/requirements.txt` takes priority. A test keeps its versions equal to the lock.

### ADR-007: Sample starts on 2005-02-25
Only 365 securities have earlier history, selected in an unknown way. Using them would add a second selection bias.

### ADR-008: Four test folds of 378 days
One-year folds would give four years of test data; 18-month folds give six, which improves statistical power while leaving over 1,000 training days in the first fold. The cost is that 2008 stays in training.

### ADR-009: Purge by the longest label in every fold
All horizons share the same folds, so horizon comparisons (H4) use identical test dates. The 5-day model loses 16 training days as a result.

### ADR-010: One holdout for both profiles
If the demo used later data freely, it would reveal the research holdout. Both start it on 2016-01-04, enforced by a test.

### ADR-011: Interpret symbolic expressions
DEAP's `gp.compile` calls Python's `eval`. Expressions are walked node by node over an allowlist instead, and a source scan blocks `eval` and `exec`. DEAP still handles tree generation and evolution. The scan catches direct calls only, so review is still needed.

### ADR-012: No public market data
The Kaggle licence cannot be confirmed at its origin, and the French library prohibits redistribution. Files are downloaded when needed, verified by hash, and ignored by Git.

### ADR-013: CI actions pinned to commits
Tags can be moved; commit hashes cannot. The workflow has read-only permissions.

### ADR-014: yfinance deferred
It is optional and nothing needs it yet, so no unused dependency or adapter was added.
