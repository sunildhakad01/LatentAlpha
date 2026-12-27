# Working rules

These apply to every contributor, human or AI. If a task conflicts with a rule, stop and ask.

1. **No fabricated financial data or research results.** If a source is unavailable, report it. Test fixtures must be hand-written format examples or noise, and labelled as such.
2. **No future information in historical features.** A factor at date *t* uses rows dated *t* or earlier. Because prices are back-adjusted, factors must not depend on absolute price or share-volume levels.
3. **No randomly shuffled primary validation.** Use `latentalpha.validation.splits`.
4. **No optimisation against the final holdout** (from 2016-01-04; for models, from 2015-01-02). It is opened once, after the protocol is frozen. Demo runs do not open it either.
5. **No arbitrary expression execution.** No `eval`, `exec` or `deap.gp.compile`. Symbolic factors are interpreted from an allowlist of operators.
6. **No restricted dataset redistribution.** Never commit, cache in CI or publish raw or per-security market data, or Kenneth French data. Only reviewed aggregates go in `artifacts/`.
7. **No paid infrastructure without approval.** This includes paid data, paid runners and hosted trackers.
8. **No actual trade execution.** No brokerage SDKs or order routing.
9. **Every research-critical calculation requires automated tests**, including a leakage test where time is involved.
10. **Every significant engineering decision requires a documented rationale** in `docs/DECISIONS.md`.

## Reporting

- Negative and null results are reported as prominently as positive ones.
- Count every configuration tried; multiple-testing corrections depend on it.
- Every performance figure carries the survivorship warning from `docs/DATA_SOURCES.md`.

## Before committing

```bash
uv run ruff check . && uv run ruff format --check . && uv run python scripts/validate_config.py && uv run pytest
```
