"""Render the factor research report from results. Every number comes from the run."""

from __future__ import annotations

import polars as pl

WARNING = (
    "> *Universe: securities still trading in 2017, applied to earlier dates. Failed and "
    "acquired companies are missing. Results are affected by survivorship bias and are not "
    "achievable historical returns.*"
)
FAMILIES = {
    "momentum": "Momentum",
    "mean_reversion": "Mean reversion",
    "volatility": "Volatility",
    "volume_liquidity": "Volume and liquidity",
    "statistical": "Statistical",
}


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def _rows(statistics: pl.DataFrame, sample: str, horizon: int) -> pl.DataFrame:
    return statistics.filter(pl.col("sample") == sample, pl.col("horizon") == horizon)


def family_stability(records: dict, statistics: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """Families from most to least stable, by the rule fixed in the protocol."""
    stable = pl.DataFrame(
        [(f["id"], f["annual_sign_stability"]) for f in records["factors"]],
        schema=["factor_id", "stability"],
        orient="row",
    )
    return (
        _rows(statistics, "development", horizon)
        .join(stable, on="factor_id")
        .group_by("family")
        .agg(
            pl.len().alias("factors"),
            pl.col("stability").median(),
            pl.col("ic_ir").abs().median().alias("abs_ir"),
            pl.col("hac_t").abs().max().alias("max_abs_t"),
            pl.col("turnover").median(),
        )
        .sort(["stability", "abs_ir", "family"], descending=[True, True, False])
    )


def render(records: dict, result: dict, performance: dict) -> str:
    statistics, h = result["statistics"], result["primary"]
    factors = records["factors"]
    development = _rows(statistics, "development", h)
    tests = _rows(statistics, "test_windows", h)
    passing = [f["id"] for f in factors if f["h1"]["passes"]]
    selected = [f for f in factors if f["selected"]]
    families = family_stability(records, statistics, h)
    n = len(factors)

    def count(frame: pl.DataFrame, rule: pl.Expr) -> int:
        return frame.filter(rule).height

    verdict = (
        f"**H1 is supported within this sample:** {len(passing)} of {n} factors meet all three "
        f"conditions ({', '.join(f'`{p}`' for p in passing)})."
        if passing
        else f"**H1 is not supported:** none of the {n} factors meets all three conditions."
    )
    tally = _table(
        ["Sample", "Sessions", "p < 5%, uncorrected", "BH q < 5%", "BY q < 5%", "Largest \\|t\\|"],
        [
            [
                label,
                frame["sessions"].max(),
                count(frame, pl.col("p_value") < 0.05),
                count(frame, pl.col("q_bh") < 0.05),
                count(frame, pl.col("q_by") < 0.05),
                f"{frame['hac_t'].abs().max():.2f}",
            ]
            for label, frame in (
                ("Development period", development),
                ("Pooled test windows", tests),
                ("Before 2011-03-11", _rows(statistics, "before_dividends", h)),
                ("From 2011-03-11", _rows(statistics, "with_dividends", h)),
            )
        ],
    )
    horizons = _table(
        ["Horizon", "p < 5%", "BH q < 5%", "Largest \\|t\\|", "Median \\|IC\\|"],
        [
            [
                f"{k} sessions",
                count(frame, pl.col("p_value") < 0.05),
                count(frame, pl.col("q_bh") < 0.05),
                f"{frame['hac_t'].abs().max():.2f}",
                f"{frame['mean_ic'].abs().median():.4f}",
            ]
            for k in result["labels"]
            for frame in [_rows(statistics, "development", k)]
        ],
    )
    by_id = {f["id"]: f for f in factors}
    test_t = dict(tests.select("factor_id", "hac_t").rows())
    strongest = development.sort(pl.col("hac_t").abs(), descending=True)
    full = _table(
        [
            "Factor",
            "Mean IC",
            "95% interval",
            "t",
            "BH q",
            "IR",
            "IC > 0",
            "Top minus bottom",
            "Turnover",
            "Coverage",
            "Test t",
            "As expected",
            "Outcome",
        ],
        [
            [
                f"`{r['factor_id']}`",
                f"{r['mean_ic']:+.4f}",
                f"{r['ci_low']:+.4f} to {r['ci_high']:+.4f}",
                f"{r['hac_t']:+.2f}",
                f"{r['q_bh']:.2f}",
                f"{r['ic_ir']:+.3f}",
                f"{r['positive_ic_share']:.0%}",
                f"{r['top_minus_bottom'] * 1e4:+.0f} bps",
                f"{r['turnover']:.0%}",
                f"{r['coverage']:.1%}",
                f"{test_t[r['factor_id']]:+.2f}",
                {0: "no view"}.get(
                    by_id[r["factor_id"]]["expected_sign"],
                    "yes"
                    if by_id[r["factor_id"]]["expected_sign"]
                    == by_id[r["factor_id"]]["observed_sign"]
                    else "**no**",
                ),
                by_id[r["factor_id"]]["selection_reason"].replace("|", "\\|"),
            ]
            for r in strongest.iter_rows(named=True)
        ],
    )
    family_table = _table(
        [
            "Family",
            "Factors",
            "Years with the same sign",
            "Median \\|IR\\|",
            "Largest \\|t\\|",
            "Median turnover",
        ],
        [
            [
                FAMILIES[r["family"]],
                r["factors"],
                f"{r['stability']:.0%}",
                f"{r['abs_ir']:.3f}",
                f"{r['max_abs_t']:.2f}",
                f"{r['turnover']:.0%}",
            ]
            for r in families.iter_rows(named=True)
        ],
    )
    decay = result["decay"].filter(
        pl.col("factor_id").is_in(strongest["factor_id"].head(8).to_list())
    )
    weeks = sorted(decay["week"].unique())
    decay_table = _table(
        ["Factor", *[f"Week {w}" for w in weeks]],
        [
            [f"`{name}`"]
            + [
                f"{r['mean_ic']:+.4f} (t {r['hac_t']:+.1f})"
                for r in decay.filter(pl.col("factor_id") == name)
                .sort("week")
                .iter_rows(named=True)
            ]
            for name in strongest["factor_id"].head(8)
        ],
    )
    # Each rebalance sells and rebuys the turned-over share of both groups.
    costs = _table(
        ["Factor", "Spread before costs", "Turnover", "One-way cost that removes it"],
        [
            [
                f"`{r['factor_id']}`",
                f"{abs(r['top_minus_bottom']) * 1e4:.0f} bps",
                f"{r['turnover']:.0%}",
                f"{abs(r['top_minus_bottom']) * 1e4 / (4 * r['turnover']):.1f} bps",
            ]
            for r in strongest.head(8).iter_rows(named=True)
        ],
    )
    high = result["correlations"].filter(
        pl.col("factor_a") < pl.col("factor_b"), pl.col("rank_correlation").abs() > 0.8
    )
    counts = [
        sum(f["selected_in_fold"][k] for f in factors) for k in range(len(result["windows"].folds))
    ]
    surprising = [
        f["id"] for f in factors if f["expected_sign"] and f["expected_sign"] != f["observed_sign"]
    ]
    return f"""# Factor research report

Generated by `latentalpha-factors`. Registry {records["registry_version"]}, data {records["dataset_version"]}, configuration `{records["config_sha256"][:16]}`. Rules were fixed beforehand in the [research protocol](../../../docs/RESEARCH_PROTOCOL.md).

{WARNING}

Targets are adjusted-price research returns from the open of *t+1* to the open of *t+1+h*. The primary horizon is {h} sessions. No price from 2016 or later was loaded; the last session read was {performance["last_session_loaded"]}.

## Result

{verdict} The conditions are |t| above 3, a 5% false discovery rate across all {n} factors, and the same sign in at least three quarters of the test windows.

{tally}

If no factor worked, about {0.05 * n:.0f} of {n} independent tests would still fall below 5% before correction. The factors are correlated, so the actual number would vary widely around that.

{len(surprising)} of {sum(1 for f in factors if f["expected_sign"])} factors with a stated direction had the opposite sign.

### By horizon, development period

{horizons}

Each horizon is corrected separately. The longer horizons are secondary.

## Stability by family

{family_table}

"Years with the same sign" is the median share of calendar years whose mean IC has the sign of the whole period. A factor with no effect would score above 50%, because the whole period includes each year.

## Selection

{len(selected)} of {n} factors pass on the full development period: {", ".join(f"`{f['id']}`" for f in selected) or "none"}.

Selected inside each training window: {", ".join(str(c) for c in counts)} factors, for folds 1 to {len(counts)}. **Models must use these per-fold lists.** The full-period list has seen every test window, so it is only for the final model and the holdout.

The |t| screen is loose on purpose. Being selected is not evidence that a factor works.

{high.height} factor pairs have a rank correlation above 0.8 in size.

## How fast the signal fades

Mean IC against the 5-session return starting one to four weeks after the signal, for the eight largest |t|. Choosing these eight from the results makes week 1 look better than it is.

{decay_table}

## Would it survive costs?

A rough check, **added after the results were seen**; it decides nothing. Trading the top and bottom fifths every {h} sessions costs about 4 × turnover × the one-way cost. The planned assumption is 10 bps one way.

{costs}

## All factors

Development period, {h}-session horizon, ordered by |t|. "Top minus bottom" is the average {h}-session return of the highest fifth less the lowest fifth, before costs. Turnover is the share of those two groups replaced every {h} sessions. "Test t" covers the pooled test windows.

{full}

## Method

- **IC:** Spearman correlation across universe members for each session, dropping missing pairs.
- **t-statistics:** Newey–West with max(2h, ⌊4(T/100)^(2/9)⌋) lags, because consecutive {h}-session returns overlap.
- **Intervals:** moving-block bootstrap with 2,000 draws and blocks of at least 4h sessions.
- **Multiple testing:** Benjamini–Hochberg (BH) assumes independent or positively dependent tests. Several factors are negatives of others, so this may not hold. Benjamini–Yekutieli (BY) is valid under any dependence but stricter, and is shown as a check. H1 uses BH, as the protocol states.
- **Not covered by the correction:** the choice of factors from published research, which has already been filtered for success.

## Run

{performance["run_seconds"]} seconds and {performance["peak_rss_mb"] / 1000:.1f} GB of memory, for {performance["securities"]} securities and {performance["sessions"]:,} sessions. Factor values take {performance["factor_values_mb"]} MB and stay on the machine that made them, because they are security-level data.
"""
