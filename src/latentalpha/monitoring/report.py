"""Render the monitoring report. Every number comes from the run."""

from __future__ import annotations

import polars as pl

from latentalpha.backtesting.report import _number, _p, _percent, _yes
from latentalpha.explainability.report import NAMES
from latentalpha.factors.report import FAMILIES, WARNING, _table

REGIMES = {
    "high_volatility": "High volatility",
    "bullish": "Bullish",
    "bearish": "Bearish",
    "sideways": "Sideways",
}
CONDITIONS = {
    "data_not_used_before": "data never used before",
    "enough_sessions": "enough sessions",
    "better_than_selected_model": "better than the selected model",
    "own_ic_above_zero": "own IC above zero",
    "tests_passed": "tests passed",
    "owner_approved": "owner's approval",
}


def _share(texts: pl.Series) -> float:
    pairs = [tuple(map(int, t.split(" of "))) for t in texts]
    return sum(a for a, _ in pairs) / max(sum(b for _, b in pairs), 1)


def _decay(summary: pl.DataFrame, record: dict) -> str:
    factors = summary.filter(pl.col("family") != "model")
    models = summary.filter(pl.col("family") == "model")
    signed = factors.filter(pl.col("expected_sign") != 0).with_columns(
        (pl.col(c) * pl.col("expected_sign"))
        for c in ("mean_ic", "trend_first_half", "trend_second_half")
    )
    horizons = sorted(factors["horizon"].unique())

    def at(frame: pl.DataFrame, h: int) -> pl.DataFrame:
        return frame.filter(pl.col("horizon") == h)

    by_horizon = [
        [NAMES[name], *(_number(at(own, h)["mean_ic"].item(), 4) for h in horizons),
         _p(own["equal_horizons_p"][0])]
        for (name,), own in models.group_by("name", maintain_order=True)
    ]  # fmt: skip
    by_family = [
        [FAMILIES[name], *(_number(at(own, h)["mean_ic"].median(), 4) for h in horizons)]
        for (name,), own in signed.group_by("family", maintain_order=True)
    ]
    equal = at(factors, horizons[0])
    in_time = [
        [
            f"{h} sessions",
            _number(at(signed, h)["trend_first_half"].median(), 4),
            _number(at(signed, h)["trend_second_half"].median(), 4),
            f"{int((at(factors, h)['trend_p'] < 0.05).sum())} of {at(factors, h).height}",
            f"{int((at(factors, h)['trend_q'] < 0.05).sum())}",
            _number(at(factors, h)["trend_q"].min(), 2),
        ]
        for h in horizons
    ]
    first = at(factors, horizons[0]).sort("trend_p").head(5)
    steepest = [
        [
            f"`{r['name']}`",
            _number(r["trend_first_half"], 4),
            _number(r["trend_second_half"], 4),
            _number(r["trend_t"]),
            _p(r["trend_p"]),
            _p(r["trend_q"]),
        ]
        for r in first.iter_rows(named=True)
    ]
    speed = [
        [
            FAMILIES[name],
            *(_number(own[f"autocorrelation_{n}"].median()) for n in (1, 5, 20)),
            _percent(own["turnover"].median(), 0),
        ]
        for (name,), own in at(factors, horizons[0]).group_by("family", maintain_order=True)
    ]
    return f"""## Does skill fade with the horizon?

This compares holding periods over the same years. Mean IC of the models, 2011 to 2014:

{_table(["Model", *(f"{h} sessions" for h in horizons), "p, all horizons equal"], by_horizon)}

Median factor in each family, 2006 to 2015, with signs turned so that the expected direction is positive:

{_table(["Family", *(f"{h} sessions" for h in horizons)], by_family)}

{int((equal["equal_horizons_q"] < 0.05).sum())} of {equal.height} factors show a difference between horizons after correction. A longer horizon contains the shorter one, so these ICs overlap.

## Does skill deteriorate over the years?

This compares years at a fixed horizon. It is a different question: a signal can fade within weeks and still work every year.

{_table(["Horizon", "Median IC, first half", "Median IC, second half", "Trend with p < 5%", "After correction", "Smallest corrected p"], in_time)}

The five steepest trends at {horizons[0]} sessions:

{_table(["Factor", "IC, first half", "IC, second half", "Trend t", "p", "Corrected p"], steepest)}

Short-term reversal looks weaker in the second half, but no trend survives the correction for 60 factors.

**Sign changes.** Between separate windows of 63 sessions, factor ICs changed sign {_percent(_share(at(factors, horizons[0])["sign_changes_63"]), 0)} of the time, and {_percent(_share(at(factors, horizons[0])["sign_changes_126"]), 0)} for 126 sessions. Pure noise gives about 50%.

**How fast signals change.** Median rank correlation of a factor with itself, and share of the top and bottom fifth replaced each week:

{_table(["Family", "After 1 session", "5", "20", "Weekly turnover"], speed)}

Rolling 63- and 126-session means and information ratios for every factor and model are in `rolling_ic.parquet`. Each value is dated when its last label was complete, not when the decision was made."""


def _drift(drift: pl.DataFrame, families: dict, changes: pl.DataFrame, record: dict) -> str:
    d = record["settings"]["drift"]
    drift = drift.with_columns(pl.col("feature").replace_strict(families).alias("family"))
    rows = [
        [
            FAMILIES[name],
            _number(own["psi"].median()),
            _number(own["usual_psi"].median()),
            _number(own["wasserstein"].median()),
            _percent((own["psi"] > d["psi_warning"]).mean(), 0),
            _percent(own["warning"].mean(), 0),
        ]
        for (name,), own in drift.group_by("family", maintain_order=True)
    ]
    largest = [
        [
            f"{r['first_session']} to {r['last_session']}",
            _number(r["mean_abs_change"], 3),
            _percent(r["share_above_threshold"], 0),
            f"`{r['factor_a']}`, `{r['factor_b']}`",
            f"{r['pair_before']:.2f} to {r['pair_now']:.2f}",
        ]
        for r in changes.sort("mean_abs_change", descending=True).head(4).iter_rows(named=True)
    ]
    link = [
        [
            NAMES[r["model"]],
            r["months"],
            "never varied" if r["rank_correlation"] is None else _number(r["rank_correlation"]),
        ]
        for r in record["drift_and_next_month_ic"]
    ]
    bad = drift.filter(pl.col("status") != "ok").height
    return f"""## Do the inputs still look like the training data?

Each month-end from 2011 to 2014, the last {d["window_days"]} sessions of raw factor values are compared with the values in the training window then in force. That gives {drift.height:,} comparisons; {bad or "none"} had missing or constant data that prevented a distance.

{_table(["Family", "Median PSI", "PSI usual within training", "Median Wasserstein", f"PSI above {d['psi_warning']}", "Flagged"], rows)}

**The rule of thumb raises false alarms.** PSI above {d["psi_warning"]} is often read as a major shift. It occurred in {_percent((drift["psi"] > d["psi_warning"]).mean(), 0)} of comparisons, but some quarters *inside* the training window differ just as much, because volatility comes in waves. Requiring more than the usual training level leaves {_percent(drift["warning"].mean(), 1)}.

**The models themselves hardly see this drift.** Their inputs are ranks within each session, which always have the same spread. The largest PSI of any ranked input is {drift["psi_of_ranks"].max():.4f}. What can still change for them is how factors move together.

**Cross-factor correlations** in each {record["settings"]["decay"]["correlation_days"]}-session window against all earlier sessions; the four largest changes of {changes.height}:

{_table(["Window", "Mean absolute change", f"Pairs moving more than {record['settings']['decay']['correlation_change']}", "Largest change", "From, to"], largest)}

**Drift did not foretell weak skill.** Rank correlation between a model's share of flagged inputs and its IC in the following month:

{_table(["Model", "Months", "Correlation"], link)}

With 48 months this is weak evidence either way. A drift flag is a reason to look, not proof that a model failed.

*Method.* PSI: {d["bins"]} bins with equal shares of the training values, open at both ends, tied edges merged, shares floored at {d["floor"]}. Wasserstein distance: from 1,000 quantiles, divided by the training interquartile range. The usual level is the {_percent(d["calibration_quantile"], 0)} quantile over training blocks. It includes 2008, so only a shift larger than most of that crisis stands out in volatility factors."""


def _regimes(table: pl.DataFrame, record: dict) -> str:
    r, check = record["settings"]["regimes"], record["regime_test_check"]
    models = table.filter(pl.col("family") == "model")

    def cell(row: dict) -> str:
        if row["mean_ic"] is None:
            return "n/a"
        return (
            f"{_number(row['mean_ic'], 3)} ({_number(row['t'], 1)}){'' if row['enough'] else ' †'}"
        )

    def line(label: str, own: pl.DataFrame, extra: list) -> list:
        by = {x["regime"]: x for x in own.iter_rows(named=True)}
        return [label, *(cell(by[k]) for k in REGIMES), _p(own["equal_p"][0]), *extra]

    model_rows = [
        line(NAMES[name], own, []) for (name,), own in models.group_by("name", maintain_order=True)
    ]
    factors = table.filter(pl.col("family") != "model").sort("equal_p", "name")
    best = [
        line(f"`{name}`", own, [_p(own["equal_q"][0]), _p(own["placebo_p"][0])])
        for (name,), own in list(factors.group_by("name", maintain_order=True))[:6]
    ]
    sizes = [
        [REGIMES[k], v["sessions"], v["episodes"]]
        for k, v in record["regime_sessions"].items()
        if k in REGIMES
    ]
    first = models.filter(pl.col("name") == record["selected_model"])
    counts = {x["regime"]: x["sessions"] for x in first.iter_rows(named=True)}
    return f"""## Does skill depend on the market?

Each session gets one label after its close, from SPY prices up to that day:

1. **High volatility:** {r["volatility_days"]}-session volatility at or above the {r["high_volatility"] * 100:.0f}th percentile of the {r["percentile_days"]} sessions before it.
2. Otherwise **bullish** if the {r["return_days"]}-session return is above {_percent(r["bullish_above"], 0)}, **bearish** below {_percent(r["bearish_below"], 0)}, and **sideways** in between.

{_table(["Regime", "Sessions, 2005 to 2015", "Separate episodes"], sizes)}

{record["regime_sessions"]["unknown"]["sessions"]} sessions have no label, nearly all in the first year, before enough history exists.

**Models, 2011 to 2014.** Mean IC with its t-statistic in brackets. † marks fewer than 60 sessions or 3 episodes:

{_table(["Model", *REGIMES.values(), "p, all equal"], model_rows)}

LightGBM's high IC in turbulent markets rests on {counts["high_volatility"]} sessions. It is a lead for new data, not a finding.

**Factors, 2006 to 2015.** The six with the smallest p of 60:

{_table(["Factor", *REGIMES.values(), "p, all equal", "Corrected p", "Placebo p"], best)}

{check["significant_after_correction"]} of 60 factors differ between regimes after correction. **A placebo weakens this.** The regime calendar was moved against the ICs {check["shifts"]} times, which destroys any real link. The test still gave p < 5% in {_percent(check["placebo_share_p_below_5_percent"], 0)} of cases instead of 5%, and in {_percent(check["share_of_placebos_with_as_many"], 0)} of the shifts at least as many factors passed. The result is suggestive at most. The smallest placebo p that {check["shifts"]} shifts can give is {1 / (1 + check["shifts"]):.3f}."""


def _checks(checks: pl.DataFrame, record: dict) -> str:
    rules = record["settings"]["lifecycle"]
    short, long = record["settings"]["decay"]["windows"]
    periods = checks["period"].unique().sort().to_list()

    def alarms(own: pl.DataFrame, period: str) -> str:
        part = own.filter(pl.col("period") == period).drop_nulls("ic_126")
        return f"{int(part['deterioration_warning'].sum())} of {part.height}"

    rows = [
        [NAMES[name], *(alarms(own, p) for p in periods)]
        for (name,), own in checks.group_by("model", maintain_order=True)
    ]
    rates = record["alarm_rates"]
    simulated = [
        [
            f"{r['true_ic']:.2f} throughout"
            if r["then"] == r["true_ic"]
            else f"{r['true_ic']:.2f}, then {r['then']:.0f} after two years",
            _percent(r["alarm_within_four_years"], 0),
        ]
        for r in rates
    ]
    promoted = [
        [
            NAMES[c["challenger"]],
            _number(c["ic_difference"], 4),
            f"{_number(c['ci_low'], 4)} to {_number(c['ci_high'], 4)}",
            ", ".join(CONDITIONS[k] for k, v in c["conditions"].items() if not v),
            _yes(c["may_be_promoted"]),
        ]
        for c in record["promotion"]
    ]
    good = next(r for r in rates if r["true_ic"] == 0.04 and r["then"] == 0.04)
    return f"""## Monthly checks, replayed

| Finding | Condition |
|---|---|
| Data freshness warning | Data more than {rules["max_age_sessions"]} session old, or under {_percent(rules["min_price_coverage"], 0)} of members with a price |
| Distribution shift warning | At least {_percent(record["settings"]["drift"]["feature_share"], 0)} of a model's inputs flagged at {rules["drift_checks"]} month-ends in a row |
| Sustained IC deterioration | {short}- and {long}-session mean IC both below zero at {rules["deterioration_checks"]} month-ends in a row |
| Candidate retraining | Either of the two warnings above, or the yearly refit. Trains a challenger, replaces nothing |
| Promotion | All of: {", ".join(CONDITIONS.values())} |

**Freshness:** {int(checks["freshness_warning"].sum())} warnings; every member had a price at each check from 2011 to 2014. In the replay the data are always current. Against today's date they are not: they end on {record["data_end"]}.

**Distribution shift:** {int(checks["drift_warning"].sum())} warnings from 2011 to 2014. Later months were not checked, because that would mean loading holdout prices again.

**Sustained deterioration**, month-ends with a warning, out of those with 126 sessions of known results:

{_table(["Model", *periods], rows)}

From 2015 on this uses the published holdout ICs. The rules were written after the holdout result was known, so the warnings of 2016 and 2017 are an illustration, not a successful forecast.

**This alarm is weak.** On simulated four-year histories built from real daily variation, it fired this often:

{_table(["True IC", "At least one warning in four years"], simulated)}

Even a steady and unusually good signal would be flagged in {_percent(good["alarm_within_four_years"], 0)} of four-year histories. When skill really vanished, a warning came within a year in {_percent(rates[-1]["alarm_within_a_year_of_the_fall"], 0)}. An alarm should start a review and nothing more.

**Promotion.** The rule applied to the four trained models, on 2016 to 2017:

{_table(["Challenger", "IC gain over momentum", f"{rules['promotion_level']:.1%} interval", "Conditions not met", "May be promoted"], promoted)}

Every data period has been used, so no model can be promoted without new data, whatever it scores. The code has no function that replaces the selected model."""


def render(record: dict, frames: dict[str, pl.DataFrame]) -> str:
    families = dict(frames["decay_summary"].select("name", "family").iter_rows())
    checks = frames["monthly_checks"]
    drift = frames["feature_drift"]
    check = record["regime_test_check"]
    run = record["run"]
    trends = frames["decay_summary"].filter(pl.col("family") != "model", pl.col("horizon") == 5)
    return f"""# Monitoring report

{WARNING}

**This is a historical simulation, not live monitoring.** The data are frozen and end on {record["data_end"]}. Factors are studied to the end of 2015 and models to the end of 2014. Prices from 2016 were not loaded again. Nothing here changed the frozen strategy or the conclusions on H1 to H5.

## In short

- **Skill over time:** {int((trends["trend_q"] < 0.05).sum())} of 60 factors have a significant trend after correction. Their ICs change sign about as often as noise.
- **Drift:** {_percent(drift["warning"].mean(), 1)} of comparisons were flagged, and no model reached a shift warning. The usual PSI rule of thumb would have flagged {_percent((drift["psi"] > record["settings"]["drift"]["psi_warning"]).mean(), 0)}.
- **Regimes:** {check["significant_after_correction"]} of 60 factors seem to depend on the market, but a placebo matches that in {_percent(check["share_of_placebos_with_as_many"], 0)} of tries.
- **Deterioration:** the selected momentum model was flagged at {int(checks.filter(pl.col("model") == record["selected_model"])["deterioration_warning"].sum())} of {checks.filter(pl.col("model") == record["selected_model"]).drop_nulls("ic_126").height} month-ends. The alarm is unreliable; see below.
- **Promotion:** no model qualifies.

{_decay(frames["decay_summary"], record)}

{_drift(drift, families, frames["correlation_changes"], record)}

{_regimes(frames["regime_performance"], record)}

{_checks(checks, record)}

## Limits

- The universe holds only survivors. Real monitoring would also see companies fail.
- A 63-session window holds only about a dozen independent weekly outcomes. Rolling ICs swing widely without any real change.
- All thresholds are conventions. None was tuned, and none proves that a model failed.
- The regime labels use price returns that lack dividends before March 2011, which lowers 60-session returns slightly.
- Trend and regime tests share the leniency for slow signals found in the [audit](../../../docs/RESEARCH_AUDIT.md).

## Run

{run["run_seconds"]:.0f} seconds, {run["peak_rss_mb"]:,} MB peak memory. Mean ICs match the published factor and model results (largest gap {max(record["gaps_to_published_results"].values()):.1g}). Version {record["version"]}, commit `{record["git_commit"][:7]}`. Sizes and checksums are in `monitoring_manifest.json`. What the models used is in the [explanation report](../explainability/explainability_report.md).
"""
