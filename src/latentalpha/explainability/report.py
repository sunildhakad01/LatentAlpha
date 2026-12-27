"""Render the explanation report. Every number comes from the run."""

from __future__ import annotations

import polars as pl

from latentalpha.backtesting.report import _number, _percent
from latentalpha.factors.report import WARNING, _table

NAMES = {
    "momentum_12_1": "12-1 month momentum",
    "ridge": "Ridge",
    "elastic_net": "Elastic Net",
    "lgbm_regressor_tuned": "LightGBM regression, tuned",
    "lgbm_ranker_tuned": "LightGBM ranking, tuned",
    "random": "Random scores (control)",
}


def _interval(low: float | None, high: float | None, digits: int = 4) -> str:
    return "n/a" if low is None else f"{_number(low, digits)} to {_number(high, digits)}"


def _direction(values: list[float]) -> str:
    signs = {v > 0 for v in values}
    if not signs:
        return "not used"
    return "changes" if len(signs) > 1 else "raises" if signs == {True} else "lowers"


def _case(case: dict) -> str:
    parts = [p for p in case["contributions"] if p["contribution"] != 0]
    up = sum(p["contribution"] for p in parts if p["contribution"] > 0)
    down = sum(p["contribution"] for p in parts if p["contribution"] < 0)
    rows = [
        [
            f"`{p['feature']}`",
            "missing" if p["value_band"] is None else f"{p['value_band']} of 10",
            f"{p['contribution']:+.4f}",
        ]
        for p in parts[:6]
    ]
    return f"""**{case["case"].capitalize()} of {case["stocks_ranked"]} stocks.** Base {case["base"]:.4f}, raised by {up:.4f}, lowered by {-down:.4f}, giving {case["score"]:.4f}. The six largest parts:

{_table(["Input", "Value band", "Contribution"], rows)}
"""


def render(record: dict, importance: pl.DataFrame, cases: list[dict]) -> str:
    models, traces = record["models"], record["traceability"]
    settings, run = record["settings"], record["run"]
    overview = [
        [
            NAMES[m["model"]],
            _number(m["mean_ic"], 4),
            _interval(m["ci_low"], m["ci_high"]),
            _number(m["stability"]["rank_correlation"]),
            _number(m["stability"]["lowest_pair"]),
            _percent(m["stability"]["top_overlap"], 0),
            f"{m['stability']['same_direction']} of {m['stability']['inputs_used_twice_or_more']}",
        ]
        for m in models
    ]
    shares = []
    for m in models:
        own = importance.filter(pl.col("model") == m["model"])
        years = sorted(own["year"].unique())
        rows = []
        for item in m["importance"][:6]:
            used = {
                r["year"]: r
                for r in own.filter(pl.col("feature") == item["feature"]).iter_rows(named=True)
            }
            rows.append(
                [
                    f"`{item['feature']}`",
                    *(_percent(used[y]["share"], 0) if y in used else "–" for y in years),
                    _direction(
                        [r["direction"] for r in used.values() if r["direction"] is not None]
                    ),
                    _number(item["ic_drop"], 4),
                    _interval(item["ci_low"], item["ci_high"]),
                ]
            )
        header = ["Input", *map(str, years), "A high value", "IC lost", "95% interval"]
        note = (
            "Its own IC is above zero, so the IC lost carries some information."
            if m["permutation_informative"]
            else "Its own IC cannot be told from zero, so the IC lost says little."
        )
        shares.append(f"### {NAMES[m['model']]}\n\n{note}\n\n{_table(header, rows)}")
    skilled = next((m for m in models if m["permutation_informative"]), None)
    biggest = "none was found."
    if skilled:
        top = max(skilled["importance"], key=lambda r: r["mean_share"])
        useful = max(skilled["importance"], key=lambda r: r["ic_drop"])
        biggest = (
            f"`{top['feature']}` moves the scores most ({_percent(top['mean_share'], 0)} on "
            f"average) and losing it costs {_number(top['ic_drop'], 4)} of IC. Losing "
            f"`{useful['feature']}` costs {_number(useful['ic_drop'], 4)}, in the "
            f"{useful['years_used']} years that used it."
        )
    example = [c for c in cases if c["model"] == "lgbm_regressor_tuned"]
    example = [c for c in example if c["year"] == max(c["year"] for c in example)]
    shown = "\n".join(_case(c) for c in example if c["case"] != "middle score")
    halves = [
        t["half_sample_rank_correlation"]
        for t in traces
        if t["half_sample_rank_correlation"] is not None
    ]
    return f"""# What the models used

{WARNING}

Validation years 2011 to 2014. The last session loaded is {run["last_session_loaded"]}.

**These are associations, not causes.** A contribution shows how a model used an input. It does not show that the input moves prices. Correlated inputs share credit in arbitrary ways, and a model can lean on noise. None of these models was selected: the frozen strategy is 12-1 month momentum, whose score is simply the stock's own past return and needs no explanation.

## Can the explanations be trusted?

{
        _table(
            ["Check", "Result"],
            [
                [
                    "Saved scores reproduced before explaining",
                    f"{sum(t['rows_checked'] for t in traces):,} scores, largest gap {max(t['largest_score_gap'] for t in traces):.1g}",
                ],
                [
                    "Published yearly IC reproduced",
                    f"largest gap {max(t['ic_gap'] for t in traces):.1g}",
                ],
                [
                    "Base plus contributions equals the score",
                    f"largest gap {max(t['additivity_gap'] for t in traces):.1g}",
                ],
                [
                    "Importance order in two halves of the sample",
                    f"rank correlation {min(halves):.2f} or higher",
                ],
            ],
        )
    }

Each model and year is explained on up to {traces[0]["rows_explained"]:,} rows: {
        settings["sample_sessions"]
    } evenly spaced sessions with {
        settings["sample_stocks"]
    } random stocks each. LightGBM uses SHAP TreeExplainer. Ridge and Elastic Net use coefficient times standardised input.

## Stability from year to year

{
        _table(
            [
                "Model",
                "Mean IC",
                "95% interval",
                "Importance order, average agreement",
                "Lowest pair of years",
                "Shared top-5 inputs",
                "Inputs with a constant direction",
            ],
            overview,
        )
    }

Agreement is a rank correlation between years; 1 is perfect. An input that a year did not use counts as zero. Each year selects its own inputs from earlier data, which lowers agreement.

## Importance by model

The yearly columns show each input's share of all contributions; a dash means the input was not selected that year. *IC lost* is the drop in daily IC when the input is shuffled among the stocks of each session, over the years that used it. Shuffling one of several similar inputs understates it, because the others stand in.

{chr(10).join(s + chr(10) for s in shares)}
**Large contributions are not the same as useful ones.** In the only model with skill above zero, {
        biggest
    }

## Two single predictions

LightGBM regression, {
        example[0]["year"]
    }, from the middle session of the sample. Cases are chosen by a fixed rule, not for their looks. Values are shown as bands from 1 (lowest) to 10 (highest), because single-stock data may not be published.

{shown}
All {len(cases)} cases are in `local_explanations.json`.

## Run

{run["run_seconds"]:.0f} seconds, {run["peak_rss_mb"]:,} MB peak memory. Version {
        record["version"]
    }, commit `{record["git_commit"][:7]}`.
"""
