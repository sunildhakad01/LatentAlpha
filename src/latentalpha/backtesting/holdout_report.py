"""Render the holdout report. Every number comes from the run."""

from __future__ import annotations

from latentalpha.backtesting.report import _name, _number, _p, _percent, _yes
from latentalpha.factors.report import WARNING, _table

TITLES = {
    "h1": "H1: factors predict returns",
    "h2": "H2: LightGBM adds value",
    "h3": "H3: symbolic factors help",
    "h4": "H4: effects vary by horizon or regime",
    "h5": "H5: costs and risk erode gains",
}
PARTS = {
    "factor": "a factor passes",
    "lightgbm": "LightGBM beats all baselines",
    "added_value": "adds to other factors",
    "short_expression_matches": "short expression matches the best factor",
    "regimes": "calm against turbulent",
    "horizons": "5, 10 and 20 sessions",
    "costs": "costs",
    "risk_exposure": "risk exposure",
}
CONDITIONS = {
    "ic_interval_above_zero": "95% interval of the mean IC above zero",
    "ic_beats_random_signals": "IC above 97.5% of random signals",
    "active_return_interval_above_zero": "95% interval of return above the universe over zero",
    "six_factor_alpha_t_above_two": "Six-factor alpha with t above 2",
}
PERIOD_NAMES = {"2016_2017": "2016 to 2017 (untouched)", "2015": "2015 (seen in factor statistics)"}


def _parts(answers: dict) -> str:
    return "; ".join(f"{PARTS[k]}: {_yes(v)}" for k, v in answers.items())


def _period(name: str, r: dict) -> str:
    s = r["strategy"]
    names = [s["strategy"], "universe_equal_weight", "spy"]
    rows = [
        [
            _name(n),
            _percent(r["portfolios"][n]["cumulative_return"]),
            _percent(r["portfolios"][n]["annual_volatility"]),
            _number(r["portfolios"][n]["sharpe"]),
            _percent(r["portfolios"][n]["max_drawdown"]),
            _number(r["portfolios"][n]["beta"]),
        ]
        for n in names
    ]
    models = [
        [
            n.replace("|", ", "),
            _number(v["mean_ic"], 4),
            f"{_number(v['ci_low'], 4)} to {_number(v['ci_high'], 4)}",
        ]
        for n, v in r["models"].items()
    ]
    luck, active, alpha = s["random_signals"], s["active_return"], s["six_factor_alpha"]
    everything = sorted(
        (n for n in r["portfolios"] if "|" in n),
        key=lambda n: -(r["portfolios"][n]["sharpe"] or 0),
    )
    all_rows = [
        [
            _name(n),
            _percent(r["portfolios"][n]["cumulative_return"]),
            _number(r["portfolios"][n]["sharpe"]),
            _percent(r["portfolios"][n]["active_return"]["annual"]),
            _number(r["attribution"][n]["five_factor_momentum"]["alpha_t"]),
        ]
        for n in everything
    ]
    first, last = r["sessions"]
    return f"""## {PERIOD_NAMES[name]}

Traded sessions {first} to {last}. Models trained up to {
        ", ".join(f"{d} for {y}" for y, d in r["training_ends"].items())
    }.

**The frozen strategy was {s["verdict"]}.** {_name(s["strategy"])}, weekly, 10 bps one way.

{_table(["Condition", "Met"], [[CONDITIONS[k], _yes(v)] for k, v in s["conditions"].items()])}

- Mean IC {_number(s["ic"]["mean"], 4)} (95% interval {_number(s["ic"]["ci_low"], 4)} to {
        _number(s["ic"]["ci_high"], 4)
    }). Among {luck["draws"]} random signals that change as slowly, a share of {
        _p(luck["p_value"])
    } did as well.
- Return above the universe {_percent(active["annual"])} a year (95% interval {
        _percent(active["ci_low"])
    } to {_percent(active["ci_high"])}).
- Six-factor alpha {_percent(alpha["alpha_annual"])} a year, t = {_number(alpha["alpha_t"])}.

{_table(["Portfolio", "Total return", "Volatility", "Sharpe", "Max drawdown", "Beta"], rows)}

### Models

{_table(["Model", "Mean IC", "95% interval"], models)}

Factors that pass H1's rule here: {len(r["h1"]["passing"])} of {len(r["h1"]["factors"])}{
        f" ({', '.join(r['h1']['passing'])})" if r["h1"]["passing"] else ""
    }. {r["h1"]["same_sign"]} of {len(r["h1"]["factors"])} have the same sign as in development.

### All 24 portfolios

Reported for completeness. None may replace the frozen strategy. Long-short results are theoretical.

{_table(["Portfolio", "Total return", "Sharpe", "Above universe", "Six-factor alpha t"], all_rows)}
"""


def render(content: dict) -> str:
    rows = [
        [TITLES[h], _parts(v["development"]), _parts(v["holdout_2016_2017"]), v["conclusion"]]
        for h, v in content["hypotheses"].items()
    ]
    order = [n for n in PERIOD_NAMES if n in content["periods"]]
    body = "\n".join(_period(n, content["periods"][n]) for n in order)
    return f"""# Holdout report

{WARNING}

The holdout was opened once, on {content["run"]["opened_at"][:10]}, after everything was fixed in `artifacts/final_evaluation_manifest.json`. Nothing was changed afterwards.

{_table(["Hypothesis", "2011 to 2014", "2016 to 2017", "Conclusion"], rows)}

{body}"""
