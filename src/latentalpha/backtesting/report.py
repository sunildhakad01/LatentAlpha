"""Render the portfolio report. Every number comes from the run."""

from __future__ import annotations

from latentalpha.factors.report import WARNING, _table

SIGNALS = {
    "momentum_12_1": "12-1 month momentum",
    "ridge": "Ridge",
    "lgbm_regressor_tuned": "LightGBM",
    "symbolic": "Symbolic expression",
}
BUILDS = {
    "top_10": "Top 10, equal weight",
    "top_20": "Top 20, equal weight",
    "inverse_volatility": "Top 20, inverse volatility",
    "minimum_variance": "Top 20, minimum variance",
    "long_short": "Long-short, dollar neutral",
    "long_short_beta_neutral": "Long-short, dollar and beta neutral",
}
OTHERS = {"universe_equal_weight": "All eligible stocks, equal weight", "spy": "SPY, buy and hold"}


def _name(key: str) -> str:
    signal, _, build = key.partition("|")
    return f"{SIGNALS[signal]}: {BUILDS[build].lower()}" if build else OTHERS[key]


def _percent(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def _number(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _yes(value: bool) -> str:
    return "yes" if value else "no"


def _p(value: float | None) -> str:
    return "n/a" if value is None else "<0.001" if value < 0.001 else f"{value:.3f}"


def _performance(record: dict, keys: list[str]) -> str:
    return _table(
        [
            "Portfolio",
            "Cumulative",
            "CAGR",
            "Volatility",
            "Sharpe",
            "Sortino",
            "Max drawdown",
            "Calmar",
            "Beta",
            "Turnover",
            "VaR",
            "CVaR",
            "Costs, share of capital",
        ],
        [
            [
                _name(k),
                _percent(r["cumulative_return"]),
                _percent(r["cagr"]),
                _percent(r["annual_volatility"]),
                _number(r["sharpe"]),
                _number(r["sortino"]),
                _percent(r["max_drawdown"]),
                _number(r["calmar"]),
                _number(r["beta"]),
                f"{r['annual_turnover']:.1f}x",
                _percent(r["var_95"]),
                _percent(r["cvar_95"]),
                _percent(r["transaction_costs_share_of_capital"]),
            ]
            for k in keys
            for r in [record["portfolios"][k]]
        ],
    )


def render(record: dict, explained: dict, result: dict) -> str:
    portfolios, settings = record["portfolios"], record["settings"]
    tried, selected = result["tried"], record["selected"]
    primary = settings["costs"]["primary_one_way_bps"]
    levels = settings["costs"]["one_way_bps"]
    chosen, universe = portfolios[selected], portfolios["universe_equal_weight"]
    spy = portfolios["spy"]
    long_only = [k for k in tried if "long_short" not in k]
    long_short = [k for k in tried if "long_short" in k]
    better = [
        k
        for k in tried
        if portfolios[k]["active_return"]["q_bh"] < 0.05
        and portfolios[k]["active_return"]["annual"] > 0
    ]
    active = chosen["active_return"]
    alphas = {
        label: explained["portfolios"][selected][label]
        for label in ("three_factor", "five_factor_momentum")
    }
    significant = {
        label: [k for k in tried if explained["portfolios"][k][label]["alpha_q_bh"] < 0.05]
        for label in alphas
    }
    h4, h5, luck = record["h4"], record["h5"], record["overfitting"]
    lost = h5["net_minus_gross_annual"]
    short = h5["alpha_minus_gross_annual"]
    insolvent = [k for k in portfolios if portfolios[k]["insolvent"]]

    against = _table(
        [
            "Portfolio",
            "Return above universe, a year",
            "95% interval",
            "t",
            "BH q",
            "Information ratio",
            "Break-even cost",
        ],
        [
            [
                _name(k),
                _percent(a["annual"]),
                f"{_percent(a['ci_low'])} to {_percent(a['ci_high'])}",
                _number(a["hac_t"]),
                _p(a["q_bh"]),
                _number(portfolios[k]["information_ratio"]),
                "n/a"
                if (b := portfolios[k]["break_even_bps"]) is None
                else "none"
                if b <= 0
                else f"{b:.0f} bps",
            ]
            for k in long_only
            for a in [portfolios[k]["active_return"]]
        ],
    )
    at = {(r["portfolio"], r["one_way_bps"]): r for r in result["sweep"]}
    shown = [k for k in tried if k.endswith(("|top_20", "|long_short"))]
    shown = [selected, *(k for k in shown if k != selected), "universe_equal_weight", "spy"]
    costs = _table(
        ["Portfolio, CAGR at one-way cost of", *(f"{b:g} bps" for b in levels)],
        [[_name(k), *(_percent(at[k, float(b)]["cagr"]) for b in levels)] for k in shown],
    )
    exposures = _table(
        [
            "Portfolio",
            "Alpha, a year (3 factors)",
            "t",
            "Market",
            "Size",
            "Value",
            "Alpha, a year (6 factors)",
            "t",
            "Momentum",
            "R², 6 factors",
        ],
        [
            [
                _name(k),
                _percent(a["alpha_annual"]),
                _number(a["alpha_t"]),
                *(_number(a["betas"][f]["beta"]) for f in ("mkt_rf", "smb", "hml")),
                _percent(b["alpha_annual"]),
                _number(b["alpha_t"]),
                _number(b["betas"]["mom"]["beta"]),
                _number(b["r_squared"]),
            ]
            for k in [*tried, "universe_equal_weight", "spy"]
            for a, b in [
                (
                    explained["portfolios"][k]["three_factor"],
                    explained["portfolios"][k]["five_factor_momentum"],
                )
            ]
        ],
    )
    neutrality = _table(
        [
            "Portfolio",
            "Average gross",
            "Average net",
            "Largest net",
            "Beta expected",
            "Beta realised",
            "Borrowing cost, share of capital",
        ],
        [
            [
                _name(k),
                _percent(r["average_gross_exposure"]),
                _percent(r["average_net_exposure"], 2),
                _percent(r["largest_absolute_net_exposure"]),
                _number(r["ex_ante_beta"]),
                _number(r["beta"]),
                _percent(r["borrowing_costs"] / settings["initial_capital"]),
            ]
            for k in long_short
            for r in [portfolios[k]]
        ],
    )
    optimised = _table(
        ["Portfolio", "Rebalances", "Solved", "Fallback, with reason"],
        [
            [
                _name(k),
                record["rebalances"],
                c.get("optimal", 0),
                ", ".join(f"{n} {why}" for why, n in c.items() if why != "optimal") or "none",
            ]
            for k in tried
            if k.endswith(("minimum_variance", "beta_neutral"))
            for c in [portfolios[k]["construction"]]
        ],
    )
    regimes = _table(
        ["Score", "IC, calm", "IC, turbulent", "p", "IC at 5, 10, 20 sessions", "p"],
        [
            [
                SIGNALS[k],
                _number(t["regimes"]["calm_ic"], 4),
                _number(t["regimes"]["turbulent_ic"], 4),
                _p(t["regimes"]["p"]),
                ", ".join(f"{v:.4f}" for v in t["horizons"]["mean_ic"].values()),
                _p(t["horizons"]["p"]),
            ]
            for k, t in h4["by_score"].items()
        ],
    )
    beats = "After correction for the number of portfolios, " + (
        f"{len(better)} of {len(tried)} beat it reliably: {'; '.join(_name(k) for k in better)}."
        if better
        else f"none of the {len(tried)} portfolios beats it reliably."
    )
    three, six = alphas["three_factor"], alphas["five_factor_momentum"]
    return f"""# Portfolio report

Generated by `latentalpha-backtest`. Research configuration `{record["config_sha256"][:16]}`, portfolio configuration `{record["portfolio_config_sha256"][:16]}`, commit `{record["git_commit"][:7]}`, data {record["dataset_version"]}. The design was fixed beforehand in the [research protocol](../../../docs/RESEARCH_PROTOCOL.md).

{WARNING}

**These are simulations on back-adjusted prices.** Trades are priced at the adjusted open, which stands in for a real fill. They are not historical orders. Costs and rates are assumptions, not broker quotations. Development period only: {record["window"][0]} to {record["window"][1]}, {record["rebalances"]} weekly rebalances. The holdout was not opened.

## Result

The rule fixed beforehand picks **{_name(selected)}**. At {primary:g} bps one way it returned {_percent(chosen["cagr"])} a year with a Sharpe ratio of {_number(chosen["sharpe"])}. Holding every eligible stock at equal weight returned {_percent(universe["cagr"])} with {_number(universe["sharpe"])}, and SPY {_percent(spy["cagr"])} with {_number(spy["sharpe"])}.

- **Against the universe:** {_percent(active["annual"])} a year, 95% interval {_percent(active["ci_low"])} to {_percent(active["ci_high"])}. {beats}
- **After known risk factors:** alpha is {_percent(three["alpha_annual"])} a year (t = {_number(three["alpha_t"])}) with three factors and {_percent(six["alpha_annual"])} (t = {_number(six["alpha_t"])}) once profitability, investment and momentum are added.
- **Overfitting:** the probability that the best Sharpe ratio of the {len(tried)} portfolios lands in the lower half out of sample is {_percent(luck["pbo_sharpe"]["probability"], 0)}; for return above the universe it is {_percent(luck["pbo_active_return"]["probability"], 0)}.

The universe itself holds only companies that survived to 2017, so it is a flattering benchmark in absolute terms and part of every portfolio's return.

## Long-only portfolios

At {primary:g} bps one way:

{_performance(record, [*long_only, "universe_equal_weight", "spy"])}

Turnover is half of all notional traded, as a multiple of equity per year. VaR and CVaR are daily, historical, at 95%; positive numbers are losses. Beta is against SPY.

### Compared with holding every eligible stock

{against}

Break-even is the one-way cost at which the average return above the universe reaches zero. "None" means there was no gain even without costs.

## Long-short portfolios: theoretical only

Long and short sides are {_percent(settings["long_exposure"], 0)} of equity each, so gross exposure is {_percent(settings["long_exposure"] + settings["short_exposure"], 0)}. Borrowing is charged at {_percent(settings["borrow_rate"], 2)} a year on every short. Whether shares could be borrowed, margin calls and recalls are not modelled, so these results are not attainable as shown.

{_performance(record, long_short)}

**Dollar neutral is not beta neutral.** Equal amounts long and short still leave market exposure if one side has higher betas:

{neutrality}

"Beta expected" uses the {settings["beta_days"]} sessions before each decision. Net exposure drifts between rebalances.

## Costs

{costs}

## Are returns explained by known factors?

{explained["window"][0]} to {explained["window"][1]}, daily, with Newey–West errors. The first date is when prices begin to include dividends.

{exposures}

- **Three factors:** {len(significant["three_factor"])} of {len(tried)} portfolios have an alpha that passes a 5% false discovery rate.
- **Six factors:** {len(significant["five_factor_momentum"])} of {len(tried)}.
- Alpha is the part of past returns these factors do not explain. Survivorship alone can create it. It is not evidence of lasting skill.

## Hypotheses

**H4, effects vary: {"supported" if h4["supported"] else "not supported"}** for the candidate, at {h4["level_per_test"]:.1%} per test.

{regimes}

Turbulent sessions have 63-session market volatility above the median of the training window. The 2008 crisis is in those training windows, so the threshold is high and few later sessions pass it.

**H5, costs and risk erode gains: {"supported" if h5["supported"] else "not supported"}**.

- Net minus gross return: {_percent(lost["difference"], 2)} a year (95% interval {_percent(lost["ci_low"], 2)} to {_percent(lost["ci_high"], 2)}). Costs always subtract, so this part passes almost by construction. The size is what matters.
- Alpha after costs, minus gross return above cash: {_percent(short["difference"])} a year ({_percent(short["ci_low"])} to {_percent(short["ci_high"])}). Risk exposure alone supports H5: {_yes(h5["supported_by_risk_exposure"])}.

## Allowing for the number of attempts

{_table(["Trials counted", "Sharpe ratio of return above universe", "Expected best from luck", "Probability of beating luck"], [[f"{d['trials']:,}", _number(d["sharpe_annual"]), _number(d["luck_threshold_annual"]), _percent(d["probability"], 0)] for d in luck["deflated_active_sharpe"]])}

The first row counts these portfolios only. The second adds every factor, model setting and expression tried earlier.

## Optimiser

{optimised}

## Method

- **Timing:** scores use data up to the close of the last session of each week. Trades happen at the next session's open, from the exchange calendar.
- **Missing open:** no trade in that stock; unused money stays in cash. {sum(p["stale_valuations"] for k, p in portfolios.items() if k in tried)} valuations across all portfolios used an earlier price.
- **Dividends and splits:** both are inside the adjusted price from 2011-03-11; before then, dividends are missing. None is booked separately.
- **Costs:** charged on the notional of every trade, and weights are set after paying them.
- **Cash** earns {_percent(settings["cash_rate"], 1)}. Negative cash would cost {_percent(settings["financing_rate"], 1)}.
- **Insolvent portfolios:** {", ".join(_name(k) for k in insolvent) or "none"}.
- **Runtime:** {record["performance"]["run_seconds"]:.0f} seconds and {record["performance"]["peak_rss_mb"] / 1024:.1f} GB of memory.
"""
