"""Risk Intelligence."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from terminal import charts, compute, data, ui

RISK, HOLDOUT = "public/portfolio/risk_metrics.json", "public/holdout/holdout_results.json"
ATTRIBUTION = "public/portfolio/factor_attribution.json"
LOADINGS = {
    "mkt_rf": "Market", "smb": "Small size", "hml": "Value", "rmw": "Profitability",
    "cma": "Low investment", "mom": "Momentum",
}  # fmt: skip
UNIVERSE = "universe_equal_weight"

ui.header("Risk Intelligence", "The published portfolios, after costs of 10 bps per trade.")

a, b = st.columns(2)
period = a.selectbox("Period", list(ui.PERIODS), format_func=ui.PERIODS.get, key="risk_period")
names = [
    f"{s}|{c}"
    for s in ("momentum_12_1", "ridge", "lgbm_regressor_tuned", "symbolic")
    for c in ui.CONSTRUCTIONS
]
name = b.selectbox("Portfolio", [*names, UNIVERSE], format_func=ui.portfolio, key="risk_portfolio")
if "long_short" in name:
    st.caption(
        "Theoretical: whether these stocks could be borrowed is unknown, and margin is not "
        "modelled."
    )
development = period == "development"

FILE = RISK if development else HOLDOUT
CURVES = "public/portfolio/equity_curves" if development else "public/holdout/holdout_curves"
extra = {} if development else {"period": period}


def published() -> dict:
    found = data.record(FILE)
    return (found if development else found["periods"][period])["portfolios"]


def daily_returns(portfolio: str) -> pd.DataFrame:
    return data.table(
        CURVES, "session_date", "net_return", portfolio=portfolio, order=("session_date",),
        **extra,
    )  # fmt: skip


with ui.section():
    books = published()
    own, everyone, spy = books[name], books[UNIVERSE], books["spy"]
    rows = {
        "Return a year": ("cagr", ui.percent),
        "Volatility a year": ("annual_volatility", ui.percent),
        "Sharpe": ("sharpe", ui.number),
        "Largest fall": ("max_drawdown", ui.percent),
        "Beta to SPY": ("beta", ui.number),
        "VaR 95%, daily": ("var_95", lambda v: ui.percent(v, 2)),
        "CVaR 95%, daily": ("cvar_95", lambda v: ui.percent(v, 2)),
        "Turnover a year": ("annual_turnover", lambda v: f"{v:.1f}×"),
    }
    st.dataframe(
        pd.DataFrame(
            [
                {"Portfolio": label} | {k: show(x[key]) for k, (key, show) in rows.items()}
                for label, x in ((ui.portfolio(name), own), *(
                    () if name == UNIVERSE else ((ui.portfolio(UNIVERSE), everyone),)
                ), ("SPY", spy))
            ]
        ),
        hide_index=True, key="risk_measures",
    )  # fmt: skip
    ui.source(FILE)

with ui.section("Volatility and drawdown"):
    found = {n: daily_returns(n) for n in (name, UNIVERSE)}
    returns = {n: f["net_return"].to_numpy(float) for n, f in found.items()}
    dates = found[name]["session_date"]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Volatility over the last 63 sessions, a year**")
        labels = {name: "This portfolio", UNIVERSE: "All eligible stocks"}
        series = {labels[n]: (dates, compute.rolling_volatility(r, 63)) for n, r in returns.items()}
        ui.chart(charts.lines(series, yformat=".0%"), "volatility", f"{CURVES}.parquet")
    with right:
        st.markdown("**Distance below the last peak**")
        ui.chart(
            charts.area(dates, compute.drawdown(returns[name]), yformat=".0%"), "underwater",
            f"{CURVES}.parquet",
        )  # fmt: skip
    falls = compute.fall_periods([d.date() for d in dates], returns[name])
    if falls.empty:
        st.info("This portfolio never fell below an earlier peak.")
    else:
        longest = falls["Sessions"].max()
        st.markdown(f"**The five deepest falls.** The longest of them lasted {longest} sessions.")
        falls["Recovered"] = [
            "not by the end" if pd.isna(x) else str(x) for x in falls["Recovered"]
        ]
        falls["Depth"] = falls["Depth"].map(ui.percent)
        st.dataframe(falls, hide_index=True, key="falls_table")

left, right = st.columns(2, gap="large")
with left, ui.section("Tail risk", "Daily returns and the 5% worst days."):
    values, own = daily_returns(name)["net_return"].to_numpy(float), published()[name]
    figure = go.Figure(
        go.Histogram(x=values, nbinsx=70, marker_color=charts.BLUE, name="Sessions",
                     hovertemplate="%{x}: %{y} sessions<extra></extra>")
    )  # fmt: skip
    charts.style(figure, xformat=".1%", y="Sessions", legend=False)
    figure.update_layout(bargap=0.05)
    for key, text, place in (("var_95", "VaR", "top right"), ("cvar_95", "CVaR", "top left")):
        if own[key] is not None:
            figure.add_vline(
                x=-own[key], line_color=charts.ORANGE, line_width=1.5, annotation_text=text,
                line_dash="solid" if text == "VaR" else "dot", annotation_position=place,
                annotation_font_color=charts.TEXT,
            )  # fmt: skip
    ui.chart(figure, "tail", f"{CURVES}.parquet", FILE)
    st.caption(f"Worst session: {ui.percent(float(np.min(values)))}.")
with right, ui.section("Beta to SPY", "Over the last 126 sessions, at each month-end."):
    if not development:
        raise data.NoData("Rolling beta was computed for 2011 to 2014 only.")
    BETA = "public/terminal/rolling_beta"
    beta = data.table(BETA, "session_date", "beta", portfolio=name, order=("session_date",))
    figure = charts.lines({"Beta": (beta["session_date"], beta["beta"])}, yformat=".1f")
    whole = published()[name]["beta"]
    figure.add_hline(
        y=whole, line_color=charts.MUTED, line_dash="dot", line_width=1,
        annotation_text=f"whole period {whole:.2f}", annotation_font_color=charts.TEXT,
    )  # fmt: skip
    ui.chart(figure, "beta", f"{BETA}.parquet", RISK)

with ui.section("Concentration", "After each weekly trade."):
    if not development:
        raise data.NoData("Concentration was computed for 2011 to 2014 only.")
    HELD = "public/terminal/concentration"
    held = data.table(
        HELD, "execution_date", "names", "largest_weight", "five_largest", "effective_names",
        portfolio=name, order=("execution_date",),
    )  # fmt: skip
    day = held["execution_date"]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Weight of the largest positions**")
        series = {
            "Five largest": (day, held["five_largest"]),
            "Largest": (day, held["largest_weight"]),
        }
        ui.chart(charts.lines(series, yformat=".0%"), "largest", f"{HELD}.parquet")
    with right:
        st.markdown("**Number of stocks**")
        series = {
            "Held": (day, held["names"]),
            "Effective number": (day, held["effective_names"]),
        }
        figure = charts.lines(series)
        figure.update_yaxes(rangemode="tozero")
        ui.chart(figure, "names", f"{HELD}.parquet")
    st.caption(
        "The effective number is how many equal positions would be equally spread out. Long-short "
        "weights count by size."
    )

left, right = st.columns(2, gap="large")
with left, ui.section("Fama–French exposures"):
    kind = st.segmented_control(
        "Model", ["five_factor_momentum", "three_factor"], default="five_factor_momentum",
        required=True, key="ff",
        format_func={
            "five_factor_momentum": "Five factors and momentum", "three_factor": "Three factors"
        }.get,
    )  # fmt: skip
    where = ATTRIBUTION if development else HOLDOUT
    fits = data.record(where)
    fits = fits["portfolios"] if development else fits["periods"][period]["attribution"]
    fit = fits[name][kind]
    betas = pd.DataFrame(
        [
            {"Factor": LOADINGS[k], "Loading": v["beta"], "t": v["t"]}
            for k, v in fit["betas"].items()
        ]
    ).iloc[::-1]
    colours = [charts.TEAL if abs(t) > 2 else charts.QUIET for t in betas["t"]]
    ui.chart(
        charts.bars(
            betas["Factor"], betas["Loading"], colours, horizontal=True, zero=True,
            text=[f"{v:.2f}" for v in betas["Loading"]],
        ),
        "loadings", where, table=betas,
    )  # fmt: skip
    st.caption(
        f"Teal: |t| above 2. The factors explain {ui.percent(fit['r_squared'], 0)} of the variation. "
        f"Alpha {ui.percent(fit['alpha_annual'])} a year, t = {ui.number(fit['alpha_t'])}: "
        + ("not " if abs(fit["alpha_t"]) < 2 else "")
        + "distinguishable from zero by itself. It is measured in-sample and is no forecast."
    )
with right, ui.section("Cost sensitivity"):
    if development:
        where = "public/portfolio/cost_sensitivity.parquet"
        costs = data.table(
            "public/portfolio/cost_sensitivity", "one_way_bps", "cagr", "sharpe", portfolio=name,
            order=("one_way_bps",),
        )  # fmt: skip
    else:
        where = HOLDOUT
        costs = pd.DataFrame(data.record(HOLDOUT)["periods"][period]["cost_sensitivity"])
        costs = costs[costs["portfolio"] == name]
        if costs.empty:
            raise data.NoData(
                "In the holdout, other costs were tried for the frozen strategy only."
            )
    measure = "cagr" if costs["cagr"].notna().all() else "sharpe"
    title = "Return a year" if measure == "cagr" else "Sharpe"
    figure = charts.lines(
        {title: (costs["one_way_bps"], costs[measure].astype(float))}, x="Cost of each trade, bps",
        y=title, yformat=".0%" if measure == "cagr" else ".2f",
    )  # fmt: skip
    figure.update_traces(mode="lines+markers", marker={"size": 8})
    ui.chart(figure, "sensitivity", where, table=costs)
    even = published()[name].get("break_even_bps")
    if even is not None:
        st.caption(
            f"Costs of {even:.0f} bps would remove the whole lead over all eligible stocks."
            if even > 0
            else "This portfolio trailed all eligible stocks even without costs."
        )
