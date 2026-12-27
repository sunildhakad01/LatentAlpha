"""Backtesting Studio: arithmetic on simulated portfolios, kept apart from the frozen test."""

import pandas as pd
import streamlit as st
from terminal import charts, compute, data, ui

GRID, ABOUT = "public/terminal/studio_returns", "public/terminal/terminal.json"
HOLDOUT = "public/holdout/holdout_results.json"
ALLOCATIONS = {
    "equal": "Equal weight",
    "inverse_volatility": "Inverse volatility",
    "minimum_variance": "Minimum variance",
}

GROWTH = {
    "Net of costs": charts.TEAL,
    "Before costs": charts.ORANGE,
    "All eligible stocks, net": charts.BLUE,
}

ui.header(
    "Backtesting Studio",
    "Combine a score, a number of stocks, a timetable and costs. Development years only.",
)

about = None
with ui.section():
    about = data.record(ABOUT)
if about is None:
    st.stop()
st.info(
    f"**Exploratory.** All {about['portfolios_simulated']} portfolios here were simulated on "
    "2011 to 2014. Picking the best one after looking would be overfitting. The frozen test is at "
    "the end of this page.",
    icon=":material/science:",
)

settings = about["settings"]
a, b, c, d = st.columns(4)
signal = a.selectbox(
    "Score", ["momentum_12_1", "ridge", "lgbm_regressor_tuned", "symbolic"],
    format_func=ui.MODELS.get, key="signal",
)  # fmt: skip
top_k = b.selectbox("Number of stocks", settings["top_k"], key="top_k")
frequency = c.segmented_control(
    "Trade", settings["frequencies"], default="weekly", format_func=str.capitalize, required=True,
    key="frequency",
)  # fmt: skip
offered = settings["allocations"] if top_k > 10 else ["equal"]
allocation = d.selectbox(
    "Weights", offered, format_func=ALLOCATIONS.get, key=f"allocation_{len(offered)}",
    help="With 10 stocks, the 10% limit for each one leaves only equal weights.",
)  # fmt: skip
first, last = (pd.Timestamp(x).date() for x in about["window"])
a, b = st.columns(2)
bps = a.slider(
    "Cost of each trade, bps", 0, int(compute.DEAR_BPS), 10, key="bps",
    help="One way, on the value traded. An assumption: the data hold no spreads.",
)  # fmt: skip
since, until = b.slider(
    "Period", first, last, (first, last), format="MMM YYYY", key="period",
    help="Starting later joins a portfolio that is already invested.",
)  # fmt: skip


def book(name: str, **keys) -> pd.DataFrame:
    found = data.table(
        GRID, "session_date", "gross_return", "traded_share", "traded_share_50bps", signal=name,
        between=("session_date", since, until), order=("session_date",), **keys,
    )  # fmt: skip
    parts = (found[c].to_numpy(float) for c in found.columns[1:])
    gross, traded, dear = parts
    found["gross"] = gross
    found["net"] = compute.net_returns(gross, traded, dear, bps)
    found["traded"] = traded
    return found


with ui.section():
    own = book(signal, frequency=frequency, top_k=top_k, allocation=allocation)
    base = book("universe_equal_weight")
    if len(own) < compute.MIN_RISK:
        raise data.NoData(
            f"The period holds {len(own)} sessions. Choose at least {compute.MIN_RISK}."
        )
    net, gross = own["net"].to_numpy(), own["gross"].to_numpy()
    market = base["net"].to_numpy()
    m, before, other = (
        compute.measures(net, market),
        compute.measures(gross, base["gross"].to_numpy()),
        compute.measures(market),
    )
    rate = "cagr" if m["cagr"] is not None else "cumulative_return"
    label = "Return a year" if rate == "cagr" else "Total return"
    turnover = own["traded"].sum() / 2 / len(own) * compute.YEAR
    ui.figures(
        {
            f"{label}, net": ui.percent(m[rate]),
            f"{label}, gross": ui.percent(before[rate]),
            "All eligible stocks": (
                ui.percent(other[rate]),
                f"{label}, net. Equal weights, traded weekly, at the same cost.",
            ),
            "Return ÷ risk, net": ui.number(m["return_per_risk"]),
            "Largest fall": ui.percent(m["max_drawdown"]),
            "Turnover a year": (f"{turnover:.1f}×", "Half of all value traded."),
        },
        columns=6,
    )

    dates = own["session_date"]
    st.markdown("**Growth of $1**")
    curves = {
        "Net of costs": (dates, (1 + own["net"]).cumprod()),
        "Before costs": (dates, (1 + own["gross"]).cumprod()),
        "All eligible stocks, net": (dates, (1 + base["net"]).cumprod()),
    }
    ui.chart(
        charts.lines(curves, GROWTH, height=340, yformat="$.2f"), "equity", f"{GRID}.parquet", ABOUT
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Distance below the last peak**")
        ui.chart(
            charts.area(dates, compute.drawdown(net), yformat=".0%", height=250), "falls",
            f"{GRID}.parquet",
        )  # fmt: skip
    with right:
        st.markdown("**Value traded each month**")
        monthly = own.groupby(dates.dt.to_period("M"))["traded"].sum() / 2
        ui.chart(
            charts.bars(
                monthly.index.to_timestamp(), monthly, yformat=".0%", height=250,
                y="Share of the portfolio",
            ),
            "turnover", f"{GRID}.parquet",
        )  # fmt: skip

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Risk and return**")
        rows = {
            "Total return": ("cumulative_return", ui.percent),
            "Return a year": ("cagr", ui.percent),
            "Volatility a year": ("annual_volatility", ui.percent),
            "Return ÷ risk": ("return_per_risk", ui.number),
            "Largest fall": ("max_drawdown", ui.percent),
            "Daily loss on 1 day in 20 (VaR 95%)": ("var_95", lambda v: ui.percent(v, 2)),
            "Average loss beyond that (CVaR 95%)": ("cvar_95", lambda v: ui.percent(v, 2)),
            "Information ratio": ("information_ratio", ui.number),
            "Beta to all eligible stocks": ("beta_to_universe", ui.number),
        }
        st.dataframe(
            pd.DataFrame(
                {
                    "Measure": list(rows),
                    "Net": [show(m[k]) for k, show in rows.values()],
                    "Gross": [show(before[k]) for k, show in rows.values()],
                    "All eligible stocks, net": [show(other[k]) for k, show in rows.values()],
                }
            ),
            hide_index=True, key="measures",
        )  # fmt: skip
        ui.risk_free_note()
    with right:
        st.markdown("**What other costs would do**")
        parts = [own[c].to_numpy(float) for c in own.columns[1:4]]
        steps = list(range(0, 51, 5))
        results = [compute.measures(compute.net_returns(*parts, s))[rate] for s in steps]
        figure = charts.lines(
            {label: (steps, results)}, x="Cost of each trade, bps", yformat=".0%", height=290
        )
        figure.add_vline(x=bps, line_color=charts.MUTED, line_dash="dot", line_width=1)
        ui.chart(figure, "costs", f"{GRID}.parquet")
    st.caption(
        "SPY's daily returns may not be republished, so it cannot be compared over a free choice "
        "of dates. Its results for the full periods are below and in Risk Intelligence. Costs are "
        "added by formula; against the full simulation, the yearly return is off by at most "
        f"{about['largest_cost_shortcut_error_a_year'] * 100:.2f} percentage points."
    )

with ui.section(
    "The frozen evaluation",
    "Fixed in advance: 12-1 month momentum, ten stocks, weekly, equal weights, 10 bps. The "
    "controls above do not affect it.",
):
    final = data.record(HOLDOUT)["periods"]["2016_2017"]
    books = final["portfolios"]
    ui.figures(
        {
            "Verdict": final["strategy"]["verdict"].capitalize(),
            "Strategy, a year": ui.percent(books["momentum_12_1|top_10"]["cagr"]),
            "All eligible stocks": ui.percent(books["universe_equal_weight"]["cagr"]),
            "SPY": ui.percent(books["spy"]["cagr"]),
        }
    )
    st.caption(f"{final['sessions'][0]} to {final['sessions'][1]}, after costs. Opened once.")
    ui.source(HOLDOUT)
