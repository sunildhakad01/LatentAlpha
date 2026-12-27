"""Research Overview."""

import pandas as pd
import streamlit as st
from terminal import charts, data, ui

RISK, HOLDOUT = "public/portfolio/risk_metrics.json", "public/holdout/holdout_results.json"
QUALITY, REGISTRY = "data_quality/research.json", "public/factors/factor_registry.json"
FOUND = "public/discovery/discovered_expressions.json"
HYPOTHESES = {
    "h1": "Single factors predict returns",
    "h2": "LightGBM adds value over simple models",
    "h3": "Evolved expressions help",
    "h4": "Effects vary by horizon or volatility",
    "h5": "Costs and risk erode gains",
}

ui.header(
    "Research Overview",
    "Can factors, machine learning or evolved formulas rank US stocks by next-week return? "
    "On this data, no reliable advantage was found.",
)

with ui.section():
    quality, registry = data.record(QUALITY), data.record(REGISTRY)
    found, holdout = data.record(FOUND), data.record(HOLDOUT)
    panel, universe = quality["panel"], quality["universe"]
    last = pd.Timestamp(panel["last_session"])
    verdict = holdout["periods"]["2016_2017"]["strategy"]["verdict"]
    ui.figures(
        {
            "Price history": (
                f"{panel['first_session'][:4]}–{panel['last_session'][:4]}",
                f"{panel['rows']:,} daily rows of {panel['securities']:,} securities. The data "
                f"end on {last:%d %B %Y} and are not updated.",
            ),
            "Universe": (
                f"{universe['members_max']} stocks",
                "The most traded eligible stocks, chosen again every 63 sessions. "
                f"{universe['distinct_securities']} different stocks from "
                f"{universe['first_effective'][:4]} to {universe['last_effective'][:4]}.",
            ),
            "Factors evaluated": (
                str(len(registry["factors"])),
                f"{sum(f['h1']['passes'] for f in registry['factors'])} passed the test.",
            ),
            "Symbolic candidates": (
                f"{found['counts']['attempted']:,}",
                f"{found['counts']['distinct']} of them were distinct formulas.",
            ),
            "Selected model": ("12-1 momentum", "The ten best stocks, chosen weekly."),
            "Holdout verdict": (
                verdict.capitalize(),
                "The rule for this verdict was fixed before the holdout was opened.",
            ),
        },
        columns=3,
    )
    ui.source(QUALITY, REGISTRY, FOUND, HOLDOUT)

with ui.section(
    "The selected strategy against its benchmarks",
    "Growth of $1 after costs of 10 bps per trade. SPY's daily curve may not be republished, so "
    "it appears in the table only.",
):
    names = {
        "momentum_12_1|top_10": "Selected strategy",
        "universe_equal_weight": "All eligible stocks",
    }
    places = st.columns(2)
    sources = [
        ("public/portfolio/equity_curves", {}, "2011–2014: chosen on these years"),
        ("public/holdout/holdout_curves", {"period": "2016_2017"}, "2016–2017: opened once"),
    ]
    for place, (file, extra, title) in zip(places, sources, strict=True):
        with place:
            st.markdown(f"**{title}**")
            curves = data.table(
                file, "portfolio", "session_date", "net_value",
                portfolio=list(names), order=("session_date",), **extra,
            )  # fmt: skip
            series = {
                label: (part["session_date"], part["net_value"])
                for n, label in names.items()
                for part in [curves[curves["portfolio"] == n]]
            }
            ui.chart(charts.lines(series, height=270, yformat="$.2f"), f"growth_{title[:4]}",
                     f"{file}.parquet")  # fmt: skip

    risk, holdout = data.record(RISK), data.record(HOLDOUT)
    rows = []
    for period, label in ui.PERIODS.items():
        books = risk["portfolios"] if period == "development" else (
            holdout["periods"][period]["portfolios"]
        )  # fmt: skip
        for name in (*names, "spy"):
            b = books[name]
            rows.append(
                {
                    "Period": label,
                    "Portfolio": names.get(name, "SPY"),
                    "Total return": ui.percent(b["cumulative_return"]),
                    "Return a year": ui.percent(b["cagr"]),
                    "Sharpe": ui.number(b["sharpe"]),
                    "Largest fall": ui.percent(b["max_drawdown"]),
                    "Beta to SPY": ui.number(b["beta"]),
                }
            )
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="benchmarks")
    st.caption("A yearly rate needs at least 252 sessions; 2015 has 251.")
    ui.source(RISK, HOLDOUT)

left, right = st.columns([3, 2], gap="large")
with left, ui.section("Conclusions"):
    st.dataframe(
        pd.DataFrame(
            [
                {"Hypothesis": f"{k.upper()}: {HYPOTHESES[k]}", "Conclusion": v["conclusion"]}
                for k, v in data.record(HOLDOUT)["hypotheses"].items()
            ]
        ),
        hide_index=True,
        key="conclusions",
    )
    ui.source(HOLDOUT)
with right, ui.section("Read with care"):
    st.markdown(
        "- **Survivors only.** Failed and acquired companies are missing. This flatters every "
        "return shown here by an unknown amount.\n"
        "- **Old data.** Nothing here describes today's market.\n"
        "- **One unofficial price source**, with dividends only from March 2011.\n"
        "- **Costs are assumptions.** Spreads, market impact and taxes are not modelled.\n"
        "- **The holdout is used up.** Testing a new idea needs new data."
    )
