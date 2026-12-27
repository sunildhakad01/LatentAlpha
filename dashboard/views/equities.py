"""Equity Intelligence. Stock-level views need files that are never published."""

from datetime import timedelta

import pandas as pd
import streamlit as st
from terminal import charts, data, ui

EXPLAINED = "public/explainability/local_explanations.json"
EXPLAINABLE = ["lgbm_regressor_tuned", "ridge", "elastic_net", "lgbm_ranker_tuned"]
PROBLEMS = {
    "absent": "Stock names, prices and rankings are not on this server. The price source does not "
    "clearly allow them to be republished. Anyone who rebuilds the project from the original data "
    "sees them here.",
    "outdated": "The stock-level files on this computer belong to another research version. "
    "Run `uv run latentalpha-terminal` to rebuild them.",
    "damaged": "The stock-level files on this computer cannot be read. "
    "Run `uv run latentalpha-terminal` to rebuild them.",
}

ui.header(
    "Equity Intelligence",
    "What each model would have ranked highest on a past date, and why.",
)
st.warning(
    "Historical research output from 2011 to 2014. These are not buy or sell signals, and a "
    "score is not an expected return.",
    icon=":material/history:",
)


def contributions(parts: pd.DataFrame, key: str, *sources: str) -> None:
    parts = parts[parts["contribution"] != 0].iloc[::-1]
    if parts.empty:
        raise data.NoData("No input changed this score.")
    colours = [charts.TEAL if c > 0 else charts.ORANGE for c in parts["contribution"]]
    figure = charts.bars(
        parts["feature"], parts["contribution"], colours, horizontal=True, zero=True,
        height=90 + 24 * len(parts),
    )  # fmt: skip
    ui.chart(figure, key, *sources, table=parts)


def anonymous() -> None:
    """The public view: real predictions without the stock or the date."""
    with ui.section(
        "Example predictions",
        "Real predictions, chosen by a fixed rule, with the stock and date removed.",
    ):
        cases = data.record(EXPLAINED)
        a, b, c = st.columns(3)
        model = a.selectbox("Model", EXPLAINABLE, format_func=ui.MODELS.get, key="case_model")
        years = sorted({x["year"] for x in cases if x["model"] == model}, reverse=True)
        year = b.selectbox("Year", years, key="case_year")
        own = {x["case"]: x for x in cases if x["model"] == model and x["year"] == year}
        case = own[c.selectbox("Position", list(own), format_func=str.capitalize, key="case")]
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown("**What raised (teal) and lowered (orange) the score**")
            contributions(pd.DataFrame(case["contributions"]), "case_parts", EXPLAINED)
        with right:
            ui.figures(
                {
                    "Score": ui.number(case["score"], 4),
                    "Base": (ui.number(case["base"], 4), "The model's average output."),
                    "Stocks ranked": str(case["stocks_ranked"]),
                },
                columns=1,
            )
        st.caption(
            "Value bands run from 1, among the lowest of the day, to 10. Contributions show how "
            "the model used its inputs, not what causes returns."
        )


def stock_level() -> None:
    def read(name: str, *columns: str, **options) -> pd.DataFrame:
        return data.table(name, *columns, stock_level=True, **options)

    dates = read("decisions", "decision_date", distinct=True, order=("decision_date",))
    days = [d.date() for d in dates["decision_date"]]
    a, b, c = st.columns([2, 2, 2])
    day = a.selectbox(
        "Decision date",
        days[::-1],
        index=min(4, len(days) - 1),
        format_func=lambda d: f"{d:%d %b %Y}",
        key="date",
    )
    models = [ui.SELECTED, *EXPLAINABLE]
    model = b.selectbox("Model", models, format_func=ui.MODELS.get, key="stock_model")
    horizon = c.segmented_control(
        "Later return, sessions", [5, 10, 20], default=5, required=True, key="stock_horizon",
        help="All models were trained on 5 sessions. This setting changes only the outcome shown.",
    )  # fmt: skip
    outcome = f"return_{horizon}"
    ranking = shown = None
    with ui.section("Ranking"):
        ranking = read(
            "decisions", "rank", "symbol", "score", outcome, decision_date=day, model=model,
            order=("rank",),
        )  # fmt: skip
        wanted = st.text_input("Search by ticker", placeholder="For example AAPL", key="find")
        shown = ranking
        if wanted.strip():
            shown = ranking[ranking["symbol"].str.contains(wanted.strip(), case=False, regex=False)]
        if shown.empty:
            st.info(f"No ticker containing “{wanted}” was in the universe on this date.")
        else:
            st.dataframe(
                shown, hide_index=True, height=min(38 + 35 * len(shown), 320), key="ranking",
                column_config={
                    "rank": "Rank",
                    "symbol": "Ticker (2017)",
                    "score": st.column_config.NumberColumn("Score", format="%.4f"),
                    outcome: st.column_config.NumberColumn(
                        f"Return in the next {horizon} sessions", format="percent",
                        help="Known only afterwards. Empty if a price was missing.",
                    ),
                },
            )  # fmt: skip
        known = ranking.dropna(subset=[outcome])
        if len(known) >= 20:
            top = known.head(20)[outcome].mean()
            ic = known["score"].corr(known[outcome], method="spearman")
            ui.figures(
                {
                    "Stocks ranked": str(len(ranking)),
                    "IC on this date": (
                        ui.number(ic, 3),
                        "One day says almost nothing. See Model Intelligence for averages.",
                    ),
                    "Top 20, average return": ui.percent(top, 2),
                    "All ranked, average return": ui.percent(known[outcome].mean(), 2),
                }
            )
        else:
            st.info("Too few later returns are known for this date and holding period.")

    if shown is None:
        return
    choices = shown["symbol"].tolist() or ranking["symbol"].tolist()
    symbol = st.selectbox("Stock", choices, key="stock")
    left, right = st.columns(2, gap="large")
    with left, ui.section("Price", "Adjusted close, rebuilt from the vendor's file."):
        prices = read(
            "prices", "session_date", "close", symbol=symbol, order=("session_date",),
            between=("session_date", day - timedelta(days=370), day + timedelta(days=45)),
        )  # fmt: skip
        dates, close = prices["session_date"], prices["close"]
        before = dates <= pd.Timestamp(day)
        series = {
            "Known on the date": (dates[before], close[before]),
            "Afterwards": (dates[~before], close[~before]),
        }
        colours = {"Known on the date": charts.TEAL, "Afterwards": charts.MUTED}
        ui.chart(charts.lines(series, colours, yformat="$,.2f", height=340), "price")
        st.caption("Local file prices.parquet. Adjusted prices are not the prices once paid.")
    with right, ui.section("Why this score?"):
        if model == ui.SELECTED:
            row = ranking[ranking["symbol"] == symbol].iloc[0]
            st.markdown(
                f"The score is the stock's own return from 252 to 21 sessions earlier: "
                f"**{row['score']:.1%}**. Nothing is learned, so there is nothing else to explain."
            )
        else:
            parts = read(
                "contributions", "feature", "percentile", "contribution", "base", symbol=symbol,
                model=model, decision_date=day,
            )  # fmt: skip
            parts = parts.reindex(
                parts["contribution"].abs().sort_values(ascending=False, kind="stable").index
            )
            base = parts["base"].iloc[0]
            total = base + parts["contribution"].sum()
            st.caption(f"Base {base:.4f} plus the parts gives the score {total:.4f}.")
            contributions(parts.drop(columns="base"), "stock_parts")
            st.caption(
                "Local file contributions.parquet. Percentile: the input's rank on that date. "
                "Contributions show how the model used its inputs, not what causes returns."
            )


problem = None
with ui.section():
    problem = data.stock_level_problem()
if problem:
    st.info(PROBLEMS[problem], icon=":material/lock:")
    anonymous()
else:
    with ui.section():
        stock_level()
