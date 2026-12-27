"""Explanations and monitoring, from precomputed files. Trains and computes nothing.

Like the main page, this must not import latentalpha, SHAP or LightGBM (ADR-006, ADR-058).
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PUBLIC = Path(__file__).resolve().parents[2] / "artifacts/public"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
GREY = "#8a8a8a"
MODELS = {
    "momentum_12_1": "12-1 month momentum (selected)",
    "ridge": "Ridge",
    "elastic_net": "Elastic Net",
    "lgbm_regressor_tuned": "LightGBM regression",
    "lgbm_ranker_tuned": "LightGBM ranking",
}
REGIMES = {
    "high_volatility": "High volatility",
    "bullish": "Bullish",
    "bearish": "Bearish",
    "sideways": "Sideways",
}


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(PUBLIC / f"{name}.parquet")


@st.cache_data
def record(name: str):
    return json.loads((PUBLIC / f"{name}.json").read_text(encoding="utf-8"))


def show(figure: go.Figure, title: str, unit: str, data: pd.DataFrame, key: str) -> None:
    figure.update_layout(
        title=title,
        yaxis_title=unit,
        hovermode="x unified" if figure.data and figure.data[0].type == "scatter" else "closest",
        legend={"orientation": "h", "y": -0.2},
        margin={"t": 50, "b": 40},
    )
    st.plotly_chart(figure, key=key)
    with st.expander("Show as table"):
        st.dataframe(data, hide_index=True)


def line(x, y, name: str, colour: str, dash: str | None = None) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, mode="lines", line={"color": colour, "width": 2, "dash": dash}
    )


st.set_page_config(page_title="latentAlpha monitoring", layout="wide")
monitoring = record("monitoring/monitoring")
explained = record("explainability/explainability")
st.title("Model explanations and monitoring")
st.warning(monitoring["warning"])
st.info(
    "Historical simulation, not live monitoring. The data end on "
    f"{monitoring['data_end']}. Warnings are reasons to look, not proof that a model failed."
)
skill, drift, market, reasons = st.tabs(["Skill over time", "Drift", "Market regimes", "Why"])

with skill:
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="skill_model")
    checks = table("monitoring/monthly_checks")
    own = checks[checks["model"] == model].drop(columns="model")
    figure = go.Figure(
        [
            line(own["session_date"], own["ic_63"], "Last 63 sessions", ORANGE),
            line(own["session_date"], own["ic_126"], "Last 126 sessions", BLUE),
        ]
    )
    alarm = own[own["deterioration_warning"]]
    figure.add_scatter(
        x=alarm["session_date"],
        y=alarm["ic_126"],
        name="Deterioration warning",
        mode="markers",
        marker={"symbol": "x", "size": 10, "color": RED},
    )
    figure.add_hline(y=0, line_color=GREY, line_width=1)
    show(figure, "Mean rank IC known at each month-end", "Mean rank IC", own, "skill")
    steady = next(r for r in monitoring["alarm_rates"] if r["true_ic"] == r["then"] == 0.04)
    st.caption(
        "Values from 2015 come from the holdout evaluation. The warning is unreliable: a steady "
        f"IC of 0.04 would trigger it in {steady['alarm_within_four_years']:.0%} of simulated "
        "four-year histories."
    )

    summary = table("monitoring/decay_summary")
    names = [*MODELS, *summary.loc[summary["family"] != "model", "name"].unique()]
    name = st.selectbox(
        "Model or factor", names, format_func=lambda n: MODELS.get(n, n), key="decay_name"
    )
    rolling = table("monitoring/rolling_ic")
    rolling = rolling[rolling["name"] == name]
    figure = go.Figure(
        [
            line(part["session_date"], part["ic_126"], f"{h}-session horizon", colour)
            for (h, part), colour in zip(
                rolling.groupby("horizon"), (BLUE, ORANGE, AQUA), strict=True
            )
        ]
    )
    figure.add_hline(y=0, line_color=GREY, line_width=1)
    show(
        figure,
        "Rolling 126-session IC by holding period",
        "Mean rank IC",
        summary[summary["name"] == name],
        "horizons",
    )

with drift:
    shifts = table("monitoring/feature_drift")
    feature = st.selectbox("Factor", sorted(shifts["feature"].unique()), key="drift_feature")
    own = shifts[shifts["feature"] == feature]
    figure = go.Figure(
        [
            line(own["session_date"], own["psi"], "PSI", BLUE),
            line(own["session_date"], own["usual_psi"], "Usual within training", ORANGE, "dash"),
        ]
    )
    show(figure, "Distance from the training data", "PSI", own, "drift")
    rule = (shifts["psi"] > monitoring["settings"]["drift"]["psi_warning"]).mean()
    st.caption(
        f"The common rule of thumb (PSI above 0.25) would flag {rule:.0%} of all comparisons. "
        f"Only {shifts['warning'].mean():.1%} also exceed what is usual inside the training data."
    )

with market:
    results = table("monitoring/regime_performance")
    names = [*MODELS, *results.loc[results["family"] != "model", "name"].unique()]
    name = st.selectbox(
        "Model or factor", names, format_func=lambda n: MODELS.get(n, n), key="regime_name"
    )
    own = results[results["name"] == name].set_index("regime").loc[list(REGIMES)].reset_index()
    figure = go.Figure(
        go.Bar(
            x=[
                f"{REGIMES[r]}<br>{n} sessions" + ("" if ok else ", too few")
                for r, n, ok in zip(own["regime"], own["sessions"], own["enough"], strict=True)
            ],
            y=own["mean_ic"],
            marker_color=[BLUE if ok else GREY for ok in own["enough"]],
            width=0.5,
        )
    )
    show(figure, "Mean rank IC in each market regime", "Mean rank IC", own, "regimes")
    check = monitoring["regime_test_check"]
    st.caption(
        f"{check['significant_after_correction']} of 60 factors differ between regimes after "
        f"correction, but shifted calendars match that in "
        f"{check['share_of_placebos_with_as_many']:.0%} of tries."
    )

with reasons:
    st.warning(explained["meaning"])
    left, right = st.columns(2)
    model = left.selectbox(
        "Model",
        [m for m in MODELS if m != "momentum_12_1"],
        index=2,
        format_func=MODELS.get,
        key="why",
    )
    importance = table("explainability/global_importance")
    year = right.selectbox("Year", sorted(importance["year"].unique(), reverse=True), key="year")
    own = importance[(importance["model"] == model) & (importance["year"] == year)]
    own = own.sort_values("share")
    figure = go.Figure(go.Bar(x=own["share"], y=own["feature"], orientation="h", marker_color=BLUE))
    figure.update_xaxes(tickformat=".0%")
    show(figure, "Share of all contributions", "", own, "importance")

    cases = [
        c
        for c in record("explainability/local_explanations")
        if c["model"] == model and c["year"] == year
    ]
    case = st.selectbox(
        "One prediction", cases, format_func=lambda c: c["case"].capitalize(), key="one"
    )
    parts = pd.DataFrame(case["contributions"]).iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=parts["contribution"],
            y=parts["feature"],
            orientation="h",
            marker_color=[BLUE if c > 0 else RED for c in parts["contribution"]],
        )
    )
    show(figure, "What raised (blue) and lowered (red) this score", "", parts, "case")
    st.caption(
        f"Base {case['base']:.4f} plus these parts gives the score {case['score']:.4f}. "
        "Value bands run from 1 (lowest) to 10 (highest)."
    )
