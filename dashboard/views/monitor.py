"""Alpha Monitor: a replay of monitoring on frozen data."""

import pandas as pd
import streamlit as st
from terminal import charts, data, ui

RECORD, CHECKS = "public/monitoring/monitoring.json", "public/monitoring/monthly_checks"
ROLLING, DECAY = "public/monitoring/rolling_ic", "public/monitoring/decay_summary"
DRIFT, SHAPES = "public/monitoring/feature_drift", "public/monitoring/feature_distributions"
REGIMES = "public/monitoring/regime_performance"
CALENDAR = "public/monitoring/market_regimes"
WATCHED = [
    "momentum_12_1", "ridge", "elastic_net", "lgbm_regressor_tuned", "lgbm_ranker_tuned",
]  # fmt: skip
NAMES = {
    "high_volatility": "High volatility", "bullish": "Bullish", "bearish": "Bearish",
    "sideways": "Sideways",
}  # fmt: skip

ui.header(
    "Alpha Monitor",
    "How monitoring would have looked, month by month, on the historical data.",
)
about = None
with ui.section():
    about = data.record(RECORD)
if about is None:
    st.stop()
st.info(
    f"**Historical monitoring, not live.** The data end on {about['data_end']}. A warning is a "
    "reason to look, not proof that a model failed.",
    icon=":material/history:",
)

with ui.section("Warnings"):
    model = st.selectbox("Model", WATCHED, format_func=ui.MODELS.get, key="watched")
    checks = data.table(
        CHECKS, "session_date", "period", "ic_63", "ic_126", "deterioration_warning",
        "drift_warning", "freshness_warning", "drifted_share", "retraining_reasons", model=model,
        order=("session_date",),
    )  # fmt: skip
    judged = checks.dropna(subset=["ic_126"])
    drifted = checks.dropna(subset=["drifted_share"])
    ui.figures(
        {
            "Skill deteriorating": (
                f"{int(judged['deterioration_warning'].sum())} of {len(judged)} months",
                "63- and 126-session IC both below zero at three month-ends in a row.",
            ),
            "Inputs shifted": (
                f"{int(drifted['drift_warning'].sum())} of {len(drifted)} months",
                "A quarter of the inputs flagged at two month-ends in a row. Checked to 2014.",
            ),
            "Data out of date": (
                f"{int(checks['freshness_warning'].sum())} of {len(checks)} months",
                "In the replay the data are always current. Today they are years old.",
            ),
        }
    )
    dates = checks["session_date"]
    figure = charts.lines(
        {"Last 126 sessions": (dates, checks["ic_126"]), "Last 63 sessions": (dates, checks["ic_63"])},
        zero=True, y="Mean rank IC", height=330,
    )  # fmt: skip
    alarms = checks[checks["deterioration_warning"]]
    figure.add_scatter(
        x=alarms["session_date"], y=alarms["ic_126"], mode="markers", name="Warning",
        marker={"symbol": "x", "size": 9, "color": charts.ORANGE},
    )  # fmt: skip
    ui.chart(figure, "warnings", f"{CHECKS}.parquet", table=checks)
    steady = next(r for r in about["alarm_rates"] if r["true_ic"] == r["then"] == 0.04)
    st.caption(
        "Values from 2015 come from the holdout evaluation. The warning is unreliable: in "
        f"simulations it also fires in {steady['alarm_within_four_years']:.0%} of four-year "
        "periods in which a good signal (IC 0.04) never changes."
    )


def names() -> list[str]:
    rows = data.table(DECAY, "name", "family", distinct=True, order=("name",))
    return [*WATCHED, *rows.loc[rows["family"] != "model", "name"]]


with ui.section("Rolling effectiveness and alpha degradation"):
    rows = data.table(
        DECAY, "name", "family", "horizon", "mean_ic", "trend_first_half", "trend_second_half",
        "trend_t", "trend_p", "trend_q", "sign_changes_126", "turnover",
    )  # fmt: skip
    name = st.selectbox(
        "Model or factor", names(), format_func=lambda n: ui.MODELS.get(n, n), key="degraded"
    )
    rolling = data.table(
        ROLLING, "session_date", "horizon", "ic_126", name=name, order=("session_date",)
    )
    left, right = st.columns([3, 2], gap="large")
    with left:
        series = {
            f"{h} sessions": (part["session_date"], part["ic_126"])
            for h, part in rolling.groupby("horizon")
        }
        ui.chart(charts.lines(series, zero=True, y="IC, last 126 sessions"), "horizons",
                 f"{ROLLING}.parquet")  # fmt: skip
    with right:
        own = rows[rows["name"] == name]
        st.dataframe(
            pd.DataFrame(
                {
                    "Holding period": [f"{h} sessions" for h in own["horizon"]],
                    "First half": own["trend_first_half"].map(lambda v: ui.number(v, 4)),
                    "Second half": own["trend_second_half"].map(lambda v: ui.number(v, 4)),
                    "Trend p": own["trend_p"].map(ui.chance),
                    "Corrected p": own["trend_q"].map(ui.chance),
                }
            ),
            hide_index=True, key="halves",
        )  # fmt: skip
        factors = rows[rows["family"] != "model"]
        st.caption(
            f"Mean IC in each half of the years. Across {factors['name'].nunique()} factors and three holding periods, "
            f"{int((factors['trend_q'] < 0.05).sum())} trends are significant after correction. "
            "Models are not corrected, as they are few."
        )
        ui.source(f"{DECAY}.parquet")

with ui.section("Distribution shift", "The last 63 sessions against the training data."):
    features = data.table(DRIFT, "feature", distinct=True, order=("feature",))["feature"].tolist()
    feature = st.selectbox(
        "Factor", features, index=features.index("rvol_20") if "rvol_20" in features else 0,
        key="shifted",
    )  # fmt: skip
    left, right = st.columns(2, gap="large")
    with left:
        measure = st.segmented_control(
            "Distance", ["psi", "wasserstein"], default="psi", required=True, key="distance",
            format_func={"psi": "PSI", "wasserstein": "Wasserstein"}.get,
        )  # fmt: skip
        drift = data.table(
            DRIFT, "session_date", "psi", "usual_psi", "wasserstein", "usual_wasserstein",
            "missing_share", "warning", feature=feature, order=("session_date",),
        )  # fmt: skip
        series = {
            "Distance": (drift["session_date"], drift[measure]),
            "Usual within training": (drift["session_date"], drift[f"usual_{measure}"]),
        }
        figure = charts.lines(series)
        figure.data[1].line.dash = "dash"
        ui.chart(figure, "drift", f"{DRIFT}.parquet", table=drift)
    with right:
        st.markdown("**Spread of the raw values, 5th to 95th percentile**")
        shape = data.table(
            SHAPES, "session_date", "p05", "p50", "p95", feature=feature, order=("session_date",)
        )
        x = shape["session_date"]
        series = {"95th": (x, shape["p95"]), "Median": (x, shape["p50"]), "5th": (x, shape["p05"])}
        colours = {"95th": charts.BLUE, "Median": charts.TEAL, "5th": charts.ORANGE}
        ui.chart(charts.lines(series, colours, height=345), "shape", f"{SHAPES}.parquet")
    flags = data.table(DRIFT, "psi", "warning")
    limit = about["settings"]["drift"]["psi_warning"]
    st.caption(
        f"The common rule of thumb, PSI above {limit}, would flag "
        f"{(flags['psi'] > limit).mean():.0%} of all comparisons. Only "
        f"{flags['warning'].mean():.1%} also exceed what is usual inside the training data."
    )

with ui.section(
    "Market regimes",
    "Each session is labelled after its close, from SPY prices up to that day.",
):
    subject = st.selectbox(
        "Model or factor", names(), format_func=lambda n: ui.MODELS.get(n, n), key="regime_name"
    )
    left, right = st.columns(2, gap="large")
    with left:
        found = data.table(
            REGIMES, "regime", "mean_ic", "t", "sessions", "episodes", "enough", "equal_p",
            "equal_q", name=subject,
        ).set_index("regime").loc[list(NAMES)].reset_index()  # fmt: skip
        labels = [
            f"{NAMES[r]}<br>{n} sessions" + ("" if ok else ", too few")
            for r, n, ok in zip(found["regime"], found["sessions"], found["enough"], strict=True)
        ]
        colours = [charts.TEAL if ok else charts.QUIET for ok in found["enough"]]
        ui.chart(
            charts.bars(labels, found["mean_ic"], colours, zero=True, y="Mean rank IC"),
            "regimes", f"{REGIMES}.parquet", table=found,
        )  # fmt: skip
    with right:
        calendar = data.table(CALENDAR, "session_date", "regime")
        calendar = calendar[calendar["regime"].isin(list(NAMES))]
        share = pd.crosstab(calendar["session_date"].dt.year, calendar["regime"], normalize="index")
        palette = dict(
            zip(NAMES, (charts.ORANGE, charts.TEAL, charts.PINK, charts.BLUE), strict=True)
        )
        figure = charts.go.Figure(
            [
                charts.go.Bar(
                    x=share.index, y=share[k], name=NAMES[k], marker_color=palette[k],
                    marker_line={"color": "#0B1220", "width": 1.5},
                )
                for k in NAMES if k in share
            ]
        )  # fmt: skip
        figure.update_layout(barmode="stack")
        charts.style(figure, yformat=".0%", y="Share of sessions")
        ui.chart(figure, "calendar", f"{CALENDAR}.parquet")
    test = about["regime_test_check"]
    st.caption(
        f"{test['significant_after_correction']} of 60 factors differ between regimes after "
        f"correction. Calendars shifted at random match that in "
        f"{test['share_of_placebos_with_as_many']:.0%} of tries, so this is suggestive at most."
    )

with ui.section("Could another model take over?", "The promotion rule, applied to 2016 to 2017."):
    WORDS = {
        "data_not_used_before": "new data", "enough_sessions": "enough sessions",
        "better_than_selected_model": "better than momentum", "own_ic_above_zero": "own skill",
        "tests_passed": "tests passed", "owner_approved": "owner's approval",
    }  # fmt: skip
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Challenger": ui.MODELS[c["challenger"]],
                    "IC gain over momentum": ui.number(c["ic_difference"], 4),
                    "97.5% interval": f"{c['ci_low']:.3f} to {c['ci_high']:.3f}",
                    "Missing": ", ".join(WORDS[k] for k, v in c["conditions"].items() if not v),
                    "May be promoted": "yes" if c["may_be_promoted"] else "no",
                }
                for c in about["promotion"]
            ]
        ),
        hide_index=True, key="promotion",
    )  # fmt: skip
    ui.source(RECORD)
