"""Factor Laboratory."""

import pandas as pd
import streamlit as st
from terminal import charts, data, ui

REGISTRY = "public/factors/factor_registry.json"
SAMPLES = {
    "development": "All, 2006–2015",
    "test_windows": "Test windows only",
    "before_dividends": "Before March 2011",
    "with_dividends": "From March 2011",
}

ui.header("Factor Laboratory", "60 hand-written factors, tested one by one on 2006 to 2015.")

registry = {}
with ui.section():
    registry = {f["id"]: f for f in data.record(REGISTRY)["factors"]}
if not registry:
    st.stop()

a, b, c = st.columns([2, 3, 2])
family = a.selectbox("Family", ["All", *ui.FAMILIES], format_func=lambda f: ui.FAMILIES.get(f, f))
options = [i for i, f in registry.items() if family in ("All", f["family"])]
start = options.index("mom_252_21") if "mom_252_21" in options else 0
name = b.selectbox("Factor", options, index=start, key="factor")
horizon = c.segmented_control(
    "Holding period, sessions", [5, 10, 20], default=5, required=True, key="horizon"
)
factor = registry[name]

with ui.section():
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Definition**")
        st.code(factor["definition"], language=None, wrap_lines=True)
        st.markdown(f"**Why it might work.** {factor['economic_rationale']}.")
        st.caption(data.record(REGISTRY)["notation"])
    signs = {1: "positive", -1: "negative", 0: "none stated"}
    with right:
        st.dataframe(
            pd.DataFrame(
                {
                    "Property": [
                        "Family", "Sessions needed", "Expected sign", "Observed sign",
                        "Used by the models", "Passes the H1 test",
                    ],
                    "Value": [
                        ui.FAMILIES[factor["family"]],
                        str(factor["lookback_sessions"]),
                        signs[factor["expected_sign"]],
                        signs[factor["observed_sign"]],
                        "yes" if factor["selected"] else f"no: {factor['selection_reason']}",
                        "yes"
                        if factor["h1"]["passes"]
                        else f"no: meets {factor['h1']['conditions_met']} of 3 conditions",
                    ],
                }
            ),
            hide_index=True,
            key="properties",
        )  # fmt: skip
    ui.source(REGISTRY)

STATISTICS = "public/factors/factor_statistics"
with ui.section(
    "Significance and uncertainty",
    "The information coefficient (IC) is the daily rank correlation between a factor and later "
    "returns. Zero means no skill.",
):
    found = data.table(
        STATISTICS, "sample", "sessions", "mean_ic", "ci_low", "ci_high", "hac_t", "p_value",
        "q_bh", "top_minus_bottom", "turnover", factor_id=name, horizon=horizon,
    ).set_index("sample")  # fmt: skip
    main = found.loc["development"]
    ui.figures(
        {
            "Mean IC": ui.number(main["mean_ic"], 4),
            "95% interval": f"{main['ci_low']:.3f} to {main['ci_high']:.3f}",
            "t-statistic": (ui.number(main["hac_t"]), "Allows for overlapping returns."),
            "Corrected p": (
                ui.chance(main["q_bh"]),
                "False discovery rate across all 60 factors at this holding period.",
            ),
            "Weekly turnover": (
                ui.percent(main["turnover"], 0),
                "Share of the top and bottom fifth replaced in a week.",
            ),
        }
    )
    shown = found.loc[list(SAMPLES)].reset_index()
    shown["sample"] = shown["sample"].map(SAMPLES)
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**By sample**")
        ui.chart(
            charts.intervals(shown, "sample", "mean_ic", "ci_low", "ci_high", height=300),
            "samples", f"{STATISTICS}.parquet", table=shown,
        )  # fmt: skip
    with right:
        group = factor["family"]
        st.markdown(f"**Against the other {ui.FAMILIES[group].lower()} factors**")
        peers = data.table(
            STATISTICS, "factor_id", "mean_ic", "ci_low", "ci_high", "hac_t", "q_bh",
            family=group, horizon=horizon, sample="development", order=("mean_ic",),
        )  # fmt: skip
        ui.chart(
            charts.intervals(peers, "factor_id", "mean_ic", "ci_low", "ci_high", marked=[name]),
            "peers", f"{STATISTICS}.parquet", table=peers,
        )  # fmt: skip

left, right = st.columns(2, gap="large")
with left, ui.section("Rolling rank IC", "Each value uses only results known on that date."):
    ROLLING = "public/monitoring/rolling_ic"
    rolling = data.table(
        ROLLING, "session_date", "ic_63", "ic_126", name=name, horizon=horizon,
        order=("session_date",),
    )  # fmt: skip
    series = {
        "Last 126 sessions": (rolling["session_date"], rolling["ic_126"]),
        "Last 63 sessions": (rolling["session_date"], rolling["ic_63"]),
    }
    ui.chart(
        charts.lines(series, zero=True, y="Mean rank IC"), "rolling", f"{ROLLING}.parquet",
        table=rolling,
    )  # fmt: skip
with right, ui.section("Quantile returns", "Stocks sorted into fifths by the factor each day."):
    QUANTILES = "public/factors/factor_quantiles"
    fifths = data.table(
        QUANTILES, "quantile", "mean_benchmark_relative_return", factor_id=name,
        horizon=horizon, sample="development", order=("quantile",),
    )  # fmt: skip
    value = fifths["mean_benchmark_relative_return"]
    labels = [{1: "1, lowest", 5: "5, highest"}.get(q, str(q)) for q in fifths["quantile"]]
    ui.chart(
        charts.bars(
            labels, value, [charts.UP if v > 0 else charts.DOWN for v in value], zero=True,
            y=f"Return against SPY, {horizon} sessions", yformat=".2%",
        ),
        "quantiles", f"{QUANTILES}.parquet", table=fifths,
    )  # fmt: skip

left, right = st.columns(2, gap="large")
with left, ui.section("Decay", "IC with the return of each separate week after the signal."):
    DECAY = "public/factors/factor_decay"
    decay = data.table(DECAY, "week", "mean_ic", "hac_t", factor_id=name, order=("week",))
    ui.chart(
        charts.bars(
            [f"Week {w}" for w in decay["week"]], decay["mean_ic"], zero=True, y="Mean rank IC"
        ),
        "decay", f"{DECAY}.parquet", table=decay,
    )  # fmt: skip
with right, ui.section("Closest factors", "Average daily rank correlation with this factor."):
    CORRELATIONS = "public/factors/factor_correlations"
    near = data.table(CORRELATIONS, "factor_b", "rank_correlation", factor_a=name)
    near = near[near["factor_b"] != name]
    near = near.reindex(near["rank_correlation"].abs().sort_values(ascending=False).index).head(10)
    near = near.iloc[::-1]
    ui.chart(
        charts.bars(near["factor_b"], near["rank_correlation"], horizontal=True, zero=True),
        "closest", f"{CORRELATIONS}.parquet", table=near,
    )  # fmt: skip

with ui.section("Correlation heatmap"):
    chosen = st.multiselect(
        "Families", list(ui.FAMILIES), default=[factor["family"]], format_func=ui.FAMILIES.get,
        key="heatmap_families",
    )  # fmt: skip
    ids = [i for i, f in registry.items() if f["family"] in chosen]
    pairs = data.table(
        "public/factors/factor_correlations", "factor_a", "factor_b", "rank_correlation",
        factor_a=ids, factor_b=ids,
    )  # fmt: skip
    grid = pairs.pivot_table(index="factor_a", columns="factor_b", values="rank_correlation")
    grid = grid.loc[ids, ids]
    few = len(ids) <= 16
    ui.chart(
        charts.heatmap(
            grid.to_numpy(), ids, ids, limit=1, text=few, height=max(340, 120 + 17 * len(ids))
        ),
        "heatmap", "public/factors/factor_correlations.parquet",
    )  # fmt: skip
