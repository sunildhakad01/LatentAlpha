"""Model Intelligence."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from terminal import charts, data, ui

METRICS, COMPARISONS = "public/models/model_metrics", "public/models/model_comparisons"
DAILY, SPLITS = "public/models/model_daily", "public/models/split_manifest.json"
EXPERIMENT, METADATA = "public/models/experiment.json", "public/monitoring/model_metadata.json"
IMPORTANCE = "public/explainability/global_importance"
BANDS = "public/explainability/contribution_by_value"
EXPLAINED = "public/explainability/explainability.json"
HOLDOUT = "public/holdout/holdout_results.json"
MAIN = [
    "momentum_12_1", "lgbm_regressor_tuned", "elastic_net", "ridge", "momentum_20",
    "equal_weight", "random", "lgbm_ranker_tuned",
]  # fmt: skip
YEARS = [2011, 2012, 2013, 2014]

ui.header(
    "Model Intelligence",
    "Simple rules and trained models, compared on the same stocks and dates. Simple momentum "
    "ranked best, and then failed the holdout.",
)


def scores() -> pd.DataFrame:
    found = data.table(
        METRICS, "model", "mean_ic", "ci_low", "ci_high", "hac_t", *(f"ic_{y}" for y in YEARS),
        model=MAIN,
    ).set_index("model").loc[MAIN].reset_index()  # fmt: skip
    found["name"] = found["model"].map(ui.MODELS)
    return found


with ui.section("Baselines and models", "Mean daily rank IC, 2011 to 2014, with 95% intervals."):
    metrics = scores()
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.chart(
            charts.intervals(
                metrics, "name", "mean_ic", "ci_low", "ci_high", marked=[ui.MODELS[ui.SELECTED]],
                height=310,
            ),
            "baselines", f"{METRICS}.parquet",
        )  # fmt: skip
    with right:
        later = data.record(HOLDOUT)["periods"]["2016_2017"]["models"]
        st.dataframe(
            pd.DataFrame(
                {
                    "Model": metrics["name"],
                    "IC 2011–14": metrics["mean_ic"],
                    "IC 2016–17": [later[m]["mean_ic"] for m in metrics["model"]],
                    "t 2011–14": metrics["hac_t"],
                }
            ),
            hide_index=True, key="models_table",
            column_config={
                "IC 2011–14": st.column_config.NumberColumn(format="%.4f"),
                "IC 2016–17": st.column_config.NumberColumn(format="%.4f", help="Holdout"),
                "t 2011–14": st.column_config.NumberColumn(format="%.2f"),
            },
        )  # fmt: skip
        ui.source(HOLDOUT)

with ui.section(
    "Walk-forward validation",
    "Each year is scored by a model that saw only earlier years. A gap keeps overlapping returns "
    "out of the training data.",
):
    splits = data.record(SPLITS)
    left, right = st.columns(2, gap="large")
    with left:
        figure = go.Figure()
        for part, colour, a, b in (
            ("Training", charts.BLUE, "train_first_decision", "train_last_label_end"),
            ("Validation", charts.TEAL, "validation_first_decision", "validation_last_label_end"),
        ):
            for i, fold in enumerate(splits["validation_folds"]):
                figure.add_scatter(
                    x=[fold[a], fold[b]], y=[str(fold["year"])] * 2, mode="lines", name=part,
                    line={"color": colour, "width": 14}, showlegend=i == 0,
                    hovertemplate=f"{part}: %{{x|%d %b %Y}}<extra></extra>",
                )  # fmt: skip
        charts.style(figure, height=250)
        figure.update_yaxes(type="category", autorange="reversed", showgrid=False)
        figure.update_xaxes(type="date")
        ui.chart(figure, "folds", SPLITS)
    with right:
        metrics = scores()
        z = metrics[[f"ic_{y}" for y in YEARS]].to_numpy(float)
        ui.chart(
            charts.heatmap(
                z, [str(y) for y in YEARS], metrics["name"], limit=0.08, text=True, digits=3,
                height=300,
            ),
            "fold_ic", f"{METRICS}.parquet",
        )  # fmt: skip
        st.caption("Mean IC in each validation year.")

with ui.section("Cumulative IC", "A steady climb would mean steady skill."):
    chosen = st.multiselect(
        "Models", MAIN, default=["momentum_12_1", "lgbm_regressor_tuned", "random"],
        format_func=ui.MODELS.get, max_selections=4, key="cumulative",
    )  # fmt: skip
    daily = data.table(DAILY, "session_date", "model", "ic", model=chosen, order=("session_date",))
    series, colours = {}, {}
    fixed = dict(zip(MAIN, [charts.TEAL, charts.BLUE, charts.ORANGE, charts.PINK] * 2, strict=True))
    fixed["random"] = charts.MUTED
    for model in chosen:
        part = daily[daily["model"] == model]
        series[ui.MODELS[model]] = (part["session_date"], part["ic"].cumsum())
        colours[ui.MODELS[model]] = fixed[model]
    if len(set(colours.values())) < len(colours):
        colours = {}  # two choices share a colour, so fall back to the order of selection
    ui.chart(charts.lines(series, colours, zero=True), "cumulative_chart", f"{DAILY}.parquet")

with ui.section("What the models used"):
    st.info(data.record(EXPLAINED)["meaning"], icon=":material/info:")
    a, b = st.columns(2)
    learned = ["lgbm_regressor_tuned", "ridge", "elastic_net", "lgbm_ranker_tuned"]
    model = a.selectbox("Model", learned, format_func=ui.MODELS.get, key="explained_model")
    year = b.segmented_control("Year", YEARS, default=2014, required=True, key="explained_year")
    about = next(m for m in data.record(EXPLAINED)["models"] if m["model"] == model)
    trees = model.startswith("lgbm")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            f"**{'SHAP importance' if trees else 'Importance'}: share of all contributions**"
        )
        used = data.table(
            IMPORTANCE, "feature", "share", "direction", "permutation_drop", model=model,
            year=year, order=("share",),
        )  # fmt: skip
        ui.chart(
            charts.bars(used["feature"], used["share"], horizontal=True, xformat=".0%",
                        height=90 + 24 * len(used)),
            "importance", f"{IMPORTANCE}.parquet", table=used,
        )  # fmt: skip
    with right:
        st.markdown("**IC lost when an input is shuffled, all years**")
        lost = pd.DataFrame(about["importance"]).nlargest(10, "ic_drop")
        ui.chart(
            charts.intervals(lost, "feature", "ic_drop", "ci_low", "ci_high"), "permutation",
            EXPLAINED, table=lost,
        )  # fmt: skip
        if not about["permutation_informative"]:
            st.caption(
                "This model has no clear skill, so there is little for shuffling to destroy."
            )
    left, right = st.columns([3, 2], gap="large")
    with left:
        feature = st.selectbox("Input", used["feature"].iloc[::-1].tolist(), key="input")
        bands = data.table(
            BANDS, "band", "rows", "mean_contribution", model=model, year=year, feature=feature,
            order=("band",),
        )  # fmt: skip
        labels = ["missing" if x == 0 else str(x) for x in bands["band"]]
        ui.chart(
            charts.bars(
                labels, bands["mean_contribution"], zero=True, height=260,
                x="Value of the input, 1 lowest to 10 highest", y="Average contribution",
            ),
            "bands", f"{BANDS}.parquet", table=bands,
        )  # fmt: skip
    with right:
        stable = about["stability"]
        ui.figures(
            {
                "Agreement between years": (
                    ui.number(stable["rank_correlation"]),
                    "Rank correlation of the importance order; 1 is perfect.",
                ),
                "Shared top-5 inputs": ui.percent(stable["top_overlap"], 0),
                "Constant direction": (
                    f"{stable['same_direction']} of {stable['inputs_used_twice_or_more']}",
                    "Inputs that pushed the score the same way in every year that used them.",
                ),
            },
            columns=1,
        )
        method = "SHAP TreeExplainer" if trees else "coefficient times standardised input"
        st.caption(f"Method: {method}, on a sample. Single predictions: Equity Intelligence.")

with ui.section("Ablation", "Change in mean IC when a model gets other inputs, 95% intervals."):
    kind = st.segmented_control(
        "Model", ["lgbm_regressor", "ridge"], default="lgbm_regressor", required=True,
        format_func={"lgbm_regressor": "LightGBM regression", "ridge": "Ridge"}.get, key="ablated",
    )  # fmt: skip
    changes = data.table(
        COMPARISONS, "model", "difference", "ci_low", "ci_high", "hac_t", purpose="ablation",
        baseline=kind,
    )  # fmt: skip
    changes["Inputs"] = changes["model"].map(lambda m: ui.variant(m).split(": ")[1].capitalize())
    ui.chart(
        charts.intervals(changes, "Inputs", "difference", "ci_low", "ci_high"), "ablation",
        f"{COMPARISONS}.parquet", table=changes,
    )  # fmt: skip

with ui.section("Tuning", "Every setting tried, on 2008 to 2010. The best one was kept."):
    trials = data.record(EXPERIMENT)["trials"]
    family = st.segmented_control(
        "Tuned model", list(trials), default="lgbm_regressor", required=True, key="tuned",
        format_func=lambda k: ui.MODELS[k].split(",")[0],
    )  # fmt: skip
    rows = pd.DataFrame(
        [
            {"Trial": t["trial"], "Objective": t["objective"], "Mean IC": t["mean_ic"]}
            | t["params"]
            for t in trials[family]
        ]
    ).sort_values("Objective", ascending=False)
    st.dataframe(rows, hide_index=True, key="trials", height=min(38 + 35 * len(rows), 330))
    ui.source(EXPERIMENT)

with ui.section("Model metadata"):
    cards = {m["model"]: m for m in data.record(METADATA)}
    card = cards[st.selectbox("Model", list(cards), format_func=ui.MODELS.get, key="card")]
    st.markdown(
        f"**Status:** {card['status']}  \n**Holdout:** {card['holdout']}  \n"
        f"**Intended use:** {card['intended_use']}  \n**Limits:** {card['limits']}"
    )
    if card["versions"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Version": v["id"],
                        "Trained on": " to ".join(v["train_window"]),
                        "Scored": " to ".join(v["scored_window"]),
                        "Inputs": len(v["inputs"]),
                        "Trees": str(v.get("trees") or "–"),
                        "Settings": ", ".join(
                            f"{k}={x:.4g}" if isinstance(x, float) else f"{k}={x}"
                            for k, x in v["parameters"].items()
                        ),
                        "Model file": (v.get("model_file_sha256") or "refitted")[:12],
                    }
                    for v in card["versions"]
                ]
            ),
            hide_index=True, key="versions",
        )  # fmt: skip
    else:
        st.code(card["definition"], language=None)
    ui.source(METADATA)
