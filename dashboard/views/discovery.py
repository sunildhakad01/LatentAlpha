"""Alpha Discovery."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from terminal import charts, compute, data, ui

FOUND = "public/discovery/discovered_expressions.json"
HISTORY = "public/discovery/evolution_history"
CANDIDATES = "public/discovery/candidate_statistics"
MODELS = "public/discovery/symbolic_model_metrics"

ui.header(
    "Alpha Discovery",
    "Genetic programming searched for formulas on 2006 to 2010. 2011 to 2014 tested the best.",
)

found = None
with ui.section():
    found = data.record(FOUND)
if found is None:
    st.stop()
counts = found["counts"]

with ui.section():
    average = {
        when: sum(e[when]["mean_ic"] for e in found["expressions"]) / len(found["expressions"])
        for when in ("search", "validation")
    }
    ui.figures(
        {
            "Formulas attempted": (
                f"{counts['attempted']:,}",
                f"{counts['attempted_in_all_searches']:,} with sensitivity and noise searches.",
            ),
            "Distinct": str(counts["distinct"]),
            "IC in search years": (ui.number(average["search"], 4), "Average of the 20 kept."),
            "IC in later years": (ui.number(average["validation"], 4), "The same 20 formulas."),
        }
    )
    st.markdown(
        "**The formulas did not hold up.** Their skill almost vanished in the years after the "
        "search, and adding them to the models gave no reliable gain."
    )
    ui.source(FOUND)

left, right = st.columns(2, gap="large")
with left, ui.section("Rejected candidates"):
    status = found["counts"]["by_status"]
    rejected = pd.DataFrame(
        [
            ("Repeated an earlier formula", counts["duplicates"]),
            *((f"Failed: {k}", v) for k, v in status.items() if k != "accepted"),
            ("Scored, but not among the best 20", status["accepted"] - len(found["expressions"])),
            ("Kept", len(found["expressions"])),
        ],
        columns=["Outcome", "Formulas"],
    ).iloc[::-1]
    ui.chart(
        charts.bars(
            rejected["Outcome"], rejected["Formulas"], horizontal=True, text=rejected["Formulas"]
        ),
        "rejected", FOUND,
    )  # fmt: skip
    st.caption(
        f"{counts['distinct'] - counts['distinct_rankings']} of the scored formulas rank stocks exactly "
        "like another one. The best 20 may not "
        f"correlate above {found['search_configuration']['hall_correlation_limit']} with each other."
    )
with right, ui.section("Was the winner better than luck?"):
    measure = st.segmented_control(
        "Compare by", ["fitness", "mean_ic"], default="fitness", required=True,
        format_func={"fitness": "Fitness", "mean_ic": "IC in search years"}.get, key="luck",
    )  # fmt: skip
    noise = found["noise"][measure]
    figure = go.Figure()
    figure.add_scatter(
        x=noise["noise"], y=["Searches on noise"] * len(noise["noise"]), mode="markers",
        name="Searches on noise",
        marker={"color": charts.QUIET, "size": 9, "line": {"color": charts.MUTED, "width": 1}},
    )  # fmt: skip
    figure.add_scatter(
        x=[noise["real"]], y=["Real search"], mode="markers", name="Real search",
        marker={"color": charts.TEAL, "size": 12},
    )  # fmt: skip
    ui.chart(charts.style(figure, height=190, legend=False), "luck_chart", FOUND)
    st.caption(
        f"p = {ui.chance(noise['p_value'])} against {found['noise']['controls']} searches in "
        "which the link between factors and returns was broken."
    )

with ui.section("Evolution"):
    searches = data.table(HISTORY, "search", distinct=True)["search"].tolist()
    searches = ["main", *sorted(s for s in searches if s != "main")]

    def search_name(key: str) -> str:
        if key == "main":
            return "Main search"
        kind, _, detail = key.rpartition("_")
        if kind == "noise":
            return f"Noise control {int(detail)}"
        return f"{kind.capitalize()} penalty × {detail[1:]}"

    search = st.selectbox("Search", searches, format_func=search_name, key="search")
    history = data.table(
        HISTORY, "generation", "best_fitness", "median_fitness", "accepted_share", "mean_nodes",
        "distinct_so_far", "attempts_so_far", search=search, order=("generation",),
    )  # fmt: skip
    x = history["generation"]
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Fitness**")
        ui.chart(
            charts.lines(
                {"Best": (x, history["best_fitness"]), "Median": (x, history["median_fitness"])},
                x="Generation", height=260,
            ),
            "fitness", f"{HISTORY}.parquet",
        )  # fmt: skip
    with b:
        st.markdown("**Formula size**")
        ui.chart(
            charts.lines({"Average": (x, history["mean_nodes"])}, x="Generation", y="Nodes",
                         height=260),
            "size", f"{HISTORY}.parquet",
        )  # fmt: skip
    with c:
        st.markdown("**Search effort**")
        ui.chart(
            charts.lines(
                {
                    "Attempted": (x, history["attempts_so_far"]),
                    "Distinct": (x, history["distinct_so_far"]),
                },
                x="Generation", height=260,
            ),
            "effort", f"{HISTORY}.parquet",
        )  # fmt: skip
    with st.expander("Show the statistics of each generation"):
        st.dataframe(history, hide_index=True, key="generations")

with ui.section("Inspect a formula"):
    expressions = {e["id"]: e for e in found["expressions"]}
    chosen = expressions[
        st.selectbox(
            "Formula", list(expressions), key="expression",
            format_func=lambda i: f"{i}: {expressions[i]['definition']}",
        )
    ]  # fmt: skip
    left, right = st.columns([3, 2], gap="large")
    with left:
        try:
            nodes, edges = compute.tree_layout(compute.parse(chosen["definition"]))
        except ValueError:
            st.info("This formula cannot be drawn. Its text is above.")
        else:
            ui.chart(charts.expression_tree(nodes, edges), "tree", FOUND)
    with right:
        s, v = chosen["search"], chosen["validation"]
        st.dataframe(
            pd.DataFrame(
                {
                    "Measure": [
                        "IC, search years", "IC, later years", "95% interval, later years",
                        "Corrected p, later years", "Fitness", "Nodes", "Depth",
                        "Weekly turnover", "Closest factor", "Correlation with it",
                    ],
                    "Value": [
                        ui.number(s["mean_ic"], 4), ui.number(v["mean_ic"], 4),
                        f"{v['ci_low']:.4f} to {v['ci_high']:.4f}", ui.chance(v["q_bh"]),
                        ui.number(s["fitness"], 4), str(chosen["nodes"]), str(chosen["depth"]),
                        ui.percent(s["turnover"], 0), s["nearest_factor"],
                        ui.number(s["redundancy"]),
                    ],
                }
            ),
            hide_index=True, key="expression_facts",
        )  # fmt: skip

left, right = st.columns(2, gap="large")
with left, ui.section("Search years against later years", "One line for each formula kept."):
    kept = pd.DataFrame(
        {
            "Formula": [e["id"] for e in found["expressions"]],
            "Search years": [e["search"]["mean_ic"] for e in found["expressions"]],
            "Later years": [e["validation"]["mean_ic"] for e in found["expressions"]],
            "Definition": [e["definition"] for e in found["expressions"]],
        }
    )
    figure = go.Figure()
    for row in kept.itertuples():
        figure.add_scatter(
            x=[row[2], row[3]], y=[row.Formula] * 2, mode="lines", showlegend=False,
            line={"color": charts.QUIET, "width": 1.5}, hoverinfo="skip",
        )  # fmt: skip
    for column, colour in (("Search years", charts.BLUE), ("Later years", charts.TEAL)):
        figure.add_scatter(
            x=kept[column], y=kept["Formula"], mode="markers", name=column,
            marker={"color": colour, "size": 8},
        )  # fmt: skip
    charts.style(figure, height=520, x="Mean rank IC")
    figure.add_vline(x=0, line_color=charts.MUTED, line_width=1)
    figure.update_yaxes(autorange="reversed")
    ui.chart(figure, "search_validation", FOUND, table=kept)
with right, ui.section("Size and redundancy", "All distinct formulas of the main search."):
    pool = data.table(
        CANDIDATES, "definition", "nodes", "mean_ic", "redundancy", "nearest", status="accepted"
    )
    axis = st.segmented_control(
        "Compare IC with", ["nodes", "redundancy"], default="nodes", required=True, key="axis",
        format_func={"nodes": "Size", "redundancy": "Correlation with a factor"}.get,
    )  # fmt: skip
    figure = go.Figure(
        go.Scatter(
            x=pool[axis], y=pool["mean_ic"].abs(), mode="markers", customdata=pool["definition"],
            marker={"color": charts.TEAL, "size": 6, "opacity": 0.45},
            hovertemplate="%{customdata}<br>|IC| %{y:.4f}<extra></extra>",
        )
    )  # fmt: skip
    label = "Nodes" if axis == "nodes" else "Correlation with the closest factor"
    ui.chart(
        charts.style(figure, height=440, x=label, y="Size of mean IC"), "pool",
        f"{CANDIDATES}.parquet",
    )  # fmt: skip
    closest = pool["nearest"].value_counts().head(3)
    st.caption(
        "Most formulas resemble a known factor. The most frequent are "
        + ", ".join(f"`{k}` ({v})" for k, v in closest.items())
        + "."
    )

with ui.section("Did the formulas help the models?", "Mean IC from 2011 to 2014."):
    result = data.table(MODELS, "model", "mean_ic", "ci_low", "ci_high", "hac_t")
    result["model"] = result["model"].map(ui.variant)
    ui.chart(
        charts.intervals(result, "model", "mean_ic", "ci_low", "ci_high"), "helped",
        f"{MODELS}.parquet", table=result,
    )  # fmt: skip
