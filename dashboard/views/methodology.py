"""Research Methodology."""

import re

import pandas as pd
import streamlit as st
from terminal import data, ui

DOCS = data.ROOT / "docs"
AUDIT = "feasibility/kaggle_us_stocks_audit.json"
QUALITY, CONTROLS = "data_quality/research.json", "public/audit/negative_controls.json"
FROZEN = "final_evaluation_manifest.json"

ui.header("Research Methodology", "What was tested, how, and what the results can support.")


@st.cache_data(show_spinner=False)
def chapter(file: str, stamp: int, heading: str) -> str | None:
    """One section of a project document. Links between files would not work here."""
    text = (DOCS / file).read_text(encoding="utf-8")
    found = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not found:
        return None
    text = re.sub(r"\[([^\]]+)\]\((?!http)[^)]*\)", r"\1", found[1])
    text = re.sub(r"^### (.+)$", r"**\1**", text, flags=re.M)
    return text.replace("$", r"\$")


def show(file: str, heading: str) -> None:
    path = DOCS / file
    if not path.exists():
        raise data.ArtifactError(f"`docs/{file}` is missing, so this part cannot be shown.")
    text = chapter(file, path.stat().st_mtime_ns, heading)
    if text is None:
        raise data.ArtifactError(f"`docs/{file}` has no section “{heading}”.")
    st.markdown(text)
    st.html(f'<div class="la-source">Source: docs/{file}, section “{heading}”</div>')


tabs = st.tabs(
    ["Hypotheses", "Data", "Mathematics", "Validation", "Assumptions", "Audit", "Limitations",
     "Reproduce"]
)  # fmt: skip

with tabs[0], ui.section():
    show("RESEARCH_PROTOCOL.md", "Question and scope")
    show("RESEARCH_PROTOCOL.md", "Hypotheses and decision rules")

with tabs[1]:
    with ui.section("Provenance"):
        audit, quality = data.record(AUDIT), data.record(QUALITY)
        origin = data.record(FROZEN)["dataset"]["source"]
        st.markdown(
            f"**{origin['title']}**, version {quality['dataset_version'].split('+')[0]}. Licence "
            f"as declared: {origin['license_declared']}. Prices: {origin['adjustment']}."
        )
        ui.figures(
            {
                "Stock files": f"{audit['stock_files'] - audit['empty_files']:,}",
                "Daily rows": f"{audit['rows']:,}",
                "Ending before 2017": (
                    str(audit["securities_ending_before_2017"]),
                    "None: every company that failed or was acquired earlier is missing.",
                ),
                "Rows set aside": (
                    str(quality["quarantined_rows"]),
                    "Impossible prices and non-trading days. Kept apart, never repaired.",
                ),
            }
        )
        st.markdown("**Quality checks on the final panel**")
        checks = pd.DataFrame(quality["checks"])
        checks["name"] = checks["name"].str.replace("_", " ").str.capitalize()
        st.dataframe(checks, hide_index=True, key="checks")
        ui.source(AUDIT, QUALITY, FROZEN)
    with ui.section("Sample"):
        show("RESEARCH_PROTOCOL.md", "Sample design")

with tabs[2]:
    st.markdown(
        "**Forward return.** A signal known at the close of session $t$ trades at the next open:"
    )
    st.latex(r"r_{i,t}^{(h)} = \frac{O_{i,\,t+1+h}}{O_{i,\,t+1}} - 1, \qquad h \in \{5, 10, 20\}")
    st.markdown(
        "**Rank information coefficient.** The Spearman correlation across stocks of score "
        "$s$ and later return, one value per session:"
    )
    st.latex(
        r"\mathrm{IC}_t = \mathrm{corr}\big(\mathrm{rank}(s_{\cdot,t}),\,"
        r"\mathrm{rank}(r_{\cdot,t}^{(h)})\big)"
    )
    st.markdown("**Uncertainty.** Overlapping returns are handled with Newey–West errors:")
    st.latex(
        r"\widehat{\mathrm{Var}}(\overline{\mathrm{IC}}) = \frac{1}{T}\Big(\hat\gamma_0 + "
        r"2\sum_{l=1}^{L}\big(1-\tfrac{l}{L+1}\big)\hat\gamma_l\Big), \quad "
        r"L = \max\big(2h, \lfloor 4(T/100)^{2/9}\rfloor\big)"
    )
    st.markdown(
        "**Population stability index** over ten bins, training share $e_b$ against recent $a_b$:"
    )
    st.latex(r"\mathrm{PSI} = \sum_{b=1}^{10} (a_b - e_b)\,\ln\frac{a_b}{e_b}")
    st.markdown("**Factor exposure** of a portfolio's excess return:")
    st.latex(
        r"R_t - R^f_t = \alpha + \beta_1 \mathrm{MKT}_t + \beta_2 \mathrm{SMB}_t + \beta_3 "
        r"\mathrm{HML}_t + \beta_4 \mathrm{RMW}_t + \beta_5 \mathrm{CMA}_t + \beta_6 "
        r"\mathrm{MOM}_t + \varepsilon_t"
    )
    with ui.section("How factors were judged"):
        show("RESEARCH_PROTOCOL.md", "Factor evaluation")

with tabs[3]:
    with ui.section("Walk-forward design"):
        show("RESEARCH_PROTOCOL.md", "Validation")
    with ui.section("Model comparison"):
        show("RESEARCH_PROTOCOL.md", "Model comparison")
    with ui.section("Holdout"):
        show("RESEARCH_PROTOCOL.md", "Holdout")

with tabs[4]:
    with ui.section("Returns"):
        show("RESEARCH_PROTOCOL.md", "Return convention")
    with ui.section("Portfolios and trading"):
        show("RESEARCH_PROTOCOL.md", "Portfolios and backtest")

with tabs[5]:
    with ui.section("Defects found and fixed"):
        show("RESEARCH_AUDIT.md", "Confirmed defects")
    with ui.section("Negative controls", "Models trained on noise should show no skill."):
        controls = data.record(CONTROLS)
        rows = [
            {
                "Control": label,
                "Model": ui.MODELS[model],
                "Real IC": ui.number(controls[key][model]["real_ic"], 4),
                "Average IC on noise": ui.number(controls[key][model]["control_mean"], 4),
                "Noise runs as good as real": (
                    f"{controls[key][model]['controls_as_good_as_real']} of {controls[key]['runs']}"
                ),
            }
            for key, label in (
                ("random_features", "Random inputs"), ("permuted_labels", "Shuffled returns"),
            )
            for model in ("ridge", "lgbm_regressor_tuned")
        ]  # fmt: skip
        st.dataframe(pd.DataFrame(rows), hide_index=True, key="controls")
        ui.source(CONTROLS)

with tabs[6]:
    with ui.section("Limitations"):
        show("RESEARCH_AUDIT.md", "Limitations that are not defects")
    with ui.section("Why each idea failed"):
        show("FAILURE_ANALYSIS.md", "Why each idea failed")

with tabs[7], ui.section():
    st.markdown("Python 3.11 and [uv](https://docs.astral.sh/uv/) are needed. In order:")
    STEPS = [
        ("Install", "uv sync --locked"),
        ("Download the prices, about 500 MB", "uv run latentalpha-data acquire"),
        ("Build and check the panel", "uv run latentalpha-data build"),
        ("Evaluate the factors", "uv run latentalpha-factors"),
        ("Train and compare the models",
         "uv run latentalpha-models run --publish artifacts/public/models"),
        ("Search for formulas", "uv run latentalpha-discover --models artifacts/public/models "
         "--publish artifacts/public/discovery"),
        ("Download the Fama–French factors", "uv run latentalpha-data factors"),
        ("Simulate the portfolios", "uv run latentalpha-backtest --publish artifacts/public/portfolio"),
        ("Explain the models", "uv run latentalpha-explain"),
        ("Replay the monitoring", "uv run latentalpha-monitor"),
        ("Prepare this terminal, with stock-level views", "uv run latentalpha-terminal"),
        ("Open it", "uv run streamlit run dashboard/app.py"),
    ]  # fmt: skip
    for i, (what, command) in enumerate(STEPS, 1):
        st.markdown(f"{i}. {what}")
        st.code(command, language="bash")
    st.caption("The holdout run is not repeated: its command refuses to run twice.")
