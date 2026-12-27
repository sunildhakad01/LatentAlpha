"""Public research terminal. Reads configs and published artifacts only.

It must not import latentalpha or download data: Streamlit Community Cloud installs
only dashboard/requirements.txt (docs/DECISIONS.md, ADR-006).
"""

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="latentAlpha", layout="wide")
st.title("latentAlpha")
st.caption("Cross-sectional US equity alpha research. Research only; not investment advice.")
FACTORS = ROOT / "artifacts/public/factors"
registry = json.loads((FACTORS / "factor_registry.json").read_text(encoding="utf-8"))
passing = sum(f["h1"]["passes"] for f in registry["factors"])
st.info(
    f"Stage 03: factor research. {passing} of {len(registry['factors'])} factors pass the "
    "pre-set test on development data (2006 to 2015)."
)
experiment = json.loads(
    (ROOT / "artifacts/public/models/experiment.json").read_text(encoding="utf-8")
)
outcome = "beat" if experiment["decision"]["h2_supported"] else "did not reliably beat"
st.info(
    f"Stage 04: model comparison. LightGBM {outcome} the simple models on 2011 to 2014. "
    f"Candidate kept: {experiment['decision']['candidate']}."
)
discovery = json.loads(
    (ROOT / "artifacts/public/discovery/discovered_expressions.json").read_text(encoding="utf-8")
)
outcome = "helped" if discovery["decision"]["h3_supported"] else "did not reliably help"
st.info(
    f"Stage 05: symbolic discovery. {discovery['counts']['attempted']:,} candidates were "
    f"attempted. The expressions kept {outcome} on 2011 to 2014."
)
risk = json.loads(
    (ROOT / "artifacts/public/portfolio/risk_metrics.json").read_text(encoding="utf-8")
)
chosen = risk["portfolios"][risk["selected"]]
universe = risk["portfolios"]["universe_equal_weight"]
low, high = (chosen["active_return"][k] for k in ("ci_low", "ci_high"))
st.info(
    f"Stage 06: simulated portfolios, 2011 to 2014. The chosen portfolio returned "
    f"{chosen['cagr']:.1%} a year after costs, against {universe['cagr']:.1%} for all eligible "
    f"stocks. The 95% interval for the difference is {low:.1%} to {high:.1%}. Survivorship bias "
    "inflates both returns."
)

holdout = json.loads(
    (ROOT / "artifacts/public/holdout/holdout_results.json").read_text(encoding="utf-8")
)
final = holdout["periods"]["2016_2017"]
ours, everything = (
    final["portfolios"][k]["cagr"] for k in (final["strategy"]["strategy"], "universe_equal_weight")
)
st.error(
    f"Stage 07: final evaluation, 2016 to November 2017. The frozen strategy was "
    f"{final['strategy']['verdict']}: {ours:.1%} a year after costs, against {everything:.1%} for "
    "all eligible stocks. No reliable advantage was found."
)
labels = {
    "h1": "H1: factors predict returns",
    "h2": "H2: LightGBM adds value",
    "h3": "H3: evolved expressions help",
    "h4": "H4: effects vary by horizon or volatility",
    "h5": "H5: costs and risk erode gains",
}
st.table(
    [
        {"Hypothesis": labels[k], "Conclusion": v["conclusion"]}
        for k, v in holdout["hypotheses"].items()
    ]
)

audit = json.loads(
    (ROOT / "artifacts/feasibility/kaggle_us_stocks_audit.json").read_text(encoding="utf-8")
)
st.subheader("Source data audit")
st.warning(
    "Survivorship bias: every security in the dataset was still trading in "
    f"{audit['earliest_final_date_of_any_security'][:4]}. Companies that failed or were "
    "acquired earlier are missing, so results will not be achievable historical returns."
)
left, middle, right = st.columns(3)
left.metric("Non-empty stock files", f"{audit['stock_files'] - audit['empty_files']:,}")
middle.metric("Daily rows", f"{audit['rows']:,}")
right.metric("Ending before 2017", audit["securities_ending_before_2017"])

eligibility = audit["eligibility_each_january"]
figure = go.Figure(
    go.Bar(x=[d[:4] for d in eligibility], y=[v["with_history"] for v in eligibility.values()])
)
figure.update_layout(
    title="Securities with a year of history, each January",
    xaxis_title="Year",
    yaxis_title="Securities",
)
st.plotly_chart(figure)

quality = json.loads((ROOT / "artifacts/data_quality/research.json").read_text(encoding="utf-8"))
st.subheader("Validated panel")
st.warning("Returns exclude dividends before March 2011 and include them afterwards.")
left, middle, right = st.columns(3)
left.metric("Rows in panel", f"{quality['panel']['rows']:,}")
middle.metric("Rows quarantined", f"{quality['quarantined_rows']:,}")
right.metric("Stocks ever in universe", quality["universe"]["distinct_securities"])
st.dataframe(quality["checks"], hide_index=True)

st.subheader("Configuration profiles")
for column, name in zip(st.columns(2), ("demo", "research"), strict=True):
    config = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf-8"))
    column.markdown(f"**{name}**")
    column.json(json.loads(json.dumps(config, default=str)), expanded=1)
