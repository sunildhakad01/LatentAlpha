"""latentAlpha research terminal. Run with ``streamlit run dashboard/app.py``.

It reads published files and must not import latentalpha: Streamlit Community Cloud
installs only dashboard/requirements.txt (docs/DECISIONS.md, ADR-006).
"""

import streamlit as st
from terminal import data, ui

st.set_page_config(
    page_title="latentAlpha", page_icon=":material/query_stats:", layout="wide",
    initial_sidebar_state="auto",
)  # fmt: skip
st.html(ui.CSS)

page = st.navigation(
    {
        "Research": [
            st.Page("views/overview.py", title="Research Overview", default=True),
            st.Page("views/factors.py", title="Factor Laboratory"),
            st.Page("views/discovery.py", title="Alpha Discovery"),
            st.Page("views/equities.py", title="Equity Intelligence"),
        ],
        "Portfolios": [
            st.Page("views/studio.py", title="Backtesting Studio"),
            st.Page("views/risk.py", title="Risk Intelligence"),
        ],
        "Models": [
            st.Page("views/models.py", title="Model Intelligence"),
            st.Page("views/monitor.py", title="Alpha Monitor"),
        ],
        "Method": [st.Page("views/methodology.py", title="Research Methodology")],
    }
)

with st.sidebar:
    st.html(
        '<div class="la-brand">latent<span>Alpha</span></div>'
        '<div class="la-tag">Beyond the noise. Beneath the market.</div>'
    )

try:
    about = data.manifest()
except data.ArtifactError as error:
    st.error(str(error), icon=":material/error:")
    st.stop()
st.html(f'<div class="la-notice">{about["warning"]}</div>')
page.run()
st.divider()
st.caption(
    "Historical research. Not investment advice, and no orders are ever sent.  \n"
    f"Research version: data {about['dataset_version']}, factors {about['registry_version']}, "
    f"configuration {about['config_sha256'][:8]}"
)
