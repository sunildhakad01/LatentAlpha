"""Page furniture: headings, guarded sections, figures with their sources."""

import math
from contextlib import contextmanager

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from terminal import data

SELECTED = "momentum_12_1"
MODELS = {
    "momentum_12_1": "12-1 month momentum",
    "ridge": "Ridge",
    "elastic_net": "Elastic Net",
    "lgbm_regressor": "LightGBM regression, untuned",
    "lgbm_ranker": "LightGBM ranking, untuned",
    "lgbm_regressor_tuned": "LightGBM regression",
    "lgbm_ranker_tuned": "LightGBM ranking",
    "symbolic": "Evolved expression",
    "momentum_20": "20-day momentum",
    "equal_weight": "Equal-weighted factors",
    "random": "Random scores (control)",
}
CONSTRUCTIONS = {
    "top_10": "top 10",
    "top_20": "top 20",
    "inverse_volatility": "inverse volatility",
    "minimum_variance": "minimum variance",
    "long_short": "long-short",
    "long_short_beta_neutral": "long-short, beta neutral",
}
FAMILIES = {
    "momentum": "Momentum",
    "mean_reversion": "Mean reversion",
    "volatility": "Volatility",
    "volume_liquidity": "Volume and liquidity",
    "statistical": "Statistical",
}
PERIODS = {
    "development": "2011–2014, development",
    "2015": "2015, partly seen before",
    "2016_2017": "2016–Nov 2017, holdout",
}
CSS = """
<style>
.block-container {padding-top: 4rem; padding-bottom: 3rem; max-width: 1320px;}
[data-testid="stMetric"] {background: #111C2E; border: 1px solid #22314A;
  border-radius: .35rem; padding: .55rem .8rem;}
[data-testid="stMetricLabel"] {color: #94A3B8;}
[data-testid="stMetricValue"] {font-size: 1.3rem; font-variant-numeric: tabular-nums;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color: #94A3B8;
  opacity: 1;}
[data-testid="stSidebarContent"] {display: flex; flex-direction: column;}
[data-testid="stSidebarNav"] {order: 2;}
[data-testid="stSidebarUserContent"] {order: 1; padding-bottom: 1rem; flex-grow: 0;}
[data-testid="stSidebarHeader"] {height: 2.5rem;}
.la-notice {border-left: 3px solid #D9822B; background: #111C2E; color: #CBD5E1;
  padding: .45rem .8rem; font-size: .82rem; margin-bottom: .6rem; border-radius: .2rem;}
.la-source {color: #94A3B8; font-size: .72rem; margin-top: -.5rem; overflow-wrap: anywhere;}
.la-brand {font-size: 1.35rem; font-weight: 650; color: #E5E7EB; line-height: 1.2;}
.la-brand span {color: #14B8A6;}
.la-tag {color: #94A3B8; font-size: .8rem;}
</style>
"""


def portfolio(name: str) -> str:
    if name == "universe_equal_weight":
        return "All eligible stocks, equal weight"
    if name == "spy":
        return "SPY"
    signal, construction = name.split("|")
    return f"{MODELS[signal]}, {CONSTRUCTIONS[construction]}"


def variant(name: str) -> str:
    """A model with the inputs it was restricted to."""
    base, _, inputs = name.partition("|")
    if not inputs:
        return MODELS[base]
    base = {"lgbm_regressor": "LightGBM regression"}.get(base, MODELS[base])
    words = {
        "approved": "approved factors only",
        "all_families": "all 60 factors",
        "pca": "principal components",
        "manual": "engineered factors",
        "symbolic": "evolved expressions",
        "combined": "both",
    }
    family = FAMILIES.get(inputs.removeprefix("family_"), "").lower()
    return f"{base}: {words.get(inputs, f'only {family}')}"


def percent(value, digits: int = 1) -> str:
    return "n/a" if _undefined(value) else f"{value:.{digits}%}"


def number(value, digits: int = 2) -> str:
    return "n/a" if _undefined(value) else f"{value:.{digits}f}"


def chance(value) -> str:
    """A p-value."""
    return "n/a" if _undefined(value) else "<0.001" if value < 0.001 else f"{value:.3f}"


def _undefined(value) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def header(title: str, summary: str) -> None:
    st.title(title)
    st.caption(summary)


@contextmanager
def section(title: str | None = None, note: str | None = None):
    """A part of a page. A problem with its files is explained here and stops nothing else."""
    with st.container():
        if title:
            st.subheader(title)
        if note:
            st.caption(note)
        try:
            yield
        except data.ArtifactError as error:
            st.error(str(error), icon=":material/error:")
        except data.NoData as error:
            st.info(str(error), icon=":material/filter_alt_off:")


def source(*names: str) -> None:
    lines = " &nbsp;|&nbsp; ".join(data.origin(n) for n in names)
    st.html(f'<div class="la-source">Source: {lines}</div>')


def chart(figure: go.Figure, key: str, *sources: str, table: pd.DataFrame | None = None) -> None:
    st.plotly_chart(figure, key=key, config={"displayModeBar": False}, theme=None)
    if sources:
        source(*sources)
    if table is not None:
        with st.expander("Show the numbers"):
            st.dataframe(table, hide_index=True, key=f"{key}_table")


def figures(items: dict[str, str | tuple[str, str]], columns: int | None = None) -> None:
    """A row of figures. A tuple adds a tooltip."""
    width = columns or len(items)
    pairs = list(items.items())
    for i in range(0, len(pairs), width):
        for place, (label, value) in zip(st.columns(width), pairs[i : i + width], strict=False):
            text, tip = value if isinstance(value, tuple) else (value, None)
            place.metric(label, text, help=tip)


def risk_free_note() -> None:
    st.caption(
        "Return ÷ risk does not deduct the risk-free rate, whose data may not be republished. "
        "The Sharpe ratios on the other pages do."
    )
