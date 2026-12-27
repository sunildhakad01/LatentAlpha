"""The terminal's arithmetic against the research package. Random numbers, not market data."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from terminal import compute

from latentalpha.backtesting import metrics

RNG = np.random.default_rng(3)
PUBLIC = Path("artifacts/public")


def test_measures_agree_with_the_published_ones():
    curves = pl.read_parquet(PUBLIC / "portfolio/equity_curves.parquet")
    theirs = json.loads((PUBLIC / "portfolio/risk_metrics.json").read_text())["portfolios"]
    for (name,), g in curves.group_by("portfolio"):
        ours = compute.measures(g.sort("session_date")["net_return"].to_numpy().astype(float))
        for key in ("cagr", "cumulative_return", "annual_volatility", "max_drawdown", "var_95",
                    "cvar_95"):  # fmt: skip
            assert ours[key] == pytest.approx(theirs[name][key], abs=1e-4), (name, key)


def test_beta_agrees_with_the_research_code():
    x = RNG.normal(0, 0.01, 300)
    y = 0.7 * x + RNG.normal(0, 0.005, 300)
    assert compute.measures(y, x)["beta_to_universe"] == pytest.approx(metrics.beta(y, x))


def test_short_samples_leave_measures_undefined():
    few = compute.measures(RNG.normal(0, 0.01, 30))
    assert few["cagr"] is None
    assert few["var_95"] is None
    assert few["annual_volatility"] is not None
    assert compute.measures(np.zeros(5))["annual_volatility"] is None
    assert compute.measures(np.zeros(300))["return_per_risk"] is None


def test_costs_are_bounded_and_applied():
    gross, traded = np.array([0.0, 0.01]), np.array([1.0, 0.0])
    net = compute.net_returns(gross, traded, traded, 10)
    assert net == pytest.approx([-0.001, 0.01])
    for bad in (-1, 51, float("nan")):
        with pytest.raises(ValueError, match="between"):
            compute.net_returns(gross, traded, traded, bad)


def test_fall_periods_by_hand():
    days = [date(2014, 1, 1) + timedelta(days=i) for i in range(6)]
    found = compute.fall_periods(days, np.array([-0.1, 0.2, 0.0, -0.5, 0.5, 0.0]))
    assert found["Sessions"].tolist() == [3, 1]
    assert found["Depth"].tolist() == pytest.approx([-0.5, -0.1])
    assert found["Recovered"].tolist() == [None, days[1]]
    assert compute.fall_periods(days, np.full(6, 0.01)).empty


def test_expressions_are_read_without_being_run():
    tree = compute.parse("negate(minimum(mom_5, -0.95))")
    assert tree == ("negate", [("minimum", [("mom_5", []), ("-0.95", [])])])
    nodes, edges = compute.tree_layout(tree)
    assert [n[2] for n in nodes] == ["negate", "minimum", "mom_5", "-0.95"]
    assert edges == [(1, 2), (1, 3), (0, 1)]
    for bad in ("", "f(", "f(a", "f(a))", "f(,a)", "f(a)b"):
        with pytest.raises(ValueError, match=r"expression|bracket"):
            compute.parse(bad)


def test_every_published_expression_can_be_drawn():
    found = json.loads((PUBLIC / "discovery/discovered_expressions.json").read_text())
    for e in found["expressions"]:
        nodes, edges = compute.tree_layout(compute.parse(e["definition"]))
        assert len(nodes) == e["nodes"] == len(edges) + 1
