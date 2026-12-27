"""The whole portfolio experiment on synthetic noise."""

import json

import numpy as np
import polars as pl
import pytest
from factor_data import modelling_data, modelling_market
from factor_french import write_noise_factors

from latentalpha.backtesting import experiment
from latentalpha.backtesting.engine import simulate
from latentalpha.config import load_portfolio_config
from latentalpha.portfolio.signals import SIGNALS, score_members

DATA, RESEARCH = modelling_data()
MARKET = modelling_market()
CONFIG = load_portfolio_config("configs/portfolio.yaml").model_copy(
    update={"long_only_names": (4, 8), "risk_adjusted_names": 12, "long_short_names": 6}
)
PARAMS = {
    "ridge": {"alpha": 100.0},
    "lgbm_regressor_tuned": {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1},
}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = write_noise_factors(tmp_path_factory.mktemp("french"), MARKET.dates)
    scores = score_members(MARKET, DATA, RESEARCH, PARAMS, "negate(rev_1)")
    return experiment.run_experiment(
        MARKET, DATA, scores, folder, RESEARCH, CONFIG, earlier_trials=100
    )


def test_every_portfolio_covers_the_same_sessions(result):
    assert len(result["tried"]) == len(SIGNALS) * 6
    lengths = {len(b.equity) for k, b in result["books"].items() if k[1] != "securities"}
    assert lengths == {len(result["dates"])}
    assert result["dates"][0] == MARKET.dates[result["schedule"][0][1]]
    assert result["dates"][-1] == MARKET.dates[-1]


def test_limits_hold_at_every_rebalance(result):
    for name, plan in result["plans"].items():
        for weights in plan.targets.values():
            net, gross = weights.sum(), np.abs(weights).sum()
            if "long_short" in name:
                assert abs(net) < 1e-4, name
                assert gross <= 1 + 1e-4, name
            else:
                assert weights.min() >= 0, name
                assert net <= 1 + 1e-4, name
            if "volatility" in name or "variance" in name:
                assert weights.max() <= CONFIG.max_weight + 1e-9, name


def test_higher_costs_never_help(result):
    for name in result["names"]:
        ends = [result["books"][name, b].equity[-1] for b in CONFIG.costs.one_way_bps]
        assert ends == sorted(ends, reverse=True), name


def test_benchmark_is_the_plain_buy_and_hold_return(result):
    first = result["schedule"][0][1]
    expected = MARKET.market_close[-1] / MARKET.market_open[first]
    assert result["books"]["spy", 0].equity[-1] / CONFIG.initial_capital == pytest.approx(expected)


def test_the_choice_follows_the_rule(result):
    options = [n for n in result["tried"] if n.startswith("momentum") and "long_short" not in n]
    best = max(options, key=lambda n: result["risk"][n]["sharpe"])
    assert result["selected"] == best


def test_restricting_to_held_securities_changes_nothing(result):
    plan = result["plans"]["ridge|top_10"]
    full = simulate(
        MARKET.open,
        MARKET.close,
        plan.targets,
        experiment.charges(CONFIG, 10),
        capital=CONFIG.initial_capital,
        start=result["schedule"][0][1],
    )
    np.testing.assert_allclose(full.equity, result["books"]["ridge|top_10", 10].equity)


def test_outputs_agree_and_public_files_hold_no_security_data(result, tmp_path):
    experiment.write_local(MARKET, result, CONFIG, tmp_path)
    trades = pl.read_parquet(tmp_path / "trades.parquet")
    weights = pl.read_parquet(tmp_path / "portfolio_weights.parquet")
    curves = pl.read_parquet(tmp_path / "equity_curves.parquet")
    assert (trades["execution_date"] > trades["decision_date"]).all()
    paid = trades.group_by("portfolio").agg(pl.col("cost").sum()).sort("portfolio")
    booked = (
        curves.filter(pl.col("portfolio") != "spy")
        .group_by("portfolio")
        .agg(pl.col("transaction_costs").sum())
        .sort("portfolio")
    )
    np.testing.assert_allclose(paid["cost"], booked["transaction_costs"])
    assert weights["executed_weight"].abs().max() <= 1 + 1e-9

    public = tmp_path / "public"
    run = {"run_seconds": 1.0, "peak_rss_mb": 1, "last_session_loaded": "x"}
    experiment.write_public(result, RESEARCH, CONFIG, public, run)
    published = pl.read_parquet(public / "equity_curves.parquet")
    assert "spy" not in published["portfolio"].unique()
    for path in public.glob("*.parquet"):
        assert "security_id" not in pl.read_parquet_schema(path)
    for name in ("risk_metrics", "factor_attribution"):
        assert "spy" in json.loads((public / f"{name}.json").read_text())["portfolios"]
    report = (public / "portfolio_report.md").read_text()
    for phrase in ("survivorship bias", "not historical orders", "theoretical only"):
        assert phrase in report
