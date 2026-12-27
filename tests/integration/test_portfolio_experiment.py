"""The whole portfolio experiment on synthetic noise."""

import json
from datetime import date

import numpy as np
import polars as pl
import pytest
from factor_data import modelling_data, modelling_market
from factor_french import write_noise_factors

from latentalpha.backtesting import attribution, experiment
from latentalpha.backtesting.engine import simulate
from latentalpha.config import load_portfolio_config
from latentalpha.data import french
from latentalpha.portfolio.signals import SIGNALS, score_members

DATA, RESEARCH = modelling_data()
MARKET = modelling_market()
CONFIG = load_portfolio_config("configs/portfolio.yaml").model_copy(
    update={"long_only_names": (4, 8), "risk_adjusted_names": 12, "long_short_names": 6}
)
DIVIDENDS_FROM = date(2014, 3, 11)
PARAMS = {
    "ridge": {"alpha": 100.0},
    "lgbm_regressor_tuned": {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1},
}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = write_noise_factors(tmp_path_factory.mktemp("french"), MARKET.dates)
    scores = score_members(MARKET, DATA, RESEARCH, PARAMS, "negate(rev_1)")
    with pytest.MonkeyPatch.context() as patch:
        # The real date lies before this window, so its handling would go untested.
        patch.setattr(experiment, "DIVIDENDS_REFLECTED_FROM", DIVIDENDS_FROM)
        out = experiment.run_experiment(
            MARKET, DATA, scores, folder, RESEARCH, CONFIG, earlier_trials=100
        )
    return out | {"folder": folder, "scores": scores}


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


def test_attribution_and_comparison_use_the_stated_series(result):
    """Audit finding D4: a forgotten risk-free rate or a shifted window went unnoticed."""
    dates = np.array(result["dates"])
    late = dates >= np.datetime64(DIVIDENDS_FROM)
    table = french.aligned(result["folder"], "ff3_daily", result["dates"])
    factors = table.select(attribution.THREE_FACTORS).to_numpy()[late]
    books, bps = result["books"], CONFIG.costs.primary_one_way_bps
    universe = books["universe_equal_weight", bps].net_returns
    for name in ("ridge|top_10", "symbolic|long_short"):
        net = books[name, bps].net_returns
        excess = (net - table["rf"].to_numpy())[late]
        design = np.column_stack([np.ones(late.sum()), factors])
        alpha = np.linalg.lstsq(design, excess, rcond=None)[0][0] * 252
        found = result["attribution"][name]["three_factor"]
        assert found["observations"] == late.sum()
        assert found["alpha_annual"] == pytest.approx(alpha)
        active = net - universe
        ratio = active.mean() / active.std(ddof=1) * np.sqrt(252)
        assert result["risk"][name]["information_ratio"] == pytest.approx(ratio)


def test_turbulence_is_judged_against_the_training_years_only(result):
    """Audit finding D4. Changing later volatility must not move the threshold."""
    ours = experiment.test_h4(MARKET, DATA, result["scores"], RESEARCH, (5, 10, 20))
    folds = experiment.windows(DATA, RESEARCH)[1]
    returns = np.diff(np.log(MARKET.market_close), prepend=np.nan)
    simple = np.expm1(returns)
    volatility = np.array(
        [simple[t - 62 : t + 1].std(ddof=1) if t >= 63 else np.nan for t in range(len(simple))]
    )
    expected = sum(
        int((volatility[f.validation] > np.nanmedian(volatility[f.train])).sum()) for f in folds
    )
    counted = ours["by_score"]["momentum_12_1"]["regimes"]
    assert abs(counted["turbulent_sessions"] - expected) <= 1


def test_no_eligible_stock_means_cash(result):
    """Audit finding D3: the optimiser crashed instead of holding cash."""
    empty = np.full(MARKET.close.shape, np.nan)
    plans = experiment.plans(MARKET, empty, result["schedule"][:3], CONFIG)
    assert all(not w.any() for p in plans.values() for w in p.targets.values())


def test_published_records_carry_the_survivorship_warning(result, tmp_path):
    """Audit finding D6: rule 6 of the reporting rules, for machine-readable files too."""
    run = {"run_seconds": 1.0, "peak_rss_mb": 1, "last_session_loaded": "x"}
    experiment.write_public(result, RESEARCH, CONFIG, tmp_path, run)
    for name in ("risk_metrics", "factor_attribution"):
        record = json.loads((tmp_path / f"{name}.json").read_text())
        assert "survivorship bias" in record["warning"]
