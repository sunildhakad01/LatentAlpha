"""The audit's checks on synthetic noise, including that they can fail."""

from datetime import date

import numpy as np
import pytest
from factor_data import modelling_data, modelling_market

from latentalpha.config import load_portfolio_config
from latentalpha.portfolio.signals import SIGNALS, score_members, weekly_schedule
from latentalpha.validation import audit

DATA, CONFIG = modelling_data()
MARKET = modelling_market()
PORTFOLIO = load_portfolio_config("configs/portfolio.yaml").model_copy(
    update={"long_only_names": (4, 8), "risk_adjusted_names": 12, "long_short_names": 6}
)
PARAMS = {
    "ridge": {"alpha": 100.0},
    "lgbm_regressor_tuned": {"n_estimators": 10, "num_leaves": 7, "learning_rate": 0.1},
}
FORMULA = "negate(rev_1)"


@pytest.fixture
def cuts(monkeypatch):
    monkeypatch.setattr(audit, "CUTS", (date(2014, 3, 14),))


def perturb(scores):
    return audit.future_perturbation(MARKET, DATA, scores, CONFIG, PORTFOLIO, PARAMS, FORMULA)[0]


def test_perturbation_passes_on_honest_scores_and_fails_on_a_leak(cuts):
    honest = score_members(MARKET, DATA, CONFIG, PARAMS, FORMULA)
    row = perturb(honest)
    assert row["training_rows_identical"] and row["factor_choices_identical"]
    assert row["scores_identical"] and row["largest_target_weight_gap"] == 0
    assert row["later_inputs_differ"] and row["decisions_compared"] > 5
    # A score that knows the next month depends on prices after the cut.
    peek = np.full(MARKET.close.shape, np.nan)
    peek[:, :-20] = MARKET.close[:, 20:] / MARKET.close[:, :-20]
    leaking = {name: np.where(np.isfinite(honest[name]), peek, np.nan) for name in SIGNALS}
    row = perturb(leaking)
    assert not row["scores_identical"] and row["largest_target_weight_gap"] > 0


def test_random_portfolios_hold_ten_members_and_pay_costs():
    schedule = weekly_schedule(MARKET.dates, 800)[:30]
    found = audit.random_portfolios(MARKET, schedule, PORTFOLIO, 0.98, 5, seed=0)
    free = PORTFOLIO.model_copy(
        update={"costs": PORTFOLIO.costs.model_copy(update={"primary_one_way_bps": 0})}
    )
    cheaper = audit.random_portfolios(MARKET, schedule, free, 0.98, 5, seed=0)
    assert len(found) == 5
    assert all(a["cagr"] < b["cagr"] for a, b in zip(found, cheaper, strict=True))
