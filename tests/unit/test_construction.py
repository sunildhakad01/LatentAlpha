"""Portfolio weights: ranking, caps, optimiser limits and fallbacks."""

import numpy as np
import pytest

from latentalpha.portfolio.construction import (
    Limits,
    capped,
    covariance,
    equal_slots,
    long_short,
    minimum_variance,
    ranked,
)

RNG = np.random.default_rng(0)
RETURNS = RNG.normal(0, 1, (20, 300)) * np.linspace(0.005, 0.03, 20)[:, None]
RETURNS += RNG.normal(0, 0.01, 300)
RISK = covariance(RETURNS, 200)
FALLBACK = np.full(20, 0.05)
FULL = Limits(0.10, (1, 1), (1, 1))


def test_ranking_skips_the_ineligible_and_breaks_ties_by_position():
    scores = np.array([1.0, 3.0, np.nan, 3.0, 9.0])
    eligible = np.array([True, True, True, True, False])
    assert ranked(scores, eligible).tolist() == [1, 3, 0]


def test_empty_slots_stay_in_cash():
    assert equal_slots(5, np.array([3, 1]), 4).tolist() == [0, 0.25, 0, 0.25, 0]


def test_cap_shares_the_excess_in_proportion():
    weights = capped(np.array([6.0, 2.0, 1.0, 1.0]), 1.0, 0.4)
    np.testing.assert_allclose(weights, [0.4, 0.3, 0.15, 0.15])
    np.testing.assert_allclose(capped(np.ones(5), 1.0, 0.1), 0.1)  # half stays in cash
    assert capped(np.array([]), 1.0, 0.1).size == 0


def test_long_short_is_neutral_and_never_holds_a_stock_twice():
    weights = long_short(10, np.arange(10), 3, 0.5, 0.5)
    assert weights.sum() == pytest.approx(0)
    assert np.abs(weights).sum() == pytest.approx(1)
    assert (weights[:3] > 0).all()
    assert (weights[-3:] < 0).all()
    few = long_short(10, np.array([4, 2, 7]), 3, 0.5, 0.5)
    assert np.nonzero(few)[0].tolist() == [4, 7]
    assert not long_short(3, np.array([1]), 2, 0.5, 0.5).any()


def test_minimum_variance_meets_its_limits_and_beats_equal_weights():
    found = minimum_variance(RISK, np.ones(20), FULL, FALLBACK)
    assert found.optimal
    w = found.weights
    assert w.sum() == pytest.approx(1, abs=1e-5)
    assert w.min() >= 0
    assert w.max() <= 0.10
    assert w @ RISK @ w < FALLBACK @ RISK @ FALLBACK
    again = minimum_variance(RISK, np.ones(20), FULL, FALLBACK)
    np.testing.assert_array_equal(w, again.weights)


def test_turnover_limit_binds():
    before = np.where(np.arange(20) >= 10, 0.1, 0.0)  # all in the riskiest half
    limits = Limits(0.10, (1, 1), (1, 1), max_turnover=0.4)
    found = minimum_variance(RISK, np.ones(20), limits, FALLBACK, previous=before)
    assert found.optimal
    assert np.abs(found.weights - before).sum() == pytest.approx(0.4, abs=1e-4)
    # Dropped securities already use up the whole allowance.
    stuck = minimum_variance(RISK, np.ones(20), limits, FALLBACK, previous=before, exits=0.5)
    assert not stuck.optimal
    np.testing.assert_array_equal(stuck.weights, FALLBACK)


def test_beta_and_exposure_limits_for_long_short():
    sides = np.repeat([1.0, -1.0], 10)
    betas = np.concatenate([np.linspace(0.8, 1.6, 10), np.linspace(0.6, 1.4, 10)])
    limits = Limits(0.10, (1, 1), (0, 0), max_beta=0.01)
    found = minimum_variance(RISK, sides, limits, 0.05 * sides, betas=betas)
    assert found.optimal
    assert found.weights.sum() == pytest.approx(0, abs=1e-4)
    assert np.abs(found.weights).sum() == pytest.approx(1, abs=1e-4)
    assert abs(betas @ found.weights) <= 0.011
    assert (found.weights * sides >= 0).all()


@pytest.mark.parametrize(
    ("risk", "limits", "betas", "reason"),
    [
        (None, FULL, None, "too little return history"),
        (RISK, Limits(0.04, (1, 1), (1, 1)), None, "infeasible"),
        (RISK, Limits(0.1, (1, 1), (1, 1), max_beta=0.0), None, "beta unavailable"),
        (RISK, Limits(0.1, (1, 1), (1, 1), max_beta=0.0), np.ones(20), "infeasible"),
    ],
)
def test_fallback_is_used_with_its_reason(risk, limits, betas, reason):
    found = minimum_variance(risk, np.ones(20), limits, FALLBACK, betas=betas)
    assert found.status == reason
    np.testing.assert_array_equal(found.weights, FALLBACK)


def test_covariance_drops_incomplete_sessions_and_can_refuse():
    gaps = RETURNS.copy()
    gaps[3, :50] = np.nan
    np.testing.assert_allclose(covariance(gaps, 200), covariance(RETURNS[:, 50:], 200))
    assert covariance(gaps, 251) is None
