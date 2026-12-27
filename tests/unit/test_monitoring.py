"""Decay, drift, regimes and lifecycle rules on hand-made or random numbers."""

from datetime import date, timedelta

import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from latentalpha.config import load_monitoring_config
from latentalpha.monitoring import decay, drift, lifecycle, regimes

SETTINGS = load_monitoring_config("configs/monitoring.yaml")
DRIFT, RULES, REGIMES = SETTINGS.drift, SETTINGS.lifecycle, SETTINGS.regimes
RNG = np.random.default_rng(3)


# Decay


def test_an_ic_appears_only_when_its_label_is_complete():
    ic = np.arange(12.0)
    seen = decay.known(ic, horizon=5, entry_lag=1)
    assert np.isnan(seen[:6]).all()
    np.testing.assert_array_equal(seen[6:], ic[:6])


def test_rolling_mean_and_ratio():
    ic = np.array([0.1, 0.3, 0.2, 0.4])
    mean, ratio = decay.rolling(ic, 2)
    np.testing.assert_allclose(mean[1:], [0.2, 0.25, 0.3])
    assert ratio[1] == pytest.approx(0.2 / np.std([0.1, 0.3], ddof=1))
    assert np.isnan(mean[0])
    assert np.isnan(decay.rolling(np.ones(5), 3)[1]).all()  # no variation, no ratio


def test_a_window_with_too_many_gaps_is_empty():
    ic = np.ones(200)
    ic[50:62] = np.nan
    mean = decay.rolling(ic, 63)[0]
    assert np.isnan(mean[70]) and np.isfinite(mean[49 + 63 + 12])


def test_autocorrelation_of_a_fixed_and_a_reversed_ranking():
    column = np.arange(30.0)[:, None]
    fixed = np.tile(column, 4)
    np.testing.assert_allclose(decay.autocorrelation(fixed, 1)[1:], 1)
    flipping = np.hstack([column, -column, column, -column])
    np.testing.assert_allclose(decay.autocorrelation(flipping, 1)[1:], -1)
    np.testing.assert_allclose(decay.autocorrelation(flipping, 2)[2:], 1)


def test_sign_changes_use_separate_windows():
    ic = np.repeat([1.0, -1.0, -1.0, 1.0], 10)
    assert decay.sign_changes(ic, 10) == (2, 3)
    assert decay.sign_changes(ic, 40) == (0, 0)


def test_trend_finds_a_planted_decline_and_leaves_noise_alone():
    noise = RNG.normal(0, 0.1, 2000)
    line = np.linspace(0.1, -0.1, 2000)
    found = decay.trend(noise + line, 5)
    assert found["t"] < -5 and found["first_half"] > 0 > found["second_half"]
    assert found["slope_per_year"] == pytest.approx(-0.2 / (2000 / 252), rel=0.2)
    assert abs(decay.trend(noise, 5)["t"]) < 3


def test_correlation_changes_compare_with_earlier_sessions_only():
    """Two factors are unrelated for 300 sessions, then identical."""
    session = np.repeat(np.arange(600), 20)
    scores = RNG.random((3, len(session)))
    late = session >= 252 + 126
    scores[1, late] = scores[0, late]
    rows = decay.correlation_changes(scores, session, 126, 0.2, 0, 599)
    assert [r["start"] for r in rows] == [252, 378]
    assert rows[0]["share_above_threshold"] == 0
    assert rows[1]["pair"] == (0, 1) and rows[1]["pair_now"] == pytest.approx(1)
    assert abs(rows[1]["pair_before"]) < 0.1


# Drift


def test_psi_by_hand():
    found = drift.psi(np.array([0.5, 0.5]), np.array([0.25, 0.75]), 1e-4)
    assert found == pytest.approx((0.25 - 0.5) * np.log(0.5) + 0.25 * np.log(1.5))
    assert drift.psi(np.array([0.5, 0.5]), np.array([0.5, 0.5]), 1e-4) == 0
    assert np.isfinite(drift.psi(np.array([0.5, 0.5]), np.array([1.0, 0.0]), 1e-4))


def test_distances_react_to_a_shift_and_not_to_its_absence():
    base = drift.reference(RNG.normal(0, 1, 50_000), DRIFT)
    same = drift.compare(base, RNG.normal(0, 1, 10_000), DRIFT)
    moved = drift.compare(base, RNG.normal(1, 1, 10_000), DRIFT)
    assert same["psi"] < 0.01 and same["wasserstein"] < 0.03
    assert moved["psi"] > 0.5
    # Moving a distribution by d gives a distance of d; a normal IQR is 1.349.
    assert moved["wasserstein"] == pytest.approx(1 / 1.349, rel=0.05)


def test_quantile_grid_agrees_with_the_exact_distance():
    a, b = RNG.normal(0, 1, 20_000), RNG.normal(0.3, 1.5, 5_000)
    base = drift.reference(a, DRIFT)
    exact = wasserstein_distance(a, b) / base.scale
    assert drift.compare(base, b, DRIFT)["wasserstein"] == pytest.approx(exact, rel=0.01)


def test_missing_values_are_reported_and_do_not_enter_a_distance():
    values = RNG.normal(0, 1, 10_000)
    base = drift.reference(values, DRIFT)
    half = values.copy()
    half[::2] = np.nan
    row = drift.compare(base, half, DRIFT)
    assert row["missing_share"] == 0.5 and row["psi"] < 0.01
    assert drift.warning(row | {"usual_psi": 0.1, "usual_wasserstein": 0.1}, DRIFT)
    nothing = drift.compare(base, np.full(500, np.nan), DRIFT)
    assert nothing["status"] == "no_data" and nothing["psi"] is None
    assert drift.reference(np.array([]), DRIFT).status == "no_data"
    unknown = drift.compare(drift.reference(np.full(500, np.nan), DRIFT), values, DRIFT)
    assert unknown["status"] == "no_reference" and unknown["psi"] is None


def test_constant_values_have_a_status_instead_of_a_number():
    flat = drift.reference(np.full(500, 2.0), DRIFT)
    same = drift.compare(flat, np.full(200, 2.0), DRIFT)
    assert same["status"] == "constant" and same["psi"] is None
    assert not drift.warning(same | {"usual_psi": None}, DRIFT)
    changed = drift.compare(flat, RNG.normal(2, 1, 200), DRIFT)
    assert changed["status"] == "constant_reference_changed"
    assert drift.warning(changed | {"usual_psi": None}, DRIFT)
    stuck = drift.compare(drift.reference(RNG.normal(0, 1, 999), DRIFT), np.zeros(200), DRIFT)
    assert stuck["status"] == "constant_now" and stuck["psi"] > 1


def test_heavily_tied_values_merge_bins():
    """More than half the values are zero, so several bin edges coincide."""
    values = np.where(RNG.random(5000) < 0.6, 0.0, RNG.random(5000))
    base = drift.reference(values, DRIFT)
    assert len(base.edges) < DRIFT.bins - 1
    assert base.shares.sum() == pytest.approx(1)
    assert drift.compare(base, values, DRIFT)["psi"] == 0


def test_a_warning_needs_more_than_the_rule_of_thumb():
    row = {"status": "ok", "missing_share": 0.0, "missing_reference": 0.0, "psi": 0.4}
    assert drift.warning(row | {"usual_psi": 0.3}, DRIFT)
    assert not drift.warning(row | {"usual_psi": 0.6}, DRIFT)
    assert not drift.warning(row | {"usual_psi": None}, DRIFT)


# Regimes


def market(returns):
    return 100 * np.exp(np.cumsum(returns))


def test_each_regime_is_recognised():
    quiet = np.tile([0.005, -0.005], 300)
    up, down = quiet + 0.002, quiet - 0.002
    assert regimes.classify(market(up), REGIMES)["regime"][-1] == "bullish"
    assert regimes.classify(market(down), REGIMES)["regime"][-1] == "bearish"
    assert regimes.classify(market(quiet), REGIMES)["regime"][-1] == "sideways"
    stormy = np.concatenate([up, np.tile([0.03, -0.03], 15)])
    found = regimes.classify(market(stormy), REGIMES)["regime"]
    assert found[-1] == "high_volatility"
    assert set(found[:252]) == {"unknown"}


def test_the_percentile_leaves_out_the_day_itself_and_forgets_old_days():
    series = np.array([5.0, 1.0, 2.0, 3.0, 4.0])
    found = regimes.trailing_percentile(series, 3, 2)
    assert np.isnan(found[:2]).all()
    np.testing.assert_allclose(found[2:], [0.5, 2 / 3, 1.0])


def test_regime_performance_recovers_planted_means():
    regime = np.array((["bullish"] * 100 + ["sideways"] * 100) * 5)
    ic = np.where(regime == "bullish", 0.1, 0.0) + RNG.normal(0, 0.05, 1000)
    found = regimes.performance(ic, regime, 5)
    assert found["regimes"]["bullish"]["mean_ic"] == pytest.approx(0.1, abs=0.01)
    assert found["regimes"]["bullish"]["episodes"] == 5
    assert found["regimes"]["bullish"]["enough"]
    assert found["regimes"]["bearish"] == {
        "sessions": 0, "episodes": 0, "mean_ic": None, "t": None, "enough": False
    }  # fmt: skip
    assert found["equal_p"] < 0.001


def test_episodes_are_counted_where_ics_exist():
    regime = np.array((["bullish"] * 50 + ["sideways"] * 50) * 6)
    ic = np.full(600, np.nan)
    ic[:200] = RNG.normal(0, 0.1, 200)
    assert regimes.performance(ic, regime, 5)["regimes"]["bullish"]["episodes"] == 2


def test_the_placebo_separates_a_planted_regime_effect_from_noise():
    regime = np.repeat(RNG.choice(["bullish", "sideways"], 60), 30)
    noise = RNG.normal(0, 0.1, (8, len(regime)))
    planted = noise + 0.1 * (regime == "bullish")
    real = regimes.placebo(planted, regime, 5, shifts=30)
    assert real["significant_after_correction"] == 8
    assert real["share_of_placebos_with_as_many"] < 0.1
    assert (real["factor_p"] < 0.1).all()
    assert regimes.placebo(noise, regime, 5, shifts=30)["placebo_median"] <= 1


# Lifecycle


def test_freshness_counts_exchange_sessions():
    friday = date(2014, 7, 3)  # followed by a holiday and a weekend
    assert not lifecycle.freshness(friday, date(2014, 7, 6), 1.0, RULES)["warning"]
    late = lifecycle.freshness(friday, date(2014, 7, 8), 1.0, RULES)
    assert late["age_sessions"] == 2 and late["warning"]
    assert lifecycle.freshness(friday, friday, 0.5, RULES)["warning"]
    with pytest.raises(ValueError, match="newer"):
        lifecycle.freshness(friday, date(2014, 7, 1), 1.0, RULES)


def test_sustained_needs_consecutive_flags():
    flags = [True, True, False, True, True, True, True]
    np.testing.assert_array_equal(
        lifecycle.sustained(flags, 3), [False, False, False, False, False, True, True]
    )
    assert not lifecycle.sustained([True], 3).any()


def test_month_ends_leave_out_an_unfinished_month():
    days = [date(2014, 1, 30) + timedelta(days=i) for i in range(40)]
    assert [days[t] for t in lifecycle.month_ends(days)] == [date(2014, 1, 31), date(2014, 2, 28)]


def test_retraining_reasons():
    assert lifecycle.retraining(False, False, False) == []
    assert len(lifecycle.retraining(True, True, True)) == 3


def promote(challenger, incumbent, **change):
    options = {
        "horizon": 5,
        "unused_data": True,
        "tests_passed": True,
        "owner_approved": True,
        "config": RULES,
        "seed": 1,
    }
    return lifecycle.promotion(challenger, incumbent, **options | change)


def test_promotion_needs_every_condition():
    weak = RNG.normal(0, 0.1, 400)
    strong = weak + RNG.normal(0.1, 0.05, 400)
    assert promote(strong, weak)["may_be_promoted"]
    for change in ("unused_data", "tests_passed", "owner_approved"):
        assert not promote(strong, weak, **{change: False})["may_be_promoted"]
    assert not promote(strong[:200], weak[:200])["may_be_promoted"]
    assert not promote(weak, strong)["may_be_promoted"]
    assert not promote(weak, weak)["conditions"]["better_than_selected_model"]


def test_alarm_rates_fall_with_skill():
    rows = lifecycle.alarm_rates(RNG.normal(0, 0.2, 900), (63, 126), 3, seed=1, draws=500)
    rates = [r["alarm_within_four_years"] for r in rows[:4]]
    assert rates == sorted(rates, reverse=True) and rates[0] > 0.4
    assert rows[4]["alarm_within_four_years"] > rates[3]
