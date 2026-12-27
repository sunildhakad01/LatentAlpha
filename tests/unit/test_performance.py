"""Metrics, attribution and overfitting measures on invented series."""

import math

import numpy as np
import pytest
import statsmodels.api as sm

from latentalpha.backtesting import attribution, metrics
from latentalpha.statistics import overfitting, regimes

RNG = np.random.default_rng(0)
NOISE = RNG.normal(0.0004, 0.01, 1000)
ZERO = np.zeros(1000)


def test_measures_match_their_definitions():
    rf = np.full(1000, 0.0001)
    got = metrics.summarise(NOISE, rf, market=NOISE / 2, benchmark=ZERO)
    excess = NOISE - rf
    wealth = np.cumprod(1 + NOISE)
    peak = np.maximum.accumulate(np.concatenate([[1], wealth]))[1:]
    assert got["cumulative_return"] == pytest.approx(wealth[-1] - 1)
    assert got["cagr"] == pytest.approx(wealth[-1] ** (252 / 1000) - 1)
    assert got["annual_volatility"] == pytest.approx(NOISE.std(ddof=1) * math.sqrt(252))
    assert got["sharpe"] == pytest.approx(excess.mean() / excess.std(ddof=1) * math.sqrt(252))
    downside = math.sqrt((np.minimum(excess, 0) ** 2).mean())
    assert got["sortino"] == pytest.approx(excess.mean() / downside * math.sqrt(252))
    assert got["max_drawdown"] == pytest.approx((wealth / peak - 1).min())
    assert got["calmar"] == pytest.approx(got["cagr"] / -got["max_drawdown"])
    assert got["information_ratio"] == pytest.approx(
        NOISE.mean() / NOISE.std(ddof=1) * math.sqrt(252)
    )
    assert got["beta"] == pytest.approx(2)
    worst = np.sort(NOISE)[:50]
    assert got["var_95"] == pytest.approx(-np.quantile(NOISE, 0.05))
    assert got["cvar_95"] == pytest.approx(-worst.mean())
    assert got["cvar_95"] > got["var_95"] > 0


def test_a_first_day_loss_is_a_drawdown():
    assert metrics.drawdown(np.array([-0.5, 0.2])) == pytest.approx(-0.5)


def test_undefined_measures_are_none():
    flat = metrics.summarise(ZERO, ZERO, market=ZERO, benchmark=ZERO)
    for name in ("sharpe", "sortino", "calmar", "information_ratio", "beta"):
        assert flat[name] is None, name
    assert flat["max_drawdown"] == 0
    few = metrics.summarise(NOISE[:10], ZERO[:10], benchmark=ZERO[:10])
    for name in ("cagr", "annual_volatility", "sharpe", "var_95", "information_ratio"):
        assert few[name] is None, name
    assert few["cumulative_return"] is not None
    ruined = np.concatenate([NOISE[:500], [-1.5], ZERO[:499]])
    lost = metrics.summarise(ruined, ZERO)
    assert (lost["cumulative_return"], lost["cagr"], lost["max_drawdown"]) == (-1, None, -1)


def test_misaligned_or_incomplete_series_are_refused():
    with pytest.raises(ValueError, match="aligned"):
        metrics.summarise(NOISE, ZERO, benchmark=ZERO[1:])
    with pytest.raises(ValueError, match="complete"):
        metrics.summarise(np.where(NOISE > 0.02, np.nan, NOISE), ZERO)
    with pytest.raises(ValueError, match="aligned"):
        attribution.regress(NOISE, np.zeros((999, 1)), ("a",))


def test_attribution_recovers_known_exposures():
    factors = RNG.normal(0, 0.01, (1000, 3))
    excess = 0.0002 + factors @ [1.2, -0.4, 0.3] + RNG.normal(0, 0.001, 1000)
    got = attribution.regress(excess, factors, attribution.THREE_FACTORS)
    assert got["betas"]["mkt_rf"]["beta"] == pytest.approx(1.2, abs=0.02)
    assert got["betas"]["smb"]["beta"] == pytest.approx(-0.4, abs=0.02)
    assert got["alpha_annual"] == pytest.approx(0.0002 * 252, abs=0.02)
    lags = got["hac_lags"]
    fit = sm.OLS(excess, sm.add_constant(factors)).fit()
    robust = fit.get_robustcov_results("HAC", maxlags=lags, use_correction=True)
    assert got["alpha_t"] == pytest.approx(robust.tvalues[0])


def test_alpha_shortfall_is_the_return_explained_by_factors():
    factors = RNG.normal(0.001, 0.005, (800, 1))
    excess = 0.0001 + factors[:, 0]
    got = attribution.alpha_shortfall(excess, excess, factors, seed=0, draws=200)
    assert got["difference"] == pytest.approx(-factors.mean() * 252)
    assert got["ci_low"] < got["difference"] < got["ci_high"] < 0


def test_overfitting_is_half_for_noise_and_near_zero_for_real_skill():
    noise = np.random.default_rng(5).normal(0, 0.01, (1000, 40))
    chance = np.mean(
        [
            overfitting.probability_of_overfitting(
                np.random.default_rng(s).normal(0, 0.01, (480, 10)), blocks=8
            )["probability"]
            for s in range(40)
        ]
    )
    assert chance == pytest.approx(0.5, abs=0.12)
    noise[:, 7] += 0.004
    skilled = overfitting.probability_of_overfitting(noise)
    assert skilled["probability"] < 0.01
    assert skilled["splits"] == math.comb(16, 8)
    same = np.repeat(noise[:, :1], 4, axis=1)
    assert overfitting.probability_of_overfitting(same)["probability"] == 0.5


def test_more_trials_raise_the_bar():
    trials = np.random.default_rng(1).normal(0, 0.03, 24)
    few, many = (overfitting.deflated_sharpe(NOISE, trials, n) for n in (24, 2000))
    assert many["luck_threshold_annual"] > few["luck_threshold_annual"] > 0
    assert many["probability"] < few["probability"]
    # The expected maximum of 24 standard normals is about 1.95.
    spread = trials.std(ddof=1) * math.sqrt(252)
    assert few["luck_threshold_annual"] / spread == pytest.approx(1.95, abs=0.05)


def test_regime_and_horizon_tests_find_planted_differences_and_rarely_cry_wolf():
    turbulent = np.arange(900) % 300 < 100
    alarms = np.zeros(2)
    for seed in range(100):
        rng = np.random.default_rng(seed)
        ics = {h: rng.normal(0.02, 0.1, 900) for h in (5, 10, 20)}
        alarms += [
            regimes.regime_test(ics[5], turbulent, 5)["p"] < 0.01,
            regimes.horizon_test(ics)["p"] < 0.01,
        ]
    assert alarms.max() <= 8
    assert regimes.regime_test(ics[5] + 0.05 * turbulent, turbulent, 5)["p"] < 0.001
    assert regimes.horizon_test(ics | {20: ics[20] + 0.06})["p"] < 0.001
    assert regimes.regime_test(ics[5], np.zeros(900, dtype=bool), 5)["p"] is None
