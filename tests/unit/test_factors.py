"""Factor arithmetic against independent references and hand-worked cases."""

import math

import numpy as np
import polars as pl
import pytest
from factor_data import altered, noise_market
from scipy import stats

from latentalpha.factors import panel as p
from latentalpha.factors.labels import forward_labels
from latentalpha.factors.registry import REGISTRY, factors_for
from latentalpha.factors.transforms import (
    fill_neutral,
    masked,
    percentile_rank,
    robust_zscore,
    winsorise,
)

M = noise_market()
T = 300
FACTORS = {f.id: f for f in REGISTRY}


def value(factor, security=0, market=M):
    return FACTORS[factor].compute(market)[security, T]


def window(name, n, security=0, end=T):
    return getattr(M, name)[security, end - n + 1 : end + 1]


def test_registry_is_complete_and_unique():
    assert len(REGISTRY) == len(FACTORS) == 60
    assert len(factors_for(60)) == 60
    assert len(factors_for(20)) == 20
    assert {f.family for f in factors_for(20)} == {f.family for f in REGISTRY}
    assert all(f.definition and f.rationale and f.lookback > 0 for f in REGISTRY)
    assert {f.expected_sign for f in REGISTRY} <= {-1, 0, 1}
    with pytest.raises(ValueError, match="no registered set"):
        factors_for(7)


def test_price_factors_match_direct_formulas():
    c, r = M.close[0], M.returns[0]
    sd = r[T - 59 : T + 1].std(ddof=1)
    beta = np.polyfit(M.market_returns[0, T - 119 : T + 1], r[T - 119 : T + 1], 1)[0]
    market = M.market_close
    expected = {
        "mom_20": c[T] / c[T - 20] - 1,
        "mom_252_21": c[T - 21] / c[T - 252] - 1,
        "madev_50": c[T] / window("close", 50).mean() - 1,
        "resmom_60": c[T] / c[T - 60] - 1 - beta * (market[T] / market[T - 60] - 1),
        "ramom_60": (c[T] / c[T - 60] - 1) / (sd * math.sqrt(60)),
        "high_252": c[T] / window("high", 252).max() - 1,
        "rev_1": -r[T],
        "retz_60": (r[T] - r[T - 59 : T + 1].mean()) / sd,
        "bbpos_20": (c[T] - window("close", 20).mean()) / (2 * window("close", 20).std(ddof=1)),
    }
    for name, answer in expected.items():
        assert value(name) == pytest.approx(answer), name


def test_volatility_factors_match_direct_formulas():
    r = M.returns[0]
    o, h, lo, c = (window(k, 20) for k in ("open", "high", "low", "close"))
    park = math.sqrt((np.log(h / lo) ** 2).mean() / (4 * math.log(2)))
    gk = math.sqrt((0.5 * np.log(h / lo) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2).mean())
    previous = window("close", 14, end=T - 1)
    h14, l14 = window("high", 14), window("low", 14)
    true_range = np.max([h14 - l14, abs(h14 - previous), abs(l14 - previous)], axis=0)
    rolling = [r[t - 9 : t + 1].std(ddof=1) for t in range(T - 59, T + 1)]
    assert value("rvol_20") == pytest.approx(r[T - 19 : T + 1].std(ddof=1))
    downside = np.minimum(r[T - 19 : T + 1], 0)
    assert value("downvol_20") == pytest.approx(math.sqrt((downside**2).mean()))
    assert value("park_20") == pytest.approx(park)
    assert value("gk_20") == pytest.approx(gk)
    assert value("atr_14") == pytest.approx(true_range.mean() / M.close[0, T])
    assert value("volofvol_60") == pytest.approx(np.std(rolling, ddof=1) / np.mean(rolling))


def test_volume_factors_match_direct_formulas():
    r, v = M.returns[0, T - 19 : T + 1], window("volume", 20)
    logs = np.log(v)
    dlog = np.diff(np.log(window("volume", 21)))
    typical = (window("high", 20) + window("low", 20) + window("close", 20)) / 3
    expected = {
        "relvol_1_20": v[-1] / v.mean(),
        "volz_20": (logs[-1] - logs.mean()) / logs.std(ddof=1),
        "voltrend_20": np.polyfit(np.arange(20), logs, 1)[0],
        "pvcorr_20": np.corrcoef(r, dlog)[0, 1],
        "obv_20": (np.sign(r) * v).sum() / v.sum(),
        "amihud_20": math.log((abs(r) / (window("close", 20) * v)).mean()),
        "vwapdev_20": M.close[0, T] / ((typical * v).sum() / v.sum()) - 1,
    }
    for name, answer in expected.items():
        assert value(name) == pytest.approx(answer), name


def test_statistical_factors_match_scipy():
    r, x = M.returns[0], M.market_returns[0]
    ours, bench = r[T - 59 : T + 1], x[T - 59 : T + 1]
    fit = stats.linregress(bench, ours)
    residual = ours - fit.intercept - fit.slope * bench
    links = [np.corrcoef(r[t - 19 : t + 1], x[t - 19 : t + 1])[0, 1] for t in range(T - 59, T + 1)]
    assert value("skew_60") == pytest.approx(stats.skew(ours))
    assert value("kurt_60") == pytest.approx(stats.kurtosis(ours))
    assert value("beta_60") == pytest.approx(fit.slope)
    assert value("idiovol_60") == pytest.approx(residual.std())
    assert value("acf1_60") == pytest.approx(np.corrcoef(ours, r[T - 60 : T])[0, 1])
    assert value("corrinstab_60") == pytest.approx(np.std(links, ddof=1))


def test_rsi_on_a_hand_worked_window():
    def edit(name, x):
        if name == "close":
            # Seven returns: four gains of 10% and three losses of 10%.
            x[0, T - 7 : T + 1] = 100 * np.cumprod([1, 1.1, 0.9, 1.1, 0.9, 1.1, 0.9, 1.1])

    assert value("rsi_7", market=altered(M, edit)) == pytest.approx(100 * 4 / 7)


def test_missing_sessions_are_neither_filled_nor_bridged():
    def gap(count):
        def edit(name, x):
            if not name.startswith("market"):
                x[0, T - 10 : T - 10 + count] = np.nan

        return altered(M, edit)

    one = gap(1)
    # One missing price removes two returns: 18 of 20 remain, which is just enough.
    assert np.isfinite(value("rvol_20", market=one))
    assert np.isnan(value("rvol_20", market=gap(2)))
    assert np.isnan(one.returns[0, T - 10 : T - 8]).all()
    assert np.isnan(value("mom_10", market=one))


def test_constant_prices_give_no_value_rather_than_infinity():
    def edit(name, x):
        if name in ("open", "high", "low", "close"):
            x[0] = 10.0

    flat = altered(M, edit)
    for factor in REGISTRY:
        assert not np.isinf(factor.compute(flat)).any(), factor.id
    assert np.isnan(value("ramom_20", market=flat))
    assert np.isnan(value("bbpos_20", market=flat))


def test_long_tables_pivot_by_security_and_date():
    dates = M.dates[:4]
    rows = [("a", 0, 1.0), ("a", 2, 3.0), ("b", 1, 20.0), ("b", 3, 40.0), ("z", 0, 9.0)]
    panel = pl.DataFrame(
        [(s, dates[d], *[v] * 4, 100) for s, d, v in rows],
        schema=["security_id", "session_date", *p.FIELDS],
        orient="row",
    )
    universe = pl.DataFrame(
        [("a", dates[1], dates[2]), ("b", dates[0], dates[0]), ("b", dates[2], dates[3])],
        schema=["security_id", "effective_from", "effective_to"],
        orient="row",
    )
    m = p.from_frames(panel.sample(fraction=1, shuffle=True, seed=3), universe, panel[:1], dates)
    nan = np.nan
    np.testing.assert_array_equal(m.close, [[1, nan, 3, nan], [nan, 20, nan, 40]])
    assert m.member.tolist() == [[False, True, True, False], [True, False, True, True]]
    np.testing.assert_array_equal(m.market_open, [1, nan, nan, nan])


def test_cross_sectional_transforms_work_one_session_at_a_time():
    x = np.array([[1.0, 5], [2, 5], [2, np.nan], [100, 7], [np.nan, 6]])
    expected = [[0.125, 0.25], [0.5, 0.25], [0.5, np.nan], [0.875, 0.875], [np.nan, 0.625]]
    np.testing.assert_allclose(percentile_rank(x), expected)
    wide = np.column_stack([np.arange(101.0), 1000 * np.arange(101.0)])
    clipped = winsorise(wide, 0.05)
    assert clipped.min(axis=0).tolist() == [5, 5000]
    assert clipped.max(axis=0).tolist() == [95, 95000]
    z = robust_zscore(np.array([[1.0], [2], [3], [4], [100]]))
    np.testing.assert_allclose(z[:, 0], np.array([-2, -1, 0, 1, 97]) / 1.4826)
    member = np.array([[True], [False], [True]])
    score = masked(np.array([[1.0], [2], [np.nan]]), member)
    np.testing.assert_array_equal(fill_neutral(score, member), [[1], [np.nan], [0]])
    assert np.isnan(robust_zscore(np.full((3, 1), 4.0))).all()


def test_relevance_has_five_even_levels_and_excess_removes_the_benchmark():
    label = forward_labels(M, 5)
    assert np.bincount(label.relevance[:, T]).tolist() == [6] * 5
    best = np.argmax(label.forward[:, T])
    assert label.relevance[best, T] == 4
    market = M.market_open[T + 6] / M.market_open[T + 1] - 1
    np.testing.assert_allclose(label.excess[:, T], label.forward[:, T] - market)
    with pytest.raises(ValueError, match="at least one"):
        forward_labels(M, 5, entry_lag=0)
