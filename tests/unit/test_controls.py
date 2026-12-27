"""The controls themselves, on invented markets. Synthetic results describe the software only."""

from datetime import date

import numpy as np
import pytest
from factor_data import modelling_data, modelling_market

from latentalpha.data.calendar import sessions
from latentalpha.models.dataset import build_dataset
from latentalpha.models.estimators import Spec
from latentalpha.models.experiment import PRIMARY_FEATURES, daily, feature_sets, walk_forward
from latentalpha.portfolio.signals import MOMENTUM, SIGNALS, score_members
from latentalpha.statistics import evaluation, inference
from latentalpha.validation import controls

DATA, CONFIG = modelling_data()
MARKET = modelling_market()
SPECS = {
    "ridge": Spec("ridge", {"alpha": 100.0}),
    "lgbm": Spec("lgbm_regressor", {"n_estimators": 40, "num_leaves": 7, "learning_rate": 0.05}),
}


def out_of_sample(data):
    """Pooled daily IC of both models over the yearly validation windows."""
    folds = data.folds(CONFIG.models.validation_years, 21)
    columns = [feature_sets(data, f.train)[PRIMARY_FEATURES] for f in folds]
    held = np.concatenate([f.validation for f in folds])
    return {
        name: daily(data, held, walk_forward(name, spec, data, folds, columns, CONFIG).scores)["ic"]
        for name, spec in SPECS.items()
    }


def invented(strength):
    dates = sessions(date(2010, 1, 4), date(2014, 12, 31))["session_date"].to_list()
    market, signal = controls.synthetic_market(dates, 60, strength=strength, seed=3)
    return build_dataset(market, CONFIG), signal


def test_a_planted_signal_is_found_and_earns_what_it_should():
    data, signal = invented(0.002)
    held = np.concatenate([f.validation for f in data.folds(CONFIG.models.validation_years, 21)])
    best = evaluation.rank_ic(signal, data.label.forward)[held].mean()
    assert best > 0.08
    for name, ic in out_of_sample(data).items():
        assert inference.hac_mean(ic, 5)["t"] > 4, name
        assert 0.5 * best < ic.mean() < 1.05 * best, name


def test_nothing_is_found_when_nothing_is_planted():
    for name, ic in out_of_sample(invented(0.0)[0]).items():
        assert abs(inference.hac_mean(ic, 5)["t"]) < 3, name


def test_the_planted_signal_vanishes_when_labels_or_features_are_replaced():
    data, _ = invented(0.002)
    blocks = np.arange(len(data.dates)) // 63
    member = np.ones((60, len(data.dates)), dtype=bool)
    for control in (
        controls.permuted_labels(data, blocks, seed=1),
        controls.random_features(data, member, [0.0, 0.9, 0.99], seed=1),
    ):
        for name, ic in out_of_sample(control).items():
            assert abs(inference.hac_mean(ic, 5)["t"]) < 3, name


def test_permuted_labels_keep_every_return_and_its_path():
    blocks = np.arange(len(DATA.dates)) // 63
    moved = controls.permuted_labels(DATA, blocks, seed=0)
    assert not np.array_equal(moved.label.forward, DATA.label.forward, equal_nan=True)
    for block in np.unique(blocks):
        columns = np.nonzero(blocks == block)[0]
        ours, theirs = (d.label.forward[:, columns] for d in (DATA, moved))
        for path in theirs[np.isfinite(theirs).any(axis=1)]:
            known = np.isfinite(path)
            assert (ours[:, known] == path[known]).all(axis=1).any()
    np.testing.assert_array_equal(
        np.isfinite(moved.label.forward[moved.security, moved.session]), True
    )


def test_scrambling_the_future_changes_no_earlier_score():
    params = {"ridge": {"alpha": 100.0}, "lgbm_regressor_tuned": SPECS["lgbm"].params}
    cut = int(DATA.folds(CONFIG.models.validation_years, 21)[0].validation[100])
    changed = controls.scramble_future(MARKET, cut, seed=0)
    for name in controls.PRICES:
        np.testing.assert_array_equal(
            getattr(changed, name)[:, : cut + 1], getattr(MARKET, name)[:, : cut + 1]
        )
    before = score_members(MARKET, DATA, CONFIG, params, "negate(rev_1)")
    after = score_members(changed, build_dataset(changed, CONFIG), CONFIG, params, "negate(rev_1)")
    for name in SIGNALS:
        np.testing.assert_array_equal(before[name][:, : cut + 1], after[name][:, : cut + 1])
        assert not np.array_equal(before[name], after[name], equal_nan=True)


@pytest.mark.parametrize("memory", [0.0, 0.9, 1.0])
def test_random_signals_have_the_requested_memory(memory):
    series = controls.autoregressive(np.random.default_rng(0), (300, 400), memory)
    assert series.std() == pytest.approx(1, abs=0.1)
    assert controls.persistence(series, step=1) == pytest.approx(memory, abs=0.03)


def test_random_signals_have_no_average_ic_but_slow_ones_vary_more():
    forward = DATA.label.forward
    fast = controls.random_signal_ics(forward, 0.0, 60, seed=0)
    slow = controls.random_signal_ics(forward, 1.0, 60, seed=0)
    assert abs(fast.mean()) < 0.01 and abs(slow.mean()) < 0.02
    assert slow.std() > 1.2 * fast.std()


def test_momentum_is_a_slow_signal():
    scores = score_members(
        MARKET,
        DATA,
        CONFIG,
        {"ridge": {"alpha": 100.0}, "lgbm_regressor_tuned": SPECS["lgbm"].params},
        "negate(rev_1)",
    )
    assert controls.persistence(scores[MOMENTUM]) > 0.95
