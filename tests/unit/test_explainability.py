"""Explanations on synthetic noise and planted effects. These are not market data."""

import lightgbm
import numpy as np
import pytest
from lightgbm import LGBMRegressor

from latentalpha.explainability import contributions as explain


@pytest.fixture(scope="module")
def planted():
    """400 rows in 20 sessions; input 0 drives the target, input 1 is noise, input 2 is empty."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, (2000, 3))
    x[rng.random(2000) < 0.05, 0] = np.nan
    x[:, 2] = np.nan
    y = np.nan_to_num(x[:, 0]) + rng.normal(0, 0.1, 2000)
    model = LGBMRegressor(n_estimators=30, max_depth=3, verbosity=-1, n_jobs=1).fit(x, y)
    return x, y, np.repeat(np.arange(20), 100), model.booster_


def test_shap_values_add_up_and_match_lightgbms_own_calculation(planted):
    x, _, _, booster = planted
    model = explain.from_booster(booster, ["a", "b", "c"])
    values, base = model.explain(x[:300])
    assert explain.additivity_gap(values, base, model.predict(x[:300])) < 1e-9
    theirs = booster.predict(x[:300], pred_contrib=True)
    np.testing.assert_allclose(values, theirs[:, :-1], atol=1e-6)
    assert base == pytest.approx(theirs[0, -1])


def test_a_model_file_with_other_inputs_is_refused(planted):
    with pytest.raises(ValueError, match="number of inputs"):
        explain.from_booster(planted[3], ["a", "b"])


def test_the_saved_text_file_gives_the_same_explanation(planted, tmp_path):
    x, _, _, booster = planted
    path = tmp_path / "model.txt"
    booster.save_model(path)
    again = explain.from_booster(lightgbm.Booster(model_file=str(path)), ["a", "b", "c"])
    values = explain.from_booster(booster, ["a", "b", "c"]).explain(x[:50])[0]
    np.testing.assert_allclose(again.explain(x[:50])[0], values)


def test_global_summary_finds_the_planted_input_and_its_direction(planted):
    x, _, _, booster = planted
    values, _ = explain.from_booster(booster, ["a", "b", "c"]).explain(x)
    a, b, c = explain.global_summary(values, x)
    assert a["share"] > 0.9 and a["direction"] > 0.95
    assert a["mean_negative"] < 0 < a["mean_positive"]
    assert a["mean_positive"] - a["mean_negative"] == pytest.approx(a["mean_abs"])
    assert b["share"] < 0.1
    # An input without any value is unused, not an error.
    assert c["share"] == 0 and c["direction"] is None and c["missing_share"] == 1


def test_bands_keep_missing_values_apart():
    x = np.array([[np.nan], [-0.5], [0.0], [0.499]])
    values = np.array([[1.0], [2.0], [3.0], [4.0]])
    found = explain.by_value(values, x, 10)[0]
    assert [(r["band"], r["mean_contribution"]) for r in found] == [(0, 1), (1, 2), (6, 3), (10, 4)]


def test_permutation_costs_skill_only_for_the_used_input(planted):
    x, y, session, booster = planted
    model = explain.from_booster(booster, ["a", "b", "c"])
    ic, lost = explain.permutation_drop(model, x, y, session, 3, seed=1)
    assert ic.mean() > 0.8
    assert lost[0].mean() == pytest.approx(ic.mean(), abs=0.1)
    assert abs(lost[1].mean()) < 0.02
    assert np.all(lost[2] == 0)
    with pytest.raises(ValueError, match="sorted"):
        explain.permutation_drop(model, x, y, session[::-1], 1, seed=1)


def test_shuffling_stays_inside_each_session():
    """A value that is constant within a session cannot change when shuffled there."""
    session = np.repeat(np.arange(5), 30)
    rng = np.random.default_rng(2)
    x = np.column_stack([session.astype(float), rng.random(150)])
    model = explain.Explainable(["day", "own"], lambda v: v[:, 0] * 10 + v[:, 1], None, "")
    _, lost = explain.permutation_drop(model, x, x[:, 1], session, 2, seed=0)
    assert np.allclose(lost[0], 0)
    assert lost[1].mean() > 0.8


def test_stability_counts_unused_inputs_as_zero():
    same = {2011: {"a": 0.5, "b": 0.3, "c": 0.2}, 2012: {"a": 0.6, "b": 0.3, "c": 0.1}}
    assert explain.stability(same)["rank_correlation"] == pytest.approx(1)
    assert explain.stability(same)["top_overlap"] == 1
    other = {2011: {"a": 0.9, "b": 0.1}, 2012: {"c": 0.9, "d": 0.1}}
    found = explain.stability(other)
    assert found["rank_correlation"] < 0 and found["top_overlap"] == 0
    assert explain.stability({2011: {"a": 1.0}})["rank_correlation"] is None
