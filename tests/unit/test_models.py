"""Metrics, splits, ranking groups and the decision rules."""

import itertools
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from factor_data import modelling_data
from sklearn.metrics import ndcg_score

from latentalpha.models import metrics, tuning
from latentalpha.models.estimators import Spec, fit, stopping_split
from latentalpha.models.experiment import SIMPLE_MODELS, TUNED_LIGHTGBM, decide
from latentalpha.validation.splits import yearly_folds

DATA, CONFIG = modelling_data()
FAST = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20}


def test_ndcg_matches_scikit_learn():
    rng = np.random.default_rng(0)
    score, relevance = rng.normal(size=(40, 6)), rng.integers(0, 5, (40, 6))
    score[3, 2], relevance[5, 2] = np.nan, -1
    for k in (10, 20):
        ours = metrics.ndcg(score, relevance, k)
        for j in range(6):
            ok = np.isfinite(score[:, j]) & (relevance[:, j] >= 0)
            gain = 2.0 ** relevance[ok, j] - 1
            assert ours[j] == pytest.approx(ndcg_score([gain], [score[ok, j]], k=k))
    assert metrics.ndcg(relevance.astype(float), relevance, 10)[0] == pytest.approx(1)


def test_regression_errors_use_the_middle_rank_as_reference():
    target = np.array([-0.4, 0.0, 0.4])
    assert metrics.regression_errors(np.zeros(3), target)["r2_vs_middle_rank"] == 0
    assert metrics.regression_errors(target, target)["r2_vs_middle_rank"] == 1
    worse = metrics.regression_errors(-target, target)
    assert worse["r2_vs_middle_rank"] == pytest.approx(-3)
    assert worse["mae"] == pytest.approx(1.6 / 3)


def test_purging_follows_each_label_rather_than_a_row_count():
    dates = [date(2010, 12, 20) + timedelta(days=i) for i in range(30)]
    ends = [d + timedelta(days=3) for d in dates]
    ends[2] = date(2011, 1, 5)  # one unusually long label, far from the boundary
    ends[-1] = None
    usable = np.ones(30, dtype=bool)
    usable[4] = False
    fold = yearly_folds(dates, ends, usable, [2011], embargo_days=0)[0]
    assert [i for i in range(12) if i not in fold.train] == [2, 4, 9, 10, 11]
    assert all(ends[i] < date(2011, 1, 1) for i in fold.train)
    assert fold.purged == 4
    assert fold.validation.tolist() == list(range(12, 29))
    gap = yearly_folds(dates, ends, usable, [2011], embargo_days=2)[0]
    assert (gap.train[-1], gap.embargoed) == (6, 2)
    with pytest.raises(ValueError, match="no usable sessions"):
        yearly_folds(dates, ends, usable, [2012], embargo_days=0)


def test_folds_expand_and_stay_out_of_the_holdout():
    years = CONFIG.models.validation_years
    folds = DATA.folds(years, CONFIG.validation.embargo_days)
    assert DATA.dates[-1] < CONFIG.models.holdout_start
    for before, after in itertools.pairwise(folds):
        assert set(before.train) < set(after.train)
    for fold in folds:
        first = DATA.dates[fold.validation[0]]
        assert max(DATA.label_end[i] for i in fold.train) < first
        assert {DATA.dates[i].year for i in fold.validation} == {fold.year}
        assert all(DATA.label_end[i] < CONFIG.models.holdout_start for i in fold.validation)


def test_ranking_groups_cover_every_row_and_need_sorted_rows():
    rows = DATA.rows(np.arange(300, 340))
    sizes = DATA.group_sizes(rows)
    assert sizes.sum() == len(rows)
    assert sizes.tolist() == [int((DATA.session == s).sum()) for s in range(300, 340)]
    assert np.all(np.diff(DATA.session * 1000 + DATA.security) > 0)
    assert set(DATA.relevance) == {0, 1, 2, 3, 4}
    with pytest.raises(ValueError, match="sorted by session"):
        DATA.group_sizes(rows[::-1])


def test_early_stopping_tail_is_later_and_purged():
    train = np.arange(260, 600)
    early, tail = stopping_split(DATA, train, 100)
    assert tail.tolist() == list(range(500, 600))
    assert DATA.label.end[early].max() < 500
    assert early[-1] == 493


def test_objective_penalises_unstable_results_and_ignores_undefined_ones():
    dates = [date(2010, 1, 1)] * 2 + [date(2010, 7, 1)] * 2
    objective, mean = tuning.stable_ic(np.array([0.1, 0.3, 0.0, np.nan]), dates, 0.5)
    assert mean == pytest.approx(0.1)
    assert objective == pytest.approx(0.1 - 0.5 * np.std([0.2, 0.0], ddof=1))


def test_trees_learn_an_interaction_that_a_linear_model_cannot():
    a, b = DATA.x[:, 0], DATA.x[:, 1]
    target = np.nan_to_num(np.sign(a * b)) / 4
    data = replace(DATA, y=target, relevance=(target > 0).astype(int) * 4)
    train, test = np.arange(260, 700), DATA.rows(np.arange(800, 1000))
    columns = np.array([0, 1])
    fits = {}
    for spec in (
        Spec("ridge", {"alpha": 1.0}),
        Spec("lgbm_regressor", FAST),
        Spec("lgbm_ranker", FAST),
    ):
        model = fit(spec, data, train, columns, seed=0, threads=2)
        fits[spec.kind] = np.corrcoef(model.predict(data, test), target[test])[0, 1]
    assert abs(fits["ridge"]) < 0.2
    assert fits["lgbm_regressor"] > 0.8
    assert fits["lgbm_ranker"] > 0.6


def table(**penalised):
    names = (*SIMPLE_MODELS, *TUNED_LIGHTGBM)
    return [{"model": n, "penalised_ic": penalised.get(n, 0.0), "ci_low": -1} for n in names]


def h2(model, low, count=3):
    return [{"purpose": "h2", "model": model, "ci_low": low}] * count


def test_a_better_looking_lightgbm_does_not_win_without_evidence():
    regressor, ranker = TUNED_LIGHTGBM
    rows = table(ridge=0.02, lgbm_regressor_tuned=0.09)
    mixed = [*h2(regressor, 0.01, 2), *h2(regressor, -0.001, 1), *h2(ranker, -0.1)]
    outcome = decide(rows, mixed)
    assert (outcome["h2_supported"], outcome["candidate"]) == (False, "ridge")
    outcome = decide(rows, [*h2(regressor, 0.01), *h2(ranker, -0.1)])
    assert (outcome["h2_supported"], outcome["candidate"]) == (True, regressor)
