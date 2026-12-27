"""The search and its outputs may not depend on later sessions."""

from dataclasses import replace

import numpy as np
from factor_data import altered, modelling_data, modelling_market

from latentalpha.discovery import fitness
from latentalpha.discovery.evolution import evolve, hall_of_fame
from latentalpha.discovery.experiment import symbolic_values
from latentalpha.discovery.expression import evaluate
from latentalpha.models.experiment import feature_sets

DATA, CONFIG = modelling_data()
FOLD = DATA.folds(CONFIG.models.validation_years, 21)[0]
SETTINGS = CONFIG.discovery.model_copy(update={"population": 20, "generations": 3})


def later_changed():
    """Every input, target and factor IC after the search window is replaced."""
    rng = np.random.default_rng(0)
    outside = np.setdiff1d(np.arange(len(DATA.dates)), FOLD.train)
    rows = DATA.rows(outside)
    x, ics, forward = DATA.x.copy(), DATA.ics.copy(), DATA.label.forward.copy()
    x[rows] = rng.uniform(-0.5, 0.5, x[rows].shape)
    ics[:, outside] = rng.normal(0.5, 1, (len(ics), len(outside)))
    forward[:, outside] = rng.normal(0, 1, (len(forward), len(outside)))
    return replace(DATA, x=x, ics=ics, label=replace(DATA.label, forward=forward))


def search(data):
    names = [data.features[c] for c in feature_sets(data, FOLD.train)["approved"]]
    problem = fitness.build_problem(data, FOLD.train, names)
    outcome = evolve(problem, SETTINGS, seed=1)
    return problem, outcome, hall_of_fame(outcome, problem, SETTINGS)


def test_search_ignores_everything_after_its_window():
    (problem, ours, hall), (_, theirs, other) = search(DATA), search(later_changed())
    assert len(problem.fold) == len(FOLD.train)
    assert [(c.tree, c.score) for c in ours.archive] == [(c.tree, c.score) for c in theirs.archive]
    assert [c.tree for c in hall] == [c.tree for c in other]


def test_symbolic_values_do_not_change_when_later_prices_do():
    market, hall = modelling_market(), search(DATA)[2]
    cut = int(FOLD.train[-1])

    def scramble_later(_, matrix):
        later = matrix[..., cut + 1 :]
        later *= np.random.default_rng(0).uniform(0.5, 2, later.shape)

    before = symbolic_values(market, hall)
    after = symbolic_values(altered(market, scramble_later), hall)
    np.testing.assert_array_equal(before[:, :, : cut + 1], after[:, :, : cut + 1])
    assert not np.array_equal(before, after, equal_nan=True)


def test_every_member_is_ranked_even_without_a_later_return():
    """Ranking labelled stocks only would reveal which stocks have prices later."""
    market, hall = modelling_market(), search(DATA)[2]
    values = symbolic_values(market, hall)
    unlabelled = market.member & ~np.isfinite(DATA.label.forward)
    assert unlabelled[:, :-6].any()
    assert np.isfinite(values[0][unlabelled]).mean() > 0.8
    assert np.isnan(values[:, ~market.member]).all()


def test_symbolic_values_match_what_the_search_scored():
    problem, _, hall = search(DATA)
    evaluator = fitness.Evaluator(problem, SETTINGS.weights, 25)
    values = symbolic_values(modelling_market(), hall)
    rows = DATA.rows(FOLD.train)
    complete = np.isfinite(DATA.label.forward).sum(0) == modelling_market().member.sum(0)
    full = complete[DATA.session[rows]]
    assert full.any()
    for k, candidate in enumerate(hall):
        rank = evaluator.rank(evaluate(candidate.tree, problem.features))[1]
        ours = values[k, DATA.security[rows], DATA.session[rows]] + 0.5
        # The search holds inputs in single precision, which can split a tie.
        assert np.nanmean(np.abs(ours - rank)[full]) < 0.01


def test_symbolic_values_do_not_reveal_which_prices_go_missing_later():
    """Audit finding D4: the test above accepts a few lost values, so it missed a leak."""
    market, hall = modelling_market(), search(DATA)[2]
    cut = int(FOLD.train[-1])

    def remove_later(_, matrix):
        if matrix.ndim == 2:
            matrix[::2, cut + 1 :] = np.nan

    before, after = (symbolic_values(m, hall) for m in (market, altered(market, remove_later)))
    np.testing.assert_array_equal(before[:, :, : cut + 1], after[:, :, : cut + 1])
