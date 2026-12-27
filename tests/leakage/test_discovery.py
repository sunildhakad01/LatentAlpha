"""The search and its outputs may not depend on later sessions."""

from dataclasses import replace

import numpy as np
from factor_data import modelling_data

from latentalpha.discovery import fitness
from latentalpha.discovery.evolution import evolve, hall_of_fame
from latentalpha.discovery.experiment import symbolic_columns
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


def test_symbolic_values_use_their_own_session_only():
    hall = search(DATA)[2]
    before, after = symbolic_columns(DATA, hall), symbolic_columns(later_changed(), hall)
    rows = DATA.rows(FOLD.train)
    np.testing.assert_array_equal(before[rows], after[rows])
    assert not np.array_equal(before, after)
    assert np.nanmax(np.abs(before)) < 0.5


def test_symbolic_values_match_what_the_search_scored():
    problem, _, hall = search(DATA)
    evaluator = fitness.Evaluator(problem, SETTINGS.weights, 25)
    columns = symbolic_columns(DATA, hall)[DATA.rows(FOLD.train)]
    for k, candidate in enumerate(hall):
        rank = evaluator.rank(evaluate(candidate.tree, problem.features))[1]
        np.testing.assert_allclose(columns[:, k] + 0.5, rank, atol=1e-6)
