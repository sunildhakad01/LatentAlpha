"""Fitness, rejection, budgets and the search itself, on noise."""

from dataclasses import replace

import numpy as np
import pytest
from factor_data import modelling_data
from scipy.stats import spearmanr

from latentalpha.discovery import fitness
from latentalpha.discovery.evolution import HALL_CORRELATION, evolve, hall_of_fame
from latentalpha.discovery.experiment import decide
from latentalpha.discovery.expression import depth, evaluate, parse
from latentalpha.statistics import evaluation

DATA, CONFIG = modelling_data()
SEARCH = DATA.folds(CONFIG.models.validation_years, 21)[0].train
NAMES = DATA.features[:6]
PROBLEM = fitness.build_problem(DATA, SEARCH, NAMES)
SETTINGS = CONFIG.discovery


def score(text, problem=PROBLEM, max_nodes=25):
    names = list(problem.features)
    return fitness.Evaluator(problem, SETTINGS.weights, max_nodes)(parse(text, names))


def small(**update):
    return SETTINGS.model_copy(update={"population": 16, "generations": 3} | update)


def test_components_match_a_direct_calculation():
    a, b = NAMES[:2]
    result = score(f"subtract({a}, {b})")
    values = PROBLEM.features[a] - PROBLEM.features[b]
    years = np.array([DATA.dates[i].year for i in SEARCH])
    ics = np.array(
        [
            spearmanr(
                values[PROBLEM.session == s].round(12),
                PROBLEM.target[PROBLEM.session == s],
                nan_policy="omit",
            )[0]
            for s in range(len(SEARCH))
        ]
    )
    folds = [ics[years == y].mean() for y in np.unique(years)]
    assert result.fold_ic == pytest.approx(folds)
    assert result.mean_ic == pytest.approx(np.mean(folds))
    assert result.complexity == 3 / 25
    w = SETTINGS.weights
    assert result.fitness == pytest.approx(
        np.mean(folds)
        - w.instability * np.std(folds, ddof=1)
        - w.complexity * 3 / 25
        - w.turnover * result.turnover
        - w.redundancy * result.redundancy
    )


def test_a_plain_factor_is_fully_redundant_and_its_negative_too():
    for text in (NAMES[2], f"negate({NAMES[2]})"):
        result = score(text)
        assert result.redundancy == pytest.approx(1)
        assert result.nearest == NAMES[2]


def test_turnover_runs_from_zero_to_one():
    rng = np.random.default_rng(0)
    count, steps = 2000, 6
    previous = np.where(
        np.arange(count * steps) >= count * 5, np.arange(count * steps) - 5 * count, -1
    )
    still = np.tile(rng.random(count), steps)
    assert fitness.rank_turnover(still, previous) == 0
    assert fitness.rank_turnover(rng.random(count * steps), previous) == pytest.approx(1, abs=0.05)
    first = PROBLEM.previous >= 0
    np.testing.assert_array_equal(
        PROBLEM.security[first], PROBLEM.security[PROBLEM.previous[first]]
    )
    gap = SEARCH[PROBLEM.session[first]] - SEARCH[PROBLEM.session[PROBLEM.previous[first]]]
    assert set(gap) == {fitness.TURNOVER_STEP}


def test_ranking_is_done_within_each_session():
    evaluator = fitness.Evaluator(PROBLEM, SETTINGS.weights, 25)
    values = PROBLEM.features[NAMES[0]]
    shift = np.random.default_rng(1).normal(0, 100, len(SEARCH))[PROBLEM.session]
    np.testing.assert_array_equal(evaluator.rank(values * 4)[1], evaluator.rank(values)[1])
    np.testing.assert_allclose(evaluator.rank(values + shift)[1], evaluator.rank(values)[1])
    rows = PROBLEM.session == 7
    order = np.argsort(np.argsort(values[rows]))
    np.testing.assert_allclose(evaluator.rank(values)[1][rows], (order + 0.5) / rows.sum())


def test_fast_ic_equals_the_reference_with_and_without_gaps():
    evaluator = fitness.Evaluator(PROBLEM, SETTINGS.weights, 25)
    values = PROBLEM.features[NAMES[0]].copy()
    values[::37] = np.nan
    for v in (PROBLEM.features[NAMES[1]], values):
        dense = evaluator.rank(v)[0]
        expected = evaluation.rank_ic(dense, PROBLEM.dense(PROBLEM.target))
        np.testing.assert_allclose(evaluator.rank_ic(dense), expected, atol=1e-12)


def test_unusable_candidates_are_rejected_with_a_reason():
    a = NAMES[0]
    gaps = PROBLEM.features[a].copy()
    gaps[::5] = np.nan
    endless = np.where(np.arange(len(gaps)) == 3, np.inf, PROBLEM.features[a])
    broken = replace(PROBLEM, features={a: PROBLEM.features[a], "gaps": gaps, "endless": endless})
    assert score("gaps", broken).status == "missing values"
    assert score("endless", broken).status == "infinite values"
    assert score(f"subtract({a}, {a})").status == "no variation"
    assert score(f"add({a}, {a})", max_nodes=2).status == "too complex"
    # A target that follows the factor in one year and opposes it in the next.
    swing = np.where(PROBLEM.fold[PROBLEM.session] == 0, 1, -1) * np.nan_to_num(PROBLEM.features[a])
    assert score(a, replace(PROBLEM, target=swing)).status == "unstable"
    assert score("gaps", broken).fitness == fitness.WORST


def test_equivalent_expressions_are_scored_once():
    evaluator = fitness.Evaluator(PROBLEM, SETTINGS.weights, 25)
    first = evaluator(parse(f"add({NAMES[0]}, {NAMES[1]})", NAMES))
    assert evaluator(parse(f"add({NAMES[1]}, {NAMES[0]})", NAMES)) is first
    assert (evaluator.attempts, evaluator.duplicates, len(evaluator.cache)) == (2, 1, 1)


def test_search_is_reproducible_and_respects_every_limit():
    settings = small(max_nodes=9)
    one, two = (evolve(PROBLEM, settings, seed=4) for _ in range(2))
    assert [(c.tree, c.score) for c in one.archive] == [(c.tree, c.score) for c in two.archive]
    assert one.attempts == settings.budget == 16 + 3 * 14
    assert one.attempts == one.duplicates + len(one.archive)
    assert sum(one.statuses.values()) == len(one.archive)
    assert max(len(c.tree) for c in one.archive) <= 9
    assert max(depth(c.tree) for c in one.archive) <= settings.max_depth
    assert not one.timed_out
    other = evolve(PROBLEM, settings, seed=5)
    assert [c.tree for c in one.archive] != [c.tree for c in other.archive]


def test_elites_keep_the_best_fitness_from_falling():
    outcome = evolve(PROBLEM, small(generations=5), seed=1)
    seen = [max(c.score.fitness for c in outcome.archive if c.generation <= g) for g in range(6)]
    assert seen == sorted(seen)
    assert seen[-1] == outcome.best.score.fitness


def test_time_limit_stops_the_search_and_says_so():
    outcome = evolve(PROBLEM, small(timeout_minutes=1e-9), seed=1)
    assert outcome.timed_out
    assert outcome.attempts == 0


def planted(problem):
    """Returns that follow the product of two factors, plus noise."""
    a, b = (np.nan_to_num(problem.features[n]) for n in NAMES[:2])
    noise = np.random.default_rng(3).normal(0, 0.1, len(a))
    return replace(problem, target=a * b + noise)


def test_search_finds_a_planted_interaction_but_not_after_permutation():
    problem = planted(PROBLEM)
    settings = small(population=40, generations=8)
    found = evolve(problem, settings, seed=2).best
    assert found.score.mean_ic > 0.3
    assert {NAMES[0], NAMES[1]} <= {n.name for n in found.tree}
    blocks = np.arange(len(problem.fold)) // 63
    noise = fitness.permute_blocks(problem, blocks, seed=1)
    assert evolve(noise, settings, seed=2).best.score.mean_ic < 0.15


def test_permutation_moves_whole_return_paths_within_a_block():
    blocks = np.arange(len(PROBLEM.fold)) // 63
    moved = fitness.permute_blocks(PROBLEM, blocks, seed=0)
    for name in NAMES:
        assert moved.features[name] is PROBLEM.features[name]
    for s in (0, 62, 63):
        rows = PROBLEM.session == s
        kept = moved.target[rows][np.isfinite(moved.target[rows])]
        assert set(kept) <= set(PROBLEM.target[rows])
        assert len(kept) > 0.9 * rows.sum()
    rows = (PROBLEM.session < 63) & (PROBLEM.security == 4)
    source = {
        int(PROBLEM.security[(PROBLEM.session == s) & (PROBLEM.target == t)][0])
        for s, t in zip(PROBLEM.session[rows], moved.target[rows], strict=True)
        if np.isfinite(t)
    }
    assert len(source) == 1


def test_hall_of_fame_holds_distinct_positive_accepted_candidates():
    outcome = evolve(PROBLEM, small(population=30, generations=4), seed=8)
    hall = hall_of_fame(outcome, PROBLEM, small(hall_of_fame=5))
    assert 0 < len(hall) <= 5
    assert all(c.score.accepted and c.score.mean_ic > 0 for c in hall)
    fits = [c.score.fitness for c in hall]
    assert fits == sorted(fits, reverse=True)
    evaluator = fitness.Evaluator(PROBLEM, SETTINGS.weights, 25)
    ranks = np.array([evaluator.rank(evaluate(c.tree, PROBLEM.features))[1] for c in hall])
    between = np.abs(evaluation.rank_correlations(ranks) - np.eye(len(hall)))
    assert between.max() <= HALL_CORRELATION


def verdict(gain, against_momentum, short):
    rows = [
        {"purpose": "h3_added_value", "model": "elastic_net", "ci_low": gain},
        {"purpose": "candidate", "model": "elastic_net", "ci_low": against_momentum},
    ]
    return decide(rows, short)


def test_h3_needs_one_of_its_two_routes():
    assert not verdict(-0.001, -0.1, {"ci_low": -0.02})["h3_supported"]
    assert not verdict(-0.001, -0.1, None)["h3_supported"]
    assert verdict(0.001, -0.1, None)["h3_supported"]
    assert verdict(-0.001, -0.1, {"ci_low": -0.004})["h3_short_expression_matches"]
    assert verdict(0.001, -0.1, None)["candidate"] == "momentum_12_1"
    assert verdict(0.001, 0.002, None)["candidate"] == "elastic_net|combined"
