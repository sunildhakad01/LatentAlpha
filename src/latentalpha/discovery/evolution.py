"""Genetic search with DEAP, inside a fixed budget of candidates and time.

DEAP only creates, crosses and mutates trees. Its compiler and its text reader both run
strings as code, so neither is used: trees are converted and interpreted in
``expression.py``.
"""

from __future__ import annotations

import operator as op
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from deap import base, creator, gp, tools

from latentalpha.config import DiscoveryConfig, FitnessWeights
from latentalpha.discovery import expression
from latentalpha.discovery.expression import OPERATORS, Tree
from latentalpha.discovery.fitness import Evaluator, Problem, Score
from latentalpha.statistics import evaluation

HALL_CORRELATION = 0.80


@dataclass(frozen=True)
class Candidate:
    tree: Tree
    generation: int  # when it first appeared
    score: Score


@dataclass
class Outcome:
    archive: list[Candidate] = field(default_factory=list)  # distinct, in order of discovery
    history: list[dict] = field(default_factory=list)
    attempts: int = 0
    duplicates: int = 0
    timed_out: bool = False
    seconds: float = 0.0

    @property
    def statuses(self) -> dict[str, int]:
        return dict(sorted(Counter(c.score.status for c in self.archive).items()))

    @property
    def best(self) -> Candidate:
        return max(self.archive, key=lambda c: c.score.fitness)  # the earliest wins a tie


def random_constant() -> float:
    return round(random.uniform(-expression.MAX_CONSTANT, expression.MAX_CONSTANT), 2)


def _primitives(names: list[str]) -> gp.PrimitiveSet:
    pset = gp.PrimitiveSet("FACTOR", len(names))
    for name, (arity, function) in OPERATORS.items():
        pset.addPrimitive(function, arity, name=name)
    pset.addEphemeralConstant("bounded_constant", random_constant)
    return pset


def convert(individual: gp.PrimitiveTree, names: list[str]) -> Tree:
    nodes = []
    for node in individual:
        if node.arity:
            nodes.append(expression.operator(node.name))
        elif isinstance(node.value, str):  # DEAP calls its inputs ARG0, ARG1, ...
            nodes.append(expression.feature(names[int(node.value.removeprefix("ARG"))]))
        else:
            nodes.append(expression.constant(node.value))
    return tuple(nodes)


def _toolbox(names: list[str], config: DiscoveryConfig) -> base.Toolbox:
    if not hasattr(creator, "FactorFitness"):
        creator.create("FactorFitness", base.Fitness, weights=(1.0,))
        creator.create("FactorTree", gp.PrimitiveTree, fitness=creator.FactorFitness)
    pset, box = _primitives(names), base.Toolbox()
    box.register("tree", gp.genHalfAndHalf, pset=pset, min_=1, max_=min(3, config.max_depth))
    box.register("individual", tools.initIterate, creator.FactorTree, box.tree)
    box.register("select", tools.selTournament, tournsize=config.tournament)
    box.register("mate", gp.cxOnePoint)
    grow = partial(gp.genFull, min_=0, max_=2)
    box.register("mutate", gp.mutUniform, expr=grow, pset=pset)
    for name in ("mate", "mutate"):
        # A child over a limit is replaced by one of its parents.
        box.decorate(name, gp.staticLimit(op.attrgetter("height"), config.max_depth))
        box.decorate(name, gp.staticLimit(len, config.max_nodes))
    return box


def _fitting(box: base.Toolbox, max_nodes: int) -> gp.PrimitiveTree:
    """Draw a first tree within the node limit, which DEAP applies to children only."""
    while len(individual := box.individual()) > max_nodes:
        pass
    return individual


def evolve(
    problem: Problem,
    config: DiscoveryConfig,
    *,
    seed: int,
    weights: FitnessWeights | None = None,
) -> Outcome:
    """Run one search. Every candidate scored counts as an attempt, duplicates included."""
    started = time.monotonic()
    evaluator = Evaluator(problem, weights or config.weights, config.max_nodes)
    names, outcome = evaluator.names, Outcome()
    box, seen = _toolbox(names, config), set()

    def score(population: list, generation: int) -> bool:
        """Score a whole population, or stop at the first sign of a spent budget."""
        for individual in population:
            late = time.monotonic() - started > 60 * config.timeout_minutes
            if late or evaluator.attempts >= config.budget:
                outcome.timed_out |= late
                return False
            tree = convert(individual, names)
            result = evaluator(tree)
            individual.fitness.values = (result.fitness,)
            key = expression.expression_hash(tree)
            if key not in seen:
                seen.add(key)
                outcome.archive.append(Candidate(tree, generation, result))
        accepted = [i.fitness.values[0] for i in population if i.fitness.values[0] > -1]
        outcome.history.append(
            {
                "generation": generation,
                "best_fitness": max(accepted, default=np.nan),
                "median_fitness": float(np.median(accepted)) if accepted else np.nan,
                "accepted_share": len(accepted) / len(population),
                "mean_nodes": float(np.mean([len(i) for i in population])),
                "distinct_so_far": len(seen),
                "attempts_so_far": evaluator.attempts,
            }
        )
        return True

    state = random.getstate()  # DEAP draws from the module-level generator
    random.seed(seed)
    try:
        population = [_fitting(box, config.max_nodes) for _ in range(config.population)]
        running = score(population, 0)
        for generation in range(1, config.generations + 1):
            if not running:
                break
            elites = tools.selBest(population, config.elites)
            parents = box.select(population, config.population - config.elites)
            children = [box.clone(p) for p in parents]
            for a in range(1, len(children), 2):
                if random.random() < config.crossover:
                    children[a - 1], children[a] = box.mate(children[a - 1], children[a])
            for a in range(len(children)):
                if random.random() < config.mutation:
                    (children[a],) = box.mutate(children[a])
            running = score(children, generation)
            population = [box.clone(e) for e in elites] + children
    finally:
        random.setstate(state)
    outcome.attempts, outcome.duplicates = evaluator.attempts, evaluator.duplicates
    outcome.seconds = time.monotonic() - started
    return outcome


def hall_of_fame(outcome: Outcome, problem: Problem, config: DiscoveryConfig) -> list[Candidate]:
    """Best accepted candidates that are not near-copies of a better one.

    Without the correlation limit, the list would fill with variants of the winner.
    """
    evaluator = Evaluator(problem, config.weights, config.max_nodes)
    kept: list[Candidate] = []
    scores: list[np.ndarray] = []
    ordered = sorted(outcome.archive, key=lambda c: -c.score.fitness)  # stable for ties
    for candidate in ordered:
        if len(kept) == config.hall_of_fame:
            break
        if not candidate.score.accepted or candidate.score.mean_ic <= 0:
            continue
        rank = evaluator.rank(expression.evaluate(candidate.tree, problem.features))[1]
        if scores:
            between = evaluation.rank_correlations(np.array([*scores, rank]))[-1, :-1]
            if np.abs(between).max() > HALL_CORRELATION:
                continue
        kept.append(candidate)
        scores.append(rank)
    return kept
