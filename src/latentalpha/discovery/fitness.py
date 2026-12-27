"""Score a candidate on the search years only, and reject unusable ones."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from latentalpha.config import FitnessWeights
from latentalpha.discovery.expression import Tree, evaluate, expression_hash
from latentalpha.factors.transforms import percentile_rank
from latentalpha.models.dataset import Dataset
from latentalpha.statistics import evaluation

MIN_COVERAGE = 0.90
MIN_SPREAD = 1e-6  # smallest standard deviation within a session that counts as varying
MIN_VARYING_SHARE = 0.99
MAX_FOLD_DEVIATION = 0.06
TURNOVER_STEP = 5  # sessions
# Mean absolute difference between two independent uniform ranks.
INDEPENDENT_RANK_CHANGE = 1 / 3
WORST = -1.0


@dataclass(frozen=True)
class Problem:
    """Everything a search may see. Rows are sorted by session, then security."""

    features: dict[str, np.ndarray]  # centred percentile ranks; NaN if missing
    target: np.ndarray  # forward return
    session: np.ndarray  # 0 .. number of sessions - 1
    slot: np.ndarray  # position of the row within its session
    fold: np.ndarray  # fold number of each session
    fold_names: list[str]
    security: np.ndarray
    previous: np.ndarray  # row of the same security TURNOVER_STEP sessions earlier, or -1

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.slot.max()) + 1, len(self.fold)

    def dense(self, values: np.ndarray) -> np.ndarray:
        out = np.full(self.shape, np.nan)
        out[self.slot, self.session] = values
        return out


@dataclass(frozen=True)
class Score:
    fitness: float
    status: str  # "accepted" or the reason for rejection
    mean_ic: float = np.nan
    ic_std: float = np.nan
    fold_ic: list[float] = field(default_factory=list)
    complexity: float = np.nan
    turnover: float = np.nan
    redundancy: float = np.nan
    nearest: str = ""
    signature: str = ""

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


def build_problem(data: Dataset, sessions: np.ndarray, names: list[str]) -> Problem:
    """Copy the given sessions, and nothing else, out of the data set."""
    rows = data.rows(sessions)
    original, session = np.unique(data.session[rows], return_inverse=True)
    starts = np.searchsorted(session, np.arange(len(original)))
    years = np.array([data.dates[i].year for i in original])
    fold_years, fold = np.unique(years, return_inverse=True)
    security = data.security[rows]
    at = np.full((len(data.security_ids), len(data.dates)), -1)
    at[security, data.session[rows]] = np.arange(len(rows))
    earlier = data.session[rows] - TURNOVER_STEP
    previous = np.where(earlier >= 0, at[security, np.maximum(earlier, 0)], -1)
    return Problem(
        features={n: data.x[rows, data.features.index(n)].astype(float) for n in names},
        target=data.label.forward[security, data.session[rows]],
        session=session,
        slot=np.arange(len(rows)) - starts[session],
        fold=fold,
        fold_names=[str(y) for y in fold_years],
        security=security,
        previous=previous,
    )


def permute_blocks(problem: Problem, blocks: np.ndarray, seed: int) -> Problem:
    """Break the link between features and returns inside each block of sessions.

    Every security keeps its features but receives the whole return path of another
    security for the length of the block. Returns keep their distribution, their
    correlation across securities and their overlap over time.
    """
    rng = np.random.default_rng(seed)
    count = int(problem.security.max()) + 1
    table = np.full((count, len(problem.fold)), np.nan)
    table[problem.security, problem.session] = problem.target
    shuffled = np.full_like(table, np.nan)
    for block in np.unique(blocks):
        columns = np.nonzero(blocks == block)[0]
        inside = np.isin(problem.session, columns)
        members = np.unique(problem.security[inside])
        source = rng.permutation(members)
        shuffled[np.ix_(members, columns)] = table[np.ix_(source, columns)]
    return Problem(
        **{
            **problem.__dict__,
            "target": shuffled[problem.security, problem.session],
        }
    )


class Evaluator:
    """Scores expressions on one problem, remembering every distinct one."""

    def __init__(self, problem: Problem, weights: FitnessWeights, max_nodes: int) -> None:
        self.problem, self.weights, self.max_nodes = problem, weights, max_nodes
        self.cache: dict[str, Score] = {}
        self.attempts = 0
        self.duplicates = 0
        self.names = list(problem.features)
        self._target = problem.dense(problem.target)
        ranked = percentile_rank(self._target)
        self._target_rank = ranked - np.nanmean(ranked, axis=0)
        empty = np.isnan(problem.dense(np.zeros(len(problem.session))))
        self._target_gap = (np.isnan(self._target) & ~empty).any(axis=0)
        self._empty = empty
        known = np.array([self.rank(problem.features[n])[1] for n in self.names])
        self._known = np.nan_to_num(known - 0.5)
        self._present = np.isfinite(known).astype(float)

    def rank(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Percentile rank within each session: as a dense table and as rows.

        Values are rounded first, so floating-point noise cannot order equal ones.
        """
        values = significant(values)
        dense = percentile_rank(self.problem.dense(values))
        return dense, dense[self.problem.slot, self.problem.session]

    def __call__(self, tree: Tree) -> Score:
        self.attempts += 1
        key = expression_hash(tree)
        if key in self.cache:
            self.duplicates += 1
        else:
            self.cache[key] = self._score(tree)
        return self.cache[key]

    def _score(self, tree: Tree) -> Score:
        problem = self.problem
        if len(tree) > self.max_nodes:
            return Score(WORST, "too complex")
        with np.errstate(all="ignore"):
            values = evaluate(tree, problem.features)
        if np.isinf(values).any():
            return Score(WORST, "infinite values")
        if np.isfinite(values).mean() < MIN_COVERAGE:
            return Score(WORST, "missing values")
        table = problem.dense(values)
        spread = np.nanstd(np.where(np.isfinite(table), table, np.nan), axis=0)
        if (spread > MIN_SPREAD).mean() < MIN_VARYING_SHARE:
            return Score(WORST, "no variation")

        dense, rank = self.rank(values)
        ic = np.nan_to_num(self.rank_ic(dense))
        folds = [float(ic[problem.fold == k].mean()) for k in range(len(problem.fold_names))]
        mean, deviation = float(np.mean(folds)), float(np.std(folds, ddof=1))
        complexity = len(tree) / self.max_nodes
        turnover = rank_turnover(rank, problem.previous)
        redundancy, nearest = self._redundancy(rank)
        detail = {
            "mean_ic": mean,
            "ic_std": deviation,
            "fold_ic": folds,
            "complexity": complexity,
            "turnover": turnover,
            "redundancy": redundancy,
            "nearest": nearest,
            "signature": ranking_hash(rank),
        }
        if deviation > MAX_FOLD_DEVIATION:
            return Score(WORST, "unstable", **detail)
        w = self.weights
        fitness = (
            mean
            - w.instability * deviation
            - w.complexity * complexity
            - w.turnover * turnover
            - w.redundancy * redundancy
        )
        return Score(fitness, "accepted", **detail)

    def rank_ic(self, dense: np.ndarray) -> np.ndarray:
        """Same as evaluation.rank_ic, but reuses the ranks where nothing is missing."""
        gap = (np.isnan(dense) & ~self._empty).any(axis=0) | self._target_gap
        x = np.nan_to_num(dense - np.nanmean(dense, axis=0))
        y = np.nan_to_num(self._target_rank)
        scale = np.sqrt((x**2).sum(axis=0) * (y**2).sum(axis=0))
        ic = (x * y).sum(axis=0) / np.where(scale == 0, np.nan, scale)
        if gap.any():
            ic[gap] = evaluation.rank_ic(dense[:, gap], self._target[:, gap])
        return ic

    def _redundancy(self, rank: np.ndarray) -> tuple[float, str]:
        """Largest absolute pooled rank correlation with an approved factor."""
        present = np.isfinite(rank).astype(float)
        centred = np.nan_to_num(rank - 0.5)
        own = self._present @ centred**2
        theirs = self._known**2 @ present
        correlation = np.abs(self._known @ centred) / np.sqrt(own * theirs)
        best = int(np.argmax(correlation))
        return float(min(correlation[best], 1.0)), self.names[best]


def significant(values: np.ndarray) -> np.ndarray:
    """Keep about twelve significant digits."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        digits = np.nan_to_num(np.floor(np.log10(np.abs(values))), neginf=0)
        scale = 10.0 ** (11 - digits)
        return np.round(values * scale) / scale


def rank_turnover(rank: np.ndarray, previous: np.ndarray) -> float:
    """Mean absolute rank change over five sessions, scaled to 0..1.

    One means that ranks change as much as if they were drawn afresh.
    """
    change = np.abs(rank - rank[previous])[previous >= 0]
    return float(min(np.nanmean(change) / INDEPENDENT_RANK_CHANGE, 1.0))


def ranking_hash(rank: np.ndarray) -> str:
    """Fingerprint of the ranking itself: equal for expressions that rank identically."""
    return hashlib.sha256(np.round(rank, 6).astype(np.float32).tobytes()).hexdigest()
