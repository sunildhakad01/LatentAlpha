"""Target weights from scores and past returns. Nothing here sees a later price."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from sklearn.covariance import ledoit_wolf

Matrix = np.ndarray
CHECK = 1e-6  # largest constraint violation accepted from the solver


def ranked(scores: Matrix, eligible: Matrix) -> Matrix:
    """Eligible positions, best score first. Ties keep the order of the security list."""
    positions = np.nonzero(eligible & np.isfinite(scores))[0]
    return positions[np.argsort(-scores[positions], kind="stable")]


def equal_slots(size: int, chosen: Matrix, slots: int) -> Matrix:
    """1/slots each. With fewer securities than slots, the rest stays in cash."""
    weights = np.zeros(size)
    weights[chosen[:slots]] = 1 / slots
    return weights


def capped(raw: Matrix, total: float, cap: float) -> Matrix:
    """Scale positive ``raw`` to ``total`` with no weight above ``cap``.

    Excess is shared among the others in proportion. If all reach the cap, the remainder
    stays in cash.
    """
    weights, free = np.zeros(len(raw)), np.ones(len(raw), dtype=bool)
    while free.any():
        left = total - cap * (~free).sum()
        weights[free] = raw[free] / raw[free].sum() * left
        over = free & (weights > cap)
        if not over.any():
            break
        weights[over], free = cap, free & ~over
    return weights


def long_short(size: int, order: Matrix, names: int, long: float, short: float) -> Matrix:
    """Equal weights for the best and the worst ``names``; never the same security twice."""
    each, weights = min(names, len(order) // 2), np.zeros(size)
    if each:
        weights[order[:each]] = long / each
        weights[order[-each:]] = -short / each
    return weights


def covariance(returns: Matrix, minimum: int) -> Matrix | None:
    """Ledoit-Wolf covariance of (security, session) returns, over complete sessions."""
    complete = returns[:, np.isfinite(returns).all(axis=0)]
    if not len(complete) or complete.shape[1] < minimum:
        return None
    return ledoit_wolf(complete.T)[0]


@dataclass(frozen=True)
class Limits:
    max_weight: float
    gross: tuple[float, float]  # lowest and highest sum of absolute weights
    net: tuple[float, float]  # lowest and highest sum of weights
    max_turnover: float | None = None  # sum of absolute changes, including full exits
    max_beta: float | None = None  # largest absolute portfolio beta


@dataclass(frozen=True)
class Solution:
    weights: Matrix
    status: str  # "optimal", or why the fallback was used

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"


def minimum_variance(
    risk: Matrix | None,
    sides: Matrix,
    limits: Limits,
    fallback: Matrix,
    *,
    previous: Matrix | None = None,
    exits: float = 0.0,
    betas: Matrix | None = None,
) -> Solution:
    """Lowest-variance weights within the limits, or ``fallback`` if there are none.

    ``sides`` is +1 for securities that may be held long and -1 for shorts. Fixing the
    sides keeps gross exposure linear, so it can have a lower limit as well. ``previous``
    are earlier weights of the same securities; ``exits`` is the weight of dropped ones.
    """
    if risk is None:
        return Solution(fallback, "too little return history")
    if limits.max_beta is not None and (betas is None or not np.isfinite(betas).all()):
        return Solution(fallback, "beta unavailable")
    w = cp.Variable(len(sides))
    size = cp.multiply(sides, w)
    constraints = [
        size >= 0,
        size <= limits.max_weight,
        cp.sum(size) >= limits.gross[0],
        cp.sum(size) <= limits.gross[1],
        cp.sum(w) >= limits.net[0],
        cp.sum(w) <= limits.net[1],
    ]
    if limits.max_turnover is not None:
        change = w - (np.zeros(len(sides)) if previous is None else previous)
        constraints.append(cp.norm1(change) + exits <= limits.max_turnover)
    if limits.max_beta is not None:
        constraints.append(cp.abs(betas @ w) <= limits.max_beta)
    scale = np.trace(risk) / len(risk)
    problem = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(risk / scale))), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return Solution(fallback, "solver error")
    if problem.status != cp.OPTIMAL:
        return Solution(fallback, problem.status)
    if max(float(np.max(c.violation())) for c in constraints) > CHECK:
        return Solution(fallback, "limits violated")
    weights = sides * np.clip(sides * w.value, 0, limits.max_weight)
    return Solution(np.where(np.abs(weights) < CHECK, 0.0, weights), "optimal")
