"""How much of a best result may come from picking it among many.

Methods: Bailey, Borwein, Lopez de Prado and Zhu (probability of backtest overfitting) and
Bailey and Lopez de Prado (deflated Sharpe ratio). The papers could not be opened from this
environment, so the formulas were not compared with the originals. Tests check behaviour.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649015329


def _sharpe(total: np.ndarray, squares: np.ndarray, n: np.ndarray) -> np.ndarray:
    mean = total / n
    variance = squares / n - mean**2
    return np.where(variance > 1e-18, mean / np.sqrt(np.maximum(variance, 1e-18)), 0.0)


def probability_of_overfitting(returns: np.ndarray, *, blocks: int = 16) -> dict:
    """Combinatorially symmetric cross-validation over (session, configuration) returns.

    Time is cut into blocks. For each way to use half of them, the best configuration on
    that half is ranked on the other half. The result is the share of splits in which it
    lands in the lower half.
    """
    sessions, configurations = returns.shape
    if blocks % 2 or sessions < 2 * blocks or configurations < 2:
        raise ValueError("need an even number of blocks, enough sessions and two configurations")
    parts = np.array_split(np.arange(sessions), blocks)
    total = np.array([returns[p].sum(axis=0) for p in parts])
    squares = np.array([(returns[p] ** 2).sum(axis=0) for p in parts])
    size = np.array([len(p) for p in parts], dtype=float)
    inside = np.zeros((math.comb(blocks, blocks // 2), blocks))
    for row, chosen in enumerate(itertools.combinations(range(blocks), blocks // 2)):
        inside[row, chosen] = 1
    outside = 1 - inside
    first = _sharpe(inside @ total, inside @ squares, (inside @ size)[:, None])
    second = _sharpe(outside @ total, outside @ squares, (outside @ size)[:, None])
    best = np.argmax(first, axis=1)
    score = second[np.arange(len(best)), best][:, None]
    # Middle rank for ties, so identical configurations give one half.
    rank = (second < score).sum(axis=1) + 0.5 * ((second == score).sum(axis=1) + 1)
    share = rank / (configurations + 1)
    return {
        "probability": float(np.mean((share < 0.5) + 0.5 * (share == 0.5))),
        "splits": len(best),
        "configurations": configurations,
        "median_rank_share": float(np.median(share)),
    }


def deflated_sharpe(returns: np.ndarray, trial_sharpes: np.ndarray, trials: int) -> dict:
    """Probability that the true Sharpe ratio beats the best expected from luck alone.

    ``trial_sharpes`` are per-session ratios of the configurations tried. Only their spread
    is used; ``trials`` may be larger when earlier choices also counted.
    """
    n, sharpe = len(returns), returns.mean() / returns.std(ddof=1)
    spread = float(np.std(trial_sharpes, ddof=1))
    luck = spread * (
        (1 - EULER) * norm.ppf(1 - 1 / trials) + EULER * norm.ppf(1 - 1 / (trials * math.e))
    )
    width = 1 - skew(returns) * sharpe + (kurtosis(returns, fisher=False) - 1) / 4 * sharpe**2
    return {
        "trials": trials,
        "sharpe_annual": float(sharpe * math.sqrt(252)),
        "luck_threshold_annual": float(luck * math.sqrt(252)),
        "probability": float(norm.cdf((sharpe - luck) * math.sqrt(n - 1) / math.sqrt(width))),
    }
