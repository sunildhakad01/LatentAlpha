"""Ranking and regression metrics for scores on a security-by-session matrix."""

from __future__ import annotations

import numpy as np

from latentalpha.factors.panel import Matrix


def ndcg(score: Matrix, relevance: Matrix, k: int) -> Matrix:
    """NDCG@k per session with gain 2^relevance - 1, as LightGBM defines it.

    ``relevance`` is negative where there is no label. Ties keep the security order.
    """
    usable = np.isfinite(score) & (relevance >= 0)
    gain = np.where(usable, 2.0 ** np.maximum(relevance, 0) - 1, 0.0)
    discount = 1 / np.log2(np.arange(2, k + 2))

    def top(key: Matrix) -> Matrix:
        order = np.argsort(np.where(usable, -key, np.inf), axis=0, kind="stable")[:k]
        return discount[: len(order)] @ np.take_along_axis(gain, order, axis=0)

    ideal = top(gain)
    return top(np.nan_to_num(score)) / np.where(ideal == 0, np.nan, ideal)


def regression_errors(prediction: Matrix, target: Matrix) -> dict[str, float]:
    """Errors on the centred rank target, against always predicting zero.

    Zero is the middle rank: the forecast of someone with no view on any stock.
    """
    error = target - prediction
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "r2_vs_middle_rank": float(1 - (error**2).sum() / (target**2).sum()),
        "reference_mae": float(np.abs(target).mean()),
        "reference_rmse": float(np.sqrt((target**2).mean())),
    }
