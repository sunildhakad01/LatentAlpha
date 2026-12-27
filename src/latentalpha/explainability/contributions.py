"""Additive explanations: base value + contributions = the model's own score.

A contribution says how the model used an input. It does not say that the input moves
prices: correlated inputs share credit, and a model can use noise.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import lightgbm
import numpy as np
import shap
from scipy.stats import spearmanr

from latentalpha.factors.panel import Matrix
from latentalpha.models.estimators import Fitted
from latentalpha.statistics import evaluation


@dataclass(frozen=True)
class Explainable:
    """One fitted model. ``x`` always means its raw inputs, in ``features`` order."""

    features: list[str]
    predict: Callable[[Matrix], Matrix]
    explain: Callable[[Matrix], tuple[Matrix, float]]
    method: str


def _tree_values(booster: lightgbm.Booster, x: Matrix) -> tuple[Matrix, float]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")
        values = explainer.shap_values(x, check_additivity=False)
    return np.asarray(values, dtype=float), float(np.ravel(explainer.expected_value)[0])


def from_booster(booster: lightgbm.Booster, features: list[str]) -> Explainable:
    if booster.num_feature() != len(features):
        raise ValueError("the saved model has another number of inputs")
    return Explainable(
        features=features,
        predict=booster.predict,
        explain=lambda x: _tree_values(booster, x),
        method="SHAP TreeExplainer, tree path dependent",
    )


def from_linear(model: Fitted, features: list[str]) -> Explainable:
    """Coefficient times standardised input. The base is the average training target."""
    if model.spec.pca or model.spec.kind not in ("ridge", "elastic_net"):
        raise ValueError("only linear models on original inputs have direct contributions")
    prepare = model.preprocessing.transform

    def explain(x: Matrix) -> tuple[Matrix, float]:
        return prepare(x) * model.model.coef_, float(model.model.intercept_)

    return Explainable(
        features=features,
        predict=lambda x: model.model.predict(prepare(x)),
        explain=explain,
        method="coefficient x standardised input",
    )


def additivity_gap(values: Matrix, base: float, score: Matrix) -> float:
    return float(np.abs(values.sum(axis=1) + base - score).max())


def global_summary(values: Matrix, x: Matrix) -> list[dict]:
    """Per input: size, sign balance and direction of its contributions."""
    size = np.abs(values).mean(axis=0)
    total = size.sum()
    rows = []
    for j in range(values.shape[1]):
        c, v = values[:, j], x[:, j]
        ok = np.isfinite(v)
        varied = ok.sum() > 2 and np.ptp(c[ok]) > 0 and np.ptp(v[ok]) > 0
        rows.append(
            {
                "mean_abs": float(size[j]),
                "share": float(size[j] / total) if total > 0 else 0.0,
                "mean_positive": float(np.maximum(c, 0).mean()),
                "mean_negative": float(np.minimum(c, 0).mean()),
                # +1: high values always raise the score; -1: always lower it; None: unused.
                "direction": float(spearmanr(v[ok], c[ok])[0]) if varied else None,
                "missing_share": float(1 - ok.mean()),
            }
        )
    return rows


def by_value(values: Matrix, x: Matrix, bins: int, min_rows: int = 1) -> list[list[dict]]:
    """Mean contribution per band of the input's percentile. Band 0 holds missing values."""
    band = np.where(np.isnan(x), 0, 1 + np.clip((np.nan_to_num(x) + 0.5) * bins, 0, bins - 1))
    band = band.astype(int)
    return [
        [
            {
                "band": b,
                "rows": int((band[:, j] == b).sum()),
                "mean_contribution": float(values[band[:, j] == b, j].mean()),
            }
            for b in range(bins + 1)
            if (band[:, j] == b).sum() >= min_rows
        ]
        for j in range(values.shape[1])
    ]


def stability(shares: dict[int, dict[str, float]], top: int = 5) -> dict:
    """Agreement of importance between folds. An input a fold did not use counts as zero."""
    names = sorted({n for table in shares.values() for n, s in table.items() if s > 0})
    if len(shares) < 2 or len(names) < 3:
        return {"rank_correlation": None, "lowest_pair": None, "top_overlap": None}
    table = {y: np.array([s.get(n, 0.0) for n in names]) for y, s in shares.items()}

    def leaders(row: Matrix) -> set[str]:
        return {names[i] for i in np.argsort(-row, kind="stable")[:top] if row[i] > 0}

    rho, overlap = [], []
    for a, b in itertools.combinations(table.values(), 2):
        rho.append(float(spearmanr(a, b)[0]))
        overlap.append(len(leaders(a) & leaders(b)) / len(leaders(a) | leaders(b)))
    return {
        "rank_correlation": float(np.mean(rho)),
        "lowest_pair": float(np.min(rho)),
        "top_overlap": float(np.mean(overlap)),
    }


def session_ic(score: Matrix, target: Matrix, session: Matrix) -> Matrix:
    """Rank IC per session for rows sorted by session."""
    days, index, sizes = np.unique(session, return_inverse=True, return_counts=True)
    slot = np.arange(len(session)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    table = np.full((2, sizes.max(), len(days)), np.nan)
    table[0, slot, index], table[1, slot, index] = score, target
    return np.nan_to_num(evaluation.rank_ic(table[0], table[1]))


def permutation_drop(
    model: Explainable, x: Matrix, target: Matrix, session: Matrix, repeats: int, seed: int
) -> tuple[Matrix, Matrix]:
    """Daily IC, and daily IC lost when one input is shuffled among a session's stocks.

    Shuffling inside the session keeps each day's distribution and breaks only the link
    between stock and value. Returns (sessions,) and (inputs, sessions).
    """
    if np.any(np.diff(session) < 0):
        raise ValueError("rows must be sorted by session")
    original = session_ic(model.predict(x), target, session)
    lost = np.zeros((x.shape[1], len(original)))
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        order = np.lexsort((rng.random(len(session)), session))
        for j in range(x.shape[1]):
            changed = x.copy()
            changed[:, j] = x[order, j]
            lost[j] += (original - session_ic(model.predict(changed), target, session)) / repeats
    return original, lost
