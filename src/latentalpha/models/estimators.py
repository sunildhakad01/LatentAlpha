"""Models behind one interface: fit on training rows, score any rows.

Scores order the stocks within a session. They are not expected returns.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from lightgbm import LGBMRanker, LGBMRegressor, early_stopping
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from latentalpha.config import LightGBMConfig
from latentalpha.factors.panel import Matrix
from latentalpha.models.dataset import Dataset

PCA_VARIANCE = 0.95
PATIENCE = 50
MIN_TREES = 20
RANKING_CUTS = (10, 20)


@dataclass(frozen=True)
class Spec:
    """``kind`` is ridge, elastic_net, lgbm_regressor or lgbm_ranker."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    pca: bool = False
    # Trailing training sessions used to choose the number of trees; 0 trains them all.
    early_stopping_days: int = 0


@dataclass(frozen=True)
class Fitted:
    spec: Spec
    columns: Matrix
    preprocessing: Pipeline | None
    model: Any
    trees: int | None

    def predict(self, data: Dataset, rows: Matrix) -> Matrix:
        x = data.x[np.ix_(rows, self.columns)]
        if self.preprocessing is not None:
            x = self.preprocessing.transform(x)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return self.model.predict(x)

    def importance(self) -> Matrix | None:
        """Share of total split gain, or of absolute coefficients. None after PCA."""
        if self.spec.pca:
            return None
        if self.spec.kind.startswith("lgbm"):
            weight = self.model.booster_.feature_importance("gain")
        else:
            weight = np.abs(self.model.coef_)
        total = weight.sum()
        return weight / total if total > 0 else weight


def starting_parameters(config: LightGBMConfig) -> dict[str, Any]:
    return {
        "learning_rate": config.learning_rate,
        "n_estimators": config.n_estimators,
        "num_leaves": config.num_leaves,
        "max_depth": config.max_depth,
        "min_child_samples": config.min_child_samples,
        "colsample_bytree": config.feature_fraction,
        "reg_alpha": 0.0,
        "reg_lambda": config.l2,
    }


def _preprocessing(spec: Spec) -> Pipeline | None:
    """Learned transformations, always fitted on training rows alone."""
    if spec.kind.startswith("lgbm") and not spec.pca:
        return None  # trees handle missing values and need no scaling
    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ]
    if spec.pca:
        steps.append(("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full")))
    return Pipeline(steps)


def _estimator(spec: Spec, seed: int, threads: int, **override: Any) -> Any:
    if spec.kind == "ridge":
        return Ridge(**spec.params)
    if spec.kind == "elastic_net":
        return ElasticNet(**spec.params)
    fixed = {
        "random_state": seed,
        "n_jobs": threads,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    params = spec.params | fixed | override
    if spec.kind == "lgbm_regressor":
        return LGBMRegressor(objective="regression", **params)
    if spec.kind == "lgbm_ranker":
        return LGBMRanker(objective="lambdarank", **params)
    raise ValueError(f"unknown model kind {spec.kind}")


def _targets(spec: Spec, data: Dataset, rows: Matrix) -> dict[str, Any]:
    if spec.kind == "lgbm_ranker":
        return {"y": data.relevance[rows], "group": data.group_sizes(rows)}
    return {"y": data.y[rows]}


def stopping_split(data: Dataset, train: Matrix, days: int) -> tuple[Matrix, Matrix]:
    """Split training sessions into an earlier part and a tail, purging between them."""
    tail = train[-days:]
    ends = data.label.end[train[:-days]]
    return train[:-days][ends < tail[0]], tail


def fit(
    spec: Spec, data: Dataset, train: Matrix, columns: Matrix, *, seed: int, threads: int
) -> Fitted:
    """Fit on the given training sessions. No other session is read."""
    trees = None
    if spec.early_stopping_days:
        early, tail = stopping_split(data, train, spec.early_stopping_days)
        probe = _fit_once(spec, data, early, columns, seed, threads, tail=tail)
        trees = max(probe.model.best_iteration_ or probe.model.n_estimators, MIN_TREES)
    return _fit_once(spec, data, train, columns, seed, threads, trees=trees)


def _fit_once(
    spec: Spec,
    data: Dataset,
    train: Matrix,
    columns: Matrix,
    seed: int,
    threads: int,
    *,
    tail: Matrix | None = None,
    trees: int | None = None,
) -> Fitted:
    rows = data.rows(train)
    x = data.x[np.ix_(rows, columns)]
    preprocessing = _preprocessing(spec)
    if preprocessing is not None:
        x = preprocessing.fit_transform(x)
    override = {"n_estimators": trees} if trees else {}
    model = _estimator(spec, seed, threads, **override)
    options = _targets(spec, data, rows)
    if tail is not None:
        held = data.rows(tail)
        held_x = data.x[np.ix_(held, columns)]
        if preprocessing is not None:
            held_x = preprocessing.transform(held_x)
        target = _targets(spec, data, held)
        options |= {
            "eval_X": held_x,
            "eval_y": target["y"],
            "callbacks": [early_stopping(PATIENCE, first_metric_only=True, verbose=False)],
        }
        if spec.kind == "lgbm_ranker":
            options |= {"eval_group": [target["group"]], "eval_at": [RANKING_CUTS[1]]}
    model.fit(x, **options)
    if trees is None and spec.kind.startswith("lgbm"):
        trees = model.n_estimators
    return Fitted(spec, columns, preprocessing, model, trees)
