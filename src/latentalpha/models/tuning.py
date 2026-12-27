"""Parameter search inside the years before the first validation year.

Objective: mean daily rank IC, averaged over half-years, less a penalty times the
standard deviation of those half-year averages. Every trial is recorded.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import optuna

from latentalpha.factors.panel import Matrix
from latentalpha.models.dataset import Dataset
from latentalpha.models.estimators import Spec, fit
from latentalpha.statistics import evaluation
from latentalpha.validation.splits import YearFold

RIDGE_GRID = tuple({"alpha": a} for a in (1e2, 1e3, 1e4, 1e5, 1e6))
ELASTIC_NET_GRID = tuple(
    {"alpha": a, "l1_ratio": r} for a in (1e-4, 3e-4, 1e-3, 3e-3) for r in (0.2, 0.8)
)


@dataclass
class Search:
    family: str
    trials: list[dict] = field(default_factory=list)
    daily_ic: list[Matrix] = field(default_factory=list)

    @property
    def best(self) -> dict:
        """Highest objective; the earliest trial wins a tie."""
        return max(self.trials, key=lambda t: (t["objective"], -t["trial"]))


def stable_ic(ic: Matrix, dates: list, penalty: float) -> tuple[float, float]:
    """Return the penalised objective and the plain mean of half-year mean ICs."""
    halves = np.array([2 * d.year + (d.month > 6) for d in dates])
    # A constant score ranks nothing: its undefined IC counts as zero.
    ic = np.nan_to_num(ic)
    means = np.array([ic[halves == h].mean() for h in np.unique(halves)])
    spread = means.std(ddof=1) if len(means) > 1 else 0.0
    return float(means.mean() - penalty * spread), float(means.mean())


def daily_ic(data: Dataset, sessions: Matrix, rows: Matrix, scores: Matrix) -> Matrix:
    matrix = data.to_matrix(rows, scores)[:, sessions]
    return evaluation.rank_ic(matrix, data.label.forward[:, sessions])


def search(
    family: str,
    data: Dataset,
    folds: list[YearFold],
    columns: list[Matrix],
    *,
    trials: int,
    penalty: float,
    seed: int,
    threads: int,
    starting: dict | None = None,
    early_stopping_days: int = 0,
) -> Search:
    """Grid for linear models, seeded TPE for LightGBM."""
    found = Search(family)
    sessions = np.concatenate([f.validation for f in folds])
    dates = [data.dates[i] for i in sessions]

    def evaluate(spec: Spec) -> float:
        ics, trees = [], []
        for fold, chosen in zip(folds, columns, strict=True):
            fitted = fit(spec, data, fold.train, chosen, seed=seed, threads=threads)
            rows = data.rows(fold.validation)
            ics.append(daily_ic(data, fold.validation, rows, fitted.predict(data, rows)))
            trees.append(fitted.trees)
        ic = np.concatenate(ics)
        objective, mean = stable_ic(ic, dates, penalty)
        found.trials.append(
            {
                "trial": len(found.trials),
                "params": spec.params,
                "objective": objective,
                "mean_ic": mean,
                "trees": trees if trees[0] else None,
            }
        )
        found.daily_ic.append(ic)
        return objective

    if not family.startswith("lgbm"):
        for params in RIDGE_GRID if family == "ridge" else ELASTIC_NET_GRID:
            evaluate(Spec(family, dict(params)))
        return found

    base = Spec(family, early_stopping_days=early_stopping_days)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: v for k, v in starting.items() if k in SPACE})
    study.optimize(
        lambda trial: evaluate(
            replace(base, params=starting | {k: draw(trial) for k, draw in SPACE.items()})
        ),
        n_trials=trials,
    )
    return found


SPACE: dict[str, Callable[[optuna.Trial], float]] = {
    "learning_rate": lambda t: t.suggest_float("learning_rate", 0.01, 0.15, log=True),
    "num_leaves": lambda t: t.suggest_int("num_leaves", 7, 63),
    "max_depth": lambda t: t.suggest_int("max_depth", 2, 8),
    "min_child_samples": lambda t: t.suggest_int("min_child_samples", 50, 2000, log=True),
    "colsample_bytree": lambda t: t.suggest_float("colsample_bytree", 0.4, 1.0),
    "reg_alpha": lambda t: t.suggest_float("reg_alpha", 0.0, 10.0),
    "reg_lambda": lambda t: t.suggest_float("reg_lambda", 0.01, 100.0, log=True),
}
