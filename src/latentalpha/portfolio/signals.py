"""Scores for every universe member at each decision, and the weekly timetable.

The saved out-of-fold predictions cover only stocks whose later return is known. Trading
from them would use that knowledge, so models are refitted on the same windows and score
every member.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import numpy as np

from latentalpha.config import ResearchConfig
from latentalpha.data.calendar import sessions as trading_sessions
from latentalpha.discovery import expression
from latentalpha.discovery.experiment import symbolic_values
from latentalpha.factors import registry
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.transforms import masked, percentile_rank
from latentalpha.models.dataset import Dataset
from latentalpha.models.estimators import Spec, fit
from latentalpha.models.experiment import PRIMARY_FEATURES, feature_sets, windows

MOMENTUM = "momentum_12_1"
SIGNALS = (MOMENTUM, "ridge", "lgbm_regressor_tuned", "symbolic")


def weekly_schedule(dates: list, first: int) -> list[tuple[int, int]]:
    """(decision, execution) positions: the last session of a week and the next session.

    Weeks come from the exchange calendar, which is published in advance. A week that
    continues past the loaded data is not mistaken for a complete one.
    """
    calendar = trading_sessions(dates[0], dates[-1] + timedelta(days=14))["session_date"].to_list()
    if calendar[: len(dates)] != list(dates):
        raise ValueError("dates are not consecutive exchange sessions")
    week = [d.isocalendar()[:2] for d in calendar]
    return [(t, t + 1) for t in range(first, len(dates) - 1) if week[t] != week[t + 1]]


def member_rows(m: MarketPanel, data: Dataset, needed: set[str]) -> Dataset:
    """The modelling table for all members, with or without a later return."""
    session, security = np.nonzero(m.member.T)
    x = np.full((len(session), len(data.features)), np.nan, dtype=np.float32)
    for factor in registry.REGISTRY:
        if factor.id in needed:
            ranks = percentile_rank(masked(factor.compute(m), m.member)) - 0.5
            x[:, data.features.index(factor.id)] = ranks[security, session]
    unknown = np.full(len(session), np.nan)
    return replace(data, x=x, y=unknown, relevance=unknown, session=session, security=security)


def score_members(
    m: MarketPanel,
    data: Dataset,
    config: ResearchConfig,
    params: dict,
    definition: str | None,
) -> dict[str, Matrix]:
    """(security, session) scores; NaN outside the validation years or the universe.

    A model without parameters and a missing expression give no score.
    """
    folds = windows(data, config)[1]
    columns = [feature_sets(data, f.train)[PRIMARY_FEATURES] for f in folds]
    table = member_rows(m, data, {data.features[c] for chosen in columns for c in chosen})
    specs = {
        "ridge": Spec("ridge", params.get("ridge", {})),
        "lgbm_regressor_tuned": Spec(
            "lgbm_regressor",
            params.get("lgbm_regressor_tuned", {}),
            early_stopping_days=config.models.early_stopping_days,
        ),
    }
    year = np.array([d.year for d in m.dates])
    out = {}
    for name, spec in specs.items():
        if name not in params:
            continue
        out[name] = np.full(m.close.shape, np.nan)
        for fold, chosen in zip(folds, columns, strict=True):
            model = fit(
                spec,
                data,
                fold.train,
                chosen,
                seed=config.seed,
                threads=config.models.lightgbm.threads,
            )
            rows = table.rows(np.nonzero(year == fold.year)[0])
            out[name][table.security[rows], table.session[rows]] = model.predict(table, rows)

    momentum = next(f for f in registry.REGISTRY if f.id == "mom_252_21")
    out[MOMENTUM] = masked(momentum.compute(m), m.member)
    if definition is not None:
        tree = expression.parse(definition, [f.id for f in registry.REGISTRY])
        out["symbolic"] = symbolic_values(m, [SimpleNamespace(tree=tree)])[0].astype(float)
    scored = np.isin(year, [f.year for f in folds])
    return {name: np.where(scored, out[name], np.nan) for name in SIGNALS if name in out}
