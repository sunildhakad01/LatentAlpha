"""Synthetic noise markets for factor tests. These are not market data."""

from dataclasses import fields, replace
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from latentalpha.config import load_config
from latentalpha.data.calendar import sessions
from latentalpha.factors.panel import MarketPanel
from latentalpha.models.dataset import build_dataset


def noise_market(securities=30, sessions=330, seed=0, missing=0.0) -> MarketPanel:
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.01, sessions)
    beta = rng.uniform(0.5, 1.5, (securities, 1))
    close = 50 * np.exp(np.cumsum(beta * market + rng.normal(0, 0.02, (securities, sessions)), 1))
    open_ = close * np.exp(rng.normal(0, 0.01, close.shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, close.shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, close.shape)))
    volume = np.exp(rng.normal(13, 0.5, close.shape))
    gone = rng.random(close.shape) < missing
    for matrix in (open_, high, low, close, volume):
        matrix[gone] = np.nan
    index = 100 * np.exp(np.cumsum(market))
    return MarketPanel(
        dates=[date(2010, 1, 1) + timedelta(days=i) for i in range(sessions)],
        security_ids=[f"s{i}" for i in range(securities)],
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        member=np.ones(close.shape, dtype=bool),
        market_open=index * 1.001,
        market_close=index,
    )


def altered(m: MarketPanel, edit) -> MarketPanel:
    """Copy with ``edit(name, matrix)`` applied to every price and volume array."""
    arrays = {f.name for f in fields(m)} - {"dates", "security_ids", "member"}
    copies = {name: getattr(m, name).copy() for name in arrays}
    for name, matrix in copies.items():
        edit(name, matrix)
    return replace(m, **copies)


@lru_cache(maxsize=1)
def modelling_data():
    """A noise data set on real session dates, with a small experiment configuration."""
    config = load_config(Path(__file__).parents[1] / "configs/demo.yaml")
    boosted = config.models.lightgbm.model_copy(update={"n_estimators": 30})
    models = config.models.model_copy(
        update={"optuna_trials": 2, "early_stopping_days": 60, "lightgbm": boosted}
    )
    config = config.model_copy(update={"models": models})
    return build_dataset(modelling_market(), config), config


@lru_cache(maxsize=1)
def modelling_market() -> MarketPanel:
    """The market behind ``modelling_data``."""
    config = load_config(Path(__file__).parents[1] / "configs/demo.yaml")
    last = config.models.holdout_start - timedelta(days=1)
    return noise_on_sessions(config.data.start, last)


def noise_on_sessions(start: date, end: date) -> MarketPanel:
    days = sessions(start, end)["session_date"].to_list()
    m = noise_market(sessions=len(days), seed=5, missing=0.001)
    # As in the real panel, most stored prices belong to stocks outside the universe at the
    # time. Without such rows, a calculation that forgets the membership mask looks right.
    rng = np.random.default_rng(8)
    member = np.zeros_like(m.member)
    for first in range(252, len(days), 63):
        member[rng.permutation(len(member))[:25], first : first + 63] = True
    return replace(m, dates=days, member=member)
