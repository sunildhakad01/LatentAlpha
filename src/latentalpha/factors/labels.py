"""Forward-return targets: enter at the open of t+1, exit at the open of t+1+h.

Prices are back-adjusted, so these are adjusted-price research returns, not returns
anyone could have earned. A missing entry or exit price leaves the label empty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.transforms import masked, percentile_rank

RETURN_TYPE = "adjusted_price_research_return"
LEVELS = 5


@dataclass(frozen=True)
class Labels:
    horizon: int
    forward: Matrix
    excess: Matrix  # minus the benchmark over the same sessions
    rank: Matrix  # cross-sectional percentile rank among members
    relevance: Matrix  # 0 (worst) to 4 (best); -1 where there is no label
    start: Matrix  # entry session position, -1 beyond the data
    end: Matrix  # exit session position, -1 beyond the data


def _lead(x: Matrix, n: int) -> Matrix:
    out = np.full_like(x, np.nan, dtype=float)
    if n < x.shape[1]:
        out[:, : x.shape[1] - n] = x[:, n:]
    return out


def forward_labels(m: MarketPanel, horizon: int, *, entry_lag: int = 1) -> Labels:
    if horizon < 1 or entry_lag < 1:
        raise ValueError("horizon and entry_lag must be at least one session")

    def forward_return(opens: Matrix) -> Matrix:
        return _lead(opens, entry_lag + horizon) / _lead(opens, entry_lag) - 1

    forward = masked(forward_return(m.open), m.member)
    rank = percentile_rank(forward)
    level = np.floor(np.nan_to_num(rank, nan=0.0) * LEVELS).astype(int)
    sessions = len(m.dates)
    position = np.arange(sessions)
    start, end = position + entry_lag, position + entry_lag + horizon
    return Labels(
        horizon=horizon,
        forward=forward,
        excess=forward - forward_return(m.market_open[None, :]),
        rank=rank,
        relevance=np.where(np.isnan(rank), -1, level),
        start=np.where(start < sessions, start, -1),
        end=np.where(end < sessions, end, -1),
    )
