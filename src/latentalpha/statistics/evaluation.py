"""Single-factor evaluation: rank IC, quintile portfolios, turnover, redundancy."""

from __future__ import annotations

import numpy as np

from latentalpha.factors.transforms import percentile_rank, ranks

Matrix = np.ndarray
MIN_CROSS_SECTION = 20


def rank_ic(factor: Matrix, forward: Matrix) -> Matrix:
    """Spearman correlation for each session, over securities with both values."""
    both = np.isfinite(factor) & np.isfinite(forward)
    x = ranks(np.where(both, factor, np.nan))
    y = ranks(np.where(both, forward, np.nan))
    count = both.sum(axis=0)
    usable = count >= MIN_CROSS_SECTION
    out = np.full(factor.shape[1], np.nan)
    x, y, n = x[:, usable], y[:, usable], count[usable]
    dx = np.nan_to_num(x - np.nansum(x, axis=0) / n)
    dy = np.nan_to_num(y - np.nansum(y, axis=0) / n)
    scale = np.sqrt((dx**2).sum(axis=0) * (dy**2).sum(axis=0))
    out[usable] = (dx * dy).sum(axis=0) / np.where(scale == 0, np.nan, scale)
    return out


def quantile_groups(factor: Matrix, groups: int = 5) -> Matrix:
    """Group 1 (lowest) to ``groups`` for each session; 0 where the factor is missing."""
    rank = percentile_rank(factor)
    return np.where(np.isnan(rank), 0, np.floor(np.nan_to_num(rank) * groups).astype(int) + 1)


def quantile_returns(group: Matrix, forward: Matrix, groups: int = 5) -> Matrix:
    """Equal-weighted mean forward return, shape (groups, sessions)."""
    out = np.full((groups, group.shape[1]), np.nan)
    present = np.isfinite(forward)
    value = np.nan_to_num(forward)
    for g in range(1, groups + 1):
        chosen = (group == g) & present
        count = chosen.sum(axis=0)
        total = np.where(chosen, value, 0).sum(axis=0)
        out[g - 1] = total / np.where(count == 0, np.nan, count)
    return out


def turnover(group: Matrix, step: int, groups: int = 5) -> Matrix:
    """Share of the top and bottom groups replaced after ``step`` sessions (one way)."""
    out = np.full(group.shape[1], np.nan)
    now, before = group[:, step:], group[:, :-step]
    parts = []
    for g in (1, groups):
        held = (before == g).sum(axis=0)
        kept = ((now == g) & (before == g)).sum(axis=0)
        parts.append(1 - kept / np.where(held == 0, np.nan, held))
    out[step:] = np.mean(parts, axis=0)
    # A session with no groups at all has no portfolio to compare.
    out[step:][(now > 0).sum(axis=0) == 0] = np.nan
    return out


def rank_correlations(scores: Matrix) -> Matrix:
    """Pooled within-session rank correlation for every pair of factors.

    ``scores`` has one row per factor and one column per (security, session), holding
    percentile ranks taken within the session.
    """
    present = np.isfinite(scores).astype(float)
    z = np.nan_to_num(scores - 0.5)
    own = (z**2) @ present.T  # own[i, j]: variation of i where j is also present
    scale = np.sqrt(own * own.T)
    return (z @ z.T) / np.where(scale == 0, np.nan, scale)
