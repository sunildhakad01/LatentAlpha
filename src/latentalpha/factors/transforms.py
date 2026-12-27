"""Cross-sectional processing. Each session is handled alone, over universe members."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

Matrix = np.ndarray


def masked(x: Matrix, member: Matrix) -> Matrix:
    return np.where(member & np.isfinite(x), x, np.nan)


def ranks(x: Matrix) -> Matrix:
    """Average ranks from 1 down each column (session); NaN stays NaN."""
    missing = np.isnan(x)
    # Missing values sort last, so they do not disturb the ranks of present ones.
    order = rankdata(np.where(missing, np.inf, x), axis=0)
    return np.where(missing, np.nan, order)


def percentile_rank(x: Matrix) -> Matrix:
    """Ranks mapped to the open interval (0, 1): (rank - 0.5) / count."""
    count = np.isfinite(x).sum(axis=0)
    return (ranks(x) - 0.5) / np.where(count == 0, 1, count)


def winsorise(x: Matrix, tail: float = 0.01) -> Matrix:
    """Clip each session at its own ``tail`` and ``1 - tail`` quantiles."""
    out = x.copy()
    present = np.isfinite(x).any(axis=0)
    low, high = np.nanquantile(x[:, present], [tail, 1 - tail], axis=0)
    out[:, present] = np.clip(x[:, present], low, high)
    return out


def robust_zscore(x: Matrix) -> Matrix:
    """(x - median) / (1.4826 * MAD); NaN on sessions where the MAD is zero."""
    out = np.full(x.shape, np.nan)
    present = np.isfinite(x).any(axis=0)
    values = x[:, present]
    middle = np.nanmedian(values, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(values - middle), axis=0)
    out[:, present] = (values - middle) / np.where(spread == 0, np.nan, spread)
    return out


def fill_neutral(score: Matrix, member: Matrix, neutral: float = 0.0) -> Matrix:
    """Give members with no score the neutral value. For model inputs only.

    Statistics never use this: they drop missing pairs instead.
    """
    return np.where(member & np.isnan(score), neutral, score)
