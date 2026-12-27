"""Uncertainty for means of autocorrelated daily series, and multiple testing."""

from __future__ import annotations

import math

import numpy as np
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


def hac_lags(observations: int, horizon: int) -> int:
    """Newey-West lags: the larger of 2h and floor(4 (T/100)^(2/9)).

    Labels that overlap over h sessions make the series correlated up to lag h-1.
    Bartlett weights shrink with the lag. For h = 5, using only h-1 lags would discard
    about 40% of that covariance; 2h lags keep over 80% of it.
    """
    return max(2 * horizon, math.floor(4 * (observations / 100) ** (2 / 9)))


def hac_mean(series: np.ndarray, horizon: int) -> dict[str, float]:
    """Mean with a Newey-West t-statistic against zero (two-sided)."""
    x = series[np.isfinite(series)]
    lags = hac_lags(len(x), horizon)
    if len(x) <= 2 * lags or np.ptp(x) == 0:
        return {"mean": math.nan, "se": math.nan, "t": math.nan, "p": math.nan, "lags": lags}
    fit = sm.OLS(x, np.ones(len(x))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    return {
        "mean": float(fit.params[0]),
        "se": float(fit.bse[0]),
        "t": float(fit.tvalues[0]),
        "p": float(fit.pvalues[0]),
        "lags": lags,
    }


def block_length(observations: int, horizon: int) -> int:
    """Blocks of at least four horizons, so most overlap stays inside a block."""
    return max(4 * horizon, math.ceil(observations ** (1 / 3)))


def block_bootstrap_ci(
    series: np.ndarray, horizon: int, *, seed: int, draws: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    """Moving-block bootstrap percentile interval for the mean."""
    x = series[np.isfinite(series)]
    size = block_length(len(x), horizon)
    if len(x) < 2 * size:
        return math.nan, math.nan
    blocks = math.ceil(len(x) / size)
    starts = np.random.default_rng(seed).integers(0, len(x) - size + 1, size=(draws, blocks))
    total = np.concatenate([[0.0], np.cumsum(x)])
    sums = total[starts + size] - total[starts]
    # Trim the last block so that every resample has exactly len(x) observations.
    kept = len(x) - size * (blocks - 1)
    sums[:, -1] = total[starts[:, -1] + kept] - total[starts[:, -1]]
    tail = (1 - level) / 2
    low, high = np.quantile(sums.sum(axis=1) / len(x), [tail, 1 - tail])
    return float(low), float(high)


def adjusted_p_values(p_values: np.ndarray, method: str) -> np.ndarray:
    """False-discovery-rate adjustment; NaN inputs stay NaN and are not counted.

    ``fdr_bh`` is valid for independent or positively dependent tests. ``fdr_by`` is
    valid under any dependence but is more conservative.
    """
    out = np.full(len(p_values), np.nan)
    valid = np.isfinite(p_values)
    if valid.any():
        out[valid] = multipletests(p_values[valid], method=method)[1]
    return out
