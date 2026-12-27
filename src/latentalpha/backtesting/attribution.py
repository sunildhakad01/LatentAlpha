"""Regressions of portfolio excess returns on published risk factors."""

from __future__ import annotations

import math

import numpy as np
import statsmodels.api as sm

from latentalpha.backtesting.metrics import SESSIONS
from latentalpha.statistics.inference import block_length, hac_lags

HOLDING = 5  # sessions between rebalances
THREE_FACTORS = ("mkt_rf", "smb", "hml")
SIX_FACTORS = ("mkt_rf", "smb", "hml", "rmw", "cma", "mom")


def regress(excess: np.ndarray, factors: np.ndarray, names: tuple[str, ...]) -> dict:
    """Ordinary least squares with Newey-West errors. Alpha is a daily mean times 252."""
    if len(excess) != len(factors) or factors.shape[1] != len(names):
        raise ValueError("returns and factors are not aligned")
    if not (np.isfinite(excess).all() and np.isfinite(factors).all()):
        raise ValueError("returns and factors must be complete")
    lags = hac_lags(len(excess), HOLDING)
    fit = sm.OLS(excess, sm.add_constant(factors, has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    return {
        "observations": len(excess),
        "hac_lags": lags,
        "alpha_annual": float(fit.params[0] * SESSIONS),
        "alpha_se_annual": float(fit.bse[0] * SESSIONS),
        "alpha_t": float(fit.tvalues[0]),
        "alpha_p": float(fit.pvalues[0]),
        "r_squared": float(fit.rsquared),
        "betas": {
            n: {"beta": float(b), "t": float(t)}
            for n, b, t in zip(names, fit.params[1:], fit.tvalues[1:], strict=True)
        },
    }


def alpha_shortfall(
    net: np.ndarray, gross: np.ndarray, factors: np.ndarray, *, seed: int, draws: int = 2000
) -> dict:
    """Annual net alpha minus annual gross excess return, with a block-bootstrap interval."""

    def gap(rows: np.ndarray) -> float:
        x = np.column_stack([np.ones(len(rows)), factors[rows]])
        alpha = np.linalg.lstsq(x, net[rows], rcond=None)[0][0]
        return (alpha - gross[rows].mean()) * SESSIONS

    n = len(net)
    size = block_length(n, HOLDING)
    starts = np.random.default_rng(seed).integers(
        0, n - size + 1, size=(draws, math.ceil(n / size))
    )
    samples = [gap((s[:, None] + np.arange(size)).ravel()[:n]) for s in starts]
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"difference": gap(np.arange(n)), "ci_low": float(low), "ci_high": float(high)}
