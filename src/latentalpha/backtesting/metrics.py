"""Performance and risk measures. An undefined measure is None, never zero or infinity.

Daily figures are annualised with 252 sessions: means times 252, deviations times the
square root of 252.
"""

from __future__ import annotations

import math

import numpy as np

SESSIONS = 252
MIN_RISK = 20  # returns needed for a deviation or ratio
MIN_TAIL = 100  # returns needed for a 5% tail
FLAT = 1e-12  # a deviation below this counts as zero


def _ratio(mean: float, deviation: float) -> float | None:
    return None if deviation < FLAT else mean / deviation * math.sqrt(SESSIONS)


def drawdown(returns: np.ndarray) -> float:
    """Largest fall from a peak, as a negative number. The starting value is a peak."""
    wealth = np.concatenate([[1.0], np.cumprod(1 + returns)])
    return float((wealth / np.maximum.accumulate(wealth) - 1).min())


def beta(excess: np.ndarray, market: np.ndarray) -> float | None:
    ok = np.isfinite(excess) & np.isfinite(market)
    if ok.sum() < MIN_RISK or np.std(market[ok]) < FLAT:
        return None
    joint = np.cov(excess[ok], market[ok])
    return float(joint[0, 1] / joint[1, 1])


def summarise(
    returns: np.ndarray,
    risk_free: np.ndarray,
    *,
    market: np.ndarray | None = None,
    benchmark: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Measures for daily simple returns, aligned session by session with the others."""
    for other in (risk_free, market, benchmark):
        if other is not None and len(other) != len(returns):
            raise ValueError("series are not aligned")
    if not np.isfinite(returns).all() or not np.isfinite(risk_free).all():
        raise ValueError("returns and risk-free rates must be complete")
    n, excess = len(returns), returns - risk_free
    growth = float(np.prod(1 + np.maximum(returns, -1.0)))
    enough = n >= MIN_RISK
    fall = drawdown(np.maximum(returns, -1.0)) if n else None
    cagr = growth ** (SESSIONS / n) - 1 if n >= SESSIONS and growth > 0 else None
    out: dict[str, float | None] = {
        "sessions": n,
        "cumulative_return": growth - 1 if n else None,
        "cagr": cagr,
        "annual_volatility": float(returns.std(ddof=1)) * math.sqrt(SESSIONS) if enough else None,
        "sharpe": _ratio(excess.mean(), excess.std(ddof=1)) if enough else None,
        # Downside deviation counts every session; gains enter as zero.
        "sortino": _ratio(excess.mean(), math.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
        if enough
        else None,
        "max_drawdown": fall,
        "calmar": cagr / -fall if cagr is not None and fall < -FLAT else None,
        "information_ratio": None,
        "beta": None,
        "var_95": None,
        "cvar_95": None,
    }
    if n >= MIN_TAIL:
        cut = np.quantile(returns, 0.05)
        out["var_95"] = float(-cut)
        out["cvar_95"] = float(-returns[returns <= cut].mean())
    if enough and benchmark is not None:
        active = returns - benchmark
        out["information_ratio"] = _ratio(active.mean(), active.std(ddof=1))
    if market is not None:
        out["beta"] = beta(excess, market - risk_free)
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in out.items()}
