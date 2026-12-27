"""A rule-based market regime for each session, known after that session's close."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from latentalpha.config import RegimeConfig
from latentalpha.factors import panel
from latentalpha.factors.panel import Matrix
from latentalpha.statistics.inference import hac_lags

NAMES = ("high_volatility", "bullish", "bearish", "sideways")
UNKNOWN = "unknown"
MIN_SESSIONS, MIN_EPISODES = 60, 3


def trailing_percentile(series: Matrix, days: int, minimum: int) -> Matrix:
    """Share of the previous ``days`` values below today's. Today is not in the sample."""
    out = np.full(len(series), np.nan)
    for t in range(1, len(series)):
        past = series[max(0, t - days) : t]
        past = past[np.isfinite(past)]
        if len(past) >= minimum and np.isfinite(series[t]):
            out[t] = (past < series[t]).mean()
    return out


def classify(close: Matrix, config: RegimeConfig) -> dict[str, Matrix]:
    """High volatility first; every other session by its trailing benchmark return."""
    prices = close[None, :]
    trailing = panel.change(prices, config.return_days)[0]
    volatility = panel.std(panel.change(prices, 1), config.volatility_days)[0]
    percentile = trailing_percentile(volatility, config.percentile_days, config.percentile_min_days)
    regime = np.select(
        [
            np.isnan(percentile) | np.isnan(trailing),
            percentile >= config.high_volatility,
            trailing > config.bullish_above,
            trailing < config.bearish_below,
        ],
        [UNKNOWN, *NAMES[:3]],
        NAMES[3],
    )
    return {"regime": regime, "volatility_percentile": percentile, "trailing_return": trailing}


def episodes(regime: Matrix, name: str) -> int:
    inside = regime == name
    return int(inside[0]) + int((inside[1:] & ~inside[:-1]).sum())


def performance(ic: Matrix, regime: Matrix, horizon: int) -> dict:
    """Mean IC in each regime, and one test that all are equal. HAC errors."""
    ok = np.isfinite(ic) & (regime != UNKNOWN)
    y, r = ic[ok], regime[ok]
    rows = {n: {"sessions": int((r == n).sum()), "episodes": episodes(regime, n)} for n in NAMES}
    for row in rows.values():
        row |= {"mean_ic": None, "t": None}
        row["enough"] = row["sessions"] >= MIN_SESSIONS and row["episodes"] >= MIN_EPISODES
    present = [n for n in NAMES if rows[n]["sessions"] >= 20]
    p = None
    if len(present) > 1 and np.ptp(y) > 0:
        keep = np.isin(r, present)
        dummies = np.column_stack([r[keep] == n for n in present]).astype(float)
        fit = sm.OLS(y[keep], dummies).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": hac_lags(int(keep.sum()), horizon), "use_correction": True},
        )
        for i, n in enumerate(present):
            rows[n] |= {"mean_ic": float(fit.params[i]), "t": float(fit.tvalues[i])}
        contrast = np.column_stack([-np.ones(len(present) - 1), np.eye(len(present) - 1)])
        p = float(fit.wald_test(contrast, scalar=True, use_f=False).pvalue)
    return {"regimes": rows, "equal_p": p}
