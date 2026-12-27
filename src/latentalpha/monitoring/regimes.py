"""A rule-based market regime for each session, known after that session's close."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from latentalpha.config import RegimeConfig
from latentalpha.factors import panel
from latentalpha.factors.panel import Matrix
from latentalpha.statistics.inference import adjusted_p_values, hac_lags

NAMES = ("high_volatility", "bullish", "bearish", "sideways")
UNKNOWN = "unknown"
MIN_SESSIONS, MIN_EPISODES = 60, 3
YEAR = 252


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
    if not len(regime):
        return 0
    inside = regime == name
    return int(inside[0]) + int((inside[1:] & ~inside[:-1]).sum())


def performance(ic: Matrix, regime: Matrix, horizon: int) -> dict:
    """Mean IC in each regime, and one test that all are equal. HAC errors."""
    ok = np.isfinite(ic) & (regime != UNKNOWN)
    # Count episodes only where there are ICs, not over the whole history.
    span = slice(*(np.nonzero(ok)[0][[0, -1]] + [0, 1])) if ok.any() else slice(0)
    y, r = ic[ok], regime[ok]
    rows = {
        n: {"sessions": int((r == n).sum()), "episodes": episodes(regime[span], n)} for n in NAMES
    }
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


def placebo(ics: Matrix, regime: Matrix, horizon: int, *, shifts: int = 100) -> dict:
    """Repeat the test for every factor with the regime calendar moved against the ICs.

    A circular shift keeps the length of the regimes and the memory of the ICs, and breaks
    the link between them. The regimes come in long spells, so a handful of lucky spells can
    look significant. The result shows how often that happens.
    """
    ok = np.isfinite(ics).all(axis=0) & (regime != UNKNOWN)
    y, r = ics[:, ok], regime[ok]

    def count(labels: Matrix) -> tuple[Matrix, int]:
        p = [performance(row, labels, horizon)["equal_p"] for row in y]
        p = np.array([1.0 if v is None else v for v in p])
        return p, int((adjusted_p_values(p, "fdr_bh") < 0.05).sum())

    observed, found = count(r)
    moves = np.linspace(YEAR // 2, len(r) - YEAR // 2, shifts).astype(int)
    moved = [count(np.roll(r, k)) for k in moves]
    luck, counts = np.array([p for p, _ in moved]), np.array([c for _, c in moved])
    return {
        "shifts": shifts,
        "significant_after_correction": found,
        "placebo_median": float(np.median(counts)),
        "placebo_95th_percentile": float(np.quantile(counts, 0.95)),
        "share_of_placebos_with_as_many": float((counts >= found).mean()),
        "placebo_share_p_below_5_percent": float((luck < 0.05).mean()),
        "factor_p": (1 + (luck <= observed).sum(axis=0)) / (1 + shifts),
    }
