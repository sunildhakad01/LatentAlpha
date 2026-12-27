"""How factor skill changes with the horizon and, separately, over calendar time."""

from __future__ import annotations

import numpy as np
import polars as pl
import statsmodels.api as sm

from latentalpha.factors.panel import Matrix
from latentalpha.statistics import evaluation, inference

MIN_FILLED = 0.9
YEAR = 252


def known(ic: Matrix, horizon: int, entry_lag: int) -> Matrix:
    """Move each IC from its decision to the session whose open completes the label.

    A rolling mean dated by decision would show results before anyone could have them.
    """
    wait = horizon + entry_lag
    out = np.full(len(ic), np.nan)
    out[wait:] = ic[: len(ic) - wait]
    return out


def rolling(ic: Matrix, n: int) -> tuple[Matrix, Matrix]:
    """Trailing mean, and mean divided by daily standard deviation (not annualised)."""
    series, need = pl.Series(ic).fill_nan(None), int(np.ceil(MIN_FILLED * n))
    mean = series.rolling_mean(n, min_samples=need).fill_null(np.nan).to_numpy()
    std = series.rolling_std(n, min_samples=need).fill_null(np.nan).to_numpy()
    return mean, mean / np.where(std > 1e-12, std, np.nan)


def autocorrelation(value: Matrix, n: int) -> Matrix:
    """Rank correlation of a factor with itself ``n`` sessions earlier, per session."""
    out = np.full(value.shape[1], np.nan)
    out[n:] = evaluation.rank_ic(value[:, n:], value[:, :-n])
    return out


def sign_changes(ic: Matrix, n: int) -> tuple[int, int]:
    """Sign changes between consecutive separate windows, and how many were possible.

    Pure noise changes sign about half the time.
    """
    known_only = ic[np.isfinite(ic)]
    pieces = len(known_only) // n
    if pieces < 2:
        return 0, 0
    signs = np.sign(known_only[: pieces * n].reshape(pieces, n).mean(axis=1))
    return int((signs[1:] != signs[:-1]).sum()), pieces - 1


def trend(ic: Matrix, horizon: int) -> dict[str, float | None]:
    """Change of the IC per year with a HAC test, and means of both halves."""
    ok = np.isfinite(ic)
    time, y = np.nonzero(ok)[0] / YEAR, ic[ok]
    lags = inference.hac_lags(len(y), horizon)
    if len(y) <= 4 * lags or np.ptp(y) == 0:
        return dict.fromkeys(("slope_per_year", "t", "p", "first_half", "second_half"))
    fit = sm.OLS(y, sm.add_constant(time - time.mean())).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    half = len(y) // 2
    return {
        "slope_per_year": float(fit.params[1]),
        "t": float(fit.tvalues[1]),
        "p": float(fit.pvalues[1]),
        "first_half": float(y[:half].mean()),
        "second_half": float(y[half:].mean()),
    }


def correlation_changes(
    scores: Matrix, session: Matrix, days: int, threshold: float, first: int, last: int
) -> list[dict]:
    """Rank correlations in each window against all earlier sessions.

    ``scores`` has one row per factor and one column per member and session. ``first`` and
    ``last`` bound the session positions. The first year only serves as a reference.
    """
    upper = np.triu_indices(len(scores), k=1)
    rows = []
    for start in range(first + YEAR, last - days + 2, days):
        before = evaluation.rank_correlations(scores[:, (session >= first) & (session < start)])
        now = evaluation.rank_correlations(scores[:, (session >= start) & (session < start + days)])
        gap = (now - before)[upper]
        usable = np.isfinite(gap)
        if not usable.any():
            continue
        worst = int(np.nanargmax(np.abs(gap)))
        rows.append(
            {
                "start": start,
                "end": start + days - 1,
                "mean_abs_change": float(np.abs(gap[usable]).mean()),
                "share_above_threshold": float((np.abs(gap[usable]) > threshold).mean()),
                "pair": (int(upper[0][worst]), int(upper[1][worst])),
                "pair_before": float(before[upper][worst]),
                "pair_now": float(now[upper][worst]),
            }
        )
    return rows
