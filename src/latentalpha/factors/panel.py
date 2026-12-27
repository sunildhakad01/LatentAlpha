"""Prices as (security, session) matrices, and exact trailing-window statistics.

Every row is one security, so a window cannot cross into another security. Sessions
with no price stay NaN. A window needs ``MIN_VALID`` of its observations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

MIN_VALID = 0.9
FIELDS = ("open", "high", "low", "close", "volume")
Matrix = np.ndarray


@dataclass(frozen=True)
class MarketPanel:
    dates: list
    security_ids: list[str]
    open: Matrix
    high: Matrix
    low: Matrix
    close: Matrix
    volume: Matrix
    member: Matrix  # True where the security is in the universe on that session
    market_open: Matrix  # benchmark, one value per session
    market_close: Matrix

    @property
    def returns(self) -> Matrix:
        return change(self.close, 1)

    @property
    def market_returns(self) -> Matrix:
        """Benchmark returns repeated for every security, for pairwise statistics."""
        return np.broadcast_to(change(self.market_close[None, :], 1), self.close.shape)


def from_frames(
    panel: pl.DataFrame, universe: pl.DataFrame, benchmark: pl.DataFrame, dates: list
) -> MarketPanel:
    """Pivot long tables onto the exchange calendar without filling any gap."""
    ids = sorted(universe["security_id"].unique().to_list())
    row = {s: i for i, s in enumerate(ids)}
    column = {d: j for j, d in enumerate(dates)}
    used = panel.with_columns(pl.col("security_id").cast(pl.String)).filter(
        pl.col("security_id").is_in(ids), pl.col("session_date").is_in(dates)
    )
    i = np.array([row[s] for s in used["security_id"]], dtype=int)
    j = np.array([column[d] for d in used["session_date"]], dtype=int)
    matrices = {}
    for field in FIELDS:
        matrix = np.full((len(ids), len(dates)), np.nan)
        matrix[i, j] = used[field].cast(pl.Float64).to_numpy()
        matrices[field] = matrix

    member = np.zeros((len(ids), len(dates)), dtype=bool)
    spans = universe.select("security_id", "effective_from", "effective_to").rows()
    calendar = np.array(dates, dtype="datetime64[D]")
    for security, start, end in spans:
        first = np.searchsorted(calendar, np.datetime64(start), side="left")
        last = np.searchsorted(calendar, np.datetime64(end), side="right")
        member[row[security], first:last] = True

    market = {}
    for field in ("open", "close"):
        values = np.full(len(dates), np.nan)
        for day, value in benchmark.select("session_date", field).iter_rows():
            if day in column:
                values[column[day]] = value
        market[f"market_{field}"] = values
    return MarketPanel(dates=dates, security_ids=ids, member=member, **matrices, **market)


def lag(x: Matrix, n: int) -> Matrix:
    out = np.full_like(x, np.nan, dtype=float)
    if n < x.shape[1]:
        out[:, n:] = x[:, : x.shape[1] - n]
    return out


def ratio(numerator: Matrix, denominator: Matrix) -> Matrix:
    """Division that yields NaN, never infinity."""
    safe = np.where(denominator == 0, np.nan, denominator)
    with np.errstate(invalid="ignore", over="ignore"):
        return numerator / safe


def change(x: Matrix, n: int) -> Matrix:
    return ratio(x, lag(x, n)) - 1


def log(x: Matrix) -> Matrix:
    return np.log(np.where(x > 0, x, np.nan))


def _raw_sum(x: Matrix, n: int) -> Matrix:
    out = np.full(x.shape, np.nan)
    if x.shape[1] >= n:
        out[:, n - 1 :] = sliding_window_view(x, n, axis=1).sum(axis=-1)
    return out


def _moments(n: int, *terms: Matrix) -> tuple[Matrix, list[Matrix]]:
    """Count and window means of ``terms`` over observations where all are present."""
    valid = np.logical_and.reduce([np.isfinite(t) for t in terms])
    count = _raw_sum(valid.astype(float), n)
    count[~(count >= math.ceil(MIN_VALID * n))] = np.nan
    return count, [_raw_sum(np.where(valid, t, 0.0), n) / count for t in terms]


def mean(x: Matrix, n: int) -> Matrix:
    return _moments(n, x)[1][0]


def covariance(x: Matrix, y: Matrix, n: int) -> tuple[Matrix, Matrix, Matrix]:
    """Population covariance and both variances over jointly observed sessions."""
    _, (mx, my, mxy, mxx, myy) = _moments(n, x, y, x * y, x * x, y * y)

    def settled(second: Matrix, first: Matrix) -> Matrix:
        variance = second - first**2
        # Below rounding error the window is constant and has no usable variance.
        return np.where(variance > 1e-12 * second, variance, np.nan)

    return mxy - mx * my, settled(mxx, mx), settled(myy, my)


def std(x: Matrix, n: int) -> Matrix:
    """Sample standard deviation; NaN for a constant window."""
    count, _ = _moments(n, x)
    return np.sqrt(covariance(x, x, n)[1] * count / (count - 1))


def correlation(x: Matrix, y: Matrix, n: int) -> Matrix:
    joint, vx, vy = covariance(x, y, n)
    return np.clip(joint / np.sqrt(vx * vy), -1, 1)


def slope(x: Matrix, n: int) -> Matrix:
    """Least-squares slope against session number."""
    time = np.broadcast_to(np.arange(x.shape[1], dtype=float), x.shape)
    time = np.where(np.isfinite(x), time, np.nan)
    joint, vt, _ = covariance(time - x.shape[1] / 2, x, n)
    return joint / vt


def standardised_moment(x: Matrix, n: int, order: int) -> Matrix:
    """Population skewness (order 3) or excess kurtosis (order 4)."""
    _, (m1, m2, m3, m4) = _moments(n, x, x**2, x**3, x**4)
    variance = covariance(x, x, n)[1]
    if order == 3:
        return (m3 - 3 * m1 * m2 + 2 * m1**3) / variance**1.5
    if order == 4:
        return (m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4) / variance**2 - 3
    raise ValueError("order must be 3 or 4")


def maximum(x: Matrix, n: int) -> Matrix:
    count = _raw_sum(np.isfinite(x).astype(float), n)
    out = np.full(x.shape, np.nan)
    if x.shape[1] >= n:
        filled = np.where(np.isfinite(x), x, -np.inf)
        out[:, n - 1 :] = sliding_window_view(filled, n, axis=1).max(axis=-1)
    return np.where(count >= math.ceil(MIN_VALID * n), out, np.nan)
