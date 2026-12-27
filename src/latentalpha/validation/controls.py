"""Negative controls: what the research code reports when there is nothing, or something, to find.

Functions here take a market and return altered copies or invented signals. Markets made by
``synthetic_market`` are invented. Their results describe the software, never real shares.
"""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
from scipy.signal import lfilter

from latentalpha.factors.labels import Labels
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.transforms import percentile_rank
from latentalpha.models.dataset import Dataset
from latentalpha.statistics import evaluation

PRICES = ("open", "high", "low", "close", "volume")


def autoregressive(rng: np.random.Generator, shape: tuple[int, int], memory: float) -> Matrix:
    """Independent unit-variance series with daily autocorrelation ``memory``."""
    if not 0 <= memory <= 1:
        raise ValueError("memory must lie between 0 and 1")
    start = rng.standard_normal((shape[0], 1))
    if memory == 1:
        return np.repeat(start, shape[1], axis=1)
    shocks = rng.standard_normal(shape) * np.sqrt(1 - memory**2)
    shocks[:, :1] = start
    return lfilter([1.0], [1.0, -memory], shocks, axis=1)


def persistence(ranks: Matrix, step: int = 5) -> float:
    """Average daily autocorrelation of a cross-sectional rank signal."""
    together = [
        np.corrcoef(a[ok], b[ok])[0, 1]
        for a, b in zip(ranks.T[:-step:step], ranks.T[step::step], strict=False)
        if (ok := np.isfinite(a) & np.isfinite(b)).sum() > 2
    ]
    return float(np.clip(np.mean(together), 0, 1) ** (1 / step))


def random_signal_ics(forward: Matrix, memory: float, draws: int, seed: int) -> Matrix:
    """Mean rank IC of random signals as slow-moving as the real one, on the real returns.

    Standard errors that allow only for label overlap are too small for slow signals, whose
    daily ICs stay related for as long as the ranking does.
    """
    rng = np.random.default_rng(seed)
    columns = np.nonzero(np.isfinite(forward).any(axis=0))[0]
    span = slice(columns[0], columns[-1] + 1)
    target = forward[:, span]
    return np.array(
        [
            np.nanmean(evaluation.rank_ic(autoregressive(rng, target.shape, memory), target))
            for _ in range(draws)
        ]
    )


def scramble_future(m: MarketPanel, cut: int, seed: int) -> MarketPanel:
    """Replace every price, volume and membership after position ``cut``."""
    rng = np.random.default_rng(seed)
    later = m.close[:, cut + 1 :].shape
    factor = np.exp(np.cumsum(rng.normal(0, 0.05, later), axis=1))
    lost = rng.random(later) < 0.01
    copies = {name: getattr(m, name).copy() for name in (*PRICES, "market_open", "market_close")}
    for name in ("open", "high", "low", "close"):
        copies[name][:, cut + 1 :] *= factor
    copies["volume"][:, cut + 1 :] *= rng.lognormal(0, 1, later)
    for name in PRICES:
        copies[name][:, cut + 1 :][lost] = np.nan
    for name in ("market_open", "market_close"):
        copies[name][cut + 1 :] *= np.exp(np.cumsum(rng.normal(0, 0.03, later[1])))
    member = m.member.copy()
    member[:, cut + 1 :] = member[rng.permutation(len(member))][:, cut + 1 :]
    return replace(m, **copies, member=member)


def with_features(data: Dataset, values: Matrix) -> Dataset:
    """Replace every feature. ``values`` is feature x security x session, for all members."""
    x = np.column_stack([v[data.security, data.session] for v in values]).astype(np.float32)
    ics = np.array([evaluation.rank_ic(v, data.label.forward) for v in values])
    return replace(data, x=x, ics=ics, coverage=np.ones_like(data.coverage))


def random_features(data: Dataset, member: Matrix, memories: list[float], seed: int) -> Dataset:
    """Give every factor's place to a random signal, cycling through the given memories."""
    rng = np.random.default_rng(seed)
    values = []
    for k in range(len(data.features)):
        noise = autoregressive(rng, member.shape, memories[k % len(memories)])
        values.append(percentile_rank(np.where(member, noise, np.nan)) - 0.5)
    return with_features(data, np.array(values))


def permuted_labels(data: Dataset, blocks: Matrix, seed: int) -> Dataset:
    """Swap whole return paths between stocks inside each block of sessions.

    Features stay in place. Returns keep their distribution, their overlap in time and the
    movement shared by all stocks, but no longer belong to the stock that they are matched
    with. Rows whose new return is missing are dropped.
    """
    rng = np.random.default_rng(seed)
    forward = data.label.forward
    swapped = np.full_like(forward, np.nan)
    for block in np.unique(blocks):
        columns = np.nonzero(blocks == block)[0]
        members = np.nonzero(np.isfinite(forward[:, columns]).any(axis=1))[0]
        swapped[np.ix_(members, columns)] = forward[np.ix_(rng.permutation(members), columns)]
    known = np.isfinite(swapped[data.security, data.session])
    session, security, x = data.session[known], data.security[known], data.x[known]
    only = np.full_like(swapped, np.nan)
    only[security, session] = swapped[security, session]
    rank = percentile_rank(only)
    level = np.floor(np.nan_to_num(rank) * 5).astype(int)
    label = Labels(
        **{f.name: getattr(data.label, f.name) for f in fields(Labels)}
        | {
            "forward": only,
            "excess": np.full_like(only, np.nan),
            "rank": rank,
            "relevance": np.where(np.isnan(rank), -1, level),
        }
    )
    ics = []
    for column in x.T:
        table = np.full_like(only, np.nan)
        table[security, session] = column
        ics.append(evaluation.rank_ic(table, only))
    return replace(
        data,
        x=x,
        y=rank[security, session] - 0.5,
        relevance=label.relevance[security, session],
        session=session,
        security=security,
        label=label,
        ics=np.array(ics),
    )


def synthetic_market(
    dates: list, securities: int, *, strength: float, seed: int, first_member: int = 252
) -> tuple[MarketPanel, Matrix]:
    """An invented market and its hidden signal, which moves later returns by ``strength``.

    The signal is a burst of trading volume that fades over about two weeks. From the
    session after next, each close-to-close return contains ``strength`` times the signal,
    so an entry at the next open earns it. With ``strength=0`` nothing predicts returns.
    """
    rng = np.random.default_rng(seed)
    shape = (securities, len(dates))
    signal = autoregressive(rng, shape, 0.9)
    drift = np.zeros(shape)
    drift[:, 2:] = strength * signal[:, :-2]
    market = rng.normal(0.0003, 0.01, shape[1])
    beta = rng.uniform(0.5, 1.5, (securities, 1))
    returns = beta * market + rng.normal(0, 0.02, shape) + drift
    close = 50 * np.exp(np.cumsum(returns, axis=1))
    previous = np.column_stack([np.full(securities, 50.0), close[:, :-1]])
    open_ = previous * np.exp(rng.normal(0, 0.005, shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, shape)))
    index = 100 * np.exp(np.cumsum(market))
    member = np.ones(shape, dtype=bool)
    member[:, :first_member] = False
    panel = MarketPanel(
        dates=list(dates),
        security_ids=[f"synthetic_{i:03d}" for i in range(securities)],
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=np.exp(13 + rng.normal(0, 0.5, (securities, 1)) + 0.5 * signal),
        member=member,
        market_open=np.append(100.0, index[:-1]),
        market_close=index,
    )
    return panel, signal
