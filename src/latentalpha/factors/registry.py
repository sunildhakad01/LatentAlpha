"""The versioned factor registry: one definition per factor, evaluated or not.

Every factor at session t reads rows dated t or earlier and is available at the close
of t. Prices are back-adjusted, so each factor must be unchanged when a security's
price history is multiplied by a constant and its volume divided by it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from latentalpha.factors import panel as p
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.transforms import masked, percentile_rank

VERSION = "1.0.0"
AVAILABILITY = "close of session t (available_at)"


@dataclass(frozen=True)
class Factor:
    id: str
    family: str
    lookback: int  # sessions read, counting t itself
    definition: str
    rationale: str
    expected_sign: int  # +1 or -1 stated before testing; 0 means no prior view
    compute: Callable[[MarketPanel], Matrix]
    core: bool = False  # part of the 20-factor demo set


def _beta(m: MarketPanel, n: int) -> Matrix:
    joint, _, market = p.covariance(m.returns, m.market_returns, n)
    return joint / market


def _realised(m: MarketPanel, n: int) -> Matrix:
    return p.std(m.returns, n)


def _momentum() -> list[Factor]:
    family, out = "momentum", []
    for n in (5, 10, 20, 60, 120):
        short = n <= 20
        out.append(
            Factor(
                f"mom_{n}",
                family,
                n + 1,
                f"C[t]/C[t-{n}] - 1",
                "Recent moves of up to a month tend to reverse as liquidity demand fades"
                if short
                else "Slow reaction to news makes medium-term trends persist",
                -1 if short else 1,
                lambda m, n=n: p.change(m.close, n),
                core=n in (20, 60, 120),
            )
        )
    for n, skip in ((120, 20), (252, 21)):
        out.append(
            Factor(
                f"mom_{n}_{skip}",
                family,
                n + 1,
                f"C[t-{skip}]/C[t-{n}] - 1",
                "Skipping the latest month removes short-term reversal from the trend",
                1,
                lambda m, n=n, skip=skip: p.ratio(p.lag(m.close, skip), p.lag(m.close, n)) - 1,
                core=n == 252,
            )
        )
    for n in (10, 20, 50, 100):
        out.append(
            Factor(
                f"madev_{n}",
                family,
                n,
                f"C[t]/mean(C, {n}) - 1",
                "Distance above a short average signals overreaction"
                if n <= 20
                else "Trading above a long average signals an established trend",
                -1 if n <= 20 else 1,
                lambda m, n=n: p.ratio(m.close, p.mean(m.close, n)) - 1,
                core=n == 50,
            )
        )
    for n in (20, 60, 120):
        out.append(
            Factor(
                f"resmom_{n}",
                family,
                121,
                f"mom_{n} - beta_120 * SPY return over {n} sessions",
                "Removes the part of a trend explained by market exposure. Subtracting the "
                "benchmark alone would leave cross-sectional ranks unchanged",
                -1 if n <= 20 else 1,
                lambda m, n=n: (
                    p.change(m.close, n) - _beta(m, 120) * p.change(m.market_close[None, :], n)
                ),
                core=n == 60,
            )
        )
    for n in (20, 60, 120):
        out.append(
            Factor(
                f"ramom_{n}",
                family,
                n + 1,
                f"mom_{n} / (sd(r, {n}) * sqrt({n}))",
                "Scaling by risk favours steady trends over volatile jumps",
                -1 if n <= 20 else 1,
                lambda m, n=n: p.ratio(p.change(m.close, n), _realised(m, n) * math.sqrt(n)),
                core=n == 120,
            )
        )
    out.append(
        Factor(
            "high_252",
            family,
            252,
            "C[t]/max(H, 252) - 1",
            "Investors anchor on the one-year high and react slowly to news near it",
            1,
            lambda m: p.ratio(m.close, p.maximum(m.high, 252)) - 1,
        )
    )
    return out


def _rsi(m: MarketPanel, n: int) -> Matrix:
    r = m.returns
    gain, loss = p.mean(np.maximum(r, 0), n), p.mean(np.maximum(-r, 0), n)
    return 100 * p.ratio(gain, gain + loss)


def _vwap_deviation(m: MarketPanel, n: int) -> Matrix:
    typical = (m.high + m.low + m.close) / 3
    vwap = p.ratio(
        p.mean(typical * m.volume, n), p.mean(np.where(np.isnan(typical), np.nan, m.volume), n)
    )
    return p.ratio(m.close, vwap) - 1


def _mean_reversion() -> list[Factor]:
    family = "mean_reversion"
    overreaction = "Unusually strong short-term moves tend to overshoot and reverse"
    out = [
        Factor(
            f"rev_{n}",
            family,
            n + 1,
            f"-(C[t]/C[t-{n}] - 1)",
            "Liquidity providers are paid for absorbing short-term price pressure",
            1,
            lambda m, n=n: -p.change(m.close, n),
            core=n == 1,
        )
        for n in (1, 3)
    ]
    out += [
        Factor(
            f"retz_{n}",
            family,
            n + 1,
            f"(r[t] - mean(r, {n})) / sd(r, {n})",
            "Measures today's move against the stock's own recent behaviour",
            -1,
            lambda m, n=n: p.ratio(m.returns - p.mean(m.returns, n), _realised(m, n)),
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            f"rsi_{n}",
            family,
            n + 1,
            f"100 * G/(G+L); G, L = simple means of gains and losses over {n} sessions",
            overreaction + ". Simple averages keep the lookback finite",
            -1,
            lambda m, n=n: _rsi(m, n),
            core=n == 14,
        )
        for n in (7, 14)
    ]
    out += [
        Factor(
            f"bbpos_{n}",
            family,
            n,
            f"(C[t] - mean(C, {n})) / (2 * sd(C, {n}))",
            overreaction,
            -1,
            lambda m, n=n: p.ratio(m.close - p.mean(m.close, n), 2 * p.std(m.close, n)),
            core=n == 20,
        )
        for n in (20, 50)
    ]
    out += [
        Factor(
            f"vwapdev_{n}",
            family,
            n,
            f"C[t] / (sum(TP*V, {n}) / sum(V, {n})) - 1, TP = (H+L+C)/3",
            "Distance from the average price paid shows how stretched recent buyers are",
            -1,
            lambda m, n=n: _vwap_deviation(m, n),
        )
        for n in (5, 20)
    ]
    return out


def _true_range(m: MarketPanel) -> Matrix:
    previous = p.lag(m.close, 1)
    return np.maximum(m.high - m.low, np.maximum(abs(m.high - previous), abs(m.low - previous)))


def _garman_klass(m: MarketPanel, n: int) -> Matrix:
    span, body = p.log(p.ratio(m.high, m.low)), p.log(p.ratio(m.close, m.open))
    daily = 0.5 * span**2 - (2 * math.log(2) - 1) * body**2
    return np.sqrt(np.maximum(p.mean(daily, n), 0))


def _volatility() -> list[Factor]:
    family = "volatility"
    low_risk = "Demand for lottery-like stocks and limits on leverage make risky stocks dear"
    out = [
        Factor(
            f"rvol_{n}",
            family,
            n + 1,
            f"sd(r, {n})",
            low_risk,
            -1,
            lambda m, n=n: _realised(m, n),
            core=n in (20, 60),
        )
        for n in (10, 20, 60)
    ]
    out += [
        Factor(
            f"downvol_{n}",
            family,
            n + 1,
            f"sqrt(mean(min(r, 0)^2, {n}))",
            "Isolates losses, which investors dislike more than gains",
            -1,
            lambda m, n=n: np.sqrt(p.mean(np.minimum(m.returns, 0) ** 2, n)),
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            "park_20",
            family,
            20,
            "sqrt(mean(ln(H/L)^2, 20) / (4 ln 2))",
            "The daily range measures volatility with less noise than closing prices",
            -1,
            lambda m: np.sqrt(p.mean(p.log(p.ratio(m.high, m.low)) ** 2, 20) / (4 * math.log(2))),
        ),
        Factor(
            "gk_20",
            family,
            20,
            "sqrt(mean(0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2, 20))",
            "Combines the range with the open-to-close move for a sharper estimate",
            -1,
            lambda m: _garman_klass(m, 20),
        ),
        Factor(
            "atr_14",
            family,
            15,
            "mean(true range, 14) / C[t]",
            "Includes overnight gaps that the daily range misses",
            -1,
            lambda m: p.ratio(p.mean(_true_range(m), 14), m.close),
            core=True,
        ),
        Factor(
            "volofvol_60",
            family,
            70,
            "sd(rvol_10, 60) / mean(rvol_10, 60)",
            "Unstable risk is harder to hedge and signals uncertainty",
            -1,
            lambda m: p.ratio(p.std(_realised(m, 10), 60), p.mean(_realised(m, 10), 60)),
        ),
        Factor(
            "volratio_10_60",
            family,
            61,
            "rvol_10 / rvol_60",
            "A recent rise in risk precedes selling by volatility-targeting investors",
            -1,
            lambda m: p.ratio(_realised(m, 10), _realised(m, 60)),
        ),
    ]
    return out


def _amihud(m: MarketPanel, n: int) -> Matrix:
    return p.log(p.mean(p.ratio(np.abs(m.returns), m.close * m.volume), n))


def _on_balance(m: MarketPanel, n: int) -> Matrix:
    signed = np.sign(m.returns) * m.volume
    return p.ratio(p.mean(signed, n), p.mean(np.where(np.isnan(signed), np.nan, m.volume), n))


def _volume() -> list[Factor]:
    family = "volume_liquidity"
    attention = "Unusual volume draws attention and new buyers to a stock"
    out = [
        Factor(
            "relvol_1_20",
            family,
            20,
            "V[t] / mean(V, 20)",
            attention,
            1,
            lambda m: p.ratio(m.volume, p.mean(m.volume, 20)),
            core=True,
        ),
        Factor(
            "relvol_5_60",
            family,
            60,
            "mean(V, 5) / mean(V, 60)",
            attention,
            1,
            lambda m: p.ratio(p.mean(m.volume, 5), p.mean(m.volume, 60)),
        ),
    ]
    out += [
        Factor(
            f"volz_{n}",
            family,
            n,
            f"(ln V[t] - mean(ln V, {n})) / sd(ln V, {n})",
            attention,
            1,
            lambda m, n=n: p.ratio(
                p.log(m.volume) - p.mean(p.log(m.volume), n), p.std(p.log(m.volume), n)
            ),
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            f"voltrend_{n}",
            family,
            n,
            f"least-squares slope of ln V on time over {n} sessions",
            "Steadily rising volume shows growing participation",
            1,
            lambda m, n=n: p.slope(p.log(m.volume), n),
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            f"pvcorr_{n}",
            family,
            n + 1,
            f"corr(r, change in ln V, {n})",
            "Price rises that depend on volume bursts suggest temporary pressure",
            -1,
            lambda m, n=n: p.correlation(m.returns, p.log(m.volume) - p.lag(p.log(m.volume), 1), n),
            core=n == 20,
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            f"obv_{n}",
            family,
            n + 1,
            f"sum(sign(r) * V, {n}) / sum(V, {n})",
            "Volume concentrated on up days suggests accumulation",
            1,
            lambda m, n=n: _on_balance(m, n),
            core=n == 20,
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            f"amihud_{n}",
            family,
            n + 1,
            f"ln(mean(|r| / (C * V), {n}))",
            "Less liquid stocks must offer a higher return. C * V approximates traded value",
            1,
            lambda m, n=n: _amihud(m, n),
            core=n == 20,
        )
        for n in (20, 60)
    ]
    return out


def _residual_volatility(m: MarketPanel, n: int) -> Matrix:
    joint, own, market = p.covariance(m.returns, m.market_returns, n)
    return np.sqrt(np.maximum(own - joint**2 / market, 0))


def _relative_strength(m: MarketPanel) -> Matrix:
    scores = [percentile_rank(masked(p.change(m.close, n), m.member)) for n in (20, 60, 120)]
    return sum(scores) / len(scores)


def _statistical() -> list[Factor]:
    family = "statistical"
    out = [
        Factor(
            f"skew_{n}",
            family,
            n + 1,
            f"population skewness of r over {n} sessions",
            "Investors overpay for a small chance of a large gain",
            -1,
            lambda m, n=n: p.standardised_moment(m.returns, n, 3),
            core=n == 60,
        )
        for n in (20, 60)
    ]
    out.append(
        Factor(
            "kurt_60",
            family,
            61,
            "population excess kurtosis of r over 60 sessions",
            "Captures exposure to jumps; theory does not fix the direction",
            0,
            lambda m: p.standardised_moment(m.returns, 60, 4),
        )
    )
    out += [
        Factor(
            f"acf1_{n}",
            family,
            n + 2,
            f"corr(r[t], r[t-1], {n})",
            "Shows whether a stock tends to trend or reverse; direction is an open question",
            0,
            lambda m, n=n: p.correlation(m.returns, p.lag(m.returns, 1), n),
        )
        for n in (20, 60)
    ]
    out += [
        Factor(
            f"beta_{n}",
            family,
            n + 1,
            f"cov(r, r_SPY, {n}) / var(r_SPY, {n})",
            "Investors who cannot borrow bid up high-beta stocks",
            -1,
            lambda m, n=n: _beta(m, n),
            core=n == 120,
        )
        for n in (60, 120)
    ]
    out += [
        Factor(
            "idiovol_60",
            family,
            61,
            "sd of residuals from regressing r on r_SPY over 60 sessions",
            "Stock-specific risk attracts speculators and is costly to arbitrage",
            -1,
            lambda m: _residual_volatility(m, 60),
            core=True,
        ),
        Factor(
            "corrinstab_60",
            family,
            80,
            "sd over 60 sessions of corr(r, r_SPY, 20)",
            "Unstable links to the market may mark changing fundamentals; no clear direction",
            0,
            lambda m: p.std(p.correlation(m.returns, m.market_returns, 20), 60),
        ),
        Factor(
            "rs_composite",
            family,
            121,
            "mean of cross-sectional percentile ranks of mom_20, mom_60 and mom_120",
            "Agreement between horizons makes relative strength less noisy",
            1,
            _relative_strength,
        ),
    ]
    return out


REGISTRY: tuple[Factor, ...] = (
    *_momentum(),
    *_mean_reversion(),
    *_volatility(),
    *_volume(),
    *_statistical(),
)


def factors_for(count: int) -> tuple[Factor, ...]:
    """The configured factor set: the full registry or its fixed core subset."""
    core = tuple(f for f in REGISTRY if f.core)
    for candidate in (REGISTRY, core):
        if len(candidate) == count:
            return candidate
    raise ValueError(
        f"no registered set has {count} factors; available: {len(core)}, {len(REGISTRY)}"
    )
