"""The builder of the terminal's files, on synthetic noise. These are not market data."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from factor_data import modelling_market

from latentalpha.backtesting.engine import Charges, simulate
from latentalpha.config import load_config, load_portfolio_config, load_terminal_config
from latentalpha.portfolio.signals import SIGNALS, weekly_schedule
from latentalpha.terminal import build

MARKET = modelling_market()
CONFIG = load_portfolio_config("configs/portfolio.yaml")
SETTINGS = load_terminal_config("configs/terminal.yaml")
RESEARCH = load_config("configs/research.yaml")
RNG = np.random.default_rng(9)
FIRST = 900


def test_monthly_timetable_starts_with_the_weekly_one_and_then_uses_month_ends():
    monthly = build.monthly_schedule(MARKET.dates, FIRST)
    assert monthly[0] == weekly_schedule(MARKET.dates, FIRST)[0]
    for decision, trade in monthly[1:]:
        assert trade == decision + 1
        assert MARKET.dates[decision].month != MARKET.dates[trade].month


def test_an_unfinished_month_is_not_taken_for_a_month_end():
    dates = [d for d in MARKET.dates if d < date(2014, 6, 18)]
    assert dates[build.monthly_schedule(dates, FIRST)[-1][0]].month == 5


def test_no_choice_is_offered_where_the_cap_fixes_every_weight():
    pairs = build.offered(SETTINGS, CONFIG)
    assert [a for k, a in pairs if k == 10] == ["equal"]
    assert len(pairs) == 10


def test_decisions_ignore_later_prices():
    score = RNG.normal(size=MARKET.close.shape)
    schedule = weekly_schedule(MARKET.dates, FIRST)[:6]
    cut = schedule[-1][0] + 1
    pairs = [(20, "equal"), (20, "inverse_volatility"), (20, "minimum_variance")]
    later = {
        k: np.where(np.arange(len(MARKET.dates)) >= cut, 2.0, 1.0) * getattr(MARKET, k)
        for k in ("open", "close")
    }
    changed = type(MARKET)(**{**vars(MARKET), **later})
    plans = [build.grid_plans(m, score, schedule, pairs, CONFIG) for m in (MARKET, changed)]
    for pair in pairs:
        for t, weights in plans[0][pair].targets.items():
            np.testing.assert_array_equal(weights, plans[1][pair].targets[t])
            assert weights.sum() == pytest.approx(1, abs=1e-6)


def test_costs_added_afterwards_match_the_engine():
    targets = {t: RNG.dirichlet(np.ones(30)) for t in range(5, 300, 5)}
    price = 50 * np.exp(np.cumsum(RNG.normal(0, 0.02, (30, 300)), axis=1))
    opened = price * np.exp(RNG.normal(0, 0.005, price.shape))
    run = {
        c: simulate(opened, price, targets, Charges(one_way=c), capital=1e6, start=5)
        for c in (0.0, 0.0025, 0.005)
    }
    free = run[0.0]
    shares = [run[c].traded / run[c].before for c in (0.0, 0.005)]
    for c, book in run.items():
        ours = build.shortcut(free.net_returns, *shares, c * 1e4)
        assert abs(build.annual(ours) - build.annual(book.net_returns)) < 5e-4
    assert build.annual(free.net_returns) - build.annual(ours) > 0.05


def test_studio_covers_every_setting(monkeypatch):
    # Random scores replace the whole book weekly and noise prices jump overnight, so the
    # shortcut is worse here than on real data. The strict limit must notice.
    scores = {s: RNG.normal(size=MARKET.close.shape) for s in SIGNALS}
    few = SETTINGS.model_copy(update={"top_k": (10, 20), "allocations": ("equal",)})
    with pytest.raises(ValueError, match="adding costs afterwards"):
        build.studio(MARKET, scores, FIRST, RESEARCH, CONFIG, few)
    monkeypatch.setattr(build, "FREE_GAP", 1e-3)
    found = build.studio(MARKET, scores, FIRST, RESEARCH, CONFIG, few)
    assert len(found["books"]) == len(SIGNALS) * 2 * 2 + 1
    assert {len(b["gross"]) for b in found["books"]} == {len(found["dates"])}


def test_concentration_by_hand():
    weights = pl.DataFrame(
        {
            "portfolio": ["p"] * 4,
            "execution_date": [date(2014, 1, 2)] * 4,
            "security_id": list("abcd"),
            "executed_weight": [0.5, -0.25, 0.25, 0.0],
        }
    )
    row = build.concentration(weights).row(0, named=True)
    assert "security_id" not in row
    assert row["names"] == 3
    assert row["largest_weight"] == 0.5
    assert row["effective_names"] == pytest.approx(1 / (0.25 + 0.0625 + 0.0625))


def test_rolling_beta_recovers_a_known_beta_at_month_ends_only():
    days = [date(2014, 1, 1) + timedelta(days=i) for i in range(200)]
    market = RNG.normal(0, 0.01, 200)
    curves = pl.DataFrame(
        {
            "portfolio": ["x"] * 200 + ["spy"] * 200,
            "session_date": days * 2,
            "net_return": np.concatenate([1.5 * market, market]),
        }
    )
    found = build.rolling_beta(curves, np.zeros(200), 60)
    assert found["portfolio"].unique().to_list() == ["x"]
    assert found["beta"].to_numpy() == pytest.approx(1.5, abs=1e-5)
    assert found["session_date"][0] == date(2014, 3, 31)
    assert found.height == 5
