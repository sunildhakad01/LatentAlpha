"""Accounting fixtures with invented prices and answers worked out by hand."""

import numpy as np
import pytest

from latentalpha.backtesting.engine import Charges, rebalance, simulate

FREE = Charges()
NAN = np.nan


def run(open_, close, targets, charges=FREE, capital=1000.0, start=0):
    open_, close = np.array(open_, dtype=float), np.array(close, dtype=float)
    targets = {t: np.array(w, dtype=float) for t, w in targets.items()}
    return simulate(open_, close, targets, charges, capital=capital, start=start, keep_fills=True)


def conserved(book, charges_paid=True):
    """Value is always cash plus positions."""
    np.testing.assert_allclose(book.equity, book.cash + book.long_value - book.short_value)


def test_constant_prices_without_costs_change_nothing():
    book = run([[10] * 4, [20] * 4], [[10] * 4, [20] * 4], {0: [0.5, 0.5], 2: [0.2, 0.8]})
    np.testing.assert_allclose(book.equity, 1000)
    np.testing.assert_allclose(book.net_returns, 0, atol=1e-15)
    np.testing.assert_allclose(book.traded, [1000, 0, 600, 0])
    assert book.costs.sum() == 0


def test_known_gains_and_losses():
    # Buys 50 and 25 units at the first open; the first closes up 10%, the second down 20%.
    book = run([[10, 11], [20, 16]], [[11, 12.1], [16, 16]], {0: [0.5, 0.5]})
    np.testing.assert_allclose(book.equity, [550 + 400, 605 + 400])
    np.testing.assert_allclose(book.net_returns, [-0.05, 1005 / 950 - 1])
    conserved(book)


def test_new_positions_earn_from_the_open_and_old_ones_until_it():
    # Overnight gain belongs to the first stock, the day's gain to the second.
    book = run([[10, 12], [10, 10]], [[10, 99], [10, 11]], {0: [1, 0], 1: [0, 1]})
    np.testing.assert_allclose(book.equity, [1000, 1000 * 1.2 * 1.1])


def test_costs_are_paid_on_traded_notional_and_never_borrowed():
    book = run([[10, 10]], [[10, 10]], {0: [1]}, Charges(one_way=0.01))
    # x is bought and 0.01x paid, together 1000.
    np.testing.assert_allclose(book.traded, [1000 / 1.01, 0])
    np.testing.assert_allclose(book.costs, [10 / 1.01, 0])
    np.testing.assert_allclose(book.equity, 1000 / 1.01)
    assert book.cash[0] == 0
    np.testing.assert_allclose(book.gross_returns, 0, atol=1e-11)


def test_rebalance_trades_only_the_drift():
    # 500 each; the first doubles, so 1500 is split 750/750 and 250 changes hands twice.
    book = run([[10, 20], [10, 10]], [[10, 20], [10, 10]], {0: [0.5, 0.5], 1: [0.5, 0.5]})
    np.testing.assert_allclose(book.traded, [1000, 500])
    np.testing.assert_allclose(book.fills[1].notional, [-250, 250])
    np.testing.assert_allclose(book.fills[1].quantity, [-12.5, 25])


def test_costs_accumulate_over_a_full_switch():
    book = run([[10, 10], [10, 10]], [[10, 10], [10, 10]], {0: [1, 0], 1: [0, 1]}, Charges(0.01))
    first = 1000 / 1.01
    # Selling costs 1% of the holding; the rest buys x and pays 0.01x.
    np.testing.assert_allclose(book.equity[1], first * 0.99 / 1.01)
    assert book.fills[1].weight[0] == 0


def test_missing_open_leaves_cash_or_keeps_the_position():
    book = run(
        [[10, NAN, 10], [NAN, 10, 10]],
        [[10, 10, 10], [10, 10, 10]],
        {0: [0.5, 0.5], 1: [0, 1.0], 2: [0, 1.0]},
    )
    # Second stock cannot be bought at first: half stays in cash.
    np.testing.assert_allclose(book.cash[0], 500)
    assert book.fills[0].unfilled.tolist() == [False, True]
    # First stock cannot be sold; the target for the second shrinks, so nothing is borrowed.
    np.testing.assert_allclose(book.fills[1].weight, [0.5, 0.5])
    assert book.cash[1] == 0
    np.testing.assert_allclose(book.fills[2].weight, [0, 1])


def test_missing_close_uses_the_last_known_price_and_is_counted():
    book = run([[10, NAN, 12]], [[11, NAN, 12]], {0: [1]})
    np.testing.assert_allclose(book.equity, [1100, 1100, 1200])
    assert book.stale.tolist() == [0, 1, 0]


@pytest.mark.parametrize("bps", [0, 5, 10, 25, 50])
def test_weights_and_cash_add_up_after_costs(bps):
    rng = np.random.default_rng(bps)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, (8, 60)), axis=1))
    open_ = close * np.exp(rng.normal(0, 0.01, close.shape))
    open_[rng.random(open_.shape) < 0.05] = NAN
    weights = {t: rng.dirichlet(np.ones(8)) for t in range(0, 60, 5)}
    book = run(open_, close, weights, Charges(one_way=bps / 1e4))
    conserved(book)
    for fill in book.fills:
        # Shares of equity, with cash the only remainder and never negative.
        assert -1e-9 <= 1 - fill.weight.sum() <= 1
        filled = ~fill.unfilled
        assert (fill.weight[filled] <= weights[fill.session][filled] + 1e-12).all()
    np.testing.assert_allclose(book.costs, book.traded * bps / 1e4)
    # Gross and net returns differ exactly by the charges.
    np.testing.assert_allclose((book.gross_returns - book.net_returns) * book.before, book.costs)
    assert book.cash.min() >= -1e-9


def test_dollar_neutral_books_start_neutral_and_earn_both_sides():
    book = run([[10, 10], [10, 10]], [[11, 11], [9, 9]], {0: [0.5, -0.5]})
    assert book.fills[0].weight.sum() == pytest.approx(0)
    assert np.abs(book.fills[0].weight).sum() == pytest.approx(1)
    # Long gains 50, short gains 50; cash holds the capital and the short proceeds.
    np.testing.assert_allclose(book.equity[0], 1100)
    np.testing.assert_allclose(book.cash[0], 1000)
    np.testing.assert_allclose([book.long_value[0], book.short_value[0]], [550, 450])


def test_borrowing_and_financing_are_charged_overnight_only():
    rates = Charges(borrow=0.252, financing=0.504, cash=0.0252)
    short = run([[10, 10]], [[10, 10]], {0: [-0.5]}, rates)
    np.testing.assert_allclose(short.borrow, [0, 500 * 0.001])
    np.testing.assert_allclose(short.interest, [0, 1500 * 0.0001])
    np.testing.assert_allclose(short.equity[1], 1000 - 0.5 + 0.15)
    levered = run([[10, 10]], [[10, 10]], {0: [1.5]}, rates)
    np.testing.assert_allclose(levered.financing, [0, 500 * 0.002])


def test_losing_everything_ends_the_simulation():
    # A short of the whole capital in a stock that triples.
    prices = [[10, 30, 5, 5]]
    book = run(prices, prices, {0: [-1], 2: [-1]})
    assert book.insolvent == 1
    np.testing.assert_allclose(book.equity, [1000, -1000, -1000, -1000])
    np.testing.assert_allclose(book.net_returns, [0, -2, 0, 0])
    assert len(book.fills) == 1


def test_insolvency_at_the_open_is_final_even_if_the_close_recovers():
    book = run([[10, 30]], [[10, 10]], {0: [-1], 1: [-1]})
    assert book.insolvent == 1
    assert book.equity[1] == -1000


def test_unusable_targets_are_refused():
    with pytest.raises(ValueError, match="finite"):
        run([[10]], [[10]], {0: [NAN]})
    with pytest.raises(ValueError, match="outside"):
        run([[10]], [[10]], {1: [1]})


def test_scaling_a_price_history_changes_nothing():
    """Later splits rescale adjusted prices, and that must not move results."""
    rng = np.random.default_rng(1)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (3, 30)), axis=1))
    targets = {0: [0.3, 0.3, 0.4], 10: [0.6, -0.2, 0.1]}
    scale = np.array([[0.1], [7.0], [1.0]])
    one, two = (run(close * s, close * s, targets, Charges(0.001)) for s in (1, scale))
    np.testing.assert_allclose(one.equity, two.equity)


def test_rebalance_solves_for_equity_after_costs():
    held, tradable = np.array([300.0, -200.0]), np.array([True, True])
    weights = np.array([0.5, -0.5])
    new, cash, costs = rebalance(held, 900.0, weights, tradable, 0.005)
    after = 1000 - costs.sum()
    np.testing.assert_allclose(new, weights * after)
    np.testing.assert_allclose(cash + new.sum(), after)
