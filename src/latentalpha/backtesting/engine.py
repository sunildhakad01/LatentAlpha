"""Event-by-event simulation of target weights, with full cash accounting.

Research only. Prices are back-adjusted opens and closes, so fills are proxies, not
reconstructed orders. Quantities are therefore *research-equivalent* units: quantity
times adjusted price gives the right value and return, but is not a historical share
count. Splits, and dividends where the source reflects them, are already in the price.
No dividend is ever booked as cash, which would count it twice.

Order of events in a session:
1. charges for holding positions and cash since the previous close;
2. at the open, trades towards the targets, paying costs on the notional traded;
3. at the close, valuation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

Matrix = np.ndarray
TOLERANCE = 1e-12


@dataclass(frozen=True)
class Charges:
    one_way: float = 0.0  # fraction of notional
    borrow: float = 0.0  # annual, on short value
    financing: float = 0.0  # annual, on negative cash
    cash: float = 0.0  # annual, earned on positive cash
    sessions_per_year: int = 252


@dataclass
class Fills:
    """What happened at one rebalance. Arrays cover every security."""

    session: int
    quantity: Matrix  # signed change in units
    price: Matrix
    notional: Matrix  # signed
    cost: Matrix
    weight: Matrix  # after trading, as a share of equity after costs
    unfilled: Matrix  # a trade was wanted but the open was missing


@dataclass
class Ledger:
    start: int
    capital: float
    equity: Matrix
    cash: Matrix
    long_value: Matrix
    short_value: Matrix  # positive number
    traded: Matrix  # buys plus sells
    costs: Matrix
    borrow: Matrix
    financing: Matrix
    interest: Matrix
    stale: Matrix  # positions valued at an earlier price
    fills: list[Fills] = field(default_factory=list)
    insolvent: int | None = None  # session at which equity was no longer positive

    @property
    def before(self) -> Matrix:
        """Equity at the previous close."""
        return np.concatenate([[self.capital], self.equity[:-1]])

    @property
    def net_returns(self) -> Matrix:
        return self._returns(np.zeros_like(self.equity))

    @property
    def gross_returns(self) -> Matrix:
        """Returns of the same book with trading, borrowing and financing charges added back."""
        return self._returns(self.costs + self.borrow + self.financing - self.interest)

    def _returns(self, added: Matrix) -> Matrix:
        before = self.before
        out = np.zeros_like(self.equity)
        alive = before > 0
        out[alive] = (self.equity[alive] + added[alive]) / before[alive] - 1
        return out


def _sized(weights: Matrix, equity: float, held: Matrix, tradable: Matrix) -> Matrix:
    """Values to hold in tradable securities.

    A position that cannot be sold keeps using capital, so the other targets on the same
    side shrink by that amount. This stops a missing price from creating leverage.
    """
    wanted = weights * equity
    out = np.where(tradable, wanted, held)
    for side in (1, -1):
        frozen = np.abs(held[~tradable & (side * held > 0)]).sum()
        mine = tradable & (side * wanted > 0)
        open_ = np.abs(wanted[mine]).sum()
        room = max(side * wanted[side * wanted > 0].sum() - frozen, 0.0) if open_ else 0.0
        if open_ > room:
            out[mine] *= room / open_
    return out


def rebalance(
    held: Matrix, cash: float, weights: Matrix, tradable: Matrix, one_way: float
) -> tuple[Matrix, float, Matrix]:
    """New position values, cash and costs, with weights measured after costs.

    Costs lower equity, equity sets trade sizes, and trade sizes set costs. The loop
    converges because each pass shrinks the error by roughly the cost rate.
    """
    before = cash + held.sum()
    after = before
    for _ in range(200):
        target = _sized(weights, after, held, tradable)
        updated = before - one_way * np.abs(target - held).sum()
        if abs(updated - after) <= TOLERANCE * abs(before):
            break
        after = updated
    else:
        raise ArithmeticError("rebalancing did not converge")
    costs = one_way * np.abs(target - held)
    cash = before - costs.sum() - target.sum()
    return target, 0.0 if abs(cash) <= 1e-9 * abs(before) else float(cash), costs


def simulate(
    open_: Matrix,
    close: Matrix,
    targets: Mapping[int, Matrix],
    charges: Charges,
    *,
    capital: float,
    start: int,
    keep_fills: bool = False,
) -> Ledger:
    """Hold ``targets[t]``, traded at the open of session ``t``, until the next target.

    ``open_`` and ``close`` are (security, session). A missing open means no trade in that
    security. A missing close is valued at the last known price and counted as stale.
    """
    securities, sessions = close.shape
    if not all(start <= t < sessions for t in targets):
        raise ValueError("a target lies outside the simulated sessions")
    length = sessions - start
    names = "equity cash long_value short_value traded costs borrow financing interest stale"
    book = Ledger(start, capital, **{n: np.zeros(length) for n in names.split()})
    quantity, mark = np.zeros(securities), np.full(securities, np.nan)
    cash, per_session = float(capital), 1 / charges.sessions_per_year

    def values() -> Matrix:
        return np.where(quantity == 0, 0.0, quantity * np.where(np.isfinite(mark), mark, 0.0))

    for i in range(length):
        t, held = start + i, values()
        if book.insolvent is not None:
            book.equity[i] = book.cash[i] = cash
            continue
        if i:  # capital arrives at the first open, so nothing accrues before it
            book.borrow[i] = charges.borrow * per_session * -held[held < 0].sum()
            book.financing[i] = charges.financing * per_session * max(-cash, 0.0)
            book.interest[i] = charges.cash * per_session * max(cash, 0.0)
        broke = False
        cash += book.interest[i] - book.borrow[i] - book.financing[i]

        if t in targets:
            weights = np.asarray(targets[t], dtype=float)
            if not np.isfinite(weights).all():
                raise ValueError("target weights must be finite")
            tradable = np.isfinite(open_[:, t]) & (open_[:, t] > 0)
            mark = np.where(tradable, open_[:, t], mark)
            held = values()
            broke = cash + held.sum() <= 0
            if not broke:
                new, cash, costs = rebalance(held, cash, weights, tradable, charges.one_way)
                change = np.where(tradable, new - held, 0.0)
                bought = np.where(change == 0, 0.0, change / np.where(tradable, mark, 1.0))
                # Closed positions become exactly zero, not a rounding remainder.
                quantity = np.where(tradable & (new == 0), 0.0, quantity + bought)
                book.traded[i], book.costs[i] = np.abs(change).sum(), costs.sum()
                if keep_fills:
                    missed = ~tradable & ((weights != 0) | (held != 0))
                    size = cash + new.sum()
                    book.fills.append(Fills(t, bought, mark, change, costs, new / size, missed))

        priced = np.isfinite(close[:, t]) & (close[:, t] > 0)
        if not broke:
            mark = np.where(priced, close[:, t], mark)
        held = values()
        book.stale[i] = ((quantity != 0) & ~priced).sum()
        equity = cash + held.sum()
        if equity <= 0:
            # Everything is closed. The loss stands; the simulation never recovers.
            book.insolvent, cash, held = t, float(equity), np.zeros(securities)
            quantity = np.zeros(securities)
        book.equity[i], book.cash[i] = equity, cash
        book.long_value[i], book.short_value[i] = held[held > 0].sum(), -held[held < 0].sum()
    return book
