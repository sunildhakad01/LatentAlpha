"""Bounded arithmetic on published daily returns. No simulation, no fitting.

Definitions follow ``latentalpha.backtesting.metrics``; tests compare the two. The one
difference: the risk-free rate may not be redistributed, so ratios here do not deduct it.
"""

import math

import numpy as np
import pandas as pd

YEAR = 252
MIN_RISK, MIN_TAIL = 20, 100
DEAR_BPS = 50.0


def net_returns(
    gross: np.ndarray, traded: np.ndarray, traded_dear: np.ndarray, bps: float
) -> np.ndarray:
    """Subtract costs. Costs shrink trades a little, hence the interpolation (ADR-065)."""
    if not 0 <= bps <= DEAR_BPS:
        raise ValueError(f"costs must be between 0 and {DEAR_BPS:.0f} bps")
    share = traded + (traded_dear - traded) * bps / DEAR_BPS
    return (1 + gross) * (1 - bps / 1e4 * share) - 1


def drawdown(returns: np.ndarray) -> np.ndarray:
    """Distance below the highest earlier value. The starting value counts as a peak."""
    wealth = np.cumprod(1 + returns)
    return wealth / np.maximum(np.maximum.accumulate(wealth), 1.0) - 1


def measures(returns: np.ndarray, benchmark: np.ndarray | None = None) -> dict:
    """None marks a measure that is undefined or needs more sessions."""
    n = len(returns)
    growth = float(np.prod(1 + returns))
    risk = float(returns.std(ddof=1)) if n >= MIN_RISK else None
    fall = float(drawdown(returns).min()) if n else None
    out = {
        "sessions": n,
        "cumulative_return": growth - 1 if n else None,
        "cagr": growth ** (YEAR / n) - 1 if n >= YEAR else None,
        "annual_volatility": risk * math.sqrt(YEAR) if risk is not None else None,
        "return_per_risk": float(returns.mean()) / risk * math.sqrt(YEAR) if risk else None,
        "max_drawdown": fall,
        "var_95": None,
        "cvar_95": None,
        "information_ratio": None,
        "beta_to_universe": None,
    }
    if n >= MIN_TAIL:
        cut = np.quantile(returns, 0.05)
        out["var_95"] = float(-cut)
        out["cvar_95"] = float(-returns[returns <= cut].mean())
    if benchmark is not None and n >= MIN_RISK:
        active = returns - benchmark
        spread = active.std(ddof=1)
        if spread > 1e-12:
            out["information_ratio"] = float(active.mean() / spread * math.sqrt(YEAR))
        joint = np.cov(returns, benchmark)
        if joint[1, 1] > 1e-24:
            out["beta_to_universe"] = float(joint[0, 1] / joint[1, 1])
    return out


def rolling_volatility(returns: np.ndarray, days: int) -> np.ndarray:
    return pd.Series(returns).rolling(days).std(ddof=1).to_numpy() * math.sqrt(YEAR)


def fall_periods(dates, returns: np.ndarray, count: int = 5) -> pd.DataFrame:
    """The deepest falls: start, low, recovery and length in sessions."""
    depth = drawdown(returns)
    rows, start = [], None
    for i, d in enumerate([*depth, 0.0]):
        ended = i == len(depth)
        if d < 0 and start is None:
            start = i
        elif start is not None and (d >= 0 or ended):
            low = start + int(np.argmin(depth[start:i]))
            rows.append(
                {
                    "Began": dates[start],
                    "Low": dates[low],
                    "Recovered": None if ended else dates[i],
                    "Depth": float(depth[low]),
                    "Sessions": i - start,
                }
            )
            start = None
    columns = ["Began", "Low", "Recovered", "Depth", "Sessions"]
    return pd.DataFrame(rows, columns=columns).sort_values("Depth").head(count)


def parse(expression: str) -> tuple:
    """Read ``name(argument, ...)`` into nested (label, children). Nothing is executed."""
    position = 0

    def node() -> tuple:
        nonlocal position
        start = position
        while position < len(expression) and expression[position] not in "(),":
            position += 1
        label, children = expression[start:position].strip(), []
        if not label:
            raise ValueError("not a valid expression")
        if position < len(expression) and expression[position] == "(":
            while expression[position] != ")":
                position += 1
                children.append(node())
                if position >= len(expression):
                    raise ValueError("a bracket is not closed")
            position += 1
        return label, children

    tree = node()
    if position != len(expression):
        raise ValueError("text follows the expression")
    return tree


def tree_layout(tree: tuple) -> tuple[list[tuple[float, int, str]], list[tuple[int, int]]]:
    """Positions (x, depth, label) and edges between them. Leaves are evenly spaced."""
    nodes: list = []
    edges: list[tuple[int, int]] = []
    leaves = 0

    def place(part: tuple, depth: int) -> int:
        nonlocal leaves
        label, children = part
        index = len(nodes)
        nodes.append(None)
        below = [place(c, depth + 1) for c in children]
        edges.extend((index, b) for b in below)
        if below:
            x = sum(nodes[b][0] for b in below) / len(below)
        else:
            x, leaves = float(leaves), leaves + 1
        nodes[index] = (x, depth, label)
        return index

    place(tree, 0)
    return nodes, edges
