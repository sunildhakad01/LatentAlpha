"""A closed expression language, interpreted one node at a time.

Nothing here runs text as code. Text is split into tokens, and a name must be a listed
operator or a known feature. All operators work element by element on one session's
values, so no expression can look across time. Rolling windows live in the registry.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

MAX_CONSTANT = 1.0
FLOOR = 0.01  # smallest magnitude allowed in a denominator or a logarithm


def protected_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b with |b| raised to at least FLOOR, keeping its sign (zero counts as +)."""
    return a / np.where(np.abs(b) < FLOOR, np.where(b < 0, -FLOOR, FLOOR), b)


def protected_log(a: np.ndarray) -> np.ndarray:
    """ln(max(|a|, FLOOR))."""
    return np.log(np.maximum(np.abs(a), FLOOR))


OPERATORS: dict[str, tuple[int, Callable[..., np.ndarray]]] = {
    "add": (2, np.add),
    "subtract": (2, np.subtract),
    "multiply": (2, np.multiply),
    "protected_divide": (2, protected_divide),
    "absolute": (1, np.abs),
    "negate": (1, np.negative),
    "protected_log": (1, protected_log),
    "minimum": (2, np.minimum),
    "maximum": (2, np.maximum),
}
COMMUTATIVE = {"add", "multiply", "minimum", "maximum"}


@dataclass(frozen=True)
class Node:
    """An operator, a feature or a constant. A tree is a tuple of nodes in prefix order."""

    arity: int
    name: str = ""
    value: float = 0.0


Tree = tuple[Node, ...]


def operator(name: str) -> Node:
    return Node(OPERATORS[name][0], name)


def feature(name: str) -> Node:
    return Node(0, name)


def constant(value: float) -> Node:
    if not abs(value) <= MAX_CONSTANT:
        raise ValueError(f"constant {value} is outside ±{MAX_CONSTANT}")
    return Node(0, "", round(float(value), 3) + 0.0)


def evaluate(tree: Tree, features: Mapping[str, np.ndarray]) -> np.ndarray:
    """Interpret the tree. A missing input makes the output missing."""
    size = len(next(iter(features.values())))
    stack: list[np.ndarray] = []
    for node in reversed(tree):
        if node.arity:
            arguments = [stack.pop() for _ in range(node.arity)]
            stack.append(OPERATORS[node.name][1](*arguments))
        elif node.name:
            stack.append(features[node.name])
        else:
            stack.append(np.full(size, node.value))
    if len(stack) != 1:
        raise ValueError("malformed expression")
    return stack[0]


def _fold(tree: Tree, combine: Callable[[Node, list], object]) -> object:
    stack: list = []
    for node in reversed(tree):
        stack.append(combine(node, [stack.pop() for _ in range(node.arity)]))
    return stack[0]


def _leaf(node: Node) -> str:
    return node.name or format(node.value, "g")


def to_text(tree: Tree) -> str:
    return _fold(tree, lambda n, a: f"{n.name}({', '.join(a)})" if n.arity else _leaf(n))


def depth(tree: Tree) -> int:
    """Operators on the longest path; a lone feature has depth 0."""
    return _fold(tree, lambda n, a: 1 + max(a) if n.arity else 0)


def features_used(tree: Tree) -> list[str]:
    return sorted({n.name for n in tree if not n.arity and n.name})


def canonical(tree: Tree) -> str:
    """Text shared by expressions that differ only in argument order or idle signs."""

    def combine(node: Node, a: list[str]) -> str:
        if not node.arity:
            return _leaf(node)
        if node.name in ("absolute", "protected_log"):  # both ignore the sign
            inner = a[0]
            for idle in ("negate(", "absolute("):
                inner = inner.removeprefix(idle)[:-1] if inner.startswith(idle) else inner
            a = [inner]
        elif node.name == "negate" and a[0].startswith("negate("):
            return a[0].removeprefix("negate(")[:-1]
        elif node.name in COMMUTATIVE:
            a = sorted(a)
        return f"{node.name}({','.join(a)})"

    return _fold(tree, combine)


def expression_hash(tree: Tree) -> str:
    return hashlib.sha256(canonical(tree).encode()).hexdigest()


_TOKEN = re.compile(r"\s*(?:([A-Za-z_][A-Za-z0-9_]*)|(-?\d+(?:\.\d+)?(?:e-?\d+)?)|([(),]))")


def parse(text: str, features: Sequence[str], *, max_depth: int = 4, max_nodes: int = 25) -> Tree:
    """Read an expression, accepting only listed operators, given features and numbers."""
    tokens, at = [], 0
    text = text.strip()
    while at < len(text):
        match = _TOKEN.match(text, at)
        if not match:
            raise ValueError(f"unexpected character at position {at}")
        tokens.append(match.groups())
        at = match.end()
    known, nodes = set(features), []
    position = 0

    def take(symbol: str) -> None:
        nonlocal position
        if position >= len(tokens) or tokens[position][2] != symbol:
            raise ValueError(f"expected '{symbol}'")
        position += 1

    def read(level: int) -> None:
        nonlocal position
        if level > max_depth or len(nodes) >= max_nodes:
            raise ValueError("expression is too large")
        if position >= len(tokens):
            raise ValueError("expression ends too early")
        name, number, _ = tokens[position]
        position += 1
        if number:
            nodes.append(constant(float(number)))
        elif name in OPERATORS:
            nodes.append(operator(name))
            take("(")
            for i in range(OPERATORS[name][0]):
                if i:
                    take(",")
                read(level + 1)
            take(")")
        elif name in known:
            nodes.append(feature(name))
        else:
            raise ValueError(f"unknown name {name!r}")

    read(0)
    if position != len(tokens):
        raise ValueError("text after the end of the expression")
    if not all(math.isfinite(n.value) for n in nodes):
        raise ValueError("constants must be finite")
    return tuple(nodes)
