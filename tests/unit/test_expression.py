"""The expression language: arithmetic, parsing, limits and hashing."""

import numpy as np
import pytest

from latentalpha.discovery.expression import (
    OPERATORS,
    canonical,
    constant,
    depth,
    evaluate,
    expression_hash,
    features_used,
    parse,
    to_text,
)

X = {"a": np.array([0.5, -0.5, 0.0, np.nan]), "b": np.array([0.25, 0.001, 0.0, 0.1])}


def run(text):
    return evaluate(parse(text, X), X)


def test_each_operator_on_worked_values():
    nan = np.nan
    expected = {
        "add(a, b)": [0.75, -0.499, 0, nan],
        "subtract(a, b)": [0.25, -0.501, 0, nan],
        "multiply(a, b)": [0.125, -0.0005, 0, nan],
        "protected_divide(a, b)": [2, -50, 0, nan],
        "protected_divide(b, a)": [0.5, -0.002, 0, nan],
        "protected_divide(b, negate(b))": [-1, -0.1, 0, -1],
        "absolute(a)": [0.5, 0.5, 0, nan],
        "negate(a)": [-0.5, 0.5, 0, nan],
        "protected_log(a)": [np.log(0.5), np.log(0.5), np.log(0.01), nan],
        "minimum(a, b)": [0.25, -0.5, 0, nan],
        "maximum(a, b)": [0.5, 0.001, 0, nan],
        "subtract(a, 0.25)": [0.25, -0.75, -0.25, nan],
    }
    assert {t.split("(")[0] for t in expected} == set(OPERATORS)
    for text, answer in expected.items():
        np.testing.assert_allclose(run(text), answer, atol=1e-12, err_msg=text)


def test_the_most_extreme_nesting_stays_finite():
    tiny, big = "protected_divide(0.5, 0.0)", "1"
    for _ in range(3):
        big = f"protected_divide({big}, 0.0)"
    for text in (big, f"multiply({tiny}, {tiny})", "protected_log(0.0)"):
        assert np.isfinite(run(text)).all()


def test_text_survives_a_round_trip_and_reports_its_size():
    text = "subtract(protected_log(a), multiply(-0.35, b))"
    tree = parse(text, X)
    assert to_text(tree) == text
    assert (len(tree), depth(tree)) == (6, 2)
    assert features_used(tree) == ["a", "b"]


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('true')",
        "eval(a)",
        "a.__class__",
        "lambda: a",
        "add(a, b); a",
        "add(a, unknown)",
        "add(a)",
        "add(a, b",
        "negate(a, b)",
        "add a b",
        "a b",
        "5",
        "1e9",
        "",
        "negate(negate(negate(negate(negate(a)))))",
    ],
)
def test_anything_outside_the_language_is_refused(text):
    with pytest.raises(ValueError):
        parse(text, X)


def test_node_limit_is_enforced():
    assert len(parse("add(a, b)", X, max_nodes=3)) == 3
    with pytest.raises(ValueError, match="too large"):
        parse("add(a, negate(b))", X, max_nodes=3)
    with pytest.raises(ValueError, match="outside"):
        constant(1.5)


@pytest.mark.parametrize(
    ("one", "two", "same"),
    [
        ("add(a, b)", "add(b, a)", True),
        ("maximum(multiply(a, b), 0.5)", "maximum(0.5, multiply(b, a))", True),
        ("negate(negate(a))", "a", True),
        ("absolute(negate(a))", "absolute(a)", True),
        ("protected_log(absolute(a))", "protected_log(a)", True),
        ("absolute(absolute(a))", "absolute(a)", True),
        ("subtract(a, b)", "subtract(b, a)", False),
        ("protected_divide(a, b)", "protected_divide(b, a)", False),
        ("add(a, 0.5)", "add(a, 0.25)", False),
    ],
)
def test_hash_identifies_equal_structures(one, two, same):
    trees = parse(one, X), parse(two, X)
    assert (expression_hash(trees[0]) == expression_hash(trees[1])) == same
    if same:
        assert canonical(trees[0]) == canonical(trees[1])
        np.testing.assert_allclose(*(evaluate(t, X) for t in trees))
