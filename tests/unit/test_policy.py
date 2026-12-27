"""Static guards for the AGENTS.md rules that a source scan can enforce."""

import ast
import subprocess
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).parents[2]
SOURCES = sorted(p for d in ("src", "dashboard", "scripts") for p in (ROOT / d).rglob("*.py"))
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "train_test_split", "ShuffleSplit"}
BROKER_MODULES = {"alpaca", "alpaca_trade_api", "ib_insync", "ibapi", "ccxt", "robin_stocks"}


def violations(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            # re.compile and similar attribute calls are fine; bare builtins are not.
            name = getattr(node.func, "id", None)
            if name in FORBIDDEN_CALLS:
                found.append(name)
            # DEAP's compiler and text reader both run strings as code.
            attribute = getattr(node.func, "attr", None)
            owner = getattr(getattr(node.func, "value", None), "id", None)
            if attribute == "from_string" or (owner == "gp" and attribute == "compile"):
                found.append(attribute)
            for kw in node.keywords:
                if kw.arg == "shuffle" and getattr(kw.value, "value", None) is not False:
                    found.append("shuffle")
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            found += [n for n in names if n.split(".")[0] in BROKER_MODULES]
    return found


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_source_obeys_policy(path):
    assert violations(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "bad",
    [
        "eval('1')",
        "KFold(5, shuffle=True)",
        "train_test_split(x)",
        "import ccxt",
        "gp.compile(t, p)",
        "gp.PrimitiveTree.from_string(t, p)",
    ],
)
def test_guard_detects_violations(bad):
    assert violations(bad)


def test_no_market_data_is_tracked():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    raw_suffixes = (".us.txt", ".zip", ".duckdb", ".parquet")
    raw = [f for f in tracked if f.endswith(raw_suffixes) and "artifacts/public/" not in f]
    assert raw == []


def test_public_tables_hold_no_security_level_data():
    for path in (ROOT / "artifacts/public").rglob("*.parquet"):
        assert not {"security_id", "symbol", "ticker"} & set(pl.read_parquet_schema(path)), path
        assert path.stat().st_size < 500_000, path
