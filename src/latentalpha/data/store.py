"""DuckDB access to the Parquet store. The default view stops before the holdout."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb


def _literal(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def connect(store: Path, *, holdout_start: date, include_holdout: bool = False):
    """Return an in-memory connection with one view per table.

    ``include_holdout=True`` is reserved for the single final evaluation (AGENTS.md
    rule 4) and for data-quality work that computes no predictive result.
    """
    connection = duckdb.connect()
    limit = "" if include_holdout else f"where session_date < date '{holdout_start.isoformat()}'"
    dated = {
        "daily_panel": store / "panel" / "*" / "*.parquet",
        "benchmark": store / "benchmark.parquet",
        "ff3_ex_post": store.parent / "french" / "ff3_daily.parquet",
    }
    for name, path in dated.items():
        if name == "daily_panel" or path.exists():
            connection.execute(
                f"create view {name} as select * from "
                f"read_parquet({_literal(path)}, hive_partitioning=false) {limit}"
            )
    for name in ("securities", "universe", "quarantine"):
        path = store / f"{name}.parquet"
        if path.exists():
            connection.execute(
                f"create view {name} as select * from read_parquet({_literal(path)})"
            )
    return connection
