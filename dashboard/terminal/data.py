"""Read published files through DuckDB, after checking that they are the expected ones.

Every read names its columns and filters, so DuckDB fetches only those parts of a file.
"""

import hashlib
import json
import os
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "public/terminal/terminal_manifest.json"
SCHEMA = 1  # major version this code understands


class ArtifactError(Exception):
    """A file is missing, damaged or from another version. The message is for the reader."""


class NoData(Exception):
    """The file is fine, but nothing in it matches the choice."""


def artifacts() -> Path:
    return Path(os.environ.get("LATENTALPHA_ARTIFACTS", ROOT / "artifacts"))


def stock_files() -> Path:
    """Stock-level files exist only where the terminal runs beside the research data."""
    return Path(os.environ.get("LATENTALPHA_STOCK_FILES", ROOT / "data/terminal"))


@st.cache_resource(show_spinner=False)
def _database() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(
        config={"memory_limit": "256MB", "threads": 2, "autoinstall_known_extensions": False}
    )


def _stamp(path: Path) -> tuple[int, int]:
    """Changes when the file does, so that a cache never outlives its file."""
    info = path.stat()
    return info.st_mtime_ns, info.st_size


@st.cache_data(show_spinner=False, max_entries=64)
def _json(path: str, stamp: tuple[int, int]):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ArtifactError(f"`{Path(path).name}` is damaged and cannot be read.") from error


def manifest() -> dict:
    path = artifacts() / MANIFEST
    if not path.exists():
        raise ArtifactError(
            "The list of published files is missing. Run `uv run latentalpha-terminal`."
        )
    found = _json(str(path), _stamp(path))
    if str(found.get("schema_version", "")).split(".")[0] != str(SCHEMA):
        raise ArtifactError(
            f"The published files use layout {found.get('schema_version')}; "
            f"this terminal reads layout {SCHEMA}."
        )
    return found


@st.cache_data(show_spinner=False, max_entries=256)
def _checksum(path: str, stamp: tuple[int, int]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _checked(name: str) -> tuple[Path, tuple[int, int]]:
    """The path of an artifact whose content matches the manifest."""
    entry = manifest()["files"].get(name)
    path = artifacts() / name
    if entry is None or not path.exists():
        raise ArtifactError(f"`{name}` is missing, so this part cannot be shown.")
    stamp = _stamp(path)
    if _checksum(str(path), stamp) != entry["sha256"]:
        raise ArtifactError(
            f"`{name}` differs from the published version. Run `uv run latentalpha-terminal "
            "--manifest-only` if the change is intended."
        )
    return path, stamp


def record(name: str):
    """A JSON artifact, by its path under ``artifacts/``."""
    path, stamp = _checked(name)
    return _json(str(path), stamp)


@st.cache_data(show_spinner=False, max_entries=128)
def _select(
    path: str,
    stamp: tuple[int, int],
    columns: tuple[str, ...],
    equals: tuple[tuple[str, tuple], ...],
    between: tuple[str, date, date] | None,
    order: tuple[str, ...],
    distinct: bool,
) -> pd.DataFrame:
    # Names are written by this program and quoted; every value is a parameter.
    where = [f'"{c}" in ({", ".join("?" * len(v))})' for c, v in equals]
    values: list = [x for _, v in equals for x in v]
    if between:
        where.append(f'"{between[0]}" between ? and ?')
        values += between[1:]
    query = f"select {'distinct ' if distinct else ''}" + ", ".join(f'"{c}"' for c in columns)
    query += " from read_parquet(?)"
    if where:
        query += " where " + " and ".join(where)
    if order:
        query += " order by " + ", ".join(f'"{c}"' for c in order)
    try:
        return _database().cursor().execute(query, [path, *values]).df()
    except duckdb.BinderException as error:
        raise ArtifactError(f"`{Path(path).name}` lacks an expected column.") from error
    except duckdb.Error as error:
        raise ArtifactError(f"`{Path(path).name}` could not be read.") from error


def table(
    file: str,
    /,
    *columns: str,
    between: tuple[str, date, date] | None = None,
    order: tuple[str, ...] = (),
    distinct: bool = False,
    stock_level: bool = False,
    **equals,
) -> pd.DataFrame:
    """Named columns of a Parquet artifact. ``equals`` filters by one value or a list."""
    if stock_level:
        path = stock_files() / f"{file}.parquet"
        if not path.exists():
            raise ArtifactError(f"`{file}.parquet` is missing. Run `uv run latentalpha-terminal`.")
        stamp = _stamp(path)
    else:
        path, stamp = _checked(f"{file}.parquet")
    chosen = tuple(
        (c, tuple(v) if isinstance(v, list | tuple) else (v,)) for c, v in equals.items()
    )
    if any(not v for _, v in chosen):
        raise NoData("Choose at least one item.")
    found = _select(str(path), stamp, columns, chosen, between, order, distinct)
    if found.empty:
        raise NoData("No results match this choice.")
    return found


def stock_level_problem() -> str | None:
    """Why stock-level views are unavailable, or None if they can be shown."""
    path = stock_files() / "stock_level.json"
    if not path.exists():
        return "absent"
    try:
        found = _json(str(path), _stamp(path))
    except ArtifactError:
        return "damaged"
    same = ("dataset_version", "config_sha256", "schema_version")
    if any(found.get(k) != manifest().get(k) for k in same):
        return "outdated"
    return None


def origin(name: str) -> str:
    """One line that identifies the exact version of a file."""
    entry = manifest()["files"].get(name)
    if entry is None:
        return name
    commit = f" · commit {entry['git_commit'][:7]}" if entry["git_commit"] else ""
    return f"{name}{commit} · sha256 {entry['sha256'][:8]}"
