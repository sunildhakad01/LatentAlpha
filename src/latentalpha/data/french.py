"""Kenneth French daily factor returns, for ex-post attribution only.

The files are revised after publication and carry no real-time release dates, so they
have no ``available_at`` column and must never be used as model features. The library
prohibits redistribution: output stays in the local store.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
_COMMON = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml"}
# The two factor files define SMB differently, so their columns are never mixed.
FILES = {
    "ff3_daily": ("F-F_Research_Data_Factors_daily_CSV.zip", _COMMON | {"RF": "rf"}),
    "ff5_daily": (
        "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
        _COMMON | {"RMW": "rmw", "CMA": "cma", "RF": "rf"},
    ),
    "mom_daily": ("F-F_Momentum_Factor_daily_CSV.zip", {"Mom": "mom"}),
}


def parse(text: str, columns: dict[str, str] = FILES["ff3_daily"][1]) -> pl.DataFrame:
    """Parse the CSV body into decimal returns; the file's missing codes become null."""
    lines = text.splitlines()
    first = "," + next(iter(columns))
    start = next((i for i, line in enumerate(lines) if line.startswith(first)), None)
    if start is None:
        raise ValueError("header row not found: the file format has changed")
    header = [c.strip() for c in lines[start].split(",")][1:]
    if header != list(columns):
        raise ValueError(f"unexpected factor columns {header}")
    body = [line for line in lines[start + 1 :] if re.match(r"\d{8},", line)]
    rows = [[cell.strip() for cell in line.split(",")] for line in body]
    frame = pl.DataFrame(rows, schema=["session_date", *columns.values()], orient="row")
    value = pl.col(*columns.values()).cast(pl.Float64)
    return frame.select(
        pl.col("session_date").str.to_date("%Y%m%d"),
        pl.when(value <= -99).then(None).otherwise(value / 100).name.keep(),
    )


def _download(file: str) -> bytes:
    response = httpx.get(BASE + file, timeout=60, follow_redirects=True)
    response.raise_for_status()
    return response.content


def ingest(out_dir: Path, *, payloads: dict[str, bytes] | None = None) -> pl.DataFrame:
    """Store every factor table and return the three-factor one."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, sources = {}, {}
    for name, (file, columns) in FILES.items():
        payload = _download(file) if payloads is None else payloads[name]
        with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
            text = bundle.read(bundle.namelist()[0]).decode("latin-1")
        frames[name] = parse(text, columns)
        vintage = re.search(r"using the (\d{6}) CRSP", text)
        partial = out_dir / f"{name}.parquet.part"
        frames[name].write_parquet(partial)
        os.replace(partial, out_dir / f"{name}.parquet")
        sources[name] = {
            "source": BASE + file,
            "crsp_vintage": vintage.group(1) if vintage else None,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    manifest = {
        "files": sources,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "permitted_use": "ex-post attribution; no redistribution in any form",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return frames["ff3_daily"]


def aligned(folder: Path, name: str, dates: list) -> pl.DataFrame:
    """One table on exactly the given sessions. A gap is an error, not a zero."""
    path = folder / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run latentalpha-data factors")
    wanted = pl.DataFrame({"session_date": dates}, schema={"session_date": pl.Date})
    frame = wanted.join(pl.read_parquet(path), on="session_date", how="left", maintain_order="left")
    if frame.null_count().sum_horizontal().item():
        raise ValueError(f"{name} has no value on some sessions")
    return frame
