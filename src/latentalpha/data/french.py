"""Kenneth French daily three-factor returns, for ex-post attribution only.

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

URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
_NAMES = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RF": "rf"}


def parse(text: str) -> pl.DataFrame:
    """Parse the CSV body into decimal returns; the file's missing codes become null."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(",Mkt-RF")), None)
    if start is None:
        raise ValueError("header row not found: the file format has changed")
    header = [c.strip() for c in lines[start].split(",")][1:]
    if header != list(_NAMES):
        raise ValueError(f"unexpected factor columns {header}")
    body = [line for line in lines[start + 1 :] if re.match(r"\d{8},", line)]
    rows = [[cell.strip() for cell in line.split(",")] for line in body]
    frame = pl.DataFrame(rows, schema=["session_date", *_NAMES.values()], orient="row")
    value = pl.col(*_NAMES.values()).cast(pl.Float64)
    return frame.select(
        pl.col("session_date").str.to_date("%Y%m%d"),
        pl.when(value <= -99).then(None).otherwise(value / 100).name.keep(),
    )


def ingest(out_dir: Path, *, payload: bytes | None = None) -> pl.DataFrame:
    if payload is None:
        response = httpx.get(URL, timeout=60, follow_redirects=True)
        response.raise_for_status()
        payload = response.content
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        text = bundle.read(bundle.namelist()[0]).decode("latin-1")
    frame = parse(text)
    vintage = re.search(r"using the (\d{6}) CRSP", text)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "ff3_daily.parquet.part"
    frame.write_parquet(partial)
    os.replace(partial, out_dir / "ff3_daily.parquet")
    manifest = {
        "source": URL,
        "crsp_vintage": vintage.group(1) if vintage else None,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "permitted_use": "ex-post attribution; no redistribution in any form",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return frame
