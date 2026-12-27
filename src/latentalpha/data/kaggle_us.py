"""Contract for the raw per-security files of the Kaggle US stocks dataset.

Files are named ``<ticker>.us.txt``. The ticker is the one in use in November 2017,
not a permanent identifier, and the set contains no security delisted before then.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

ARCHIVE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"
)
ARCHIVE_SHA256 = "d9317c8fb2d63b9b00db5f933b6c9639d2bf7ea3b918169bb5cec5903dce85a1"

RAW_SCHEMA = {
    "Date": pl.Date,
    "Open": pl.Float64,
    "High": pl.Float64,
    "Low": pl.Float64,
    "Close": pl.Float64,
    "Volume": pl.Int64,
    "OpenInt": pl.Int64,
}
PRICE_COLUMNS = ("open", "high", "low", "close")
_RELATIVE_TOLERANCE = 1e-4  # stored prices are rounded, so allow rounding-sized breaches


def scan_raw_files(paths: Sequence[Path]) -> pl.LazyFrame:
    """Lazily read raw files into canonical columns. Zero-byte files are skipped."""
    usable = [p for p in paths if p.stat().st_size > 0]
    if not usable:
        raise ValueError("no non-empty raw files supplied")
    expected = ",".join(RAW_SCHEMA)
    for path in usable:
        with path.open(encoding="utf-8") as handle:
            header = handle.readline().strip()
        if header != expected:
            raise ValueError(f"{path.name}: unexpected header {header!r}")
    return pl.scan_csv(usable, schema=RAW_SCHEMA, include_file_paths="path").select(
        pl.col("path").str.extract(r"([^/\\]+)\.us\.txt$").alias("ticker"),
        pl.col("Date").alias("date"),
        *(pl.col(c.capitalize()).alias(c) for c in PRICE_COLUMNS),
        pl.col("Volume").alias("volume"),
    )


def integrity_flags() -> dict[str, pl.Expr]:
    """Row-level integrity violations, keyed by name. True means the row is suspect."""
    upper, lower = 1 + _RELATIVE_TOLERANCE, 1 - _RELATIVE_TOLERANCE
    return {
        "high_below_low": pl.col("high") < pl.col("low"),
        "open_or_close_outside_range": (
            (pl.max_horizontal("open", "close") > pl.col("high") * upper)
            | (pl.min_horizontal("open", "close") < pl.col("low") * lower)
        ),
        "non_positive_price": pl.min_horizontal(*PRICE_COLUMNS) <= 0,
        "non_positive_volume": pl.col("volume") <= 0,
        "weekend_date": pl.col("date").dt.weekday() > 5,
    }
