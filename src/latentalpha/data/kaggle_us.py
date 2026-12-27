"""Contract for the raw per-security files of the Kaggle US stocks dataset.

Files are named ``<ticker>.us.txt``. The ticker is the one in use in November 2017,
not a permanent identifier, and the set contains no security delisted before then.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import polars as pl

SOURCE = "kaggle_us_stocks"
ARCHIVE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"
)
ARCHIVE_SHA256 = "d9317c8fb2d63b9b00db5f933b6c9639d2bf7ea3b918169bb5cec5903dce85a1"
DATASET_VERSION = f"3+{ARCHIVE_SHA256[:12]}"
PROVENANCE = {
    "source": SOURCE,
    "title": "Huge Stock Market Dataset (Boris Marjanovic, Kaggle)",
    "page": "https://www.kaggle.com/borismarjanovic/price-volume-data-for-all-us-stocks-etfs/",
    "license_declared": "CC0: Public Domain (declared by uploader; original source not named)",
    "redistribution": "not permitted by project policy: origin rights unverified",
    "adjustment": "prices back-adjusted for splits throughout, but for dividends only from about "
    "2011-03, contrary to the publisher's description; volume adjusted inversely, so "
    "close * volume approximates traded value",
}
# Measured against a second vendor on ex-dividend dates of SPY, KO and XOM: none is
# reflected up to 2011-02-09, and all tested are from 2011-03-11. Returns before this
# date therefore exclude dividends. See docs/DATA_SOURCES.md.
DIVIDENDS_REFLECTED_FROM = date(2011, 3, 11)
# Sessions where the source adjusted volume twice for a split, so that price times volume is
# wrong by a large factor: Berkshire B 50 times too high, AIG 20 times too low. Measured from
# steps in traded value at the split dates. Such volumes never count towards the universe.
WRONG_VOLUME = {
    "brk-b": (date(1996, 1, 1), date(2010, 1, 20)),
    "aig": (date(2008, 9, 15), date(2009, 6, 30)),
}
STATUS_PRICE_RETURN = "split_adjusted_dividends_not_reflected"
STATUS_TOTAL_RETURN = "split_and_dividend_adjusted"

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
SUFFIX = ".us.txt"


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
