"""Security metadata inferred from file names. No external identifier is verified."""

from __future__ import annotations

import polars as pl

# Ticker conventions observed in the dataset, first match wins. Anything without a
# suffix may still be a foreign listing, closed-end fund or SPAC: it is "unclassified".
_PATTERNS = (
    ("called", r"-cl$"),
    ("preferred", r"_"),
    ("warrant", r"-ws"),
    ("unit", r"-u$"),
    ("share_class", r"-[a-z]$"),
)
EQUITY_TYPES = ("unclassified", "share_class")


def security_id(ticker: pl.Expr) -> pl.Expr:
    """Identifier that is unique within this dataset version only."""
    return pl.format("kus:{}", ticker)


def classify(folder: pl.Expr, ticker: pl.Expr) -> pl.Expr:
    kind = pl.lit("unclassified")
    for name, pattern in reversed(_PATTERNS):
        kind = pl.when(ticker.str.contains(pattern)).then(pl.lit(name)).otherwise(kind)
    return pl.when(folder == "ETFs").then(pl.lit("etf")).otherwise(kind)


def build_metadata(
    files: pl.DataFrame, coverage: pl.DataFrame, share_class_groups: dict[str, tuple[str, ...]]
) -> pl.DataFrame:
    """One row per source file, including empty files, which have null coverage.

    ``issuer_group`` links share classes of one company, so that only one is held.
    """
    alias = {symbol: group for group, members in share_class_groups.items() for symbol in members}
    ticker = pl.col("ticker")
    return (
        files.with_columns(
            security_id(ticker).alias("security_id"),
            ticker.str.to_uppercase().alias("symbol"),
            classify(pl.col("folder"), ticker).alias("security_type"),
        )
        .with_columns(
            pl.when(pl.col("security_type") == "share_class")
            .then(pl.col("symbol").str.replace(r"-[A-Z]$", ""))
            .otherwise(pl.col("symbol").replace(alias))
            .alias("issuer_group"),
            pl.lit("file_name_pattern").alias("classification_basis"),
            pl.lit(None, pl.Int64).alias("cik"),
        )
        .drop("ticker", "folder")
        .join(coverage, on="security_id", how="left")
        .sort("security_id")
    )
