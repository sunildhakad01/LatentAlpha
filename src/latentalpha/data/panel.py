"""Build the standard daily panel. Bad rows are quarantined, never repaired or filled."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from latentalpha.data import kaggle_us
from latentalpha.data.calendar import sessions
from latentalpha.data.securities import security_id

PANEL_COLUMNS = (
    "security_id",
    "symbol",
    "session_date",
    "available_at",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adjustment_status",
    "source",
    "dataset_version",
)
KEY = ("security_id", "session_date")
_SHIFT = 8
_TOLERANCE = 1e-4  # stored prices are rounded, so allow rounding-sized breaches


def row_violations() -> dict[str, pl.Expr]:
    """Reasons to reject a row. Each uses only that row, so none looks ahead."""
    prices = [pl.col(c) for c in kaggle_us.PRICE_COLUMNS]
    top, bottom = pl.max_horizontal("open", "close"), pl.min_horizontal("open", "close")
    return {
        "missing_value": pl.any_horizontal([c.is_null() for c in [*prices, pl.col("volume")]]),
        "not_a_session": pl.col("available_at").is_null(),
        "non_positive_price": pl.min_horizontal(prices) <= 0,
        "invalid_ohlc": (pl.col("high") < pl.col("low"))
        | (top > pl.col("high") * (1 + _TOLERANCE))
        | (bottom < pl.col("low") * (1 - _TOLERANCE)),
        # A decimal shift in the low or high alone agrees with the other prices. The deepest
        # plausible trading low found in the universe was above one seventh of the close.
        "misplaced_decimal": (pl.col("low") > 0)
        & ((pl.col("low") * _SHIFT < bottom) | (pl.col("high") > top * _SHIFT)),
        "negative_volume": pl.col("volume") < 0,
    }


def build_panel(
    paths: Sequence[Path], *, dataset_version: str = kaggle_us.DATASET_VERSION
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return ``(panel, quarantine)``. Together they hold every raw row exactly once."""
    raw = kaggle_us.scan_raw_files(paths)
    bounds = raw.select(low=pl.col("date").min(), high=pl.col("date").max()).collect()
    low, high = bounds.row(0)
    closes = (
        sessions(low, high)
        .lazy()
        .select("session_date", pl.col("session_close").alias("available_at"))
    )
    # Repeated labels are dictionary-encoded: as plain strings they dominate memory.
    tickers = sorted({p.name.removesuffix(kaggle_us.SUFFIX) for p in paths})
    ids = pl.Enum(pl.select(security_id(pl.Series(tickers))).to_series())
    symbols = pl.Enum([t.upper() for t in tickers])
    names = pl.LazyFrame(
        {"ticker": tickers, "security_id": ids.categories, "symbol": symbols.categories},
        schema_overrides={"security_id": ids, "symbol": symbols},
    )

    statuses = pl.Enum([kaggle_us.STATUS_PRICE_RETURN, kaggle_us.STATUS_TOTAL_RETURN])

    def constant(value: str, name: str) -> pl.Expr:
        return pl.lit(value, dtype=pl.Enum([value])).alias(name)

    reasons = [
        pl.when(expr.fill_null(False)).then(pl.lit(name)) for name, expr in row_violations().items()
    ]
    checked = (
        raw.rename({"date": "session_date"})
        .join(closes, on="session_date", how="left")
        .join(names, on="ticker", how="left")
        .with_columns(
            pl.when(pl.col("session_date") < kaggle_us.DIVIDENDS_REFLECTED_FROM)
            .then(pl.lit(kaggle_us.STATUS_PRICE_RETURN, dtype=statuses))
            .otherwise(pl.lit(kaggle_us.STATUS_TOTAL_RETURN, dtype=statuses))
            .alias("adjustment_status"),
            constant(kaggle_us.SOURCE, "source"),
            constant(dataset_version, "dataset_version"),
            pl.concat_list(reasons).list.drop_nulls().list.join(",").alias("reasons"),
        )
        .select(*PANEL_COLUMNS, "reasons")
        .sort(*KEY)
        .collect(engine="streaming")
    )
    clean = pl.col("reasons") == ""
    return checked.filter(clean).drop("reasons"), checked.filter(~clean)


def write_panel(panel: pl.DataFrame, out_dir: Path) -> None:
    """One Parquet file per year, ordered so date and security filters skip data."""
    for (year,), part in panel.group_by(pl.col("session_date").dt.year(), maintain_order=True):
        target = out_dir / f"year={year}" / "part-0.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        part.write_parquet(target, compression="zstd", statistics=True)
