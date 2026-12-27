"""Data-quality checks and the aggregate report.

``critical`` failures stop the build. ``warning`` items are counted and documented:
they may be real market events, so they are never removed automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import polars as pl

from latentalpha.data.calendar import sessions
from latentalpha.data.panel import KEY, row_violations


class CriticalDataError(RuntimeError):
    pass


@dataclass(frozen=True)
class Check:
    name: str
    severity: str
    failures: int
    detail: str


def missing_sessions(panel: pl.DataFrame) -> pl.DataFrame:
    """Per security: sessions absent between its first and last row, and longest gap."""
    calendar = sessions(panel["session_date"].min(), panel["session_date"].max())
    numbered = calendar.select("session_date").with_row_index("n")
    return (
        panel.select(*KEY)
        .join(numbered, on="session_date")
        .sort("security_id", "n")
        .group_by("security_id", maintain_order=True)
        .agg(
            (pl.col("n").last() - pl.col("n").first() + 1 - pl.len()).alias("missing"),
            (pl.col("n").cast(pl.Int64).diff().max() - 1).fill_null(0).alias("longest_gap"),
            pl.len().alias("rows"),
        )
    )


def critical_checks(panel: pl.DataFrame) -> list[Check]:
    calendar = sessions(panel["session_date"].min(), panel["session_date"].max())
    timing = panel.select("session_date", "available_at").join(
        calendar, on="session_date", how="left"
    )
    ids = panel.select("security_id", "symbol").unique()
    violations = panel.select(
        **{k: e.fill_null(False).sum() for k, e in row_violations().items()}
    ).row(0, named=True)
    found = {
        "duplicate_security_date": panel.height - panel.select(*KEY).n_unique(),
        "inconsistent_identifiers": 2 * ids.height
        - ids["security_id"].n_unique()
        - ids["symbol"].n_unique(),
        "wrong_availability_time": timing.filter(
            pl.col("available_at").ne_missing(pl.col("session_close"))
        ).height,
        **violations,
    }
    return [Check(k, "critical", int(v), "must be zero in the panel") for k, v in found.items()]


def warning_checks(panel: pl.DataFrame, *, min_history_days: int) -> list[Check]:
    gaps = missing_sessions(panel)
    gappy = gaps.filter(pl.col("missing") > 0).height
    moves = panel.sort(*KEY).select(
        (pl.col("close") / pl.col("close").shift(1).over("security_id") - 1).alias("r")
    )["r"]
    # A lasting tenfold jump in traded value: listings and news, but also volumes that
    # the source adjusted twice for a split.
    value = (pl.col("close") * pl.col("volume")).clip(lower_bound=1.0).log(10)
    shifts = (
        panel.sort(*KEY)
        .select("security_id", value.rolling_median(21).over("security_id").alias("m"))
        .with_columns(pl.col("m").shift(-21).over("security_id").alias("later"))
        .filter((pl.col("later") - pl.col("m")).abs() >= 1, pl.max_horizontal("m", "later") >= 7)
    )
    return [
        Check(
            "missing_sessions",
            "warning",
            int(gaps["missing"].sum()),
            f"security-days absent inside a listing, in {gappy} securities; never filled",
        ),
        Check(
            "gap_over_5_sessions",
            "warning",
            gaps.filter(pl.col("longest_gap") > 5).height,
            "securities",
        ),
        Check(
            "short_history",
            "warning",
            gaps.filter(pl.col("rows") < min_history_days).height,
            f"securities with fewer than {min_history_days} rows",
        ),
        Check(
            "zero_volume",
            "warning",
            panel.filter(pl.col("volume") == 0).height,
            "rows with a price but no trading",
        ),
        Check(
            "daily_move_over_50pct",
            "warning",
            int((moves.abs() > 0.5).sum()),
            "rows; real events and possible errors",
        ),
        Check(
            "traded_value_shift_over_10x",
            "warning",
            shifts["security_id"].n_unique(),
            "securities with a lasting tenfold change at over $10M a day",
        ),
    ]


def require_clean(checks: list[Check]) -> None:
    failed = [f"{c.name}={c.failures}" for c in checks if c.severity == "critical" and c.failures]
    if failed:
        raise CriticalDataError("critical data-quality failures: " + ", ".join(failed))


def as_records(checks: list[Check]) -> list[dict]:
    return [asdict(c) for c in checks]
