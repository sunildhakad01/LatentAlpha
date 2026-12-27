"""NYSE sessions and the moment each session's data becomes known."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import exchange_calendars as xcals
import polars as pl

UTC_DATETIME = pl.Datetime("us", "UTC")


@lru_cache(maxsize=8)
def sessions(start: date, end: date) -> pl.DataFrame:
    """Trading sessions with open and close times in UTC, including early closes."""
    # The library rejects single-day and session-free ranges, so widen and then trim.
    margin = timedelta(days=15)
    calendar = xcals.get_calendar(
        "XNYS", start=(start - margin).isoformat(), end=(end + margin).isoformat()
    )
    return (
        pl.DataFrame(
            {
                "session_date": list(calendar.sessions.date),
                "session_open": calendar.opens.to_numpy(dtype="datetime64[us]"),
                "session_close": calendar.closes.to_numpy(dtype="datetime64[us]"),
            },
            schema_overrides={"session_date": pl.Date},
        )
        .with_columns(pl.col("session_open", "session_close").dt.replace_time_zone("UTC"))
        .filter(pl.col("session_date").is_between(start, end))
    )


def next_session_open(frame: pl.DataFrame, date_column: str) -> pl.DataFrame:
    """Add ``available_at``: the open of the first session strictly after a date.

    Used when only a publication date is known, so intraday timing cannot be assumed.
    """
    if frame.is_empty():
        return frame.with_columns(pl.lit(None, UTC_DATETIME).alias("available_at"))
    low, high = frame[date_column].min(), frame[date_column].max()
    known = sessions(low, high + timedelta(days=15)).select(
        pl.col("session_date").alias("_session"), pl.col("session_open").alias("available_at")
    )
    return (
        frame.with_columns((pl.col(date_column) + pl.duration(days=1)).alias("_after"))
        .sort("_after")
        .join_asof(known, left_on="_after", right_on="_session", strategy="forward")
        .drop("_after", "_session", strict=False)
    )
