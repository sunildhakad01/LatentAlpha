from datetime import timedelta

import polars as pl
import pytest
from helpers import csv_rows

from latentalpha.data import quality
from latentalpha.data.panel import build_panel


@pytest.fixture
def panel(write_csv, trading_days):
    gappy = trading_days[:5] + trading_days[13:20]
    paths = [write_csv("aa", csv_rows(trading_days[:20])), write_csv("bb", csv_rows(gappy))]
    return build_panel(paths)[0]


def failures(checks):
    return {c.name: c.failures for c in checks}


def test_clean_panel_passes(panel):
    checks = quality.critical_checks(panel)
    assert set(failures(checks).values()) == {0}
    quality.require_clean(checks)


@pytest.mark.parametrize(
    ("corrupt", "name", "count"),
    [
        (lambda p: pl.concat([p, p.head(2)]), "duplicate_security_date", 2),
        (
            lambda p: p.with_columns(pl.col("available_at") - timedelta(hours=1)),
            "wrong_availability_time",
            32,
        ),
        (
            lambda p: p.with_columns(pl.lit("AA").alias("symbol")),
            "inconsistent_identifiers",
            1,
        ),
        (lambda p: p.with_columns(pl.lit(0.0).alias("low")), "non_positive_price", 32),
        (lambda p: p.with_columns(pl.lit(-5).alias("volume")), "negative_volume", 32),
    ],
)
def test_critical_failures_are_counted_and_stop_the_build(panel, corrupt, name, count):
    checks = quality.critical_checks(corrupt(panel))
    assert failures(checks)[name] == count
    with pytest.raises(quality.CriticalDataError, match=name):
        quality.require_clean(checks)


def test_missing_sessions_are_reported_and_never_filled(panel):
    gaps = quality.missing_sessions(panel).filter(pl.col("security_id") == "kus:bb")
    assert gaps.select("missing", "longest_gap", "rows").row(0) == (8, 8, 12)
    assert panel.filter(pl.col("security_id") == "kus:bb").height == 12
    found = failures(quality.warning_checks(panel, min_history_days=15))
    assert found["missing_sessions"] == 8
    assert found["gap_over_5_sessions"] == found["short_history"] == 1
