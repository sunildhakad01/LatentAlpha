"""End to end on synthetic files: raw CSV to validated Parquet to DuckDB."""

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from helpers import csv_rows

from latentalpha.backtesting import holdout
from latentalpha.config import load_config
from latentalpha.data.cli import build_store
from latentalpha.data.panel import build_panel
from latentalpha.data.quality import CriticalDataError
from latentalpha.data.store import connect
from latentalpha.factors.research import load_market


@pytest.fixture
def config(trading_days):
    base = load_config(Path(__file__).parents[2] / "configs/demo.yaml")
    universe = base.universe.model_copy(
        update={
            "min_securities": 2,
            "max_securities": 2,
            "reform_every_days": 10,
            "liquidity_lookback_days": 5,
            "min_history_days": 10,
            "max_missing_days": 1,
        }
    )
    data = base.data.model_copy(update={"start": trading_days[0], "end": trading_days[-1]})
    return base.model_copy(update={"universe": universe, "data": data})


@pytest.fixture
def raw(tmp_path, write_csv, trading_days):
    bad = f"{trading_days[3]},10,9,11,10,100,0"
    write_csv("aa", csv_rows(trading_days, price=20.0, volume=300))
    write_csv("bb", [*csv_rows(trading_days[:3]), bad, *csv_rows(trading_days[4:])])
    write_csv("cc", csv_rows(trading_days, volume=1))
    write_csv("empty", [])
    write_csv("spy", csv_rows(trading_days, price=200.0), folder="ETFs")
    return tmp_path / "raw"


@pytest.fixture
def store(tmp_path, raw, config):
    build_store(raw, tmp_path / "store" / "demo", config)
    return tmp_path / "store" / "demo"


def hashes(store):
    return {
        str(p.relative_to(store)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in store.rglob("*.parquet")
    }


def test_parquet_round_trip_preserves_values_and_types(raw, store):
    expected, _ = build_panel(sorted((raw / "Stocks").glob("*.txt")))
    actual = pl.read_parquet(store / "panel/*/*.parquet", hive_partitioning=False)
    assert actual.schema.names() == expected.schema.names()
    assert actual.schema["available_at"] == pl.Datetime("us", "UTC")
    assert (actual.schema["close"], actual.schema["volume"]) == (pl.Float64, pl.Int64)
    # Labels are dictionary-encoded and files are split by year, so compare as sorted text.
    labels = pl.col("security_id", "symbol", "adjustment_status", "source", "dataset_version")
    key = ["security_id", "session_date"]
    text = labels.cast(pl.String)
    assert actual.with_columns(text).sort(key).equals(expected.with_columns(text).sort(key))


def test_duckdb_agrees_with_polars(store, config):
    connection = connect(store, holdout_start=config.validation.holdout_start)
    rows = connection.execute(
        "select symbol, count(*), sum(close * volume) from daily_panel group by 1 order by 1"
    ).fetchall()
    frame = (
        pl.read_parquet(store / "panel/*/*.parquet", hive_partitioning=False)
        .filter(pl.col("session_date") < config.validation.holdout_start)
        .group_by(pl.col("symbol").cast(pl.String))
        .agg(pl.len(), (pl.col("close") * pl.col("volume")).sum().alias("value"))
        .sort("symbol")
    )
    assert rows == frame.rows()


def test_the_holdout_is_hidden_by_default(store, config):
    cutoff = config.validation.holdout_start
    for table in ("daily_panel", "benchmark"):
        query = f"select max(session_date) from {table}"
        assert connect(store, holdout_start=cutoff).execute(query).fetchone()[0] < cutoff
        opened = connect(store, holdout_start=cutoff, include_holdout=True)
        assert opened.execute(query).fetchone()[0] >= cutoff
    universe = pl.read_parquet(store / "universe.parquet")
    assert universe["effective_to"].max() < cutoff


def test_etfs_stay_out_of_the_panel_and_bad_rows_out_of_everything(store, trading_days):
    panel = pl.read_parquet(store / "panel/*/*.parquet", hive_partitioning=False)
    assert "SPY" not in set(panel["symbol"].cast(pl.String))
    quarantine = pl.read_parquet(store / "quarantine.parquet")
    assert quarantine.select(pl.col("symbol").cast(pl.String), "session_date").rows() == [
        ("BB", trading_days[3])
    ]


def test_rebuilding_gives_identical_files(raw, store, config):
    first = hashes(store)
    build_store(raw, store, config)
    assert hashes(store) == first


def test_a_failed_build_keeps_the_previous_store(raw, store, config, write_csv, trading_days):
    first = hashes(store)
    write_csv("bb", csv_rows([trading_days[0], trading_days[0]]))
    with pytest.raises(CriticalDataError, match="duplicate_security_date"):
        build_store(raw, store, config)
    assert hashes(store) == first


def test_only_the_holdout_loader_reaches_past_the_holdout_start(store, config):
    end = config.validation.holdout_start.replace(day=20)
    assert max(load_market(store, config).dates) < config.validation.holdout_start
    later = holdout.load_period(store, config, end)
    assert config.validation.holdout_start < max(later.dates) < end
    assert later.member[:, -1].any()
    early = load_market(store, config)
    n = len(early.dates)
    ours = [later.security_ids.index(i) for i in early.security_ids]
    np.testing.assert_array_equal(later.close[ours, :n], early.close)
    np.testing.assert_array_equal(later.member[ours, :n], early.member)


def test_a_universe_that_changed_is_refused(store, config):
    path = store / "universe.parquet"
    frame = pl.read_parquet(path)
    frame.with_columns(pl.col("liquidity_rank") + 1).write_parquet(path)
    with pytest.raises(ValueError, match="disagrees with the frozen one"):
        holdout.final_universe(store, config)
