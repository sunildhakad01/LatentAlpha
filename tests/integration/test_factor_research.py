"""The whole factor study on synthetic noise, with real session dates."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from factor_data import altered, noise_market

from latentalpha.config import load_config
from latentalpha.data.calendar import sessions
from latentalpha.factors import research

CONFIG = load_config(Path(__file__).parents[2] / "configs/demo.yaml")
HOLDOUT = CONFIG.validation.holdout_start


@pytest.fixture(scope="module")
def market():
    days = sessions(CONFIG.data.start, HOLDOUT - timedelta(days=1))["session_date"].to_list()
    m = noise_market(sessions=len(days), seed=5, missing=0.001)
    member = m.member.copy()
    member[:, :252] = False
    return replace(m, dates=days, member=member)


@pytest.fixture(scope="module")
def result(market):
    return research.evaluate(market, CONFIG)


def test_noise_supports_nothing(result):
    assert not any(h["passes"] for h in result["h1"].values())
    table = result["statistics"].filter(pl.col("sample") == "test_windows")
    assert table.height == 20 * 3
    assert (table.filter(pl.col("horizon") == 5)["q_bh"] > 0.05).all()


def test_a_planted_signal_is_found(market):
    """Tomorrow's opens drift with today's relative volume, so relvol must pass."""
    volume = market.volume / np.nanmedian(market.volume, axis=1, keepdims=True)
    push = np.nan_to_num(np.log(volume) - np.nanmean(np.log(volume), axis=0))
    drift = np.cumsum(np.roll(push, 1, axis=1) * 0.01, axis=1)

    def edit(name, x):
        if name in ("open", "high", "low", "close"):
            x *= np.exp(np.roll(drift, 1, axis=1))

    h1 = research.evaluate(altered(market, edit), CONFIG)["h1"]
    assert h1["relvol_1_20"]["passes"]


def test_fold_selection_cannot_see_past_its_training_window(market, result):
    first = result["windows"].folds[0]

    def edit(name, x):
        # The last training label is complete before this session.
        start = first.train.stop + CONFIG.labels.max_label_span_days
        x[..., start:] *= np.random.default_rng(9).uniform(0.5, 2, x[..., start:].shape)

    changed = research.evaluate(altered(market, edit), CONFIG)
    assert changed["fold_verdicts"][0] == result["fold_verdicts"][0]
    assert not changed["statistics"].equals(result["statistics"])


def test_windows_end_before_the_holdout_with_every_label_known(market, result):
    development = np.nonzero(result["windows"].samples["development"])[0]
    assert market.dates[-1] < HOLDOUT
    assert development[-1] + CONFIG.labels.max_label_span_days == len(market.dates) - 1
    assert development[0] == 252
    for label in result["labels"].values():
        assert (label.end[development] > 0).all()


def test_outputs_keep_security_data_local(market, result, tmp_path):
    research.write_local(market, result, tmp_path / "local")
    performance = {
        "run_seconds": 1.0,
        "peak_rss_mb": 1,
        "factor_values_mb": 1.0,
        "sessions": len(market.dates),
        "last_session_loaded": str(market.dates[-1]),
        "securities": 30,
    }
    research.write_public(result, performance, CONFIG, tmp_path / "public")

    values = pl.read_parquet(tmp_path / "local/factor_values.parquet")
    assert values.height == market.member.sum()
    assert values["available_at"].null_count() == 0
    assert (values["available_at"].dt.date() == values["session_date"]).all()
    labels = pl.read_parquet(tmp_path / "local/labels.parquet")
    known = labels.drop_nulls("forward_5")
    assert (known["label_start_5"] > known["session_date"].cast(pl.Datetime("us", "UTC"))).all()
    assert (known["label_end_5"] > known["label_start_5"]).all()
    assert set(known["relevance_5"]) == {0, 1, 2, 3, 4}

    for path in (tmp_path / "public").glob("*.parquet"):
        assert "security_id" not in pl.read_parquet_schema(path)
    record = json.loads((tmp_path / "public/factor_registry.json").read_text())
    assert len(record["factors"]) == 20
    report = (tmp_path / "public/factor_research_report.md").read_text()
    assert "H1 is not supported" in report
    assert "survivorship bias" in report


def test_a_store_from_another_configuration_is_refused(tmp_path):
    (tmp_path / "quality_report.json").write_text('{"config_sha256": "other"}')
    with pytest.raises(ValueError, match="rebuild"):
        research.load_market(tmp_path, CONFIG)
