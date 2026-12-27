"""The published monitoring and explanation files agree with each other and with the models."""

import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from latentalpha.config import load_monitoring_config
from latentalpha.explainability.report import render as render_explanations
from latentalpha.monitoring.report import render as render_monitoring

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "artifacts/public"
MONITORING, EXPLAINED = PUBLIC / "monitoring", PUBLIC / "explainability"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def record() -> dict:
    return _json(MONITORING / "monitoring.json")


@pytest.fixture(scope="module")
def explained() -> dict:
    return _json(EXPLAINED / "explainability.json")


@pytest.fixture(scope="module")
def frames() -> dict[str, pl.DataFrame]:
    return {p.stem: pl.read_parquet(p) for p in MONITORING.glob("*.parquet")}


def test_the_manifest_matches_the_files():
    files = _json(MONITORING / "monitoring_manifest.json")["files"]
    present = {f"{d.name}/{p.name}" for d in (MONITORING, EXPLAINED) for p in d.iterdir()}
    assert set(files) == present - {"monitoring/monitoring_manifest.json"}
    for path, item in files.items():
        content = (PUBLIC / path).read_bytes()
        assert len(content) == item["bytes"], path
        assert hashlib.sha256(content).hexdigest() == item["sha256"], path


def test_both_runs_used_committed_code_and_the_committed_configuration(record, explained):
    for run in (record, explained):
        assert run["uncommitted_changes"] is False
        assert (
            run["monitoring_config_sha256"]
            == load_monitoring_config(ROOT / "configs/monitoring.yaml").fingerprint()
        )


def test_explanations_belong_to_the_published_models(explained):
    published = _json(PUBLIC / "models/experiment.json")
    ic = {
        (m["model"], int(m["validation_window"][0][:4])): m["validation_mean_ic"]
        for m in published["models"]
    }
    for trace in explained["traceability"]:
        assert trace["largest_score_gap"] <= 1e-6
        assert trace["additivity_gap"] <= 1e-6
        assert trace["ic_gap"] <= 1e-6
        assert (trace["model"], trace["year"]) in ic
    assert len(explained["traceability"]) == 16


def test_every_local_case_adds_up_and_hides_the_stock():
    cases = _json(EXPLAINED / "local_explanations.json")
    assert len(cases) == 48
    for case in cases:
        total = case["base"] + sum(p["contribution"] for p in case["contributions"])
        assert total == pytest.approx(case["score"], abs=1e-6)
        assert not {"security_id", "ticker", "symbol", "session_date"} & set(case)


def test_no_published_band_describes_a_handful_of_stocks():
    bands = pl.read_parquet(EXPLAINED / "contribution_by_value.parquet")
    assert bands["rows"].min() >= 20


def test_monitoring_loaded_no_holdout_prices(record):
    assert record["factor_data_end"] < "2016-01-04"
    assert record["model_data_end"] < "2015-01-02"
    assert max(record["gaps_to_published_results"].values()) <= 1e-9


def test_no_model_is_promoted_on_used_data(record):
    assert record["promotion"]
    for case in record["promotion"]:
        assert case["conditions"]["data_not_used_before"] is False
        assert case["may_be_promoted"] is False


def test_the_reports_are_the_rendered_records(record, explained, frames):
    report = (MONITORING / "monitoring_report.md").read_text(encoding="utf-8")
    assert report == render_monitoring(record, frames)
    assert "historical simulation, not live monitoring" in report
    assert "survivorship bias" in report
    report = (EXPLAINED / "explainability_report.md").read_text(encoding="utf-8")
    assert report == render_explanations(
        explained,
        pl.read_parquet(EXPLAINED / "global_importance.parquet"),
        _json(EXPLAINED / "local_explanations.json"),
    )
    assert "associations, not causes" in report
    assert "survivorship bias" in report
