"""Documentation and design rest on these audited facts; a change needs review."""

import json
from pathlib import Path

from latentalpha.config import load_config

ROOT = Path(__file__).parents[2]


def test_committed_audit_matches_documented_findings():
    path = ROOT / "artifacts/feasibility/kaggle_us_stocks_audit.json"
    audit = json.loads(path.read_text())
    assert (audit["stock_files"], audit["empty_files"], audit["rows"]) == (7195, 32, 14_887_665)
    assert audit["last_date"] == "2017-11-10"
    assert audit["securities_ending_before_2017"] == 0  # no delisted securities at all
    assert audit["duplicate_ticker_dates"] == 0


def test_committed_quality_report_is_clean_and_matches_the_documentation():
    report = json.loads((ROOT / "artifacts/data_quality/research.json").read_text())
    critical = [c for c in report["checks"] if c["severity"] == "critical"]
    assert len(critical) == 8
    assert all(c["failures"] == 0 for c in critical)
    assert report["panel"]["rows"] == 14_887_471
    assert report["panel"]["rows"] + report["quarantined_rows"] == report["raw_rows"]
    assert report["universe"]["distinct_securities"] == 452
    assert report["universe"]["last_effective"] < "2016-01-04"


def test_quality_reports_were_built_from_the_current_configuration():
    for profile in ("demo", "research"):
        report = json.loads((ROOT / f"artifacts/data_quality/{profile}.json").read_text())
        config = load_config(ROOT / f"configs/{profile}.yaml")
        assert report["config_sha256"] == config.fingerprint()
