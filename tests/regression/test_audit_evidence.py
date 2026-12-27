"""Documentation and design rest on these audited facts; a change needs review."""

import json
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_committed_audit_matches_documented_findings():
    path = ROOT / "artifacts/feasibility/kaggle_us_stocks_audit.json"
    audit = json.loads(path.read_text())
    assert (audit["stock_files"], audit["empty_files"], audit["rows"]) == (7195, 32, 14_887_665)
    assert audit["last_date"] == "2017-11-10"
    assert audit["securities_ending_before_2017"] == 0  # no delisted securities at all
    assert audit["duplicate_ticker_dates"] == 0
