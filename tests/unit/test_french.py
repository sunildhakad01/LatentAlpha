"""The numbers below are invented to exercise the parser."""

import io
import json
import zipfile
from datetime import date

import pytest

from latentalpha.data import french

TEXT = """This file was created by using the 209901 CRSP database.
Notes

,Mkt-RF,SMB,HML,RF
20150102,    1.00,   -0.50,  -99.99,    0.01
20150105,   -2.00,    0.25,    0.10,    0.01

Copyright
"""


def test_percentages_become_decimals_and_missing_codes_become_null():
    frame = french.parse(TEXT)
    assert frame.row(0) == (date(2015, 1, 2), pytest.approx(0.01), -0.005, None, 0.0001)
    assert frame.height == 2


def test_factors_carry_no_availability_time_so_cannot_pass_as_signals():
    assert "available_at" not in french.parse(TEXT).columns


def test_changed_layout_is_rejected():
    with pytest.raises(ValueError, match="unexpected factor columns"):
        french.parse(TEXT.replace("SMB,HML", "HML,SMB"))


def test_ingest_records_the_vintage(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("f.csv", TEXT)
    french.ingest(tmp_path, payload=buffer.getvalue())
    assert json.loads((tmp_path / "manifest.json").read_text())["crsp_vintage"] == "209901"
