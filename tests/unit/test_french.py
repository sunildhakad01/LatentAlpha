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


FIVE = TEXT.replace(",RF", ",RMW,CMA,RF").replace(",    0.01\n", ",    0.2,   0.3,    0.01\n")
MOMENTUM = "Notes\n\n,Mom\n20150102,   0.55\n20150105,  -0.51\n\nCopyright\n"


def zipped(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("f.csv", text)
    return buffer.getvalue()


def test_ingest_stores_each_table_and_its_vintage(tmp_path):
    payloads = {"ff3_daily": TEXT, "ff5_daily": FIVE, "mom_daily": MOMENTUM}
    french.ingest(tmp_path, payloads={k: zipped(v) for k, v in payloads.items()})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["files"]["ff3_daily"]["crsp_vintage"] == "209901"
    dates = [date(2015, 1, 5), date(2015, 1, 2)]
    momentum = french.aligned(tmp_path, "mom_daily", dates)
    assert momentum["session_date"].to_list() == dates
    assert momentum["mom"].to_list() == pytest.approx([-0.0051, 0.0055])
    five = french.aligned(tmp_path, "ff5_daily", [date(2015, 1, 5)])
    assert five.row(0)[1:] == pytest.approx((-0.02, 0.0025, 0.001, 0.002, 0.003, 0.0001))


def test_missing_factor_values_are_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="latentalpha-data factors"):
        french.aligned(tmp_path, "ff3_daily", [])
    texts = {"ff3_daily": TEXT, "ff5_daily": FIVE, "mom_daily": MOMENTUM}
    french.ingest(tmp_path, payloads={k: zipped(v) for k, v in texts.items()})
    for day in (date(2015, 1, 2), date(2015, 1, 6)):  # a missing code, then a missing row
        with pytest.raises(ValueError, match="no value"):
            french.aligned(tmp_path, "ff3_daily", [day])
