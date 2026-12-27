"""Rows below are hand-written format fixtures, not market data."""

import pytest

from latentalpha.data.kaggle_us import integrity_flags, scan_raw_files

HEADER = "Date,Open,High,Low,Close,Volume,OpenInt\n"


def test_reads_canonical_columns_and_skips_empty_files(tmp_path):
    good, empty = tmp_path / "zz-a.us.txt", tmp_path / "empty.us.txt"
    good.write_text(HEADER + "2010-01-04,10,11,9,10.5,100,0\n")
    empty.touch()
    df = scan_raw_files([good, empty]).collect()
    assert df.columns == ["ticker", "date", "open", "high", "low", "close", "volume"]
    assert df["ticker"].to_list() == ["zz-a"]


def test_rejects_unexpected_header(tmp_path):
    path = tmp_path / "zz.us.txt"
    path.write_text("Date,Close\n2010-01-04,10\n")
    with pytest.raises(ValueError, match="unexpected header"):
        scan_raw_files([path])


@pytest.mark.parametrize(
    ("row", "flag"),
    [
        ("2010-01-04,10,9,11,10,100,0", "high_below_low"),
        ("2010-01-04,10,11,9,12,100,0", "open_or_close_outside_range"),
        ("2010-01-04,10,11,0,10,100,0", "non_positive_price"),
        ("2010-01-04,10,11,9,10,0,0", "non_positive_volume"),
        ("2010-01-02,10,11,9,10,100,0", "weekend_date"),
    ],
)
def test_integrity_flags_fire(tmp_path, row, flag):
    path = tmp_path / "zz.us.txt"
    path.write_text(HEADER + row + "\n2010-01-05,10,11,9,10,100,0\n")
    flags = scan_raw_files([path]).select(**integrity_flags()).collect()
    assert flags[flag].to_list() == [True, False]
