import polars as pl
import pytest

from latentalpha.data import kaggle_us
from latentalpha.data.panel import PANEL_COLUMNS, build_panel
from latentalpha.data.securities import build_metadata, classify

GOOD = "2015-12-01,10,11,9,10.5,100,0"


def test_csv_ingestion_produces_the_standard_schema(write_csv):
    panel, quarantine = build_panel([write_csv("zz-a", [GOOD]), write_csv("empty", [])])
    assert tuple(panel.columns) == PANEL_COLUMNS
    assert quarantine.is_empty()
    row = panel.row(0, named=True)
    assert (row["security_id"], row["symbol"], row["close"], row["volume"]) == (
        "kus:zz-a",
        "ZZ-A",
        10.5,
        100,
    )
    assert row["dataset_version"] == kaggle_us.DATASET_VERSION


def test_unexpected_header_is_rejected(tmp_path):
    path = tmp_path / "zz.us.txt"
    path.write_text("Date,Close\n2015-12-01,10\n")
    with pytest.raises(ValueError, match="unexpected header"):
        build_panel([path])


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ("2015-12-02,10,9,11,10,100,0", "invalid_ohlc"),
        ("2015-12-02,90.6,90.8,89.8,0.9,100,0", "invalid_ohlc"),  # misplaced decimal point
        # Audit finding D5: a shifted low or high is consistent with the other prices.
        ("2015-12-02,90.1,90.4,0.8874,89.9,100,0", "misplaced_decimal"),
        ("2015-12-02,90.1,904.0,89.1,89.9,100,0", "misplaced_decimal"),
        ("2015-12-02,10,11,0,10,100,0", "non_positive_price"),
        ("2015-12-02,10,11,9,10,-1,0", "negative_volume"),
        ("2015-12-02,10,11,9,,100,0", "missing_value"),
        ("2015-12-05,10,11,9,10,100,0", "not_a_session"),  # Saturday
        ("2015-12-25,10,11,9,10,100,0", "not_a_session"),  # Christmas
    ],
)
def test_bad_rows_are_quarantined_with_a_reason(write_csv, row, reason):
    later = "2015-12-28,10,11,9,10,100,0"
    panel, quarantine = build_panel([write_csv("zz", [GOOD, row, later])])
    assert quarantine["reasons"].to_list() == [reason]
    assert panel.height + quarantine.height == 3  # no raw row is lost


def test_dividend_convention_is_marked_on_each_row(write_csv):
    rows = ["2011-03-10,10,11,9,10,1,0", "2011-03-11,10,11,9,10,1,0"]
    panel, _ = build_panel([write_csv("zz", rows)])
    assert panel["adjustment_status"].to_list() == [
        kaggle_us.STATUS_PRICE_RETURN,
        kaggle_us.STATUS_TOTAL_RETURN,
    ]


@pytest.mark.parametrize(
    ("folder", "ticker", "expected"),
    [
        ("Stocks", "aapl", "unclassified"),
        ("Stocks", "brk-b", "share_class"),
        ("Stocks", "bac_l", "preferred"),
        ("Stocks", "mtl_", "preferred"),
        ("Stocks", "bac-ws-a", "warrant"),
        ("Stocks", "cic-u", "unit"),
        ("Stocks", "jpm_d-cl", "called"),
        ("ETFs", "spy", "etf"),
    ],
)
def test_security_classification(folder, ticker, expected):
    frame = pl.DataFrame({"f": [folder], "t": [ticker]})
    assert frame.select(classify(pl.col("f"), pl.col("t"))).item() == expected


def test_share_classes_resolve_to_one_issuer_and_empty_files_are_listed():
    tickers = ["goog", "googl", "brk-a", "brk-b", "gone"]
    files = pl.DataFrame({"folder": ["Stocks"] * 5, "ticker": tickers})
    coverage = pl.DataFrame({"security_id": [f"kus:{t}" for t in tickers[:4]], "rows": [1] * 4})
    meta = build_metadata(files, coverage, {"ALPHABET": ("GOOG", "GOOGL")})
    groups = dict(meta.select("symbol", "issuer_group").rows())
    assert groups["GOOG"] == groups["GOOGL"] == "ALPHABET"
    assert groups["BRK-A"] == groups["BRK-B"] == "BRK"
    assert meta.filter(pl.col("symbol") == "GONE")["rows"].item() is None
    assert meta["cik"].null_count() == 5
