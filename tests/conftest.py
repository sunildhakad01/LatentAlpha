"""Shared builders. All prices here are synthetic format fixtures, not market data."""

import zipfile
from datetime import date

import pytest
from helpers import HEADER

from latentalpha.data.calendar import sessions


@pytest.fixture
def write_csv(tmp_path):
    def write(ticker, rows, folder="Stocks"):
        path = tmp_path / "raw" / folder / f"{ticker}.us.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(HEADER + "\n".join(rows) + "\n" if rows else "")
        return path

    return write


@pytest.fixture
def trading_days():
    """Sessions around the holdout date: 2015-10-01 to 2016-01-29."""
    return sessions(date(2015, 10, 1), date(2016, 1, 29))["session_date"].to_list()


@pytest.fixture
def make_zip(tmp_path):
    def make(members, name="in.zip"):
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as bundle:
            for member, text in members.items():
                bundle.writestr(member, text)
        return path

    return make
