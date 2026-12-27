from datetime import UTC, date, datetime

import polars as pl

from latentalpha.data.calendar import next_session_open, sessions


def test_sessions_skip_holidays_and_know_early_closes_and_daylight_saving():
    table = sessions(date(2014, 11, 26), date(2014, 12, 1))
    closes = dict(table.select("session_date", "session_close").rows())
    assert closes == {
        date(2014, 11, 26): datetime(2014, 11, 26, 21, tzinfo=UTC),
        date(2014, 11, 28): datetime(2014, 11, 28, 18, tzinfo=UTC),  # 1 p.m. close
        date(2014, 12, 1): datetime(2014, 12, 1, 21, tzinfo=UTC),
    }
    summer = sessions(date(2014, 7, 1), date(2014, 7, 1))["session_close"].item()
    assert summer == datetime(2014, 7, 1, 20, tzinfo=UTC)


def test_a_filing_date_becomes_usable_at_the_next_session_open():
    filed = pl.DataFrame({"filed": [date(2015, 12, 23), date(2015, 12, 24), date(2015, 12, 26)]})
    opens = next_session_open(filed, "filed")["available_at"].to_list()
    assert opens == [
        datetime(2015, 12, 24, 14, 30, tzinfo=UTC),
        datetime(2015, 12, 28, 14, 30, tzinfo=UTC),  # over Christmas and the weekend
        datetime(2015, 12, 28, 14, 30, tzinfo=UTC),
    ]
