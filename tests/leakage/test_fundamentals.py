"""Invented filings: an annual figure, its comparative, and a later restatement."""

from datetime import UTC, date, datetime

import polars as pl
import pytest

from latentalpha.data.edgar import extract_facts, first_reported, point_in_time


def fact(end, value, accession, filed, *, start=None, form="10-K"):
    entry = {"end": end, "val": value, "accn": accession, "form": form, "filed": filed}
    return entry | ({"start": start} if start else {})


Y13 = {"start": "2013-01-01", "end": "2013-12-31"}
Y14 = {"start": "2014-01-01", "end": "2014-12-31"}
PAYLOAD = {
    "cik": 7,
    "facts": {
        "us-gaap": {
            "NetIncomeLoss": {
                "units": {
                    "USD": [
                        fact(value=100, accession="a-13", filed="2014-02-14", **Y13),
                        fact(value=80, accession="a-13A", filed="2014-08-01", form="10-K/A", **Y13),
                        fact(value=120, accession="a-14", filed="2015-02-13", **Y14),
                        # Comparative inside the 2014 report, itself restated.
                        fact(value=75, accession="a-14", filed="2015-02-13", **Y13),
                        # A quarter must not be mistaken for a year.
                        fact(
                            "2015-03-31", 30, "a-15q", "2015-05-01", start="2015-01-01", form="10-Q"
                        ),
                    ]
                }
            },
            "Assets": {"units": {"USD": [fact("2013-12-31", 900, "a-13", "2014-02-14")]}},
        }
    },
}


@pytest.fixture
def facts():
    return extract_facts(PAYLOAD)


def as_of(facts, *moments, concept="net_income", period="year"):
    decisions = pl.DataFrame(
        {"cik": [7] * len(moments), "decision_at": moments},
        schema={"cik": pl.Int64, "decision_at": pl.Datetime("us", "UTC")},
    )
    return point_in_time(facts, decisions, concept, period=period)["value"].to_list()


def at(year, month, day, hour=21, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def test_a_filing_is_invisible_until_the_next_session_opens(facts):
    # Filed Friday 14 February 2014; Monday the 17th was a holiday.
    assert as_of(facts, at(2014, 2, 14), at(2014, 2, 18, 14, 29), at(2014, 2, 18, 14, 30)) == [
        None,
        None,
        100.0,
    ]


def test_restatements_never_replace_the_first_reported_value(facts):
    assert as_of(facts, at(2014, 7, 1), at(2014, 9, 1)) == [100.0, 100.0]
    year = first_reported(facts).filter(period_end=date(2013, 12, 31), concept="net_income")
    assert year["value"].to_list() == [100.0]


def test_a_newer_period_supersedes_but_its_comparative_does_not(facts):
    assert as_of(facts, at(2015, 2, 13), at(2015, 2, 17)) == [100.0, 120.0]


def test_a_late_first_report_of_an_older_period_does_not_displace_a_newer_one():
    older = {"start": "2011-01-01", "end": "2011-12-31"}
    late = fact(value=55, accession="late", filed="2015-06-01", form="10-K/A", **older)
    current = PAYLOAD["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]
    tags = {"NetIncomeLoss": {"units": {"USD": [*current, late]}}}
    facts = extract_facts({"cik": 7, "facts": {"us-gaap": tags}})
    assert as_of(facts, at(2015, 7, 1)) == [120.0]


def test_future_filings_do_not_change_past_answers(facts):
    past = facts.filter(pl.col("filed") <= date(2014, 6, 30))
    moments = (at(2014, 3, 3), at(2014, 6, 30))
    assert as_of(past, *moments) == as_of(facts, *moments)


def test_period_lengths_are_not_mixed(facts):
    assert as_of(facts, at(2015, 6, 1)) == [120.0]
    assert as_of(facts, at(2015, 6, 1), period="quarter") == [30.0]
    assert as_of(facts, at(2014, 3, 3), concept="assets", period="instant") == [900.0]


def test_filing_identity_is_preserved_including_restatements(facts):
    income = facts.filter(concept="net_income", period_end=date(2013, 12, 31))
    assert sorted(income["accession"]) == ["a-13", "a-13A", "a-14"]
    assert set(income["form"]) == {"10-K", "10-K/A"}
