import itertools

import polars as pl
import pytest
from helpers import csv_rows

from latentalpha.config import UniverseConfig
from latentalpha.data.panel import build_panel
from latentalpha.data.securities import build_metadata
from latentalpha.data.universe import form_universe

CONFIG = UniverseConfig(
    min_securities=1,
    max_securities=2,
    reform_every_days=5,
    liquidity_lookback_days=5,
    min_history_days=10,
    max_missing_days=1,
    eligible_security_types=("unclassified", "share_class"),
    share_class_groups={"PAIR": ("CC", "DD")},
)


@pytest.fixture
def market(write_csv, trading_days):
    """aa becomes the most traded name only from day 20; cc and dd share an issuer."""
    d = trading_days[:40]
    tables = {
        "aa": csv_rows(d[:20], volume=10) + csv_rows(d[20:], volume=99_000),
        "bb": csv_rows(d, volume=2000),
        "cc": csv_rows(d, volume=5000),
        "dd": csv_rows(d, volume=4000),
        "late": csv_rows(d[15:], volume=50_000),
        "bank_a": csv_rows(d, volume=90_000),
    }
    panel, _ = build_panel([write_csv(t, rows) for t, rows in tables.items()])
    files = pl.DataFrame({"folder": ["Stocks"] * len(tables), "ticker": list(tables)})
    coverage = panel.group_by(pl.col("security_id").cast(pl.String)).len("rows")
    return panel, build_metadata(files, coverage, CONFIG.share_class_groups), d


def members(universe):
    grouped = universe.sort("formation_date", "liquidity_rank").group_by(
        "formation_date", maintain_order=True
    )
    return {k[0]: [i.removeprefix("kus:") for i in g["security_id"]] for k, g in grouped}


def test_selection_uses_only_information_known_on_the_formation_date(market):
    panel, securities, days = market
    by_date = members(form_universe(panel, securities, days, CONFIG))
    assert by_date[days[9]] == ["cc", "bb"]  # before aa and late become active
    assert by_date[days[24]][0] == "aa"


def test_removing_the_future_changes_no_past_universe(market):
    panel, securities, days = market
    full = form_universe(panel, securities, days, CONFIG)
    for cut in (days[14], days[24]):
        past = panel.filter(pl.col("session_date") <= cut)
        calendar = days[: days.index(cut) + 2]
        truncated = form_universe(past, securities, calendar, CONFIG)
        keep = ["formation_date", "effective_from", "security_id", "liquidity_rank"]
        expected = full.filter(pl.col("formation_date") <= cut)
        assert truncated.select(keep).equals(expected.select(keep))


def test_membership_starts_after_formation_and_periods_do_not_overlap(market):
    panel, securities, days = market
    universe = form_universe(panel, securities, days, CONFIG)
    spans = universe.select("formation_date", "effective_from", "effective_to").unique()
    spans = spans.sort("formation_date").rows()
    assert all(formed < start <= end for formed, start, end in spans)
    for (_, _, end), (_, start, _) in itertools.pairwise(spans):
        assert days.index(start) == days.index(end) + 1


def test_new_listings_wait_for_enough_history(market):
    panel, securities, days = market
    by_date = members(form_universe(panel, securities, days, CONFIG))
    assert "late" not in by_date[days[19]]  # five rows only
    assert "late" in by_date[days[24]]  # ten rows


def test_ineligible_types_and_second_share_classes_are_excluded(market):
    panel, securities, days = market
    names = {
        n
        for group in members(form_universe(panel, securities, days, CONFIG)).values()
        for n in group
    }
    assert names.isdisjoint({"bank_a", "dd"})


def test_selection_ignores_returns(market):
    """Rescaling price and volume inversely changes returns but not traded value."""
    panel, securities, days = market
    boost = (
        pl.when(pl.col("symbol") == "BB").then(pl.col("session_date").rank("dense")).otherwise(1)
    )
    changed = panel.with_columns(
        pl.col("close") * boost, (pl.col("volume") / boost).alias("volume")
    )
    assert members(form_universe(changed, securities, days, CONFIG)) == members(
        form_universe(panel, securities, days, CONFIG)
    )


def test_a_security_without_a_price_today_is_not_selected(market):
    panel, securities, days = market
    absent = (pl.col("symbol") == "CC") & (pl.col("session_date") == days[9])
    by_date = members(form_universe(panel.filter(~absent), securities, days, CONFIG))
    assert "cc" not in by_date[days[9]]


def test_too_few_securities_is_an_error(market):
    panel, securities, days = market
    strict = CONFIG.model_copy(update={"min_securities": 50})
    with pytest.raises(ValueError, match="50 required"):
        form_universe(panel, securities, days, strict)


def test_a_stock_whose_volume_was_rounded_away_cannot_qualify(write_csv, trading_days):
    """Audit finding D1: later reverse splits left DryShips with volumes of 0 to 7."""
    d = trading_days[:40]
    tables = {"aa": csv_rows(d, volume=2000), "tiny": csv_rows(d, volume=3, price=1e7)}
    panel, _ = build_panel([write_csv(t, rows) for t, rows in tables.items()])
    files = pl.DataFrame({"folder": ["Stocks"] * 2, "ticker": list(tables)})
    coverage = panel.group_by(pl.col("security_id").cast(pl.String)).len("rows")
    config = CONFIG.model_copy(update={"min_median_volume": 100})
    found = form_universe(panel, build_metadata(files, coverage, {}), d, config)
    assert found["security_id"].unique().to_list() == ["kus:aa"]


def test_sessions_with_wrong_volume_do_not_count(market):
    """Audit finding D2: Berkshire ranked first because volume was split-adjusted twice."""
    panel, securities, days = market
    wrong = pl.DataFrame({"security_id": ["kus:cc"], "first": [days[0]], "last": [days[17]]})
    config = CONFIG.model_copy(update={"max_securities": 4})
    by_date = members(form_universe(panel, securities, days, config, wrong_volume=wrong))
    # Until enough correct sessions exist, the other share class stands in.
    assert by_date[days[9]] == ["dd", "bb", "aa"]
    assert by_date[days[14]] == ["dd", "bb", "aa"]
    assert by_date[days[29]] == ["aa", "late", "cc", "bb"]
