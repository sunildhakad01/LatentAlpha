"""SEC EDGAR companyfacts adapter with point-in-time access.

Optional: no ticker-to-CIK mapping is verified for past dates, so nothing here is
joined to the price panel yet. Callers supply CIKs explicitly.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
import polars as pl

from latentalpha.data.calendar import next_session_open

URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
USER_AGENT_VARIABLE = "LATENTALPHA_SEC_USER_AGENT"
RETRYABLE = {429, 500, 502, 503, 504}

# Tags in order of preference: companies changed tags as standards changed.
CONCEPTS = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "net_income": ("NetIncomeLoss",),
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "equity": ("StockholdersEquity",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
}
FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A", "20-F", "20-F/A", "40-F", "40-F/A")
SCHEMA = {
    "cik": pl.Int64,
    "concept": pl.String,
    "tag": pl.String,
    "tag_priority": pl.Int64,
    "unit": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "value": pl.Float64,
    "accession": pl.String,
    "form": pl.String,
    "filed": pl.Date,
}


class EdgarClient:
    """Cached client limited to two requests per second, with exponential backoff."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        user_agent: str | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        requests_per_second: float = 2.0,
        max_attempts: int = 5,
    ) -> None:
        agent = user_agent or os.environ.get(USER_AGENT_VARIABLE, "")
        if not agent.strip():
            raise ValueError(
                f"set {USER_AGENT_VARIABLE} to identify yourself, "
                "for example 'my-project admin@example.com'"
            )
        self._http = httpx.Client(headers={"User-Agent": agent}, transport=transport, timeout=30)
        self._cache_dir = cache_dir
        self._clock, self._sleep = clock, sleep
        self._interval = 1 / requests_per_second
        self._max_attempts = max_attempts
        self._last_request: float | None = None

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self._interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def company_facts(self, cik: int, *, refresh: bool = False) -> dict:
        cached = self._cache_dir / f"CIK{cik:010d}.json"
        if cached.exists() and not refresh:
            return json.loads(cached.read_text(encoding="utf-8"))
        for attempt in range(self._max_attempts):
            self._throttle()
            response = None
            try:
                response = self._http.get(URL.format(cik=cik))
            except httpx.TransportError:
                if attempt == self._max_attempts - 1:
                    raise
            if response is not None:
                if response.status_code not in RETRYABLE or attempt == self._max_attempts - 1:
                    response.raise_for_status()
                    payload = response.json()
                    self._cache_dir.mkdir(parents=True, exist_ok=True)
                    partial = cached.with_suffix(".part")
                    partial.write_bytes(response.content)
                    os.replace(partial, cached)
                    return payload
            self._sleep(2.0**attempt)
        raise AssertionError("unreachable")


def extract_facts(payload: dict) -> pl.DataFrame:
    """Every reported value, including later restatements, with its filing identity."""
    cik = int(payload["cik"])
    taxonomy = payload.get("facts", {}).get("us-gaap", {})
    rows = [
        (
            cik,
            concept,
            tag,
            priority,
            unit,
            fact.get("start"),
            fact["end"],
            float(fact["val"]),
            fact["accn"],
            fact["form"],
            fact["filed"],
        )
        for concept, tags in CONCEPTS.items()
        for priority, tag in enumerate(tags)
        for unit, facts in taxonomy.get(tag, {}).get("units", {}).items()
        for fact in facts
        if unit == "USD" and fact["form"] in FORMS
    ]
    dates = ("period_start", "period_end", "filed")
    text = {k: (pl.String if k in dates else t) for k, t in SCHEMA.items()}
    frame = pl.DataFrame(rows, schema=text, orient="row").with_columns(
        pl.col(*dates).str.to_date("%Y-%m-%d")
    )
    return next_session_open(frame, "filed").sort("cik", "concept", "period_end", "filed")


def first_reported(facts: pl.DataFrame) -> pl.DataFrame:
    """The earliest filed value for each period. Restatements are excluded."""
    return facts.sort("filed", "accession", "tag_priority").unique(
        ["cik", "concept", "period_start", "period_end"], keep="first", maintain_order=True
    )


def point_in_time(
    facts: pl.DataFrame,
    decisions: pl.DataFrame,
    concept: str,
    *,
    period: Literal["instant", "quarter", "year"],
) -> pl.DataFrame:
    """Latest reporting period known at each ``(cik, decision_at)``, as first reported.

    A filing usable from the next session's open is invisible to earlier decisions.
    Decisions with nothing available get nulls.
    """
    days = (pl.col("period_end") - pl.col("period_start")).dt.total_days()
    matches = {
        "instant": pl.col("period_start").is_null(),
        "quarter": days.is_between(75, 105),
        "year": days.is_between(340, 385),
    }[period]
    known = (
        first_reported(facts.filter(pl.col("concept") == concept, matches))
        # At one filing time keep the newest period; then drop filings that only add
        # older periods, such as comparatives, so a join always finds the newest known.
        .sort("cik", "available_at", "period_end", "accession")
        .unique(["cik", "available_at"], keep="last", maintain_order=True)
        .with_columns(pl.col("period_end").cum_max().over("cik").alias("newest"))
        .filter(pl.col("period_end") == pl.col("newest"))
        # Two filings can describe one period with slightly different start dates.
        .unique(["cik", "period_end"], keep="first", maintain_order=True)
        .select("cik", "available_at", "period_end", "value", "accession", "form", "filed")
        .sort("available_at")
    )
    return decisions.sort("decision_at").join_asof(
        known,
        left_on="decision_at",
        right_on="available_at",
        by="cik",
        strategy="backward",
        check_sortedness=False,
    )
