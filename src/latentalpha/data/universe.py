"""Point-in-time universe formation.

A formation on date *f* reads rows dated *f* or earlier and takes effect at the next
session. It ranks by trailing traded value only: returns are never consulted.
"""

from __future__ import annotations

import polars as pl

from latentalpha.config import UniverseConfig

SCHEMA = {
    "formation_date": pl.Date,
    "effective_from": pl.Date,
    "effective_to": pl.Date,
    "security_id": pl.String,
    "liquidity_rank": pl.UInt32,
    "median_dollar_volume": pl.Float64,
    "history_days": pl.UInt32,
}


def form_universe(
    panel: pl.DataFrame,
    securities: pl.DataFrame,
    session_dates: list,
    config: UniverseConfig,
    *,
    wrong_volume: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Membership intervals, both ends inclusive, for each formation date.

    ``session_dates`` is the exchange calendar for the period under study. The panel
    must not begin later than its first date. ``wrong_volume`` lists (security_id, first,
    last) spans whose volume is known to be wrong: those sessions count as untraded.
    """
    eligible = securities.filter(
        pl.col("security_type").is_in(config.eligible_security_types)
    ).select(
        # Files with no rows are absent from the panel's identifiers and drop out here.
        pl.col("security_id").cast(panel.schema["security_id"], strict=False),
        "issuer_group",
    )
    rows = (
        panel.lazy()
        .filter(pl.col("session_date").is_between(session_dates[0], session_dates[-1]))
        .select(
            "security_id",
            "session_date",
            "volume",
            (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
        )
        .join(eligible.lazy(), on="security_id")
        .collect()
    )
    if wrong_volume is not None:
        # Securities absent from this panel cast to null and drop out.
        spans = wrong_volume.with_columns(
            pl.col("security_id").cast(rows["security_id"].dtype, strict=False)
        ).drop_nulls("security_id")
        wrong = pl.col("session_date").is_between(pl.col("first"), pl.col("last")).fill_null(False)
        rows = (
            rows.join(spans, on="security_id", how="left")
            .with_columns(
                pl.when(wrong).then(None).otherwise(pl.col(c)).alias(c)
                for c in ("volume", "dollar_volume")
            )
            .drop("first", "last")
        )
    first = max(config.min_history_days, config.liquidity_lookback_days) - 1
    last_usable = len(session_dates) - 2  # a formation needs a following session
    positions = range(first, last_usable + 1, config.reform_every_days)
    formed = []
    for i in positions:
        formation = session_dates[i]
        window_start = session_dates[i - config.liquidity_lookback_days + 1]
        end = min(i + config.reform_every_days, len(session_dates) - 1)
        past = rows.filter(pl.col("session_date") <= formation)
        in_window = pl.col("session_date") >= window_start
        members = (
            past.group_by("security_id", "issuer_group")
            .agg(
                pl.len().alias("history_days"),
                pl.col("dollar_volume").filter(in_window).median().alias("median_dollar_volume"),
                (in_window & (pl.col("dollar_volume") > 0)).sum().alias("traded_days"),
                pl.col("volume").filter(in_window).median().alias("median_volume"),
                (pl.col("session_date") == formation).any().alias("priced_today"),
            )
            .filter(
                pl.col("priced_today"),
                pl.col("history_days") >= config.min_history_days - config.max_missing_days,
                pl.col("traded_days") >= config.liquidity_lookback_days - config.max_missing_days,
                # Volumes are whole numbers after adjustment. When later reverse splits have
                # shrunk them to a few units, traded value cannot be measured.
                pl.col("median_volume") >= config.min_median_volume,
            )
            .sort(["median_dollar_volume", "security_id"], descending=[True, False])
            .unique("issuer_group", keep="first", maintain_order=True)
            .head(config.max_securities)
            .with_row_index("liquidity_rank", offset=1)
        )
        if members.height < config.min_securities:
            raise ValueError(
                f"{formation}: {members.height} eligible securities; "
                f"{config.min_securities} required"
            )
        formed.append(
            members.select(
                pl.lit(formation).alias("formation_date"),
                pl.lit(session_dates[i + 1]).alias("effective_from"),
                pl.lit(session_dates[end]).alias("effective_to"),
                "security_id",
                "liquidity_rank",
                "median_dollar_volume",
                "history_days",
            ).cast(SCHEMA)
        )
    if not formed:
        raise ValueError("not enough sessions to form a universe")
    return pl.concat(formed)
