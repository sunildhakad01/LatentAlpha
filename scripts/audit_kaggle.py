"""Audit a locally extracted copy of the Kaggle dataset and write aggregate evidence.

Usage: uv run python scripts/audit_kaggle.py <extracted-dir> <output.json>

The output holds counts and dates only. It never contains per-security price data.
"""

import json
import sys
from pathlib import Path

import polars as pl

from latentalpha.data.kaggle_us import scan_raw_files

# Large US companies that stopped trading before the 2017-11 snapshot.
DELISTED_PROBES = {
    "leh": "Lehman Brothers",
    "bsc": "Bear Stearns",
    "mer": "Merrill Lynch",
    "cfc": "Countrywide",
    "ene": "Enron",
    "emc": "EMC",
    "java": "Sun Microsystems",
    "yhoo": "Yahoo (file exists under successor ticker aaba)",
}


UPPER, LOWER = 1 + 1e-4, 1 - 1e-4
INTEGRITY_FLAGS = {
    "high_below_low": pl.col("high") < pl.col("low"),
    "open_or_close_outside_range": (
        (pl.max_horizontal("open", "close") > pl.col("high") * UPPER)
        | (pl.min_horizontal("open", "close") < pl.col("low") * LOWER)
    ),
    "non_positive_price": pl.min_horizontal("open", "high", "low", "close") <= 0,
    "non_positive_volume": pl.col("volume") <= 0,
    "weekend_date": pl.col("date").dt.weekday() > 5,
}


def main(root: Path, out: Path) -> None:
    files = sorted((root / "Stocks").glob("*.us.txt"))
    df = scan_raw_files(files).collect()
    span = df.group_by("ticker").agg(
        first=pl.col("date").min(), last=pl.col("date").max(), rows=pl.len()
    )
    tickers = set(span["ticker"])

    # Point-in-time eligibility: trailing data only, evaluated each January.
    calendar = df.filter(pl.col("ticker") == "ge")["date"].sort()
    eligible = {}
    for year in range(2006, 2018):
        asof = calendar.filter(calendar.dt.year() == year)[0]
        window = calendar.filter(calendar < asof)
        recent, floor = window[-63], window[-252]
        stats = (
            df.filter(pl.col("date").is_between(floor, asof, closed="left"))
            .group_by("ticker")
            .agg(
                history=pl.len(),
                recent=(pl.col("date") >= recent).sum(),
                dollar_volume=(pl.col("close") * pl.col("volume"))
                .filter(pl.col("date") >= recent)
                .median(),
            )
            .filter((pl.col("history") >= 240) & (pl.col("recent") >= 60))
        )
        top = stats["dollar_volume"].sort(descending=True)
        eligible[str(asof)] = {
            "with_history": stats.height,
            "above_10m_usd_median": int((top >= 1e7).sum()),
            "rank_200_median_usd_m": round(top[199] / 1e6, 1),
        }

    returns = df.sort("ticker", "date").select(
        r=pl.col("close") / pl.col("close").shift(1).over("ticker") - 1
    )["r"]
    report = {
        "source": "kaggle:borismarjanovic/price-volume-data-for-all-us-stocks-etfs v3",
        "stock_files": len(files),
        "empty_files": sum(f.stat().st_size == 0 for f in files),
        "rows": df.height,
        "first_date": str(df["date"].min()),
        "last_date": str(df["date"].max()),
        "earliest_final_date_of_any_security": str(span["last"].min()),
        "securities_ending_before_2017": span.filter(pl.col("last").dt.year() < 2017).height,
        "securities_starting_before_2005": span.filter(pl.col("first").dt.year() < 2005).height,
        "securities_starting_2005_02_25": span.filter(
            pl.col("first") == pl.date(2005, 2, 25)
        ).height,
        "tickers_with_class_or_preferred_suffix": span.filter(
            pl.col("ticker").str.contains("[-_]")
        ).height,
        "also_listed_as_etf": len(
            tickers & {f.name.removesuffix(".us.txt") for f in (root / "ETFs").glob("*.us.txt")}
        ),
        "duplicate_ticker_dates": df.height - df.select("ticker", "date").n_unique(),
        "integrity_violations": {
            k: int(df.select(e.sum()).item()) for k, e in INTEGRITY_FLAGS.items()
        },
        "absolute_daily_return_above_50pct": int(
            (returns.is_finite() & (returns.abs() > 0.5)).sum()
        ),
        "delisted_probes_present": {
            f"{t} ({name})": t in tickers for t, name in DELISTED_PROBES.items()
        },
        "eligibility_each_january": eligible,
        "in_memory_mb": round(df.estimated_size("mb")),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
