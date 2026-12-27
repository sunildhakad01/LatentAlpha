"""Command line for the data pipeline: ``uv run latentalpha-data --help``."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import time
from datetime import timedelta
from pathlib import Path

import polars as pl

from latentalpha.config import ResearchConfig, load_config
from latentalpha.data import acquire, edgar, french, kaggle_us, quality
from latentalpha.data.calendar import sessions
from latentalpha.data.panel import build_panel, write_panel
from latentalpha.data.securities import build_metadata
from latentalpha.data.universe import form_universe

BENCHMARK = "spy"


def wrong_volume() -> pl.DataFrame:
    return pl.DataFrame(
        [(f"kus:{ticker}", *span) for ticker, span in kaggle_us.WRONG_VOLUME.items()],
        schema={"security_id": pl.String, "first": pl.Date, "last": pl.Date},
        orient="row",
    )


def build_store(raw: Path, store: Path, config: ResearchConfig) -> dict:
    """Build every table in a staging directory, then swap it in once checks pass."""
    started = time.perf_counter()
    staging = store.with_name(store.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    files = {f: sorted((raw / f).glob(f"*{kaggle_us.SUFFIX}")) for f in ("Stocks", "ETFs")}
    panel, quarantine = build_panel(files["Stocks"])
    checks = quality.critical_checks(panel)
    quality.require_clean(checks)
    checks += quality.warning_checks(panel, min_history_days=config.universe.min_history_days)

    listing = pl.DataFrame(
        [
            (folder, p.name.removesuffix(kaggle_us.SUFFIX))
            for folder in files
            for p in files[folder]
        ],
        schema={"folder": pl.String, "ticker": pl.String},
        orient="row",
    )
    coverage = panel.group_by(pl.col("security_id").cast(pl.String)).agg(
        pl.col("session_date").min().alias("first_session"),
        pl.col("session_date").max().alias("last_session"),
        pl.len().alias("rows"),
    )
    securities = build_metadata(listing, coverage, config.universe.share_class_groups)

    write_panel(panel, staging / "panel")
    quarantine.write_parquet(staging / "quarantine.parquet")
    securities.write_parquet(staging / "securities.parquet")

    spy = [p for p in files["ETFs"] if p.name == f"{BENCHMARK}{kaggle_us.SUFFIX}"]
    if spy:
        benchmark, _ = build_panel(spy)
        quality.require_clean(quality.critical_checks(benchmark))
        benchmark.write_parquet(staging / "benchmark.parquet")

    # Stops before the holdout: later membership is formed only at final evaluation.
    days = sessions(config.data.start, config.validation.holdout_start - timedelta(days=1))
    universe = form_universe(
        panel,
        securities,
        days["session_date"].to_list(),
        config.universe,
        wrong_volume=wrong_volume(),
    )
    universe.write_parquet(staging / "universe.parquet")

    reasons = quarantine["reasons"].str.split(",").explode().value_counts(sort=True)
    sizes = universe.group_by("formation_date").len()["len"]
    kinds = securities.group_by("security_type").len().sort("security_type")
    report = {
        "dataset_version": kaggle_us.DATASET_VERSION,
        "profile": config.profile,
        "config_sha256": config.fingerprint(),
        "raw_stock_files": len(files["Stocks"]),
        "raw_rows": panel.height + quarantine.height,
        "panel": {
            "rows": panel.height,
            "securities": coverage.height,
            "sessions": panel["session_date"].n_unique(),
            "first_session": str(panel["session_date"].min()),
            "last_session": str(panel["session_date"].max()),
        },
        "security_files_by_type": dict(kinds.rows()),
        "quarantined_rows": quarantine.height,
        "quarantine_reasons": dict(reasons.rows()),
        "checks": quality.as_records(checks),
        "universe": {
            "formations": len(sizes),
            "first_effective": str(universe["effective_from"].min()),
            "last_effective": str(universe["effective_to"].max()),
            "members_min": int(sizes.min()),
            "members_max": int(sizes.max()),
            "distinct_securities": universe["security_id"].n_unique(),
            "lowest_median_dollar_volume": round(universe["median_dollar_volume"].min()),
        },
        "benchmark_included": bool(spy),
    }
    old = store.with_name(store.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if store.exists():
        os.replace(store, old)
    os.replace(staging, store)
    shutil.rmtree(old, ignore_errors=True)

    parquet = list(store.rglob("*.parquet"))
    report["performance"] = {
        "build_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "store_mb": round(sum(p.stat().st_size for p in parquet) / 1e6, 1),
        "store_files": len(parquet),
    }
    (store / "quality_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-data", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("acquire", help="download or import, verify and extract")
    get.add_argument("--archive", type=Path, help="use this local zip instead of downloading")
    build = commands.add_parser("build", help="build the validated store and universe")
    build.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    build.add_argument("--report", type=Path, help="also write the aggregate report here")
    commands.add_parser("factors", help="fetch Kenneth French factors (ex-post use only)")
    facts = commands.add_parser("fundamentals", help="fetch SEC facts for explicit CIKs")
    facts.add_argument("cik", type=int, nargs="+")
    args = parser.parse_args(argv)

    raw_dir, extracted = args.data_dir / "raw", args.data_dir / "extracted"
    if args.command == "acquire":
        archive = acquire.acquire(raw_dir, local_archive=args.archive)
        print(acquire.extract(archive, extracted))
    elif args.command == "build":
        config = load_config(args.config)
        source = extracted / kaggle_us.ARCHIVE_SHA256[:12]
        if not source.exists():
            parser.error("no verified data: run 'latentalpha-data acquire' first")
        report = build_store(source, args.data_dir / "store" / config.profile, config)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.command == "factors":
        frame = french.ingest(args.data_dir / "store" / "french")
        print(frame.height, frame["session_date"].min(), frame["session_date"].max())
    else:
        client = edgar.EdgarClient(args.data_dir / "raw" / "sec")
        frame = pl.concat([edgar.extract_facts(client.company_facts(c)) for c in args.cik])
        target = args.data_dir / "store" / "fundamentals.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(target)
        print(frame.group_by("cik", "concept").len().sort("cik", "concept"))


if __name__ == "__main__":
    main()
