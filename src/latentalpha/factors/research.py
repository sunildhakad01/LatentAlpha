"""Evaluate every registered factor on development data: ``latentalpha-factors``.

All rules here were fixed in docs/RESEARCH_PROTOCOL.md before the first run. Holdout
prices are never loaded: the store hides them, and this module has no option to ask.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from latentalpha.config import ResearchConfig, load_config
from latentalpha.data.calendar import sessions
from latentalpha.data.kaggle_us import DATASET_VERSION, DIVIDENDS_REFLECTED_FROM
from latentalpha.data.store import connect
from latentalpha.factors import registry
from latentalpha.factors.labels import RETURN_TYPE, Labels, forward_labels
from latentalpha.factors.panel import MarketPanel, Matrix, from_frames
from latentalpha.factors.report import WARNING, render
from latentalpha.factors.transforms import masked, percentile_rank
from latentalpha.statistics import evaluation, inference, selection
from latentalpha.validation.splits import walk_forward_folds

ROLLING_SESSIONS = 252
DECAY_WEEKS = (1, 2, 3, 4)
H1_MIN_T = 3.0
H1_FDR = 0.05
H1_FOLD_SHARE = 0.75


@dataclass(frozen=True)
class Windows:
    """Session masks. ``test`` pools the walk-forward test windows."""

    samples: dict[str, Matrix]
    folds: list


def load_market(store: Path, config: ResearchConfig, *, before: date | None = None) -> MarketPanel:
    """Load prices dated before the holdout, or before an even earlier date."""
    cutoff = min(before or config.validation.holdout_start, config.validation.holdout_start)
    built_from = json.loads((store / "quality_report.json").read_text(encoding="utf-8"))
    if built_from["config_sha256"] != config.fingerprint():
        raise ValueError("the store was built from another configuration: rebuild it")
    return read_market(connect(store, holdout_start=cutoff), config, cutoff)


def read_market(connection, config: ResearchConfig, cutoff: date) -> MarketPanel:
    """Matrices for every security that is ever a member, for sessions before ``cutoff``."""

    def read(query: str) -> pl.DataFrame:
        return pl.from_arrow(connection.sql(query).to_arrow_table())

    columns = "session_date, open, high, low, close, volume"
    early = f"session_date < date '{cutoff.isoformat()}'"
    days = sessions(config.data.start, cutoff)["session_date"]
    return from_frames(
        read(
            f"select security_id, {columns} from daily_panel where security_id::varchar in "
            f"(select distinct security_id from universe) and {early}"
        ),
        read("select * from universe"),
        read(f"select {columns} from benchmark where {early}"),
        days.filter(days < cutoff).to_list(),
    )


def evaluation_windows(m: MarketPanel, config: ResearchConfig) -> Windows:
    v, span = config.validation, config.labels.max_label_span_days
    calendar = sessions(config.data.start, config.data.end)["session_date"].to_list()
    folds = walk_forward_folds(
        calendar,
        n_folds=v.n_folds,
        test_days=v.test_days,
        min_train_days=v.min_train_days,
        label_span_days=span,
        embargo_days=v.embargo_days,
        holdout_start=v.holdout_start,
    )
    position = np.arange(len(m.dates))
    development = m.member.any(axis=0) & (position < len(m.dates) - span)
    dividends = np.array([d >= DIVIDENDS_REFLECTED_FROM for d in m.dates])
    return Windows(
        samples={
            "development": development,
            "test_windows": development & (position >= folds[0].test.start),
            "before_dividends": development & ~dividends,
            "with_dividends": development & dividends,
        },
        folds=folds,
    )


def rolling_mean(series: Matrix, n: int = ROLLING_SESSIONS) -> Matrix:
    frame = pl.Series(series).fill_nan(None)
    return frame.rolling_mean(n, min_samples=int(0.9 * n)).to_numpy()


def _summary(ic: Matrix, spread: Matrix, horizon: int, seed: int) -> dict:
    fit, spread_fit = inference.hac_mean(ic, horizon), inference.hac_mean(spread, horizon)
    low, high = inference.block_bootstrap_ci(ic, horizon, seed=seed)
    valid = ic[np.isfinite(ic)]
    deviation = float(valid.std(ddof=1)) if len(valid) > 1 else np.nan
    return {
        "sessions": len(valid),
        "mean_ic": fit["mean"],
        "ic_std": deviation,
        "ic_ir": fit["mean"] / deviation if deviation else np.nan,
        "positive_ic_share": float((valid > 0).mean()) if len(valid) else np.nan,
        "hac_lags": fit["lags"],
        "hac_t": fit["t"],
        "p_value": fit["p"],
        "ci_low": low,
        "ci_high": high,
        "top_minus_bottom": spread_fit["mean"],
        "top_minus_bottom_t": spread_fit["t"],
    }


def evaluate(m: MarketPanel, config: ResearchConfig) -> dict:
    """Return every result as frames and plain dictionaries. Writes nothing."""
    factors = registry.factors_for(config.factors.initial_count)
    ids, primary = [f.id for f in factors], config.labels.primary_horizon_days
    lag = config.labels.execution_lag_days
    windows = evaluation_windows(m, config)
    labels = {h: forward_labels(m, h, entry_lag=lag) for h in config.labels.horizons_days}
    weekly = {k: forward_labels(m, 5, entry_lag=lag + 5 * (k - 1)) for k in DECAY_WEEKS}
    development = windows.samples["development"]
    members = m.member.sum(axis=0)

    raw, statistics, quantiles, decay, rolling = {}, [], [], [], []
    # Only members matter to an IC. Dropping empty rows makes ranking twice as fast.
    pack = np.argsort(~m.member, axis=0, kind="stable")[: members.max()]
    packed = {
        id(v): np.take_along_axis(v.forward, pack, 0) for v in (*labels.values(), *weekly.values())
    }
    ics = np.full((len(ids), len(m.dates)), np.nan)
    coverage = np.full_like(ics, np.nan)
    turnovers = np.full_like(ics, np.nan)
    cells = m.member & development
    session_of_cell = np.nonzero(cells)[1]
    scores = np.full((len(ids), len(session_of_cell)), np.nan)

    def study(i: int, factor: registry.Factor) -> tuple[list, list, list, list]:
        """Evaluate one factor. Array writes go to its own row, so threads never collide."""
        statistics, quantiles, decay, rolling = [], [], [], []
        value = masked(factor.compute(m), m.member)
        dense = np.take_along_axis(value, pack, 0)
        key = {"factor_id": factor.id, "family": factor.family}
        raw[factor.id] = value
        scores[i] = percentile_rank(value)[cells]
        coverage[i] = np.isfinite(value).sum(axis=0) / np.where(members == 0, np.nan, members)
        group = evaluation.quantile_groups(value)
        turnovers[i] = evaluation.turnover(group, primary)
        for horizon, label in labels.items():
            ic = evaluation.rank_ic(dense, packed[id(label)])
            returns = evaluation.quantile_returns(group, label.forward)
            excess = evaluation.quantile_returns(group, label.excess)
            if horizon == primary:
                ics[i] = ic
            for sample, window in windows.samples.items():
                statistics.append(
                    key
                    | {"horizon": horizon, "sample": sample}
                    | _summary(ic[window], (returns[4] - returns[0])[window], horizon, config.seed)
                    | {
                        "coverage": float(np.nanmean(coverage[i][window])),
                        "turnover": float(np.nanmean(turnovers[i][window])),
                    }
                )
                quantiles += [
                    key
                    | {
                        "horizon": horizon,
                        "sample": sample,
                        "quantile": q + 1,
                        "mean_forward_return": float(np.nanmean(returns[q][window])),
                        "mean_benchmark_relative_return": float(np.nanmean(excess[q][window])),
                    }
                    for q in range(5)
                ]
        for week, label in weekly.items():
            ic = evaluation.rank_ic(dense, packed[id(label)])[development]
            fit = inference.hac_mean(ic, 5)
            decay.append(key | {"week": week, "mean_ic": fit["mean"], "hac_t": fit["t"]})
        smooth = rolling_mean(np.where(development, ics[i], np.nan))
        month_ends = [
            j
            for j in np.nonzero(development)[0]
            if j + 1 == len(m.dates) or m.dates[j + 1].month != m.dates[j].month
        ]
        rolling += [
            key | {"session_date": m.dates[j], "rolling_ic": float(smooth[j])}
            for j in month_ends
            if np.isfinite(smooth[j])
        ]
        return statistics, quantiles, decay, rolling

    with ThreadPoolExecutor(config.compute.threads) as pool:
        for part in pool.map(study, range(len(factors)), factors):  # keeps registry order
            for table_rows, new in zip((statistics, quantiles, decay, rolling), part, strict=True):
                table_rows += new
    raw = {factor: raw[factor] for factor in ids}

    table = pl.DataFrame(statistics)
    # One family per horizon and sample: every registered factor, whatever its result.
    table = table.with_columns(
        pl.col("p_value")
        .map_batches(
            lambda s, method=method: pl.Series(
                inference.adjusted_p_values(s.to_numpy(), method), dtype=pl.Float64
            ),
            return_dtype=pl.Float64,
        )
        .over("horizon", "sample")
        .alias(name)
        for name, method in (("q_bh", "fdr_bh"), ("q_by", "fdr_by"))
    )

    choose = partial(
        selection.select_window,
        ids=ids,
        ics=ics,
        coverage=coverage,
        scores=scores,
        session_of_score=session_of_cell,
        horizon=primary,
    )
    verdicts, correlations = choose(development)
    position = np.arange(len(m.dates))
    # Training stops far enough before the test window for every label to be known.
    by_fold = [choose(development & (position < fold.train.stop))[0] for fold in windows.folds]

    stability = _stability(m, ids, ics, development)
    h1 = _h1(table, ids, ics, windows, primary)
    return {
        "factors": factors,
        "primary": primary,
        "raw": raw,
        "labels": labels,
        "ics": ics,
        "windows": windows,
        "statistics": table,
        "quantiles": pl.DataFrame(quantiles),
        "decay": pl.DataFrame(decay),
        "rolling": pl.DataFrame(rolling),
        "correlations": pl.DataFrame(
            {
                "factor_a": np.repeat(ids, len(ids)),
                "factor_b": np.tile(ids, len(ids)),
                "rank_correlation": correlations.ravel(),
            }
        ),
        "verdicts": verdicts,
        "fold_verdicts": by_fold,
        "stability": stability,
        "h1": h1,
    }


def _stability(m: MarketPanel, ids: list[str], ics: Matrix, window: Matrix) -> dict[str, float]:
    """Share of calendar years whose mean IC has the sign of the whole-period mean."""
    years = np.array([d.year for d in m.dates])
    out = {}
    for factor, ic in zip(ids, ics, strict=True):
        overall = np.sign(np.nanmean(ic[window]))
        annual = [
            np.nanmean(ic[window & (years == y)])
            for y in np.unique(years[window])
            if np.isfinite(ic[window & (years == y)]).any()
        ]
        out[factor] = float(np.mean(np.sign(annual) == overall))
    return out


def _h1(table: pl.DataFrame, ids: list[str], ics: Matrix, windows: Windows, h: int) -> dict:
    """Apply the protocol's three H1 conditions to the pooled test windows."""
    rows = table.filter(pl.col("sample") == "test_windows", pl.col("horizon") == h)
    by_id = {r["factor_id"]: r for r in rows.iter_rows(named=True)}
    needed = int(np.ceil(H1_FOLD_SHARE * len(windows.folds)))
    out = {}
    for factor, ic in zip(ids, ics, strict=True):
        row = by_id[factor]
        means = [np.nanmean(ic[f.test.start : f.test.stop]) for f in windows.folds]
        agreeing = int(sum(np.sign(means) == np.sign(row["mean_ic"])))
        conditions = (
            abs(row["hac_t"]) > H1_MIN_T,
            row["q_bh"] < H1_FDR,
            agreeing >= needed,
        )
        out[factor] = {
            "folds_agreeing": agreeing,
            "conditions_met": int(sum(conditions)),
            "passes": bool(all(conditions)),
        }
    return out


def registry_records(result: dict) -> dict:
    development = {
        r["factor_id"]: r
        for r in result["statistics"]
        .filter(pl.col("sample") == "development", pl.col("horizon") == result["primary"])
        .iter_rows(named=True)
    }
    records = []
    for f in result["factors"]:
        row = development[f.id]
        records.append(
            {
                "id": f.id,
                "family": f.family,
                "definition": f.definition,
                "lookback_sessions": f.lookback,
                "economic_rationale": f.rationale,
                "expected_sign": f.expected_sign,
                "availability": registry.AVAILABILITY,
                "observed_sign": int(np.sign(row["mean_ic"])),
                "selected": result["verdicts"][f.id].selected,
                "selection_reason": result["verdicts"][f.id].reason,
                "selected_in_fold": [v[f.id].selected for v in result["fold_verdicts"]],
                "annual_sign_stability": round(result["stability"][f.id], 4),
                "h1": result["h1"][f.id],
            }
        )
    return {
        "registry_version": registry.VERSION,
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "return_type": RETURN_TYPE,
        "notation": "O H L C V: adjusted open, high, low, close, volume; r: daily close return; "
        "t: signal session; sd: sample standard deviation",
        "factors": records,
    }


def _long(m: MarketPanel, columns: dict[str, Matrix], closes: pl.DataFrame) -> pl.DataFrame:
    """One row per member and session."""
    i, j = np.nonzero(m.member)
    order = np.lexsort((i, j))
    i, j = i[order], j[order]
    frame = pl.DataFrame(
        {
            "session_date": pl.Series([m.dates[k] for k in j], dtype=pl.Date),
            "security_id": pl.Series([m.security_ids[k] for k in i]),
        }
        | {name: matrix[i, j] for name, matrix in columns.items()}
    )
    return frame.with_columns(pl.col(pl.Float64).fill_nan(None)).join(
        closes, on="session_date", how="left", maintain_order="left"
    )


def write_local(m: MarketPanel, result: dict, out: Path) -> None:
    """Per-security tables. These stay on this machine (AGENTS.md rule 6)."""
    out.mkdir(parents=True, exist_ok=True)
    calendar = sessions(m.dates[0], m.dates[-1])
    closes = calendar.select("session_date", pl.col("session_close").alias("available_at"))
    values = _long(m, result["raw"], closes)
    values.with_columns(pl.col(pl.Float64).cast(pl.Float32)).write_parquet(
        out / "factor_values.parquet", compression="zstd"
    )
    columns = {}
    for h, label in result["labels"].items():
        columns |= {
            f"forward_{h}": label.forward,
            f"excess_{h}": label.excess,
            f"rank_{h}": label.rank,
            f"relevance_{h}": label.relevance.astype(np.int8),
        }
    table = _long(m, columns, closes).with_columns(
        pl.col("^relevance_.*$").replace(-1, None), pl.lit(RETURN_TYPE).alias("return_type")
    )
    for h, label in result["labels"].items():
        table = table.join(_label_times(m, calendar, label, h), on="session_date", how="left")
    table.write_parquet(out / "labels.parquet", compression="zstd")
    pl.DataFrame(
        {"session_date": m.dates} | dict(zip(result["raw"], result["ics"], strict=True))
    ).write_parquet(out / "factor_ic_daily.parquet")


def _label_times(m: MarketPanel, calendar: pl.DataFrame, label: Labels, h: int) -> pl.DataFrame:
    """Entry and exit times: the opens at which the label starts and is fully known."""
    opens = calendar["session_open"]

    def at(positions: Matrix) -> pl.Series:
        return opens.gather([int(p) if p >= 0 else None for p in positions])

    return pl.DataFrame(
        {
            "session_date": m.dates,
            f"label_start_{h}": at(label.start),
            f"label_end_{h}": at(label.end),
        }
    )


def write_public(result: dict, performance: dict, config: ResearchConfig, out: Path) -> None:
    """Aggregates over at least 20 securities, plus the generated report."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("statistics", "correlations", "quantiles", "decay"):
        result[name].write_parquet(out / f"factor_{name}.parquet")
    result["rolling"].write_parquet(out / "factor_rolling_ic.parquet")
    records = registry_records(result)
    records["config_sha256"] = config.fingerprint()
    records["performance"] = performance
    text = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    (out / "factor_registry.json").write_text(text, encoding="utf-8")
    (out / "factor_research_report.md").write_text(
        render(records, result, performance), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-factors", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    parser.add_argument("--publish", type=Path, help="write aggregates and the report here")
    args = parser.parse_args(argv)
    config = load_config(args.config)

    started = time.perf_counter()
    market = load_market(args.data_dir / "store" / config.profile, config)
    result = evaluate(market, config)
    local = args.data_dir / "research" / config.profile
    write_local(market, result, local)
    performance = {
        "run_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "factor_values_mb": round((local / "factor_values.parquet").stat().st_size / 1e6, 1),
        "sessions": len(market.dates),
        "last_session_loaded": str(max(market.dates)),
        "securities": len(market.security_ids),
    }
    write_public(result, performance, config, args.publish or local / "aggregates")
    print(json.dumps(performance))


if __name__ == "__main__":
    main()
