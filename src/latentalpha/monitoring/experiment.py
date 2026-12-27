"""Alpha decay, drift, regimes and simulated monthly checks: ``latentalpha-monitor``.

Factors are studied to the end of 2015 and models to the end of 2014, as in the original
research. Prices from 2016 are not loaded again. After 2014 the monthly checks use only the
daily ICs that the holdout evaluation already published.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from latentalpha.config import (
    MonitoringConfig,
    ResearchConfig,
    load_config,
    load_monitoring_config,
)
from latentalpha.data.calendar import sessions as trading_sessions
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.explainability.experiment import MODELS as TRAINED
from latentalpha.explainability.experiment import compact, dump, sha256
from latentalpha.factors import registry
from latentalpha.factors.labels import forward_labels
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.factors.transforms import masked, percentile_rank
from latentalpha.models.experiment import _git
from latentalpha.monitoring import decay, drift, lifecycle, regimes
from latentalpha.monitoring.report import render
from latentalpha.statistics import evaluation, inference
from latentalpha.statistics.regimes import horizon_test

VERSION = "1.0.0"
SELECTED = "momentum_12_1"
SELECTED_FACTOR = "mom_252_21"
MODELS = (SELECTED, *TRAINED)
NOISE = "random"
SUMMARY_STEP = 21


def daily_ics(value: Matrix, labels: dict) -> dict[int, Matrix]:
    return {h: evaluation.rank_ic(value, forward) for h, forward in labels.items()}


def decay_rows(
    key: dict,
    value: Matrix,
    ics: dict[int, Matrix],
    checks: list[int],
    dates: list,
    window: Matrix,
    config: ResearchConfig,
    settings: MonitoringConfig,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Rolling skill, rolling behaviour of the signal, and one summary per horizon."""
    s, lag = settings.decay, config.labels.execution_lag_days
    short = s.windows[0]
    rolled, behaviour, summaries = [], [], []
    group = evaluation.quantile_groups(value)
    same = {n: decay.autocorrelation(value, n) for n in s.autocorrelation_lags}
    step = config.labels.primary_horizon_days
    traded = evaluation.turnover(group, step)
    quiet = {f"autocorrelation_{n}": decay.rolling(v, short)[0] for n, v in same.items()} | {
        "turnover": decay.rolling(traded, short)[0]
    }
    for t in checks:
        row = {k: float(v[t]) for k, v in quiet.items()}
        if any(np.isfinite(v) for v in row.values()):
            behaviour.append(key | {"session_date": dates[t]} | row)
    equal = horizon_test({h: ic[window] for h, ic in ics.items()}) if len(ics) > 1 else {"p": None}
    for horizon, ic in ics.items():
        seen = decay.known(ic, horizon, lag)
        parts = {n: decay.rolling(seen, n) for n in s.windows}
        for t in checks:
            if np.isfinite(parts[short][0][t]):
                rolled.append(
                    key
                    | {"horizon": horizon, "session_date": dates[t]}
                    | {
                        f"{label}_{n}": float(parts[n][k][t])
                        for n in s.windows
                        for k, label in enumerate(("ic", "ir"))
                    }
                )
        inside = np.where(window, ic, np.nan)
        fit = inference.hac_mean(ic[window], horizon)
        summaries.append(
            key
            | {"horizon": horizon, "mean_ic": fit["mean"], "hac_t": fit["t"]}
            | {f"trend_{k}": v for k, v in decay.trend(inside, horizon).items()}
            | {
                f"sign_changes_{n}": f"{a} of {b}"
                for n in s.windows
                for a, b in [decay.sign_changes(inside, n)]
            }
            | {f"autocorrelation_{n}": float(np.nanmean(v[window])) for n, v in same.items()}
            | {"turnover": float(np.nanmean(traded[window])), "equal_horizons_p": equal["p"]}
        )
    return rolled, behaviour, summaries


def adjust(rows: list[dict], names: tuple[str, ...]) -> None:
    """False-discovery adjustment within each horizon, over every factor."""
    for horizon in {r["horizon"] for r in rows}:
        group = [r for r in rows if r["horizon"] == horizon]
        for name in names:
            p = np.array([np.nan if r[name] is None else r[name] for r in group], dtype=float)
            q = inference.adjusted_p_values(p, "fdr_bh")
            for row, value in zip(group, q, strict=True):
                row[name.replace("_p", "_q")] = float(value) if np.isfinite(value) else None


def drift_rows(
    factor: str,
    value: Matrix,
    member: Matrix,
    dates: list,
    folds: list[dict],
    settings: MonitoringConfig,
) -> list[dict]:
    """Monthly comparison with the training window that was in force."""
    d, rows = settings.drift, []
    ranks = percentile_rank(value)

    def cells(matrix: Matrix, a: int, b: int) -> Matrix:
        return matrix[:, a:b][member[:, a:b]]

    for fold in folds:
        first, last = dates.index(fold["train"][0]), dates.index(fold["train"][1])
        base = drift.reference(cells(value, first, last + 1), d)
        ranked = drift.reference(cells(ranks, first, last + 1), d)
        blocks = [
            drift.compare(base, cells(value, a, a + d.window_days), d)
            for a in range(first, last - d.window_days + 2, d.window_days)
        ]
        usual = drift.usual(blocks, d.calibration_quantile)
        inside = [t for t in lifecycle.month_ends(dates) if dates[t].year == fold["year"]]
        for t in inside:
            # The window never reaches back into the training sessions.
            start = max(last + 1, t - d.window_days + 1)
            if t - start + 1 < d.min_sessions:
                continue
            row = drift.compare(base, cells(value, start, t + 1), d) | usual
            rows.append(
                {"feature": factor, "year": fold["year"], "session_date": dates[t]}
                | {"sessions": t - start + 1}
                | row
                | {
                    "psi_of_ranks": drift.compare(ranked, cells(ranks, start, t + 1), d)["psi"],
                    "warning": drift.warning(row, d),
                }
            )
    return rows


def factor_study(
    m: MarketPanel, folds: list[dict], config: ResearchConfig, settings: MonitoringConfig
) -> dict:
    factors = registry.factors_for(config.factors.initial_count)
    lag, primary = config.labels.execution_lag_days, config.labels.primary_horizon_days
    labels = {h: forward_labels(m, h, entry_lag=lag).forward for h in config.labels.horizons_days}
    active = np.nonzero(m.member.any(axis=0))[0]
    position = np.arange(len(m.dates))
    # The sessions of the factor study: every label is known.
    window = m.member.any(axis=0) & (position < len(m.dates) - config.labels.max_label_span_days)
    checks = lifecycle.month_ends(m.dates, int(active[0]))
    regime = regimes.classify(m.market_close, settings.regimes)
    session_of_cell, security_of_cell = np.nonzero(m.member.T)
    scores = np.full((len(factors), len(session_of_cell)), np.nan, dtype=np.float32)

    def study(i: int, factor: registry.Factor) -> dict:
        value = masked(factor.compute(m), m.member)
        scores[i] = percentile_rank(value)[security_of_cell, session_of_cell]
        ics = daily_ics(value, labels)
        key = {"name": factor.id, "family": factor.family}
        rolled, behaviour, summaries = decay_rows(
            key, value, ics, checks, m.dates, window, config, settings
        )
        for row in summaries:
            row["expected_sign"] = factor.expected_sign
        width = settings.drift.window_days
        shape = [
            {"feature": factor.id, "session_date": m.dates[t]}
            | drift.summary(value[:, t - width + 1 : t + 1][m.member[:, t - width + 1 : t + 1]])
            for t in range(active[0] + width - 1, len(m.dates), SUMMARY_STEP)
        ]
        found = regimes.performance(
            np.where(window, ics[primary], np.nan), regime["regime"], primary
        )
        return {
            "rolling": rolled,
            "behaviour": behaviour,
            "summary": summaries,
            "drift": drift_rows(factor.id, value, m.member, m.dates, folds, settings),
            "shape": shape,
            "regimes": key | found,
            "ic": np.where(window, ics[primary], np.nan),
        }

    with ThreadPoolExecutor(config.compute.threads) as pool:
        parts = list(pool.map(study, range(len(factors)), factors))
    out = {k: [r for p in parts for r in p[k]] for k in ("rolling", "behaviour", "summary")}
    out |= {k: [r for p in parts for r in p[k]] for k in ("drift", "shape")}
    out["regimes"] = [p["regimes"] for p in parts]
    adjust(out["summary"], ("trend_p", "equal_horizons_p"))
    q = inference.adjusted_p_values(
        np.array([np.nan if r["equal_p"] is None else r["equal_p"] for r in out["regimes"]]),
        "fdr_bh",
    )
    for row, value in zip(out["regimes"], q, strict=True):
        row["equal_q"] = float(value) if np.isfinite(value) else None

    check = regimes.placebo(
        np.array([p["ic"] for p in parts])[:, window], regime["regime"][window], primary
    )
    for row, value in zip(out["regimes"], check.pop("factor_p"), strict=True):
        row["placebo_p"] = float(value)
    out["regime_check"] = check

    names = [f.id for f in factors]
    changes = decay.correlation_changes(
        scores,
        session_of_cell,
        settings.decay.correlation_days,
        settings.decay.correlation_change,
        int(active[0]),
        len(m.dates) - 1,
    )
    out["correlations"] = [
        {
            "first_session": m.dates[r["start"]],
            "last_session": m.dates[r["end"]],
            "mean_abs_change": r["mean_abs_change"],
            "share_above_threshold": r["share_above_threshold"],
            "factor_a": names[r["pair"][0]],
            "factor_b": names[r["pair"][1]],
            "pair_before": r["pair_before"],
            "pair_now": r["pair_now"],
        }
        for r in changes
    ]
    coverage = (m.member & np.isfinite(m.close)).sum(axis=0) / np.maximum(m.member.sum(axis=0), 1)
    return out | {"regime": regime, "coverage": coverage}


def model_study(
    m: MarketPanel,
    saved: pl.DataFrame,
    regime: Matrix,
    config: ResearchConfig,
    settings: MonitoringConfig,
) -> dict:
    """The same questions for the stored out-of-fold scores."""
    lag, primary = config.labels.execution_lag_days, config.labels.primary_horizon_days
    allowed = np.array([d < config.models.holdout_start for d in m.dates])
    labels = {}
    for h in config.labels.horizons_days:
        label = forward_labels(m, h, entry_lag=lag)
        # A label that ends in 2015 belongs to the models' holdout.
        ends = np.array([e >= 0 and allowed[e] for e in label.end])
        labels[h] = np.where(ends, label.forward, np.nan)
    row = {s: i for i, s in enumerate(m.security_ids)}
    column = {d: t for t, d in enumerate(m.dates)}
    i = np.array([row[s] for s in saved["security_id"]])
    t = np.array([column[d] for d in saved["session_date"]])
    scored = np.zeros(len(m.dates), dtype=bool)
    scored[t] = True
    checks = [k for k in lifecycle.month_ends(m.dates) if t.min() <= k and allowed[k]]
    out: dict = {"rolling": [], "behaviour": [], "summary": [], "regimes": [], "mean_ic": {}}
    for name in (*MODELS, NOISE):
        value = np.full(m.close.shape, np.nan)
        value[i, t] = saved[name].to_numpy()
        ics = daily_ics(value, labels)
        key = {"name": name, "family": "model"}
        parts = decay_rows(key, value, ics, checks, m.dates, scored, config, settings)
        for target, rows in zip(("rolling", "behaviour", "summary"), parts, strict=True):
            out[target] += rows
        out["regimes"].append(key | regimes.performance(ics[primary], regime, primary))
        out["mean_ic"][name] = float(np.nan_to_num(ics[primary][scored]).mean())
    return out


def timeline(
    ics: pl.DataFrame,
    drifted: pl.DataFrame,
    features: dict[tuple[str, int], list[str]],
    coverage: dict[date, float],
    config: ResearchConfig,
    settings: MonitoringConfig,
) -> pl.DataFrame:
    """Replay the monthly checks. Each uses only what was known at that month's end."""
    first, last = ics["session_date"].min(), config.data.end
    dates = trading_sessions(first, last)["session_date"].to_list()
    column = {d: t for t, d in enumerate(dates)}
    rules, (short, long) = settings.lifecycle, settings.decay.windows
    checks = lifecycle.month_ends(dates)
    rows = []
    for name in MODELS:
        own = ics.filter(pl.col("model") == name)
        series = np.full(len(dates), np.nan)
        series[[column[d] for d in own["session_date"]]] = own["ic"].to_numpy()
        seen = decay.known(
            series, config.labels.primary_horizon_days, config.labels.execution_lag_days
        )
        fast, slow = decay.rolling(seen, short)[0][checks], decay.rolling(seen, long)[0][checks]
        poor = np.nan_to_num(fast, nan=1.0) < 0
        poor &= np.nan_to_num(slow, nan=1.0) < 0
        deteriorated = lifecycle.sustained(poor, rules.deterioration_checks)

        share = np.full(len(checks), np.nan)
        for k, t in enumerate(checks):
            inputs = features.get((name, dates[t].year))
            if inputs:
                now = drifted.filter(
                    pl.col("session_date") == dates[t], pl.col("feature").is_in(inputs)
                )
                share[k] = now["warning"].mean() if now.height else np.nan
        shifted = np.nan_to_num(share) >= settings.drift.feature_share
        lasting = lifecycle.sustained(shifted, rules.drift_checks)
        for k, t in enumerate(checks):
            day = dates[t]
            following = series[t + 1 : t + 1 + SUMMARY_STEP]
            fresh = lifecycle.freshness(day, day, coverage[day], rules) if day in coverage else None
            reasons = lifecycle.retraining(deteriorated[k], lasting[k], day.month == 12)
            rows.append(
                {
                    "model": name,
                    "session_date": day,
                    "period": "2011-2014" if day.year < 2015 else str(day.year),
                    "price_coverage": coverage.get(day),
                    "freshness_warning": None if fresh is None else fresh["warning"],
                    f"ic_{short}": float(fast[k]),
                    f"ic_{long}": float(slow[k]),
                    "deterioration_warning": bool(deteriorated[k]),
                    "drifted_share": float(share[k]),
                    "drift_warning": None if np.isnan(share[k]) else bool(lasting[k]),
                    "retraining_reasons": ", ".join(reasons),
                    "next_month_ic": float(np.nanmean(following))
                    if np.isfinite(following).any()
                    else np.nan,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col(pl.Float64).fill_nan(None)
    )


def published_ics(root: Path) -> pl.DataFrame:
    """Daily IC of each model from 2011 to 2017, from results that are already public."""
    early = pl.read_parquet(root / "models/model_daily.parquet").select(
        "session_date", "model", pl.col("ic").cast(pl.Float64)
    )
    late = pl.read_parquet(root / "holdout/holdout_daily_ic.parquet").select(
        "session_date", "model", pl.col("ic").cast(pl.Float64)
    )
    wanted = pl.col("model").is_in(MODELS)
    return pl.concat([early.filter(wanted), late.filter(wanted)]).sort("model", "session_date")


def promotion_cases(
    ics: pl.DataFrame, config: ResearchConfig, settings: MonitoringConfig
) -> list[dict]:
    """The promotion rule applied to the evidence that exists. No data are unused."""
    wide = ics.filter(pl.col("session_date") >= config.validation.holdout_start).pivot(
        on="model", index="session_date", values="ic"
    )
    return [
        {"challenger": name, "selected_model": SELECTED}
        | lifecycle.promotion(
            wide[name].to_numpy(),
            wide[SELECTED].to_numpy(),
            horizon=config.labels.primary_horizon_days,
            unused_data=False,
            tests_passed=True,
            owner_approved=False,
            config=settings.lifecycle,
            seed=config.seed,
        )
        for name in TRAINED
    ]


def model_metadata(trained: dict, holdout: dict, explained: dict) -> list[dict]:
    """Identity, lineage, status and limits of every monitored model."""
    verdict = holdout["periods"]["2016_2017"]["strategy"]["verdict"]
    cards = [
        {
            "model": SELECTED,
            "kind": "single factor",
            "status": "selected and frozen",
            "holdout": verdict,
            "definition": next(f for f in registry.REGISTRY if f.id == SELECTED_FACTOR).definition,
            "explanation": "The score is the stock's own 12-1 month return. Nothing is learned.",
            "versions": [],
        }
    ]
    for name in TRAINED:
        cards.append(
            {
                "model": name,
                "kind": next(m["kind"] for m in trained["models"] if m["model"] == name),
                "status": "rejected: did not beat the selected model",
                "holdout": "mean IC "
                f"{holdout['periods']['2016_2017']['models'][name]['mean_ic']:.4f}",
                "versions": [
                    {
                        "id": f"{name}-{m['validation_window'][0][:4]}",
                        "train_window": m["train_window"],
                        "scored_window": m["validation_window"],
                        "parameters": m["params"],
                        "trees": m["trees"],
                        "inputs": m["features_in_order"],
                        "model_file_sha256": explained["model_files_sha256"].get(
                            f"{name}_{m['validation_window'][0][:4]}"
                        ),
                    }
                    for m in trained["models"]
                    if m["model"] == name
                ],
            }
        )
    for card in cards:
        card |= {
            "intended_use": "Research on this data set only. Not for trading.",
            "limits": "Only companies that survived to 2017. No reliable advantage was found.",
        }
    return cards


def clean(value):
    """NaN becomes null, so that JSON readers and the dashboard agree on missing values."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_ | np.integer):
        return value.item()
    return value


def table(rows: list[dict]) -> pl.DataFrame:
    return compact(rows).with_columns(pl.col(pl.Float32).fill_nan(None))


def regime_rows(rows: list[dict]) -> list[dict]:
    return [
        {"name": r["name"], "family": r["family"], "regime": n}
        | found
        | {"equal_p": r["equal_p"], "equal_q": r.get("equal_q")}
        | {"placebo_p": r.get("placebo_p")}
        for r in rows
        for n, found in r["regimes"].items()
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-monitor", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--public", type=Path, default=Path("artifacts/public"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    config = load_config("configs/research.yaml")
    settings = load_monitoring_config("configs/monitoring.yaml")
    public, out = args.public, args.public / "monitoring"

    def read(name: str) -> dict:
        return json.loads((public / name).read_text(encoding="utf-8"))

    trained, holdout = read("models/experiment.json"), read("holdout/holdout_results.json")
    explained = read("explainability/explainability.json")
    commit, dirty = (
        _git("rev-parse", "HEAD"),
        bool(_git("status", "--porcelain", "--", "src", "configs")),
    )
    saved = pl.read_parquet(
        args.data_dir / "research" / config.profile / "oof_predictions.parquet",
        columns=["session_date", "security_id", *MODELS, NOISE],
    )
    records = [r for r in trained["models"] if r["model"] in TRAINED]
    folds = [
        {
            "year": int(r["validation_window"][0][:4]),
            "train": [date.fromisoformat(d) for d in r["train_window"]],
        }
        for r in records
        if r["model"] == TRAINED[0]
    ]
    inputs = {
        (r["model"], int(r["validation_window"][0][:4])): r["features_in_order"] for r in records
    }
    inputs |= {(SELECTED, f["year"]): [SELECTED_FACTOR] for f in folds}

    m = load_market(args.data_dir / "store" / config.profile, config)
    factors = factor_study(m, folds, config, settings)
    models = model_study(m, saved, factors["regime"]["regime"], config, settings)
    ics = published_ics(public)
    shifts = table(factors["drift"])
    simulated = timeline(
        ics,
        shifts,
        inputs,
        {
            d: float(c)
            for d, c in zip(m.dates, factors["coverage"], strict=True)
            if d.year >= folds[0]["year"]
        },
        config,
        settings,
    )

    # Tie the results to what earlier stages published.
    before = pl.read_parquet(public / "factors/factor_statistics.parquet").filter(
        pl.col("sample") == "development"
    )
    earlier = {(r["factor_id"], r["horizon"]): r["mean_ic"] for r in before.iter_rows(named=True)}
    metrics = pl.read_parquet(public / "models/model_metrics.parquet")
    earlier_models = dict(metrics.select("model", "mean_ic").iter_rows())
    # np.max keeps NaN, and NaN fails the comparison below.
    gaps = {
        "factor_mean_ic": float(
            np.max(
                [abs(r["mean_ic"] - earlier[r["name"], r["horizon"]]) for r in factors["summary"]]
            )
        ),
        "model_mean_ic": float(
            np.max([abs(v - earlier_models[n]) for n, v in models["mean_ic"].items()])
        ),
    }
    if not all(g <= 1e-9 for g in gaps.values()):
        parser.error(f"results differ from the published ones: {gaps}")

    noise = ics.filter(
        pl.col("model") == SELECTED, pl.col("session_date") < config.models.holdout_start
    )["ic"].to_numpy()
    link = []
    for (name,), group in simulated.group_by("model", maintain_order=True):
        both = group.drop_nulls(["drifted_share", "next_month_ic"])
        x, y = both["drifted_share"].to_numpy(), both["next_month_ic"].to_numpy()
        varied = len(x) > 2 and np.ptp(x) > 0
        link.append(
            {
                "model": name,
                "months": len(x),
                "rank_correlation": float(spearmanr(x, y)[0]) if varied else None,
            }
        )

    out.mkdir(parents=True, exist_ok=True)
    regime = factors["regime"]
    frames = {
        "rolling_ic": table(factors["rolling"] + models["rolling"]),
        "signal_behaviour": table(factors["behaviour"] + models["behaviour"]),
        "decay_summary": table(factors["summary"] + models["summary"]),
        "correlation_changes": table(factors["correlations"]),
        "feature_drift": shifts,
        "feature_distributions": table(factors["shape"]),
        # Trailing returns are left out: with them the benchmark's prices could be rebuilt.
        "market_regimes": pl.DataFrame(
            {"session_date": m.dates, "regime": regime["regime"].astype(str)}
            | {"volatility_percentile": np.round(regime["volatility_percentile"], 2)}
        ).with_columns(pl.col("volatility_percentile").fill_nan(None).cast(pl.Float32)),
        "regime_performance": table(regime_rows(factors["regimes"] + models["regimes"])),
        "monthly_checks": simulated.with_columns(pl.col(pl.Float64).cast(pl.Float32)),
    }
    for name, frame in frames.items():
        frame.write_parquet(out / f"{name}.parquet", compression="zstd")
    dump(out / "model_metadata.json", clean(model_metadata(trained, holdout, explained)))
    record = {
        "version": VERSION,
        "mode": "historical simulation on a frozen data set; nothing here is live monitoring",
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "registry_version": registry.VERSION,
        "research_config_sha256": config.fingerprint(),
        "monitoring_config_sha256": settings.fingerprint(),
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "settings": settings.model_dump(exclude={"explainability"}),
        "selected_model": SELECTED,
        "data_end": str(config.data.end),
        "factor_data_end": str(m.dates[-1]),
        "model_data_end": str(max(saved["session_date"])),
        "gaps_to_published_results": gaps,
        "alarm_rates": lifecycle.alarm_rates(
            noise,
            settings.decay.windows,
            settings.lifecycle.deterioration_checks,
            seed=config.seed,
        ),
        "promotion": promotion_cases(ics, config, settings),
        "drift_and_next_month_ic": link,
        "regime_test_check": factors["regime_check"],
        "regime_sessions": {
            n: {
                "sessions": int((regime["regime"] == n).sum()),
                "episodes": regimes.episodes(regime["regime"], n),
            }
            for n in (*regimes.NAMES, regimes.UNKNOWN)
        },
        "run": {
            "run_seconds": round(time.perf_counter() - started, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        },
    }
    record = clean(record)
    dump(out / "monitoring.json", record)
    (out / "monitoring_report.md").write_text(render(record, frames), encoding="utf-8")
    files = [
        p
        for folder in ("explainability", "monitoring")
        for p in sorted((public / folder).iterdir())
        if p.name != "monitoring_manifest.json"
    ]
    dump(
        out / "monitoring_manifest.json",
        {
            "monitoring_version": VERSION,
            "explainability_version": explained["version"],
            "git_commit": commit,
            "uncommitted_changes": dirty,
            "monitoring_config_sha256": settings.fingerprint(),
            "files": {
                str(p.relative_to(public)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in files
            },
        },
    )
    print(json.dumps(record["run"] | gaps))


if __name__ == "__main__":
    main()
