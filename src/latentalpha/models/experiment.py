"""Compare baselines, linear models and LightGBM: ``latentalpha-models``.

The design was fixed in docs/RESEARCH_PROTOCOL.md before the first model was fitted.
Prices from the holdout, which here starts in 2015, are never loaded.
"""

from __future__ import annotations

import argparse
import itertools
import json
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import polars as pl

from latentalpha.config import ResearchConfig, load_config
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.factors import registry
from latentalpha.factors.panel import Matrix
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.models import metrics, tuning
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.estimators import Fitted, Spec, fit, starting_parameters
from latentalpha.models.report import render
from latentalpha.statistics import evaluation, inference
from latentalpha.validation.splits import YearFold

SPLIT_VERSION = "1.0.0"
RANDOM_SEEDS = 20
SIMPLE_MODELS = ("momentum_20", "momentum_12_1", "equal_weight", "ridge", "elastic_net")
TUNED_LIGHTGBM = ("lgbm_regressor_tuned", "lgbm_ranker_tuned")
H2_BASELINES = ("ridge", "elastic_net", "momentum_12_1")
H2_LEVEL = 0.975  # two LightGBM models are tested, so 5% is shared between them
PRIMARY_FEATURES = "selected"
# The protocol compares every family. A single family is for exploratory runs only.
FAMILIES = {
    "all": ("ridge", "elastic_net", "lgbm_regressor", "lgbm_ranker"),
    "linear": ("ridge", "elastic_net"),
    "lightgbm": ("lgbm_regressor", "lgbm_ranker"),
}


@dataclass
class Run:
    """Out-of-fold scores of one model, with what was needed to make them."""

    name: str
    scores: Matrix
    train_seconds: float = 0.0
    predict_seconds: float = 0.0
    fitted: list[Fitted] = field(default_factory=list)
    features: list[list[str]] = field(default_factory=list)


def windows(data: Dataset, config: ResearchConfig) -> tuple[list[YearFold], list[YearFold]]:
    """Tuning folds and validation folds."""
    embargo = config.validation.embargo_days
    folds = data.folds(config.models.validation_years, embargo)
    inner = data.folds(config.models.tuning_years, embargo)
    if inner[-1].validation[-1] >= folds[0].validation[0]:
        raise ValueError("tuning years reach into the validation years")
    # The last tuning labels must be complete before the first validation year.
    inner[-1] = replace(inner[-1], validation=np.intersect1d(inner[-1].validation, folds[0].train))
    return inner, folds


def split_manifest(data: Dataset, config: ResearchConfig) -> dict:
    inner, folds = windows(data, config)

    def describe(fold: YearFold) -> dict:
        return {
            "year": fold.year,
            "train_first_decision": str(data.dates[fold.train[0]]),
            "train_last_decision": str(data.dates[fold.train[-1]]),
            "train_last_label_end": str(data.label_end[fold.train[-1]]),
            "validation_first_decision": str(data.dates[fold.validation[0]]),
            "validation_last_decision": str(data.dates[fold.validation[-1]]),
            "validation_last_label_end": str(data.label_end[fold.validation[-1]]),
            "purged_sessions": fold.purged,
            "embargoed_sessions": fold.embargoed,
            "train_rows": len(data.rows(fold.train)),
            "validation_rows": len(data.rows(fold.validation)),
        }

    return {
        "split_version": SPLIT_VERSION,
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "config_sha256": config.fingerprint(),
        "horizon_sessions": config.labels.primary_horizon_days,
        "tuning_folds": [describe(f) for f in inner],
        "validation_folds": [describe(f) for f in folds],
        "last_session_loaded": str(data.dates[-1]),
        "holdout": {
            "first_session": str(config.models.holdout_start),
            "last_session": str(config.data.end),
            "untouched_from": str(config.validation.holdout_start),
            "note": "Factor statistics in Stage 03 used decisions up to December 2015. "
            "Report 2015 separately; only later sessions are strictly untouched.",
        },
    }


def feature_sets(data: Dataset, train: Matrix) -> dict[str, Matrix]:
    """Column positions per feature set, using only training sessions to choose."""
    verdicts = data.select(train)
    family = np.array(data.families)
    chosen = {
        "selected": [verdicts[f].selected for f in data.features],
        "approved": [verdicts[f].approved for f in data.features],
        "all_families": [True] * len(data.features),
    } | {f"family_{name}": family == name for name in dict.fromkeys(data.families)}
    sets = {name: np.nonzero(mask)[0] for name, mask in chosen.items()}
    # With no survivor there would be nothing to fit. Use every factor instead.
    return {name: s if len(s) else sets["all_families"] for name, s in sets.items()}


def _baselines(data: Dataset, folds: list[YearFold], sets: list, seed: int) -> list[Run]:
    n = len(data.session)

    def single(name: str, factor: str) -> Run:
        return Run(name, np.nan_to_num(data.x[:, data.features.index(factor)].astype(float)))

    equal = np.full(n, np.nan)
    for fold, chosen in zip(folds, sets, strict=True):
        columns, rows = chosen[PRIMARY_FEATURES], data.rows(fold.validation)
        signs = np.sign(np.nanmean(data.ics[np.ix_(columns, fold.train)], axis=1))
        equal[rows] = np.nan_to_num(data.x[np.ix_(rows, columns)].astype(float)) @ signs
    return [
        Run("random", np.random.default_rng(seed).random(n)),
        single("momentum_20", "mom_20"),
        single("momentum_12_1", "mom_252_21"),
        Run("equal_weight", equal),
    ]


def walk_forward(
    name: str,
    spec: Spec,
    data: Dataset,
    folds: list[YearFold],
    columns: list[Matrix],
    config: ResearchConfig,
) -> Run:
    run = Run(name, np.full(len(data.session), np.nan))
    for fold, chosen in zip(folds, columns, strict=True):
        start = time.perf_counter()
        model = fit(
            spec,
            data,
            fold.train,
            chosen,
            seed=config.seed,
            threads=config.models.lightgbm.threads,
        )
        trained = time.perf_counter()
        rows = data.rows(fold.validation)
        run.scores[rows] = model.predict(data, rows)
        run.predict_seconds += time.perf_counter() - trained
        run.train_seconds += trained - start
        run.fitted.append(model)
        run.features.append([data.features[c] for c in chosen])
    return run


def daily(data: Dataset, sessions: Matrix, scores: Matrix) -> dict[str, Matrix]:
    """Per-session results on identical rows for every model."""
    rows = data.rows(sessions)
    score = data.to_matrix(rows, scores[rows])[:, sessions]
    forward, relevance = data.label.forward[:, sessions], data.label.relevance[:, sessions]
    group = evaluation.quantile_groups(score, 10)
    deciles = evaluation.quantile_returns(group, forward, 10)
    held = np.where((group == 10) & (relevance >= 0), relevance, -1)
    size = (held >= 0).sum(axis=0)
    return {
        # A constant score has no rank correlation; it counts as zero skill.
        "ic": np.nan_to_num(evaluation.rank_ic(score, forward)),
        "ndcg_10": metrics.ndcg(score, relevance, 10),
        "ndcg_20": metrics.ndcg(score, relevance, 20),
        "decile_spread": deciles[9] - deciles[0],
        "top_decile_best_fifth": (held == 4).sum(axis=0) / size,
        "top_decile_worst_fifth": (held == 0).sum(axis=0) / size,
    }


def feature_stability(run: Run, features: list[str]) -> float | None:
    """Mean rank correlation of feature importance between pairs of folds."""
    if len(run.fitted) < 2 or run.fitted[0].importance() is None:
        return None
    table = np.zeros((len(run.fitted), len(features)))
    for i, model in enumerate(run.fitted):
        table[i, model.columns] = model.importance()
    table = table[:, table.any(axis=0)]
    if table.shape[1] < 3:
        return None
    ranks = np.argsort(np.argsort(table, axis=1), axis=1)
    pairs = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(ranks, 2)]
    return float(np.mean(pairs))


def summarise(
    run: Run, data: Dataset, folds: list[YearFold], config: ResearchConfig
) -> tuple[dict, dict[str, Matrix]]:
    horizon = config.labels.primary_horizon_days
    sessions = np.concatenate([f.validation for f in folds])
    result = daily(data, sessions, run.scores)
    ic = result["ic"]
    fit_ic, spread = (
        inference.hac_mean(ic, horizon),
        inference.hac_mean(result["decile_spread"], horizon),
    )
    low, high = inference.block_bootstrap_ci(ic, horizon, seed=config.seed)
    year = np.concatenate([[f.year] * len(f.validation) for f in folds])
    by_fold = {str(y): float(ic[year == y].mean()) for y in np.unique(year)}
    means = np.array(list(by_fold.values()))
    row = {
        "model": run.name,
        "sessions": len(ic),
        "mean_ic": float(ic.mean()),
        "ic_ir": float(ic.mean() / ic.std(ddof=1)) if ic.std() else 0.0,
        "hac_t": fit_ic["t"],
        "ci_low": low,
        "ci_high": high,
        "worst_fold_ic": float(means.min()),
        "penalised_ic": float(means.mean() - config.models.stability_penalty * means.std(ddof=1)),
        "ndcg_10": float(np.nanmean(result["ndcg_10"])),
        "ndcg_20": float(np.nanmean(result["ndcg_20"])),
        "decile_spread": spread["mean"],
        "decile_spread_t": spread["t"],
        "top_decile_best_fifth": float(np.nanmean(result["top_decile_best_fifth"])),
        "top_decile_worst_fifth": float(np.nanmean(result["top_decile_worst_fifth"])),
        "mae": None,
        "rmse": None,
        "r2_vs_middle_rank": None,
        "train_seconds": run.train_seconds,
        "predict_seconds": run.predict_seconds,
        "feature_stability": feature_stability(run, data.features),
    }
    # LambdaRank scores have no units, so error metrics would be meaningless.
    if run.fitted and run.fitted[0].spec.kind != "lgbm_ranker":
        rows = data.rows(sessions)
        errors = metrics.regression_errors(run.scores[rows], data.y[rows])
        row |= {k: errors[k] for k in ("mae", "rmse", "r2_vs_middle_rank")}
    return row | {f"ic_{y}": v for y, v in by_fold.items()}, result


def compare(a: Matrix, b: Matrix, horizon: int, seed: int, level: float) -> dict:
    """Paired moving-block bootstrap of the daily IC difference a - b."""
    low, high = inference.block_bootstrap_ci(a - b, horizon, seed=seed, level=level)
    return {
        "difference": float((a - b).mean()),
        "ci_low": low,
        "ci_high": high,
        "level": level,
        "hac_t": inference.hac_mean(a - b, horizon)["t"],
    }


def decide(table: list[dict], comparisons: list[dict]) -> dict:
    """The protocol's H2 test and candidate rule.

    H2 compares LightGBM with linear models, so it is undecided unless both were trained.
    """
    by_name = {r["model"]: r for r in table}
    simple = max(
        (name for name in SIMPLE_MODELS if name in by_name),
        key=lambda name: by_name[name]["penalised_ic"],
    )
    if any(name not in by_name for name in (*SIMPLE_MODELS, *TUNED_LIGHTGBM)):
        return {
            "h2_supported": None,
            "h2_by_model": {},
            "best_simple_model": simple,
            "candidate": simple,
            "candidate_interval_above_zero": by_name[simple]["ci_low"] > 0,
        }
    wins = {
        model: all(
            c["ci_low"] > 0 for c in comparisons if c["purpose"] == "h2" and c["model"] == model
        )
        for model in TUNED_LIGHTGBM
    }
    winners = [m for m in TUNED_LIGHTGBM if wins[m]]
    candidate = max(winners, key=lambda n: by_name[n]["penalised_ic"]) if winners else simple
    return {
        "h2_supported": bool(winners),
        "h2_by_model": wins,
        "best_simple_model": simple,
        "candidate": candidate,
        "candidate_interval_above_zero": by_name[candidate]["ci_low"] > 0,
    }


def run_experiment(data: Dataset, config: ResearchConfig, family: str = "all") -> dict:
    names = FAMILIES[family]
    settings, horizon = config.models, config.labels.primary_horizon_days
    threads = settings.lightgbm.threads
    inner, folds = windows(data, config)
    sets = [feature_sets(data, f.train) for f in folds]
    inner_columns = [feature_sets(data, f.train)[PRIMARY_FEATURES] for f in inner]
    starting = starting_parameters(settings.lightgbm)

    def tune(family: str) -> tuning.Search:
        return tuning.search(
            family,
            data,
            inner,
            inner_columns,
            trials=settings.optuna_trials,
            penalty=settings.stability_penalty,
            seed=config.seed,
            threads=threads,
            starting=starting,
            early_stopping_days=settings.early_stopping_days,
        )

    # Two workers with two LightGBM threads each stay within the four-thread budget.
    workers = max(config.compute.threads // threads, 1)
    with ThreadPoolExecutor(workers) as pool:
        searches = dict(zip(names, pool.map(tune, names), strict=True))

    stop = settings.early_stopping_days
    first = {
        kind: Spec(kind, starting if kind.startswith("lgbm") else searches[kind].best["params"])
        for kind in names
    }
    boosted = [kind for kind in names if kind.startswith("lgbm")]
    jobs = [(kind, spec, PRIMARY_FEATURES) for kind, spec in first.items()]
    for kind in boosted:
        tuned = Spec(kind, searches[kind].best["params"], early_stopping_days=stop)
        jobs.append((f"{kind}_tuned", tuned, PRIMARY_FEATURES))
    main_models = len(jobs)
    for label, spec in first.items():
        if label not in ("ridge", "lgbm_regressor"):
            continue
        for name in sets[0]:
            if name != PRIMARY_FEATURES:
                jobs.append((f"{label}|{name}", spec, name))
        jobs.append((f"{label}|pca", replace(spec, pca=True), "approved"))

    def execute(job: tuple[str, Spec, str]) -> Run:
        name, spec, columns = job
        return walk_forward(name, spec, data, folds, [s[columns] for s in sets], config)

    # Timed runs go first and alone, so that their durations are comparable.
    trained = [execute(job) for job in jobs[:main_models]]
    with ThreadPoolExecutor(workers) as pool:
        trained += pool.map(execute, jobs[main_models:])

    runs = _baselines(data, folds, sets, config.seed) + trained
    table, series = [], {}
    for run in runs:
        row, series[run.name] = summarise(run, data, folds, config)
        table.append(row)

    comparisons = []

    def add(purpose: str, a: str, b: str, level: float) -> None:
        comparisons.append(
            {"purpose": purpose, "model": a, "baseline": b}
            | compare(series[a]["ic"], series[b]["ic"], horizon, config.seed, level)
        )

    for model, baseline in itertools.product(TUNED_LIGHTGBM, H2_BASELINES):
        if model in series and baseline in series:
            add("h2", model, baseline, H2_LEVEL)
    for run in runs:
        if run.name != "random" and "|" not in run.name:
            add("against_random", run.name, "random", 0.95)
        elif "|" in run.name:
            add("ablation", run.name, run.name.split("|")[0], 0.95)
    for kind in boosted:
        add("tuning", f"{kind}_tuned", kind, 0.95)

    sessions = np.concatenate([f.validation for f in folds])
    luck = []
    for seed in range(RANDOM_SEEDS):
        noise = np.random.default_rng(config.seed + seed).random(len(data.session))
        luck.append(float(daily(data, sessions, noise)["ic"].mean()))
    rows = data.rows(sessions)
    return {
        "family": family,
        "folds": folds,
        "sets": sets,
        "searches": searches,
        "runs": runs,
        "metrics": table,
        "comparisons": comparisons,
        "decision": decide(table, comparisons),
        "daily": series,
        "sessions": sessions,
        "random_ic_range": [min(luck), max(luck)],
        "reference": metrics.regression_errors(np.zeros(len(rows)), data.y[rows]),
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    ).stdout.strip()


def model_records(data: Dataset, result: dict, config: ResearchConfig) -> list[dict]:
    """Everything needed to identify and rebuild each trained model."""
    metric = {r["model"]: r for r in result["metrics"]}
    records = []
    for run in result["runs"]:
        for fold, model, features in zip(result["folds"], run.fitted, run.features, strict=False):
            records.append(
                {
                    "model": run.name,
                    "kind": model.spec.kind,
                    "params": model.spec.params,
                    "pca": model.spec.pca,
                    "trees": model.trees,
                    "features_in_order": features,
                    "train_window": [str(data.dates[fold.train[i]]) for i in (0, -1)],
                    "validation_window": [str(data.dates[fold.validation[i]]) for i in (0, -1)],
                    "validation_mean_ic": metric[run.name][f"ic_{fold.year}"],
                }
            )
    return records


def write_local(data: Dataset, result: dict, out: Path) -> None:
    """Security-level predictions, native LightGBM files and trial series."""
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)
    rows = data.rows(result["sessions"])
    pl.DataFrame(
        {
            "session_date": [data.dates[i] for i in data.session[rows]],
            "security_id": [data.security_ids[i] for i in data.security[rows]],
            "target_rank": data.y[rows],
        }
        | {run.name: run.scores[rows] for run in result["runs"]}
    ).write_parquet(out / "oof_predictions.parquet", compression="zstd")
    for run in result["runs"]:
        for fold, model in zip(result["folds"], run.fitted, strict=False):
            if model.spec.kind.startswith("lgbm") and "|" not in run.name:
                model.model.booster_.save_model(models / f"{run.name}_{fold.year}.txt")
    trials = {
        f"{family}_{i}": ic
        for family, found in result["searches"].items()
        for i, ic in enumerate(found.daily_ic)
    }
    pl.DataFrame(trials).write_parquet(out / "trial_daily_ic.parquet")


def write_public(data: Dataset, result: dict, config: ResearchConfig, out: Path, run: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(result["metrics"], infer_schema_length=None).write_parquet(
        out / "model_metrics.parquet"
    )
    pl.DataFrame(result["comparisons"]).write_parquet(out / "model_comparisons.parquet")
    pl.concat(
        pl.DataFrame(
            {"session_date": [data.dates[i] for i in result["sessions"]]} | series
        ).with_columns(pl.lit(name).alias("model"))
        for name, series in result["daily"].items()
        if "|" not in name
    ).write_parquet(out / "model_daily.parquet")
    record = {
        "split_version": SPLIT_VERSION,
        "registry_version": registry.VERSION,
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "config_sha256": config.fingerprint(),
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src", "configs")),
        "seed": config.seed,
        "horizon_sessions": config.labels.primary_horizon_days,
        "model_family": result["family"],
        "score_meaning": "Orders stocks within a session. Not an expected return.",
        "decision": result["decision"],
        "random_ic_range": result["random_ic_range"],
        "reference": result["reference"],
        "performance": run,
        "configurations_tried": {k: len(s.trials) for k, s in result["searches"].items()},
        "trials": {k: s.trials for k, s in result["searches"].items()},
        "models": model_records(data, result, config),
    }
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    (out / "experiment.json").write_text(text, encoding="utf-8")
    (out / "model_comparison_report.md").write_text(render(record, result), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-models", description=__doc__)
    parser.add_argument("command", choices=("split", "run"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    parser.add_argument("--publish", type=Path, help="write aggregates and the report here")
    parser.add_argument(
        "--family", choices=tuple(FAMILIES), default="all", help="a single family leaves H2 open"
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    started = time.perf_counter()
    store = args.data_dir / "store" / config.profile
    data = build_dataset(load_market(store, config, before=config.models.holdout_start), config)
    local = args.data_dir / "research" / config.profile
    public = args.publish or local / "model_aggregates"
    manifest = json.dumps(split_manifest(data, config), indent=2) + "\n"
    path = public / "split_manifest.json"
    if args.command == "split":
        public.mkdir(parents=True, exist_ok=True)
        path.write_text(manifest, encoding="utf-8")
        print(manifest)
        return
    if not path.exists() or path.read_text(encoding="utf-8") != manifest:
        parser.error(f"{path} is missing or differs: run 'latentalpha-models split' and review it")
    result = run_experiment(data, config, args.family)
    write_local(data, result, local)
    run = {
        "run_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "rows": len(data.session),
        "last_session_loaded": str(data.dates[-1]),
    }
    write_public(data, result, config, public, run)
    print(json.dumps(run | result["decision"]))


if __name__ == "__main__":
    main()
