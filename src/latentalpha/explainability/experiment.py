"""Explain the validated models' own out-of-fold scores: ``latentalpha-explain``.

LightGBM models are read from the files saved by ``latentalpha-models``. Linear models are
fitted again with the published parameters. Both must reproduce the saved scores and the
published yearly IC before anything is explained. Nothing after 2014 is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from latentalpha.config import (
    MonitoringConfig,
    ResearchConfig,
    load_config,
    load_monitoring_config,
)
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.explainability import contributions as explain
from latentalpha.explainability.report import render
from latentalpha.factors import registry
from latentalpha.factors.panel import Matrix
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.estimators import Spec, fit
from latentalpha.models.experiment import TUNED_LIGHTGBM, _git, windows
from latentalpha.statistics import inference

VERSION = "1.0.0"
LINEAR = ("ridge", "elastic_net")
MODELS = (*LINEAR, *TUNED_LIGHTGBM)
MAX_GAP = 1e-6
MIN_BAND_ROWS = 20  # smaller bands would describe single stocks
CASES = {"highest score": -1, "middle score": None, "lowest score": 0}


def load_model(
    record: dict, folder: Path, data: Dataset, train: Matrix, config: ResearchConfig
) -> explain.Explainable:
    features = record["features_in_order"]
    if record["kind"] in LINEAR:
        columns = np.array([data.features.index(f) for f in features])
        spec = Spec(record["kind"], record["params"])
        threads = config.models.lightgbm.threads
        fitted = fit(spec, data, train, columns, seed=config.seed, threads=threads)
        return explain.from_linear(fitted, features)
    year = record["validation_window"][0][:4]
    booster = lightgbm.Booster(model_file=str(folder / f"{record['model']}_{year}.txt"))
    return explain.from_booster(booster, features)


def sample_rows(
    data: Dataset, sessions: Matrix, days: int, stocks: int, seed: int
) -> tuple[Matrix, Matrix]:
    """Evenly spaced sessions, and random members in each. Returns rows and sessions."""
    picked = np.unique(np.linspace(0, len(sessions) - 1, min(days, len(sessions))).astype(int))
    chosen = sessions[picked]
    rng, rows = np.random.default_rng(seed), []
    for t in chosen:
        members = data.rows(np.array([t]))
        rows.append(np.sort(rng.permutation(members)[:stocks]))
    return np.concatenate(rows), chosen


def explain_fold(
    model: explain.Explainable,
    record: dict,
    data: Dataset,
    sessions: Matrix,
    saved: Matrix,
    settings: MonitoringConfig,
    seed: int,
) -> dict:
    """Everything about one model in one validation year. ``saved`` are its stored scores."""
    s = settings.explainability
    name, year = record["model"], int(record["validation_window"][0][:4])
    columns = [data.features.index(f) for f in model.features]
    family = [data.families[c] for c in columns]
    rows = data.rows(sessions)
    x, session = data.x[np.ix_(rows, columns)], data.session[rows]
    score = model.predict(x)
    gap = float(np.abs(score - saved).max())

    ic, lost = explain.permutation_drop(
        model, x, data.y[rows], session, s.permutation_repeats, seed
    )
    ic_gap = abs(float(ic.mean()) - record["validation_mean_ic"])
    if not (gap <= MAX_GAP and ic_gap <= MAX_GAP):  # also catches NaN
        raise ValueError(f"{name} {year} does not reproduce its published scores: {gap}, {ic_gap}")

    sampled, days = sample_rows(data, sessions, s.sample_sessions, s.sample_stocks, seed)
    part = data.x[np.ix_(sampled, columns)]
    values, base = model.explain(part)
    additive = explain.additivity_gap(values, base, model.predict(part))
    odd = np.isin(data.session[sampled], days[::2])
    halves = [np.abs(values[mask]).mean(axis=0) for mask in (odd, ~odd)]
    agree = spearmanr(*halves)[0] if all(np.ptp(h) > 0 for h in halves) else None

    key = {"model": name, "year": year}
    table = [
        key | {"feature": f, "family": group} | row | {"permutation_drop": float(d.mean())}
        for f, group, row, d in zip(
            model.features, family, explain.global_summary(values, part), lost, strict=True
        )
    ]
    bands = [
        key | {"feature": f} | band
        for f, found in zip(
            model.features, explain.by_value(values, part, s.value_bins, MIN_BAND_ROWS), strict=True
        )
        for band in found
    ]

    # Cases follow a fixed rule: the middle sampled session, and three places in its ranking.
    day = data.rows(np.array([days[len(days) // 2]]))
    inputs = data.x[np.ix_(day, columns)]
    scores = model.predict(inputs)
    order = np.argsort(scores, kind="stable")
    own, own_base = model.explain(inputs)
    public, local = [], []
    for case, place in CASES.items():
        i = order[len(order) // 2 if place is None else place]
        parts = [
            {
                "feature": f,
                # A band, not the exact value: single-stock data are not published.
                "value_band": None
                if np.isnan(v)
                else int(np.clip((v + 0.5) * s.value_bins, 0, s.value_bins - 1)) + 1,
                "contribution": float(c),
            }
            for f, v, c in zip(model.features, inputs[i], own[i], strict=True)
        ]
        parts.sort(key=lambda p: -abs(p["contribution"]))
        public.append(
            key
            | {
                "case": case,
                "stocks_ranked": len(order),
                "score": float(scores[i]),
                "base": own_base,
                "contributions": parts,
            }
        )
        local.append(
            key
            | {
                "case": case,
                "session_date": data.dates[data.session[day[i]]],
                "security_id": data.security_ids[data.security[day[i]]],
                "score": float(scores[i]),
            }
        )
    return {
        "table": table,
        "bands": bands,
        "cases": public,
        "local": local,
        "ic": ic,
        "lost": dict(zip(model.features, lost, strict=True)),
        "trace": key
        | {
            "method": model.method,
            "rows_checked": len(rows),
            "largest_score_gap": gap,
            "ic_gap": ic_gap,
            "rows_explained": len(sampled),
            "additivity_gap": additive,
            "half_sample_rank_correlation": None if agree is None else float(agree),
        },
    }


def across_folds(name: str, parts: list[dict], horizon: int, seed: int) -> dict:
    """Stability over the years, and permutation importance pooled over them."""
    shares = {p["trace"]["year"]: {r["feature"]: r["share"] for r in p["table"]} for p in parts}
    directions: dict[str, list[float]] = {}
    for p in parts:
        for r in p["table"]:
            if r["direction"] is not None and r["share"] > 0:
                directions.setdefault(r["feature"], []).append(np.sign(r["direction"]))
    repeated = {f: d for f, d in directions.items() if len(d) > 1}
    ic = np.concatenate([p["ic"] for p in parts])
    low, high = inference.block_bootstrap_ci(ic, horizon, seed=seed)
    importance = []
    for feature in dict.fromkeys(f for p in parts for f in p["lost"]):
        used = [p for p in parts if feature in p["lost"]]
        lost = np.concatenate([p["lost"][feature] for p in used])
        a, b = inference.block_bootstrap_ci(lost, horizon, seed=seed)
        importance.append(
            {
                "feature": feature,
                "years_used": len(used),
                "mean_share": float(np.mean([s.get(feature, 0.0) for s in shares.values()])),
                "ic_drop": float(lost.mean()),
                "ci_low": a,
                "ci_high": b,
            }
        )
    importance.sort(key=lambda r: -r["mean_share"])
    size = [r["mean_share"] for r in importance]
    drop = [r["ic_drop"] for r in importance]
    varied = len(size) > 2 and np.ptp(size) > 0 and np.ptp(drop) > 0
    return {
        "model": name,
        "mean_ic": float(ic.mean()),
        "ci_low": low,
        "ci_high": high,
        # Without skill there is nothing to lose, so a permutation test says nothing.
        "permutation_informative": bool(low > 0),
        "stability": explain.stability(shares)
        | {
            "inputs_used_twice_or_more": len(repeated),
            "same_direction": sum(len(set(d)) == 1 for d in repeated.values()),
        },
        "importance": importance,
        "share_against_permutation": float(spearmanr(size, drop)[0]) if varied else None,
    }


def run_study(
    data: Dataset,
    records: list[dict],
    folder: Path,
    saved: pl.DataFrame,
    config: ResearchConfig,
    settings: MonitoringConfig,
) -> dict:
    """``records`` are the entries of experiment.json; ``saved`` the stored scores."""
    folds = {f.year: f for f in windows(data, config)[1]}
    position = {d: t for t, d in enumerate(data.dates)}
    security = {s: i for i, s in enumerate(data.security_ids)}
    t = np.array([position[d] for d in saved["session_date"]])
    i = np.array([security[s] for s in saved["security_id"]])

    def study(record: dict) -> dict:
        year = int(record["validation_window"][0][:4])
        fold = folds[year]
        window = [str(data.dates[fold.train[k]]) for k in (0, -1)]
        if window != record["train_window"]:
            raise ValueError(f"{record['model']} {year} was trained on another window")
        scores = np.full((len(security), len(position)), np.nan)
        scores[i, t] = saved[record["model"]].to_numpy()
        rows = data.rows(fold.validation)
        stored = scores[data.security[rows], data.session[rows]]
        model = load_model(record, folder, data, fold.train, config)
        seed = config.seed + year
        return explain_fold(model, record, data, fold.validation, stored, settings, seed)

    wanted = [r for r in records if r["model"] in MODELS]
    with ThreadPoolExecutor(config.compute.threads) as pool:
        parts = list(pool.map(study, wanted))
    by_model = {n: [p for p in parts if p["trace"]["model"] == n] for n in MODELS}
    horizon = config.labels.primary_horizon_days
    return {
        "parts": parts,
        "models": [across_folds(n, p, horizon, config.seed) for n, p in by_model.items() if p],
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, content: dict | list) -> None:
    text = json.dumps(content, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def compact(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col(pl.Float64).cast(pl.Float32), pl.col(pl.Int64).cast(pl.Int32)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-explain", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--publish", type=Path, default=Path("artifacts/public/explainability"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    config = load_config("configs/research.yaml")
    settings = load_monitoring_config("configs/monitoring.yaml")
    store = args.data_dir / "store" / config.profile
    local = args.data_dir / "research" / config.profile
    trained = json.loads(Path("artifacts/public/models/experiment.json").read_text("utf-8"))
    if trained["config_sha256"] != config.fingerprint():
        parser.error("the published models come from another configuration")
    commit, dirty = (
        _git("rev-parse", "HEAD"),
        bool(_git("status", "--porcelain", "--", "src", "configs")),
    )
    data = build_dataset(load_market(store, config, before=config.models.holdout_start), config)
    saved = pl.read_parquet(local / "oof_predictions.parquet")
    result = run_study(data, trained["models"], local / "models", saved, config, settings)

    out = args.publish
    out.mkdir(parents=True, exist_ok=True)
    parts = result["parts"]
    compact([r for p in parts for r in p["table"]]).write_parquet(out / "global_importance.parquet")
    compact([r for p in parts for r in p["bands"]]).write_parquet(
        out / "contribution_by_value.parquet"
    )
    cases = [c for p in parts for c in p["cases"]]
    dump(out / "local_explanations.json", cases)
    pl.DataFrame([r for p in parts for r in p["local"]]).write_parquet(
        local / "explained_cases.parquet"
    )
    record = {
        "version": VERSION,
        "warning": WARNING.strip("> *"),
        "meaning": "Contributions describe how a model used its inputs. They are associations, "
        "not causes of returns.",
        "dataset_version": DATASET_VERSION,
        "registry_version": registry.VERSION,
        "research_config_sha256": config.fingerprint(),
        "monitoring_config_sha256": settings.fingerprint(),
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "settings": settings.explainability.model_dump(),
        "models": result["models"],
        "traceability": [p["trace"] for p in parts],
        "model_files_sha256": {
            f"{m}_{y}": sha256(local / "models" / f"{m}_{y}.txt")
            for m in TUNED_LIGHTGBM
            for y in config.models.validation_years
        },
        "run": {
            "run_seconds": round(time.perf_counter() - started, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            "last_session_loaded": str(data.dates[-1]),
        },
    }
    dump(out / "explainability.json", record)
    table = pl.read_parquet(out / "global_importance.parquet")
    (out / "explainability_report.md").write_text(render(record, table, cases), encoding="utf-8")
    print(json.dumps(record["run"]))


if __name__ == "__main__":
    main()
