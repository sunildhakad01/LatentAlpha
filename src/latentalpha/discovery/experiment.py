"""Search for symbolic factors and test what they add: ``latentalpha-discover``.

The search sees decisions before the first validation year only. Its expressions are
then frozen and compared with manual factors on the same windows as the models.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from latentalpha.config import FitnessWeights, ResearchConfig, load_config
from latentalpha.data.calendar import sessions as trading_sessions
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.discovery import expression, fitness
from latentalpha.discovery.evolution import HALL_CORRELATION, Candidate, Outcome, evolve
from latentalpha.discovery.evolution import hall_of_fame as pick_hall
from latentalpha.discovery.report import render
from latentalpha.factors import registry
from latentalpha.factors.panel import MarketPanel
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.factors.transforms import masked, percentile_rank
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.estimators import Spec, starting_parameters
from latentalpha.models.experiment import (
    PRIMARY_FEATURES,
    _git,
    compare,
    daily,
    feature_sets,
    split_manifest,
    summarise,
    walk_forward,
    windows,
)
from latentalpha.statistics import evaluation, inference

H3_MODELS = ("elastic_net", "lgbm_regressor")
H3_LEVEL = 0.975  # two models are tested, so 5% is shared between them
SHORT_NODES = 7
MARGIN = 0.005
BENCHMARK = "mom_252_21"


@dataclass(frozen=True)
class Job:
    label: str
    problem: fitness.Problem
    config: ResearchConfig
    seed: int
    weights: FitnessWeights


def _work(job: Job) -> tuple[str, Outcome]:
    # One thread each: searches run side by side, and rounding never depends on threads.
    with threadpool_limits(1):
        return job.label, evolve(
            job.problem, job.config.discovery, seed=job.seed, weights=job.weights
        )


def searches(problem: fitness.Problem, config: ResearchConfig) -> list[Job]:
    """The main search, one repeat per noise control, and one per altered weight."""
    d = config.discovery
    jobs = [Job("main", problem, config, config.seed, d.weights)]
    blocks = np.arange(len(problem.fold)) // config.universe.reform_every_days
    for k in range(1, d.noise_controls + 1):
        noise = fitness.permute_blocks(problem, blocks, config.seed + k)
        jobs.append(Job(f"noise_{k:02d}", noise, config, config.seed + k, d.weights))
    for name in FitnessWeights.model_fields:
        for factor in (0.0, 2.0):
            weights = d.weights.model_copy(update={name: factor * getattr(d.weights, name)})
            jobs.append(Job(f"{name}_x{factor:g}", problem, config, config.seed, weights))
    return jobs


def run_searches(jobs: list[Job], workers: int) -> dict[str, Outcome]:
    if workers == 1:
        return dict(map(_work, jobs))
    first = dict([_work(jobs[0])])  # alone, so that its runtime means something
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return first | dict(pool.map(_work, jobs[1:]))


def symbolic_values(m: MarketPanel, hall: list[Candidate]) -> np.ndarray:
    """Centred percentile ranks, as expressions x securities x sessions.

    Every universe member is ranked, whether or not its later return is known. Inputs keep
    full precision and rounding noise is removed, so equal values stay equal.
    """
    used = {n for c in hall for n in expression.features_used(c.tree)}
    inputs = {
        f.id: (percentile_rank(masked(f.compute(m), m.member)) - 0.5).ravel()
        for f in registry.REGISTRY
        if f.id in used
    }
    values = np.empty((len(hall), *m.member.shape), dtype=np.float32)
    for k, candidate in enumerate(hall):
        with np.errstate(all="ignore"):
            raw = np.round(expression.evaluate(candidate.tree, inputs), 12)
        table = fitness.significant(raw).reshape(m.member.shape)
        values[k] = percentile_rank(masked(table, m.member)) - 0.5
    return values


def extend(data: Dataset, columns: np.ndarray) -> Dataset:
    names = [f"sym_{k + 1:02d}" for k in range(columns.shape[1])]
    return replace(
        data,
        features=[*data.features, *names],
        families=[*data.families, *["symbolic"] * len(names)],
        x=np.column_stack([data.x, columns]),
    )


def _validate(data: Dataset, hall: list[Candidate], columns, sessions, config) -> list[dict]:
    """Each expression on the validation years, which the search never saw."""
    horizon, rows = config.labels.primary_horizon_days, []
    for k in range(len(hall)):
        ic = daily(data, sessions, columns[:, k].astype(float))["ic"]
        fit = inference.hac_mean(ic, horizon)
        low, high = inference.block_bootstrap_ci(ic, horizon, seed=config.seed)
        rows.append(
            {"mean_ic": fit["mean"], "hac_t": fit["t"], "p": fit["p"]}
            | {"ci_low": low, "ci_high": high, "daily": ic}
        )
    q = inference.adjusted_p_values(np.array([r["p"] for r in rows]), "fdr_bh")
    return [r | {"q_bh": float(v)} for r, v in zip(rows, q, strict=True)]


def decide(comparisons: list[dict], short: dict | None) -> dict:
    """The protocol's two routes to H3, and the candidate rule."""
    adds = {c["model"]: c["ci_low"] > 0 for c in comparisons if c["purpose"] == "h3_added_value"}
    beats = {c["model"]: c["ci_low"] > 0 for c in comparisons if c["purpose"] == "candidate"}
    matches = bool(short and short["ci_low"] > -MARGIN)
    winners = [m for m, won in beats.items() if won]
    return {
        "h3_supported": any(adds.values()) or matches,
        "h3_added_value": adds,
        "h3_short_expression_matches": matches,
        "candidate": f"{winners[0]}|combined" if winners else "momentum_12_1",
    }


def run_experiment(
    m: MarketPanel, data: Dataset, params: dict, config: ResearchConfig, *, workers: int
) -> dict:
    horizon, seed = config.labels.primary_horizon_days, config.seed
    _, folds = windows(data, config)
    search_sessions = folds[0].train
    approved = feature_sets(data, search_sessions)["approved"]
    names = [data.features[c] for c in approved]
    problem = fitness.build_problem(data, search_sessions, names)
    jobs = searches(problem, config)
    outcomes = run_searches(jobs, workers)
    main = outcomes["main"]
    hall = pick_hall(main, problem, config.discovery)
    if not hall:
        raise ValueError("the search kept no expression")

    values = symbolic_values(m, hall)
    columns = values[:, data.security, data.session].T
    sessions = np.concatenate([f.validation for f in folds])
    checked = _validate(data, hall, columns, sessions, config)

    # Selection and fitting on manual factors use the original data, as in Stage 04.
    manual = [feature_sets(data, f.train)[PRIMARY_FEATURES] for f in folds]
    symbolic = len(data.features) + np.arange(len(hall))
    sets = {
        "manual": manual,
        "symbolic": [symbolic] * len(folds),
        "combined": [np.concatenate([m, symbolic]) for m in manual],
    }
    wide = extend(data, columns)
    specs = {
        "ridge": Spec("ridge", params["ridge"]),
        "elastic_net": Spec("elastic_net", params["elastic_net"]),
        "lgbm_regressor": Spec("lgbm_regressor", starting_parameters(config.models.lightgbm)),
    }
    table, series = [], {}
    for kind, spec in specs.items():
        for name, chosen in sets.items():
            run = walk_forward(f"{kind}|{name}", spec, wide, folds, chosen, config)
            row, result = summarise(run, wide, folds, config)
            table.append(row)
            series[run.name] = result["ic"]

    def factor_ic(name: str) -> np.ndarray:
        values = np.nan_to_num(data.x[:, data.features.index(name)].astype(float))
        return daily(data, sessions, values)["ic"]

    series["momentum_12_1"] = factor_ic(BENCHMARK)
    comparisons = []

    def add(purpose: str, model: str, a: str, b: str, level: float) -> None:
        comparisons.append(
            {"purpose": purpose, "model": model, "a": a, "b": b}
            | compare(series[a], series[b], horizon, seed, level)
        )

    for kind in specs:
        level = H3_LEVEL if kind in H3_MODELS else 0.95
        purpose = "h3_added_value" if kind in H3_MODELS else "described"
        add(purpose, kind, f"{kind}|combined", f"{kind}|manual", level)
        add("described", kind, f"{kind}|symbolic", f"{kind}|manual", 0.95)
        if kind in H3_MODELS:
            add("candidate", kind, f"{kind}|combined", "momentum_12_1", H3_LEVEL)

    return {
        "folds": folds,
        "search_dates": [str(data.dates[search_sessions[i]]) for i in (0, -1)],
        "fold_names": problem.fold_names,
        "approved": names,
        "outcomes": outcomes,
        "hall": hall,
        "values": values,
        "checked": checked,
        "metrics": table,
        "comparisons": comparisons,
        "short": (short := _short(data, hall, checked, sessions, config)),
        "decision": decide(comparisons, short),
        "noise": _noise(outcomes),
        "inputs_alone": _inputs_alone(problem, config),
        "sensitivity": _sensitivity(outcomes, problem, config),
        "momentum_ic": float(series["momentum_12_1"].mean()),
    }


def _short(data: Dataset, hall, checked, sessions, config) -> dict | None:
    """The fittest short expression against the best manual factor, chosen in hindsight."""
    index = next(
        (
            k
            for k, c in enumerate(hall)
            if len(c.tree) <= SHORT_NODES and any(n.arity == 2 for n in c.tree)
        ),
        None,
    )
    if index is None:
        return None
    ics = data.ics[:, sessions]
    best = int(np.argmax(np.abs(np.nanmean(ics, axis=1))))
    manual = np.nan_to_num(ics[best] * np.sign(np.nanmean(ics[best])))
    return {
        "expression": f"sym_{index + 1:02d}",
        "manual_factor": data.features[best],
        "manual_ic": float(manual.mean()),
    } | compare(
        checked[index]["daily"], manual, config.labels.primary_horizon_days, config.seed, 0.95
    )


def _noise(outcomes: dict[str, Outcome]) -> dict:
    """How often a search on permuted returns looks as good as the real one."""
    controls = [o.best.score for k, o in outcomes.items() if k.startswith("noise_")]
    real = outcomes["main"].best.score
    result = {"controls": len(controls)}
    for name in ("fitness", "mean_ic"):
        values = [getattr(s, name) for s in controls]
        better = sum(v >= getattr(real, name) for v in values)
        result[name] = {
            "real": getattr(real, name),
            "noise": sorted(values),
            "p_value": (1 + better) / (1 + len(values)),
        }
    return result


def _inputs_alone(problem: fitness.Problem, config: ResearchConfig) -> dict:
    """The input factors on their own, in either direction, scored like any candidate."""
    evaluator = fitness.Evaluator(problem, config.discovery.weights, config.discovery.max_nodes)
    scored = []
    for name in problem.features:
        for text in (name, f"negate({name})"):
            result = evaluator(expression.parse(text, list(problem.features)))
            scored.append(
                {"expression": text, "fitness": result.fitness, "mean_ic": result.mean_ic}
            )
    return {
        key: max((s for s in scored if s["fitness"] > fitness.WORST), key=lambda s: s[key])
        for key in ("fitness", "mean_ic")
    }


def _sensitivity(outcomes: dict[str, Outcome], problem, config: ResearchConfig) -> list[dict]:
    """Each altered search, and how alike its winner is to the main winner."""
    evaluator = fitness.Evaluator(problem, config.discovery.weights, config.discovery.max_nodes)

    def ranked(outcome: Outcome) -> np.ndarray:
        return evaluator.rank(expression.evaluate(outcome.best.tree, problem.features))[1]

    reference, rows = ranked(outcomes["main"]), []
    for label, outcome in outcomes.items():
        if label.startswith("noise_"):
            continue
        score = outcome.best.score
        same = evaluation.rank_correlations(np.array([reference, ranked(outcome)]))[0, 1]
        rows.append(
            {
                "search": label,
                "expression": expression.to_text(outcome.best.tree),
                "nodes": len(outcome.best.tree),
                "mean_ic": score.mean_ic,
                "ic_std": score.ic_std,
                "turnover": score.turnover,
                "redundancy": score.redundancy,
                "correlation_with_main": float(same),
            }
        )
    return rows


def expression_records(result: dict) -> list[dict]:
    records = []
    for k, (c, v) in enumerate(zip(result["hall"], result["checked"], strict=True)):
        records.append(
            {
                "id": f"sym_{k + 1:02d}",
                "definition": expression.to_text(c.tree),
                "hash": expression.expression_hash(c.tree),
                "nodes": len(c.tree),
                "depth": expression.depth(c.tree),
                "features": expression.features_used(c.tree),
                "generation": c.generation,
                "search": {
                    "fitness": c.score.fitness,
                    "mean_ic": c.score.mean_ic,
                    "ic_std": c.score.ic_std,
                    "ic_by_year": dict(zip(result["fold_names"], c.score.fold_ic, strict=True)),
                    "turnover": c.score.turnover,
                    "redundancy": c.score.redundancy,
                    "nearest_factor": c.score.nearest,
                },
                "validation": {n: v[n] for n in ("mean_ic", "hac_t", "q_bh", "ci_low", "ci_high")},
            }
        )
    return records


def write_local(m: MarketPanel, result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    calendar = trading_sessions(m.dates[0], m.dates[-1])
    session, security = np.nonzero(m.member.T)
    names = [f"sym_{k + 1:02d}" for k in range(len(result["hall"]))]
    pl.DataFrame(
        {
            "session_date": [m.dates[i] for i in session],
            "security_id": [m.security_ids[i] for i in security],
        }
        | {n: result["values"][k, security, session] for k, n in enumerate(names)}
    ).join(
        calendar.select("session_date", pl.col("session_close").alias("available_at")),
        on="session_date",
        how="left",
        maintain_order="left",
    ).write_parquet(out / "symbolic_factor_values.parquet", compression="zstd")


def write_public(result: dict, config: ResearchConfig, out: Path, performance: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    main = result["outcomes"]["main"]
    pl.concat(
        pl.DataFrame(o.history).with_columns(pl.lit(name).alias("search"))
        for name, o in result["outcomes"].items()
    ).write_parquet(out / "evolution_history.parquet")
    pl.DataFrame(
        [
            {
                "definition": expression.to_text(c.tree),
                "hash": expression.expression_hash(c.tree),
                "generation": c.generation,
                "nodes": len(c.tree),
                "depth": expression.depth(c.tree),
                "status": c.score.status,
                "fitness": c.score.fitness if c.score.accepted else None,
                **{
                    n: getattr(c.score, n)
                    for n in ("mean_ic", "ic_std", "turnover", "redundancy", "nearest")
                },
                "ranking_signature": c.score.signature,
            }
            for c in main.archive
        ],
        infer_schema_length=None,
    ).write_parquet(out / "candidate_statistics.parquet")
    pl.DataFrame(result["metrics"], infer_schema_length=None).write_parquet(
        out / "symbolic_model_metrics.parquet"
    )
    record = {
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "registry_version": registry.VERSION,
        "config_sha256": config.fingerprint(),
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src", "configs")),
        "seed": config.seed,
        "search_configuration": config.discovery.model_dump(mode="json")
        | {
            "budget": config.discovery.budget,
            "hall_correlation_limit": HALL_CORRELATION,
            "operators": list(expression.OPERATORS),
            "constant_range": [-expression.MAX_CONSTANT, expression.MAX_CONSTANT],
        },
        "search_window": result["search_dates"],
        "input_features": result["approved"],
        "return_type": "adjusted_price_research_return",
        "decision": result["decision"],
        "counts": {
            "attempted": main.attempts,
            "duplicates": main.duplicates,
            "distinct": len(main.archive),
            "by_status": main.statuses,
            "distinct_rankings": len({c.score.signature for c in main.archive if c.score.accepted}),
            "attempted_in_all_searches": sum(o.attempts for o in result["outcomes"].values()),
        },
        "timed_out": [k for k, o in result["outcomes"].items() if o.timed_out],
        "noise": result["noise"],
        "inputs_alone": result["inputs_alone"],
        "sensitivity": result["sensitivity"],
        "short_expression": result["short"],
        "comparisons": result["comparisons"],
        "momentum_ic": result["momentum_ic"],
        "performance": performance,
        "expressions": expression_records(result),
    }
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    (out / "discovered_expressions.json").write_text(text, encoding="utf-8")
    (out / "symbolic_discovery_report.md").write_text(render(record, result), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-discover", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    parser.add_argument("--models", type=Path, help="folder with the model comparison results")
    parser.add_argument("--publish", type=Path, help="write aggregates and the report here")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    started = time.perf_counter()
    local = args.data_dir / "research" / config.profile
    models = args.models or local / "model_aggregates"
    store = args.data_dir / "store" / config.profile
    market = load_market(store, config, before=config.models.holdout_start)
    data = build_dataset(market, config)
    manifest = json.loads((models / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest != split_manifest(data, config):
        parser.error("the split manifest differs from the one used for the models")
    trained = json.loads((models / "experiment.json").read_text(encoding="utf-8"))["models"]
    params = {
        kind: next(m["params"] for m in trained if m["model"] == kind)
        for kind in ("ridge", "elastic_net")
    }
    result = run_experiment(market, data, params, config, workers=config.compute.threads)
    write_local(market, result, local)
    performance = {
        "run_seconds": round(time.perf_counter() - started, 1),
        "main_search_seconds": round(result["outcomes"]["main"].seconds, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "peak_worker_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024),
        "last_session_loaded": str(data.dates[-1]),
    }
    write_public(result, config, args.publish or local / "discovery_aggregates", performance)
    print(json.dumps(performance | result["decision"]))


if __name__ == "__main__":
    main()
