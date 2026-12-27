"""Negative controls on the development period: ``latentalpha-audit``.

Prices from 2015 onwards are never loaded. Results on invented markets are kept apart and
labelled: they describe the software, never real shares.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

from latentalpha.backtesting import experiment as portfolios
from latentalpha.backtesting import metrics
from latentalpha.backtesting.engine import simulate
from latentalpha.config import PortfolioConfig, ResearchConfig, load_config, load_portfolio_config
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.factors.transforms import percentile_rank
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.estimators import Spec
from latentalpha.models.experiment import (
    PRIMARY_FEATURES,
    _git,
    daily,
    feature_sets,
    walk_forward,
    windows,
)
from latentalpha.portfolio import construction as build
from latentalpha.portfolio.signals import MOMENTUM, score_members, weekly_schedule
from latentalpha.statistics import evaluation, inference
from latentalpha.validation import controls
from latentalpha.validation.audit_report import render

CUTS = (date(2010, 12, 31), date(2012, 6, 29), date(2014, 3, 14))
MEMORIES = {"none": 0.0, "about a week": 0.8, "about a month": 0.96, "about a year": 0.997}
BLOCK = 63
PLANTED = (0.0, 0.0002, 0.0005)
MODELS = ("ridge", "lgbm_regressor_tuned")


def model_skill(data: Dataset, config: ResearchConfig, params: dict) -> dict:
    """Selection and both models on the usual yearly windows."""
    folds = windows(data, config)[1]
    sets = [feature_sets(data, f.train) for f in folds]
    columns = [s[PRIMARY_FEATURES] for s in sets]
    held = np.concatenate([f.validation for f in folds])
    out = {}
    for name in MODELS:
        spec = (
            Spec("ridge", params[name])
            if name == "ridge"
            else Spec(
                "lgbm_regressor",
                params[name],
                early_stopping_days=config.models.early_stopping_days,
            )
        )
        run = walk_forward(name, spec, data, folds, columns, config)
        fit = inference.hac_mean(daily(data, held, run.scores)["ic"], data.label.horizon)
        out[name] = {"mean_ic": fit["mean"], "hac_t": fit["t"]}
    out["factors_in_use"] = [len(c) for c in columns]
    return out


def collect(runs: list[dict], real: dict) -> dict:
    """Controls next to the real result."""
    out = {}
    for name in MODELS:
        ics = np.array([r[name]["mean_ic"] for r in runs])
        ts = np.array([r[name]["hac_t"] for r in runs])
        out[name] = {
            "real_ic": real[name]["mean_ic"],
            "control_mean": float(ics.mean()),
            "control_range": [float(ics.min()), float(ics.max())],
            "controls_beyond_t_2": int((np.abs(ts) > 1.96).sum()),
            "controls_as_good_as_real": int((ics >= real[name]["mean_ic"]).sum()),
        }
    return {"runs": len(runs)} | out


def future_perturbation(m, data, scores, config, portfolio, params, definition) -> list[dict]:
    """Rewrite everything after a date. Nothing up to that date may move."""
    rows = []
    first = int(windows(data, config)[1][0].validation[0])
    schedule = weekly_schedule(m.dates, first)

    def targets(market: MarketPanel, table: dict) -> dict:
        return {
            (name, kind): plan.targets
            for name, score in table.items()
            for kind, plan in portfolios.plans(market, score, schedule, portfolio).items()
        }

    ours = targets(m, scores)
    for cut_date in CUTS:
        cut = m.dates.index(cut_date)
        changed = controls.scramble_future(m, cut, seed=config.seed)
        other = build_dataset(changed, config)
        known = cut - data.label.horizon - 1  # the last decision whose label is complete
        a, b = data.rows(np.arange(known + 1)), other.rows(np.arange(known + 1))
        table = score_members(changed, other, config, params, definition)
        theirs = targets(changed, table)
        early = [t for t, trade in schedule if t <= cut]
        gap = 0.0
        for key, plan in ours.items():
            for t in early:
                gap = max(gap, float(np.abs(plan[t + 1] - theirs[key][t + 1]).max()))
        same = [
            np.array_equal(scores[n][:, : cut + 1], table[n][:, : cut + 1], True) for n in scores
        ]
        folds = [f for part in windows(data, config) for f in part if f.train[-1] <= known]
        rows.append(
            {
                "cut": str(cut_date),
                "training_rows_compared": len(a),
                "training_rows_identical": bool(
                    np.array_equal(data.x[a], other.x[b], equal_nan=True)
                    and np.array_equal(data.y[a], other.y[b])
                    and np.array_equal(data.ics[:, : known + 1], other.ics[:, : known + 1], True)
                ),
                "windows_compared": len(folds),
                "factor_choices_identical": all(
                    np.array_equal(feature_sets(data, f.train)[k], feature_sets(other, f.train)[k])
                    for f in folds
                    for k in ("selected", "approved")
                ),
                "scores_identical": all(same),
                "decisions_compared": len(early),
                "largest_target_weight_gap": gap,
                "later_inputs_differ": not np.array_equal(
                    m.close[:, cut + 1 :], changed.close[:, cut + 1 :], equal_nan=True
                ),
            }
        )
    return rows


def calibration(forward: Matrix, horizon: int, draws: int, seed: int) -> list[dict]:
    """How often the usual tests call a random signal significant, on real returns."""
    rows = []
    for label, memory in MEMORIES.items():
        rng = np.random.default_rng(seed)
        ics = [
            evaluation.rank_ic(controls.autoregressive(rng, forward.shape, memory), forward)
            for _ in range(draws)
        ]
        ts = np.abs([inference.hac_mean(ic, horizon)["t"] for ic in ics])
        means = np.array([np.nanmean(ic) for ic in ics])
        rows.append(
            {
                "signal_memory": label,
                "daily_autocorrelation": memory,
                "draws": draws,
                "ic_standard_deviation": float(means.std(ddof=1)),
                "beyond_t_1_96": float((ts > 1.96).mean()),
                "beyond_t_3": float((ts > 3).mean()),
            }
        )
    return rows


def luck_of_momentum(score: Matrix, data: Dataset, held: Matrix, draws: int, seed: int) -> dict:
    memory = controls.persistence(percentile_rank(score[:, held]))
    luck = controls.random_signal_ics(data.label.forward[:, held], memory, draws, seed)
    ic = daily(data, held, np.nan_to_num(data.x[:, data.features.index("mom_252_21")]))["ic"]
    return {
        "daily_autocorrelation": memory,
        "draws": draws,
        "momentum_ic": float(ic.mean()),
        "random_middle_95_percent": np.quantile(luck, [0.025, 0.975]).tolist(),
        "one_sided_p": (1 + int((luck >= ic.mean()).sum())) / (1 + draws),
    }


def random_portfolios(
    m: MarketPanel, schedule: list, config: PortfolioConfig, memory: float, draws: int, seed: int
) -> list[dict]:
    """Ten random stocks at equal weight, changed about as slowly as the momentum portfolio."""
    rng = np.random.default_rng(seed)
    charges = portfolios.charges(config, config.costs.primary_one_way_bps)
    start, size = schedule[0][1], len(m.security_ids)

    def run(signal: Matrix) -> dict:
        targets = {
            trade: build.equal_slots(
                size, build.ranked(signal[:, t], m.member[:, t] & np.isfinite(m.close[:, t])), 10
            )
            for t, trade in schedule
        }
        used = np.nonzero(np.any([w != 0 for w in targets.values()], axis=0))[0]
        book = simulate(
            m.open[used],
            m.close[used],
            {t: w[used] for t, w in targets.items()},
            charges,
            capital=config.initial_capital,
            start=start,
        )
        years = len(book.equity) / metrics.SESSIONS
        r = book.net_returns
        return {
            "cagr": float((book.equity[-1] / book.capital) ** (1 / years) - 1),
            "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(metrics.SESSIONS)),
        }

    signals = (controls.autoregressive(rng, m.close.shape, memory) for _ in range(draws))
    return [run(s) for s in signals]


def synthetic(dates: list, config: ResearchConfig, params: dict, seeds: int) -> list[dict]:
    """Does the pipeline find a planted effect of known size, and nothing when none exists?"""
    rows = []
    for strength in PLANTED:
        found, best = [], []
        for seed in range(seeds):
            market, signal = controls.synthetic_market(dates, 200, strength=strength, seed=seed)
            data = build_dataset(market, config)
            held = np.concatenate([f.validation for f in windows(data, config)[1]])
            best.append(float(evaluation.rank_ic(signal, data.label.forward)[held].mean()))
            found.append(model_skill(data, config, params))
        rows.append(
            {
                "planted_daily_return_per_unit": strength,
                "markets": seeds,
                "ic_of_the_hidden_signal": float(np.mean(best)),
            }
            | {
                name: {
                    "mean_ic": float(np.mean([f[name]["mean_ic"] for f in found])),
                    "markets_with_t_above_3": sum(f[name]["hac_t"] > 3 for f in found),
                }
                for name in MODELS
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-audit", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/public"))
    parser.add_argument("--publish", type=Path, default=Path("artifacts/public/audit"))
    parser.add_argument("--runs", type=int, default=20, help="repeats of each model control")
    args = parser.parse_args(argv)
    config = load_config("configs/research.yaml")
    portfolio = load_portfolio_config("configs/portfolio.yaml")
    started = time.perf_counter()
    store = args.data_dir / "store" / config.profile
    m = load_market(store, config, before=config.models.holdout_start)
    data = build_dataset(m, config)

    def read(path: str) -> dict:
        return json.loads((args.results / path).read_text(encoding="utf-8"))

    trained = read("models/experiment.json")["models"]
    params = {n: next(r["params"] for r in trained if r["model"] == n) for n in MODELS}
    definition = read("discovery/discovered_expressions.json")["expressions"][0]["definition"]
    chosen = read("portfolio/risk_metrics.json")
    scores = score_members(m, data, config, params, definition)
    folds, seed = windows(data, config)[1], config.seed
    held = np.concatenate([f.validation for f in folds])
    schedule = weekly_schedule(m.dates, int(folds[0].validation[0]))
    # Membership changes every 63 sessions, so a block holds one set of stocks.
    first = int(np.nonzero(m.member.any(axis=0))[0][0])
    blocks = np.maximum(np.arange(len(m.dates)) - first, 0) // BLOCK
    luck = luck_of_momentum(scores[MOMENTUM], data, held, 1000, seed)
    memories = [*MEMORIES.values(), luck["daily_autocorrelation"]]

    with ThreadPoolExecutor(config.compute.threads // config.models.lightgbm.threads) as pool:
        real = model_skill(data, config, params)
        noise = pool.map(
            lambda k: model_skill(
                controls.random_features(data, m.member, memories, seed + k), config, params
            ),
            range(args.runs),
        )
        swapped = pool.map(
            lambda k: model_skill(controls.permuted_labels(data, blocks, seed + k), config, params),
            range(args.runs),
        )
        features, labels = collect(list(noise), real), collect(list(swapped), real)
    lucky = random_portfolios(m, schedule, portfolio, luck["daily_autocorrelation"], 300, seed)
    strategy = chosen["portfolios"][f"{MOMENTUM}|top_10"]

    def place(key: str) -> dict:
        values = np.array([r[key] for r in lucky])
        return {
            "momentum": strategy[key],
            "random_middle_95_percent": np.quantile(values, [0.025, 0.975]).tolist(),
            "random_median": float(np.median(values)),
            "one_sided_p": (1 + int((values >= strategy[key]).sum())) / (1 + len(values)),
        }

    content = {
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "config_sha256": config.fingerprint(),
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "last_session_loaded": str(m.dates[-1]),
        "future_perturbation": future_perturbation(
            m, data, scores, config, portfolio, params, definition
        ),
        "random_features": features,
        "permuted_labels": labels,
        "calibration": calibration(data.label.forward[:, held], data.label.horizon, 400, seed),
        "momentum_against_random_signals": luck,
        "momentum_top_10_against_random_portfolios": {"draws": len(lucky)}
        | {k: place(k) for k in ("cagr", "sharpe")},
        "synthetic_markets_not_real_data": synthetic(m.dates, config, params, 5),
        "run_seconds": round(time.perf_counter() - started, 1),
    }
    args.publish.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    (args.publish / "negative_controls.json").write_text(text, encoding="utf-8")
    (args.publish / "negative_controls_report.md").write_text(render(content), encoding="utf-8")
    print(json.dumps({"run_seconds": content["run_seconds"], "luck": luck}))


if __name__ == "__main__":
    main()
