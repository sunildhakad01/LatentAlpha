"""The single final evaluation: ``latentalpha-holdout``.

``rehearse`` repeats 2011 to 2014 through this code, which must reproduce the published
development results. ``freeze`` records everything that is fixed. ``open`` checks that
nothing has changed since, then loads prices from 2015 for the first and only time. It
refuses to run twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import time
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from latentalpha.backtesting import experiment as portfolios
from latentalpha.backtesting.holdout_report import render
from latentalpha.config import PortfolioConfig, ResearchConfig, load_config, load_portfolio_config
from latentalpha.data import kaggle_us
from latentalpha.data.calendar import sessions as trading_sessions
from latentalpha.data.cli import wrong_volume
from latentalpha.data.store import connect
from latentalpha.data.universe import form_universe
from latentalpha.discovery import expression
from latentalpha.discovery.experiment import H3_LEVEL, H3_MODELS, MARGIN, extend, symbolic_values
from latentalpha.factors import registry
from latentalpha.factors.panel import MarketPanel
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import H1_FDR, H1_MIN_T, load_market, read_market
from latentalpha.factors.transforms import percentile_rank
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.estimators import Spec, starting_parameters
from latentalpha.models.experiment import (
    H2_BASELINES,
    H2_LEVEL,
    PRIMARY_FEATURES,
    TUNED_LIGHTGBM,
    _baselines,
    compare,
    daily,
    feature_sets,
    walk_forward,
    windows,
)
from latentalpha.portfolio.signals import MOMENTUM, score_members
from latentalpha.statistics import inference
from latentalpha.validation import controls

UNTOUCHED, SEEN = "2016_2017", "2015"
# Validation years, and the first date that is not loaded.
PERIODS = {
    SEEN: ((2015,), date(2016, 1, 4)),
    UNTOUCHED: ((2016, 2017), date(2017, 11, 11)),
}
RANDOM_SIGNALS = 1000
CODE = ("src", "configs", "uv.lock", "pyproject.toml")
MANIFEST = Path("artifacts/final_evaluation_manifest.json")
RESULTS = Path("artifacts/public")
MODELS = ("ridge", "elastic_net", *TUNED_LIGHTGBM)


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_choices(results: Path) -> dict:
    """What the development period decided, read from its published results."""
    trained = read(results / "models/experiment.json")
    found = read(results / "discovery/discovered_expressions.json")
    simulated = read(results / "portfolio/risk_metrics.json")
    pooled = pl.read_parquet(results / "factors/factor_statistics.parquet").filter(
        pl.col("sample") == "test_windows", pl.col("horizon") == trained["horizon_sessions"]
    )
    return {
        "strategy": simulated["selected"],
        "model_parameters": {
            name: next(m["params"] for m in trained["models"] if m["model"] == name)
            for name in MODELS
        },
        "symbolic_expressions": {e["id"]: e["definition"] for e in found["expressions"]},
        "short_expression": {
            k: found["short_expression"][k] for k in ("expression", "manual_factor")
        },
        "factor_directions": {
            r["factor_id"]: int(np.sign(r["mean_ic"])) for r in pooled.iter_rows(named=True)
        },
        "earlier_trials": registry_trials(trained, found),
    }


def registry_trials(trained: dict, found: dict) -> int:
    return (
        len(registry.REGISTRY)
        + sum(trained["configurations_tried"].values())
        + found["counts"]["attempted"]
    )


def period_config(config: ResearchConfig, years: tuple[int, ...]) -> ResearchConfig:
    return config.model_copy(
        update={"models": config.models.model_copy(update={"validation_years": years})}
    )


def final_universe(store: Path, config: ResearchConfig) -> pl.DataFrame:
    """Membership to the end of the data. Everything formed earlier must stay as it was."""
    days = trading_sessions(config.data.start, config.data.end)["session_date"].to_list()
    formed = form_universe(
        pl.read_parquet(store / "panel/*/*.parquet", hive_partitioning=False),
        pl.read_parquet(store / "securities.parquet"),
        days,
        config.universe,
        wrong_volume=wrong_volume(),
    )
    known = pl.read_parquet(store / "universe.parquet")
    last = known["formation_date"].max()
    same = [c for c in known.columns if c != "effective_to"]
    early = formed.filter(pl.col("formation_date") <= last)
    order = ["formation_date", "liquidity_rank"]
    if not early.select(same).sort(order).equals(known.select(same).sort(order)):
        raise ValueError("the longer universe disagrees with the frozen one")
    return formed


def load_period(store: Path, config: ResearchConfig, end: date) -> MarketPanel:
    """Holdout prices. Called only by ``open`` after every check has passed."""
    built_from = read(store / "quality_report.json")["config_sha256"]
    if built_from != config.fingerprint():
        raise ValueError("the store was built from another configuration")
    connection = connect(store, holdout_start=end, include_holdout=True)
    longer = final_universe(store, config).to_arrow()
    connection.register("longer", longer)
    connection.execute("create or replace view universe as select * from longer")
    return read_market(connection, config, end)


def factor_test(data: Dataset, folds: list, directions: dict, horizon: int) -> dict:
    """H1 on this period: strong, significant after correction, and same sign as before."""
    held = np.concatenate([f.validation for f in folds])
    fits = [inference.hac_mean(ic[held], horizon) for ic in data.ics]
    q = inference.adjusted_p_values(np.array([f["p"] for f in fits]), "fdr_bh")
    rows = {}
    for name, ic, fit, value in zip(data.features, data.ics, fits, q, strict=True):
        years = [float(np.nanmean(ic[f.validation])) for f in folds]
        rows[name] = {
            "mean_ic": fit["mean"],
            "hac_t": fit["t"],
            "q_bh": float(value),
            "same_sign_as_development": bool(np.sign(fit["mean"]) == directions[name]),
            "passes": bool(
                abs(fit["t"]) > H1_MIN_T
                and value < H1_FDR
                and all(np.sign(y) == directions[name] for y in years)
            ),
        }
    return {
        "factors": rows,
        "passing": [n for n, r in rows.items() if r["passes"]],
        "same_sign": sum(r["same_sign_as_development"] for r in rows.values()),
        "supported": any(r["passes"] for r in rows.values()),
    }


def model_tests(m: MarketPanel, data: Dataset, config: ResearchConfig, choices: dict) -> dict:
    """H2 and H3 with frozen parameters and expressions. Models are refitted each year."""
    folds, horizon = windows(data, config)[1], config.labels.primary_horizon_days
    sets, params = [feature_sets(data, f.train) for f in folds], choices["model_parameters"]
    stop = config.models.early_stopping_days
    manual = [s[PRIMARY_FEATURES] for s in sets]
    specs = {
        "ridge": Spec("ridge", params["ridge"]),
        "elastic_net": Spec("elastic_net", params["elastic_net"]),
        "lgbm_regressor_tuned": Spec(
            "lgbm_regressor", params["lgbm_regressor_tuned"], early_stopping_days=stop
        ),
        "lgbm_ranker_tuned": Spec(
            "lgbm_ranker", params["lgbm_ranker_tuned"], early_stopping_days=stop
        ),
    }
    runs = _baselines(data, folds, sets, config.seed)
    runs += [walk_forward(n, s, data, folds, manual, config) for n, s in specs.items()]

    names = list(choices["symbolic_expressions"])
    hall = [
        SimpleNamespace(tree=expression.parse(text, data.features))
        for text in choices["symbolic_expressions"].values()
    ]
    columns = symbolic_values(m, hall)[:, data.security, data.session].T
    wide, extra = extend(data, columns), len(data.features) + np.arange(len(hall))
    combined = [np.concatenate([c, extra]) for c in manual]
    bases = {
        "elastic_net": specs["elastic_net"],
        "lgbm_regressor": Spec("lgbm_regressor", starting_parameters(config.models.lightgbm)),
    }
    for kind in H3_MODELS:
        for label, chosen in (("manual", manual), ("combined", combined)):
            runs.append(walk_forward(f"{kind}|{label}", bases[kind], wide, folds, chosen, config))

    held = np.concatenate([f.validation for f in folds])
    year = np.concatenate([[f.year] * len(f.validation) for f in folds])
    series = {run.name: daily(data, held, run.scores)["ic"] for run in runs}
    table = {}
    for name, ic in series.items():
        fit = inference.hac_mean(ic, horizon)
        low, high = inference.block_bootstrap_ci(ic, horizon, seed=config.seed)
        table[name] = {"mean_ic": float(ic.mean()), "hac_t": fit["t"], "ci_low": low}
        table[name] |= {"ci_high": high, "sessions": len(ic)}
        table[name]["by_year"] = {str(f.year): float(ic[year == f.year].mean()) for f in folds}

    def against(a: str, b: str, level: float) -> dict:
        found = compare(series[a], series[b], horizon, config.seed, level)
        return {"model": a, "baseline": b} | found

    h2 = [against(a, b, H2_LEVEL) for a in TUNED_LIGHTGBM for b in H2_BASELINES]
    wins = [a for a in TUNED_LIGHTGBM if all(c["ci_low"] > 0 for c in h2 if c["model"] == a)]
    added = [against(f"{k}|combined", f"{k}|manual", H3_LEVEL) for k in H3_MODELS]
    # The rival factor and its direction are the development period's, not this period's best.
    rival = choices["short_expression"]["manual_factor"]
    theirs = np.nan_to_num(data.ics[data.features.index(rival)][held])
    theirs = theirs * choices["factor_directions"][rival]
    k = names.index(choices["short_expression"]["expression"])
    ours = daily(data, held, columns[:, k].astype(float))["ic"]
    short = {"expression": names[k], "manual_factor": rival, "mean_ic": float(ours.mean())}
    short |= {"manual_ic": float(theirs.mean())}
    short |= compare(ours, theirs, horizon, config.seed, 0.95)
    return {
        "models": table,
        "h2": {"comparisons": h2, "winners": wins, "supported": bool(wins)},
        "h3": {
            "comparisons": added,
            "short_expression": short,
            "parts": {
                "added_value": any(c["ci_low"] > 0 for c in added),
                "short_expression_matches": short["ci_low"] > -MARGIN,
            },
        },
        "daily": {"session_date": [data.dates[t] for t in held]} | series,
    }


def strategy_test(result: dict, ic, score, data: Dataset, held, seed: int, draws: int) -> dict:
    """The pass rule for the frozen strategy, written before the holdout was opened."""
    name, horizon = result["selected"], data.label.horizon
    low, high = inference.block_bootstrap_ci(ic, horizon, seed=seed)
    ranks = percentile_rank(score[:, held])
    memory = controls.persistence(ranks)
    luck = controls.random_signal_ics(data.label.forward[:, held], memory, draws, seed)
    p = (1 + int((luck >= ic.mean()).sum())) / (1 + draws)
    active, alpha = (
        result["risk"][name]["active_return"],
        result["attribution"][name]["five_factor_momentum"],
    )
    conditions = {
        "ic_interval_above_zero": low > 0,
        "ic_beats_random_signals": p < 0.025,
        "active_return_interval_above_zero": active["ci_low"] > 0,
        "six_factor_alpha_t_above_two": alpha["alpha_t"] > 2,
    }
    if all(conditions.values()):
        verdict = "confirmed"
    elif ic.mean() < 0 or active["annual"] < 0:
        verdict = "contradicted"
    else:
        verdict = "not confirmed"
    return {
        "strategy": name,
        "verdict": verdict,
        "conditions": conditions,
        "ic": {"mean": float(ic.mean()), "ci_low": low, "ci_high": high},
        "random_signals": {
            "draws": draws,
            "daily_memory": memory,
            "p_value": p,
            "middle_95_percent": np.quantile(luck, [0.025, 0.975]).tolist(),
        },
        "active_return": active,
        "six_factor_alpha": {k: alpha[k] for k in ("alpha_annual", "alpha_t", "alpha_p")},
    }


def evaluate_period(
    m: MarketPanel,
    french_dir: Path,
    config: ResearchConfig,
    portfolio: PortfolioConfig,
    choices: dict,
    years: tuple[int, ...],
    *,
    draws: int = RANDOM_SIGNALS,
) -> dict:
    """Everything reported for one period. ``m`` must end where the period ends."""
    config = period_config(config, years)
    data = build_dataset(m, config)
    folds = windows(data, config)[1]
    held = np.concatenate([f.validation for f in folds])
    expressions = choices["symbolic_expressions"]
    scores = score_members(
        m, data, config, choices["model_parameters"], next(iter(expressions.values()))
    )
    result = portfolios.run_experiment(
        m,
        data,
        scores,
        french_dir,
        config,
        portfolio,
        earlier_trials=choices["earlier_trials"],
        selected=choices["strategy"],
    )
    models = model_tests(m, data, config, choices)
    h4, h5 = result["h4"], result["h5"]
    momentum = h4["by_score"][MOMENTUM]
    ps = {part: momentum[part]["p"] for part in ("regimes", "horizons")}
    record = {
        "sessions": [str(result["dates"][0]), str(result["dates"][-1])],
        "decisions": [str(data.dates[held[0]]), str(data.dates[held[-1]])],
        "training_ends": {str(f.year): str(data.dates[f.train[-1]]) for f in folds},
        "last_session_loaded": str(m.dates[-1]),
        "strategy": strategy_test(
            result, models["daily"][MOMENTUM], scores[MOMENTUM], data, held, config.seed, draws
        ),
        "h1": factor_test(
            data, folds, choices["factor_directions"], config.labels.primary_horizon_days
        ),
        "h2": models["h2"],
        "h3": models["h3"],
        "h4": h4
        | {"parts": {k: p is not None and p < h4["level_per_test"] for k, p in ps.items()}},
        "h5": h5
        | {
            "parts": {
                "costs": h5["net_minus_gross_annual"]["ci_high"] < 0,
                "risk_exposure": h5["supported_by_risk_exposure"],
            }
        },
        "models": models["models"],
        "portfolios": result["risk"],
        "attribution": result["attribution"],
        "cost_sensitivity": [
            {k: row[k] for k in ("portfolio", "one_way_bps", "cagr", "sharpe")}
            for row in result["sweep"]
            if row["portfolio"] == choices["strategy"]
        ],
    }
    return {"record": record, "daily": models["daily"], "result": result}


def answers(record: dict) -> dict[str, dict[str, bool]]:
    """Yes or no for each part of each hypothesis in one holdout period."""
    return {
        "h1": {"factor": record["h1"]["supported"]},
        "h2": {"lightgbm": record["h2"]["supported"]},
        "h3": record["h3"]["parts"],
        "h4": record["h4"]["parts"],
        "h5": record["h5"]["parts"],
    }


def development_answers(results: Path) -> dict[str, dict[str, bool]]:
    trained = read(results / "models/experiment.json")
    found = read(results / "discovery/discovered_expressions.json")["decision"]
    simulated = read(results / "portfolio/risk_metrics.json")
    factors = read(results / "factors/factor_registry.json")["factors"]
    h4 = simulated["h4"]
    momentum = h4["by_score"][MOMENTUM]
    return {
        "h1": {"factor": any(f["h1"]["passes"] for f in factors)},
        "h2": {"lightgbm": trained["decision"]["h2_supported"]},
        "h3": {
            "added_value": any(found["h3_added_value"].values()),
            "short_expression_matches": found["h3_short_expression_matches"],
        },
        "h4": {k: momentum[k]["p"] < h4["level_per_test"] for k in ("regimes", "horizons")},
        "h5": {
            "costs": simulated["h5"]["net_minus_gross_annual"]["ci_high"] < 0,
            "risk_exposure": simulated["h5"]["supported_by_risk_exposure"],
        },
    }


def classify(development: dict[str, bool], holdout: dict[str, bool]) -> str:
    """The protocol's four labels. A part counts as shown only if both periods show it."""
    both = [development[k] and holdout[k] for k in development]
    if all(both):
        return "Supported by observed evidence"
    if any(both):
        return "Partially supported"
    if not any(development.values()) and not any(holdout.values()):
        return "Not supported"
    return "Inconclusive"


def rehearsal_differences(record: dict, results: Path) -> dict[str, float]:
    """Largest gap between a rehearsal and the published development results."""
    trained = {
        m["model"]: m
        for m in pl.read_parquet(results / "models/model_metrics.parquet").iter_rows(named=True)
    }
    found = read(results / "discovery/discovered_expressions.json")
    simulated = read(results / "portfolio/risk_metrics.json")
    explained = read(results / "portfolio/factor_attribution.json")["portfolios"]
    published = {
        (c["a"], c["b"]): c["difference"]
        for c in found["comparisons"]
        if c["purpose"] == "h3_added_value"
    }
    ours = record["h3"]["comparisons"]
    momentum = simulated["h4"]["by_score"][MOMENTUM]
    return {
        "model_ic": max(
            abs(record["models"][n]["mean_ic"] - trained[n]["mean_ic"])
            for n in trained
            if n in record["models"]
        ),
        "h3": max(abs(c["difference"] - published[c["model"], c["baseline"]]) for c in ours),
        "short_expression": abs(
            record["h3"]["short_expression"]["difference"] - found["short_expression"]["difference"]
        ),
        "sharpe": max(
            abs(r["sharpe"] - simulated["portfolios"][n]["sharpe"])
            for n, r in record["portfolios"].items()
        ),
        "alpha": max(
            abs(
                r["five_factor_momentum"]["alpha_annual"]
                - explained[n]["five_factor_momentum"]["alpha_annual"]
            )
            for n, r in record["attribution"].items()
        ),
        "h4": abs(record["h4"]["by_score"][MOMENTUM]["regimes"]["p"] - momentum["regimes"]["p"]),
        "h5": abs(
            record["h5"]["alpha_minus_gross_annual"]["ci_low"]
            - simulated["h5"]["alpha_minus_gross_annual"]["ci_low"]
        ),
    }


def data_hashes(data_dir: Path, profile: str) -> dict[str, str]:
    """Local inputs, which are not published. The panel is hashed as one ordered list."""
    store, french = data_dir / "store" / profile, data_dir / "store/french"
    panel = hashlib.sha256()
    for path in sorted((store / "panel").rglob("*.parquet")):
        panel.update(f"{path.relative_to(store)} {sha256(path)}\n".encode())
    files = {p.name: sha256(p) for p in (store / "universe.parquet", store / "securities.parquet")}
    files |= {f"french/{p.name}": sha256(p) for p in sorted(french.glob("*.parquet"))}
    return {"panel": panel.hexdigest()} | files


def freeze(data_dir: Path, results: Path, config: ResearchConfig, portfolio) -> dict:
    """Every fixed choice, with hashes that ``open`` checks again."""
    earlier = config.model_dump(mode="json")
    published = sorted(p for p in results.rglob("*") if p.is_file() and "holdout" not in p.parts)
    return {
        "status": "frozen before any price from 2015 onwards was used by a model or portfolio",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warning": WARNING.strip("> *"),
        "git_commit": git("rev-parse", "HEAD"),
        "code": {name: git("rev-parse", f"HEAD:{name}") for name in CODE},
        "configuration_sha256": {
            "research": config.fingerprint(),
            "portfolio": portfolio.fingerprint(),
        },
        "dataset": {
            "version": kaggle_us.DATASET_VERSION,
            "source": kaggle_us.PROVENANCE,
            "local_files_sha256": data_hashes(data_dir, config.profile),
        },
        "universe": earlier["universe"]
        | {
            "sessions_counted_as_untraded": {
                k: [str(d) for d in v] for k, v in kaggle_us.WRONG_VOLUME.items()
            }
        },
        "factor_registry": {
            "version": registry.VERSION,
            "factors": [f.id for f in registry.REGISTRY],
        },
        "selected_model": MOMENTUM,
        "choices": frozen_choices(results),
        "development_answers": development_answers(results),
        "portfolio": portfolio.model_dump(mode="json"),
        "execution": {
            "decision": "after the close of the last session of each week",
            "trade": "at the adjusted open of the next session",
            "label": "open to open, five sessions, entry one session after the decision",
            "refits": "each January on all sessions whose label is complete, less a "
            f"{config.validation.embargo_days}-session embargo; parameters unchanged",
        },
        "periods": {
            name: {"years": list(years), "loaded_before": str(end)}
            for name, (years, end) in PERIODS.items()
        },
        "evaluation_metrics": {
            "strategy": "mean daily rank IC with a 95% block bootstrap interval; the same IC "
            f"against {RANDOM_SIGNALS} random signals of equal persistence (p < 2.5%); annual "
            "return above the equal-weight universe with a 95% interval; six-factor alpha (t > 2)",
            "verdict": "confirmed if all four hold in 2016-2017; contradicted if the mean IC or "
            "the active return is negative; otherwise not confirmed",
            "hypotheses": "rules in docs/RESEARCH_PROTOCOL.md, section Holdout",
        },
        "random_seed": config.seed,
        "artifacts_sha256": {str(p.relative_to(results)): sha256(p) for p in published},
    }


def changes_since(manifest: dict, data_dir: Path, results: Path, profile: str) -> list[str]:
    """Anything that differs from the frozen state. Must be empty before opening."""
    found = [
        f"code: {n}" for n, h in manifest["code"].items() if git("rev-parse", f"HEAD:{n}") != h
    ]
    now = data_hashes(data_dir, profile)
    old = manifest["dataset"]["local_files_sha256"]
    found += [f"data: {n}" for n in sorted(now.keys() | old.keys()) if now.get(n) != old.get(n)]
    for name, value in manifest["artifacts_sha256"].items():
        path = results / name
        if not path.exists() or sha256(path) != value:
            found.append(f"artifact: {name}")
    return found


def write(periods: dict, manifest_path: Path, out: Path, run: dict) -> dict:
    """Aggregates only. SPY's curve is its price history rescaled, so it is left out."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = read(manifest_path)
    records = {name: p["record"] for name, p in periods.items()}
    development = manifest["development_answers"]
    holdout = answers(records[UNTOUCHED])
    content = {
        "warning": WARNING.strip("> *"),
        "manifest_sha256": sha256(manifest_path),
        "run": run,
        "hypotheses": {
            h: {
                "development": development[h],
                "holdout_2016_2017": holdout[h],
                "conclusion": classify(development[h], holdout[h]),
            }
            for h in development
        },
        "periods": records,
    }
    content = portfolios._defined(content)
    text = json.dumps(content, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    (out / "holdout_results.json").write_text(text, encoding="utf-8")
    curves, ics = [], []
    for name, p in periods.items():
        label = pl.lit(name).alias("period")
        dates = p["result"]["dates"]
        for (portfolio, bps), book in p["result"]["books"].items():
            if bps == 10 and portfolio != portfolios.SPY:
                curves.append(
                    pl.DataFrame(
                        {
                            "session_date": dates,
                            "net_return": book.net_returns.astype(np.float32),
                            "net_value": (book.equity / book.capital).astype(np.float32),
                        }
                    ).select(label, pl.lit(portfolio).alias("portfolio"), pl.all())
                )
        ics.append(
            pl.DataFrame(p["daily"])
            .unpivot(index="session_date", variable_name="model", value_name="ic")
            .select(label, pl.all().exclude("ic"), pl.col("ic").cast(pl.Float32))
        )
    pl.concat(curves).write_parquet(out / "holdout_curves.parquet", compression="zstd")
    pl.concat(ics).write_parquet(out / "holdout_daily_ic.parquet", compression="zstd")
    (out / "holdout_report.md").write_text(render(content), encoding="utf-8")
    return content


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-holdout", description=__doc__)
    parser.add_argument("action", choices=("rehearse", "freeze", "open"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    config = load_config("configs/research.yaml")
    portfolio = load_portfolio_config("configs/portfolio.yaml")
    store, french = args.data_dir / "store" / config.profile, args.data_dir / "store/french"
    started = time.perf_counter()

    if args.action == "rehearse":
        m = load_market(store, config, before=config.models.holdout_start)
        years = config.models.validation_years
        done = evaluate_period(m, french, config, portfolio, frozen_choices(RESULTS), years)
        gaps = rehearsal_differences(done["record"], RESULTS)
        print(json.dumps({"last_session_loaded": str(m.dates[-1]), "largest_gaps": gaps}, indent=1))
        if max(gaps.values()) > 1e-9:
            parser.error("the holdout code does not reproduce the development results")
        return

    if git("status", "--porcelain"):
        parser.error("commit every change first")
    if args.action == "freeze":
        if (RESULTS / "holdout").exists():
            parser.error("the holdout has been opened: nothing can be frozen any more")
        content = freeze(args.data_dir, RESULTS, config, portfolio)
        MANIFEST.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", "utf-8")
        print(f"wrote {MANIFEST}: commit it before opening the holdout")
        return

    if (RESULTS / "holdout").exists():
        parser.error("the holdout has already been opened. It is opened once")
    if not MANIFEST.exists() or not git("ls-files", str(MANIFEST)):
        parser.error(f"{MANIFEST} must be committed first")
    manifest = read(MANIFEST)
    if changed := changes_since(manifest, args.data_dir, RESULTS, config.profile):
        parser.error("changed since the freeze: " + ", ".join(changed))

    def period(name: str) -> dict:
        years, end = PERIODS[name]
        m = load_period(store, config, end)
        done = evaluate_period(m, french, config, portfolio, manifest["choices"], years)
        # Security-level weights and trades stay on this machine, for independent checks.
        local = args.data_dir / "research" / f"holdout_{name}"
        portfolios.write_local(m, done["result"], portfolio, local)
        return done

    periods = {name: period(name) for name in PERIODS}
    run = {
        "opened_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "run_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }
    content = write(periods, MANIFEST, RESULTS / "holdout", run)
    print(json.dumps({h: v["conclusion"] for h, v in content["hypotheses"].items()}))


if __name__ == "__main__":
    main()
