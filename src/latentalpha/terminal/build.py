"""Prepare the files behind the research terminal: ``latentalpha-terminal``.

Public files hold portfolio aggregates only. Stock-level files are written under the data
directory, which Git ignores, and are read only by a terminal running on the same machine.
No price from 2015 onwards is loaded.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from latentalpha.backtesting import metrics
from latentalpha.backtesting.engine import Ledger, simulate
from latentalpha.backtesting.experiment import SPY, UNIVERSE, Plan, benchmark_plans, charges
from latentalpha.config import (
    PortfolioConfig,
    ResearchConfig,
    TerminalConfig,
    load_config,
    load_portfolio_config,
    load_terminal_config,
)
from latentalpha.data import french
from latentalpha.data.calendar import sessions as trading_sessions
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.explainability.experiment import (
    MAX_GAP,
    MODELS,
    compact,
    dump,
    load_model,
    sha256,
)
from latentalpha.factors import panel, registry
from latentalpha.factors.labels import forward_labels
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.factors.transforms import masked
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.experiment import _git, windows
from latentalpha.portfolio import construction
from latentalpha.portfolio.signals import (
    MOMENTUM,
    SIGNALS,
    member_rows,
    score_members,
    weekly_schedule,
)

SCHEMA = "1.0.0"
DEAR_BPS = 50.0  # the highest cost the terminal offers
FREE_GAP = 5e-4  # largest accepted error of the shortcut for costs, in annual return


def monthly_schedule(dates: list, first: int) -> list[tuple[int, int]]:
    """The first weekly decision, so that both timetables start together, then month-ends."""
    calendar = trading_sessions(dates[0], dates[-1] + timedelta(days=40))["session_date"].to_list()
    if calendar[: len(dates)] != list(dates):
        raise ValueError("dates are not consecutive exchange sessions")
    start = weekly_schedule(dates, first)[0]
    ends = [
        (t, t + 1)
        for t in range(start[0] + 1, len(dates) - 1)
        if calendar[t].month != calendar[t + 1].month
    ]
    return [start, *ends]


def offered(settings: TerminalConfig, config: PortfolioConfig) -> list[tuple[int, str]]:
    """(names, allocation) pairs. A cap that already fixes every weight leaves no choice."""
    return [
        (k, a)
        for k in settings.top_k
        for a in settings.allocations
        if a == "equal" or k * config.max_weight > 1 + 1e-9
    ]


def grid_plans(
    m: MarketPanel,
    score: Matrix,
    schedule: list,
    pairs: list[tuple[int, str]],
    config: PortfolioConfig,
) -> dict[tuple[int, str], Plan]:
    """The rules of the frozen portfolios, for other numbers of names."""
    size, returns = len(m.security_ids), m.returns
    volatility = panel.std(returns, config.volatility_days)
    enough = int(np.ceil(panel.MIN_VALID * config.covariance_days))
    limits = construction.Limits(config.max_weight, (1, 1), (1, 1), config.max_turnover)
    out = {pair: Plan() for pair in pairs}
    for t, trade in schedule:
        eligible = m.member[:, t] & np.isfinite(m.close[:, t])
        order = construction.ranked(score[:, t], eligible)
        known = construction.ranked(score[:, t], eligible & np.isfinite(volatility[:, t]))
        for (k, allocation), plan in out.items():
            weights, status = np.zeros(size), "full"
            if allocation == "equal":
                weights = construction.equal_slots(size, order, k)
            else:
                chosen = known[:k]
                inverse = construction.capped(1 / volatility[chosen, t], 1.0, config.max_weight)
                weights[chosen] = inverse
                if allocation == "minimum_variance":
                    past = returns[chosen, max(t - config.covariance_days + 1, 0) : t + 1]
                    last = next(reversed(plan.targets.values()), np.zeros(size))
                    found = construction.minimum_variance(
                        construction.covariance(past, enough),
                        np.ones(len(chosen)),
                        limits,
                        inverse,
                        previous=last[chosen],
                        exits=np.abs(last).sum() - np.abs(last[chosen]).sum(),
                    )
                    weights[chosen], status = found.weights, found.status
            plan.targets[trade] = weights
            plan.status[status] += 1
    return out


def shortcut(gross: Matrix, traded: Matrix, traded_dear: Matrix, bps: float) -> Matrix:
    """Net returns from cost-free returns and the share of equity traded.

    Costs shrink the trades slightly, so the share is interpolated between a book without
    costs and one at ``DEAR_BPS``. The terminal uses this instead of the engine, so that any
    cost can be chosen without a new simulation. ``studio`` measures the error.
    """
    share = traded + (traded_dear - traded) * bps / DEAR_BPS
    return (1 + gross) * (1 - bps / 1e4 * share) - 1


def annual(returns: Matrix) -> float:
    return float(np.prod(1 + returns) ** (metrics.SESSIONS / len(returns)) - 1)


def studio(
    m: MarketPanel,
    scores: dict[str, Matrix],
    first: int,
    research: ResearchConfig,
    config: PortfolioConfig,
    settings: TerminalConfig,
) -> dict:
    """Simulate the grid without costs, and measure the error of adding costs afterwards."""
    makers = {"weekly": weekly_schedule, "monthly": monthly_schedule}
    schedules = {f: makers[f](m.dates, first) for f in settings.frequencies}
    pairs, start = offered(settings, config), schedules["weekly"][0][1]
    levels = [b for b in config.costs.one_way_bps if 0 < b <= DEAR_BPS]

    def study(job: tuple[str, str]) -> list[dict]:
        signal, frequency = job
        if signal == UNIVERSE:
            everything = {(0, "equal"): benchmark_plans(m, schedules[frequency])}
        else:
            everything = grid_plans(m, scores[signal], schedules[frequency], pairs, config)
        rows = []
        for (k, allocation), plan in everything.items():
            used = np.nonzero(np.any([w != 0 for w in plan.targets.values()], axis=0))[0]

            def run(bps: float, used=used, plan=plan) -> Ledger:
                return simulate(
                    m.open[used],
                    m.close[used],
                    {t: w[used] for t, w in plan.targets.items()},
                    charges(config, bps),
                    capital=config.initial_capital,
                    start=start,
                )

            free, dear = run(0), run(DEAR_BPS)
            gross = free.net_returns
            shares = free.traded / free.before, dear.traded / dear.before
            gap = max(
                abs(annual(shortcut(gross, *shares, b)) - annual(run(b).net_returns))
                for b in levels
            )
            rows.append(
                {
                    "signal": signal,
                    "frequency": frequency,
                    "top_k": k,
                    "allocation": allocation,
                    "gross": gross,
                    "traded": shares[0],
                    "traded_dear": shares[1],
                    "gap": gap,
                    "status": dict(plan.status),
                }
            )
        return rows

    # The universe trades weekly in the published results, so only that one is a benchmark.
    jobs = [(s, f) for s in SIGNALS for f in settings.frequencies] + [(UNIVERSE, "weekly")]
    with threadpool_limits(1), ThreadPoolExecutor(research.compute.threads) as pool:
        books = [b for found in pool.map(study, jobs) for b in found]
    worst = max(b["gap"] for b in books)
    if not worst <= FREE_GAP:
        raise ValueError(f"adding costs afterwards is off by {worst:.2%} a year")
    return {"books": books, "dates": m.dates[start:], "worst_gap": worst}


def published_gap(books: list[dict], curves: pl.DataFrame, config: PortfolioConfig) -> float:
    """Largest difference from the published daily returns, where the settings coincide."""
    published = {n: g for (n,), g in curves.group_by("portfolio", maintain_order=True)}
    cost = config.costs.primary_one_way_bps
    gaps = []
    for b in books:
        if b["frequency"] != "weekly":
            continue
        k, allocation = b["top_k"], b["allocation"]
        name = f"{b['signal']}|top_{k}" if allocation == "equal" else None
        if allocation != "equal" and k == config.risk_adjusted_names:
            name = f"{b['signal']}|{allocation}"
        name = UNIVERSE if b["signal"] == UNIVERSE else name
        if name in published:
            theirs = published[name]["net_return"].to_numpy()
            gaps.append(
                np.abs(shortcut(b["gross"], b["traded"], b["traded_dear"], cost) - theirs).max()
            )
    if not gaps:
        raise ValueError("no portfolio of the grid was published before")
    return float(np.max(gaps))


def concentration(weights: pl.DataFrame) -> pl.DataFrame:
    """How spread out each portfolio was after trading. No security is named."""
    size = pl.col("executed_weight").abs()
    share = size / size.sum()
    return (
        weights.filter(size > 0)
        .group_by("portfolio", "execution_date", maintain_order=True)
        .agg(
            pl.len().cast(pl.Int32).alias("names"),
            size.max().cast(pl.Float32).alias("largest_weight"),
            size.top_k(5).sum().cast(pl.Float32).alias("five_largest"),
            (1 / (share**2).sum()).cast(pl.Float32).alias("effective_names"),
        )
        .sort("portfolio", "execution_date")
    )


def rolling_beta(curves: pl.DataFrame, risk_free: Matrix, days: int) -> pl.DataFrame:
    """Beta to SPY at each month-end. The daily SPY series itself stays unpublished."""
    wide = curves.pivot(on="portfolio", index="session_date", values="net_return").sort(
        "session_date"
    )
    dates, market = wide["session_date"].to_list(), wide[SPY].to_numpy() - risk_free
    ends = [
        t
        for t in range(days - 1, len(dates))
        if t + 1 == len(dates) or dates[t].month != dates[t + 1].month
    ]
    return compact(
        [
            {
                "portfolio": name,
                "session_date": dates[t],
                "beta": metrics.beta(
                    (wide[name].to_numpy() - risk_free)[t - days + 1 : t + 1],
                    market[t - days + 1 : t + 1],
                ),
            }
            for name in wide.columns[1:]
            if name != SPY
            for t in ends
        ]
    )


def stock_level(
    m: MarketPanel,
    data: Dataset,
    records: list[dict],
    models: Path,
    saved: pl.DataFrame,
    symbols: dict[str, str],
    config: ResearchConfig,
) -> dict[str, pl.DataFrame]:
    """Scores, ranks, later returns and contributions of every member at weekly decisions."""
    folds = {f.year: f for f in windows(data, config)[1]}
    first = int(min(f.validation[0] for f in folds.values()))
    weekly = [t for t, _ in weekly_schedule(m.dates, first)]
    wanted = [r for r in records if r["model"] in MODELS]
    table = member_rows(m, data, {f for r in wanted for f in r["features_in_order"]})
    later = {h: forward_labels(m, h).forward for h in config.labels.horizons_days}
    names = np.array([symbols[s] for s in m.security_ids])
    position = {d: t for t, d in enumerate(m.dates)}
    index = {s: i for i, s in enumerate(m.security_ids)}
    st, si = (
        np.array([position[d] for d in saved["session_date"]]),
        np.array([index[s] for s in saved["security_id"]]),
    )

    def decisions(model: str, sessions: list[int], score: Matrix) -> list[pl.DataFrame]:
        """``score`` is (security, session)."""
        frames = []
        for t in sessions:
            order = construction.ranked(score[:, t], m.member[:, t])
            frames.append(
                pl.DataFrame(
                    {
                        "decision_date": [m.dates[t]] * len(order),
                        "model": [model] * len(order),
                        "symbol": names[order],
                        "rank": np.arange(1, len(order) + 1, dtype=np.int32),
                        "score": score[order, t].astype(np.float32),
                    }
                    | {f"return_{h}": r[order, t].astype(np.float32) for h, r in later.items()}
                )
            )
        return frames

    def study(record: dict) -> tuple[list[pl.DataFrame], pl.DataFrame]:
        name, year = record["model"], int(record["validation_window"][0][:4])
        model = load_model(record, models, data, folds[year].train, config)
        sessions = [t for t in weekly if m.dates[t].year == year]
        rows = table.rows(np.array(sessions))
        x = table.x[np.ix_(rows, [data.features.index(f) for f in model.features])]
        score = np.full(m.close.shape, np.nan)
        score[table.security[rows], table.session[rows]] = model.predict(x)
        stored = np.full(m.close.shape, np.nan)
        stored[si, st] = saved[name].to_numpy()
        gap = np.nanmax(np.abs(score[:, sessions] - stored[:, sessions]))
        if not gap <= MAX_GAP:
            raise ValueError(f"{name} {year} does not reproduce its stored scores: {gap}")
        values, base = model.explain(x)
        size = len(model.features)
        parts = pl.DataFrame(
            {
                "decision_date": [m.dates[t] for t in np.repeat(table.session[rows], size)],
                "model": [name] * values.size,
                "symbol": np.repeat(names[table.security[rows]], size),
                "feature": np.tile(model.features, len(rows)),
                "percentile": (x + 0.5).ravel().astype(np.float32),
                "contribution": values.ravel().astype(np.float32),
                "base": np.full(values.size, base, dtype=np.float32),
            }
        )
        return decisions(name, sessions, score), parts

    momentum = next(f for f in registry.REGISTRY if f.id == "mom_252_21")
    ranked = decisions(MOMENTUM, weekly, masked(momentum.compute(m), m.member))
    with ThreadPoolExecutor(config.compute.threads) as pool:
        found = list(pool.map(study, wanted))
    ranked += [f for frames, _ in found for f in frames]
    # A year of prices before the first decision gives the chart some history.
    shown = [t for t in range(max(weekly[0] - metrics.SESSIONS, 0), len(m.dates))]
    prices = pl.concat(
        [
            pl.DataFrame(
                {
                    "symbol": [names[i]] * len(shown),
                    "session_date": [m.dates[t] for t in shown],
                    "close": m.close[i, shown].astype(np.float32),
                }
            ).filter(pl.col("close").is_finite())
            for i in np.nonzero(m.member[:, weekly].any(axis=1))[0]
        ]
    )
    return {
        "decisions": pl.concat(ranked).sort("model", "decision_date", "rank"),
        "contributions": pl.concat([p for _, p in found]).sort("symbol", "model", "decision_date"),
        "prices": prices.sort("symbol", "session_date"),
    }


def commits(public: Path) -> dict[str, str | None]:
    """The commit that produced each group of public files, where it was recorded."""
    out = {}
    for record in sorted(public.glob("*/*.json")):
        content = json.loads(record.read_text(encoding="utf-8"))
        if isinstance(content, dict):
            found = content.get("git_commit") or content.get("run", {}).get("git_commit")
            if found:
                out[record.parent.name] = found
    return out


def manifest(root: Path, origin: dict) -> dict:
    """Every file the terminal reads, with its size, checksum and producing commit."""
    produced = commits(root / "public")
    files = sorted(
        p
        for p in root.rglob("*")
        if p.suffix in (".json", ".parquet") and p.name != "terminal_manifest.json"
    )
    return origin | {
        "schema_version": SCHEMA,
        "files": {
            str(p.relative_to(root)): {
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
                "git_commit": produced.get(p.parent.name),
            }
            for p in files
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-terminal", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--manifest-only", action="store_true", help="refresh the checksums and nothing else"
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    research = load_config("configs/research.yaml")
    config = load_portfolio_config("configs/portfolio.yaml")
    settings = load_terminal_config("configs/terminal.yaml")
    public = args.artifacts / "public"
    out = public / "terminal"
    out.mkdir(parents=True, exist_ok=True)
    origin = {
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "registry_version": registry.VERSION,
        "config_sha256": research.fingerprint(),
        "portfolio_config_sha256": config.fingerprint(),
        "terminal_config_sha256": settings.fingerprint(),
    }
    if args.manifest_only:
        dump(out / "terminal_manifest.json", manifest(args.artifacts, origin))
        return

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--", "src", "configs"))

    def read(name: str) -> dict:
        return json.loads((public / name).read_text(encoding="utf-8"))

    trained, found = read("models/experiment.json"), read("discovery/discovered_expressions.json")
    if {trained["config_sha256"], found["config_sha256"]} != {research.fingerprint()}:
        parser.error("the published models or expressions come from another configuration")
    store = args.data_dir / "store" / research.profile
    local = args.data_dir / "research" / research.profile
    m = load_market(store, research, before=research.models.holdout_start)
    data = build_dataset(m, research)
    params = {
        n: next(r["params"] for r in trained["models"] if r["model"] == n)
        for n in ("ridge", "lgbm_regressor_tuned")
    }
    scores = score_members(m, data, research, params, found["expressions"][0]["definition"])
    first = int(windows(data, research)[1][0].validation[0])
    grid = studio(m, scores, first, research, config, settings)
    gap = published_gap(
        grid["books"], pl.read_parquet(public / "portfolio/equity_curves.parquet"), config
    )
    if not gap <= 1e-4:
        raise ValueError(f"the grid does not reproduce the published portfolios: {gap}")

    keys = ("signal", "frequency", "top_k", "allocation")
    pl.concat(
        [
            pl.DataFrame(
                {
                    "session_date": grid["dates"],
                    "gross_return": b["gross"].astype(np.float32),
                    "traded_share": b["traded"].astype(np.float32),
                    "traded_share_50bps": b["traded_dear"].astype(np.float32),
                }
            ).select(*(pl.lit(b[k]).alias(k) for k in keys), pl.all())
            for b in grid["books"]
        ]
    ).with_columns(pl.col("top_k").cast(pl.Int32)).write_parquet(
        out / "studio_returns.parquet",
        compression="zstd",
        compression_level=19,
        row_group_size=len(grid["dates"]) * 10,
    )
    concentration(pl.read_parquet(local / "portfolio_weights.parquet")).write_parquet(
        out / "concentration.parquet", compression="zstd"
    )
    curves = pl.read_parquet(local / "equity_curves.parquet")
    days = curves["session_date"].unique().sort().to_list()
    risk_free = french.aligned(args.data_dir / "store/french", "ff3_daily", days)["rf"].to_numpy()
    rolling_beta(curves, risk_free, settings.rolling_beta_days).write_parquet(
        out / "rolling_beta.parquet", compression="zstd"
    )

    securities = pl.read_parquet(store / "securities.parquet", columns=["security_id", "symbol"])
    frames = stock_level(
        m,
        data,
        trained["models"],
        local / "models",
        pl.read_parquet(local / "oof_predictions.parquet"),
        dict(securities.iter_rows()),
        research,
    )
    private = args.data_dir / "terminal"
    private.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.write_parquet(private / f"{name}.parquet", compression="zstd", row_group_size=50_000)
    dump(private / "stock_level.json", origin | {"schema_version": SCHEMA, "git_commit": commit})

    simulated = [b for b in grid["books"] if b["signal"] != UNIVERSE]
    dump(
        out / "terminal.json",
        origin
        | {
            "schema_version": SCHEMA,
            "git_commit": commit,
            "uncommitted_changes": dirty,
            "purpose": "exploration on the development window; not part of any conclusion",
            "settings": settings.model_dump(mode="json"),
            "window": [str(grid["dates"][0]), str(grid["dates"][-1])],
            "portfolios_simulated": len(simulated),
            "of_which_published_before": len(SIGNALS) * (len(config.long_only_names) + 2),
            "fallback_weights_used": sum(
                n for b in simulated for s, n in b["status"].items() if s not in ("full", "optimal")
            ),
            "largest_cost_shortcut_error_a_year": grid["worst_gap"],
            "largest_daily_gap_to_published": gap,
            "run": {
                "run_seconds": round(time.perf_counter() - started, 1),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                "last_session_loaded": str(m.dates[-1]),
            },
        },
    )
    dump(out / "terminal_manifest.json", manifest(args.artifacts, origin))
    print((out / "terminal.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
