"""Turn scores into portfolios and simulate them: ``latentalpha-backtest``.

Rules, costs and the choice of strategy were fixed in docs/RESEARCH_PROTOCOL.md before the
first simulation. Prices from 2015 onwards are never loaded.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from latentalpha.backtesting import attribution, metrics
from latentalpha.backtesting.engine import Charges, Ledger, simulate
from latentalpha.backtesting.report import render
from latentalpha.config import PortfolioConfig, ResearchConfig, load_config, load_portfolio_config
from latentalpha.data import french
from latentalpha.data.kaggle_us import DATASET_VERSION, DIVIDENDS_REFLECTED_FROM
from latentalpha.factors import panel, registry
from latentalpha.factors.labels import forward_labels
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.report import WARNING
from latentalpha.factors.research import load_market
from latentalpha.models.dataset import Dataset, build_dataset
from latentalpha.models.experiment import _git, split_manifest, windows
from latentalpha.portfolio import construction as build
from latentalpha.portfolio.signals import MOMENTUM, SIGNALS, score_members, weekly_schedule
from latentalpha.statistics import evaluation, inference, overfitting, regimes

LONG_ONLY = ("top_10", "top_20", "inverse_volatility", "minimum_variance")
LONG_SHORT = ("long_short", "long_short_beta_neutral")
UNIVERSE, SPY = "universe_equal_weight", "spy"
BETA_LIMIT = 0.01
REGIME_DAYS = 63
# Two tests share 5%. On simulated overlapping noise these tests reject about twice to three
# times as often as their nominal level, so 1% is used to keep each near 2.5%.
H4_LEVEL = 0.01


@dataclass
class Plan:
    """Target weights per execution session, with how they were made."""

    targets: dict[int, Matrix] = field(default_factory=dict)
    status: Counter = field(default_factory=Counter)
    ex_ante_beta: list[float] = field(default_factory=list)


def plans(m: MarketPanel, score: Matrix, schedule: list, config: PortfolioConfig) -> dict:
    """Six portfolios for one score. Every input is dated at or before the decision."""
    size = len(m.security_ids)
    returns = m.returns
    volatility = panel.std(returns, config.volatility_days)
    joint, _, variance = panel.covariance(returns, m.market_returns, config.beta_days)
    betas = joint / variance
    enough = int(np.ceil(panel.MIN_VALID * config.covariance_days))
    out = {name: Plan() for name in (*LONG_ONLY, *LONG_SHORT)}
    names, n = config.risk_adjusted_names, config.long_short_names
    lengths = dict(zip(LONG_ONLY[:2], config.long_only_names, strict=True))

    def risk(chosen: Matrix, t: int) -> Matrix | None:
        window = returns[chosen, max(t - config.covariance_days + 1, 0) : t + 1]
        return build.covariance(window, enough)

    def spread(chosen: Matrix, weights: Matrix) -> Matrix:
        full = np.zeros(size)
        full[chosen] = weights
        return full

    for t, trade in schedule:
        eligible = m.member[:, t] & np.isfinite(m.close[:, t])
        order = build.ranked(score[:, t], eligible)

        def record(name: str, weights: Matrix, status: str, trade=trade, t=t) -> None:
            plan = out[name]
            plan.targets[trade] = weights
            plan.status[status] += 1
            held = weights != 0
            plan.ex_ante_beta.append(float(weights[held] @ np.nan_to_num(betas[held, t], nan=1.0)))

        for name, slots in lengths.items():
            short_of = len(order) < slots
            record(name, build.equal_slots(size, order, slots), "cash held" if short_of else "full")

        measured = build.ranked(score[:, t], eligible & np.isfinite(volatility[:, t]))[:names]
        inverse = build.capped(1 / volatility[measured, t], 1.0, config.max_weight)
        record("inverse_volatility", spread(measured, inverse), "full")

        def optimise(name, chosen, sides, limits, fallback, betas_=None, trade=trade, t=t) -> None:
            last = next(reversed(out[name].targets.values()), np.zeros(size))
            dropped = np.abs(last).sum() - np.abs(last[chosen]).sum()
            found = build.minimum_variance(
                risk(chosen, t),
                sides,
                limits,
                fallback,
                previous=last[chosen],
                exits=dropped,
                betas=betas_,
            )
            record(name, spread(chosen, found.weights), found.status, trade, t)

        limits = build.Limits(config.max_weight, (1, 1), (1, 1), config.max_turnover)
        optimise("minimum_variance", measured, np.ones(len(measured)), limits, inverse)

        simple = build.long_short(size, order, n, config.long_exposure, config.short_exposure)
        record("long_short", simple, "full" if len(order) >= 2 * n else "fewer names")
        chosen = np.nonzero(simple)[0]
        gross = config.long_exposure + config.short_exposure
        net = config.long_exposure - config.short_exposure
        limits = build.Limits(
            config.max_weight, (gross, gross), (net, net), config.max_turnover, BETA_LIMIT
        )
        optimise(
            "long_short_beta_neutral",
            chosen,
            np.sign(simple[chosen]),
            limits,
            simple[chosen],
            betas[chosen, t],
        )
    return out


def benchmark_plans(m: MarketPanel, schedule: list) -> Plan:
    """Every eligible member at the same weight, reset weekly."""
    plan = Plan()
    for t, trade in schedule:
        eligible = m.member[:, t] & np.isfinite(m.close[:, t])
        plan.targets[trade] = eligible / max(eligible.sum(), 1)
        plan.status["full"] += 1
    return plan


def charges(config: PortfolioConfig, bps: float) -> Charges:
    return Charges(
        one_way=bps / 1e4,
        borrow=config.borrow_rate,
        financing=config.financing_rate,
        cash=config.cash_rate,
        sessions_per_year=config.sessions_per_year,
    )


def run_books(m: MarketPanel, everything: dict[str, Plan], config: PortfolioConfig) -> dict:
    """A ledger for every (portfolio, cost level), all over the same sessions."""
    start = min(min(p.targets) for p in everything.values())
    books = {}
    for name, plan in everything.items():
        used = np.nonzero(np.any([w != 0 for w in plan.targets.values()], axis=0))[0]
        targets = {t: w[used] for t, w in plan.targets.items()}
        for bps in config.costs.one_way_bps:
            books[name, bps] = simulate(
                m.open[used],
                m.close[used],
                targets,
                charges(config, bps),
                capital=config.initial_capital,
                start=start,
                keep_fills=bps == config.costs.primary_one_way_bps,
            )
        books[name, "securities"] = used
    for bps in config.costs.one_way_bps:
        books[SPY, bps] = simulate(
            m.market_open[None, :],
            m.market_close[None, :],
            {start: np.ones(1)},
            charges(config, bps),
            capital=config.initial_capital,
            start=start,
        )
    return books


def book_costs(book: Ledger) -> dict:
    years = len(book.equity) / metrics.SESSIONS
    share = np.divide(book.traded, book.before, np.zeros_like(book.traded), where=book.before > 0)
    exposure = np.where(book.equity > 0, book.equity, np.nan)
    return {
        "annual_turnover": float(share.sum() / 2 / years),
        "transaction_costs": float(book.costs.sum()),
        "transaction_costs_share_of_capital": float(book.costs.sum() / book.capital),
        "borrowing_costs": float(book.borrow.sum()),
        "financing_costs": float(book.financing.sum()),
        "average_gross_exposure": float(
            np.nanmean((book.long_value + book.short_value) / exposure)
        ),
        "average_net_exposure": float(np.nanmean((book.long_value - book.short_value) / exposure)),
        "largest_absolute_net_exposure": float(
            np.nanmax(np.abs(book.long_value - book.short_value) / exposure)
        ),
        "stale_valuations": int(book.stale.sum()),
        "insolvent": book.insolvent is not None,
    }


def choose(risk: dict[str, dict]) -> str:
    """The protocol's rule: the long-only momentum portfolio with the best net Sharpe ratio."""
    options = [f"{MOMENTUM}|{c}" for c in LONG_ONLY]
    return max(options, key=lambda n: -np.inf if risk[n]["sharpe"] is None else risk[n]["sharpe"])


def test_h4(
    m: MarketPanel, data: Dataset, scores: dict, research: ResearchConfig, horizons: tuple
) -> dict:
    """Both H4 tests for each score, on the validation sessions."""
    folds = windows(data, research)[1]
    sessions = np.concatenate([f.validation for f in folds])
    volatility = panel.std(panel.change(m.market_close[None, :], 1), REGIME_DAYS)[0]
    turbulent = np.concatenate(
        [volatility[f.validation] > np.nanmedian(volatility[f.train]) for f in folds]
    )
    returns = {h: forward_labels(m, h).forward for h in horizons}
    out = {}
    for name, score in scores.items():
        ics = {h: evaluation.rank_ic(score, r)[sessions] for h, r in returns.items()}
        first = research.labels.primary_horizon_days
        out[name] = {
            "regimes": regimes.regime_test(ics[first], turbulent, first),
            "horizons": regimes.horizon_test(ics),
        }
    candidate = out[MOMENTUM]
    ps = [candidate["regimes"]["p"], candidate["horizons"]["p"]]
    supported = any(p is not None and p < H4_LEVEL for p in ps)
    return {"level_per_test": H4_LEVEL, "supported": supported, "by_score": out}


def run_experiment(
    m: MarketPanel,
    data: Dataset,
    scores: dict[str, Matrix],
    factor_dir: Path,
    research: ResearchConfig,
    config: PortfolioConfig,
    *,
    earlier_trials: int,
    selected: str | None = None,
) -> dict:
    """Simulate everything. ``selected`` fixes the strategy instead of choosing it here."""
    folds, primary = windows(data, research)[1], config.costs.primary_one_way_bps
    schedule = weekly_schedule(m.dates, int(folds[0].validation[0]))
    signals = [s for s in SIGNALS if s in scores]
    with threadpool_limits(1), ThreadPoolExecutor(research.compute.threads) as pool:
        made = pool.map(lambda s: plans(m, scores[s], schedule, config), signals)
        everything = {
            f"{s}|{c}": plan
            for s, group in zip(signals, made, strict=True)
            for c, plan in group.items()
        }
    tried = list(everything)
    everything[UNIVERSE] = benchmark_plans(m, schedule)
    books = run_books(m, everything, config)

    start = schedule[0][1]
    dates = m.dates[start:]
    three = french.aligned(factor_dir, "ff3_daily", dates)
    risk_free = three["rf"].to_numpy()
    names = [*tried, UNIVERSE, SPY]

    def measure(name: str, bps: float) -> dict:
        return metrics.summarise(
            books[name, bps].net_returns,
            risk_free,
            market=books[SPY, bps].net_returns,
            benchmark=None if name == UNIVERSE else books[UNIVERSE, bps].net_returns,
        ) | book_costs(books[name, bps])

    sweep = [
        {"portfolio": n, "one_way_bps": float(b)} | measure(n, b)
        for n in names
        for b in config.costs.one_way_bps
    ]
    risk = {
        r["portfolio"]: {k: v for k, v in r.items() if k not in ("portfolio", "one_way_bps")}
        for r in sweep
        if r["one_way_bps"] == primary
    }

    # Is any portfolio reliably better than holding the whole universe?
    base = books[UNIVERSE, primary].net_returns
    horizon = research.labels.primary_horizon_days
    active = {n: books[n, primary].net_returns - base for n in tried}
    fits = {n: inference.hac_mean(a, horizon) for n, a in active.items()}
    q = inference.adjusted_p_values(np.array([fits[n]["p"] for n in tried]), "fdr_bh")
    for name, value in zip(tried, q, strict=True):
        low, high = inference.block_bootstrap_ci(active[name], horizon, seed=research.seed)
        risk[name]["active_return"] = {
            "annual": fits[name]["mean"] * metrics.SESSIONS,
            "hac_t": fits[name]["t"],
            "q_bh": float(value),
            "ci_low": low * metrics.SESSIONS,
            "ci_high": high * metrics.SESSIONS,
        }
        traded = risk[name]["annual_turnover"] - risk[UNIVERSE]["annual_turnover"]
        free = (books[name, 0].net_returns - books[UNIVERSE, 0].net_returns).mean()
        gain = free * metrics.SESSIONS
        # Turnover counts one side; costs are paid on both.
        risk[name]["break_even_bps"] = gain / (2 * traded) * 1e4 if traded > 0 else None
        risk[name]["ex_ante_beta"] = float(np.mean(everything[name].ex_ante_beta))
        risk[name]["construction"] = dict(everything[name].status)

    # Attribution starts when the prices include dividends, as the factors always do.
    later = np.array([d >= DIVIDENDS_REFLECTED_FROM for d in dates])
    after = [d for d, keep in zip(dates, later, strict=True) if keep]
    five = french.aligned(factor_dir, "ff5_daily", after).join(
        french.aligned(factor_dir, "mom_daily", after), on="session_date", maintain_order="left"
    )
    tables = {
        "three_factor": (attribution.THREE_FACTORS, three.filter(pl.Series(later))),
        "five_factor_momentum": (attribution.SIX_FACTORS, five),
    }
    explained = {}
    for name in names:
        excess = (books[name, primary].net_returns - risk_free)[later]
        explained[name] = {
            label: attribution.regress(excess, table.select(columns).to_numpy(), columns)
            for label, (columns, table) in tables.items()
        }
    for label in tables:
        ps = np.array([explained[n][label]["alpha_p"] for n in tried])
        for name, value in zip(tried, inference.adjusted_p_values(ps, "fdr_bh"), strict=True):
            explained[name][label]["alpha_q_bh"] = float(value)

    selected = selected or choose(risk)
    chosen = books[selected, primary]
    cost_gap = chosen.net_returns - chosen.gross_returns
    low, high = inference.block_bootstrap_ci(cost_gap, horizon, seed=research.seed)
    shortfall = attribution.alpha_shortfall(
        (chosen.net_returns - risk_free)[later],
        (chosen.gross_returns - risk_free)[later],
        five.select(attribution.SIX_FACTORS).to_numpy(),
        seed=research.seed,
    )
    h5 = {
        "net_minus_gross_annual": {
            "difference": float(cost_gap.mean() * metrics.SESSIONS),
            "ci_low": low * metrics.SESSIONS,
            "ci_high": high * metrics.SESSIONS,
        },
        "alpha_minus_gross_annual": shortfall,
        "supported": high < 0 or shortfall["ci_high"] < 0,
        "supported_by_risk_exposure": shortfall["ci_high"] < 0,
    }
    table = np.column_stack([active[n] for n in tried])
    luck = {
        "pbo_sharpe": overfitting.probability_of_overfitting(
            np.column_stack([books[n, primary].net_returns - risk_free for n in tried])
        ),
        "pbo_active_return": overfitting.probability_of_overfitting(table),
        "deflated_active_sharpe": [
            overfitting.deflated_sharpe(
                active[selected], table.mean(axis=0) / table.std(axis=0, ddof=1), trials
            )
            for trials in (len(tried), len(tried) + earlier_trials)
        ],
    }
    return {
        "schedule": schedule,
        "dates": dates,
        "plans": everything,
        "books": books,
        "names": names,
        "tried": tried,
        "risk": risk,
        "sweep": sweep,
        "attribution": explained,
        "attribution_window": [str(after[0]), str(after[-1])],
        "selected": selected,
        "h4": test_h4(m, data, scores, research, research.labels.horizons_days),
        "h5": h5,
        "overfitting": luck,
    }


def _defined(value):
    """Replace NaN by None throughout, because JSON has no NaN."""
    if isinstance(value, dict):
        return {k: _defined(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_defined(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def curves(result: dict, bps: float) -> pl.DataFrame:
    frames = []
    for name in result["names"]:
        b: Ledger = result["books"][name, bps]
        frames.append(
            pl.DataFrame(
                {
                    "session_date": result["dates"],
                    "net_return": b.net_returns,
                    "gross_return": b.gross_returns,
                    "portfolio_value": b.equity,
                    "cash": b.cash,
                    "long_value": b.long_value,
                    "short_value": b.short_value,
                    "traded_notional": b.traded,
                    "transaction_costs": b.costs,
                    "borrowing_costs": b.borrow,
                    "financing_costs": b.financing,
                    "cash_interest": b.interest,
                }
            ).select(pl.lit(name).alias("portfolio"), pl.all())
        )
    return pl.concat(frames)


def write_local(m: MarketPanel, result: dict, config: PortfolioConfig, out: Path) -> None:
    """Security-level weights and trades. These stay on this machine."""
    out.mkdir(parents=True, exist_ok=True)
    primary = config.costs.primary_one_way_bps
    decided = {trade: t for t, trade in result["schedule"]}
    weights, trades = [], []
    for name, plan in result["plans"].items():
        used = result["books"][name, "securities"]
        ids = np.array(m.security_ids)[used]
        for fill in result["books"][name, primary].fills:
            target = plan.targets[fill.session][used]
            common = {
                "portfolio": name,
                "decision_date": m.dates[decided[fill.session]],
                "execution_date": m.dates[fill.session],
            }
            keep = (target != 0) | (np.abs(fill.weight) > 0)
            weights.append(
                pl.DataFrame(
                    {
                        "security_id": ids[keep],
                        "target_weight": target[keep],
                        "executed_weight": fill.weight[keep],
                    }
                ).with_columns(**{k: pl.lit(v) for k, v in common.items()})
            )
            keep = (fill.quantity != 0) | fill.unfilled
            trades.append(
                pl.DataFrame(
                    {
                        "security_id": ids[keep],
                        "side": np.sign(fill.notional[keep]).astype(int),
                        "research_quantity": fill.quantity[keep],
                        "adjusted_open_proxy": np.where(fill.unfilled, np.nan, fill.price)[keep],
                        "notional": fill.notional[keep],
                        "cost": fill.cost[keep],
                        "filled": ~fill.unfilled[keep],
                    }
                ).with_columns(**{k: pl.lit(v) for k, v in common.items()})
            )
    pl.concat(weights).write_parquet(out / "portfolio_weights.parquet", compression="zstd")
    pl.concat(trades).write_parquet(out / "trades.parquet", compression="zstd")
    curves(result, primary).write_parquet(out / "equity_curves.parquet", compression="zstd")


def write_public(
    result: dict, research: ResearchConfig, config: PortfolioConfig, out: Path, run: dict
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    primary = config.costs.primary_one_way_bps
    # A buy-and-hold SPY curve is SPY's price history rescaled, so it is not published.
    curves(result, primary).filter(pl.col("portfolio") != SPY).select(
        "portfolio",
        "session_date",
        pl.col("net_return", "gross_return").cast(pl.Float32),
        (pl.col("portfolio_value") / config.initial_capital).cast(pl.Float32).alias("net_value"),
    ).write_parquet(out / "equity_curves.parquet", compression="zstd", compression_level=19)
    pl.DataFrame(result["sweep"], infer_schema_length=None).write_parquet(
        out / "cost_sensitivity.parquet"
    )
    origin = {
        "warning": WARNING.strip("> *"),
        "dataset_version": DATASET_VERSION,
        "registry_version": registry.VERSION,
        "config_sha256": research.fingerprint(),
        "portfolio_config_sha256": config.fingerprint(),
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src", "configs")),
        "return_type": "adjusted_price_research_return",
    }
    record = origin | {
        "window": [str(result["dates"][0]), str(result["dates"][-1])],
        "rebalances": len(result["schedule"]),
        "settings": config.model_dump(mode="json"),
        "conventions": {
            "annualisation": "252 sessions; means x 252, deviations x sqrt(252)",
            "turnover": "half of all notional traded, as a share of equity, per year",
            "var_cvar": "daily, historical, 95%, positive numbers are losses",
            "beta": "against SPY, in excess of the risk-free rate",
            "information_ratio": "against the equal-weight universe",
            "gross_return": "net return with trading, borrowing and financing charges added back",
            "undefined": "null",
        },
        "selected": result["selected"],
        "configurations_simulated": len(result["tried"]),
        "h4": result["h4"],
        "h5": result["h5"],
        "overfitting": result["overfitting"],
        "performance": run,
        "portfolios": result["risk"],
    }
    explained = origin | {
        "window": result["attribution_window"],
        "note": "Alpha is an in-sample regression intercept, not a forecast.",
        "portfolios": result["attribution"],
    }
    for name, content in (("risk_metrics", record), ("factor_attribution", explained)):
        text = json.dumps(_defined(content), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
        (out / f"{name}.json").write_text(text, encoding="utf-8")
    (out / "portfolio_report.md").write_text(render(record, explained, result), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-backtest", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    parser.add_argument("--portfolio", type=Path, default=Path("configs/portfolio.yaml"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/public"))
    parser.add_argument("--publish", type=Path, help="write aggregates and the report here")
    parser.add_argument(
        "--without-symbolic", action="store_true", help="when no expressions were searched"
    )
    args = parser.parse_args(argv)
    research, config = load_config(args.config), load_portfolio_config(args.portfolio)
    started = time.perf_counter()
    m = load_market(
        args.data_dir / "store" / research.profile, research, before=research.models.holdout_start
    )
    data = build_dataset(m, research)

    def read(path: str) -> dict:
        return json.loads((args.results / path).read_text(encoding="utf-8"))

    if read("models/split_manifest.json") != split_manifest(data, research):
        parser.error("the split manifest differs from the one used for the models")
    trained = read("models/experiment.json")
    definition, attempted = None, 0
    if not args.without_symbolic:
        found = read("discovery/discovered_expressions.json")
        if found["config_sha256"] != research.fingerprint():
            parser.error("the expressions come from another configuration")
        definition, attempted = found["expressions"][0]["definition"], found["counts"]["attempted"]
    params = {
        r["model"]: r["params"]
        for r in reversed(trained["models"])
        if r["model"] in ("ridge", "lgbm_regressor_tuned")
    }
    scores = score_members(m, data, research, params, definition)
    earlier = (
        research.factors.initial_count + sum(trained["configurations_tried"].values()) + attempted
    )
    result = run_experiment(
        m,
        data,
        scores,
        args.data_dir / "store" / "french",
        research,
        config,
        earlier_trials=earlier,
    )
    local = args.data_dir / "research" / research.profile
    write_local(m, result, config, local)
    run = {
        "run_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "last_session_loaded": str(m.dates[-1]),
    }
    write_public(result, research, config, args.publish or local / "portfolio_aggregates", run)
    summary = {"selected": result["selected"], "h4": result["h4"]["supported"]}
    print(json.dumps(run | summary | {"h5": result["h5"]["supported"]}))


if __name__ == "__main__":
    main()
