"""Figures written by hand in the documentation must equal the published results."""

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from latentalpha.statistics.overfitting import deflated_sharpe

ROOT = Path(__file__).parents[2]
PUBLIC = ROOT / "artifacts/public"
STRATEGY, UNIVERSE = "momentum_12_1|top_10", "universe_equal_weight"
PERIODS = ("development", "2015", "2016_2017")


def read(name: str) -> dict:
    return json.loads((PUBLIC / name).read_text(encoding="utf-8"))


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def row(document: str, label: str) -> list[str]:
    """Cells after the label in the only table row that starts with it."""
    found = re.findall(rf"^\| {re.escape(label)} \|(.*)\|$", document, re.M)
    assert len(found) == 1, f"{label}: {len(found)} rows"
    return [cell.strip(" *") for cell in found[0].split("|")]


@pytest.fixture(scope="module")
def periods() -> dict:
    held = read("holdout/holdout_results.json")["periods"]
    risk = read("portfolio/risk_metrics.json")["portfolios"]
    explained = read("portfolio/factor_attribution.json")["portfolios"]
    return {"development": {"portfolios": risk, "attribution": explained}} | held


def test_strategy_table_in_the_experiment_results(periods):
    document = text("docs/EXPERIMENT_RESULTS.md")
    books = [periods[p]["portfolios"] for p in PERIODS]

    def percent(values):
        return [f"{100 * v:.1f}%" for v in values]

    assert row(document, "Total return") == percent(b[STRATEGY]["cumulative_return"] for b in books)
    for label, name in (("Universe, same period", UNIVERSE), ("SPY, same period", "spy")):
        assert row(document, label) == percent(b[name]["cumulative_return"] for b in books)
    active = [b[STRATEGY]["active_return"]["annual"] for b in books]
    assert row(document, "Return above universe, a year") == percent(active)
    assert row(document, "Maximum drawdown") == percent(b[STRATEGY]["max_drawdown"] for b in books)
    for label, name in (("Sharpe ratio", STRATEGY), ("Sharpe ratio, universe", UNIVERSE)):
        assert row(document, label) == [f"{b[name]['sharpe']:.2f}" for b in books]
    alphas = [periods[p]["attribution"][STRATEGY]["five_factor_momentum"] for p in PERIODS]
    assert row(document, "Six-factor alpha, a year (t)") == [
        f"{100 * a['alpha_annual']:.1f}% ({a['alpha_t']:.2f})" for a in alphas
    ]


def test_cost_table_in_the_experiment_results(periods):
    document = text("docs/EXPERIMENT_RESULTS.md")
    held = periods["2016_2017"]["cost_sensitivity"]
    sweep = pl.read_parquet(PUBLIC / "portfolio/cost_sensitivity.parquet")
    for item in held:
        bps = item["one_way_bps"]
        ours = sweep.filter(pl.col("portfolio") == STRATEGY, pl.col("one_way_bps") == bps)
        assert row(document, f"{bps:.0f} bps") == [
            f"{100 * ours['cagr'].item():.1f}%",
            f"{ours['sharpe'].item():.2f}",
            f"{100 * item['cagr']:.1f}%",
            f"{item['sharpe']:.2f}",
        ]


def test_model_table_in_the_model_card(periods):
    document = text("docs/MODEL_CARD.md")
    ours = {
        r["model"]: r
        for r in pl.read_parquet(PUBLIC / "models/model_metrics.parquet").iter_rows(named=True)
    }
    held = periods["2016_2017"]["models"]
    for label, name in (
        ("12-1 month momentum", "momentum_12_1"),
        ("Ridge", "ridge"),
        ("Elastic Net", "elastic_net"),
        ("LightGBM regression, tuned", "lgbm_regressor_tuned"),
        ("LightGBM LambdaRank, tuned", "lgbm_ranker_tuned"),
    ):
        expected = []
        for r in (ours[name], held[name]):
            expected += [f"{r['mean_ic']:.4f}", f"{r['ci_low']:.3f} to {r['ci_high']:.3f}"]
        assert row(document, label) == expected


def test_every_configuration_is_counted():
    """Tuning trials are not the only models that were scored on the comparison years."""
    trained = read("models/experiment.json")
    models = set(pl.read_parquet(PUBLIC / "models/model_metrics.parquet")["model"])
    # Already counted: momentum as factors, tuned and linear models as trials. Random is no idea.
    counted = {"random", "momentum_20", "momentum_12_1", "ridge", "elastic_net"}
    counted |= {"lgbm_regressor_tuned", "lgbm_ranker_tuned"}
    assert counted < models
    symbolic = pl.read_parquet(PUBLIC / "discovery/symbolic_model_metrics.parquet")["model"]
    # The "manual" ones repeat ridge, Elastic Net and LightGBM.
    omitted = len(models - counted) + sum(not n.endswith("|manual") for n in symbolic)
    assert omitted == 25

    found = read("discovery/discovered_expressions.json")
    repeats = found["counts"]["attempted"] * (len(found["sensitivity"]) - 1)
    record = read("portfolio/risk_metrics.json")
    published = record["overfitting"]["deflated_active_sharpe"][-1]
    assert published["trials"] == 24 + 60 + sum(trained["configurations_tried"].values()) + 2060

    curves = pl.read_parquet(PUBLIC / "portfolio/equity_curves.parquet").pivot(
        on="portfolio", index="session_date", values="net_return"
    )
    base = curves[UNIVERSE].to_numpy().astype(float)
    active = {
        n: curves[n].to_numpy().astype(float) - base
        for n in curves.columns
        if n not in ("session_date", UNIVERSE)
    }
    spread = np.array([a.mean() / a.std(ddof=1) for a in active.values()])

    def chance(trials: int) -> str:
        return f"{100 * deflated_sharpe(active[STRATEGY], spread, trials)['probability']:.1f}%"

    document = text("docs/EXPERIMENT_RESULTS.md")
    for trials in (published["trials"], published["trials"] + omitted + repeats):
        assert f"| {trials:,} | {chance(trials)} |" in document


def test_instructions_never_overwrite_the_published_results():
    """The published files are frozen, and the terminal and tests compare their checksums."""
    places = [ROOT / "README.md", ROOT / "dashboard/views/methodology.py"]
    places += (ROOT / "scripts").glob("*.sh")
    for path in places:
        assert "--publish artifacts" not in path.read_text(encoding="utf-8"), path.name
    script = text("scripts/reproduce.sh")
    assert "out=data/runs/$profile" in script
    assert "latentalpha-holdout" not in script


def test_links_between_documents_work():
    broken = []
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", path.read_text(encoding="utf-8")):
            if "://" not in target and not (path.parent / target).exists():
                broken.append(f"{path.name}: {target}")
    assert broken == []
