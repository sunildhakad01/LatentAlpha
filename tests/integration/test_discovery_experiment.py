"""The whole discovery experiment on synthetic noise."""

import json

import numpy as np
import polars as pl
import pytest
from factor_data import modelling_data, modelling_market

from latentalpha.discovery import experiment
from latentalpha.discovery.expression import parse
from latentalpha.models.estimators import Spec
from latentalpha.models.experiment import feature_sets, walk_forward

DATA, BASE = modelling_data()
CONFIG = BASE.model_copy(
    update={
        "discovery": BASE.discovery.model_copy(
            update={"population": 16, "generations": 2, "noise_controls": 2}
        )
    }
)
PARAMS = {"ridge": {"alpha": 100.0}, "elastic_net": {"alpha": 1e-4, "l1_ratio": 0.2}}


@pytest.fixture(scope="module")
def result():
    return experiment.run_experiment(modelling_market(), DATA, PARAMS, CONFIG, workers=1)


def test_noise_supports_nothing(result):
    assert not any(result["decision"]["h3_added_value"].values())
    assert result["decision"]["candidate"] == "momentum_12_1"
    assert result["noise"]["fitness"]["p_value"] in (1 / 3, 2 / 3, 1)


def test_manual_models_are_the_same_as_in_the_model_comparison(result):
    folds = result["folds"]
    chosen = [feature_sets(DATA, f.train)["selected"] for f in folds]
    run = walk_forward("x", Spec("ridge", PARAMS["ridge"]), DATA, folds, chosen, CONFIG)
    ours = next(r for r in result["metrics"] if r["model"] == "ridge|manual")
    sessions = np.concatenate([f.validation for f in folds])
    assert ours["mean_ic"] == experiment.daily(DATA, sessions, run.scores)["ic"].mean()


def test_every_search_is_counted_and_within_budget(result):
    assert len(result["outcomes"]) == 1 + 2 + 8
    assert {o.attempts for o in result["outcomes"].values()} == {CONFIG.discovery.budget}
    assert result["search_dates"][1] < str(DATA.dates[result["folds"][0].validation[0]])


def test_worker_processes_give_the_same_searches(result):
    problem = experiment.fitness.build_problem(DATA, result["folds"][0].train, result["approved"])
    jobs = experiment.searches(problem, CONFIG)[:3]
    parallel = experiment.run_searches(jobs, workers=2)
    for name, outcome in parallel.items():
        expected = result["outcomes"][name].archive
        assert [(c.tree, c.score.fitness) for c in outcome.archive] == [
            (c.tree, c.score.fitness) for c in expected
        ]


def test_files_are_complete_and_hold_no_security_data(result, tmp_path):
    experiment.write_local(modelling_market(), result, tmp_path / "local")
    values = pl.read_parquet(tmp_path / "local/symbolic_factor_values.parquet")
    assert values.height == modelling_market().member.sum() > len(DATA.session)
    assert (values["available_at"].dt.date() == values["session_date"]).all()

    performance = {
        "run_seconds": 1.0,
        "main_search_seconds": 1.0,
        "peak_rss_mb": 1,
        "peak_worker_rss_mb": 1,
        "last_session_loaded": str(DATA.dates[-1]),
    }
    experiment.write_public(result, CONFIG, tmp_path / "public", performance)
    record = json.loads((tmp_path / "public/discovered_expressions.json").read_text())
    counts = record["counts"]
    assert counts["attempted"] == counts["duplicates"] + counts["distinct"]
    for item in record["expressions"]:
        tree = parse(item["definition"], record["input_features"])
        assert len(tree) == item["nodes"] <= 25
    history = pl.read_parquet(tmp_path / "public/evolution_history.parquet")
    assert history.height == 11 * 3
    for path in (tmp_path / "public").glob("*.parquet"):
        assert "security_id" not in pl.read_parquet_schema(path)
    report = (tmp_path / "public/symbolic_discovery_report.md").read_text()
    assert "survivorship bias" in report
    assert "not evidence of profit" in report
