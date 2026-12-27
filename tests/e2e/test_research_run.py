"""The steps of .github/workflows/research.yml, on invented noise and with tiny budgets.

It proves that the stages fit together. Its numbers mean nothing.
"""

import json
from pathlib import Path

import polars as pl
import pytest
from factor_french import write_noise_factors
from noise_files import write_noise_files

from latentalpha import release
from latentalpha.backtesting import experiment as portfolio
from latentalpha.config import load_config
from latentalpha.data import cli, kaggle_us
from latentalpha.discovery import experiment as discovery
from latentalpha.factors import research as factors
from latentalpha.models import experiment as models

ROOT = Path(__file__).parents[2]


def small(config):
    """The demonstration profile with the smallest budgets that still use every stage."""
    boosted = config.models.lightgbm.model_copy(update={"n_estimators": 20})
    tuned = config.models.model_copy(update={"optuna_trials": 2, "lightgbm": boosted})
    search = {"population": 8, "generations": 1, "noise_controls": 1, "tournament": 2, "elites": 1}
    return config.model_copy(
        update={"models": tuned, "discovery": config.discovery.model_copy(update=search)}
    )


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Everything up to the portfolio, through the same commands as the workflow."""
    home = tmp_path_factory.mktemp("run")
    data, folder, public = home / "data", home / "plan", home / "public"
    config = release.plan(
        small(load_config(ROOT / "configs/demo.yaml")), folder, horizon=10, synthetic=True
    )
    raw = data / "extracted" / kaggle_us.ARCHIVE_SHA256[:12]
    # Files go past the holdout date, so a stage that reads too far would be noticed.
    days = write_noise_files(raw, config.data.start, config.validation.holdout_start)
    write_noise_factors(data / "store" / "french", days)
    common = ["--data-dir", str(data), "--config", str(folder / "config.yaml")]

    cli.main(["--data-dir", str(data), "build", "--config", str(folder / "config.yaml")])
    factors.main([*common, "--publish", str(public / "factors")])
    models.main(["split", *common, "--publish", str(public / "models")])
    models.main(["run", *common, "--publish", str(public / "models")])
    at = ["--models", str(public / "models"), "--publish", str(public / "discovery")]
    discovery.main([*common, *at])
    simulate = ["--portfolio", str(ROOT / "configs/portfolio.yaml"), "--results", str(public)]
    portfolio.main([*common, *simulate, "--publish", str(public / "portfolio")])
    return {"home": home, "public": public, "folder": folder, "common": common}


def record(run, name):
    return json.loads((run["public"] / name).read_text())


def test_the_chosen_horizon_reaches_every_stage(run):
    config = load_config(run["folder"] / "config.yaml")
    assert record(run, "models/split_manifest.json")["horizon_sessions"] == 10
    for name in (
        "factors/factor_registry.json",
        "models/experiment.json",
        "discovery/discovered_expressions.json",
        "portfolio/risk_metrics.json",
    ):
        assert record(run, name)["config_sha256"] == config.fingerprint()


def test_no_stage_reads_the_holdout(run):
    for name in ("models/experiment.json", "portfolio/risk_metrics.json"):
        assert record(run, name)["performance"]["last_session_loaded"] == "2014-12-31"
    last = record(run, "factors/factor_registry.json")["performance"]["last_session_loaded"]
    assert last == "2015-12-31"


def test_the_bundle_is_complete_labelled_and_verifiable(run):
    target = release.bundle(run["public"], "noise-test", run["home"] / "dist", run["folder"])
    manifest = release.verify(target)
    assert manifest["kind"] == "synthetic"
    assert "not market data" in manifest["dataset_version"]
    assert manifest["run"]["horizon_sessions"] == 10
    assert len(manifest["files"]) == sum(map(len, release.RUN_FILES.values())) + 1
    again = release.bundle(run["public"], "noise-test", run["home"] / "again", run["folder"])
    assert target.read_bytes() == again.read_bytes()


def test_one_model_family_without_symbolic_discovery(run, tmp_path):
    release.plan(
        small(load_config(ROOT / "configs/demo.yaml")),
        tmp_path / "plan",
        horizon=10,
        family="lightgbm",
        symbolic=False,
    )
    public = tmp_path / "public"
    models.main(["split", *run["common"], "--publish", str(public / "models")])
    out = ["--publish", str(public / "models"), "--family", "lightgbm"]
    models.main(["run", *run["common"], *out])
    trained = json.loads((public / "models/experiment.json").read_text())
    assert trained["decision"]["h2_supported"] is None
    assert not any(m["kind"] in ("ridge", "elastic_net") for m in trained["models"])
    assert "H2 was not tested" in (public / "models/model_comparison_report.md").read_text()

    portfolio.main(
        [
            *run["common"],
            *("--portfolio", str(ROOT / "configs/portfolio.yaml"), "--results", str(public)),
            *("--publish", str(public / "portfolio"), "--without-symbolic"),
        ]
    )
    curves = pl.read_parquet(public / "portfolio/equity_curves.parquet")["portfolio"].unique()
    signals = {name.split("|")[0] for name in curves if "|" in name}
    assert signals == {"momentum_12_1", "lgbm_regressor_tuned"}
