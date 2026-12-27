"""The whole model comparison on synthetic noise."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from factor_data import modelling_data
from lightgbm import Booster

from latentalpha.models import experiment

DATA, CONFIG = modelling_data()


@pytest.fixture(scope="module")
def result():
    return experiment.run_experiment(DATA, CONFIG)


def test_noise_gives_no_reason_to_prefer_lightgbm(result):
    assert not result["decision"]["h2_supported"]
    assert result["decision"]["candidate"] in experiment.SIMPLE_MODELS
    assert {len(s.trials) for s in result["searches"].values()} == {5, 8, 2}


def test_every_model_scores_the_same_rows(result):
    rows = DATA.rows(result["sessions"])
    assert len(result["runs"]) == 10 + 2 * 8
    for run in result["runs"]:
        assert np.isfinite(run.scores[rows]).all(), run.name
    assert {r["sessions"] for r in result["metrics"]} == {len(result["sessions"])}
    for row in result["metrics"]:
        has_units = row["model"].startswith(("ridge", "elastic", "lgbm_regressor"))
        assert (row["mae"] is not None) == has_units


def test_out_of_fold_predictions_are_reproducible(result):
    again = experiment.run_experiment(DATA, CONFIG)
    for a, b in zip(result["runs"], again["runs"], strict=True):
        np.testing.assert_array_equal(a.scores, b.scores)
    assert again["decision"] == result["decision"]


def test_saved_files_rebuild_the_predictions_and_hold_the_metadata(result, tmp_path):
    experiment.write_local(DATA, result, tmp_path)
    oof = pl.read_parquet(tmp_path / "oof_predictions.parquet")
    assert oof.height == len(DATA.rows(result["sessions"]))
    for name in ("lgbm_regressor_tuned", "lgbm_ranker"):
        run = next(r for r in result["runs"] if r.name == name)
        for fold, model in zip(result["folds"], run.fitted, strict=True):
            booster = Booster(model_file=tmp_path / "models" / f"{name}_{fold.year}.txt")
            rows = DATA.rows(fold.validation)
            np.testing.assert_allclose(
                booster.predict(DATA.x[np.ix_(rows, model.columns)]), run.scores[rows]
            )

    run = {
        "run_seconds": 1.0,
        "peak_rss_mb": 1,
        "rows": len(DATA.session),
        "last_session_loaded": str(DATA.dates[-1]),
    }
    experiment.write_public(DATA, result, CONFIG, tmp_path / "public", run)
    record = json.loads((tmp_path / "public/experiment.json").read_text())
    assert len(record["git_commit"]) == 40
    for model in record["models"]:
        assert model["features_in_order"]
        assert model["train_window"][1] < model["validation_window"][0]
        assert model["validation_window"][1] < str(CONFIG.models.holdout_start)
    for path in (tmp_path / "public").glob("*.parquet"):
        assert "security_id" not in pl.read_parquet_schema(path)
    report = (tmp_path / "public/model_comparison_report.md").read_text()
    assert "H2 is not supported" in report
    assert "survivorship bias" in report


def test_tuning_years_may_not_overlap_validation_years():
    models = CONFIG.models.model_copy(update={"tuning_years": (2012, 2013)})
    with pytest.raises(ValueError, match="reach into"):
        experiment.run_experiment(replace(DATA), CONFIG.model_copy(update={"models": models}))


def test_manifest_shows_every_label_finishing_before_the_next_stage():
    manifest = experiment.split_manifest(DATA, CONFIG)
    first = manifest["validation_folds"][0]
    assert (
        manifest["tuning_folds"][-1]["validation_last_label_end"]
        < (first["validation_first_decision"])
    )
    for fold in (*manifest["tuning_folds"], *manifest["validation_folds"]):
        assert fold["train_last_label_end"] < fold["validation_first_decision"]
    last = manifest["validation_folds"][-1]["validation_last_label_end"]
    assert last < manifest["holdout"]["first_session"]
