"""Explain and monitor a small experiment on synthetic noise. These are not market data."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from factor_data import modelling_data, modelling_market

from latentalpha.config import load_monitoring_config
from latentalpha.explainability import experiment as explaining
from latentalpha.models.estimators import Spec
from latentalpha.models.experiment import (
    PRIMARY_FEATURES,
    Run,
    _baselines,
    feature_sets,
    model_records,
    summarise,
    walk_forward,
    windows,
    write_local,
)
from latentalpha.monitoring import experiment as monitoring

DATA, CONFIG = modelling_data()
SETTINGS = load_monitoring_config("configs/monitoring.yaml")
ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    folds = windows(DATA, CONFIG)[1]
    sets = [feature_sets(DATA, f.train) for f in folds]
    columns = [s[PRIMARY_FEATURES] for s in sets]
    small = {"n_estimators": 15, "num_leaves": 7, "learning_rate": 0.1}
    specs = {
        "ridge": Spec("ridge", {"alpha": 10.0}),
        "elastic_net": Spec("elastic_net", {"alpha": 1e-4, "l1_ratio": 0.5}),
        "lgbm_regressor_tuned": Spec("lgbm_regressor", small),
        "lgbm_ranker_tuned": Spec("lgbm_ranker", small),
    }
    runs: list[Run] = _baselines(DATA, folds, sets, CONFIG.seed)
    runs += [walk_forward(n, s, DATA, folds, columns, CONFIG) for n, s in specs.items()]
    result = {
        "runs": runs,
        "folds": folds,
        "sessions": np.concatenate([f.validation for f in folds]),
        "metrics": [summarise(r, DATA, folds, CONFIG)[0] for r in runs],
        "searches": {},
    }
    out = tmp_path_factory.mktemp("local")
    write_local(DATA, result, out)
    saved = pl.read_parquet(out / "oof_predictions.parquet")
    # The same trip through JSON that the published record takes.
    records = json.loads(json.dumps(model_records(DATA, result, CONFIG)))
    return records, out / "models", saved


def test_explanations_reproduce_the_stored_scores(experiment):
    records, folder, saved = experiment
    result = explaining.run_study(DATA, records, folder, saved, CONFIG, SETTINGS)
    years = CONFIG.models.validation_years
    assert len(result["parts"]) == 4 * len(years)
    for part in result["parts"]:
        trace = part["trace"]
        assert trace["largest_score_gap"] < 1e-9 and trace["ic_gap"] < 1e-9
        assert trace["additivity_gap"] < 1e-6
        assert trace["rows_explained"] <= 2000
        for case, where in zip(part["cases"], part["local"], strict=True):
            total = case["base"] + sum(c["contribution"] for c in case["contributions"])
            assert total == pytest.approx(case["score"], abs=1e-6)
            # The case is a real stored score, found again through the local file.
            row = saved.filter(
                pl.col("session_date") == where["session_date"],
                pl.col("security_id") == where["security_id"],
            )
            assert row[case["model"]].item() == pytest.approx(case["score"], abs=1e-9)
            assert not {"session_date", "security_id"} & set(case)
        top, _, bottom = part["cases"]
        assert top["score"] >= bottom["score"]
    assert {m["model"] for m in result["models"]} == set(explaining.MODELS)


def test_changed_scores_or_windows_stop_the_run(experiment):
    records, folder, saved = experiment
    other = saved.with_columns(pl.col("lgbm_regressor_tuned") + 1e-3)
    with pytest.raises(ValueError, match="does not reproduce"):
        explaining.run_study(DATA, records, folder, other, CONFIG, SETTINGS)
    broken = saved.with_columns(pl.lit(float("nan")).alias("lgbm_regressor_tuned"))
    with pytest.raises(ValueError, match="does not reproduce"):
        explaining.run_study(DATA, records, folder, broken, CONFIG, SETTINGS)
    moved = [r | {"train_window": ["2010-01-04", "2011-01-03"]} for r in records]
    with pytest.raises(ValueError, match="another window"):
        explaining.run_study(DATA, moved, folder, saved, CONFIG, SETTINGS)


def test_model_study_reproduces_the_model_table_and_skips_holdout_labels(experiment):
    records, _, saved = experiment
    m = modelling_market()
    regime = np.array(["sideways"] * len(m.dates))
    result = monitoring.model_study(m, saved, regime, CONFIG, SETTINGS)
    by_year = [r["validation_mean_ic"] for r in records if r["model"] == "ridge"]
    assert min(by_year) - 1e-9 <= result["mean_ic"]["ridge"] <= max(by_year) + 1e-9
    horizons = {(r["name"], r["horizon"]) for r in result["summary"]}
    assert ("momentum_12_1", 20) in horizons
    # Moving the holdout forward removes the last labels.
    earlier = CONFIG.model_copy(
        update={"models": CONFIG.models.model_copy(update={"holdout_start": m.dates[-60]})}
    )
    fewer = monitoring.model_study(m, saved, regime, earlier, SETTINGS)
    used = [r["regimes"][0]["regimes"]["sideways"]["sessions"] for r in (fewer, result)]
    assert used[0] < used[1]


def test_timeline_reports_only_what_was_known():
    """An IC of -1 appears in the rolling mean only after its label is complete."""
    days = monitoring.trading_sessions(CONFIG.models.holdout_start, CONFIG.data.end)
    days = days["session_date"].to_list()
    first = days[0]
    bad = 200
    ics = pl.concat(
        pl.DataFrame({"session_date": days, "model": name}).with_columns(
            ic=pl.Series([0.05] * bad + [-1.0] * (len(days) - bad))
        )
        for name in monitoring.MODELS
    )
    drifted = pl.DataFrame({"session_date": [first], "feature": ["x"], "warning": [True]})
    table = monitoring.timeline(ics, drifted, {}, {}, CONFIG, SETTINGS)
    own = table.filter(pl.col("model") == monitoring.SELECTED)
    known_from = days[bad + 6]
    early = own.filter(pl.col("session_date") < known_from).drop_nulls("ic_63")
    assert early["ic_63"].to_numpy() == pytest.approx(0.05)
    alarms = own.filter("deterioration_warning")
    assert alarms.height and alarms["session_date"].min() > known_from
    assert alarms["retraining_reasons"].str.contains("deterioration").all()
    # Without loaded prices there is no statement about drift or freshness.
    assert own["drift_warning"].null_count() == own.height
    assert own["freshness_warning"].null_count() == own.height


def test_no_monitoring_code_writes_research_results():
    """The selected model lives in the published research results. These stay read-only."""
    for name in ("explainability", "monitoring"):
        for path in (ROOT / "src/latentalpha" / name).glob("*.py"):
            text = path.read_text(encoding="utf-8")
            for folder in ("models/", "portfolio/", "holdout/", "discovery/", "factors/"):
                assert f'out / "{folder}' not in text
            assert "holdout_start=" not in text and "include_holdout" not in text
