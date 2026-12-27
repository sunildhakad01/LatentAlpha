"""The final evaluation on synthetic noise. No real holdout price is involved."""

import json

import numpy as np
import pytest
from factor_data import modelling_data, modelling_market
from factor_french import write_noise_factors

from latentalpha.backtesting import holdout
from latentalpha.config import load_portfolio_config
from latentalpha.factors import registry

DATA, CONFIG = modelling_data()
MARKET = modelling_market()
PORTFOLIO = load_portfolio_config("configs/portfolio.yaml").model_copy(
    update={"long_only_names": (4, 8), "risk_adjusted_names": 12, "long_short_names": 6}
)
BOOSTED = {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1}
CHOICES = {
    "strategy": "momentum_12_1|minimum_variance",
    "model_parameters": {
        "ridge": {"alpha": 100.0},
        "elastic_net": {"alpha": 0.01, "l1_ratio": 0.5},
        "lgbm_regressor_tuned": BOOSTED,
        "lgbm_ranker_tuned": BOOSTED,
    },
    "symbolic_expressions": {"sym_01": "minimum(mom_20, rev_1)", "sym_02": "negate(rev_1)"},
    "short_expression": {"expression": "sym_01", "manual_factor": "mom_20"},
    "factor_directions": {f: 1 for f in DATA.features},
    "earlier_trials": 100,
}
YEARS = (2014,)


@pytest.fixture(scope="module")
def period(tmp_path_factory):
    folder = write_noise_factors(tmp_path_factory.mktemp("french"), MARKET.dates)
    return holdout.evaluate_period(MARKET, folder, CONFIG, PORTFOLIO, CHOICES, YEARS, draws=50)


def test_the_frozen_strategy_is_used_and_noise_is_not_confirmed(period):
    strategy = period["record"]["strategy"]
    assert strategy["strategy"] == CHOICES["strategy"]
    assert strategy["verdict"] in ("contradicted", "not confirmed")
    assert period["record"]["sessions"][0].startswith("2014-01")
    assert max(period["record"]["training_ends"].values()) < "2014-01-01"
    assert not period["record"]["h1"]["supported"]
    assert not period["record"]["h2"]["supported"]


def test_momentum_is_scored_the_same_way_in_every_test(period):
    record = period["record"]
    assert record["strategy"]["ic"]["mean"] == pytest.approx(
        record["models"]["momentum_12_1"]["mean_ic"], abs=1e-6
    )


def test_the_rival_factor_is_fixed_beforehand(period):
    short = period["record"]["h3"]["short_expression"]
    held = [MARKET.dates.index(d) for d in period["daily"]["session_date"]]
    ic = np.nan_to_num(DATA.ics[DATA.features.index("mom_20")][held])
    assert short["manual_factor"] == "mom_20"
    assert short["manual_ic"] == pytest.approx(ic.mean())


def test_results_are_written_once_as_aggregates(period, tmp_path):
    answers = holdout.answers(period["record"])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"development_answers": answers}))
    out = tmp_path / "holdout"
    periods = {holdout.SEEN: period, holdout.UNTOUCHED: period}
    content = holdout.write(periods, manifest, out, {"opened_at": "2000-01-01"})
    assert "survivorship bias" in content["warning"]
    text = (out / "holdout_report.md").read_text()
    assert "survivorship bias" in text and "nan" not in text.lower().replace("finance", "")
    assert set(content["hypotheses"]) == {"h1", "h2", "h3", "h4", "h5"}


@pytest.mark.parametrize(
    ("development", "later", "label"),
    [
        ((True, True), (True, True), "Supported by observed evidence"),
        ((True, False), (True, False), "Partially supported"),
        ((True, True), (True, False), "Partially supported"),
        ((False, False), (False, False), "Not supported"),
        ((True, False), (False, False), "Inconclusive"),
        ((True, False), (False, True), "Inconclusive"),
        ((False, False), (True, True), "Inconclusive"),
    ],
)
def test_conclusions_need_both_periods(development, later, label):
    keys = ("a", "b")
    found = holdout.classify(
        dict(zip(keys, development, strict=True)), dict(zip(keys, later, strict=True))
    )
    assert found == label


def test_any_change_after_the_freeze_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "git", lambda *a: "tree")
    monkeypatch.setattr(holdout, "data_hashes", lambda *a: {"panel": "p"})
    (tmp_path / "a.json").write_text("{}")
    manifest = {
        "code": {"src": "tree"},
        "dataset": {"local_files_sha256": {"panel": "p"}},
        "artifacts_sha256": {"a.json": holdout.sha256(tmp_path / "a.json")},
    }

    def changed():
        return holdout.changes_since(manifest, tmp_path, tmp_path, "research")

    assert changed() == []
    (tmp_path / "a.json").write_text("{ }")
    assert changed() == ["artifact: a.json"]
    manifest["code"]["src"] = "other"
    manifest["dataset"]["local_files_sha256"] = {"panel": "q"}
    assert changed() == ["code: src", "data: panel", "artifact: a.json"]


@pytest.mark.parametrize("obstacle", ["dirty", "opened", "no manifest", "changed"])
def test_opening_is_refused(tmp_path, monkeypatch, obstacle, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("holdout prices were loaded")

    (tmp_path / "manifest.json").write_text('{"choices": {}}')
    monkeypatch.setattr(holdout, "load_period", forbidden)
    monkeypatch.setattr(holdout, "RESULTS", tmp_path)
    monkeypatch.setattr(holdout, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(
        holdout, "git", lambda *a: "" if a[0] == "status" and obstacle != "dirty" else "x"
    )
    monkeypatch.setattr(
        holdout, "changes_since", lambda *a: ["code: src"] if obstacle == "changed" else []
    )
    if obstacle == "opened":
        (tmp_path / "holdout").mkdir()
    if obstacle == "no manifest":
        (tmp_path / "manifest.json").unlink()
    with pytest.raises(SystemExit):
        holdout.main(["open"])
    message = capsys.readouterr().err
    expected = {
        "dirty": "commit every change",
        "opened": "already been opened",
        "no manifest": "must be committed",
        "changed": "changed since the freeze: code: src",
    }
    assert expected[obstacle] in message


def test_trials_are_counted_from_the_published_records():
    trained = {"configurations_tried": {"ridge": 5, "lgbm": 20}}
    found = {"counts": {"attempted": 100}}
    assert holdout.registry_trials(trained, found) == len(registry.REGISTRY) + 125
