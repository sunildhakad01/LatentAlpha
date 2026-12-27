"""Documentation and design rest on these audited facts; a change needs review."""

import json
from pathlib import Path

import polars as pl

from latentalpha.backtesting.holdout import classify, sha256
from latentalpha.config import load_config, load_portfolio_config
from latentalpha.discovery.expression import expression_hash, parse
from latentalpha.factors.registry import REGISTRY, VERSION

ROOT = Path(__file__).parents[2]


def test_committed_audit_matches_documented_findings():
    path = ROOT / "artifacts/feasibility/kaggle_us_stocks_audit.json"
    audit = json.loads(path.read_text())
    assert (audit["stock_files"], audit["empty_files"], audit["rows"]) == (7195, 32, 14_887_665)
    assert audit["last_date"] == "2017-11-10"
    assert audit["securities_ending_before_2017"] == 0  # no delisted securities at all
    assert audit["duplicate_ticker_dates"] == 0


def test_committed_quality_report_is_clean_and_matches_the_documentation():
    report = json.loads((ROOT / "artifacts/data_quality/research.json").read_text())
    critical = [c for c in report["checks"] if c["severity"] == "critical"]
    assert len(critical) == 9
    assert all(c["failures"] == 0 for c in critical)
    assert report["panel"]["rows"] == 14_887_394
    assert report["panel"]["rows"] + report["quarantined_rows"] == report["raw_rows"]
    assert report["universe"]["distinct_securities"] == 452
    assert report["universe"]["last_effective"] < "2016-01-04"


def test_quality_reports_were_built_from_the_current_configuration():
    for profile in ("demo", "research"):
        report = json.loads((ROOT / f"artifacts/data_quality/{profile}.json").read_text())
        config = load_config(ROOT / f"configs/{profile}.yaml")
        assert report["config_sha256"] == config.fingerprint()


def test_published_factor_results_match_the_code_and_the_documentation():
    folder = ROOT / "artifacts/public/factors"
    published = json.loads((folder / "factor_registry.json").read_text(encoding="utf-8"))
    config = load_config(ROOT / "configs/research.yaml")
    assert published["config_sha256"] == config.fingerprint()
    assert published["registry_version"] == VERSION
    assert [(f["id"], f["definition"]) for f in published["factors"]] == [
        (f.id, f.definition) for f in REGISTRY
    ]
    assert published["performance"]["last_session_loaded"] < "2016-01-04"

    statistics = pl.read_parquet(folder / "factor_statistics.parquet")
    primary = statistics.filter(pl.col("sample") == "test_windows", pl.col("horizon") == 5)
    assert primary.height == 60
    # README: no factor passes H1.
    assert primary.filter((pl.col("hac_t").abs() > 3) & (pl.col("q_bh") < 0.05)).is_empty()
    assert not any(f["h1"]["passes"] for f in published["factors"])
    report = (folder / "factor_research_report.md").read_text(encoding="utf-8")
    assert "H1 is not supported" in report
    assert "survivorship bias" in report


def test_published_model_results_match_the_code_and_the_documentation():
    folder = ROOT / "artifacts/public/models"
    record = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "split_manifest.json").read_text(encoding="utf-8"))
    fingerprint = load_config(ROOT / "configs/research.yaml").fingerprint()
    assert record["config_sha256"] == manifest["config_sha256"] == fingerprint
    assert not record["uncommitted_changes"]
    assert record["performance"]["last_session_loaded"] < manifest["holdout"]["first_session"]
    assert max(record["configurations_tried"].values()) <= 20
    # README: H2 fails and 12-1 month momentum has the highest IC.
    assert not record["decision"]["h2_supported"]
    assert record["decision"]["candidate"] == "momentum_12_1"
    metrics = pl.read_parquet(folder / "model_metrics.parquet").sort("mean_ic", descending=True)
    assert metrics["model"][0] == "momentum_12_1"
    report = (folder / "model_comparison_report.md").read_text(encoding="utf-8")
    assert "H2 is not supported" in report
    assert "survivorship bias" in report


def test_published_discovery_matches_the_code_and_the_documentation():
    folder = ROOT / "artifacts/public/discovery"
    record = json.loads((folder / "discovered_expressions.json").read_text(encoding="utf-8"))
    config = load_config(ROOT / "configs/research.yaml")
    assert record["config_sha256"] == config.fingerprint()
    assert not record["uncommitted_changes"]
    assert not record["timed_out"]
    assert record["search_window"] == ["2006-02-27", "2010-11-22"]
    assert record["performance"]["last_session_loaded"] < "2015-01-02"

    counts = record["counts"]
    candidates = pl.read_parquet(folder / "candidate_statistics.parquet")
    assert counts["attempted"] == config.discovery.budget == 2060
    assert counts["attempted"] == counts["duplicates"] + counts["distinct"]
    assert counts["distinct"] == candidates.height == candidates["hash"].n_unique()
    assert sum(counts["by_status"].values()) == counts["distinct"]
    assert candidates["nodes"].max() <= 25
    assert candidates["depth"].max() <= 4
    for item in record["expressions"]:
        tree = parse(item["definition"], record["input_features"])
        assert expression_hash(tree) == item["hash"]

    # README: H3 fails, and IC falls from 0.024 to 0.004.
    assert not record["decision"]["h3_supported"]
    assert record["decision"]["candidate"] == "momentum_12_1"
    for part, value in (("search", 0.024), ("validation", 0.004)):
        ics = [e[part]["mean_ic"] for e in record["expressions"]]
        assert round(sum(ics) / len(ics), 3) == value
    report = (folder / "symbolic_discovery_report.md").read_text(encoding="utf-8")
    assert "H3 is not supported" in report
    assert "survivorship bias" in report


def test_published_portfolio_results_match_the_code_and_the_documentation():
    folder = ROOT / "artifacts/public/portfolio"
    record = json.loads((folder / "risk_metrics.json").read_text(encoding="utf-8"))
    settings = load_portfolio_config(ROOT / "configs/portfolio.yaml")
    assert record["config_sha256"] == load_config(ROOT / "configs/research.yaml").fingerprint()
    assert record["portfolio_config_sha256"] == settings.fingerprint()
    assert not record["uncommitted_changes"]
    assert record["performance"]["last_session_loaded"] < "2015-01-02"
    assert record["configurations_simulated"] == 24

    # Published curves reproduce the published metrics, and SPY prices are not among them.
    curves = pl.read_parquet(folder / "equity_curves.parquet")
    assert "spy" not in curves["portfolio"].unique()
    assert curves["portfolio"].n_unique() == 25
    for (name,), curve in curves.sort("session_date").group_by("portfolio"):
        total = curve["net_value"][-1] - 1
        assert abs(total - record["portfolios"][name]["cumulative_return"]) < 1e-6

    # README: the choice, its returns and the hypotheses.
    assert record["selected"] == "momentum_12_1|top_10"
    rounded = {k: round(v["cagr"], 3) for k, v in record["portfolios"].items()}
    assert rounded["momentum_12_1|top_10"] == 0.231
    assert (rounded["universe_equal_weight"], rounded["spy"]) == (0.12, 0.153)
    active = record["portfolios"][record["selected"]]["active_return"]
    assert (round(active["ci_low"], 3), round(active["ci_high"], 3)) == (-0.048, 0.287)
    assert not record["h4"]["supported"]
    assert record["h5"]["supported"]
    assert not record["h5"]["supported_by_risk_exposure"]
    factors = json.loads((folder / "factor_attribution.json").read_text(encoding="utf-8"))
    for model in ("three_factor", "five_factor_momentum"):
        found = factors["portfolios"]
        assert all(v[model].get("alpha_q_bh", 1) > 0.05 for v in found.values())
    assert "survivorship bias" in (folder / "portfolio_report.md").read_text(encoding="utf-8")


def test_the_holdout_followed_the_frozen_manifest_and_the_documentation():
    path = ROOT / "artifacts/final_evaluation_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    folder = ROOT / "artifacts/public/holdout"
    record = json.loads((folder / "holdout_results.json").read_text(encoding="utf-8"))
    assert record["manifest_sha256"] == sha256(path)
    assert record["run"]["opened_at"] > manifest["created_at"]
    # The development results that were frozen are still the published ones.
    for name, value in manifest["artifacts_sha256"].items():
        assert sha256(ROOT / "artifacts/public" / name) == value, name
    research = load_config(ROOT / "configs/research.yaml")
    settings = load_portfolio_config(ROOT / "configs/portfolio.yaml")
    assert manifest["configuration_sha256"] == {
        "research": research.fingerprint(),
        "portfolio": settings.fingerprint(),
    }

    final = record["periods"]["2016_2017"]
    assert final["sessions"] == ["2016-01-11", "2017-11-10"]
    assert max(final["training_ends"].values()) < "2017-01-01"
    assert final["strategy"]["strategy"] == manifest["choices"]["strategy"]
    # README and docs/EXPERIMENT_RESULTS.md.
    assert final["strategy"]["verdict"] == "contradicted"
    assert not any(final["strategy"]["conditions"].values())
    assert round(final["strategy"]["ic"]["mean"], 4) == -0.0095
    yearly = {k: round(v["cagr"], 3) for k, v in final["portfolios"].items()}
    assert yearly["momentum_12_1|top_10"] == 0.147
    assert (yearly["universe_equal_weight"], yearly["spy"]) == (0.191, 0.193)
    assert not final["h1"]["passing"]
    assert all(yearly[k] < 0.191 for k in yearly if "|" in k)
    conclusions = {k: v["conclusion"] for k, v in record["hypotheses"].items()}
    assert conclusions == dict.fromkeys(("h1", "h2", "h3", "h4"), "Not supported") | {
        "h5": "Partially supported"
    }
    for item in record["hypotheses"].values():
        assert classify(item["development"], item["holdout_2016_2017"]) == item["conclusion"]
    assert "survivorship bias" in (folder / "holdout_report.md").read_text(encoding="utf-8")


def test_negative_controls_match_the_documentation():
    path = ROOT / "artifacts/public/audit/negative_controls.json"
    controls = json.loads(path.read_text(encoding="utf-8"))
    assert controls["last_session_loaded"] < "2015-01-02"
    for row in controls["future_perturbation"]:
        assert row["training_rows_identical"] and row["scores_identical"]
        assert row["factor_choices_identical"] and row["later_inputs_differ"]
        assert row["largest_target_weight_gap"] == 0
    for kind in ("random_features", "permuted_labels"):
        for model in ("ridge", "lgbm_regressor_tuned"):
            assert abs(controls[kind][model]["control_mean"]) < 0.002
            assert controls[kind][model]["controls_as_good_as_real"] == 0
    found = {
        r["planted_daily_return_per_unit"]: r["ridge"]["markets_with_t_above_3"]
        + r["lgbm_regressor_tuned"]["markets_with_t_above_3"]
        for r in controls["synthetic_markets_not_real_data"]
    }
    assert found == {0.0: 0, 0.0002: 3, 0.0005: 10}
    slow = next(r for r in controls["calibration"] if r["signal_memory"] == "about a year")
    assert (slow["beyond_t_1_96"], slow["beyond_t_3"]) == (0.1125, 0.0225)
