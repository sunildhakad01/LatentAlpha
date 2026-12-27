"""What may be planned, packed and published. All tables here are invented."""

import json
import zipfile
from pathlib import Path

import polars as pl
import pytest

from latentalpha import release
from latentalpha.config import load_config

ROOT = Path(__file__).parents[2]
BASE = load_config(ROOT / "configs/research.yaml")


def test_the_published_settings_are_a_reproduction_and_others_are_exploratory(tmp_path):
    def kind(**options):
        release.plan(BASE, tmp_path, **options)
        return json.loads((tmp_path / "run.json").read_text())["kind"]

    assert kind() == kind(horizon=5) == "reproduction"
    assert kind(horizon=10) == kind(family="linear") == kind(symbolic=False) == "exploratory"


def test_a_plan_changes_the_horizon_and_nothing_else(tmp_path):
    release.plan(BASE, tmp_path, horizon=20)
    config = load_config(tmp_path / "config.yaml")
    assert config.labels.primary_horizon_days == 20
    labels = config.labels.model_copy(update={"primary_horizon_days": 5})
    assert config.model_copy(update={"labels": labels}) == BASE


@pytest.mark.parametrize("options", [{"horizon": 7}, {"family": "lightgbm"}])
def test_impossible_plans_are_refused(tmp_path, options):
    with pytest.raises(ValueError, match=r"horizon|symbolic discovery"):
        release.plan(BASE, tmp_path, **options)


@pytest.fixture(scope="module")
def reviewed(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    return release.bundle(ROOT / "artifacts/public", "results-test", out)


def test_reviewed_results_pass_with_a_complete_manifest(reviewed):
    manifest = release.verify(reviewed)
    for field in (
        "artifact_version",
        "dataset_version",
        "config_sha256",
        "git_commit",
        "model_version",
        "research_timestamp",
        "compatibility",
        "files",
    ):
        assert manifest[field], field
    assert manifest["config_sha256"] == BASE.fingerprint()
    assert "survivorship bias" in manifest["warning"]
    terminal = json.loads((ROOT / "artifacts/public/terminal/terminal_manifest.json").read_text())
    assert manifest["compatibility"]["dashboard_schema"] == terminal["schema_version"]
    assert reviewed.stat().st_size < release.MAX_BUNDLE_BYTES
    beside = reviewed.with_name("latentalpha-results-test.manifest.json")
    assert json.loads(beside.read_text()) == manifest


def rewrite(source, target, edit):
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        files = {e.filename: old.read(e) for e in old.infolist()}
        edit(files)
        for name, content in files.items():
            new.writestr(name, content)
    return target


def test_damage_is_noticed(reviewed, tmp_path):
    root = "latentalpha-results-test"

    def change(files):
        files[f"{root}/models/model_metrics.parquet"] += b"x"

    def add(files):
        files[f"{root}/models/model.pkl"] = b"x"

    def remove(files):
        del files[f"{root}/models/model_metrics.parquet"]

    def escape(files):
        files["../outside.json"] = b"{}"

    for edit in (change, add, remove, escape):
        with pytest.raises(release.ReleaseError):
            release.verify(rewrite(reviewed, tmp_path / "changed.zip", edit))
    (tmp_path / "text.zip").write_text("not a zip file")
    with pytest.raises(release.ReleaseError, match="not a readable"):
        release.verify(tmp_path / "text.zip")


def test_a_file_outside_the_list_is_refused_even_if_the_manifest_names_it(reviewed, tmp_path):
    def add(files):
        name = "latentalpha-results-test/MANIFEST.json"
        manifest = json.loads(files[name])
        manifest["files"]["models/model.pkl"] = {"bytes": 1, "sha256": release._digest(b"x")}
        files[name] = json.dumps(manifest).encode()
        files["latentalpha-results-test/models/model.pkl"] = b"x"

    with pytest.raises(release.ReleaseError, match="may not be published"):
        release.verify(rewrite(reviewed, tmp_path / "changed.zip", add))


@pytest.mark.parametrize("name", ["models/model.txt", "models/m.pkl", "raw/prices.parquet", "x"])
def test_unlisted_files_stop_the_bundle(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"x")
    with pytest.raises(release.ReleaseError, match="not on the list"):
        release.collect(tmp_path, release.RUN_FILES, [])


@pytest.mark.parametrize(
    "columns",
    [{"security_id": ["a"]}, {"Close": [1.0]}, {"mkt_rf": [0.1]}, {"label": ["kus:noise01"]}],
)
def test_restricted_content_stops_the_bundle(tmp_path, columns):
    path = tmp_path / "models/model_daily.parquet"
    path.parent.mkdir()
    pl.DataFrame(columns).write_parquet(path)
    with pytest.raises(release.ReleaseError, match=r"restricted columns|single securities"):
        release.collect(tmp_path, release.RUN_FILES, [])


def test_security_names_in_text_and_links_stop_the_bundle(tmp_path):
    path = tmp_path / "models/experiment.json"
    path.parent.mkdir()
    path.write_text('{"held": "kus:noise01"}')
    with pytest.raises(release.ReleaseError, match="single securities"):
        release.collect(tmp_path, release.RUN_FILES, [])
    path.unlink()
    path.symlink_to(ROOT / "artifacts/public/models/experiment.json")
    with pytest.raises(release.ReleaseError, match="not on the list"):
        release.collect(tmp_path, release.RUN_FILES, [])


def test_missing_results_and_bad_versions_are_refused(tmp_path):
    with pytest.raises(release.ReleaseError, match="missing results"):
        release.collect(tmp_path, release.RUN_FILES, ["models"])
    for version in ("", "../x", "V1", "a b"):
        with pytest.raises(release.ReleaseError, match="version"):
            release.bundle(tmp_path, version, tmp_path)


def test_a_run_that_loaded_the_holdout_is_refused(tmp_path):
    """Leakage guard: the bundle checks the last session that each stage reported."""
    config = release.plan(BASE, tmp_path)
    run = json.loads((tmp_path / "run.json").read_text())

    def files(last, family="all", digest=None):
        record = {
            "config_sha256": digest or config.fingerprint(),
            "performance": {"last_session_loaded": last},
            "model_family": family,
        }
        return {"models/experiment.json": json.dumps(record).encode()}

    release._check_run(files("2014-12-31"), run, config)
    with pytest.raises(release.ReleaseError, match="holdout"):
        release._check_run(files("2015-01-02"), run, config)
    with pytest.raises(release.ReleaseError, match="another configuration"):
        release._check_run(files("2014-12-31", digest="0"), run, config)
    with pytest.raises(release.ReleaseError, match="family"):
        release._check_run(files("2014-12-31", family="linear"), run, config)


def test_a_reproduction_reports_how_far_it_is_from_the_published_tables(reviewed, tmp_path):
    published = ROOT / "artifacts/public"
    same = release.compare(reviewed, published)
    assert same["same_model_version"]
    assert same["identical_tables"] == same["tables"] > 10

    def change(files):
        name = "latentalpha-results-test/portfolio/equity_curves.parquet"
        shifted = pl.read_parquet(files[name]).with_columns(pl.col("net_value") + 0.5)
        shifted.write_parquet(tmp_path / "x")
        files[name] = (tmp_path / "x").read_bytes()
        name = "latentalpha-results-test/portfolio/cost_sensitivity.parquet"
        pl.read_parquet(files[name]).head(3).write_parquet(tmp_path / "x")
        files[name] = (tmp_path / "x").read_bytes()

    found = release.compare(rewrite(reviewed, tmp_path / "changed.zip", change), published)
    gaps = found["largest_differences"]
    assert gaps["portfolio/equity_curves.parquet"] == pytest.approx(0.5, abs=1e-6)
    assert gaps["portfolio/cost_sensitivity.parquet"] is None
    assert len(gaps) == 2
