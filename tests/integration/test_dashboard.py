"""The research terminal, driven through Streamlit's test runner on the published files.

Stock-level views use a small invented fixture: symbols T00 to T29 and random numbers.
"""

import ast
import json
import shutil
import tomllib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest
from terminal import data

ROOT = Path(__file__).parents[2]
ARTIFACTS = ROOT / "artifacts"
VIEWS = [
    "overview", "factors", "discovery", "equities", "studio", "risk", "models", "monitor",
    "methodology",
]  # fmt: skip


@pytest.fixture(autouse=True)
def no_stock_files(monkeypatch, tmp_path):
    """As on the public server, whatever this computer holds."""
    monkeypatch.setenv("LATENTALPHA_STOCK_FILES", str(tmp_path / "none"))


def visit(view: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    return app if view == "overview" else app.switch_page(f"views/{view}.py").run()


def widget(app: AppTest, key: str):
    kinds = ("selectbox", "button_group", "multiselect", "slider", "text_input")
    return next(w for kind in kinds for w in app.get(kind) if w.key == key)


def choose(app: AppTest, key: str, value) -> AppTest:
    widget(app, key).set_value(value).run()
    check(app, f"{key}={value}")
    return app


def check(app: AppTest, where: str) -> None:
    assert not app.exception, (where, app.exception)
    assert not app.error, (where, [e.value for e in app.error])


def metrics(app: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in app.metric}


def text(app: AppTest) -> str:
    kinds = ("markdown", "caption", "info", "warning")
    return "\n".join(str(e.value) for kind in kinds for e in app.get(kind))


@pytest.mark.parametrize("view", VIEWS)
def test_page_renders_with_the_survivorship_warning(view):
    app = visit(view)
    check(app, view)
    assert app.title[0].value
    html = "".join(e.proto.body for e in app.get("html"))
    assert "survivorship bias" in html
    assert "Beyond the noise. Beneath the market." in html


def test_overview_shows_the_published_numbers():
    app = visit("overview")
    shown = metrics(app)
    found = json.loads((ARTIFACTS / "public/discovery/discovered_expressions.json").read_text())
    assert shown["Factors evaluated"] == "60"
    assert shown["Symbolic candidates"] == f"{found['counts']['attempted']:,}"
    assert shown["Holdout verdict"] == "Contradicted"


def test_every_factor_and_family_can_be_opened():
    app = visit("factors")
    names = widget(app, "factor").options
    assert len(names) == 60
    for name in names[::6]:
        choose(app, "factor", name)
    for horizon in (10, 20):
        choose(app, "horizon", horizon)
    choose(app, "heatmap_families", ["momentum", "volatility"])
    choose(app, "heatmap_families", [])
    assert "Choose at least one item" in text(app)


def test_quantile_chart_keeps_all_five_groups():
    figure = next(
        json.loads(c.proto.spec) for c in visit("factors").get("plotly_chart")
        if "Return against SPY" in c.proto.spec
    )  # fmt: skip
    assert figure["layout"]["xaxis"]["type"] == "category"
    assert len(figure["data"][0]["x"]) == 5


def test_discovery_controls():
    app = visit("discovery")
    for search in ("noise_01", "noise_19"):
        choose(app, "search", search)
    for i in (2, 7, 20):
        choose(app, "expression", f"sym_{i:02d}")
    choose(app, "luck", "mean_ic")
    choose(app, "axis", "redundancy")


def test_studio_answers_every_control():
    app = visit("studio")
    first = metrics(app)
    assert first["Return a year, net"] == "23.1%", "the frozen portfolio in development"
    assert "Exploratory" in app.info[0].value
    free = metrics(choose(app, "bps", 0))
    assert free["Return a year, net"] == free["Return a year, gross"]
    dear = metrics(choose(app, "bps", 50))
    assert dear["Return a year, gross"] == free["Return a year, gross"]
    assert dear["Return a year, net"] != free["Return a year, net"]
    assert metrics(choose(app, "frequency", "monthly")) != dear
    choose(app, "top_k", 20)
    seen = [metrics(choose(app, "allocation_3", a)) for a in ("equal", "minimum_variance")]
    assert seen[0] != seen[1]
    for signal in ("ridge", "lgbm_regressor_tuned", "symbolic"):
        choose(app, "signal", signal)
    choose(app, "top_k", 10)
    assert metrics(app)["Verdict"] == "Contradicted", "the frozen part ignores the controls"


def test_studio_handles_short_periods():
    app = visit("studio")
    choose(app, "period", (date(2013, 1, 2), date(2013, 6, 28)))
    assert "Total return, net" in metrics(app), "no yearly rate below a year"
    choose(app, "period", (date(2013, 1, 2), date(2013, 1, 10)))
    assert "Choose at least 20" in text(app)
    choose(app, "period", (date(2013, 1, 5), date(2013, 1, 6)))
    assert "No results match" in text(app)


@pytest.mark.parametrize("period", ["development", "2015", "2016_2017"])
def test_risk_controls(period):
    app = choose(visit("risk"), "risk_period", period)
    for name in ("universe_equal_weight", "symbolic|long_short", "ridge|minimum_variance"):
        choose(app, "risk_portfolio", name)
    choose(app, "ff", "three_factor")
    if period != "development":
        assert "for 2011 to 2014 only" in text(app)


def test_model_controls():
    app = visit("models")
    choose(app, "cumulative", ["ridge", "random"])
    for model in ("ridge", "elastic_net", "lgbm_ranker_tuned"):
        choose(app, "explained_model", model)
        choose(app, "explained_year", 2011)
    choose(app, "ablated", "ridge")
    for family in ("ridge", "elastic_net", "lgbm_ranker"):
        choose(app, "tuned", family)
    for card in widget(app, "card").options:
        assert card
    choose(app, "card", "ridge")


def test_monitor_controls():
    app = visit("monitor")
    assert "Historical monitoring, not live" in app.info[0].value
    for key, value in (
        ("watched", "ridge"), ("degraded", "mom_60"), ("shifted", "rev_1"),
        ("distance", "wasserstein"), ("regime_name", "mom_60"), ("regime_name", "elastic_net"),
    ):  # fmt: skip
        choose(app, key, value)


def test_equities_without_stock_files_explains_why_and_shows_anonymous_cases():
    app = visit("equities")
    assert "not buy or sell signals" in app.warning[0].value
    assert "not on this server" in app.info[0].value
    for model in ("ridge", "elastic_net", "lgbm_ranker_tuned"):
        choose(app, "case_model", model)
    choose(app, "case_year", 2012)


@pytest.fixture
def stock_files(monkeypatch, tmp_path):
    """Invented numbers in the format of ``latentalpha-terminal``."""
    rng = np.random.default_rng(1)
    symbols, days = [f"T{i:02d}" for i in range(30)], [date(2014, 1, 3), date(2014, 1, 10)]
    models = ["momentum_12_1", "ridge"]
    keys = [(d, m, s, r) for d in days for m in models for r, s in enumerate(symbols, 1)]
    rows = pl.DataFrame(keys, schema=["decision_date", "model", "symbol", "rank"], orient="row")
    later = {f"return_{h}": rng.normal(0, 0.02, len(rows)) for h in (5, 10, 20)}
    rows.with_columns(score=-pl.col("rank") / 100, **{k: pl.Series(v) for k, v in later.items()}
    ).write_parquet(tmp_path / "decisions.parquet")  # fmt: skip
    rows.select("decision_date", "model", "symbol").with_columns(
        feature=pl.lit("mom_5"), percentile=0.5, contribution=0.01, base=0.0
    ).write_parquet(tmp_path / "contributions.parquet")
    span = [date(2013, 6, 3) + timedelta(days=i) for i in range(260)]
    pl.DataFrame(
        [(s, d, 50 + rng.normal()) for s in symbols for d in span],
        schema=["symbol", "session_date", "close"], orient="row",
    ).write_parquet(tmp_path / "prices.parquet")  # fmt: skip
    about = json.loads((ARTIFACTS / data.MANIFEST).read_text())
    kept = {k: about[k] for k in ("schema_version", "dataset_version", "config_sha256")}
    (tmp_path / "stock_level.json").write_text(json.dumps(kept))
    monkeypatch.setenv("LATENTALPHA_STOCK_FILES", str(tmp_path))
    return tmp_path


def test_equities_with_stock_files(stock_files):
    app = visit("equities")
    check(app, "equities")
    choose(app, "date", date(2014, 1, 3))
    choose(app, "stock_model", "ridge")
    choose(app, "stock_horizon", 20)
    choose(app, "find", "t07")
    ranking = next(d for d in app.dataframe if "rank" in d.value.columns)
    assert ranking.value["symbol"].tolist() == ["T07"]
    choose(app, "find", "[")
    assert "No ticker containing" in text(app)
    choose(app, "find", "")
    choose(app, "stock_model", "lgbm_ranker_tuned")
    assert "No results match" in text(app)


def test_stock_files_of_another_version_are_refused(stock_files):
    path = stock_files / "stock_level.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"dataset_version": "other"}))
    assert "another research version" in visit("equities").info[0].value
    path.write_text("{")
    assert "cannot be read" in visit("equities").info[0].value


@pytest.fixture
def copied(monkeypatch, tmp_path):
    copy = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS, copy)
    monkeypatch.setenv("LATENTALPHA_ARTIFACTS", str(copy))
    return copy


def test_a_missing_file_stops_only_its_own_section(copied):
    (copied / "public/factors/factor_decay.parquet").unlink()
    app = visit("factors")
    assert not app.exception
    assert [e.value for e in app.error] == [
        "`public/factors/factor_decay.parquet` is missing, so this part cannot be shown."
    ]
    assert len(app.get("plotly_chart")) == 6


@pytest.mark.parametrize("view", VIEWS)
def test_losing_any_one_file_never_crashes_a_page(copied, monkeypatch, view):
    used, real = set(), data._checked
    monkeypatch.setattr(data, "_checked", lambda name: (used.add(name), real(name))[1])
    app = visit("overview")
    if view != "overview":  # opening the terminal reads the overview's files first
        used.clear()
        app.switch_page(f"views/{view}.py").run()
    assert used
    for name in sorted(used):
        content = (copied / name).read_bytes()
        (copied / name).unlink()
        app = visit(view)
        assert not app.exception, name
        assert any(name in e.value for e in app.error), name
        (copied / name).write_bytes(content)


def test_a_changed_file_is_refused(copied):
    path = copied / "public/holdout/holdout_results.json"
    path.write_text(path.read_text().replace("contradicted", "supported"))
    app = visit("overview")
    assert not app.exception
    assert "differs from the published version" in app.error[0].value
    assert "Holdout verdict" not in metrics(app)


@pytest.mark.parametrize("view", VIEWS)
def test_pages_survive_when_every_artifact_is_gone(copied, view):
    for path in copied.rglob("*"):
        if path.is_file() and path.name != "terminal_manifest.json":
            path.unlink()
    app = visit(view)
    assert not app.exception
    if view != "methodology":
        assert app.error


@pytest.mark.parametrize(
    ("content", "message"),
    [(None, "missing"), ("{", "damaged"), ('{"schema_version": "2.0.0"}', "layout 2.0.0")],
)
def test_an_unusable_manifest_is_explained(copied, content, message):
    path = copied / data.MANIFEST
    path.unlink() if content is None else path.write_text(content)
    app = visit("overview")
    assert not app.exception
    assert message in app.error[0].value


def test_dashboard_requirements_match_the_lock():
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    locked = {p["name"]: p.get("version") for p in packages}
    lines = (ROOT / "dashboard/requirements.txt").read_text().splitlines()
    wanted = [x.partition(";")[0].strip() for x in lines if x and not x.startswith("#")]
    pins = dict(line.split("==") for line in wanted)
    assert pins == {name: locked[name] for name in pins}
    assert {"streamlit", "plotly", "duckdb", "pandas", "numpy"} <= set(pins)
    assert not {"latentalpha", "lightgbm", "deap", "shap", "scikit-learn", "httpx"} & set(pins)


def test_dashboard_imports_only_what_the_public_server_installs():
    allowed = {"streamlit", "plotly", "duckdb", "pandas", "numpy", "terminal"}
    allowed |= {"math", "json", "os", "re", "hashlib", "datetime", "pathlib", "contextlib"}
    for path in (ROOT / "dashboard").rglob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text())))
        modules = [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
        modules += [n.module or "" for n in nodes if isinstance(n, ast.ImportFrom)]
        assert {m.split(".")[0] for m in modules} <= allowed, path
