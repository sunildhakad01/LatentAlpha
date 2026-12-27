import ast
import tomllib
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[2]


def test_dashboard_renders_without_errors():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    assert not app.exception
    assert "Survivorship bias" in app.warning[0].value


def test_monitoring_page_renders_every_model_from_published_files():
    app = AppTest.from_file(str(ROOT / "dashboard/pages/1_Monitoring.py"), default_timeout=30).run()
    assert not app.exception
    assert "survivorship bias" in app.warning[0].value
    assert "not live monitoring" in app.info[0].value
    models = ["momentum_12_1", "ridge", "elastic_net", "lgbm_regressor_tuned", "lgbm_ranker_tuned"]
    choices = [(key, m) for key in ("skill_model", "decay_name", "regime_name") for m in models]
    choices += [("why", m) for m in models[1:]] + [("year", y) for y in (2011, 2012, 2013)]
    choices += [("decay_name", "mom_252_21"), ("regime_name", "mom_60"), ("drift_feature", "rev_1")]
    for key, value in choices:
        app.selectbox(key=key).set_value(value).run()
        assert not app.exception, (key, value)


def test_dashboard_requirements_match_the_lock():
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    locked = {p["name"]: p.get("version") for p in packages}
    lines = (ROOT / "dashboard/requirements.txt").read_text().splitlines()
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert pins == {name: locked[name] for name in pins}
    assert {"streamlit", "plotly", "pyyaml"} <= set(pins)


def test_dashboard_does_not_import_the_research_package():
    for path in (ROOT / "dashboard").rglob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text())))
        modules = [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
        modules += [n.module or "" for n in nodes if isinstance(n, ast.ImportFrom)]
        heavy = ("latentalpha", "shap", "lightgbm", "sklearn", "scipy", "statsmodels")
        assert not [m for m in modules if m.split(".")[0] in heavy]
