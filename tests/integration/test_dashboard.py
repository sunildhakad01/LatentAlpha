import ast
import tomllib
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[2]


def test_dashboard_renders_without_errors():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    assert not app.exception
    assert "Survivorship bias" in app.warning[0].value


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
        assert not [m for m in modules if m.startswith("latentalpha")]
