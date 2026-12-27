"""Rules for the GitHub workflows: free runners, few rights, no market data, no holdout."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / ".github/workflows"
WORKFLOWS = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(FOLDER.glob("*.yml"))}
ACTIONS = [*FOLDER.glob("*.yml"), *(ROOT / ".github/actions").rglob("*.yml")]
JOBS = [(w, name, job) for w, flow in WORKFLOWS.items() for name, job in flow["jobs"].items()]
IDS = [f"{w}-{name}" for w, name, _ in JOBS]


def triggers(name):
    return WORKFLOWS[name][True]  # YAML 1.1 reads the key "on" as true


@pytest.mark.parametrize(("workflow", "name", "job"), JOBS, ids=IDS)
def test_jobs_are_bounded_and_use_the_free_runner(workflow, name, job):
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["timeout-minutes"] <= (75 if workflow == "research" else 10)


def test_only_the_draft_job_may_write_and_it_runs_no_repository_code():
    for workflow, flow in WORKFLOWS.items():
        assert flow["permissions"] == {"contents": "read"}, workflow
        for name, job in flow["jobs"].items():
            if "write" in job.get("permissions", {}).values():
                assert (workflow, name) == ("release", "draft")
                assert "github.ref == 'refs/heads/main'" in job["if"]
                assert not any("uses" in step for step in job["steps"])


def test_actions_are_pinned_to_commits():
    for path in ACTIONS:
        for used in re.findall(r"uses: (\S+)", path.read_text()):
            assert used.startswith("./") or re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", used)


def test_expensive_work_starts_by_hand_and_nothing_is_scheduled():
    assert set(triggers("research")) == set(triggers("release")) == {"workflow_dispatch"}
    for name in WORKFLOWS:
        assert "schedule" not in triggers(name)
    assert "latentalpha-data" not in (FOLDER / "ci.yml").read_text()


def test_inputs_never_reach_a_script_as_text():
    """An expression inside a script would let an input run commands."""
    for path in ACTIONS:
        flow = yaml.safe_load(path.read_text())
        jobs = flow["jobs"].values() if "jobs" in flow else [flow["runs"]]
        for step in (s for job in jobs for s in job["steps"]):
            assert "${{" not in step.get("run", ""), path


def test_no_workflow_opens_the_holdout_or_caches_or_uploads_market_data():
    for path in ACTIONS:
        lines = [x for x in path.read_text().splitlines() if not x.lstrip().startswith("#")]
        text = "\n".join(lines)
        assert "latentalpha-holdout" not in text
        assert "actions/cache" not in text
        assert not re.search(r"yfinance|yahoo", text, re.IGNORECASE)
        for uploaded in re.findall(r"^\s+path: (.*)$", text, re.MULTILINE):
            assert uploaded == "dist/"


def test_research_inputs_match_what_the_code_accepts():
    from latentalpha.config import load_config
    from latentalpha.models.experiment import FAMILIES

    inputs = triggers("research")["workflow_dispatch"]["inputs"]
    assert inputs["model_family"]["options"] == list(FAMILIES)
    for profile in inputs["profile"]["options"]:
        horizons = load_config(ROOT / f"configs/{profile}.yaml").labels.horizons_days
        assert inputs["horizon"]["options"] == [str(h) for h in horizons]
