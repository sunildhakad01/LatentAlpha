"""Plan bounded research runs and package results for release: ``latentalpha-release``.

``plan`` resolves the inputs of a run into a configuration file. ``bundle`` packs results
whose distribution is permitted, and ``verify`` checks a bundle before it is used. Only
files named here can be packed, and their contents are inspected (AGENTS.md rule 6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from collections.abc import Iterable
from datetime import UTC, datetime
from importlib.metadata import version as installed_version
from io import BytesIO
from pathlib import Path, PurePosixPath

import polars as pl
import yaml

from latentalpha.config import ResearchConfig, load_config
from latentalpha.data.kaggle_us import DATASET_VERSION
from latentalpha.factors.report import WARNING
from latentalpha.models.experiment import FAMILIES

MANIFEST_VERSION = "1.0.0"
MANIFEST, NOTICE = "MANIFEST.json", "NOTICE.md"
MAX_BUNDLE_BYTES = 100_000_000
MAX_FILE_BYTES = 2_000_000
VERSION_PATTERN = re.compile(r"[a-z0-9][a-z0-9.-]{0,60}")
SECURITY_ID = re.compile(r"\bkus:[A-Za-z0-9]")
FORBIDDEN_COLUMNS = frozenset(
    "security_id symbol ticker cik open high low close volume adjusted_open_proxy "
    "mkt_rf smb hml rmw cma rf mom".split()
)
RUN_FILES = {
    "factors": {
        *(
            f"factor_{n}.parquet"
            for n in ("correlations", "decay", "quantiles", "rolling_ic", "statistics")
        ),
        "factor_registry.json",
        "factor_research_report.md",
    },
    "models": {
        "experiment.json",
        "model_comparison_report.md",
        "model_comparisons.parquet",
        "model_daily.parquet",
        "model_metrics.parquet",
        "split_manifest.json",
    },
    "discovery": {
        "candidate_statistics.parquet",
        "discovered_expressions.json",
        "evolution_history.parquet",
        "symbolic_discovery_report.md",
        "symbolic_model_metrics.parquet",
    },
    "portfolio": {
        "cost_sensitivity.parquet",
        "equity_curves.parquet",
        "factor_attribution.json",
        "portfolio_report.md",
        "risk_metrics.json",
    },
}
# Results that were reviewed and committed to artifacts/public. Never made by a run.
REVIEWED_FILES = RUN_FILES | {
    "audit": {"negative_controls.json", "negative_controls_report.md"},
    "explainability": {
        "contribution_by_value.parquet",
        "explainability.json",
        "explainability_report.md",
        "global_importance.parquet",
        "local_explanations.json",
    },
    "holdout": {
        "holdout_curves.parquet",
        "holdout_daily_ic.parquet",
        "holdout_report.md",
        "holdout_results.json",
    },
    "monitoring": {
        *(
            f"{n}.parquet"
            for n in (
                "correlation_changes",
                "decay_summary",
                "feature_distributions",
                "feature_drift",
                "market_regimes",
                "monthly_checks",
                "regime_performance",
                "rolling_ic",
                "signal_behaviour",
            )
        ),
        "model_metadata.json",
        "monitoring.json",
        "monitoring_manifest.json",
        "monitoring_report.md",
    },
    "terminal": {
        "concentration.parquet",
        "rolling_beta.parquet",
        "studio_returns.parquet",
        "terminal.json",
        "terminal_manifest.json",
    },
}
KINDS = {
    "reviewed": "These are the reviewed results shown by the public terminal.",
    "reproduction": "This run repeats the published configuration. It is not new evidence.",
    "exploratory": "Exploratory run. Its settings were not fixed in the research protocol, the "
    "same years were already used for other experiments, and it counts as one more "
    "configuration tried. It supports no conclusion.",
    "synthetic": "SYNTHETIC: every price is random noise made for a software test. Nothing here "
    "describes a real market, whatever dataset version a report below prints.",
}


class ReleaseError(ValueError):
    """The content may not be published, or a bundle is damaged."""


def _git(*args: str) -> str:
    found = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if found.returncode:
        raise ReleaseError(f"git {args[0]} failed: {found.stderr.strip()}")
    return found.stdout.strip()


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def plan(
    base: ResearchConfig,
    out: Path,
    *,
    horizon: int | None = None,
    family: str = "all",
    symbolic: bool = True,
    synthetic: bool = False,
) -> ResearchConfig:
    """Write ``config.yaml`` and ``run.json``. The holdout dates cannot be changed here."""
    if symbolic and family == "lightgbm":
        raise ReleaseError(
            "symbolic discovery compares expressions with ridge and Elastic Net: "
            "choose the family 'all' or 'linear', or turn discovery off"
        )
    settings = base.model_dump(mode="json")
    settings["labels"]["primary_horizon_days"] = horizon or base.labels.primary_horizon_days
    config = ResearchConfig.model_validate(settings)  # refuses a horizon without labels
    same = config.fingerprint() == base.fingerprint() and family == "all" and symbolic
    kind = "synthetic" if synthetic else "reproduction" if same else "exploratory"
    record = {
        "kind": kind,
        "profile": config.profile,
        "horizon_sessions": config.labels.primary_horizon_days,
        "model_family": family,
        "symbolic_discovery": symbolic,
        "config_sha256": config.fingerprint(),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return config


def inspect(path: str, content: bytes) -> None:
    """Refuse anything that could be market data of single securities or French data."""
    if len(content) > MAX_FILE_BYTES:
        raise ReleaseError(f"{path} is larger than {MAX_FILE_BYTES:,} bytes")
    if path.endswith(".parquet"):
        frame = pl.read_parquet(BytesIO(content))
        if found := FORBIDDEN_COLUMNS & {c.lower() for c in frame.columns}:
            raise ReleaseError(f"{path} has restricted columns: {sorted(found)}")
        text = frame.select(pl.col(pl.String, pl.Categorical).cast(pl.String))
        if any(s.str.contains(SECURITY_ID.pattern).any() for s in text):
            raise ReleaseError(f"{path} names single securities")
    elif SECURITY_ID.search(content.decode("utf-8")):
        raise ReleaseError(f"{path} names single securities")


def collect(source: Path, allowed: dict[str, set[str]], sections: Iterable[str]) -> dict:
    """Read every file below ``source``. An unexpected or missing file is an error."""
    found = {}
    for path in sorted(p for p in source.rglob("*") if p.is_symlink() or not p.is_dir()):
        name = path.relative_to(source).as_posix()
        section, _, file = name.partition("/")
        if path.is_symlink() or file not in allowed.get(section, ()):
            raise ReleaseError(f"{name} is not on the list of files that may be published")
        content = path.read_bytes()
        inspect(name, content)
        found[name] = content
    wanted = {f"{s}/{f}" for s in sections for f in allowed[s]}
    if missing := wanted - set(found):
        raise ReleaseError(f"missing results: {sorted(missing)}")
    return found


def _model_version(files: dict[str, bytes]) -> str:
    """Candidate and a checksum of every trained model: parameters, features and windows."""
    record = json.loads(files["models/experiment.json"])
    trained = json.dumps(record["models"], sort_keys=True).encode()
    return f"{record['decision']['candidate']}+{_digest(trained)[:12]}"


def _check_run(files: dict[str, bytes], run: dict, config: ResearchConfig) -> None:
    """The results must come from this plan, and none may have loaded the holdout."""
    if config.fingerprint() != run["config_sha256"]:
        raise ReleaseError("run.json and config.yaml disagree")
    limits = {
        "factors/factor_registry.json": config.validation.holdout_start,
        "models/experiment.json": config.models.holdout_start,
        "discovery/discovered_expressions.json": config.models.holdout_start,
        "portfolio/risk_metrics.json": config.models.holdout_start,
    }
    for name, holdout in limits.items():
        if name not in files:
            continue
        record = json.loads(files[name])
        if record["config_sha256"] != run["config_sha256"]:
            raise ReleaseError(f"{name} comes from another configuration")
        if record["performance"]["last_session_loaded"] >= str(holdout):
            raise ReleaseError(f"{name} loaded prices from the holdout")
    trained = json.loads(files["models/experiment.json"])["model_family"]
    if trained != run["model_family"]:
        raise ReleaseError(f"the models were trained with family {trained!r}")


def _pack(files: dict[str, bytes], root: str, target: Path) -> None:
    """The same content always gives the same bytes: fixed order, times and permissions."""
    partial = target.with_name(target.name + ".part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(files):
            entry = zipfile.ZipInfo(f"{root}/{name}", (1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, files[name])
    if partial.stat().st_size > MAX_BUNDLE_BYTES:
        partial.unlink()
        raise ReleaseError(f"the bundle is larger than {MAX_BUNDLE_BYTES:,} bytes")
    partial.replace(target)


def bundle(source: Path, version: str, out: Path, run_dir: Path | None = None) -> Path:
    """Pack reviewed results, or the aggregates of one run when ``run_dir`` is given."""
    if not VERSION_PATTERN.fullmatch(version):
        raise ReleaseError(f"version {version!r} must match {VERSION_PATTERN.pattern}")
    if run_dir is None:
        files = collect(source, REVIEWED_FILES, REVIEWED_FILES)
        terminal = json.loads(files["terminal/terminal_manifest.json"])
        kind, run = "reviewed", None
        dataset, dashboard = terminal["dataset_version"], terminal["schema_version"]
        config_hash = json.loads(files["models/experiment.json"])["config_sha256"]
        moment = datetime.fromisoformat(_git("log", "-1", "--format=%cI", "--", str(source)))
        timestamp = moment.astimezone(UTC).isoformat(timespec="seconds")
    else:
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        sections = [s for s in RUN_FILES if s != "discovery" or run["symbolic_discovery"]]
        allowed = {s: RUN_FILES[s] for s in sections}
        files = collect(source, allowed, sections)
        _check_run(files, run, load_config(run_dir / "config.yaml"))
        kind, config_hash, timestamp = run["kind"], run["config_sha256"], run["started_at"]
        dataset, dashboard = DATASET_VERSION, None
        if kind == "synthetic":
            dataset = "synthetic noise, not market data"
        banner = f"> **{KINDS[kind]}**\n\n".encode()
        files = {n: banner + c if n.endswith(".md") else c for n, c in files.items()}

    files[NOTICE] = (
        f"# latentAlpha results {version}\n\n{KINDS[kind]}\n\n{WARNING}\n\n"
        "This bundle holds aggregates only. It has no prices, no rankings of single stocks, no "
        "Kenneth French data and no model files. Nothing here is investment advice.\n\n"
        "Check it with `uv run latentalpha-release verify <file>.zip`.\n"
    ).encode()
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "artifact_version": version,
        "kind": kind,
        "notice": KINDS[kind],
        "warning": WARNING.strip("> *"),
        "dataset_version": dataset,
        "config_sha256": config_hash,
        "git_commit": _git("rev-parse", "HEAD"),
        "model_version": _model_version(files),
        "research_timestamp": timestamp,
        "run": run,
        "compatibility": {
            "latentalpha": installed_version("latentalpha"),
            "python": "3.11",
            "dashboard_schema": dashboard,
            "formats": ["Parquet", "JSON", "Markdown"],
        },
        "files": {
            name: {"bytes": len(content), "sha256": _digest(content)}
            for name, content in sorted(files.items())
        },
    }
    text = (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    root = f"latentalpha-{version}"
    target = out / f"{root}.zip"
    _pack(files | {MANIFEST: text}, root, target)
    (out / f"{root}.manifest.json").write_bytes(text)
    checksum = f"{_digest(target.read_bytes())}  {target.name}\n"
    (out / f"{target.name}.sha256").write_text(checksum, encoding="utf-8")
    return target


def verify(path: Path) -> dict:
    """Check every file against the manifest. Nothing is extracted or executed."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if sum(e.file_size for e in entries) > MAX_BUNDLE_BYTES:
                raise ReleaseError(f"more than {MAX_BUNDLE_BYTES:,} bytes when unpacked")
            content = {PurePosixPath(e.filename): archive.read(e) for e in entries}
    except zipfile.BadZipFile as error:
        raise ReleaseError(f"{path} is not a readable zip file") from error
    roots = {p.parts[0] for p in content}
    if len(content) != len(entries) or len(roots) != 1:
        raise ReleaseError("duplicate names or more than one top folder")
    files = {PurePosixPath(*p.parts[1:]).as_posix(): c for p, c in content.items()}
    if MANIFEST not in files:
        raise ReleaseError(f"{MANIFEST} is missing")
    manifest = json.loads(files.pop(MANIFEST))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ReleaseError(f"manifest version {manifest.get('manifest_version')} is unknown")
    actual = {n: {"bytes": len(c), "sha256": _digest(c)} for n, c in files.items()}
    if actual != manifest["files"]:
        changed = {
            n for n in actual | manifest["files"] if actual.get(n) != manifest["files"].get(n)
        }
        raise ReleaseError(f"files differ from the manifest: {sorted(changed)}")
    allowed = {f"{s}/{f}" for s, names in REVIEWED_FILES.items() for f in names} | {NOTICE}
    if extra := set(files) - allowed:
        raise ReleaseError(f"files that may not be published: {sorted(extra)}")
    for name, data in files.items():
        inspect(name, data)
    return manifest


def compare(path: Path, published: Path) -> dict:
    """Largest difference of each table and of the model version from published results."""
    differences = {}
    with zipfile.ZipFile(path) as archive:
        files = {n.partition("/")[2]: archive.read(n) for n in archive.namelist()}
    for name in sorted(n for n in files if n.endswith(".parquet")):
        ours, theirs = (
            pl.read_parquet(source)
            .drop("train_seconds", "predict_seconds", strict=False)
            .with_columns(pl.selectors.float().fill_nan(None))
            for source in (BytesIO(files[name]), published / name)
        )
        if ours.equals(theirs):
            differences[name] = 0.0
            continue
        numbers = pl.selectors.float()
        same = ours.schema == theirs.schema and ours.height == theirs.height
        same = same and ours.null_count().equals(theirs.null_count())
        if not same or not ours.select(~numbers).equals(theirs.select(~numbers)):
            differences[name] = None  # not the same rows, so no distance exists
            continue
        gaps = [(ours[c] - theirs[c]).abs().max() or 0.0 for c in ours.select(numbers).columns]
        differences[name] = float(max(gaps, default=0.0))
    expected = {"models/experiment.json": (published / "models/experiment.json").read_bytes()}
    return {
        "same_model_version": _model_version(files) == _model_version(expected),
        "identical_tables": sum(d == 0 for d in differences.values()),
        "tables": len(differences),
        "largest_differences": {n: d for n, d in differences.items() if d != 0},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="latentalpha-release", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="resolve the inputs of a research run")
    planning.add_argument("--profile", choices=("demo", "research"), default="demo")
    planning.add_argument("--horizon", type=int, help="5, 10 or 20 sessions")
    planning.add_argument("--family", choices=tuple(FAMILIES), default="all")
    planning.add_argument("--symbolic", action=argparse.BooleanOptionalAction, default=True)
    planning.add_argument("--out", type=Path, required=True)
    packing = commands.add_parser("bundle", help="pack results that may be published")
    packing.add_argument("--source", type=Path, default=Path("artifacts/public"))
    packing.add_argument("--run", type=Path, help="folder made by 'plan', for results of a run")
    packing.add_argument("--version", required=True)
    packing.add_argument("--out", type=Path, default=Path("dist"))
    checking = commands.add_parser("verify", help="check a bundle against its manifest")
    checking.add_argument("path", type=Path)
    checking.add_argument("--compare", type=Path, help="published results, for a reproduction")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            base = load_config(Path("configs") / f"{args.profile}.yaml")
            plan(base, args.out, horizon=args.horizon, family=args.family, symbolic=args.symbolic)
            print((args.out / "run.json").read_text(encoding="utf-8"), end="")
        elif args.command == "bundle":
            target = bundle(args.source, args.version, args.out, args.run)
            print(target, f"{target.stat().st_size / 1e6:.2f} MB")
        else:
            manifest = verify(args.path)
            print(
                f"OK {manifest['artifact_version']} ({manifest['kind']}): "
                f"{len(manifest['files'])} files, model {manifest['model_version']}"
            )
            if args.compare and manifest["kind"] == "reproduction":
                print("Reproduction:", json.dumps(compare(args.path, args.compare)))
    except ValueError as error:  # includes ReleaseError and rejected settings
        parser.error(str(error))


if __name__ == "__main__":
    main()
