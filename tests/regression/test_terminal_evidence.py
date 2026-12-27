"""The committed terminal files are complete, unchanged and reproduce published results."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from latentalpha.config import load_portfolio_config, load_terminal_config
from latentalpha.terminal.build import FREE_GAP, published_gap

ARTIFACTS = Path("artifacts")
FILES = ARTIFACTS / "public/terminal"
RECORD = json.loads((FILES / "terminal.json").read_text())


def test_manifest_lists_every_file_with_its_checksum():
    listed = json.loads((FILES / "terminal_manifest.json").read_text())["files"]
    present = {
        str(p.relative_to(ARTIFACTS))
        for p in ARTIFACTS.rglob("*")
        if p.suffix in (".json", ".parquet") and p.name != "terminal_manifest.json"
    }
    assert set(listed) == present, "run `uv run latentalpha-terminal --manifest-only`"
    for name, entry in listed.items():
        assert hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() == entry["sha256"], name


def test_studio_reproduces_the_published_portfolios():
    keys = ["signal", "frequency", "top_k", "allocation"]
    grid = pl.read_parquet(FILES / "studio_returns.parquet")
    books = [
        dict(zip(keys, key, strict=True))
        | {
            "gross": g["gross_return"].to_numpy().astype(float),
            "traded": g["traded_share"].to_numpy().astype(float),
            "traded_dear": g["traded_share_50bps"].to_numpy().astype(float),
        }
        for key, g in grid.group_by(keys, maintain_order=True)
    ]
    curves = pl.read_parquet(ARTIFACTS / "public/portfolio/equity_curves.parquet")
    config = load_portfolio_config("configs/portfolio.yaml")
    assert len(books) == RECORD["portfolios_simulated"] + 1 == 81
    assert published_gap(books, curves, config) < 1e-4
    assert all(np.isfinite(b["gross"]).all() for b in books)


def test_studio_never_reaches_the_holdout():
    last = pl.read_parquet(FILES / "studio_returns.parquet")["session_date"].max()
    assert str(last) == RECORD["window"][1] == RECORD["run"]["last_session_loaded"] == "2014-12-31"


def test_record_matches_the_configuration():
    assert not RECORD["uncommitted_changes"]
    assert (
        RECORD["terminal_config_sha256"]
        == load_terminal_config("configs/terminal.yaml").fingerprint()
    )
    assert RECORD["largest_cost_shortcut_error_a_year"] < FREE_GAP
