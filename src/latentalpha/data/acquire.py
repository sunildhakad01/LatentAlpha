"""Obtain, verify and extract the raw archive. Every step can be repeated safely."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import httpx

from latentalpha.data import kaggle_us

_CHUNK = 1 << 20


class ChecksumError(ValueError):
    """The archive is not the pinned dataset version, or is incomplete."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _download(url: str) -> Iterator[bytes]:
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        yield from response.iter_bytes(_CHUNK)


def _local(path: Path) -> Iterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            yield chunk


def _store_verified(chunks: Iterable[bytes], target: Path, expected: str) -> None:
    """Write to a temporary name; the final name only ever holds verified bytes."""
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    try:
        with partial.open("wb") as handle:
            for chunk in chunks:
                digest.update(chunk)
                handle.write(chunk)
        if digest.hexdigest() != expected:
            raise ChecksumError(
                f"SHA-256 mismatch: expected {expected}, got {digest.hexdigest()}. "
                "The file is incomplete or a different dataset version."
            )
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def acquire(
    raw_dir: Path,
    *,
    local_archive: Path | None = None,
    expected_sha256: str = kaggle_us.ARCHIVE_SHA256,
) -> Path:
    """Return a verified archive in ``raw_dir``, downloading only when needed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "kaggle_us_stocks.zip"
    if target.exists() and sha256_file(target) == expected_sha256:
        return target
    chunks = _local(local_archive) if local_archive else _download(kaggle_us.ARCHIVE_URL)
    _store_verified(chunks, target, expected_sha256)
    manifest = {
        **kaggle_us.PROVENANCE,
        "dataset_version": f"3+{expected_sha256[:12]}",
        "sha256": expected_sha256,
        "bytes": target.stat().st_size,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "retrieved_from": "user-provided archive" if local_archive else kaggle_us.ARCHIVE_URL,
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def extract(archive: Path, out_dir: Path) -> Path:
    """Extract ``Stocks/`` and ``ETFs/`` once per archive version.

    The archive repeats every file under ``Data/``; those copies are ignored. The
    destination appears only when complete, so an interrupted run cannot be mistaken
    for a finished one.
    """
    destination = out_dir / sha256_file(archive)[:12]
    if destination.exists():
        return destination
    staging = out_dir / f"{destination.name}.part"
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as bundle:
        wanted = []
        for info in bundle.infolist():
            parts = PurePosixPath(info.filename).parts
            if len(parts) == 2 and parts[0] in {"Stocks", "ETFs"}:
                if not parts[1].endswith(kaggle_us.SUFFIX):
                    raise ValueError(f"unexpected archive member {info.filename!r}")
                wanted.append(info)
        if not wanted:
            raise ValueError("archive has no Stocks/ or ETFs/ files")
        bundle.extractall(staging, wanted)
    os.replace(staging, destination)
    return destination
