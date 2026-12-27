import json

import pytest

from latentalpha.data.acquire import ChecksumError, acquire, extract, sha256_file

MEMBERS = {
    "Stocks/a.us.txt": "x",
    "ETFs/b.us.txt": "y",
    "Data/Stocks/a.us.txt": "duplicate",
}


def test_local_archive_is_verified_and_recorded(tmp_path, make_zip):
    source = make_zip(MEMBERS)
    digest = sha256_file(source)
    stored = acquire(tmp_path / "raw", local_archive=source, expected_sha256=digest)
    manifest = json.loads((tmp_path / "raw/manifest.json").read_text())
    assert sha256_file(stored) == digest == manifest["sha256"]
    assert manifest["retrieved_from"] == "user-provided archive"
    assert {"license_declared", "retrieved_at", "adjustment", "dataset_version"} <= set(manifest)


def test_wrong_checksum_leaves_nothing_behind(tmp_path, make_zip):
    with pytest.raises(ChecksumError):
        acquire(tmp_path / "raw", local_archive=make_zip(MEMBERS), expected_sha256="0" * 64)
    assert list((tmp_path / "raw").iterdir()) == []


def test_truncated_file_from_an_interrupted_copy_is_replaced(tmp_path, make_zip):
    source = make_zip(MEMBERS)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "kaggle_us_stocks.zip").write_bytes(source.read_bytes()[:50])
    digest = sha256_file(source)
    assert sha256_file(acquire(raw, local_archive=source, expected_sha256=digest)) == digest


def test_verified_archive_is_not_fetched_again(tmp_path, make_zip):
    source = make_zip(MEMBERS)
    digest = sha256_file(source)
    first = acquire(tmp_path / "raw", local_archive=source, expected_sha256=digest)
    before = first.stat().st_mtime_ns
    source.unlink()  # a second read or download would now fail
    again = acquire(tmp_path / "raw", local_archive=source, expected_sha256=digest)
    assert again.stat().st_mtime_ns == before


def test_extraction_is_idempotent_and_skips_duplicate_tree(tmp_path, make_zip):
    archive = make_zip(MEMBERS)
    out = extract(archive, tmp_path / "x")
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert files == ["ETFs/b.us.txt", "Stocks/a.us.txt"]
    (out / "marker").touch()
    assert extract(archive, tmp_path / "x") == out
    assert (out / "marker").exists()


def test_leftovers_of_an_interrupted_extraction_are_discarded(tmp_path, make_zip):
    archive = make_zip(MEMBERS)
    stale = tmp_path / "x" / f"{sha256_file(archive)[:12]}.part" / "Stocks" / "junk.us.txt"
    stale.parent.mkdir(parents=True)
    stale.touch()
    assert not (extract(archive, tmp_path / "x") / "Stocks" / "junk.us.txt").exists()


def test_unexpected_members_are_rejected(tmp_path, make_zip):
    with pytest.raises(ValueError, match="unexpected archive member"):
        extract(make_zip({"Stocks/run.py": "x"}), tmp_path / "x")
    with pytest.raises(ValueError, match="no Stocks"):
        extract(make_zip({"../../evil.us.txt": "x"}, "evil.zip"), tmp_path / "x")
