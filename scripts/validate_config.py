"""Validate configuration files and print their fingerprints."""

import sys
from pathlib import Path

from latentalpha.config import load_config


def main(paths: list[str]) -> int:
    failed = False
    for path in paths or sorted(str(p) for p in Path("configs").glob("*.yaml")):
        try:
            cfg = load_config(path)
        except (OSError, ValueError) as exc:
            failed = True
            print(f"FAIL {path}: {exc}", file=sys.stderr)
        else:
            print(f"OK   {path} profile={cfg.profile} sha256={cfg.fingerprint()[:16]}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
