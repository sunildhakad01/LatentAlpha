"""Validate configuration files and print their fingerprints."""

import sys
from pathlib import Path

from latentalpha.config import (
    load_config,
    load_monitoring_config,
    load_portfolio_config,
    load_terminal_config,
)

LOADERS = {
    "portfolio": load_portfolio_config,
    "monitoring": load_monitoring_config,
    "terminal": load_terminal_config,
}


def main(paths: list[str]) -> int:
    failed = False
    for path in paths or sorted(str(p) for p in Path("configs").glob("*.yaml")):
        try:
            kind = Path(path).stem
            cfg = LOADERS.get(kind, load_config)(path)
        except (OSError, ValueError) as exc:
            failed = True
            print(f"FAIL {path}: {exc}", file=sys.stderr)
        else:
            name = getattr(cfg, "profile", kind)
            print(f"OK   {path} profile={name} sha256={cfg.fingerprint()[:16]}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
