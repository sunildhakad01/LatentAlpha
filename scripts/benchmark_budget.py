"""Measure compute cost at research-profile panel sizes, using random noise.

The inputs are synthetic noise with no financial meaning. Only time and memory are
reported; no predictive metric is computed.
"""

import json
import resource
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from latentalpha.config import load_config


def main(config_path: str, out: Path | None) -> None:
    cfg = load_config(config_path)
    n_sec, n_factors = cfg.universe.max_securities, cfg.factors.initial_count
    n_days = 2600  # about the longest training window before the holdout
    rng = np.random.default_rng(cfg.seed)
    x = rng.standard_normal((n_sec * n_days, n_factors), dtype=np.float32)
    relevance = rng.integers(0, 5, size=len(x))

    start = time.perf_counter()
    data = lgb.Dataset(x, relevance, group=np.full(n_days, n_sec), free_raw_data=False)
    params = {
        "objective": "lambdarank",
        "num_leaves": 31,
        "num_threads": cfg.compute.threads,
        "deterministic": True,
        "force_row_wise": True,
        "seed": cfg.seed,
        "verbosity": -1,
    }
    lgb.train(params, data, num_boost_round=100)
    fit_seconds = time.perf_counter() - start

    # A depth-4 expression costs a handful of panel-wide operations like this one.
    panel = x[:, 0].reshape(n_days, n_sec)
    start = time.perf_counter()
    for _ in range(5):
        panel.argsort(axis=1).argsort(axis=1)
    rank_seconds = (time.perf_counter() - start) / 5

    report = {
        "input": "random noise; timings and memory only",
        "profile": cfg.profile,
        "rows": len(x),
        "factors": n_factors,
        "threads": cfg.compute.threads,
        "factor_matrix_mb": round(x.nbytes / 1e6),
        "lambdarank_100_trees_seconds": round(fit_seconds, 1),
        "cross_sectional_rank_seconds": round(rank_seconds, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }
    print(json.dumps(report, indent=2))
    if out:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None)
