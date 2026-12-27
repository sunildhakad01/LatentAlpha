"""Distribution comparisons against training observations.

Bins: ``bins`` groups holding equal shares of the reference, with open ends. Tied edges are
merged. A share below ``floor`` is raised to it. Missing values never enter a distance; their
share is reported on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance

from latentalpha.config import DriftConfig
from latentalpha.factors.panel import Matrix

GRID = (np.arange(1000) + 0.5) / 1000
MIN_VALUES = 100


@dataclass(frozen=True)
class Reference:
    """What must be remembered about the training values of one factor."""

    edges: Matrix  # inner bin edges
    shares: Matrix
    grid: Matrix  # 1,000 quantiles
    scale: float  # interquartile range, or the standard deviation if that is zero
    missing: float
    status: str  # ok, constant or no_data


def reference(values: Matrix, config: DriftConfig) -> Reference:
    present = values[np.isfinite(values)]
    missing = 1 - len(present) / len(values) if len(values) else 1.0
    empty = np.array([])
    if len(present) < MIN_VALUES:
        return Reference(empty, empty, empty, np.nan, missing, "no_data")
    if np.ptp(present) == 0:
        return Reference(empty, empty, present[:1], 0.0, missing, "constant")
    edges = np.unique(np.quantile(present, np.arange(1, config.bins) / config.bins))
    low, high = np.quantile(present, [0.25, 0.75])
    return Reference(
        edges=edges,
        shares=_shares(present, edges),
        grid=np.quantile(present, GRID),
        scale=float(high - low) or float(present.std()),
        missing=missing,
        status="ok",
    )


def _shares(present: Matrix, edges: Matrix) -> Matrix:
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    return counts / len(present)


def psi(expected: Matrix, actual: Matrix, floor: float) -> float:
    e, a = np.maximum(expected, floor), np.maximum(actual, floor)
    return float(((a - e) * np.log(a / e)).sum())


def compare(base: Reference, values: Matrix, config: DriftConfig) -> dict:
    """PSI and Wasserstein distance (in reference interquartile ranges), or a reason why not.

    Wasserstein uses 1,000 quantiles of each side, so the extreme 0.05% are not seen.
    """
    present = values[np.isfinite(values)]
    out = {
        "values": len(present),
        "missing_share": 1 - len(present) / len(values) if len(values) else 1.0,
        "missing_reference": base.missing,
        "psi": None,
        "wasserstein": None,
        "status": base.status,
    }
    if base.status == "no_data":
        return out | {"status": "no_reference"}
    if len(present) < MIN_VALUES:
        return out | {"status": "no_data"}
    if base.status == "constant":
        same = np.ptp(present) == 0 and present[0] == base.grid[0]
        return out | {"status": "constant" if same else "constant_reference_changed"}
    out["psi"] = psi(base.shares, _shares(present, base.edges), config.floor)
    grid = np.quantile(present, GRID)
    out["wasserstein"] = float(wasserstein_distance(base.grid, grid) / base.scale)
    if np.ptp(present) == 0:
        out["status"] = "constant_now"
    return out


def usual(blocks: list[dict], quantile: float) -> dict[str, float | None]:
    """Distances that blocks of the training period itself reach.

    Values in one session move together, so even without lasting change a window differs
    from the long-run distribution. Fixed limits ignore that.
    """
    out = {}
    for name in ("psi", "wasserstein"):
        found = [b[name] for b in blocks if b[name] is not None]
        out[f"usual_{name}"] = float(np.quantile(found, quantile)) if len(found) >= 4 else None
    return out


def warning(row: dict, config: DriftConfig) -> bool:
    """A prompt to look, not proof that a model failed."""
    if row["status"] in ("no_data", "constant_reference_changed", "constant_now"):
        return True
    if row["missing_share"] - row["missing_reference"] > config.missing_increase:
        return True
    if row["psi"] is None or row["usual_psi"] is None:
        return False
    return row["psi"] > config.psi_warning and row["psi"] > row["usual_psi"]


def summary(values: Matrix) -> dict[str, float | None]:
    present = values[np.isfinite(values)]
    out: dict[str, float | None] = {
        "missing_share": 1 - len(present) / len(values) if len(values) else 1.0
    }
    names = ("p05", "p25", "p50", "p75", "p95")
    if not len(present):
        return out | dict.fromkeys(("mean", "std", *names))
    out |= {"mean": float(present.mean()), "std": float(present.std())}
    return out | dict(
        zip(names, np.quantile(present, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(), strict=True)
    )
