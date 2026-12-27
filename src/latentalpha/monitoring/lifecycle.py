"""Warnings, retraining and promotion rules. Nothing here changes a model.

Every rule returns a finding for a person to read. The selected model is stored in committed
research results, and this module has no way to write them.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from latentalpha.config import LifecycleConfig
from latentalpha.data.calendar import sessions
from latentalpha.factors.panel import Matrix
from latentalpha.monitoring import decay
from latentalpha.statistics import inference

CHECK_EVERY = 21


def freshness(
    last_session: date, as_of: date, price_coverage: float, config: LifecycleConfig
) -> dict:
    """Age of the data in completed exchange sessions, and members without a price."""
    if as_of < last_session:
        raise ValueError("the data are newer than the check")
    age = max(sessions(last_session, as_of).height - 1, 0)
    reasons = []
    if age > config.max_age_sessions:
        reasons.append(f"data are {age} sessions old")
    if price_coverage < config.min_price_coverage:
        reasons.append(f"only {price_coverage:.0%} of members have a price")
    return {"age_sessions": age, "warning": bool(reasons), "reasons": reasons}


def sustained(flags: Matrix, checks: int) -> Matrix:
    """True where a flag has been raised at ``checks`` consecutive checks, including now."""
    flags = np.asarray(flags, dtype=bool)
    out = np.zeros(flags.shape, dtype=bool)
    if flags.shape[-1] < checks:
        return out
    out[..., checks - 1 :] = np.lib.stride_tricks.sliding_window_view(flags, checks, axis=-1).all(
        axis=-1
    )
    return out


def month_ends(dates: list, first: int = 0) -> list[int]:
    """Last session of each complete month. The final month counts only if another follows."""
    return [t for t in range(first, len(dates) - 1) if dates[t].month != dates[t + 1].month]


def retraining(deteriorated: bool, drifted: bool, scheduled: bool) -> list[str]:
    """Reasons to train a challenger. The selected model stays in place."""
    reasons = {
        "scheduled yearly refit": scheduled,
        "sustained IC deterioration": deteriorated,
        "sustained distribution shift": drifted,
    }
    return [name for name, raised in reasons.items() if raised]


def promotion(
    challenger: Matrix,
    incumbent: Matrix,
    *,
    horizon: int,
    unused_data: bool,
    tests_passed: bool,
    owner_approved: bool,
    config: LifecycleConfig,
    seed: int,
) -> dict:
    """Whether a challenger may replace the selected model. All conditions are required."""
    both = np.isfinite(challenger) & np.isfinite(incumbent)
    ours, theirs = challenger[both], incumbent[both]
    low, high = inference.block_bootstrap_ci(
        ours - theirs, horizon, seed=seed, level=config.promotion_level
    )
    own_low, _ = inference.block_bootstrap_ci(ours, horizon, seed=seed)
    conditions = {
        "data_not_used_before": unused_data,
        "enough_sessions": len(ours) >= config.promotion_min_sessions,
        "better_than_selected_model": bool(low > 0),
        "own_ic_above_zero": bool(own_low > 0),
        "tests_passed": tests_passed,
        "owner_approved": owner_approved,
    }
    return {
        "sessions": len(ours),
        "ic_difference": float((ours - theirs).mean()) if len(ours) else None,
        "ci_low": low,
        "ci_high": high,
        "conditions": conditions,
        "may_be_promoted": all(conditions.values()),
    }


def alarm_rates(
    noise: Matrix, windows: tuple[int, int], checks: int, *, seed: int, draws: int = 2000
) -> list[dict]:
    """How often the deterioration rule fires for a known true IC.

    Paths of four years are built from blocks of real daily IC deviations. In the last row
    the IC falls to zero after two years.
    """
    noise = noise[np.isfinite(noise)] - np.nanmean(noise)
    length, block = 4 * decay.YEAR, 63
    if len(noise) < 2 * block:
        raise ValueError("too few sessions to simulate alarms")
    starts = np.random.default_rng(seed).integers(
        0, len(noise) - block + 1, (draws, length // block)
    )
    paths = noise[starts[:, :, None] + np.arange(block)].reshape(draws, length)
    when = np.arange(windows[1], length + 1, CHECK_EVERY)
    level = np.arange(length) < length // 2

    def fired(ic: Matrix) -> Matrix:
        total = np.concatenate([np.zeros((draws, 1)), np.cumsum(ic, axis=1)], axis=1)
        low = [(total[:, when] - total[:, when - n]) < 0 for n in windows]
        return sustained(low[0] & low[1], checks)

    rows = []
    for mean in (0.0, 0.01, 0.02, 0.04):
        rows.append(
            {
                "true_ic": mean,
                "then": mean,
                "alarm_within_four_years": float(fired(paths + mean).any(axis=1).mean()),
            }
        )
    found = fired(paths + 0.04 * level)
    late = (when > length // 2) & (when <= length // 2 + decay.YEAR)
    rows.append(
        {
            "true_ic": 0.04,
            "then": 0.0,
            "alarm_within_four_years": float(found.any(axis=1).mean()),
            "alarm_within_a_year_of_the_fall": float(found[:, late].any(axis=1).mean()),
        }
    )
    return rows
