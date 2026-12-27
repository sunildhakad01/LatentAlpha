"""Pre-specified factor selection. The caller supplies one window of history only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_COVERAGE = 0.90
MIN_ABS_T = 1.0
SUBPERIODS = 4
MIN_AGREEING = 3
MAX_CORRELATION = 0.80


@dataclass(frozen=True)
class Verdict:
    selected: bool
    reason: str


def sign_agreement(ic: np.ndarray, parts: int = SUBPERIODS) -> int:
    """How many equal consecutive parts have a mean with the sign of the overall mean."""
    overall = np.sign(np.nanmean(ic))
    pieces = [piece for piece in np.array_split(ic, parts) if np.isfinite(piece).any()]
    return int(sum(np.sign(np.nanmean(piece)) == overall for piece in pieces))


def select(
    ids: list[str],
    *,
    coverage: np.ndarray,
    t_statistics: np.ndarray,
    agreement: np.ndarray,
    correlations: np.ndarray,
) -> dict[str, Verdict]:
    """Drop sparse, weak and unstable factors, then near-duplicates of stronger ones.

    The weak-signal screen is deliberately loose: combining weak signals is the job of
    the models. It is not evidence that a factor works.
    """
    verdicts: dict[str, Verdict] = {}
    kept: list[int] = []
    strength = np.abs(np.nan_to_num(t_statistics))
    for i in sorted(range(len(ids)), key=lambda k: (-strength[k], ids[k])):
        if not coverage[i] >= MIN_COVERAGE:
            verdict = Verdict(False, f"coverage below {MIN_COVERAGE:.0%}")
        elif strength[i] < MIN_ABS_T:
            verdict = Verdict(False, f"|t| below {MIN_ABS_T:g}")
        elif agreement[i] < MIN_AGREEING:
            verdict = Verdict(False, f"sign agrees in {agreement[i]} of {SUBPERIODS} subperiods")
        else:
            close = [j for j in kept if abs(correlations[i, j]) > MAX_CORRELATION]
            if close:
                verdict = Verdict(False, f"redundant with {ids[close[0]]}")
            else:
                verdict = Verdict(True, "selected")
                kept.append(i)
        verdicts[ids[i]] = verdict
    return {factor: verdicts[factor] for factor in ids}
