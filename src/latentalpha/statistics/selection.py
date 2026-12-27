"""Pre-specified factor selection. The caller supplies one window of history only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from latentalpha.statistics import evaluation, inference

MIN_COVERAGE = 0.90
MIN_ABS_T = 1.0
SUBPERIODS = 4
MIN_AGREEING = 3
MAX_CORRELATION = 0.80


@dataclass(frozen=True)
class Verdict:
    selected: bool
    reason: str

    @property
    def approved(self) -> bool:
        """Passed coverage, strength and stability, whether or not it was redundant."""
        return self.selected or self.reason.startswith("redundant")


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


def select_window(
    window: np.ndarray,
    ids: list[str],
    *,
    ics: np.ndarray,
    coverage: np.ndarray,
    scores: np.ndarray,
    session_of_score: np.ndarray,
    horizon: int,
) -> tuple[dict[str, Verdict], np.ndarray]:
    """Run the fixed selection rules on the sessions in ``window`` and nothing else.

    ``ics`` and ``coverage`` have one column per session; ``scores`` has one per member
    and session, whose session position is ``session_of_score``.
    """
    correlations = evaluation.rank_correlations(scores[:, window[session_of_score]])
    verdicts = select(
        ids,
        coverage=np.nanmean(coverage[:, window], axis=1),
        t_statistics=np.array([inference.hac_mean(ic[window], horizon)["t"] for ic in ics]),
        agreement=np.array([sign_agreement(ic[window]) for ic in ics]),
        correlations=correlations,
    )
    return verdicts, correlations
