"""Expanding walk-forward splits with label purging and a sealed final holdout.

Positions index a sorted sequence of trading dates. A label formed at position t is
known only at t + label_span, so a sample is usable on one side of a boundary only
if its label is fully observed before that boundary.
"""

from __future__ import annotations

import itertools
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Fold:
    train: range
    test: range


def walk_forward_folds(
    dates: Sequence[date],
    *,
    n_folds: int,
    test_days: int,
    min_train_days: int,
    label_span_days: int,
    embargo_days: int,
    holdout_start: date,
) -> list[Fold]:
    """Return chronological folds that lie entirely before the holdout.

    The final ``label_span_days`` before the holdout are dropped, because their labels
    would be computed from holdout prices.
    """
    if any(a >= b for a, b in itertools.pairwise(dates)):
        raise ValueError("dates must be strictly increasing")
    if min(n_folds, test_days, min_train_days, label_span_days) < 1 or embargo_days < 0:
        raise ValueError("fold sizes must be positive and embargo_days non-negative")
    holdout_pos = bisect_left(dates, holdout_start)
    if holdout_pos == len(dates):
        raise ValueError("holdout_start is after the last date: the holdout would be empty")

    dev_end = holdout_pos - label_span_days
    first_test = dev_end - n_folds * test_days
    folds = []
    for k in range(n_folds):
        test_start = first_test + k * test_days
        train_end = test_start - label_span_days - embargo_days
        if train_end < min_train_days:
            raise ValueError(
                f"fold {k} has {max(train_end, 0)} training days; {min_train_days} required"
            )
        folds.append(Fold(range(0, train_end), range(test_start, test_start + test_days)))
    return folds
