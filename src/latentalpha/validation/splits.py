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

import numpy as np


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


@dataclass(frozen=True)
class YearFold:
    """One expanding window. Both arrays hold session positions."""

    year: int
    train: np.ndarray
    validation: np.ndarray
    purged: int  # sessions whose label would overlap the validation year
    embargoed: int  # further sessions left out as a safety gap


def yearly_folds(
    dates: Sequence[date],
    label_end: Sequence[date | None],
    usable: np.ndarray,
    years: Sequence[int],
    *,
    embargo_days: int,
) -> list[YearFold]:
    """Train on everything before each year whose label is complete before that year.

    ``label_end[i]`` is the session at whose open the label formed on ``dates[i]`` is
    known. None means that it ends after the loaded data, so the row is never used.
    """
    if any(a >= b for a, b in itertools.pairwise(dates)):
        raise ValueError("dates must be strictly increasing")
    known = np.array([end is not None for end in label_end]) & usable
    year_of = np.array([d.year for d in dates])
    folds = []
    for year in years:
        validation = np.nonzero((year_of == year) & known)[0]
        if not len(validation):
            raise ValueError(f"no usable sessions in {year}")
        start = bisect_left(dates, date(year, 1, 1))
        earlier = [i for i in range(start) if known[i]]
        complete = [i for i in earlier if label_end[i] < dates[start]]
        train = [i for i in complete if label_end[i] < dates[max(start - embargo_days, 0)]]
        if not train:
            raise ValueError(f"no training sessions before {year}")
        folds.append(
            YearFold(
                year=year,
                train=np.array(train),
                validation=validation,
                purged=len(earlier) - len(complete),
                embargoed=len(complete) - len(train),
            )
        )
    return folds
