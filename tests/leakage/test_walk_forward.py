import itertools
from datetime import date, timedelta
from pathlib import Path

import pytest

from latentalpha.config import load_config
from latentalpha.validation.splits import walk_forward_folds

DATES = [date(2020, 1, 1) + timedelta(days=i) for i in range(400)]
HOLDOUT = DATES[300]
ARGS = {
    "n_folds": 3,
    "test_days": 50,
    "min_train_days": 60,
    "label_span_days": 6,
    "embargo_days": 5,
    "holdout_start": HOLDOUT,
}


def test_no_training_label_reaches_the_test_window():
    for fold in walk_forward_folds(DATES, **ARGS):
        last_label_observed = fold.train[-1] + ARGS["label_span_days"]
        assert last_label_observed + ARGS["embargo_days"] < fold.test[0]


def test_no_label_reaches_the_holdout():
    folds = walk_forward_folds(DATES, **ARGS)
    assert DATES[folds[-1].test[-1] + ARGS["label_span_days"]] < HOLDOUT


def test_purge_is_exact_not_wasteful():
    fold = walk_forward_folds(DATES, **ARGS)[-1]
    assert DATES[fold.test[-1] + ARGS["label_span_days"] + 1] == HOLDOUT
    assert fold.train[-1] + ARGS["label_span_days"] + ARGS["embargo_days"] + 1 == fold.test[0]


def test_test_windows_are_chronological_contiguous_and_disjoint():
    folds = walk_forward_folds(DATES, **ARGS)
    assert len(folds) == 3
    for earlier, later in itertools.pairwise(folds):
        assert earlier.test.stop == later.test.start
        assert len(earlier.train) < len(later.train)


def test_holdout_dates_do_not_influence_folds():
    assert walk_forward_folds(DATES, **ARGS) == walk_forward_folds(DATES[:301], **ARGS)


@pytest.mark.parametrize(
    "change",
    [
        {"min_train_days": 200},
        {"label_span_days": 0},
        {"embargo_days": -1},
        {"holdout_start": date(2030, 1, 1)},
    ],
)
def test_invalid_geometry_is_rejected(change):
    with pytest.raises(ValueError):
        walk_forward_folds(DATES, **(ARGS | change))


def test_unsorted_dates_are_rejected():
    with pytest.raises(ValueError, match="increasing"):
        walk_forward_folds(DATES[::-1], **ARGS)


@pytest.mark.parametrize("profile", ["demo", "research"])
def test_profile_folds_fit_the_available_history(profile):
    """Uses weekdays, which slightly overcount trading days, less 4% for holidays."""
    cfg = load_config(Path(__file__).parents[2] / f"configs/{profile}.yaml")
    n = (cfg.data.end - cfg.data.start).days
    days = [cfg.data.start + timedelta(days=i) for i in range(n + 1)]
    weekdays = [d for d in days if d.weekday() < 5]
    trading = [d for i, d in enumerate(weekdays) if i % 25]
    v = cfg.validation
    folds = walk_forward_folds(
        trading,
        n_folds=v.n_folds,
        test_days=v.test_days,
        min_train_days=v.min_train_days,
        label_span_days=cfg.labels.max_label_span_days,
        embargo_days=v.embargo_days,
        holdout_start=v.holdout_start,
    )
    assert len(folds) == v.n_folds
    assert trading[folds[-1].test[-1]] < v.holdout_start
