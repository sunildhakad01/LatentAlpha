"""Nothing learned may depend on sessions outside the training window."""

from dataclasses import replace

import numpy as np
import pytest
from factor_data import modelling_data

from latentalpha.models import tuning
from latentalpha.models.estimators import Spec, fit
from latentalpha.models.experiment import feature_sets

DATA, CONFIG = modelling_data()
FOLD = DATA.folds(CONFIG.models.validation_years, CONFIG.validation.embargo_days)[0]
FAST = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20}
SPECS = [
    Spec("ridge", {"alpha": 10.0}),
    Spec("ridge", {"alpha": 10.0}, pca=True),
    Spec("elastic_net", {"alpha": 1e-4, "l1_ratio": 0.2}),
    Spec("lgbm_regressor", FAST, early_stopping_days=60),
    Spec("lgbm_regressor", FAST, pca=True),
    Spec("lgbm_ranker", FAST, early_stopping_days=60),
]


def scrambled(sessions):
    """The same data with every input, target and factor IC altered on ``sessions``."""
    rng = np.random.default_rng(0)
    rows = DATA.rows(sessions)
    x, y, relevance, ics = (a.copy() for a in (DATA.x, DATA.y, DATA.relevance, DATA.ics))
    x[rows] = rng.normal(5, 3, x[rows].shape)
    y[rows] = rng.normal(5, 3, len(rows))
    relevance[rows] = rng.integers(0, 5, len(rows))
    ics[:, sessions] = rng.normal(0.5, 1, (len(ics), len(sessions)))
    return replace(DATA, x=x, y=y, relevance=relevance, ics=ics)


OUTSIDE = np.setdiff1d(np.unique(DATA.session), FOLD.train)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: f"{s.kind}{'_pca' if s.pca else ''}")
def test_fitting_ignores_every_session_outside_the_training_window(spec):
    columns = np.arange(8)
    ours, theirs = (
        fit(spec, d, FOLD.train, columns, seed=1, threads=2) for d in (DATA, scrambled(OUTSIDE))
    )
    rows = DATA.rows(FOLD.validation)
    np.testing.assert_array_equal(ours.predict(DATA, rows), theirs.predict(DATA, rows))
    # The scramble is strong enough to matter if it were seen.
    seen = fit(spec, scrambled(FOLD.train[-50:]), FOLD.train, columns, seed=1, threads=2)
    assert not np.array_equal(ours.predict(DATA, rows), seen.predict(DATA, rows))


def test_preprocessing_statistics_come_from_training_rows_only():
    model = fit(SPECS[0], DATA, FOLD.train, np.arange(5), seed=1, threads=2)
    x = DATA.x[DATA.rows(FOLD.train)][:, :5]
    np.testing.assert_allclose(
        model.preprocessing["impute"].statistics_, np.nanmedian(x, axis=0), atol=1e-7
    )


def test_feature_sets_ignore_later_sessions():
    ours, theirs = feature_sets(DATA, FOLD.train), feature_sets(scrambled(OUTSIDE), FOLD.train)
    assert ours.keys() == theirs.keys()
    for name in ours:
        np.testing.assert_array_equal(ours[name], theirs[name])


def test_tuning_never_reads_a_validation_year():
    def tune(data):
        folds = data.folds(CONFIG.models.tuning_years, 21)
        folds[-1] = replace(folds[-1], validation=np.intersect1d(folds[-1].validation, FOLD.train))
        found = tuning.search(
            "lgbm_regressor",
            data,
            folds,
            [np.arange(5)],
            trials=3,
            penalty=0.5,
            seed=1,
            threads=2,
            starting=FAST | {"learning_rate": 0.05, "max_depth": 3},
            early_stopping_days=60,
        )
        return found.trials

    ours = tune(DATA)
    assert ours == tune(scrambled(OUTSIDE))
    assert len(ours) == 3
    assert ours[0]["params"]["learning_rate"] == 0.05  # starting values go first
