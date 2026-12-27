"""Nothing the monitors say at a date may depend on later data. Synthetic noise only."""

import numpy as np
from factor_data import altered, modelling_market

from latentalpha.config import load_config, load_monitoring_config
from latentalpha.factors.labels import forward_labels
from latentalpha.factors.panel import change
from latentalpha.monitoring import decay, regimes
from latentalpha.monitoring.experiment import drift_rows, factor_study
from latentalpha.statistics import evaluation

MARKET = modelling_market()
SETTINGS = load_monitoring_config("configs/monitoring.yaml")
CONFIG = load_config("configs/demo.yaml")
CUT = 900  # inside 2013


def scrambled(cut=CUT):
    rng = np.random.default_rng(1)

    def edit(_name, matrix):
        matrix[..., cut + 1 :] *= np.exp(rng.normal(0, 0.5, matrix[..., cut + 1 :].shape))

    return altered(MARKET, edit)


def test_regimes_ignore_the_future():
    before = regimes.classify(MARKET.market_close, SETTINGS.regimes)
    after = regimes.classify(scrambled().market_close, SETTINGS.regimes)
    np.testing.assert_array_equal(before["regime"][: CUT + 1], after["regime"][: CUT + 1])
    np.testing.assert_array_equal(
        before["volatility_percentile"][: CUT + 1], after["volatility_percentile"][: CUT + 1]
    )
    assert (before["regime"][CUT + 1 :] != after["regime"][CUT + 1 :]).any()


def test_rolling_ic_uses_only_completed_labels():
    def seen(m):
        value = np.where(m.member, change(m.close, 5), np.nan)
        ic = evaluation.rank_ic(value, forward_labels(m, 20).forward)
        return decay.rolling(decay.known(ic, 20, 1), 63)[0]

    before, after = seen(MARKET), seen(scrambled())
    assert np.isfinite(before[CUT])
    np.testing.assert_allclose(before[: CUT + 1], after[: CUT + 1], atol=1e-12)
    assert not np.allclose(before[CUT + 21 :], after[CUT + 21 :], equal_nan=True)


def test_every_dated_output_of_the_study_ignores_the_future():
    folds = [{"year": 2013, "train": [MARKET.dates[260], MARKET.dates[720]]}]
    last = MARKET.dates[CUT]
    runs = [factor_study(m, folds, CONFIG, SETTINGS) for m in (MARKET, scrambled())]
    checked = 0
    for name in ("rolling", "behaviour", "shape", "drift"):
        old, new = ([r for r in run[name] if r["session_date"] <= last] for run in runs)
        assert repr(old) == repr(new), name
        checked += len(old)
        assert repr(runs[0][name]) != repr(runs[1][name])
    assert checked > 100
    old, new = ([r for r in run["correlations"] if r["last_session"] <= last] for run in runs)
    assert old and old == new


def test_drift_references_are_training_observations():
    """The window under test never overlaps the training sessions, and changing it does not
    change the reference."""
    value = np.where(MARKET.member, change(MARKET.close, 5), np.nan)
    year = 2012
    first = next(t for t, d in enumerate(MARKET.dates) if d.year == year + 1)
    end = first - 28
    folds = [{"year": year + 1, "train": [MARKET.dates[260], MARKET.dates[end]]}]

    def rows(v):
        return drift_rows("f", v, MARKET.member, MARKET.dates, folds, SETTINGS)

    changed = value.copy()
    changed[:, end + 1 :] += 1
    before, after = rows(value), rows(changed)
    assert before[0]["sessions"] == MARKET.dates.index(before[0]["session_date"]) - end
    assert all(r["sessions"] <= 63 for r in before)
    for a, b in zip(before, after, strict=True):
        assert (a["usual_psi"], a["missing_reference"]) == (b["usual_psi"], b["missing_reference"])
        assert b["warning"] and b["psi"] > 1
