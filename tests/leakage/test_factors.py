"""Every registered factor and label, checked for look-ahead and boundary leaks."""

import numpy as np
import pytest
from factor_data import altered, noise_market

from latentalpha.factors.labels import forward_labels
from latentalpha.factors.registry import REGISTRY

T = 280
MARKET = noise_market(missing=0.002)
every_factor = pytest.mark.parametrize("factor", REGISTRY, ids=lambda f: f.id)


@every_factor
def test_changing_everything_after_t_changes_nothing_up_to_t(factor):
    rng = np.random.default_rng(1)

    def edit(name, x):
        x[..., T + 1 :] *= rng.uniform(0.2, 5, x[..., T + 1 :].shape)

    before, after = factor.compute(MARKET), factor.compute(altered(MARKET, edit))
    assert np.isfinite(before[:, T]).any()
    np.testing.assert_array_equal(before[:, : T + 1], after[:, : T + 1])
    assert not np.array_equal(before[:, T + 1 :], after[:, T + 1 :], equal_nan=True)


@every_factor
def test_lookback_is_neither_understated_nor_padded(factor):
    """Data before the stated window is irrelevant; its first session is used."""

    def wipe(last):
        def edit(name, x):
            x[..., : last + 1] = np.nan

        return altered(noise_market(), edit)

    full = factor.compute(noise_market())[:, T]
    np.testing.assert_array_equal(full, factor.compute(wipe(T - factor.lookback))[:, T])
    clipped = factor.compute(wipe(T - factor.lookback + 1))[:, T]
    assert not np.array_equal(full, clipped, equal_nan=True)


@every_factor
def test_price_adjustment_scale_is_irrelevant(factor):
    scale = np.random.default_rng(2).uniform(0.01, 100, (30, 1))

    def edit(name, x):
        if name.startswith("market"):
            x *= 7.0
        elif name == "volume":
            x /= scale
        else:
            x *= scale

    np.testing.assert_allclose(
        factor.compute(MARKET), factor.compute(altered(MARKET, edit)), rtol=1e-6, atol=1e-8
    )


@every_factor
def test_securities_do_not_affect_each_other(factor):
    if factor.id == "rs_composite":
        pytest.skip("ranks securities against each other by definition")

    def edit(name, x):
        if not name.startswith("market"):
            x[3] *= np.linspace(1, 9, x.shape[1]) ** 2

    before, after = factor.compute(MARKET), factor.compute(altered(MARKET, edit))
    others = np.arange(30) != 3
    np.testing.assert_array_equal(before[others], after[others])


def test_label_uses_exactly_its_entry_and_exit_opens():
    m, h = noise_market(), 5
    base = forward_labels(m, h).forward
    np.testing.assert_allclose(base[:, T], m.open[:, T + 6] / m.open[:, T + 1] - 1)

    for session in range(T - 2, T + 10):

        def edit(name, x, session=session):
            x[..., session] *= 1.5

        changed = not np.allclose(forward_labels(altered(m, edit), h).forward[:, T], base[:, T])
        assert changed == (session in (T + 1, T + 6))


def test_labels_carry_their_time_span_and_stop_at_the_end_of_the_data():
    m = noise_market()
    for h in (5, 10, 20):
        label = forward_labels(m, h)
        last = len(m.dates) - 1
        assert (label.start[T], label.end[T]) == (T + 1, T + 1 + h)
        assert np.isfinite(label.forward[:, last - h - 1]).all()
        assert np.isnan(label.forward[:, last - h :]).all()
        assert (label.relevance[:, last - h :] == -1).all()
        assert (label.end[last - h :] == -1).all()
