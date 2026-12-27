"""Inference and evaluation against references and known answers."""

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats

from latentalpha.factors.transforms import percentile_rank
from latentalpha.statistics import evaluation, inference, selection


def test_rank_ic_matches_scipy_with_ties_and_gaps():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 9, (40, 3)).astype(float), rng.normal(size=(40, 3))
    x[:5, 0], y[3:9, 1], x[:25, 2] = np.nan, np.nan, np.nan
    ic = evaluation.rank_ic(x, y)
    for j in (0, 1):
        ok = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
        assert ic[j] == pytest.approx(stats.spearmanr(x[ok, j], y[ok, j])[0])
    assert np.isnan(ic[2])  # only 15 pairs


def test_quintiles_returns_and_turnover_on_a_worked_case():
    factor = np.column_stack([np.arange(10.0), np.arange(10.0)])
    factor[[0, 9], 1] = factor[[9, 0], 1]  # one of two names in each extreme group swaps
    group = evaluation.quantile_groups(factor)
    assert group[:, 0].tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    returns = evaluation.quantile_returns(group, factor / 100)
    np.testing.assert_allclose(returns[:, 0], [0.005, 0.025, 0.045, 0.065, 0.085])
    turnover = evaluation.turnover(group, 1)
    assert np.isnan(turnover[0])
    assert turnover[1] == pytest.approx(0.5)


def test_rank_correlations_match_a_direct_calculation():
    x = np.random.default_rng(1).normal(size=(3, 50, 4))
    x[1] += x[0]
    x[2] = -x[0]
    scores = np.array([percentile_rank(f).ravel() for f in x])
    result = evaluation.rank_correlations(scores)
    centred = scores - 0.5
    assert result[0, 1] == pytest.approx(np.corrcoef(centred[0], centred[1])[0, 1])
    assert result[0, 2] == pytest.approx(-1)
    np.testing.assert_allclose(np.diag(result), 1)


def test_hac_lags_cover_the_label_overlap():
    assert inference.hac_lags(2457, 5) == 10
    assert inference.hac_lags(2457, 20) == 40
    assert inference.hac_lags(2457, 1) == 8


def test_hac_mean_matches_the_newey_west_formula():
    x = np.random.default_rng(2).normal(0.1, 1, 300)
    fit = inference.hac_mean(np.append(x, np.nan), 5)
    lags, e = fit["lags"], x - x.mean()
    variance = e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))
    assert fit["se"] == pytest.approx(np.sqrt(variance / 300**2 * 300 / 299))
    assert fit["mean"] == pytest.approx(x.mean())


def test_overlap_aware_errors_control_false_positives_where_naive_ones_do_not():
    rng = np.random.default_rng(3)
    naive = robust = covered = 0
    for run in range(300):
        noise = rng.normal(size=1504)
        x = np.convolve(noise, np.ones(5), mode="valid")  # true mean zero, overlap of five
        naive += sm.OLS(x, np.ones(len(x))).fit().pvalues[0] < 0.05
        robust += inference.hac_mean(x, 5)["p"] < 0.05
        low, high = inference.block_bootstrap_ci(x, 5, seed=run, draws=300)
        covered += low <= 0 <= high
    assert naive / 300 > 0.25
    assert robust / 300 < 0.11
    assert covered / 300 > 0.88


def test_bootstrap_is_reproducible_and_handles_short_series():
    x = np.random.default_rng(4).normal(size=400)
    assert inference.block_bootstrap_ci(x, 5, seed=1) == inference.block_bootstrap_ci(x, 5, seed=1)
    assert np.isnan(inference.block_bootstrap_ci(x[:30], 5, seed=1)).all()


def test_fdr_adjustment_on_a_hand_worked_case():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.5])
    np.testing.assert_allclose(
        inference.adjusted_p_values(p, "fdr_bh"), [0.04, 0.16 / 3, np.nan, 0.16 / 3, 0.5]
    )
    assert (inference.adjusted_p_values(p, "fdr_by")[[0, 1, 3]] > [0.04, 0.05, 0.05]).all()


def test_selection_rules_and_the_order_they_apply_in():
    ids = ["strong", "twin", "weak", "sparse", "unstable", "other"]
    correlations = np.eye(6)
    correlations[0, 1] = correlations[1, 0] = -0.9  # a mirror image is also redundant
    verdicts = selection.select(
        ids,
        coverage=np.array([1, 1, 1, 0.5, 1, 0.95]),
        t_statistics=np.array([-3, 2.5, 0.4, 5, 2, 1.2]),
        agreement=np.array([4, 4, 4, 4, 2, 3]),
        correlations=correlations,
    )
    assert [k for k, v in verdicts.items() if v.selected] == ["strong", "other"]
    assert verdicts["twin"].reason == "redundant with strong"
    assert "coverage" in verdicts["sparse"].reason
    assert "|t|" in verdicts["weak"].reason
    assert "2 of 4" in verdicts["unstable"].reason


def test_sign_agreement_counts_subperiods():
    assert selection.sign_agreement(np.repeat([1.0, 1, 1, -1], 10)) == 3
    assert selection.sign_agreement(np.repeat([-1.0, -1, np.nan, -1], 10)) == 3
