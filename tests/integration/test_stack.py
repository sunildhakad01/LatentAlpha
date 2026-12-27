"""Exercise every selected library in one process on Python 3.11 with random noise."""

import warnings

import cvxpy as cp
import duckdb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import polars as pl
import pytest
import shap
import statsmodels.api as sm
from deap import gp
from scipy import stats
from sklearn.linear_model import Ridge

RNG = np.random.default_rng(0)
X = RNG.standard_normal((400, 5))
Y = X[:, 0] + 0.1 * RNG.standard_normal(400)


def test_parquet_round_trip_polars_duckdb_pandas(tmp_path):
    path = tmp_path / "panel.parquet"
    pl.DataFrame({"d": [1, 1, 2], "x": [0.5, 1.5, 2.5]}).write_parquet(path)
    sql = "select d, avg(x) as m from read_parquet(?) group by d order by d"
    result = pl.from_arrow(duckdb.execute(sql, [str(path)]).to_arrow_table())
    assert result["m"].to_list() == [1.0, 2.5]
    pd.testing.assert_frame_equal(result.to_pandas(), pd.DataFrame({"d": [1, 2], "m": [1.0, 2.5]}))


def test_statistics_and_linear_model():
    hac = sm.OLS(Y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    assert hac.params[1] == pytest.approx(1, abs=0.05)
    assert stats.spearmanr(Ridge().fit(X, Y).predict(X), Y).statistic > 0.9


def test_lightgbm_ranker_is_deterministic_and_shap_explains_it():
    labels = pd.qcut(Y, 5, labels=False)
    options = {"n_estimators": 10, "n_jobs": 2, "deterministic": True, "verbosity": -1}

    def fit():
        ranker = lgb.LGBMRanker(random_state=0, force_row_wise=True, **options)
        return ranker.fit(X, labels, group=[40] * 10)

    first, second = fit(), fit()
    np.testing.assert_array_equal(first.predict(X), second.predict(X))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = shap.TreeExplainer(first).shap_values(X)
    assert np.abs(values).mean(axis=0).argmax() == 0


def test_cvxpy_solves_constrained_portfolio():
    w = cp.Variable(5)
    problem = cp.Problem(
        cp.Maximize(X[0] @ w - cp.sum_squares(w)), [cp.sum(w) == 0, cp.norm1(w) <= 1]
    )
    problem.solve()
    assert problem.status == cp.OPTIMAL
    assert abs(w.value.sum()) < 1e-6


def test_optuna_and_deap():
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(lambda t: t.suggest_float("x", -1, 1) ** 2, n_trials=5)
    assert len(study.trials) == 5
    # Trees are interpreted node by node later; gp.compile (which uses eval) is banned.
    grammar = gp.PrimitiveSetTyped("factor", [float], float)
    grammar.addPrimitive(np.add, [float, float], float, name="add")
    assert gp.PrimitiveTree(gp.genFull(grammar, 2, 2)).height == 2
