"""Stocks outside the universe must not influence anything measured inside it.

Audit finding D4: these mistakes went unnoticed because every invented stock was a member.
"""

from dataclasses import fields, replace

import numpy as np
from factor_data import modelling_data, modelling_market, noise_market

from latentalpha.backtesting import experiment
from latentalpha.config import load_portfolio_config
from latentalpha.discovery.experiment import symbolic_values
from latentalpha.discovery.expression import parse
from latentalpha.models.dataset import build_dataset
from latentalpha.portfolio.signals import SIGNALS, score_members, weekly_schedule

DATA, RESEARCH = modelling_data()
MARKET = modelling_market()
N = len(MARKET.security_ids)
CONFIG = load_portfolio_config("configs/portfolio.yaml").model_copy(
    update={"long_only_names": (4, 8), "risk_adjusted_names": 12, "long_short_names": 6}
)
PARAMS = {
    "ridge": {"alpha": 100.0},
    "lgbm_regressor_tuned": {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1},
}


def with_strangers():
    """The same market plus twelve wildly rising or falling stocks that are never members."""
    strangers = noise_market(securities=12, sessions=len(MARKET.dates), seed=77)
    drift = np.exp(np.linspace(-0.01, 0.01, 12)[:, None] * np.arange(len(MARKET.dates)))
    joined = {}
    for field in fields(MARKET):
        ours = getattr(MARKET, field.name)
        if field.name in ("open", "high", "low", "close", "volume"):
            joined[field.name] = np.vstack([ours, getattr(strangers, field.name) * drift])
    return replace(
        MARKET,
        security_ids=[*MARKET.security_ids, *(f"zz{i}" for i in range(12))],
        member=np.vstack([MARKET.member, np.zeros_like(strangers.member)]),
        **joined,
    )


CROWDED = with_strangers()
CROWDED_DATA = build_dataset(CROWDED, RESEARCH)


def test_features_targets_and_daily_ic_ignore_strangers():
    for name in ("x", "y", "relevance", "session", "security", "ics", "coverage"):
        np.testing.assert_array_equal(getattr(DATA, name), getattr(CROWDED_DATA, name), name)


def test_expression_values_ignore_strangers():
    hall = [type("C", (), {"tree": parse("minimum(mom_20, rev_1)", DATA.features)})()]
    np.testing.assert_array_equal(
        symbolic_values(MARKET, hall), symbolic_values(CROWDED, hall)[:, :N]
    )


def test_scores_portfolios_and_benchmark_ignore_strangers():
    one = score_members(MARKET, DATA, RESEARCH, PARAMS, "negate(rev_1)")
    two = score_members(CROWDED, CROWDED_DATA, RESEARCH, PARAMS, "negate(rev_1)")
    first = int(DATA.folds(RESEARCH.models.validation_years, 21)[0].validation[0])
    schedule = weekly_schedule(MARKET.dates, first)[:12]
    for name in SIGNALS:
        np.testing.assert_array_equal(one[name], two[name][:N], name)
        # A stranger with a score still may not be bought.
        tempting = np.where(CROWDED.member, two[name], 1e9)
        ours = experiment.plans(MARKET, one[name], schedule, CONFIG)
        theirs = experiment.plans(CROWDED, tempting, schedule, CONFIG)
        for build, plan in ours.items():
            for trade, weights in plan.targets.items():
                other = theirs[build].targets[trade]
                np.testing.assert_allclose(weights, other[:N], atol=1e-9)
                assert not other[N:].any()
    ours, theirs = (experiment.benchmark_plans(m, schedule) for m in (MARKET, CROWDED))
    for trade, weights in ours.targets.items():
        np.testing.assert_array_equal(np.append(weights, np.zeros(12)), theirs.targets[trade])
