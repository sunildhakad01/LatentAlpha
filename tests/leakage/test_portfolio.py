"""Decisions may use nothing after their own close, and trades happen later still."""

from datetime import date

import numpy as np
import pytest
from factor_data import altered, modelling_data, modelling_market

from latentalpha.backtesting import experiment
from latentalpha.config import load_portfolio_config
from latentalpha.data.calendar import sessions
from latentalpha.models.estimators import Spec
from latentalpha.models.experiment import feature_sets, walk_forward, windows
from latentalpha.portfolio.signals import SIGNALS, member_rows, score_members, weekly_schedule

DATA, RESEARCH = modelling_data()
MARKET = modelling_market()
CONFIG = load_portfolio_config("configs/portfolio.yaml").model_copy(
    update={"long_only_names": (4, 8), "risk_adjusted_names": 12, "long_short_names": 6}
)
PARAMS = {
    "ridge": {"alpha": 100.0},
    "lgbm_regressor_tuned": {"n_estimators": 20, "num_leaves": 7, "learning_rate": 0.1},
}
DEFINITION = "negate(minimum(mom_5, rev_1))"
FIRST = int(DATA.folds(RESEARCH.models.validation_years, 21)[0].validation[0])
SCHEDULE = weekly_schedule(MARKET.dates, FIRST)


def test_decisions_fall_on_the_last_session_of_each_week():
    calendar = sessions(date(2013, 1, 1), date(2014, 12, 31))["session_date"].to_list()
    schedule = weekly_schedule(calendar, 0)
    decided = {calendar[t]: calendar[trade] for t, trade in schedule}
    # Good Friday closed the exchange, so the week ended on Thursday.
    assert decided[date(2014, 4, 17)] == date(2014, 4, 21)
    assert decided[date(2013, 8, 30)] == date(2013, 9, 3)  # Labor Day
    # The last week continues into January, so 31 December is not a week's end.
    assert max(decided) == date(2014, 12, 26)
    assert all(trade == t + 1 for t, trade in schedule)
    with pytest.raises(ValueError, match="consecutive"):
        weekly_schedule(calendar[:50] + calendar[51:], 0)


def scores(market):
    return score_members(market, DATA, RESEARCH, PARAMS, DEFINITION)


def test_targets_ignore_everything_after_the_decision():
    t = SCHEDULE[20][0]

    def scramble_later(_, matrix):
        later = matrix[..., t + 1 :]
        later *= np.random.default_rng(0).uniform(0.5, 2, later.shape)

    changed = altered(MARKET, scramble_later)
    # Models are the same: they were trained on earlier years.
    ours, theirs = scores(MARKET), scores(changed)
    for name in SIGNALS:
        np.testing.assert_array_equal(ours[name][:, : t + 1], theirs[name][:, : t + 1])
        one = experiment.plans(MARKET, ours[name], SCHEDULE[:30], CONFIG)
        two = experiment.plans(changed, theirs[name], SCHEDULE[:30], CONFIG)
        for build in one:
            for k, (_, trade) in enumerate(SCHEDULE[:30]):
                same = np.array_equal(one[build].targets[trade], two[build].targets[trade])
                assert same or k > 20, (name, build, k)
            last = SCHEDULE[29][1]
            assert not np.array_equal(one[build].targets[last], two[build].targets[last])


def test_members_without_a_later_return_are_scored_too():
    table = member_rows(MARKET, DATA, {DATA.features[0]})
    assert len(table.session) == MARKET.member.sum() > len(DATA.session)
    both = np.full(MARKET.close.shape, np.nan)
    both[table.security, table.session] = table.x[:, 0]
    np.testing.assert_array_equal(both[DATA.security, DATA.session], DATA.x[:, 0])
    unlabelled = MARKET.member & ~np.isfinite(DATA.label.forward)
    unlabelled[:, :FIRST] = False
    assert np.isfinite(scores(MARKET)["ridge"][unlabelled]).all()


def test_scores_equal_the_out_of_fold_predictions_where_both_exist():
    folds = windows(DATA, RESEARCH)[1]
    chosen = [feature_sets(DATA, f.train)["selected"] for f in folds]
    run = walk_forward("r", Spec("ridge", PARAMS["ridge"]), DATA, folds, chosen, RESEARCH)
    rows = DATA.rows(np.concatenate([f.validation for f in folds]))
    ours = scores(MARKET)["ridge"][DATA.security[rows], DATA.session[rows]]
    np.testing.assert_allclose(ours, run.scores[rows], rtol=1e-5)
