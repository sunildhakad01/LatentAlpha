from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from latentalpha.config import PortfolioConfig, ResearchConfig, load_config, load_portfolio_config

CONFIGS = Path(__file__).parents[2] / "configs"


def raw(profile="research"):
    return yaml.safe_load((CONFIGS / f"{profile}.yaml").read_text())


def test_profiles_match_the_specified_budgets():
    demo, research = load_config(CONFIGS / "demo.yaml"), load_config(CONFIGS / "research.yaml")

    def budget(c):
        return (
            (c.universe.min_securities, c.universe.max_securities),
            (c.factors.initial_count, c.factors.max_count),
            c.validation.n_folds,
            c.models.optuna_trials,
            (c.discovery.population, c.discovery.generations),
        )

    assert budget(demo) == ((30, 30), (20, 20), 2, 5, (30, 5))
    assert demo.compute.threads == 2
    assert budget(research) == ((100, 200), (60, 150), 4, 20, (100, 20))
    assert research.discovery.max_depth == 4


def test_profiles_share_one_holdout():
    """Different holdouts would let the demo profile leak the research holdout."""
    assert (
        load_config(CONFIGS / "demo.yaml").validation.holdout_start
        == load_config(CONFIGS / "research.yaml").validation.holdout_start
    )


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("validation", "scheme", "shuffled_kfold"),
        ("validation", "holdout_start", "2018-01-02"),
        ("validation", "n_folds", 1),
        ("labels", "execution_lag_days", 0),
        ("labels", "primary_horizon_days", 7),
        ("labels", "horizons_days", [5, 1, 21]),
        ("universe", "min_securities", 500),
        ("universe", "min_history_days", 10),
        ("factors", "max_count", 151),
        ("discovery", "max_depth", 5),
        ("discovery", "max_nodes", 26),
        ("discovery", "elites", 100),
        ("models", "optuna_trials", 21),
        ("models", "holdout_start", "2016-06-01"),
        ("models", "holdout_start", "2014-06-01"),
        ("models", "tuning_years", [2008, 2010]),
        ("compute", "threads", 64),
        ("data", "source", "yfinance"),
        ("data", "typo_key", 1),
    ],
)
def test_unsafe_values_are_rejected(section, key, value):
    config = raw()
    config[section][key] = value
    with pytest.raises(ValidationError):
        ResearchConfig.model_validate(config)


def test_fingerprint_tracks_content():
    config = raw()
    base = ResearchConfig.model_validate(config).fingerprint()
    assert ResearchConfig.model_validate(raw()).fingerprint() == base
    config["seed"] += 1
    assert ResearchConfig.model_validate(config).fingerprint() != base


def test_non_mapping_yaml_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


@pytest.mark.parametrize(
    "change",
    [
        {"costs": {"one_way_bps": [0], "primary_one_way_bps": 10}},
        {"costs": {"one_way_bps": [5, 10], "primary_one_way_bps": 10}},
        {"costs": {"one_way_bps": [0, 5], "primary_one_way_bps": 10}},
        {"max_weight": 1.5},
        {"borrow_rate": -0.01},
        {"sessions_per_year": 365},
        {"leverage": 2},
    ],
)
def test_unsafe_portfolio_settings_are_rejected(change):
    base = yaml.safe_load((CONFIGS / "portfolio.yaml").read_text())
    assert load_portfolio_config(CONFIGS / "portfolio.yaml").costs.primary_one_way_bps == 10
    with pytest.raises(ValidationError):
        PortfolioConfig.model_validate(base | change)
