"""Typed, strict configuration. Unknown keys and unsafe combinations are errors."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[int, Field(gt=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=False)


class DataConfig(_Strict):
    source: Literal["kaggle_us_stocks"]
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError("data.start must precede data.end")
        return self


class UniverseConfig(_Strict):
    """Re-formed on a schedule from trailing data only."""

    min_securities: Positive
    max_securities: Positive
    reform_every_days: Positive
    liquidity_lookback_days: Positive
    min_history_days: Positive
    max_missing_days: Annotated[int, Field(ge=0, le=10)]
    min_median_volume: Annotated[int, Field(ge=0)] = 0  # in adjusted units
    eligible_security_types: tuple[Literal["unclassified", "share_class"], ...] = Field(
        min_length=1
    )
    # Share classes whose tickers do not reveal the link. Only the most liquid is held.
    share_class_groups: dict[str, tuple[str, ...]]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.liquidity_lookback_days <= self.max_missing_days:
            raise ValueError("universe.max_missing_days must be below liquidity_lookback_days")
        if self.min_securities > self.max_securities:
            raise ValueError("universe.min_securities exceeds max_securities")
        if self.min_history_days < self.liquidity_lookback_days:
            raise ValueError("universe.min_history_days must cover liquidity_lookback_days")
        return self


class FactorConfig(_Strict):
    initial_count: Positive
    max_count: Annotated[int, Field(gt=0, le=150)]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.initial_count > self.max_count:
            raise ValueError("factors.initial_count exceeds max_count")
        return self


class LabelConfig(_Strict):
    """Forward return from open[t + execution_lag] to open[t + execution_lag + horizon]."""

    horizons_days: tuple[Positive, ...] = Field(min_length=1)
    primary_horizon_days: Positive
    execution_lag_days: Positive

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if list(self.horizons_days) != sorted(set(self.horizons_days)):
            raise ValueError("labels.horizons_days must be unique and ascending")
        if self.primary_horizon_days not in self.horizons_days:
            raise ValueError("labels.primary_horizon_days must be one of horizons_days")
        return self

    @property
    def max_label_span_days(self) -> int:
        """Trading days after t needed to observe the longest label."""
        return self.execution_lag_days + max(self.horizons_days)


class ValidationConfig(_Strict):
    scheme: Literal["expanding_walk_forward"]  # shuffled schemes are not representable
    n_folds: Annotated[int, Field(ge=2)]
    test_days: Positive
    min_train_days: Positive
    embargo_days: Annotated[int, Field(ge=0)]
    holdout_start: date


class LightGBMConfig(_Strict):
    """Starting values, not optimised ones. Search ranges are in models.tuning."""

    learning_rate: Annotated[float, Field(gt=0, le=1)]
    n_estimators: Annotated[int, Field(gt=0, le=1000)]
    num_leaves: Annotated[int, Field(ge=2, le=255)]
    max_depth: Annotated[int, Field(gt=0, le=12)]
    min_child_samples: Positive
    feature_fraction: Annotated[float, Field(gt=0, le=1)]
    l2: Annotated[float, Field(ge=0)]
    threads: Annotated[int, Field(gt=0, le=4)]


class ModelConfig(_Strict):
    """Yearly expanding windows. Tuning uses years before every validation year."""

    optuna_trials: Annotated[int, Field(gt=0, le=20)]
    stability_penalty: Annotated[float, Field(ge=0)]
    early_stopping_days: Positive
    tuning_years: tuple[int, ...] = Field(min_length=1)
    validation_years: tuple[int, ...] = Field(min_length=1)
    holdout_start: date
    lightgbm: LightGBMConfig

    @model_validator(mode="after")
    def _chronological(self) -> Self:
        years = [*self.tuning_years, *self.validation_years]
        if years != list(range(years[0], years[0] + len(years))):
            raise ValueError("models: tuning then validation years must be consecutive")
        if date(years[-1], 12, 31) >= self.holdout_start:
            raise ValueError("models.validation_years must end before models.holdout_start")
        return self


class FitnessWeights(_Strict):
    """Initial research assumptions, not validated optimal values."""

    instability: Annotated[float, Field(ge=0)]
    complexity: Annotated[float, Field(ge=0)]
    turnover: Annotated[float, Field(ge=0)]
    redundancy: Annotated[float, Field(ge=0)]


class DiscoveryConfig(_Strict):
    population: Annotated[int, Field(ge=4, le=100)]
    generations: Annotated[int, Field(gt=0, le=20)]
    max_depth: Annotated[int, Field(gt=0, le=4)]
    max_nodes: Annotated[int, Field(ge=3, le=25)]
    tournament: Annotated[int, Field(ge=2)]
    crossover: Annotated[float, Field(ge=0, le=1)]
    mutation: Annotated[float, Field(ge=0, le=1)]
    elites: Annotated[int, Field(ge=0)]
    hall_of_fame: Annotated[int, Field(gt=0, le=20)]
    timeout_minutes: Annotated[float, Field(gt=0)]
    noise_controls: Annotated[int, Field(ge=0, le=99)]
    weights: FitnessWeights

    @model_validator(mode="after")
    def _elites_fit(self) -> Self:
        if self.elites >= self.population:
            raise ValueError("discovery.elites must be below population")
        return self

    @property
    def budget(self) -> int:
        """Most candidates one search may attempt: the first population plus every child."""
        return self.population + self.generations * (self.population - self.elites)


class FundamentalsConfig(_Strict):
    # Cannot be enabled until historical symbol-to-CIK links are verified (ADR-019).
    enabled: Literal[False]


class ComputeConfig(_Strict):
    # A public-repository GitHub runner has 4 vCPU, 16 GB RAM and a 6 h job limit.
    threads: Annotated[int, Field(gt=0, le=4)]
    max_memory_gb: Annotated[float, Field(gt=0, le=14)]
    max_job_minutes: Annotated[int, Field(gt=0, le=350)]


class ResearchConfig(_Strict):
    profile: Literal["demo", "research"]
    seed: Annotated[int, Field(ge=0)]
    data: DataConfig
    universe: UniverseConfig
    fundamentals: FundamentalsConfig
    factors: FactorConfig
    labels: LabelConfig
    validation: ValidationConfig
    models: ModelConfig
    discovery: DiscoveryConfig
    compute: ComputeConfig

    @model_validator(mode="after")
    def _holdout_inside_sample(self) -> Self:
        if not self.data.start < self.validation.holdout_start < self.data.end:
            raise ValueError("validation.holdout_start must fall inside the data window")
        if self.models.holdout_start > self.validation.holdout_start:
            raise ValueError("models.holdout_start may not be later than validation.holdout_start")
        return self

    def fingerprint(self) -> str:
        """Stable SHA-256 of the resolved configuration, recorded with every run."""
        return _digest(self)


class CostConfig(_Strict):
    """One-way cost scenarios. The zero-cost case is never reported alone."""

    one_way_bps: tuple[Annotated[float, Field(ge=0)], ...] = Field(min_length=2)
    primary_one_way_bps: Annotated[float, Field(gt=0)]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.primary_one_way_bps not in self.one_way_bps:
            raise ValueError("costs.primary_one_way_bps must be one of one_way_bps")
        if 0 not in self.one_way_bps:
            raise ValueError("costs.one_way_bps needs the zero-cost case as a reference")
        return self


class PortfolioConfig(_Strict):
    """Portfolio and backtest settings.

    Kept apart from ResearchConfig, so changing them never invalidates factors or models.
    """

    initial_capital: Annotated[float, Field(gt=0)]
    sessions_per_year: Literal[252]
    long_only_names: tuple[Annotated[int, Field(gt=0)], ...] = Field(min_length=1)
    risk_adjusted_names: Annotated[int, Field(gt=0)]
    max_weight: Annotated[float, Field(gt=0, le=1)]
    volatility_days: Annotated[int, Field(ge=20)]
    covariance_days: Annotated[int, Field(ge=60)]
    long_short_names: Annotated[int, Field(gt=0)]  # on each side
    long_exposure: Annotated[float, Field(gt=0, le=1)]
    short_exposure: Annotated[float, Field(gt=0, le=1)]
    beta_days: Annotated[int, Field(ge=60)]
    max_turnover: Annotated[float, Field(gt=0, le=2)] | None  # sum of absolute weight changes
    costs: CostConfig
    # Annual rates, charged per session. Assumptions, not quotations.
    borrow_rate: Annotated[float, Field(ge=0)]  # on the value of short positions
    financing_rate: Annotated[float, Field(ge=0)]  # on negative cash
    cash_rate: Annotated[float, Field(ge=0)]  # earned on positive cash

    def fingerprint(self) -> str:
        return _digest(self)


Share = Annotated[float, Field(gt=0, lt=1)]


class ExplainabilityConfig(_Strict):
    sample_sessions: Annotated[int, Field(ge=2, le=100)]
    sample_stocks: Annotated[int, Field(ge=2, le=100)]
    permutation_repeats: Annotated[int, Field(ge=1, le=20)]
    value_bins: Annotated[int, Field(ge=2, le=20)]


class DecayConfig(_Strict):
    windows: tuple[Positive, Positive]
    autocorrelation_lags: tuple[Positive, ...] = Field(min_length=1)
    correlation_days: Positive
    correlation_change: Share

    @model_validator(mode="after")
    def _ascending(self) -> Self:
        if self.windows[0] >= self.windows[1]:
            raise ValueError("decay.windows must be ascending")
        return self


class DriftConfig(_Strict):
    window_days: Positive
    min_sessions: Positive
    bins: Annotated[int, Field(ge=2, le=50)]
    floor: Annotated[float, Field(gt=0, le=0.01)]
    psi_warning: Annotated[float, Field(gt=0)]
    calibration_quantile: Share
    missing_increase: Share
    feature_share: Share


class RegimeConfig(_Strict):
    return_days: Positive
    volatility_days: Annotated[int, Field(ge=2)]
    percentile_days: Positive
    percentile_min_days: Positive
    high_volatility: Share
    bullish_above: Annotated[float, Field(gt=0)]
    bearish_below: Annotated[float, Field(lt=0)]

    @model_validator(mode="after")
    def _enough_history(self) -> Self:
        if self.percentile_min_days > self.percentile_days:
            raise ValueError("regimes.percentile_min_days exceeds percentile_days")
        return self


class LifecycleConfig(_Strict):
    max_age_sessions: Annotated[int, Field(ge=0)]
    min_price_coverage: Share
    deterioration_checks: Positive
    drift_checks: Positive
    promotion_min_sessions: Positive
    promotion_level: Annotated[float, Field(ge=0.95, lt=1)]


class MonitoringConfig(_Strict):
    """Kept apart from the research settings: monitoring reads results and changes none."""

    explainability: ExplainabilityConfig
    decay: DecayConfig
    drift: DriftConfig
    regimes: RegimeConfig
    lifecycle: LifecycleConfig

    def fingerprint(self) -> str:
        return _digest(self)


class TerminalConfig(_Strict):
    """What the research terminal may explore. Read by nothing that supports a conclusion."""

    top_k: tuple[Annotated[int, Field(ge=10, le=100)], ...] = Field(min_length=1)
    frequencies: tuple[Literal["weekly", "monthly"], ...] = Field(min_length=1)
    allocations: tuple[Literal["equal", "inverse_volatility", "minimum_variance"], ...] = Field(
        min_length=1
    )
    rolling_beta_days: Annotated[int, Field(ge=60)]

    @model_validator(mode="after")
    def _needed_for_the_checks(self) -> Self:
        if "weekly" not in self.frequencies or "equal" not in self.allocations:
            raise ValueError("weekly equal weights are needed to compare with published results")
        return self

    def fingerprint(self) -> str:
        return _digest(self)


def _digest(model: BaseModel) -> str:
    payload = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _read(path: str | Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return raw


def load_portfolio_config(path: str | Path) -> PortfolioConfig:
    return PortfolioConfig.model_validate(_read(path))


def load_monitoring_config(path: str | Path) -> MonitoringConfig:
    return MonitoringConfig.model_validate(_read(path))


def load_terminal_config(path: str | Path) -> TerminalConfig:
    return TerminalConfig.model_validate(_read(path))


def load_config(path: str | Path) -> ResearchConfig:
    return ResearchConfig.model_validate(_read(path))
