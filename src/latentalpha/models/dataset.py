"""Model rows: one per universe member and session whose label is known."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from functools import cached_property

import numpy as np

from latentalpha.config import ResearchConfig
from latentalpha.factors import registry
from latentalpha.factors.labels import Labels, forward_labels
from latentalpha.factors.panel import MarketPanel, Matrix
from latentalpha.factors.transforms import masked, percentile_rank
from latentalpha.statistics import evaluation, selection
from latentalpha.validation.splits import YearFold, yearly_folds


@dataclass(frozen=True)
class Dataset:
    """Rows are sorted by session, then security, as ranking groups require."""

    features: list[str]
    families: list[str]
    dates: list
    security_ids: list[str]
    x: Matrix  # percentile rank within the session, minus one half; NaN if missing
    y: Matrix  # percentile rank of the forward return, minus one half
    relevance: Matrix
    session: Matrix
    security: Matrix
    label: Labels
    ics: Matrix  # one row per factor, one column per session
    coverage: Matrix

    def rows(self, sessions: Matrix) -> Matrix:
        """Row positions of the given sessions, in dataset order."""
        wanted = np.zeros(len(self.dates), dtype=bool)
        wanted[sessions] = True
        return np.nonzero(wanted[self.session])[0]

    def group_sizes(self, rows: Matrix) -> Matrix:
        """Rows in each session, in order: the query groups for ranking."""
        session = self.session[rows]
        if np.any(np.diff(session) < 0):
            raise ValueError("ranking rows must be sorted by session")
        sizes = np.unique(session, return_counts=True)[1]
        if sizes.sum() != len(rows):
            raise ValueError("ranking groups do not cover every row")
        return sizes

    def to_matrix(self, rows: Matrix, values: Matrix) -> Matrix:
        out = np.full((len(self.security_ids), len(self.dates)), np.nan)
        out[self.security[rows], self.session[rows]] = values
        return out

    @cached_property
    def label_end(self) -> list[date | None]:
        return [self.dates[i] if i >= 0 else None for i in self.label.end]

    def folds(self, years: tuple[int, ...], embargo_days: int) -> list[YearFold]:
        usable = np.zeros(len(self.dates), dtype=bool)
        usable[np.unique(self.session)] = True
        return yearly_folds(self.dates, self.label_end, usable, years, embargo_days=embargo_days)

    def select(self, sessions: Matrix) -> dict[str, selection.Verdict]:
        """Factor selection that sees only the given sessions."""
        window = np.zeros(len(self.dates), dtype=bool)
        window[sessions] = True
        return selection.select_window(
            window,
            self.features,
            ics=self.ics,
            coverage=self.coverage,
            scores=self.x.T.astype(float) + 0.5,
            session_of_score=self.session,
            horizon=self.label.horizon,
        )[0]


def build_dataset(m: MarketPanel, config: ResearchConfig) -> Dataset:
    factors = registry.factors_for(config.factors.initial_count)
    label = forward_labels(
        m, config.labels.primary_horizon_days, entry_lag=config.labels.execution_lag_days
    )
    session, security = np.nonzero(np.isfinite(label.forward).T)
    members = m.member.sum(axis=0)

    def compute(factor: registry.Factor) -> tuple[Matrix, Matrix, Matrix]:
        value = masked(factor.compute(m), m.member)
        covered = np.isfinite(value).sum(axis=0) / np.where(members == 0, np.nan, members)
        ranked = (percentile_rank(value) - 0.5)[security, session].astype(np.float32)
        return ranked, evaluation.rank_ic(value, label.forward), covered

    with ThreadPoolExecutor(config.compute.threads) as pool:
        columns, ics, coverage = zip(*pool.map(compute, factors), strict=True)
    return Dataset(
        features=[f.id for f in factors],
        families=[f.family for f in factors],
        dates=m.dates,
        security_ids=m.security_ids,
        x=np.column_stack(columns),
        y=label.rank[security, session] - 0.5,
        relevance=label.relevance[security, session],
        session=session,
        security=security,
        label=label,
        ics=np.array(ics),
        coverage=np.array(coverage),
    )
