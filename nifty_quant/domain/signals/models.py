"""Domain models for cross-sectional alpha signal diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class HorizonICStats:
    """Information Coefficient summary statistics at a single forward return horizon."""

    horizon_days: int
    mean_rank_ic: float
    std_rank_ic: float
    rank_icir: float
    rank_ic_tstat: float
    hit_rate: float
    mean_pearson_ic: float
    n_periods: int


@dataclass(frozen=True)
class QuintileBucket:
    """Forward return summary for one cross-sectional quantile bucket."""

    quantile: int
    label: str
    mean_period_return: float
    annualized_return: float
    avg_count: float


@dataclass(frozen=True)
class SignalDiagnostics:
    """Comprehensive pre-backtest / embedded alpha signal diagnostic report."""

    signal_name: str
    primary_horizon: int
    horizons: tuple[int, ...]
    ic_by_horizon: tuple[HorizonICStats, ...]
    ic_series: pd.Series
    quintiles: tuple[QuintileBucket, ...]
    long_short_spread_period: float
    long_short_spread_annual: float
    quintile_monotonicity: float
    mean_rank_autocorrelation: float
    n_rebalances: int


@dataclass(frozen=True)
class SignalComparisonResult:
    """Side-by-side diagnostics and pairwise rank correlation matrix across multiple alphas."""

    diagnostics_by_signal: dict[str, SignalDiagnostics]
    correlation_matrix: pd.DataFrame
