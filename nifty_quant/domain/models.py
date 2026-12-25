"""Domain data models for backtest outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class DataAudit:
    """Diagnostics summarizing symbol coverage, timeline bounds, and data hygiene."""

    requested_start: date
    effective_eval_start: date | None
    effective_eval_end: date | None
    timeline_earliest_date: date | None
    pre_timeline_warning: bool
    expected_symbols: tuple[str, ...]
    loaded_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    dropped_symbols: tuple[str, ...]
    stale_price_fills: int
    execution_timing: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class BacktestResult:
    """Immutable domain model representing the complete output of a backtest run."""

    equity_curve: pd.Series
    returns: pd.Series
    weights: dict[date, pd.Series]
    trades: pd.DataFrame
    forecasts: dict[str, float] = field(default_factory=dict)
    data_audit: DataAudit | None = None
    signal_panel: pd.DataFrame = field(default_factory=pd.DataFrame)
    gross_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    prices_eval: pd.DataFrame = field(default_factory=pd.DataFrame)
