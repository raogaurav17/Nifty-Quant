"""Performance metrics for backtest results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PerformanceMetrics:
    """Immutable container for comprehensive backtest performance metrics."""

    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float
    sortino_ratio: float
    calmar_ratio: float | None
    volatility_annual: float
    downside_volatility_annual: float
    risk_free_rate: float = 0.0
    annualized_turnover: float = 0.0


def calculate_metrics(
    returns: pd.Series,
    equity_curve: pd.Series,
    risk_free_rate: float = 0.0,
    annualization_factor: int = 252,
    initial_capital: float | None = None,
    turnover: pd.Series | None = None,
) -> PerformanceMetrics:
    """Calculate comprehensive performance metrics from backtest returns and equity curve.

    Args:
        returns: Series of daily net returns.
        equity_curve: Series of daily portfolio equity values.
        risk_free_rate: Annualized risk-free rate (e.g., 0.065 for 6.5%).
        annualization_factor: Trading periods per year (default 252).
        initial_capital: Optional starting capital prior to day-0 return/cost.
            When omitted, inferred from ``equity_curve.iloc[0] / (1 + returns.iloc[0])``.
        turnover: Optional daily two-sided turnover series (sum of abs weight changes).

    Returns:
        PerformanceMetrics instance with all calculated statistics.
    """
    if returns.empty or equity_curve.empty:
        raise ValueError("returns and equity_curve cannot be empty")
    if annualization_factor <= 0:
        raise ValueError(f"annualization_factor must be positive, got {annualization_factor}")

    r0 = float(returns.iloc[0])
    if initial_capital is not None:
        initial_value = float(initial_capital)
    elif (1.0 + r0) > 0.0:
        initial_value = float(equity_curve.iloc[0]) / (1.0 + r0)
    else:
        initial_value = float(equity_curve.iloc[0])

    final_value = float(equity_curve.iloc[-1])
    total_return = (final_value / initial_value) - 1.0 if initial_value > 0 else 0.0

    n_trading_days = len(returns)
    n_years = n_trading_days / float(annualization_factor)
    if n_years > 0 and initial_value > 0 and final_value > 0:
        annual_return = (final_value / initial_value) ** (1.0 / n_years) - 1.0
    elif n_years > 0 and final_value <= 0:
        annual_return = -1.0
    else:
        annual_return = 0.0

    daily_vol = float(returns.std(ddof=1)) if n_trading_days > 1 else 0.0
    if not np.isfinite(daily_vol):
        daily_vol = 0.0
    volatility_annual = daily_vol * float(np.sqrt(annualization_factor))

    daily_rf = risk_free_rate / float(annualization_factor)
    excess_returns = returns - daily_rf
    mean_excess = float(excess_returns.mean())

    sharpe_ratio = (
        float(mean_excess / daily_vol * np.sqrt(annualization_factor))
        if daily_vol > 0
        else 0.0
    )

    # Prepend initial_value so a day-0 drop from initial capital is captured in max drawdown
    equity_with_start = pd.concat(
        [pd.Series([initial_value]), equity_curve.reset_index(drop=True)],
        ignore_index=True,
    )
    cumulative_max = equity_with_start.cummax()
    drawdown_series = (equity_with_start - cumulative_max) / cumulative_max.replace(0.0, np.nan)
    max_drawdown = float(drawdown_series.min()) if not drawdown_series.dropna().empty else 0.0

    # Target semi-deviation around MAR (= daily_rf) across ALL N observations
    downside_diff = np.minimum(excess_returns.to_numpy(dtype=float), 0.0)
    downside_daily_vol = float(np.sqrt(np.mean(np.square(downside_diff))))
    downside_volatility_annual = downside_daily_vol * float(np.sqrt(annualization_factor))

    sortino_ratio = (
        float(mean_excess / downside_daily_vol * np.sqrt(annualization_factor))
        if downside_daily_vol > 0
        else 0.0
    )

    if max_drawdown < 0:
        calmar_ratio: float | None = annual_return / abs(max_drawdown)
    else:
        calmar_ratio = None

    if turnover is not None and not turnover.empty and n_years > 0:
        # Annualized one-way turnover = (sum of two-sided turnover / 2) / years
        annualized_turnover = float(turnover.fillna(0.0).sum() / 2.0 / n_years)
    else:
        annualized_turnover = 0.0

    return PerformanceMetrics(
        total_return=total_return,
        annual_return=annual_return,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        volatility_annual=volatility_annual,
        downside_volatility_annual=downside_volatility_annual,
        risk_free_rate=risk_free_rate,
        annualized_turnover=annualized_turnover,
    )

