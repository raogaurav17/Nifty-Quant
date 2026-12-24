import pytest
import pandas as pd
import numpy as np

from nifty_quant.domain.metrics import calculate_metrics, PerformanceMetrics


@pytest.fixture
def sample_returns_and_equity():
    """Create a simple positive returns series for testing"""
    dates = pd.date_range("2020-01-01", periods=252, freq="D")
    # Daily returns that average ~0.05% (annualized ~13%)
    returns = pd.Series([0.0005] * 252, index=dates)
    equity = pd.Series(1000 * (1 + returns).cumprod(), index=dates)
    return returns, equity


def test_metrics_calculation(sample_returns_and_equity):
    """Test that metrics are calculated and return valid values"""
    returns, equity = sample_returns_and_equity
    
    metrics = calculate_metrics(returns=returns, equity_curve=equity)
    
    assert isinstance(metrics, PerformanceMetrics)
    assert metrics.total_return > 0  # All positive returns
    assert metrics.annual_return > 0
    assert np.isclose(metrics.volatility_annual, 0.0, atol=1e-10)  # Constant returns = near-zero vol
    assert np.isinf(metrics.sharpe_ratio) or metrics.sharpe_ratio > 1e10  # Very high Sharpe with near-zero vol
    assert np.isclose(metrics.max_drawdown, 0.0, atol=1e-10)  # No drawdown with positive returns
    assert metrics.sortino_ratio == 0.0 or np.isnan(metrics.sortino_ratio)  # No downside returns
    assert metrics.calmar_ratio is None  # Can't compute with max_drawdown ≈ 0


def test_metrics_with_drawdown():
    """Test metrics calculation with a drawdown scenario"""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    # Create equity curve with a clear drawdown
    values = [1000] * 30 + [800] * 30 + [1100] * 40  # 20% drawdown then recovery
    equity = pd.Series(values, index=dates)
    returns = equity.pct_change().fillna(0.0)
    
    metrics = calculate_metrics(returns=returns, equity_curve=equity)
    
    # Drawdown from 1000 to 800 is 20%
    assert np.isclose(metrics.max_drawdown, -0.2, atol=1e-10)
    assert np.isclose(metrics.total_return, 0.1, atol=1e-10)  # 1100/1000 - 1
    assert metrics.calmar_ratio is not None
    assert metrics.calmar_ratio > 0  # Positive return / positive drawdown


def test_metrics_empty_series_raises():
    """Test that empty series raise ValueError"""
    empty_series = pd.Series(dtype=float)
    
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_metrics(returns=empty_series, equity_curve=empty_series)


def test_metrics_downside_volatility():
    """Test that Sortino ratio uses only downside returns"""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    # Mix of positive and negative returns with some variance in downside
    returns_list = [0.01] * 50 + [-0.02, -0.015, -0.025, -0.02] * 12 + [-0.02, -0.018]
    returns = pd.Series(returns_list[:100], index=dates)
    equity = pd.Series(1000 * (1 + returns).cumprod(), index=dates)
    
    metrics = calculate_metrics(returns=returns, equity_curve=equity)
    
    # Sortino should use only the negative returns for downside vol
    assert metrics.downside_volatility_annual > 0
    # Sortino penalizes downside more, so should be less than Sharpe
    # (both can be negative with negative excess returns, so compare if both positive)
    if metrics.sharpe_ratio > 0 and metrics.sortino_ratio > 0:
        assert metrics.sortino_ratio < metrics.sharpe_ratio


def test_metrics_sortino_handles_single_and_constant_negative_returns():
    """Target semi-deviation must remain finite and non-zero for 1 or constant negative days."""
    dates = pd.date_range("2020-01-01", periods=10, freq="D")

    # Single negative return day (old std(ddof=1) produced NaN)
    r_single = pd.Series([0.01] * 9 + [-0.02], index=dates)
    eq_single = 1000.0 * (1.0 + r_single).cumprod()
    m_single = calculate_metrics(returns=r_single, equity_curve=eq_single, risk_free_rate=0.0)
    expected_dd = np.sqrt(((-0.02) ** 2) / 10.0) * np.sqrt(252)
    assert np.isclose(m_single.downside_volatility_annual, expected_dd, rtol=1e-9)
    assert np.isfinite(m_single.sortino_ratio) and m_single.sortino_ratio > 0

    # Constant negative returns (old std(ddof=1) produced 0.0 -> sortino 0.0)
    r_const_neg = pd.Series([-0.02] * 5 + [0.03] * 5, index=dates)
    eq_const_neg = 1000.0 * (1.0 + r_const_neg).cumprod()
    m_const = calculate_metrics(returns=r_const_neg, equity_curve=eq_const_neg, risk_free_rate=0.0)
    expected_dd_const = np.sqrt((5 * (-0.02) ** 2) / 10.0) * np.sqrt(252)
    assert np.isclose(m_const.downside_volatility_annual, expected_dd_const, rtol=1e-9)
    assert m_const.sortino_ratio > 0


def test_metrics_includes_day_zero_return_and_turnover_and_rf():
    dates = pd.date_range("2020-01-01", periods=252, freq="D")
    returns = pd.Series([0.10] + [0.0] * 251, index=dates)
    equity = 1000.0 * (1.0 + returns).cumprod()
    turnover = pd.Series([1.0] + [0.0] * 251, index=dates)

    m0 = calculate_metrics(returns=returns, equity_curve=equity, risk_free_rate=0.0, initial_capital=1000.0, turnover=turnover)
    m_rf = calculate_metrics(returns=returns, equity_curve=equity, risk_free_rate=0.065, initial_capital=1000.0, turnover=turnover)

    # Total return must include day-0 +10% gain
    assert np.isclose(m0.total_return, 0.10, atol=1e-10)
    assert np.isclose(m0.annualized_turnover, 0.5, atol=1e-10)
    assert m_rf.risk_free_rate == 0.065
    assert m_rf.sharpe_ratio < m0.sharpe_ratio
