"""Unit tests for covariance estimators, portfolio constructors, and turnover controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nifty_quant.domain.portfolio import (
    available_portfolios,
    build_portfolio,
    estimate_covariance,
)


@pytest.fixture
def synthetic_returns() -> pd.DataFrame:
    """Create 120 days of heterogeneous correlated returns across 6 stocks."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    market = rng.normal(0.0005, 0.010, size=120)
    data = {
        "LOW1": 0.3 * market + rng.normal(0.0, 0.004, size=120),
        "LOW2": 0.3 * market + rng.normal(0.0, 0.005, size=120),
        "MED1": 0.8 * market + rng.normal(0.0, 0.010, size=120),
        "MED2": 0.9 * market + rng.normal(0.0, 0.012, size=120),
        "HIGH1": 1.6 * market + rng.normal(0.0, 0.025, size=120),
        "HIGH2": 1.8 * market + rng.normal(0.0, 0.028, size=120),
    }
    return pd.DataFrame(data, index=dates)


def test_registry_lists_all_five_constructors_and_alias():
    names = available_portfolios()
    assert set(names) == {
        "equal_weight",
        "inverse_vol",
        "min_variance",
        "risk_parity",
        "signal_tilted",
    }
    legacy = build_portfolio({"method": "inverse_volatility", "top_k": 5})
    assert legacy.method_name == "inverse_vol"
    assert legacy.top_k == 5


@pytest.mark.parametrize("method", ["ledoit_wolf", "ewma", "sample"])
def test_covariance_estimators_are_symmetric_psd_and_nan_safe(synthetic_returns, method):
    df = synthetic_returns.copy()
    df.iloc[:100, -1] = np.nan  # Sparse column with partial history

    cov = estimate_covariance(df, method=method)
    assert cov.shape == (6, 6)
    assert np.isfinite(cov).all()
    assert np.allclose(cov, cov.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(cov)
    assert eigvals[0] > 0.0


def test_ledoit_wolf_reduces_condition_number_on_small_sample():
    rng = np.random.default_rng(7)
    # T=15, N=12 -> ill-conditioned sample covariance; Ledoit-Wolf should regularize sharply
    df = pd.DataFrame(rng.normal(0.0, 0.015, size=(15, 12)))
    s_cov = estimate_covariance(df, method="sample")
    lw_cov = estimate_covariance(df, method="ledoit_wolf")
    assert np.linalg.cond(lw_cov) < np.linalg.cond(s_cov)


@pytest.mark.parametrize(
    "method",
    ["equal_weight", "inverse_vol", "signal_tilted", "min_variance", "risk_parity"],
)
def test_all_constructors_obey_caps_and_non_negativity(synthetic_returns, method):
    scores = {sym: float(idx + 1) for idx, sym in enumerate(synthetic_returns.columns)}
    constructor = build_portfolio(
        {
            "method": method,
            "top_k": 4,
            "max_weight": 0.35,
            "cash_buffer": 0.05,
            "target_annual_vol": 0.25,
            "vol_lookback_days": 60,
        }
    )
    w = constructor.construct(
        scores=scores,
        daily_returns=synthetic_returns,
        as_of=synthetic_returns.index[-1],
        universe_columns=synthetic_returns.columns,
    )

    assert set(w.index) == set(synthetic_returns.columns)
    assert (w >= 0.0).all()
    assert float(w.max()) <= 0.35 + 1e-9
    assert float(w.sum()) <= 0.95 + 1e-9
    assert (w > 0).sum() <= 4


def test_signal_tilted_assigns_higher_weight_to_stronger_signal(synthetic_returns):
    scores = {"LOW1": 0.05, "LOW2": 0.10, "MED1": 0.20, "MED2": 0.45}
    ctor = build_portfolio(
        {
            "method": "signal_tilted",
            "top_k": 4,
            "max_weight": 0.60,
            "cash_buffer": 0.0,
            "target_annual_vol": 1.0,
            "temperature": 1.0,
        }
    )
    w = ctor.construct(
        scores=scores,
        daily_returns=synthetic_returns,
        as_of=synthetic_returns.index[-1],
        universe_columns=list(scores.keys()),
    )
    assert w["MED2"] > w["MED1"] > w["LOW2"] > w["LOW1"]


def test_min_variance_beats_equal_weight_ex_ante_variance(synthetic_returns):
    scores = {sym: 1.0 for sym in synthetic_returns.columns}
    common = {
        "top_k": 6,
        "max_weight": 0.50,
        "cash_buffer": 0.0,
        "target_annual_vol": 1.0,
        "vol_lookback_days": 100,
        "cov_estimator": "ledoit_wolf",
    }
    w_eq = build_portfolio({"method": "equal_weight", **common}).construct(
        scores=scores,
        daily_returns=synthetic_returns,
        as_of=synthetic_returns.index[-1],
        universe_columns=synthetic_returns.columns,
    )
    w_mv = build_portfolio({"method": "min_variance", **common}).construct(
        scores=scores,
        daily_returns=synthetic_returns,
        as_of=synthetic_returns.index[-1],
        universe_columns=synthetic_returns.columns,
    )

    cov = estimate_covariance(synthetic_returns.tail(100), method="ledoit_wolf")
    var_eq = float(w_eq.to_numpy() @ cov @ w_eq.to_numpy())
    var_mv = float(w_mv.to_numpy() @ cov @ w_mv.to_numpy())
    assert var_mv < var_eq


def test_risk_parity_equalizes_marginal_risk_contributions(synthetic_returns):
    scores = {sym: 1.0 for sym in synthetic_returns.columns}
    ctor = build_portfolio(
        {
            "method": "risk_parity",
            "top_k": 6,
            "max_weight": 0.60,
            "cash_buffer": 0.0,
            "target_annual_vol": 1.0,
            "vol_lookback_days": 100,
            "cov_estimator": "ledoit_wolf",
        }
    )
    w = ctor.construct(
        scores=scores,
        daily_returns=synthetic_returns,
        as_of=synthetic_returns.index[-1],
        universe_columns=synthetic_returns.columns,
    ).to_numpy()

    cov = estimate_covariance(synthetic_returns.tail(100), method="ledoit_wolf")
    port_var = float(w @ cov @ w)
    rel_rc = (w * (cov @ w)) / port_var
    assert np.allclose(rel_rc, np.full(6, 1.0 / 6.0), atol=1e-3)


def test_hysteresis_buffer_retains_held_names_and_reduces_turnover(synthetic_returns):
    # Ranked scores: A (1), B (2), C (3), D (4), E (5), F (6)
    cols = ["LOW1", "LOW2", "MED1", "MED2", "HIGH1", "HIGH2"]
    scores = pd.Series(
        {"LOW1": 6.0, "LOW2": 5.0, "MED1": 4.0, "MED2": 3.0, "HIGH1": 2.0, "HIGH2": 1.0}
    )
    # Previously held MED2 (rank 4) and LOW1 (rank 1)
    prev_w = pd.Series({"LOW1": 0.5, "MED2": 0.5}).reindex(cols, fill_value=0.0)

    # Without buffer (top_k=2): picks LOW1 & LOW2 (evicts MED2)
    no_buf = build_portfolio({"method": "equal_weight", "top_k": 2, "buffer_k": None})
    assert no_buf.select_symbols(scores, prev_weights=prev_w) == ["LOW1", "LOW2"]

    # With buffer_k=4 (top_k=2): keeps both held names within top-4 (LOW1 & MED2) -> zero name turnover!
    with_buf = build_portfolio({"method": "equal_weight", "top_k": 2, "buffer_k": 4})
    assert with_buf.select_symbols(scores, prev_weights=prev_w) == ["LOW1", "MED2"]


def test_min_trade_delta_suppresses_small_drift_rebalance(synthetic_returns):
    scores = {"LOW1": 5.0, "LOW2": 4.0}
    # Target equal-weight with cash_buffer=0, high target vol -> 0.50 / 0.50
    ctor = build_portfolio(
        {
            "method": "equal_weight",
            "top_k": 2,
            "max_weight": 0.60,
            "cash_buffer": 0.0,
            "target_annual_vol": 1.0,
            "min_trade_delta": 0.05,
        }
    )
    # Drifted slightly to 0.52 / 0.48 (|delta| = 0.02 < 0.05) -> deadband keeps 0.52 / 0.48!
    prev_w = pd.Series({"LOW1": 0.52, "LOW2": 0.48})
    w = ctor.construct(
        scores=scores,
        daily_returns=synthetic_returns[["LOW1", "LOW2"]],
        as_of=synthetic_returns.index[-1],
        universe_columns=["LOW1", "LOW2"],
        prev_weights=prev_w,
    )
    assert w["LOW1"] == pytest.approx(0.52)
    assert w["LOW2"] == pytest.approx(0.48)


def test_composed_strategy_and_legacy_hydra_override_translation():
    from nifty_quant.application.backtest_runner import load_config
    from nifty_quant.domain.strategies.alpha import ComposedStrategy
    from nifty_quant.domain.strategies.registry import build_composed_strategy

    # Legacy strategy.top_k and strategy.max_weight overrides transparently route to portfolio.*
    cfg = load_config([
        "strategy=momentum_12_1",
        "portfolio=risk_parity",
        "strategy.top_k=7",
        "strategy.max_weight=0.25",
    ])
    assert cfg.portfolio.method == "risk_parity"
    assert cfg.portfolio.top_k == 7
    assert cfg.portfolio.max_weight == pytest.approx(0.25)

    composed = build_composed_strategy(
        strategy_cfg={"name": "arima", "arima_p": 2, "fit_window": 40},
        portfolio_cfg={"method": "equal_weight", "top_k": 5, "buffer_k": 8},
    )
    assert isinstance(composed, ComposedStrategy)
    assert composed.require_positive_signal is True
    assert composed.top_k == 5
    assert composed.portfolio.buffer_k == 8

