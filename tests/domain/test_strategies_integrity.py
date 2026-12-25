"""Regression tests for Phase 1 strategy integrity fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nifty_quant.domain.strategies.arima import ARIMAStrategy
from nifty_quant.domain.strategies.low_vol import LowVolatilityStrategy
from nifty_quant.domain.strategies.momentum_12_1 import Momentum12_1Strategy


def test_momentum_min_history_includes_skip_recent_days():
    strat = Momentum12_1Strategy(lookback_days=252, skip_recent_days=21, vol_lookback_days=60, top_k=2)
    assert strat.min_history_days == 274

    # At exactly min_history_days + 1 bars (index == min_history_days), signals must be valid
    n_bars = strat.min_history_days + 1
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="B")
    prices = pd.DataFrame(
        {
            "FAST": np.linspace(100.0, 200.0, n_bars),
            "MED": np.linspace(100.0, 140.0, n_bars),
            "SLOW": np.linspace(100.0, 105.0, n_bars),
            "DOWN": np.linspace(100.0, 80.0, n_bars),
        },
        index=dates,
    )
    daily_returns = prices.pct_change().dropna()
    as_of = dates[-1]

    selected = strat._momentum_selection(prices=prices, daily_returns=daily_returns, as_of=as_of)
    assert selected == ["FAST", "MED"]


def test_weight_cap_never_silently_exceeds_max_weight():
    strat = Momentum12_1Strategy(top_k=10, max_weight=0.10)
    raw = pd.Series([0.25, 0.15, 0.10, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07])

    capped_equal = strat._apply_weight_cap(raw, max_weight=0.10)
    assert float(capped_equal.max()) <= 0.10 + 1e-12
    assert np.isclose(float(capped_equal.sum()), 1.0)

    # When max_weight * N < 1.0, excess redistributes up to cap without breaching max_weight
    capped_strict = strat._apply_weight_cap(raw, max_weight=0.05)
    assert float(capped_strict.max()) <= 0.05 + 1e-12
    assert np.isclose(float(capped_strict.sum()), 0.50)

    skewed = pd.Series([0.60, 0.25, 0.10, 0.05])
    capped_skewed = strat._apply_weight_cap(skewed, max_weight=0.20)
    assert float(capped_skewed.max()) <= 0.20 + 1e-12
    assert np.isclose(float(capped_skewed.sum()), 0.80)


def test_weight_cap_preserves_inverse_vol_differentiation():
    strat = ARIMAStrategy(top_k=10, max_weight=0.20)
    raw = pd.Series([0.25, 0.15, 0.10, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07])
    capped = strat._apply_weight_cap(raw)

    assert capped.iloc[0] == 0.20
    assert len(set(capped)) > 1  # Weights are not all flattened to the same equal value


def test_vol_target_survives_nan_covariance():
    dates = pd.date_range("2023-01-01", periods=70, freq="B")
    rng = np.random.default_rng(7)
    r_a = rng.normal(0.0005, 0.015, size=70)
    r_b = np.concatenate([np.full(65, np.nan), rng.normal(0.0005, 0.015, size=5)])
    daily_returns = pd.DataFrame({"A": r_a, "B": r_b}, index=dates)

    strat = LowVolatilityStrategy(vol_lookback_days=60, target_annual_vol=0.10)
    weights = pd.Series({"A": 0.5, "B": 0.5})
    scaled = strat._apply_vol_target(weights=weights, daily_returns=daily_returns, symbols=["A", "B"], as_of=dates[-1])

    assert scaled.notna().all()
    assert (scaled > 0).all()
    assert scaled.sum() <= weights.sum() + 1e-12


def test_arima_excludes_pre_ipo_nan_series_and_supports_multistep_horizon():
    dates = pd.date_range("2023-01-01", periods=80, freq="B")
    rng = np.random.default_rng(123)

    # Strong positive AR(1) drift for GOOD; mostly NaN pre-IPO for NEW_IPO; halted tail for HALTED
    good_ret = np.zeros(80)
    for t in range(1, 80):
        good_ret[t] = 0.002 + 0.3 * good_ret[t - 1] + rng.normal(0.0, 0.005)
    new_ipo = np.concatenate([np.full(70, np.nan), rng.normal(0.001, 0.01, size=10)])
    halted = np.concatenate([rng.normal(0.001, 0.01, size=75), np.full(5, np.nan)])

    daily_returns = pd.DataFrame(
        {"GOOD": good_ret, "NEW_IPO": new_ipo, "HALTED": halted},
        index=dates,
    )
    prices = (1.0 + daily_returns.fillna(0.0)).cumprod() * 100.0

    strat_1d = ARIMAStrategy(method="ols", arima_p=2, fit_window=60, forecast_horizon=1)
    fc_1d = strat_1d.compute_signals(prices=prices, daily_returns=daily_returns, as_of=dates[-1])

    assert "GOOD" in fc_1d
    assert "NEW_IPO" not in fc_1d
    assert "HALTED" not in fc_1d

    strat_5d = ARIMAStrategy(method="ols", arima_p=2, fit_window=60, forecast_horizon=5)
    fc_5d = strat_5d.compute_signals(prices=prices, daily_returns=daily_returns, as_of=dates[-1])
    assert "GOOD" in fc_5d
    assert fc_5d["GOOD"] != fc_1d["GOOD"]
    assert np.isfinite(fc_5d["GOOD"])


def test_low_vol_ignores_sparse_new_listing():
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    rng = np.random.default_rng(99)
    daily_returns = pd.DataFrame(
        {
            "FULL_LOW": rng.normal(0.0, 0.005, size=100),
            "FULL_HIGH": rng.normal(0.0, 0.025, size=100),
            # Only 5 valid observations with tiny variance — should NOT beat FULL_LOW
            "SPARSE": np.concatenate([np.full(95, np.nan), [0.0001, 0.0002, 0.0001, 0.0002, 0.0001]]),
        },
        index=dates,
    )
    prices = pd.DataFrame(100.0, index=dates, columns=daily_returns.columns)

    strat = LowVolatilityStrategy(lookback_days=80, top_k=1)
    selected = strat._low_vol_selection(daily_returns=daily_returns, as_of=dates[-1], prices=prices)
    assert selected == ["FULL_LOW"]


def test_low_vol_downside_measure_and_strictly_rising_fallback():
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    # UPSIDE has same dispersion as DOWNSIDE but skewed upward (no/tiny downside vs sharp drops)
    r_up = np.array([0.04, 0.001, -0.002, 0.03] * 25)
    r_dn = np.array([-0.04, -0.001, 0.002, -0.03] * 25)
    daily_returns = pd.DataFrame({"UPSIDE": r_up, "DOWNSIDE": r_dn}, index=dates)
    prices = (1.0 + daily_returns).cumprod() * 100.0

    strat = LowVolatilityStrategy(lookback_days=80, vol_measure="downside")
    assert strat.signal_format == "decimal"
    assert "downside" in strat.rank_note.lower()
    assert "total" in LowVolatilityStrategy(lookback_days=80, vol_measure="total").rank_note.lower()
    scores = strat.compute_signals(prices=prices, daily_returns=daily_returns, as_of=dates[-1])
    assert scores["UPSIDE"] > scores["DOWNSIDE"]

    # Strictly positive monotonic returns (zero negative days) must fall back cleanly to total vol
    r_pos = pd.DataFrame(
        {
            "STEADY": np.tile([0.005, 0.006], 50),
            "JUMPY": np.tile([0.001, 0.030], 50),
        },
        index=dates,
    )
    p_pos = (1.0 + r_pos).cumprod() * 100.0
    pos_scores = strat.compute_signals(prices=p_pos, daily_returns=r_pos, as_of=dates[-1])
    assert pos_scores["STEADY"] > pos_scores["JUMPY"]

    with pytest.raises(ValueError, match="vol_measure"):
        LowVolatilityStrategy(vol_measure="invalid")


def test_arima_ridge_regularization_and_validation():
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    rng = np.random.default_rng(7)
    r = pd.DataFrame(
        {
            "A": rng.normal(0.001, 0.015, size=100),
            "B": rng.normal(-0.0005, 0.015, size=100),
        },
        index=dates,
    )
    # Inject a huge final-day shock to test lag-coefficient shrinkage
    r.iloc[-1, 0] = 0.15
    prices = (1.0 + r).cumprod() * 100.0

    unreg = ARIMAStrategy(arima_p=2, fit_window=80, forecast_horizon=5, ridge_alpha=0.0)
    reg = ARIMAStrategy(arima_p=2, fit_window=80, forecast_horizon=5, ridge_alpha=10.0)
    fc_unreg = unreg.compute_signals(prices=prices, daily_returns=r, as_of=dates[-1])
    fc_reg = reg.compute_signals(prices=prices, daily_returns=r, as_of=dates[-1])

    assert np.isfinite(fc_reg["A"]) and np.isfinite(fc_reg["B"])
    assert fc_reg["A"] != fc_unreg["A"]

    # Scale-invariance check: scaling log-returns by 2x scales the 1-step Ridge AR forecast by exact 2x
    from nifty_quant.domain.strategies.arima import _batch_ar_ols

    base_hist = rng.normal(0.0005, 0.01, size=(120, 1))
    fc_1x = _batch_ar_ols(base_hist, p=2, steps=1, ridge_alpha=5.0)[0]
    fc_2x = _batch_ar_ols(2.0 * base_hist, p=2, steps=1, ridge_alpha=5.0)[0]
    assert fc_2x == pytest.approx(2.0 * fc_1x, rel=1e-9)

    with pytest.raises(ValueError, match="ridge_alpha"):
        ARIMAStrategy(ridge_alpha=-1.0)


def test_mean_reversion_and_multi_factor_strategies_registry_and_ranking():
    from nifty_quant.domain.strategies.registry import (
        available_strategies,
        build_composed_strategy,
        build_strategy,
    )

    strats = available_strategies()
    assert "mean_reversion" in strats
    assert "multi_factor" in strats

    dates = pd.date_range("2022-01-03", periods=320, freq="B")
    rng = np.random.default_rng(17)
    # Build 4 stocks:
    # PULLBACK: strong 12M trend, sharp 1M pullback, low vol -> wins both mean_reversion & multi_factor
    # OVERBOUGHT: flat/down 12M, sharp 1M spike, high vol -> ranks lowest
    base = rng.normal(0.0005, 0.008, size=320)
    r_pullback = base.copy()
    r_pullback[:298] += 0.0015
    r_pullback[298:] = -0.008
    r_overbought = rng.normal(-0.0005, 0.025, size=320)
    r_overbought[298:] = 0.015
    r_mid1 = rng.normal(0.0004, 0.012, size=320)
    r_mid2 = rng.normal(0.0002, 0.014, size=320)

    rets = pd.DataFrame(
        {"PULLBACK": r_pullback, "OVERBOUGHT": r_overbought, "MID1": r_mid1, "MID2": r_mid2},
        index=dates,
    )
    prices = (1.0 + rets).cumprod() * 100.0

    mr = build_strategy({"name": "mean_reversion", "lookback_days": 21, "vol_window": 60, "top_k": 2})
    assert mr.signal_format == "decimal"
    mr_scores = mr.compute_signals(prices=prices, daily_returns=rets, as_of=dates[-1])
    assert mr_scores["PULLBACK"] > mr_scores["OVERBOUGHT"]
    # Insufficient history returns empty dict cleanly
    assert mr.compute_signals(prices=prices.iloc[:10], daily_returns=rets.iloc[:10], as_of=dates[9]) == {}

    mf = build_composed_strategy(
        strategy_cfg={"name": "multi_factor"},
        portfolio_cfg={"method": "inverse_vol", "top_k": 2, "max_weight": 0.60},
    )
    assert mf.signal_format == "decimal"
    mf_weights, mf_scores = mf.select_and_weight_with_signals(
        prices=prices, daily_returns=rets, as_of=dates[-1]
    )
    assert mf_scores["PULLBACK"] > mf_scores["OVERBOUGHT"]
    assert float(mf_weights.sum()) == pytest.approx(1.0)
    assert mf_weights["PULLBACK"] > 0.0
    assert mf_weights["OVERBOUGHT"] == 0.0
