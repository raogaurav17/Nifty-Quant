"""Unit tests for dual benchmarks and deep backtest diagnostics."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nifty_quant.domain.benchmarks import (
    build_equal_weight_benchmark,
    load_ticker_benchmark,
)
from nifty_quant.domain.diagnostics import (
    build_backtest_diagnostics,
    compute_active_metrics,
    compute_drawdown_series,
    compute_monthly_returns,
    extract_top_drawdowns,
)
from nifty_quant.domain.universe.dynamic_universe import DynamicUniverseProvider
from tests.domain.fakes import FakePriceRepository


def test_equal_weight_benchmark_and_exact_active_share():
    dates = pd.date_range("2023-01-02", periods=60, freq="B")
    rng = np.random.default_rng(11)
    prices = pd.DataFrame(
        {
            "AAA": 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, size=60)),
            "BBB": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=60)),
            "CCC": 100.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.012, size=60)),
            "DDD": 100.0 * np.cumprod(1.0 + rng.normal(0.0008, 0.011, size=60)),
        },
        index=dates,
    )
    universe = DynamicUniverseProvider(
        {
            "name": "four",
            "baseline_date": "2023-01-01",
            "baseline_constituents": ["AAA", "BBB", "CCC", "DDD"],
            "reconstitutions": [],
        }
    )

    ew = build_equal_weight_benchmark(
        prices=prices,
        universe=universe,
        eval_dates=dates,
        initial_capital=100_000.0,
        rebalance_every=21,
        risk_free_rate=0.065,
    )
    assert ew.weights is not None
    assert len(ew.equity_curve) == 60
    assert ew.equity_curve.iloc[0] == pytest.approx(100_000.0)

    # Identical strategy == Equal-Weight -> Beta=1, Alpha=0, TE=0, Active Share=0, Capture=1
    same_active = compute_active_metrics(
        strategy_returns=ew.returns,
        strategy_total_return=ew.metrics.total_return,
        strategy_annual_return=ew.metrics.annual_return,
        benchmark=ew,
        risk_free_rate=0.065,
        strategy_weights=ew.weights,
    )
    assert same_active.beta == pytest.approx(1.0, abs=1e-9)
    assert same_active.alpha_annual == pytest.approx(0.0, abs=1e-9)
    assert same_active.tracking_error_annual == pytest.approx(0.0, abs=1e-9)
    assert same_active.up_capture == pytest.approx(1.0, abs=1e-9)
    assert same_active.down_capture == pytest.approx(1.0, abs=1e-9)
    assert same_active.active_share == pytest.approx(0.0, abs=1e-9)

    # 100% concentrated in AAA vs 25% each -> Active Share == 0.5 * (|1-0.25| + 3*|0-0.25|) = 0.75 on rebal day
    conc_w = pd.DataFrame(0.0, index=dates, columns=prices.columns)
    conc_w["AAA"] = 1.0
    conc_active = compute_active_metrics(
        strategy_returns=prices["AAA"].pct_change().fillna(0.0),
        strategy_total_return=float(prices["AAA"].iloc[-1] / prices["AAA"].iloc[0] - 1.0),
        strategy_annual_return=0.1,
        benchmark=ew,
        risk_free_rate=0.065,
        strategy_weights=conc_w,
    )
    assert conc_active.active_share is not None
    assert 0.65 < conc_active.active_share < 0.85


def test_load_ticker_benchmark_success_and_graceful_fallback():
    dates = pd.date_range("2023-01-02", periods=30, freq="B")
    bench_df = pd.DataFrame({"adj_close": np.linspace(100.0, 115.0, 30)}, index=dates)

    class SafeFakeRepo(FakePriceRepository):
        def get_prices(self, symbols, start_date, end_date=None):
            return {s: self.data[s] for s in symbols if s in self.data}

    repo = SafeFakeRepo({"NIFTYBEES.NS": bench_df})
    bm = load_ticker_benchmark(
        price_repo=repo,
        ticker="NIFTYBEES.NS",
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        eval_dates=dates,
        initial_capital=1_000_000.0,
    )
    assert bm is not None
    assert bm.metrics.total_return == pytest.approx(0.15, rel=1e-6)

    missing = load_ticker_benchmark(
        price_repo=repo,
        ticker="MISSING.NS",
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        eval_dates=dates,
        initial_capital=1_000_000.0,
    )
    assert missing is None


def test_top_drawdowns_monthly_heatmap_and_full_diagnostics():
    # Build 260 trading days spanning two calendar years with two explicit drawdown episodes
    dates = pd.date_range("2023-01-02", periods=260, freq="B")
    eq_vals = np.full(260, 100.0)
    # Episode 1: drops -10% (days 10..20), recovers by day 30
    eq_vals[10:21] = np.linspace(99.0, 90.0, 11)
    eq_vals[21:31] = np.linspace(91.0, 101.0, 10)
    eq_vals[31:100] = np.linspace(101.0, 120.0, 69)
    # Episode 2: drops -25% from 120 to 90 (days 100..120), recovers to 125 by day 160
    eq_vals[100:121] = np.linspace(119.0, 90.0, 21)
    eq_vals[121:161] = np.linspace(91.0, 125.0, 40)
    eq_vals[161:] = np.linspace(125.0, 140.0, 99)

    equity = pd.Series(eq_vals, index=dates)
    net_ret = equity.pct_change().fillna(0.0)
    # Gross returns slightly higher by 2 bps/day (cost drag > 0)
    gross_ret = net_ret + 0.0002

    dd = compute_drawdown_series(equity, initial_capital=100.0)
    episodes = extract_top_drawdowns(dd, top_n=5)
    assert len(episodes) == 2
    assert episodes[0].depth == pytest.approx(-0.25, abs=1e-6)
    assert episodes[0].recovery_date is not None
    assert episodes[1].depth == pytest.approx(-0.10, abs=1e-6)

    heatmap = compute_monthly_returns(net_ret)
    assert 2023 in heatmap
    # Product of monthly returns in 2023 must equal 2023 YTD exactly
    months_2023 = [v for k, v in heatmap[2023].items() if k != "YTD"]
    assert float(np.prod([1.0 + r for r in months_2023]) - 1.0) == pytest.approx(heatmap[2023]["YTD"], abs=1e-9)

    prices = pd.DataFrame({"AAA": eq_vals, "BBB": eq_vals * 0.95 + 5.0}, index=dates)
    universe = DynamicUniverseProvider(
        {
            "name": "two",
            "baseline_date": "2023-01-01",
            "baseline_constituents": ["AAA", "BBB"],
            "reconstitutions": [],
        }
    )
    ew = build_equal_weight_benchmark(prices, universe, dates, initial_capital=100.0)
    weights_df = pd.DataFrame({"AAA": 0.45, "BBB": 0.45}, index=dates)

    diag = build_backtest_diagnostics(
        net_returns=net_ret,
        gross_returns=gross_ret,
        equity_curve=equity,
        weights_df=weights_df,
        strategy_total_return=0.40,
        strategy_annual_return=0.38,
        primary_benchmark=ew,
        equal_weight_benchmark=ew,
        initial_capital=100.0,
        risk_free_rate=0.065,
    )
    assert diag.tail.cvar_95 <= 0.0
    assert diag.tail.ulcer_index > 0.0
    assert diag.attribution.cost_drag_total > 0.0
    assert diag.attribution.cost_drag_annual_bps > 0.0
    assert diag.attribution.avg_invested_weight == pytest.approx(0.90)
    assert diag.attribution.avg_cash_weight == pytest.approx(0.10)
    assert len(diag.rolling_sharpe) > 100
    assert len(diag.rolling_beta) > 100
