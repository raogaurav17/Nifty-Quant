"""Unit tests for SignalAnalyzer and BacktestEngine signal_panel/hysteresis integration."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nifty_quant.domain.backtest.engine import BacktestEngine
from nifty_quant.domain.portfolio.constructors import EqualWeightPortfolio
from nifty_quant.domain.signals import SignalAnalyzer
from nifty_quant.domain.strategies.alpha import AlphaModel, ComposedStrategy
from nifty_quant.domain.universe.dynamic_universe import DynamicUniverseProvider
from tests.domain.fakes import FakePriceRepository, ZeroCostExecutionModel


def _make_trending_market(n_stocks: int = 10, n_days: int = 160) -> pd.DataFrame:
    """Create 10 stocks with strictly increasing deterministic drift rates."""
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    data = {}
    for i in range(n_stocks):
        daily_drift = -0.002 + i * 0.0008  # monotonically increasing across S0..S9
        data[f"S{i}"] = 100.0 * np.cumprod(np.full(n_days, 1.0 + daily_drift))
    return pd.DataFrame(data, index=dates)


def test_signal_analyzer_perfect_and_inverted_signals():
    prices = _make_trending_market(n_stocks=10, n_days=140)
    rebal_dates = prices.index[10:110:20]

    # Signal perfectly aligned with stock drift order S0 < S1 < ... < S9
    perfect_scores = {f"S{i}": float(i) for i in range(10)}
    perfect_panel = pd.DataFrame([perfect_scores] * len(rebal_dates), index=rebal_dates)

    analyzer = SignalAnalyzer(min_cross_section=5)
    diag = analyzer.analyze_panel(
        signal_panel=perfect_panel,
        prices=prices,
        signal_name="perfect",
        primary_horizon=20,
        horizons=(1, 5, 20),
        n_quantiles=5,
    )

    assert diag.n_rebalances == len(rebal_dates)
    for h_stat in diag.ic_by_horizon:
        assert h_stat.mean_rank_ic == pytest.approx(1.0, abs=1e-9)
        assert h_stat.hit_rate == pytest.approx(1.0, abs=1e-9)
        assert h_stat.n_periods == len(rebal_dates)

    assert diag.quintile_monotonicity == pytest.approx(1.0, abs=1e-9)
    assert diag.long_short_spread_period > 0.0
    assert diag.long_short_spread_annual > 0.0
    assert diag.quintiles[4].annualized_return > diag.quintiles[0].annualized_return
    # Identical ranks across consecutive dates -> autocorrelation == 1.0
    assert diag.mean_rank_autocorrelation == pytest.approx(1.0, abs=1e-9)

    # Inverted signal must produce -1.0 IC and -1.0 monotonicity
    inv_panel = -perfect_panel
    inv_diag = analyzer.analyze_panel(
        signal_panel=inv_panel,
        prices=prices,
        signal_name="inverted",
        primary_horizon=20,
        horizons=(5, 20),
        n_quantiles=5,
    )
    assert inv_diag.ic_by_horizon[0].mean_rank_ic == pytest.approx(-1.0, abs=1e-9)
    assert inv_diag.quintile_monotonicity == pytest.approx(-1.0, abs=1e-9)
    assert inv_diag.long_short_spread_annual < 0.0


def test_signal_analyzer_masks_tail_horizons_without_lookahead():
    prices = _make_trending_market(n_stocks=10, n_days=40)
    # Only 35 days after index 5 -> 63-day forward return has 0 valid periods
    panel = pd.DataFrame([{f"S{i}": float(i) for i in range(10)}], index=[prices.index[5]])
    diag = SignalAnalyzer().analyze_panel(
        signal_panel=panel,
        prices=prices,
        primary_horizon=10,
        horizons=(5, 10, 63),
    )
    by_h = {s.horizon_days: s for s in diag.ic_by_horizon}
    assert by_h[5].n_periods == 1
    assert by_h[10].n_periods == 1
    assert by_h[63].n_periods == 0


class _StaticRankAlpha(AlphaModel):
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    @property
    def min_history_days(self) -> int:
        return 1

    def compute_signals(self, prices, daily_returns, as_of) -> dict[str, float]:
        del daily_returns, as_of
        return {s: self._scores[s] for s in prices.columns if s in self._scores}


def test_compare_alphas_produces_exact_rank_correlation_matrix():
    prices = _make_trending_market(n_stocks=10, n_days=90)
    daily_returns = prices.pct_change().dropna()
    universe = DynamicUniverseProvider(
        {
            "name": "ten_stocks",
            "baseline_date": "2023-01-01",
            "baseline_constituents": list(prices.columns),
            "reconstitutions": [],
        }
    )

    pos = _StaticRankAlpha({f"S{i}": float(i) for i in range(10)})
    neg = _StaticRankAlpha({f"S{i}": float(-i) for i in range(10)})
    cmp = SignalAnalyzer().compare_alphas(
        alphas={"pos": pos, "neg": neg},
        prices=prices,
        daily_returns=daily_returns,
        universe=universe,
        eval_dates=daily_returns.index,
        sample_every=15,
        primary_horizon=10,
        horizons=(5, 10),
    )

    corr = cmp.correlation_matrix
    assert corr.loc["pos", "pos"] == pytest.approx(1.0)
    assert corr.loc["neg", "neg"] == pytest.approx(1.0)
    assert corr.loc["pos", "neg"] == pytest.approx(-1.0)
    assert corr.loc["neg", "pos"] == pytest.approx(-1.0)


def test_engine_persists_signal_panel_gross_returns_and_passes_drifted_prev_weights():
    dates = pd.date_range("2023-01-02", periods=20, freq="B")
    price_data = {
        sym: pd.DataFrame({"adj_close": 100.0 + np.arange(20, dtype=float) * (idx + 1)}, index=dates)
        for idx, sym in enumerate(["A", "B", "C", "D", "E", "F"])
    }
    universe = DynamicUniverseProvider(
        {
            "name": "six",
            "baseline_date": "2023-01-01",
            "baseline_constituents": ["A", "B", "C", "D", "E", "F"],
            "reconstitutions": [],
        }
    )

    class AlternatingBorderlineAlpha(AlphaModel):
        def __init__(self) -> None:
            self.call_count = 0

        @property
        def min_history_days(self) -> int:
            return 1

        def compute_signals(self, prices, daily_returns, as_of) -> dict[str, float]:
            del prices, daily_returns, as_of
            self.call_count += 1
            # Swap rank 2 & rank 3 on alternating rebalances so buffer_k=3 prevents churn!
            if self.call_count % 2 == 1:
                return {"A": 6.0, "B": 5.0, "C": 4.0, "D": 3.0, "E": 2.0, "F": 1.0}
            return {"A": 6.0, "C": 5.0, "B": 4.0, "D": 3.0, "E": 2.0, "F": 1.0}

    repo = FakePriceRepository(price_data)
    strat_no_buf = ComposedStrategy(
        alpha=AlternatingBorderlineAlpha(),
        portfolio=EqualWeightPortfolio(
            top_k=2, buffer_k=None, vol_lookback_days=5, max_weight=0.6, cash_buffer=0.0, target_annual_vol=1.0
        ),
    )
    strat_buf = ComposedStrategy(
        alpha=AlternatingBorderlineAlpha(),
        portfolio=EqualWeightPortfolio(
            top_k=2, buffer_k=3, vol_lookback_days=5, max_weight=0.6, cash_buffer=0.0, target_annual_vol=1.0
        ),
    )

    res_no_buf = BacktestEngine(repo, ZeroCostExecutionModel(), strategy=strat_no_buf, rebalance_every=2).run(
        symbols=universe, start_date=dates[0].date(), end_date=dates[-1].date(), initial_capital=10_000.0
    )
    res_buf = BacktestEngine(repo, ZeroCostExecutionModel(), strategy=strat_buf, rebalance_every=2).run(
        symbols=universe, start_date=dates[0].date(), end_date=dates[-1].date(), initial_capital=10_000.0
    )

    # Engine must persist rebalance signal_panel and gross_returns
    assert not res_no_buf.signal_panel.empty
    assert len(res_no_buf.signal_panel) >= 4
    assert len(res_no_buf.gross_returns) == len(res_no_buf.returns)
    assert np.allclose(res_no_buf.gross_returns.to_numpy(), res_no_buf.returns.to_numpy())

    # Hysteresis buffer_k=3 must strictly lower total turnover compared to buffer_k=None!
    assert float(res_buf.trades["turnover"].sum()) < float(res_no_buf.trades["turnover"].sum())


def test_compare_alphas_aligns_sample_dates_across_different_min_history():
    class _WarmupRankAlpha(AlphaModel):
        def __init__(self, scores: dict[str, float], min_hist: int) -> None:
            self._scores = scores
            self._min_hist = min_hist

        @property
        def min_history_days(self) -> int:
            return self._min_hist

        def compute_signals(self, prices, daily_returns, as_of) -> dict[str, float]:
            del daily_returns, as_of
            return {s: self._scores[s] for s in prices.columns if s in self._scores}

    prices = _make_trending_market(n_stocks=10, n_days=120)
    daily_returns = prices.pct_change().dropna()
    universe = DynamicUniverseProvider(
        {
            "name": "ten_stocks",
            "baseline_date": "2023-01-01",
            "baseline_constituents": list(prices.columns),
            "reconstitutions": [],
        }
    )

    # Short warmup (5) vs longer warmup (25): previously produced disjoint sample dates -> 0.0 corr!
    short_pos = _WarmupRankAlpha({f"S{i}": float(i) for i in range(10)}, min_hist=5)
    long_neg = _WarmupRankAlpha({f"S{i}": float(-i) for i in range(10)}, min_hist=25)

    cmp = SignalAnalyzer().compare_alphas(
        alphas={"short_pos": short_pos, "long_neg": long_neg},
        prices=prices,
        daily_returns=daily_returns,
        universe=universe,
        eval_dates=daily_returns.index,
        sample_every=21,
        primary_horizon=10,
        horizons=(5, 10),
    )
    assert cmp.correlation_matrix.loc["short_pos", "long_neg"] == pytest.approx(-1.0)
