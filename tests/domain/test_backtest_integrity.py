"""Regression tests for Phase 1 BacktestEngine integrity upgrades."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import pytest

from nifty_quant.application.backtest_runner import load_config
from nifty_quant.domain.backtest.engine import BacktestEngine
from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.universe.dynamic_universe import DynamicUniverseProvider
from nifty_quant.interfaces.execution_model import ExecutionModel
from tests.domain.fakes import FakePriceRepository, ZeroCostExecutionModel


class FixedTargetStrategy(Strategy):
    """Strategy returning fixed equal weights after min_history bars."""

    def __init__(self, history_required: int = 5) -> None:
        self._history_required = history_required
        self.seen_as_of_dates: list[pd.Timestamp] = []

    @property
    def min_history_days(self) -> int:
        return self._history_required

    def select_and_weight(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> pd.Series:
        # Engine must never pass future rows beyond as_of
        assert prices.index.max() <= as_of
        self.seen_as_of_dates.append(as_of)
        cols = list(prices.columns)
        if not cols:
            return pd.Series(dtype=float)
        return pd.Series(1.0 / len(cols), index=cols)


class RecordingExecutionModel(ExecutionModel):
    """Records every notional and turnover passed to apply_costs."""

    def __init__(self, rate: float = 0.001) -> None:
        self.rate = rate
        self.calls: list[tuple[float, float]] = []

    def apply_costs(self, notional: float, turnover: float) -> float:
        self.calls.append((notional, turnover))
        return notional * turnover * self.rate


def _two_stock_universe() -> DynamicUniverseProvider:
    return DynamicUniverseProvider(
        {
            "name": "two_stock",
            "baseline_date": "2023-01-01",
            "baseline_constituents": ["AAA", "BBB"],
            "reconstitutions": [],
        }
    )


def test_warmup_is_excluded_from_eval_returns_and_equity():
    dates = pd.date_range("2023-01-01", periods=30, freq="B")
    df_a = pd.DataFrame({"adj_close": np.linspace(100.0, 130.0, 30)}, index=dates)
    df_b = pd.DataFrame({"adj_close": np.linspace(200.0, 230.0, 30)}, index=dates)
    repo = FakePriceRepository({"AAA": df_a, "BBB": df_b})

    eval_start = dates[15].date()
    strat_short = FixedTargetStrategy(history_required=3)
    strat_long = FixedTargetStrategy(history_required=10)

    res_short = BacktestEngine(repo, ZeroCostExecutionModel(), strategy=strat_short, rebalance_every=5).run(
        symbols=_two_stock_universe(),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
        eval_start_date=eval_start,
    )
    res_long = BacktestEngine(repo, ZeroCostExecutionModel(), strategy=strat_long, rebalance_every=5).run(
        symbols=_two_stock_universe(),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
        eval_start_date=eval_start,
    )

    assert res_short.returns.index[0].date() >= eval_start
    assert res_long.returns.index[0].date() >= eval_start
    # Both strategies evaluate over the exact same trading dates (no warmup pollution)
    assert list(res_short.returns.index) == list(res_long.returns.index)
    assert len(res_short.returns) == 15


def test_weights_drift_between_rebalances_and_turnover_captures_drift():
    dates = pd.date_range("2023-01-02", periods=6, freq="B")
    # Day 0 (Jan 2): warmup base; Day 1 (Jan 3): rebalance enters 50/50 at close
    # Day 2 (Jan 4): AAA doubles (+100%), BBB flat (0%) -> weights MUST drift to 2/3, 1/3
    # Day 3 (Jan 5): rebalance back to 50/50 -> turnover MUST be |0.5 - 2/3| + |0.5 - 1/3| = 1/3
    df_a = pd.DataFrame({"adj_close": [100.0, 100.0, 200.0, 200.0, 200.0, 200.0]}, index=dates)
    df_b = pd.DataFrame({"adj_close": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]}, index=dates)
    repo = FakePriceRepository({"AAA": df_a, "BBB": df_b})
    exec_model = RecordingExecutionModel(rate=0.0)
    strat = FixedTargetStrategy(history_required=1)

    result = BacktestEngine(repo, exec_model, strategy=strat, rebalance_every=2).run(
        symbols=_two_stock_universe(),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    # Jan 3: entry rebalance to 0.5 / 0.5
    assert result.weights[dates[1]]["AAA"] == pytest.approx(0.5)
    assert result.weights[dates[1]]["BBB"] == pytest.approx(0.5)
    assert result.trades.loc[dates[1], "turnover"] == pytest.approx(1.0)

    # Jan 4: non-rebalance day — AAA doubled, portfolio grew +50% to 15,000, weights drifted to 2/3 & 1/3
    assert result.weights[dates[2]]["AAA"] == pytest.approx(2.0 / 3.0)
    assert result.weights[dates[2]]["BBB"] == pytest.approx(1.0 / 3.0)
    assert result.trades.loc[dates[2], "turnover"] == pytest.approx(0.0)
    assert result.equity_curve.loc[dates[2]] == pytest.approx(15_000.0)

    # Jan 5: rebalance back to 50/50 -> drift turnover is 1/3 and notional passed to execution model is 15,000!
    assert result.trades.loc[dates[3], "turnover"] == pytest.approx(1.0 / 3.0)
    assert len(exec_model.calls) == 3  # Jan 3 entry, Jan 5 drift rebalance, Jan 9 flat rebalance
    assert exec_model.calls[0] == (pytest.approx(10_000.0), pytest.approx(1.0))
    assert exec_model.calls[1] == (pytest.approx(15_000.0), pytest.approx(1.0 / 3.0))
    assert exec_model.calls[2] == (pytest.approx(15_000.0), pytest.approx(0.0))


def test_next_open_execution_splits_overnight_and_intraday_returns():
    dates = pd.date_range("2023-01-02", periods=4, freq="B")
    # Day 0: close=100
    # Day 1: open=110 (+10% overnight while still in cash!), close=121 (+10% intraday after buying at open)
    # Day 2: open=121 (0% overnight), close=121 (0% intraday)
    # Day 3: open=133.1 (+10% overnight while invested), close=133.1
    df_a = pd.DataFrame(
        {
            "open": [100.0, 110.0, 121.0, 133.1],
            "high": [100.0, 121.0, 121.0, 133.1],
            "low": [100.0, 110.0, 121.0, 133.1],
            "close": [100.0, 121.0, 121.0, 133.1],
            "adj_close": [100.0, 121.0, 121.0, 133.1],
            "volume": [1000] * 4,
        },
        index=dates,
    )
    universe = DynamicUniverseProvider(
        {
            "name": "single",
            "baseline_date": "2023-01-01",
            "baseline_constituents": ["AAA"],
            "reconstitutions": [],
        }
    )
    strat = FixedTargetStrategy(history_required=0)
    engine = BacktestEngine(
        price_repo=FakePriceRepository({"AAA": df_a}),
        execution_model=ZeroCostExecutionModel(),
        strategy=strat,
        rebalance_every=10,
        execution_timing="next_open",
    )

    result = engine.run(
        symbols=universe,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=1_000.0,
    )

    # Signal for Day 1 open MUST have been computed strictly as of Day 0 close
    assert strat.seen_as_of_dates == [dates[0]]
    # Day 1: entered at open=110 -> missed +10% overnight gap, earned +10% intraday (110 -> 121)
    assert result.equity_curve.loc[dates[1]] == pytest.approx(1_100.0)
    # Day 3: already invested -> earned full +10% overnight (121 -> 133.1)
    assert result.equity_curve.loc[dates[3]] == pytest.approx(1_210.0)
    assert result.data_audit is not None
    assert result.data_audit.execution_timing == "next_open"


def test_delisted_stock_is_not_ffilled_forever_and_exits_cleanly():
    dates = pd.date_range("2023-01-02", periods=6, freq="B")
    df_a = pd.DataFrame({"adj_close": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0]}, index=dates)
    # BBB delists after day 2 (no rows after Jan 4)
    df_b = pd.DataFrame({"adj_close": [100.0, 100.0, 100.0]}, index=dates[:3])
    repo = FakePriceRepository({"AAA": df_a, "BBB": df_b})

    strat = FixedTargetStrategy(history_required=1)
    engine = BacktestEngine(
        price_repo=repo,
        execution_model=ZeroCostExecutionModel(),
        strategy=strat,
        rebalance_every=21,  # no scheduled rebalance after entry
    )
    result = engine.run(
        symbols=_two_stock_universe(),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    # Entered BBB on Jan 3, still active on Jan 4, delisted on Jan 5 -> automatically liquidated to 0 weight
    assert result.weights[dates[1]]["BBB"] > 0.0
    assert result.weights[dates[3]]["BBB"] == pytest.approx(0.0)
    assert result.trades.loc[dates[3], "turnover"] > 0.0


def test_reconstitution_exit_triggers_mid_rebalance_cycle():
    dates = pd.date_range("2023-01-02", periods=6, freq="B")
    df_a = pd.DataFrame({"adj_close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]}, index=dates)
    df_b = pd.DataFrame({"adj_close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]}, index=dates)
    df_c = pd.DataFrame({"adj_close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]}, index=dates)
    universe = DynamicUniverseProvider(
        {
            "name": "reconst_test",
            "baseline_date": "2023-01-10",
            "baseline_constituents": ["AAA", "CCC"],
            "reconstitutions": [
                {"effective_date": "2023-01-05", "added": ["CCC"], "removed": ["BBB"]}
            ],
        }
    )

    strat = FixedTargetStrategy(history_required=1)
    engine = BacktestEngine(
        price_repo=FakePriceRepository({"AAA": df_a, "BBB": df_b, "CCC": df_c}),
        execution_model=ZeroCostExecutionModel(),
        strategy=strat,
        rebalance_every=21,  # would NOT normally rebalance on Jan 5
        rebalance_on_reconstitution=True,
    )
    result = engine.run(
        symbols=universe,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    # On Jan 4: AAA & BBB held; on Jan 5 reconstitution date: BBB exited and CCC entered immediately
    assert result.weights[dates[2]]["BBB"] > 0.0
    assert result.weights[dates[2]]["CCC"] == pytest.approx(0.0)
    assert result.weights[dates[3]]["BBB"] == pytest.approx(0.0)
    assert result.weights[dates[3]]["CCC"] > 0.0


def test_data_audit_warns_on_pre_timeline_start_and_missing_symbols():
    dates = pd.date_range("2018-01-02", periods=10, freq="B")
    df_a = pd.DataFrame({"adj_close": np.linspace(100.0, 110.0, 10)}, index=dates)

    universe = DynamicUniverseProvider(
        {
            "name": "audit_test",
            "baseline_date": "2020-01-01",
            "baseline_constituents": ["AAA", "MISSING"],
            "reconstitutions": [
                {"effective_date": "2019-03-29", "added": ["AAA"], "removed": ["OLD"]}
            ],
        }
    )
    # Only AAA has data; OLD and MISSING are absent from price repo
    class PartialFakeRepo(FakePriceRepository):
        def get_prices(self, symbols, start_date, end_date=None):
            return {s: self.data[s] for s in symbols if s in self.data}

    result = BacktestEngine(
        price_repo=PartialFakeRepo({"AAA": df_a}),
        execution_model=ZeroCostExecutionModel(),
        strategy=FixedTargetStrategy(history_required=1),
        execution_timing="next_open",  # no OHLC open -> should fall back to close with warning
    ).run(
        symbols=universe,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    audit = result.data_audit
    assert audit is not None
    assert audit.pre_timeline_warning is True
    assert audit.timeline_earliest_date == date(2019, 3, 29)
    assert len(audit.loaded_symbols) <= len(audit.expected_symbols)
    assert "OLD" in audit.missing_symbols
    assert audit.execution_timing == "close"
    assert len(audit.warnings) >= 3


def test_load_config_is_thread_safe():
    def _load(idx: int) -> str:
        strat = ["low_vol", "momentum_12_1", "arima"][idx % 3]
        cfg = load_config([f"strategy={strat}"])
        return str(cfg.strategy.name)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_load, range(18)))

    assert results == [["low_vol", "momentum_12_1", "arima"][i % 3] for i in range(18)]


def test_next_open_reconstitution_exit_happens_on_exact_effective_date():
    dates = pd.date_range("2023-01-02", periods=6, freq="B")
    ohlc = {
        sym: pd.DataFrame(
            {
                "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                "high": [100.0] * 6,
                "low": [100.0] * 6,
                "close": [100.0] * 6,
                "adj_close": [100.0] * 6,
                "volume": [1000] * 6,
            },
            index=dates,
        )
        for sym in ("AAA", "BBB", "CCC")
    }
    universe = DynamicUniverseProvider(
        {
            "name": "next_open_reconst",
            "baseline_date": "2023-01-10",
            "baseline_constituents": ["AAA", "CCC"],
            "reconstitutions": [
                {"effective_date": "2023-01-05", "added": ["CCC"], "removed": ["BBB"]}
            ],
        }
    )

    strat = FixedTargetStrategy(history_required=0)
    result = BacktestEngine(
        price_repo=FakePriceRepository(ohlc),
        execution_model=ZeroCostExecutionModel(),
        strategy=strat,
        rebalance_every=21,
        execution_timing="next_open",
        rebalance_on_reconstitution=True,
    ).run(
        symbols=universe,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    # On Jan 4 (dates[2]): AAA & BBB held; on exact reconstitution date Jan 5 (dates[3]): BBB exited & CCC entered
    assert result.weights[dates[2]]["BBB"] > 0.0
    assert result.weights[dates[2]]["CCC"] == pytest.approx(0.0)
    assert result.weights[dates[3]]["BBB"] == pytest.approx(0.0)
    assert result.weights[dates[3]]["CCC"] > 0.0
    # Signal dates must strictly precede execution dates (zero price lookahead: Jan 5 uses Jan 4 close)
    assert dates[2] in strat.seen_as_of_dates
    assert dates[3] not in strat.seen_as_of_dates


def test_data_audit_warns_front_truncation_warmup_cash_and_partial_coverage():
    dates = pd.date_range("2023-01-02", periods=30, freq="B")
    df_a = pd.DataFrame({"adj_close": np.linspace(100.0, 130.0, 30)}, index=dates)
    # BBB only covers first 10 of 30 days -> >10% missing active eval days
    df_b = pd.DataFrame({"adj_close": np.linspace(100.0, 110.0, 10)}, index=dates[:10])

    result = BacktestEngine(
        price_repo=FakePriceRepository({"AAA": df_a, "BBB": df_b}),
        execution_model=ZeroCostExecutionModel(),
        strategy=FixedTargetStrategy(history_required=5),
        rebalance_every=21,
    ).run(
        symbols=_two_stock_universe(),
        start_date=date(2022, 12, 1),  # front-truncated relative to Jan 3 first eval date
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
        eval_start_date=date(2022, 12, 1),
    )

    audit = result.data_audit
    assert audit is not None
    joined = " | ".join(audit.warnings)
    assert "front-truncated" in joined
    assert "100% cash" in joined
    assert "partial price coverage" in joined
    assert "BBB" in joined


def test_data_audit_warns_on_insufficient_history_ew_fallback():
    dates = pd.date_range("2023-01-02", periods=10, freq="B")
    df_a = pd.DataFrame({"adj_close": np.linspace(100.0, 110.0, 10)}, index=dates)
    df_b = pd.DataFrame({"adj_close": np.linspace(100.0, 105.0, 10)}, index=dates)

    result = BacktestEngine(
        price_repo=FakePriceRepository({"AAA": df_a, "BBB": df_b}),
        execution_model=ZeroCostExecutionModel(),
        strategy=FixedTargetStrategy(history_required=100),
        rebalance_every=21,
    ).run(
        symbols=_two_stock_universe(),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    assert result.data_audit is not None
    assert any("equal-weight" in w for w in result.data_audit.warnings)


def test_backtest_engine_accrues_cash_return_rate_on_uninvested_cash():
    class HalfInvestedStrategy(Strategy):
        @property
        def min_history_days(self) -> int:
            return 0

        def select_and_weight(self, prices, daily_returns, as_of, prev_weights=None):
            del daily_returns, as_of, prev_weights
            # Invest 50% total across the 2 stocks, leaving 50% in cash
            return pd.Series(0.25, index=prices.columns)

    dates = pd.date_range("2023-01-02", periods=5, freq="B")
    ohlc = {
        sym: pd.DataFrame(
            {
                "open": [100.0] * 5,
                "high": [100.0] * 5,
                "low": [100.0] * 5,
                "close": [100.0] * 5,
                "adj_close": [100.0] * 5,
                "volume": [1000] * 5,
            },
            index=dates,
        )
        for sym in ("AAA", "BBB")
    }
    repo = FakePriceRepository(ohlc)
    daily_rf = 0.252 / 252.0  # 0.001/day exact for easy verification

    for timing in ("close", "next_open"):
        res = BacktestEngine(
            price_repo=repo,
            execution_model=ZeroCostExecutionModel(),
            strategy=HalfInvestedStrategy(),
            rebalance_every=10,
            execution_timing=timing,
            cash_return_rate=0.252,
            annualization_factor=252,
        ).run(
            symbols=_two_stock_universe(),
            start_date=dates[0].date(),
            end_date=dates[-1].date(),
            initial_capital=10_000.0,
        )
        # Close mode: day 0 holds 100% cash until close -> earns 1.0 * daily_rf, day 1 holds exact 50% cash -> 0.5 * daily_rf.
        # Next-open mode: day 0 enters 50% equity / 50% cash at open -> earns 0.5 * daily_rf (no phantom day-0 overnight cash);
        # because cash compounded while flat stocks didn't, day-1 cash weight drifts to 0.5*(1+rf)/(1+0.5*rf).
        expected_day0 = daily_rf if timing == "close" else 0.5 * daily_rf
        expected_day1 = (
            0.5 * daily_rf
            if timing == "close"
            else (0.5 * (1.0 + daily_rf) / (1.0 + 0.5 * daily_rf)) * daily_rf
        )
        assert res.returns.iloc[0] == pytest.approx(expected_day0, rel=1e-9)
        assert res.returns.iloc[1] == pytest.approx(expected_day1, rel=1e-9)
        assert res.equity_curve.iloc[-1] > 10_000.0

    # A 100%-invested strategy in next_open mode must earn zero phantom cash yield on day 0
    full_res = BacktestEngine(
        price_repo=repo,
        execution_model=ZeroCostExecutionModel(),
        strategy=FixedTargetStrategy(history_required=0),
        rebalance_every=10,
        execution_timing="next_open",
        cash_return_rate=0.252,
        annualization_factor=252,
    ).run(
        symbols=_two_stock_universe(),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )
    assert full_res.returns.iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert full_res.equity_curve.iloc[-1] == pytest.approx(10_000.0, abs=1e-9)


def test_build_holdings_returns_all_active_positions_without_10_item_truncation():
    from nifty_quant.application.backtest_runner import _build_holdings
    from nifty_quant.domain.models import BacktestResult

    dt = pd.Timestamp("2026-01-02")
    w = pd.Series({f"SYM{i}.NS": 1.0 / 15.0 for i in range(15)})
    res = BacktestResult(
        equity_curve=pd.Series([100.0], index=[dt]),
        returns=pd.Series([0.0], index=[dt]),
        weights={dt: w},
        trades=pd.DataFrame({"turnover": [1.0]}, index=[dt]),
    )
    holdings = _build_holdings(res)
    assert len(holdings) == 15
    assert sum(h["weight"] for h in holdings) == pytest.approx(1.0)
    assert sum(h["percent"] for h in holdings) == pytest.approx(100.0)
