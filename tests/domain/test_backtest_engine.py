from datetime import date
import numpy as np
import pytest
import pandas as pd

from nifty_quant.domain.backtest.engine import BacktestEngine
from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.universe.dynamic_universe import DynamicUniverseProvider
from nifty_quant.interfaces.execution_model import ExecutionModel
from tests.domain.fakes import FakePriceRepository, ZeroCostExecutionModel


_TWO_STOCK_TIMELINE = {
    "name": "test_two_stock",
    "baseline_date": "2020-01-05",
    "baseline_constituents": ["AAA", "BBB"],
    "reconstitutions": [],
}


@pytest.fixture
def simple_price_data():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")

    df1 = pd.DataFrame(
        {
            "adj_close": [100, 101, 102, 103, 104],
            "volume": [1000] * 5,
        },
        index=dates,
    )

    df2 = pd.DataFrame(
        {
            "adj_close": [200, 202, 204, 206, 208],
            "volume": [1000] * 5,
        },
        index=dates,
    )
    return {
        "AAA": df1,
        "BBB": df2,
    }


def test_backtest_runs_and_produces_valid_equity_and_weights(simple_price_data):
    repo = FakePriceRepository(simple_price_data)
    engine = BacktestEngine(
        price_repo=repo,
        execution_model=ZeroCostExecutionModel(),
    )

    result = engine.run(
        symbols=DynamicUniverseProvider(_TWO_STOCK_TIMELINE),
        start_date=date(2020, 1, 1),
        end_date=None,
        initial_capital=1000.0,
    )

    assert isinstance(result.equity_curve, pd.Series)
    assert len(result.equity_curve) == 4
    assert result.returns.isna().sum() == 0
    assert result.equity_curve.iloc[-1] > 1000.0
    for weights in result.weights.values():
        assert weights.sum() == pytest.approx(1.0)


class FlatRateExecutionModel(ExecutionModel):
    def __init__(self, rate: float) -> None:
        self.rate = rate

    def apply_costs(self, notional: float, turnover: float) -> float:
        return notional * turnover * self.rate


class AlternatingSingleAssetStrategy(Strategy):
    """Alternates 100% allocation between the first two assets on each rebalance."""

    def __init__(self) -> None:
        self._call_count = 0

    @property
    def min_history_days(self) -> int:
        return 1

    def select_and_weight(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> pd.Series:
        cols = list(prices.columns)
        target = pd.Series(0.0, index=cols)
        target[cols[self._call_count % 2]] = 1.0
        self._call_count += 1
        return target


def test_execution_costs_are_deducted_in_return_space():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    flat_prices = {
        "AAA": pd.DataFrame({"adj_close": [100.0] * 5, "volume": [1000] * 5}, index=dates),
        "BBB": pd.DataFrame({"adj_close": [100.0] * 5, "volume": [1000] * 5}, index=dates),
    }
    repo = FakePriceRepository(flat_prices)

    zero_cost = BacktestEngine(
        price_repo=repo,
        execution_model=ZeroCostExecutionModel(),
        strategy=AlternatingSingleAssetStrategy(),
        rebalance_every=1,
    ).run(
        symbols=DynamicUniverseProvider(_TWO_STOCK_TIMELINE),
        start_date=date(2020, 1, 1),
        end_date=None,
        initial_capital=1000.0,
    )
    with_cost = BacktestEngine(
        price_repo=repo,
        execution_model=FlatRateExecutionModel(rate=0.01),
        strategy=AlternatingSingleAssetStrategy(),
        rebalance_every=1,
    ).run(
        symbols=DynamicUniverseProvider(_TWO_STOCK_TIMELINE),
        start_date=date(2020, 1, 1),
        end_date=None,
        initial_capital=1000.0,
    )

    # Flat prices -> zero gross return; daily turnover is 1.0 on entry, 2.0 on each full flip.
    assert list(zero_cost.returns) == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert list(with_cost.trades["turnover"]) == pytest.approx([1.0, 2.0, 2.0, 2.0])
    assert list(with_cost.returns) == pytest.approx([-0.01, -0.02, -0.02, -0.02])
    assert with_cost.equity_curve.iloc[-1] == pytest.approx(1000.0 * 0.99 * (0.98 ** 3))


def test_build_recent_trades_filters_zero_turnover():
    from nifty_quant.application.backtest_runner import _build_recent_trades
    from nifty_quant.domain.models import BacktestResult

    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    trades = pd.DataFrame({"turnover": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=dates)
    result = BacktestResult(
        equity_curve=pd.Series([100.0] * 10, index=dates),
        returns=pd.Series([0.0] * 10, index=dates),
        weights={},
        trades=trades,
    )
    recent = _build_recent_trades(result)
    assert len(recent) == 1
    assert recent[0]["turnover"] == 0.5


def test_long_gap_exceeding_max_ffill_reallocates_into_active_stocks():
    class EqualWeightShortStrategy(Strategy):
        @property
        def min_history_days(self) -> int:
            return 1

        def select_and_weight(
            self,
            prices: pd.DataFrame,
            daily_returns: pd.DataFrame,
            as_of: pd.Timestamp,
        ) -> pd.Series:
            cols = list(prices.columns)
            return pd.Series(1.0 / len(cols), index=cols) if cols else pd.Series(dtype=float)

    dates = pd.date_range("2023-01-02", periods=20, freq="B")
    df_a = pd.DataFrame({"adj_close": np.linspace(100.0, 120.0, 20)}, index=dates)
    # BBB has an 8-trading-day interior gap (days 4..11 missing), exceeding max_ffill_days=5
    keep_mask = np.ones(20, dtype=bool)
    keep_mask[4:12] = False
    df_b = pd.DataFrame({"adj_close": np.linspace(100.0, 100.0, 20)[keep_mask]}, index=dates[keep_mask])

    engine = BacktestEngine(
        price_repo=FakePriceRepository({"AAA": df_a, "BBB": df_b}),
        execution_model=ZeroCostExecutionModel(),
        strategy=EqualWeightShortStrategy(),
        rebalance_every=30,  # no scheduled rebalance after entry
        max_ffill_days=5,
    )
    result = engine.run(
        symbols=DynamicUniverseProvider(
            {
                "name": "gap_test",
                "baseline_date": "2023-01-01",
                "baseline_constituents": ["AAA", "BBB"],
                "reconstitutions": [],
            }
        ),
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        initial_capital=10_000.0,
    )

    # Days 4..8 are forward-filled (5 days); day 9 (6th missing day) hits NaN and forces reallocation
    assert result.weights[dates[8]]["BBB"] > 0.0
    assert result.weights[dates[9]]["BBB"] == pytest.approx(0.0)
    assert result.weights[dates[9]]["AAA"] == pytest.approx(1.0)
    assert result.trades.loc[dates[9], "turnover"] > 0.0

