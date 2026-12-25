"""Volatility-scaled Short-Term Mean Reversion (1-month reversal) strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import register


@register("mean_reversion")
class MeanReversionStrategy(Strategy):
    """Cross-sectional volatility-scaled short-term reversal strategy (Jegadeesh 1990).

    Ranks large-cap constituents by the negative of trailing ``lookback_days`` return
    normalized by trailing ``vol_window`` realized volatility so transient liquidity
    pullbacks are favored while high-volatility distress events are penalized.
    """

    signal_label: str = "REV Z-SCORE"
    signal_format: str = "decimal"
    rank_note: str = "Ranked by volatility-scaled short-term reversal score (higher = stronger pullback)."

    def __init__(
        self,
        lookback_days: int = 21,
        vol_window: int = 60,
        top_k: int = 15,
        vol_lookback_days: int = 60,
        max_weight: float = 0.20,
        cash_buffer: float = 0.0,
        target_annual_vol: float | None = None,
    ) -> None:
        if lookback_days < 1:
            raise ValueError(f"lookback_days must be >= 1, got {lookback_days}")
        if vol_window < 5:
            raise ValueError(f"vol_window must be >= 5, got {vol_window}")
        self.lookback_days = int(lookback_days)
        self.vol_window = int(vol_window)
        self.top_k = top_k
        self.vol_lookback_days = vol_lookback_days
        self.max_weight = max_weight
        self.cash_buffer = cash_buffer
        self.target_annual_vol = target_annual_vol

    @property
    def min_history_days(self) -> int:
        """Minimum historical price bars required before generating signals."""
        return max(self.lookback_days + 1, self.vol_window + 1, self.vol_lookback_days + 1)

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Compute volatility-scaled negative trailing returns as of ``as_of``."""
        price_history = prices.loc[:as_of]
        start_idx = len(price_history) - 1 - self.lookback_days
        if start_idx < 0:
            return {}

        p_latest = price_history.iloc[-1].where(lambda s: s > 0.0)
        p_start = price_history.iloc[start_idx].where(lambda s: s > 0.0)
        trailing_ret = (p_latest / p_start) - 1.0

        ret_slice = daily_returns.loc[:as_of].tail(self.vol_window)
        min_obs = min(self.vol_window, max(10, self.vol_window // 2))
        if len(ret_slice) < min_obs:
            return {}

        counts = ret_slice.count()
        period_vol = (
            ret_slice.std(ddof=1).where(counts >= min_obs)
            * np.sqrt(float(self.lookback_days))
        )
        period_vol = period_vol.where(period_vol > 0.0)

        scores = (-(trailing_ret / period_vol.reindex(trailing_ret.index))).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        return {sym: float(val) for sym, val in scores.items()}

    def select_and_weight_with_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> tuple[pd.Series, dict[str, float]]:
        del prev_weights
        scores = self.compute_signals(prices=prices, daily_returns=daily_returns, as_of=as_of)
        if not scores:
            return pd.Series(0.0, index=prices.columns), scores
        series = pd.Series(scores, dtype=float)
        top_k = min(self.top_k, len(series))
        selected = series.nlargest(top_k).index.tolist()
        weights = self._inverse_vol_weights(
            daily_returns=daily_returns,
            symbols=selected,
            as_of=as_of,
        )
        return weights.reindex(prices.columns, fill_value=0.0), scores

    def select_and_weight(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Select top-k oversold large-cap stocks and compute portfolio weights."""
        weights, _ = self.select_and_weight_with_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
            prev_weights=prev_weights,
        )
        return weights
