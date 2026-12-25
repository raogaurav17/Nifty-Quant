"""Low-Volatility Anomaly strategy with inverse-volatility sizing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import register


@register("low_vol")
class LowVolatilityStrategy(Strategy):
    """Selects stocks with the lowest realised volatility over a lookback window."""

    signal_label: str = "INV VOL SCORE"
    rank_note: str = "Ranked by inverse realised volatility score (higher = lower risk)."

    def __init__(
        self,
        lookback_days: int = 252,
        top_k: int = 10,
        vol_lookback_days: int = 60,
        max_weight: float = 0.20,
        cash_buffer: float = 0.05,
        target_annual_vol: float = 0.10,
    ) -> None:
        self.lookback_days = lookback_days
        self.top_k = top_k
        self.vol_lookback_days = vol_lookback_days
        self.max_weight = max_weight
        self.cash_buffer = cash_buffer
        self.target_annual_vol = target_annual_vol

    @property
    def min_history_days(self) -> int:
        """Minimum historical price bars required before generating signals."""
        return max(self.lookback_days + 1, self.vol_lookback_days + 1)

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Return inverse annualized volatility scores for symbols up to as_of."""
        ret_slice = daily_returns.loc[:as_of].tail(self.lookback_days)
        min_obs = max(20, self.lookback_days // 2)
        if len(ret_slice) < min_obs:
            return {}

        # Require each symbol to have at least min_obs valid observations and an active price
        counts = ret_slice.count()
        vol = ret_slice.std(ddof=1).where(counts >= min_obs) * np.sqrt(self.DAYS_PER_YEAR)
        vol = vol.where(vol > 0.0)
        if not prices.empty and as_of in prices.index:
            active_price = prices.loc[as_of].reindex(vol.index)
            vol = vol.where(active_price.notna() & active_price.gt(0.0))

        inv_vol = (1.0 / vol).replace([np.inf, -np.inf], np.nan).dropna()
        return {sym: float(val) for sym, val in inv_vol.items()}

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
        """Select top_k lowest volatility stocks and compute portfolio weights."""
        weights, _ = self.select_and_weight_with_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
            prev_weights=prev_weights,
        )
        return weights

    def _low_vol_selection(
        self,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prices: pd.DataFrame | None = None,
    ) -> list[str]:
        """Return top-k tickers with the lowest trailing realized volatility."""
        inv_vols = self.compute_signals(
            prices=prices if prices is not None else pd.DataFrame(),
            daily_returns=daily_returns,
            as_of=as_of,
        )
        if not inv_vols:
            return []

        scores = pd.Series(inv_vols, dtype=float)
        # Highest inverse volatility = lowest realized volatility
        top_k = min(self.top_k, len(scores))
        return scores.nlargest(top_k).index.tolist()

