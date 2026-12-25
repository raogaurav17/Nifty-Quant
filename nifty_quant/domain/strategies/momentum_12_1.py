"""Momentum 12-1 strategy with inverse-volatility sizing."""

from __future__ import annotations

import pandas as pd

from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import register


@register("momentum_12_1")
class Momentum12_1Strategy(Strategy):
    """Cross-sectional 12-1 momentum strategy with inverse-volatility position sizing."""

    signal_label: str = "MOM SCORE"
    signal_format: str = "percent"
    rank_note: str = "Ranked by 12-1 momentum score -- the actual selection signal."

    def __init__(
        self,
        lookback_days: int = 252,
        skip_recent_days: int = 21,
        top_k: int = 15,
        vol_lookback_days: int = 60,
        max_weight: float = 0.20,
        cash_buffer: float = 0.0,
        target_annual_vol: float | None = None,
    ) -> None:
        self.lookback_days = lookback_days
        self.skip_recent_days = skip_recent_days
        self.top_k = top_k
        self.vol_lookback_days = vol_lookback_days
        self.max_weight = max_weight
        self.cash_buffer = cash_buffer
        self.target_annual_vol = target_annual_vol

    @property
    def min_history_days(self) -> int:
        """Minimum historical price bars required before generating signals."""
        return max(
            self.lookback_days + self.skip_recent_days + 1,
            self.vol_lookback_days + 1,
        )

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Compute 12-1 momentum scores as of a given timestamp."""
        price_history = prices.loc[:as_of]
        end_idx = len(price_history) - 1 - self.skip_recent_days
        start_idx = end_idx - self.lookback_days

        if start_idx < 0 or end_idx < 0:
            return {}

        p_end = price_history.iloc[end_idx]
        p_start = price_history.iloc[start_idx].where(lambda s: s > 0)
        # Ensure symbol is still actively trading as of `as_of`
        p_latest = price_history.iloc[-1].where(lambda s: s > 0)

        momentum_scores = ((p_end / p_start) - 1.0).where(p_latest.notna())
        momentum_scores = momentum_scores.replace([float("inf"), float("-inf")], float("nan")).dropna()
        return {sym: float(val) for sym, val in momentum_scores.items()}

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
        momentum_scores = pd.Series(scores, dtype=float)
        top_k = min(self.top_k, len(momentum_scores))
        selected = momentum_scores.nlargest(top_k).index.tolist()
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
        """Select top-k momentum symbols and compute inverse-volatility weights."""
        weights, _ = self.select_and_weight_with_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
            prev_weights=prev_weights,
        )
        return weights

    def _momentum_selection(
        self,
        prices: pd.DataFrame,
        as_of: pd.Timestamp,
        daily_returns: pd.DataFrame | None = None,
    ) -> list[str]:
        """Return the top-k tickers ranked by 12-1 momentum."""
        scores_dict = self.compute_signals(
            prices=prices,
            daily_returns=daily_returns if daily_returns is not None else pd.DataFrame(),
            as_of=as_of,
        )
        if not scores_dict:
            return []

        momentum_scores = pd.Series(scores_dict, dtype=float)
        top_k = min(self.top_k, len(momentum_scores))
        return momentum_scores.nlargest(top_k).index.tolist()

