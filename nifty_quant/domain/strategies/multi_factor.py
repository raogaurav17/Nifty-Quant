"""Multi-Factor Rank Composite strategy blending Reversal, Momentum 12-1, and Downside Low-Vol."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import register


def _rank_zscore(series: pd.Series) -> pd.Series:
    """Convert a cross-sectional signal into outlier-resistant standardized percentile ranks."""
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return pd.Series(0.0, index=clean.index, dtype=float)
    pct = clean.rank(method="average", pct=True)
    std = float(pct.std(ddof=0))
    if not np.isfinite(std) or std <= 1e-12:
        return pd.Series(0.0, index=clean.index, dtype=float)
    return (pct - float(pct.mean())) / std


@register("multi_factor")
class MultiFactorStrategy(Strategy):
    """Cross-sectional rank-blended multi-factor alpha strategy.

    Combines three orthogonal equity premia:
      1. Short-term mean reversion (``reversion_lookback``, default 21d)
      2. Medium-term 12-1 momentum (``momentum_lookback`` skipping ``skip_recent_days``)
      3. Defensive downside low-volatility (``low_vol_lookback``, default 252d)
    """

    signal_label: str = "COMPOSITE"
    signal_format: str = "decimal"
    rank_note: str = "Ranked by rank-standardized Multi-Factor score (Reversal + Momentum 12-1 + Low-Vol)."

    def __init__(
        self,
        momentum_lookback: int = 252,
        skip_recent_days: int = 21,
        reversion_lookback: int = 21,
        low_vol_lookback: int = 252,
        reversion_weight: float = 0.40,
        momentum_weight: float = 0.35,
        low_vol_weight: float = 0.25,
        top_k: int = 15,
        vol_lookback_days: int = 60,
        max_weight: float = 0.20,
        cash_buffer: float = 0.0,
        target_annual_vol: float | None = None,
    ) -> None:
        if momentum_lookback < 20 or low_vol_lookback < 20:
            raise ValueError("momentum_lookback and low_vol_lookback must be >= 20")
        if reversion_lookback < 1 or skip_recent_days < 0:
            raise ValueError("reversion_lookback must be >= 1 and skip_recent_days >= 0")
        if reversion_weight < 0.0 or momentum_weight < 0.0 or low_vol_weight < 0.0:
            raise ValueError("Factor weights must be non-negative")
        total_w = float(reversion_weight + momentum_weight + low_vol_weight)
        if total_w <= 0.0:
            raise ValueError("At least one factor weight must be positive")

        self.momentum_lookback = int(momentum_lookback)
        self.skip_recent_days = int(skip_recent_days)
        self.reversion_lookback = int(reversion_lookback)
        self.low_vol_lookback = int(low_vol_lookback)
        self.reversion_weight = float(reversion_weight) / total_w
        self.momentum_weight = float(momentum_weight) / total_w
        self.low_vol_weight = float(low_vol_weight) / total_w
        self.top_k = top_k
        self.vol_lookback_days = vol_lookback_days
        self.max_weight = max_weight
        self.cash_buffer = cash_buffer
        self.target_annual_vol = target_annual_vol

    @property
    def min_history_days(self) -> int:
        """Minimum historical price bars required before generating signals."""
        return max(
            self.momentum_lookback + self.skip_recent_days + 1,
            self.low_vol_lookback + 1,
            self.reversion_lookback + 1,
            self.vol_lookback_days + 1,
        )

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Compute cross-sectional multi-factor composite z-scores as of ``as_of``."""
        price_history = prices.loc[:as_of]
        mom_end_idx = len(price_history) - 1 - self.skip_recent_days
        mom_start_idx = mom_end_idx - self.momentum_lookback
        rev_start_idx = len(price_history) - 1 - self.reversion_lookback

        if mom_start_idx < 0 or mom_end_idx < 0 or rev_start_idx < 0:
            return {}

        p_latest = price_history.iloc[-1].where(lambda s: s > 0.0)
        p_mom_end = price_history.iloc[mom_end_idx].where(lambda s: s > 0.0)
        p_mom_start = price_history.iloc[mom_start_idx].where(lambda s: s > 0.0)
        p_rev_start = price_history.iloc[rev_start_idx].where(lambda s: s > 0.0)

        mom_raw = ((p_mom_end / p_mom_start) - 1.0).where(p_latest.notna())
        rev_raw = -((p_latest / p_rev_start) - 1.0)

        ret_slice = daily_returns.loc[:as_of].tail(self.low_vol_lookback)
        min_obs = max(20, self.low_vol_lookback // 2)
        if len(ret_slice) < min_obs:
            return {}

        counts = ret_slice.count()
        total_vol = ret_slice.std(ddof=1).where(counts >= min_obs) * np.sqrt(self.DAYS_PER_YEAR)
        downside_var = ret_slice.clip(upper=0.0).pow(2).mean().where(counts >= min_obs)
        dvol = np.sqrt(downside_var) * np.sqrt(self.DAYS_PER_YEAR)
        vol = dvol.where(dvol > 0.0, total_vol).where(lambda s: s > 0.0)
        lv_raw = (1.0 / vol).reindex(p_latest.index).where(p_latest.notna())

        z_rev = _rank_zscore(rev_raw)
        z_mom = _rank_zscore(mom_raw)
        z_lv = _rank_zscore(lv_raw)

        common = z_rev.index.intersection(z_mom.index).intersection(z_lv.index)
        if common.empty:
            return {}

        composite = (
            self.reversion_weight * z_rev.reindex(common)
            + self.momentum_weight * z_mom.reindex(common)
            + self.low_vol_weight * z_lv.reindex(common)
        ).replace([np.inf, -np.inf], np.nan).dropna()
        return {sym: float(val) for sym, val in composite.items()}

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
        """Select top-k multi-factor stocks and compute portfolio weights."""
        weights, _ = self.select_and_weight_with_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
            prev_weights=prev_weights,
        )
        return weights
