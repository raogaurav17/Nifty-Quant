"""Abstract base class and shared portfolio sizing routines for trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Strategy(ABC):
    """Abstract base class defining the strategy interface and position sizing routines."""

    DAYS_PER_YEAR: int = 252
    signal_label: str = "SIGNAL SCORE"
    rank_note: str = "Ranked by strategy signal score."
    require_positive_signal: bool = False

    @abstractmethod
    def select_and_weight(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Compute portfolio weights for all universe symbols on a rebalance date.

        Args:
            prices: Historical adjusted close prices matrix (columns = symbols).
            daily_returns: Historical daily percentage returns matrix.
            as_of: Timestamp of the rebalance date.
            prev_weights: Optional pre-rebalance drifted portfolio weights for turnover controls.

        Returns:
            Series of portfolio weights indexed by symbol (sum of weights <= 1.0).
        """
        raise NotImplementedError

    def select_and_weight_with_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> tuple[pd.Series, dict[str, float]]:
        """Compute portfolio weights and raw signal scores in a single pass."""
        try:
            weights = self.select_and_weight(
                prices=prices,
                daily_returns=daily_returns,
                as_of=as_of,
                prev_weights=prev_weights,
            )
        except TypeError:
            # Backward compatibility for custom Strategy subclasses without prev_weights arg
            weights = self.select_and_weight(
                prices=prices,
                daily_returns=daily_returns,
                as_of=as_of,
            )
        scores = self.compute_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
        )
        return weights, scores

    @property
    @abstractmethod
    def min_history_days(self) -> int:
        """Minimum price bars required before generating the first signal."""
        raise NotImplementedError

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Compute raw selection signal scores for all eligible symbols as of a date.

        Args:
            prices: Historical adjusted close prices matrix.
            daily_returns: Historical daily percentage returns matrix.
            as_of: Timestamp as of which to compute signals.

        Returns:
            Dictionary mapping symbol string to numeric signal score.
        """
        return {}

    # ── Shared Position Sizing & Risk Management Helpers ────────────────────────

    def _inverse_vol_weights(
        self,
        daily_returns: pd.DataFrame,
        symbols: list[str],
        as_of: pd.Timestamp,
        vol_lookback_days: int | None = None,
        max_weight: float | None = None,
        cash_buffer: float | None = None,
        target_annual_vol: float | None = None,
    ) -> pd.Series:
        """Weight selected symbols inversely proportional to their realized volatility."""
        if not symbols:
            return pd.Series(dtype=float)

        lookback = vol_lookback_days if vol_lookback_days is not None else getattr(self, "vol_lookback_days", 60)
        c_buffer = cash_buffer if cash_buffer is not None else getattr(self, "cash_buffer", 0.05)

        ret_slice = daily_returns.loc[:as_of, symbols].tail(lookback)
        min_obs = min(len(ret_slice), max(10, lookback // 2))
        counts = ret_slice.count()
        vols = ret_slice.std(ddof=1).where(counts >= min_obs).replace(0.0, np.nan)
        inv_vol = (1.0 / vols).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        total = inv_vol.sum()
        if total <= 0.0 or not np.isfinite(total):
            raw_weights = pd.Series(1.0 / len(symbols), index=symbols)
        else:
            raw_weights = inv_vol / total

        weights = self._apply_weight_cap(raw_weights, max_weight=max_weight)
        weights = weights * (1.0 - c_buffer)
        weights = self._apply_vol_target(
            weights=weights,
            daily_returns=daily_returns,
            symbols=symbols,
            as_of=as_of,
            vol_lookback_days=lookback,
            target_annual_vol=target_annual_vol,
        )
        return weights

    def _apply_weight_cap(
        self,
        weights: pd.Series,
        max_weight: float | None = None,
    ) -> pd.Series:
        """Strictly cap every position at max_weight and redistribute excess to uncapped names.

        If ``max_weight * N < 1.0``, all N names are capped at ``max_weight`` and the
        unallocated remainder stays in cash rather than relaxing the user's risk cap.
        """
        w = weights.copy().astype(float)
        n = len(w)
        if n == 0:
            return w

        cap = max_weight if max_weight is not None else getattr(self, "max_weight", 0.20)
        if cap <= 0.0:
            return pd.Series(0.0, index=w.index)

        if n == 1:
            return w.clip(upper=cap)

        # If total capacity (n * cap) cannot absorb 100%, strictly cap without breaching max_weight
        if cap * n <= 1.0 + 1e-12:
            if cap * n < 1.0 - 1e-12:
                return w.clip(upper=cap)
            # Exact boundary (cap == 1/n): redistribute excess up to cap
            return pd.Series(cap, index=w.index)

        for _ in range(100):
            over = w > cap + 1e-12
            under = ~over
            if not over.any():
                break
            excess = (w[over] - cap).sum()
            w[over] = cap
            if under.any() and w[under].sum() > 0:
                w[under] += excess * (w[under] / w[under].sum())
            else:
                break
        return w.clip(upper=cap)

    def _apply_vol_target(
        self,
        weights: pd.Series,
        daily_returns: pd.DataFrame,
        symbols: list[str],
        as_of: pd.Timestamp,
        vol_lookback_days: int | None = None,
        target_annual_vol: float | None = None,
    ) -> pd.Series:
        """Scale weights to hit target_annual_vol; never lever above 1.0."""
        lookback = vol_lookback_days if vol_lookback_days is not None else getattr(self, "vol_lookback_days", 60)
        target_vol = target_annual_vol if target_annual_vol is not None else getattr(self, "target_annual_vol", 0.10)

        ret_slice = daily_returns.loc[:as_of, symbols].tail(lookback)
        min_periods = min(len(ret_slice), max(5, lookback // 4))
        cov = ret_slice.cov(min_periods=min_periods)

        # Guard against NaN entries in sparse covariance matrices:
        # fill missing off-diagonals with 0.0 and fall back to median variance on missing diagonals.
        cov_values = cov.reindex(index=symbols, columns=symbols).to_numpy(dtype=float, copy=True)
        diag = np.diag(cov_values)
        valid_diag = diag[np.isfinite(diag) & (diag > 0.0)]
        if len(valid_diag) == 0:
            return weights
        fallback_var = float(np.median(valid_diag))
        cov_values = np.where(np.isfinite(cov_values), cov_values, 0.0)
        for idx in range(len(symbols)):
            if cov_values[idx, idx] <= 0.0:
                cov_values[idx, idx] = fallback_var

        w_vec = weights.reindex(symbols, fill_value=0.0).to_numpy(dtype=float)
        port_var = float(w_vec @ cov_values @ w_vec)

        if not np.isfinite(port_var) or port_var <= 0.0:
            return weights

        port_daily_vol = float(np.sqrt(port_var))
        target_daily_vol = target_vol / float(np.sqrt(self.DAYS_PER_YEAR))

        scalar = min(target_daily_vol / port_daily_vol, 1.0)
        return weights * scalar


