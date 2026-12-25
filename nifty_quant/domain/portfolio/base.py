"""Abstract PortfolioConstructor interface and shared risk/turnover controls."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd

from nifty_quant.domain.portfolio.covariance import estimate_covariance


class PortfolioConstructor(ABC):
    """Converts cross-sectional alpha scores into risk- and turnover-controlled weights."""

    DAYS_PER_YEAR: int = 252
    method_name: str = "base"

    def __init__(
        self,
        top_k: int = 10,
        buffer_k: int | None = None,
        min_trade_delta: float = 0.0,
        vol_lookback_days: int = 60,
        max_weight: float = 0.20,
        cash_buffer: float = 0.05,
        target_annual_vol: float = 0.10,
        cov_estimator: str = "ledoit_wolf",
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if buffer_k is not None and buffer_k < top_k:
            raise ValueError(f"buffer_k ({buffer_k}) must be >= top_k ({top_k})")
        if min_trade_delta < 0.0 or min_trade_delta > 0.5:
            raise ValueError(f"min_trade_delta must be in [0.0, 0.5], got {min_trade_delta}")
        if vol_lookback_days < 5:
            raise ValueError(f"vol_lookback_days must be >= 5, got {vol_lookback_days}")
        if max_weight <= 0.0 or max_weight > 1.0:
            raise ValueError(f"max_weight must be in (0, 1], got {max_weight}")
        if cash_buffer < 0.0 or cash_buffer >= 1.0:
            raise ValueError(f"cash_buffer must be in [0, 1), got {cash_buffer}")
        if target_annual_vol <= 0.0:
            raise ValueError(f"target_annual_vol must be > 0, got {target_annual_vol}")

        self.top_k = int(top_k)
        self.buffer_k = int(buffer_k) if buffer_k is not None else None
        self.min_trade_delta = float(min_trade_delta)
        self.vol_lookback_days = int(vol_lookback_days)
        self.max_weight = float(max_weight)
        self.cash_buffer = float(cash_buffer)
        self.target_annual_vol = float(target_annual_vol)
        self.cov_estimator = str(cov_estimator)

    def select_symbols(
        self,
        scores: pd.Series,
        prev_weights: pd.Series | None = None,
        require_positive: bool = False,
    ) -> list[str]:
        """Select up to ``top_k`` symbols with optional rank-based hysteresis ``buffer_k``."""
        if scores.empty:
            return []

        clean = pd.to_numeric(scores, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if require_positive:
            clean = clean[clean > 0.0]
        if clean.empty:
            return []

        # Deterministic descending rank (tie-break alphabetically by symbol)
        ranked_symbols = sorted(clean.index.tolist(), key=lambda sym: (-float(clean[sym]), str(sym)))
        target_count = min(self.top_k, len(ranked_symbols))

        if self.buffer_k is None or self.buffer_k <= self.top_k or prev_weights is None or prev_weights.empty:
            return ranked_symbols[:target_count]

        buffer_pool = ranked_symbols[: min(self.buffer_k, len(ranked_symbols))]
        held_in_buffer = [
            sym for sym in buffer_pool
            if float(prev_weights.get(sym, 0.0)) > 1e-9
        ]

        selected = held_in_buffer[:target_count]
        selected_set = set(selected)
        for sym in ranked_symbols:
            if len(selected) >= target_count:
                break
            if sym not in selected_set:
                selected.append(sym)
                selected_set.add(sym)

        return selected

    def construct(
        self,
        scores: dict[str, float] | pd.Series,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        universe_columns: pd.Index | Sequence[str],
        prev_weights: pd.Series | None = None,
        require_positive: bool = False,
    ) -> pd.Series:
        """Full portfolio construction pipeline: select -> weight -> cap -> cash -> vol-target -> deadband."""
        columns = pd.Index(universe_columns)
        score_series = scores if isinstance(scores, pd.Series) else pd.Series(scores, dtype=float)

        selected = self.select_symbols(
            scores=score_series,
            prev_weights=prev_weights,
            require_positive=require_positive,
        )
        if not selected:
            return pd.Series(0.0, index=columns, dtype=float)

        raw = self._compute_raw_weights(
            scores=score_series.reindex(selected),
            daily_returns=daily_returns,
            selected=selected,
            as_of=as_of,
        )
        raw = raw.reindex(selected, fill_value=0.0).fillna(0.0).clip(lower=0.0)
        total = float(raw.sum())
        if total <= 0.0 or not np.isfinite(total):
            raw = pd.Series(1.0 / len(selected), index=selected, dtype=float)
        else:
            raw = raw / total

        capped = self._apply_weight_cap(raw, max_weight=self.max_weight)
        buffered = capped * (1.0 - self.cash_buffer)
        targeted = self._apply_vol_target(
            weights=buffered,
            daily_returns=daily_returns,
            symbols=selected,
            as_of=as_of,
        )

        aligned = targeted.reindex(columns, fill_value=0.0).fillna(0.0).clip(lower=0.0)
        if self.min_trade_delta > 0.0 and prev_weights is not None and not prev_weights.empty:
            aligned = self._apply_trade_deadband(
                target_weights=aligned,
                prev_weights=prev_weights.reindex(columns, fill_value=0.0).fillna(0.0),
            )
        return aligned

    @abstractmethod
    def _compute_raw_weights(
        self,
        scores: pd.Series,
        daily_returns: pd.DataFrame,
        selected: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        """Return unscaled non-negative weights for the selected symbols."""
        raise NotImplementedError

    # ── Shared Risk & Turnover Controls ────────────────────────────────────────

    def _apply_weight_cap(
        self,
        weights: pd.Series,
        max_weight: float | None = None,
    ) -> pd.Series:
        """Strictly cap every position at max_weight and redistribute excess to uncapped names."""
        w = weights.copy().astype(float)
        n = len(w)
        if n == 0:
            return w

        cap = max_weight if max_weight is not None else self.max_weight
        if cap <= 0.0:
            return pd.Series(0.0, index=w.index, dtype=float)
        if n == 1:
            return w.clip(upper=cap)

        if cap * n <= 1.0 + 1e-12:
            if cap * n < 1.0 - 1e-12:
                return w.clip(upper=cap)
            return pd.Series(cap, index=w.index, dtype=float)

        for _ in range(100):
            over = w > cap + 1e-12
            under = ~over
            if not over.any():
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under_sum = float(w[under].sum())
            if under.any() and under_sum > 0.0:
                w[under] += excess * (w[under] / under_sum)
            else:
                break
        return w.clip(upper=cap)

    def _apply_vol_target(
        self,
        weights: pd.Series,
        daily_returns: pd.DataFrame,
        symbols: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        """Scale weights to hit target_annual_vol using shrinkage covariance; never lever > 1.0."""
        available = [s for s in symbols if s in daily_returns.columns]
        if not available:
            return weights

        ret_slice = daily_returns.loc[:as_of, available].tail(self.vol_lookback_days)
        if len(ret_slice) < 2:
            return weights

        cov = estimate_covariance(ret_slice, method=self.cov_estimator)
        w_vec = weights.reindex(available, fill_value=0.0).to_numpy(dtype=float)
        port_var = float(w_vec @ cov @ w_vec)
        if not np.isfinite(port_var) or port_var <= 0.0:
            return weights

        port_daily_vol = float(np.sqrt(port_var))
        target_daily_vol = self.target_annual_vol / float(np.sqrt(self.DAYS_PER_YEAR))
        scalar = min(target_daily_vol / port_daily_vol, 1.0)
        return weights * scalar

    def _apply_trade_deadband(
        self,
        target_weights: pd.Series,
        prev_weights: pd.Series,
    ) -> pd.Series:
        """Suppress small drift rebalance adjustments below ``min_trade_delta`` for continuing names.

        Entries (prev == 0 -> target > 0) and full exits (prev > 0 -> target == 0) are always executed.
        """
        result = target_weights.copy().astype(float)
        continuing = (prev_weights > 1e-9) & (target_weights > 1e-9)
        within_band = continuing & ((target_weights - prev_weights).abs() < self.min_trade_delta)

        if not within_band.any():
            return result

        result[within_band] = prev_weights[within_band].clip(upper=self.max_weight)

        # Ensure total gross weight never exceeds max investable envelope (1 - cash_buffer)
        max_gross = 1.0 - self.cash_buffer
        total_w = float(result.sum())
        if total_w > max_gross + 1e-12:
            adjustable = (~within_band) & (result > 0.0)
            adj_sum = float(result[adjustable].sum())
            excess = total_w - max_gross
            if adjustable.any() and adj_sum > excess:
                result[adjustable] *= (adj_sum - excess) / adj_sum
            else:
                result *= max_gross / total_w

        return result.clip(lower=0.0, upper=self.max_weight)
