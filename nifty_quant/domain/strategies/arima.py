"""ARIMA / AR signal strategy with inverse-volatility sizing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import warnings

import numpy as np
import pandas as pd

from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import register

_LOG = logging.getLogger(__name__)


def _batch_ar_ols(
    history: np.ndarray,   # shape (T, N), columns = symbols
    p: int,
    steps: int = 1,
    ridge_alpha: float = 0.0,
) -> np.ndarray:
    """Fit AR(p) via OLS / Ridge for all N symbols simultaneously and return cumulative h-step forecast."""
    T, N = history.shape
    n_rows = T - p

    if n_rows < 2 or N == 0:
        return np.zeros(N)

    X_stack = np.empty((N, n_rows, p + 1), dtype=np.float64)
    for k in range(p):
        X_stack[:, :, k] = history[p - k - 1: T - k - 1, :].T
    X_stack[:, :, p] = 1.0  # intercept

    y_stack = history[p:, :].T

    gram = np.einsum("nti,ntj->nij", X_stack, X_stack)
    if ridge_alpha > 0.0 and p > 0:
        # Scale-invariant Ridge: penalize noisy AR lag slopes proportionally to each series'
        # lag energy diag(X^T X) while leaving the drift intercept unpenalized, so shrinkage
        # strength 1/(1 + ridge_alpha) is uniform across volatilities and fit windows.
        lag_idx = np.arange(p)
        lag_scale = np.maximum(gram[:, lag_idx, lag_idx], 1e-12)
        gram[:, lag_idx, lag_idx] += float(ridge_alpha) * lag_scale
    cross = np.einsum("nti,nt->ni", X_stack, y_stack)

    # Solve systems, fallback on singularity
    try:
        coeffs = np.linalg.solve(gram, cross[:, :, np.newaxis]).squeeze(-1)  # (N, p+1)
    except np.linalg.LinAlgError:
        coeffs_list = []
        for i in range(N):
            try:
                if ridge_alpha > 0.0:
                    c, *_ = np.linalg.lstsq(gram[i], cross[i], rcond=None)
                else:
                    c, *_ = np.linalg.lstsq(X_stack[i], y_stack[i], rcond=None)
            except Exception:  # noqa: BLE001
                c = np.zeros(p + 1)
            coeffs_list.append(c)
        coeffs = np.array(coeffs_list)  # (N, p+1)

    x_new = np.empty((N, p + 1), dtype=np.float64)
    for k in range(p):
        x_new[:, k] = history[T - 1 - k, :]   # lag k+1
    x_new[:, p] = 1.0

    if steps <= 1:
        return np.einsum("ni,ni->n", coeffs, x_new)

    # Iterated multi-step cumulative log-return forecast across `steps` trading days
    cum_forecast = np.zeros(N, dtype=np.float64)
    for _ in range(steps):
        step_fc = np.einsum("ni,ni->n", coeffs, x_new)
        # Guard against explosive unstable AR roots
        step_fc = np.clip(step_fc, -0.5, 0.5)
        cum_forecast += step_fc
        if p > 1:
            x_new[:, 1:p] = x_new[:, 0:p - 1]
        x_new[:, 0] = step_fc
    return cum_forecast


def _mle_forecast_one(
    series: np.ndarray,
    order: tuple[int, int, int],
    steps: int = 1,
) -> float | None:
    """Fit ARIMA via MLE for a single time series and return cumulative h-step forecast."""
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
    except ImportError:
        raise ImportError("statsmodels is required for method='mle'.")

    if len(series) < sum(order) + 10:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            result = ARIMA(series, order=order).fit()
            fc = result.forecast(steps=max(1, steps))
            return float(np.sum(fc))
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("ARIMA MLE fit failed: %s", exc)
        return None


@register("arima")
class ARIMAStrategy(Strategy):
    """AR / ARIMA signal strategy with inverse-volatility position sizing."""

    signal_label: str = "AR FORECAST"
    signal_format: str = "percent"
    rank_note: str = "Ranked by Ridge-regularized AR return forecast -- the actual selection signal."
    require_positive_signal: bool = True

    def __init__(
        self,
        method: str = "ols",
        arima_p: int = 2,
        arima_d: int = 0,
        arima_q: int = 0,
        fit_window: int = 252,
        forecast_horizon: int = 21,
        ridge_alpha: float = 5.0,
        top_k: int = 15,
        vol_lookback_days: int = 60,
        max_weight: float = 0.20,
        cash_buffer: float = 0.0,
        target_annual_vol: float | None = None,
        max_workers: int = 4,
    ) -> None:
        if method not in ("ols", "mle"):
            raise ValueError(f"method must be 'ols' or 'mle', got '{method}'")
        if forecast_horizon < 1:
            raise ValueError(f"forecast_horizon must be >= 1, got {forecast_horizon}")
        if ridge_alpha < 0.0:
            raise ValueError(f"ridge_alpha must be >= 0, got {ridge_alpha}")
        self.method = method
        self.p = arima_p
        self.d = arima_d
        self.q = arima_q
        self.order = (arima_p, arima_d, arima_q)
        self.fit_window = fit_window
        self.forecast_horizon = forecast_horizon
        self.ridge_alpha = float(ridge_alpha)
        self.top_k = top_k
        self.vol_lookback_days = vol_lookback_days
        self.max_weight = max_weight
        self.cash_buffer = cash_buffer
        self.target_annual_vol = target_annual_vol
        self.max_workers = max_workers

    @property
    def min_history_days(self) -> int:
        """Minimum historical price bars required before generating signals."""
        return max(self.fit_window + 1, self.vol_lookback_days + 1)

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Compute AR/ARIMA return forecasts for symbols with valid history as of as_of."""
        ret_window = daily_returns.loc[:as_of].tail(self.fit_window)
        # Filter to symbols with valid log-returns (returns > -1.0)
        log_returns = np.log1p(ret_window.where(ret_window > -1.0))

        if self.method == "ols":
            return self._ols_forecasts(log_returns)
        return self._mle_forecasts(log_returns)

    def select_and_weight_with_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> tuple[pd.Series, dict[str, float]]:
        del prev_weights
        forecasts = self.compute_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
        )
        selected = self._select_symbols(forecasts)
        if not selected:
            return pd.Series(0.0, index=prices.columns), forecasts

        weights = self._inverse_vol_weights(
            daily_returns=daily_returns,
            symbols=selected,
            as_of=as_of,
        )
        return weights.reindex(prices.columns, fill_value=0.0), forecasts

    def select_and_weight(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Select symbols with positive forecasts and compute inverse-volatility weights."""
        weights, _ = self.select_and_weight_with_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
            prev_weights=prev_weights,
        )
        return weights

    def _ols_forecasts(self, log_returns: pd.DataFrame) -> dict[str, float]:
        """Batched AR(p) OLS across symbols with complete/sufficient non-NaN history."""
        if log_returns.empty:
            return {}

        min_obs = max(self.p + 5, self.fit_window // 2)
        # Symbols with zero NaNs across the window can be solved in a single vectorized batch
        complete_cols = [c for c in log_returns.columns if log_returns[c].notna().all()]
        partial_cols = [
            c for c in log_returns.columns
            if c not in complete_cols
            and log_returns[c].count() >= min_obs
            and log_returns[c].iloc[-self.p:].notna().all()
        ]

        forecasts: dict[str, float] = {}

        if complete_cols and len(log_returns) >= min_obs:
            data = log_returns[complete_cols].to_numpy(dtype=np.float64)
            raw = _batch_ar_ols(
                data,
                self.p,
                steps=self.forecast_horizon,
                ridge_alpha=self.ridge_alpha,
            )
            for sym, fc in zip(complete_cols, raw):
                if np.isfinite(fc):
                    forecasts[sym] = float(fc)

        # Solve partially-listed symbols on their own contiguous valid observations (never fillna(0.0))
        for sym in partial_cols:
            clean_series = log_returns[sym].dropna().to_numpy(dtype=np.float64)
            if len(clean_series) >= min_obs:
                fc = float(
                    _batch_ar_ols(
                        clean_series[:, np.newaxis],
                        self.p,
                        steps=self.forecast_horizon,
                        ridge_alpha=self.ridge_alpha,
                    )[0]
                )
                if np.isfinite(fc):
                    forecasts[sym] = fc

        return forecasts

    def _mle_forecasts(self, log_returns: pd.DataFrame) -> dict[str, float]:
        """Parallel ARIMA MLE forecasts across symbols."""
        min_obs = max(sum(self.order) + 10, self.fit_window // 2)
        symbols = [
            c for c in log_returns.columns
            if log_returns[c].count() >= min_obs
            and (self.p == 0 or log_returns[c].iloc[-self.p:].notna().all())
        ]

        def _fit_one(sym: str) -> tuple[str, float | None]:
            series = log_returns[sym].dropna().to_numpy(dtype=np.float64)
            return sym, _mle_forecast_one(series, self.order, steps=self.forecast_horizon)

        forecasts: dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for sym, fc in pool.map(_fit_one, symbols):
                if fc is not None and np.isfinite(fc):
                    forecasts[sym] = fc
        return forecasts

    def _select_symbols(self, forecasts: dict[str, float]) -> list[str]:
        """Rank and select top-k symbols with positive expected return forecast."""
        positive = {sym: fc for sym, fc in forecasts.items() if fc > 0.0}
        if not positive:
            return []
        ranked = sorted(positive, key=positive.__getitem__, reverse=True)
        return ranked[: self.top_k]

