"""Built-in portfolio constructors: Equal Weight, Inverse Vol, Signal-Tilted, Min-Variance, Risk Parity."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from nifty_quant.domain.portfolio.base import PortfolioConstructor
from nifty_quant.domain.portfolio.covariance import estimate_covariance
from nifty_quant.domain.portfolio.registry import register_portfolio

logger = logging.getLogger(__name__)


def _inverse_vol_vector(daily_returns: pd.DataFrame, selected: list[str], as_of: pd.Timestamp, lookback: int) -> pd.Series:
    """Helper returning normalized inverse-volatility weights across selected symbols."""
    available = [s for s in selected if s in daily_returns.columns]
    if not available:
        return pd.Series(1.0 / len(selected), index=selected, dtype=float)

    ret_slice = daily_returns.loc[:as_of, available].tail(lookback)
    min_obs = min(len(ret_slice), max(10, lookback // 2))
    counts = ret_slice.count()
    vols = ret_slice.std(ddof=1).where(counts >= min_obs).replace(0.0, np.nan)
    inv_vol = (1.0 / vols).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    total = float(inv_vol.sum())
    if total <= 0.0 or not np.isfinite(total):
        return pd.Series(1.0 / len(selected), index=selected, dtype=float)
    out = (inv_vol / total).reindex(selected, fill_value=0.0)
    return out / float(out.sum())


@register_portfolio("equal_weight")
class EqualWeightPortfolio(PortfolioConstructor):
    """Allocates equal raw weight (1/K) to all selected names prior to risk overlays."""

    def _compute_raw_weights(
        self,
        scores: pd.Series,
        daily_returns: pd.DataFrame,
        selected: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        del scores, daily_returns, as_of
        return pd.Series(1.0 / len(selected), index=selected, dtype=float)


@register_portfolio("inverse_vol", aliases=("inverse_volatility",))
class InverseVolPortfolio(PortfolioConstructor):
    """Weights selected symbols inversely proportional to trailing realized volatility."""

    def _compute_raw_weights(
        self,
        scores: pd.Series,
        daily_returns: pd.DataFrame,
        selected: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        del scores
        return _inverse_vol_vector(daily_returns, selected, as_of, self.vol_lookback_days)


@register_portfolio("signal_tilted")
class SignalTiltedPortfolio(PortfolioConstructor):
    """Weights selected symbols by outlier-resistant cross-sectional rank softmax tilt."""

    def __init__(
        self,
        temperature: float = 0.5,
        **kwargs,
    ) -> None:
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        super().__init__(**kwargs)
        self.temperature = float(temperature)

    def _compute_raw_weights(
        self,
        scores: pd.Series,
        daily_returns: pd.DataFrame,
        selected: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        del daily_returns, as_of
        score_series = pd.to_numeric(scores.reindex(selected), errors="coerce")
        vals = score_series.to_numpy(dtype=float)
        if len(vals) <= 1 or not np.isfinite(vals).all():
            return pd.Series(1.0 / len(selected), index=selected, dtype=float)

        if float(np.std(vals, ddof=0)) <= 1e-12:
            return pd.Series(1.0 / len(selected), index=selected, dtype=float)

        # Standardize cross-sectional ranks so single parabolic outliers cannot hijack weights
        ranks = score_series.rank(method="average").to_numpy(dtype=float)
        std = float(np.std(ranks, ddof=0))
        if std <= 1e-12 or not np.isfinite(std):
            return pd.Series(1.0 / len(selected), index=selected, dtype=float)

        z = (ranks - float(np.mean(ranks))) / std
        scaled = self.temperature * z
        scaled -= float(np.max(scaled))
        exp_w = np.exp(scaled)
        weights = exp_w / float(np.sum(exp_w))
        return pd.Series(weights, index=selected, dtype=float)


@register_portfolio("min_variance")
class MinVariancePortfolio(PortfolioConstructor):
    """Long-only Minimum Variance optimization over shrinkage covariance via SLSQP."""

    def _compute_raw_weights(
        self,
        scores: pd.Series,
        daily_returns: pd.DataFrame,
        selected: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        del scores
        n = len(selected)
        if n <= 1:
            return pd.Series(1.0, index=selected, dtype=float)

        available = [s for s in selected if s in daily_returns.columns]
        if len(available) < 2:
            return _inverse_vol_vector(daily_returns, selected, as_of, self.vol_lookback_days)

        ret_slice = daily_returns.loc[:as_of, available].tail(self.vol_lookback_days)
        cov = estimate_covariance(ret_slice, method=self.cov_estimator)
        # Scale covariance to O(1) for clean SLSQP numerical conditioning
        scale = float(np.trace(cov)) / float(len(available))
        cov_scaled = cov / max(scale, 1e-12)

        k = len(available)
        upper = max(self.max_weight, 1.0 / k + 1e-6)
        bounds = [(0.0, upper)] * k
        x0 = _inverse_vol_vector(daily_returns, available, as_of, self.vol_lookback_days).to_numpy(dtype=float)
        x0 = np.clip(x0, 0.0, upper)
        x0 /= float(np.sum(x0))

        def objective(w: np.ndarray) -> float:
            return float(w @ cov_scaled @ w)

        def jac(w: np.ndarray) -> np.ndarray:
            return 2.0 * (cov_scaled @ w)

        res = minimize(
            objective,
            x0,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"ftol": 1e-10, "maxiter": 250},
        )
        if not res.success or not np.isfinite(res.x).all() or float(np.sum(res.x)) <= 0.0:
            logger.debug("MinVariance SLSQP fallback to inverse-vol: %s", res.message)
            return _inverse_vol_vector(daily_returns, selected, as_of, self.vol_lookback_days)

        w_opt = np.clip(res.x, 0.0, upper)
        w_opt /= float(np.sum(w_opt))
        return pd.Series(w_opt, index=available, dtype=float).reindex(selected, fill_value=0.0)


@register_portfolio("risk_parity")
class RiskParityPortfolio(PortfolioConstructor):
    """Long-only Equal Risk Contribution (ERC) optimization over shrinkage covariance via SLSQP."""

    def _compute_raw_weights(
        self,
        scores: pd.Series,
        daily_returns: pd.DataFrame,
        selected: list[str],
        as_of: pd.Timestamp,
    ) -> pd.Series:
        del scores
        n = len(selected)
        if n <= 1:
            return pd.Series(1.0, index=selected, dtype=float)

        available = [s for s in selected if s in daily_returns.columns]
        if len(available) < 2:
            return _inverse_vol_vector(daily_returns, selected, as_of, self.vol_lookback_days)

        ret_slice = daily_returns.loc[:as_of, available].tail(self.vol_lookback_days)
        cov = estimate_covariance(ret_slice, method=self.cov_estimator)
        scale = float(np.trace(cov)) / float(len(available))
        cov_scaled = cov / max(scale, 1e-12)

        k = len(available)
        target_rc = 1.0 / float(k)
        upper = max(self.max_weight, target_rc + 1e-6)
        bounds = [(1e-6, upper)] * k

        x0 = _inverse_vol_vector(daily_returns, available, as_of, self.vol_lookback_days).to_numpy(dtype=float)
        x0 = np.clip(x0, 1e-6, upper)
        x0 /= float(np.sum(x0))

        def objective(w: np.ndarray) -> float:
            marginal = cov_scaled @ w
            port_var = float(w @ marginal)
            if port_var <= 1e-16:
                return 1e6
            rel_rc = (w * marginal) / port_var
            diff = rel_rc - target_rc
            return float(np.dot(diff, diff))

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"ftol": 1e-12, "maxiter": 300},
        )
        if not res.success or not np.isfinite(res.x).all() or float(np.sum(res.x)) <= 0.0:
            logger.debug("RiskParity SLSQP fallback to inverse-vol: %s", res.message)
            return _inverse_vol_vector(daily_returns, selected, as_of, self.vol_lookback_days)

        w_opt = np.clip(res.x, 0.0, upper)
        w_opt /= float(np.sum(w_opt))
        return pd.Series(w_opt, index=available, dtype=float).reindex(selected, fill_value=0.0)
