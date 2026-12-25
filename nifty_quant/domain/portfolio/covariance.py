"""Covariance estimation utilities for portfolio construction and risk targeting."""

from __future__ import annotations

import numpy as np
import pandas as pd

_VALID_COV_ESTIMATORS = frozenset({"ledoit_wolf", "ewma", "sample"})


def _ledoit_wolf_identity(centered: np.ndarray) -> np.ndarray:
    """Analytical Ledoit-Wolf (2004) shrinkage toward a scaled identity matrix.

    Args:
        centered: Mean-centered return matrix of shape ``(T, N)`` with finite values.

    Returns:
        Symmetric positive-semidefinite covariance matrix of shape ``(N, N)``.
    """
    n_obs, n_assets = centered.shape
    if n_obs < 2 or n_assets == 0:
        return np.eye(n_assets, dtype=float) * 1e-4

    # Sample covariance with 1/T normalization as defined in Ledoit & Wolf (2004)
    sample_cov = (centered.T @ centered) / float(n_obs)
    mu = float(np.trace(sample_cov)) / float(n_assets)
    target = mu * np.eye(n_assets, dtype=float)

    diff = sample_cov - target
    delta_sq = float(np.sum(diff * diff))
    if not np.isfinite(delta_sq) or delta_sq <= 1e-18:
        return target

    # Compute b_bar^2 = (1 / T^2) * sum_t || x_t x_t^T - S ||_F^2 efficiently
    row_norms_sq = np.einsum("ti,ti->t", centered, centered)
    quad_terms = np.einsum("ti,ij,tj->t", centered, sample_cov, centered)
    sample_frob_sq = float(np.sum(sample_cov * sample_cov))
    per_obs_sq = np.maximum(row_norms_sq * row_norms_sq - 2.0 * quad_terms + sample_frob_sq, 0.0)
    b_bar_sq = float(np.sum(per_obs_sq)) / float(n_obs * n_obs)

    shrinkage = float(np.clip(b_bar_sq / delta_sq, 0.0, 1.0))
    shrunk = shrinkage * target + (1.0 - shrinkage) * sample_cov

    # Apply Bessel correction factor so variance scale matches sample ddof=1
    bessel = float(n_obs) / float(max(n_obs - 1, 1))
    return shrunk * bessel


def _ewma_covariance(centered: np.ndarray, halflife: float) -> np.ndarray:
    """Exponentially weighted moving covariance over centered returns ``(T, N)``."""
    n_obs, n_assets = centered.shape
    if n_obs < 2 or n_assets == 0:
        return np.eye(n_assets, dtype=float) * 1e-4

    decay = float(np.log(2.0) / max(halflife, 1.0))
    ages = np.arange(n_obs - 1, -1, -1, dtype=float)
    weights = np.exp(-decay * ages)
    weights /= float(np.sum(weights))

    weighted = centered * np.sqrt(weights)[:, np.newaxis]
    return weighted.T @ weighted


def estimate_covariance(
    returns: pd.DataFrame,
    method: str = "ledoit_wolf",
    min_periods: int | None = None,
) -> np.ndarray:
    """Estimate a clean, symmetric, positive-definite covariance matrix.

    Args:
        returns: DataFrame of daily returns with columns = selected assets.
        method: One of ``'ledoit_wolf'``, ``'ewma'``, or ``'sample'``.
        min_periods: Optional minimum non-NaN observations per asset for valid variance.

    Returns:
        NumPy ``(N, N)`` covariance matrix aligned with ``returns.columns``.
    """
    if method not in _VALID_COV_ESTIMATORS:
        raise ValueError(
            f"Unsupported covariance estimator {method!r}. "
            f"Choose from {sorted(_VALID_COV_ESTIMATORS)}."
        )

    n_assets = returns.shape[1]
    if n_assets == 0:
        return np.empty((0, 0), dtype=float)

    clean = returns.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    n_obs = len(clean)
    if n_obs < 2:
        return np.eye(n_assets, dtype=float) * 1e-4

    req_periods = min_periods if min_periods is not None else min(n_obs, max(5, n_obs // 4))

    # Pairwise variances for fallback diagonal floor
    per_col_counts = clean.count().to_numpy(dtype=int)
    per_col_vars = clean.var(ddof=1).to_numpy(dtype=float)
    valid_vars = per_col_vars[
        (per_col_counts >= req_periods) & np.isfinite(per_col_vars) & (per_col_vars > 0.0)
    ]
    fallback_var = float(np.median(valid_vars)) if len(valid_vars) > 0 else 1e-4

    if method == "sample":
        cov_df = clean.cov(min_periods=req_periods)
        cov = cov_df.to_numpy(dtype=float, copy=True)
        cov = np.where(np.isfinite(cov), cov, 0.0)
    else:
        # Mean-center each column on its observed entries; fill sparse missing entries with 0 deviation
        col_means = clean.mean(axis=0).fillna(0.0)
        centered_df = clean.sub(col_means, axis=1).fillna(0.0)
        centered = centered_df.to_numpy(dtype=float)

        if method == "ledoit_wolf":
            cov = _ledoit_wolf_identity(centered)
        else:
            halflife = max(5.0, float(n_obs) / 3.0)
            cov = _ewma_covariance(centered, halflife=halflife)

    # Symmetrize and replace missing/degenerate diagonal entries with fallback variance
    cov = 0.5 * (cov + cov.T)
    for i in range(n_assets):
        if per_col_counts[i] < req_periods or not np.isfinite(cov[i, i]) or cov[i, i] <= 0.0:
            cov[i, :] = 0.0
            cov[:, i] = 0.0
            cov[i, i] = fallback_var

    # Guarantee positive definiteness via tiny diagonal regularization if needed
    eigvals = np.linalg.eigvalsh(cov)
    min_eig = float(eigvals[0]) if len(eigvals) > 0 else 0.0
    if min_eig <= 0.0:
        jitter = abs(min_eig) + max(fallback_var * 1e-6, 1e-10)
        cov = cov + jitter * np.eye(n_assets, dtype=float)

    return cov
