"""Integrated benchmark construction: Dynamic Equal-Weight NIFTY 50 and market ticker benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import logging

import numpy as np
import pandas as pd

from nifty_quant.domain.metrics import PerformanceMetrics, calculate_metrics
from nifty_quant.interfaces.price_repository import PriceRepository
from nifty_quant.interfaces.universe_provider import UniverseProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkSeries:
    """Immutable container for a benchmark return stream, equity curve, and metrics."""

    name: str
    label: str
    ticker: str | None
    returns: pd.Series
    equity_curve: pd.Series
    metrics: PerformanceMetrics
    weights: pd.DataFrame | None = None
    missing_days: int = 0
    warnings: tuple[str, ...] = ()


def build_equal_weight_benchmark(
    prices: pd.DataFrame,
    universe: UniverseProvider,
    eval_dates: pd.DatetimeIndex,
    initial_capital: float,
    rebalance_every: int = 21,
    risk_free_rate: float = 0.065,
    annualization_factor: int = 252,
    name: str = "equal_weight",
    label: str = "NIFTY 50 Dynamic Equal-Weight",
) -> BenchmarkSeries:
    """Build a zero-download share-drifting Dynamic Equal-Weight universe benchmark.

    Uses the exact same active constituent timeline and rebalance cadence as the
    backtest engine (zero transaction costs) so active share and selection alpha
    are cleanly isolated from cap-weighting and survivorship effects.
    """
    columns = prices.columns
    n_assets = len(columns)
    n_days = len(eval_dates)
    col_to_idx = {col: idx for idx, col in enumerate(columns)}

    daily_returns = prices.pct_change(fill_method=None)
    equity_vals = np.empty(n_days, dtype=float)
    ret_vals = np.empty(n_days, dtype=float)
    weights_mat = np.zeros((n_days, n_assets), dtype=float)

    equity = float(initial_capital)
    current_weights = np.zeros(n_assets, dtype=float)
    last_rebal_idx: int | None = None

    for i, dt in enumerate(eval_dates):
        raw_ret = (
            daily_returns.loc[dt].reindex(columns).to_numpy(dtype=float)
            if dt in daily_returns.index
            else np.zeros(n_assets, dtype=float)
        )
        delisted_mask = (current_weights > 1e-12) & (~np.isfinite(raw_ret))
        clean_ret = np.where(np.isfinite(raw_ret), raw_ret, 0.0)

        gross_ret = float(np.dot(current_weights, clean_ret))
        equity = equity * (1.0 + gross_ret)
        if (1.0 + gross_ret) > 0.0:
            drifted = current_weights * (1.0 + clean_ret) / (1.0 + gross_ret)
        else:
            drifted = np.zeros(n_assets, dtype=float)

        active_set = set(universe.get_constituents(dt))
        scheduled = last_rebal_idx is None or (i - last_rebal_idx) >= rebalance_every
        reconstitution_exit = any(
            drifted[idx] > 1e-12 and col not in active_set
            for col, idx in col_to_idx.items()
        )

        if scheduled or reconstitution_exit or np.any(delisted_mask):
            eligible = [
                s for s in universe.get_constituents(dt)
                if s in prices.columns and dt in prices.index and pd.notna(prices.loc[dt, s])
            ]
            target = np.zeros(n_assets, dtype=float)
            if eligible:
                w_eq = 1.0 / float(len(eligible))
                for sym in eligible:
                    target[col_to_idx[sym]] = w_eq
            current_weights = target
            if scheduled:
                last_rebal_idx = i
        else:
            current_weights = drifted

        equity_vals[i] = equity
        ret_vals[i] = gross_ret
        weights_mat[i, :] = current_weights

    eq_series = pd.Series(equity_vals, index=eval_dates, dtype=float)
    ret_series = pd.Series(ret_vals, index=eval_dates, dtype=float)
    weights_df = pd.DataFrame(weights_mat, index=eval_dates, columns=columns)
    metrics = calculate_metrics(
        returns=ret_series,
        equity_curve=eq_series,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
        initial_capital=initial_capital,
    )
    return BenchmarkSeries(
        name=name,
        label=label,
        ticker=None,
        returns=ret_series,
        equity_curve=eq_series,
        metrics=metrics,
        weights=weights_df,
    )


def load_ticker_benchmark(
    price_repo: PriceRepository,
    ticker: str,
    start_date: date,
    end_date: date | None,
    eval_dates: pd.DatetimeIndex,
    initial_capital: float,
    name: str = "niftybees",
    label: str = "NIFTY 50 TRI Proxy (NIFTYBEES)",
    risk_free_rate: float = 0.065,
    annualization_factor: int = 252,
) -> BenchmarkSeries | None:
    """Fetch and align an external market benchmark ticker through PriceRepository."""
    if not ticker or len(eval_dates) == 0:
        return None

    fetch_start = start_date - timedelta(days=10)
    try:
        data = price_repo.get_prices(
            symbols=[ticker],
            start_date=fetch_start,
            end_date=end_date,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Benchmark fetch failed for %s: %s", ticker, exc)
        return None

    df = data.get(ticker)
    if df is None or df.empty or "adj_close" not in df.columns:
        return None

    series = pd.to_numeric(df["adj_close"], errors="coerce").dropna().sort_index()
    series = series[~series.index.duplicated(keep="last")]
    if len(series) < 2:
        return None

    # Align strictly to strategy eval_dates (forward-fill minor holiday mismatches up to 5 days)
    union_idx = series.index.union(eval_dates).sort_values()
    aligned_prices = series.reindex(union_idx).ffill(limit=5).reindex(eval_dates)
    if aligned_prices.dropna().shape[0] < 2:
        return None

    # If the very first eval date precedes the first benchmark print, backfill only the start anchor
    if pd.isna(aligned_prices.iloc[0]):
        first_valid_pos = int(np.flatnonzero(aligned_prices.notna().to_numpy())[0])
        if first_valid_pos <= 5:
            aligned_prices.iloc[:first_valid_pos] = aligned_prices.iloc[first_valid_pos]

    missing_days = int(aligned_prices.isna().sum())
    bm_warnings: tuple[str, ...] = ()
    if missing_days > 0:
        msg = (
            f"Benchmark '{ticker}' is missing {missing_days} of {len(eval_dates)} "
            "evaluation day(s) after 5-day holiday fill; missing returns were filled as 0.0%."
        )
        logger.warning(msg)
        bm_warnings = (msg,)

    returns = aligned_prices.pct_change(fill_method=None).fillna(0.0)
    equity_curve = (1.0 + returns).cumprod() * float(initial_capital)

    metrics = calculate_metrics(
        returns=returns,
        equity_curve=equity_curve,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
        initial_capital=initial_capital,
    )
    return BenchmarkSeries(
        name=name,
        label=label,
        ticker=ticker,
        returns=returns,
        equity_curve=equity_curve,
        metrics=metrics,
        weights=None,
        missing_days=missing_days,
        warnings=bm_warnings,
    )
