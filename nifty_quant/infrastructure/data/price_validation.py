"""Validation helpers for historical price data."""

from __future__ import annotations

from datetime import date
import logging

import pandas as pd

logger = logging.getLogger(__name__)

_REVERSAL_RATIO = 3.0
_NO_VOLUME_REVERSAL_RATIO = 10.0


def remove_isolated_price_spikes(
    prices: pd.DataFrame,
    symbol: str,
) -> pd.DataFrame:
    """Remove one-day price spikes that immediately revert.

    A genuine split or bonus should be reflected consistently in an adjusted
    price series. An isolated spike followed by a return to the prior level is
    therefore treated as a bad source-data row. Zero-volume rows are included
    when volume data is available; when volume is unavailable or all-zero, only
    extreme reversals (>= 10x) are dropped so genuine 3x moves are preserved.
    """
    if prices.empty or "adj_close" not in prices.columns:
        return prices

    clean = prices.sort_index().copy()
    close = pd.to_numeric(clean["adj_close"], errors="coerce")
    previous = close.shift(1)
    following = close.shift(-1)
    valid_prices = close.gt(0) & previous.gt(0) & following.gt(0)

    spike_ratio = close / previous
    reversal_ratio = following / close

    volume_available = False
    volume: pd.Series | None = None
    if "volume" in clean.columns:
        volume = pd.to_numeric(clean["volume"], errors="coerce")
        volume_available = bool(volume.fillna(0).gt(0).any())

    threshold = _REVERSAL_RATIO if volume_available else _NO_VOLUME_REVERSAL_RATIO
    reverse_from_high = (
        spike_ratio.ge(threshold)
        & reversal_ratio.le(1.0 / threshold)
    )
    reverse_from_low = (
        spike_ratio.le(1.0 / threshold)
        & reversal_ratio.ge(threshold)
    )
    suspicious = valid_prices & (reverse_from_high | reverse_from_low)

    if volume_available and volume is not None:
        suspicious &= volume.le(0).fillna(True)

    invalid_dates = clean.index[suspicious]
    if len(invalid_dates):
        logger.warning(
            "Ignoring %d isolated price spike(s) for %s: %s",
            len(invalid_dates),
            symbol,
            ", ".join(str(timestamp.date()) for timestamp in invalid_dates),
        )
        clean = clean.drop(index=invalid_dates)

    return clean


def detect_large_step_breaks(
    prices: pd.DataFrame,
    symbol: str,
    threshold: float = 0.35,
) -> list[date]:
    """Detect large single-day step breaks (e.g. unadjusted demergers) without deleting bars."""
    if prices.empty or "adj_close" not in prices.columns:
        return []

    ordered = prices.sort_index()
    close = pd.to_numeric(ordered["adj_close"], errors="coerce")
    previous = close.shift(1)
    valid = close.gt(0) & previous.gt(0)
    pct_change = (close / previous) - 1.0
    is_break = valid & pct_change.abs().ge(threshold)

    break_dates: list[date] = []
    for idx, change in zip(ordered.index[is_break], pct_change[is_break]):
        step_date = idx.date() if hasattr(idx, "date") else pd.Timestamp(idx).date()
        break_dates.append(step_date)
        logger.warning(
            "Large step break detected for %s on %s: %.2f%% (possible unadjusted corporate action).",
            symbol,
            step_date,
            float(change) * 100.0,
        )

    return break_dates
