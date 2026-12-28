"""Validation helpers for historical price data."""

from __future__ import annotations

from datetime import date
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_REVERSAL_RATIO = 3.0
_NO_VOLUME_REVERSAL_RATIO = 10.0
_EXTREME_SCALE_RATIO = 5.0
_MAX_GLITCH_SPAN = 3


def remove_isolated_price_spikes(
    prices: pd.DataFrame,
    symbol: str,
) -> pd.DataFrame:
    """Remove isolated 1-bar or short multi-bar price glitches that immediately revert.

    A genuine split or bonus should be reflected consistently in an adjusted
    price series. An isolated spike (or 1-3 bar extreme >=5x split-scale artifact,
    such as Yahoo Finance ETF split glitches) followed by a full reversion to the
    prior price level is therefore treated as a bad source-data row. Zero-volume
    rows are checked at a 3x threshold when volume data is available; when volume
    is unavailable or all-zero, only extreme reversals (>= 10x) are dropped on
    1-bar checks so genuine 3x moves are preserved.
    """
    if prices.empty or "adj_close" not in prices.columns:
        return prices

    ordered = prices if prices.index.is_monotonic_increasing else prices.sort_index()
    close_col = ordered["adj_close"]
    if pd.api.types.is_numeric_dtype(close_col):
        vals = close_col.to_numpy(dtype=float, copy=False)
    else:
        vals = pd.to_numeric(close_col, errors="coerce").to_numpy(dtype=float)

    # Exact fast-path: every spike/glitch across both passes requires a move >= _REVERSAL_RATIO (3x)
    # between consecutive positive finite bars. Skip pandas work completely when none exists.
    valid_vals = vals[np.isfinite(vals) & (vals > 0.0)]
    if len(valid_vals) < 3:
        return ordered.copy()
    ratios = valid_vals[1:] / valid_vals[:-1]
    if not np.any((ratios >= _REVERSAL_RATIO) | (ratios <= 1.0 / _REVERSAL_RATIO)):
        return ordered.copy()

    clean = ordered.copy()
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

    # Second pass: detect 1-to-3 bar extreme scale-factor glitches that fully revert
    # to within 2x of the last clean pre-glitch anchor, even when non-zero volume exists.
    # When volume is unavailable/all-zero, honor the stricter 10x threshold so genuine 3x-9x moves remain intact.
    extreme_threshold = _EXTREME_SCALE_RATIO if volume_available else _NO_VOLUME_REVERSAL_RATIO
    vals = close.to_numpy(dtype=float)
    susp_arr = suspicious.to_numpy(dtype=bool, copy=True)
    n = len(vals)
    last_clean_anchor: float | None = None
    i = 0
    while i < n:
        cur = vals[i]
        if susp_arr[i] or not (np.isfinite(cur) and cur > 0.0):
            i += 1
            continue

        if (
            last_clean_anchor is not None
            and i < n - 1
            and max(cur / last_clean_anchor, last_clean_anchor / cur) >= extreme_threshold
        ):
            anchor = last_clean_anchor
            is_high = cur > anchor
            glitch_indices: list[int] = [i]
            matched_end: int | None = None
            j = i + 1
            while j < n and len(glitch_indices) <= _MAX_GLITCH_SPAN:
                nxt = vals[j]
                if susp_arr[j] or not (np.isfinite(nxt) and nxt > 0.0):
                    j += 1
                    continue
                if 0.5 <= (nxt / anchor) <= 2.0:
                    matched_end = j
                    break
                extreme_nxt = (
                    (nxt / anchor >= extreme_threshold)
                    if is_high
                    else (anchor / nxt >= extreme_threshold)
                )
                if extreme_nxt and len(glitch_indices) < _MAX_GLITCH_SPAN:
                    glitch_indices.append(j)
                    j += 1
                else:
                    break

            if matched_end is not None:
                susp_arr[glitch_indices] = True
                last_clean_anchor = vals[matched_end]
                i = matched_end + 1
                continue

        last_clean_anchor = cur
        i += 1

    suspicious = pd.Series(susp_arr, index=clean.index, dtype=bool)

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
