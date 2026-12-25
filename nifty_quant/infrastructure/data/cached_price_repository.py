"""Cached price repository wrapping upstream data provider with interval tracking."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nifty_quant.infrastructure.data.date_intervals import DateInterval, IntervalRegistry
from nifty_quant.infrastructure.data.local_price_store import LocalPriceStore
from nifty_quant.interfaces.price_repository import PriceRepository

logger = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")


def _normalize_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Normalize a DataFrame index to naive midnight dates in Asia/Kolkata."""
    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(_IST).tz_localize(None)
    return idx.normalize()


class CachedPriceRepository(PriceRepository):
    """Price repository with local persistence, interval math, and corporate-action stitch checks."""

    verify_adjustments: bool = True
    adjustment_tolerance: float = 1e-3

    def __init__(
        self,
        upstream: PriceRepository,
        cache_dir: Path | str = "data/cache",
        force_refresh: bool = False,
        verify_adjustments: bool = True,
        adjustment_tolerance: float = 1e-3,
    ) -> None:
        self.upstream = upstream
        self.cache_dir = Path(cache_dir)
        self.force_refresh = force_refresh
        self.verify_adjustments = verify_adjustments
        self.adjustment_tolerance = adjustment_tolerance

        self.registry = IntervalRegistry(self.cache_dir / "intervals.json")
        self.store = LocalPriceStore(self.cache_dir)

    def _expand_gap_with_anchor(
        self,
        gap: DateInterval,
        existing_df: pd.DataFrame,
    ) -> DateInterval:
        """Include the nearest cached date in the fetch window to verify adjusted-price continuity."""
        if not self.verify_adjustments or existing_df.empty:
            return gap

        existing_dates = existing_df.index.date
        earliest_cached = existing_dates[0]
        latest_cached = existing_dates[-1]

        fetch_start = gap.start
        fetch_end = gap.end

        if gap.end < earliest_cached:
            # Gap is strictly before cached data: include earliest cached date as stitch anchor
            fetch_end = earliest_cached
        elif gap.start > latest_cached:
            # Gap is strictly after cached data: include latest cached date as stitch anchor
            fetch_start = latest_cached
        else:
            # Interior gap between cached chunks: anchor on nearest preceding/following dates
            before = existing_dates[existing_dates < gap.start]
            after = existing_dates[existing_dates > gap.end]
            if len(before) > 0:
                fetch_start = before[-1]
            elif len(after) > 0:
                fetch_end = after[0]

        return DateInterval(fetch_start, fetch_end)

    def _has_adjustment_mismatch(
        self,
        existing_df: pd.DataFrame,
        new_df: pd.DataFrame,
    ) -> bool:
        """Detect retroactive split/dividend restatements on overlapping dates."""
        if (
            existing_df.empty
            or new_df.empty
            or "adj_close" not in existing_df.columns
            or "adj_close" not in new_df.columns
        ):
            return False

        existing_clean = existing_df.copy()
        existing_clean.index = _normalize_index(existing_clean)
        existing_clean = existing_clean[~existing_clean.index.duplicated(keep="last")]

        new_clean = new_df.copy()
        new_clean.index = _normalize_index(new_clean)
        new_clean = new_clean[~new_clean.index.duplicated(keep="last")]

        overlap = existing_clean.index.intersection(new_clean.index)
        if overlap.empty:
            return False

        old_vals = pd.to_numeric(existing_clean.loc[overlap, "adj_close"], errors="coerce")
        new_vals = pd.to_numeric(new_clean.loc[overlap, "adj_close"], errors="coerce")
        valid = old_vals.gt(0) & new_vals.gt(0)
        if not valid.any():
            return False

        rel_diff = (new_vals[valid] / old_vals[valid] - 1.0).abs()
        return bool(np.isfinite(rel_diff).any() and rel_diff.max() > self.adjustment_tolerance)

    @staticmethod
    def _cacheable_interval(gap: DateInterval, today: date) -> DateInterval | None:
        """Clip interval so the current (potentially incomplete) trading day is not frozen in cache."""
        yesterday = today - timedelta(days=1)
        if gap.start > yesterday:
            return None
        return DateInterval(gap.start, min(gap.end, yesterday))

    def _recorded_interval(
        self,
        orig_gap: DateInterval,
        new_df: pd.DataFrame,
        today: date,
    ) -> DateInterval | None:
        """Determine the date interval to record as cached based on received bars."""
        cacheable = self._cacheable_interval(orig_gap, today)
        if cacheable is None or new_df.empty:
            return None

        bar_max = _normalize_index(new_df).max().date()
        end = cacheable.end
        if orig_gap.end >= today - timedelta(days=5):
            end = min(cacheable.end, bar_max)
        elif (cacheable.end - bar_max) > timedelta(days=7):
            end = bar_max

        if cacheable.start > end:
            return None
        return DateInterval(cacheable.start, end)

    def get_prices(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch historical prices for symbols, downloading only missing date intervals.

        Args:
            symbols: List of ticker symbols to query.
            start_date: Starting date for price history (inclusive).
            end_date: Optional ending date for price history (inclusive; defaults to today).

        Returns:
            Dictionary mapping symbol string to DataFrame containing OHLCV / 'adj_close' & 'volume'.
        """
        if not symbols:
            return {}

        today = date.today()
        effective_end = end_date if end_date is not None else today
        target_interval = DateInterval(start_date, effective_end)

        # Cache existing per-symbol DataFrames so stitch verification avoids redundant disk reads
        existing_by_symbol: dict[str, pd.DataFrame] = {}

        # 1. Identify missing gaps for each symbol
        # Group symbols by fetch interval to optimize batch fetching
        fetch_to_symbols: dict[DateInterval, list[tuple[str, DateInterval]]] = defaultdict(list)

        for symbol in symbols:
            if self.force_refresh:
                missing_gaps = [target_interval]
            else:
                missing_gaps = self.registry.get_missing_gaps(symbol, target_interval)

            if not missing_gaps:
                continue

            existing_df = pd.DataFrame() if self.force_refresh else self.store.read(symbol)
            existing_by_symbol[symbol] = existing_df

            for gap in missing_gaps:
                fetch_interval = self._expand_gap_with_anchor(gap, existing_df)
                fetch_to_symbols[fetch_interval].append((symbol, gap))

        # 2. Fetch missing gaps from upstream in batches
        registry_modified = False
        symbols_needing_full_refresh: dict[str, DateInterval] = {}

        for fetch_iv, sym_gap_pairs in fetch_to_symbols.items():
            gap_symbols = list(dict.fromkeys(sym for sym, _ in sym_gap_pairs))
            logger.info(
                "Cache miss for %d symbol(s) in range [%s to %s]. Fetching from upstream...",
                len(gap_symbols),
                fetch_iv.start,
                fetch_iv.end,
            )
            try:
                fetched_data = self.upstream.get_prices(
                    symbols=gap_symbols,
                    start_date=fetch_iv.start,
                    end_date=fetch_iv.end,
                )
            except Exception as exc:
                logger.error(
                    "Upstream fetch failed for symbols %s in range [%s, %s]: %s",
                    gap_symbols,
                    fetch_iv.start,
                    fetch_iv.end,
                    exc,
                )
                fetched_data = {}

            for symbol, orig_gap in sym_gap_pairs:
                if symbol in symbols_needing_full_refresh:
                    continue
                if symbol not in fetched_data or fetched_data[symbol].empty:
                    if self.force_refresh:
                        logger.warning(
                            "Force refresh returned empty data for %s in range [%s, %s].",
                            symbol,
                            fetch_iv.start,
                            fetch_iv.end,
                        )
                    continue

                new_df = fetched_data[symbol]
                existing_df = existing_by_symbol.get(symbol, pd.DataFrame())

                if not self.force_refresh and self._has_adjustment_mismatch(existing_df, new_df):
                    # Retroactive corporate-action restatement detected: refresh full cached span
                    covered = self.registry.get_intervals(symbol)
                    all_starts = [target_interval.start, *(iv.start for iv in covered)]
                    all_ends = [target_interval.end, *(iv.end for iv in covered)]
                    if not existing_df.empty:
                        all_starts.append(existing_df.index[0].date())
                        all_ends.append(existing_df.index[-1].date())
                    full_span = DateInterval(min(all_starts), max(all_ends))
                    logger.warning(
                        "Adjusted-price restatement detected for %s at cache stitch boundary; "
                        "refreshing full span [%s, %s].",
                        symbol,
                        full_span.start,
                        full_span.end,
                    )
                    symbols_needing_full_refresh[symbol] = full_span
                    continue

                self.store.upsert(symbol, new_df, replace=self.force_refresh)
                existing_by_symbol[symbol] = self.store.read(symbol)
                cacheable = self._recorded_interval(orig_gap, new_df, today)
                if cacheable is not None:
                    if self.force_refresh:
                        self.registry.replace_intervals(symbol, [cacheable])
                    else:
                        self.registry.add_interval(symbol, cacheable)
                    registry_modified = True

        # 2b. Perform clean full-history replacement for any corporate-action-restated symbols
        if symbols_needing_full_refresh:
            span_to_symbols: dict[DateInterval, list[str]] = defaultdict(list)
            for sym, span in symbols_needing_full_refresh.items():
                span_to_symbols[span].append(sym)

            for full_span, refresh_syms in span_to_symbols.items():
                try:
                    refreshed = self.upstream.get_prices(
                        symbols=refresh_syms,
                        start_date=full_span.start,
                        end_date=full_span.end,
                    )
                except Exception as exc:
                    logger.error(
                        "Full refresh failed for restated symbols %s in [%s, %s]: %s",
                        refresh_syms,
                        full_span.start,
                        full_span.end,
                        exc,
                    )
                    refreshed = {}

                for sym in refresh_syms:
                    if sym in refreshed and not refreshed[sym].empty:
                        self.store.upsert(sym, refreshed[sym], replace=True)
                        cacheable = self._recorded_interval(full_span, refreshed[sym], today)
                        if cacheable is not None:
                            self.registry.replace_intervals(sym, [cacheable])
                        else:
                            self.registry.clear_symbol(sym)
                        registry_modified = True
                    else:
                        logger.warning(
                            "Full refresh returned empty data for restated symbol %s in range [%s, %s]; "
                            "retaining existing cached data.",
                            sym,
                            full_span.start,
                            full_span.end,
                        )

        if registry_modified:
            self.registry.save()

        # 3. Read complete requested range [start_date, effective_end] from local store
        results: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            df = self.store.read(symbol, start_date=start_date, end_date=effective_end)
            if not df.empty:
                results[symbol] = df
            else:
                logger.debug("No local data found for symbol %s in requested range.", symbol)

        return results
