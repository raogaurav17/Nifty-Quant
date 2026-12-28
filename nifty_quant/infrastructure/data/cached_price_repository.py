"""Cached price repository wrapping upstream data provider with interval tracking."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
import json
import logging
import os
from pathlib import Path
import threading
import time
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nifty_quant.infrastructure.data.date_intervals import (
    DateInterval,
    IntervalRegistry,
    date_in_intervals,
)
from nifty_quant.infrastructure.data.local_price_store import LocalPriceStore
from nifty_quant.interfaces.price_repository import PriceRepository

logger = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")

_TAIL_WINDOW_DAYS = 7
_MAX_TAIL_GAP_DAYS = 14

_CACHE_DIR_LOCKS_GUARD = threading.Lock()
_CACHE_DIR_LOCKS: dict[Path, threading.RLock] = {}


def _get_cache_lock(cache_dir: Path) -> threading.RLock:
    """Return a re-entrant lock scoped to the resolved cache directory."""
    resolved = cache_dir.resolve()
    with _CACHE_DIR_LOCKS_GUARD:
        lock = _CACHE_DIR_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _CACHE_DIR_LOCKS[resolved] = lock
        return lock


def _normalize_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Normalize a DataFrame index to naive midnight dates in Asia/Kolkata."""
    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(_IST).tz_localize(None)
    return idx.normalize()


def _is_tail_gap(gap: DateInterval, today: date) -> bool:
    """Return True if gap is a short recent tail eligible for short-TTL memoization."""
    return (
        gap.end >= today - timedelta(days=_TAIL_WINDOW_DAYS)
        and (gap.end - gap.start) <= timedelta(days=_MAX_TAIL_GAP_DAYS)
    )


class CachedPriceRepository(PriceRepository):
    """Price repository with local persistence, interval math, and corporate-action stitch checks."""

    verify_adjustments: bool = True
    adjustment_tolerance: float = 1e-3
    tail_recheck_seconds: float = 900.0

    def __init__(
        self,
        upstream: PriceRepository,
        cache_dir: Path | str = "data/cache",
        force_refresh: bool = False,
        verify_adjustments: bool = True,
        adjustment_tolerance: float = 1e-3,
        tail_recheck_seconds: float = 900.0,
        unavailable_symbols: dict[str, str] | set[str] | None = None,
    ) -> None:
        self.upstream = upstream
        self.cache_dir = Path(cache_dir)
        self.force_refresh = force_refresh
        self.verify_adjustments = verify_adjustments
        self.adjustment_tolerance = adjustment_tolerance
        self.tail_recheck_seconds = tail_recheck_seconds
        if unavailable_symbols is None:
            upstream_unavailable = getattr(upstream, "unavailable_symbols", None)
            self.unavailable_symbols: set[str] = set(upstream_unavailable or ())
        else:
            self.unavailable_symbols = set(unavailable_symbols)

        self.registry = IntervalRegistry(self.cache_dir / "intervals.json")
        self.store = LocalPriceStore(self.cache_dir)
        self._tail_checks_file = self.cache_dir / "tail_checks.json"
        self._tail_checks: dict[str, dict[str, object]] = self._load_tail_checks()

    # --- Recent tail-check memo -------------------------------------------------
    # Tail gaps (today, or trailing holidays/weekends with no new bars) can never be
    # recorded as permanently cached. Without a memo, every request re-downloads them
    # for the whole universe. We remember recent successful upstream checks for a
    # short TTL so back-to-back requests are served purely from disk/memory.

    def _get_tail_checks_file(self) -> Path:
        return getattr(self, "_tail_checks_file", self.cache_dir / "tail_checks.json")

    def _load_tail_checks(self) -> dict[str, dict[str, object]]:
        tail_file = self._get_tail_checks_file()
        try:
            with open(tail_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_tail_checks(self, data: dict[str, dict[str, object]] | None = None) -> None:
        payload = self._tail_checks if data is None else data
        tail_file = self._get_tail_checks_file()
        tmp: Path | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = tail_file.with_name(
                f".{tail_file.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            tmp.replace(tail_file)
        except OSError as exc:
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            logger.debug("Could not persist tail-check memo: %s", exc)

    def _tail_recently_checked(self, symbol: str, gap: DateInterval, today: date) -> bool:
        if self.tail_recheck_seconds <= 0:
            return False
        tail_checks = getattr(self, "_tail_checks", None)
        if not isinstance(tail_checks, dict):
            return False
        entry = tail_checks.get(symbol)
        if not isinstance(entry, dict):
            return False
        try:
            checked = DateInterval(
                date.fromisoformat(str(entry["start"])), date.fromisoformat(str(entry["end"]))
            )
            checked_on = date.fromisoformat(str(entry["day"]))
            age = time.time() - float(entry["at"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            return False
        return (
            checked_on == today
            and 0 <= age < self.tail_recheck_seconds
            and checked.start <= gap.start
            and checked.end >= gap.end
        )

    def _commit_metadata(
        self,
        today: date,
        pending_registry_adds: list[tuple[str, DateInterval]],
        pending_registry_replaces: dict[str, list[DateInterval]],
        pending_registry_clears: set[str],
        pending_tail_sets: dict[str, DateInterval],
        pending_tail_deletes: set[str],
    ) -> None:
        """Merge and persist registry and tail-check updates atomically under the cache lock."""
        registry_dirty = bool(
            pending_registry_adds or pending_registry_replaces or pending_registry_clears
        )
        tail_dirty = bool(pending_tail_sets or pending_tail_deletes)
        if not registry_dirty and not tail_dirty:
            return

        with _get_cache_lock(self.cache_dir):
            if registry_dirty:
                if self.registry.registry_file and self.registry.registry_file.exists():
                    self.registry.load()
                for sym, iv in pending_registry_adds:
                    self.registry.add_interval(sym, iv)
                for sym in pending_registry_clears:
                    self.registry.clear_symbol(sym)
                for sym, ivs in pending_registry_replaces.items():
                    self.registry.replace_intervals(sym, ivs)
                self.registry.save()

            if tail_dirty:
                disk_checks = self._load_tail_checks()
                today_iso = today.isoformat()
                pruned: dict[str, dict[str, object]] = {
                    sym: entry
                    for sym, entry in disk_checks.items()
                    if isinstance(entry, dict) and entry.get("day") == today_iso
                }
                for sym in pending_tail_deletes:
                    pruned.pop(sym, None)
                now = time.time()
                for sym, iv in pending_tail_sets.items():
                    pruned[sym] = {
                        "start": iv.start.isoformat(),
                        "end": iv.end.isoformat(),
                        "day": today_iso,
                        "at": now,
                    }
                self._tail_checks = pruned
                self._save_tail_checks(pruned)

    def _expand_gap_with_anchor(
        self,
        gap: DateInterval,
        existing_df: pd.DataFrame,
        covered_intervals: list[DateInterval] | None = None,
        today: date | None = None,
    ) -> DateInterval:
        """Include the nearest confirmed cached date in the fetch window for stitch checks."""
        if not self.verify_adjustments or existing_df.empty:
            return gap

        raw_dates = existing_df.index.date
        if covered_intervals is not None:
            confirmed = [
                d
                for d in raw_dates
                if date_in_intervals(d, covered_intervals) and (today is None or d < today)
            ]
            if not confirmed:
                return gap
            existing_dates = confirmed
        else:
            existing_dates = raw_dates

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
            before = [d for d in existing_dates if d < gap.start]
            after = [d for d in existing_dates if d > gap.end]
            if before:
                fetch_start = before[-1]
            elif after:
                fetch_end = after[0]

        return DateInterval(fetch_start, fetch_end)

    def _has_adjustment_mismatch(
        self,
        existing_df: pd.DataFrame,
        new_df: pd.DataFrame,
        covered_intervals: list[DateInterval] | None = None,
        today: date | None = None,
    ) -> bool:
        """Detect retroactive split/dividend restatements on confirmed overlapping dates."""
        if (
            existing_df.empty
            or new_df.empty
            or "adj_close" not in existing_df.columns
            or "adj_close" not in new_df.columns
        ):
            return False

        existing_clean = existing_df.copy()
        existing_clean.index = _normalize_index(existing_clean)
        if not existing_clean.index.is_unique:
            existing_clean = existing_clean[~existing_clean.index.duplicated(keep="last")]

        new_clean = new_df.copy()
        new_clean.index = _normalize_index(new_clean)
        if not new_clean.index.is_unique:
            new_clean = new_clean[~new_clean.index.duplicated(keep="last")]

        overlap = existing_clean.index.intersection(new_clean.index)
        if covered_intervals is not None and not overlap.empty:
            keep = [
                date_in_intervals(ts.date(), covered_intervals)
                and (today is None or ts.date() < today)
                for ts in overlap
            ]
            overlap = overlap[keep]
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

        unavailable = getattr(self, "unavailable_symbols", set())
        active_symbols = [s for s in dict.fromkeys(symbols) if s not in unavailable]
        if not active_symbols:
            return {}

        today = date.today()
        effective_end = end_date if end_date is not None else today
        target_interval = DateInterval(start_date, effective_end)

        # Cache existing per-symbol DataFrames & confirmed intervals to avoid redundant disk reads
        existing_by_symbol: dict[str, pd.DataFrame] = {}
        covered_by_symbol: dict[str, list[DateInterval]] = {}

        # 1. Identify missing gaps for each symbol
        # Group symbols by fetch interval to optimize batch fetching
        fetch_to_symbols: dict[DateInterval, list[tuple[str, DateInterval]]] = defaultdict(list)

        for symbol in active_symbols:
            if self.force_refresh:
                missing_gaps = [target_interval]
                covered: list[DateInterval] = []
            else:
                covered = self.registry.get_intervals(symbol)
                missing_gaps = self.registry.get_missing_gaps(symbol, target_interval)
                if missing_gaps:
                    missing_gaps = [
                        gap
                        for gap in missing_gaps
                        if not (
                            _is_tail_gap(gap, today)
                            and self._tail_recently_checked(symbol, gap, today)
                        )
                    ]

            if not missing_gaps:
                continue

            covered_by_symbol[symbol] = covered
            existing_df = pd.DataFrame() if self.force_refresh else self.store.read(symbol)
            existing_by_symbol[symbol] = existing_df

            for gap in missing_gaps:
                fetch_interval = self._expand_gap_with_anchor(
                    gap,
                    existing_df,
                    covered_intervals=covered,
                    today=today,
                )
                fetch_to_symbols[fetch_interval].append((symbol, gap))

        # 2. Fetch missing gaps from upstream in batches
        pending_registry_adds: list[tuple[str, DateInterval]] = []
        pending_registry_replaces: dict[str, list[DateInterval]] = {}
        pending_registry_clears: set[str] = set()
        pending_tail_sets: dict[str, DateInterval] = {}
        pending_tail_deletes: set[str] = set()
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
                fetched_data = None

            if fetched_data is None:
                # Upstream errored: do not memoize, retry on next request
                continue

            # Only memoize empty per-symbol tails when upstream actually answered the batch
            upstream_answered = any(not df.empty for df in fetched_data.values())

            for symbol, orig_gap in sym_gap_pairs:
                if symbol in symbols_needing_full_refresh:
                    continue

                existing_df = existing_by_symbol.get(symbol, pd.DataFrame())
                covered = covered_by_symbol.get(symbol, [])

                if symbol not in fetched_data or fetched_data[symbol].empty:
                    if self.force_refresh:
                        logger.warning(
                            "Force refresh returned empty data for %s in range [%s, %s].",
                            symbol,
                            fetch_iv.start,
                            fetch_iv.end,
                        )
                        pending_tail_deletes.add(symbol)
                    elif (
                        upstream_answered
                        and not existing_df.empty
                        and _is_tail_gap(orig_gap, today)
                        and orig_gap.start > existing_df.index[-1].date()
                    ):
                        pending_tail_sets[symbol] = orig_gap
                    continue

                new_df = fetched_data[symbol]

                if not self.force_refresh and self._has_adjustment_mismatch(
                    existing_df,
                    new_df,
                    covered_intervals=covered,
                    today=today,
                ):
                    # Retroactive corporate-action restatement detected: refresh full cached span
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

                combined = self.store.upsert(
                    symbol,
                    new_df,
                    replace=self.force_refresh,
                    existing_df=existing_df,
                )
                existing_by_symbol[symbol] = combined

                cacheable = self._recorded_interval(orig_gap, new_df, today)
                if cacheable is not None:
                    if self.force_refresh:
                        self.registry.replace_intervals(symbol, [cacheable])
                        pending_registry_replaces[symbol] = [cacheable]
                    else:
                        self.registry.add_interval(symbol, cacheable)
                        pending_registry_adds.append((symbol, cacheable))
                    covered_by_symbol[symbol] = self.registry.get_intervals(symbol)

                rem_start = orig_gap.start if cacheable is None else cacheable.end + timedelta(days=1)
                if rem_start <= orig_gap.end:
                    rem_gap = DateInterval(rem_start, orig_gap.end)
                    if _is_tail_gap(rem_gap, today):
                        pending_tail_sets[symbol] = rem_gap
                else:
                    pending_tail_deletes.add(symbol)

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
                        combined = self.store.upsert(sym, refreshed[sym], replace=True)
                        existing_by_symbol[sym] = combined
                        cacheable = self._recorded_interval(full_span, refreshed[sym], today)
                        if cacheable is not None:
                            self.registry.replace_intervals(sym, [cacheable])
                            pending_registry_replaces[sym] = [cacheable]
                            rem_start = cacheable.end + timedelta(days=1)
                        else:
                            self.registry.clear_symbol(sym)
                            pending_registry_clears.add(sym)
                            rem_start = full_span.start
                        if rem_start <= full_span.end:
                            rem_gap = DateInterval(rem_start, full_span.end)
                            if _is_tail_gap(rem_gap, today):
                                pending_tail_sets[sym] = rem_gap
                        else:
                            pending_tail_deletes.add(sym)
                    else:
                        logger.warning(
                            "Full refresh returned empty data for restated symbol %s in range [%s, %s]; "
                            "retaining existing cached data.",
                            sym,
                            full_span.start,
                            full_span.end,
                        )

        self._commit_metadata(
            today=today,
            pending_registry_adds=pending_registry_adds,
            pending_registry_replaces=pending_registry_replaces,
            pending_registry_clears=pending_registry_clears,
            pending_tail_sets=pending_tail_sets,
            pending_tail_deletes=pending_tail_deletes,
        )

        # 3. Read complete requested range [start_date, effective_end] from local store
        return self.store.read_many(
            active_symbols,
            start_date=start_date,
            end_date=effective_end,
        )
