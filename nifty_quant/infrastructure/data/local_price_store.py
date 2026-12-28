"""Local price storage manager for per-symbol historical market data."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import importlib.util
import logging
import os
from pathlib import Path
import threading
from typing import Literal
import uuid
from zoneinfo import ZoneInfo

import pandas as pd

from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes

logger = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")

_MEMORY_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: OrderedDict[Path, tuple[int, int, pd.DataFrame]] = OrderedDict()
_MAX_MEMORY_CACHE_ENTRIES = 512


def _unique_temp_path(file_path: Path) -> Path:
    """Return a unique temp path in the same directory for atomic replacement."""
    return file_path.with_name(
        f".{file_path.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp{file_path.suffix}"
    )


def clear_memory_cache() -> None:
    """Clear the process-wide in-memory price cache."""
    with _MEMORY_CACHE_LOCK:
        _MEMORY_CACHE.clear()


class LocalPriceStore:
    """Manages persistent, consolidated time-series files per symbol on disk."""

    def __init__(
        self,
        base_dir: Path | str,
        storage_format: Literal["auto", "parquet", "csv"] = "auto",
    ) -> None:
        self.base_dir = Path(base_dir)
        self.prices_dir = self.base_dir / "prices"
        self.prices_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_prices_dir = self.prices_dir.resolve()
        self._storage_format = self._detect_format(storage_format)

    def _detect_format(self, requested: str) -> str:
        if requested in ("parquet", "csv"):
            return requested

        if (
            importlib.util.find_spec("pyarrow") is not None
            or importlib.util.find_spec("fastparquet") is not None
        ):
            return "parquet"
        return "csv"

    @staticmethod
    def _normalize_index(df: pd.DataFrame) -> pd.DatetimeIndex:
        """Normalize a DataFrame index to naive midnight dates in Asia/Kolkata."""
        idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_convert(_IST).tz_localize(None)
        return idx.normalize()

    def _get_file_path(self, symbol: str) -> Path:
        if not symbol or not isinstance(symbol, str):
            raise ValueError("Symbol must be a non-empty string")
        safe_symbol = Path(symbol.replace("/", "_").replace("\\", "_")).name
        if not safe_symbol or safe_symbol in (".", "..") or ".." in safe_symbol:
            raise ValueError(f"Invalid symbol for local storage: {symbol!r}")
        extension = "parquet" if self._storage_format == "parquet" else "csv"
        candidate = (self._resolved_prices_dir / f"{safe_symbol}.{extension}").resolve()
        if not candidate.is_relative_to(self._resolved_prices_dir):
            raise ValueError(f"Path traversal detected for symbol: {symbol!r}")
        return candidate

    def _resolve_existing_path(self, symbol: str) -> tuple[Path, os.stat_result] | None:
        """Return (resolved_path, stat_result) for the primary or alternate-format file."""
        file_path = self._get_file_path(symbol)
        try:
            return file_path, file_path.stat()
        except FileNotFoundError:
            pass

        alt_ext = "csv" if file_path.suffix == ".parquet" else "parquet"
        alt_path = file_path.with_suffix(f".{alt_ext}")
        try:
            return alt_path, alt_path.stat()
        except FileNotFoundError:
            return None

    def _load_from_disk(self, file_path: Path, symbol: str) -> pd.DataFrame:
        """Read, normalize, sort, and spike-filter a price file from disk."""
        try:
            if file_path.suffix == ".parquet":
                df = pd.read_parquet(file_path)
            else:
                df = pd.read_csv(file_path, index_col=0)
                if not df.empty and not isinstance(df.index, pd.DatetimeIndex):
                    try:
                        df.index = pd.to_datetime(df.index, format="%Y-%m-%d")
                    except (ValueError, TypeError):
                        df.index = pd.to_datetime(df.index)
        except Exception as exc:
            logger.warning("Failed to read cached price file %s: %s", file_path, exc)
            return pd.DataFrame()

        if df.empty:
            return df

        df.index = self._normalize_index(df)
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()
        df = remove_isolated_price_spikes(df, symbol)
        return df

    @staticmethod
    def _slice_dates(
        df: pd.DataFrame,
        start_date: date | None,
        end_date: date | None,
    ) -> pd.DataFrame:
        """Slice a monotonically sorted DatetimeIndex frame by inclusive date bounds."""
        if df.empty or (start_date is None and end_date is None):
            return df.copy()
        start_ts = pd.Timestamp(start_date) if start_date is not None else None
        end_ts = pd.Timestamp(end_date) if end_date is not None else None
        return df.loc[start_ts:end_ts].copy()

    def _cache_get(self, file_path: Path, stat: os.stat_result) -> pd.DataFrame | None:
        with _MEMORY_CACHE_LOCK:
            entry = _MEMORY_CACHE.get(file_path)
            if entry is not None and entry[0] == stat.st_mtime_ns and entry[1] == stat.st_size:
                _MEMORY_CACHE.move_to_end(file_path)
                return entry[2]
        return None

    @staticmethod
    def _cache_put(file_path: Path, stat: os.stat_result, df: pd.DataFrame) -> None:
        with _MEMORY_CACHE_LOCK:
            _MEMORY_CACHE[file_path] = (stat.st_mtime_ns, stat.st_size, df)
            _MEMORY_CACHE.move_to_end(file_path)
            while len(_MEMORY_CACHE) > _MAX_MEMORY_CACHE_ENTRIES:
                _MEMORY_CACHE.popitem(last=False)

    @staticmethod
    def _cache_delete(file_path: Path) -> None:
        with _MEMORY_CACHE_LOCK:
            _MEMORY_CACHE.pop(file_path, None)

    def read(
        self,
        symbol: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Read historical price data for symbol filtered to [start_date, end_date]."""
        resolved = self._resolve_existing_path(symbol)
        if resolved is None:
            return pd.DataFrame()
        file_path, stat = resolved

        df = self._cache_get(file_path, stat)
        if df is None:
            df = self._load_from_disk(file_path, symbol)
            if df.empty:
                return df
            self._cache_put(file_path, stat, df)

        return self._slice_dates(df, start_date, end_date)

    def read_many(
        self,
        symbols: list[str],
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Read multiple symbols, serving warm cache hits directly and parallelizing cold disk reads."""
        unique_symbols = list(dict.fromkeys(symbols))
        if not unique_symbols:
            return {}

        results: dict[str, pd.DataFrame] = {}
        cold_items: list[tuple[str, Path, os.stat_result]] = []

        for symbol in unique_symbols:
            resolved = self._resolve_existing_path(symbol)
            if resolved is None:
                continue
            file_path, stat = resolved
            cached = self._cache_get(file_path, stat)
            if cached is not None:
                sliced = self._slice_dates(cached, start_date, end_date)
                if not sliced.empty:
                    results[symbol] = sliced
            else:
                cold_items.append((symbol, file_path, stat))

        if not cold_items:
            return results

        def _load_item(item: tuple[str, Path, os.stat_result]) -> tuple[str, Path, os.stat_result, pd.DataFrame]:
            sym, path, st = item
            return sym, path, st, self._load_from_disk(path, sym)

        if len(unique_symbols) >= 8 and len(cold_items) >= 2:
            with ThreadPoolExecutor(max_workers=min(8, len(cold_items))) as ex:
                loaded = list(ex.map(_load_item, cold_items))
        else:
            loaded = [_load_item(item) for item in cold_items]

        for sym, path, st, df in loaded:
            if df.empty:
                continue
            self._cache_put(path, st, df)
            sliced = self._slice_dates(df, start_date, end_date)
            if not sliced.empty:
                results[sym] = sliced

        return results

    def upsert(
        self,
        symbol: str,
        new_df: pd.DataFrame,
        replace: bool = False,
        existing_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Merge new price data into the existing symbol file, deduplicating by date.

        Args:
            symbol: Ticker symbol.
            new_df: DataFrame of newly fetched price rows.
            replace: If True, overwrite the existing cached series completely
                (used when retroactive corporate-action adjustments invalidate
                previously cached adjusted closes).
            existing_df: Optional pre-loaded existing DataFrame to avoid a redundant read.

        Returns:
            The persisted consolidated DataFrame (or an empty DataFrame if nothing was written).
        """
        if new_df.empty:
            return pd.DataFrame()

        clean_new = new_df.copy()
        clean_new.index = self._normalize_index(clean_new)
        clean_new = remove_isolated_price_spikes(clean_new, symbol)
        if clean_new.empty:
            return pd.DataFrame()

        if replace:
            combined = clean_new
        else:
            base_df = existing_df if existing_df is not None else self.read(symbol)
            if not base_df.empty:
                combined = pd.concat([base_df, clean_new])
            else:
                combined = clean_new

        # Deduplicate on index (keeping newest) and sort
        combined = combined[~combined.index.duplicated(keep="last")]
        if not combined.index.is_monotonic_increasing:
            combined = combined.sort_index()

        file_path = self._get_file_path(symbol)
        temp_file = _unique_temp_path(file_path)

        try:
            if file_path.suffix == ".parquet":
                combined.to_parquet(temp_file)
            else:
                combined.to_csv(temp_file)
            temp_file.replace(file_path)
        except Exception as exc:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except OSError:
                    pass
            raise RuntimeError(f"Failed writing price data for {symbol} to {file_path}: {exc}") from exc

        try:
            self._cache_put(file_path, file_path.stat(), combined.copy())
        except OSError:
            self._cache_delete(file_path)

        return combined
