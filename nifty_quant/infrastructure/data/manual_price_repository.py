"""Local manual-price overlay for symbols the upstream provider no longer serves.

Some historical index constituents (e.g. HDFC.NS, merged into HDFCBANK.NS on
2023-07-13) have had their entire price history purged from Yahoo Finance.
Users can drop a CSV per symbol into ``data/manual_prices/<SYMBOL>.csv`` and it
will be served in place of the upstream provider and cache.

CSV format: a date column first (``Date``), then ``adj_close`` or ``Adj Close``
or ``Close``; ``Open``/``High``/``Low``/``Volume`` are optional.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import date
import logging
import os
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import pandas as pd

from nifty_quant.infrastructure.data.cached_price_repository import CachedPriceRepository
from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes
from nifty_quant.infrastructure.data.yahoo_price_repository import YahooPriceRepository
from nifty_quant.interfaces.price_repository import PriceRepository

logger = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")

DEFAULT_MANUAL_PRICES_DIR = "data/manual_prices"

_COLUMN_MAP = {
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
}

_MANUAL_CACHE_LOCK = threading.Lock()
_MANUAL_CACHE: OrderedDict[Path, tuple[int, int, pd.DataFrame]] = OrderedDict()
_MAX_MANUAL_CACHE_ENTRIES = 128


def clear_manual_price_cache() -> None:
    """Clear the process-wide in-memory cache for manual CSV files."""
    with _MANUAL_CACHE_LOCK:
        _MANUAL_CACHE.clear()


class ManualPriceRepository(PriceRepository):
    """Serve symbols from local CSV files when present; delegate everything else upstream."""

    def __init__(self, upstream: PriceRepository, manual_dir: Path | str = DEFAULT_MANUAL_PRICES_DIR) -> None:
        self.upstream = upstream
        path = Path(manual_dir)
        if not path.is_absolute():
            cwd_path = Path.cwd() / path
            if not cwd_path.exists():
                repo_path = Path(__file__).resolve().parents[3] / path
                if repo_path.exists():
                    path = repo_path
        self.manual_dir = path

    def _file_for(self, symbol: str) -> tuple[Path, os.stat_result] | None:
        if not symbol or not isinstance(symbol, str):
            return None
        if not self.manual_dir.is_dir():
            return None
        safe = Path(symbol.replace("/", "_").replace("\\", "_")).name
        if not safe or safe in (".", "..") or ".." in safe:
            logger.warning("Rejected invalid symbol for manual price lookup: %r", symbol)
            return None
        base_resolved = self.manual_dir.resolve()
        candidate = (base_resolved / f"{safe}.csv").resolve()
        if not candidate.is_relative_to(base_resolved):
            logger.warning("Rejected manual price path escaping %s for symbol %r", base_resolved, symbol)
            return None
        try:
            st = candidate.stat()
        except OSError:
            return None
        if not candidate.is_file():
            return None
        return candidate, st

    @staticmethod
    def _load_csv(path: Path, symbol: str) -> pd.DataFrame:
        try:
            raw = pd.read_csv(path, index_col=0)
        except Exception as exc:
            logger.warning("Failed to read manual price file %s: %s", path, exc)
            return pd.DataFrame()

        if raw.empty:
            return pd.DataFrame()

        keep_src_cols: list[str] = []
        rename_map: dict[str, str] = {}
        seen_targets: set[str] = set()
        for col in raw.columns:
            target = _COLUMN_MAP.get(str(col).strip().lower())
            if target is not None and target not in seen_targets:
                keep_src_cols.append(col)
                rename_map[col] = target
                seen_targets.add(target)

        if not keep_src_cols:
            logger.warning("Manual price file %s has no recognized OHLCV columns; ignoring.", path)
            return pd.DataFrame()

        df = raw[keep_src_cols].rename(columns=rename_map)
        if "adj_close" not in df.columns:
            if "close" not in df.columns:
                logger.warning("Manual price file %s has no adj_close/Close column; ignoring.", path)
                return pd.DataFrame()
            df["adj_close"] = df["close"]
        if "volume" not in df.columns:
            df["volume"] = 0.0

        df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["adj_close"])
        if df.empty:
            return pd.DataFrame()

        try:
            idx = pd.to_datetime(df.index)
        except ValueError as exc:
            if "timezone" not in str(exc).lower():
                logger.warning("Manual price file %s has invalid dates (%s); ignoring.", path, exc)
                return pd.DataFrame()
            try:
                idx = pd.to_datetime(df.index, utc=True)
            except (ValueError, TypeError) as utc_exc:
                logger.warning("Manual price file %s has invalid dates (%s); ignoring.", path, utc_exc)
                return pd.DataFrame()
        except TypeError as exc:
            logger.warning("Manual price file %s has invalid dates (%s); ignoring.", path, exc)
            return pd.DataFrame()

        if idx.tz is not None:
            idx = idx.tz_convert(_IST).tz_localize(None)
        df.index = idx.normalize()
        if not df.index.is_unique:
            df = df[~df.index.duplicated(keep="last")]
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()
        return remove_isolated_price_spikes(df, symbol)

    @classmethod
    def _load_cached(cls, path: Path, stat: os.stat_result, symbol: str) -> pd.DataFrame:
        with _MANUAL_CACHE_LOCK:
            entry = _MANUAL_CACHE.get(path)
            if entry is not None and entry[0] == stat.st_mtime_ns and entry[1] == stat.st_size:
                _MANUAL_CACHE.move_to_end(path)
                return entry[2]

        df = cls._load_csv(path, symbol)
        with _MANUAL_CACHE_LOCK:
            _MANUAL_CACHE[path] = (stat.st_mtime_ns, stat.st_size, df)
            _MANUAL_CACHE.move_to_end(path)
            while len(_MANUAL_CACHE) > _MAX_MANUAL_CACHE_ENTRIES:
                _MANUAL_CACHE.popitem(last=False)
        return df

    def get_prices(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date | None = None,
    ) -> dict[str, pd.DataFrame]:
        results: dict[str, pd.DataFrame] = {}
        upstream_symbols: list[str] = []
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date) if end_date is not None else None

        for symbol in dict.fromkeys(symbols):
            found = self._file_for(symbol)
            if found is None:
                upstream_symbols.append(symbol)
                continue
            path, stat = found
            df = self._load_cached(path, stat, symbol)
            if df.empty:
                continue
            sliced = df.loc[start_ts:end_ts].copy()
            if not sliced.empty:
                results[symbol] = sliced

        if upstream_symbols:
            results.update(self.upstream.get_prices(upstream_symbols, start_date, end_date))
        return results


def build_upstream_price_repository(
    symbol_aliases: dict[str, str] | None = None,
    unavailable_symbols: dict[str, str] | None = None,
) -> PriceRepository:
    """Build the upstream Yahoo repository aware of aliases and known-purged symbols."""
    return YahooPriceRepository(
        symbol_aliases=symbol_aliases or None,
        unavailable_symbols=unavailable_symbols,
    )


def build_price_repository(
    symbol_aliases: dict[str, str] | None = None,
    unavailable_symbols: dict[str, str] | None = None,
    use_cache: bool = True,
    cache_dir: Path | str = "data/cache",
    force_refresh: bool = False,
    manual_dir: Path | str = DEFAULT_MANUAL_PRICES_DIR,
) -> PriceRepository:
    """Build the full repository stack: ManualPriceRepository -> [CachedPriceRepository ->] YahooPriceRepository."""
    repo = build_upstream_price_repository(
        symbol_aliases=symbol_aliases,
        unavailable_symbols=unavailable_symbols,
    )
    if use_cache:
        resolved_dir = str(cache_dir)
        if os.environ.get("VERCEL") and not Path(resolved_dir).is_absolute():
            resolved_dir = "/tmp/cache_data"
        repo = CachedPriceRepository(
            upstream=repo,
            cache_dir=resolved_dir,
            force_refresh=force_refresh,
            unavailable_symbols=unavailable_symbols,
        )
    return ManualPriceRepository(upstream=repo, manual_dir=manual_dir)
