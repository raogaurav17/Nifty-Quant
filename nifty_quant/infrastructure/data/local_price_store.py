"""Local price storage manager for per-symbol historical market data."""

from __future__ import annotations

from datetime import date
import importlib.util
import logging
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd

from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes

logger = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")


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
        candidate = (self.prices_dir / f"{safe_symbol}.{extension}").resolve()
        base_resolved = self.prices_dir.resolve()
        if not candidate.is_relative_to(base_resolved):
            raise ValueError(f"Path traversal detected for symbol: {symbol!r}")
        return candidate

    def read(
        self,
        symbol: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Read historical price data for symbol filtered to [start_date, end_date]."""
        file_path = self._get_file_path(symbol)
        if not file_path.exists():
            # Also check if opposite format exists (e.g. legacy csv or parquet)
            alt_ext = "csv" if file_path.suffix == ".parquet" else "parquet"
            alt_path = file_path.with_suffix(f".{alt_ext}")
            if alt_path.exists():
                file_path = alt_path
            else:
                return pd.DataFrame()

        try:
            if file_path.suffix == ".parquet":
                df = pd.read_parquet(file_path)
            else:
                df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        except Exception as exc:
            logger.warning("Failed to read cached price file %s: %s", file_path, exc)
            return pd.DataFrame()

        if df.empty:
            return df

        df.index = self._normalize_index(df)

        df = df.sort_index()
        df = remove_isolated_price_spikes(df, symbol)

        if start_date is not None:
            df = df[df.index.date >= start_date]
        if end_date is not None:
            df = df[df.index.date <= end_date]

        return df

    def upsert(self, symbol: str, new_df: pd.DataFrame, replace: bool = False) -> None:
        """Merge new price data into the existing symbol file, deduplicating by date.

        Args:
            symbol: Ticker symbol.
            new_df: DataFrame of newly fetched price rows.
            replace: If True, overwrite the existing cached series completely
                (used when retroactive corporate-action adjustments invalidate
                previously cached adjusted closes).
        """
        if new_df.empty:
            return

        clean_new = new_df.copy()
        clean_new.index = self._normalize_index(clean_new)
        clean_new = remove_isolated_price_spikes(clean_new, symbol)
        if clean_new.empty:
            return

        if replace:
            combined = clean_new
        else:
            existing_df = self.read(symbol)
            if not existing_df.empty:
                combined = pd.concat([existing_df, clean_new])
            else:
                combined = clean_new

        # Deduplicate on index (keeping newest) and sort
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()

        file_path = self._get_file_path(symbol)
        temp_file = file_path.with_suffix(f".tmp{file_path.suffix}")

        try:
            if file_path.suffix == ".parquet":
                combined.to_parquet(temp_file)
            else:
                combined.to_csv(temp_file)
            temp_file.replace(file_path)
        except Exception as exc:
            if temp_file.exists():
                temp_file.unlink()
            raise RuntimeError(f"Failed writing price data for {symbol} to {file_path}: {exc}") from exc
