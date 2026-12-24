"""Price repository implementation fetching market data from Yahoo Finance."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta
import logging
import time
from typing import Iterator

import pandas as pd
import yfinance as yf

from nifty_quant.interfaces.price_repository import PriceRepository
from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes

logger = logging.getLogger(__name__)


class YahooPriceRepository(PriceRepository):
    """Price repository backed by Yahoo Finance."""

    def get_prices(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch historical price data from Yahoo Finance.

        Args:
            symbols: List of ticker symbols (e.g. ['RELIANCE.NS', 'TCS.NS']).
            start_date: Start date for historical data.
            end_date: Optional end date for historical data.

        Returns:
            Dictionary mapping symbol string to DataFrame with 'adj_close' and 'volume'.
        """
        if not symbols:
            return {}

        raw = self._download_with_retry(symbols=symbols, start_date=start_date, end_date=end_date)
        symbol_to_df = self._extract_symbol_data(raw=raw, symbols=symbols)

        # Retry missing symbols individually
        missing_symbols = [symbol for symbol in symbols if symbol not in symbol_to_df]
        for symbol in missing_symbols:
            single_raw = self._download_with_retry(
                symbols=[symbol],
                start_date=start_date,
                end_date=end_date,
            )
            single_data = self._extract_symbol_data(raw=single_raw, symbols=[symbol])
            if symbol in single_data:
                symbol_to_df[symbol] = single_data[symbol]
            else:
                logger.warning("No Yahoo data returned for symbol %s", symbol)

        return symbol_to_df

    def _download_with_retry(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date | None,
        max_attempts: int = 3,
        retry_delay_seconds: float = 1.0,
    ) -> pd.DataFrame:
        """Download price data with retry logic and error suppression."""
        # Yahoo Finance treats `end` as exclusive, whereas PriceRepository defines
        # `end_date` as inclusive. Advance by 1 calendar day to include `end_date`.
        yf_end = (end_date + timedelta(days=1)).isoformat() if end_date else None

        for attempt in range(1, max_attempts + 1):
            try:
                with self._suppress_yfinance_errors():
                    return yf.download(
                        tickers=symbols,
                        start=start_date.isoformat(),
                        end=yf_end,
                        auto_adjust=False,
                        progress=False,
                        group_by="ticker",
                        threads=False,
                        timeout=10,
                    )
            except Exception as exc:  # pragma: no cover - depends on network behavior
                if attempt == max_attempts:
                    logger.warning(
                        "Yahoo download failed after %s attempts for %s: %s",
                        max_attempts,
                        symbols,
                        exc,
                    )
                    return pd.DataFrame()
                time.sleep(retry_delay_seconds)

        return pd.DataFrame()

    @contextmanager
    def _suppress_yfinance_errors(self) -> Iterator[None]:
        """Context manager to suppress verbose internal Yahoo Finance logging."""
        yfinance_logger = logging.getLogger("yfinance")
        previous_level = yfinance_logger.level
        yfinance_logger.setLevel(logging.CRITICAL)
        try:
            yield
        finally:
            yfinance_logger.setLevel(previous_level)

    @staticmethod
    def _build_symbol_frame(sym_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Build a standardized per-symbol DataFrame preserving OHLCV when present."""
        adj_close_col = "Adj Close" if "Adj Close" in sym_df.columns else "Close"
        if adj_close_col not in sym_df.columns:
            return pd.DataFrame()

        columns: dict[str, pd.Series] = {
            "adj_close": sym_df[adj_close_col],
            "volume": sym_df.get("Volume", pd.Series(0.0, index=sym_df.index)),
        }
        for raw_col, out_col in (
            ("Open", "open"),
            ("High", "high"),
            ("Low", "low"),
            ("Close", "close"),
        ):
            if raw_col in sym_df.columns:
                columns[out_col] = sym_df[raw_col]

        out = pd.DataFrame(columns, index=sym_df.index).dropna(subset=["adj_close"])
        if out.empty:
            return out
        return remove_isolated_price_spikes(out, symbol)

    def _extract_symbol_data(
        self,
        raw: pd.DataFrame,
        symbols: list[str],
    ) -> dict[str, pd.DataFrame]:
        """Parse raw multi-index or single-level Yahoo DataFrame into per-symbol DataFrames."""
        if raw.empty:
            return {}

        symbol_to_df: dict[str, pd.DataFrame] = {}

        if isinstance(raw.columns, pd.MultiIndex):
            for symbol in symbols:
                if symbol not in raw.columns.get_level_values(0):
                    continue

                sym_df = raw[symbol].copy()
                if sym_df.empty:
                    continue

                out = self._build_symbol_frame(sym_df, symbol)
                if not out.empty:
                    symbol_to_df[symbol] = out
        else:
            # Handle single-level columns for single symbol request
            symbol = symbols[0]
            out = self._build_symbol_frame(raw, symbol)
            if not out.empty:
                symbol_to_df[symbol] = out

        return symbol_to_df
