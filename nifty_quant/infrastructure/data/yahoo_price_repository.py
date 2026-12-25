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


DEFAULT_SYMBOL_ALIASES: dict[str, str] = {
    "LTIM.NS": "LTM.NS",
    "IBULHSGFIN.NS": "SAMMAANCAP.NS",
}


class _LogCaptureHandler(logging.Handler):
    """Lightweight handler collecting WARNING/ERROR log records during a call."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class YahooPriceRepository(PriceRepository):
    """Price repository backed by Yahoo Finance."""

    def __init__(self, symbol_aliases: dict[str, str] | None = None) -> None:
        self.symbol_aliases = dict(
            DEFAULT_SYMBOL_ALIASES if symbol_aliases is None else symbol_aliases
        )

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

        ticker_to_symbols: dict[str, list[str]] = {}
        for symbol in dict.fromkeys(symbols):
            query_ticker = self.symbol_aliases.get(symbol, symbol)
            ticker_to_symbols.setdefault(query_ticker, []).append(symbol)

        query_tickers = list(ticker_to_symbols.keys())

        raw = self._download_with_retry(
            symbols=query_tickers,
            start_date=start_date,
            end_date=end_date,
        )
        ticker_to_df = self._extract_symbol_data(raw=raw, symbols=query_tickers)

        # Retry missing query tickers individually
        missing_tickers = [ticker for ticker in query_tickers if ticker not in ticker_to_df]
        for ticker in missing_tickers:
            single_raw = self._download_with_retry(
                symbols=[ticker],
                start_date=start_date,
                end_date=end_date,
            )
            single_data = self._extract_symbol_data(raw=single_raw, symbols=[ticker])
            if ticker in single_data:
                ticker_to_df[ticker] = single_data[ticker]
            else:
                for canonical in ticker_to_symbols[ticker]:
                    if canonical != ticker:
                        logger.warning(
                            "No Yahoo data returned for symbol %s (queried as %s)",
                            canonical,
                            ticker,
                        )
                    else:
                        logger.warning("No Yahoo data returned for symbol %s", canonical)

        symbol_to_df: dict[str, pd.DataFrame] = {}
        for ticker, df in ticker_to_df.items():
            for canonical in ticker_to_symbols[ticker]:
                symbol_to_df[canonical] = df.copy()

        return symbol_to_df

    def _download_with_retry(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date | None,
        max_attempts: int = 3,
        retry_delay_seconds: float = 1.0,
    ) -> pd.DataFrame:
        """Download price data with retry logic and yfinance log capture."""
        # Yahoo Finance treats `end` as exclusive, whereas PriceRepository defines
        # `end_date` as inclusive. Advance by 1 calendar day to include `end_date`.
        if end_date is not None and end_date < date.max:
            yf_end = (end_date + timedelta(days=1)).isoformat()
        else:
            yf_end = None

        for attempt in range(1, max_attempts + 1):
            try:
                with self._capture_yfinance_errors() as yf_messages:
                    df = yf.download(
                        tickers=symbols,
                        start=start_date.isoformat(),
                        end=yf_end,
                        auto_adjust=False,
                        progress=False,
                        group_by="ticker",
                        threads=False,
                        timeout=10,
                    )
                if df.empty and yf_messages:
                    logger.warning(
                        "Yahoo returned empty data for %s; yfinance reported: %s",
                        symbols,
                        " | ".join(yf_messages),
                    )
                return df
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
    def _capture_yfinance_errors(self) -> Iterator[list[str]]:
        """Capture WARNING/ERROR logs from yfinance without spamming root handlers."""
        yfinance_logger = logging.getLogger("yfinance")
        previous_level = yfinance_logger.level
        previous_propagate = yfinance_logger.propagate
        handler = _LogCaptureHandler()
        yfinance_logger.addHandler(handler)
        yfinance_logger.setLevel(logging.WARNING)
        yfinance_logger.propagate = False
        try:
            yield handler.messages
        finally:
            yfinance_logger.removeHandler(handler)
            yfinance_logger.setLevel(previous_level)
            yfinance_logger.propagate = previous_propagate

    @staticmethod
    def _build_symbol_frame(sym_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Build a standardized per-symbol DataFrame preserving OHLCV when present."""
        if (
            "Adj Close" in sym_df.columns
            and pd.to_numeric(sym_df["Adj Close"], errors="coerce").notna().any()
        ):
            adj_close_col = "Adj Close"
        elif "Close" in sym_df.columns:
            adj_close_col = "Close"
        else:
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
            level0 = raw.columns.get_level_values(0)
            level1 = (
                raw.columns.get_level_values(1)
                if raw.columns.nlevels >= 2
                else pd.Index([])
            )
            symbols_in_level0 = any(symbol in level0 for symbol in symbols)
            symbols_in_level1 = any(symbol in level1 for symbol in symbols)

            for symbol in symbols:
                if symbols_in_level0 and symbol in level0:
                    sym_df = raw[symbol].copy()
                elif not symbols_in_level0 and symbols_in_level1 and symbol in level1:
                    sym_df = raw.xs(symbol, axis=1, level=1).copy()
                else:
                    continue

                if sym_df.empty:
                    continue

                out = self._build_symbol_frame(sym_df, symbol)
                if not out.empty:
                    symbol_to_df[symbol] = out
        else:
            # Handle single-level columns only for single symbol requests
            if len(symbols) != 1:
                logger.warning(
                    "Received single-level columns from Yahoo for %d symbols %s; cannot safely assign.",
                    len(symbols),
                    symbols,
                )
                return {}
            symbol = symbols[0]
            out = self._build_symbol_frame(raw, symbol)
            if not out.empty:
                symbol_to_df[symbol] = out

        return symbol_to_df
