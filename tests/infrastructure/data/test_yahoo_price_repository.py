from datetime import date
from unittest.mock import Mock

import pandas as pd

from nifty_quant.infrastructure.data.yahoo_price_repository import YahooPriceRepository


def test_get_prices_returns_empty_for_no_symbols():
    repo = YahooPriceRepository()

    result = repo.get_prices(symbols=[], start_date=date(2020, 1, 1), end_date=None)

    assert result == {}


def test_get_prices_parses_multi_symbol_multiindex(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=3, freq="D")

    raw = pd.DataFrame(
        {
            ("AAA.NS", "Adj Close"): [100.0, 101.0, 102.0],
            ("AAA.NS", "Volume"): [1000, 1100, 1200],
            ("BBB.NS", "Adj Close"): [200.0, 201.0, 202.0],
            ("BBB.NS", "Volume"): [2000, 2100, 2200],
        },
        index=dates,
    )

    called = {}

    def fake_download(**kwargs):
        called.update(kwargs)
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["AAA.NS", "BBB.NS"],
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 10),
    )

    assert set(result.keys()) == {"AAA.NS", "BBB.NS"}
    assert list(result["AAA.NS"].columns) == ["adj_close", "volume"]
    assert list(result["BBB.NS"].columns) == ["adj_close", "volume"]
    assert float(result["AAA.NS"].iloc[0]["adj_close"]) == 100.0
    assert float(result["BBB.NS"].iloc[-1]["adj_close"]) == 202.0
    assert int(result["AAA.NS"].iloc[1]["volume"]) == 1100
    assert called["tickers"] == ["AAA.NS", "BBB.NS"]


def test_get_prices_parses_single_symbol_shape(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    raw = pd.DataFrame(
        {
            "Adj Close": [300.0, 301.0, 302.0],
            "Volume": [3000, 3100, 3200],
        },
        index=dates,
    )

    def fake_download(**_kwargs):
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["SINGLE.NS"],
        start_date=date(2020, 1, 1),
        end_date=None,
    )

    assert set(result.keys()) == {"SINGLE.NS"}
    assert list(result["SINGLE.NS"].columns) == ["adj_close", "volume"]
    assert float(result["SINGLE.NS"].iloc[2]["adj_close"]) == 302.0


def test_get_prices_falls_back_to_close_when_adj_close_missing(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            "Close": [400.0, 401.0],
            "Volume": [4000, 4100],
        },
        index=dates,
    )

    def fake_download(**_kwargs):
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["CLOSE.NS"],
        start_date=date(2020, 1, 1),
        end_date=None,
    )

    assert float(result["CLOSE.NS"].iloc[0]["adj_close"]) == 400.0
    assert int(result["CLOSE.NS"].iloc[1]["volume"]) == 4100


def test_get_prices_returns_empty_when_yahoo_returns_empty_frame(monkeypatch):
    raw = pd.DataFrame()

    def fake_download(**_kwargs):
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["AAA.NS"],
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 10),
    )

    assert result == {}


def test_get_prices_defaults_volume_to_zero_when_missing(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            "Adj Close": [500.0, 501.0],
        },
        index=dates,
    )

    def fake_download(**_kwargs):
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["NOVOL.NS"],
        start_date=date(2020, 1, 1),
        end_date=None,
    )

    assert set(result.keys()) == {"NOVOL.NS"}
    assert list(result["NOVOL.NS"]["volume"]) == [0.0, 0.0]


def test_get_prices_drops_zero_volume_isolated_price_spike(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    raw = pd.DataFrame(
        {
            "Adj Close": [100.0, 500.0, 101.0],
            "Volume": [1000, 0, 1100],
        },
        index=dates,
    )

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        lambda **_kwargs: raw,
    )

    result = YahooPriceRepository().get_prices(
        symbols=["SPIKE.NS"],
        start_date=date(2020, 1, 1),
        end_date=None,
    )

    assert list(result["SPIKE.NS"]["adj_close"]) == [100.0, 101.0]


def test_get_prices_refetches_missing_symbol_individually(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    multi_raw = pd.DataFrame(
        {
            ("AAA.NS", "Adj Close"): [100.0, 101.0],
            ("AAA.NS", "Volume"): [1000, 1100],
        },
        index=dates,
    )
    single_bbb_raw = pd.DataFrame(
        {
            "Adj Close": [200.0, 201.0],
            "Volume": [2000, 2100],
        },
        index=dates,
    )

    calls: list[list[str]] = []

    def fake_download(**kwargs):
        tickers = kwargs["tickers"]
        calls.append(list(tickers))
        if list(tickers) == ["AAA.NS", "BBB.NS"]:
            return multi_raw
        if list(tickers) == ["BBB.NS"]:
            return single_bbb_raw
        return pd.DataFrame()

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["AAA.NS", "BBB.NS"],
        start_date=date(2020, 1, 1),
        end_date=None,
    )

    assert set(result.keys()) == {"AAA.NS", "BBB.NS"}
    assert calls == [["AAA.NS", "BBB.NS"], ["BBB.NS"]]


def test_download_retries_after_exception(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            "Adj Close": [300.0, 301.0],
            "Volume": [3000, 3100],
        },
        index=dates,
    )

    fake_download = Mock(side_effect=[ConnectionError("network"), raw])

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["AAA.NS"],
        start_date=date(2020, 1, 1),
        end_date=None,
    )

    assert set(result.keys()) == {"AAA.NS"}
    assert fake_download.call_count == 2


def test_get_prices_advances_end_date_for_inclusive_yahoo_range_and_preserves_ohlcv(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            "Open": [99.0, 100.5],
            "High": [102.0, 103.0],
            "Low": [98.0, 100.0],
            "Close": [101.0, 102.0],
            "Adj Close": [100.0, 101.0],
            "Volume": [1000, 1200],
        },
        index=dates,
    )

    called = {}

    def fake_download(**kwargs):
        called.update(kwargs)
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["OHLC.NS"],
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 2),
    )

    # yfinance end is exclusive, so inclusive end_date=2020-01-02 must request 2020-01-03
    assert called["end"] == "2020-01-03"
    df = result["OHLC.NS"]
    assert list(df.columns) == ["adj_close", "volume", "open", "high", "low", "close"]
    assert float(df.iloc[0]["open"]) == 99.0
    assert float(df.iloc[1]["close"]) == 102.0


def test_symbol_aliases_remap_and_deduplicate_query_tickers(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            ("LTM.NS", "Adj Close"): [5000.0, 5010.0],
            ("LTM.NS", "Volume"): [1000, 1100],
            ("SAMMAANCAP.NS", "Adj Close"): [150.0, 152.0],
            ("SAMMAANCAP.NS", "Volume"): [2000, 2100],
        },
        index=dates,
    )

    calls: list[list[str]] = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["tickers"]))
        return raw

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    repo = YahooPriceRepository()
    result = repo.get_prices(
        symbols=["LTIM.NS", "LTM.NS", "IBULHSGFIN.NS"],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
    )

    assert calls == [["LTM.NS", "SAMMAANCAP.NS"]]
    assert set(result.keys()) == {"LTIM.NS", "LTM.NS", "IBULHSGFIN.NS"}
    assert float(result["LTIM.NS"].iloc[0]["adj_close"]) == 5000.0
    assert float(result["LTM.NS"].iloc[0]["adj_close"]) == 5000.0
    assert float(result["IBULHSGFIN.NS"].iloc[1]["adj_close"]) == 152.0
    # Returned frames must be independent copies
    result["LTIM.NS"].iloc[0, 0] = -1.0
    assert float(result["LTM.NS"].iloc[0]["adj_close"]) == 5000.0

    # Passing empty dict disables default aliases
    no_alias_repo = YahooPriceRepository(symbol_aliases={})
    assert no_alias_repo.symbol_aliases == {}


def test_get_prices_handles_date_max_without_overflow(monkeypatch):
    called = {}

    def fake_download(**kwargs):
        called.update(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    result = YahooPriceRepository().get_prices(
        symbols=["MAX.NS"],
        start_date=date(2024, 1, 1),
        end_date=date.max,
    )

    assert result == {}
    assert called["end"] is None


def test_download_captures_and_logs_yfinance_error_on_empty_response(monkeypatch, caplog):
    import logging

    calls = 0

    def fake_download(**_kwargs):
        nonlocal calls
        calls += 1
        logging.getLogger("yfinance").error("HTTP Error 404: Quote not found for DEAD.NS")
        return pd.DataFrame()

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    with caplog.at_level(logging.WARNING, logger="nifty_quant.infrastructure.data.yahoo_price_repository"):
        result = YahooPriceRepository()._download_with_retry(
            symbols=["DEAD.NS"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 10),
        )

    assert result.empty
    assert calls == 1
    assert "HTTP Error 404: Quote not found for DEAD.NS" in caplog.text


def test_build_symbol_frame_falls_back_to_close_when_adj_close_all_null(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            "Adj Close": [float("nan"), None],
            "Close": [250.0, 255.0],
            "Volume": [1000, 1200],
        },
        index=dates,
    )

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        lambda **_kwargs: raw,
    )

    result = YahooPriceRepository().get_prices(
        symbols=["NULLADJ.NS"],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 2),
    )

    assert list(result["NULLADJ.NS"]["adj_close"]) == [250.0, 255.0]


def test_extract_symbol_data_handles_reversed_multiindex():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            ("Adj Close", "AAA.NS"): [100.0, 101.0],
            ("Volume", "AAA.NS"): [1000, 1100],
            ("Adj Close", "BBB.NS"): [200.0, 202.0],
            ("Volume", "BBB.NS"): [2000, 2200],
        },
        index=dates,
    )

    repo = YahooPriceRepository()
    result = repo._extract_symbol_data(raw=raw, symbols=["AAA.NS", "BBB.NS"])

    assert set(result.keys()) == {"AAA.NS", "BBB.NS"}
    assert list(result["AAA.NS"]["adj_close"]) == [100.0, 101.0]
    assert list(result["BBB.NS"]["adj_close"]) == [200.0, 202.0]


def test_extract_symbol_data_rejects_single_level_for_multiple_symbols(caplog):
    import logging

    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            "Adj Close": [100.0, 101.0],
            "Volume": [1000, 1100],
        },
        index=dates,
    )

    repo = YahooPriceRepository()
    with caplog.at_level(logging.WARNING, logger="nifty_quant.infrastructure.data.yahoo_price_repository"):
        result = repo._extract_symbol_data(raw=raw, symbols=["AAA.NS", "BBB.NS"])

    assert result == {}
    assert "single-level columns" in caplog.text


def test_single_symbol_empty_response_is_not_retried_twice(monkeypatch):
    calls: list[list[str]] = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["tickers"]))
        return pd.DataFrame()

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    res = YahooPriceRepository().get_prices(["NIFTYBEES.NS"], date(2024, 1, 1), date(2024, 1, 5))
    assert res == {}
    assert calls == [["NIFTYBEES.NS"]]


def test_multi_symbol_total_failure_probes_once_and_stops(monkeypatch):
    calls: list[list[str]] = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["tickers"]))
        return pd.DataFrame()

    monkeypatch.setattr(
        "nifty_quant.infrastructure.data.yahoo_price_repository.yf.download",
        fake_download,
    )

    syms = [f"S{i}.NS" for i in range(10)]
    res = YahooPriceRepository().get_prices(syms, date(2024, 1, 1), date(2024, 1, 5))
    assert res == {}
    # 1 batch call + 1 probe call = 2 total (NOT 11!)
    assert len(calls) == 2
    assert calls[0] == syms
    assert calls[1] == ["S0.NS"]


def test_capture_yfinance_errors_is_thread_safe():
    import logging
    import threading
    import time

    yf_logger = logging.getLogger("yfinance")
    orig_level = yf_logger.level
    orig_propagate = yf_logger.propagate
    barrier = threading.Barrier(2)
    repo = YahooPriceRepository()
    captured: dict[str, list[str]] = {}

    def worker(tag: str):
        with repo._capture_yfinance_errors() as msgs:
            barrier.wait(timeout=5)
            yf_logger.warning("msg-%s", tag)
            time.sleep(0.02)
            captured[tag] = list(msgs)

    t1 = threading.Thread(target=worker, args=("A",))
    t2 = threading.Thread(target=worker, args=("B",))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert captured["A"] == ["msg-A"]
    assert captured["B"] == ["msg-B"]
    assert yf_logger.level == orig_level
    assert yf_logger.propagate == orig_propagate
    assert not any(type(h).__name__ == "_LogCaptureHandler" for h in yf_logger.handlers)
