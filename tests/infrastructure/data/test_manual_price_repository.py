"""Tests for the manual CSV price overlay and known-unavailable symbol handling."""

from datetime import date
from pathlib import Path

import pandas as pd

from nifty_quant.infrastructure.data.manual_price_repository import ManualPriceRepository
from nifty_quant.infrastructure.data.yahoo_price_repository import YahooPriceRepository
from nifty_quant.interfaces.price_repository import PriceRepository


class RecordingRepo(PriceRepository):
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def get_prices(self, symbols, start_date, end_date=None):
        self.calls.append(list(symbols))
        idx = pd.date_range(start_date, periods=3, freq="B")
        return {s: pd.DataFrame({"adj_close": [1.0, 2.0, 3.0], "volume": [1, 1, 1]}, index=idx) for s in symbols}


def test_manual_csv_overrides_upstream(tmp_path: Path):
    (tmp_path / "HDFC.NS.csv").write_text(
        "Date,Open,High,Low,Close,Adj Close,Volume\n"
        "2023-07-10,2700,2720,2690,2710,2650,1000\n"
        "2023-07-11,2710,2730,2700,2720,2660,1100\n"
        "2023-07-12,2720,2740,2710,2730,2670,1200\n"
    )
    upstream = RecordingRepo()
    repo = ManualPriceRepository(upstream=upstream, manual_dir=tmp_path)

    res = repo.get_prices(["HDFC.NS", "TCS.NS"], date(2023, 7, 11), date(2023, 7, 31))

    assert upstream.calls == [["TCS.NS"]]
    assert list(res["HDFC.NS"]["adj_close"]) == [2660.0, 2670.0]
    assert {"adj_close", "volume", "open", "close"} <= set(res["HDFC.NS"].columns)
    assert "TCS.NS" in res


def test_yahoo_skips_known_unavailable_symbols(monkeypatch):
    repo = YahooPriceRepository(unavailable_symbols={"HDFC.NS": "merged"})
    called = []
    monkeypatch.setattr(repo, "_download_with_retry", lambda **kw: called.append(kw) or pd.DataFrame())

    assert repo.get_prices(["HDFC.NS"], date(2023, 1, 1), date(2023, 2, 1)) == {}
    assert called == []


def test_manual_overlay_outside_cache_takes_effect_immediately_and_avoids_cache_misses(tmp_path: Path):
    from datetime import timedelta
    from nifty_quant.infrastructure.data.manual_price_repository import (
        build_price_repository,
        clear_manual_price_cache,
    )

    clear_manual_price_cache()
    manual_dir = tmp_path / "manual"
    cache_dir = tmp_path / "cache"
    manual_dir.mkdir()
    today = date.today()
    start = date(2023, 1, 1)

    repo = build_price_repository(
        unavailable_symbols={"HDFC.NS": "merged"},
        use_cache=True,
        cache_dir=cache_dir,
        manual_dir=manual_dir,
    )

    # Initially no CSV: returns empty without caching anything
    assert repo.get_prices(["HDFC.NS"], start, today) == {}

    # Add delisted CSV ending in 2023: picked up immediately even within tail TTL
    csv_path = manual_dir / "HDFC.NS.csv"
    csv_path.write_text(
        "Date,Adj Close,Volume\n"
        "2023-07-10,2650,1000\n"
        "2023-07-11,2660,1100\n"
    )
    res1 = repo.get_prices(["HDFC.NS"], start, today)
    assert list(res1["HDFC.NS"]["adj_close"]) == [2650.0, 2660.0]

    # Edit CSV (different size & mtime): change takes effect immediately
    csv_path.write_text(
        "Date,Adj Close,Volume\n"
        "2023-07-10,2700.5,1000\n"
        "2023-07-11,2710.5,1100\n"
        "2023-07-12,2720.5,1200\n"
    )
    res2 = repo.get_prices(["HDFC.NS"], start, today)
    assert list(res2["HDFC.NS"]["adj_close"]) == [2700.5, 2710.5, 2720.5]

    # Never wrote HDFC.NS into the price cache store (no infinite cache-miss loop for delisted CSV)
    assert not (cache_dir / "prices" / "HDFC.NS.csv").exists()
    assert not (cache_dir / "prices" / "HDFC.NS.parquet").exists()

    # Delete CSV: removal takes effect immediately
    csv_path.unlink()
    assert repo.get_prices(["HDFC.NS"], today - timedelta(days=30), today) == {}


def test_manual_repo_rejects_traversal_and_symlink_escape(tmp_path: Path):
    manual_dir = tmp_path / "manual"
    manual_dir.mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("Date,Adj Close\n2023-01-01,999\n")
    (manual_dir / "SYM.NS.csv").symlink_to(outside)

    upstream = RecordingRepo()
    repo = ManualPriceRepository(upstream=upstream, manual_dir=manual_dir)

    assert repo._file_for("../secret") is None
    assert repo._file_for("SYM.NS") is None


def test_manual_repo_handles_empty_bad_dates_tz_and_duplicate_columns(tmp_path: Path):
    (tmp_path / "EMPTY.NS.csv").write_text("Date,Adj Close,Volume\n")
    (tmp_path / "BADDT.NS.csv").write_text("Date,Adj Close\nnot-a-date,100\n")
    (tmp_path / "TZ.NS.csv").write_text(
        "Date,Adj Close,adj_close,Volume\n"
        "2023-01-01 18:30:00+00:00,101.0,999.0,500\n"
        "2023-01-03 09:15:00+05:30,103.0,888.0,600\n"
    )
    upstream = RecordingRepo()
    repo = ManualPriceRepository(upstream=upstream, manual_dir=tmp_path)

    res = repo.get_prices(["EMPTY.NS", "BADDT.NS", "TZ.NS"], date(2023, 1, 1), date(2023, 1, 5))
    assert "EMPTY.NS" not in res
    assert "BADDT.NS" not in res
    tz_df = res["TZ.NS"]
    assert list(tz_df.index) == [pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-03")]
    # First mapped column wins when duplicate adj_close aliases exist
    assert list(tz_df["adj_close"]) == [101.0, 103.0]


def test_manual_repo_resolves_relative_dir_from_repo_root_and_loads_hdfc(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    upstream = RecordingRepo()
    repo = ManualPriceRepository(upstream=upstream, manual_dir="data/manual_prices")

    res = repo.get_prices(["HDFC.NS"], date(2017, 1, 1), date(2026, 12, 31))
    assert upstream.calls == []
    df = res["HDFC.NS"]
    assert len(df) >= 1550
    assert df.index[0].date() == date(2017, 1, 2)
    assert df.index[-1].date() == date(2023, 7, 12)
    assert not df[["adj_close", "open", "high", "low", "close"]].isna().any().any()
    assert (df["adj_close"] > 0.0).all()
