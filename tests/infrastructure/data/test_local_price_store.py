"""Unit tests for LocalPriceStore."""

from datetime import date
from pathlib import Path
import pandas as pd

from nifty_quant.infrastructure.data.local_price_store import LocalPriceStore


def test_local_price_store_upsert_and_read(tmp_path: Path):
    store = LocalPriceStore(tmp_path, storage_format="csv")

    dates1 = pd.date_range("2023-01-01", periods=3, freq="D")
    df1 = pd.DataFrame({"adj_close": [100.0, 101.0, 102.0], "volume": [10, 20, 30]}, index=dates1)

    store.upsert("TEST.NS", df1)

    read_all = store.read("TEST.NS")
    assert len(read_all) == 3
    assert float(read_all.iloc[0]["adj_close"]) == 100.0

    # Read with date filtering
    filtered = store.read("TEST.NS", start_date=date(2023, 1, 2), end_date=date(2023, 1, 2))
    assert len(filtered) == 1
    assert float(filtered.iloc[0]["adj_close"]) == 101.0


def test_local_price_store_deduplication_and_sorting(tmp_path: Path):
    store = LocalPriceStore(tmp_path, storage_format="csv")

    dates1 = pd.date_range("2023-01-01", periods=3, freq="D")
    df1 = pd.DataFrame({"adj_close": [100.0, 101.0, 102.0], "volume": [10, 20, 30]}, index=dates1)
    store.upsert("TEST.NS", df1)

    # Overlapping write with updated value for 2023-01-03 and new date 2023-01-04
    dates2 = pd.date_range("2023-01-03", periods=2, freq="D")
    df2 = pd.DataFrame({"adj_close": [105.0, 106.0], "volume": [50, 60]}, index=dates2)
    store.upsert("TEST.NS", df2)

    combined = store.read("TEST.NS")
    assert len(combined) == 4
    # The updated value for 2023-01-03 should be kept (105.0)
    assert float(combined.loc["2023-01-03"]["adj_close"]) == 105.0
    assert float(combined.loc["2023-01-04"]["adj_close"]) == 106.0


def test_local_price_store_nonexistent_symbol(tmp_path: Path):
    store = LocalPriceStore(tmp_path)
    df = store.read("NONEXISTENT.NS")
    assert df.empty


def test_local_price_store_filters_existing_isolated_price_spike(tmp_path: Path):
    store = LocalPriceStore(tmp_path, storage_format="csv")
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    df = pd.DataFrame(
        {"adj_close": [100.0, 500.0, 101.0], "volume": [10, 0, 20]},
        index=dates,
    )

    store.upsert("SPIKE.NS", df)

    result = store.read("SPIKE.NS")
    assert list(result["adj_close"]) == [100.0, 101.0]


def test_local_price_store_replace_overwrites_existing_series(tmp_path: Path):
    store = LocalPriceStore(tmp_path, storage_format="csv")
    dates1 = pd.date_range("2023-01-01", periods=3, freq="D")
    df1 = pd.DataFrame({"adj_close": [100.0, 101.0, 102.0], "volume": [10, 20, 30]}, index=dates1)
    store.upsert("TEST.NS", df1)

    dates2 = pd.date_range("2023-01-02", periods=2, freq="D")
    df2 = pd.DataFrame({"adj_close": [50.5, 51.0], "volume": [20, 30]}, index=dates2)
    store.upsert("TEST.NS", df2, replace=True)

    result = store.read("TEST.NS")
    assert len(result) == 2
    assert list(result["adj_close"]) == [50.5, 51.0]


def test_local_price_store_rejects_path_traversal(tmp_path: Path):
    import pytest

    store = LocalPriceStore(tmp_path, storage_format="csv")
    with pytest.raises(ValueError):
        store.read("../evil")


def test_detect_format_auto_uses_find_spec(tmp_path: Path, monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pyarrow" else None)
    assert LocalPriceStore(tmp_path, storage_format="auto")._storage_format == "parquet"

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "fastparquet" else None)
    assert LocalPriceStore(tmp_path, storage_format="auto")._storage_format == "parquet"

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert LocalPriceStore(tmp_path, storage_format="auto")._storage_format == "csv"


def test_local_price_store_normalizes_tz_aware_ist_and_intraday_index(tmp_path: Path):
    store = LocalPriceStore(tmp_path, storage_format="csv")

    utc_df = pd.DataFrame(
        {"adj_close": [100.0], "volume": [1000]},
        index=pd.DatetimeIndex(["2023-01-01 18:30:00"], tz="UTC"),  # 2023-01-02 00:00 IST
    )
    store.upsert("IST.NS", utc_df)

    ist_df = pd.DataFrame(
        {"adj_close": [102.0], "volume": [1200]},
        index=pd.DatetimeIndex(["2023-01-03 09:15:00"], tz="Asia/Kolkata"),
    )
    store.upsert("IST.NS", ist_df)

    loaded = store.read("IST.NS")
    assert list(loaded.index) == [pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-03")]
    assert loaded.index.tz is None


def test_local_price_store_upsert_removes_isolated_spike_before_saving(tmp_path: Path):
    store = LocalPriceStore(tmp_path, storage_format="csv")
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    df = pd.DataFrame(
        {"adj_close": [100.0, 500.0, 101.0], "volume": [100, 0, 120]},
        index=dates,
    )

    store.upsert("SPIKE_DISK.NS", df)

    raw_on_disk = pd.read_csv(tmp_path / "prices" / "SPIKE_DISK.NS.csv", index_col=0, parse_dates=True)
    assert list(raw_on_disk["adj_close"]) == [100.0, 101.0]


def test_price_validation_all_zero_volume_preserves_3x_drops_10x():
    from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes

    dates = pd.date_range("2023-01-01", periods=3, freq="D")

    # All-zero volume: 3.5x move must be preserved
    genuine_3x = pd.DataFrame(
        {"adj_close": [100.0, 350.0, 101.0], "volume": [0, 0, 0]},
        index=dates,
    )
    assert len(remove_isolated_price_spikes(genuine_3x, "MOVE3X.NS")) == 3

    # All-zero volume: >= 10x reversal must be dropped
    extreme_15x = pd.DataFrame(
        {"adj_close": [100.0, 1500.0, 100.0], "volume": [0, 0, 0]},
        index=dates,
    )
    assert list(remove_isolated_price_spikes(extreme_15x, "SPIKE15X.NS")["adj_close"]) == [100.0, 100.0]

    # Volume present: 5x zero-volume spike must still be dropped
    vol_present = pd.DataFrame(
        {"adj_close": [100.0, 500.0, 101.0], "volume": [1000, 0, 1200]},
        index=dates,
    )
    assert list(remove_isolated_price_spikes(vol_present, "VOLSPIKE.NS")["adj_close"]) == [100.0, 101.0]


def test_detect_large_step_breaks_logs_warning_without_deleting_bars(caplog):
    import logging
    from nifty_quant.infrastructure.data.price_validation import detect_large_step_breaks

    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    df = pd.DataFrame(
        {"adj_close": [100.0, 59.85, 60.0], "volume": [1000, 2000, 1500]},
        index=dates,
    )

    with caplog.at_level(logging.WARNING, logger="nifty_quant.infrastructure.data.price_validation"):
        breaks = detect_large_step_breaks(df, "DEMERGE.NS")

    assert breaks == [date(2023, 1, 2)]
    assert len(df) == 3
    assert "-40.15%" in caplog.text


def test_price_validation_removes_multiday_extreme_split_glitch_with_volume():
    from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes

    # Reproduces Yahoo Finance NIFTYBEES.NS Dec 19-20, 2019 10:1 2-day split artifact
    dates = pd.date_range("2019-12-17", periods=5, freq="B")
    glitch_df = pd.DataFrame(
        {
            "adj_close": [128.62, 129.25, 13.02, 13.03, 129.93],
            "volume": [461_080, 219_460, 2_715_930, 2_466_900, 318_322],
        },
        index=dates,
    )
    cleaned = remove_isolated_price_spikes(glitch_df, "NIFTYBEES.NS")
    assert list(cleaned["adj_close"]) == [128.62, 129.25, 129.93]

    # Genuine crash without reversion (e.g. VEDL -65% step break) must NOT be deleted
    crash_df = pd.DataFrame(
        {
            "adj_close": [100.0, 101.0, 35.0, 36.0, 37.0],
            "volume": [1000, 1200, 5000, 4000, 3000],
        },
        index=dates,
    )
    assert len(remove_isolated_price_spikes(crash_df, "CRASH.NS")) == 5

    # Genuine permanent 10:1 split that stays at 1/10x must NOT be deleted
    perm_split_df = pd.DataFrame(
        {
            "adj_close": [100.0, 100.0, 10.0, 10.1, 10.2, 10.3],
            "volume": [1000] * 6,
        },
        index=pd.date_range("2020-01-01", periods=6, freq="B"),
    )
    assert len(remove_isolated_price_spikes(perm_split_df, "SPLIT.NS")) == 6

    # All-zero volume: 6x 1-bar move (< 10x threshold) must still be preserved
    zero_vol_6x = pd.DataFrame(
        {"adj_close": [100.0, 600.0, 100.0], "volume": [0, 0, 0]},
        index=pd.date_range("2020-02-01", periods=3, freq="B"),
    )
    assert len(remove_isolated_price_spikes(zero_vol_6x, "NOVOL6X.NS")) == 3

    # Multi-day 10:1 glitch preceded by a NaN row must still anchor on last clean price and be removed
    nan_anchor_df = pd.DataFrame(
        {
            "adj_close": [100.0, float("nan"), 10.0, 10.0, 100.0],
            "volume": [1000] * 5,
        },
        index=dates,
    )
    cleaned_nan = remove_isolated_price_spikes(nan_anchor_df, "NANGLITCH.NS")
    assert [x for x in cleaned_nan["adj_close"] if pd.notna(x)] == [100.0, 100.0]


def test_local_price_store_memory_cache_isolation_invalidation_and_read_many(tmp_path: Path):
    import os
    from nifty_quant.infrastructure.data.local_price_store import clear_memory_cache

    clear_memory_cache()
    store = LocalPriceStore(tmp_path, storage_format="csv")
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    for sym, base in (("AAA.NS", 100.0), ("BBB.NS", 200.0)):
        df = pd.DataFrame({"adj_close": [base + i for i in range(4)], "volume": [100] * 4}, index=dates)
        store.upsert(sym, df)

    # Mutating returned frame must not corrupt cached copy
    a1 = store.read("AAA.NS")
    a1.iloc[0, 0] = -999.0
    a2 = store.read("AAA.NS")
    assert float(a2.iloc[0]["adj_close"]) == 100.0

    # read_many returns inclusive sliced frames
    many = store.read_many(["AAA.NS", "BBB.NS", "MISSING.NS"], start_date=date(2023, 1, 2), end_date=date(2023, 1, 3))
    assert set(many.keys()) == {"AAA.NS", "BBB.NS"}
    assert list(many["AAA.NS"]["adj_close"]) == [101.0, 102.0]

    # External edit invalidates via mtime/size
    p = tmp_path / "prices" / "AAA.NS.csv"
    p.write_text("Date,adj_close,volume\n2023-01-01,555.0,100\n2023-01-02,556.0,100\n")
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert list(store.read("AAA.NS")["adj_close"]) == [555.0, 556.0]

    # External deletion returns empty
    p.unlink()
    assert store.read("AAA.NS").empty


def test_price_validation_fast_path_handles_unsorted_and_clean_frames():
    from nifty_quant.infrastructure.data.price_validation import remove_isolated_price_spikes

    dates = pd.DatetimeIndex(["2023-01-03", "2023-01-01", "2023-01-02"])
    unsorted = pd.DataFrame({"adj_close": [103.0, 100.0, 101.0], "volume": [10, 10, 10]}, index=dates)
    cleaned = remove_isolated_price_spikes(unsorted, "CLEAN.NS")
    assert cleaned.index.is_monotonic_increasing
    assert list(cleaned["adj_close"]) == [100.0, 101.0, 103.0]
    # Caller mutation does not mutate input frame
    cleaned.iloc[0, 0] = -1.0
    assert float(unsorted.loc["2023-01-01", "adj_close"]) == 100.0
