"""Unit tests for CachedPriceRepository."""

from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from nifty_quant.infrastructure.data.cached_price_repository import CachedPriceRepository
from nifty_quant.interfaces.price_repository import PriceRepository


class DummyPriceRepo(PriceRepository):
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.call_history: list[dict] = []

    def get_prices(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date | None = None,
    ) -> dict[str, pd.DataFrame]:
        self.call_history.append({"symbols": symbols, "start_date": start_date, "end_date": end_date})
        effective_end = end_date if end_date else date(2023, 1, 10)
        dates = pd.date_range(start_date, effective_end, freq="D")
        base_ordinal = date(2023, 1, 1).toordinal()
        results = {}
        for sym in symbols:
            vals = [(100.0 + (d.date().toordinal() - base_ordinal)) * self.scale for d in dates]
            results[sym] = pd.DataFrame(
                {"adj_close": vals, "volume": [1000] * len(dates)},
                index=dates,
            )
        return results


def test_cached_repo_cold_start_then_hit(tmp_path: Path):
    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    # 1. Cold start query: 2023-01-01 to 2023-01-10
    res1 = cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 10))
    assert "AAA.NS" in res1
    assert len(res1["AAA.NS"]) == 10
    assert len(upstream.call_history) == 1

    # 2. Repeated exact query -> upstream should NOT be called again
    res2 = cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 10))
    assert len(res2["AAA.NS"]) == 10
    assert len(upstream.call_history) == 1

    # 3. Subset query (2023-01-03 to 2023-01-07) -> upstream should NOT be called
    res3 = cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 3), end_date=date(2023, 1, 7))
    assert len(res3["AAA.NS"]) == 5
    assert len(upstream.call_history) == 1


def test_cached_repo_partial_gap_download(tmp_path: Path):
    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    # Initial query: 2023-01-05 to 2023-01-10
    cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 5), end_date=date(2023, 1, 10))
    assert len(upstream.call_history) == 1
    assert upstream.call_history[0]["start_date"] == date(2023, 1, 5)
    assert upstream.call_history[0]["end_date"] == date(2023, 1, 10)

    # Expanded query: 2023-01-01 to 2023-01-15
    # Missing gaps are [2023-01-01..2023-01-04] and [2023-01-11..2023-01-15],
    # anchored by 1 overlapping cached boundary date for corporate-action stitch verification.
    res = cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 15))
    assert len(res["AAA.NS"]) == 15
    # Upstream should have been called 2 more times (once for each anchored gap)
    assert len(upstream.call_history) == 3
    called_ranges = [(c["start_date"], c["end_date"]) for c in upstream.call_history[1:]]
    assert (date(2023, 1, 1), date(2023, 1, 5)) in called_ranges
    assert (date(2023, 1, 10), date(2023, 1, 15)) in called_ranges


def test_cached_repo_refreshes_full_history_on_corporate_action_restatement(tmp_path: Path):
    upstream = DummyPriceRepo(scale=1.0)
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    # Initial cache load before a 2:1 split restates historical adj_close
    res1 = cached.get_prices(["SPLIT.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 10))
    assert float(res1["SPLIT.NS"].loc["2023-01-01", "adj_close"]) == 100.0

    # Upstream now serves split-restated prices (all historical adj_close halved)
    upstream.scale = 0.5
    res2 = cached.get_prices(["SPLIT.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 15))
    assert len(res2["SPLIT.NS"]) == 15
    # Previously cached Jan 1 must be replaced cleanly with the restated value (no stitch jump)
    assert float(res2["SPLIT.NS"].loc["2023-01-01", "adj_close"]) == pytest.approx(50.0)
    assert float(res2["SPLIT.NS"].loc["2023-01-11", "adj_close"]) == pytest.approx(55.0)
    # Full span refresh should have been triggered
    assert any(
        c["start_date"] == date(2023, 1, 1) and c["end_date"] == date(2023, 1, 15)
        for c in upstream.call_history[1:]
    )


def test_cached_repo_does_not_permanently_cache_today(tmp_path: Path):
    from datetime import timedelta

    today = date.today()
    start = today - timedelta(days=3)
    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path, tail_recheck_seconds=0)

    cached.get_prices(["AAA.NS"], start_date=start, end_date=today)
    assert len(upstream.call_history) == 1

    # Querying up to today again must still re-fetch today (not freeze incomplete intraday data)
    cached.get_prices(["AAA.NS"], start_date=start, end_date=today)
    assert len(upstream.call_history) == 2


def test_cached_repo_memoizes_recent_tail_check(tmp_path: Path):
    from datetime import timedelta

    today = date.today()
    start = today - timedelta(days=3)
    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    cached.get_prices(["AAA.NS"], start_date=start, end_date=today)
    assert len(upstream.call_history) == 1

    # Back-to-back request (even from a fresh instance) is served from disk within the TTL
    again = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)
    res = again.get_prices(["AAA.NS"], start_date=start, end_date=today)
    assert len(upstream.call_history) == 1
    assert not res["AAA.NS"].empty

    # Expired memo triggers a fresh check of today's bar
    expired = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path, tail_recheck_seconds=0)
    expired.get_prices(["AAA.NS"], start_date=start, end_date=today)
    assert len(upstream.call_history) == 2


def test_cached_repo_force_refresh(tmp_path: Path):
    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path, force_refresh=True)

    # 1st call
    cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 5))
    assert len(upstream.call_history) == 1

    # 2nd call with force_refresh=True -> upstream MUST be called again
    cached.get_prices(["AAA.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 5))
    assert len(upstream.call_history) == 2


def test_cached_repo_batch_symbol_gaps(tmp_path: Path):
    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    # Query multiple symbols with same range: should batch into 1 upstream call
    res = cached.get_prices(["AAA.NS", "BBB.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 5))
    assert set(res.keys()) == {"AAA.NS", "BBB.NS"}
    assert len(upstream.call_history) == 1
    assert set(upstream.call_history[0]["symbols"]) == {"AAA.NS", "BBB.NS"}


def test_cached_repo_retries_empty_upstream_response(tmp_path: Path):
    upstream = Mock(spec=PriceRepository)
    upstream.get_prices.return_value = {}
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    query = {"symbols": ["AAA.NS"], "start_date": date(2023, 1, 1), "end_date": date(2023, 1, 5)}
    assert cached.get_prices(**query) == {}
    assert cached.get_prices(**query) == {}

    assert upstream.get_prices.call_count == 2


def test_cached_repo_retries_failed_upstream_response(tmp_path: Path):
    upstream = Mock(spec=PriceRepository)
    upstream.get_prices.side_effect = RuntimeError("upstream unavailable")
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)

    query = {"symbols": ["AAA.NS"], "start_date": date(2023, 1, 1), "end_date": date(2023, 1, 5)}
    assert cached.get_prices(**query) == {}
    assert cached.get_prices(**query) == {}

    assert upstream.get_prices.call_count == 2


def test_has_adjustment_mismatch_normalizes_utc_ist_and_intraday_timestamps(tmp_path: Path):
    cached = CachedPriceRepository(upstream=DummyPriceRepo(), cache_dir=tmp_path)

    existing_df = pd.DataFrame(
        {"adj_close": [100.0, 102.0], "volume": [1000, 1000]},
        index=pd.DatetimeIndex(["2023-01-02", "2023-01-03"]),
    )
    # 2023-01-01 18:30:00+00:00 == 2023-01-02 00:00:00 IST
    utc_df = pd.DataFrame(
        {"adj_close": [50.0, 51.0], "volume": [2000, 2000]},
        index=pd.DatetimeIndex(
            ["2023-01-01 18:30:00", "2023-01-02 18:30:00"],
            tz="UTC",
        ),
    )
    assert cached._has_adjustment_mismatch(existing_df, utc_df) is True

    # Intraday IST timestamps normalize to matching calendar dates
    ist_df = pd.DataFrame(
        {"adj_close": [50.0, 51.0], "volume": [2000, 2000]},
        index=pd.DatetimeIndex(
            ["2023-01-02 09:15:00", "2023-01-03 09:15:00"],
            tz="Asia/Kolkata",
        ),
    )
    assert cached._has_adjustment_mismatch(existing_df, ist_df) is True


def test_recorded_interval_clamps_recent_and_long_tail_gaps(tmp_path: Path):
    from nifty_quant.infrastructure.data.date_intervals import DateInterval

    cached = CachedPriceRepository(upstream=DummyPriceRepo(), cache_dir=tmp_path)
    today = date(2026, 12, 25)

    # Recent window where 2026-12-24 bar is not yet published
    recent_gap = DateInterval(date(2026, 12, 20), date(2026, 12, 25))
    recent_df = pd.DataFrame(
        {"adj_close": [100.0, 101.0]},
        index=pd.DatetimeIndex(["2026-12-22", "2026-12-23"]),
    )
    assert cached._recorded_interval(recent_gap, recent_df, today) == DateInterval(
        date(2026, 12, 20), date(2026, 12, 23)
    )

    # Recent window where only anchor before start came back -> None
    tiny_gap = DateInterval(date(2026, 12, 24), date(2026, 12, 25))
    assert cached._recorded_interval(tiny_gap, recent_df, today) is None

    # Historical long tail absence / delisting (> 7 days gap from cacheable end)
    delisted_gap = DateInterval(date(2020, 1, 1), date(2024, 12, 31))
    delisted_df = pd.DataFrame(
        {"adj_close": [10.0]},
        index=pd.DatetimeIndex(["2022-06-30"]),
    )
    assert cached._recorded_interval(delisted_gap, delisted_df, today) == DateInterval(
        date(2020, 1, 1), date(2022, 6, 30)
    )

    # Historical weekend gap (<= 7 days) stays fully covered
    weekend_gap = DateInterval(date(2023, 1, 2), date(2023, 1, 8))  # Sun
    weekend_df = pd.DataFrame(
        {"adj_close": [100.0]},
        index=pd.DatetimeIndex(["2023-01-06"]),  # Fri
    )
    assert cached._recorded_interval(weekend_gap, weekend_df, today) == weekend_gap


def test_phase_2b_logs_warning_when_full_refresh_returns_empty(tmp_path: Path, caplog):
    import logging

    class RestatementThenEmptyRepo(PriceRepository):
        def __init__(self) -> None:
            self.calls = 0

        def get_prices(self, symbols, start_date, end_date=None):
            self.calls += 1
            if self.calls == 1:
                dates = pd.date_range(start_date, end_date, freq="D")
                return {s: pd.DataFrame({"adj_close": [100.0] * len(dates), "volume": [1000] * len(dates)}, index=dates) for s in symbols}
            if self.calls == 2:
                # Overlapping anchor has 2:1 restatement
                dates = pd.date_range(start_date, end_date, freq="D")
                return {s: pd.DataFrame({"adj_close": [50.0] * len(dates), "volume": [2000] * len(dates)}, index=dates) for s in symbols}
            # Phase 2b full refresh returns empty
            return {}

    upstream = RestatementThenEmptyRepo()
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)
    cached.get_prices(["SPLIT.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 5))

    with caplog.at_level(logging.WARNING, logger="nifty_quant.infrastructure.data.cached_price_repository"):
        res = cached.get_prices(["SPLIT.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 10))

    assert "Full refresh returned empty data for restated symbol SPLIT.NS" in caplog.text
    # Existing cached data is retained
    assert float(res["SPLIT.NS"].loc["2023-01-01", "adj_close"]) == 100.0


def test_force_refresh_logs_warning_when_upstream_returns_empty(tmp_path: Path, caplog):
    import logging

    upstream = Mock(spec=PriceRepository)
    upstream.get_prices.return_value = {}
    cached = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path, force_refresh=True)

    with caplog.at_level(logging.WARNING, logger="nifty_quant.infrastructure.data.cached_price_repository"):
        res = cached.get_prices(["EMPTY.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 5))

    assert res == {}
    assert "Force refresh returned empty data for EMPTY.NS" in caplog.text


def test_intraday_partial_bar_does_not_trigger_false_full_refresh(tmp_path: Path, monkeypatch):
    import datetime as dt
    from datetime import timedelta
    import nifty_quant.infrastructure.data.cached_price_repository as cpr

    class FakeDate(dt.date):
        _today = date(2026, 12, 28)

        @classmethod
        def today(cls):
            return cls._today

    class IntradayUpstream(PriceRepository):
        def __init__(self) -> None:
            self.calls: list[tuple[date, date | None]] = []
            self.intraday = True

        def get_prices(self, symbols, start_date, end_date=None):
            self.calls.append((start_date, end_date))
            end = end_date or FakeDate._today
            idx = pd.bdate_range(start_date, end)
            vals = [100.0 + (d - pd.Timestamp("2026-01-01")).days * 0.1 for d in idx]
            df = pd.DataFrame({"adj_close": vals, "volume": [1000] * len(idx)}, index=idx)
            if self.intraday and pd.Timestamp(FakeDate._today) in df.index:
                df.loc[pd.Timestamp(FakeDate._today), "adj_close"] *= 0.99
            return {s: df for s in symbols}

    monkeypatch.setattr(cpr, "date", FakeDate)
    upstream = IntradayUpstream()
    cache_dir = tmp_path / "cache"

    # Cold load on Dec 28 while market is open (saves intraday bar for Dec 28)
    repo = CachedPriceRepository(upstream=upstream, cache_dir=cache_dir, tail_recheck_seconds=0)
    repo.get_prices(["AAA.NS"], start_date=date(2026, 1, 1), end_date=None)

    # Next day, Dec 28 closes 1% higher than the saved intraday bar
    FakeDate._today = date(2026, 12, 29)
    upstream.intraday = False
    upstream.calls.clear()

    repo_next = CachedPriceRepository(upstream=upstream, cache_dir=cache_dir, tail_recheck_seconds=0)
    res = repo_next.get_prices(["AAA.NS"], start_date=date(2026, 1, 1), end_date=None)

    # Must NOT trigger a full-span refresh back to 2026-01-01; only incremental fetch from confirmed anchor
    assert len(upstream.calls) == 1
    assert upstream.calls[0][0] >= date(2026, 12, 24)
    assert upstream.calls[0][1] == date(2026, 12, 29)
    # Dec 28 bar is updated cleanly to the settled close
    expected_dec28 = 100.0 + (pd.Timestamp("2026-12-28") - pd.Timestamp("2026-01-01")).days * 0.1
    assert float(res["AAA.NS"].loc["2026-12-28", "adj_close"]) == pytest.approx(expected_dec28)

    # Anchor selection ignores unconfirmed Dec 29 intraday bar
    dec29_repo = CachedPriceRepository(upstream=upstream, cache_dir=cache_dir, tail_recheck_seconds=0)
    existing = dec29_repo.store.read("AAA.NS")
    covered = dec29_repo.registry.get_intervals("AAA.NS")
    from nifty_quant.infrastructure.data.date_intervals import DateInterval

    anchor_iv = dec29_repo._expand_gap_with_anchor(
        DateInterval(date(2026, 12, 29), date(2026, 12, 30)),
        existing,
        covered_intervals=covered,
        today=date(2026, 12, 29),
    )
    assert anchor_iv.start < date(2026, 12, 29)
    assert anchor_iv.start == date(2026, 12, 28)
    assert (date(2026, 12, 29) - timedelta(days=1)) == date(2026, 12, 28)


def test_cold_symbol_empty_in_mixed_batch_not_poisoned_in_tail_checks(tmp_path: Path):
    from datetime import timedelta

    today = date.today()
    start = today - timedelta(days=365 * 3)

    class FlakyColdBatchRepo(PriceRepository):
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def get_prices(self, symbols, start_date, end_date=None):
            self.calls.append(list(symbols))
            end = end_date or today
            idx = pd.bdate_range(start_date, end)
            out = {}
            for s in symbols:
                if s == "GOOD.NS":
                    out[s] = pd.DataFrame({"adj_close": [100.0] * len(idx), "volume": [1000] * len(idx)}, index=idx)
                elif s == "COLD.NS" and len(self.calls) >= 2:
                    out[s] = pd.DataFrame({"adj_close": [50.0] * len(idx), "volume": [500] * len(idx)}, index=idx)
            return out

    upstream = FlakyColdBatchRepo()
    repo1 = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)
    repo1.get_prices(["GOOD.NS", "COLD.NS"], start_date=start, end_date=today)

    # Second call immediately afterward MUST retry COLD.NS (not suppress it for 15 minutes)
    repo2 = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)
    res2 = repo2.get_prices(["GOOD.NS", "COLD.NS"], start_date=start, end_date=today)

    assert "COLD.NS" in res2
    assert any("COLD.NS" in c for c in upstream.calls[1:])


def test_cached_repo_skips_unavailable_symbols_without_cache_miss(tmp_path: Path, caplog):
    import logging

    upstream = DummyPriceRepo()
    cached = CachedPriceRepository(
        upstream=upstream,
        cache_dir=tmp_path,
        unavailable_symbols={"HDFC.NS": "merged"},
    )
    with caplog.at_level(logging.INFO, logger="nifty_quant.infrastructure.data.cached_price_repository"):
        res = cached.get_prices(["HDFC.NS"], start_date=date(2023, 1, 1), end_date=date(2023, 1, 10))

    assert res == {}
    assert upstream.call_history == []
    assert "Cache miss" not in caplog.text


def test_cached_repo_concurrent_access_is_thread_safe(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    upstream = DummyPriceRepo()
    symbols = [f"SYM{i}.NS" for i in range(12)]

    def worker(sym: str) -> int:
        repo = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)
        res = repo.get_prices([sym], start_date=date(2023, 1, 1), end_date=date(2023, 1, 10))
        return len(res[sym])

    with ThreadPoolExecutor(max_workers=6) as ex:
        counts = list(ex.map(worker, symbols))

    assert counts == [10] * len(symbols)
    reader = CachedPriceRepository(upstream=upstream, cache_dir=tmp_path)
    assert set(reader.registry._symbol_intervals.keys()) == set(symbols)
