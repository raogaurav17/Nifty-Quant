from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd
import pytest

from nifty_quant.domain.universe.dynamic_universe import DynamicUniverseProvider, _normalize_date
from nifty_quant.domain.universe.factory import build_universe
from nifty_quant.interfaces.universe_provider import UniverseProvider


TIMELINE_PATH = Path(__file__).resolve().parents[2] / "conf" / "universe" / "nifty50_timeline.json"


@pytest.fixture
def dynamic_universe():
    return DynamicUniverseProvider(timeline_source=TIMELINE_PATH)


def test_baseline_constituents_count(dynamic_universe):
    constituents = dynamic_universe.get_constituents(date(2026, 3, 15))
    assert len(constituents) == 50
    assert "TRENT.NS" in constituents
    assert "BEL.NS" in constituents
    assert "JIOFIN.NS" in constituents


def test_constituents_pre_and_post_sept_2024(dynamic_universe):
    # After Sept 30, 2024: Trent & BEL are in; Divi's & LTIM are out
    post_rebalance = dynamic_universe.get_constituents(date(2024, 10, 15))
    assert len(post_rebalance) == 50
    assert "TRENT.NS" in post_rebalance
    assert "BEL.NS" in post_rebalance
    assert "DIVISLAB.NS" not in post_rebalance
    assert "LTIM.NS" not in post_rebalance

    # Before Sept 30, 2024: Divi's & LTIM were in; Trent & BEL were NOT
    pre_rebalance = dynamic_universe.get_constituents(date(2024, 8, 15))
    assert len(pre_rebalance) == 50
    assert "DIVISLAB.NS" in pre_rebalance
    assert "LTIM.NS" in pre_rebalance
    assert "TRENT.NS" not in pre_rebalance
    assert "BEL.NS" not in pre_rebalance


def test_hdfc_merger_reconstitution_july_2023(dynamic_universe):
    # Prior to July 13, 2023: HDFC was in; LTIM was not
    pre_merger = dynamic_universe.get_constituents(date(2023, 6, 1))
    assert len(pre_merger) == 50
    assert "HDFC.NS" in pre_merger
    assert "LTIM.NS" not in pre_merger

    # After July 13, 2023: LTIM entered; HDFC exited
    post_merger = dynamic_universe.get_constituents(date(2023, 8, 1))
    assert len(post_merger) == 50
    assert "LTIM.NS" in post_merger
    assert "HDFC.NS" not in post_merger


def test_all_historical_reconstitutions_maintain_exact_50_stocks(dynamic_universe):
    # Test every single event effective date and days before/after
    events = dynamic_universe.get_events()
    assert len(events) >= 10

    for event in events:
        eff_dt = date.fromisoformat(event["effective_date"])
        # Exactly on effective date
        assert len(dynamic_universe.get_constituents(eff_dt)) == 50
        # Check added symbols are present
        for added_sym in event["added"]:
            assert added_sym in dynamic_universe.get_constituents(eff_dt)
        # Check removed symbols are NOT present
        for rem_sym in event["removed"]:
            assert rem_sym not in dynamic_universe.get_constituents(eff_dt)


def test_get_all_symbols_union(dynamic_universe):
    all_symbols = dynamic_universe.get_all_symbols(date(2020, 1, 1), date(2026, 3, 15))
    # Should include current 50 + past constituents (e.g. HDFC, DIVISLAB, YESBANK, IOC, GAIL, etc.)
    assert len(all_symbols) > 50
    assert "HDFC.NS" in all_symbols
    assert "IOC.NS" in all_symbols
    assert "GAIL.NS" in all_symbols
    assert "YESBANK.NS" in all_symbols
    assert "TRENT.NS" in all_symbols


def test_factory_build_universe():
    dynamic_uni = build_universe({
        "name": "nifty50_dynamic",
        "timeline_file": str(TIMELINE_PATH),
    })
    assert isinstance(dynamic_uni, DynamicUniverseProvider)
    assert dynamic_uni.is_dynamic
    assert len(dynamic_uni.get_constituents(date(2026, 3, 15))) == 50


def test_sept_2026_reconstitution(dynamic_universe):
    pre = dynamic_universe.get_constituents(date(2026, 9, 29))
    on_date = dynamic_universe.get_constituents(date(2026, 9, 30))
    post = dynamic_universe.get_constituents(date(2026, 10, 1))

    assert len(pre) == 50
    assert "WIPRO.NS" in pre
    assert "BSE.NS" not in pre

    for snapshot in (on_date, post):
        assert len(snapshot) == 50
        assert "BSE.NS" in snapshot
        assert "WIPRO.NS" not in snapshot


def test_corrected_reconstitution_dates(dynamic_universe):
    # March 2020 Yes Bank replacement effective 2020-03-19
    pre_2020 = dynamic_universe.get_constituents(date(2020, 3, 18))
    on_2020 = dynamic_universe.get_constituents(date(2020, 3, 19))
    assert "YESBANK.NS" in pre_2020
    assert "SHREECEM.NS" not in pre_2020
    assert "SHREECEM.NS" in on_2020
    assert "YESBANK.NS" not in on_2020

    # March 2025 semi-annual review effective 2025-03-28
    pre_2025 = dynamic_universe.get_constituents(date(2025, 3, 27))
    on_2025 = dynamic_universe.get_constituents(date(2025, 3, 28))
    assert {"BPCL.NS", "BRITANNIA.NS"}.issubset(pre_2025)
    assert {"ETERNAL.NS", "JIOFIN.NS"}.isdisjoint(pre_2025)
    assert {"ETERNAL.NS", "JIOFIN.NS"}.issubset(on_2025)
    assert {"BPCL.NS", "BRITANNIA.NS"}.isdisjoint(on_2025)


def test_get_all_symbols_exact_boundaries(dynamic_universe):
    for event in dynamic_universe.get_events():
        eff_dt = date.fromisoformat(event["effective_date"])
        syms_on_day = dynamic_universe.get_all_symbols(eff_dt, eff_dt)
        assert len(syms_on_day) == 50
        assert set(event["added"]).issubset(syms_on_day)
        assert set(event["removed"]).isdisjoint(syms_on_day)

    span_syms = dynamic_universe.get_all_symbols(date(2019, 3, 29), date(2026, 12, 25))
    assert "HINDPETRO.NS" not in span_syms
    assert {"BRITANNIA.NS", "WIPRO.NS", "BSE.NS"}.issubset(span_syms)

    assert dynamic_universe.get_all_symbols(date(2025, 1, 2), date(2025, 1, 1)) == []


def test_cwd_independent_loading(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provider = DynamicUniverseProvider(timeline_source="conf/universe/nifty50_timeline.json")
    assert len(provider.get_constituents(date(2026, 3, 15))) == 50

    from_factory = build_universe({"name": "nifty50"})
    assert len(from_factory.get_constituents(date(2026, 9, 30))) == 50
    assert "BSE.NS" in from_factory.get_constituents(date(2026, 9, 30))


def test_symbol_aliases_and_default_interface(dynamic_universe):
    aliases = dynamic_universe.symbol_aliases
    assert aliases == {
        "LTIM.NS": "LTM.NS",
        "IBULHSGFIN.NS": "SAMMAANCAP.NS",
    }
    aliases["FAKE.NS"] = "OTHER.NS"
    assert "FAKE.NS" not in dynamic_universe.symbol_aliases

    class _DummyProvider(UniverseProvider):
        @property
        def name(self) -> str:
            return "dummy"

        @property
        def is_dynamic(self) -> bool:
            return False

        def get_constituents(self, as_of):
            return []

        def get_all_symbols(self, start_date, end_date=None):
            return []

    assert _DummyProvider().symbol_aliases == {}


def test_tz_aware_normalize_date_uses_ist(dynamic_universe):
    # 2025-03-27 20:00 UTC == 2025-03-28 01:30 IST
    utc_dt = datetime(2025, 3, 27, 20, 0, tzinfo=timezone.utc)
    utc_ts = pd.Timestamp("2025-03-27T20:00:00Z")
    assert _normalize_date(utc_dt) == date(2025, 3, 28)
    assert _normalize_date(utc_ts) == date(2025, 3, 28)
    assert "ETERNAL.NS" in dynamic_universe.get_constituents(utc_ts)
    assert "BPCL.NS" not in dynamic_universe.get_constituents(utc_ts)


def test_build_intervals_validation_errors():
    # Duplicate effective_date
    with pytest.raises(ValueError, match="Duplicate"):
        DynamicUniverseProvider({
            "baseline_date": "2025-01-10",
            "baseline_constituents": ["A", "B"],
            "reconstitutions": [
                {"effective_date": "2025-01-05", "added": ["B"], "removed": ["C"]},
                {"effective_date": "2025-01-05", "added": ["A"], "removed": ["D"]},
            ],
        })

    # Overlapping added and removed
    with pytest.raises(ValueError, match="overlapping"):
        DynamicUniverseProvider({
            "baseline_date": "2025-01-10",
            "baseline_constituents": ["A", "B"],
            "reconstitutions": [
                {"effective_date": "2025-01-05", "added": ["B"], "removed": ["B"]},
            ],
        })

    # Invalid backward remove (removed symbol still present in baseline)
    with pytest.raises(ValueError, match="still present"):
        DynamicUniverseProvider({
            "baseline_date": "2025-01-10",
            "baseline_constituents": ["A", "B"],
            "reconstitutions": [
                {"effective_date": "2025-01-05", "added": ["B"], "removed": ["A"]},
            ],
        })

    # Invalid backward add (added symbol missing from baseline)
    with pytest.raises(ValueError, match="not present in post-event set"):
        DynamicUniverseProvider({
            "baseline_date": "2025-01-10",
            "baseline_constituents": ["A", "B"],
            "reconstitutions": [
                {"effective_date": "2025-01-05", "added": ["Z"], "removed": ["C"]},
            ],
        })

    # Invalid forward remove (removed symbol missing from baseline)
    with pytest.raises(ValueError, match="not present in pre-event set"):
        DynamicUniverseProvider({
            "baseline_date": "2025-01-10",
            "baseline_constituents": ["A", "B"],
            "reconstitutions": [
                {"effective_date": "2025-01-15", "added": ["C"], "removed": ["Z"]},
            ],
        })

    # Invalid forward add (added symbol already in baseline)
    with pytest.raises(ValueError, match="already present"):
        DynamicUniverseProvider({
            "baseline_date": "2025-01-10",
            "baseline_constituents": ["A", "B"],
            "reconstitutions": [
                {"effective_date": "2025-01-15", "added": ["A"], "removed": ["B"]},
            ],
        })


def test_event_on_baseline_date_preserved():
    provider = DynamicUniverseProvider({
        "baseline_date": "2025-01-10",
        "baseline_constituents": ["A", "B"],
        "reconstitutions": [
            {"effective_date": "2025-01-10", "added": ["B"], "removed": ["C"]},
        ],
    })
    assert provider.get_constituents(date(2025, 1, 9)) == ["A", "C"]
    assert provider.get_constituents(date(2025, 1, 10)) == ["A", "B"]
    assert provider.get_all_symbols(date(2025, 1, 10), date(2025, 1, 10)) == ["A", "B"]
    assert provider._interval_dates == [date.min, date(2025, 1, 10)]


def test_get_symbol_windows(dynamic_universe):
    windows = dynamic_universe.get_symbol_windows(date(2019, 1, 1), date(2026, 12, 25))
    assert windows["BRITANNIA.NS"] == [(date(2019, 3, 29), date(2025, 3, 27))]
    assert windows["HINDPETRO.NS"] == [(date(2019, 1, 1), date(2019, 3, 28))]
    assert windows["WIPRO.NS"] == [(date(2019, 1, 1), date(2026, 9, 29))]
    assert windows["BSE.NS"] == [(date(2026, 9, 30), date(2026, 12, 25))]

    trimmed = dynamic_universe.get_symbol_windows(date(2019, 3, 29), date(2026, 12, 25))
    assert "HINDPETRO.NS" not in trimmed
    assert dynamic_universe.get_symbol_windows(date(2025, 2, 1), date(2025, 1, 1)) == {}

    # Re-entry produces multiple disjoint windows
    reentry = DynamicUniverseProvider({
        "baseline_date": "2025-03-01",
        "baseline_constituents": ["A", "B"],
        "reconstitutions": [
            {"effective_date": "2025-01-10", "added": ["C"], "removed": ["A"]},
            {"effective_date": "2025-02-01", "added": ["A"], "removed": ["C"]},
        ],
    })
    reentry_windows = reentry.get_symbol_windows(date(2025, 1, 1), date(2025, 3, 1))
    assert reentry_windows["A"] == [
        (date(2025, 1, 1), date(2025, 1, 9)),
        (date(2025, 2, 1), date(2025, 3, 1)),
    ]
    assert reentry_windows["C"] == [(date(2025, 1, 10), date(2025, 1, 31))]
    assert reentry_windows["B"] == [(date(2025, 1, 1), date(2025, 3, 1))]
