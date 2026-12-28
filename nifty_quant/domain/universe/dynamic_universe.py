"""Time-aware dynamic universe provider for survivorship bias-free backtesting."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from nifty_quant.interfaces.universe_provider import UniverseProvider

_IST = ZoneInfo("Asia/Kolkata")


def _normalize_date(dt: date | datetime | pd.Timestamp | str) -> date:
    """Normalize various date-like representations to a standard IST date."""
    if isinstance(dt, str):
        return datetime.strptime(dt[:10], "%Y-%m-%d").date()
    if isinstance(dt, pd.Timestamp):
        if dt.tzinfo is not None:
            return dt.tz_convert(_IST).date()
        return dt.date()
    if isinstance(dt, datetime):
        if dt.tzinfo is not None:
            return dt.astimezone(_IST).date()
        return dt.date()
    return dt


class DynamicUniverseProvider(UniverseProvider):
    """Reconstructs exact index constituents across time without survivorship bias."""

    def __init__(
        self,
        timeline_source: str | Path | dict[str, Any],
        name: str = "nifty50_dynamic",
    ) -> None:
        self._name = name
        if isinstance(timeline_source, (str, Path)):
            path = Path(timeline_source)
            if not path.is_absolute():
                cwd_path = Path.cwd() / path
                if cwd_path.exists():
                    path = cwd_path
                else:
                    repo_path = Path(__file__).resolve().parents[3] / path
                    path = repo_path if repo_path.exists() else cwd_path
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = timeline_source

        raw_aliases = data.get("symbol_aliases", {})
        self._symbol_aliases: dict[str, str] = (
            {str(k): str(v) for k, v in raw_aliases.items()} if raw_aliases else {}
        )
        raw_unavailable = data.get("unavailable_symbols", {})
        self._unavailable_symbols: dict[str, str] = (
            {str(k): str(v) for k, v in raw_unavailable.items()} if raw_unavailable else {}
        )

        self._baseline_date = _normalize_date(data.get("baseline_date", "2026-03-15"))
        self._baseline_constituents = set(data.get("baseline_constituents", []))
        if not self._baseline_constituents:
            raise ValueError("Timeline baseline_constituents cannot be empty.")

        raw_events = data.get("reconstitutions", [])
        # Sort events chronologically ascending
        self._events: list[dict[str, Any]] = sorted(
            raw_events,
            key=lambda e: _normalize_date(e["effective_date"]),
        )

        # Build chronological interval periods: list of (effective_date, set_of_constituents)
        self._interval_dates: list[date] = []
        self._interval_constituents: list[list[str]] = []
        self._build_intervals()

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_dynamic(self) -> bool:
        return True

    @property
    def earliest_verified_date(self) -> date:
        """Earliest reconstitution effective date (or baseline date if no events)."""
        if self._events:
            return _normalize_date(self._events[0]["effective_date"])
        return self._baseline_date

    @property
    def symbol_aliases(self) -> dict[str, str]:
        """Return a shallow copy of historical-to-current symbol aliases."""
        return dict(self._symbol_aliases)

    @property
    def unavailable_symbols(self) -> dict[str, str]:
        """Return historical constituents known to have no provider data, with reasons."""
        return dict(self._unavailable_symbols)

    def _build_intervals(self) -> None:
        """Pre-compute and validate the constituent set for every historical interval."""
        seen_dates: set[date] = set()
        for event in self._events:
            eff_dt = _normalize_date(event["effective_date"])
            if eff_dt in seen_dates:
                raise ValueError(f"Duplicate reconstitution effective_date: {eff_dt.isoformat()}")
            seen_dates.add(eff_dt)
            added = set(event.get("added", []))
            removed = set(event.get("removed", []))
            overlap = added & removed
            if overlap:
                raise ValueError(
                    f"Reconstitution on {eff_dt.isoformat()} has overlapping added/removed symbols: {sorted(overlap)}"
                )

        # Start backward from baseline constituents
        # For any event occurring before or at baseline:
        # Step backwards from baseline to determine constituents before each event
        current_set = set(self._baseline_constituents)

        # Separate events into those <= baseline_date and those > baseline_date
        past_events = [e for e in self._events if _normalize_date(e["effective_date"]) <= self._baseline_date]
        future_events = [e for e in self._events if _normalize_date(e["effective_date"]) > self._baseline_date]

        # Milestone states: date -> constituent set starting ON that date
        milestones: dict[date, set[str]] = {}

        # Past events in reverse order: before event E, constituent set had E.removed IN and E.added OUT
        for event in reversed(past_events):
            eff_dt = _normalize_date(event["effective_date"])
            added = set(event.get("added", []))
            removed = set(event.get("removed", []))
            if not added.issubset(current_set):
                missing = sorted(added - current_set)
                raise ValueError(
                    f"Invalid reconstitution on {eff_dt.isoformat()}: added symbols not present in post-event set: {missing}"
                )
            if not removed.isdisjoint(current_set):
                present = sorted(removed & current_set)
                raise ValueError(
                    f"Invalid reconstitution on {eff_dt.isoformat()}: removed symbols still present in post-event set: {present}"
                )
            milestones[eff_dt] = set(current_set)
            # Revert changes to find state before eff_dt
            current_set = (current_set - added) | removed

        # State prior to the earliest event
        milestones[date.min] = set(current_set)

        # Avoid overwriting an event on baseline_date and avoid redundant no-op milestones
        if self._baseline_date not in milestones:
            latest_past_dt = max(d for d in milestones if d <= self._baseline_date)
            if milestones[latest_past_dt] != self._baseline_constituents:
                milestones[self._baseline_date] = set(self._baseline_constituents)

        # Future events after baseline
        current_fwd = set(self._baseline_constituents)
        for event in future_events:
            eff_dt = _normalize_date(event["effective_date"])
            added = set(event.get("added", []))
            removed = set(event.get("removed", []))
            if not removed.issubset(current_fwd):
                missing = sorted(removed - current_fwd)
                raise ValueError(
                    f"Invalid reconstitution on {eff_dt.isoformat()}: removed symbols not present in pre-event set: {missing}"
                )
            if not added.isdisjoint(current_fwd):
                present = sorted(added & current_fwd)
                raise ValueError(
                    f"Invalid reconstitution on {eff_dt.isoformat()}: added symbols already present in pre-event set: {present}"
                )
            current_fwd = (current_fwd - removed) | added
            milestones[eff_dt] = set(current_fwd)

        # Sort milestones chronologically
        sorted_dates = sorted(milestones.keys())
        self._interval_dates = sorted_dates
        self._interval_constituents = [sorted(list(milestones[d])) for d in sorted_dates]

    def get_constituents(self, as_of: date | pd.Timestamp) -> list[str]:
        """Return the active universe constituent symbols as of a given date."""
        target_date = _normalize_date(as_of)
        # Find rightmost date <= target_date
        idx = bisect_right(self._interval_dates, target_date) - 1
        if idx < 0:
            idx = 0
        return list(self._interval_constituents[idx])

    def get_all_symbols(
        self,
        start_date: date | pd.Timestamp,
        end_date: date | pd.Timestamp | None = None,
    ) -> list[str]:
        """Return union of all symbols that were active at any point in [start_date, end_date]."""
        start = _normalize_date(start_date)
        end = _normalize_date(end_date) if end_date is not None else date.max
        if start > end:
            return []

        all_syms: set[str] = set()
        for i, interval_dt in enumerate(self._interval_dates):
            # Check if half-open interval [interval_dt, next_dt) overlaps inclusive [start, end]
            next_dt = self._interval_dates[i + 1] if i + 1 < len(self._interval_dates) else date.max
            if interval_dt <= end and next_dt > start:
                all_syms.update(self._interval_constituents[i])

        return sorted(list(all_syms))

    def get_symbol_windows(
        self,
        start_date: date | pd.Timestamp,
        end_date: date | pd.Timestamp | None = None,
    ) -> dict[str, list[tuple[date, date]]]:
        """Return merged inclusive (in_date, out_date) membership windows within [start_date, end_date]."""
        start = _normalize_date(start_date)
        end = _normalize_date(end_date) if end_date is not None else date.max
        if start > end:
            return {}

        windows: dict[str, list[tuple[date, date]]] = {}
        for i, interval_dt in enumerate(self._interval_dates):
            next_dt = self._interval_dates[i + 1] if i + 1 < len(self._interval_dates) else None
            win_start = max(interval_dt, start)
            win_end = end if next_dt is None else min(end, next_dt - timedelta(days=1))
            if win_start > win_end:
                continue

            for sym in self._interval_constituents[i]:
                sym_windows = windows.get(sym)
                if sym_windows is None:
                    windows[sym] = [(win_start, win_end)]
                else:
                    prev_in, prev_out = sym_windows[-1]
                    if prev_out < date.max and prev_out + timedelta(days=1) == win_start:
                        sym_windows[-1] = (prev_in, win_end)
                    else:
                        sym_windows.append((win_start, win_end))

        return dict(sorted(windows.items()))

    def get_events(
        self,
        start_date: date | pd.Timestamp | None = None,
        end_date: date | pd.Timestamp | None = None,
    ) -> list[dict[str, Any]]:
        """Return reconstitution events that occurred within the date interval."""
        start = _normalize_date(start_date) if start_date is not None else date.min
        end = _normalize_date(end_date) if end_date is not None else date.max

        filtered = []
        for e in self._events:
            eff_dt = _normalize_date(e["effective_date"])
            if start <= eff_dt <= end:
                filtered.append(dict(e))
        return filtered
