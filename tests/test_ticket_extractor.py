"""Tests for nifty_ticker/ticket_extractor.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import pytest
import yaml

from nifty_ticker import ticket_extractor


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        text: str = "",
        json_data: Any = None,
        json_error: Exception | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self._json_data = json_data
        self._json_error = json_error
        self.headers = headers or {"Content-Type": "application/json; charset=utf-8"}

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        if self._json_data is not None:
            return self._json_data
        return json.loads(self.text)


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def get(self, url: str, headers: dict[str, str] | None = None, timeout: float = 15.0) -> _FakeResponse:
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


def _make_eq_rows(count: int = 50, extra_rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows = [
        {"symbol": f"SYM{i:02d}", "series": "EQ", "lastPrice": 100.0 + i}
        for i in range(1, count + 1)
    ]
    if extra_rows:
        rows.extend(extra_rows)
    return rows


def test_import_has_no_cwd_side_effects(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        f"import sys; sys.path.insert(0, {str(repo_root)!r}); "
        "import nifty_ticker.ticket_extractor as te; "
        "print(te.OUTPUT_DIR)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    expected_dir = repo_root / "nifty_ticker" / "nifty_snapshots"
    assert Path(proc.stdout.strip()) == expected_dir
    assert not (tmp_path / "nifty_snapshots").exists()
    assert list(tmp_path.iterdir()) == []


def test_fetch_nifty50_valid_with_summary_row(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _make_eq_rows(
        50,
        extra_rows=[{"symbol": "NIFTY 50", "series": "INDEX", "lastPrice": 24000.0}],
    )
    session = _FakeSession(
        [
            _FakeResponse(200, text="<html>home</html>", headers={"Content-Type": "text/html"}),
            _FakeResponse(200, text="<html>warmup</html>", headers={"Content-Type": "text/html"}),
            _FakeResponse(200, text='{"data": [...]}', json_data={"data": rows}),
        ]
    )
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": session)

    df, yahoo_symbols = ticket_extractor.fetch_nifty50(max_attempts=1, retry_delay_seconds=0)

    assert len(df) == 50
    assert len(yahoo_symbols) == 50
    assert yahoo_symbols[0] == "SYM01.NS"
    assert yahoo_symbols[-1] == "SYM50.NS"
    assert "NIFTY 50.NS" not in yahoo_symbols
    assert session.closed is True

    assert len(session.calls) == 3
    for call in session.calls:
        headers = call["headers"]
        assert headers is not None
        assert "Accept" in headers
        assert "Accept-Language" in headers
        assert "Referer" in headers


def test_fetch_nifty50_warmup_403_raises_clear_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession(
        [_FakeResponse(403, text="Forbidden", headers={"Content-Type": "text/html"})]
    )
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": session)

    with pytest.raises(RuntimeError, match=r"warmup.*403"):
        ticket_extractor.fetch_nifty50(max_attempts=2, retry_delay_seconds=0)
    assert len(session.calls) == 1


def test_fetch_nifty50_retries_transient_503(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _make_eq_rows(50)
    sessions = [
        _FakeSession(
            [
                _FakeResponse(200, text="ok"),
                _FakeResponse(200, text="ok"),
                _FakeResponse(503, text="Service Unavailable"),
            ]
        ),
        _FakeSession(
            [
                _FakeResponse(200, text="ok"),
                _FakeResponse(200, text="ok"),
                _FakeResponse(200, text='{"data": [...]}', json_data={"data": rows}),
            ]
        ),
    ]
    it = iter(sessions)
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": next(it))

    df, yahoo_symbols = ticket_extractor.fetch_nifty50(max_attempts=2, retry_delay_seconds=0)
    assert len(df) == 50
    assert len(yahoo_symbols) == 50
    assert all(s.closed for s in sessions)


def test_fetch_nifty50_html_challenge_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession(
        [
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="ok"),
            _FakeResponse(
                200,
                text="<html><title>Access Denied</title></html>",
                headers={"Content-Type": "text/html; charset=utf-8"},
            ),
        ]
    )
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": session)

    with pytest.raises(ValueError, match=r"Content-Type: text/html.*HTML challenge"):
        ticket_extractor.fetch_nifty50(max_attempts=1, retry_delay_seconds=0)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"items": []}, "missing required 'data' key"),
        ({"data": []}, "non-empty list"),
        ({"data": [{"symbol": "SYM01"}]}, "missing required 'series' column"),
    ],
)
def test_fetch_nifty50_invalid_payload_shapes(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
    match: str,
) -> None:
    session = _FakeSession(
        [
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="{}", json_data=payload),
        ]
    )
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": session)

    with pytest.raises(ValueError, match=match):
        ticket_extractor.fetch_nifty50(max_attempts=1, retry_delay_seconds=0)


def test_fetch_nifty50_series_mismatch_reports_count_and_breakdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _make_eq_rows(49, extra_rows=[{"symbol": "SYM50", "series": "BE"}])
    session = _FakeSession(
        [
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="{}", json_data={"data": rows}),
        ]
    )
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": session)

    with pytest.raises(ValueError, match=r"Expected 50 EQ constituents, got 49.*'EQ': 49.*'BE': 1"):
        ticket_extractor.fetch_nifty50(max_attempts=1, retry_delay_seconds=0)


def test_fetch_nifty50_duplicate_symbol_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _make_eq_rows(49, extra_rows=[{"symbol": "SYM01", "series": "EQ"}])
    session = _FakeSession(
        [
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="ok"),
            _FakeResponse(200, text="{}", json_data={"data": rows}),
        ]
    )
    monkeypatch.setattr(ticket_extractor.requests, "Session", lambda impersonate="chrome120": session)

    with pytest.raises(ValueError, match=r"duplicate symbols.*SYM01"):
        ticket_extractor.fetch_nifty50(max_attempts=1, retry_delay_seconds=0)


def test_save_snapshot_atomic_utf8(tmp_path: Path) -> None:
    target_dir = tmp_path / "nested" / "snapshots"
    df = pd.DataFrame(
        [
            {"symbol": "INFY", "series": "EQ", "note": "₹1500"},
            {"symbol": "TCS", "series": "EQ", "note": "₹3800"},
        ]
    )
    yahoo_symbols = ["INFY.NS", "TCS.NS"]

    csv_path, yaml_path = ticket_extractor.save_snapshot(df, yahoo_symbols, output_dir=target_dir)

    assert csv_path.exists()
    assert yaml_path.exists()
    assert csv_path.parent == target_dir
    assert yaml_path.parent == target_dir
    assert not list(target_dir.glob("*.tmp"))

    # Timestamp format YYYYMMDD_HHMMSS
    stem = yaml_path.stem
    assert stem.startswith("nifty50_")
    assert len(stem.removeprefix("nifty50_")) == 15

    loaded_df = pd.read_csv(csv_path, encoding="utf-8")
    assert loaded_df["note"].tolist() == ["₹1500", "₹3800"]

    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_data = yaml.safe_load(yaml_text)
    assert list(yaml_data.keys()) == ["name", "timestamp", "symbols"]
    assert yaml_data["name"] == "nifty50"
    assert yaml_data["symbols"] == yahoo_symbols


def test_sync_snapshot_to_timeline_noop_and_diff(tmp_path: Path) -> None:
    baseline = [f"SYM{i:02d}.NS" for i in range(1, 51)]
    timeline_path = tmp_path / "timeline.json"
    timeline_data = {
        "name": "nifty50",
        "baseline_date": "2026-03-15",
        "baseline_constituents": baseline,
        "reconstitutions": [],
    }
    original_text = json.dumps(timeline_data, indent=2) + "\n"
    timeline_path.write_text(original_text, encoding="utf-8")

    # No-op: identical constituent set leaves file untouched
    noop_result = ticket_extractor.sync_snapshot_to_timeline(
        yahoo_symbols=list(reversed(baseline)),
        effective_date="2026-09-30",
        timeline_path=timeline_path,
    )
    assert noop_result == {"changed": False, "added": [], "removed": []}
    assert timeline_path.read_text(encoding="utf-8") == original_text

    # Diff: replace SYM50.NS with NEWCO.NS
    updated_symbols = baseline[:-1] + ["NEWCO.NS"]
    diff_result = ticket_extractor.sync_snapshot_to_timeline(
        yahoo_symbols=updated_symbols,
        effective_date="2026-09-30",
        timeline_path=timeline_path,
        reason="Semi-annual review",
    )
    assert diff_result == {
        "changed": True,
        "added": ["NEWCO.NS"],
        "removed": ["SYM50.NS"],
    }

    written = json.loads(timeline_path.read_text(encoding="utf-8"))
    assert len(written["reconstitutions"]) == 1
    assert written["reconstitutions"][0] == {
        "effective_date": "2026-09-30",
        "added": ["NEWCO.NS"],
        "removed": ["SYM50.NS"],
        "reason": "Semi-annual review",
    }
    assert not list(tmp_path.glob("*.tmp"))
