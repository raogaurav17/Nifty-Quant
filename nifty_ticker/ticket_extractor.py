"""Constituent extractor utility for fetching latest NIFTY 50 tickers from NSE."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

from curl_cffi import requests
import pandas as pd
import yaml

OUTPUT_DIR = Path(__file__).resolve().parent / "nifty_snapshots"
DEFAULT_TIMELINE_PATH = (
    Path(__file__).resolve().parents[1] / "conf" / "universe" / "nifty50_timeline.json"
)

NSE_HOME_URL = "https://www.nseindia.com"
NSE_WARMUP_URL = "https://www.nseindia.com/market-data/live-equity-market"
NSE_URL = "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%2050"

BROWSER_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{NSE_HOME_URL}/",
}
API_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_WARMUP_URL,
}

TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
EXPECTED_CONSTITUENT_COUNT = 50


def _get_content_type(response: Any) -> str:
    """Return response Content-Type header value if present."""
    headers = getattr(response, "headers", None) or {}
    for key, value in headers.items():
        if str(key).lower() == "content-type":
            return str(value)
    return "unknown"


def _atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically via a temporary file in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _parse_and_validate_payload(response: Any) -> tuple[pd.DataFrame, list[str]]:
    """Decode and strictly validate an NSE NIFTY 50 API response."""
    content_type = _get_content_type(response)
    body = getattr(response, "text", "") or ""
    if not body.strip():
        raise ValueError(
            f"NSE returned an empty response (status {response.status_code}, "
            f"Content-Type: {content_type}). "
            "Try running again — the site may have rate-limited this IP."
        )

    try:
        data = response.json()
    except (requests.exceptions.JSONDecodeError, ValueError, TypeError) as exc:
        raise ValueError(
            f"NSE returned invalid JSON (status {response.status_code}, "
            f"Content-Type: {content_type}). Likely an HTML challenge or "
            "bot-protection page."
        ) from exc

    if not isinstance(data, dict) or "data" not in data:
        raise ValueError("NSE response JSON is missing required 'data' key.")

    rows = data["data"]
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("NSE response 'data' field must be a non-empty list.")

    df = pd.DataFrame(rows)
    if "series" not in df.columns:
        raise ValueError("NSE response data is missing required 'series' column.")
    if "symbol" not in df.columns:
        raise ValueError("NSE response data is missing required 'symbol' column.")

    series_breakdown = (
        df["series"]
        .fillna("<null>")
        .astype(str)
        .value_counts(dropna=False)
        .to_dict()
    )

    eq_df = df[df["series"] == "EQ"].copy()
    if eq_df["symbol"].isna().any():
        raise ValueError("NSE EQ constituents contain null symbols.")

    symbols = eq_df["symbol"].astype(str).str.strip().tolist()
    if any(not sym for sym in symbols):
        raise ValueError("NSE EQ constituents contain empty symbols.")

    eq_df["symbol"] = symbols
    eq_df = eq_df.reset_index(drop=True)

    duplicates = sorted(sym for sym, count in Counter(symbols).items() if count > 1)
    if duplicates:
        raise ValueError(
            f"NSE EQ constituents contain duplicate symbols: {duplicates}"
        )

    if len(symbols) != EXPECTED_CONSTITUENT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CONSTITUENT_COUNT} EQ constituents, "
            f"got {len(symbols)}. Series breakdown: {series_breakdown}"
        )

    yahoo_symbols = [f"{sym}.NS" for sym in symbols]
    return eq_df, yahoo_symbols


def _checked_warmup_get(
    session: Any,
    url: str,
    timeout: float,
    attempt: int,
    max_attempts: int,
) -> int | None:
    """Perform a warmup GET; return transient status code to retry, else None."""
    resp = session.get(url, headers=BROWSER_HEADERS, timeout=timeout)
    if resp.status_code in TRANSIENT_STATUS_CODES and attempt < max_attempts:
        return int(resp.status_code)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"NSE warmup request to {url} failed with HTTP {resp.status_code} "
            f"(attempt {attempt}/{max_attempts})."
        )
    return None


def fetch_nifty50(
    max_attempts: int = 3,
    retry_delay_seconds: float = 1.5,
    timeout: float = 15.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch current NIFTY 50 index constituents from the NSE website.

    Args:
        max_attempts: Maximum number of attempts for transient HTTP/network failures.
        retry_delay_seconds: Base delay in seconds between warmup calls and retries.
        timeout: Per-request timeout in seconds.

    Returns:
        Tuple containing constituents DataFrame and Yahoo Finance compatible symbol list.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        session = requests.Session(impersonate="chrome120")
        try:
            transient_status = _checked_warmup_get(
                session, NSE_HOME_URL, timeout, attempt, max_attempts
            )
            if transient_status is not None:
                last_error = RuntimeError(
                    f"NSE warmup request to {NSE_HOME_URL} returned HTTP {transient_status}."
                )
            else:
                if retry_delay_seconds > 0:
                    time.sleep(retry_delay_seconds)
                transient_status = _checked_warmup_get(
                    session, NSE_WARMUP_URL, timeout, attempt, max_attempts
                )
                if transient_status is not None:
                    last_error = RuntimeError(
                        f"NSE warmup request to {NSE_WARMUP_URL} returned HTTP {transient_status}."
                    )
                else:
                    if retry_delay_seconds > 0:
                        time.sleep(min(retry_delay_seconds, 1.0))
                    response = session.get(NSE_URL, headers=API_HEADERS, timeout=timeout)
                    if response.status_code in TRANSIENT_STATUS_CODES:
                        last_error = RuntimeError(
                            f"NSE API request to {NSE_URL} failed with HTTP {response.status_code} "
                            f"(attempt {attempt}/{max_attempts})."
                        )
                        if attempt >= max_attempts:
                            raise last_error
                    elif response.status_code >= 400:
                        raise RuntimeError(
                            f"NSE API request to {NSE_URL} failed with HTTP {response.status_code} "
                            f"(attempt {attempt}/{max_attempts})."
                        )
                    else:
                        return _parse_and_validate_payload(response)
        except (requests.exceptions.RequestException, OSError, TimeoutError) as exc:
            last_error = exc
            if attempt >= max_attempts:
                raise RuntimeError(
                    f"NSE fetch failed after {max_attempts} attempt(s): {exc}"
                ) from exc
        finally:
            close_fn = getattr(session, "close", None)
            if callable(close_fn):
                close_fn()

        if attempt < max_attempts and retry_delay_seconds > 0:
            time.sleep(retry_delay_seconds * attempt)

    raise RuntimeError(
        f"NSE fetch failed after {max_attempts} attempt(s): {last_error}"
    )


def save_snapshot(
    df: pd.DataFrame,
    yahoo_symbols: list[str],
    output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save constituent snapshot atomically as UTF-8 CSV and YAML."""
    target_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = target_dir / f"nifty50_{ts}.csv"
    yaml_path = target_dir / f"nifty50_{ts}.yaml"

    csv_content = df.to_csv(index=False)
    yaml_data = {
        "name": "nifty50",
        "timestamp": ts,
        "symbols": list(yahoo_symbols),
    }
    yaml_content = yaml.safe_dump(yaml_data, sort_keys=False, allow_unicode=True)

    _atomic_write_text(csv_path, csv_content, encoding="utf-8")
    _atomic_write_text(yaml_path, yaml_content, encoding="utf-8")

    print(f"Saved CSV → {csv_path}")
    print(f"Saved YAML → {yaml_path}")
    return csv_path, yaml_path


def sync_snapshot_to_timeline(
    yahoo_symbols: list[str],
    effective_date: str | date,
    timeline_path: str | Path = DEFAULT_TIMELINE_PATH,
    reason: str = "Semi-annual index review",
) -> dict[str, Any]:
    """Append a reconstitution event to the timeline JSON if constituents changed."""
    from nifty_quant.domain.universe.dynamic_universe import DynamicUniverseProvider

    if isinstance(effective_date, date):
        eff_date_obj = effective_date
        eff_date_str = effective_date.isoformat()
    else:
        eff_date_obj = date.fromisoformat(effective_date)
        eff_date_str = eff_date_obj.isoformat()

    cleaned_symbols = [str(sym).strip() for sym in yahoo_symbols]
    if any(not sym for sym in cleaned_symbols):
        raise ValueError("yahoo_symbols contains empty symbol entries.")
    duplicates = sorted(
        sym for sym, count in Counter(cleaned_symbols).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"yahoo_symbols contains duplicate symbols: {duplicates}")

    path = Path(timeline_path)
    with open(path, "r", encoding="utf-8") as handle:
        timeline_data = json.load(handle)

    provider = DynamicUniverseProvider(timeline_data)
    current_set = set(provider.get_constituents(eff_date_obj))
    target_set = set(cleaned_symbols)

    added = sorted(target_set - current_set)
    removed = sorted(current_set - target_set)
    if not added and not removed:
        return {"changed": False, "added": [], "removed": []}

    updated_data = dict(timeline_data)
    event = {
        "effective_date": eff_date_str,
        "added": added,
        "removed": removed,
        "reason": reason,
    }
    updated_data["reconstitutions"] = list(timeline_data.get("reconstitutions", [])) + [
        event
    ]

    validated_provider = DynamicUniverseProvider(updated_data)
    post_update_set = set(validated_provider.get_constituents(eff_date_obj))
    if post_update_set != target_set:
        raise ValueError(
            "Updated timeline validation failed: active constituents on "
            f"{eff_date_str} do not match snapshot symbols."
        )

    serialized = json.dumps(updated_data, indent=2) + "\n"
    _atomic_write_text(path, serialized, encoding="utf-8")
    return {"changed": True, "added": added, "removed": removed}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch current NIFTY 50 constituents from NSE and save snapshots."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for CSV and YAML snapshot output.",
    )
    parser.add_argument(
        "--sync-timeline",
        action="store_true",
        help="Append constituent diff to conf/universe/nifty50_timeline.json.",
    )
    parser.add_argument(
        "--effective-date",
        type=str,
        default=None,
        help="ISO effective date (YYYY-MM-DD) required with --sync-timeline.",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default="Semi-annual index review",
        help="Reason string recorded on appended reconstitution events.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.sync_timeline and not args.effective_date:
        parser.error("--effective-date (YYYY-MM-DD) is required with --sync-timeline.")

    df, yahoo_symbols = fetch_nifty50()

    print("\nLatest NIFTY50 Constituents:\n")
    for sym in yahoo_symbols:
        print(sym)

    save_snapshot(df, yahoo_symbols, output_dir=args.output_dir)

    if args.sync_timeline:
        result = sync_snapshot_to_timeline(
            yahoo_symbols=yahoo_symbols,
            effective_date=args.effective_date,
            reason=args.reason,
        )
        print(f"Timeline sync result: {result}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
