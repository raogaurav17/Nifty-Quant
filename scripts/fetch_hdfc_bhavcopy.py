#!/usr/bin/env python3
"""Fetch official NSE historical daily OHLCV for HDFC Ltd (pre-merger) from bhavcopies.

Downloads legacy NSE equity bhavcopy ZIP archives from 2017-01-02 through 2023-07-12
(HDFC Ltd's final trading day before amalgamation into HDFC Bank), applies CRSP/Yahoo
backward dividend adjustment to produce ``adj_close``, runs integrity checks, and writes
``data/manual_prices/HDFC.NS.csv`` atomically.

Usage:
    uv run --offline python scripts/fetch_hdfc_bhavcopy.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, timedelta
import io
import os
from pathlib import Path
import sys
import threading
import time
import uuid
import zipfile

from curl_cffi import requests as cffi_requests
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nifty_quant.infrastructure.data.price_validation import (
    detect_large_step_breaks,
    remove_isolated_price_spikes,
)

START_DATE = date(2017, 1, 2)
END_DATE = date(2023, 7, 12)
OUTPUT_PATH = REPO_ROOT / "data" / "manual_prices" / "HDFC.NS.csv"
HDFCBANK_CACHE_PATH = REPO_ROOT / "data" / "cache" / "prices" / "HDFCBANK.NS.csv"

MAX_WORKERS = 10
MAX_RETRIES = 4
RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0)
REQUEST_TIMEOUT = 15

# Verified HDFC Ltd dividend history (ex_date, amount_inr).
# No stock splits or bonus issues occurred between 2017 and 2023.
HDFC_DIVIDENDS: list[tuple[date, float]] = [
    (date(2017, 3, 9), 3.00),
    (date(2017, 7, 14), 15.00),
    (date(2018, 3, 22), 3.50),
    (date(2018, 7, 19), 16.50),
    (date(2019, 3, 15), 3.50),
    (date(2019, 7, 19), 17.50),
    (date(2020, 7, 9), 21.00),
    (date(2021, 5, 31), 23.00),
    (date(2022, 5, 31), 30.00),
    (date(2023, 5, 16), 44.00),
]

_THREAD_LOCAL = threading.local()


def _get_session() -> cffi_requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = cffi_requests.Session(impersonate="chrome")
        _THREAD_LOCAL.session = session
    return session


def _bhavcopy_url(d: date) -> str:
    mon = d.strftime("%b").upper()
    dd = f"{d.day:02d}"
    return (
        f"https://nsearchives.nseindia.com/content/historical/EQUITIES/"
        f"{d.year}/{mon}/cm{dd}{mon}{d.year}bhav.csv.zip"
    )


def _extract_hdfc_row(zip_bytes: bytes, d: date) -> dict[str, object] | None:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            return None
        with zf.open(csv_names[0]) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig"))
            for raw_row in reader:
                row = {k.strip().upper(): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items() if k}
                if row.get("SYMBOL") == "HDFC" and row.get("SERIES") == "EQ":
                    return {
                        "Date": d.isoformat(),
                        "open": float(row["OPEN"]),
                        "high": float(row["HIGH"]),
                        "low": float(row["LOW"]),
                        "close": float(row["CLOSE"]),
                        "volume": int(float(row["TOTTRDQTY"])),
                    }
    return None


def _fetch_one_date(d: date) -> tuple[date, dict[str, object] | None, str | None]:
    """Return (date, row_or_none, error_or_none). 404 => (d, None, None)."""
    url = _bhavcopy_url(d)
    session = _get_session()
    last_err: str | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        else:
            if resp.status_code == 404:
                return d, None, None
            if resp.status_code == 200:
                try:
                    row = _extract_hdfc_row(resp.content, d)
                except Exception as exc:
                    return d, None, f"parse error: {type(exc).__name__}: {exc}"
                return d, row, None
            if resp.status_code in (403, 429) or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
            else:
                return d, None, f"unexpected HTTP {resp.status_code}"

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAYS[attempt])

    return d, None, last_err or "unknown error"


def _candidate_dates() -> list[date]:
    dates: set[date] = set()
    cur = START_DATE
    while cur <= END_DATE:
        if cur.weekday() < 5:
            dates.add(cur)
        cur += timedelta(days=1)

    # Include any special weekend/Muhurat sessions seen in HDFCBANK cache
    if HDFCBANK_CACHE_PATH.is_file():
        hb = pd.read_csv(HDFCBANK_CACHE_PATH, usecols=[0])
        for raw_dt in hb.iloc[:, 0]:
            d = date.fromisoformat(str(raw_dt)[:10])
            if START_DATE <= d <= END_DATE:
                dates.add(d)

    return sorted(dates)


def _apply_dividend_adjustments(df: pd.DataFrame) -> pd.DataFrame:
    """Apply backward CRSP/Yahoo dividend adjustment factor to compute adj_close."""
    adj_close = df["close"].astype(float).copy()
    raw_close = df["close"].astype(float)

    for ex_date, div_amount in sorted(HDFC_DIVIDENDS, key=lambda x: x[0]):
        ex_ts = pd.Timestamp(ex_date)
        before_mask = df.index < ex_ts
        if not before_mask.any():
            continue
        prev_ts = df.index[before_mask][-1]
        prev_close = float(raw_close.loc[prev_ts])
        if prev_close <= 0.0 or div_amount >= prev_close:
            raise ValueError(f"Invalid dividend adjustment on {ex_date}: div={div_amount}, prev_close={prev_close}")
        factor = 1.0 - (div_amount / prev_close)
        adj_close.loc[before_mask] *= factor

        after_mask = df.index >= ex_ts
        if after_mask.any():
            ex_bar_ts = df.index[after_mask][0]
            ex_adj_ret = (float(adj_close.loc[ex_bar_ts]) / float(adj_close.loc[prev_ts])) - 1.0
            if abs(ex_adj_ret) > 0.10:
                raise RuntimeError(
                    f"Unexpected adjusted return {ex_adj_ret:.2%} on ex-date {ex_date} "
                    f"(prev={prev_ts.date()}, bar={ex_bar_ts.date()})"
                )

    df = df.copy()
    df["adj_close"] = adj_close
    return df[["adj_close", "volume", "open", "high", "low", "close"]]


def _validate(df: pd.DataFrame) -> None:
    if len(df) < 1550:
        raise RuntimeError(f"Expected >= 1550 trading days, got {len(df)}")
    if df.index[0].date().year != 2017 or df.index[0].date().month != 1:
        raise RuntimeError(f"Expected first date in Jan 2017, got {df.index[0].date()}")
    if df.index[-1].date() != END_DATE:
        raise RuntimeError(f"Expected last date {END_DATE}, got {df.index[-1].date()}")

    price_cols = ["adj_close", "open", "high", "low", "close"]
    if df[price_cols].isna().any().any():
        raise RuntimeError("NaN detected in OHLC / adj_close columns")
    if (df[price_cols] <= 0.0).any().any():
        raise RuntimeError("Non-positive price detected in OHLC / adj_close columns")
    if (df["volume"] < 0).any():
        raise RuntimeError("Negative volume detected")

    if HDFCBANK_CACHE_PATH.is_file():
        hb = pd.read_csv(HDFCBANK_CACHE_PATH, index_col=0)
        hb_dates = {
            date.fromisoformat(str(x)[:10])
            for x in hb.index
            if date(2020, 8, 24) <= date.fromisoformat(str(x)[:10]) <= END_DATE
        }
        hdfc_dates = {ts.date() for ts in df.index}
        missing = sorted(hb_dates - hdfc_dates)
        if missing:
            raise RuntimeError(
                f"Missing {len(missing)} trading day(s) present in HDFCBANK.NS cache: "
                f"{[d.isoformat() for d in missing[:10]]}"
            )
        print(f"Overlap check vs HDFCBANK.NS (2020-08-24..{END_DATE}): {len(hb_dates)}/{len(hb_dates)} matched (0 missing)")

    cleaned = remove_isolated_price_spikes(df, "HDFC.NS")
    if len(cleaned) != len(df):
        raise RuntimeError(f"Spike validator removed {len(df) - len(cleaned)} bar(s) from HDFC.NS")

    breaks = detect_large_step_breaks(df, "HDFC.NS")
    if breaks:
        raise RuntimeError(f"Step break validator flagged date(s): {[b.isoformat() for b in breaks]}")

    daily_ret = df["adj_close"].pct_change().dropna()
    print(
        f"Sanity checks passed: rows={len(df)}, range=[{df.index[0].date()}..{df.index[-1].date()}], "
        f"max_abs_daily_ret={daily_ret.abs().max():.2%}"
    )


def _write_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.csv")
    try:
        df.to_csv(tmp, index_label="Date")
        tmp.replace(out_path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def main() -> int:
    dates = _candidate_dates()
    print(f"Fetching NSE bhavcopies for {len(dates)} candidate dates [{dates[0]}..{dates[-1]}] with {MAX_WORKERS} workers...")

    rows: list[dict[str, object]] = []
    failed: list[tuple[date, str]] = []
    holidays = 0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_fetch_one_date, d): d for d in dates}
        for idx, fut in enumerate(as_completed(futures), start=1):
            d, row, err = fut.result()
            if err is not None:
                failed.append((d, err))
            elif row is None:
                holidays += 1
            else:
                rows.append(row)
            if idx % 250 == 0 or idx == len(dates):
                print(f"  progress: {idx}/{len(dates)} (rows={len(rows)}, holidays={holidays}, failed={len(failed)}, elapsed={time.perf_counter()-t0:.1f}s)")

    if failed:
        failed.sort(key=lambda x: x[0])
        print(f"ERROR: {len(failed)} date(s) failed to fetch:", file=sys.stderr)
        for d, err in failed[:20]:
            print(f"  {d}: {err}", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    df = _apply_dividend_adjustments(df)
    _validate(df)
    _write_atomic(df, OUTPUT_PATH)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
