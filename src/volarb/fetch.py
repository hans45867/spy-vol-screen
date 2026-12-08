"""Fetch live inputs from public sources into a data directory.

Sources (no API keys): Yahoo Finance via yfinance (BTC-USD, ^VIX), the FRED CSV endpoint
(DGS3MO, DGS1) and the Deribit public API (book summary and instrument list for BTC
options). Each file is written in its provider's format, hashed, and logged to
fetch_log.jsonl. A fetch that fails after retries raises RequiredDataError: the run stops
rather than continuing with partial BTC data.

A new fetch gives a new snapshot. It does not reproduce the published run, whose option
snapshot (2026-11-18) cannot be re-downloaded; use the synthetic example to reproduce
results exactly.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import requests

from .data import sha256_file
from .errors import RequiredDataError

DERIBIT = "https://www.deribit.com/api/v2/public"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
USER_AGENT = "volarb/1.0"


def _retry(fn, what: str, attempts: int = 4, base_delay: float = 2.0):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # network, HTTP and parse errors all count as a failed attempt
            last = exc
            if i < attempts - 1:
                time.sleep(base_delay * 2 ** i)
    raise RequiredDataError(f"could not fetch {what} after {attempts} attempts: {last}") from last


def _get(session, url, params=None):
    r = session.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r


def _deribit(session, method, params):
    payload = _get(session, f"{DERIBIT}/{method}", params).json()
    if not isinstance(payload.get("result"), list) or not payload["result"]:
        raise ValueError(f"Deribit {method} returned no rows")
    return payload


def _yahoo(ticker: str, start: str, end_exclusive: str):
    import yfinance as yf  # imported lazily so the offline example does not need network libs

    df = yf.Ticker(ticker).history(start=start, end=end_exclusive, interval="1d", auto_adjust=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance returned no rows for {ticker}")
    cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    out = df[cols].copy()
    out.index.name = "Date"
    return out


def fetch_all(cfg: dict, data_dir, session: requests.Session | None = None) -> dict:
    """Download every input into data_dir; returns the fetch log entries."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = cfg["data"]["files"]
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", USER_AGENT)
    start = str(cfg["time_split"]["train_start"])
    end_excl = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    log = []

    def record(key, source, endpoint, params, path):
        log.append({"key": key, "source": source, "endpoint": endpoint, "params": params,
                    "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size})

    # Deribit first: the option snapshot is the essential input and is time-stamped.
    for key, method, params in (
        ("book_summary", "get_book_summary_by_currency", {"currency": "BTC", "kind": "option"}),
        ("instruments", "get_instruments", {"currency": "BTC", "kind": "option", "expired": "false"}),
    ):
        payload = _retry(lambda: _deribit(session, method, params), f"Deribit {method}")
        p = data_dir / files[key]
        p.write_text(json.dumps(payload), encoding="utf-8")
        record(key, "deribit", f"{DERIBIT}/{method}", params, p)
    snap = log[0]["fetched_at_utc"]

    for key, ticker in (("btc_spot", "BTC-USD"), ("vix", "^VIX")):
        df = _retry(lambda: _yahoo(ticker, start, end_excl), f"Yahoo Finance {ticker}")
        p = data_dir / files[key]
        df.to_csv(p)
        record(key, "yfinance", ticker, {"start": start, "end_exclusive": end_excl}, p)

    for key, series in (("rate_3m", "DGS3MO"), ("rate_1y", "DGS1")):
        text = _retry(lambda: _get(session, FRED, {"id": series}).text, f"FRED {series}")
        if series not in text.splitlines()[0]:
            raise RequiredDataError(f"FRED {series}: unexpected CSV header {text.splitlines()[0]!r}")
        p = data_dir / files[key]
        p.write_text(text, encoding="utf-8")
        record(key, "fred", FRED, {"id": series}, p)

    (data_dir / "snapshot_meta.json").write_text(
        json.dumps({"book_summary_fetched_at_utc": snap}, indent=2), encoding="utf-8")
    with open(data_dir / "fetch_log.jsonl", "a", encoding="utf-8") as fh:
        for e in log:
            fh.write(json.dumps(e) + "\n")
    return {"snapshot_time_utc": snap, "entries": log}
