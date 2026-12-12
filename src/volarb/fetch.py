"""Fetch live inputs from public sources into a data directory.

Sources (no API keys): Yahoo Finance via yfinance (the option chain, daily history and
dividends of the configured symbol, and ^VIX) and the FRED CSV endpoint (DGS3MO, DGS1).
Each file is written in its provider's format, hashed, and logged to fetch_log.jsonl. A
fetch that fails after retries raises RequiredDataError: the run stops rather than
continuing with partial data.

Fetch during US market hours: outside them Yahoo often shows zero bids, and the screen
then has nothing to work with. A new fetch gives a new snapshot and therefore new results;
use the synthetic example to reproduce results exactly.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd
import requests

from .data import sha256_file
from .errors import RequiredDataError

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
USER_AGENT = "volarb/2.0"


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


def _ticker(symbol: str):
    import yfinance as yf  # imported lazily so the offline example does not need network libs

    return yf.Ticker(symbol)


def _yahoo_history(symbol: str, start: str, end_exclusive: str) -> pd.DataFrame:
    df = _ticker(symbol).history(start=start, end=end_exclusive, interval="1d", auto_adjust=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance returned no rows for {symbol}")
    cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    out = df[cols].copy()
    out.index.name = "Date"
    return out


def _yahoo_dividends(symbol: str) -> pd.DataFrame:
    s = _ticker(symbol).dividends
    if s is None or len(s) == 0:
        raise ValueError(f"yfinance returned no dividends for {symbol}")
    out = s.rename("Dividends").to_frame()
    out.index.name = "Date"
    return out


def _yahoo_option_chain(symbol: str, min_days: int, max_days: int, today: dt.date) -> pd.DataFrame:
    """Calls and puts for every listed expiry between min_days and max_days from today."""
    t = _ticker(symbol)
    expiries = [e for e in (t.options or ())
                if min_days <= (dt.date.fromisoformat(e) - today).days <= max_days]
    if not expiries:
        raise ValueError(f"yfinance lists no {symbol} expiries between {min_days} and {max_days} days")
    frames = []
    for e in expiries:
        oc = t.option_chain(e)
        frames += [oc.calls, oc.puts]
    df = pd.concat([f for f in frames if f is not None and len(f)], ignore_index=True)
    if df.empty:
        raise ValueError(f"yfinance returned an empty {symbol} option chain")
    return df


def fetch_all(cfg: dict, data_dir, session: requests.Session | None = None) -> dict:
    """Download every input into data_dir; returns the fetch log entries."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = cfg["data"]["files"]
    symbol = str(cfg["underlying"]["symbol"]).upper()
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", USER_AGENT)
    start = str(cfg["time_split"]["train_start"])
    today = dt.date.today()
    end_excl = (today + dt.timedelta(days=1)).isoformat()
    log = []

    def record(key, source, endpoint, params, path):
        log.append({"key": key, "source": source, "endpoint": endpoint, "params": params,
                    "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size})

    # Option chain first: it is the essential input and its time stamp is the snapshot time.
    sc = cfg["scan"]
    lo, hi = int(sc["min_days_to_expiry"]), int(sc["max_days_to_expiry"])
    chain = _retry(lambda: _yahoo_option_chain(symbol, lo, hi, today), f"Yahoo Finance {symbol} option chain")
    p = data_dir / files["option_chain"]
    chain.to_csv(p, index=False)
    record("option_chain", "yfinance", f"{symbol} option_chain", {"min_days": lo, "max_days": hi}, p)
    snap = log[0]["fetched_at_utc"]

    for key, ticker in (("spot", symbol), ("vix", "^VIX")):
        df = _retry(lambda: _yahoo_history(ticker, start, end_excl), f"Yahoo Finance {ticker}")
        p = data_dir / files[key]
        df.to_csv(p)
        record(key, "yfinance", ticker, {"start": start, "end_exclusive": end_excl}, p)

    div = _retry(lambda: _yahoo_dividends(symbol), f"Yahoo Finance {symbol} dividends")
    p = data_dir / files["dividends"]
    div.to_csv(p)
    record("dividends", "yfinance", f"{symbol} dividends", {}, p)

    for key, series in (("rate_3m", "DGS3MO"), ("rate_1y", "DGS1")):
        text = _retry(lambda: _get(session, FRED, {"id": series}).text, f"FRED {series}")
        if series not in text.splitlines()[0]:
            raise RequiredDataError(f"FRED {series}: unexpected CSV header {text.splitlines()[0]!r}")
        p = data_dir / files[key]
        p.write_text(text, encoding="utf-8")
        record(key, "fred", FRED, {"id": series}, p)

    (data_dir / "snapshot_meta.json").write_text(
        json.dumps({"option_chain_fetched_at_utc": snap, "symbol": symbol}, indent=2), encoding="utf-8")
    with open(data_dir / "fetch_log.jsonl", "a", encoding="utf-8") as fh:
        for e in log:
            fh.write(json.dumps(e) + "\n")
    return {"snapshot_time_utc": snap, "entries": log}
