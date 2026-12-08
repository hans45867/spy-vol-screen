# -*- coding: utf-8 -*-
"""Phase A data acquisition per approved fetch plan (gate_a_package.md).

Gate A approved 2026-11-18 (user verbatim "Approve"),
config SHA-256 e5eaf8885b7243ef0b506f6ea629c2dd9f6ce65c69734547e7c310bbd9397782.

Contract: every call logged to data_fetch_log.jsonl (source, endpoint, params,
timestamp, row_count, min_date, max_date, sha256 of returned payload, raw_file);
raw payload cached to runs/volarb_20261118/raw/ BEFORE any transform; retries with
exponential backoff (max 3) then SKIP with exact error; records outside
2020-01-01..data_end dropped and logged. No vol estimation / test-window evaluation here.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import hashlib
import io
import json
import os
import time
import datetime as dt

import requests
import pandas as pd
import numpy as np

import yfinance as yf

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN, "raw")
LOG = os.path.join(RUN, "data_fetch_log.jsonl")
os.makedirs(RAW, exist_ok=True)

DATA_START = "2020-01-01"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def log_entry(entry):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def cache_raw(name, data_bytes, ext=".json"):
    path = os.path.join(RAW, name + ext)
    with open(path, "wb") as f:
        f.write(data_bytes)
    return path, sha256_bytes(data_bytes)


def retry_get(url, params=None, headers=None, tries=3, timeout=60):
    last_err = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last_err = e
            wait = 2 * (2 ** i)
            time.sleep(wait)
    raise last_err


def minmax_from_dates(dates):
    """dates: iterable of date-like objects -> (min_str, max_str) or (None, None)."""
    vals = [d for d in dates if d is not None]
    if not vals:
        return None, None
    return str(min(vals))[:10], str(max(vals))[:10]


def log_ok(source, endpoint, params, row_count, min_date, max_date, sha, raw_file, extra=None):
    entry = {
        "source": source, "endpoint": endpoint, "params": params,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "row_count": row_count, "min_date": min_date, "max_date": max_date,
        "sha256": sha, "raw_file": raw_file, "status": "ok",
    }
    if extra:
        entry.update(extra)
    log_entry(entry)
    return entry


def log_skip(source, endpoint, params, error, extra=None):
    entry = {
        "source": source, "endpoint": endpoint, "params": params,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "row_count": 0, "min_date": None, "max_date": None, "sha256": None,
        "raw_file": None, "status": "skipped", "error": str(error),
    }
    if extra:
        entry.update(extra)
    log_entry(entry)
    return entry


# ---------------------------------------------------------------- 1. FRED
def fetch_fred(series):
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    params = {"id": series, "cosd": DATA_START, "coed": ""}
    try:
        r = retry_get(url, params=params, timeout=60)
        data = r.content
        # raw cache BEFORE any transform
        raw_file, sha = cache_raw("fred_" + series, data, ext=".csv")
        # parse: fredgraph.csv has meta header lines then a 'DATE,...' header row
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        hdr_idx = next((i for i, ln in enumerate(lines) if ln.startswith("DATE,")), 0)
        df = pd.read_csv(io.StringIO(text), skiprows=hdr_idx)
        df.columns = ["date", "value"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date", "value"])
        df = df[(df["date"] >= DATA_START)]
        df = df.sort_values("date")
        log_ok("fred", url, params, len(df), df["date"].min().strftime("%Y-%m-%d"),
               df["date"].max().strftime("%Y-%m-%d"), sha, raw_file)
        return df
    except Exception as e:  # noqa: BLE001
        log_skip("fred", url, params, e)
        return None


# ------------------------------------------------------- 2. yfinance spot
def fetch_spot_yf(ticker):
    url = "yfinance://Ticker.history (Yahoo v8 chart API)"
    params = {"start": DATA_START, "interval": "1d", "auto_adjust": False, "actions": False}
    try:
        t = yf.Ticker(ticker)
        df = t.history(start=DATA_START, interval="1d", auto_adjust=False, actions=False)
        if df is None or df.empty:
            raise RuntimeError("empty history DataFrame returned")
        # raw payload = returned DataFrame, serialized losslessly to CSV before any transform
        raw_df = df.reset_index()
        csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
        fname = "yf_spot_" + ticker.replace("^", "vix_").replace("-", "_")
        raw_file, sha = cache_raw(fname, csv_bytes, ext=".csv")
        dates = pd.to_datetime(df.index)
        log_ok("yfinance", url, params, len(df), dates.min().strftime("%Y-%m-%d"),
               dates.max().strftime("%Y-%m-%d"), sha, raw_file)
        return df
    except Exception as e:  # noqa: BLE001
        log_skip("yfinance", url, params, e, {"ticker": ticker})
        return None


# ---------------------------------------------------------- 3. yfinance chains
def fetch_chains_yf(ticker, max_expiries=20):
    t = yf.Ticker(ticker)
    try:
        expiries = list(t.options)
    except Exception as e:  # noqa: BLE001
        log_skip("yfinance", "yfinance://Ticker.options", {"ticker": ticker}, e)
        return []
    expiries = expiries[:max_expiries]
    results = []
    for exp in expiries:
        url = "yfinance://Ticker.option_chain (Yahoo v7 options API)"
        params = {"ticker": ticker, "expiry": exp}
        try:
            ch = t.option_chain(exp)
            calls, puts = ch.calls, ch.puts
            calls = calls.copy(); puts = puts.copy()
            calls["option_type"] = "call"; puts["option_type"] = "put"
            df = pd.concat([calls, puts], ignore_index=True)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            fname = "yf_chain_{}_{}".format(ticker.replace("^", "vix_").replace("-", "_"), exp)
            raw_file, sha = cache_raw(fname, csv_bytes, ext=".csv")
            # quote timestamp for age filter
            qts = pd.to_datetime(df["lastTradeDate"], errors="coerce").dropna()
            qmin, qmax = (qts.min().strftime("%Y-%m-%d %H:%M:%S"),
                          qts.max().strftime("%Y-%m-%d %H:%M:%S")) if len(qts) else (None, None)
            log_ok("yfinance", url, params, len(df), qmin, qmax, sha, raw_file,
                   {"expiry": exp, "ticker": ticker, "chain_date": exp})
            results.append((exp, df, raw_file, sha))
            time.sleep(0.4)  # throttle yfinance chain calls
        except Exception as e:  # noqa: BLE001
            log_skip("yfinance", url, params, e, {"ticker": ticker, "expiry": exp})
    return results


# ------------------------------------------------------------- 4. Deribit
DERIBIT = "https://www.deribit.com/api/v2/public"


def fetch_deribit(method, params):
    url = DERIBIT + "/" + method
    try:
        r = retry_get(url, params=params, timeout=60)
        data = r.content
        raw_file, sha = cache_raw("deribit_" + method + "_" + "_".join(str(v) for v in params.values()).replace(" ", "_").replace("/", "_"), data, ext=".json")
        j = r.json()
        if "error" in j and j["error"]:
            raise RuntimeError("Deribit error: %s" % json.dumps(j["error"]))
        return url, params, data, sha, raw_file, j
    except Exception as e:  # noqa: BLE001
        log_skip("deribit", url, params, e)
        return None


def deribit_dates(instruments, key="expiration_timestamp"):
    dates = []
    for inst in instruments:
        ts = inst.get(key)
        if ts:
            dates.append(dt.datetime.utcfromtimestamp(ts / 1000.0).date())
    return dates


def main():
    print("Phase A start:", dt.datetime.now().isoformat(timespec="seconds"))

    # ---- 1. FRED
    fred = {}
    for s in ["DGS3MO", "DGS1"]:
        fred[s] = fetch_fred(s)
        time.sleep(1.5)

    # ---- 2. yfinance spot
    spot_tickers = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD", "^VIX"]
    spot = {}
    for tk in spot_tickers:
        spot[tk] = fetch_spot_yf(tk)
        time.sleep(1.0)

    # ---- 3. yfinance option chains (equity universe)
    equity = ["SPY", "QQQ", "AAPL", "MSFT", "GLD"]
    chains = {}
    for tk in equity:
        chains[tk] = fetch_chains_yf(tk, max_expiries=20)
        time.sleep(0.5)

    # ---- 4. Deribit BTC options
    # 4a. instruments (current, non-expired)
    res = fetch_deribit("get_instruments", {"currency": "BTC", "kind": "option", "expired": "false", "count": 1000})
    deribit_ok = False
    if res:
        url, params, data, sha, raw_file, j = res
        insts = j["result"]["instruments"]
        dates = deribit_dates(insts)
        mmin, mmax = minmax_from_dates(dates)
        log_ok("deribit", url, params, len(insts), mmin, mmax, sha, raw_file)
        deribit_ok = True
        time.sleep(0.3)
    # 4b. history-depth check: expired instruments sorted by creation_timestamp (earliest first)
    res = fetch_deribit("get_instruments", {"currency": "BTC", "kind": "option", "expired": "true",
                                            "count": 100, "sort_by": "creation_timestamp", "reverse": "false"})
    earliest_creation = None
    if res:
        url, params, data, sha, raw_file, j = res
        insts = j["result"]["instruments"]
        cdates = deribit_dates(insts, key="creation_timestamp")
        if cdates:
            earliest_creation = min(cdates)
        log_ok("deribit", url, params, len(insts), minmax_from_dates(cdates)[0],
               minmax_from_dates(cdates)[1], sha, raw_file,
               {"note": "history-depth probe: earliest creation_date seen=" + str(earliest_creation)})
        time.sleep(0.3)
    # 4c. book summary (mark/bid/ask IV)
    res = fetch_deribit("get_book_summary_by_currency", {"currency": "BTC", "kind": "option"})
    book = None
    if res:
        url, params, data, sha, raw_file, j = res
        rows = j["result"]
        today = dt.date.today().isoformat()
        log_ok("deribit", url, params, len(rows), today, today, sha, raw_file,
               {"note": "mark_iv/bid_iv/ask_iv recorded separately in raw payload"})
        book = rows
        time.sleep(0.3)
    # 4d. order books for top-liquidity instruments (cap 20 by open_interest)
    ob_count = 0
    if book:
        top = sorted(book, key=lambda r: (r.get("open_interest") or 0), reverse=True)[:20]
        for r in top:
            res = fetch_deribit("get_order_book", {"instrument_name": r["instrument_name"]})
            if res:
                url, params, data, sha, raw_file, j = res
                ob = j["result"]
                log_ok("deribit", url, params, len(ob.get("bids", [])), today, today, sha, raw_file,
                       {"instrument": r["instrument_name"], "depth_levels": len(ob.get("bids", []))})
                ob_count += 1
                time.sleep(0.25)
    print("Deribit order books fetched:", ob_count)

    # ---- summary
    print("\n--- per-series last date ---")
    for tk, df in spot.items():
        if df is not None and len(df):
            print(tk, df.index.max().strftime("%Y-%m-%d"), "rows", len(df))
        else:
            print(tk, "SKIPPED")
    print("\n--- FRED ---")
    for s, df in fred.items():
        if df is not None and len(df):
            print(s, df["date"].max().strftime("%Y-%m-%d"), "rows", len(df))
        else:
            print(s, "SKIPPED")
    print("\n--- chains fetched per ticker ---")
    for tk, lst in chains.items():
        print(tk, len(lst), "expiries")
    print("earliest BTC option creation (sampled):", earliest_creation)
    print("Phase A done:", dt.datetime.now().isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
