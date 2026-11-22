# -*- coding: utf-8 -*-
"""
Vol-Arb Desk - Gate-A approved raw data acquisition (run volarb_20261118)
==========================================================================
Executes the Gate-A approved fetch plan (user approved 2026-11-18;
config SHA-256 8e71320f01ebc7530f30fbfe3720c1c7f427303573c6d16b9194fb11ca846d21).

Rules enforced (see config.yaml / Gate A acceptance criteria):
  * EVERY fetch is a logged tool call: append one record per fetch to
    runs/volarb_20261118/data_fetch_log.jsonl BEFORE any transform, with
    source, endpoint, params, timestamp, row_count, min_date, max_date,
    SHA-256 of the returned payload.
  * Raw payloads cached verbatim under runs/<run_id>/raw/ BEFORE transforms;
    fingerprint computed on the raw payload bytes.
  * No fabricated/forward-filled values. On failure retry with backoff, then
    mark instrument/asset-class SKIPPED with the exact error.
  * Drop and log any record outside 2020-01-01..2026-11-16.
  * Mandatory option filters: quote-age <= 300s, spread width <= 150bps,
    min open interest >= 100. Failing strikes marked SKIPPED, never silently
    included. (yfinance quote-time proxy = lastTradeDate.)
  * Deribit: mark_iv/bid_iv/ask_iv recorded separately; scan uses mark_iv.
    Instrument count capped to respect rate limits.
  * Only allowlist packages used (yfinance, requests, pandas, numpy, hashlib,
    json, csv, datetime, time, math, statistics).
"""
import os
import sys
import json
import time
import math
import hashlib
import datetime as dt

import requests
import pandas as pd
import numpy as np
import yfinance as yf

PROJECT_ROOT = r"C:\Users\DELL\Documents\IEDA 4000H\Final Project"
RUN_ID = "volarb_20261118"
RUN_DIR = os.path.join(PROJECT_ROOT, "runs", RUN_ID)
RAW_DIR = os.path.join(RUN_DIR, "raw")
PROC_DIR = os.path.join(RUN_DIR, "processed")
FETCH_LOG = os.path.join(RUN_DIR, "data_fetch_log.jsonl")
SKIP_LOG = os.path.join(RUN_DIR, "skipped.jsonl")
QC_LOG = os.path.join(RUN_DIR, "qc_log.jsonl")

STUDY_START = "2020-01-01"
STUDY_END = "2026-11-16"
SPOT_END_EXCL = "2026-11-17"   # yfinance end is exclusive

# Mandatory filters (config.yaml `filters`)
QUOTE_AGE_MAX_S = 300
SPREAD_MAX_BPS = 150
MIN_OI = 100
MIN_VOL = 0

EXPIRY_CAP = 24
THROTTLE_S = 1.0
DERIBIT_INSTRUMENT_CAP = 500
ORDERBOOK_SAMPLE_CAP = 10
REQ_RETRIES = 3
REQ_BACKOFF = [2.0, 5.0, 10.0]

CONFIG_SHA = "8e71320f01ebc7530f30fbfe3720c1c7f427303573c6d16b9194fb11ca846d21"
UNIVERSE_SHA = "31afd8ec814c52f9a0f106d9b9f005da9411e5d15969e01bc4206ee4dadcd4f8"

SPOT_TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "TSLA",
                "FXE", "UUP", "GLD", "SLV", "USO", "BTC-USD"]
OPTION_UNDERLYINGS = ["SPY", "QQQ", "AAPL", "MSFT", "TSLA",
                      "FXE", "UUP", "GLD", "SLV", "USO"]  # BTC options via Deribit

DERIBIT_BASE = "https://www.deribit.com/api/v2/public"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(o):
    """JSON serializer fallback for Timestamps / numpy types / datetimes."""
    if isinstance(o, (pd.Timestamp, dt.datetime, dt.date)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def _write_raw(rel_path, payload_bytes):
    """Cache the raw payload verbatim (bytes) under raw/."""
    abs_path = os.path.join(RAW_DIR, rel_path)
    with open(abs_path, "wb") as f:
        f.write(payload_bytes)
    return rel_path


def _append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log_fetch(source, endpoint, params, payload_bytes, cache_rel,
              row_count=None, min_date=None, max_date=None,
              status="ok", note=None):
    """Append ONE record per fetch BEFORE any transform; hash of raw payload."""
    rec = {
        "run_id": RUN_ID,
        "source": source,
        "endpoint": endpoint,
        "params": params,
        "timestamp": _now_iso(),
        "row_count": row_count,
        "min_date": min_date,
        "max_date": max_date,
        "sha256": _sha256_bytes(payload_bytes),
        "cache_path": cache_rel,
        "status": status,
        "note": note,
    }
    _append_jsonl(FETCH_LOG, rec)
    return rec


def log_skip(source, endpoint, params, error):
    """Record a SKIPPED fetch (never silently included)."""
    rec = {
        "run_id": RUN_ID,
        "source": source,
        "endpoint": endpoint,
        "params": params,
        "timestamp": _now_iso(),
        "error": str(error),
        "policy": "SKIPPED (same as a failed fetch) - never silently included",
    }
    _append_jsonl(SKIP_LOG, rec)
    log_fetch(source, endpoint, params, b"", None, row_count=0,
              status="skipped", note="SKIPPED: " + str(error))
    return rec


def log_qc(kind, detail):
    _append_jsonl(QC_LOG, {"run_id": RUN_ID, "kind": kind,
                           "detail": detail, "timestamp": _now_iso()})


def retry_get(url, params, timeout=60):
    """GET with backoff retries; raises last error on final failure."""
    last_err = None
    for attempt in range(REQ_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < REQ_RETRIES - 1:
                time.sleep(REQ_BACKOFF[attempt])
    raise last_err


def _iso_date(ts):
    if ts is None or (isinstance(ts, float) and math.isnan(ts)):
        return None
    try:
        return pd.Timestamp(ts).strftime("%Y-%m-%d")
    except Exception:
        return str(ts)[:10]


def _verify_hashes():
    cfg = os.path.join(RUN_DIR, "config.yaml")
    uni = os.path.join(RUN_DIR, "universe.csv")
    c = _sha256_file(cfg)
    u = _sha256_file(uni)
    ok = (c == CONFIG_SHA) and (u == UNIVERSE_SHA)
    print(f"[hash] config.yaml {c} {'OK' if c == CONFIG_SHA else 'MISMATCH'}", flush=True)
    print(f"[hash] universe.csv {u} {'OK' if u == UNIVERSE_SHA else 'MISMATCH'}", flush=True)
    if not ok:
        raise RuntimeError("Approved-hash verification FAILED - aborting fetch.")

# ===========================================================================
# 1) yfinance SPOT history
# ===========================================================================
def fetch_spot():
    print("== yfinance SPOT ==", flush=True)
    for ticker in SPOT_TICKERS:
        rel = f"spot_{ticker}.csv"
        params = {"start": STUDY_START, "end": SPOT_END_EXCL,
                  "interval": "1d", "auto_adjust": False}
        try:
            tk = yf.Ticker(ticker)
            df = tk.history(start=params["start"], end=params["end"],
                            interval="1d", auto_adjust=False)
            if df is None or len(df) == 0:
                raise RuntimeError(f"yfinance returned empty history for {ticker}")
            payload = df.to_csv().encode("utf-8")
            _write_raw(rel, payload)
            min_d = _iso_date(df.index.min())
            max_d = _iso_date(df.index.max())
            log_fetch("yfinance", f"Ticker.{ticker}.history", params, payload, rel,
                      row_count=int(len(df)), min_date=min_d, max_date=max_d,
                      note="spot OHLCV; end exclusive; actual last date logged")
            print(f"  {ticker}: rows={len(df)} {min_d}..{max_d}", flush=True)
        except Exception as e:  # noqa: BLE001
            log_skip("yfinance", f"Ticker.{ticker}.history", params, e)
            print(f"  {ticker}: SKIPPED - {e}", flush=True)
        time.sleep(THROTTLE_S)


# ===========================================================================
# 2) yfinance OPTION chains (point-in-time snapshots; NO historical chains)
# ===========================================================================
def fetch_options():
    print("== yfinance OPTION CHAINS ==", flush=True)
    for ticker in OPTION_UNDERLYINGS:
        try:
            tk = yf.Ticker(ticker)
            expiries_raw = sorted(list(tk.options))
            if not expiries_raw:
                raise RuntimeError(f"no option expiries returned for {ticker}")
            expiries = expiries_raw[:EXPIRY_CAP]
            payload_list = json.dumps({"expiries": expiries,
                                       "total_available": len(expiries_raw),
                                       "cap": EXPIRY_CAP}).encode("utf-8")
            rel_list = f"options_{ticker}_expiries.json"
            _write_raw(rel_list, payload_list)
            log_fetch("yfinance", f"Ticker.{ticker}.options", {}, payload_list,
                      rel_list, row_count=len(expiries),
                      note="expiry list; chains are point-in-time snapshots "
                           "(yfinance exposes NO historical chains)")
            print(f"  {ticker}: {len(expiries)} expiries (of {len(expiries_raw)} available)",
                  flush=True)
            for exp in expiries:
                rel = f"options_{ticker}_{exp}.json"
                params = {"expiry": exp}
                try:
                    chain = tk.option_chain(exp)
                    payload = json.dumps({
                        "ticker": ticker,
                        "expiry": exp,
                        "fetched_at": _now_iso(),
                        "note": "point-in-time snapshot; no historical chains",
                        "calls": chain.calls.to_dict(orient="split"),
                        "puts": chain.puts.to_dict(orient="split"),
                    }, ensure_ascii=False, default=_json_default).encode("utf-8")
                    _write_raw(rel, payload)
                    n_calls = int(len(chain.calls))
                    n_puts = int(len(chain.puts))
                    min_d = max_d = None
                    for part in (chain.calls, chain.puts):
                        if "lastTradeDate" in part.columns:
                            sub = part["lastTradeDate"].dropna()
                            if len(sub):
                                d0 = _iso_date(sub.min())
                                d1 = _iso_date(sub.max())
                                min_d = d0 if min_d is None else min(min_d, d0)
                                max_d = d1 if max_d is None else max(max_d, d1)
                    log_fetch("yfinance", f"Ticker.{ticker}.option_chain", params,
                              payload, rel, row_count=n_calls + n_puts,
                              min_date=min_d, max_date=max_d,
                              note="calls+puts cached; quote-time proxy = lastTradeDate")
                    print(f"    {exp}: calls={n_calls} puts={n_puts}", flush=True)
                except Exception as e:  # noqa: BLE001
                    log_skip("yfinance", f"Ticker.{ticker}.option_chain", params, e)
                    print(f"    {exp}: SKIPPED - {e}", flush=True)
                time.sleep(THROTTLE_S)
        except Exception as e:  # noqa: BLE001
            log_skip("yfinance", f"Ticker.{ticker}.options", {}, e)
            print(f"  {ticker}: SKIPPED - {e}", flush=True)

# ===========================================================================
# 3) Deribit BTC options
# ===========================================================================
def fetch_deribit():
    print("== DERIBIT BTC OPTIONS ==", flush=True)
    instruments = []
    try:
        params = {"currency": "BTC", "expired": "false", "kind": "option"}
        resp = retry_get(f"{DERIBIT_BASE}/get_instruments", params)
        payload = resp.content
        rel = "deribit_instruments_BTC.json"
        _write_raw(rel, payload)
        data = resp.json()
        instruments = data.get("result", []) if isinstance(data, dict) else []
        capped = instruments[:DERIBIT_INSTRUMENT_CAP]
        log_fetch("deribit", "get_instruments", params, payload, rel,
                  row_count=len(capped),
                  note="raw caches ALL returned instruments; usage capped at "
                       f"{DERIBIT_INSTRUMENT_CAP}; mark/bid/ask IV separate; scan uses mark_iv")
        print(f"  instruments: {len(capped)} used (of {len(instruments)} returned)", flush=True)
    except Exception as e:  # noqa: BLE001
        log_skip("deribit", "get_instruments", params, e)
        print(f"  instruments: SKIPPED - {e}", flush=True)

    try:
        params = {"currency": "BTC", "kind": "option"}
        resp = retry_get(f"{DERIBIT_BASE}/get_book_summary_by_currency", params)
        payload = resp.content
        rel = "deribit_book_summary_BTC.json"
        _write_raw(rel, payload)
        sums = resp.json().get("result", [])
        log_fetch("deribit", "get_book_summary_by_currency", params, payload, rel,
                  row_count=len(sums),
                  note="mark_iv/bid_iv/ask_iv fields present; scan uses mark_iv")
        print(f"  book summaries: {len(sums)}", flush=True)
    except Exception as e:  # noqa: BLE001
        log_skip("deribit", "get_book_summary_by_currency", params, e)
        print(f"  book summaries: SKIPPED - {e}", flush=True)

    # capped order-book sample on nearest-expiry instruments
    sample = instruments[:ORDERBOOK_SAMPLE_CAP] if instruments else []
    for inst in sample:
        iname = inst.get("instrument_name")
        params = {"instrument_name": iname, "depth": 5}
        try:
            resp = retry_get(f"{DERIBIT_BASE}/get_order_book", params)
            payload = resp.content
            rel = f"deribit_orderbook_{iname}.json"
            _write_raw(rel, payload)
            ob = resp.json().get("result", {})
            log_fetch("deribit", "get_order_book", params, payload, rel,
                      row_count=len(ob.get("asks", [])) + len(ob.get("bids", [])),
                      note="capped sample of instruments")
            print(f"    orderbook {iname}: ok", flush=True)
        except Exception as e:  # noqa: BLE001
            log_skip("deribit", "get_order_book", params, e)
            print(f"    orderbook {iname}: SKIPPED - {e}", flush=True)
        time.sleep(1.0)

    # DVOL history (confirm earliest timestamp; never pretend it starts earlier)
    # NOTE: result.data items are ARRAYS [t, open, high, low, close] (not dicts);
    # response carries a continuation token - paginate until exhausted.
    fetch_dvol()


def fetch_dvol():
    try:
        start_ms = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp("2026-11-17", tz="UTC").timestamp() * 1000)
        series_all = []
        page = 0
        while page < 20:  # hard cap to respect rate limits
            params = {"currency": "BTC", "start_timestamp": start_ms,
                      "end_timestamp": end_ms, "resolution": "1D"}
            resp = retry_get(f"{DERIBIT_BASE}/get_volatility_index_data", params)
            payload = resp.content
            rel = f"deribit_dvol_BTC_page{page + 1}.json"
            _write_raw(rel, payload)
            data = resp.json().get("result", {})
            series = data.get("data", []) if isinstance(data, dict) else []
            if not isinstance(series, list):
                series = []
            series_all.extend(series)
            min_d = pd.Timestamp(series[0][0], unit="ms", tz="UTC").strftime("%Y-%m-%d") if series else None
            max_d = pd.Timestamp(series[-1][0], unit="ms", tz="UTC").strftime("%Y-%m-%d") if series else None
            log_fetch("deribit", "get_volatility_index_data", params, payload, rel,
                      row_count=len(series), min_date=min_d, max_date=max_d,
                      note="DVOL page; result.data items are arrays [t,o,h,l,c]; "
                           "scan uses mark_iv (DVOL close as benchmark); "
                           "pagination via end_timestamp=continuation of prev page")
            print(f"    DVOL page {page + 1}: {len(series)} pts {min_d}..{max_d}", flush=True)
            continuation = data.get("continuation") if isinstance(data, dict) else None
            if not continuation or not series:
                break
            end_ms = int(continuation)  # walk backwards: next page ends where prev cont begins
            page += 1
            time.sleep(1.0)
        # earliest actual date across all pages
        if series_all:
            ts_all = [s[0] for s in series_all if s and len(s) > 0]
            e0 = pd.Timestamp(min(ts_all), unit="ms", tz="UTC").strftime("%Y-%m-%d")
            e1 = pd.Timestamp(max(ts_all), unit="ms", tz="UTC").strftime("%Y-%m-%d")
        else:
            e0 = e1 = None
        print(f"  DVOL: total {len(series_all)} points {e0}..{e1} (EARLIEST actual = {e0})",
              flush=True)
        if e0 is not None:
            log_qc("dvol_earliest", {"earliest_actual_date": e0,
                                     "note": "per-asset data_start set to actual earliest; "
                                             "never pretend DVOL starts 2020-01-01"})
    except Exception as e:  # noqa: BLE001
        log_skip("deribit", "get_volatility_index_data", params, e)
        print(f"  DVOL: SKIPPED - {e}", flush=True)


# ===========================================================================
# 4) FRED rates (DGS3MO, DGS1)
# ===========================================================================
def fetch_fred():
    print("== FRED RATES ==", flush=True)
    for series_id in ["DGS3MO", "DGS1"]:
        params = {"id": series_id, "cosd": STUDY_START, "coed": STUDY_END}
        rel = f"fred_{series_id}.csv"
        try:
            resp = retry_get(FRED_BASE, params)
            payload = resp.content
            _write_raw(rel, payload)
            text = payload.decode("utf-8-sig", errors="replace")
            rows = text.strip().splitlines()
            dates = []
            for line in rows[1:]:
                if not line.strip():
                    continue
                parts = line.split(",")
                if parts and parts[0].strip():
                    dates.append(parts[0].strip())
            min_d = min(dates) if dates else None
            max_d = max(dates) if dates else None
            log_fetch("fred", "fredgraph.csv", params, payload, rel,
                      row_count=max(0, len(rows) - 1), min_date=min_d, max_date=max_d,
                      note="DGS3MO/DGS1 daily; gaps '.' handled downstream by interpolation")
            print(f"  {series_id}: rows={len(rows)-1} {min_d}..{max_d}", flush=True)
        except Exception as e:  # noqa: BLE001
            log_skip("fred", "fredgraph.csv", params, e)
            print(f"  {series_id}: SKIPPED - {e}", flush=True)
        time.sleep(THROTTLE_S)


# ===========================================================================
# 5) QC: window bounds + mandatory option filters -> processed outputs
# ===========================================================================
def _normalize_spot_index(df):
    """yfinance history index is tz-aware (e.g. UTC-05:00 / UTC); normalize to
    naive calendar dates in UTC for window-bound comparisons."""
    idx = pd.to_datetime(df.index, utc=True, errors="coerce")
    idx = idx.tz_convert("UTC").tz_localize(None)
    df = df.copy()
    df.index = idx
    return df


def qc_and_build_panels():
    print("== QC / FILTERS ==", flush=True)
    spot_panel = []
    for ticker in SPOT_TICKERS:
        raw = os.path.join(RAW_DIR, f"spot_{ticker}.csv")
        if not os.path.exists(raw):
            print(f"  spot {ticker}: raw missing (SKIPPED earlier)", flush=True)
            continue
        df = _normalize_spot_index(pd.read_csv(raw, index_col=0, parse_dates=True))
        before = len(df)
        df = df[(df.index >= pd.Timestamp(STUDY_START)) &
                (df.index <= pd.Timestamp(STUDY_END))]
        dropped = before - len(df)
        if dropped:
            log_qc("window_drop", {"series": f"spot_{ticker}", "dropped_rows": dropped})
        df_out = df.copy()
        df_out["ticker"] = ticker
        df_out.to_csv(os.path.join(PROC_DIR, f"spot_{ticker}.csv"))
        spot_panel.append(df_out)
        print(f"  spot {ticker}: {before} -> {len(df)} (dropped {dropped})", flush=True)
    if spot_panel:
        panel = pd.concat(spot_panel)
        panel.to_csv(os.path.join(PROC_DIR, "spot_panel.csv"))
        print(f"  spot_panel.csv: {len(panel)} rows", flush=True)

    for ticker in OPTION_UNDERLYINGS:
        for rel in sorted(os.listdir(RAW_DIR)):
            prefix = f"options_{ticker}_"
            if not rel.startswith(prefix) or rel.endswith("_expiries.json"):
                continue
            exp = rel[len(prefix):-5]
            raw_path = os.path.join(RAW_DIR, rel)
            with open(raw_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            fetched_at = pd.Timestamp(payload.get("fetched_at", _now_iso()))
            parts = []
            for side in ("calls", "puts"):
                part = pd.DataFrame(payload[side]["data"],
                                    columns=payload[side]["columns"])
                part["side"] = side
                parts.append(part)
            if not parts:
                continue
            ch = pd.concat(parts, ignore_index=True)
            mid = (ch["bid"] + ch["ask"]) / 2.0
            ch["mid"] = mid
            ch["spread_bps"] = np.where(mid > 0,
                                        (ch["ask"] - ch["bid"]) / mid * 10000.0, np.nan)
            ltd = pd.to_datetime(ch["lastTradeDate"], errors="coerce", utc=True)
            ch["quote_age_s"] = (fetched_at - ltd).dt.total_seconds()
            # mandatory filters from config: quote-age <= 300s, spread <= 150bps,
            # min open interest >= 100 (min_volume = 0 -> no volume filter)
            mask_qa = ch["quote_age_s"] <= QUOTE_AGE_MAX_S
            mask_sp = ch["spread_bps"] <= SPREAD_MAX_BPS
            mask_oi = ch["openInterest"] >= MIN_OI
            mask_pass = mask_qa & mask_sp & mask_oi
            n_pass = int(mask_pass.sum())
            n_fail = int((~mask_pass).sum())
            for _, row in ch.loc[~mask_pass].iterrows():
                sym = row.get("contractSymbol", "")
                _append_jsonl(SKIP_LOG, {
                    "run_id": RUN_ID, "source": "yfinance",
                    "endpoint": f"Ticker.{ticker}.option_chain",
                    "params": {"expiry": exp, "contract": sym,
                               "side": row.get("side")},
                    "timestamp": _now_iso(),
                    "error": (f"filter_fail quote_age_s={row.get('quote_age_s')} "
                              f"spread_bps={row.get('spread_bps')} "
                              f"openInterest={row.get('openInterest')}"),
                    "policy": "SKIPPED (same as a failed fetch) - never silently included",
                })
            log_qc("option_filter", {"underlying": ticker, "expiry": exp,
                                     "total": int(len(ch)), "pass": n_pass,
                                     "skipped_strikes": n_fail,
                                     "note": "quote-age proxy=lastTradeDate; "
                                             "point-in-time snapshot"})
            ch.loc[mask_pass].to_csv(os.path.join(PROC_DIR,
                                                  f"options_{ticker}_{exp}_pass.csv"),
                                     index=False)
            print(f"  options {ticker} {exp}: {len(ch)} -> pass {n_pass} (SKIPPED {n_fail})",
                  flush=True)


# ===========================================================================
# 6) main
# ===========================================================================
def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)

    mode_qc_only = "--qc-only" in sys.argv
    mode_dvol_only = "--dvol-only" in sys.argv

    if mode_qc_only:
        qc_and_build_panels()
        print("== QC DONE ==", flush=True)
        return 0
    if mode_dvol_only:
        for p in (FETCH_LOG, SKIP_LOG, QC_LOG):
            with open(p, "a", encoding="utf-8") as f:
                pass  # keep existing logs; DVOL records will be appended
        _append_jsonl(FETCH_LOG, {
            "run_id": RUN_ID, "record": "header_reopen", "timestamp": _now_iso(),
            "note": "DVOL re-fetch: fix parser (arrays) + pagination continuation"})
        fetch_dvol()
        print("== DVOL DONE ==", flush=True)
        return 0

    for p in (FETCH_LOG, SKIP_LOG, QC_LOG):
        with open(p, "w", encoding="utf-8") as f:
            f.write("")
    try:
        _verify_hashes()
    except Exception as e:  # noqa: BLE001
        print("ABORT:", e, flush=True)
        return 1
    _append_jsonl(FETCH_LOG, {
        "run_id": RUN_ID, "record": "header", "timestamp": _now_iso(),
        "config_sha256": CONFIG_SHA, "universe_sha256": UNIVERSE_SHA,
        "verified": True, "note": "Gate A approved 2026-11-18"})
    fetch_spot()
    fetch_options()
    fetch_deribit()
    fetch_fred()
    qc_and_build_panels()
    print("== DONE ==", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
