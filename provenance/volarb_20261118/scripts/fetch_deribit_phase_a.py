# -*- coding: utf-8 -*-
"""Deribit Phase A fetches (resume after parser fix).

Handles get_instruments / get_book_summary_by_currency returning result as a LIST.
Also logs the previously-cached get_instruments payload (cached during the crash,
before its log entry was written) so data_fetch_log.jsonl is complete.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import hashlib
import json
import os
import time
import datetime as dt

import requests

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN, "raw")
LOG = os.path.join(RUN, "data_fetch_log.jsonl")
DERIBIT = "https://www.deribit.com/api/v2/public"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def log_entry(entry):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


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


def retry_get(url, params=None, tries=3, timeout=60):
    last_err = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 * (2 ** i))
    raise last_err


def cache_raw(name, data_bytes, ext=".json"):
    path = os.path.join(RAW, name + ext)
    with open(path, "wb") as f:
        f.write(data_bytes)
    return path, sha256_bytes(data_bytes)


def deribit_dates(instruments, key="expiration_timestamp"):
    out = []
    for inst in instruments:
        ts = inst.get(key)
        if ts:
            out.append(dt.datetime.utcfromtimestamp(ts / 1000.0).date())
    return out


def fetch_deribit(method, params):
    url = DERIBIT + "/" + method
    try:
        r = retry_get(url, params=params, timeout=60)
        data = r.content
        fname = "deribit_" + method + "_" + "_".join(str(v) for v in params.values()).replace(" ", "_").replace("/", "_")
        raw_file, sha = cache_raw(fname, data, ext=".json")
        j = json.loads(data.decode("utf-8"))
        if j.get("error"):
            raise RuntimeError("Deribit error: %s" % json.dumps(j["error"]))
        return url, params, data, sha, raw_file, j
    except Exception as e:  # noqa: BLE001
        log_skip("deribit", url, params, e)
        return None


def main():
    today = dt.date.today().isoformat()
    # --- 1) log the previously-cached get_instruments payload (crash before log write)
    cached_path = os.path.join(RAW, "deribit_get_instruments_BTC_option_false_1000.json")
    with open(cached_path, "rb") as f:
        data = f.read()
    j = json.loads(data.decode("utf-8"))
    insts = j["result"] if isinstance(j["result"], list) else j["result"]["instruments"]
    dates = deribit_dates(insts)
    log_ok("deribit", DERIBIT + "/get_instruments",
           {"currency": "BTC", "kind": "option", "expired": "false", "count": 1000},
           len(insts), min(dates).isoformat() if dates else None,
           max(dates).isoformat() if dates else None, sha256_bytes(data), cached_path,
           {"note": "re-logged from cached raw payload after parser crash; earliest_creation_seen=" +
                    str(min(deribit_dates(insts, key="creation_timestamp")) if insts else None)})
    time.sleep(0.3)

    # --- 2) history-depth probe: expired instruments, earliest creation first
    res = fetch_deribit("get_instruments",
                        {"currency": "BTC", "kind": "option", "expired": "true",
                         "count": 100, "sort_by": "creation_timestamp", "reverse": "false"})
    earliest_creation = None
    if res:
        url, params, data, sha, raw_file, j = res
        insts = j["result"] if isinstance(j["result"], list) else j["result"]["instruments"]
        cdates = deribit_dates(insts, key="creation_timestamp")
        if cdates:
            earliest_creation = min(cdates)
        log_ok("deribit", url, params, len(insts),
               min(cdates).isoformat() if cdates else None,
               max(cdates).isoformat() if cdates else None, sha, raw_file,
               {"note": "history-depth probe: earliest expired-instrument creation_date seen=" +
                        str(earliest_creation) + " (sampled page)"})
        time.sleep(0.3)

    # --- 3) book summary (mark/bid/ask IV recorded separately in raw payload)
    res = fetch_deribit("get_book_summary_by_currency", {"currency": "BTC", "kind": "option"})
    book = None
    if res:
        url, params, data, sha, raw_file, j = res
        rows = j["result"] if isinstance(j["result"], list) else j["result"]["instruments"]
        log_ok("deribit", url, params, len(rows), today, today, sha, raw_file,
               {"note": "mark_iv/bid_iv/ask_iv recorded separately per row in raw payload"})
        book = rows
        time.sleep(0.3)

    # --- 4) order books for top-liquidity instruments (cap 20 by open_interest)
    ob_count = 0
    if book:
        top = sorted(book, key=lambda r: (r.get("open_interest") or 0), reverse=True)[:20]
        for r in top:
            res = fetch_deribit("get_order_book", {"instrument_name": r["instrument_name"]})
            if res:
                url, params, data, sha, raw_file, j = res
                ob = j["result"] if isinstance(j["result"], dict) else {}
                log_ok("deribit", url, params, len(ob.get("bids", [])), today, today, sha, raw_file,
                       {"instrument": r["instrument_name"], "depth_levels": len(ob.get("bids", []))})
                ob_count += 1
                time.sleep(0.25)
    print("order books fetched:", ob_count)
    print("earliest BTC option creation (sampled):", earliest_creation)
    print("Deribit phase done:", dt.datetime.now().isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
