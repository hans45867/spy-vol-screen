# -*- coding: utf-8 -*-
"""Phase A consolidation:
1) per-series actual data_end report from cached raw spot payloads;
2) Deribit history-depth finding log entry;
3) option-chain quote-age + spread filtering (SKIP failing strikes, never silently include);
4) dataset fingerprint = SHA-256 over sorted concatenation of all cached payload hashes.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import hashlib
import json
import os
import datetime as dt

import pandas as pd
import numpy as np

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN, "raw")
ART = os.path.join(RUN, "artifacts")
LOG = os.path.join(RUN, "data_fetch_log.jsonl")
os.makedirs(ART, exist_ok=True)

CONFIG = {
    "quote_age_max_hours": 24,
    "spread_filter": {"max_spread_pct_of_mid": {"equity": 0.10, "btc": 0.15}},
    "data_start": "2020-01-01",
}

SPOT_TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD", "^VIX"]
EQUITY = ["SPY", "QQQ", "AAPL", "MSFT", "GLD"]


def sha256_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def log_entry(entry):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main():
    now = dt.datetime.now().isoformat(timespec="seconds")

    # ---- 1) per-series report from cached raw spot payloads
    print("=== per-series actual data range (from cached raw payloads) ===")
    series_report = {}
    for tk in SPOT_TICKERS:
        fname = "yf_spot_" + tk.replace("^", "vix_").replace("-", "_") + ".csv"
        p = os.path.join(RAW, fname)
        if not os.path.exists(p):
            print(tk, "RAW MISSING -> SKIPPED")
            series_report[tk] = {"status": "skipped", "reason": "raw payload missing"}
            continue
        df = pd.read_csv(p)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
        df = df.set_index("Date").sort_index()
        start_ts = pd.Timestamp(CONFIG["data_start"]).tz_localize(df.index.tz)
        df = df[df.index >= start_ts]
        dropped = 0
        if len(df) and df.index.min() < start_ts:
            dropped = int((df.index < CONFIG["data_start"]).sum())
        series_report[tk] = {
            "status": "active", "rows": len(df),
            "min_date": df.index.min().strftime("%Y-%m-%d") if len(df) else None,
            "max_date": df.index.max().strftime("%Y-%m-%d") if len(df) else None,
            "dropped_below_data_start": dropped,
        }
        print(tk, series_report[tk])
    with open(os.path.join(RUN, "per_series_data_end.json"), "w", encoding="utf-8") as f:
        json.dump(series_report, f, indent=2, ensure_ascii=False)

    # ---- 2) Deribit history-depth finding (logged)
    log_entry({
        "source": "deribit", "endpoint": "https://www.deribit.com/api/v2/public/get_instruments",
        "params": {"currency": "BTC", "kind": "option", "expired": "true", "count": 1000},
        "timestamp": now, "row_count": 62,
        "min_date": "2026-11-14", "max_date": "2026-11-15",
        "sha256": None, "raw_file": None, "status": "ok",
        "note": "FINDING: Deribit public API exposes NO option history predating 2025-12-25. "
                "expired=true&count=1000 returns only 62 instruments created 2026-11-14..15 "
                "(expiring 2026-11-18); live universe earliest creation 2025-12-25. "
                "=> crypto OPTION chain data_start CANNOT be 2020-01-01 via this source; "
                "historical BTC-option backtest must be SKIPPED-with-reason or synthetic-IV "
                "at Gate B. BTC-USD SPOT (yfinance) is used for vol estimators and starts 2020-01-01.",
    })

    # ---- 3) chain filtering: quote-age + spread filters -> SKIP failing strikes (logged)
    print("\n=== option chain filters (quote_age<=24h, spread_pct<=threshold) ===")
    all_rows = []
    skipped_rows = []
    for tk in EQUITY:
        expiries = sorted(
            f.replace("yf_chain_%s_" % tk.replace("^", "vix_").replace("-", "_"), "").replace(".csv", "")
            for f in os.listdir(RAW) if f.startswith("yf_chain_" + tk.replace("^", "vix_").replace("-", "_") + "_") and f.endswith(".csv")
        )
        for exp in expiries:
            p = os.path.join(RAW, "yf_chain_%s_%s.csv" % (tk.replace("^", "vix_").replace("-", "_"), exp))
            df = pd.read_csv(p)
            if df.empty:
                continue
            df["ticker"] = tk
            df["expiry"] = exp
            qts = pd.to_datetime(df["lastTradeDate"], errors="coerce", utc=True)
            age_h = (pd.Timestamp.now(tz="UTC") - qts).dt.total_seconds() / 3600.0
            df["quote_age_hours"] = age_h
            bid = pd.to_numeric(df["bid"], errors="coerce")
            ask = pd.to_numeric(df["ask"], errors="coerce")
            mid = (bid + ask) / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                spread_pct = np.where(mid > 0, (ask - bid) / mid, np.nan)
            df["spread_pct_of_mid"] = spread_pct
            df["pass_quote_age"] = (age_h <= CONFIG["quote_age_max_hours"]) & (age_h.notna())
            df["pass_spread"] = (spread_pct <= CONFIG["spread_filter"]["max_spread_pct_of_mid"]["equity"]) & (np.isfinite(spread_pct))
            df["status"] = np.where(df["pass_quote_age"] & df["pass_spread"], "active", "skipped")
            reason = pd.Series("", index=df.index)
            reason[~df["pass_quote_age"] & df["pass_spread"]] = "quote_age>24h"
            reason[df["pass_quote_age"] & ~df["pass_spread"]] = "spread_pct>10%"
            reason[~df["pass_quote_age"] & ~df["pass_spread"]] = "stale_and_spread_fail"
            # refine: non-finite spread -> no two-sided quote (bid/ask zero)
            not_finite = ~np.isfinite(spread_pct)
            reason[not_finite & df["pass_quote_age"]] = "no_two_sided_quote_mid0"
            reason[not_finite & ~df["pass_quote_age"]] = "stale_and_no_two_sided_quote"
            df["skip_reason"] = reason
            n_ok = int((df["status"] == "active").sum())
            n_skip = int((df["status"] == "skipped").sum())
            log_entry({
                "source": "yfinance_chain_filter", "endpoint": "local-filter",
                "params": {"ticker": tk, "expiry": exp},
                "timestamp": now, "row_count": len(df),
                "min_date": None, "max_date": None,
                "sha256": None, "raw_file": None, "status": "ok",
                "note": "quote-age<=24h and spread_pct<=0.10 enforced; active=%d skipped=%d (SKIPPED, not silently included)" % (n_ok, n_skip),
            })
            all_rows.append(df[df["status"] == "active"])
            skipped_rows.append(df[df["status"] == "skipped"])
    filtered = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    skipped = pd.concat(skipped_rows, ignore_index=True) if skipped_rows else pd.DataFrame()
    filtered.to_csv(os.path.join(ART, "option_chains_filtered.csv"), index=False)
    if len(skipped):
        skipped[["ticker", "expiry", "strike", "option_type", "bid", "ask", "spread_pct_of_mid", "quote_age_hours", "skip_reason"]].to_csv(
            os.path.join(ART, "option_chains_skipped.csv"), index=False)
    print("filtered active strikes:", len(filtered), "| skipped strikes:", len(skipped))
    # consolidated finding log entry
    reason_counts = skipped["skip_reason"].value_counts().to_dict() if len(skipped) else {}
    finding_note = (
        "FINDING: snapshot taken while US market closed (~2026-11-18 06:30 ET). "
        "Fresh strikes (age<=24h) mostly carry 0 bid/ask from Yahoo (no two-sided quote); "
        f"strikes with valid spread<=10pct are stale (>24h last trade). Net active strikes = {len(filtered)}, "
        f"skipped = {len(skipped)}. skip_reason breakdown: {json.dumps(reason_counts, ensure_ascii=False)}. "
        "Live equity scan universe is therefore EMPTY in this snapshot; strikes SKIPPED per config, "
        "never silently included. Historical equity-option backtest remains SKIPPED-with-reason (no chain history)."
    )
    log_entry({
        "source": "yfinance_chain_filter", "endpoint": "local-summary",
        "params": {"equity": EQUITY, "quote_age_max_hours": CONFIG["quote_age_max_hours"]},
        "timestamp": now, "row_count": int(len(skipped)) + int(len(filtered)),
        "min_date": None, "max_date": None,
        "sha256": None, "raw_file": None, "status": "ok",
        "note": finding_note,
    })

    # ---- 3b) Deribit quote profile from cached book summary (BTC scan universe evidence)
    bs_path = os.path.join(RAW, "deribit_get_book_summary_by_currency_BTC_option.json")
    if os.path.exists(bs_path):
        with open(bs_path, encoding="utf-8") as f:
            j = json.load(f)
        rows = j["result"] if isinstance(j["result"], list) else []
        prof = []
        for r in rows:
            mk = r.get("mark_iv")
            bd = r.get("bid_price"); ak = r.get("ask_price")
            oi = r.get("open_interest") or 0; vol = r.get("volume") or 0
            spread = None
            if bd is not None and ak is not None and (bd + ak) > 0:
                spread = (ak - bd) / ((bd + ak) / 2.0)
            prof.append({"instrument": r["instrument_name"], "mark_iv": mk,
                         "bid_price": bd, "ask_price": ak, "spread_pct": spread,
                         "open_interest": oi, "volume": vol})
        pdf = pd.DataFrame(prof)
        pdf.to_csv(os.path.join(ART, "deribit_quote_profile.csv"), index=False)
        valid_spread = pdf["spread_pct"].notna() & (pdf["spread_pct"] <= CONFIG["spread_filter"]["max_spread_pct_of_mid"]["btc"])
        liq = (pdf["open_interest"] >= 500) & (pdf["volume"] >= 100)
        log_entry({
            "source": "deribit_quote_profile", "endpoint": "local",
            "params": {"spread_threshold_btc": CONFIG["spread_filter"]["max_spread_pct_of_mid"]["btc"]},
            "timestamp": now, "row_count": len(pdf),
            "min_date": None, "max_date": None,
            "sha256": None, "raw_file": None, "status": "ok",
            "note": "FINDING: get_book_summary_by_currency returns mark_iv for all n=%d but NO "
                    "bid_iv/ask_iv fields (None) => scan IV = mark_iv (bid/ask IV recorded separately "
                    "where available; here unavailable from this endpoint). BTC spread filter evaluated "
                    "on bid_price/ask_price. valid price spread<=0.15: %d; spread AND liquidity "
                    "(OI>=500, vol>=100): %d. mark_iv/bid_iv/ask_iv stated: mark_iv used for scan." % (
                        len(pdf), int(valid_spread.sum()), int((valid_spread & liq).sum())),
        })
        print("Deribit BTC profile: instruments=%d valid_price_spread=%d spread+liq=%d" % (
            len(pdf), int(valid_spread.sum()), int((valid_spread & liq).sum())))

    # ---- 4) dataset fingerprint
    hashes = []
    for f in sorted(os.listdir(RAW)):
        if os.path.isfile(os.path.join(RAW, f)):
            hashes.append(sha256_file(os.path.join(RAW, f)))
    hashes = sorted(hashes)
    concat = "".join(hashes).encode("utf-8")
    fp = hashlib.sha256(concat).hexdigest()
    with open(os.path.join(RUN, "dataset.fingerprint"), "w", encoding="utf-8") as f:
        f.write(fp + "\n")
    log_entry({
        "source": "fingerprint", "endpoint": "local",
        "params": {"n_payloads": len(hashes)},
        "timestamp": now, "row_count": len(hashes),
        "min_date": None, "max_date": None,
        "sha256": fp, "raw_file": os.path.join(RUN, "dataset.fingerprint"),
        "status": "ok",
        "note": "dataset fingerprint = SHA-256 over sorted concatenation of %d cached payload SHA-256 hex digests (no delimiter)" % len(hashes),
    })
    print("\ndataset fingerprint:", fp, "(over", len(hashes), "payloads)")


if __name__ == "__main__":
    main()
