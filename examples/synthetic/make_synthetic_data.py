"""Generate the fixed synthetic dataset used by the reproducible example and the tests.

Everything is drawn from numpy's PCG64 generator with a fixed seed, so running this script
rewrites byte-identical files (the committed copies in ./data are its output). The files use
the same provider formats as real inputs, so the example exercises the same loading code.

    python examples/synthetic/make_synthetic_data.py            # writes examples/synthetic/data
    python examples/synthetic/make_synthetic_data.py --out DIR

The data are invented. They resemble BTC in scale and behaviour (fat tails, volatility
clustering, a volatility smile) but carry no information about real markets.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

SEED = 20261208
START, END = "2021-01-01", "2024-12-31"
SNAPSHOT = pd.Timestamp("2024-12-31T12:00:00Z")
EXPIRIES = {  # expiry date -> listing date
    "2025-01-31": "2024-10-25",
    "2025-03-28": "2024-06-28",
    "2025-06-27": "2024-03-29",
    "2025-12-26": "2024-01-26",
}
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _bs(S, K, T, r, sig, call):
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if call:
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def spot_series(rng) -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D", tz="UTC")
    n = len(days)
    var = np.empty(n)
    ret = np.empty(n)
    long_run = (0.60 / math.sqrt(365)) ** 2
    v = long_run
    for i in range(n):  # GARCH(1,1)-like clustering plus rare jumps
        eps = rng.standard_normal()
        jump = rng.normal(0.0, 0.07) if rng.random() < 0.015 else 0.0
        ret[i] = 0.0003 + math.sqrt(v) * eps + jump
        var[i] = v
        v = 0.05 * long_run + 0.10 * (ret[i] ** 2) + 0.85 * v
    close = 29000.0 * np.exp(np.cumsum(ret))
    prev = np.r_[29000.0, close[:-1]]
    open_ = prev * np.exp(rng.normal(0.0, 0.002, n))
    span = np.sqrt(var) * 0.6
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 1.0, n)) * span)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 1.0, n)) * span)
    volume = np.round(2.5e10 * np.exp(rng.normal(0.0, 0.35, n)))
    return pd.DataFrame({"Date": days, "Open": open_, "High": high, "Low": low, "Close": close,
                         "Adj Close": close, "Volume": volume.astype("int64")})


def vix_series(rng) -> pd.DataFrame:
    days = pd.bdate_range(START, END, tz="America/Chicago")
    x, out = 20.0, []
    for _ in days:
        x = x + 0.08 * (19.0 - x) + rng.normal(0.0, 1.3)
        out.append(max(x, 10.5))
    return pd.DataFrame({"Date": days, "Open": out, "High": out, "Low": out, "Close": out,
                         "Adj Close": out, "Volume": 0})


def fred_series(rng, name, level) -> pd.DataFrame:
    days = pd.bdate_range(START, END)
    t = np.linspace(0.0, 1.0, len(days))
    path = level(t) + rng.normal(0.0, 0.01, len(days))
    vals = [f"{max(v, 0.01):.2f}" for v in path]
    for i in rng.choice(len(days), 12, replace=False):  # holidays: FRED leaves the value blank
        vals[i] = ""
    return pd.DataFrame({"observation_date": days.strftime("%Y-%m-%d"), name: vals})


def options(rng, spot: pd.DataFrame):
    S = float(spot["Close"].iloc[-1])
    snap_ms = int(SNAPSHOT.timestamp() * 1000)
    book, instruments = [], []
    for exp, listed in EXPIRIES.items():
        e = pd.Timestamp(exp)
        T = (e - SNAPSHOT.tz_localize(None).normalize()).days / 365.0
        base = 0.50 + 0.04 * math.log(1 + T)            # term structure
        for m in (0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5):
            K = round(S * m / 1000.0) * 1000.0
            for call in (True, False):
                if (call and m < 0.8) or (not call and m > 1.2):
                    continue                              # deep ITM: not listed here
                name = f"BTC-{e.day}{MONTHS[e.month - 1]}{e.strftime('%y')}-{int(K)}-{'C' if call else 'P'}"
                k = math.log(K / S)
                iv = base - 0.10 * k + 0.25 * k * k + rng.normal(0.0, 0.035)
                price = _bs(S, K, T, 0.043, iv, call) / S
                rel = float(rng.uniform(0.02, 0.24))
                tick = 0.0001
                bid = max(round(price * (1 - rel / 2) / tick) * tick, 0.0)
                ask = max(round(price * (1 + rel / 2) / tick) * tick, tick)
                listed_ts = pd.Timestamp(listed, tz="UTC") + pd.Timedelta(days=int(rng.integers(0, 45)), hours=8)
                stale = rng.random() < 0.08
                book.append({
                    "instrument_name": name, "mark_iv": round(100 * iv, 2),
                    "bid_price": None if bid <= 0 or rng.random() < 0.05 else round(bid, 4),
                    "ask_price": round(ask, 4), "mark_price": round(price, 8),
                    "open_interest": round(float(rng.uniform(0, 3000)), 1),
                    "volume": round(float(rng.uniform(0, 900)), 1),
                    "underlying_price": round(S, 2), "base_currency": "BTC", "quote_currency": "BTC",
                    "creation_timestamp": snap_ms - int(rng.integers(5_000, 1_800_000))
                    - (2 * 86_400_000 if stale else 0),
                })
                instruments.append({
                    "instrument_name": name, "kind": "option", "option_type": "call" if call else "put",
                    "strike": K, "contract_size": 1.0, "is_active": True, "state": "open",
                    "creation_timestamp": int(listed_ts.timestamp() * 1000),
                    "expiration_timestamp": int((e + pd.Timedelta(hours=8)).tz_localize("UTC").timestamp() * 1000),
                })
    return {"jsonrpc": "2.0", "result": book}, {"jsonrpc": "2.0", "result": instruments}


def main(out: Path) -> None:
    rng = np.random.default_rng(SEED)
    out.mkdir(parents=True, exist_ok=True)
    spot = spot_series(rng)
    spot.to_csv(out / "btc_spot.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d %H:%M:%S%z")
    vix_series(rng).to_csv(out / "vix.csv", index=False, float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S%z")
    fred_series(rng, "DGS3MO", lambda t: 0.05 + 5.3 * np.clip((t - 0.25) / 0.45, 0, 1) - 0.9 * np.clip((t - 0.85) / 0.15, 0, 1)) \
        .to_csv(out / "fred_DGS3MO.csv", index=False)
    fred_series(rng, "DGS1", lambda t: 0.10 + 5.0 * np.clip((t - 0.22) / 0.45, 0, 1) - 0.9 * np.clip((t - 0.80) / 0.20, 0, 1)) \
        .to_csv(out / "fred_DGS1.csv", index=False)
    book, instruments = options(rng, spot)
    (out / "deribit_book_summary.json").write_text(json.dumps(book, indent=1), encoding="utf-8")
    (out / "deribit_instruments.json").write_text(json.dumps(instruments, indent=1), encoding="utf-8")
    (out / "snapshot_meta.json").write_text(
        json.dumps({"book_summary_fetched_at_utc": SNAPSHOT.isoformat(), "synthetic": True, "seed": SEED},
                   indent=2), encoding="utf-8")
    print(f"wrote synthetic dataset to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"))
    main(Path(ap.parse_args().out))
