"""Generate the fixed synthetic dataset used by the reproducible example and the tests.

Everything is drawn from numpy's PCG64 generator with a fixed seed, so running this script
rewrites identical files (the committed copies in ./data are its output). The files use the
same provider formats as real inputs (Yahoo Finance and FRED), so the example exercises the
same loading code as a live run.

    python examples/synthetic/make_synthetic_data.py            # writes examples/synthetic/data
    python examples/synthetic/make_synthetic_data.py --out DIR

The data are invented. They resemble SPY in scale and behaviour (about 16% volatility with
clustering, occasional negative jumps, quarterly dividends, an equity-index volatility skew)
but carry no information about real markets.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

SEED = 20261247
START, END = "2019-01-02", "2024-12-31"
SNAPSHOT = pd.Timestamp("2024-12-31T15:00:00Z")      # 10:00 New York time
RATE, DIV_YIELD = 0.043, 0.013                       # used only to price the synthetic quotes
EXPIRIES = ["2025-01-17", "2025-02-21", "2025-03-21", "2025-06-20", "2025-12-19"]
MONEYNESS = (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 1.00, 1.03, 1.05, 1.07, 1.10, 1.15, 1.20)


def _bsm(S, K, T, r, q, sig, call):
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if call:
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def _third_fridays(start, end):
    out = []
    for m in pd.date_range(start, end, freq="MS"):
        if m.month in (3, 6, 9, 12):
            fridays = pd.date_range(m, m + pd.offsets.MonthEnd(0), freq="W-FRI")
            out.append(fridays[2])
    return out


def spot_and_dividends(rng):
    days = pd.bdate_range(START, END)
    ex_dates = set(_third_fridays(START, END))
    n = len(days)
    long_run = (0.16 / math.sqrt(252)) ** 2
    v = long_run
    close, open_, var, divs = np.empty(n), np.empty(n), np.empty(n), []
    prev = 250.0
    for i, d in enumerate(days):  # GARCH(1,1)-like clustering plus rare, mostly negative jumps
        jump = rng.normal(-0.015, 0.025) if rng.random() < 0.01 else 0.0
        r = 0.0004 + math.sqrt(v) * rng.standard_normal() + jump
        var[i] = v
        v = 0.05 * long_run + 0.10 * r * r + 0.85 * v
        base = prev
        if d in ex_dates:                       # the price drops by the dividend on the ex-date
            amount = round(prev * DIV_YIELD / 4.0, 3)
            divs.append((d, amount))
            base = prev - amount
        open_[i] = base * math.exp(rng.normal(0.0, 0.003))
        close[i] = base * math.exp(r)
        prev = close[i]
    span = np.sqrt(var) * 0.6
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 1.0, n)) * span)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 1.0, n)) * span)
    volume = np.round(7e7 * np.exp(rng.normal(0.0, 0.35, n)))
    stamps = days.tz_localize("America/New_York")
    spot = pd.DataFrame({"Date": stamps, "Open": open_, "High": high, "Low": low, "Close": close,
                         "Adj Close": close, "Volume": volume.astype("int64")})
    dv = pd.DataFrame({"Date": [pd.Timestamp(d).tz_localize("America/New_York") for d, _ in divs],
                       "Dividends": [a for _, a in divs]})
    return spot, dv


def vix_series(rng) -> pd.DataFrame:
    days = pd.bdate_range(START, END, tz="America/Chicago")
    x, out = 17.0, []
    for _ in days:
        x = x + 0.08 * (17.0 - x) + rng.normal(0.0, 1.2)
        out.append(max(x, 10.5))
    return pd.DataFrame({"Date": days, "Open": out, "High": out, "Low": out, "Close": out,
                         "Adj Close": out, "Volume": 0})


def fred_series(rng, name, knots_t, knots_v) -> pd.DataFrame:
    days = pd.bdate_range(START, END)
    t = np.linspace(0.0, 1.0, len(days))
    path = np.interp(t, knots_t, knots_v) + rng.normal(0.0, 0.01, len(days))
    vals = [f"{max(v, 0.01):.2f}" for v in path]
    for i in rng.choice(len(days), 18, replace=False):  # holidays: FRED leaves the value blank
        vals[i] = ""
    return pd.DataFrame({"observation_date": days.strftime("%Y-%m-%d"), name: vals})


def option_chain(rng, spot: pd.DataFrame) -> pd.DataFrame:
    S = float(spot["Close"].iloc[-1])
    val = SNAPSHOT.tz_localize(None).normalize()
    rows = []
    for exp in EXPIRIES:
        e = pd.Timestamp(exp)
        T = (e - val).days / 365.0
        fwd = S * math.exp((RATE - DIV_YIELD) * T)
        base = 0.150 + 0.012 * math.log(1 + T)            # term structure
        strikes = sorted({5.0 * round(S * m / 5.0) for m in MONEYNESS})
        for K in strikes:
            k = math.log(K / fwd)
            for call in (True, False):
                iv = base - 0.35 * k + 0.60 * k * k + rng.normal(0.0, 0.008)
                price = _bsm(S, K, T, RATE, DIV_YIELD, iv, call)
                rel = float(rng.uniform(0.005, 0.20))
                bid = max(round(price * (1 - rel / 2), 2), 0.0)
                ask = max(round(price * (1 + rel / 2), 2), bid + 0.01)
                traded = SNAPSHOT - pd.Timedelta(seconds=int(rng.integers(60, 1800)))
                if rng.random() < 0.08:
                    traded -= pd.Timedelta(days=2)            # stale quote
                vol = float(rng.integers(0, 5000))
                oi = float(rng.integers(0, 20000))
                rows.append({
                    "contractSymbol": f"SPY{e.strftime('%y%m%d')}{'C' if call else 'P'}{int(round(K * 1000)):08d}",
                    "lastTradeDate": traded.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                    "strike": K, "lastPrice": round(0.5 * (bid + ask), 2),
                    "bid": bid if rng.random() > 0.04 else 0.0, "ask": ask,
                    "change": 0.0, "percentChange": 0.0,
                    "volume": vol if rng.random() > 0.05 else np.nan,
                    "openInterest": oi if rng.random() > 0.03 else np.nan,
                    "impliedVolatility": round(iv + rng.normal(0.0, 0.004), 6),
                    "inTheMoney": (K < S) if call else (K > S),
                    "contractSize": "REGULAR", "currency": "USD",
                })
    return pd.DataFrame(rows)


def main(out: Path) -> None:
    rng = np.random.default_rng(SEED)
    out.mkdir(parents=True, exist_ok=True)
    spot, divs = spot_and_dividends(rng)
    fmt = "%Y-%m-%d %H:%M:%S%z"
    spot.to_csv(out / "spy_spot.csv", index=False, float_format="%.6f", date_format=fmt)
    divs.to_csv(out / "spy_dividends.csv", index=False, date_format=fmt)
    vix_series(rng).to_csv(out / "vix.csv", index=False, float_format="%.4f", date_format=fmt)
    fred_series(rng, "DGS3MO", [0, 0.17, 0.20, 0.50, 0.72, 0.95, 1.0], [2.40, 1.60, 0.10, 0.05, 5.30, 5.20, 4.35]) \
        .to_csv(out / "fred_DGS3MO.csv", index=False)
    fred_series(rng, "DGS1", [0, 0.17, 0.20, 0.50, 0.72, 0.95, 1.0], [2.60, 1.50, 0.15, 0.10, 5.00, 4.90, 4.20]) \
        .to_csv(out / "fred_DGS1.csv", index=False)
    option_chain(rng, spot).to_csv(out / "spy_option_chain.csv", index=False)
    (out / "snapshot_meta.json").write_text(
        json.dumps({"option_chain_fetched_at_utc": SNAPSHOT.isoformat(), "symbol": "SPY",
                    "synthetic": True, "seed": SEED}, indent=2), encoding="utf-8")
    print(f"wrote synthetic dataset to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"))
    main(Path(ap.parse_args().out))
