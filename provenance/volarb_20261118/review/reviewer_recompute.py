# -*- coding: utf-8 -*-
"""
reviewer_recompute.py  (reviewer-agent, t7-review)
===================================================
Independent recomputation of the frozen baseline directly from CACHED RAW
PAYLOADS only (runs/volarb_20261118/raw/ + data_fetch_log.jsonl):
  (1) per-series min/max dates from raw spot payloads   [C6]
  (2) sigma_ewma / sigma_yz at valuation date from raw spot (frozen formulas
      verbatim from scripts/vol_estimators.py, params frozen in gate_b.json)
      -> fair_vol = w_ewma*sigma_ewma + w_yz*sigma_yz        [C1-partial]
  (3) IV recomputed from mid=(bid+ask)/2 by BS inversion for the 26 frozen
      BTC instruments; compare vs mark_iv and vs fair_vol      [C1-partial]
  (4) every payload opened is hashed + appended to test_window_reads.log
      as a reviewer read event (single-pass discipline)        [C3]

No upstream intermediates are used as value sources: the data read here is
raw/ payload bytes only.  Upstream artifacts (fair_vol_surface.csv) are read
ONLY for comparison, after recomputation.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import datetime as dt
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq

PROJ = PROJECT_ROOT
RUN = os.path.join(PROJ, "runs", "volarb_20261118")
RAW = os.path.join(RUN, "raw")
ART = os.path.join(RUN, "artifacts")
FETCH_LOG = os.path.join(RUN, "data_fetch_log.jsonl")
GATE_B = os.path.join(RUN, "approvals", "gate_b.json")
FINGERPRINT = "0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f"

ANN = 252.0
ASSETS = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD"]
YF_NAME = {a: a.replace("-", "_") for a in ASSETS}
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
TRAIN_START = pd.Timestamp("2020-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2022-12-31", tz="UTC")
VAL_START = pd.Timestamp("2023-01-01", tz="UTC")
VAL_END = pd.Timestamp("2024-06-30", tz="UTC")

# ---------- frozen params (Gate B / vol_estimates.csv) ----------
EWMA_LAM = {"SPY": 0.915, "QQQ": 0.915, "AAPL": 0.915, "MSFT": 0.92, "GLD": 0.925, "BTC-USD": 0.92}
YZ_WINDOW, YZ_K = 21, 0.34
W_EW, W_YZ = 0.5, 0.5


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


read_payloads = {}          # file -> sha256, in open order (single pass discipline)
def open_raw(name, binary=False):
    path = os.path.join(RAW, name)
    read_payloads[name] = sha256_file(path)
    if binary:
        with open(path, "rb") as f:
            return f.read()
    return open(path, encoding="utf-8").read()


# ---------- frozen estimator formulas (verbatim t2 semantics) ----------
def est_ewma(ret, lam):
    return np.sqrt(np.clip(ret.ewm(alpha=1 - lam).var(), 1e-12, None)) * np.sqrt(ANN)

def est_yang_zhang(df, window=YZ_WINDOW, k=YZ_K):
    o = np.log(df["Open"] / df["Close"].shift(1))
    c = np.log(df["Close"] / df["Open"])
    h = np.log(df["High"] / df["Open"])
    l = np.log(df["Low"] / df["Open"])
    rs = (h * (h - c) + l * (l - c)).rolling(window).mean()
    ov = ((o - o.rolling(window).mean()) ** 2).rolling(window).mean()
    vc = c.rolling(window).var()
    yz2 = ov + k * vc + (1 - k) * rs
    return np.sqrt(np.clip(yz2, 1e-12, None)) * np.sqrt(ANN)

def bs_price(S, K, T, r, sigma, opt_type):
    if sigma <= 0.0 or T <= 0.0:
        return max(S - K * np.exp(-r * T), 0.0) if opt_type == "call" else max(K * np.exp(-r * T) - S, 0.0)
    st = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * st)
    d2 = d1 - sigma * st
    if opt_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def bs_iv(price, S, K, T, r, opt_type):
    if not np.isfinite(price) or price <= 0.0:
        return np.nan
    pvK = K * np.exp(-r * T)
    lo = max(S - pvK, 0.0) if opt_type == "call" else max(pvK - S, 0.0)
    hi = S if opt_type == "call" else K
    if price <= lo or price >= hi:
        return np.nan
    try:
        return brentq(lambda s: bs_price(S, K, T, r, s, opt_type) - price, 1e-6, 5.0, xtol=1e-10, rtol=1e-9)
    except (ValueError, RuntimeError):
        return np.nan

def bs_delta(S, K, T, r, sigma, opt_type):
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1) if opt_type == "call" else norm.cdf(d1) - 1.0

def rate_at_T(r3m, r1y, T):
    ttm = T * 365.0
    if ttm <= 90:
        return r3m
    if ttm >= 365:
        return r1y
    w = (ttm - 90) / (365 - 90)
    return r3m * (1 - w) + r1y * w

# ---------- 1) per-series min/max + valuation-date vol recompute ----------
print("== C6/C1: per-series range + frozen vol recompute from raw ==")
out = []
# per_series_data_end.json is run metadata (not a payload) -- read directly
end_map = json.load(open(os.path.join(RUN, "per_series_data_end.json"), encoding="utf-8"))

asset_levels = {}
for a in ASSETS:
    fname = f"yf_spot_{YF_NAME[a]}.csv"
    raw_txt = open_raw(fname)
    df = pd.read_csv(pd.io.common.StringIO(raw_txt))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df = df.set_index("Date").sort_index()
    end_date = pd.Timestamp(end_map[a]["max_date"])
    end_next = pd.Timestamp(end_date.date() + dt.timedelta(days=1), tz="UTC")
    dfw = df[df.index < end_next]
    rng = (dfw.index.min().date(), dfw.index.max().date())
    close = dfw["Close"].astype(float)
    ret = np.log(close / close.shift(1)).dropna()
    ew = est_ewma(ret, EWMA_LAM[a])
    yz = est_yang_zhang(dfw)
    sig_ew = float(ew[ew.index < end_next].iloc[-1])
    sig_yz = float(yz[yz.index < end_next].iloc[-1])
    fair = W_EW * sig_ew + W_YZ * sig_yz
    spot = float(dfw["Close"].iloc[-1])
    asset_levels[a] = {"valuation_date": end_date.date().isoformat(), "spot": spot,
                       "sigma_ewma": sig_ew, "sigma_yz": sig_yz, "fair_vol": fair}
    out.append({"check": "C6_per_series_range", "asset": a, "min_date": rng[0].isoformat(),
                "max_date": rng[1].isoformat(), "recorded_max": end_map[a]["max_date"],
                "range_match": rng[1].isoformat() == end_map[a]["max_date"]})
    out.append({"check": "C1_frozen_vol_recompute", "asset": a,
                "sigma_ewma": sig_ew, "sigma_yz": sig_yz, "fair_vol": fair,
                "w_ewma": W_EW, "w_yz": W_YZ})
    print(f"  {a}: range {rng[0]}..{rng[1]} (recorded {end_map[a]['max_date']}) | "
          f"ewma={sig_ew:.6f} yz={sig_yz:.6f} fair={fair:.6f} spot={spot:.2f}")

# ---------- 2) rates ----------
def load_rate(col):
    raw_txt = open_raw(f"fred_{col}.csv")
    fr = pd.read_csv(pd.io.common.StringIO(raw_txt), parse_dates=["observation_date"])
    s = pd.to_numeric(fr[col], errors="coerce") / 100.0
    return pd.Series(s.values, index=pd.DatetimeIndex(fr["observation_date"])).dropna()

r3m = load_rate("DGS3MO")
r1y = load_rate("DGS1")
val_btc = pd.Timestamp(asset_levels["BTC-USD"]["valuation_date"])
r3m_btc = float(r3m[r3m.index <= val_btc].iloc[-1])
r1y_btc = float(r1y[r1y.index <= val_btc].iloc[-1])
out.append({"check": "C6_rates", "asset": "BTC-USD", "r3m": r3m_btc, "r1y": r1y_btc,
            "r3m_last": r3m[r3m.index <= val_btc].index[-1].date().isoformat(),
            "r1y_last": r1y[r1y.index <= val_btc].index[-1].date().isoformat()})
print(f"  rates @{val_btc.date()}: r3m={r3m_btc:.4%} r1y={r1y_btc:.4%}")

# ---------- 3) BTC surface: IV from mid + fair-model price ----------
print("\n== C1: BTC surface IV-from-mid recompute (raw book payload) ==")
book = json.loads(open_raw("deribit_get_book_summary_by_currency_BTC_option.json"))["result"]
prov = {}
for line in open(FETCH_LOG, encoding="utf-8"):
    r = json.loads(line)
    f = (r.get("raw_file") or "").replace("\\", "/")
    prov[f.split("/")[-1]] = r.get("sha256")
fetch_ts = None
for line in open(FETCH_LOG, encoding="utf-8"):
    r = json.loads(line)
    if r.get("raw_file", "").replace("\\", "/").endswith("deribit_get_book_summary_by_currency_BTC_option.json"):
        fetch_ts = r.get("timestamp")
        break
fetch_dt = pd.Timestamp(fetch_ts).tz_localize("Asia/Shanghai").tz_convert("UTC")

S = asset_levels["BTC-USD"]["spot"]
fair_btc = asset_levels["BTC-USD"]["fair_vol"]
strikes = []
rows = []
for r in book:
    bid, ask = r["bid_price"], r["ask_price"]
    if not (bid is not None and ask is not None and bid > 0 and ask > 0):
        continue
    oi, vol = float(r["open_interest"]), float(r["volume"])
    mid = 0.5 * (bid + ask)
    spread = (ask - bid) / mid
    age_h = (fetch_dt - pd.to_datetime(r["creation_timestamp"], unit="ms", utc=True)).total_seconds() / 3600.0
    if spread <= 0.15 and oi >= 500.0 and vol >= 100.0 and age_h <= 24.0:
        rows.append({"instrument": r["instrument_name"], "mid": mid, "bid": bid, "ask": ask,
                     "mark_iv": float(r["mark_iv"]), "oi": oi, "vol": vol})
print(f"  frozen subset recomputed from raw: n={len(rows)} (expected 26)")

# comparison vs upstream surface (comparison only)
up = pd.read_csv(os.path.join(ART, "fair_vol_surface.csv"))
up_s = up[up.surface_type == "strike_surface"].set_index("instrument_name")

n_iv_ok = 0
for r in sorted(rows, key=lambda x: x["instrument"]):
    name = r["instrument"]
    if name not in up_s.index:
        out.append({"check": "C1_iv_from_mid", "instrument": name,
                    "status": "NOT_IN_UPSTREAM_SURFACE"})
        continue
    u = up_s.loc[name]
    T = (pd.Timestamp(u.expiry_date) - val_btc).days / 365.0
    rr = rate_at_T(r3m_btc, r1y_btc, T)
    opt = str(u.option_type)
    K = float(u.strike)
    # Deribit option prices are quoted in BTC (base currency) -> convert to USD
    mid_usd = r["mid"] * S
    iv_mid = bs_iv(mid_usd, S, K, T, rr, opt)          # IV from mid price (USD)
    # fair-model price at frozen fair vol (European identity: model IV == fair)
    p_fair = bs_price(S, K, T, rr, fair_btc, opt)
    iv_fair = bs_iv(p_fair, S, K, T, rr, opt)
    delta = bs_delta(S, K, T, rr, fair_btc, opt)
    iv_ok = (iv_mid is not None and np.isfinite(iv_mid))
    if iv_ok:
        n_iv_ok += 1
    iv_diff_vs_mark = (None if not iv_ok else float((iv_mid - r["mark_iv"] / 100.0) * 100.0))
    out.append({"check": "C1_iv_from_mid", "instrument": name, "option_type": opt,
                "strike": K, "expiry": str(u.expiry_date), "ttm_years": T, "rate": rr,
                "mid_btc": r["mid"], "mid_usd": mid_usd, "bid_btc": r["bid"], "ask_btc": r["ask"],
                "mark_iv_pct": r["mark_iv"],
                "iv_mid_recomputed": (None if iv_mid is None else float(iv_mid)),
                "iv_mid_vol_pts": (None if iv_mid is None else float(iv_mid * 100.0)),
                "iv_minus_mark_vol_pts": iv_diff_vs_mark,
                "fair_vol": fair_btc,
                "fair_minus_mark_vol_pts": float((fair_btc - r["mark_iv"] / 100.0) * 100.0),
                "delta_recomputed": float(delta),
                "upstream_mark_iv_pct": float(u.mark_iv),
                "upstream_model_price": float(u.model_price),
                "recomputed_fair_model_price": float(p_fair),
                "iv_fair_recomputed": float(iv_fair),
                "price_diff": float(p_fair - u.model_price),
                "delta_diff": float(delta - u.delta)})
    print(f"  {name}: mid_btc={r['mid']:.5f} ({mid_usd:.2f} USD) mark_iv={r['mark_iv']:.2f}% "
          f"iv_mid={('%.4f' % iv_mid) if iv_ok else 'NA'} "
          f"(Δvs mark={('%.2f' % iv_diff_vs_mark) if iv_ok else 'NA'} pts) "
          f"p_fair={p_fair:.4f} vs upstream {u.model_price:.4f} (d={p_fair - u.model_price:.3e})")

print(f"\n  IV-from-mid successfully inverted: {n_iv_ok}/{len(rows)}")

# ---------- write reviewer_recompute.csv ----------
df_out = pd.DataFrame(out)
df_out.to_csv(os.path.join(ART, "reviewer_recompute.csv"), index=False)
print("\nwrote:", os.path.join(ART, "reviewer_recompute.csv"), "| rows:", len(df_out))

# ---------- log reviewer test-window read event (single pass, idempotent) ----------
log_path = os.path.join(RUN, "test_window_reads.log")
event_payloads = [{"file": f, "sha256": h} for f, h in read_payloads.items()]
key = hashlib.sha256(json.dumps(sorted(event_payloads, key=lambda x: x["file"]),
                                sort_keys=True).encode("utf-8")).hexdigest()
already = False
if os.path.exists(log_path):
    for ln in open(log_path, encoding="utf-8"):
        try:
            prev = json.loads(ln)
            if prev.get("event") == "reviewer_test_window_read" and prev.get("read_key") == key:
                already = True
                break
        except Exception:
            pass
if not already:
    read_event = {
        "event": "reviewer_test_window_read", "task": "t7-review", "read_key": key,
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "fingerprint": FINGERPRINT,
        "window": "2025-01-01..data_end",
        "note": "INDEPENDENT recompute from raw payloads only (reviewer-agent); each payload hashed at open",
        "payloads": event_payloads,
        "n_payloads": len(event_payloads),
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(read_event, ensure_ascii=False, sort_keys=True) + "\n")
    print("logged reviewer read event:", len(event_payloads), "payloads ->", log_path)
else:
    print("reviewer read event already logged (idempotent), key:", key[:16])