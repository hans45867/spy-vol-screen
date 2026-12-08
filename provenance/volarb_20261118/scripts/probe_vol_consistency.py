# -*- coding: utf-8 -*-
"""
probe_vol_consistency.py  (run volarb_20261118, pricing-worker, Gate B t3)
-----------------------------------------------------------------------
Consistency probe: recompute EWMA (lambda from t2 vol_estimates.csv params)
and Yang-Zhang (k=0.34) realized-vol series from the CACHED spot payloads
(runs/volarb_20261118/raw/yf_spot_*.csv) and compare train/validation mean
vols to t2's artifacts/vol_estimates.csv levels.  This anchors the Pricing
Worker's calibrated-vol input to the logged t2 output before any model
calibration.  Read-only probe: writes nothing.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import json
import pandas as pd
import numpy as np

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = RUN + "/raw"
ART = RUN + "/artifacts"

TRAIN_START = pd.Timestamp("2020-01-01")
TRAIN_END = pd.Timestamp("2022-12-31")
VAL_START = pd.Timestamp("2023-01-01")
VAL_END = pd.Timestamp("2024-06-30")
EMBARGO_START = pd.Timestamp("2024-07-01")
TEST_START = pd.Timestamp("2025-01-01")

ASSETS = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD"]
YF_NAME = {a: a.replace("-", "_") for a in ASSETS}  # BTC-USD -> BTC_USD


def ewma_series(close, lam):
    """EWMA vol (RiskMetrics): var_t = lam*var_{t-1} + (1-lam)*r_t^2,
    init with sample variance of the first 21 returns; annualized sqrt(252)."""
    r = np.log(close / close.shift(1)).dropna()
    var0 = r.head(21).var(ddof=1)
    var = np.empty(len(r))
    var[0] = var0
    for i in range(1, len(r)):
        var[i] = lam * var[i - 1] + (1 - lam) * r.iloc[i] ** 2
    return pd.Series(np.sqrt(252.0 * var), index=r.index)


def yang_zhang_series(ohlc, k=0.34):
    """Yang-Zhang variance with Rogers-Satchell overnight+intraday components."""
    o, h, l, c = ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"]
    cprev = c.shift(1)
    ovn = np.log(o / cprev).dropna()          # overnight jump ln(O_t/C_{t-1})
    intra = np.log(c / o).dropna()            # close-to-open ln(C_t/O_t)
    rs = (np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)).dropna()
    so = ovn.var(ddof=1)
    sc = intra.var(ddof=1)
    srs = rs.var(ddof=1)
    # align on common dates
    idx = ovn.index.intersection(intra.index).intersection(rs.index)
    var = pd.Series(so + k * sc + (1 - k) * srs, index=idx)
    return pd.Series(np.sqrt(252.0 * var), index=idx)


ve = pd.read_csv(ART + "/vol_estimates.csv")
print("== t2 params ==")
print(ve[["asset", "estimator", "params", "train_mean_vol", "val_mean_vol"]].to_string())

def load_spot(a):
    df = pd.read_csv(f"{RAW}/yf_spot_{YF_NAME[a]}.csv")
    idx = pd.to_datetime(df["Date"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    df = df.set_index(idx)
    return df[["Open", "High", "Low", "Close"]].astype(float)


print("\n== recompute check ==")
for a in ASSETS:
    spot = load_spot(a)
    close = spot["Close"]
    lam = json.loads(ve.loc[(ve.asset == a) & (ve.estimator == "ewma"), "params"].iloc[0])["lambda"]
    ew = ewma_series(close, lam)
    tr = ew[(ew.index >= TRAIN_START) & (ew.index <= TRAIN_END)]
    vl = ew[(ew.index >= VAL_START) & (ew.index <= VAL_END)]
    yz = yang_zhang_series(spot)
    ytr = yz[(yz.index >= TRAIN_START) & (yz.index <= TRAIN_END)]
    yvl = yz[(yz.index >= VAL_START) & (yz.index <= VAL_END)]
    t2_ew = ve.loc[(ve.asset == a) & (ve.estimator == "ewma"), ["train_mean_vol", "val_mean_vol"]].iloc[0]
    t2_yz = ve.loc[(ve.asset == a) & (ve.estimator == "yang_zhang"), ["train_mean_vol", "val_mean_vol"]].iloc[0]
    print(f"{a:8s} lam={lam:.4f} | EWMA mine(tr,val)=({tr.mean():.6f},{vl.mean():.6f}) t2=({t2_ew.train_mean_vol:.6f},{t2_ew.val_mean_vol:.6f}) | "
          f"YZ   mine(tr,val)=({ytr.mean():.6f},{yvl.mean():.6f}) t2=({t2_yz.train_mean_vol:.6f},{t2_yz.val_mean_vol:.6f}) | "
          f"ewma_delta_tr={abs(tr.mean()-t2_ew.train_mean_vol):.2e} yz_delta_tr={abs(ytr.mean()-t2_yz.train_mean_vol):.2e}")

print("\n== FRED coverage ==")
for f in ["fred_DGS3MO.csv", "fred_DGS1.csv"]:
    col = "DGS3MO" if "DGS3MO" in f else "DGS1"
    fr = pd.read_csv(f"{RAW}/{f}", parse_dates=["observation_date"]).set_index("observation_date")[col].astype(float)
    tr = fr[(fr.index >= TRAIN_START) & (fr.index <= TRAIN_END)]
    vl = fr[(fr.index >= VAL_START) & (fr.index <= VAL_END)]
    print(f"{f:20s} n_train={tr.notna().sum()} n_val={vl.notna().sum()}")
    print(f"  train mean={tr.mean():.4f} val mean={vl.mean():.4f}")

print("\n== window date counts (spot) ==")
for a in ASSETS:
    spot = load_spot(a)
    tr = spot[(spot.index >= TRAIN_START) & (spot.index <= TRAIN_END)]
    vl = spot[(spot.index >= VAL_START) & (spot.index <= VAL_END)]
    emb = spot[(spot.index >= EMBARGO_START) & (spot.index < TEST_START)]
    print(f"{a:8s} train_n={len(tr)} val_n={len(vl)} embargo_n={len(emb)} min={spot.index.min().date()} max={spot.index.max().date()}")
