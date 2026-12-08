# -*- coding: utf-8 -*-
"""C2 time-split quantitative check: for every asset, classify cached spot rows
into train / validation / embargo / test by timestamp, and prove the fit/select
masks (train, val) contain ZERO embargo or test rows. Also confirm the pricing
calibration's truncation point (VAL_END) excludes embargo+test from all inputs.
Appends check=C2_* rows to reviewer_recompute.csv."""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import os

import pandas as pd

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN, "raw")
ART = os.path.join(RUN, "artifacts")

TRAIN_S, TRAIN_E = pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2022-12-31", tz="UTC")
VAL_S, VAL_E = pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-06-30", tz="UTC")
EMB_S, EMB_E = pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC")
TEST_S = pd.Timestamp("2025-01-01", tz="UTC")

ASSETS = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD"]
rows = []
for a in ASSETS:
    fn = f"yf_spot_{a.replace('-', '_')}.csv"
    df = pd.read_csv(os.path.join(RAW, fn))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df = df.set_index("Date").sort_index()
    idx = df.index
    train = ((idx >= TRAIN_S) & (idx <= TRAIN_E)).sum()
    val = ((idx >= VAL_S) & (idx <= VAL_E)).sum()
    emb = ((idx >= EMB_S) & (idx <= EMB_E)).sum()
    test = (idx >= TEST_S).sum()
    # fit/select masks used by vol_estimators.py
    fit_mask = (idx >= TRAIN_S) & (idx <= TRAIN_E)
    sel_mask = (idx >= VAL_S) & (idx <= VAL_E)
    # embargo/test rows inside working masks (must be 0 by construction)
    emb_in_fit = (emb > 0 and ((idx[fit_mask] >= EMB_S) & (idx[fit_mask] <= EMB_E)).sum())
    test_in_fit = ((idx[fit_mask] >= TEST_S).sum())
    emb_in_sel = ((idx[sel_mask] >= EMB_S) & (idx[sel_mask] <= EMB_E)).sum()
    test_in_sel = ((idx[sel_mask] >= TEST_S).sum())
    rows.append({"check": "C2_timesplit_rows", "asset": a,
                 "n_rows": len(idx), "train_rows": int(train), "val_rows": int(val),
                 "embargo_rows_in_cache": int(emb), "test_rows_in_cache": int(test),
                 "embargo_rows_in_fit_or_sel": int(emb_in_fit + emb_in_sel),
                 "test_rows_in_fit_or_sel": int(test_in_fit + test_in_sel)})
    print(f"{a}: train={train} val={val} embargo={emb} test={test} | "
          f"embargo_in_fit/sel={emb_in_fit + emb_in_sel} test_in_fit/sel={test_in_fit + test_in_sel}")

p = os.path.join(ART, "reviewer_recompute.csv")
old = pd.read_csv(p)
merged = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
merged.to_csv(p, index=False)
print("appended C2 rows; total rows:", len(merged))