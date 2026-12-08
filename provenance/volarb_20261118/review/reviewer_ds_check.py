# -*- coding: utf-8 -*-
"""
reviewer_ds_check.py  (reviewer-agent, t7-review — C5 Deflated-Sharpe half)
Recompute Sharpe/Deflated-Sharpe EXACTLY per scripts/backtest_engine.py
(daily_metrics + deflated_sharpe) from the t6 pnl_series.csv, and compare to
tail_risk.csv. Values originate from t6's P&L series (derived downstream of raw);
this is a formula/consistency recomputation, not a value source. Deflated-Sharpe
additionally requires n_trials=72 (verified in C4).
Writes reviewer_ds_recompute.csv. Safe no-op if t6 artifacts absent.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
ART = os.path.join(RUN, "artifacts")
PNL = os.path.join(ART, "pnl_series.csv")
TAIL = os.path.join(ART, "tail_risk.csv")
N_TRIALS = 72
ANN = 252.0
EULER = 0.5772156649015329

if not os.path.exists(PNL):
    print("PENDING: pnl_series.csv not present yet (t6 not run)")
    raise SystemExit(0)

pnl = pd.read_csv(PNL)
print("pnl_series rows:", len(pnl), "| cols:", list(pnl.columns))
print("label values:", pnl["label"].unique() if "label" in pnl.columns else "MISSING label column")

# portfolio daily aggregation (same as engine)
daily = pnl.groupby("date").agg(
    gross=("gross_pnl_usd", "sum"), net=("net_pnl_usd", "sum"),
    option_cost=("option_costs_usd", "sum"), hedge_cost=("hedge_costs_usd", "sum"),
    impact=("impact_usd", "sum"), commission=("commission_usd", "sum")).reset_index()
daily = daily.sort_values("date")
net_s = pd.Series(daily["net"].values, index=pd.to_datetime(daily["date"])).dropna()
gross_s = pd.Series(daily["gross"].values, index=pd.to_datetime(daily["date"])).dropna()

def metrics(s):
    out = {"n_days": len(s), "total_pnl_usd": float(s.sum()), "mean_daily": float(s.mean()),
           "std_daily": float(s.std(ddof=1))}
    out["sharpe_ann"] = float(s.mean() / s.std(ddof=1) * math.sqrt(ANN)) if s.std(ddof=1) > 0 else 0.0
    cum = s.cumsum(); out["max_drawdown_usd"] = float((cum - cum.cummax()).min())
    for q in (0.95, 0.99):
        thr = np.percentile(s.values, (1 - q) * 100)
        out["VaR%.0f_usd" % (q * 100)] = float(-thr)
        tail = s[s <= thr]
        out["CVaR%.0f_usd" % (q * 100)] = float(-tail.mean()) if len(tail) else 0.0
    return out

def dsharpe(s, n_trials=N_TRIALS):
    if len(s) < 3:
        return {"deflated_sharpe_p": float("nan"), "sr0": float("nan"), "sr_obs": float("nan")}
    sr = s.mean() / s.std(ddof=1) * math.sqrt(len(s))
    g3 = float(skew(s.values)); g4 = float(kurtosis(s.values, fisher=True))
    var = max(1.0 / (len(s) - 1) * (1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2) + 1e-12, 1e-12)
    sd = math.sqrt(var)
    z1 = norm.ppf(1 - 1.0 / n_trials); z2 = norm.ppf(1 - 1.0 / (n_trials * math.exp(1)))
    sr0 = ((1 - EULER) * z1 + EULER * z2) * sd
    p = float(norm.cdf((sr - sr0) / sd))
    return {"deflated_sharpe_p": p, "sr0": float(sr0), "sr_obs": float(sr)}

rows = []
for label, s in (("PORTFOLIO_NET", net_s), ("PORTFOLIO_GROSS", gross_s)):
    m = metrics(s); m.update(dsharpe(s)); m["series"] = label
    rows.append(m)
mine = pd.DataFrame(rows)
print("\n== reviewer recomputed ==")
print(mine[["series", "n_days", "total_pnl_usd", "sharpe_ann", "deflated_sharpe_p", "sr0", "sr_obs"]].to_string(index=False))

comp = {}
if os.path.exists(TAIL):
    tail = pd.read_csv(TAIL)
    print("\n== t6 tail_risk.csv ==")
    cols = ["series", "n_days", "total_pnl_usd", "sharpe_ann", "deflated_sharpe_p", "sr0", "sr_obs"]
    print(tail[[c for c in cols if c in tail.columns]].head(4).to_string(index=False))
    for _, t in tail.iterrows():
        m = mine[mine["series"] == t["series"]]
        if len(m) == 0:
            continue
        m = m.iloc[0]
        d = {}
        for k in ("sharpe_ann", "deflated_sharpe_p", "sr0", "sr_obs", "total_pnl_usd"):
            if k in tail.columns and pd.notna(t.get(k)):
                d[k] = abs(float(m[k]) - float(t[k]))
        comp[t["series"]] = d
    print("\nmax |recompute - t6| per series:")
    for k, v in comp.items():
        print(" ", k, {kk: f"{vv:.3e}" for kk, vv in v.items()})

out = os.path.join(ART, "reviewer_ds_recompute.csv")
mine.to_csv(out, index=False)
print("\nwrote:", out)