"""Independent recomputation of the run's key numbers from the raw input files.

This module deliberately does not import the pipeline's estimator, scan or simulation
code. It re-implements the few formulas it needs in a different style (vectorised numpy,
its own Black-Scholes and root finder) and compares against what the pipeline wrote.
Every check returns PASS or FAIL with the largest difference found.

Checks:
  R1 fair vol        EWMA + Yang-Zhang blend at the valuation date, from the raw spot CSV
  R2 divergence      mark IV - fair vol for every screened instrument
  R3 z / BH q        cross-sectional z-scores and Benjamini-Hochberg q-values
  R4 cost in vol pts round-trip cost / vega
  R5 P&L identity    net = gross + interest - costs on every daily row, every scenario
  R6 totals          scenario totals equal the sum of their tickets
  R7 gross re-price  official-scenario gross P&L of every ticket re-priced independently
  R8 frictionless    the frictionless scenario has zero costs
Diagnostic (reported, not pass/fail):
  D1 mid-quote IV    IV implied by the bid/ask mid vs Deribit's mark IV
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def _ncdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sig, is_call):
    S, K, T, r, sig = (np.asarray(a, dtype=float) for a in (S, K, T, r, sig))
    st = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * st)
    d2 = d1 - sig * st
    call = S * _ncdf(d1) - K * np.exp(-r * T) * _ncdf(d2)
    put = K * np.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)
    delta = np.where(is_call, _ncdf(d1), _ncdf(d1) - 1.0)
    return np.where(is_call, call, put), delta


def _implied_vol(price, S, K, T, r, is_call):
    """Bisection (not Brent) so the root finder differs from the pipeline's."""
    lo, hi = 1e-4, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        p, _ = _bs(S, K, T, r, mid, is_call)
        if float(p) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _check(name, diff, tol, detail=""):
    diff = float(np.nanmax(np.abs(diff))) if np.size(diff) else 0.0
    return {"check": name, "status": "PASS" if diff <= tol else "FAIL",
            "max_abs_diff": diff, "tolerance": tol, "detail": detail}


def _read_spot(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None).dt.normalize()
    return df[~df.index.duplicated()].sort_index()


def run_checks(cfg: dict, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    tol = float(cfg["checks"]["tolerance"])
    data_dir = Path(cfg["data"]["dir"])
    files = cfg["data"]["files"]
    frozen = json.loads((out_dir / "frozen_params.json").read_text(encoding="utf-8"))
    fv = json.loads((out_dir / "fair_vol.json").read_text(encoding="utf-8"))
    surf = pd.read_csv(out_dir / "screen_universe.csv")
    results, diagnostics = [], {}

    # R1 fair vol from the raw spot file
    spot = _read_spot(data_dir / files["btc_spot"])
    vd = pd.Timestamp(fv["valuation_date"])
    s = spot[spot.index <= vd]
    ann = math.sqrt(float(cfg["volatility"]["annualization_days"]))
    lam = float(frozen["ewma_lambda"])
    lr = np.log(s["Close"].to_numpy(float)[1:] / s["Close"].to_numpy(float)[:-1])
    # pandas ewm(alpha, adjust=True).var() (bias-corrected) written out explicitly
    a = 1.0 - lam
    w = (1 - a) ** np.arange(len(lr))[::-1]
    mean = np.sum(w * lr) / np.sum(w)
    var = np.sum(w * (lr - mean) ** 2) / np.sum(w)
    var *= np.sum(w) ** 2 / (np.sum(w) ** 2 - np.sum(w ** 2))
    sig_ew = math.sqrt(max(var, 1e-12)) * ann
    n = int(cfg["volatility"]["window"])
    k = float(cfg["volatility"]["yang_zhang_k"])
    o = np.log(s["Open"].to_numpy(float)[1:] / s["Close"].to_numpy(float)[:-1])[-(2 * n - 1):]
    tail = s.iloc[-n:]
    c = np.log(tail["Close"] / tail["Open"]).to_numpy()
    h = np.log(tail["High"] / tail["Open"]).to_numpy()
    lo_ = np.log(tail["Low"] / tail["Open"]).to_numpy()
    rs = np.mean(h * (h - c) + lo_ * (lo_ - c))
    # overnight term: mean over the last n days of the squared deviation from each day's
    # own trailing n-day mean (what the rolling formula computes)
    o_last = o[-n:]
    o_means = np.array([o[i:i + n].mean() for i in range(len(o) - n + 1)])[-n:]
    ov = np.mean((o_last - o_means) ** 2)
    vc = np.var(c, ddof=1)
    sig_yz = math.sqrt(max(ov + k * vc + (1 - k) * rs, 1e-12)) * ann
    wts = cfg["volatility"]["blend_weights"]
    fair = float(wts["ewma"]) * sig_ew + float(wts["yang_zhang"]) * sig_yz
    results.append(_check("R1 fair vol from raw spot", [fair - fv["fair_vol"]], 1e-9,
                          f"recomputed {fair:.8f} vs pipeline {fv['fair_vol']:.8f}"))

    if surf.empty:
        results.append({"check": "R2-R4 scan", "status": "PASS", "max_abs_diff": 0.0, "tolerance": tol,
                        "detail": "empty screened universe; nothing to recompute"})
    else:
        # R2 divergence
        div = surf["mark_iv_pct"].to_numpy() - 100.0 * fair
        results.append(_check("R2 divergence = mark IV - fair vol", div - surf["divergence_vol_pts"], 1e-6))
        # R3 z and BH q
        z = (div - div.mean()) / div.std(ddof=1) if len(div) > 1 else np.zeros_like(div)
        p = 2 * (1 - _ncdf(np.abs(z)))
        m = len(p)
        order = np.argsort(p)
        q_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
        q = np.empty(m)
        q[order] = np.minimum(q_sorted, 1.0)
        results.append(_check("R3 z-scores", z - surf["z"], 1e-9))
        results.append(_check("R3 BH q-values", q - surf["q_bh"], 1e-9))
        # R4 cost in vol points
        T, r, K, S0 = (surf[c_].to_numpy(float) for c_ in ("ttm_years", "rate", "strike", "spot"))
        d1 = (np.log(S0 / K) + (r + 0.5 * fair ** 2) * T) / (fair * np.sqrt(T))
        vega = S0 * np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) * np.sqrt(T) / 100.0
        cost = surf["cost_usd_roundtrip"].to_numpy() / vega
        results.append(_check("R4 cost in vol points", (cost - surf["cost_vol_pts"]) / np.maximum(1, cost),
                              1e-9, "relative difference"))
        # D1 diagnostic: IV implied by the mid quote vs mark IV (vol pts)
        is_call = (surf["option_type"] == "call").to_numpy()
        mid_iv = [100 * _implied_vol(mid * sp, sp, kk, tt, rr, cc) for mid, sp, kk, tt, rr, cc in
                  zip(surf["mid"], S0, K, T, r, is_call)]
        gap = np.array(mid_iv) - surf["mark_iv_pct"].to_numpy()
        diagnostics["D1_mid_iv_minus_mark_iv_vol_pts"] = {
            "min": float(np.min(gap)), "median": float(np.median(gap)), "max": float(np.max(gap))}

    # R5-R8 on the scenario P&L
    daily_path = out_dir / "scenario_daily.csv"
    if daily_path.exists() and daily_path.stat().st_size > 0:
        daily = pd.read_csv(daily_path)
        resid = daily["gross_usd"] + daily["interest_usd"] - daily["costs_usd"] - daily["net_usd"]
        parts = daily[["option_spread_usd", "hedge_cost_usd", "impact_usd", "commission_usd"]].sum(axis=1)
        results.append(_check("R5 net = gross + interest - costs (every row)", resid, 1e-6))
        results.append(_check("R5 costs = sum of cost components (every row)", parts - daily["costs_usd"], 1e-6))
        summary = pd.read_csv(out_dir / "cost_sensitivity.csv").set_index("scenario")
        per_t = daily.groupby("scenario")["net_usd"].sum()
        results.append(_check("R6 scenario net = sum over tickets",
                              (per_t - summary.loc[per_t.index, "net_usd"]).to_numpy(), 1e-6))
        results.append(_gross_reprice(cfg, data_dir, files, daily, out_dir))
        if "frictionless" in summary.index:
            results.append(_check("R8 frictionless scenario has zero costs",
                                  [summary.loc["frictionless", "costs_usd"]], 1e-12))
    report = {"checks": results, "diagnostics": diagnostics,
              "all_passed": all(c_["status"] == "PASS" for c_ in results)}
    (out_dir / "checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _fred_daily(path: Path):
    """FRED series -> function(date ordinal) giving the linearly interpolated rate (decimal)."""
    f = pd.read_csv(path)
    d = pd.to_datetime(f.iloc[:, 0], errors="coerce")
    v = pd.to_numeric(f.iloc[:, 1], errors="coerce")
    ok = d.notna() & v.notna()
    x = d[ok].map(pd.Timestamp.toordinal).to_numpy(float)
    y = v[ok].to_numpy(float) / 100.0
    return lambda ords: np.interp(ords, x, y)


def _gross_reprice(cfg, data_dir, files, daily, out_dir):
    """Re-derive every official-scenario ticket path independently:

    1. option marks re-priced with this module's own Black-Scholes, its own rate curve
       (built from the FRED files) and the snapshot mark IV;
    2. hedge recomputed as -s * delta * size from the same independent pricing;
    3. gross P&L rebuilt as s*(V_t - V_{t-1})*size + h_{t-1}*(S_t - S_{t-1}) from the raw spot.
    Returns the largest relative error over all three.
    """
    off = daily[daily["scenario"] == "official"]
    tickets = pd.read_csv(out_dir / "tickets.csv")
    surf = pd.read_csv(out_dir / "screen_universe.csv").set_index("instrument")
    spot = _read_spot(data_dir / files["btc_spot"])["Close"].astype(float)
    r3 = _fred_daily(data_dir / files["rate_3m"])
    r1 = _fred_daily(data_dir / files["rate_1y"])
    dpy = float(cfg["simulation"]["days_per_year"])
    every_n = int((cfg["simulation"]["scenarios"].get("official") or {}).get("hedge_every_n", 1))
    worst = 0.0
    for t in tickets.itertuples():
        rows = off[off["ticket_id"] == t.ticket_id]
        if rows.empty:
            continue
        info = surf.loc[t.instrument]
        dates = pd.to_datetime(rows["date"])
        S = spot.reindex(dates).to_numpy()
        ttm = np.maximum((pd.Timestamp(info["expiry"]) - dates).dt.days.to_numpy() / dpy, 1e-6)
        ords = dates.map(pd.Timestamp.toordinal).to_numpy(float)
        days = ttm * 365.0
        w = np.clip((days - 90) / (365 - 90), 0.0, 1.0)
        r = r3(ords) * (1 - w) + r1(ords) * w
        is_call = info["option_type"] == "call"
        V, delta = _bs(S, float(info["strike"]), ttm, r, float(info["mark_iv_pct"]) / 100.0, is_call)
        size = int(t.size_contracts)
        s = -1.0 if t.side == "short_vol" else 1.0
        h = -s * delta * size
        if every_n > 1:  # hold the hedge between rebalance days
            idx = np.arange(len(h))
            h = h[(idx // every_n) * every_n]
        gross = np.r_[0.0, s * np.diff(V) * size + h[:-1] * np.diff(S)]
        scale = max(1.0, float(np.max(np.abs(V * size))))
        worst = max(worst,
                    float(np.max(np.abs(V * size - rows["option_mark_usd"].to_numpy()))) / scale,
                    float(np.max(np.abs(h - rows["hedge_btc"].to_numpy()))),
                    float(np.max(np.abs(gross - rows["gross_usd"].to_numpy()))) / scale)
    return _check("R7 official scenario re-priced independently (marks, hedge, gross)", [worst], 1e-6,
                  "own Black-Scholes, own FRED interpolation, raw spot; relative to the largest mark")
