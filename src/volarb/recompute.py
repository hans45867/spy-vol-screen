"""Independent recomputation of the run's key numbers from the raw input files.

This module deliberately does not import the pipeline's estimator, scan or simulation
code. It re-implements the few formulas it needs in a different style (vectorised numpy,
its own Black-Scholes and root finder) and compares against what the pipeline wrote.
Every check returns PASS or FAIL with the largest difference found.

Checks:
  R0 dividend yield  trailing 12-month dividends / spot, from the raw dividends CSV
  R1 fair vol        EWMA + Yang-Zhang blend at the valuation date, from the raw spot CSV
  R2 implied vol     IV re-derived from each bid/ask mid (own pricer, bisection)
  R2 divergence      IV - fair vol for every screened contract
  R3 z / BH q        cross-sectional z-scores and Benjamini-Hochberg q-values
  R4 cost in vol pts round-trip cost / vega per contract
  R5 P&L identity    net = gross + dividends + interest - costs on every daily row, every scenario
  R6 totals          scenario totals equal the sum of their tickets
  R7 replay          official-scenario rolls, marks, hedge, gross P&L and dividend cash re-derived
  R8 frictionless    the frictionless scenario has zero costs
A check that cannot run is reported as SKIPPED with the reason, never as PASS. A skip is
"expected" when there was nothing to check (for example no contract covered its costs, so
there is no scenario to replay) and "unexpected" when an output file it needs is missing;
an unexpected skip means the run is not verified (`all_passed` is false).
Diagnostic (reported, not pass/fail):
  D1 vendor IV       our IV minus the implied vol Yahoo Finance reports for the same contract
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import RequiredDataError

REQUIRED_OUTPUTS = ("frozen_params.json", "fair_vol.json", "screen_universe.csv")
SCENARIO_CHECKS = ("R5 net = gross + dividends + interest - costs (every row)",
                   "R5 costs = sum of cost components (every row)",
                   "R6 scenario net = sum over tickets",
                   "R7 official scenario replayed independently (rolls, marks, hedge, gross, dividends)",
                   "R8 frictionless scenario has zero costs")


def _ncdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sig, is_call, q=0.0):
    S, K, T, r, sig, q = (np.asarray(a, dtype=float) for a in (S, K, T, r, sig, q))
    st = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * st)
    d2 = d1 - sig * st
    fs, pk = S * np.exp(-q * T), K * np.exp(-r * T)
    call = fs * _ncdf(d1) - pk * _ncdf(d2)
    put = pk * _ncdf(-d2) - fs * _ncdf(-d1)
    delta = np.exp(-q * T) * np.where(is_call, _ncdf(d1), _ncdf(d1) - 1.0)
    return np.where(is_call, call, put), delta


def _implied_vol(price, S, K, T, r, is_call, q=0.0):
    """Bisection (not Brent) so the root finder differs from the pipeline's."""
    lo, hi = 1e-6, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        p, _ = _bs(S, K, T, r, mid, is_call, q)
        if float(p) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _check(name, diff, tol, detail=""):
    diff = float(np.nanmax(np.abs(diff))) if np.size(diff) else 0.0
    return {"check": name, "status": "PASS" if diff <= tol else "FAIL",
            "max_abs_diff": diff, "tolerance": tol, "detail": detail}


def _skip(name, reason, expected):
    return {"check": name, "status": "SKIPPED", "max_abs_diff": float("nan"), "tolerance": float("nan"),
            "detail": reason, "expected": bool(expected)}


def _csv_or_none(path: Path):
    """The CSV as a DataFrame, or None when the file is missing or has no columns."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def summarize(results: list) -> dict:
    passed = sum(c["status"] == "PASS" for c in results)
    failed = sum(c["status"] == "FAIL" for c in results)
    skipped = [c for c in results if c["status"] == "SKIPPED"]
    unexpected = [c for c in skipped if not c.get("expected")]
    return {"passed_n": passed, "failed_n": failed, "skipped_n": len(skipped),
            "unexpected_skips_n": len(unexpected),
            "all_passed": failed == 0 and not unexpected, "complete": failed == 0 and not skipped}


def _local_dates(col) -> pd.DatetimeIndex:
    """'2024-03-15 00:00:00-04:00' -> 2024-03-15 (the provider's own calendar date)."""
    return pd.DatetimeIndex(pd.to_datetime(col.astype(str).str.slice(0, 10)))


def _read_spot(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.index = _local_dates(df["Date"])
    return df[~df.index.duplicated()].sort_index()


def _read_dividends(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    s = pd.Series(pd.to_numeric(df["Dividends"], errors="coerce").to_numpy(), index=_local_dates(df["Date"]))
    return s.dropna().groupby(level=0).sum()


def run_checks(cfg: dict, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        raise RequiredDataError(f"run folder not found: {out_dir}. Pass the folder `volarb run` wrote "
                                "with --out, or run `volarb run` first")
    missing = [f for f in REQUIRED_OUTPUTS if not (out_dir / f).is_file()]
    if missing:
        raise RequiredDataError(f"cannot verify {out_dir}: {', '.join(missing)} missing. Re-run "
                                "`volarb run` with this --out to regenerate the run, then check again")
    tol = float(cfg["checks"]["tolerance"])
    data_dir = Path(cfg["data"]["dir"])
    files = cfg["data"]["files"]
    frozen = json.loads((out_dir / "frozen_params.json").read_text(encoding="utf-8"))
    fv = json.loads((out_dir / "fair_vol.json").read_text(encoding="utf-8"))
    surf = _csv_or_none(out_dir / "screen_universe.csv")
    surf = pd.DataFrame() if surf is None else surf
    results, diagnostics = [], {}
    mult = float(cfg["underlying"]["contract_multiplier"])

    # R0 dividend yield from the raw dividends file
    spot = _read_spot(data_dir / files["spot"])
    divs = _read_dividends(data_dir / files["dividends"])
    vd = pd.Timestamp(fv["valuation_date"])
    s = spot[spot.index <= vd]
    if cfg["underlying"].get("dividend_yield") is not None:
        q = float(cfg["underlying"]["dividend_yield"])
    else:
        paid = divs[(divs.index > vd - pd.Timedelta(days=365)) & (divs.index <= vd)]
        q = float(paid.sum()) / float(s["Close"].iloc[-1])
    results.append(_check("R0 dividend yield from raw dividends", [q - fv["dividend_yield"]], 1e-12,
                          f"recomputed {q:.6f} vs pipeline {fv['dividend_yield']:.6f}"))

    # R1 fair vol from the raw spot file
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
        results.append(_skip("R2-R4 scan", "no contract passed the filters, so there is nothing to "
                             "recompute", expected=True))
    else:
        T, r, K, S0 = (surf[c_].to_numpy(float) for c_ in ("ttm_years", "rate", "strike", "spot"))
        is_call = (surf["option_type"] == "call").to_numpy()
        # R2 implied vol from the mid quote, then divergence
        iv = np.array([100 * _implied_vol(mid, sp, kk, tt, rr, cc, q) for mid, sp, kk, tt, rr, cc in
                       zip(surf["mid"], S0, K, T, r, is_call)])
        results.append(_check("R2 implied vol from the bid/ask mid", iv - surf["iv_pct"], 1e-6,
                              "vol points; own Black-Scholes-Merton and bisection"))
        div = iv - 100.0 * fair
        results.append(_check("R2 divergence = IV - fair vol", div - surf["divergence_vol_pts"], 1e-6))
        # R3 z and BH q
        z = (div - div.mean()) / div.std(ddof=1) if len(div) > 1 else np.zeros_like(div)
        p = 2 * (1 - _ncdf(np.abs(z)))
        m = len(p)
        order = np.argsort(p)
        q_sorted = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
        q_bh = np.empty(m)
        q_bh[order] = np.minimum(q_sorted, 1.0)
        results.append(_check("R3 z-scores", z - surf["z"], 1e-9))
        results.append(_check("R3 BH q-values", q_bh - surf["q_bh"], 1e-9))
        # R4 cost in vol points
        d1 = (np.log(S0 / K) + (r - q + 0.5 * fair ** 2) * T) / (fair * np.sqrt(T))
        vega = mult * S0 * np.exp(-q * T) * np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) * np.sqrt(T) / 100.0
        cost = surf["cost_usd_roundtrip"].to_numpy() / vega
        results.append(_check("R4 cost in vol points", (cost - surf["cost_vol_pts"]) / np.maximum(1, cost),
                              1e-9, "relative difference"))
        # D1 diagnostic: our IV vs the vendor's IV (vol pts)
        gap = iv - pd.to_numeric(surf["vendor_iv_pct"], errors="coerce").to_numpy()
        gap = gap[np.isfinite(gap)]
        if len(gap):
            diagnostics["D1_iv_minus_vendor_iv_vol_pts"] = {
                "n": int(len(gap)), "min": float(np.min(gap)), "median": float(np.median(gap)),
                "max": float(np.max(gap))}

    # R5-R8 on the scenario P&L
    tickets = _csv_or_none(out_dir / "tickets.csv")
    n_tickets = 0 if tickets is None else len(tickets)
    daily = _csv_or_none(out_dir / "scenario_daily.csv")
    summary = _csv_or_none(out_dir / "cost_sensitivity.csv")
    if tickets is None and not surf.empty:
        for name in SCENARIO_CHECKS:
            results.append(_skip(name, "tickets.csv is missing, so the scenario replay cannot be checked. "
                                 "Re-run `volarb run` to regenerate it", expected=False))
    elif n_tickets == 0:
        for name in SCENARIO_CHECKS:
            results.append(_skip(name, "no tickets: no screened contract covered its estimated costs, so "
                                 "there is no scenario to check", expected=True))
    elif daily is None or summary is None:
        gone = " and ".join(f for f, d in (("scenario_daily.csv", daily), ("cost_sensitivity.csv", summary))
                            if d is None)
        for name in SCENARIO_CHECKS:
            results.append(_skip(name, f"{gone} missing, so the scenario replay of {n_tickets} tickets cannot "
                                 "be checked. Re-run `volarb run` to regenerate it", expected=False))
    else:
        resid = (daily["gross_usd"] + daily["dividend_usd"] + daily["interest_usd"] - daily["costs_usd"]
                 - daily["net_usd"])
        parts = daily[["option_spread_usd", "hedge_cost_usd", "borrow_usd", "impact_usd",
                       "commission_usd"]].sum(axis=1)
        results.append(_check("R5 net = gross + dividends + interest - costs (every row)", resid, 1e-6))
        results.append(_check("R5 costs = sum of cost components (every row)", parts - daily["costs_usd"], 1e-6))
        summary = summary.set_index("scenario")
        per_t = daily.groupby("scenario")["net_usd"].sum()
        results.append(_check("R6 scenario net = sum over tickets",
                              (per_t - summary.loc[per_t.index, "net_usd"]).to_numpy(), 1e-6))
        results.append(_gross_reprice(cfg, data_dir, files, daily, out_dir, q, spot["Close"], divs))
        if "frictionless" in summary.index:
            results.append(_check(SCENARIO_CHECKS[4], [summary.loc["frictionless", "costs_usd"]], 1e-12))
        else:
            results.append(_skip(SCENARIO_CHECKS[4], "the config has no frictionless scenario", expected=True))
    report = {"checks": results, "diagnostics": diagnostics, **summarize(results)}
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


def _gross_reprice(cfg, data_dir, files, daily, out_dir, q, spot, divs):
    """Replay every official-scenario ticket independently from the raw files:

    the rolling contract schedule (strike = moneyness x spot on each opening day, expiry
    = opening day + tenor, replaced on the first trading day on or after expiry), option
    marks with this module's own Black-Scholes-Merton and FRED interpolation, the hedge
    -s * delta * size * multiplier (held between rebalance days, reset on rolls), gross
    P&L s*(V_t - V_{t-1})*units + h_{t-1}*(S_t - S_{t-1}), and dividend cash h_{t-1} * D_t.
    Returns the largest relative error over strikes, marks, hedge, gross and dividends.
    """
    off = daily[daily["scenario"] == "official"]
    tickets = pd.read_csv(out_dir / "tickets.csv")
    surf = pd.read_csv(out_dir / "screen_universe.csv").set_index("instrument")
    spot = spot.astype(float)
    mult = float(cfg["underlying"]["contract_multiplier"])
    r3 = _fred_daily(data_dir / files["rate_3m"])
    r1 = _fred_daily(data_dir / files["rate_1y"])
    dpy = float(cfg["simulation"]["days_per_year"])
    every_n = int((cfg["simulation"]["scenarios"].get("official") or {}).get("hedge_every_n", 1))

    def rate(day, ttm):
        w = min(max((ttm * 365.0 - 90) / (365 - 90), 0.0), 1.0)
        o = float(day.toordinal())
        return float(r3(o)) * (1 - w) + float(r1(o)) * w

    worst = 0.0
    for t in tickets.itertuples():
        rows = off[off["ticket_id"] == t.ticket_id].reset_index(drop=True)
        if rows.empty:
            continue
        is_call = surf.loc[t.instrument, "option_type"] == "call"
        sig = float(surf.loc[t.instrument, "iv_pct"]) / 100.0
        units = int(t.size_contracts) * mult
        s = -1.0 if t.side == "short_vol" else 1.0
        dates = [pd.Timestamp(x) for x in rows["date"]]
        n = len(dates)
        K = np.empty(n); V = np.empty(n); V_held = np.empty(n); h = np.empty(n)
        k_cur = e_cur = None
        for i, day in enumerate(dates):
            S = float(spot.loc[day])
            if i == 0 or (day >= e_cur and i < n - 1):
                if i > 0:   # value of the expiring contract at settlement
                    v, _ = _bs(S, k_cur, max((e_cur - day).days / dpy, 1e-12), rate(day, 1e-6), sig, is_call, q)
                    V_held[i] = float(v)
                k_cur, e_cur = float(t.moneyness) * S, day + pd.Timedelta(days=int(t.days_to_expiry))
                ttm = int(t.days_to_expiry) / dpy
                v, dlt = _bs(S, k_cur, ttm, rate(day, ttm), sig, is_call, q)
                V[i] = float(v)
                if i == 0:
                    V_held[i] = V[i]
                fresh = True
            elif (e_cur - day).days <= 0:   # expired on the final day: intrinsic, no delta
                V[i] = V_held[i] = max(S - k_cur, 0.0) if is_call else max(k_cur - S, 0.0)
                dlt, fresh = 0.0, False
            else:
                ttm = (e_cur - day).days / dpy
                v, dlt = _bs(S, k_cur, ttm, rate(day, ttm), sig, is_call, q)
                V[i] = V_held[i] = float(v)
                fresh = False
            K[i] = k_cur
            h[i] = -s * float(dlt) * units if (every_n == 1 or i % every_n == 0 or fresh or i == 0) else h[i - 1]
        S_arr = spot.reindex(pd.DatetimeIndex(dates)).to_numpy()
        gross = np.r_[0.0, s * (V_held[1:] - V[:-1]) * units + h[:-1] * np.diff(S_arr)]
        dcash = np.r_[0.0, h[:-1] * divs.reindex(pd.DatetimeIndex(dates[1:])).fillna(0.0).to_numpy()]
        scale = max(1.0, float(np.max(np.abs(V * units))))
        worst = max(worst,
                    float(np.max(np.abs(K - rows["contract_strike"].to_numpy()) / K)),
                    float(np.max(np.abs(V * units - rows["option_mark_usd"].to_numpy()))) / scale,
                    float(np.max(np.abs(h - rows["hedge_shares"].to_numpy()))) / units,
                    float(np.max(np.abs(gross - rows["gross_usd"].to_numpy()))) / scale,
                    float(np.max(np.abs(dcash - rows["dividend_usd"].to_numpy()))) / scale)
    return _check("R7 official scenario replayed independently (rolls, marks, hedge, gross, dividends)",
                  [worst], 1e-6, "own Black-Scholes-Merton, own FRED interpolation, raw spot and dividends; "
                  "relative to the largest mark")
