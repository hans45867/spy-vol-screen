"""Scenario simulation of delta-hedged option positions.

WHAT THIS IS: a deterministic "what if" calculation. Each ticket chosen by the scan on
the snapshot date is entered on the day Deribit listed the contract, marked daily with
Black-Scholes at a CONSTANT implied volatility equal to the snapshot's mark IV, delta-
hedged in BTC spot, and closed at the end of the test window.

WHAT THIS IS NOT: a causal historical backtest. The contracts and the volatility both come
from a snapshot taken after the simulated period, no historical option prices are used,
and a trader on the entry date could not have known either. The P&L shows how the
selected positions would have behaved along the realized BTC spot path under these
assumptions, and how much of that the costs consume. It is not evidence of a profitable
strategy.

Accounting (corrected sign convention from the volarb_20261122 audit; s = +1 long, -1 short):
  option leg  = s * (V_t - V_{t-1}) * size
  hedge       = -s * delta_t * size BTC, P&L = hedge_{t-1} * (S_t - S_{t-1})
  entry cash  = -s * premium (a seller receives the premium)
  fills       = buyer pays model * (1 + half), seller receives model * (1 - half),
                half = fraction/2 * relative snapshot spread
  interest    = cash balance * r * days/365 (income when positive)
  net         = gross + interest - costs      (checked on every row)

Ported from runs/volarb_20261122/code/backtest_engine_v3.py (simulate_ticket_scenario).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from .data import Dataset, rate_curve
from .pricing import bs_price_delta_vega
from .scan import rate_at_ttm

EULER_GAMMA = 0.5772156649015329


# --- accounting helpers (unit-tested) ---------------------------------------------------
def side_mult(side: str) -> float:
    if side == "short_vol":
        return -1.0
    if side == "long_vol":
        return 1.0
    raise ValueError(f"unknown side: {side!r}")


def option_leg_pnl(v, v_prev, size, side):
    return side_mult(side) * (v - v_prev) * size


def hedge_target(delta, size, side):
    return -side_mult(side) * delta * size


def entry_cash(side, premium_usd):
    return -side_mult(side) * premium_usd


def fill_multiplier(side, half_rel):
    return 1.0 + half_rel if side == "long_vol" else 1.0 - half_rel


def impact_cost(notional_usd, adv_usd, regime, imp: dict, multiplier: float = 1.0) -> float:
    """Power-law impact: zero below adv_threshold * ADV, else base_bps * (q/thr)^exponent."""
    if adv_usd <= 0 or notional_usd <= 0:
        return 0.0
    q = notional_usd / adv_usd
    if q < float(imp["adv_threshold"]):
        return 0.0
    bps = float(imp["base_bps"]) * multiplier * (q / float(imp["adv_threshold"])) ** float(imp["exponent"])
    if regime == "stress":
        bps *= float(imp["stress_multiplier"])
    return notional_usd * bps / 1e4


def scenario_costs(cfg: dict, scenario: dict) -> dict:
    c = cfg["costs"]
    m = float(scenario.get("cost_multiplier", 1.0))
    zero = bool(scenario.get("zero_costs", False))
    return {
        "frac": {k: 0.0 if zero else float(v) * m for k, v in c["option_spread_fraction"].items()},
        "bps": {k: 0.0 if zero else float(v) * m for k, v in c["hedge_bps_one_way"].items()},
        "commission": 0.0 if zero else float(c["commission_per_contract_side"]) * m,
        "impact_on": not zero, "impact_mult": m,
        "hedge_every_n": int(scenario.get("hedge_every_n", 1)),
    }


# --- market inputs ------------------------------------------------------------------------
class Market:
    """Daily inputs indexed by naive date, looked up causally (last value on or before d)."""

    def __init__(self, ds: Dataset, cfg: dict, quotes: pd.DataFrame):
        self.close = ds.spot["Close"].astype(float)
        self.vix = ds.vix
        self.r3 = rate_curve(ds.rate_3m)
        self.r1 = rate_curve(ds.rate_1y)
        self.adv = ds.spot["Volume"].astype(float).rolling(int(cfg["costs"]["impact"]["adv_window"])).mean()
        self.quotes = quotes.set_index("instrument")
        valid = quotes[quotes["spread_pct"] > 0].sort_values("spread_pct")
        self.pctile = pd.Series(np.arange(1, len(valid) + 1) / len(valid) * 100.0,
                                index=valid["instrument"].values)
        self.listing = {i["instrument_name"]: pd.to_datetime(i["creation_timestamp"], unit="ms", utc=True)
                        .tz_localize(None).normalize() for i in ds.instruments if "creation_timestamp" in i}
        self.first_listing = min(self.listing.values()) if self.listing else None

    @staticmethod
    def _last(series, d, default=np.nan):
        past = series[series.index <= d].dropna()
        return float(past.iloc[-1]) if len(past) else default

    def rate(self, d, ttm):
        r3 = self.r3.get(d, np.nan)
        r1 = self.r1.get(d, np.nan)
        if np.isnan(r3) or np.isnan(r1):
            r3, r1 = self._last(self.r3, d, 0.0), self._last(self.r1, d, 0.0)
        return rate_at_ttm(r3 / 100.0, r1 / 100.0, ttm)

    def adv_at(self, d, spot):
        """Last valid trailing ADV on or before d (NaN during the first window is skipped)."""
        vals = self.adv[self.adv.index <= d].dropna()
        return float(vals.iloc[-1]) if len(vals) else max(spot, 1.0)


# --- simulation -------------------------------------------------------------------------
def simulate_ticket(ticket: dict, mkt: Market, cfg: dict, costs: dict, test_end: pd.Timestamp):
    """Daily records for one ticket under one cost scenario; (records, None) or (None, reason)."""
    name, side = ticket["instrument"], ticket["side"]
    size = int(ticket.get("size_contracts", 1))
    if name not in mkt.quotes.index:
        return None, "instrument missing from the snapshot quotes"
    q = mkt.quotes.loc[name]
    entry = pd.Timestamp(ticket["entry_date"]).normalize()
    expiry = pd.Timestamp(q["expiry"]).normalize()
    if expiry <= entry:
        return None, "expiry on or before entry"
    if entry > test_end:
        return None, "listed after test_end"
    if mkt.first_listing is not None and entry < mkt.first_listing:
        return None, "entry before the earliest listing in the instruments payload"
    dates = [d for d in mkt.close.index if entry <= d <= test_end]
    if len(dates) < 2:
        return None, "fewer than two spot days between entry and test_end"

    sim, c = cfg["simulation"], cfg["costs"]
    dpy = float(sim["days_per_year"])
    iv = float(q["mark_iv"]) / 100.0          # constant IV = snapshot mark IV (declared)
    rel = (q["ask"] - q["bid"]) / q["mid"] if q["mid"] > 0 else 0.0
    pct = float(mkt.pctile.get(name, np.nan))
    K, typ = float(q["strike"]), q["option_type"]

    recs, prev, hedge, cash = [], None, 0.0, 0.0
    half = 0.0
    for i, d in enumerate(dates):
        S = float(mkt.close.loc[d])
        ttm = max((expiry - d).days / dpy, 1e-6)
        r = mkt.rate(d, ttm)
        v_ix = mkt._last(mkt.vix, d)
        stress = (not np.isnan(v_ix) and v_ix >= float(c["vix_stress_threshold"])) or \
                 (not np.isnan(pct) and pct >= float(c["spread_pctile_stress_threshold"]))
        regime = "stress" if stress else "normal"
        frac, bps = costs["frac"][regime], costs["bps"][regime] / 1e4
        V, delta, _ = bs_price_delta_vega(S, K, ttm, r, iv, typ)
        opt_usd = V * size
        adv = mkt.adv_at(d, S)

        if prev is None:
            half = (frac / 2.0) * rel
            premium = opt_usd * fill_multiplier(side, half)
            cash = entry_cash(side, premium)
            hedge = hedge_target(delta, size, side)
            h_not = abs(hedge) * S
            h_cost = bps * h_not
            imp = (impact_cost(abs(premium), adv, regime, c["impact"], costs["impact_mult"])
                   + impact_cost(h_not, adv, regime, c["impact"], costs["impact_mult"])) if costs["impact_on"] else 0.0
            comm = costs["commission"] * size
            cash += -hedge * S - h_cost - imp - comm
            opt_cost = half * opt_usd
            recs.append(_rec(d, ticket, regime, 0.0, 0.0, opt_cost, h_cost, imp, comm, 0.0, delta, S, opt_usd, hedge))
            prev = (V, S, d)
            continue

        v_prev, s_prev, d_prev = prev
        gross = option_leg_pnl(V, v_prev, size, side) + hedge * (S - s_prev)
        n = costs["hedge_every_n"]
        rebalance = n == 1 or i % n == 0
        target = hedge_target(delta, size, side) if rebalance else hedge
        dh = target - hedge
        h_not = abs(dh) * S
        h_cost = bps * h_not
        imp = impact_cost(h_not, adv, regime, c["impact"], costs["impact_mult"]) \
            if (costs["impact_on"] and rebalance) else 0.0
        days = (d - d_prev).days
        interest = cash * r * days / dpy if days > 0 else 0.0
        last = d == dates[-1]
        comm = costs["commission"] * size if last else 0.0
        cash += interest - dh * S - h_cost - imp - comm
        hedge = target
        exit_charge = half * opt_usd if last else 0.0
        cash -= exit_charge
        recs.append(_rec(d, ticket, regime, gross, interest, 0.0, h_cost, imp, comm, exit_charge,
                         delta, S, opt_usd, hedge, rebalanced=rebalance))
        prev = (V, S, d)
    return recs, None


def _rec(d, t, regime, gross, interest, opt_cost, h_cost, imp, comm, exit_charge, delta, S, opt_usd,
         hedge, rebalanced=True):
    costs = opt_cost + h_cost + imp + comm + exit_charge
    return {"date": d.date().isoformat(), "ticket_id": t["ticket_id"], "instrument": t["instrument"],
            "side": t["side"], "regime": regime, "spot": S, "option_mark_usd": opt_usd,
            "hedge_btc": hedge, "delta": delta, "rebalanced": bool(rebalanced),
            "gross_usd": gross, "interest_usd": interest, "option_spread_usd": opt_cost + exit_charge,
            "hedge_cost_usd": h_cost, "impact_usd": imp, "commission_usd": comm,
            "costs_usd": costs, "net_usd": gross + interest - costs}


def run_scenarios(tickets: pd.DataFrame, mkt: Market, cfg: dict, test_end: pd.Timestamp):
    """All configured scenarios; returns (daily records frame, skipped list)."""
    frames, skipped = [], []
    for name, sc in cfg["simulation"]["scenarios"].items():
        costs = scenario_costs(cfg, sc or {})
        for t in tickets.to_dict("records"):
            recs, why = simulate_ticket(t, mkt, cfg, costs, test_end)
            if recs is None:
                if name == "official":
                    skipped.append({"ticket_id": t["ticket_id"], "instrument": t["instrument"], "reason": why})
                continue
            f = pd.DataFrame(recs)
            f.insert(0, "scenario", name)
            frames.append(f)
    daily = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return daily, skipped


# --- statistics ---------------------------------------------------------------------------
def portfolio_daily(daily: pd.DataFrame, scenario: str) -> pd.DataFrame:
    cols = ["gross_usd", "interest_usd", "option_spread_usd", "hedge_cost_usd", "impact_usd",
            "commission_usd", "costs_usd", "net_usd"]
    d = daily[daily["scenario"] == scenario]
    out = d.groupby("date")[cols].sum().sort_index()
    out["rebalances"] = d.groupby("date")["rebalanced"].sum()
    return out


def daily_metrics(pnl: pd.Series, ann: float) -> dict:
    pnl = pnl.dropna()
    if len(pnl) < 2:
        return {"n_days": int(len(pnl))}
    std = float(pnl.std(ddof=1))
    cum = pnl.cumsum()
    out = {"n_days": int(len(pnl)), "total_usd": float(pnl.sum()), "mean_daily_usd": float(pnl.mean()),
           "std_daily_usd": std, "sharpe_ann": float(pnl.mean() / std * math.sqrt(ann)) if std > 0 else 0.0,
           "max_drawdown_usd": float((cum - cum.cummax()).min())}
    for qtl in (0.95, 0.99):
        thr = np.percentile(pnl.values, (1.0 - qtl) * 100.0)
        tail = pnl[pnl <= thr]
        out[f"var{int(qtl * 100)}_usd"] = float(-thr)
        out[f"cvar{int(qtl * 100)}_usd"] = float(-tail.mean()) if len(tail) else 0.0
    out["skewness"] = float(skew(pnl.values)) if len(pnl) > 2 else 0.0
    out["excess_kurtosis"] = float(kurtosis(pnl.values, fisher=True)) if len(pnl) > 3 else 0.0
    return out


def deflated_sharpe(pnl: pd.Series, n_trials: int) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado), daily, non-annualized."""
    pnl = pnl.dropna()
    if len(pnl) < 3 or n_trials < 2 or pnl.std(ddof=1) == 0:
        return {"p_value": float("nan"), "sr0": float("nan"), "sr_obs": float("nan"), "n_trials": n_trials}
    sr = pnl.mean() / pnl.std(ddof=1) * math.sqrt(len(pnl))
    g3, g4 = float(skew(pnl.values)), float(kurtosis(pnl.values, fisher=True))
    var = max(1.0 / (len(pnl) - 1) * (1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2) + 1e-12, 1e-12)
    sd = math.sqrt(var)
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * math.e))
    sr0 = ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2) * sd
    return {"p_value": float(norm.cdf((sr - sr0) / sd)), "sr0": float(sr0), "sr_obs": float(sr),
            "n_trials": int(n_trials)}


def jump_decomposition(close: pd.Series, pnl: pd.Series, cfg: dict):
    """Split portfolio P&L into jump days and the remaining days.

    Jump day: |BTC daily return| >= max(sigma_multiple * rolling sigma, min_abs_return).
    The two parts always add up to the total, and the non-jump mean is taken over
    non-jump days only (the published note's -86.98 was the all-day mean).
    """
    j = cfg["simulation"]["jump"]
    ret = close.sort_index().pct_change().dropna()
    sig = ret.rolling(int(j["window"])).std()
    rows = []
    for d in pnl.index:
        day = pd.Timestamp(d)
        if day not in ret.index:
            continue
        r, s = float(ret.loc[day]), sig.get(day)
        thr = max(float(j["sigma_multiple"]) * s, float(j["min_abs_return"])) if pd.notna(s) \
            else float(j["min_abs_return"])
        if abs(r) >= thr:
            rows.append({"date": d, "btc_return": r, "rolling_sigma": None if pd.isna(s) else float(s),
                         "threshold": thr, "net_usd": float(pnl.loc[d])})
    jf = pd.DataFrame(rows, columns=["date", "btc_return", "rolling_sigma", "threshold", "net_usd"])
    is_jump = pnl.index.isin(jf["date"])
    jp, nj = pnl[is_jump], pnl[~is_jump]
    total = float(pnl.sum())
    summary = {
        "jump_days": int(is_jump.sum()), "non_jump_days": int((~is_jump).sum()),
        "jump_sum_usd": float(jp.sum()), "non_jump_sum_usd": float(nj.sum()), "total_usd": total,
        "jump_mean_usd": float(jp.mean()) if len(jp) else 0.0,
        "non_jump_mean_usd": float(nj.mean()) if len(nj) else 0.0,
        "all_day_mean_usd": float(pnl.mean()) if len(pnl) else 0.0,
        "jump_days_positive": int((jp > 0).sum()), "jump_days_negative": int((jp < 0).sum()),
        "jump_worst_usd": float(jp.min()) if len(jp) else 0.0,
        "jump_best_usd": float(jp.max()) if len(jp) else 0.0,
    }
    return summary, jf
