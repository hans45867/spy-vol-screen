"""Volatility screen: compare Deribit mark IV with the frozen fair-vol benchmark.

Ported from the original run's scripts/fair_vol_surface.py and scripts/scan_iv_fair.py.

Conventions (unchanged from the published run):
  divergence (vol pts) = mark_iv[%] - 100 * fair_vol
  z                    = (divergence - cross-sectional mean) / sample sd, over the universe
  p                    = two-sided normal p-value of z; q = Benjamini-Hochberg across the universe
  material             = |divergence| >= min_abs_divergence and |z| >= z_threshold
  cost (USD, round trip, per contract) = fraction(regime) * (ask - bid) * S + 2 * commission
  cost (vol pts)       = cost USD / vega per vol point (vega at fair vol)
  net edge             = |divergence| - cost (vol pts); only net edge > 0 is ranked
  side                 = short_vol when IV > fair vol, else long_vol

The z-scores rank instruments against each other on one snapshot. A small q-value would
say an instrument is unusual within that cross-section, not that it is mispriced.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data import Dataset, last_on_or_before, parse_instrument
from .pricing import (bs_delta, bs_iv, bs_price, crr_binomial, mc_price, trinomial_price,
                      vega_per_vol_point)


def rate_at_ttm(r3m: float, r1y: float, ttm_years: float) -> float:
    """3-month rate up to 90 days, 1-year rate from 365 days, linear in between."""
    days = ttm_years * 365.0
    if days <= 90:
        return r3m
    if days >= 365:
        return r1y
    w = (days - 90) / (365 - 90)
    return r3m * (1 - w) + r1y * w


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def quote_table(ds: Dataset) -> pd.DataFrame:
    """One row per BTC option in the book summary, with spread and quote age."""
    meta = {i["instrument_name"]: i for i in ds.instruments}
    rows = []
    for r in ds.book:
        name = r.get("instrument_name", "")
        try:
            par = parse_instrument(name)
        except ValueError:
            continue
        bid, ask = r.get("bid_price"), r.get("ask_price")
        two_sided = bid is not None and ask is not None and bid > 0 and ask > 0
        mid = 0.5 * (bid + ask) if two_sided else np.nan
        created = pd.to_datetime(r["creation_timestamp"], unit="ms", utc=True) \
            if r.get("creation_timestamp") is not None else pd.NaT
        info = meta.get(name, {})
        rows.append({
            "instrument": name, **par,
            "mark_iv": float(r["mark_iv"]) if r.get("mark_iv") is not None else np.nan,
            "bid": float(bid) if bid is not None else np.nan,
            "ask": float(ask) if ask is not None else np.nan,
            "mid": mid,
            "spread_pct": (ask - bid) / mid if two_sided else np.nan,
            "open_interest": float(r.get("open_interest") or 0.0),
            "volume": float(r.get("volume") or 0.0),
            "age_hours": (ds.snapshot_time - created).total_seconds() / 3600.0 if created is not pd.NaT else np.nan,
            "listed_utc": (pd.to_datetime(info["creation_timestamp"], unit="ms", utc=True)
                           if "creation_timestamp" in info else pd.NaT),
            "contract_size": float(info.get("contract_size", 1.0)) if info else 1.0,
        })
    return pd.DataFrame(rows)


def screen_universe(quotes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["scan"]
    keep = (quotes["mid"] > 0) & (quotes["spread_pct"] > 0) \
        & (quotes["spread_pct"] <= float(s["max_spread_pct_of_mid"])) \
        & (quotes["open_interest"] >= float(s["min_open_interest"])) \
        & (quotes["volume"] >= float(s["min_volume"])) \
        & (quotes["age_hours"] <= float(s["quote_age_max_hours"]))
    return quotes[keep].copy()


def delta_bucket(abs_delta: float, edges) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= abs_delta <= hi:
            return f"{lo:.2f}-{hi:.2f}"
    raise ValueError(abs_delta)


def fair_vol_surface(ds: Dataset, universe: pd.DataFrame, fair: dict, cfg: dict) -> pd.DataFrame:
    """Per-instrument fair value at the frozen fair vol, plus pricing-consistency checks.

    The fair vol is one number for all strikes and expiries (no smile). Inverting the
    Black-Scholes price returns that number exactly; the tree and Monte-Carlo columns show
    how far the other engines land from it. These are numerical consistency checks only.
    """
    pc = cfg["pricing_checks"]
    val = pd.Timestamp(fair["valuation_date"])
    r3 = last_on_or_before(ds.rate_3m, val) / 100.0
    r1 = last_on_or_before(ds.rate_1y, val) / 100.0
    S, sig = fair["spot"], fair["fair_vol"]
    edges = cfg["scan"]["delta_bucket_edges"]
    out = []
    for ins in universe.sort_values(["expiry", "strike", "option_type"]).to_dict("records"):
        T = (ins["expiry"] - val).days / 365.0
        if T <= 0:
            continue
        r = rate_at_ttm(r3, r1, T)
        K, typ = ins["strike"], ins["option_type"]
        price = float(bs_price(S, K, T, r, sig, typ))
        iv_back = bs_iv(price, S, K, T, r, typ)
        bin_p = crr_binomial(S, K, T, r, sig, int(pc["binomial_steps"]), typ)
        tri_p = trinomial_price(S, K, T, r, sig, int(pc["trinomial_steps"]), typ)
        mc_p = mc_price(S, K, T, r, sig, int(pc["mc_paths"]), typ, seed=int(pc["seed"]))
        delta = bs_delta(S, K, T, r, sig, typ)
        out.append({
            "instrument": ins["instrument"], "option_type": typ, "strike": K,
            "expiry": ins["expiry"].date().isoformat(), "valuation_date": fair["valuation_date"],
            "spot": S, "rate": r, "ttm_years": T, "fair_vol": sig,
            "mark_iv_pct": ins["mark_iv"], "bid": ins["bid"], "ask": ins["ask"], "mid": ins["mid"],
            "spread_pct": ins["spread_pct"], "open_interest": ins["open_interest"],
            "volume": ins["volume"], "age_hours": ins["age_hours"],
            "listed_utc": ins["listed_utc"], "delta": delta, "abs_delta": abs(delta),
            "delta_bucket": delta_bucket(abs(delta), edges),
            "bs_price_usd": price,
            "inversion_error_vol_pts": 100.0 * (iv_back - sig),
            "binomial_iv_diff_vol_pts": 100.0 * (bs_iv(bin_p, S, K, T, r, typ) - sig),
            "trinomial_iv_diff_vol_pts": 100.0 * (bs_iv(tri_p, S, K, T, r, typ) - sig),
            "mc_iv_diff_vol_pts": 100.0 * (bs_iv(mc_p, S, K, T, r, typ) - sig),
        })
    return pd.DataFrame(out)


def spread_percentile(spread: float, valid_spreads: np.ndarray) -> float:
    if len(valid_spreads) == 0:
        return 100.0
    return 100.0 * float(np.sum(valid_spreads < spread)) / len(valid_spreads)


def run_scan(ds: Dataset, quotes: pd.DataFrame, surface: pd.DataFrame, cfg: dict):
    """Divergence, z, BH-FDR, costs and net edge; returns (scored universe, tickets, facts)."""
    s, c = cfg["scan"], cfg["costs"]
    uni = surface.copy().sort_values("instrument").reset_index(drop=True)
    if uni.empty:
        return uni, pd.DataFrame(), {"universe_n": 0, "candidate_n": 0}
    valid = quotes["spread_pct"].dropna().to_numpy()
    valid = valid[valid > 0]
    uni["spread_pctile"] = [spread_percentile(x, valid) for x in uni["spread_pct"]]
    snap_day = ds.snapshot_time.tz_localize(None).normalize()
    vix_close = last_on_or_before(ds.vix, snap_day)
    regime = "stress" if (vix_close >= float(c["vix_stress_threshold"])
                          or (uni["spread_pctile"] >= float(c["spread_pctile_stress_threshold"])).any()) \
        else "normal"
    frac = float(c["option_spread_fraction"][regime])

    uni["divergence_vol_pts"] = uni["mark_iv_pct"] - 100.0 * uni["fair_vol"]
    mu = float(uni["divergence_vol_pts"].mean())
    sd = float(uni["divergence_vol_pts"].std(ddof=1)) if len(uni) > 1 else 0.0
    uni["z"] = (uni["divergence_vol_pts"] - mu) / sd if sd > 0 else 0.0
    uni["p_value"] = [2 * (1 - norm_cdf(abs(z))) for z in uni["z"]]
    uni["q_bh"] = benjamini_hochberg(uni["p_value"].to_numpy())
    uni["material"] = (uni["divergence_vol_pts"].abs() >= float(s["min_abs_divergence_vol_pts"])) \
        & (uni["z"].abs() >= float(s["divergence_z_threshold"]))

    comm = float(c["commission_per_contract_side"])
    vega = [vega_per_vol_point(r.spot, r.strike, r.ttm_years, r.rate, r.fair_vol) for r in uni.itertuples()]
    uni["vega_usd_per_vol_pt"] = vega
    uni["cost_usd_roundtrip"] = frac * (uni["ask"] - uni["bid"]) * uni["spot"] + 2 * comm
    uni["cost_vol_pts"] = np.where(uni["vega_usd_per_vol_pt"] > 0,
                                   uni["cost_usd_roundtrip"] / uni["vega_usd_per_vol_pt"], np.inf)
    uni["premium_usd"] = uni["mid"] * uni["spot"]
    uni["cost_pct_premium"] = 100.0 * uni["cost_usd_roundtrip"] / uni["premium_usd"]
    uni["gross_edge_vol_pts"] = uni["divergence_vol_pts"].abs()
    uni["net_edge_vol_pts"] = uni["gross_edge_vol_pts"] - uni["cost_vol_pts"]
    uni["side"] = np.where(uni["divergence_vol_pts"] > 0, "short_vol", "long_vol")

    cands = uni[uni["net_edge_vol_pts"] > 0].copy()
    cands["_absz"] = cands["z"].abs()
    cands = cands.sort_values(["_absz", "net_edge_vol_pts"], ascending=[False, False]).drop(columns="_absz")
    cands["rank"] = np.arange(1, len(cands) + 1)
    uni = uni.merge(cands[["instrument", "rank"]], on="instrument", how="left")

    size = int(s["size_contracts"])
    tickets = pd.DataFrame({
        "ticket_id": [f"T{r:03d}" for r in cands["rank"]],
        "instrument": cands["instrument"].values,
        "option_type": cands["option_type"].values,
        "strike": cands["strike"].values,
        "expiry": cands["expiry"].values,
        "side": cands["side"].values,
        "size_contracts": size,
        "premium_usd": (cands["premium_usd"] * size).round(2).values,
        # Scenario entry = the day Deribit listed the contract. The contract itself was
        # chosen from the later snapshot, so this entry is hypothetical (see README).
        "entry_date": [t.strftime("%Y-%m-%d") if pd.notna(t) else "" for t in cands["listed_utc"]],
        "mark_iv_pct": cands["mark_iv_pct"].values,
        "fair_vol": cands["fair_vol"].values,
        "z_score": cands["z"].values,
        "fdr_q": cands["q_bh"].values,
        "gross_edge_vol_pts": cands["gross_edge_vol_pts"].values,
        "cost_vol_pts": cands["cost_vol_pts"].values,
        "net_edge_vol_pts": cands["net_edge_vol_pts"].values,
        "rank": cands["rank"].values,
    })
    alpha = float(s["fdr_alpha"])
    facts = {
        "universe_n": int(len(uni)), "material_n": int(uni["material"].sum()),
        "fdr_significant_n": int((uni["q_bh"] <= alpha).sum()), "fdr_alpha": alpha,
        "min_q": float(uni["q_bh"].min()), "candidate_n": int(len(cands)),
        "dropped_net_le_zero": uni.loc[uni["net_edge_vol_pts"] <= 0, "instrument"].tolist(),
        "short_vol_n": int((cands["side"] == "short_vol").sum()),
        "long_vol_n": int((cands["side"] == "long_vol").sum()),
        "divergence_mean_vol_pts": mu, "divergence_sd_vol_pts": sd,
        "regime": regime, "vix_close": vix_close, "option_spread_fraction": frac,
    }
    return uni, tickets, facts


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH adjusted q-values (monotone, capped at 1)."""
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    q = np.empty(n)
    running = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * n / rank)
        q[i] = min(running, 1.0)
    return q
