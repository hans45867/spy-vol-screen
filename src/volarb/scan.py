"""Volatility screen: compare each option's implied vol with the frozen fair-vol benchmark.

Conventions:
  iv (%)               = 100 * Black-Scholes-Merton IV of the bid/ask mid (European-equivalent,
                         with the dividend yield q and the Treasury rate for the expiry)
  divergence (vol pts) = iv - 100 * fair_vol
  z                    = (divergence - cross-sectional mean) / sample sd, over the universe
  p                    = two-sided normal p-value of z; q = Benjamini-Hochberg across the universe
  material             = |divergence| >= min_abs_divergence and |z| >= z_threshold
  cost (USD, round trip, per contract) = fraction(regime) * (ask - bid) * multiplier + 2 * commission
  cost (vol pts)       = cost USD / vega per vol point per contract (vega at fair vol)
  net edge             = |divergence| - cost (vol pts); only net edge > 0 is ranked
  side                 = short_vol when IV > fair vol, else long_vol

The z-scores rank contracts against each other on one snapshot. A small q-value would say
a contract is unusual within that cross-section, not that it is mispriced. Because the
benchmark is flat across strikes, the equity-index volatility skew (out-of-the-money puts
carry higher IV) shows up as divergence.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data import Dataset, last_on_or_before, parse_contract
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


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def quote_table(ds: Dataset) -> pd.DataFrame:
    """One row per option in the chain, with mid, relative spread and quote age."""
    rows = []
    for r in ds.chain.to_dict("records"):
        try:
            par = parse_contract(r["contractSymbol"])
        except ValueError:
            continue
        bid, ask = _num(r.get("bid")), _num(r.get("ask"))
        two_sided = bid > 0 and ask > bid
        mid = 0.5 * (bid + ask) if two_sided else np.nan
        try:
            traded = pd.Timestamp(r.get("lastTradeDate"))
            traded = traded.tz_localize("UTC") if traded.tzinfo is None else traded.tz_convert("UTC")
        except (TypeError, ValueError):
            traded = pd.NaT
        vendor_iv = _num(r.get("impliedVolatility"))
        rows.append({
            "instrument": r["contractSymbol"], "strike": par["strike"],
            "option_type": par["option_type"], "expiry": par["expiry"],
            "bid": bid, "ask": ask, "mid": mid,
            "spread_pct": (ask - bid) / mid if two_sided else np.nan,
            "open_interest": _num(r.get("openInterest")) if pd.notna(_num(r.get("openInterest"))) else 0.0,
            "volume": _num(r.get("volume")) if pd.notna(_num(r.get("volume"))) else 0.0,
            "age_hours": (ds.snapshot_time - traded).total_seconds() / 3600.0 if traded is not pd.NaT else np.nan,
            "vendor_iv_pct": 100.0 * vendor_iv if pd.notna(vendor_iv) else np.nan,
        })
    return pd.DataFrame(rows)


def screen_universe(quotes: pd.DataFrame, cfg: dict, spot: float, valuation_date: pd.Timestamp) -> pd.DataFrame:
    """Liquidity, quote-age, expiry, moneyness and (by default) out-of-the-money filters."""
    s = cfg["scan"]
    days = (quotes["expiry"] - valuation_date).dt.days
    money = quotes["strike"] / spot
    keep = (quotes["mid"] > 0) & (quotes["spread_pct"] > 0) \
        & (quotes["spread_pct"] <= float(s["max_spread_pct_of_mid"])) \
        & (quotes["open_interest"] >= float(s["min_open_interest"])) \
        & (quotes["volume"] >= float(s["min_volume"])) \
        & (quotes["age_hours"] <= float(s["quote_age_max_hours"])) \
        & (days >= int(s["min_days_to_expiry"])) & (days <= int(s["max_days_to_expiry"])) \
        & (money >= float(s["moneyness_min"])) & (money <= float(s["moneyness_max"]))
    if s.get("otm_only", True):
        otm = np.where(quotes["option_type"] == "call", quotes["strike"] >= spot, quotes["strike"] <= spot)
        keep &= otm
    return quotes[keep].copy()


def delta_bucket(abs_delta: float, edges) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= abs_delta <= hi:
            return f"{lo:.2f}-{hi:.2f}"
    raise ValueError(abs_delta)


def fair_vol_surface(ds: Dataset, universe: pd.DataFrame, fair: dict, cfg: dict) -> pd.DataFrame:
    """Per-contract implied vol from the mid, fair value at the frozen fair vol, and checks.

    Contracts whose mid lies outside the European no-arbitrage bounds (possible for deep
    in-the-money American options) have no IV and are dropped here.

    The fair vol is one number for all strikes and expiries (no smile). Inverting the
    Black-Scholes-Merton price returns that number exactly; the tree and Monte-Carlo columns
    show how far the other engines land from it. These are numerical consistency checks only.
    `american_iv_diff_vol_pts` is the early-exercise premium of the American contract,
    expressed in vol points at fair vol: roughly how much a European-equivalent IV
    overstates the volatility in an American price.
    """
    pc = cfg["pricing_checks"]
    val = pd.Timestamp(fair["valuation_date"])
    r3 = last_on_or_before(ds.rate_3m, val) / 100.0
    r1 = last_on_or_before(ds.rate_1y, val) / 100.0
    S, sig, q = fair["spot"], fair["fair_vol"], fair["dividend_yield"]
    edges = cfg["scan"]["delta_bucket_edges"]
    n_bin = int(pc["binomial_steps"])
    out = []
    for ins in universe.sort_values(["expiry", "strike", "option_type"]).to_dict("records"):
        T = (ins["expiry"] - val).days / 365.0
        if T <= 0:
            continue
        r = rate_at_ttm(r3, r1, T)
        K, typ = ins["strike"], ins["option_type"]
        iv = bs_iv(ins["mid"], S, K, T, r, typ, q)
        if not np.isfinite(iv):
            continue
        price = float(bs_price(S, K, T, r, sig, typ, q))
        iv_back = bs_iv(price, S, K, T, r, typ, q)
        bin_p = crr_binomial(S, K, T, r, sig, n_bin, typ, q=q)
        am_p = crr_binomial(S, K, T, r, sig, n_bin, typ, "american", q=q)
        tri_p = trinomial_price(S, K, T, r, sig, int(pc["trinomial_steps"]), typ, q=q)
        mc_p = mc_price(S, K, T, r, sig, int(pc["mc_paths"]), typ, seed=int(pc["seed"]), q=q)
        delta = bs_delta(S, K, T, r, sig, typ, q)
        out.append({
            "instrument": ins["instrument"], "option_type": typ, "strike": K,
            "expiry": ins["expiry"].date().isoformat(), "valuation_date": fair["valuation_date"],
            "spot": S, "rate": r, "dividend_yield": q, "ttm_years": T, "moneyness": K / S,
            "fair_vol": sig, "iv_pct": 100.0 * iv, "vendor_iv_pct": ins["vendor_iv_pct"],
            "bid": ins["bid"], "ask": ins["ask"], "mid": ins["mid"],
            "spread_pct": ins["spread_pct"], "open_interest": ins["open_interest"],
            "volume": ins["volume"], "age_hours": ins["age_hours"],
            "delta": delta, "abs_delta": abs(delta), "delta_bucket": delta_bucket(abs(delta), edges),
            "bs_price_usd": price,
            "inversion_error_vol_pts": 100.0 * (iv_back - sig),
            "binomial_iv_diff_vol_pts": 100.0 * (bs_iv(bin_p, S, K, T, r, typ, q) - sig),
            "trinomial_iv_diff_vol_pts": 100.0 * (bs_iv(tri_p, S, K, T, r, typ, q) - sig),
            "mc_iv_diff_vol_pts": 100.0 * (bs_iv(mc_p, S, K, T, r, typ, q) - sig),
            "american_iv_diff_vol_pts": 100.0 * (bs_iv(am_p, S, K, T, r, typ, q) - sig),
        })
    return pd.DataFrame(out)


def spread_percentile(spread: float, valid_spreads: np.ndarray) -> float:
    if len(valid_spreads) == 0:
        return 100.0
    return 100.0 * float(np.sum(valid_spreads < spread)) / len(valid_spreads)


def run_scan(ds: Dataset, quotes: pd.DataFrame, surface: pd.DataFrame, cfg: dict):
    """Divergence, z, BH-FDR, costs and net edge; returns (scored universe, tickets, facts)."""
    s, c = cfg["scan"], cfg["costs"]
    mult = float(cfg["underlying"]["contract_multiplier"])
    uni = surface.copy().sort_values("instrument").reset_index(drop=True)
    if uni.empty:
        return uni, pd.DataFrame(), {"universe_n": 0, "candidate_n": 0, "tickets_n": 0}
    valid = quotes["spread_pct"].dropna().to_numpy()
    valid = valid[valid > 0]
    uni["spread_pctile"] = [spread_percentile(x, valid) for x in uni["spread_pct"]]
    snap_day = ds.snapshot_time.tz_localize(None).normalize()
    vix_close = last_on_or_before(ds.vix, snap_day)
    regime = "stress" if (vix_close >= float(c["vix_stress_threshold"])
                          or (uni["spread_pctile"] >= float(c["spread_pctile_stress_threshold"])).any()) \
        else "normal"
    frac = float(c["option_spread_fraction"][regime])

    uni["divergence_vol_pts"] = uni["iv_pct"] - 100.0 * uni["fair_vol"]
    mu = float(uni["divergence_vol_pts"].mean())
    sd = float(uni["divergence_vol_pts"].std(ddof=1)) if len(uni) > 1 else 0.0
    uni["z"] = (uni["divergence_vol_pts"] - mu) / sd if sd > 0 else 0.0
    uni["p_value"] = [2 * (1 - norm_cdf(abs(z))) for z in uni["z"]]
    uni["q_bh"] = benjamini_hochberg(uni["p_value"].to_numpy())
    uni["material"] = (uni["divergence_vol_pts"].abs() >= float(s["min_abs_divergence_vol_pts"])) \
        & (uni["z"].abs() >= float(s["divergence_z_threshold"]))

    comm = float(c["commission_per_contract_side"])
    vega = [mult * vega_per_vol_point(r.spot, r.strike, r.ttm_years, r.rate, r.fair_vol, r.dividend_yield)
            for r in uni.itertuples()]
    uni["vega_usd_per_vol_pt"] = vega
    uni["cost_usd_roundtrip"] = frac * (uni["ask"] - uni["bid"]) * mult + 2 * comm
    uni["cost_vol_pts"] = np.where(uni["vega_usd_per_vol_pt"] > 0,
                                   uni["cost_usd_roundtrip"] / uni["vega_usd_per_vol_pt"], np.inf)
    uni["premium_usd"] = uni["mid"] * mult
    uni["cost_pct_premium"] = 100.0 * uni["cost_usd_roundtrip"] / uni["premium_usd"]
    uni["gross_edge_vol_pts"] = uni["divergence_vol_pts"].abs()
    uni["net_edge_vol_pts"] = uni["gross_edge_vol_pts"] - uni["cost_vol_pts"]
    uni["side"] = np.where(uni["divergence_vol_pts"] > 0, "short_vol", "long_vol")

    cands = uni[uni["net_edge_vol_pts"] > 0].copy()
    cands["_absz"] = cands["z"].abs()
    cands = cands.sort_values(["_absz", "net_edge_vol_pts", "instrument"],
                              ascending=[False, False, True]).drop(columns="_absz")
    cands["rank"] = np.arange(1, len(cands) + 1)
    uni = uni.merge(cands[["instrument", "rank"]], on="instrument", how="left")

    size = int(s["size_contracts"])
    top = cands.head(int(s["max_tickets"]))
    tickets = pd.DataFrame({
        "ticket_id": [f"T{r:03d}" for r in top["rank"]],
        "instrument": top["instrument"].values,
        "option_type": top["option_type"].values,
        "strike": top["strike"].values,
        "expiry": top["expiry"].values,
        "side": top["side"].values,
        "size_contracts": size,
        "premium_usd": (top["premium_usd"] * size).round(2).values,
        # The scenario replays each ticket as a rolling trade with this moneyness and tenor,
        # starting on test_start. The trade was chosen from the later snapshot, so the replay
        # is hypothetical (see README).
        "moneyness": top["moneyness"].values,
        "days_to_expiry": np.rint(top["ttm_years"].to_numpy() * 365.0).astype(int),
        "entry_date": str(pd.Timestamp(cfg["time_split"]["test_start"]).date()),
        "iv_pct": top["iv_pct"].values,
        "fair_vol": top["fair_vol"].values,
        "z_score": top["z"].values,
        "fdr_q": top["q_bh"].values,
        "gross_edge_vol_pts": top["gross_edge_vol_pts"].values,
        "cost_vol_pts": top["cost_vol_pts"].values,
        "net_edge_vol_pts": top["net_edge_vol_pts"].values,
        "rank": top["rank"].values,
    })
    alpha = float(s["fdr_alpha"])
    facts = {
        "universe_n": int(len(uni)), "material_n": int(uni["material"].sum()),
        "fdr_significant_n": int((uni["q_bh"] <= alpha).sum()), "fdr_alpha": alpha,
        "min_q": float(uni["q_bh"].min()), "candidate_n": int(len(cands)),
        "tickets_n": int(len(tickets)), "max_tickets": int(s["max_tickets"]),
        "dropped_net_le_zero_n": int((uni["net_edge_vol_pts"] <= 0).sum()),
        "short_vol_n": int((tickets["side"] == "short_vol").sum()),
        "long_vol_n": int((tickets["side"] == "long_vol").sum()),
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
