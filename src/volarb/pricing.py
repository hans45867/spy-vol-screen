"""Option pricing: Black-Scholes-Merton, CRR binomial, Boyle trinomial and Monte-Carlo.

Conventions: sigma is annualized decimal volatility, T is in years (calendar days / 365),
r is an annualized decimal rate and q a continuous dividend yield (both decimal). Prices
are per share of the underlying; multiply by the contract multiplier for a contract.

Listed SPY options are American. The screen and the scenario simulation use the European
Black-Scholes-Merton formula, so an implied vol computed here is a European-equivalent IV;
the trees price the American contract and `scan.fair_vol_surface` reports the gap as a
diagnostic (see README, "Financial scope").
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

MC_DEFAULT_SEED = 20261118


def _d1d2(S, K, T, r, sigma, q):
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_t)
    return d1, d1 - sigma * sqrt_t


def bs_price(S, K, T, r, sigma, opt_type="call", q=0.0):
    """Closed-form Black-Scholes-Merton price (European)."""
    if sigma <= 0.0 or T <= 0.0:
        fwd_s, pv_k = S * np.exp(-q * T), K * np.exp(-r * T)
        return max(fwd_s - pv_k, 0.0) if opt_type == "call" else max(pv_k - fwd_s, 0.0)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    if opt_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_price_delta_vega(S, K, T, r, sigma, opt_type, q=0.0):
    """Price, delta and vega (per 1.00 of vol), per share, used by the scenario simulation."""
    if T <= 0:
        return (max(S - K, 0.0) if opt_type == "call" else max(K - S, 0.0)), 0.0, 0.0
    if sigma <= 0:
        sigma = 1e-6
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    if opt_type == "call":
        price = S * dq * norm.cdf(d1) - K * dr * norm.cdf(d2)
        delta = dq * norm.cdf(d1)
    else:
        price = K * dr * norm.cdf(-d2) - S * dq * norm.cdf(-d1)
        delta = dq * (norm.cdf(d1) - 1.0)
    vega = S * dq * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * sq
    return float(price), float(delta), float(vega)


def bs_delta(S, K, T, r, sigma, opt_type, q=0.0):
    d1, _ = _d1d2(S, K, T, r, sigma, q)
    dq = np.exp(-q * T)
    return float(dq * norm.cdf(d1) if opt_type == "call" else dq * (norm.cdf(d1) - 1.0))


def vega_per_vol_point(S, K, T, r, sigma, q=0.0):
    """USD change in option value for a 1 vol-point (0.01) move, per share of the underlying."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return S * math.exp(-q * T) * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * math.sqrt(T) / 100.0


def no_arbitrage_bounds(S, K, T, r, opt_type, q=0.0):
    pv_k, pv_s = K * np.exp(-r * T), S * np.exp(-q * T)
    if opt_type == "call":
        return max(pv_s - pv_k, 0.0), pv_s
    return max(pv_k - pv_s, 0.0), pv_k


def bs_iv(price, S, K, T, r, opt_type="call", q=0.0):
    """Black-Scholes-Merton implied vol of `price`; NaN outside the European no-arbitrage bounds."""
    if not np.isfinite(price) or price <= 0.0:
        return np.nan
    lo, hi = no_arbitrage_bounds(S, K, T, r, opt_type, q)
    if price <= lo or price >= hi:
        return np.nan
    try:
        return brentq(lambda s: bs_price(S, K, T, r, s, opt_type, q) - price, 1e-6, 5.0,
                      xtol=1e-14, rtol=1e-15)
    except (ValueError, RuntimeError):
        return np.nan


def crr_binomial(S, K, T, r, sigma, N, opt_type="call", exercise="european", q=0.0):
    """Cox-Ross-Rubinstein binomial tree."""
    if sigma <= 0.0 or T <= 0.0 or N < 1:
        return bs_price(S, K, T, r, sigma, opt_type, q)
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not (0.0 < p < 1.0):
        return np.nan
    disc = np.exp(-r * dt)
    j = np.arange(N + 1)
    s_t = S * u ** (N - 2 * j)
    v = np.maximum(s_t - K, 0.0) if opt_type == "call" else np.maximum(K - s_t, 0.0)
    for i in range(N - 1, -1, -1):
        v = disc * (p * v[:-1] + (1.0 - p) * v[1:])
        if exercise == "american":
            s_i = S * u ** (i - 2 * np.arange(i + 1))
            v = np.maximum(v, s_i - K) if opt_type == "call" else np.maximum(v, K - s_i)
    return float(v[0])


def trinomial_price(S, K, T, r, sigma, N, opt_type="call", exercise="european", q=0.0):
    """Boyle trinomial tree."""
    if sigma <= 0.0 or T <= 0.0 or N < 1:
        return bs_price(S, K, T, r, sigma, opt_type, q)
    dt = T / N
    u = np.exp(sigma * np.sqrt(3.0 * dt))
    mu = r - q - 0.5 * sigma ** 2
    k12 = np.sqrt(dt / (12.0 * sigma ** 2))
    pu = 1.0 / 6.0 + mu * k12
    pd_ = 1.0 / 6.0 - mu * k12
    pm = 2.0 / 3.0
    if not (0.0 < pu < 1.0 and 0.0 < pd_ < 1.0):
        return np.nan
    disc = np.exp(-r * dt)
    s_t = S * u ** np.arange(-N, N + 1)
    v = np.maximum(s_t - K, 0.0) if opt_type == "call" else np.maximum(K - s_t, 0.0)
    for i in range(N - 1, -1, -1):
        v = disc * (pu * v[2:] + pm * v[1:-1] + pd_ * v[:-2])
        if exercise == "american":
            s_i = S * u ** np.arange(-i, i + 1)
            v = np.maximum(v, s_i - K) if opt_type == "call" else np.maximum(v, K - s_i)
    return float(v[0])


def mc_price(S, K, T, r, sigma, n_paths, opt_type="call", seed=MC_DEFAULT_SEED, q=0.0):
    """European price by antithetic Monte-Carlo on the exact GBM terminal distribution."""
    if sigma <= 0.0 or T <= 0.0:
        return bs_price(S, K, T, r, sigma, opt_type, q)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])
    s_t = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    pay = np.maximum(s_t - K, 0.0) if opt_type == "call" else np.maximum(K - s_t, 0.0)
    return float(np.exp(-r * T) * pay.mean())
