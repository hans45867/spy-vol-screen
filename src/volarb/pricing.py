"""Option pricing: Black-Scholes, CRR binomial, Boyle trinomial and Monte-Carlo.

Conventions: sigma is annualized decimal volatility, T is in years (calendar days / 365),
r is an annualized decimal rate, dividends are zero. Deribit BTC options are European.

Ported from the original run's scripts/pricing_models.py without changes to the formulas.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

MC_DEFAULT_SEED = 20261118


def bs_price(S, K, T, r, sigma, opt_type="call"):
    """Closed-form Black-Scholes price (European)."""
    if sigma <= 0.0 or T <= 0.0:
        return max(S - K * np.exp(-r * T), 0.0) if opt_type == "call" else \
            max(K * np.exp(-r * T) - S, 0.0)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_price_delta_vega(S, K, T, r, sigma, opt_type):
    """Price, delta and vega (per 1.00 of vol) used by the scenario simulation."""
    if T <= 0:
        return (max(S - K, 0.0) if opt_type == "call" else max(K - S, 0.0)), 0.0, 0.0
    if sigma <= 0:
        sigma = 1e-6
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    if opt_type == "call":
        price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
    vega = S * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * sq
    return float(price), float(delta), float(vega)


def bs_delta(S, K, T, r, sigma, opt_type):
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * np.sqrt(T))
    return float(norm.cdf(d1) if opt_type == "call" else norm.cdf(d1) - 1.0)


def vega_per_vol_point(S, K, T, r, sigma):
    """USD change in option value for a 1 vol-point (0.01) move, per 1 BTC of notional."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return S * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * math.sqrt(T) / 100.0


def no_arbitrage_bounds(S, K, T, r, opt_type):
    pv_k = K * np.exp(-r * T)
    if opt_type == "call":
        return max(S - pv_k, 0.0), S
    return max(pv_k - S, 0.0), K


def bs_iv(price, S, K, T, r, opt_type="call"):
    """Black-Scholes implied vol of `price`; NaN when the price is outside no-arbitrage bounds."""
    if not np.isfinite(price) or price <= 0.0:
        return np.nan
    lo, hi = no_arbitrage_bounds(S, K, T, r, opt_type)
    if price <= lo or price >= hi:
        return np.nan
    try:
        return brentq(lambda s: bs_price(S, K, T, r, s, opt_type) - price, 1e-6, 5.0,
                      xtol=1e-10, rtol=1e-9)
    except (ValueError, RuntimeError):
        return np.nan


def crr_binomial(S, K, T, r, sigma, N, opt_type="call", exercise="european"):
    """Cox-Ross-Rubinstein binomial tree."""
    if sigma <= 0.0 or T <= 0.0 or N < 1:
        return bs_price(S, K, T, r, sigma, opt_type)
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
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


def trinomial_price(S, K, T, r, sigma, N, opt_type="call", exercise="european"):
    """Boyle trinomial tree."""
    if sigma <= 0.0 or T <= 0.0 or N < 1:
        return bs_price(S, K, T, r, sigma, opt_type)
    dt = T / N
    u = np.exp(sigma * np.sqrt(3.0 * dt))
    mu = r - 0.5 * sigma ** 2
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


def mc_price(S, K, T, r, sigma, n_paths, opt_type="call", seed=MC_DEFAULT_SEED):
    """European price by antithetic Monte-Carlo on the exact GBM terminal distribution."""
    if sigma <= 0.0 or T <= 0.0:
        return bs_price(S, K, T, r, sigma, opt_type)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])
    s_t = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    pay = np.maximum(s_t - K, 0.0) if opt_type == "call" else np.maximum(K - s_t, 0.0)
    return float(np.exp(-r * T) * pay.mean())
