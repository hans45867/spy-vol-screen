# -*- coding: utf-8 -*-
"""
pricing_models.py  (run volarb_20261118, pricing-worker, Gate B t3)
-------------------------------------------------------------------
Deterministic pricing-model library for the Gate B pricing-model evidence
(t3-pricing-evidence).  Implements the four candidate fair-value models:

    black_scholes  : closed-form European BS price + BS implied-vol inversion
    binomial       : CRR binomial tree (European or American exercise)
    trinomial      : Boyle trinomial tree (European or American exercise)
    monte_carlo    : antithetic GBM Monte-Carlo (European, seeded)

All functions are pure numpy/scipy (allowlist: numpy, scipy, pandas).  No RNG
is used except monte_carlo, which uses a FIXED seed (default 20261118) so
outputs are byte-reproducible.  No data I/O happens here.

Vol conventions: sigma is annualized decimal vol (e.g. 0.21 = 21%); T is in
years (days/365); r is annualized decimal rate.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

__all__ = ["bs_price", "bs_iv", "crr_binomial", "trinomial_price",
           "mc_price", "model_price", "model_iv"]

MC_DEFAULT_SEED = 20261118


# ---------------------------------------------------------------------------
# Black-Scholes
# ---------------------------------------------------------------------------
def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             opt_type: str = "call") -> float:
    """Closed-form Black-Scholes price (European)."""
    if sigma <= 0.0 or T <= 0.0:
        return max(S - K * np.exp(-r * T), 0.0) if opt_type == "call" else \
               max(K * np.exp(-r * T) - S, 0.0)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if opt_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def _noarb_bounds(S: float, K: float, T: float, r: float, opt_type: str):
    """European no-arb bounds: (lower, upper). Upper widened for American puts
    (early-exercise cap K) so american-convention prices can be inverted."""
    pvK = K * np.exp(-r * T)
    if opt_type == "call":
        return max(S - pvK, 0.0), S
    return max(pvK - S, 0.0), K


def bs_iv(price: float, S: float, K: float, T: float, r: float,
          opt_type: str = "call") -> float:
    """Implied vol of `price` under BS (European). Returns np.nan if price is
    outside no-arb bounds (e.g. bad quotes, tree/MC noise)."""
    if not np.isfinite(price) or price <= 0.0:
        return np.nan
    lo, hi = _noarb_bounds(S, K, T, r, opt_type)
    if price <= lo or price >= hi:
        return np.nan
    try:
        f = lambda s: bs_price(S, K, T, r, s, opt_type) - price
        return brentq(f, 1e-6, 5.0, xtol=1e-10, rtol=1e-9)
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# CRR binomial tree
# ---------------------------------------------------------------------------
def crr_binomial(S: float, K: float, T: float, r: float, sigma: float,
                 N: int, opt_type: str = "call",
                 exercise: str = "european") -> float:
    """CRR binomial tree price. exercise in {'european','american'}."""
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
    S_T = S * u ** (N - 2 * j)            # d^j = u^{-j}
    if opt_type == "call":
        V = np.maximum(S_T - K, 0.0)
    else:
        V = np.maximum(K - S_T, 0.0)
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[:-1] + (1.0 - p) * V[1:])
        if exercise == "american":
            jj = np.arange(i + 1)
            S_i = S * u ** (i - 2 * jj)
            if opt_type == "call":
                V = np.maximum(V, S_i - K)
            else:
                V = np.maximum(V, K - S_i)
    return float(V[0])


# ---------------------------------------------------------------------------
# Boyle trinomial tree
# ---------------------------------------------------------------------------
def trinomial_price(S: float, K: float, T: float, r: float, sigma: float,
                    N: int, opt_type: str = "call",
                    exercise: str = "european") -> float:
    """Boyle trinomial tree price. exercise in {'european','american'}."""
    if sigma <= 0.0 or T <= 0.0 or N < 1:
        return bs_price(S, K, T, r, sigma, opt_type)
    dt = T / N
    u = np.exp(sigma * np.sqrt(3.0 * dt))
    d = 1.0 / u
    mu = r - 0.5 * sigma ** 2
    sqrt_dt12 = np.sqrt(dt / (12.0 * sigma ** 2))
    pu = 1.0 / 6.0 + mu * sqrt_dt12
    pd = 1.0 / 6.0 - mu * sqrt_dt12
    pm = 2.0 / 3.0
    if not (0.0 < pu < 1.0 and 0.0 < pd < 1.0):
        return np.nan
    disc = np.exp(-r * dt)
    k = np.arange(-N, N + 1)
    S_T = S * u ** k
    if opt_type == "call":
        V = np.maximum(S_T - K, 0.0)
    else:
        V = np.maximum(K - S_T, 0.0)
    for i in range(N - 1, -1, -1):
        # node k at step i+1 lives at array position k+i+1; up (k+1) -> [j+2],
        # middle (k) -> [j+1], down (k-1) -> [j]  =>  V = pu*V[2:] + pm*V[1:-1] + pd*V[:-2]
        V = disc * (pu * V[2:] + pm * V[1:-1] + pd * V[:-2])
        if exercise == "american":
            kk = np.arange(-i, i + 1)
            S_i = S * u ** kk
            if opt_type == "call":
                V = np.maximum(V, S_i - K)
            else:
                V = np.maximum(V, K - S_i)
    return float(V[0])


# ---------------------------------------------------------------------------
# Monte Carlo (European, antithetic, fixed seed)
# ---------------------------------------------------------------------------
def mc_price(S: float, K: float, T: float, r: float, sigma: float,
             n_paths: int, opt_type: str = "call", seed: int = MC_DEFAULT_SEED) -> float:
    """European option price by antithetic GBM Monte-Carlo with fixed seed.
    Uses the exact terminal distribution (no time-stepping), so it converges
    to the BS price."""
    if sigma <= 0.0 or T <= 0.0:
        return bs_price(S, K, T, r, sigma, opt_type)
    rng = np.random.default_rng(seed)
    n = n_paths // 2
    z = rng.standard_normal(n)
    z = np.concatenate([z, -z])                     # antithetic pair
    S_T = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    if opt_type == "call":
        pay = np.maximum(S_T - K, 0.0)
    else:
        pay = np.maximum(K - S_T, 0.0)
    return float(np.exp(-r * T) * pay.mean())


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
def model_price(model: str, S: float, K: float, T: float, r: float, sigma: float,
                params: dict, opt_type: str = "call",
                exercise: str = "european", seed: int = MC_DEFAULT_SEED) -> float:
    """Dispatch to the requested model with its calibrated params."""
    if model == "black_scholes":
        return bs_price(S, K, T, r, sigma, opt_type)
    if model == "binomial":
        return crr_binomial(S, K, T, r, sigma, int(params["N"]), opt_type, exercise)
    if model == "trinomial":
        return trinomial_price(S, K, T, r, sigma, int(params["N"]), opt_type, exercise)
    if model == "monte_carlo":
        return mc_price(S, K, T, r, sigma, int(params["paths"]), opt_type, seed)
    raise ValueError(f"unknown model: {model}")


def model_iv(model: str, S: float, K: float, T: float, r: float, sigma: float,
             params: dict, opt_type: str = "call",
             exercise: str = "european", seed: int = MC_DEFAULT_SEED) -> float:
    """Model-fair vol = BS implied vol inverted from the model price computed
    with the calibrated vol input `sigma`."""
    price = model_price(model, S, K, T, r, sigma, params, opt_type, exercise, seed)
    return bs_iv(price, S, K, T, r, opt_type)
