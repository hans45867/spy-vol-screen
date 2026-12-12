import math

import numpy as np
import pytest

from volarb.pricing import (bs_iv, bs_price, bs_price_delta_vega, crr_binomial, mc_price,
                            trinomial_price, vega_per_vol_point)

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20


def test_black_scholes_textbook_values():
    # Hull, Options, Futures and Other Derivatives: S=K=100, T=1, r=5%, sigma=20%
    assert bs_price(S, K, T, R, SIG, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(S, K, T, R, SIG, "put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("k", [60.0, 90.0, 100.0, 120.0, 180.0])
def test_put_call_parity(k):
    lhs = bs_price(S, k, T, R, SIG, "call") - bs_price(S, k, T, R, SIG, "put")
    assert lhs == pytest.approx(S - k * math.exp(-R * T), abs=1e-10)


@pytest.mark.parametrize("typ", ["call", "put"])
@pytest.mark.parametrize("sig", [0.1, 0.45, 1.2])
@pytest.mark.parametrize("k", [70.0, 100.0, 140.0])
def test_implied_vol_round_trip(typ, sig, k):
    price = bs_price(S, k, 0.5, R, sig, typ)
    assert bs_iv(price, S, k, 0.5, R, typ) == pytest.approx(sig, abs=1e-8)


def test_implied_vol_outside_no_arbitrage_bounds_is_nan():
    assert np.isnan(bs_iv(0.0, S, K, T, R, "call"))
    assert np.isnan(bs_iv(S + 1.0, S, K, T, R, "call"))          # above the call's upper bound
    assert np.isnan(bs_iv(1e-9, S, 50.0, T, R, "call"))          # below intrinsic value


@pytest.mark.parametrize("typ", ["call", "put"])
def test_trees_and_monte_carlo_converge_to_black_scholes(typ):
    bs = bs_price(S, K, T, R, SIG, typ)
    assert crr_binomial(S, K, T, R, SIG, 500, typ) == pytest.approx(bs, abs=0.01)
    assert trinomial_price(S, K, T, R, SIG, 500, typ) == pytest.approx(bs, abs=0.01)
    assert mc_price(S, K, T, R, SIG, 200_000, typ) == pytest.approx(bs, abs=0.05)


def test_monte_carlo_is_deterministic_for_a_seed():
    assert mc_price(S, K, T, R, SIG, 5000, "call", seed=7) == mc_price(S, K, T, R, SIG, 5000, "call", seed=7)


def test_american_put_is_worth_at_least_the_european_put():
    eu = crr_binomial(S, 110.0, T, R, SIG, 300, "put", "european")
    am = crr_binomial(S, 110.0, T, R, SIG, 300, "put", "american")
    assert am >= eu
    assert am - eu > 0.05      # early exercise has value for an in-the-money put


@pytest.mark.parametrize("typ", ["call", "put"])
def test_simulation_greeks_match_finite_differences(typ):
    p, delta, vega = bs_price_delta_vega(S, 95.0, 0.3, R, 0.6, typ)
    assert p == pytest.approx(bs_price(S, 95.0, 0.3, R, 0.6, typ), rel=1e-12)
    h = 1e-4
    fd_delta = (bs_price(S + h, 95.0, 0.3, R, 0.6, typ) - bs_price(S - h, 95.0, 0.3, R, 0.6, typ)) / (2 * h)
    fd_vega = (bs_price(S, 95.0, 0.3, R, 0.6 + h, typ) - bs_price(S, 95.0, 0.3, R, 0.6 - h, typ)) / (2 * h)
    assert delta == pytest.approx(fd_delta, abs=1e-6)
    assert vega == pytest.approx(fd_vega, rel=1e-6)
    assert vega_per_vol_point(S, 95.0, 0.3, R, 0.6) == pytest.approx(fd_vega / 100.0, rel=1e-6)


# --- dividend yield (Black-Scholes-Merton) ----------------------------------------------
Q = 0.015


@pytest.mark.parametrize("k", [80.0, 100.0, 125.0])
def test_put_call_parity_with_dividend_yield(k):
    lhs = bs_price(S, k, T, R, SIG, "call", Q) - bs_price(S, k, T, R, SIG, "put", Q)
    assert lhs == pytest.approx(S * math.exp(-Q * T) - k * math.exp(-R * T), abs=1e-10)


def test_dividend_yield_lowers_calls_and_raises_puts():
    assert bs_price(S, K, T, R, SIG, "call", Q) < bs_price(S, K, T, R, SIG, "call")
    assert bs_price(S, K, T, R, SIG, "put", Q) > bs_price(S, K, T, R, SIG, "put")


@pytest.mark.parametrize("typ", ["call", "put"])
@pytest.mark.parametrize("k", [85.0, 100.0, 115.0])
def test_implied_vol_round_trip_with_dividend_yield(typ, k):
    price = bs_price(S, k, 0.4, R, 0.18, typ, Q)
    assert bs_iv(price, S, k, 0.4, R, typ, Q) == pytest.approx(0.18, abs=1e-10)


@pytest.mark.parametrize("typ", ["call", "put"])
def test_trees_and_monte_carlo_converge_with_dividend_yield(typ):
    bs = bs_price(S, K, T, R, SIG, typ, Q)
    assert crr_binomial(S, K, T, R, SIG, 500, typ, q=Q) == pytest.approx(bs, abs=0.01)
    assert trinomial_price(S, K, T, R, SIG, 500, typ, q=Q) == pytest.approx(bs, abs=0.01)
    assert mc_price(S, K, T, R, SIG, 200_000, typ, q=Q) == pytest.approx(bs, abs=0.05)


def test_american_call_on_a_dividend_payer_can_exceed_the_european():
    eu = crr_binomial(S, 70.0, T, 0.01, SIG, 400, "call", "european", q=0.06)
    am = crr_binomial(S, 70.0, T, 0.01, SIG, 400, "call", "american", q=0.06)
    assert am > eu + 0.05


@pytest.mark.parametrize("typ", ["call", "put"])
def test_greeks_with_dividend_yield_match_finite_differences(typ):
    p, delta, vega = bs_price_delta_vega(S, 95.0, 0.3, R, 0.25, typ, Q)
    h = 1e-4
    fd_delta = (bs_price(S + h, 95.0, 0.3, R, 0.25, typ, Q) - bs_price(S - h, 95.0, 0.3, R, 0.25, typ, Q)) / (2 * h)
    fd_vega = (bs_price(S, 95.0, 0.3, R, 0.25 + h, typ, Q) - bs_price(S, 95.0, 0.3, R, 0.25 - h, typ, Q)) / (2 * h)
    assert delta == pytest.approx(fd_delta, abs=1e-6)
    assert vega == pytest.approx(fd_vega, rel=1e-6)
    assert vega_per_vol_point(S, 95.0, 0.3, R, 0.25, Q) == pytest.approx(fd_vega / 100.0, rel=1e-6)
