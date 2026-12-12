"""Cost accounting and the sign convention of the scenario simulation."""
import copy

import numpy as np
import pandas as pd
import pytest

from volarb.config import DEFAULTS
from volarb.data import Dataset
from volarb.scan import quote_table
from volarb.simulate import (Market, entry_cash, fill_multiplier, hedge_target, impact_cost,
                             option_leg_pnl, scenario_costs, simulate_ticket)

IMPACT = DEFAULTS["costs"]["impact"]


def mini(close, vix=15.0, option="C", dividends=None):
    """A tiny hand-made market: one 100-strike SPY option, zero rates, constant VIX."""
    days = pd.date_range("2024-01-01", periods=len(close), freq="D")
    close = np.asarray(close, dtype=float)
    spot = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": 1e10}, index=days)
    zero = pd.Series(0.0, index=days)
    name = f"SPY240329{option}00100000"
    stamp = str(days[-1].tz_localize("UTC"))
    # wider-spread neighbours so the traded option sits low in the spread percentile
    # (otherwise a one-quote book puts it at the 100th percentile = stress regime)
    rows = [{"contractSymbol": name, "lastTradeDate": stamp, "strike": 100.0, "bid": 9.0, "ask": 11.0,
             "volume": 500.0, "openInterest": 1000.0, "impliedVolatility": 0.2}]
    rows += [{"contractSymbol": f"SPY240329C{k * 1000:08d}", "lastTradeDate": stamp, "strike": float(k),
              "bid": 0.01, "ask": 0.02, "volume": 1.0, "openInterest": 1.0, "impliedVolatility": 0.3}
             for k in range(200, 1100, 100)]
    divs = pd.Series(dividends or {}, dtype=float)
    divs.index = pd.DatetimeIndex(divs.index)
    ds = Dataset(spot=spot, dividends=divs, vix=pd.Series(vix, index=days), rate_3m=zero, rate_1y=zero,
                 chain=pd.DataFrame(rows), snapshot_time=pd.Timestamp(days[-1]).tz_localize("UTC"))
    cfg = copy.deepcopy(DEFAULTS)
    mkt = Market(ds, cfg, quote_table(ds), dividend_yield=0.0)
    return cfg, mkt, name, days


def sim(cfg, mkt, name, days, side, scenario=None, tenor=90):
    t = {"ticket_id": "T001", "instrument": name, "side": side, "size_contracts": 1,
         "entry_date": days[0].date().isoformat(), "iv_pct": 60.0, "moneyness": 1.0,
         "days_to_expiry": tenor}
    recs, why = simulate_ticket(t, mkt, cfg, scenario_costs(cfg, scenario or {}), days[-1])
    assert why is None
    return pd.DataFrame(recs)


# --- sign convention ------------------------------------------------------------------
def test_sign_helpers():
    assert option_leg_pnl(12.0, 10.0, 1, "long_vol") == 2.0
    assert option_leg_pnl(12.0, 10.0, 1, "short_vol") == -2.0       # a seller loses when value rises
    assert hedge_target(0.6, 100, "long_vol") == pytest.approx(-60)  # long call hedged by selling shares
    assert hedge_target(0.6, 100, "short_vol") == pytest.approx(60)  # short call hedged by buying shares
    assert entry_cash("short_vol", 100.0) == 100.0                   # seller receives the premium
    assert entry_cash("long_vol", 100.0) == -100.0
    assert fill_multiplier("long_vol", 0.01) == pytest.approx(1.01)  # buyer pays up
    assert fill_multiplier("short_vol", 0.01) == pytest.approx(0.99)  # seller receives less


def test_short_option_earns_theta_when_spot_is_flat():
    cfg, mkt, name, days = mini([100.0] * 40)
    short = sim(cfg, mkt, name, days, "short_vol", {"zero_costs": True})
    long_ = sim(cfg, mkt, name, days, "long_vol", {"zero_costs": True})
    assert short["gross_usd"].sum() > 0
    assert np.allclose(short["gross_usd"], -long_["gross_usd"])


def test_short_option_loses_on_a_jump():
    path = [100.0] * 20 + [120.0] * 20
    cfg, mkt, name, days = mini(path)
    short = sim(cfg, mkt, name, days, "short_vol", {"zero_costs": True})
    jump_day = short.loc[short["date"] == days[20].date().isoformat(), "gross_usd"].item()
    assert jump_day < 0


# --- cost accounting -------------------------------------------------------------------
@pytest.mark.parametrize("vix", [15.0, 30.0])     # normal and stress regime
def test_every_row_satisfies_the_identity(vix):
    rng = np.random.default_rng(1)
    cfg, mkt, name, days = mini(100 * np.exp(np.cumsum(rng.normal(0, 0.04, 60))), vix=vix)
    d = sim(cfg, mkt, name, days, "short_vol")
    parts = d[["option_spread_usd", "hedge_cost_usd", "borrow_usd", "impact_usd", "commission_usd"]].sum(axis=1)
    assert np.allclose(d["costs_usd"], parts, atol=1e-12)
    assert np.allclose(d["net_usd"], d["gross_usd"] + d["dividend_usd"] + d["interest_usd"] - d["costs_usd"],
                       atol=1e-12)
    assert d["regime"].eq("stress" if vix >= 25 else "normal").all()


def test_frictionless_has_no_costs_and_stress_triples_them():
    rng = np.random.default_rng(2)
    cfg, mkt, name, days = mini(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 60))))
    off = sim(cfg, mkt, name, days, "short_vol")
    free = sim(cfg, mkt, name, days, "short_vol", {"zero_costs": True})
    x3 = sim(cfg, mkt, name, days, "short_vol", {"cost_multiplier": 3.0})
    assert free["costs_usd"].abs().sum() == 0.0
    assert off["costs_usd"].sum() > 0
    # spread, hedge and commission are linear in the multiplier; impact is a power law of a
    # notional that itself moves with the fill, so it is tested separately
    for c in ("option_spread_usd", "hedge_cost_usd", "borrow_usd", "commission_usd"):
        assert x3[c].sum() == pytest.approx(3 * off[c].sum(), rel=1e-12), c
    assert x3["costs_usd"].sum() > 2.9 * off["costs_usd"].sum()
    assert np.allclose(off["gross_usd"], free["gross_usd"])          # costs never change gross


def test_entry_and_exit_charge_half_the_spread_fraction():
    cfg, mkt, name, days = mini([100.0] * 30)
    d = sim(cfg, mkt, name, days, "short_vol")
    rel = (11.0 - 9.0) / 10.0
    half = cfg["costs"]["option_spread_fraction"]["normal"] / 2 * rel
    assert d["option_spread_usd"].iloc[0] == pytest.approx(half * d["option_mark_usd"].iloc[0])
    assert d["option_spread_usd"].iloc[-1] == pytest.approx(half * d["option_mark_usd"].iloc[-1])
    assert d["commission_usd"].sum() == pytest.approx(2 * cfg["costs"]["commission_per_contract_side"])


def test_hedge_cost_is_bps_of_traded_notional():
    rng = np.random.default_rng(3)
    cfg, mkt, name, days = mini(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 30))))
    d = sim(cfg, mkt, name, days, "long_vol")
    traded = np.abs(np.diff(np.r_[0.0, d["hedge_shares"].to_numpy()])) * d["spot"].to_numpy()
    bps = cfg["costs"]["hedge_bps_one_way"]["normal"] / 1e4
    assert np.allclose(d["hedge_cost_usd"], bps * traded)


def test_weekly_hedge_rebalances_every_seventh_day():
    cfg, mkt, name, days = mini(np.linspace(100, 110, 29))
    d = sim(cfg, mkt, name, days, "short_vol", {"hedge_every_n": 7})
    assert d.index[d["rebalanced"]].tolist() == [0, 7, 14, 21, 28]


def test_position_is_sized_by_the_contract_multiplier():
    cfg, mkt, name, days = mini([100.0] * 10)
    d = sim(cfg, mkt, name, days, "long_vol", {"zero_costs": True})
    assert mkt.multiplier == 100
    assert d["hedge_shares"].iloc[0] == pytest.approx(-100 * d["delta"].iloc[0])
    assert d["option_mark_usd"].iloc[0] > 100 * 1.0      # a 100-strike ATM call at 60% vol, x100


def test_short_hedge_pays_the_dividend_and_long_hedge_receives_it():
    days = pd.date_range("2024-01-01", periods=20, freq="D")
    ex = days[10]
    cfg, mkt, name, _ = mini([100.0] * 20, dividends={ex: 1.5})
    long_call = sim(cfg, mkt, name, days, "long_vol", {"zero_costs": True})   # hedge = short shares
    short_call = sim(cfg, mkt, name, days, "short_vol", {"zero_costs": True})  # hedge = long shares
    row = long_call.index[long_call["date"] == ex.date().isoformat()][0]
    assert long_call.loc[row, "dividend_usd"] == pytest.approx(long_call.loc[row - 1, "hedge_shares"] * 1.5)
    assert long_call.loc[row, "dividend_usd"] < 0 < short_call.loc[row, "dividend_usd"]
    assert (long_call["dividend_usd"].drop(index=row) == 0).all()


def test_borrow_fee_applies_to_short_hedges_only():
    cfg, mkt, name, days = mini([100.0] * 20)
    long_call = sim(cfg, mkt, name, days, "long_vol")     # short shares -> borrow fee
    short_call = sim(cfg, mkt, name, days, "short_vol")   # long shares  -> none
    assert long_call["borrow_usd"].sum() > 0
    assert short_call["borrow_usd"].sum() == 0
    h, s = long_call["hedge_shares"].to_numpy(), long_call["spot"].to_numpy()
    bps = cfg["costs"]["borrow_bps_annual"] / 1e4
    expected = np.r_[0.0, bps * np.maximum(-h[:-1], 0) * s[:-1] * 1 / 365.0]
    assert np.allclose(long_call["borrow_usd"], expected)


def test_rolling_replay_settles_at_intrinsic_and_reopens_at_the_same_moneyness():
    rng = np.random.default_rng(4)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 40)))
    cfg, mkt, name, days = mini(close)
    d = sim(cfg, mkt, name, days, "short_vol", tenor=10)
    rolls = d.index[d["rolled"]].tolist()
    assert rolls == [10, 20, 30]                      # daily calendar: expiry falls on a spot day
    for i in rolls:
        assert d.loc[i, "contract_strike"] == pytest.approx(d.loc[i, "spot"])     # moneyness 1.0
        k_old = d.loc[i - 1, "contract_strike"]
        intrinsic = max(d.loc[i, "spot"] - k_old, 0.0) * 100
        # gross on a roll day = settlement of the old contract against yesterday's mark + hedge P&L
        hedge_pnl = d.loc[i - 1, "hedge_shares"] * (d.loc[i, "spot"] - d.loc[i - 1, "spot"])
        assert d.loc[i, "gross_usd"] == pytest.approx(-(intrinsic - d.loc[i - 1, "option_mark_usd"]) + hedge_pnl)
    comm = cfg["costs"]["commission_per_contract_side"]
    assert d["commission_usd"].sum() == pytest.approx(comm * (1 + len(rolls) + 1))   # open, rolls, close
    assert np.allclose(d["net_usd"], d["gross_usd"] + d["dividend_usd"] + d["interest_usd"] - d["costs_usd"])


def test_adv_is_in_dollars():
    cfg, mkt, name, days = mini([200.0] * 30)
    assert mkt.adv_at(days[-1], 200.0) == pytest.approx(1e10 * 200.0)


def test_impact_is_zero_below_the_adv_threshold_and_power_law_above():
    assert impact_cost(1_000.0, 1e9, "normal", IMPACT) == 0.0
    q = 0.10                                        # 10% of ADV = 2x the 5% threshold
    cost = impact_cost(q * 1e6, 1e6, "normal", IMPACT)
    assert cost == pytest.approx(q * 1e6 * 10.0 * 2 ** 0.6 / 1e4)
    assert impact_cost(q * 1e6, 1e6, "stress", IMPACT) == pytest.approx(3 * cost)


def test_scan_round_trip_cost(example_run):
    cfg, out, summary = example_run
    u = pd.read_csv(out / "screen_universe.csv")
    frac = summary["scan"]["option_spread_fraction"]
    mult = cfg["underlying"]["contract_multiplier"]
    expected = frac * (u["ask"] - u["bid"]) * mult + 2 * cfg["costs"]["commission_per_contract_side"]
    assert np.allclose(u["cost_usd_roundtrip"], expected)
    assert np.allclose(u["net_edge_vol_pts"], u["divergence_vol_pts"].abs() - u["cost_vol_pts"])
    t = pd.read_csv(out / "tickets.csv")
    assert (t["net_edge_vol_pts"] > 0).all()
