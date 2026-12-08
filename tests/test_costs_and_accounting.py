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


def _ms(ts):
    return int(pd.Timestamp(ts).tz_localize("UTC").timestamp() * 1000)


def mini(close, vix=15.0, option="C"):
    """A tiny hand-made market: one 100-strike option, zero rates, constant VIX."""
    days = pd.date_range("2024-01-01", periods=len(close), freq="D")
    close = np.asarray(close, dtype=float)
    spot = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": 1e12}, index=days)
    zero = pd.Series(0.0, index=days)
    name = f"BTC-29MAR24-100-{option}"
    # wider-spread neighbours so the traded option sits low in the spread percentile
    # (otherwise a one-quote book puts it at the 100th percentile = stress regime)
    others = [{"instrument_name": f"BTC-29MAR24-{k}-C", "mark_iv": 70.0, "bid_price": 0.01,
               "ask_price": 0.02, "open_interest": 1.0, "volume": 1.0, "creation_timestamp": _ms(days[-1])}
              for k in range(200, 1100, 100)]
    ds = Dataset(spot=spot, vix=pd.Series(vix, index=days), rate_3m=zero, rate_1y=zero,
                 book=[{"instrument_name": name, "mark_iv": 60.0, "bid_price": 0.09, "ask_price": 0.11,
                        "open_interest": 1000.0, "volume": 500.0, "creation_timestamp": _ms(days[-1])}] + others,
                 instruments=[{"instrument_name": name, "creation_timestamp": _ms(days[0]),
                               "option_type": "call" if option == "C" else "put", "strike": 100.0}],
                 snapshot_time=pd.Timestamp(days[-1]).tz_localize("UTC"))
    cfg = copy.deepcopy(DEFAULTS)
    mkt = Market(ds, cfg, quote_table(ds))
    return cfg, mkt, name, days


def sim(cfg, mkt, name, days, side, scenario=None):
    t = {"ticket_id": "T001", "instrument": name, "side": side, "size_contracts": 1,
         "entry_date": days[0].date().isoformat()}
    recs, why = simulate_ticket(t, mkt, cfg, scenario_costs(cfg, scenario or {}), days[-1])
    assert why is None
    return pd.DataFrame(recs)


# --- sign convention ------------------------------------------------------------------
def test_sign_helpers():
    assert option_leg_pnl(12.0, 10.0, 1, "long_vol") == 2.0
    assert option_leg_pnl(12.0, 10.0, 1, "short_vol") == -2.0       # a seller loses when value rises
    assert hedge_target(0.6, 1, "long_vol") == pytest.approx(-0.6)   # long call hedged by selling spot
    assert hedge_target(0.6, 1, "short_vol") == pytest.approx(0.6)   # short call hedged by buying spot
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
    parts = d[["option_spread_usd", "hedge_cost_usd", "impact_usd", "commission_usd"]].sum(axis=1)
    assert np.allclose(d["costs_usd"], parts, atol=1e-12)
    assert np.allclose(d["net_usd"], d["gross_usd"] + d["interest_usd"] - d["costs_usd"], atol=1e-12)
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
    for c in ("option_spread_usd", "hedge_cost_usd", "commission_usd"):
        assert x3[c].sum() == pytest.approx(3 * off[c].sum(), rel=1e-12), c
    assert x3["costs_usd"].sum() > 2.9 * off["costs_usd"].sum()
    assert np.allclose(off["gross_usd"], free["gross_usd"])          # costs never change gross


def test_entry_and_exit_charge_half_the_spread_fraction():
    cfg, mkt, name, days = mini([100.0] * 30)
    d = sim(cfg, mkt, name, days, "short_vol")
    rel = (0.11 - 0.09) / 0.10
    half = cfg["costs"]["option_spread_fraction"]["normal"] / 2 * rel
    assert d["option_spread_usd"].iloc[0] == pytest.approx(half * d["option_mark_usd"].iloc[0])
    assert d["option_spread_usd"].iloc[-1] == pytest.approx(half * d["option_mark_usd"].iloc[-1])
    assert d["commission_usd"].sum() == pytest.approx(2 * cfg["costs"]["commission_per_contract_side"])


def test_hedge_cost_is_bps_of_traded_notional():
    rng = np.random.default_rng(3)
    cfg, mkt, name, days = mini(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 30))))
    d = sim(cfg, mkt, name, days, "long_vol")
    traded = np.abs(np.diff(np.r_[0.0, d["hedge_btc"].to_numpy()])) * d["spot"].to_numpy()
    bps = cfg["costs"]["hedge_bps_one_way"]["normal"] / 1e4
    assert np.allclose(d["hedge_cost_usd"], bps * traded)


def test_weekly_hedge_rebalances_every_seventh_day():
    cfg, mkt, name, days = mini(np.linspace(100, 110, 29))
    d = sim(cfg, mkt, name, days, "short_vol", {"hedge_every_n": 7})
    assert d.index[d["rebalanced"]].tolist() == [0, 7, 14, 21, 28]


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
    expected = frac * (u["ask"] - u["bid"]) * u["spot"] + 2 * cfg["costs"]["commission_per_contract_side"]
    assert np.allclose(u["cost_usd_roundtrip"], expected)
    assert np.allclose(u["net_edge_vol_pts"], u["divergence_vol_pts"].abs() - u["cost_vol_pts"])
    t = pd.read_csv(out / "tickets.csv")
    assert (t["net_edge_vol_pts"] > 0).all()
