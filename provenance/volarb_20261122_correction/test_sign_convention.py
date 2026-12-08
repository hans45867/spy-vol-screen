# -*- coding: utf-8 -*-
"""
test_sign_convention.py -- Unit tests pinning the CORRECTED short-vol accounting
==================================================================================
Run:  python test_sign_convention.py      (plain-assert runner, exits non-zero on failure)
      pytest test_sign_convention.py      (if pytest available)

Pinned semantics (task T-SIGN-001 goal 4, recon section 6.2.4):
  * short call + rising spot  => NEGATIVE option-leg P&L
  * short put  + falling spot => NEGATIVE option-leg P&L
  * long call + rising spot   => POSITIVE option-leg P&L
  * long put  + falling spot  => POSITIVE option-leg P&L
  * hedge position for shorts = +delta*size (short call => long spot)
  * cash RECEIVES premium at entry for shorts (interest becomes income)
  * seller receives bid / buyer pays ask (fill direction)
  * jump_overlay non-jump filter excludes jump days (recon 5.4 fix)
  * per-day net = gross + interest - costs (interest itemized)

All tests are deterministic and synthetic (no sealed data required), so they
pin the accounting semantics independently of any data pipeline.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import backtest_engine_v3 as eng

EPS = 1e-9
TEST_END = eng.TEST_END


# ----------------------------------------------------------------------------
# Synthetic input builders (deterministic)
# ----------------------------------------------------------------------------
def build_inputs(spot_dates, spot_values, opt_type, strike=100.0, side=None,
                 mark_iv_pct=30.0, premium_scale=1.0):
    """Build a single-ticket synthetic world (profile/instruments/rates/adv/vix)."""
    instr = "TEST-%s-%s" % (opt_type.upper(), "".join(str(x) for x in spot_values))
    entry = spot_dates[0]
    spot = pd.Series(spot_values, index=pd.DatetimeIndex(pd.to_datetime(spot_dates)).date,
                     name="Close")
    # quote profile: mid=1.0, spread=0.02 -> rel=0.02 (half_rel=0.0003 normal frac 0.03)
    prof_rows = {"instrument": [instr], "option_type": [("C" if opt_type == "call" else "P")],
                 "mark_iv": [mark_iv_pct], "bid_price": [0.99], "ask_price": [1.01],
                 "underlying_price": [float(spot_values[0])], "spread_pct": [2.0]}
    profile = pd.DataFrame(prof_rows).set_index("instrument")
    pctiles = pd.Series({instr: 50.0}, name="spread_pctile")
    instruments = {instr: {
        "creation": pd.Timestamp(entry).date(),
        "expiry": pd.Timestamp("2030-12-31").date(),
        "strike": strike, "option_type": opt_type,
        "contract_size": 1.0, "lot_size": 1.0, "is_active": True, "state": "open"}}
    dts = pd.DatetimeIndex(pd.to_datetime(spot_dates)).date
    vix = pd.Series([15.0] * len(dts), index=dts)
    r3 = pd.Series([4.0] * len(dts), index=dts)   # percent
    r1 = pd.Series([4.0] * len(dts), index=dts)   # percent
    adv = pd.Series([5e9] * len(dts), index=dts)  # huge ADV => impact=0
    ticket = {"ticket_id": "UT1", "instrument": instr, "side": side,
              "entry_date": entry, "size_contracts": 1}
    return ticket, spot, vix, r3, r1, profile, pctiles, instruments, adv


def run(ticket, spot, vix, r3, r1, profile, pctiles, instruments, adv):
    impact = []
    notes = []
    recs, err = eng.simulate_ticket(ticket, spot, vix, r3, r1, profile, pctiles,
                                    instruments, adv, impact, notes.append)
    assert recs is not None, "simulation failed: %s" % err
    return pd.DataFrame(recs)


def option_leg_from_recs(df, side):
    """Reconstruct the option-leg P&L of the LAST day from the per-day records:
    option_mark_usd = V*size, so opt_pnl = s*(V_last - V_prev)*size
    (exactly what the engine books)."""
    last = df.iloc[-1]
    prev = df.iloc[-2]
    return eng.option_leg_pnl(last["option_mark_usd"], prev["option_mark_usd"], 1, side)


# ----------------------------------------------------------------------------
# 1. Pure helper tests
# ----------------------------------------------------------------------------
def test_side_mult():
    assert eng.side_mult("short_vol") == -1.0
    assert eng.side_mult("long_vol") == 1.0


def test_short_call_rising_option_leg_negative():
    # short call: spot rises => call value V > Vp => short loses
    assert eng.option_leg_pnl(110.0, 100.0, 1, "short_vol") < 0.0


def test_short_put_falling_option_leg_negative():
    # short put: spot falls => put value V > Vp => short loses
    assert eng.option_leg_pnl(12.0, 10.0, 1, "short_vol") < 0.0


def test_long_opposite_positive():
    assert eng.option_leg_pnl(110.0, 100.0, 1, "long_vol") > 0.0   # long call rising
    assert eng.option_leg_pnl(12.0, 10.0, 1, "long_vol") > 0.0    # long put falling


def test_hedge_plus_delta_for_shorts():
    assert eng.hedge_target(0.5, 1, "short_vol") == 0.5    # short call => long spot
    assert eng.hedge_target(-0.5, 1, "short_vol") == -0.5  # short put => short spot
    assert eng.hedge_target(0.5, 2, "short_vol") == 1.0    # scales with size
    assert eng.hedge_target(0.5, 1, "long_vol") == -0.5    # long call => short spot
    assert eng.hedge_target(-0.5, 1, "long_vol") == 0.5    # long put => long spot


def test_cash_receives_premium_for_shorts():
    assert eng.entry_cash("short_vol", 100.0) == 100.0     # short receives premium
    assert eng.entry_cash("long_vol", 100.0) == -100.0     # long pays premium


def test_fill_direction():
    assert abs(eng.fill_multiplier("short_vol", 0.02) - 0.98) < EPS  # seller at bid
    assert abs(eng.fill_multiplier("long_vol", 0.02) - 1.02) < EPS   # buyer at ask


# ----------------------------------------------------------------------------
# 2. Integration tests through simulate_ticket (synthetic spot paths)
# ----------------------------------------------------------------------------
def test_integration_short_call_rising_spot():
    ticket, spot, vix, r3, r1, prof, pct, inst, adv = build_inputs(
        ["2026-01-05", "2026-01-06"], [100.0, 110.0], "call", side="short_vol")
    df = run(ticket, spot, vix, r3, r1, prof, pct, inst, adv)
    # CASH SIGN (premium flow, independent of hedge notional):
    # short RECEIVES premium => entry premium cash flow > 0.
    # premium = option_mark_usd * fill_multiplier(side, half_rel) with
    # half_rel = (0.03/2)*rel, rel=(ask-bid)/mid = 0.02/1.0 = 0.02 (test inputs).
    half_rel = (0.03 / 2.0) * (0.02 / 1.0)
    premium_flow = eng.entry_cash("short_vol",
                                  df.iloc[0]["option_mark_usd"]
                                  * eng.fill_multiplier("short_vol", half_rel))
    assert premium_flow > 0.0, "short must RECEIVE premium at entry"
    # HEDGE SIGN: short call (delta>0) => hedge position LONG spot
    assert df.iloc[0]["hedge_notional_usd"] > 0.0
    # option leg: rising spot => negative
    oleg = option_leg_from_recs(df, "short_vol")
    assert oleg < 0.0, "short call + rising spot must give negative option-leg P&L"
    # per-day identity: net = gross + interest - costs
    last = df.iloc[-1]
    costs = last["hedge_costs_usd"] + last["impact_usd"] + last["commission_usd"] \
        + last["exit_charge_usd"]
    assert abs(last["net_pnl_usd"] - (last["gross_pnl_usd"] + last["interest_usd"] - costs)) < 1e-6


def test_integration_short_put_falling_spot():
    ticket, spot, vix, r3, r1, prof, pct, inst, adv = build_inputs(
        ["2026-02-02", "2026-02-03"], [100.0, 90.0], "put", side="short_vol")
    df = run(ticket, spot, vix, r3, r1, prof, pct, inst, adv)
    assert df.iloc[0]["cash_net"] > 0.0
    oleg = option_leg_from_recs(df, "short_vol")
    assert oleg < 0.0, "short put + falling spot must give negative option-leg P&L"


def test_integration_long_opposite():
    half_rel = (0.03 / 2.0) * (0.02 / 1.0)
    t1, s1, v1, r31, r11, p1, pc1, i1, a1 = build_inputs(
        ["2026-03-02", "2026-03-03"], [100.0, 110.0], "call", side="long_vol")
    df1 = run(t1, s1, v1, r31, r11, p1, pc1, i1, a1)
    # long pays premium (cash flow < 0); hedge SHORT spot for long call
    premium_flow1 = eng.entry_cash("long_vol",
                                   df1.iloc[0]["option_mark_usd"]
                                   * eng.fill_multiplier("long_vol", half_rel))
    assert premium_flow1 < 0.0, "long must PAY premium at entry"
    assert df1.iloc[0]["hedge_notional_usd"] < 0.0
    assert option_leg_from_recs(df1, "long_vol") > 0.0
    t2, s2, v2, r32, r12, p2, pc2, i2, a2 = build_inputs(
        ["2026-03-02", "2026-03-03"], [100.0, 90.0], "put", side="long_vol")
    df2 = run(t2, s2, v2, r32, r12, p2, pc2, i2, a2)
    assert df2.iloc[0]["hedge_notional_usd"] > 0.0   # long put => long spot
    assert option_leg_from_recs(df2, "long_vol") > 0.0


def test_integration_interest_income_on_short():
    # short option with large premium and tiny hedge => positive cash => income
    t, spot, vix, r3, r1, prof, pct, inst, adv = build_inputs(
        ["2026-04-01", "2026-04-02"], [100.0, 100.5], "put", side="short_vol",
        mark_iv_pct=30.0)
    df = run(t, spot, vix, r3, r1, prof, pct, inst, adv)
    assert df.iloc[0]["cash_net"] > 0.0
    # positive cash balance earns interest => day-1 interest_usd > 0 (income)
    assert df.iloc[1]["interest_usd"] > 0.0, \
        "short-vol positive cash balance must accrue positive interest (income)"


# ----------------------------------------------------------------------------
# 3. jump_overlay non-jump filter (recon 5.4 fix)
# ----------------------------------------------------------------------------
def test_jump_overlay_nonjump_excludes_jump_days():
    idx = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    spot = pd.Series([100.0, 108.0, 108.5], index=idx.date)   # Jan6 = jump (+8%)
    pnl = pd.Series([1.0, 50.0, 2.0], index=idx)
    out, jf = eng.jump_overlay(spot, pnl)
    assert out["jump_days"] >= 1
    jump_dates = set(pd.to_datetime(jf["date"]).dt.date)
    assert "2026-01-06" in {str(d) for d in jump_dates}
    # hand-computed non-jump mean over [Jan5, Jan7]
    nonjump = pnl[[d.date() not in jump_dates for d in pnl.index]]
    expected = float(nonjump.mean())
    assert abs(out["nonjump_mean_usd"] - expected) < 1e-9
    # the fixed filter must differ from the (buggy) all-day mean when a jump exists
    assert abs(out["nonjump_mean_usd"] - float(pnl.mean())) > 1e-9


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")
             and callable(v)]
    failed = []
    for t in tests:
        try:
            t()
            print("PASS %s" % t.__name__)
        except Exception as e:  # noqa: BLE001
            failed.append(t.__name__)
            print("FAIL %s: %s" % (t.__name__, e))
    if failed:
        print("\n%d/%d tests FAILED: %s" % (len(failed), len(tests), failed))
        return 1
    print("\nALL %d TESTS PASSED (green)" % len(tests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
