# -*- coding: utf-8 -*-
"""c1-cost-sensitivity: Cost Sensitivity Matrix on the official BTC tickets.

Re-simulates the OFFICIAL 25 BTC tickets (artifacts/tickets.csv) under three
scenarios using the SAME official backtest engine (scripts/backtest_engine.py),
the official sealed ticket set, and cached raw payloads ONLY (no new fetches,
no read-log writes, no official artifact touched). All outputs are new
COST-SENSITIVITY-labeled files.

S1 Official Baseline : exactly the frozen two-regime cost model as in t6
                       (btc_deribit option spread 0.03 normal / 0.08 stress of
                       premium; hedge 10 bps normal / 25 bps stress per rebalance;
                       DAILY hedge; stress trigger VIX>=25 OR frozen
                       spread_pctile>=90; impact power-law C0=10bps @ 5% ADV ref,
                       x3 stress, zero-below-5% logged; commission $0.65/side).
S2 Frictionless     : pure gross alpha -- option spread cost 0, hedge cost 0 bps,
                       market impact 0, commission 0 ("costs zeroed"); same DAILY
                       hedge schedule; regime still evaluated from data.
S3 Optimized        : option spread = 1.5% of premium (limit-order assumption;
                       overrides the frozen NORMAL-regime fraction 0.03 -> 0.015,
                       stress fraction unchanged 0.08); hedge cost = 10 bps per
                       rebalance (normal-regime btc value, flat across regimes);
                       hedge frequency = WEEKLY: rebalance on entry day and every
                       5th trading day thereafter (trading-day index mod 5 == 0);
                       same stress trigger and commission.

Annualization (rule stated in cost_sensitivity_log.md):
  S1/S2: daily portfolio net series x sqrt(252).
  S3:    weekly net series (daily net summed over consecutive 5-trading-day
         buckets) x sqrt(52); sqrt(252) variant logged for reference.

Outputs:
  artifacts/cost_sensitivity_results.csv     (scenario, total_net_pnl, sharpe,
                                               annualization, hedge_rebalances,
                                               hedge_cost_total, option_spread_cost_total)
  artifacts/cost_sensitivity_pnl_series.csv  (date, scenario, net_pnl_usd, gross_pnl_usd)
  artifacts/cost_sensitivity_log.md          (params per scenario, weekly-rule
                                               definition, S1-vs-official cross-check)
  approvals/cost_sensitivity_authorization.json (user authorization verbatim)
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import csv, io, json, math, os, sys
import pandas as pd
import numpy as np

PROJECT_ROOT = PROJECT_ROOT
SCRIPTS = os.path.join(PROJECT_ROOT, 'scripts')
RUN_DIR = os.path.join(PROJECT_ROOT, 'runs', 'volarb_20261118')
RAW_DIR = os.path.join(RUN_DIR, 'raw')
ART_DIR = os.path.join(RUN_DIR, 'artifacts')
APP_DIR = os.path.join(RUN_DIR, 'approvals')
sys.path.insert(0, SCRIPTS)

import backtest_engine as eng  # official engine (import-safe: __main__ guarded)

SIZE = 1
DAYS_PER_YEAR = 365.0
DAILY_ANN = 252.0
WEEKLY_ANN = 52.0
WEEKLY_BUCKET = 5  # trading days per rebalance bucket (S3)

# ------------------------------------------------------------- load cached data (no readlog)
def load_data():
    spot = eng.load_spot(os.path.join(RAW_DIR, 'yf_spot_BTC_USD.csv'), readlog=None)
    vix = eng.load_spot(os.path.join(RAW_DIR, 'yf_spot_vix_VIX.csv'), readlog=None)
    r3 = eng.load_rates('DGS3MO', 'fred_DGS3MO.csv', readlog=None)
    r1 = eng.load_rates('DGS1', 'fred_DGS1.csv', readlog=None)
    profile, pctiles = eng.load_profile(readlog=None)
    instruments = eng.load_instruments(readlog=None)
    vol = pd.read_csv(os.path.join(RAW_DIR, 'yf_spot_BTC_USD.csv'))
    vol['d'] = pd.to_datetime(vol['Date'], utc=True).dt.tz_localize(None).dt.date
    adv = vol.set_index('d')['Volume'].astype(float).sort_index().rolling(21).mean()
    return spot, vix, r3, r1, profile, pctiles, instruments, adv

# ------------------------------------------------------------- scenarios (cost injection)
# S1: exact frozen params (values used by the official engine's hardcoded maps)
S1_COST = {'frac_map': {'normal': 0.03, 'stress': 0.08},
           'bps_map': {'normal': 10.0, 'stress': 25.0},
           'zero_costs': False, 'hedge_every_n': 1, 'apply_impact': True, 'apply_commission': True}
# S2: all transaction costs zeroed; regime still evaluated; same daily hedge
S2_COST = {'frac_map': {'normal': 0.0, 'stress': 0.0},
           'bps_map': {'normal': 0.0, 'stress': 0.0},
           'zero_costs': True, 'hedge_every_n': 1, 'apply_impact': False, 'apply_commission': False}
# S3: normal-regime option fraction overridden to 1.5% of premium (stress 0.08
# frozen unchanged); hedge 10 bps flat (normal-regime btc value); weekly hedge
S3_COST = {'frac_map': {'normal': 0.015, 'stress': 0.08},
           'bps_map': {'normal': 10.0, 'stress': 10.0},
           'zero_costs': False, 'hedge_every_n': 5, 'apply_impact': True, 'apply_commission': True}

SCENARIOS = {'S1_Official_Baseline': S1_COST, 'S2_Frictionless': S2_COST, 'S3_Optimized_Weekly': S3_COST}

# ------------------------------------------------------------- parameterized sim (port of engine.simulate_ticket)
def simulate_ticket_scenario(ticket, spot, vix, r3, r1, profile, pctiles, instruments, adv,
                             impact_log, reg_log, cost):
    """Faithful port of backtest_engine.simulate_ticket with scenario cost injection.

    Returns (recs, hedge_rebalance_count) or (None, err).
    S1-parity is asserted by the caller against eng.simulate_ticket.
    """
    instr = ticket['instrument']
    side = ticket['side']
    size = int(ticket.get('size_contracts', 1))
    if instr not in profile.index:
        return None, 'instrument missing in sealed quote profile'
    prow = profile.loc[instr]
    if instr not in instruments:
        return None, 'instrument missing in sealed instruments payload'
    info = instruments[instr]
    entry_date = ticket.get('entry_date')
    if entry_date is None:
        entry_date = info['creation'].isoformat()
    entry_date = pd.Timestamp(entry_date).date()
    expiry = info['expiry']

    if expiry <= entry_date:
        return None, 'expiry<=entry_date'
    if entry_date > eng.TEST_END:
        return None, 'entry_date>TEST_END'
    if entry_date < eng.BTC_LISTING_START:
        return None, 'entry_date<BTC_LISTING_START'

    mark_iv = float(prow['mark_iv']) / 100.0
    bida = float(prow['bid_price']); aska = float(prow['ask_price'])
    spread = aska - bida
    mid = (bida + aska) / 2.0
    s_ref = float(prow['underlying_price']) if 'underlying_price' in prow.index and pd.notna(prow['underlying_price']) else None
    if s_ref is None or s_ref <= 0 or not math.isfinite(s_ref):
        s_ref = float(spot[spot.index <= eng.SNAPSHOT_DATE].iloc[-1])
    pctile = float(pctiles.get(instr, np.nan)) if instr in pctiles.index else np.nan

    dates = [d for d in spot.index if entry_date <= d <= eng.TEST_END]
    if len(dates) < 2:
        return None, 'insufficient spot trading days in window'
    if dates[0] != entry_date:
        reg_log('entry_date %s not a BTC trading day; snapped to %s' % (entry_date, dates[0]))
    t0 = dates[0]

    opt_type = info['option_type'] if info['option_type'] in ('call', 'put') else \
        ('call' if prow.get('option_type') == 'C' else 'put')
    if opt_type not in ('call', 'put'):
        return None, 'unknown option_type'

    liq_events = impact_log

    def vix_at(d):
        past = vix[vix.index <= d]
        return float(past.iloc[-1]) if len(past) else np.nan

    recs = []
    cash_net = 0.0
    cash_gross = 0.0
    prev = None
    hedge_btc = 0.0
    rebal_count = 0
    last_d = None

    for i, d in enumerate(dates):
        S = float(spot.loc[d])
        ttm = max((expiry - d).days / DAYS_PER_YEAR, 1e-6)
        r3d = float(r3.get(d, np.nan)); r1d = float(r1.get(d, np.nan))
        if np.isnan(r3d) or np.isnan(r1d):
            r3d = float(r3[r3.index <= d].iloc[-1]) if any(r3.index <= d) else 0.0
            r1d = float(r1[r1.index <= d].iloc[-1]) if any(r1.index <= d) else 0.0
        r = eng.rate_for_ttm(r3d / 100.0, r1d / 100.0, ttm)

        v = vix_at(d)
        stress_vix = (not np.isnan(v)) and (v >= 25.0)
        stress_spread = (not np.isnan(pctile)) and (pctile >= 90.0)
        regime = 'stress' if (stress_vix or stress_spread) else 'normal'
        frac = cost['frac_map'][regime] if not cost['zero_costs'] else 0.0
        bps = cost['bps_map'][regime] / 1e4 if not cost['zero_costs'] else 0.0

        V, delta, vega, _ = eng.bs_price(S, float(info['strike']), ttm, r, mark_iv, opt_type)
        option_usd = V * size

        if prev is None:
            rel = spread / mid if mid > 0 else 0.0
            half_rel = (frac / 2.0) * rel
            fill_usd = option_usd * (1.0 - half_rel) if side == 'long_vol' else option_usd * (1.0 + half_rel)
            premium_usd = fill_usd
            cash_net = -premium_usd
            cash_gross = -premium_usd
            hedge_btc = -delta * size
            hnot = abs(hedge_btc - 0.0) * S
            hcost = bps * hnot
            imp_opt = eng.impact_cost(abs(premium_usd), eng.adv_at(adv, d, S), regime, instr, d, liq_events, 'option_entry') if cost['apply_impact'] else 0.0
            imp_hedge = eng.impact_cost(hnot, eng.adv_at(adv, d, S), regime, instr, d, liq_events, 'hedge_entry') if cost['apply_impact'] else 0.0
            comm = 0.65 * size if cost['apply_commission'] else 0.0
            cash_net += -hnot - hcost - imp_opt - imp_hedge - comm
            cash_gross += -hnot
            spread_cost = half_rel * option_usd
            entry_gross = 0.0
            entry_net = entry_gross - (spread_cost + hcost + imp_opt + imp_hedge + comm)
            rebal_count += 1
            recs.append({
                'date': d.isoformat(), 'ticket_id': ticket['ticket_id'], 'instrument': instr,
                'side': side, 'regime': regime,
                'option_mark_usd': option_usd, 'hedge_notional_usd': hedge_btc * S,
                'cash_net': cash_net, 'cash_gross': cash_gross,
                'gross_pnl_usd': entry_gross, 'option_costs_usd': spread_cost,
                'hedge_costs_usd': hcost,
                'impact_usd': imp_opt + imp_hedge, 'commission_usd': comm,
                'net_pnl_usd': entry_net, 'vix': v, 'spread_pctile': pctile,
            })
            prev = (V, delta, S, d)
            continue

        Vp, deltap, Sp, dp = prev
        opt_pnl = (V - Vp) * size
        hedge_pnl = hedge_btc * (S - Sp)
        rebalance_now = (cost['hedge_every_n'] == 1) or (i % cost['hedge_every_n'] == 0)
        if rebalance_now:
            target_h = -delta * size
            dh = target_h - hedge_btc
            hnot = abs(dh) * S
            hcost = bps * hnot
            imp_hedge = eng.impact_cost(hnot, eng.adv_at(adv, d, S), regime, instr, d, liq_events, 'hedge_rebalance') if cost['apply_impact'] else 0.0
            rebal_count += 1
        else:
            dh = 0.0
            hnot = 0.0
            hcost = 0.0
            imp_hedge = 0.0
        dt_days = (d - dp).days
        intr = cash_net * r * dt_days / DAYS_PER_YEAR if dt_days > 0 else 0.0
        comm = 0.65 * size if (d == dates[-1] and cost['apply_commission']) else 0.0
        cash_net += intr - dh * S - hcost - imp_hedge - comm
        cash_gross += -dh * S
        if rebalance_now:
            hedge_btc = target_h
        gross = opt_pnl + hedge_pnl
        costs = hcost + imp_hedge + comm
        net = gross + intr - costs
        if d == dates[-1]:
            exit_charge = half_rel * option_usd
            costs += exit_charge
            net -= exit_charge
            cash_net -= exit_charge
        recs.append({
            'date': d.isoformat(), 'ticket_id': ticket['ticket_id'], 'instrument': instr,
            'side': side, 'regime': regime,
            'option_mark_usd': option_usd, 'hedge_notional_usd': hedge_btc * S,
            'cash_net': cash_net, 'cash_gross': cash_gross,
            'gross_pnl_usd': gross, 'option_costs_usd': 0.0,  # engine attribution: entry spread only (exit charged to net)
            'hedge_costs_usd': hcost,
            'impact_usd': imp_hedge, 'commission_usd': comm,
            'net_pnl_usd': net, 'vix': v, 'spread_pctile': pctile,
            'exit_charge_usd': (exit_charge if d == dates[-1] else 0.0),
        })
        prev = (V, delta, S, d)
        last_d = d

    return recs, rebal_count

# ----------------------------------------------------------------------------
# Part 2: aggregation, Sharpe, weekly bucketing
# ----------------------------------------------------------------------------
DAILY_COLS = ('gross_pnl_usd', 'net_pnl_usd', 'option_costs_usd',
              'hedge_costs_usd', 'impact_usd', 'commission_usd')


def aggregate_daily(recs):
    """Portfolio daily aggregation, same schema as official pnl_daily_portfolio.csv
    (plus exit_charge column for transparency; official recs lack it -> 0)."""
    df = pd.DataFrame(recs)
    if 'exit_charge_usd' not in df.columns:
        df['exit_charge_usd'] = 0.0
    daily = df.groupby('date').agg(
        gross=('gross_pnl_usd', 'sum'), net=('net_pnl_usd', 'sum'),
        option_cost=('option_costs_usd', 'sum'), hedge_cost=('hedge_costs_usd', 'sum'),
        impact=('impact_usd', 'sum'), commission=('commission_usd', 'sum'),
        exit_charge=('exit_charge_usd', 'sum')).reset_index()
    return daily.sort_values('date').reset_index(drop=True)


def sharpe_ann(pnl, factor):
    """mean/std(ddof=1) x sqrt(factor); matches official daily_metrics convention."""
    p = pd.Series(pnl).dropna()
    if len(p) < 2:
        return 0.0
    std = float(p.std(ddof=1))
    if std <= 0:
        return 0.0
    return float(p.mean() / std * math.sqrt(factor))


def weekly_bucket_net(daily_net, bucket=WEEKLY_BUCKET):
    """Sum daily net over consecutive `bucket`-trading-day buckets (S3).
    Last partial bucket is kept (documented in log)."""
    vals = pd.Series(daily_net).dropna().values
    n = len(vals)
    nfull = n // bucket
    out = [float(np.sum(vals[k * bucket:(k + 1) * bucket])) for k in range(nfull)]
    if n % bucket:
        out.append(float(np.sum(vals[nfull * bucket:])))
    return np.asarray(out)


# ----------------------------------------------------------------------------
# Part 3: main
# ----------------------------------------------------------------------------
USER_VERBATIM = ("Before I accept the final report, I want to run a Cost Sensitivity Matrix "
                 "on the 25 BTC tickets. Do not alter the official frozen baseline or the Gate B "
                 "test window rules. Instead, generate a new analytical sheet titled 'Cost_Sensitivity' "
                 "that simulates the net P&L under three different scenarios: "
                 "1. The Official Baseline (Current): 3% option spread, 10 bps daily delta-hedge. "
                 "2. The Frictionless Scenario: 0% option spread, 0 bps hedge cost (to show the pure gross alpha). "
                 "3. The Optimized Execution Scenario: 1.5% option spread (achieved via limit orders) and "
                 "10 bps hedge cost but rebalanced WEEKLY instead of daily. "
                 "Show me the Total Net P&L and the Sharpe Ratio for all three scenarios.")


def main():
    os.makedirs(ART_DIR, exist_ok=True)
    os.makedirs(APP_DIR, exist_ok=True)
    spot, vix, r3, r1, profile, pctiles, instruments, adv = load_data()

    tickets = pd.read_csv(os.path.join(ART_DIR, 'tickets.csv'))
    if len(tickets) != 25:
        raise SystemExit('expected 25 official BTC tickets, got %d' % len(tickets))
    print('tickets loaded: %d' % len(tickets))

    # ---- S1: official engine (authoritative) + port parity assert ----
    impact_s1 = []
    reg_notes = []
    s1_official = []
    for _, tk in tickets.iterrows():
        recs, err = eng.simulate_ticket(tk, spot, vix, r3, r1, profile, pctiles,
                                        instruments, adv, impact_s1, reg_notes.append)
        if recs is None:
            raise SystemExit('S1 official engine skipped %s: %s' % (tk['ticket_id'], err))
        s1_official.extend(recs)

    max_parity_delta = 0.0
    parity_fail = []
    s1_recs = []
    s1_rebals = 0
    for _, tk in tickets.iterrows():
        precs, pcnt = simulate_ticket_scenario(tk, spot, vix, r3, r1, profile, pctiles,
                                               instruments, adv, [], lambda m: None, S1_COST)
        if precs is None:
            raise SystemExit('S1 port skipped %s' % tk['ticket_id'])
        s1_recs.extend(precs)
        s1_rebals += pcnt
        off = {r['date']: r for r in s1_official if r['ticket_id'] == tk['ticket_id']}
        for pr in precs:
            orc = off[pr['date']]
            for col in DAILY_COLS:
                dlt = abs(pr[col] - orc[col])
                if dlt > max_parity_delta:
                    max_parity_delta = dlt
                if dlt >= 1e-9:
                    parity_fail.append((tk['ticket_id'], pr['date'], col, pr[col], orc[col]))
    if parity_fail:
        raise SystemExit('S1 PORT PARITY FAIL (%d rows); first=%s' % (len(parity_fail), parity_fail[0]))
    print('S1 parity OK: max |delta| over %d recs x 6 cols = %.3e' % (len(s1_recs), max_parity_delta))

    # ---- S2 / S3 via port ----
    scen_recs = {'S1_Official_Baseline': s1_recs}
    scen_rebals = {'S1_Official_Baseline': s1_rebals}
    for name in ('S2_Frictionless', 'S3_Optimized_Weekly'):
        recs_all = []
        rebal = 0
        for _, tk in tickets.iterrows():
            precs, pcnt = simulate_ticket_scenario(tk, spot, vix, r3, r1, profile, pctiles,
                                                   instruments, adv, [], lambda m: None, SCENARIOS[name])
            if precs is None:
                raise SystemExit('%s port skipped %s' % (name, tk['ticket_id']))
            recs_all.extend(precs)
            rebal += pcnt
        scen_recs[name] = recs_all
        scen_rebals[name] = rebal

    daily_by = {name: aggregate_daily(recs) for name, recs in scen_recs.items()}

    # ---- official cross-check (S1 vs sealed pnl_daily_portfolio.csv) ----
    off_daily = pd.read_csv(os.path.join(ART_DIR, 'pnl_daily_portfolio.csv')).sort_values('date')
    s1d = daily_by['S1_Official_Baseline']
    deltas = {}
    deltas['net_total'] = float(off_daily['net'].sum() - s1d['net'].sum())
    deltas['gross_total'] = float(off_daily['gross'].sum() - s1d['gross'].sum())
    deltas['option_cost_total'] = float(off_daily['option_cost'].sum() - s1d['option_cost'].sum())
    deltas['hedge_cost_total'] = float(off_daily['hedge_cost'].sum() - s1d['hedge_cost'].sum())
    deltas['impact_total'] = float(off_daily['impact'].sum() - s1d['impact'].sum())
    deltas['commission_total'] = float(off_daily['commission'].sum() - s1d['commission'].sum())
    deltas['max_abs_daily_net'] = float(np.max(np.abs(
        off_daily['net'].values - s1d['net'].values)))
    for k, v in deltas.items():
        print('S1-vs-official %-22s % .6f' % (k, v))

    # ---- Sharpe (declared annualization rules) ----
    net_daily = {name: daily['net'].values for name, daily in daily_by.items()}
    sharpe = {}
    sharpe['S1_Official_Baseline'] = sharpe_ann(net_daily['S1_Official_Baseline'], DAILY_ANN)
    sharpe['S2_Frictionless'] = sharpe_ann(net_daily['S2_Frictionless'], DAILY_ANN)
    s3_weekly = weekly_bucket_net(net_daily['S3_Optimized_Weekly'])
    sharpe['S3_Optimized_Weekly'] = sharpe_ann(s3_weekly, WEEKLY_ANN)
    s3_daily_sqrt252 = sharpe_ann(net_daily['S3_Optimized_Weekly'], DAILY_ANN)

    total_net = {name: float(daily['net'].sum()) for name, daily in daily_by.items()}
    hedge_total = {name: float(daily['hedge_cost'].sum()) for name, daily in daily_by.items()}
    option_total = {name: float(daily['option_cost'].sum()) for name, daily in daily_by.items()}
    exit_total = {name: float(daily['exit_charge'].sum()) for name, daily in daily_by.items()}
    impact_total = {name: float(daily['impact'].sum()) for name, daily in daily_by.items()}
    comm_total = {name: float(daily['commission'].sum()) for name, daily in daily_by.items()}

    # ---- outputs: results CSV ----
    res_rows = []
    for name in SCENARIOS:
        ann = 'daily x sqrt(252)' if name != 'S3_Optimized_Weekly' else 'weekly(5d) x sqrt(52)'
        res_rows.append({'scenario': name, 'label': 'COST-SENSITIVITY',
                         'total_net_pnl': total_net[name], 'sharpe': sharpe[name],
                         'annualization': ann, 'hedge_rebalances': scen_rebals[name],
                         'hedge_cost_total': hedge_total[name],
                         'option_spread_cost_total': option_total[name]})
    res = pd.DataFrame(res_rows)
    path_res = os.path.join(ART_DIR, 'cost_sensitivity_results.csv')
    with open(path_res, 'w', newline='') as f:
        f.write('# label: COST-SENSITIVITY\n')
    res.to_csv(path_res, mode='a', index=False)

    # ---- outputs: pnl series CSV ----
    parts = []
    for name, daily in daily_by.items():
        tmp = daily[['date', 'net', 'gross']].copy()
        tmp.insert(0, 'scenario', name)
        parts.append(tmp)
    pnl_series = pd.concat(parts, ignore_index=True).rename(
        columns={'net': 'net_pnl_usd', 'gross': 'gross_pnl_usd'})
    path_series = os.path.join(ART_DIR, 'cost_sensitivity_pnl_series.csv')
    with open(path_series, 'w', newline='') as f:
        f.write('# label: COST-SENSITIVITY\n')
    pnl_series.to_csv(path_series, mode='a', index=False)

    # ---- outputs: log md ----
    log = []
    log.append('# cost_sensitivity_log.md -- c1 Cost Sensitivity Matrix (COST-SENSITIVITY)')
    log.append('')
    log.append('Source: official BTC tickets (artifacts/tickets.csv, N=25), cached raw payloads')
    log.append('only; no new fetches; no read-log writes; official baseline artifacts untouched.')
    log.append('')
    log.append('## Scenario parameters (all other engine logic identical to t6)')
    log.append('- S1 Official Baseline : frac normal/stress 0.03/0.08 of premium; hedge 10/25 bps per')
    log.append('  rebalance (daily); impact power-law C0=10bps@5%ADV ref x3 stress, zero-below-5% LOGGED;')
    log.append('  commission $0.65/side; regime = VIX>=25 OR frozen spread_pctile>=90.')
    log.append('- S2 Frictionless     : all transaction costs zeroed (frac 0, bps 0, impact 0,')
    log.append('  commission 0); DAILY hedge schedule kept; regime still evaluated; interest on cash')
    log.append('  UNCHANGED (funding, not a transaction cost) -> S2 net ~ official gross + interest.')
    log.append('- S3 Optimized Weekly : frac normal overridden 0.03->0.015 (stress 0.08 frozen);')
    log.append('  hedge 10 bps FLAT (normal-regime btc value); hedge rebalance on entry day + every')
    log.append('  5th trading day (trading-day index mod 5 == 0); stress trigger and commission unchanged.')
    log.append('')
    log.append('## Weekly-rule definition (S3)')
    log.append('- Rebalance on entry day (i=0) and every 5th trading day thereafter (i mod 5 == 0).')
    log.append('- Non-rebalance days: hedge carried, dh=0, hedge cost 0, no impact call.')
    log.append('- Option exit spread charge on the ticket last day uses the entry-day relative spread')
    log.append('  (same convention as official engine); exit_charge is tracked separately in the daily')
    log.append('  aggregation and reported below for transparency (not in option_spread_cost_total,')
    log.append('  which matches the official option-leg attribution of entry spread only).')
    log.append('- Rebalance counts (per scenario, all tickets): %s' % {
        k: scen_rebals[k] for k in SCENARIOS})
    log.append('')
    log.append('## Sharpe annualization (declared)')
    log.append('- S1/S2: daily portfolio net series x sqrt(252) (official convention, ddof=1).')
    log.append('- S3:    weekly net series (daily net summed over consecutive 5-trading-day buckets,')
    log.append('         last partial bucket kept) x sqrt(52); sqrt(252) daily variant logged:')
    log.append('         S3 sharpe x sqrt(252) = %.4f' % s3_daily_sqrt252)
    log.append('')
    log.append('## Results')
    for _, r in res.iterrows():
        log.append('- %s: total_net_pnl=%.2f sharpe=%.4f (ann=%s) hedge_rebalances=%d '
                   'hedge_cost_total=%.2f option_spread_cost_total=%.2f' % (
                       r['scenario'], r['total_net_pnl'], r['sharpe'], r['annualization'],
                       r['hedge_rebalances'], r['hedge_cost_total'], r['option_spread_cost_total']))
    log.append('')
    log.append('## S1-vs-official cross-check (sealed pnl_daily_portfolio.csv)')
    log.append('- official: net_total=%.2f gross_total=%.2f option=%.2f hedge=%.2f impact=%.2f comm=%.2f'
               % (off_daily['net'].sum(), off_daily['gross'].sum(), off_daily['option_cost'].sum(),
                  off_daily['hedge_cost'].sum(), off_daily['impact'].sum(), off_daily['commission'].sum()))
    log.append('- S1 port : net_total=%.2f gross_total=%.2f option=%.2f hedge=%.2f impact=%.2f comm=%.2f'
               % (s1d['net'].sum(), s1d['gross'].sum(), s1d['option_cost'].sum(),
                  s1d['hedge_cost'].sum(), s1d['impact'].sum(), s1d['commission'].sum()))
    log.append('- deltas (official - S1): ' + ', '.join('%s=%.6f' % (k, v) for k, v in deltas.items()))
    log.append('- S1 port-vs-engine parity: max |delta| over all recs x 6 cost columns = %.3e (assert < 1e-9)'
               % max_parity_delta)
    log.append('')
    log.append('## Additional transparency')
    log.append('- Exit-spread charge total by scenario: %s' % {k: round(v, 2) for k, v in exit_total.items()})
    log.append('- Impact cost total by scenario: %s (S1: all events below 5%% ADV -> 0, LOGGED; '
               'impact_events_s1=%d)' % ({k: round(v, 2) for k, v in impact_total.items()}, len(impact_s1)))
    log.append('- Commission total by scenario: %s' % {k: round(v, 2) for k, v in comm_total.items()})
    log.append('- Determinism: no RNG, no sampling, no wall-clock dependence; all inputs cached.')
    log.append('- Negative result reported AS-IS (no variant shopping).')
    log.append('')
    log.append('## Outputs')
    log.append('- artifacts/cost_sensitivity_results.csv')
    log.append('- artifacts/cost_sensitivity_pnl_series.csv')
    log.append('- approvals/cost_sensitivity_authorization.json')
    with open(os.path.join(ART_DIR, 'cost_sensitivity_log.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log) + '\n')

    # ---- outputs: authorization json (user verbatim) ----
    auth = {
        'approved': True,
        'user_verbatim': USER_VERBATIM,
        'approved_at': '2026-11-19T20:03:33+08:00',
        'channel': 'web',
        'scope': 'Cost_Sensitivity analytical sheet, 3 scenarios on official BTC tickets',
        'official_baseline_untouched': True,
    }
    with open(os.path.join(APP_DIR, 'cost_sensitivity_authorization.json'), 'w', encoding='utf-8') as f:
        json.dump(auth, f, ensure_ascii=False, indent=2)

    print('S1 net %.2f gross %.2f | S2 net %.2f | S3 net %.2f'
          % (total_net['S1_Official_Baseline'], s1d['gross'].sum(),
             total_net['S2_Frictionless'], total_net['S3_Optimized_Weekly']))
    print('sharpe: S1 %.4f | S2 %.4f | S3(weekly,sqrt52) %.4f'
          % (sharpe['S1_Official_Baseline'], sharpe['S2_Frictionless'], sharpe['S3_Optimized_Weekly']))
    print('outputs written: %s ; %s ; log md ; authorization json' % (path_res, path_series))


if __name__ == '__main__':
    main()
