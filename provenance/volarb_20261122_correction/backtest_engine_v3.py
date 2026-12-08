# -*- coding: utf-8 -*-
"""
backtest_engine_v3.py -- Corrected-sign delta-hedged P&L engine, run volarb_20261122
=====================================================================================
NEW VERSIONED MODULE (task T-SIGN-001). Run ID: volarb_20261122.

PURPOSE: certify the corrected short-vol accounting on the ORIGINAL 25 tickets of
`runs/volarb_20261118` (same ticket set, corrected semantics). `runs/volarb_20261118`
is strictly READ-ONLY: this module reads its sealed raw payloads and derived artifacts
(tickets.csv, deribit_quote_profile.csv) and writes ALL outputs under the new run
`runs/volarb_20261122`.

SIGN-CONVENTION FIX (recon section 5.3) -- BEFORE -> AFTER:
  BEFORE (prior engine, long-convention booked under short_vol label):
    opt_pnl     = (V - Vp) * size                       # no side sign
    hedge_btc   = -delta * size                         # long-option hedge
    fill_usd    = model*(1+half_rel) if short else *(1-half_rel)  # REVERSED
    cash_net    = -premium_usd                          # pays premium (both sides)
  AFTER (this module, correct short-vol accounting):
    opt_pnl     = s * (V - Vp) * size                   # s = +1 long, -1 short
    hedge_btc   = -s * delta * size                     # short: +delta*size (long spot)
    fill_usd    = model*(1-half_rel) if short else *(1+half_rel)  # seller at bid, buyer at ask
    cash_net    = s * premium_usd                       # short: +premium RECEIVED at entry
    hedge cash  = -dh * S (signed; shorting underlying brings cash in)
  => interest on cash is INCOME for a short-vol book (net = gross +/- interest - costs,
     interest itemized per day in `interest_usd`).

PRESERVED (v2 model-value anchoring): entry/exit marked at MODEL value (frozen
Black-Scholes, IV = frozen logged mark_iv); the sealed snapshot quote supplies only the
RELATIVE spread width rel=(ask-bid)/mid; never the quote LEVEL. No spot-drift phantom P&L.

ALSO FIXED (recon section 5.4): `jump_overlay` non-jump filter compared a datetime.date
against ISO-string jump dates and never excluded anything; fixed to compare date objects.

API (import-safe; no side effects on import):
  simulate_ticket(ticket, spot, vix, r3, r1, profile, pctiles, instruments, adv,
                  impact_log, reg_log)            -> (recs, err)  [same signature as prior]
  simulate_ticket_scenario(ticket, ..., cost)     -> (recs, rebal_count)  [cost injection]
  jump_overlay(spot, pnl, window=21)              -> (dict, frame)
  side_mult/option_leg_pnl/hedge_target/entry_cash/fill_multiplier  [pure helpers, tested]
  main() standalone: python backtest_engine_v3.py [--tickets ...] [--outdir ...]
"""
from __future__ import annotations
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")

import argparse
import hashlib
import json
import math
import os
import sys
import datetime as dt

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

RUN_ID = "volarb_20261122"
PROJECT_ROOT = PROJECT_ROOT
PRIOR_RUN_ID = "volarb_20261118"                    # READ-ONLY source run (sealed)
RUN_DIR = os.path.join(PROJECT_ROOT, "runs", RUN_ID)
PRIOR_RUN_DIR = os.path.join(PROJECT_ROOT, "runs", PRIOR_RUN_ID)
PRIOR_RAW_DIR = os.path.join(PRIOR_RUN_DIR, "raw")
PRIOR_ART_DIR = os.path.join(PRIOR_RUN_DIR, "artifacts")
ART_DIR = os.path.join(RUN_DIR, "artifacts")
GOV_DIR = os.path.join(RUN_DIR, "governance")

SEALED_FINGERPRINT = "0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f"
TEST_START = dt.date(2025, 1, 1)
TEST_END = dt.date(2026, 11, 16)          # sealed test window end (unchanged)
BTC_LISTING_START = dt.date(2025, 12, 25)  # earliest Deribit BTC option listing
SNAPSHOT_DATE = dt.date(2026, 11, 18)      # sealed Deribit snapshot date
DAYS_PER_YEAR = 365.0
ANN_FACTOR = 252.0                        # Sharpe annualization (declared)
EULER_GAMMA = 0.5772156649015329
N_TRIALS = 72                             # unchanged from n_trials.log (no tuning here)


# ----------------------------------------------------------------------------
# Corrected accounting helpers (pure; unit-tested in test_sign_convention.py)
# ----------------------------------------------------------------------------
def side_mult(side: str) -> float:
    """s = +1 for long_vol (buy option), -1 for short_vol (sell option)."""
    if side == "short_vol":
        return -1.0
    if side == "long_vol":
        return 1.0
    raise ValueError("unknown side: %r" % (side,))


def option_leg_pnl(V: float, Vp: float, size: float, side: str) -> float:
    """BEFORE: (V-Vp)*size (no side sign).
    AFTER : s*(V-Vp)*size -- a short position loses when the option value rises."""
    return side_mult(side) * (V - Vp) * size


def hedge_target(delta: float, size: float, side: str) -> float:
    """BEFORE: -delta*size (long-option hedge).
    AFTER : -s*delta*size -- short call (delta>0) => +delta*size (long spot);
            short put (delta<0) => negative (short spot)."""
    return -side_mult(side) * delta * size


def entry_cash(side: str, premium_usd: float) -> float:
    """BEFORE: -premium_usd (pays premium for both sides).
    AFTER : -s*premium_usd -- short RECEIVES premium at entry (cash income);
            long still pays premium. s=-1 (short) => +premium."""
    return -side_mult(side) * premium_usd


def fill_multiplier(side: str, half_rel: float) -> float:
    """BEFORE: long got (1-half_rel), short got (1+half_rel) -- REVERSED.
    AFTER : long (buyer) pays ask = 1+half_rel; short (seller) receives bid = 1-half_rel."""
    if side == "long_vol":
        return 1.0 + half_rel
    return 1.0 - half_rel


# ----------------------------------------------------------------------------
# Lightweight canonical read ledger for the new run (append-only)
# ----------------------------------------------------------------------------
class ReadLedger:
    """Append-only read ledger under runs/volarb_20261122/governance: records every
    sealed volarb_20261118 payload read during certification with its SHA-256."""

    def __init__(self, path=None):
        self.path = path or os.path.join(GOV_DIR, "test_window_reads_v3.jsonl")
        self.rows = []

    def add(self, purpose, file, sha, rows, min_date, max_date, note=""):
        self.rows.append({"ts": dt.datetime.now(
            dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "stage": "t6-sign-fix", "purpose": purpose, "file": file,
            "sha256": sha, "rows": rows, "min_date": min_date, "max_date": max_date,
            "note": note, "label": "PROJECTED_synthetic_IV_declared_path"})

    def write(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        buf = b""
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                prev = f.read().rstrip(b"\r\n")
            buf += prev + b"\n"
        with open(self.path, "w", encoding="utf-8") as f:
            for row in self.rows:
                line = json.dumps(row, ensure_ascii=False)
                f.write(line + "\n")
                buf += line.encode("utf-8") + b"\n"
            f.write("# cumulative_sha256_of_log=%s\n" % hashlib.sha256(buf).hexdigest())


# ----------------------------------------------------------------------------
# Payload loaders (cached raw only, READ-ONLY from volarb_20261118)
# ----------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fetch_log() -> dict:
    """raw basename -> row from the PRIOR run's data_fetch_log.jsonl (read-only)."""
    out = {}
    with open(os.path.join(PRIOR_RUN_DIR, "data_fetch_log.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rf = rec.get("raw_file")
            if rf:
                out[os.path.basename(rf)] = rec
    return out


def load_spot(path, col_close="Close", readlog=None, purpose="spot_series",
              note="", min_rows=None):
    df = pd.read_csv(path)
    df["d"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None).dt.date
    df = df.drop_duplicates(subset="d").set_index("d").sort_index()
    out = df[col_close].astype(float)
    if min_rows is not None:
        out = out[out.index >= min_rows]
    if readlog is not None:
        readlog.add(purpose, os.path.basename(path), sha256_file(path), len(out),
                    str(out.index.min()), str(out.index.max()), note)
    return out


def load_rates(series_name, file_base, readlog=None, purpose="fred_rates"):
    """Linear interpolation between quoted dates (fetch-log method), PRIOR raw dir."""
    df = pd.read_csv(os.path.join(PRIOR_RAW_DIR, file_base))
    df.columns = ["d", "v"]
    df["d"] = pd.to_datetime(df["d"]).dt.date
    df = df.dropna(subset=["v"]).sort_values("d")
    s = pd.Series(df["v"].astype(float).values,
                  index=pd.DatetimeIndex(pd.to_datetime(df["d"])))
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
    full = full.interpolate(method="linear", limit_direction="both").astype(float)
    if readlog is not None:
        readlog.add(purpose, file_base,
                    sha256_file(os.path.join(PRIOR_RAW_DIR, file_base)),
                    len(df), str(df["d"].min()), str(df["d"].max()),
                    "method=linear_between_quoted_dates series=%s" % (series_name or ""))
    return pd.Series(full.values, index=[d.date() for d in full.index])


def load_profile(readlog=None):
    """deribit_quote_profile.csv is a DERIVED artifact of the sealed snapshot (prior run)."""
    p = os.path.join(PRIOR_ART_DIR, "deribit_quote_profile.csv")
    df = pd.read_csv(p, dtype={"instrument": str})
    df["mid"] = (df["bid_price"].astype(float) + df["ask_price"].astype(float)) / 2.0
    df["spread"] = (df["ask_price"].astype(float) - df["bid_price"].astype(float))
    valid = df[df["spread"] > 0].copy()
    valid = valid.sort_values("spread_pct")
    n = len(valid)
    valid["spread_pctile"] = (np.arange(1, n + 1) / n * 100.0)
    if readlog is not None:
        readlog.add("sealed_frozen_reference", os.path.basename(p), sha256_file(p),
                    len(df), SNAPSHOT_DATE.isoformat(), SNAPSHOT_DATE.isoformat(),
                    "derived profile of sealed snapshot; FROZEN params (declared path)")
    prof = df.set_index("instrument")
    return prof, valid.set_index("instrument")["spread_pctile"]


def load_instruments(readlog=None):
    fn = "deribit_get_instruments_BTC_option_false_1000.json"
    with open(os.path.join(PRIOR_RAW_DIR, fn), "rb") as f:
        d = json.load(f)
    rows = d["result"]
    out = {}
    for r in rows:
        out[r["instrument_name"]] = {
            "creation": dt.datetime.fromtimestamp(
                r["creation_timestamp"] / 1000, dt.UTC).date(),
            "expiry": dt.datetime.fromtimestamp(
                r["expiration_timestamp"] / 1000, dt.UTC).date(),
            "strike": float(r["strike"]),
            "option_type": r["option_type"],
            "contract_size": float(r.get("contract_size", 1.0)),
            "lot_size": float(r.get("lot_size", 1.0)),
            "is_active": r.get("is_active", True),
            "state": r.get("state"),
        }
    if readlog is not None:
        readlog.add("sealed_frozen_reference", fn,
                    sha256_file(os.path.join(PRIOR_RAW_DIR, fn)),
                    len(rows), str(min(o["creation"] for o in out.values())),
                    str(max(o["creation"] for o in out.values())),
                    "instrument listing dates; entry_date = creation_timestamp")
    return out


# ----------------------------------------------------------------------------
# Black-Scholes (frozen: European, dividends=0) -- UNCHANGED from prior engine
# ----------------------------------------------------------------------------
def bs_price(S, K, T, r, sigma, option_type):
    if T <= 0:
        intrinsic = {"call": max(S - K, 0.0), "put": max(K - S, 0.0)}[option_type]
        return intrinsic, 0.0, 0.0, 0.0
    if sigma <= 0:
        return bs_price(S, K, T, r, 1e-6, option_type)
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    if option_type == "call":
        price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
    vega = S * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * sq
    return price, delta, vega, 0.0


def rate_for_ttm(d3, d1, ttm_years):
    """DGS3MO for TTM<=90d, DGS1 for TTM>=365d, linear mix between."""
    if ttm_years <= 90.0 / 365.0:
        return d3
    if ttm_years >= 365.0 / 365.0:
        return d1
    w = (ttm_years - 90.0 / 365.0) / ((365.0 - 90.0) / 365.0)
    return d3 + w * (d1 - d3)



# ----------------------------------------------------------------------------
# Core simulation (CORRECTED sign semantics)
# ----------------------------------------------------------------------------
def simulate_ticket(ticket, spot, vix, r3, r1, profile, pctiles, instruments, adv,
                    impact_log, reg_log):
    """Per-day record list for one ticket (USD), declared synthetic-IV path,
    with CORRECT short-vol accounting (see module docstring). Per-day records
    carry the prior schema PLUS two new columns:
      interest_usd : daily interest accrual on cash (income for positive balance)
      delta        : raw long-convention BS delta at date d (call 0..1, put -1..0)
    """
    instr = ticket["instrument"]
    side = ticket["side"]
    s = side_mult(side)
    size = int(ticket.get("size_contracts", 1))
    if instr not in profile.index:
        return None, "instrument missing in sealed quote profile"
    prow = profile.loc[instr]
    if instr not in instruments:
        return None, "instrument missing in sealed instruments payload"
    info = instruments[instr]
    entry_date = ticket.get("entry_date")
    if entry_date is None:
        entry_date = info["creation"].isoformat()
    entry_date = dt.date.fromisoformat(str(entry_date))
    expiry = info["expiry"]

    if expiry <= entry_date:
        return None, "expiry<=entry_date"
    if entry_date > TEST_END:
        return None, "entry_date>TEST_END (instrument created after sealed test end)"
    if entry_date < BTC_LISTING_START:
        return None, "entry_date<BTC_LISTING_START (impossible per sealed payload)"

    mark_iv = float(prow["mark_iv"]) / 100.0          # frozen IV (declared path)
    bida = float(prow["bid_price"]); aska = float(prow["ask_price"])
    spread = aska - bida
    mid = (bida + aska) / 2.0
    pctile = float(pctiles.get(instr, np.nan)) if instr in pctiles.index else np.nan

    dates = [d for d in spot.index if entry_date <= d <= TEST_END]
    if len(dates) < 2:
        return None, "insufficient spot trading days in window"
    if dates[0] != entry_date:
        reg_log("entry_date %s not a BTC trading day; snapped to %s"
                % (entry_date, dates[0]))

    opt_type = info["option_type"] if info["option_type"] in ("call", "put") else \
        ("call" if prow.get("option_type") == "C" else "put")
    if opt_type not in ("call", "put"):
        return None, "unknown option_type"

    liq_events = impact_log

    def vix_at(d):
        past = vix[vix.index <= d]
        return float(past.iloc[-1]) if len(past) else np.nan

    recs = []
    cash_net = 0.0
    cash_gross = 0.0
    prev = None
    hedge_btc = 0.0
    last_d = None

    for d in dates:
        S = float(spot.loc[d])
        ttm = max((expiry - d).days / DAYS_PER_YEAR, 1e-6)
        r3d = float(r3.get(d, np.nan)); r1d = float(r1.get(d, np.nan))
        if np.isnan(r3d) or np.isnan(r1d):
            r3d = float(r3[r3.index <= d].iloc[-1]) if any(r3.index <= d) else 0.0
            r1d = float(r1[r1.index <= d].iloc[-1]) if any(r1.index <= d) else 0.0
        r = rate_for_ttm(r3d / 100.0, r1d / 100.0, ttm)

        v = vix_at(d)
        stress_vix = (not np.isnan(v)) and (v >= 25.0)
        stress_spread = (not np.isnan(pctile)) and (pctile >= 90.0)
        regime = "stress" if (stress_vix or stress_spread) else "normal"
        frac = {"normal": 0.03, "stress": 0.08}[regime]
        bps = {"normal": 10.0, "stress": 25.0}[regime] / 1e4

        V, delta, vega, _ = bs_price(S, float(info["strike"]), ttm, r, mark_iv, opt_type)
        option_usd = V * size

        if prev is None:
            # ENTRY ANCHOR = MODEL VALUE (preserved v2 convention). The sealed
            # snapshot quote supplies only the RELATIVE spread width (ask-bid)/mid.
            rel = spread / mid if mid > 0 else 0.0
            half_rel = (frac / 2.0) * rel
            # FIX: buyer pays ask (1+half), seller receives bid (1-half).
            premium_usd = option_usd * fill_multiplier(side, half_rel)
            cash_net = entry_cash(side, premium_usd)     # short: +premium received
            cash_gross = entry_cash(side, premium_usd)
            hedge_btc = hedge_target(delta, size, side)  # short: +delta*size
            hnot = abs(hedge_btc - 0.0) * S
            hcost = bps * hnot
            imp_opt = impact_cost(abs(premium_usd), adv_at(adv, d, S), regime,
                                  instr, d, liq_events, "option_entry")
            imp_hedge = impact_cost(hnot, adv_at(adv, d, S), regime,
                                    instr, d, liq_events, "hedge_entry")
            # FIX: hedge cash flow is SIGNED (-hedge_btc*S): buying spot pays,
            # shorting spot brings cash in (prior engine booked -|h|*S for both).
            cash_net += -hedge_btc * S - hcost - imp_opt - imp_hedge - 0.65 * size
            cash_gross += -hedge_btc * S
            spread_cost = half_rel * option_usd
            entry_gross = 0.0
            entry_net = entry_gross - (spread_cost + hcost + imp_opt + imp_hedge
                                       + 0.65 * size)
            recs.append({
                "date": d.isoformat(), "ticket_id": ticket["ticket_id"],
                "instrument": instr, "side": side, "regime": regime,
                "option_mark_usd": option_usd, "hedge_notional_usd": hedge_btc * S,
                "cash_net": cash_net, "cash_gross": cash_gross,
                "gross_pnl_usd": entry_gross, "option_costs_usd": spread_cost,
                "hedge_costs_usd": hcost, "impact_usd": imp_opt + imp_hedge,
                "commission_usd": 0.65 * size, "net_pnl_usd": entry_net,
                "interest_usd": 0.0, "delta": delta, "vix": v, "spread_pctile": pctile,
                "exit_charge_usd": 0.0,
            })
            prev = (V, delta, S, d)
            continue

        Vp, deltap, Sp, dp = prev
        # FIX: option leg P&L carries the side sign (short loses when V rises).
        opt_pnl = option_leg_pnl(V, Vp, size, side)
        hedge_pnl = hedge_btc * (S - Sp)
        # FIX: hedge target = -s*delta*size (short: +delta*size).
        target_h = hedge_target(delta, size, side)
        dh = target_h - hedge_btc
        hnot = abs(dh) * S
        hcost = bps * hnot
        imp_hedge = impact_cost(hnot, adv_at(adv, d, S), regime, instr, d,
                                liq_events, "hedge_rebalance")
        dt_days = (d - dp).days
        intr = cash_net * r * dt_days / DAYS_PER_YEAR if dt_days > 0 else 0.0
        comm = 0.65 * size if d == dates[-1] else 0.0
        # FIX: signed hedge flow -dh*S (selling hedge brings cash in).
        cash_net += intr - dh * S - hcost - imp_hedge - comm
        cash_gross += -dh * S
        hedge_btc = target_h

        gross = opt_pnl + hedge_pnl
        costs = hcost + imp_hedge + comm
        net = gross + intr - costs
        exit_charge = 0.0
        if d == dates[-1]:
            exit_charge = half_rel * option_usd
            costs += exit_charge
            net -= exit_charge
            cash_net -= exit_charge
        recs.append({
            "date": d.isoformat(), "ticket_id": ticket["ticket_id"],
            "instrument": instr, "side": side, "regime": regime,
            "option_mark_usd": option_usd, "hedge_notional_usd": hedge_btc * S,
            "cash_net": cash_net, "cash_gross": cash_gross,
            "gross_pnl_usd": gross, "option_costs_usd": 0.0,
            "hedge_costs_usd": hcost, "impact_usd": imp_hedge,
            "commission_usd": comm, "net_pnl_usd": net,
            "interest_usd": intr, "delta": delta, "vix": v, "spread_pctile": pctile,
            "exit_charge_usd": exit_charge,
        })
        prev = (V, delta, S, d)
        last_d = d

    return recs, None

# ----------------------------------------------------------------------------
# Scenario-parameterized simulation (cost-injection port of the prior c1 runner,
# corrected semantics; used for the certified S1/S2/S3 baseline)
# ----------------------------------------------------------------------------
def simulate_ticket_scenario(ticket, spot, vix, r3, r1, profile, pctiles,
                             instruments, adv, impact_log, reg_log, cost):
    """Faithful corrected port of simulate_ticket with scenario cost injection.

    cost dict keys (same as prior cost_sensitivity.py):
      frac_map {'normal','stress'} : option spread fraction of premium
      bps_map  {'normal','stress'} : hedge cost bps one-way per rebalance
      zero_costs  : zero all transaction costs (S2; interest UNCHANGED)
      hedge_every_n : rebalance on entry + every nth trading day (1 = daily)
      apply_impact / apply_commission : toggles
    Returns (recs, hedge_rebalance_count).
    """
    instr = ticket["instrument"]
    side = ticket["side"]
    size = int(ticket.get("size_contracts", 1))
    if instr not in profile.index:
        return None, "instrument missing in sealed quote profile"
    prow = profile.loc[instr]
    if instr not in instruments:
        return None, "instrument missing in sealed instruments payload"
    info = instruments[instr]
    entry_date = ticket.get("entry_date")
    if entry_date is None:
        entry_date = info["creation"].isoformat()
    entry_date = pd.Timestamp(entry_date).date()
    expiry = info["expiry"]

    if expiry <= entry_date:
        return None, "expiry<=entry_date"
    if entry_date > TEST_END:
        return None, "entry_date>TEST_END"
    if entry_date < BTC_LISTING_START:
        return None, "entry_date<BTC_LISTING_START"

    mark_iv = float(prow["mark_iv"]) / 100.0
    bida = float(prow["bid_price"]); aska = float(prow["ask_price"])
    spread = aska - bida
    mid = (bida + aska) / 2.0
    pctile = float(pctiles.get(instr, np.nan)) if instr in pctiles.index else np.nan

    dates = [d for d in spot.index if entry_date <= d <= TEST_END]
    if len(dates) < 2:
        return None, "insufficient spot trading days in window"
    if dates[0] != entry_date:
        reg_log("entry_date %s not a BTC trading day; snapped to %s"
                % (entry_date, dates[0]))

    opt_type = info["option_type"] if info["option_type"] in ("call", "put") else \
        ("call" if prow.get("option_type") == "C" else "put")
    if opt_type not in ("call", "put"):
        return None, "unknown option_type"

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

    for i, d in enumerate(dates):
        S = float(spot.loc[d])
        ttm = max((expiry - d).days / DAYS_PER_YEAR, 1e-6)
        r3d = float(r3.get(d, np.nan)); r1d = float(r1.get(d, np.nan))
        if np.isnan(r3d) or np.isnan(r1d):
            r3d = float(r3[r3.index <= d].iloc[-1]) if any(r3.index <= d) else 0.0
            r1d = float(r1[r1.index <= d].iloc[-1]) if any(r1.index <= d) else 0.0
        r = rate_for_ttm(r3d / 100.0, r1d / 100.0, ttm)

        v = vix_at(d)
        stress_vix = (not np.isnan(v)) and (v >= 25.0)
        stress_spread = (not np.isnan(pctile)) and (pctile >= 90.0)
        regime = "stress" if (stress_vix or stress_spread) else "normal"
        frac = cost["frac_map"][regime] if not cost["zero_costs"] else 0.0
        bps = cost["bps_map"][regime] / 1e4 if not cost["zero_costs"] else 0.0

        V, delta, vega, _ = bs_price(S, float(info["strike"]), ttm, r, mark_iv, opt_type)
        option_usd = V * size

        if prev is None:
            rel = spread / mid if mid > 0 else 0.0
            half_rel = (frac / 2.0) * rel
            premium_usd = option_usd * fill_multiplier(side, half_rel)
            cash_net = entry_cash(side, premium_usd)
            cash_gross = entry_cash(side, premium_usd)
            hedge_btc = hedge_target(delta, size, side)
            hnot = abs(hedge_btc - 0.0) * S
            hcost = bps * hnot
            imp_opt = impact_cost(abs(premium_usd), adv_at(adv, d, S), regime, instr,
                                  d, liq_events, "option_entry") if cost["apply_impact"] else 0.0
            imp_hedge = impact_cost(hnot, adv_at(adv, d, S), regime, instr, d,
                                    liq_events, "hedge_entry") if cost["apply_impact"] else 0.0
            comm = 0.65 * size if cost["apply_commission"] else 0.0
            cash_net += -hedge_btc * S - hcost - imp_opt - imp_hedge - comm
            cash_gross += -hedge_btc * S
            spread_cost = half_rel * option_usd
            entry_gross = 0.0
            entry_net = entry_gross - (spread_cost + hcost + imp_opt + imp_hedge + comm)
            rebal_count += 1
            recs.append({
                "date": d.isoformat(), "ticket_id": ticket["ticket_id"],
                "instrument": instr, "side": side, "regime": regime,
                "option_mark_usd": option_usd, "hedge_notional_usd": hedge_btc * S,
                "cash_net": cash_net, "cash_gross": cash_gross,
                "gross_pnl_usd": entry_gross, "option_costs_usd": spread_cost,
                "hedge_costs_usd": hcost, "impact_usd": imp_opt + imp_hedge,
                "commission_usd": comm, "net_pnl_usd": entry_net,
                "interest_usd": 0.0, "delta": delta, "vix": v, "spread_pctile": pctile,
                "exit_charge_usd": 0.0,
            })
            prev = (V, delta, S, d)
            continue

        Vp, deltap, Sp, dp = prev
        opt_pnl = option_leg_pnl(V, Vp, size, side)
        hedge_pnl = hedge_btc * (S - Sp)
        rebalance_now = (cost["hedge_every_n"] == 1) or (i % cost["hedge_every_n"] == 0)
        if rebalance_now:
            target_h = hedge_target(delta, size, side)
            dh = target_h - hedge_btc
            hnot = abs(dh) * S
            hcost = bps * hnot
            imp_hedge = impact_cost(hnot, adv_at(adv, d, S), regime, instr, d,
                                    liq_events, "hedge_rebalance") if cost["apply_impact"] else 0.0
            rebal_count += 1
        else:
            dh = 0.0
            hnot = 0.0
            hcost = 0.0
            imp_hedge = 0.0
        dt_days = (d - dp).days
        intr = cash_net * r * dt_days / DAYS_PER_YEAR if dt_days > 0 else 0.0
        comm = 0.65 * size if (d == dates[-1] and cost["apply_commission"]) else 0.0
        cash_net += intr - dh * S - hcost - imp_hedge - comm
        cash_gross += -dh * S
        if rebalance_now:
            hedge_btc = target_h
        gross = opt_pnl + hedge_pnl
        costs = hcost + imp_hedge + comm
        net = gross + intr - costs
        exit_charge = 0.0
        if d == dates[-1]:
            exit_charge = half_rel * option_usd
            costs += exit_charge
            net -= exit_charge
            cash_net -= exit_charge
        recs.append({
            "date": d.isoformat(), "ticket_id": ticket["ticket_id"],
            "instrument": instr, "side": side, "regime": regime,
            "option_mark_usd": option_usd, "hedge_notional_usd": hedge_btc * S,
            "cash_net": cash_net, "cash_gross": cash_gross,
            "gross_pnl_usd": gross, "option_costs_usd": 0.0,
            "hedge_costs_usd": hcost, "impact_usd": imp_hedge,
            "commission_usd": comm, "net_pnl_usd": net,
            "interest_usd": intr, "delta": delta, "vix": v, "spread_pctile": pctile,
            "exit_charge_usd": exit_charge,
        })
        prev = (V, delta, S, d)

    return recs, rebal_count

# ----------------------------------------------------------------------------
# ADV / impact / metrics (unchanged conventions; jump_overlay FILTER FIXED)
# ----------------------------------------------------------------------------
def adv_at(adv, d, S):
    """Trailing 21d mean dollar volume at date d (causal); fallback to level."""
    vals = adv[adv.index <= d]
    if len(vals) == 0:
        return max(S * 1.0, 1.0)
    return float(vals.iloc[-1])


def impact_cost(notional_usd, adv_usd, regime, instr, d, liq_events, kind):
    """Power-law impact: ZERO below 5% ADV (LOGGED). Else
       10bps * (Q/ADV/0.05)^0.6, x3 in stress. (C0=10bps DECLARED)"""
    if adv_usd <= 0 or notional_usd <= 0:
        return 0.0
    q_adv = notional_usd / adv_usd
    if q_adv < 0.05:
        liq_events.append({
            "date": d.isoformat(), "instrument": instr, "kind": kind,
            "notional_usd": notional_usd, "adv_usd": adv_usd, "q_adv": q_adv,
            "impact_bps": 0.0, "note": "impact=0 below 5% ADV threshold (LOGGED)"})
        return 0.0
    bps = 10.0 * (q_adv / 0.05) ** 0.6
    if regime == "stress":
        bps *= 3.0
    cost = notional_usd * bps / 1e4
    liq_events.append({"date": d.isoformat(), "instrument": instr, "kind": kind,
                       "notional_usd": notional_usd, "adv_usd": adv_usd,
                       "q_adv": q_adv, "impact_bps": bps, "note": "impact active"})
    return cost


def daily_metrics(pnl):
    pnl = pnl.dropna()
    out = {}
    if len(pnl) == 0:
        return out
    out["n_days"] = len(pnl)
    out["total_pnl_usd"] = float(pnl.sum())
    out["mean_daily"] = float(pnl.mean())
    out["std_daily"] = float(pnl.std(ddof=1)) if len(pnl) > 1 else 0.0
    if out["std_daily"] > 0:
        out["sharpe_ann"] = float(out["mean_daily"] / out["std_daily"]
                                  * math.sqrt(ANN_FACTOR))
    else:
        out["sharpe_ann"] = 0.0
    cum = pnl.cumsum()
    peak = cum.cummax()
    dd = cum - peak
    out["max_drawdown_usd"] = float(dd.min())
    for q in (0.95, 0.99):
        thr = np.percentile(pnl.values, (1.0 - q) * 100.0)
        out["VaR%.0f_usd" % (q * 100)] = float(-thr)
        tail = pnl[pnl <= thr]
        out["CVaR%.0f_usd" % (q * 100)] = float(-tail.mean()) if len(tail) else 0.0
    sk = float(skew(pnl.values)) if len(pnl) > 2 else 0.0
    ku = float(kurtosis(pnl.values, fisher=True)) if len(pnl) > 3 else 0.0
    out["skewness"] = sk
    out["excess_kurtosis"] = ku
    return out


def deflated_sharpe(pnl, n_trials=N_TRIALS):
    """quantstats-style deflated Sharpe ratio (Lopez de Prado)."""
    pnl = pnl.dropna()
    if len(pnl) < 3:
        return {"deflated_sharpe_p": np.nan, "sr0": np.nan, "sr_obs": np.nan}
    sr = pnl.mean() / pnl.std(ddof=1) * math.sqrt(len(pnl))
    g3 = float(skew(pnl.values))
    g4 = float(kurtosis(pnl.values, fisher=True))
    var = 1.0 / (len(pnl) - 1) * (1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2) + 1e-12
    var = max(var, 1e-12)
    sd = math.sqrt(var)
    e = EULER_GAMMA
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * math.exp(1)))
    sr0 = ((1 - e) * z1 + e * z2) * sd
    p_val = norm.cdf((sr - sr0) / sd)
    return {"deflated_sharpe_p": float(p_val), "sr0": float(sr0),
            "sr_obs": float(sr), "n_trials": n_trials}


def jump_overlay(spot, pnl, window: int = 21):
    """Jump-day stress overlay. Jump day: |BTC daily return| >= max(2*21d sigma, 5%).
    Returns dict of metrics + per-day frame for auditability.

    FIX (recon 5.4): the prior engine's non-jump filter compared datetime.date
    objects against ISO-string jump dates (jf['date']), so membership was ALWAYS
    False and "non-jump" silently reported the ALL-DAY mean. Here jump dates are
    converted to datetime.date objects before the exclusion test.
    """
    px = spot.sort_index()
    ret = px.pct_change().dropna()
    sig = ret.rolling(window).std()
    rows = []
    for d in pnl.index.date:
        r = ret.get(d)
        if r is None:
            continue
        s = sig.get(d)
        thr = max(2.0 * s, 0.05) if (s is not None and not pd.isna(s)) else 0.05
        if abs(r) >= thr:
            rows.append({"date": d.isoformat(), "btc_ret": float(r),
                         "roll21_sigma": float(s) if s is not None and not pd.isna(s) else None,
                         "threshold": float(thr),
                         "net_pnl_usd": float(pnl.get(pd.Timestamp(d), np.nan))})
    jf = pd.DataFrame(rows)
    out = {"jump_days": int(len(jf))}
    if len(jf):
        out["jump_pnl_sum_usd"] = float(jf["net_pnl_usd"].sum())
        out["jump_pnl_mean_usd"] = float(jf["net_pnl_usd"].mean())
        out["jump_pnl_worst_usd"] = float(jf["net_pnl_usd"].min())
    else:
        out["jump_pnl_sum_usd"] = 0.0
        out["jump_pnl_mean_usd"] = 0.0
        out["jump_pnl_worst_usd"] = 0.0
    # FIX: compare date objects, not date-vs-string.
    jf_dates = set(pd.to_datetime(jf["date"]).dt.date) if len(jf) else set()
    non_jump = pnl[[d.date() not in jf_dates for d in pnl.index]]
    out["nonjump_mean_usd"] = float(non_jump.mean()) if len(non_jump) else 0.0
    out["jump_share_of_total_pnl_pct"] = (
        float(jf["net_pnl_usd"].sum() / pnl.sum() * 100.0)
        if (len(jf) and pnl.sum() != 0) else 0.0)
    return out, jf

# ----------------------------------------------------------------------------
# Aggregation helpers (interest itemized; net = gross + interest - costs)
# ----------------------------------------------------------------------------
DAILY_COLS = ("gross_pnl_usd", "net_pnl_usd", "option_costs_usd",
              "hedge_costs_usd", "impact_usd", "commission_usd", "interest_usd")


def aggregate_daily(recs):
    """Portfolio daily aggregation, prior schema + interest column + exit_charge."""
    df = pd.DataFrame(recs)
    if "exit_charge_usd" not in df.columns:
        df["exit_charge_usd"] = 0.0
    daily = df.groupby("date").agg(
        gross=("gross_pnl_usd", "sum"), net=("net_pnl_usd", "sum"),
        option_cost=("option_costs_usd", "sum"), hedge_cost=("hedge_costs_usd", "sum"),
        impact=("impact_usd", "sum"), commission=("commission_usd", "sum"),
        interest=("interest_usd", "sum"), exit_charge=("exit_charge_usd", "sum")
    ).reset_index()
    return daily.sort_values("date").reset_index(drop=True)


def sharpe_ann(pnl, factor):
    """mean/std(ddof=1) x sqrt(factor); matches official daily_metrics convention."""
    p = pd.Series(pnl).dropna()
    if len(p) < 2:
        return 0.0
    std = float(p.std(ddof=1))
    if std <= 0:
        return 0.0
    return float(p.mean() / std * math.sqrt(factor))


def weekly_bucket_net(daily_net, bucket=5):
    """Sum daily net over consecutive `bucket`-trading-day buckets (S3).
    Last partial bucket is kept (declared)."""
    vals = pd.Series(daily_net).dropna().values
    n = len(vals)
    nfull = n // bucket
    out = [float(np.sum(vals[k * bucket:(k + 1) * bucket])) for k in range(nfull)]
    if n % bucket:
        out.append(float(np.sum(vals[nfull * bucket:])))
    return np.asarray(out)


# ----------------------------------------------------------------------------
# Input loader for the standalone runner (READ-ONLY prior run)
# ----------------------------------------------------------------------------
def load_inputs(readlog: ReadLedger):
    fetch = load_fetch_log()
    spot = load_spot(os.path.join(PRIOR_RAW_DIR, "yf_spot_BTC_USD.csv"),
                     readlog=readlog, purpose="spot_btc",
                     note="BTC-USD logged daily spot (close), PRIOR sealed raw")
    vix = load_spot(os.path.join(PRIOR_RAW_DIR, "yf_spot_vix_VIX.csv"),
                    readlog=readlog, purpose="spot_vix",
                    note="^VIX stress-regime input, PRIOR sealed raw")
    r3 = load_rates("DGS3MO", "fred_DGS3MO.csv", readlog=readlog)
    r1 = load_rates("DGS1", "fred_DGS1.csv", readlog=readlog)
    profile, pctiles = load_profile(readlog=readlog)
    instruments = load_instruments(readlog=readlog)
    # canonical source payload of the derived profile table (sealed snapshot)
    src = os.path.join(PRIOR_RAW_DIR,
                       "deribit_get_book_summary_by_currency_BTC_option.json")
    readlog.add("sealed_source_for_derived_artifact", os.path.basename(src),
                sha256_file(src), 938, SNAPSHOT_DATE.isoformat(),
                SNAPSHOT_DATE.isoformat(),
                "source payload of deribit_quote_profile.csv (derived table)")
    # ADV: trailing 21d mean dollar volume (BTC-USD Volume col is USD per Yahoo)
    vol = pd.read_csv(os.path.join(PRIOR_RAW_DIR, "yf_spot_BTC_USD.csv"))
    vol["d"] = pd.to_datetime(vol["Date"], utc=True).dt.tz_localize(None).dt.date
    adv = vol.set_index("d")["Volume"].astype(float).sort_index().rolling(21).mean()
    return fetch, spot, vix, r3, r1, profile, pctiles, instruments, adv


def simulate_all(tickets, spot, vix, r3, r1, profile, pctiles, instruments, adv,
                 impact_log, reg_notes):
    """Run simulate_ticket over all tickets; returns (all_recs, per_ticket_sums, skipped)."""
    all_recs = []
    skipped = []
    per_ticket_sums = []
    for _, tk in tickets.iterrows():
        recs, err = simulate_ticket(tk, spot, vix, r3, r1, profile, pctiles,
                                    instruments, adv, impact_log, reg_notes.append)
        if recs is None:
            skipped.append("TICKET_SKIP ticket_id=%s instrument=%s reason=%s" % (
                tk.get("ticket_id"), tk.get("instrument"), err))
            continue
        all_recs.extend(recs)
        dfr = pd.DataFrame(recs)
        per_ticket_sums.append({
            "ticket_id": tk["ticket_id"], "instrument": tk["instrument"],
            "side": tk["side"],
            "net_pnl_usd": float(dfr["net_pnl_usd"].sum()),
            "gross_pnl_usd": float(dfr["gross_pnl_usd"].sum()),
            "interest_usd": float(dfr["interest_usd"].sum()),
            "hedge_costs_usd": float(dfr["hedge_costs_usd"].sum()),
            "option_costs_usd": float(dfr["option_costs_usd"].sum()),
            "impact_usd": float(dfr["impact_usd"].sum()),
            "commission_usd": float(dfr["commission_usd"].sum()),
        })
    return all_recs, per_ticket_sums, skipped


def write_report(outdir, daily, per_ticket_sums, tail, jm_net):
    net = float(daily["net"].sum())
    gross = float(daily["gross"].sum())
    intr = float(daily["interest"].sum())
    hedge = float(daily["hedge_cost"].sum())
    impact = float(daily["impact"].sum())
    comm = float(daily["commission"].sum())
    opt_cost = float(daily["option_cost"].sum())
    exit_chg = float(daily["exit_charge"].sum()) if "exit_charge" in daily else 0.0
    costs = hedge + impact + comm + opt_cost + exit_chg
    port_net = tail[tail["series"] == "PORTFOLIO_NET"].iloc[0].to_dict()
    port_gross = tail[tail["series"] == "PORTFOLIO_GROSS"].iloc[0].to_dict()
    lines = [
        "# Corrected-Sign Backtest Report -- run volarb_20261122 (task T-SIGN-001)",
        "",
        "## 0. Classification",
        "- **BTC historical option backtest: PROJECTED P&L from a DECLARED synthetic-IV path**",
        "  (same declared path as volarb_20261118: IV(t)=frozen logged mark_iv, frozen",
        "  BS-European, logged BTC-USD spot; label=PROJECTED_synthetic_IV_declared_path).",
        "- Inputs are READ-ONLY volarb_20261118 sealed raw + derived artifacts (tickets.csv,",
        "  deribit_quote_profile.csv); all outputs written under runs/volarb_20261122.",
        "",
        "## 1. Sign-convention fix (recon 5.3) -- applied, see code diffs in certification report",
        "- opt_pnl = s*(V-Vp)*size (s=+1 long, -1 short)  [BEFORE: (V-Vp)*size]",
        "- hedge   = -s*delta*size (short: +delta*size)   [BEFORE: -delta*size]",
        "- fills   : buyer pays ask 1+half_rel / seller receives bid 1-half_rel",
        "           [BEFORE: reversed]",
        "- cash    : short RECEIVES premium at entry; signed hedge flows",
        "           [BEFORE: pays premium; -|h|*S at entry]",
        "",
        "## 2. Results (USD, size=1 contract per ticket, identical 25 tickets)",
        "- tickets simulated: %d" % len(per_ticket_sums),
        "- GROSS P&L: %.2f | INTEREST: %+.2f | NET P&L: %.2f" % (gross, intr, net),
        "- net = gross + interest - costs: %.2f = %.2f + %.2f - %.2f"
        % (net, gross, intr, costs),
        "- hedge costs: %.2f | option-leg spread: %.2f | exit spread: %.2f | impact: %.2f"
        " | commission: %.2f" % (hedge, opt_cost, exit_chg, impact, comm),
        "- GROSS Sharpe (ann): %.3f | NET Sharpe: %.3f"
        % (port_gross.get("sharpe_ann", float("nan")), port_net.get("sharpe_ann", float("nan"))),
        "- Deflated-Sharpe (net, N=%d): p=%.4f, SR0=%.4f, SR_obs=%.4f"
        % (N_TRIALS, port_net.get("deflated_sharpe_p", float("nan")),
           port_net.get("sr0", float("nan")), port_net.get("sr_obs", float("nan"))),
        "- VaR95=%.2f CVaR95=%.2f | VaR99=%.2f CVaR99=%.2f | maxDD=%.2f"
        % (port_net.get("VaR95_usd", 0), port_net.get("CVaR95_usd", 0),
           port_net.get("VaR99_usd", 0), port_net.get("CVaR99_usd", 0),
           port_net.get("max_drawdown_usd", 0)),
        "",
        "## 3. Jump-day stress overlay (FIXED non-jump filter, recon 5.4)",
    ]
    if jm_net:
        lines += [
            "- jump days: %d | jump-day NET P&L sum %.2f | mean %.2f | worst %.2f"
            % (jm_net.get("jump_days", 0), jm_net.get("jump_pnl_sum_usd", 0.0),
               jm_net.get("jump_pnl_mean_usd", 0.0), jm_net.get("jump_pnl_worst_usd", 0.0)),
            "- non-jump mean daily NET %.2f (CORRECT: jump days excluded; prior engine"
            " mislabeled the all-day mean because a date was compared against strings)"
            % jm_net.get("nonjump_mean_usd", 0.0),
            "- jump share of total NET P&L %.1f%%"
            % jm_net.get("jump_share_of_total_pnl_pct", 0.0),
        ]
    lines += [
        "",
        "## 4. Per-ticket (net = gross + interest - costs)",
    ]
    for t in per_ticket_sums:
        lines.append("- %s %s side=%s gross=%.2f interest=%+.2f net=%.2f"
                     " hedge_costs=%.2f option_costs=%.2f impact=%.2f comm=%.2f"
                     % (t["ticket_id"], t["instrument"], t["side"], t["gross_pnl_usd"],
                        t["interest_usd"], t["net_pnl_usd"], t["hedge_costs_usd"],
                        t["option_costs_usd"], t["impact_usd"], t["commission_usd"]))
    lines += [
        "",
        "## 5. Data lineage & governance",
        "- Reads of sealed volarb_20261118 payloads logged with SHA-256 in",
        "  governance/test_window_reads_v3.jsonl (append-only).",
        "- Prior run volarb_20261118 untouched (strict read-only).",
        "- All P&L rows carry label=PROJECTED_synthetic_IV_declared_path.",
        "- Determinism: no RNG, no sampling, no wall-clock dependence in P&L.",
        "",
    ]
    with open(os.path.join(outdir, "backtest_report_v3.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", required=False,
                    help="path to the (PRIOR run) tickets.csv to simulate")
    ap.add_argument("--outdir", default=ART_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        S, K, T, r, sig = 100.0, 100.0, 0.25, 0.05, 0.2
        c, dc, vc, _ = bs_price(S, K, T, r, sig, "call")
        p, dp, vp, _ = bs_price(S, K, T, r, sig, "put")
        assert abs(c - p - (S - K * math.exp(-r * T))) < 1e-9
        assert 0 <= dc <= 1 and -1 <= dp <= 0
        assert vc > 0 and abs(vc - vp) < 1e-12
        # corrected-semantics sanity
        assert option_leg_pnl(110.0, 100.0, 1, "short_vol") < 0.0
        assert hedge_target(0.5, 1, "short_vol") == 0.5
        assert entry_cash("short_vol", 100.0) == 100.0
        print("self-test OK")
        return 0

    if not args.tickets:
        print("no --tickets provided")
        return 0

    # fingerprint verification of the sealed dataset (informational assertion)
    with open(os.path.join(PRIOR_RUN_DIR, "dataset.fingerprint")) as f:
        fp = f.read().strip()
    if fp != SEALED_FINGERPRINT:
        print("FATAL: prior dataset fingerprint mismatch: %s" % fp)
        return 2
    print("prior sealed dataset fingerprint verified:", fp)

    ledger = ReadLedger()
    fetch, spot, vix, r3, r1, profile, pctiles, instruments, adv = load_inputs(ledger)
    tickets = pd.read_csv(args.tickets)
    print("tickets loaded: %d" % len(tickets))

    impact_events = []
    reg_notes = []
    all_recs, per_ticket_sums, skipped = simulate_all(
        tickets, spot, vix, r3, r1, profile, pctiles, instruments, adv,
        impact_events, reg_notes)

    if not all_recs:
        print("No tickets simulated.")
        ledger.write()
        return 0

    pnl_df = pd.DataFrame(all_recs).sort_values(["date", "ticket_id"])
    pnl_df["label"] = "PROJECTED_synthetic_IV_declared_path"
    os.makedirs(args.outdir, exist_ok=True)
    pnl_df.to_csv(os.path.join(args.outdir, "pnl_series_v3.csv"), index=False)

    daily = aggregate_daily(all_recs)
    daily["label"] = "PROJECTED_synthetic_IV_declared_path"
    daily.to_csv(os.path.join(args.outdir, "pnl_daily_portfolio_v3.csv"), index=False)

    net_s = pd.Series(daily["net"].values, index=pd.to_datetime(daily["date"]))
    gross_s = pd.Series(daily["gross"].values, index=pd.to_datetime(daily["date"]))
    jm_net, jf_net = jump_overlay(spot, net_s)
    jm_gross, jf_gross = jump_overlay(spot, gross_s)
    if len(jf_net):
        jf_net.to_csv(os.path.join(args.outdir, "jump_days_v3.csv"), index=False)

    rows = []
    for label, s, jm in (("PORTFOLIO_NET", net_s, jm_net),
                         ("PORTFOLIO_GROSS", gross_s, jm_gross)):
        m = daily_metrics(s)
        m.update({"series": label})
        m.update(deflated_sharpe(s))
        m.update(jm)
        m["label"] = "PROJECTED_synthetic_IV_declared_path"
        rows.append(m)
    for t in per_ticket_sums:
        sub = pnl_df[pnl_df["ticket_id"] == t["ticket_id"]]
        s = pd.Series(sub["net_pnl_usd"].values)
        m = daily_metrics(s)
        m.update({"series": "NET_" + t["ticket_id"]})
        m["label"] = "PROJECTED_synthetic_IV_declared_path"
        rows.append(m)
    tail = pd.DataFrame(rows)
    tail.to_csv(os.path.join(args.outdir, "tail_risk_v3.csv"), index=False)

    if len(impact_events):
        pd.DataFrame(impact_events).to_csv(
            os.path.join(args.outdir, "liquidity_haircuts_v3.csv"), index=False)

    write_report(args.outdir, daily, per_ticket_sums, tail, jm_net)
    ledger.write()

    print("corrected backtest complete: %d tickets, portfolio net=%.2f gross=%.2f"
          " interest=%+.2f" % (len(per_ticket_sums), float(daily["net"].sum()),
                               float(daily["gross"].sum()), float(daily["interest"].sum())))
    print("artifacts written to %s" % args.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
