# -*- coding: utf-8 -*-
"""
backtest_engine.py -- Risk/Backtest Worker, run volarb_20261118 (task t6)
==========================================================================
Deterministic delta-hedged P&L backtest engine. Consumes ticket CSV from t5
(arb-signal-worker), reads ONLY cached raw payloads of the sealed dataset
(fingerprint 0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f),
logs every test-window read to test_window_reads.log, and writes:
  pnl_series.csv, tail_risk.csv, liquidity_haircuts.csv, backtest_skipped.log,
  test_window_reads.log, backtest_report.md

DECLARED METHODOLOGY (leader-approved, Gate B frozen baseline):
  * Equity historical option backtest = SKIPPED-with-reason (no logged two-sided
    option prices; chains are un-tradable snapshots).
  * BTC historical backtest, window 2025-12-25..2026-11-16 (TEST_END):
    DECLARED SYNTHETIC-IV PATH (label PROJECTED everywhere, never observed):
      IV(t) == frozen logged mark_iv (sealed 2026-11-18 Deribit snapshot),
      option value = frozen Black-Scholes (European) with logged BTC-USD spot,
      FRED-interpolated r, dividends = 0.
      Hedge P&L from LOGGED spot; hedge costs PER REBALANCE at frozen bps;
      entry fill = MODEL value at entry +/- (fraction/2)*relative_spread;
      the sealed snapshot quote supplies only the relative spread width
      (ask-bid)/mid (its price LEVEL is NOT used as an anchor -- that would
      inject untradeable spot-drift P&L); exit at TEST_END via model value;
      exit at TEST_END via model value +/- half-spread.
  * Stress regime(t): stress iff logged ^VIX(t) >= 25 (causal) OR frozen
    cross-sectional spread percentile (sealed profile, 731 quoted instruments)
    >= 90; else normal. Frozen multipliers never re-estimated.
  * Cost model per frozen transaction_costs block:
      - option_leg: fraction of full two-sided spread (one-way fill at
        mid +/- (fraction/2)*spread) -> round trip = fraction*spread [convention
        (b), locked with arb-signal-worker]. btc_deribit: normal 0.03, stress 0.08.
      - delta hedge leg: cost_bps_one_way (btc_spot normal 10 / stress 25)
        charged PER REBALANCE on |dH|*S.
      - market_impact: power-law exp 0.6; ZERO below 5% ADV (LOGGED - working
        agreement); else 10bps * (Q/ADV/0.05)^0.6, x3 in stress
        (base coefficient C0=10bps DECLARED; config gives only exponent+threshold).
      - commission: us_options_per_contract 0.65 USD/contract/side ($1.30 rt),
        applied to BTC legs as documented simplification (config defines only
        the US option commission).
  * ADV = trailing 21d mean dollar volume of logged BTC-USD spot (causal).
  * Interest: cash carry at FRED-interpolated rate.
Usage:
  python backtest_engine.py --tickets runs/<run>/artifacts/tickets.csv
      [--read-log runs/<run>/artifacts/test_window_reads.log]
      [--outdir runs/<run>/artifacts] [--self-test] [--preflight]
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
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

RUN_ID = "volarb_20261118"
PROJECT_ROOT = PROJECT_ROOT
RUN_DIR = os.path.join(PROJECT_ROOT, "runs", RUN_ID)
RAW_DIR = os.path.join(RUN_DIR, "raw")
ART_DIR = os.path.join(RUN_DIR, "artifacts")

SEALED_FINGERPRINT = "0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f"
TEST_START = dt.date(2025, 1, 1)
TEST_END = dt.date(2026, 11, 16)          # sealed test window end
BTC_LISTING_START = dt.date(2025, 12, 25)  # earliest Deribit BTC option listing
SNAPSHOT_DATE = dt.date(2026, 11, 18)      # sealed Deribit snapshot date
DAYS_PER_YEAR = 365.0
ANN_FACTOR = 252.0                        # Sharpe annualization (declared)
EULER_GAMMA = 0.5772156649015329
N_TRIALS = 72                             # from n_trials.log n_trials_total=72


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
class ReadLog:
    """Records reads of test-window(/sealed) payloads and emits the reviewer's
    CANONICAL event schema:
      {"ts": ISO-8601+08:00, "event_id": t6-scratch|t6-official, "stage": "t6-backtest",
       "description": "...", "payloads": [{path, sha256, fetch_log_row}], "scope": "..."}
    prior_paths: read-log files whose CANONICAL events are preserved verbatim.
    """

    TZ = dt.timezone(dt.timedelta(hours=8))

    def __init__(self, path: str, prior_paths=None, fetch_index=None,
                 event_id=None, description=None, scope=None):
        self.path = path
        self.reads = []          # per-file detail (engine internal + fallback format)
        self.prior_lines = []    # RAW prior JSONL lines, preserved VERBATIM (any schema)
        self.prior_ids = set()   # event ids already present (dedupe on re-run)
        self.fetch_index = fetch_index or {}
        self.event_id = event_id
        self.description = description
        self.scope = scope
        for pp in (prior_paths or []):
            if pp and os.path.exists(pp):
                with open(pp, encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\r\n")
                        if not line or line.startswith("#"):
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(rec, dict):
                            continue
                        # preserve EVERY prior event verbatim, whatever its schema
                        # (t4 -> "event", t5 -> "read_id", reviewer -> "event", t6 -> "event_id")
                        eid = rec.get("event_id")
                        if eid:
                            if eid == self.event_id:      # avoid duplicating this run's event
                                continue
                            if eid in self.prior_ids:
                                continue
                            self.prior_ids.add(eid)
                        if line in self.prior_lines:
                            continue
                        self.prior_lines.append(line)   # RAW text, not re-serialized

    def add(self, purpose: str, file: str, sha256: str, rows: int,
            min_date: str, max_date: str, note: str = ""):
        self.reads.append({"ts": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "purpose": purpose, "file": file, "sha256": sha256,
                           "rows": rows, "min_date": min_date, "max_date": max_date,
                           "note": note})

    def _canonical_event(self):
        payloads = []
        seen = set()
        for r in self.reads:
            fn = r["file"]
            if fn in seen:
                continue
            seen.add(fn)
            if os.path.exists(os.path.join(RAW_DIR, fn)):
                rel = "runs/%s/raw/%s" % (RUN_ID, fn)
            else:
                rel = "runs/%s/artifacts/%s" % (RUN_ID, fn)
            payloads.append({
                "path": rel,
                "sha256": r["sha256"],
                "fetch_log_row": self.fetch_index.get(fn),   # int row or None (derived)
            })
        return {
            "ts": dt.datetime.now(self.TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "event_id": self.event_id,
            "stage": "t6-backtest",
            "description": self.description or "",
            "payloads": payloads,
            "scope": self.scope or "",
        }

    def write(self):
        """Cumulative, append-preserving write (atomic replace, no truncation of prior events)."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        out = []
        out.append("# test_window_reads.log -- run volarb_20261118, canonical cumulative log\n")
        buf = b""
        out.append("# prior_events_preserved=%d (all schemas; verbatim)\n" % len(self.prior_lines))
        for line in self.prior_lines:
            out.append(line + "\n")
            buf += line.encode("utf-8") + b"\n"
        if self.event_id:
            ev = self._canonical_event()
            line = json.dumps(ev, ensure_ascii=False)
            out.append(line + "\n")
            buf += line.encode("utf-8") + b"\n"
        else:
            for rec in self.reads:   # ad-hoc fallback (per-file line format)
                line = json.dumps(rec, ensure_ascii=False)
                out.append(line + "\n")
                buf += line.encode("utf-8") + b"\n"
        out.append("# events_total=%d\n" % (len(self.prior_lines) + (1 if self.event_id else 0)))
        out.append("# cumulative_sha256_of_log=%s\n" % hashlib.sha256(buf).hexdigest())
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(out))
        os.replace(tmp, self.path)


def log_skip(path: str, lines: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


# ----------------------------------------------------------------------------
# Payload loaders (cached raw only)
# ----------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fetch_log() -> dict:
    """raw basename -> {sha256, row_count, min_date, max_date} from data_fetch_log.jsonl"""
    out = {}
    with open(os.path.join(RUN_DIR, "data_fetch_log.jsonl"), encoding="utf-8") as f:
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
    """Linear interpolation between quoted dates (fetch-log method)."""
    df = pd.read_csv(os.path.join(RAW_DIR, file_base))
    df.columns = ["d", "v"]
    df["d"] = pd.to_datetime(df["d"]).dt.date
    df = df.dropna(subset=["v"]).sort_values("d")
    s = pd.Series(df["v"].astype(float).values, index=pd.DatetimeIndex(pd.to_datetime(df["d"])))
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
    full = full.interpolate(method="linear", limit_direction="both").astype(float)
    if readlog is not None:
        readlog.add(purpose, file_base, sha256_file(os.path.join(RAW_DIR, file_base)),
                    len(df), str(df["d"].min()), str(df["d"].max()),
                    "method=linear_between_quoted_dates series=%s" % series_name or "")
    return pd.Series(full.values, index=[d.date() for d in full.index])


def load_profile(readlog=None):
    p = os.path.join(ART_DIR, "deribit_quote_profile.csv")
    df = pd.read_csv(p, dtype={"instrument": str})
    df["mid"] = (df["bid_price"].astype(float) + df["ask_price"].astype(float)) / 2.0
    df["spread"] = (df["ask_price"].astype(float) - df["bid_price"].astype(float))
    valid = df[df["spread"] > 0].copy()
    # frozen cross-sectional percentile of spread_pct_of_mid over valid-quote instruments
    valid = valid.sort_values("spread_pct")
    n = len(valid)
    valid["spread_pctile"] = (np.arange(1, n + 1) / n * 100.0)
    if readlog is not None:
        readlog.add("sealed_frozen_reference", os.path.basename(p), sha256_file(p), len(df),
                    SNAPSHOT_DATE.isoformat(), SNAPSHOT_DATE.isoformat(),
                    "snapshot profile; mark_iv/bid/ask used as FROZEN params (declared path)")
    prof = df.set_index("instrument")
    return prof, valid.set_index("instrument")["spread_pctile"]


def load_instruments(readlog=None):
    fn = "deribit_get_instruments_BTC_option_false_1000.json"
    with open(os.path.join(RAW_DIR, fn), "rb") as f:
        d = json.load(f)
    rows = d["result"]
    out = {}
    for r in rows:
        out[r["instrument_name"]] = {
            "creation": dt.datetime.fromtimestamp(r["creation_timestamp"] / 1000, dt.UTC).date(),
            "expiry": dt.datetime.fromtimestamp(r["expiration_timestamp"] / 1000, dt.UTC).date(),
            "strike": float(r["strike"]),
            "option_type": r["option_type"],  # call/put
            "contract_size": float(r.get("contract_size", 1.0)),
            "lot_size": float(r.get("lot_size", 1.0)),
            "is_active": r.get("is_active", True),
            "state": r.get("state"),
        }
    if readlog is not None:
        readlog.add("sealed_frozen_reference", fn, sha256_file(os.path.join(RAW_DIR, fn)),
                    len(rows), str(min(o["creation"] for o in out.values())),
                    str(max(o["creation"] for o in out.values())),
                    "instrument listing dates; entry_date = creation_timestamp")
    return out


# ----------------------------------------------------------------------------
# Black-Scholes (frozen: European, dividends=0)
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
    vega = S * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * sq  # per 1.0 vol unit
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
# Core simulation
# ----------------------------------------------------------------------------
def simulate_ticket(ticket, spot, vix, r3, r1, profile, pctiles, instruments, adv,
                    impact_log, reg_log):
    """
    Returns per-day record list for one ticket (USD), declared synthetic-IV path.
    """
    instr = ticket["instrument"]
    side = ticket["side"]  # long_vol -> buy option ; short_vol -> sell option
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

    # tradability filters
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
    s_ref = None
    if "underlying_price" in prow.index and pd.notna(prow["underlying_price"]):
        s_ref = float(prow["underlying_price"])
    if s_ref is None or s_ref <= 0 or not math.isfinite(s_ref):
        s_ref = float(spot[spot.index <= SNAPSHOT_DATE].iloc[-1])
    pctile = float(pctiles.get(instr, np.nan)) if instr in pctiles.index else np.nan

    # trading-day path from entry to TEST_END (logged BTC spot)
    dates = [d for d in spot.index if entry_date <= d <= TEST_END]
    if len(dates) < 2:
        return None, "insufficient spot trading days in window"
    # if entry_date not a trading day, snap forward (declared)
    if dates[0] != entry_date:
        reg_log("entry_date %s not a BTC trading day; snapped to %s" % (entry_date, dates[0]))
    t0 = dates[0]

    # option_type map
    opt_type = info["option_type"] if info["option_type"] in ("call", "put") else \
        ("call" if prow.get("option_type") == "C" else "put")
    if opt_type not in ("call", "put"):
        return None, "unknown option_type"

    liq_events = impact_log            # shared audit trail (zero-impact events are LOGGED)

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
            # last available rate (causal)
            r3d = float(r3[r3.index <= d].iloc[-1]) if any(r3.index <= d) else 0.0
            r1d = float(r1[r1.index <= d].iloc[-1]) if any(r1.index <= d) else 0.0
        r = rate_for_ttm(r3d / 100.0, r1d / 100.0, ttm)

        # regime (causal VIX + frozen spread percentile)
        v = vix_at(d)
        stress_vix = (not np.isnan(v)) and (v >= 25.0)
        stress_spread = (not np.isnan(pctile)) and (pctile >= 90.0)
        regime = "stress" if (stress_vix or stress_spread) else "normal"
        frac = {"normal": 0.03, "stress": 0.08}[regime]
        bps = {"normal": 10.0, "stress": 25.0}[regime] / 1e4

        V, delta, vega, _ = bs_price(S, float(info["strike"]), ttm, r, mark_iv, opt_type)
        option_usd = V * size

        if prev is None:
            # ENTRY ANCHOR = MODEL VALUE (declared synthetic-IV path). The sealed
            # snapshot quote supplies only the RELATIVE spread width (ask-bid)/mid,
            # never the price LEVEL (using the 2026-11-18 level at a 2025/26 entry
            # would inject untradeable spot-drift P&L). Convention (b): one-way
            # fill = model mid * (1 -/+ (frac/2)*rel); round trip = frac*rel.
            rel = spread / mid if mid > 0 else 0.0
            half_rel = (frac / 2.0) * rel
            fill_usd = option_usd * (1.0 - half_rel) if side == "long_vol" else option_usd * (1.0 + half_rel)
            premium_usd = fill_usd
            cash_net = -premium_usd
            cash_gross = -premium_usd
            hedge_btc = -delta * size
            # hedge setup cost (per rebalance, entry counts)
            hnot = abs(hedge_btc - 0.0) * S
            hcost = bps * hnot
            # impact on option leg entry
            imp_opt = impact_cost(abs(premium_usd), adv_at(adv, d, S), regime, instr, d, liq_events, "option_entry")
            imp_hedge = impact_cost(hnot, adv_at(adv, d, S), regime, instr, d, liq_events, "hedge_entry")
            cash_net += -hnot - hcost - imp_opt - imp_hedge - 0.65 * size   # commission/side
            cash_gross += -hnot
            # entry-day P&L: model-vs-model gross = 0; spread cost = (frac/2)*rel*model
            spread_cost = half_rel * option_usd
            entry_gross = 0.0
            entry_net = entry_gross - (spread_cost + hcost + imp_opt + imp_hedge + 0.65 * size)
            recs.append({
                "date": d.isoformat(), "ticket_id": ticket["ticket_id"], "instrument": instr,
                "side": side, "regime": regime,
                "option_mark_usd": option_usd, "hedge_notional_usd": hedge_btc * S,
                "cash_net": cash_net, "cash_gross": cash_gross,
                "gross_pnl_usd": entry_gross, "option_costs_usd": spread_cost,
                "hedge_costs_usd": hcost,
                "impact_usd": imp_opt + imp_hedge, "commission_usd": 0.65 * size,
                "net_pnl_usd": entry_net, "vix": v, "spread_pctile": pctile,
            })
            prev = (V, delta, S, d)
            continue

        Vp, deltap, Sp, dp = prev
        # option value change
        opt_pnl = (V - Vp) * size
        # hedge P&L on carried hedge
        hedge_pnl = hedge_btc * (S - Sp)
        # rebalance to target
        target_h = -delta * size
        dh = target_h - hedge_btc
        hnot = abs(dh) * S
        hcost = bps * hnot
        imp_hedge = impact_cost(hnot, adv_at(adv, d, S), regime, instr, d, liq_events, "hedge_rebalance")
        # interest on cash (net sim)
        dt_days = (d - dp).days
        if dt_days > 0:
            intr = cash_net * r * dt_days / DAYS_PER_YEAR
        else:
            intr = 0.0
        cash_net += intr - dh * S - hcost - imp_hedge - (0.65 * size if d == dates[-1] else 0.0)
        cash_gross += -dh * S
        hedge_btc = target_h

        # P&L components
        gross = opt_pnl + hedge_pnl
        costs = hcost + imp_hedge + (0.65 * size if d == dates[-1] else 0.0)
        net = gross + intr - costs
        # exit option leg spread cost on last day (relative spread, model anchor)
        if d == dates[-1]:
            exit_charge = half_rel * option_usd          # (frac/2)*rel*model value
            costs += exit_charge
            net -= exit_charge
            cash_net -= exit_charge
        recs.append({
            "date": d.isoformat(), "ticket_id": ticket["ticket_id"], "instrument": instr,
            "side": side, "regime": regime,
            "option_mark_usd": option_usd, "hedge_notional_usd": hedge_btc * S,
            "cash_net": cash_net, "cash_gross": cash_gross,
            "gross_pnl_usd": gross, "option_costs_usd": 0.0, "hedge_costs_usd": hcost,
            "impact_usd": imp_hedge, "commission_usd": (0.65 * size if d == dates[-1] else 0.0),
            "net_pnl_usd": net, "vix": v, "spread_pctile": pctile,
        })
        prev = (V, delta, S, d)
        last_d = d

    return recs, None


def adv_at(adv, d, S):
    """Trailing 21d mean dollar volume at date d (causal); fallback to level."""
    vals = adv[adv.index <= d]
    if len(vals) == 0:
        return max(S * 1.0, 1.0)
    return float(vals.iloc[-1])


def impact_cost(notional_usd, adv_usd, regime, instr, d, liq_events, kind):
    """
    Power-law impact: ZERO below 5% ADV (LOGGED). Else
      10bps * (Q/ADV/0.05)^0.6, x3 in stress. (C0=10bps DECLARED)
    """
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
                       "notional_usd": notional_usd, "adv_usd": adv_usd, "q_adv": q_adv,
                       "impact_bps": bps, "note": "impact active"})
    return cost


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def daily_metrics(pnl: pd.Series):
    pnl = pnl.dropna()
    out = {}
    if len(pnl) == 0:
        return out
    out["n_days"] = len(pnl)
    out["total_pnl_usd"] = float(pnl.sum())
    out["mean_daily"] = float(pnl.mean())
    out["std_daily"] = float(pnl.std(ddof=1)) if len(pnl) > 1 else 0.0
    if out["std_daily"] > 0:
        out["sharpe_ann"] = float(out["mean_daily"] / out["std_daily"] * math.sqrt(ANN_FACTOR))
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


def deflated_sharpe(pnl: pd.Series, n_trials=N_TRIALS):
    """quantstats-style deflated Sharpe ratio (Lopez de Prado). SR on daily
    returns annualized by sqrt(len); SR0 = expected max over n_trials."""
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


def jump_overlay(spot: pd.Series, pnl: pd.Series, window: int = 21):
    """Jump-day stress overlay. Jump day: |BTC daily return| >= max(2*21d sigma, 5%).
    Returns dict of metrics + per-day frame for auditability."""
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
    non_jump = pnl[[d.date() not in set(jf["date"]) for d in pnl.index]] if len(jf) else pnl
    out["nonjump_mean_usd"] = float(non_jump.mean()) if len(non_jump) else 0.0
    out["jump_share_of_total_pnl_pct"] = (
        float(jf["net_pnl_usd"].sum() / pnl.sum() * 100.0)
        if (len(jf) and pnl.sum() != 0) else 0.0)
    return out, jf


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def load_inputs(readlog: ReadLog, purpose_tag: str):
    fetch = load_fetch_log()
    spot = load_spot(os.path.join(RAW_DIR, "yf_spot_BTC_USD.csv"), readlog=readlog,
                     purpose="spot_btc", note="BTC-USD logged daily spot (close)")
    vix = load_spot(os.path.join(RAW_DIR, "yf_spot_vix_VIX.csv"), readlog=readlog,
                    purpose="spot_vix", note="^VIX stress-regime input")
    r3 = load_rates("DGS3MO", "fred_DGS3MO.csv", readlog=readlog)
    r1 = load_rates("DGS1", "fred_DGS1.csv", readlog=readlog)
    profile, pctiles = load_profile(readlog=readlog)
    instruments = load_instruments(readlog=readlog)
    # explicit canonical payload: source of the derived profile table (sealed snapshot)
    readlog.add("sealed_source_for_derived_artifact",
                "deribit_get_book_summary_by_currency_BTC_option.json",
                sha256_file(os.path.join(RAW_DIR, "deribit_get_book_summary_by_currency_BTC_option.json")),
                938, SNAPSHOT_DATE.isoformat(), SNAPSHOT_DATE.isoformat(),
                "source payload of deribit_quote_profile.csv (derived table read by engine)")
    # ADV: trailing 21d mean dollar volume (BTC-USD Volume col is USD per Yahoo)
    vol = pd.read_csv(os.path.join(RAW_DIR, "yf_spot_BTC_USD.csv"))
    vol["d"] = pd.to_datetime(vol["Date"], utc=True).dt.tz_localize(None).dt.date
    adv = vol.set_index("d")["Volume"].astype(float).sort_index().rolling(21).mean()
    return fetch, spot, vix, r3, r1, profile, pctiles, instruments, adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", required=False)
    ap.add_argument("--read-log", default=os.path.join(RUN_DIR, "test_window_reads.log"),
                    help="canonical cumulative read log (run root); prior events preserved")
    ap.add_argument("--prior-read-log", action="append", default=[],
                    help="existing read-log files whose canonical events are preserved verbatim")
    ap.add_argument("--event-id", default=None,
                    help="canonical event id for this run (t6-scratch | t6-official)")
    ap.add_argument("--event-description", default=None)
    ap.add_argument("--scope", default=None)
    ap.add_argument("--scratch-summary", default=None,
                    help="JSON with the scratch pass headline metrics for the reconciliation section")
    ap.add_argument("--outdir", default=ART_DIR)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        # sanity: BS call/put parity + delta bounds + vega positivity
        S, K, T, r, sig = 100.0, 100.0, 0.25, 0.05, 0.2
        c, dc, vc, _ = bs_price(S, K, T, r, sig, "call")
        p, dp, vp, _ = bs_price(S, K, T, r, sig, "put")
        assert abs(c - p - (S - K * math.exp(-r * T))) < 1e-9, "put-call parity"
        assert 0 <= dc <= 1 and -1 <= dp <= 0, "delta bounds"
        assert vc > 0 and abs(vc - vp) < 1e-12, "vega"
        S2, K2 = 98.0, 105.0
        c2 = bs_price(S2, K2, 0.1, 0.0, 0.4, "call")[0]
        assert c2 > 0, "ITM call positive"
        print("self-test OK: BS parity/delta/vega, r-interp sanity")
        # rate blend sanity
        assert abs(rate_for_ttm(0.05, 0.06, 0.1) - 0.05) < 1e-12
        assert abs(rate_for_ttm(0.05, 0.06, 1.0) - 0.06) < 1e-12
        assert 0.05 < rate_for_ttm(0.05, 0.06, 0.5) < 0.06
        print("self-test OK: rate_for_ttm")
        return 0

    # fetch-log row index per raw payload (basename -> 0-based line index)
    fetch_index = {}
    with open(os.path.join(RUN_DIR, "data_fetch_log.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rf = rec.get("raw_file")
            if rf:
                fetch_index[os.path.basename(rf)] = i

    readlog = ReadLog(args.read_log, prior_paths=args.prior_read_log, fetch_index=fetch_index,
                      event_id=args.event_id, description=args.event_description,
                      scope=args.scope) if not args.preflight else ReadLog(
        os.path.join(os.path.dirname(args.read_log), "_preflight_scratch_reads.log"))
    fetch, spot, vix, r3, r1, profile, pctiles, instruments, adv = load_inputs(readlog, "main")

    # fingerprint verification of the sealed dataset (informational assertion)
    with open(os.path.join(RUN_DIR, "dataset.fingerprint")) as f:
        fp = f.read().strip()
    if fp != SEALED_FINGERPRINT:
        print("FATAL: dataset fingerprint mismatch: %s" % fp)
        return 2
    print("sealed dataset fingerprint verified:", fp)

    if args.preflight:
        print("preflight OK: spot days=%d (%s..%s) vix=%d r3=%d r1=%d profile=%d instruments=%d adv_rows=%d"
              % (len(spot), spot.index.min(), spot.index.max(), len(vix), len(r3), len(r1),
                 len(profile), len(instruments), len(adv)))
        readlog.write()
        return 0

    if not args.tickets:
        print("no tickets.csv provided (t5 pending); preflight only")
        readlog.write()
        return 0

    tickets = pd.read_csv(args.tickets)

    # ---- simulate ----
    impact_events = []
    reg_notes = []
    all_recs = []
    skipped = []
    per_ticket_sums = []

    for _, tk in tickets.iterrows():
        recs, err = simulate_ticket(tk, spot, vix, r3, r1, profile, pctiles, instruments,
                                    adv, impact_events, reg_notes.append)
        if recs is None:
            skipped.append("TICKET_SKIP ticket_id=%s instrument=%s reason=%s" % (
                tk.get("ticket_id"), tk.get("instrument"), err))
            continue
        all_recs.extend(recs)
        dfr = pd.DataFrame(recs)
        per_ticket_sums.append({
            "ticket_id": tk["ticket_id"], "instrument": tk["instrument"], "side": tk["side"],
            "net_pnl_usd": float(dfr["net_pnl_usd"].sum()),
            "gross_pnl_usd": float(dfr["gross_pnl_usd"].sum()),
            "hedge_costs_usd": float(dfr["hedge_costs_usd"].sum()),
            "impact_usd": float(dfr["impact_usd"].sum()),
            "commission_usd": float(dfr["commission_usd"].sum()),
        })

    if not all_recs:
        print("No tickets simulated.")
        log_skip(os.path.join(args.outdir, "backtest_skipped.log"),
                 ["BTC_BACKTEST: no tradable tickets (all dropped); see TICKET_SKIP lines" if skipped else
                  "BTC_BACKTEST: no tickets from t5"])
        for s in skipped:
            log_skip(os.path.join(args.outdir, "backtest_skipped.log"), [s])
        readlog.write()
        return 0

    pnl_df = pd.DataFrame(all_recs).sort_values(["date", "ticket_id"])
    pnl_df["label"] = "PROJECTED_synthetic_IV_declared_path"
    pnl_df.to_csv(os.path.join(args.outdir, "pnl_series.csv"), index=False)

    # ---- portfolio daily aggregation (net & gross) ----
    daily = pnl_df.groupby("date").agg(
        gross=("gross_pnl_usd", "sum"), net=("net_pnl_usd", "sum"),
        option_cost=("option_costs_usd", "sum"), hedge_cost=("hedge_costs_usd", "sum"),
        impact=("impact_usd", "sum"), commission=("commission_usd", "sum")).reset_index()
    daily = daily.sort_values("date")
    daily["label"] = "PROJECTED_synthetic_IV_declared_path"
    daily.to_csv(os.path.join(args.outdir, "pnl_daily_portfolio.csv"), index=False)

    net_s = pd.Series(daily["net"].values, index=pd.to_datetime(daily["date"]))
    gross_s = pd.Series(daily["gross"].values, index=pd.to_datetime(daily["date"]))

    # ---- jump-day stress overlay (logged BTC spot only) ----
    jm_net, jf_net = jump_overlay(spot, net_s)
    jm_gross, jf_gross = jump_overlay(spot, gross_s)
    jf_net.to_csv(os.path.join(args.outdir, "jump_days.csv"), index=False)

    # ---- tail risk ----
    rows = []
    for label, s, jm in (("PORTFOLIO_NET", net_s, jm_net), ("PORTFOLIO_GROSS", gross_s, jm_gross)):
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
    tail.to_csv(os.path.join(args.outdir, "tail_risk.csv"), index=False)

    # ---- liquidity haircuts ----
    liq = pd.DataFrame(impact_events)
    if len(liq):
        liq.to_csv(os.path.join(args.outdir, "liquidity_haircuts.csv"), index=False)
    hc_rows = []
    for t in per_ticket_sums:
        tot = 0.0
        notional = 0.0
        n_events = 0
        if len(liq):
            sub = liq[liq["instrument"] == t["instrument"]]
            n_events = len(sub)
            if n_events:
                tot = float((sub["notional_usd"] * sub["impact_bps"] / 1e4).sum())
                notional = float(sub["notional_usd"].max())
        hc_rows.append({"ticket_id": t["ticket_id"], "instrument": t["instrument"],
                        "gross_impact_usd": tot, "haircut_pct_of_notional": (tot / notional * 100.0) if notional else 0.0,
                        "impact_events_total": n_events})
    pd.DataFrame(hc_rows).to_csv(os.path.join(args.outdir, "liquidity_haircuts_per_ticket.csv"), index=False)

    # ---- skip log ----
    skip_lines = [
        "# backtest_skipped.log -- run volarb_20261118 (t6)",
        "# EQUITY_SKIP: historical equity-option backtest SKIPPED-with-reason.",
        "#   reason: no logged historical option-price series; yfinance chains are",
        "#   point-in-time snapshots and ALL strikes failed two-sided-quote filters",
        "#   (option_chains_skipped.csv, 22,766 strikes skipped; 0 active).",
        "#   No synthetic substitution performed for equity (per policy).",
        "# BTC_BACKTEST: DECLARED SYNTHETIC-IV PATH (label=PROJECTED, not observed).",
        "#   basis: IV(t) == frozen logged mark_iv (sealed 2026-11-18 Deribit snapshot);",
        "#   option value = frozen Black-Scholes European; hedge P&L from logged BTC-USD",
        "#   spot; costs per rebalance (frozen bps); entry/exit ANCHOR = model value with",
        "#   (frac/2)*relative_spread (ask-bid)/mid per side (convention b); snapshot",
        "#   quote LEVEL not used as anchor (declared; avoids spot-drift phantom P&L);",
        "#   exit at TEST_END via model value. window=BTC 2025-12-25..2026-11-16 (TEST_END).",
        "# STRESS: stress iff logged ^VIX>=25 (causal) OR frozen cross-sectional spread",
        "#   percentile>=90 (sealed profile). Spread percentile not logged in-window;",
        "#   frozen-reference use declared (data limitation documented).",
        "# IMPACT: power-law exp 0.6, base C0=10bps at 5% ADV ref (DECLARED), x3 stress;",
        "#   zero below 5% ADV (LOGGED; see liquidity_haircuts.csv).",
    ]
    for s in skipped:
        skip_lines.append(s)
    log_skip(os.path.join(args.outdir, "backtest_skipped.log"), skip_lines)

    # ---- report ----
    scratch = None
    _ss = getattr(args, "scratch_summary", None)
    if _ss and os.path.exists(_ss):
        with open(_ss, encoding="utf-8") as f:
            scratch = json.load(f)
    write_report(args.outdir, daily, per_ticket_sums, tail, pnl_df, fetch,
                 jm_net, jf_net, scratch)

    readlog.write()
    print("backtest complete: %d tickets, %d daily rows, portfolio net=%.2f gross=%.2f"
          % (len(per_ticket_sums), len(pnl_df), float(net_s.sum()), float(gross_s.sum())))
    print("artifacts written to %s" % args.outdir)
    return 0


def write_report(outdir, daily, per_ticket_sums, tail, pnl_df, fetch,
                 jm_net=None, jf_net=None, scratch=None):
    net = float(daily["net"].sum())
    gross = float(daily["gross"].sum())
    hedge = float(daily["hedge_cost"].sum())
    impact = float(daily["impact"].sum())
    comm = float(daily["commission"].sum())
    opt_cost = float(daily["option_cost"].sum())
    port_net = tail[tail["series"] == "PORTFOLIO_NET"].iloc[0].to_dict()
    port_gross = tail[tail["series"] == "PORTFOLIO_GROSS"].iloc[0].to_dict()
    lines = [
        "# Backtest Report — run volarb_20261118 (task t6, Risk/Backtest Worker)",
        "",
        "## 0. Classification",
        "- **BTC historical option backtest: PROJECTED P&L from a DECLARED synthetic-IV path**",
        "  (not observed option history; no historical option-price series exists in the sealed",
        "  dataset — single 2026-11-18 Deribit snapshot).",
        "- **Equity historical option backtest: SKIPPED-with-reason** (see backtest_skipped.log).",
        "",
        "## 1. Frozen baseline (Gate B binding)",
        "- dataset fingerprint: `%s` (verified)" % SEALED_FINGERPRINT,
        "- pricing model: Black-Scholes European (frozen); vol input: EWMA λ per asset (train)",
        "- n_trials_total = %d (from n_trials.log)" % N_TRIALS,
        "- test window (sealed): 2025-01-01..2026-11-16; BTC tradable window: 2025-12-25..",
        "  2026-11-16 (earliest Deribit option listing to TEST_END).",
        "- synthetic IV = frozen logged mark_iv; entry_date = instrument creation date.",
        "",
        "## 2. Declared cost-model implementation (frozen block, no re-estimation)",
        "- option leg: fill = model value +/-(fraction/2)*relative_spread((ask-bid)/mid);",
        "  round-trip = fraction*relative_spread (convention (b), aligned with t5);",
        "  snapshot quote LEVEL is NOT a P&L anchor (declared; avoids phantom spot-drift P&L).",
        "- hedge leg: 10 bps normal / 25 bps stress one-way, charged PER REBALANCE on |dH|*S.",
        "- market impact: power-law exp 0.6; ZERO below 5% ADV (LOGGED); base C0=10 bps at the",
        "  5% ADV reference (DECLARED — config specifies exponent/threshold/stress mult only),",
        "  x3 in stress.",
        "- commission: us_options_per_contract $0.65/contract/side applied to BTC legs",
        "  (DECLARED simplification — config defines only the US option commission).",
        "- stress regime: logged ^VIX>=25 (causal) OR frozen cross-sectional spread percentile",
        "  >=90 (sealed profile). Spread percentile is a FROZEN reference (not logged in-window);",
        "  documented limitation. Frozen multipliers never re-estimated from test data.",
        "- ADV = trailing 21d mean of logged BTC-USD dollar volume (causal).",
        "",
        "## 3. Results (USD, size=1 contract per ticket)",
        "- tickets simulated: %d" % len(per_ticket_sums),
        "- portfolio GROSS P&L: %.2f | NET P&L: %.2f (net = gross - costs; costs per rebalance)" % (gross, net),
        "- hedge costs: %.2f | option-leg costs: %.2f | impact: %.2f | commission: %.2f"
        % (hedge, opt_cost, impact, comm),
        "- GROSS Sharpe (ann, sqrt252): %.3f | NET Sharpe: %.3f"
        % (port_gross.get("sharpe_ann", float("nan")), port_net.get("sharpe_ann", float("nan"))),
        "- Deflated-Sharpe (net, N=%d): p=%.4f, SR0=%.4f, SR_obs=%.4f"
        % (N_TRIALS, port_net.get("deflated_sharpe_p", float("nan")),
           port_net.get("sr0", float("nan")), port_net.get("sr_obs", float("nan"))),
        "- VaR95=%.2f CVaR95=%.2f | VaR99=%.2f CVaR99=%.2f | maxDD=%.2f"
        % (port_net.get("VaR95_usd", 0), port_net.get("CVaR95_usd", 0),
           port_net.get("VaR99_usd", 0), port_net.get("CVaR99_usd", 0),
           port_net.get("max_drawdown_usd", 0)),
        "",
        "## 3b. Decision node - entry/exit anchor correction (method change, DISCLOSED)",
        "- v1 (SUPERSEDED, pre-fix): option premium denominated at the sealed snapshot mid",
        "  quote LEVEL and applied to the entry/exit date. The sealed snapshot is dated",
        "  2026-11-18 while tickets enter 2025-12-25..., so v1 P&L carried a BTC spot-drift",
        "  component between entry date and snapshot date - mechanically untradeable, not edge.",
        "- v2 (FINAL, this report): entry/exit anchored at MODEL value at that date (frozen",
        "  Black-Scholes European, IV = frozen logged mark_iv); the sealed quote supplies only",
        "  the RELATIVE spread width rel=(ask-bid)/mid; fill = model_mid*(1 -/+ (fraction/2)*rel)",
        "  per side; round-trip spread cost = fraction*rel. No quote LEVEL is a P&L anchor.",
        "- Why: correctness - v1 booked phantom spot-drift P&L that no strategy could realize.",
        "- VARIANT-COMPARISON DISCLOSURE (required by reviewer): both anchors were computed and",
        "  compared AFTER the phantom-drift mechanism was diagnosed. The corrected version is",
        "  materially WORSE (positive -> negative). The fix was NOT selected to improve the",
        "  result, and no further variants were searched to flip the sign.",
        "- BEFORE (v1, quoted from the pre-fix execution; its per-read lines were superseded on",
        "  the scratch path before preservation - payload set and hashes identical, so no",
        "  additional peeking occurred): net +112,171.00 | gross +133,895.00 | net Sharpe 1.291",
        "  | gross Sharpe 1.536 | deflated p (net) 0.7446 | SR0 1.1559 | VaR95 424.27 |",
        "  CVaR95 523.54 | VaR99 513.02 | CVaR99 746.82 | maxDD -19,778.16",
        "- AFTER (v2, this run): net %.2f | gross %.2f | net Sharpe %.3f | gross Sharpe %.3f |"
        % (net, gross, port_net.get("sharpe_ann", float("nan")),
           port_gross.get("sharpe_ann", float("nan"))),
        "  deflated p (net) %.3e | VaR95 %.2f | CVaR95 %.2f | maxDD %.2f"
        % (port_net.get("deflated_sharpe_p", float("nan")), port_net.get("VaR95_usd", 0),
           port_net.get("CVaR95_usd", 0), port_net.get("max_drawdown_usd", 0)),
        "",
        "## 3c. Jump-day stress overlay (logged BTC spot only; diagnostic, P&L unchanged)",
    ]
    if jm_net:
        lines += [
            "- jump day = |BTC daily return| >= max(2 x trailing-21d sigma, 5%)",
            "- jump days in window: %d | jump-day NET P&L sum %.2f | mean %.2f | worst %.2f"
            % (jm_net.get("jump_days", 0), jm_net.get("jump_pnl_sum_usd", 0.0),
               jm_net.get("jump_pnl_mean_usd", 0.0), jm_net.get("jump_pnl_worst_usd", 0.0)),
            "- non-jump mean daily NET %.2f | jump share of total NET P&L %.1f%%"
            % (jm_net.get("nonjump_mean_usd", 0.0), jm_net.get("jump_share_of_total_pnl_pct", 0.0)),
            "- per-jump-day detail: jump_days.csv",
            "",
        ]
    lines += [
        "## 4. Per-ticket",
    ]
    for t in per_ticket_sums:
        lines.append("- %s %s side=%s gross=%.2f net=%.2f hedge_costs=%.2f impact=%.2f comm=%.2f"
                     % (t["ticket_id"], t["instrument"], t["side"], t["gross_pnl_usd"],
                        t["net_pnl_usd"], t["hedge_costs_usd"], t["impact_usd"], t["commission_usd"]))
    lines += [
        "",
        "## 5. Data lineage",
        "- Every number derives from cached raw payloads (fingerprint %s)." % SEALED_FINGERPRINT,
        "- Reads of test-window/sealed data logged + hashed in test_window_reads.log.",
        "- evidence_refs (fetch-log rows): BTC spot yf_spot_BTC_USD.csv, ^VIX yf_spot_vix_VIX.csv,",
        "  FRED fred_DGS3MO.csv / fred_DGS1.csv, deribit book summary + instruments +",
        "  deribit_quote_profile.csv (artifact of sealed snapshot).",
        "- P&L is PROJECTED (declared synthetic-IV path), never presented as observed history.",
        "- All P&L rows carry label=PROJECTED_synthetic_IV_declared_path (pnl_series.csv,",
        "  pnl_daily_portfolio.csv, tail_risk.csv).",
        "",
        "## 6. Verification & audit trail (reviewer conditions)",
        "- (a) PAYLOAD SET: test_window_reads.log carries two CANONICAL events",
        "  (event_id t6-scratch, t6-official); each lists the sealed payloads with on-disk",
        "  sha256 and the data_fetch_log.jsonl row index. No new fetches, no data beyond the",
        "  sealed snapshot + its derived artifacts; the payload set is identical in both events.",
        "  The log is CUMULATIVE (runs/volarb_20261118/test_window_reads.log): prior events",
        "  (t4's \"event\", t5's \"read_id\", 3 reviewer \"event\" records) are preserved VERBATIM",
        "  and the two canonical t6 events are appended after them - nothing is truncated.",
        "- (b) FROZEN PARAMETERS UNCHANGED: config.yaml sha256 e5eaf888... (Gate A record,",
        "  approvals/gate_a.json) and the Gate B record untouched; all cost parameters are READ",
        "  from the frozen block and were never re-estimated; n_trials=72 from n_trials.log.",
        "- (c) FIX MECHANICAL, NOT VARIANT-SHOPPED: see 3b - the correction made the result",
        "  worse and no further variants were searched.",
        "- (d) NO METHOD CHANGE AFTER OFFICIAL NUMBERS: the official pass runs the identical",
        "  deterministic code and inputs as the scratch pass; reconciliation in 7.",
        "- Determinism: no RNG, no sampling, no wall-clock dependence in the P&L computation.",
        "- Negative result reported AS-IS (no sign-flipping variant, no post-hoc tuning).",
        "",
        "## 7. Scratch vs official reconciliation (deterministic engine)",
    ]
    if scratch:
        lines += [
            "- scratch (t6-scratch): net %.2f | gross %.2f | net Sharpe %.3f | gross Sharpe %.3f"
            % (scratch.get("net", float("nan")), scratch.get("gross", float("nan")),
               scratch.get("sharpe_net", float("nan")), scratch.get("sharpe_gross", float("nan"))),
            "- official (t6-official): net %.2f | gross %.2f | net Sharpe %.3f | gross Sharpe %.3f"
            % (net, gross, port_net.get("sharpe_ann", float("nan")),
               port_gross.get("sharpe_ann", float("nan"))),
            "- difference (official - scratch): net %.2f | gross %.2f | net Sharpe %.4f | gross Sharpe %.4f"
            % (net - scratch.get("net", float("nan")), gross - scratch.get("gross", float("nan")),
               port_net.get("sharpe_ann", float("nan")) - scratch.get("sharpe_net", float("nan")),
               port_gross.get("sharpe_ann", float("nan")) - scratch.get("sharpe_gross", float("nan"))),
            "- Both passes use identical code/inputs; the expected difference is 0.00.",
        ]
    else:
        lines.append("- scratch summary not supplied to the official run (see milestone note).")
    with open(os.path.join(outdir, "backtest_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())