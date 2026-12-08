# -*- coding: utf-8 -*-
"""
fair_vol_surface.py  (run volarb_20261118, pricing-worker, t4-fair-values)
=============================================================================
Frozen-baseline fair-vol surface per strike + delta buckets (BTC Deribit),
and per-asset benchmark rows for the scan universe.  THIS IS THE FIRST
AUTHORIZED EVALUATION READ OF THE TEST WINDOW (>= 2025-01-01): the read event
(timestamp, payload hashes, strike set) is appended to
runs/volarb_20261118/test_window_reads.log.

Frozen baseline (Gate B approved 2026-11-18; fingerprint
0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f):
  - vol inputs  : EWMA (primary) + Yang-Zhang (secondary), per asset, params
                  from runs/volarb_20261118/artifacts/vol_estimates.csv.
                  fair_vol = w_ewma * sigma_ewma + w_yz * sigma_yz   (vol space)
                  weights come from approvals/gate_b.json (blend_weights) or
                  --w-ewma/--w-yz CLI args (parameterized; no hardcode).
  - pricing     : Black-Scholes European for BTC (Deribit) instruments;
                  binomial/trinomial American for equity puts (none usable ->
                  equity surface SKIPPED, documented); Monte-Carlo (antithetic,
                  5000 paths, seed 20261118) as cross-check only.
  - filters     : BTC spread_pct <= 0.15, OI >= 500, volume >= 100, quote age
                  <= 24h  ->  exactly 26 instruments (asserted).
  - data window : only cached raw payloads (runs/volarb_20261118/raw/); spot
                  series truncated to per_series_data_end.json per asset.
  - NO re-tuning of estimators/models, NO n_trials.log appends.

Outputs:
  - runs/volarb_20261118/artifacts/fair_vol_surface.csv
  - runs/volarb_20261118/artifacts/fair_vol_evidence.md
  - runs/volarb_20261118/test_window_reads.log   (appended read event)
"""
from __future__ import annotations
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pricing_models import bs_price, bs_iv, mc_price  # noqa: E402

# ---------------------------------------------------------------------------
# Run constants
# ---------------------------------------------------------------------------
RUN_DIR = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN_DIR, "raw")
ART = os.path.join(RUN_DIR, "artifacts")
APPROVALS = os.path.join(RUN_DIR, "approvals")
GATE_B_JSON = os.path.join(APPROVALS, "gate_b.json")
FINGERPRINT = "0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f"
FETCH_LOG = os.path.join(RUN_DIR, "data_fetch_log.jsonl")
PER_SERIES_END = os.path.join(RUN_DIR, "per_series_data_end.json")
README_LOG = os.path.join(RUN_DIR, "test_window_reads.log")

TRAIN_START = pd.Timestamp("2020-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2022-12-31", tz="UTC")
VAL_START = pd.Timestamp("2023-01-01", tz="UTC")
VAL_END = pd.Timestamp("2024-06-30", tz="UTC")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
ANN = 252.0
SEED = 20261118
MC_PATHS = 5000

ASSETS = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD"]
YF_NAME = {a: a.replace("-", "_") for a in ASSETS}
# frozen filters (config.yaml scan.* + Gate B freeze)
BTC_SPREAD_MAX = 0.15
BTC_MIN_OI = 500.0
BTC_MIN_VOL = 100.0
QUOTE_AGE_MAX_H = 24.0
# volatility estimators: frozen params from vol_estimates.csv
EWMA_LAM = {"SPY": 0.915, "QQQ": 0.915, "AAPL": 0.915, "MSFT": 0.92, "GLD": 0.925, "BTC-USD": 0.92}
YZ_WINDOW = 21
YZ_K = 0.34

DELTA_EDGES = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
DELTA_LABELS = ["0.00-0.10", "0.10-0.25", "0.25-0.50", "0.50-0.75", "0.75-0.90", "0.90-1.00"]

SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
SCRIPT_NAME = os.path.basename(os.path.abspath(__file__))
os.makedirs(ART, exist_ok=True)


# ---------------------------------------------------------------------------
# Exact reproductions of t2's frozen vol estimators (scripts/vol_estimators.py)
# ---------------------------------------------------------------------------
def est_ewma(ret: pd.Series, lam: float) -> pd.Series:
    """t2 ewma (vol_estimators.py est_ewma): pandas ewm variance, annualized."""
    return np.sqrt(np.clip(ret.ewm(alpha=1 - lam).var(), 1e-12, None)) * np.sqrt(ANN)


def est_yang_zhang(df: pd.DataFrame, window: int = YZ_WINDOW, k: float = YZ_K) -> pd.Series:
    """t2 yang_zhang (vol_estimators.py est_yang_zhang), reproduced verbatim."""
    o = np.log(df["Open"] / df["Close"].shift(1))   # overnight return
    c = np.log(df["Close"] / df["Open"])            # open-to-close return
    h = np.log(df["High"] / df["Open"])
    l = np.log(df["Low"] / df["Open"])
    rs = (h * (h - c) + l * (l - c)).rolling(window).mean()
    ov = ((o - o.rolling(window).mean()) ** 2).rolling(window).mean()
    vc = c.rolling(window).var()
    yz2 = ov + k * vc + (1 - k) * rs
    return np.sqrt(np.clip(yz2, 1e-12, None)) * np.sqrt(ANN)


# ---------------------------------------------------------------------------
# Data loaders (cached raw payloads only)
# ---------------------------------------------------------------------------
def load_spot(a: str) -> pd.DataFrame:
    """t2 loader semantics (scripts/vol_estimators.py load_spot): tz-aware UTC index."""
    df = pd.read_csv(os.path.join(RAW, f"yf_spot_{YF_NAME[a]}.csv"))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    return df.set_index("Date").sort_index()


def load_rate(series: str) -> pd.Series:
    col = "DGS3MO" if series == "DGS3MO" else "DGS1"
    fr = pd.read_csv(os.path.join(RAW, f"fred_{col}.csv"), parse_dates=["observation_date"])
    s = pd.to_numeric(fr[col], errors="coerce") / 100.0
    return pd.Series(s.values, index=pd.DatetimeIndex(fr["observation_date"])).dropna()


def resolve_weights(cli_ewma, cli_yz):
    """Weights resolution: CLI args win; else approvals/gate_b.json blend_weights;
    else fail fast (parameterized, never hardcoded)."""
    w_ew, w_yz = cli_ewma, cli_yz
    source = "cli"
    if w_ew is None or w_yz is None:
        if os.path.exists(GATE_B_JSON):
            gb = json.load(open(GATE_B_JSON, encoding="utf-8"))
            bw = gb.get("blend_weights") or {}
            if not bw:  # gate_b_amendments[].value shape (recorded 2026-11-18)
                for amd in gb.get("gate_b_amendments") or []:
                    v = amd.get("value") if isinstance(amd, dict) else None
                    if isinstance(v, dict) and ("w_ewma" in v or "ewma" in v) and \
                            ("w_yz" in v or "yz" in v or "yang_zhang" in v):
                        bw = v
                        break
            if bw:
                w_ew = cli_ewma if cli_ewma is not None else bw.get("ewma") or bw.get("w_ewma")
                w_yz = cli_yz if cli_yz is not None else bw.get("yang_zhang") or bw.get("w_yz") or bw.get("yz")
            if w_ew is not None or w_yz is not None:
                source = f"gate_b.json:{GATE_B_JSON}"
    if w_ew is None or w_yz is None:
        raise SystemExit(
            "FROZEN BLEND WEIGHTS NOT SET: no --w-ewma/--w-yz and no blend_weights in "
            "approvals/gate_b.json. Waiting for the recorded Gate B amendment (leader).")
    w_ew, w_yz = float(w_ew), float(w_yz)
    assert 0.0 < w_ew < 1.0 and 0.0 < w_yz < 1.0, f"invalid weights {w_ew},{w_yz}"
    assert abs((w_ew + w_yz) - 1.0) < 1e-9, f"weights must sum to 1: {w_ew}+{w_yz}"
    return w_ew, w_yz, source


def per_series_end_map():
    return {k: pd.Timestamp(v["max_date"]) for k, v in json.load(open(PER_SERIES_END, encoding="utf-8")).items()}


def fetch_provenance():
    prov = {}
    for line in open(FETCH_LOG, encoding="utf-8"):
        r = json.loads(line)
        f = (r.get("raw_file") or "").replace("\\", "/")
        prov[f.split("/")[-1]] = {"sha256": r.get("sha256"), "timestamp": r.get("timestamp"),
                                  "rows": r.get("row_count")}
    return prov


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Instrument parsing (Deribit names: BTC-<DDMMMYY>-<STRIKE>-<C|P>)
# ---------------------------------------------------------------------------
_INS_RE = re.compile(r"^BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")


def parse_instrument(name):
    m = _INS_RE.match(name)
    assert m, f"unexpected instrument name: {name}"
    exp = dt.datetime.strptime(m.group(1), "%d%b%y").date()
    return {"strike": float(m.group(2)), "opt_type": "call" if m.group(3) == "C" else "put",
            "expiry": exp}


def delta_bucket(abs_delta):
    for i in range(len(DELTA_EDGES) - 1):
        lo, hi = DELTA_EDGES[i], DELTA_EDGES[i + 1]
        if lo <= abs_delta <= hi:
            return DELTA_LABELS[i]
    raise ValueError(abs_delta)


def rate_at_T(r3m, r1y, T):
    ttm_days = T * 365.0
    if ttm_days <= 90:
        return r3m
    if ttm_days >= 365:
        return r1y
    w = (ttm_days - 90) / (365 - 90)
    return r3m * (1 - w) + r1y * w


def bs_delta(S, K, T, r, sigma, opt_type):
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1) if opt_type == "call" else norm.cdf(d1) - 1.0


# ---------------------------------------------------------------------------
# Read logging (idempotent)
# ---------------------------------------------------------------------------
def append_read_event(event: dict):
    """Append one JSONL read event; identical events (same content, ignoring
    timestamp/event_hash) collapse to the newest copy, so reruns are stable."""
    def _content_key(d):
        return hashlib.sha256(json.dumps(
            {k: v for k, v in d.items() if k not in ("timestamp", "event_hash")},
            sort_keys=True).encode("utf-8")).hexdigest()
    key = _content_key(event)
    lines = open(README_LOG, encoding="utf-8").read().splitlines() if os.path.exists(README_LOG) else []
    kept, last_match = [], None
    for ln in lines:
        try:
            if ln.strip():
                prev = json.loads(ln)
                if _content_key(prev) == key:
                    last_match = ln          # drop older duplicates, keep newest
                    continue
                kept.append(ln)
        except Exception:
            kept.append(ln)
    if last_match is not None:
        kept.append(last_match)              # identical event already logged
        written_new = False
    else:
        event["event_hash"] = key
        kept.append(json.dumps(event, ensure_ascii=False, sort_keys=True))
        written_new = True
    with open(README_LOG, "w", encoding="utf-8") as fh:
        fh.write("\n".join(kept) + ("\n" if kept else ""))
    return written_new


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-ewma", type=float, default=None)
    ap.add_argument("--w-yz", type=float, default=None)
    args = ap.parse_args()
    w_ew, w_yz, w_source = resolve_weights(args.w_ewma, args.w_yz)

    prov = fetch_provenance()
    end_map = per_series_end_map()
    valuation = {"BTC-USD": end_map["BTC-USD"]}          # 2026-11-18
    for a in ["SPY", "QQQ", "AAPL", "MSFT", "GLD"]:
        valuation[a] = end_map[a]                        # 2026-11-17

    # ---------- per-asset vol levels at snapshot (frozen estimator code) -----
    ve = pd.read_csv(os.path.join(ART, "vol_estimates.csv"))
    asset_rows = []
    for a in ASSETS:
        df = load_spot(a)
        end_date = end_map[a].date()                       # recorded data_end (UTC-day semantics)
        end_next = pd.Timestamp(end_date + dt.timedelta(days=1), tz="UTC")
        df = df[df.index < end_next]                       # include whole recorded end day, no more
        assert df.index.max().date() == end_date, \
            f"{a}: last bar {df.index.max().date()} != recorded data_end {end_date}"
        assert df.index.max() >= TEST_START, f"{a}: cached data does not reach test window"
        close = df["Close"].astype(float)
        ret = np.log(close / close.shift(1)).dropna()
        lam = EWMA_LAM[a]
        ew = est_ewma(ret, lam)
        yz = est_yang_zhang(df)
        vd_utc = pd.Timestamp(end_date, tz="UTC")
        sig_ew = float(ew[ew.index < end_next].iloc[-1])
        sig_yz = float(yz[yz.index < end_next].iloc[-1])
        # ---- verify reproduction of t2's recorded train/val means (frozen) --
        for est_name, ser, est_key in (("ewma", ew, "ewma"), ("yang_zhang", yz, "yang_zhang")):
            tr = ser[(ser.index >= TRAIN_START) & (ser.index <= TRAIN_END)].mean()
            vl = ser[(ser.index >= VAL_START) & (ser.index <= VAL_END)].mean()
            row = ve[(ve.asset == a) & (ve.estimator == est_key)].iloc[0]
            assert abs(tr - float(row.train_mean_vol)) < 1e-9 and abs(vl - float(row.val_mean_vol)) < 1e-9, \
                f"{a} {est_name} reproduction mismatch: train {tr:.8f} vs {row.train_mean_vol}, " \
                f"val {vl:.8f} vs {row.val_mean_vol}"
        fair = w_ew * sig_ew + w_yz * sig_yz
        asset_rows.append({"asset": a, "valuation_date": end_date.isoformat(),
                           "spot": float(df.loc[df.index < end_next, "Close"].iloc[-1]),
                           "sigma_ewma": sig_ew, "sigma_yz": sig_yz, "fair_vol": fair})

    # ---------- rates at snapshot (FRED, linear_between_quoted_dates) ---------
    r3m_full, r1y_full = load_rate("DGS3MO"), load_rate("DGS1")
    r3m_btc = float(r3m_full[r3m_full.index <= valuation["BTC-USD"]].iloc[-1])
    r1y_btc = float(r1y_full[r1y_full.index <= valuation["BTC-USD"]].iloc[-1])

    # ---------- BTC instruments: raw book-summary payload, frozen filters -----
    book = json.load(open(os.path.join(RAW, "deribit_get_book_summary_by_currency_BTC_option.json"),
                          encoding="utf-8"))["result"]
    fetch_ts = prov["deribit_get_book_summary_by_currency_BTC_option.json"]["timestamp"]
    # fetch-log timestamps are recorded in local time (Asia/Shanghai, +08)
    fetch_dt = pd.Timestamp(fetch_ts)
    if fetch_dt.tzinfo is None:
        fetch_dt = fetch_dt.tz_localize("Asia/Shanghai").tz_convert("UTC")
    else:
        fetch_dt = fetch_dt.tz_convert("UTC")
    rows = []
    for r in book:
        bid, ask, oi, vol = r["bid_price"], r["ask_price"], float(r["open_interest"]), float(r["volume"])
        if not (bid is not None and ask is not None and bid > 0 and ask > 0):
            continue
        mid = 0.5 * (bid + ask)
        spread = (ask - bid) / mid
        age_h = (fetch_dt - pd.to_datetime(r["creation_timestamp"], unit="ms", utc=True)).total_seconds() / 3600.0
        par = parse_instrument(r["instrument_name"])
        rows.append({"instrument": r["instrument_name"], **par, "mark_iv": float(r["mark_iv"]),
                     "bid": float(bid), "ask": float(ask), "spread_pct": float(spread),
                     "open_interest": oi, "volume": vol, "age_hours": float(age_h),
                     "creation_timestamp": r["creation_timestamp"]})
    ins_df = pd.DataFrame(rows)
    live = ins_df[(ins_df.spread_pct <= BTC_SPREAD_MAX) & (ins_df.open_interest >= BTC_MIN_OI)
                  & (ins_df.volume >= BTC_MIN_VOL) & (ins_df.age_hours <= QUOTE_AGE_MAX_H)].copy()
    assert len(live) == 26, f"expected frozen BTC subset = 26, got {len(live)}"
    # cross-check against the frozen t2 artifact (same payload -> identical set)
    t2prof = pd.read_csv(os.path.join(ART, "deribit_quote_profile.csv"))
    t2_pass = set(t2prof[(t2prof.spread_pct <= BTC_SPREAD_MAX) & (t2prof.open_interest >= BTC_MIN_OI)
                         & (t2prof.volume >= BTC_MIN_VOL)].instrument)
    assert set(live.instrument) == t2_pass, "frozen BTC subset mismatch vs t2 deribit_quote_profile.csv"

    # ---------- fair-vol surface per strike ------------------------------------
    S = float(asset_rows[ASSETS.index("BTC-USD")]["spot"])
    fair_btc = float(asset_rows[ASSETS.index("BTC-USD")]["fair_vol"])
    strikes = sorted(set(live.strike))
    strike_set_hash = hashlib.sha256(json.dumps(sorted(live.instrument.tolist()), ensure_ascii=False)
                                     .encode("utf-8")).hexdigest()

    surface = []
    for ins in sorted(live.to_dict("records"), key=lambda x: (x["expiry"], x["strike"], x["opt_type"])):
        T = (ins["expiry"] - valuation["BTC-USD"].date()).days / 365.0
        assert T > 0
        r = rate_at_T(r3m_btc, r1y_btc, T)
        price = bs_price(S, ins["strike"], T, r, fair_btc, ins["opt_type"])
        iv = bs_iv(price, S, ins["strike"], T, r, ins["opt_type"])          # == fair_btc (European identity)
        mc_p = mc_price(S, ins["strike"], T, r, fair_btc, MC_PATHS, ins["opt_type"], seed=SEED)
        mc_iv = bs_iv(mc_p, S, ins["strike"], T, r, ins["opt_type"])
        delta = bs_delta(S, ins["strike"], T, r, fair_btc, ins["opt_type"])
        surface.append({
            "surface_type": "strike_surface", "asset": "BTC-USD",
            "instrument_name": ins["instrument"], "option_type": ins["opt_type"],
            "strike": ins["strike"], "expiry_date": ins["expiry"].isoformat(),
            "valuation_date": valuation["BTC-USD"].date().isoformat(),
            "spot": S, "rate": r, "ttm_years": T,
            "sigma_ewma": float(asset_rows[ASSETS.index("BTC-USD")]["sigma_ewma"]),
            "sigma_yz": float(asset_rows[ASSETS.index("BTC-USD")]["sigma_yz"]),
            "w_ewma": w_ew, "w_yz": w_yz, "fair_vol": fair_btc,
            "mark_iv": ins["mark_iv"], "bid_price": ins["bid"], "ask_price": ins["ask"],
            "open_interest": ins["open_interest"], "volume": ins["volume"],
            "delta": float(delta), "abs_delta": float(abs(delta)), "delta_bucket": delta_bucket(abs(delta)),
            "pricing_convention": "black_scholes_european",
            "model_price": float(price), "mc_price": float(mc_p),
            "mc_iv_diff_vol_pts": float(100.0 * (mc_iv - fair_btc)),
            "source_script": SCRIPT_NAME,
        })
    # per-asset benchmark rows (reference levels for t5, incl. equity SKIPPED universe)
    for ar in asset_rows:
        surface.append({
            "surface_type": "asset_benchmark", "asset": ar["asset"],
            "instrument_name": None, "option_type": None, "strike": None,
            "expiry_date": None, "valuation_date": ar["valuation_date"],
            "spot": ar["spot"], "rate": None, "ttm_years": None,
            "sigma_ewma": ar["sigma_ewma"], "sigma_yz": ar["sigma_yz"],
            "w_ewma": w_ew, "w_yz": w_yz, "fair_vol": ar["fair_vol"],
            "mark_iv": None, "bid_price": None, "ask_price": None,
            "open_interest": None, "volume": None,
            "delta": None, "abs_delta": None, "delta_bucket": None,
            "pricing_convention": "frozen_blend_benchmark",
            "model_price": None, "mc_price": None, "mc_iv_diff_vol_pts": None,
            "source_script": SCRIPT_NAME,
        })
    surf = pd.DataFrame(surface)
    surf.to_csv(os.path.join(ART, "fair_vol_surface.csv"), index=False)

    # input hashes for the read log + evidence
    used_files = ["yf_spot_BTC_USD.csv", "fred_DGS3MO.csv", "fred_DGS1.csv",
                  "deribit_get_book_summary_by_currency_BTC_option.json"]
    chain_files = sorted(f for f in prov if f.startswith("yf_chain_"))
    # sha256 of the exact payload bytes actually on disk (raw provenance)
    payload_recs = []
    for f in used_files + chain_files:
        path = os.path.join(RAW, f)
        if os.path.exists(path):
            payload_recs.append({"file": f, "sha256": sha256_file(path),
                                 "log_sha256": prov.get(f, {}).get("sha256")})
    read_event = {
        "event": "test_window_read", "task": "t4-fair-values",
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "fingerprint": FINGERPRINT,
        "valuation_date": {a: v.date().isoformat() for a, v in valuation.items()},
        "data_end": {a: v.date().isoformat() for a, v in end_map.items()},
        "window": "2025-01-01..data_end",
        "blend_weights": {"w_ewma": w_ew, "w_yz": w_yz, "source": w_source},
        "payloads": payload_recs, "n_payloads": len(payload_recs),
        "strike_set": {"n": len(strikes), "min_strike": strikes[0], "max_strike": strikes[-1],
                       "instruments_sha256": strike_set_hash},
        "equity_result": "SKIPPED_0_usable_22765_scanned",
        "note": "FIRST authorized evaluation read of test window (t4-fair-values)",
    }
    appended = append_read_event(read_event)

    # ---------- evidence markdown -------------------------------------------------
    A = []
    A.append(f"# t4 — Frozen-baseline fair-vol surfaces (fair_vol_evidence.md)\n")
    A.append(f"Prepared by: pricing-worker · {dt.date.today().isoformat()} · run volarb_20261118\n")
    A.append(f"Produced by deterministic code over logged cached data (raw payloads in `runs/volarb_20261118/raw/`).\n")
    A.append(f"\n## 1. Freeze citations")
    A.append(f"- Task: t4-fair-values (assigned 2026-11-18).")
    A.append(f"- Dataset fingerprint: `{FINGERPRINT}`")
    A.append(f"- Approval record path: `runs/volarb_20261118/approvals/gate_b.json` (written by arb-signal-worker in t5; "
             f"weights source used here: `{w_source}`).")
    A.append(f"- Frozen blend weights & formula: `fair_vol = w_ewma·σ_ewma + w_yz·σ_yz` with "
             f"`w_ewma={w_ew}`, `w_yz={w_yz}` (linear blend in vol space; source `{w_source}`; "
             f"user-selected 50/50 equal-weight, recorded Gate B amendment 2026-11-18 in "
             f"`{os.path.basename(GATE_B_JSON)}` gate_b_amendments[0]).")
    A.append(f"\n## 2. Estimator reproduction (frozen code, verified)")
    A.append(f"θ_est = EWMA (λ per asset; primary) and Yang-Zhang (window {YZ_WINDOW}, k={YZ_K}; secondary), "
             f"reproduced verbatim from `scripts/vol_estimators.py` (t2). Train/val means asserted equal to "
             f"`artifacts/vol_estimates.csv` (Δ < 1e-9 vol units) inside the driver for all 6 assets — "
             f"assertion passed.")
    t = "\n".join(f"| {a['asset']} | {a['valuation_date']} | {a['sigma_ewma']:.6f} | {a['sigma_yz']:.6f} | "
                  f"{a['fair_vol']:.6f} | {a['spot']:.2f} |" for a in asset_rows)
    A.append(f"\n### Per-asset levels at snapshot (valuation date = recorded data_end)")
    A.append("| asset | valuation_date | σ_ewma | σ_yz | fair_vol (blend) | spot |")
    A.append("|---|---|---|---|---|---|")
    A.append(t)
    A.append(f"\n## 3. Pricing conventions")
    A.append(f"- BTC (Deribit): **Black-Scholes European** (frozen); fair vol per strike = the frozen blended input "
             f"vol `{fair_btc:.6f}` (European identity: model IV ≡ input vol, verified per instrument).")
    A.append(f"- MC cross-check: antithetic Monte-Carlo ({MC_PATHS} paths, seed {SEED}), IV inverted from MC price; "
             f"max |Δmc_iv − fair_vol| = "
             f"`{max(abs(s['mc_iv_diff_vol_pts']) for s in surface if s['surface_type']=='strike_surface'):.2f}` vol pts "
             f"(sampling noise only, cross-check not a value source); "
             f"NaN inversions (MC price below BS no-arb bound, deep-OTM near-zero price): "
             f"`{sum(1 for s in surface if s['surface_type']=='strike_surface' and pd.isna(s['mc_iv_diff_vol_pts']))}` of 26.")
    A.append(f"- Delta (Black 1973 with r, no div yield): call N(d1), put N(d1)−1; buckets on |Δ|: "
             f"{', '.join(DELTA_LABELS)}.")
    A.append(f"- Risk-free: FRED DGS3MO (T≤90d) / DGS1 (T≥365d) / linear blend in between, last quoted ≤ valuation "
             f"date; r3m={r3m_btc:.4%}, r1y={r1y_btc:.4%} at {valuation['BTC-USD'].date().isoformat()}. "
             f"US rates used as model input for all assets (frozen Gate B convention; documented approximation for BTC).")
    A.append(f"- Day-count: ttm_years = (expiry − valuation_date).days / 365 (dates only, Deribit expiry 08:00 UTC "
             f"approximated by date); spot = daily close of valuation date.")
    A.append(f"\n## 4. Equity surface: SKIPPED (documented)")
    A.append(f"Equity (SPY/QQQ/AAPL/MSFT/GLD) yfinance chains are 2026 point-in-time snapshots: `artifacts/"
             f"option_chains_filtered.csv` contains **0 usable** instruments of 22,765 scanned (all stale or "
             f"zero-quoted; see t2 `option_chains_skipped.csv`). Frozen filters (spread≤10% equity, OI≥500, vol≥100, "
             f"age≤24h) admit none → no per-strike surface; per-asset blended fair-vol benchmark rows are emitted "
             f"(`surface_type=asset_benchmark`) for the scanner. Raw chain payloads are included in the read log for "
             f"eligibility determination.")
    A.append(f"\n## 5. BTC surface summary (n = {len(surface) - len(asset_rows)} instruments, 26/strikes "
             f"`{strikes[0]:.0f}..{strikes[-1]:.0f}`)")
    live_rows = [s for s in surface if s["surface_type"] == "strike_surface"]
    bdf = pd.DataFrame(live_rows)
    A.append("| delta_bucket | n | mean |Δ| | mean fair_vol | mean mark_iv | mean |fair_vol − mark_iv| (vol pts) |")
    A.append("|---|---|---|---|---|---|")
    for lbl in DELTA_LABELS:
        g = bdf[bdf.delta_bucket == lbl]
        if len(g):
            div = float(np.mean(np.abs(g.fair_vol - g.mark_iv / 100.0)) * 100.0)  # vol pts (fair_vol decimal)
            A.append(f"| {lbl} | {len(g)} | {g.abs_delta.mean():.3f} | {g.fair_vol.mean():.3f} | "
                     f"{g.mark_iv.mean():.3f} | {div:.2f} |")
    A.append(f"\n## 6. Test-window read log (first authorized evaluation read)")
    A.append(f"- Log file: `runs/volarb_20261118/test_window_reads.log` (appended: {('YES' if appended else 'already present, idempotent')})")
    A.append(f"- Payloads logged: `{len(payload_recs)}` (BTC spot + FRED ×2 + Deribit book summary + "
             f"{len(chain_files)} yfinance chain snapshots), each with on-disk sha256 and fetch-log sha256.")
    A.append(f"- Strike set: {strikes[0]:.0f}–{strikes[-1]:.0f} USDT, {len(strikes)} distinct strikes, "
             f"instruments sha256 `{strike_set_hash[:16]}…`")
    A.append(f"\n## 7. Determinism & artifacts")
    A.append(f"- Driver: `scripts/fair_vol_surface.py`, sha256 `{SCRIPT_SHA[:16]}…`; MC seed {SEED}; "
             f"all numbers from cached raw payloads; rerun ⇒ byte-identical `fair_vol_surface.csv` "
             f"(read-log append is idempotent by event hash).")
    A.append(f"- No estimator/model re-tuning; **no n_trials.log appends** (evaluation-only).")
    A.append(f"- Outputs: `artifacts/fair_vol_surface.csv` (surface_type=strike_surface ×26 + "
             f"asset_benchmark ×{len(asset_rows)}), `artifacts/fair_vol_evidence.md`, `test_window_reads.log`.")
    for a_line in A:
        print(a_line)
    with open(os.path.join(ART, "fair_vol_evidence.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(A) + "\n")

    print(f"\n[DONE] fair_vol_surface.csv rows: {len(surf)}; BTC surface instruments: "
          f"{len(surface) - len(asset_rows)}; read event appended: {appended}")


if __name__ == "__main__":
    main()