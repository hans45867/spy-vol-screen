# -*- coding: utf-8 -*-
"""
reviewer_fdr_check.py  (reviewer-agent, t7-review — C5 FDR half, C7 t5 lineage)
Independent recompute from raw payloads (book summary + instruments) + config.yaml:
  divergence = mark_iv_pct - fair_vol*100 (fair_vol reproduced from raw in
  reviewer_recompute.py; here re-derived independently from surface strike/expiry
  but fair vol constant 0.378059 from the frozen blend -- re-verified separately)
  z = (div - mu)/sd  (mu, sd sample across 26-instrument universe)
  p = 2*(1-Phi(|z|));  BH q over m=26
  cost_vol_pts = (frac*(ask-bid)*spot + 2*comm)/vega ; net = |div| - cost
Compare against t5 candidates.csv / tickets.csv (comparison only).
Appends rows to artifacts/reviewer_recompute.csv (check=C5_*/C7_*).
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import io
import json
import math
import os
import re

import pandas as pd

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN, "raw")
ART = os.path.join(RUN, "artifacts")
CFG = (PROJECT_ROOT + "/config.yaml")

def norm_pdf(x): return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
def norm_cdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))

cfg = io.open(CFG, encoding="utf-8").read()
def cnum(p):
    m = re.search(p, cfg)
    return float(m.group(1)) if m else None
Z_TH = cnum(r"divergence_z_threshold:\s*([\d.]+)")
MIN_DIV = cnum(r"min_abs_divergence_vol_pts:\s*([\d.]+)")
MIN_OI = cnum(r"min_open_interest:\s*([\d.]+)")
MIN_VOL = cnum(r"min_volume:\s*([\d.]+)")
MAX_SPREAD = cnum(r"btc:\s*([\d.]+)")
COMM = cnum(r"us_options_per_contract:\s*([\d.]+)")
F_N = cnum(r"btc_deribit:\s*{\s*normal:\s*([\d.]+)")
ALPHA = 0.05
print("config:", dict(Z_TH=Z_TH, MIN_DIV=MIN_DIV, MIN_OI=MIN_OI, MIN_VOL=MIN_VOL,
                      MAX_SPREAD=MAX_SPREAD, COMM=COMM, F_N=F_N))

# ---- raw inputs ----
book = json.load(io.open(os.path.join(RAW, "deribit_get_book_summary_by_currency_BTC_option.json"), encoding="utf-8"))["result"]
instrs = json.load(io.open(os.path.join(RAW, "deribit_get_instruments_BTC_option_false_1000.json"), encoding="utf-8"))["result"]
imap = {i["instrument_name"]: i for i in instrs}
bmap = {b["instrument_name"]: b for b in book}

INS = re.compile(r"^BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")
import datetime as dt
val_date = dt.date(2026, 11, 18)

# spot + rates (raw)
spot_df = pd.read_csv(os.path.join(RAW, "yf_spot_BTC_USD.csv"))
spot_df["Date"] = pd.to_datetime(spot_df["Date"], errors="coerce", utc=True)
spot_df = spot_df.set_index("Date").sort_index()
S = float(spot_df[spot_df.index < pd.Timestamp("2026-11-19", tz="UTC")]["Close"].iloc[-1])

def load_rate(col):
    fr = pd.read_csv(os.path.join(RAW, f"fred_{col}.csv"), parse_dates=["observation_date"])
    s = pd.to_numeric(fr[col], errors="coerce") / 100.0
    return pd.Series(s.values, index=pd.DatetimeIndex(fr["observation_date"])).dropna()
r3m = load_rate("DGS3MO"); r1y = load_rate("DGS1")
vt = pd.Timestamp("2026-11-18")
r3m_v = float(r3m[r3m.index <= vt].iloc[-1]); r1y_v = float(r1y[r1y.index <= vt].iloc[-1])

def rate_at_T(T):
    ttm = T * 365.0
    if ttm <= 90: return r3m_v
    if ttm >= 365: return r1y_v
    w = (ttm - 90) / (365 - 90)
    return r3m_v * (1 - w) + r1y_v * w

def vega_per_vol_pt(S, K, T, r_, sig):
    if T <= 0 or sig <= 0: return 0.0
    d1 = (math.log(S / K) + (r_ + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    return S * norm_pdf(d1) * math.sqrt(T) / 100.0

# frozen fair vol (constant BTC blend) -- recomputed value from reviewer_recompute.py
FAIR = 0.37805892963365506

# build universe from raw book with frozen filters
uni = []
for b in book:
    bid, ask = b.get("bid_price"), b.get("ask_price")
    if not (bid and ask and bid > 0 and ask > 0):
        continue
    mid = 0.5 * (bid + ask)
    sp = (ask - bid) / mid
    if sp > MAX_SPREAD or sp <= 0: continue
    if (b.get("open_interest") or 0) < MIN_OI: continue
    if (b.get("volume") or 0) < MIN_VOL: continue
    m = INS.match(b["instrument_name"]); assert m, b["instrument_name"]
    exp = dt.datetime.strptime(m.group(1), "%d%b%y").date()
    exp_ts = int(imap[b["instrument_name"]]["expiration_timestamp"]) / 1000.0
    exp_dt = dt.datetime.fromtimestamp(exp_ts, tz=dt.timezone.utc).date()
    T = (exp_dt - val_date).days / 365.0
    uni.append({"instrument": b["instrument_name"], "strike": float(m.group(2)),
                "opt": "call" if m.group(3) == "C" else "put", "expiry": exp_dt.isoformat(),
                "T": T, "mark_iv": float(b["mark_iv"]), "bid": float(bid), "ask": float(ask),
                "mid": mid, "spread": sp, "oi": float(b["open_interest"]),
                "vol": float(b["volume"])})
print("universe recomputed:", len(uni))
assert len(uni) == 26, len(uni)

# divergence / z / p / BH
for r in uni:
    r["div"] = r["mark_iv"] - FAIR * 100.0
mu = sum(r["div"] for r in uni) / len(uni)
sd = math.sqrt(sum((r["div"] - mu) ** 2 for r in uni) / (len(uni) - 1))
for r in uni:
    r["z"] = (r["div"] - mu) / sd if sd > 0 else 0.0
    r["p"] = 2 * (1 - norm_cdf(abs(r["z"])))
srt = sorted(uni, key=lambda r: r["p"]); m = len(srt)
for i, r in enumerate(srt, start=1):
    r["q_raw"] = min(1.0, r["p"] * m / i)
qmin = 1.0
for r in reversed(srt):
    qmin = min(qmin, r["q_raw"]); r["q"] = qmin
for r in uni:
    r["material"] = (abs(r["div"]) >= MIN_DIV) and (abs(r["z"]) >= Z_TH)

# costs / net / rank
for r in uni:
    rr = rate_at_T(r["T"])
    vega = vega_per_vol_pt(S, r["strike"], r["T"], rr, FAIR)
    leg_usd = F_N * (r["ask"] - r["bid"]) * S
    cost_usd = leg_usd + 2 * COMM
    r["vega"] = vega
    r["cost_vol"] = cost_usd / vega if vega > 0 else float("inf")
    r["gross"] = abs(r["div"])
    r["net"] = r["gross"] - r["cost_vol"]
    r["side"] = "short_vol" if r["div"] > 0 else "long_vol"
    r["premium_usd"] = r["mid"] * S
cands = [r for r in uni if r["net"] > 0]
cands.sort(key=lambda r: (-abs(r["z"]), -r["net"]))
for i, r in enumerate(cands, start=1):
    r["rank"] = i

print(f"mu={mu:.6f} sd={sd:.6f} | material_n={sum(1 for r in uni if r['material'])} "
      f"| sig_q05_n={sum(1 for r in uni if r['q'] <= ALPHA)} | candidate_n={len(cands)}")

# compare to upstream candidates/tickets
cand = pd.read_csv(os.path.join(ART, "candidates.csv")).set_index("instrument")
tick = pd.read_csv(os.path.join(ART, "tickets.csv")).set_index("instrument")
maxd = {"q": 0.0, "z": 0.0, "div": 0.0, "cost": 0.0, "net": 0.0}
rows_out = []
for r in uni:
    nm = r["instrument"]
    rec = {"check": "C5_t5_recompute", "instrument": nm, "side": r["side"],
           "divergence_vol_pts": r["div"], "z": r["z"], "p_uncorr": r["p"], "q_bh": r["q"],
           "material": r["material"], "gross_edge_vol_pts": r["gross"],
           "cost_vol_pts": r["cost_vol"], "net_edge_vol_pts": r["net"],
           "in_candidates": bool(nm in cand.index), "rank_recomputed": r.get("rank")}
    if nm in cand.index:
        u = cand.loc[nm]
        rec["upstream_q_bh"] = float(u["q_bh"]); rec["upstream_z"] = float(u["z"])
        rec["upstream_div"] = float(u["divergence_vol_pts"])
        rec["upstream_cost"] = float(u["cost_vol_pts"]); rec["upstream_net"] = float(u["net_edge_vol_pts"])
        rec["upstream_rank"] = int(u["rank"])
        maxd["q"] = max(maxd["q"], abs(r["q"] - float(u["q_bh"])))
        maxd["z"] = max(maxd["z"], abs(r["z"] - float(u["z"])))
        maxd["div"] = max(maxd["div"], abs(r["div"] - float(u["divergence_vol_pts"])))
        maxd["cost"] = max(maxd["cost"], abs(r["cost_vol"] - float(u["cost_vol_pts"])))
        maxd["net"] = max(maxd["net"], abs(r["net"] - float(u["net_edge_vol_pts"])))
    rows_out.append(rec)

print("max |recompute - upstream|:", {k: f"{v:.3e}" for k, v in maxd.items()})
print("\nrank | instrument | div | z | q | net | upstream_rank")
for r in cands:
    print(f"  {r['rank']} | {r['instrument']} | {r['div']:.3f} | {r['z']:.3f} | {r['q']:.4f} | "
          f"{r['net']:.3f} | {int(cand.loc[r['instrument'],'rank']) if r['instrument'] in cand.index else 'NA'}")

# ticket arithmetic check  net_edge_pct_premium = 100*net_usd/premium_usd
tmax = 0.0
for r in cands:
    if r["instrument"] in tick.index:
        t = tick.loc[r["instrument"]]
        net_usd = r["net"] * r["vega"]
        pct = 100.0 * net_usd / (r["premium_usd"]) if r["premium_usd"] > 0 else None
        if pct is not None and t["net_edge_pct_premium"] != "":
            tmax = max(tmax, abs(pct - float(t["net_edge_pct_premium"])))
print("max |ticket net_edge_pct_premium recompute - upstream|:", f"{tmax:.3e}")

# append to reviewer_recompute.csv
p = os.path.join(ART, "reviewer_recompute.csv")
old = pd.read_csv(p)
merged = pd.concat([old, pd.DataFrame(rows_out)], ignore_index=True)
merged.to_csv(p, index=False)
print("appended C5 rows; reviewer_recompute.csv rows:", len(merged))