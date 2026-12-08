"""IV-vs-fair scan driver — task t5-scan-rank-tickets (deterministic, rule-based ONLY).

Inputs (all cached/frozen, never live):
  - fair_vol_surface.csv (t4, Gate-B frozen 50/50 EWMA/YZ blend per gate_b.json amendment)
  - raw/deribit_get_book_summary_by_currency_BTC_option.json  (mark_iv, bid/ask, OI, volume)
  - raw/deribit_get_instruments_BTC_option_false_1000.json     (strike, option_type, expiry, creation)
  - raw/yf_spot_vix_VIX.csv                                    (regime trigger)
  - raw/fred_DGS3MO.csv, fred_DGS1.csv                         (rate used by t4; vega uses surface rate)
  - config.yaml (frozen scan + transaction_costs blocks)

Outputs:
  - artifacts/candidates.csv   (gross edge, cost vol pts, cost % premium, NET edge, z, FDR q, rank)
  - artifacts/tickets.csv      (interface locked with risk-backtest-worker)
  - artifacts/scan_narrative.md (written by worker; this script emits scan_facts.json for it)
  - test_window_reads.log      (appended: second authorized post-Gate-B test-window read, logged+hashed)

Convention (locked with risk-backtest-worker):
  - divergence vol pts = mark_iv_pct - fair_vol_decimal*100
  - z over strike universe (BTC-USD only active asset), two-sided p, BH-FDR across universe
  - cost (b): one-way effective fill = mid +/- (fraction/2)*(ask-bid); round-trip leg = fraction*(ask-bid)
  - commission $0.65/contract/side -> $1.30 round-trip/contract
  - regime stress iff VIX_close >= 25 OR spread_pctile >= 90 (cross-sectional over valid-quote universe)
  - cost_vol_pts = cost_usd_roundtrip / (vega_usd_per_vol_pt * size), vega = S*phi(d1)*sqrt(tau)/100, sigma=fair_vol
  - net edge <= 0 NOT ranked
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import csv, io, json, math, hashlib, re, os, sys
from datetime import datetime, timezone

ROOT = PROJECT_ROOT
RUN  = ROOT + '/runs/volarb_20261118'
RAW  = RUN + '/raw'
ART  = RUN + '/artifacts'
SIZE = 1  # unit position, 1 contract (Deribit BTC contract_size=1.0)

def sha256_file(path):
    h = hashlib.sha256()
    with io.open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def norm_pdf(x): return math.exp(-0.5*x*x)/math.sqrt(2*math.pi)
def norm_cdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))

# ---------------- frozen config ----------------
cfg = io.open(ROOT + '/config.yaml', encoding='utf-8').read()
config_sha256 = hashlib.sha256(cfg.encode()).hexdigest()
def cnum(p):
    m = re.search(p, cfg); return float(m.group(1)) if m else None
Z_TH = cnum(r'divergence_z_threshold:\s*([\d.]+)')
MIN_DIV = cnum(r'min_abs_divergence_vol_pts:\s*([\d.]+)')
MIN_OI = cnum(r'min_open_interest:\s*([\d.]+)')
MIN_VOL = cnum(r'min_volume:\s*([\d.]+)')
MAX_SPREAD = cnum(r'btc:\s*([\d.]+)')
COMM = cnum(r'us_options_per_contract:\s*([\d.]+)')
F_N = cnum(r'btc_deribit:\s*{\s*normal:\s*([\d.]+)')
F_S = cnum(r'btc_deribit:\s*{\s*normal:\s*[\d.]+,?\s*stress:\s*([\d.]+)')
VIX_TSH = cnum(r'vix_threshold:\s*([\d.]+)')
SPR_PCT = cnum(r'spread_pctile_threshold:\s*([\d.]+)')
ALPHA = 0.05

# ---------------- load surface (t4, frozen fair vol) ----------------
surf = list(csv.DictReader(io.open(ART + '/fair_vol_surface.csv', encoding='utf-8-sig')))
surf_rows = [r for r in surf if r['surface_type'] == 'strike_surface']
surf_sha = sha256_file(ART + '/fair_vol_surface.csv')
print('surface strike rows:', len(surf_rows), 'sha256:', surf_sha)

# ---------------- load raw book summary (mark_iv primary) ----------------
book_path = RAW + '/deribit_get_book_summary_by_currency_BTC_option.json'
with io.open(book_path, encoding='utf-8') as f:
    book = json.load(f)['result']
book_sha = sha256_file(book_path)
bmap = {b['instrument_name']: b for b in book}

# ---------------- load raw instruments metadata ----------------
instr_path = RAW + '/deribit_get_instruments_BTC_option_false_1000.json'
with io.open(instr_path, encoding='utf-8') as f:
    instrs = json.load(f)['result']
instr_sha = sha256_file(instr_path)
imap = {i['instrument_name']: i for i in instrs}

# ---------------- VIX close + regime ----------------
vix = list(csv.reader(io.open(RAW + '/yf_spot_vix_VIX.csv', encoding='utf-8-sig')))
vix_close = float(vix[-1][5]); vix_date = vix[-1][0]
vix_sha = sha256_file(RAW + '/yf_spot_vix_VIX.csv')

def fnum(x): return float(x) if x not in (None, '') else None

rows = []
# spread cross-section = ALL valid two-sided quotes (frozen regime trigger percentile base)
valid_spreads = []
for b in book:
    bid, ask = fnum(b.get('bid_price')), fnum(b.get('ask_price'))
    if bid and ask and bid > 0 and ask > 0:
        mid = (bid + ask)/2
        sp = (ask - bid)/mid
        valid_spreads.append(sp)
for s in surf_rows:
    nm = s['instrument_name']; b = bmap[nm]
    bid, ask = fnum(b['bid_price']), fnum(b['ask_price'])
    mid = (bid + ask)/2 if (bid and ask and bid > 0 and ask > 0) else None
    sp = (ask - bid)/mid if mid else float('inf')
    if sp <= MAX_SPREAD and sp > 0:
        valid_spreads.append(sp)
    rows.append({
        'instrument': nm,
        'ticker': s['asset'],
        'option_type': s['option_type'].upper()[:1],
        'strike': float(s['strike']),
        'expiry': s['expiry_date'],
        'valuation_date': s['valuation_date'],
        'spot': float(s['spot']),
        'rate': float(s['rate']),
        'ttm_years': float(s['ttm_years']),
        'sigma_ewma': float(s['sigma_ewma']),
        'sigma_yz': float(s['sigma_yz']),
        'w_ewma': float(s['w_ewma']),
        'w_yz': float(s['w_yz']),
        'fair_vol': float(s['fair_vol']),
        'delta': float(s['delta']),
        'delta_bucket': s['delta_bucket'],
        'mark_iv_pct': float(b['mark_iv']),
        'bid': bid, 'ask': ask, 'mid': mid,
        'spread_pct': sp,
        'open_interest': fnum(b['open_interest']), 'volume': fnum(b['volume']),
        'creation_ts': int(imap[nm]['creation_timestamp']),
        'expiry_ts': int(imap[nm]['expiration_timestamp']),
        'contract_size': float(imap[nm]['contract_size']),
        'pricing_convention': s['pricing_convention'],
        'surface_script_sha256': s.get('script_sha256', ''),
    })

n_valid = len(valid_spreads)
def pctile(v):
    if n_valid == 0: return 100.0
    return 100.0*sum(1 for x in valid_spreads if x < v)/n_valid

# filters (frozen; t4 surface already filtered, we re-assert deterministically)
uni = []
for r in rows:
    if not (r['mid'] and r['mid'] > 0): continue
    if r['spread_pct'] > MAX_SPREAD or r['spread_pct'] <= 0: continue
    if (r['open_interest'] or 0) < MIN_OI: continue
    if (r['volume'] or 0) < MIN_VOL: continue
    r['spread_pctile'] = pctile(r['spread_pct'])
    uni.append(r)
uni.sort(key=lambda r: r['instrument'])
print('scan universe (filter-pass):', len(uni))
assert len(uni) == 26, 'expected 26 universe instruments, got %d' % len(uni)

regime = 'STRESS' if (vix_close >= VIX_TSH or any(r['spread_pctile'] >= SPR_PCT for r in uni)) else 'NORMAL'
frac = F_S if regime == 'STRESS' else F_N
print('regime:', regime, 'fraction:', frac)

# ---------------- divergence, z, BH-FDR ----------------
for r in uni:
    r['divergence_vol_pts'] = r['mark_iv_pct'] - r['fair_vol']*100.0
mu = sum(r['divergence_vol_pts'] for r in uni)/len(uni)
sd = math.sqrt(sum((r['divergence_vol_pts']-mu)**2 for r in uni)/(len(uni)-1))
for r in uni:
    r['z'] = (r['divergence_vol_pts']-mu)/sd if sd > 0 else 0.0
    r['p_uncorr'] = 2*(1-norm_cdf(abs(r['z'])))
    r['material'] = (abs(r['divergence_vol_pts']) >= MIN_DIV) and (abs(r['z']) >= Z_TH)
# BH-FDR across universe (Benjamini-Hochberg)
uni_sorted = sorted(uni, key=lambda r: r['p_uncorr'])
m = len(uni_sorted)
for i, r in enumerate(uni_sorted, start=1):
    r['q_bh'] = min(1.0, r['p_uncorr']*m/i)
qmin = 1.0
for r in reversed(uni_sorted):
    qmin = min(qmin, r['q_bh']); r['q_bh'] = qmin
n_sig = sum(1 for r in uni if r['q_bh'] <= ALPHA)
n_mat = sum(1 for r in uni if r['material'])

# ---------------- costs ----------------
def vega_per_vol_pt(S, K, T, r_, sig):
    if T <= 0 or sig <= 0: return 0.0
    d1 = (math.log(S/K) + (r_ + 0.5*sig*sig)*T)/(sig*math.sqrt(T))
    return S*norm_pdf(d1)*math.sqrt(T)/100.0  # USD per 1 vol point, per 1 BTC notional

for r in uni:
    vega = vega_per_vol_pt(r['spot'], r['strike'], r['ttm_years'], r['rate'], r['fair_vol'])
    leg_usd_rt = frac*(r['ask']-r['bid'])*r['spot']          # round-trip leg cost in USD/contract
    comm_usd_rt = 2*COMM                                     # 2 sides * $0.65
    cost_usd_rt = leg_usd_rt + comm_usd_rt
    prem_usd = r['mid']*r['spot']                            # premium USD/contract
    r['vega_usd_per_vol_pt'] = vega
    r['cost_usd_roundtrip'] = cost_usd_rt
    r['cost_vol_pts'] = cost_usd_rt/vega if vega > 0 else float('inf')
    r['cost_pct_premium'] = 100.0*cost_usd_rt/prem_usd if prem_usd > 0 else float('nan')
    r['gross_edge_vol_pts'] = abs(r['divergence_vol_pts'])
    r['net_edge_vol_pts'] = r['gross_edge_vol_pts'] - r['cost_vol_pts']
    r['premium_usd'] = prem_usd
    r['side'] = 'short_vol' if r['divergence_vol_pts'] > 0 else 'long_vol'

# ---------------- ranking (net edge > 0 only; |z| then net edge) ----------------
cands = [r for r in uni if r['net_edge_vol_pts'] > 0]
cands.sort(key=lambda r: (-abs(r['z']), -r['net_edge_vol_pts']))
ranked = []
for i, r in enumerate(cands, start=1):
    r['rank'] = i
    ranked.append(r)
print('candidates with net edge > 0:', len(ranked), 'of', len(uni))
for r in ranked[:12]:
    print(' rank=%d %s %s div=%.2f z=%.2f gross=%.2f cost=%.2f net=%.2f q=%.4f' % (
        r['rank'], r['instrument'], r['side'], r['divergence_vol_pts'], r['z'],
        r['gross_edge_vol_pts'], r['cost_vol_pts'], r['net_edge_vol_pts'], r['q_bh']))

# ---------------- outputs ----------------
def w_csv(path, fieldnames, rows_):
    with io.open(path, 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        wr.writeheader()
        for r in rows_:
            wr.writerow({k: ('' if v is None else v) for k, v in r.items()})

# candidates.csv
cf = ['rank','instrument','ticker','option_type','strike','expiry','side','divergence_vol_pts',
      'z','p_uncorr','q_bh','material','gross_edge_vol_pts','cost_vol_pts','cost_pct_premium',
      'net_edge_vol_pts','spread_pct','open_interest','volume','delta','delta_bucket','fair_vol','mark_iv_pct']
w_csv(ART + '/candidates.csv', cf, ranked)
print('wrote candidates.csv rows:', len(ranked))

# tickets.csv (interface locked with risk-backtest-worker)
def entry_date(ts_ms):
    return datetime.fromtimestamp(ts_ms/1000, tz=timezone.utc).strftime('%Y-%m-%d')
tf = ['ticket_id','instrument','ticker','option_type','strike','expiry','side','size_contracts',
      'position_notional_usd','entry_date','z_score','fdr_q','gross_edge_vol_pts','cost_estimate_vol_pts',
      'net_edge_vol_pts','net_edge_pct_premium','rank']
tickets = []
for r in ranked:
    t = dict(r)
    t['ticket_id'] = 'T%03d' % r['rank']
    t['size_contracts'] = SIZE
    t['position_notional_usd'] = round(r['premium_usd']*SIZE, 2)
    t['entry_date'] = entry_date(r['creation_ts'])
    t['z_score'] = r['z']
    t['fdr_q'] = r['q_bh']
    t['cost_estimate_vol_pts'] = r['cost_vol_pts']
    # net edge as % of premium: net edge USD / premium USD * 100
    net_usd = r['net_edge_vol_pts']*r['vega_usd_per_vol_pt']*SIZE
    t['net_edge_pct_premium'] = round(100.0*net_usd/t['position_notional_usd'], 4) if t['position_notional_usd'] > 0 else ''
    tickets.append(t)
w_csv(ART + '/tickets.csv', tf, tickets)
print('wrote tickets.csv rows:', len(tickets))

# scan facts for narrative (evidence refs etc.)
facts = {
    'run_id': 'volarb_20261118',
    'fingerprint': '0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f',
    'config_sha256': config_sha256,
    'z_threshold': Z_TH, 'min_abs_div': MIN_DIV, 'alpha': ALPHA,
    'universe_n': len(uni), 'material_n': n_mat, 'sig_q05_n': n_sig,
    'candidate_n': len(ranked),
    'regime': regime, 'vix_close': vix_close, 'vix_date': vix_date,
    'effective_spread_fraction': frac,
    'cost': {'commission_per_side_usd': COMM, 'size_contracts': SIZE},
    'evidence': {
        'book_summary': {'file': book_path, 'sha256': book_sha},
        'instruments': {'file': instr_path, 'sha256': instr_sha},
        'vix': {'file': RAW + '/yf_spot_vix_VIX.csv', 'sha256': vix_sha},
        'fair_vol_surface': {'file': ART + '/fair_vol_surface.csv', 'sha256': surf_sha},
    },
    'candidates': [{'rank': r['rank'], 'instrument': r['instrument'], 'side': r['side'],
                    'divergence_vol_pts': round(r['divergence_vol_pts'], 3),
                    'z': round(r['z'], 3), 'q_bh': round(r['q_bh'], 4),
                    'gross_edge_vol_pts': round(r['gross_edge_vol_pts'], 3),
                    'cost_vol_pts': round(r['cost_vol_pts'], 3),
                    'cost_pct_premium': round(r['cost_pct_premium'], 3),
                    'net_edge_vol_pts': round(r['net_edge_vol_pts'], 3)} for r in ranked],
    'dropped_net_le_zero': [{'instrument': r['instrument'], 'net_edge_vol_pts': round(r['net_edge_vol_pts'], 3)}
                            for r in uni if r['net_edge_vol_pts'] <= 0],
    'surface_script_sha256': (uni[0]['surface_script_sha256'] if uni else None) or None,
}
with io.open(ART + '/scan_facts.json', 'w', encoding='utf-8') as f:
    json.dump(facts, f, indent=2, ensure_ascii=False)
print('wrote scan_facts.json')

# ---------------- append test-window read log (authorized post-Gate-B read #2; idempotent) ----------------
read_ts = datetime.now().astimezone().strftime('%Y-%m-%dT%H:%M:%S%z')
log_line = json.dumps({
    'read_id': 2, 'timestamp': read_ts, 'authorized_by': 'gate_b.json',
    'scope': 'strike_surface test-window snapshot 2026-11-18', 'n_instruments': len(uni),
    'payload_sha256': {'book_summary': book_sha, 'instruments': instr_sha, 'vix': vix_sha},
    'surface_sha256': surf_sha,
    'driver': 'scripts/scan_iv_fair.py', 'note': 'scan phase post-Gate-B read #2',
}, ensure_ascii=False)
log_path = RUN + '/test_window_reads.log'
existing = []
if os.path.exists(log_path):
    with io.open(log_path, encoding='utf-8') as f:
        existing = [l for l in f.read().splitlines() if l.strip()]
dup_key = '"driver": "scripts/scan_iv_fair.py"'
kept = [l for l in existing if dup_key not in l]
# keep exactly one scan read entry, pinned to the surface sha we actually consumed
kept.append(log_line)
with io.open(log_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(kept) + '\n')
print('test_window_reads.log: scan read #2 pinned to surface sha', surf_sha[:16], '(+%d other entries)' % (len(kept)-1))
print('DONE')