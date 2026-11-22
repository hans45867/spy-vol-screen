import json, os, glob
import pandas as pd, numpy as np

run_dir = r"C:\Users\DELL\Documents\IEDA 4000H\Final Project\runs\volarb_20261118"
raw = os.path.join(run_dir, 'raw')

tot = {'n': 0, 'qa_fail': 0, 'sp_fail': 0, 'oi_fail': 0, 'pass_all': 0,
       'pass_no_qa': 0, 'chains': 0}
by_ticker = {}
files = sorted(glob.glob(os.path.join(raw, 'options_*_20*.json')))
for p in files:
    fn = os.path.basename(p)
    if fn.endswith('_expiries.json'):
        continue
    parts0 = fn.split('_')
    ticker = parts0[1]
    with open(p, encoding='utf-8') as fh:
        payload = json.load(fh)
    fetched_at = pd.Timestamp(payload['fetched_at'])
    chunks = []
    for side in ('calls', 'puts'):
        part = pd.DataFrame(payload[side]['data'], columns=payload[side]['columns'])
        part['side'] = side
        chunks.append(part)
    ch = pd.concat(chunks, ignore_index=True)
    mid = (ch['bid'] + ch['ask']) / 2.0
    ch['spread_bps'] = np.where(mid > 0, (ch['ask'] - ch['bid']) / mid * 10000.0, np.nan)
    ltd = pd.to_datetime(ch['lastTradeDate'], errors='coerce', utc=True)
    ch['quote_age_s'] = (fetched_at - ltd).dt.total_seconds()
    n = len(ch)
    qa = int((ch['quote_age_s'] > 300).sum())
    sp = int((ch['spread_bps'] > 150).sum())
    oi = int((ch['openInterest'] < 100).sum())
    pass_all = int(((ch['quote_age_s'] <= 300) & (ch['spread_bps'] <= 150) &
                    (ch['openInterest'] >= 100)).sum())
    pass_no_qa = int(((ch['spread_bps'] <= 150) & (ch['openInterest'] >= 100)).sum())
    tot['n'] += n; tot['qa_fail'] += qa; tot['sp_fail'] += sp; tot['oi_fail'] += oi
    tot['pass_all'] += pass_all; tot['pass_no_qa'] += pass_no_qa; tot['chains'] += 1
    bt = by_ticker.setdefault(ticker, {'n': 0, 'qa_fail': 0, 'sp_fail': 0, 'oi_fail': 0,
                                       'pass_all': 0, 'pass_no_qa': 0, 'chains': 0})
    bt['n'] += n; bt['qa_fail'] += qa; bt['sp_fail'] += sp; bt['oi_fail'] += oi
    bt['pass_all'] += pass_all; bt['pass_no_qa'] += pass_no_qa; bt['chains'] += 1

print('TOTAL chains:', tot['chains'], 'contracts:', tot['n'])
print('quote_age>300s fail:', tot['qa_fail'], f"({tot['qa_fail']/tot['n']*100:.1f}%)")
print('spread>150bps fail:', tot['sp_fail'])
print('OI<100 fail:', tot['oi_fail'])
print('PASS all 3 filters:', tot['pass_all'])
print('PASS ignoring quote-age (spread+OI only):', tot['pass_no_qa'])
print()
print('by ticker:')
for t, bt in sorted(by_ticker.items()):
    print(f"  {t:7s} chains={bt['chains']:3d} n={bt['n']:6d} qa_fail={bt['qa_fail']:6d} "
          f"pass_no_qa={bt['pass_no_qa']:5d} pass_all={bt['pass_all']:4d}")
