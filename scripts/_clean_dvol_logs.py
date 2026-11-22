import json, os

run_dir = r"C:\Users\DELL\Documents\IEDA 4000H\Final Project\runs\volarb_20261118"

# Remove erroneous DVOL skipped records from logs and stale raw file
for fn in ['data_fetch_log.jsonl', 'skipped.jsonl']:
    p = os.path.join(run_dir, fn)
    keep = []
    removed = 0
    with open(p, encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        # drop DVOL records that were mis-logged (status skipped / get_volatility_index_data)
        if r.get('endpoint') == 'get_volatility_index_data' and r.get('status') == 'skipped':
            removed += 1
            continue
        if 'get_volatility_index_data' in str(r.get('endpoint', '')) and 'policy' in r:
            removed += 1
            continue
        keep.append(line)
    with open(p, 'w', encoding='utf-8') as f:
        f.write('\n'.join(keep) + '\n')
    print(f'{fn}: removed {removed} erroneous DVOL records')

stale = os.path.join(run_dir, 'raw', 'deribit_dvol_BTC.json')
if os.path.exists(stale):
    os.remove(stale)
    print('removed stale deribit_dvol_BTC.json (replaced by paginated pages)')
