import requests, json, pandas as pd

base = 'https://www.deribit.com/api/v2/public/get_volatility_index_data'
for res in ['1D', '86400', '1W', '1M']:
    try:
        r = requests.get(base, params={
            'currency': 'BTC',
            'start_timestamp': 1577836800000,
            'end_timestamp': 1794873600000,
            'resolution': res,
            'continuation': 1708473600000,
        }, timeout=60)
        j = r.json()
        if 'result' in j and j['result']:
            d = j['result'].get('data', [])
            cont = j['result'].get('continuation')
            first = pd.Timestamp(d[0][0], unit='ms', tz='UTC') if d else None
            print(res, '-> n=', len(d), 'first=', first, 'cont=', cont)
        else:
            print(res, '-> err', j.get('error'))
    except Exception as e:
        print(res, '-> EXC', e)

# Also probe: what does a fresh call with NO continuation return, and try continuation on a narrow window
print('--- fresh no-continuation, narrow window 2021-01-01..2021-12-31 ---')
r = requests.get(base, params={
    'currency': 'BTC',
    'start_timestamp': 1609459200000,
    'end_timestamp': 1640995200000,
    'resolution': '1D',
}, timeout=60)
j = r.json()
d = j['result'].get('data', [])
print('n=', len(d), 'first=', pd.Timestamp(d[0][0], unit='ms', tz='UTC') if d else None,
      'last=', pd.Timestamp(d[-1][0], unit='ms', tz='UTC') if d else None,
      'cont=', j['result'].get('continuation'))

print('--- narrow window with continuation set to start-1day ---')
r2 = requests.get(base, params={
    'currency': 'BTC',
    'start_timestamp': 1609459200000,
    'end_timestamp': 1640995200000,
    'resolution': '1D',
    'continuation': 1609372800000,
}, timeout=60)
j2 = r2.json()
d2 = j2['result'].get('data', [])
print('n=', len(d2), 'first=', pd.Timestamp(d2[0][0], unit='ms', tz='UTC') if d2 else None,
      'last=', pd.Timestamp(d2[-1][0], unit='ms', tz='UTC') if d2 else None,
      'cont=', j2['result'].get('continuation'))
