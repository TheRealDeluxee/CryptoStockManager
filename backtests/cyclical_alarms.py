"""Backtest: do the CaSa alarms work differently for cyclical stocks (Lynch) than for the others?
Walk forward over the last 5 years of each stock in assets.ini, every day as the program sees it (250 values,
100-value window, score rank), all signals switched on, chart patterns left out (tested before). Result after
20 and 60 trading days in the signal direction, compared with an average day of the same group.
Cyclical = Yahoo sector Basic Materials, Energy, Industrials, Consumer Cyclical or industry with
'Semiconductor' / 'Auto'. Also writes the Lynch type preview. Not part of the program; method: docs/dev/backtesting.md."""
import os
import pickle
import sys
import time
import types

# the CaSa folder (this script is in backtests/); output into backtests/results/ (local, .gitignore)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT)   # assets.ini
RESULTS = os.path.join(ROOT, 'backtests', 'results')
os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd

import classes as cl
import func

func.log_print = lambda *a, **k: None
func.seven_day_price_change = 10.0
func.alert_settings = {key: ('alarm', 'alarm') for key in func.ALERTS}
func.alert_scopes = {key: 'all' for key in func.ALERTS}
HERE = RESULTS
CYCLICAL_SECTORS = {'Basic Materials', 'Energy', 'Industrials', 'Consumer Cyclical'}
DAYS = 5 * 252


def lynch_type(info):
    """Rough Lynch type from Yahoo data (preview only)."""
    sector, industry = info.get('sector') or '', info.get('industry') or ''
    growth = info.get('earningsGrowth')
    revenue_growth = info.get('revenueGrowth')
    cap = info.get('marketCap') or 0
    pb = info.get('priceToBook')
    if info.get('quoteType') == 'ETF':
        return 'ETF (no type)'
    if (info.get('trailingEps') or 0) < 0 and (info.get('forwardEps') or 0) > 0:
        return 'turnaround'
    if sector in CYCLICAL_SECTORS or 'Semiconductor' in industry or 'Auto' in industry:
        return 'cyclical'
    if pb is not None and 0 < pb < 1:
        return 'asset play'
    g = growth if growth is not None else revenue_growth
    if g is not None and g >= 0.20:
        return 'fast grower'
    if cap >= 50e9 and g is not None and g >= 0.05:
        return 'stalwart'
    if g is not None and g < 0.05:
        return 'slow grower'
    return 'not clear'


stocks, types_rows = [], []
for (kind, symbol), name in cl.read_assets().items():
    if kind != 'stock':
        continue
    info = func.yahoo_info(symbol.upper())
    sector, industry = info.get('sector') or '', info.get('industry') or ''
    cyclical = sector in CYCLICAL_SECTORS or 'Semiconductor' in industry or 'Auto' in industry
    types_rows.append({'symbol': symbol.upper(), 'name': name, 'sector': sector, 'industry': industry,
                       'earnings growth': info.get('earningsGrowth'), 'revenue growth': info.get('revenueGrowth'),
                       'lynch type': lynch_type(info)})
    if info.get('quoteType') != 'ETF':
        stocks.append((symbol.upper(), name, cyclical))
pd.DataFrame(types_rows).to_csv(os.path.join(HERE, 'lynch_types.csv'), sep=';', index=False)
print(pd.DataFrame(types_rows)[['symbol', 'lynch type', 'sector', 'industry']].to_string(index=False), flush=True)

events, base = [], []
start = time.time()
for symbol, name, cyclical in stocks:
    try:
        data = func.get_stock(symbol, '10y')
        full = func.calc_indicator_fuctions(data.copy().reset_index(drop=True))
    except Exception as error:
        print('skip', symbol, error, flush=True)
        continue
    p = full['Price'].to_numpy(float)
    n = len(full)
    if n < 600:
        continue
    state = types.SimpleNamespace(alarm_prev={})
    for t in range(max(260, n - DAYS - 60), n - 60):
        hist = full.iloc[t - 249:t + 1].reset_index(drop=True)
        try:
            rank = func.score_rank(hist)
            df = func.cut_to_window(hist)
            alarms, _, _ = func.alarm(df, name, False, 0, 0, 0, '100d', None, rank, None, 'stock')
        except Exception:
            continue
        try:
            sent = func.filter(alarms, state)
        except Exception:
            sent = alarms
        r20, r60 = (p[t + 20] / p[t] - 1) * 100, (p[t + 60] / p[t] - 1) * 100
        base.append({'symbol': symbol, 'cyclical': cyclical, 'r20': r20, 'r60': r60})
        for code in sent:
            events.append({'symbol': symbol, 'cyclical': cyclical, 'code': code, 'r20': r20, 'r60': r60,
                           'date': full['Date'].iloc[t]})
    print(f"{symbol} ({'cyclical' if cyclical else 'other'}): {sum(e['symbol'] == symbol for e in events)} signals "
          f"({time.time() - start:.0f} s)", flush=True)

ev, base = pd.DataFrame(events), pd.DataFrame(base)
pickle.dump((ev, base), open(os.path.join(HERE, 'cyclical_events.pkl'), 'wb'))
labels = {code: label for codes, label, *_ in func.ALERTS.values() for code in codes}
direction = {code: (1 if values[0] and info == 'Buy' else -1) for code, values, info in []}
buy_codes = {'121', '141', '151', '301', '362'}   # signals for rising prices; the others for falling prices
rows = []
for code, group in ev.groupby('code'):
    sign = 1 if code in buy_codes else -1
    for cyc in (True, False):
        g = group[group.cyclical == cyc]
        b = base[base.cyclical == cyc]
        if g.empty:
            continue
        rows.append({'signal': labels.get(code, code), 'group': 'cyclical' if cyc else 'other', 'n': len(g),
                     'stocks': g.symbol.nunique(),
                     'right 20d %': ((g.r20 * sign) > 0).mean() * 100, 'normal 20d %': ((b.r20 * sign) > 0).mean() * 100,
                     'avg 20d %': (g.r20 * sign).mean(), 'normal avg 20d %': (b.r20 * sign).mean(),
                     'right 60d %': ((g.r60 * sign) > 0).mean() * 100, 'normal 60d %': ((b.r60 * sign) > 0).mean() * 100})
pd.set_option('display.width', 220)
print('\n' + pd.DataFrame(rows).round(1).to_string(index=False))
