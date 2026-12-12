"""Backtest: chart patterns of stocks from wicks (day's high/low, as now) vs. from closing prices.
Both variants keep the breakout rule (close at least 0.5 ATR beyond the neckline, ATR from high/low).
Walk forward day by day with the last 250 values, record every fresh clear breakout, compare the result
after 20 and 60 days (in breakout direction) with an average day of the same asset. Not part of the program; method: docs/dev/backtesting.md."""
import os
import sys
import time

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
WINDOW, AFTER = 250, 60
original_zigzag = func.zigzag


def zigzag_close(df, order=5):
    return original_zigzag(df.drop(columns=['PriceHigh', 'PriceLow'], errors='ignore'), order)


assets = cl.read_assets()
todo = [(name, symbol.upper()) for (t, symbol), name in assets.items() if t == 'stock']
events, baselines = [], {}
start = time.time()
for name, ticker in todo:
    try:
        df = func.get_stock(ticker, '10y')
    except Exception as error:
        print(f"skip {ticker}: {error}", flush=True)
        continue
    if df is None or len(df) < WINDOW + AFTER + 10:
        print(f"skip {ticker}: too short", flush=True)
        continue
    df = df.reset_index(drop=True)
    p = df['Price'].to_numpy(float)
    r20 = p[20:] / p[:-20] - 1
    r60 = p[60:] / p[:-60] - 1
    baselines[ticker] = (float((r20 > 0).mean()), float(r20.mean()), float((r60 > 0).mean()), float(r60.mean()))
    for mode, zz in (('wick', original_zigzag), ('close', zigzag_close)):
        func.zigzag = zz
        seen = set()
        for t in range(WINDOW, len(df) - AFTER):
            window = df.iloc[t - WINDOW + 1:t + 1].reset_index(drop=True)
            f = func.chart_pattern(window)
            if not f or f['status'] != 'breakout' or f['at'] is None or f['at'][0] != 0:
                continue
            key = (f['name'], t - f['points'][-1][0])
            if key in seen:
                continue
            seen.add(key)
            up = not f['top']
            sign = 1 if up else -1
            outcome = 'neither'
            extreme = (min if up else max)(v for _, v in f['points'])
            for k in range(t + 1, t + AFTER + 1):
                if (up and p[k] >= f['target']) or (not up and p[k] <= f['target']):
                    outcome = 'target'
                    break
                if (up and p[k] < extreme) or (not up and p[k] > extreme):
                    outcome = 'stop'
                    break
            events.append({'mode': mode, 'ticker': ticker, 'pattern': f['name'], 'direction': 'up' if up else 'down',
                           't': t, 'ret20': (p[t + 20] / p[t] - 1) * 100 * sign,
                           'ret60': (p[t + 60] / p[t] - 1) * 100 * sign, 'outcome': outcome})
    func.zigzag = original_zigzag
    count = lambda m: sum(1 for e in events if e['ticker'] == ticker and e['mode'] == m)
    print(f"{ticker}: wick {count('wick')}, close {count('close')} ({time.time() - start:.0f} s)", flush=True)

ev = pd.DataFrame(events)
ev.to_csv(os.path.join(RESULTS, 'pattern_close_events.csv'), index=False, sep=';')


def summary(group):
    b20 = np.mean([baselines[t][0] if d == 'up' else 1 - baselines[t][0] for t, d in zip(group.ticker, group.direction)])
    b60 = np.mean([baselines[t][2] if d == 'up' else 1 - baselines[t][2] for t, d in zip(group.ticker, group.direction)])
    a20 = np.mean([baselines[t][1] * (1 if d == 'up' else -1) for t, d in zip(group.ticker, group.direction)]) * 100
    a60 = np.mean([baselines[t][3] * (1 if d == 'up' else -1) for t, d in zip(group.ticker, group.direction)]) * 100
    return pd.Series({'n': len(group), 'assets': group.ticker.nunique(),
                      'hit20': (group.ret20 > 0).mean() * 100, 'normal20': b20 * 100,
                      'avg20': group.ret20.mean(), 'normal_avg20': a20,
                      'hit60': (group.ret60 > 0).mean() * 100, 'normal60': b60 * 100,
                      'avg60': group.ret60.mean(), 'normal_avg60': a60,
                      'target': (group.outcome == 'target').mean() * 100, 'stop': (group.outcome == 'stop').mean() * 100})


pd.set_option('display.width', 220)
print('\n== all stocks ==')
print(ev.groupby('mode').apply(summary).round(1).to_string())
print('\n== by direction ==')
print(ev.groupby(['mode', 'direction']).apply(summary).round(1).to_string())
print('\n== by pattern ==')
print(ev.groupby(['mode', 'pattern']).apply(summary).round(1).to_string())
# breakouts found only by one variant (same asset, same day)
w = set(zip(ev[ev['mode'] == 'wick'].ticker, ev[ev['mode'] == 'wick'].t))
c = set(zip(ev[ev['mode'] == 'close'].ticker, ev[ev['mode'] == 'close'].t))
only_c = ev[(ev['mode'] == 'close') & [(a, b) not in w for a, b in zip(ev.ticker, ev.t)]]
only_w = ev[(ev['mode'] == 'wick') & [(a, b) not in c for a, b in zip(ev.ticker, ev.t)]]
print(f"\nsame day in both: {len(w & c)}")
print('\n== only with closing prices ==')
print(summary(only_c).round(1).to_string() if len(only_c) else 'none')
print('\n== only with wicks ==')
print(summary(only_w).round(1).to_string() if len(only_w) else 'none')
