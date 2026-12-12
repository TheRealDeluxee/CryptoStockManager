"""Backtest of func.chart_pattern: walk forward day by day (always the last 250 values, as CaSa sees them
live), record every fresh clear breakout and what happened after 20 and 60 days. Saves 20 example charts
to backtests/results/pattern_backtest/ and the events to backtests/results/pattern_backtest/events.csv. Not part of the program; method: docs/dev/backtesting.md."""
import os
import random
import sys
import time

# the CaSa folder (this script is in backtests/); output into backtests/results/ (local, .gitignore)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT)   # assets.ini
RESULTS = os.path.join(ROOT, 'backtests', 'results')
os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import classes as cl
import func

func.log_print = lambda *a, **k: None
OUT = os.path.join(RESULTS, 'pattern_backtest')
os.makedirs(OUT, exist_ok=True)
WINDOW, AFTER = 250, 60

assets = cl.read_assets()
todo = [(name, 'stock', symbol.upper()) for (t, symbol), name in assets.items() if t == 'stock']
todo += [(name, 'crypto', func.YAHOO_CRYPTO[symbol]) for (t, symbol), name in assets.items()
         if t == 'crypto' and symbol in func.YAHOO_CRYPTO]

events, baselines, frames = [], {}, {}
start = time.time()
for name, kind, ticker in todo:
    try:
        df = func.get_stock(ticker, '10y')
    except Exception as error:
        print(f"skip {ticker}: {error}", flush=True)
        continue
    if df is None or len(df) < WINDOW + AFTER + 10:
        print(f"skip {ticker}: too short", flush=True)
        continue
    df = df.reset_index(drop=True)
    if kind == 'crypto':   # live CaSa has only closing prices for crypto (CoinGecko)
        df = df.drop(columns=['PriceHigh', 'PriceLow'], errors='ignore')
    frames[ticker] = (name, kind, df)
    p = df['Price'].to_numpy(float)
    # baseline: an average day of the same asset (share up after 20 / 60 days, mean change)
    r20 = p[20:] / p[:-20] - 1
    r60 = p[60:] / p[:-60] - 1
    baselines[ticker] = (float((r20 > 0).mean()), float(r20.mean()), float((r60 > 0).mean()), float(r60.mean()))
    seen = set()
    for t in range(WINDOW, len(df) - AFTER):
        window = df.iloc[t - WINDOW + 1:t + 1].reset_index(drop=True)
        f = func.chart_pattern(window)
        if not f or f['status'] != 'breakout' or f['at'] is None or f['at'][0] != 0:
            continue   # only on the day of the breakout (as the alarm)
        key = (f['name'], t - f['points'][-1][0])
        if key in seen:
            continue
        seen.add(key)
        up = not f['top']
        sign = 1 if up else -1
        p0 = p[t]
        ret20 = (p[t + 20] / p0 - 1) * 100 * sign
        ret60 = (p[t + 60] / p0 - 1) * 100 * sign
        # target or stop first (within 60 days)?
        outcome = 'neither'
        for k in range(t + 1, t + AFTER + 1):
            if (up and p[k] >= f['target']) or (not up and p[k] <= f['target']):
                outcome = 'target'
                break
            extreme = (min if up else max)(v for _, v in f['points'])
            if (up and p[k] < extreme) or (not up and p[k] > extreme):
                outcome = 'stop'
                break
        events.append({'ticker': ticker, 'name': name, 'kind': kind, 'pattern': f['name'],
                       'direction': 'up' if up else 'down', 'date': pd.Timestamp(df['Date'].iloc[t]).date(),
                       't': t, 'price': p0, 'target': f['target'], 'ret20': ret20, 'ret60': ret60,
                       'outcome': outcome, 'points': [(t - ago, v) for ago, v in f['points']],
                       'labels': f['labels'], 'neck': [(t - ago, v) for ago, v in f['neck']]})
    print(f"{ticker}: {sum(1 for e in events if e['ticker'] == ticker)} breakouts "
          f"({time.time() - start:.0f} s)", flush=True)

ev = pd.DataFrame(events)
ev.drop(columns=['points', 'labels', 'neck']).to_csv(os.path.join(OUT, 'events.csv'), index=False, sep=';')


def summary(group):
    base20 = np.mean([baselines[t][0] if d == 'up' else 1 - baselines[t][0] for t, d in zip(group.ticker, group.direction)])
    base60 = np.mean([baselines[t][2] if d == 'up' else 1 - baselines[t][2] for t, d in zip(group.ticker, group.direction)])
    return pd.Series({'n': len(group), 'assets': group.ticker.nunique(),
                      'hit20': (group.ret20 > 0).mean() * 100, 'normal20': base20 * 100, 'avg20': group.ret20.mean(),
                      'median20': group.ret20.median(),
                      'hit60': (group.ret60 > 0).mean() * 100, 'normal60': base60 * 100, 'avg60': group.ret60.mean(),
                      'target': (group.outcome == 'target').mean() * 100, 'stop': (group.outcome == 'stop').mean() * 100})


pd.set_option('display.width', 200)
print('\n== all ==')
print(ev.groupby('kind').apply(summary).round(1).to_string())
print('\n== by pattern ==')
print(ev.groupby(['kind', 'pattern']).apply(summary).round(1).to_string())

# 20 example charts: different patterns and outcomes, newest first within each group
random.seed(1)
picked = []
for (pattern, outcome), group in ev.sort_values('date', ascending=False).groupby(['pattern', 'outcome']):
    picked += group.head(2).to_dict('records')
random.shuffle(picked)
picked = sorted(picked[:20], key=lambda e: e['date'])
for number, e in enumerate(picked, 1):
    name, kind, df = frames[e['ticker']]
    t = e['t']
    first = max(0, min(i for i, _ in e['points']) - 20)
    last = min(len(df) - 1, t + AFTER)
    dates = pd.to_datetime(df['Date'])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(dates.iloc[first:last + 1], df['Price'].iloc[first:last + 1], color='#222222', linewidth=1)
    xs = [dates.iloc[i] for i, _ in e['points']]
    ax.plot(xs, [v for _, v in e['points']], color='#e84393', linewidth=1.6)
    for (i, v), label in zip(e['points'], e['labels']):
        if label:
            ax.annotate(label, (dates.iloc[i], v), textcoords='offset points', xytext=(0, 6), ha='center',
                        color='#e84393', fontsize=8)
    (ia, va), (ib, vb) = e['neck']
    neck = lambda i: va + (vb - va) * (i - ia) / (ib - ia) if ib != ia else va
    ax.plot([dates.iloc[ia], dates.iloc[t]], [neck(ia), neck(t)], color='#e84393', linestyle='--', linewidth=1)
    ax.axvline(dates.iloc[t], color='#888888', linewidth=0.8)
    ax.scatter([dates.iloc[t]], [e['price']], marker='*', s=140, color='#e84393', zorder=5)
    ax.axhline(e['target'], color='#1e8449', linestyle=':', linewidth=1)
    ax.axvspan(dates.iloc[t], dates.iloc[last], color='#f2f2f2', zorder=0)
    ax.set_title(f"{number}. {name} – {e['pattern']}, breakout {e['direction']} on {e['date']:%d/%m/%Y}\n"
                 f"after 20 days {e['ret20']:+.1f} %, after 60 days {e['ret60']:+.1f} % (in breakout direction) · "
                 f"{'target reached' if e['outcome'] == 'target' else 'pattern failed (stop)' if e['outcome'] == 'stop' else 'neither target nor stop'}",
                 fontsize=9)
    ax.text(0.01, 0.02, 'pink: pattern and neckline · star: breakout · green dotted: target · grey area: the 60 days after',
            transform=ax.transAxes, fontsize=7, color='#888888')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    safe = ''.join(c for c in name if c.isalnum())
    fig.savefig(os.path.join(OUT, f"{number:02d}_{safe}_{e['pattern'].replace(' ', '_')}.png"), dpi=110)
    plt.close(fig)
print(f"\n{len(picked)} charts saved in {OUT}")
