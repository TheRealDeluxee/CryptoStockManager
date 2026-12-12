"""Backtest: Cross-EMA (12/26) with and without a sideways filter. Not part of the program; method: docs/dev/backtesting.md.
Filter 5 (efficiency): net change of the last 20 days / sum of all daily moves; below a limit = sideways.
Filter 4 (whipsaw counter): at least 2 crosses (any direction) in the 30 days before = sideways.
Combined: a cross is dropped when one of the two says sideways. Result after 20 and 60 trading days in the
direction of the cross (buy: up, sell: down) compared with an average day of the same asset.
Example charts of dropped crosses in backtests/results/ema_filter_backtest/."""
import os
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
OUT = os.path.join(RESULTS, 'ema_filter_backtest')
os.makedirs(OUT, exist_ok=True)

assets = cl.read_assets()
todo = [(name, 'stock', symbol.upper()) for (t, symbol), name in assets.items() if t == 'stock']
todo += [(name, 'crypto', func.YAHOO_CRYPTO[symbol]) for (t, symbol), name in assets.items()
         if t == 'crypto' and symbol in func.YAHOO_CRYPTO]

events, base, frames = [], {}, {}
start = time.time()
for name, kind, ticker in todo:
    try:
        hist = func.yf.Ticker(ticker).history(period='max', auto_adjust=True, timeout=30)
    except Exception as error:
        print(f"skip {ticker}: {error}", flush=True)
        continue
    if hist is None or len(hist) < 400:
        print(f"skip {ticker}: too short", flush=True)
        continue
    dates = pd.to_datetime(hist.index).tz_localize(None).normalize()
    price = pd.Series(hist['Close'].to_numpy(float), index=dates).dropna().groupby(level=0).last()
    p = price.to_numpy()
    n = len(p)
    frames[ticker] = (name, kind, price)
    r20 = p[20:] / p[:-20] - 1
    r60 = p[60:] / p[:-60] - 1
    base[ticker] = ((r20 > 0).mean(), r20.mean() * 100, (r60 > 0).mean(), r60.mean() * 100)
    fast = price.ewm(span=12, adjust=False).mean().to_numpy()
    slow = price.ewm(span=26, adjust=False).mean().to_numpy()
    above = fast > slow
    cross_days = [t for t in range(1, n) if above[t] != above[t - 1]]
    moves = np.abs(np.diff(p, prepend=p[0]))
    for t in cross_days:
        if t < 60 or t + 60 >= n:
            continue
        direction = 'buy' if above[t] else 'sell'
        er = abs(p[t] - p[t - 20]) / moves[t - 19:t + 1].sum() if moves[t - 19:t + 1].sum() else 0.0
        before = sum(1 for c in cross_days if t - 30 <= c < t)
        sign = 1 if direction == 'buy' else -1
        events.append({'ticker': ticker, 'name': name, 'kind': kind, 'direction': direction, 't': t,
                       'date': price.index[t].date(), 'er': er, 'crosses_before': before,
                       'ret20': (p[t + 20] / p[t] - 1) * 100 * sign, 'ret60': (p[t + 60] / p[t] - 1) * 100 * sign})
    print(f"{ticker}: {sum(1 for e in events if e['ticker'] == ticker)} crosses ({time.time() - start:.0f} s)", flush=True)

ev = pd.DataFrame(events)
ev.to_csv(os.path.join(OUT, 'events.csv'), index=False, sep=';')


def summary(group):
    if group.empty:
        return pd.Series(dtype=float)
    up = group.direction == 'buy'
    b20 = np.mean([base[t][0] if u else 1 - base[t][0] for t, u in zip(group.ticker, up)]) * 100
    b60 = np.mean([base[t][2] if u else 1 - base[t][2] for t, u in zip(group.ticker, up)]) * 100
    a20 = np.mean([base[t][1] * (1 if u else -1) for t, u in zip(group.ticker, up)])
    a60 = np.mean([base[t][3] * (1 if u else -1) for t, u in zip(group.ticker, up)])
    return pd.Series({'n': len(group), 'hit20': (group.ret20 > 0).mean() * 100, 'normal20': b20,
                      'avg20': group.ret20.mean(), 'normal_avg20': a20,
                      'hit60': (group.ret60 > 0).mean() * 100, 'normal60': b60,
                      'avg60': group.ret60.mean(), 'normal_avg60': a60})


pd.set_option('display.width', 220)
rows = []
for kind in ('stock', 'crypto'):
    for direction in ('sell', 'buy'):
        g = ev[(ev.kind == kind) & (ev.direction == direction)]
        for label, limit, count in (('no filter', None, None), ('ER<0.2', 0.2, None), ('ER<0.3', 0.3, None),
                                    ('2 crosses/30d', None, 2), ('ER<0.2 or 2x', 0.2, 2), ('ER<0.3 or 2x', 0.3, 2)):
            drop = pd.Series(False, index=g.index)
            if limit is not None:
                drop |= g.er < limit
            if count is not None:
                drop |= g.crosses_before >= count
            kept, dropped = g[~drop], g[drop]
            s = summary(kept)
            d = summary(dropped)
            rows.append({'kind': kind, 'cross': direction, 'filter': label, 'kept': int(s.get('n', 0)),
                         'hit20': s.get('hit20'), 'normal20': s.get('normal20'), 'avg20': s.get('avg20'),
                         'hit60': s.get('hit60'), 'normal60': s.get('normal60'), 'avg60': s.get('avg60'),
                         'normal_avg60': s.get('normal_avg60'),
                         'dropped': int(d.get('n', 0)), 'dropped_hit20': d.get('hit20'), 'dropped_avg20': d.get('avg20'),
                         'dropped_hit60': d.get('hit60'), 'dropped_avg60': d.get('avg60')})
table = pd.DataFrame(rows)
print(table.round(1).to_string(index=False))
table.round(2).to_csv(os.path.join(OUT, 'summary.csv'), index=False, sep=';')

# 8 example charts of crosses the combined filter (ER<0.3 or 2 crosses) would drop, newest first
drop_all = ev[(ev.er < 0.3) | (ev.crosses_before >= 2)].sort_values('date', ascending=False)
picked, used = [], set()
for e in drop_all.to_dict('records'):
    if e['ticker'] in used:
        continue
    picked.append(e)
    used.add(e['ticker'])
    if len(picked) >= 8:
        break
for number, e in enumerate(picked, 1):
    name, kind, price = frames[e['ticker']]
    t = e['t']
    first, last = max(0, t - 90), min(len(price) - 1, t + 60)
    window = price.iloc[first:last + 1]
    fast = price.ewm(span=12, adjust=False).mean().iloc[first:last + 1]
    slow = price.ewm(span=26, adjust=False).mean().iloc[first:last + 1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(window.index, window.to_numpy(), color='#222222', linewidth=1)
    ax.plot(fast.index, fast.to_numpy(), color='green', linestyle=':', linewidth=1.4)
    ax.plot(slow.index, slow.to_numpy(), color='red', linestyle=':', linewidth=1.4)
    ax.scatter([price.index[t]], [price.iloc[t]], marker='^' if e['direction'] == 'buy' else 'v', s=140,
               color='green' if e['direction'] == 'buy' else 'red', zorder=5)
    ax.axvspan(price.index[t], price.index[last], color='#f2f2f2', zorder=0)
    reason = ' and '.join(x for x in (f"efficiency {e['er']:.2f} < 0.3" if e['er'] < 0.3 else '',
                                      f"{e['crosses_before']} crosses in the 30 days before"
                                      if e['crosses_before'] >= 2 else '') if x)
    ax.set_title(f"{number}. {name} – {e['direction']} cross on {e['date']:%d/%m/%Y}, dropped: {reason}\n"
                 f"after 20 days {e['ret20']:+.1f} %, after 60 days {e['ret60']:+.1f} % (in the direction of the cross)",
                 fontsize=9)
    ax.text(0.01, 0.02, 'green dotted: 12-day average · red dotted: 26-day average · grey area: the 60 trading days after',
            transform=ax.transAxes, fontsize=7, color='#888888')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    safe = ''.join(c for c in name if c.isalnum())
    fig.savefig(os.path.join(OUT, f"{number:02d}_{safe}_{e['direction']}.png"), dpi=110)
    plt.close(fig)
print(f"\n{len(picked)} charts saved in {OUT}")
