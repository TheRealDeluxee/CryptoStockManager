"""Backtest: pull-back to the 200-day and the 200-week average (the "Nvidia idea"). Not part of the program; method: docs/dev/backtesting.md.
Signals (only the first day of a touch, no new signal for 20 days):
  D-up      200-day average rising (vs. 20 days ago), the price was at least 10 % above it within the last 60
            days, today's close between -3 % and +2 % of the average
  D-up-turn the same, then the first day within 10 days on which the 12-day average turns up (price still
            between -5 % and +5 % of the 200-day average)
  D-down    control: the same touch, but the 200-day average is falling
  W-up      weekly closes: 200-week average rising (vs. 13 weeks ago), the price was at least 20 % above it
            within the last 26 weeks, the weekly close between -5 % and +3 % of the average
Result after 20 and 60 trading days compared with an average day of the same asset. Example charts in
backtests/results/sma200_backtest/."""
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
OUT = os.path.join(RESULTS, 'sma200_backtest')
os.makedirs(OUT, exist_ok=True)

assets = cl.read_assets()
todo = [(name, 'stock', symbol.upper()) for (t, symbol), name in assets.items() if t == 'stock']
todo += [(name, 'crypto', func.YAHOO_CRYPTO[symbol]) for (t, symbol), name in assets.items()
         if t == 'crypto' and symbol in func.YAHOO_CRYPTO]

events, base, frames = [], {}, {}
start = time.time()
for name, kind, ticker in todo:
    try:
        # prices in the currency of the exchange (only % changes count; old EUR rates are missing)
        hist = func.yf.Ticker(ticker).history(period='max', auto_adjust=True, timeout=30)
    except Exception as error:
        print(f"skip {ticker}: {error}", flush=True)
        continue
    if hist is None or len(hist) < 400:
        print(f"skip {ticker}: too short", flush=True)
        continue
    dates = pd.to_datetime(hist.index).tz_localize(None).normalize()
    price = pd.Series(hist['Close'].to_numpy(float), index=dates).dropna().groupby(level=0).last()
    frames[ticker] = (name, kind, price)
    p = price.to_numpy()
    n = len(p)
    r20 = p[20:] / p[:-20] - 1
    r60 = p[60:] / p[:-60] - 1
    base[ticker] = ((r20 > 0).mean(), r20.mean() * 100, (r60 > 0).mean(), r60.mean() * 100)
    sma = price.rolling(200).mean().to_numpy()
    ema = price.ewm(span=12, adjust=False).mean().to_numpy()

    def add(variant, t):
        if t + 60 >= n:
            return
        events.append({'ticker': ticker, 'name': name, 'kind': kind, 'variant': variant, 't': t,
                       'date': price.index[t].date(), 'gap': (p[t] / sma[t] - 1) * 100 if np.isfinite(sma[t]) else np.nan,
                       'ret20': (p[t + 20] / p[t] - 1) * 100, 'ret60': (p[t + 60] / p[t] - 1) * 100})

    last = {'D-up': -99, 'D-down': -99, 'D-up-turn': -99}
    for t in range(260, n - 60):
        if not np.isfinite(sma[t]) or not np.isfinite(sma[t - 20]):
            continue
        touch = -3 <= (p[t] / sma[t] - 1) * 100 <= 2
        touched_before = any(-3 <= (p[k] / sma[k] - 1) * 100 <= 2 for k in range(t - 10, t))
        if not touch or touched_before:
            continue
        was_above = (p[t - 60:t] / sma[t - 60:t]).max() >= 1.10
        if not was_above:
            continue
        rising = sma[t] > sma[t - 20]
        variant = 'D-up' if rising else 'D-down'
        if t - last[variant] >= 20:
            add(variant, t)
            last[variant] = t
        if rising and t - last['D-up-turn'] >= 20:
            for k in range(t, min(t + 10, n - 61)):
                if ema[k] > ema[k - 1] <= ema[k - 2] and -5 <= (p[k] / sma[k] - 1) * 100 <= 5:
                    add('D-up-turn', k)
                    last['D-up-turn'] = k
                    break
    # weekly: Friday closes, the signal on the last trading day of that week
    weekly = price.resample('W-FRI').last().dropna()
    wsma = weekly.rolling(200).mean()
    wp = weekly.to_numpy()
    ws = wsma.to_numpy()
    last_w = -99
    for w in range(213, len(weekly)):
        if not np.isfinite(ws[w]) or not np.isfinite(ws[w - 13]) or ws[w] <= ws[w - 13]:
            continue
        gap = (wp[w] / ws[w] - 1) * 100
        if not -5 <= gap <= 3 or (wp[w - 26:w] / ws[w - 26:w]).max() < 1.20 or w - last_w < 26:
            continue
        t = int(price.index.searchsorted(weekly.index[w], side='right')) - 1
        add('W-up', t)
        events[-1]['gap'] = gap if events and events[-1]['t'] == t else np.nan
        last_w = w
    print(f"{ticker}: {sum(1 for e in events if e['ticker'] == ticker)} signals ({time.time() - start:.0f} s)", flush=True)

ev = pd.DataFrame(events)
ev.to_csv(os.path.join(OUT, 'events.csv'), index=False, sep=';')


def summary(group):
    b = [base[t] for t in group.ticker]
    return pd.Series({'n': len(group), 'assets': group.ticker.nunique(),
                      'up20': (group.ret20 > 0).mean() * 100, 'normal20': np.mean([x[0] for x in b]) * 100,
                      'avg20': group.ret20.mean(), 'normal_avg20': np.mean([x[1] for x in b]),
                      'median20': group.ret20.median(),
                      'up60': (group.ret60 > 0).mean() * 100, 'normal60': np.mean([x[2] for x in b]) * 100,
                      'avg60': group.ret60.mean(), 'normal_avg60': np.mean([x[3] for x in b]),
                      'median60': group.ret60.median(),
                      'assets_better60': np.mean([g.ret60.mean() > base[t][3] for t, g in group.groupby('ticker')]) * 100})


pd.set_option('display.width', 220)
print('\n== by variant ==')
print(ev.groupby(['variant', 'kind'])[list(ev.columns)].apply(summary).round(1).to_string())
print('\n== D-up by period ==')
ev['period'] = pd.cut(pd.to_datetime(ev['date']).dt.year, [0, 2012, 2019, 2022, 2030], labels=['-2012', '2013-19', '2020-22', '2023-'])
print(ev[ev.variant == 'D-up'].groupby('period', observed=True)[list(ev.columns)].apply(summary).round(1).to_string())

# 12 example charts: D-up and W-up, newest first, different assets
picked, used = [], set()
for variant, count in (('D-up', 8), ('W-up', 4)):
    for e in ev[ev.variant == variant].sort_values('date', ascending=False).to_dict('records'):
        if e['ticker'] in used:
            continue
        picked.append(e)
        used.add(e['ticker'])
        if sum(1 for x in picked if x['variant'] == variant) >= count:
            break
for number, e in enumerate(picked, 1):
    name, kind, price = frames[e['ticker']]
    t = e['t']
    weekly = e['variant'] == 'W-up'
    first = max(0, t - (750 if weekly else 250))
    end = min(len(price) - 1, t + (130 if weekly else 60))
    window = price.iloc[first:end + 1]
    avg = (price.resample('W-FRI').last().rolling(200).mean() if weekly else price.rolling(200).mean())
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(window.index, window.to_numpy(), color='#222222', linewidth=1)
    a = avg[(avg.index >= window.index[0]) & (avg.index <= window.index[-1])]
    ax.plot(a.index, a.to_numpy(), color='#e67e22', linewidth=1.6)
    ax.scatter([price.index[t]], [price.iloc[t]], marker='*', s=160, color='#e84393', zorder=5)
    ax.axvspan(price.index[t], price.index[min(t + 60, len(price) - 1)], color='#f2f2f2', zorder=0)
    ax.set_title(f"{number}. {name} – pull-back to the rising {'200-week' if weekly else '200-day'} average on "
                 f"{e['date']:%d/%m/%Y} (gap {e['gap']:+.1f} %)\nafter 20 days {e['ret20']:+.1f} %, after 60 days "
                 f"{e['ret60']:+.1f} %", fontsize=9)
    ax.text(0.01, 0.02, f"orange: {'200-week' if weekly else '200-day'} average · star: signal · grey area: the 60 trading days after",
            transform=ax.transAxes, fontsize=7, color='#888888')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    safe = ''.join(c for c in name if c.isalnum())
    fig.savefig(os.path.join(OUT, f"{number:02d}_{safe}_{e['variant']}.png"), dpi=110)
    plt.close(fig)
print(f"\n{len(picked)} charts saved in {OUT}")
