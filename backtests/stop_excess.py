"""Backtest (written down 25/12/2026 before running, docs/dev/backtesting.md "Why the loss can be larger than planned"): where the
part of a loss beyond the planned loss comes from, and what would make it smaller. Not part of the program.
Run: python backtests/stop_excess.py"""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import COSTS, RESULTS, simulate_trade
from entry_rules import COLUMNS, HORIZON, MIN_STOP, WAIT, facts
from entry_rules_more import allowed

MEASURES = {'today: close, sold at the next open': {}, 'stop order at the exchange': {'order': 0.},
            'today + emergency order 0.5 below': {'order': .5}, 'today + emergency order 0.25 below': {'order': .25},
            'size for a stop of at least 10 %': {'floor': .10}, 'two thirds of the size': {'share': 2 / 3}}


def sale(df, t, stop, days, order=None):
    """(result in %, how, day of the break): the daily close below `stop` sells at the next open; an order at the exchange
    `order` planned losses below the stop sells during the day (0 = at the stop itself)."""
    o, low, close = (df[c].to_numpy(float) for c in ('PriceOpen', 'PriceLow', 'Price'))
    entry, end = o[t + 1], t + days
    level = None if order is None else stop - order * (entry - stop)
    price, how, out = close[end], 'time', end
    for day in range(t + 1, end + 1):
        if level is not None and low[day] <= level:
            price, how, out = (o[day] if day > t + 1 and o[day] <= level else level), 'order', day
            break
        if close[day] < stop:
            price, how, out = o[day + 1], 'close', day + 1
            break
    paid = df['DividendEUR'].to_numpy(float)[t + 1:out + 1].sum()
    return ((price + paid) / entry - 1) * 100 - COSTS, how, out - 1 if how == 'close' else out


def one(job):
    number, name, df = job
    rows, n, out = facts(df), len(df), []
    chance = np.random.default_rng([1, number])
    quarters = pd.PeriodIndex(df['Date'], freq='Q')
    o, close = df['PriceOpen'].to_numpy(float), df['Price'].to_numpy(float)
    for quarter in quarters[311:].unique():
        days = [t for t in range(311, n - HORIZON - 3) if quarters[t] == quarter and rows[t]['fall']]
        if not days:
            continue
        start = int(chance.choice(days))
        for way in ('C first recovery', 'low, 2:1'):
            t = next((t for t in range(start, start + WAIT + 1) if allowed(rows[t], way)), None)
            if t is None or o[t + 1] <= rows[t]['stop']:
                continue
            stop, entry, left = rows[t]['stop'], o[t + 1], start + HORIZON - t
            distance = 1 - stop / entry
            line = {'way': way, 'stock': name, 'date': df['Date'].iloc[t], 'distance': distance}
            for measure, how in MEASURES.items():
                result, kind, day = sale(df, t, stop, left, how.get('order'))
                line[measure] = result / 100 / max(distance, how.get('floor', MIN_STOP)) * how.get('share', 1)
                if not how:
                    line.update({'how': kind, 'size': 1 / max(distance, MIN_STOP)})
                    known = simulate_trade(df, t, stop=stop, max_days=left, skip_invalid=True)
                    assert abs(known['ret'] + known['div'] - result) < 1e-6, (name, t)
                    if kind == 'close':
                        line.update({'gap': max(0, stop - o[day]) / entry, 'day': (min(o[day], stop) - close[day]) / entry,
                                     'night': (close[day] - o[day + 1]) / entry, 'sold': df['Date'].iloc[day + 1]})
                elif how.get('order') == 0:
                    known = simulate_trade(df, t, stop=stop, max_days=left, skip_invalid=True, stop_type='stop_market')
                    assert abs(known['ret'] + known['div'] - result) < 1e-6, (name, t, 'order')
            out.append(line)
    return out


def main():
    found = {}
    for universe in ('neutral', 'fresh_fx'):
        with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
            data = pickle.load(file)
        jobs = []
        for number, (ticker, (_name, df)) in enumerate(sorted(data.items())):
            if all(c in df for c in COLUMNS):
                df = df[COLUMNS].dropna().reset_index(drop=True)
                if len(df) >= 600:
                    jobs.append((number, ticker, df))
        with ProcessPoolExecutor(8) as pool:
            found[universe] = pd.DataFrame([row for part in pool.map(one, jobs) for row in part])
    base = next(iter(MEASURES))
    for way in ('C first recovery', 'low, 2:1'):
        for universe, frame in found.items():
            x = frame[frame['way'] == way]
            loss, stopped = -x[base], x[x['how'] == 'close']
            print(f'\n== {way}, {universe}: {len(x)} purchases, sold at the stop {len(stopped)} ({len(stopped) / len(x):.0%})')
            print('  loss above the plan by more than', ', '.join(f'{k:.0%}: {(loss > 1 + k).mean():.1%} of all' for k in (0, .05, .25, .5, 1)))
            print(f'  largest loss {loss.max():.2f} R, 2nd to 5th {np.sort(loss)[-5:-1][::-1].round(2)}')
            for label, part in (('all sales at the stop', stopped), ('the worst 5 % of the purchases', x[loss >= loss.nlargest(len(x) // 20).min()])):
                part = part[part['how'] == 'close']
                total = {k: (part[k] * part['size']).mean() for k in ('gap', 'day', 'night')}
                total['costs'] = (COSTS / 100 * part['size']).mean()
                whole = sum(total.values())
                print(f'  {label} ({len(part)}): beyond the plan {whole:.2f} R =', ', '.join(f'{k} {v:.2f} ({v / whole:.0%})' for k, v in total.items()),
                      f'| stop distance median {part["distance"].median():.1%}, loss {-part[base].mean():.2f} R')
            print(pd.DataFrame([{'measure': m, 'mean R': x[m].mean(), 'worst 5 %': x[m].nsmallest(len(x) // 20).mean(), 'largest loss': x[m].min(),
                                 'above plan +5 %': (x[m] < -1.05).mean() * 100, 'lost %': (x[m] < 0).mean() * 100} for m in MEASURES]).round(2).to_string(index=False))


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    main()
