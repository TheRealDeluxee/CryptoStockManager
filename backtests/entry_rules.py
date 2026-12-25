"""Backtest (written down 25/12/2026 before running, docs/dev/backtesting.md "Which entry rule protects and which only
prevents purchases"): what each entry rule of the profile "balanced" costs and saves. Price files of 20/12/2026, no download.
Not part of the program.
Run: python backtests/entry_rules.py check | coin | real"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, atr, simulate_trade   # noqa: E402
from phase_signals import coin_flip   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

HORIZON, SHOWN, WAIT, STEP, MIN_STOP = 120, (60, 250), 60, 10, 0.05
COLUMNS = ['Date', 'Price', 'PriceHigh', 'PriceLow', 'PriceOpen', 'DividendEUR']
RULES = ('confirmed low', 'fall', 'breakout', 'near stop', 'ratio', 'first recovery')
WAYS = ('N', 'A', 'A-ratio', 'A-breakout', 'A-near stop', 'A-low', 'C', 'T', 'TR', 'E')


def facts(df):
    """The rules of every evening, each from the days up to it."""
    p, ranges = df['Price'].to_numpy(float), atr(df)
    n, sma7 = len(p), pd.Series(p).rolling(7).mean().to_numpy()
    zone = [func.support_resistance(df.iloc[t - 249:t + 1])[0] if t >= 249 else None for t in range(n)]
    rows = []
    broken = []   # (day, top of the zone)
    for t in range(n):
        if t < 311:
            if t >= 250 and zone[t - 1] and p[t - 1] <= zone[t - 1]['high'] < p[t]:
                broken.append((t, zone[t - 1]['high']))
            rows.append(None)
            continue
        if zone[t - 1] and p[t - 1] <= zone[t - 1]['high'] < p[t]:
            broken.append((t, zone[t - 1]['high']))
        bottom = t - 59 + int(np.argmin(p[t - 59:t + 1]))
        lows = [i for i in range(t - 30, t - 4) if p[i] == p[i - 5:i + 6].min() and p[i:t + 1].min() == p[i]]
        low = lows[-1] if lows else None
        stop = p[low if lows else bottom] - ranges[t]
        distance = 1 - stop / p[t]
        room = zone[t]['center'] / p[t] - 1 if zone[t] else np.inf
        rows.append({'fall': 1 - p[bottom] / p[max(0, bottom - 250):bottom + 1].max() >= .20, 'confirmed low': bool(lows),
                     'low': p[low] if lows else np.nan, 'bottom': p[bottom], 'stop': stop, 'distance': distance, 'near stop': distance <= .15,
                     'above bottom': p[t] / p[bottom] - 1, 'ratio': room >= 2 * distance, 'ratio value': room / distance,
                     'breakout': any(t - d <= 4 and p[t] > top for d, top in broken[-6:]),
                     'first recovery': bool(lows) and p[t] >= p[low] + 1.5 * ranges[t] and sma7[t] > sma7[t - 1],
                     'retest': any(1 <= t - d <= 20 and df['PriceLow'].iloc[t] <= top < p[t] for d, top in broken[-21:])})
    return rows


def bought(df, t, stop, days):
    """(R, %, stopped) of one purchase after the evening t; None without enough days or below the stop."""
    trade = simulate_trade(df, t, stop=stop, max_days=days, skip_invalid=True)
    if trade is None or 'skipped' in trade:
        return None
    result = trade['ret'] + trade['div']
    return result / 100 / max(1 - stop / trade['entry'], MIN_STOP), result, trade['exit'] == 'stop'


def in_steps(df, rows, start, end):
    """E: 25 % of the planned loss at C, 50 % at a breakout, 25 % at a retest or a higher low; one stop that only rises."""
    p, opens = df['Price'].to_numpy(float), df['PriceOpen'].to_numpy(float)
    dividend = df['DividendEUR'].to_numpy(float)
    parts, stop, first_low, total, percent, used = {}, None, None, 0.0, 0.0, 0.0
    for t in range(start, end + 1):
        if parts and p[t] < stop:   # sold at the next open
            for entry, amount, day in parts.values():
                gain = opens[t + 1] / entry - 1 - .002 + dividend[day:t + 2].sum() / entry
                total, percent, used = total + amount * gain, percent + amount * gain, used + amount
            return total, percent / used * 100, True, used
        row = rows[t]
        if t - start > WAIT or t + 1 >= end:
            continue
        ok = row['fall'] and row['confirmed low'] and row['near stop']
        wanted = [('low', .25, ok and row['first recovery']), ('breakout', .50, ok and row['breakout']),
                  ('more', .25, ok and bool(parts) and (row['retest'] or row['low'] > first_low))]
        for name, share, now in wanted:
            if now and name not in parts:
                stop = row['stop'] if stop is None else max(stop, row['stop'])
                entry = opens[t + 1]
                if entry <= stop:
                    continue
                first_low = row['low'] if first_low is None else first_low
                parts[name] = (entry, share / max(1 - stop / entry, MIN_STOP), t + 1)
    if not parts:
        return None
    for entry, amount, day in parts.values():
        gain = p[end] / entry - 1 - .002 + dividend[day:end + 1].sum() / entry
        total, percent, used = total + amount * gain, percent + amount * gain, used + amount
    return total, percent / used * 100, False, used


def conditions(row):
    f, low, near, ratio, out = (row[k] for k in ('fall', 'confirmed low', 'near stop', 'ratio', 'breakout'))
    return {'N': True, 'A': f and low and near and ratio and out, 'A-ratio': f and low and near and out,
            'A-breakout': f and low and near and ratio, 'A-near stop': f and low and ratio and out,
            'A-low': f and near and ratio and out, 'C': f and low and near and row['first recovery'],
            'T': f and low and near and row['retest'], 'TR': f and low and near and ratio and row['retest']}


def one(job):
    number, name, df, calendar = job
    rows, n, dates = facts(df), len(df), df['Date'].to_numpy()
    panel, cases = [], []
    for t in range(311, n):
        if dates[t] in calendar:
            row = rows[t]
            line = {'date': dates[t], 'stock': name, **row}
            for days in (HORIZON, *SHOWN):
                got = bought(df, t, row['stop'], days)
                line.update({f'R{days}': got[0] if got else np.nan, f'%{days}': got[1] if got else np.nan,
                             f'stopped{days}': got[2] if got else np.nan})
            panel.append(line)
    chance = np.random.default_rng([1, number])
    quarters = pd.PeriodIndex(df['Date'], freq='Q')
    for quarter in quarters[311:].unique():
        days = [t for t in range(311, n - HORIZON - 3) if quarters[t] == quarter and rows[t]['fall']]
        if not days:
            continue
        start = int(chance.choice(days))
        end = start + HORIZON
        change = (df['Price'].iloc[end] / df['Price'].iloc[start] - 1) * 100
        for way in WAYS:
            line = {'date': dates[start], 'stock': name, 'way': way, 'change': change, 'bought': False, 'R': 0., '%': np.nan,
                    'stopped': False, 'waited': np.nan}
            if way == 'E':
                got, day = in_steps(df, rows, start, end), None
            else:
                day = next((t for t in range(start, start + WAIT + 1) if conditions(rows[t])[way]), None)
                got = bought(df, day, rows[day]['stop'], end - day) if day is not None else None
            if got:
                line.update({'bought': True, 'R': got[0], '%': got[1], 'stopped': got[2],
                             'waited': day - start if day is not None else np.nan})
            cases.append(line)
    return panel, cases


def run(universe, seed=None):
    with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
        data = pickle.load(file)
    jobs = []
    for number, (ticker, (_name, df)) in enumerate(sorted(data.items())):
        if not all(c in df for c in COLUMNS):
            continue
        df = df[COLUMNS].dropna().reset_index(drop=True)
        if len(df) >= 600:
            jobs.append((number, ticker, coin_flip(df, seed) if seed else df))
    calendar = set(np.unique(np.concatenate([df['Date'].to_numpy() for _, _, df in jobs]))[::STEP])
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(one, [(*job, calendar) for job in jobs]))
    return (len(jobs), pd.DataFrame([r for a, _ in parts for r in a]), pd.DataFrame([r for _, b in parts for r in b]))


def blocks(dates):
    dates = pd.to_datetime(dates)
    return dates.dt.year * 2 + (dates.dt.month > 6)


def interval(first, second, first_block, second_block):
    """95 % interval of mean(first) - mean(second), half-years drawn with replacement."""
    names = np.unique(np.r_[first_block, second_block])
    sums = np.array([[first[first_block == b].sum(), (first_block == b).sum(), second[second_block == b].sum(),
                      (second_block == b).sum()] for b in names])
    drawn = sums[np.random.default_rng(1).integers(0, len(names), (2000, len(names)))].sum(axis=1)
    with np.errstate(all='ignore'):
        values = drawn[:, 0] / drawn[:, 1] - drawn[:, 2] / drawn[:, 3]
    return np.nanpercentile(values, [2.5, 97.5])


def rule_table(panel, days=HORIZON):
    panel = panel.dropna(subset=[f'R{days}'])
    middle = panel['date'].sort_values().iloc[len(panel) // 2]
    out = []
    for rule in RULES:
        part = panel if rule == 'fall' else panel[panel['fall']]
        part = part if rule in ('fall', 'confirmed low') else part[part['confirmed low']]
        part = part[part.groupby('date')['stock'].transform('count') >= 5]
        values = part[f'R{days}'] - part.groupby('date')[f'R{days}'].transform('mean')
        met, block = part[rule].to_numpy(bool), blocks(part['date']).to_numpy()
        v, early = values.to_numpy(), (part['date'] < middle).to_numpy()
        diff = [v[met & m].mean() - v[~met & m].mean() if (met & m).any() else np.nan for m in (early | True, early, ~early)]
        low, high = interval(v[met], v[~met], block[met], block[~met])
        verdict = ('protects' if min(diff[1:]) >= .10 and low > 0 else 'only prevents' if high < .10 else 'open')
        q = part[met], part[~met]
        out.append({'rule': rule, 'met': met.sum(), 'not met': (~met).sum(), 'refuses %': (~met).mean() * 100, 'diff R': diff[0],
                    'half 1': diff[1], 'half 2': diff[2], 'from': low, 'to': high, 'verdict': verdict,
                    **{f'{k} {w}': f(x) for k, f in (('% ', lambda x: x[f'%{days}'].mean()),
                       ('stopped', lambda x: x[f'stopped{days}'].astype(float).mean() * 100),
                       ('worst5', lambda x: x[f'%{days}'].nsmallest(max(1, len(x) // 20)).mean() if len(x) else np.nan))
                       for w, x in zip(('met', 'not'), q)}})
    return pd.DataFrame(out).round(2)


def way_table(cases):
    middle = cases['date'].sort_values().iloc[len(cases) // 2]
    out = []
    for way in WAYS:
        x = cases[cases['way'] == way]
        b, up, down = x[x['bought']], x[x['change'] >= 15], x[x['change'] <= -15]
        out.append({'way': way, 'cases': len(x), 'bought %': x['bought'].mean() * 100, 'R per case': x['R'].mean(),
                    'half 1': x[x['date'] < middle]['R'].mean(), 'half 2': x[x['date'] >= middle]['R'].mean(),
                    'R per purchase': b['R'].mean(), '% per purchase': b['%'].mean(), 'median %': b['%'].median(),
                    'stopped %': b['stopped'].mean() * 100, 'worst 5 % R': x['R'].nsmallest(len(x) // 20).mean(),
                    'waited': b['waited'].median(), 'rise missed %': (~up['bought']).mean() * 100,
                    'fall avoided %': (~down['bought']).mean() * 100})
    wide = cases.pivot_table(index=['date', 'stock'], columns='way', values='R')
    lines = []
    for one_way, other in (('E', 'C'), ('E', 'A-ratio'), ('E', 'N'), ('C', 'N'), ('A-ratio', 'N'), ('A', 'N')):
        d = wide[one_way] - wide[other]
        day = wide.index.get_level_values('date').to_series()
        block, early = blocks(day).to_numpy(), (day < middle).to_numpy()
        low, high = interval(d.to_numpy(), np.zeros(len(d)), block, block)
        lines.append({'pair': f'{one_way} minus {other}', 'R': d.mean(), 'half 1': d[early].mean(), 'half 2': d[~early].mean(),
                      'from': low, 'to': high})
    return pd.DataFrame(out).round(2), pd.DataFrame(lines).round(3)


def report(title, universe, seed=None):
    count, panel, cases = run(universe, seed)
    print(f'\n===== {title}: {count} stocks, {len(panel)} stock days, {cases["date"].min():%m/%Y}-{cases["date"].max():%m/%Y}')
    print(rule_table(panel).to_string(index=False))
    if not seed:
        for days in SHOWN:
            print(f'-- described only, {days} days'); print(rule_table(panel, days)[['rule', 'diff R', 'half 1', 'half 2', 'from', 'to']].to_string(index=False))
        panel.to_pickle(os.path.join(RESULTS, f'entry_rules_panel_{universe}.pkl'))
        cases.to_pickle(os.path.join(RESULTS, f'entry_rules_cases_{universe}.pkl'))
    for table in way_table(cases):
        print(table.to_string(index=False))


def check():
    """The function tests: no later price in a fact, the steps by hand, the two oddities of the first count."""
    with open(os.path.join(RESULTS, 'prices_neutral_v3.pkl'), 'rb') as file:
        data = pickle.load(file)
    count = days = 0
    q = []
    for number, (ticker, (_n, df)) in enumerate(sorted(data.items())[:12]):
        df = df[COLUMNS].dropna().reset_index(drop=True)
        rows = facts(df)
        for t in np.random.default_rng(number).integers(320, len(df) - 5, 6):
            cut = facts(df.iloc[:t + 1].reset_index(drop=True))[t]
            assert all(cut[k] == rows[t][k] or cut[k] != cut[k] for k in cut), (ticker, t)
            count += 1
        q += [r for r in rows[-750:] if r and r['fall'] and r['confirmed low'] and r['breakout']]
        days += 750
    print(count, 'evenings equal with the later prices cut off')
    q = pd.DataFrame(q)
    print(f'breakout days {len(q) / days:.1%}; above the 60-day bottom {q["above bottom"].median():.1%}, stop {q["distance"].median():.1%}; '
          f'a later, higher low carries the stop on {(q["low"] > q["bottom"] * 1.0001).mean():.0%} of them')
    base = {'fall': True, 'confirmed low': True, 'near stop': True, 'first recovery': False, 'breakout': False, 'retest': False,
            'low': 95., 'stop': 90.}
    df = pd.DataFrame({'Price': [100.] * 10 + [120.] * 5, 'PriceOpen': [100.] * 10 + [120.] * 5, 'DividendEUR': 0.})
    rows = [dict(base) for _ in range(15)]
    rows[1]['first recovery'] = True
    got = in_steps(df, rows, 0, 13)
    assert abs(got[0] - .25 / .10 * (.20 - .002)) < 1e-9, got
    rows[3]['breakout'] = True
    got = in_steps(df, rows, 0, 13)
    assert abs(got[0] - .75 / .10 * (.20 - .002)) < 1e-9, got
    df.loc[6:, ['Price', 'PriceOpen']] = 89.
    got = in_steps(df, rows, 0, 13)
    assert got[2] and abs(got[0] + .75 / .10 * (.11 + .002)) < 1e-9, got
    print('steps by hand: right')


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    what = sys.argv[1]
    if what == 'check':
        check()
    elif what == 'coin':
        for s in (11, 12):
            report(f'coin-flip prices, seed {s}', 'neutral', s)
    elif what == 'real':
        report('real prices', 'neutral')
