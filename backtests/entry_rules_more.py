"""Backtest, extension of entry_rules.py (written down 25/12/2026 before running, docs/dev/backtesting.md "Which entry rule protects
and which only prevents purchases", "Extension"). Not part of the program.
Run: python backtests/entry_rules_more.py check | coin | real"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import entry_rules as er
from common import RESULTS, benchmark_curve, simulate_trade
from entry_rules import COLUMNS, HORIZON, MIN_STOP, STEP, WAIT, blocks, facts, in_steps, interval
from phase_signals import coin_flip

LIMITS = (0, 1, 1.5, 2)
WAYS = [f'{"breakout" if out else "low"}, {f"{limit}:1" if limit else "no ratio"}' for out in (True, False) for limit in LIMITS]
WAYS += ['C first recovery', 'T retest', 'E in steps', 'C half', 'N at once']
RULES = ('confirmed low', 'breakout', 'near stop', 'ratio 1', 'ratio 1.5', 'ratio 2', 'first recovery', 'retest')


def allowed(row, way):
    if way == 'N at once':
        return True
    if not (row['fall'] and row['confirmed low'] and row['near stop']):
        return False
    if way[0] in 'CT':
        return row['first recovery' if way[0] == 'C' else 'retest']
    limit = LIMITS[WAYS.index(way) % 4]
    return (row['breakout'] or not way.startswith('breakout')) and row['ratio value'] >= limit - (.05 if limit else 0)


def purchase(df, t, stop, days, etf):
    trade = simulate_trade(df, t, stop=stop, max_days=days, skip_invalid=True)
    if trade is None or 'skipped' in trade:
        return None
    amount = 1 / max(1 - stop / trade['entry'], MIN_STOP) / 100
    result = trade['ret'] + trade['div']
    world = 0. if etf is None else (etf[trade['exit_t']] / etf[trade['entry_t']] - 1) * 100
    return {'R': result * amount, '%': result, 'worst R': trade['worst'] * amount, 'worst %': trade['worst'],
            'against ETF': (result - world) * amount, 'stopped': trade['exit'] == 'stop', 'amount': amount * 100}


def one(job):
    number, name, df, calendar, etf = job
    rows, n, dates = facts(df), len(df), df['Date'].to_numpy()
    etf = None if etf is None else etf.reindex(df['Date'], method='ffill').to_numpy(float)
    panel, cases, waits = [], [], []
    for t in range(311, n):
        if dates[t] in calendar and rows[t]['fall']:
            got = purchase(df, t, rows[t]['stop'], HORIZON, etf)
            if got:
                panel.append({'date': dates[t], 'stock': name, 't': t, **rows[t], **got,
                              **{f'ratio {k}': rows[t]['ratio value'] >= k - .05 for k in LIMITS[1:]}})
    chance = np.random.default_rng([1, number])
    quarters = pd.PeriodIndex(df['Date'], freq='Q')
    for quarter in quarters[311:].unique():
        days = [t for t in range(311, n - HORIZON - 3) if quarters[t] == quarter and rows[t]['fall']]
        if not days:
            continue
        start = int(chance.choice(days))
        end = start + HORIZON
        head = {'date': dates[start], 'stock': name, 'change': (df['Price'].iloc[end] / df['Price'].iloc[start] - 1) * 100}
        nothing = {'R': 0., 'worst R': 0., 'against ETF': 0., 'bought': False}
        for way in WAYS:
            if way == 'E in steps':
                got = in_steps(df, rows, start, end)
                got = {'R': got[0], 'worst R': np.nan, 'against ETF': np.nan, 'stopped': got[2]} if got else None
            else:
                look = 'C first recovery' if way == 'C half' else way
                day = next((t for t in range(start, start + WAIT + 1) if allowed(rows[t], look)), None)
                got = purchase(df, day, rows[day]['stop'], end - day, etf) if day is not None else None
                if got and way == 'C half':
                    got.update({k: got[k] / 2 for k in ('R', 'worst R', 'against ETF')})
                if got:
                    got['waited'] = day - start
            cases.append({**head, 'way': way, **nothing, **({**got, 'bought': True} if got else {})})
        # the first day without and with each rule, the other base rules (fall, confirmed low, near stop) kept
        for rule in RULES:
            base = [t for t in range(start, start + WAIT + 1) if rows[t]['fall'] and (rows[t]['confirmed low'] or rule == 'confirmed low')
                    and (rows[t]['near stop'] or rule == 'near stop')]
            met = [t for t in base if (rows[t]['ratio value'] >= float(rule[6:]) - .05 if rule.startswith('ratio') else rows[t][rule])]
            if base:
                waits.append({'rule': rule, 'never': not met, 'extra': met[0] - base[0] if met else np.nan})
    return panel, cases, waits


def run(universe, seed=None):
    with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
        data = pickle.load(file)
    etf = None
    if not seed:
        etf = benchmark_curve('2016-12-01', '2026-12-20')
        etf.index = pd.to_datetime(etf.index).tz_localize(None).normalize()
    jobs = []
    for number, (ticker, (_name, df)) in enumerate(sorted(data.items())):
        if all(c in df for c in COLUMNS):
            df = df[COLUMNS].dropna().reset_index(drop=True)
            if len(df) >= 600:
                jobs.append((number, ticker, coin_flip(df, seed) if seed else df))
    calendar = set(np.unique(np.concatenate([df['Date'].to_numpy() for _, _, df in jobs]))[::STEP])
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(one, [(*job, calendar, etf) for job in jobs]))
    return [pd.DataFrame([row for part in parts for row in part[k]]) for k in range(3)]


def occasions(part):
    count = 0
    for _, group in part.groupby('stock'):
        count += 1 + int((group['t'].diff() > 60).sum())
    return count


def difference(part, rule):
    """Met minus not met, each against the others of the same day (rule 23), with the interval and both halves."""
    part = part[part.groupby('date')['stock'].transform('count') >= 5]
    met = part[rule].to_numpy(bool)
    if met.sum() < 20 or (~met).sum() < 20:
        return None
    v = (part['R'] - part.groupby('date')['R'].transform('mean')).to_numpy()
    block, early = blocks(part['date']).to_numpy(), (part['date'] < part['date'].sort_values().iloc[len(part) // 2]).to_numpy()
    low, high = interval(v[met], v[~met], block[met], block[~met])
    halves = [v[met & m].mean() - v[~met & m].mean() if (met & m).any() else np.nan for m in (early, ~early)]
    return {'met': met.sum(), 'diff R': v[met].mean() - v[~met].mean(), 'half 1': halves[0], 'half 2': halves[1], 'from': low, 'to': high}


def rules(panel, waits):
    out, effect = [], []
    for rule in RULES:
        part = panel if rule == 'confirmed low' else panel[panel['confirmed low']]
        met = part[rule].astype(bool)
        yes, no = part[met], part[~met]
        w = waits[waits['rule'] == rule]
        out.append({'rule': rule, 'refused': len(no), 'refused %': len(no) / len(part) * 100, 'of them lost': (no['R'] < 0).sum(),
                    'of them won': (no['R'] >= 0).sum(), 'lost % accepted': (yes['R'] < 0).mean() * 100,
                    'lost % refused': (no['R'] < 0).mean() * 100, 'occasions': occasions(yes), 'half-years': blocks(yes['date']).nunique(),
                    'wait days': w['extra'].mean(), 'never %': w['never'].mean() * 100})
        effect.append({'rule': rule, **(difference(part, rule) or {}), 'R accepted': yes['R'].mean(), 'R refused': no['R'].mean(),
                       'worst R acc': yes['worst R'].mean(), 'worst R ref': no['worst R'].mean(), 'worst % acc': yes['worst %'].mean(),
                       'worst % ref': no['worst %'].mean()})
    return pd.DataFrame(out).round(1), pd.DataFrame(effect).round(2)


def ways(cases):
    out = []
    n_block = blocks(cases[cases['way'] == WAYS[0]]['date']).to_numpy()
    for way in WAYS:
        x = cases[cases['way'] == way].reset_index(drop=True)
        zero = np.zeros(len(x))
        got = x[x['bought']]
        low, high = interval(x['R'].to_numpy(), zero, n_block, n_block)
        line = {'way': way, 'cases': len(x), 'bought': len(got), 'bought %': len(got) / len(x) * 100, 'waited': got['waited'].mean() if 'waited' in got else np.nan,
                'R per case': x['R'].mean(), 'from': low, 'to': high, 'R per purchase': got['R'].mean(), 'lost %': (got['R'] < 0).mean() * 100,
                'worst point R': got['worst R'].mean(), 'worst 5 % R': x['R'].nsmallest(len(x) // 20).mean()}
        if x['against ETF'].abs().sum() > 0 and x['against ETF'].notna().all():
            low, high = interval(x['against ETF'].to_numpy(), zero, n_block, n_block)
            line.update({'against ETF': x['against ETF'].mean(), 'ETF from': low, 'ETF to': high})
        line['gain / worst'] = -line['R per case'] / line['worst 5 % R'] if line['worst 5 % R'] else np.nan
        out.append(line)
    return pd.DataFrame(out).round(2)


def phase_tables(panel):
    parts = []
    for name in ('search', 'test1', 'test2'):
        with open(os.path.join(RESULTS, 'phase_signals', f'panel_real_{name}.pkl'), 'rb') as file:
            parts.append(pickle.load(file)[['asset', 'date', 'phase', 'above200']])
    phases = pd.concat(parts).drop_duplicates(['asset', 'date'])
    joined = panel.merge(phases, left_on=['stock', 'date'], right_on=['asset', 'date'])
    out = []
    for label, chosen in (('rising', joined['phase'] == 1), ('sideways', joined['phase'] == 0), ('falling', joined['phase'] == -1),
                          ('above SMA200', joined['above200'].astype(bool)), ('below SMA200', ~joined['above200'].astype(bool))):
        for rule in RULES:
            part = joined[chosen] if rule == 'confirmed low' else joined[chosen & joined['confirmed low']]
            found = difference(part, rule)
            if found:
                out.append({'state': label, 'rule': rule, 'days': len(part), 'mean R': part['R'].mean(), **found})
    return len(joined), pd.DataFrame(out).round(2)


def report(title, universe, seed=None):
    panel, cases, waits = run(universe, seed)
    print(f'\n===== {title} {universe}: {cases["stock"].nunique()} stocks, {len(panel)} evenings in a fall')
    for table in (*rules(panel, waits), ways(cases)):
        print(table.to_string(index=False))
    if not seed:
        panel.to_pickle(os.path.join(RESULTS, f'entry_more_panel_{universe}.pkl'))
        cases.to_pickle(os.path.join(RESULTS, f'entry_more_cases_{universe}.pkl'))
    return panel


def check():
    """The first count once more: grouping of the days, and the same results as entry_rules.py for the ways both have."""
    with open(os.path.join(RESULTS, 'prices_neutral_v3.pkl'), 'rb') as file:
        data = pickle.load(file)
    names = sorted(data)[::5]
    found = []
    for name in names:
        df = data[name][1][COLUMNS].dropna().reset_index(drop=True)
        for t, row in enumerate(facts(df)):
            if row and t >= len(df) - 750:
                found.append((name, t, allowed(row, WAYS[0]), allowed(row, WAYS[3])))
    years = len(found) / 252
    for column, label in ((2, 'breakout, near stop'), (3, 'the same with 2:1')):
        line = []
        for gap in (1, 5, 20, 60):
            count, last = 0, {}
            for row in found:
                if row[column]:
                    count += row[1] - last.get(row[0], -999) > gap
                    last[row[0]] = row[1]
            line.append(f'{gap} days: {count / years:.2f}')
        print(f'{label}, occasions per stock and year ({len(names)} stocks), a new one after a gap of', ', '.join(line))
    old = pd.read_pickle(os.path.join(RESULTS, 'entry_rules_cases_neutral.pkl'))
    new = pd.read_pickle(os.path.join(RESULTS, 'entry_more_cases_neutral.pkl')) if os.path.exists(
        os.path.join(RESULTS, 'entry_more_cases_neutral.pkl')) else None
    if new is not None:
        for a, b in (('N', 'N at once'), ('A-ratio', WAYS[0]), ('C', 'C first recovery'), ('T', 'T retest'), ('E', 'E in steps')):
            print(a, 'the same as before:', np.allclose(old[old['way'] == a]['R'], new[new['way'] == b]['R']))


if __name__ == '__main__':
    pd.set_option('display.width', 260)
    pd.set_option('display.max_columns', 40)
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'coin':
        for s in (11, 12):
            report(f'coin-flip prices, seed {s},', 'neutral', s)
    else:
        found = [report('real prices,', universe) for universe in ('neutral', 'fresh_fx')]
        for label, panel in (('neutral', found[0]), ('fresh_fx', found[1])):
            count, table = phase_tables(panel)
            print(f'\n-- phases, described only, {label}: {count} evenings')
            print(table.to_string(index=False))
