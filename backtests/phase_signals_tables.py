"""The tables of the search part of backtests/phase_signals.py (rules: docs/dev/backtesting.md, "Phases, phase changes and
phase age with the alarms, chart patterns and situations"). The test parts are not read here, except by `band`.

    python backtests/phase_signals_tables.py real|coin [draws]     writes results/phase_signals/tables_<kind>/*.csv
    python backtests/phase_signals_tables.py band                  the band itself and what follows an alarm on the two test
                                                                   parts (counts only, no return; after the final test)

One file per question: the phases themselves, the phase alone, every signal by phase / by the days since a change / by the
kind of the last change / by the age of the phase, what stands around a change (hindsight, a description), what follows a
signal (counts), filters, other limits, a weighted model, the market (share of the stocks in a falling phase), risk.
`chance.csv` holds the shift test of every table (the best cell against the best cell of tables with moved results)."""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phase_signals as ps   # noqa: E402
import phase_signals_judge as j   # noqa: E402

AGES = {'1-14': (1, 14), '15-29': (15, 29), '30-59': (30, 59), '60-99': (60, 99), '100 (longer)': (100, 100)}
SINCE = {'0-5': (0, 5), '6-15': (6, 15), '16-40': (16, 40), '41+': (41, 100000)}
MARKETS = ('few falling (<20 %)', 'some falling (20-40 %)', 'many falling (40 %+)')
RANGES = ('calm (range < 85 % of usual)', 'usual range', 'wide (range > 115 % of usual)')
WINDOWS = {'20-11 before': (-20, -11), '10-1 before': (-10, -1), 'the evening': (0, 0), '1-10 after': (1, 10), '11-20 after': (11, 20)}


def plain(found):
    return {k: v for k, v in found.items() if not k.startswith('_')}


def groups_of(days):
    """Adds the groups the tables use and their comparisons (pooled over all stocks, on top of the stock's own ordinary day)."""
    since, age, fall = days['since_change'].to_numpy(), days['age'].to_numpy(), days['falling_share'].to_numpy()
    days['recent'] = np.select([since <= 5, since <= 15, since <= 40], ['0-5', '6-15', '16-40'], '41+')
    days['recent'] = days['recent'].where(np.isfinite(since), 'none yet')
    days['age_bin'] = np.select([age < 20, age < 60], ['young (1-19)', 'middle (20-59)'], 'old (60+)')
    days['kind10'] = np.where(since <= 10, days['last_from'].map(j.PHASE).astype(str) + ' -> ' + days['phase'].map(j.PHASE).astype(str),
                              'no change in 10 days')
    days['market'] = np.select([fall >= 40, fall >= 20], [MARKETS[2], MARKETS[1]], MARKETS[0])
    ratio = (days['atr_pct'] / days['usual_pct']).to_numpy()
    days['calm'] = np.select([ratio < 0.85, ratio < 1.15], [RANGES[0], RANGES[1]], RANGES[2])
    j.pooled_base(days, 'R', ['phase', 'recent'])
    j.pooled_base(days, 'G', ['phase', 'age_bin'])
    j.pooled_base(days, 'K', ['kind10'])
    j.pooled_base(days, 'M', ['market'])
    return days


def phases(days):
    """The band itself: how often each phase is the newest one, how old it is, how often and how late the label changes."""
    rows, years = [], len(days) / 252
    name = days['phase'].map(j.PHASE)

    def add(what, key, value):
        rows.append({'what': what, 'key': key, 'value': value})

    add('days', 'all', len(days))
    add('assets', 'all', days['asset'].nunique())
    add('first day', 'all', str(days['date'].min().date()))
    add('last day', 'all', str(days['date'].max().date()))
    for key, value in (name.value_counts(normalize=True) * 100).items():
        add('share of the days %', key, value)
    for key, value in (days['pieces'].value_counts(normalize=True).sort_index() * 100).items():
        add('pieces in the band, share of the days %', int(key), value)
    for key, group in days.groupby(name):
        for q in (10, 25, 50, 75, 90):
            add(f'age of the newest phase, {q} % point (days)', key, np.percentile(group['age'], q))
        add('age 100 (began before the shown days) %', key, (group['age'] == 100).mean() * 100)
    changes = days[days['changed']]
    add('changes of the newest label per asset and year', 'all', len(changes) / years)
    kinds = changes.groupby([changes['change_from'].map(j.PHASE), changes['phase'].map(j.PHASE)])
    close = days.set_index(['asset', 't'])['close']
    for (a, b), group in kinds:
        label = f'{a} -> {b}'
        add('changes per asset and year', label, len(group) / years)
        add('changes in all', label, len(group))
        add('age of the new phase on the evening it is first shown, median (days)', label, group['age'].median())
        add('age of the new phase on the evening it is first shown, 75 % point (days)', label, group['age'].quantile(0.75))
        start = close.reindex(pd.MultiIndex.from_arrays([group['asset'], group['t'] - group['age'] + 1])).to_numpy()
        done = (group['close'].to_numpy() / start - 1) * 100
        add('move from the dated first day to the evening it is shown, median %', label, np.nanmedian(done))
        add('the same in usual daily ranges, median', label, np.nanmedian(done / group['usual_pct'].to_numpy()))
    for span in (5, 10, 20, 40):
        later = days.groupby('asset')['phase'].shift(-span)
        same = (later == days['phase']).where(later.notna())
        for key, value in (same.groupby(name).mean() * 100).items():
            add(f'label the same {span} days later %', key, value)
        add(f'label the same {span} days later %', 'after a change', same[days['changed']].mean() * 100)
        if span <= 20:
            back = ((later == days['change_from']) & days['changed']).sum() / max((days['changed'] & later.notna()).sum(), 1) * 100
            add(f'after a change the old label is back after {span} days %', 'all', back)
            known = days['changed'] & later.notna()
            for (a, b), group in days[known].groupby([days['change_from'].map(j.PHASE), name]):
                add(f'after a change the old label is back after {span} days %', f'{a} -> {b}', (later[group.index] == group['change_from']).mean() * 100)
                add(f'after a change the new label is still shown after {span} days %', f'{a} -> {b}', (later[group.index] == group['phase']).mean() * 100)
        if span in (10, 20):   # does an older phase hold longer? by the dated age and by the days since the label changed
            for label, (a, b) in AGES.items():
                inside = days['age'].between(a, b)
                for key, value in (same[inside].groupby(name[inside]).mean() * 100).items():
                    add(f'label the same {span} days later %, by age', f'{key}, {label}', value)
            for label, (a, b) in SINCE.items():
                inside = days['since_change'].between(a, b)
                for key, value in (same[inside].groupby(name[inside]).mean() * 100).items():
                    add(f'label the same {span} days later %, by days since the change', f'{key}, {label}', value)
    length = days.groupby(['asset', days.groupby('asset')['changed'].cumsum()]).size()
    for q in (10, 25, 50, 75, 90):
        add(f'days between two changes of the newest label, {q} % point', 'all', np.percentile(length, q))
    return pd.DataFrame(rows)


def phase_alone(days):
    """An ordinary day in a phase (rise measured) against an ordinary day of the stock (A): by phase, age, days since the last
    change, the evening of a change by kind, the market, the daily range."""
    phase, rows = days['phase'].to_numpy(), []

    def add(h, group, label, mask):
        rows.append({'h': h, 'group': group, 'label': label, **plain(j.cell(days, mask, 1, h, base='A'))})

    for h in j.HORIZONS:
        for p in (1, 0, -1):
            add(h, 'phase', j.PHASE[p], phase == p)
            for label, (a, b) in AGES.items():
                add(h, 'phase and age', f'{j.PHASE[p]}, {label}', (phase == p) & days['age'].between(a, b).to_numpy())
            for label, (a, b) in SINCE.items():
                add(h, 'phase and days since the last change', f'{j.PHASE[p]}, {label}', (phase == p) & days['since_change'].between(a, b).to_numpy())
            for label in MARKETS:
                add(h, 'phase and market', f'{j.PHASE[p]}, {label}', (phase == p) & (days['market'] == label).to_numpy())
            for label in RANGES:
                add(h, 'phase and daily range', f'{j.PHASE[p]}, {label}', (phase == p) & (days['calm'] == label).to_numpy())
        for label in MARKETS:
            add(h, 'market', label, (days['market'] == label).to_numpy())
        for a in (1, 0, -1):
            for b in (1, 0, -1):
                if a != b:
                    add(h, 'the evening of a change', f'{j.PHASE[a]} -> {j.PHASE[b]}',
                        (days['changed'] & (days['change_from'] == a) & (days['phase'] == b)).to_numpy())
    return pd.DataFrame(rows)


def risk(days):
    """The lowest and the highest point after an ordinary day by phase: how deep, how often below fixed marks."""
    phase, rows = days['phase'].to_numpy(), []
    for h in j.HORIZONS:
        low, high = days[f'low{h}'].to_numpy(float), days[f'high{h}'].to_numpy(float)
        usual = days['usual_pct'].to_numpy(float) * np.sqrt(h)
        for label, here in [('all', np.ones(len(days), bool))] + [(j.PHASE[p], phase == p) for p in (1, 0, -1)]:
            ok = here & np.isfinite(low) & np.isfinite(usual)
            rows.append({'h': h, 'phase': label, 'n': int(ok.sum()), 'lowest point %': low[ok].mean(), 'worst tenth %': np.percentile(low[ok], 10),
                         'highest point %': high[ok].mean(), 'span %': (high[ok] - low[ok]).mean(),
                         'low below -10 % (share %)': (low[ok] < -10).mean() * 100, 'low below -20 % (share %)': (low[ok] < -20).mean() * 100,
                         'low deeper than the usual span (share %)': (low[ok] < -usual[ok]).mean() * 100,
                         'lowest minus A': (low[ok] - days[f'baseA_low{h}'].to_numpy()[ok]).mean(),
                         'highest minus A': (high[ok] - days[f'baseA_high{h}'].to_numpy()[ok]).mean()})
    return pd.DataFrame(rows)


def chance(days, masks, conditions, h, base, draws, label):
    """The shift test of one table: its cells, the best |t|, how often a table with moved results reaches it."""
    cells = {}
    for name, (mask, sign) in masks.items():
        for condition, here in conditions.items():
            both = np.asarray(mask, bool) & here
            if both.sum() >= 40:
                cells[f'{name} | {condition}'] = (both, sign)
    if not cells:
        return {'table': label, 'h': h, 'cells': 0}, pd.DataFrame()
    result, best, top = j.shifted(days, cells, h, 'A' if base == 'A' else 'B', draws)
    result.insert(0, 'h', h)
    result.insert(0, 'table', label)
    real = result['t'].abs()
    return ({'table': label, 'h': h, 'cells': len(result), 'best |t|': real.max(), 'best cell': result.loc[real.idxmax(), 'signal'],
             'p of the best cell (share of moved tables that reach it)': best, 'median best |t| of a moved table': np.median(top),
             '95 % point of the best |t| of a moved table': np.percentile(top, 95), 'cells with |t| >= 2': int((real >= 2).sum()),
             'cells with p alone <= 0.05': int((result['p alone'] <= 0.05).sum()), 'expected by chance': 0.05 * len(result), 'draws': draws},
            result)


def by_conditions(days, masks, conditions, base, label, draws, horizons, least=60):
    """One table (every signal in every condition) for several horizons, with its shift test."""
    tables, summary, cells = [], [], []
    for h in horizons:
        found = j.table(days, masks, h, conditions, base, least)
        found.insert(0, 'h', h)
        tables.append(found)
        if draws:
            one, each = chance(days, masks, conditions, h, base, draws, label)
            summary.append(one)
            cells.append(each)
    return pd.concat(tables, ignore_index=True), summary, cells


def around(days, masks, names):
    """Which signals stand how many days before and after the evening a change is first shown, against their usual share
    (hindsight: a description of the band, not a rule)."""
    asset, t = pd.factorize(days['asset'])[0].astype(np.int64), days['t'].to_numpy()
    position = pd.Series(np.arange(len(days)), index=asset * 100000 + t)
    changes, rows = days[days['changed']], []
    for (a, b), group in changes.groupby(['change_from', 'phase']):
        keys = asset[group.index] * 100000 + t[group.index]
        for name in names:
            mask = np.asarray(masks[name][0], bool)
            usual = mask.mean()
            row = {'change': f'{j.PHASE[int(a)]} -> {j.PHASE[int(b)]}', 'changes': len(group), 'signal': name,
                   'usual on a day %': usual * 100, 'usual in 10 days %': (1 - (1 - usual) ** 10) * 100}
            for window, (first, last) in WINDOWS.items():
                seen, known = np.zeros(len(group), bool), np.zeros(len(group), bool)
                for step in range(first, last + 1):
                    where = position.reindex(keys + step).to_numpy()
                    ok = np.isfinite(where)
                    known |= ok
                    seen[ok] |= mask[where[ok].astype(int)]
                row[window + ' %'] = seen[known].mean() * 100 if known.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def tables(kind='real', draws=500):
    began = time.time()
    folder = os.path.join(ps.RESULTS, f'tables_{kind}')
    os.makedirs(folder, exist_ok=True)
    days = groups_of(j.search(kind))
    masks = j.with_groups(days, j.signals(days))
    phase = days['phase'].to_numpy()
    summary, cells = [], []

    def save(name, frame):
        frame.to_csv(os.path.join(folder, name + '.csv'), index=False)
        print(f'{name}: {len(frame)} rows, {time.time() - began:.0f} s', flush=True)

    save('phases', phases(days))
    save('phase_alone', phase_alone(days))
    save('risk', risk(days))
    years = len(days) / 252   # of all assets together
    save('signals', pd.DataFrame([{'signal': name, 'events': int(np.asarray(mask, bool).sum()),
                                   'per asset and year': np.asarray(mask, bool).sum() / years} for name, (mask, _) in masks.items()]))
    jobs = {
        'signals_by_phase': ({j.PHASE[p]: phase == p for p in (1, 0, -1)}, 'B', j.HORIZONS, 40),
        'signals_since_change': ({f'{label} days after a change': (days['recent'] == label).to_numpy() for label in SINCE}, 'R', (20, 60), 60),
        'signals_change_kind': ({label: (days['kind10'] == label).to_numpy() for label in sorted(set(days['kind10']))
                                 if label != 'no change in 10 days' and 'nan' not in label}, 'K', (20, 60), 60),
        'signals_phase_age': ({f'{j.PHASE[p]}, {label}': (phase == p) & (days['age_bin'] == label).to_numpy()
                               for p in (1, 0, -1) for label in ('young (1-19)', 'middle (20-59)', 'old (60+)')}, 'G', (20, 60), 60),
        'signals_market': ({label: (days['market'] == label).to_numpy() for label in MARKETS}, 'M', (20, 60), 60),
    }
    for name, (conditions, base, horizons, least) in jobs.items():
        found, one, each = by_conditions(days, masks, conditions, base, name, draws, horizons, least)
        save(name, found)
        summary += one
        cells += each
    save('chance', pd.DataFrame(summary))
    save('chance_cells', pd.concat([c for c in cells if len(c)], ignore_index=True) if any(len(c) for c in cells) else pd.DataFrame())
    alarms = [n for n in masks if not n.startswith('No. ') and '(mark)' not in n and 'forming' not in n]
    save('around_changes', around(days, masks, alarms + [n for n in ('No. 1 Trend turns up', 'No. 2 Trend turns down') if n in masks]))
    save('follows', j.follows(days, masks))
    complete = [n for n in masks if n.startswith('No. ') and not n.endswith('(early)')]
    found = []
    for h in (20, 60):
        one = j.filter_table(days, {n: masks[n] for n in alarms + complete}, h)
        one.insert(0, 'h', h)
        found.append(one)
    save('filters', pd.concat(found, ignore_index=True))
    other = j.other_limits(days)
    found, one, each = by_conditions(days, other, {j.PHASE[p]: phase == p for p in (1, 0, -1)}, 'B', 'other limits by phase', 0, (20, 60), 40)
    save('limits', found)
    rows = []
    for h in (20, 60):
        rows += [{'h': h, **row} for row in j.model_search(days, h)]
    save('model', pd.DataFrame(rows))
    print(f'{kind}: all tables in {time.time() - began:.0f} s')


def band(kind='real'):
    """The description of the band on the test parts: how often it changes, how late, how long a label holds, and which label
    follows an alarm. Counts only: no return is read, so no trial; the opening is noted like every other."""
    folder = os.path.join(ps.RESULTS, f'tables_{kind}')
    for part in ('test1', 'test2'):
        days = j.open_test(part, 'band counts only, no returns', kind)
        masks = j.with_groups(days, j.signals(days))
        alarms = {n: m for n, m in masks.items() if not n.startswith('No. ') and '(mark)' not in n and 'forming' not in n}
        phases(days).to_csv(os.path.join(folder, f'phases_{part}.csv'), index=False)
        j.follows(days, alarms).to_csv(os.path.join(folder, f'follows_{part}.csv'), index=False)
        print(part, len(days), 'days', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and (sys.argv[1] == 'real' or sys.argv[1].startswith('coin')):
        tables(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    elif len(sys.argv) > 1 and sys.argv[1] == 'band':
        band()
    else:
        print(__doc__)
