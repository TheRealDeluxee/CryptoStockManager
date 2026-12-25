"""A chain before a fall: high, unusual activity, lost momentum, fall alarm, end of the rising phase (the user's idea; rules
written down 25/12/2026 before any count, docs/dev/backtesting.md "A chain before a fall"). Works on the saved evenings of
backtests/phase_signals.py (`phase_signals_judge.py panel`), computes nothing of the program again.

    python backtests/phase_chain.py coin    the four coin-flip worlds of the search period (first: rules 22 and 23)
    python backtests/phase_chain.py real    the three parts of the real prices, once; every opening of a test part is noted

Tables go to results/phase_chain/ (not in the repository)."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phase_signals as ps   # noqa: E402
import phase_signals_judge as judge   # noqa: E402

WINDOW = 30          # trading days from the high to the end of the rising phase
ACTIVITY = 4         # Chart Activity "noticeable" and above (func.CHART_ACTIVITY_WORDS)
HORIZONS = (20, 60)
HURDLE = {20: 1.0, 60: 1.5}   # points more fall than the other stocks in the same phase on the same day (D)
LEAST = 60           # independent cases a part needs for a conclusion
PARTS = ('search', 'test1', 'test2')
WORLDS = ('coin', 'coin2', 'coin3', 'coin4')
GROUPS = ('chain', 'other order', 'without the story', 'every end of a rising phase', 'fall alarm in a rising phase')
OUT = os.path.join(os.path.dirname(ps.RESULTS), 'phase_chain')
FAR = np.iinfo(np.int64).max // 2


def flag(days, name):
    return days[name].fillna(False).to_numpy(bool) if name in days else np.zeros(len(days), bool)


def steps(days):
    """The five observations of the rule, one array per step (rows in the order of `days`)."""
    high = flag(days, 'A361') | flag(days, 'S21')
    activity = days['activity'].to_numpy(float) >= ACTIVITY
    momentum = days['roc5'].to_numpy(float) < 0
    alarm = flag(days, 'A321') | flag(days, 'A201')
    end = flag(days, 'changed') & (days['change_from'].to_numpy(float) == 1)
    return high, activity, momentum, alarm, end


def next_true(flags):
    """For every position the first position at or after it with a true flag (FAR when there is none)."""
    out = np.full(len(flags) + 1, FAR, dtype=np.int64)
    for position in range(len(flags) - 1, -1, -1):
        out[position] = position if flags[position] else out[position + 1]
    return out


def ordered(start, nexts, last):
    """The evenings of the steps 2 to 4 in order after the high at `start`, or None when the chain does not fit before `last`."""
    position, found = start, []
    for following in nexts:
        position = following[position]
        if position > last:
            return None
        found.append(position)
    return found


def classify(days):
    """days sorted by asset and t. Returns the group of every end of a rising phase ('' elsewhere) and, for the chains, the
    days from the high and from the fall alarm to the end and the close of the end against the highest close since the high."""
    group = np.full(len(days), '', dtype=object)
    from_high, from_alarm, gone = (np.full(len(days), np.nan) for _ in range(3))
    asset, t, close = days['asset'].to_numpy(), days['t'].to_numpy(), days['close'].to_numpy(float)
    high, activity, momentum, alarm, end = steps(days)
    borders = np.flatnonzero(np.r_[True, asset[1:] != asset[:-1], True])
    for lo, hi in zip(borders[:-1], borders[1:]):
        own_t = t[lo:hi]
        next_high, next_activity, next_momentum, next_alarm = (next_true(f[lo:hi]) for f in (high, activity, momentum, alarm))
        for position in np.flatnonzero(end[lo:hi]):
            first = int(np.searchsorted(own_t, own_t[position] - WINDOW, 'left'))
            present = [following[first] <= position for following in (next_high, next_activity, next_momentum, next_alarm)]
            chain = None
            if all(present):
                for start in np.flatnonzero(high[lo + first:lo + position + 1])[::-1] + first:   # the newest high that fits
                    chain = ordered(int(start), (next_activity, next_momentum, next_alarm), position)
                    if chain is not None:
                        from_high[lo + position] = own_t[position] - own_t[start]
                        from_alarm[lo + position] = own_t[position] - own_t[chain[2]]
                        gone[lo + position] = (close[lo + position] / np.nanmax(close[lo + start:lo + position + 1]) - 1) * 100
                        break
            if chain is not None:
                group[lo + position] = 'chain'
            elif all(present):
                group[lo + position] = 'other order'
            elif present[3]:
                group[lo + position] = 'without the story'
            else:
                group[lo + position] = 'no fall alarm'
    return group, from_high, from_alarm, gone


def masks_of(days):
    group, from_high, from_alarm, gone = classify(days)
    alarm = flag(days, 'A321') | flag(days, 'A201')
    found = {name: group == name for name in GROUPS[:3]}
    found['every end of a rising phase'] = group != ''
    found['fall alarm in a rising phase'] = alarm & (days['phase'].to_numpy() == 1)
    return found, pd.DataFrame({'group': group, 'from_high': from_high, 'from_alarm': from_alarm, 'gone': gone})


def measure(days, mask, h):
    """One row: the events judged as a fall (sign -1), with A, B and D of the phase test and the plain figures of the rule."""
    row = judge.cell(days, mask, -1, h, 'B')
    out = {'events': row.get('n', 0), 'independent': row.get('independent', 0), 'assets': row.get('assets', 0)}
    if not out['independent']:
        return out, np.array([]), np.array([])
    kept = np.asarray(mask, bool) & days[f'r{h}'].notna().to_numpy() & (days[f'baseB_n{h}'].to_numpy() >= 20)
    index = np.flatnonzero(kept)
    index = index[judge.independent(days['asset'].to_numpy()[index], days['t'].to_numpy()[index], h)]
    r, low, high = (days[f'{name}{h}'].to_numpy(float)[index] for name in ('r', 'low', 'high'))
    mean, robust_t, weeks, cases, values, when = judge.same_day(days, mask, -1, h)
    out.update({'falls after costs %': row['right %'], 'usual falls A %': row['normal right A %'], 'usual falls B %': row['normal right B %'],
                'mean result %': r.mean(), 'median result %': float(np.median(r)), 'fall after costs, mean %': row['avg %'],
                'lowest point %': low.mean(), 'highest point %': high.mean(), 'low -10 % or deeper %': (low <= -10).mean() * 100,
                'higher at the end %': (r > 0).mean() * 100, 'excess A': row['excess A'], 't A': row['t A'],
                'excess B': row['excess B'], 't B': row['t B'], 'excess D': mean, 't D': robust_t, 'weeks D': weeks, 'cases D': cases})
    return out, values, when


def against(one, other):
    """Difference of two D series with a t from the weeks of both."""
    if len(one[0]) < 3 or len(other[0]) < 3:
        return np.nan, np.nan
    a = pd.Series(one[0]).groupby(np.asarray(one[1])).mean()
    b = pd.Series(other[0]).groupby(np.asarray(other[1])).mean()
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    spread = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(a.mean() - b.mean()), float((a.mean() - b.mean()) / spread) if spread > 0 else np.nan


def count(days, kind, part):
    """All rows of one part: every group at both horizons, and what is counted without a return."""
    days = days.sort_values(['asset', 't']).reset_index(drop=True)
    masks, detail = masks_of(days)
    years = len(days) / 252
    ends = int(masks['every end of a rising phase'].sum())
    chains = detail[detail['group'] == 'chain']
    timing = {'kind': kind, 'part': part, 'days': len(days), 'assets': days['asset'].nunique(), 'ends of a rising phase': ends,
              'ends per stock and year': ends / years,
              'chains': len(chains), 'chains per stock and year': len(chains) / years,
              'chain % of the ends': len(chains) / ends * 100 if ends else np.nan,
              'other order % of the ends': (detail['group'] == 'other order').sum() / ends * 100 if ends else np.nan,
              'without the story % of the ends': (detail['group'] == 'without the story').sum() / ends * 100 if ends else np.nan,
              'no fall alarm % of the ends': (detail['group'] == 'no fall alarm').sum() / ends * 100 if ends else np.nan,
              'days from the high to the end, median': chains['from_high'].median(),
              'days from the fall alarm to the end, median': chains['from_alarm'].median(),
              'close of the end below the highest close since the high, median %': chains['gone'].median(),
              'the same, lower quarter %': chains['gone'].quantile(0.25)}
    rows, series = [], {}
    for h in HORIZONS:
        for name in GROUPS:
            row, values, when = measure(days, masks[name], h)
            series[(name, h)] = (values, when)
            rows.append({'kind': kind, 'part': part, 'group': name, 'h': h, **row})
    return rows, timing, series


def joined(series, name, h):
    """The D differences of one group over all parts and their weeks (a part without cases adds nothing)."""
    found = [series[part][(name, h)] for part in PARTS if len(series[part][(name, h)][0])]
    if not found:
        return np.array([]), np.array([])
    return np.concatenate([values for values, _ in found]), np.concatenate([when for _, when in found])


def verdict(series, rows):
    """The written rule, per horizon."""
    table = pd.DataFrame(rows)
    out = []
    for h in HORIZONS:
        chain = table[(table['group'] == 'chain') & (table['h'] == h)].set_index('part').reindex(PARTS)
        for column in ('cases D', 'excess D', 'fall after costs, mean %'):
            if column not in chain:
                chain[column] = np.nan
        enough = bool((chain['cases D'] >= LEAST).all())
        each = bool((chain['excess D'] >= HURDLE[h]).all())
        values, weeks = joined(series, 'chain', h)
        mean, _, robust_t, count_ = judge.weekly_t(values, weeks, h)
        plain, other = joined(series, 'without the story', h), joined(series, 'other order', h)
        more, more_t = against((values, weeks), plain)
        order, order_t = against((values, weeks), other)
        signs = [against(series[part][('chain', h)], series[part][('without the story', h)])[0] for part in PARTS]
        same_sign = all(np.isfinite(s) and s > 0 for s in signs)
        fell = bool((chain['fall after costs, mean %'] > 0).all())
        holds = enough and each and robust_t >= 3.0 and more >= 1.0 and same_sign
        out.append({'h': h, 'D per part': ' / '.join(f'{chain.loc[p, "excess D"]:+.2f}' for p in PARTS),
                    'cases per part': ' / '.join(f'{chain.loc[p, "cases D"]:.0f}' for p in PARTS),
                    'D all parts': mean, 't all parts': robust_t, 'weeks': count_,
                    'chain - without the story': more, 't': more_t, 'per part': ' / '.join(f'{s:+.2f}' for s in signs),
                    'chain - other order': order, 't order': order_t, 'fell after costs in every part (rule 10)': fell,
                    'verdict': 'holds' if holds else ('no conclusion: too few cases' if not enough else 'fails')})
    return pd.DataFrame(out)


def show(frame, digits=2):
    with pd.option_context('display.width', 250, 'display.max_columns', 60, 'display.max_rows', 200, 'display.max_colwidth', 60):
        print(frame.round(digits).to_string(index=False), flush=True)


def run(kind):
    os.makedirs(OUT, exist_ok=True)
    rows, timings, series = [], [], {}
    if kind == 'coin':
        for world in WORLDS:
            found, timing, _ = count(judge.search(world), world, 'search')
            rows += found
            timings.append(timing)
    else:
        for part in PARTS:
            days = judge.search('real') if part == 'search' else judge.open_test(part, 'chain before a fall, one frozen chain')
            found, timing, series[part] = count(days, 'real', part)
            rows += found
            timings.append(timing)
    table, timing = pd.DataFrame(rows), pd.DataFrame(timings)
    table.to_csv(os.path.join(OUT, f'chain_{kind}.csv'), index=False)
    timing.to_csv(os.path.join(OUT, f'timing_{kind}.csv'), index=False)
    show(timing.T.reset_index())
    columns = ['kind', 'part', 'group', 'h', 'events', 'independent', 'falls after costs %', 'usual falls A %', 'mean result %',
               'lowest point %', 'low -10 % or deeper %', 'higher at the end %', 'excess A', 'excess B', 'excess D', 't D', 'cases D']
    show(table[[c for c in columns if c in table]])
    if kind == 'real':
        result = verdict(series, rows)
        result.to_csv(os.path.join(OUT, 'verdict.csv'), index=False)
        show(result.T.reset_index())


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] in ('coin', 'real'):
        run(sys.argv[1])
    else:
        print(__doc__)
