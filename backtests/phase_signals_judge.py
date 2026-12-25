"""Evaluation of backtests/phase_signals.py (rules written down 25/12/2026 before any result, docs/dev/backtesting.md
"Phases, phase changes and phase age with the alarms, chart patterns and situations").

    python backtests/phase_signals_judge.py panel real|coin     one table of all days with what the day knew and what followed;
                                                                 the search part and the test parts go into separate files
    python backtests/phase_signals_judge.py robust [coin]       the frozen candidates in the search part and in pieces of it
    python backtests/phase_signals_judge.py candidates          opens the test parts and judges the frozen candidates
    python backtests/phase_signals_judge.py neutral real|coinN  the return candidates against the other stocks in the same
                                                                 phase on the same day (added after the final test)
The tables are made by the functions below (search part only until the candidates are frozen); the test parts are read by
`open_test` alone, which notes every opening in results/phase_signals/test_opened.txt."""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import COSTS, baseline, overlap_t   # noqa: E402
import phase_signals as ps   # noqa: E402

HORIZONS = (5, 10, 20, 60)
SEARCH_END, TEST_START = pd.Timestamp('2021-09-30'), pd.Timestamp('2022-01-03')
RISE, FALL = ('121', '151', '301', '362', '331'), ('201', '321', '361', '332')
ALARM_NAMES = {'121': 'Positive-5', '141': 'Activity>6', '151': 'Oversold', '201': 'Cross-EMA Sell', '301': 'Cross-EMA Buy',
               '321': 'Negative-5', '361': '100-day high', '362': '100-day low', '331': 'Pattern up', '332': 'Pattern down'}
PHASE = {-1: 'falling', 0: 'sideways', 1: 'rising'}
NUMBER_NAMES = {number: name for name, number in reversed(ps.func.SITUATION_NUMBERS.items())}


def part_path(kind, part):
    return os.path.join(ps.RESULTS, f'panel_{kind}_{part}.pkl')


def first_days(shown, asset, t):
    """True on the first evening of a run of evenings in a row (per asset)."""
    before = shown.groupby(asset).shift(1, fill_value=False)
    gap = t.groupby(asset).diff().fillna(1) != 1
    return shown & (~before | gap)


def context(rows):
    """Figures of each day from the prices up to it (for comparisons with simple measures): the usual daily range in % of the
    price, the change over 60 days, the distance from the highest close of 250 days."""
    close, high, low = (rows[c].to_numpy(float) for c in ('Price', 'PriceHigh', 'PriceLow'))
    before = np.r_[close[0], close[:-1]]
    spread = pd.Series(np.maximum(high, before) - np.minimum(low, before))
    atr = spread.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    series = pd.Series(close)
    return pd.DataFrame({'t': np.arange(len(rows)), 'close': close, 'atr_pct': atr / close * 100,
                         'usual_pct': pd.Series(atr / close * 100).rolling(250, min_periods=60).median().to_numpy(),
                         'ret60': (series / series.shift(60) - 1).to_numpy() * 100,
                         'ret20': (series / series.shift(20) - 1).to_numpy() * 100,
                         'from_high': (series / series.rolling(250, min_periods=100).max() - 1).to_numpy() * 100})


def derive(days):
    """The columns of a day that the tables use, from the rows of phase_signals.days_of (one asset, in order)."""
    days = days.sort_values('t').reset_index(drop=True)
    band = days['band']
    days['phase'] = [b[-1][2] if b else np.nan for b in band]
    days['age'] = [100 - b[-1][0] if b else np.nan for b in band]
    days['pieces'] = [len(b) for b in band]
    days['before_phase'] = [b[-2][2] if len(b) > 1 else np.nan for b in band]       # the piece before, as drawn that evening
    days['before_days'] = [b[-2][1] - b[-2][0] + 1 if len(b) > 1 else np.nan for b in band]
    asset, t = days['asset'], days['t']
    in_row = t.diff().fillna(1) == 1
    yesterday = days['phase'].shift(1)
    days['changed'] = in_row & yesterday.notna() & days['phase'].notna() & (days['phase'] != yesterday)
    days['change_from'] = yesterday.where(days['changed'])
    last = pd.Series(np.where(days['changed'], t, np.nan)).ffill()
    days['since_change'] = (t - last).to_numpy()
    days['last_from'] = days['change_from'].ffill()
    for code in ps.ALARMS:
        sent = days['alarms'].map(lambda found, code=code: code in found)
        days[f'A{code}'] = first_days(sent, asset, t) if code in ('331', '332') else sent
    complete, early, marks = {}, {}, {}
    ordinal = pd.to_datetime(days['date']).map(pd.Timestamp.toordinal).to_numpy()
    for position, found in enumerate(days['situations']):
        for number, name, kind, direction, percent, ago in found:
            if number:
                (complete if percent is None else early).setdefault(number, []).append((position, direction))
            else:   # a mark stays until the next one: a new one has another day
                marks.setdefault(name, []).append((position, direction, ordinal[position] - (ago or 0)))
    for prefix, group in (('S', complete), ('E', early)):
        for key, entries in group.items():
            shown, direction = np.zeros(len(days), bool), np.zeros(len(days), int)
            for position, way in entries:
                shown[position], direction[position] = True, way
            name = f'{prefix}{key:02d}'
            days[name] = first_days(pd.Series(shown), asset, t).to_numpy()
            days[name + '_dir'] = direction
    for key, entries in marks.items():
        since, direction = np.zeros(len(days)), np.zeros(len(days), int)
        for position, way, day in entries:
            since[position], direction[position] = day, way
        name = 'M_' + key.replace(' ', '_')
        days[name] = (since > 0) & (since != np.r_[0, since[:-1]]) & in_row.to_numpy()
        days[name + '_dir'] = direction
    forming = days['pattern'].map(lambda p: p[0] if p and p[1] == 'forming' else '')
    for name in sorted(set(forming) - {''}):
        days['F_' + name.lower().replace(' ', '_')] = first_days(forming == name, asset, t).to_numpy()
    return days.drop(columns=['band', 'situations', 'pattern', 'alarms'])


def panel(kind):
    """All days of all assets with the results that followed, split into the parts of the rule."""
    folder = os.path.join(ps.RESULTS, f'days_{kind}')
    sources, parts, began = {}, [], time.time()
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.pkl'):
            continue
        days = pd.read_pickle(os.path.join(folder, name))
        if days.empty:
            continue
        universe, ticker = days['universe'].iloc[0], days['asset'].iloc[0]
        if universe not in sources:
            sources[universe] = ps.prices(universe)
        rows = ps.frames(sources[universe][ticker], kind)[2]
        results = baseline(rows, HORIZONS).drop(columns='date')
        results['t'] = np.arange(len(rows))
        one = derive(days).merge(results, on='t', how='left').merge(context(rows), on='t', how='left')
        parts.append(one)
    days = pd.concat(parts, ignore_index=True)
    flags = [c for c in days.columns if c[:1] in 'SEFM' and c[1:2] in '0123456789_' and not c.endswith('_dir')]
    days[flags] = days[flags].fillna(False).astype(bool)
    directions = [c for c in days.columns if c.endswith('_dir')]
    days[directions] = days[directions].fillna(0).astype(int)
    days['date'] = pd.to_datetime(days['date'])
    days['week'] = days['date'].dt.to_period('W').dt.start_time
    fresh = days['universe'] == 'fresh_fx'
    cuts = {'search': ~fresh & (days['date'] <= SEARCH_END), 'test1': ~fresh & (days['date'] >= TEST_START), 'test2': fresh}
    for part, mask in cuts.items():
        days[mask].reset_index(drop=True).to_pickle(part_path(kind, part))
        print(kind, part, int(mask.sum()), 'days,', days.loc[mask, 'asset'].nunique(), 'assets', flush=True)
    print(f'{len(parts)} assets, {time.time() - began:.0f} s')


def search(kind='real'):
    return prepare(pd.read_pickle(part_path(kind, 'search')))


def open_test(part, reason, kind='real'):
    """A test part; every opening is noted (the rule: once, for the frozen candidates)."""
    with open(os.path.join(ps.RESULTS, 'test_opened.txt'), 'a', encoding='utf-8') as file:
        file.write(f"{time.strftime('%d/%m/%Y %H:%M')};{kind};{part};{reason}\n")
    return prepare(pd.read_pickle(part_path(kind, part)))


# ---------------------------------------------------------------------------------------------------------------- baselines

def prepare(days):
    """Adds what an ordinary day of the same stock brought in this part (A) and in the same phase (B): the mean result, the
    share of rises and of falls after costs, the mean lowest and highest point."""
    days = days[days['phase'].notna()].reset_index(drop=True)
    days['phase'] = days['phase'].astype(int)
    days['week_id'] = pd.factorize(days['week'], sort=True)[0]
    by_date = days.groupby('date')['phase']   # how many of the stocks of this part are in a falling or rising phase that evening
    days['falling_share'] = by_date.transform(lambda p: (p == -1).mean()) * 100
    days['rising_share'] = by_date.transform(lambda p: (p == 1).mean()) * 100
    for label, keys in (('A', ['asset']), ('B', ['asset', 'phase'])):
        add_base(days, label, keys)
    for h in HORIZONS:   # comparison D (25/12/2026): the other stocks in the same phase on the same day, see same_day()
        own = days[f'r{h}'] - days[f'baseA_r{h}']
        group = own.groupby([days['date'], days['phase']], sort=False)
        days[f'day_sum{h}'], days[f'day_n{h}'] = group.transform('sum'), group.transform('count')
    return days


def add_base(days, label, keys):
    """Columns base<label>_r<h>, _up<h>, _down<h>, _low<h>, _high<h>, _n<h> from the days that share the keys."""
    group = days.groupby(keys, sort=False)
    for h in HORIZONS:
        r = days[f'r{h}']
        days[f'base{label}_r{h}'] = group[f'r{h}'].transform('mean')
        days[f'base{label}_up{h}'] = (r > COSTS).astype(float).where(r.notna()).groupby([days[k] for k in keys], sort=False).transform('mean')
        days[f'base{label}_down{h}'] = (r < -COSTS).astype(float).where(r.notna()).groupby([days[k] for k in keys], sort=False).transform('mean')
        days[f'base{label}_low{h}'] = group[f'low{h}'].transform('mean')
        days[f'base{label}_high{h}'] = group[f'high{h}'].transform('mean')
        days[f'base{label}_n{h}'] = group[f'r{h}'].transform('count')
    return days


def pooled_base(days, label, keys):
    """A comparison for narrow conditions (phase and age, days since a change): what an ordinary day of the same stock brought
    (A) plus what the days of all stocks with the same keys brought more or less than their own A. A stock alone has too few
    days in such a cell."""
    group = [days[k] for k in keys]
    for h in HORIZONS:
        r = days[f'r{h}']
        pieces = {'r': r, 'up': (r > COSTS).astype(float).where(r.notna()), 'down': (r < -COSTS).astype(float).where(r.notna()),
                  'low': days[f'low{h}'], 'high': days[f'high{h}']}
        for name, values in pieces.items():
            own = days[f'baseA_{name}{h}']
            days[f'base{label}_{name}{h}'] = own + (values - own).groupby(group, sort=False).transform('mean')
        days[f'base{label}_n{h}'] = r.groupby(group, sort=False).transform('count')
    return days


def other_limits(days):
    """{name: (mask, direction)} of the alarms with other limits, from the figures of each day: Chart Activity first above k
    (the program reads the day before from the shortened window, here it is the figure of the day before: a few days differ),
    the 5-day trend line first above +x % (above the 200-day average) and first below -x %."""
    days_before = days.groupby('asset')[['activity', 'roc5']].shift(1)
    found = {}
    for k in (4, 5, 6, 7, 8, 9):
        found[f'Activity>{k}'] = (((days['activity'] > k) & (days_before['activity'] <= k)).to_numpy(), days['side'].to_numpy())
    for x in (5.0, 7.5, 10.0, 12.5, 15.0):
        found[f'ROC5>+{x:g}'] = (((days['roc5'] > x) & ~(days_before['roc5'] > x) & days['above200'] & days_before['roc5'].notna()).to_numpy(), 1)
        found[f'ROC5<-{x:g}'] = (((days['roc5'] < -x) & ~(days_before['roc5'] < -x) & days_before['roc5'].notna()).to_numpy(), -1)
    return found


def independent(asset, t, horizon):
    """Rule 6: positions of the events that are at least one horizon apart per asset (asset and t in order of the rows)."""
    keep, last_asset, last_t = [], None, None
    order = np.lexsort((t, asset))
    for position in order:
        if asset[position] != last_asset or t[position] - last_t >= horizon:
            keep.append(position)
            last_asset, last_t = asset[position], t[position]
    return np.array(sorted(keep), dtype=int)


def weekly_t(values, weeks, horizon=None):
    """(mean over the weeks, plain t of the weeks, t with the overlap of neighbouring weeks, number of weeks)."""
    if len(values) == 0:
        return np.nan, np.nan, np.nan, 0
    frame = pd.Series(values).groupby(np.asarray(weeks)).mean()
    count = len(frame)
    if count < 3 or frame.std(ddof=1) == 0:
        return float(frame.mean()), np.nan, np.nan, count
    plain = frame.mean() / frame.std(ddof=1) * np.sqrt(count)
    robust = plain
    if horizon:
        frame.index = pd.DatetimeIndex(frame.index).to_period('W')
        robust = overlap_t(frame.sort_index(), horizon)
    return float(frame.mean()), float(plain), float(robust), count


def cell(days, mask, sign, h, base='B', min_base=20):
    """One row of a table: the events `mask` with the direction `sign` (a number, or one per day; 0 = none: then the rise is
    measured). Decided on the independent cases (rule 6), weeks as clusters."""
    mask = np.asarray(mask, bool) & days[f'r{h}'].notna().to_numpy() & (days[f'base{base}_n{h}'].to_numpy() >= min_base)
    index = np.flatnonzero(mask)
    out = {'n': len(index)}
    if not len(index):
        return out
    index = index[independent(days['asset'].to_numpy()[index], days['t'].to_numpy()[index], h)]
    way = np.broadcast_to(np.asarray(sign), (len(days),))[index].astype(float)
    way = np.where(way == 0, 1.0, way)
    part = days.iloc[index]
    r = part[f'r{h}'].to_numpy(float)
    signed = way * r - COSTS
    worst = np.where(way > 0, part[f'low{h}'].to_numpy(float), -part[f'high{h}'].to_numpy(float))
    best = np.where(way > 0, part[f'high{h}'].to_numpy(float), -part[f'low{h}'].to_numpy(float))
    weeks = part['week'].to_numpy()
    out.update({'independent': len(index), 'assets': part['asset'].nunique(), 'right %': (signed > 0).mean() * 100,
                'avg %': signed.mean(), 'median %': np.median(signed), 'worst %': worst.mean(),
                'worst tenth %': np.percentile(worst, 10), 'best %': best.mean()})
    for label, key in (('A', 'A'), ('B', base if base != 'A' else 'B')):   # another comparison stands in the columns of B
        normal = way * part[f'base{key}_r{h}'].to_numpy(float) - COSTS
        normal_right = np.where(way > 0, part[f'base{key}_up{h}'].to_numpy(float), part[f'base{key}_down{h}'].to_numpy(float))
        normal_worst = np.where(way > 0, part[f'base{key}_low{h}'].to_numpy(float), -part[f'base{key}_high{h}'].to_numpy(float))
        mean, plain, robust, count = weekly_t(signed - normal, weeks, h)
        low_mean, _, low_t, _ = weekly_t(worst - normal_worst, weeks, h)   # the same per week: one crash week counts once
        out.update({f'normal right {label} %': normal_right.mean() * 100, f'excess {label}': mean, f't {label}': robust,
                    f'worst - normal {label}': (worst - normal_worst).mean(), f'worst - normal {label}, weeks': low_mean,
                    f't worst {label}': low_t})
        if label == 'B':
            out['weeks'] = count
            out['_excess'], out['_weeks'] = signed - normal, weeks
        else:
            out['_excessA'] = signed - normal
    if f'day_n{h}' in part:   # D: against the other stocks in the same phase on the same day (at least 5), no time in it
        own = r - part['baseA_r' + str(h)].to_numpy(float)
        others = part[f'day_n{h}'].to_numpy(float) - 1
        good = others >= 5
        normal = (part[f'day_sum{h}'].to_numpy(float)[good] - own[good]) / others[good]
        mean, _, robust, count = weekly_t(way[good] * (own[good] - normal), weeks[good], h)
        out.update({'excess D': mean, 't D': robust, 'cases D': int(good.sum())})
    return out


def difference(one, other, h):
    """Comparison C: the excess over B of one cell minus that of another, with a t from the weeks of both."""
    if '_excess' not in one or '_excess' not in other:
        return np.nan, np.nan
    a = pd.Series(one['_excess']).groupby(one['_weeks']).mean()
    b = pd.Series(other['_excess']).groupby(other['_weeks']).mean()
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    spread = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(a.mean() - b.mean()), float((a.mean() - b.mean()) / spread) if spread > 0 else np.nan


def signals(days):
    """{name: (mask, direction)} of all signals of the rule: alarms, complete situations, early stages, patterns that form."""
    found = {}
    for code, name in ALARM_NAMES.items():
        sign = days['side'].to_numpy() if code == '141' else (1 if code in RISE else -1)
        found[name] = (days[f'A{code}'].to_numpy(), sign)
    for column in sorted(days.columns):
        if column.endswith('_dir') or column[:1] not in 'SEFM' or column[1:2] not in '0123456789_':
            continue
        if column[0] in 'SE':
            number = int(column[1:])
            name = f"No. {number} {NUMBER_NAMES.get(number, '?')}" + (' (early)' if column[0] == 'E' else '')
            found[name] = (days[column].to_numpy(), days[column + '_dir'].to_numpy() if column[0] == 'S' else early_direction(number))
        elif column[0] == 'M':
            found[column[2:].replace('_', ' ') + ' (mark)'] = (days[column].to_numpy(), days[column + '_dir'].to_numpy())
        else:
            name = column[2:].replace('_', ' ')
            found[name + ' forming'] = (days[column].to_numpy(), -1 if 'top' in name or name == 'head and shoulders' else 1)
    return found


def with_groups(days, masks):
    """The signals plus sums of signals with the same direction (more cases for one question): rise and fall alarms, up and
    down situations (complete, with a direction), up and down patterns."""
    def together(names, sign=None):
        mask = np.zeros(len(days), bool)
        way = np.zeros(len(days), int)
        for name in names:
            one, direction = masks[name]
            one = np.asarray(one, bool)
            mask |= one
            way = np.where(one, np.broadcast_to(np.asarray(direction), (len(days),)), way)
        return mask, way if sign is None else sign

    out = dict(masks)
    rise = [ALARM_NAMES[c] for c in RISE if ALARM_NAMES[c] in masks]
    fall = [ALARM_NAMES[c] for c in FALL if ALARM_NAMES[c] in masks]
    out['ALL rise alarms'], out['ALL fall alarms'] = together(rise, 1), together(fall, -1)
    complete = [n for n in masks if n.startswith('No. ') and not n.endswith('(early)')]
    ups = [n for n in complete if np.any(np.asarray(masks[n][1]) > 0) and not np.any(np.asarray(masks[n][1]) < 0)]
    downs = [n for n in complete if np.any(np.asarray(masks[n][1]) < 0) and not np.any(np.asarray(masks[n][1]) > 0)]
    out['ALL up situations'], out['ALL down situations'] = together(ups, 1), together(downs, -1)
    support = [n for n in complete if n.split(' ')[1] in ('7', '13', '28')]   # turn at support, support regained, back at the old support
    if support:
        out['UP at a support (No. 7, 13, 28)'] = together(support, 1)
    return out


def early_direction(number):
    """An early stage has no direction in the program; the one its complete situation would have (odd up, even down)."""
    return 1 if number % 2 else -1


def table(days, masks, h, conditions=None, base='B', least=40):
    """Rows: every signal in every condition ({name: mask over the days}; None: the three phases)."""
    if conditions is None:
        conditions = {PHASE[p]: (days['phase'] == p).to_numpy() for p in (1, 0, -1)}
    rows = []
    for name, (mask, sign) in masks.items():
        whole = cell(days, mask, sign, h, base)
        if whole['n'] < least:
            continue
        rows.append({'signal': name, 'condition': 'all', **{k: v for k, v in whole.items() if not k.startswith('_')}})
        for label, condition in conditions.items():
            inside, outside = cell(days, mask & condition, sign, h, base), cell(days, mask & ~condition, sign, h, base)
            if inside['n'] < least:
                continue
            gap, t = difference(inside, outside, h)
            rows.append({'signal': name, 'condition': label, **{k: v for k, v in inside.items() if not k.startswith('_')},
                         'C: minus the others': gap, 't C': t})
    return pd.DataFrame(rows)


def shifted(days, masks, h, base='B', draws=500, seed=1):
    """Chance (1) of the rule: the results moved against the days by a random number of trading days, the same for all stocks
    (wrapped round within each stock). {name: (real t, p of this cell)}, p of the best cell of the table. t = plain t of the
    weeks, independent cases, excess over the baseline of the moved results."""
    asset = pd.factorize(days['asset'])[0]
    start = np.r_[0, np.flatnonzero(np.diff(asset)) + 1]
    assert len(start) == asset.max() + 1 and (days.groupby('asset')['t'].diff().dropna() > 0).all(), 'days: one block per asset, in order'
    length = np.diff(np.r_[start, len(days)])
    first, size, place = start[asset], length[asset], np.arange(len(days)) - start[asset]
    group = asset if base == 'A' else asset * 3 + days['phase'].to_numpy(int) + 1
    r = days[f'r{h}'].to_numpy(float)
    weeks = pd.factorize(days['week'])[0]
    cells = {}
    for name, (mask, sign) in masks.items():
        index = np.flatnonzero(np.asarray(mask, bool) & np.isfinite(r))
        if len(index) < 30:
            continue
        index = index[independent(asset[index], days['t'].to_numpy()[index], h)]
        way = np.broadcast_to(np.asarray(sign), (len(days),))[index].astype(float)
        cells[name] = (index, np.where(way == 0, 1.0, way), weeks[index])

    def t_values(values):
        valid = np.isfinite(values)
        normal = np.bincount(group[valid], values[valid], minlength=group.max() + 1) / np.maximum(np.bincount(group[valid], minlength=group.max() + 1), 1)
        out = []
        for index, way, week in cells.values():
            excess = way * (values[index] - normal[group[index]])
            ok = np.isfinite(excess)
            total, count = np.bincount(week[ok], excess[ok]), np.bincount(week[ok])
            mean = total[count > 0] / count[count > 0]
            out.append(mean.mean() / mean.std(ddof=1) * np.sqrt(len(mean)) if len(mean) > 2 and mean.std(ddof=1) > 0 else 0.0)
        return np.array(out)

    real = t_values(r)
    rng = np.random.default_rng(seed)
    # the range of the shifts follows the usual length of a stock, not the shortest one (148 days in the search part left only 28
    # different shifts: found on 25/12/2026); a shorter stock is wrapped round more than once
    low, usual = max(h, 60), int(np.median(length))
    drawn = np.array([t_values(r[first + (place + int(rng.integers(low, max(usual - low, low + 1)))) % size]) for _ in range(draws)])
    alone = (np.abs(drawn) >= np.abs(real)).mean(axis=0)
    best = (np.abs(drawn).max(axis=1) >= np.abs(real).max()).mean()
    return pd.DataFrame({'signal': list(cells), 't': real, 'p alone': alone}), float(best), np.abs(drawn).max(axis=1)


def follows(days, masks, within=(10, 20)):
    """How often the phase changes in the days after a signal, against days of the same phase without it (counts, no return)."""
    phase = days['phase'].to_numpy()
    rows = []
    later = {}
    for span in within:
        ahead = days.groupby('asset')['phase'].shift(-span).to_numpy()
        gap = days.groupby('asset')['t'].shift(-span).to_numpy() - days['t'].to_numpy()
        later[span] = np.where(gap == span, ahead, np.nan)
    for name, (mask, _) in masks.items():
        for p in (1, 0, -1):
            here = np.asarray(mask, bool) & (phase == p)
            if here.sum() < 40:
                continue
            row = {'signal': name, 'phase': PHASE[p], 'n': int(here.sum())}
            for span in within:
                known = np.isfinite(later[span])
                for q in (1, 0, -1):
                    if q == p:
                        continue
                    usual = (later[span][known & (phase == p)] == q).mean() * 100
                    row[f'{PHASE[q]} in {span}d %'] = (later[span][known & here] == q).mean() * 100
                    row[f'usual {PHASE[q]} {span}d %'] = usual
            rows.append(row)
    return pd.DataFrame(rows)


FILTERS = {   # name: (phase of the day, direction of the signal, the day) -> kept
    'with the phase': lambda phase, way, days: phase == way,
    'not against the phase': lambda phase, way, days: phase != -way,
    'against the phase': lambda phase, way, days: phase == -way,
    'sideways only': lambda phase, way, days: phase == 0,
    'phase at least 20 days old': lambda phase, way, days: days['age'].to_numpy() >= 20,
    'phase at least 40 days old': lambda phase, way, days: days['age'].to_numpy() >= 40,
    'no change in the last 5 days': lambda phase, way, days: ~(days['since_change'].to_numpy() <= 5),
    'change in the last 10 days': lambda phase, way, days: days['since_change'].to_numpy() <= 10,
    'changed into the direction, 10 days': lambda phase, way, days: (days['since_change'].to_numpy() <= 10) & (phase == way),
    'for comparison: with the 200-day average': lambda phase, way, days: np.where(way > 0, days['above200'].to_numpy(), ~days['above200'].to_numpy()),
    'with the phase and the 200-day average': lambda phase, way, days: (phase == way) & np.where(way > 0, days['above200'].to_numpy(), ~days['above200'].to_numpy()),
    'with the phase or the 200-day average': lambda phase, way, days: (phase == way) | np.where(way > 0, days['above200'].to_numpy(), ~days['above200'].to_numpy()),
}


def filter_table(days, masks, h, filters=None, least=60):
    """Per signal and filter: how many alarms stay, how often the kept and the left-out ones were right, their excess over A."""
    phase, rows = days['phase'].to_numpy(), []
    for name, (mask, sign) in masks.items():
        way = np.broadcast_to(np.asarray(sign), (len(days),))
        way = np.where(way == 0, 1, way)
        whole = cell(days, mask, sign, h, 'A')
        if whole['n'] < least:
            continue
        for label, rule in (filters or FILTERS).items():
            keep = np.asarray(rule(phase, way, days), bool)
            kept, left = cell(days, np.asarray(mask, bool) & keep, sign, h, 'A'), cell(days, np.asarray(mask, bool) & ~keep, sign, h, 'A')
            if kept['n'] < 30 or left['n'] < 30:
                continue
            gap, t = difference(kept, left, h)
            rows.append({'signal': name, 'filter': label, 'n all': whole['n'], 'kept %': kept['n'] / whole['n'] * 100,
                         'right all %': whole['right %'], 'right kept %': kept['right %'], 'right left out %': left['right %'],
                         'right kept - all': kept['right %'] - whole['right %'],
                         'excess A all': whole['excess A'], 'excess A kept': kept['excess A'], 'excess A left out': left['excess A'],
                         'excess kept - left out': gap, 't': t, 'worst kept': kept['worst %'], 'worst left out': left['worst %'],
                         'weeks kept': kept['weeks'], 'weeks left out': left['weeks']})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------ a weighted model

MODEL_ALARMS = ('121', '151', '301', '362', '331', '201', '321', '361', '332', '141')
SIMPLE = ('above200_way', 'ret60_way', 'from_high', 'rsi_way', 'activity', 'range')
PHASES = ('with', 'against', 'age', 'recent', 'pieces', 'before_with', 'before_against', 'with_young', 'against_young')


def model_events(days, h):
    """One row per alarm with a direction: the alarm, simple figures of the day, and what the phase adds."""
    parts = []
    for code in MODEL_ALARMS:
        mask = days[f'A{code}'].to_numpy()
        way = days['side'].to_numpy() if code == '141' else np.full(len(days), 1 if code in RISE else -1)
        index = np.flatnonzero(mask & (way != 0) & days[f'r{h}'].notna().to_numpy())
        part = days.iloc[index]
        w = way[index].astype(float)
        usual = part['usual_pct'].to_numpy(float)
        frame = pd.DataFrame({'asset': part['asset'].to_numpy(), 't': part['t'].to_numpy(), 'date': part['date'].to_numpy(),
                              'week': part['week'].to_numpy(), 'alarm': code, 'way': w,
                              'signed': w * part[f'r{h}'].to_numpy(float) - COSTS,
                              'excess': w * (part[f'r{h}'].to_numpy(float) - part[f'baseA_r{h}'].to_numpy(float)),
                              'above200_way': np.where(part['above200'].to_numpy(), w, -w),
                              'ret60_way': np.clip(w * part['ret60'].to_numpy(float) / (usual * 8), -3, 3),
                              'from_high': np.clip(part['from_high'].to_numpy(float) / (usual * 8), -3, 0),
                              'rsi_way': w * (part['rsi'].to_numpy(float) - 50) / 20, 'activity': part['activity'].to_numpy(float) / 5,
                              'range': np.log(np.clip(part['atr_pct'].to_numpy(float) / usual, 0.3, 3)),
                              'with': (part['phase'].to_numpy() == w).astype(float), 'against': (part['phase'].to_numpy() == -w).astype(float),
                              'age': part['age'].to_numpy(float) / 100,
                              'recent': (np.nan_to_num(part['since_change'].to_numpy(float), nan=99) <= 10).astype(float),
                              'pieces': (part['pieces'].to_numpy(float) - 2) / 2,
                              'before_with': (part['before_phase'].to_numpy(float) == w).astype(float),
                              'before_against': (part['before_phase'].to_numpy(float) == -w).astype(float)})
        frame['with_young'] = frame['with'] * (part['age'].to_numpy() < 20)
        frame['against_young'] = frame['against'] * (part['age'].to_numpy() < 20)
        parts.append(frame)
    events = pd.concat(parts, ignore_index=True).fillna(0.0)
    for code in MODEL_ALARMS:
        events[f'is{code}'] = (events['alarm'] == code).astype(float)
    return events


def columns_of(level):
    """0: the alarm alone; 1: plus simple figures; 2: plus the phase; 3: plus the phase per alarm."""
    names = [f'is{code}' for code in MODEL_ALARMS]
    if level >= 1:
        names += list(SIMPLE)
    if level >= 2:
        names += list(PHASES)
    return names


def design(events, level):
    x = events[columns_of(level)].to_numpy(float)
    if level >= 3:
        extra = [events[f'is{code}'].to_numpy() * events[name].to_numpy() for code in MODEL_ALARMS for name in ('with', 'against')]
        x = np.column_stack([x] + extra)
    return x


def fit(x, y, penalty):
    """Logistic regression with a penalty on the squared weights (the alarm columns stand for the constant)."""
    from scipy.optimize import minimize

    def loss(w):
        z = x @ w
        p = 1 / (1 + np.exp(-z))
        return -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).mean() + penalty * (w ** 2).mean(), x.T @ (p - y) / len(y) + 2 * penalty * w / len(w)

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B').x


def auc(score, y):
    order = pd.Series(score).rank().to_numpy()
    up, down = y.sum(), len(y) - y.sum()
    return (order[y == 1].sum() - up * (up + 1) / 2) / (up * down) if up and down else np.nan


def sorted_report(events, score, title):
    """How the alarms sorted by the model did: the better half against the other half, within each kind of alarm."""
    events = events.assign(score=score)
    events['top'] = events.groupby('alarm')['score'].transform(lambda s: s > s.median()).astype(bool)
    top, low = events[events['top']], events[~events['top']]
    if top.empty or low.empty:   # the alarm alone: the same figure for all alarms of a kind
        print(f"   {title}: AUC {auc(score, (events['signed'] > 0).to_numpy(float)):.3f} (no order within a kind of alarm)")
        return {'auc': auc(score, (events['signed'] > 0).to_numpy(float))}
    weekly = events.groupby(['week', 'top'])['excess'].mean().unstack()
    gap = (weekly[True] - weekly[False]).dropna()
    t = gap.mean() / gap.std(ddof=1) * np.sqrt(len(gap)) if len(gap) > 2 else np.nan
    print(f"   {title}: AUC {auc(score, (events['signed'] > 0).to_numpy(float)):.3f} | right: better half {100 * (top['signed'] > 0).mean():.1f} %, "
          f"other half {100 * (low['signed'] > 0).mean():.1f} % | excess over A: {top['excess'].mean():+.2f} against {low['excess'].mean():+.2f} "
          f"(weekly gap {gap.mean():+.2f}, t {t:.2f}, {len(gap)} weeks) | n {len(events)}")
    keys = ['alarm', 'block'] if 'block' in events else ['alarm']   # the order within a kind of alarm and a time block: 0.5 = none
    inside = [(auc(group['score'].to_numpy(), (group['signed'] > 0).to_numpy(float)), len(group)) for _, group in events.groupby(keys)
              if group['score'].nunique() > 1]
    inside = [(value, count) for value, count in inside if np.isfinite(value)]
    return {'auc': auc(score, (events['signed'] > 0).to_numpy(float)),
            'auc within a kind of alarm': sum(v * c for v, c in inside) / sum(c for _, c in inside) if inside else np.nan,
            'gap right': 100 * ((top['signed'] > 0).mean() - (low['signed'] > 0).mean()), 'gap excess': gap.mean(), 't': t}


def model_search(days, h, penalties=(0.3, 3.0), blocks=4):
    """Search part: each of four time blocks is judged by a model fitted on the other three (60 days left out at the seams)."""
    events = model_events(days, h).sort_values('date').reset_index(drop=True)
    y = (events['signed'] > 0).to_numpy(float)
    stamp = (pd.to_datetime(events['date']) - pd.Timestamp('2000-01-01')).dt.days.to_numpy()
    edges = np.quantile(stamp, np.linspace(0, 1, blocks + 1))
    block = np.clip(np.searchsorted(edges, stamp, side='right') - 1, 0, blocks - 1)
    events['block'] = block
    gap = 90   # calendar days: about 60 trading days
    print(f'   {len(events)} alarms, right {100 * y.mean():.1f} %')
    rows = []
    for penalty in penalties:
        for level in (0, 1, 2, 3):
            x = design(events, level)
            score = np.zeros(len(events))
            for k in range(blocks):
                inside = block == k
                low, high = stamp[inside].min(), stamp[inside].max()
                train = ~inside & ((stamp < low - gap) | (stamp > high + gap))
                score[inside] = x[inside] @ fit(x[train], y[train], penalty)
            rows.append({'penalty': penalty, 'level': level, 'alarms': len(events), 'right %': 100 * y.mean(),
                         **sorted_report(events, score, f'penalty {penalty}, level {level}')})
    return rows


def show(frame, columns=None, digits=2):
    with pd.option_context('display.width', 260, 'display.max_columns', 60, 'display.max_rows', 500):
        print((frame if columns is None else frame[[c for c in columns if c in frame]]).round(digits).to_string(index=False))


# ------------------------------------------------------------------------------------------------- the frozen candidates

def all_masks(days):
    """Every signal of the rule, the sums of signals and the alarms with other limits."""
    masks = with_groups(days, signals(days))
    masks.update(other_limits(days))
    return masks


CONDITIONS = {   # name: (days, direction of the signal per day) -> the days of the condition
    'with the phase': lambda days, way: days['phase'].to_numpy() == way,
    'against the phase': lambda days, way: days['phase'].to_numpy() == -way,
    'not against the phase': lambda days, way: days['phase'].to_numpy() != -way,
    'rising phase': lambda days, way: days['phase'].to_numpy() == 1,
    'sideways phase': lambda days, way: days['phase'].to_numpy() == 0,
    'falling phase': lambda days, way: days['phase'].to_numpy() == -1,
    'falling phase younger than 20 days': lambda days, way: (days['phase'].to_numpy() == -1) & (days['age'].to_numpy() < 20),
    'falling phase younger than 15 days': lambda days, way: (days['phase'].to_numpy() == -1) & (days['age'].to_numpy() < 15),
    'changed into the direction, 10 days': lambda days, way: (days['since_change'].to_numpy() <= 10) & (days['phase'].to_numpy() == way),
}
CANDIDATES = [   # frozen in docs/dev/backtesting.md on 25/12/2026, before a test part was opened
    {'name': '1 UP at a support in a falling phase, 20 d', 'signal': 'UP at a support (No. 7, 13, 28)', 'condition': 'falling phase', 'h': 20, 'kind': 'return'},
    {'name': '2 UP at a support in a falling phase, 60 d', 'signal': 'UP at a support (No. 7, 13, 28)', 'condition': 'falling phase', 'h': 60, 'kind': 'return'},
    {'name': '3 rise alarms in a falling phase, 60 d', 'signal': 'ALL rise alarms', 'condition': 'falling phase', 'h': 60, 'kind': 'return'},
    {'name': '4 fall alarms in a falling phase younger than 20 days, 60 d', 'signal': 'ALL fall alarms', 'condition': 'falling phase younger than 20 days',
     'h': 60, 'kind': 'return'},
    {'name': '5 ROC5 above +5 % in a falling phase, 20 d', 'signal': 'ROC5>+5', 'condition': 'falling phase', 'h': 20, 'kind': 'return'},
    {'name': '6 No. 21 new 52-week high in a sideways phase, 20 d', 'signal': 'No. 21 new 52-week high', 'condition': 'sideways phase', 'h': 20,
     'kind': 'return'},
    {'name': '7 filter: rise alarms not against the phase, 20 d', 'signal': 'ALL rise alarms', 'condition': 'not against the phase', 'h': 20, 'kind': 'filter'},
    {'name': '8 filter: fall alarms with the phase, 20 d', 'signal': 'ALL fall alarms', 'condition': 'with the phase', 'h': 20, 'kind': 'filter'},
    {'name': '9 filter: fall alarms after a change into their direction, 20 d', 'signal': 'ALL fall alarms',
     'condition': 'changed into the direction, 10 days', 'h': 20, 'kind': 'filter'},
    {'name': '10 risk: a falling phase, 20 d (against A)', 'signal': None, 'way': 1, 'condition': 'falling phase', 'h': 20, 'kind': 'risk', 'base': 'A'},
    {'name': '11 risk: a falling phase younger than 15 days, 20 d (against A)', 'signal': None, 'way': 1,
     'condition': 'falling phase younger than 15 days', 'h': 20, 'kind': 'risk', 'base': 'A'},
    {'name': '12 risk: UP at a support in a falling phase, 60 d', 'signal': 'UP at a support (No. 7, 13, 28)', 'condition': 'falling phase', 'h': 60,
     'kind': 'risk'},
]
CUTS = {'search': None, 'to 12/2019': ('2000-01-01', '2019-12-31'), 'from 01/2020': ('2020-01-01', '2100-01-01'), 'no 02-06/2020': 'without'}


def robust(kind='real'):
    """The candidates in the search part and in pieces of it (each with its own comparisons): one episode or more?"""
    raw = pd.read_pickle(part_path(kind, 'search'))
    rows = []
    for label, cut in CUTS.items():
        part = raw if cut is None else raw[(raw['date'] < '2020-02-15') | (raw['date'] > '2020-06-30')] if cut == 'without' else \
            raw[(raw['date'] >= cut[0]) & (raw['date'] <= cut[1])]
        days = prepare(part.reset_index(drop=True))
        masks = all_masks(days)
        for candidate in CANDIDATES:
            found = judged(days, candidate, masks)
            rows.append({'candidate': candidate['name'], 'kind': candidate['kind'], 'h': candidate['h'], 'part': label,
                         **{k: v for k, v in found.items() if not k.startswith('_')}})
    return pd.DataFrame(rows)


def judged(days, candidate, masks=None):
    """One candidate in one part of the days: the figure the rule looks at and the cells behind it."""
    masks = all_masks(days) if masks is None else masks
    h, base = candidate['h'], candidate.get('base', 'B')
    if candidate.get('signal'):
        mask, sign = masks[candidate['signal']]
    else:   # the condition alone (a phase, its age): every day of it, read in the direction `way`
        mask, sign = np.ones(len(days), bool), candidate['way']
    way = np.broadcast_to(np.asarray(sign), (len(days),))
    inside = np.asarray(CONDITIONS[candidate['condition']](days, np.where(way == 0, 1, way)), bool)
    mask = np.asarray(mask, bool)
    if candidate['kind'] == 'filter':
        whole, kept, left = (cell(days, m, sign, h, 'A') for m in (mask, mask & inside, mask & ~inside))
        if min(whole['n'], kept['n'], left['n']) == 0:
            return {'effect': np.nan, 'weeks': 0, 'n': kept['n']}
        return {'effect': kept['right %'] - whole['right %'], 'weeks': kept['weeks'], 'n': kept['n'], 'independent': kept['independent'],
                'right %': kept['right %'], 'right all %': whole['right %'], 'right left out %': left['right %'],
                'avg %': kept['avg %'], 'worst %': kept['worst %'], 'excess A kept': kept['excess A'], 'excess A all': whole['excess A'],
                'excess A left out': left['excess A'], '_excess': kept['_excess'], '_weeks': kept['_weeks']}
    one = cell(days, mask & inside, sign, h, base)
    if not one['n']:
        return {'effect': np.nan, 'weeks': 0, 'n': 0}
    key = 'A' if base == 'A' else 'B'   # A: the condition is the phase itself, then B would compare it with itself
    effect = one[f'worst - normal {key}'] if candidate['kind'] == 'risk' else one[f'excess {key}']
    return {'effect': effect, 'weeks': one['weeks'], 'n': one['n'], 'independent': one['independent'], 'right %': one['right %'],
            'normal right %': one[f'normal right {key} %'], 'avg %': one['avg %'], 'excess': one[f'excess {key}'], 't': one[f't {key}'],
            'worst %': one['worst %'], 'worst - normal': one[f'worst - normal {key}'], 'worst tenth %': one['worst tenth %'],
            'worst - normal, weeks': one[f'worst - normal {key}, weeks'], 't worst': one[f't worst {key}'],
            '_excess': one['_excessA' if key == 'A' else '_excess'], '_weeks': one['_weeks']}


def same_day(days, mask, sign, h, least=5):
    """A comparison without time in it (added on 25/12/2026 after the coin-flip look, see the notes): the signed result of the
    independent events minus the mean of the other stocks that are in the same phase on the same day (at least `least` of
    them). Both sides are chosen with what is known that evening and run over the same days, so prices without memory give
    zero. Results as the difference to the stock's own ordinary day (A). Returns (mean over the weeks, t with the overlap,
    weeks, cases, the differences, their weeks)."""
    x = days[f'r{h}'].to_numpy(float) - days[f'baseA_r{h}'].to_numpy(float)
    known = np.isfinite(x)
    index = np.flatnonzero(np.asarray(mask, bool) & known)
    if not len(index):
        return np.nan, np.nan, 0, 0, np.array([]), np.array([])
    index = index[independent(days['asset'].to_numpy()[index], days['t'].to_numpy()[index], h)]
    way = np.broadcast_to(np.asarray(sign), (len(days),))[index].astype(float)
    way = np.where(way == 0, 1.0, way)
    frame = pd.DataFrame({'date': days['date'].to_numpy(), 'phase': days['phase'].to_numpy(), 'x': x})[known]
    whole = frame.groupby(['date', 'phase'])['x'].agg(['sum', 'size']).reindex(
        pd.MultiIndex.from_arrays([days['date'].to_numpy()[index], days['phase'].to_numpy()[index]]))
    others = whole['size'].to_numpy(float) - 1
    normal = (whole['sum'].to_numpy(float) - x[index]) / np.where(others > 0, others, np.nan)
    good = others >= least
    difference_, weeks = way[good] * (x[index][good] - normal[good]), days['week'].to_numpy()[index][good]
    mean, _, robust_t, count = weekly_t(difference_, weeks, h)
    return mean, robust_t, count, int(good.sum()), difference_, weeks


def neutral(kind='real'):
    """The return candidates once more, against the other stocks in the same phase on the same day, beside the comparisons A
    and B of the rule. Coin-flip prices are counted for the search period only. No say in the verdict of the rule."""
    names = ('search', 'test1', 'test2') if kind == 'real' else ('search',)
    parts = {name: prepare(pd.read_pickle(part_path(kind, name))) for name in names}
    masks = {name: all_masks(days) for name, days in parts.items()}
    rows = []
    for candidate in CANDIDATES:
        if candidate['kind'] != 'return':
            continue
        kept = {}
        for name, days in parts.items():
            mask, sign = masks[name][candidate['signal']]
            way = np.broadcast_to(np.asarray(sign), (len(days),))
            inside = np.asarray(mask, bool) & np.asarray(CONDITIONS[candidate['condition']](days, np.where(way == 0, 1, way)), bool)
            old = cell(days, inside, sign, candidate['h'], 'B')
            mean, robust_t, weeks, cases, values, when = same_day(days, inside, sign, candidate['h'])
            kept[name] = (values, when)
            rows.append({'candidate': candidate['name'], 'h': candidate['h'], 'kind': kind, 'part': name, 'excess B': old.get('excess B'),
                         't B': old.get('t B'), 'excess A': old.get('excess A'), 't A': old.get('t A'), 'same day': mean,
                         't same day': robust_t, 'weeks': weeks, 'cases': cases})
        if 'test1' in kept and 'test2' in kept:
            mean, _, robust_t, weeks = weekly_t(np.concatenate([kept['test1'][0], kept['test2'][0]]),
                                               np.concatenate([kept['test1'][1], kept['test2'][1]]), candidate['h'])
            rows.append({'candidate': candidate['name'], 'h': candidate['h'], 'kind': kind, 'part': 'both tests', 'same day': mean,
                         't same day': robust_t, 'weeks': weeks, 'cases': len(kept['test1'][0]) + len(kept['test2'][0])})
    return pd.DataFrame(rows)


def verdict(candidate, found):
    """The rule of the backtesting notes, word for word. `found`: {'search' | 'test1' | 'test2': judged(...)}."""
    tests = [found['test1'], found['test2']]
    sign = np.sign(found['search']['effect'])
    reasons = []
    if any(part['weeks'] < 30 for part in tests):
        reasons.append('fewer than 30 weeks')
    if any(not np.isfinite(part['effect']) or np.sign(part['effect']) != sign for part in tests):
        reasons.append('sign differs from the search part')
    together = np.nan
    if candidate['kind'] == 'return':
        need = 1.0 if candidate['h'] == 20 else 1.5
        if any(not sign * part['effect'] >= need for part in tests):
            reasons.append(f'excess below {need} points')
        if all('_excess' in part for part in tests):
            together = weekly_t(np.concatenate([part['_excess'] for part in tests]),
                                np.concatenate([part['_weeks'] for part in tests]), candidate['h'])[2]
        if not sign * together >= 3.0:
            reasons.append('t of both tests below 3.0')
    elif candidate['kind'] == 'filter':
        if any(not part['effect'] >= 3.0 for part in tests):
            reasons.append('kept alarms not 3 points more often right')
        if any(not part.get('excess A kept', np.nan) >= part.get('excess A all', np.nan) for part in tests):
            reasons.append('excess of the kept alarms lower than of all')
        if any(not part.get('excess A left out', np.nan) <= 0 for part in tests):
            reasons.append('left-out alarms better than an ordinary day')
    else:
        if any(not sign * part['effect'] >= 2.0 for part in tests):
            reasons.append('lowest point less than 2 points from normal')
    return ('holds' if not reasons else 'fails: ' + '; '.join(reasons)), together


def by_year(days, candidates, part):
    """Beside the verdict, without a say in it: each candidate in each calendar year of a part (the comparisons A and B from
    the days of that year only). One episode or more?"""
    rows = []
    for year, piece in days.groupby(days['date'].dt.year):
        if piece['week'].nunique() < 20:
            continue
        one = prepare(piece.reset_index(drop=True))
        masks = all_masks(one)
        for candidate in candidates:
            found = judged(one, candidate, masks)
            rows.append({'candidate': candidate['name'], 'kind': candidate['kind'], 'h': candidate['h'], 'part': part, 'year': int(year),
                         **{k: v for k, v in found.items() if not k.startswith('_')}})
    return rows


def judge(candidates=None, kind='real', parts=None):
    """Opens the test parts (once: every opening is noted) and judges the frozen candidates. `parts` only for a dry run.
    Returns the verdicts and the table by calendar year."""
    candidates = CANDIDATES if candidates is None else candidates
    if parts is None:
        parts = {'search': search(kind), 'test1': open_test('test1', f'{len(candidates)} frozen candidates', kind),
                 'test2': open_test('test2', f'{len(candidates)} frozen candidates', kind)}
        late = parts['test2']
        parts['test2 from 2022'] = prepare(late[late['date'] >= TEST_START].reset_index(drop=True))
    masks = {name: all_masks(days) for name, days in parts.items()}
    rows = []
    for candidate in candidates:
        found = {name: judged(days, candidate, masks[name]) for name, days in parts.items()}
        result, together = verdict(candidate, found)
        for name, part in found.items():
            rows.append({'candidate': candidate['name'], 'kind': candidate['kind'], 'h': candidate['h'], 'part': name,
                         **{k: v for k, v in part.items() if not k.startswith('_')},
                         't both tests': together if name == 'test2' else np.nan, 'verdict': result if name == 'test2' else ''})
    years = [row for name in ('search', 'test1', 'test2') for row in by_year(parts[name], candidates, name)]
    return pd.DataFrame(rows), pd.DataFrame(years)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'panel' and (sys.argv[2] == 'real' or sys.argv[2].startswith('coin')):
        panel(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == 'robust':
        result = robust(sys.argv[2] if len(sys.argv) > 2 else 'real')
        result.to_csv(os.path.join(ps.RESULTS, 'robust.csv' if len(sys.argv) < 3 or sys.argv[2] == 'real' else f'robust_{sys.argv[2]}.csv'), index=False)
        show(result, ['candidate', 'part', 'effect', 'weeks', 'n', 'independent', 'right %', 'avg %', 'excess', 't', 'worst %'])
    elif len(sys.argv) > 1 and sys.argv[1] == 'neutral':
        kind = sys.argv[2] if len(sys.argv) > 2 else 'real'
        result = neutral(kind)
        result.to_csv(os.path.join(ps.RESULTS, f'neutral_{kind}.csv'), index=False)
        show(result)
    elif len(sys.argv) > 1 and sys.argv[1] == 'candidates':
        result, years = judge()
        result.to_csv(os.path.join(ps.RESULTS, 'candidates_result.csv'), index=False)
        years.to_csv(os.path.join(ps.RESULTS, 'candidates_years.csv'), index=False)
        show(result)
        show(years.pivot_table(index=['candidate', 'part'], columns='year', values='effect', sort=False).reset_index())
    else:
        print(__doc__)
