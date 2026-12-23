"""Description with a control group (written down 23/12/2026 before running, docs/dev/backtesting.md "What a trend
turn looks like, real and failed"): the user's question what typically happens at a trend turn - a steady rise
supported by volume? In hindsight every turn looks clear, so real turns are compared with failed ones on the day on
which both looked the same: the first close 10 % above the low of a downtrend. Seven marks known on that day.
Price files of 20/12/2026 (no download). Not part of the program.
Run: python backtests/trend_turns.py"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, baseline, forward, judge, trials_total   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

TEST = 'What a trend turn looks like, real and failed'
UNIVERSES = ('assets', 'neutral')
OWN_TRIALS = 8
FALL, HIGH_DAYS = 0.20, 120        # a downtrend: this far below the highest close of these days
BOUNCE, TURN = 0.10, 0.25          # decision day and real turn: this far above the low
MAX_DAYS = 250                     # neither turn nor new low within these days: left out
BEFORE, AFTER = 40, 60             # the path around the low
MARKS = {'steady_volume': "1 steady and with volume (the user's idea)", 'steady': '2 steady rise',
         'volume': '3 volume above usual', 'buyers': "4 more volume on rising days", 'climax': '5 selling climax at the low',
         'divergence': '6 RSI divergence', 'sma200_up': '7 rising 200-day average'}
DRAWS, LEVEL = 5000, 1 - 0.05 / 7


def load(universe_name):
    with open(os.path.join(RESULTS, f'prices_{universe_name}_v3.pkl'), 'rb') as file:
        return pickle.load(file)


def decision_days(close):
    """[(decision day, day of the low, day of the high, outcome, day of the outcome)] of one price series; outcome
    'real', 'failed' or 'open'. The decision day uses only closes up to it."""
    found, state, reference, low_day, high_day, day = [], 'none', 0, None, None, None
    for t in range(1, len(close)):
        if state == 'none':
            start = max(reference, t - HIGH_DAYS)
            high = start + int(np.argmax(close[start:t + 1]))
            if close[t] <= (1 - FALL) * close[high]:
                state, low_day, high_day = 'down', t, high
            continue
        if close[t] < close[low_day]:
            if state == 'test':
                found.append((day, low_day, high_day, 'failed', t))
            state, low_day = 'down', t
        elif state == 'down' and close[t] >= (1 + BOUNCE) * close[low_day]:
            if close[t] >= (1 + TURN) * close[low_day]:   # both on one day: nothing to decide
                state, reference = 'none', low_day
            else:
                state, day = 'test', t
        elif state == 'test' and close[t] >= (1 + TURN) * close[low_day]:
            found.append((day, low_day, high_day, 'real', t))
            state, reference = 'none', low_day
        elif state == 'test' and t - day >= MAX_DAYS:
            found.append((day, low_day, high_day, 'open', t))
            state, reference = 'none', t
    if state == 'test':
        found.append((day, low_day, high_day, 'open', len(close) - 1))
    return found


def features(full, day, low_day, high_day):
    """The figures behind the marks from the values up to the decision day; None without enough history or volume."""
    if low_day < 60:
        return None
    close, volume = full['Price'].to_numpy(float), full['Volume'].to_numpy(float)
    before = volume[low_day - 59:low_day + 1]
    since = volume[low_day + 1:day + 1]
    if np.isnan(before).any() or np.isnan(since).any() or before.mean() <= 0 or since.mean() <= 0:
        return None
    steps = np.diff(np.log(close[low_day:day + 1]))
    rsi = full['RSI14'].to_numpy(float)
    sma200 = full['SMA200'].to_numpy(float)
    return {'days': day - low_day, 'fall': (close[low_day] / close[high_day] - 1) * 100,
            'largest': steps.max() / steps.sum() * 100, 'volume_ratio': since.mean() / before.mean(),
            'buyer_ratio': since[steps > 0].mean() / since.mean(),
            'climax_ratio': before[-5:].max() / before.mean(),
            'divergence': bool(rsi[low_day] >= np.nanmin(rsi[high_day:low_day + 1]) + 3),
            'sma200_up': bool(sma200[day] > sma200[day - 20]) if day >= 220 else None}


def path(full, low_day):
    """Price (low = 100) and volume (mean of the 60 days before the window = 1) from BEFORE to AFTER days."""
    first, last = low_day - BEFORE, low_day + AFTER
    if first < 60 or last >= len(full):
        return None
    close, volume = full['Price'].to_numpy(float), full['Volume'].to_numpy(float)
    usual = np.nanmean(volume[first - 60:first])
    return close[first:last + 1] / close[low_day] * 100, volume[first:last + 1] / usual if usual > 0 else None


def collect(universe_name):
    rows, paths, data = [], [], load(universe_name)
    for ticker, (_, df) in data.items():
        full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
        close = full['Price'].to_numpy(float)
        if len(close) < 400 or np.isnan(close).any():
            print('left out:', ticker)
            continue
        fast, slow, sma200 = (full[column].to_numpy(float) for column in ('Fast EMA', 'Slow EMA', 'SMA200'))
        for day, low_day, high_day, outcome, end in decision_days(close):
            row = features(full, day, low_day, high_day)
            if row is None:
                continue
            later = np.arange(low_day + 1, min(len(close), low_day + MAX_DAYS + 1))
            cross = next((u for u in later if fast[u] > slow[u] and fast[u - 1] <= slow[u - 1]), None)
            above = next((u for u in later if close[u] > sma200[u]), None)
            rows.append(dict(row, asset=ticker, t=day, date=full['Date'].iloc[day], outcome=outcome, until=end - day,
                             cross_days=np.nan if cross is None else cross - low_day,
                             cross_rise=np.nan if cross is None else (close[cross] / close[low_day] - 1) * 100,
                             above_days=np.nan if above is None else above - low_day,
                             above_rise=np.nan if above is None else (close[above] / close[low_day] - 1) * 100,
                             retest=bool(close[day:end + 1].min() <= 1.03 * close[low_day])))
            paths.append(path(full, low_day))
    frame = pd.DataFrame(rows)
    frame['date'] = pd.to_datetime(frame['date'])
    return frame, paths, data


def month_range(part, mark, seed=1):
    """Difference of the shares of real turns (with minus without the mark, points) and its range over whole
    calendar months drawn with replacement."""
    months = part['date'].dt.to_period('M')
    table = pd.DataFrame({'month': months, 'with': part[mark], 'real': part['real']})
    sums = np.array([[g[g['with']]['real'].sum(), g['with'].sum(), g[~g['with']]['real'].sum(), (~g['with']).sum()]
                     for _, g in table.groupby('month')], dtype=float)
    total = sums.sum(axis=0)
    difference = (total[0] / total[1] - total[2] / total[3]) * 100
    drawn = sums[np.random.default_rng(seed).integers(0, len(sums), (DRAWS, len(sums)))].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        values = (drawn[:, 0] / drawn[:, 1] - drawn[:, 2] / drawn[:, 3]) * 100
    low, high = np.nanquantile(values, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
    return difference, low, high, len(sums)


def main():
    pd.set_option('display.width', 250)
    collected = {name: collect(name) for name in UNIVERSES}
    pooled = pd.concat([frame for frame, _, _ in collected.values()]).drop_duplicates(['asset', 't'])
    cut = {column: pooled[column].median() for column in ('largest', 'volume_ratio', 'buyer_ratio', 'climax_ratio')}
    print('medians of all decision days:', {key: round(value, 2) for key, value in cut.items()})
    passed = {mark: [] for mark in MARKS}
    events_of, summary = {}, []
    for name, (frame, paths, _) in collected.items():
        frame['steady'] = frame['largest'] <= cut['largest']
        frame['volume'] = frame['volume_ratio'] > cut['volume_ratio']
        frame['steady_volume'] = frame['steady'] & frame['volume']
        frame['buyers'] = frame['buyer_ratio'] > cut['buyer_ratio']
        frame['climax'] = frame['climax_ratio'] > cut['climax_ratio']
        frame['real'] = frame['outcome'] == 'real'
        frame.to_csv(os.path.join(RESULTS, f'trend_turns_{name}.csv'), sep=';', index=False)
        with open(os.path.join(RESULTS, f'trend_turns_paths_{name}.pkl'), 'wb') as file:
            pickle.dump(paths, file)
        closed = frame[frame['outcome'] != 'open']
        real, failed = closed[closed['real']], closed[~closed['real']]
        print(f"\n######## {name}: {frame['asset'].nunique()} stocks, {len(frame)} decision days, "
              f"{(frame['outcome'] == 'open').sum()} open; real {len(real)} ({len(real) / len(closed) * 100:.0f} %), "
              f"failed {len(failed)}; {closed['date'].dt.to_period('M').nunique()} months")
        columns = ['days', 'fall', 'largest', 'volume_ratio', 'buyer_ratio', 'climax_ratio', 'until', 'cross_days',
                   'cross_rise', 'above_days', 'above_rise']
        print(pd.DataFrame({'real': real[columns].median(), 'failed': failed[columns].median()}).round(2).T.to_string())
        print(f"back to within 3 % of the low after the decision day: real {real['retest'].mean() * 100:.0f} %")
        middle = closed['date'].sort_values().iloc[len(closed) // 2]
        halves = (closed[closed['date'] < middle], closed[closed['date'] >= middle])
        for mark, label in MARKS.items():
            known = closed.dropna(subset=[mark]).assign(**{mark: lambda x: x[mark].astype(bool)})
            difference, low, high, months = month_range(known, mark)
            parts = []
            for half in halves:
                half = half.dropna(subset=[mark])
                has = half[mark].astype(bool)
                parts.append((half[has]['real'].mean() - half[~has]['real'].mean()) * 100)
            has = known[mark]
            ok = min(parts) >= 10 and low > 0
            passed[mark].append(ok)
            summary.append({'list': name, 'mark': label, 'n with': int(has.sum()), 'n without': int((~has).sum()),
                            'real % with': known[has]['real'].mean() * 100,
                            'real % without': known[~has]['real'].mean() * 100, 'difference': difference,
                            'range low': low, 'range high': high, 'first half': parts[0], 'second half': parts[1],
                            'months': months, 'passed': ok})
        events_of[name] = frame[frame['steady_volume']]
    table = pd.DataFrame(summary)
    table.to_csv(os.path.join(RESULTS, 'trend_turns_marks.csv'), sep=';', index=False)
    print('\n' + table.round(1).to_string(index=False))
    print('\nmarks that tell real from failed in both lists:',
          [MARKS[mark] for mark, oks in passed.items() if all(oks)] or 'none')
    n_trials = trials_total(OWN_TRIALS, TEST)
    for name, (_, _, data) in collected.items():
        base = {ticker: baseline(df, (20, 60)) for ticker, (_, df) in data.items()}
        events = []
        for row in events_of[name].itertuples():
            result = forward(data[row.asset][1], row.t, 1, (20, 60))
            if result is not None:
                events.append(dict(result, asset=row.asset, t=row.t, date=row.date, sign=1, kind=MARKS['steady_volume']))
        judge(pd.DataFrame(events), base, (20, 60), n_trials, name)


if __name__ == '__main__':
    main()
