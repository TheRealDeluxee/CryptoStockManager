"""Backtest (written down 23/12/2026 before running, docs/dev/backtesting.md "Chart Activity from 0 to 15 and the
situation"): Chart Activity without a sign, the six situations and the two alarms that stand on them, each day computed
with the functions of the program (func.activity_of, old_situation.situation; 250 values, the last 100 as the window), on the
prices of the exchange; crypto without daily high and low, as in the program. First the same counts on coin-flip prices
(rule 22), then the results after 20 and 60 days (8 trials) and the old alarms against the new ones. Price files of
20/12/2026 (no download). Not part of the program.
Run: python backtests/situation.py days real|coin     (every day of every asset, about ten minutes each)
     python backtests/situation.py check              (the two alarms as func.alarm gives them)
     python backtests/situation.py count              (real days next to coin-flip days)
     python backtests/situation.py judge              (results; old against new alarms)
     python backtests/situation.py more               (how often the further situations of func.other_situation come,
                                                       real and coin-flip days, no results; needs both "days" files)
     python backtests/situation.py now                (how often the names of func.find_situation come since 0.1.42b4)
All but the last use the rules with points of 0.1.42b3 (old_situation.py), the ones that were tested."""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, baseline, compare_methods, evaluate, forward, judge, trials_total   # noqa: E402
import old_score   # noqa: E402
import old_situation   # noqa: E402  (the rules of 0.1.42b3 with points: the ones tested)

sys.path.insert(0, ROOT)
import func   # noqa: E402

TEST = 'Chart Activity 0-15 and the situation'
OWN_TRIALS = 8
UNIVERSES = ('assets', 'neutral', 'crypto')
HISTORY, HORIZONS = 250, (20, 60)
NOW_DAYS = 250
PRICES = ('Price', 'PriceHigh', 'PriceLow')
EMPTY = {'name': '', 'points': 0, 'direction': 0}


def prices(universe):
    with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
        return {ticker: df.reset_index(drop=True) for ticker, (_, df) in pickle.load(file).items()}


def analysed(df, universe):
    """The prices the program analyses: the exchange's own, crypto with closes only."""
    if universe == 'crypto':
        return df.drop(columns=[c for c in ('PriceHigh', 'PriceLow', 'PriceOpen') if c in df])
    return func.exchange_prices(df)


def coin_flip(df, seed):
    """Rule 22: order, size, high-low range and volume of the real days stay, a coin decides whether a day goes up or
    down (the day mirrored around the asset's average daily change)."""
    df = df.copy()
    before = df['Price'].shift(1)
    logs = {c: np.log(df[c] / before) for c in PRICES if c in df}
    middle = logs['Price'].mean()
    turned = np.random.default_rng(seed).random(len(df)) < 0.5
    mirrored = {c: 2 * middle - values for c, values in logs.items()}
    if 'PriceHigh' in logs:   # the high of a mirrored day is its low turned round
        mirrored['PriceHigh'], mirrored['PriceLow'] = mirrored['PriceLow'], mirrored['PriceHigh']
    steps = {c: np.where(turned, mirrored[c], logs[c]) for c in logs}
    close = df['Price'].iloc[0] * np.exp(np.r_[0, np.cumsum(steps['Price'][1:])])
    start = np.r_[close[0], close[:-1]]
    for column, values in steps.items():
        df[column] = close if column == 'Price' else np.r_[df[column].iloc[0], (start * np.exp(values))[1:]]
    return df


def windows(full, t):
    history = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
    return history, func.cut_to_window(history)


def add_alarms(full, out):
    """The two alarms (Activity>6 as in 0.1.42b3: with an upward situation, above the SMA200) and the old ones, as
    func.alarm: it reads the days before from the shortened window (99 to 90 values), so a day at the limit can count
    differently than the number shown on that day."""
    def six(rows):   # one of the six; the program showed no other names then
        return old_situation.situation(func.cut_to_window(rows), func.support_resistance(rows), old_situation.earlier_zones(rows))

    ema = full['Fast EMA'].to_numpy(float)
    limit, found = func.SCORE_LIMIT, []
    for row in out.itertuples():
        turned = ema[row.t] > ema[row.t - 1] and ema[row.t - 1] <= ema[row.t - 2]
        up, old_up = row.uptrend and row.activity > limit and row.direction > 0, row.uptrend and row.old > limit
        if not (turned or up or old_up):
            found.append((False,) * 4)
            continue
        history, window = windows(full, row.t)
        past = [window.iloc[:len(window) - back] for back in range(1, func.TURN_DAYS + 1)]
        if up:
            before = six(history.iloc[:-1])
            up = not (func.activity_of(past[0])[0] > limit and before and before['direction'] > 0)
        found.append((up, turned and any(value > limit and side < 0 for value, side in map(func.activity_of, past)),
                      old_up and old_score.score_only(past[0]) <= limit,
                      turned and any(old_score.score_only(one) <= -limit for one in past)))
    names = ['activity6', 'oversold', 'old_activity6', 'old_oversold']
    out[names] = np.array(found, dtype=bool).reshape(-1, 4)
    return out


def days_of(item):
    """One row per day: what the program shows and what its two alarms need."""
    universe, ticker, df, kind = item
    data = analysed(df, universe)
    if kind == 'coin':
        data = coin_flip(data, seed=sum(map(ord, ticker)))
    full = func.calc_indicator_fuctions(data.copy())
    rows = []
    for t in range(HISTORY - 1, len(full)):
        history, window = windows(full, t)
        try:
            activity, side = func.activity_of(window)
            found = old_situation.situation(window, func.support_resistance(history), old_situation.earlier_zones(history)) or EMPTY
            before = old_score.score_only(window)
        except ValueError:
            continue
        rows.append((universe, ticker, t, full['Date'].iloc[t], activity, side, found['name'], found['points'],
                     found['direction'], before, not window['Price'].iloc[-1] <= window['SMA200'].iloc[-1]))
    out = pd.DataFrame(rows, columns=['universe', 'asset', 't', 'date', 'activity', 'side', 'name', 'points', 'direction',
                                      'old', 'uptrend'])
    return add_alarms(full, out[out['t'] >= HISTORY + 10].reset_index(drop=True))


def path(kind):
    return os.path.join(RESULTS, f'situation_days_{kind}.pkl')


def make_days(kind):
    items, seen = [], set()
    for universe in UNIVERSES:
        for ticker, df in prices(universe).items():
            if 'PriceLow' in df and 'PriceOpen' in df:
                items.append((universe, ticker, df, kind))
                seen.add(ticker)
    parts = []
    with ProcessPoolExecutor(8) as pool:
        for part in pool.map(days_of, items, chunksize=1):
            parts.append(part)
            if len(parts) % 20 == 0:
                print(len(parts), 'of', len(items), flush=True)
    days = pd.concat(parts, ignore_index=True)
    days.to_pickle(path(kind))
    print(kind, len(days), 'days', len(seen), 'assets')


def more_of(item):
    """The further situation of each day without one of the six (counting only)."""
    universe, ticker, df, kind, quiet = item
    data = analysed(df, universe)
    if kind == 'coin':
        data = coin_flip(data, seed=sum(map(ord, ticker)))
    full = func.calc_indicator_fuctions(data.copy())
    rows = []
    for t in quiet:
        history = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        found = old_situation.other_situation(history, None if universe == 'crypto' else func.chart_pattern(history))
        rows.append((universe, ticker, t, full['Date'].iloc[t], found['kind'] if found else '',
                     old_situation.situation_text(found)))
    return pd.DataFrame(rows, columns=['universe', 'asset', 't', 'date', 'name', 'text'])


def more():
    both = {}
    for kind in ('real', 'coin'):
        days = once(pd.read_pickle(path(kind)))
        data = {universe: prices(universe) for universe in UNIVERSES}
        items = [(universe, ticker, data[universe][ticker], kind, group.loc[group['name'] == '', 't'].tolist())
                 for (universe, ticker), group in days.groupby(['universe', 'asset'])]
        with ProcessPoolExecutor(8) as pool:
            found = pd.concat(list(pool.map(more_of, items, chunksize=1)), ignore_index=True)
        found.to_pickle(os.path.join(RESULTS, f'situation_more_{kind}.pkl'))
        both[kind] = (len(days), found)
        print(kind, len(days), 'days,', len(found), 'without one of the six', flush=True)
    rows = []
    for name in sorted(set(both['real'][1]['name']) | set(both['coin'][1]['name'])):
        if name:
            row = {'situation': name}
            for kind, (total, found) in both.items():
                first = starts(found, name)
                row[f'days % {kind}'] = (found['name'] == name).sum() / total * 100
                row[f'a year {kind}'] = first.sum() / (total / 252)
            rows.append(row)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    for kind, (total, found) in both.items():
        print(kind, 'one of the six on', round((1 - len(found) / total) * 100, 1), '% of the days, a further one on',
              round((found['name'] != '').sum() / total * 100, 1), '%')


def now_of(item):
    """find_situation() of a stretch of days of one asset (every day costs about 30 ms, so not all ten years)."""
    universe, ticker, df, kind = item
    data = analysed(df, universe)
    if kind == 'coin':
        data = coin_flip(data, seed=sum(map(ord, ticker)))
    full = func.calc_indicator_fuctions(data.copy())
    begin = int(np.random.default_rng(sum(map(ord, ticker))).integers(HISTORY + 10, len(full) - NOW_DAYS))
    rows = []
    for t in range(begin, begin + NOW_DAYS):
        history = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        found = func.find_situation(history, None if universe == 'crypto' else func.chart_pattern(history))
        rows.append((universe, ticker, t, full['Date'].iloc[t], found.get('name', ''), found.get('kind', ''), found.get('direction', 0),
                     func.situation_text(found)))
    return pd.DataFrame(rows, columns=['universe', 'asset', 't', 'date', 'name', 'kind', 'direction', 'text'])


def now():
    parts, seen = {}, set()
    items = [(universe, ticker, df) for universe in UNIVERSES for ticker, df in prices(universe).items()
             if 'PriceLow' in df and 'PriceOpen' in df and not (ticker in seen or seen.add(ticker))]
    with ProcessPoolExecutor(8) as pool:
        for kind in ('real', 'coin'):
            parts[kind] = pd.concat(list(pool.map(now_of, [(*item, kind) for item in items])), ignore_index=True)
            parts[kind].to_pickle(os.path.join(RESULTS, f'situation_now_{kind}.pkl'))
    table = {}
    for kind, days in parts.items():
        days['name'] = days['name'].where(~days['kind'].isin(['pattern completed', 'pattern forming']), days['kind'])
        for name in sorted(set(days['name'])):
            table.setdefault(name or '(none)', {}).update({f'days % {kind}': (days['name'] == name).mean() * 100,
                                                           f'a year {kind}': starts(days, name).sum() / (len(days) / 252)})
    print(pd.DataFrame(table).T.round(2).to_string())


def check():
    """The two alarms of random days and of alarm days against func.alarm. Activity>6 since 0.1.42b4: the number alone, on
    the first day above the limit (0.1.42b3, the tested form, was compared the same way: 500 days, none different)."""
    func.log_print = lambda *a, **k: None
    func.alert_settings = {key: ('alarm', 'alarm') for key in func.ALERTS}
    func.alert_scopes = {key: 'all' for key in func.ALERTS}
    days = pd.read_pickle(path('real'))
    alarms = days[days['activity6'] | days['oversold']]
    chosen = pd.concat([days.sample(300, random_state=1), alarms.sample(200, random_state=2)])
    data = {universe: prices(universe) for universe in UNIVERSES}
    fulls, wrong = {}, 0
    for row in chosen.itertuples():
        key = (row.universe, row.asset)
        if key not in fulls:
            fulls[key] = func.calc_indicator_fuctions(analysed(data[row.universe][row.asset], row.universe).copy())
        history, window = windows(fulls[key], row.t)
        sent, _, _ = func.alarm(window, row.asset, False, 0, 0, 0, '100d', None, func.support_resistance(history),
                                   'crypto' if row.universe == 'crypto' else 'stock')
        first = row.activity > func.SCORE_LIMIT >= func.activity_of(window.iloc[:-1])[0]
        if ('141' in sent, '151' in sent) != (first, row.oversold):
            wrong += 1
            print('different:', row.asset, row.date, sorted(sent), first, row.oversold)
    print(f'{len(chosen)} days compared with func.alarm, {wrong} different')


def once(days):
    """Each asset once (a stock of both lists counts in the first)."""
    return days.drop_duplicates(['asset', 'date'])


def starts(days, name):
    mask = days['name'] == name
    return mask & ~(mask.groupby([days['universe'], days['asset']]).shift(1, fill_value=False))


def count():
    pd.set_option('display.width', 200)
    both = {kind: once(pd.read_pickle(path(kind))) for kind in ('real', 'coin')}
    real = both['real']
    print(f"{len(real):,} days, {real['asset'].nunique()} assets\n\nChart Activity, share of the days in %:")
    print(pd.DataFrame({kind: days['activity'].value_counts(normalize=True).sort_index() * 100
                        for kind, days in both.items()}).fillna(0).round(2).T.to_string())
    words = {kind: days['activity'].map(func.activity_word).value_counts(normalize=True) * 100 for kind, days in both.items()}
    print(pd.DataFrame(words).round(1).to_string())
    stock = real['universe'] != 'crypto'
    print('above 6: stocks and ETFs', round((real['activity'][stock] > 6).mean() * 100, 2), '% | crypto',
          round((real['activity'][~stock] > 6).mean() * 100, 2), '%')
    above = real[real['activity'] > func.SCORE_LIMIT]
    print('above 6: side unclear on', round((above['side'] == 0).mean() * 100, 2), '% | no situation on',
          round((above['name'] == '').mean() * 100, 2), '% | side against the situation on',
          round((above['side'] * above['direction'] < 0).mean() * 100, 2), '%')
    rows = []
    for name in old_situation.SITUATIONS:
        row = {'situation': name}
        for kind, days in both.items():
            first = starts(days, name)
            row[f'days % {kind}'] = (days['name'] == name).mean() * 100
            row[f'a year {kind}'] = first.sum() / (len(days) / 252)
            row[f'lasts {kind}'] = (days['name'] == name).sum() / max(first.sum(), 1)
        rows.append(row)
    print('\nsituations: share of the days, starts a year per asset, mean length in days')
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    for kind, days in both.items():
        print(kind, 'any situation on', round((days['name'] != '').mean() * 100, 1), '% of the days; a year per asset:',
              ', '.join(f"{alarm} {days[alarm].sum() / (len(days) / 252):.2f}"
                        for alarm in ('activity6', 'old_activity6', 'oversold', 'old_oversold')))
    for new, old in (('activity6', 'old_activity6'), ('oversold', 'old_oversold')):
        same = (real[new] & real[old]).sum() / real[new].sum() * 100
        print(f'{new}: {same:.0f} % on the same day as before')
    held = real[real['activity6']]['name'].value_counts(normalize=True) * 100
    print('Activity>6 by situation in %:', held.round(0).to_dict())


def events(days, data, mask, kind, sign):
    rows = []
    for row in days[mask].itertuples():
        result = forward(data[row.asset], row.t, sign, HORIZONS)
        if result is not None:
            rows.append(dict(result, asset=row.asset, t=row.t, date=pd.Timestamp(row.date), sign=sign, kind=kind,
                             points=row.points))
    return pd.DataFrame(rows)


def judge_all():
    pd.set_option('display.width', 250)
    days = pd.read_pickle(path('real'))
    trials = trials_total(OWN_TRIALS, TEST)
    compared = []
    for universe in UNIVERSES:
        data, mine = prices(universe), days[days['universe'] == universe].reset_index(drop=True)
        base = {ticker: baseline(df, HORIZONS) for ticker, df in data.items() if 'PriceLow' in df and 'PriceOpen' in df}
        signals = [events(mine, data, mine['activity6'], 'Activity>6', 1), events(mine, data, mine['oversold'], 'Oversold', 1)]
        shown = [events(mine, data, starts(mine, name), name, sign) for name, sign in old_situation.SITUATIONS.items()]
        print(f'\n######## {universe}: {len(base)} assets, {trials} trials')
        judge(pd.concat(signals + shown, ignore_index=True), base, HORIZONS, trials, universe)
        for alarm, new, old in (('Activity>6', signals[0], 'old_activity6'), ('Oversold', signals[1], 'old_oversold')):
            before = events(mine, data, mine[old], alarm, 1)
            compared.append(dict({'universe': universe, 'alarm': alarm},
                                 **compare_methods(before, base, new, base, max(HORIZONS))))
        print(f'\n-- {universe}: by points on the first day (for information), excess after 60 days, independent cases')
        for sign, word in ((1, 'upward'), (-1, 'downward')):
            both = pd.concat([part for part in shown if len(part) and part['sign'].iloc[0] == sign], ignore_index=True)
            for points in (8, 9, 10):
                table = evaluate(both[both['points'] == points], base, HORIZONS)
                table = table[(table['horizon'] == 60) & (table['part'] == 'all')] if not table.empty else table
                if not table.empty:
                    r = table.iloc[0]
                    print(f"   {word} {points}: {int(r['n'])} cases, {int(r['independent'])} independent, excess {r['excess %']:+.2f}")
    print('\n== old (A) against new (B) alarms, 60 days ==')
    print(pd.DataFrame(compared).round(2).to_string(index=False))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'days' and len(sys.argv) > 2 and sys.argv[2] in ('real', 'coin'):
        make_days(sys.argv[2])
    elif command in ('check', 'count', 'judge', 'more', 'now'):
        {'check': check, 'count': count, 'judge': judge_all, 'more': more, 'now': now}[command]()
    else:
        print(__doc__)
