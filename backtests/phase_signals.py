"""Backtest (written down 25/12/2026 before running, docs/dev/backtesting.md "Phases, phase changes and phase age with the
alarms, chart patterns and situations"): does the phase of the band (phases.py, version 6), a change of the phase or the age
of the phase tell good alarms, chart patterns and situations from bad ones?

Step 1 (this file, command "days"): one row per asset and day with what CaSa would have shown that evening - the newest
phase with its first day, the band, all situations, the chart pattern, Chart Activity and the alarms - each from the days up
to that day only, with the functions of the program: the figures from the last 300 days (as loaded), the phases from the
last 500. No returns are read here. Price files of 20/12/2026 (no download). Not part of the program.

Run: python backtests/phase_signals.py days real|coin [universe ...]   (about 0.2 s per day and asset; one file per asset,
                                                                        a second run goes on where the first stopped;
                                                                        coin2, coin3 ... are further draws of the coins)
     python backtests/phase_signals.py check                           (the alarms of random days against func.alarm)
The evaluation is in backtests/phase_signals_judge.py."""
import os
import pickle
import sys
import time
import warnings

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # one core per process
    os.environ.setdefault(name, '1')

from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
warnings.filterwarnings('ignore')
import func   # noqa: E402
import phases   # noqa: E402

func.log_print = lambda *a, **k: None
func.seven_day_price_change = 10.0

RESULTS = os.path.join(HERE, 'results', 'phase_signals')
UNIVERSES = ('neutral', 'assets', 'fresh_fx')
LOADED, HISTORY, PHASE_DAYS = 300, 250, 500     # days for the figures, the long history, the phases (two years)
START = 350                                     # first day judged: the phases take their daily range from 350 days
WORKERS = int(os.environ.get('PHASE_WORKERS', 14))
SIDE = {'falling': -1, 'sideways': 0, 'rising': 1}
ALARMS = ('121', '141', '151', '201', '301', '321', '361', '362', '331', '332')
COIN_SEED = 20261225
COIN_UNTIL = pd.Timestamp('2021-12-31')         # coin-flip days are counted for the search part only (days up to 30/09/2021)


def prices(universe):
    with open(os.path.join(HERE, 'results', f'prices_{universe}_v3.pkl'), 'rb') as file:
        return {ticker: df for ticker, (_, df) in pickle.load(file).items()}


def clean(df):
    """The days with a close, a high, a low and an opening price, in order: the same rows for the analysis and the results."""
    df = df.reset_index() if 'Date' not in df else df.reset_index(drop=True)
    return df.dropna(subset=['Price', 'PriceHigh', 'PriceLow', 'PriceOpen']).reset_index(drop=True)


def coin_flip(df, seed=COIN_SEED):
    """Rule 22, for all assets together: order, size, range and volume of the real days stay, a coin per calendar day decides
    for every asset alike whether the day is mirrored around the asset's average daily change. So the assets still move
    together, but no day knows the direction of the next."""
    df = df.copy()
    before = df['Price'].shift(1)
    columns = [c for c in ('Price', 'PriceHigh', 'PriceLow', 'PriceOpen') if c in df]
    logs = {c: np.log(df[c] / before).to_numpy(float) for c in columns}
    middle = np.nanmean(logs['Price'])
    days = pd.to_datetime(df['Date']).map(pd.Timestamp.toordinal).to_numpy()
    turned = np.array([np.random.default_rng([seed, int(day)]).random() < 0.5 for day in days])
    mirrored = {c: 2 * middle - values for c, values in logs.items()}
    mirrored['PriceHigh'], mirrored['PriceLow'] = mirrored['PriceLow'], mirrored['PriceHigh']
    steps = {c: np.where(turned, mirrored[c], logs[c]) for c in columns}
    close = df['Price'].iloc[0] * np.exp(np.r_[0, np.cumsum(steps['Price'][1:])])
    start = np.r_[close[0], close[:-1]]
    for column, values in steps.items():
        df[column] = close if column == 'Price' else np.r_[df[column].iloc[0], (start * np.exp(values))[1:]]
    if 'PriceNative' in df:   # the mirrored course is its own exchange
        df['PriceNative'] = df['Price']
    return df


def frames(df, kind):
    """(the bars the figures are worked out from, the bars of the phases, the bars of the results). Figures: the exchange's
    prices at one rate (func.exchange_prices; a constant factor, the later rate changes nothing that is measured). Phases:
    the exchange's own prices (classes.phase_days). Results: euro at each day's rate, as in the tests before; the mirrored
    course is judged on itself."""
    rows = clean(df)
    if kind.startswith('coin'):   # 'coin', 'coin2', 'coin3' ...: further draws of the coins, for the spread between coin worlds
        rows = coin_flip(func.exchange_prices(rows).drop(columns='PriceEUR', errors='ignore'), COIN_SEED + int(kind[4:] or 1) - 1)
    data = func.exchange_prices(rows).drop(columns=['Dividend', 'DividendEUR'], errors='ignore')
    native = rows[['Date', 'Price', 'PriceHigh', 'PriceLow']].copy()
    if 'PriceNative' in rows and rows['PriceNative'].iloc[-1] > 0:
        factor = (rows['PriceNative'] / rows['Price']).to_numpy(float)
        for column in ('Price', 'PriceHigh', 'PriceLow'):
            native[column] = rows[column].to_numpy(float) * factor
    return data, native, rows


def alarms_of(window, pattern, activity):
    """The codes func.alarm sends for this window (all switched on, an own position, no loss limit)."""
    sent = set()
    price, ema = window['Price'].to_numpy(float), window['Fast EMA'].to_numpy(float)
    slow = window['Slow EMA'].to_numpy(float)
    limit, change = func.SCORE_LIMIT, func.seven_day_price_change
    uptrend = not price[-1] <= window['SMA200'].iloc[-1]
    now, before = window['ROC5'].iloc[-1], window['ROC5'].iloc[-2]
    if uptrend and now > change and not before > change:
        sent.add('121')
    if now < -change and not before < -change:
        sent.add('321')
    if activity > limit >= func.activity_of(window.iloc[:-1])[0]:
        sent.add('141')
    up = ema[-1] > ema[-2] <= ema[-3]
    down = ema[-1] < ema[-2] >= ema[-3]
    if up and len(window) > func.TURN_DAYS + 30:
        past = (func.activity_of(window.iloc[:len(window) - back]) for back in range(1, func.TURN_DAYS + 1))
        if any(value > limit and side < 0 for value, side in past):
            sent.add('151')
    gap_now, gap_before = ema[-1] - slow[-1], ema[-2] - slow[-2]
    if gap_before > 0 and gap_now < 0:
        sent.add('201')
    if gap_before < 0 and gap_now > 0:
        sent.add('301')
    if len(window) >= 100:
        recent = range(len(price) - 1 - func.TURN_DAYS, len(price) - 1)
        if down and int(np.argmax(price)) in recent:
            sent.add('361')
        if up and int(np.argmin(price)) in recent:
            sent.add('362')
    if pattern is not None and pattern['status'] == 'breakout' and pattern['at'][0] <= 1:
        sent.add('332' if pattern['top'] else '331')
    return sent


def one_day(data, native, t):
    """What CaSa shows on the evening of day t, from the days up to t only."""
    loaded = data.iloc[max(0, t - LOADED + 1):t + 1].reset_index(drop=True)
    history = func.indicators_long(loaded.copy())
    pattern = func.chart_pattern(history)
    found = func.find_situations(history, pattern, True)
    window = func.cut_to_window(history)
    activity, side = func.activity_of(window)
    band = phases.chart_phases(native.iloc[max(0, t - PHASE_DAYS + 1):t + 1].reset_index(drop=True))
    row = {'t': t, 'date': data['Date'].iloc[t], 'activity': activity, 'side': side,
           'alarms': tuple(sorted(alarms_of(window, pattern, activity))),
           'band': tuple((a, b, SIDE[label]) for a, b, label in band),
           'pattern': None if pattern is None else (pattern['name'], pattern['status'], bool(pattern['top']),
                                                    None if pattern['at'] is None else int(pattern['at'][0])),
           'situations': tuple((one['number'], one['name'], one['kind'], one['direction'], one['percent'],
                                None if one['since'] is None else int((pd.Timestamp(data['Date'].iloc[t]) - one['since']).days))
                               for one in found),
           'above200': bool(not window['Price'].iloc[-1] <= window['SMA200'].iloc[-1]),
           'rsi': float(window['RSI14'].iloc[-1]), 'roc5': float(window['ROC5'].iloc[-1])}
    return row


def path_of(kind, universe, ticker):
    return os.path.join(RESULTS, f'days_{kind}', f"{universe}__{ticker.replace('/', '_')}.pkl")


def days_of(item):
    kind, universe, ticker, df = item
    target = path_of(kind, universe, ticker)
    if os.path.exists(target):
        return ticker, 0, 0.0
    began = time.time()
    data, native, _ = frames(df, kind)
    rows, failed = [], 0
    stop = len(data) if kind == 'real' else int((pd.to_datetime(data['Date']) <= COIN_UNTIL).sum())
    for t in range(START, stop):
        try:
            rows.append(one_day(data, native, t))
        except (ValueError, KeyError, IndexError):
            failed += 1
    out = pd.DataFrame(rows)
    out.insert(0, 'asset', ticker)
    out.insert(0, 'universe', universe)
    out.attrs['failed'] = failed
    os.makedirs(os.path.dirname(target), exist_ok=True)
    out.to_pickle(target + '.part')
    os.replace(target + '.part', target)
    return ticker, len(out), time.time() - began


def make_days(kind, universes):
    items, seen = [], set()
    for universe in universes:
        for ticker, df in prices(universe).items():
            if ticker in seen or not {'PriceLow', 'PriceHigh', 'PriceOpen'} <= set(df):
                continue
            seen.add(ticker)
            if len(clean(df)) > START + 150 and not os.path.exists(path_of(kind, universe, ticker)):
                items.append((kind, universe, ticker, df))
    print(f'{kind}: {len(items)} assets to do ({len(seen)} in all)', flush=True)
    began, done = time.time(), 0
    with ProcessPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(days_of, item) for item in items]):
            ticker, count, seconds = future.result()
            done += 1
            print(f'{done}/{len(items)} {ticker}: {count} days in {seconds:.0f} s, {(time.time() - began) / 60:.1f} min so far', flush=True)


def check(count=400):
    """Random days and alarm days against func.alarm (handover: compare before reading any result)."""
    func.alert_settings = {key: ('alarm', 'alarm') for key in func.ALERTS}
    func.alert_scopes = {key: 'all' for key in func.ALERTS}
    folder = os.path.join(RESULTS, 'days_real')
    files = sorted(os.listdir(folder))
    rng = np.random.default_rng(1)
    wrong = total = with_alarm = 0
    sources = {universe: prices(universe) for universe in UNIVERSES}
    for name in rng.choice(files, min(40, len(files)), replace=False):
        days = pd.read_pickle(os.path.join(folder, name))
        universe, ticker = days['universe'].iloc[0], days['asset'].iloc[0]
        data, native, _ = frames(sources[universe][ticker], 'real')
        alarm_days = days[days['alarms'].map(len) > 0]
        chosen = pd.concat([days.sample(min(count // 80, len(days)), random_state=1),
                            alarm_days.sample(min(count // 80, len(alarm_days)), random_state=2)])
        for row in chosen.itertuples():
            loaded = data.iloc[max(0, row.t - LOADED + 1):row.t + 1].reset_index(drop=True)
            history = func.indicators_long(loaded.copy())
            pattern = func.chart_pattern(history)
            sent, _, _ = func.alarm(func.cut_to_window(history), ticker, False, 0, 0, 0, '100d', pattern,
                                    func.support_resistance(history), 'stock')
            total += 1
            with_alarm += bool(row.alarms)
            if set(sent) & set(ALARMS) != set(row.alarms):
                wrong += 1
                print('different:', ticker, row.date, sorted(sent), row.alarms)
    print(f'{total} days ({with_alarm} with an alarm) compared with func.alarm, {wrong} different')


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'days' and len(sys.argv) > 2 and (sys.argv[2] == 'real' or sys.argv[2][:4] == 'coin' and (sys.argv[2][4:] or '1').isdigit()):
        make_days(sys.argv[2], sys.argv[3:] or UNIVERSES)
    elif command == 'check':
        check()
    else:
        print(__doc__)
