"""Backtest (written down 22/12/2026 before running, docs/dev/backtesting.md "Comparison window of the score"):
the internal score with the position of its five figures taken from (A) the last 100 values, as CaSa, (D) the last
five years, (E) the days of these five years in the same market phase, (G) 0.2 A + 0.3 D + 0.5 E. Two signals per
window (rise above the limit, oversold with a turn of the 12-day average), judged with rules 9 and 10 on the price
files of 20/12/2026 (no download). Not part of the program.
Run: python backtests/score_window.py days [assets neutral crypto]
     python backtests/score_window.py compare"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, baseline, forward, judge, trials_total   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

TEST = 'Comparison window of the score (100 days, five years, same phase)'
HORIZONS = (20, 60)
UNIVERSES = ('assets', 'neutral', 'crypto')
VARIANTS = ('A', 'D', 'E', 'G')
LIMIT_A = 6            # the count of 21/12/2026 (score_limit.py)
MIN_PHASE_DAYS = 60    # fewer days of today's phase in the window: all days of the window
TURN_DAYS = 10
COLUMNS = ('RSI14', 'SMA7', 'VMA7', 'ROC5', 'VROC5')   # the order of the columns of `long_values`


def points(percent):
    """Points -3..+3 of a position in percent, the steps of func.calc_stat_limits."""
    if percent <= 10:
        return -3
    if percent <= 20:
        return -2
    if percent <= 30:
        return -1
    if percent >= 90:
        return 3
    if percent >= 80:
        return 2
    if percent >= 70:
        return 1
    return 0


def pair(price, volume):
    """A price figure with its volume figure, as func.tech_analyse2 and tech_analyse3."""
    if volume < 0:
        return 0
    return price + volume if price > 0 else price - volume if price < 0 else 0


def score_of(p):
    """The internal score from the points of RSI14, SMA7, VMA7, ROC5, VROC5 (func.score_only)."""
    return p[0] + pair(p[3], p[4]) + pair(p[1], p[2])


def positions(window, rows=None):
    """Position in percent of the last row of `window` (days x 5) within the window, per column: the share of
    the finite values at or below it (func.calc_stat_limits; RSI turned round: a high RSI is a low position).
    rows: use only these days (and the last one). NaN for a missing price figure; 50 for a missing volume
    figure or values that are all the same, which gives 0 points as in func.score_signals."""
    today = window[-1]
    values = window if rows is None else window[rows]
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    with np.errstate(invalid='ignore'):
        below = ((values <= today) & finite).sum(axis=0)
        low = np.where(finite, values, np.inf).min(axis=0)
        high = np.where(finite, values, -np.inf).max(axis=0)
    percent = np.where(count >= 2, below / np.maximum(count, 1) * 100, np.nan)
    percent = np.where(high == low, 50.0, percent)
    percent[0] = 100 - percent[0]
    for column in range(5):
        if not np.isfinite(today[column]) or not np.isfinite(percent[column]):
            percent[column] = 50.0 if column in (2, 4) else np.nan
    return percent


def days_of(df, long_days):
    """One row per day with a full five-year window: the four scores, the phase and the conditions of the two
    signals."""
    full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
    price, sma200 = full['Price'], full['SMA200']
    sma50 = price.rolling(50).mean()
    phase = np.where((price > sma200) & (sma50 > sma200), 1, np.where((price < sma200) & (sma50 < sma200), -1, 0))
    phase = np.where(sma200.isna() | sma50.isna(), 9, phase)   # 9: no phase yet
    long_values = np.column_stack([full['RSI14'], full['SMA7'] / sma200 - 1,
                                   full['VMA7'] / full['Volume'].rolling(60).mean(), full['ROC5'], full['VROC5']])
    long_values[~np.isfinite(long_values)] = np.nan
    ema = full['Fast EMA']
    turned_up = (ema > ema.shift(1)) & (ema.shift(1) <= ema.shift(2))
    forward60 = price.shift(-60) / price - 1
    rows = []
    for t in range(long_days + 260, len(full)):
        try:
            signals, quantiles = func.score_signals(full.iloc[t - 99:t + 1])
        except ValueError:
            continue
        a = np.array([quantiles[column] if np.isfinite(quantiles[column]) else 50.0 for column in COLUMNS])
        window = long_values[t - long_days + 1:t + 1]
        d = positions(window)
        same = phase[t - long_days + 1:t + 1] == phase[t]
        e = positions(window, same) if same.sum() >= MIN_PHASE_DAYS else d
        if not (np.isfinite(d).all() and np.isfinite(e).all()):
            continue
        g = 0.2 * a + 0.3 * d + 0.5 * e
        scores = {'A': score_of([signals[column] for column in COLUMNS])}
        for name, percent in (('D', d), ('E', e), ('G', g)):
            scores[name] = score_of([points(value) for value in percent])
        rows.append(dict(scores, t=t, date=full['Date'].iloc[t], phase=int(phase[t]), rsi=full['RSI14'].iloc[t],
                         rsi_a=signals['RSI14'], rsi_e=points(e[0]),
                         uptrend=not price.iloc[t] <= sma200.iloc[t], turned_up=bool(turned_up.iloc[t]),
                         forward60=forward60.iloc[t]))
    return pd.DataFrame(rows)


def days_path(universe_name):
    return os.path.join(RESULTS, f'score_window_days_{universe_name}.csv')


def load(universe_name):
    with open(os.path.join(RESULTS, f'prices_{universe_name}_v3.pkl'), 'rb') as file:
        return pickle.load(file)


def run_days(universes):
    for universe_name in universes:
        data, frames, start = load(universe_name), [], time.time()
        long_days = 1825 if universe_name == 'crypto' else 1260
        for ticker, (name, df) in data.items():
            if 'PriceLow' not in df or 'PriceOpen' not in df:
                continue
            try:
                frame = days_of(df, long_days)
            except Exception as error:
                print(f"skip {ticker}: {error}", flush=True)
                continue
            if len(frame):
                frame['asset'] = ticker
                frames.append(frame)
        result = pd.concat(frames, ignore_index=True)
        result.to_csv(days_path(universe_name), sep=';', index=False)
        print(f"{universe_name}: {len(frames)} assets, {len(result)} days ({time.time() - start:.0f} s)", flush=True)


def signal_days(frame, variant, limit):
    """(rise, oversold) as Series of booleans for a variant and its limit; per asset, in the order of the days."""
    frame = frame.sort_values(['asset', 't'])
    score = frame[variant]
    grouped = score.groupby(frame['asset'])
    before = grouped.shift(1)
    follows = frame['t'] - frame.groupby('asset')['t'].shift(1) == 1          # the row before is the day before
    rise = frame['uptrend'] & (score > limit) & (before <= limit) & follows
    worst = pd.concat([grouped.shift(back) for back in range(1, TURN_DAYS + 1)], axis=1).min(axis=1)
    oversold = frame['turned_up'] & (worst <= -limit)
    return rise, oversold


def choose_limits(stocks):
    """The limit of D, E and G: the whole number whose signal days in the stocks are nearest to A's (rise and
    oversold apart; a tie: the higher limit). No return is read."""
    rise_a, low_a = signal_days(stocks, 'A', LIMIT_A)
    limits = {'A': (LIMIT_A, LIMIT_A)}
    print(f"A: limit {LIMIT_A}: {int(rise_a.sum())} rise days, {int(low_a.sum())} oversold days")
    for variant in VARIANTS[1:]:
        counts = {limit: [int(series.sum()) for series in signal_days(stocks, variant, limit)]
                  for limit in range(3, 13)}
        rise = min(counts, key=lambda limit: (abs(counts[limit][0] - rise_a.sum()), -limit))
        low = min(counts, key=lambda limit: (abs(counts[limit][1] - low_a.sum()), -limit))
        limits[variant] = (rise, low)
        print(f"{variant}: rise limit {rise} ({counts[rise][0]} days), oversold limit -{low} ({counts[low][1]} days); "
              f"all counts {counts}")
    return limits


def information(frames):
    print("\n== Information (no decision) ==")
    for universe_name, frame in frames.items():
        known = frame[frame['phase'] != 9]
        share = known['phase'].value_counts(normalize=True).mul(100).round(0).to_dict()
        median = known.groupby('phase')['rsi'].median().round(0).to_dict()
        opposite = float(((known['rsi_a'] * known['rsi_e']) < 0).mean() * 100)
        differ = float((known['rsi_a'] != known['rsi_e']).mean() * 100)
        print(f"{universe_name}: {len(frame)} days; phase share % (1 bullish, 0 transition, -1 bearish) {share}; "
              f"median RSI {median}; RSI points of A and E differ on {differ:.0f} % of the days, opposite signs on "
              f"{opposite:.1f} %")
        weekly = frame[frame['t'] % 5 == 0].dropna(subset=['forward60'])
        excess = weekly['forward60'] - weekly.groupby('asset')['forward60'].transform('mean')
        print("   rank correlation of the score with the return of the next 60 days (every fifth day, against the "
              "mean of the asset): " + ', '.join(
                  f"{variant} {excess.corr(weekly[variant], method='spearman'):+.3f}" for variant in VARIANTS))
        print("   correlation between the scores: " + ', '.join(
            f"A-{variant} {frame['A'].corr(frame[variant]):.2f}" for variant in VARIANTS[1:]))


def compare():
    pd.set_option('display.width', 250)
    frames = {name: pd.read_csv(days_path(name), sep=';', parse_dates=['date']) for name in UNIVERSES
              if os.path.exists(days_path(name))}
    stocks = pd.concat([frames['assets'], frames['neutral']]).drop_duplicates(['asset', 'date'])
    limits = choose_limits(stocks)
    information(dict(frames, **{'stocks (assets + neutral)': stocks}))
    n_trials = trials_total(len(VARIANTS) * 2, TEST)
    print(f"\nTrials for the deflated Sharpe ratio: {n_trials}")
    summary = []
    for universe_name, frame in frames.items():
        data = load(universe_name)
        base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()
                if 'PriceLow' in df and 'PriceOpen' in df}
        events = []
        for variant in VARIANTS:
            rise, low = signal_days(frame, variant, limits[variant][0])
            if limits[variant][1] != limits[variant][0]:
                _, low = signal_days(frame, variant, limits[variant][1])
            ordered = frame.sort_values(['asset', 't'])
            for kind, marks in ((f'{variant} rise', rise), (f'{variant} oversold', low)):
                if kind.endswith('oversold') and universe_name == 'crypto':
                    continue   # CaSa's default: stocks only
                for row in ordered[marks].itertuples():
                    result = forward(data[row.asset][1], row.t, 1, HORIZONS)
                    if result is not None:
                        events.append(dict(result, asset=row.asset, t=row.t, date=row.date, sign=1, kind=kind))
        events = pd.DataFrame(events)
        events.to_csv(os.path.join(RESULTS, f'score_window_events_{universe_name}.csv'), sep=';', index=False)
        print(f"\n######## {universe_name} ########")
        tables = judge(events, base, HORIZONS, n_trials, universe_name, random_test=False)
        for kind, (table, decision) in tables.items():
            row = {'universe': universe_name, 'signal': kind, 'decision': decision}
            for part, short in (('all', 'all'), ('first half', 'h1'), ('second half', 'h2')):
                match = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
                for column in ('n', 'independent', 'excess %', 'market excess %'):
                    if len(match) and column in match:
                        row[f'{column} {short}'] = match[column].iloc[0]
            summary.append(row)
    result = pd.DataFrame(summary)
    result.to_csv(os.path.join(RESULTS, 'score_window_compare.csv'), sep=';', index=False)
    print("\n== Comparison window of the score: 60 days, excess over the baseline in points ==")
    print(result.round(2).to_string(index=False))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'days':
        run_days(sys.argv[2:] or UNIVERSES)
    elif command == 'compare':
        compare()
    else:
        print(__doc__)
