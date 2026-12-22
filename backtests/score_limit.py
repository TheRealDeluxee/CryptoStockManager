"""Backtest (written down 21/12/2026 before running, docs/dev/backtesting.md "Limit of Score>8 after the second
ROC5 term left the score"): how often the score rises above a limit, with the old sum (the points of ROC5 counted
twice, limit 8) and the new one (limits 5 to 8), on the price files of 20/12/2026 (no download). Counts only: no
return is computed, so no result can favour a limit and it is no trial. Not part of the program.
Run: python backtests/score_limit.py [assets neutral crypto]"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

HISTORY = 250             # as all_alerts.py: the first day that is judged
LIMITS = (5, 6, 7, 8)
UNIVERSES = ('assets', 'neutral', 'crypto')


def scores(window):
    """(new, old) score of a window: the sum of func.score_only, and that sum plus the points of ROC5."""
    signals, _ = func.score_signals(window)
    _, score = func.tech_analyse1(signals['RSI14'], 0)
    _, score = func.tech_analyse2(signals['ROC5'], signals['VROC5'], score)
    _, score = func.tech_analyse3(signals['SMA7'], signals['VMA7'], score)
    return score, score + signals['ROC5']


def days_of(df):
    """One row per judged day: new/old score of the 100 values up to the day and of the 99 before it (as
    func.alarm: score_before() takes the window without its last value), and the trend filter."""
    full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
    rows = []
    for t in range(HISTORY + 10, len(full)):
        window = full.iloc[t - 99:t + 1]
        try:
            new, old = scores(window)
            new_before, old_before = scores(window.iloc[:-1])
        except ValueError:
            continue
        sma200 = window['SMA200'].iloc[-1]
        rows.append((full['Date'].iloc[t], new, old, new_before, old_before,
                     not window['Price'].iloc[-1] <= sma200))
    return pd.DataFrame(rows, columns=['date', 'new', 'old', 'new_before', 'old_before', 'uptrend'])


def run(universes):
    for universe_name in universes:
        with open(os.path.join(RESULTS, f'prices_{universe_name}_v3.pkl'), 'rb') as file:
            data = pickle.load(file)
        frames, start = [], time.time()
        for ticker, (name, df) in data.items():
            try:
                frame = days_of(df)
            except Exception as error:
                print(f"skip {ticker}: {error}", flush=True)
                continue
            frame['asset'] = ticker
            frames.append(frame)
        result = pd.concat(frames, ignore_index=True)
        result.to_csv(os.path.join(RESULTS, f'score_limit_days_{universe_name}.csv'), sep=';', index=False)
        print(f"{universe_name}: {len(frames)} assets, {len(result)} days ({time.time() - start:.0f} s)", flush=True)


def rise(frame, which, limit):
    return frame['uptrend'] & (frame[which] > limit) & (frame[f'{which}_before'] <= limit)


def compare():
    pd.set_option('display.width', 200)
    frames = {}
    for universe_name in UNIVERSES:
        path = os.path.join(RESULTS, f'score_limit_days_{universe_name}.csv')
        if os.path.exists(path):
            frames[universe_name] = pd.read_csv(path, sep=';')
    if 'assets' in frames and 'neutral' in frames:   # each stock once
        frames['stocks (assets + neutral)'] = pd.concat([frames['assets'], frames['neutral']]).drop_duplicates(
            ['asset', 'date'])
    rows = []
    for universe_name, frame in frames.items():
        old = rise(frame, 'old', 8)
        row = {'universe': universe_name, 'days': len(frame), 'old >8': int(old.sum())}
        for limit in LIMITS:
            new = rise(frame, 'new', limit)
            row[f'new >{limit}'] = int(new.sum())
            row[f'also old >{limit} %'] = round(float((new & old).sum() / new.sum() * 100), 0) if new.sum() else np.nan
        row['low: old <=-8'] = int((frame['old'] <= -8).sum())
        for limit in LIMITS:
            row[f'low: new <=-{limit}'] = int((frame['new'] <= -limit).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, 'score_limit_compare.csv'), sep=';', index=False)
    print(table.T.to_string(header=False))
    pooled = next((row for row in rows if row['universe'].startswith('stocks')), None)
    if pooled:
        best = min(LIMITS, key=lambda limit: (abs(pooled[f'new >{limit}'] - pooled['old >8']), -limit))
        print(f"\nNearest to the old number of signal days in the stocks: limit {best}")


if __name__ == '__main__':
    run(sys.argv[1:] or UNIVERSES)
    compare()
