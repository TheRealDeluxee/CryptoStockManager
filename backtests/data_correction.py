"""Backtest (written down 20/12/2026 before running, docs/dev/backtesting.md "Data correction of 20/12/2026"): the
alarms with the data as before and with the two corrections of the data-quality review - VROC5 relative to the mean
volume of the five values (func.ROC5 basis 'mean') and Yahoo's filler rows left out (func.filler_rows) - on the same
prices (the price files of 12/12/2026, no new download), otherwise exactly as all_alerts.py: walk forward day by day,
func.alarm + func.filter, all alarms switched on, 20/60 days from the next open, baseline of the same asset,
independent cases. No trades and no trial: the corrections are made because the old values were wrong, not because
of a result. Faster than all_alerts.py: func.score_only is remembered per asset and day range
(rsi_method.remembered_score_only). Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/data_correction.py fillers                       (the filler rows in the price files)
     python backtests/data_correction.py run <old|new> [assets neutral crypto]
     python backtests/data_correction.py compare"""
import os
import pickle
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import all_alerts   # noqa: E402  (its settings: all alarms switched on, 10 % for Positive-5)
import rsi_method   # noqa: E402  (the memory of score_only)
from common import RESULTS, baseline, forward, judge   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func = all_alerts.func
NEW_ROC5 = func.ROC5
HISTORY, HORIZONS = all_alerts.HISTORY, all_alerts.HORIZONS
CODES = all_alerts.RISE | all_alerts.FALL
UNIVERSES = ('assets', 'neutral', 'crypto')
TRIALS = 24   # as all_alerts.py: the deflated Sharpe ratio of each alarm as there (this test adds none)


def old_roc5(df, column='Price', window=7, basis='start'):
    """func.ROC5 of v0.1.22: the rise of the regression line relative to its start for every column (basis ignored)."""
    if column not in df.columns or len(df) < window:
        return pd.Series(index=df.index, dtype=float)
    y = df[column].to_numpy(float)
    x_centered = np.arange(window) - (window - 1) / 2
    windows = np.lib.stride_tricks.sliding_window_view(y, window)
    slope = windows @ x_centered / (x_centered ** 2).sum()
    y_start = windows.mean(axis=1) - slope * (window - 1) / 2
    y_end = y_start + slope * (window - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        slope_pct = np.where(y_start == 0, np.nan, (y_end / y_start - 1) * 100)
    out = np.full(len(y), np.nan)
    out[window - 1:] = slope_pct
    return pd.Series(out, index=df.index)


def prices(universe_name):
    """The price files of 12/12/2026 (common.load_prices, version 2): {ticker: (name, DataFrame)}."""
    with open(os.path.join(RESULTS, f'prices_{universe_name}_v2.pkl'), 'rb') as file:
        return pickle.load(file)


def fillers(df):
    """func.filler_rows on a price file: the bar back in the currency of the exchange (Yahoo's values) with the
    day's factor of get_stock (EUR price / price of the exchange)."""
    if any(column not in df for column in ('PriceNative', 'PriceOpen', 'PriceHigh', 'PriceLow', 'Volume')):
        return pd.Series(False, index=df.index)
    factor = df['PriceNative'] / df['Price']
    raw = pd.DataFrame({'Open': df['PriceOpen'] * factor, 'High': df['PriceHigh'] * factor,
                        'Low': df['PriceLow'] * factor, 'Close': df['PriceNative'], 'Volume': df['Volume']})
    return func.filler_rows(raw)


def variant(universe_name, which):
    """The prices of a variant, with func.ROC5 set: 'old' as v0.1.22, 'new' with both corrections."""
    data = prices(universe_name)
    if which == 'old':
        func.ROC5 = old_roc5
        return data
    func.ROC5 = NEW_ROC5
    return {ticker: (name, df[~fillers(df)].reset_index(drop=True)) for ticker, (name, df) in data.items()}


def signals_of(ticker, df, asset_type):
    """All alarm events of one asset, as all_alerts.signals_of (without the trades)."""
    func.score_only = rsi_method.remembered_score_only()
    full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
    state = types.SimpleNamespace(alarm_prev={})
    events = []
    for t in range(HISTORY + 10, len(full) - max(HORIZONS) - 1):
        hist = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        try:
            rank = func.score_rank(hist)
            window = func.cut_to_window(hist)
            alarms, _, _ = func.alarm(window, ticker, False, 0, 0, 0, '100d', None, rank, None, asset_type)
        except Exception:
            continue
        try:
            sent = func.filter(alarms, state)
        except Exception:
            sent = alarms
        date = pd.Timestamp(df['Date'].iloc[t])
        for code in sent:
            if code not in CODES:
                continue
            sign = 1 if code in all_alerts.RISE else -1
            fwd = forward(df, t, sign, HORIZONS)
            if fwd is not None:
                events.append(dict(fwd, asset=ticker, t=t, date=date, sign=sign,
                                   kind=all_alerts.LABELS.get(code, code)))
    func.score_only = rsi_method.SCORE_ONLY
    return events


def events_path(universe_name, which):
    return os.path.join(RESULTS, f'data_correction_events_{universe_name}_{which}.csv')


def run(which, universes):
    for universe_name in universes:
        data = variant(universe_name, which)
        asset_type = 'crypto' if universe_name == 'crypto' else 'stock'
        events, start = [], time.time()
        for ticker, (name, df) in data.items():
            if 'PriceLow' not in df or 'PriceOpen' not in df:
                continue
            try:
                found = signals_of(ticker, df, asset_type)
            except Exception as error:
                print(f"skip {ticker}: {error}", flush=True)
                continue
            events += found
            print(f"{which} {universe_name} {ticker}: {len(found)} signals ({time.time() - start:.0f} s)", flush=True)
        pd.DataFrame(events).to_csv(events_path(universe_name, which), sep=';', index=False)
        print(f"{which} {universe_name}: done ({time.time() - start:.0f} s)", flush=True)


def count_fillers():
    """The filler rows per universe and asset in the price files of 12/12/2026."""
    for universe_name in UNIVERSES:
        data = prices(universe_name)
        found = {ticker: int(fillers(df).sum()) for ticker, (_, df) in data.items()}
        rows = sum(len(df) for _, df in data.values())
        hit = {ticker: n for ticker, n in found.items() if n}
        print(f"{universe_name}: {sum(hit.values())} filler rows in {rows} rows of {len(data)} assets; {hit}")


def compare():
    """Per universe and alarm: signals old/new, came/went/stayed, the excess over the baseline after 60 days
    (independent cases; all, first and second half) and the decision of rules 9 and 10, old and new."""
    pd.set_option('display.width', 250)
    rows = []
    for universe_name in UNIVERSES:
        paths = {which: events_path(universe_name, which) for which in ('old', 'new')}
        if not all(os.path.exists(path) for path in paths.values()):
            continue
        events, tables = {}, {}
        for which, path in paths.items():
            data = variant(universe_name, which)
            base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()
                    if 'PriceLow' in df and 'PriceOpen' in df}
            events[which] = pd.read_csv(path, sep=';', parse_dates=['date'])
            print(f"\n######## {universe_name} · {which} ########")
            tables[which] = judge(events[which], base, HORIZONS, TRIALS, f"{universe_name} · {which}",
                                  random_test=False)
        keys = {which: set(zip(frame['asset'], frame['date'], frame['kind'])) for which, frame in events.items()}
        for kind in sorted(set(tables['old']) | set(tables['new'])):
            old_keys = {key for key in keys['old'] if key[2] == kind}
            new_keys = {key for key in keys['new'] if key[2] == kind}
            row = {'universe': universe_name, 'alarm': kind, 'n old': len(old_keys), 'n new': len(new_keys),
                   'stayed': len(old_keys & new_keys), 'went': len(old_keys - new_keys),
                   'came': len(new_keys - old_keys)}
            for which in ('old', 'new'):
                if kind not in tables[which]:
                    continue
                table, decision = tables[which][kind]
                for part, short in (('all', 'all'), ('first half', 'h1'), ('second half', 'h2')):
                    match = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
                    row[f'excess {short} {which}'] = match['excess %'].iloc[0] if len(match) and \
                        'excess %' in match else np.nan
                row[f'decision {which}'] = decision
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULTS, 'data_correction_compare.csv'), sep=';', index=False)
    print("\n== Data correction: old vs. new, 60 days, independent cases (excess over the baseline in points) ==")
    print(result.round(2).to_string(index=False))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'fillers':
        count_fillers()
    elif command == 'run' and len(sys.argv) > 2 and sys.argv[2] in ('old', 'new'):
        run(sys.argv[2], sys.argv[3:] or UNIVERSES)
    elif command == 'compare':
        compare()
    else:
        print(__doc__)
