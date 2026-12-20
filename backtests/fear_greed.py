"""Backtest (written down 20/12/2026, docs/dev/backtesting.md "Crypto Fear & Greed"): is the Alternative.me Crypto
Fear & Greed index more than background? Bitcoin (BTC-EUR) after the index falls below 20 (V1) and after it rises
above 25 again after a value below 20 within 30 days (V2). The value dated d is published at 00:00 UTC of d, when
Bitcoin's bar d-1 closes: signal row = bar d-1, bought at the open of bar d (rule 2a). 20/60 values, the baseline of
Bitcoin in the same half (from the first day of the index on), and in addition the days of the same market phase
(the close on the same side of the 200-day average). Trials (rule 9): 2 plus the ledger.
Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/fear_greed.py"""
import datetime
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (COSTS, RESULTS, _parts, _within, baseline, data_report, forward, judge,   # noqa: E402
                    print_data_report, setup, trials_total, validation_cases)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

TEST = 'Crypto Fear & Greed (below 20, recovery above 25)'   # its line in trials.csv
HORIZONS = (20, 60)
FEAR, RECOVERY, LOOKBACK = 20, 25, 30
V1, V2 = 'V1 below 20', 'V2 recovery above 25'
PRICES = os.path.join(RESULTS, 'prices_crypto_v2.pkl')        # the price file of 12/12/2026 (CaSa's own cache)
HISTORY_FILE = os.path.join(RESULTS, 'fear_greed_history.csv')


def signals(history):
    """The two variants on the index alone. history: Series of values by UTC day (any order). Returns
    [(day, kind)]: V1 the first value below FEAR after a value of at least FEAR; V2 the first value above RECOVERY
    after one of at most RECOVERY, when a value below FEAR lies within the LOOKBACK days before. 'Before' is the
    previous value of the history (a missing day is skipped)."""
    values = history.sort_index()
    out = []
    for (_, before), (day, value) in zip(values.iloc[:-1].items(), values.iloc[1:].items()):
        if value < FEAR <= before:
            out.append((day, V1))
        if value > RECOVERY >= before:
            window = values[(values.index >= day - pd.Timedelta(days=LOOKBACK)) & (values.index < day)]
            if (window < FEAR).any():
                out.append((day, V2))
    return out


def signal_rows(found, dates):
    """Rule 2a: the value of day d is there when bar d-1 closes, so the signal row is bar d-1 (bought at the open
    of bar d by `forward`). dates: the bar dates of the prices. Returns [(t, day, kind)]; a day without bar d-1 is
    left out."""
    position = {pd.Timestamp(day).normalize(): t for t, day in enumerate(pd.to_datetime(dates))}
    rows = []
    for day, kind in found:
        t = position.get(pd.Timestamp(day).normalize() - pd.Timedelta(days=1))
        if t is not None:
            rows.append((t, day, kind))
    return rows


def finished_bars(df, written):
    """The bars of the price file that were finished when it was written (a crypto bar is the UTC day)."""
    return df[pd.to_datetime(df['Date']).dt.normalize() < pd.Timestamp(written.date())].reset_index(drop=True)


def load():
    func, _ = setup()
    with open(PRICES, 'rb') as handle:
        _, df = pickle.load(handle)['BTC-EUR']
    written = datetime.datetime.fromtimestamp(os.path.getmtime(PRICES), datetime.timezone.utc)
    df = finished_bars(df, written)
    rows = func.fear_greed_history()
    if not rows:
        sys.exit('no Fear & Greed history from Alternative.me')
    history = pd.Series({pd.Timestamp(day): value for day, value, _ in rows}).sort_index()
    history.rename('value').rename_axis('day').to_csv(HISTORY_FILE, sep=';')
    return df, history


def phase_table(events, base, falling, horizon):
    """The same market phase: each independent case (validation_cases, same half) also against the mean of the
    baseline days of the same part on which the close was on the same side of the 200-day average.
    falling: Series bool by date. Rows per part: cases, falling, excess (weekly mean, as rule 10), excess same
    phase (weekly mean)."""
    rows = []
    for part, start, end in _parts(events['date']):
        cases = validation_cases(events, base, horizon, start, end)
        if cases.empty:
            continue
        b = base['BTC-EUR']
        b = b[_within(b['date'], start, end)].dropna(subset=[f'r{horizon}'])
        signed = b[f'r{horizon}'] - COSTS
        b_falling = falling.reindex(pd.to_datetime(b['date'])).to_numpy(bool)
        normal = {True: signed[b_falling].mean(), False: signed[~b_falling].mean()}
        case_falling = falling.reindex(pd.to_datetime(cases['date'])).to_numpy(bool)
        cases = cases.assign(falling=case_falling,
                             excess_phase=cases['signed'] - [normal[f] for f in case_falling])
        weekly = cases.groupby('week')[['excess', 'excess_phase']].mean()
        rows.append({'part': part, 'cases': len(cases), 'weeks': len(weekly), 'falling': int(case_falling.sum()),
                     'avg %': cases['signed'].mean(), 'normal falling %': normal[True],
                     'normal rising %': normal[False], 'excess %': weekly['excess'].mean(),
                     'excess same phase %': weekly['excess_phase'].mean()})
    return pd.DataFrame(rows)


def main():
    df, history = load()
    print(f"Bitcoin: {len(df)} daily bars {pd.Timestamp(df['Date'].iloc[0]):%d/%m/%Y} - "
          f"{pd.Timestamp(df['Date'].iloc[-1]):%d/%m/%Y}; Fear & Greed: {len(history)} values "
          f"{history.index[0]:%d/%m/%Y} - {history.index[-1]:%d/%m/%Y} "
          f"({(history.index[-1] - history.index[0]).days + 1 - len(history)} days missing)")
    first = history.index[0]
    report = data_report([('Bitcoin', 'crypto', 'BTC-EUR')], {'BTC-EUR': ('Bitcoin', df)}, first,
                         pd.Timestamp(df['Date'].iloc[-1]))
    print_data_report(report, 'Bitcoin')

    found = signals(history)
    rows = signal_rows(found, df['Date'])
    events = []
    for t, day, kind in rows:
        result = forward(df, t, 1, HORIZONS)
        if result is None:
            continue
        events.append({'asset': 'BTC-EUR', 't': t, 'date': pd.Timestamp(df['Date'].iloc[t]), 'sign': 1,
                       'kind': kind, 'index day': day, **result})
    events = pd.DataFrame(events)
    for kind in (V1, V2):
        days = [day for day, k in found if k == kind]
        print(f"{kind}: {len(days)} signals, {sum(1 for _, _, k in rows if k == kind)} with a price bar, "
              f"{int((events['kind'] == kind).sum())} with {max(HORIZONS)} values after them")
    events.to_csv(os.path.join(RESULTS, 'fear_greed_events.csv'), sep=';', index=False)

    base_df = baseline(df, HORIZONS)
    base = {'BTC-EUR': base_df[base_df['date'] >= first].reset_index(drop=True)}   # the period of the index
    n_trials = trials_total(2, test=TEST)
    results = judge(events, base, HORIZONS, n_trials, 'Bitcoin', data=report)

    close = pd.Series(df['Price'].to_numpy(float), index=pd.to_datetime(df['Date']))
    falling = close < close.rolling(200).mean()
    horizon = max(HORIZONS)
    print(f"\n== the same market phase ({horizon} values; falling = close below its 200-day average) ==")
    for kind, group in events.groupby('kind'):
        table = phase_table(group, base, falling, horizon)
        print(f"\n{kind}")
        print(table.round(2).to_string(index=False))
        halves = table.set_index('part').reindex(['first half', 'second half'])
        phase_ok = bool(halves['excess same phase %'].notna().all() and (halves['excess same phase %'] >= 1).all())
        released = results[kind][1].startswith('RELEASED')
        print(f"{kind}: {'more than background - report to the user' if released and phase_ok else 'stays background'}"
              f" (released by judge: {released}; same phase at least 1 point in both halves: {phase_ok})")


if __name__ == '__main__':
    main()
