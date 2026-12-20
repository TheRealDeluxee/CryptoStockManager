"""Warnings as information about risk (docs/dev/backtesting.md, written down on 20/12/2026 before this script):
after Cross-EMA Sell, Negative-5 and the 100-day high - is the lowest point of the next 60 trading days deeper
than usual for the same asset? Not a trade and not a forecast of direction. The events are the saved ones of
data_correction.py ("new": the program's code and prices of 20/12/2026); nothing is searched again. 3 trials.
Not part of the program.
Run: python backtests/risk_warnings.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, _parts, _within, baseline, deflated_sharpe, independent_cases, needed_excess,   # noqa: E402
                    outside_windows, overlap_t, trials_total)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

TEST = ('Warnings as information about risk (lowest point of the 60 days after Cross-EMA Sell, Negative-5, '
        '100-day high)')
WARNINGS = ('Cross-EMA Sell', 'Negative-5', '100-day high')   # the three trials; the other kinds are printed only
HORIZON = 60
DEEPER, MIN_WEEKS, MIN_DSR, MIN_T = 2.0, 30, 0.95, 2.0        # the rule, as written down
UNIVERSES = ('assets', 'neutral')                             # decide; crypto is described only


def risk_cases(events, base, horizon=HORIZON, start=None, end=None):
    """The independent cases of one kind with the raw lowest and highest point of the `horizon` days and the
    baseline of the same asset in the same part of the period, outside the windows of this signal. Columns:
    date, asset, week, low, normal_low, deeper (= normal_low - low: positive = fell deeper than usual), high,
    normal_high, higher (= high - normal_high)."""
    chosen = independent_cases(events[_within(events['date'], start, end)], horizon)
    rows, cache = [], {}
    for _, case in chosen.iterrows():
        asset = case['asset']
        if asset not in base:
            continue
        if asset not in cache:
            b = outside_windows(base[asset], events[events['asset'] == asset], horizon)
            b = b[_within(b['date'], start, end)].dropna(subset=[f'r{horizon}'])
            cache[asset] = (b[f'low{horizon}'].mean(), b[f'high{horizon}'].mean()) if len(b) else None
        if cache[asset] is None:
            continue
        normal_low, normal_high = cache[asset]
        # the saved worst/best are turned for a fall signal (common.forward): back to the raw low and high
        low = case[f'worst{horizon}'] if case['sign'] > 0 else -case[f'best{horizon}']
        high = case[f'best{horizon}'] if case['sign'] > 0 else -case[f'worst{horizon}']
        rows.append({'date': case['date'], 'asset': asset, 'week': pd.Timestamp(case['date']).to_period('W'),
                     'low': low, 'normal_low': normal_low, 'deeper': normal_low - low,
                     'high': high, 'normal_high': normal_high, 'higher': high - normal_high})
    return pd.DataFrame(rows)


def weekly(cases, column):
    """One value per calendar week (rule 6), in time order."""
    if cases.empty:
        return pd.Series(dtype=float)
    return cases.groupby('week')[column].mean().sort_index()


def measure(events, base, n_trials, horizon=HORIZON):
    """The figures of one kind in one universe: per part (all, first half, second half) the cases, weeks, mean
    lowest point, its baseline, deeper and higher (means over the weeks); for the whole period also t,
    t overlap, DSR and the `deeper` needed for DSR 0.95."""
    rows = []
    for part, start, end in _parts(events['date']):
        cases = risk_cases(events, base, horizon, start, end)
        deeper, higher = weekly(cases, 'deeper'), weekly(cases, 'higher')
        row = {'part': part, 'cases': len(cases), 'weeks': len(deeper),
               'low %': cases['low'].mean() if len(cases) else np.nan,
               'normal low %': cases['normal_low'].mean() if len(cases) else np.nan,
               'deeper': deeper.mean() if len(deeper) else np.nan,
               'higher': higher.mean() if len(higher) else np.nan}
        if part == 'all' and len(deeper) > 2 and deeper.std(ddof=1) > 0:
            row.update({'t': deeper.mean() / deeper.std(ddof=1) * np.sqrt(len(deeper)),
                        't overlap': overlap_t(deeper, horizon), 'DSR': deflated_sharpe(deeper, n_trials),
                        'needed': needed_excess(deeper, n_trials),
                        'higher t overlap': overlap_t(higher, horizon)})
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(tables):
    """The rule as written down. tables: {universe: table of `measure`} for the deciding universes."""
    reasons = []
    for universe, table in tables.items():
        rows = {row['part']: row for _, row in table.iterrows()}
        halves = [rows.get('first half'), rows.get('second half')]
        if any(half is None or half['weeks'] < MIN_WEEKS for half in halves):
            return 'too few independent cases - no conclusion'
        if any(not half['deeper'] >= DEEPER for half in halves):
            reasons.append(f'{universe}: deeper below {DEEPER:g} points in a half')
        whole = rows['all']
        if not whole.get('DSR', np.nan) >= MIN_DSR:
            reasons.append(f"{universe}: DSR {whole.get('DSR', np.nan):.2f} < {MIN_DSR}")
        if not whole.get('t overlap', np.nan) >= MIN_T:
            reasons.append(f"{universe}: t overlap {whole.get('t overlap', np.nan):.2f} < {MIN_T:g}")
    return 'RISK INFORMATION' if not reasons else 'no risk information - ' + '; '.join(reasons)


def main():
    import data_correction   # here, not at the top: importing it changes settings of func (all alarms on)
    pd.set_option('display.width', 250)
    n_trials = trials_total(len(WARNINGS), test=TEST)
    print(f"Lowest point of the {HORIZON} trading days after a signal against the usual one of the same asset "
          f"(points; deeper > 0 = fell deeper than usual). Trials: {n_trials}.")
    tables, summary = {}, []
    for universe in data_correction.UNIVERSES:
        data = data_correction.variant(universe, 'new')
        base = {ticker: baseline(df, (HORIZON,)) for ticker, (_, df) in data.items()
                if 'PriceLow' in df and 'PriceOpen' in df}
        events = pd.read_csv(data_correction.events_path(universe, 'new'), sep=';', parse_dates=['date'])
        print(f"\n######## {universe} ########")
        for kind, group in events.groupby('kind'):
            table = measure(group, base, n_trials)
            tables[(universe, kind)] = table
            role = 'warning' if kind in WARNINGS else 'for comparison'
            print(f"\n== {universe} · {kind} ({role}) ==")
            print(table.round(2).to_string(index=False))
            for _, row in table.iterrows():
                summary.append(dict(row, universe=universe, kind=kind))
    print("\n== Decision (the three warnings; assets and neutral decide) ==")
    decisions = []
    for kind in WARNINGS:
        decision = verdict({universe: tables[(universe, kind)] for universe in UNIVERSES
                            if (universe, kind) in tables})
        decisions.append({'kind': kind, 'decision': decision})
        print(f"{kind}: {decision}")
    pd.DataFrame(summary).to_csv(os.path.join(RESULTS, 'risk_warnings.csv'), sep=';', index=False)
    pd.DataFrame(decisions).to_csv(os.path.join(RESULTS, 'risk_warnings_decisions.csv'), sep=';', index=False)


if __name__ == '__main__':
    main()
