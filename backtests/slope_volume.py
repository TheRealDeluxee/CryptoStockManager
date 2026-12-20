"""Backtest (written down 20/12/2026, docs/dev/backtesting.md, before running): price slope and volume - the
user's idea that an unusually steep rise may be one big candle and a fake when the volume does not follow, and that
a slow rise with rising volume is a good sign.
CaSa's own ranks as in the score (func.score_signals): today's ROC5 (5-day regression slope of the price) and
VROC5 (the same of the volume, against its mean) among the last 100 values, signal -3..+3 at 10/20/30 % and
70/80/90 % (func.calc_stat_limits). An event on the first day the condition holds. Variants (3 trials, fixed):
F steep rise, falling volume: ROC5 > 0, ROC5 signal +3, VROC5 signal <= -1 - fall expected (a warning);
C steep rise, rising volume: ROC5 > 0, ROC5 signal +3, VROC5 signal >= +1 - rise expected;
S slow rise, rising volume: ROC5 > 0, ROC5 signal 0 or +1, VROC5 signal >= +2 - rise expected.
20/60 days from the next open, baseline of the same asset, independent cases, rule 10 and the release (DSR with
all trials of the ledger, random test, data report). Universes assets and neutral decide, crypto described only.
Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/slope_volume.py [assets|neutral|crypto]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, baseline, data_report, forward, judge, load_prices, print_data_report,   # noqa: E402
                    setup, trials_total, universe)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func, cl = setup()
TEST = 'Price slope and volume (steep rise with or without volume, slow rise with volume)'
OWN_TRIALS = 3
HISTORY, WINDOW, HORIZONS = 250, 100, (20, 60)
SIGNS = {'F steep rise, falling volume': -1, 'C steep rise, rising volume': 1, 'S slow rise, rising volume': 1}
CHECK_DAYS = 200   # random days on which the vectorised ranks are compared with func.score_signals


def rank_signals(values, window=WINDOW):
    """The signal -3..+3 of every value among the last `window` values, as func.calc_stat_limits on CaSa's
    100-value window: share of the finite values at or below today's value in % (rounded to 2 decimals), all equal
    values = 0; NaN where today's value is not finite or fewer than 2 finite values."""
    values = np.asarray(values, float)
    values = np.where(np.isfinite(values), values, np.nan)
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    today = values[window - 1:]
    finite = np.isfinite(windows)
    count = finite.sum(axis=1)
    with np.errstate(invalid='ignore'):
        at_or_below = (np.where(finite, windows, np.inf) <= today[:, None]).sum(axis=1)
        share = np.round(at_or_below / count * 100, 2)
        same = np.nanmax(windows, axis=1) == np.nanmin(windows, axis=1)
    steps = np.select([share <= 10, share <= 20, share <= 30, share >= 90, share >= 80, share >= 70],
                      [-3, -2, -1, 3, 2, 1], 0).astype(float)
    steps[same] = 0
    steps[~np.isfinite(today) | (count < 2)] = np.nan
    out[window - 1:] = steps
    return out


def conditions(full):
    """{kind: bool array} of the three variants on the indicator table."""
    roc = full['ROC5'].to_numpy(float)
    price = rank_signals(roc)
    volume = rank_signals(full['VROC5'].to_numpy(float))
    volume = np.where(np.isfinite(volume), volume, 0)          # as score_signals: no volume rank = 0
    rising = np.isfinite(roc) & (roc > 0) & np.isfinite(price)
    return {'F steep rise, falling volume': rising & (price == 3) & (volume <= -1),
            'C steep rise, rising volume': rising & (price == 3) & (volume >= 1),
            'S slow rise, rising volume': rising & np.isin(price, (0, 1)) & (volume >= 2)}, price, volume


def check_against_casa(samples, seed=1):
    """The vectorised signals against func.score_signals on random days (CaSa's own code on the 100-value window
    of the 250 values up to the day). Returns (checked, differences)."""
    rng = np.random.default_rng(seed)
    checked = differences = 0
    for index in rng.choice(len(samples), size=min(CHECK_DAYS, len(samples)), replace=False):
        full, t, price, volume = samples[index]
        hist = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        try:
            signals, _ = func.score_signals(func.cut_to_window(hist))
        except Exception:
            continue
        checked += 1
        if signals['ROC5'] != price or signals['VROC5'] != volume:
            differences += 1
            print(f"difference on day {t}: CaSa {signals['ROC5']}/{signals['VROC5']}, here {price}/{volume}")
    return checked, differences


def run(universe_name):
    print(f"\n######## slope and volume · {universe_name} · {time.strftime('%d/%m/%Y %H:%M')} ########", flush=True)
    expected = universe(universe_name)
    data = load_prices(expected, universe_name)
    first = min(df['Date'].iloc[0] for _n, df in data.values())
    last = max(df['Date'].iloc[-1] for _n, df in data.values())
    report = data_report(expected, data, first, last)
    print_data_report(report, universe_name)
    events, base, samples = [], {}, []
    for ticker, (_name, df) in data.items():
        try:
            full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
        except Exception as error:
            print(f"skip {ticker}: {error}", flush=True)
            continue
        base[ticker] = baseline(df, HORIZONS)
        kinds, price, volume = conditions(full)
        days = range(HISTORY + 10, len(full) - max(HORIZONS) - 1)
        samples += [(full, t, price[t], volume[t]) for t in days[::25] if np.isfinite(price[t])]
        for kind, condition in kinds.items():
            for t in days:
                if not condition[t] or condition[t - 1]:
                    continue
                fwd = forward(df, t, SIGNS[kind], HORIZONS)
                if fwd is not None:
                    events.append(dict(fwd, asset=ticker, t=t, date=pd.Timestamp(df['Date'].iloc[t]),
                                       sign=SIGNS[kind], kind=kind))
    checked, differences = check_against_casa(samples)
    print(f"\nCheck against func.score_signals: {checked} days, {differences} differences", flush=True)
    events = pd.DataFrame(events)
    events.to_csv(os.path.join(RESULTS, f'slope_volume_events_{universe_name}.csv'), sep=';', index=False)
    print(events.groupby('kind').size().to_string())
    pd.set_option('display.width', 250)
    results = judge(events, base, HORIZONS, trials_total(OWN_TRIALS, TEST), universe_name, data=report)
    summary = []
    for kind, (table, decision) in results.items():
        for part in ('all', 'first half', 'second half'):
            row = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
            if not row.empty:
                r = row.iloc[0]
                summary.append({'variant': kind, 'part': part, 'n': r['n'], 'weeks': r.get('clusters'),
                                'avg %': r.get('avg %'), 'normal avg %': r.get('normal avg %'),
                                'excess %': r.get('excess %'), 'decision': decision if part == 'all' else ''})
    print(f"\n== {universe_name} · summary ({max(HORIZONS)} days, independent cases; F: a fall counts as plus) ==")
    print(pd.DataFrame(summary).round(2).to_string(index=False))


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['assets', 'neutral', 'crypto']):
        run(name)
