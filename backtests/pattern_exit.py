"""Backtest (written down on 12/12/2026, docs/dev/backtesting.md "Chart patterns with the user's exit"): the user
sells when the price turns, not after a fixed 60 days. CaSa's clear breakouts of the up patterns (double and triple
bottom, inverse head and shoulders; stricter rules of 12/12/2026) as CaSa reports them live, bought at the next
open, sold at CaSa's Cross-EMA Sell (the turn, next open) or at the stop the Pattern line names (a close below the
lowest point of the pattern, next open), at most 250 days, 0.2 % costs, one trade per asset at a time.
Baseline: the matched random control of the shared rules (20 days of the same asset and half, the same stop
distance in ATR14 units, the same exit, stop type and costs) - one comparison value per trade. 1 trial.
Not part of the program. Run: python -I backtests/pattern_exit.py"""
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, atr, best_of_random, clusters, cross_signals, deflated_sharpe,  # noqa: E402
                    matched_control, matched_table, print_best_of_random, release, setup, simulate_trade,
                    trade_pools, trials_total, verdict)
from pattern_compare import CASA_WINDOW, prices   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func, cl = setup()
TEST = "Chart patterns with the user's exit"
KIND = 'up breakout · turn'
UP = ('Double Bottom', 'Triple Bottom', 'Inverse Head and Shoulders')
MAX_DAYS = 250
CONTROL_DAYS = 20
TRADES_PATH = os.path.join(RESULTS, 'pattern_exit_trades.csv')


def breakouts(df):
    """[(t, name, stop)]: the days on which CaSa reports the clear breakout of an up pattern, as live (the last 250
    values, the youngest pattern, the breakout on this day); stop = the lowest point of the pattern (the price the
    Pattern line names)."""
    dates = pd.to_datetime(df['Date'])
    out, seen = [], set()
    for t in range(CASA_WINDOW - 1, len(df) - 2):
        f = func.chart_pattern(df.iloc[t - CASA_WINDOW + 1:t + 1].reset_index(drop=True))
        if not f or f['name'] not in UP or f['status'] != 'breakout' or f['at'] is None or f['at'][0] != 0:
            continue
        key = (f['name'], dates.iloc[t - f['points'][0][0]])
        if key not in seen:
            seen.add(key)
            out.append((t, f['name'], f['stop']))
    return out


def trades_of(task):
    """Trades of one asset with their matched control; a new trade only after the last one has ended."""
    ticker, df, middle = task
    df = df.reset_index(drop=True)
    _buy, sell = cross_signals(df)
    daily_range = atr(df)
    dates = pd.to_datetime(df['Date'])
    kwargs = dict(max_days=MAX_DAYS, stop_type='close_alert', open_end=True, exit_signal=sell)
    seed = zlib.crc32(ticker.encode()) % 100000
    found = breakouts(df)
    trades, last_exit, skipped, busy = [], -1, 0, 0
    for t, name, stop in found:
        if t < last_exit:
            busy += 1
            continue
        trade = simulate_trade(df, t, stop=stop, skip_invalid=True, **kwargs)
        if trade is None:
            continue
        if 'skipped' in trade:      # entry at or below the stop: not bought
            skipped += 1
            continue
        first_half = dates[t] < middle
        control = matched_control(df, t, stop, n=CONTROL_DAYS, seed=seed, daily_range=daily_range,
                                  start=None if first_half else middle, end=middle if first_half else None,
                                  **kwargs)
        last_exit = trade['exit_t']
        trades.append(dict(trade, asset=ticker, date=pd.Timestamp(dates[t]), pattern=name, control=control))
    return ticker, len(found), trades, skipped, busy


def run():
    print(f"######## {TEST} · {time.strftime('%d/%m/%Y %H:%M')} ########")
    data = prices()
    first = pd.Timestamp(min(df['Date'].iloc[0] for _n, df in data.values()))
    last = pd.Timestamp(max(df['Date'].iloc[-1] for _n, df in data.values()))
    middle = first + (last - first) / 2
    print(f"{len(data)} stocks and ETFs, {first:%d/%m/%Y} - {last:%d/%m/%Y}, halves split at {middle:%d/%m/%Y}")
    tasks = [(ticker, df, middle) for ticker, (_name, df) in data.items()]
    trades, signals, skipped, busy, start = [], 0, 0, 0, time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(12, (os.cpu_count() or 2) - 2))) as pool:
        for _ticker, count, found, s, b in pool.map(trades_of, tasks):
            trades, signals, skipped, busy = trades + found, signals + count, skipped + s, busy + b
    print(f"{signals} breakouts, {len(trades)} trades, {skipped} not bought (entry at or below the stop), {busy} "
          f"while a trade of the same asset was open ({time.time() - start:.0f} s)")
    frame = pd.DataFrame(trades)
    frame['control_ret'] = frame['control'].map(lambda c: c['ret'] if c else np.nan)
    frame.drop(columns='control').to_csv(TRADES_PATH, sep=';', index=False)
    records = frame.to_dict('records')
    pd.set_option('display.width', 250)

    # rules 9 and 10: excess over the matched control per trade, weekly clusters, DSR over all trials, random test
    table, cases = matched_table(records, middle)
    weekly = clusters(cases)
    n_trials = trials_total(1, TEST)
    dsr = deflated_sharpe(weekly, n_trials)   # spread under "no edge" (since 20/12/2026; was 0 = no correction)
    random = best_of_random({KIND: trade_pools(records)})
    print_best_of_random(random, TEST)
    rule10 = verdict(table)
    decision = release(rule10, dsr, None, None, random['p'].get(KIND, np.nan))
    print(f"\n== {TEST} · {KIND} ==")
    print(table.round(2).to_string(index=False))
    print(f"rule 10: {rule10} · DSR ({n_trials} trials): {dsr:.2f} · decision: {decision}")
    print("Assumptions: costs 0.2 % per trade (fees and the normal spread, not worse fills in hectic markets); the stop "
          "and the turn sell at the next open, gaps included.")

    # described: how long the trades ran, how they ended, by pattern
    print("\n== Described ==")
    print(f"holding days: mean {frame['days'].mean():.0f}, median {frame['days'].median():.0f}")
    print("ended by: " + ', '.join(f"{kind} {share:.0f} %" for kind, share in
                                    (frame['exit'].value_counts(normalize=True) * 100).items()))
    for name, group in frame.groupby('pattern'):
        print(f"{name}: {len(group)} trades, return {group['ret'].mean():+.2f} %, random days "
              f"{group['control_ret'].mean():+.2f} %, gains {(group['ret'] > 0).mean() * 100:.0f} % "
              f"(random days {group['control'].map(lambda c: c['up'] if c else np.nan).mean() * 100:.0f} %)")


if __name__ == '__main__':
    run()
