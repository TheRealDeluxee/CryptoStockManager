"""Backtest (planned 01/12/2026, docs/dev/backtesting.md): base at the support, then the turn through the
resistance. Walk forward with CaSa's own zones (func.support_resistance on the 250 values up to the day before):
the price touched the support zone S1 within the last 60 days without a clear close below it, and today is the
first daily close at least half an average daily range (0.5 ATR) above the resistance R1.
Signals: 'base+break' (the rule), 'break only' (control: same breakout without the base), 'base+break 52w'
(R1 is close to the 52-week high). Results with fixed holding periods (20/60 days from the next open) and as
trades: A = stop below S1 (daily close), sell at the next resistance; B = the same, but only half at the
resistance; C = no stop, sell after 60 days; D = like A, the stop moves to the entry at +1R.
Trials (rule 9): 3 signals x 4 trade variants = 12. Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/base_breakout.py [assets|neutral]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, atr, baseline, data_report, entry_price, forward, judge, later_return,   # noqa: E402
                    load_prices, print_data_report, print_portfolio, print_robustness, setup, simulate_trade,
                    trade_report, universe)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func, cl = setup()
HISTORY, BASE_DAYS, HORIZONS = 250, 60, (20, 60)


def signals_of(ticker, df):
    """Events and trades of one stock."""
    close = df['Price'].to_numpy(float)
    low = df['PriceLow'].to_numpy(float)
    high = df['PriceHigh'].to_numpy(float)
    daily_range = atr(df)
    events, trades = [], []
    last_break = -999
    for t in range(HISTORY + 1, len(df) - max(HORIZONS) - 1):
        # quick pre-check (most days): only a day that closes at a 5-day high can break a resistance
        if close[t] < close[t - 5:t].max() or not np.isfinite(daily_range[t]):
            continue
        before = df.iloc[t - HISTORY:t].reset_index(drop=True)          # up to the day before (no look-ahead)
        resistance, support = func.support_resistance(before)
        if resistance is None:
            continue
        margin = 0.5 * daily_range[t]
        if not (close[t] > resistance['high'] + margin and close[t - 1] <= resistance['high'] + margin):
            continue
        if t - last_break < 20:          # one breakout per move
            continue
        last_break = t
        window = slice(t - BASE_DAYS, t)
        based = (support is not None and low[window].min() <= support['high']
                 and close[window].min() >= support['low'] - margin)
        # the 52-week high of the days before (at most 252; at t = 251 the slice t-252:t was empty, 20/12/2026)
        near_high = resistance['high'] >= 0.97 * high[max(0, t - 252):t].max()
        kinds = ['break only'] + (['base+break'] if based else []) + (['base+break 52w'] if based and near_high else [])
        fwd = forward(df, t, 1, HORIZONS)
        if fwd is None:
            continue
        after = df.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)   # zones known after the close of day t
        target_zone, _ = func.support_resistance(after)
        target = target_zone['low'] if target_zone else None
        stop = support['low'] - margin if support else None
        date = pd.Timestamp(df['Date'].iloc[t])
        for kind in kinds:
            events.append(dict(fwd, asset=ticker, t=t, date=date, sign=1, kind=kind))
            for variant, kwargs in (('A stop+target', {'stop': stop, 'target': target}),
                                    ('B stop+half at target', {'stop': stop, 'target': target, 'half_at_target': True}),
                                    ('C hold 60 days', {}),
                                    ('D stop+target, stop to entry at +1R', {'stop': stop, 'target': target,
                                                                            'breakeven': True})):
                trade = simulate_trade(df, t, max_days=60, **kwargs)
                if trade:
                    trades.append(dict(trade, asset=ticker, date=date, kind=kind, variant=variant,
                                       later_ret=later_return(df, t, max_days=60, **kwargs)))
    return events, trades


def run(universe_name):
    print(f"\n######## base breakout · {universe_name} · {time.strftime('%d/%m/%Y %H:%M')} ########", flush=True)
    expected = universe(universe_name)
    data = load_prices(expected, universe_name)
    # the data report the release needs since 09/12/2026 (added for the run of 20/12/2026; the signals are unchanged)
    report = data_report(expected, data, min(df['Date'].iloc[0] for _n, df in data.values()),
                         max(df['Date'].iloc[-1] for _n, df in data.values()))
    print_data_report(report, universe_name)
    events, trades, base, hold = [], [], {}, []
    start = time.time()
    for ticker, (name, df) in data.items():
        if 'PriceLow' not in df or df['PriceLow'].isna().any():
            continue
        base[ticker] = baseline(df, HORIZONS)
        hold.append(float(np.mean(df['Price'].pct_change().dropna())) * 100)
        e, tr = signals_of(ticker, df)
        events += e
        trades += tr
        print(f"{ticker}: {sum(x['kind'] == 'base+break' for x in e)} base breakouts ({time.time() - start:.0f} s)",
              flush=True)
    ev, tr = pd.DataFrame(events), pd.DataFrame(trades)
    ev.to_csv(os.path.join(RESULTS, f'base_breakout_events_{universe_name}.csv'), sep=';', index=False)
    tr.to_csv(os.path.join(RESULTS, f'base_breakout_trades_{universe_name}.csv'), sep=';', index=False)
    pd.set_option('display.width', 250)
    buy_and_hold = float(np.mean(hold)) if hold else None
    # rules 9 and 10: 3 signals x 4 trade variants = 12 trials (planned); the signals are variants of one idea
    results = judge(ev, base, HORIZONS, 12, universe_name, use_pbo=True, data=report)
    for kind in results:
        for variant, trade_group in tr[tr['kind'] == kind].groupby('variant'):
            print(f"\n   trades {kind} · {variant}:")
            print(trade_report(trade_group.to_dict('records'), buy_and_hold).to_string(index=False))
            print_robustness(trade_group.to_dict('records'), f"{kind} · {variant}")
            print_portfolio(trade_group.to_dict('records'), data, f"{kind} · {variant}")


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['assets', 'neutral']):
        run(name)
