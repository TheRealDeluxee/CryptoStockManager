"""Backtest (planned 01/12/2026, docs/dev/backtesting.md): all CaSa alarms and infos again with the full method.
Walk forward day by day as the program sees it (250 values, 100-value window, func.alarm and
func.filter as in the program), all signals switched on. Chart patterns are left out (tested on 28/11/2026, no
edge, and too slow day by day); the loss limit needs your own position (no backtest).
Direction: rise expected for Positive-5, Score>8, Oversold, Cross-EMA Buy, 100-day low; fall expected for
Cross-EMA Sell, Negative-5, 100-day high (for these the alarm is a warning). Fixed holding periods 20/60 days
from the next open (rule 2a), compared with the baseline of the same asset; buy signals also as trades:
A = stop at a daily close 2 average daily ranges below the entry, sell after 60 days; C = no stop, 60 days;
D = like A, the stop moves to the entry at +1R. Trials (rule 9): 8 signals x 3 trade variants = 24.
Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/all_alerts.py [assets|neutral|crypto]"""
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, atr, baseline, entry_price, forward, judge, later_return, load_prices,   # noqa: E402
                    print_portfolio, print_robustness, setup, simulate_trade, trade_report, universe)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func, cl = setup()
func.seven_day_price_change = 10.0
func.alert_settings = {key: ('alarm', 'alarm') for key in func.ALERTS}
func.alert_scopes = {key: 'all' for key in func.ALERTS}
HISTORY, HORIZONS = 250, (20, 60)
RISE = {'121', '141', '151', '301', '362'}
FALL = {'201', '321', '361'}
LABELS = {code: values[1] for values in func.ALERTS.values() for code in values[0]}


def signals_of(ticker, df, asset_type):
    """Events and trades of one asset."""
    full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
    daily_range = atr(df)
    state = types.SimpleNamespace(alarm_prev={})
    events, trades = [], []
    for t in range(HISTORY + 10, len(full) - max(HORIZONS) - 1):
        hist = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        try:
            window = func.cut_to_window(hist)
            alarms, _, _ = func.alarm(window, ticker, False, 0, 0, 0, '100d', None, None, asset_type)
        except Exception:
            continue
        try:
            sent = func.filter(alarms, state)
        except Exception:
            sent = alarms
        date = pd.Timestamp(df['Date'].iloc[t])
        for code in sent:
            if code not in RISE and code not in FALL:
                continue
            sign = 1 if code in RISE else -1
            fwd = forward(df, t, sign, HORIZONS)
            if fwd is None:
                continue
            kind = LABELS.get(code, code)
            events.append(dict(fwd, asset=ticker, t=t, date=date, sign=sign, kind=kind))
            if sign > 0 and np.isfinite(daily_range[t]):
                entry = entry_price(df, t)
                stop = entry - 2 * daily_range[t] if entry else None
                for variant, kwargs in (('A stop 2 ranges', {'stop': stop}),
                                        ('C hold 60 days', {}),
                                        ('D stop 2 ranges, stop to entry at +1R', {'stop': stop, 'breakeven': True})):
                    trade = simulate_trade(df, t, max_days=60, **kwargs)
                    if trade:
                        trades.append(dict(trade, asset=ticker, date=date, kind=kind, variant=variant,
                                           later_ret=later_return(df, t, max_days=60, **kwargs)))
    return events, trades


def run(universe_name):
    data = load_prices(universe(universe_name), universe_name)
    asset_type = 'crypto' if universe_name == 'crypto' else 'stock'
    events, trades, base, hold = [], [], {}, []
    start = time.time()
    for ticker, (name, df) in data.items():
        if 'PriceLow' not in df or 'PriceOpen' not in df:
            continue
        base[ticker] = baseline(df, HORIZONS)
        hold.append(float(np.mean(df['Price'].pct_change().dropna())) * 100)
        try:
            e, tr = signals_of(ticker, df, asset_type)
        except Exception as error:
            print(f"skip {ticker}: {error}", flush=True)
            continue
        events += e
        trades += tr
        print(f"{ticker}: {len(e)} signals ({time.time() - start:.0f} s)", flush=True)
    ev, tr = pd.DataFrame(events), pd.DataFrame(trades)
    ev.to_csv(os.path.join(RESULTS, f'all_alerts_events_{universe_name}.csv'), sep=';', index=False)
    tr.to_csv(os.path.join(RESULTS, f'all_alerts_trades_{universe_name}.csv'), sep=';', index=False)
    pd.set_option('display.width', 250)
    buy_and_hold = float(np.mean(hold)) if hold else None
    # rules 9 and 10 per signal: 8 signals x 3 trade variants = 24 trials (planned)
    results = judge(ev, base, HORIZONS, 24, universe_name)
    summary = []
    for kind, (table, decision) in results.items():
        row = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == 'all')]
        if not row.empty:
            r = row.iloc[0]
            summary.append({'signal': kind, 'n': r['n'], 'independent': r['independent'],
                            'weeks': r.get('clusters'), 'avg %': r.get('avg %'), 'normal avg %': r.get('normal avg %'),
                            'excess %': r.get('excess %'), 'decision': decision})
        for variant, trade_group in (tr[tr['kind'] == kind].groupby('variant') if not tr.empty else []):
            print(f"\n   trades {kind} · {variant}:")
            print(trade_report(trade_group.to_dict('records'), buy_and_hold).to_string(index=False))
            print_robustness(trade_group.to_dict('records'), f"{kind} · {variant}")
            print_portfolio(trade_group.to_dict('records'), data, f"{kind} · {variant}")
    print(f"\n== {universe_name} · summary ({max(HORIZONS)} days, validation sample) ==")
    print(pd.DataFrame(summary).round(2).to_string(index=False))


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['assets', 'neutral', 'crypto']):
        run(name)
