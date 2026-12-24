"""Backtest (planned 01/12/2026, docs/dev/backtesting.md): drift after quarterly results (post-earnings
announcement drift, Bernard & Thomas 1989). Earnings surprise from Yahoo (get_earnings_dates: reported vs.
estimated profit per share). After the first trading day with the reaction, buy at the next open:
surprise >= +5 % (rise expected) and <= -5 % (fall expected; for you a warning, so no trades).
Results with fixed holding periods (20/60 days) and as trades for the positive surprises: A = stop at a daily
close 2 average daily ranges below the entry, sell after 60 days; C = no stop, sell after 60 days; D = like A,
the stop moves to the entry at +1R. Trials (rule 9): 2 directions x 3 variants = 6.
Yahoo has the dates of only some years, so the number of cases is small. Not part of the program; method:
docs/dev/backtesting.md. Run: python backtests/earnings_drift.py [assets|neutral]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, atr, baseline, entry_price, forward, judge, later_return, load_prices,   # noqa: E402
                    print_portfolio, print_robustness, setup, simulate_trade, trade_report, universe)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
import yfinance as yf   # noqa: E402

func, cl = setup()
HORIZONS, SURPRISE = (20, 60), 5.0


def reaction_index(dates, when):
    """Index of the first trading day that can react to a report at `when` (after 16:00 local: the next day)."""
    day = pd.Timestamp(when.date())
    if when.hour >= 16:
        day += pd.Timedelta(days=1)
    later = np.nonzero(dates.to_numpy() >= np.datetime64(day))[0]
    return int(later[0]) if len(later) else None


def run(universe_name):
    data = load_prices(universe(universe_name), universe_name)
    events, trades, base, hold = [], [], {}, []
    start = time.time()
    for ticker, (name, df) in data.items():
        try:
            reports = yf.Ticker(ticker).get_earnings_dates(limit=60)
        except Exception as error:
            print(f"{ticker}: no earnings dates ({error})", flush=True)
            continue
        if reports is None or reports.empty or 'Surprise(%)' not in reports:
            continue
        base[ticker] = baseline(df, HORIZONS)
        hold.append(float(np.mean(df['Price'].pct_change().dropna())) * 100)
        daily_range = atr(df)
        dates = pd.to_datetime(df['Date'])
        count = 0
        for when, row in reports.dropna(subset=['Surprise(%)']).iterrows():
            surprise = float(row['Surprise(%)'])
            if abs(surprise) < SURPRISE:
                continue
            t = reaction_index(dates, pd.Timestamp(when).tz_localize(None))
            if t is None:
                continue
            sign = 1 if surprise > 0 else -1
            fwd = forward(df, t, sign, HORIZONS)
            if fwd is None:
                continue
            date = pd.Timestamp(df['Date'].iloc[t])
            events.append(dict(fwd, asset=ticker, t=t, date=date, sign=sign, surprise=surprise,
                               kind='positive surprise' if sign > 0 else 'negative surprise'))
            count += 1
            if sign > 0 and np.isfinite(daily_range[t]):
                entry = entry_price(df, t)
                for variant, kwargs in (('A stop 2 ranges', {'stop': entry - 2 * daily_range[t]}),
                                        ('C hold 60 days', {}),
                                        ('D stop 2 ranges, stop to entry at +1R',
                                         {'stop': entry - 2 * daily_range[t], 'breakeven': True})):
                    trade = simulate_trade(df, t, max_days=60, **kwargs)
                    if trade:
                        trades.append(dict(trade, asset=ticker, date=date, variant=variant,
                                           later_ret=later_return(df, t, max_days=60, **kwargs)))
        print(f"{ticker}: {count} reports with a surprise of 5 % or more ({time.time() - start:.0f} s)", flush=True)
    ev, tr = pd.DataFrame(events), pd.DataFrame(trades)
    ev.to_csv(os.path.join(RESULTS, f'earnings_drift_events_{universe_name}.csv'), sep=';', index=False)
    tr.to_csv(os.path.join(RESULTS, f'earnings_drift_trades_{universe_name}.csv'), sep=';', index=False)
    pd.set_option('display.width', 250)
    buy_and_hold = float(np.mean(hold)) if hold else None
    # rules 9 and 10: 2 directions x 3 trade variants = 6 trials (planned)
    judge(ev, base, HORIZONS, 6, universe_name)
    for variant, group in tr.groupby('variant') if not tr.empty else []:
        print(f"\n   trades after a positive surprise, {variant}:")
        print(trade_report(group.to_dict('records'), buy_and_hold).to_string(index=False))
        print_robustness(group.to_dict('records'), f"positive surprise · {variant}")
        print_portfolio(group.to_dict('records'), data, f"positive surprise · {variant}")


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['assets', 'neutral']):
        run(name)
