"""Phases for crypto: do the rules of phases.py work with Binance's daily high and low? Display only, no returns, no trial.
Rules written down before running in docs/dev/backtesting.md (Planned, "Phases for crypto").

    python backtests/phase_crypto.py            the counts, 10 processes, about three minutes (loads Binance's day candles once)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import phase_old as phases  # noqa: E402  (the method up to 0.1.42b11)
from phase_turn import DAYS, HERE, jobs  # noqa: E402

COINS = ('BTC ETH SOL XRP BNB ADA DOGE TRX AVAX LINK DOT LTC BCH NEAR UNI XLM ATOM ETC HBAR AAVE SUI ICP FIL ALGO').split()
STORE = os.path.join(HERE, 'results', 'phase_crypto_prices.pkl')
HISTORY = 365                                                  # days CoinGecko's free API gives


def candles(pair):
    """Finished day candles of a Binance pair; None when Binance does not know it."""
    answer = requests.get('https://api.binance.com/api/v3/klines', timeout=20, params={'symbol': pair, 'interval': '1d', 'limit': 1000})
    if answer.status_code == 400:
        return None
    answer.raise_for_status()
    df = pd.DataFrame([row[:5] for row in answer.json()], columns=['Date', 'Open', 'PriceHigh', 'PriceLow', 'Price']).iloc[:-1]
    df['Date'] = pd.to_datetime(df['Date'], unit='ms')
    return df.astype({name: float for name in ('Open', 'PriceHigh', 'PriceLow', 'Price')})


def load():
    if os.path.exists(STORE):
        return pd.read_pickle(STORE)
    euro, found = candles('EURUSDT').set_index('Date')['Price'], {}
    for coin in COINS:
        df = candles(coin + 'EUR')
        if df is None or len(df) < 1000 - 1:                   # as CaSa: euro first; a young euro pair is too short for this test
            df = candles(coin + 'USDT')
            rate = euro.reindex(df['Date']).to_numpy()
            df[['PriceHigh', 'PriceLow', 'Price']] = df[['PriceHigh', 'PriceLow', 'Price']].div(rate, axis=0)
        found[coin] = df[['Date', 'Price', 'PriceHigh', 'PriceLow']].dropna().reset_index(drop=True)
    pd.to_pickle(found, STORE)
    return found


def closes_only(df):
    before = df['Price'].shift(1).fillna(df['Price'])
    return df.assign(PriceHigh=np.maximum(df['Price'], before), PriceLow=np.minimum(df['Price'], before))


def strip(df):
    out = np.full(phases.SHOWN, 'none', dtype=object)
    for first, last, label in phases.chart_phases(df, phases.SHOWN):
        out[first:last + 1] = label
    return out


def one(job):
    name, df, starts, variants = job
    cut = {'A': lambda t: df.iloc[max(0, t - HISTORY + 1):t + 1], 'C': lambda t: df.iloc[:t + 1], 'stocks': lambda t: df.iloc[:t + 1]}
    flat = closes_only(df)
    cut['B'] = lambda t: flat.iloc[max(0, t - HISTORY + 1):t + 1]
    rows = []
    for start in starts:
        before = {}
        for t in range(start, start + DAYS):
            now = {variant: strip(cut[variant](t)) for variant in variants}
            for variant, labels in now.items():
                same = (labels == now['A']).mean() if 'A' in now else np.nan
                newest = 'unclear' if labels[-1] == 'forming' else labels[-1]
                if variant in before:
                    old, last = before[variant]
                    changed = (old[1:] != labels[:-1]).mean()
                    rows.append((variant, changed, changed > 0.2, newest != last, same, labels[-1]))
                before[variant] = labels, newest
    return rows


if __name__ == '__main__':
    rng, work = np.random.default_rng(1), []
    for coin, df in load().items():
        starts = sorted(int(x) for x in rng.integers(max(HISTORY, len(df) - 600), len(df) - DAYS, 3))
        work.append((coin, df, starts, 'ABC'))
    work += [(ticker, df, starts, ('stocks',)) for ticker, df, starts in list(jobs('neutral'))[::2]]   # every second stock: enough to compare
    with ProcessPoolExecutor(10) as pool:
        rows = pd.DataFrame([row for found in pool.map(one, work, chunksize=2) for row in found],
                            columns=['variant', 'a', 'b', 'c', 'same as A', 'label'])
    print(rows.groupby('variant').agg(days=('a', 'size'), a=('a', 'mean'), b=('b', 'mean'), c=('c', 'mean'), same=('same as A', 'mean'))
          .mul({'days': 1, 'a': 100, 'b': 100, 'c': 60, 'same': 100}).round(2).to_string())
    print(rows.groupby('variant')['label'].value_counts(normalize=True).unstack().mul(100).round(1).to_string())
