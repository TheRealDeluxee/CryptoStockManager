"""RSI14 crosses 60 or 40 with the EMA20 (written down 23/12/2026 before running, docs/dev/backtesting.md): the rules of a
public TradingView indicator the user asked about. Up = RSI14 crosses above 60 and the close is above the EMA20, down =
RSI14 crosses below 40 and the close is below the EMA20. Price files of 20/12/2026 (no download). Not part of the program.
Run: python backtests/rsi_cross.py"""
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, baseline, forward, judge, trials_total   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

TEST = 'RSI14 crosses 60 or 40 with the EMA20'
OWN_TRIALS = 2


def signals(price):
    """(crosses, signals): +1 up, -1 down, 0 nothing, per day; crosses without, signals with the EMA20."""
    rsi = func.calculate_rsi(pd.DataFrame({'Price': price}), window=14)
    ema20 = price.ewm(span=20, adjust=False).mean()
    up = (rsi > 60) & (rsi.shift(1) <= 60)
    down = (rsi < 40) & (rsi.shift(1) >= 40)
    crosses = up.astype(int) - down.astype(int)
    return crosses, crosses.where((up & (price > ema20)) | (down & (price < ema20)), 0)


def main():
    pd.set_option('display.width', 250)
    for universe in ('assets', 'neutral'):
        with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
            data = {ticker: df.reset_index(drop=True) for ticker, (_, df) in pickle.load(file).items()}
        events, crossed, kept, years = [], {1: 0, -1: 0}, {1: 0, -1: 0}, 0
        for ticker, df in data.items():
            crosses, found = signals(df['PriceNative'].astype(float))
            years += (len(df) - 250) / 252
            for sign in (1, -1):
                crossed[sign] += int((crosses.iloc[250:] == sign).sum())
                kept[sign] += int((found.iloc[250:] == sign).sum())
            for t in found.index[(found != 0) & (found.index >= 250)]:
                result = forward(df, t, int(found[t]), (20, 60))
                if result is not None:
                    events.append(dict(result, asset=ticker, t=t, date=df['Date'].iloc[t], sign=int(found[t]),
                                       kind='up: RSI14 above 60' if found[t] > 0 else 'down: RSI14 below 40'))
        print(f"\n######## {universe}: {len(data)} assets")
        for sign, word in ((1, 'up'), (-1, 'down')):
            print(f"{word}: {crossed[sign]} crosses, {crossed[sign] - kept[sign]} left out by the EMA20 "
                  f"({(1 - kept[sign] / crossed[sign]) * 100:.1f} %), {kept[sign] / years:.1f} signals a year per asset")
        base = {ticker: baseline(df, (20, 60)) for ticker, df in data.items()}
        judge(pd.DataFrame(events), base, (20, 60), trials_total(OWN_TRIALS, TEST), universe)


if __name__ == '__main__':
    main()
