"""Phase band: end a rise or fall earlier, at a turning point (the user's idea, 23/12/2026). Display only, no returns, no
trial. Rules written down before running in docs/dev/backtesting.md (Planned, "Phase band, earlier end at a turn").

    python backtests/phase_turn.py          neutral, assets (3 stretches of 61 days per stock, seed 1), 6 processes
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import phase_old as phases  # noqa: E402  (the method up to 0.1.42b11)

VARIANTS = ('today', 'ema12 falls 3 days', 'ema12 below ema26', 'swing 2.5 ATR', 'swing + ema12 falls')
DAYS, LOOK = 61, 60


def turned(close, fast, slow, unit, top, end, s, variant):
    """First day after the extreme `top` on which the variant sees the turn (kept until a new extreme), or None."""
    for t in range(top + 1, end + 1):
        falls = t >= 3 and all(s * (fast[t - k] - fast[t - k - 1]) < 0 for k in range(3))
        swing = s * (close[top] - close[t]) >= phases.SWING * unit[t]
        if {VARIANTS[1]: falls and t - top >= 3, VARIANTS[2]: s * (fast[t] - slow[t]) < 0, VARIANTS[3]: swing,
                VARIANTS[4]: swing and s * (fast[t] - fast[t - 1]) < 0}[variant]:
            return t
    return None


def one(job):
    name, df, starts = job
    close = df['Price'].to_numpy(float)
    fast = df['Price'].ewm(span=12, adjust=False).mean().to_numpy()
    slow = df['Price'].ewm(span=26, adjust=False).mean().to_numpy()
    unit = phases.atr(df).rolling(phases.MEDIAN, min_periods=20).median().bfill().to_numpy()
    rows, cuts, ends = [], {}, {}
    for number, start in enumerate(starts):
        before = {}
        for day in range(start, start + DAYS):
            base = phases.phases4(df.iloc[:day + 1], quiet=None)   # the band before the change
            offset = day + 1 - phases.SHOWN
            first, last, label = base[-1]
            for variant in VARIANTS:
                strip = np.full(phases.SHOWN, 'none', dtype=object)
                for a, b, word in base:
                    strip[a:b + 1] = word
                s = {'rising': 1, 'falling': -1}.get(label, 0)
                if s and variant != 'today':
                    top = offset + first + int(np.argmax(s * close[offset + first:offset + last + 1]))
                    hit = turned(close, fast, slow, unit, top, day, s, variant)
                    if hit is not None:
                        strip[top + 1 - offset:] = 'unclear'
                        cuts.setdefault((variant, s, top), hit)
                if s == 0 and variant == 'today' and len(base) > 1 and label == 'unclear' and base[-2][2] in ('rising', 'falling'):
                    side = 1 if base[-2][2] == 'rising' else -1
                    ends.setdefault((side, offset + base[-2][1]), day)
                if variant in before:
                    old = before[variant]
                    changed = (old[1:] != strip[:-1]).mean()
                    rows.append((variant, changed, changed > 0.2, old[-1] != strip[-1], strip[-1]))
                before[variant] = strip
    out = []
    for (variant, s, top), hit in cuts.items():
        ahead = close[hit + 1:hit + 1 + LOOK]
        if len(ahead) == LOOK:
            out.append((variant, s, hit - top, bool((s * (ahead - close[top]) > 0).any())))
    return rows, out, [day - top for (_, top), day in ends.items() if day > starts[0]]


def jobs(universe):
    prices = pd.read_pickle(os.path.join(HERE, 'results', f'prices_{universe}_v3.pkl'))
    prices = prices[1] if isinstance(prices, tuple) else prices
    rng = np.random.default_rng(1)
    for ticker, (name, df) in prices.items():
        df = df.reset_index() if 'Date' not in df else df.reset_index(drop=True)
        df = df.dropna(subset=['Price', 'PriceHigh', 'PriceLow']).tail(1200).reset_index(drop=True)
        low, high = max(350, len(df) - 756), len(df) - DAYS - LOOK - 1
        if high > low:
            yield ticker, df, sorted(int(x) for x in rng.integers(low, high, 3))


if __name__ == '__main__':
    for universe in ('neutral', 'assets'):
        work = list(jobs(universe))
        with ProcessPoolExecutor(6) as pool:
            done = list(pool.map(one, work, chunksize=2))
        rows = pd.DataFrame([r for d in done for r in d[0]], columns=['variant', 'a', 'b', 'c', 'label'])
        cuts = pd.DataFrame([r for d in done for r in d[1]], columns=['variant', 'side', 'delay', 'wrong'])
        print(f"\n{universe}: {len(work)} stocks, {len(rows) // len(VARIANTS)} day pairs")
        table = rows.groupby('variant', sort=False).agg(a=('a', 'mean'), b=('b', 'mean'), c=('c', 'mean'))
        print((table * [100, 100, 60]).round(2).to_string())
        print(rows.groupby('variant', sort=False)['label'].value_counts(normalize=True).unstack().mul(100).round(1).to_string())
        print(cuts.groupby(['variant', 'side'], sort=False).agg(n=('wrong', 'size'), delay=('delay', 'median'), wrong=('wrong', 'mean')).round(2).to_string())
        print('today: days from the extreme to the change of the label, median', np.median([x for d in done for x in d[2]]))
