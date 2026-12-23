"""Phase band: say that a sideways phase may be forming, and start it where the range began (the user's chart and idea,
23/12/2026). Display only, no returns, no trial. Rules written down before running in docs/dev/backtesting.md (Planned,
"Phase band, a sideways phase that forms").

    python backtests/phase_forming.py            neutral, assets (3 stretches of 61 days per stock, seed 1), 6 processes
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import phases_b8 as phases  # noqa: E402  (the rules of 0.1.42b8, whose text is changed below)
from phase_turn import DAYS, LOOK, jobs  # noqa: E402

EARLY = 12                                                     # days in the range before "forming"
VARIANTS = tuple(itertools.product((4, 5, 6), (20, 25, 30), (1, 3, 5)))      # R in ATR, L days, C days in a row
FLAT = ('forming', 'sideways')


def range_start(close, unit, latest, height):
    """The earliest day from which the closes stay within `height` ATR without a direction (the line through them moves at
    most half of their height), at the latest `latest`; None without one."""
    for begin in range(latest + 1):
        part = close[begin:]
        tall = part.max() - part.min()
        if tall <= height * unit and len(part) >= EARLY and abs(np.polyfit(np.arange(len(part)), part, 1)[0]) * (len(part) - 1) <= tall / 2:
            return begin
    return None


def band(df):
    """Today's band as labels of the shown days, the first day after the last rise or fall when the band ends "unclear" or
    "sideways" after one (else None), the shown closes and the ATR."""
    found = phases.phases4(df)
    strip = np.full(phases.SHOWN, 'none', dtype=object)
    for a, b, word in found:
        strip[a:b + 1] = word
    after = len(found) > 1 and found[-1][2] in ('unclear', 'sideways') and found[-2][2] in ('rising', 'falling')
    unit = phases.atr(df.tail(phases.WINDOW)).rolling(phases.MEDIAN, min_periods=20).median().iloc[-1]
    return strip, found[-1][0] if after else None, df['Price'].to_numpy(float)[-phases.SHOWN:], unit


def changed_bands(days):
    """{(R, L, C): (labels, first day of the range or None)} for the last of `days` = band() of some days in a row."""
    strip, latest, close, unit = days[-1]
    found = {}
    for height in (4, 5, 6):
        begins = [None if last is None else range_start(c, u, last, height) for _, last, c, u in days[-5:]]
        for least, rows in itertools.product((20, 25, 30), (1, 3, 5)):
            new, begin = strip.copy(), None
            if latest is not None:
                length = phases.SHOWN - latest
                if length < least:
                    new[latest:] = 'unclear'
                if len(begins) >= rows and all(b is not None for b in begins[-rows:]):
                    begin = begins[-1]
                    new[begin:] = 'sideways' if phases.SHOWN - begin >= least else 'forming'
            found[(height, least, rows)] = (new, begin)
    return found


def one(job):
    _, df, starts = job
    close = df['Price'].to_numpy(float)
    rows, spells = [], []
    for start in starts:
        bands = [band(df.iloc[:day + 1]) for day in range(start - 4, start + DAYS)]
        before, seen = None, {}
        for k in range(4, len(bands)):
            day = start - 4 + k
            now = {'today': (bands[k][0], None), **changed_bands(bands[k - 4:k + 1])}
            side = 0
            if bands[k][1]:
                side = 1 if bands[k][0][bands[k][1] - 1] == 'rising' else -1
            for name, (strip, begin) in now.items():
                if before:
                    old = before[name][0]
                    changed = (old[1:] != strip[:-1]).mean()
                    rows.append((name, changed, changed > 0.2, old[-1] != strip[-1], strip[-1]))
                    if strip[-1] == 'forming' and old[-1] != 'forming':          # what comes first after it appears
                        first = day - (phases.SHOWN - 1) + begin
                        low, high, unit = close[first:day + 1].min(), close[first:day + 1].max(), bands[k][3]
                        need = name[1] - (day - first + 1)
                        end = 'sideways'
                        for t in range(day + 1, day + need + 1):
                            if close[t] > high + unit or close[t] < low - unit:
                                end = 'old direction' if side * (close[t] - close[day]) > 0 else 'other direction'
                                break
                        spells.append((name, end, day - first + 1))
            before = now
    return rows, spells


if __name__ == '__main__':
    for universe in ('neutral', 'assets'):
        with ProcessPoolExecutor(6) as pool:
            done = list(pool.map(one, list(jobs(universe)), chunksize=2))
        rows = pd.DataFrame([r for d in done for r in d[0]], columns=['V', 'a', 'b', 'c', 'label'])
        spells = pd.DataFrame([r for d in done for r in d[1]], columns=['V', 'end', 'age'])
        rows['V'], spells['V'] = rows['V'].astype(str), spells['V'].astype(str)
        table = (rows.groupby('V').agg(a=('a', 'mean'), b=('b', 'mean'), c=('c', 'mean')) * [100, 100, 60]).round(2)
        labels = rows.groupby('V')['label'].value_counts(normalize=True).unstack().mul(100).round(0)
        ends = spells.groupby('V')['end'].value_counts(normalize=True).unstack().mul(100).round(0)
        print(f"\n{universe}: {len(done)} stocks, {(rows['V'] == 'today').sum()} day pairs")
        print(table.join(labels).join(ends, rsuffix=' next').join(spells.groupby('V').size().rename('n')).to_string())
