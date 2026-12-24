"""Phase band as flat pieces and ramps (a test, not in CaSa). Display only, no returns, no trial. Rules written down before running in
docs/dev/backtesting.md (Planned, "Phase band as flat pieces and ramps").

    python backtests/phase_ramps.py            stability (stocks, coins) and made-up prices, 10 processes, about ten minutes; an argument n takes every n-th asset
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import phase_old as phases  # noqa: E402  (the method up to 0.1.42b11)

SHOWN, WALK, WINDOW = 100, 60, 310          # days shown, days walked through for the hold, closes split
FLAT, MOVE, EDGE_MOVE, PAUSE, FORMING, STEP = 25, 6, 3, 30, 13, 0.8
VARIANTS = tuple(itertools.product((30, 45), (20, 50), (True, False)))      # P, H, J


def pieces(y, penalty, hold):
    """[(start, end, ramp?)] of the last day of y (closes in ATR), end exclusive."""
    n, x = len(y), np.arange(len(y), dtype=float)
    sums = [np.r_[0, np.cumsum(v)] for v in (x, x * x, y, y * y, x * y)]

    def cost(i, j):
        """Squared distance of y[i:j] to its mean and to its line, and the move of that line; i may be an array."""
        k = j - i
        sx, sxx, sy, syy, sxy = (s[j] - s[i] for s in sums)
        vxx, vyy, vxy = sxx - sx * sx / k, syy - sy * sy / k, sxy - sx * sy / k
        slope = vxy / vxx
        return vyy, vyy - vxy * slope, np.abs(slope * (k - 1))

    best = np.full((2, n + 1), np.inf)      # the last piece is flat (0) or a ramp (1)
    best[:, 0] = 0
    back, kind = np.zeros((2, n + 1), int), np.zeros((2, n + 1), int)

    def path(j, k, i, before):
        out = [(i, j, k)]
        j, k = i, before
        while j > 0:
            out.append((back[k, j], j, k))
            j, k = back[k, j], kind[k, j]
        return out[::-1]

    old = None
    for j in range(3, n + 1):
        i = np.arange(0, j - 2)
        flat, line, move = cost(i, j)
        before = np.argmin(best[:, :j - 2], axis=0)
        ramp = best[before, i] + np.where(move >= MOVE, line, np.inf) + penalty
        level = best[1, :j - 2] + flat + penalty
        r = int(np.argmin(ramp))
        if j > n - WALK:                    # this day as the last one: its flat piece may be young
            f = int(np.argmin(level))
            new, value = ((path(j, 0, f, 1), level[f]) if level[f] <= ramp[r] else (path(j, 1, r, before[r]), ramp[r]))
            if old is not None:
                kept = old[:-1] + [(old[-1][0], j, old[-1][2])]
                total = 0
                for a, b, k in kept:
                    flat_cost, line_cost, moved = cost(a, b)
                    total += penalty + (flat_cost if not k else line_cost if moved >= MOVE else np.inf)
                if total <= value + hold:
                    new = kept
            old = new
        best[1, j], back[1, j], kind[1, j] = ramp[r], r, before[r]
        level[(j - i < FLAT) & (i > 0)] = np.inf
        f = int(np.argmin(level))
        best[0, j], back[0, j], kind[0, j] = level[f], f, 1
    return old


def band(df, penalty=45, hold=20, join=True):
    """Labels of the last SHOWN days of df (Price, PriceHigh, PriceLow; the days up to the shown one)."""
    unit = phases.atr(df.tail(350)).rolling(250, min_periods=20).median().iloc[-1]
    y = df['Price'].to_numpy(float)[-WINDOW:] / unit
    n = len(y)
    first = n - SHOWN
    named = [[a, b, 0 if not ramp else 1 if y[b - 1] > y[a] else -1] for a, b, ramp in pieces(y, penalty, hold)]
    if join:
        for k in range(1, len(named) - 1):
            if not named[k][2] and named[k][1] - named[k][0] <= PAUSE and named[k - 1][2] == named[k + 1][2]:
                named[k][2] = named[k - 1][2]
    out = np.empty(n, dtype=object)
    for a, b, side in named:
        if a < first < b and side:
            part = y[first:b]
            if len(part) < 3 or side * np.polyfit(np.arange(len(part)), part, 1)[0] * (len(part) - 1) < EDGE_MOVE:
                side = 0
        out[a:b] = phases.NAMES[side]
    a, b, side = named[-1]
    if not side and len(named) > 1 and b - a < FLAT:
        out[a:] = 'forming' if b - a >= FORMING else 'unclear'
    return out[first:]


def hanging(s, penalty=30, hold=20, move=5, near=2.5, raw=None, lasting=0.0, least=FLAT):
    """Round 2, [(first knot, last knot, ramp?)]: the pieces hang together. A ramp is the line from the price at its first to the
    price at its last knot; a flat piece begins and ends within `near` ATR of its level. s: smoothed closes in ATR.
    lasting: share of a disturbance that is still there the next day. Then the raw closes are calculated back: only what is new each
    day counts as a miss, not the same miss again and again (likelihood of an AR(1) noise with a daily step of STEP ATR)."""
    n, x = len(s), np.arange(len(s), dtype=float)
    sums = [np.r_[0, np.cumsum(v)] for v in (s, s * s, x * s, x, x * x)]
    if lasting:
        new_part = raw - lasting * np.r_[raw[0], raw[:-1]]
        new_sums = [np.r_[0, np.cumsum(v)] for v in (new_part, new_part * new_part, x * new_part, x, x * x)]

    def miss(i, j, base, slope):
        """Sum of the squared new parts of the days i..j-1 around the line base + slope * day."""
        k = j - i
        a, b, c, d, e = (q[j] - q[i] for q in new_sums)
        base, slope = base * (1 - lasting) + slope * lasting, slope * (1 - lasting)
        return (b - 2 * base * a - 2 * slope * c + k * base * base + 2 * base * slope * d + slope * slope * e) / STEP ** 2

    def flat(i, j):
        k = j - i + 1
        a, b = sums[0][j + 1] - sums[0][i], sums[1][j + 1] - sums[1][i]
        return (miss(i, j + 1, a / k, 0.0) if lasting else b - a * a / k), a / k

    def ramp(i, j):
        k = j - i
        a, b, c, d, e = (q[j] - q[i] for q in sums)
        slope = (s[j] - s[i]) / k
        base = s[i] - slope * i
        if lasting:
            return miss(i, j, base, slope)
        return b - 2 * base * a - 2 * slope * c + k * base * base + 2 * base * slope * d + slope * slope * e

    best = np.full((2, n), np.inf)
    best[:, 0] = 0
    back, kind = np.zeros((2, n), int), np.zeros((2, n), int)

    def path(j, k, i, before):
        out = [(i, j, k)]
        j, k = i, before
        while j > 0:
            out.append((back[k, j], j, k))
            j, k = back[k, j], kind[k, j]
        return out[::-1]

    old = None
    for j in range(2, n):
        i = np.arange(0, j - 1)
        before = np.argmin(best[:, :j - 1], axis=0)
        up = best[before, i] + np.where(np.abs(s[j] - s[i]) >= move, ramp(i, j), np.inf) + penalty
        cost, level = flat(i, j)
        still = np.where((i == 0) | (np.abs(s[i] - level) <= near), best[1, :j - 1] + cost + penalty, np.inf)
        r = int(np.argmin(up))
        if j >= n - WALK:                   # this day as the last one: its flat piece may be young and end anywhere
            f = int(np.argmin(still))
            new, value = (path(j, 0, f, 1), still[f]) if still[f] <= up[r] else (path(j, 1, r, before[r]), up[r])
            if old is not None:
                kept = old[:-1] + [(old[-1][0], j, old[-1][2])]
                total = sum(penalty + (flat(a, b)[0] if not k else ramp(a, b) if abs(s[b] - s[a]) >= move else np.inf) for a, b, k in kept)
                if total <= value + hold:
                    new = kept
            old = new
        best[1, j], back[1, j], kind[1, j] = up[r], r, before[r]
        still = np.where((np.abs(s[j] - level) <= near) & (j - i >= least), still, np.inf)
        f = int(np.argmin(still))
        best[0, j], back[0, j], kind[0, j] = still[f], f, 1
    return old


def smoothed(s, kind):
    """The closes s without their hectic part. Only days up to the shown one are used, so the filters may run in both directions."""
    if kind == 'none':
        return s.to_numpy(float)
    if kind.startswith('median') and '+low' in kind:    # first what comes back at once (up to half the days of the median), then the rest
        days, kind = kind[6:].split('+')
        s = s.rolling(int(days), center=True, min_periods=1).median()
    if kind.startswith('low'):
        from scipy.signal import butter, sosfiltfilt        # only for the test
        return sosfiltfilt(butter(2, 2 / int(kind[3:]), output='sos'), s.to_numpy(float))
    s = s.rolling(5, center=True, min_periods=1).median()
    return (s.rolling(3, center=True, min_periods=1).mean() if kind == 'median+mean' else s).to_numpy()


def band2(df, hold=20, smooth='median', penalty=30, move=5, near=2.5, keep=False, join=0, lasting=0.0, least=FLAT):
    """Round 2: as band(), the closes smoothed by a median of 5 days (one or two odd candles count for nothing).
    keep: the phase before stays the newest one while a new flat piece is younger than FORMING days (no grey).
    least: days of a flat piece that counts as sideways.
    join: a flat piece of at most that many days between two ramps of the same direction belongs to them."""
    unit = phases.atr(df.tail(350)).rolling(250, min_periods=20).median().iloc[-1]
    raw = df['Price'].tail(WINDOW) / unit
    s = smoothed(raw, smooth)
    first, out, found = len(s) - SHOWN, np.empty(len(s), dtype=object), hanging(s, penalty, hold, move, near, raw.to_numpy(float), lasting, least)
    sides = [0 if not ramp else 1 if s[b] > s[a] else -1 for a, b, ramp in found]
    for k in range(1, len(found) - 1):
        if not sides[k] and found[k][1] - found[k][0] <= join and sides[k - 1] == sides[k + 1]:
            sides[k] = sides[k - 1]
    for (a, b, ramp), side in zip(found, sides):
        if a < first < b and side and side * s[b] - (side * s[first:b + 1]).min() < EDGE_MOVE:
            side = 0
        out[a + 1 if a else 0:b + 1] = phases.NAMES[side]
    a, b, ramp = found[-1]
    if not ramp and len(found) > 1 and b - a < least:
        out[a + 1:] = 'forming' if b - a >= FORMING else out[a] if keep else 'unclear'
    return out[first:]


def today(df):
    out = np.full(SHOWN, 'none', dtype=object)
    for a, b, label in phases.chart_phases(df, SHOWN):
        out[a:b + 1] = label
    return out


def bands(df):
    """Round 1: band(df, *variant) for the VARIANTS instead."""
    return {'today': today(df), **{f'round 2, H {hold}': band2(df, hold) for hold in (20, 50)}}


def stability(job):
    group, df, starts = job
    rows = []
    for start in starts:
        before = {}
        for t in range(start, start + 61):
            for variant, labels in bands(df.iloc[max(0, t - 499):t + 1]).items():
                newest = 'unclear' if labels[-1] == 'forming' else labels[-1]
                if variant in before:
                    old, last = before[variant]
                    changed = (old[1:] != labels[:-1]).mean()
                    rows.append((group, str(variant), changed, changed > 0.2, newest != last, 1 + (labels[1:] != labels[:-1]).sum(), newest))
                before[variant] = labels, newest
    return rows


def made_up(seed):
    """(prices, true labels): flat pieces (closes that return to a level) and ramps, daily range and noise as in stocks."""
    rng = np.random.default_rng(seed)
    move, label = [], []
    while len(move) < 460:
        days, swing = int(rng.integers(25, 71)), np.zeros(1)
        for _ in range(days):
            swing = np.append(swing, 0.9 * swing[-1] + rng.normal(0, 0.8))
        move += list(np.diff(swing))
        label += ['sideways'] * days
        days, side = int(rng.integers(8, 61)), int(rng.choice((1, -1)))
        move += list(side * rng.uniform(7, 14) / days + rng.normal(0, 0.8, days))
        label += ['rising' if side > 0 else 'falling'] * days
    cut = int(rng.integers(0, len(move) - 430))
    close = 100 + np.cumsum(move)[cut:cut + 430]
    before = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0, 0.2, (2, len(close))))
    return (pd.DataFrame({'Price': close, 'PriceHigh': np.maximum(close, before) + wick[0], 'PriceLow': np.minimum(close, before) - wick[1]}),
            np.array(label[cut:cut + 430], dtype=object))


def truth(seed):
    df, label = made_up(seed)
    rows = []
    for variant, labels in bands(df).items():
        said = np.where(labels == 'forming', 'sideways', labels)
        rows.append((str(variant), (said == label[-SHOWN:]).mean(), said[-1] == label[-1]))
    return rows


if __name__ == '__main__':
    from phase_crypto import load
    from phase_turn import jobs
    rng, work = np.random.default_rng(1), [('stocks', df, starts) for _, df, starts in jobs('neutral')]
    for coin, df in load().items():
        work.append(('coins', df, sorted(int(x) for x in rng.integers(max(365, len(df) - 600), len(df) - 61, 3))))
    if len(sys.argv) > 1:
        work = work[::int(sys.argv[1])]
    with ProcessPoolExecutor(10) as pool:
        made = pd.DataFrame([r for rows in pool.map(truth, range(300), chunksize=5) for r in rows], columns=['variant', 'right', 'newest'])
        print(made.groupby('variant', sort=False).mean().mul(100).round(1).to_string(), flush=True)
        rows = pd.DataFrame([r for rows in pool.map(stability, work) for r in rows], columns=['group', 'variant', 'a', 'b', 'c', 'pieces', 'label'])
    print(rows.groupby(['group', 'variant'], sort=False)[['a', 'b', 'c', 'pieces']].mean().mul([100, 100, 60, 1]).round(2).to_string())
    print(rows.groupby(['group', 'variant'], sort=False)['label'].value_counts(normalize=True).unstack().mul(100).round(0).to_string())
