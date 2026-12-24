"""Phase band, free segmentation: the course is rebuilt as one unbroken line of calm levels and straight moves; how many there are follows
from the prices. Display only, no returns. Rules and results: docs/dev/backtesting.md ("Phase band"). Only numpy and pandas.

The line is the cheapest one over all borders and all levels (dynamic programming): every phase costs a fee, every day costs its distance
from the line. Because the line never breaks, sideways - falling - sideways at the same level cannot come out. The line is read on each of
the last days as it was then; the days vote, so that a phase that was shown does not change with one new close.
"""
import numpy as np
import pandas as pd

S, R, F = 'sideways', 'rising', 'falling'
NAMES = np.array([S, R, F], object)
SHOWN = 100
SETTING = dict(fee=25.0, calm_fee=20.0, small=4.0, sure=8.0, pace=0.1, cap=4.0, room=0.75, short=16, weight=0.75, soft=2.0, noisy=1.0, step=2, levels=24)


def middle(y, n):
    """Rolling median, the ends mirrored: a single candle counts for nothing."""
    half = n // 2
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(y, half, mode='reflect'), n), axis=1)


def without_trips(pieces, days, same=0.35):
    """There and at once back to nearly the same level within a few days is no phase (the user), only a stay that lasts is one."""
    out = list(pieces)
    k = 1
    while k < len(out) - 1:
        (a, b, side, u, v), (c, d, other, _, w) = out[k:k + 2]
        before, after = out[k - 1], out[k + 2] if k + 2 < len(out) else None
        if side and other == -side and not before[2] and (after is None or not after[2]) and d - a <= days and abs(w - u) < same * abs(v - u):
            out[k - 1:k + 3] = [(before[0], after[1] if after else d, 0, before[3], w)]
            k = max(1, k - 1)
        else:
            k += 1
    return out


def ranges(df):
    """Average daily range (ATR 14) of every day."""
    before = df['Price'].shift().fillna(df['Price'].iloc[0])
    span = np.maximum(df['PriceHigh'], before) - np.minimum(df['PriceLow'], before)
    return span.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()


def lines(y, ends, step=2, levels=28, fee=30.0, calm_fee=30.0, small=4.0, sure=8.0, pace=0.1, cap=4.0, room=1.0, short=12, weight=1.0, soft=0.0, ease=0.0, noisy=0.0):
    """[pieces (first day, last day, 0 / 1 / -1, level, level)] of the cheapest line of y up to each day of ends."""
    if noisy:                                                                 # a restless chart has to show more for a new phase
        restless = max(1.0, np.abs(y - middle(y, 11)).mean() / 0.4) ** noisy
        fee, calm_fee = fee * restless, calm_fee * restless
    last = len(y) - 1
    days = np.arange(last % step, last + 1, step)
    if days[0]:
        days = np.r_[0, days]
    grid = np.linspace(y.min(), y.max(), max(8, min(levels, int(np.ptp(y) / 0.5) + 2)))
    n, m = len(days), len(grid)
    away = np.clip(np.abs(y[:, None] - grid) - room, 0, cap) ** 2
    calm = np.vstack([np.zeros(m), np.cumsum(away, axis=0)])                 # cost of the days before k at each level
    t = np.arange(len(y), dtype=float)
    sums = [np.r_[0, np.cumsum(v)] for v in (y * y, y, t * y)]
    rise = grid[None, :] - grid[:, None]                                      # from level (row) to level (column)
    cost, back = np.full((n, 3, m), np.inf), np.zeros((n, 3, m, 3), int)
    free = np.zeros((n, 3, m))                                                # cheapest line up to here that does not end with this kind
    free[1:] = np.inf
    for j in range(1, n):
        a, b = days[:j], days[j]
        length = (b - a).astype(float)
        # sideways
        total = free[:j, 0] + calm[b + 1] - calm[a + 1] + (calm_fee + 2.0 * np.maximum(0, short - length) * (a > 0))[:, None]
        k = total.argmin(axis=0)
        cost[j, 0], back[j, 0] = total[k, np.arange(m)], np.stack([k, np.arange(m), np.zeros(m, int)], axis=1)
        # moves: squared distance of the days a+1 .. b from the straight line from u to v
        yy, y1, ty = (v[b + 1] - v[a + 1] for v in sums)
        ty = ty - a * y1
        s1, s2 = length * (length + 1) / 2, length * (length + 1) * (2 * length + 1) / 6
        slope = rise[None] / length[:, None, None]
        u = grid[None, :, None]
        off = (yy[:, None, None] - 2 * u * y1[:, None, None] - 2 * slope * ty[:, None, None] + length[:, None, None] * u * u
               + 2 * u * slope * s1[:, None, None] + slope * slope * s2[:, None, None])
        size = np.abs(rise)[None]
        off = weight * np.maximum(0, off - ease * length[:, None, None]) + fee + soft * np.maximum(0, sure - size)
        off = np.where((size < small) | (size < sure) & (size < pace * length[:, None, None]), np.inf, off)
        for kind, sign in ((1, 1), (2, -1)):
            total = np.where(rise[None] * sign > 0, free[:j, kind][:, :, None] + off, np.inf).reshape(-1, m)
            k = total.argmin(axis=0)
            cost[j, kind], back[j, kind] = total[k, np.arange(m)], np.stack([k // m, k % m, np.zeros(m, int)], axis=1)
        for kind in range(3):
            free[j, kind] = np.min([cost[j, x] for x in range(3) if x != kind], axis=0)
    out = []
    for end in ends:
        j = int(np.abs(days - end).argmin())
        kind, v = np.unravel_index(cost[j].argmin(), (3, m))
        pieces = []
        while j:
            i, u, _ = back[j, kind, v]
            pieces.append((int(days[i]), int(days[j]), (0, 1, -1)[kind], grid[u], grid[v]))
            if i:
                kind = min((x for x in range(3) if x != kind), key=lambda x: cost[i, x, u])
            j, v = i, u
        out.append(pieces[::-1])
    return out


def joined(pieces, share):
    """A calm between two moves in one direction that is short against the shorter of them is a pause, not a phase."""
    out = list(pieces)
    k = 1
    while k < len(out) - 1:
        (a, b, side, u, _), (c, d, calm, _, _), (e, f, other, _, v) = out[k - 1:k + 2]
        if not calm and side and side == other and d - c < share * min(b - a, f - e):
            out[k - 1:k + 2] = [(a, f, side, u, v)]
            k = max(1, k - 1)
        else:
            k += 1
    return out


def reading(price, unit, end, median=3, join=0.8, trip=25, **how):
    """0 / 1 / 2 for the 100 days before end (sideways, rising, falling), made only from what was known then."""
    first = max(0, end - SHOWN)
    y = middle(price[first:end] / np.median(unit[max(0, end - 250):end]), median)
    out = np.zeros(end - first, int)
    for a, b, side, _, _ in without_trips(joined(lines(y, [len(y) - 1], **(SETTING | how))[0], join), trip):
        out[(a + 1 if a else 0):b + 1] = side % 3
    return out


def voted(readings, extend=2):
    """Names of the newest reading's days; readings: the newest first, each one day older. Sideways wins a tie. The last
    few readings also vote for the days after them, as if nothing had changed: a single close does not start a phase."""
    n = len(readings[0])
    count = np.zeros((n, 3))
    for lag, x in enumerate(readings):
        count[np.arange(n - lag), x[lag:]] += 1
        if lag <= extend:
            count[n - lag:, x[-1]] += 1
    return NAMES[count.argmax(axis=1)]


def view(df, votes=7, **how):
    """One name per day of the last 100 closes. Each of the last days votes with its own reading; tomorrow all of these votes but one are the
    same, so that the band hardly changes afterwards."""
    d = df.tail(SHOWN + 250 + votes)
    price, unit = d['Price'].to_numpy(float), ranges(d)
    n = len(price)
    if n < SHOWN + 1 or not np.isfinite(price).all() or not unit[-1] > 0:
        return np.full(min(n, SHOWN), S, object)
    return voted([reading(price, unit, end, **how) for end in range(n, max(n - votes, SHOWN), -1)])
