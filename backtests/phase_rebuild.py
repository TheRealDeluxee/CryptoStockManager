"""Phase band in two steps (a test, not in CaSa): rebuild the course as a clean line of straight strokes, then read the phases from that
line only. Rules: docs/dev/backtesting.md, "stress test with made-up courses".
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase_ramps import EDGE_MOVE, FLAT, FORMING, SHOWN, WINDOW, phases, smoothed  # noqa: E402

MOVE = 4            # a trend moves at least that many ATR
ROOMS = (0.5, 1.0, 1.5, 2.0)    # calm = does not get on by a fifth of the whole move (at most 2 ATR)


def strokes(s, penalty):
    """Days of the corners of the line that rebuilds s (ATR) best; every stroke more costs penalty."""
    n, x = len(s), np.arange(len(s), dtype=float)
    sums = [np.r_[0, np.cumsum(v)] for v in (s, s * s, x * s, x, x * x)]
    best, back = np.zeros(n), np.zeros(n, int)
    for j in range(1, n):
        i = np.arange(max(0, j - 80), j)
        k = j - i
        a, b, c, d, e = (q[j] - q[i] for q in sums)
        slope = (s[j] - s[i]) / k
        base = s[i] - slope * i
        cost = best[i] + b - 2 * base * a - 2 * slope * c + k * base * base + 2 * base * slope * d + slope * slope * e + penalty
        m = int(np.argmin(cost))
        best[j], back[j] = cost[m], i[m]
    out = [n - 1]
    while out[-1]:
        out.append(back[out[-1]])
    return out[::-1]


def without_towers(line, corners, days, height=5.0, near=1.5):
    """The line without what goes up (down) and comes straight back within that many days: no phase (the user).
    Only between two calm stretches: the point of a real turn stays."""
    line, kept, a = line.copy(), set(corners), 0
    while a < len(line) - 2:
        part = line[a:a + days + 1]
        back = np.flatnonzero(np.abs(part - part[0]) <= near)
        b = int(back[-1])
        before, after = line[max(0, a - 6)] - line[a], line[min(len(line) - 1, a + b + 6)] - line[a + b]
        if b > 2 and max(abs(before), abs(after)) <= near and np.abs(part[:b + 1] - part[0]).max() >= height:
            line[a:a + b + 1] = np.linspace(part[0], part[b], b + 1)
            kept = {c for c in kept if not a < c < a + b} | {a, a + b}
            a += b
        else:
            a += 1
    return line, sorted(kept)


def calm_until(line, side, room=2.0):
    """For every day the last day up to which the line has not moved on by more than room ATR in that direction."""
    up = line * side
    gone = np.triu(up[None, :] - up[:, None] > room)
    return np.where(gone.any(axis=1), gone.argmax(axis=1), len(line) - 1)


def calms_in(until, a, b, least=8):
    """[(first, last day)] of the calm stretches of a trend from a to b, the longest first."""
    starts = np.arange(a, b)
    if b - a < least:
        return []
    long = np.minimum(until[a:b], b) - starts
    k = int(np.argmax(long))
    if long[k] < least:
        return []
    first, last = a + k, a + k + int(long[k])
    return [(first, last)] + calms_in(until, a, first) + calms_in(until, last, b)


def misses(line, corners, least_move=MOVE):
    """{(corner, corner): (distances to the level, distances to the trend line or None, side, largest way back, longest pause, calms)}
    calms: (days, days of the shorter leap beside it) of every calm between two moves that would be a trend of their own"""
    out, m = {}, len(corners)
    until = {(side, room): calm_until(line, side, room) for side in (1, -1) for room in ROOMS}
    for p in range(m - 1):
        for q in range(p + 1, m):
            a, b = corners[p], corners[q]
            part = line[a:b + 1]
            move, trend = part[-1] - part[0], None
            side, way_back, pause, calms, at_edge = (1 if move > 0 else -1), 0.0, 0, [], 0
            if abs(move) >= least_move:
                up = part * side
                high = np.maximum.accumulate(up)
                way_back = max((high - up).max(), up[0] - up.min())
                gaps = sorted((x - a, y - a) for x, y in calms_in(until[side, max([r for r in ROOMS if r <= abs(move) / 5], default=ROOMS[0])], a, b))
                pause = max([y - x for x, y in gaps], default=0)
                at_edge = sum(y - x for x, y in gaps if x <= 2 or y >= b - a - 2)
                for g, (start, end) in enumerate(gaps):
                    left = gaps[g - 1][1] if g else 0
                    right = gaps[g + 1][0] if g + 1 < len(gaps) else len(up) - 1
                    if up[start] - up[left] >= least_move and right > end and up[right] - up[end] >= least_move:
                        calms.append((end - start, min(start - left, right - end)))
                trend = np.abs(part - np.linspace(part[0], part[-1], len(part)))
            out[p, q] = np.abs(part - part.mean()), trend, side, way_back, pause, calms, at_edge
    return out


def read(line, corners, found, penalty=20, free=2.0, small=0.1, back=4.0, rest=20, strict=2, least=FLAT, share=None, beside=None, even=1.0, edge=None, slack=0.0, relative=None, near=None, off=10):
    """[(first day, last day, side)]: a miss within free ATR counts little (small), a way back of up to back ATR and a pause of up to rest days
    belong to a trend; every day more costs strict.
    share: dynamic days instead of rest: a pause belongs to a trend while it is at most that share of the days the trend moves.
    beside: a calm between two moves of MOVE ATR is a phase when it lasts longer than that share of the shorter one.
    even: weight of the distance to a straight line; 0 = a trend may be uneven.
    relative: moves above that many ATR are measured in proportion: a trend twice as large may be twice as uneven.
    near: sideways begins and ends within that many ATR of its own level (every ATR more costs off, squared): what falls from a
    level into sideways must have been on that level, otherwise it had to rise first (the user).
    slack: a large trend may leave the straight line by that share of its move. edge: as share, for a calm at the start or end of a trend."""
    m = len(corners)
    best = np.full((m, 3), np.inf)          # cheapest reading up to this corner, the last piece falling, sideways, rising
    best[0] = 0
    came = {}
    for q in range(1, m):
        for p in range(q):
            level, trend, side, way_back, pause, calms, at_edge = found[p, q]
            days = corners[q] - corners[p]
            options = []
            allowed = rest if share is None else share * days
            if days >= least or p == 0 or q == m - 1:
                step = 0
                if near is not None:
                    step = sum(off * max(0, end - near) ** 2 for end, inside in ((level[0], p > 0), (level[-1], q < m - 1)) if inside)
                options.append((0, step + small * (level ** 2).sum() + (np.maximum(0, level - free) ** 2).sum()))
            if trend is not None:
                if relative is not None:
                    trend = trend * min(1, relative / abs(line[corners[q]] - line[corners[p]]))
                options.append((side, even * (small * (trend ** 2).sum() + (np.maximum(0, trend - max(free, slack * abs(line[corners[q]] - line[corners[p]]))) ** 2).sum())
                                + 5 * max(0, way_back - back) ** 2 + strict * max(0, pause - allowed)
                                + (0 if edge is None else strict * max(0, at_edge - edge * days))
                                + (0 if beside is None else 2 * strict * sum(max(0, calm - beside * leap) for calm, leap in calms))))
            for kind, cost in options:
                before = best[p].copy()
                if p:
                    before[kind + 1] = np.inf       # two pieces of the same kind are one
                k = int(np.argmin(before))
                if before[k] + cost + penalty < best[q, kind + 1]:
                    best[q, kind + 1] = before[k] + cost + penalty
                    came[q, kind] = p, k - 1
    q, kind, out = m - 1, int(np.argmin(best[m - 1])) - 1, []
    while q:
        p, before = came[q, kind]
        out.append((corners[p], corners[q], kind))
        q, kind = p, before
    return out[::-1]


def pauses_joined(pieces, share):
    """A calm between two moves of the same direction is only a pause when it is shorter than share of the shorter move beside it."""
    pieces = list(pieces)
    while True:
        short = [(b - a, k) for k, (a, b, side) in enumerate(pieces) if not side and 0 < k < len(pieces) - 1 and pieces[k - 1][2] == pieces[k + 1][2]
                 and b - a < share * min(pieces[k - 1][1] - pieces[k - 1][0], pieces[k + 1][1] - pieces[k + 1][0])]
        if not short:
            return pieces
        k = min(short)[1]
        pieces[k - 1:k + 2] = [(pieces[k - 1][0], pieces[k + 1][1], pieces[k - 1][2])]


def implausible(line, pieces, share=0.65):
    """Numbers of the trends between two sideways pieces whose levels do not differ by share of the move between them: sideways, falling,
    sideways needs a second level clearly below the first one (the user)."""
    out = []
    for k in range(1, len(pieces) - 1):
        a, b, side = pieces[k]
        if side and not pieces[k - 1][2] and not pieces[k + 1][2]:
            before, after = (np.median(line[x:y + 1]) for x, y, _ in (pieces[k - 1], pieces[k + 1]))
            if side * (after - before) < share * abs(line[b] - line[a]):
                out.append(k)
    return out


def plausible(line, pieces, share=0.65, move=3.0, least=8, pace=0.1, same=0.25):
    """The missing way there (or back) is put in where it moved at least move ATR. Without one all three pieces are sideways if the
    levels are nearly the same (share same of the move), otherwise they stay."""
    pieces, left = list(pieces), set()
    while True:
        wrong = [k for k in implausible(line, pieces, share) if pieces[k] not in left]
        if not wrong:
            return pieces
        k = wrong[0]
        a, b, side = pieces[k]
        first, last = pieces[k - 1][0], pieces[k + 1][1]
        up, down = -side * line[first:a + 1], side * line[b:last + 1]
        m = first + int(np.flatnonzero(up <= up.min() + 0.5)[-1])   # where the way to the start of the trend began
        n = b + int(np.flatnonzero(down <= down.min() + 0.5)[0])    # where the way back ended
        there, back = up[-1] - up.min(), down[0] - down.min()
        there, back = (0 if drifts(x, d, pace) else x for x, d in ((there, a - m), (back, n - b)))
        if max(there, back) < move:
            if implausible(line, pieces[k - 1:k + 2], same):
                pieces[k - 1:k + 2] = [(first, last, 0)]
            else:
                left.add(pieces[k])
        elif there >= back:
            pieces[k - 1:k + 1] = ([(first, m, 0)] if m - first >= least else []) + [(m if m - first >= least else first, a, -side), (a, b, side)]
        else:
            pieces[k:k + 2] = [(a, b, side), (b, n if last - n >= least else last, -side)] + ([(n, last, 0)] if last - n >= least else [])


def drifts(move, days, pace, large=8.0):
    """A move without speed: fewer than large ATR at less than pace ATR a day."""
    return move < large and move < pace * days


def without_drifts(line, pieces, size=4.0, pace=0.1):
    """A trend of fewer than size ATR, or a slow drift, is sideways (the user)."""
    out = []
    for a, b, side in pieces:
        move = abs(line[b] - line[a])
        if side and (move < size or drifts(move, b - a, pace)):
            side = 0
        if out and not side and not out[-1][2]:
            out[-1] = (out[-1][0], b, 0)
        else:
            out.append((a, b, side))
    return out


def to_turns(price, pieces, days=8):
    """The borders between a trend and a sideways piece moved to the high or low of the prices (up to that many days outside)."""
    ends = [a for a, _, _ in pieces] + [pieces[-1][1]]
    for k in range(1, len(pieces) - 1):
        a, b, side = pieces[k]
        if side and not pieces[k - 1][2] and not pieces[k + 1][2]:
            half, x, y = (a + b) // 2, max(ends[k - 1] + 1, a - days), min(ends[k + 2] - 1, b + days)
            ends[k] = x + int(np.argmin(side * price[x:half + 1]))
            ends[k + 1] = half + 1 + int(np.argmax(side * price[half + 1:y + 1]))
    return [(a, b, side) for a, b, (_, _, side) in zip(ends, ends[1:], pieces)]


def rebuilt(df, smooth='median', stroke=8):
    unit = phases.atr(df.tail(350)).rolling(250, min_periods=20).median().iloc[-1]
    s = smoothed(df['Price'].tail(WINDOW) / unit, smooth)
    corners = strokes(s, stroke)
    return np.interp(np.arange(len(s)), corners, s[corners]), corners


def labels(line, pieces, keep=False, least=FLAT, pace=0.0):
    first, out = len(line) - SHOWN, np.empty(len(line), dtype=object)
    for a, b, side in pieces:
        if a < first < b and side and side * line[b] - (side * line[first:b + 1]).min() < EDGE_MOVE:
            side = 0
        if a < first < b and side and drifts(abs(line[b] - line[first]), b - first, pace):
            side = 0        # only the shown part counts
        out[a + 1 if a else 0:b + 1] = phases.NAMES[side]
    a, b, side = pieces[-1]
    if not side and len(pieces) > 1 and b - a < least:
        out[a + 1:] = 'forming' if b - a >= FORMING else out[a] if keep else 'unclear'
    return out[first:]


def band3(df, smooth='median', stroke=8, keep=False, least=FLAT, tower=0, **reading):
    line, corners = rebuilt(df, smooth, stroke)
    if tower:
        line, corners = without_towers(line, corners, tower)
    return labels(line, read(line, corners, misses(line, corners), least=least, **reading), keep, least)


SETTING = dict(penalty=15, free=1.0, small=0.2, back=6.0, strict=2, least=10, share=0.3, edge=0.3, beside=1.6, slack=0.1)
VIEWS = tuple((smooth, stroke, penalty) for smooth in ('median5+low8', 'median7+low10', 'low15') for stroke in (10, 20, 30) for penalty in (15,))


def view(df, views=VIEWS, tower=20, keep=False, join=0.8, move=MOVE, levels=0.55, size=4.0, pace=0.1, **change):
    """The course rebuilt finer and coarser; shown is the reading the others agree with most."""
    how = {**SETTING, **change}
    told, lines = [], {}
    unit = phases.atr(df.tail(350)).rolling(250, min_periods=20).median().iloc[-1]
    price = (df['Price'].tail(WINDOW) / unit).rolling(3, center=True, min_periods=1).median().to_numpy()    # one candle counts for nothing
    for smooth, stroke, penalty in views:
        if (smooth, stroke) not in lines:
            line, corners = rebuilt(df, smooth, stroke)
            line, corners = without_towers(line, corners, tower)
            lines[smooth, stroke] = line, corners, misses(line, corners, move)
        line, corners, found = lines[smooth, stroke]
        pieces = pauses_joined(read(line, corners, found, **{**how, 'penalty': penalty}), join)
        pieces = without_drifts(line, pieces, size, pace)
        if levels:
            found_levels = to_turns(price, pieces)
            if implausible(price, found_levels, levels):
                pieces = plausible(price, found_levels, levels)
        told.append(labels(line, pieces, keep, how['least'], pace))
    told = np.array(told)
    agree = [(told == t).mean() for t in told]
    return told[int(np.argmax(agree))]
