"""Stress test of the phase band with made-up courses (a test, not in CaSa). The clean shape is made first, so the right phases are
known; then a disturbance is laid over it. Rules written down before running: docs/dev/backtesting.md, "stress test with made-up courses".

    python backtests/phase_stress.py            choice of a variant, seeds 0-1
    python backtests/phase_stress.py confirm    today's band, round 2 and CHOSEN on the new seeds 1000-1015
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase_ramps import band2, phases, today  # noqa: E402
import phase_rebuild  # noqa: E402
from phase_rebuild import band3  # noqa: E402

HISTORY, SHOWN = 250, 100
S, R, F = 'sideways', 'rising', 'falling'
SHAPES = ('rectangle', 'rectangle, breakout', 'triangle', 'rising triangle', 'falling triangle', 'wedge', 'channel', 'V', 'waves', 'stairs',
          'steep jump', 'trend with a pause', 'quick stairs', 'quick up and down')
# Real courses (stocks and coins drawn at random) redrawn by eye: [(label, last day, height in ATR at the corners (day, height))]
LIKE_REAL = {
    'real 1: crash, half way back': [(S, [(0, 0), (18, 2.2), (50, 0)]), (F, [(61, -10.5)]), (R, [(77, -2.5)])],
    'real 2: up in two steps': [(S, [(0, 0), (9, 0.5), (16, -2.5), (32, -3)]), (R, [(44, 3), (58, 9.5)]), (S, [(66, 7), (76, 10), (82, 8)]), (R, [(94, 19)])],
    'real 3: slide, then flat': [(F, [(0, 0), (6, -5.5), (10, -6), (20, -11), (35, -14)]), (S, [(42, -10.5), (52, -11), (65, -9.5), (78, -11.5), (87, -10.5), (99, -12.5)])],
    'real 4: down by jumps': [(F, [(0, 3), (9, 1), (11, -1.5), (25, 0), (29, -2), (58, -2.5), (59, -5.5), (82, -5), (91, -7.5)])],
    'real 5: up by jumps': [(R, [(0, 0), (15, 2.5), (31, 2.5), (32, 7), (60, 7.5), (71, 9), (78, 14), (87, 10.5), (99, 15.5)])],
    'real 6: fall, then wide range': [(F, [(0, 1), (12, -7)]), (S, [(20, -8), (30, -5), (48, -5), (58, -7), (67, -5), (80, -8.5), (91, -6)])],
    'real 7: range, up, range, up': [(S, [(0, 0), (10, 2), (24, -1), (31, 0.5), (40, -2.5), (48, -0.5)]), (R, [(58, 6.5)]), (S, [(69, 7.5), (76, 6.5), (83, 7)]), (R, [(91, 13), (99, 15)])],
    'real 8: quiet, one leap, restless': [(S, [(0, 0), (10, 2), (18, 0.8), (26, 1.7), (54, -1)]), (R, [(57, 7), (59, 8)]), (S, [(67, 5.5), (74, 6.5), (82, 4.5), (90, 9), (99, 8.5)])],
    'real 9: base, up, pause, top, down': [(S, [(0, 0), (12, 1.5), (28, 0.5)]), (R, [(40, 8.5)]), (S, [(52, 7.5), (56, 10), (65, 7.5)]), (R, [(77, 17)]), (F, [(97, 10)])],
}
SHAPES += tuple(LIKE_REAL)
NOISES = ('clean', 'hectic', 'slow', 'mixed', 'candles', 'false breakouts', 'turbulent', 'all', 'like real')
# The strengths: what comes back at once can be tripled; a persistent disturbance of double size already makes swings as large as a phase
STRENGTHS = {name: (1, 2, 3) if name in ('hectic', 'candles', 'false breakouts') else (1, 1.5, 2) for name in NOISES}
VARIANTS = {'today': None, 'round 2': {}}
VARIANTS['rebuilt'] = dict(views=phase_rebuild.VIEWS)      # the chosen one
CHOSEN = 'rebuilt'
START = dict(smooth='median5+low8', stroke=20, tower=20, penalty=30, free=2.0, small=0.1, back=4.5, strict=4, least=8, share=0.4, edge=0.3, beside=1.3, slack=0.2)


def wave(days, height, rng):
    """A zigzag between 0 and 1 times height (number or one per day), begins and ends in the middle."""
    half = days / max(3, round(days / rng.uniform(7, 14)))
    t = np.arange(1, days + 1) / half + 0.5
    return (1 - np.abs(t % 2 - 1) - 0.5) * height


def shape(name, rng):
    """[(label, clean course of the piece in ATR, starting from 0)], together SHOWN days."""
    up = int(rng.choice((1, -1)))
    trend = R if up > 0 else F
    back = F if up > 0 else R

    def ramp(days, low=8, high=14):
        return np.linspace(0, rng.uniform(low, high), days + 1)[1:]

    def days(low, high):
        return int(rng.integers(low, high + 1))

    if name in LIKE_REAL:
        high, stretch, last, out = up * rng.uniform(0.85, 1.2), SHOWN / LIKE_REAL[name][-1][1][-1][0], 0, []
        for label, corners in LIKE_REAL[name]:
            if not out:
                start, corners = corners[0][1], corners[1:]
                at = (0, start)
            x, y = zip(at, *corners)
            x = [int(round(v * stretch)) for v in x]
            piece = (np.interp(np.arange(last + 1, x[-1] + 1), x, y) - at[1]) * high
            out.append((label if up > 0 or label == S else F if label == R else R, piece))
            at, last = corners[-1], x[-1]
        return out
    if name == 'rectangle':
        out = [(S, wave(SHOWN, rng.uniform(2, 4), rng))]
    elif name == 'rectangle, breakout':
        n = days(45, 80)
        out = [(S, wave(n, rng.uniform(2, 4), rng)), (trend, up * ramp(SHOWN - n))]
    elif name in ('triangle', 'rising triangle', 'falling triangle'):
        n = days(45, 75)
        height = np.linspace(rng.uniform(3.5, 4.5), 0.7, n)
        course = wave(n, height, rng)
        if name != 'triangle':              # one line flat: the middle moves towards it
            up, trend = (1, R) if name == 'rising triangle' else (-1, F)
            course = course + up * (height[0] - height) / 2
        out = [(S, course), (trend, up * ramp(SHOWN - n))]
    elif name == 'wedge':                   # both lines climb and come together, then the way back
        n = days(55, 75)
        out = [(trend, up * ramp(n, 9, 14) + wave(n, np.linspace(3.5, 1, n), rng)), (back, -up * ramp(SHOWN - n))]
    elif name == 'channel':
        out = [(trend, up * ramp(SHOWN, 12, 22) + wave(SHOWN, rng.uniform(1.5, 3), rng))]
    elif name == 'V':
        n = days(35, 65)
        out = [(trend, up * ramp(n, 8, 16)), (back, -up * ramp(SHOWN - n, 8, 16))]
    elif name == 'waves':
        cuts = np.diff([0, *sorted(rng.choice(np.arange(-5, 6), 2)) + np.array([33, 67]), SHOWN])
        out = [((trend, back)[k % 2], up * (-1) ** k * ramp(int(n), 8, 13)) for k, n in enumerate(cuts)]
    elif name == 'stairs':
        a, b, c = days(10, 20), days(28, 35), days(10, 20)
        out = [(trend, up * ramp(a, 8, 11)), (S, wave(b, 1.5, rng)), (trend, up * ramp(c, 8, 11)), (S, wave(SHOWN - a - b - c, 1.5, rng))]
    elif name == 'quick stairs':            # short leaps, short calms: the calm is longer than the way there
        out, left = [], SHOWN
        while left > 34:
            a, b = days(5, 9), days(13, 20)
            out += [(trend, up * ramp(a, 8, 10)), (S, wave(b, 1.2, rng))]
            left -= a + b
        out[-1] = (S, wave(left + b, 1.2, rng))
    elif name == 'quick up and down':       # up and at once back again is no phase (the user)
        a, b, c = days(30, 50), days(5, 9), days(5, 9)
        tower = up * rng.uniform(9, 13)
        out = [(S, wave(a, 2, rng)), (S, np.linspace(0, tower, b + 1)[1:]), (S, np.linspace(0, -tower * rng.uniform(0.85, 1.1), c + 1)[1:]),
               (S, wave(SHOWN - a - b - c, 2, rng))]
    elif name == 'steep jump':
        a, b = days(30, 55), days(5, 9)
        out = [(S, wave(a, 2, rng)), (trend, up * ramp(b, 8, 12)), (S, wave(SHOWN - a - b, 2, rng))]
    else:
        a, b = days(30, 45), days(8, 15)
        out = [(trend, up * ramp(a, 8, 13)), (trend, -up * np.linspace(0, 1.5, b)), (trend, up * ramp(SHOWN - a - b, 8, 13))]
    return out


LENGTHS = (3, 5, 8, 12, 18, 25, 40)


def lasting(kind, days, rng):
    """A calm of that many days between two leaps, a move of that many days that stays, or a way there and back of that many days."""
    up = int(rng.choice((1, -1)))
    trend = R if up > 0 else F
    leap = up * np.linspace(0, rng.uniform(8, 11), 7)[1:]
    if kind == 'calm':
        out = [(trend, leap), (S, wave(days, 1.2, rng) if days > 5 else np.zeros(days)), (trend, leap)]
    elif kind == 'move':
        out = [(trend, up * np.linspace(0, rng.uniform(8, 11), days + 1)[1:])]
    else:
        there = (days + 1) // 2
        top = up * rng.uniform(8, 11)
        out = [(trend, np.linspace(0, top, there + 1)[1:]), (F if up > 0 else R, np.linspace(0, -top, days - there + 1)[1:])]
    rest = SHOWN - sum(len(c) for _, c in out)
    return [(S, wave(rest - rest // 2, 2, rng)), *out, (S, wave(rest // 2, 2, rng))]


def disturbance(name, n, rng):
    """The disturbance of n days in ATR."""
    def filtered(kind, size):
        noise = sosfiltfilt(butter(2, 2 / 10, kind, output='sos'), rng.normal(0, 1, n + 100))[50:-50]
        return noise / noise.std() * size

    out = np.zeros(n)
    if name in ('hectic', 'all'):
        out += filtered('high', 0.5)
    if name in ('slow', 'all'):
        out += filtered('low', 0.8)
    if name == 'mixed':
        for k, step in enumerate(rng.normal(0, 0.7, n)):
            out[k] = 0.85 * out[k - 1] * (k > 0) + step
    if name in ('candles', 'all'):
        for k in rng.choice(np.arange(3, n - 1), n // 25, replace=False):
            out[k] += rng.choice((1, -1)) * rng.uniform(3, 5)
    if name in ('false breakouts', 'all'):
        for k in rng.choice(np.arange(3, n - 10), n // 50, replace=False):
            out[k:k + int(rng.integers(3, 6))] += rng.choice((1, -1)) * rng.uniform(2.5, 4)
    if name == 'turbulent':
        step = rng.standard_t(3, n) / 3 ** 0.5 * 0.6 * (1 + (np.sin(np.arange(n) / rng.uniform(8, 16) + rng.uniform(0, 6)) > 0.3))
        for k in range(n):
            out[k] = 0.8 * out[k - 1] * (k > 0) + step[k]
    if name == 'like real':                 # no rhythm from day to day, fat tails, a shock keeps the days after it restless
        size = 1.0
        for k in range(n):
            step = 1.24 * size * rng.standard_t(4) / 2 ** 0.5
            size = 0.9 * size + 0.1 * (0.55 + 0.75 * abs(step) / 1.24)
            out[k] = 0.85 * out[k - 1] * (k > 0) + step
    return out


def number(name):
    return 100 + ('calm', 'move', 'back').index(name[0]) * 10 + LENGTHS.index(name[1]) if isinstance(name, tuple) else SHAPES.index(name)


def course(name, noise, seed, strength=1):
    """(prices, true labels, clean closes) of HISTORY + SHOWN days."""
    rng = np.random.default_rng([seed, number(name)])
    parts, k = [], 0
    while sum(len(c) for _, c in parts) < HISTORY:
        n, side = int(rng.integers(30, 60)), int(rng.choice((1, -1)))
        parts.append((S, wave(n, 2.5, rng)) if k % 2 == 0 else ((R if side > 0 else F), side * np.linspace(0, rng.uniform(8, 14), n + 1)[1:]))
        k += 1
    shown = lasting(name[0], name[1], rng) if isinstance(name, tuple) else shape(name, rng)
    if shown[0][0] == S and parts[-1][0] == S:          # two flat stretches at one level would be one
        parts.append((R, np.linspace(0, 9, 31)[1:]))
    level, clean, label = 0, [], []
    for piece, c in parts + shown:
        clean.append(level + c)
        label += [piece] * len(c)
        level = clean[-1][-1]
    clean, label = np.concatenate(clean)[-HISTORY - SHOWN:], np.array(label, dtype=object)[-HISTORY - SHOWN:]
    rng = np.random.default_rng([seed, number(name), NOISES.index(noise), 7])
    extra, wick, unit = strength * disturbance(noise, len(clean), rng), np.abs(rng.normal(0, 0.45, (2, len(clean)))), 1.0
    for _ in range(4):                      # the shape in ATR of the finished prices
        close = 500 + clean * unit + extra
        before = np.r_[close[0], close[:-1]]
        df = pd.DataFrame({'Price': close, 'PriceHigh': np.maximum(close, before) + wick[0], 'PriceLow': np.minimum(close, before) - wick[1]})
        unit = phases.atr(df).tail(250).median()
    return df, label, 500 + clean * unit


def visible(df, label):
    """Can the true phases still be seen in the disturbed prices? Closes without single candles (median 5), the true borders known:
    a sideways stretch stays within 6 ATR, a trend moves at least 6 ATR and never goes back by more than 6. Independent of every method."""
    unit = phases.atr(df).tail(250).median()
    y = (df['Price'] / unit).rolling(5, center=True, min_periods=1).median().to_numpy()[-SHOWN:]
    label = label[-SHOWN:]
    cuts = [0] + [k for k in range(1, SHOWN) if label[k] != label[k - 1]] + [SHOWN]
    for a, b in zip(cuts, cuts[1:]):
        part = y[a:b]
        if label[a] == S:
            top, low = (part.max(), part.min()) if b - a < 25 else np.quantile(part, (0.98, 0.02))      # there and back may stick out
            if top - low > 6 and not (b - a > 60 and np.quantile(part, 0.88) - np.quantile(part, 0.12) <= 6):
                return False
        else:
            part = part if label[a] == R else -part
            if b - a >= 10 and (part[-3:].max() - part[:3].min() < 6 or (np.maximum.accumulate(part) - part).max() > 6):
                return False
    return True


def said(df, variant):
    how = VARIANTS[variant]
    out = today(df) if how is None else phase_rebuild.view(df, **how) if 'views' in how else band3(df, **how) if 'stroke' in how else band2(df, **how)
    return np.where(out == 'forming', S, out)


def order(labels):
    """The phases one after the other, grey and remains of fewer than 4 days left out, at the left edge of
    fewer than 10 (the end of what was before)."""
    cuts = [0] + [k for k in range(1, len(labels)) if labels[k] != labels[k - 1]] + [len(labels)]
    known = [labels[a] for a, b in zip(cuts, cuts[1:]) if b - a >= (4 if a else 10) and labels[a] in (S, R, F)]
    return [x for k, x in enumerate(known) if not k or x != known[k - 1]]


def one(job):
    name, noise, seed, variants, walk, level = job
    df, label, _ = course(name, noise, seed, STRENGTHS[noise][level])
    rows = []
    for v in variants:
        out = said(df, v)
        flips = np.nan
        if walk:
            newest = [said(df.iloc[:len(df) - back], v)[-1] for back in range(30, 0, -1)] + [out[-1]]
            flips = sum(a != b for a, b in zip(newest, newest[1:]))
        right = label[-SHOWN:]
        rows.append((name, noise, level + 1, visible(df, label), v, order(out) == order(right), (out == right).mean(), out[-1] == right[-1], flips, (right[-31:][1:] != right[-31:][:-1]).sum()))
    return rows


def read_all(job):
    """[(right order, days right)] of one course for many readings; the line is rebuilt only once per smoothing."""
    name, noise, seed, level, readings = job
    df, label, _ = course(name, noise, seed, STRENGTHS[noise][level])
    lines, out = {}, []
    for how in readings:
        how = dict(how)
        key = how.pop('smooth'), how.pop('stroke'), how.pop('tower')
        if key not in lines:
            line, corners = phase_rebuild.rebuilt(df, *key[:2])
            line, corners = phase_rebuild.without_towers(line, corners, key[2]) if key[2] else (line, corners)
            lines[key] = line, corners, phase_rebuild.misses(line, corners)
        line, corners, found = lines[key]
        told = phase_rebuild.labels(line, phase_rebuild.read(line, corners, found, **how), least=how['least'])
        told = np.where(told == 'forming', S, told)
        out.append((order(told) == order(label[-SHOWN:]), (told == label[-SHOWN:]).mean()))
    return out


GRID = dict(smooth=('median5+low8', 'median5+low12', 'low15', 'median7+low10'), stroke=(10, 20, 30), tower=(20,), penalty=(15, 20, 30, 40), free=(1.5, 2.0, 2.5),
            small=(0.05, 0.1, 0.2), back=(3.5, 4.5, 6.0), strict=(1, 2, 4, 8), least=(8, 10), share=(0.3, 0.4, 0.5), edge=(None, 0.2, 0.3), beside=(1.0, 1.3, 1.6),
            slack=(0.0, 0.1, 0.15, 0.2, 0.25))


def tune(seeds, rounds, start):
    """Random search, then every round new readings near the best ones: strengths 1 and 2, the seeds of the choice only."""
    rng = np.random.default_rng(5)
    jobs = [(name, noise, seed, level) for seed in seeds for name in SHAPES for noise in NOISES for level in range(2 if noise != 'clean' else 1)]
    seen = {}
    with ProcessPoolExecutor(12) as pool:
        for k in range(rounds):
            best = sorted(seen, key=seen.get, reverse=True)[:4]
            new = [dict(zip(GRID, b)) for b in ([tuple(start[g] for g in GRID)] if k == 0 and start else [])]
            while len(new) < 24:
                how = {g: v[rng.integers(len(v))] for g, v in GRID.items()} if k == 0 or not best else dict(zip(GRID, best[rng.integers(len(best))]))
                if k:
                    for g in rng.choice(list(GRID), 2, replace=False):
                        how[g] = GRID[g][rng.integers(len(GRID[g]))]
                if tuple(how.values()) not in seen and how not in new:
                    new.append(how)
            got = np.array(list(pool.map(read_all, [(*j, new) for j in jobs], chunksize=8)), dtype=float).mean(axis=0) * 100
            for how, (right, days) in zip(new, got):
                seen[tuple(how.values())] = round(right, 1), round(days, 1)
            top = max(seen, key=seen.get)
            print(k, seen[top], dict(zip(GRID, top)), flush=True)
    return seen


def run(seeds, variants, walk):
    jobs = [(name, noise, seed, variants, walk, level) for seed in seeds for name in SHAPES for noise in NOISES for level in range(3 if noise != 'clean' else 1)]
    with ProcessPoolExecutor(12) as pool:
        return pd.DataFrame([r for rows in pool.map(one, jobs, chunksize=8) for r in rows],
                            columns=['shape', 'noise', 'level', 'visible', 'variant', 'order', 'days', 'newest', 'flips', 'true flips'])


def length(job):
    kind, days, seed, variants = job
    df, label, _ = course((kind, days), NOISES[1 + seed % (len(NOISES) - 1)], seed)
    return [(kind, days, v, order(said(df, v)) == order(label[-SHOWN:])) for v in variants]


def lengths(seeds, variants):
    """Share of the courses in which the piece of that length is shown as phase(s) of its own, one normal disturbance each."""
    with ProcessPoolExecutor(12) as pool:
        rows = [r for rows in pool.map(length, [(k, d, s, variants) for k in ('calm', 'move', 'back') for d in LENGTHS for s in seeds], chunksize=8) for r in rows]
    return pd.DataFrame(rows, columns=['kind', 'days', 'variant', 'seen']).groupby(['kind', 'variant', 'days'], sort=False)['seen'].mean().unstack().mul(100).round(0).to_string()


def table(rows, by):
    return rows.groupby(['variant', by], sort=False)['order'].mean().unstack().mul(100).round(0).to_string()


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    if sys.argv[1:] == ['confirm']:
        rows = run(range(1000, 1016), ['today', 'round 2', CHOSEN], False)
    elif sys.argv[1:2] == ['tune']:
        tune(range(int(sys.argv[2])), int(sys.argv[3]), START)
        sys.exit()
    else:
        rows = run(range(2), list(VARIANTS), False)
    total = rows[rows.level < 3].groupby('variant', sort=False)[['order', 'days', 'newest', 'flips', 'true flips']].mean().mul([100, 100, 100, 1, 1]).round(1)
    print(total.sort_values('order', ascending=False).to_string(), flush=True)
    best = list(VARIANTS)
    rows = rows[rows.variant.isin(best)]
    print('true phases still visible:', rows[rows.level < 3].visible.mean().round(3))
    print(table(rows[rows.visible & (rows.level < 3)], 'noise'), table(rows[rows.visible], 'level'), sep='\n')
    print(table(rows, 'level'), table(rows[rows.level < 3], 'noise'), table(rows[rows.level < 3], 'shape'), sep='\n')
    print(lengths(range(1000, 1048), list(dict.fromkeys(best))))
