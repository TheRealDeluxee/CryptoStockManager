"""Phase band: all methods on the same courses and prices. Display only, no returns. Rules: docs/dev/backtesting.md ("Phase band").

    python backtests/phase_compare.py dev                  development courses
    python backtests/phase_compare.py final shapes|wild|curved|calm      the reserved test (once, at the end)

The second model's phase_new.py is not in the repository: it is read from _archiv/phasen_aufgabe/antwort_chatgpt/ when it is there.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OTHER = os.path.join(os.path.dirname(HERE), '_archiv', 'phasen_aufgabe', 'antwort_chatgpt')
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path.append(OTHER)
import phase_free  # noqa: E402
import phase_ramps  # noqa: E402
import phase_rebuild  # noqa: E402
import phase_stress as stress  # noqa: E402

S, R, F = 'sideways', 'rising', 'falling'
METHODS = {'today': phase_ramps.today, 'ours 6': lambda d: phase_rebuild.view(d, size=6.0), 'free': phase_free.view}
CALM = METHODS | {'ours 6': lambda d: phase_rebuild.view(d, keep=True, size=6.0)}
try:
    import phase_new
    METHODS['second'] = CALM['second'] = phase_new.view
except ImportError:
    pass


def phases_of(count, rng, low=7, high=18):
    """[(name, days, move)] of a random course of that many phases that the user's rules allow."""
    while True:
        kinds = []
        for _ in range(count):
            kinds.append(rng.choice([k for k in (S, R, F) if not kinds or k != kinds[-1]]))
        share = rng.uniform(0.2, 1, count)
        days = np.round(share / share.sum() * stress.SHOWN).astype(int)
        days[-1] += stress.SHOWN - days.sum()
        if any(d < (12 if k == S else 5) for k, d in zip(kinds, days)) or days[0] < 11:
            continue
        moves = [0 if k == S else rng.uniform(low, high) * (1 if k == R else -1) for k in kinds]
        fine = True
        for i in range(count - 1):
            if moves[i] * moves[i + 1] < 0 and days[i] + days[i + 1] < 30 and abs(moves[i] + moves[i + 1]) < 5:
                fine = False                                                   # short there and back is no phase
            if 0 < i and kinds[i] == S and moves[i - 1] * moves[i + 1] > 0 and days[i] < min(days[i - 1], days[i + 1]):
                fine = False                                                   # a short pause belongs to the trend
        if fine:
            return [(k, int(d), m) for k, d, m in zip(kinds, days, moves)]


def wild(count, rng):
    return [(k, stress.wave(d, rng.uniform(1, 3.5), rng) if k == S else np.linspace(0, m, d + 1)[1:]) for k, d, m in phases_of(count, rng)]


def curved(count, rng):
    """The second generator: moves that start slowly, end slowly or run faster and faster; round waves that drift a little."""
    out = []
    for k, d, m in phases_of(count, rng):
        t = np.arange(1, d + 1) / d
        if k == S:
            x = np.sin(2 * np.pi * (t * d / rng.uniform(12, 30))) * rng.uniform(0.5, 1.6) + np.sin(2 * np.pi * t * d / rng.uniform(5, 9)) * 0.4
            out.append((k, x + t * rng.uniform(-1.5, 1.5)))
        else:
            bend = rng.integers(3)
            out.append((k, m * (t ** 1.5 if bend == 0 else 1 - (1 - t) ** 1.5 if bend == 1 else (1 - np.cos(np.pi * t)) / 2)))
    return out


_shape, _number = stress.shape, stress.number
def small(count, rng):
    """Development only: moves of the size that real charts show most (4.5 to 10 ATR), calmer ranges."""
    return [(k, stress.wave(d, rng.uniform(1, 2.5), rng) if k == S else np.linspace(0, m, d + 1)[1:]) for k, d, m in phases_of(count, rng, 4.5, 10)]


MADE = {'wild': wild, 'curved': curved, 'small': small}                       # a course is named "wild 4": the generator and the number of phases


def shape(name, rng):
    kind, _, count = name.partition(' ')
    return MADE[kind](int(count), rng) if kind in MADE else _shape(name, rng)


def number(name):
    kind, _, count = name.partition(' ') if isinstance(name, str) else ('', '', '')
    return 1000 * (1 + list(MADE).index(kind)) + int(count) if kind in MADE else _number(name)


stress.shape, stress.number = shape, number


def cuts(labels):
    """[(name, first day, day after the last)], without remains of fewer than 4 days (10 at the left edge)."""
    k = [0] + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]] + [len(labels)]
    out = []
    for a, b in zip(k, k[1:]):
        if b - a >= (4 if a else 10) and labels[a] in (S, R, F):
            if out and out[-1][0] == labels[a]:
                out[-1] = (labels[a], out[-1][1], b)
            else:
                out.append((labels[a], a, b))
    return out


def judged(got, true):
    """right order, share of days, newest day, days the trends start late, days they end late (minus = early)."""
    got = np.where(got == 'forming', S, got)
    g, t = cuts(got), cuts(true)
    right = [x[0] for x in g] == [x[0] for x in t]
    start = end = np.nan
    if right:
        pairs = [(x, y) for x, y in zip(g, t) if y[0] != S]
        start = [x[1] - y[1] for x, y in pairs if y[1]]
        end = [x[2] - y[2] for x, y in pairs if y[2] < stress.SHOWN]
    return right, (got == true).mean(), got[-1] == true[-1], start, end


def one(job):
    name, noise, seed, level = job
    df, label, _ = stress.course(name, noise, seed, stress.STRENGTHS[noise][level])
    true = label[-stress.SHOWN:]
    return [(name.split()[0] if name.split()[0] in MADE else name, len(cuts(true)), noise, level + 1, seed, v, *judged(np.asarray(f(df)), true)) for v, f in METHODS.items()]


def jobs_of(kind, seeds, levels=(0, 1)):
    if kind == 'shapes':
        return [(n, z, s, x) for s in seeds for n in stress.SHAPES for z in stress.NOISES for x in (levels if z != 'clean' else (0,))]
    count = (4, 5, 6, 7, 4, 5, 1, 2, 3)
    return [(f'{kind} {count[s % 9]}', z, s, x) for s in seeds for z in stress.NOISES for x in (levels if z != 'clean' else (0,))]


def table(rows):
    d = pd.DataFrame([r for x in rows for r in x], columns=['shape', 'phases', 'noise', 'level', 'seed', 'v', 'right', 'days', 'newest', 'start', 'end'])
    show = lambda x: print(x.mul(100).round(1).to_string(), '\n')
    main = d[d.level < 3]
    show(main.groupby('v', sort=False)[['right', 'days', 'newest']].mean())
    show(main.groupby(['v', 'phases'], sort=False).right.mean().unstack().sort_index(axis=1))
    show(main.groupby(['v', 'noise'], sort=False).right.mean().unstack())
    for name in ('start', 'end'):
        x = main.dropna(subset=[name]).explode(name).dropna(subset=[name])
        x[name] = x[name].astype(float)
        g = x.groupby('v', sort=False)[name]
        print(name, 'of the trends, days late:', pd.DataFrame({'mean': g.mean(), 'typical miss': g.apply(lambda v: v.abs().mean()), '9 of 10 within': g.apply(lambda v: v.abs().quantile(0.9))}).round(1).to_string(), sep='\n')
    return d


def walk(job):
    """Calmness on real prices: 61 days, each compared with the day before."""
    group, name, df, start = job
    rows, last = [], {}
    for t in range(start, start + 61):
        d = df.iloc[max(0, t - 499):t + 1]
        for v, f in CALM.items():
            now = np.asarray(f(d))
            newest = 'unclear' if now[-1] == 'forming' else now[-1]
            if v in last:
                share = (last[v][0][1:] != now[:-1]).mean()
                rows.append((group, name, v, share, share > 0.2, newest != last[v][1], 1 + (now[1:] != now[:-1]).sum(), newest))
            last[v] = now, newest
    return rows


def real(first):
    from phase_crypto import load
    from phase_turn import jobs
    rng = np.random.default_rng(1 + first)
    return [('stocks', n, d, s[1]) for n, d, s in list(jobs('neutral'))[first::3]] + [
        ('coins', n, d, int(rng.integers(max(365, len(d) - 600), len(d) - 61))) for n, d in list(load().items())[first::2]]


def calmness(work, pool):
    d = pd.DataFrame([r for x in pool.map(walk, work) for r in x], columns=['g', 'name', 'v', 'a', 'b', 'c', 'n', 'newest'])
    print(d.groupby(['g', 'v'], sort=False)[['a', 'b', 'c', 'n']].mean().mul([100, 100, 60, 1]).round(2).to_string())
    print(d.groupby(['g', 'v'], sort=False).newest.value_counts(normalize=True).unstack().mul(100).round(0).to_string())
    return d


if __name__ == '__main__':
    what, final = sys.argv[-1], sys.argv[1] == 'final'
    seeds = {'shapes': range(5000, 5004) if final else range(0, 1), 'wild': range(20000, 20150) if final else range(10000, 10036),
             'curved': range(30000, 30100)}
    with ProcessPoolExecutor(12) as pool:
        for kind in ([what] if what != 'dev' else ['wild', 'shapes', 'calm']):
            print('\n===', kind)
            if kind == 'calm':
                calmness(real(1 if final else 0), pool)
            else:
                table(pool.map(one, jobs_of(kind, seeds[kind]), chunksize=4))
