"""Phases of the daily chart: rising, sideways and falling stretches of the last 100 days, for the band above the price (beta,
config.ini [beta] phases = yes) and for the line Situation. Display only, not a signal: it describes what happened, it does not
forecast. The method since 0.1.42b12 ("Phase band, version 6" in docs/dev/backtesting.md; the one before: backtests/phase_old.py):

1. Candidates. A course is a chain of straight strokes plus a disturbance that fades slowly from day to day, all in usual daily
   ranges (ATR). Every possible chain gets a probability; 120 chains are drawn (fixed random numbers, so the same prices always give
   the same answer) and the user's rules are applied: a short calm inside a trend is a pause, up and at once back is no phase.
2. Borders. The borders of each candidate are moved by a few days to where its line fits the closes best.
3. Points. Every candidate gets points for things a person can check: how well the line fits, how many pieces it has, how high the
   trends are, how short its calms are ... (function `traits`). The weights in LONG and SHORT were fitted on made-up courses with
   known phases.
4. Calm. Steps 1 to 3 are done as of today and as of each of the 6 days before, always without the later days. These 7 readings vote
   day by day; shown is the candidate that agrees best with the votes. So one new close rarely turns the band over.

Everything is worked out from the days up to the shown one, never from later ones."""
from collections import Counter
from copy import copy

import numpy as np
import pandas as pd

SHOWN, LOOK, WINDOW, LONGEST = 100, 150, 190, 110   # days shown, judged, worked through; longest single stroke
HISTORY = 350                               # days the usual daily range comes from
NAMES = ('falling', 'sideways', 'rising')
NOISES = ((0.80, 0.60), (0.85, 0.75))       # (share of a disturbance left the next day, usual new part in ATR); the prices choose
LEVELS = np.array((-1.6, -0.8, 0, 0.8, 1.6))    # a corner lies that many ATR beside the median of 5 days
CLIP = 1.6                                  # a single day counts for at most that many ATR
STROKE, FLAT_BONUS = 8.0, 3.0               # price of a stroke; a sideways stroke is cheaper by the bonus
DRIFT, DRIFT_COST = 1.0, 1.5                # a sideways stroke may drift that far for free, the rest is squared
CALM = 10                                   # shortest sideways stroke before the rules are applied, in days
LEAST_MOVE, FULL_MOVE, MOVE_COST = 3.5, 5.0, 0.5    # a trend stroke moves at least LEAST_MOVE; below FULL_MOVE it costs extra
CORNER = 2.0                                # extra price of a corner inside a trend
YOUNG, YOUNG_FLAT, YOUNG_TREND = 15, 10.0, 3.0      # a newest stroke under 15 days costs extra (sideways, trend)
PAUSE = 0.7                                 # a calm shorter than that share of the shorter trend beside it is a pause
TOWER, SAME = 14, 0.4                       # up and back within 14 days each, to nearly the same level, is no phase
EDGE_MOVE = 4.0                             # a trend cut by the left edge must still move that much in the shown part
DRAWS, READINGS = 120, 7                    # chains drawn; readings of the last days that vote
MOST = 8                                    # candidates that are judged
FIRST = 30                                  # the window begins at the highest close of its first days
ORDER = 0.3                                 # bonus for a likely order


def usual_range(df):
    """Median of Wilder's average true range over 250 days."""
    close = df['Price'].astype(float)
    before = close.shift(1)
    span = pd.concat([df['PriceHigh'] - df['PriceLow'], (df['PriceHigh'] - before).abs(), (df['PriceLow'] - before).abs()], axis=1).max(axis=1)
    return span.ewm(alpha=1 / 14, adjust=False).mean().rolling(250, min_periods=20).median().iloc[-1]


def without_candles(y):
    """One close far off and back the next day counts as if it had not happened (a single candle is never a phase)."""
    y = y.copy()
    for t in range(1, len(y) - 1):
        there, back = y[t] - y[t - 1], y[t] - y[t + 1]
        least = min(abs(there), abs(back))
        if there * back > 0 and least > 1.8 and abs(y[t - 1] - y[t + 1]) < 0.6 * least:
            y[t] = (y[t - 1] + y[t + 1]) / 2
    return y


def median_of_five(y):
    """The median of each day and the two days on both sides of it (the first and last close repeated at the ends)."""
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(y, 2, mode='edge'), 5), axis=1)


def log_sum(x, axis):
    top = x.max(axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0)
    with np.errstate(divide='ignore'):
        return np.log(np.exp(x - top).sum(axis=axis)) + np.squeeze(top, axis)


# What a stroke costs extra after the one before (rows: before, columns: next; falling, sideways, rising)
AFTER = np.array([[-CORNER, 0, 0], [0, -np.inf, 0], [0, 0, -CORNER]])


class Chains:
    """All chains of strokes under one kind of disturbance, summed up day by day (forward pass)."""

    def __init__(self, y, middle, stays, new):
        n, fade = len(y), 1 - stays
        mean = y.mean()
        self.closes = y - mean
        self.level = (middle - mean)[:, None] + LEVELS
        steps = np.r_[0, np.clip(np.diff(y), -CLIP, CLIP)]
        seen = steps + fade * (np.r_[y[0], y[:-1]] - mean)
        days = np.arange(n, dtype=float)
        self.fade, self.sums = fade, tuple(np.r_[0, np.cumsum(v)] for v in (seen, seen * seen, seen * days))
        self.new, self.cache, self.first_own = new, {}, n
        self.scores = [None] * n                    # day: (first possible start, scores[kind, start, level there, level here])
        self.before = np.full((n, 3, len(LEVELS)), -np.inf)
        self.before[0] = 0
        for j in range(1, n):
            self.add(j)

    def add(self, j):
        """All strokes that end on day j."""
        level, fade, (s1, s2, sx) = self.level, self.fade, self.sums
        i = np.arange(max(0, j - LONGEST), j)
        k = (j - i)[:, None, None].astype(float)
        a = level[i][:, :, None]
        move = level[j][None, None, :] - a
        slope = move / k
        base, tilt = np.clip(slope, -CLIP, CLIP) + fade * a, fade * slope
        t1, t2 = (s1[j + 1] - s1[i + 1])[:, None, None], (s2[j + 1] - s2[i + 1])[:, None, None]
        tx = (sx[j + 1] - sx[i + 1])[:, None, None] - (i + 1)[:, None, None] * t1
        miss = t2 - 2 * base * t1 - 2 * tilt * tx + base * base * k + base * tilt * k * (k - 1) + tilt * tilt * (k - 1) * k * (2 * k - 1) / 6
        fit = -miss / (2 * self.new * self.new) - STROKE
        size = np.abs(move)
        flat = fit + FLAT_BONUS - DRIFT_COST * np.maximum(0, size - DRIFT) ** 2
        flat[(j - i < CALM) & (i > 0)] = -np.inf
        trend = np.where((size >= LEAST_MOVE) & (k >= 2), fit - MOVE_COST * np.maximum(0, FULL_MOVE - size) ** 2, -np.inf)
        score = np.stack([np.where(move < 0, trend, -np.inf), flat, np.where(move > 0, trend, -np.inf)])
        score += self.before[i].transpose(1, 0, 2)[:, :, :, None]
        self.scores[j] = i[0], score
        total = log_sum(score.reshape(3, -1, len(LEVELS)), 1)
        self.before[j] = log_sum(total[:, None, :] + AFTER[:, :, None], 0)

    def as_of(self, end):
        """The same chains as they looked on the day end: the medians of its last two days did not know the days after it."""
        then = copy(self)
        then.level, then.before, then.scores = self.level.copy(), self.before.copy(), self.scores.copy()
        then.own, then.first_own = {}, end - 1
        for j in (end - 1, end):
            then.level[j] = np.median(self.closes[np.minimum(np.arange(j - 2, j + 3), end)]) + LEVELS
            then.add(j)
        return then

    def choices(self, j, kind, b):
        """Running sum of the probabilities of all strokes that can end on day j before a stroke of that kind (None: day j is the last)."""
        cache = self.cache if j < self.first_own else self.own
        if (j, kind, b) not in cache:
            first, score = self.scores[j]
            if kind is None:
                young = np.maximum(0, 1 - (j - first - np.arange(score.shape[1])) / YOUNG)
                w = score - np.array((YOUNG_TREND, YOUNG_FLAT, YOUNG_TREND))[:, None, None, None] * young[None, :, None, None]
            else:
                w = score[..., b] + AFTER[:, kind][:, None, None]
            top = w.max()
            run = np.cumsum(np.exp(w - top).ravel())
            cache[j, kind, b] = run, w.shape, first, top + np.log(run[-1])
        return cache[j, kind, b]

    def drawn(self, end, dice):
        """{chain: share of the draws} up to the day end, and how well this kind of disturbance explains the prices."""
        out, todo = Counter(), [((), end, None, 0, np.arange(len(dice)))]
        while todo:                                 # draws that are still together are handled together
            chain, j, kind, b, who = todo.pop()
            if j == 0:
                out[chain] += len(who) / len(dice)
                continue
            run, shape, first, _ = self.choices(j, kind, b)
            pick = np.minimum(np.searchsorted(run, dice[who, len(chain) % dice.shape[1]] * run[-1], side='right'), len(run) - 1)
            for p in set(pick.tolist()):
                q, here = divmod(p, shape[3]) if kind is None else (p, b)
                q, a = divmod(q, shape[2])
                k, i = divmod(q, shape[1])
                todo.append((((first + i, j, k - 1), *chain), first + i, k, a, who[pick == p]))
        return out

    def evidence(self, end):
        """How well this kind of disturbance explains the prices up to that day (logarithm)."""
        return self.choices(end, None, 0)[3] - end * np.log(self.new)


def by_the_rules(chain, middle):
    """The pieces (first day, last day, side) of a chain after the user's rules 2 and 3."""
    pieces = [list(chain[0])]
    for a, b, side in chain[1:]:                    # strokes of one trend
        if side == pieces[-1][2]:
            pieces[-1][1] = b
        else:
            pieces.append([a, b, side])
    k = 1
    while k < len(pieces) - 1:
        (a, b, before), (_, c, side), (_, d, after) = pieces[k - 1:k + 2]
        if not side and before == after and c - b < PAUSE * min(b - a, d - c):
            pieces[k - 1:k + 2] = [[a, d, before]]
            k = 1
            continue
        if k < len(pieces) - 2 and not before and side * after == -1 and not pieces[k + 2][2] and max(c - b, d - c) <= TOWER:
            there, back = abs(middle[c] - middle[b]), abs(middle[d] - middle[c])
            if abs(there - back) < SAME * max(there, back):
                pieces[k - 1:k + 3] = [[a, pieces[k + 2][1], 0]]
                k = 1
                continue
        k += 1
    return pieces


def painted(pieces, end):
    """One side per day of the last LOOK days."""
    out = np.zeros(end + 1, int)
    for k, (a, b, side) in enumerate(pieces):
        if k and k == len(pieces) - 1 and not side and b - a < 4:
            side = pieces[k - 1][2]
        out[a + 1 if a else 0:b + 1] = side
    return out[-LOOK:]


def order(sides):
    """The sides one after the other, without remains of fewer than 4 days (10 at the left edge)."""
    cuts = [0, *(np.flatnonzero(sides[1:] != sides[:-1]) + 1).tolist(), len(sides)]
    known = [int(sides[a]) for a, b in zip(cuts, cuts[1:]) if b - a >= (4 if a else 10)]
    return tuple(x for k, x in enumerate(known) if not k or x != known[k - 1])


# The weight of every trait. "noisy" and "rough" belong to the chart: they shift a weight on noisy or strongly moving charts.
# LONG: judged on the last 150 days, so that a trend cut by the left edge is seen whole. SHORT: the same things on the 100 shown days.
LONG = {
    'share': 0.4952, 'slow fit': -0.00622, 'raw fit': -0.00116, 'pieces': 0.2923,
    'below 9': 0.01331, 'below 7': -0.05417, 'short calm': -1.87, 'calm drifts': -0.0408,
    'calm is wide': -0.01759, 'pause': 1.011, 'there and back': -1.002, 'short first trend': 0.4013,
    'one trend only': -1.138, 'bent': -0.1146, 'pieces squared': 0.002679, 'smallest move': -0.0381,
    'smallest move / spread': 0.132, 'longest calm': 0.1586, 'pieces, noisy': -0.2187, 'fit, noisy': -0.01061,
    'below 7, noisy': 0.02139, 'below 7, rough': -0.01534, 'turns, rough': 0.169, 'capped fit': -0.02036,
}
SHORT = {
    'slow fit': -0.02149, 'raw fit': 0.006393, 'pieces': -1.114, 'below 9': 0.431,
    'below 7': -0.266, 'short calm': -5.017, 'calm drifts': -0.2213, 'calm is wide': 0.1676,
    'pause': -2.245, 'there and back': -1.35, 'short first trend': -0.666, 'one trend only': 0.9697,
    'bent': -1.783, 'pieces squared': 0.04549, 'smallest move': 0.1616, 'smallest move / spread': 0.4654,
    'longest calm': -1.802, 'pieces, noisy': 0.6396, 'fit, noisy': 0.03181, 'below 7, noisy': -0.272,
    'below 7, rough': -0.2427, 'turns, rough': -0.4303, 'capped fit': 0.05214,
}


def pieces_of(band):
    """[(first day, day after the last, side)]"""
    cuts = [0, *(np.flatnonzero(band[1:] != band[:-1]) + 1).tolist(), len(band)]
    return [(a, b, int(band[a])) for a, b in zip(cuts, cuts[1:])]


def faded(x, stays):
    """What is new each day when that share of a disturbance stays (last axis = days)."""
    return np.concatenate([x[..., :1] * (1 - stays * stays) ** 0.5, x[..., 1:] - stays * x[..., :-1]], axis=-1)


def line_of(pieces, n):
    """Rows whose sum, each times its height, is the line: one constant and one ramp per trend."""
    days = np.arange(1, n + 1)
    return np.array([np.ones(n)] + [np.clip((days - a) / (b - a), 0, 1) for a, b, side in pieces if side])


def fitted(rows, y, stays):
    """(heights, daily misses) of the best line under a disturbance of which that share stays."""
    x, target = faded(rows, stays), faded(y, stays)
    heights = np.linalg.solve(x @ x.T + 1e-3 * np.eye(len(x)), x @ target)
    return heights, target - heights @ x


def with_best_borders(y, band, noise):
    """The band with every border moved by up to a few days to where the line fits best."""
    parts = pieces_of(band)
    sides, borders = [side for _, _, side in parts], [a for a, _, _ in parts] + [len(band)]

    def cost(at):
        miss = fitted(line_of(list(zip(at, at[1:], sides)), len(y)), y, 0.8)[1]
        return np.log1p(miss * miss / (4 * noise * noise)).sum()

    best = cost(borders)
    for steps in ((4, -4, 2, -2), (1, -1)):
        for k in range(1, len(sides)):
            for step in steps:
                at = borders.copy()
                at[k] += step
                if at[k] - at[k - 1] < (10 if k == 1 else 4 if sides[k - 1] else 8) or at[k + 1] - at[k] < (4 if sides[k] else 8):
                    continue
                value = cost(at)
                if value < best - 1e-9:
                    best, borders = value, at
                    break
    return np.repeat(sides, np.diff(borders))


def traits(y, band, share, noise, noisy, rough):
    """The 24 things a candidate gets points for."""
    parts, n, turns = pieces_of(band), len(y), 0
    rows = line_of(parts, n)
    heights, miss = fitted(rows, y, 0.8)
    line = heights @ rows
    spread = np.std(y - line) + 0.3
    miss_slow, miss_raw = fitted(rows, y, 0.95)[1], fitted(rows, y, 0.0)[1]
    moves = iter(heights[1:])
    height = [side * next(moves) if side else 0 for _, _, side in parts]
    sizes = np.abs(heights[1:])
    t = dict.fromkeys(LONG, 0.0)
    for k, (a, b, side) in enumerate(parts):
        days, inside, part = b - a, 0 < k < len(parts) - 1, y[a:b]
        if side:
            t['below 9'] += max(0, 9 - height[k])
            t['below 7'] += max(0, 7 - height[k])
            if days > 12:
                t['bent'] += np.abs(part - line[a:b]).mean() / spread * days / 30
            if k + 1 < len(parts) and parts[k + 1][2] == -side:
                turns += 1
                both = parts[k + 1][1] - a
                if both < 30 and abs(height[k] - abs(height[k + 1])) < 5:
                    t['there and back'] += 1 - both / 40
            if k == 0:
                t['short first trend'] += max(0, 20 - days) / 20
        else:
            t['longest calm'] = max(t['longest calm'], days / 50)
            if days > 5:
                day = np.arange(days) - (days - 1) / 2
                t['calm drifts'] += abs(day @ part / (day @ day)) * days
                t['calm is wide'] += max(0, np.ptp(np.convolve(part, np.ones(3) / 3, 'valid')) - 4)
            if inside:
                t['short calm'] += max(0, 12 - days) / 12
                if parts[k - 1][2] == parts[k + 1][2]:
                    t['pause'] += max(0, 0.7 - days / min(a - parts[k - 1][0], parts[k + 1][1] - b))
    t['share'] = np.log(share + 0.01)
    t['slow fit'] = -n / 2 * np.log((miss_slow ** 2).mean() + 0.02)
    t['raw fit'] = -n / 2 * np.log((miss_raw ** 2).mean() + 0.1)
    t['capped fit'] = -np.minimum(np.abs(miss) / noise, 3).sum()
    t['pieces'], t['pieces squared'], t['one trend only'] = len(parts), len(parts) ** 2, float(len(parts) == 1 and parts[0][2] != 0)
    t['smallest move'] = min(sizes.min() if len(sizes) else 10, 10)
    t['smallest move / spread'] = min(t['smallest move'] / spread, 8)
    t['pieces, noisy'] = len(parts) * noisy
    t['fit, noisy'] = -2.5 * np.log1p(miss ** 2 / (4 * noise * noise)).sum() * noisy
    t['below 7, noisy'], t['below 7, rough'], t['turns, rough'] = t['below 7'] * noisy, t['below 7'] * rough, turns * rough
    return t


def points(y, band, share, weights):
    """All traits of a band times their weights."""
    noise = daily_noise(y)
    rough = np.log((np.std(y[5:] - y[:-5]) + 1e-9) / (np.std(np.diff(y)) + 1e-9))
    found = traits(y - y.mean(), band, share, noise, np.log(noise / 0.6), rough)
    return sum(weight * found[name] for name, weight in weights.items())


def daily_noise(y):
    """Usual daily change of the closes, without the odd large one."""
    return max(np.median(np.abs(np.diff(y))) / 0.6745, 0.25)


def shown_part(y, band):
    """The shown days of a band. A trend cut by the left edge that has almost ended counts as sideways."""
    first, band = len(band) - SHOWN, band.copy()
    for a, b, side in pieces_of(band):
        if side and a < first < b:
            rest = np.convolve(np.pad(side * y[first:b], 2, mode='edge'), np.ones(5) / 5, 'valid')
            if rest[-1] - rest[0] < EDGE_MOVE:
                band[a:b] = 0
    return band[first:]


def reading(y, shares, bands):
    """(chances, bands) of the candidates up to the last day of y: borders moved to the best fit, points turned into chances."""
    noise, values, moved = daily_noise(y), [], []
    for share, band in zip(shares, bands):
        band = with_best_borders(y - y.mean(), band, noise)
        values.append(points(y, band, share, LONG) + points(y[-SHOWN:], shown_part(y, band), share, SHORT))
        moved.append(band)
    chance = np.exp(np.array(values) - max(values))
    return chance / chance.sum(), moved


def voted(y, readings):
    """The band that agrees best with the readings of the last days (newest first). Every reading votes, with its chances, on the
    days it knew. Shown is one of the candidates, never a mixture: the one with the most votes per day, plus a bonus for a likely order."""
    votes, voters, found = np.zeros((SHOWN, 3)), np.zeros((SHOWN, 1)), Counter()
    for ago, (chance, bands) in enumerate(readings):
        for c, band in zip(chance, bands):
            band = np.r_[band, np.full(ago, band[-1])]                  # an older one goes on as it ended
            n = min(len(band), len(y))
            band = shown_part(y[-n:], band[-n:])
            votes[np.arange(SHOWN - ago), band[:SHOWN - ago] + 1] += c
            found[tuple(band.tolist())] += c / len(readings)
        voters[:SHOWN - ago] += 1
    votes /= voters
    likely = Counter()
    for band, c in found.items():
        likely[order(np.array(band))] += c
    return max((np.array(band) for band in sorted(found)), key=lambda b: votes[np.arange(SHOWN), b + 1].mean() + ORDER * likely[order(b)])


def middle_band(found):
    """Of all bands with one order the one that agrees best with the others (not the most frequent: that one changes by chance)."""
    share = np.array([s for s, _ in found])
    bands = np.array([np.frombuffer(b, int) for _, b in found])
    agree = sum(((bands == side) @ ((bands == side) * share[:, None]).sum(0) for side in (-1, 0, 1)))
    return bands[int(np.argmax(np.round(agree, 6)))]


def candidates(models, middle, end, dice):
    """(shares, bands) of the most frequent orders up to the day end, each with its middle band."""
    trust = np.array([m.evidence(end) for m in models])
    trust = np.exp(trust - trust.max())
    trust /= trust.sum()
    found, orders = Counter(), {}
    for model, t in zip(models, trust):
        if t > 0.03:                                # the other one would not change the vote
            for chain, share in model.drawn(end, dice).items():
                found[painted(by_the_rules(chain, middle), end).tobytes()] += share * t
    for band, share in found.items():
        orders.setdefault(order(np.frombuffer(band, int)), []).append((share, band))
    most = sorted(orders.values(), key=lambda c: -sum(s for s, _ in c))[:MOST]
    return [sum(s for s, _ in c) for c in most], [middle_band(c) for c in most]


def sides_of(df):
    """One side per day for the last 100 days (1 rising, 0 sideways, -1 falling); None without enough data or a daily range."""
    closes = df['Price'].to_numpy(float)[-WINDOW:]
    if len(df) < SHOWN or not np.isfinite(closes).all():
        return None
    unit = usual_range(df.tail(HISTORY))
    if not (np.isfinite(unit) and unit > 0):
        return None
    unit = np.exp(np.round(np.log(unit) * 50) / 50)     # steps of 2 %, and a first day that is the same tomorrow: old days stay as they are
    y = without_candles(closes / unit)
    y = y[int(np.argmax(y[:FIRST])) if len(y) > SHOWN + FIRST else 0:]
    middle = median_of_five(y)
    models = [Chains(y, middle, *noise) for noise in NOISES]
    dice = np.random.default_rng(0).random((DRAWS, 12))
    dice[:, 0] = (np.arange(DRAWS) + 0.5) / DRAWS   # evenly spread, so that few draws are enough
    readings = []
    for end in range(len(y) - 1, max(SHOWN - 2, len(y) - 1 - READINGS), -1):
        readings.append(reading(y[max(0, end - LOOK + 1):end + 1], *candidates([m.as_of(end) for m in models], middle, end, dice)))
    return voted(y, readings)


KEPT = 500                                  # results kept: a finished day is worked out once, however often it is analysed
_known = {}


def chart_phases(history, shown=SHOWN):
    """[(first, last, label)] with the labels "rising", "falling" and "sideways", as positions in the last `shown` rows of history
    (Date, Price, PriceHigh, PriceLow; the long history of the chart). Only the last 100 days have phases: with 250 shown days the
    first position is 150. [] without enough data or without a daily range (e.g. missing highs and lows)."""
    if history is None or len(history) < SHOWN or not {'Price', 'PriceHigh', 'PriceLow'} <= set(history):
        return []
    prices = history[['Price', 'PriceHigh', 'PriceLow']].tail(HISTORY).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):                # seven digits: a new download can differ in the last ones
        digits = 10.0 ** (6 - np.floor(np.log10(np.abs(prices))))
    prices = (prices * digits).round() / digits
    key = prices.to_numpy().tobytes()
    if key not in _known:
        if len(_known) >= KEPT:
            _known.pop(next(iter(_known)))
        sides = sides_of(prices)
        _known[key] = [] if sides is None else [(a, b - 1, NAMES[side + 1]) for a, b, side in pieces_of(sides)]
    offset = shown - SHOWN
    return [(max(a + offset, 0), b + offset, label) for a, b, label in _known[key] if b + offset >= 0]


def newest(history):
    """The newest phase for the line Situation: number, name, direction, label (of the band), since (its first day) and longer (it
    began before the shown days). percent and distance are always empty: a phase has no early stage. None without phases
    (chart_phases)."""
    found = chart_phases(history)
    if not found:
        return None
    first, _, label = found[-1]
    number, direction = {'rising': (23, 1), 'falling': (24, -1), 'sideways': (25, 0)}[label]
    return {'number': number, 'name': f'{label} phase', 'direction': direction, 'label': label,
            'since': pd.to_datetime(history['Date'].iloc[first - SHOWN]), 'percent': None, 'distance': '', 'kind': 'phase',
            'longer': first == 0}
