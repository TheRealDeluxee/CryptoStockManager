"""Situations that announce themselves with a percentage (the user's wish, 23/12/2026) and the start of a sideways range
after a jump. Counts only, no returns, no trial. Rules written down before running in docs/dev/backtesting.md (Planned,
"Situations that announce themselves" and "Phase band, the start of a range after a jump").

    python backtests/situation_stages.py            the early stages of every kind, 147 stocks, 150 days each
    python backtests/situation_stages.py band       today's phase band next to the four variants
"""
import inspect
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
warnings.filterwarnings('ignore')
import func  # noqa: E402
import phases_b8 as phases  # noqa: E402  (the rules of 0.1.42b8, whose text is changed below)
from phase_forming import band  # noqa: E402
from phase_turn import DAYS, jobs  # noqa: E402

HISTORY, STRETCH = 250, 150
FROM, UNTIL, ROWS, LEAST, HEIGHT, JUMP, NEAR = 50, 40, 3, 25, 5, 3, 2
CALM, EDGE = 9, 1                                        # V4: a range is at most 9 ATR high; left when 1 ATR beyond it
DETOUR = 60                                              # V4: out of a sideways range and back within 60 days belongs to it
LONG_PAUSE = 40                                          # V4: ... of up to 40 days when the trend then goes on 6 ATR beyond it
PAUSE = 30                                               # V4: a pause of up to 30 days belongs to a trend
NUMBERS = {'double bottom': 1, 'double top': 2, 'triple bottom': 3, 'triple top': 4, 'inverse head and shoulders': 5,
           'head and shoulders': 6, 'turn at support': 7, 'turn at resistance': 8, 'breakout': 9, 'fall below support': 10,
           'breakout held': 11, 'fall below support confirmed': 12, 'support regained': 13, 'failed breakout': 14,
           'higher low': 15, 'lower high': 16, 'strong rise': 17, 'sharp fall': 18, 'gap up': 19, 'gap down': 20,
           'new 52-week high': 21, 'new 52-week low': 22, 'rising phase': 23, 'falling phase': 24, 'sideways phase': 25,
           'narrow price range': 26, 'back at the old resistance': 27, 'back at the old support': 28, 'breakout lost': 29,
           'record volume': 30, 'phase not clear': 31}


def variant(function, old, new):
    """The program's function with one line changed (our own code)."""
    source = inspect.getsource(function)
    assert source.count(old) == 1, old
    space = dict(vars(sys.modules[function.__module__]))
    exec(source.replace(old, new), space)
    return space[function.__name__]


def every_event(history, pattern):
    """[(days ago, place, event)] of the program; its one state as a dict when there is no event."""
    found = [one for one in func.find_situations(history, pattern) if one['number']]
    ago = lambda one: len(history) - 1 - int((history['Date'] == one['since']).to_numpy().argmax())
    events = [(ago(one), k, one) for k, one in enumerate(found) if not (one['kind'].startswith('old ') or one['kind'] in ('narrow range', 'early stage'))]
    return events or next((one for one in found if one['kind'] != 'early stage'), {})


def shapes(history):
    return func.chart_pattern(history, statuses=('forming', 'waiting'))


trend_of = variant(phases.phases4, "        pieces[-1][2] = 2\n", "        return pieces[-1][2], n - pieces[-1][0]\n")


def number_of(name):
    return NUMBERS[name.replace(' completed', '')]


def stages(history, pattern_day=None):
    """{number: percent below 100} of the last day of the history (250 days)."""
    closes, highs, lows = (history[c].to_numpy(float) for c in ('Price', 'PriceHigh', 'PriceLow'))
    before = np.r_[closes[0], closes[:-1]]
    ranges = pd.Series(np.maximum(highs, before) - np.minimum(lows, before)).rolling(14, min_periods=1).mean().to_numpy()
    price, unit, last = closes[-1], ranges[-2], len(closes) - 1
    found = {}
    shape = shapes(history)
    if shape:
        side, low = (-1 if shape['top'] else 1), closes[last - shape['points'][-1][0]]
        found[number_of(shape['name'].lower())] = side * (price - low) / max(side * (shape['neck_now'] - low) + unit / 2, 1e-9)
    prices = history[['Price', 'PriceHigh', 'PriceLow']]
    zones = {}

    def zone_at(day, other):
        if day not in zones:
            zones[day] = func.situation_zones(prices.iloc[:day + 1])
        return zones[day][other]

    for side in (1, -1):
        odd = 0 if side > 0 else 1
        zone = zone_at(last - 1, odd)
        if zone:                                                           # breakout, fall below support
            near = zone['high'] if side > 0 else zone['low']
            beyond = side * (closes - near)
            if (beyond[-21:-1] <= 0).all():
                found[9 + odd] = (beyond[-1] / unit + 2) / 2.5
        touch = lows if side > 0 else highs                                # turn at the zone on the other side
        best = 0
        for touched in range(last, last - 11, -1):
            known = zone_at(touched - 1, 1 - odd)
            if not known:
                continue
            near, far = (known['high'], known['low']) if side > 0 else (known['low'], known['high'])
            away = side * (closes - near)
            if (side * (touch[touched] - near) <= ranges[touched] / 4 and (side * (closes[touched:] - far)).min() >= 0
                    and away[touched - 20:touched].max() >= 4 * ranges[touched] and away[touched:].max() < 1.5 * unit):
                best = max(best, away[-1] / unit / 1.5)
        if best:
            found[7 + odd] = best
        points = func.swing_points(closes, ranges)                         # higher low, lower high
        if len(points) >= 2 and points[-1][1] == ('H' if side > 0 else 'L') and points[-2][1] != points[-1][1]:
            one, between = int(points[-2][0]), int(points[-1][0])
            two = between + int((side * closes[between:]).argmin())
            earlier = side * closes[max(one - 60, 0):one]
            if (two < last and len(earlier) == 60 and two - one <= 60 and earlier.max() - side * closes[one] >= 6 * ranges[one]
                    and earlier.min() >= side * closes[one] and side * (closes[two] - closes[one]) >= ranges[two] / 2):
                found[15 + odd] = side * (price - closes[two]) / (2 * ranges[two])
    return {k: 100 * v for k, v in found.items() if 0 < v < 1}


def held_stage(closes, unit, breaks):
    """{11 or 12: percent} from the breaks of the last 30 days: [(day, near, side)]; 100 is the program's event."""
    found = {}
    for day, near, side in breaks:
        beyond = side * (closes - near)
        left = next((d for d in range(day + 1, len(closes)) if beyond[d] >= unit), None)
        if left is None or beyond[day:].min() < -unit:
            continue
        back = next((d for d in range(left + 1, len(closes)) if beyond[d] <= unit / 2), None)
        found[11 if side > 0 else 12] = 33 if back is None else 67 + 33 * min(max((beyond[-1] / unit - .5) / .5, 0), .99)
    return found


def phase_stage(df):
    """(today's words, {23 / 24 / 25: percent}) of the band."""
    strip, latest, close, unit = band(df)
    words = {'rising': 'rising phase', 'falling': 'falling phase', 'sideways': 'sideways phase'}.get(strip[-1], 'phase not clear')
    if strip[-1] != 'unclear':
        return words, {}
    if latest is None or not (young := trend_of(df)) or isinstance(young, list) or not young[0]:
        if latest is not None and np.ptp(close[latest:]) <= HEIGHT * unit:
            return words, {25: 100 * (phases.SHOWN - latest) / LEAST}
        return words, {}
    return words, {23 if young[0] > 0 else 24: 100 * young[1] / LEAST}


def one(job):
    ticker, df = job
    data = func.exchange_prices(df).dropna(subset=['Price', 'PriceHigh', 'PriceLow']).reset_index(drop=True)
    full = func.calc_indicator_fuctions(data.copy())
    begin = int(np.random.default_rng(sum(map(ord, ticker))).integers(400, len(full) - STRETCH))
    closes, rows, breaks = full['Price'].to_numpy(float), [], []
    for t in range(begin, begin + STRETCH):
        history = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        found = every_event(history, func.chart_pattern(history))
        events = found if isinstance(found, list) else []
        shown = min(events, key=lambda e: e[:2])[2]['name'] if events else found.get('name', '')
        fresh = {number_of(e[2]['name']) for e in events if e[0] == 0}
        now = stages(history)
        unit = float((history['PriceHigh'] - history['PriceLow']).tail(14).mean())
        for number, side in ((9, 1), (10, -1)):
            if number in fresh:
                zone = func.situation_zones(history[['Price', 'PriceHigh', 'PriceLow']].iloc[:-1])[0 if side > 0 else 1]
                if zone:
                    breaks.append((t, zone['high'] if side > 0 else zone['low'], side))
        now.update(held_stage(closes[:t + 1], unit, [b for b in breaks if t - b[0] <= 30]))
        words, phase = phase_stage(data.iloc[max(0, t - 400):t + 1])
        now.update(phase)
        rows.append((t, bool(events), shown, words, fresh, now))
    return ticker, rows


def spells(rows):
    """[(number, first shown position, 'complete' or 'gone' or None, days shown)] and the numbers shown per day."""
    out, shown = [], [set() for _ in rows]
    for number in range(1, 32):
        count, start = 0, None
        for k, row in enumerate(rows):
            value = row[5].get(number, 0)
            done = number in row[4] or (23 <= number <= 25 and value == 0 and row[3] == list(NUMBERS)[number - 1])
            if start is not None:
                if done or value < UNTIL:
                    out.append((number, start, 'complete' if done else 'gone', k - start))
                    start, count = None, 0
                else:
                    shown[k].add(number)
            if start is None and not done:
                count = count + 1 if value >= FROM else 0
                if count >= ROWS:
                    start = k
                    shown[k].add(number)
        if start is not None:
            out.append((number, start, None, len(rows) - start))
    return out, shown


def main():
    work = [(ticker, df) for universe in ('neutral', 'assets') for ticker, df, _ in jobs(universe) if len(df) > 600]
    work = list({ticker: (ticker, df) for ticker, df in work}.values())
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(one, work, chunksize=1))
    pd.to_pickle(done, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'situation_stages.pkl'))
    report(done)


def report(done):
    names, table, days, old, new, extra = {v: k for k, v in NUMBERS.items()}, {}, 0, 0, 0, 0
    for _, rows in done:
        found, shown = spells(rows)
        days += len(rows)
        for number, start, end, length in found:
            entry = table.setdefault(number, {'n': 0, 'complete': 0, 'gone': 0, 'days': [], 'soon': [], 'usual': []})
            entry['n'] += 1
            entry['days'].append(length)
            if end:
                entry[end] += 1
            if start + 10 < len(rows):
                entry['soon'].append(any(number in rows[k][4] for k in range(start + 1, start + 11)))
        for number, entry in table.items():
            entry['usual'] += [any(number in rows[j][4] for j in range(k + 1, k + 11)) for k in range(len(rows) - 10) if number not in shown[k]]
        lines = []
        for row, early in zip(rows, shown):
            best = max(early, key=lambda n: row[5].get(n, 0)) if early else None
            lines.append((row[2] or row[3], row[2] if row[1] else f'potential {names[best]}' if best else row[2] or row[3]))
        old += sum(a[0] != b[0] for a, b in zip(lines, lines[1:]))
        new += sum(a[1] != b[1] for a, b in zip(lines, lines[1:]))
        extra += sum(line[1].startswith('potential') for line in lines)
    for number in sorted(table):
        e = table[number]
        ended = e['complete'] + e['gone']
        print(f"{number:2} {names[number]:30} shown {e['n']:4}  complete {100 * e['complete'] / max(ended, 1):4.0f} %  within 10 days "
              f"{100 * np.mean(e['soon'] or [0]):4.0f} % (usual {100 * np.mean(e['usual'] or [0]):4.1f} %)  days shown {np.median(e['days']):.0f}")
    print(f"{len(done)} stocks, {days} days; the name in the line changes {60 * old / days:.1f} times in 60 days, with early stages "
          f"{60 * new / days:.1f}; an early stage stands in it on {100 * extra / days:.0f} % of the days")


# --- the band -------------------------------------------------------------------------------------------------------------

def jump_start(close, unit, latest, side, first=1):
    """The first day of a range (HEIGHT ATR, no direction) right after a day of JUMP ATR in the old direction, or None."""
    steps = side * np.diff(close, prepend=close[0]) / unit
    for begin in range(max(first, 1), latest):
        part = close[begin:]
        tall = np.ptp(part)
        if (tall <= HEIGHT * unit and steps[max(begin - 4, 0):begin + 1].max() >= JUMP
                and abs(np.polyfit(np.arange(len(part)), part, 1)[0]) * (len(part) - 1) <= tall / 2):
            return begin
    return None


def longer_phases(df, **more):
    """phases4() after the user's verdicts on the charts: a rise or fall right after a sideways phase that never leaves its
    range by more than MARGIN ATR belongs to it; a sideways phase
    stays until a new trend is LEAST days old (the user: a short breakout does not change the phase); a short trend
    out of a sideways range and the way back into it belong to that phase (at most DETOUR days); then a pause of
    up to PAUSE days between two rises (falls) belongs to them."""
    return _longer(df, **more)


def _resumed(pieces, close, unit):
    """A rise, a sideways piece of up to LONG_PAUSE days and a rise that reaches phases.TURN ATR beyond that piece are one rise
    at once, however young the second one is (a fall the same way): the old trend goes on."""
    for before, pause, after in zip(pieces, pieces[1:], pieces[2:]):
        side = after[2]
        if side and before[2] == side and pause[2] == 0 and pause[1] - pause[0] + 1 <= LONG_PAUSE:
            edge = (side * close[max(pause[0] - 1, 0):pause[1] + 1]).max()
            if (side * close[after[0]:after[1] + 1]).max() >= edge + phases.TURN * unit[-1]:
                pause[2] = side
    return pieces


def _within(pieces, close, unit):
    """Rises and falls that stay in the range of the sideways piece before them become sideways."""
    for before, piece in zip(pieces, pieces[1:]):
        if before[2] == 0 and piece[2]:
            old, new = close[max(before[0] - 1, 0):before[1] + 1], close[piece[0]:piece[1] + 1]
            if (len(old) >= 15 and np.ptp(old) <= CALM * unit[-1]
                    and new.max() <= old.max() + EDGE * unit[-1] and new.min() >= old.min() - EDGE * unit[-1]):
                piece[2] = 0
    for before, there, back in zip(pieces, pieces[1:], pieces[2:]):      # a short way out of the range and back into it
        if before[2] == 0 and there[2] and back[2] == -there[2] and before[1] - before[0] + 1 >= 15 and back[1] - there[0] + 1 <= DETOUR:
            old = close[max(before[0] - 1, 0):before[1] + 1]
            if (there[1] - there[0] + 1 < phases.LEAST and np.ptp(old) <= CALM * unit[-1]
                    and old.min() - EDGE * unit[-1] <= close[back[1]] <= old.max() + EDGE * unit[-1]):
                there[2] = back[2] = 0
    return pieces


_source = inspect.getsource(phases.phases4)
for _old, _new in (("    pieces = paused(pieces)                                            # (3)", "    pieces = paused(_resumed(_within(pieces, close, unit), close, unit))    # (3)"),
                   ("        pieces[-1][2] = 2\n", "        pieces[-1][2] = 0 if len(pieces) > 1 and pieces[-2][2] == 0 else 2\n"),
                   ("    pieces = paused(pieces)\n    if", "    pieces = paused(_resumed(joined(_within(joined(pieces), close, unit)), close, unit), PAUSE)\n    if"),
                   ("def paused(items):", "def paused(items, gap=GAP):"), ("< GAP\n", "< gap\n")):
    assert _source.count(_old) == 1, _old
    _source = _source.replace(_old, _new)
_space = {**vars(phases), 'PAUSE': PAUSE, '_within': _within, '_resumed': _resumed}
exec(_source, _space)                                     # our own code
_longer = _space['phases4']


def band_longer(df):
    """band() with longer_phases()."""
    kept, phases.phases4 = phases.phases4, longer_phases
    try:
        return band(df)
    finally:
        phases.phases4 = kept


def trend_start(strip, latest):
    """The first shown day of the rise or fall that ends before `latest`."""
    first = latest - 1
    while first > 0 and strip[first - 1] == strip[latest - 1]:
        first -= 1
    return first


def two_bands(days, inside=False):
    """(V1, V2, V3) = labels of the shown days, for the last of `days` = band() of the last days in a row. V3 (the user,
    23/12/2026: the rise after a jump may last a little longer): V2, but the old trend goes on until the first close at
    most NEAR ATR from the highest (lowest) close since then."""
    strip, latest, close, unit = days[-1]
    # inside (V4): the range starts within the last rise or fall, never before it
    begins = [None if last is None else jump_start(c, u, last, 1 if s[last - 1] == 'rising' else -1, trend_start(s, last) + 1 if inside else 1)
              for s, last, c, u in days]
    out, kept = [], None
    for k, begin in enumerate(begins):                    # V2: the start (counted from the last day) and the edges stay
        c, u = days[k][2], days[k][3]
        kept = kept - 1 if kept is not None else None
        if kept is not None and (kept < 1 or c[-1] > c[kept:-1].max() + u or c[-1] < c[kept:-1].min() - u):
            kept = None
        if inside and kept is not None and (days[k][1] is None or kept <= trend_start(days[k][0], days[k][1])):
            kept = None
        if kept is None and k >= ROWS - 1 and None not in begins[k - ROWS + 1:k + 1]:
            kept = begin
    first = begins[-1] if None not in begins[-ROWS:] else None
    later = kept
    if kept is not None and latest is not None:
        side = 1 if strip[latest - 1] == 'rising' else -1
        part = side * close[kept:]
        later = max(kept, min(kept + int(np.flatnonzero(part >= part.max() - NEAR * unit)[0]), latest))
    for begin in (first, kept, later):
        new = strip.copy()
        start = begin if begin is not None else latest
        if start is not None:
            length = phases.SHOWN - start
            calm = begin is not None or np.ptp(close[start:]) <= HEIGHT * unit
            if begin is not None or strip[-1] == 'unclear':
                new[start:] = 'sideways' if length >= LEAST else 'forming' if length >= 13 and calm else 'unclear'
        out.append(new)
    return out


def band_one(job):
    ticker, df, starts = job
    rows = []
    for start in starts:
        days = [band(df.iloc[:day + 1]) for day in range(start - 30, start + DAYS)]
        longer = [band_longer(df.iloc[:day + 1]) for day in range(start - 30, start + DAYS)]
        before = None
        for k in range(30, len(days)):
            now = dict(zip(('today', 'V1 jump', 'V2 jump, stays', 'V3 trend a little longer'), (days[k][0], *two_bands(days[k - 30:k + 1]))))
            now['V4 old phase stays'] = two_bands(longer[k - 30:k + 1], True)[2]
            if before:
                for name, strip in now.items():
                    changed = (before[name][1:] != strip[:-1]).mean()
                    ends = [x if x != 'forming' else 'unclear' for x in (before[name][-1], strip[-1])]
                    rows.append((name, changed, changed > .2, before[name][-1] != strip[-1], ends[0] != ends[1], strip[-1]))
            before = now
    return rows


def bands():
    for universe in ('neutral', 'assets'):
        with ProcessPoolExecutor(8) as pool:
            rows = pd.DataFrame([r for d in pool.map(band_one, list(jobs(universe)), chunksize=1) for r in d],
                                columns=['V', 'a', 'b', 'c', 'c without forming', 'label'])
        table = rows.groupby('V')[['a', 'b', 'c', 'c without forming']].mean() * [100, 100, 60, 60]
        print(f'\n{universe}\n' + table.join(rows.groupby('V')['label'].value_counts(normalize=True).unstack().mul(100)).round(2).to_string())


if __name__ == '__main__':
    bands() if 'band' in sys.argv else main()
