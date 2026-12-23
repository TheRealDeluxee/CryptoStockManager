"""Phases of the daily chart (beta, config.ini [beta] phases = yes): rising, sideways and falling stretches of the
shown 100 days, drawn as a band above the price. Display only, not a signal: it describes what happened, it does not
forecast. The method is round 4 of the tests in docs/dev/backtesting.md ("Phase strip", variant T6 S20) from
backtests/phase_strip.py: the swings of the closes in units of the median daily range (ATR) of the
last 250 days, a trend from a move of 6 ATR, its end after a fall of 6 ATR or 20 days without progress, a newest
phase younger than 25 days "unclear". Since 23/12/2026 (the user's charts of a fall that had run sideways for weeks)
the newest rise or fall also ends after 12 days without clear progress ("Phase band, stricter progress"). Since 0.1.42b9
the old phase stays until the new one fulfils its rule (phases4 with calm=True, range_start; found on charts the user judged,
"the start of a range after a jump" there). Everything is worked out from the days up to the shown one, never from later ones."""
import numpy as np
import pandas as pd

SHOWN, EDGE = 100, 5                      # days shown, a cut piece needs this many shown days
WINDOW, SWING, MARGIN = 350, 2.5, 1.0     # days worked through, zigzag turn and margin in ATR
MEDIAN, GAP, LEAST = 250, 15, 25          # ATR median of 250 days; pause, shortest phase
TURN, STALL = 6, 20                       # the chosen variant (round 4, T6 S20)
QUIET = 12                                # the newest phase ends after so many days without clear progress
# calm=True, all in usual daily ranges (ATR) or days:
CALM, EDGE_ATR = 9, 1                     # a sideways range is at most 9 high; a trend that leaves it by at most 1 belongs to it
DETOUR = 60                               # out of a sideways range and back into it within 60 days belongs to it
PAUSE, LONG_PAUSE = 30, 40                # a pause inside a trend: up to 30 days, 40 when the trend then goes on TURN beyond it
RANGE, JUMP, NEAR = 5, 3, 2               # range_start: at most 5 high, after a day of 3; the trend ends 2 below its highest close
ROWS, BACK = 3, 30                        # a range counts once it was found on 3 days in a row; days looked back
FORMING = 13                              # from day 13 of 25 on (52 %) a sideways phase that forms is named
NAMES = {1: 'rising', -1: 'falling', 0: 'sideways', 2: 'unclear'}


def atr(df, window=14):
    """Wilder's average true range."""
    close = df['Price'].astype(float)
    prev = close.shift(1)
    true_range = pd.concat([df['PriceHigh'] - df['PriceLow'], (df['PriceHigh'] - prev).abs(),
                            (df['PriceLow'] - prev).abs()], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False).mean()

def structure(close, atr_, turn, stall):
    """Round 3: [[start, direction]] (1 rising, -1 falling, 0 sideways) worked out day by day from the swings of the
    closes (a zigzag that turns after SWING ATR). Sideways until the close is `turn` ATR above the first low of the
    chain of rising swing lows that ends at the latest one (rising from that low) or `turn` ATR below the first high
    of the chain of falling swing highs (falling from it). A rise ends when the close is `turn` ATR below its highest
    close, falls MARGIN ATR below its latest swing low, or made no progress for `stall` days (progress: a close
    MARGIN ATR above the last progress close, or a swing low MARGIN ATR above the one before); it ends at the last
    progress close or a higher one after it before the first pullback of SWING ATR, sideways after it."""
    n = len(close)
    seg = [[0, 0]]
    swings = {1: [], -1: []}                  # confirmed swing highs (1) and lows (-1)
    zz_dir, zz_ext, low, high = 0, 0, 0, 0
    st = {'mode': 0, 'base': 0}

    def chain_start(s, t):
        points = [i for i in swings[-s] if i >= st['base']]
        if not points:
            return st['base'] + int(np.argmin(s * close[st['base']:t + 1]))
        k = len(points) - 1
        while k > 0 and s * (close[points[k - 1]] - close[points[k]]) < 0:
            k -= 1
        return points[k]

    def begin(s, start, t):
        while seg and seg[-1][0] >= start:
            seg.pop()
        seg.append([start, s])
        ext = start + int(np.argmax(s * close[start:t + 1]))
        lows = [i for i in swings[-s] if i >= start]
        st.update(mode=s, peak=ext, anchor=ext, ext=ext, progress=ext,
                  last=close[lows[-1]] if lows else close[start],
                  locked=bool((s * (close[ext] - close[ext:t + 1])).max() >= SWING * atr_[t]))

    for t in range(1, n):
        c, a = close[t], atr_[t]
        new = None
        if zz_dir == 0:                       # the first swing
            low = t if c < close[low] else low
            high = t if c > close[high] else high
            if c - close[low] >= SWING * a:
                swings[-1].append(low)
                zz_dir, zz_ext = 1, t
            elif close[high] - c >= SWING * a:
                swings[1].append(high)
                zz_dir, zz_ext = -1, t
        elif zz_dir * (c - close[zz_ext]) >= 0:
            zz_ext = t
        elif zz_dir * (close[zz_ext] - c) >= SWING * a:
            swings[zz_dir].append(zz_ext)
            new = (zz_dir, zz_ext)
            zz_dir, zz_ext = -zz_dir, t
        s = st['mode']
        if s:
            if new and new[0] == -s:                                   # a swing low in a rise
                if s * (close[new[1]] - st['last']) >= MARGIN * a:
                    st['progress'] = t
                st['last'] = close[new[1]]
            if s * (c - close[st['peak']]) > 0:
                st['peak'] = t
            if s * (c - close[st['anchor']]) >= MARGIN * a:
                st.update(anchor=t, ext=t, locked=False, progress=t)
            elif not st['locked']:
                if s * (c - close[st['ext']]) > 0:
                    st['ext'] = t
                elif s * (close[st['ext']] - c) >= SWING * a:
                    st['locked'] = True
            if (s * (close[st['peak']] - c) >= turn * a or s * (st['last'] - c) > MARGIN * a
                    or t - st['progress'] >= stall):
                if st['ext'] + 1 <= t:
                    seg.append([st['ext'] + 1, 0])
                st.update(mode=0, base=st['ext'])
        if st['mode'] == 0:
            for s in (1, -1):
                start = chain_start(s, t)
                if s * (c - close[start]) >= turn * a:
                    begin(s, start, t)
                    break
    return seg

def last_progress(close, unit, start, s):
    """(day of the last clear progress, day of the last clear high or low) of a rise (s 1) or fall (-1) from `start`.
    Clear progress: a close MARGIN ATR beyond the last such close or, after a pullback of SWING ATR, beyond the high or
    low before that pullback - a low only a little under the one before is none."""
    anchor = ext = progress = start
    locked = False
    for t in range(start + 1, len(close)):
        if s * (close[t] - close[ext if locked else anchor]) >= MARGIN * unit[t]:
            anchor = ext = progress = t
            locked = False
        elif not locked and s * (close[t] - close[ext]) > 0:
            ext = t
        elif not locked and s * (close[ext] - close[t]) >= SWING * unit[t]:
            locked = True
    return progress, ext


def _within(pieces, close, unit):
    """Rises and falls that stay in the range of the sideways piece before them become sideways, also a short way out of the
    range and back into it."""
    def old_range(piece):
        values = close[max(piece[0] - 1, 0):piece[1] + 1]
        fits = not piece[2] and len(values) >= 15 and np.ptp(values) <= CALM * unit
        return (values.min() - EDGE_ATR * unit, values.max() + EDGE_ATR * unit) if fits else None

    for before, piece in zip(pieces, pieces[1:]):
        limits = old_range(before) if piece[2] else None
        if limits and limits[0] <= close[piece[0]:piece[1] + 1].min() and close[piece[0]:piece[1] + 1].max() <= limits[1]:
            piece[2] = 0
    for before, there, back in zip(pieces, pieces[1:], pieces[2:]):
        if there[2] and back[2] == -there[2] and there[1] - there[0] + 1 < LEAST and back[1] - there[0] + 1 <= DETOUR:
            limits = old_range(before)
            if limits and limits[0] <= close[back[1]] <= limits[1]:
                there[2] = back[2] = 0
    return pieces


def _resumed(pieces, close, unit):
    """A rise, a pause of up to LONG_PAUSE days and a rise that reaches TURN ATR beyond the pause are one rise at once, however
    young the second one is (a fall the same way)."""
    for before, pause, after in zip(pieces, pieces[1:], pieces[2:]):
        s = after[2]
        if s and before[2] == s and pause[2] == 0 and pause[1] - pause[0] + 1 <= LONG_PAUSE:
            edge = (s * close[max(pause[0] - 1, 0):pause[1] + 1]).max()
            if (s * close[after[0]:after[1] + 1]).max() >= edge + TURN * unit:
                pause[2] = s
    return pieces


def phases4(df, turn=TURN, stall=STALL, shown=SHOWN, window=WINDOW, quiet=QUIET, calm=False, note=None):
    """Round 4: the phases of round 3 with four changes. (1) The ATR is the median of the daily ATR over the last
    MEDIAN days, so a fast fall does not raise its own bar. (2) The piece cut by the left edge is judged on its
    shown part: it starts at the lowest (rising) or highest (falling) close before its first move of `turn` ATR
    there, sideways before; without such a move it is sideways. (3) A trend phase shorter than LEAST days that is
    not the newest is sideways; a sideways stretch shorter than GAP days between two phases of the same direction
    belongs to them (pauses first, then short phases, then pauses again). (4) The newest phase is "unclear" while it is younger than LEAST days.
    (5) A newest rise or fall without clear progress for `quiet` days (last_progress) ends at its last clear high or
    low; the days after it are "unclear", from LEAST days on sideways. quiet=None: without it, as in the tests.
    calm=True (the program since 0.1.42b9): with _within and _resumed; a sideways phase stays while a new trend is younger
    than LEAST days. note: a dict that gets 'young' = (direction, days) of such a trend."""
    part = df.tail(window)
    close = part['Price'].to_numpy(float)
    unit = atr(part).rolling(MEDIAN, min_periods=20).median().bfill().to_numpy()
    n = len(close)
    first = n - min(shown, n)
    seg = structure(close, unit, turn, stall)
    pieces = [[start, (seg[k + 1][0] if k + 1 < len(seg) else n) - 1, s] for k, (start, s) in enumerate(seg)]
    for k, (start, end, s) in enumerate(pieces):                      # (2)
        if start < first <= end:
            if s:
                moved = s * close[first:end + 1]
                hit = np.nonzero(moved - np.minimum.accumulate(moved) >= turn * unit[first:end + 1])[0]
                if len(hit):
                    low = first + int(np.argmin(moved[:hit[0] + 1]))
                    pieces[k:k + 1] = ([[start, first - 1, s]] + ([[first, low - 1, 0]] if low > first else [])
                                       + [[low, end, s]])
                else:
                    pieces[k:k + 1] = [[start, first - 1, s], [first, end, 0]]
            break

    def joined(items):
        out = []
        for start, end, s in items:
            if out and out[-1][2] == s:
                out[-1][1] = end
            else:
                out.append([start, end, s])
        return out

    def paused(items, gap=GAP):
        items = joined(items)
        for k in range(1, len(items) - 1):
            if (not items[k][2] and items[k][1] - items[k][0] + 1 < gap
                    and items[k - 1][2] and items[k - 1][2] == items[k + 1][2]):
                items[k][2] = items[k - 1][2]
        return joined(items)

    if calm:
        pieces = _resumed(_within(pieces, close, unit[-1]), close, unit[-1])
    pieces = paused(pieces)                                            # (3): pauses, short phases, pauses
    for piece in pieces[:-1]:
        if piece[2] and piece[1] - piece[0] + 1 < LEAST:
            piece[2] = 0
    if calm:
        pieces = _resumed(joined(_within(joined(pieces), close, unit[-1])), close, unit[-1])
    pieces = paused(pieces, PAUSE if calm else GAP)
    if pieces[-1][1] - pieces[-1][0] + 1 < LEAST:                       # (4)
        if note is not None and pieces[-1][2]:
            note['young'] = (pieces[-1][2], pieces[-1][1] - pieces[-1][0] + 1)
        pieces[-1][2] = 0 if calm and len(pieces) > 1 and pieces[-2][2] == 0 else 2
    if quiet and pieces[-1][2] in (1, -1):                              # (5)
        progress, ext = last_progress(close, unit, seg[-1][0], pieces[-1][2])
        if n - 1 - progress >= quiet and pieces[-1][0] <= ext < n - 1:
            pieces[-1][1] = ext
            pieces.append([ext + 1, n - 1, 2 if n - 1 - ext < LEAST else 0])
    out = []
    for start, end, s in pieces:
        if end < first:
            continue
        start = max(start, first)
        if not out and end - start + 1 < EDGE and end < n - 1:
            continue
        out.append([start, end, s])
    return [(start - first, end - first, NAMES[s]) for start, end, s in joined(out)]


def _after_trend(history):
    """(first day after the last rise or fall, its first day, its direction, the ATR) as positions in the history; None when the
    newest phase is no stretch after a rise or fall."""
    shown = min(SHOWN, len(history))
    found, offset = phases4(history, shown=shown, calm=True), len(history) - shown
    if len(found) < 2 or found[-1][2] not in ('unclear', 'sideways') or found[-2][2] not in ('rising', 'falling'):
        return None
    unit = atr(history.tail(WINDOW)).rolling(MEDIAN, min_periods=20).median().iloc[-1]
    return found[-1][0] + offset, found[-2][0] + offset, 1 if found[-2][2] == 'rising' else -1, unit


def _jump_start(close, latest, first, s, unit):
    """The first day of a range (RANGE ATR high, no direction) right after a day of JUMP ATR in the direction of the trend."""
    steps = s * np.diff(close, prepend=close[0]) / unit
    for begin in range(max(first + 1, 1), latest):
        part = close[begin:]
        tall = np.ptp(part)
        if (tall <= RANGE * unit and steps[max(begin - 4, 0):begin + 1].max() >= JUMP
                and abs(np.polyfit(np.arange(len(part)), part, 1)[0]) * (len(part) - 1) <= tall / 2):
            return begin
    return None


def range_start(history):
    """The first day (position in the history) of the sideways range the price has been in since a jump ended the last rise or
    fall, None without one. Found on ROWS days in a row; then it stays until a close is 1 ATR outside the range."""
    if _after_trend(history) is None:
        return None
    close = history['Price'].to_numpy(float)
    kept, row = None, []
    for end in range(max(len(close) - BACK, 60), len(close) + 1):
        state, c = _after_trend(history.iloc[:end]), close[:end]
        if state is None:
            kept, row = None, []
            continue
        latest, first, s, unit = state
        row = (row + [_jump_start(c, latest, first, s, unit)])[-ROWS:]
        if kept is not None and (kept <= first or c[-1] > c[kept:-1].max() + unit or c[-1] < c[kept:-1].min() - unit):
            kept = None
        if kept is None and len(row) == ROWS and None not in row:
            kept = row[-1]
    if kept is None:
        return None
    part = s * close[kept:]                                             # the trend goes on until close to its highest (lowest) close
    return max(kept, min(kept + int(np.flatnonzero(part >= part.max() - NEAR * unit)[0]), latest))


def _newest(history, shown):
    """(phases of chart_phases, young new trend (direction, days) or None)."""
    note = {}
    found = phases4(history, shown=shown, calm=True, note=note)
    if len(found) > 1 and found[-1][2] in ('unclear', 'sideways') and found[-2][2] in ('rising', 'falling'):
        close, offset = history['Price'].to_numpy(float), len(history) - min(shown, len(history))
        begin = range_start(history)
        start = max(begin - offset, found[-2][0] + 1) if begin is not None else found[-1][0]
        if begin is not None or found[-1][2] == 'unclear':
            days = len(history) - offset - start
            unit = atr(history.tail(WINDOW)).rolling(MEDIAN, min_periods=20).median().iloc[-1]
            tight = begin is not None or np.ptp(close[offset + start:]) <= RANGE * unit
            label = 'sideways' if days >= LEAST else 'forming' if days >= FORMING and tight and 'young' not in note else 'unclear'
            found[-2] = (found[-2][0], start - 1, found[-2][2])
            found[-1] = (start, found[-1][1], label)
    return found, note.get('young')


_last = {}                                # the newest result: message, table and chart ask for the same one


def chart_phases(history, shown):
    """[(first, last, label)] of the last `shown` rows of history (Date, Price, PriceHigh, PriceLow; the long history
    of the chart), indices 0..shown-1; [] without enough data or without a daily range (e.g. missing highs and lows).
    The last label can be "forming": a sideways phase that is not 25 days old yet."""
    return _found(history, shown)[0]


def _found(history, shown):
    if history is None or len(history) < max(shown, 60) or not {'Price', 'PriceHigh', 'PriceLow'} <= set(history):
        return [], None
    part = history.tail(WINDOW)
    unit = atr(part).rolling(MEDIAN, min_periods=20).median()
    if not np.isfinite(unit.iloc[-1]) or unit.iloc[-1] <= 0:
        return [], None
    prices = history[['Price', 'PriceHigh', 'PriceLow']]
    key = (shown, len(history), float(prices['Price'].sum()), float(prices['PriceHigh'].sum()), float(prices['PriceLow'].sum()))
    if key not in _last:
        try:
            result = _newest(prices, shown)
        except (ValueError, IndexError):
            result = [], None
        if len(_last) > 4:
            _last.clear()
        _last[key] = result
    return list(_last[key][0]), _last[key][1]


def newest(history, shown=SHOWN):
    """The newest phase for the line Situation: number, name, direction, percent (None: complete, else the part of the 25 days
    that has passed, from 50 % on), distance (the words behind it), label (of the band), since (its first day) and longer (it began before the shown days). None without
    phases (chart_phases). A young rise or fall is announced while the band still shows the old phase."""
    found, young = _found(history, shown)
    if not found:
        return None
    first, _, label = found[-1]
    dates = pd.to_datetime(history['Date'].tail(shown)).reset_index(drop=True)

    def phase(number, name, direction, days=None, detail=''):
        begin = first if days is None else len(dates) - days
        return {'number': number, 'name': name, 'direction': direction, 'label': label, 'since': dates.iloc[max(begin, 0)],
                'percent': None if days is None else min(100 * days // LEAST, 99),
                'distance': detail if days is None else f'{days} of {LEAST} days', 'kind': 'phase', 'longer': begin <= 0}

    if young and young[1] * 2 >= LEAST:
        return phase(23 if young[0] > 0 else 24, f'{NAMES[young[0]]} phase', young[0], young[1])
    if label == 'forming':
        return phase(25, 'sideways phase', 0, len(dates) - first)
    if label != 'unclear':
        number, direction = {'rising': (23, 1), 'falling': (24, -1), 'sideways': (25, 0)}[label]
        return phase(number, f'{label} phase', direction)
    detail = ''
    if len(found) > 1 and found[-2][2] in ('rising', 'falling'):
        s = 1 if found[-2][2] == 'rising' else -1
        close = history['Price'].tail(shown).to_numpy(float)
        top = found[-2][0] + int(np.argmax(s * close[found[-2][0]:first + 1]))
        unit = atr(history.tail(WINDOW)).rolling(MEDIAN, min_periods=20).median().iloc[-1]
        if top < len(close) - 1 and (s * (close[top + 1:] - close[top])).max() < MARGIN * unit:
            detail = f"no clear new {'high' if s > 0 else 'low'} since {dates.iloc[top]:%d/%m}"
    return phase(31, 'phase not clear', 0, detail=detail)
