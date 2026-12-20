"""Phases of the daily chart (beta, config.ini [beta] phases = yes): rising, sideways and falling stretches of the
shown 100 days, drawn as a band above the price. Display only, not a signal: it describes what happened, it does not
forecast. The method is round 4 of the tests in docs/dev/backtesting.md ("Phase strip", variant T6 S20), copied
unchanged from backtests/phase_strip.py: the swings of the closes in units of the median daily range (ATR) of the
last 250 days, a trend from a move of 6 ATR, its end after a fall of 6 ATR or 20 days without progress, a newest
phase younger than 25 days "unclear"."""
import numpy as np
import pandas as pd

SHOWN, EDGE = 100, 5                      # days shown, a cut piece needs this many shown days
WINDOW, SWING, MARGIN = 350, 2.5, 1.0     # days worked through, zigzag turn and margin in ATR
MEDIAN, GAP, LEAST = 250, 15, 25          # ATR median of 250 days; pause, shortest phase
TURN, STALL = 6, 20                       # the chosen variant (round 4, T6 S20)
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

def phases4(df, turn=TURN, stall=STALL, shown=SHOWN, window=WINDOW):
    """Round 4: the phases of round 3 with four changes. (1) The ATR is the median of the daily ATR over the last
    MEDIAN days, so a fast fall does not raise its own bar. (2) The piece cut by the left edge is judged on its
    shown part: it starts at the lowest (rising) or highest (falling) close before its first move of `turn` ATR
    there, sideways before; without such a move it is sideways. (3) A trend phase shorter than LEAST days that is
    not the newest is sideways; a sideways stretch shorter than GAP days between two phases of the same direction
    belongs to them (pauses first, then short phases, then pauses again). (4) The newest phase is "unclear" while it is younger than LEAST days."""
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

    def paused(items):
        items = joined(items)
        for k in range(1, len(items) - 1):
            if (not items[k][2] and items[k][1] - items[k][0] + 1 < GAP
                    and items[k - 1][2] and items[k - 1][2] == items[k + 1][2]):
                items[k][2] = items[k - 1][2]
        return joined(items)

    pieces = paused(pieces)                                            # (3): pauses, short phases, pauses
    for piece in pieces[:-1]:
        if piece[2] and piece[1] - piece[0] + 1 < LEAST:
            piece[2] = 0
    pieces = paused(pieces)
    if pieces[-1][1] - pieces[-1][0] + 1 < LEAST:                       # (4)
        pieces[-1][2] = 2
    out = []
    for start, end, s in pieces:
        if end < first:
            continue
        start = max(start, first)
        if not out and end - start + 1 < EDGE and end < n - 1:
            continue
        out.append([start, end, s])
    return [(start - first, end - first, NAMES[s]) for start, end, s in joined(out)]


def chart_phases(history, shown):
    """[(first, last, label)] of the last `shown` rows of history (Date, Price, PriceHigh, PriceLow; the long history
    of the chart), indices 0..shown-1; [] without enough data or without a daily range (e.g. missing highs and lows)."""
    if history is None or len(history) < max(shown, 60) or not {'Price', 'PriceHigh', 'PriceLow'} <= set(history):
        return []
    part = history.tail(WINDOW)
    unit = atr(part).rolling(MEDIAN, min_periods=20).median()
    if not np.isfinite(unit.iloc[-1]) or unit.iloc[-1] <= 0:
        return []
    try:
        return phases4(history, TURN, STALL, shown=shown)
    except (ValueError, IndexError):
        return []
