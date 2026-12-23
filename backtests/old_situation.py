"""The situation as in 0.1.42b3 and the days after it (up to ten points), only for the counts and the backtest made with it
(situation.py; docs/dev/backtesting.md). The program uses func.find_situation since then. Not part of the program."""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from func import (ACTIVITY_MIN_VALUES, SCORE_LIMIT, activity_of, atr14, calc_stat_limits, cut_to_window, score_signals,   # noqa: E402
                  support_resistance, usual_volume)

# The situation (the user, 23/12/2026): what is happening and in which direction. Four pictures at a price zone and two
# without one, each with its own ten points: distance to support or resistance 0-3, move of five days 0-3, volume up to 2
# (falling volume takes up to 2 away), what came before 0-2. Points say how complete the picture is, no chance of a gain.
SITUATIONS = {'turn at support': 1, 'breakout': 1, 'strong rise': 1,
              'turn at resistance': -1, 'fall below support': -1, 'sharp fall': -1}
SITUATION_POINTS = 8          # a picture at a zone is shown from here on
SITUATION_BREAK_DAYS = 5      # breakout: the zone as it was before the five days of the move
SITUATION_TURN_DAYS = 10      # turn: the low (high) of the last ten days, the zone as it was before them


def earlier_zones(df):
    """support_resistance() of the long history as it was 5 and 10 values ago, for situation(): a zone the price has
    just passed or touched must not be drawn with the days of that move."""
    return support_resistance(df.iloc[:-SITUATION_BREAK_DAYS]), support_resistance(df.iloc[:-SITUATION_TURN_DAYS])


def situation(df, sr_zones=None, earlier=None):
    """The situation of the last day as a dict (name, points, direction, distance) or None. df: the 100 values;
    sr_zones: support_resistance() of today; earlier: earlier_zones() of the same long history.
    - A picture at a zone with SITUATION_POINTS or more is shown on every day, the one with the most points. It comes
      first: on a turn at support the RSI and the 7-day average are still low, so the figures alone would say "down".
    - Without one, a day with Chart Activity above SCORE_LIMIT is a "strong rise" or a "sharp fall".
    No picture contradicts the last five days: an upward one needs a rising 5-day line (ROC5 above 0), a downward one a
    falling one. A small fall after large ones ranks high, but it is no rise.
    Distances are measured in average daily ranges (ATR14) from the near edge of a zone: 3 % is far for a calm asset
    and an ordinary day for a restless one. The text gives them in %."""
    if len(df) < ACTIVITY_MIN_VALUES:
        return None
    activity, direction = activity_of(df)
    signals, _ = score_signals(df)   # places among the last 100 values: -3 to +3, the outer 30, 20 and 10 %
    day_range, wicks = atr14(df)
    if not day_range:   # an unchanged price
        return None
    price = float(df['Price'].iloc[-1])
    turn = slice(-SITUATION_TURN_DAYS, None)
    low = float(df['PriceLow' if wicks else 'Price'].iloc[turn].min())     # crypto: closes only
    high = float(df['PriceHigh' if wicks else 'Price'].iloc[turn].max())
    move, level, heavy = signals['ROC5'], signals['SMA7'], signals['VMA7'] > 0
    five_days = float(df['ROC5'].iloc[-1])
    volume = max(-2, min(2, signals['VROC5']))
    (above5, below5), (above10, below10) = earlier if earlier else ((None, None), (None, None))

    def picture(name, distance, before, text):
        points = distance + max(0, move * SITUATIONS[name]) + volume + before
        return {'name': name, 'points': max(0, points), 'direction': SITUATIONS[name], 'distance': text}

    def apart(one, other):
        return f"{abs(one / other - 1) * 100:.1f}%"

    def touched(extreme, zone):   # 3: inside the zone, 2: within half a daily range of it
        if zone['low'] <= extreme <= zone['high']:
            return 3
        return 2 if zone['low'] - day_range / 2 <= extreme <= zone['high'] + day_range / 2 else 0

    def rsi_was(sign):   # the RSI among its lowest (1) or highest (-1) 20 % on one of the last ten days
        return any(calc_stat_limits(df.iloc[:len(df) - back], 'RSI14', invert=True)[0] * sign >= 2
                   for back in range(SITUATION_TURN_DAYS))

    found = []
    if move > 0 and five_days > 0:
        if below10 and price > below10['high'] and touched(low, below10):
            found.append(picture('turn at support', touched(low, below10), rsi_was(1) + (level < 0),
                                 f"{apart(price, below10['high'])} above support"))
        if above5 and price > above5['high']:
            found.append(picture('breakout', 3 if price > above5['high'] + day_range / 2 else 2, (level > 0) + heavy,
                                 f"{apart(price, above5['high'])} above resistance"))
    elif move < 0 and five_days < 0:
        if above10 and price < above10['low'] and touched(high, above10):
            found.append(picture('turn at resistance', touched(high, above10), rsi_was(-1) + (level > 0),
                                 f"{apart(price, above10['low'])} below resistance"))
        if below5 and price < below5['low']:
            found.append(picture('fall below support', 3 if price < below5['low'] - day_range / 2 else 2,
                                 (level < 0) + heavy, f"{apart(price, below5['low'])} below support"))
    found = [one for one in found if one['points'] >= SITUATION_POINTS]
    if found:
        return max(found, key=lambda one: one['points'])
    if activity <= SCORE_LIMIT or direction * five_days <= 0:
        return None
    # no picture at a zone: the more room up to the next zone ahead, the more points
    kind = 'resistance' if direction > 0 else 'support'
    ahead = sr_zones[0 if direction > 0 else 1] if sr_zones else None
    if ahead:
        edge = ahead['low'] if direction > 0 else ahead['high']
        room = abs(edge - price) / day_range
        distance = 3 if room > 2 else 2 if room > 1 else 1 if room > 0.5 else 0
        text = f"{'room' if room > 1 else 'close'} to {kind} ({'+' if direction > 0 else '−'}{apart(edge, price)})"
    elif sr_zones:
        distance, text = 3, f"no {kind} {'above' if direction > 0 else 'below'}"
    else:   # the zones are not known here
        distance, text = 0, ''
    return picture('strong rise' if direction > 0 else 'sharp fall', distance, (level * direction > 0) + heavy, text)


# Further situations from the books (the user, 23/12/2026; rules and sources: docs/dev/backtesting.md "Further situations
# from the books"), looked for only when none of the six above fits. They describe the day, have no points and start no
# alarm. direction 0: undecided (a pattern that is only forming, a record volume, a narrow range).
FAILED_DAYS = 5          # failed breakout, support regained: one of the five closes before today was beyond the zone
FRESH_PATTERN = 5        # a completed pattern is a situation for five days
GAP_RANGE = 0.5          # a gap counts from half an average daily range on ...
GAP_VOLUME = 1.5         # ... and on 1.5 times the usual volume
YEAR_VALUES = 250        # 52 weeks
YEAR_PAUSE = 20          # new 52-week high (low): the last one at least 20 days ago
OLD_ZONE_DAYS = 30       # back at the old resistance (support): the zone as it was 30 days ago
NARROW_DAYS = 125        # the narrowest Bollinger bands of about six months


def other_situation(history, pattern=None):
    """One of the further situations of the last day (name, points None, direction, distance, kind) or None: the first
    that fits, events before states. history: the long history with its indicators; pattern: chart_pattern() of it."""
    if len(history) < ACTIVITY_MIN_VALUES:
        return None
    day_range, wicks = atr14(history)
    if not day_range:
        return None
    closes = history['Price'].to_numpy(float)
    price, before = closes[-1], closes[:-1]

    def result(kind, name, direction, distance=''):
        return {'name': name, 'points': None, 'direction': direction, 'distance': distance, 'kind': kind}

    def apart(level):   # "1.8%" above or below it; "just" above it instead of "0.0%"
        share = f"{abs(price / level - 1) * 100:.1f}%"
        return 'just' if share == '0.0%' else share

    neckline = None
    if pattern:
        up = not pattern['top']
        side = 'above' if price > pattern['neck_now'] else 'below'
        neckline = f"{apart(pattern['neck_now'])} {side} the neckline"
        if pattern['status'] == 'breakout' and pattern['at'][0] < FRESH_PATTERN and (side == 'above') == up:
            return result('pattern completed', f"{pattern['name'].lower()} completed", 1 if up else -1, neckline)

    # back on the near side of a zone after a close beyond it (Wyckoff: upthrust and spring)
    above, below = support_resistance(history.iloc[:-SITUATION_TURN_DAYS])
    if above and before[-FAILED_DAYS:].max() > above['high'] and price < above['low']:
        return result('failed breakout', 'failed breakout', -1, f"{apart(above['low'])} below resistance")
    if below and before[-FAILED_DAYS:].min() < below['low'] and price > below['high']:
        return result('support regained', 'support regained', 1, f"{apart(below['high'])} above support")

    # the volume of the day as a multiple of the usual one (the axis of the chart); None: unknown or not usable
    volumes = history['Volume'].tail(100) if 'Volume' in history else pd.Series(dtype=float)
    usual = usual_volume(volumes)
    usable = usual and 'VMA7' in history and math.isfinite(history['VMA7'].iloc[-1]) and math.isfinite(volumes.iloc[-1])
    times = volumes.iloc[-1] / usual if usable else None

    if wicks and times and times >= GAP_VOLUME:   # crypto has no daily high and low, and no closed market
        usual_range = atr14(history.iloc[:-1])[0]
        high, low = (history[column].to_numpy(float) for column in ('PriceHigh', 'PriceLow'))
        paid = float(history['Dividend'].iloc[-1]) if 'Dividend' in history else 0.0
        floor = low[-2] - (paid if math.isfinite(paid) else 0.0)   # on the ex-date the price falls by the dividend
        if usual_range and low[-1] - high[-2] >= GAP_RANGE * usual_range:
            return result('gap up', 'gap up', 1, f"{(low[-1] / high[-2] - 1) * 100:.1f}% on {times:.1f}x the usual volume")
        if usual_range and floor - high[-1] >= GAP_RANGE * usual_range:
            return result('gap down', 'gap down', -1, f"{(1 - high[-1] / floor) * 100:.1f}% on {times:.1f}x the usual volume")

    if len(closes) >= YEAR_VALUES:
        year = closes[-YEAR_VALUES:-1]
        since_high, since_low = (len(year) - int(np.flatnonzero(year == level)[-1]) for level in (year.max(), year.min()))
        if price > year.max() and since_high >= YEAR_PAUSE:
            return result('52-week high', 'new 52-week high', 1, f"the first in {since_high} days")
        if price < year.min() and since_low >= YEAR_PAUSE:
            return result('52-week low', 'new 52-week low', -1, f"the first in {since_low} days")

    if times and volumes.iloc[-1] > volumes.iloc[:-1].max():
        return result('record volume', 'record volume', 0, f"{times:.1f}x the usual, the most in 100 days")

    # back at a level the price has passed within the last 30 days (throwback, pullback)
    above, below = support_resistance(history.iloc[:-OLD_ZONE_DAYS])
    since = closes[-OLD_ZONE_DAYS:]
    if above and since.max() >= above['high'] + day_range and above['low'] <= price <= above['high'] + day_range / 2 \
            and since[int(np.argmax(since > above['high'])):].min() >= above['low']:
        return result('old resistance', 'back at the old resistance', 0,
                      f"{apart(above['high'])} above it" if price > above['high'] else 'in its price area')
    if below and since.min() <= below['low'] - day_range and below['low'] - day_range / 2 <= price <= below['high'] \
            and since[int(np.argmax(since < below['low'])):].max() <= below['high']:
        return result('old support', 'back at the old support', 0,
                      f"{apart(below['low'])} below it" if price < below['low'] else 'in its price area')

    if pattern and pattern['status'] == 'forming':
        return result('pattern forming', f"{pattern['name'].lower()} forming", 0, neckline)

    if 'BB_Upper' in history:
        width = ((history['BB_Upper'] - history['BB_Lower']) / history['BB_Mid']).tail(NARROW_DAYS).to_numpy(float)
        if len(width) == NARROW_DAYS and np.isfinite(width).all() and width[-1] < width[:-1].min():
            return result('narrow range', 'narrow price range', 0, 'the narrowest in 6 months')
    return None


def find_situation(history, pattern=None):
    """The situation of the last day from the long history with its indicators, {} without one; pattern: its
    chart_pattern(). The six with points come first, then other_situation(). It stands in the message, the evening table
    and the Guide request and starts no alarm (the user, 23/12/2026: Chart Activity triggers, the user looks at the
    situation to judge the day)."""
    return (situation(cut_to_window(history), support_resistance(history), earlier_zones(history))
            or other_situation(history, pattern) or {})


def situation_text(found):
    """The situation in a message: "breakout, 10 of 10, 1.8% above resistance", "gap up, 3.2% on 2.4x the usual volume";
    without one the words of the user (23/12/2026: the line always stands there)."""
    if not found:
        return 'no situation detected'
    points = f"{found['points']} of 10" if found['points'] is not None else ''
    return ', '.join(part for part in (found['name'], points, found['distance']) if part)
