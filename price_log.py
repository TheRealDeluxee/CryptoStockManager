"""Measurement of the daily prices for four weeks (config.ini [beta] pricecheck = yes): how often is a price odd, and how often
does a provider correct one later? It only writes down what it sees. No calculation, no alarm, no message and no request to a
provider depends on it, and an error in here never reaches the analysis.

func.get_stock and func.get_crypto hand over the finished daily closes they have loaded anyway, func.crypto_day_range the factor
between CoinGecko and Binance. Found things go to price_log.csv, one line each:
- jump: a close JUMP % or more away from the one before; "near factor 100" when it looks like a wrong unit or a split;
- jump back: the close after a jump is where the price was before it;
- same close: SAME_DAYS closes in a row are equal;
- corrected: a close is not the one CaSa saw first. "all days" when every stored day changed by the same factor: a split or a new
  adjustment, no single wrong price;
- day gone, day added: a day the provider took back or delivered later;
- old: no new close for OLD_DAYS calendar days;
- other source: CoinGecko and Binance moved apart on one day (OTHER_SOURCE %).
price_log.json holds the closes seen first (KEEP_DAYS) and how many were looked at. After DAYS days nothing more is written."""
import csv
import io
import json
import os
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

LOG_PATH, STATE_PATH = 'price_log.csv', 'price_log.json'
DAYS, KEEP_DAYS, MAX_ROWS = 28, 30, 5000
JUMP = {'stock': 20.0, 'crypto': 25.0}   # % from one close to the next
FACTORS = (100, 10, 5, 4, 3, 2)          # pence and pounds, splits
SAME_DAYS, BACK, CHANGED, OTHER_SOURCE = 3, 0.05, 1e-4, 3.0
OLD_DAYS = {'stock': 6, 'crypto': 2}
FIELDS = ['found', 'type', 'symbol', 'day', 'check', 'before', 'value', 'detail']

enabled = False      # set at the start from config.ini
report = print       # func.log_print, set by func
_told = set()        # problems of the measurement itself: once each in the log


def _tell(key, text):
    if key not in _told:
        _told.add(key)
        report(f"Price check: {text}", 'WARN')


def _write(path, text):
    """A complete new file first, then replaced: never a half-written one."""
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=os.path.dirname(os.path.abspath(path)), suffix='.tmp',
                                     delete=False, newline='') as file:
        file.write(text)
    try:
        os.replace(file.name, path)
    finally:
        if os.path.exists(file.name):
            os.remove(file.name)


def _state(now):
    if not os.path.exists(STATE_PATH):
        return {'start': f'{now:%Y-%m-%d}', 'checked': {}, 'closes': {}, 'old': {}, 'other': {}}
    with open(STATE_PATH, encoding='utf-8') as file:
        state = json.load(file)
    datetime.strptime(state['start'], '%Y-%m-%d')
    if not all(isinstance(state[key], dict) for key in ('checked', 'closes', 'old', 'other')):
        raise ValueError('not the file of the price check')
    return state


def _append(rows):
    text = ''
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, encoding='utf-8', newline='') as file:
            text = file.read()
        if text and not text.endswith('\n'):
            text += '\n'
    room = MAX_ROWS - text.count('\n')
    if len(rows) > room:
        _tell('full', f'{LOG_PATH} is full ({MAX_ROWS} lines), nothing more is added')
        rows = rows[:max(room, 0)]
    if not rows:
        return
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=';', lineterminator='\n')
    if not text:
        writer.writerow(FIELDS)
    writer.writerows(rows)
    _write(LOG_PATH, text + buffer.getvalue())


def _number(value):
    return f'{value:.6g}'


def jump_detail(ratio):
    """'near factor 10' for a ratio of 10 or 1/10 (within 3 %), otherwise the change in %."""
    size = max(ratio, 1 / ratio)
    near = next((factor for factor in FACTORS if abs(size / factor - 1) <= 0.03), None)
    return f'{(ratio - 1) * 100:+.1f} %' + (f', near factor {near}' if near else '')


def compare(first, now):
    """What changed in the closes seen first (day -> close) against those of now: [(day, check, before, value, detail)]."""
    if not first or not now:
        return []
    common, start = sorted(set(first) & set(now)), min(now)
    found = [(day, 'day gone', first[day], None, '') for day in sorted(set(first) - set(now)) if start < day < max(now)]
    found += [(day, 'day added', None, now[day], '') for day in sorted(set(now) - set(first)) if min(first) < day < max(first)]
    ratios = np.array([now[day] / first[day] for day in common])
    changed = np.abs(ratios - 1) > CHANGED
    if len(common) >= 3 and changed.all() and np.ptp(ratios) <= 1e-3 * ratios.mean():
        return found + [(common[-1], 'corrected', first[common[-1]], now[common[-1]],
                         f'all days, factor {_number(float(ratios.mean()))}')]
    return found + [(day, 'corrected', first[day], now[day], jump_detail(ratio))
                    for day, ratio, new in zip(common, ratios, changed) if new]


def look(kind, days, closes, new):
    """The odd ones among the closes whose day is in `new`: [(day, check, before, value, detail)]."""
    found = []
    for i, day in enumerate(days):
        if day not in new or i == 0:
            continue
        ratio = closes[i] / closes[i - 1]
        if abs(ratio - 1) * 100 >= JUMP[kind]:
            back = i > 1 and abs(closes[i - 1] / closes[i - 2] - 1) * 100 >= JUMP[kind] and abs(closes[i] / closes[i - 2] - 1) <= BACK
            found.append((day, 'jump back' if back else 'jump', closes[i - 1], closes[i], jump_detail(ratio)))
        run = 1
        while i - run >= 0 and closes[i - run] == closes[i]:
            run += 1
        if run >= SAME_DAYS:
            found.append((day, 'same close', closes[i - 1], closes[i], f'{run} days'))
    return found


def _safely(step):
    """Runs a step of the measurement: whatever goes wrong is told once in the log and never reaches the caller."""
    try:
        step()
    except Exception as error:
        _tell(type(error).__name__, f'not possible ({str(error).strip()[:120]}). The analysis is not affected.')


def _running(state, now):
    if (now - datetime.strptime(state['start'], '%Y-%m-%d')).days < DAYS:
        return True
    _tell('end', f'the {DAYS} days are over, nothing more is written. The result is in {LOG_PATH}.')
    return False


def observe(kind, symbol, df, column, provisional=False, now=None):
    """The daily closes of one asset as loaded (oldest first), without the running day. Changes nothing in df."""
    if not enabled:
        return

    def step():
        moment = now or datetime.now()
        state = _state(moment)
        if not _running(state, moment):
            return
        part = df.iloc[:-1] if provisional else df
        part = part[[*dict.fromkeys(('Date', column))]].dropna().tail(KEEP_DAYS)
        days = [f'{pd.Timestamp(day):%Y-%m-%d}' for day in part['Date']]
        closes = [float(value) for value in part[column]]
        if not days or min(closes) <= 0:
            return
        key, latest = f'{kind}|{symbol}', dict(zip(days, closes))
        first = {day: value for day, value in state['closes'].get(key, {}).items() if day >= days[0]}
        new = {day for day in days if day > max(first)} if first else set(days[-5:])
        found = compare(first, latest) + look(kind, days, closes, new)
        age = (moment - datetime.strptime(days[-1], '%Y-%m-%d')).days
        if age >= OLD_DAYS[kind] and state['old'].get(key) != days[-1]:
            state['old'][key] = days[-1]
            found.append((days[-1], 'old', None, closes[-1], f'{age} days'))
        if not found and latest == first:
            return
        _append([[f'{moment:%Y-%m-%d %H:%M}', kind, symbol, day, check, '' if before is None else _number(before),
                  '' if value is None else _number(value), detail] for day, check, before, value, detail in found])
        state['checked'][kind] = state['checked'].get(kind, 0) + len(new)
        state['closes'][key] = latest   # what was told is known from now on: a second correction is told again
        _write(STATE_PATH, json.dumps(state))
    _safely(step)


def observe_factor(symbol, dates, factor, now=None):
    """Crypto: CoinGecko's close / Binance's close of the same days. The level is the currency of the pair; one day away from
    the days around it means that the two sources do not agree on that day."""
    if not enabled:
        return

    def step():
        moment = now or datetime.now()
        state = _state(moment)
        if not _running(state, moment):
            return
        series = pd.Series(np.asarray(factor, float), index=[f'{pd.Timestamp(day):%Y-%m-%d}' for day in dates]).dropna()
        series = series[series.index < f'{moment:%Y-%m-%d}'].tail(KEEP_DAYS)   # the running day has no close yet
        away = (series / series.rolling(7, center=True, min_periods=3).median() - 1) * 100
        known = state['other'].get(symbol, [])
        found = [day for day in series.index if abs(away[day]) >= OTHER_SOURCE and day not in known]
        if not found:
            return
        _append([[f'{moment:%Y-%m-%d %H:%M}', 'crypto', symbol, day, 'other source', '', '',
                  f'CoinGecko {away[day]:+.1f} % against Binance'] for day in found])
        state['other'][symbol] = (known + found)[-KEEP_DAYS:]
        _write(STATE_PATH, json.dumps(state))
    _safely(step)
