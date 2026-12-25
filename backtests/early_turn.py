"""K2 and K3 of "Falls from the high and the early turn at a support" (docs/dev/backtesting.md, 25/12/2026): what becomes of the support
zone an early stage of the turn (No. 7) started from, and is the purchase after the early stage better than after the complete turn?
Needs the evenings of phase_signals.py. Run: python backtests/early_turn.py"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_signals as ps   # noqa: E402
from phase_signals import func   # noqa: E402

AGAIN, DAYS, COSTS = 10, 60, 0.002     # days without the early stage before a new one, longest holding time, both ways
SOURCES = {}


def zone_of(loaded):
    """(share, near edge, far edge, price at which it is complete) of the early stage of the turn at a support, as func.early_stages."""
    closes, highs, lows = (loaded[c].to_numpy(float) for c in ('Price', 'PriceHigh', 'PriceLow'))
    before = np.r_[closes[0], closes[:-1]]
    ranges = pd.Series(np.maximum(highs, before) - np.minimum(lows, before)).rolling(14, min_periods=1).mean().to_numpy()
    last, best = len(closes) - 1, None
    prices = loaded[['Price', 'PriceHigh', 'PriceLow']]
    for touched in range(last, max(last - func.TURN_DAYS_BACK, 20) - 1, -1):
        zone = func.situation_zones(prices.iloc[:touched])[1]
        if not zone:
            continue
        near, far = zone['high'], zone['low']
        away = closes - near
        if (lows[touched] - near <= ranges[touched] / 4 and (closes[touched:] - far).min() >= 0
                and away[touched - 20:touched].max() >= func.TURN_BEFORE * ranges[touched] and away[touched:].max() < func.TURN_RANGE * ranges[last]):
            share = (closes[-1] - near) / (func.TURN_RANGE * ranges[last])
            if 0 < share < 1 and (best is None or share > best[0]):
                best = (share, near, far, near + func.TURN_RANGE * ranges[last])
    return best


def trade(rows, start, far, entry_close, stop):
    """(result in R, return in %, stopped, days) of a purchase at the open after evening `start`; far: the edge in the euro of each day."""
    opens, closes = rows['PriceOpen'].to_numpy(float), rows['Price'].to_numpy(float)
    if start + 1 + DAYS >= len(closes):
        return None
    entry, risk = opens[start + 1], (entry_close - stop) / entry_close
    end, price, stopped = start + 1 + DAYS, closes[start + 1 + DAYS], False
    for day in range(start + 1, start + 1 + DAYS):
        if far[day] < 0:
            end, price, stopped = day + 1, opens[day + 1], True
            break
    gain = price / entry - 1 - COSTS
    return gain / risk, gain * 100, stopped, end - start - 1


def asset(item):
    kind, path = item
    days = pd.read_pickle(path)
    if days.empty:   # a listing younger than the coin-flip years
        return [], 0
    universe, ticker = days['universe'].iloc[0], days['asset'].iloc[0]
    if universe not in SOURCES:
        SOURCES[universe] = ps.prices(universe)
    data, _, rows = ps.frames(SOURCES[universe][ticker], kind)
    closes, highs, lows = (data[c].to_numpy(float) for c in ('Price', 'PriceHigh', 'PriceLow'))
    before = np.r_[closes[0], closes[:-1]]
    ranges = pd.Series(np.maximum(highs, before) - np.minimum(lows, before)).rolling(14, min_periods=1).mean().to_numpy()
    early = {row.t: next(one[4] for one in row.situations if one[0] == 7 and one[2] == 'early stage')
             for row in days.itertuples() if any(one[0] == 7 and one[2] == 'early stage' for one in row.situations)}
    full = {row.t for row in days.itertuples() if any(one[0] == 7 and one[2] == 'turn' and one[5] == 0 for one in row.situations)}
    found, last, wrong = [], -99, 0
    for t in sorted(early):
        new, last = t - last > AGAIN, t
        if not new:
            continue
        zone = zone_of(func.indicators_long(data.iloc[max(0, t - ps.LOADED + 1):t + 1].reset_index(drop=True)).reset_index(drop=True))   # the history as the program cuts it
        if zone is None or int(100 * zone[0]) != early[t]:
            wrong += 1
            continue
        _, near, far, complete = zone
        if t + 2 * DAYS + 2 >= len(closes):
            continue
        done = next((d for d in range(t + 1, t + DAYS + 1) if closes[d] >= near + func.TURN_RANGE * ranges[d - 1]), 9999)
        broken = next((d for d in range(t + 1, t + DAYS + 1) if closes[d] < far), 9999)
        side = closes - far
        sooner = trade(rows, t, side, closes[t], far)
        later = trade(rows, done, side, closes[done], far) if done < broken else (0.0, 0.0, False, 0)
        if sooner is None or later is None:
            continue
        found.append({'kind': kind, 'universe': universe, 'asset': ticker, 'date': data['Date'].iloc[t], 't': t,
                      'fall': 100 * (1 - closes[t] / closes[max(0, t - 249):t + 1].max()), 'done': done - t, 'broken': broken - t,
                      'distance': (closes[t] - far) / (complete - far), 'risk': 100 * (closes[t] - far) / closes[t],
                      'risk_later': 100 * (closes[done] - far) / closes[done] if done < broken else np.nan, 'program': done in full,
                      'dearer': 100 * (closes[done] / closes[t] - 1) if done < broken else np.nan,
                      'R1': sooner[0], 'pct1': sooner[1], 'stop1': sooner[2], 'R2': later[0], 'pct2': later[1], 'stop2': later[2]})
    return found, wrong


def interval(cases, column, seed=1, draws=3000):
    """Mean of the weekly means and its 95 % interval, blocks of 13 calendar weeks."""
    weeks = cases.groupby('week')[column].mean()
    line = weeks.reindex(range(weeks.index.min(), weeks.index.max() + 1)).to_numpy()
    size, rng = len(line), np.random.default_rng(seed)
    starts = rng.integers(0, size, (draws, -(-size // 13)))
    index = ((starts[:, :, None] + np.arange(13)) % size).reshape(draws, -1)[:, :size]
    return weeks.mean(), *np.nanpercentile(np.nanmean(line[index], axis=1), [2.5, 97.5])


if __name__ == '__main__':
    kinds = ('real', 'coin', 'coin2', 'coin3', 'coin4')
    items = [(kind, os.path.join(ps.RESULTS, f'days_{kind}', name)) for kind in kinds for name in sorted(os.listdir(os.path.join(ps.RESULTS, f'days_{kind}')))]
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(asset, items, chunksize=4))
    cases = pd.DataFrame([row for found, _ in results for row in found])
    print('zones', len(cases), 'not found again', sum(wrong for _, wrong in results))
    cases['date'] = pd.to_datetime(cases['date'])
    cases['week'] = (cases['date'] - pd.Timestamp('2016-01-04')).dt.days // 7
    main, search, late = cases['universe'] != 'fresh_fx', cases['date'] <= '2021-09-30', cases['date'] >= '2022-01-03'
    cases['part'] = np.select([main & search, main & late, ~main & late], ['search', 'later', 'fresh_fx later'], 'none')
    cases.to_pickle(os.path.join(ps.HERE, 'results', 'early_turn.pkl'))
    print('\nK2: what becomes of the zone (%)')
    for deep in (0, 20):
        for kind, part in [('real', 'search'), ('real', 'later'), ('real', 'fresh_fx later')] + [(k, 'search') for k in kinds[1:]]:
            one = cases[(cases['kind'] == kind) & (cases['part'] == part) & (cases['fall'] >= deep)]
            decided = one[(one['done'] < 9000) | (one['broken'] < 9000)]
            first = decided['done'] < decided['broken']
            shares = [f"{limit} days: complete {100 * ((one['done'] <= limit) & (one['done'] < one['broken'])).mean():.0f}, broken {100 * ((one['broken'] <= limit) & (one['broken'] < one['done'])).mean():.0f}"
                      for limit in (10, 20)]
            print(f"fall >= {deep:2} {kind:6} {part:15} n {len(one):4}, {', '.join(shares)}; first complete {100 * first.mean():.1f}, by distance {100 * decided['distance'].mean():.1f};",
                  f"days to complete {one.loc[one['done'] < one['broken'], 'done'].median():.0f}, dearer {one['dearer'].median():.1f} %, risk {one['risk'].median():.1f} / {one['risk_later'].median():.1f} %,",
                  f"in the program too {100 * one.loc[one['done'] < one['broken'], 'program'].mean():.0f}")
    print('\nK3: early minus late, in units of the planned loss')
    cases['more'], cases['more_pct'] = cases['R1'] - cases['R2'], cases['pct1'] - cases['pct2']
    for deep in (0, 20):
        for kind, part in [('real', 'search'), ('real', 'later'), ('real', 'fresh_fx later')] + [(k, 'search') for k in kinds[1:]]:
            one = cases[(cases['kind'] == kind) & (cases['part'] == part) & (cases['fall'] >= deep)]
            mean, low, high = interval(one, 'more')
            bought = one[one['done'] < one['broken']]
            print(f"fall >= {deep:2} {kind:6} {part:15} zones {len(one):4} weeks {one['week'].nunique():3}: early {one['R1'].mean():+.2f} R, late {one['R2'].mean():+.2f} R, by weeks {mean:+.2f} [{low:+.2f}, {high:+.2f}];",
                  f"stopped {100 * one['stop1'].mean():.0f} / {100 * bought['stop2'].mean():.0f} %, mean loss of the stopped {one.loc[one['stop1'], 'R1'].mean():.2f} / {bought.loc[bought['stop2'], 'R2'].mean():.2f} R,",
                  f"in % {one['pct1'].mean():+.1f} / {bought['pct2'].mean():+.1f}, without the best 5 % {one['more'].sort_values().iloc[:int(len(one) * .95)].mean():+.2f}")
