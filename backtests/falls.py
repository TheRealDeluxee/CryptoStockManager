"""K4 to K6 of "Falls from the high and the early turn at a support" (docs/dev/backtesting.md, 25/12/2026): the depth of a fall as a hint
of risk, the own history of falls as a forecast of the recovery, and what wrong lows change. Run: python backtests/falls.py <prices from 2010>"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_signals as ps   # noqa: E402
from early_turn import interval   # noqa: E402
import data_quality as dq   # noqa: E402

PARTS = ['search', 'later', 'fresh_fx later']


def part_of(universe, date):
    main = universe != 'fresh_fx'
    return np.select([main & (date <= '2021-09-30'), main & (date >= '2022-01-03'), ~main & (date >= '2022-01-03')], PARTS, 'none')


def days_with_risk(item):
    universe, ticker, df = item
    rows = ps.clean(df)
    close, low, high, opening = (rows[c].to_numpy(float) for c in ('Price', 'PriceLow', 'PriceHigh', 'PriceOpen'))
    body = np.fmin(opening, close)
    low = np.where(low < body / dq.WICK_SPIKE, body, low)          # as data_quality.check_prices
    before = np.r_[close[0], close[:-1]]
    ranges = pd.Series(np.maximum(high, before) - np.minimum(low, before)).rolling(14).mean().to_numpy()
    top = pd.Series(close).rolling(250).max().to_numpy()
    found = []
    for t in range(ps.START, len(close) - 61):
        entry = opening[t + 1]
        found.append((universe, ticker, rows['Date'].iloc[t], t, 100 * (1 - close[t] / top[t]), 100 * ranges[t] / close[t],
                      100 * (low[t + 1:t + 61].min() / entry - 1), 100 * (high[t + 1:t + 61].max() / entry - 1)))
    return found


def risk():
    items, seen = [], set()
    for universe in ps.UNIVERSES:
        for ticker, df in ps.prices(universe).items():
            if ticker not in seen and {'PriceLow', 'PriceHigh', 'PriceOpen'} <= set(df) and len(ps.clean(df)) > ps.START + 150:
                seen.add(ticker)
                items.append((universe, ticker, df))
    with ProcessPoolExecutor(8) as pool:
        days = pd.DataFrame([row for rows in pool.map(days_with_risk, items, chunksize=4) for row in rows],
                            columns='universe asset date t fall atr low high'.split())
    days['date'] = pd.to_datetime(days['date']).dt.normalize()
    days['part'] = part_of(days['universe'], days['date'])
    days['week'] = (days['date'] - pd.Timestamp('2016-01-04')).dt.days // 7
    days['fifth'] = days.groupby(['part', 'date'])['atr'].transform(lambda v: np.ceil(v.rank(pct=True) * 5))
    days['falls'], days['rises'] = 100.0 * (days['low'] <= -10), 100.0 * (days['high'] >= 10)
    days['deep'] = days['fall'] >= 20
    print('K4: every 60th evening of a stock; share with a further fall of 10 % (rise of 10 %) within 60 days')
    for part in PARTS:
        one = days[(days['part'] == part) & (days['t'] % 60 == days['asset'].map(lambda a: sum(map(ord, a)) % 60))].copy()
        normal = days[(days['part'] == part) & ~days['deep']].groupby(['date', 'fifth'])[['falls', 'rises']].agg(['mean', 'size'])
        cases = one[one['deep']].copy()
        key = pd.MultiIndex.from_frame(cases[['date', 'fifth']])
        for column in ('falls', 'rises'):
            other = normal[column].reindex(key)
            cases[column + ' more'] = np.where(other['size'].to_numpy() >= 3, cases[column].to_numpy() - other['mean'].to_numpy(), np.nan)
        plain = {c: cases[c].mean() - one.loc[~one['deep'], c].mean() for c in ('falls', 'rises')}
        cases = cases.dropna(subset=['falls more'])
        text = [f"{c}: deep {cases[c].mean():.0f} %, others {one.loc[~one['deep'], c].mean():.0f} % (plain {plain[c]:+.0f}), same day and same daily range {m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                for c in ('falls', 'rises') for m, lo, hi in [interval(cases, c + ' more')]]
        print(f"  {part:15} deep cases {len(cases):4} weeks {cases['week'].nunique():3}; " + '; '.join(text))
        shares = one.groupby('fifth')['falls'].mean().round(0).astype(int).tolist()
        print(f"      by daily range alone, lowest to highest fifth: further fall of 10 % in {shares} %")


def falls_of(item):
    """Every fall from the record close: the evenings it first reached 10, 20, 30 %, and the days until the old high came back."""
    ticker, dates, close = item
    top, start, found, reached = close[0], 0, [], {}
    for i, price in enumerate(close):
        if price >= top:
            found += [(ticker, depth, day, i, i - day) for depth, day in reached.items()]
            top, start, reached = price, i, {}
        for depth in (10, 20, 30):
            if depth not in reached and price <= top * (1 - depth / 100):
                reached[depth] = i
    found += [(ticker, depth, day, None, len(close) - 1 - day) for depth, day in reached.items()]
    return [(t, depth, dates[day], None if end is None else dates[end], wait) for t, depth, day, end, wait in found]


def history(folder):
    import glob
    frames = []
    for path in glob.glob(os.path.join(folder, '**', 'prices_from_2010_*.csv.gz'), recursive=True):
        df = pd.read_csv(path, usecols=['ticker', 'date', 'close_eur'], keep_default_na=False, na_values=[''])
        df['universe'] = os.path.basename(path)[17:-7]
        frames.append(df[~(df['ticker'].str.endswith('.T') & (df['date'] == '2016-10-27')) & (df['ticker'] != 'CPG.L')])
    prices = pd.concat(frames).dropna().sort_values(['ticker', 'date'])
    lists = prices.groupby('ticker')['universe'].first()
    rows = [row for ticker, one in prices.groupby('ticker') for row in falls_of((ticker, one['date'].to_numpy(), one['close_eur'].to_numpy(float)))]
    falls = pd.DataFrame(rows, columns='asset depth date end wait'.split())
    falls['date'], falls['end'] = pd.to_datetime(falls['date']), pd.to_datetime(falls['end'])
    falls['universe'] = falls['asset'].map(lists)
    falls['back'] = np.where(falls['end'].notna(), falls['wait'] <= 250, np.where(falls['wait'] >= 250, False, np.nan)).astype(float)
    year = pd.Timedelta(days=365)        # 250 trading days: only then the answer of an earlier fall is known for sure
    out = []
    for row in falls[falls['back'].notna()].itertuples():
        known = falls[(falls['depth'] == row.depth) & falls['back'].notna()
                      & ((falls['date'] <= row.date - year) | ((falls['end'] < row.date) & (falls['back'] == 1)))]
        ripe = known[known['date'] <= row.date - year]      # no early successes alone: they would tilt the share up
        own = ripe[ripe['asset'] == row.asset]
        if len(ripe) >= 50 and len(own) >= 5:
            out.append((row.asset, row.universe, row.date, row.depth, row.back, ripe['back'].mean(), own['back'].mean(), len(own)))
    cases = pd.DataFrame(out, columns='asset universe date depth back all own count'.split())
    cases['mean'] = (cases['all'] + cases['own']) / 2
    cases['part'] = part_of(cases['universe'], cases['date'])
    cases['week'] = (cases['date'] - pd.Timestamp('2010-01-04')).dt.days // 7
    print('\nK5: back at the old high within 250 days? Brier score (smaller is better), all falls of 10, 20, 30 % with at least five own earlier ones')
    print('  falls in all', falls.groupby('depth').size().to_dict(), 'back within 250 days',
          (100 * falls.groupby('depth')['back'].mean()).round(0).to_dict(), 'cases of a stock before, median', cases['count'].median())
    for part in PARTS:
        one = cases[cases['part'] == part].copy()
        if len(one) < 20:
            print(f'  {part}: only {len(one)} cases')
            continue
        score = {name: ((one[name] - one['back']) ** 2).mean() for name in ('all', 'own', 'mean')}
        one['better'] = (one['all'] - one['back']) ** 2 - (one['mean'] - one['back']) ** 2
        m, lo, hi = interval(one, 'better')
        print(f"  {part:15} {len(one):4} cases by depth {one.groupby('depth').size().to_dict()}, back {100 * one['back'].mean():.0f} %: all stocks {score['all']:.4f}, own {score['own']:.4f} "
              f"({100 * (1 - score['own'] / score['all']):+.0f} %), mean of both {score['mean']:.4f} ({100 * (1 - score['mean'] / score['all']):+.0f} %), difference by weeks {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def wrong_lows():
    print('\nK6: lows below half of the body')
    for universe in ps.UNIVERSES:
        for ticker, df in ps.prices(universe).items():
            if not {'PriceLow', 'PriceHigh', 'PriceOpen'} <= set(df):
                continue
            rows = ps.clean(df)
            data, native, _ = ps.frames(df, 'real')
            body = np.fmin(data['PriceOpen'], data['Price'])
            bad = np.flatnonzero((data['PriceLow'] < body / dq.WICK_SPIKE).to_numpy() | (data['PriceHigh'] > dq.WICK_SPIKE * np.fmax(data['PriceOpen'], data['Price'])).to_numpy())
            if not len(bad):
                continue
            checked, report = dq.check_prices(data.copy(), 'stock')
            left = int(((checked['PriceLow'] < np.fmin(checked['PriceOpen'], checked['Price']) / dq.WICK_SPIKE)).sum())
            alarms = shown = total = 0
            for t in sorted({t for day in bad for t in range(max(day, ps.START), min(day + 40, len(data)))}):
                old, new = ps.one_day(data, native, t), ps.one_day(checked, native, t)
                total += 1
                alarms += old['alarms'] != new['alarms']
                shown += [one[:2] for one in old['situations']] != [one[:2] for one in new['situations']]
            print(f"  {universe} {ticker}: {[str(rows['Date'].iloc[i])[:10] for i in bad]}, left after the check {left}; of {total} evenings after it: alarms differ {alarms}, situations differ {shown}", flush=True)


if __name__ == '__main__':
    risk()
    history(sys.argv[1])
    wrong_lows()
