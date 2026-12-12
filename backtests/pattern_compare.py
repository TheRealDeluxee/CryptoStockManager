"""Backtest (written down 12/12/2026 before running, docs/dev/backtesting.md "Pattern recognition: CaSa vs.
stock-pattern"): CaSa's chart patterns (func.chart_pattern) against the pattern finders of stock-pattern
(github.com/BennyThadikaran/stock-pattern, GPL-3), on the same prices, day by day as each tool sees them live.
Only the four patterns both know: double bottom/top, (inverse) head and shoulders. Two events per tool:
'detected' (first day a pattern is reported) and 'breakout' (CaSa: its clear breakout; stock-pattern reports
only before the breakout, so the first close at least 0.5 ATR beyond its neckline within 20 days after its last
detection). 20/60 days, baseline of the same asset, independent cases (common.py). 4 trials.
stock-pattern is NOT part of CaSa and not copied here: download it yourself and pass the path of its
src/utils.py; only that file is loaded (it imports numpy and pandas only).
Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/pattern_compare.py check <path to stock-pattern/src/utils.py> [ticker]
     python backtests/pattern_compare.py run <path to stock-pattern/src/utils.py>
     python backtests/pattern_compare.py compare
     python backtests/pattern_compare.py charts              (example charts in backtests/results/pattern_compare/)
     python backtests/pattern_compare.py blind               (8 random events per kind, tool hidden, to judge by eye)
Stricter CaSa patterns (12/12/2026, docs/dev/backtesting.md "Stricter chart patterns"; the CaSa events above are
the old rules of v0.1.18):
     python backtests/pattern_compare.py strict_run           (the current func.chart_pattern, same days)
     python backtests/pattern_compare.py strict               (frequency and returns, described)
     python backtests/pattern_compare.py strict_blind         (8 + 8 new mixed with 8 + 8 old, not judged before)"""
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, atr, baseline, evaluate, forward, judge, load_prices, setup, trials_total, universe   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

TEST = 'Pattern recognition: CaSa vs. stock-pattern'
HORIZONS = (20, 60)
CASA_WINDOW = 250              # live history of a daily analysis (classes.py: history '100d')
SP_WINDOW = 160                # stock-pattern's default number of daily bars (its loaders: period=160)
SP_LEFT, SP_RIGHT = 6, 6       # its default pivot bars (init.py --left / --right)
BREAK_WITHIN = 20              # trading days after the last detection of a stock-pattern pattern
MARGIN = 0.5                   # ATR: CaSa's clear breakout (func.chart_pattern, status)
LIMIT = 1.0                    # points of excess in both halves to call one tool better
MIN_HALF = 30                  # rule 6: weekly clusters per half
NAMES = {'DBOT': 'Double Bottom', 'DTOP': 'Double Top', 'HNSD': 'Head and Shoulders',
         'HNSU': 'Inverse Head and Shoulders'}
RISE = {'Double Bottom', 'Inverse Head and Shoulders'}
TOOLS = ('CaSa', 'stock-pattern')
EVENTS = ('detected', 'breakout')
EVENTS_PATH = os.path.join(RESULTS, 'pattern_compare_events.csv')
STRICT_PATH = os.path.join(RESULTS, 'pattern_compare_events_strict.csv')
STRICT_TEST = 'Stricter chart patterns'
CHARTS = os.path.join(RESULTS, 'pattern_compare')


def prices():
    """{ticker: (name, df)}: the stocks and ETFs of assets and neutral, each once (cached by common.load_prices)."""
    data = {}
    for name in ('assets', 'neutral'):
        for ticker, value in load_prices(universe(name), name).items():
            if 'PriceLow' in value[1] and 'PriceOpen' in value[1]:
                data.setdefault(ticker, value)
    return data


def load_stock_pattern(path):
    """stock-pattern's src/utils.py from the downloaded copy, loaded by its path (nothing else of it)."""
    spec = importlib.util.spec_from_file_location('stock_pattern_utils', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.logger.disabled = True
    return module


def finders(sp):
    return (sp.find_double_bottom, sp.find_double_top, sp.find_hns, sp.find_reverse_hns)


def ohlc(df):
    """The same prices (EUR) in stock-pattern's format: Open, High, Low, Close, Volume with a DatetimeIndex."""
    return pd.DataFrame({'Open': df['PriceOpen'].to_numpy(float), 'High': df['PriceHigh'].to_numpy(float),
                         'Low': df['PriceLow'].to_numpy(float), 'Close': df['Price'].to_numpy(float),
                         'Volume': df['Volume'].to_numpy(float)}, index=pd.DatetimeIndex(df['Date']))


def pivot_table(frame):
    """stock-pattern's get_max_min once for the whole history (its own loop is slow): its window has
    left + 1 + right bars and the pivot is the bar at position left + 1 (7 bars before, 5 after with the
    defaults); a bar is a pivot when it is the first highest high (lowest low) of its window.
    Returns the positions of the highs and the lows. `check` compares it with get_max_min."""
    size, centre = SP_LEFT + 1 + SP_RIGHT, SP_LEFT + 1
    high = np.lib.stride_tricks.sliding_window_view(frame['High'].to_numpy(float), size)
    low = np.lib.stride_tricks.sliding_window_view(frame['Low'].to_numpy(float), size)
    return np.flatnonzero(high.argmax(axis=1) == centre) + centre, np.flatnonzero(low.argmin(axis=1) == centre) + centre


def pivots_of(frame, highs, lows, start, end):
    """The pivots get_max_min finds in frame[start:end + 1] (whole window inside), in its format."""
    before, after = SP_LEFT + 1, SP_RIGHT - 1
    hs = highs[(highs - before >= start) & (highs + after <= end)]
    ls = lows[(lows - before >= start) & (lows + after <= end)]
    maxima = frame.iloc[hs][['High', 'Volume']]
    maxima.columns = ['P', 'V']
    minima = frame.iloc[ls][['Low', 'Volume']]
    minima.columns = ['P', 'V']
    return pd.concat([maxima, minima], axis=0).sort_index()


def walk_range(df):
    """The same days for both tools: 250 values of history (CaSa live) up to the last day with 60 days after."""
    return CASA_WINDOW - 1, len(df) - max(HORIZONS) - 2


def text_points(points):
    return '|'.join(f"{pd.Timestamp(d):%Y-%m-%d}:{v:.4f}" for d, v in points)


def casa_signals(func, df):
    """CaSa as live: func.chart_pattern on the last 250 values, only its youngest pattern. detected = first day a
    pattern (name and first point) is reported as forming; breakout = the day of its clear breakout."""
    first, last = walk_range(df)
    dates = pd.to_datetime(df['Date'])
    found = {}
    for t in range(first, last + 1):
        f = func.chart_pattern(df.iloc[t - CASA_WINDOW + 1:t + 1].reset_index(drop=True))
        if not f or f['name'] not in RISE | {'Double Top', 'Head and Shoulders'}:
            continue
        points = [(dates.iloc[t - ago], value) for ago, value in f['points']]
        neck = [(dates.iloc[t - ago], value) for ago, value in f['neck']]
        key = (f['name'], points[0][0])
        if f['status'] == 'forming' and ('detected',) + key not in found:
            found[('detected',) + key] = (t, points, neck)
        if f['status'] == 'breakout' and f['at'] is not None and f['at'][0] == 0 and ('breakout',) + key not in found:
            found[('breakout',) + key] = (t, points, neck)
    return [(event, name, t, points, neck) for (event, name, _), (t, points, neck) in found.items()]


def neckline(pattern, points, position):
    """stock-pattern's neckline as a function of the position: double = level B, head and shoulders = the line
    through B and D (its generate_trend_line on Low resp. High, which are the values of B and D)."""
    b = points['B'][1]
    if pattern in ('DBOT', 'DTOP'):
        return lambda i: b, [(points['B'][0], b), (points['C'][0], b)]
    ib, id_, d = position[points['B'][0]], position[points['D'][0]], points['D'][1]
    return lambda i: b + (d - b) * (i - ib) / (id_ - ib), [(points['B'][0], b), (points['D'][0], d)]


def stock_pattern_signals(sp, ticker, df):
    """stock-pattern as its scanner: the last 160 bars, pivots 6/6, each of the four finders every day.
    detected = first day a pattern (type and point A) is reported; breakout = see the module docstring."""
    frame = ohlc(df)
    first, last = walk_range(df)
    highs, lows = pivot_table(frame)
    seen = {}
    for t in range(first, last + 1):
        start = t - SP_WINDOW + 1
        window = frame.iloc[start:t + 1]
        piv = pivots_of(frame, highs, lows, start, t)
        if not len(piv):
            continue
        for fn in finders(sp):
            try:
                result = fn(ticker, window, piv, {})
            except Exception:
                break   # its scanner logs the error and stops this stock for the day
            if result:
                key = (result['pattern'], result['start'])
                if key not in seen:
                    seen[key] = {'first': t, 'points': result['points']}
                seen[key].update(last=t, points=result['points'])
    position = {d: i for i, d in enumerate(frame.index)}
    close, ranges = frame['Close'].to_numpy(float), atr(df)
    out = []
    for (pattern, _), info in seen.items():
        name, points = NAMES[pattern], info['points']
        ordered = [points[k] for k in ('ABC' if pattern in ('DBOT', 'DTOP') else 'ABCDE')]   # without the last close
        neck, neck_points = neckline(pattern, points, position)
        out.append(('detected', name, info['first'], ordered, neck_points))
        rise = name in RISE
        values = [points[k][1] for k in ('A', 'C')]
        extreme = (min(values) if rise else max(values)) if pattern in ('DBOT', 'DTOP') else points['C'][1]
        for i in range(info['last'] + 1, min(info['last'] + BREAK_WITHIN, len(close) - 1) + 1):
            if (rise and close[i] < extreme) or (not rise and close[i] > extreme):
                break
            margin = close[i] - neck(i) if rise else neck(i) - close[i]
            if np.isfinite(ranges[i]) and margin >= MARGIN * ranges[i]:
                out.append(('breakout', name, i, ordered, neck_points))
                break
    return out


def signals_of(task):
    """Worker: the events of both tools for one asset (without a stock-pattern path: only the current CaSa rules,
    named 'CaSa strict')."""
    ticker, df, utils_path = task
    func, _ = setup()
    sp = load_stock_pattern(utils_path) if utils_path else None
    start, events, seconds = time.time(), [], {}
    for tool in (TOOLS if utils_path else ('CaSa strict',)):
        begin = time.time()
        found = stock_pattern_signals(sp, ticker, df) if tool == 'stock-pattern' else casa_signals(func, df)
        seconds[tool] = time.time() - begin
        for event, name, t, points, neck in found:
            fwd = forward(df, t, 1 if name in RISE else -1, HORIZONS)
            if fwd is None:
                continue
            events.append(dict(fwd, asset=ticker, t=t, date=pd.Timestamp(df['Date'].iloc[t]),
                               sign=1 if name in RISE else -1, kind=f"{tool} {event}", pattern=name,
                               points=text_points(points), neck=text_points(neck)))
    return ticker, events, seconds, time.time() - start


def run(utils_path, path=EVENTS_PATH):
    data = prices()
    tasks = [(ticker, df, utils_path) for ticker, (_, df) in data.items()]
    events, start = [], time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(12, (os.cpu_count() or 2) - 2))) as pool:
        futures = [pool.submit(signals_of, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            ticker, found, seconds, total = future.result()
            events += found
            counts = pd.Series([e['kind'] for e in found]).value_counts().to_dict() if found else {}
            times = ', '.join(f"{tool} {value:.0f} s" for tool, value in seconds.items())
            print(f"{number}/{len(tasks)} {ticker}: {counts} ({times}; {time.time() - start:.0f} s in all)", flush=True)
    pd.DataFrame(events).to_csv(path, sep=';', index=False)
    print(f"done: {len(events)} events ({time.time() - start:.0f} s)", flush=True)


def row_of(table, part):
    if table is None or table.empty:
        return pd.Series(dtype=float)
    row = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
    return row.iloc[0] if not row.empty else pd.Series(dtype=float)


def overlap(events, days=10):
    """Described only: share of the events of one tool with an event of the same kind, pattern and asset of the
    other tool at most `days` trading days apart (do the two find the same patterns?)."""
    rows = []
    for event in EVENTS:
        for tool, other in (TOOLS, TOOLS[::-1]):
            mine = events[events['kind'] == f"{tool} {event}"]
            theirs = events[events['kind'] == f"{other} {event}"].groupby(['asset', 'pattern'])['t'].apply(np.array)
            hits = [bool(len(theirs.get((a, p), [])) and np.abs(theirs[(a, p)] - t).min() <= days)
                    for a, p, t in zip(mine['asset'], mine['pattern'], mine['t'])]
            rows.append({'event': event, 'tool': tool, 'events': len(mine),
                         f'also found by {other} %': np.mean(hits) * 100 if hits else np.nan})
    return pd.DataFrame(rows)


def compare():
    pd.set_option('display.width', 250)
    events = pd.read_csv(EVENTS_PATH, sep=';', parse_dates=['date'])
    data = prices()
    base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()}
    print(f"{len(data)} stocks and ETFs, {events['asset'].nunique()} with events; "
          f"{events['date'].min():%d/%m/%Y} - {events['date'].max():%d/%m/%Y}")
    tables = judge(events.drop(columns=['pattern', 'points', 'neck']), base, HORIZONS, trials_total(4, TEST),
                   'Pattern recognition')
    print("\n== Which finds better? Excess over the baseline, 60 days, independent cases ==")
    rows = []
    for event in EVENTS:
        for part in ('all', 'first half', 'second half'):
            values = {tool: row_of(tables.get(f"{tool} {event}", (None,))[0], part) for tool in TOOLS}
            rows.append({'event': event, 'part': part,
                         **{f'n {tool}': values[tool].get('n', 0) for tool in TOOLS},
                         **{f'weeks {tool}': values[tool].get('clusters', 0) for tool in TOOLS},
                         **{f'right % {tool}': values[tool].get('right %', np.nan) for tool in TOOLS},
                         **{f'excess % {tool}': values[tool].get('excess %', np.nan) for tool in TOOLS}})
    result = pd.DataFrame(rows)
    result['CaSa minus stock-pattern'] = result['excess % CaSa'] - result['excess % stock-pattern']
    print(result.round(2).to_string(index=False))
    print("\nRule written down before:")
    for event, group in result[result['part'] != 'all'].groupby('event'):
        enough = (group[[f'weeks {tool}' for tool in TOOLS]] >= MIN_HALF).all().all()
        difference = group['CaSa minus stock-pattern']
        text = ('too few weeks - no decision' if not enough else
                'CaSa better (at least 1 point in both halves)' if (difference >= LIMIT).all() else
                'stock-pattern better (at least 1 point in both halves)' if (difference <= -LIMIT).all() else
                'no clear difference')
        print(f"   {event:<9} {text}")
    print("\n== Described only: by pattern, 60 days, independent cases, all years ==")
    rows = []
    for (kind, pattern), group in events.groupby(['kind', 'pattern']):
        row = row_of(evaluate(group.drop(columns=['pattern', 'points', 'neck']), base, HORIZONS), 'all')
        rows.append({'kind': kind, 'pattern': pattern, 'n': row.get('n', 0), 'independent': row.get('independent', 0),
                     'right %': row.get('right %', np.nan), 'normal %': row.get('normal %', np.nan),
                     'excess %': row.get('excess %', np.nan)})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\n== Described only: do both find the same patterns (same asset and pattern, at most 10 days apart)? ==")
    print(overlap(events).round(1).to_string(index=False))


def parse_points(text):
    return [(pd.Timestamp(d), float(v)) for d, v in (item.split(':') for item in text.split('|'))]


def charts(count=2, seed=3):
    """Example charts per kind (random events) to look at: price, pattern points, neckline, event day."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(CHARTS, exist_ok=True)
    events = pd.read_csv(EVENTS_PATH, sep=';', parse_dates=['date'])
    data = prices()
    for kind, group in events.groupby('kind'):
        for number, (_, e) in enumerate(group.sample(min(count, len(group)), random_state=seed).iterrows(), 1):
            name, df = data[e['asset']]
            dates = pd.to_datetime(df['Date'])
            points, neck = parse_points(e['points']), parse_points(e['neck'])
            first = max(0, int(np.searchsorted(dates, points[0][0])) - 30)
            last = min(len(df) - 1, int(e['t']) + 60)
            fig, ax = plt.subplots(figsize=(9, 4.4))
            ax.plot(dates.iloc[first:last + 1], df['Price'].iloc[first:last + 1], color='#222222', linewidth=1)
            ax.fill_between(dates.iloc[first:last + 1], df['PriceLow'].iloc[first:last + 1],
                            df['PriceHigh'].iloc[first:last + 1], color='#cccccc', linewidth=0)
            ax.plot([d for d, _ in points], [v for _, v in points], color='#e84393', linewidth=1.6, marker='o',
                    markersize=3)
            ax.plot([d for d, _ in neck], [v for _, v in neck], color='#e84393', linestyle='--', linewidth=1)
            ax.axvline(e['date'], color='#2471a3', linewidth=1)
            ax.set_title(f"{kind}: {name} - {e['pattern']} on {e['date']:%d/%m/%Y}; in its direction after 20 days "
                         f"{e['r20'] * e['sign']:+.1f} %, after 60 days {e['r60'] * e['sign']:+.1f} %", fontsize=9)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            path = os.path.join(CHARTS, f"{kind.replace(' ', '_')}_{number}.png")
            fig.savefig(path, dpi=100)
            plt.close(fig)
            print(path)


def blind(count=8, seed=11, events=None, name='blind', closes=False):
    """User's wish: is a pattern found wrongly? `count` random events per kind on charts up to the event day only
    (no hindsight), tool hidden, shuffled, four charts per picture. The key (number -> tool, event) goes to a
    separate file that is read only after judging every chart (clear / borderline / wrong). closes: only the
    closing price line, every point and the neckline at the close of its day (old rules used the day's high/low,
    the new ones closes: drawn alike so that the drawing does not tell which rules found a pattern)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(CHARTS, exist_ok=True)
    events = pd.read_csv(EVENTS_PATH, sep=';', parse_dates=['date']) if events is None else events
    data = prices()
    picked = pd.concat([group.sample(min(count, len(group)), random_state=seed) for _, group in events.groupby('kind')])
    picked = picked.sample(frac=1, random_state=seed).reset_index(drop=True)
    picked['chart'] = range(1, len(picked) + 1)
    picked[['chart', 'kind', 'asset', 'date', 'pattern']].to_csv(os.path.join(CHARTS, f'{name}_key.csv'), sep=';',
                                                                index=False)
    for sheet in range(0, len(picked), 4):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        for ax, (_, e) in zip(axes.flat, picked.iloc[sheet:sheet + 4].iterrows()):
            _, df = data[e['asset']]
            dates = pd.to_datetime(df['Date'])
            points, neck = parse_points(e['points']), parse_points(e['neck'])
            t = int(e['t'])
            first = max(0, int(np.searchsorted(dates, points[0][0])) - 40)
            span = slice(first, t + 1)
            if closes:
                close_on = lambda day: float(df['Price'].iloc[int(np.searchsorted(dates, day))])
                points = [(d, close_on(d)) for d, _ in points]
                flat = neck[0][1] == neck[-1][1]
                neck = [(d, close_on(neck[0][0]) if flat else close_on(d)) for d, _ in neck]
            else:
                ax.fill_between(dates.iloc[span], df['PriceLow'].iloc[span], df['PriceHigh'].iloc[span],
                                color='#cccccc', linewidth=0)
            ax.plot(dates.iloc[span], df['Price'].iloc[span], color='#222222', linewidth=1)
            ax.plot([d for d, _ in points], [v for _, v in points], color='#e84393', linewidth=1.6, marker='o',
                    markersize=3)
            end = dates.iloc[t]
            if neck[-1][0] < end:   # the neckline up to the event day (a line through B and D: extended)
                (d1, v1), (d2, v2) = neck[0], neck[-1]
                i1, i2 = np.searchsorted(dates, d1), np.searchsorted(dates, d2)
                slope = (v2 - v1) / (i2 - i1) if i2 != i1 and v1 != v2 else 0.0
                neck = neck + [(end, v2 + slope * (t - i2))]
            ax.plot([d for d, _ in neck], [v for _, v in neck], color='#e84393', linestyle='--', linewidth=1)
            ax.axvline(end, color='#2471a3', linewidth=1)
            stage = 'breakout' if e['kind'].endswith('breakout') else 'detected'
            ax.set_title(f"Chart {e['chart']}: {e['pattern']} ({stage}) - "
                         f"{'closing prices' if closes else 'grey = day' + chr(39) + 's range'}, blue = event day",
                         fontsize=9)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        path = os.path.join(CHARTS, f"{name}_{sheet // 4 + 1:02d}.png")
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(path)


def stock_years(data):
    """Years of the walk (values from walk_range / 252) summed over all assets."""
    return sum((walk_range(df)[1] - walk_range(df)[0] + 1) / 252 for _, df in data.values())


def strict():
    """The stricter rules (described): patterns per stock and year against the old rules, rule 10 and the
    halves for the record (no edge expected), by pattern."""
    pd.set_option('display.width', 250)
    data = prices()
    years = stock_years(data)
    old = pd.read_csv(EVENTS_PATH, sep=';', parse_dates=['date'])
    new = pd.read_csv(STRICT_PATH, sep=';', parse_dates=['date'])
    both = pd.concat([old[old['kind'].str.startswith('CaSa ')], new], ignore_index=True)
    counts = both.groupby('kind').size().rename('events').to_frame()
    counts['per stock and year'] = counts['events'] / years
    print(f"{len(data)} stocks and ETFs, {years:.0f} stock-years\n")
    print(counts.round(2).to_string())
    base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()}
    tables = judge(new.drop(columns=['pattern', 'points', 'neck']), base, HORIZONS, trials_total(2, STRICT_TEST),
                   'Stricter chart patterns')
    rows = []
    for event in EVENTS:
        for part in ('all', 'first half', 'second half'):
            values = {label: row_of(tables.get(f"CaSa strict {event}", (None,))[0], part) if label == 'new' else
                      row_of(evaluate(old[old['kind'] == f"CaSa {event}"].drop(columns=['pattern', 'points', 'neck']),
                                      base, HORIZONS), part) for label in ('old', 'new')}
            rows.append({'event': event, 'part': part,
                         **{f'n {label}': values[label].get('n', 0) for label in values},
                         **{f'weeks {label}': values[label].get('clusters', 0) for label in values},
                         **{f'excess % {label}': values[label].get('excess %', np.nan) for label in values}})
    print("\n== Old and new rules: excess over the baseline, 60 days, independent cases (described) ==")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\n== New rules by pattern, 60 days, all years (described) ==")
    rows = []
    for (kind, pattern), group in new.groupby(['kind', 'pattern']):
        row = row_of(evaluate(group.drop(columns=['pattern', 'points', 'neck']), base, HORIZONS), 'all')
        rows.append({'kind': kind, 'pattern': pattern, 'n': row.get('n', 0), 'right %': row.get('right %', np.nan),
                     'normal %': row.get('normal %', np.nan), 'excess %': row.get('excess %', np.nan)})
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def strict_blind(count=8, seed=23):
    """The goal of the stricter rules: 8 + 8 new events mixed with 8 + 8 old CaSa events that were not judged in
    the first blind check, tool and rules hidden."""
    old = pd.read_csv(EVENTS_PATH, sep=';', parse_dates=['date'])
    old = old[old['kind'].str.startswith('CaSa ')]
    seen = pd.read_csv(os.path.join(CHARTS, 'blind_key.csv'), sep=';', parse_dates=['date'])
    seen_keys = set(zip(seen['asset'], seen['date']))
    old = old[[key not in seen_keys for key in zip(old['asset'], old['date'])]]
    new = pd.read_csv(STRICT_PATH, sep=';', parse_dates=['date'])
    blind(count, seed, pd.concat([old, new], ignore_index=True), 'strict_blind', closes=True)


def check(utils_path, ticker='ALV.DE'):
    """The fast pivots give exactly stock-pattern's get_max_min and the same finder results (random days of one
    stock), the speed of both tools, and gaps in the prices."""
    sp = load_stock_pattern(utils_path)
    func, _ = setup()
    data = prices()
    gaps = {t: int(df[['PriceHigh', 'PriceLow', 'Price', 'Volume']].isna().sum().sum()) for t, (_, df) in data.items()}
    duplicates = [t for t, (_, df) in data.items() if df['Date'].duplicated().any()]
    print(f"{len(data)} assets; with gaps in high/low/close/volume: {({t: n for t, n in gaps.items() if n})}; "
          f"duplicate dates: {duplicates}")
    _, df = data[ticker]
    frame = ohlc(df)
    highs, lows = pivot_table(frame)
    same_pivots = same_results = tested = 0
    timer = {'get_max_min': 0.0, 'fast pivots': 0.0, 'finders': 0.0, 'CaSa': 0.0}
    days = np.random.default_rng(1).integers(CASA_WINDOW, len(df) - 1, 60)
    for t in days:
        start = t - SP_WINDOW + 1
        window = frame.iloc[start:t + 1]
        begin = time.time()
        theirs = sp.get_max_min(window, SP_LEFT, SP_RIGHT)
        middle = time.time()
        ours = pivots_of(frame, highs, lows, start, t)
        end = time.time()
        timer['get_max_min'] += middle - begin
        timer['fast pivots'] += end - middle
        same_pivots += theirs.equals(ours)
        for fn in finders(sp):
            begin = time.time()
            a = fn(ticker, window, theirs, {})
            timer['finders'] += time.time() - begin
            same_results += repr(a) == repr(fn(ticker, window, ours, {}))
            tested += 1
        begin = time.time()
        func.chart_pattern(df.iloc[t - CASA_WINDOW + 1:t + 1].reset_index(drop=True))
        timer['CaSa'] += time.time() - begin
    print(f"pivots equal on {same_pivots}/{len(days)} days, finder results equal {same_results}/{tested}")
    print("milliseconds per day: " + ', '.join(f"{k} {v / len(days) * 1000:.1f}" for k, v in timer.items()))
    begin = time.time()
    found = stock_pattern_signals(sp, ticker, df.iloc[:CASA_WINDOW + 500].reset_index(drop=True))
    middle = time.time()
    found_casa = casa_signals(func, df.iloc[:CASA_WINDOW + 500].reset_index(drop=True))
    print(f"first 500 days of {ticker}: stock-pattern {len(found)} events ({middle - begin:.0f} s), CaSa "
          f"{len(found_casa)} ({time.time() - middle:.0f} s)")
    for event in (found + found_casa)[:8]:
        print('  ', event[0], event[1], pd.Timestamp(df['Date'].iloc[event[2]]).date(),
              [(f"{d:%d/%m/%y}", round(v, 2)) for d, v in event[3]], 'neck', [(f"{d:%d/%m/%y}", round(v, 2))
                                                                            for d, v in event[4]])


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'compare'
    if command == 'check':
        check(sys.argv[2], *sys.argv[3:4])
    elif command == 'run':
        run(sys.argv[2])
    elif command == 'charts':
        charts()
    elif command == 'blind':
        blind()
    elif command == 'strict_run':
        run(None, STRICT_PATH)
    elif command == 'strict':
        strict()
    elif command == 'strict_blind':
        strict_blind()
    else:
        compare()
