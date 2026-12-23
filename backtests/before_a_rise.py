"""What stands before a rise (written down 23/12/2026 before running, docs/dev/backtesting.md): the user's question which
conditions of the technical figures come most often before a rise, and in which ranges, so that a message could name the
frequency. 32 figures (12 of them ratios between figures) in five ranges each; the best single conditions, pairs and sets
of three, a weighted model, learning trees and "similar days" are searched in the years before 2022 and checked once from
2022 on, on the same and on other stocks.
Price files of 20/12/2026 (no download). Not part of the program.
Run: python backtests/before_a_rise.py          (the first run collects the days, about 5 minutes)"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chart_activity import COLUMNS, etf_prices, pair, points   # noqa: E402
from common import COSTS, RESULTS, ROOT, baseline, forward, judge, trials_total   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

TEST = 'What stands before a rise'
OWN_TRIALS = 18
SPLIT = pd.Timestamp('2022-01-01')
HORIZON, LARGE, FIRST = 60, 20, 10       # trading days; % of a large rise or fall; % reached first
MIN_DAYS, MIN_QUARTERS = 500, 12
DRAWS, LEVEL = 5000, 1 - 0.05 / OWN_TRIALS
SHIFTS = 500
TREES, RATE, SMALLEST_LEAF = 200, 0.05, 500
NEIGHBOURS = 500
# figure: (name, step of the rounded limits)
FIGURES = {
    'rsi': ('RSI14', 1), 'sma200': ('price against SMA200, %', 1), 'slope200': ('slope of the SMA200 in 20 days, %', 0.1),
    'sma7': ('price against SMA7, %', 0.1), 'ema': ('EMA12 against EMA26, %', 0.1),
    'band': ('place in the Bollinger Bands, 0 = lower, 100 = upper', 5), 'width': ('width of the Bollinger Bands, %', 1),
    'roc5': ('ROC5, %', 0.1), 'change20': ('change over 20 days, %', 1), 'change60': ('change over 60 days, %', 1),
    'change250': ('change over 250 days, %', 1), 'high250': ('distance to the 52-week high, %', 1),
    'low100': ('distance to the 100-day low, %', 1), 'vma7': ('VMA7 against the volume of 60 days, %', 1),
    'vroc5': ('VROC5, %', 1), 'volatility': ('volatility of 60 days, % a year', 1), 'activity': ('Chart Activity', 1),
    'relative': ('60-day change against the mean of the stocks, points', 1),
    'room': ('place between S1 and R1, 0 = S1, 100 = R1', 5), 'market': ('SPY against its SMA200, %', 0.5),
    # ratios between figures
    'usual_moves': ('5-day change in usual moves', 0.1), 'per_risk': ('12-month change per volatility', 0.1),
    'restless': ('volatility of 20 against 120 days, %', 5), 'straight': ('straightness of the way of 60 days, -100 to 100', 5),
    'steps': ('small (minus) or large (plus) steps in 12 months, points', 1),
    'buyers': ('share of the volume on rising days (20 days), %', 1),
    'together': ('volume and price change together (60 days), -100 to 100', 5),
    'closing': ('place of the close between low and high (10 days), %', 1), 'rsi_turn': ('RSI14 against 5 days before, points', 1),
    'pace': ('pace of 20 against 60 days, points', 1), 'high_age': ('days since the 52-week high', 5),
    'breadth': ('stocks above their SMA200, %', 5)}


def load(universe):
    with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
        return pickle.load(file)


def trading_currency(df):
    """The prices CaSa reads the figures from: those of the exchange (the results stay in euro)."""
    df = df.copy().reset_index(drop=True)
    rate = df['PriceNative'] / df['Price']
    for column in ('Price', 'PriceHigh', 'PriceLow'):
        df[column] = df[column] * rate
    return df


def first_reached(close, entry, t):
    """+1 when a close reaches +FIRST % before -FIRST % within HORIZON days, -1 the other way round, 0 neither."""
    path = close[t + 1:t + HORIZON + 1] / entry - 1
    up, down = np.flatnonzero(path >= FIRST / 100), np.flatnonzero(path <= -FIRST / 100)
    if not len(up) and not len(down):
        return 0
    return 1 if len(up) and (not len(down) or up[0] < down[0]) else -1


def figures(full):
    """The figures of every day from the values up to that day (without relative, room and market)."""
    price, volume = full['Price'], full['Volume']
    part = {column: points(full[column], column == 'RSI14') for column in COLUMNS}
    low, high = price.rolling(100).min(), price.rolling(250).max()
    move = np.log(price).diff()
    rising, falling = (move > 0).astype(float).where(move.notna()), (move < 0).astype(float).where(move.notna())
    change250 = price.pct_change(250)
    last = np.full(len(price), np.nan)
    if len(price) >= 250:
        windows = np.lib.stride_tricks.sliding_window_view(price.to_numpy(float), 250)
        last[249:] = 249 - windows.argmax(axis=1)
    day = (full['PriceHigh'] - full['PriceLow']).where(lambda x: x > 0) if 'PriceHigh' in full else pd.Series(np.nan, price.index)
    place = ((price - full['PriceLow']) / day).clip(0, 1) if 'PriceHigh' in full else day
    return pd.DataFrame({
        'rsi': full['RSI14'], 'sma200': (price / full['SMA200'] - 1) * 100, 'slope200': full['SMA200'].pct_change(20) * 100,
        'sma7': (price / full['SMA7'] - 1) * 100, 'ema': (full['Fast EMA'] / full['Slow EMA'] - 1) * 100,
        'band': (price - full['BB_Lower']) / (full['BB_Upper'] - full['BB_Lower']) * 100,
        'width': (full['BB_Upper'] - full['BB_Lower']) / full['BB_Mid'] * 100, 'roc5': full['ROC5'],
        'change20': price.pct_change(20) * 100, 'change60': price.pct_change(60) * 100,
        'change250': price.pct_change(250) * 100, 'high250': (price / high - 1) * 100, 'low100': (price / low - 1) * 100,
        'vma7': (full['VMA7'] / volume.rolling(60).mean() - 1) * 100, 'vroc5': full['VROC5'],
        'volatility': np.log(price).diff().rolling(60).std() * np.sqrt(250) * 100,
        'activity': part['RSI14'] + pair(part['SMA7'], part['VMA7']) + pair(part['ROC5'], part['VROC5']),
        'usual_moves': move.rolling(5).sum() / (move.rolling(60).std() * np.sqrt(5)),
        'per_risk': np.log1p(change250) / (move.rolling(250).std() * np.sqrt(250)),
        'restless': move.rolling(20).std() / move.rolling(120).std() * 100,
        'straight': move.rolling(60).sum() / move.abs().rolling(60).sum() * 100,
        'steps': np.sign(change250) * (falling.rolling(250).mean() - rising.rolling(250).mean()) * 100,
        'buyers': (volume * rising).rolling(20).sum() / volume.rolling(20).sum() * 100,
        'together': move.rolling(60).corr(volume) * 100, 'closing': place.rolling(10, min_periods=7).mean() * 100,
        'rsi_turn': full['RSI14'].diff(5), 'pace': (price.pct_change(20) - price.pct_change(60) / 3) * 100,
        'high_age': last}).replace([np.inf, -np.inf], np.nan)


def days_of(job):
    """One asset: the last trading day of every week with its figures and what came after it."""
    group, ticker, df = job
    df = df.reset_index(drop=True)
    full = func.calc_indicator_fuctions(trading_currency(df))
    frame = figures(full)
    after = baseline(df, (20, HORIZON))
    frame['date'] = pd.to_datetime(df['Date'])
    frame['r20'], frame['r60'] = after['r20'], after[f'r{HORIZON}']
    frame['t'] = np.arange(len(frame))
    frame['week'] = frame['date'].dt.to_period('W')
    frame = frame.groupby('week').tail(1)
    frame = frame[(frame['t'] >= 250) & frame['r60'].notna()].copy()
    close, opens = df['Price'].to_numpy(float), df['PriceOpen'].to_numpy(float)
    room, reached = [], []
    for t in frame['t']:
        resistance, support = func.support_resistance(full.iloc[t - 249:t + 1].reset_index(drop=True))
        price = full['Price'].iloc[t]
        room.append((price - support['center']) / (resistance['center'] - support['center']) * 100
                    if resistance and support else np.nan)
        reached.append(first_reached(close, opens[t + 1] if np.isfinite(opens[t + 1]) else close[t + 1], t))
    return frame.assign(room=room, reached=reached, group=group, asset=ticker)


def collect():
    path = os.path.join(RESULTS, 'before_a_rise_days.pkl')
    if os.path.exists(path):
        return pd.read_pickle(path)
    neutral = load('neutral')
    jobs = [('neutral', ticker, df) for ticker, (_, df) in neutral.items()]
    jobs += [('other', ticker, df) for name in ('fresh_fx', 'assets') for ticker, (_, df) in load(name).items()
             if ticker not in neutral]
    jobs += [('crypto', ticker, df) for ticker, (_, df) in load('crypto').items()]
    etfs = etf_prices()
    jobs += [('etf', ticker, df.assign(PriceNative=df['Price'], PriceOpen=np.nan)) for ticker, df in etfs.items()]
    with ProcessPoolExecutor(6) as pool:
        days = pd.concat(pool.map(days_of, jobs), ignore_index=True)
    stock = days['group'].isin(('neutral', 'other'))
    days['relative'] = days['change60'] - days['week'].map(days[stock].groupby('week')['change60'].mean())
    above = (days['sma200'] > 0).astype(float).where(days['sma200'].notna()) * 100
    days['breadth'] = days['week'].map(above[stock].groupby(days['week'][stock]).mean())
    spy = etfs['SPY']
    market = pd.DataFrame({'date': pd.to_datetime(spy['Date']).astype('datetime64[ns]'),
                           'market': (spy['Price'] / spy['Price'].rolling(200).mean() - 1) * 100}).dropna()
    days['date'] = days['date'].astype('datetime64[ns]')
    days = pd.merge_asof(days.sort_values('date'), market, on='date', allow_exact_matches=False)   # the close of the day before
    days.to_pickle(path)
    return days


def limits(search):
    """Four limits per figure: about five equal groups of the search part, rounded; no result is looked at."""
    out = {}
    for name, (_, step) in FIGURES.items():
        values = search[name].dropna()
        out[name] = sorted({round(round(q / step) * step, 2) for q in values.quantile([.2, .4, .6, .8])})
    return out


def conditions(days, cuts):
    """(names, matrix days x conditions of 0 and 1): lower limit included, upper one not."""
    names, columns = [], []
    for name, cut in cuts.items():
        edges = [-np.inf, *cut, np.inf]
        for low, high in zip(edges[:-1], edges[1:]):
            names.append((name, low, high))
            columns.append(((days[name] >= low) & (days[name] < high)).to_numpy())
    return names, np.array(columns, dtype=np.float32).T


def label(condition):
    name, low, high = condition
    text = FIGURES[name][0]
    return (f'{text}: below {high:g}' if low == -np.inf else f'{text}: {low:g} and more' if high == np.inf else
            f'{text}: {low:g} to {high:g}')


def t_of(sums, counts):
    """(mean, t) from the sums and numbers per quarter (first axis): the quarters are the independent cases."""
    n = counts.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = sums.sum(axis=0) / n
        rest = sums - mean * counts
        error = np.sqrt((rest ** 2).sum(axis=0) * len(sums) / (len(sums) - 1)) / n
        return mean, mean / error


def excess_of(part, column='up'):
    """The result minus the mean of the same asset over the same part."""
    return (part[column] - part.groupby('asset')[column].transform('mean')).to_numpy(float) * 100


def per_quarter(matrix, values, quarters):
    codes, _ = pd.factorize(quarters, sort=True)
    sums = np.array([matrix[codes == q].T @ values[codes == q] for q in range(codes.max() + 1)])
    counts = np.array([matrix[codes == q].sum(axis=0) for q in range(codes.max() + 1)])
    return sums, counts


def quarter_range(sums, counts, seed=1):
    """Range of the mean over quarters drawn with replacement (level LEVEL)."""
    drawn = np.random.default_rng(seed).integers(0, len(sums), (DRAWS, len(sums)))
    with np.errstate(invalid='ignore', divide='ignore'):
        values = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return np.nanquantile(values, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])


def fit(matrix, up, usual, penalty):
    """Weights of a logistic regression with a penalty; the usual share of the asset is the starting point."""
    start = np.log(usual / (1 - usual))

    def loss(weights):
        z = start + matrix @ weights[:-1] + weights[-1]
        error = 1 / (1 + np.exp(-z)) - up
        return (np.logaddexp(0, z) - up * z).mean() + penalty * (weights[:-1] ** 2).sum(), \
            np.r_[matrix.T @ error / len(up) + 2 * penalty * weights[:-1], error.mean()]
    return minimize(loss, np.zeros(matrix.shape[1] + 1), jac=True, method='L-BFGS-B').x


def answers(tree, matrix):
    """The value of one small tree: first question, then one question on each side."""
    first, sides = tree
    yes = matrix[:, first] > 0
    out = np.zeros(len(matrix))
    for side, (second, values) in ((yes, sides[1]), (~yes, sides[0])):
        out[side] = np.where(matrix[side, second] > 0, values[1], values[0])
    return out


def split_of(matrix, error, weight):
    """The question that separates the rest best (both sides at least SMALLEST_LEAF days) and its two values."""
    g, h, n = matrix.T @ error, matrix.T @ weight, matrix.sum(axis=0)
    total_g, total_h = error.sum(), weight.sum()
    gain = g ** 2 / (h + 1) + (total_g - g) ** 2 / (total_h - h + 1)
    gain = np.where((n >= SMALLEST_LEAF) & (len(matrix) - n >= SMALLEST_LEAF), gain, -1)
    best = int(np.argmax(gain))
    return best, ((total_g - g[best]) / (total_h - h[best] + 1), g[best] / (h[best] + 1)) if gain[best] >= 0 else (0.0, 0.0)


def grow(matrix, up, usual, trees=TREES):
    """Learning trees (boosting): every small tree works on what the ones before got wrong."""
    z, grown = np.log(usual / (1 - usual)), []
    for _ in range(trees):
        p = 1 / (1 + np.exp(-z))
        error, weight = (up - p).astype(np.float32), (p * (1 - p)).astype(np.float32)
        first, _values = split_of(matrix, error, weight)
        yes = matrix[:, first] > 0
        tree = (first, [split_of(matrix[side], error[side], weight[side]) for side in (~yes, yes)])
        grown.append(tree)
        z = z + RATE * answers(tree, matrix)
    return grown


def tree_model(matrix, part):
    """The trees up to the number that predicts a left-out year best (0 is possible: then no tree helps)."""
    up = part['up'].to_numpy(float)
    usual = part.groupby('asset')['up'].transform('mean').clip(0.05, 0.95).to_numpy(float)
    years = part['date'].dt.year.to_numpy()
    start = np.log(usual / (1 - usual))
    losses = np.zeros(TREES + 1)
    for year in np.unique(years):
        out = years == year
        z = np.cumsum([start[out]] + [RATE * answers(tree, matrix[out]) for tree in grow(matrix[~out], up[~out], usual[~out])], axis=0)
        losses += (np.logaddexp(0, z) - up[out] * z).sum(axis=1)
    number = int(np.argmin(losses))
    print(f'trees, loss of the left-out years: without {losses[0] / len(up):.4f}, best {losses[number] / len(up):.4f} with {number} trees, '
          f'all {TREES} {losses[-1] / len(up):.4f}')
    return grow(matrix, up, usual, max(number, 10))


def tree_value(grown, matrix):
    return sum(RATE * answers(tree, matrix) for tree in grown)


def similar_days(search, part, own_year_out=False):
    """How much more often than usual a rise followed the NEIGHBOURS days of the search part that are most alike (all
    figures as places among the values of the search part, an unknown one in the middle)."""
    columns = [np.sort(search[name].dropna().to_numpy(float)) for name in FIGURES]

    def places(frame):
        return np.array([np.where(frame[name].notna(), np.searchsorted(values, frame[name].to_numpy(float)) / len(values), 0.5)
                         for name, values in zip(FIGURES, columns)], dtype=np.float32).T
    library, days = places(search), places(part)
    excess, squares = excess_of(search), (library ** 2).sum(axis=1)
    years, own = search['date'].dt.year.to_numpy(), part['date'].dt.year.to_numpy()
    out = np.empty(len(days))
    for first in range(0, len(days), 1000):
        block = days[first:first + 1000]
        distance = squares - 2 * block @ library.T
        if own_year_out:
            distance[own[first:first + 1000, None] == years[None, :]] = np.inf
        out[first:first + 1000] = excess[np.argpartition(distance, NEIGHBOURS, axis=1)[:, :NEIGHBOURS]].mean(axis=1)
    return out


def model(matrix, part):
    """The weights with the penalty that predicts a left-out year best."""
    up = part['up'].to_numpy(float)
    usual = part.groupby('asset')['up'].transform('mean').clip(0.05, 0.95).to_numpy(float)
    years = part['date'].dt.year.to_numpy()
    start, scores = np.log(usual / (1 - usual)), {}
    for penalty in (1e-4, 1e-3, 1e-2, 1e-1):
        losses = []
        for year in np.unique(years):
            out = years == year
            weights = fit(matrix[~out], up[~out], usual[~out], penalty)
            z = start[out] + matrix[out] @ weights[:-1] + weights[-1]
            losses.append((np.logaddexp(0, z) - up[out] * z).sum())
        scores[penalty] = sum(losses) / len(up)
    nothing = (np.logaddexp(0, start) - up * start).mean()
    best = min(scores, key=scores.get)
    print('model, loss of the left-out years:', {k: round(v, 4) for k, v in scores.items()}, '| without figures:', round(nothing, 4))
    return fit(matrix, up, usual, best)[:-1]


def luck(matrix, search, excess, best_t):
    """Share of the random shifts (all stocks by the same number of weeks) whose best condition reaches best_t."""
    weeks, week = np.unique(search['week'].astype(str), return_inverse=True)
    assets, asset = np.unique(search['asset'], return_inverse=True)
    panel = np.full((len(weeks), len(assets)), np.nan)
    panel[week, asset] = excess
    quarters = search['quarter'].to_numpy()
    best = []
    for shift in np.random.default_rng(1).integers(13, len(weeks) - 13, SHIFTS):
        moved = np.roll(panel, shift, axis=0)[week, asset]
        known = np.isfinite(moved)
        best.append(np.nanmax(t_of(*per_quarter(matrix[known], moved[known], quarters[known]))[1]))
    return np.mean(np.array(best) >= best_t), np.median(best), np.quantile(best, 0.95)


def pair_sums_of(left, right, values, quarters):
    """Sums and numbers per quarter of every condition of left together with every one of right."""
    codes, _ = pd.factorize(quarters, sort=True)
    sums, counts = [], []
    for q in range(codes.max() + 1):
        one, other, value = left[codes == q], right[codes == q], values[codes == q].astype(np.float32)
        sums.append((one * value[:, None]).T @ other)
        counts.append(one.T @ other)
    return np.array(sums, dtype=float), np.array(counts, dtype=float)


def pair_luck(matrix, search, excess, usable, best_t):
    """luck() for the best pair."""
    weeks, week = np.unique(search['week'].astype(str), return_inverse=True)
    assets, asset = np.unique(search['asset'], return_inverse=True)
    panel = np.full((len(weeks), len(assets)), np.nan)
    panel[week, asset] = excess
    quarters, best = search['quarter'].to_numpy(), []
    for shift in np.random.default_rng(2).integers(13, len(weeks) - 13, SHIFTS):
        moved = np.roll(panel, shift, axis=0)[week, asset]
        known = np.isfinite(moved)
        t = t_of(*pair_sums_of(matrix[known], matrix[known], moved[known], quarters[known]))[1]
        best.append(np.nanmax(np.where(usable, t, np.nan)))
    return np.mean(np.array(best) >= best_t), np.median(best), np.quantile(best, 0.95)


def row_of(title, chosen, part, group):
    """One line of the result: the days on which the condition holds against the usual day of the same assets."""
    chosen = chosen.astype(bool)
    hit = part[chosen]
    out = {'condition': title, 'group': group, 'days': len(hit), 'quarters': hit['quarter'].nunique()}
    if not len(hit):
        return out
    excess = excess_of(part)
    sums, counts = per_quarter(chosen[:, None].astype(float), excess, part['quarter'].to_numpy())
    low, high = quarter_range(sums[:, 0], counts[:, 0])
    out.update({'rise %': hit['up'].mean() * 100, 'usual %': hit['up'].mean() * 100 - excess[chosen].mean(),
                'more': excess[chosen].mean(), 'from': low, 'to': high,
                'against the week': (hit['up'] - hit['week'].map(part.groupby('week')['up'].mean())).mean() * 100,
                'more (20 days)': excess_of(part, 'up20')[chosen].mean(),
                'change more': excess_of(part, 'r60')[chosen].mean() / 100,
                '+10 first': excess_of(part, 'plus')[chosen].mean(), '-10 first': excess_of(part, 'minus')[chosen].mean()})
    return out


def before_large_moves(days, names, matrix):
    """The user's literal question: what stands most often before large rises - and before large falls."""
    rise, fall = days['r60'].to_numpy() >= LARGE, days['r60'].to_numpy() <= -LARGE
    table = pd.DataFrame({'condition': [label(name) for name in names], 'all days %': matrix.mean(axis=0) * 100,
                          'before a large rise %': matrix[rise].mean(axis=0) * 100,
                          'before a large fall %': matrix[fall].mean(axis=0) * 100})
    table['rise times'] = table['before a large rise %'] / table['all days %']
    table['fall times'] = table['before a large fall %'] / table['all days %']
    print(f'\nlarge moves within {HORIZON} days, all stocks and years: rise of {LARGE} % and more on {rise.mean() * 100:.1f} % of the '
          f'days, fall on {fall.mean() * 100:.1f} %')
    for column in ('rise times', 'fall times'):
        print(f'\nmost often before a large {column.split()[0]}, compared with all days')
        print(table.sort_values(column, ascending=False).head(12).round(1).to_string(index=False))
    return table


def main():
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 110)
    days = collect()
    days['quarter'] = days['date'].dt.to_period('Q').astype(str)
    days['up'], days['up20'] = (days['r60'] > COSTS).astype(float), (days['r20'] > COSTS).astype(float)
    days['plus'], days['minus'] = (days['reached'] == 1).astype(float), (days['reached'] == -1).astype(float)
    ends = days['date'] + pd.Timedelta(days=int(HORIZON * 7 / 5) + 6)      # the result of the search part ends before the split
    search = days[(days['group'] == 'neutral') & (ends < SPLIT)].reset_index(drop=True)
    later = days['date'] >= SPLIT
    check = {'same stocks': days[(days['group'] == 'neutral') & later].reset_index(drop=True),
             'other stocks': days[(days['group'] == 'other') & later].reset_index(drop=True)}
    described = {name: days[(days['group'] == name) & later].reset_index(drop=True) for name in ('crypto', 'etf')}
    for name, part in {'search': search, **check, **described}.items():
        print(f"{name}: {part['asset'].nunique()} assets, {len(part)} days, {part['date'].min():%d/%m/%Y} to "
              f"{part['date'].max():%d/%m/%Y}, {part['quarter'].nunique()} quarters, higher after {HORIZON} days: "
              f"{part['up'].mean() * 100:.1f} %, +{FIRST} % first {part['plus'].mean() * 100:.1f} %, -{FIRST} % first "
              f"{part['minus'].mean() * 100:.1f} %")

    cuts = limits(search)
    names, matrix = conditions(search, cuts)
    excess = excess_of(search)
    quarters = search['quarter'].to_numpy()
    sums, counts = per_quarter(matrix, excess, quarters)
    mean, t = t_of(sums, counts)
    chosen = [(label(names[i]), (i,)) for i in np.argsort(-np.nan_to_num(t, nan=-99))[:5]]
    share, middle, top = luck(matrix, search, excess, np.nanmax(t))
    print(f'\nbest single condition in the search part: t {np.nanmax(t):.1f}; the best of {len(names)} by luck: median {middle:.1f}, '
          f'95 % below {top:.1f}; as good in {share * 100:.0f} % of {SHIFTS} random shifts')

    figure = np.array([list(FIGURES).index(name[0]) for name in names])
    pair_sums, pair_counts = pair_sums_of(matrix, matrix, excess, quarters)
    _, pair_t = t_of(pair_sums, pair_counts)
    usable = (pair_counts.sum(axis=0) >= MIN_DAYS) & ((pair_counts > 0).sum(axis=0) >= MIN_QUARTERS) & (figure[:, None] < figure[None, :])
    print(f'pairs with at least {MIN_DAYS} days in {MIN_QUARTERS} quarters: {usable.sum()}')
    seen = set()
    for flat in np.argsort(-np.where(usable, pair_t, -99), axis=None):
        i, j = np.unravel_index(flat, pair_t.shape)
        if (figure[i], figure[j]) not in seen:
            seen.add((figure[i], figure[j]))
            chosen.append((f'{label(names[i])} + {label(names[j])}', (i, j)))
        if len(seen) == 5:
            break
    share, middle, top = pair_luck(matrix, search, excess, usable, np.max(pair_t[usable]))
    print(f'best pair in the search part: t {np.max(pair_t[usable]):.1f}; by luck: median {middle:.1f}, 95 % below {top:.1f}; '
          f'as good in {share * 100:.0f} % of {SHIFTS} random shifts')

    best_pairs = [np.unravel_index(flat, pair_t.shape) for flat in np.argsort(-np.where(usable, pair_t, -99), axis=None)[:200]]
    both = np.array([matrix[:, i] * matrix[:, j] for i, j in best_pairs], dtype=np.float32).T
    three_sums, three_counts = pair_sums_of(both, matrix, excess, quarters)
    _, three_t = t_of(three_sums, three_counts)
    other = np.array([[figure[k] not in (figure[i], figure[j]) for k in range(len(names))] for i, j in best_pairs])
    fits = (three_counts.sum(axis=0) >= MIN_DAYS) & ((three_counts > 0).sum(axis=0) >= MIN_QUARTERS) & other
    seen = set()
    for flat in np.argsort(-np.where(fits, three_t, -99), axis=None):
        p, k = np.unravel_index(flat, three_t.shape)
        index = (*best_pairs[p], k)
        if frozenset(figure[list(index)]) not in seen:
            seen.add(frozenset(figure[list(index)]))
            chosen.append((' + '.join(label(names[i]) for i in index), index))
        if len(seen) == 5:
            break

    weights, grown = model(matrix, search), tree_model(matrix, search)
    ways = {'all figures weighed (model), top fifth': lambda part, x: x @ weights,
            'learning trees, top fifth': lambda part, x: tree_value(grown, x),
            'similar days, top fifth': lambda part, x: similar_days(search, part, own_year_out=part is search)}
    in_search = {title: way(search, matrix) for title, way in ways.items()}
    steps = {title: np.quantile(values, [.2, .4, .6, .8]) for title, values in in_search.items()}

    rows, fifths, holds = [], [], {}
    for name, part in {'search': search, **check, **described}.items():
        _, x = conditions(part, cuts)
        for title, index in chosen:
            rows.append(row_of(title, x[:, index].min(axis=1), part, name))
        for title, way in ways.items():
            values = in_search[title] if part is search else way(part, x)
            rows.append(row_of(title, values >= steps[title][3], part, name))
            fifth, excess_part = np.searchsorted(steps[title], values, side='right'), excess_of(part)
            fifths.append(dict({f'fifth {n + 1}': excess_part[fifth == n].mean() if (fifth == n).any() else np.nan for n in range(5)},
                               way=title, group=name))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, 'before_a_rise.csv'), sep=';', index=False)
    print('\n' + table.sort_values(['condition', 'group'], key=lambda c: c.map({n: i for i, n in enumerate(
        dict.fromkeys(table[c.name]))})).round(1).to_string(index=False))
    fifths = pd.DataFrame(fifths).set_index(['way', 'group'])
    fifths.to_csv(os.path.join(RESULTS, 'before_a_rise_fifths.csv'), sep=';')
    print('\nrises more often than usual (points) by the value of each way, lowest to highest fifth of the search part')
    print(fifths.sort_index().round(1).to_string())
    for title in [title for title, _ in chosen] + list(ways):
        both = table[(table['condition'] == title) & table['group'].isin(check)]
        holds[title] = bool(len(both) == 2 and (both['more'] >= 5).all() and (both['from'] > 0).all())
    print('\nconditions that hold in both check groups:', [title for title, ok in holds.items() if ok] or 'none')

    # how much of the search part is left later: all conditions, for information (nothing is chosen from it)
    single = pd.DataFrame({'condition': [label(name) for name in names], 'days': counts.sum(axis=0), 'search': mean, 't': t})
    for name, part in check.items():
        single[name] = t_of(*per_quarter(conditions(part, cuts)[1], excess_of(part), part['quarter'].to_numpy()))[0]
    single.to_csv(os.path.join(RESULTS, 'before_a_rise_single.csv'), sep=';', index=False)
    print('\nrank correlation of the excess of all conditions with the search part:',
          {name: round(single['search'].corr(single[name], method='spearman'), 2) for name in check},
          '| between the two check groups:', round(single['same stocks'].corr(single['other stocks'], method='spearman'), 2))
    for name in ('search', *check):
        print(f'{name}: excess of the conditions, 5 to 95 %: {single[name].quantile(.05):+.1f} to {single[name].quantile(.95):+.1f} points')

    stocks = days[days['group'].isin(('neutral', 'other'))].reset_index(drop=True)
    before_large_moves(stocks, *conditions(stocks, cuts)).to_csv(
        os.path.join(RESULTS, 'before_a_rise_large.csv'), sep=';', index=False)

    if any(holds.values()):
        prices = {ticker: df for name in ('neutral', 'fresh_fx', 'assets') for ticker, (_, df) in load(name).items()}
        for name, part in check.items():
            x, events = conditions(part, cuts)[1], []
            days_with = {title: x[:, index].min(axis=1) > 0 for title, index in chosen}
            days_with.update({title: way(part, x) >= steps[title][3] for title, way in ways.items()})
            for title in days_with:
                if holds[title]:
                    for row in part[days_with[title]].itertuples():
                        events.append(dict(forward(prices[row.asset], row.t, 1, (20, HORIZON)), asset=row.asset, t=row.t,
                                           date=row.date, sign=1, kind=title))
            if events:
                base = {ticker: baseline(prices[ticker], (20, HORIZON)) for ticker in part['asset'].unique()}
                judge(pd.DataFrame(events), base, (20, HORIZON), trials_total(OWN_TRIALS, TEST), name)


if __name__ == '__main__':
    main()
