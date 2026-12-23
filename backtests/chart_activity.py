"""Count, no signal and no return (docs/dev/backtesting.md "How often each value of Chart Activity comes"): how often
each value from -15 to +15 comes (Chart Activity of the beta 0.1.42b2; since then it runs from 0 to 15, counted by
situation.py), by kind of asset; the old chart score (1-10, the place of the same number among its
last 100) next to it; how often an ordinary value hides a figure at its limit; how long a rare value lasts.
Price files of 20/12/2026; they hold one ETF only, so twelve large US ETFs (a fixed list, not chosen by performance) are
loaded once from Yahoo in their own currency, as CaSa analyses them. Not part of the program.
Run: python backtests/chart_activity.py"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT   # noqa: E402
import old_score   # noqa: E402

sys.path.insert(0, ROOT)
import func   # noqa: E402

UNIVERSES = ('assets', 'neutral', 'crypto')
KINDS = ('Stocks', 'ETFs', 'Crypto')
WINDOW = 100
COLUMNS = ('RSI14', 'SMA7', 'VMA7', 'ROC5', 'VROC5')
CHECKS = 300   # days compared with the functions of the program
WORDS = ((10, 'extremely high', 'extremely low'), (7, 'unusually high', 'unusually low'), (5, 'high', 'low'),
         (3, 'above normal', 'below normal'), (1, 'slightly above normal', 'slightly below normal'))   # of that beta
ETFS = ('SPY', 'QQQ', 'IWM', 'EFA', 'EEM', 'XLK', 'XLF', 'XLE', 'XLV', 'GLD', 'TLT', 'VNQ')


def word(value):
    return next((high if value > 0 else low for limit, high, low in WORDS if abs(value) >= limit), 'normal')


def points(series, invert):
    """-3..+3 from the position within the last 100 values, as func.calc_stat_limits."""
    values = series.replace([np.inf, -np.inf], np.nan)
    window = values.rolling(WINDOW, min_periods=WINDOW)
    position = (window.rank(method='max', pct=True) * 100).round(2)
    if invert:
        position = 100 - position
    result = np.select([position <= 10, position <= 20, position <= 30, position >= 90, position >= 80, position >= 70],
                       [-3, -2, -1, 3, 2, 1], 0)
    result = pd.Series(result, index=series.index, dtype=float).where(position.notna())
    return result.mask(window.max() == window.min(), 0)


def pair(price, volume):
    """Price with its volume, as old_score.with_volume."""
    volume = volume.fillna(0)
    both = np.where(price > 0, price + volume, np.where(price < 0, price - volume, 0))
    return pd.Series(np.where(volume < 0, 0, both), index=price.index).where(price.notna())


def days_of(full):
    part = {column: points(full[column], column == 'RSI14') for column in COLUMNS}
    trend, move = pair(part['SMA7'], part['VMA7']), pair(part['ROC5'], part['VROC5'])
    score = part['RSI14'] + trend + move
    upto = score.rolling(WINDOW, min_periods=WINDOW).rank(method='max')
    return pd.DataFrame({'activity': score, 'rsi': part['RSI14'], 'trend': trend, 'move': move, 'move_line': full['ROC5'],
                         'old': np.ceil((upto / WINDOW * 10).round(6)).clip(1, 10)})


def etf_words(tickers):
    """{ticker: True for an ETF}, asked once and kept in the results folder."""
    path = os.path.join(RESULTS, 'chart_activity_etf.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as file:
            return json.load(file)
    words = {ticker: func.is_etf(ticker) for ticker in tickers}
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(words, file)
    return words


def etf_prices():
    """{ticker: daily prices of ten years}, loaded once and kept in the results folder."""
    path = os.path.join(RESULTS, 'chart_activity_etfs.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as file:
            return pickle.load(file)
    prices = {}
    for ticker in ETFS:
        raw = yf.Ticker(ticker).history(period='10y', auto_adjust=False, timeout=30).dropna(
            subset=['Close']).iloc[:-1]   # without a running day
        prices[ticker] = pd.DataFrame({'Date': raw.index.tz_localize(None), 'Price': raw['Close'].to_numpy(float),
                                       'PriceHigh': raw['High'].to_numpy(float), 'PriceLow': raw['Low'].to_numpy(float),
                                       'Volume': raw['Volume'].to_numpy(float)})
    with open(path, 'wb') as file:
        pickle.dump(prices, file)
    return prices


def load():
    data = {}
    for universe in UNIVERSES:
        with open(os.path.join(RESULTS, f'prices_{universe}_v3.pkl'), 'rb') as file:
            for ticker, (_name, frame) in pickle.load(file).items():
                data.setdefault(ticker, (universe, frame))
    etf = etf_words([ticker for ticker, (universe, _) in data.items() if universe == 'assets'])
    for ticker, frame in etf_prices().items():
        data[ticker] = ('etf', frame)
        etf[ticker] = True
    rows, fulls = [], {}
    for ticker, (universe, frame) in data.items():
        full = func.calc_indicator_fuctions(frame.copy().reset_index(drop=True))
        days = days_of(full)
        kind = 'Crypto' if universe == 'crypto' else 'ETFs' if etf.get(ticker) else 'Stocks'
        rows.append(days.assign(asset=ticker, kind=kind, day=np.arange(len(days))))
        fulls[ticker] = full
    return pd.concat(rows, ignore_index=True).dropna(subset=['activity', 'old']), fulls


def check(days, fulls):
    """The same days with the functions of the program: the value must be equal."""
    for row in days.sample(CHECKS, random_state=1).itertuples():
        window = func.cut_to_window(fulls[row.asset].iloc[:row.day + 1])
        assert old_score.score_only(window) == row.activity, (row.asset, row.day)
    print(f'{CHECKS} random days: the number as that version of the program gave it\n')


def share(mask):
    return f'{mask.mean() * 100:.1f} %'


def spells(days, reached):
    """Lengths of the unbroken runs of days on which `reached` is true."""
    lengths = []
    for _, one in reached.groupby(days['asset']):
        edges = np.flatnonzero(np.diff(np.r_[False, one.to_numpy(), False]))
        lengths += list(edges[1::2] - edges[::2])
    return np.array(lengths)


def by_kind(days, values):
    table = values.groupby(days['kind']).value_counts(normalize=True).unstack(0).mul(100)
    table['All'] = values.value_counts(normalize=True) * 100
    return table


def report(days):
    value = days['activity']
    print(f"{len(days):,} days, {days['asset'].nunique()} assets: "
          + ', '.join(f"{kind} {group['asset'].nunique()} ({len(group):,} days)" for kind, group in days.groupby('kind')))
    print('\nshare of days in %, Chart Activity:')
    print(by_kind(days, value).sort_index(ascending=False).round(2).to_string())
    words = value.map(word)
    order = list(dict.fromkeys(word(x) for x in range(15, -16, -1)))
    print('\nshare of days in %, the words:')
    print(by_kind(days, words).reindex(order).round(1).to_string())
    for name, reached in (('0', value == 0), ('+7 and more', value >= 7), ('-7 and less', value <= -7)):
        one = reached.groupby(days['asset']).mean() * 100
        print(f'{name} per asset: median {one.median():.1f} %, middle 90 % of the assets {one.quantile(.05):.1f} to {one.quantile(.95):.1f} %')
    print('\nold chart score 1-10, share of days in %:', (days['old'].value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
    high = days[days['old'] >= 8]
    print('  Chart Activity on the days of the old 8 to 10 (high): 0 and less', share(high['activity'] <= 0), '| +1 to +2',
          share(high['activity'].between(1, 2)), '| +3 to +6', share(high['activity'].between(3, 6)), '| +7 and more', share(high['activity'] >= 7))
    print('  the same +2 was between', *(int(x) for x in days[value == 2]['old'].quantile([.05, .95])), 'of 10 (middle 90 % of the days)')
    print('\nwhat stands behind it')
    print('  +5 and more: 5-day line falling on', share(days[value >= 5]['move_line'] < 0), '| -5 and less: 5-day line rising on',
          share(days[value <= -5]['move_line'] > 0))
    for name, middle in (('0', days[value == 0]), ('-2 to +2', days[value.abs() <= 2])):
        limit = (middle['rsi'].abs() == 3) | (middle['trend'].abs() >= 4) | (middle['move'].abs() >= 4)
        print(f'  {name}: a part at its limit (RSI14 3 points, a pair 4 or more) on', share(limit))
    for name, reached in (('+7 and more', value >= 7), ('-7 and less', value <= -7)):
        length = spells(days, reached)
        print(f'  {name} lasts: median {np.median(length):.0f} day(s), 90 % at most {np.quantile(length, .9):.0f}; '
              f'{len(length) / (len(days) / 252):.1f} times a year per asset')
    change = days.groupby('asset')['activity'].diff().abs().dropna()
    print('  change from day to day: median', change.median(), '| 4 or more steps on', share(change >= 4))


def picture(days):
    """Old and new below each other, and the words by kind of asset."""
    plt = func.plt
    dark, high, low, grey = '#17324d', '#2a6fc4', '#b8560b', '#9aa5b1'
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 10.4))
    old = days['old'].value_counts(normalize=True).sort_index() * 100
    axes[0].bar(old.index, old.values, color=grey, width=0.72)
    axes[0].set_title('Before: chart score 1 to 10', loc='left', fontweight='bold', color=dark, fontsize=12)
    new = (days['activity'].value_counts(normalize=True) * 100).reindex(range(-15, 16), fill_value=0)
    axes[1].bar(new.index, new.values, color=[high if value > 0 else low if value < 0 else grey for value in new.index], width=0.72)
    axes[1].set_title('Now: Chart Activity \u221215 to +15', loc='left', fontweight='bold', color=dark, fontsize=12)
    for axis, values, least in ((axes[0], old, 0), (axes[1], new, 0.5)):
        for x, value in values.items():
            if value >= least:
                axis.text(x, value + 0.35, f'{value:.0f}', ha='center', fontsize=9, color=dark)
        axis.set_ylim(0, values.max() + 2.5)
    steps = ['10 and\nmore', '7 to 9', '5 to 6', '3 to 4', '1 to 2', '0']
    size = pd.cut(days['activity'].abs(), [-1, 0, 2, 4, 6, 9, 15], labels=steps[::-1])
    for offset, (kind, colour) in zip((-0.27, 0, 0.27), zip(KINDS, (dark, high, '#d98a3d'))):
        one = size[days['kind'] == kind].value_counts(normalize=True).reindex(steps[::-1]) * 100
        axes[2].bar(np.arange(6) + offset, one.values, width=0.25, color=colour, label=kind)
    axes[2].set_title('Distance from 0, by kind of asset', loc='left', fontweight='bold', color=dark, fontsize=12)
    axes[2].legend(frameon=False, fontsize=9, ncols=3, loc='upper right')
    axes[0].set_xticks(range(1, 11))
    axes[1].set_xticks(range(-15, 16, 3), [func.minus(f'{x:+d}') if x else '0' for x in range(-15, 16, 3)])
    axes[2].set_xticks(range(6), steps[::-1])
    for axis in axes:
        axis.set_ylabel('% of days', color=dark, fontsize=9)
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.grid(axis='y', color='#e3ebef', linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelsize=10, colors=dark)
    fig.text(0.01, 0.005, f"CaSa / {len(days):,} days of {days['asset'].nunique()} assets, ten years", fontsize=8.5, color='#5b6b7a')
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.4)
    path = os.path.join(RESULTS, 'chart_activity.png')
    fig.savefig(path, dpi=150, facecolor='white')
    print('\npicture:', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    all_days, histories = load()
    check(all_days, histories)
    report(all_days)
    picture(all_days)
