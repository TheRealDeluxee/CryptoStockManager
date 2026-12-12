"""Backtest: momentum (Kommer, Jegadeesh/Titman) with the stocks of assets.ini. Not part of the program; method: docs/dev/backtesting.md.
At every month end the stocks are ranked by their return over the last 12 months without the last month
(12-1) and over 6 months without the last month (6-1), prices in EUR. Then: how did the best third, the
worst third and the average of all do in the 3 (and 6) months after? Also time-series momentum: own 12-1
return above zero -> next 3 months compared with an average 3 months of the same stock.
Caution: the list is today's choice (survivorship bias, winners like Nvidia are in it)."""
import os
import pickle
import sys

# the CaSa folder (this script is in backtests/); output into backtests/results/ (local, .gitignore)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT)   # assets.ini
RESULTS = os.path.join(ROOT, 'backtests', 'results')
os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd

import classes as cl
import func

func.log_print = lambda *a, **k: None
HERE = RESULTS
CACHE = os.path.join(HERE, 'momentum_prices.pkl')

if os.path.exists(CACHE):
    prices = pickle.load(open(CACHE, 'rb'))
else:
    prices = {}
    for (kind, symbol), name in cl.read_assets().items():
        if kind != 'stock':
            continue
        try:
            df = func.get_stock(symbol.upper(), '10y')
        except Exception as error:
            print('skip', symbol, error, flush=True)
            continue
        if df is None or len(df) < 400:
            print('skip', symbol, 'too short', flush=True)
            continue
        series = pd.Series(df['Price'].to_numpy(float), index=pd.to_datetime(df['Date']).dt.tz_localize(None).dt.normalize())
        prices[symbol.upper()] = series[~series.index.duplicated(keep='last')]
        print(symbol, len(series), flush=True)
    pickle.dump(prices, open(CACHE, 'wb'))

panel = pd.DataFrame(prices).sort_index().ffill(limit=5)
month_ends = panel.resample('ME').last().index
month_ends = [d for d in month_ends if d <= panel.index[-1]]
monthly = panel.reindex(panel.index.union(month_ends)).ffill().loc[month_ends]
print(f"\n{panel.shape[1]} stocks, {panel.index[0]:%Y} to {panel.index[-1]:%Y}, {len(monthly)} month ends")

rows = []
for i in range(12, len(monthly) - 3):
    now = monthly.iloc[i]
    m12 = monthly.iloc[i - 1] / monthly.iloc[i - 12] - 1       # 12-1: without the last month
    m6 = monthly.iloc[i - 1] / monthly.iloc[i - 6] - 1         # 6-1
    f3 = monthly.iloc[i + 3] / now - 1
    f6 = monthly.iloc[i + 6] / now - 1 if i + 6 < len(monthly) else pd.Series(np.nan, index=now.index)
    ok = m12.notna() & f3.notna() & now.notna()
    if ok.sum() < 15:
        continue
    for label, signal in (('12-1', m12), ('6-1', m6)):
        s = signal[ok]
        top = s >= s.quantile(2 / 3)
        bottom = s <= s.quantile(1 / 3)
        rows.append({'date': monthly.index[i], 'rule': label, 'n': int(ok.sum()),
                     'all3': f3[ok].mean() * 100, 'top3': f3[ok][top].mean() * 100, 'bottom3': f3[ok][bottom].mean() * 100,
                     'all6': f6[ok].mean() * 100, 'top6': f6[ok][top].mean() * 100, 'bottom6': f6[ok][bottom].mean() * 100})
res = pd.DataFrame(rows)


def summary(group, horizon):
    diff = group[f'top{horizon}'] - group[f'all{horizon}']
    diff = diff.dropna()
    # non-overlapping periods only (every 3rd or 6th month): honest number of independent cases
    step = int(horizon)
    independent = diff.iloc[::step]
    t = independent.mean() / (independent.std(ddof=1) / np.sqrt(len(independent))) if len(independent) > 2 else np.nan
    return pd.Series({'months': len(diff), 'best third %': group[f'top{horizon}'].mean(),
                      'all %': group[f'all{horizon}'].mean(), 'worst third %': group[f'bottom{horizon}'].mean(),
                      'best - all': diff.mean(), 'best wins %': (diff > 0).mean() * 100,
                      'independent': len(independent), 't': t})


pd.set_option('display.width', 200)
for horizon in ('3', '6'):
    print(f"\n== next {horizon} months (average return per period, in EUR) ==")
    print(res.groupby('rule').apply(lambda g: summary(g, horizon)).round(2).to_string())
    for half, part in (('first half', res[res.date < res.date.median()]), ('second half', res[res.date >= res.date.median()])):
        print(f"  {half}:", part.groupby('rule').apply(lambda g: summary(g, horizon))[['best - all', 'best wins %']].round(2).to_dict('index'))

# time-series momentum: own 12-1 return > 0
ts = []
for col in monthly.columns:
    m = monthly[col]
    for i in range(12, len(m) - 3):
        if np.isnan(m.iloc[i - 12]) or np.isnan(m.iloc[i + 3]):
            continue
        ts.append({'stock': col, 'up': m.iloc[i - 1] / m.iloc[i - 12] > 1, 'f3': (m.iloc[i + 3] / m.iloc[i] - 1) * 100})
ts = pd.DataFrame(ts)
print("\n== time-series momentum: own 12-1 return above / below zero, next 3 months ==")
print(ts.groupby('up')['f3'].agg(['count', 'mean', 'median', lambda x: (x > 0).mean() * 100]).round(2).to_string())

# today's ranking (12-1), for information
last = monthly.iloc[-1]
rank = (monthly.iloc[-2] / monthly.iloc[-13] - 1).dropna().sort_values(ascending=False) * 100
print("\n== today: 12-1 momentum ranking ==")
print(', '.join(f"{i + 1}. {s} {v:+.0f}%" for i, (s, v) in enumerate(rank.items())))
res.to_csv(os.path.join(HERE, 'momentum_results.csv'), sep=';', index=False)
