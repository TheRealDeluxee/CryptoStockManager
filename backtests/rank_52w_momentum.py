"""Backtest (planned 01/12/2026, docs/dev/backtesting.md): ranking by nearness to the 52-week high
(George & Hwang 2004), by momentum 12-1 months and by both. At every month end the stocks are ranked; the best
third is bought at the next open and held 3 (and 6) months, compared with all stocks of the same month.
Universes 'assets' and 'neutral'. Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/rank_52w_momentum.py [assets|neutral]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (COSTS, RESULTS, deflated_sharpe, load_prices, pbo, print_robustness, ranking_report,   # noqa: E402
                    release, setup, universe)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func, cl = setup()
HOLD = {'3 months': 63, '6 months': 126}   # trading days


def run(universe_name):
    data = load_prices(universe(universe_name), universe_name)
    rows = []
    for ticker, (name, df) in data.items():
        close = df['Price'].astype(float)
        high = (df['PriceHigh'] if 'PriceHigh' in df else df['Price']).astype(float)
        frame = pd.DataFrame({'date': df['Date'], 'close': close,
                              'open_next': df['PriceOpen'].shift(-1) if 'PriceOpen' in df else close.shift(-1),
                              'near52': close / high.rolling(252).max(),                      # 1.0 = at the high
                              'mom12': close.shift(21) / close.shift(252) - 1})                # 12-1 months
        for label, days in HOLD.items():
            frame[label] = close.shift(-days) / frame['open_next'] - 1
        frame['next month'] = close.shift(-21) / frame['open_next'] - 1   # for the IC (rule 14), no overlap
        frame['month'] = frame['date'].dt.to_period('M')
        month_end = frame.groupby('month').tail(1)
        month_end = month_end.assign(ticker=ticker)
        rows.append(month_end)
    panel = pd.concat(rows).dropna(subset=['near52', 'mom12'])
    results = []
    for month, group in panel.groupby('month'):
        if len(group) < 15:
            continue
        group = group.assign(rank_52=group['near52'].rank(pct=True), rank_mom=group['mom12'].rank(pct=True))
        group['rank_both'] = (group['rank_52'] + group['rank_mom']) / 2
        for rule in ('rank_52', 'rank_mom', 'rank_both'):
            top = group[group[rule] >= 2 / 3]
            for label in HOLD:
                valid = group[label].notna()
                if valid.sum() < 15:
                    continue
                results.append({'month': month.to_timestamp(), 'rule': rule, 'hold': label,
                                'best third %': top.loc[top[label].notna(), label].mean() * 100 - COSTS,
                                'all %': group.loc[valid, label].mean() * 100 - COSTS})   # same costs for both
    res = pd.DataFrame(results)
    res['best - all'] = res['best third %'] - res['all %']
    res.to_csv(os.path.join(RESULTS, f'rank_52w_momentum_{universe_name}.csv'), sep=';', index=False)
    middle = res['month'].sort_values().iloc[len(res) // 2]
    out = []
    for (rule, hold), group in res.groupby(['rule', 'hold']):
        step = 3 if hold == '3 months' else 6            # rule 6: non-overlapping periods only
        for part, g in (('all', group), ('first half', group[group['month'] < middle]),
                        ('second half', group[group['month'] >= middle])):
            independent = g.sort_values('month')['best - all'].iloc[::step]
            t = independent.mean() / (independent.std(ddof=1) / np.sqrt(len(independent))) if len(independent) > 2 else np.nan
            out.append({'rule': rule, 'hold': hold, 'part': part, 'months': len(g), 'independent': len(independent),
                        'best third %': g['best third %'].mean(), 'all %': g['all %'].mean(),
                        'best - all': g['best - all'].mean(), 'best - all (independent)': independent.mean(),
                        'best wins %': (g['best - all'] > 0).mean() * 100, 't': t})
    table = pd.DataFrame(out)   # exact values: rule 10 decides on them, rounded only for printing
    pd.set_option('display.width', 220)
    print(f"\n== {universe_name}: {len(data)} stocks ==")
    print(table.round(2).to_string(index=False))
    # rule 10 for rankings: in both halves at least 1 point per 3 months better than all, measured on the
    # non-overlapping periods only (the table's 'independent' sample), 30 of them in all, 15 per half
    rule10 = {}
    for (rule, hold), g in table[table['hold'] == '3 months'].groupby(['rule', 'hold']):
        halves = g[g['part'] != 'all']
        total = g[g['part'] == 'all']
        enough = int(total['independent'].iloc[0]) >= 30 and len(halves) == 2 and (halves['independent'] >= 15).all()
        if not enough:
            rule10[rule] = 'too few independent cases – no conclusion'
        else:
            rule10[rule] = 'economic edge in both halves' if (halves['best - all (independent)'] >= 1).all() else 'no edge'

    # rule 14: rank correlation (IC) of the factor with the return of the next month, thirds in order?
    panel = panel.assign(date=panel['month'].dt.to_timestamp(), asset=panel['ticker'])
    print('\nIC with the next month (rule 14):')
    for factor in ('near52', 'mom12'):
        summary, _ = ranking_report(panel, factor, 'next month')
        print(f"  {factor}: " + ', '.join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                         for k, v in summary.items()))
    # rule 9: deflated Sharpe ratio, every variant of the idea counts as a trial (3 rules x 2 holding periods,
    # plus 2 variants of the momentum test of 30/11/2026). Each variant on its non-overlapping periods; the
    # Sharpe ratios of the variants are made comparable per year (3 months: 4 periods, 6 months: 2), their
    # variance is converted back to the period of each series.
    trials = res.groupby(['rule', 'hold'])
    per_year = {'3 months': 4, '6 months': 2}
    series = {key: g.sort_values('month')['best - all'].iloc[::3 if key[1] == '3 months' else 6].reset_index(drop=True)
              for key, g in trials}
    yearly = [x.mean() / x.std(ddof=1) * np.sqrt(per_year[key[1]]) for key, x in series.items() if len(x) > 2]
    variance_year = float(np.var(yearly, ddof=1))
    n_trials = len(series) + 2
    # rule 9: PBO over the 6 variants (monthly series of best minus all, CSCV)
    matrix = res.pivot_table(index='month', columns=['rule', 'hold'], values='best - all').sort_index()
    pbo_value = pbo(matrix)
    print(f"\nPBO over {matrix.shape[1]} variants: {pbo_value:.2f}")
    print(f"Deflated Sharpe ratio (rule 9, {n_trials} trials, at least 0.95 = edge) and decision:")
    for key, x in series.items():
        dsr = deflated_sharpe(x, n_trials, variance_year / per_year[key[1]])
        decision = release(rule10.get(key[0], 'only the 3-month holding is judged by rule 10')
                           if key[1] == '3 months' else 'only the 3-month holding is judged by rule 10', dsr, pbo_value)
        print(f"  {key[0]} {key[1]}: DSR {dsr:.3f} · rule 10: {rule10.get(key[0]) if key[1] == '3 months' else '-'}"
              f" · {decision}")
    # rules 16-18, 20 on the non-overlapping 3-month periods: best third minus all
    for (rule, hold), group in trials:
        if hold != '3 months':
            continue
        periods = group.sort_values('month').iloc[::3]
        print_robustness([{'date': m, 'ret': r, 'days': 63} for m, r in zip(periods['month'], periods['best - all'])],
                         f"{rule}: best third minus all, per 3 months")


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['assets', 'neutral']):
        run(name)
