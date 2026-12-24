"""What the line Situation shows since 0.1.42b9 (numbers, early stages, phases): counts only, no returns, no trial.
Every day is judged with the data up to this day, by the program's own functions. Rules: docs/dev/backtesting.md.

    python backtests/situation_line.py       128 stocks of both lists, 50 days in a row each, about a minute
"""
import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
warnings.filterwarnings('ignore')
import func  # noqa: E402
import phase_old as phases  # noqa: E402  (the method up to 0.1.42b11)
from phase_turn import jobs  # noqa: E402

DAYS = 50


def one(job):
    ticker, df = job
    data = func.exchange_prices(df).dropna(subset=['Price', 'PriceHigh', 'PriceLow']).reset_index(drop=True)
    full = func.calc_indicator_fuctions(data.copy())
    begin = int(np.random.default_rng(sum(map(ord, ticker)) + 1).integers(520, len(full) - DAYS))
    rows = []
    for t in range(begin, begin + DAYS):
        history = full.iloc[t - 249:t + 1].reset_index(drop=True)
        found = func.find_situations(history, func.chart_pattern(history), True)
        phase = phases.newest(data.iloc[t - 499:t + 1].reset_index(drop=True))
        first = func.main_situation(found) or phase
        rows.append((first['number'], first['kind'], first['percent'] is not None, sum(bool(f['number']) for f in found),
                     phase['number'], phase['percent'] is not None, len(func.situation_text(func.main_situation(found), phase)),
                     [f['name'] for f in found if not f['number']]))
    return rows


def main():
    work = {ticker: (ticker, df) for universe in ('neutral', 'assets') for ticker, df, _ in jobs(universe) if len(df) > 700}
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(one, work.values(), chunksize=1))
    rows = [row for stock in done for row in stock]
    share = lambda test: f'{100 * np.mean([test(row) for row in rows]):.1f} %'
    print(f'{len(done)} stocks, {len(rows)} days; longest line {max(row[6] for row in rows)} characters')
    print('complete situation', share(lambda r: r[1] not in ('phase', 'early stage')), '| early stage', share(lambda r: r[1] == 'early stage'),
          '| phase alone', share(lambda r: r[1] == 'phase'), 'of it forming', share(lambda r: r[1] == 'phase' and r[2]))
    print('two or more at once', share(lambda r: r[3] > 1), '| higher high', share(lambda r: 'higher high' in r[7]), '| lower low', share(lambda r: 'lower low' in r[7]))
    print('number changes in 60 days', round(60 * np.mean([a[0] != b[0] for stock in done for a, b in zip(stock, stock[1:])]), 1))
    print('phase', {number: f'{100 * n / len(rows):.0f} %' for number, n in sorted(Counter(row[4] for row in rows if not row[5]).items())},
          'forming', {number: f'{100 * n / len(rows):.0f} %' for number, n in sorted(Counter(row[4] for row in rows if row[5]).items())})
    print('complete, first in the line', {n: round(100 * c / len(rows), 1) for n, c in sorted(Counter(r[0] for r in rows if r[1] not in ('phase', 'early stage')).items())})
    print('early, first in the line', {n: round(100 * c / len(rows), 1) for n, c in sorted(Counter(r[0] for r in rows if r[1] == 'early stage').items())})


if __name__ == '__main__':
    main()
