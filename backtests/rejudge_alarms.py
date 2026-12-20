"""The eight alarms judged again after the repairs of the external review of 20/12/2026 (H1: the release hurdle,
H2: the baseline outside the signal windows and the market figure; docs/dev/backtesting.md "Baseline without the
signal windows"). The events are the "new" ones of data_correction.py (the program's code of 20/12/2026, its
prices); nothing is searched again, no trial. Not part of the program.
Run: python backtests/rejudge_alarms.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_correction   # noqa: E402
from common import RESULTS, baseline, judge   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

HORIZONS, TRIALS = data_correction.HORIZONS, data_correction.TRIALS


def main():
    pd.set_option('display.width', 250)
    before = pd.read_csv(os.path.join(RESULTS, 'data_correction_compare.csv'), sep=';')
    rows = []
    for universe_name in data_correction.UNIVERSES:
        data = data_correction.variant(universe_name, 'new')
        base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()
                if 'PriceLow' in df and 'PriceOpen' in df}
        events = pd.read_csv(data_correction.events_path(universe_name, 'new'), sep=';', parse_dates=['date'])
        print(f"\n######## {universe_name} ########")
        tables = judge(events, base, HORIZONS, TRIALS, universe_name)
        for kind, (table, decision) in tables.items():
            row = {'universe': universe_name, 'alarm': kind}
            for part, short in (('all', 'all'), ('first half', 'h1'), ('second half', 'h2')):
                match = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
                row[f'excess {short}'] = match['excess %'].iloc[0] if len(match) and 'excess %' in match else np.nan
            match = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == 'all')]
            for column in ('t', 't overlap', 'market excess %', 'market t'):
                row[column] = match[column].iloc[0] if len(match) and column in match else np.nan
            old = before[(before['universe'] == universe_name) & (before['alarm'] == kind)]
            row['excess all before'] = old['excess all new'].iloc[0] if len(old) else np.nan
            row['decision'] = decision
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULTS, 'rejudge_alarms.csv'), sep=';', index=False)
    print("\n== The alarms after the repairs (60 days, independent cases, points) ==")
    print(result.drop(columns='decision').round(2).to_string(index=False))
    print(result[['universe', 'alarm', 'decision']].to_string(index=False))


if __name__ == '__main__':
    main()
