"""The two comparisons of the trading currency (20/12/2026) judged again with the rule for comparing two methods
(external review M4, docs/dev/backtesting.md "Comparing two methods"): euro = A, trading currency = B, per alarm
the difference of the mean excess after 60 days with its 95 % range over calendar weeks. Information only: the
decisions of 20/12/2026 stay. Not part of the program.
Run: python backtests/method_compare.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import currency_basis as cb   # noqa: E402
import data_correction   # noqa: E402
from common import RESULTS, baseline, compare_methods, load_prices   # noqa: E402

import pandas as pd   # noqa: E402

HORIZON = max(cb.HORIZONS)


def sides():
    """(test, base, euro events, trading-currency events) of the first test (non-euro stocks of assets and neutral)
    and of the second (fresh_fx)."""
    for universe_name in cb.UNIVERSES:
        data = cb.euro_prices(universe_name)
        non_euro = {ticker for ticker, (_, df) in data.items() if cb.foreign(df)}
        base = {ticker: baseline(df, cb.HORIZONS) for ticker, (_, df) in data.items()
                if 'PriceLow' in df and 'PriceOpen' in df}
        euro = pd.read_csv(data_correction.events_path(universe_name, 'new'), sep=';', parse_dates=['date'])
        market = pd.read_csv(cb.events_path(universe_name), sep=';', parse_dates=['date'])
        yield (f"first test, {universe_name}, non-euro", base, euro[euro['asset'].isin(non_euro)],
               market[market['asset'].isin(non_euro)])
    data = load_prices(cb.fresh_universe(), cb.FRESH_NAME)
    base = {ticker: baseline(df, cb.HORIZONS) for ticker, (_, df) in data.items()
            if 'PriceLow' in df and 'PriceOpen' in df}
    frames = [pd.read_csv(cb.fresh_path(which), sep=';', parse_dates=['date']) for which in ('euro', 'market')]
    yield "second test, fresh_fx", base, frames[0], frames[1]


def main():
    pd.set_option('display.width', 250)
    rows = []
    for test, base, euro, market in sides():
        for kind in sorted(set(euro['kind']) | set(market['kind'])):
            result = compare_methods(euro[euro['kind'] == kind], base, market[market['kind'] == kind], base, HORIZON)
            rows.append(dict({'test': test, 'alarm': kind}, **result))
            print(test, kind, result['verdict'], flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULTS, 'method_compare.csv'), sep=';', index=False)
    print("\n== Euro (A) against the trading currency (B), 60 days, independent cases, points ==")
    print(result.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
