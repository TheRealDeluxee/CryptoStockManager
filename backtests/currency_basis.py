"""Backtest (written down 20/12/2026 before running, docs/dev/backtesting.md "Analysis in the trading currency"): the
alarms of the stocks on the prices in the currency of their exchange instead of the euro prices at each day's rate,
the outcome in euro as before. Euro side = the "new" events of data_correction.py (same code, same prices); the euro
stocks give the same signals in both and are not run again. Not part of the program; method:
docs/dev/backtesting.md.
Second test on new data (registered 20/12/2026 after the first was held back): 85 stocks outside the euro in no
universe of backtests/ (FRESH_FX), both sides computed here.
Run: python backtests/currency_basis.py run [assets neutral]
     python backtests/currency_basis.py compare
     python backtests/currency_basis.py fresh          (prices and both sides of fresh_fx)
     python backtests/currency_basis.py fresh-compare"""
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import all_alerts   # noqa: E402  (its settings: all alarms switched on, 10 % for Positive-5)
import data_correction   # noqa: E402  (the price files without filler rows, the euro events)
import rsi_method   # noqa: E402  (the memory of score_only)
from common import HOLDOUT, RESULTS, US_LARGE, baseline, forward, judge, load_prices, setup   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func = all_alerts.func
HISTORY, HORIZONS = all_alerts.HISTORY, all_alerts.HORIZONS
CODES = all_alerts.RISE | all_alerts.FALL
UNIVERSES = ('assets', 'neutral')
TRIALS = data_correction.TRIALS


def euro_prices(universe_name):
    """The euro prices of the data correction's "new" run: {ticker: (name, DataFrame)}."""
    return data_correction.variant(universe_name, 'new')


def foreign(df):
    """True for a stock whose exchange does not trade in euro (the day's factor differs from 1)."""
    if 'PriceNative' not in df:
        return False
    return bool(np.nanmax(np.abs(df['Price'] / df['PriceNative'] - 1)) > 0.001)


def market_prices(df):
    """The same bars in the currency of the exchange: close = PriceNative, open/high/low with the day's factor."""
    factor = df['PriceNative'] / df['Price']
    out = df.copy()
    for column in ('Price', 'PriceHigh', 'PriceLow', 'PriceOpen'):
        if column in out:
            out[column] = df[column] * factor
    return out


def signals_of(ticker, signal_df, outcome_df, asset_type):
    """All alarm events of one asset: alarms on signal_df, outcomes on outcome_df (as data_correction.signals_of)."""
    func.score_only = rsi_method.remembered_score_only()
    full = func.calc_indicator_fuctions(signal_df.copy().reset_index(drop=True))
    state = types.SimpleNamespace(alarm_prev={})
    events = []
    for t in range(HISTORY + 10, len(full) - max(HORIZONS) - 1):
        hist = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        try:
            rank = func.score_rank(hist)
            window = func.cut_to_window(hist)
            alarms, _, _ = func.alarm(window, ticker, False, 0, 0, 0, '100d', None, rank, None, asset_type)
        except Exception:
            continue
        try:
            sent = func.filter(alarms, state)
        except Exception:
            sent = alarms
        date = pd.Timestamp(outcome_df['Date'].iloc[t])
        for code in sent:
            if code not in CODES:
                continue
            sign = 1 if code in all_alerts.RISE else -1
            fwd = forward(outcome_df, t, sign, HORIZONS)
            if fwd is not None:
                events.append(dict(fwd, asset=ticker, t=t, date=date, sign=sign,
                                   kind=all_alerts.LABELS.get(code, code)))
    func.score_only = rsi_method.SCORE_ONLY
    return events


def events_path(universe_name):
    return os.path.join(RESULTS, f'currency_basis_events_{universe_name}.csv')


def run(universes):
    for universe_name in universes:
        events, start = [], time.time()
        for ticker, (name, df) in euro_prices(universe_name).items():
            if 'PriceLow' not in df or 'PriceOpen' not in df or not foreign(df):
                continue
            try:
                found = signals_of(ticker, market_prices(df), df, 'stock')
            except Exception as error:
                print(f"skip {ticker}: {error}", flush=True)
                continue
            events += found
            print(f"market {universe_name} {ticker}: {len(found)} signals ({time.time() - start:.0f} s)", flush=True)
        pd.DataFrame(events).to_csv(events_path(universe_name), sep=';', index=False)
        print(f"market {universe_name}: done ({time.time() - start:.0f} s)", flush=True)


def compare():
    """Per universe and alarm, for all stocks and the non-euro ones: signals in euro and in the trading currency,
    came / went / stayed, the excess over the baseline after 60 days (independent cases; all and both halves) and
    the decision of rule 10."""
    pd.set_option('display.width', 250)
    rows = []
    for universe_name in UNIVERSES:
        if not os.path.exists(events_path(universe_name)):
            continue
        data = euro_prices(universe_name)
        non_euro = {ticker for ticker, (_, df) in data.items() if foreign(df)}
        base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()
                if 'PriceLow' in df and 'PriceOpen' in df}
        euro = pd.read_csv(data_correction.events_path(universe_name, 'new'), sep=';', parse_dates=['date'])
        market_foreign = pd.read_csv(events_path(universe_name), sep=';', parse_dates=['date'])
        market = pd.concat([euro[~euro['asset'].isin(non_euro)], market_foreign], ignore_index=True)
        for scope, keep in (('all stocks', None), ('non-euro', non_euro)):
            frames = {'euro': euro, 'market': market}
            if keep is not None:
                frames = {which: frame[frame['asset'].isin(keep)] for which, frame in frames.items()}
            tables = {}
            for which, frame in frames.items():
                print(f"\n######## {universe_name} · {scope} · {which} ########")
                tables[which] = judge(frame, base, HORIZONS, TRIALS, f"{universe_name} · {scope} · {which}",
                                      random_test=False)
            keys = {which: set(zip(frame['asset'], frame['date'], frame['kind'])) for which, frame in frames.items()}
            for kind in sorted(set(tables['euro']) | set(tables['market'])):
                old = {key for key in keys['euro'] if key[2] == kind}
                new = {key for key in keys['market'] if key[2] == kind}
                row = {'universe': universe_name, 'scope': scope, 'alarm': kind, 'n euro': len(old),
                       'n market': len(new), 'stayed': len(old & new), 'went': len(old - new),
                       'came': len(new - old)}
                for which in ('euro', 'market'):
                    if kind not in tables[which]:
                        continue
                    table, decision = tables[which][kind]
                    for part, short in (('all', 'all'), ('first half', 'h1'), ('second half', 'h2')):
                        match = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
                        row[f'excess {short} {which}'] = match['excess %'].iloc[0] if len(match) and \
                            'excess %' in match else np.nan
                        if part == 'all' and 'independent' in match:
                            row[f'independent {which}'] = match['independent'].iloc[0] if len(match) else np.nan
                    row[f'decision {which}'] = decision
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULTS, 'currency_basis_compare.csv'), sep=';', index=False)
    print("\n== Euro vs. trading currency: 60 days, independent cases (excess over the baseline in points) ==")
    print(result.round(2).to_string(index=False))


# Second test on new data (written down 20/12/2026 before any of these prices was loaded): only stocks outside the
# euro and in no universe of backtests/ - the S&P 100 members not in common.US_LARGE, 20 of the largest of the
# FTSE 100, 10 of the Nikkei 225, 5 of the TSX, 5 of the Hang Seng, 3 of the ASX; the stocks of assets.ini are left
# out. The hold-out stocks (rule 21) are not used.
FRESH_FX = ['ABT', 'ACN', 'AIG', 'AMT', 'AVGO', 'BK', 'BKNG', 'BMY', 'CHTR', 'CL', 'CMCSA', 'COF', 'COP', 'CVS', 'DHR',
            'DUK', 'EMR', 'F', 'FDX', 'GD', 'GM', 'INTU', 'ISRG', 'KHC', 'LIN', 'LOW', 'MDLZ', 'MET', 'MO', 'NEE',
            'NOW', 'PLTR', 'PM', 'PYPL', 'SCHW', 'SO', 'SPG', 'TGT', 'TMUS', 'TSLA', 'UNP', 'USB',
            'SHEL.L', 'AZN.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'GSK.L', 'RIO.L', 'REL.L', 'DGE.L', 'BATS.L', 'LSEG.L',
            'NG.L', 'GLEN.L', 'RKT.L', 'LLOY.L', 'BARC.L', 'VOD.L', 'PRU.L', 'TSCO.L', 'CPG.L',
            '7203.T', '6758.T', '8306.T', '9984.T', '6861.T', '9432.T', '8035.T', '4063.T', '9983.T', '6501.T',
            'RY.TO', 'TD.TO', 'ENB.TO', 'CNR.TO', 'CP.TO',
            '0700.HK', '0005.HK', '1299.HK', '0941.HK', '0388.HK',
            'BHP.AX', 'CBA.AX', 'CSL.AX']
FRESH_NAME = 'fresh_fx'


def fresh_universe():
    """[(name, kind, ticker)] of FRESH_FX without the stocks of assets.ini and of the other universes."""
    _, cl = setup()
    own = {s.upper() for (kind, s) in cl.read_assets()}
    used = set(US_LARGE) | set(HOLDOUT)
    return [(s, 'stock', s) for s in FRESH_FX if s.upper() not in own and s not in used]


def fresh_path(which):
    return os.path.join(RESULTS, f'currency_basis_events_{FRESH_NAME}_{which}.csv')


def both_sides(task):
    """Worker: the events of one stock on its euro prices and on the prices of its exchange (outcome in euro)."""
    ticker, df = task
    start = time.time()
    return ticker, signals_of(ticker, df, df, 'stock'), signals_of(ticker, market_prices(df), df, 'stock'), \
        time.time() - start


def run_fresh():
    """Loads the prices of fresh_fx (10 years, today's code) and computes both sides, in parallel."""
    data = load_prices(fresh_universe(), FRESH_NAME)
    tasks = [(ticker, df) for ticker, (_, df) in data.items()
             if 'PriceLow' in df and 'PriceOpen' in df and foreign(df)]
    print(f"{len(tasks)} of {len(data)} loaded stocks outside the euro", flush=True)
    euro, market, start = [], [], time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(12, (os.cpu_count() or 2) - 2))) as pool:
        futures = [pool.submit(both_sides, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            try:
                ticker, found_euro, found_market, seconds = future.result()
            except Exception as error:
                print(f"skip: {error}", flush=True)
                continue
            euro += found_euro
            market += found_market
            print(f"{number}/{len(tasks)} {ticker}: {len(found_euro)} / {len(found_market)} signals "
                  f"({seconds:.0f} s; {time.time() - start:.0f} s in all)", flush=True)
    pd.DataFrame(euro).to_csv(fresh_path('euro'), sep=';', index=False)
    pd.DataFrame(market).to_csv(fresh_path('market'), sep=';', index=False)
    print(f"{FRESH_NAME}: done ({time.time() - start:.0f} s)", flush=True)


def compare_fresh():
    """The table of the first test for fresh_fx and the registered rule: held back when an alarm with at least 30
    independent cases has an excess at least 1 point lower in both halves, or a decision of rule 10 goes from edge to
    no edge."""
    pd.set_option('display.width', 250)
    data = load_prices(fresh_universe(), FRESH_NAME)
    base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()
            if 'PriceLow' in df and 'PriceOpen' in df}
    frames = {which: pd.read_csv(fresh_path(which), sep=';', parse_dates=['date']) for which in ('euro', 'market')}
    tables = {}
    for which, frame in frames.items():
        print(f"\n######## {FRESH_NAME} · {which} ########")
        tables[which] = judge(frame, base, HORIZONS, TRIALS, f"{FRESH_NAME} · {which}", random_test=False)
    keys = {which: set(zip(frame['asset'], frame['date'], frame['kind'])) for which, frame in frames.items()}
    rows, hits = [], []
    for kind in sorted(set(tables['euro']) | set(tables['market'])):
        old = {key for key in keys['euro'] if key[2] == kind}
        new = {key for key in keys['market'] if key[2] == kind}
        row = {'alarm': kind, 'n euro': len(old), 'n market': len(new), 'stayed': len(old & new),
               'went': len(old - new), 'came': len(new - old)}
        for which in ('euro', 'market'):
            if kind not in tables[which]:
                continue
            table, decision = tables[which][kind]
            for part, short in (('all', 'all'), ('first half', 'h1'), ('second half', 'h2')):
                match = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)]
                row[f'excess {short} {which}'] = match['excess %'].iloc[0] if len(match) and 'excess %' in match \
                    else np.nan
                if part == 'all':
                    row[f'independent {which}'] = match['independent'].iloc[0] if len(match) and 'independent' in match \
                        else np.nan
            row[f'decision {which}'] = decision
        rows.append(row)
        lower = all(row.get(f'excess {h} market', np.nan) <= row.get(f'excess {h} euro', np.nan) - 1
                    for h in ('h1', 'h2'))
        enough = min(row.get('independent euro', 0) or 0, row.get('independent market', 0) or 0) >= 30
        if lower and enough:
            hits.append(f"{kind}: excess at least 1 point lower in both halves")
        edge = {which: 'rule 10: no edge' not in str(row.get(f'decision {which}', 'rule 10: no edge'))
                and 'too few' not in str(row.get(f'decision {which}', 'too few'))
                and 'no cases' not in str(row.get(f'decision {which}', 'no cases')) for which in ('euro', 'market')}
        if edge['euro'] and not edge['market']:
            hits.append(f"{kind}: rule 10 from edge to no edge")
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULTS, 'currency_basis_compare_fresh.csv'), sep=';', index=False)
    print(f"\n== {FRESH_NAME}: euro vs. trading currency, 60 days, independent cases (excess in points) ==")
    print(result.round(2).to_string(index=False))
    print("\nRegistered rule: " + ('HELD BACK - ' + '; '.join(hits) if hits else 'no criterion hit - SWITCH'))


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'run':
        run(sys.argv[2:] or UNIVERSES)
    elif command == 'compare':
        compare()
    elif command == 'fresh':
        run_fresh()
    elif command == 'fresh-compare':
        compare_fresh()
    else:
        print(__doc__)
