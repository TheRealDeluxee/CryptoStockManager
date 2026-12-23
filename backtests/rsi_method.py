"""Backtest (written down 12/12/2026 before running, docs/dev/backtesting.md "RSI method"): CaSa's RSI with simple
14-day means (Cutler) against Wilder's smoothing (TradingView). Not a new signal, a check before a change: the score
contains the RSI rank, so the two alarms built on the score - Score>8 and Oversold - are run with both methods,
otherwise exactly as all_alerts.py (walk forward, func.alarm + func.filter, 20/60 days, baseline of the same asset,
independent cases), on the same prices. Switch rule: Wilder unless one alarm in one universe has with Wilder an
excess (independent cases, 60 days) at least 1 point lower in both halves. Trials: 2 methods x 2 alarms = 4.
Faster than all_alerts.py: func.activity_of is remembered per asset and day range (it depends only on the rows of a
window; `check` shows that the signals are the same as without it). The result of 12/12/2026 stands on the score of that
time (old_score.py); a run today tests the alarms of today.
Not part of the program; method: docs/dev/backtesting.md.
Run: python backtests/rsi_method.py prices                     (load the prices of assets and neutral once)
     python backtests/rsi_method.py check <ticker>             (memo = no memo, on one stock)
     python backtests/rsi_method.py run <assets|neutral|crypto> <cutler|wilder>
     python backtests/rsi_method.py compare
     python backtests/rsi_method.py lynch                      (the same events split by today's Lynch type)"""
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import all_alerts   # noqa: E402  (its settings: all alarms switched on, 10 % for Positive-5)
from common import RESULTS, baseline, evaluate, forward, judge, load_prices, trials_total, universe   # noqa: E402

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func = all_alerts.func
CUTLER = func.calculate_rsi
ACTIVITY_OF = func.activity_of
CODES = {'141', '151'}                       # Score>8, Oversold: the alarms built on the score
TEST = 'RSI method (Wilder vs. simple means)'
LIMIT = -1.0                                 # Wilder at least 1 point worse in both halves: keep the simple means
HISTORY, HORIZONS = all_alerts.HISTORY, all_alerts.HORIZONS


def wilder_average(values, window):
    """Wilder's running average (RMA, as TradingView's ta.rma): the simple mean of the first `window` values,
    then each new value with weight 1/window."""
    seed = values.rolling(window, min_periods=window).mean()
    valid = seed.notna().to_numpy()
    if not valid.any():
        return seed
    first = int(np.argmax(valid))
    start = values.astype(float).copy()
    start.iloc[:first] = np.nan
    start.iloc[first] = seed.iloc[first]
    return start.ewm(alpha=1 / window, adjust=False).mean()


def wilder_rsi(df, window=14):
    """The RSI as Wilder (1978) and TradingView; an unchanged price is neutral (50) as in CaSa."""
    delta = df['Price'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain, avg_loss = wilder_average(gain, window), wilder_average(loss, window)
    rsi = 100 - (100 / (1 + avg_gain / avg_loss))
    return rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def remembered_activity():
    """func.activity_of with a memory per asset: key = first date, last date and length of the window (all windows
    are rows of the same table of indicators; cut_to_window only adds columns)."""
    memory = {}

    def activity_of(df):
        if 'Date' not in df or df.empty:
            return ACTIVITY_OF(df)
        key = (df['Date'].iloc[0], df['Date'].iloc[-1], len(df))
        if key not in memory:
            memory[key] = ACTIVITY_OF(df)
        return memory[key]
    return activity_of


def signals_of(ticker, df, asset_type, memo=True):
    """Score>8 and Oversold events of one asset, as all_alerts.signals_of (without the trades)."""
    func.activity_of = remembered_activity() if memo else ACTIVITY_OF
    full = func.calc_indicator_fuctions(df.copy().reset_index(drop=True))
    state = types.SimpleNamespace(alarm_prev={})
    events = []
    for t in range(HISTORY + 10, len(full) - max(HORIZONS) - 1):
        hist = full.iloc[t - HISTORY + 1:t + 1].reset_index(drop=True)
        try:
            window = func.cut_to_window(hist)
            alarms, _, _ = func.alarm(window, ticker, False, 0, 0, 0, '100d', None, None, asset_type)
        except Exception:
            continue
        try:
            sent = func.filter(alarms, state)
        except Exception:
            sent = alarms
        date = pd.Timestamp(df['Date'].iloc[t])
        for code in sent:
            if code not in CODES:
                continue
            fwd = forward(df, t, 1, HORIZONS)
            if fwd is not None:
                events.append(dict(fwd, asset=ticker, t=t, date=date, sign=1, kind=all_alerts.LABELS.get(code, code)))
    func.activity_of = ACTIVITY_OF
    return events


def use(method):
    func.calculate_rsi = wilder_rsi if method == 'wilder' else CUTLER


def run(universe_name, method):
    use(method)
    data = load_prices(universe(universe_name), universe_name)
    asset_type = 'crypto' if universe_name == 'crypto' else 'stock'
    events, start = [], time.time()
    for ticker, (name, df) in data.items():
        if 'PriceLow' not in df or 'PriceOpen' not in df:
            continue
        try:
            found = signals_of(ticker, df, asset_type)
        except Exception as error:
            print(f"skip {ticker}: {error}", flush=True)
            continue
        events += found
        print(f"{method} {ticker}: {len(found)} signals ({time.time() - start:.0f} s)", flush=True)
    pd.DataFrame(events).to_csv(os.path.join(RESULTS, f'rsi_method_events_{universe_name}_{method}.csv'), sep=';',
                                index=False)
    print(f"{method} {universe_name}: done ({time.time() - start:.0f} s)", flush=True)


def compare():
    """Rules 9 and 10 per method, then the switch rule on the 60-day excess of the independent cases per half."""
    pd.set_option('display.width', 250)
    rows = []
    for universe_name in ('assets', 'neutral', 'crypto'):
        paths = {m: os.path.join(RESULTS, f'rsi_method_events_{universe_name}_{m}.csv') for m in ('cutler', 'wilder')}
        if not all(os.path.exists(p) for p in paths.values()):
            continue
        data = load_prices(universe(universe_name), universe_name)
        base = {ticker: baseline(df, HORIZONS) for ticker, (_, df) in data.items()
                if 'PriceLow' in df and 'PriceOpen' in df}
        tables = {}
        for method, path in paths.items():
            events = pd.read_csv(path, sep=';', parse_dates=['date'])
            print(f"\n######## {universe_name} · {method} ########")
            tables[method] = judge(events, base, HORIZONS, trials_total(4, TEST), f"{universe_name} · {method}",
                                   random_test=False)
        for kind in sorted(set(tables['cutler']) & set(tables['wilder'])):
            for part in ('all', 'first half', 'second half'):
                values = {}
                for method in ('cutler', 'wilder'):
                    table = tables[method][kind][0]
                    row = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)].iloc[0]
                    values[method] = row
                rows.append({'universe': universe_name, 'alarm': kind, 'part': part,
                             'n simple': values['cutler']['n'], 'n Wilder': values['wilder']['n'],
                             'indep. simple': values['cutler']['independent'],
                             'indep. Wilder': values['wilder']['independent'],
                             'excess simple %': values['cutler']['excess %'],
                             'excess Wilder %': values['wilder']['excess %'],
                             'difference': values['wilder']['excess %'] - values['cutler']['excess %']})
    result = pd.DataFrame(rows)
    print("\n== RSI method: excess over the baseline, 60 days, independent cases ==")
    print(result.round(2).to_string(index=False))
    worse = []
    for (universe_name, kind), group in result[result['universe'] != 'crypto'].groupby(['universe', 'alarm']):
        halves = group[group['part'] != 'all']['difference']
        if len(halves) == 2 and (halves <= LIMIT).all():
            worse.append(f"{kind} in {universe_name}")
    print("\nSwitch rule: " + ("keep the simple means – Wilder clearly worse for " + ', '.join(worse) if worse
                               else "switch to Wilder – no alarm at least 1 point worse in both halves"))


TYPES_PATH = os.path.join(RESULTS, 'rsi_method_lynch_types.csv')
MIN_HALF = 30   # rule 6: independent weekly clusters per half


def lynch_types(tickers):
    """Today's rough Lynch type of each stock (func.lynch_type on func.fetch_quality, as CaSa sets it), kept in
    results; 'ETF' for funds, 'unclear' without a type or without data."""
    rows = pd.read_csv(TYPES_PATH, sep=';').to_dict('records') if os.path.exists(TYPES_PATH) else []
    known = {row['ticker']: row['type'] for row in rows}
    for ticker in tickers:
        if ticker in known:
            continue
        try:
            figures = func.fetch_quality(ticker) or {}
            kind = 'ETF' if figures.get('etf') else (func.lynch_type(figures) or 'unclear')
            extra = {key: figures.get(key) for key in ('sector', 'industry', 'growth', 'cap_eur', 'eps', 'eps_next',
                                                       'book_ratio')}
        except Exception as error:
            print(f"type of {ticker} not available: {error}", flush=True)
            kind, extra = 'unclear', {'sector': 'no data'}
        known[ticker] = kind
        rows.append(dict(ticker=ticker, type=kind, **extra))
        pd.DataFrame(rows).to_csv(TYPES_PATH, sep=';', index=False)
        print(f"{ticker}: {kind}", flush=True)
    return known


def lynch():
    """The events of `run` split by today's Lynch type (docs/dev/backtesting.md "RSI method by Lynch type"):
    decided on assets and neutral together (each stock once), described per universe."""
    pd.set_option('display.width', 250)
    events, base = {'cutler': [], 'wilder': []}, {}
    for universe_name in ('assets', 'neutral'):
        data = load_prices(universe(universe_name), universe_name)
        for ticker, (_, df) in data.items():
            if 'PriceLow' in df and 'PriceOpen' in df and ticker not in base:
                base[ticker] = baseline(df, HORIZONS)
        for method in events:
            found = pd.read_csv(os.path.join(RESULTS, f'rsi_method_events_{universe_name}_{method}.csv'), sep=';',
                                parse_dates=['date'])
            events[method].append(found.assign(scope=universe_name))
    types = lynch_types(sorted(base))
    for method in events:
        found = pd.concat(events[method], ignore_index=True)
        both = found.drop_duplicates(['asset', 'date', 'kind']).assign(scope='both')
        found = pd.concat([both, found], ignore_index=True)
        found['type'] = found['asset'].map(types).fillna('unclear')
        events[method] = found[found['type'] != 'ETF']
    stocks = pd.Series({ticker: kind for ticker, kind in types.items() if ticker in base and kind != 'ETF'})
    print("\nStocks per type (assets and neutral, each once):", stocks.value_counts().to_dict())
    rows = []
    for (scope, kind, group), cutler in events['cutler'].groupby(['scope', 'kind', 'type']):
        wilder = events['wilder']
        wilder = wilder[(wilder['scope'] == scope) & (wilder['kind'] == kind) & (wilder['type'] == group)]
        tables = {'cutler': evaluate(cutler.drop(columns=['scope', 'type']), base, HORIZONS),
                  'wilder': evaluate(wilder.drop(columns=['scope', 'type']), base, HORIZONS)}
        for part in ('first half', 'second half'):
            values = {}
            for method, table in tables.items():
                row = table[(table['horizon'] == max(HORIZONS)) & (table['part'] == part)] if not table.empty else table
                values[method] = row.iloc[0] if not row.empty else pd.Series(dtype=float)
            rows.append({'scope': scope, 'type': group, 'alarm': kind, 'part': part,
                         'stocks': int(cutler['asset'].nunique()),
                         'weeks simple': values['cutler'].get('clusters', 0),
                         'weeks Wilder': values['wilder'].get('clusters', 0),
                         'excess simple %': values['cutler'].get('excess %', np.nan),
                         'excess Wilder %': values['wilder'].get('excess %', np.nan)})
    result = pd.DataFrame(rows)
    result['difference'] = result['excess Wilder %'] - result['excess simple %']
    result[['weeks simple', 'weeks Wilder']] = result[['weeks simple', 'weeks Wilder']].fillna(0).astype(int)
    result.to_csv(os.path.join(RESULTS, 'rsi_method_lynch.csv'), sep=';', index=False)
    for scope in ('both', 'assets', 'neutral'):
        print(f"\n== RSI method by Lynch type · {scope} · 60 days, independent cases ==")
        print(result[result['scope'] == scope].drop(columns='scope').round(2).to_string(index=False))
    print("\nDecision (assets and neutral together, rule written down before):")
    for (group, kind), rows_ in result[result['scope'] == 'both'].groupby(['type', 'alarm']):
        enough = len(rows_) == 2 and (rows_[['weeks simple', 'weeks Wilder']] >= MIN_HALF).all().all()
        worse = len(rows_) == 2 and (rows_['difference'] <= LIMIT).all()
        text = ('too few weeks – described only' if not enough else
                'Wilder at least 1 point worse in both halves – report' if worse else 'not clearly worse')
        print(f"   {group:<12} {kind:<9} {text}")


def check(ticker):
    """The memory of activity_of gives exactly the signals of the program (first 400 days of one stock)."""
    use('cutler')
    data = load_prices(universe('assets'), 'assets')
    name, df = data[ticker]
    df = df.iloc[:HISTORY + 10 + 400 + max(HORIZONS) + 1].reset_index(drop=True)
    for method in ('cutler', 'wilder'):
        use(method)
        start = time.time()
        plain = signals_of(ticker, df, 'stock', memo=False)
        middle = time.time()
        fast = signals_of(ticker, df, 'stock', memo=True)
        same = [(e['date'], e['kind']) for e in plain] == [(e['date'], e['kind']) for e in fast]
        print(f"{method}: {len(plain)} signals without memory ({middle - start:.0f} s), {len(fast)} with "
              f"({time.time() - middle:.0f} s), same: {same}", flush=True)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'compare'
    if command == 'prices':
        for name in ('assets', 'neutral', 'crypto'):
            print(name, len(load_prices(universe(name), name)), 'assets', flush=True)
    elif command == 'check':
        check(sys.argv[2])
    elif command == 'run':
        run(sys.argv[2], sys.argv[3])
    elif command == 'lynch':
        lynch()
    else:
        compare()
