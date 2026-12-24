"""Shared parts of the CaSa backtests (method: docs/dev/backtesting.md). Not part of the program.

Usage in a test script:
    from common import setup, universe, load_prices, evaluate, RESULTS
    func, cl = setup()
    prices = load_prices(universe('assets'), 'assets')

Prices come from Yahoo via func.get_stock (in EUR, as in CaSa) and are kept in backtests/results/ for a day.
"""
import os
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the CaSa folder
RESULTS = os.path.join(ROOT, 'backtests', 'results')                 # local only (.gitignore)
COSTS = 0.2   # % for buying and selling together, deducted from the return of a signal

# Large US companies for the neutral universe (not chosen by performance; DAX 40 comes from func.DAX_MEMBERS)
US_LARGE = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'NVDA', 'BRK-B', 'JPM', 'V', 'MA', 'JNJ', 'UNH', 'PG', 'HD',
            'XOM', 'CVX', 'KO', 'PEP', 'MRK', 'PFE', 'ABBV', 'LLY', 'COST', 'WMT', 'DIS', 'CSCO', 'INTC', 'ORCL',
            'IBM', 'ADBE', 'CRM', 'NFLX', 'T', 'VZ', 'BA', 'CAT', 'GE', 'HON', 'MMM', 'UPS', 'NKE', 'MCD', 'SBUX',
            'GS', 'MS', 'BAC', 'C', 'WFC', 'AXP', 'BLK', 'TXN', 'QCOM', 'AMD', 'AMGN', 'GILD', 'MDT', 'TMO',
            'LMT', 'RTX', 'DE']


def setup():
    """Work in the folder of the user's files (data, before CaSa 0.1.19 the CaSa folder) as CaSa does, quiet
    logging; returns the modules func and classes."""
    data = os.path.join(ROOT, 'data')
    os.chdir(data if os.path.isdir(data) else ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    os.makedirs(RESULTS, exist_ok=True)
    import func
    import classes as cl
    func.log_print = lambda *a, **k: None
    return func, cl


def universe(name):
    """[(name, kind, Yahoo ticker)]: 'assets' = the stocks and ETFs of assets.ini, 'neutral' = DAX 40 and
    large US companies, 'crypto' = the cryptos of assets.ini that Yahoo knows."""
    func, cl = setup()
    if name == 'assets':
        return [(n, 'stock', s.upper()) for (kind, s), n in cl.read_assets().items() if kind == 'stock']
    if name == 'neutral':
        dax = [(s, 'stock', f"{s}.DE") for s in sorted(func.DAX_MEMBERS)]
        return dax + [(s, 'stock', s) for s in US_LARGE]
    if name == 'holdout':
        return holdout_universe(os.path.basename(sys.argv[0]).replace('.py', ''))
    if name == 'crypto':
        return [(n, 'crypto', func.YAHOO_CRYPTO[s]) for (kind, s), n in cl.read_assets().items()
                if kind == 'crypto' and s in func.YAHOO_CRYPTO]
    raise ValueError(f"unknown universe {name}")


def load_prices(assets, cache_name, period='10y', min_days=400):
    """{ticker: (name, DataFrame of func.get_stock)} – prices in EUR with high/low and volume; cached for a day."""
    func, _ = setup()
    # v2: with DividendEUR; v3 (20/12/2026): without Yahoo's filler rows (func.filler_rows) and a running day
    path = os.path.join(RESULTS, f"prices_{cache_name}_v3.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        with open(path, 'rb') as file:
            return pickle.load(file)
    data = {}
    for name, _kind, ticker in assets:
        try:
            df = func.get_stock(ticker, period)
        except Exception as error:
            print(f"skip {ticker}: {error}", flush=True)
            continue
        if df is None or len(df) < min_days:
            print(f"skip {ticker}: too short", flush=True)
            continue
        df = func.finished_days(df)[0].reset_index(drop=True)   # a running trading day has no close yet
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None).dt.normalize()
        df['DividendEUR'] = _dividends_eur(ticker, df)
        data[ticker] = (name, df)
    with open(path, 'wb') as file:
        pickle.dump(data, file)
    return data


def _dividends_eur(ticker, df):
    """Dividend per share in EUR on its ex-date (0 on other days), with the day's conversion factor of
    get_stock (London: Yahoo gives pence). For the depot comparison (rule 18b); 0 when Yahoo has none."""
    out = np.zeros(len(df))
    try:
        paid = yf.Ticker(ticker).dividends
    except Exception:
        return out
    if paid is None or paid.empty or 'PriceNative' not in df:
        return out
    days = pd.to_datetime(paid.index).tz_localize(None).normalize()
    factor = (df['Price'] / df['PriceNative']).to_numpy(float)
    pence = ticker.upper().endswith('.L')
    dates = df['Date'].to_numpy()
    for day, amount in zip(days, paid.to_numpy(float)):
        i = np.searchsorted(dates, np.datetime64(day))
        if i < len(df):
            out[i] += amount * factor[i] / (100 if pence else 1)
    return out


def baseline(df, horizons=(20, 60)):
    """Rules 2a and 4: for every day t what a purchase after its close would have brought, executed exactly like
    a signal (`forward`): from the next open (without opening price: the close of t+1, path from t+2) to the
    close of t+h. Raw changes in % (costs are deducted in `evaluate`, for signal and baseline alike).
    DataFrame per day: date, r<h>, low<h> (lowest point for a purchase), high<h> (highest point) in %;
    NaN where the data end too early."""
    close = df['Price'].to_numpy(float)
    n = len(close)
    low = df['PriceLow'].to_numpy(float) if 'PriceLow' in df else close
    high = df['PriceHigh'].to_numpy(float) if 'PriceHigh' in df else close
    opens = df['PriceOpen'].to_numpy(float) if 'PriceOpen' in df else np.full(n, np.nan)
    has_open = np.r_[np.isfinite(opens[1:]), False]           # bought at the open of t+1?
    entry = np.r_[np.where(has_open[:-1], opens[1:], close[1:]), np.nan]
    out = {'date': pd.to_datetime(df['Date']).to_numpy()}
    for h in horizons:
        r = np.full(n, np.nan)
        r[:n - h] = (close[h:] / entry[:n - h] - 1) * 100
        # lowest low / highest high of the values t+1 .. t+h (t+2 .. t+h without opening price)
        low_from1 = pd.Series(low[::-1]).rolling(h).min().to_numpy()[::-1]          # min of low[i .. i+h-1]
        high_from1 = pd.Series(high[::-1]).rolling(h).max().to_numpy()[::-1]
        low_from2 = pd.Series(low[::-1]).rolling(h - 1).min().to_numpy()[::-1]
        high_from2 = pd.Series(high[::-1]).rolling(h - 1).max().to_numpy()[::-1]
        path_low, path_high = np.full(n, np.nan), np.full(n, np.nan)
        path_low[:n - h] = np.where(has_open[:n - h], low_from1[1:n - h + 1], low_from2[2:n - h + 2])
        path_high[:n - h] = np.where(has_open[:n - h], high_from1[1:n - h + 1], high_from2[2:n - h + 2])
        out[f'r{h}'] = r
        out[f'low{h}'] = (path_low / entry - 1) * 100
        out[f'high{h}'] = (path_high / entry - 1) * 100
    return pd.DataFrame(out)


def independent_cases(events, horizon):
    """Rule 6: the events that do not overlap: per asset, an event counts only when it is at least `horizon`
    trading days after the last counted one (needs the columns asset and t). Returns a DataFrame."""
    keep = []
    for _, group in events.sort_values('t').groupby('asset'):
        last = None
        for index, t in zip(group.index, group['t']):
            if last is None or t - last >= horizon:
                keep.append(index)
                last = t
    return events.loc[keep]


def independent(events, horizon):
    """Number of events that do not overlap (see independent_cases)."""
    return len(independent_cases(events, horizon))


def _parts(dates):
    """Rule 5: (name, from, to) of the whole period and its two halves, split at the middle event date."""
    middle = pd.Series(dates).sort_values().iloc[len(dates) // 2]
    return (('all', None, None), ('first half', None, middle), ('second half', middle, None))


def _within(dates, start, end):
    dates = pd.to_datetime(dates)
    mask = np.ones(len(dates), bool)
    if start is not None:
        mask &= dates >= start
    if end is not None:
        mask &= dates < end
    return mask


_MARKET = {}


def market_results(base, horizon):
    """The market figure of the event study (external review 20/12/2026, H2; information only): per day the
    mean result of all assets of the universe bought that day (`baseline` values r<horizon>, in %)."""
    key = (id(base), len(base), horizon)
    if key not in _MARKET:
        frames = [b[['date', f'r{horizon}']] for b in base.values() if f'r{horizon}' in b]
        joined = pd.concat(frames).dropna() if frames else pd.DataFrame(columns=['date', f'r{horizon}'])
        _MARKET.clear()
        _MARKET[key] = joined.groupby(pd.to_datetime(joined['date']))[f'r{horizon}'].mean()
    return _MARKET[key]


MIN_NORMAL_DAYS = 250   # fewer baseline days left outside the signal windows: all days count (as before)


def outside_windows(b, events, horizon):
    """Rule 2a since 20/12/2026 (external review, H2): the baseline days of one asset without the days from each
    of its events up to `horizon` trading days after it - otherwise a real edge raises its own baseline. A signal
    so frequent that fewer than MIN_NORMAL_DAYS days are left keeps all days (a mean of a few days is noise).
    The days before an event stay (tried and taken back on 21/12/2026): leaving them out, or comparing with
    assets that have no event in the days to come, uses the future - an event is caused by the price move the
    comparison is about (docs/dev/backtesting.md "Limits of the method")."""
    if events.empty:
        return b
    dates = pd.to_datetime(b['date']).to_numpy()
    keep = np.ones(len(b), bool)
    for start in np.searchsorted(dates, pd.to_datetime(events['date']).to_numpy()):
        keep[start:start + horizon] = False
    left = b[keep]
    return left if left[f'r{horizon}'].notna().sum() >= MIN_NORMAL_DAYS else b


def validation_cases(events, base, horizon, start=None, end=None):
    """Rules 4, 6 and 10: the cases that decide. Only events that do not overlap per asset (independent_cases),
    each compared with the baseline of the same asset over the same part of the period, executed the same way
    (next open) and with the same costs; the baseline leaves out the days from each event of `events` on that
    asset up to `horizon` days after it (since 20/12/2026, outside_windows). Columns: date, asset, week, signed
    (result in the expected direction after costs), normal (average of the baseline after costs), normal_up
    (share of baseline days that end in the expected direction after costs), worst / normal_worst (lowest point
    in between), excess = signed - normal, market_excess = the result minus the mean of all assets bought the
    same day (market_results; a condition of the release since 21/12/2026, market_check). Cases on the same calendar week (several stocks on one market day)
    form one cluster (`clusters`)."""
    chosen = independent_cases(events[_within(events['date'], start, end)], horizon)
    market = market_results(base, horizon)
    rows, cache = [], {}
    for _, case in chosen.iterrows():
        key = (case['asset'], case['sign'])
        if key not in cache:
            b = outside_windows(base[case['asset']], events[events['asset'] == case['asset']], horizon)
            b = b[_within(b['date'], start, end)].dropna(subset=[f'r{horizon}'])
            signed_base = b[f'r{horizon}'] * case['sign'] - COSTS
            worst_base = b[f'low{horizon}'] if case['sign'] > 0 else -b[f'high{horizon}']
            cache[key] = (signed_base.mean(), (signed_base > 0).mean(), worst_base.mean()) if len(b) else None
        if cache[key] is None:
            continue
        normal, normal_up, normal_worst = cache[key]
        signed = case[f'r{horizon}'] * case['sign'] - COSTS
        rows.append({'date': case['date'], 'asset': case['asset'], 'week': pd.Timestamp(case['date']).to_period('W'),
                     'sign': case['sign'], 'signed': signed, 'normal': normal, 'normal_up': normal_up,
                     'worst': case.get(f'worst{horizon}', np.nan), 'normal_worst': normal_worst,
                     'excess': signed - normal,
                     'market_excess': case['sign'] * (case[f'r{horizon}'] - market.get(pd.Timestamp(case['date']), np.nan))})
    return pd.DataFrame(rows)


def clusters(cases):
    """Rule 6: one value per calendar week (mean excess of the cases of that week), in time order. Stocks that
    signal on the same days move together; a week counts once."""
    if cases.empty:
        return pd.Series(dtype=float)
    return cases.groupby('week')['excess'].mean().sort_index()


def overlap_t(weekly, horizon):
    """Information, decides nothing (docs/dev/backtesting.md "What a test can see"): the t value of the mean of
    a weekly series (index: calendar weeks as periods, as `clusters` gives it) with a Newey-West standard error.
    Results over `horizon` trading days of neighbouring weeks share most of their days, so the weeks are not
    independent. Bartlett weights over horizon / 5 weeks; the autocovariances by calendar distance (a week
    without a case is a gap). Never above the plain t in size. NaN with fewer than 3 weeks or no spread."""
    series = pd.Series(weekly, dtype=float).dropna()
    count = len(series)
    if count < 3 or series.std(ddof=1) == 0:
        return np.nan
    plain = series.var(ddof=1) / count
    if isinstance(series.index, pd.PeriodIndex):
        series = series.reindex(pd.period_range(series.index.min(), series.index.max(), freq=series.index.freq))
    deviation = (series - series.mean()).to_numpy(float)
    lags = int(np.ceil(horizon / 5))
    total = np.nansum(deviation ** 2) / count
    for lag in range(1, min(lags, len(deviation) - 1) + 1):
        products = deviation[lag:] * deviation[:-lag]
        total += 2 * (1 - lag / (lags + 1)) * np.nansum(products) / count
    variance = max(total / count, plain)
    return float(np.nanmean(series) / np.sqrt(variance))


def effective_weeks(weekly, horizon):
    """Since 21/12/2026 (external re-check, NEU-2): the number of weeks of a weekly series that count as
    independent - weeks x (t overlap / t)^2, never more than the plain number, at least 2. The plain number
    when the overlap t cannot be computed."""
    series = pd.Series(weekly, dtype=float).dropna()
    count = len(series)
    robust = overlap_t(weekly, horizon)
    if count < 3 or not np.isfinite(robust) or series.mean() == 0:
        return float(count)
    plain = series.mean() / series.std(ddof=1) * np.sqrt(count)
    return float(min(count, max(2.0, count * (robust / plain) ** 2)))


def needed_excess(weekly, n_trials, periods=None):
    """Information, decides nothing: the mean weekly excess (points) this series would need for a deflated
    Sharpe ratio of 0.95 with its number of weeks (periods: the number that counts, effective_weeks), its spread
    and n_trials - what the test could have seen.
    Approximation without skewness and fat tails. NaN with fewer than 10 weeks."""
    series = pd.Series(weekly, dtype=float).dropna()
    if len(series) < 10 or series.std(ddof=1) == 0:
        return np.nan
    count = max(2.0, min(len(series), periods or len(series)))
    hurdle = expected_max_sharpe(n_trials, 1.0 / count) + _norm_ppf(0.95) / np.sqrt(count - 1)
    return float(series.std(ddof=1) * hurdle)


def evaluate(events, base, horizons=(20, 60)):
    """Table of a signal (rules 4-6, 10 and 13), NOT rounded (rule 10 decides on exact values; round only to
    print). Per horizon and part (all, first half, second half):
    described on all events: n, avg all % (after costs);
    validated on the independent cases (validation_cases): independent, clusters (weeks), right %, normal %,
    avg %, normal avg %, excess % (mean over the weeks), t (of the weeks), t overlap (with the overlap of the
    weekly windows, overlap_t; judge counts the weeks with it), median %, profit factor, largest loss %, mean worst %,
    normal worst %."""
    rows = []
    if events.empty:
        return pd.DataFrame(rows)
    for horizon in horizons:
        for part, start, end in _parts(events['date']):
            group = events[_within(events['date'], start, end)]
            if group.empty:
                continue
            cases = validation_cases(events, base, horizon, start, end)
            row = {'horizon': horizon, 'part': part, 'n': len(group),
                   'avg all %': (group[f'r{horizon}'] * group['sign'] - COSTS).mean(),
                   'independent': len(cases), 'assets': group['asset'].nunique()}
            if not cases.empty:
                weekly = clusters(cases)
                gains, losses = cases.loc[cases['signed'] > 0, 'signed'].sum(), -cases.loc[cases['signed'] < 0, 'signed'].sum()
                row.update({'clusters': len(weekly), 'right %': (cases['signed'] > 0).mean() * 100,
                            'normal %': cases['normal_up'].mean() * 100, 'avg %': cases['signed'].mean(),
                            'normal avg %': cases['normal'].mean(), 'excess %': weekly.mean(),
                            't': weekly.mean() / weekly.std(ddof=1) * np.sqrt(len(weekly)) if len(weekly) > 2 and weekly.std(ddof=1) > 0 else np.nan,
                            't overlap': overlap_t(weekly, horizon),
                            'median %': cases['signed'].median(),
                            'profit factor': gains / losses if losses else np.inf,
                            'largest loss %': cases['signed'].min(),
                            'mean worst %': cases['worst'].mean(), 'normal worst %': cases['normal_worst'].mean()})
                market = cases.dropna(subset=['market_excess']).groupby('week')['market_excess'].mean()
                if len(market) > 2 and market.std(ddof=1) > 0:   # market_check reads it (since 21/12/2026)
                    row.update({'market excess %': market.mean(),
                                'market t': market.mean() / market.std(ddof=1) * np.sqrt(len(market))})
            rows.append(row)
    return pd.DataFrame(rows)


def atr(df, window=14):
    """Average daily range (true range, 14 values) in EUR as numpy array (NaN at the start)."""
    close = df['Price'].to_numpy(float)
    high = df['PriceHigh'].to_numpy(float) if 'PriceHigh' in df else close
    low = df['PriceLow'].to_numpy(float) if 'PriceLow' in df else close
    true_range = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    return pd.Series(np.r_[np.nan, true_range]).rolling(window).mean().to_numpy()


def entry_price(df, t):
    """Rule 2a: CaSa reports after the close of day t, you buy at the open of the next day (t + 1).
    None when there is no next day. Without opening price (crypto) the close of day t + 1; then only the days
    from t + 2 count for the path (path_start), never the high/low of the purchase day before the purchase."""
    if t + 1 >= len(df):
        return None
    column = 'PriceOpen' if 'PriceOpen' in df and pd.notna(df['PriceOpen'].iloc[t + 1]) else 'Price'
    return float(df[column].iloc[t + 1])


def path_start(df, t):
    """First day whose high/low/close can count after the purchase: t + 1 when bought at its open, t + 2 when
    bought at the close of t + 1 (no opening price)."""
    return t + 1 if 'PriceOpen' in df and pd.notna(df['PriceOpen'].iloc[t + 1]) else t + 2


def forward(df, t, sign=1, horizons=(20, 60)):
    """Fixed holding periods from the next open (rule 2a): r<h> = change in % at the close after h values,
    worst<h> / best<h> = lowest low / highest high in between in % (for a fall signal the other way round),
    counted from path_start. None when the data end too early."""
    entry = entry_price(df, t)
    if entry is None or t + max(horizons) >= len(df):
        return None
    start = path_start(df, t)
    close = df['Price'].to_numpy(float)
    low = df['PriceLow'].to_numpy(float) if 'PriceLow' in df else close
    high = df['PriceHigh'].to_numpy(float) if 'PriceHigh' in df else close
    result = {}
    for h in horizons:
        path_low, path_high = low[start:t + h + 1].min(), high[start:t + h + 1].max()
        result[f'r{h}'] = (close[t + h] / entry - 1) * 100
        worst, best = (path_low / entry - 1) * 100, (path_high / entry - 1) * 100
        result[f'worst{h}'], result[f'best{h}'] = (worst, best) if sign > 0 else (-best, -worst)
    return result


def simulate_trade(df, t, stop=None, target=None, max_days=60, half_at_target=False, breakeven=False,
                   stop_type='close_alert', exit_signal=None, skip_invalid=False, open_end=False):
    """Rule 12: one purchase played day by day like a CaSa plan (execution checked on 01/12/2026, rule 2b).
    Buy at the next open. Target = a sell order waiting at the exchange: sold when the day's high reaches it, at
    the target or at the open when the price opens above it (half_at_target: only half, the rest until the stop
    or the time limit). Stop = CaSa's stop-plan on the daily close: after a close below `stop` the message comes
    in the evening, sold at the next open (a gap down costs extra). Otherwise sold at the close after `max_days`.
    breakeven (variant D): when a day's high reaches one risk unit above the entry (entry + (entry - stop)), the
    stop moves to the entry after that day's close (you see the high only in the evening).
    Costs (COSTS) deducted. Dividends with their ex-date while held are added (in EUR, for the whole position).
    Shared rules of the pattern tests (docs/dev/backtesting.md, 09/12/2026):
    stop_type 'close_alert' = the stop above (CaSa's stop-plan); 'stop_market' = a stop order at the exchange:
    sold during the day when the low reaches the stop, at the stop (a model assumption: no slippage beyond
    COSTS), or at the open when the price opens at or below it; on a day that reaches stop and target the stop
    counts first (the order within the day is unknown). skip_invalid: an entry at or below the stop (a gap
    below the stop before the purchase, or a stop distance of zero) is not bought - returns {'skipped': reason}
    instead of ignoring the stop. exit_signal: boolean array, True on a day whose close gives a sell signal
    (e.g. Cross-EMA Sell) - sold at the next open. open_end: a trade that reaches the end of the data is valued
    at the close of the second-last day (exit 'end of data'; the last day stays for a sale at its open) instead
    of being dropped.
    Returns a dict (ret %, days, exit, worst %, best %, div %, entry_t, exit_t, entry, stop_level = the stop at
    the purchase) or None."""
    entry = entry_price(df, t)
    if entry is None:
        return None
    if skip_invalid and stop is not None and entry <= stop:
        return {'skipped': 'entry at or below the stop', 'entry_t': t + 1, 'entry': entry, 'stop_level': stop}
    truncated = False
    if t + 2 + max_days >= len(df):
        if not open_end or len(df) - 2 - t < 1:
            return None
        max_days, truncated = len(df) - 2 - t, True
    # a target at or below the entry (the price opened above it) or a stop at or above it makes no sense: ignored
    target = target if target is not None and target > entry else None
    stop = stop if stop is not None and stop < entry else None
    initial_stop = stop
    close = df['Price'].to_numpy(float)
    high = df['PriceHigh'].to_numpy(float) if 'PriceHigh' in df else close
    low = df['PriceLow'].to_numpy(float) if 'PriceLow' in df else close
    opens = df['PriceOpen'].to_numpy(float) if 'PriceOpen' in df else np.full(len(close), np.nan)
    sold, value, exit_kind = 0.0, 0.0, 'time'   # share already sold and what it brought (per 1 € invested)
    worst = best = 0.0
    exit_t = None
    one_r = entry + (entry - stop) if stop is not None else None
    for day in range(path_start(df, t), t + 1 + max_days):   # without opening price: from t + 2
        if stop is not None and stop_type == 'stop_market':   # the order waits at the exchange: checked first
            gap = day > t + 1 and np.isfinite(opens[day]) and opens[day] <= stop
            if gap or low[day] <= stop:
                price = opens[day] if gap else stop
                worst = min(worst, (price / entry - 1) * 100)
                value += (1 - sold) * price / entry
                sold, exit_kind, exit_t = 1.0, 'stop' if exit_kind == 'time' else 'target+stop', day
                break
        worst = min(worst, (low[day] / entry - 1) * 100)
        best = max(best, (high[day] / entry - 1) * 100)
        if target is not None and sold == 0 and high[day] >= target:
            part = 0.5 if half_at_target else 1.0
            fill = max(target, opens[day]) if day > t + 1 and np.isfinite(opens[day]) else target
            value += part * fill / entry
            sold += part
            exit_kind = 'target'
            if sold >= 1:
                exit_t = day
                break
        if stop is not None and stop_type == 'close_alert' and close[day] < stop:
            sell_t = day + 1   # the stop-plan message comes after the close: sold at the next open
            price = opens[sell_t] if np.isfinite(opens[sell_t]) else close[sell_t]
            worst = min(worst, (price / entry - 1) * 100)
            value += (1 - sold) * price / entry
            sold, exit_kind, exit_t = 1.0, 'stop' if exit_kind == 'time' else 'target+stop', sell_t
            break
        if exit_signal is not None and exit_signal[day]:   # e.g. Cross-EMA Sell at the close: next open
            sell_t = day + 1
            price = opens[sell_t] if np.isfinite(opens[sell_t]) else close[sell_t]
            value += (1 - sold) * price / entry
            sold, exit_kind, exit_t = 1.0, 'signal' if exit_kind == 'time' else 'target+signal', sell_t
            break
        if breakeven and one_r is not None and high[day] >= one_r and stop < entry:
            stop = entry   # seen in the evening: from the next close on, a close below the entry ends the trade
    if sold < 1:
        exit_t = t + max_days
        value += (1 - sold) * close[exit_t] / entry
        if truncated and exit_kind == 'time':
            exit_kind = 'end of data'
    div = 0.0
    if 'DividendEUR' in df:   # ex-dates from the entry day to the exit day (load_prices)
        div = float(np.nansum(df['DividendEUR'].to_numpy(float)[t + 1:exit_t + 1])) / entry * 100
    return {'ret': (value - 1) * 100 - COSTS, 'days': exit_t - t, 'exit': exit_kind, 'worst': worst,
            'best': best, 'div': div, 'entry_t': t + 1, 'exit_t': exit_t, 'entry': entry,
            'stop_level': initial_stop}


def trade_report(trades, buy_and_hold=None):
    """Rule 13: figures of a list of simulated trades (dicts of simulate_trade, with 'date'), all and per half.
    buy_and_hold: average return in % per day of simply holding the same assets (for the comparison)."""
    if not trades:
        return pd.DataFrame()
    frame = pd.DataFrame(trades)
    middle = frame['date'].sort_values().iloc[len(frame) // 2]
    rows = []
    for part, group in (('all', frame), ('first half', frame[frame['date'] < middle]),
                        ('second half', frame[frame['date'] >= middle])):
        if group.empty:
            continue
        gains, losses = group.loc[group['ret'] > 0, 'ret'].sum(), -group.loc[group['ret'] < 0, 'ret'].sum()
        row = {'part': part, 'trades': len(group), 'right %': (group['ret'] > 0).mean() * 100,
               'avg %': group['ret'].mean(), 'median %': group['ret'].median(),
               'profit factor': gains / losses if losses else np.inf, 'largest loss %': group['ret'].min(),
               'avg days': group['days'].mean(),
               '% per month held': group['ret'].sum() / group['days'].sum() * 21,
               'mean worst %': group['worst'].mean(), 'worst %': group['worst'].min(),
               'target %': group['exit'].str.startswith('target').mean() * 100,
               'stop %': group['exit'].str.endswith('stop').mean() * 100}
        if buy_and_hold is not None:
            row['buy&hold % per month'] = buy_and_hold * 21
        rows.append(row)
    return pd.DataFrame(rows).round(2)


EULER_GAMMA = 0.5772156649


def _norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def _norm_ppf(p):
    """Inverse of the standard normal distribution (bisection: no SciPy needed)."""
    low, high = -10.0, 10.0
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if _norm_cdf(middle) < p else (low, middle)
    return (low + high) / 2


def expected_max_sharpe(n_trials, sharpe_variance):
    """Rule 9 (Bailey & López de Prado 2014, "The Deflated Sharpe Ratio"): the Sharpe ratio the best of
    n_trials independent variants reaches by pure luck, given the variance of the Sharpe ratios of all
    variants tried. Same unit as the Sharpe ratios (per period, not annualised)."""
    if n_trials <= 1:
        return 0.0
    return float(np.sqrt(sharpe_variance) * ((1 - EULER_GAMMA) * _norm_ppf(1 - 1 / n_trials)
                                             + EULER_GAMMA * _norm_ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(returns, n_trials, sharpe_variance=None, periods=None):
    """Rule 9: probability (0..1) that the true Sharpe ratio of the chosen variant is above what the best of
    n_trials variants reaches by luck, corrected for the number of periods, skewness and fat tails.
    returns: the per-period results of the chosen variant (e.g. monthly best-third-minus-all in %).
    sharpe_variance: the spread of the Sharpe ratios that luck gives; None (since 20/12/2026, the external
    review's finding H1) = the spread under "no edge", 1 / number of periods. The spread over the variants of one
    test let a strong variant raise its own hurdle and did not correct a test with one variant at all.
    periods: the number of periods that count as independent (effective_weeks; since 21/12/2026, NEU-2), None =
    all of them. At least 0.95 counts as an edge."""
    r = pd.Series(returns, dtype=float).dropna()
    if len(r) < 10 or r.std(ddof=1) == 0:
        return np.nan
    count = max(2.0, min(len(r), periods or len(r)))
    if sharpe_variance is None:
        sharpe_variance = 1.0 / count
    sharpe = r.mean() / r.std(ddof=1)
    skew, kurt = float(r.skew()), float(r.kurt()) + 3   # pandas gives excess kurtosis
    threshold = expected_max_sharpe(n_trials, sharpe_variance)
    denominator = np.sqrt(max(1e-12, 1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2))
    return _norm_cdf((sharpe - threshold) * np.sqrt(count - 1) / denominator)


def pbo(matrix, pieces=16):
    """Rule 9 (Bailey, Borwein, López de Prado & Zhu, "The Probability of Backtest Overfitting"): CSCV.
    matrix: DataFrame, rows = periods in time order, columns = the variants tried (at least about 10 make
    sense). The rows are cut into `pieces` blocks; for every way to choose half of the blocks as "in sample",
    the best variant there is ranked among all variants in the other half. PBO = share of cases where it lands
    below the median. Up to 0.05 is fine, from 0.5 the choice of the best variant is no better than chance."""
    from itertools import combinations
    data = matrix.dropna().to_numpy(float)
    pieces -= pieces % 2
    if data.shape[1] < 2 or len(data) < pieces * 2:
        return np.nan
    blocks = np.array_split(np.arange(len(data)), pieces)
    below = total = 0
    for chosen in combinations(range(pieces), pieces // 2):
        inside = np.concatenate([blocks[i] for i in chosen])
        outside = np.concatenate([blocks[i] for i in range(pieces) if i not in chosen])
        best = int(np.argmax(data[inside].mean(axis=0)))
        oos = data[outside].mean(axis=0)
        rank = (oos < oos[best]).sum() + 1                 # 1 = worst … N = best out of sample
        omega = rank / (data.shape[1] + 1)
        below += np.log(omega / (1 - omega)) <= 0
        total += 1
    return below / total


TRIALS_PATH = os.path.join(ROOT, 'backtests', 'trials.csv')   # rule 9: every test run so far with its trials


def read_trials(path=TRIALS_PATH):
    """Rule 9 (trial ledger): all tests run so far with their number of trials (columns date, test, trials,
    counted, script; ';'-separated). Empty without the file."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=['date', 'test', 'trials', 'counted', 'script'])
    return pd.read_csv(path, sep=';')


def trials_total(own, test=None, path=TRIALS_PATH):
    """Rule 9: the number of trials for the deflated Sharpe ratio of a NEW test = its own variants plus all
    trials in the ledger (Aronson 2007, ch. 6: count every rule examined on the way, not only those of this
    idea - ideas from books or the strategy were already chosen by someone). A ledger row of the same test is
    not counted twice. Tests frozen before 10/12/2026 keep their planned number."""
    ledger = read_trials(path)
    if test is not None:
        ledger = ledger[ledger['test'] != test]
    return int(own + pd.to_numeric(ledger['trials']).sum())


MC_DRAWS = 1000   # rule 9: random draws of the best-of-variants test


def best_of_random(cases, draws=MC_DRAWS, seed=1):
    """Rule 9, random test of the best variant (Aronson 2007, ch. 6 and 9: Monte Carlo permutation, like
    White's reality check): could the best variant just as well come from random days?
    cases: {variant: DataFrame with the columns key, week, excess and pool}. pool = the results (in the expected
    direction, after costs) the case could have had by chance: for a trade its own return and those of its
    matched control days (trade_pools), for an event the baseline days of its asset (event_pools); excess = the
    real result minus the mean of the rest of its pool, as in rule 10.
    Per draw every case takes one value x of its pool at random and gets x minus the mean of the rest of its
    pool; cases with the same key (the same signal of the same asset in several variants) take the same place,
    so the variants stay as alike as they really are. A variant's value is the mean over its weeks (rule 6), as
    for the real cases; the best value of each draw gives the distribution "best of N variants by chance".
    Returns dict(best, observed {variant: value}, mean (of all variants - the true value of the best is
    probably between it and the best), p {variant: share of draws whose best reaches this value; for the best
    variant the p-value of the whole test}, level (95 % of the random best values), random mean, draws) or None."""
    keys, pool_ids, chunks, offsets, sizes, sums = {}, {}, [], [], [], []
    prepared, stored = {}, 0
    for variant, frame in cases.items():
        if frame is None or frame.empty:
            continue
        frame = frame[frame['pool'].map(len) > 1]
        if frame.empty:
            continue
        ids = []
        for pool in frame['pool']:
            if id(pool) not in pool_ids:                    # a pool shared by many events is stored once
                pool_ids[id(pool)] = len(chunks)
                values = np.asarray(pool, float)
                offsets.append(stored)
                stored += len(values)
                chunks.append(values)
                sizes.append(len(values))
                sums.append(values.sum())
            ids.append(pool_ids[id(pool)])
        key_index = np.array([keys.setdefault(k, len(keys)) for k in frame['key']])
        weeks, week_index = np.unique(frame['week'].astype(str), return_inverse=True)
        observed = float(frame.groupby('week')['excess'].mean().mean())
        prepared[variant] = (np.array(ids), key_index, week_index, len(weeks), observed)
    if not prepared:
        return None
    flat, offsets = np.concatenate(chunks), np.array(offsets)
    sizes, sums = np.array(sizes), np.array(sums)
    rng = np.random.default_rng(seed)
    best = np.empty(draws)
    for d in range(draws):
        u = rng.random(len(keys))
        top = -np.inf
        for ids, key_index, week_index, n_weeks, _ in prepared.values():
            size = sizes[ids]
            place = np.minimum((u[key_index] * size).astype(int), size - 1)
            x = flat[offsets[ids] + place]
            excess = x - (sums[ids] - x) / (size - 1)
            weekly = np.bincount(week_index, excess, n_weeks) / np.bincount(week_index, minlength=n_weeks)
            top = max(top, weekly.mean())
        best[d] = top
    observed = {variant: item[-1] for variant, item in prepared.items()}
    winner = max(observed, key=observed.get)
    return {'best': winner, 'observed': observed, 'mean': float(np.mean(list(observed.values()))),
            'p': {v: float((1 + (best >= value).sum()) / (1 + draws)) for v, value in observed.items()},
            'level': float(np.quantile(best, 0.95)), 'random mean': float(best.mean()), 'draws': draws}


def trade_pools(trades):
    """best_of_random input for trades with a matched control (shared rules point 5): pool = the trade's return
    and the returns of its control days; key = asset and signal date."""
    rows = [{'key': (tr['asset'], pd.Timestamp(tr['date'])), 'week': pd.Timestamp(tr['date']).to_period('W'),
             'excess': tr['ret'] - tr['control']['ret'],
             'pool': np.array([tr['ret']] + list(tr['control']['rets']), float)}
            for tr in trades if tr.get('control') and tr['control'].get('rets')]
    return pd.DataFrame(rows, columns=['key', 'week', 'excess', 'pool'])


def event_pools(events, base, horizon):
    """best_of_random input for events (rules 4 and 6): the independent cases of the whole period; pool = the
    baseline days of the same asset with the same direction, outside the signal windows like the baseline (one
    shared array per asset); key = asset and date."""
    cases = validation_cases(events, base, horizon)
    if cases.empty:
        return pd.DataFrame(columns=['key', 'week', 'excess', 'pool'])
    shared, pools = {}, []
    for asset, sign in zip(cases['asset'], cases['sign']):
        if (asset, sign) not in shared:
            b = outside_windows(base[asset], events[events['asset'] == asset], horizon).dropna(subset=[f'r{horizon}'])
            shared[(asset, sign)] = (b[f'r{horizon}'] * sign - COSTS).to_numpy(float)
        pools.append(shared[(asset, sign)])
    return cases.assign(key=list(zip(cases['asset'], cases['date'])), pool=pools)


def print_best_of_random(result, title=''):
    """Rule 9: the best variant next to the mean of all variants, and the random test (rounded only here)."""
    if not result:
        print(f"\nRandom test {title}: not computable")
        return
    best = result['best']
    print(f"\nRandom test {title} ({result['draws']} draws, {len(result['observed'])} variants): best {best} "
          f"{result['observed'][best]:+.2f} points over its weeks, mean of all variants {result['mean']:+.2f} "
          f"(the true value of the best is probably in between); on random days the best variant reaches "
          f"{result['random mean']:+.2f} on average, 95 % of the time at most {result['level']:+.2f} - "
          f"p = {result['p'][best]:.3f} (at most 0.05 needed)")


def ranking_report(panel, factor, forward, step=1):
    """Rule 14 (as alphalens does for a ranking): panel with the columns date, asset, the factor value and the
    forward return of the next period (`forward`, e.g. the return of the next month from the next open).
    Per date: Spearman rank correlation (IC) between factor and forward return, and the mean forward return
    per third. step: use every step-th date only, so that the forward returns do not overlap.
    Returns (one-line summary dict, DataFrame per date)."""
    rows = []
    dates = sorted(panel['date'].unique())[::step]
    for date in dates:
        group = panel[(panel['date'] == date)].dropna(subset=[factor, forward])
        if len(group) < 15:
            continue
        third = pd.qcut(group[factor].rank(method='first'), 3, labels=['low', 'middle', 'high'])
        means = group.groupby(third, observed=False)[forward].mean()
        rows.append({'date': date, 'ic': group[factor].corr(group[forward], method='spearman'),
                     'low': means['low'], 'middle': means['middle'], 'high': means['high']})
    per_date = pd.DataFrame(rows)
    if per_date.empty:
        return {}, per_date
    ic = per_date['ic']
    summary = {'dates': len(per_date), 'mean IC': ic.mean(), 'IC > 0 %': (ic > 0).mean() * 100,
               'IC t': ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))) if len(ic) > 2 else np.nan,
               'low third %': per_date['low'].mean() * 100, 'middle third %': per_date['middle'].mean() * 100,
               'high third %': per_date['high'].mean() * 100,
               'in order': bool(per_date['low'].mean() < per_date['middle'].mean() < per_date['high'].mean())}
    return summary, per_date


RISK_FREE = 3.0        # % per year without risk (money market / short government bonds, assumption)
BENCHMARK = 'EUNL.DE'  # iShares Core MSCI World (Xetra, EUR): the simple alternative (rule 18)





def _streaks(results):
    """Longest run of losses in a sequence of results."""
    longest = current = 0
    for value in results:
        current = current + 1 if value <= 0 else 0
        longest = max(longest, current)
    return longest


def robustness(trades, runs=1000, seed=1):
    """Rules 16, 17 and 20 for a list of trades or periods (dicts with 'date', 'ret' in %, optional 'days').
    Descriptive only: the cases one after another with the same stake each, not a depot (that is rule 18b,
    `portfolio`). Returns (dict of figures, DataFrame per year).
    16: average without the best year and without the best 5 % of the cases (dependence, not proof of chance);
    17: longest time below the previous peak (days; the start counts as the first peak) and longest losing
        streak; Monte Carlo (cases drawn with replacement `runs` times): share ending in a loss, losing streak
        not exceeded in 95 % of the runs;
    20: cases per month, average holding days (expectations for you)."""
    frame = pd.DataFrame(trades).sort_values('date').reset_index(drop=True)
    if frame.empty:
        return {}, pd.DataFrame()
    frame['year'] = pd.to_datetime(frame['date']).dt.year
    per_year = frame.groupby('year')['ret'].agg(cases='count', avg='mean', total='sum',
                                                right=lambda r: (r > 0).mean() * 100)
    best_year = per_year['total'].idxmax()
    cut = frame['ret'].quantile(0.95)
    equity = frame['ret'].cumsum()
    peak, peak_date, longest_under = 0.0, frame['date'].iloc[0], 0   # before the first case: 0 = the first peak
    for date, value in zip(frame['date'], equity):
        if value >= peak:
            peak, peak_date = value, date
        else:
            longest_under = max(longest_under, (pd.Timestamp(date) - pd.Timestamp(peak_date)).days)
    rng = np.random.default_rng(seed)
    values = frame['ret'].to_numpy()
    draws = rng.choice(values, size=(runs, len(values)), replace=True)
    streaks = [_streaks(row) for row in draws]
    span_months = max(1.0, (pd.Timestamp(frame['date'].iloc[-1]) - pd.Timestamp(frame['date'].iloc[0])).days / 30.44)
    days = frame['days'] if 'days' in frame else None
    figures = {
        'avg %': frame['ret'].mean(),
        'avg % without best year': frame.loc[frame['year'] != best_year, 'ret'].mean(),
        'avg % without best 5 %': frame.loc[frame['ret'] <= cut, 'ret'].mean(),
        'longest days below peak': longest_under,
        'longest losing streak': _streaks(values),
        'losing streak (95 % of Monte Carlo runs)': int(np.percentile(streaks, 95)),
        'Monte Carlo runs ending in a loss %': float((draws.sum(axis=1) <= 0).mean() * 100),
        'cases per month': len(frame) / span_months,
        'avg holding days': float(days.mean()) if days is not None else None,
    }
    return figures, per_year


def sample_cases(trades, count=5, seed=7):
    """Rule 19: a few random cases with date and asset to check by hand in the chart."""
    frame = pd.DataFrame(trades)
    if frame.empty:
        return frame
    return frame.sample(min(count, len(frame)), random_state=seed).sort_values('date')


def print_robustness(trades, title):
    """Print rules 16-20 for a list of trades or periods."""
    figures, per_year = robustness(trades)
    if not figures:
        return
    print(f"   {title} – robustness (rules 16, 17, 20; descriptive, the depot is rule 18b):")
    for key, value in figures.items():
        print(f"      {key}: {round(value, 2) if isinstance(value, float) else value}")
    print('      per year:')
    print('      ' + per_year.round(2).to_string().replace('\n', '\n      '))
    columns = [c for c in ('date', 'asset', 'kind', 'variant', 'ret', 'days', 'exit') if c in pd.DataFrame(trades)]
    print('      cases to check in the chart (rule 19):')
    print('      ' + sample_cases(trades)[columns].to_string(index=False).replace('\n', '\n      '))


def portfolio(trades, data, slots=10, start_capital=10000.0, risk=None, max_share=0.1):
    """Rule 18b: the trades as one depot, day by day. Capital in `slots` equal parts; a signal is bought only
    when a part is free (otherwise skipped, counted); each new position gets (cash + value of the open positions)
    / slots, at most the cash. Positions are valued at the daily close; uninvested cash earns RISK_FREE.
    Exit value = stake x (1 + ret + div). trades: dicts of simulate_trade with 'asset'; data: {ticker: (name, df)}.
    risk (shared rules point 6): instead of equal parts, risk % of the depot value at risk per buy - stake =
    depot x risk / (entry - stop) x entry, at most max_share of the depot and the cash; at most `slots` positions.
    A trade without a stop below its entry cannot be sized: it is not bought and counted (it should not come
    here at all - simulate_trade(skip_invalid=True) drops it).
    Returns (dict of figures, daily equity Series)."""
    plan = _depot_plan(trades, data)
    if plan is None:
        return {}, pd.Series(dtype=float)
    equity, counts = _play_depot(plan, range(len(trades)), slots, start_capital, risk, max_share)
    curve = pd.Series(equity, index=plan['calendar'])
    return dict(_curve_figures(curve), **counts), curve


def _depot_plan(trades, data):
    """What every order of the same trades shares (prepared once, portfolio_orders plays it 100 times): the
    calendar and per trade the day numbers of entry and exit, the opening price paid and the closes of its asset
    on the calendar. None without a usable trade."""
    usable = [i for i, tr in enumerate(trades)
              if tr.get('entry_t') is not None and 'skipped' not in tr and tr['asset'] in data]
    if not usable:
        return None
    assets = {trades[i]['asset'] for i in usable}
    dates_of = {a: pd.to_datetime(data[a][1]['Date']).dt.normalize().to_numpy() for a in assets}
    first = min(dates_of[trades[i]['asset']][trades[i]['entry_t']] for i in usable)
    last = max(dates_of[trades[i]['asset']][trades[i]['exit_t']] for i in usable)
    calendar = pd.bdate_range(first, last)
    days = calendar.to_numpy()
    closes = {a: data[a][1]['Price'].to_numpy(float).tolist() for a in assets}
    opens = {a: data[a][1]['PriceOpen'].to_numpy(float).tolist() if 'PriceOpen' in data[a][1] else closes[a]
             for a in assets}
    row_of = {a: (np.searchsorted(dates_of[a], days, side='right') - 1).tolist() for a in assets}
    number = {day: n for n, day in enumerate(days)}
    rows = {}
    for i in usable:
        tr, a = trades[i], trades[i]['asset']
        entry_day = number.get(dates_of[a][tr['entry_t']])
        if entry_day is None:   # an entry on a day outside the calendar (a weekend, crypto) is not played
            continue
        rows[i] = {'entry_day': entry_day, 'exit_day': int(np.searchsorted(days, dates_of[a][tr['exit_t']])),
                   'entry_t': int(tr['entry_t']), 'exit_t': int(tr['exit_t']), 'paid': opens[a][int(tr['entry_t'])],
                   'closes': closes[a], 'rows': row_of[a], 'factor': 1 + (tr['ret'] + tr['div']) / 100,
                   'distance': (tr['entry'] - tr['stop_level']) / tr['entry'] if tr.get('stop_level') else None}
    return {'calendar': calendar, 'rows': rows}


def _play_depot(plan, order, slots, start_capital, risk, max_share):
    """One depot day by day, the signals of a day in the given order (numbers of the trades). Returns the values
    of the calendar days and the counts of portfolio()."""
    by_entry = {}
    for i in order:
        if i in plan['rows']:
            by_entry.setdefault(plan['rows'][i]['entry_day'], []).append(plan['rows'][i])
    daily_rf = (1 + RISK_FREE / 100) ** (1 / 252) - 1
    cash, open_positions, equity, skipped, taken, invalid = start_capital, [], [], 0, 0, 0
    invested_days = 0.0

    def value(pos, day):
        tr, stake = pos
        return stake * tr['closes'][max(min(tr['rows'][day], tr['exit_t']), tr['entry_t'])] / tr['paid']

    for day in range(len(plan['calendar'])):
        cash *= 1 + daily_rf
        still_open = []
        for pos in open_positions:   # exits of the day
            if pos[0]['exit_day'] <= day:
                cash += pos[1] * pos[0]['factor']
            else:
                still_open.append(pos)
        open_positions = still_open
        for tr in by_entry.get(day, []):   # entries of the day (at the open)
            if len(open_positions) >= slots:
                skipped += 1
                continue
            total = cash + sum(value(pos, day) for pos in open_positions)
            stake = min(total / slots, cash)
            if risk is not None:
                if tr['distance'] is None or tr['distance'] <= 0:
                    invalid += 1
                    continue
                stake = min(total * risk / 100 / tr['distance'], total * max_share, cash)
            if stake <= 0:
                skipped += 1
                continue
            cash -= stake
            open_positions.append((tr, stake))
            taken += 1
        equity.append(cash + sum(value(pos, day) for pos in open_positions))
        invested_days += len(open_positions) / slots
    return equity, {'trades taken': taken, 'trades skipped (no free part)': skipped,
                    'not bought (no stop below the entry)': invalid,
                    'avg share invested %': round(invested_days / len(equity) * 100, 1)}


ORDER_DRAWS = 100   # rule 18c: random orders of the signals of one day
ORDER_SEED = 1      # fixed, so that a run can be repeated


def portfolio_orders(trades, data, slots=10, start_capital=10000.0, risk=None, max_share=0.1, draws=ORDER_DRAWS,
                     seed=ORDER_SEED):
    """Rule 18c (22/12/2026): the depot of rule 18b with the signals of one day in random order. portfolio() gives
    a free part to the trade that stands first in the list, so the order of the assets in the universe (DAX before
    US) decided which half of the signals was bought, and the result moved by several points a year with it.
    `draws` orders with a fixed seed; the decision uses the middle run. Returns None without trades, else a dict:
    'middle' = curve_exact() of the run whose % per year is the median (the lower of the two middle ones),
    'curve' and 'figures' of that run, 'low' / 'high' = the 5 % and 95 % points of % per year over the draws,
    'list order' = curve_exact() of the order of the list (as before the rule, for the comparison), 'values' =
    % per year of every draw."""
    plan = _depot_plan(trades, data)
    if plan is None or len(plan['calendar']) < 2:
        return None

    def play(order):
        equity, counts = _play_depot(plan, order, slots, start_capital, risk, max_share)
        return pd.Series(equity, index=plan['calendar']), counts

    listed, rng, runs = curve_exact(play(range(len(trades)))[0]), random.Random(seed), []
    for _ in range(draws):
        order = list(range(len(trades)))
        rng.shuffle(order)
        curve, counts = play(order)
        runs.append((_per_year(curve), counts, curve))
    runs.sort(key=lambda run: run[0])
    values = np.array([run[0] for run in runs], dtype=float)
    _, counts, curve = runs[(len(runs) - 1) // 2]
    return {'middle': curve_exact(curve), 'curve': curve, 'figures': dict(_curve_figures(curve), **counts),
            'low': float(np.percentile(values, 5)), 'high': float(np.percentile(values, 95)),
            'list order': listed, 'values': values}


def break_even_costs(trades):
    """Extra line of a trade test (22/12/2026, description only): the costs in % per trade (buying and selling
    together) at which the average return of the trades is zero = the average return before costs. None without
    trades."""
    returns = [tr['ret'] for tr in trades if tr and 'skipped' not in tr and tr.get('ret') is not None]
    return float(np.mean(returns)) + COSTS if returns else None


def later_entry(df, t, **kwargs):
    """Extra line of a trade test (22/12/2026, description only): the trade of a signal on day t bought one day
    later (at the open of day t + 2 instead of t + 1), with the same stop, target and exit: simulate_trade() from
    the day after the signal."""
    return simulate_trade(df, t + 1, **kwargs)


def later_return(df, t, **kwargs):
    """The return in % of later_entry(), kept by the test scripts as `later_ret` of the trade; None when that
    purchase was not possible (at or below the stop, or the data end)."""
    trade = later_entry(df, t, **kwargs)
    return trade['ret'] if trade and 'skipped' not in trade else None


def later_trades(trades):
    """The `later_ret` of the trades as the list for extra_lines(); None when no trade has one."""
    found = [{'ret': tr['later_ret']} for tr in trades if tr.get('later_ret') is not None and np.isfinite(tr['later_ret'])]
    return found or None


def order_line(result):
    """The span of portfolio_orders() as text: what the order of the signals of one day changes (rule 18c)."""
    return (f"middle of {len(result['values'])} random orders of the signals of one day; 9 of 10 orders between "
            f"{result['low']:.2f} and {result['high']:.2f} % a year, order of the list "
            f"{result['list order']['% per year']:.2f} %")


def extra_lines(trades, later=None):
    """The two extra lines as text: the costs at which nothing is left, and (later = the same signals with
    later_entry) the average return bought one day later. They describe; no rule decides on them."""
    done = [tr for tr in trades if tr and 'skipped' not in tr and tr.get('ret') is not None]
    if not done:
        return []
    mean = float(np.mean([tr['ret'] for tr in done]))
    lines = [f"costs at which nothing is left: {break_even_costs(done):.2f} % per trade (counted: {COSTS} %)"]
    if later is not None:
        late = [tr['ret'] for tr in later if tr and 'skipped' not in tr and tr.get('ret') is not None]
        if late:
            lines.append(f"bought one day later: {np.mean(late):+.2f} % per trade ({len(late)} trades) against "
                         f"{mean:+.2f} % ({len(done)} trades), difference {np.mean(late) - mean:+.2f} points")
    return lines


def _per_year(curve):
    """% per year of a daily value curve (None without a day between its ends)."""
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return ((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1) * 100 if years > 0 else None


def curve_exact(curve):
    """% per year, largest fall from a peak (%, negative), Sharpe ratio per year (above RISK_FREE) and the
    longest time below the previous peak (days) of a daily value curve - not rounded (decisions use these)."""
    daily = curve.pct_change().dropna()
    excess = daily - ((1 + RISK_FREE / 100) ** (1 / 252) - 1)
    under, longest, peak_day = curve / curve.cummax() < 1, 0, curve.index[0]
    for day, below in under.items():
        if not below:
            peak_day = day
        else:
            longest = max(longest, (day - peak_day).days)
    return {'% per year': _per_year(curve),
            'largest fall %': (curve / curve.cummax() - 1).min() * 100,
            'Sharpe per year': excess.mean() / excess.std() * np.sqrt(252) if excess.std() else None,
            'longest days below peak': longest}


def _curve_figures(curve):
    """% per year, largest fall from a peak (%), Sharpe ratio per year (above RISK_FREE) of a daily value curve."""
    exact = curve_exact(curve)
    return {'% per year': round(exact['% per year'], 2) if exact['% per year'] is not None else None,
            'largest fall %': round(exact['largest fall %'], 1),
            'Sharpe per year': round(exact['Sharpe per year'], 2) if exact['Sharpe per year'] is not None else None}


def benchmark_curve(start, end):
    """Daily value curve of the MSCI World ETF (accumulating, so dividends are included) between two dates."""
    func, _ = setup()
    df = func.get_stock(BENCHMARK, '10y')
    series = pd.Series(df['Price'].to_numpy(float), index=pd.to_datetime(df['Date']).dt.tz_localize(None).dt.normalize())
    return series[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]


def print_portfolio(trades, data, title, slots=10):
    """Rules 18b-18d: the depot of the trades (the middle run of the random orders) against the MSCI World ETF
    over the same days, the span of the orders and the two extra lines."""
    result = portfolio_orders(trades, data, slots)
    if result is None:
        return
    figures, curve = result['figures'], result['curve']
    print(f"   {title} – as a depot ({slots} equal parts, cash at {RISK_FREE} %, dividends included):")
    try:
        bench = _curve_figures(benchmark_curve(curve.index[0], curve.index[-1]))
    except Exception as error:
        bench = {'error': str(error)[:60]}
    print(f"      depot:       {figures}")
    print(f"      order:       {order_line(result)}")
    print(f"      MSCI World:  {bench}")
    for line in extra_lines(trades, later_trades(trades)):
        print(f"      {line}")


# Rule 21: the final test on data nobody has looked at. Large European stocks outside Germany (CAC 40, SMI,
# AEX and others, as of 12/2026): never used before 01/12/2026. Each idea may use them only once.
HOLDOUT = ['MC.PA', 'OR.PA', 'TTE.PA', 'SAN.PA', 'AI.PA', 'SU.PA', 'AIR.PA', 'BNP.PA', 'EL.PA', 'KER.PA', 'RMS.PA',
           'DG.PA', 'SAF.PA', 'CS.PA', 'BN.PA', 'ACA.PA', 'GLE.PA', 'ORA.PA', 'VIE.PA', 'ENGI.PA', 'CAP.PA', 'RI.PA',
           'SGO.PA', 'LR.PA', 'ML.PA', 'PUB.PA', 'DSY.PA', 'EN.PA', 'HO.PA', 'ERF.PA',
           'NESN.SW', 'NOVN.SW', 'ROG.SW', 'UBSG.SW', 'ZURN.SW', 'ABBN.SW', 'CFR.SW', 'SIKA.SW', 'LONN.SW', 'GIVN.SW',
           'HOLN.SW', 'ALC.SW', 'SREN.SW', 'PGHN.SW', 'SCMN.SW', 'GEBN.SW', 'SLHN.SW', 'LOGN.SW', 'KNIN.SW',
           'SOON.SW', 'ADYEN.AS', 'INGA.AS', 'PRX.AS', 'HEIA.AS', 'AD.AS', 'WKL.AS', 'PHIA.AS', 'KPN.AS', 'NN.AS',
           'AKZA.AS', 'RAND.AS', 'IBE.MC', 'ITX.MC', 'SAN.MC', 'BBVA.MC', 'TEF.MC', 'ENEL.MI', 'ISP.MI', 'UCG.MI',
           'ENI.MI', 'NOVO-B.CO', 'DSV.CO', 'VWS.CO', 'ATCO-A.ST', 'VOLV-B.ST', 'ERIC-B.ST', 'INVE-B.ST', 'NDA-FI.HE',
           'NOKIA.HE', 'KNEBV.HE']
HOLDOUT_LOG = os.path.join(ROOT, 'backtests', 'holdout_log.csv')


def holdout_universe(test_name):
    """Rule 21: the holdout stocks (without those of assets.ini), only once per test. The use is written to
    backtests/holdout_log.csv before any price is loaded; a second use stops with an error."""
    if os.path.exists(HOLDOUT_LOG):
        used = pd.read_csv(HOLDOUT_LOG, sep=';')
        if test_name in set(used['test']):
            raise SystemExit(f"Rule 21: {test_name} has already used the holdout data "
                             f"({used.loc[used['test'] == test_name, 'date'].iloc[0]}). Its result is final.")
    with open(HOLDOUT_LOG, 'a', encoding='utf-8') as file:
        if os.path.getsize(HOLDOUT_LOG) == 0:
            file.write('test;date\n')
        file.write(f"{test_name};{time.strftime('%d/%m/%Y %H:%M')}\n")
    func, cl = setup()
    own = {s.upper() for (kind, s) in cl.read_assets()}
    return [(s, 'stock', s) for s in HOLDOUT if s.upper() not in own]


MIN_CLUSTERS, MIN_CLUSTERS_HALF = 60, 30   # rule 6/10: independent weeks in all and in each half (15 per half
#                                            until 10/12/2026: with so few cases the best variant is mostly luck)


def verdict(table):
    """Success rule 10 on the exact (unrounded) values of the longest horizon, validation sample only:
    at least MIN_CLUSTERS independent weeks in all and MIN_CLUSTERS_HALF in each half; economic edge = in both
    halves the excess over the baseline (mean over the weeks) at least 1 point and the average after costs above
    0; risk edge = excess not below -0.5 points and the mean lowest point at least 2 points less deep than the
    baseline. The hit rate is only extra information. Not the final answer: see release() (DSR, PBO, random
    test)."""
    if table.empty or 'clusters' not in table:
        return 'no cases'
    horizon = table['horizon'].max()
    rows = table[table['horizon'] == horizon].set_index('part')
    halves = [rows.loc[p] for p in ('first half', 'second half') if p in rows.index]
    if 'all' not in rows.index or len(halves) != 2:
        return 'too few independent cases – no conclusion'
    if rows.loc['all', 'clusters'] < MIN_CLUSTERS or min(h['clusters'] for h in halves) < MIN_CLUSTERS_HALF:
        return 'too few independent cases – no conclusion'
    if all(h['excess %'] >= 1 and h['avg %'] > 0 for h in halves):
        return 'economic edge in both halves'
    if all(h['excess %'] >= -0.5 and h['mean worst %'] - h['normal worst %'] >= 2 for h in halves):
        return 'risk edge in both halves'
    return 'no edge'


DATA_MAX_MISSING = 5.0   # shared rules point 2: % of asset-months without prices; above it "preliminary"


def data_ok(report):
    """True only when a data report exists and its own counts meet the requirements: at most DATA_MAX_MISSING %
    of the asset-months missing, and the split check was run and found nothing ('split problems' is an empty
    list). Computed again from the counts - a flag alone, or a new run on the same data, never lifts the lock;
    only data that really meet the requirements do."""
    if not report or not report.get('expected asset-months'):
        return False
    if report.get('split problems') != []:   # not checked (key missing) counts as not passed
        return False
    return report['missing asset-months'] / report['expected asset-months'] * 100 <= DATA_MAX_MISSING


def market_check(table, rule10):
    """Since 21/12/2026 (external re-check, H2 rest; docs/dev/backtesting.md "The market figure as a condition
    of the release"): True when an edge of rule 10 also holds against the market, otherwise the reason. In both
    halves the market figure of the longest horizon (`market excess %`, evaluate) must be at least 1 point for
    an economic edge and not below -0.5 for a risk edge - the limits of rule 10. A half without the figure
    counts as not passed. Without an edge of rule 10 there is nothing to check (True)."""
    if not rule10.endswith('edge in both halves') or rule10.startswith('no'):
        return True
    limit = 1.0 if rule10.startswith('economic') else -0.5
    rows = table[table['horizon'] == table['horizon'].max()].set_index('part')
    values = [float(rows.loc[part].get('market excess %', np.nan)) if part in rows.index else np.nan
              for part in ('first half', 'second half')]
    if not all(np.isfinite(value) for value in values):
        return 'market figure not computable in both halves'
    if min(values) < limit:
        return f"market excess {min(values):+.1f} < {limit:g} in one half"
    return True


def release(rule10, dsr, pbo_value=None, data=None, random_p=None, market=None):
    """The final decision (rules 9, 10, shared rules point 2): an alarm only when rule 10 finds an edge AND the
    deflated Sharpe ratio is at least 0.95 AND (when computed) the PBO is at most 0.05 AND (when computed, since
    10/12/2026) the random test of the best variant gives p at most 0.05 AND a data report shows that the data
    requirements are met (data_ok). Since 09/12/2026 no release without a data report. market: the result of
    market_check (True or the reason it failed; None = not computed, no gate - scripts that were not run
    again)."""
    edge = rule10.endswith('edge in both halves') and not rule10.startswith('no')
    dsr_ok = dsr is not None and np.isfinite(dsr) and dsr >= 0.95
    pbo_ok = pbo_value is None or (np.isfinite(pbo_value) and pbo_value <= 0.05)
    random_ok = random_p is None or (np.isfinite(random_p) and random_p <= 0.05)
    data_passed = data_ok(data)
    market_ok = market is None or market is True
    if edge and dsr_ok and pbo_ok and random_ok and data_passed and market_ok:
        return 'RELEASED (rule 10, DSR, PBO, data passed)' if random_p is None else \
            'RELEASED (rule 10, DSR, PBO, random test, data passed)'
    reasons = [] if edge else [f'rule 10: {rule10}']
    if not market_ok:
        reasons.append(str(market))
    if not data_passed:
        reasons.append('preliminary: data requirements not met' if data else 'no data report')
    if not dsr_ok:
        reasons.append(f"DSR {dsr:.2f} < 0.95" if dsr is not None and np.isfinite(dsr) else 'DSR not computable')
    if not pbo_ok:
        reasons.append(f"PBO {pbo_value:.2f} > 0.05")
    if not random_ok:
        reasons.append(f"random test p {random_p:.3f} > 0.05" if np.isfinite(random_p) else 'random test not computable')
    return 'not released – ' + '; '.join(reasons)


def judge(events, base, horizons, n_trials, title, use_pbo=False, data=None, random_test=True):
    """Rules 9 and 10 for all kinds of one test: prints per kind the table (rounded only for printing), the
    rule 10 verdict, the deflated Sharpe ratio of the weekly excess series of the longest horizon (n_trials as
    planned in docs/dev/backtesting.md - for a new test trials_total(); Sharpe variance under "no edge", see
    deflated_sharpe) and the final decision. use_pbo: the kinds are variants of one idea -> PBO over the
    monthly excess of each kind. random_test: the best of the kinds against the best of the kinds on random
    baseline days (best_of_random, printed with the mean of all kinds); each kind needs p <= 0.05.
    Returns {kind: (table, decision)}."""
    horizon = max(horizons)
    tables, series = {}, {}
    for kind, group in events.groupby('kind'):
        tables[kind] = evaluate(group, base, horizons)
        series[kind] = clusters(validation_cases(group, base, horizon))
    pbo_value = None
    if use_pbo and len(series) > 1:
        monthly = pd.DataFrame({k: x.groupby(x.index.asfreq('M')).mean() for k, x in series.items()}).fillna(0.0)
        pbo_value = pbo(monthly)
        print(f"\nPBO over {len(series)} variants (monthly excess): {pbo_value:.2f}")
    random = None
    if random_test:
        random = best_of_random({kind: event_pools(group, base, horizon) for kind, group in events.groupby('kind')})
        print_best_of_random(random, title)
    out = {}
    for kind, table in tables.items():
        rule10 = verdict(table)
        weeks = effective_weeks(series[kind], horizon)   # the overlap of the weekly windows counts (NEU-2)
        dsr = deflated_sharpe(series[kind], n_trials, periods=weeks)
        random_p = random['p'].get(kind, np.nan) if random else (np.nan if random_test else None)
        decision = release(rule10, dsr, pbo_value, data, random_p, market_check(table, rule10))
        print(f"\n== {title} · {kind} ==")
        print(table.round(2).to_string(index=False))
        print(f"rule 10: {rule10} · DSR ({n_trials} trials): {dsr:.2f} · decision: {decision}")
        needed = needed_excess(series[kind], n_trials, weeks)
        if np.isfinite(needed):   # information: what this test could have seen
            print(f"needed for DSR 0.95: a mean weekly excess of about {needed:.1f} points "
                  f"(measured {series[kind].mean():+.1f}, {len(series[kind])} weeks, counted as {weeks:.0f})")
        out[kind] = (table, decision)
    return out


# ── Shared rules of the planned pattern tests (docs/dev/backtesting.md, written down on 09/12/2026) ──────────

# Known stock splits (first trading day on the new basis, shares after / before), for the split check of the
# data: AAPL 2020, NVDA 2021 and 2024, AMZN and GOOGL 2022 (as in docs/dev/backtesting.md), and a few more.
KNOWN_SPLITS = {'AAPL': [('2020-08-31', 4)], 'NVDA': [('2021-07-20', 4), ('2024-06-10', 10)],
                'AMZN': [('2022-06-06', 20)], 'GOOGL': [('2022-07-18', 20)],
                'TSLA': [('2020-08-31', 5), ('2022-08-25', 3)], 'WMT': [('2024-02-26', 3)],
                'AVGO': [('2024-07-15', 10)]}


def price_split_problems(data, splits=None):
    """Split check of the prices (shared rules point 2): around every known split of an asset in `data` the
    price must be on one basis - the change from the last close before the split day to the close of the split
    day must stay below the square root of the split ratio (a 4-for-1 split not adjusted would show -75 %).
    Uses the price in the trading currency when there is one (no exchange-rate noise). A split day without a
    price counts as a problem too (not checked is not passed). Returns [(ticker, day, change %, ratio)]."""
    splits = KNOWN_SPLITS if splits is None else splits
    problems = []
    for ticker, events in splits.items():
        if ticker not in data:
            continue
        df = data[ticker][1]
        column = 'PriceNative' if 'PriceNative' in df else 'Price'
        series = pd.Series(df[column].to_numpy(float), index=pd.to_datetime(df['Date']).dt.normalize())
        for day, ratio in events:
            day = pd.Timestamp(day)
            if day not in series.index or not (series.index < day).any():
                if series.index.min() <= day <= series.index.max():
                    problems.append((ticker, day, np.nan, ratio))
                continue
            change = series[day] / series[series.index < day].iloc[-1]
            if not np.isfinite(change) or abs(np.log(change)) >= np.log(ratio) / 2:
                problems.append((ticker, day, (change - 1) * 100, ratio))
    return problems


def data_report(expected, data, start, end, required=('Price', 'PriceOpen', 'PriceHigh', 'PriceLow'), splits=None):
    """Shared rules point 2, printed before any result: which assets of the universe are usable and how many
    asset-months are missing. expected: [(name, kind, ticker)] of the universe; data: {ticker: (name, df)}.
    An asset that could not be loaded counts with every month of [start, end]; a loaded asset counts the months
    from its first price on (a later listing is no gap) that have no complete row (all `required` values).
    Missing data never removes an asset silently: every asset with a gap is listed with its reason. The split
    check (price_split_problems, `splits` default KNOWN_SPLITS) is part of the report.
    Returns dict: assets expected, assets usable, expected asset-months, missing asset-months, missing %,
    gaps [(ticker, reason)], split problems [(ticker, day, change %, ratio)], preliminary (data_ok fails)."""
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq='M')
    expected_months = missing = 0
    gaps_of = []
    for _name, _kind, ticker in expected:
        if ticker not in data:
            expected_months += len(months)
            missing += len(months)
            gaps_of.append((ticker, 'no prices from Yahoo or history too short'))
            continue
        df = data[ticker][1]
        dates = pd.to_datetime(df['Date'])
        first = max(pd.Timestamp(start), dates.min())
        span = [m for m in months if m >= first.to_period('M')]
        if all(c in df for c in required):
            complete = df[list(required)].notna().all(axis=1).to_numpy()
        else:
            complete = np.zeros(len(df), bool)   # a column is missing: no month is complete
        have = set(dates[complete].dt.to_period('M'))
        gaps = sum(1 for m in span if m not in have)
        expected_months += len(span)
        missing += gaps
        if gaps:
            gaps_of.append((ticker, f"{gaps} months without complete prices"))
    share = missing / expected_months * 100 if expected_months else 100.0
    report = {'assets expected': len(expected), 'assets usable': sum(1 for e in expected if e[2] in data),
              'expected asset-months': expected_months, 'missing asset-months': missing, 'missing %': share,
              'gaps': gaps_of, 'split problems': price_split_problems(data, splits)}
    report['preliminary'] = not data_ok(report)
    return report


def print_data_report(report, title):
    print(f"\n== data report · {title} (shared rules point 2) ==")
    print(f"   assets: {report['assets usable']} of {report['assets expected']} usable; asset-months missing: "
          f"{report['missing asset-months']} of {report['expected asset-months']} ({report['missing %']:.1f} %)"
          f"{' -> PRELIMINARY, no release possible' if report['preliminary'] else ''}")
    for ticker, reason in report['gaps']:
        print(f"   - {ticker}: {reason}")
    print(f"   split check: {len(report['split problems'])} problems")
    for ticker, day, change, ratio in report['split problems']:
        print(f"   - {ticker} {day:%d/%m/%Y}: {change:+.1f} % on a {ratio}-for-1 split day")


def cross_signals(df):
    """CaSa's Cross-EMA signals from the closes (as func.calc_indicator_fuctions: EMA12 and EMA26 with
    adjust=False): buy[t] = EMA12 crosses above EMA26 at the close of t, sell[t] = crosses below."""
    close = pd.Series(df['Price'].to_numpy(float))
    fast, slow = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    above = (fast > slow).to_numpy()
    buy, sell = np.zeros(len(close), bool), np.zeros(len(close), bool)
    buy[1:] = above[1:] & ~above[:-1]
    sell[1:] = ~above[1:] & above[:-1]
    return buy, sell


def retest_entries(df, zones=None, history=250, base_days=60, retest_days=20, confirm_days=10, tolerance=0.5):
    """Shared rules point 3: the retest pattern, walked forward. zones(before) -> (resistance, support) dicts
    with 'low'/'high' (default func.support_resistance on the `history` values up to the day before).
    Base: within `base_days` before the breakout the support was touched at least twice (a daily low at most
    `tolerance` ATR14 above its upper edge, touches at least 5 days apart) without a close more than `tolerance`
    ATR below its lower edge. Breakout: the first close more than `tolerance` ATR above the resistance; the
    breakout level (zone), the ATR14 and the day are STORED and stay fixed for this attempt (the daily zones are
    not computed again while it runs). Retest: within `retest_days` the first daily low at most `tolerance`
    stored ATR above the stored level. Confirmation: within `confirm_days` after the retest day the first close
    above the high of the retest day -> signal day (bought at the next open). A close more than `tolerance`
    stored ATR below the stored level ends the attempt. Stop = lowest low from the retest day to the
    confirmation - 1 stored ATR. One attempt per breakout.
    Returns a list of attempts (dicts: breakout_t, level_low, level_high, atr, status, end_t, and with a
    retest retest_t, for an entry t (signal day) and stop)."""
    if zones is None:
        func, _ = setup()
        zones = func.support_resistance
    close = df['Price'].to_numpy(float)
    high = df['PriceHigh'].to_numpy(float) if 'PriceHigh' in df else close
    low = df['PriceLow'].to_numpy(float) if 'PriceLow' in df else close
    daily_range = atr(df)
    attempts, t, n = [], history + 1, len(df)
    while t < n - 1:
        if close[t] <= close[t - 1] or not np.isfinite(daily_range[t]):   # a breakout needs a higher close
            t += 1
            continue
        resistance, support = zones(df.iloc[t - history:t].reset_index(drop=True))
        if resistance is None or support is None:
            t += 1
            continue
        a = daily_range[t]
        margin = tolerance * a
        if not (close[t] > resistance['high'] + margin >= close[t - 1]):
            t += 1
            continue
        window = range(max(0, t - base_days), t)
        touches, last_touch = 0, -99
        for d in window:
            if low[d] <= support['high'] + margin and d - last_touch >= 5:
                touches, last_touch = touches + 1, d
        if touches < 2 or min(close[d] for d in window) < support['low'] - margin:
            t += 1
            continue
        attempt = {'breakout_t': t, 'level_low': float(resistance['low']), 'level_high': float(resistance['high']),
                   'atr': float(a), 'status': 'expired: no retest'}
        floor = attempt['level_low'] - margin   # stored with the attempt: the zones of later days do not count
        retest, end = None, min(n - 1, t + retest_days)
        for d in range(t + 1, min(n, t + 1 + retest_days)):
            if close[d] < floor:
                attempt['status'], end = 'failed: close below the level', d
                break
            if low[d] <= attempt['level_high'] + margin:
                retest = d
                break
        if retest is not None:
            attempt['status'], attempt['retest_t'] = 'expired: no confirmation', retest
            end = min(n - 1, retest + confirm_days)
            for c in range(retest + 1, min(n - 1, retest + 1 + confirm_days)):
                if close[c] < floor:
                    attempt['status'], end = 'failed: close below the level', c
                    break
                if close[c] > high[retest]:
                    attempt.update(status='entry', t=c, stop=float(low[retest:c + 1].min() - a))
                    end = c
                    break
        attempt['end_t'] = end
        attempts.append(attempt)
        t = end + 1   # one attempt per breakout; the search for the next breakout starts after it ended
    return attempts


def control_stop(df, u, k, daily_range=None):
    """Stop of a control purchase decided after the close of day u (bought at the open of u + 1): k ATR14 below
    the close of u, with the ATR14 of day u - the last completed day before the purchase (no high or low of
    the purchase day)."""
    daily_range = atr(df) if daily_range is None else daily_range
    return float(df['Price'].iloc[u]) - k * daily_range[u]


def matched_control(df, t, stop, n=20, seed=0, start=None, end=None, days=None, daily_range=None, **trade_kwargs):
    """Shared rules point 5: the baseline of ONE signal trade. Stop distance in ATR14 units of the signal day t
    (k = (close of t - stop) / ATR14 of t); n random days u of the same asset with a date in [start, end) (the
    same half of the period), each with stop = close of u - k x ATR14 of u (control_stop) and the same exit,
    stop type and costs (trade_kwargs for simulate_trade). Entries at or below their stop are not bought and
    replaced by the next random day. days: fixed candidate days (tests). The n trades form one comparison value
    for this trade (mean return, share of gains, mean lowest point) - not n extra cases; their single returns
    (rets) are the pool of the random test (trade_pools, best_of_random).
    Returns dict(ret, up, worst, n, stops, days, rets) or None."""
    daily_range = atr(df) if daily_range is None else daily_range
    if not np.isfinite(daily_range[t]) or daily_range[t] <= 0:
        return None
    k = (float(df['Price'].iloc[t]) - stop) / daily_range[t]
    if days is None:
        dates = pd.to_datetime(df['Date'])
        mask = np.isfinite(daily_range) & _within(dates, start, end)
        candidates = np.flatnonzero(mask)
        candidates = candidates[candidates < len(df) - 2]
        days = np.random.default_rng(seed + int(t)).permutation(candidates)
    results, stops, used = [], [], []
    kwargs = dict(trade_kwargs, skip_invalid=True)
    for u in days:
        u = int(u)
        s = control_stop(df, u, k, daily_range)
        trade = simulate_trade(df, u, stop=s, **kwargs)
        if trade is None or 'skipped' in trade:
            continue
        results.append(trade)
        stops.append(s)
        used.append(u)
        if len(results) == n:
            break
    if not results:
        return None
    rets = np.array([r['ret'] for r in results])
    return {'ret': float(rets.mean()), 'up': float((rets > 0).mean()), 'n': len(results),
            'worst': float(np.mean([r['worst'] for r in results])), 'stops': stops, 'days': used,
            'rets': rets.tolist()}


def matched_table(trades, middle):
    """Rule 10 for trades with a matched control (shared rules point 5): per trade one case, excess = return -
    control return (the control days are its baseline, not extra cases). Trades of one asset do not overlap (a
    new entry only after the last trade ended), so every trade is an independent case; cases of the same
    calendar week form one cluster (rule 6). Halves split at `middle` (the middle of the price period, the same
    split as for drawing the control days). Same columns as evaluate() (horizon 1), so verdict() decides.
    trades: dicts with date, asset, ret, worst, control (dict of matched_control)."""
    rows = [{'date': tr['date'], 'asset': tr['asset'], 'week': pd.Timestamp(tr['date']).to_period('W'),
             'signed': tr['ret'], 'normal': tr['control']['ret'], 'normal_up': tr['control']['up'],
             'worst': tr['worst'], 'normal_worst': tr['control']['worst'],
             'excess': tr['ret'] - tr['control']['ret']} for tr in trades if tr.get('control')]
    cases = pd.DataFrame(rows)
    out = []
    if cases.empty:
        return pd.DataFrame(out), cases
    for part, start, stop in (('all', None, None), ('first half', None, middle), ('second half', middle, None)):
        group = cases[_within(cases['date'], start, stop)]
        if group.empty:
            continue
        weekly = clusters(group)
        gains, losses = group.loc[group['signed'] > 0, 'signed'].sum(), -group.loc[group['signed'] < 0, 'signed'].sum()
        out.append({'horizon': 1, 'part': part, 'n': len(group), 'independent': len(group),
                    'assets': group['asset'].nunique(), 'clusters': len(weekly),
                    'right %': (group['signed'] > 0).mean() * 100, 'normal %': group['normal_up'].mean() * 100,
                    'avg %': group['signed'].mean(), 'normal avg %': group['normal'].mean(),
                    'excess %': weekly.mean(),
                    't': weekly.mean() / weekly.std(ddof=1) * np.sqrt(len(weekly)) if len(weekly) > 2 and weekly.std(ddof=1) > 0 else np.nan,
                    'median %': group['signed'].median(), 'profit factor': gains / losses if losses else np.inf,
                    'largest loss %': group['signed'].min(), 'mean worst %': group['worst'].mean(),
                    'normal worst %': group['normal_worst'].mean()})
    return pd.DataFrame(out), cases


def hold_curve(data, start, end, start_capital=10000.0):
    """Buying and holding the universe with equal weights from `start` (assets with a price that day), valued at
    the daily close, dividends added as cash, COSTS paid once. For the depot comparison (shared rules point 7)."""
    calendar = pd.bdate_range(start, end)
    total = pd.Series(0.0, index=calendar)
    members = []
    for _ticker, (_name, df) in data.items():
        series = pd.Series(df['Price'].to_numpy(float), index=pd.to_datetime(df['Date']))
        series = series[~series.index.duplicated()]
        if series.index.min() > pd.Timestamp(start) or series.index.max() < pd.Timestamp(start):
            continue
        div = pd.Series(df['DividendEUR'].to_numpy(float) if 'DividendEUR' in df else np.zeros(len(df)),
                        index=pd.to_datetime(df['Date']))
        div = div[~div.index.duplicated()]
        members.append((series, div))
    if not members:
        return pd.Series(dtype=float)
    stake = start_capital * (1 - COSTS / 100) / len(members)
    for series, div in members:
        prices = series.reindex(calendar, method='ffill')
        shares = stake / float(prices.iloc[0])
        paid = div.reindex(calendar, fill_value=0.0).cumsum()
        total += shares * (prices + paid)
    return total


def depot_hurdle(strategy, etf):
    """Shared rules point 7, the personal depot requirement (exact values of curve_exact, both in euro over the
    same days after comparable costs): passed when % per year is at least that of the ETF, or when the largest
    fall is at least a third smaller - (ETF fall - strategy fall) / ETF fall >= 1/3, a relative reduction - with
    at most 1 percentage point a year less. Returns (passed, reason)."""
    s, e = strategy['% per year'], etf['% per year']
    fall_s, fall_e = abs(strategy['largest fall %']), abs(etf['largest fall %'])
    if s is None or e is None:
        return False, 'not computable'
    if s >= e:
        return True, f"return {s:.2f} % a year >= ETF {e:.2f} %"
    reduction = (fall_e - fall_s) / fall_e if fall_e > 0 else 0.0
    if reduction >= 1 / 3 and s >= e - 1:
        return True, f"risk advantage: largest fall {reduction * 100:.0f} % smaller, return {s - e:+.2f} points"
    return False, f"return {s - e:+.2f} points a year vs. the ETF, largest fall {reduction * 100:.0f} % smaller"


def split_adjusted_shares(shares, splits):
    """Quality test stage 1: the SEC reports share counts as filed; Yahoo's prices are adjusted for every later
    split. Each count is put on Yahoo's basis: multiplied by the ratios of all splits after its date (e.g. 4.0
    for a 4-for-1 split). Price x share count is then the real market value on every day - no look-ahead,
    because the adjusted price carries the same factor. shares, splits: Series indexed by date."""
    out = shares.astype(float).copy()
    for day, ratio in splits.items():
        out[out.index < pd.Timestamp(day)] *= float(ratio)
    return out


def split_jumps(prices, shares, splits, limit=50.0):
    """Quality test stage 1, the split check: the market value (split-adjusted price x the share count of the
    latest filing up to each day) must not jump on a split day or on a filing day (where a count as filed after
    a split would show the split factor). Change from the day before to that day; returns [(day, change %)]
    above `limit` % - an empty list means that price and share count have the same basis throughout."""
    counts = shares.sort_index().reindex(prices.index, method='ffill')
    value = prices * counts
    checked = sorted(set(pd.to_datetime(list(splits.index))) | set(counts.index[counts.ne(counts.shift()) &
                                                                                counts.shift().notna()]))
    jumps = []
    for day in checked:
        if day not in value.index or not (value.index < day).any():
            continue
        before, after = value[value.index < day].iloc[-1], value[day]
        if np.isfinite(before) and np.isfinite(after) and before > 0:
            change = (after / before - 1) * 100
            if abs(change) > limit:
                jumps.append((pd.Timestamp(day), change))
    return jumps


COMPARE_DRAWS = 2000


def compare_methods(events_a, base_a, events_b, base_b, horizon, draws=COMPARE_DRAWS, seed=0, min_cases=30):
    """Two ways to compute the same signals (docs/dev/backtesting.md "Comparing two methods", external review M4):
    per side the independent cases (validation_cases), the difference B minus A of the mean excess and its 95 %
    range from a bootstrap over the calendar weeks with a case on either side (the same weeks for both sides).
    Returns {n a, n b, excess a %, excess b %, difference %, low %, high %, verdict}."""
    sides = [validation_cases(events, base, horizon) for events, base in ((events_a, base_a), (events_b, base_b))]
    row = {'n a': len(sides[0]), 'n b': len(sides[1]),
           'excess a %': sides[0]['excess'].mean() if len(sides[0]) else np.nan,
           'excess b %': sides[1]['excess'].mean() if len(sides[1]) else np.nan}
    if min(len(side) for side in sides) < min_cases:
        return dict(row, **{'difference %': np.nan, 'low %': np.nan, 'high %': np.nan,
                            'verdict': 'too few independent cases - no conclusion'})
    weeks = sorted(set(sides[0]['week'].astype(str)) | set(sides[1]['week'].astype(str)))
    sums, counts = [], []
    for side in sides:
        grouped = side.groupby(side['week'].astype(str))['excess']
        sums.append(grouped.sum().reindex(weeks, fill_value=0.0).to_numpy(float))
        counts.append(grouped.count().reindex(weeks, fill_value=0).to_numpy(float))
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(weeks), size=(draws, len(weeks)))
    means = [sums[i][drawn].sum(axis=1) / np.maximum(counts[i][drawn].sum(axis=1), 1) for i in (0, 1)]
    low, high = np.percentile(means[1] - means[0], [2.5, 97.5])
    verdict = ('B better' if low > 0 else 'B worse' if high < 0 else 'no measurable difference')
    return dict(row, **{'difference %': row['excess b %'] - row['excess a %'], 'low %': low, 'high %': high,
                        'verdict': verdict})
