# --- Standard Library ---
import os
import time
from datetime import datetime, timedelta
import random
import math
import html
import importlib.metadata
import io
import json
import contextlib
import contextvars
import logging
import re
import socket
import subprocess
import textwrap
import traceback
import urllib.parse
import uuid
import warnings
import xml.etree.ElementTree as ElementTree

# --- External Packages ---
import requests #instal
import pandas as pd #instal
import numpy as np # install
import yfinance as yf #Install
# yfinance itself still uses "inplace=True", which pandas 3.1 marks as deprecated. Harmless; only this
# one notice is hidden (CaSa's own code does not use inplace), all other warnings stay visible.
# Must come after "import yfinance": yfinance switches its own deprecation warnings on when imported.
warnings.filterwarnings('ignore', message=r'The inplace keyword .* is deprecated')

import data_sources as ds   # the names of the data sources in pictures, messages and files for an AI
import data_quality as dq   # checks of the loaded prices (stage 2 of the data-quality review)
import portfolio_math as pm
import phases   # beta: the phase band above daily charts
import price_log   # beta: writes down odd and corrected daily prices for four weeks, changes nothing
import style   # the look of all pictures: colours, sizes, lines (docs/design/style-guide.md)
import matplotlib #Install
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms
import multiprocessing as mp

style.load_font()


def minus(text):
    """A number as text with the minus sign of print (−) instead of the hyphen, in every picture."""
    return str(text).replace('-', '\u2212')


_message_queue = None
# Program files (quality_list.txt, logo.png). The user's files are in its folder data (classes.DATA_DIR), the
# working folder while CaSa runs: relative paths (config.ini, assets.ini, logfile.txt, plots ...) mean data.
PROGRAM_DIR = os.path.dirname(os.path.abspath(__file__))
seven_day_price_change = 0.0
output_dir = 'plots'
previous_alarm_change = 0.0
total_loss_limit = -5.0   # loss limit alarm: total P&L of a position in % (config.ini [alertsconfig])
LOSS_LOOKBACK_DAYS = 7    # calendar days the loss limit is checked again after a time without a check (cl.CryptoStock.loss_since)
coingecko_api_key = ''   # optional, from config.ini [coingecko] api_key
anthropic_api_key = ''   # optional, from config.ini [anthropic] api_key (empty = Claude API not used)
anthropic_model = 'claude-opus-5-5'   # from config.ini [anthropic] model
help_training_pattern = False   # config.ini [beta] patterntraining: verdict buttons below chart patterns
beta_updates = False   # config.ini [beta] betaupdates: yes = the update check also offers beta versions
beta_phases = False             # config.ini [beta] phases: the phase band above daily charts (phases.py)
# config.ini [privacy] (/settings -> Privacy, read again before every analysis and after a change):
privacy_telegram = False   # yes = no quantity, average cost or euro amount of a position in CaSa's messages
privacy_guide = False      # yes = the same for the Guide request (file and API)
DIVIDEND_MAX_SHARE = 0.25   # a dividend above this share of the price is taken for a unit mistake of Yahoo

# ── network problems: their own level NETWORK in logfile.txt and /status (the user's wish of 13/12/2026) ──
# A server that cannot be reached (no internet, timeout, DNS, a gateway that does not answer) is not an error of
# CaSa: it tries again by itself. Too many requests (HTTP 429) is a limit, not a network problem (WARNING).
_NETWORK_ERRORS = {'ConnectionError', 'TimeoutError', 'Timeout', 'ConnectTimeout', 'ReadTimeout', 'WriteTimeout',
                   'PoolTimeout', 'TimedOut', 'NetworkError', 'ConnectError', 'ReadError', 'WriteError',
                   'RemoteProtocolError', 'APIConnectionError', 'APITimeoutError', 'NewConnectionError',
                   'NameResolutionError', 'gaierror'}
_NOT_NETWORK = {'BadRequest'}   # Telegram: a subclass of NetworkError, but the message itself was rejected
_NETWORK_TEXT = re.compile(r'timed? ?out|connection (?:aborted|reset|refused)|could not resolve|name resolution|'
                           r'temporary failure in name|network is unreachable|no route to host|remote end closed|'
                           r'failed to establish a new connection|bad gateway|service unavailable|gateway time|'
                           r'curl: \((?:6|7|16|18|28|35|52|55|56|92|95|96)\)', re.IGNORECASE)
YAHOO_HOST = 'query2.finance.yahoo.com'   # the server of yfinance's price requests
YAHOO_EMPTY_WAITS = (15, 60)   # seconds after the 1st and 2nd empty answer while Yahoo can be reached; then no more tries


class NoConnection(ConnectionError):
    """No data: the source could not be reached on any try (no internet, timeout, server down)."""


unreachable = set()   # symbols (lower case) whose last download failed only for lack of a connection


def is_network_error(error):
    """True when an error (or the error that caused it) only means that a server could not be reached; also for
    the text of a library's log line."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, str):
            return bool(_NETWORK_TEXT.search(error))
        names = {cls.__name__ for cls in type(error).__mro__}
        if names & _NOT_NETWORK:
            return False
        if names & _NETWORK_ERRORS or _NETWORK_TEXT.search(str(error)):
            return True
        error = error.__cause__ or error.__context__
    return False


def level_of(error, level='WARNING'):
    """The log level of a caught error: NETWORK when a server could not be reached, otherwise level."""
    return 'NETWORK' if is_network_error(error) else level


def reachable(host, port=443, timeout=5):
    """True when a connection to the server can be opened (nothing is sent). yfinance hides its errors and
    answers with empty prices: this tells a missing connection from an empty answer."""
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


MIN_PRICES = 26   # finished days an analysis needs (the slow average of the crossovers)


class TooNew(ValueError):
    """An asset that has not been traded long enough for an analysis: no error, it solves itself."""


def check_new(name, asset_type, df):
    """TooNew with a text for the chat when df (daily prices) is the whole short history of a new listing. Few prices of an
    asset whose first one is older than 60 days are a gap of the source and stay an ordinary error."""
    finished = finished_days(df)[0]
    if finished is None or not 0 < len(finished) < MIN_PRICES:
        return
    first = pd.Timestamp(finished['Date'].iloc[0])
    if pd.Timestamp.now() - (first.tz_localize(None) if first.tz is not None else first) > pd.Timedelta(days=60):
        return
    unit, missing = 'trading day' if asset_type == 'stock' else 'day', MIN_PRICES - len(finished)
    raise TooNew(f"{name} is too new for an analysis: {len(finished)} {unit}{'s' if len(finished) > 1 else ''} so far, CaSa needs "
                 f"{MIN_PRICES}.\nWhat to do: nothing, it works by itself after {missing} more {unit}{'s' if missing > 1 else ''}.")


def no_data(symbol):
    """The error of an analysis whose download brought no data: NoConnection when every try failed for lack of
    a connection (logged as NETWORK), ValueError otherwise."""
    if str(symbol).lower() in unreachable:
        return NoConnection('no connection to the data source on 5 attempts')
    return ValueError('no data received (symbol unknown to the source, source unavailable or too many requests)')


def _remember_unreachable(symbol, network_only):
    (unreachable.add if network_only else unreachable.discard)(str(symbol).lower())


def get_stock(symbol, period):
    df = pd.DataFrame()
    
    if period == '6mo':
        interval = '1h'
    else:
        interval = '1d'
    
    # Exponential backoff: Start with shorter waits, increase over time
    wait_times = [60, 120, 300, 600, 900]  # 1min, 2min, 5min, 10min, 15min
    network_only = True   # every try failed for lack of a connection (see no_data)
    empty = 0             # empty answers while Yahoo could be reached

    for i in range(5):
        try:
            # Random delay before request to avoid patterns (1-3 seconds)
            time.sleep(random.uniform(1, 3))
            
            # Fetch data from Yahoo Finance
            stock = yf.Ticker(symbol)
            # auto_adjust=False: prices only split-adjusted, not dividend-adjusted (same as TradingView/Xetra)
            df = stock.history(period=period, interval=interval, timeout=20, auto_adjust=False)
            
            if not df.empty:
                break
            else:
                # yfinance hides a missing connection as an empty answer: no connection waits 30 s. An empty answer
                # while Yahoo can be reached is mostly a symbol Yahoo does not know (any more): two short waits,
                # then no more tries (a limit of Yahoo comes as the error "Too Many Requests", below). Until
                # 13/12/2026 it waited 18 minutes and held up the whole analysis and the plan checks.
                offline = not reachable(YAHOO_HOST)
                network_only = network_only and offline
                empty += not offline
                last = i == 4 or empty > len(YAHOO_EMPTY_WAITS)
                wait_time = 30 if offline else YAHOO_EMPTY_WAITS[min(empty, len(YAHOO_EMPTY_WAITS)) - 1]
                # only in the log: a failed analysis is reported once at the end (_analyse_items)
                log_print(f"Yahoo {symbol}: {'not reachable' if offline else 'empty response'} (attempt {i+1}/5)"
                          + ("" if i == 4 else ", no more tries" if last else f", waiting {wait_time} s"),
                          'NETWORK' if offline else 'WARN')
                if last:
                    break
                time.sleep(wait_time)
                
        except Exception as e:
            error_msg = str(e).lower()
            
            # Determine wait time based on error type
            if 'rate limit' in error_msg or 'too many requests' in error_msg:
                wait_time = wait_times[i] if i < len(wait_times) else 900
            else:
                wait_time = 30  # Shorter wait time for other errors
            
            # only in the log: a failed analysis is reported once at the end (_analyse_items)
            level = level_of(e)
            network_only = network_only and level == 'NETWORK'
            log_print(f"Yahoo {symbol}: {str(e).strip()[:150]} (attempt {i+1}/5)"
                      + (f", waiting {wait_time} s" if i < 4 else ""), level)

            if i < 4:  # Do not wait after the last attempt
                time.sleep(wait_time)

    _remember_unreachable(symbol, df.empty and network_only)
    if df.empty:
        return None

    # Yahoo sometimes delivers the last day without price. If that day was already traded, its current
    # price stands in until the closing price comes; otherwise (night, before the opening) the day is skipped.
    df = _fill_today(stock, symbol, df)
    # Days without price are skipped instead of failing the whole analysis with
    # "Missing or invalid values in Price".
    missing = df['Close'].isna() | (df['Close'] <= 0)
    if missing.any():
        days = ', '.join(pd.to_datetime(df.index[missing]).strftime('%d/%m/%Y'))
        log_print(f"Yahoo {symbol}: {int(missing.sum())} day(s) without price skipped ({days})", 'WARN')
        df = df[~missing]
        if df.empty:
            return None
    if interval == '1d':
        df = _drop_filler_rows(symbol, df)
        if df.empty:
            return None
    # a missing volume stays unknown (NaN), not 0 = no trade (data_quality: volume signals off when too many)

    if 'Date' not in df.columns:
        df['Date'] = df.index
    
    df = df.copy()  # keep the full history, cut_to_window() cuts it later
    df['Price'] = stock_prices_in_eur(stock, df, period)
    # Daily high/low in EUR with the same conversion factor (for support/resistance like on TradingView)
    factor = df['Price'] / df['Close']
    df['PriceHigh'] = df['High'] * factor
    df['PriceLow'] = df['Low'] * factor
    df['PriceOpen'] = df['Open'] * factor   # opening price in EUR (used by the backtests: buy at the next open)
    # Dividend per share in EUR on its ex-date, 0 on other days. Yahoo gives it in the unit of the price (pence
    # in London: checked 13/12/2026 with ULVR.L and SHEL.L, about 1 % of the price), so the same factor converts it.
    dividends = df['Dividends'].fillna(0) if 'Dividends' in df else pd.Series(0.0, index=df.index)
    implausible = dividends > DIVIDEND_MAX_SHARE * df['Close']
    if implausible.any():
        days = ', '.join(pd.to_datetime(df.index[implausible]).strftime('%d/%m/%Y'))
        log_print(f"Yahoo {symbol}: dividend above {DIVIDEND_MAX_SHARE:.0%} of the price left out ({days})", 'WARN')
        dividends = dividends.where(~implausible, 0.0)
    df['Dividend'] = dividends * factor
    # Price in the currency of the exchange (e.g. USD for NVDA): shown in brackets next to the EUR values
    currency = stock.get_history_metadata().get('currency') or 'EUR'
    df['PriceNative'] = df['Close'] / 100 if currency in ('GBp', 'GBX') else df['Close']
    native_currency = 'GBP' if currency in ('GBp', 'GBX') else currency

    df_inverted = df.reset_index(drop=True)
    df_inverted = df_inverted.rename(columns={'index': 'Date'})
    
    columns_to_drop = ['Close', 'Adj Close', 'Open', 'High', 'Low', 'Dividends', 'Stock Splits', 'Capital Gains']
    df_dropped = df_inverted.drop(columns=[col for col in columns_to_drop if col in df_inverted.columns])
    
    # order, doubled days, rows from the future, high/low, volume gaps, the age of the last price
    df_dropped, report = dq.check_prices(df_dropped, 'stock', 'days' if interval == '1d' else 'hours')
    if df_dropped.empty:
        return None
    df_dropped.attrs['quality'] = report
    df_dropped.attrs['currency'] = native_currency   # for the values in brackets in the chart (native_text)
    # The daily bar of a running trading day is the current price, not a close (finished_days)
    if interval == '1d':
        metadata = stock.get_history_metadata() or {}
        df_dropped.attrs['provisional'] = running_day(pd.Timestamp(df_dropped['Date'].iloc[-1]), metadata)
        df_dropped.attrs['as_of'] = market_time(metadata) if df_dropped.attrs['provisional'] else None
        # in the currency of the exchange: an exchange rate that changes is no corrected price
        price_log.observe('stock', symbol, df_dropped, 'PriceNative', df_dropped.attrs['provisional'])
    return df_dropped


def _fill_today(stock, symbol, df):
    """Last row without closing price: when Yahoo's last trade is from that day, use its current price
    (the closing price follows later). Otherwise the row stays empty and is skipped."""
    if df.empty or not pd.isna(df['Close'].iloc[-1]):
        return df
    try:
        info = stock.info
        price, traded = float(info['regularMarketPrice']), int(info['regularMarketTime'])
    except Exception:
        return df   # no current price: the day is skipped
    day = pd.Timestamp(df.index[-1])
    trade = pd.Timestamp(traded, unit='s', tz='UTC')
    trade = trade.tz_convert(day.tz) if day.tz is not None else trade.tz_localize(None)
    if trade.date() != day.date() or not math.isfinite(price) or price <= 0:
        return df
    df = df.copy()
    for column in ('Close', 'Open', 'High', 'Low', 'Adj Close'):
        if column in df and pd.isna(df[column].iloc[-1]):
            df.loc[df.index[-1], column] = price
    log_print(f"Yahoo {symbol}: no closing price yet for {day:%d/%m/%Y}, current price {price:.2f} used")
    return df


_filler_logged = {}   # symbol -> (number, last day) of the filler rows already in the log: once, not every run


def filler_rows(df):
    """Yahoo's filler rows of a daily history (Open, High, Low, Close, Volume): a trading day without data of the
    exchange that comes as open = high = low = close = the close before and volume 0 (data-quality review 20/12/2026:
    33 normal trading days of one DAX stock in 2025, one of another). Counted as a day it shows a move of 0 % and the
    next day twice the move, lowers the volume averages and would be a price nobody traded at in the backtests. Only
    for values with volume (at least half of the days): indices and exchange rates have none. True = filler row."""
    needed = ('Open', 'High', 'Low', 'Close', 'Volume')
    if len(df) < 2 or any(column not in df for column in needed):
        return pd.Series(False, index=df.index)
    volume = df['Volume'].fillna(0)
    if (volume > 0).mean() < 0.5:
        return pd.Series(False, index=df.index)
    close = df['Close'].astype(float)

    def same(a, b):
        return pd.Series(np.isclose(a.astype(float), b.astype(float), rtol=1e-9, atol=0), index=df.index)

    flat = same(df['Open'], close) & same(df['High'], close) & same(df['Low'], close)
    return flat & (volume == 0) & same(close, close.shift(1))


def _drop_filler_rows(symbol, df):
    """The daily history without Yahoo's filler rows (filler_rows); one line in the log per change, not every run."""
    filler = filler_rows(df)
    if not filler.any():
        return df
    days = pd.to_datetime(df.index[filler])
    note = (int(filler.sum()), f"{days[-1]:%d/%m/%Y}")
    if _filler_logged.get(symbol) != note:
        _filler_logged[symbol] = note
        log_print(f"Yahoo {symbol}: {note[0]} day(s) without trading data left out (open = high = low = close = the "
                  f"close before, volume 0; the last on {note[1]})", 'WARN')
    return df[~filler]


RUNNING_DAY_DELAY = pd.Timedelta(minutes=15)   # after the end of trading, until Yahoo's close of the day is final


def _stamp(value, zone='UTC'):
    """A time of Yahoo's metadata (Timestamp, or seconds since 1970 in older yfinance) as Timestamp in `zone`."""
    if value is None:
        return None
    try:
        stamp = (pd.Timestamp(value, unit='s', tz='UTC') if isinstance(value, (int, float, np.integer, np.floating))
                 else pd.Timestamp(value))
    except (TypeError, ValueError):
        return None
    if pd.isna(stamp):
        return None
    return (stamp.tz_localize('UTC') if stamp.tz is None else stamp).tz_convert(zone)


def running_day(day, metadata, now=None):
    """True when the daily bar of `day` (Yahoo's time stamp of the bar, in the exchange's time zone) can still change:
    it is today at the exchange and its regular trading has not ended at least RUNNING_DAY_DELAY ago. The end is the
    time of day of Yahoo's regular trading period of the request (metadata currentTradingPeriod; on a weekend it is
    Friday's - checked 20/12/2026: SAP.DE 17:30 Europe/Berlin, MSFT 16:00 America/New_York, 2222.SR 15:00 on a
    Sunday) on the day of the bar. Without the trading hours today's bar counts as running, to be safe."""
    metadata = metadata or {}
    day = pd.Timestamp(day)
    zone = day.tz if day.tz is not None else (metadata.get('exchangeTimezoneName') or 'UTC')
    if day.tz is None:
        day = day.tz_localize(zone)
    now = pd.Timestamp.now(tz=zone) if now is None else _stamp(now, zone)
    if day.date() != now.date():
        return day.date() > now.date()   # an earlier day is finished; a later one (the PC's clock behind) is not
    try:
        end = _stamp(metadata['currentTradingPeriod']['regular']['end'], zone)
    except (KeyError, TypeError):
        end = None
    if end is None:
        return True
    end = pd.Timestamp.combine(day.date(), end.time()).tz_localize(zone)
    return now < end + RUNNING_DAY_DELAY


def market_time(metadata):
    """Time of the last price in Yahoo's metadata (regularMarketTime) in UTC; now when it is missing."""
    return _stamp((metadata or {}).get('regularMarketTime')) or pd.Timestamp.now(tz='UTC')


def exchange_prices(df):
    """The bars of a stock for the analysis: the prices of its exchange (PriceNative, open/high/low with the day's
    factor) times one rate, the last bar's - so the last price is the euro price and every older one what it would
    be worth at that rate. Signals, zones, patterns, score and the chart then follow the stock's own market as on
    its exchange (an exchange-rate move is not a price move); the position, profit and day change use the euro
    prices at each day's rate (calc_state_fuctions eur=; kept as PriceEUR for the AI's day change in euro).
    Without PriceNative or in euro df stays as it is.
    Decided 20/12/2026 after a registered comparison (backtesting.md: "Analysis in the trading currency")."""
    if df is None or df.empty or 'PriceNative' not in df:
        return df
    native = df['PriceNative'].to_numpy(float)
    price = df['Price'].to_numpy(float)
    if not np.isfinite(native[-1]) or not native[-1] or np.nanmax(np.abs(price / native - 1)) <= 0.001:
        return df
    factor = native / price * (price[-1] / native[-1])
    out = df.copy()
    out['PriceEUR'] = df['Price']
    for column in ('Price', 'PriceHigh', 'PriceLow', 'PriceOpen'):
        if column in out:
            out[column] = df[column].to_numpy(float) * factor
    return out


def finished_days(df):
    """(the finished days, the running day or None). Close-based figures - indicators, score, support and resistance,
    chart patterns and the alarms built on them - use only finished trading days (the user's rule, 20/12/2026). The
    daily bar of a running day (marked by get_stock/get_crypto: attrs 'provisional') is the current price: a dict with
    date, price (EUR), native price and the time of the price (as_of, UTC) for the price alarms, the position and the
    texts ("intraday")."""
    if df is None or len(df) < 2 or not df.attrs.get('provisional'):
        return df, None
    row = df.iloc[-1]
    native = row['PriceNative'] if 'PriceNative' in df else None
    live = {'date': pd.Timestamp(row['Date']), 'price': float(row['Price']),
            'native': float(native) if native is not None and pd.notna(native) else None,
            'as_of': df.attrs.get('as_of') or pd.Timestamp.now(tz='UTC')}
    finished = df.iloc[:-1].reset_index(drop=True)
    finished.attrs = {**df.attrs, 'provisional': False, 'as_of': None}
    return finished, live


def local_time(stamp):
    """A time stamp in the time zone of the computer CaSa runs on (a time without zone counts as UTC)."""
    stamp = pd.Timestamp(stamp)
    return (stamp.tz_localize('UTC') if stamp.tz is None else stamp).tz_convert(datetime.now().astimezone().tzinfo)


def live_text(df, live, asset_type=None):
    """One line for the messages while a trading day runs: the figures stand on the last close, the price is the
    current one, e.g. 'Figures on the close of Thu 17/12/2026 · price now 71.20 € (+0.8 %, intraday 15:02)';
    '' without a running day."""
    if live is None or df is None or df.empty:
        return ''
    close = float(df['Price'].iloc[-1])
    change = (live['price'] / close - 1) * 100 if close else 0.0
    utc = ' (UTC day)' if asset_type == 'crypto' else ''
    return (f"Figures on the close of {pd.Timestamp(df['Date'].iloc[-1]):%a %d/%m/%Y}{utc} · price now "
            f"{format_euro(live['price'])} ({change:+.1f} %, intraday {local_time(live['as_of']):%H:%M})")


def price_is_intraday(symbol, asset_type, now=None):
    """Whether the current price of a price alarm is a price of a running trading day (then marked "intraday"): crypto
    always (it trades around the clock; its day closes at 00:00 UTC), a stock when its last trade is from today at its
    exchange and the regular trading has not ended (running_day). Without Yahoo's metadata: intraday, to be safe."""
    if asset_type == 'crypto':
        return True
    try:
        metadata = yf.Ticker(symbol).get_history_metadata() or {}
    except Exception:
        return True
    traded = _stamp(metadata.get('regularMarketTime'), metadata.get('exchangeTimezoneName') or 'UTC')
    return True if traded is None else running_day(traded.normalize(), metadata, now)


_fx_cache = {}   # (currency, period) -> (time, daily rates): one request per currency and hour, not per stock


def local_days(index):
    """Calendar day of each time stamp in the time zone of its exchange (Yahoo: Xetra 00:00+01:00, NYSE
    00:00-05:00, Tokyo 00:00+09:00). Converting to UTC first would move European and Asian days to the
    day before."""
    stamps = pd.DatetimeIndex(pd.to_datetime(index))
    if stamps.tz is not None:
        stamps = stamps.tz_localize(None)   # keeps the local date and time, only drops the zone
    # one unit for all days: with pandas 3 Yahoo's daily bars have seconds, hourly bars microseconds, and
    # merge_asof/reindex of the two failed ("incompatible merge keys", 12/12/2026)
    return stamps.normalize().as_unit('ns')


def fx_day_closes(ticker, period):
    """Daily closes of a Yahoo exchange rate (e.g. USDEUR=X) by local day: the rate at the end of each day.
    Yahoo's daily bar of day D holds the rate at midnight London at its start (open and close almost equal), i.e.
    about the close of the day before - checked on 12/12/2026 against Yahoo's hourly bars (5 pairs, 6 months) and
    TradingView. So the end of a day is the value of the next bar; the weekdays of the last 5 days take their last
    hourly rate (today the latest one); without hourly data the newest day keeps its own value."""
    fx = yf.Ticker(ticker)
    daily = fx.history(period=period, interval='1d', timeout=20)
    closes = pd.Series(dtype=float)
    if not daily.empty:
        closes = pd.Series(daily['Close'].to_numpy(float), index=local_days(daily.index)).dropna()
        closes = closes[~closes.index.duplicated(keep='last')].sort_index()
    if len(closes):
        closes = pd.Series(np.append(closes.to_numpy()[1:], closes.iloc[-1]), index=closes.index)
    try:
        hourly = fx.history(period='5d', interval='1h', timeout=20)
    except Exception as error:   # the daily values are still usable
        log_print(f"Yahoo {ticker}: hourly rates not available ({error})", level_of(error))
        hourly = pd.DataFrame()
    if not hourly.empty and 'Close' in hourly:
        last = pd.Series(hourly['Close'].to_numpy(float), index=local_days(hourly.index)).dropna()
        last = last.groupby(level=0).last()
        closes = last[last.index.day_of_week < 5].combine_first(closes)   # Sunday evening: no stock day
    return closes.sort_index()


def _fx_rates(currency, period):
    """Daily exchange rates currency -> EUR at the end of each day as DataFrame (Date, Rate), kept for one hour."""
    cached = _fx_cache.get((currency, period))
    if cached and time.time() - cached[0] < 3600:
        return cached[1]
    closes = fx_day_closes(f"{currency}EUR=X", period)
    if closes.empty:
        raise ValueError(f"No exchange rate available for {currency}/EUR.")
    rates = pd.DataFrame({'Date': closes.index, 'Rate': closes.to_numpy()})
    _fx_cache[(currency, period)] = (time.time(), rates)
    return rates


CURRENCY_SIGNS = {'USD': '$', 'GBP': '£', 'JPY': '¥', 'CAD': 'C$', 'HKD': 'HK$'}


def native_text(df, eur_value):
    """'318.40 $' for a EUR value of a stock that is traded in another currency (latest exchange rate of the
    data); '' for EUR, crypto or when the currency is not known."""
    currency = df.attrs.get('currency', 'EUR')
    if currency == 'EUR' or 'PriceNative' not in df or not df['PriceNative'].iloc[-1]:
        return ''
    rate = df['Price'].iloc[-1] / df['PriceNative'].iloc[-1]   # EUR per unit of the currency
    if not rate or not np.isfinite(rate):
        return ''
    value = eur_value / rate
    sign = CURRENCY_SIGNS.get(currency, currency)
    return f"{value:,.2f} {sign}" if value < 10000 else f"{value:,.0f} {sign}"


def stock_prices_in_eur(stock, df, period):
    """Yahoo often returns USD/GBP. Our buys and charts are in EUR."""
    currency = stock.get_history_metadata().get('currency')
    if not currency:
        raise ValueError("The price currency could not be determined.")
    prices = df['Close'].astype(float)
    if currency == 'EUR':
        return prices
    # London partly quotes in pence instead of pounds.
    if currency in ('GBp', 'GBX'):
        currency = 'GBP'
        prices = prices / 100
    if len(currency) != 3 or not currency.isalpha():
        raise ValueError(f"Unsupported price currency: {currency}")
    rates = _fx_rates(currency.upper(), period)
    # Exchange rate at the end of the same calendar day (local day of the exchange), otherwise the latest one before.
    days = pd.DataFrame({'Date': local_days(df.index), 'Row': range(len(df))}).sort_values('Date', kind='stable')
    rates = rates.assign(Date=pd.DatetimeIndex(rates['Date']).as_unit('ns'))   # same unit as the days (local_days)
    joined = pd.merge_asof(days, rates, on='Date', direction='backward', tolerance=pd.Timedelta(days=7))
    # first day of the period without an earlier rate (e.g. a holiday of the currency market):
    # the nearest rate, at most 7 days away
    nearest = pd.merge_asof(days, rates, on='Date', direction='nearest', tolerance=pd.Timedelta(days=7))
    joined['Rate'] = joined['Rate'].fillna(nearest['Rate'])
    if joined['Rate'].isna().any() or (joined['Rate'] <= 0).any():
        raise ValueError(f"Incomplete exchange rates for {currency}/EUR.")
    rate = joined.sort_values('Row')['Rate'].to_numpy()   # back in the order of the price rows
    return prices * rate


def coingecko_days(dates):
    """CoinGecko daily values are taken at 00:00 UTC: the value of 05/12 00:00 is the close of 04/12 (and its
    24-hour volume is that of 04/12). Daily data: such midnight values get the date of the day they close;
    the live value at the end (not at midnight) keeps its time. Hourly data stays as it is."""
    dates = pd.Series(dates)
    if len(dates) < 3 or dates.diff().median() < pd.Timedelta(hours=20):
        return dates
    midnight = dates == dates.dt.normalize()
    return dates.where(~midnight, dates - pd.Timedelta(days=1))


def get_crypto(symbol, params_historical):
    url_historical = f'https://api.coingecko.com/api/v3/coins/{symbol}/market_chart'
    # Optional free CoinGecko demo key (config.ini [coingecko] api_key): the limit then applies per key
    # (30 requests/minute) instead of per internet connection. Without a key: free public access.
    headers = {'x-cg-demo-api-key': coingecko_api_key} if coingecko_api_key else {}
    wait_times = [30, 60, 120, 300, 600]
    data = None
    network_only = True   # every try failed for lack of a connection (see no_data)

    for i in range(5):
        try:
            time.sleep(random.uniform(0.5, 2))
            response = requests.get(url_historical, params=params_historical, headers=headers, timeout=30)

            # Invalid key: retrying does not help
            if response.status_code in (401, 403) and coingecko_api_key:
                raise PermissionError("CoinGecko rejected the API key in config.ini ([coingecko] api_key).")
            # Determine wait time based on status or error type
            if response.status_code == 429:
                wait_time = int(response.headers.get('Retry-After', wait_times[i]))
            elif response.status_code != 200:
                wait_time = wait_times[i]
            else:
                data = response.json()
                if 'prices' in data and data['prices']:
                    break
                wait_time = wait_times[i]
            
            reason = 'too many requests' if response.status_code == 429 else f'HTTP {response.status_code}'
            level = 'NETWORK' if response.status_code in (502, 503, 504) else 'WARN'   # a gateway that does not answer
            network_only = network_only and level == 'NETWORK'
            log_print(f"CoinGecko {symbol}: {reason} (attempt {i+1}/5)"
                      + (f", waiting {wait_time} s" if i < 4 else ""), level)
            if i < 4:
                time.sleep(wait_time)
                
        except PermissionError:
            raise   # wrong key: report immediately instead of waiting through all retries
        except Exception as e:
            wait_time = wait_times[min(i, len(wait_times)-1)]
            level = level_of(e)
            network_only = network_only and level == 'NETWORK'
            log_print(f"CoinGecko {symbol}: {str(e).strip()[:150]} (attempt {i+1}/5)"
                      + (f", waiting {wait_time} s" if i < 4 else ""), level)
            if i < 4:
                time.sleep(wait_time)
    
    failed = not data or 'prices' not in data or not data['prices']
    _remember_unreachable(symbol, failed and network_only)
    if failed:
        log_print(f"CoinGecko {symbol}: no data after 5 attempts", 'NETWORK' if network_only else 'ERROR')
        return None
    
    # Match prices and volumes by timestamp (do not zip blindly).
    prices = pd.DataFrame(data['prices'], columns=['Timestamp', 'Price'])
    volumes = pd.DataFrame(data.get('total_volumes', []), columns=['Timestamp', 'Volume'])
    df = prices.merge(volumes, on='Timestamp', how='left')
    df['Date'] = coingecko_days(pd.to_datetime(df.pop('Timestamp'), unit='ms', utc=True).dt.tz_localize(None))
    # a missing volume stays unknown (NaN); order, doubled time stamps, rows from the future, volume gaps and the
    # age of the last price: data_quality (cut_to_window() cuts the history later)
    df = df[['Date', 'Price', 'Volume']].reset_index(drop=True)
    daily = len(df) >= 3 and df['Date'].sort_values().diff().median() >= pd.Timedelta(hours=20)
    df, report = dq.check_prices(df, 'crypto', 'days' if daily else 'hours')
    if df.empty:
        return None
    df.attrs['quality'] = report
    # Daily data: the last value is the current price (with its time, not midnight), not the close of a UTC day
    last = pd.Timestamp(df['Date'].iloc[-1])
    df.attrs['provisional'] = bool(daily and last != last.normalize())
    df.attrs['as_of'] = last.tz_localize('UTC') if df.attrs['provisional'] else None
    if daily:
        price_log.observe('crypto', symbol, df, 'Price', df.attrs['provisional'])
    return df


_coin_tickers = {}    # CoinGecko id -> ticker (solana -> SOL), '' when CoinGecko has none (for the run)
binance_pairs_ini = {}   # CoinGecko id -> Binance pair from assets.ini (third field), set by main
_binance_pairs = {}   # CoinGecko id -> Binance pair, or None when Binance has none (for the run)


def crypto_tickers(coins):
    """Tickers of CoinGecko ids (solana -> SOL) for the Binance pairs: one request for all that are not known yet
    (one request per chart hit CoinGecko's limit, 12/12/2026); on "too many requests" once more after 15 s.
    Raises when CoinGecko does not answer: nothing is kept, the next chart asks again."""
    missing = [coin for coin in dict.fromkeys(coins) if coin not in _coin_tickers]
    headers = {'x-cg-demo-api-key': coingecko_api_key} if coingecko_api_key else {}
    for start in range(0, len(missing), 250):   # 250 per page at most
        part = missing[start:start + 250]
        for attempt in range(2):
            response = requests.get('https://api.coingecko.com/api/v3/coins/markets', headers=headers, timeout=20,
                                    params={'vs_currency': 'eur', 'ids': ','.join(part), 'per_page': 250})
            if response.status_code != 429 or attempt:
                break
            time.sleep(15)
        response.raise_for_status()
        found = {row.get('id'): str(row.get('symbol') or '').upper() for row in response.json() or []}
        _coin_tickers.update({coin: found.get(coin, '') for coin in part})
    return {coin: _coin_tickers[coin] for coin in coins}


def find_binance_pairs(coins):
    """Binance pairs of CoinGecko ids, for assets.ini (classes.fill_binance_pairs): the tickers in one CoinGecko
    request, then Binance. Returns {coin: pair} of the found ones; problems are logged, never raised."""
    try:
        crypto_tickers(coins)
    except Exception as error:
        log_print(f"CoinGecko: tickers for the Binance pairs not loaded, asked again at the next start or chart "
                  f"({str(error).strip()[:120]})", 'WARN')
        return {}
    found = {}
    for coin in coins:
        try:
            pair = _binance_pair(coin)
        except Exception as error:
            log_print(f"Binance {coin}: pair not found, asked again at the next start or chart "
                      f"({str(error).strip()[:120]})", 'WARN')
            continue
        if pair:
            found[coin] = pair
    return found


def _binance_pair(coin):
    """Binance pair of a CoinGecko id: the one in assets.ini, else the coin's ticker in euro, else in USDT."""
    if binance_pairs_ini.get(coin):
        return binance_pairs_ini[coin]
    if coin not in _binance_pairs:
        ticker = crypto_tickers([coin])[coin]
        pair = None
        for candidate in ((f'{ticker}EUR', f'{ticker}USDT') if ticker else ()):
            check = requests.get('https://api.binance.com/api/v3/exchangeInfo', params={'symbol': candidate},
                                 timeout=20)
            if check.status_code == 400:   # no such pair
                continue
            check.raise_for_status()
            pair = candidate
            break
        _binance_pairs[coin] = pair
    return _binance_pairs[coin]


def crypto_day_range(df, coin):
    """Daily high and low of a coin from Binance's public day candles (free, no key), only for the volume profile
    of the chart: CoinGecko's free API has one price per day (its candles over 100 days are 4 days wide and
    without volume). Adds ProfileHigh/ProfileLow in euro: the day's high and low times CoinGecko's price / Binance's
    close of the same UTC day, so that the range fits the drawn price; days without a candle stay empty.
    Without a pair, without an answer or when Binance quotes another coin (price more than 10 % off) df stays as it
    is and the profile uses the previous price to the price. Not for hourly data."""
    try:
        pair = _binance_pair(coin)
        if pair is None:
            return df
        response = requests.get('https://api.binance.com/api/v3/klines', timeout=20,
                                params={'symbol': pair, 'interval': '1d', 'limit': min(len(df) + 2, 1000)})
        response.raise_for_status()
        candles = pd.DataFrame([row[:5] for row in response.json()],
                               columns=['Open time', 'Open', 'High', 'Low', 'Close'])
    except Exception as error:
        log_print(f"Binance {coin}: no daily high/low for the volume profile ({str(error).strip()[:120]})",
                  level_of(error))
        return df
    if candles.empty:
        return df
    days = pd.to_datetime(candles['Open time'], unit='ms').dt.normalize()
    candles = candles[['High', 'Low', 'Close']].astype(float).set_axis(days)
    candles = candles[~candles.index.duplicated(keep='last')]
    matched = candles.reindex(pd.to_datetime(df['Date']).dt.normalize().to_numpy())
    factor = df['Price'].to_numpy(float) / matched['Close'].to_numpy()
    known = np.isfinite(factor)
    if not known.any():
        return df
    middle = np.median(factor[known])
    if 0.6 < middle < 1.4:
        price_log.observe_factor(coin, df['Date'], factor)
    if not 0.6 < middle < 1.4 or (np.abs(factor[known] / middle - 1) > 0.1).any():
        log_print(f"Binance {pair}: the price does not fit CoinGecko's {coin}, the volume profile uses the closing "
                  f"prices", 'WARN')
        return df
    df = df.copy()
    df['ProfileHigh'] = matched['High'].to_numpy() * factor
    df['ProfileLow'] = matched['Low'].to_numpy() * factor
    return df


def binance_check(first=None):
    """/status: Binance's free API answers and knows every pair of assets.ini. One request for Binance's whole
    price list (about 160 KB): a request for several pairs fails as a whole when one of them is wrong.
    Returns (pair, price) of the coin `first` (else of the first pair), None without a pair in assets.ini.
    LookupError with the pairs Binance does not know, an HTTP error when Binance does not answer."""
    pairs = list(dict.fromkeys(binance_pairs_ini.values()))
    if not pairs:
        return None
    response = requests.get('https://api.binance.com/api/v3/ticker/price', timeout=20)
    response.raise_for_status()
    prices = {row.get('symbol'): row.get('price') for row in response.json() or []}
    unknown = [pair for pair in pairs if pair not in prices]
    if unknown:
        raise LookupError(f"pair unknown: {', '.join(unknown)}")
    pair = binance_pairs_ini.get(first) or pairs[0]
    return pair, float(prices[pair])


def calc_indicator_fuctions(df):
    if df is None or df.empty or len(df) < MIN_PRICES:
        raise ValueError(f"At least {MIN_PRICES} price values are required.")
    if 'Price' not in df or not np.isfinite(df['Price'].astype(float)).all():
        raise ValueError("Missing or invalid values in Price.")
    # a missing volume is unknown (NaN): its indicators are NaN for those days, the score rates them neutral
    if 'Volume' not in df or np.isinf(df['Volume'].astype(float)).any():
        raise ValueError("Missing or invalid values in Volume.")
    if (df['Price'] <= 0).any() or (df['Volume'] < 0).any():
        raise ValueError("Prices must be positive and volumes at least zero.")
   
    # Calculate Fast EMA and Slow EMA
    df['Fast EMA'] = df['Price'].ewm(span=12, adjust=False).mean()
    df['Slow EMA'] = df['Price'].ewm(span=26, adjust=False).mean()
    df['Signal'] = 0.0
    df['Signal'] = np.where(df['Fast EMA'] > df['Slow EMA'], 1.0, 0.0)
    df['Position'] = df['Signal'].diff()

    # Min and max are calculated later in cut_to_window() on the 100 values.

    # Calculate RSI14
    df['RSI14'] = calculate_rsi(df, window=14)

    # Calculate SMA20
    df['SMA7'] = calculate_ma(df, 'Price', window=7)
    # Calculate VMA20
    df['VMA7'] = calculate_ma(df, 'Volume', window=7)

    # Calculate rolling 5-day slope percentage
    df['ROC5'] = ROC5(df, 'Price', window=5)

    # Calculate rolling 5-day slope percentage of the volume, relative to the mean volume of the five values (ROC5)
    df['VROC5'] = ROC5(df, 'Volume', window=5, basis='mean')

    # Calculate bollinger bands
    df['BB_Mid'], df['BB_Upper'], df['BB_Lower'] = bollinger_bands(df, 'Price', window=20)

    # SMA200 as trend filter for the buy alarms (needs the long history, empty with less than 200 values)
    df['SMA200'] = df['Price'].rolling(200).mean()

    # too many of the last 20 values without volume (data_quality): the volume signals are off, the score rates
    # them neutral (score_signals) and the price signals run on
    if not dq.volume_usable(df['Volume']):
        df[list(dq.VOLUME_COLUMNS)] = np.nan

    return df

def cut_to_window(df, window=100):
    # Indicators were calculated on the long history (no warm-up gap at the left edge).
    # Only the last 100 values are evaluated and plotted.
    df = df.tail(window).reset_index(drop=True).copy()

    # Calculate min and max (after cutting: stays the 100-day/-hour minimum/maximum)
    df['High'] = df['Fast EMA'].max()
    df['Low'] = df['Fast EMA'].min()
    df['HighP'] = np.where(df['Fast EMA'] == df['High'], 1, 0)
    df['LowP'] = np.where(df['Fast EMA'] == df['Low'], 1, 0)

    return df


# Values of the long history the analysis uses (support/resistance, chart patterns, AI prompt) and
# the values loaded before it only for the indicators: the 200-day average needs 200 values before each of the
# 100 shown days (until 13/12/2026 only 250 days were loaded: figure 1 compared the last 50 days, not 100)
LONG_HISTORY = {'100d': 250, '100h': 450}
WARMUP = {'100d': 50, '100h': 0}


def indicators_long(df, data_type='100d'):
    """Indicators on all loaded values (300 days / 450 hours), then the long history the analysis uses
    (250 days / 450 hours, as before): only the indicators see the 50 extra days."""
    return calc_indicator_fuctions(df).tail(LONG_HISTORY[data_type]).reset_index(drop=True)


def has_daily_range(df):
    """True when every value has a daily high and low (stocks; crypto has closing prices only)."""
    return all(column in df and np.isfinite(df[column].to_numpy(float)).all() for column in ('PriceHigh', 'PriceLow'))


def support_resistance(df, order=5):
    """Nearest resistance above and nearest support below the current price.
    Stocks: pivots from daily high/low (wicks, as drawn on TradingView); crypto: closing prices
    (CoinGecko has no high/low). df is the long history (250 days / 450 hours), not the 100-value window."""
    p = df['Price'].to_numpy(float)
    if len(p) < 2 * order + 2:
        return None, None
    has_wicks = has_daily_range(df)
    highs = df['PriceHigh'].to_numpy(float) if has_wicks else p
    lows = df['PriceLow'].to_numpy(float) if has_wicks else p

    # Pivot points: highest high / lowest low within ±order values (all windows at once: the situation asks for the zones
    # of many days)
    windows = np.lib.stride_tricks.sliding_window_view
    middle_high, middle_low = highs[order:len(p) - order], lows[order:len(p) - order]
    pivots = [*middle_high[middle_high == windows(highs, 2 * order + 1).max(axis=1)],
              *middle_low[middle_low == windows(lows, 2 * order + 1).min(axis=1)]]

    # Zone width from the typical move per value (hours narrower than days)
    width = max(2 * float(np.median(np.abs(np.diff(p) / p[:-1]))), 0.004)

    # Merge nearby pivot points into zones; a zone grows to at most 2 widths
    zones = []
    for pivot in sorted(pivots):
        if zones and pivot <= zones[-1]['low'] * (1 + 2 * width):
            zones[-1]['high'] = pivot
            zones[-1]['touches'] += 1
        else:
            zones.append({'low': pivot, 'high': pivot, 'touches': 1})
    for zone in zones:
        zone['low'], zone['high'] = zone['low'] * (1 - width / 2), zone['high'] * (1 + width / 2)
        zone['center'] = (zone['low'] + zone['high']) / 2

    # The core of a zone for the chart's band: its centre ± half a typical daily range (crypto without high/low:
    # half the zone width), within the zone - nearby pivots can make a zone wide (Oracle's R1 118-134 EUR, 20/12/2026)
    day_range = float(np.median((highs - lows) / p)) if has_wicks else width
    for zone in zones:
        half = 0.5 * (day_range if day_range > 0 else width) * zone['center']
        zone['core_low'] = max(zone['low'], zone['center'] - half)
        zone['core_high'] = min(zone['high'], zone['center'] + half)

    # Nearest zone above/below the price; its strength (touches) is shown in the legend. The next one beyond
    # ('next': R2/S2) only for the chart's thin line.
    price = p[-1]
    above = sorted([zone for zone in zones if zone['low'] > price], key=lambda zone: zone['low'])
    below = sorted([zone for zone in zones if zone['high'] < price], key=lambda zone: -zone['high'])
    resistance = dict(above[0], next=above[1] if len(above) > 1 else None) if above else None
    support = dict(below[0], next=below[1] if len(below) > 1 else None) if below else None

    # Fallback: high/low of the loaded period (touches = 0)
    if resistance is None and highs.max() > price:
        resistance = {'low': highs.max(), 'high': highs.max(), 'center': highs.max(), 'touches': 0}
    if support is None and lows.min() < price:
        support = {'low': lows.min(), 'high': lows.min(), 'center': lows.min(), 'touches': 0}

    return resistance, support

def formation_signals(df, order=5, recent=30):
    """Signs of bottom and top formation (for the /ai prompt).
    df is the long history with indicators. Closing price, RSI and volume only."""
    p = df['Price'].to_numpy(float)
    rsi = df['RSI14'].to_numpy(float)
    v = np.nan_to_num(df['Volume'].to_numpy(float))   # an unknown volume (NaN) is no high volume
    ema = df['Fast EMA'].to_numpy(float)
    n = len(p)
    # Pivot points; the latest ones need only 2 values after them so that fresh lows/highs count
    lows = [i for i in range(order, n - 2) if p[i] == p[i - order:i + order + 1].min()]
    highs = [i for i in range(order, n - 2) if p[i] == p[i - order:i + order + 1].max()]
    tolerance = max(2 * float(np.median(np.abs(np.diff(p) / p[:-1]))), 0.01)   # "same level"
    volume_median = float(np.median(v[-100:])) or 1.0

    def check(points, bottom):
        result = {}
        last_two = points[-2:] if len(points) >= 2 and points[-1] >= n - recent else []
        if last_two:
            a, b = last_two
            between = p[a:b + 1]
            result['folge'] = p[b] > p[a] if bottom else p[b] < p[a]            # higher lows / lower highs
            result['divergenz'] = bool(p[b] < p[a] and rsi[b] > rsi[a]) if bottom else bool(p[b] > p[a] and rsi[b] < rsi[a])
            same_level = abs(p[b] / p[a] - 1) <= tolerance
            gap = between.max() > max(p[a], p[b]) * (1 + 2 * tolerance) if bottom else between.min() < min(p[a], p[b]) * (1 - 2 * tolerance)
            result['doppel'] = bool(same_level and gap)                         # double bottom / double top
        else:
            result['folge'] = result['divergenz'] = result['doppel'] = None     # no recent low/high
        # Volume climax at the extreme of the last 20 values (capitulation / buying frenzy)
        k = n - 20 + int(np.argmax(v[-20:]))
        extreme = n - 20 + int(np.argmin(p[-20:]) if bottom else np.argmax(p[-20:]))
        direction = p[k] < p[k - 1] if bottom else p[k] > p[k - 1]
        result['volumen'] = bool(direction and v[k] >= 1.5 * volume_median and abs(k - extreme) <= 3)
        # Confirmation: price back above (bottom) or below (top) the EMA12
        result['bestaetigung'] = bool(p[-1] > ema[-1]) if bottom else bool(p[-1] < ema[-1])
        return result

    return check(lows, True), check(highs, False)


def formation_facts(df, order=5, recent=30):
    """Measured facts behind the bottom/top signs, without a verdict (for the /ai prompt: the AI judges).
    Returns (bottom text, top text): the last two swing lows/highs of the last `recent` values with date, price
    and RSI, the day with the highest volume of the last 20 values and its distance to the 20-day low/high."""
    p = df['Price'].to_numpy(float)
    rsi = df['RSI14'].to_numpy(float)
    v = df['Volume'].to_numpy(float)
    n = len(p)
    dates = pd.to_datetime(df['Date']).to_numpy() if 'Date' in df else None
    volume_median = float(np.nanmedian(v[-100:])) if n else 0.0

    def day(i):
        return f" on {pd.Timestamp(dates[i]):%d/%m/%Y}" if dates is not None else f" {n - 1 - i} days ago"

    low20 = n - 20 + int(np.argmin(p[-20:]))
    high20 = n - 20 + int(np.argmax(p[-20:]))

    def text(bottom):
        # same pivots as formation_signals: lowest/highest value within `order` values on each side
        pick = min if bottom else max
        points = [i for i in range(order, n - 2) if p[i] == pick(p[i - order:i + order + 1])]
        points = [i for i in points if i >= n - recent][-2:]
        word = 'low' if bottom else 'high'

        def point(i):
            # a fresh point counts with 2 values after it; it is only confirmed with `order` values after it
            after = n - 1 - i
            status = '' if after >= order else f", provisional: only {after} values after it"
            return f"{format_euro(p[i])}{day(i)} (RSI {rsi[i]:.0f}{status})"
        if points:
            parts = [f"swing {word}s of the last {recent} days ({word}est value within {order} days on each side; "
                     f"provisional while fewer than {order} values follow): " + ', '.join(point(i) for i in points)]
        else:
            parts = [f"no swing {word} in the last {recent} days"]
        extreme = low20 if bottom else high20
        parts.append(f"20-day {word} {format_euro(p[extreme])}{day(extreme)}")
        return '; '.join(parts)

    # the volume peak once (bottom line), with its distance to both extremes
    k = n - 20 + int(np.nanargmax(v[-20:])) if np.isfinite(v[-20:]).any() else None
    if k is not None and volume_median > 0:
        volume = (f"highest volume of the last 20 days {v[k] / volume_median:.1f}x the 100-day median{day(k)} "
                  f"(price {(p[k] / p[k - 1] - 1) * 100:+.1f} % that day; {k - low20:+d} days from the 20-day low, "
                  f"{k - high20:+d} from the 20-day high)")
    else:
        volume = 'no volume data'
    return text(True) + '; ' + volume, text(False) + '; volume peak: see bottom formation'

def confirmed_low(df, order=5, recent=30):
    """The latest confirmed swing low of the closes: (price, date) - the lowest close within `order` days on each side, at most
    `recent` days old, no lower close since. None without one. The same rule as "swing lows" of formation_facts."""
    p = df['Price'].to_numpy(float)
    n = len(p)
    for i in range(n - 1 - order, max(order, n - recent) - 1, -1):
        if p[i] == p[i - order:i + order + 1].min() and p[i:].min() == p[i]:
            return float(p[i]), pd.Timestamp(df['Date'].iloc[i])
    return None


def recent_breakout(df, days=5, old_high=False):
    """A daily close above the resistance zone of the evening before within the last `days` days, today still above it:
    (top of the zone, date of the first such close); None without one. old_high: only a zone with an earlier high in it (the highest of 5 days before and
    after). A zone can also come from old lows alone: that is a resistance, but no earlier high."""
    p = df['Price'].to_numpy(float)
    highs = df['PriceHigh'].to_numpy(float) if has_daily_range(df) else p

    def has_peak(zone, end):
        return any(zone['low'] <= highs[k] <= zone['high'] and highs[k] == highs[k - 5:k + 6].max() for k in range(5, end - 5))

    for i in range(max(len(p) - days, 13), len(p)):
        zone = support_resistance(df.iloc[:i])[0]
        if zone and p[i - 1] <= zone['high'] < p[i] and p[-1] > zone['high'] and (not old_high or has_peak(zone, i)):
            return float(zone['high']), pd.Timestamp(df['Date'].iloc[i])
    return None


def atr14(df):
    """Average true range of the last 14 days -> (value in EUR or None, True if from daily high/low).
    Stocks from daily high and low, crypto from closing prices only (then it is the average daily move)."""
    p = df['Price'].to_numpy(float)
    if len(p) < 15:
        return None, False
    has_wicks = bool('PriceHigh' in df and 'PriceLow' in df
                     and df[['PriceHigh', 'PriceLow']].tail(15).notna().all().all())
    hi = df['PriceHigh'].to_numpy(float) if has_wicks else p
    lo = df['PriceLow'].to_numpy(float) if has_wicks else p
    true_range = np.maximum(hi[1:] - lo[1:], np.maximum(np.abs(hi[1:] - p[:-1]), np.abs(lo[1:] - p[:-1])))
    value = float(np.mean(true_range[-14:]))
    return (value if np.isfinite(value) else None), has_wicks


# Chart patterns (stricter rules of 12/12/2026, docs/dev/backtesting.md "Stricter chart patterns"): the 3 % and
# the month between two peaks are StockCharts ChartSchool's, the ATR multiples were set without looking at returns.
PATTERN_SWING_ATR = 2.0     # a high (low) counts once the close moved back this many average daily ranges
PATTERN_LEVEL = 0.03        # "same level": peaks (troughs) within 3 %, shoulders within 1.5 times that
PATTERN_LEVEL_HEIGHT = 0.3  # ... and within 0.3 times the pattern height (ChartSchool: 3 % next to a fall of at
                            # least 10 %; without it a 3 % gap can be as big as an hourly pattern, 14/12/2026)
PATTERN_HEIGHT_ATR = 3.0    # peak to neckline at least 3 average daily ranges
PATTERN_APART = 20          # the two peaks of a double (first and last of a triple) at least 20 values apart
PATTERN_PRIOR = 60          # prior trend: a close beyond the neckline on the other side within 60 values before
PATTERN_BREAK_WITHIN = 20   # breakout within 20 values after the last point, otherwise the pattern expires


def swing_points(p, atr):
    """Alternating turning points [index, 'H'/'L', price] of the closing prices p. A high (low) counts only once
    the close has fallen (risen) PATTERN_SWING_ATR average daily ranges (atr of that day) from it, so small swings
    and one-day spikes make no pattern. The last turning point counts as soon as that move back is reached."""
    n = len(p)
    usable = atr[np.isfinite(atr)]
    fallback = float(np.median(usable)) if len(usable) else float(np.median(np.abs(np.diff(p)))) if n > 1 else 0.0

    def needed(i):
        return PATTERN_SWING_ATR * (atr[i] if np.isfinite(atr[i]) else fallback)

    points, direction, high, low = [], 0, 0, 0   # direction 1: rising (following a high), -1: falling
    for i in range(1, n):
        if direction == 0:
            high = i if p[i] > p[high] else high
            low = i if p[i] < p[low] else low
            fell, rose = p[high] - p[i] >= needed(high), p[i] - p[low] >= needed(low)
            if fell and (not rose or high < low):
                points.append([high, 'H', p[high]])
                direction, low = -1, i
            elif rose:
                points.append([low, 'L', p[low]])
                direction, high = 1, i
        elif direction == 1:
            if p[i] > p[high]:
                high = i
            elif p[high] - p[i] >= needed(high):
                points.append([high, 'H', p[high]])
                direction, low = -1, i
        else:
            if p[i] < p[low]:
                low = i
            elif p[i] - p[low] >= needed(low):
                points.append([low, 'L', p[low]])
                direction, high = 1, i
    return points

def pattern_charts(asset_type, daily):
    """Chart patterns are searched only in daily stock charts (14/12/2026): in the blind checks the hourly and the
    crypto patterns were mostly unclear (crypto 10 of 16 wrong, hourly stocks 7 of 8 borderline), the daily stock
    patterns not (none wrong of 16). Hourly patterns are also far smaller than the patterns of the books (Edwards &
    Magee: tops about a month or more apart), and crypto's average range from closing prices is about half the one
    from high/low, so crypto patterns could be half as small."""
    return daily and asset_type != 'crypto'


PATTERN_CAVEAT = "In CaSa's backtests chart patterns gave no reliable advantage."   # for the Guide; a message leaves it out


def chart_pattern(df, recent=60, statuses=('forming', 'breakout')):
    """Classic chart patterns like TradingView "Auto Chart Patterns": Double/Triple Top/Bottom and (Inverse) Head
    and Shoulders, from closing prices (no one-day wicks). df is the long history (250 values live). Returns the
    youngest pattern that is forming (all rules met, the price near its neckline) or broke out in the last 10
    values, or None. Positions are stored as "values ago" so that the chart can use the 100-value window.
    The rules (12/12/2026) make patterns rarer and clearer: a blind check found many unclear ones before.
    CaSa calls it for daily stock charts only (pattern_charts). statuses: ('forming', 'waiting') also gives a pattern
    whose price is still far from the neckline (the early stage of the situation)."""
    p = df['Price'].to_numpy(float)
    n = len(p)
    if n < 30:
        return None
    # Average true range (14 values): stocks from daily high/low, crypto from closing prices only
    has_wicks = 'PriceHigh' in df and 'PriceLow' in df and df[['PriceHigh', 'PriceLow']].notna().all().all()
    hi = df['PriceHigh'].to_numpy(float) if has_wicks else p
    lo = df['PriceLow'].to_numpy(float) if has_wicks else p
    true_range = np.maximum(hi[1:] - lo[1:], np.maximum(np.abs(hi[1:] - p[:-1]), np.abs(lo[1:] - p[:-1])))
    atr = pd.Series(np.r_[np.nan, true_range]).rolling(14).mean().to_numpy()
    usable = atr[np.isfinite(atr)]
    fallback = float(np.median(usable)) if len(usable) else 0.0
    day_range = lambda i: atr[i] if np.isfinite(atr[i]) else fallback   # a normal day's move at value i
    pts = swing_points(p, atr)
    def same(a, b, height, limit=PATTERN_LEVEL):
        """The same level: within limit (3 %) and within the same share of the pattern height (0.3 for 3 %)."""
        return abs(b / a - 1) <= limit and abs(b - a) <= limit / PATTERN_LEVEL * PATTERN_LEVEL_HEIGHT * height
    found = []

    def neck_at(neck, i):   # neckline through two points, value at index i
        (ia, va), (ib, vb) = neck
        return va + (vb - va) * (i - ia) / (ib - ia) if ib != ia else va

    def came_from(top, first, level):
        """Prior trend: within PATTERN_PRIOR values before the first point a close on the other side of the
        neckline (below it before a top, above it before a bottom)."""
        before = p[max(0, first - PATTERN_PRIOR):first]
        return len(before) > 0 and (before.min() < level if top else before.max() > level)

    def status(top, neck, extreme, last_point):
        """Breakout = the first close at least half an average daily range (0.5 ATR) beyond the neckline, within
        PATTERN_BREAK_WITHIN values after the last pattern point. Invalid at the first close beyond the peak (top) /
        bottom of the pattern; expired without a breakout in time; old if the breakout is more than 10 values ago
        (no fresh signal any more). Without a breakout yet: forming only when the last close is within one average
        daily range of the neckline, otherwise waiting (not reported)."""
        for i in range(last_point + 1, min(n, last_point + PATTERN_BREAK_WITHIN + 1)):
            if (top and p[i] > extreme) or (not top and p[i] < extreme):
                return 'invalid', None
            margin = (neck_at(neck, i) - p[i]) if top else (p[i] - neck_at(neck, i))
            if margin >= 0.5 * day_range(i):
                return ('breakout', i) if i >= n - 10 else ('old', i)
        if n - 1 - last_point >= PATTERN_BREAK_WITHIN:
            return 'expired', None
        distance = (p[-1] - neck_at(neck, n - 1)) if top else (neck_at(neck, n - 1) - p[-1])
        return ('forming', None) if distance <= day_range(n - 1) else ('waiting', None)

    def add(name, top, points, labels, neck, extreme, rank):
        st, at = status(top, neck, extreme, points[-1][0])
        height = abs(extreme - neck_at(neck, points[len(points) // 2][0]))
        found.append({'name': name, 'top': top, 'points': points, 'labels': labels, 'neck': neck,
                      'height': height, 'stop': extreme, 'status': st, 'at': at, 'rank': rank})

    for k in range(len(pts)):
        seq = pts[k:]
        top = seq[0][1] == 'H'
        if len(seq) >= 5 and seq[4][0] >= n - recent:
            # Head and Shoulders: shoulder, x, head, x, shoulder; the head clearly beyond both shoulders
            s1, t1, head, t2, s2 = seq[:5]
            room = day_range(s2[0])
            neck = ((t1[0], t1[2]), (t2[0], t2[2]))
            shoulder = max(s1[2], s2[2]) if top else min(s1[2], s2[2])
            beyond = (head[2] > shoulder * (1 + PATTERN_LEVEL) and head[2] - shoulder >= room if top else
                      head[2] < shoulder * (1 - PATTERN_LEVEL) and shoulder - head[2] >= room)
            height = abs(head[2] - neck_at(neck, head[0]))
            if (beyond and same(s1[2], s2[2], height, 1.5 * PATTERN_LEVEL) and height >= PATTERN_HEIGHT_ATR * room
                    and abs(t2[2] - t1[2]) <= 0.5 * height and came_from(top, s1[0], neck_at(neck, s1[0]))):
                add('Head and Shoulders' if top else 'Inverse Head and Shoulders', top, [s1, t1, head, t2, s2],
                    ['LS', '', 'H', '', 'RS'], neck, head[2], 3)
            # Triple: three equal peaks AND two troughs at the same level between them (a deeper second dip
            # makes point 3 a bounce after a double top, 14/12/2026); the neckline is the lowest trough (highest
            # for a bottom), drawn from it (ChartSchool)
            a, t1, b, t2, c = seq[:5]
            low = (t1 if t1[2] <= t2[2] else t2) if top else (t1 if t1[2] >= t2[2] else t2)
            level = low[2]
            extreme = max(a[2], b[2], c[2]) if top else min(a[2], b[2], c[2])
            height = abs(extreme - level)
            if (same(a[2], b[2], height) and same(a[2], c[2], height) and same(b[2], c[2], height)
                    and same(t1[2], t2[2], height) and c[0] - a[0] >= PATTERN_APART
                    and height >= PATTERN_HEIGHT_ATR * day_range(c[0]) and came_from(top, a[0], level)):
                add('Triple Top' if top else 'Triple Bottom', top, [a, t1, b, t2, c], ['1', '', '2', '', '3'],
                    ((low[0], level), (c[0], level)), extreme, 2)
        if len(seq) >= 3 and seq[2][0] >= n - recent:
            # Double: peak, x, peak; at least PATTERN_APART values between the peaks
            a, t, b = seq[:3]
            extreme = max(a[2], b[2]) if top else min(a[2], b[2])
            if (same(a[2], b[2], abs(extreme - t[2])) and b[0] - a[0] >= PATTERN_APART
                    and abs(extreme - t[2]) >= PATTERN_HEIGHT_ATR * day_range(b[0]) and came_from(top, a[0], t[2])):
                add('Double Top' if top else 'Double Bottom', top, [a, t, b], ['1', '', '2'],
                    ((t[0], t[2]), (b[0], t[2])), extreme, 1)

    found = [f for f in found if f['status'] in statuses]
    if not found:
        return None
    f = max(found, key=lambda f: (f['points'][-1][0], f['rank']))   # youngest, then most important

    # Neckline today, target = neckline ± pattern height (classic measuring rule)
    neck_now = neck_at(f['neck'], n - 1)
    target = neck_now - f['height'] if f['top'] else neck_now + f['height']
    dates = pd.to_datetime(df['Date'])
    # Plain language for users without trading experience: what the pattern means and what to watch
    meaning = {
        'Double Top': 'the price failed twice at the same high',
        'Triple Top': 'the price failed three times at the same high',
        'Head and Shoulders': 'the last rise was weaker than the one before',
        'Double Bottom': 'the price held twice at the same low',
        'Triple Bottom': 'the price held three times at the same low',
        'Inverse Head and Shoulders': 'the last drop was weaker than the one before',
    }[f['name']]
    # No price target in the text or the chart: in the backtests of 12/2026 chart patterns had no edge (also the
    # stricter ones), so the message describes the pattern and says so instead of promising a move
    # (outside review of an alarm message, docs/dev/decisions.md). 'target' stays in the result for the backtests.
    if f['status'] == 'breakout':
        sentence = (f"{f['name']} ({meaning}). On {dates.iloc[f['at']]:%d/%m} the price broke "
                    f"{'down' if f['top'] else 'up'}. It no longer counts if the price closes "
                    f"{'above' if f['top'] else 'below'} {format_euro(f['stop'])}. {PATTERN_CAVEAT}")
    else:
        # confirmed only with a close at least half an average daily range beyond the neckline (status)
        sentence = (f"Possible {f['name'].lower()} ({meaning}), not confirmed yet. It counts once a closing price is "
                    f"clearly {'below' if f['top'] else 'above'} the dashed neckline at {format_euro(neck_now)} "
                    f"(by at least half a normal day's move). {PATTERN_CAVEAT}")

    ago = lambda i: n - 1 - i
    return {'name': f['name'], 'top': f['top'], 'status': f['status'], 'sentence': sentence,
            'target': target, 'neck_now': neck_now, 'stop': float(f['stop']),
            # drawn at the closing prices the pattern uses, so that the peak meets the neckline exactly
            'points': [(ago(i), float(v)) for i, _, v in f['points']],
            'labels': f['labels'],
            'neck': [(ago(i), v) for i, v in f['neck']],
            'at': None if f['at'] is None else (ago(f['at']), float(p[f['at']]))}

def current_price(symbol, asset_type):
    """Latest price in EUR for price alerts (one small request instead of the full history)."""
    if asset_type == 'crypto':
        headers = {'x-cg-demo-api-key': coingecko_api_key} if coingecko_api_key else {}
        response = requests.get('https://api.coingecko.com/api/v3/simple/price', headers=headers, timeout=20,
                                params={'ids': symbol, 'vs_currencies': 'eur'})
        response.raise_for_status()
        price = response.json().get(symbol, {}).get('eur')
        if price is None:
            raise ValueError(f'CoinGecko has no price for {symbol}.')
        return float(price)
    info = yf.Ticker(symbol).fast_info
    price, currency = float(info['last_price']), info['currency']
    if currency in ('GBp', 'GBX'):   # London partly quotes in pence
        price, currency = price / 100, 'GBP'
    if currency != 'EUR':   # Yahoo's live FX price (fast_info) is the midnight value too: the latest hourly rate
        price *= _eur_rate(currency.upper())
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f'No valid price for {symbol}.')
    return price


# Yahoo's quoteType -> section of assets.ini
YAHOO_SECTIONS = {'EQUITY': 'stocks', 'ETF': 'etf', 'MUTUALFUND': 'etf'}


def asset_lookup(asset_type, symbol):
    """Is this a symbol CaSa gets prices for? For a new asset in assets.ini (/new_asset): the latest price in EUR
    and, for a stock, Yahoo's name and trading currency. Returns {'name', 'price', 'currency', 'section'}; the name
    of a coin is made from its CoinGecko id. section: where it belongs in assets.ini by what Yahoo says it is
    (stocks when Yahoo says nothing), '' for something CaSa does not analyse as a stock (an index, a currency, a
    coin at Yahoo). Raises when no price comes."""
    price = current_price(symbol, asset_type)
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f'No valid price for {symbol}.')
    if asset_type == 'crypto':
        return {'name': symbol.replace('-', ' ').title(), 'price': price, 'currency': 'EUR', 'section': 'crypto'}
    currency = str(yf.Ticker(symbol).fast_info['currency'] or '')
    info = yahoo_info(symbol)
    return {'name': str(info.get('shortName') or info.get('longName') or symbol), 'price': price,
            'currency': 'GBP' if currency in ('GBp', 'GBX') else currency.upper(),
            'section': YAHOO_SECTIONS.get(str(info.get('quoteType') or 'EQUITY').upper(), '')}


def coingecko_check():
    """Free test of the CoinGecko key of config.ini: /ping with the key. CoinGecko answers 401 to a key it does not
    know; the price requests ignore a wrong key (tested 12/12/2026), so they cannot test it.
    PermissionError if the key is rejected, an HTTP error if CoinGecko does not answer."""
    response = requests.get('https://api.coingecko.com/api/v3/ping', headers={'x-cg-demo-api-key': coingecko_api_key},
                            timeout=20)
    if response.status_code in (401, 403):
        raise PermissionError(f"not accepted ({response.status_code})")
    response.raise_for_status()


PYPI_CACHE_HOURS = 6   # /status asks PyPI for the newest package versions again after this time
_pypi_cache = {}       # package -> (time, release versions)


def pypi_releases(name):
    """Version numbers of the last releases of a package on PyPI, newest upload first, pre-releases included.
    From PyPI's release feed (about 10 KB, the last 40 releases; the JSON page of numpy has about 4 MB), kept for
    PYPI_CACHE_HOURS. Raises when PyPI does not answer."""
    key = name.lower()
    cached = _pypi_cache.get(key)
    if cached and time.time() - cached[0] < PYPI_CACHE_HOURS * 3600:
        return cached[1]
    response = requests.get(f"https://pypi.org/rss/project/{key}/releases.xml", timeout=10)
    response.raise_for_status()
    versions = [item.findtext('title', '').strip() for item in ElementTree.fromstring(response.content).iter('item')]
    _pypi_cache[key] = (time.time(), versions)
    return versions


def next_earnings_date(symbol):
    """Next quarterly results date of a stock from Yahoo, or None if unknown.
    Yahoo sometimes still returns the last date before the next one is announced: past dates are ignored.
    An ETF or a commodity has no quarterly results: no request (Yahoo would answer 404 "No fundamentals data found")."""
    if is_commodity(symbol) or is_etf(symbol):
        return None
    try:
        calendar = yf.Ticker(symbol).calendar
    except Exception as error:
        log_print(f"Yahoo {symbol}: earnings date not available ({error})", level_of(error))
        return None
    dates = calendar.get('Earnings Date', []) if isinstance(calendar, dict) else []
    upcoming = [day for day in dates if day >= datetime.now().date()]
    return min(upcoming) if upcoming else None

def results_date_text(symbol, today=None):
    """'10/03/2027 (Yahoo, often an estimate until the company confirms it), in 87 days - inside the 3-month
    horizon' for the AI; None when Yahoo has no date (also for ETFs and commodities)."""
    date = next_earnings_date(symbol)
    if date is None:
        return None
    days = (date - (today or datetime.now().date())).days
    where = 'inside' if days <= 91 else 'after'
    return (f"{date:%d/%m/%Y} (Yahoo, often an estimate until the company confirms it), in {days} days - {where} "
            f"the 3-month horizon")


def trend_phase(prices):
    """Market phase from daily prices using the classic trend rule:
    price and SMA50 above SMA200 = bullish, both below = bearish, otherwise transition."""
    p = pd.Series(prices, dtype=float).dropna().reset_index(drop=True)
    if len(p) < 200:
        return 'not verifiable (less than 200 daily values)'
    sma50, sma200 = p.rolling(50).mean(), p.rolling(200).mean()
    price, s50, s200 = p.iloc[-1], sma50.iloc[-1], sma200.iloc[-1]
    if price > s200 and s50 > s200:
        phase = 'bullish'
    elif price < s200 and s50 < s200:
        phase = 'bearish'
    else:
        phase = 'neutral (transition)'
    before = sma200.iloc[-21]   # direction of the SMA200 over 20 days
    slope = 'unclear' if pd.isna(before) else 'rising' if s200 > before else 'falling'

    # Last SMA50/SMA200 crossover: Golden Cross (upwards) / Death Cross (downwards)
    above = (sma50 > sma200)[sma200.notna()]
    changes = above.index[1:][above.iloc[1:].to_numpy() != above.iloc[:-1].to_numpy()]
    if len(changes):
        last = changes[-1]
        cross = f"{'Golden Cross' if above[last] else 'Death Cross'} {len(p) - 1 - last} days ago"
    else:
        cross = f"no 50/200 cross in {len(above)} days"
    distance = f"{(price / s200 - 1) * 100:+.1f} %"
    # compact wording: the /ai prompt must fit into one Telegram message
    return (f"{phase}: price {distance} vs. SMA200, SMA50 {'>' if s50 > s200 else '<'} SMA200 ({slope}), {cross}")

# Leading stock index per home country of the company (Yahoo "country")
MARKET_BY_COUNTRY = {
    'United States': ('^GSPC', 'S&P 500'), 'Germany': ('^GDAXI', 'DAX'), 'Italy': ('FTSEMIB.MI', 'FTSE MIB'),
    'United Kingdom': ('^FTSE', 'FTSE 100'), 'France': ('^FCHI', 'CAC 40'), 'Netherlands': ('^AEX', 'AEX'),
    'Switzerland': ('^SSMI', 'SMI'), 'Spain': ('^IBEX', 'IBEX 35'), 'Sweden': ('^OMX', 'OMX Stockholm 30'),
    'Norway': ('OBX.OL', 'OBX'), 'Japan': ('^N225', 'Nikkei 225'), 'Taiwan': ('^TWII', 'TAIEX'),
    'China': ('^HSI', 'Hang Seng'), 'Hong Kong': ('^HSI', 'Hang Seng'), 'Canada': ('^GSPTSE', 'S&P/TSX'),
}


_info_cache = {}      # symbol -> (time, Yahoo info): country, sector and industry, kept for one day
_closes_cache = {}    # ticker -> (time, daily closes): indices and sector ETFs, kept for one hour


def yahoo_info(symbol):
    """Yahoo company information (country, sector, industry), kept for one day; {} when not available."""
    cached = _info_cache.get(symbol)
    if cached and time.time() - cached[0] < 86400:
        return cached[1]
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:
        info = {}
    _info_cache[symbol] = (time.time(), info)
    return info


# Indices whose value at Yahoo includes the dividends (performance indices); every fund (ticker without "^")
# too, loaded with its dividends (index_closes). The others are price indices (S&P 500, CAC 40, FTSE MIB ...).
TOTAL_RETURN_INDICES = {'^GDAXI', '^MDAXI', '^SDAXI', '^TECDAX', 'OBX.OL'}
PRICE_TICKERS = {'FTSEMIB.MI', 'BTC-EUR', '-'}


def with_dividends(ticker):
    """True when the market includes dividends: then the stock compared with it counts its dividends too
    (external review 20/12/2026, M1), e.g. a German stock against the DAX."""
    ticker = str(ticker or '').upper()
    return bool(ticker) and (ticker in TOTAL_RETURN_INDICES or (not ticker.startswith('^') and ticker not in PRICE_TICKERS))


def total_return(prices, dividends):
    """Price series with each dividend reinvested on its ex-date (prices and dividends in the same unit, same
    index; dividends 0 on other days)."""
    prices = prices.astype(float)
    factor = (1 + dividends.fillna(0).astype(float) / prices).fillna(1.0)   # (close + dividend) / close
    return prices * factor.cumprod()


def index_closes(ticker):
    """Daily closes of an index or ETF (2 years, its own currency, local calendar days), kept for one hour."""
    cached = _closes_cache.get(ticker)
    if cached and time.time() - cached[0] < 3600:
        return cached[1]
    hist = yf.Ticker(ticker).history(period='2y', interval='1d', timeout=20)
    closes = None if hist.empty else pd.Series(hist['Close'].to_numpy(float), index=local_days(hist.index))
    _closes_cache[ticker] = (time.time(), closes)
    return closes


_index_currency = {}   # ticker -> currency of an index or ETF (Yahoo), kept while CaSa runs


def benchmark_eur_closes(ticker):
    """Daily closes of an index or ETF in euro (alarm journal: the market as a euro investor sees it,
    e.g. the S&P 500 including the dollar move)."""
    closes = index_closes(ticker)
    if closes is None:
        raise ValueError(f"no prices for {ticker}")
    if ticker not in _index_currency:
        _index_currency[ticker] = yf.Ticker(ticker).fast_info['currency'] or 'EUR'
    currency = _index_currency[ticker]
    factor = 0.01 if currency in ('GBp', 'GBX') else 1.0
    currency = 'GBP' if currency in ('GBp', 'GBX') else currency
    if currency == 'EUR':
        return closes * factor
    rates = _fx_rates(currency, '2y')
    rate = pd.Series(rates['Rate'].to_numpy(float), index=pd.DatetimeIndex(rates['Date']))
    if len(rate) < len(closes) / 2:   # some pairs have no history at Yahoo (TWDEUR=X): the inverse EURTWD=X
        inverse = fx_day_closes(f"EUR{currency}=X", '2y')
        if len(inverse):
            rate = 1 / inverse
    return (closes * rate.reindex(closes.index, method='ffill') * factor).dropna()


def journal_index(asset_type, symbol):
    """Market an alarm is compared with in the alarm journal: stocks their leading index (as in the
    analysis), crypto Bitcoin in euro; Bitcoin itself none ('-')."""
    if asset_type == 'crypto':
        return '-' if symbol.lower() == 'bitcoin' else 'BTC-EUR'
    return market_index(symbol.upper())[0]


# Sector of the company (Yahoo "sector"/"industry") -> US sector ETF: how the industry moves
SECTOR_ETFS = {
    'Technology': ('XLK', 'Technology'), 'Industrials': ('XLI', 'Industrials'), 'Healthcare': ('XLV', 'Health care'),
    'Financial Services': ('XLF', 'Financials'), 'Consumer Cyclical': ('XLY', 'Consumer cyclical'),
    'Consumer Defensive': ('XLP', 'Consumer staples'), 'Energy': ('XLE', 'Energy'), 'Utilities': ('XLU', 'Utilities'),
    'Basic Materials': ('XLB', 'Materials'), 'Real Estate': ('XLRE', 'Real estate'),
    'Communication Services': ('XLC', 'Communication'),
}
INDUSTRY_ETFS = {'Semiconductors': ('SOXX', 'Semiconductors'),
                 'Semiconductor Equipment & Materials': ('SOXX', 'Semiconductors')}


# DAX members (Xetra symbols, both share classes where two are listed), as of the change on 22/06/2026.
# Update when the DAX changes (March, June, September, December; Wikipedia "DAX" has the list).
DAX_MEMBERS = {
    'ADS', 'AIR', 'ALV', 'BAS', 'BAYN', 'BEI', 'BMW', 'BMW3', 'BNR', 'CBK', 'CON', 'DTG', 'DBK', 'DB1', 'DTE',
    'DHL', 'EOAN', 'FRE', 'FME', 'G1A', 'HNR1', 'HEI', 'HEN', 'HEN3', 'HOT', 'IFX', 'MBG', 'MRK', 'MTX', 'MUV2',
    'QIA', 'RHM', 'RWE', 'SAP', 'G24', 'SIE', 'ENR', 'SHL', 'SY1', 'VOW', 'VOW3', 'VNA', 'ZAL',
}
MDAX_MIN_CAP = 2e9   # German companies outside the DAX: from this market value MDAX, below SDAX


def german_index(symbol):
    """Index a German company belongs to: DAX for the members, otherwise MDAX (market value at least
    MDAX_MIN_CAP or unknown) or SDAX. Lufthansa is compared with the MDAX, not with the DAX."""
    if symbol.upper().rsplit('.', 1)[0] in DAX_MEMBERS:
        return '^GDAXI', 'DAX'
    cap = yahoo_info(symbol).get('marketCap')
    if cap and cap < MDAX_MIN_CAP:
        return '^SDAXI', 'SDAX'
    return '^MDAXI', 'MDAX'


# Comparison index per stock from assets.ini (last field, e.g. "RHM.DE = Rheinmetall; on; DAX"):
# symbol (lower case) -> index name or Yahoo ticker; set by the main program (classes.read_benchmarks)
benchmarks = {}
# Index names that can be written in assets.ini (otherwise a Yahoo ticker such as ^NDX)
INDEX_NAMES = {name.lower(): (ticker, name) for ticker, name in list(MARKET_BY_COUNTRY.values()) + [
    ('^MDAXI', 'MDAX'), ('^SDAXI', 'SDAX'), ('^TECDAX', 'TecDAX'), ('EUNL.DE', 'MSCI World'),
    ('^NDX', 'Nasdaq-100'), ('^STOXX50E', 'EURO STOXX 50')]}


def index_by_name(text):
    """(ticker, name) for an index name from assets.ini ("DAX", "S&P 500", case does not matter) or a
    Yahoo ticker ("^NDX": the ticker is also the name)."""
    text = text.strip()
    return INDEX_NAMES.get(text.lower(), (text, text))


def is_etf(symbol):
    """True for an exchange-traded fund (Yahoo quoteType ETF), e.g. VWCE.DE."""
    return yahoo_info(symbol).get('quoteType') == 'ETF'


# Symbols (lower case) of [commodities] in assets.ini, e.g. Xetra-Gold 4GLD.DE (Yahoo calls it EQUITY): set by the
# main program (classes.read_commodities)
commodities = set()


def is_commodity(symbol):
    """True for a commodity of [commodities] in assets.ini (gold, silver, oil ...): no company figures, no
    quarterly results, compared with the MSCI World, a group of its own in the split of the daily P&L."""
    return str(symbol).lower() in commodities


def market_index(symbol):
    """(ticker, name) of the leading index of a stock: the company's home country (Nvidia -> S&P 500),
    for German companies the index they belong to (DAX, MDAX or SDAX), if unknown the index of the exchange.
    ETFs and commodities: the MSCI World (iShares Core MSCI World on Xetra, in EUR) - an ETF has no home country,
    and the exchange it is traded on says nothing about what it holds; gold is compared with the stock market."""
    if benchmarks.get(symbol.lower()):   # your choice in assets.ini comes first
        return index_by_name(benchmarks[symbol.lower()])
    return automatic_index(symbol)


def automatic_index(symbol):
    """market_index without the choice in assets.ini."""
    if is_commodity(symbol) or is_etf(symbol):
        return 'EUNL.DE', 'MSCI World'
    country = yahoo_info(symbol).get('country')
    if country == 'Germany':
        return german_index(symbol)
    if country in MARKET_BY_COUNTRY:
        return MARKET_BY_COUNTRY[country]
    suffix = symbol.upper().rsplit('.', 1)[-1] if '.' in symbol else ''
    # German exchanges (Xetra, Frankfurt, Stuttgart, Munich, Duesseldorf, Berlin, Hamburg, Hanover) without a
    # known country: DAX, MDAX or SDAX as for German companies
    if suffix in ('DE', 'F', 'SG', 'MU', 'DU', 'BE', 'HM', 'HA'):
        return german_index(symbol)
    others = {'MI': ('FTSEMIB.MI', 'FTSE MIB'), 'L': ('^FTSE', 'FTSE 100'), 'AS': ('^AEX', 'AEX'),
              'PA': ('^FCHI', 'CAC 40'), 'SW': ('^SSMI', 'SMI'), 'MC': ('^IBEX', 'IBEX 35'),
              'ST': ('^OMX', 'OMX Stockholm 30'), 'OL': ('OBX.OL', 'OBX'), 'T': ('^N225', 'Nikkei 225'),
              'HK': ('^HSI', 'Hang Seng'), 'TW': ('^TWII', 'TAIEX'), 'TO': ('^GSPTSE', 'S&P/TSX'),
              'CN': ('^GSPTSE', 'S&P/TSX')}
    return others.get(suffix, ('^GSPC', 'S&P 500'))


def market_context(asset_type, symbol, full):
    """Today's move of a stock compared with its leading index and its sector ETF (from the same calendar
    days, the stock in the currency of its exchange). None for crypto or without data.
    Returns a dict: index, index_1d, index_5d, sector, sector_1d, sector_5d, asset_1d, asset_5d,
    relative_5d (percentage points vs. the index; the stock with its dividends when the index includes them,
    with_dividends), higher (relative strength higher than on x % of the last
    100 days), verdict ('in line with the market', 'weaker than the market', 'stronger than the market'),
    day (the compared day), stale (True when the stock has newer days than the index: Yahoo sends some indices
    a day late, e.g. the Nikkei in the European evening - then the comparison is for an earlier day)."""
    if asset_type != 'stock' or full is None or len(full) < 30:
        return None
    try:
        column = 'PriceNative' if 'PriceNative' in full else 'Price'
        ticker, name = market_index(symbol)
        prices = full[column].astype(float)
        if with_dividends(ticker) and 'Dividend' in full and 'Price' in full:   # the same in the unit of `column`
            prices = total_return(prices, full['Dividend'].astype(float) * prices / full['Price'].astype(float))
        asset = pd.Series(prices.to_numpy(float), index=local_days(full['Date'])).groupby(level=0).last()
        index = index_closes(ticker)
        if index is None:
            return None
        both = pd.concat([asset, index], axis=1, join='inner').dropna()
        if len(both) < 30:
            return None
        a, i = both.iloc[:, 0], both.iloc[:, 1]
        change = lambda series, days: (series.iloc[-1] / series.iloc[-1 - days] - 1) * 100
        ratio = (a / i).tail(101)
        day = pd.Timestamp(both.index[-1])   # the last day with a value of the stock and of the index
        result = {'index': name, 'index_1d': change(i, 1), 'index_5d': change(i, 5),
                  'day': day, 'stale': bool(pd.Timestamp(asset.index[-1]) > day),
                  'asset_1d': change(a, 1), 'asset_5d': change(a, 5),
                  'relative_5d': change(a, 5) - change(i, 5),
                  'higher': float((ratio.iloc[:-1] < ratio.iloc[-1]).mean() * 100),
                  'sector': None, 'sector_1d': None, 'sector_5d': None}
        info = yahoo_info(symbol)
        etf = INDUSTRY_ETFS.get(info.get('industry')) or SECTOR_ETFS.get(info.get('sector'))
        if etf:
            sector = index_closes(etf[0])
            if sector is not None:
                common = pd.concat([a, sector], axis=1, join='inner').dropna().iloc[:, 1]
                if len(common) > 6:
                    result.update(sector=f"{etf[1]} ({etf[0]})", sector_1d=change(common, 1),
                                  sector_5d=change(common, 5))
        gap = result['asset_1d'] - result['index_1d']
        result['verdict'] = ('in line with the market' if abs(gap) <= 1.0 else
                             'weaker than the market' if gap < 0 else 'stronger than the market')
        return result
    except Exception as error:   # extra information: never stops the analysis
        log_print(f"Market comparison for {symbol} not available: {error}", level_of(error))
        return None


# Cryptos with a long history at Yahoo (CoinGecko id -> Yahoo symbol): only for the weekly averages
YAHOO_CRYPTO = {'bitcoin': 'BTC-EUR', 'ethereum': 'ETH-EUR', 'solana': 'SOL-EUR', 'ripple': 'XRP-EUR',
                'chainlink': 'LINK-EUR', 'near': 'NEAR-USD'}
_weekly_cache = {}   # symbol -> (time, text), kept for one day


def weekly_averages_text(asset_type, symbol):
    """Long-term trend for the AI: 50-week and 200-week average of the weekly closes (whole history from Yahoo,
    one request, kept for a day), the distance of the price in % and the change of the average over 13 and 4 weeks
    (a turn shows: an AI review found "rising" for an average that had fallen for 4 weeks),
    and the all-time high (highest weekly high) with its date and the distance of the price.
    Stocks in the currency of their exchange; cryptos only those in YAHOO_CRYPTO. 'not available' otherwise."""
    ticker = symbol if asset_type == 'stock' else YAHOO_CRYPTO.get(symbol.lower())
    if not ticker:
        return 'not available'
    cached = _weekly_cache.get(ticker)
    if cached and time.time() - cached[0] < 86400:
        return cached[1]
    try:
        data = yf.Ticker(ticker)
        hist = data.history(period='max', interval='1wk', timeout=20, auto_adjust=False)
        closes = hist['Close'].dropna()
        highs = hist['High'].dropna()
        currency = data.get_history_metadata().get('currency') or ''
        if currency in ('GBp', 'GBX'):
            closes, highs, currency = closes / 100, highs / 100, 'GBP'
        price, parts = float(closes.iloc[-1]), []
        for weeks in (50, 200):
            if len(closes) < weeks + 13:
                parts.append(f"{weeks}-week average not available (history too short)")
                continue
            average = closes.rolling(weeks).mean()
            now = float(average.iloc[-1])
            long, short = (now / float(average.iloc[-14]) - 1) * 100, (now / float(average.iloc[-5]) - 1) * 100
            words = ['rising' if change > 0 else 'falling' if change < 0 else 'flat' for change in (long, short)]
            slope = (f"{words[0]}: {long:+.1f} % in 13 weeks, {short:+.1f} % in 4 weeks" if words[0] == words[1] else
                     f"{words[0]} over 13 weeks: {long:+.1f} %, {words[1]} over the last 4 weeks: {short:+.1f} %")
            shown = f"{now:,.2f}" if now < 10000 else f"{now:,.0f}"
            parts.append(f"{weeks}-week average {shown} {currency} (price {(price / now - 1) * 100:+.1f} %; {slope})")
        # All-time high: how far below its peak the price is and how long ago the peak was
        if len(highs):
            peak, peak_date = float(highs.max()), pd.Timestamp(highs.idxmax())
            months = (pd.Timestamp(closes.index[-1]) - peak_date).days // 30
            shown = f"{peak:,.2f}" if peak < 10000 else f"{peak:,.0f}"
            since = 'this month' if months < 1 else f"{months} month{'s' if months > 1 else ''} ago"
            parts.append(f"all-time high {shown} {currency} in {peak_date:%m/%Y} ({since}, "
                         f"price {(price / peak - 1) * 100:+.1f} %; history from {pd.Timestamp(highs.index[0]):%Y})")
        text = ', '.join(parts)
    except Exception as error:   # extra information: never stops the prompt
        log_print(f"Weekly averages for {ticker} not available: {error}", level_of(error))
        return 'not available'
    _weekly_cache[ticker] = (time.time(), text)
    return text


# Rates and dollar for the AI (Yahoo daily closes): label, Yahoo ticker, kind (yield: in %, change in points;
# level: index or exchange rate, change in %)
MACRO_SERIES = (('US 10-year yield', '^TNX', 'yield'), ('US 2-year yield (futures)', '2YY=F', 'yield'),
                ('dollar index', 'DX-Y.NYB', 'level'), ('EUR/USD', 'EURUSD=X', 'level'))
_macro_cache = []   # [time, text], kept for 4 hours


def macro_series_text(label, closes, kind):
    """One measured value: today, change over 5 and 20 values, rank among the last 100 values, e.g.
    'US 10-year yield 4.94 % (5 days +0.08 points, 20 days +0.21 points; at or above 85 % of the last 100 days)'."""
    closes = closes.dropna().astype(float)
    if len(closes) < 21:
        return f"{label} not available (too few values)"
    last = float(closes.iloc[-1])
    if kind == 'yield':
        shown = f"{last:.2f} %"
        change = lambda days: f"{days} days {last - float(closes.iloc[-1 - days]):+.2f} points"  # noqa: E731
    else:
        shown = f"{last:.4f}" if last < 10 else f"{last:.1f}"
        change = lambda days: f"{days} days {(last / float(closes.iloc[-1 - days]) - 1) * 100:+.1f} %"  # noqa: E731
    window = closes.tail(100)
    rank = f"; at or above {(window <= last).mean() * 100:.0f} % of the last {len(window)} days"
    return f"{label} {shown} ({change(5)}, {change(20)}{rank})"


def macro_text():
    """Line for the AI prompt (all asset types): US yields over 10 and 2 years, the dollar index and EUR/USD
    from Yahoo (one request per series, kept for 4 hours). Measured values only - what the market expects from
    the central banks is left to the web search. 'not available' when Yahoo gives nothing."""
    if _macro_cache and time.time() - _macro_cache[0] < 4 * 3600:
        return _macro_cache[1]
    parts, newest = [], None
    for label, ticker, kind in MACRO_SERIES:
        try:
            closes = (fx_day_closes(ticker, '1y') if ticker.endswith('=X') else   # rate at the end of the day
                      yf.Ticker(ticker).history(period='1y', interval='1d', timeout=20)['Close'])
            parts.append(macro_series_text(label, closes, kind))
            day = local_days(closes.dropna().index[-1:])[0]
            newest = day if newest is None or day > newest else newest
        except Exception as error:   # extra information: never stops the prompt
            log_print(f"{label} ({ticker}) not available: {error}", level_of(error))
            parts.append(f"{label} not available")
    if newest is None:
        return 'not available'
    text = ('; '.join(parts) + f" (Yahoo, latest values of {newest:%d/%m/%Y}; a higher EUR/USD means a weaker dollar, "
            f"so dollar assets are worth less in euro)")
    _macro_cache[:] = [time.time(), text]
    return text


_dominance_cache = []   # [time, Bitcoin dominance in %]


def bitcoin_dominance():
    """Share of Bitcoin in the value of the whole crypto market in % (CoinGecko /global, today only, kept for
    an hour). None if not available."""
    if _dominance_cache and time.time() - _dominance_cache[0] < 3600:
        return _dominance_cache[1]
    try:
        headers = {'x-cg-demo-api-key': coingecko_api_key} if coingecko_api_key else {}
        response = requests.get('https://api.coingecko.com/api/v3/global', headers=headers, timeout=20)
        response.raise_for_status()
        value = float(response.json()['data']['market_cap_percentage']['btc'])
    except Exception as error:   # extra information: never stops the prompt
        log_print(f"Bitcoin dominance not available: {error}", level_of(error))
        return None
    _dominance_cache[:] = [time.time(), value]
    return value


_fear_greed_cache = []   # [time, [(UTC day, value, classification), newest first]]


def fear_greed_history():
    """All daily values of the Crypto Fear & Greed index of Alternative.me (api.alternative.me/fng, free, no key;
    one request with limit=0, since 01/02/2018): one value a day from 0 = extreme fear to 100 = extreme greed for the
    whole crypto market. About half of it is Bitcoin's own price (volatility and drawdowns 25 %, momentum and volume
    25 %), the rest social media, surveys (paused), Bitcoin dominance and search trends (methodology page, checked
    20/12/2026). [(UTC day, value, classification)] newest first, or None; kept for an hour. CaSa shows it only for
    Bitcoin, always with the source (Alternative.me asks for it next to the value)."""
    if _fear_greed_cache and time.time() - _fear_greed_cache[0] < 3600:
        return _fear_greed_cache[1]
    try:
        response = requests.get('https://api.alternative.me/fng/?limit=0', timeout=20)
        response.raise_for_status()
        history = sorted(((datetime(1970, 1, 1) + timedelta(seconds=int(row['timestamp']))).date(),   # UTC day
                          int(row['value']), str(row['value_classification']))
                         for row in response.json()['data'])[::-1]
        if not history:
            raise ValueError('no values')
    except Exception as error:   # extra information: never stops an alarm or the prompt
        log_print(f"Crypto Fear & Greed index not available: {error}", level_of(error))
        return None
    _fear_greed_cache[:] = [time.time(), history]
    return history


def crypto_fear_greed():
    """Today's value of the Crypto Fear & Greed index (fear_greed_history): (value, classification, UTC day) or
    None."""
    history = fear_greed_history()
    if not history:
        return None
    day, value, label = history[0]
    return value, label, day


def fear_greed_facts():
    """Today's value of the index with what describes it (no forecast): how many days in a row it has had the same
    classification (calendar days, since), its value 7, 30 and 90 days before, and on what share of all days since
    the start of the history it was lower. Only today's value when the history is not there; None without a value."""
    history = fear_greed_history()
    if not history:
        index = crypto_fear_greed()
        if index is None:
            return None
        value, label, day = index
        return {'value': value, 'label': label, 'day': day, 'days': None}
    day, value, label = history[0]
    since = day
    for older_day, _, older_label in history[1:]:
        if older_label != label:
            break
        since = older_day
    by_day = {row_day: row_value for row_day, row_value, _ in history}

    def before(days):   # the value on that day, or the latest one before it (the history has two small gaps)
        target = day - timedelta(days=days)
        earlier = [row_day for row_day in by_day if row_day <= target]
        return by_day[max(earlier)] if earlier else None

    values = np.array([row_value for _, row_value, _ in history], dtype=float)
    return {'value': value, 'label': label, 'day': day, 'days': (day - since).days + 1, 'since': since,
            'before': {days: before(days) for days in (7, 30, 90)}, 'lower': float((values < value).mean() * 100),
            'start': history[-1][0]}


def fear_greed_line():
    """Last line of a Bitcoin alarm, e.g. 'Crypto Fear & Greed: 13 (Extreme Fear for 37 days, 20/12/2026; lower
    on 6 % of the days since 02/2018) · Source: Alternative.me'; '' if not available."""
    facts = fear_greed_facts()
    if facts is None:
        return ''
    if facts['days'] is None:
        return f"Crypto Fear & Greed: {facts['value']} ({facts['label']}, {facts['day']:%d/%m/%Y}) · Source: Alternative.me"
    return (f"Crypto Fear & Greed: {facts['value']} ({facts['label']} for {plural(facts['days'], 'day')}, "
            f"{facts['day']:%d/%m/%Y}; lower on {facts['lower']:.0f} % of the days since {facts['start']:%m/%Y}) "
            f"· Source: Alternative.me")


def fear_greed_short():
    """The index in a few words for 'At a glance', e.g. 'Crypto Fear & Greed 13 – Extreme Fear for 37 days; lower on
    6 % of the days since 2018 (Alternative.me)'; '' if not available."""
    facts = fear_greed_facts()
    if facts is None:
        return ''
    if facts['days'] is None:
        return f"Crypto Fear & Greed {facts['value']} – {facts['label']} (Alternative.me, {facts['day']:%d/%m/%Y})"
    return (f"Crypto Fear & Greed {facts['value']} – {facts['label']} for {plural(facts['days'], 'day')}; lower on "
            f"{facts['lower']:.0f} % of the days since {facts['start']:%Y} (Alternative.me)")


def fear_greed_prompt_text():
    """The index for the AI prompt (Bitcoin only), with source, date, its course and how to use it."""
    facts = fear_greed_facts()
    if facts is None:
        return 'Crypto Fear & Greed index (source: Alternative.me): not available'
    text = (f"Crypto Fear & Greed index (source: Alternative.me, value of {facts['day']:%d/%m/%Y}): {facts['value']} = "
            f"{facts['label']} (0 = extreme fear, 100 = extreme greed)")
    if facts['days'] is not None:
        earlier = ', '.join(f"{days} days before {value}" for days, value in facts['before'].items() if value is not None)
        text += (f"; {facts['label']} for {plural(facts['days'], 'day')} in a row (since {facts['since']:%d/%m/%Y})"
                 + (f"; {earlier}" if earlier else '')
                 + f"; lower on {facts['lower']:.0f} % of the days since {facts['start']:%d/%m/%Y}")
    # CaSa's checks of 20/12/2026 (decisions.md): Bitcoin's own 30-day change, distance from the 200-day average and fall
    # from the 365-day high explain 74 % of the index's daily ups and downs since 2018; backtests/fear_greed.py
    return (text + "; the mood of the whole crypto market: about three quarters of its daily ups and downs follow "
            "Bitcoin's own price (its change, its distance from the 200-day average, its fall from the high; CaSa's "
            "check since 2018), and after a fall below 20 Bitcoin did no better over the next 60 days than on an "
            "average day (CaSa's backtest since 2018) - context only, not an independent confirmation and no buy or "
            "sell signal")


def plural(number, word):
    """'1 day', '37 days'."""
    return f"{number} {word}{'' if number == 1 else 's'}"


# OFR Financial Stress Index (Office of Financial Research of the US Treasury; data-source check of 20/12/2026): a
# free CSV without a key, daily since 2000, about two business days behind, a US government work (no copyright, the
# source is named). 33 market figures; 0 = average stress since 2000, above 0 more. The parts add up to the total,
# once by kind (credit, equity valuation, funding, safe assets, volatility) and once by region.
OFR_FSI_URL = 'https://www.financialresearch.gov/financial-stress-index/data/fsi.csv'
OFR_REGIONS = ('United States', 'Other advanced economies', 'Emerging markets')
_stress_cache = []   # [time, DataFrame]


def financial_stress():
    """The OFR Financial Stress Index as a DataFrame (index: day; columns 'OFR FSI' and its parts), kept for 12
    hours; None if not available."""
    if _stress_cache and time.time() - _stress_cache[0] < 12 * 3600:
        return _stress_cache[1]
    try:
        response = requests.get(OFR_FSI_URL, timeout=30, headers={'User-Agent': 'CaSa (private analysis tool)'})
        response.raise_for_status()
        data = pd.read_csv(io.StringIO(response.text))
        data['Date'] = pd.to_datetime(data['Date'])
        data = data.set_index('Date').sort_index()
        for column in ('OFR FSI',) + OFR_REGIONS:
            data[column] = pd.to_numeric(data[column], errors='coerce')
        data = data.dropna(subset=['OFR FSI'])
        if len(data) < 250:
            raise ValueError(f"only {len(data)} values")
    except Exception as error:   # extra information: never stops the analysis or the prompt
        log_print(f"OFR Financial Stress Index not available: {error}", level_of(error))
        return None
    _stress_cache[:] = [time.time(), data]
    return data


def stress_facts():
    """Today's value of the OFR Financial Stress Index (its latest day) with its value 20 values before, on what
    share of the days since the start it was lower, and the parts of the three regions; None if not available."""
    data = financial_stress()
    if data is None or data.empty:
        return None
    total = data['OFR FSI']
    value = float(total.iloc[-1])
    return {'value': value, 'day': pd.Timestamp(total.index[-1]),
            'before': float(total.iloc[-21]) if len(total) > 20 else None,
            'lower': float((total < value).mean() * 100), 'start': pd.Timestamp(total.index[0]),
            'regions': {region: float(data[region].iloc[-1]) for region in OFR_REGIONS
                        if region in data and pd.notna(data[region].iloc[-1])}}


def stress_word(lower):
    """The stress in words by its rank since 2000 (lower = share of the days with a lower value), not by its sign:
    crises pull the average up, so half of all days lie below about -1.3 (checked 20/12/2026)."""
    return ('high stress' if lower >= 90 else 'raised stress' if lower >= 75 else 'low stress' if lower <= 25
            else 'normal stress')


def stress_prompt_text():
    """The OFR index for the AI prompt (stocks, ETFs, commodities)."""
    facts = stress_facts()
    if facts is None:
        return 'OFR Financial Stress Index: not available'
    regions = ', '.join(f"{region} {value:+.2f}" for region, value in facts['regions'].items())
    before = f"; 20 values before {facts['before']:+.2f}" if facts['before'] is not None else ''
    return (f"OFR Financial Stress Index (source: Office of Financial Research, value of {facts['day']:%d/%m/%Y}, about "
            f"two business days behind): {facts['value']:+.2f} (0 = average since {facts['start']:%Y}, above 0 more "
            f"stress; 33 figures of credit, equity valuation, funding, safe assets and volatility){before}; lower on "
            f"{facts['lower']:.0f} % of the days since {facts['start']:%Y} = {stress_word(facts['lower'])}"
            + (f"; parts by region: {regions}" if regions else '')
            + " - the whole financial market, context only, no buy or sell signal")


def stress_short():
    """The OFR index in a few words for 'At a glance'; '' if not available."""
    facts = stress_facts()
    if facts is None:
        return ''
    return (f"{stress_word(facts['lower']).capitalize()} (OFR Financial Stress Index {facts['value']:+.1f}; lower on "
            f"{facts['lower']:.0f} % of the days since {facts['start']:%Y}; {facts['day']:%d/%m/%Y})")


# Investment risk of an asset (AI evaluation, 20/12/2026): the fluctuation of the daily closes in EUR over five years,
# sorted into the seven EU risk classes (PRIIPs SRI, Delegated Regulation (EU) 2017/653, Annex II: the limits of the
# yearly VaR-equivalent volatility). CaSa applies the limits to the plain volatility: a property of the asset, not the
# official class of a product. In CaSa's data (131 assets, 2016-2026) volatility, downside deviation and expected
# shortfall gave the same order (rank correlation 0.99), and only volatility stayed stable from one five-year period to
# the next (0.73; the largest fall 0.11, the return -0.12): one figure, no forecast of a return.
RISK_YEARS = 5
RISK_MIN_YEARS = 2   # shorter histories get no class
# A class changes only after the volatility was in another class for four month ends in a row (the EU rule against
# flickering). Check of 20/12/2026 (124 assets, month ends of five years): without the rule the class changed 0.18
# times per asset and year, up to 9 times in five years for a value on a limit; with it 0.13 times, at most 3.
RISK_HOLD_MONTHS = 4
RISK_STEADY_MONTHS = 12   # the month ends looked at for the rule
RISK_CLASS_LIMITS = (0.5, 5.0, 12.0, 20.0, 30.0, 80.0)   # % a year: class 1 below 0.5, class 7 from 80
RISK_CLASS_WORDS = ('lowest', 'low', 'medium-low', 'medium', 'medium-high', 'high', 'highest')   # as in the EU texts
WORLD_MARKET = 'VWCE.DE'   # the comparison: FTSE All-World (Finanztest's idea: class 7 of 12 = the world market)
WORLD_MARKET_NAME = 'the world stock market (FTSE All-World, VWCE.DE)'
_long_cache = {}   # ticker -> (time, prices or None), kept for a day


def long_prices(asset_type, symbol):
    """Daily closes in EUR of the last RISK_YEARS + 1 years from Yahoo (finished trading days, without filler rows;
    the year more for the four-month rule of the class), as a Series by day; kept for a day. Cryptos only those in
    YAHOO_CRYPTO (CoinGecko's free API has one year). None if not available."""
    ticker = symbol if asset_type == 'stock' else YAHOO_CRYPTO.get(symbol.lower())
    if not ticker:
        return None
    cached = _long_cache.get(ticker)
    if cached and time.time() - cached[0] < 86400:
        return cached[1]
    prices = None
    _long_errors.discard(ticker)
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period='10y', interval='1d', timeout=20, auto_adjust=False)   # no '6y' at Yahoo
        hist = hist[hist['Close'] > 0]
        hist = _drop_filler_rows(ticker, hist)
        if hist.empty:   # yfinance answers a failed request with an empty table
            _long_errors.add(ticker)
        if not hist.empty:
            prices = stock_prices_in_eur(stock, hist, '10y')
            day = pd.Timestamp(hist.index[-1])
            # a running day is no close: crypto by the UTC day, stocks by the trading hours (running_day)
            running = (day.date() >= pd.Timestamp.now(tz='UTC').date() if asset_type == 'crypto'
                       else running_day(day, stock.get_history_metadata()))
            if running:
                prices = prices.iloc[:-1]
            prices.index = pd.DatetimeIndex(local_days(hist.index[:len(prices)]))
            prices = prices[prices.index > prices.index[-1] - pd.DateOffset(years=RISK_YEARS + 1)]
    except Exception as error:   # extra information: never stops the analysis or the prompt
        log_print(f"Five-year history of {ticker} not available: {error}", level_of(error))
        prices = None
        _long_errors.add(ticker)
    _long_cache[ticker] = (time.time(), prices)
    return prices


def class_of_volatility(volatility):
    """Risk class 1-7 of a volatility in % a year (RISK_CLASS_LIMITS; a value on a limit belongs to the higher class,
    as in the EU rule)."""
    return 1 + sum(volatility >= limit for limit in RISK_CLASS_LIMITS)


def risk_figures(prices):
    """Figures of a price history (daily closes in EUR): volatility a year in % (log returns, as many values a year
    as the history has: about 252 for stocks, 365 for crypto), the largest fall from a high in % with its days,
    the fluctuation of the last 20 values against the whole history, the risk class 1-7 and its word.
    None when the history is shorter than RISK_MIN_YEARS."""
    prices = prices.dropna().astype(float)
    prices = prices[prices > 0]
    if len(prices) < 250:
        return None
    years = (pd.Timestamp(prices.index[-1]) - pd.Timestamp(prices.index[0])).days / 365.25
    if years < RISK_MIN_YEARS:
        return None
    returns = np.log(prices).diff().dropna()
    volatility = float(returns.std() * math.sqrt(len(returns) / years) * 100)
    falls = prices / prices.cummax() - 1
    low_day = falls.idxmin()
    high_day = prices.loc[:low_day].idxmax()
    risk_class = class_of_volatility(volatility)
    return {'volatility': volatility, 'fall': float(falls.min() * 100), 'high_day': pd.Timestamp(high_day),
            'low_day': pd.Timestamp(low_day), 'years': years, 'class': risk_class,
            'word': RISK_CLASS_WORDS[risk_class - 1],
            'recent': float(returns.tail(20).std() / returns.std()) if returns.std() > 0 else None,
            'last_day': pd.Timestamp(prices.index[-1])}


def last_years(prices, years=RISK_YEARS):
    """The values of the last `years` years of a Series by day."""
    return prices[prices.index > prices.index[-1] - pd.DateOffset(years=years)]


def steady_class(prices):
    """The risk class with the EU rule against flickering: the class of the five-year window at each month end of
    the last RISK_STEADY_MONTHS months and today; the class shown changes only after RISK_HOLD_MONTHS of them in a row
    had another class. None without a class."""
    end = prices.index[-1]
    points = [day for day in pd.date_range(end - pd.DateOffset(months=RISK_STEADY_MONTHS), end, freq='ME')
              if day < end] + [end]
    classes = []
    for point in points:
        figures = risk_figures(last_years(prices[prices.index <= point]))
        if figures:
            classes.append(figures['class'])
    if not classes:
        return None
    shown, streak = classes[0], 0
    for value in classes[1:]:
        streak = streak + 1 if value != shown else 0
        if streak >= RISK_HOLD_MONTHS:
            shown, streak = value, 0
    return shown


def investment_risk(asset_type, symbol):
    """risk_figures() of the last five years plus the class with the four-month rule ('class'; 'raw_class' = the class
    of today's window alone) and the comparison with the world stock market ('world': its volatility, 'factor': how
    many times as volatile); None without a long enough history."""
    prices = long_prices(asset_type, symbol)
    risk = risk_figures(last_years(prices)) if prices is not None and len(prices) else None
    if risk is None:
        return None
    risk['raw_class'] = risk['class']
    risk['class'] = steady_class(prices) or risk['class']
    risk['word'] = RISK_CLASS_WORDS[risk['class'] - 1]
    world = None if (asset_type == 'stock' and symbol.upper() == WORLD_MARKET) else long_prices('stock', WORLD_MARKET)
    world_risk = risk_figures(last_years(world)) if world is not None and len(world) else None
    if asset_type == 'stock' and symbol.upper() == WORLD_MARKET:
        world_risk = risk
    risk['world'] = world_risk['volatility'] if world_risk else None
    risk['factor'] = risk['volatility'] / world_risk['volatility'] if world_risk and world_risk['volatility'] else None
    return risk


# The investment risk of every asset is kept in a file (the user, 21/12/2026: the class stands in every alarm, also
# for a watched asset; before, _long_cache lived in memory only and alarms did not get the class). It is computed
# once a night for all assets of assets.ini (update_risks); alarms read the file and load nothing during the day,
# except for an asset that is missing or older than RISK_FILE_DAYS: that one is computed once and written. The
# computation itself (investment_risk) is unchanged; the file holds its result, not a second way to the class.
RISK_FILE = 'risk_cache.json'   # in data: it names the user's assets, never committed
RISK_FILE_DAYS = 3              # alarms: an older entry is computed again
RISK_RETRY_SECONDS = 3600       # after a failed load: not again for an hour (an alarm must not wait every time)
RISK_PAUSE = 1                  # seconds between two assets of the night job (Yahoo slows down fast requests)
RISK_NO_HISTORY = 'not available (less than two years of prices)'
RISK_NO_SOURCE = 'not available (no long price history for this coin)'
RISK_FAILED = 'not available'
_risk_file = {'path': None, 'entries': {}, 'failed': {}}   # the file in memory; 'failed': key -> time of the try
_long_errors = set()   # tickers whose last load from Yahoo failed (long_prices)
_RISK_DAYS = ('high_day', 'low_day', 'last_day')


def _risk_entries():
    """The entries of RISK_FILE: {'type|symbol': {'time', 'risk' or None, 'note'}}; read once per folder."""
    path = os.path.abspath(RISK_FILE)
    if _risk_file['path'] != path:
        try:
            with open(RISK_FILE, encoding='utf-8') as file:
                entries = json.load(file)
            if not isinstance(entries, dict):
                entries = {}
        except (OSError, ValueError):
            entries = {}
        _risk_file.update(path=path, entries=entries, failed={})
    return _risk_file['entries']


def _save_risks():
    try:
        with open(RISK_FILE + '.tmp', 'w', encoding='utf-8') as file:
            json.dump(_risk_entries(), file)
        os.replace(RISK_FILE + '.tmp', RISK_FILE)
    except OSError as error:
        log_print(f"{RISK_FILE} could not be written: {error}", 'WARN')


def _risk_from_file(entry):
    risk = entry.get('risk')
    if risk is None:
        return None
    risk = dict(risk)
    for key in _RISK_DAYS:
        risk[key] = pd.Timestamp(risk[key])
    return risk


def compute_risk(asset_type, symbol):
    """investment_risk() now, written into RISK_FILE -> (risk or None, note). note: '' with a class, RISK_NO_HISTORY
    or RISK_NO_SOURCE when there is none to compute (kept in the file, tried again at night), RISK_FAILED when
    Yahoo did not answer (nothing written: an older entry stays, and alarms do not try again for an hour)."""
    key = f"{asset_type}|{symbol.lower()}"
    entries = _risk_entries()
    ticker = symbol if asset_type == 'stock' else YAHOO_CRYPTO.get(symbol.lower())
    try:
        risk = investment_risk(asset_type, symbol)
    except Exception as error:   # extra information: never stops an alarm
        log_print(f"Investment risk of {symbol} not computed: {error}", level_of(error))
        risk = None
        if ticker:
            _long_errors.add(ticker)
    if risk is None and ticker and ticker in _long_errors:
        _risk_file['failed'][key] = time.time()
        return None, RISK_FAILED
    note = '' if risk else RISK_NO_HISTORY if ticker else RISK_NO_SOURCE
    stored = None
    if risk:
        stored = {name: (value.strftime('%Y-%m-%d') if name in _RISK_DAYS else value) for name, value in risk.items()}
    entries[key] = {'time': time.time(), 'risk': stored, 'note': note}
    _risk_file['failed'].pop(key, None)
    return risk, note


def stored_risk(asset_type, symbol, max_age_days=RISK_FILE_DAYS):
    """The investment risk of an asset from RISK_FILE -> (risk as investment_risk() or None, note for the line
    "Investment Risk: ..." without a class, '' with one). An entry that is missing or older than max_age_days is
    computed once and written; after a failed load "not available" for RISK_RETRY_SECONDS without a new try."""
    key = f"{asset_type}|{symbol.lower()}"
    entry = _risk_entries().get(key)
    if entry and time.time() - entry.get('time', 0) < max_age_days * 86400:
        return _risk_from_file(entry), entry.get('note', '')
    if time.time() - _risk_file['failed'].get(key, 0) < RISK_RETRY_SECONDS:
        return None, RISK_FAILED
    risk, note = compute_risk(asset_type, symbol)
    if note != RISK_FAILED:
        _save_risks()
    return risk, note


RISK_WAIT_NOTE = ('The night data of this asset is not loaded yet: CaSa loads five years of prices first, so this '
                  'can take about a minute longer.')


def risk_is_stored(asset_type, symbol, max_age_days=1):
    """True when RISK_FILE has an entry of the asset that is young enough, so stored_risk() loads nothing. Reads
    the file itself: the Telegram bot is another process than the one that writes it."""
    try:
        with open(RISK_FILE, encoding='utf-8') as file:
            entry = json.load(file).get(f"{asset_type}|{symbol.lower()}")
        return bool(entry) and time.time() - entry.get('time', 0) < max_age_days * 86400
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def update_risks(assets, pause=RISK_PAUSE):
    """Night job and first start: the investment risk of all `assets` [(type, symbol)] into RISK_FILE ->
    (number with a class, number without, number failed, seconds). Entries of assets that left assets.ini go."""
    started = time.time()
    entries = _risk_entries()
    counts = {'': 0, RISK_FAILED: 0}
    keys = set()
    for number, (asset_type, symbol) in enumerate(assets):
        keys.add(f"{asset_type}|{symbol.lower()}")
        if number and pause:
            time.sleep(pause)
        note = compute_risk(asset_type, symbol)[1]
        counts[note if note in counts else 'none'] = counts.get(note if note in counts else 'none', 0) + 1
    for key in [key for key in entries if key not in keys]:
        del entries[key]
    _save_risks()
    return counts[''], counts.get('none', 0), counts[RISK_FAILED], time.time() - started


def night_state(assets, since):
    """For /status: the night data (update_risks) of `assets` [(type, symbol)] -> (loaded, old, failed): the times of the
    entries written since `since`, the number of older ones and how many of these the last try could not load. An asset
    without an entry that was never tried is new: it is not counted, its data comes with the next night."""
    times = {key: entry['time'] for key, entry in _risk_entries().items()   # a damaged entry counts as missing
             if isinstance(entry, dict) and isinstance(entry.get('time'), (int, float))}
    loaded, old, failed = [], 0, 0
    for asset_type, symbol in assets:
        key = f"{asset_type}|{symbol.lower()}"
        when, tried = times.get(key, 0), key in _risk_file['failed']
        if when >= since:
            loaded.append(when)
        elif when or tried:
            old, failed = old + 1, failed + tried
    return loaded, old, failed


def quality_list_state(symbols):
    """For /status: how many stocks of the comparison list have figures that the night job keeps up to date (each about
    once a week, two days to spare)."""
    oldest = time.time() - (QUALITY_DAYS + 2) * 86400
    return sum((_quality_store().get(symbol.upper()) or {}).get('time', 0) >= oldest for symbol in symbols)


def risk_folded(risk, stress=False):
    """The last blocks of the folded part (Telegram HTML): the investment risk with the world market and the largest fall
    and, with stress=True (stocks in /analyse, plan and date alerts), the stress of the financial markets."""
    blocks = []
    if risk:
        text = '' if risk['factor'] is None else (
            f"The price fluctuates {risk['factor']:.1f} times as much as the world stock market. " if abs(risk['factor'] - 1) > 0.05
            else 'The price fluctuates about as much as the world stock market. ')
        blocks.append(f"<b>{glossary_link('Investment Risk: ' + risk['word'], 'investment-risk')}</b>\n"
                      + html.escape(f"{text}Its largest fall in {risk['years']:.0f} years was {abs(risk['fall']):.0f}%.", quote=False))
    facts = stress_facts() if stress else None
    if facts:
        word = stress_word(facts['lower']).replace(' stress', '')
        since = f"on most days since {facts['start']:%Y}"
        text = {'low': f'The financial markets are calmer than {since}', 'normal': 'The financial markets show no unusual stress',
                'raised': f'The financial markets show more stress than {since}',
                'high': f"The financial markets show more stress than on nine out of ten days since {facts['start']:%Y}"}[word]
        blocks.append(f"<b>Market stress: {word}</b>\n{text} (as of {facts['day']:%d/%m}).")
    return '\n\n'.join(blocks)


def with_folded(message, folded):
    """`folded` at the end of the folded explanation of a message (without one: below the message)."""
    close = '</blockquote>'
    if folded and close in message:
        start = message.index(close)
        return message[:start] + '\n\n' + folded + message[start:]
    return message + ('\n\n' + folded if folded else '')


def risk_prompt_text(risk):
    """The investment risk for the AI prompt."""
    if risk is None:
        return 'not available (no daily history of at least two years)'
    text = (f"class {risk['class']} of 7 ({risk['word']}) - CaSa's own class: the limits of the EU risk classes "
            f"(PRIIPs) applied to the volatility of the daily closes in EUR over the last {risk['years']:.1f} years, "
            f"not the official class of a product: {risk['volatility']:.0f} % a year")
    if risk.get('raw_class', risk['class']) != risk['class']:
        text += (f" (today's five years alone would give class {risk['raw_class']}; as in the EU rule a class changes "
                 f"only after four months in a row)")
    if risk['factor'] is not None:
        text += (f", {risk['factor']:.1f} times as volatile as {WORLD_MARKET_NAME}: {risk['world']:.0f} %"
                 if abs(risk['factor'] - 1) > 0.05 else f", about as volatile as {WORLD_MARKET_NAME}")
    text += (f"; largest fall {risk['fall']:.0f} % (from the high of {risk['high_day']:%d/%m/%Y} to "
             f"{risk['low_day']:%d/%m/%Y})")
    if risk['recent'] is not None:
        text += f"; last 20 days {risk['recent']:.1f} times its usual daily fluctuation of these years"
    return text


def risk_short(risk):
    """The investment risk in a few words for 'At a glance', e.g. '6/7 (high) · 3.6 times as volatile as the world
    stock market · largest fall in 5 years -66 %'; '' without it."""
    if risk is None:
        return ''
    parts = [f"{risk['class']}/7 ({risk['word']})"]
    if risk['factor'] is not None:
        parts.append(f"{risk['factor']:.1f} times as volatile as the world stock market"
                     if abs(risk['factor'] - 1) > 0.05 else 'about as volatile as the world stock market')
    parts.append(f"largest fall in {risk['years']:.0f} years {risk['fall']:.0f} %")
    return ' · '.join(parts)


def crypto_market_text(name, prices=None, bitcoin_prices=None):
    """One line for the AI prompt (crypto): Bitcoin dominance today and, for altcoins, the change against
    Bitcoin over 30 and 100 days (daily closes in EUR, above 0 = stronger than Bitcoin).
    A falling share of Bitcoin often comes with stronger altcoins, a rising one with weaker altcoins."""
    dominance = bitcoin_dominance()
    parts = [f"Bitcoin dominance {dominance:.1f} % of the whole crypto market value (CoinGecko, today's value only)"
             if dominance is not None else 'Bitcoin dominance not available']
    if prices is not None and bitcoin_prices is not None:
        own, btc = prices.dropna().to_numpy(float), bitcoin_prices.dropna().to_numpy(float)
        relative = [f"{days} days {((own[-1] / own[-1 - days]) / (btc[-1] / btc[-1 - days]) - 1) * 100:+.1f} %"
                    for days in (30, 100) if len(own) > days and len(btc) > days]
        if relative:
            parts.append(f"{name} vs. Bitcoin {', '.join(relative)} (above 0 = stronger than Bitcoin)")
    return '; '.join(parts)


def market_text(market, name='the stock'):
    """One line for the AI prompt: index, sector and the stock, 1 and 5 days, verdict."""
    if not market:
        return 'not available'
    parts = [f"{market['index']} 1 day {market['index_1d']:+.1f} %, 5 days {market['index_5d']:+.1f} %"]
    if market['sector']:
        parts.append(f"sector {market['sector']} 1 day {market['sector_1d']:+.1f} %, 5 days {market['sector_5d']:+.1f} %")
    parts.append(f"{name} 1 day {market['asset_1d']:+.1f} %, 5 days {market['asset_5d']:+.1f} %")
    stale = market.get('stale')   # the index is a day behind: say which day is compared
    head = (f"compared on {market['day']:%d/%m/%Y}, the latest day with a value of the index (later days of {name} "
            f"are not in this comparison): " if stale else '')
    return (head + '; '.join(parts) + f" – {'that day' if stale else 'today'} {market['verdict']}; relative strength "
            f"vs. the index higher than on {market['higher']:.0f} % of the last 100 days")


def market_prices(asset_type, symbol):
    """Leading market for the market phase: Bitcoin for crypto; for stocks the index of the company's home
    country (Nvidia listed in Frankfurt -> S&P 500), if unknown the index of the exchange."""
    if asset_type == 'crypto':
        df = get_crypto('bitcoin', {'vs_currency': 'eur', 'days': '260'})
        return 'Bitcoin (crypto leader)', None if df is None else df['Price']
    ticker, name = market_index(symbol)
    closes = index_closes(ticker)
    return name, None if closes is None else closes.tail(250)


SPLIT_CACHE_HOURS = 24
NO_SPLITS = pd.Series(dtype=float, index=pd.DatetimeIndex([]))   # comparable with a day
_splits = {}   # Yahoo symbol (lower case): (time loaded, Series of split ratios by ex-date)


def stock_splits(symbol):
    """Stock splits of a stock or ETF by ex-date (calendar day of the exchange): new shares per old share, e.g.
    10.0 for 10:1 (Nvidia 10/06/2024). Yahoo's prices and dividends are per today's share, so a trade before a
    split counts with its quantity x the ratio (cl.split_adjusted; ChatGPT review F10). From Yahoo once a day per
    symbol; empty when there was none. yfinance answers a lost connection with no splits: then the connection is
    checked and the splits are asked again in an hour."""
    key = symbol.lower()
    loaded, series = _splits.get(key, (0.0, None))
    if series is not None and time.time() - loaded < SPLIT_CACHE_HOURS * 3600:
        return series
    try:
        raw = yf.Ticker(symbol).get_splits(period='max')
        if len(raw) == 0 and not reachable(YAHOO_HOST):
            raise NoConnection('Yahoo not reachable')
        series = pd.Series(raw.to_numpy(float), index=local_days(raw.index)) if len(raw) else NO_SPLITS
        series = series[series > 0].groupby(level=0).prod()
        _splits[key] = (time.time(), series)
    except Exception as error:
        log_print(f"Yahoo {symbol}: stock splits not available, asked again in an hour ({error})", level_of(error))
        series = NO_SPLITS
        _splits[key] = (time.time() - (SPLIT_CACHE_HOURS - 1) * 3600, series)
    return series


def dividends_per_share(df):
    """Dividend per share in EUR by ex-date (calendar day of the exchange) from get_stock's daily data (column
    Dividend); an empty Series for crypto and for stocks without dividends."""
    if df is None or 'Dividend' not in df or 'Date' not in df:
        return pd.Series(dtype=float)
    paid = df[df['Dividend'].fillna(0) > 0]
    if paid.empty:
        return pd.Series(dtype=float)
    series = pd.Series(paid['Dividend'].to_numpy(float), index=local_days(paid['Date']))
    return series.groupby(level=0).sum()


def lot_dividends(lots, dividends, until, since=None):
    """Dividends in EUR of the open buys `lots` (df_buy_history: Date, Amount): for each buy the dividends with
    an ex-date after its buy day (who buys on the ex-date gets none) up to the day `until`, with `since` only
    those after that day. An estimate before tax: Yahoo's dividend per share x the shares."""
    if dividends is None or dividends.empty or lots is None or lots.empty:
        return 0.0
    total = 0.0
    for bought, amount in zip(pd.to_datetime(lots['Date']), lots['Amount']):
        start = pd.Timestamp(bought).normalize()
        if since is not None:
            start = max(start, since)
        total += float(amount) * float(dividends[(dividends.index > start) & (dividends.index <= until)].sum())
    return total


def position_balances(state, df, dividends=None):
    """Value, day P&L and total P&L of a position from its buys (state) and the prices df (Date, Price; the last
    row is the current price, the row before it the previous close). Units bought after the previous row's day
    count in yesterday's value with what they cost, not with yesterday's price: their day P&L is the move since
    the buy (ChatGPT review F05, 13/12/2026; before, a buy on a day that fell showed the whole fall of the day).
    dividends: dividend per share in EUR by ex-date (dividends_per_share), stocks only."""
    last_price, prev_price = float(df['Price'].iloc[-1]), float(df['Price'].iloc[-2])
    amount = float(getattr(state, 'amount_crypto_stock', 0) or 0)
    buy_balance = float(getattr(state, 'buy_balance_eur', 0) or 0)
    lots = state.df_buy_history
    new_amount = new_cost = 0.0
    state.dividends_eur = state.dividends_last_day = 0.0
    if 'Date' in df:
        before, last = local_days(df['Date'].iloc[-2:])
        if lots is not None and not lots.empty:
            new = pd.to_datetime(lots['Date']).dt.normalize() > before
            new_amount, new_cost = float(lots.loc[new, 'Amount'].sum()), float(lots.loc[new, 'Cost [€]'].sum())
        # The dividends of the shares you hold count as profit (total return, as in portfolio apps): on the
        # ex-date the price falls by about the dividend, which then does not show as a loss of the day.
        state.dividends_eur = lot_dividends(lots, dividends, last)
        state.dividends_last_day = lot_dividends(lots, dividends, last, since=before)
    state.current_balance_eur = amount * last_price
    state.yesterday_balance_eur = (amount - new_amount) * prev_price + new_cost
    state.current_profit = state.current_balance_eur - buy_balance + state.dividends_eur
    # yesterday: the units held then, with their cost
    state.yesterday_profit = (state.yesterday_balance_eur - buy_balance + state.dividends_eur
                              - state.dividends_last_day)
    old_cost = buy_balance - new_cost
    state.current_profit_pct = state.current_profit / buy_balance * 100 if buy_balance else 0.0
    state.yesterday_profit_pct = state.yesterday_profit / old_cost * 100 if old_cost > 0.005 else 0.0
    return state


def loss_crossed(before, now, limit):
    """The condition of the loss limit alarm, for a running day as for a day checked later: total P&L in % at the price
    before and now, both with the units held now (position_balances), so a buy or a sale alone never crosses the limit."""
    return now < limit <= before


def calc_state_fuctions(state, df, dividends=None, eur=None):
    # update balances and indicators into grouped state
    # dividends: dividend per share in EUR by ex-date (dividends_per_share), stocks only
    # eur: the same days in euro at each day's rate (stocks analysed on exchange_prices): position, profit, day change
    prices = eur if eur is not None and len(eur) >= 3 else df

    # Guard: need at least 3 rows for -1, -2, -3 indexing
    if df is None or df.empty or len(df) < 3:
        log_print("calc_state_fuctions: DataFrame too short, skipping calculations", 'WARN')
        return state

    # Safe reads of prices/emas
    try:
        last_price = float(prices['Price'].iloc[-1])
        prev_price = float(prices['Price'].iloc[-2])
        prev2_price = float(prices['Price'].iloc[-3])
    except Exception as e:
        log_print(f"calc_state_fuctions: Price read error: {e}", 'WARN')
        return state

    amount = float(getattr(state, 'amount_crypto_stock', 0) or 0)
    buy_balance = float(getattr(state, 'buy_balance_eur', 0) or 0)
    position_balances(state, prices, dividends)   # value, day and total P&L, dividends

    # price change pct (guard divide by zero)
    state.current_one_day_price_change_pct = (last_price - prev_price) / prev_price * 100 if prev_price else 0.0
    state.yesterday_one_day_price_change_pct = (prev_price - prev2_price) / prev2_price * 100 if prev2_price else 0.0

    # EMA diff pct (guard denom)
    def safe_pct(numer, denom):
        return (numer / denom * 100) if denom else 0.0

    state.current_EMA_diff_pct = safe_pct(df['Fast EMA'].iloc[-1] - df['Slow EMA'].iloc[-1], df['Slow EMA'].iloc[-1])
    state.yesterday_EMA_diff_pct = safe_pct(df['Fast EMA'].iloc[-2] - df['Slow EMA'].iloc[-2], df['Slow EMA'].iloc[-2])

    state.current_seven_days_slope_pct = seven_day_slope_pct(df, True)
    state.yesterday_seven_days_slope_pct = seven_day_slope_pct(df, False)

    state.amount_older_than_one_year = older_than_one_year(state.df_buy_history)

    if amount:
        state.amount_older_than_one_year_pct = state.amount_older_than_one_year / amount * 100
    else:
        state.amount_older_than_one_year_pct = 0.0

    # A watched asset needs no artificial buy of 1 EUR / 1 piece.
    state.watch_list = amount <= 0
    state.zero_line = buy_balance / amount if not state.watch_list else None

    return state
        

def live_state(state, df, live, dividends=None):
    """The position with the current price of a running day (finished_days): value, day and total P&L, and the day
    change against the last close (the loss limit is a price alarm). Everything else in the state stays that of the
    finished days."""
    if live is None or df is None or df.empty:
        return state
    close = float(df['Price'].iloc[-1])
    rows = pd.DataFrame({'Date': [df['Date'].iloc[-1], live['date']], 'Price': [close, live['price']]})
    position_balances(state, rows, dividends)
    state.yesterday_one_day_price_change_pct = getattr(state, 'current_one_day_price_change_pct', 0.0)
    state.current_one_day_price_change_pct = (live['price'] / close - 1) * 100 if close else 0.0
    return state


def bollinger_bands(df, column='Price', window=20, num_std=2):
    sma = df[column].rolling(window=window).mean()
    rstd = df[column].rolling(window=window).std()
    upper_band = sma + num_std * rstd
    lower_band = sma - num_std * rstd
    return sma, upper_band, lower_band


def ROC5(df, column='Price', window=7, basis='start'):
    """
    Calculate rolling slope percentage for a given column over a specified window.
    Returns a Series with the percentage change based on linear regression slope.
    basis 'start' (the price, "5-day trend line +X %"): the rise of the regression line relative to its start. A start
    at or below zero (only when the price rises to several times its level within the window) is measured relative to
    the mean instead, so that the sign stays the sign of the slope.
    basis 'mean' (the volume, VROC5): relative to the mean of the window. One day with a high volume pulls the start
    of the line to near or below zero: relative to the start [10, 10, 10, 10, 200] gave -543 % and [0, 0, 0, 0, 100]
    -400 % (data-quality review 20/12/2026); relative to the mean they are +317 % and +400 %.
    """
    if column not in df.columns:
        return pd.Series(index=df.index, dtype=float)
    
    if len(df) < window:
        return pd.Series(index=df.index, dtype=float)

    # Linear regression over every window at once (same result as linregress per window, about 50x faster):
    # x = 0 .. window-1, slope = sum((x - mean x) * y) / sum((x - mean x)^2), line through the mean
    y = df[column].to_numpy(float)
    x_centered = np.arange(window) - (window - 1) / 2
    windows = np.lib.stride_tricks.sliding_window_view(y, window)    # one row per window
    slope = windows @ x_centered / (x_centered ** 2).sum()           # a window with NaN gives NaN
    mean = windows.mean(axis=1)
    rise = slope * (window - 1)                                      # regression line from x = 0 to x = window-1
    y_start = mean - rise / 2                                        # regression line at x = 0
    with np.errstate(divide='ignore', invalid='ignore'):
        of_mean = np.where(mean > 0, rise / mean * 100, np.nan)
        slope_pct = of_mean if basis == 'mean' else np.where(y_start > 0, rise / y_start * 100, of_mean)

    rolling_slope = np.full(len(y), np.nan)
    rolling_slope[window - 1:] = slope_pct
    return pd.Series(rolling_slope, index=df.index)

def calculate_ma(df, column, window=20):
    if column not in df.columns:
        return pd.Series(index=df.index, dtype=float)
    return df[column].rolling(window=window).mean()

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


def calculate_rsi(df, window=14):
    """RSI as Wilder (1978) and TradingView: running averages of gains and losses (wilder_average). Until
    12/12/2026 CaSa used simple 14-day means (Cutler): a big day dropped out of the window after 14 days and the RSI
    jumped (Porsche 11/12: 67, 58, 64 against 55, 49, 50), and it differed from TradingView (64 against 50).
    Backtest before the switch: docs/dev/backtesting.md "RSI method"."""
    delta = df['Price'].diff()
    gain = delta.clip(lower=0)      # gains (positive changes)
    loss = -delta.clip(upper=0)     # losses (negative changes)
    avg_gain, avg_loss = wilder_average(gain, window), wilder_average(loss, window)
    rsi = 100 - (100 / (1 + avg_gain / avg_loss))
    # An unchanged price has a neutral RSI instead of 0/0 (= NaN).
    return rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def human_format(num, pos, step=None):
    """'55.4K'. step: the distance to the next mark of a scale - as many decimals as it needs, or marks look alike."""
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    decimals = 1
    if step:
        step /= 1000.0 ** magnitude
        while decimals < 12 and abs(step - round(step, decimals)) > step * 1e-6:
            decimals += 1
    return '%.*f%s' % (decimals, num, ['', 'K', 'M', 'B', 'T'][magnitude])

def human_format_euro(num, pos):
    return human_format(num, pos) + ' €'


def legend_euro(value, short=False):
    """A price in the legend of a chart. Below 10 € three digits that count (1.98 €, 0.0523 €), or zones look alike; from 10 €
    two decimals, with short=True (zones) as on the scale."""
    if 0 < value < 10:
        return f"{value:.{max(2, 2 - math.floor(math.log10(value)))}f} €"
    return human_format_euro(value, None) if short and value else format_euro(value)


def chart_currency(df):
    """(sign, units per euro) of the prices a chart shows: the currency of the exchange for a stock quoted outside
    the euro (its bars are exchange_prices: the exchange's prices at one rate, so the drawn line is the line of the
    exchange), else ('€', 1.0)."""
    currency = df.attrs.get('currency', 'EUR')
    if currency == 'EUR' or 'PriceNative' not in df or df.empty:
        return '€', 1.0
    per_euro = float(df['PriceNative'].iloc[-1]) / float(df['Price'].iloc[-1]) if df['Price'].iloc[-1] else 0.0
    if not per_euro > 0 or not np.isfinite(per_euro):
        return '€', 1.0
    sign = CURRENCY_SIGNS.get(currency, currency)
    return (sign if len(sign) == 1 else ' ' + sign), per_euro


VOLUME_ROWS = (40, 150)   # volume profile: rows between these, a row about a third of a typical bar's range
VALUE_AREA = 0.70         # share of the volume in the value area (TradingView, Market Profile)
HOURLY_DIR = 'hourly_bars'   # cache of hourly bars for the volume profile (in the data folder, private)
HOURLY_FRESH = 3600          # seconds: a younger cache file is used as it is
HOURLY_KEEP_DAYS = 760       # older hourly bars are dropped from the cache
HOURLY_DAYS = 260            # calendar days of hourly bars the profile needs: crypto 250 days, stocks a year
                             # of trading days (Yahoo: '1y'), as the long history of the zones
HOUR_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume']


def spread_volume(low, high, volume, edges):
    """Volume per price row: each bar's volume spread evenly from its low to its high, a bar without range all at
    its price. Volume outside the edges is left out."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    volume = np.nan_to_num(np.asarray(volume, float))
    width = high - low
    total = np.zeros(len(edges) - 1)
    for start in range(0, len(low), 1000):   # in parts of 1000 bars: little memory also for 6000 hourly bars
        part = slice(start, start + 1000)
        overlap = np.clip(np.minimum(edges[1:], high[part, None]) - np.maximum(edges[:-1], low[part, None]), 0, None)
        share = np.divide(overlap, width[part, None], out=np.zeros_like(overlap), where=width[part, None] > 0)
        total += (volume[part, None] * share).sum(axis=0)
    flat = ~(width > 0)
    return total + np.histogram(low[flat], bins=edges, weights=volume[flat])[0]


def profile_rows(low, high, lower, upper):
    """Rows of the volume profile the data can carry: a row about a third of a bar's typical (median) range, between
    40 and 150. Measured 20/12/2026 (SAP, Microsoft, Nestle, VWCE, Bitcoin): daily bars match a profile from hourly
    bars at 24 rows (0.98) but less at 100-150 rows (0.95, worst 0.80): finer rows from daily bars show peaks that
    are not there; hourly bars match 5-minute bars at 100-150 rows (0.98)."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    middle = (low + high) / 2
    known = np.isfinite(low) & np.isfinite(high) & (middle > 0)
    typical = float(np.median((high[known] - low[known]) / middle[known])) if known.any() else 0.0
    centre = (lower + upper) / 2
    if not typical > 0 or not centre > 0 or not upper > lower:
        return VOLUME_ROWS[0]
    return int(np.clip(np.ceil((upper - lower) / (typical / 3 * centre)), *VOLUME_ROWS))


def value_area(profile, share=VALUE_AREA):
    """(POC row, lowest row, highest row) of the value area: from the row with the most volume (point of control)
    the larger of the two neighbouring rows is added until the area holds 70 % of the volume (as TradingView; a tie
    goes to the row above)."""
    profile = np.asarray(profile, float)
    poc = int(np.argmax(profile))
    low = high = poc
    total, inside = profile.sum(), profile[poc]
    while inside < share * total and (low > 0 or high < len(profile) - 1):
        up = profile[high + 1] if high < len(profile) - 1 else -1.0
        down = profile[low - 1] if low > 0 else -1.0
        if up >= down:
            high += 1
            inside += up
        else:
            low -= 1
            inside += down
    return poc, low, high


def _yahoo_hourly(symbol, period='1y'):
    """Yahoo's hourly bars of the period (a year: about 250 trading days; a month to add to the cache) in the
    currency of the exchange (pence as pounds, as PriceNative)."""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period=period, interval='1h', auto_adjust=False, timeout=20)
    if hist is None or hist.empty:
        return None
    unit = 0.01 if ticker.get_history_metadata().get('currency') in ('GBp', 'GBX') else 1.0
    index = pd.DatetimeIndex(hist.index)
    utc = index.tz_convert('UTC').tz_localize(None) if index.tz is not None else index
    return pd.DataFrame({'Time': utc, 'Day': index.strftime('%Y-%m-%d'),   # Day: the exchange's own date
                         'High': hist['High'].to_numpy(float) * unit, 'Low': hist['Low'].to_numpy(float) * unit,
                         'Close': hist['Close'].to_numpy(float) * unit,
                         'Volume': hist['Volume'].fillna(0).to_numpy(float)}).dropna(subset=['High', 'Low'])


def _binance_hourly(coin, cached):
    """Binance's public hourly candles of the coin's pair (free, no key, 1000 per request), from the last cached hour
    on; the last 260 days when the cache is missing or starts later (a cache of 0.1.23 holds 150 days). Day is the
    UTC date, as CoinGecko's daily values."""
    pair = _binance_pair(coin)
    if pair is None:
        return None
    needed = pd.Timestamp.now(tz='UTC').tz_localize(None) - pd.Timedelta(days=HOURLY_DAYS)
    if cached is not None and not cached.empty and pd.Timestamp(cached['Time'].min()) <= needed + pd.Timedelta(days=10):
        start = int(pd.Timestamp(cached['Time'].max()).tz_localize('UTC').value // 10**6)
    else:
        start = int(needed.tz_localize('UTC').value // 10**6)
    rows = []
    for _ in range(7):   # at most 7000 hours (291 days)
        response = requests.get('https://api.binance.com/api/v3/klines', timeout=20,
                                params={'symbol': pair, 'interval': '1h', 'startTime': start, 'limit': 1000})
        response.raise_for_status()
        batch = response.json()
        rows += batch
        if len(batch) < 1000:
            break
        start = int(batch[-1][0]) + 3_600_000
    if not rows:
        return None
    candles = pd.DataFrame([row[:6] for row in rows], columns=['Open time', 'Open', 'High', 'Low', 'Close', 'Volume'])
    times = pd.to_datetime(candles['Open time'].astype('int64'), unit='ms')
    return pd.DataFrame({'Time': times, 'Day': times.dt.strftime('%Y-%m-%d'),
                         'High': candles['High'].astype(float), 'Low': candles['Low'].astype(float),
                         'Close': candles['Close'].astype(float), 'Volume': candles['Volume'].astype(float)})


def hourly_bars(asset_type, symbol):
    """Hourly bars (Time in UTC, Day, High, Low, Close, Volume) in the currency of their source, for the volume
    profile: stocks from Yahoo (a year, then the last month to add), crypto from Binance's candles of the coin's
    pair (260 days). Kept in hourly_bars/ in the data folder: a file younger than an hour is used as it is, otherwise
    the new bars are added (bars older than 760 days dropped). None without bars: the chart then spreads each day over
    its daily range."""
    path = os.path.join(HOURLY_DIR, re.sub(r'[^A-Za-z0-9._-]', '_', f"{asset_type}_{symbol}") + '.csv')
    cached = None
    if os.path.exists(path):
        try:
            cached = pd.read_csv(path, parse_dates=['Time'], dtype={'Day': str})
        except (OSError, ValueError) as error:
            log_print(f"{symbol}: hourly bars of the cache unreadable ({str(error).strip()[:120]})", 'WARN')
        if cached is not None and time.time() - os.path.getmtime(path) < HOURLY_FRESH:
            return cached
    try:
        if asset_type == 'stock':   # a month is enough when the cache holds the year and is at most 25 days old
            now = pd.Timestamp.now(tz='UTC').tz_localize(None)
            full_year = (cached is not None and not cached.empty
                         and pd.Timestamp(cached['Time'].min()) <= now - pd.Timedelta(days=HOURLY_DAYS + 95)
                         and pd.Timestamp(cached['Time'].max()) >= now - pd.Timedelta(days=25))
            new = _yahoo_hourly(symbol, '1mo' if full_year else '1y')
        else:
            new = _binance_hourly(symbol, cached)
    except Exception as error:
        log_print(f"{symbol}: no hourly bars for the volume profile ({str(error).strip()[:120]})", level_of(error))
        return cached
    if new is None or new.empty:
        return cached
    bars = new if cached is None or cached.empty else pd.concat([cached, new], ignore_index=True)
    bars = bars.drop_duplicates('Time', keep='last').sort_values('Time')
    bars = bars[bars['Time'] >= bars['Time'].max() - pd.Timedelta(days=HOURLY_KEEP_DAYS)].reset_index(drop=True)
    try:
        os.makedirs(HOURLY_DIR, exist_ok=True)
        bars.to_csv(path, index=False)
    except OSError as error:
        log_print(f"{symbol}: hourly bars not saved ({str(error).strip()[:120]})", 'WARN')
    return bars


def _klines(pair, limit):
    """The newest hourly candles of a Binance pair: Open, High, Low, Close, Volume by their start (UTC)."""
    response = requests.get('https://api.binance.com/api/v3/klines', timeout=20,
                            params={'symbol': pair, 'interval': '1h', 'limit': limit})
    response.raise_for_status()
    rows = [[float(value) for value in row[:6]] for row in response.json()]
    table = pd.DataFrame(rows, columns=['Time', *HOUR_COLUMNS])
    return table.set_index(pd.to_datetime(table.pop('Time').astype('int64'), unit='ms'))


def crypto_candles(prices, symbol):
    """The hourly prices of a coin (CoinGecko, get_API_data('100h')) as Binance's candles in euro, with PriceOpen, PriceHigh
    and PriceLow, for the hourly chart; a pair in dollars at the EUR/USD rate of the same hour. Without a pair, without an
    answer or with a price more than 10 % off CoinGecko's (another coin) the prices stay as they are: the chart is a line."""
    try:
        pair = _binance_pair(symbol)
        if pair is None or not pair.endswith(('EUR', 'USDT', 'USDC', 'USD')):
            return prices
        candles = _klines(pair, len(prices))
        if not pair.endswith('EUR'):
            rate = _klines('EURUSDT', len(prices) + 1)['Close'].reindex(candles.index, method='nearest')
            candles[HOUR_COLUMNS[:4]] = candles[HOUR_COLUMNS[:4]].div(rate, axis=0)
        if candles.empty or not abs(candles['Close'].iloc[-1] / float(prices['Price'].iloc[-1]) - 1) <= 0.1:
            log_print(f"Binance {pair}: the price does not fit CoinGecko's {symbol}, the hourly chart is a line", 'WARN')
            return prices
    except Exception as error:   # the chart is still possible, with one price per hour
        log_print(f"Binance {symbol}: no hourly candles ({str(error).strip()[:120]})", level_of(error))
        return prices
    return pd.DataFrame({'Date': candles.index, 'Price': candles['Close'].to_numpy(), 'PriceOpen': candles['Open'].to_numpy(),
                         'PriceHigh': candles['High'].to_numpy(), 'PriceLow': candles['Low'].to_numpy(),
                         'Volume': candles['Volume'].to_numpy()})


def alarm_candles(df, symbol):
    """The chart of an hourly message (crypto) with candles: the same prices, plus PriceOpen, PriceHigh and PriceLow of
    Binance's candle of each hour at the level of CoinGecko's prices. Only for the picture: the figures, the zones and the
    alarms stay on CoinGecko's prices. df itself (a line) when fewer than 80 % of the hours have a candle."""
    candles = crypto_candles(df, symbol)
    if 'PriceOpen' not in candles:
        return df
    candles = candles.drop_duplicates('Date').set_index('Date')
    # CoinGecko's price of 12:00 is the close of the candle from 11:00 to 12:00
    hours = (pd.to_datetime(df['Date']) - pd.Timedelta(minutes=5)).dt.floor('h')
    matched = candles.reindex(hours.to_numpy())
    price = df['Price'].to_numpy(float)
    known = matched['Price'].notna().to_numpy()
    if known.mean() < 0.8:
        return df
    level = float(np.median(price[known] / matched['Price'].to_numpy()[known]))
    out = df.copy()
    out['PriceOpen'] = np.where(known, matched['PriceOpen'].to_numpy() * level, price)
    out['PriceHigh'] = np.fmax(np.fmax(matched['PriceHigh'].to_numpy() * level, price), out['PriceOpen'])
    out['PriceLow'] = np.fmin(np.fmin(matched['PriceLow'].to_numpy() * level, price), out['PriceOpen'])
    return out


def draw_candles(ax, x, df):
    """One candle per value instead of the price line: green = closed at or above its opening, red = below; the thin line from
    the lowest to the highest price."""
    c = style.colours()
    opening, close = df['PriceOpen'].to_numpy(float), df['Price'].to_numpy(float)
    colors = [c.up if up else c.down for up in close >= opening]
    bottom, top = ax.get_ylim()
    ax.vlines(x, df['PriceLow'], df['PriceHigh'], color=colors, linewidth=style.LINE.rule, zorder=3)
    # an hour that closed where it opened stays visible as a short dash
    ax.bar(x, np.maximum(np.abs(close - opening), (top - bottom) * 0.002), bottom=np.minimum(opening, close), width=0.7,
           color=colors, linewidth=0, zorder=3)
    ax.set_ylim(bottom, top)


def chart_volume_bars(df, asset_type, symbol, data_type):
    """The hourly bars of the shown values for the chart's volume profile, in the chart's prices: Low, High, Volume,
    Day. Stocks (daily charts): Yahoo's hourly bars with the day's factor of the chart (its price / the price of the
    exchange), each day scaled to the day's full volume - Yahoo's hourly bars miss the opening and closing auctions
    (SAP about half of the day's volume, Oracle 86 %, 20/12/2026). Crypto: Binance's hourly candles with CoinGecko's
    price / Binance's close (daily charts per UTC day, scaled to CoinGecko's volume of the day; hourly charts one
    factor for all and Binance's own volume - CoinGecko's hourly volume is a rolling 24-hour sum); a day more than
    10 % off is left out (another coin). Hourly stock charts: None (their own bars have high and low). None without
    hourly bars: the profile then uses the daily ranges."""
    if (asset_type == 'stock' and data_type != '100d') or asset_type not in ('stock', 'crypto') or df is None \
            or df.empty or 'Date' not in df:
        return None
    bars = hourly_bars(asset_type, symbol)
    if bars is None or bars.empty:
        return None
    bars = bars.dropna(subset=['High', 'Low', 'Close'])
    dates = pd.to_datetime(df['Date'])
    days = pd.Series(dates.dt.strftime('%Y-%m-%d').to_numpy(), index=df.index)
    if data_type == '100h':
        start, end = dates.min() - pd.Timedelta(hours=1), dates.max()
        times = pd.to_datetime(bars['Time'])
        if dates.dt.tz is not None:
            start, end = start.tz_convert('UTC').tz_localize(None), end.tz_convert('UTC').tz_localize(None)
        bars = bars[(times >= start) & (times <= end)]
        if bars.empty:
            return None
        hours = dates.dt.tz_convert('UTC').dt.tz_localize(None) if dates.dt.tz is not None else dates
        closes = bars.set_index(pd.to_datetime(bars['Time']).dt.floor('h'))['Close']
        closes = closes[~closes.index.duplicated(keep='last')]
        matched = closes.reindex(hours.dt.floor('h').to_numpy()).to_numpy()
        factor = df['Price'].to_numpy(float) / matched
        factor = factor[np.isfinite(factor)]
        if not len(factor) or not 0.6 < np.median(factor) < 1.4:
            return None
        middle = float(np.median(factor))
        return pd.DataFrame({'Low': bars['Low'].to_numpy() * middle, 'High': bars['High'].to_numpy() * middle,
                             'Volume': bars['Volume'].to_numpy(float), 'Day': bars['Day'].to_numpy()})
    bars = bars[bars['Day'].isin(set(days))]
    if bars.empty:
        return None
    if asset_type == 'stock':
        if 'PriceNative' not in df:
            return None
        factors = (df['Price'] / df['PriceNative']).groupby(days).last()
    else:
        closes = bars.groupby('Day')['Close'].last()
        factors = df['Price'].groupby(days).last() / closes.reindex(df['Price'].groupby(days).last().index)
        middle = np.nanmedian(factors.to_numpy(float)) if factors.notna().any() else np.nan
        if not 0.6 < middle < 1.4:
            log_print(f"Binance {symbol}: the price does not fit CoinGecko's, the volume profile uses the daily "
                      f"ranges", 'WARN')
            return None
        factors = factors[(factors / middle - 1).abs() <= 0.1]
    factor = bars['Day'].map(factors).to_numpy(float)
    day_volume = df['Volume'].groupby(days).sum() if 'Volume' in df else None
    bar_sum = bars.groupby('Day')['Volume'].transform('sum').to_numpy(float)
    full = bars['Day'].map(day_volume).to_numpy(float) if day_volume is not None else bar_sum
    weight = np.divide(full, bar_sum, out=np.zeros_like(bar_sum), where=bar_sum > 0)
    keep = np.isfinite(factor) & (bar_sum > 0) & np.isfinite(weight)
    if not keep.any():
        return None
    return pd.DataFrame({'Low': bars['Low'].to_numpy()[keep] * factor[keep],
                         'High': bars['High'].to_numpy()[keep] * factor[keep],
                         'Volume': bars['Volume'].to_numpy(float)[keep] * weight[keep],
                         'Day': bars['Day'].to_numpy()[keep]})


def volume_profile(df, edges, keep=None):
    """Volume per price row (like TradingView's volume profile): each day's volume spread evenly over the
    prices it traded at, from the day's low to its high (stocks: PriceHigh/PriceLow; crypto: ProfileHigh/
    ProfileLow from Binance, crypto_day_range); without them from the previous close to the close. Volume outside
    the edges is left out. keep: the days to count (the others have hourly bars), their previous close from df.
    The closing price alone (until 12/12/2026) put a whole day into one row: about 4 days per row looked random
    next to TradingView (Snowflake, 100 days: 6 of 24 rows empty, similarity to hourly bars 0.81, now 0.98)."""
    price = df['Price'].to_numpy(float)
    volume = df['Volume'].to_numpy(float)
    if keep is not None:
        volume = np.where(keep, volume, 0.0)
    previous = np.concatenate((price[:1], price[:-1]))
    low, high = np.minimum(price, previous), np.maximum(price, previous)
    for high_column, low_column in (('PriceHigh', 'PriceLow'), ('ProfileHigh', 'ProfileLow')):
        if high_column in df and low_column in df:
            day_high, day_low = df[high_column].to_numpy(float), df[low_column].to_numpy(float)
            known = np.isfinite(day_high) & np.isfinite(day_low)
            low = np.where(known, np.minimum(day_low, price), low)
            high = np.where(known, np.maximum(day_high, price), high)
    return spread_volume(low, high, volume, edges)   # no range (e.g. the first day): all at the price


def span_title(shown, data_type, sr_zones=None, profile_df=None, profile=None, currency=None):
    """The time spans of a chart in words, for the line below it (short, the user's wish 20/12/2026): the shown
    values, the history of the zones (profile_df, the long history they come from; without it LONG_HISTORY) and of
    the volume profile (profile: its number of values), equal spans named together - '100 day chart, 250 day zones
    and volume profile', '250 day chart, zones and volume profile'. currency: the currency of a chart in the prices
    of a foreign exchange (chart_currency), named after the chart - '100 day chart in USD, ...'; None for a chart in
    euro."""
    unit = 'hour' if data_type == '100h' else 'day'
    spans = {'chart': shown}
    if sr_zones and any(sr_zones):
        spans['zones'] = (len(profile_df) if profile_df is not None and not profile_df.empty
                          else LONG_HISTORY.get(data_type, shown))
    if profile:
        spans['volume profile'] = profile
    groups = {}
    for name, span in spans.items():
        groups.setdefault(span, []).append(name)

    def together(names):
        return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]
    parts = [f"{span} {unit} {together(names)}" for span, names in groups.items()]   # the chart's group first
    if currency:
        parts[0] += f" in {currency}"
    return ', '.join(parts)


# per phase: colour of the text, light colour of the background, text
PHASE_STYLES = {'rising': ('up', 'rising', '\u2197 Rising'), 'falling': ('down', 'falling', '\u2198 Falling'),
                'sideways': ('ink', 'sideways', '\u2192 Sideways')}
PHASE_BAND_HEIGHT = 0.05   # of the chart's height (0.075 with the dark lower edge until 0.1.34)


def draw_phases(fig, ax1, df, history):
    """Beta (config.ini [beta] phases): one flat band above the price, the phases side by side without gaps, each
    as wide as its days, with a light background colour, an arrow and the name, the change of a rise or fall of 22
    days or more (the user's design of 20/12/2026: flatter and calmer, no dark lower edge, no rounded ends).
    A text that is wider than its phase is shortened: without the change, then the arrow alone, then nothing (the
    1-year chart has many narrow phases). No words beside it (the user, 28/12/2026); the help page explains it as beta.
    history: the long history of the chart ending on its last day (the phases need 250 days); nothing is drawn
    without it or without a daily range."""
    if history is None or history.empty or pd.Timestamp(history['Date'].iloc[-1]) != pd.Timestamp(df['Date'].iloc[-1]):
        return
    found = phases.chart_phases(history, len(df))
    if not found:
        return
    from matplotlib.patches import Rectangle
    band = ax1.inset_axes([0, 1.02, 1, PHASE_BAND_HEIGHT], sharex=ax1, label='phases')
    band.set_ylim(0, 1)
    band.axis('off')
    box = ax1.get_position()
    x_left, x_right = ax1.get_xlim()
    closes = df['Price'].to_numpy(float)
    renderer = fig.canvas.get_renderer()
    per_day = box.width * fig.get_figwidth() * fig.dpi / (x_right - x_left)      # pixels of one day in the band
    for first, last, label in found:
        line, fill, name = PHASE_STYLES[label]
        line, fill = getattr(style.colours(), line), getattr(style.colours(), fill)
        # no edge around a phase; a thin grey line where one ends and the next begins (the user, 20/12/2026: the
        # light colours alone did not show the ends well)
        if first != found[0][0]:
            band.plot([first - 0.5, first - 0.5], [0, 1], color=style.colours().muted, linewidth=style.LINE.grid, solid_capstyle='butt', zorder=3)
        band.add_patch(Rectangle((first - 0.5, 0), last - first + 1, 1, facecolor=fill, edgecolor='none', linewidth=0))
        days = last - first + 1
        texts = [name, name.split()[0], '']                      # longest first: the first that fits is shown
        if label in ('rising', 'falling') and days >= 22:
            texts.insert(0, f"{name} \u00b7 {(closes[last] / closes[first] - 1) * 100:+.0f}%".replace('-', '\u2212'))
        shown = band.text((first + last) / 2, 0.47, '', ha='center', va='center', fontsize=style.SIZE.note, color=line,
                          clip_on=True)
        for text in texts:
            shown.set_text(text)
            if not text or shown.get_window_extent(renderer).width <= days * per_day - 4:
                break


def split_at_level(x, values, level):
    """A line in two parts for two colours -> (x, the values at or above the level, the values at or below it):
    with a point on the level wherever the line crosses it, and NaN (a gap) where the other part runs."""
    x, values = np.asarray(x, dtype=float), np.asarray(values, dtype=float)
    xs, ys = [], []
    for i in range(len(x)):
        if i and (values[i - 1] - level) * (values[i] - level) < 0:
            share = (level - values[i - 1]) / (values[i] - values[i - 1])
            xs.append(x[i - 1] + share * (x[i] - x[i - 1]))
            ys.append(level)
        xs.append(x[i])
        ys.append(values[i])
    ys = np.array(ys)
    return np.array(xs), np.where(ys >= level, ys, np.nan), np.where(ys <= level, ys, np.nan)


def usual_volume(volume):
    """The usual volume of the shown days: their median (half of the days had more, half less), so a single record
    day hardly moves it. Days without a volume are left out; None when no day has one."""
    values = pd.to_numeric(volume, errors='coerce').to_numpy(float)
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if len(values) else None


def volume_ticks(highest):
    """Marks of the volume axis as multiples of the usual volume, 0 first: 1x, 2x, 3x ..., in larger steps for a
    high record day (at most four marks above 0)."""
    step = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if highest / s < 5), None)
    if step is None:
        step = 10 ** math.ceil(math.log10(highest / 4))
    return [step * i for i in range(int(highest // step) + 1)] if highest >= step else [0, step]


def plot_and_save(df, symbol, data_type, zero_line=None, sr_zones=None, pattern=None, volume_bars=None,
                  profile_df=None, phase_df=None, candles=False, asset_name='', sources=()):
    """The chart of the shown values. asset_name: for the line below the chart, as in assets.ini. candles: with candles instead of the price line (needs PriceOpen, PriceHigh, PriceLow). profile_df: the long history the volume profile counts (250 days / 450
    hours, the values of the zones; None = the shown values); volume_bars: its hourly bars (chart_volume_bars).
    sources: keys of data_sources.SOURCES for the last line of the picture."""
    if privacy_telegram:   # [privacy] telegram: no average cost in the chart, drawn as for a watched asset
        zero_line = None
    if df is None or df.empty:
        raise ValueError("No chart possible without price data.")
    c = style.colours()
    if df is not None and not df.empty:
    #----------Create
        fig, (ax1, ax3) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
        ax2 = ax1.twinx()
        ax3.set_facecolor(c.canvas)
        #fig.patch.set_alpha(0)
        # Running number instead of calendar date: weekends and nights without trading
        # create no gaps, every bar has the same width.
        x = pd.Series(np.arange(len(df)), index=df.index)
        dates = pd.to_datetime(df['Date']).reset_index(drop=True)

    #-----------Background
        df_min, df_max = df['Price'].min(), df['Price'].max()
        if zero_line is not None and zero_line != 0:
            # no line at the buy price (the user's design of 21/12/2026): the price line changes its colour there
            # and the left axis has its 0 % mark
            ax1.set_facecolor(c.canvas)
            df['Percentage Deviation'] = df['Price']/zero_line * 100 - 100
        else:
            ax1.set_facecolor(c.surface)
            mean_price = df['Price'].mean()
            df['Percentage Deviation'] = df['Price']/mean_price * 100 - 100

    #---------Axis set-up
        from matplotlib.ticker import MaxNLocator
        # Tick at the first value of each new day (100h) or month (100d).
        period = dates.dt.strftime('%Y-%m-%d' if data_type=='100h' else '%Y-%m')
        ticks = [i for i in range(1, len(dates)) if period.iloc[i] != period.iloc[i-1]]
        # With many ticks (e.g. hourly stock values) label only every second one,
        # otherwise the dates overlap. All vertical lines are kept.
        labeled = set(ticks[::2]) if len(ticks) > 8 else set(ticks)
        for ax in [ax1, ax2, ax3]:
            #ax1.set_title('100 Hours' if data_type=='100h' else '100 Days', fontsize=style.SIZE.title)
            ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda value, pos: dates.iloc[int(round(value))].strftime('%b %d') if int(round(value)) in labeled else ''))
            ax.grid(False)   # no vertical lines at the date marks (the user's design of 21/12/2026)
            ax.spines['top'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
            #ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax3.grid(False)  # volume bars are easier to see without vertical lines

        ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
        def pct_text(value, pos=None):   # written like the zone labels: +10%, -2.5%, 0%
            if abs(value) < 1e-9:
                return '0%'
            return minus(f"{value:+.0f}%" if abs(value - round(value)) < 1e-6 else f"{value:+.1f}%")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(pct_text))
        # Show the percentage axis on the left, hide the price axis.
        ax2.yaxis.tick_left()
        ax1.tick_params(axis='y', left=False, labelleft=False)
        ax3.yaxis.set_major_formatter(mticker.FuncFormatter(human_format))
        
    #--------------Drawing
        ax1.fill_between(
            x,
            df['BB_Lower'], 
            df['BB_Upper'], 
            color=c.band,
            alpha=style.ALPHA.band, 
            linewidth=0,
            label='Bollinger range'
        )
        # the two bands as thin solid grey lines over a lighter fill (the user's design of 20/12/2026): the range
        # stays visible without competing with the price line
        for column in ('BB_Upper', 'BB_Lower'):
            ax1.plot(x, df[column], color=c.band_edge, linewidth=style.LINE.rule, linestyle='-', zorder=1.5)
        # Include the price, otherwise a breakout from the band is cut off.
        lower = min(df['BB_Lower'].min(), df['Price'].min())
        upper = max(df['BB_Upper'].max(), df['Price'].max())
        if candles:
            lower, upper = min(lower, df['PriceLow'].min()), max(upper, df['PriceHigh'].max())
        if lower == upper:
            padding = max(abs(lower) * 0.01, 0.01)
            lower, upper = lower - padding, upper + padding
        ax1.set_ylim(lower, upper)

        # Keep 20% of the width free on the right so that the volume profile does not cover the price.
        vp_share = 0.2
        ax1.set_xlim(-1, -1 + (len(df) + 1) / (1 - vp_share - 0.02))

        # Volume profile: volume per price row over the long history (profile_df: 250 days / 450 hours, the values
        # the zones R1/S1 come from), drawn only inside the shown price range - TradingView's "fixed range" over
        # 250 days, cut to the chart (the user's wish 20/12/2026: the profile fits the zones). On the right in the
        # background, the longest shown row 18 % of the chart width. Daily charts from hourly bars (volume_bars,
        # chart_volume_bars), days without them over their daily range (no label for that since 20/12/2026, the
        # user's wish). Rows: as many as the data carry (profile_rows, 40-150 over the shown range, the same height
        # beyond it). Grey, the value area (70 % of the volume) a little darker; the row with the most volume (POC) is
        # the longest row, without a line or label (the user's wish 20/12/2026: no POC marks in the chart).
        sign, per_unit = chart_currency(df)   # the currency of the axis: euro, or the exchange's for a foreign stock
        source = profile_df if profile_df is not None and not profile_df.empty and 'Volume' in profile_df else df
        if 'Volume' in source.columns:
            days = (pd.to_datetime(source['Date']).dt.strftime('%Y-%m-%d') if 'Date' in source
                    else pd.Series('', index=source.index))
            hourly = volume_bars is not None and len(volume_bars) > 0
            covered = days.isin(set(volume_bars['Day'])).to_numpy() if hourly else np.zeros(len(source), bool)
            if hourly and data_type == '100h':
                covered = np.ones(len(source), bool)   # hourly crypto: Binance's bars only (CoinGecko: 24-hour volume)
            estimated = covered.mean() < 0.8 and (data_type == '100d' or 'PriceHigh' not in source)   # hourly stocks
            own = [(h, l) for h, l in (('PriceHigh', 'PriceLow'), ('ProfileHigh', 'ProfileLow'))
                   if h in source and l in source]
            if hourly and not estimated:
                row_low, row_high = volume_bars['Low'], volume_bars['High']
            else:
                previous = source['Price'].shift(1).bfill()
                row_low = source[own[0][1]] if own else np.minimum(source['Price'], previous)
                row_high = source[own[0][0]] if own else np.maximum(source['Price'], previous)
            rows = profile_rows(row_low, row_high, lower, upper)
            step = (upper - lower) / rows
            prices = np.concatenate([np.asarray(values, float) for values in (row_low, row_high, source['Price'])])
            prices = prices[np.isfinite(prices)]
            # rows of the same height below and above the shown range (at most 4 times its rows on each side)
            below = int(np.clip(np.ceil((lower - prices.min()) / step - 1e-9), 0, 4 * rows)) if len(prices) else 0
            above = int(np.clip(np.ceil((prices.max() - upper) / step - 1e-9), 0, 4 * rows)) if len(prices) else 0
            edges = lower + step * np.arange(-below, rows + above + 1)
            profile = volume_profile(source, edges, keep=~covered)
            if hourly:
                profile = profile + spread_volume(volume_bars['Low'], volume_bars['High'], volume_bars['Volume'], edges)
            shown = slice(below, below + rows)   # the rows of the shown price range
            if profile.max() > 0 and profile[shown].max() > 0:
                trans = mtransforms.blended_transform_factory(ax1.transAxes, ax1.transData)
                _, va_low, va_high = value_area(profile)
                widths = profile[shown] / profile[shown].max() * 0.18      # longest shown row 18 % of the width
                vp_colors = [c.value_area if va_low <= i <= va_high else c.profile for i in range(below, below + rows)]
                ax1.barh(edges[below:below + rows], widths, height=np.diff(edges[below:below + rows + 1]),
                         left=1 - widths, align='edge',  # no gaps, no edges
                         color=vp_colors, alpha=style.ALPHA.profile, linewidth=0, transform=trans, zorder=0)
        # The time spans below the name of the asset (the user's wish 20/12/2026, short): the shown line, and the zones and the
        # volume profile when they come from a longer history, e.g. "100 day chart in USD, 250 day zones and volume
        # profile"; a stock quoted outside the euro: the currency of the prices (axis and line), the euro in the legend
        # the logo and the name of the asset above, the sources below follow at the end (style.chart_frame; the user, 28/12/2026)
        spans = span_title(len(df), data_type, sr_zones, profile_df, len(source) if 'Volume' in source else None,
                           df.attrs.get('currency') if per_unit != 1.0 else None)
        # absolute prices on the right, next to the volume profile (the percentages stay on the left): in euro, a
        # stock quoted outside the euro in the currency of its exchange (the euro values are in the legend)
        ax1.tick_params(axis='y', right=True, labelright=True, labelsize=style.SIZE.chart, labelcolor=c.muted, length=2,
                        color=c.muted)
        if per_unit == 1.0:
            ax1.yaxis.set_major_locator(MaxNLocator(nbins=5))
        else:   # round prices of the exchange (e.g. 100 $, 120 $)
            ticks = MaxNLocator(nbins=5).tick_values(lower * per_unit, upper * per_unit)
            ax1.set_yticks([tick / per_unit for tick in ticks if lower <= tick / per_unit <= upper])

        def price_mark(value, pos):
            marks = np.asarray(ax1.yaxis.get_majorticklocs()) * per_unit
            step = float(np.diff(marks).min()) if len(marks) > 1 else None
            return minus(human_format(value * per_unit, pos, step)) + ' ' + sign
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(price_mark))

        # Support/resistance: a light band across the chart (the zone's core), the number (R1/S1) as a tag
        # outside the chart next to the percentage axis, details in the legend at the bottom right; R2/S2 thin lines.
        # Current price: the values in the legend (first line "A"), on the axis only a short black tag "A",
        # so that the chart keeps its width
        price_now = df['Price'].iloc[-1]
        native_now = native_text(df, price_now)   # e.g. "318.40 $" for a US stock
        # the percentages stand left of the tags A, R1 and S1, the legend only has the prices (the price in the
        # asset's own currency on a second line: the legend stays narrow in the space bottom right)
        # legend entries: (tag text, tag colour, price text)
        # a stock quoted outside the euro: first the price of its exchange (as the axis), the euro value below
        handles = [('A', c.tag, f"{native_now}\n{legend_euro(price_now)}" if native_now else legend_euro(price_now))]
        if zero_line is not None and zero_line != 0:
            # E = your average buy price ("Einstand"), only here (the user 21/12/2026): the chart has no line or tag
            # for it, the price line changes its colour there
            native_cost = native_text(df, zero_line)
            handles.append(('E', c.muted, f"{native_cost}\n{legend_euro(zero_line)}" if native_cost
                            else legend_euro(zero_line)))

        def pct_label(axis, y, value, color, tag_text):
            # percentage left of a tag on the axis (offset by the width of the tag)
            return axis.annotate(minus(f"{value:+.1f}%"), xy=(-0.01, y),
                          xycoords=mtransforms.blended_transform_factory(axis.transAxes, axis.transData),
                          xytext=(-(9 + 5 * len(tag_text)), 0), textcoords='offset points', ha='right', va='center',
                          fontsize=style.SIZE.chart, color=color, fontweight='bold', annotation_clip=False, zorder=10)
        tag_prices = []   # prices of the R1/S1 tags: axis labels next to them are hidden
        zone_tags = {}    # 'R1'/'S1' -> (tag text, percentage label, price of the zone): to keep T in order
        outside = mtransforms.blended_transform_factory(ax1.transAxes, ax1.transData)
        if sr_zones is not None:
            for zone, name in zip(sr_zones, ('R1', 'S1')):
                if zone is None:
                    continue
                color = c.down if name == 'R1' else c.up
                alpha = style.ALPHA.zone if zone['touches'] >= 2 else style.ALPHA.weak_zone   # weak zone (1 touch) lighter
                native = native_text(df, zone['center'])
                text = native or legend_euro(zone['center'], short=True)   # first the currency of the axis
                if zone['touches']:
                    text += f" · {zone['touches']}×"
                else:
                    text += " · period high" if name == 'R1' else " · period low"
                text += f"\n{legend_euro(zone['center'], short=True)}" if native else ''
                tag = style.tag(color)
                if zone['high'] >= lower and zone['low'] <= upper:
                    # a light band across the chart and the volume profile: the core of the zone (its centre ± half a
                    # typical daily range; nearby pivots can make the zone itself much wider)
                    ax1.axhspan(zone.get('core_low', zone['low']), zone.get('core_high', zone['high']), color=color,
                                alpha=alpha, linewidth=0, zorder=0.5)
                    y = min(max(zone['center'], lower), upper)
                    ax1.text(-0.01, y, name, transform=outside, fontsize=style.SIZE.chart, color=c.on_colour, fontweight='bold',
                             va='center', ha='right', zorder=10, clip_on=False, bbox=tag)
                else:
                    # Zone outside the chart: tag with arrow at the top/bottom edge
                    y, arrow = (upper, '▲') if zone['center'] > upper else (lower, '▼')
                    ax1.text(-0.01, y, f"{arrow} {name}", transform=outside, fontsize=style.SIZE.chart, color=c.on_colour, fontweight='bold',
                             va='center', ha='right', zorder=10, clip_on=False, bbox=tag)
                # Too close to the price tag: move the tag up (R1) or down (S1) so that both stay readable
                gap = 0.06 * (upper - lower)
                price_now = df['Price'].iloc[-1]
                if abs(y - price_now) < gap:
                    y = price_now + gap if name == 'R1' else price_now - gap
                    ax1.texts[-1].set_y(y)
                # the same scale as the axis and the tag A: deviation from your average buy price (or the
                # reference price of a watched asset), not the distance from today's price
                dev_now = df['Percentage Deviation'].iloc[-1]
                axis_pct = (zone['center'] / df['Price'].iloc[-1] * (1 + dev_now / 100) - 1) * 100
                tag_text = ax1.texts[-1]
                zone_tags[name] = (tag_text, pct_label(ax1, y, axis_pct, color, tag_text.get_text()), zone['center'])
                tag_prices.append(y)
                handles.append((name, color, text))
                # the next zone beyond (R2/S2): a thin dashed line with a lighter tag, only inside the chart
                further = zone.get('next')
                if further and lower < further['center'] < upper:
                    second = name[0] + '2'
                    ax1.axhline(further['center'], color=color, linewidth=style.LINE.rule, alpha=style.ALPHA.level, linestyle=style.DASH.further,
                                zorder=0.6)
                    if all(abs(further['center'] - other) >= gap for other in tag_prices + [price_now]):
                        ax1.text(-0.01, further['center'], second, transform=outside, fontsize=style.SIZE.chart, color=c.on_colour,
                                 fontweight='bold', va='center', ha='right', zorder=10, clip_on=False,
                                 bbox=dict(tag, alpha=style.ALPHA.further))
                        further_pct = (further['center'] / df['Price'].iloc[-1] * (1 + dev_now / 100) - 1) * 100
                        pct_label(ax1, further['center'], further_pct, color, second).set_alpha(0.7)
                        tag_prices.append(further['center'])

        # Chart pattern (chart_pattern): pink (purple in dark mode), solid and thick so that it stands out from the dotted EMAs
        if pattern is not None:
            pink = c.pattern
            last = len(df) - 1
            xs = [last - ago for ago, _ in pattern['points']]
            ys = [price for _, price in pattern['points']]
            ax1.plot(xs, ys, color=pink, linewidth=style.LINE.pattern, alpha=style.ALPHA.strong, solid_joinstyle='round', zorder=4)
            for px, py, label in zip(xs, ys, pattern['labels']):
                if label:
                    ax1.annotate(label, (px, py), xytext=(0, 7 if pattern['top'] else -12), textcoords='offset points',
                                 ha='center', fontsize=style.SIZE.chart, fontweight='bold', color=pink, zorder=5)
            # Neckline from the first neck point to today: dashed, as thick as the pattern line, with a short
            # label - the price the pattern has to break (the rule is explained in the pattern sentence)
            (ago_a, va), (ago_b, vb) = pattern['neck']
            neck_at = lambda px: va + (vb - va) * (px - (last - ago_a)) / max(1, ago_a - ago_b)
            ax1.plot([last - ago_a, last], [va, neck_at(last)], color=pink, linewidth=style.LINE.pattern, linestyle='--', alpha=style.ALPHA.strong,
                     zorder=4)
            if pattern['status'] != 'breakout':
                ax1.annotate("Neckline", (last - ago_a, neck_at(last - ago_a)),
                             xytext=(0, 4),
                             textcoords='offset points', va='bottom',
                             ha='left', fontsize=style.SIZE.note, color=pink, fontweight='bold', zorder=5)
            # Name tag above (top) or below (bottom) the pattern, like on TradingView
            shown_name = pattern['name'] if pattern['status'] == 'breakout' else f"Possible {pattern['name'].lower()}"
            ax1.annotate(shown_name, (xs[len(xs) // 2], max(ys) if pattern['top'] else min(ys)),
                         xytext=(0, 18 if pattern['top'] else -22), textcoords='offset points',
                         ha='center', va='center', fontsize=style.SIZE.chart, color=c.on_colour, fontweight='bold', zorder=6,
                         bbox=dict(style.tag(pink, 0.3), alpha=style.ALPHA.strong))
            # no target line or "T" tag: chart patterns had no edge in the backtests (see chart_pattern)
            if pattern['at'] is not None:   # star at the breakout
                ago, price = pattern['at']
                ax1.plot(last - ago, price, marker='*', markersize=style.MARK.star, color=pink, zorder=6)

        # Legend in the free space bottom right (next to the volume bars, below the volume profile): the same tags
        # as left of the chart, the price next to it (own currency below): no extra height above the chart
        usual = usual_volume(df['Volume']) if 'Volume' in df.columns and data_type != '100h' else None
        legend_x = 18 if usual else 0   # points to the right: room for the amounts next to the volume bars
        step = 64 / max(len(handles), 4)   # points per entry, the four entries fill the height of the volume chart
        for number, (name, color, text) in enumerate(handles):
            y_offset = -step * (number + 0.5)
            # the price in the asset's own currency (second line) smaller and italic: the euro price stands out;
            # the tags left-aligned and in line with the euro price
            euro, _, native = text.partition('\n')
            y_euro = y_offset + (3.2 if native else 0)
            ax3.annotate(name, (1, 1), xycoords='axes fraction', xytext=(legend_x - 57, y_euro), textcoords='offset points',
                         ha='left', va='center', fontsize=style.SIZE.chart, color=c.on_colour, fontweight='bold', annotation_clip=False,
                         bbox=style.tag(color))
            ax3.annotate(euro, (1, 1), xycoords='axes fraction', xytext=(legend_x - 44, y_euro),
                         textcoords='offset points', ha='left', va='center', fontsize=style.SIZE.chart, color=c.ink, annotation_clip=False)
            if native:
                ax3.annotate(native, (1, 1), xycoords='axes fraction', xytext=(legend_x - 44, y_offset - 3.6),
                             textcoords='offset points', ha='left', va='center', fontsize=style.SIZE.fine, fontstyle='italic',
                             color=c.muted, annotation_clip=False)

        min_remap = linear_remap(
            lower,
            df['Price'].min(),
            df['Price'].max(),
            df['Percentage Deviation'].min(),
            df['Percentage Deviation'].max()
        )

        max_remap = linear_remap(
            upper,
            df['Price'].min(),
            df['Price'].max(),
            df['Percentage Deviation'].min(),
            df['Percentage Deviation'].max()
        )

        if min_remap == max_remap:
            min_remap, max_remap = min_remap - 1, max_remap + 1
        ax2.set_ylim(min_remap, max_remap)
        
        # own position (the user's design of 21/12/2026): the price line is red below the buy price and black
        # above it, no coloured area; the same for the line of the percentage axis, where 0 % is the buy price
        own = zero_line is not None and zero_line != 0
        if candles:
            draw_candles(ax1, x, df)
        elif own:
            xs, above, below = split_at_level(x, df['Price'], zero_line)
            ax1.plot(xs, above, label='Price', color=c.price, linewidth=style.LINE.price)
            ax1.plot(xs, below, color=c.down, linewidth=style.LINE.price)
        else:
            ax1.plot(x, df['Price'], label='Price', color=c.price, linewidth=style.LINE.price)
        ax1.plot(x, df['Fast EMA'], label='Fast EMA', linestyle=':', color=c.up, alpha=style.ALPHA.average)
        ax1.plot(x, df['Slow EMA'], label='Slow EMA', linestyle=':', color=c.down, alpha=style.ALPHA.average)
        if not candles:   # the price now, in the colour of its line; it would hide the last candle
            now = df['Price'].iloc[-1]
            ax1.plot(x.iloc[-1], now, 'o', markersize=style.MARK.now, markeredgewidth=0, color=c.down if own and now < zero_line else c.price, zorder=5, label='Now')
        cross = style.MARK.small_cross if candles else style.MARK.cross   # smaller marks: they would hide the candles
        if pattern is None:   # with a chart pattern: no turning points and max/min, the pattern is easier to see
            ax1.plot(x[df['Position']== 1.0], df.loc[df['Position']== 1.0, 'Fast EMA'], '^',  markersize=cross, color=c.up, label='Buy')
            ax1.plot(x[df['Position']==-1.0], df.loc[df['Position']==-1.0, 'Fast EMA'], 'v',  markersize=cross, color=c.down, label='Sell')
            style.extreme(ax1, x[df['HighP']==1], df.loc[df['HighP']==1, 'Fast EMA'], True, candles)    # 100-value maximum
            style.extreme(ax1, x[df['LowP']==1], df.loc[df['LowP']==1, 'Fast EMA'], False, candles)     # 100-value minimum

        if candles:
            pass   # the percentage axis has no line of its own
        elif own:
            xs, above, below = split_at_level(x, df['Percentage Deviation'], 0.0)
            ax2.plot(xs, above, color=c.price, linewidth=style.LINE.second, label='Deviation (%)')
            ax2.plot(xs, below, color=c.down, linewidth=style.LINE.second)
        else:
            ax2.plot(x, df['Percentage Deviation'], color=c.price, linewidth=style.LINE.second, label='Deviation (%)')

        # Current price as a short tag "A" on the percentage axis (like TradingView), values in the legend
        current_pct = df['Percentage Deviation'].iloc[-1]
        ax2.axhline(current_pct, color=c.tag, linewidth=style.LINE.thin, linestyle=style.DASH.level, alpha=style.ALPHA.level, zorder=1)
        ax2.text(-0.01, current_pct, 'A',   # A = actual price; its prices are in the legend
                 transform=mtransforms.blended_transform_factory(ax2.transAxes, ax2.transData),
                 ha='right', va='center', fontsize=style.SIZE.small, color=c.on_colour, fontweight='bold', zorder=10, clip_on=False,
                 bbox=style.tag(c.tag, 0.3))
        pct_label(ax2, current_pct, current_pct, c.tag, 'A')
        # hide axis labels right next to the tags (price, R1, S1) so that they do not overlap
        span = max_remap - min_remap
        to_pct = lambda price: linear_remap(price, lower, upper, min_remap, max_remap)
        tag_pcts = [current_pct] + [to_pct(price) for price in tag_prices]
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda value, pos: '' if any(abs(value - t) < 0.06 * span for t in tag_pcts) else pct_text(value)))

        if 'Volume' in df.columns:
            colors = [c.up if close > open_val else c.down
                    for open_val, close in zip(df['Price'].shift(1), df['Price'])]
            colors[0] = c.muted
            if candles:   # the colours of the candles
                colors = [c.up if up else c.down for up in df['Price'] >= df['PriceOpen']]
            # distance between two values is always 1 -> bar 80% of it
            ax3.bar(x, df['Volume'],
                    width=0.8, align='center',
                    color=colors, alpha=style.ALPHA.volume, linewidth=0)

            ax3.margins(x=0.01)  # some margin so that nothing is cut off

            # daily charts (the user's design of 23/12/2026): on the left how many times the usual volume of the shown
            # days, right next to the last bar the traded amount at the same heights, a dashed line at 1x. Not in hourly charts:
            # there some hours of the day (e.g. the opening) always trade more, 2x would be normal
            if usual:
                marks = volume_ticks(df['Volume'].max() / usual)
                heights = [mark * usual for mark in marks]
                ax3.set_ylim(0, max(df['Volume'].max(), heights[-1]) * 1.05)
                ax3.set_yticks(heights, ['0' if not mark else f'{mark}×' for mark in marks])
                amounts = ax3.secondary_yaxis(len(df), transform=ax3.transData)   # the side where the bars end
                amounts.spines[:].set_visible(False)
                amounts.yaxis.tick_right()
                amounts.set_yticks(heights, ['0' if not mark else human_format(height, None)
                                             for mark, height in zip(marks, heights)])
                amounts.tick_params(labelsize=style.SIZE.chart, labelcolor=c.muted, color=c.muted, pad=2)   # marks as on the left
                plt.setp(amounts.get_yticklabels(), fontweight='bold')
                ax3.plot([-0.5, len(df) - 0.5], [usual, usual], color=c.tag, linewidth=style.LINE.thin,
                         linestyle=style.DASH.level, alpha=style.ALPHA.level)
                ax3.annotate('usual', (0, usual), xycoords=('axes fraction', 'data'), xytext=(-24, 0),
                             textcoords='offset points', ha='right', va='center', fontsize=style.SIZE.note, color=c.muted,
                             annotation_clip=False)

        # every axis label in the font of the zone labels R1/S1 (the user's wish 20/12/2026): bold, 7 points, grey
        for ax in (ax1, ax2, ax3):
            ax.tick_params(labelsize=style.SIZE.chart, labelcolor=c.muted, color=c.muted)
            plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight='bold')

        if beta_phases and data_type == '100d':   # [beta] phases = yes: the band above the price (phases.py)
            draw_phases(fig, ax1, df, profile_df if phase_df is None else phase_df)
        style.chart_frame(fig, asset_name, spans, ds.for_picture(sources))

    #-------------Save
        os.makedirs(output_dir, exist_ok=True)
    fig.patch.set_facecolor(c.canvas)
    # dpi=200 gives about 1200 pixels width, matching Telegram's maximum size of 1280 pixels.
    plt.savefig(os.path.join(output_dir, f"{symbol}.png"), dpi=style.DPI, bbox_inches='tight', facecolor=c.canvas, transparent=False)
    plt.close(fig)

def telegram_length(text, html_format=True):
    """Length as Telegram counts it (limit 4096): visible text after HTML parsing, in UTF-16 units.
    Tags like <pre> and entities like &amp; do not count."""
    if html_format:
        text = html.unescape(re.sub(r'<[^>]+>', '', text))
    return len(text.encode('utf-16-le')) // 2

def set_message_queue(queue: mp.Queue):
    global _message_queue
    _message_queue = queue


# ── Outbox: messages that must arrive (alarms, plan and date alerts) ─────────────────
# An alarm is marked as known when it is decided (filter, sent_alarms.json) and a plan is marked as ended before
# its message goes out. The messages wait in memory while Telegram cannot be reached: a restart in that time
# (update, power cut) lost them, and the alarm did not come again. So such a message stands in a file of its own
# in the folder outbox until Telegram has confirmed it; the next start sends what is left there. A file is written
# once, by the process that creates the message (the main program; the Telegram process for its own notes), and only
# the Telegram process removes it: no file has two writers.
# A stop at any moment must neither lose nor double a message (25/12/2026), so the order is always the same: the file
# (it says what it is about), then the mark (sent_alarms.json, planalert.ini), then the queue. The next start reads from the
# files what is on its way already (outbox_marks). While the Telegram process sends, <id>.sending stands beside the file.
OUTBOX_DIR = 'outbox'
OUTBOX_DAYS = 7   # an older message is given up: an ERROR in the log and one note in Telegram
OUTBOX_NAME = re.compile(r'[0-9a-f]{32}')
_CHART_NAME = re.compile(r'[\w-]+')
_outbox_step = contextvars.ContextVar('outbox_step', default=None)   # see outbox_step


def _outbox_path(outbox_id, suffix='.json'):
    return os.path.join(OUTBOX_DIR, outbox_id + suffix)


def outbox_add(item, reserve=False):
    """Writes a message to the outbox and returns it with its id ('outbox') and the time it was written. Without
    the file (disk full, no rights) the message is returned as it came, with a WARN in the log: it is then sent
    as any other message. reserve: prepared only, see outbox_release."""
    outbox_id = uuid.uuid4().hex
    entry = dict(item, outbox=outbox_id, written=time.time())
    temp = _outbox_path(outbox_id, '.tmp')
    try:
        os.makedirs(OUTBOX_DIR, exist_ok=True)
        with open(temp, 'w', encoding='utf-8') as file:   # a complete file first, then its name: never half a message
            json.dump(entry, file, ensure_ascii=False)
        os.replace(temp, _outbox_path(outbox_id, '.reserve' if reserve else '.json'))
    except (OSError, TypeError, ValueError) as error:
        log_print(f"A message could not be written to the folder {OUTBOX_DIR} ({error}): a restart before it is sent "
                  f"would lose it", 'WARN')
        try:
            os.remove(temp)
        except OSError:
            pass
        return dict(item)
    return entry


def outbox_remove(outbox_id, reserve=False):
    """Removes a message from the outbox: Telegram has confirmed it, or it was given up. Without an id nothing."""
    if not outbox_id:
        return
    try:
        os.remove(_outbox_path(outbox_id, '.reserve' if reserve else '.json'))
    except FileNotFoundError:
        pass
    except OSError as error:   # it stays: the next start sends the message a second time
        log_print(f"{_outbox_path(outbox_id)} could not be removed ({error}): its message comes again after the "
                  f"next start", 'WARN')
        return
    if not reserve:
        outbox_not_sending(outbox_id)


def outbox_sending(outbox_id, state=''):
    """Notes that Telegram gets this message now (<id>.sending). When CaSa stops before the answer, nobody can say whether it
    arrived: Telegram cannot be asked. The next start then sends it again and says so. state 'chart': the chart has arrived,
    its text not yet."""
    if not outbox_id:
        return
    try:
        with open(_outbox_path(outbox_id, '.sending'), 'w', encoding='utf-8') as file:
            file.write(state)
    except OSError as error:   # the message goes out all the same
        log_print(f"{_outbox_path(outbox_id, '.sending')} could not be written ({error})", 'WARN')


def outbox_not_sending(outbox_id):
    """The message did not arrive (no connection), or it is done."""
    try:
        os.remove(_outbox_path(outbox_id, '.sending'))
    except OSError:   # was not written
        pass


def outbox_was_sending(outbox_id):
    """None, or the state of outbox_sending that was left when CaSa stopped."""
    try:
        with open(_outbox_path(outbox_id, '.sending'), encoding='utf-8', errors='replace') as file:
            return file.read(20)
    except OSError:
        return None


@contextlib.contextmanager
def outbox_step(about=None, done=None, replaces=None):
    """For the first message inside that must arrive: about: what it tells, for the next start (outbox_marks); done(): marks it as
    sent; replaces: the id of its prepared short form. Both happen between its file and the queue (_hand_over)."""
    token = _outbox_step.set({'about': about, 'done': done, 'replaces': replaces})
    try:
        yield
    finally:
        _outbox_step.reset(token)


def _hand_over(item, durable):
    """A message to the Telegram process; durable: first its file, then the marks of outbox_step."""
    if durable:
        step = _outbox_step.get() or {}
        item = outbox_add(dict(item, **{key: step[key] for key in ('about', 'replaces') if step.get(key)}))
        if step.get('replaces') and item.get('outbox'):
            outbox_release(step['replaces'])
        done = step.get('done')
        step.clear()   # only the first message
        if done:
            done()
    _message_queue.put(item)


def outbox_ids():
    """The ids of the messages that wait in the outbox; main names them to the bot at its start: only these are from the last run."""
    try:
        return {stem for stem, suffix in map(os.path.splitext, os.listdir(OUTBOX_DIR)) if suffix == '.json'}
    except OSError:
        return set()


def outbox_marks():
    """[(what it is about, time written)] of the messages that wait: alarms and reminders that are on their way already, although
    CaSa stopped before it could note them. A file that cannot be read is named by outbox_read."""
    try:
        names = os.listdir(OUTBOX_DIR)
    except OSError:
        return []
    marks = []
    for name in names:
        stem, suffix = os.path.splitext(name)
        if suffix != '.json' or not OUTBOX_NAME.fullmatch(stem):
            continue
        try:
            with open(os.path.join(OUTBOX_DIR, name), encoding='utf-8') as file:
                entry = json.load(file)
            if isinstance(entry.get('about'), list) and isinstance(entry.get('written'), (int, float)):
                marks.append((entry['about'], entry['written']))
        except (OSError, ValueError, AttributeError, RecursionError):
            continue
    return marks


def outbox_reserve(message, priority=1, buttons=None, step=None, html_format=True):
    """Prepares the short form of a message before the step that makes it necessary (a plan is marked as ended):
    if CaSa stops between that step and its message, the next start sends this text (outbox_recover). step: how to see
    whether the step was done (classes.plan_step_done). Returns the id for outbox_release, None without a file."""
    entry = outbox_add({'type': 'text', 'message': mask_secrets(message), 'priority': priority, 'html': html_format,
                        'buttons': buttons, 'step': step}, reserve=True)
    return entry.get('outbox')


def outbox_release(outbox_id):
    """The full message is on its way (or the step did not happen): the prepared short form is not needed."""
    outbox_remove(outbox_id, reserve=True)


def _outbox_field(path, field):
    """One field of a file of the outbox, None when it cannot be read."""
    try:
        with open(path, encoding='utf-8') as file:
            return json.load(file).get(field)
    except (OSError, ValueError, AttributeError, RecursionError):
        return None


def outbox_recover(step_done=None):
    """At the start of CaSa, before the Telegram process runs: a prepared message that is still there belongs to a
    step whose own message never went out (CaSa stopped in between). It becomes a message of the outbox - not when its full
    message is there already, and not when the step itself was not done (step_done: it is decided again). Returns how many."""
    try:
        names = sorted(os.listdir(OUTBOX_DIR))
    except OSError:
        return 0
    count = 0
    replaced = {_outbox_field(os.path.join(OUTBOX_DIR, name), 'replaces') for name in names if name.endswith('.json')} \
        if any(name.endswith('.reserve') for name in names) else set()
    for name in names:
        stem, suffix = os.path.splitext(name)
        path = os.path.join(OUTBOX_DIR, name)
        try:
            if suffix == '.reserve' and OUTBOX_NAME.fullmatch(stem):
                step = _outbox_field(path, 'step')
                if stem in replaced or (step and step_done and not step_done(step)):
                    os.remove(path)
                else:
                    os.replace(path, _outbox_path(stem))
                    count += 1
            elif suffix == '.sending' and OUTBOX_NAME.fullmatch(stem) and stem + '.json' not in names:
                os.remove(path)   # its message is done
            elif suffix == '.tmp':   # a file CaSa was writing when it stopped: never complete
                os.remove(path)
        except OSError as error:
            log_print(f"{path} could not be taken over ({error})", 'WARN')
    if count:
        log_print(f"{count} message(s) prepared before CaSa stopped: sent now ({OUTBOX_DIR})", 'WARN')
    return count


def about_loss(about):
    """Whether a message of the outbox (its field about) is a loss limit alarm: kept until Telegram has it, never given up by age."""
    return isinstance(about, list) and len(about) == 5 and about[0] == 'alarm' and isinstance(about[4], dict) \
        and LOSS_LIMIT_CODE in about[4]


def _outbox_entry(path, stem):
    """One file of the outbox as a message for the Telegram process. Raises ValueError when it is not one: the
    content of a file is data, also in CaSa's own folder (no path, no other kind of message, no other field)."""
    with open(path, encoding='utf-8') as file:
        entry = json.load(file)
    if not isinstance(entry, dict) or entry.get('outbox') != stem:
        raise ValueError('not a message of the outbox')
    written, message, kind = entry.get('written'), entry.get('message'), entry.get('type')
    if isinstance(written, bool) or not isinstance(written, (int, float)) or not math.isfinite(written):
        raise ValueError('no time')
    if not isinstance(message, str) or not message.strip() or kind not in ('text', 'image'):
        raise ValueError('no text')
    priority = entry.get('priority')
    item = {'type': kind, 'message': message, 'outbox': stem, 'written': float(written),
            'priority': priority if isinstance(priority, int) and not isinstance(priority, bool) else 0,
            'html': entry.get('html') is True, 'silent': entry.get('silent') is True, 'buttons': None}
    if about_loss(entry.get('about')):
        item['about'] = entry['about']
    buttons = entry.get('buttons')
    if buttons is not None:
        if not (isinstance(buttons, list) and all(
                isinstance(row, list) and all(isinstance(button, list) and len(button) == 2
                                              and all(isinstance(part, str) for part in button) for button in row)
                for row in buttons)):
            raise ValueError('buttons not readable')
        item['buttons'] = [[tuple(button) for button in row] for row in buttons]
    if kind == 'image':
        name = entry.get('symbol')
        if not isinstance(name, str) or not _CHART_NAME.fullmatch(name):
            raise ValueError('no chart name')
        # always the plots folder of this CaSa: a path in the file is not followed
        item.update(symbol=name, output_dir=output_dir, delete_after_send=True)
        if entry.get('chart_help') is True:
            item['chart_help'] = True
            if ds.known(entry.get('sources')):
                item['sources'] = ds.known(entry['sources'])
    return item


def outbox_read():
    """(messages, problems) of the outbox, the oldest first. A file that cannot be read never stops the others: it
    gets the ending .unreadable (not read again, nothing deleted) and its name stands in problems."""
    try:
        names = sorted(os.listdir(OUTBOX_DIR))
    except OSError:
        return [], []
    items, problems = [], []
    for name in names:
        stem, suffix = os.path.splitext(name)
        if suffix != '.json':
            continue
        path = os.path.join(OUTBOX_DIR, name)
        try:
            if not OUTBOX_NAME.fullmatch(stem):
                raise ValueError('not a name of the outbox')
            items.append(_outbox_entry(path, stem))
        except (OSError, ValueError, TypeError, RecursionError) as error:
            log_print(f"{path} could not be read ({type(error).__name__}: {error}): its message is not sent", 'ERROR')
            problems.append(name)
            try:
                os.replace(path, path[:-len('.json')] + '.unreadable')
            except OSError:
                pass
    items.sort(key=lambda item: item['written'])
    return items, problems


def pushover(message: str, priority: int = 0, html_format=False, buttons=None, durable=False, silent=False):
    # buttons: optional Telegram buttons below the message, as rows of (label, callback_data)
    # durable=True: a message that must arrive (an alarm, a plan alert): kept in the outbox until Telegram confirmed it
    # silent=True: without a sound on the phone (a regular message set to silent, /notifications -> Reports)
    message = mask_secrets(message)
    if _message_queue:
        item = {'type': 'text', 'message': message, 'priority': priority, 'html': html_format, 'buttons': buttons}
        if silent:
            item['silent'] = True
        _hand_over(item, durable)
    else:
        log_message('message', message)

def pushover_photo(path: str, message: str, html_format=False, buttons=None):
    """Send a fixed image file (e.g. the logo) with the message as caption; the file is never deleted.
    buttons: optional Telegram buttons below it, as rows of (label, callback_data)."""
    message = mask_secrets(message)
    if _message_queue:
        _message_queue.put({'type': 'image', 'path': path, 'message': message, 'priority': 0,
                            'delete_after_send': False, 'html': html_format, 'buttons': buttons})
    else:
        log_message('photo', message)

def pushover_file(file_name: str, content: str, message: str, html_format=False, silent=False):
    """Send a text as a file (e.g. the AI prompt, too long for a message) with the message as caption.
    silent: without a sound on the phone."""
    message = mask_secrets(message)
    if _message_queue:
        item = {'type': 'document', 'file_name': file_name, 'content': content, 'message': message,
                'priority': 0, 'html': html_format}
        if silent:
            item['silent'] = True
        _message_queue.put(item)
    else:
        log_message('file', message)

def pushover_image(symbol: str, message: str, priority: int = 0, delete_after_send=False, html_format=False, buttons=None,
                   silent=False, durable=False, chart_help=False, sources=(), confirm=None):
    # chart_help=True: the link CHART_HELP below the chart (an alarm, /analyse; the picture its animation explains)
    # sources: keys of data_sources.SOURCES; they stand below CHART_HELP (only with chart_help)
    # html_format=True: message contains Telegram HTML (<b>, <i>, <pre>)
    # buttons: optional Telegram buttons below the message, as rows of (label, callback_data)
    # silent=True: without a sound on the phone (an info)
    # durable=True: a message that must arrive (an alarm, a plan alert): kept in the outbox until Telegram confirmed it.
    # Its chart needs a file name of its own (alarm_<uuid>) and is deleted after sending.
    # confirm: a command the Telegram process gives back to the main program once Telegram has the message
    message = question_once(mask_secrets(message))
    if _message_queue:
        item = {'type': 'image', 'symbol': symbol, 'message': message, 'priority': priority, 'output_dir': output_dir,
                'delete_after_send': delete_after_send, 'html': html_format, 'buttons': buttons, 'silent': silent}
        if chart_help:
            item['chart_help'] = True
            if ds.known(sources):
                item['sources'] = ds.known(sources)
        if confirm:
            item['confirm'] = confirm
        _hand_over(item, durable)
    else:
        log_message('chart', message)



def pushover_album(images, message: str, silent=False, html_format=False):
    """Several images (names of PNG files in the plots folder) as ONE Telegram message (album): one
    notification, each image can still be opened on its own. The text below the first image; the files are
    deleted after sending. One image: a normal image message. silent: without a sound on the phone."""
    images = [name for name in images if name]
    message = mask_secrets(message)
    if len(images) == 1:
        pushover_image(images[0], message, delete_after_send=True, silent=silent, html_format=html_format)
        return
    if _message_queue:
        item = {'type': 'album', 'symbols': images[:10], 'message': message, 'priority': 0,
                'output_dir': output_dir, 'delete_after_send': True, 'html': html_format}
        if silent:
            item['silent'] = True
        _message_queue.put(item)
    else:
        log_message('album', message)

def seven_day_slope_pct(df, current):

    if len(df) < 8:
        log_print(f"seven_day_slope_pct: DataFrame has only {len(df)} rows, need at least 8", 'WARN')
        return 0.0
    
    try:
        # ✅ Problem 4a fix: explicit iloc
        if current:
            y = df['Price'].iloc[-7:].values
        else:
            y = df['Price'].iloc[-8:-1].values
        
        # Validation
        if len(y) != 7:
            log_print(f"seven_day_slope_pct: Expected 7 values, got {len(y)}", 'WARN')
            return 0.0
            
        if np.any(np.isnan(y)):
            log_print("seven_day_slope_pct: NaN values in price data", 'WARN')
            return 0.0
        
        # ✅ Problem 4b fix: direct np.arange(7) instead of index reset
        # x = [0, 1, 2, 3, 4, 5, 6] independent of the DataFrame index
        slope, intercept = np.polyfit(np.arange(7), y, 1)   # straight line through the 7 values
        
        # values at day 0 and day 6
        y_start = intercept
        y_end = slope * 6 + intercept
        
        if y_start == 0:
            log_print("seven_day_slope_pct: y_start is 0", 'WARN')
            return 0.0
        
        return (y_end / y_start - 1) * 100
        
    except Exception as e:
        # ✅ Problem 4c fix: graceful error handling
        log_print(f"seven_day_slope_pct: Error - {e}", 'WARN')
        return 0.0

def calc_stat_limits(df, column, window=100, invert=False):
    if column not in df.columns:
        return np.nan, np.nan

    if df.empty or not np.isfinite(df[column].iloc[-1]):
        return np.nan, np.nan
    data = df[column].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()[-window:]
    if data.size < 2:
        return np.nan, np.nan
    
    if np.all(data == data[0]):
        return 0, 50.0
    # Calculate quantile (percentile) of current_value in data
    quantile = float(np.sum(data <= df[column].iloc[-1])) / len(data)
    quantile_pct = round(quantile * 100, 2)

    if invert:
        quantile_pct = 100 - quantile_pct

    if quantile_pct <= 10:
        sig_count = -3
    elif quantile_pct <= 20:
        sig_count = -2
    elif quantile_pct <= 30:
        sig_count = -1
    elif quantile_pct >= 90:
        sig_count = 3
    elif quantile_pct >= 80:
        sig_count = 2
    elif quantile_pct >= 70:
        sig_count = 1
    else:
        sig_count = 0

    return sig_count, quantile_pct


def risk_reward(price, sr_zones):
    """Room to the nearest resistance vs. distance to the nearest support (R1/S1).
    Information only (ℹ️, no traffic light): in the backtest a "good" ratio did not lead to better results,
    because a price near resistance is usually a strong one. Useful for stop and target, not as a signal.
    Returns a dict: mark, short (sentence for the message), text (details for the AI prompt), lines (block figures)."""
    resistance, support = sr_zones if sr_zones else (None, None)
    up = (resistance['center'] / price - 1) * 100 if resistance else None
    down = (1 - support['center'] / price) * 100 if support else None
    lines = [f"{'R1':<6}{format_euro(resistance['center']):>13}  ({up:+.1f} %)" if resistance
             else f"{'R1':<6}{'none':>13}  (price near its high)",
             f"{'S1':<6}{format_euro(support['center']):>13}  ({-down:+.1f} %)" if support
             else f"{'S1':<6}{'none':>13}  (price near its low)"]
    if up is not None and down:
        lines.append(f"{'Ratio':<6}{f'{up / down:.1f} : 1':>13}")
    if resistance is None and support is None:
        text = 'no resistance or support zone found'
    elif resistance is None:
        text = f"no resistance above (price near its high), {-down:+.1f} % to support ({format_euro(support['center'])})"
    elif support is None:
        text = f"{up:+.1f} % to resistance ({format_euro(resistance['center'])}), no support below (price near its low)"
    else:
        text = (f"{up:+.1f} % to resistance ({format_euro(resistance['center'])}), "
                f"{-down:+.1f} % to support ({format_euro(support['center'])}), ratio {up / down:.1f} : 1")
    # Short line for the top of the message: the figures are in the block below
    if resistance is None and support is None:
        short = 'No zones found.'
    elif resistance is None:
        short = 'No resistance above.'
    elif support is None:
        short = 'No support below.'
    else:
        short = ('Less room up.' if up < down else 'Twice the room up.' if up >= 2 * down else 'More room up.')
    # Position between S1 (0 %) and R1 (100 %) seen from above: the share of the room up to R1 within the whole
    # range S1..R1 (e.g. R1 +6.9 %, S1 -5.4 % -> 56 % of the range is room up)
    room = up / (up + down) * 100 if up is not None and down is not None and up + down > 0 else None
    return {'mark': 'ℹ️', 'short': short, 'text': text, 'lines': lines, 'room': room,
            'ratio': up / down if up is not None and down else None, 'up': up, 'down': down,
            'resistance': resistance['center'] if resistance else None,
            'support': support['center'] if support else None}


# Chart Activity (the user, 23/12/2026), 0 to 15: how unusual the day is for this asset, one number for the messages, the
# alarms, the evening table and the Guide. Each of the five figures gives 1, 2 or 3 points when it is among the highest
# or lowest 10, 5 or 2 % of its last 100 values; the points are added up without a sign, so nothing cancels out. Before
# (score of -15 to +15 until 0.1.42b2) a low RSI counted as a plus and a low average as a minus: a sharp fall could end
# at 0. The volume counts only when it is high: little trading is no activity. The direction is the job of the situation.
ACTIVITY_PRICE = ('RSI14', 'SMA7', 'ROC5')
ACTIVITY_VOLUME = ('VMA7', 'VROC5')
ACTIVITY_EDGES = ((98, 3), (95, 2), (90, 1))   # more than 98 % of the last 100 values at or below (above) today: 3 points
ACTIVITY_MAX = 3 * len(ACTIVITY_PRICE + ACTIVITY_VOLUME)
# The words follow how often the values come (docs/dev/backtesting.md, backtests/chart_activity.py)
CHART_ACTIVITY_WORDS = ((10, 'very unusual'), (7, 'unusual'), (4, 'noticeable'), (2, 'slightly unusual'), (0, 'normal'))
ACTIVITY_MIN_VALUES = 49   # fewer days (hours) say too little for a value in the message


def activity_points(df, window=100):
    """{figure: points}: +1 to +3 at the upper edge of the last 100 values, -1 to -3 at the lower edge, 0 between them.
    High volume +1 to +3, low or missing volume 0; a missing price figure is an error."""
    points = {}
    for column in ACTIVITY_PRICE + ACTIVITY_VOLUME:
        now = df[column].iloc[-1] if column in df and len(df) else float('nan')
        if not math.isfinite(now):
            if column in ACTIVITY_PRICE:
                raise ValueError(f"Not enough data for {column}.")
            points[column] = 0
            continue
        values = df[column].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)[-window:]

        def edge(place):   # today's place from the edge, equal days in front; whole numbers: 98 of 100 is not "more than 98 %"
            return next((points for limit, points in ACTIVITY_EDGES
                         if (len(values) + 1 - place) * 100 > limit * len(values)), 0)

        # the highest of 100 values is place 1; a value that many days share has a place far from both edges: 0 points
        points[column] = edge(int((values >= now).sum())) - edge(int((values <= now).sum()))
        if column in ACTIVITY_VOLUME:
            points[column] = max(points[column], 0)
    return points


def activity_of(df):
    """(Chart Activity 0 to 15, direction): the points of the five figures added up; direction 1 when RSI14, SMA7 and
    ROC5 are rather at their upper edge, -1 at the lower one, 0 when they contradict each other or are usual."""
    points = activity_points(df)
    side = sum(points[column] for column in ACTIVITY_PRICE)
    return sum(abs(value) for value in points.values()), (side > 0) - (side < 0)


def activity_word(value):
    return next(word for limit, word in CHART_ACTIVITY_WORDS if value >= limit)


def activity_text(value):
    """Chart Activity in a message: "8/15 (unusual)"."""
    if value is None:
        return 'not available yet (too little history)'
    return f'{value}/{ACTIVITY_MAX} ({activity_word(value)})'


# The situation (the user, 23/12/2026): what has happened, in one name with the figures behind it. Every name has fixed
# conditions and is there or not: no points (until 0.1.42b3 up to ten: a clear breakout on falling volume could not reach
# the eight it needed), and neither the volume nor Chart Activity can hide one. A description, no chance of a gain; no
# situation starts or changes an alarm. "Range" = average daily range (ATR14) of the evening before the event: a very
# large day must not raise the limit it is measured by. Rules, sources, counts: docs/dev/backtesting.md
# "The situation without points".
# Every name has a fixed number (the user, 23/12/2026): odd = up, even = down up to 24. Numbers are never given anew;
# the next one is 32. docs/situations.md explains each.
SITUATION_NUMBERS = {
    'double bottom': 1, 'double top': 2, 'triple bottom': 3, 'triple top': 4, 'inverse head and shoulders': 5,
    'head and shoulders': 6, 'turn at support': 7, 'turn at resistance': 8, 'breakout': 9, 'fall below support': 10,
    'breakout held': 11, 'fall below support confirmed': 12, 'support regained': 13, 'failed breakout': 14, 'higher low': 15,
    'lower high': 16, 'strong rise': 17, 'sharp fall': 18, 'gap up': 19, 'gap down': 20, 'new 52-week high': 21,
    'new 52-week low': 22, 'rising phase': 23, 'falling phase': 24, 'sideways phase': 25, 'narrow price range': 26,
    'back at the old resistance': 27, 'back at the old support': 28, 'breakout lost': 29, 'record volume': 30,
    'phase not clear': 31, 'new 250-day high': 21, 'new 250-day low': 22}
# Early stages ("No. 1 Potential double bottom (60%)"): shown from 50 % on, on 3 days in a row, until the situation is complete
# or the figure falls below 40 %. The figure is the part of the way that is done, never a chance.
STAGE_FROM, STAGE_UNTIL, STAGE_ROWS, STAGE_BACK = 50, 40, 3, 40
SITUATIONS = {'turn at support': 1, 'breakout': 1, 'strong rise': 1,
              'turn at resistance': -1, 'fall below support': -1, 'sharp fall': -1}
EVENT_DAYS = 5           # an event stands in the line on its day and the four days after it, while the price confirms it
ZONE_AGE = 20            # the high (low) of the whole period is a level only once it is 20 days old
BREAK_RANGE = 0.5        # a close beyond a zone by half a range ...
BREAK_FRESH = 20         # ... after 20 days without a close beyond it
FAILED_WITHIN = 10       # failed breakout, support regained: back within 10 days after the break of the same zone
BREAK_WATCH = 40         # a break is watched for 40 days: lost later than 10 days after it, or held:
HELD_RANGE = 1.0         # one range away from the zone, back at it within OLD_ZONE_DAYS ...
HELD_WITHIN = 10         # ... and within 10 days one range away again, never closed on the old side
SWING_FALL = 6.0         # higher low: the first low after a fall of 6 ranges, the lowest close of ...
SWING_DAYS = 60          # ... 60 days; the second one at most 60 days later ...
SWING_HIGHER = 0.5       # ... and at least half a range higher
TURN_DAYS_BACK = 10      # turn: the zone was touched within 10 days ...
TURN_RANGE = 1.5         # ... and the close is 1.5 ranges away from it again ...
TURN_BEFORE = 4.0        # ... after a move of 4 ranges towards it within 20 days
STRONG_RANGE = 4.0       # strong rise, sharp fall: 4 ranges within 5 days
GAP_RANGE = 0.5          # a gap counts from half a range on
YEAR_VALUES = 250        # 52 weeks of trading days
YEAR_PAUSE = 20          # new 52-week high (low): the last one at least 20 days ago
OLD_ZONE_DAYS = 30       # back at the old resistance (support): broken within the last 30 days
NARROW_DAYS = 125        # the narrowest Bollinger bands of about six months


def situation_zones(df):
    """support_resistance() for the situation: without a zone it gives the high (low) of the whole period, and that can
    be a few days old. Nothing has happened at such a price yet, so it is no level here (23/12/2026: it was one in 33 % of
    the breakouts and 56 % of the failed ones)."""
    found = list(support_resistance(df))
    for side, column in enumerate(('PriceHigh', 'PriceLow')):
        if found[side] and not found[side]['touches']:
            values = df[column if has_daily_range(df) else 'Price'].to_numpy(float)
            if len(values) - 1 - int(values.argmin() if side else values.argmax()) < ZONE_AGE:
                found[side] = None
    return found


def zone_breaks(closes, ranges, zones, side):
    """[(day, near edge, far edge)] of the last days: closes clearly beyond a zone, side 1 up through a resistance, -1 down
    through a support. zones: {day: situation_zones() of that evening}. The zone is taken as it was before the move (one to
    five days ago), so the days of the move do not draw it; the price had not closed beyond it for BREAK_FRESH days."""
    found = []
    for day in range(max(len(closes) - BREAK_WATCH - EVENT_DAYS, 1), len(closes)):
        best = None
        for back in range(1, 6):
            zone = zones.get(day - back, (None, None))[0 if side > 0 else 1]
            if not zone:
                continue
            near, far = (zone['high'], zone['low']) if side > 0 else (zone['low'], zone['high'])
            beyond = side * (closes - near)
            if beyond[day] < BREAK_RANGE * ranges[day] or beyond[day] <= 0:
                continue
            begin = day                                    # first close of this move beyond the edge
            while begin > day - 5 and beyond[begin - 1] > 0:
                begin -= 1
            if (beyond[begin:day] >= BREAK_RANGE * ranges[begin:day]).any() or (beyond[max(begin - BREAK_FRESH, 0):begin] > 0).any():
                continue                                   # broken before today, or beyond it only days ago
            if best is None or side * (near - best[1]) > 0:
                best = (day, near, far)
        if best:
            found.append(best)
    return found


def break_held(closes, day, near, limit, side):
    """The day on which a break has held: the price left the zone (limit: one range of the evening before the break), came back
    to it and left it again; None while it has not. The caller has checked that no close fell back behind the zone."""
    beyond = side * (closes - near)
    left = next((d for d in range(day + 1, len(closes)) if beyond[d] >= HELD_RANGE * limit), None)
    back = next((d for d in range(left + 1, min(day + OLD_ZONE_DAYS + 1, len(closes))) if beyond[d] <= limit / 2), None) if left else None
    return next((d for d in range(back + 1, min(back + HELD_WITHIN + 1, len(closes))) if beyond[d] >= HELD_RANGE * limit), None) if back else None


def second_turn(closes, ranges, side):
    """(day it counts, first low, second low) as positions, for the newest higher low (side 1) or lower high (side -1); None
    without one. The low counts from the day the close stands PATTERN_SWING_ATR ranges above it, so later prices never move it."""
    points = [int(index) for index, kind, _ in swing_points(closes, ranges) if kind == ('L' if side > 0 else 'H')]
    if len(points) < 2:
        return None
    one, two = points[-2:]
    before = side * closes[max(one - SWING_DAYS, 0):one]
    if (len(before) < SWING_DAYS or two - one > SWING_DAYS or before.max() - side * closes[one] < SWING_FALL * ranges[one]
            or before.min() < side * closes[one] or side * (closes[two] - closes[one]) < SWING_HIGHER * ranges[two]):
        return None
    counts = np.flatnonzero(side * (closes[two + 1:] - closes[two]) >= PATTERN_SWING_ATR * ranges[two])
    return (two + 1 + int(counts[0]), one, two) if len(counts) else None


def early_stages(closes, highs, lows, ranges, zone_at, shape_at, last):
    """{number: (percent, price at which it is complete, direction)} of the situations that are forming on day `last`, from the
    values up to this day only. ranges: the average daily range with the day itself."""
    closes, highs, lows = closes[:last + 1], highs[:last + 1], lows[:last + 1]
    price, unit, found = closes[-1], ranges[last], {}
    if last < 21 or not unit > 0:
        return found

    def add(number, side, start, complete):
        way = side * (complete - start)
        share = side * (price - start) / way if way > 0 else 0
        if 0 < share < 1 and share > found.get(number, (0,))[0]:
            found[number] = (share, complete, side)

    shape = shape_at(last)
    if shape:   # from the last low (high) to a clear close beyond the neckline
        side = -1 if shape['top'] else 1
        add(SITUATION_NUMBERS[shape['name'].lower()], side, closes[last - shape['points'][-1][0]], shape['neck_now'] + side * unit / 2)
    for side in (1, -1):
        odd = 0 if side > 0 else 1
        zone = zone_at(last - 1)[odd]
        if zone:                                                           # breakout, fall below support: the last two ranges
            near = zone['high'] if side > 0 else zone['low']
            if (side * (closes[-21:-1] - near) <= 0).all():
                add(9 + odd, side, near - 2 * side * unit, near + side * BREAK_RANGE * unit)
        touch = lows if side > 0 else highs                                # turn at the zone on the other side
        for touched in range(last, max(last - TURN_DAYS_BACK, 20) - 1, -1):
            known = zone_at(touched - 1)[1 - odd]
            if not known:
                continue
            near, far = (known['high'], known['low']) if side > 0 else (known['low'], known['high'])
            away = side * (closes - near)
            if (side * (touch[touched] - near) <= ranges[touched] / 4 and (side * (closes[touched:] - far)).min() >= 0
                    and away[touched - 20:touched].max() >= TURN_BEFORE * ranges[touched] and away[touched:].max() < TURN_RANGE * unit):
                add(7 + odd, side, near, near + side * TURN_RANGE * unit)
        points = swing_points(closes, ranges[:last + 1])                   # higher low, lower high
        if len(points) >= 2 and points[-1][1] == ('H' if side > 0 else 'L') and points[-2][1] != points[-1][1]:
            one, between = int(points[-2][0]), int(points[-1][0])
            two = between + int((side * closes[between:]).argmin())
            earlier = side * closes[max(one - SWING_DAYS, 0):one]
            if (two < last and len(earlier) == SWING_DAYS and two - one <= SWING_DAYS and earlier.max() - side * closes[one] >= SWING_FALL * ranges[one]
                    and earlier.min() >= side * closes[one] and side * (closes[two] - closes[one]) >= SWING_HIGHER * ranges[two]):
                add(15 + odd, side, closes[two], closes[two] + side * PATTERN_SWING_ATR * ranges[two])
    return {number: (int(100 * share), complete, side) for number, (share, complete, side) in found.items()}


def shown_stages(at, last, done):
    """[(number, percent, price, direction, [(day, percent)] from the first of the days in a row on)] of the last day. at(day):
    early_stages() of that day; done: the numbers that are complete."""
    now, shown, days = at(last), [], {}
    for number, (percent, complete, side) in now.items():
        if number in done or percent < STAGE_UNTIL:
            continue
        values = []                                                        # newest first, back to the first day below STAGE_UNTIL
        for day in range(last, max(last - STAGE_BACK, 0), -1):
            days[day] = days.get(day) or at(day)
            value = days[day].get(number, (0,))[0]
            if value < STAGE_UNTIL:
                break
            values.append((day, value))
        values.reverse()
        first = next((k for k in range(len(values) - STAGE_ROWS + 1)
                      if all(value >= STAGE_FROM for _, value in values[k:k + STAGE_ROWS])), None)
        if first is not None:
            shown.append((number, percent, complete, side, values[first:]))
    return sorted(shown, key=lambda one: (-one[1], one[0]))


def find_situation(history, pattern=None, patterns=False):
    """The most important situation of the last day (find_situations), {} without one."""
    return main_situation(find_situations(history, pattern, patterns))


def main_situation(found):
    """The first of find_situations() for the message; {} without one. Not the marks CaSa only stores (no number)."""
    return next((one for one in found or () if one['number']), {})


def find_situations(history, pattern=None, patterns=False):
    """All situations of the last day, the most important first: dicts with number, name, direction, distance, kind, percent
    (None = complete), since (its day; None without dates) and, for an early stage, days [(date, percent)]. history: the
    long history with its indicators; pattern: its chart_pattern(); patterns: look for chart patterns that are still forming
    (stocks). direction 0: undecided or not complete.
    The order: (1) events of the last five days, the newest first, on the same day the order of the list `rank`; (2) back at an
    old zone; (3) early stages, the most complete first, then the lower number; (4) the narrow range. The phase comes last
    (situation_text). At the end two marks without a number that no message shows (the user, 23/12/2026: for a later look at
    the structure of a trend): higher high, lower low.
    Only values up to the last day of the history are used: a day in the past gives what CaSa would have said on it. It
    starts no alarm (the user, 23/12/2026: Chart Activity triggers, the user looks at the situation to judge the day)."""
    if len(history) < ACTIVITY_MIN_VALUES:
        return []
    day_range, wicks = atr14(history)
    if not day_range:   # an unchanged price
        return []
    closes = history['Price'].to_numpy(float)
    highs, lows = ((history[column].to_numpy(float) for column in ('PriceHigh', 'PriceLow')) if wicks else (closes, closes))
    before = np.r_[closes[0], closes[:-1]]
    ranges = pd.Series(np.maximum(highs, before) - np.minimum(lows, before)).rolling(14, min_periods=1).mean().to_numpy()
    with_day = ranges
    ranges = np.r_[ranges[0], ranges[:-1]]   # as known on the evening before each day
    price, last = closes[-1], len(closes) - 1
    prices = history[[column for column in ('Price', 'PriceHigh', 'PriceLow') if column in history]]   # small: many slices
    zones = {day: situation_zones(prices.iloc[:day + 1]) for day in range(max(last - BREAK_WATCH - EVENT_DAYS - 4, 14), last)}
    rank = ('failed', 'pattern completed', 'break', 'held', 'turn', 'gap', 'year', 'strong', 'second turn', 'record volume')
    events, states = [], []
    dates = pd.to_datetime(history['Date']).reset_index(drop=True) if 'Date' in history else None

    def entry(name, direction, distance, kind, day, percent=None, number=None):
        return {'number': SITUATION_NUMBERS[name] if number is None else number, 'name': name, 'direction': direction,
                'distance': distance, 'kind': kind, 'percent': percent, 'since': None if dates is None else dates.iloc[day]}

    def event(kind, day, name, direction, distance):
        if last - day < EVENT_DAYS:
            events.append((last - day, rank.index(kind), entry(name, direction, distance, kind, day)))

    def apart(level):   # "1.8%" above or below it; "just" above it instead of "0.0%"
        share = f"{abs(price / level - 1) * 100:.1f}%"
        return 'just' if share == '0.0%' else share

    if pattern:
        up = not pattern['top']
        side = 'above' if price > pattern['neck_now'] else 'below'
        neckline = f"{apart(pattern['neck_now'])} {side} the neckline"
        if pattern['status'] == 'breakout' and (side == 'above') == up:
            event('pattern completed', last - pattern['at'][0], pattern['name'].lower(), 1 if up else -1, neckline)

    for side, zone, other in ((1, 'resistance', 'support'), (-1, 'support', 'resistance')):
        beyond, inside = ('above', 'below') if side > 0 else ('below', 'above')
        for day, near, far in zone_breaks(closes, ranges, zones, side):
            back = np.flatnonzero(side * (closes[day + 1:] - far) < 0)      # closes on the old side of the whole zone
            if len(back):   # Wyckoff's upthrust and spring; later than 10 days it was a break and is lost now
                after = 1 + int(back[0])
                if after <= BREAK_WATCH and side * (price - far) < 0:
                    late = after > FAILED_WITHIN
                    event('failed', day + after, ('breakout lost' if late else 'failed breakout') if side > 0 else 'support regained', -side,
                          f"{apart(far)} {inside} {zone}" + (f", {after} days after the {'breakout' if side > 0 else 'fall'}" if late else ''))
                continue
            held = break_held(closes, day, near, ranges[day], side)
            if side * (price - near) > 0:
                event('break', day, 'breakout' if side > 0 else 'fall below support', side, f"{apart(near)} {beyond} {zone}")
                if held:
                    event('held', held, 'breakout held' if side > 0 else 'fall below support confirmed', side, f"{apart(near)} {beyond} {zone}")
            if last - day <= OLD_ZONE_DAYS and (side * (closes[day:] - near)).max() >= ranges[day] and side * (price - near) <= ranges[day] / 2:
                states.append((0, entry(f'back at the old {zone}', 0, f"{apart(near)} {beyond} it" if side * (price - near) > 0
                                        else 'in its price area', f'old {zone}', last)))

        # a turn at the zone on the other side: a rise (side 1) from a support, a fall from a resistance
        touch = lows if side > 0 else highs
        for day in range(last, last - EVENT_DAYS, -1):
            turned = None
            for touched in range(day, day - TURN_DAYS_BACK - 1, -1):
                known = zones.get(touched - 1, (None, None))[1 if side > 0 else 0]
                if not known or touched < 21:
                    continue
                near, far = (known['high'], known['low']) if side > 0 else (known['low'], known['high'])
                away = side * (closes - near)
                if (side * (touch[touched] - near) <= ranges[touched] / 4 and (side * (closes[touched:] - far)).min() >= 0
                        and away[day] >= TURN_RANGE * ranges[day] and (day == touched or away[touched:day].max() < TURN_RANGE * ranges[day])
                        and away[touched - 20:touched].max() >= TURN_BEFORE * ranges[touched] and away[-1] > 0):
                    turned = near
                    break
            if turned:
                event('turn', day, f'turn at {other}', side, f"{apart(turned)} {beyond} {other}")
                break

        # a move of several ranges within five days, by the range before it: the first day of it counts
        moved = np.r_[np.zeros(5), side * (closes[5:] - closes[:-5]) / np.maximum(ranges[1:-4], 1e-12)]
        if moved[-1] >= STRONG_RANGE:
            begin = last
            while begin > last - EVENT_DAYS and moved[begin - 1] >= STRONG_RANGE:
                begin -= 1
            event('strong', begin, 'strong rise' if side > 0 else 'sharp fall', side,
                  f"{abs(price / closes[-6] - 1) * 100:.1f}% {'up' if side > 0 else 'down'} in 5 days")

        turned = second_turn(closes, ranges, side)
        if turned and side * (price - closes[turned[2]]) > 0:
            _, one, two = turned
            when = f" of {pd.Timestamp(history['Date'].iloc[one]):%d/%m}" if 'Date' in history else ' before it'
            event('second turn', turned[0], 'higher low' if side > 0 else 'lower high', side,
                  f"{abs(closes[two] / closes[one] - 1) * 100:.1f}% {beyond} the {'low' if side > 0 else 'high'}{when}")

    # the volume of the day as a multiple of the usual one (the axis of the chart); None: unknown or not usable
    volumes = history['Volume'].tail(100) if 'Volume' in history else pd.Series(dtype=float)
    usual = usual_volume(volumes)
    usable = usual and 'VMA7' in history and math.isfinite(history['VMA7'].iloc[-1]) and math.isfinite(volumes.iloc[-1])
    times = volumes.iloc[-1] / usual if usable else None

    if wicks:   # crypto has no daily high and low, and no closed market
        usual_range = atr14(history.iloc[:-1])[0]
        paid = float(history['Dividend'].iloc[-1]) if 'Dividend' in history else 0.0
        floor = lows[-2] - (paid if math.isfinite(paid) else 0.0)   # on the ex-date the price falls by the dividend
        traded = f" on {times:.1f}x the usual volume" if times else ''
        if usual_range and lows[-1] - highs[-2] >= GAP_RANGE * usual_range:
            event('gap', last, 'gap up', 1, f"{(lows[-1] / highs[-2] - 1) * 100:.1f}%{traded}")
        elif usual_range and floor - highs[-1] >= GAP_RANGE * usual_range:
            event('gap', last, 'gap down', -1, f"{(1 - highs[-1] / floor) * 100:.1f}%{traded}")

    if len(closes) >= YEAR_VALUES:   # crypto trades every day: 250 days are about eight months, not 52 weeks
        year, span = closes[-YEAR_VALUES:-1], '52-week' if wicks else f'{YEAR_VALUES}-day'
        for side, word in ((1, 'high'), (-1, 'low')):
            top = (side * year).max()
            since = len(year) - int(np.flatnonzero(side * year == top)[-1])
            if side * price > top and since >= YEAR_PAUSE:
                event('year', last, f'new {span} {word}', side, f"the first in {since} days")

    if times and volumes.iloc[-1] > volumes.iloc[:-1].max():
        event('record volume', last, 'record volume', 0, f"{times:.1f}x the usual, the most in 100 days")

    if 'BB_Upper' in history:
        width = ((history['BB_Upper'] - history['BB_Lower']) / history['BB_Mid']).tail(NARROW_DAYS).to_numpy(float)
        if len(width) == NARROW_DAYS and np.isfinite(width).all() and width[-1] < width[:-1].min():
            states.append((2, entry('narrow price range', 0, 'the narrowest in 6 months' if wicks
                                    else f'the narrowest in {NARROW_DAYS} days', 'narrow range', last)))

    def once(ordered):   # the same name from two zones or two breaks of one: the first counts
        kept = {}
        for one in ordered:
            kept.setdefault(one['number'], one)
        return list(kept.values())

    events = once(one[2] for one in sorted(events, key=lambda one: one[:2]))
    states = once(one for _, one in sorted(states, key=lambda one: one[0]))

    def zone_at(day):
        if day not in zones:
            zones[day] = situation_zones(prices.iloc[:day + 1]) if day >= 14 else [None, None]
        return zones[day]

    def shape_at(day):
        return chart_pattern(history.iloc[:day + 1], statuses=('forming', 'waiting')) if patterns else None

    names = {number: name for name, number in reversed(SITUATION_NUMBERS.items())}
    stages = []
    for number, percent, complete, side, values in shown_stages(
            lambda day: early_stages(closes, highs, lows, with_day, zone_at, shape_at, day), last, {one['number'] for one in events}):
        amount = format_euro(complete) if complete >= 1 else format_euro_short(complete)
        stages.append({**entry(names[number], 0, f"complete {'above' if side > 0 else 'below'} {amount}", 'early stage',
                               values[0][0], percent),
                       'days': [] if dates is None else [(dates.iloc[day], value) for day, value in values]})

    marks = []   # no message: the newest confirmed high above the one before, the newest confirmed low below the one before
    points = swing_points(closes, with_day)
    for side, letter, name in ((1, 'H', 'higher high'), (-1, 'L', 'lower low')):
        same = [int(index) for index, kind, _ in points if kind == letter][-2:]
        if len(same) == 2 and side * (closes[same[1]] - closes[same[0]]) >= SWING_HIGHER * with_day[same[1]]:
            marks.append(entry(name, side, f"{abs(closes[same[1]] / closes[same[0]] - 1) * 100:.1f}%", 'mark', same[1], number=0))
    return (events + [one for one in states if one['kind'] != 'narrow range'] + stages
            + [one for one in states if one['kind'] == 'narrow range'] + marks)


def situation_name(found):
    """"No. 1 Double bottom", an early stage "No. 1 Potential double bottom (60%)"."""
    if found.get('percent') is not None:
        return f"No. {found['number']} Potential {found['name']} ({found['percent']}%)"
    name = found['name'][:1].upper() + found['name'][1:]
    return f"No. {found['number']} {name}" if found.get('number') else name


def situation_text(found, phase=None):
    """The situation in a message, always with its number and the phase (the user, 23/12/2026): "No. 9 Breakout, 1.8% above
    resistance, in a falling phase"; without one the phase alone: "No. 25 Sideways phase".
    phase: phases.newest(); without it (crypto: no daily high and low) and without a situation "no situation detected"."""
    shown = found or phase
    if not shown:
        return 'no situation detected'
    parts = [situation_name(shown), shown['distance']]
    if found and phase:
        parts.append(f"in a {phase['label']} phase")
    return ', '.join(part for part in parts if part)


def situation_prompt_text(situations, phase=None, last=None):
    """Every situation of the day and the phase for the Guide request, with the days they began (the same facts as the block
    "Situation" of the message, situation_details). situations: find_situations(); last: the last day of the data."""
    found = [one for one in situations or () if one['number']]

    def since(one):
        if one.get('longer'):
            return ', for 100 days or longer'
        day = one.get('since')
        return '' if day is None or one['percent'] is not None else (
            f", since {day:%d/%m/%Y}" if last is None or day < pd.Timestamp(last) else ', new on the last day')
    if not found and not phase:
        return 'none that CaSa names'
    text = '; '.join(', '.join(part for part in (situation_name(one), one['distance']) if part) + since(one)
                     for one in found) or 'no event'
    if phase:
        text += (f". Phase of the price: {situation_name(phase)}{since(phase)} (at most the last 100 days; not the same as "
                 f"'Market phase', which compares the price with its 50- and 200-day averages: the two can differ without a conflict)")
    text += " (CaSa's own numbers and names for what happened, the most important first: descriptions, no signals"
    if any(one['percent'] is not None for one in found):
        text += '; a percentage is the part of the way that is done, no chance'
    return text + ')'


def situation_short(found, phase=None):
    """The line at the top of a message: number and name only, the details stand in the folded part (the user, 23/12/2026)."""
    shown = found or phase
    return situation_name(shown) if shown else 'no situation detected'


# One plain sentence per number for the folded part, as in docs/situations.md
SITUATION_MEANINGS = {
    1: 'The price fell twice to about the same low and then rose clearly above the high between the two lows.',
    2: 'The price rose twice to about the same high and then fell clearly below the low between the two highs.',
    3: 'The price fell three times to about the same low and then rose clearly above the highs between them.',
    4: 'The price rose three times to about the same high and then fell clearly below the lows between them.',
    5: 'Three lows, the middle one clearly the deepest, then a clear rise above the line over them.',
    6: 'Three highs, the middle one clearly the highest, then a clear fall below the line under them.',
    7: 'The price fell to a support, did not break through it and has clearly left it upwards.',
    8: 'The price rose to a resistance, did not break through it and has clearly left it downwards.',
    9: 'The price closed clearly above a resistance that had held for at least 20 days.',
    10: 'The price closed clearly below a support that had held for at least 20 days.',
    11: 'After a breakout the price came back to the old resistance and turned up there again.',
    12: 'After a fall below a support the price came back up to it and turned down there again.',
    13: 'The price fell below a support and is back above it.',
    14: 'The price broke through a resistance and was back below it within ten days.',
    15: 'After a large fall the price made a second low that is higher than the first.',
    16: 'After a large rise the price made a second high that is lower than the first.',
    17: 'Within five days the price rose as far as it usually moves in four whole days.',
    18: 'Within five days the price fell as far as it usually moves in four whole days.',
    19: 'On this day the price stayed clearly above everything of the day before.',
    20: 'On this day the price stayed clearly below everything of the day before.',
    21: 'The highest closing price of this time, and the first one for at least 20 days.',
    22: 'The lowest closing price of this time, and the first one for at least 20 days.',
    23: 'The price climbs, with small dips in between.',
    24: 'The price falls, with small rebounds in between.',
    25: 'The price moves up and down without getting anywhere.',
    26: 'The price moves less than at any time in the last six months.',
    27: 'The price has come back to a resistance it had broken through. It is open whether it holds from above.',
    28: 'The price has come back to a support it had fallen below. It is open whether it holds from below.',
    29: 'The price stayed above a resistance for more than ten days and then fell back below it.',
    30: 'More was traded than on any of the last 100 days.',
    31: 'No longer given: the newest phase always has one of the three names.'}   # kept for older rows of situations.csv


def situation_link(found):
    """The name with its number as a link to its block in docs/situations.md (Telegram HTML)."""
    title = 'fall confirmed' if found['number'] == 12 else found['name'].replace('250-day', '52-week')
    anchor = f"no-{found['number']}-{title.replace(' ', '-')}"
    return f'<a href="{GLOSSARY_URL.replace("glossary.md", "situations.md")}#{anchor}">{html.escape(situation_name(found))}</a>'


CHART_SHAPES = 6      # SITUATION_NUMBERS 1 to 6 are chart patterns, the others events
DETAILS_MAX = 3500   # visible characters of analysis_details(): Telegram takes 4096, the caller adds the trigger and the risk


def situation_details(situations, phase=None, pattern=None, last=None, brief=False, trend=None):
    """The block "Situation" of the folded part (Telegram HTML; the user, 23 and 24/12/2026): the phase, each event of the
    day and the chart pattern, below each other and each with its number; what there is not is left out, '' without any.
    situations: find_situations(); pattern: chart_pattern(); last: the last day; trend: 1 up, 0 unclear, -1 down (line 1).
    brief: without the sentences on the meaning (a very long message)."""
    found = [one for one in situations or () if one['number']]
    shapes = [one for one in found if one['number'] <= CHART_SHAPES]

    def explained(one):
        parts = [situation_link(one)] + ([html.escape(one['distance'], quote=False)] if one['distance'] else [])
        since = one.get('since')
        if one.get('longer'):
            parts.append('for 100 days or longer')
        elif since is not None and one['percent'] is None and (last is None or since < pd.Timestamp(last)):
            parts.append(f'since {since:%d/%m}')
        meaning = SITUATION_MEANINGS[one['number']]
        return ', '.join(parts) + '.' + ('' if brief else f' {meaning}' if one['percent'] is None else
                                         f' Complete would mean: {meaning[:1].lower() + meaning[1:]}')

    lines = []
    if phase:
        line = f'Phase: {explained(phase)}'
        if trend is not None and trend != phase['direction'] and not brief:   # "downtrend" above "sideways" is no contradiction
            # 200 days are the basis of the trend, 100 the window of the phases, the phase itself is often much shorter
            line += ' The trend (1) uses the 200-day average, ' + (
                'the phase at most the last 100 days.' if phase.get('longer') or phase.get('since') is None
                else f"this phase only began on {phase['since']:%d/%m}.")
        lines.append(line)
    lines += [f'Event: {explained(one)}' for one in found if one not in shapes]
    if pattern:   # its own sentence says more than the stage: the day, the price that completes or ends it
        same = next((one for one in shapes if one['name'] == pattern['name'].lower()), None)
        shapes = [one for one in shapes if one is not same]
        lines.append('Chart pattern: ' + pattern_details(pattern, same))
    lines += [f'Chart pattern: {explained(one)}' for one in shapes]
    if any(one['percent'] is not None for one in found):
        lines.append('The percentage is the part of the way that is done, no probability.')
    return '\n'.join([f"<b>{glossary_link('Situation', 'situation')} (beta)</b>"] + lines) if lines else ''


def pattern_details(pattern, stage=None):
    """The sentence of chart_pattern() for the folded part (Telegram HTML): the name as a link with its number (stage: the
    early stage or the event of the same name, with its percentage) and without the result of the backtest (glossary)."""
    text = pattern['sentence'].replace(PATTERN_CAVEAT, '').strip().replace('dashed neckline', 'dashed line in the chart')
    match = re.fullmatch(r'(Possible )?([A-Za-z ]+) \((.+?)\)(, not confirmed yet)?\. (.+)', text)
    if not match:
        return html.escape(text, quote=False)
    early, _, meaning, _, rest = match.groups()
    name = pattern['name'].lower()
    link = situation_link(stage or {'number': SITUATION_NUMBERS[name], 'name': name, 'percent': None})
    if early and not stage:
        link = link.replace(f' {name[:1].upper()}{name[1:]}</a>', f' Potential {name}</a>')
    return (f"{link}{', not confirmed yet' if early else ''}. {html.escape(meaning[:1].upper() + meaning[1:], quote=False)}. "
            f"{html.escape(rest, quote=False)}")


def score_signals(df):
    """Position of RSI14, SMA7, VMA7, ROC5, VROC5 within the last 100 values: (signals -3..+3, quantiles)."""
    signals, quantiles = {}, {}
    for column in ('RSI14', 'SMA7', 'VMA7', 'ROC5', 'VROC5'):
        count, quantile = calc_stat_limits(df, column, window=100, invert=(column == 'RSI14'))
        # Missing volume gives no usable momentum: rate it neutral.
        # A missing price indicator, however, must show up as a data error.
        if not math.isfinite(count) or not math.isfinite(quantile):
            if column in ('VMA7', 'VROC5'):
                count, quantile = 0, float('nan')
            else:
                raise ValueError(f"Not enough data for {column}.")
        signals[column], quantiles[column] = int(count), quantile
    return signals, quantiles


PERCENTILE_STEPS = 5          # squares per bar; an emoji is about two characters wide on
                              # the phone: 5 keep a line at about 36 characters, one line on the phone
# Empty square: the white square with the emoji sign U+FE0F, as from 12/12/2026 to beta 0.1.38b10 (the user's
# choice, 22/12/2026). A real bot message with nine candidates on the user's Windows PC that day: in a <pre>
# block only U+1F533 (white square button, has a border) and U+1F7EB (brown) were as wide as the coloured
# squares; U+2B1C and U+2B1B with or without U+FE0F, U+2591, spaces and U+3000 were narrower, so the column
# behind the bar is not in line there. The user saw all of them and keeps this one. Do not change it on a guess;
# test with a real bot message (a pasted message is drawn differently).
PERCENTILE_EMPTY = '\u2b1c\ufe0f'
# The bar is a rating in five steps (the user, 23/12/2026, for beginners): the fuller the better, and the colour always
# fits the length: 1 or 2 squares red, 3 yellow, 4 or 5 green. Before, the length was the place of the value and the
# colour its rating: a low RSI showed one green square, a high one four red ones.
# colour of the filled squares: 1 = good for the asset, 0 = neutral, -1 = bad
PERCENTILE_COLOURS = {1: '🟩', 0: '🟨', -1: '🟥'}


# ── Quality of a company (yearly accounts from Yahoo, kept for 7 days in fundamentals_cache.json) ──────────
# Four figures, each ranked against the stocks of assets.ini: Profit = gross profit / total assets (Novy-Marx
# 2013, the best documented quality figure, also for growth stocks), Safety = Altman Z'' (book values, all
# industries; > 2.6 safe, 1.1-2.6 grey, < 1.1 risk), Price = EV/EBITDA (lower = cheaper), Growth = revenue
# growth of the last year. Not for ETFs; Profit, Safety and Price not for banks, insurers and asset managers,
# Profit and Safety not for exchanges with a clearing house (financial_kind). Information only: the studies
# measure about 12 months, not 3 (docs/dev/decisions.md).
# For the AI only (not ranked, not in the message): cash conversion (free cash flow / net income over the years
# Yahoo has, about 4), EV/EBITDA at the past year-ends (is it cheap against its own past, not only against
# other companies?) and the growth the price assumes, compared with how often companies of that size reached it
# (what is priced in already? Expectations Investing and the Base Rate Book, docs/dev/decisions.md).
QUALITY_FILE = 'fundamentals_cache.json'
QUALITY_DAYS = 7
QUALITY_MIN_PEERS = 10   # fewer stocks with a figure: no bar (a rank among few says little)
# The comparison group is a fixed list that comes with CaSa (12/12/2026; before: the stocks of assets.ini, a
# one-sided group, mostly industry and technology): per sector the largest companies listed in the USA and in
# Europe (backtests/quality_list.py, docs/dev/decisions.md). Their figures are loaded at night, each once a week.
QUALITY_LIST_FILE = 'quality_list.txt'   # in the program folder (it comes with CaSa), not in data
QUALITY_LIST_PAUSE = 2      # seconds between two stocks of the night job (Yahoo slows down fast requests)
QUALITY_LIST_FAILURES = 5   # failures in a row: the night job stops, the rest follows the next night
quality_peers = []      # symbols of the comparison list, set by main.update_quality
_quality = None          # symbol -> figures, loaded from QUALITY_FILE on first use


def _quality_store():
    global _quality
    if _quality is None:
        try:
            with open(QUALITY_FILE, encoding='utf-8') as file:
                _quality = json.load(file)
        except (OSError, ValueError):
            _quality = {}
    return _quality


def _save_quality():
    try:
        with open(QUALITY_FILE + '.tmp', 'w', encoding='utf-8') as file:
            json.dump(_quality_store(), file)
        os.replace(QUALITY_FILE + '.tmp', QUALITY_FILE)
    except OSError as error:
        log_print(f"{QUALITY_FILE} could not be written: {error}", 'WARN')


def _statement(frame, rows, column=0):
    """A value of a Yahoo statement (column 0 = latest year); None when missing."""
    for row in rows:
        if frame is not None and not frame.empty and row in frame.index and frame.shape[1] > column:
            value = frame.loc[row].iloc[column]
            if pd.notna(value):
                return float(value)
    return None


def _eur_rate(currency):
    """1 unit of currency in EUR (GBp/GBX: pence)."""
    factor = 0.01 if currency in ('GBp', 'GBX') else 1.0
    currency = 'GBP' if currency in ('GBp', 'GBX') else currency
    if currency == 'EUR':
        return factor
    return factor * float(_fx_rates(currency, '5d')['Rate'].iloc[-1])


def _yearly(frame, rows):
    """One row of a Yahoo statement as {year-end date: value} without empty years; {} when missing."""
    for row in rows:
        if frame is not None and not frame.empty and row in frame.index:
            values = frame.loc[row]
            return {pd.Timestamp(day).normalize(): float(value) for day, value in values.items() if pd.notna(value)}
    return {}


def cash_conversion(cash_flow, income):
    """Free cash flow / net income over the years both statements have, as (ratio, years). About 1 or more:
    the profit arrives as money; far below 1: much of it goes into investment or stays on paper. ('loss', years)
    when the net income of these years is a loss together, None without data."""
    free = _yearly(cash_flow, ('Free Cash Flow',))
    net = _yearly(income, ('Net Income', 'Net Income Common Stockholders'))
    years = sorted(set(free) & set(net))
    if not years:
        return None
    total = sum(net[day] for day in years)
    if total <= 0:
        return 'loss', len(years)
    return sum(free[day] for day in years) / total, len(years)


def past_valuation(closes, income, balance, cap_now):
    """EV/EBITDA at the past year-ends as [(year, value)], oldest first. Rough: the market value then is the
    market value now (in the currency of the accounts) times close then / close now (split-adjusted closes,
    share buybacks and exchange rates of then ignored), plus debt minus cash of that year-end."""
    if closes is None or closes.empty or not cap_now:
        return []
    closes = closes.dropna()
    if closes.index.tz is not None:
        closes.index = closes.index.tz_localize(None)
    ebitda = _yearly(income, ('EBITDA', 'Normalized EBITDA'))
    debt = _yearly(balance, ('Total Debt',))
    cash = _yearly(balance, ('Cash Cash Equivalents And Short Term Investments', 'Cash And Cash Equivalents'))
    now = closes.iloc[-1]
    values = []
    for day in sorted(ebitda):
        before = closes[closes.index <= day]   # the last close on or before the year-end
        if ebitda[day] <= 0 or day not in debt or day not in cash or before.empty or day < closes.index[0]:
            continue
        values.append((day.year, (cap_now * before.iloc[-1] / now + debt[day] - cash[day]) / ebitda[day]))
    return values


def statement_valuation(income, balance, cap_now):
    """EV/EBITDA now on the basis of past_valuation: the market value now plus debt minus cash of the last
    year-end, over the EBITDA of that year (the same rows of the yearly accounts). Yahoo's own figure (info
    'ebitda', the last 12 months by its own definition) is often far from the statements - more than 20 % for
    33 of 92 companies of the comparison list on 13/12/2026 (Itochu 0.6x, Netflix 0.5x, Nvidia 1.7x) - so the
    own past is compared with this value, not with 'price'. None without data or with an operating loss."""
    if not cap_now:
        return None
    ebitda = _yearly(income, ('EBITDA', 'Normalized EBITDA'))
    debt = _yearly(balance, ('Total Debt',))
    cash = _yearly(balance, ('Cash Cash Equivalents And Short Term Investments', 'Cash And Cash Equivalents'))
    if not ebitda:
        return None
    last = max(ebitda)   # one year-end for all three figures
    if ebitda[last] <= 0 or last not in debt or last not in cash:
        return None
    return (cap_now + debt[last] - cash[last]) / ebitda[last]


# Analysts' profit estimates per share (Yahoo, their average) for this and the next fiscal year and how they changed
# in 90 days, for the AI: prices move when the expectations for the coming years change, not with today's earnings
# or a P/E of the next 12 months (Rappaport & Mauboussin, "The Trouble with Earnings and Price/Earnings Multiples",
# 2001; Mauboussin & Callahan, "Market-Expected Return on Investment", 2021). Yahoo has no year after the next.
ESTIMATE_PERIODS = ('0y', '+1y')
ESTIMATE_DIFFERS = 0.03   # more than 3 % between Yahoo's two tables: not the same estimate


def estimate_trend(symbol):
    """'fiscal year to 12/2026: 33.50 EUR per share (90 days ago 37.24, -10 %); fiscal year to 12/2027: ...
    (average of 21 analysts, Yahoo)' for the AI; None without estimates (ETF, commodity, small company, Yahoo not
    reachable). One request to Yahoo, only when a Guide request is made."""
    if is_commodity(symbol) or is_etf(symbol):
        return None
    try:   # the public tables of yfinance leave out the end of each period: its raw earningsTrend module has it
        trend = yf.Ticker(symbol)._analysis._fetch_earnings_trend().get('trend') or []
    except Exception:
        return None
    parts, analysts = [], []
    for item in trend:
        period = item.get('period')
        values = item.get('epsTrend') or {}
        now = (values.get('current') or {}).get('raw')
        if period not in ESTIMATE_PERIODS or now is None:
            continue
        end = str(item.get('endDate') or '')
        label = (f"fiscal year to {end[5:7]}/{end[:4]}" if len(end) >= 7 else
                 'this fiscal year' if period == '0y' else 'next fiscal year')
        # Yahoo keeps the estimate in two tables. After the yearly results the one with the change can still hold the finished
        # year (seen on 25/12/2026, 13 % too low under the new year): then the other one counts, without a change
        mean = ((item.get('earningsEstimate') or {}).get('avg') or {}).get('raw')
        differs = mean is not None and abs(mean - now) > ESTIMATE_DIFFERS * abs(mean)
        text = f"{label}: {mean if differs else now:.2f} {values.get('epsTrendCurrency') or ''}".rstrip() + " per share"
        before = None if differs else (values.get('90daysAgo') or {}).get('raw')
        if differs:
            text += " (change in 90 days unknown: Yahoo's two tables disagree)"
        if before is not None:   # a change in % only between two profits (not from or to a loss)
            change = f", {(now / before - 1) * 100:+.0f} %" if before > 0 and now > 0 else ''
            text += f" (90 days ago {before:.2f}{change})"
        parts.append(text)
        count = ((item.get('earningsEstimate') or {}).get('numberOfAnalysts') or {}).get('raw')
        if count:
            analysts.append(int(count))
    if not parts:
        return None
    source = f"average of {max(analysts)} analysts, Yahoo" if analysts else 'Yahoo'
    return '; '.join(parts) + f" ({source})"


# Growth the price assumes (Mauboussin & Rappaport, "Expectations Investing": read the expectations in the price
# instead of forecasting): free cash flow grows IMPLIED_YEARS years at the rate searched, then IMPLIED_FINAL % a
# year forever, discounted at IMPLIED_RETURN %. Rough on purpose: one free cash flow (last year), one return.
IMPLIED_RETURN = 8.0      # % a year a buyer expects (about the long-run return of stock markets)
IMPLIED_FINAL = 2.5       # % a year after the first years (about inflation plus a little)
IMPLIED_YEARS = 10
IMPLIED_RANGE = (-30.0, 60.0)   # searched growth in % a year; beyond it the text says "more than" / "less than"
BASE_RATE_INFLATION = 2.0  # % a year: the base rates are after inflation, the implied growth is not
IMPLIED_LOW_CASH = 0.5    # free cash flow below half the net income of the same period: an unusually low start
USD_2015 = 1.4            # US consumer prices of today / 2015 (about): the size classes are in dollars of 2015
# Mauboussin, Callahan & Majd, "The Base Rate Book" (Credit Suisse, 2016), exhibit 4: sales growth over 10 years
# (a year, after inflation) of the 1,000 largest listed companies 1950-2015, by size. Per class: sales from (million
# dollars of 2015), median growth in %, share of companies in % per group of BASE_RATE_EDGES (below -25 and above
# 45 taken as 5 points wide). The class from 325 million adds up to 89 % in the book: shares are scaled to 100 %.
BASE_RATE_EDGES = (-30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
BASE_RATES = (
    (0, 9.8, (0.0, 0.0, 0.2, 0.5, 0.7, 3.5, 16.7, 29.3, 20.4, 10.5, 6.2, 4.2, 2.7, 1.8, 1.1, 2.1)),
    (325, 6.7, (0.0, 0.0, 0.1, 0.5, 1.6, 5.8, 24.3, 32.1, 14.9, 5.2, 2.5, 1.1, 0.7, 0.2, 0.1, 0.1)),
    (700, 5.7, (0.2, 0.1, 0.2, 0.8, 2.2, 9.2, 31.9, 32.1, 14.8, 4.9, 2.0, 1.1, 0.3, 0.1, 0.0, 0.0)),
    (1250, 5.1, (0.0, 0.1, 0.4, 0.7, 1.8, 9.8, 36.8, 31.2, 12.3, 4.0, 1.6, 0.7, 0.3, 0.1, 0.2, 0.1)),
    (2000, 4.5, (0.0, 0.1, 0.1, 0.4, 2.6, 12.1, 40.0, 28.8, 9.8, 4.1, 1.1, 0.8, 0.1, 0.1, 0.1, 0.0)),
    (3000, 4.1, (0.0, 0.0, 0.0, 0.8, 2.6, 15.0, 40.1, 28.1, 8.7, 3.2, 0.8, 0.4, 0.0, 0.0, 0.0, 0.0)),
    (4500, 3.7, (0.0, 0.1, 0.1, 1.0, 4.1, 15.5, 40.8, 26.5, 7.7, 2.7, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0)),
    (7000, 3.2, (0.0, 0.1, 0.6, 1.0, 4.4, 18.5, 40.8, 25.1, 6.3, 2.1, 0.7, 0.3, 0.1, 0.0, 0.0, 0.0)),
    (12000, 2.7, (0.0, 0.1, 0.5, 1.4, 5.7, 20.2, 41.7, 20.8, 6.3, 2.5, 0.6, 0.1, 0.1, 0.0, 0.0, 0.1)),
    (25000, 1.8, (0.1, 0.2, 0.8, 2.5, 9.0, 22.9, 37.1, 20.2, 5.8, 1.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0)),
    (50000, 1.1, (0.0, 0.3, 1.0, 3.1, 9.8, 26.9, 37.8, 17.2, 3.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
)


def latest_free_cash(flows, income, trailing=None, trailing_net=None):
    """(free cash flow, period end as 'YYYY-MM-DD', 'ttm' or 'year', net income of the same period) as the start of
    the growth the price assumes: the last 12 months (Yahoo's trailing cash flow, `trailing`) when they end after the
    last yearly accounts, otherwise the last year. One large US company 12/2026: the year 2025 positive, the 12
    months to 30/09/2026 clearly negative - the older year made the price look as if it assumed 43 % a year. The net income of the 12
    months comes from Yahoo's info (`trailing_net`), of a year from the income statement; None when missing.
    (None, None, None, None) without a free cash flow."""
    yearly = _yearly(flows, ('Free Cash Flow',))
    recent = _yearly(trailing, ('Free Cash Flow',))
    if recent and (not yearly or max(recent) > max(yearly)):
        end = max(recent)
        return recent[end], f"{end:%Y-%m-%d}", 'ttm', trailing_net
    if not yearly:
        return None, None, None, None
    end = max(yearly)
    net = _yearly(income, ('Net Income', 'Net Income Common Stockholders')).get(end)
    return yearly[end], f"{end:%Y-%m-%d}", 'year', net


def free_cash_period(figures):
    """'the 12 months to 30/09/2026', 'the year to 31/12/2025' or 'the last year' (figures saved before
    20/12/2026)."""
    end, kind = figures.get('fcf_end'), figures.get('fcf_kind')
    if not end or kind not in ('ttm', 'year'):
        return 'the last year'
    return f"the {'12 months' if kind == 'ttm' else 'year'} to {pd.Timestamp(end):%d/%m/%Y}"


def implied_growth(cap, fcf, rate=IMPLIED_RETURN, final=IMPLIED_FINAL, years=IMPLIED_YEARS):
    """Yearly growth of free cash flow in % for `years` years (then `final` % forever) at which the cash flows,
    discounted at `rate` %, are worth the market value `cap` (both in the currency of the accounts). inf / -inf
    beyond IMPLIED_RANGE; None when the market value or the free cash flow is missing or not positive."""
    if not cap or not fcf or cap <= 0 or fcf <= 0:
        return None
    discount, after = rate / 100, final / 100

    def value(growth):
        flow, total = fcf, 0.0
        for year in range(1, years + 1):
            flow *= 1 + growth / 100
            total += flow / (1 + discount) ** year
        return total + flow * (1 + after) / (discount - after) / (1 + discount) ** years

    low, high = IMPLIED_RANGE
    if value(high) < cap:
        return float('inf')
    if value(low) > cap:
        return float('-inf')
    for _ in range(60):   # the value rises with the growth: halve the range until it is exact enough
        middle = (low + high) / 2
        low, high = (middle, high) if value(middle) < cap else (low, middle)
    return (low + high) / 2


def base_rate(sales_usd, growth):
    """(share, median): the share in % of companies with sales like `sales_usd` (dollars of today) whose sales grew
    at least `growth` % a year after inflation over 10 years, and the median growth of that size class (Base Rate
    Book). None without sales."""
    if not sales_usd or sales_usd <= 0:
        return None
    millions = sales_usd / USD_2015 / 1e6
    _, median, shares = [row for row in BASE_RATES if millions >= row[0]][-1]
    reached = sum(share * min(1.0, max(0.0, (high - growth) / (high - low)))   # a group counts by the part above
                  for low, high, share in zip(BASE_RATE_EDGES, BASE_RATE_EDGES[1:], shares))
    return reached / sum(shares) * 100, median


def _change_since(prices, moment):
    """Last price / price on the day of `moment` (epoch seconds) from CaSa's price table (columns Date and
    PriceNative): moves the market value of the cached figures to today. None when it cannot be compared."""
    if prices is None or len(prices) == 0 or 'Date' not in prices or 'PriceNative' not in prices:
        return None
    native = prices['PriceNative'].to_numpy(dtype=float)
    then = native[local_days(prices['Date']) <= pd.Timestamp.fromtimestamp(moment).normalize()]
    if len(then) == 0 or not then[-1] > 0 or not native[-1] > 0:
        return None
    return float(native[-1] / then[-1])


def implied_text(figures, prices=None):
    """'growth the price assumes (...): free cash flow +12 % a year for 10 years; base rate: ...' for the AI.
    The market value of the cached figures is moved to the last price of `prices` (CaSa's price table). None
    without data (ETF, bank, no free cash flow, old cache entry)."""
    fcf, cap = figures.get('fcf'), figures.get('cap_books')
    if fcf is None or not cap:
        return None
    period = free_cash_period(figures)
    if fcf <= 0:
        return f"growth the price assumes: not computable, free cash flow was negative in {period}"
    growth = implied_growth(cap * (_change_since(prices, figures.get('time', 0)) or 1.0), fcf)
    head = (f"growth the price assumes (rough: the free cash flow of {period}, an expected return of "
            f"{IMPLIED_RETURN:.0f} % a year, {IMPLIED_FINAL} % a year after year {IMPLIED_YEARS}): ")
    net = figures.get('fcf_net')
    low = (f"; this free cash flow was only {fcf / net * 100:.0f} % of the net income of the same period (heavy "
           f"investment, a cyclical low?), so the figure overstates the growth needed"
           if net and net > 0 and fcf < IMPLIED_LOW_CASH * net else '')
    if growth == float('inf'):
        return head + (f"free cash flow more than {IMPLIED_RANGE[1]:+.0f} % a year for {IMPLIED_YEARS} years - "
                       f"more than almost any company of its size reached") + low
    if growth == float('-inf'):
        return head + f"free cash flow shrinking by more than {-IMPLIED_RANGE[0]:.0f} % a year" + low
    text = head + f"free cash flow {growth:+.0f} % a year for {IMPLIED_YEARS} years"
    real = ((1 + growth / 100) / (1 + BASE_RATE_INFLATION / 100) - 1) * 100
    rate = base_rate(figures.get('sales_usd'), real)
    if rate:
        share, median = rate
        shown = 'under 1' if share < 1 else f"{share:.0f}"
        text += (f"; base rate: {shown} % of companies with similar sales reached sales growth of at least "
                 f"{real:+.0f} % a year after inflation over 10 years (median {median:+.1f} %; Base Rate Book, "
                 f"1950-2015)")
    return text + low


def _same_year(inc, bal, column):
    """The column of the balance sheet with the year-end of the income statement's `column` (a few days apart
    count as the same); None when the balance sheet has no such year."""
    if inc is None or bal is None or inc.empty or bal.empty or inc.shape[1] <= column:
        return None
    day = pd.Timestamp(inc.columns[column]).normalize()
    gaps = [abs((pd.Timestamp(value).normalize() - day).days) for value in bal.columns]
    best = min(range(len(gaps)), key=gaps.__getitem__)
    return best if gaps[best] <= 7 else None


def _strength(inc, bal, column=0):
    """Profit (gross profit / total assets in %) and safety (Altman Z'') of one year of the accounts
    (column 0 = latest year, 1 = the year before); None where a row is missing. The balance sheet of the same
    year-end as the income statement, by date and not by column (ChatGPT review F09, 13/12/2026: Yahoo's two
    statements could end on different days, e.g. a new income statement before its balance sheet, and the
    figures would mix two years)."""
    other = _same_year(inc, bal, column)
    if other is None:
        return None, None
    assets = _statement(bal, ('Total Assets',), other)
    liabilities = _statement(bal, ('Total Liabilities Net Minority Interest', 'Total Liabilities'), other)
    gross = _statement(inc, ('Gross Profit',), column)
    profit = gross / assets * 100 if gross is not None and assets else None
    parts = (_statement(bal, ('Working Capital',), other), _statement(bal, ('Retained Earnings',), other),
             _statement(inc, ('EBIT', 'Operating Income'), column),
             _statement(bal, ('Stockholders Equity', 'Total Equity Gross Minority Interest'), other))
    safety = None
    if assets and liabilities and None not in parts:
        working, retained, ebit, equity = parts
        safety = 6.56 * working / assets + 3.26 * retained / assets + 6.72 * ebit / assets + 1.05 * equity / liabilities
    return profit, safety


# Banks, insurers and asset managers: their balance sheet is mostly money of customers, so gross profit / assets
# and Altman Z'' say nothing (Novy-Marx 2013 and Altman leave financial companies out), EV/EBITDA neither (debt
# is their raw material). Yahoo puts card networks, payment and data companies (Visa, Mastercard, PayPal,
# S&P Global, Moody's, MSCI) into the same sector, with the accounts of an ordinary company: they get all four
# figures (ChatGPT review 13/12/2026). Exchanges with a clearing house hold the margins of their members on their
# balance sheet: revenue was 1-9 % of total assets (CME, ICE, Deutsche Börse, LSEG on 13/12/2026, Profit 1-5 %,
# Altman Z'' 0.1-1.1, "risk") against 25-62 % for the card and data companies and Nasdaq and Cboe; their
# EV/EBITDA was normal (17-23x).
FINANCIAL_ORDINARY = ('Credit Services', 'Financial Data & Stock Exchanges')   # Yahoo industries
FINANCIAL_TURNOVER = 0.15   # revenue / total assets below it: the balance sheet holds the money of others


def financial_kind(info, inc, bal):
    """None for an ordinary company (all four figures), 'bank' for banks, insurers, asset managers and lenders
    (no Profit, Safety and Price), 'exchange' for an exchange with a clearing house (no Profit and Safety)."""
    if info.get('sector') != 'Financial Services':
        return None
    industry = info.get('industry') or ''
    rows = inc is not None and bal is not None and 'Gross Profit' in inc.index and 'Working Capital' in bal.index
    revenue = _statement(inc, ('Total Revenue', 'Operating Revenue'))
    assets = _statement(bal, ('Total Assets',))
    if industry in FINANCIAL_ORDINARY and rows and revenue and assets and revenue / assets >= FINANCIAL_TURNOVER:
        return None
    return 'exchange' if industry == 'Financial Data & Stock Exchanges' and rows else 'bank'


def fetch_quality(symbol):
    """The four figures of a stock from Yahoo (info, income statement, balance sheet). None for an ETF.
    Market values are converted into the currency of the statements (TSMC: USD price, TWD accounts)."""
    ticker = yf.Ticker(symbol)
    info = ticker.info or {}
    if info.get('quoteType') == 'ETF':
        return {'time': time.time(), 'etf': True}
    inc, bal = ticker.income_stmt, ticker.balance_sheet
    financial = financial_kind(info, inc, bal)
    # not for financial companies; the year before shows whether the company gets stronger or weaker (Piotroski 2000:
    # changes, not only levels - an edge mainly for small companies, here only information for the AI)
    profit, safety = (None, None) if financial else _strength(inc, bal)
    profit_before, safety_before = (None, None) if financial else _strength(inc, bal, 1)
    price = cap_books = None
    ebitda, cap = info.get('ebitda'), info.get('marketCap')
    trade, books = info.get('currency') or '', info.get('financialCurrency') or ''
    if cap and trade and books:
        try:   # marketCap is in the main unit (GBP for London, not pence)
            cap_books = cap * _eur_rate('GBP' if trade in ('GBp', 'GBX') else trade) / _eur_rate(books)
        except (ValueError, IndexError, KeyError):
            cap_books = None
    if ebitda and cap and trade and books and financial != 'bank':
        if ebitda <= 0:
            price = 'loss'
        elif cap_books is not None:
            price = (cap_books + (info.get('totalDebt') or 0) - (info.get('totalCash') or 0)) / ebitda
    cash = past = past_now = fcf = fcf_end = fcf_kind = fcf_net = statement_ebitda = None
    if not financial:   # free cash flow and EV/EBITDA say little for banks and insurers
        try:   # two more requests; an error keeps the other figures
            flows = ticker.cashflow
            cash = cash_conversion(flows, inc)
            try:   # the last 12 months (one more request); without them the last year
                trailing = getattr(ticker, 'ttm_cashflow', None)
            except Exception as error:
                trailing = None
                log_print(f"Free cash flow of the last 12 months of {symbol} not available: {error}", level_of(error))
            # the start of the growth the price assumes
            fcf, fcf_end, fcf_kind, fcf_net = latest_free_cash(flows, inc, trailing, info.get('netIncomeToCommon'))
            past = past_valuation(ticker.history(period='5y', auto_adjust=False)['Close'], inc, bal, cap_books)
            past_now = statement_valuation(inc, bal, cap_books)
            yearly = _yearly(inc, ('EBITDA', 'Normalized EBITDA'))
            statement_ebitda = yearly[max(yearly)] if yearly else None   # to move past_now to today's price
        except Exception as error:
            log_print(f"Cash flow or past valuation of {symbol} not available: {error}", level_of(error))
    # Yahoo's row is 'Operating Revenue' since 2026 ('Total Revenue' before)
    revenue = _statement(inc, ('Total Revenue', 'Operating Revenue'), 0)
    before = _statement(inc, ('Total Revenue', 'Operating Revenue'), 1)
    # the two latest years one year apart (F09): after a missing year or a new year-end (a short year) no growth
    year = (inc is not None and not inc.empty and inc.shape[1] > 1
            and 330 <= (pd.Timestamp(inc.columns[0]) - pd.Timestamp(inc.columns[1])).days <= 400)
    growth = (revenue / before - 1) * 100 if revenue is not None and before and year else None
    sales_usd = None
    if fcf is not None and revenue and books:   # size class of the base rate
        try:
            sales_usd = revenue * _eur_rate(books) / _eur_rate('USD')
        except (ValueError, IndexError, KeyError):
            sales_usd = None
    try:   # for the Lynch type: size in EUR
        cap_eur = cap * _eur_rate('GBP' if trade in ('GBp', 'GBX') else trade) if cap and trade else None
    except (ValueError, IndexError, KeyError):
        cap_eur = None
    return {'time': time.time(), 'financial': financial or False, 'profit': profit, 'safety': safety, 'price': price,
            'ebitda': ebitda, 'statement_ebitda': statement_ebitda,
            'profit_before': profit_before, 'safety_before': safety_before, 'growth': growth, 'sector': info.get('sector') or '', 'industry': info.get('industry') or '',
            'cap_eur': cap_eur, 'eps': info.get('trailingEps'), 'eps_next': info.get('forwardEps'),
            'book_ratio': info.get('priceToBook'), 'cash': cash, 'past': past, 'past_now': past_now, 'fcf': fcf,
            'year_end': f"{pd.Timestamp(inc.columns[0]):%m/%Y}" if growth is not None else None,
            'fcf_end': fcf_end, 'fcf_kind': fcf_kind, 'fcf_net': fcf_net, 'cap_books': cap_books,
            'sales_usd': sales_usd}


# Peter Lynch, "One Up on Wall Street": six kinds of stocks. Rough type from the yearly accounts and Yahoo:
# the AI Guide judges it more exactly from the business.
LYNCH_CYCLICAL_SECTORS = {'Basic Materials', 'Energy'}
LYNCH_CYCLICAL_INDUSTRIES = ('Semiconductor', 'Auto', 'Airline', 'Travel', 'Lodging', 'Resort', 'Building',
                             'Construction', 'Machinery', 'Steel', 'Chemical', 'Shipping', 'Trucking', 'Residential')
LYNCH_TYPES = {
    'turnaround': 'loss now, profit expected',
    'cyclical': 'sales and profits rise and fall with the economy',
    'asset play': 'priced below its book value',
    'fast grower': 'revenue grows 20 % or more a year',
    'stalwart': 'large company with steady growth',
    'slow grower': 'revenue grows less than 5 % a year',
}


def lynch_type(figures):
    """Rough Lynch type of a stock from its cached figures (fetch_quality); None when unclear."""
    if not figures or figures.get('etf'):
        return None
    eps, eps_next = figures.get('eps'), figures.get('eps_next')
    if eps is not None and eps < 0 and eps_next is not None and eps_next > 0:
        return 'turnaround'
    industry = figures.get('industry') or ''
    if figures.get('sector') in LYNCH_CYCLICAL_SECTORS or any(word in industry for word in LYNCH_CYCLICAL_INDUSTRIES):
        return 'cyclical'
    book_ratio = figures.get('book_ratio')
    if book_ratio is not None and 0 < book_ratio < 1:
        return 'asset play'
    growth = figures.get('growth')
    if growth is None:
        return None
    if growth >= 20:
        return 'fast grower'
    if (figures.get('cap_eur') or 0) >= 50e9 and growth >= 5:
        return 'stalwart'
    if growth < 5:
        return 'slow grower'
    return None


def quality_figures(symbol, refresh=True):
    """The cached figures of a stock; older than QUALITY_DAYS (or missing) loaded again when refresh=True.
    An error keeps the old figures (or None)."""
    store = _quality_store()
    entry = store.get(symbol.upper())
    if refresh and _quality_due(entry):
        try:
            entry = fetch_quality(symbol.upper())
            store[symbol.upper()] = entry
            _save_quality()
        except Exception as error:   # extra information: never stops an analysis
            log_print(f"Quality figures of {symbol} not available: {error}", level_of(error))
            if entry is not None:
                entry['tried'] = time.time()
                _save_quality()
    return entry


def _quality_due(entry):
    """True when the figures are missing or older than QUALITY_DAYS. Figures saved before the year before or the
    valuation on the yearly accounts were added (no 'safety_before' or 'past_now') or without the name of the fiscal year ('year_end') are loaded again once, so are
    financial companies saved before financial_kind (True: Visa was a bank); after a failed load the old figures stay for a day
    ('tried'), not loaded again in every analysis."""
    return ((entry is None or time.time() - entry.get('time', 0) > QUALITY_DAYS * 86400
             or not (entry.get('etf') or ('safety_before' in entry and 'past_now' in entry and 'year_end' in entry))
             or entry.get('financial') is True)
            and time.time() - (entry or {}).get('tried', 0) > 86400)


def read_quality_list(path=None):
    """Symbols of the comparison list (one Yahoo ticker per line, '#' starts a comment); [] without the file."""
    path = path or os.path.join(PROGRAM_DIR, QUALITY_LIST_FILE)
    try:
        with open(path, encoding='utf-8') as file:
            lines = file.read().splitlines()
    except OSError as error:
        log_print(f"Comparison list {path} could not be read: {error}", 'WARN')
        return []
    symbols = (line.split('#', 1)[0].strip().upper() for line in lines)
    return list(dict.fromkeys(symbol for symbol in symbols if symbol))


def refresh_quality_list(symbols, pause=QUALITY_LIST_PAUSE, max_failures=QUALITY_LIST_FAILURES):
    """Night job: load the figures of the comparison list that are due (each about once a week), with a pause
    between the stocks so that Yahoo does not slow CaSa down. Stops after max_failures failures in a row
    (Yahoo blocks or is down): the rest follows the next night. Returns (loaded, failed)."""
    store = _quality_store()
    due = [symbol for symbol in symbols if _quality_due(store.get(symbol.upper()))]
    loaded = failed = in_a_row = 0
    start = time.time()
    for number, symbol in enumerate(due):
        if number:
            time.sleep(pause)
        before = store.get(symbol.upper())
        entry = quality_figures(symbol)
        if entry is not None and entry is not before:   # new figures (a failure keeps the old entry)
            loaded, in_a_row = loaded + 1, 0
        else:
            failed, in_a_row = failed + 1, in_a_row + 1
            if in_a_row >= max_failures:
                log_print(f"Comparison list: stopped after {in_a_row} failures in a row, "
                          f"{len(due) - number - 1} stocks follow the next night", 'WARN')
                break
    if due:
        log_print(f"Comparison list: figures of {loaded} stocks loaded"
                  + (f", {failed} failed" if failed else '') + f" ({(time.time() - start) / 60:.0f} min)")
    return loaded, failed


def _financial(figures):
    """'bank', 'exchange' or None (financial_kind) of cached figures; True (saved before 13/12/2026) is a bank."""
    kind = (figures or {}).get('financial')
    return 'bank' if kind is True else kind or None


def _at_today_price(value, figures, ebitda_key, prices):
    """An EV/EBITDA of the cached figures, computed with the market value of the day they were loaded (up to
    QUALITY_DAYS old), at today's price: the enterprise value moves with the market value (ChatGPT review F08,
    13/12/2026: a move of 10 % was about 10 % off). Unchanged without CaSa's prices or the EBITDA (figures
    saved before 13/12/2026)."""
    ebitda, cap = figures.get(ebitda_key), figures.get('cap_books')
    if not isinstance(value, (int, float)) or not isinstance(ebitda, (int, float)) or ebitda <= 0 or not cap:
        return value
    change = _change_since(prices, figures.get('time', 0))
    return value + cap * (change - 1) / ebitda if change else value


def quality(symbol, name, peers, prices=None):
    """Rows and sentence for the message: {'rows': [(label, shown, share, text)], 'sentence', 'ai', 'count',
    'group'}. share = position among the companies of its sector in `peers` (symbols, the comparison list; the
    stock itself is left out) in %, the bar shows "better" (for Price: cheaper); with fewer than QUALITY_MIN_PEERS
    of them with the figure among all companies of the list (Visa: its sector are mostly banks).
    prices: CaSa's price table of the stock (Date, PriceNative) for its EV/EBITDA and the growth the price assumes
    at today's price.
    None for an ETF, a commodity, crypto or without data."""
    if is_commodity(symbol):   # no company: Yahoo is not asked for accounts
        return None
    own = quality_figures(symbol)
    if not own or own.get('etf'):
        return None
    others = [quality_figures(peer, refresh=False) for peer in peers if peer.upper() != symbol.upper()]
    others = [entry for entry in others if entry and not entry.get('etf')]
    # within its sector (Seeking Alpha grades against the sector: sectors have different normal margins,
    # growth and valuations); quality_list.txt has about 30 companies per sector. Without a sector: all of them
    every = others
    sector = own.get('sector') or ''
    if sector:
        others = [entry for entry in others if entry.get('sector') == sector]
    # one name for the sector in a message: the one of the market paragraph (SECTOR_ETFS), not Yahoo's as well
    # ("Consumer staples" next to "Consumer Defensive", review 20/12/2026)
    sector_name = SECTOR_ETFS.get(sector, (None, sector))[1]
    group = f"large {sector_name} companies" if sector else 'large companies'
    groups = {}   # per figure: the group of its rank, named in the words

    def share(key, value, lower_is_better=False):
        groups[key] = group
        if not isinstance(value, (int, float)):
            return None
        for entries, name in ((others, group), (every, 'large companies')):
            # EV/EBITDA of banks and insurers says nothing (also in figures saved before 13/12/2026)
            values = [entry[key] for entry in entries if isinstance(entry.get(key), (int, float))
                      and not (key == 'price' and _financial(entry) == 'bank')]
            if len(values) >= QUALITY_MIN_PEERS:
                groups[key] = name
                better = sum(1 for v in values if (v > value if lower_is_better else v < value))
                return better / len(values) * 100
        return None

    financial = _financial(own)
    profit, safety, growth = own.get('profit'), own.get('safety'), own.get('growth')
    price = None if financial == 'bank' else _at_today_price(own.get('price'), own, 'ebitda', prices)
    past_now = _at_today_price(own.get('past_now'), own, 'statement_ebitda', prices)
    zone = None if safety is None else 'safe' if safety > 2.6 else 'grey' if safety > 1.1 else 'risk'
    shares = {'profit': share('profit', profit), 'safety': share('safety', safety),
              'price': share('price', price if isinstance(price, (int, float)) else None, lower_is_better=True),
              'growth': share('growth', growth)}
    def label(key, text='>{:.0f}%'):   # without a position (bank, no data, too few stocks): "–"
        return text if shares[key] is not None else '–'

    def tone(key):   # colour of the bar: top third of its sector green, bottom third red (as the sentences)
        value = shares[key]
        return 0 if value is None else 1 if value >= 67 else -1 if value <= 33 else 0

    without = 'n/a' if financial == 'bank' else financial   # 'exchange' names itself; the word bank was wrong for an insurer
    rows = [('Profit', without or ('no data' if profit is None else f"{profit:.0f}%"), shares['profit'], label('profit'),
             tone('profit')),
            ('Safety', without or ('no data' if safety is None else f"{safety:.1f}"), shares['safety'],
             zone or '–', {'safe': 1, 'risk': -1}.get(zone, 0)),
            ('Growth', 'no data' if growth is None else f"{growth:+.0f}%", shares['growth'], label('growth'), tone('growth')),
            ('Price', 'n/a' if financial == 'bank' else 'loss' if price == 'loss' else 'no data' if price is None
             else f"{price:.0f}x", shares['price'], label('price'), tone('price'))]
    # the order since 21/12/2026: quality (Profit, Safety, Growth), then valuation (Price) - as company_summary
    # two plain sentences: (1) the quality lines, (2) the valuation
    # without a rank (fewer than QUALITY_MIN_PEERS companies with the figure) no comparison word: missing is not
    # "average" (ChatGPT review 13/12/2026)
    def level(share, high, low, middle, none):
        return none if share is None else high if share >= 67 else low if share <= 33 else middle

    unranked = f"not compared (too few {group} with figures)"

    if financial == 'exchange':
        first = (f"{name} runs a clearing house that holds the money of its members on its balance sheet, so "
                 "profitability and insolvency risk are not compared [[0]] [[1]]")
    elif financial:
        first = (f"{name} is a bank, insurer or asset manager, so profitability and insolvency risk are not "
                 "compared [[0]] [[1]]")
    else:
        # common financial terms, kept short: profitability = gross profit per total assets,
        # insolvency risk = Altman Z'' (risk of being unable to pay its debts)
        profit_level = None if profit is None else level(shares['profit'], 'high', 'low', 'average', 'unranked')
        # a position in the comparison list, said as one ("low profitability" read like an absolute verdict,
        # review 20/12/2026); the insolvency risk is the estimate of a model
        earns = {'high': f"earns more gross profit on its assets than most {groups['profit']}",
                 'low': f"earns less gross profit on its assets than most {groups['profit']}",
                 'average': f"earns about as much gross profit on its assets as {groups['profit']}",
                 'unranked': f"earns a gross profit of {profit or 0:.0f}% of its assets, {unranked}"}.get(
            profit_level, 'has no reported profitability figure')
        safe = {'safe': 'has a low estimated insolvency risk', 'grey': 'has a moderate estimated insolvency risk',
                'risk': 'has a high estimated insolvency risk'}.get(zone, 'has no reported insolvency risk figure')
        # "but" when the two point in different directions (makes a lot but risky, makes little but safe)
        mixed = (profit_level == 'high' and zone in ('grey', 'risk')) or (profit_level == 'low' and zone == 'safe')
        if earns.startswith('has ') and safe.startswith('has ') and not mixed:   # "has … and a …", not "has … and has …"
            safe = safe[len('has '):]
        first = f"{name} {earns} [[0]] {'but' if mixed else 'and'} {safe} [[1]]"
    # the words say what the colour of the bar says (the user on 13/12/2026: "valued higher than most large
    # companies" read like praise next to a red bar): cheap is good, expensive is bad; growth better or worse
    if price == 'loss':
        cost = 'its valuation cannot be assessed because of an operating loss'
    elif financial == 'bank':
        cost = 'its valuation is not compared, because EV/EBITDA does not fit banks, insurers and asset managers'
    elif price is None:
        cost = 'its valuation has no reported figure'
    else:
        # the figure of line Price (Yahoo: the last 12 months) is named with its basis: next to the value on the
        # yearly accounts below, "25x" in the list and "23x" in the sentence read like an error (review 20/12/2026)
        months = f" ({price:.0f}x on the last 12 months)"
        cost = level(shares['price'], f"it is cheaper than most {groups['price']}{months}",
                     f"it is more expensive than most {groups['price']}{months}",
                     f"it is about as expensive as {groups['price']}{months}",
                     f"it is valued at {price:.0f}x on the last 12 months, {unranked}")
    if growth is None:
        grew = 'its revenue growth is not reported'
    else:
        grew = (f"its revenue declined by {abs(growth):.0f}% last year" if growth < 0 else
                f"its revenue was nearly flat last year ({growth:+.0f}%)" if growth < 3 else
                f"its revenue grew {growth:.0f}% last year")
        grew += level(shares['growth'], f", better than most {groups['growth']}", f", worse than most {groups['growth']}",
                      '', '')
    # the figure is EV/EBITDA (operating profit), named so only where it exists; then, as an addition, its own
    # past year-ends (median, rough: past_valuation) - Seeking Alpha warns that this mostly shows how the mood of
    # the market changed. Both sides from the yearly accounts (statement_valuation), not Yahoo's 'price'
    past = [value for _, value in own.get('past') or [] if isinstance(value, (int, float)) and value > 0]
    now = past_now
    past_tone = None   # no comparison with its own past
    if isinstance(price, (int, float)) and isinstance(now, (int, float)) and now > 0 and past:
        median = float(np.median(past))
        ratio = now / median
        past_tone = 1 if ratio < 0.9 else -1 if ratio > 1.1 else 0   # cheaper than its own past: good
        basis = f"on its last yearly accounts {now:.0f}x now against a median of {median:.0f}x"
        cost += (f" {'but' if past_tone * tone('price') == -1 else 'and'} "
                 + (f"cheaper than at its past year-ends ({basis})" if past_tone == 1 else
                    f"more expensive than at its past year-ends ({basis})" if past_tone == -1 else
                    f"about as expensive as at its past year-ends ({basis})"))
    first += f"; {grew} [[2]]"
    # EBITDA is not the operating profit (that is EBIT): named as what it is
    second = (f"Measured by EV/EBITDA (company value against earnings before interest, tax, depreciation and "
              f"amortisation), {cost} [[0]]"
              if isinstance(price, (int, float)) else f"{cost} [[0]]")
    second = second[0].upper() + second[1:]
    kind = lynch_type(own)   # shown below the name in the header (lynch_line)

    def before(key, text):   # the same figure a year before (AI only): getting stronger or weaker
        value = own.get(key)
        return f", a year before {text.format(value)}" if isinstance(value, (int, float)) else ''

    # the two short texts of the folded part of a message: quality (Profit, Safety, Growth) and valuation (Price)
    if financial == 'exchange':
        parts = [f"{name} runs a clearing house that holds the money of its members, so profit and safety are not compared."]
    elif financial:
        parts = [f"{name} is a bank, insurer or asset manager, so profit and safety are not compared."]
    else:
        parts = [{'high': f"{name} earns more on what it owns than most {groups['profit']}.",
                  'low': f"{name} earns less on what it owns than most {groups['profit']}.",
                  'average': f"{name} earns about as much on what it owns as other {groups['profit']}.",
                  'unranked': f"The profit of {name} is not compared: too few {group} with figures."}.get(
                      profit_level, 'No profit figure is available.'),
                 'No figure on the risk of bankruptcy is available.' if zone is None else
                 f"The figures suggest a {({'safe': 'low', 'grey': 'moderate', 'risk': 'high'}[zone])} risk of bankruptcy"
                 # Z'' counts retained earnings and EBIT per total assets
                 + ('; losses weigh heavily in this estimate, also with much cash.' if zone == 'risk' and price == 'loss' else '.')]
    if growth is None:
        parts.append('No figure on its revenue growth is available.')
    else:
        verb = 'declined' if growth < 0 else 'hardly changed' if growth < 3 else 'grew'
        peers_named = ('these companies' if not financial and profit_level not in (None, 'unranked')
                       and groups['growth'] == groups['profit'] else groups['growth'])
        parts.append(f"Its revenue {verb} last year" + level(
            shares['growth'], f", {'more' if verb == 'grew' else 'but did better'} than at most of {peers_named}",
            f", {'but less' if verb == 'grew' else 'worse'} than at most of {peers_named}",
            f", about as much as at {peers_named}" if verb == 'grew' else '', '') + '.')
        if peers_named != 'these companies':
            parts[-1] = parts[-1].replace('at most of large', 'at most large')
    if profit is None and zone is None and growth is None and not financial:
        parts = ['No company figures are available.']
    if price == 'loss':
        value_text = 'The company makes an operating loss, so this figure cannot say whether the stock is cheap or expensive.'
    elif financial == 'bank':
        value_text = 'This figure does not fit banks, insurers and asset managers, so it is not compared.'
    elif price is None:
        value_text = 'No figure is available.'
    else:
        place = level(shares['price'], 'cheaper than', 'more expensive than', 'about as expensive as', None)
        value_text = ('Compared with its earnings (EBITDA), the stock is '
                      + (f"not compared with others: too few {group} with figures" if place is None else
                         f"{place} {'most' if place.endswith('than') else 'other'} {groups['price']}"))
        if past_tone is not None:
            past_word = {1: 'cheaper than', 0: 'about as expensive as', -1: 'more expensive than'}[past_tone]
            joined = 'but' if past_tone * tone('price') == -1 else 'and'
            value_text += (f" and {'than' if past_tone else 'as'} in its own past" if past_word == place else
                           f" {joined} {past_word} in its own past")
        value_text += '.' + {1: ' That alone does not prove it cheap.', -1: ' A high valuation needs growth to justify it.', 0: ''}[tone('price')]
    sentence = re.sub(r' \[\[\d\]\]', '', f"{first}. {second}")
    ai = '; '.join(part for part in (
        None if financial else f"gross profit/assets {profit:.0f} %" + (f" (higher than {shares['profit']:.0f} % of the {groups['profit']} in the comparison list)" if shares['profit'] is not None else '') + before('profit_before', '{:.0f} %') if profit is not None else None,
        None if financial else f"Altman Z'' {safety:.1f} ({zone})" + before('safety_before', '{:.1f}') if safety is not None else None,
        'EV/EBITDA: operating loss' if price == 'loss' else f"EV/EBITDA {price:.1f}" + (f" (cheaper than {shares['price']:.0f} % of the {groups['price']})" if shares['price'] is not None else '') if isinstance(price, (int, float)) else None,
        past_text(own.get('past'), past_now),
        # the year by name: after new results Yahoo's yearly accounts can still end a year earlier than the news
        'revenue growth ' + (f"in the fiscal year to {own['year_end']}" if own.get('year_end') else 'last year')
        + f" {growth:+.0f} %" if growth is not None else None,
        cash_text(own.get('cash')),
        None if financial else implied_text(own, prices),
        {'bank': 'bank, insurer or asset manager: profit, safety and EV/EBITDA figures not applicable',
         'exchange': "exchange with a clearing house (its members' margins are on its balance sheet): profit and "
                     "safety figures not applicable"}.get(financial),
        f"rough Lynch type from the figures: {kind}" if kind else None) if part)
    result = {'rows': rows, 'sentence': sentence, 'short': (' '.join(parts), value_text),
              'ai': ai or 'not available',
              'count': len(others), 'lynch': kind, 'group': groups['profit'], 'sector': sector_name,
              # for company_summary: the ranks (0-100, None without one), the Altman zone, the kind of company
              'shares': shares, 'zone': zone, 'financial': financial, 'loss': price == 'loss',
              'doubt': None if financial else figure_doubt(own, price, past_now)}
    summary = company_summary(result)
    if ai:   # the AI reads the same two words as the message, with what they are worth
        result['ai'] += (f"; CaSa's summary line: {summary['line']} (quality = mean sector rank of profit, safety "
                         "and growth; information about the business only: in CaSa's backtest 2023-2026 these "
                         "figures did not tell good alarms from bad ones)")
    return result


FIGURE_APART = 3   # times: so far apart two values of the same figure are named as doubtful


def figure_doubt(own, price=None, past_now=None):
    """'the profit was 26 % the year before' when the profit or EV/EBITDA is more than three times away from its own second value (the year
    before; the yearly accounts), else None. Nothing is corrected. Measured on 153 stocks (28/12/2026): finds 97 % of values that are ten times
    too large or too small and names 2 % of the real ones; revenue growth and Altman Z'' did not pass (20 % and 54 %)."""
    def apart(one, two):
        if not all(isinstance(value, (int, float)) and value for value in (one, two)):
            return False
        return one * two < 0 or max(abs(one), abs(two)) > FIGURE_APART * min(abs(one), abs(two))

    profit, before = own.get('profit'), own.get('profit_before')
    parts = []
    if apart(profit, before) and max(abs(profit), abs(before)) > 10:   # from 1 % to 4 % is no news
        parts.append(f"the profit of {profit:.0f}% was {before:.0f}% the year before")
    if apart(price, past_now):
        parts.append(f"the price of {price:.0f}x is {past_now:.0f}x on the last yearly accounts")
    return ' and '.join(parts) or None


def company_summary(quality_info):
    """The line "Company" of a message (the user, 21/12/2026): the four company figures in two words, quality and
    valuation apart. Information only - it starts, stops and rates no alarm and is part of no score: a test
    of 21/12/2026 (docs/dev/backtesting.md) found no figure that told good alarms from bad ones.
    quality: the mean sector rank (0-100) of Profit, Safety and Growth, at least two of them: 60 and above
    'strong', 40 and below 'weak', else 'average'; None without two ranks. warning: the Altman zone is 'risk'
    (a mean must not hide it) - shown as "(weak balance sheet)". valuation: the rank of Price (cheaper =
    higher): 67 and above 'low', 33 and below 'high', else 'average'; None without a rank.
    A bank, insurer or asset manager is not rated; for an exchange with a clearing house only Growth counts,
    which is not enough for a quality word. Returns {'line', 'quality_word', 'quality_rank', 'quality_text',
    'valuation_word', 'valuation_text', 'warning'}; None without quality_info."""
    if not quality_info or 'shares' not in quality_info:
        return None
    financial, shares = quality_info.get('financial'), quality_info['shares']
    if financial == 'bank':
        return {'line': 'not rated (financial)', 'quality_word': None, 'quality_rank': None,
                'quality_text': 'not rated (financial)', 'valuation_word': None, 'valuation_text': None, 'warning': False}
    keys = ('growth',) if financial == 'exchange' else ('profit', 'safety', 'growth')
    ranks = [shares[key] for key in keys if shares.get(key) is not None]
    rank = sum(ranks) / len(ranks) if len(ranks) >= 2 else None
    word = None if rank is None else 'strong' if rank >= 60 else 'weak' if rank <= 40 else 'average'
    warning = quality_info.get('zone') == 'risk' and not financial
    quality_text = ('quality n/a' if word is None else f"{word} quality") + (' (weak balance sheet)' if warning else '')
    price = shares.get('price')
    valuation = None if price is None else 'low' if price >= 67 else 'high' if price <= 33 else 'average'
    valuation_text = (f"{valuation} valuation" if valuation else
                      'valuation n/a (loss)' if quality_info.get('loss') else 'valuation n/a')
    return {'line': f"{quality_text}, {valuation_text}", 'quality_word': word, 'quality_rank': rank,
            'quality_text': quality_text, 'valuation_word': valuation, 'valuation_text': valuation_text,
            'warning': warning}


def company_short(quality_info):
    """company_summary for the narrow column of /screening: (quality, valuation, warning), e.g. ('Strong quality',
    'High valuation', False); warning: a weak balance sheet, which the word alone would hide. None without figures."""
    summary = company_summary(quality_info)
    if summary is None:
        return None
    if summary['quality_word'] is None and summary['valuation_word'] is None and quality_info.get('financial') == 'bank':
        return 'Not rated', '(financial)', False
    word, price = summary['quality_word'], summary['valuation_word']
    return (f"{word.capitalize()} quality" if word else 'Quality n/a',
            f"{price.capitalize()} valuation" if price else 'Valuation n/a', bool(summary['warning']))


def past_text(past, now=None):
    """'EV/EBITDA at past year-ends (rough): 2022 14.1, ... (median 16.0); today on the same basis 12.0 ...' for
    the AI; None without values. now: statement_valuation (the same rows of the yearly accounts)."""
    if not past:
        return None
    values = ', '.join(f"{year} {value:.1f}" for year, value in past)
    text = f"EV/EBITDA at past year-ends (rough, from year-end prices): {values} (median {np.median([v for _, v in past]):.1f})"
    if isinstance(now, (int, float)):
        text += (f"; today on the same basis (yearly accounts) {now:.1f} - the EV/EBITDA above uses Yahoo's last "
                 f"12 months, which can differ")
    return text


def cash_text(cash):
    """'free cash flow / net income 0.9 over 4 years' for the AI; None without data."""
    if not cash:
        return None
    ratio, years = cash
    if ratio == 'loss':
        return f"free cash flow / net income: net loss over the last {years} years together"
    return f"free cash flow / net income {ratio:.2f} over the last {years} years together"


def lynch_line(quality_info):
    """Line below the name in the header: '<i>Lynch type: cyclical</i>' + newline; '' without a type
    (the meaning of the types: docs/alerts.md)."""
    kind = (quality_info or {}).get('lynch')
    if not kind:
        return ''
    return f"<i>{glossary_link('Lynch type', 'lynch-type')}: {html.escape(kind)}</i>\n"


GLOSSARY_URL = 'https://github.com/GreenKnobit/CaSa/blob/main/docs/glossary.md'


def doc_url(page, anchor):
    """The address of a place in docs/, for a button that opens it."""
    return f'{GLOSSARY_URL.replace("glossary.md", page)}#{anchor}'


def doc_link(text, page, anchor):
    """A text of the messages as a link to a heading or a named place of a page in docs/ (Telegram HTML). tests/test_links.py
    checks that every place exists."""
    return f'<a href="{doc_url(page, anchor)}">{html.escape(text, quote=False)}</a>'


def help_link(text, page, anchor):
    """The link to the explanation below an output, the same sign everywhere (the user, 26/12/2026)."""
    return doc_link(f'ℹ️ {text}', page, anchor)


def glossary_link(text, anchor):
    """A term of the messages as a link to its part of docs/glossary.md (Telegram HTML)."""
    return f'<a href="{GLOSSARY_URL}#{anchor}">{html.escape(text)}</a>'


CHART_HELP = help_link('How to read this chart', 'alerts.md', 'the-chart-step-by-step')
# below the tables: the evening message with both, one of them alone, the table of /screening
EVENING_HELP = help_link('How to read these tables', 'alerts.md', 'evening-summary-1900')
PNL_HELP = help_link('How to read this table', 'alerts.md', 'your-daily-pl')
DAILY_SCREENING_HELP = help_link('How to read this table', 'alerts.md', 'daily-watchlist-screening')
SCREENING_HELP = help_link('How to read this table', 'commands.md', 'screening')
TRADING_RESULT_HELP = help_link('How to read this chart', 'alerts.md', 'trading-result-of-the-last-13-weeks')
STRATEGY_HELP = help_link('How to read this page', 'commands.md', 'strategy')
TARGETS_HELP = help_link('How CaSa calculates this', 'commands.md', 'split-new-money')


TRANSACTIONS_HELP = help_link('How to read this table', 'commands.md', 'transactions')
STATUS_HELP = help_link('How to read this page', 'commands.md', 'status')
JOURNAL_HELP = help_link('How to read this table', 'configuration.md', 'alarm_journalcsv-created-automatically')
ALARM_LIST_HELP = help_link('How to read this list', 'alerts.md', 'the-button-alarm-journal')
GUIDE_JOURNAL_HELP = help_link('How to read this table', 'configuration.md', 'guide_journalcsv-created-automatically')

# Before every use of an AI (the user, 26/12/2026): the button that chooses the language of the answer is also the "Yes". In English like every
# message of CaSa (the user, 26/12/2026). No legal protection: what counts is what CaSa really does (docs/dev/decisions.md).
AI_NOTICE = ("<b>⚠️ AI notice</b>\n"
             "An AI does not replace professional investment advice. It can be wrong or misleading, and CaSa does not check whether its conclusions are right.\n"
             "The same CaSa data can lead to very different answers: it depends on the AI model, {depends}.\n"
             "{data}\n"
             "The market data can also be wrong, incomplete or out of date.\n"
             "You decide, and you can lose money.\n")
AI_NOTICE_FILE = ('your settings and earlier chats', 'When you upload the file, personal financial data can go to the provider of the AI.')
AI_NOTICE_API = ('and on what it finds on the web', 'CaSa sends your data to Anthropic, also about your position, and the request costs money.')

# Above every answer of an AI that CaSa shows itself (the user, 26/12/2026; EU AI Act, Article 50: docs/dev/decisions.md).
AI_LABEL = '<i>AI-generated · May contain errors. Verify important figures.</i>'


def ai_notice(api=False, question=True):
    """The notice before an AI is used (Telegram HTML). api: CaSa sends the request itself. question: False below a file that comes by itself."""
    depends, data = AI_NOTICE_API if api else AI_NOTICE_FILE
    return (AI_NOTICE.format(depends=depends, data=data) + doc_link('📖 What to know about AI answers', 'commands.md', 'what-to-know-about-ai-answers')
            + ('\n\nDo you understand this and want to continue? The button also sets the language of the answer.' if question else ''))


# The trigger of a signal leads to its explanation. code: (the linked words, None = all of them; place in the glossary)
TRIGGER_LINKS = {'121': ('5-day trend line', 'roc5-and-vroc5'), '321': ('5-day trend line', 'roc5-and-vroc5'),
                 '141': (None, 'activity--6'), '151': ('Strong sell-off', 'oversold'),
                 '201': (None, 'ema-12-and-26'), '301': (None, 'ema-12-and-26'),
                 '361': ('12-day average', 'ema-12-and-26'), '362': ('12-day average', 'ema-12-and-26'),
                 '331': (None, 'chart-patterns'), '332': (None, 'chart-patterns'), '211': ('P&L', 'loss-limit')}


def trigger_link(code, title):
    """The words of a trigger with their link (Telegram HTML); a code without an entry: the escaped words."""
    words, anchor = TRIGGER_LINKS.get(code, (None, None))
    if anchor is None or (words and words not in title):
        return html.escape(title)
    before, words, after = title.partition(words) if words else ('', title, '')
    return html.escape(before) + glossary_link(words, anchor) + html.escape(after)


def plan_trigger_html(trigger):
    """The trigger of a plan alert as Telegram HTML: the first of the plan's own words leads to its explanation."""
    return re.sub(r'buy-zone|sell-zone|stop-plan|break-above',
                  lambda word: glossary_link(word.group(), 'buy-zone-sell-zone-stop'), html.escape(trigger), count=1)


# One question below a message, chosen by fixed rules from the figures of the message (no AI): the first that fits, in this
# order. It explains two things that seem to disagree; it is no signal and changes none.
LEARN_LINKS = {
    'oversold': doc_link('Why can an oversold stock keep falling?', 'alerts.md', 'low-rsi-but-a-continuing-downtrend'),
    'percent': doc_link('Does 80% mean an 80% chance?', 'situations.md', 'percentage'),
    'crossover': doc_link('Why can a crossover be misleading?', 'glossary.md', 'ema-misleading'),
    'activity': doc_link('Does high activity mean good news?', 'glossary.md', 'activity-direction'),
    'company': doc_link('Can a good company be too expensive?', 'alerts.md', 'strong-company-high-valuation'),
    'volume': doc_link('Why does trading volume matter?', 'alerts.md', 'rising-price-with-falling-volume')}


LEARN_PAUSE_DAYS = 30
_learn_shown = {}   # question -> day it was last sent; only in memory: after a restart it can come again


def question_once(message, today=None):
    """The message without its question when the same one was sent within the last LEARN_PAUSE_DAYS, for any asset: without
    this 59 % of the signals carried one (26/12/2026). Called when a message is really sent, not when it is built."""
    today = today or datetime.now().date()
    for topic, link in LEARN_LINKS.items():
        if f'</blockquote>\n{link}' in message:
            if topic in _learn_shown and (today - _learn_shown[topic]).days < LEARN_PAUSE_DAYS:
                return message.replace(f'</blockquote>\n{link}', '</blockquote>', 1)
            _learn_shown[topic] = today
    return message


def with_question(message, topics, code=None, on_request=False):
    """The message with at most one question of LEARN_LINKS below its folded explanation. topics: 'learn' of
    analysis_details; code: the signal; on_request: /analyse. A crossover needs its own signal, the company (the same for
    months) comes on request only, and a loss limit gets no question: there only the alarm counts."""
    if code == LOSS_LIMIT_CODE:
        return message
    fits = [topic for topic in LEARN_LINKS if topic in topics and (topic != 'crossover' or code in ('201', '301'))
            and (topic != 'company' or on_request)]
    close = '</blockquote>'
    if not fits or close not in message:
        return message
    before, _, after = message.rpartition(close)
    return f'{before}{close}\n{LEARN_LINKS[fits[0]]}{after}'



def percentile_bar(good, label, tone=0):
    """Rating bar and the text after it, e.g. '🟩🟩🟩🟩⬜ >88%'. tone: 1 good (4 squares, green), 0 neutral (3, yellow),
    -1 bad (2, red). good: how good the value is in % (0 to 100, the number in the text): from 90 % on the full bar, up
    to 10 % one square. None for a line with a word ('safe', 'up'): full, half or one square."""
    if tone > 0:
        filled = 5 if good is None or round(good) >= 90 else 4
    elif tone < 0:
        filled = 1 if good is None or round(good) <= 10 else 2
    else:
        filled = 3
    square = PERCENTILE_COLOURS.get(tone, PERCENTILE_COLOURS[0])
    return f"{square * filled}{PERCENTILE_EMPTY * (PERCENTILE_STEPS - filled)} {label.format(good)}"


def analysis_details(df, pattern=None, unit='days', sr_zones=None, market=None, name=None, quality_info=None,
                     asset_type=None, risk=None, risk_note=None, found_situation=None, phase=None,
                     situations=None):
    """Shared figures for alarms and /analyse; this function sends nothing. name: the asset in the sentences.
    found_situation: main_situation() of the long history (daily analysis, {} = none found); without it (None) it
    is looked for in df. phase: phases.newest() of the same prices. situations: find_situations(), all of the day for the
    folded part (without it only found_situation).
    risk: investment_risk() of the asset, shown below Chart Activity in every message (stored_risk);
    risk_note: the words of that line when there is no class ("not available ...").
    quality_info: quality() of a stock (daily analysis): one more sentence and four figure lines.
    unit: 'days' (daily analysis) or 'hours' (hourly analysis);
    sr_zones: (resistance, support) from support_resistance() for the risk/reward line."""
    signals, quantiles = score_signals(df)   # the places among the last 100 values: sentences and colours
    points = activity_points(df)             # the outer edge of them: Chart Activity
    score, direction = activity_of(df)
    found = None if unit != 'days' else (find_situation(df) if found_situation is None else found_situation) or None

    def row(name, shown, good=None, label='–', tone=0):
        # one line of the figure list: name, real value, rating bar (percentile_bar), text after it: the percentage the
        # bar shows, or a word. Without a rating ("no data", "n/a", "no R1") no bar: an empty one would read as bad
        bar = label if label == '–' else percentile_bar(good if '{' in label else None, label, tone)
        # fixed width, about 36 characters: values aligned, one line also on a phone (no line break)
        return f"{name:<8}{shown:>8} {bar}"

    def sign(value):
        return (value > 0) - (value < 0)

    def volume_tone(price, volume):
        # more volume strengthens the move of the price (its colour), less volume makes it less convincing (a rise:
        # red; a fall: green); a neutral price: the bar stays yellow
        return sign(price) if volume > 0 else -sign(price) if volume < 0 else 0

    def line(column, tone=0, turned=False):
        # real value first, then its rating bar; turned: a low value is the good one
        quantile = quantiles[column]
        current = df[column].iloc[-1] if column in df else float('nan')
        if not math.isfinite(quantile) or not math.isfinite(current):
            return row(column, 'no data')
        shown = (f"{current:.1f}" if column == 'RSI14' else format_euro_short(current) if column == 'SMA7' else
                 human_format(current, None) if column == 'VMA7' else f"{current:+.1f}%")
        # ">73%" = higher than on 73 % of the last 100 values, "<83%" = lower than on 83 % of them (the RSI, and the
        # volume below a low price figure): the number always says how good the value is, as the bar.
        # The RSI rank of score_signals is inverted already. The position counts today's value itself
        # (calc_stat_limits: share at or below it): shown as 1 to 99 (higher than the 99 others)
        good = min(max(100 - quantile if turned and column != 'RSI14' else quantile, 1), 99)
        return row(column, shown, good, f"{'<' if turned else '>'}{{:.0f}}%", tone)

    def block(lines, label):
        # Telegram HTML: header bold, values in monospace (the assessment sentence is in the summary above)
        return f"<b>{html.escape(label)}</b>\n<pre>{html.escape(chr(10).join(lines))}</pre>"

    price = float(df['Price'].iloc[-1])
    sma200 = df['SMA200'].iloc[-1] if 'SMA200' in df else float('nan')
    # One line: how far the price is above/below the SMA200 in %, the bar rates the trend (up, mixed, down). In the
    # sentence: this distance is higher than on x % of the last 100 values (price / SMA200 of each of these days)
    higher = None
    if math.isfinite(sma200):
        distance = (df['Price'] / df['SMA200']).iloc[-101:]
        previous = distance.iloc[:-1].dropna()
        higher = float((previous < distance.iloc[-1]).mean() * 100) if len(previous) else None
    # Room to resistance vs. distance to support: is an entry still worth it?
    rr = risk_reward(price, sr_zones) if sr_zones is not None else None

    rsi_now = float(df['RSI14'].iloc[-1])
    # Pattern: described in the block Situation of the folded part. Crypto and
    # hourly charts are not searched (pattern_charts): nothing there, and the AI is told so (no brackets: the
    # /ai prompt cuts the first bracket off)
    searched = pattern_charts(asset_type, unit == 'days')
    pattern_text = (pattern['sentence'] if pattern else 'No chart pattern detected.' if searched else
                    'Not searched: CaSa looks for chart patterns in daily stock charts only.')
    # The words of the folded part
    who = name or 'The asset'
    inside = name or 'the asset'   # inside a sentence
    hourly = unit != 'days'
    span = 'hours' if hourly else 'days'
    average = '200-hour average' if hourly else '200-day average'
    # no "long-term" / "short-term": the 200-day average and "five days" already say the time span

    def pct_text(value):   # "9.8%" (as in the messages), sign only where asked for
        return f"{abs(value):.1f}%"

    def signed(value):
        return f"{'+' if value >= 0 else '−'}{abs(value):.1f}%"

    trend_tone = 0   # colour of figure 1: green = trend up, red = trend down, yellow = unclear or mixed
    trend_known = math.isfinite(sma200)
    if not trend_known:
        trend_text = f"There is too little history for a {average.replace(' average', '')} trend."
        table_rows = [row('vsSMA200', 'no data')]
    else:
        gap = (price / sma200 - 1) * 100
        side = 'above' if gap > 0 else 'below'
        if abs(gap) <= 1.0:
            trend_text = f"{who} is trading right at its {average}, so the trend is unclear."
        else:
            # rising or falling average (over 20 values) and, only when unusual, how the distance compares
            # with the last 100 values (higher = share of values with a smaller ratio).
            # The position alone is no direction: "up" only above a rising average, "down" only below a falling
            # one (an AI review found "trend is up" above a falling average)
            before = df['SMA200'].iloc[-21] if len(df) > 21 else float('nan')
            rising = None if not math.isfinite(before) else bool(sma200 > before)
            slope = '' if rising is None else 'rising ' if rising else 'falling '
            if rising is not None and rising != (gap > 0):
                trend_text = (f"{who} has no clear trend: the price is {side} its {average}, but this average is still "
                              f"{'falling' if gap > 0 else 'rising'}.")
            else:
                trend_text = (f"{who} is in {'an uptrend' if gap > 0 else 'a downtrend'}: the price is {side} its "
                              f"{slope}{average}.")
                trend_tone = 1 if gap > 0 else -1
            if higher is not None and (higher >= 90 or higher <= 10):
                far = higher >= 90 if gap > 0 else higher <= 10
                trend_text += f" It is unusually {'far from' if far else 'close to'} it for the last 100 {span}."
        table_rows = [row('vsSMA200', f"{gap:+.1f}%", label={1: 'up', 0: 'mixed', -1: 'down'}[trend_tone], tone=trend_tone)]
    # the folded part: (headline, glossary anchor, names of its lines in the table, text as Telegram HTML)
    paragraphs = []
    trend_text, trend_lines = html.escape(trend_text, quote=False), ['vsSMA200']
    if rr:
        # R1/S1: ratio room up : room down, the bar = share of the room up to R1 within the range S1 (0 %) .. R1 (100 %)
        levels = {key: glossary_link(key, 'r1s1') for key in ('resistance', 'support')}
        if rr['resistance'] is None and rr['support'] is None:
            room_text = f"No {levels['resistance']} or support was found."
        elif rr['resistance'] is None:
            room_text = f"No {levels['resistance']} was found above the current price."
        elif rr['support'] is None:
            room_text = f"No {levels['support']} was found below the current price."
        else:
            ratio = rr['up'] / rr['down'] if rr['down'] else float('inf')
            room_text = (f"The next {levels['resistance']} is at least twice as far away as the next support." if ratio >= 2 else
                         f"The next {levels['resistance']} is further away than the next support." if ratio > 1.1 else
                         f"The next {levels['resistance']} and the next support are about equally far away." if ratio >= 0.9 else
                         f"The next {levels['resistance']} is closer than the next support.")
        # the colour fits the ratio as shown (1.96 is shown as 2.0:1); no ratio without both zones
        shown_ratio = round(rr['ratio'], 1) if rr['room'] is not None and rr['ratio'] is not None else None
        rr_tone = 0 if shown_ratio is None else 1 if shown_ratio >= 2 else -1 if shown_ratio < 0.9 else 0
        table_rows.append(row('R1/S1', f"{rr['ratio']:.1f}:1", rr['room'], '{:.0f}%↑', rr_tone) if shown_ratio is not None
                          else row('R1/S1', 'no R1' if rr['resistance'] is None else 'no S1'))
        trend_text += f' {room_text}'
        trend_lines.append('R1/S1')
    paragraphs.append(('Trend' if hourly else 'Long-term trend', 'vssma200', trend_lines, trend_text))

    colours = {1: 'green', 0: 'yellow', -1: 'red'}
    trend, volume, push, flow = (signals[column] for column in ('SMA7', 'VMA7', 'ROC5', 'VROC5'))
    # colours: high green, low red among the last 100 values (RSI inverted: low = green)
    table_rows += [line('RSI14', sign(signals['RSI14']), turned=True),
                   line('SMA7', sign(trend)), line('VMA7', volume_tone(trend, volume), turned=trend < 0 and volume != 0),
                   line('ROC5', sign(push)), line('VROC5', volume_tone(push, flow), turned=push < 0 and flow != 0)]

    # RSI: ranges on the exact value (≤30, >30 to <50, ≥50 to <70, ≥70). The colour of its bar is its place among the
    # last 100 values: explained only when it is not the one the value itself suggests ("Why is 45.4 green?")
    lead = abs(rsi_now - 50)
    balance = ('Gains and losses are about equal' if lead < 1 else
               f"{'Gains' if rsi_now > 50 else 'Losses'} {'slightly ' if lead <= 5 else 'clearly ' if lead >= 20 else ''}"
               f"outweigh {'losses' if rsi_now > 50 else 'gains'}")
    if rsi_now >= 70:
        rsi_text = f"{balance}: {inside} counts as overbought. A pullback is possible, but this is no forecast."
    elif rsi_now <= 30:
        rsi_text = f"{balance}: {inside} counts as oversold. A rebound is possible, but this is no forecast."
    elif lead < 1:
        rsi_text = f"{balance}: {inside} is neither overbought nor oversold."
    else:
        rsi_text = f"{balance}, but {inside} is not {'overbought' if rsi_now >= 50 else 'oversold'}."
    rsi_tone = sign(signals['RSI14'])
    if rsi_tone != (1 if rsi_now <= 30 else -1 if rsi_now >= 70 else 0):
        rsi_text += (f" The bar is {colours[rsi_tone]} because " + (
            f"such a {'low' if rsi_now <= 30 else 'high'} RSI was common in the last 100 {span}." if rsi_tone == 0 else
            f"the RSI is {'lower' if rsi_tone > 0 else 'higher'} than on most of the last 100 {span}."))
    paragraphs.append(('RSI', 'rsi14', ['RSI14'], html.escape(rsi_text, quote=False)))

    # Seven periods: both are averages, where they stand within the last 100 values (a level, not a move: an AI review
    # found "fell over seven days" for a low level; a high average volume says nothing about today alone)
    level = {-3: 'very low', -2: 'low', -1: 'rather low', 0: 'in the middle', 1: 'rather high', 2: 'high', 3: 'very high'}
    seven = f"7-{span[:-1]}"
    average_text = f"Compared with the last 100 {span}, the {seven} average price is {level[trend]}"
    if not math.isfinite(quantiles['VMA7']):
        average_text += '. No trading volume is available.'
    else:
        average_text += (f" and the {seven} average trading volume {'normal' if volume == 0 else level[volume]}"
                         + (f"; a single {span[:-1]} can differ." if abs(volume) >= 2 else '.'))
        if trend and volume:   # the colour only where it differs from the one of the price
            average_text += (f" {'More' if volume > 0 else 'Less'} trading than usual makes the {'high' if trend > 0 else 'low'} "
                             f"price {'more' if volume > 0 else 'less'} convincing"
                             + ('.' if volume > 0 else f": bar {{VMA7}} is {colours[volume_tone(trend, volume)]}."))
    paragraphs.append(('Average price and volume', 'sma7-and-vma7', ['SMA7', 'VMA7'], html.escape(average_text, quote=False)))

    # Five periods: ROC5 is the change of a regression line, not of the price (MSFT 11/12: line -5.3 %, price -2.0 %):
    # both are said, and in a flat line how far the closing prices were apart. The signal is the rank among the last 100
    # values, the direction is the value itself: a fall of 1 % can rank high after weeks of larger falls
    change5 = float(df['ROC5'].iloc[-1]) if 'ROC5' in df and math.isfinite(df['ROC5'].iloc[-1]) else 0.0
    prices = df['Price'].to_numpy(float)
    price5 = (prices[-1] / prices[-6] - 1) * 100 if len(prices) > 5 and prices[-6] > 0 else float('nan')
    vchange = float(df['VROC5'].iloc[-1]) if 'VROC5' in df and math.isfinite(df['VROC5'].iloc[-1]) else float('nan')

    def slope_text(change, signal, flat, shown=''):
        """The direction of a trend line and, when it stands out, its rank among the last 100 values; shown: its change."""
        if abs(change) < flat:
            return f"is almost flat{shown}" + (
                '' if not signal else f", which is still {'higher' if signal > 0 else 'lower'} than on most of the last 100 {span}")
        way = 'rises' if change > 0 else 'falls'
        if not signal:
            return f"{way} by a usual amount{shown}"
        if (signal > 0) == (change > 0):
            return f"{way} {({1: 'a little more', 2: 'more', 3: 'much more'}[abs(signal)])} than usual{shown}"
        return f"{way}{shown}, which is little compared with the last 100 {span}"

    momentum = f"The 5-{span[:-1]} trend line of the price {slope_text(change5, push, 0.5, f' ({signed(change5)})')}"
    if math.isfinite(price5):
        momentum += (f"; the price itself is about where it was five {span} ago" if abs(price5) < 0.05 else
                     f"; the price itself is {pct_text(price5)} {'higher' if price5 > 0 else 'lower'} than five {span} ago")
        apart = (prices[-6:].max() / prices[-6:].min() - 1) * 100
        if abs(change5) < 0.5:
            momentum += f". In between, closing prices were up to {pct_text(apart)} apart"
    momentum += '.'
    against = trend_tone and math.isfinite(price5) and abs(price5) >= 0.5 and (price5 > 0) != (trend_tone > 0)
    if against:   # a rebound in a downtrend, a dip in an uptrend: which of the two lines says what
        momentum += f" The {'trend' if hourly else 'long-term trend'} ({{vsSMA200}}) still points {'up' if trend_tone > 0 else 'down'}."
    # the word for the move follows the direction of the line; "move" when rank and direction disagree
    move = 'move' if push and (push > 0) != (change5 >= 0) else 'rally' if push > 0 else 'drop'
    if not math.isfinite(quantiles['VROC5']):
        momentum += ' No trading volume is available.'
    else:
        momentum += f" The trend line of trading volume {slope_text(vchange, flow, 2.0)}"
        if push and flow:
            momentum += (f", which makes the {move} {'more convincing' if flow > 0 else 'less convincing'}"
                         + ('' if flow > 0 else f": bar {{VROC5}} is {colours[volume_tone(push, flow)]}"))
        momentum += '.'
    paragraphs.append(('Momentum', 'roc5-and-vroc5', ['ROC5', 'VROC5'], html.escape(momentum, quote=False)))

    # Chart Activity: which of the five values stand out and to which side; the points are explained in the glossary
    called = {'RSI14': 'RSI', 'SMA7': 'average price', 'VMA7': 'average volume', 'ROC5': 'price trend line',
              'VROC5': 'volume trend line'}
    if len(df) < ACTIVITY_MIN_VALUES:
        activity_line = 'Not available yet: there is too little history.'
    else:
        outside = {side: [f"{called[column]} ({{{column}}})" for column in called if points[column] * side > 0]
                   for side in (1, -1)}
        count = len(outside[1]) + len(outside[-1])
        parts = [f"{word}: {', '.join(outside[side])}" for side, word in ((1, 'high'), (-1, 'low')) if outside[side]]
        limit = f"highest or lowest 10% of the last 100 {span}"
        activity_line = (f"{['None', 'One', 'Two', 'Three', 'Four', 'All'][count]}{' of the' if count < 5 else ''} five values "
                         f"({{RSI14}}–{{VROC5}}) count{'s' if count < 2 else ''} as unusual ({limit}).")
        if count:
            activity_line += f" {'; '.join(parts)}.".replace(' high:', ' High:', 1) if outside[1] else f" Low: {', '.join(outside[-1])}."
        if any(quantiles[column] <= 10 for column in ACTIVITY_VOLUME):   # activity_points: only high volume counts
            activity_line += ' Low volume does not count here.'
    paragraphs.append(('Chart Activity', 'chart-activity', [], html.escape(activity_line, quote=False)))

    if market and not hourly:
        # Market (information only): five days vs. the index, the figure of the table; the last day only when the asset
        # and the index were more than 1 percentage point apart (the verdict for the Guide uses the same limit)
        relative = market['relative_5d']
        both5 = all(isinstance(market.get(key), (int, float)) and math.isfinite(market[key])
                    for key in ('asset_5d', 'index_5d'))
        market_tone = 1 if relative > 1 else -1 if relative < -1 else 0
        market_line = (f"Over five days {inside} did {({1: 'better than', 0: 'about as well as', -1: 'worse than'}[market_tone])} "
                       f"the {market['index']}"
                       + (f" ({signed(market['asset_5d'])} against {signed(market['index_5d'])})" if both5 else '') + '.')
        if market.get('stale'):   # the index is a day behind: compared up to the last day both have
            market_line += f" Compared up to {market['day']:%d/%m}: the index has no newer price yet."
        mine, theirs = market['asset_1d'], market['index_1d']
        if abs(mine - theirs) > 1.0:
            sector = (f", the {market['sector'].split(' (')[0]} sector {signed(market['sector_1d'])}" if market['sector'] else '')
            market_line += (f" On {'that' if market.get('stale') else 'the last trading'} day it changed {signed(mine)}, "
                            f"the index {signed(theirs)}{sector}.")
        table_rows.append(row('vsIndex', f"{relative:+.1f}pp", tone=market_tone,
                              label={1: 'above', 0: 'equal', -1: 'below'}[market_tone]))
        paragraphs.append(('Market comparison', 'vsindex', ['vsIndex'], html.escape(market_line, quote=False)))
    if quality_info and not hourly:
        # Quality (yearly accounts): the bars rate the position in the comparison list; the headlines repeat the words
        # of the line "Company" in the head
        table_rows += [row(*one) for one in quality_info['rows']]
        words = company_summary(quality_info)
        about_quality, about_price = quality_info['short']
        rated = words and words['quality_word']
        valued = words and words['valuation_word']
        paragraphs += [(f"Company quality{f': {rated}' if rated else ''}", 'profit-safety-price-growth',
                        ['Profit', 'Safety', 'Growth'], html.escape(about_quality, quote=False)),
                       (f"Valuation{f': {valued}' if valued else ''}", 'price-evebitda', ['Price'],
                        html.escape(about_price, quote=False))]
    # ---- the message (the user's layout of 21/12/2026): "In short", both scores below each other with a word, the
    # whole table visible, then - folded - what the lines mean. Since 24/12/2026 lines that belong together share one
    # short text (before: one description per line, about 450 words). The numbers are looked up by the name of the line,
    # so a text can never carry the number of another line.
    # with 10 or more lines the numbers get two digits (01, 02 ...): the columns stay aligned
    digits = len(str(len(table_rows)))
    numbered = [f"{number:0{digits}d} {line_text}" for number, line_text in enumerate(table_rows, 1)]
    place_of = {line_text.split()[0]: str(number) for number, line_text in enumerate(table_rows, 1)}
    told = [column for _, _, columns, _ in paragraphs for column in columns]
    if told != list(place_of):   # every line of the table once, in its order
        raise ValueError(f"Descriptions {told} for the lines {list(place_of)} of the table")
    lines_text = []
    for title, anchor, columns, text in paragraphs:
        for column, number in place_of.items():
            text = text.replace(f'{{{column}}}', number)
        span_text = (f" ({place_of[columns[0]]}{f'–{place_of[columns[-1]]}' if len(columns) > 1 else ''})" if columns else '')
        lines_text.append(f"<b>{glossary_link(title, anchor)}{span_text}</b>\n{text}")
    if not hourly and len(df) >= ACTIVITY_MIN_VALUES:   # daily: the details of the line Situation, with the chart pattern
        everything = situations if situations is not None else [found] if found else []
        last_day = df['Date'].iloc[-1] if 'Date' in df else None
        blocks = [situation_details(everything, phase, pattern, last_day, brief, trend_tone if trend_known else None)
                  for brief in (False, True)]
    else:
        blocks = ['']

    # the lines below each other: Chart Activity, the situation, the company, the investment risk
    activity = score if len(df) >= ACTIVITY_MIN_VALUES else None
    head = [f"{glossary_link('Chart Activity', 'chart-activity')}: {activity_text(activity)}"]
    # always there (the user, 23/12/2026); looked for on daily prices only
    shown = (activity_text(None) if activity is None else 'only in the daily analysis' if unit != 'days' else
             situation_short(found, phase))
    named = (found or phase) if activity is not None and unit == 'days' else None
    # the number and name lead to their own entry, as in the folded part (the user, 24/12/2026)
    shown = situation_link(named) if named and named.get('number') else html.escape(shown)
    head.append(f"{glossary_link('Situation', 'situation')} (beta): {shown}")
    company_line = company_summary(quality_info) if quality_info and not hourly else None
    if company_line:   # no score and no rating of an alarm: the glossary says so; "(info only)"
        # stood in the line itself in 0.1.38b7 and b8 and left on the user's word
        head.append(f"{glossary_link('Company', 'company')}: {html.escape(company_line['line'])}")
    if risk:
        head.append(f"{glossary_link('Investment Risk', 'investment-risk')}: {risk['class']}/7 ({risk['word']})")
    elif risk_note:
        head.append(f"{glossary_link('Investment Risk', 'investment-risk')}: {html.escape(risk_note)}")
    head = "<b>" + "\n".join(head) + "</b>"
    # In short: what happened, no forecast - trend of line 1, the price over five values, five days against the
    # index; a second sentence when falling volume weakens the move
    short = None
    if math.isfinite(price5):
        moved = 0 if abs(price5) < 0.5 else 1 if price5 > 0 else -1
        verb = {1: 'rose', -1: 'fell', 0: 'moved little'}[moved]
        if not math.isfinite(sma200):
            short = f"{who} {verb}"
        elif trend_tone == 0:
            short = f"{who} has no clear trend and {verb}"
        else:
            short = (f"{who} is in {'an uptrend' if trend_tone > 0 else 'a downtrend'} "
                     + ('and moved little' if moved == 0 else f"and {verb} further" if moved == trend_tone
                        else f"but {verb}"))
        short += f" over the last five {span} ({signed(price5)})"
        if market and not hourly and not market.get('stale'):   # a day behind: the market part names the day
            relative = market['relative_5d']
            short += (f", in line with the {market['index']}" if abs(relative) <= 1.0 else
                      f", {abs(relative):.1f} points {'better' if relative > 0 else 'worse'} than the {market['index']}")
        short = f"In short: {short}."
        if push and flow < 0:
            short += (f" {'Falling' if vchange < 0 else 'Weak'} trading volume makes the {move} less convincing.")
    summary = (html.escape(short, quote=False) + "\n\n" if short else '') + head
    table = f"<pre>{html.escape(chr(10).join(numbered))}</pre>"
    bars = tuple(sum(PERCENTILE_COLOURS[tone] in one for one in table_rows) for tone in (1, 0, -1))   # lines with a green, yellow, red bar
    for block in blocks:   # the short form of the block Situation only when the message would get too long
        described = "<b>What do these indicators mean?</b>\n\n" + "\n\n".join(lines_text + ([block] if block else []))
        message = f"{summary}\n\n{table}\n<blockquote expandable>{described}</blockquote>"
        if telegram_length(message) <= DETAILS_MAX:
            break
    # the questions that fit these figures (with_question)
    fits = {'oversold': rsi_now <= 30 and trend_known and price < sma200,
            'percent': bool(named) and named.get('percent') is not None,
            'crossover': not hourly and bool(phase) and phase.get('label') == 'sideways',
            'activity': activity is not None and activity > SCORE_LIMIT and price5 < 0,
            'company': bool(company_line) and company_line['quality_word'] == 'strong' and company_line['valuation_word'] == 'high',
            'volume': price5 > 0 and push > 0 and flow < 0}
    # score: the number for the alarms, also with a short history; direction: 1 up, -1 down, 0 unclear
    return {'learn': {topic for topic, yes in fits.items() if yes}, 'score': score, 'activity': activity, 'direction': direction,
            'situation': found, 'quantiles': quantiles, 'message': message, 'bars': bars, 'texts': {'pattern': pattern_text}}


# Alarm and info switches (config.ini [alerts], see classes.read_alert_settings)
# Alarms: detailed messages that ring; infos: short silent ones. In the backtest of 12/2026 no signal had
# a proven edge: both describe what happened, they do not forecast it.
# Per line in config.ini: name = <stocks>; <crypto>, each one of alarm | info | off
ALERTS = {
    # key: (codes, label, default for stocks, default for crypto, exact rule (for the AI prompt),
    #       plain description (for /smart_alert_config))
    'positive5':      (('121',), 'Positive-5', 'alarm', 'alarm', '5-day trend line +10 % (uptrend)',
                       'the trend line of the last 5 days rose more than 10 %'),
    'score8':         (('141',), 'Activity>6', 'info', 'alarm', 'first day with Chart Activity above 6, up or down',
                       'an unusually active day, up or down: the line Situation says what is happening'),
    'oversold':       (('151',), 'Oversold', 'alarm', 'off',
                       'after a strong sell-off (Chart Activity above 6, downwards) the 12-day average turns up',
                       'after a strong fall the price turns up again'),
    'cross_ema_sell': (('201',), 'Short-term trend down', 'alarm', 'alarm',
                       'the 12-day average falls below the 26-day average (only own positions)',
                       'the average price of the last days falls below the one of the last weeks'),
    'loss_limit':     (('211',), 'Loss limit', 'alarm', 'alarm',
                       'total P&L of an own position falls below total_loss_limit in [alertsconfig]',
                       'your position fell below your loss limit'),
    'cross_ema_buy':  (('301',), 'Short-term trend up', 'info', 'info', 'the 12-day average rises above the 26-day average',
                       'the average price of the last days rises above the one of the last weeks'),
    'negative5':      (('321',), 'Negative-5', 'info', 'info', '5-day trend line -10 %',
                       'the trend line of the last 5 days fell more than 10 %'),
    'high100':        (('361',), '100-day high', 'info', 'alarm',
                       'after a new 100-day high the 12-day average turns down',
                       'after a 100-day high the price turns down'),
    'low100':         (('362',), '100-day low', 'info', 'info',
                       'after a new 100-day low the 12-day average turns up',
                       'after a 100-day low the price turns up'),
    # chart pattern: up (bottom patterns, buy-relevant) and down (top patterns, sell-relevant) set on their own
    'pattern_up':     (('331',), 'Pattern up', 'info', 'info', 'chart pattern breaks up (double/triple bottom, '
                       'inverse head and shoulders; daily stock charts only)',
                       'a chart pattern breaks up'),
    'pattern_down':   (('332',), 'Pattern down', 'info', 'info', 'chart pattern breaks down (double/triple top, '
                       'head and shoulders; daily stock charts only)',
                       'a chart pattern breaks down'),
}
# Who gets a signal (third value in config.ini [alerts]): all = every asset of the analysis, portfolio_only =
# only assets you hold. Default: buy-relevant signals for all, sell-relevant ones only for your portfolio.
# Short-term trend down and Loss limit need your position: they only come for assets you hold anyway.
ALERT_SCOPES = ('all', 'portfolio_only')
ALERT_SCOPE_DEFAULTS = {'positive5': 'all', 'score8': 'all', 'oversold': 'all', 'cross_ema_sell': 'portfolio_only',
                        'loss_limit': 'portfolio_only', 'cross_ema_buy': 'all', 'negative5': 'portfolio_only',
                        'high100': 'portfolio_only', 'low100': 'all', 'pattern_up': 'all',
                        'pattern_down': 'portfolio_only'}
ALERT_KINDS = ('alarm', 'info', 'off')
# The limit of Chart Activity (0-15) for "Activity>6" (above it, up or down; its name was Score>6 until 0.1.42b1) and for the
# sell-off of "Oversold" (above it, downwards): "unusual" and "very unusual" days, 6 % of all. The key of the setting
# stays score8 (config.ini of the users); until 0.1.42b2 the limits stood on the old score (-15 to +15).
SCORE_LIMIT = 6
TURN_DAYS = 10   # Oversold / 100-day low / 100-day high: the extreme within the last 10 days, then the turn


def signal_word(buy_sell, watched=False):
    """The end of the trigger line of an alarm: what the signal asks of you, without the words buy or sell (no
    signal had a proven edge in the backtest). A rise signal is "worth a look"; a fall signal asks you to review
    your position, or is "a warning" for an asset you only watch. None (Activity>6): the signal has no direction."""
    if buy_sell is None:
        return 'look at the Situation'
    if buy_sell == 'Buy':
        return 'worth a look'
    return 'a warning' if watched else 'review your position'


def decision_note(kind, buy_sell):
    """Short last line below an alarm or info: a signal is no decision, the AI buttons give more information, the
    user decides. Backtest of 12/2026 (backtests/all_alerts.py): no signal had a proven edge for stocks or crypto,
    so the line is the same for all. Infos stay neutral (no buy/sell); Guide (API) only with a Claude API key.
    buy_sell None (Activity>6): neither, the day can go up or down."""
    ai = '🤖 Guide (File or API)' if claude_available() else '🤖 Guide (File)'
    if buy_sell is None:
        return f'It says how unusual the day is, not where the price goes. More information: {ai}. You decide.'
    start = f'Not a {buy_sell.lower()} decision: no' if kind == 'alarm' else 'No'
    return f'{start} proven edge in the backtest. More information: {ai}. You decide.'


LOSS_LIMIT_CODE = '211'   # the user's own limit: always a message of its own


def alarm_messages(alarms):
    """The messages for the alarms and infos of one asset from one analysis: [(codes, info)]. The loss limit comes first
    and alone; all other signals share one message (chart, figures and buttons are the same), alarms before infos. It
    rings when an alarm is among them. One signal: its message as it is. The signals stay separate everywhere else
    (settings, sent_alarms.json, journal)."""
    alone = [([code], info) for code, info in alarms.items() if code == LOSS_LIMIT_CODE or not info.get('trigger')]
    rest = [(code, info) for code, info in alarms.items() if code != LOSS_LIMIT_CODE and info.get('trigger')]
    rest.sort(key=lambda entry: entry[1]['kind'] == 'info')   # stable: the order of the signals stays
    if len(rest) < 2:
        return alone + [([code], info) for code, info in rest]
    base = rest[0][1]
    lines = '\n'.join(f"• {info['trigger']}{' (info)' if info['kind'] == 'info' else ''}" for _code, info in rest)
    message = base['msg'].replace(base['trigger_line'], f"Triggers ({base['period']}):\n{lines}", 1)
    if len({info['side'] for _code, info in rest}) > 1:   # up, down or no direction together: the last line for all of them
        head, _, tail = message.rpartition(html.escape(base['note']))
        message = head + html.escape(decision_note('info', 'Buy')) + tail
    return alone + [([code for code, _info in rest],
                     dict(base, msg=message, priority=max(info['priority'] for _code, info in rest)))]


def alert_active(settings, key, asset_type=None):
    """'alarm', 'info' or None (off). settings: {key: (kind for stocks, kind for crypto)};
    a missing entry uses the default. Without a known asset type the stock setting is used, else crypto."""
    stock, crypto = (settings or {}).get(key, (ALERTS[key][2], ALERTS[key][3]))
    kind = crypto if asset_type == 'crypto' else stock if asset_type == 'stock' else (stock if stock != 'off' else crypto)
    return None if kind == 'off' else kind


alert_settings = {}   # set by main.py from config.ini
alert_scopes = {}     # set by main.py from config.ini: {key: 'all' or 'portfolio_only'}


def alarm(df, symbol, watch_list, current_profit_pct, amount_older_than_one_year, amount_older_than_one_year_pct, data_type, pattern=None, sr_zones=None, asset_type=None,
          yesterday_profit_pct=None, market=None, quality_info=None, ticker=None, live=None, risk=None,
          risk_note=None, found_situation=None, phase=None, situations=None, late_loss=None):
    """Alarms and infos of one asset. df: the finished days only (finished_days); live: the running day (current
    price) or None. All signals stand on daily closes, except the loss limit: a price alarm with the current price,
    marked "Intraday" while the day runs. late_loss: a loss limit crossed since the last check (cl.CryptoStock.loss_since)."""

    alarms = {}
    tech_indicators = None  
    score = 0

    details = analysis_details(df, pattern, 'days' if data_type == '100d' else 'hours', sr_zones, market,
                               quality_info=quality_info,
                               name=symbol, asset_type=asset_type, risk=risk, risk_note=risk_note,
                               found_situation=found_situation, phase=phase, situations=situations)
    # the class in the head (analysis_details), the comparison and the largest fall in the folded part
    details['message'] = with_folded(details['message'], risk_folded(risk))
    score = details['score']
    tech_indicators = {**details['quantiles'], 'bars': details['bars']}
    current_EMA_diff_pct = (df['Fast EMA'].iloc[-1] - df['Slow EMA'].iloc[-1]) / df['Slow EMA'].iloc[-1] * 100
    yesterday_EMA_diff_pct = (df['Fast EMA'].iloc[-2] - df['Slow EMA'].iloc[-2]) / df['Slow EMA'].iloc[-2] * 100

    # header line 1 as in all messages with a chart: "Name (TICKER)" (ticker missing: only the name)
    heading = f"<b>{html.escape(f'{symbol} ({ticker})' if ticker else symbol)}</b>\n"
    # while the day runs: the figures stand on the last close, the price is the current one
    now_line = f"<i>{html.escape(live_text(df, live, asset_type))}</i>\n" if live is not None else ''

    def create_alarm(code, buy_sell, indicator, value, important=True):
        # important=False: never high priority (signal without proven advantage in the backtest)
        same_way = details['direction'] == (1 if buy_sell == "Buy" else -1)
        priority = 1 if important and score > SCORE_LIMIT and same_way else 0
        # Telegram HTML (bold/italic/monospace), therefore escape texts with html.escape
        linked = trigger_link(code, indicator)
        trigger = f"{linked} – {signal_word(buy_sell, watch_list)}"
        trigger_line = f"Trigger: {linked} ({data_type}) – {signal_word(buy_sell, watch_list)}"
        message = (
            # signal_word: a signal to look at the asset, not a recommendation (see decision_note);
            # no separate kind line: the direction is part of the trigger line
            # header: the asset, then the kind of alarm, then what triggered it
            heading + lynch_line(quality_info) +
            f"{trigger_line}\n{now_line}\n"
            + with_question(details['message'], details['learn'], code)
        )
        if watch_list:
            message += "\n\n<i>Watched asset – not in your portfolio.</i>"
        elif asset_type == 'crypto':   # held longer than one year: tax-free in Germany (only for crypto)
            message += "\n\n" + html.escape(older_text(amount_older_than_one_year, amount_older_than_one_year_pct))
        alarms[code] = {"value": value, "priority": priority, "msg": message, "kind": "alarm",
                        "trigger": trigger, "trigger_line": trigger_line}

    # Date only: CoinGecko returns the current time as the last value.
    value_ts = int(pd.Timestamp(df['Date'].iloc[-1]).normalize().timestamp())

    def create_info(code, title, value, note):
        # Info: a notable event (no buy/sell wording, never important, not counted in the alarm journal)
        # header: the asset, then "Info", then what triggered it (as the alarms)
        linked = trigger_link(code, title)
        trigger_line = f"Trigger: {linked} ({data_type})"
        message = (heading + lynch_line(quality_info) + f"{trigger_line}\n{now_line}\n"
                   + with_question(details['message'], details['learn'], code)
                   + f"\n\n<i>{html.escape(note)}</i>")
        if watch_list:
            message += "\n<i>Watched asset – not in your portfolio.</i>"
        alarms[code] = {"value": value, "priority": 0, "msg": message, "kind": "info",
                        "trigger": linked, "trigger_line": trigger_line}

    def emit(key, code, buy_sell, title, value, note, important=True):
        # Alarm or info, as chosen in config.ini [alerts] (or nothing when switched off for this asset type).
        # note None: the usual last line (decision_note)
        kind = alert_active(alert_settings, key, asset_type)
        note = note or decision_note(kind, buy_sell)
        if watch_list and alert_scopes.get(key, ALERT_SCOPE_DEFAULTS[key]) == 'portfolio_only':
            return   # watched asset you do not hold: this signal only for your portfolio (config.ini [alerts])
        if kind == 'alarm':
            create_alarm(code, buy_sell, title, value, important)
            alarms[code]["msg"] += f"\n\n<i>{html.escape(note)}</i>"
        elif kind == 'info':
            create_info(code, title, value, note)
        if code in alarms:   # for the message of several signals (alarm_messages)
            alarms[code].update(side=buy_sell, note=note, period=data_type, reason=title)   # reason: for the journal

    # Signals for all assets with 1 in assets.ini, also watched ones you do not own yet (sell: only your own,
    # see emit).
    # Trend filter: Positive-5 only above the SMA200 (uptrend); without 200 values it does not block.
    sma200 = df['SMA200'].iloc[-1] if 'SMA200' in df else np.nan
    uptrend = not df['Price'].iloc[-1] <= sma200
    roc_now, roc_before = df['ROC5'].iloc[-1], df['ROC5'].iloc[-2]
    daily = data_type == "100d"
    # Positive-5: only on the first value above the threshold, not on every following value
    if uptrend and roc_now > seven_day_price_change and not roc_before > seven_day_price_change:
        emit('positive5', "121", "Buy", f"5-day trend line {roc_now:+.1f} % > +{seven_day_price_change:g} %", value_ts,
             None)

    # Activity>6: the first day above SCORE_LIMIT, up or down and in every trend. The number alone triggers; what happened
    # stands in the line Situation, the user judges it (the user, 23/12/2026). Never marked as important: it has no
    # direction, and every one of these days is above the limit
    if daily and details['activity'] is not None and score > SCORE_LIMIT >= activity_of(df.iloc[:-1])[0]:
        emit('score8', "141", None, f"{activity_word(score).capitalize()} chart activity", value_ts, None, important=False)

    # Turning points (since 0.1.14): Oversold, 100-day low and 100-day high are reported only when the price
    # turns, like the dots of the 100-day low/high of the fast EMA in the chart: the 12-day average (Fast EMA)
    # turns today (up after a low, down after a high) and the extreme was within the last TURN_DAYS days.
    # Before 0.1.14 the message came on the day of the extreme, while the price could still keep falling/rising.
    ema = df['Fast EMA'] if 'Fast EMA' in df else None
    turned_up = ema is not None and len(ema) >= 3 and ema.iloc[-1] > ema.iloc[-2] <= ema.iloc[-3]
    turned_down = ema is not None and len(ema) >= 3 and ema.iloc[-1] < ema.iloc[-2] >= ema.iloc[-3]

    # Oversold: after a strong sell-off (Chart Activity above SCORE_LIMIT, downwards, within the last days) the average
    # turns up. The direction of a past day comes from its figures (activity_of).
    # Crypto tended to keep falling after sell-offs, therefore the default is stocks only. No SMA200 filter.
    if daily and turned_up and len(df) > TURN_DAYS + 30:
        past = (activity_of(df.iloc[:len(df) - back]) for back in range(1, TURN_DAYS + 1))
        if any(value > SCORE_LIMIT and side < 0 for value, side in past):
            emit('oversold', "151", "Buy", "Strong sell-off, the 12-day average turns up",
                 value_ts, None, important=False)

    # Trend turns down: only for assets in your portfolio (no proven edge, docs/dev/backtesting.md)
    if daily and not watch_list and yesterday_EMA_diff_pct > 0 and current_EMA_diff_pct < 0:
        emit('cross_ema_sell', "201", "Sell", "12 < 26-day average", value_ts,
             None)

    # Loss limit: the total P&L of an own position (value vs. FIFO buy price) falls below your limit
    # (config.ini [alertsconfig] total_loss_limit) - on the day it crosses the limit, again after a recovery above it
    # A price alarm: while the day runs with the current price (live_state), marked "Intraday", value = that day
    crossed = yesterday_profit_pct is not None and loss_crossed(yesterday_profit_pct, current_profit_pct, total_loss_limit)
    if daily and not watch_list and (crossed or late_loss):
        loss_ts = int(pd.Timestamp(live['date']).normalize().timestamp()) if live is not None else value_ts
        pnl = f"{'Intraday: total' if live is not None else 'Total'} P&L {current_profit_pct:+.1f} % < {total_loss_limit:g} %"
        note = (f"Your position is now more than {abs(total_loss_limit):g} % below your buy price (FIFO). "
                "Check your plan: stop loss, hold or buy more? Risk alarm for your own limit, not a forecast.")
        if not crossed and late_loss['recovered']:
            days = late_loss['days']
            shown = ', '.join(f'{day:%d/%m/%Y}' for day in days[-3:]) + (f' and {len(days) - 3} times before' if len(days) > 3 else '')
            pnl = (f"Total P&L fell below {late_loss['limit']:g} % on {shown} (lowest {late_loss['lowest']:+.1f} %), "
                   f"now {current_profit_pct:+.1f} %")
            loss_ts = late_loss['value']
            note = ("CaSa sees this only now: it did not check at that time. The loss is back above your limit. "
                    "Risk alarm for your own limit, not a forecast.")
        elif not crossed and late_loss['days']:
            pnl += f" since {late_loss['days'][-1]:%d/%m/%Y}"
            loss_ts = late_loss['value']
            note = "CaSa sees this only now: it did not check at that time. " + note
        elif not crossed:
            note = "CaSa does not know the day your position fell below the limit. " + note
        if late_loss and not late_loss['recovered']:   # several crossings: one message
            reported = pd.Timestamp(live['date'] if live is not None else df['Date'].iloc[-1]).date() if crossed else late_loss['days'][-1:]
            before = [day for day in late_loss['days'] if day != reported and [day] != reported]
            if before:
                note += (' It had also fallen below the limit on ' + ', '.join(f'{day:%d/%m/%Y}' for day in before[-3:])
                         + (' and before' if len(before) > 3 else '') + '.')
        emit('loss_limit', "211", "Sell", pnl, loss_ts, note)
        if '211' in alarms and not crossed and late_loss['recovered']:
            alarms['211']['recovered'] = True   # not in the alarm journal: its price of today is not that of the crossing

    if daily and yesterday_EMA_diff_pct < 0 and current_EMA_diff_pct > 0:
        emit('cross_ema_buy', "301", "Buy", "12 > 26-day average", value_ts,
             None, important=False)

    if roc_now < -seven_day_price_change and not roc_before < -seven_day_price_change:
        emit('negative5', "321", "Sell", f"5-day trend line {roc_now:+.1f} % < -{seven_day_price_change:g} %", value_ts,
             None, important=False)

    if daily and len(df) >= 100:
        prices = df['Price']
        recent = range(len(prices) - 1 - TURN_DAYS, len(prices) - 1)   # the last days before today
        if turned_down and int(np.argmax(prices.to_numpy())) in recent:
            emit('high100', "361", "Sell", "100-day high, the 12-day average turns down", value_ts,
                 None, important=False)
        if turned_up and int(np.argmin(prices.to_numpy())) in recent:
            emit('low100', "362", "Buy", "100-day low, the 12-day average turns up", value_ts,
                 None, important=False)

    # Chart pattern: fresh breakout through the neckline (today or the value before); value = date of the
    # breakout, so the same breakout is reported only once.
    if pattern is not None and pattern['status'] == 'breakout' and pattern['at'][0] <= 1:
        breakout_ts = int(pd.Timestamp(df['Date'].iloc[-1 - pattern['at'][0]]).normalize().timestamp())
        direction = 'down' if pattern['top'] else 'up'
        emit('pattern_down' if pattern['top'] else 'pattern_up', "332" if pattern['top'] else "331",
             "Sell" if pattern['top'] else "Buy",
             f"Price broke {direction} out of {'an' if pattern['name'][:1].lower() in 'aeiou' else 'a'} "
             f"{pattern['name'].lower()}", breakout_ts,
             None, important=False)

    return alarms, tech_indicators, score

def linear_remap(value, old_min, old_max, new_min, new_max):
    """Maps value linearly from [old_min, old_max] to [new_min, new_max].
       If old_min == old_max, the middle of the target interval is returned."""
    if old_max == old_min:
        return 0.5 * (new_min + new_max)
    t = (value - old_min) / (old_max - old_min)
    return new_min + t * (new_max - new_min)


def older_than_one_year(df):
    current_date = datetime.now()
    one_year_ago = current_date - timedelta(days=365)
    filtered_df = df[df['Date'] < one_year_ago]
    total_amount = filtered_df['Amount'].sum()
    
    return total_amount

def older_text(amount, percent):
    """Crypto held longer than one year (tax-free in Germany): quantity and share, with [privacy] telegram
    only the share."""
    if privacy_telegram:
        return f"Held >1 year: {percent:.2f} % of the position"
    return f"Amount >1 year: {amount:.2f} ({percent:.2f} %)"


def format_euro(value):
    # number format: 71,660.12 €
    return f"{value:,.2f} €"


def format_price(value, currency):
    """The price in the currency of its exchange: 318.40 $, 2,450.00 SEK, 3,120 ¥ (yen and won have no cents)."""
    return f"{value:,.{0 if currency in ('JPY', 'KRW') else 2}f} {CURRENCY_SIGNS.get(currency, currency)}"


def format_euro_short(value):
    """Short euro amount for the figure list (at most 8 characters, like 26.1B for the volume):
    451.90 €, 43.38 k€, 451.9 k€, 1.23 M€; below 1 cent with two significant digits."""
    size = abs(value)
    if size < 999.995:   # below what rounds to 1,000.00 €
        return f"{value:.2f} €" if size >= 0.01 or value == 0 else f"{value:.2g} €"
    scaled, unit = (value / 1e6, 'M€') if size >= 999.95e3 else (value / 1e3, 'k€')
    return f"{scaled:.2f} {unit}" if abs(round(scaled, 2)) < 100 else f"{scaled:.1f} {unit}"

TYPE_LABELS = {'crypto': 'Crypto', 'etf': 'ETF', 'commodity': 'Commodity'}   # below the name in the tables
SPLIT_GROUPS = {'etf': 'ETFs', 'commodity': 'Commodities'}   # groups of their own in the tables by sector


SECTOR_UNKNOWN = 'Sector unknown'
OWN_BAND = 2.0            # dot of an own position: yellow up to this total profit or loss in %, so that small moves change no colour
OWN_ROLES = {'green': 'up', 'yellow': 'middle', 'red': 'down', 'grey': 'muted'}   # the dot -> its colour in style.py


def stored_sector(symbol):
    """The sector of a stock from the stored figures, or None; nothing is loaded."""
    sector = (quality_figures(symbol, refresh=False) or {}).get('sector') or None
    return SECTOR_ETFS.get(sector, (None, sector))[1]


def stored_kind(symbol):
    """'commodity', 'etf' or 'stock' for the tables, from the stored figures; nothing is loaded."""
    return 'commodity' if is_commodity(symbol) else 'etf' if (quality_figures(symbol, refresh=False) or {}).get('etf') else 'stock'


def table_groups(df):
    """The rows of the Daily Screening by group: [(heading, rows)]. The sectors of the stocks by name, so that each stands in the
    same place every day, then ETFs, commodities and crypto; in a group by the change of the day. One group needs no heading."""
    last = [*SPLIT_GROUPS.values(), 'Crypto', SECTOR_UNKNOWN]
    kinds = df['Type'].map({**SPLIT_GROUPS, 'crypto': 'Crypto'})
    sectors = df['Sector'] if 'Sector' in df else pd.Series(None, index=df.index, dtype=object)
    names = kinds.where(kinds.notna(), sectors.where(sectors.notna(), SECTOR_UNKNOWN))
    groups = [(name, rows.sort_values('1d P&L [%]', ascending=False)) for name, rows in df.groupby(names)]
    groups.sort(key=lambda group: (last.index(group[0]) + 1 if group[0] in last else 0, group[0]))
    return groups if len(groups) > 1 or df.attrs.get('part') else [(None, rows) for _, rows in groups]


TABLE_ROWS = 20   # so many assets in one picture at most: a longer one is hard to read on a phone


def table_parts(df, limit=TABLE_ROWS):
    """A long table in parts for several pictures, in the order of table_groups. A group stays together unless it is longer than a
    picture; every part keeps its headings (attrs 'part')."""
    if len(df) <= limit:
        return [df]
    parts, now = [], []
    for _, rows in table_groups(df):
        if now and len(now) + len(rows) > limit:
            parts.append(now)
            now = []
        now = now + list(rows.index)
        while len(now) > limit:
            parts.append(now[:limit])
            now = now[limit:]
    parts = [df.loc[part] for part in parts + [now] if part]
    for part in parts:
        part.attrs['part'] = True
    return parts


def own_colour(result):
    """Colour of the dot of an own position from its total profit or loss in %; grey when it is not known."""
    if result is None or pd.isna(result):
        return 'grey'
    return 'green' if result > OWN_BAND else 'red' if result < -OWN_BAND else 'yellow'


def create_table_image(df, output_path, title='', subtitle='', sources=()):
    """Daily screening: by sector (table_groups), in a group sorted by 1d P&L. Column Closes: the last closes as a small line.
    With the columns Risk and Company (/screening) these two stand there instead. Column Own: the dot before an own position.
    Column Alerts: the alarms of the last seven days, at the right end. Column Quote: the price as text in the currency of its exchange,
    None in euro. Column Ratings: how many lines of the analysis have a green, a yellow, a red bar (analysis_details), in the line below the
    price; None without a count, and without any count the column has neither head nor key."""
    c, groups, ratings, HEAD = style.colours(), table_groups(df), 'Company' in df, 0.68
    at = {'name': 0.027, 'price': 0.45, 'line': (0.495, 0.665), 'd1': 0.80, 'd7': 0.895, 'activity': 1.0}
    heads = [(at['name'], 'left', 'Name / Situation')]
    counted = [count for count in df.get('Ratings', ()) if isinstance(count, (tuple, list))]
    if ratings:
        at.update(price=0.41, d1=0.535, d7=0.63, risk=0.69, company=0.735)
        heads += [(at['risk'], 'center', 'Risk'), (at['company'], 'left', 'Company')]
    else:
        if 'Alerts' in df:
            at.update(price=0.42, line=(0.45, 0.595), d1=0.73, d7=0.818, activity=0.915, alerts=1.0)
            heads.append((at['alerts'], 'right', 'Alerts\n7D'))
        if 'Closes' in df:
            heads.append((sum(at['line']) / 2, 'center', '30 days'))
    heads += [(at['price'], 'right', 'Price / Ratings' if counted else 'Price'), (at['d1'], 'right', 'P&L 1D'), (at['d7'], 'right', '7D'), (at['activity'], 'right', 'Chart\nActivity')]
    rows = len(df) + HEAD * sum(name is not None for name, _ in groups)
    own = set(df['Own'].dropna()) if 'Own' in df else set()
    weak = ratings and any(isinstance(company, (tuple, list)) and company[2] for company in df['Company'])
    fig, ax, top = style.table(rows, title, heads, subtitle, sources=ds.for_picture(sources), key=bool(own) or weak or bool(counted))
    key_y = style.key_place(top, rows)
    widths = style.count_widths(ax, counted) if counted else None
    renderer, S = fig.canvas.get_renderer(), style.SIZE

    def cell(x, y, text, size=S.body, color=c.ink, align='right', weight='normal'):
        return ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha=align, va='center')

    for heading, members in groups:
        if heading is not None:
            cell(0, top + HEAD * 0.6, heading, S.small, c.muted, 'left', 'bold')
            top += HEAD
            style.rule(ax, top)
        for number, (_, row) in enumerate(members.iterrows()):
            y, d1, d7 = top + 0.5, row['1d P&L [%]'], row['7d P&L [%]']
            if number:
                style.rule(ax, top)
            top += 1
            quote = row.get('Quote')
            count = row.get('Ratings') if isinstance(row.get('Ratings'), (tuple, list)) else None   # without a count the price stays where it is in every row
            price = cell(at['price'], y - 0.17 * bool(counted), '–' if pd.isna(row['Piece [€]']) else quote if isinstance(quote, str) else format_euro(row['Piece [€]']))
            right = price.get_window_extent(renderer).x0 - 14
            under = right if count is None else style.counts(ax, at['price'], y + 0.2, count, widths) - 14   # the end of the line below the name
            style.fit(cell(at['name'], y - 0.17, str(row['Name']), S.name, align='left', weight='bold'), right)
            if isinstance(row.get('Own'), str):
                ax.plot(0.009, y - 0.17, 'o', markersize=style.MARK.dot, markeredgewidth=0, color=getattr(c, OWN_ROLES[row['Own']]))
            kind = cell(at['name'], y + 0.2, TYPE_LABELS.get(row.get('Type'), 'Stock'), S.small, c.muted, 'left')
            found = row.get('Situation')
            if isinstance(found, dict):   # direction: up blue, down orange, undecided grey
                end = ax.transData.inverted().transform((kind.get_window_extent(renderer).x1, 0))[0]
                tail = f" {found['percent']}%" if found.get('percent') is not None else ''
                label = f" · {situation_name({**found, 'percent': None})}"
                below = cell(end, y + 0.2, label + tail, S.small, c.focus if found['direction'] > 0 else c.caution if found['direction'] < 0 else c.muted, 'left')
                while len(label) > 12 and below.get_window_extent(renderer).x1 > under:
                    label = label[:-1]
                    below.set_text(label.rstrip() + '…' + tail)
            if ratings:
                risk, company = row['Risk'], row['Company']
                cell(at['risk'], y, '–' if pd.isna(risk) else f'{int(risk)}/7', color=c.risk, align='center')
                if isinstance(company, (tuple, list)):
                    cell(at['company'], y - 0.17, company[0] + ('*' if company[2] else ''), S.small, align='left')
                    cell(at['company'], y + 0.2, company[1], S.small, align='left')
                else:
                    cell(at['company'], y, '–', S.small, c.muted, 'left')
            elif isinstance(row.get('Closes'), (list, tuple)):
                style.spark(ax, *at['line'], y, row['Closes'])
            if 'alerts' in at:
                alerts = row['Alerts']
                cell(at['alerts'], y, '–' if pd.isna(alerts) else f'{int(alerts)}', color=c.ink if alerts > 0 else c.muted)
            cell(at['d1'], y, '–' if pd.isna(d1) else minus(f"{d1:+.2f} %"), S.name, style.signed(d1), weight='bold')
            cell(at['d7'], y, '–' if pd.isna(d7) else minus(f"{d7:+.1f} %"), S.small, style.signed(d7))
            activity = 0 if pd.isna(row['Chart Activity']) else int(row['Chart Activity'])
            color, weight = style.activity(activity)
            cell(at['activity'], y, '–' if pd.isna(row['Chart Activity']) else f'{activity}/{ACTIVITY_MAX}', color=color, weight=weight)
    # the key of the dots and the counts stands in the picture, not in the message below it (the user, 26/12/2026)
    dots = [(c.up, f'> +{OWN_BAND:g}%'), (c.middle, f'−{OWN_BAND:g}% to +{OWN_BAND:g}%'), (c.down, f'< −{OWN_BAND:g}%')] * bool(own)
    style.key_line(ax, key_y, dots + [(c.muted, 'unknown')] * ('grey' in own), bool(counted), '* Weak balance sheet' * weak)
    style.join_foot(fig, *[text for text in ax.texts if text.get_position()[1] == key_y])
    style.save(fig, output_path)

TARGET_BAND = pm.BAND   # percentage points around the target weight that count as "on target" in the daily P&L
SINGLE_TARGET = pm.SINGLE   # a target has to be below 100: from here on it means "only this one"


def single_reached(share, target):
    """A strategy of a single ETF: with 100 % in it nothing is above the target of 99 (the user, 26/12/2026)."""
    return target >= SINGLE_TARGET and share > target


def target_status(weight, target):
    """Column Status of the daily P&L: the share of your stocks is 'BELOW' or 'ABOVE' your own target weight, 'ON TARGET'
    within TARGET_BAND points of it, '' without a target. It names the difference, not what to do about it (the user, 25/12/2026)."""
    if pd.isna(target) or pd.isna(weight):
        return ''
    if abs(weight - target) <= TARGET_BAND or single_reached(weight, target):
        return 'ON TARGET'
    return 'BELOW' if weight < target else 'ABOVE'


def day_total(df):
    """(€, %, positions with a 1d P&L, all positions) of the total row of the daily P&L. A missing value is no zero: € and %
    count only the positions that have one (the % of their value yesterday), NaN without any."""
    d1, held = df['1d P&L [€]'], df['Value [€]'].isna() | (df['Value [€]'] > 0)
    total = d1.sum(min_count=1)
    yesterday = (df['Value [€]'] - d1).sum()   # without the rows that have no 1d P&L
    return total, total / yesterday * 100 if yesterday else 0.0, int((d1.notna() & held).sum()), int(held.sum())


def create_pnl_image(df, output_path, title='', subtitle='', amounts=None, sources=()):
    """Daily P&L of the own positions (crypto and stocks together) in the style of the daily screening:
    sorted by the share of your stocks (then crypto by value), total row at the bottom.
    df columns: Name, Type, Value [€], 1d P&L [€], 1d P&L [%], Total P&L [€], Total P&L [%]; optional
    Weight [%] (share of your stocks) and Target [%] (target weight), each in its own column, and with them the
    column Status (target_status). The name stands first, then what belongs to the target, then the money (the user, 25/12/2026).
    An empty Value [€] is a position nobody knows the price of: '–', no share and no part of the total row.
    amounts=False (default with [privacy] telegram): no euro amount - the value column is the share of all
    positions in %, 1d and total P&L in % only."""
    c, S = style.colours(), style.SIZE
    GREEN, RED, GREY, DARK = c.up, c.down, c.muted, c.ink
    if amounts is None:
        amounts = not privacy_telegram
    all_value = df['Value [€]'].sum()

    def value_cell(value):
        if pd.isna(value):
            return '–'
        if amounts:
            return format_euro(value)
        return f"{value / all_value * 100:.1f} %" if all_value > 0 and df['Value [€]'].notna().all() else '–'

    def pct_color(value):
        return GREEN if value > 0 else RED if value < 0 else GREY

    def euro_signed(value):
        return ('+' if value > 0 else '−' if value < 0 else '') + format_euro(abs(value))

    # own columns "share", "target" and "status" after the name when the stocks have a share
    shares = 'Weight [%]' in df and (df['Weight [%]'].notna().any() or df.loc[df['Type'] != 'crypto', 'Value [€]'].isna().any())
    # largest share first, then the rest (crypto) by value; 1d P&L empty (NaN): stocks with values of an
    # earlier day (weekend), shown as '–'
    order = df['Weight [%]'].fillna((df['Type'] != 'crypto') - 1.0) if shares else pd.Series(0, index=df.index)
    df = (df.assign(_order=order).sort_values(['_order', 'Value [€]'], ascending=False)
          .drop(columns='_order').reset_index(drop=True))
    rows = len(df)
    if shares:
        col = {'name': (0.0, 'left'), 'share': (0.355, 'right'), 'target': (0.445, 'right'), 'status': (0.515, 'center'),
               'value': (0.705, 'right'), 'd1': (0.85, 'right'), 'total': (1.0, 'right')}
    else:
        col = {'name': (0.0, 'left'), 'value': (0.50, 'right'), 'd1': (0.76, 'right'), 'total': (1.0, 'right')}
    heads = {'share': 'Share', 'target': 'Target', 'name': 'Name', 'value': 'Value' if amounts else 'Of all', 'status': 'Status',
             'd1': 'P&L 1D', 'total': 'Total P&L'}
    fig, ax, header_y = style.table(rows + 1.1, title, [(*col[key], heads[key]) for key in col], subtitle, sources=ds.for_picture(sources))
    renderer = fig.canvas.get_renderer()

    def money_cells(y, euro, pct, weight='bold'):
        # € value on top, % below in small print (1D and total)
        for key, value, percent in (('d1', euro[0], pct[0]), ('total', euro[1], pct[1])):
            if pd.isna(value):   # no 1d P&L for this row
                ax.text(col[key][0], y, '–', fontsize=S.body, color=GREY, ha='right', va='center')
                continue
            if not amounts:   # the percentage alone, in the size of the amount
                sign = '+' if percent > 0 else '−' if percent < 0 else ''
                ax.text(col[key][0], y, f"{sign}{abs(percent):.2f} %", fontsize=S.body, color=pct_color(percent),
                        fontweight=weight, ha='right', va='center')
                continue
            ax.text(col[key][0], y - 0.17, euro_signed(value), fontsize=S.body, color=pct_color(value),
                    fontweight=weight, ha='right', va='center')
            sign = '+' if percent > 0 else '−' if percent < 0 else ''
            ax.text(col[key][0], y + 0.2, f"{sign}{abs(percent):.2f} %", fontsize=S.small, color=pct_color(percent),
                    ha='right', va='center')

    for i, row in df.iterrows():
        y = header_y + 0.5 + i
        if i:
            style.rule(ax, y - 0.5)
        d1 = row['1d P&L [€]']
        name_text = ax.text(col['name'][0], y - 0.17, str(row['Name']), fontsize=S.name, color=DARK, fontweight='bold',
                            ha='left', va='center')
        ax.text(col['name'][0], y + 0.2, TYPE_LABELS.get(row['Type'], 'Stock'), fontsize=S.small,
                color=GREY, ha='left', va='center')
        value_text = ax.text(col['value'][0], y, value_cell(row['Value [€]']), fontsize=S.body, color=DARK,
                             ha='right', va='center')
        right = value_text
        if shares:   # share of your stocks, target weight and status, '–' if none (orange: below the target)
            weight, target = row.get('Weight [%]', float('nan')), row.get('Target [%]', float('nan'))
            weight = 0.0 if pd.isna(weight) and pd.notna(target) and row['Value [€]'] == 0 else weight
            status = target_status(weight, target)
            colour = c.caution if status == 'BELOW' else DARK if status else GREY
            right = ax.text(col['share'][0], y, '–' if pd.isna(weight) else f'{weight:.1f} %', fontsize=S.body, color=colour,
                            ha='right', va='center')
            ax.text(col['target'][0], y, '–' if pd.isna(target) else f'{target:g} %', fontsize=S.body, color=colour,
                    ha='right', va='center')
            # no green or red: a share above or below the target is no order to trade (style guide)
            ax.text(col['status'][0], y, status or '–', fontsize=S.small, color=GREY if status == 'ON TARGET' else colour,
                    fontweight='bold' if status else 'normal', ha='center', va='center')
        # Long names must not run into the next column: shorten with "…" until they fit
        gap = right.get_window_extent(renderer).x0 - 24
        style.fit(name_text, gap)

        money_cells(y, (d1, row['Total P&L [€]']), (row['1d P&L [%]'], row['Total P&L [%]']))

    # total row: sum of all positions, percentages relative to yesterday's value / cost
    y = header_y + rows + 0.55
    ax.plot([0, 1], [y - 0.55, y - 0.55], color=c.muted, linewidth=style.LINE.rule)
    value = df['Value [€]'].sum()
    d1, d1_percent, days, positions = day_total(df)
    total = df['Total P&L [€]'].sum()
    cost = value - total
    part = 0 < days < positions   # the 1D total counts only some positions: said below the word
    ax.text(col['name'][0], y - 0.17 * part, 'Total', fontsize=S.name, color=DARK, fontweight='bold', ha='left', va='center')
    if part:
        ax.text(col['name'][0], y + 0.2, f'1D: {days} of {positions}', fontsize=S.small, color=GREY, ha='left', va='center')
    ax.text(col['value'][0], y, value_cell(value), fontsize=S.body, color=DARK, fontweight='bold', ha='right', va='center')
    money_cells(y, (d1, total), (d1_percent, total / cost * 100 if cost else 0.0))

    style.save(fig, output_path)


def trading_statement_text(st):
    """The trading result (classes.trading_statement) as a short P&L statement in Telegram HTML below the chart
    (at most 1024 characters): the heading, then the details folded (the user, 22/12/2026: the three main figures
    are in the picture) - realised, unrealised, dividends, total as lines "label: amount". Telegram allows no
    monospace block inside a folded block, so the amounts are not in a column. Notes that need your attention
    (unknown fees, a missing price) stay visible below it."""
    def money(value):
        if abs(value) < 0.005:
            return '±0.00'
        return ('+' if value > 0 else '−') + f"{abs(value):,.2f}"

    def pct(value, capital):
        return f"{value / capital * 100:+.1f}%".replace('-', '−') if capital > 0.005 else '–'

    def count(number, word):
        return f"{number} {word}{'' if number == 1 else 's'}"

    def line(label, value):
        return f"{label}: {value}"

    lines = ['<b>Realised (sales)</b>']   # the period is in the title of the chart
    if st['gain_count'] + st['loss_count']:
        lines += [line(f"Gains · {count(st['gain_count'], 'sale')}", money(st['gains'])),
                  line(f"Losses · {count(st['loss_count'], 'sale')}", money(st['losses'])),
                  line('Fees (buy + sale)', money(-st['sold_fees'])),
                  line('Net result', money(st['sold_net'])),
                  line('Capital was tied up', f"{st['sold_capital']:,.0f}"),
                  line('Return', pct(st['sold_net'], st['sold_capital']))]
    else:
        lines.append('No sales in these weeks')
    lines += ['', '<b>Unrealised (if sold today)</b>']
    if st['open_gain_count'] + st['open_loss_count']:
        lines += [line(f"In profit · {count(st['open_gain_count'], 'asset')}", money(st['open_gains'])),
                  line(f"In loss · {count(st['open_loss_count'], 'asset')}", money(st['open_losses'])),
                  line('Fees (buy)', money(-st['open_fees'])),
                  line('Net result', money(st['open_net'])),
                  line('Capital tied up', f"{st['open_capital']:,.0f}"),
                  line('Return', pct(st['open_net'], st['open_capital']))]
    else:
        lines.append('No open positions')
    net = st['sold_net'] + st['open_net']
    if st.get('dividend_count'):   # estimated from Yahoo: dividend per share x your shares on the ex-date
        lines += ['', '<b>Dividends (before tax)</b>', line(count(st['dividend_count'], 'payment'), money(st['dividends'])),
                  'Estimated from Yahoo: dividend per share × your shares on the ex-date']
        net += st['dividends']
    lines += ['', '<b>Total</b>', line('Fees', money(-(st['sold_fees'] + st['open_fees']))), line('Net result', money(net)),
              line('Return', pct(net, st['sold_capital'] + st['open_capital']))]
    notes = []
    if st['fees_unknown']:
        notes.append(f"Fees partly unknown ({st['fees_unknown']}× without price in transactions.csv)")
    if st['missing']:
        notes.append(f"Unrealised without (no price): {html.escape(', '.join(st['missing']))}")
    return '\n'.join(['<b>Trading result in €</b>',
                      '<blockquote expandable><b>Details</b>\n' + '\n'.join(lines) + '</blockquote>'] + notes)


def create_pnl_chart(weekly, output_path, title='', sources=()):
    """Trading result as a picture: on top three figures (realised in these weeks, unrealised if sold today,
    their sum), below them one bar per week for the realised result (sales and dividends, from transactions.csv)
    and, apart from the weeks, the column "Now" in light colour with a dashed outline for the open positions
    (the user, 22/12/2026: the figures at a glance and the unrealised part as its own column - it is the result
    since the buys, not of the current week).
    weekly: DataFrame with index = week start (Monday) and columns realized, unrealized;
    weekly.attrs['sales'] = {week: [profit, ...]} splits each bar into one part per sale and
    weekly.attrs['open'] = [change, ...] the column "Now" into one part per open asset
    (same colour, white line between the parts, no names): gains upwards, losses downwards."""
    c = style.colours()
    GREEN, RED, GREY, DARK = c.up, c.down, c.muted, c.ink
    realized = weekly['realized'].to_numpy(float)
    open_change = float(weekly['unrealized'].to_numpy(float)[-1])
    open_parts = weekly.attrs.get('open') or ([open_change] if abs(open_change) > 0.005 else [])
    sales_by_week = weekly.attrs.get('sales', {})

    def color(value):
        return GREEN if value > 0.005 else RED if value < -0.005 else GREY

    def whole(value, about=False):
        sign = '+' if value >= 0.5 else '−' if value <= -0.5 else '±'
        return ('≈ ' if about else '') + f"{sign}{abs(value):,.0f} €"

    fig, ax = plt.subplots(figsize=(style.WIDTH, 4.5))
    fig.patch.set_facecolor(c.canvas)
    ax.set_facecolor(c.canvas)
    # the three figures; "≈": the open positions are valued at the last price and not sold yet
    figures = (('Realised', realized.sum(), False), ('Unrealised · if sold today', open_change, True),
               ('Total', realized.sum() + open_change, bool(open_parts)))
    for x, (label, value, about) in zip((0.03, 0.36, 0.69), figures):
        fig.text(x, 0.87, label, fontsize=style.SIZE.body, color=GREY, va='center')
        fig.text(x, 0.805, whole(value, about), fontsize=style.SIZE.figure, fontweight='bold', color=color(value), va='center')
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.75, 0.75], color=c.rule, linewidth=style.LINE.rule))

    for i, week in enumerate(weekly.index):
        parts = sales_by_week.get(week) or ([realized[i]] if abs(realized[i]) > 0.005 else [])
        # one part per sale: gains stacked upwards from 0, losses downwards, a white line between them
        heights = {True: 0.0, False: 0.0}
        for value in parts:
            up = value >= 0
            ax.bar(i, value, bottom=heights[up], width=0.7, color=color(value), alpha=style.ALPHA.strong, zorder=3,
                   edgecolor=c.canvas, linewidth=style.LINE.rule)
            heights[up] += value
    # column "Now", one step apart from the weeks: one light part per open asset, gains up and losses down
    now = len(weekly) + 0.6
    ends = {True: 0.0, False: 0.0}
    for value in open_parts:
        up = value >= 0
        ax.bar(now, value, bottom=ends[up], width=0.7, color=color(value), alpha=style.ALPHA.open, zorder=3,
               edgecolor=c.canvas, linewidth=style.LINE.rule)
        ends[up] += value
    for end in ends.values():   # dashed outline: not realised yet
        if abs(end) > 0.005:
            ax.bar(now, end, width=0.7, fill=False, zorder=4, edgecolor=color(end), linewidth=style.LINE.rule,
                   linestyle='--', alpha=style.ALPHA.further)
    if open_parts:
        ax.axvline(len(weekly) - 0.2, color=c.rule, linewidth=style.LINE.rule, zorder=1)
    ax.axhline(0, color=GREY, linewidth=style.LINE.rule, zorder=4)
    low, high = min(ends[False], 0.0), max(ends[True], 0.0)
    for i, week in enumerate(weekly.index):   # stacked gains and losses can reach further than the sum
        parts = sales_by_week.get(week) or [realized[i]]
        low = min(low, sum(value for value in parts if value < 0))
        high = max(high, sum(value for value in parts if value > 0))
    pad = (high - low) * 0.16 or 1
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlim(-0.6, (now if open_parts else len(weekly) - 1) + 0.6)

    def label(x, value, end):
        ax.text(x, end + (pad * 0.14 if value >= 0 else -pad * 0.14), f"{value:+,.0f}".replace('-', '−'),
                fontsize=style.SIZE.small, color=color(value), ha='center', va='bottom' if value >= 0 else 'top')
    # sum of each week at the end of its gains (or losses); empty weeks without a label
    for i, (week, value) in enumerate(zip(weekly.index, realized)):
        if abs(value) > 0.005:
            parts = sales_by_week.get(week) or [value]
            label(i, value, sum(v for v in parts if v > 0) if value >= 0 else sum(v for v in parts if v < 0))
    if open_parts:
        label(now, open_change, ends[True] if open_change >= 0 else ends[False])
    # a date under every second week, counted back from the current one
    ticks = [i for i in range(len(weekly)) if (len(weekly) - 1 - i) % 2 == 0]
    ax.set_xticks(ticks + ([now] if open_parts else []))
    ax.set_xticklabels([f"{weekly.index[i]:%d/%m}" for i in ticks] + (['Now'] if open_parts else []), fontsize=style.SIZE.body)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: minus(f"{v:,.0f} €")))
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(c.rule)
    ax.tick_params(colors=GREY, labelsize=style.SIZE.body, length=0)
    ax.grid(axis='y', color=c.rule, linewidth=style.LINE.grid, zorder=0)
    ax.set_axisbelow(True)
    handles = [mpatches.Patch(color=GREEN, alpha=style.ALPHA.strong, label='Realised gain'),
               mpatches.Patch(color=RED, alpha=style.ALPHA.strong, label='Realised loss'),
               mpatches.Patch(facecolor=GREY, alpha=style.ALPHA.open, edgecolor=GREY, linestyle='--',
                              label='Unrealised, open positions')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.012, 0.012), ncol=3, fontsize=style.SIZE.small, columnspacing=1.2,
               frameon=False, handlelength=1.2, labelcolor=GREY)
    fig.subplots_adjust(top=0.71, left=0.13, right=0.97, bottom=0.155)
    # room for the head and the sources: everything between them keeps its size and place
    shown, high = ds.for_picture(sources), fig.get_figheight()
    above, below = 0.27, 0.27 * bool(shown)
    total = high + above + below
    fig.set_figheight(total)
    for part in fig.texts:
        part.set_y((part.get_position()[1] * high + below) / total)
    for line in [*fig.lines, *(part for part in fig.artists if isinstance(part, plt.Line2D))]:
        line.set_ydata([(y * high + below) / total for y in line.get_ydata()])
    for axes in fig.axes:
        box = axes.get_position()
        axes.set_position([box.x0, (box.y0 * high + below) / total, box.width, box.height * high / total])
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.012, (0.012 * high + below) / total), transform=fig.transFigure)
    style.banner(fig, style.MARGIN, style.WIDTH - style.MARGIN, total - style.MARGIN, title)
    style.source_line(fig, 1 - style.MARGIN / style.WIDTH, 0.22 / total, shown)
    style.join_foot(fig, *fig.legends)
    style.save(fig, output_path)


def create_strategy_image(rows, output_path, title='', subtitle='', sources=()):
    """The own targets beside the shares of today (/strategy). rows: (name, target % or None, share now % or None, shares missing to the target in words or None),
    in the order to show. The last column is there when one of them is known. No green or red: a share above or below the target is no order to trade."""
    c, S = style.colours(), style.SIZE
    counted = any(row[3] is not None for row in rows)
    LEFT, RIGHT, TARGET, NOW, DIFF = (0.33, 0.53, 0.64, 0.75, 0.86) if counted else (0.36, 0.66, 0.77, 0.88, 1.0)
    fig, ax, top = style.table(len(rows), title, [(0, 'left', 'Name'), (TARGET, 'right', 'Target'),
                                                  (NOW, 'right', 'Now'), (DIFF, 'right', 'Diff')] + [(1.0, 'right', 'Missing')] * counted, subtitle,
                              sources=ds.for_picture(sources), key=True)
    style.share_key(ax, LEFT, top - 0.29)
    style.join_foot(fig, ax.text(0, style.key_place(top, len(rows)), 'Diff: + more than your target, − less' + ' · Missing: shares up to your target' * counted, fontsize=S.small, color=c.muted, va='center'))
    limit = ax.transData.transform((LEFT - 0.02, 0))[0]
    most = max([value for row in rows for value in row[1:3] if value] + [1])
    for i, (name, target, now, missing) in enumerate(rows):
        y = top + 0.5 + i
        if i:
            style.rule(ax, y - 0.5)
        style.fit(ax.text(0, y, name, fontsize=S.name, fontweight='bold', color=c.ink, va='center'), limit)
        style.share_bar(ax, LEFT, RIGHT, y, now, target, most)
        diff = None if None in (target, now) else 0.0 if single_reached(now, target) else round(now, 1) - round(target, 1)
        for x, text in ((TARGET, '–' if target is None else f'{target:.1f} %'), (NOW, '–' if now is None else f'{now:.1f} %'),
                        (DIFF, '–' if diff is None else '0.0' if abs(diff) < 0.05 else f'{diff:+.1f}'.replace('-', '−')), *([(1.0, missing or '–')] * counted)):
            ax.text(x, y, text, fontsize=S.body, color=c.muted if text == '–' else c.ink, ha='right', va='center')
    style.save(fig, output_path)


def create_targets_image(rows, output_path, title, subtitle, head, note, sources=()):
    """A split of new money over the own targets as a table (/strategy). rows: (name, small words below it or '', target %, share %, € or None,
    shares in words). head: the column of the share; note: the line of the key. No green or red: no amount here is an order to trade."""
    c, S = style.colours(), style.SIZE
    TARGET, SHARE, EURO, PIECES = 0.43, 0.54, 0.74, 1.0
    fig, ax, top = style.table(len(rows), title, [(0, 'left', 'Name'), (TARGET, 'right', 'Target'), (SHARE, 'right', head), (EURO, 'right', 'Amount'),
                                                  (PIECES, 'right', 'Shares')], subtitle, sources=ds.for_picture(sources), key=True)
    style.join_foot(fig, ax.text(0, style.key_place(top, len(rows)), note, fontsize=S.small, color=c.muted, va='center'))
    limit = ax.transData.transform((TARGET - 0.09, 0))[0]
    for i, (name, below, target, share, euro, pieces) in enumerate(rows):
        y = top + 0.5 + i
        if i:
            style.rule(ax, y - 0.5)
        style.fit(ax.text(0, y - 0.17 * bool(below), name, fontsize=S.name, fontweight='bold', color=c.ink, va='center'), limit)
        if below:
            style.fit(ax.text(0, y + 0.2, below, fontsize=S.small, color=c.muted, va='center'), limit)
        for x, text in ((TARGET, f'{target:g} %'), (SHARE, f'{share:.1f} %'), (EURO, '–' if not euro else ('+' * (euro > 0) + format_euro(euro)).replace('-', '−')), (PIECES, pieces)):
            ax.text(x, y, text, fontsize=S.body, color=c.muted if text == '–' else c.ink, ha='right', va='center')
    style.save(fig, output_path)


def create_transactions_image(rows, output_path, title='', subtitle=''):
    """Transactions (/transactions, /history) as a table in the style of the daily screening.
    rows: dicts with date (datetime), name, type ('crypto'/'stock'), action ('buy'/'sell'), amount (€), qty,
    optional price (per unit from the statement; without it amount / qty, fee included), fee (€, included in
    the amount) and wallet: wallet and fee shown small below the name."""
    c, S = style.colours(), style.SIZE
    GREEN, RED, GREY, DARK = c.up, c.down, c.muted, c.ink
    rows = sorted(rows, key=lambda row: row['date'], reverse=True)   # newest first
    count = len(rows)
    col = {'rank': (0.0, 'left'), 'date': (0.045, 'left'), 'name': (0.19, 'left'), 'action': (0.52, 'center'),
           'qty': (0.70, 'right'), 'amount': (0.855, 'right'), 'unit': (1.0, 'right')}
    heads = {'rank': '#', 'date': 'Date', 'name': 'Name', 'action': 'Action', 'qty': 'Quantity', 'amount': 'Amount', 'unit': 'Price/unit'}
    fig, ax, header_y = style.table(count, title, [(*col[key], heads[key]) for key in col], subtitle)
    renderer = fig.canvas.get_renderer()
    for i, row in enumerate(rows):
        y = header_y + 0.5 + i
        if i:
            style.rule(ax, y - 0.5)
        ax.text(col['rank'][0], y, str(i + 1), fontsize=S.small, color=GREY, ha='left', va='center')
        ax.text(col['date'][0], y, row['date'].strftime('%d/%m/%Y'), fontsize=S.small, color=GREY, ha='left', va='center')
        details = ' · '.join(part for part in (row.get('wallet') or '',
                                               f"fee {format_euro(row['fee'])}" if row.get('fee') else '') if part)
        name_text = ax.text(col['name'][0], y - (0.17 if details else 0), str(row['name']), fontsize=S.name, color=DARK,
                            fontweight='bold', ha='left', va='center')
        if details:   # wallet and fee small below the name
            ax.text(col['name'][0], y + 0.2, details, fontsize=S.small, color=GREY, ha='left', va='center')
        buy = row['action'] == 'buy'
        badge = ax.text(col['action'][0], y, 'BUY' if buy else 'SELL', fontsize=S.small, color=GREEN if buy else RED, fontweight='bold',
                        ha='center', va='center')
        # Long names must not run into the action badge: shorten with "…" until they fit
        gap = badge.get_window_extent(renderer).x0 - 10
        style.fit(name_text, gap)
        qty = f"{row['qty']:.8f}".rstrip('0').rstrip('.') if row['type'] == 'crypto' else f"{row['qty']:g}"
        ax.text(col['qty'][0], y, qty, fontsize=S.body, color=DARK, ha='right', va='center')
        ax.text(col['amount'][0], y, format_euro(row['amount']), fontsize=S.body, color=DARK, fontweight='bold',
                ha='right', va='center')
        unit_price = row.get('price') or (row['amount'] / row['qty'] if row['qty'] else 0.0)
        ax.text(col['unit'][0], y, format_euro(unit_price), fontsize=S.small, color=GREY, ha='right', va='center')

    style.save(fig, output_path)


def create_journal_image(entries, output_path, title, sources=()):
    """The Alarm Journal as a table. entries: cl.journal_entry, in the order of the table. Without a time the day stands in the middle."""
    c, S = style.colours(), style.SIZE
    at = {'trigger': 0.37, 'price': 0.84}
    fig, ax, top = style.table(len(entries), title, [(0, 'left', 'Name'), (at['trigger'], 'left', 'Trigger'), (at['price'], 'right', 'Price at alarm'),
                                                     (1, 'right', 'Sent')], sources=ds.for_picture(sources))
    edge = ax.transData.transform((at['trigger'], 0))[0] - 14

    def cell(x, y, text, size=S.body, color=c.ink, align='left', weight='normal'):
        return ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha=align, va='center', parse_math=False)

    for i, (name, alarm, trigger, price, day, time) in enumerate(entries):
        y = top + i + 0.5
        if i:
            style.rule(ax, y - 0.5)
        style.fit(cell(0, y - 0.17, name, S.name, weight='bold'), edge)
        style.fit(cell(0, y + 0.2, alarm, S.small, c.muted), edge)
        words = re.sub(r'(?<!\S)-(?=\d)', '\u2212', trigger)   # a minus, not the hyphen of "12-day"
        words = words.replace(' %', '\u00a0%').replace('< ', '<\u00a0').replace('> ', '>\u00a0')   # a limit stays on one line
        cell(at['trigger'], y, '\n'.join(textwrap.wrap(words, 30, max_lines=2, placeholder=' …')))
        cell(at['price'], y, price, align='right')
        cell(1, y - 0.17 * bool(time), day, align='right')
        if time:
            cell(1, y + 0.2, time, S.small, c.muted, 'right')
    style.save(fig, output_path)


LOG_FILE = 'logfile.txt'
LOG_OLD_FILE = 'logfile.old.txt'
LOG_MAX_BYTES = 1_000_000   # larger: renamed to logfile.old.txt, a new log starts

def log_print(message, level='INFO', console=True):
    """One clear line per event for error analysis and monitoring: date, time, level, message.
    2026-11-15 16:38:37  WARNING   CoinGecko near: too many requests, retry 1 in 60 s
    level (Python's names): CRITICAL (CaSa or a part of it does not work until you act), ERROR (one task failed,
    the rest runs), WARNING (a problem CaSa gets over by itself; 'WARN' is accepted), NETWORK (CaSa's own: a server
    could not be reached, CaSa tries again; see level_of), INFO (status); DEBUG is not used. HTML tags are removed;
    further lines are indented under the message."""
    level = 'WARNING' if level == 'WARN' else level
    text = mask_secrets(_strip_telegram_html(message))
    lines = text.splitlines() or ['']
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    entry = f"{stamp}  {level:<8}  {lines[0]}\n" + ''.join(f"{'':31}{line}\n" for line in lines[1:])
    if console:
        print(entry, end='')
    try:
        if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > LOG_MAX_BYTES:
            os.replace(LOG_FILE, LOG_OLD_FILE)
        with open(LOG_FILE, 'a', encoding='utf-8') as file:
            file.write(entry)
    except OSError:
        pass   # the log must never stop the program


price_log.report = log_print


def clear_log():
    """🗑 Clear log file below /status (after a question): logfile.old.txt is removed and logfile.txt emptied; the new
    log starts with one line that says so, so /status counts errors from now on. OSError if a file cannot be changed."""
    if os.path.exists(LOG_OLD_FILE):
        os.remove(LOG_OLD_FILE)
    with open(LOG_FILE, 'w', encoding='utf-8'):
        pass
    log_print('Log file cleared with the button below /status.')


REVIEW_SECONDS = 4   # per asset of the Strategy Guide, measured on a Raspberry Pi 5 (25/12/2026)


def review_time(assets):
    """'about 4 minutes': how long the Strategy Guide (File, Beta) needs for this number of assets."""
    minutes = max(1, math.ceil(assets * REVIEW_SECONDS / 60))
    return f"about {minutes} minute{'' if minutes == 1 else 's'}"


# How long an update takes. Seen on a Raspberry Pi 5 (25/12/2026): under a minute, also once with eleven raised packages; the longer
# time leaves room for a slow connection or an older Pi.
UPDATE_SHORT, UPDATE_PACKAGES = 'about 1 minute', '1–3 minutes'


def packages_to_install(version, fetch=False):
    """Names of the packages an update to this tag has to install: requirements.txt of the tag against what is installed. None when
    it cannot be told (no Git copy, tag not loaded, no answer). fetch: load the tags first, as the update itself does."""
    if not re.fullmatch(r'(v\d+\.\d+\.\d+|beta-\d+\.\d+\.\d+b\d+)', str(version)) or not os.path.isdir(os.path.join(PROGRAM_DIR, '.git')):
        return None
    try:
        if fetch:
            subprocess.run(['git', 'fetch', '-q', '--tags', '--force', 'origin'], cwd=PROGRAM_DIR, capture_output=True, timeout=30)
        shown = subprocess.run(['git', 'show', f'{version}:requirements.txt'], cwd=PROGRAM_DIR, capture_output=True, text=True,
                               encoding='utf-8', timeout=10)
        if shown.returncode != 0:
            return None
        from packaging.requirements import Requirement   # comes with matplotlib
        names = []
        for line in shown.stdout.splitlines():
            line = line.split('#')[0].strip()
            if not line or line.startswith('-'):
                continue
            needed = Requirement(line)
            if needed.marker is not None and not needed.marker.evaluate():
                continue
            try:
                if needed.specifier.contains(importlib.metadata.version(needed.name), prereleases=True):
                    continue
            except importlib.metadata.PackageNotFoundError:
                pass
            names.append(needed.name)
        return names
    except (OSError, subprocess.SubprocessError, ImportError, ValueError) as error:   # only the time in a text depends on it
        log_print(f"Packages of {version} not compared: {error}", 'WARN')
        return None


def update_time(version, fetch=False):
    """The time in every text about an update: short when no Python package changes, else with their number."""
    names = packages_to_install(version, fetch)
    if names is None:
        return UPDATE_PACKAGES
    return f"{UPDATE_PACKAGES} ({len(names)} new Python package{'s' if len(names) > 1 else ''})" if names else UPDATE_SHORT


TELEGRAM_TOKEN = re.compile(r'\d{6,}:[\w-]{30,}')   # a bot token, e.g. in the URL of a failed request
CLAUDE_KEY = re.compile(r'sk-ant-[\w-]{8,}')       # a key of the Claude API
COINGECKO_KEY = re.compile(r'CG-[\w-]{16,}')       # a key of CoinGecko
telegram_token = ''   # from config.ini [telegram] token, set by the main program and the bot (mask_secrets)


def mask_secrets(text):
    """The keys of config.ini (Telegram, CoinGecko, Claude) and anything that looks like a bot token, a Claude
    key or a CoinGecko key replaced by <key> / <token>: the log and the console can be shared (e.g. "Show log
    file" in Telegram), and no message to Telegram carries a key (an error text can quote a line of
    config.ini)."""
    text = str(text)
    for secret in (telegram_token, coingecko_api_key, anthropic_api_key):
        if secret and len(secret) >= 8:
            text = text.replace(secret, '<key>')
    return COINGECKO_KEY.sub('<key>', CLAUDE_KEY.sub('<key>', TELEGRAM_TOKEN.sub('<token>', text)))


# ── Report a problem (/report): the last lines of the log as a file for a bug report on GitHub ──
REPORT_LOG_LINES = 150
_NUMBER = r"\d[\d.,']*"
# What is replaced by ***: a number with a currency sign or code, a percentage, a number before a word for a
# quantity, and every number with a decimal point or a thousands separator (prices, amounts, also version numbers
# and network addresses). Whole numbers stay (HTTP 404, line 120, 5 assets). A filter, not a guarantee: the
# message that comes with the file asks the user to read it before uploading.
AMOUNT = re.compile(rf"[€$£¥]\s?{_NUMBER}|{_NUMBER}\s?(?:[€$£¥%]|(?:EUR|USD|GBP|CHF|JPY|pp|pcs|shares?|units?)\b)"
                    rf"|(?<![\w.:-])[-+]?\d+(?:[.,']\d+)+(?![\w:-])")
LOG_STAMP = re.compile(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d  ')


def hide_amounts(text):
    """Amounts, prices, percentages and quantities of a text replaced by *** (see AMOUNT)."""
    return AMOUNT.sub('***', str(text))


def report_log(lines=REPORT_LOG_LINES):
    """The last lines of logfile.txt for a bug report: keys and tokens replaced (mask_secrets), amounts replaced
    (hide_amounts), date and time of each line kept. '' without a log file."""
    try:
        with open(LOG_FILE, encoding='utf-8', errors='replace') as file:
            last = file.read().splitlines()[-lines:]
    except OSError:
        return ''
    cleaned = []
    for line in last:
        stamp = LOG_STAMP.match(line)
        head, body = (line[:stamp.end()], line[stamp.end():]) if stamp else ('', line)
        cleaned.append(head + hide_amounts(mask_secrets(body)))
    return '\n'.join(cleaned)


class ConsoleFormat(logging.Formatter):
    """Console lines of Python logging like those of logfile.txt: date, time, level (INFO, WARNING, ERROR, CRITICAL)
    and, for a library (yfinance, telegram, httpx ...), its name before the text."""
    def format(self, record):
        source = '' if record.name == 'root' else f"{record.name}: "
        text = f"{self.formatTime(record, '%Y-%m-%d %H:%M:%S')}  {record.levelname:<8}  {source}{record.getMessage()}"
        return mask_secrets(text + ('\n' + self.formatException(record.exc_info) if record.exc_info else ''))


class _LibraryErrors(logging.Handler):
    """Errors that a library only writes to the console (e.g. yfinance: HTTP Error 404) also to logfile.txt (ERROR
    or CRITICAL as the library says), with the library's name; a bot token is replaced. CaSa's own messages (root logger) come with log_print."""
    def emit(self, record):
        if record.name == 'root':
            return
        try:
            text = f"{record.name}: {record.getMessage()}"
            if record.exc_info:
                text += '\n' + ''.join(traceback.format_exception(*record.exc_info)).rstrip()
            level = 'CRITICAL' if record.levelno >= logging.CRITICAL else 'ERROR'
            if level == 'ERROR' and (is_network_error(text) or is_network_error(record.exc_info and record.exc_info[1])):
                level = 'NETWORK'
            log_print(text, level, console=False)   # the console has it already; log_print masks the keys
        except Exception:
            pass   # the log must never stop the program


def log_library_errors():
    """From now on errors of libraries (ERROR and above) also go to logfile.txt; once per process (main program
    and bot)."""
    root = logging.getLogger()
    if not any(isinstance(handler, _LibraryErrors) for handler in root.handlers):
        root.addHandler(_LibraryErrors(level=logging.ERROR))


def _strip_telegram_html(message):
    # Only the Telegram tags (<b>, <i>, <pre>, <a href=...> ...), not e.g. "<module>" in a traceback
    text = re.sub(r'</?(?:b|i|u|s|pre|code|a|blockquote)(?:\s[^>]*)?>', '', str(message))
    return html.unescape(text).strip()


def log_message(kind, message):
    """A Telegram message that could not be queued (no bot): one line with its first visible line. Sent and not
    sent messages are logged by the bot (telegram_bot._send_item)."""
    first = _strip_telegram_html(message).split('\n', 1)[0]
    log_print(f"Telegram {kind} discarded, no queue: {first[:100]}", 'WARN')


CLAUDE_NO_KEY = ('No Claude API key: /ai_api_guide and /ai_api_plan need an api_key in config.ini '
                 '[anthropic] (console.anthropic.com, costs money per request). /ai_prompt works without a key.')


# Anthropic list prices in USD per million tokens (input, output) and per web search; billed in USD.
# Models not listed here: tokens are shown, the cost as "not known".
CLAUDE_PRICES = {'claude-opus-5-5': (4.0, 20.0), 'claude-sonnet-5-5': (2.0, 10.0),
                 'claude-haiku-5-5': (0.10, 0.50), 'claude-fable-5-2': (8.0, 40.0)}
CLAUDE_HAIKU_LONG = (0.50, 2.50)   # Haiku 5.5 with more than 100,000 input tokens in one request
CLAUDE_WEB_SEARCH_PRICE = 0.01    # USD per search ($10 per 1,000)


def claude_cost(model, tokens_in, tokens_out):
    """List price of one request in USD, None for an unknown model."""
    prices = CLAUDE_PRICES.get(model)
    if prices is None:
        return None
    if model == 'claude-haiku-5-5' and tokens_in > 100_000:
        prices = CLAUDE_HAIKU_LONG
    return (tokens_in * prices[0] + tokens_out * prices[1]) / 1_000_000


def claude_usage_text(usage):
    """One line for Telegram, e.g. '12,345 tokens in · 678 out · 3 web searches · 41 s · claude-sonnet-5-5' (tokens, no
    cost: the user's wish of 13/12/2026; the cost stays in the log and in usage['cost'] for the local test scripts)."""
    parts = [f"{usage['tokens_in']:,} tokens in", f"{usage['tokens_out']:,} out"]
    if usage['searches']:
        parts.append(f"{usage['searches']} web search{'es' if usage['searches'] != 1 else ''}")
    else:   # visible when Claude answered without looking at the news
        parts.append('no web search')
    parts += [f"{usage['seconds']:.0f} s", ', '.join(usage['models'])]
    return ' · '.join(parts)


def named_sources(text, results):
    """The pages of the web search whose publisher the answer names (the Guide writes its sources as a name in
    brackets, without a link): (url, title) of every result whose site name stands in the text as a word, e.g.
    'reuters' of reuters.com or 'snowflake' of investors.snowflake.com. In the order of the search, each page
    once."""
    lower, chosen = (text or '').lower(), []
    for url, title in results:
        parts = urllib.parse.urlparse(url).netloc.lower().removeprefix('www.').split('.')
        if len(parts) < 2:
            continue
        label = parts[-3] if len(parts) > 2 and parts[-2] in ('co', 'com', 'org', 'net') else parts[-2]
        if len(label) >= 3 and re.search(rf'(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])', lower) \
                and (url, title) not in chosen:
            chosen.append((url, title))
    return chosen


def claude_notes(usage):
    """Lines below a Claude answer (Telegram HTML), only when there is something to say: the answer was cut off,
    web searches failed (Claude may have answered without the news), the pages Claude cited (by site, at most 6) -
    without citations the pages of the search whose publisher the answer names (usage['sources_named'])."""
    lines = []
    if usage.get('cut_off'):
        lines.append('Note: the answer was cut off at its length limit; its end is missing.')
    failed = usage.get('search_errors') or []
    if failed:
        lines.append(f"Note: {len(failed)} web search{'es' if len(failed) != 1 else ''} failed "
                     f"({', '.join(sorted(set(failed)))}); news may be missing.")
    links, sites = [], []
    for url, _title in usage.get('sources') or []:
        site = urllib.parse.urlparse(url).netloc.lower().removeprefix('www.')
        if site and site not in sites and len(sites) < 6:
            sites.append(site)
            links.append(f'<a href="{html.escape(url, quote=True)}">{html.escape(site)}</a>')
    if links:
        lines.append(('Sources named in the answer: ' if usage.get('sources_named') else 'Sources: ') + ', '.join(links))
    return ''.join(f"{line}\n" for line in lines)


def ai_buttons(asset_type, symbol, alert=None):
    """Buttons below alarms, infos and /analyse: 🤖 Guide (File) (as /ai_prompt); with a Claude API key also
    🤖 Guide (API) (as /ai_api_guide: decision and, when sensible, a plan to save)."""
    # alert: the number of a plan alert (its time, plan_meta.json) - the Guide then knows which alert it was
    # opened from, also weeks later; left out when the button data would pass Telegram's 64 bytes
    asset = f"{asset_type}|{symbol.lower()}"
    if alert and len(f"aidbtn|{asset}|{int(alert)}".encode()) <= 64:
        asset += f"|{int(alert)}"
    row = [('🤖 Guide (File)', f"aibtn|{asset}")]
    if claude_available():
        row.append(('🤖 Guide (API)', f"aidbtn|{asset}"))
    return [row]


def chart_buttons(asset_type, symbol):
    """Buttons below /analyse: the chart of the 250 days the zones come from (main.year_chart) and the last 100 hours
    as candles (main.hour_chart)."""
    asset = f"{asset_type}|{symbol.lower()}"
    return [[('Yearly chart', f"year|{asset}"), ('Hourly chart', f"hour|{asset}")]]


def claude_available():
    """True when a Claude API key is set in config.ini [anthropic] api_key."""
    return bool(anthropic_api_key)


def claude_check():
    """Free test for /status: asks the API for the model in config.ini (no tokens, no cost). Returns None when
    key and model are accepted; PermissionError (key refused), LookupError (model unknown), ConnectionError (no answer right
    now) or RuntimeError (everything else) otherwise."""
    if not anthropic_api_key:
        raise RuntimeError("no api_key in config.ini [anthropic]")
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("Python package 'anthropic' missing")
    try:
        anthropic.Anthropic(api_key=anthropic_api_key, timeout=20, max_retries=1).models.retrieve(anthropic_model)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
        raise PermissionError(f"key not accepted ({error.status_code})") from None
    except anthropic.NotFoundError:
        raise LookupError(f"model {anthropic_model} is unknown") from None
    except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as error:
        raise ConnectionError(type(error).__name__) from None
    except anthropic.APIError as error:
        raise RuntimeError(type(error).__name__) from None


def claude(prompt, system=None, max_tokens=16000, effort='medium', web_search=False, with_usage=False, max_searches=5):
    """Sends a prompt to the Claude API and returns the answer as text.
    Only works with a key in config.ini [anthropic] api_key, otherwise RuntimeError.
    effort: low, medium, high (more effort = better answer, but slower and more expensive).
    web_search=True: Claude may search the web (at most max_searches searches, each search costs extra).
    with_usage=True: returns (text, usage) with tokens, web searches, list price in USD, seconds and model(s).
    Refusal fallbacks are on (not for Haiku): if the model refuses, the API retries once with a fallback model.
    Errors: PermissionError (key wrong or not allowed), RuntimeError (everything else)."""
    if not anthropic_api_key:
        raise RuntimeError("Claude API not configured: no api_key in config.ini [anthropic]")
    try:
        import anthropic   # only needed when the API is used
    except ImportError:
        raise RuntimeError("Python package 'anthropic' missing: python -m pip install anthropic")

    messages = [{"role": "user", "content": prompt}]
    request = dict(model=anthropic_model, max_tokens=max_tokens, messages=messages,
                   output_config={"effort": effort})
    if 'haiku' not in anthropic_model:   # Haiku has no server-side fallback (400)
        request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if web_search:   # Haiku: older search tool without dynamic filtering
        version = 'web_search_20250305' if 'haiku' in anthropic_model else 'web_search_20260209'
        request['tools'] = [{"type": version, "name": "web_search", "max_uses": max_searches}]
    if system:
        request['system'] = system
    start = time.time()
    texts, tokens_in, tokens_out, searches, cost, models = [], 0, 0, 0, 0.0, []
    sources, failed = [], []   # (url, title) cited in the answer; error codes of failed web searches
    results = []               # (url, title) of every page the web searches returned
    try:
        client = anthropic.Anthropic(api_key=anthropic_api_key)   # retries 429/5xx itself
        for _ in range(4):   # a long web search can pause the answer: send it back so that Claude continues
            # streaming: no timeout on long answers; only the finished message is used
            with client.beta.messages.stream(**request) as stream:
                response = stream.get_final_message()
            # Only the answer after the last web search counts: text before a search (or between searches)
            # is Claude's working note, e.g. "r is a string; parse." from the search filter.
            for block in response.content:
                if block.type == 'text':
                    texts.append(block.text)
                    sources += [(cite.url, getattr(cite, 'title', None)) for cite in getattr(block, 'citations', None) or []
                                if getattr(cite, 'url', None)]
                elif 'tool' in block.type:   # server_tool_use, web_search_tool_result ...: start again after it
                    texts, sources = [], []
                    error = getattr(block, 'content', None)
                    if isinstance(error, (list, tuple)):   # the pages of a search that worked
                        results += [(page.url, getattr(page, 'title', None)) for page in error
                                    if getattr(page, 'url', None)]
                    # a search that failed (not the limit of max_searches): Claude may answer without the news
                    if getattr(error, 'type', '') == 'web_search_tool_result_error' and \
                            getattr(error, 'error_code', '') != 'max_uses_exceeded':
                        failed.append(str(error.error_code))
            usage = response.usage
            tokens_in, tokens_out = tokens_in + usage.input_tokens, tokens_out + usage.output_tokens
            found = getattr(getattr(usage, 'server_tool_use', None), 'web_search_requests', 0) or 0
            searches += found
            # the model that answered (with a refusal fallback it can differ from config.ini)
            model = getattr(response, 'model', None) or anthropic_model
            models += [model] if model not in models else []
            part = claude_cost(model, usage.input_tokens, usage.output_tokens)
            cost = None if cost is None or part is None else cost + part + found * CLAUDE_WEB_SEARCH_PRICE
            if response.stop_reason != 'pause_turn':
                break
            messages.append({"role": "assistant", "content": response.content})
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        log_print(f"Claude API: key rejected (HTTP {e.status_code})", 'CRITICAL')
        raise PermissionError("Claude API key rejected, check config.ini [anthropic] api_key") from None
    except anthropic.NotFoundError:
        log_print(f"Claude API: model {anthropic_model} not found", 'CRITICAL')
        raise RuntimeError(f"Claude model '{anthropic_model}' not found, check config.ini [anthropic] model") from None
    except anthropic.RateLimitError:
        log_print("Claude API: too many requests", 'WARN')
        raise RuntimeError("Claude API: too many requests, try again later") from None
    except anthropic.APIStatusError as e:
        log_print(f"Claude API: error HTTP {e.status_code}", 'ERROR')
        raise RuntimeError(f"Claude API error HTTP {e.status_code}") from None
    except anthropic.APIConnectionError:
        log_print("Claude API: no connection", 'NETWORK')
        raise RuntimeError("Claude API: no connection") from None

    if response.stop_reason == 'refusal':
        details = getattr(response, 'stop_details', None)
        category = getattr(details, 'category', None) or 'unknown'
        log_print(f"Claude API: request refused ({category})", 'WARN')
        raise RuntimeError(f"Claude refused the request ({category})")
    log_print(f"Claude API: answer in {time.time() - start:.1f} s, {tokens_in} tokens in, {tokens_out} tokens out"
              + (f", {searches} web searches" if searches else '')
              + (f", about ${cost:.3f}" if cost is not None else '')
              + (" (cut off at max_tokens)" if response.stop_reason == 'max_tokens' else '')
              + (" (still paused after 4 parts)" if response.stop_reason == 'pause_turn' else ''))
    text = ''.join(texts).strip()
    named = not sources   # no citation: the pages of the search whose publisher the answer names
    if named:
        sources = named_sources(text, results)
    if with_usage:
        return text, {'tokens_in': tokens_in, 'tokens_out': tokens_out, 'searches': searches, 'cost': cost,
                      'seconds': time.time() - start, 'models': models,
                      'cut_off': response.stop_reason in ('max_tokens', 'pause_turn'), 'search_errors': failed,
                      'sources': sources, 'sources_named': named and bool(sources)}
    return text


def filter(alarm_neu, state):

    change = {}
    for key, new_info in alarm_neu.items():
        new_value = new_info["value"]
        if key in state.alarm_prev:
            prev_value = state.alarm_prev[key]["value"]
            if abs(prev_value - new_value) > previous_alarm_change:
                change[key] = new_info 
                state.alarm_prev[key] = new_info 
        else:
            state.alarm_prev[key] = new_info
            change[key] = new_info
    return change