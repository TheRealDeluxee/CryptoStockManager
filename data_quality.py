"""Checks of the loaded price data before CaSa computes anything (stage 2 of the data-quality review, 20/12/2026).

Pure functions without network: get_stock and get_crypto call check_prices at their end, so the analysis, the
alarms and the backtests (backtests/common.load_prices uses get_stock) see the same clean data. The report goes with
the data (df.attrs['quality']) to the messages, the AI request and /status.

What it checks, in this order:
- the rows in date order; rows dated more than a day in the future removed;
- one row per day (stocks, daily data: Yahoo sometimes gives the last day twice while the exchange trades; the
  last value counts) and one per hour;
- high and low around the day's body (stocks): a missing high or low is the body for that day only, a high above
  2x the body or a low below half of it is a bad tick (the body is used), a high below the body or a low above it
  is corrected - so support and resistance, ATR and the volume profile keep the wicks of all other days;
- missing volume stays unknown (NaN, Yahoo and CoinGecko gave 0 until 20/12/2026); more than 20 % of the last 20
  values without volume switch the volume signals off (indices and exchange rates without any volume are not
  checked: they never had volume signals);
- the age of the last price: stocks more than 5 working days a warning, more than 10 an error, crypto more than
  2 days an error. An error blocks only today's alarms and the AI request; chart, value and summary stay, with the
  note "last price of ...".

Levels: WARNING (cleaned, the analysis goes on, one short note), ERROR (the scope is blocked). Scopes: 'price'
(the rows), 'wicks' (high and low), 'volume' (the volume signals), 'today' (today's alarms and the AI request).
Thresholds from the review's scan of 48 stocks and indices (docs/dev/decisions.md)."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OK, WARNING, ERROR = 'OK', 'WARNING', 'ERROR'
STALE_WARN_DAYS, STALE_ERROR_DAYS = 5, 10   # stocks: working days (Mon-Fri) without a new price
CRYPTO_STALE_DAYS = 2                        # crypto trades every day
VOLUME_DAYS = 20                             # the last values whose volume is checked
VOLUME_GAP_SHARE = 0.2                       # more of them without volume: volume signals off
WICK_SPIKE = 2.0                             # high above 2x the body (low below half of it): a bad tick
WICK_TOLERANCE = 1e-6                        # relative: the euro conversion moves a price by a rounding error
VOLUME_COLUMNS = ('VMA7', 'VROC5', 'VMom10', 'VWMA20')   # the indicators of the volume (calc_indicator_fuctions)


@dataclass
class Issue:
    code: str    # 'future_rows', 'duplicate_days', 'wick_missing', 'wick_spikes', 'wick_repaired', 'volume_gaps', 'stale'
    level: str   # WARNING or ERROR
    scope: str   # price, wicks, volume, today
    count: int
    text: str    # plain words for Telegram and the AI


@dataclass
class Report:
    issues: list = field(default_factory=list)

    def level(self, scope):
        """The worst level of this scope: OK, WARNING or ERROR."""
        levels = [issue.level for issue in self.issues if issue.scope == scope]
        return ERROR if ERROR in levels else WARNING if levels else OK

    def blocks(self, scope):
        return self.level(scope) == ERROR

    def note(self):
        """One short line for the messages, '' without issues, e.g. 'Data note: last price of 03/12/2026, 12 working
        days old - no alarms and no AI request today.'"""
        if not self.issues:
            return ''
        return 'Data note: ' + '; '.join(issue.text for issue in self.issues) + '.'


class Blocked(ValueError):
    """A request that the data of today do not allow (the AI request on old prices); the text says why."""


def report_of(df):
    """The report check_prices left with the data, an empty one without (old data, tests)."""
    report = getattr(df, 'attrs', {}).get('quality') if df is not None else None
    return report if isinstance(report, Report) else Report()


def blocks(report, scope):
    return report is not None and report.blocks(scope)


def note(report):
    return report.note() if report is not None else ''


def _days(count, unit='day'):
    return f"{count} {unit}{'s' if count != 1 else ''}"


def volume_usable(volume, days=VOLUME_DAYS):
    """False when more than VOLUME_GAP_SHARE of the last `days` volumes are zero or missing. An asset without any
    volume (an index, an exchange rate) counts as usable: it has no volume signals to switch off."""
    values = pd.Series(volume, dtype=float)
    if values.empty or not values.fillna(0).ne(0).any():
        return True
    recent = values.tail(days)
    gaps = int((recent.isna() | recent.eq(0)).sum())
    return gaps <= VOLUME_GAP_SHARE * len(recent)


def _local_now(now, tz):
    """now in the time zone of the dates (None: UTC without zone, as get_crypto gives them)."""
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    now = now.tz_localize('UTC') if now.tz is None else now
    return now.tz_convert(tz) if tz is not None else now.tz_convert('UTC').tz_localize(None)


def check_prices(df, kind, unit='days', now=None):
    """(clean DataFrame, Report) of a price history with Date, Price, Volume and for stocks PriceHigh, PriceLow,
    PriceOpen. kind 'stock' or 'crypto'; unit 'days' or 'hours'; now for the tests (default: the current time).
    Clean data come back unchanged with an empty report. df.attrs are kept."""
    issues = []
    if df is None or df.empty or 'Date' not in df:
        return df, Report(issues)
    attrs = dict(df.attrs)
    dates = pd.to_datetime(df['Date'])
    now = _local_now(now, dates.dt.tz)

    # 1 date order and rows from the future
    if not dates.is_monotonic_increasing:
        df = df.iloc[np.argsort(dates.to_numpy(), kind='stable')]
        dates = pd.to_datetime(df['Date'])
    future = dates > now + pd.Timedelta(days=1)
    if future.any():
        count = int(future.sum())
        issues.append(Issue('future_rows', WARNING, 'price', count,
                            f"{_days(count, 'row')} dated in the future removed"))
        df, dates = df[~future], dates[~future]
        if df.empty:
            return df, Report(issues)

    # 2 one row per day (stocks, daily) or per time stamp; the last value counts
    if kind == 'stock' and unit == 'days':
        key = (dates.dt.tz_localize(None) if dates.dt.tz is not None else dates).dt.normalize()
    else:
        key = dates
    doubled = key.duplicated(keep='last')
    if doubled.any():
        count = int(doubled.sum())
        issues.append(Issue('duplicate_days', WARNING, 'price', count,
                            f"{_days(count, 'doubled ' + unit[:-1])} merged (the last value counts)"))
        df, dates = df[~doubled.to_numpy()], dates[~doubled.to_numpy()]

    # 3 high and low around the body (only where wicks exist at all)
    if 'PriceHigh' in df and 'PriceLow' in df and df['PriceHigh'].notna().any() and df['PriceLow'].notna().any():
        close = df['Price'].astype(float)
        opening = df['PriceOpen'].astype(float) if 'PriceOpen' in df else close
        top, bottom = np.fmax(opening, close), np.fmin(opening, close)
        high, low = df['PriceHigh'].astype(float), df['PriceLow'].astype(float)
        missing = high.isna() | low.isna()
        spikes = (high > WICK_SPIKE * top) | (low < bottom / WICK_SPIKE)
        high, low = high.where(~(high.isna() | (high > WICK_SPIKE * top)), top), \
            low.where(~(low.isna() | (low < bottom / WICK_SPIKE)), bottom)
        inside = (high < top * (1 - WICK_TOLERANCE)) | (low > bottom * (1 + WICK_TOLERANCE))
        high = high.where(~inside, np.fmax(high, top))
        low = low.where(~inside, np.fmin(low, bottom))
        for code, rows, text in (('wick_missing', missing, "without high or low (the day's body used)"),
                                 ('wick_spikes', spikes, "with an implausible high or low left out"),
                                 ('wick_repaired', inside, "with a high or low inside the day's body corrected")):
            if rows.any():
                count = int(rows.sum())
                issues.append(Issue(code, WARNING, 'wicks', count, f"{_days(count, unit[:-1])} {text}"))
        if missing.any() or spikes.any() or inside.any():
            df = df.copy()
            df['PriceHigh'], df['PriceLow'] = high, low

    # 4 volume: missing stays unknown; too many gaps switch the volume signals off
    if 'Volume' in df and not volume_usable(df['Volume']):
        recent = df['Volume'].astype(float).tail(VOLUME_DAYS)
        count = int((recent.isna() | recent.eq(0)).sum())
        issues.append(Issue('volume_gaps', ERROR, 'volume', count,
                            f"no volume on {count} of the last {len(recent)} {unit} - volume signals off"))

    # 5 the age of the last price
    last = pd.Timestamp(dates.iloc[-1])
    if kind == 'crypto':
        # a midnight label is a whole UTC day (coingecko_days): its price is the close at the end of that day
        end = last + pd.Timedelta(days=1) if unit == 'days' and last == last.normalize() else last
        age = (now - end) / pd.Timedelta(days=1)
        if age > CRYPTO_STALE_DAYS:
            issues.append(Issue('stale', ERROR, 'today', int(age),
                                f"last price of {last:%d/%m/%Y %H:%M} UTC, {age:.0f} days old - no alarms and no AI "
                                "request today"))
    else:
        age = int(np.busday_count(last.date(), now.date())) if now.date() > last.date() else 0
        if age > STALE_WARN_DAYS:
            level = ERROR if age > STALE_ERROR_DAYS else WARNING
            issues.append(Issue('stale', level, 'today', age,
                                f"last price of {last:%d/%m/%Y}, {age} working days old"
                                + (" - no alarms and no AI request today" if level == ERROR else '')))
    df = df.reset_index(drop=True) if issues else df
    df.attrs = attrs
    return df, Report(issues)
