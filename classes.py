import configparser
import csv
import html
import json
import math
import os
import re
import shutil
import tempfile
import uuid

import data_quality as dq
import data_sources as ds
import func
import numpy as np
import pandas as pd
import phases
import portfolio_math as pm
import strategy_form as sf
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from collections import namedtuple
from typing import Dict, Any, List, Optional


@dataclass
class GroupedState:
    # current day values
    current_balance_eur: float = 0
    current_profit_pct: float = 0
    current_profit: float = 0
    current_one_day_price_change_pct: float = 0
    current_seven_days_slope_pct: float = 0

    # yesterday values
    yesterday_balance_eur: float = 0
    yesterday_profit_pct: float = 0
    yesterday_profit: float = 0
    yesterday_one_day_price_change_pct: float = 0
    yesterday_seven_days_slope_pct: float = 0
    yesterday_EMA_diff_pct: float = 0

    # general
    buy_balance_eur: float = 0
    dividends_eur: float = 0        # dividends of the shares held (estimate before tax), part of current_profit
    dividends_last_day: float = 0   # of them with an ex-date on the last day (part of the day's P&L)
    sell_money: float = 0
    amount_crypto_stock: float = 0
    score: float = 0   # Chart Activity (0-15)
    situation: Any = None   # func.main_situation(), daily analysis only ({} = none found)
    situations: Any = None  # func.find_situations(): all of the day, for situations.csv
    phase: Any = None       # phases.newest(), daily analysis only: always part of the line Situation
    tech_indicators: Dict[str, Any] = field(default_factory=dict)

    # EMA / indicators
    current_EMA_diff_pct: float = 0
    fgi: str = ''

    # alarms / bookkeeping
    seven_day_alarms: List[Any] = field(default_factory=list)
    watch_list: bool = True
    alarm_prev: Dict[str, Any] = field(default_factory=dict)
    # buy history and age
    df_buy_history: Any = field(default_factory=lambda: pd.DataFrame(columns=['Date', 'Cost [€]', 'Amount']))
    amount_older_than_one_year: float = 0
    amount_older_than_one_year_pct: float = 0
    # derived values used in plotting
    zero_line: Optional[float] = None
    sr_zones: Any = None  # (resistance, support) from the long history
    pattern: Any = None   # chart pattern (func.chart_pattern) or None


class CryptoStock:
    phase_history = None   # phase_days() of the last daily analysis
    trades = ()            # its lines of transactions.csv in today's shares, by date (apply_transactions)
    # the loss limit, daily analysis: the last successful check {'day': last finished day, 'checked': day of the check, 'limit'}
    loss_check = None      # as saved in sent_alarms.json; None or {}: never checked
    loss_next = None       # that of the running analysis: counts when its alarm is handed over (main._loss_checked)
    loss_unchecked = ()    # texts for the note about days that could not be checked


    def __init__(self, symbol, search, crypto_or_stock):
        self.symbol = symbol
        self.search = search
        self.type = crypto_or_stock
        self.params_crypto_stock = ''
        self.dividends = pd.Series(dtype=float)   # stocks: dividend per share in EUR by ex-date (get_API_data)
        self.live = None   # daily analysis: the running trading day, the current price (func.finished_days)
        self.quality = dq.Report()   # the check of the loaded prices (data_quality), set by process_data
        self.ratings = {}   # daily analysis: Investment Risk and Company as in the messages, for /screening

        # Grouped state container for many related attributes
        self.state = GroupedState()
        

    def buy(self, fiat_eur, amount, date):
        # Validate first, then book: an error must not change the holdings.
        fiat_eur, amount = valid_numbers(fiat_eur, amount)
        parsed_date = datetime.strptime(str(date).strip(), "%d/%m/%Y")
        self.state.df_buy_history.loc[len(self.state.df_buy_history)] = [parsed_date, fiat_eur, amount]
        self.state.buy_balance_eur += fiat_eur
        self.state.amount_crypto_stock += amount
        self.state.watch_list = False


    def sell(self, fiat_eur, amount, date=None):
        """
        FIFO sell: reduces holdings and cost basis based on the buy history.

        - sell_money += fiat_eur
        - amount_crypto_stock -= amount (sales larger than the holdings are rejected)
        - df_buy_history is reduced FIFO (Amount + Cost [€])
        - buy_balance_eur is reduced by the sold FIFO cost basis
        - avoids the pandas FutureWarning by explicit float casting
        """
        fiat_eur, amount = valid_numbers(fiat_eur, amount)
        available = self.state.amount_crypto_stock
        if amount > available and not math.isclose(amount, available, rel_tol=1e-10, abs_tol=0.0):
            raise ValueError(f"Cannot sell {amount}: holdings are only {available}.")
        amount = min(amount, available)
        if amount <= 0:
            raise ValueError("No holdings to sell.")
        df = self.state.df_buy_history
        if df.empty or not math.isclose(float(df['Amount'].sum()), available, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError("Buy history and holdings do not match.")

        # FIFO: the oldest open buys are sold first.
        df = df.sort_values('Date', kind='stable').reset_index(drop=True)
        self.state.sell_money += fiat_eur
        self.state.amount_crypto_stock -= amount
        self.state.watch_list = self.state.amount_crypto_stock <= 0

        # --- IMPORTANT: fix dtypes (prevents FutureWarning) ---
        # (could also be done once in buy(); here it is robust)
        df = df.copy()
        if "Amount" in df.columns:
            df["Amount"] = df["Amount"].astype("float64")
        if "Cost [€]" in df.columns:
            df["Cost [€]"] = df["Cost [€]"].astype("float64")

        remaining = amount
        rows_to_drop = []

        for i, row in df.iterrows():
            if remaining <= 0:
                break

            row_amount = float(row["Amount"])
            row_cost = float(row["Cost [€]"])

            if row_amount <= 0:
                rows_to_drop.append(i)
                continue

            take = min(row_amount, remaining)
            cost_taken = row_cost * (take / row_amount)

            # reduce open cost basis
            self.state.buy_balance_eur -= cost_taken

            remaining -= take

            leftover_amount = row_amount - take
            leftover_cost = row_cost - cost_taken

            if leftover_amount <= 0 or math.isclose(take, row_amount, rel_tol=1e-12, abs_tol=0.0):
                rows_to_drop.append(i)
            else:
                df.at[i, "Amount"] = float(leftover_amount)
                df.at[i, "Cost [€]"] = float(leftover_cost)

        # clean up history
        if rows_to_drop:
            df = df.drop(index=rows_to_drop).reset_index(drop=True)

        self.state.df_buy_history = df

        # numerical stability
        if self.state.buy_balance_eur < 0 and abs(self.state.buy_balance_eur) < 1e-6:
            self.state.buy_balance_eur = 0.0

    def reset_alarm_duplicates(self):
        self.state.seven_day_alarms.clear()
        self.state.alarm_prev.clear() 

    def get_API_data(self, data_type):
        if data_type not in ('100d', '100h') or self.type not in ('crypto', 'stock'):
            raise ValueError('Unknown asset type or analysis period.')

        # Load more history than displayed (indicators, support/resistance).
        # Cutting to 100 values happens only after the indicator calculation.
        # CoinGecko: 2-90 days = hourly, more than 90 days = daily -> resolution stays the same.
        # Request a bit more and then cut to the same number of values:
        # crypto and stocks both get 300 daily (50 of them only for the 200-day average, func.WARMUP) or 450
        # hourly values.
        history = {key: func.LONG_HISTORY[key] + func.WARMUP[key] for key in func.LONG_HISTORY}
        if self.type == 'crypto':
            if data_type == '100d':
                self.params_crypto_stock = {'vs_currency': 'eur', 'days': '310'}
            elif data_type == '100h':
                self.params_crypto_stock = {'vs_currency': 'eur', 'days': '20'}
            df = func.get_crypto(self.symbol,self.params_crypto_stock)
        elif self.type == 'stock':
            if data_type == '100d':
                self.params_crypto_stock = "2y"
            elif data_type == '100h':
                self.params_crypto_stock = "6mo"
            df = func.get_stock(self.symbol,self.params_crypto_stock)
        if df is not None:
            if data_type == '100d':   # all loaded days (2 years for stocks), before cutting to 300
                self.dividends = func.dividends_per_share(df)
                self.all_days = df   # the phases look at more days than the figures (phase_days)
            df = df.drop(columns='Dividend', errors='ignore').tail(history[data_type]).reset_index(drop=True)
        return df

    def loss_since(self, eur):
        """The loss limit since the last successful check (loss_check, or the last alarm): the daily closes in between are checked
        like a running day, each with the units held that day, at most func.LOSS_LOOKBACK_DAYS back. A loss that is over the
        limit now is found however long ago the last check was. eur: all finished days in euro; the state holds the position
        now. Sets loss_next and loss_unchecked; returns None or what func.alarm tells:
        {'recovered', 'days' (of the crossings), 'lowest', 'limit', 'value' (time stamp of the last crossing)}."""
        state, limit, today = self.state, func.total_loss_limit, loss_today()
        self.loss_next, self.loss_unchecked = {}, ()
        if state.watch_list:
            return None   # not held: nothing to check, nothing to remember
        saved, days = self.loss_check or {}, [day.date() for day in func.local_days(eur['Date'])]
        stamps = [int(pd.Timestamp(day).normalize().timestamp()) for day in eur['Date']]
        told = float(state.alarm_prev.get(func.LOSS_LIMIT_CODE, {}).get('value', -math.inf))
        saved_day = pd.Timestamp(saved['day']).date() if saved else None
        # the last close that is dealt with: checked, or told by the alarm of its day (an intraday alarm)
        base = max((i for i, day in enumerate(days) if stamps[i] <= told or (saved_day and day <= saved_day)), default=None)
        self.loss_next = {'day': days[-1].isoformat(), 'checked': today.isoformat(), 'limit': limit}
        now, first = state.current_profit_pct, today - timedelta(days=func.LOSS_LOOKBACK_DAYS)
        if saved and func.alert_active(func.alert_settings, 'loss_limit', self.type):
            self.loss_unchecked = self._loss_gaps(days, saved_day, pd.Timestamp(saved['checked']).date(), first)
        if base is None:   # the first check of this position: no look back, only the loss of today
            return {'recovered': False, 'days': []} if now < limit else None
        steps = []   # (index, total P&L before, total P&L) of each day since then
        for i in range(max(base + 1, 1), len(days)):
            if days[i] >= first:
                held = self._held_on(days[i])
                if held is not None:
                    func.position_balances(held, eur.iloc[i - 1:i + 1], self.dividends)
                    steps.append((i, held.yesterday_profit_pct, held.current_profit_pct))
        # Over the limit now: the day it was crossed. Recovered: only what crossed the limit of then and that of today -
        # when the limit was changed is not known, and a changed setting is no reason for an alarm
        level = limit if now < limit else min(limit, float(saved.get('limit', limit)))
        crossings = [i for i, before, after in steps if func.loss_crossed(before, after, level)]
        found = {'recovered': now >= limit, 'days': [days[i] for i in crossings], 'limit': level,
                 'lowest': min((after for _, _, after in steps), default=now),
                 'value': stamps[crossings[-1]] if crossings else None}
        if crossings:
            return found
        if now < limit:   # crossed before the days that are checked again: from the last close dealt with to now
            last = {'Date': self.live['date'], 'Price': self.live['price']} if self.live else eur.iloc[-1][['Date', 'Price']]
            held = self._held_on(today)
            func.position_balances(held, pd.DataFrame([dict(eur.iloc[base][['Date', 'Price']]), dict(last)]), self.dividends)
            if func.loss_crossed(held.yesterday_profit_pct, now, limit):
                return found
        return None

    def _held_on(self, day):
        """The state of the position with the trades up to this day, None when nothing was held."""
        asset = book_trades(CryptoStock(self.symbol, self.search, self.type),
                            [row for row in self.trades if datetime.strptime(row['date'], '%d/%m/%Y').date() <= day])
        return None if asset.state.watch_list else asset.state

    def _loss_gaps(self, days, saved_day, checked, first):
        """[(first day, last day)] that stay unchecked: longer ago than the look back, or without prices."""
        gaps = []
        if checked < first and any(saved_day < day < first for day in days):
            gaps.append((checked, first - timedelta(days=1)))
        known, day, missing = set(days), max(saved_day + timedelta(days=1), first), []
        while day <= days[-1]:
            if self.type == 'crypto' or day.weekday() < 5:
                if day not in known:
                    missing.append(day)
                else:   # crypto trades every day; a stock: up to LOSS_HOLIDAYS working days in a row can be a holiday
                    if len(missing) > (0 if self.type == 'crypto' else LOSS_HOLIDAYS):
                        gaps.append((missing[0], missing[-1]))
                    missing = []
            day += timedelta(days=1)
        return gaps

    def phase_days(self, df):
        """Date, close, high and low of all loaded finished days (two years) for the phases; df (the analysed days) when it is
        all there is. In the currency of the exchange: the rate of a new day must not move the phases of the old ones. The
        phases judge a move by the days before it: with 250 days eleven of the 36 charts the user judged looked different
        (23/12/2026)."""
        loaded = getattr(self, 'all_days', None)
        if loaded is not None and func.has_daily_range(df):
            loaded = loaded[loaded['Date'] <= df['Date'].iloc[-1]].reset_index(drop=True)
            if len(loaded) > len(df) and loaded['Date'].iloc[-1] == df['Date'].iloc[-1]:
                loaded = func.exchange_prices(loaded)
                if func.has_daily_range(loaded) and math.isclose(loaded['Price'].iloc[-1], df['Price'].iloc[-1], rel_tol=1e-9):
                    df = loaded
        if 'PriceNative' in df and df['PriceNative'].iloc[-1] > 0:
            rate = df['Price'].iloc[-1] / df['PriceNative'].iloc[-1]
            df = df.assign(**{column: df[column] / rate for column in ('Price', 'PriceHigh', 'PriceLow') if column in df})
        return df[[column for column in ('Date', 'Price', 'PriceHigh', 'PriceLow') if column in df]]

    def process_data(self, df, data_type):

        if data_type == '100d':
            func.check_new(self.search, self.type, df)
        if df is None or df.empty or len(df) < 26:
            raise ValueError(f"Not enough price data for {self.symbol} (at least 26 values required).")
        self.quality = dq.report_of(df)   # data_quality: the note line; old prices block today's alarms

        # Close-based figures (indicators, score, zones, patterns, alarms) on finished trading days only; the bar of
        # a running day is the current price (self.live): position, loss limit and the line "price now ... intraday"
        df, self.live = func.finished_days(df) if data_type == '100d' else (df, None)
        eur = df   # euro at each day's rate: the position, profit, day change
        df = func.exchange_prices(df)   # stocks: the analysis on the exchange's prices at one rate
        df = func.indicators_long(df, data_type)   # the long history: 250 days / 450 hours
        self.state.sr_zones = func.support_resistance(df)  # before cutting: needs the long history
        searched = func.pattern_charts(self.type, data_type == '100d')
        self.state.pattern = func.chart_pattern(df) if searched else None
        self.state.situations = self.state.situation = self.state.phase = self.phase_history = None
        if data_type == '100d':
            self.phase_history = self.phase_days(df)
            self.state.situations = func.find_situations(df, self.state.pattern, searched)
            self.state.situation = func.main_situation(self.state.situations)
            self.state.phase = phases.newest(self.phase_history)
        # daily charts (crypto too): kept with the user's answer to the pattern buttons (pattern_labels)
        self.pattern_prices = df[['Date', 'Price']] if data_type == '100d' else None
        # the long history for the chart's volume profile (the values of the zones), before cutting
        self.profile_history = (data_type, df[[column for column in ('Date', 'Price', 'PriceHigh', 'PriceLow',
                                                                     'PriceNative', 'Volume') if column in df]])
        # stocks, daily: today's move compared with the leading index and the sector ETF
        market = func.market_context(self.type, self.symbol, df) if data_type == '100d' else None
        quality_info = (func.quality(self.symbol, self.search, func.quality_peers, prices=df)
                        if self.type == 'stock' and data_type == '100d' else None)
        df = func.cut_to_window(df)
        all_eur, eur = eur, eur[eur['Date'].isin(df['Date'])]
        self.state = func.calc_state_fuctions(self.state, df, self.dividends if data_type == '100d' else None, eur=eur)
        self.state = func.live_state(self.state, eur, self.live, self.dividends)   # the current price of a running day
        position_values[(self.type, self.symbol.lower())] = self.state.current_balance_eur   # for target weights
        late_loss, told_loss = None, self.state.alarm_prev.get(func.LOSS_LIMIT_CODE)
        if data_type == '100d':
            try:
                late_loss = self.loss_since(all_eur)
            except Exception as error:   # the alarm of today works without it; the days are checked again next time
                self.loss_next, self.loss_unchecked = None, ()
                func.log_print(f"{self.symbol}: loss limit since the last check not checked: {type(error).__name__}: {error}", 'ERROR')
        risk, risk_note = func.stored_risk(self.type, self.symbol)   # from the file of the night job
        if data_type == '100d':
            self.ratings = {'risk': risk['class'] if risk else None, 'company': func.company_short(quality_info),
                            'sector': (quality_info or {}).get('sector')}
        alarms, self.state.tech_indicators, self.state.score = func.alarm(df,self.search,self.state.watch_list, self.state.current_profit_pct, self.state.amount_older_than_one_year, self.state.amount_older_than_one_year_pct, data_type, self.state.pattern, self.state.sr_zones, self.type, yesterday_profit_pct=self.state.yesterday_profit_pct, market=market, quality_info=quality_info,
                                                                            ticker=self.symbol.upper() if self.type == 'stock' else self.symbol.lower(),
                                                                            live=self.live, risk=risk, risk_note=risk_note,
                                                                            found_situation=self.state.situation, phase=self.state.phase,
                                                                            situations=self.state.situations, late_loss=late_loss)
        if data_type == '100d':   # the green, yellow and red bars of the figures, for the screening tables
            self.ratings['bars'] = (self.state.tech_indicators or {}).get('bars')
        alarms_filter = func.filter(alarms, self.state)
        if self.quality.blocks('today') and alarms_filter:   # an old price is no reason for an alarm today
            func.log_print(f"{self.symbol} ({data_type}): {len(alarms_filter)} alarm(s) not sent - "
                           f"{self.quality.note()}", 'WARN')
            alarms_filter = {}
        if self.quality.blocks('today'):   # the loss limit counts as not checked: it comes with the next usable price
            self.loss_next, self.loss_unchecked = None, ()
            self.state.alarm_prev.pop(func.LOSS_LIMIT_CODE, None)
            if told_loss is not None:
                self.state.alarm_prev[func.LOSS_LIMIT_CODE] = told_loss

        # Return the cut data so that chart and summary use the same 100 values.
        return df, alarms_filter

    def plot_send(self, df, data_type, alarms_filter, noted=None):
        """The messages of the decided alarms. noted(codes): notes them as sent, called when the file of their message stands
        in the outbox and before Telegram can have it (func.outbox_step)."""
        if not alarms_filter:
            return
        # The alarms are marked as known already (func.filter): an error in these extras must not cost them (25/12/2026)
        messages = [([key], info) for key, info in alarms_filter.items()]
        last_line, history, volume_bars, chart, sources = '', df, None, df, ds.of_kinds([self.type])
        try:
            messages = func.alarm_messages(alarms_filter)   # several signals of this analysis: one message
            last_line = self.target_line()   # stocks and ETFs: share / target weight
            if self.type == 'crypto' and self.symbol.lower() == 'bitcoin':   # only Bitcoin: Fear & Greed of Alternative.me
                last_line = func.fear_greed_line()
            # the volume profile counts the long history of the zones (250 days / 450 hours), cut to the chart
            kept = getattr(self, 'profile_history', None)
            history = kept[1] if kept is not None and kept[0] == data_type else df
            if self.type == 'crypto' and data_type == '100d':   # daily high/low from Binance for the volume profile
                history = func.crypto_day_range(history, self.symbol)
            volume_bars = func.chart_volume_bars(history, self.type, self.symbol, data_type)   # hourly bars: finer profile
            chart = func.alarm_candles(df, self.symbol) if data_type == '100h' and self.type == 'crypto' else df
            sources = ds.of_chart(self.type, chart, history, volume_bars)
        except Exception as error:
            func.log_print(f"Alarm of {self.symbol} ({data_type}) with a simpler chart or text: {type(error).__name__}: {error}", 'ERROR')
        # A separate image per message prevents it from being overwritten later.
        pattern_row = None
        failed = None   # an alarm that could not be handed over at all: raised when the others of the asset are through
        for keys, info in messages:
            image_name = "alarm_" + uuid.uuid4().hex
            try:
                func.plot_and_save(chart, image_name, data_type, self.state.zero_line, self.state.sr_zones,
                                   self.state.pattern, volume_bars, profile_df=history,
                                   phase_df=getattr(self, 'phase_history', None), candles=chart is not df, asset_name=self.search, sources=sources)
                # one tap below the alarm/info: 🤖 Guide (File), with a Claude API key also 🤖 Guide (API) and 🤖 Plan (API)
                button = func.ai_buttons(self.type, self.symbol)
                if pattern_row is None:   # helptrainingpattern = yes: the pattern buttons, the chart saved once per run
                    pattern_row = pattern_buttons(self.type, self.symbol, self.search, self.state.pattern,
                                                  getattr(self, 'pattern_prices', None),
                                                  os.path.join(func.output_dir, image_name + '.png'))
                button = button + pattern_row
                message = with_note(info['msg'], dq.note(getattr(self, 'quality', None)))   # data_quality
                # durable: the alarm is marked as known already (func.filter); it stays in the outbox until Telegram has it
                with self._alarm_step(keys, alarms_filter, data_type, noted):
                    func.pushover_image(image_name, with_last_line(message, last_line), info['priority'],
                                        delete_after_send=True, html_format=True, buttons=button,
                                        silent=info.get('kind') == 'info', durable=True,   # an info without a sound on the phone
                                        chart_help=True, sources=sources + ds.of_risk(message))
            except Exception as error:
                # A chart that cannot be drawn must not cost the alarm: func.filter has marked it as known, so it would
                # never come again. It goes out as text; if even that fails it is forgotten and decided again next time,
                # and the other alarms of the asset still go out (they are marked as known too).
                # The reason stands in the log, not in the chat (no Python error in a message).
                func.log_print(f"Alarm of {self.symbol} ({data_type}) without its chart: {error}", 'ERROR')
                try:
                    with self._alarm_step(keys, alarms_filter, data_type, noted):
                        func.pushover(with_last_line(info['msg'], last_line) + NO_CHART_NOTE + without_picture(self.type, info['msg']),
                                      info['priority'], html_format=True, buttons=func.ai_buttons(self.type, self.symbol),
                                      durable=True)
                except Exception as text_error:
                    for key in keys:
                        self.state.alarm_prev.pop(key, None)
                    failed = failed or text_error
        if failed is not None:
            raise failed

    def _alarm_step(self, codes, alarms, data_type, noted):
        """func.outbox_step for the message of these alarms: which they are (read_sent), and noted(codes)."""
        values = {str(code): float(alarms[code]['value']) for code in codes
                  if isinstance(alarms.get(code, {}).get('value'), (int, float, np.integer, np.floating))}
        about = ['alarm', 'hh' if data_type == '100h' else 'hd', self.type, self.symbol.lower(), values]
        return func.outbox_step(about=about if values else None, done=(lambda: noted(codes)) if noted else None)

    def target_line(self, amounts=None):
        """'Share / Target: …' for a stock or ETF with a target weight in strategy.txt, '' otherwise.
        amounts=False (default with [privacy] telegram): the two percentages only."""
        if amounts is None:
            amounts = not func.privacy_telegram
        if self.type != 'stock':
            return ''
        key = (self.type, self.symbol.lower())
        try:
            targets = read_targets()
            if key not in targets:
                return ''
            held = held_assets(read_transactions())
        except (OSError, ValueError) as error:
            func.log_print(f"Target weight of {self.symbol} not shown: {error}", 'WARN')
            return ''
        return target_text(target_status(key, targets, position_values, held),
                           qty=self.state.amount_crypto_stock, value=position_values.get(key, 0.0),
                           amounts=amounts)

    def get_summary(self, df):
        return {
            'Name': self.search,
            # the current price, also while the trading day runs (the figures stand on the last close)
            'Piece [€]': round(float(self.live['price'] if self.live else df['Price'].iloc[-1]), 2),
            '7d P&L [%]': round(self.state.current_seven_days_slope_pct, 2),
            '1d P&L [%]': round(self.state.current_one_day_price_change_pct, 2),
            # 0 to 15 (None = not available); the situation stands below the name
            'Chart Activity': self.state.score if len(df) >= func.ACTIVITY_MIN_VALUES else None,
            'Situation': self.state.situation or self.state.phase or None,   # without one the phase
            # 'etf' only for the label below the name in the summary tables (Yahoo quoteType)
            'Type': ('commodity' if self.type == 'stock' and func.is_commodity(self.symbol) else
                     'etf' if self.type == 'stock' and func.is_etf(self.symbol) else self.type),
            **pnl_fields(self.state),   # own position for the daily P&L message (0 = not held)
        }


def pnl_fields(state):
    """Value and P&L of a position for the daily P&L (get_summary, position_pnl)."""
    return {
        'Value [€]': round(state.current_balance_eur, 2),
        # a dividend of the day counts: on its ex-date the price falls by about the dividend
        '1d P&L [€]': round(state.current_balance_eur - state.yesterday_balance_eur + state.dividends_last_day, 2),
        'Total P&L [€]': round(state.current_profit, 2),
        'Total P&L [%]': round(state.current_profit_pct, 2),
        'Dividends [€]': round(state.dividends_eur, 2),   # part of Total P&L (note below the table)
    }


def position_pnl(asset_type, symbol, name, rows, closes, dividends=None):
    """Value and P&L of one position with the transactions as they are now and its daily closes (the last one
    is the current price), as pnl_fields; None with fewer than three closes. For the daily P&L: a buy or a
    partial sale after the last analysis counts at once (ChatGPT review F04, 13/12/2026)."""
    if closes is None or len(closes) < 3:
        return None
    asset = apply_transactions(CryptoStock(symbol, name, asset_type), rows)
    df = pd.DataFrame({'Date': pd.to_datetime(closes.index), 'Price': closes.to_numpy(float)})
    return pnl_fields(func.position_balances(asset.state, df, dividends))


def with_note(message, note):
    """The message with the data note of data_quality in italics at its end (unchanged without a note)."""
    if not note:
        return message
    return message.rstrip('\n') + f"\n<i>{html.escape(note)}</i>"


# below an alarm that goes out as text because its chart could not be drawn (plot_send); the reason is in the log
NO_CHART_NOTE = ("\n\n<i>No chart: CaSa could not draw it. What to do: /status shows the disk and the errors of the "
                 "log.</i>")


def without_picture(asset_type, message):
    """The line with the data sources for a message about one asset that comes without its chart."""
    return '\n\n' + ds.for_message(ds.of_kinds([asset_type]) + ds.of_risk(message))


def with_last_line(message, line):
    """The message with one more paragraph at the very end (unchanged if line is empty)."""
    if not line:
        return message
    return message.rstrip('\n') + '\n\n' + html.escape(line)


# Shared file checks: the same rules apply when entering and when loading.
# transactions.csv, like the broker statement (all amounts in EUR): qty; price = price per unit ("Kurs",
# optional); net amount = what you paid (buy, fee included) or received (sell, after the fee) ("Gegenwert");
# the fee follows from both. wallet = broker or wallet (optional). In the program "net amount" is "amount".
CSV_HEADER = ["type", "symbol", "name", "action", "qty", "price", "net amount", "date", "wallet"]
CSV_HEADER_0114 = ["type", "symbol", "name", "action", "amount_eur", "qty", "date"]   # 0.1.14
OLD_CSV_HEADER = ["type", "symbol", "name", "action", "amount", "qty", "date"]        # 0.1.13 and before


def valid_numbers(amount, qty):
    amount = float(str(amount).replace(',', '.'))
    qty = float(str(qty).replace(',', '.'))
    if not math.isfinite(amount) or not math.isfinite(qty) or amount <= 0 or qty <= 0:
        raise ValueError("Amount and quantity must be finite numbers greater than zero.")
    return amount, qty


# Sections of assets.ini with Yahoo symbols: [stocks], [etf] and [commodities] (gold, silver, oil ... as exchange-
# traded commodities, e.g. 4GLD.DE). Inside the program all are type 'stock' (same prices, trading hours,
# currencies); CaSa recognises an ETF itself (func.is_etf) and a commodity by its section (func.is_commodity).
STOCK_SECTIONS = ('stocks', 'etf', 'commodities')


ASSET_TYPE_WORDS = ('crypto', 'stock', 'etf')   # second field of the old format (up to 0.1.15)


def asset_fields(symbol, value):
    """Fields of one entry in assets.ini: (name, alarms on, comparison index, old target text or None).
    Format since 0.1.16: Name; on|off; comparison index (stocks and ETFs, optional), e.g. "Visa; on; S&P 500";
    for crypto the third field is the Binance pair (e.g. "Bitcoin; on; BTCEUR", read_binance_pairs).
    The old format Name; crypto|stock|etf; 0|1|2; currency; index; target (up to 0.1.15) is still read; CaSa
    converts it at the start (update_assets_format). ValueError for an invalid switch."""
    parts = [part.strip() for part in value.split(';')]
    name = parts[0]
    if len(parts) > 1 and parts[1].lower() in ASSET_TYPE_WORDS:   # old format
        flag = parts[2] if len(parts) > 2 else ''
        if flag not in ('', '0', '1', '2'):
            raise ValueError(f"Invalid alarm flag for {symbol}: '{flag}' (allowed: on or off)")
        target = (parts[5] if len(parts) > 5 else '') if flag == '2' else None
        return name, flag in ('1', '2'), parts[4] if len(parts) > 4 else '', target
    switch = parts[1].lower() if len(parts) > 1 else ''
    if switch not in ('on', 'off', '1', '0', ''):
        raise ValueError(f"Invalid alarm switch for {symbol}: '{parts[1]}' (allowed: on or off)")
    return name, switch in ('on', '1'), parts[2] if len(parts) > 2 else '', None


def asset_value(name, alarms, index=''):
    """Text of an entry in assets.ini, e.g. 'Visa; on; S&P 500'."""
    return f"{name}; {'on' if alarms else 'off'}" + (f"; {index}" if index else '')


ASSET_KINDS = {'stocks': 'Stock', 'etf': 'ETF', 'commodities': 'Commodity', 'crypto': 'Crypto'}   # section: word
ASSET_NAME_LENGTH = 15   # names up to this length fit the tables
# Recommended number of assets that are on, for the free APIs (CoinGecko without and with an own key, Yahoo)
MAX_CRYPTO, MAX_CRYPTO_WITH_KEY, MAX_STOCKS = 8, 12, 30


def asset_symbol(section, text):
    """The symbol of a new asset as it is written into assets.ini: a Yahoo symbol in capitals (letters, digits,
    '.' and '-', e.g. RHM.DE, BA.L) or a CoinGecko id in small letters (letters, digits, '-'). A future such as GC=F
    is refused: assets.ini would read it as the symbol GC with the name F.
    ValueError for anything else: the symbol comes from a chat message and goes into a file and into requests."""
    symbol = str(text or '').strip()
    if section == 'crypto':
        symbol = symbol.lower()
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,59}', symbol):
            raise ValueError('A crypto symbol is the CoinGecko id in small letters, e.g. bitcoin or avalanche-2.')
        return symbol
    symbol = symbol.upper()
    if re.fullmatch(r'[A-Z0-9.-]+=[A-Z0-9]+', symbol):
        raise ValueError(f'{symbol} is a future or a currency: CaSa cannot store a symbol with "=". For gold or oil '
                         f'take an exchange-traded commodity, e.g. 4GLD.DE.')
    if not re.fullmatch(r'[A-Z0-9][A-Z0-9.-]{0,14}', symbol):
        raise ValueError('A symbol is the Yahoo Finance symbol, e.g. NVDA, RHM.DE or BA.L (letters, digits, . -).')
    return symbol


def asset_name(text):
    """A name for assets.ini from Yahoo's name or the user's message: one line, without the signs that mean
    something in the file (; = # [ ]), at most ASSET_NAME_LENGTH characters. ValueError when nothing is left."""
    name = ' '.join(re.sub(r'[;=#\[\]<>&\x00-\x1f]', ' ', str(text or '')).split())[:ASSET_NAME_LENGTH].strip()
    if not name:
        raise ValueError('The name is empty.')
    return name


def add_asset(section, symbol, name, alarms, path="assets.ini"):
    """Add an asset to assets.ini (/new_asset): one new line at the end of its section ([stocks], [etf],
    [commodities] or [crypto]; a missing section is added at the end). The other lines stay; the file before it
    is kept as assets.ini.bak. ValueError when the symbol is already listed. Returns (asset type, symbol)."""
    saved, problems = add_assets([(section, symbol, name)], alarms, path)
    if problems:
        raise ValueError(problems[0])
    return saved[0]


def add_assets(entries, alarms, path="assets.ini"):
    """Several new assets in one go (/new_asset with several symbols): entries = [(section, symbol, name)]. The file
    is written once, so assets.ini.bak is the file before all of them. An entry that cannot be added (listed
    already, wrong symbol) is left out and named; it never stops the others.
    Returns ([(asset type, symbol lower case) that were added], [the reasons for the others])."""
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    saved, problems = [], []
    for section, symbol, name in entries:
        try:
            lines = _with_asset(lines, section, symbol, name, alarms, path)
        except ValueError as error:
            problems.append(str(error))
            continue
        saved.append(('crypto' if section == 'crypto' else 'stock', asset_symbol(section, symbol).lower()))
    if saved:
        shutil.copy(path, path + '.bak')
        _write_lines(path, lines)
    return saved, problems


def _with_asset(lines, section, symbol, name, alarms, path):
    """The lines of assets.ini with one more asset at the end of its section. ValueError when it is listed."""
    lines = list(lines)
    if section not in ASSET_KINDS:
        raise ValueError(f"Unknown kind '{section}'.")
    symbol, name = asset_symbol(section, symbol), asset_name(name)
    current, last, listed = None, None, set()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            current = stripped[1:-1].strip().lower()
            if current == section:
                last = index
            continue
        if not stripped or '=' not in stripped:
            continue
        hidden = stripped.startswith(('#', ';'))
        key = stripped.lstrip('#; ').split('=', 1)[0].strip().lower()
        if current in ASSET_KINDS and not hidden:
            listed.add(key)
            if current == section:
                last = index
        elif current in ASSET_KINDS and key == symbol.lower() and ';' in stripped:
            raise ValueError(f"{symbol} is already in {path}, hidden with # at the start of its line: remove the "
                             f"# there.")
    if symbol.lower() in listed:
        raise ValueError(f"{symbol} is already in {path}.")
    new = f"{symbol:<15}= {asset_value(name, alarms)}"
    if last is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += ['', f'[{section}]', new]
    else:
        lines.insert(last + 1, new)
    return lines


def remove_asset(symbol, asset_type, path="assets.ini"):
    """Take an asset out of assets.ini (/notifications -> Watchlist -> Remove asset): only its line goes, the file before it is
    kept as assets.ini.bak. The entries of the asset in other files stay. ValueError when it is not listed or the
    last one: CaSa does not start without an asset. Returns its name."""
    symbol, assets = symbol.strip().lower(), read_assets(path)
    if (asset_type, symbol) not in assets:
        raise ValueError(f"{symbol.upper() if asset_type == 'stock' else symbol} is not in {path}.")
    if len(assets) == 1:
        raise ValueError("It is the only asset, and CaSa does not start without one. Add another one first.")
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    sections, current = ('crypto',) if asset_type == 'crypto' else STOCK_SECTIONS, None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            current = stripped[1:-1].strip().lower()
        elif (current in sections and '=' in stripped and not stripped.startswith(('#', ';'))
                and stripped.split('=', 1)[0].strip().lower() == symbol):
            del lines[index]
            break
    else:   # e.g. written with ":" instead of "=": read by CaSa, but not a line it writes
        raise ValueError(f"Its line in {path} is not written as CaSa writes it: remove it in the file.")
    shutil.copy(path, path + '.bak')
    _write_lines(path, lines)
    return assets[(asset_type, symbol)]


def read_binance_pairs(path="assets.ini"):
    """Binance pair of the cryptos (third field, e.g. "bitcoin = Bitcoin; on; BTCEUR"): only for the daily high and
    low of the chart's volume profile. {coin lower case: pair upper case}; coins without one are missing."""
    config = configparser.ConfigParser(interpolation=None)
    config.read(path, encoding="utf-8-sig")
    if not config.has_section('crypto'):
        return {}
    result = {}
    for symbol, value in config.items('crypto'):
        try:
            pair = asset_fields(symbol, value)[2]
        except ValueError:   # read_assets reports it
            continue
        if pair:
            result[symbol.strip().lower()] = pair.replace(' ', '').upper()
    return result


BINANCE_PAIR_NOTE = ('# third field: the Binance pair (e.g. BTCEUR), only for the daily high/low of the chart; '
                     'CaSa fills it in, you can change it')


def fill_binance_pairs(path="assets.ini"):
    """Writes the Binance pair into the crypto lines that have none ('bitcoin = Bitcoin; on; BTCEUR'): found once
    (func.find_binance_pairs), then a chart needs no lookup and you see and can change it. Only these lines
    change (comments and alignment stay), a note under [crypto] explains the field; the file before is kept as
    assets.ini.bak. Coins without a pair stay empty and are looked up again at the next start.
    Returns {coin: pair} of the written ones."""
    if not os.path.exists(path):
        return {}
    configured = read_binance_pairs(path)
    coins = [symbol for asset_type, symbol in read_assets(path) if asset_type == 'crypto' and symbol not in configured]
    found = func.find_binance_pairs(coins) if coins else {}
    if not found:
        return {}
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    out, section, written = [], None, {}
    noted = any(BINANCE_PAIR_NOTE in line for line in lines)
    for line in lines:
        out.append(line)
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped[1:-1].strip().lower()
            if section == 'crypto' and not noted:
                out.append(BINANCE_PAIR_NOTE)
                noted = True
            continue
        if section != 'crypto' or stripped.startswith(('#', ';')) or '=' not in line:
            continue
        key, value = line.split('=', 1)
        coin = key.strip().lower()
        if coin not in found or coin in written:
            continue
        name, alarms, third, _target = asset_fields(coin, value)
        if not third:
            out[-1] = f"{key}= {asset_value(name or key.strip(), alarms, found[coin])}"
            written[coin] = found[coin]
    if written:
        with open(path, 'rb') as source, open(path + '.bak', 'wb') as backup:   # an exact copy
            backup.write(source.read())
        _write_lines(path, out)
    return written


def read_commodities(path="assets.ini"):
    """Symbols (lower case) of [commodities] in assets.ini, e.g. {'4gld.de'}: no company figures, their own group."""
    config = configparser.ConfigParser(interpolation=None)
    config.read(path, encoding="utf-8-sig")
    if not config.has_section('commodities'):
        return set()
    return {symbol.strip().lower() for symbol, _value in config.items('commodities') if symbol.strip()}


def read_benchmarks(path="assets.ini"):
    """Comparison index of the stocks and ETFs (last field, e.g. "V = Visa; on; S&P 500"): DAX, S&P 500 or a
    Yahoo ticker such as ^NDX: {symbol lower case: text}; stocks without it are missing."""
    config = configparser.ConfigParser(interpolation=None)
    config.read(path, encoding="utf-8-sig")
    result = {}
    for section in STOCK_SECTIONS:
        if not config.has_section(section):
            continue
        for symbol, value in config.items(section):
            try:
                index = asset_fields(symbol, value)[2]
            except ValueError:   # read_assets reports it
                continue
            if index:
                result[symbol.strip().lower()] = index
    return result


# strategy.txt (private): target weights of stocks and ETFs and your own rules for the AI prompt
STRATEGY_FILE = 'strategy.txt'
STRATEGY_TEMPLATE = """# My strategy for CaSa (private file).
# [targets]: target weight in % of my stocks and ETFs (crypto not counted), at most 100 together, e.g. VWCE.DE = 70.
#   CaSa shows "Share / Target" in alarms, the daily P&L and the AI prompt. Also with /strategy in Telegram.
# [strategy]: my own rules in plain words, e.g. how I like to buy, my holding period, a loss budget per position.
#   CaSa adds this text to every AI prompt (/ai_prompt and Guide). Empty = nothing is added.
#   A line "Risk profile: cautious", "balanced" or "risk-taking" there sets your risk profile (or /strategy).
#   Headings such as == My goals == belong to the questions of /strategy -> Edit strategy. Only text below == Other rules == goes to an AI
#   besides the answers; CaSa moves text without a heading into lines with #>, which no AI gets until you share it in /strategy.

[targets]

[strategy]
"""


def ensure_strategy_file(path=STRATEGY_FILE):
    """Creates strategy.txt with the explanation when it is missing. True if created."""
    if os.path.exists(path):
        return False
    _write_text(path, STRATEGY_TEMPLATE)
    return True


def _target_weight(symbol, text):
    """Target weight in %, e.g. '3', '3,5 %'; ValueError if it is not between 0 and 100."""
    text = str(text).replace(',', '.').rstrip('%').strip()
    try:
        weight = float(text)
    except ValueError:
        weight = None
    if weight is None or not 0 < weight < 100:
        raise ValueError(f"Invalid target weight for {symbol}: '{text}' (a number above 0 and below 100, "
                         f"e.g. 3 for 3 %)")
    return weight


def read_strategy(path=STRATEGY_FILE):
    """strategy.txt -> (target weights {('stock', symbol lower case): %}, the strategy text Guide and Screening Guide may get).
    A missing file is ({}, ''); ValueError for an invalid target line. Everything the user has written: read_own."""
    targets, own = _read_strategy_file(path)
    return targets, sf.for_ai(own)


def read_own(path=STRATEGY_FILE):
    """The whole strategy of the user (strategy_form.Own), also what no AI may get."""
    return _read_strategy_file(path)[1]


def _read_strategy_file(path):
    """(targets, Own). Lines starting with # are comments, only those with #> hold a part of the strategy."""
    if not os.path.exists(path):
        return {}, sf.read('')
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    section, targets, text, hidden = None, {}, [], []
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.lower() in ('[targets]', '[strategy]'):
            section = stripped[1:-1].lower()
            continue
        if section == 'strategy' and stripped.startswith(sf.HIDDEN_LINE):
            if stripped != sf.HIDDEN_HEAD:
                hidden.append(stripped[len(sf.HIDDEN_LINE):].removeprefix(' '))
        elif not stripped.startswith(('#', ';')) and section == 'strategy':
            text.append(line.rstrip())
        elif stripped and not stripped.startswith(('#', ';')) and section == 'targets':
            symbol, separator, value = stripped.partition('=')
            if not separator or not symbol.strip():
                raise ValueError(f"{path}, line {number}: '{stripped}' is not 'symbol = target in %'")
            targets[('stock', symbol.strip().lower())] = _target_weight(symbol.strip(), value)
    text = [line for line in text if _risk_profile_of(line) is None]   # read_risk_profile
    return targets, sf.read('\n'.join(text), '\n'.join(hidden))


# The user's risk profile for the Guide (the user, 23/12/2026): a line "Risk profile: balanced" in [strategy], so an older
# CaSa passes it on as a part of the strategy text (a section of its own would break [targets] there). It changes what
# fits the user, never the opportunity rating of the asset. risk_class: highest class (1 to 7) for a full purchase,
# small_class: for a small first part; ratio: room up against the fall to stop-plan. Assumptions, not tested values.
RISK_PROFILES = {
    'cautious': {'risk_class': 4, 'small_class': 4, 'ratio': 2.5,
                 'entry': 'after a daily close above a resistance and a dip back that held above it',
                 'results': 'wait for the results'},
    'balanced': {'risk_class': 5, 'small_class': 7, 'ratio': 2.0,
                 'entry': 'after a daily close above a resistance',
                 'results': 'only a small first part before the results'},
    'risk-taking': {'risk_class': 7, 'small_class': 7, 'ratio': 1.5,
                    'entry': 'a small first part already after a confirmed low and a clear rise from it',
                    'results': 'a small first part before the results is possible'},
}
RISK_RESULTS_DAYS = 14   # "results ahead": quarterly results within this many days
PROFILE_FITS = {'fits': 'a purchase fits', 'first part': 'a small first part fits', 'not yet': 'no purchase yet',
                'does not fit': 'a purchase does not fit'}


def _risk_profile_of(line):
    """'balanced' for the line "Risk profile: balanced", None for any other line (also with an unknown word)."""
    match = re.fullmatch(r'\s*risk profile\s*[:=]\s*([a-z -]+?)\s*\.?\s*', line, re.IGNORECASE)
    word = match.group(1).lower().replace(' ', '-') if match else None
    return word if word in RISK_PROFILES else None


def read_risk_profile(path=STRATEGY_FILE):
    """The risk profile of strategy.txt [strategy] (a key of RISK_PROFILES), None without one."""
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    section = None
    for line in lines:
        if line.strip().lower() in ('[targets]', '[strategy]'):
            section = line.strip().lower()
        elif section == '[strategy]' and _risk_profile_of(line):
            return _risk_profile_of(line)
    return None


def set_risk_profile(profile, path=STRATEGY_FILE):
    """Writes the risk profile as the first line of strategy.txt [strategy]; None removes it. Everything else stays."""
    if profile is not None and profile not in RISK_PROFILES:
        raise ValueError(f"Unknown risk profile '{profile}' (one of {', '.join(RISK_PROFILES)}).")
    ensure_strategy_file(path)
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    kept, section, at = [], None, None
    for line in lines:
        if line.strip().lower() in ('[targets]', '[strategy]'):
            section = line.strip().lower()
            kept.append(line)
            if section == '[strategy]' and at is None:
                at = len(kept)
            continue
        if section == '[strategy]' and _risk_profile_of(line):
            continue
        kept.append(line)
    if profile:
        if at is None:
            kept += ['', '[strategy]']
            at = len(kept)
        kept.insert(at, f"Risk profile: {profile}")
    _write_lines(path, kept)


STRATEGY_TEXT_MAX = 10000   # the whole text: it goes into every AI request
STRATEGY_TYPED_MAX = 3500   # one text typed in Telegram: one message holds 4096 characters


def strategy_text_error(text, most=STRATEGY_TEXT_MAX, answer=False):
    """Why a typed text cannot become the strategy text, '' when it can. answer: it belongs to one question or to the other rules."""
    if not text.strip():
        return 'The text is empty.'
    if len(text) > most:
        return f"The text has {len(text)} characters, at most {most} fit here."
    if answer:
        for line in text.splitlines():
            if sf.heading(line):
                return f"A line must not be '{line.strip()}': that starts a group of questions."
            if _risk_profile_of(line):
                return 'The risk profile has its own button under Edit strategy → Basics. Please leave this line out.'
    for line in text.splitlines():
        if line.strip().lower() in ('[targets]', '[strategy]'):
            return f"A line must not be '{line.strip()}': that starts a section of the file."
        if line.strip().startswith(('#', ';')):
            return f"A line must not start with '{line.strip()[0]}': CaSa would skip it as a comment."
    return ''


def _write_own(own, path=STRATEGY_FILE):
    """Writes the whole strategy. Targets, comments and the risk profile stay; the file before it is kept as .bak. ValueError above the limit:
    a longer text written by hand may stay, it only cannot grow."""
    size, before = len(sf.everything(own)), len(sf.everything(read_own(path)))
    if size > max(STRATEGY_TEXT_MAX, before):
        raise ValueError(f"The whole strategy would have {size} characters, at most {STRATEGY_TEXT_MAX} are possible. Please shorten an answer.")
    ensure_strategy_file(path)
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    plain, hidden = sf.write(own)
    profile = read_risk_profile(path)
    new = ([f"Risk profile: {profile}"] if profile else []) + plain.splitlines()
    if hidden:
        new += ([''] if plain else []) + [sf.HIDDEN_HEAD] + [f'{sf.HIDDEN_LINE} {line}'.rstrip() for line in hidden.splitlines()]
    kept, section, at = [], None, None
    for line in lines:
        if line.strip().lower() in ('[targets]', '[strategy]'):
            section = line.strip().lower()
        elif section == '[strategy]' and (line.strip().startswith(sf.HIDDEN_LINE) or not line.strip().startswith(('#', ';'))):
            continue
        kept.append(line)
        if section == '[strategy]':   # below the heading and its comments
            at = len(kept)
    if at is None:
        kept += ['', '[strategy]']
        at = len(kept)
    if at < len(kept):   # [targets] stands below: an empty line between them
        new.append('')
    kept[at:at] = new
    shutil.copy(path, path + '.bak')
    _write_lines(path, kept)


def _stays_hidden(key, answer, own):
    """Does the new answer stay out of Guide and Screening Guide? Also when the user has hidden the old one by hand, with #> in the file."""
    return sf.must_hide(key, answer) or (key in own.hidden and not sf.must_hide(key, own.answers.get(key, '')))


def set_answers(answers=None, other=None, share=False, path=STRATEGY_FILE):
    """Saves answers to questions of the strategy ({key of strategy_form.QUESTIONS: text, '' removes it}) and, when given, the other rules in place of
    the old ones. share: an AI may get them, only on the user's tap. Everything else stays word for word."""
    own = read_own(path)
    now, hidden = dict(own.answers), set(own.hidden)
    for key, answer in (answers or {}).items():
        if key not in sf.QUESTIONS:
            raise ValueError(f"Unknown question '{key}'.")
        now.pop(key, None)
        hidden.discard(key)
        if answer.strip():
            error = strategy_text_error(answer, sf.ANSWER_MAX, answer=True)
            if error:
                raise ValueError(error)
            now[key] = answer.strip()
            if _stays_hidden(key, answer, own):
                hidden.add(key)
    own = own._replace(answers=now, hidden=hidden)
    if other is not None:
        if other.strip() and strategy_text_error(other, answer=True):
            raise ValueError(strategy_text_error(other, answer=True))
        own = own._replace(shared=other.strip() if share else '', unshared='' if share else other.strip())
    _write_own(own, path)


def protect_strategy(path=STRATEGY_FILE):
    """At every start: text the user never shared (from before the questions, or written by hand without a heading) and hidden answers in plain lines move into
    lines with #>, so that no CaSa sends them, also after "Back to stable". Nothing is lost; the file as it was is kept once as strategy.txt.old.
    True when text went out of the AI requests that way: the user is told."""
    if not os.path.exists(path):
        return False
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    section, plain = None, []
    for line in lines:
        if line.strip().lower() in ('[targets]', '[strategy]'):
            section = line.strip().lower()
        elif section == '[strategy]' and not line.strip().startswith(('#', ';')) and _risk_profile_of(line) is None:
            plain.append(line.rstrip())
    own = sf.read('\n'.join(plain))
    if not (own.unshared or own.hidden):
        return False
    _read_strategy_file(path)   # a file CaSa cannot read stays as it is
    if not os.path.exists(path + '.old'):
        shutil.copy(path, path + '.old')
    _write_own(read_own(path), path)
    return bool(own.unshared)


def profile_fit(text):
    """The line 'Profile fit: First part' of a Guide answer -> 'first part'; None without it or with another word."""
    match = re.search(r'^[\s*_>#-]*Profile fit[*_]*\s*:\s*[*_]*\s*([A-Za-z ]+)', text or '', re.IGNORECASE | re.MULTILINE)
    word = ' '.join(match.group(1).split()).lower() if match else ''
    return word if word in PROFILE_FITS else None


def ratio_reaches(ratio, limit):
    """The exact ratio decides, never the rounded one (the user, 25/12/2026); the tiny margin is only for binary numbers."""
    return ratio >= limit * (1 - 1e-9)


def ratio_text(ratio):
    """'2.4:1'. A ratio just below the limit of a profile is not rounded up to it: 1.96 is '1.96:1', 1.999 is '1.99:1'."""
    if any(round(ratio, 1) >= rules['ratio'] and not ratio_reaches(ratio, rules['ratio']) for rules in RISK_PROFILES.values()):
        return f"{math.floor(ratio * 100 + 1e-6) / 100:.2f}:1"
    return f"{ratio:.1f}:1"


def checked_fit(fit, profile, rating, risk_class, ratio):
    """What the Guide says about the profile, checked by CaSa: (fit, reason). CaSa only makes it stricter: it knows the
    rating, the risk class (None = not known) and the potential/risk ratio (None = no stop-plan or no upper level)."""
    rules = RISK_PROFILES[profile]
    if fit == 'not yet' and ratio is not None and not ratio_reaches(ratio, rules['ratio']):   # why waiting for the plan's level is not enough
        return fit, f"the plan reaches a potential/risk ratio of {ratio_text(ratio)}, your profile asks for {rules['ratio']:g}:1"
    if fit not in ('fits', 'first part'):
        return fit, ''
    if rating == 'Unattractive':
        return 'does not fit', 'the opportunity is unattractive'
    if rating not in ('Attractive', 'Balanced'):
        return 'not yet', 'the data are not sufficient'
    if risk_class is None and rules['small_class'] < 7:
        return 'not yet', 'the investment risk is not known'
    if risk_class is not None and risk_class > rules['small_class']:
        return 'does not fit', f"investment risk {risk_class}/7, your profile goes up to {rules['small_class']}"
    if ratio is None:
        return 'not yet', 'no plan with a stop and room up to compare'
    if not ratio_reaches(ratio, rules['ratio']):
        return 'not yet', f"potential/risk ratio {ratio_text(ratio)}, your profile asks for {rules['ratio']:g}:1"
    if fit == 'fits' and (risk_class is None or risk_class > rules['risk_class']):
        return 'first part', f"investment risk {risk_class}/7" if risk_class else 'the investment risk is not known'
    return fit, ''


# Does a company belong into the user's portfolio at all (the user, 23/12/2026)? Three steps, each with what to do, instead of
# "strong" and "good", which an AI cannot tell apart reliably. Apart from the rating (today) and the profile (a purchase).
STRATEGY_FITS = {'Good': 'a candidate for your target portfolio', 'Limited': 'worth following only for a special opportunity',
                 'Poor': 'hardly worth following', 'Insufficient data': 'essential information is missing'}
STRATEGY_FIT_FILE = 'strategy_fit.json'   # the last answer per company: it should not change with every request


def strategy_fit(text):
    """The line 'Strategy fit: Limited - <reason>' of a Guide answer -> ('Limited', reason); None without it."""
    match = re.search(r'^[\s*_>#-]*Strategy fit[*_]*[ \t]*:[ \t*_]*(' + '|'.join(STRATEGY_FITS) + r')\b[*_]*(.*)$', text or '',
                      re.IGNORECASE | re.MULTILINE)
    if not match:
        return None
    word = next(fit for fit in STRATEGY_FITS if fit.lower() == match.group(1).lower())
    return word, ' '.join(match.group(2).strip(' \t-–—:.,*_').split())[:200]


def read_strategy_fits(path=STRATEGY_FIT_FILE):
    """{'stock|v': {'fit', 'reason', 'date'}}; {} when the file is missing or damaged (it only holds extras)."""
    try:
        with open(path, encoding='utf-8') as file:
            data = json.load(file)
        return {key: entry for key, entry in data.items() if isinstance(entry, dict) and entry.get('fit') in STRATEGY_FITS}
    except (OSError, ValueError, AttributeError):
        return {}


def save_strategy_fit(asset_type, symbol, fit, reason, path=STRATEGY_FIT_FILE):
    """Keeps the last strategy fit of a company for the next request. Missing data never replace an earlier answer."""
    fits, key = read_strategy_fits(path), f"{asset_type}|{symbol.lower()}"
    if fit == 'Insufficient data' and key in fits:
        return
    fits[key] = {'fit': fit, 'reason': reason, 'date': datetime.now().strftime('%d/%m/%Y')}
    _write_lines(path, json.dumps(fits, indent=1, ensure_ascii=False).splitlines())


def comparison_etf_line(text):
    """'VWCE.DE' for a line "Comparison ETF: VWCE.DE" of the strategy text, '' without one."""
    match = re.search(r'^\s*comparison etf\s*[:=]\s*([A-Za-z0-9.^-]{1,20})\s*$', text or '', re.IGNORECASE | re.MULTILINE)
    return match.group(1).rstrip('.').upper() if match else ''


def last_values(path='daily_results.pkl'):
    """({('stock', symbol lower case): € of your position}, 'dd/mm/yyyy hh:mm') of the last daily analysis, for the bot process, which
    analyses nothing itself; ({}, '') without one. The table knows names only: a name that stands there twice is left out."""
    try:
        saved = pd.read_pickle(path)   # CaSa's own file (main.save_daily_results)
        rows = saved['stocks'].drop_duplicates('Name', keep=False)
        by_name = dict(zip(rows['Name'], rows['Value [€]']))
        when = str((saved.get('runs') or {}).get('stocks') or saved.get('updated') or '')
        return {key: float(by_name[name]) for key, name in read_assets().items() if key[0] == 'stock' and name in by_name}, when
    except Exception as error:   # none yet, damaged, of another version: the page shows a dash
        if os.path.exists(path):
            func.log_print(f"Shares for /strategy not read: {error}", 'WARN')
        return {}, ''


def held_quantities(rows):
    """{(type, symbol lower case): quantity held now} after partial sales, in the shares of today (split_adjusted)."""
    quantity = {}
    for row in split_adjusted(rows):
        if row['action'] in ('buy', 'sell'):
            key, qty = (row['type'], row['symbol'].lower()), valid_numbers(row['amount'], row['qty'])[1]
            quantity[key] = quantity.get(key, 0.0) + (qty if row['action'] == 'buy' else -qty)
    return {key: round(qty, 9) for key, qty in quantity.items() if qty > 1e-9}


def positions_last(path='daily_results.pkl', transactions='transactions.csv'):
    """For the bot process, which analyses nothing itself: {'stocks': [portfolio_math.Position] of every stock and ETF held or with a target, 'crypto': €
    of all crypto or None, 'missing': names without a price, 'old': [(name, day of its last price)], 'when': time of the last daily analysis}. The
    quantities are those of now, the prices those of that analysis."""
    try:
        saved = pd.read_pickle(path)   # CaSa's own file (main.save_daily_results)
        last, runs, stale = saved.get('last') or {}, saved.get('runs') or {}, saved.get('stale') or {}
        when = str(runs.get('stocks') or saved.get('updated') or '')
    except Exception as error:   # none yet, damaged, of another version: nothing is known
        if os.path.exists(path):
            func.log_print(f"Prices for the targets not read: {error}", 'WARN')
        last, runs, stale, when = {}, {}, {}, ''
    names, targets, held = read_assets(), read_targets(), held_quantities(read_transactions(transactions))
    func.commodities, func._quality = read_commodities(), None   # the bot is a process of its own: what is a company is read anew from the files

    def price(key):
        row = (last.get(key) or {}).get('row') or {}
        piece, value = (float(row.get(column) or 'nan') for column in ('Piece [€]', 'Value [€]'))
        if value > 0 and held.get(key) and piece > 0 and abs(value / held[key] / piece - 1) < 0.02:   # no trade since: exact, the price alone is rounded
            return value / held[key]
        return piece if piece > 0 else None

    keys = [key for key in {*targets, *held} if key[0] == 'stock']
    stocks = [pm.Position(key, names.get(key, key[1].upper()), targets.get(key), held.get(key, 0.0), price(key), func.stored_kind(key[1]) == 'stock')
              for key in sorted(keys, key=lambda key: (-(targets.get(key) or 0), names.get(key, key[1]).lower()))]
    coins = {key: price(key) for key in held if key[0] == 'crypto'}
    missing = [item.name for item in stocks if item.price is None] + [names.get(key, key[1]) for key, euro in coins.items() if euro is None]
    old = []
    for key in sorted({*keys, *coins}):   # a last price of an earlier day (data_quality), or an analysis that has failed since
        entry, kind = last.get(key) or {}, 'stocks' if key[0] == 'stock' else 'crypto'
        if entry.get('day') and (names.get(key) in (stale.get(kind) or {}) or str(entry.get('at'))[:10] != str(runs.get(kind) or entry.get('at'))[:10]):
            old.append((names.get(key, key[1].upper()), entry['day']))
    return {'stocks': stocks, 'crypto': None if None in coins.values() else sum(held[key] * euro for key, euro in coins.items()), 'missing': missing,
            'old': old, 'when': when if last else ''}


def stock_shares(targets, values, held):
    """[(key, target % or None, share now % or None)] of all stocks and ETFs with a target or held, largest target first.
    The share is None for every asset while not every holding has been analysed (as target_status)."""
    stocks = {asset for asset in held if asset[0] == 'stock'}
    base = sum(values[asset] for asset in stocks) if stocks and stocks <= set(values) else 0
    known = base > 0 or not stocks
    rows = [(key, targets.get(key), None if not known else values[key] / base * 100 if key in stocks else 0.0)
            for key in set(targets) | stocks]
    return sorted(rows, key=lambda row: (-(row[1] or 0), -(row[2] or 0), row[0]))


def strategy_written(targets, text):
    """Is there a strategy, also an unfinished one? Own rules or targets; a risk profile alone is one tap and no strategy."""
    return bool(targets or (text or '').strip())


# The strategy an AI app worked out with the user comes back as one message (the user, 25/12/2026): /strategy, below it the
# lines "Risk profile:", "Targets:", "Rules:" with the text, and END. Telegram cuts a long message in two: without END nothing is saved.
STRATEGY_BLOCK_END = 'END'
_STRATEGY_KEY = re.compile(r'\s*(risk profile|targets|rules|changes)\s*:(.*)', re.IGNORECASE)
_STRATEGY_TARGET = re.compile(r'([^\s,;:=%]+(?:=[A-Za-z]+)?)\s*[ =:]\s*(\d+(?:[.,]\d{1,2})?)\s*%?(?=[\s,;]|$)')


def is_strategy_block(text):
    """Does the text below /strategy hold a strategy, also with translated words ("Ziele: ...", "END")? parse_strategy_block says what is
    wrong with them. Anything else opens the overview."""
    return any(re.match(r'\s*[^\W\d_][\w -]{0,30}:|[\s`]*END[\s`]*$', line) for line in (text or '').splitlines())


def parse_strategy_block(text):
    """{'profile': key or None, 'targets': {('stock', symbol lower case): %} or None, 'text': own rules}. None: the line is
    missing, so the old value stays. below: there was text below END, it is left out. changes: the text is below "Changes:" and holds only
    the answers that change; below "Rules:" it may be free text as well. ValueError with a text for the user."""
    lines = [line.rstrip() for line in (text or '').replace('\u00a0', ' ').splitlines() if line.strip().strip('`') or not line.strip()]
    ends = [number for number, line in enumerate(lines) if line.strip().strip('`').strip() == STRATEGY_BLOCK_END]
    below = bool(ends) and any(line.strip() for line in lines[ends[-1] + 1:])   # a sentence of the AI below the block
    lines = lines[:ends[-1] + 1] if ends else lines
    if not ends:
        raise ValueError(f"The last line {STRATEGY_BLOCK_END} is missing, so a part of the strategy may be cut off. Copy the whole block and "
                         f"send it as one message (at most 4,096 characters).")
    found, rules, key = {}, None, None
    for line in lines[:-1]:
        if rules is not None:
            rules.append(line)
            continue
        match = _STRATEGY_KEY.fullmatch(line)
        if match is None:
            if key == 'targets':   # one target per line below "Targets:"
                found[key] += f' , {line.strip()}'
            elif line.strip():
                raise ValueError(f"The line '{line.strip()[:60]}' is not understood. Above the rules only 'Risk profile:' and 'Targets:' "
                                 f"are possible, then 'Rules:' or 'Changes:', all in English.")
            continue
        key, value = match.group(1).lower(), match.group(2).strip()
        if key in found:
            raise ValueError(f"The line '{match.group(1)}:' stands there twice.")
        found[key] = value
        if key in ('rules', 'changes'):
            rules = [value] if value else []
    if rules is None and (found.get('targets') or found.get('risk profile')):   # only these change: an AI leaves out the empty line "Changes:"
        found['changes'] = ''
    # a profile line among the rules counts as well (set_strategy_text): what is shown before the tap is what is saved
    inside = {profile for profile in map(_risk_profile_of, rules or []) if profile}
    rules = [line for line in rules or [] if _risk_profile_of(line) is None]
    result = {'profile': None, 'targets': None, 'text': '\n'.join(rules).strip(), 'below': below, 'changes': 'changes' in found}
    error = strategy_text_error(result['text'])
    if error and not (result['changes'] and not result['text']):   # only targets or the profile change
        raise ValueError(f"{'Changes' if result['changes'] else 'Rules'}: {error}")
    if result['changes'] and sf.parse(result['text'])[1] and not any(sf.heading(line) == sf.OTHER for line in rules):
        raise ValueError(f"Changes: '{sf.parse(result['text'])[1].splitlines()[0][:60]}' belongs to no question. Each answer stands below the heading of its "
                         f"group, for example == {sf.TOPICS[0].title} ==, and begins with the word of its question, for example {sf.QUESTIONS['goal'].label}:")
    if result['changes']:
        answers, other = sf.parse(result['text'])
        for key, answer in answers.items():
            if strategy_text_error(answer, sf.ANSWER_MAX, answer=True):
                raise ValueError(f"{sf.QUESTIONS[key].label}: {strategy_text_error(answer, sf.ANSWER_MAX, answer=True)}")
        if not (answers or other or found.get('risk profile') or found.get('targets') or inside):
            raise ValueError('Changes: there is nothing below it.')
    if found.get('risk profile'):
        result['profile'] = _risk_profile_of(f"Risk profile: {found['risk profile']}")
        if result['profile'] is None:
            raise ValueError(f"Unknown risk profile '{found['risk profile'][:30]}' (one of {', '.join(RISK_PROFILES)}).")
    named = inside | ({result['profile']} if result['profile'] else set())
    if len(named) > 1:
        raise ValueError(f"The block names two different risk profiles ({', '.join(sorted(named))}). Keep only one line 'Risk profile:'.")
    result['profile'] = next(iter(named), None)
    if found.get('targets'):
        targets, value = {}, found['targets']
        if value.lower().rstrip('.') != 'none':
            rest = _STRATEGY_TARGET.sub(' ', value)
            if re.sub(r'[\s,;]', '', rest):
                raise ValueError(f"Targets: '{rest.strip(' ,;')[:60]}' is not understood. Write for example: Targets: VWCE.DE 75, ALV.DE 4")
            for symbol, weight in _STRATEGY_TARGET.findall(value):
                key = ('stock', symbol.lower())
                if key in targets:
                    raise ValueError(f"Targets: {symbol.upper()} stands there twice.")
                targets[key] = _target_weight(symbol.upper(), weight)
        too_much = targets_too_high(targets)
        if too_much:
            raise ValueError(too_much)
        result['targets'] = targets
    return result


def _same_words(one, two):
    """Word for word the same, also when a copy on the phone breaks the lines in another place."""
    return one.split() == two.split()


def added_rules(old, new):
    """The lines of new that are not in old, when every line of old still stands in it; None when one is missing or changed."""
    have = {line.strip() for line in old.splitlines() if line.strip()}
    if not have <= {line.strip() for line in new.splitlines()}:
        return None
    return '\n'.join(line for line in new.splitlines() if not line.strip() or line.strip() not in have).strip()


def _other_rules(own, other):
    """(shared, unshared) after a block with these other rules. No AI ever saw the unshared text, so it stays; new text is shared only by a tap of
    its own. The shared text stays when all of it stands in the block."""
    if not other:
        return own.shared, own.unshared
    added = None if no_answer(other) else added_rules(own.shared, other)
    shared, new = ('', '' if no_answer(other) else other) if added is None else (own.shared, added)
    have = {line.strip() for line in own.unshared.splitlines() if line.strip()}   # the same block sent twice
    return shared, sf.join(own.unshared, '\n'.join(line for line in new.splitlines() if line.strip() not in have))


def strategy_changes(block, targets, own, profile):
    """What a block of parse_strategy_block would change of the strategy there is: keys of strategy_form.QUESTIONS, 'other', 'targets', 'profile'.
    What was empty before is no change. The user decides on each one (the user, 01/01/2027): an AI also changes what it only translates."""
    answers, other = sf.parse(block['text'])
    changes = [key for key in sf.QUESTIONS if key in answers and key in own.answers and not _same_words(answers[key], own.answers[key])]
    if other and own.shared and added_rules(own.shared, other) is None:
        changes.append('other')
    if block['targets'] is not None and any(block['targets'].get(key) != weight for key, weight in targets.items()):
        changes.append('targets')
    if block['profile'] and profile and block['profile'] != profile:
        changes.append('profile')
    return changes


def strategy_block_for(block, targets, own, profile, keep=()):
    """The block without what is there already and without the changes the user did not take (keep: keys of strategy_changes)."""
    answers, other = sf.parse(block['text'])
    answers = {key: answer for key, answer in answers.items()
               if key not in keep and not _same_words(answer, own.answers.get(key, '')) and (key in own.answers or not no_answer(answer))}
    if 'other' in keep or _other_rules(own, other) == (own.shared, own.unshared):
        other = ''
    return {**block, 'text': sf.compose(answers, other, always=True), 'targets': None if 'targets' in keep or block['targets'] == targets else block['targets'],
            'profile': None if 'profile' in keep or block['profile'] == profile else block['profile']}


def save_strategy(block, path=STRATEGY_FILE):
    """Writes a strategy of parse_strategy_block in one step: worked out in a copy, which then takes the place of the file. Answers the block does not
    name stay word for word; the targets replace all old ones; comments stay, the file before it is kept as .bak."""
    ensure_strategy_file(path)
    work = path + '.new'
    shutil.copy(path, work)
    try:
        if block['targets'] is not None:
            for _kind, symbol in set(read_targets(work)) - set(block['targets']):
                set_target(symbol, 'stock', 0, work)
            for (_kind, symbol), weight in block['targets'].items():
                set_target(symbol, 'stock', weight, work)
        if block['profile']:
            set_risk_profile(block['profile'], work)
        answers, other = sf.parse(block['text'])
        own = read_own(work)
        answers = {**own.answers, **{key: answer for key, answer in answers.items() if not _same_words(answer, own.answers.get(key, ''))}}
        answers = {key: answer for key, answer in answers.items() if not no_answer(answer) or own.answers.get(key) == answer}
        shared, unshared = _other_rules(own, other)
        own = own._replace(shared=shared, unshared=unshared)
        _write_own(own._replace(answers=answers, hidden={key for key, answer in answers.items() if _stays_hidden(key, answer, own) or (key in own.hidden and own.answers.get(key) == answer)}), work)
        read_strategy(work)   # what CaSa cannot read must not become the file
        shutil.copy(path, path + '.bak')
        os.replace(work, path)
    finally:
        for left in (work, work + '.bak'):
            if os.path.exists(left):
                os.remove(left)


def no_answer(text):
    """'none' as an answer of a "Changes:" block: the question is no longer answered."""
    return text.strip().strip('.').lower() in ('none', '-', '–')


def targets_too_high(targets):
    """The sentence for targets above 100 % together, '' when they fit."""
    total = round(sum(targets.values()), 2)
    return f"The targets add up to {total:g} %, at most 100 % are possible." if total > 100 else ''


def read_targets(path=STRATEGY_FILE):
    """Target weights of the stocks and ETFs (strategy.txt [targets]): {('stock', symbol lower case): %}."""
    return read_strategy(path)[0]


def set_target(symbol, asset_type, weight, path=STRATEGY_FILE):
    """Sets the target weight in % of a stock or ETF in strategy.txt [targets]; 0 or None removes it.
    The alarms in assets.ini are not touched. Comments and the strategy text stay."""
    if asset_type == 'crypto':
        raise ValueError("A target weight is only for stocks and ETFs, not for crypto.")
    if weight:
        _target_weight(symbol, f"{weight:g}")
    ensure_strategy_file(path)
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    new = f"{symbol.upper():<10} = {weight:g}" if weight else None
    section, last, found = None, None, None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped[1:-1].strip().lower()
            if section == 'targets':
                last = index
            continue
        if section == 'targets' and stripped:
            last = index
            if not stripped.startswith(('#', ';')) and stripped.partition('=')[0].strip().lower() == symbol.lower():
                found = index
    if found is not None:
        if new:
            lines[found] = new
        else:
            del lines[found]
    elif new and last is None:
        lines += ['', '[targets]', new]
    elif new:
        lines.insert(last + 1, new)
    _write_lines(path, lines)


# Value in EUR of your own positions from the last analysis of each asset: {(type, symbol lower case): €}
position_values = {}


def target_status(key, targets, values, held):
    """(target %, now %, gap in €) of an asset with a target weight, None without one. Gap: above 0 = € missing to
    the target, below 0 = € above it, both when the total stays the same (portfolio_math.gap).
    now and gap are None while not every stock you hold has been analysed yet (e.g. just after the start).
    The base is the value of all stocks and ETFs you hold (crypto not counted)."""
    if key not in targets:
        return None
    target = targets[key]
    stocks = {asset for asset in held if asset[0] == 'stock'}
    if not stocks <= set(values):
        return target, None, None
    base = sum(values[asset] for asset in stocks)
    value = values.get(key, 0.0) if key in held else 0.0
    if base <= 0:
        return target, None, None
    if func.single_reached(value / base * 100, target):
        return target, value / base * 100, 0.0
    return target, value / base * 100, pm.gap(target, value, base)


def target_text(status, qty=0.0, value=0.0, amounts=True):
    """Last line of alarms and infos: share of your stocks / target weight, how far below or above the target
    ('–' as share while it is not known, e.g. a stock you hold could not be analysed). With the quantity and
    value of the position also the number of shares above the target; less than one share is left out."""
    if status is None:
        return ''
    target, now, gap = status
    text = f"Share / Target: {'–' if now is None else f'{now:.1f} %'} / {target:g} %"
    if not amounts:   # [privacy]: no euro gap, no number of shares
        return text
    if now is not None and gap >= 1:
        text += f" (about {gap:,.0f} € below the target)"
    elif now is not None and gap <= -1:
        shares = ''
        if qty > 0 and value > 0:
            digits = 0 if float(qty).is_integer() else 1   # savings plans: parts of a share
            number = round(-gap / value * qty, digits)
            if number <= 0:
                return text
            shares = f": {number:.{digits}f} of {qty:.8g} shares"
        text += f" (about {-gap:,.0f} € above the target{shares})"
    return text


class NoAssetsError(ValueError):
    """assets.ini can be read, but no asset stands in it."""


ASSETS_HOW_TO = ('open assets.ini in the folder {folder} and enter at least one asset (create the file when it is missing), '
                 'for example:\n\n[crypto]\nbitcoin = Bitcoin; on\n\n[stocks]\nNVDA = Nvidia; on\n\n'
                 'More can be added later in Telegram with /new_asset.')


def read_assets(path="assets.ini", alarm_only=False):
    """All assets of assets.ini: {(type, symbol lower case): name}; [stocks], [etf] and [commodities] are type
    'stock'.
    Format per line: symbol = Name; on|off; comparison index (stocks and ETFs, optional), see asset_fields.
    on: part of the automatic alarm analysis; off or empty: only /analyse and /ai.
    alarm_only=True returns only the assets with on."""
    config = configparser.ConfigParser(interpolation=None)
    if not config.read(path, encoding="utf-8-sig"):
        raise FileNotFoundError(f"{path} not found.")
    entries = {}
    for section, asset_type in [("crypto", "crypto")] + [(section, "stock") for section in STOCK_SECTIONS]:
        if not config.has_section(section):
            continue
        for symbol, value in config.items(section):
            symbol = symbol.strip().lower()
            if not symbol or any(char in symbol for char in '/\\:*?"<>|'):
                raise ValueError(f"Invalid symbol in [{section}]: {symbol}")
            name, alarms, _index, _target = asset_fields(symbol, value)
            if alarm_only and not alarms:
                continue
            entries[(asset_type, symbol)] = name or symbol
    if not entries and not alarm_only:
        raise NoAssetsError(f"{path} holds no asset yet.")
    return entries


def take_asset(words, assets, types=('crypto', 'stock')):
    """Find an asset at the start of a bot command by symbol or name (e.g. RHM.DE, Rheinmetall, "Example Software").
    Order: symbol or full name; then the beginning of a name ("Example" -> Example Software).
    The longest fitting word group wins, so names with spaces work too.
    Returns (asset type, symbol, name, remaining words); ValueError if nothing or several assets fit."""
    candidates = [key for key in assets if key[0] in types]
    for exact in (True, False):
        for count in range(len(words), 0, -1):
            text = ' '.join(words[:count]).lower()
            if exact:
                found = [key for key in candidates if text in (key[1], ' '.join(assets[key].lower().split()))]
            elif len(text) >= 3:   # at least 3 letters, so that a typo does not hit a random asset
                found = [key for key in candidates if ' '.join(assets[key].lower().split()).startswith(text)]
            else:
                found = []
            if len(found) > 1:
                names = ', '.join(f"{assets[key]} ({key[1].upper() if key[0] == 'stock' else key[1]})"
                                  for key in found)
                raise ValueError(f"'{' '.join(words[:count])}' fits several assets: {names}. "
                                 'Please use the symbol or add the type (crypto|stock).')
            if found:
                asset_type, symbol = found[0]
                return asset_type, symbol, assets[found[0]], list(words[count:])
    text = words[0] if words else ''
    section = ' or '.join('[crypto]' if t == 'crypto' else '[stocks]/[etf]/[commodities]' for t in types)
    raise ValueError(f"'{text}' is not in assets.ini {section} (neither as symbol nor as name).")


def file_error_text(error):
    """The error of a file of the user in plain words, without quoting its line (it could hold a key)."""
    if isinstance(error, UnicodeError):
        return 'the file is not saved as UTF-8 (in Notepad: Save as, Encoding "UTF-8")'
    source = os.path.basename(str(getattr(error, 'source', '') or 'the file'))
    if isinstance(error, configparser.MissingSectionHeaderError):
        return f"{source}, line {error.lineno}: above this line a heading in square brackets is missing"
    if isinstance(error, configparser.ParsingError):
        lines = ', '.join(str(number) for number, _line in error.errors[:5])
        return f"{source}, line {lines}: not in the form 'name = value'"
    if isinstance(error, configparser.DuplicateOptionError):
        return (f"{source}, line {error.lineno}: '{error.option}' stands twice in [{error.section}] (or the heading of the "
                f"second entry was deleted)")
    if isinstance(error, configparser.DuplicateSectionError):
        return f"{source}, line {error.lineno}: [{error.section}] stands twice"
    if isinstance(error, configparser.NoOptionError):
        return f"[{error.section}] {error.option} is missing"
    if isinstance(error, configparser.NoSectionError):
        return f"the section [{error.section}] is missing"
    return str(error)


# errors that CaSa never raises itself with a text for the user: a fault in the program, their text helps nobody in the chat
PROGRAM_ERRORS = (KeyError, IndexError, TypeError, AttributeError, ArithmeticError, NameError, AssertionError)


def chat_error_text(error, waits=''):
    """A caught error as text for the chat: the reason, what does not work meanwhile (waits) and, for a fault in the program
    itself, what to do instead of a Python error (the log has it with its traceback)."""
    if isinstance(error, PROGRAM_ERRORS):
        parts = ['an unexpected error in the program itself.', waits,
                 'What to do: try it again. If it comes back, /report makes a report with the details from the log.']
    else:
        parts = [file_error_text(error), waits]
    return '\n'.join(part for part in parts if part)


def unreadable_files(names=('config.ini', 'assets.ini', 'strategy.txt', 'events.ini', 'planalert.ini', 'transactions.csv',
                            'ai_prompt.txt', 'alarm_journal.csv', 'guide_journal.csv')):
    """The files of the user that are there but not saved as UTF-8 (a UnicodeDecodeError does not name its file)."""
    broken = []
    for name in names:
        try:
            with open(name, encoding='utf-8-sig') as file:
                file.read()
        except UnicodeError:
            broken.append(name)
        except OSError:
            continue
    return broken


class NotInAssets(ValueError):
    """A plan or a date whose asset is not in assets.ini (any more)."""


def entry_problem_text(problem, kind):
    """(title, text) for one plan (kind 'plan') or date (kind 'event') CaSa leaves out: what is wrong, what still works and
    what to do. problem: an entry of the list `problems` of read_plans / read_events."""
    word, file, command = {'plan': ('plan', PLAN_FILE, '/plan_alert'), 'event': ('date', 'events.ini', '/event_alert')}[kind]
    name = problem['name']
    if problem['missing']:
        reason = f"{name} has a {word} in {file}, but it is not in assets.ini."
        fix = f"add {name} again with /new_asset, or delete the {word} with {command}."
    else:
        reason = problem['text'] + ('' if problem['text'].endswith('.') else '.')
        fix = f"correct this entry in {file}, or delete it with {command}."
    return (f"{word.capitalize()} not checked: {name}",
            f"{reason}\nAll other {word}s are checked as usual.\nWhat to do: {fix}")


def read_events(path="events.ini", assets_path="assets.ini", problems=None):
    """Events from events.ini: name = symbol; DD/MM/YYYY; description.
    Type (crypto/stock) and name come from assets.ini. Missing file = no events.
    problems: a list; a faulty event (e.g. its asset was deleted from assets.ini) is then left out and described there
    instead of raising, so that it does not stop the others. 'done': its day is over."""
    config = configparser.ConfigParser(interpolation=None)
    if not config.read(path, encoding="utf-8-sig") or not config.has_section('events'):
        return []
    assets = read_assets(assets_path)
    events = []
    for key, value in config.items('events'):
        parts, date = [part.strip() for part in value.split(';', 2)], None
        try:
            if len(parts) < 2:
                raise ValueError(f"{path}, event '{key}': format is symbol; DD/MM/YYYY; description")
            symbol = parts[0].lower()
            try:
                date = datetime.strptime(parts[1].replace('.', '/'), '%d/%m/%Y').date()
            except ValueError:
                raise ValueError(f"{path}, event '{key}': invalid date '{parts[1]}' (format DD/MM/YYYY)") from None
            matches = [asset_type for asset_type in ('crypto', 'stock') if (asset_type, symbol) in assets]
            if len(matches) != 1:
                problem = 'not in assets.ini' if not matches else 'listed as crypto and stock in assets.ini'
                raise (ValueError if matches else NotInAssets)(f"{path}, event '{key}': {parts[0]} is {problem}.")
        except ValueError as error:
            if problems is None:
                raise
            problems.append({'key': key, 'name': parts[0] or key, 'text': str(error), 'date': date,
                             'missing': isinstance(error, NotInAssets),
                             'done': date is not None and date < datetime.now().date()})
            continue
        events.append({'key': key, 'symbol': symbol, 'type': matches[0], 'name': assets[(matches[0], symbol)],
                       'date': date, 'text': parts[2] if len(parts) > 2 else ''})
    return sorted(events, key=lambda event: event['date'])


def add_event(symbol, date_text, text, path="events.ini", assets_path="assets.ini"):
    """Append a new event at the end of events.ini (for /event_alert). Returns (key, asset name, date)."""
    symbol = symbol.strip().lower()
    assets = read_assets(assets_path)
    matches = [asset_type for asset_type in ('crypto', 'stock') if (asset_type, symbol) in assets]
    if len(matches) != 1:
        raise ValueError(f"{symbol} is {'not in assets.ini' if not matches else 'listed as crypto and stock in assets.ini'}.")
    try:
        date = datetime.strptime(date_text.strip().replace('.', '/'), '%d/%m/%Y').date()
    except ValueError:
        raise ValueError(f"Invalid date '{date_text}' (format DD/MM/YYYY).") from None
    if date < datetime.now().date():
        raise ValueError('The date is in the past.')
    text = ' '.join(text.split())   # no line breaks in the ini

    lines = []
    if os.path.exists(path):
        with open(path, encoding='utf-8-sig') as file:
            lines = file.read().splitlines()
    if not any(line.strip().lower() == '[events]' for line in lines):
        lines.append('[events]')
    existing = {line.split('=', 1)[0].strip().lower() for line in lines if '=' in line and not line.lstrip().startswith('#')}
    key = f"{symbol.replace('.', '_')}_{date:%Y%m%d}"
    number = 2
    while key in existing:   # name must be unique
        key = f"{symbol.replace('.', '_')}_{date:%Y%m%d}_{number}"
        number += 1
    stock_symbol = symbol.upper() if matches[0] == 'stock' else symbol
    lines.append(f"{key:<24} = {stock_symbol}; {date:%d/%m/%Y}; {text}".rstrip('; '))

    # Write a complete new file first, then replace it (as for assets.ini)
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=directory, suffix='.tmp', delete=False) as file:
            temp_path = file.name
            file.write('\n'.join(lines) + '\n')
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
    return key, assets[(matches[0], symbol)], date


_EVENT_DATE = re.compile(r'(?<![\d/.])(\d{1,2}[./]\d{1,2}[./]\d{4})(?![\d/.])')


def split_event_lines(text):
    """Text after the asset of /event_alert -> [(date text, description)]: one date or several (a dates block
    copied from a Guide answer). Every event starts at its date DD/MM/YYYY, so line breaks that got lost when
    copying do not matter; a description must not contain another full date."""
    text = ' '.join(text.replace('```', ' ').split())
    matches = list(_EVENT_DATE.finditer(text))
    if not matches or text[:matches[0].start()].strip(' -*•'):
        raise ValueError('Every event starts with its date DD/MM/YYYY.')
    events = []
    for number, match in enumerate(matches):
        end = matches[number + 1].start() if number + 1 < len(matches) else len(text)
        events.append((match.group(1), text[match.end():end].strip(' ;,-–*•')))
    return events


def _event_days(path):
    """(symbol, date) of every event in events.ini; lines that cannot be read are left out."""
    config = configparser.ConfigParser(interpolation=None)
    try:
        if not config.read(path, encoding="utf-8-sig") or not config.has_section('events'):
            return set()
    except configparser.Error:
        return set()
    days = set()
    for value in dict(config.items('events')).values():
        parts = [part.strip() for part in value.split(';', 2)]
        try:
            days.add((parts[0].lower(), datetime.strptime(parts[1].replace('.', '/'), '%d/%m/%Y').date()))
        except (IndexError, ValueError):
            continue
    return days


def add_events(symbol, items, path="events.ini", assets_path="assets.ini"):
    """Several events of one asset (from split_event_lines), each saved with add_event. A day that already has
    an event of this asset is skipped: one reminder with analysis per asset and day is enough.
    Returns [(date text, description, result)], result 'saved', 'already saved' or the error."""
    days = _event_days(path)
    results = []
    for date_text, text in items:
        try:
            date = datetime.strptime(date_text.replace('.', '/'), '%d/%m/%Y').date()
        except ValueError:
            results.append((date_text, text, "invalid date (format DD/MM/YYYY)"))
            continue
        if (symbol.lower(), date) in days:
            results.append((f"{date:%d/%m/%Y}", text, 'already saved'))
            continue
        try:
            add_event(symbol, date_text, text, path, assets_path)
        except ValueError as error:
            results.append((f"{date:%d/%m/%Y}", text, str(error).rstrip('.').lower()))
            continue
        days.add((symbol.lower(), date))
        results.append((f"{date:%d/%m/%Y}", text, 'saved'))
    return results


def reminder_time(path='config.ini'):
    """The time of the reminders (config.ini [schedule] event_reminder); the default when it cannot be read."""
    try:
        return read_schedule(path)['event_reminder']
    except (OSError, ValueError, configparser.Error):
        return SCHEDULE_DEFAULTS['event_reminder']


def events_saved_text(name, results):
    """Answer after saving several dates: one line per date with its result, then when the reminder comes."""
    lines = [f"Dates for {name}:"] + [f"{date} {text}: {result}".replace(' :', ':') for date, text, result in results]
    if any(result == 'saved' for _, _, result in results):
        lines.append(f'Reminder with daily analysis one day before each date at {reminder_time()}.')
    return '\n'.join(lines)


def _write_lines(path, lines):
    # Write a complete new file first, then replace it: a crash never leaves a half-written file
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=directory, suffix='.tmp', delete=False) as file:
            temp_path = file.name
            file.write('\n'.join(lines) + '\n')
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _delete_ini_entry(path, section_name, key, what):
    """Remove one entry (one line) from a section. Comments and all other entries stay as they are."""
    if not os.path.exists(path):
        raise ValueError(f"{path} not found.")
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    section, index = None, None
    for number, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped[1:-1].strip().lower()
            continue
        if section == section_name and '=' in line and not stripped.startswith(('#', ';')) \
                and line.split('=', 1)[0].strip().lower() == key.strip().lower():
            index = number
            break
    if index is None:
        raise ValueError(f"{what} '{key}' is not in {path} (already deleted?).")
    removed = lines.pop(index)
    _write_lines(path, lines)
    return removed


def delete_event(key, path="events.ini"):
    """Remove one event from events.ini (for /event_alert). Returns the removed line."""
    return _delete_ini_entry(path, 'events', key, 'Event')


# ── Plan alerts (planalert.ini, before 0.1.12 valuealert.ini) ──────────────
PLAN_FILE = 'planalert.ini'
PLAN_HEADER = """# CaSa trading plans: one plan per asset. CaSa watches the price and sends a message with chart.
#
# Example (prices in EUR):
# [NVDA]               symbol as in assets.ini
# buy-zone  = 100.00   at 100 € or lower I watch; after a "Turn up" message I decide whether to buy
# sell-zone = 120.00   at 120 € or higher I take partial profits
# stop-plan = 95.00    a daily close below 95 € ends the plan (may be the same as buy-zone)
# note      = Only watch for now. CaSa alerts after a turn up; you decide whether to buy.
#                      your plan in words (at most 160 characters), shown at the end of every message
# start, status        set by CaSa, do not change (a start in the future: the plan sleeps until that day,
#                      CaSa checks no price before it - set with "active-from" in a /plan_alert block)
#
# 5-year view (optional, also alone without prices; e.g. from the Guide):
# thesis-5y = Strong demand for chips for AI; buy in small steps every quarter.
#                      why you want to own it for five years (at most 200 characters)
# breaks-if = safety risk, growth below 0
#                      stocks: when CaSa says the reason no longer holds (from the yearly accounts):
#                      safety risk, growth below 0, profit lower third (comma-separated, may be empty)
# review    = 28/02/2027   CaSa reminds you on this day to review the plan, then every 3 months
# long-status          set by CaSa, do not change
#
# Fill in buy-zone or sell-zone, best all three: CaSa checks only the numbers, never the note.
#
# A fourth price, only in Telegram ("break-above = 58.60" in /plan_alert; kept next to this file, not in it):
#   the first daily close above it sends "Breakout" - your own level above the price, e.g. a resistance.
#
# Messages:
#   price at or below buy-zone   -> no message yet: CaSa notes it, the price may still fall
#   after the buy-zone: daily close above it again and the 12-day average rising -> "Turn up"
#   price at or above sell-zone  -> "Sell zone reached" (only when you hold it); below your average
#                                   cost "Partial sale", because it would be a loss
#   daily close below stop-plan  -> "Ended before buying" (not held) or "Exit" (held); the plan ends
# Buy-zone and sell-zone: checked every hour (stocks Monday to Friday from 08:00), at most one message a day;
# "Turn up": checked with the finished daily closing prices.
# Stop-plan: checked with the finished daily closing prices since the start of the plan.
# In Telegram: /plan_alert shows, adds and deletes plans."""
PLAN_KEYS = ('buy-zone', 'sell-zone', 'stop-plan', 'note', 'start', 'status', 'thesis-5y', 'breaks-if', 'review',
             'long-status')
LONG_TERM_KEYS = ('thesis-5y', 'breaks-if', 'review', 'long-status')
# conditions of the 5-year view that CaSa can check itself (stocks, from func.quality figures)
LONG_TERM_BREAKS = ('safety risk', 'growth below 0', 'profit lower third')
REVIEW_DAYS = 91   # the 5-year view is reviewed about every 3 months (after the quarterly results)
OLD_PLAN_KEYS = ('support', 'max_entry', 'target', 'stop')   # up to 0.1.13: converted at the start
PLAN_STATUS = ('waiting', 'buy_zone', 'turn_up', 'target', 'ended')


def parse_price(text):
    """'320.82', '320,82', '€320.82' or '1.234,50' -> float."""
    cleaned = text.strip().replace('€', '').replace('EUR', '').strip()
    if ',' in cleaned and '.' in cleaned:   # 1.234,50 or 1,234.50
        cleaned = cleaned.replace('.', '').replace(',', '.') if cleaned.rfind(',') > cleaned.rfind('.') else cleaned.replace(',', '')
    else:
        cleaned = cleaned.replace(',', '.')
    try:
        price = float(cleaned)
    except ValueError:
        raise ValueError(f"Invalid price '{text}' (e.g. 320.82).") from None
    if not math.isfinite(price) or price <= 0:
        raise ValueError('The price must be greater than 0.')
    return price


def parse_percent(text):
    """'2', '2 %', '2,5%' -> float between 0 and 50."""
    cleaned = str(text).strip().replace('%', '').replace(',', '.').strip()
    try:
        value = float(cleaned)
    except ValueError:
        raise ValueError(f"Invalid percentage '{text}' (e.g. 2).") from None
    if not math.isfinite(value) or not 0 <= value <= 50:
        raise ValueError('max_entry must be between 0 and 50 (%).')
    return value


def _asset_type(symbol, assets, path):
    matches = [asset_type for asset_type in ('crypto', 'stock') if (asset_type, symbol) in assets]
    if len(matches) != 1:
        problem = 'not in assets.ini' if not matches else 'listed as crypto and stock in assets.ini'
        raise (ValueError if matches else NotInAssets)(f"{path}: {symbol} is {problem}.")
    return matches[0]


def parse_breaks(text):
    """'safety risk, growth below 0' -> ['safety risk', 'growth below 0']; ValueError for an unknown one."""
    breaks = [' '.join(part.lower().split()) for part in str(text or '').split(',') if part.strip()]
    unknown = [part for part in breaks if part not in LONG_TERM_BREAKS]
    if unknown:
        raise ValueError(f"unknown breaks-if '{', '.join(unknown)}' (allowed: {', '.join(LONG_TERM_BREAKS)})")
    return breaks


def parse_active_from(text, today=None):
    """'11/03/2027' (also 11.03.2027) of the line active-from of a plan block -> date; None when empty, a
    placeholder or not in the future (the plan is then active at once). ValueError for anything else."""
    cleaned = str(text or '').strip().strip('<>- ')
    if not cleaned or not cleaned[0].isdigit():
        return None
    try:
        day = datetime.strptime(cleaned.replace('.', '/'), '%d/%m/%Y').date()
    except ValueError:
        raise ValueError(f"Invalid date '{cleaned}' for active-from (format DD/MM/YYYY).") from None
    return day if day > (today or datetime.now().date()) else None


def plan_sleeping(plan, today=None):
    """A plan sleeps while its start lies in the future (saved with active-from): CaSa checks none of its three
    prices and sends no message; daily closes and visits of the buy-zone before the start never count."""
    start = (plan or {}).get('start')
    return (start is not None and (plan or {}).get('status') != 'ended'
            and start > (today or datetime.now().date()))


def plan_sleep_text(plan, today=None):
    """'sleeps until 11/03/2027' for a sleeping plan, else ''."""
    return f"sleeps until {plan['start']:%d/%m/%Y}" if plan_sleeping(plan, today) else ''


def check_active_from(asset_type, symbol, support, active_from, transactions_path='transactions.csv'):
    """A plan may only sleep when it is a purchase plan for an asset you do not hold: with holdings stop-plan is
    the exit of the position, and a sleeping exit would watch nothing. ValueError with the reason."""
    if active_from is None:
        return
    if support is None:
        raise ValueError('active-from needs a buy-zone: only a purchase plan can sleep.')
    if (asset_type, symbol.lower()) in held_assets(read_transactions(transactions_path)):
        raise ValueError('active-from is not possible while you hold this asset: stop-plan is the exit of your '
                         'position and must be watched from today. Send the plan without active-from.')


def check_break_above(support, max_entry, target, stop, break_above, price=None):
    """break-above (None = not used): the level a daily close has to rise above ("Breakout"). It needs a stop-plan
    below it - without a level that says when the idea has failed there is no plan -, lies above the buy-zone,
    below the sell-zone and above today's price (price, when known). ValueError with the reason."""
    if break_above is None:
        return
    if stop is None:
        raise ValueError('break-above needs a stop-plan below it.')
    if stop >= break_above:
        raise ValueError('The stop-plan must be below break-above.')
    if support is not None and break_above <= support * (1 + (max_entry or 0) / 100):
        raise ValueError('break-above must be above the buy-zone.')
    if target is not None and break_above >= target:
        raise ValueError('break-above must be below the sell-zone.')
    if price and price >= break_above:
        raise ValueError(f"The price ({func.format_euro(price)}) is already at or above break-above "
                         f"({func.format_euro(break_above)}): there is no breakout left to wait for.")


def check_plan(support, max_entry, target, stop, long_term=False):
    """Plausibility of the four plan numbers (None = not used). ValueError with the reason.
    long_term: the plan has a 5-year view, prices may then be missing."""
    if support is None and target is None and stop is None and long_term:
        return
    if support is None and target is None:
        raise ValueError('A plan needs a buy-zone or a sell-zone.')
    if support is not None and target is not None and target <= support * (1 + max_entry / 100):
        raise ValueError('The sell-zone must be above the buy-zone.')
    if stop is not None and target is not None and stop >= target:
        raise ValueError('The stop-plan must be below the sell-zone.')
    if stop is not None and support is not None and stop > support * (1 + max_entry / 100):
        raise ValueError('The stop-plan must not be above the buy-zone.')


def read_plans(path=PLAN_FILE, assets_path="assets.ini", problems=None):
    """Plans from planalert.ini, one per asset. Type (crypto/stock) and name come from assets.ini.
    Missing file = no plans.
    problems: a list; a faulty plan (e.g. its asset was deleted from assets.ini) is then left out and described there
    instead of raising: it must not stop the check of all other plans and their stops. 'done': the plan had ended."""
    config = configparser.ConfigParser(interpolation=None)
    if not config.read(path, encoding="utf-8-sig"):
        return []
    assets = read_assets(assets_path)
    plans = []
    for section in config.sections():
        symbol = section.strip().lower()
        values = config[section]
        try:
            asset_type = _asset_type(symbol, assets, path)
            unknown = [key for key in values if key not in PLAN_KEYS + OLD_PLAN_KEYS]
            if unknown:
                raise ValueError(f"unknown setting {', '.join(unknown)}")
            number = lambda key: parse_price(values[key]) if values.get(key, '').strip() else None
            # in the program: support = buy-zone (buy at or below it), target = sell-zone, stop = stop-plan
            support, target, stop = number('buy-zone'), number('sell-zone'), number('stop-plan')
            if any(key in values for key in OLD_PLAN_KEYS):   # 0.1.13: support + max_entry % = buy-zone
                old_support = number('support')
                old_max = parse_percent(values.get('max_entry', '').strip() or '0')
                support = support or (old_support * (1 + old_max / 100) if old_support else None)
                target, stop = target or number('target'), stop or number('stop')
            max_entry = 0.0
            thesis = ' '.join(values.get('thesis-5y', '').split())
            breaks = parse_breaks(values.get('breaks-if', ''))
            review = values.get('review', '').strip()
            review = datetime.strptime(review, '%d/%m/%Y').date() if review else None
            check_plan(support, max_entry, target, stop, long_term=bool(thesis))
            start = values.get('start', '').strip()
            start = datetime.strptime(start, '%d/%m/%Y').date() if start else None
            status_text = ' '.join(values.get('status', '').split()) or 'waiting'
            status = status_text.split()[0].rstrip(':').lower()
            if status not in PLAN_STATUS:
                raise ValueError(f"unknown status '{status}'")
        except ValueError as error:
            if problems is None:
                raise ValueError(f"{path}, plan [{section}]: {error}") from None
            problems.append({'key': section, 'name': section.strip(), 'text': f"{path}, plan [{section}]: {error}",
                             'missing': isinstance(error, NotInAssets),
                             'done': values.get('status', '').strip().lower().startswith('ended')})
            continue
        plans.append({'key': section, 'symbol': symbol, 'type': asset_type, 'name': assets[(asset_type, symbol)],
                      'support': support, 'max_entry': max_entry, 'target': target, 'stop': stop,
                      'note': ' '.join(values.get('note', '').split()), 'start': start,
                      'status': status, 'status_text': status_text, 'thesis': thesis, 'breaks': breaks,
                      'review': review, 'long_status': ' '.join(values.get('long-status', '').split())})
    meta = read_plan_meta(_plan_meta_path(path))
    for plan in plans:   # what CaSa keeps next to the plan, only while it belongs to these prices
        entry = meta.get(plan['symbol'], {})
        own = entry if entry.get('prices') == _plan_prices(plan) else {}
        plan.update(ref_price=own.get('ref_price'), ref_time=own.get('ref_time', ''),
                    wake=bool(own.get('wake')),   # saved with active-from: the message "Plan active" is still due
                    # break-above: the level of the message "Breakout"; break_done: it was sent (or passed asleep)
                    break_above=own.get('break_above') if isinstance(own.get('break_above'), (int, float)) else None,
                    break_done=bool(own.get('break_done')),
                    last_alert=own.get('last_alert', ''), rating=own.get('rating', ''),
                    alerts=[alert for alert in own.get('alerts', []) if isinstance(alert, dict)],
                    previous=entry.get('previous'))
    return sorted(plans, key=lambda plan: plan['name'].lower())


# What CaSa keeps next to a plan for the Guide's follow-up: the price and time of its first check, its last
# message, and the prices of the plan it replaced. In its own file, never in planalert.ini: CaSa up to 0.1.35
# refuses a plan with a line it does not know, and after a step back to it the plans must still be read.
PLAN_META_FILE = 'plan_meta.json'


def _plan_meta_path(path=PLAN_FILE):
    return os.path.join(os.path.dirname(path), PLAN_META_FILE)


def _plan_prices(plan):
    """The three prices of a plan as a list (buy-zone as its upper end): what a meta entry belongs to."""
    top = None if plan.get('support') is None else plan['support'] * (1 + (plan.get('max_entry') or 0) / 100)
    return [None if value is None else round(float(value), 6) for value in (top, plan.get('target'), plan.get('stop'))]


def read_plan_meta(path=PLAN_META_FILE):
    """plan_meta.json as {symbol: entry}; {} when it is missing or damaged (it only holds extras)."""
    try:
        with open(path, encoding='utf-8') as file:
            data = json.load(file)
        return {key: entry for key, entry in data.items() if isinstance(entry, dict)} if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_plan_meta(meta, path):
    _write_text(path, json.dumps(meta, indent=1, ensure_ascii=False))   # never half-written (power cut on the Pi)


def set_plan_meta(plan, path=PLAN_FILE, **values):
    """Keep values for a plan (ref_price, ref_time, last_alert, rating). An entry that belongs to other prices
    (the plan was changed by hand) starts again; the plan before it stays."""
    meta_path = _plan_meta_path(path)
    meta = read_plan_meta(meta_path)
    entry = meta.get(plan['symbol'], {})
    if entry.get('prices') != _plan_prices(plan):
        entry = {key: entry[key] for key in ('previous',) if key in entry}
        entry['prices'] = _plan_prices(plan)
    entry.update(values)
    meta[plan['symbol']] = entry
    _write_plan_meta(meta, meta_path)


def plan_zone_top(plan):
    """Upper end of the buy zone (support + max_entry %), None without support."""
    return None if plan['support'] is None else plan['support'] * (1 + plan['max_entry'] / 100)


def plan_zone_text(plan):
    """'at or below 320.82 €': the buy-zone of a plan."""
    return f"at or below {func.format_euro(plan_zone_top(plan))}"


def plan_text(plan):
    """One line with the plan numbers, e.g. 'buy-zone ≤ 100.00 € · sell-zone ≥ 120.00 € · stop-plan < 95.00 €
    (daily close)'."""
    parts = []
    if plan['support'] is not None:
        parts.append(f"buy-zone ≤ {func.format_euro(plan_zone_top(plan))}")
    if plan['target'] is not None:
        parts.append(f"sell-zone ≥ {func.format_euro(plan['target'])}")
    if plan.get('break_above') is not None:
        parts.append(f"break-above > {func.format_euro(plan['break_above'])} (daily close)")
    if plan['stop'] is not None:
        parts.append(f"stop-plan < {func.format_euro(plan['stop'])} (daily close)")
    return ' · '.join(parts)


def plan_changes(old, new):
    """What a new plan would change in the plan it replaces: lines such as 'stop-plan: 95.00 € → 101.00 €',
    [] when nothing changes. A new plan without a 5-year view keeps the old one (see add_plan)."""
    euro = lambda value: 'none' if value is None else func.format_euro(value)
    same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 0.005)
    top = lambda plan: None if plan.get('support') is None else plan['support'] * (1 + (plan.get('max_entry') or 0) / 100)
    lines = [f"{label}: {euro(before)} → {euro(after)}"
             for label, before, after in (('buy-zone', top(old), top(new)),
                                          ('sell-zone', old.get('target'), new.get('target')),
                                          ('stop-plan', old.get('stop'), new.get('stop')),
                                          ('break-above', old.get('break_above'), new.get('break_above')))
             if not same(before, after)]
    # the day a sleeping plan becomes active (new: 'active_from' of the block; old: its start in the future)
    day = lambda value: 'none (active at once)' if value is None else f"{value:%d/%m/%Y}"
    sleeps_until = old.get('start') if plan_sleeping(old) else None
    if sleeps_until != new.get('active_from'):
        lines.append(f"active-from: {day(sleeps_until)} → {day(new.get('active_from'))}")
    words = lambda text: ' '.join((text or '').split())
    if words(old.get('note')) != words(new.get('note')):
        lines.append(f"note: {words(old.get('note')) or 'none'} → {words(new.get('note')) or 'none'}")
    if words(new.get('thesis')) and words(new.get('thesis')) != words(old.get('thesis')):
        lines.append(f"5-year reason: {words(old.get('thesis')) or 'none'} → {words(new.get('thesis'))}")
    if words(new.get('thesis')) and list(new.get('breaks') or ()) != list(old.get('breaks') or ()):
        lines.append(f"breaks if: {', '.join(old.get('breaks') or ()) or 'none'} → "
                     f"{', '.join(new.get('breaks') or ()) or 'none'}")
    return lines


def plan_signature(plan):
    """What identifies the saved plan of an asset (None without one): a Guide answer may only replace the plan
    it was written for. The status is left out: CaSa changes it by itself."""
    if plan is None:
        return None
    return (plan.get('support'), plan.get('target'), plan.get('stop'), plan.get('note'), plan.get('start'),
            plan.get('thesis'), plan.get('break_above'))


def plan_long_text(plan):
    """The 5-year view in one line, '' without it: '5 years: <thesis> · breaks if: ... · review 28/02/2027'."""
    if not plan.get('thesis'):
        return ''
    parts = [f"5 years: {plan['thesis']}"]
    if plan.get('breaks'):
        parts.append(f"breaks if: {', '.join(plan['breaks'])}")
    if plan.get('review'):
        parts.append(f"review {plan['review']:%d/%m/%Y}")
    if plan.get('long_status', '').startswith('broken'):
        parts.append(f"⚠ {plan['long_status']}")
    return ' · '.join(parts)


def _plan_sections(lines):
    """{symbol lower: (line of [SYMBOL], line after the section)} for every section in the file lines."""
    starts = [(index, line.strip()[1:-1].strip().lower()) for index, line in enumerate(lines)
              if line.strip().startswith('[') and line.strip().endswith(']')]
    ends = [index for index, _ in starts[1:]] + [len(lines)]
    return {symbol: (start, end) for (start, symbol), end in zip(starts, ends)}


def _plan_number(number):
    return '' if number is None else f"{number:.2f}" if number >= 1 else f"{number:.6g}"


def plan_lines(shown_symbol, support, max_entry, target, stop, note, start, status='waiting', thesis='',
               breaks=(), review=None, long_status=''):
    """Lines of one plan in planalert.ini; support + max_entry % is written as buy-zone (its upper end).
    With a thesis also the 5-year view (thesis-5y, breaks-if, review; review default: in 3 months)."""
    buy_zone = None if support is None else support * (1 + (max_entry or 0) / 100)
    lines = [f"[{shown_symbol}]",
             f"buy-zone  = {_plan_number(buy_zone)}",
             f"sell-zone = {_plan_number(target)}",
             f"stop-plan = {_plan_number(stop)}",
             f"note      = {' '.join(note.split())}",
             f"start     = {start:%d/%m/%Y}",
             f"status    = {status}"]
    if thesis:
        review = review or start + timedelta(days=REVIEW_DAYS)
        lines += [f"thesis-5y = {' '.join(thesis.split())}",
                  f"breaks-if = {', '.join(breaks or ())}",
                  f"review    = {review:%d/%m/%Y}"]
        if long_status:
            lines.append(f"long-status = {long_status}")
    return lines


def add_plan(symbol, support, max_entry, target, stop, note, path=PLAN_FILE, assets_path="assets.ini", today=None,
             thesis=None, breaks=None, ref_price=None, rating=None, active_from=None, break_above=None):
    """Save a plan (for /plan_alert); an existing plan of the same asset is replaced.
    thesis/breaks: the 5-year view; None keeps the 5-year view of the plan that is replaced (a new 3-month plan
    from /plan_alert does not delete it). The file is created with explanations if missing.
    active_from: a day in the future - the plan sleeps until then (its start is that day, so no daily close and
    no visit of the buy-zone before it counts); only for a purchase plan of an asset you do not hold.
    break_above: the first daily close above this price sends "Breakout"; kept in plan_meta.json, because CaSa
    up to 0.1.39 refuses a planalert.ini with a line it does not know.
    Returns (asset name, asset type, replaced)."""
    symbol = symbol.strip().lower()
    assets = read_assets(assets_path)
    asset_type = _asset_type(symbol, assets, path)
    check_plan(support, max_entry, target, stop, long_term=bool(thesis))
    check_break_above(support, max_entry, target, stop, break_above)
    if active_from is not None and active_from <= (today or datetime.now().date()):
        active_from = None
    check_active_from(asset_type, symbol, support, active_from,
                      os.path.join(os.path.dirname(os.path.abspath(path)), 'transactions.csv'))
    lines = []
    if os.path.exists(path):
        with open(path, encoding='utf-8-sig') as file:
            lines = file.read().splitlines()
    if not lines:
        lines = PLAN_HEADER.splitlines()
    shown_symbol = symbol.upper() if asset_type == 'stock' else symbol
    sections = _plan_sections(lines)
    today = today or datetime.now().date()
    review, long_status = None, ''
    if thesis is None and symbol in sections:   # keep the 5-year view of the old plan
        start, end = sections[symbol]
        old = {line.split('=', 1)[0].strip().lower(): ' '.join(line.split('=', 1)[1].split())
               for line in lines[start + 1:end] if '=' in line}
        thesis, breaks = old.get('thesis-5y', ''), parse_breaks(old.get('breaks-if', ''))
        review = datetime.strptime(old['review'], '%d/%m/%Y').date() if old.get('review') else None
        long_status = old.get('long-status', '')
    new = plan_lines(shown_symbol, support, max_entry, target, stop, note, active_from or today, thesis=thesis or '',
                     breaks=breaks or (), review=review or (today + timedelta(days=REVIEW_DAYS) if thesis else None),
                     long_status=long_status)
    replaced = symbol in sections
    if replaced:
        start, end = sections[symbol]
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        lines[start:end] = new
    else:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + new
    try:   # the plan that is replaced stays for the Guide's comparison (extras: must never stop the saving)
        before = next((plan for plan in read_plans(path, assets_path, problems=[]) if plan['symbol'] == symbol), None)
    except (OSError, ValueError, configparser.Error):
        before = None
    _write_lines(path, lines)
    try:
        meta_path = _plan_meta_path(path)
        meta = read_plan_meta(meta_path)
        new_plan = {'support': support, 'max_entry': max_entry, 'target': target, 'stop': stop}
        entry = {'prices': _plan_prices(new_plan)}
        if ref_price:
            entry.update(ref_price=float(ref_price), ref_time=f"{datetime.now():%d/%m/%Y %H:%M}")
        if rating:
            entry['rating'] = rating
        if break_above is not None:
            entry['break_above'] = float(break_above)
        if active_from is not None:
            # wake: the message "Plan active" on its first day; split_until: a stock split while the plan sleeps
            # is counted from the day it was saved (a sleeping plan has no first check)
            entry.update(wake=True, saved=f"{today:%d/%m/%Y}", split_until=f"{today:%d/%m/%Y}")
        if before is not None:
            entry['previous'] = {'text': plan_text(before), 'start': f"{before['start']:%d/%m/%Y}" if before['start'] else '',
                                 'status': before['status_text'], 'ref_price': before.get('ref_price'),
                                 'ref_time': before.get('ref_time', ''), 'replaced': f"{today:%d/%m/%Y}"}
        if entry != {'prices': entry['prices']} or symbol in meta:
            meta[symbol] = entry
            _write_plan_meta(meta, meta_path)
    except (OSError, ValueError, TypeError):
        pass
    return assets[(asset_type, symbol)], asset_type, replaced


def parse_plan_block(block):
    """'support = 312.15' ... lines of a planalert block -> dict for add_plan. ValueError if unusable."""
    if not block.strip():
        raise ValueError('the answer contains no planalert block.')
    values = {}
    for line in block.splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            values[key.strip().lower()] = value.strip()
    price = lambda key: parse_price(values[key]) if values.get(key, '').strip('<>- ') else None
    # buy-zone/sell-zone/stop-plan; the old names (support + max_entry %, target, stop) are still understood
    support = price('buy-zone')
    if support is None and price('support') is not None:
        support = price('support') * (1 + parse_percent(values.get('max_entry', '').strip() or '0') / 100)
    plan = {'support': support, 'target': price('sell-zone') or price('target'),
            'stop': price('stop-plan') or price('stop'), 'max_entry': 0.0,
            'note': ' '.join(values.get('note', '').split()),
            # 5-year view (optional): the reason to own it and the conditions CaSa can check
            'thesis': ' '.join(values.get('thesis-5y', '').split()),
            'breaks': parse_breaks(values.get('breaks-if', '')),
            # the Guide's opportunity rating for this plan (optional; an unknown word is left out)
            'rating': guide_rating(f"Opportunity: {values.get('rating', '')}") or '',
            # optional: the plan sleeps until this day (None: active at once)
            'active_from': parse_active_from(values.get('active-from', '')),
            # optional: the level of the message "Breakout" (a daily close above it)
            'break_above': price('break-above')}
    check_plan(plan['support'], plan['max_entry'], plan['target'], plan['stop'], long_term=bool(plan['thesis']))
    check_break_above(plan['support'], plan['max_entry'], plan['target'], plan['stop'], plan['break_above'])
    return plan


_PLAN_BLOCK_KEY = re.compile(r'(?<![\w-])(buy-zone|sell-zone|stop-plan|break-above|note|thesis-5y|breaks-if|rating|active-from)\s*=',
                             re.IGNORECASE)


def split_plan_command(text):
    """'/plan_alert TT' followed by the lines of a plan block (copied from an AI answer) -> (words of the asset,
    block for parse_plan_block); None for the short form with prices only. Line breaks that got lost when
    copying do not matter: every value starts at its name."""
    if not re.search(r'(?<![\w-])(buy-zone|sell-zone|stop-plan|thesis-5y)\s*=', text, re.IGNORECASE):
        return None
    text = ' '.join(text.replace('```', ' ').split())
    start = _PLAN_BLOCK_KEY.search(text).start()
    block = _PLAN_BLOCK_KEY.sub(lambda match: f"\n{match.group(1).lower()} =", text[start:])
    return text[:start].split()[1:], block.strip()


def delete_plan(symbol, path=PLAN_FILE):
    """Remove the plan of one asset (whole section). Returns the removed lines."""
    if not os.path.exists(path):
        raise ValueError(f"{path} not found.")
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    sections = _plan_sections(lines)
    if symbol.lower() not in sections:
        raise ValueError(f"Plan '{symbol}' is not in {path} (already deleted?).")
    start, end = sections[symbol.lower()]
    while start > 0 and not lines[start - 1].strip():   # also the empty line before it
        start -= 1
    removed = lines[start:end]
    del lines[start:end]
    _write_lines(path, lines)
    meta = read_plan_meta(_plan_meta_path(path))
    if meta.pop(symbol.strip().lower(), None) is not None:   # the extras of the plan go with it
        _write_plan_meta(meta, _plan_meta_path(path))
    return removed


def set_plan_value(symbol, key, value, path=PLAN_FILE):
    """Write one line of a plan (e.g. status = buy_zone, status = 'ended DD/MM/YYYY: reason', start = ...)."""
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    sections = _plan_sections(lines)
    if symbol.lower() not in sections:
        raise ValueError(f"Plan '{symbol}' is not in {path} (deleted?).")
    start, end = sections[symbol.lower()]
    line = f"{key:<9} = {' '.join(str(value).split())}"
    for index in range(start + 1, end):
        if '=' in lines[index] and lines[index].split('=', 1)[0].strip().lower() == key:
            lines[index] = line
            break
    else:
        insert = end
        while insert > start + 1 and not lines[insert - 1].strip():
            insert -= 1
        lines.insert(insert, line)
    _write_lines(path, lines)


def plan_step_done(step):
    """[plan, name, value]: does the plan stand like that? For a message prepared before the plan was marked (func.outbox_recover).
    Files that cannot be read: True, a message too many is better than none."""
    try:
        symbol, name, value = step
        if name in ('wake', 'break_done'):   # plan_meta.json
            return any(plan['key'].lower() == symbol.lower() and plan.get(name) == value for plan in read_plans(problems=[]))
        with open(PLAN_FILE, encoding='utf-8-sig') as file:
            lines = file.read().splitlines()
        start, end = _plan_sections(lines).get(symbol.lower(), (0, 0))
        found = [line.split('=', 1)[1] for line in lines[start:end]
                 if '=' in line and line.split('=', 1)[0].strip().lower() == name]
        return bool(found) and ' '.join(found[0].split()) == ' '.join(str(value).split())
    except (OSError, ValueError, TypeError, AttributeError, KeyError, configparser.Error) as error:
        func.log_print(f"{PLAN_FILE} not read, the prepared message is sent: {error}", 'WARN')
        return True


def convert_value_alerts(old_path='valuealert.ini', path=PLAN_FILE, today=None):
    """Up to 0.1.11 the price alerts were in valuealert.ini. At the start they become plans in planalert.ini:
    'below' = support (buy zone only at or below it, max_entry 0), 'above' = target; notes are kept.
    valuealert.ini is renamed to valuealert.old.ini. Returns a list of what was done."""
    if not os.path.exists(old_path) or os.path.exists(path):
        return []
    config = configparser.ConfigParser(interpolation=None)
    config.read(old_path, encoding='utf-8-sig')
    plans = {}   # symbol as written -> values
    if config.has_section('alerts'):
        for key, value in config.items('alerts'):
            parts = [part.strip() for part in value.split(';', 3)]
            if len(parts) < 3 or parts[1].lower() not in ('below', 'above') or not parts[0]:
                continue
            try:
                price = parse_price(parts[2])
            except ValueError:
                continue
            plan = plans.setdefault(parts[0], {'support': None, 'target': None, 'notes': []})
            field_name = 'support' if parts[1].lower() == 'below' else 'target'
            if plan[field_name] is None:
                plan[field_name] = price
            else:   # second alert of the same kind: keep it as text
                plan['notes'].append(f"also {parts[1].lower()} {price:.2f}")
            if len(parts) > 3 and parts[3]:
                plan['notes'].append(parts[3])
    lines = PLAN_HEADER.splitlines()
    for symbol, plan in plans.items():
        support, target = plan['support'], plan['target']
        if support is not None and target is not None and target <= support:
            plan['notes'].insert(0, f"(old alert above {target:.2f})")
            target = None
        lines += [''] + plan_lines(symbol, support, 0, target, None, ' | '.join(plan['notes']),
                                    today or datetime.now().date())
    _write_lines(path, lines)
    os.replace(old_path, os.path.join(os.path.dirname(old_path), 'valuealert.old.ini'))
    return [f"valuealert.ini converted to planalert.ini ({len(plans)} plans), old file kept as valuealert.old.ini"]


def set_alarm(symbol, asset_type, active, path="assets.ini"):
    """Switches the alarms of an asset in assets.ini on or off. Only this line is rewritten (in the current
    format); comments, alignment and the other lines stay."""
    sections = ('crypto',) if asset_type == 'crypto' else STOCK_SECTIONS
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    section = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped[1:-1].strip().lower()
            continue
        if section not in sections or stripped.startswith(('#', ';')) or '=' not in line:
            continue
        key, value = line.split('=', 1)
        if key.strip().lower() != symbol.lower():
            continue
        name, _alarms, benchmark, target = asset_fields(symbol, value)
        if target and asset_type != 'crypto':   # an old line with a target weight: it moves to strategy.txt
            set_target(symbol, asset_type, _target_weight(symbol, target))
        lines[index] = f"{key}= {asset_value(name or key.strip(), active, benchmark)}"   # crypto: Binance pair
        _write_lines(path, lines)
        return
    raise ValueError(f"{symbol} is not in {path} in section [{' or '.join(sections)}].")


ASSETS_HEADER = [
    '# CaSa assets: all stocks, ETFs, commodities and cryptocurrencies known to the program (transactions: transactions.csv)',
    '#',
    '# Format: symbol = Name; on|off; comparison index',
    '#   on   = in the alarm analysis (hourly/daily), also when you do not hold it (also /smart_alert in Telegram)',
    '#   off  = only /analyse and the AI prompt; assets you hold are analysed anyway',
    '#   comparison index = not for crypto, optional: the market it is compared with (e.g. DAX, MDAX, S&P 500,',
    '#          MSCI World or a Yahoo symbol such as ^NDX); empty: CaSa chooses',
    '#   # at the start of a line hides the asset completely. Names up to 15 characters fit the tables.',
    '# Target weights and your own strategy for the AI: strategy.txt (or /strategy in Telegram).',
    '#',
    '# How many with "on"? The free data sources limit the requests:',
    '# - Crypto (CoinGecko): about 8, with your own key in config.ini about 12 (about 26 requests per coin a day).',
    '# - Stocks, ETFs and commodities (Yahoo): 30-40; the real limit is the number of messages.',
    '# - Stocks: preferably the home exchange with the most trading (e.g. NVDA, RHM.DE); EUR listings need no',
    '#   exchange rate.',
]
# ── Folder of the user's files ───────────────────────────────────────────────
DATA_DIR = 'data'   # the user's files, apart from the program files (an update never touches this folder)
# Up to 0.1.18 in the program folder. Also their copies (.bak) and the charts (plots) move.
USER_FILES = ('config.ini', 'assets.ini', 'strategy.txt', 'events.ini', 'planalert.ini', 'valuealert.ini',
              'valuealert.old.ini', 'transactions.csv', 'alarm_journal.csv', 'guide_journal.csv', 'plan_meta.json',
              'strategy_fit.json', 'situations.csv', 'ai_prompt.txt', 'ai_prompt.old.txt', 'logfile.txt', 'logfile.old.txt', 'update_done.txt',
              'fundamentals_cache.json', 'daily_results.pkl', 'plots')


def _user_files(folder):
    """Names of the user's files in folder, with their copies (e.g. assets.ini.bak). Without case: Windows
    opens Assets.ini for assets.ini."""
    return [name for name in sorted(os.listdir(folder))
            if any(name.lower() == base or name.lower().startswith(base + '.bak') for base in USER_FILES)]


def move_to_data_folder(folder):
    """Up to 0.1.18 the user's files were in the program folder: they move unchanged to its folder data
    (created if missing). Also later: a file put there by hand or by an old setup wizard moves at the start.
    A file that is already in data is not replaced: both stay, CaSa uses the one in data (the start message and
    /status name the other one, doubled_user_files). A file that cannot be moved (e.g. open in Excel on Windows)
    is copied, the old one stays. Returns the names moved or copied."""
    data = os.path.join(folder, DATA_DIR)
    os.makedirs(data, exist_ok=True)
    moved = []
    for name in _user_files(folder):
        source, target = os.path.join(folder, name), os.path.join(data, name)
        if os.path.exists(target):
            continue
        try:
            os.replace(source, target)
        except OSError:
            if os.path.isdir(source):
                continue
            try:
                shutil.copy2(source, target)
            except OSError:
                continue
        moved.append(name)
    return moved


def doubled_user_files(folder):
    """The user's files that are in the program folder and in data: CaSa uses the one in data."""
    return [name for name in _user_files(folder) if os.path.exists(os.path.join(folder, DATA_DIR, name))]


OLD_ASSETS_FORMAT_WORD = 'crypto|stock'   # in the explanation at the top of assets.ini up to 0.1.15


def update_assets_format(path="assets.ini", strategy_path=STRATEGY_FILE):
    """Up to 0.1.15 a line was 'symbol = Name; stock; 0|1|2; currency; index; target'. It becomes
    'symbol = Name; on|off; index' (the type is the section, the currency came from Yahoo anyway); target
    weights (2) move to strategy.txt [targets]; the long explanation at the top becomes the short one. Hidden
    lines (# at the start) are converted too. The old file is kept as assets.ini.bak. Returns the changes."""
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip().startswith('[')), len(lines))
    old_head = any(OLD_ASSETS_FORMAT_WORD in line for line in lines[:first] if line.lstrip().startswith('#'))
    out, targets, notes, converted, section = [], {}, [], 0, None
    for line in lines[first:]:
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped[1:-1].strip().lower()
            out.append(line)
            continue
        hidden = re.match(r'(\s*[#;]\s*)(.*)', line)
        prefix, body = (hidden.group(1), hidden.group(2)) if hidden else ('', line)
        key, separator, value = body.partition('=')
        old = (separator and section in ('crypto',) + STOCK_SECTIONS and len(value.split(';')) > 1
               and value.split(';')[1].strip().lower() in ASSET_TYPE_WORDS)
        if not old:
            out.append(line)
            continue
        try:
            name, alarms, benchmark, target = asset_fields(key.strip(), value)
        except ValueError:   # an invalid old flag: the line stays, read_assets reports it
            out.append(line)
            continue
        out.append(f"{prefix}{key}= {asset_value(name, alarms, '' if section == 'crypto' else benchmark)}")
        converted += 1
        if target is not None and not hidden:
            if section == 'crypto':
                notes.append(f"assets.ini: target weight of {key.strip()} dropped (only for stocks and ETFs)")
                continue
            try:
                targets[key.strip()] = _target_weight(key.strip(), target)
            except ValueError as error:
                notes.append(f"assets.ini: {error} - not moved to {strategy_path}")
    if not converted and not old_head:
        return []
    with open(path, 'rb') as source, open(path + '.bak', 'wb') as backup:   # an exact copy
        backup.write(source.read())
    head = ASSETS_HEADER + [''] if old_head else lines[:first]
    _write_lines(path, head + out)
    for symbol, weight in targets.items():
        set_target(symbol, 'stock', weight, strategy_path)
    changes = [f"assets.ini: simpler format 'symbol = Name; on|off; comparison index' ({converted} lines), "
               f"the old file is kept as assets.ini.bak"]
    if targets:
        changes.append(f"target weights moved to {strategy_path}: "
                       + ', '.join(f"{symbol} {weight:g} %" for symbol, weight in targets.items()))
    return changes + notes


def transaction_file_rows(rows):
    """Rows of the program ("amount") as rows of transactions.csv ("net amount"; price and wallet empty
    when missing)."""
    names = {'amount': 'net amount'}
    result = []
    for row in rows:
        values = {names.get(key, key): value for key, value in row.items()}
        result.append({key: values.get(key) or '' for key in CSV_HEADER})
    return result


def transaction_fee(action, net_amount, qty, price):
    """Fee of a transaction from the statement: buy = net amount - qty x price, sell = qty x price - net
    amount. None when the price is not known (empty). ValueError when it would be negative (more than a
    cent, rounding of the broker)."""
    text = str(price or '').strip().replace(',', '.')
    if not text:
        return None
    price = float(text)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("The price must be a number greater than zero (or empty).")
    gross = float(qty) * price
    fee = float(net_amount) - gross if action == 'buy' else gross - float(net_amount)
    if fee < -0.01:
        raise ValueError(f"net amount {float(net_amount):.2f} € {'below' if action == 'buy' else 'above'} quantity x "
                         f"price {gross:.2f} €: for a buy the net amount includes the fee (higher), for a sale "
                         f"the fee is deducted (lower).")
    return max(fee, 0.0)


def update_transactions_header(path="transactions.csv"):
    """transactions.csv of 0.1.14 and before -> the columns since 0.1.15: qty, price (empty),
    net amount (= the old amount), date, wallet (empty). The rows stay the same; the old file is kept as
    transactions.csv.bak. Returns True when the file was converted."""
    try:
        with open(path, encoding='utf-8-sig', newline='') as file:
            text = file.read()
    except FileNotFoundError:
        return False
    first = text.partition('\n')[0].rstrip('\r')
    if first not in (';'.join(OLD_CSV_HEADER), ';'.join(CSV_HEADER_0114)):
        return False
    rows = list(csv.DictReader(text.splitlines(), delimiter=';'))
    _write_text(path + '.bak', text)
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = [';'.join(CSV_HEADER)]
    for row in rows:
        values = dict(row, price='', wallet='')
        values['net amount'] = row.get('amount_eur', row.get('amount'))
        lines.append(';'.join(str(values.get(key) or '') for key in CSV_HEADER))
    _write_text(path, newline.join(lines) + newline)
    return True


def _write_text(path, text):
    # Write a complete new file first, then replace it: a crash never leaves a half-written file
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=directory, suffix='.tmp', delete=False,
                                         newline='') as file:
            temp_path = file.name
            file.write(text)
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


DAILY_RESULTS_FILE = 'daily_results.pkl'   # the last daily analysis; without it there is nothing to show yet


def moment_text(when):
    """'21:05' for today, otherwise '23 Dec 21:05': a time alone would look like today."""
    return f"{when:%H:%M}" if when.date() == datetime.now().date() else f"{when:%d %b %H:%M}"


def next_analysis(times, stocks=False):
    """The next daily analysis as a datetime, None without one. times: 'HH:MM' of config.ini [schedule]; stocks=True: the next one
    with stocks (Monday to Friday from 08:00, as CryptoStockManager._is_stock_trading_hours)."""
    now = datetime.now()
    for ahead in range(8):
        day = now.date() + timedelta(days=ahead)
        for clock in sorted(times):
            when = datetime.combine(day, datetime.strptime(clock, '%H:%M').time())
            if when > now and not (stocks and (day.weekday() > 4 or clock < '08:00')):
                return when
    return None


def next_analysis_note():
    """' (17:45)' behind "the next daily analysis" in a message, '' when the time cannot be worked out."""
    try:
        watched = set(read_assets(alarm_only=True)) | set(held_assets(read_transactions()))
        when = next_analysis(read_schedule()['daily_analysis'], stocks=not any(kind == 'crypto' for kind, _symbol in watched))
    except (OSError, ValueError, configparser.Error):   # /status names the file
        return ''
    return f' ({moment_text(when)})' if when else ''


def no_daily_results():
    return f'No daily results yet. They come with the next daily analysis{next_analysis_note()}.'


def no_screening():
    return f'No screening yet. It comes with the next daily analysis{next_analysis_note()}.'


NOT_WATCHED = 'No assets are watched. Switch some on: /notifications → Watchlist.'
NOT_WATCHED_BUTTONS = [[('Watchlist', 'alrt|assets')]]
# the Strategy Guide without a strategy (the user, 29/12/2026)
NO_STRATEGY = 'You have no strategy yet, so the Strategy Guide has nothing to look at. Six short questions are enough to begin.'
NOT_SHARED = ('Nothing of your strategy is shared with an AI: your text stands under Other rules, and only you decide whether an AI may get it. '
              'So the Strategy Guide has nothing to look at.')
NOT_SHARED_BUTTONS = [[('Other rules', 'strat|+other')], [('⬅ Back', 'strat|+back')]]
STRATEGY_PROTECTED = ('🔒 Your own strategy text no longer goes to an AI by itself. All of it is still there, under Other rules. Please look at it once and decide: '
                      'without your OK the Guide answers without these rules.')
NO_STRATEGY_BUTTONS = [[('Create my strategy', 'strat|+q|0')], [('⬅ Back', 'strat|+back')]]
NO_TRANSACTIONS = 'No transactions yet\n\nRecord your first purchase to start tracking your profit and loss.'
# below it: the first step of the guided purchase (as Buy in /portfolio -> Transactions) and the way back, (label, button data)
NO_TRANSACTIONS_BUTTONS = [[('🟢 Record a buy', 'rec|buy')], [('⬅ Back', 'nav|pf')]]


NO_HOLDINGS = 'No open position\n\nTo sell something in CaSa, record its purchase first.'


def has_trades(rows):
    """Is there a buy or a sale? (lines "watchlist" of old files are none)"""
    return any(row['action'] in ('buy', 'sell') for row in rows)


class TransactionsHeaderError(ValueError):
    """transactions.csv is empty or its first line does not hold the column names."""


def transactions_problem(error):
    """(what is wrong, what to do) for a transactions.csv that cannot be read. CaSa never repairs or replaces the file."""
    open_it = f'What to do: open transactions.csv in the folder {DATA_DIR} with a text editor'
    keeps = 'CaSa does not change the file.'
    if isinstance(error, TransactionsHeaderError):
        return str(error), (f"{open_it}. Its first line must be:\n{';'.join(CSV_HEADER)}\n"
                            f"If your transactions are missing, put back your own copy of the file. {keeps}")
    if isinstance(error, UnicodeError):
        return 'transactions.csv is not saved as UTF-8.', f'{open_it} and save it with the encoding UTF-8. {keeps}'
    if isinstance(error, OSError):
        return 'transactions.csv cannot be opened.', (f'What to do: close other programs that use transactions.csv in the folder '
                                                      f'{DATA_DIR}, then try again. {keeps}')
    entry = 'this line' if ', line ' in str(error) else 'the entry'   # e.g. more sold than bought: no single line
    return str(error), f'{open_it}, correct {entry} and save the file. {keeps}'


def read_transactions(path="transactions.csv"):
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file, delimiter=';')
            if reader.fieldnames not in (CSV_HEADER, CSV_HEADER_0114, OLD_CSV_HEADER):
                raise TransactionsHeaderError('transactions.csv is empty.' if not reader.fieldnames else
                                              'transactions.csv, line 1: the header with the column names is missing or wrong.')
            # completely empty lines (e.g. ";;;;;;;;" from a spreadsheet) are left out
            numbered = [(line, row) for line, row in enumerate(reader, 2)
                        if any((value or '').strip() for key, value in row.items() if key is not None)
                        or row.get(None)]
        rows = [row for _, row in numbered]
        for row in rows:   # "net amount" (0.1.14: amount_eur) is "amount" in the program
            for name in ('net amount', 'amount_eur'):
                if name in row:
                    row['amount'] = row.pop(name)
            row.setdefault('price', '')   # files of 0.1.14 and before: no price, no wallet
            row.setdefault('wallet', '')
    except FileNotFoundError:
        return []
    except csv.Error as error:   # no ValueError of its own: the callers would not catch it
        raise ValueError(f'transactions.csv, line {reader.line_num}: the line cannot be read.') from error
    for line, row in numbered:
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Wrong number of columns.")
            row['type'] = row['type'].strip().lower()
            row['symbol'] = row['symbol'].strip().lower()
            row['action'] = row['action'].strip().lower()
            if row['type'] == 'etf':   # an ETF is handled like a stock (Yahoo prices)
                row['type'] = 'stock'
            if row['type'] not in ('crypto', 'stock') or not row['symbol']:
                raise ValueError("Invalid type or missing symbol.")
            if row['action'] not in ('buy', 'sell', 'watchlist'):
                raise ValueError("Unknown action.")
            if row['action'] == 'watchlist':
                continue
            amount, qty = valid_numbers(row['amount'], row['qty'])
            transaction_fee(row['action'], amount, qty, row['price'])
            row['price'] = (row['price'] or '').strip()
            row['wallet'] = (row['wallet'] or '').strip()
            row['date'] = row['date'].strip().replace('.', '/')
            parsed_date = datetime.strptime(row['date'], '%d/%m/%Y')
            if parsed_date.date() > datetime.now().date():
                raise ValueError("Transactions must not be in the future.")
        except ValueError as error:
            text = str(error)
            if 'could not convert string' in text:
                text = 'the quantity, the price or the net amount is missing or no number.'
            elif 'does not match format' in text or 'unconverted data' in text or 'day is out of range' in text:
                text = 'the date is missing or not in the form DD/MM/YYYY.'
            raise ValueError(f"transactions.csv, line {line}: {text}") from error
    return rows


def split_ratio(asset_type, symbol, day):
    """New shares per old share from all stock splits with an ex-date after `day` (10.0 after a 10:1 split, 1.0
    without one, for crypto and when Yahoo gives no usable figure). Yahoo's prices are per today's share, so a
    price CaSa stored on `day` is divided by this ratio before it is compared with them."""
    if asset_type != 'stock':
        return 1.0
    splits = func.stock_splits(symbol)
    if splits is None or splits.empty:
        return 1.0
    ratio = float(splits[splits.index > pd.Timestamp(day)].prod())
    return ratio if np.isfinite(ratio) and ratio > 0 else 1.0


def split_text(ratio):
    """'10:1' for 10 new shares per old one, '1:10' for a reverse split."""
    return f"{ratio:g}:1" if ratio >= 1 else f"1:{1 / ratio:g}"


def split_adjust_plans(path=PLAN_FILE, assets_path="assets.ini", today=None):
    """Stock splits and plans (external review M2, 21/12/2026): after a split Yahoo's prices are per new share,
    the prices of a plan would still be per old share - after a 10:1 split every close would lie below the
    stop-plan. A stock plan whose prices CaSa has seen (its entry in plan_meta.json belongs to exactly these
    prices and has the day of the first check) gets buy-zone, sell-zone and stop-plan divided by the ratio of the
    splits after that day; the old file stays as planalert.ini.bak. A plan changed by hand since then is left
    alone: its prices may already be the new ones. Returns [{'plan', 'ratio', 'changes': [(key, old, new)]}]."""
    today = today or datetime.now().date()
    meta_path = _plan_meta_path(path)
    meta = read_plan_meta(meta_path)
    done = []
    for plan in read_plans(path, assets_path, problems=[]):   # a faulty plan is reported by the plan check
        entry = meta.get(plan['symbol'], {})
        seen = entry.get('split_until') or str(entry.get('ref_time', ''))[:10]
        if plan['type'] != 'stock' or entry.get('prices') != _plan_prices(plan) or not seen:
            continue
        try:
            ratio = split_ratio('stock', plan['symbol'], datetime.strptime(seen, '%d/%m/%Y'))
        except ValueError:
            continue
        if ratio == 1.0:
            continue
        changes = []
        for key, field in (('buy-zone', 'support'), ('sell-zone', 'target'), ('stop-plan', 'stop')):
            if plan[field] is not None:
                changes.append((key, field, plan[field], float(_plan_number(plan[field] / ratio))))
        if not changes:
            continue
        if not done:
            shutil.copy(path, path + '.bak')   # the file before the first conversion of this run
        for key, field, old, new in changes:
            set_plan_value(plan['key'], key, _plan_number(new), path)
        entry['prices'] = _plan_prices(dict(plan, **{field: new for _, field, _, new in changes}))
        if entry.get('ref_price'):   # the price of the first check, for the Guide's follow-up
            entry['ref_price'] = float(entry['ref_price']) / ratio
        if isinstance(entry.get('break_above'), (int, float)):   # the fourth price, kept here
            old_break = float(entry['break_above'])
            entry['break_above'] = float(_plan_number(old_break / ratio))
            changes.append(('break-above', 'break_above', old_break, entry['break_above']))
        entry['split_until'] = f"{today:%d/%m/%Y}"
        meta[plan['symbol']] = entry
        _write_plan_meta(meta, meta_path)
        done.append({'plan': plan, 'ratio': ratio, 'changes': [(key, old, new) for key, _, old, new in changes]})
    return done


def split_adjusted(rows):
    """Trades in today's shares (ChatGPT review F10, 13/12/2026): Yahoo's prices and dividends are per today's
    share, so the quantity of a buy or sale before a stock split is multiplied by the split ratio (by both ratios
    after two splits) and its price per unit divided by it; the net amount and the fee stay. A trade on the ex-date
    is already in new shares. A new list: the rows of read_transactions are written back to the file unchanged.
    Rows already adjusted (key 'split') are kept; crypto has no splits."""
    result = []
    for row in rows:
        if 'split' in row or row.get('type') != 'stock' or row.get('action') not in ('buy', 'sell'):
            result.append(row)
            continue
        splits = func.stock_splits(row['symbol'])
        day = pd.Timestamp(datetime.strptime(row['date'], '%d/%m/%Y'))
        ratio = float(splits[splits.index > day].prod()) if not splits.empty else 1.0
        new = dict(row, split=ratio)
        if ratio != 1.0:
            new['qty'] = f"{valid_numbers(row['amount'], row['qty'])[1] * ratio:.12g}"
            if (row.get('price') or '').strip():
                new['price'] = f"{float(str(row['price']).replace(',', '.')) / ratio:.12g}"
        result.append(new)
    return result


def checked_transactions():
    """read_transactions, and for each asset that no more is sold than bought: such a line can be read, but the position would
    silently be gone. Raises ValueError or OSError."""
    rows = read_transactions()
    for kind, symbol in sorted({(row['type'], row['symbol']) for row in rows if row['action'] != 'watchlist'}):
        apply_transactions(CryptoStock(symbol, symbol, kind), rows)
    return rows


def held_assets(rows):
    """Assets you currently hold according to transactions.csv (bought minus sold quantity above zero),
    as a set of (type, symbol lower)."""
    return set(held_quantities(rows))


def dividend_payments(rows, dividends):
    """The dividends you received according to transactions.csv: per asset and ex-date the shares held at the
    close before it (bought before the ex-date, not yet sold) x the dividend per share in EUR - an estimate before
    tax. dividends: {(type, symbol lower): Series of EUR per share by ex-date} (func.dividends_per_share).
    Returns a list of dicts date, type, symbol, amount, sorted by date."""
    rows = split_adjusted(rows)
    trades = [row for row in rows if row['action'] in ('buy', 'sell')]
    payments = []
    for key, series in (dividends or {}).items():
        if series is None or series.empty:
            continue
        own = [(pd.Timestamp(datetime.strptime(row['date'], '%d/%m/%Y')),
                (1 if row['action'] == 'buy' else -1) * valid_numbers(row['amount'], row['qty'])[1])
               for row in trades if (row['type'], row['symbol'].lower()) == key]
        for day, per_share in series.items():
            shares = sum(qty for date, qty in own if date < day)
            if shares > 1e-9 and per_share > 0:
                payments.append({'date': pd.Timestamp(day), 'type': key[0], 'symbol': key[1],
                                 'amount': shares * float(per_share)})
    return sorted(payments, key=lambda payment: payment['date'])


def daily_prices(df, live=None):
    """Closing price per calendar day from an analysis DataFrame (Date, Price); time zone and time of day removed.
    live: the running day (func.finished_days), its current price as the last value (for the P&L, not for plans).
    A stock analysed on the prices of its exchange (func.exchange_prices): its euro prices at each day's rate."""
    if 'PriceEUR' in df:
        df = df[['Date', 'PriceEUR']].rename(columns={'PriceEUR': 'Price'})
    if live is not None:
        df = pd.concat([df[['Date', 'Price']], pd.DataFrame({'Date': [live['date']], 'Price': [live['price']]})],
                       ignore_index=True)
    # local calendar day of the exchange (tz_convert to UTC would date a Xetra close on the day before)
    series = pd.Series(df['Price'].to_numpy(float), index=func.local_days(df['Date']))
    return series.groupby(level=0).last()   # CoinGecko: midnight value and the current value on the same day


def native_prices(df, live=None):
    """daily_prices in the currency of the exchange for the Daily Screening (attrs 'currency' names it); None in euro, for crypto and
    when a price of that currency is missing: the table then stays in euro."""
    currency = df.attrs.get('currency', 'EUR')
    if currency == 'EUR' or 'PriceNative' not in df or (live is not None and not live.get('native')):
        return None
    now = None if live is None else {'date': live['date'], 'price': live['native']}
    prices = daily_prices(df[['Date', 'PriceNative']].rename(columns={'PriceNative': 'Price'}), now)
    if len(prices) < 2 or not (prices.iloc[-2:] > 0).all():   # also False for a gap
        return None
    prices.attrs = {'currency': currency}
    return prices


def price_line(prices, days=30):
    """The closes of the last 30 calendar days as a list, for the small price line of the Daily Screening; None without prices."""
    if prices is None or prices.empty:
        return None
    return [float(price) for price in prices[prices.index > prices.index[-1] - pd.Timedelta(days=days)]]


def daily_ranges(df):
    """Low and high inside each trading day in euro (columns low, high; index as daily_prices) from an analysis
    DataFrame with PriceLow/PriceHigh (stocks), None without them (crypto: one price per day). With prices of
    the exchange (PriceEUR) the day's range is scaled to the euro close. A day whose range does not contain its
    close (bad data) stays empty."""
    if not {'PriceLow', 'PriceHigh', 'Price', 'Date'} <= set(df.columns):
        return None
    price = df['Price'].to_numpy(float)
    euro = df['PriceEUR'].to_numpy(float) if 'PriceEUR' in df else price
    with np.errstate(divide='ignore', invalid='ignore'):
        low, high = df['PriceLow'].to_numpy(float) / price, df['PriceHigh'].to_numpy(float) / price
    bad = ~((low <= 1.0001) & (high >= 0.9999) & (low > 0))
    low, high = np.where(bad, np.nan, low * euro), np.where(bad, np.nan, high * euro)
    frame = pd.DataFrame({'low': low, 'high': high}, index=func.local_days(df['Date']))
    return frame.groupby(level=0).agg({'low': 'min', 'high': 'max'})


def pnl_history(rows, prices, days=100, today=None):
    """Total profit/loss of the portfolio per day for the last `days` calendar days:
    value of the holdings + money from sales - money spent on buys (realized and unrealized together).
    rows: transactions (read_transactions); prices: {(type, symbol lower): daily price series}.
    Returns (Series of P&L in € per day, list of held assets without prices)."""
    rows = split_adjusted(rows)
    today = pd.Timestamp(today or datetime.now()).normalize()
    index = pd.date_range(today - pd.Timedelta(days=days - 1), today, freq='D')
    total = pd.Series(0.0, index=index)
    missing = []
    trades = [row for row in rows if row['action'] in ('buy', 'sell')]
    for key in sorted({(row['type'], row['symbol'].lower()) for row in trades}):
        own = [row for row in trades if (row['type'], row['symbol'].lower()) == key]
        dates = pd.to_datetime([row['date'] for row in own], format='%d/%m/%Y')
        signed = [(1 if row['action'] == 'buy' else -1, *valid_numbers(row['amount'], row['qty'])) for row in own]
        trade_df = pd.DataFrame({'qty': [s * q for s, _, q in signed], 'cash': [-s * a for s, a, _ in signed]}, index=dates)
        trade_df = trade_df.groupby(level=0).sum().sort_index()
        # holdings and money flow up to each day (trades before the window count from the first day)
        qty = trade_df['qty'].cumsum().reindex(index.union(trade_df.index)).ffill().fillna(0).reindex(index)
        cash = trade_df['cash'].cumsum().reindex(index.union(trade_df.index)).ffill().fillna(0).reindex(index)
        if key not in prices or prices[key].empty:
            if qty.iloc[-1] > 1e-12:
                missing.append(key[1])
            continue
        # weekends and holidays: last known price (stocks)
        price = prices[key].reindex(index.union(prices[key].index)).ffill().reindex(index)
        value = (qty * price).where(qty.abs() > 1e-12, 0.0)
        total += (value.fillna(0) + cash).where(price.notna() | (qty.abs() <= 1e-12), np.nan)
    return total.dropna(), missing


def realized_trades(rows):
    """Realized profit/loss of every sale from transactions.csv (FIFO: the oldest buys are sold first, as
    in the position overview). Returns a list of dicts: date, type, symbol, name, amount, cost, profit."""
    rows = split_adjusted(rows)
    trades = [row for row in rows if row['action'] in ('buy', 'sell')]
    # by date; on the same date the order in the file
    trades = sorted(trades, key=lambda row: datetime.strptime(row['date'], '%d/%m/%Y'))
    lots, sales = {}, []
    for row in trades:
        key = (row['type'], row['symbol'].lower())
        amount, qty = valid_numbers(row['amount'], row['qty'])
        queue = lots.setdefault(key, [])
        if row['action'] == 'buy':
            queue.append([qty, amount / qty])   # quantity and cost per unit
            continue
        remaining, cost = qty, 0.0
        while remaining > 1e-12 and queue:
            used = min(remaining, queue[0][0])
            cost += used * queue[0][1]
            queue[0][0] -= used
            remaining -= used
            if queue[0][0] <= 1e-12:
                queue.pop(0)
        sold = qty - remaining   # a sale larger than the holdings counts only for the held part
        if sold <= 1e-12:
            continue
        proceeds = amount * sold / qty
        sales.append({'date': pd.Timestamp(datetime.strptime(row['date'], '%d/%m/%Y')), 'type': key[0],
                      'symbol': key[1], 'name': row.get('name') or key[1], 'amount': proceeds, 'cost': cost,
                      'profit': proceeds - cost})
    return sales


def open_lots(rows):
    """Open positions after all sales (FIFO, as in realized_trades): {(type, symbol lower): (quantity, cost
    in € of the remaining buys)}; only assets with a quantity above zero."""
    rows = split_adjusted(rows)
    trades = sorted((row for row in rows if row['action'] in ('buy', 'sell')),
                    key=lambda row: datetime.strptime(row['date'], '%d/%m/%Y'))
    lots = {}
    for row in trades:
        amount, qty = valid_numbers(row['amount'], row['qty'])
        queue = lots.setdefault((row['type'], row['symbol'].lower()), [])
        if row['action'] == 'buy':
            queue.append([qty, amount / qty])
            continue
        while qty > 1e-12 and queue:
            used = min(qty, queue[0][0])
            queue[0][0] -= used
            qty -= used
            if queue[0][0] <= 1e-12:
                queue.pop(0)
    result = {}
    for key, queue in lots.items():
        qty = sum(lot[0] for lot in queue)
        if qty > 1e-12:
            result[key] = (qty, sum(lot[0] * lot[1] for lot in queue))
    return result


def trading_statement(rows, prices, weeks=13, today=None, dividends=None):
    """The trading result as a short P&L statement (text below the chart): the sales of the last `weeks` weeks
    (as weekly_pnl) and the open positions if sold today, each before fees, the fees and after fees, with the
    capital that was or is tied up. Fees from quantity x price of the statement (transaction_fee); FIFO as in
    realized_trades, the buy fee goes with the units (a sale carries the fee of its buys, also of older ones).
    A row without a price has an unknown fee (counted as 0): fees_unknown = sales and open assets with such a
    row. dividends (as in dividend_payments): the dividends of these weeks, estimated before tax.
    Returns a dict with the keys below; missing = held assets without a price."""
    rows = split_adjusted(rows)
    today = pd.Timestamp(today or datetime.now()).normalize()
    start = today - pd.Timedelta(days=today.weekday()) - pd.Timedelta(weeks=weeks - 1)
    result = {'start': start, 'end': today, 'gains': 0.0, 'gain_count': 0, 'losses': 0.0, 'loss_count': 0,
              'sold_fees': 0.0, 'sold_net': 0.0, 'sold_capital': 0.0,
              'open_gains': 0.0, 'open_gain_count': 0, 'open_losses': 0.0, 'open_loss_count': 0,
              'open_fees': 0.0, 'open_net': 0.0, 'open_capital': 0.0, 'fees_unknown': 0, 'missing': [],
              'dividends': 0.0, 'dividend_count': 0}
    for payment in dividend_payments(rows, dividends):
        if start <= payment['date'] <= today:
            result['dividends'] += payment['amount']
            result['dividend_count'] += 1
    trades = sorted((row for row in rows if row['action'] in ('buy', 'sell')),
                    key=lambda row: datetime.strptime(row['date'], '%d/%m/%Y'))
    lots = {}   # (type, symbol) -> [[quantity, cost per unit, buy fee per unit, fee unknown], ...]
    for row in trades:
        key = (row['type'], row['symbol'].lower())
        amount, qty = valid_numbers(row['amount'], row['qty'])
        try:
            fee = transaction_fee(row['action'], amount, qty, row.get('price'))
        except ValueError:
            fee = None
        unknown = fee is None
        fee = fee or 0.0
        queue = lots.setdefault(key, [])
        if row['action'] == 'buy':
            queue.append([qty, amount / qty, fee / qty, unknown])
            continue
        remaining, cost, buy_fee = qty, 0.0, 0.0
        while remaining > 1e-12 and queue:
            used = min(remaining, queue[0][0])
            cost += used * queue[0][1]
            buy_fee += used * queue[0][2]
            unknown = unknown or queue[0][3]
            queue[0][0] -= used
            remaining -= used
            if queue[0][0] <= 1e-12:
                queue.pop(0)
        sold = qty - remaining   # a sale larger than the holdings counts only for the held part
        date = pd.Timestamp(datetime.strptime(row['date'], '%d/%m/%Y'))
        if sold <= 1e-12 or not start <= date <= today:
            continue
        net = amount * sold / qty - cost
        fees = fee * sold / qty + buy_fee
        before = net + fees
        total, number = ('gains', 'gain_count') if before >= 0 else ('losses', 'loss_count')
        result[total] += before
        result[number] += 1
        result['sold_fees'] += fees
        result['sold_net'] += net
        result['sold_capital'] += cost
        result['fees_unknown'] += unknown
    for key, queue in sorted(lots.items()):
        qty = sum(lot[0] for lot in queue)
        if qty <= 1e-12:
            continue
        cost = sum(lot[0] * lot[1] for lot in queue)
        fees = sum(lot[0] * lot[2] for lot in queue)
        series = prices.get(key)
        known = series[series.index <= today].dropna() if series is not None else series
        if known is None or known.empty:
            result['missing'].append(key[1])
            continue
        net = qty * float(known.iloc[-1]) - cost   # as weekly_pnl: the fee of the sale is not known yet
        total, number = ('open_gains', 'open_gain_count') if net + fees >= 0 else ('open_losses', 'open_loss_count')
        result[total] += net + fees
        result[number] += 1
        result['open_fees'] += fees
        result['open_net'] += net
        result['open_capital'] += cost
        result['fees_unknown'] += any(lot[3] for lot in queue)
    return result


def weekly_pnl(rows, prices, weeks=13, today=None, dividends=None):
    """Profit/loss per week (Monday to Sunday) for the last `weeks` weeks, the current week up to today:
    realized = sales of that week (FIFO, from transactions.csv); for the current week also unrealized =
    profit or loss of the open positions if they were sold today (value - cost since the buy).
    Returns (DataFrame with index = week start and columns realized, unrealized, list of held assets
    without prices). frame.attrs['sales'] = {week start: [profit of each sale, ...]} and
    frame.attrs['open'] = [unrealized change of each asset this week, ...] for the bar parts
    (one part per sale or open asset, without names). dividends (as in dividend_payments): the dividends
    of a week count as realized, as one more part of its bar."""
    rows = split_adjusted(rows)
    today = pd.Timestamp(today or datetime.now()).normalize()
    this_monday = today - pd.Timedelta(days=today.weekday())
    starts = pd.date_range(end=this_monday, periods=weeks, freq='7D')
    frame = pd.DataFrame({'realized': 0.0, 'unrealized': 0.0}, index=starts)
    sales = {}   # week -> realized profit of each sale
    for sale in realized_trades(rows):
        week = sale['date'] - pd.Timedelta(days=sale['date'].weekday())
        if week in frame.index:
            frame.loc[week, 'realized'] += sale['profit']
            sales.setdefault(week, []).append(sale['profit'])
    paid = {}   # week -> dividends of the week (estimate before tax)
    for payment in dividend_payments(rows, dividends):
        week = payment['date'] - pd.Timedelta(days=payment['date'].weekday())
        if week in frame.index and payment['date'] <= today:
            paid[week] = paid.get(week, 0.0) + payment['amount']
    for week, amount in paid.items():
        frame.loc[week, 'realized'] += amount
        sales.setdefault(week, []).append(amount)
    # current week, per open asset: what a sale at today's price would bring = value - cost of the
    # remaining buys (FIFO, fees of the buys included; the fee of the sale is not known yet)
    open_changes, missing = [], []
    for key, (qty, cost) in sorted(open_lots(rows).items()):
        series = prices.get(key)
        known = series[series.index <= today].dropna() if series is not None else series
        if known is None or known.empty:
            missing.append(key[1])
            continue
        change = qty * float(known.iloc[-1]) - cost
        if abs(change) > 0.005:
            open_changes.append(change)
    frame.loc[this_monday, 'unrealized'] = sum(open_changes)
    frame.attrs['open'] = sorted(open_changes, reverse=True)
    frame.attrs['sales'] = {week: sorted(profits, reverse=True) for week, profits in sales.items()}
    return frame, missing


# ── Alarm and info switches (config.ini [alerts]) ──────────────────────────
# Alarms: signals with an advantage in the backtest ("Trigger: ... – worth a look / review your position", recorded in the alarm journal).
# Infos: notable events without a proven forecast ("Info", for your overview).
# Value per entry: all | stock | crypto | off
ALERTS = func.ALERTS
ALERT_KINDS = func.ALERT_KINDS
ALERT_SCOPES = func.ALERT_SCOPES
ALERT_SCOPE_DEFAULTS = func.ALERT_SCOPE_DEFAULTS
alert_active = func.alert_active

ALERTS_SECTION_HEADER = [
    '[alerts]',
    '# name = <stocks>; <crypto>; <for>: alarm, info or off for stocks and crypto; for = all (every asset) or',
    '# portfolio_only (only assets you hold). Explained in the README; also /smart_alert_config',
    '#                stocks crypto for',
]
# The long explanation up to 0.1.13: replaced by the short line above at the start
_OLD_ALERTS_EXPLANATION = [
    '# Which signals CaSa sends, separately for stocks and crypto:',
    '#   name = <stocks>; <crypto>      each one of: alarm, info, off',
    '#   alarm = rings ("worth a look" / "review your position"), can be marked important, counted in the alarm journal',
    '#   info  = message "Info: ...", never important, not counted in the alarm journal',
    '#   off   = no message',
    '# The comment behind each line: what the signal means and how often the price moved in the expected',
    '# direction within 20 days in the backtest (54 assets, up to 14 years); "normal" = the same on an',
    '# average day. Also changeable in Telegram with /smart_alert_config.',
]
# the same with "/journal" (before /journal became a button)
_OLDER_ALERTS_EXPLANATION = [line.replace('counted in the alarm journal', 'counted in /journal')
                             .replace('not counted in the alarm journal', 'not counted in /journal')
                             for line in _OLD_ALERTS_EXPLANATION]
# Before 0.1.11 final: one value per line (all, stock, crypto, off) and a fixed kind per signal
_OLD_KIND = {'positive5': 'alarm', 'score8': 'alarm', 'oversold': 'alarm', 'cross_ema_sell': 'alarm'}


def alert_line(key, kinds, scope=None):
    """One line of the [alerts] section: kinds for stocks and crypto and who gets the signal (all or
    portfolio_only; meaning and backtest: README)."""
    stock, crypto = kinds
    scope = scope or ALERT_SCOPE_DEFAULTS[key]
    return f"{key:<15}= {stock + ';':<6} {crypto + ';':<6} {scope}"


def parse_alert_value(key, text):
    """'alarm; info; all' -> (('alarm', 'info'), 'all'). Without the third value (0.1.14 and before) the default
    for this signal is used. Old single values (all, stock, crypto, off, 1, 0) are converted.
    Returns (kinds, scope, old_format) - old_format: the line must be rewritten (old value or no third value)."""
    value = text.split('#', 1)[0].strip().lower()
    parts = [part.strip() for part in value.split(';')]
    if len(parts) in (2, 3) and all(part in ALERT_KINDS for part in parts[:2]):
        if len(parts) == 3 and parts[2] not in ALERT_SCOPES:
            raise ValueError(f"config.ini [alerts] {key} = {value}: the third value must be "
                             f"{' or '.join(ALERT_SCOPES)}")
        scope = parts[2] if len(parts) == 3 else ALERT_SCOPE_DEFAULTS[key]
        return (parts[0], parts[1]), scope, len(parts) == 2
    old = {'1': 'all', 'on': 'all', '0': 'off', 'stocks': 'stock'}.get(value, value)
    kind = _OLD_KIND.get(key, 'info')
    converted = {'all': (kind, kind), 'stock': (kind, 'off'), 'crypto': ('off', kind), 'off': ('off', 'off')}
    if len(parts) == 1 and old in converted:
        return converted[old], ALERT_SCOPE_DEFAULTS[key], True
    raise ValueError(f"config.ini [alerts] {key} = {value}: expected '<stocks>; <crypto>; <for>', "
                     f"each one of {', '.join(ALERT_KINDS)}, for = {' or '.join(ALERT_SCOPES)} "
                     f"(e.g. 'alarm; info; all')")


def _alert_section(lines):
    """(index of the [alerts] header or None, index after the section, {key: (line index, value text)})"""
    section, start, end, found = None, None, len(lines), {}
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            if section == 'alerts':
                end = index
            section = stripped[1:-1].strip().lower()
            if section == 'alerts':
                start = index
            continue
        if section == 'alerts' and '=' in line and not stripped.startswith(('#', ';')):
            name, value = line.split('=', 1)
            found[name.strip().lower()] = (index, value)
    return start, end, found


def ensure_alert_section(path='config.ini'):
    """The [alerts] section is required. Creates it with the default values and comments, adds missing lines
    and converts older lines without changing their effect: one value per line (up to 0.1.10), no third value
    "for" (up to 0.1.14: the default of the signal is added), one line "pattern" (up to 0.1.14: split into
    pattern_up and pattern_down with the same kinds). Returns a list of what was changed (empty = nothing to do)."""
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    start, end, found = _alert_section(lines)
    kinds, scopes, changes, rewrite = {}, {}, [], False
    old_pattern = parse_alert_value('pattern_up', found['pattern'][1])[0] if 'pattern' in found else None
    if old_pattern is not None and 'pattern_up' not in found and 'pattern_down' not in found:
        changes.append('pattern split into pattern_up and pattern_down')
        rewrite = True
    for key in ALERTS:
        if key in found:
            kinds[key], scopes[key], old = parse_alert_value(key, found[key][1])
            if old:
                changes.append(f"{key} converted")
                rewrite = True
        elif old_pattern is not None and key in ('pattern_up', 'pattern_down'):
            kinds[key], scopes[key] = old_pattern, ALERT_SCOPE_DEFAULTS[key]
        else:
            kinds[key], scopes[key] = (ALERTS[key][2], ALERTS[key][3]), ALERT_SCOPE_DEFAULTS[key]
            changes.append(f"{key} added")
    # comments behind the lines (up to 0.1.13: meaning and backtest) are removed, the values stay
    commented = [key for key in ALERTS if key in found and '#' in found[key][1]]
    for key in commented:
        lines[found[key][0]] = alert_line(key, kinds[key], scopes[key])
    if commented:
        changes.append('comments behind the lines in [alerts] removed')
    section = [alert_line(key, kinds[key], scopes[key]) for key in ALERTS]
    if not changes:
        pass
    elif start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + ALERTS_SECTION_HEADER + section
    elif rewrite:
        # older format: write the whole section new (header with the explanation, one line per signal)
        tail = lines[end:]
        lines = lines[:start] + ALERTS_SECTION_HEADER + section + ([''] if tail else []) + tail
    else:
        insert = end   # missing lines at the end of the section (before trailing empty lines)
        while insert > start + 1 and not lines[insert - 1].strip():
            insert -= 1
        lines[insert:insert] = [alert_line(key, kinds[key], scopes[key]) for key in ALERTS if key not in found]
    # the long explanation up to 0.1.13 -> the short header (only when it is unchanged)
    header = next((i for i, line in enumerate(lines) if line.strip().lower() == '[alerts]'), None)
    for old in (_OLD_ALERTS_EXPLANATION, _OLDER_ALERTS_EXPLANATION):
        if header is not None and [line.rstrip() for line in lines[header + 1:header + 1 + len(old)]] == old:
            lines[header + 1:header + 1 + len(old)] = ALERTS_SECTION_HEADER[1:-1]
            after = header + len(ALERTS_SECTION_HEADER) - 1   # the column line below it (up to 0.1.14 without "for")
            if after < len(lines) and lines[after].rstrip() == '#                stocks crypto':
                lines[after] = ALERTS_SECTION_HEADER[-1]
            changes.append('explanation in [alerts] shortened')
            break
    if changes:
        _write_lines(path, lines)
    return changes


LOSS_LIMIT_LINE = ('total_loss_limit = -5           # loss limit alarm: total P&L of an own position in % '
                   '(e.g. -5 = alarm when it falls below -5 %)')


ANTHROPIC_SECTION = ['[anthropic]',
                     '# optional: key for the Claude API (https://console.anthropic.com), empty = Claude API not used',
                     'api_key =',
                     'model = claude-opus-5-5']


AI_PROMPT_FILE = 'ai_prompt.txt'


def read_ai_prompt(path=AI_PROMPT_FILE):
    """AI prompt template from ai_prompt.txt, None if there is none (or it is empty)."""
    try:
        with open(path, encoding='utf-8-sig') as file:
            return file.read().strip() or None
    except FileNotFoundError:
        return None


def write_ai_prompt(text, path=AI_PROMPT_FILE):
    """Write the template to ai_prompt.txt (replaces the file)."""
    _write_lines(path, text.strip().splitlines())


def take_ai_prompt_from_config(path='config.ini'):
    """0.1.13 had the template in config.ini [ai_prompt]: returns its text and removes the section
    (line by line, all other lines stay). None if there is no such section."""
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip().lower() == '[ai_prompt]'), None)
    if start is None:
        return None
    config = configparser.ConfigParser(interpolation=None)   # no inline comments: ";" belongs to the text
    config.read(path, encoding='utf-8-sig')
    text = config.get('ai_prompt', 'template', fallback='').strip()
    # end: the next section header at the start of a line (the text lines are indented)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('[')), len(lines))
    del lines[start:end]
    while lines and not lines[-1].strip():
        lines.pop()
    _write_lines(path, lines)
    return text


# ── Times of the day (config.ini [schedule]) ───────────────────────────────
SCHEDULE_DEFAULTS = {'daily_analysis': '09:30, 17:45, 22:30', 'evening_summary': '19:00',
                     'event_reminder': '08:00', 'update_check': '19:30', 'trading_result': 'Sunday 12:00',
                     'quality_list': '03:00'}
TRADING_RESULT_LINE = 'trading_result  = Sunday 12:00          # trading result chart once a week (day and time)'
QUALITY_LIST_LINE = ('quality_list    = 03:00                 # figures of the comparison list (Profit, Safety, '
                     'Price, Growth), each once a week')
SCHEDULE_SECTION = [
    '[schedule]',
    '# times of the day (24 h, time of this computer); after a change: /restart',
    'daily_analysis  = 09:30, 17:45, 22:30   # daily analysis: stocks Monday to Friday, crypto every day',
    'evening_summary = 19:00                 # ranking and daily P&L',
    "event_reminder  = 08:00                 # tomorrow's dates (events.ini) and quarterly results",
    'update_check    = 19:30                 # new CaSa version on GitHub',
    TRADING_RESULT_LINE,
    QUALITY_LIST_LINE,
]
WEEKDAYS = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')
BETA_COMMENTS = [
    '[beta]',
    '# Features in test: yes = on, no = off. After a change: /restart',
    '# patterntraining: buttons below daily charts - your verdict on a chart pattern (clear, borderline, wrong) or,',
    '#   when CaSa found none, "There is a pattern" (and which one) or "No pattern"; saved in the folder',
    '#   pattern_labels to train a pattern model later',
    '# phases: a band above the daily chart with the rising, sideways and falling stretches of the shown days',
    '#   (display only, not a signal; the newest stretch can still change with the next days)',
    '# betaupdates: yes = the update check also offers beta versions (e.g. 0.1.36b1): new functions earlier,',
    '#   they may still change or have errors; no = only stable versions',
    '# pricecheck: yes = CaSa writes down odd and later corrected daily prices for four weeks (price_log.csv);',
    '#   nothing else changes, nothing is sent',
]
BETA_KEYS = ('patterntraining', 'phases', 'betaupdates', 'pricecheck')
PRIVACY_COMMENTS = [
    '[privacy]',
    '# Hide the amounts of your positions (also: /settings -> Privacy): yes = on, no = off',
    '# telegram: no quantity, average cost or euro amount of a position in the messages and images CaSa sends;',
    '#   percentages instead. /record and /transactions still show what you recorded',
    '# guide: the same for the Guide request (file and API): the AI gets your profit or loss and the share of',
    '#   your holdings in percent, no quantity and no amount',
]
PRIVACY_KEYS = ('telegram', 'guide')


def privacy_section(telegram='no', guide='no'):
    return PRIVACY_COMMENTS + [f'telegram = {telegram}', f'guide = {guide}']


def read_privacy(path='config.ini', problems=None):
    """config.ini [privacy]: {'telegram': bool, 'guide': bool} (missing = no). A value other than yes/no raises
    ValueError (problems: see _found)."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    found = {}
    for key in PRIVACY_KEYS:
        try:
            found[key] = config.getboolean('privacy', key, fallback=False)
        except ValueError:
            _found(problems, ValueError(f"config.ini [privacy] {key} must be yes or no, not "
                                        f"'{config.get('privacy', key)}'."))
    return found


def set_privacy_setting(key, on, path='config.ini'):
    """Change one line of config.ini [privacy] (for /settings -> Privacy); the section or the line is added when
    it is missing. All other lines stay exactly as they are."""
    if key not in PRIVACY_KEYS:
        raise ValueError(f"Unknown privacy setting '{key}'.")
    _set_switch('privacy', privacy_section(), key, on, path)


# config.ini [pictures] (25/12/2026): light or dark charts and tables. Telegram does not tell a bot whether the phone is in dark
# mode, so it is a setting of the installation.
def pictures_section(mode='light'):
    return ['[pictures]', '# Charts and tables with a light or a dark background (also: /settings -> Dark mode / Light mode): light or dark', f'mode = {mode}']


def read_picture_mode(path='config.ini', problems=None):
    """config.ini [pictures] mode: 'light' or 'dark'. A missing line and any other value count as light; the latter is named in
    problems (a list)."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    mode = config.get('pictures', 'mode', fallback='light').strip().lower()
    if mode not in func.style.MODES:
        if problems is not None:
            problems.append('config.ini [pictures] mode is not light or dark: it counts as light')
        return 'light'
    return mode


def set_picture_mode(mode, path='config.ini'):
    """Change the line of config.ini [pictures] (for /settings -> Dark mode / Light mode); all other lines stay exactly as they are."""
    if mode not in func.style.MODES:
        raise ValueError(f"Unknown picture mode '{mode}'.")
    _set_line('pictures', pictures_section(), 'mode', mode, path)


def use_picture_mode(path='config.ini'):
    """The setting for the next pictures of this process (the analysis and the bot each draw some). Never stops a picture: when
    the file cannot be read, the mode of before stays."""
    problems = []
    try:
        func.style.use(read_picture_mode(path, problems))
    except (OSError, ValueError, configparser.Error) as error:
        problems.append(f'config.ini [pictures] could not be read, the pictures stay {func.style.colours().name}: {error}')
    for problem in problems:
        func.log_print(problem, 'WARN')


# config.ini [reports] (25/12/2026): the regular messages CaSa sends by itself, each on (with sound), silent or
# off. Alarms, plan alerts and date reminders have their own pages; a message about a problem is never switched off.
# key: (name on the button, what the message holds, the key of its time in [schedule], when it comes with the
# time, the same without it, what stays possible while it is off)
REPORTS = {
    'evening_summary': ('Evening summary', 'your daily profit and loss and the table Daily Watchlist Screening',
                        'evening_summary', 'every day at {time}', 'every day',
                        'Off: /overview still shows your daily profit and loss.'),
    'trading_result': ('Weekly trading result', 'the chart of your trading result of the last 13 weeks',
                       'trading_result', 'every {day} at {time}', 'once a week',
                       'Off: /overview still shows your trading result.'),
    'monthly_report': ('Monthly report', 'how the alarms and the ratings of the Guide did afterwards',
                       'evening_summary', 'on the first day of a month at {time}', 'on the first day of a month', ''),
    'update_note': ('Update note', 'tells you that a new version of CaSa is out',
                    'update_check', 'CaSa looks for one every day at {time}', 'CaSa looks for one every day',
                    'Off: /update still shows whether there is a newer version.'),
    'strategy_check': ('Strategy Guide (File, Beta)', 'one file about your whole list for an AI app, the same as in /strategy',
                       'evening_summary', 'on the first day of a month after {time}', 'on the first day of a month',
                       'Off: the file comes only when you ask for it in /strategy.'),
}
REPORT_STATES = ('on', 'silent', 'off')
REPORT_DEFAULTS = {'strategy_check': 'off'}   # all others on; this file holds shares and profit in percent: only when wanted
REVIEW_LANGUAGES = ('en', 'de')   # [reports] strategy_check_language: the answer of the AI to the monthly file
_REPORT_WORDS = {'yes': 'on', 'true': 'on', '1': 'on', 'no': 'off', 'false': 'off', '0': 'off'}
REPORTS_COMMENTS = [
    '[reports]',
    '# The regular messages CaSa sends by itself (also: /notifications -> Reports):',
    '# on = with sound, silent = without sound, off = not sent. A change applies to the next message.',
    '# Alarms, plan alerts and date reminders are not set here, and a message about a problem always comes',
]


def reports_section():
    return REPORTS_COMMENTS + [f"{key} = {REPORT_DEFAULTS.get(key, 'on')}" for key in REPORTS] + ['strategy_check_language = en']


def read_reports(path='config.ini', problems=None):
    """config.ini [reports]: {key: 'on', 'silent' or 'off'} for every regular message. A missing section or line
    is on, as before this setting existed (the Strategy Guide: off, REPORT_DEFAULTS). A value that is none of the three
    counts as the default too (a message too many is the smaller mistake) and is named in problems (a list, without the value: no line of config.ini is
    quoted): one wrong line never changes the others."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    found = {}
    for key in REPORTS:
        default = REPORT_DEFAULTS.get(key, 'on')
        value = config.get('reports', key, fallback=default).strip().lower()
        value = _REPORT_WORDS.get(value, value)
        if value not in REPORT_STATES:
            if problems is not None:
                problems.append(f"config.ini [reports] {key} is not on, silent or off: it counts as {default}")
            value = default
        found[key] = value
    return found


def set_report(key, state, path='config.ini'):
    """Change one line of config.ini [reports] (for /notifications -> Reports); the section or the line is added when it
    is missing. All other lines stay exactly as they are."""
    if key not in REPORTS or state not in REPORT_STATES:
        raise ValueError(f"Unknown report setting '{key} = {state}'.")
    _set_line('reports', reports_section(), key, state, path)


def read_review_language(path='config.ini', problems=None):
    """config.ini [reports] strategy_check_language: 'en' or 'de'; anything else or a missing line is 'en'. The former is
    named in problems (a list)."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    value = config.get('reports', 'strategy_check_language', fallback='en').strip().lower()
    if value not in REVIEW_LANGUAGES and problems is not None:
        problems.append('config.ini [reports] strategy_check_language is not en or de')
    return value if value in REVIEW_LANGUAGES else 'en'


def set_review_language(language, path='config.ini'):
    """The language of the AI's answer for the monthly Strategy Guide (config.ini [reports])."""
    if language not in REVIEW_LANGUAGES:
        raise ValueError(f"Unknown language '{language}'.")
    _set_line('reports', reports_section(), 'strategy_check_language', language, path)


def report_when(key, path='config.ini'):
    """When a regular message comes, in words, with its time from config.ini [schedule]; without the time when
    the schedule cannot be read."""
    _label, _what, clock, timed, plain, _off = REPORTS[key]
    try:
        value = read_schedule(path)[clock]
    except (OSError, ValueError, configparser.Error):
        return plain
    day, at = value if isinstance(value, tuple) else ('', value)
    return timed.format(day=day.capitalize(), time=at)


def set_beta_setting(key, on, path='config.ini'):
    """Change one line of config.ini [beta] (the button "Back to stable" switches betaupdates off); the section or
    the line is added when it is missing. All other lines stay exactly as they are."""
    if key not in BETA_KEYS:
        raise ValueError(f"Unknown beta setting '{key}'.")
    _set_switch('beta', beta_section(), key, on, path)


def _set_switch(section, new_section, key, on, path):
    """One yes/no line of a section of config.ini rewritten; new_section: the lines of the section with its
    comments, used when the file has none."""
    _set_line(section, new_section, key, 'yes' if on else 'no', path)


def _set_line(section, new_section, key, value, path):
    """One line "key = value" of a section of config.ini rewritten, or added when it is missing; new_section: the
    lines of the section with its comments, used when the file has none. All other lines stay as they are."""
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip().lower() == f'[{section}]'), None)
    if start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        start = len(lines) + 1
        lines += [''] + new_section
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith('[')), len(lines))
    new = f"{key} = {value}"
    for i in range(start + 1, end):
        name, sign, _ = lines[i].partition('=')
        if sign and name.strip().lower() == key and not lines[i].lstrip().startswith(('#', ';')):
            lines[i] = new
            break
    else:
        last = max((i for i in range(start + 1, end) if lines[i].strip()), default=start)
        lines.insert(last + 1, new)
    _write_lines(path, lines)


def beta_section(patterntraining='no', phases='no', betaupdates='no', pricecheck='no'):
    return BETA_COMMENTS + [f'patterntraining = {patterntraining}', f'phases = {phases}',
                            f'betaupdates = {betaupdates}', f'pricecheck = {pricecheck}']


def _clock(text, key):
    """'9:30' / '09:30' -> '09:30' (format of the schedule package); ValueError for anything else."""
    match = re.fullmatch(r'(\d{1,2}):(\d{2})', text.strip())
    if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
        raise ValueError(f"config.ini [schedule] {key}: '{text.strip()}' is not a time like 09:30")
    return f"{int(match.group(1)):02d}:{match.group(2)}"


def _found(problems, error):
    """One wrong setting: raised (the start of CaSa), or kept in the list problems, so that /status names all of them.
    Both use the same reader, so they can never judge a line differently."""
    if problems is None:
        raise error
    problems.append(file_error_text(error))


def read_schedule(path='config.ini', problems=None):
    """Times from config.ini [schedule] (missing keys: the defaults). daily_analysis is a sorted list,
    the others one time each. ValueError for a wrong time (problems: see _found)."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    times = {}
    for key, default in SCHEDULE_DEFAULTS.items():
        value = config.get('schedule', key, fallback=default).strip() or default
        try:
            if key == 'daily_analysis':
                times[key] = sorted({_clock(part, key) for part in value.split(',') if part.strip()})
                if not times[key]:
                    raise ValueError("config.ini [schedule] daily_analysis: at least one time is needed")
            elif key == 'trading_result':   # "Sunday 12:00" -> ('sunday', '12:00')
                day, _, clock = value.partition(' ')
                if day.strip().lower() not in WEEKDAYS:
                    raise ValueError(f"config.ini [schedule] trading_result: '{value}' is not a day and time "
                                     "like Sunday 12:00")
                times[key] = (day.strip().lower(), _clock(clock, key))
            else:
                times[key] = _clock(value, key)
        except ValueError as error:
            _found(problems, error)
    return times


def read_alert_limits(path='config.ini', problems=None):
    """config.ini [alertsconfig]: {'seven_day_price_change', 'previous_alarm_change', 'total_loss_limit'} as numbers.
    A missing, unreadable or impossible value raises (problems: see _found)."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    limits = {}
    for key in ('seven_day_price_change', 'previous_alarm_change', 'total_loss_limit'):
        try:
            limits[key] = config.getfloat('alertsconfig', key)
        except configparser.NoSectionError as error:
            _found(problems, error)
            return limits
        except configparser.Error as error:
            _found(problems, error)
        except ValueError:
            _found(problems, ValueError(f"config.ini [alertsconfig] {key} is empty or no number (e.g. "
                                        f"{key} = {-5 if key == 'total_loss_limit' else 1})"))
    if not all(math.isfinite(value) for value in limits.values()):
        _found(problems, ValueError('Alarm values must be finite numbers.'))
    if any(limits.get(key, 0) < 0 for key in ('seven_day_price_change', 'previous_alarm_change')):
        _found(problems, ValueError('Alarm thresholds must not be negative.'))
    if limits.get('total_loss_limit', -1) >= 0:
        _found(problems, ValueError('total_loss_limit must be negative, e.g. -5 (= alarm at a total P&L below -5 %).'))
    return limits


# In a group every member could control CaSa and read the holdings (the user, 26/12/2026)
NO_PRIVATE_CHAT = ('config.ini [telegram] chat_id is not the id of a private chat. CaSa works only in a private chat with your bot: in a group '
                   'every member could read your holdings and control CaSa.')


def read_telegram(path='config.ini', problems=None):
    """config.ini [telegram]: {'token', 'chat_id'}. A missing or empty one raises, without its value (problems: see _found)."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    if not config.read(path, encoding='utf-8-sig'):
        raise FileNotFoundError('config.ini not found')
    found = {}
    for key in ('token', 'chat_id'):
        found[key] = config.get('telegram', key, fallback='').strip()
        if not found[key]:
            _found(problems, ValueError(f'config.ini [telegram] {key} is missing or empty.'))
    if found['chat_id'] and not re.fullmatch(r'[1-9][0-9]*', found['chat_id']):   # the id of a group or a channel is negative or a name
        _found(problems, ValueError(NO_PRIVATE_CHAT))
    return found


def update_config(path='config.ini'):
    """Bring an older config.ini up to date (at the start of CaSa), line by line so that the token, the key
    and all comments stay: [alarm] is renamed to [alertsconfig], total_loss_limit is added, [alerts] is
    created or completed, the old infos_for and test_mode are removed and an empty [anthropic] section is added,
    and [beta] with the features in test, both off (an old [patterns] helptrainingpattern becomes patterntraining).
    Returns a list of what was changed."""
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    changes = []
    headers = [line.strip()[1:-1].strip().lower() for line in lines if line.strip().startswith('[')]
    if 'alertsconfig' not in headers:
        for index, line in enumerate(lines):
            if line.strip().lower() == '[alarm]':
                lines[index] = '[alertsconfig]'
                changes.append('section [alarm] renamed to [alertsconfig]')
                break
        else:
            raise ValueError(f"{path}: section [alertsconfig] is missing.")
    start = next(i for i, line in enumerate(lines) if line.strip().lower() == '[alertsconfig]')
    end = start + 1
    while end < len(lines) and not lines[end].strip().startswith('['):
        end += 1
    keys = {line.split('=', 1)[0].strip().lower() for line in lines[start + 1:end]
            if '=' in line and not line.strip().startswith(('#', ';'))}
    if 'total_loss_limit' not in keys:
        insert = end
        while insert > start + 1 and not lines[insert - 1].strip():
            insert -= 1
        lines.insert(insert, LOSS_LIMIT_LINE)
        changes.append('total_loss_limit = -5 added to [alertsconfig]')
        end += 1
    # infos_for (0.1.11 - 0.1.14): replaced by the third value per signal in [alerts]; "portfolio" is kept as
    # portfolio_only for the signals that are infos (after ensure_alert_section below).
    # test_mode (up to 0.1.16): there is no test mode any more, the analyses always run at their times
    infos_portfolio = False
    for index in range(end - 1, start, -1):
        line = lines[index]
        if '=' not in line or line.lstrip().startswith(('#', ';')):
            continue
        key = line.split('=', 1)[0].strip().lower()
        if key == 'infos_for':
            infos_portfolio = line.split('=', 1)[1].split('#', 1)[0].strip().lower() == 'portfolio'
            del lines[index]
            changes.append('infos_for removed (now the third value per signal in [alerts])')
        elif key == 'test_mode':
            del lines[index]
            changes.append('test_mode removed (no test mode any more: the analyses run at their times)')
    if 'anthropic' not in headers:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + ANTHROPIC_SECTION
        changes.append('empty section [anthropic] added (optional Claude API key)')
    if 'schedule' not in headers:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + SCHEDULE_SECTION
        changes.append('section [schedule] added (times of the analyses, changeable)')
    else:
        # up to 0.1.14 the trading result came with the evening summary every day: now once a week
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == '[schedule]')
        end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith('[')), len(lines))
        keys = [line.split('=', 1)[0].strip().lower() for line in lines[start + 1:end] if '=' in line]
        if 'trading_result' not in keys:
            last = max((i for i in range(start + 1, end) if lines[i].strip()), default=start)
            lines.insert(last + 1, TRADING_RESULT_LINE)
            for index in range(start + 1, end):
                if lines[index].strip().startswith('evening_summary') and 'and trading result' in lines[index]:
                    lines[index] = lines[index].replace('ranking, daily P&L and trading result', 'ranking and daily P&L')
            changes.append('[schedule] trading_result = Sunday 12:00 added (trading result once a week)')
        if 'quality_list' not in keys:   # 12/12/2026: the comparison list of the quality figures at night
            end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith('[')), len(lines))
            last = max((i for i in range(start + 1, end) if lines[i].strip()), default=start)
            lines.insert(last + 1, QUALITY_LIST_LINE)
            changes.append('[schedule] quality_list = 03:00 added (figures of the comparison list at night)')
    if 'beta' not in headers:   # 20/12/2026: [beta] with the features in test; [patterns] (14/12) becomes part of it
        start = next((i for i, line in enumerate(lines) if line.strip().lower() == '[patterns]'), None)
        value = 'no'
        if start is not None:
            shutil.copy(path, path + '.bak')   # the old file stays as config.ini.bak
            end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith('[')), len(lines))
            for line in lines[start + 1:end]:
                key, _, rest = line.partition('=')
                if key.strip().lower() == 'helptrainingpattern':
                    value = rest.split('#')[0].split(';')[0].strip() or 'no'
            while end > start + 1 and not lines[end - 1].strip():
                end -= 1
            del lines[start:end]
            if start < len(lines) and not lines[start].strip():
                del lines[start]
            changes.append(f'[patterns] helptrainingpattern moved to [beta] patterntraining = {value} '
                           '(the old file is kept as config.ini.bak)')
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + beta_section(value)
        changes.append('section [beta] added: features in test, phases = no (switch to yes for the phase band above '
                       'daily charts)')
    if 'privacy' not in headers:   # 22/12/2026: [privacy], both switches off
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + privacy_section()
        changes.append('section [privacy] added: hide the amounts of your positions in messages or in the Guide '
                       'request (both off; /settings -> Privacy)')
    if 'reports' not in headers:   # 25/12/2026: [reports], every regular message on as before
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + reports_section()
        changes.append('section [reports] added: the regular messages (evening summary, weekly trading result, '
                       'monthly report, update note), all on as before (/notifications -> Reports)')
    if 'pictures' not in headers:   # 25/12/2026: [pictures], light as before
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [''] + pictures_section()
        changes.append('section [pictures] added: charts and tables stay light (dark: /settings -> Dark mode)')
    # [version] (version number up to 0.0.x, today in main.py): the whole section is removed
    start = next((i for i, line in enumerate(lines) if line.strip().lower() == '[version]'), None)
    if start is not None:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith('[')), len(lines))
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1   # keep the empty line before the next section
        del lines[start:end + (1 if end < len(lines) and not lines[end].strip() else 0)]
        changes.append('old section [version] removed (the version is in main.py)')
    # settings and a comment of very old versions that are no longer used
    unused = [i for i, line in enumerate(lines)
              if line.split('=', 1)[0].strip().lower() in ('one_day_price_change', 'one_day_profit_limit')
              and '=' in line and not line.lstrip().startswith(('#', ';'))
              or line.strip() == '# [symbol] = Investment , Quanity']
    for i in reversed(unused):
        del lines[i]
    if unused:
        while lines and not lines[0].strip():
            lines.pop(0)
        changes.append('unused old lines removed (one_day_price_change, one_day_profit_limit)')
    old_comment = '# the API costs money per request (billed by Anthropic per token)'   # up to 0.1.13
    if old_comment in [line.strip() for line in lines]:
        lines = [line for line in lines if line.strip() != old_comment]
        changes.append('comment about the API costs removed from [anthropic]')
    if changes:
        _write_lines(path, lines)
    changes += ensure_alert_section(path)
    if infos_portfolio:
        kinds = read_alert_settings(path)
        for key in ALERTS:
            if kinds[key] == ('info', 'info'):
                set_alert_setting(key, 'scope', 'portfolio_only', path)
        changes.append('infos_for = portfolio kept: infos only for assets you hold (portfolio_only)')
    return changes


def read_alert_settings(path='config.ini', scopes=False, problems=None):
    """Kinds from config.ini [alerts] (required, see ensure_alert_section): {key: (stocks, crypto)};
    scopes=True: {key: 'all' or 'portfolio_only'} (who gets the signal). problems: see _found."""
    config = configparser.ConfigParser(interpolation=None)
    if not config.read(path, encoding='utf-8-sig'):
        raise FileNotFoundError(f"{path} not found.")
    if not config.has_section('alerts'):
        raise ValueError(f"{path}: section [alerts] is missing (it is created at the start of CaSa).")
    settings = {}
    for key in ALERTS:
        try:
            if not config.has_option('alerts', key):
                raise ValueError(f"{path} [alerts]: line '{key}' is missing (it is added at the start of CaSa).")
            kinds, scope, _old = parse_alert_value(key, config.get('alerts', key))
            settings[key] = scope if scopes else kinds
        except ValueError as error:
            _found(problems, error)
    return settings


def set_alert_setting(key, asset_type, kind, path='config.ini'):
    """Change one value in config.ini [alerts] (for /smart_alert_config). Only this line is rewritten;
    all other lines (token, key, own comments) stay exactly as they are.
    asset_type 'stock' or 'crypto' with kind alarm/info/off, or asset_type 'scope' with kind all/portfolio_only."""
    valid = ALERT_SCOPES if asset_type == 'scope' else ALERT_KINDS
    if key not in ALERTS or asset_type not in ('stock', 'crypto', 'scope') or kind not in valid:
        raise ValueError(f"Unknown alert '{key}', asset type '{asset_type}' or kind '{kind}'.")
    ensure_alert_section(path)
    with open(path, encoding='utf-8-sig') as file:
        lines = file.read().splitlines()
    _start, _end, found = _alert_section(lines)
    index, value = found[key]
    (stock, crypto), scope, _old = parse_alert_value(key, value)
    if asset_type == 'scope':
        scope = kind
    elif asset_type == 'stock':
        stock = kind
    else:
        crypto = kind
    lines[index] = alert_line(key, (stock, crypto), scope)
    _write_lines(path, lines)


# ── The checks of the user's files for /status ────────────────────────────
# title: the part of CaSa; text: what is wrong (lines); fix: what to do; stops: CaSa would not start again with it.
FileProblem = namedtuple('FileProblem', 'title text fix stops', defaults=(False,))
_THEN_RESTART = 'Then send /restart.'


def check_config(path='config.ini'):
    """Every setting of config.ini, read by the functions CaSa itself uses: [FileProblem] in two lists, ('settings', 'alerts').
    No key or token is quoted."""
    settings, alerts = [], []
    try:
        read_telegram(path, problems=[])   # is the file there and readable at all?
    except FileNotFoundError:
        return [FileProblem('config.ini', ['config.ini is missing.'], 'Put the file back: CaSa cannot start without it.', True)], []
    except (OSError, ValueError, configparser.Error) as error:
        return [FileProblem('config.ini', [file_error_text(error)], 'Correct this place in config.ini. CaSa cannot start again '
                            'before that.', True)], []

    def language(path, problems):
        read_review_language(path, problems)
    checks = (
        (settings, 'Telegram', read_telegram, 'Enter token and the id of your private chat in config.ini. Without them CaSa cannot start again.', True),
        (settings, 'Privacy', read_privacy, 'Use yes or no, or tap /settings → Privacy. Until then your amounts are hidden.', False),
        (settings, 'Reports', read_reports, 'Choose it in /notifications → Reports.', False),
        (settings, 'Strategy Guide', language, 'Use en or de. Until then it is English.', False),
        (settings, 'Dark mode', read_picture_mode, 'Tap Dark mode or Light mode in /settings.', False),
        (settings, 'Features in test', read_beta, f'Use yes or no. {_THEN_RESTART}', True),
        (alerts, 'Alarm limits', read_alert_limits, f'Enter a number as in the example. {_THEN_RESTART}', True),
        (alerts, 'Alarms and infos', read_alert_settings, 'Correct the line, or set it in /notifications → Signals.', True),
        (alerts, 'Schedule', read_schedule, f'Use a time between 00:00 and 23:59. {_THEN_RESTART}', True))
    for found, title, read, fix, stops in checks:
        problems = []
        try:
            read(path, problems=problems)
        except (OSError, ValueError, configparser.Error) as error:   # e.g. the whole section is missing
            problems.append(file_error_text(error))
        if problems:
            if title == 'Features in test':   # a wrong betaupdates or pricecheck counts as no (read_beta), the other two stop the start
                stops = any('[beta] betaupdates' not in text and '[beta] pricecheck' not in text for text in problems)
            found.append(FileProblem(title, problems, fix, stops))
    return settings, alerts


def check_transactions(assets=None):
    """(rows, FileProblem or None): every line of transactions.csv and, for each asset, that no more is sold than bought.
    assets: the assets of assets.ini, to name a position without prices."""
    try:
        rows = checked_transactions()
    except (OSError, ValueError) as error:
        text, fix = transactions_problem(error)
        fix = fix.removeprefix('What to do: ').removesuffix(' CaSa does not change the file.')
        return None, FileProblem('Transactions', [text, 'Your plans and stops are still checked, with your last known '
                                                    'positions. CaSa cannot start again until this is corrected.'],
                                 fix[0].upper() + fix[1:])
    lost = sorted(symbol.upper() for kind, symbol in held_assets(rows) if assets is not None and (kind, symbol) not in assets)
    if lost:
        return rows, FileProblem('Positions without prices', [f"You hold {', '.join(lost)}, but assets.ini does not have it: no profit "
                                 'and loss, no Loss limit.'], 'Add it with /new_asset.')
    return rows, None


def check_strategy(assets=None):
    """(targets, own text, risk profile, FileProblem or None) of strategy.txt."""
    try:
        targets, text = read_targets(), sf.everything(read_own())
        profile = read_risk_profile()
    except (OSError, ValueError) as error:
        return {}, '', None, FileProblem('Investment strategy', [file_error_text(error) if not isinstance(error, UnicodeError) else
                                         f'strategy.txt: {file_error_text(error)}'], 'Correct this place in strategy.txt.')
    problems, fixes = [], []
    if targets_too_high(targets):
        problems.append(targets_too_high(targets))
        fixes.append('Lower a target in /strategy.')
    lost = [symbol.upper() for kind, symbol in targets if assets is not None and (kind, symbol) not in assets]
    if lost:
        problems.append(f"Target without an asset in assets.ini: {', '.join(lost)}.")
        fixes.append('Add the asset with /new_asset, or delete the line in strategy.txt.')
    word = re.search(r'^\s*risk profile\s*[:=]\s*([a-z-]+)\s*\.?\s*$', text, re.IGNORECASE | re.MULTILINE)   # one word CaSa does not know
    if word:
        problems.append(f"Risk profile '{word.group(1)}' is unknown.")
        fixes.append(f"Use {', '.join(RISK_PROFILES)}.")
    return targets, text, profile, FileProblem('Investment strategy', problems, ' '.join(fixes)) if problems else None


# ── Sent alarms and reminders (sent_alarms.json) ──────────────────────────
SENT_PATH = 'sent_alarms.json'   # what was sent, so that a restart (update, power cut) sends nothing twice


LOSS_HOLIDAYS = 2   # working days in a row without a price of a stock that count as holidays (Christmas, Easter)


def loss_today():
    """The day of a check of the loss limit."""
    return datetime.now().date()


def loss_gap_text(items):
    """One message about the days on which the loss limit could not be checked (loss_unchecked), '' without any."""
    lines = {}
    for item in items:
        for first, last in item.loss_unchecked:
            lines.setdefault((first, last), []).append(item.search)
    if not lines:
        return ''
    period = lambda first, last: f'{first:%d/%m/%Y}' + (f' to {last:%d/%m/%Y}' if last != first else '')
    return ('<b>Loss limit: days without a check</b>\n'
            + '\n'.join(f"• {period(*days)}: {html.escape(', '.join(names))}" for days, names in sorted(lines.items()))
            + f'\n\nCaSa was off or had no prices, and it looks back {func.LOSS_LOOKBACK_DAYS} days at most. A loss that is over your '
              'limit today is reported all the same. What to do: nothing, or look at the chart with /analyse.')


def read_loss_checks(path=SENT_PATH):
    """{(type, symbol lower): loss_check} of sent_alarms.json. A missing or damaged entry: a first check, without a look back."""
    try:
        with open(path, encoding='utf-8') as file:
            saved = json.load(file).get('loss', {}).items()
    except (OSError, ValueError, AttributeError):   # read_sent logs a damaged file
        return {}
    checks = {}
    for key, entry in saved:
        try:
            pd.Timestamp(entry['day']).date(), pd.Timestamp(entry['checked']).date()
            if key.count('|') >= 1 and math.isfinite(float(entry['limit'])):
                checks[tuple(key.split('|', 1))] = {'day': str(entry['day']), 'checked': str(entry['checked']), 'limit': float(entry['limit'])}
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            func.log_print(f"{path}: the last check of the loss limit is not readable for {key}: {error}", 'WARN')
    return checks


def journal_mark(value):
    """The mark of the last evening message that arrived (journal_news), None when it is not readable."""
    try:
        mark = {'at': float(value['at']), 'last': value['last']}
        datetime.fromtimestamp(mark['at'])
        return mark if isinstance(mark['last'], str) else None
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return None


def read_journal_mark(path=SENT_PATH):
    """The saved mark of sent_alarms.json; a missing or damaged file: None (read_sent logs the fault)."""
    try:
        with open(path, encoding='utf-8') as file:
            return journal_mark(json.load(file).get('journal'))
    except (OSError, ValueError, AttributeError):
        return None


def save_sent(items, events_done, path=SENT_PATH, today=None, pending=None, told_new=(), journal=None):
    """items: [(period 'hh'/'hd', CryptoStock)] - the value of each alarm last sent per asset and period
    (state.alarm_prev, the day of the alarm) and the reminders of today (events_done). pending: {id(item): codes}
    decided in the running analysis and not handed over yet - left out, so that a stop in the middle of sending
    lets the next start decide them again. told_new: {(type, symbol lower)} of the assets named as too new (read_told_new).
    journal: the mark of the last evening message that arrived (journal_news)."""
    alarms, pending = {}, pending or {}
    for period, item in items:
        waiting = {str(code) for code in pending.get(id(item), ())}
        values = {str(code): float(info['value']) for code, info in item.state.alarm_prev.items()
                  if str(code) not in waiting
                  and isinstance(info, dict) and isinstance(info.get('value'), (int, float, np.integer, np.floating))}
        if values:
            alarms[f"{period}|{item.type}|{item.symbol.lower()}"] = values
    day = (today or datetime.now().date()).isoformat()
    loss = {f'{item.type}|{item.symbol.lower()}': item.loss_check for period, item in items
            if period == 'hd' and getattr(item, 'loss_check', None)}
    _write_lines(path, [json.dumps({'day': day, 'events': sorted(events_done), 'alarms': alarms, 'loss': loss,
                                   'new': sorted('|'.join(key) for key in told_new),
                                   **({'journal': journal} if journal else {})}, indent=1)])


def read_sent(path=SENT_PATH, today=None):
    """({(period, type, symbol lower): alarm_prev}, events_done) of sent_alarms.json; the reminders only of the same
    day. A missing or damaged file: nothing (as before, an alarm of the day can come again). With them the alarms and reminders
    that wait in the outbox: CaSa can have stopped before it noted them."""
    alarms, events = _read_sent_file(path, today)
    for about, written in func.outbox_marks():
        try:
            if about[0] == 'event' and datetime.fromtimestamp(written).date() == (today or datetime.now().date()):
                events.add(str(about[1]))
            elif about[0] == 'alarm':
                period, asset_type, symbol, values = about[1:]
                known = alarms.setdefault((period, asset_type, symbol), {})
                for code, value in values.items():   # the value is the time of the alarm: the newest counts
                    known[code] = {'value': max(float(value), known.get(code, {}).get('value', float(value)))}
        except (ValueError, TypeError, IndexError, AttributeError, OSError, OverflowError) as error:
            func.log_print(f"A waiting message does not say what it is about: {error}", 'WARN')
    return alarms, events


def _read_sent_file(path, today):
    try:
        with open(path, encoding='utf-8') as file:
            saved = json.load(file)
        alarms = {tuple(key.split('|', 2)): {code: {'value': float(value)} for code, value in values.items()}
                  for key, values in saved.get('alarms', {}).items() if key.count('|') == 2}
        same_day = saved.get('day') == (today or datetime.now().date()).isoformat()
        return alarms, set(saved.get('events', [])) if same_day else set()
    except FileNotFoundError:
        return {}, set()
    except (OSError, ValueError, TypeError, AttributeError) as error:
        func.log_print(f"{path} not read, alarms of today can come again: {error}", 'WARN')
        return {}, set()


def read_told_new(path=SENT_PATH):
    """{(type, symbol lower)} of the assets whose "too new for an analysis" was said already (sent_alarms.json), so that a restart
    does not repeat it. A missing or damaged file: nothing, the message can come once more (read_sent logs the fault)."""
    try:
        with open(path, encoding='utf-8') as file:
            keys = json.load(file).get('new', [])
        return {tuple(key.split('|', 1)) for key in keys if isinstance(key, str) and '|' in key}
    except (OSError, ValueError, TypeError, AttributeError):
        return set()


# ── Version changes (version_history.csv) ──────────────────────────────────
# One line each time CaSa starts with another version than the last line names (an update, "Back to stable", a new
# installation). The journals have no column for the version and the log is cut at 1 MB: a later look at the alarms
# could not tell which rules were in force on a day. The file is never cut. A CaSa before this file writes no line:
# a time with such a version in between is missing (the line after it names the version before that time).
VERSIONS_PATH = 'version_history.csv'
VERSIONS_HEADER = ['date', 'time', 'version', 'previous']


def note_version(version, path=VERSIONS_PATH, now=None):
    """Adds a line to version_history.csv when the last line names another version (or there is none yet). Returns
    True when a line was written. Never raises and never changes a line that is there: CaSa runs without the file
    (a WARN in the log), a file that cannot be read stays as it is."""
    now = now or datetime.now()
    try:
        try:
            with open(path, encoding='utf-8-sig') as file:
                lines = file.read().splitlines()
        except FileNotFoundError:
            lines = []
        last = ''
        for line in lines:
            fields = [field.strip() for field in line.split(';')]
            if len(fields) >= 3 and fields[2] and fields[2] != VERSIONS_HEADER[2]:
                last = fields[2]
        if last == version:
            return False
        if not any(line.strip() for line in lines):
            lines = [';'.join(VERSIONS_HEADER)]
        lines.append(f"{now:%d/%m/%Y};{now:%H:%M};{version};{last}")
        _write_lines(path, lines)
        return True
    except (OSError, UnicodeError) as error:
        func.log_print(f"{path} not written ({error}): this change of the version stands only in the log", 'WARN')
        return False


# ── Situations (situations.csv) ────────────────────────────────────────────
# Everything the situation search finds on a finished trading day, also what no message shows (the user, 23/12/2026): early
# stages with their figure of every day, whether they were completed or broken off, the phases, and two marks without a number
# (higher high, lower low). Only on this computer, for a later look at what follows what. Dates: "begin" is known only
# afterwards, "recognised" is the first day CaSa could say it: an evaluation counts from "recognised", never from "begin".
SITUATIONS_PATH = 'situations.csv'
SITUATIONS_HEADER = ['type', 'symbol', 'name', 'number', 'situation', 'state', 'begin', 'recognised', 'completed', 'ended',
                     'last_day', 'price', 'days']
OPEN_STATES = ('forming', 'complete')   # then 'broken off' (it never was complete) or 'over'


def read_situations(path=SITUATIONS_PATH):
    """All rows of situations.csv (missing file = none)."""
    try:
        with open(path, newline='', encoding='utf-8-sig') as file:
            reader = csv.DictReader(file, delimiter=';')
            if reader.fieldnames != SITUATIONS_HEADER:
                raise ValueError(f"{path} has a wrong or missing header.")
            return list(reader)
    except FileNotFoundError:
        return []


def store_situations(entries, path=SITUATIONS_PATH):
    """Write the situations of a finished trading day, once per asset and day. entries: [(type, symbol, name, day, close,
    found)], found = func.find_situations() and the phase. Returns the number of changed assets."""
    rows, changed = read_situations(path), 0
    newest, still_open = {}, {}
    for row in rows:
        key = (row['type'], row['symbol'])
        newest[key] = max(newest.get(key, ''), row['last_day'], row['ended'])
        if row['state'] in OPEN_STATES:
            still_open.setdefault(key, []).append(row)
    for asset_type, symbol, name, day, close, found in entries:
        key, day = (asset_type, symbol.lower()), f"{pd.Timestamp(day):%Y-%m-%d}"
        if day <= newest.get(key, ''):   # this day is stored already
            continue
        changed += 1
        current = {row['situation']: row for row in still_open.get(key, [])}
        for one in found:
            forming, row = one.get('percent') is not None, current.pop(one['name'], None)
            since = day if one.get('since') is None else f"{pd.Timestamp(one['since']):%Y-%m-%d}"
            # complete before: a new one of the same kind has its own row (its day is later than the last stored one)
            if row and row['state'] == 'complete' and (forming or one['kind'] not in ('phase', 'mark') and since > row['last_day']):
                row.update(state='over', ended=day)
                row = None
            if row is None:
                row = dict.fromkeys(SITUATIONS_HEADER, '')
                row.update(type=key[0], symbol=key[1], name=name.replace(';', ','), number=one['number'] or '',
                           situation=one['name'], state='forming', begin=since, recognised=day, price=f'{close:.6g}',
                           days=' '.join(f"{pd.Timestamp(when):%Y-%m-%d}={value}" for when, value in one.get('days', [])[:-1]
                                         if f"{pd.Timestamp(when):%Y-%m-%d}" < day))
                rows.append(row)
            if forming:
                row['days'] = f"{row['days']} {day}={one['percent']}".strip()
            elif row['state'] == 'forming':
                row['state'] = 'complete'
                row['completed'] = day
            row['last_day'] = day
        for row in current.values():     # no longer found
            row.update(state='broken off' if row['state'] == 'forming' else 'over', ended=day)
    if changed:
        _write_lines(path, [';'.join(SITUATIONS_HEADER)]
                     + [';'.join(str(row[column]) for column in SITUATIONS_HEADER) for row in rows])
    return changed


# ── Alarm journal (alarm_journal.csv) ──────────────────────────────────────
# Every sent alarm with its price; 20 and 60 values (trading days for stocks, days for crypto) later the
# result is filled in, also compared with the market. This shows over time whether the alarms also work on new data, not only in the backtest.
JOURNAL_PATH = 'alarm_journal.csv'
# 0.1.15 and before: only the result after 20 values (converted at the start by update_journal_header)
JOURNAL_HEADER_0115 = ['date', 'time', 'type', 'symbol', 'name', 'code', 'alarm', 'direction', 'period', 'price',
                       'score', 'watched', 'price_20', 'return_20', 'hit']
# since then also after 60 values and compared with the market (index: ticker of the benchmark, '-' = none)
JOURNAL_HEADER = JOURNAL_HEADER_0115 + ['index', 'excess_20', 'price_60', 'return_60', 'excess_60']
JOURNAL_HORIZONS = (20, 60)   # trading days (crypto: days), as in the backtest; 60 decides
JOURNAL_COSTS = 0.2           # % for buying and selling together, as in the backtest (backtests/common.COSTS)
JOURNAL_MIN_WEEKS = 30        # independent weeks with a result before drawing conclusions (backtest rule 6)
NO_INDEX = '-'                # Bitcoin: no market to compare with, its own change counts
ALARM_NAMES = {'121': 'Positive-5', '141': 'Activity>6', '151': 'Oversold', '201': 'Cross-EMA Sell', '211': 'Loss limit',
               # infos can also be set to 'alarm' in config.ini [alerts]
               '301': 'Cross-EMA Buy', '321': 'Negative-5', '361': '100-day high', '362': '100-day low',
               '331': 'Pattern up', '332': 'Pattern down'}
NO_DIRECTION = {'141'}   # Activity>6 comes on days up and down (since 0.1.42b4): no result, neither up nor down is right
OLD_RULE = ' (old)'      # Activity>6 and Oversold had other rules before 0.1.42: a line of their own (_journal_line)


def read_journal(path=JOURNAL_PATH):
    """All journal rows (missing file = empty journal)."""
    try:
        with open(path, newline='', encoding='utf-8-sig') as file:
            reader = csv.DictReader(file, delimiter=';')
            if reader.fieldnames != JOURNAL_HEADER:
                raise ValueError(f"{path} has a wrong or missing header.")
            return list(reader)
    except FileNotFoundError:
        return []


def _write_journal(rows, path):
    lines = [';'.join(JOURNAL_HEADER)] + [';'.join(str(row.get(column, '')) for column in JOURNAL_HEADER) for row in rows]
    _write_lines(path, lines)


def update_journal_header(path=JOURNAL_PATH):
    """alarm_journal.csv of 0.1.15 and before -> the columns for the market comparison and the 60-day result
    (empty, filled in by journal_update). The old file is kept as alarm_journal.csv.bak.
    Returns True when the file was converted."""
    try:
        with open(path, encoding='utf-8-sig', newline='') as file:
            text = file.read()
    except FileNotFoundError:
        return False
    if text.partition('\n')[0].rstrip('\r') != ';'.join(JOURNAL_HEADER_0115):
        return False
    rows = list(csv.DictReader(text.splitlines(), delimiter=';'))
    _write_text(path + '.bak', text)
    _write_journal(rows, path)
    return True


def _journal_key(row):
    """What makes a row of the journal unique: journal_add records the same alarm of an asset, period and day once."""
    return '|'.join(row.get(column) or '' for column in ('date', 'type', 'symbol', 'code', 'period'))


def journal_sent(row):
    """Day and time an alarm was sent, None for a row of 0.1.48b2 and before: it holds only the time, and its date is the day of the price."""
    try:
        return datetime.strptime(row.get('time') or '', '%d/%m/%Y %H:%M')
    except ValueError:
        return None


def _in_last_day(row, now):
    """Whether a row was recorded in the last 24 hours. A row of 0.1.48b2 and before holds the time of the entry, but the day of the price (for most
    alarms the last finished day): so the day may be the one before, for a stock the last weekday before. In doubt yes."""
    sent = journal_sent(row)
    if sent:
        return sent > now - timedelta(days=1)
    try:
        day = datetime.strptime(row['date'] or '', '%d/%m/%Y').date()
        entry = datetime.combine(now.date(), datetime.strptime(row['time'] or '', '%H:%M').time())
    except ValueError:
        return False
    if entry > now:
        entry -= timedelta(days=1)
    first = entry.date() - timedelta(days=1)
    while row['type'] == 'stock' and first.weekday() >= 5:
        first -= timedelta(days=1)
    return day >= first


def journal_news(mark=None, now=None, path=JOURNAL_PATH):
    """(start, end, since, new mark) for the button Alarm Journal: the rows start to end came after the last evening message that
    arrived. mark: {'at': its time, 'last': its last row}; rows are only ever added at the end, so nothing is counted by a time that the
    journal does not hold. Without a mark, or when its row is gone: the last 24 hours."""
    now = now or datetime.now()
    rows = read_journal(path)
    new_mark = {'at': now.timestamp(), 'last': _journal_key(rows[-1]) if rows else ''}
    if mark:
        start = 0 if not mark['last'] else next(
            (number for number in range(len(rows), 0, -1) if _journal_key(rows[number - 1]) == mark['last']), None)
        if start is not None:
            return start, len(rows), mark['at'], new_mark
    start = next((number for number, row in enumerate(rows) if _in_last_day(row, now)), len(rows))
    return start, len(rows), (now - timedelta(days=1)).timestamp(), new_mark


def journal_entry(row):
    """One alarm for the table (func.create_journal_image): (name, alarm, trigger, price, day, time), all as text. A row of 0.1.48b2 and before
    has no trigger, and only the day of its price without a time. About a position only the percentage in the trigger of the Loss limit."""
    try:
        price = float(row.get('price') or '')
        price = f'{price:,.0f} €' if price >= 10000 else func.format_euro(price) if price >= 1 else f'{price:.4g} €'   # 6 digits are stored
    except ValueError:
        price = '–'
    alarm, _, trigger = (row.get('alarm') or '–').partition(': ')
    hourly = ' · hourly' if (row.get('period') or '').endswith('h') else ''
    sent = journal_sent(row)
    day, time = (f'{sent:%d/%m}', f'{sent:%H:%M}') if sent else ((row.get('date') or '–')[:5], '')
    return row.get('name') or row.get('symbol') or '–', alarm + hourly, trigger or '–', price, day, time


def journal_add(asset_type, symbol, name, code, period, date, price, score, watched, path=JOURNAL_PATH, trigger=''):
    """Record one sent alarm (the market to compare with is looked up with the first result). The same alarm of
    the same asset, period and day is recorded once (e.g. sent again after a restart). Returns True if recorded.
    trigger: why it came. It stands behind the name of the alarm, and the day of sending before the time: no new column, because
    an older CaSa refuses a journal with a column it does not know."""
    rows = read_journal(path)
    day = pd.Timestamp(date).strftime('%d/%m/%Y')
    if any(row['date'] == day and row['type'] == asset_type and row['symbol'] == symbol.lower()
           and row['code'] == str(code) and row['period'] == period for row in rows):
        return False
    trigger = ' '.join(str(trigger).replace(';', ',').split())
    rows.append({'date': day, 'time': datetime.now().strftime('%d/%m/%Y %H:%M'),
                 'type': asset_type, 'symbol': symbol.lower(), 'name': ' '.join(str(name).replace(';', ',').split()),
                 'code': code, 'alarm': ALARM_NAMES.get(code, code) + (f': {trigger}' if trigger else ''), 'direction': 'none' if code in NO_DIRECTION else 'buy' if code.startswith('1') else 'sell',
                 'period': period, 'price': f"{float(price):.6g}", 'score': score, 'watched': int(bool(watched))})
    _write_journal(rows, path)
    return True


def alarm_counts(days=7, today=None, path=JOURNAL_PATH):
    """{(type, symbol): alarms of the last `days` calendar days with today} for the Daily Screening, from the alarm journal: no infos.
    A line without a readable date is left out; raises ValueError or OSError when the file cannot be read."""
    first = (today or datetime.now().date()) - timedelta(days=days - 1)
    counts = {}
    for row in read_journal(path):
        try:
            day = datetime.strptime(row['date'] or '', '%d/%m/%Y').date()
        except ValueError:
            continue
        if day >= first:
            key = (row['type'], (row['symbol'] or '').lower())
            counts[key] = counts.get(key, 0) + 1
    return counts


def _journal_excess(row, start, end_day, change, benchmark, dividends=None):
    """Change of the asset minus the change of its market over the same days (both in euro), '' if unknown. A market
    with dividends (DAX, a fund ...; func.with_dividends): the dividends of the asset in between count too."""
    if row['index'] == NO_INDEX:
        return f"{change:.2f}"
    if not row['index']:
        return ''
    if dividends is not None and len(dividends) and func.with_dividends(row['index']):
        days = pd.to_datetime(dividends.index)
        paid = float(dividends[(days > start) & (days <= end_day)].sum())
        change += paid / float(row['price']) * 100
    try:
        closes = benchmark(row['index'])
        before, after = closes[closes.index <= start], closes[closes.index <= end_day]
        if before.empty or after.empty:
            return ''
        return f"{change - (float(after.iloc[-1]) / float(before.iloc[-1]) - 1) * 100:.2f}"
    except Exception as error:   # market data missing: tried again at the next update
        func.log_print(f"Alarm journal: no market comparison for {row['symbol']} ({error})", func.level_of(error))
        return ''


def journal_update(prices, path=JOURNAL_PATH, benchmark=None, index_of=None, dividends=None):
    """Fill in the results of open alarms once 20 and 60 later prices exist: the change and the change
    compared with the market. prices: {(type, symbol lower): daily price series}; benchmark(ticker): daily
    closes of the market in euro; index_of(type, symbol): ticker of the market ('-' for none); dividends:
    {(type, symbol lower): dividend per share in euro by ex-date} (counted against a market with dividends).
    Returns the number of results filled in now."""
    benchmark = benchmark or func.benchmark_eur_closes
    index_of = index_of or func.journal_index
    rows = read_journal(path)
    done = 0
    changed = False
    for row in rows:
        series = prices.get((row['type'], row['symbol']))
        start = pd.to_datetime(row['date'], format='%d/%m/%Y')
        if series is None or series.empty or series.index[0] > start:
            continue   # the series must reach back to the alarm day, otherwise the later values are not the next ones
        later = series[series.index > start]
        for horizon in JOURNAL_HORIZONS:
            if len(later) < horizon:
                continue
            if row[f'return_{horizon}'] and row[f'excess_{horizon}']:
                continue
            if not row['index']:
                try:
                    row['index'] = index_of(row['type'], row['symbol']) or NO_INDEX
                except Exception as error:   # tried again at the next update
                    func.log_print(f"Alarm journal: no market for {row['symbol']} ({error})", func.level_of(error))
            end_day, end = later.index[horizon - 1], float(later.iloc[horizon - 1])
            # the alarm's price in today's shares: the later prices are per share after a stock split
            change = (end / (float(row['price']) / split_ratio(row['type'], row['symbol'], start)) - 1) * 100
            if not row[f'return_{horizon}']:
                row[f'price_{horizon}'], row[f'return_{horizon}'] = f"{end:.6g}", f"{change:.2f}"
                if horizon == 20 and row['direction'] != 'none':
                    row['hit'] = int(change > 0 if row['direction'] == 'buy' else change < 0)
                done += 1
            row[f'excess_{horizon}'] = _journal_excess(row, start, end_day, change, benchmark,
                                                       (dividends or {}).get((row['type'], row['symbol'])))
            changed = True
    if changed:
        _write_journal(rows, path)
    return done


def _journal_line(row):
    """(key, name) of the line of the report. The rules of Activity>6 and Oversold changed with 0.1.38 and 0.1.42; the rows
    before 0.1.42 have a score without "/15" (Activity>6: also a direction) and do not mix with those of today."""
    code, name = row['code'], ALARM_NAMES.get(row['code'], row['alarm'])
    old = (code in NO_DIRECTION and row['direction'] != 'none') or (code == '151' and '/' not in row['score'])
    return (code + OLD_RULE, name.partition('>')[0] + OLD_RULE) if old else (code, name)


def journal_waiting(asset_type, symbol, path=JOURNAL_PATH):
    """The number of alarms of one asset without their last result, counted as in journal_report."""
    return sum(1 for row in read_journal(path) if (row['type'], row['symbol']) == (asset_type, symbol.lower())
               and not row[f'return_{max(JOURNAL_HORIZONS)}'])


def journal_stats(path=JOURNAL_PATH):
    """Per alarm: count, weeks with alarms, and per horizon the weeks with a result and the average excess
    over the market in the alarm direction after costs. Alarms of one calendar week count once (mean of the
    week): they often come from the same market move (backtest rule 6)."""
    rows = read_journal(path)
    stats = {}
    for row in rows:
        key, name = _journal_line(row)
        entry = stats.setdefault(key, {'alarm': name, 'count': 0, 'weeks': set(), 'waiting': 0,
                                               'cases': {h: {} for h in JOURNAL_HORIZONS}})
        entry['count'] += 1
        week = pd.to_datetime(row['date'], format='%d/%m/%Y').isocalendar()[:2]
        entry['weeks'].add(week)
        if not row[f'return_{max(JOURNAL_HORIZONS)}']:
            entry['waiting'] += 1
        sign = -1 if row['direction'] == 'sell' else 1   # sell: falling more than the market is good
        for horizon in JOURNAL_HORIZONS:
            if row[f'excess_{horizon}']:
                entry['cases'][horizon].setdefault(week, []).append(sign * float(row[f'excess_{horizon}']) - JOURNAL_COSTS)
    for code, entry in stats.items():
        entry['weeks'] = len(entry['weeks'])
        for horizon in JOURNAL_HORIZONS:
            weekly = [sum(values) / len(values) for values in entry['cases'][horizon].values()]
            entry[f'done_{horizon}'] = len(weekly)
            entry[f'excess_{horizon}'] = sum(weekly) / len(weekly) if weekly and code not in NO_DIRECTION else None
        del entry['cases']
    first = min((pd.to_datetime(row['date'], format='%d/%m/%Y') for row in rows), default=None)
    return stats, first


def journal_sources(rows, column):
    """The data sources of a journal: only rows with a figure in this column count."""
    return ds.of_kinds({row.get('type') for row in rows if row.get(column)})


def journal_report(path=JOURNAL_PATH):
    """Telegram text (HTML) with the journal statistics."""
    stats, first = journal_stats(path)
    if not stats:
        return '<b>Alarm journal</b>\nNo alarms recorded yet.'
    final = max(JOURNAL_HORIZONS)
    order = [key for code in ALARM_NAMES for key in (code, code + OLD_RULE) if key in stats]
    order += sorted(set(stats) - set(order))
    number = lambda value: f"{value:+.1f}" if value is not None else '–'
    lines = [f"{'Alarm':<14}{'n':>4} {'weeks':>5}{'20d':>6}{'60d':>6}"]   # at most 36 characters: a phone breaks longer lines
    for code in order:
        e = stats[code]
        weeks = f"{e[f'done_{final}']}/{e['weeks']}"
        lines.append(f"{e['alarm'][:14]:<14}{e['count']:>4} {weeks:>5}{number(e['excess_20']):>6}"
                     f"{number(e['excess_60']):>6}")
    waiting = sum(e['waiting'] for e in stats.values())
    text = (f"<b>Alarm journal</b> since {first:%d/%m/%Y}\n<pre>" + '\n'.join(lines) + "</pre>\n"
            f"{waiting} alarms still waiting for their {final}-day result.")
    if min((e[f'done_{final}'] for code, e in stats.items() if code not in NO_DIRECTION), default=JOURNAL_MIN_WEEKS) < JOURNAL_MIN_WEEKS:
        text += (f"\n<i>Still few results: wait for about {JOURNAL_MIN_WEEKS} weeks with a result per alarm "
                 f"before drawing conclusions.</i>")
    return f"{text}\n{ds.below(func.JOURNAL_HELP, journal_sources(read_journal(path), 'return_20'))}"


# ── Pattern labels (folder pattern_labels) ────────────────────────────────
# Three buttons below every chart that shows a chart pattern (alarms, infos, /analyse, plan and date alerts): the
# user's verdict clear / borderline / wrong. Below a daily chart without a pattern "There is a pattern" (asks which
# one: a pattern CaSa missed) and "No pattern" - also below crypto daily charts, where CaSa does not search (the
# user's wish, 14/12/2026). After a tap one button "Revise: <answer>" takes the answer back (the user's wish). Only
# with config.ini [patterns] helptrainingpattern = yes; the chart and its text stay as before. The values the pattern was found
# in are saved when the chart is sent (pending) and kept with the verdict when a button is tapped: real judged charts
# to train and test a pattern model later (docs/dev/backtesting.md, 14/12/2026: models trained on synthetic charts
# were not better than CaSa's rules, mainly for lack of real judged charts).
PATTERN_LABEL_DIR = 'pattern_labels'
PATTERN_VERDICTS = {'c': 'clear', 'b': 'borderline', 'w': 'wrong'}
# the patterns CaSa knows, for "There is a pattern" (the chart had none); kept in pattern_labels/missed
MISSED_PATTERNS = {'dt': 'Double Top', 'db': 'Double Bottom', 'tt': 'Triple Top', 'tb': 'Triple Bottom',
                   'hs': 'Head and Shoulders', 'ih': 'Inverse Head and Shoulders'}
MISSED_BUTTON = 'There is a pattern'
NO_PATTERN_CODE = 'n'   # "No pattern": kept in pattern_labels/no_pattern
PATTERN_PENDING_DAYS = 30   # a chart not judged within 30 days is deleted again
PATTERN_LABEL_HEADER = ['judged', 'id', 'type', 'symbol', 'name', 'pattern', 'status', 'chart_date', 'verdict',
                        'file']


def read_beta(path='config.ini', problems=None):
    """config.ini [beta]: {'patterntraining': bool, 'phases': bool, 'betaupdates': bool, 'pricecheck': bool} (missing = no).
    A value other than yes/no (on/off, true/false, 1/0) raises ValueError - except for betaupdates and pricecheck: an
    unreadable value there means no (the safe side) and is only logged."""
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read(path, encoding='utf-8-sig')
    found = {}
    for key in BETA_KEYS:
        try:
            found[key] = config.getboolean('beta', key, fallback=False)
        except ValueError:
            if key in ('betaupdates', 'pricecheck') and problems is None:
                func.log_print(f"config.ini [beta] {key} must be yes or no, not '{config.get('beta', key)}': "
                               + ('only stable versions are offered' if key == 'betaupdates' else 'it stays off'), 'WARN')
                found[key] = False
                continue
            _found(problems, ValueError(f"config.ini [beta] {key} must be yes or no, not "
                                        f"'{config.get('beta', key)}'."))
    return found


def read_help_training_pattern(path='config.ini'):
    """config.ini [beta] patterntraining: True = the verdict buttons below chart patterns."""
    return read_beta(path)['patterntraining']


def _clean_pending(pending):
    """Delete pending charts that were not judged within PATTERN_PENDING_DAYS."""
    limit = datetime.now().timestamp() - PATTERN_PENDING_DAYS * 86400
    for entry in os.scandir(pending):
        if entry.is_file() and entry.stat().st_mtime < limit:
            os.remove(entry.path)


def pattern_buttons(asset_type, symbol, name, pattern, prices, image=None, folder=PATTERN_LABEL_DIR):
    """Save the closing prices of a daily chart, the pattern (if any) and a copy of the chart image as pending and
    return the buttons: the three verdicts below a pattern, "There is a pattern" and "No pattern" below a chart
    without one (crypto: CaSa does not search, 'searched' False). [] when the user does not take part (config.ini
    [patterns] helptrainingpattern = yes), for hourly charts (prices None) or when saving fails (the message goes
    out anyway). prices: the values of the daily chart (columns Date and Price; the ones chart_pattern saw); the
    pattern's points count back from the last."""
    if not func.help_training_pattern or prices is None or len(prices) == 0:
        return []
    try:
        pending = os.path.join(folder, 'pending')
        os.makedirs(pending, exist_ok=True)
        _clean_pending(pending)
        pattern_id = uuid.uuid4().hex[:12]
        dates = [pd.Timestamp(day).strftime('%Y-%m-%d') for day in prices['Date']]
        def on(ago):   # the date of a pattern point (points count back from the last value)
            index = len(dates) - 1 - int(ago)
            if not 0 <= index < len(dates):
                raise IndexError(f"a pattern point {ago} values back, but only {len(dates)} values")
            return dates[index]
        snapshot = {'id': pattern_id, 'created': datetime.now().strftime('%Y-%m-%d %H:%M'), 'type': asset_type,
                    'symbol': symbol, 'name': name, 'searched': func.pattern_charts(asset_type, True),
                    'found_by': 'CaSa' if pattern else 'nobody',
                    'pattern': pattern['name'] if pattern else None, 'status': pattern['status'] if pattern else None,
                    'chart_date': dates[-1],
                    'points': [[on(ago), round(float(value), 6)] for ago, value in pattern['points']] if pattern else [],
                    'neck': [[on(ago), round(float(value), 6)] for ago, value in pattern['neck']] if pattern else [],
                    'dates': dates, 'closes': [round(float(value), 6) for value in prices['Price']]}
        with open(os.path.join(pending, pattern_id + '.json'), 'w', encoding='utf-8') as file:
            json.dump(snapshot, file, ensure_ascii=False)
        if image and os.path.exists(image):
            shutil.copyfile(image, os.path.join(pending, pattern_id + '.png'))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        func.log_print(f"Pattern of {symbol} not saved for a verdict: {error}", 'WARN')
        return []
    return verdict_row(pattern_id) if pattern else no_pattern_row(pattern_id)


def verdict_row(pattern_id):
    """The three buttons below a chart with CaSa's pattern: the user's verdict on it."""
    return [[('Pattern: clear', f'pat|{pattern_id}|c'), ('borderline', f'pat|{pattern_id}|b'),
             ('wrong', f'pat|{pattern_id}|w')]]


def no_pattern_row(pattern_id):
    """The buttons below a chart in which CaSa found no pattern: "There is a pattern" (then which one) and "No
    pattern"."""
    return [[(MISSED_BUTTON, f'patm|{pattern_id}'), ('No pattern', f'pat|{pattern_id}|{NO_PATTERN_CODE}')]]


def missed_pattern_rows(pattern_id):
    """After "There is a pattern": the six patterns CaSa knows as buttons (the long names one per row) and Cancel."""
    choice = lambda code: (MISSED_PATTERNS[code], f'pat|{pattern_id}|{code}')
    return [[choice('dt'), choice('db')], [choice('tt'), choice('tb')], [choice('hs')], [choice('ih')],
            [('Cancel', f'patx|{pattern_id}')]]


def save_pattern_label(pattern_id, code, folder=PATTERN_LABEL_DIR):
    """Keep a pending chart with the user's answer: code c, b or w = the verdict on CaSa's pattern, kept in
    pattern_labels/<verdict>/; a code of MISSED_PATTERNS = the pattern the user saw in a chart without one, kept in
    pattern_labels/missed/; NO_PATTERN_CODE = no pattern there either, kept in pattern_labels/no_pattern/. The values
    (JSON, now with the answer) and the image go there, one line to pattern_labels/labels.csv. Returns what was
    saved (the verdict, the pattern's name or 'no pattern'), or None when the chart is not pending (answered already
    below another message of the same chart, or older than PATTERN_PENDING_DAYS) or the code does not fit the chart
    (a verdict needs CaSa's pattern, the other answers a chart without one)."""
    verdict, missed = PATTERN_VERDICTS.get(code), MISSED_PATTERNS.get(code)
    none = code == NO_PATTERN_CODE
    if (verdict is None and missed is None and not none) or not re.fullmatch(r'[0-9a-f]{12}', str(pattern_id)):
        return None
    pending = os.path.join(folder, 'pending')
    source = os.path.join(pending, pattern_id + '.json')
    try:
        with open(source, encoding='utf-8') as file:
            snapshot = json.load(file)
    except FileNotFoundError:
        return None
    if (verdict is None) == (snapshot.get('pattern') is not None):
        return None
    if missed:
        verdict = 'missed'
        snapshot.update(pattern=missed, found_by='user')
    elif none:
        verdict = 'no_pattern'
    snapshot['verdict'] = verdict
    snapshot['judged'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    target = os.path.join(folder, verdict)
    os.makedirs(target, exist_ok=True)
    base = '_'.join([snapshot['chart_date'], re.sub(r'[^A-Za-z0-9.-]', '', str(snapshot['symbol'])) or 'asset',
                     str(snapshot['pattern'] or 'no pattern').replace(' ', '-'), pattern_id])
    with open(os.path.join(target, base + '.json'), 'w', encoding='utf-8') as file:
        json.dump(snapshot, file, ensure_ascii=False)
    image = os.path.join(pending, pattern_id + '.png')
    if os.path.exists(image):
        os.replace(image, os.path.join(target, base + '.png'))
    os.remove(source)
    row = {'judged': snapshot['judged'], 'id': pattern_id, 'type': snapshot['type'], 'symbol': snapshot['symbol'],
           'name': snapshot['name'], 'pattern': snapshot['pattern'] or '', 'status': snapshot['status'] or '',
           'chart_date': snapshot['chart_date'], 'verdict': verdict, 'file': f"{verdict}/{base}"}
    path = os.path.join(folder, 'labels.csv')
    new = not os.path.exists(path)
    with open(path, 'a', encoding='utf-8', newline='') as file:
        if new:
            file.write(';'.join(PATTERN_LABEL_HEADER) + '\n')
        file.write(';'.join(' '.join(str(row[column]).replace(';', ',').split()) for column in PATTERN_LABEL_HEADER)
                   + '\n')
    return missed or ('no pattern' if none else verdict)


def revise_pattern_label(pattern_id, folder=PATTERN_LABEL_DIR):
    """Take an answer back ("Revise: ..." below the chart): the kept chart goes back to pattern_labels/pending
    without the answer (a pattern the user named is taken off again) and its line leaves labels.csv. Returns the
    buttons to answer again (verdict_row or no_pattern_row), or None when the answer is not there any more (taken
    back already, or its file was moved or deleted)."""
    if not re.fullmatch(r'[0-9a-f]{12}', str(pattern_id)):
        return None
    saved = None
    for answer in list(PATTERN_VERDICTS.values()) + ['missed', 'no_pattern']:
        target = os.path.join(folder, answer)
        if os.path.isdir(target):
            saved = next((os.path.join(target, name) for name in os.listdir(target)
                          if name.endswith(f'_{pattern_id}.json')), None)
        if saved:
            break
    if not saved:
        return None
    with open(saved, encoding='utf-8') as file:
        snapshot = json.load(file)
    if snapshot.pop('verdict', None) == 'missed':
        snapshot.update(pattern=None, found_by='nobody')
    snapshot.pop('judged', None)
    pending = os.path.join(folder, 'pending')
    os.makedirs(pending, exist_ok=True)
    with open(os.path.join(pending, pattern_id + '.json'), 'w', encoding='utf-8') as file:
        json.dump(snapshot, file, ensure_ascii=False)
    image = saved[:-len('.json')] + '.png'
    if os.path.exists(image):
        back = os.path.join(pending, pattern_id + '.png')
        os.replace(image, back)
        os.utime(back)   # pending again for PATTERN_PENDING_DAYS from now, like the JSON
    os.remove(saved)
    path = os.path.join(folder, 'labels.csv')
    if os.path.exists(path):
        with open(path, encoding='utf-8', newline='') as file:
            lines = file.read().splitlines(keepends=True)
        kept = [line for number, line in enumerate(lines) if number == 0 or line.split(';')[1:2] != [pattern_id]]
        with open(path, 'w', encoding='utf-8', newline='') as file:
            file.writelines(kept)
    return verdict_row(pattern_id) if snapshot.get('pattern') else no_pattern_row(pattern_id)


# ── Guide journal (guide_journal.csv) ──────────────────────────────────────
# Every Guide verdict (/ai_api_guide) with the last close of its asset; 4 and 13 weeks later the change of the
# asset and of its market is filled in. This shows over time whether the Guide's calls (Buy, Wait, ...) tell
# good and bad moments apart - like the alarm journal for the alarms.
GUIDE_JOURNAL_PATH = 'guide_journal.csv'
GUIDE_JOURNAL_HEADER_0135 = ['date', 'time', 'type', 'symbol', 'name', 'verdict', 'held', 'price', 'model', 'index',
                             'price_4w', 'return_4w', 'excess_4w', 'price_13w', 'return_13w', 'excess_13w']
# From 0.1.36: method (1 = the decision words Buy, Wait ..., 2 = the opportunity rating), kind (initial or
# follow-up), the price condition and the potential/risk ratio at the time of the answer, and the lowest and
# highest close on the way to each result (in % of the price of the answer).
# stop: stop-plan of the active plan at the answer; stop_hit: the day of the first daily close below it within 13
# weeks ('no' when none came). low/high: closes; daylow/dayhigh: the lows and highs inside the trading days
# (stocks; empty where CaSa has only one price per day, e.g. crypto).
GUIDE_JOURNAL_HEADER_0139 = GUIDE_JOURNAL_HEADER_0135 + ['method', 'kind', 'condition', 'ratio', 'low_4w', 'high_4w',
                                                         'low_13w', 'high_13w', 'stop', 'stop_hit', 'daylow_4w',
                                                         'dayhigh_4w', 'daylow_13w', 'dayhigh_13w']
# From 0.1.40: plan = what the answer did about a plan (GUIDE_PLANS), plan_reason = the Guide's own sentence
# behind "No plan:" / "Plan unchanged:" or why a block could not be saved. Shows how often a plan is suggested.
GUIDE_JOURNAL_HEADER = GUIDE_JOURNAL_HEADER_0139 + ['plan', 'plan_reason']
GUIDE_PLANS = ('suggested', 'unchanged', 'none', 'not usable')
GUIDE_RATINGS = ('Attractive', 'Balanced', 'Unattractive', 'Insufficient data')   # method 2
GUIDE_WEEKS = (4, 13)   # calendar weeks after the verdict: the first close on or after that day counts
GUIDE_VERDICTS = ('Buy', 'Add', 'Wait', 'Hold', 'Reduce', 'Postpone')   # the decision words of the Guide task


def guide_verdict(text):
    """The decision of a Guide answer: the first word of its first headline ('# Wait: no retest yet' -> 'Wait'),
    None when it is not one of GUIDE_VERDICTS."""
    for line in text.splitlines():
        if line.lstrip().startswith('#'):
            words = line.strip().lstrip('#').strip().split()
            word = words[0].strip('*,.:').capitalize() if words else ''
            return word if word in GUIDE_VERDICTS else None
    return None


def guide_rating(text):
    """The opportunity rating of a Guide answer: its line 'Opportunity: Attractive' (also bold or as a list
    item) -> 'Attractive'; None without such a line or with another word."""
    match = re.search(r'^[\s*_>#-]*Opportunity[*_]*\s*:\s*[*_]*\s*([A-Za-z ]+)', text or '', re.IGNORECASE | re.MULTILINE)
    word = ' '.join(match.group(1).split()).lower() if match else ''
    return next((rating for rating in GUIDE_RATINGS if rating.lower() == word), None)


def guide_plan_reason(text, word):
    """The Guide's own sentence behind 'No plan:' or 'Plan unchanged:' (word) in its answer, at most 160
    characters and without ';' (the journal's separator); '' when the answer has no such sentence."""
    match = re.search(rf'{re.escape(word)}\s*[*_]*\s*:\s*[*_]*\s*(.+)', text or '', re.IGNORECASE)
    reason = ' '.join(match.group(1).replace(';', ',').replace('*', '').split()) if match else ''
    return reason[:160]


def update_guide_journal_header(path=GUIDE_JOURNAL_PATH):
    """guide_journal.csv of an older CaSa -> today's columns; the new ones stay empty. Rows of 0.1.35 and before
    are method 1 and stay as they are. The old file is kept as guide_journal.csv.bak. Returns True when the file
    was converted."""
    try:
        with open(path, encoding='utf-8-sig', newline='') as file:
            text = file.read()
    except FileNotFoundError:
        return False
    header = text.partition('\n')[0].rstrip('\r')
    if header not in (';'.join(GUIDE_JOURNAL_HEADER_0135), ';'.join(GUIDE_JOURNAL_HEADER_0139)):
        return False
    rows = list(csv.DictReader(text.splitlines(), delimiter=';'))
    for row in rows:
        if header == ';'.join(GUIDE_JOURNAL_HEADER_0135):
            row['method'] = '1'
    _write_text(path + '.bak', text)
    _write_guide_journal(rows, path)
    return True


def read_guide_journal(path=GUIDE_JOURNAL_PATH):
    """All Guide journal rows (missing file = empty journal)."""
    try:
        with open(path, newline='', encoding='utf-8-sig') as file:
            reader = csv.DictReader(file, delimiter=';')
            if reader.fieldnames != GUIDE_JOURNAL_HEADER:
                raise ValueError(f"{path} has a wrong or missing header.")
            return list(reader)
    except FileNotFoundError:
        return []


def _write_guide_journal(rows, path):
    _write_lines(path, [';'.join(GUIDE_JOURNAL_HEADER)] +
                 [';'.join(str(row.get(column, '')) for column in GUIDE_JOURNAL_HEADER) for row in rows])


def guide_journal_add(asset_type, symbol, name, verdict, held, date, price, model, path=GUIDE_JOURNAL_PATH,
                      method=1, kind='', condition='', ratio=None, stop=None, plan='', plan_reason=''):
    """Record one Guide verdict with the last close CaSa has for the asset (date and price of that close).
    A second verdict for the same asset and close replaces the first: only the latest decision counts.
    method 2: verdict is the opportunity rating; kind 'initial' or 'follow-up', condition the price condition
    and ratio the potential/risk ratio at that time (None without a risk level), stop the stop-plan of the
    active plan (None without one). plan: what the answer did about a plan (GUIDE_PLANS), plan_reason: why."""
    day = pd.Timestamp(date).strftime('%d/%m/%Y')
    rows = [row for row in read_guide_journal(path)
            if (row['date'], row['type'], row['symbol']) != (day, asset_type, symbol.lower())]
    rows.append({'date': day, 'time': datetime.now().strftime('%H:%M'), 'type': asset_type, 'symbol': symbol.lower(),
                 'name': ' '.join(str(name).replace(';', ',').split()), 'verdict': verdict, 'held': int(bool(held)),
                 'price': f"{float(price):.6g}", 'model': str(model).replace(';', ','), 'method': str(method),
                 'kind': kind, 'condition': condition, 'ratio': '' if ratio is None else f"{ratio:.2f}",
                 'stop': '' if stop is None else f"{float(stop):.6g}",
                 'plan': plan if plan in GUIDE_PLANS else '',
                 'plan_reason': ' '.join(str(plan_reason).replace(';', ',').split())[:160]})
    _write_guide_journal(rows, path)


def guide_journal_update(prices, path=GUIDE_JOURNAL_PATH, benchmark=None, index_of=None, dividends=None,
                         ranges=None):
    """Fill in the results of Guide verdicts once a close 4 and 13 weeks later exists: the change and the
    change compared with the market (as journal_update). prices: {(type, symbol lower): daily price series}.
    ranges: {(type, symbol lower): daily_ranges} - the lowest low and highest high inside the trading days on the
    way (daylow, dayhigh), where CaSa has them. A row with a stop gets stop_hit: the day of the first daily close
    below it within 13 weeks, 'no' once the 13 weeks passed without one.
    Returns the number of results filled in now."""
    benchmark = benchmark or func.benchmark_eur_closes
    index_of = index_of or func.journal_index
    rows = read_guide_journal(path)
    done, changed = 0, False
    for row in rows:
        series = prices.get((row['type'], row['symbol']))
        start = pd.to_datetime(row['date'], format='%d/%m/%Y')
        if series is None or series.empty:
            continue
        # price and stop of the answer in today's shares: the later prices are per share after a stock split
        ratio = split_ratio(row['type'], row['symbol'], start)
        base = float(row['price']) / ratio
        if row.get('stop') and not row.get('stop_hit') and series.index[0] <= start:
            last = start + pd.Timedelta(weeks=max(GUIDE_WEEKS))
            way = series[(series.index > start) & (series.index <= last)].astype(float)
            below = way[way < float(row['stop']) / ratio]
            if not below.empty:
                row['stop_hit'], changed = f"{below.index[0]:%d/%m/%Y}", True
            elif series.index[-1] >= last:
                row['stop_hit'], changed = 'no', True
        for weeks in GUIDE_WEEKS:
            due = start + pd.Timedelta(weeks=weeks)
            # the series must reach back to the due day, otherwise its first later close is not the next one
            if series is None or series.empty or series.index[0] > due:
                continue
            later = series[series.index >= due]
            if later.empty or (row[f'return_{weeks}w'] and row[f'excess_{weeks}w']):
                continue
            if not row['index']:
                try:
                    row['index'] = index_of(row['type'], row['symbol']) or NO_INDEX
                except Exception as error:   # tried again at the next update
                    func.log_print(f"Guide journal: no market for {row['symbol']} ({error})", func.level_of(error))
            end_day, end = later.index[0], float(later.iloc[0])
            change = (end / base - 1) * 100
            if not row[f'return_{weeks}w']:
                row[f'price_{weeks}w'], row[f'return_{weeks}w'] = f"{end:.6g}", f"{change:.2f}"
                done += 1
            if not row.get(f'low_{weeks}w'):   # the way there: lowest and highest close after the answer
                way = series[(series.index > start) & (series.index <= end_day)].astype(float)
                if not way.empty:
                    row[f'low_{weeks}w'] = f"{(way.min() / base - 1) * 100:.2f}"
                    row[f'high_{weeks}w'] = f"{(way.max() / base - 1) * 100:.2f}"
                days = (ranges or {}).get((row['type'], row['symbol']))
                if days is not None and not days.empty:
                    days = days[(days.index > start) & (days.index <= end_day)]
                    if not days.empty and days['low'].notna().any() and days['high'].notna().any():
                        row[f'daylow_{weeks}w'] = f"{(days['low'].min() / base - 1) * 100:.2f}"
                        row[f'dayhigh_{weeks}w'] = f"{(days['high'].max() / base - 1) * 100:.2f}"
            row[f'excess_{weeks}w'] = _journal_excess(row, start, end_day, change, benchmark,
                                                      (dividends or {}).get((row['type'], row['symbol'])))
            changed = True
    if changed:
        _write_guide_journal(rows, path)
    return done


def guide_journal_stats(path=GUIDE_JOURNAL_PATH):
    """Per verdict: count, weeks with verdicts, verdicts still waiting for the 13-week result, and per horizon
    the weeks with a result and the average change compared with the market. Verdicts of one calendar week count
    once (mean of the week): they often follow the same market move (backtest rule 6)."""
    rows = read_guide_journal(path)
    stats = {}
    final = max(GUIDE_WEEKS)
    for row in rows:
        entry = stats.setdefault(row['verdict'], {'count': 0, 'weeks': set(), 'waiting': 0, 'assets': set(),
                                                  'cases': {w: {} for w in GUIDE_WEEKS}, 'lows': {}})
        entry['assets'].add((row['type'], row['symbol']))
        entry['count'] += 1
        week = pd.to_datetime(row['date'], format='%d/%m/%Y').isocalendar()[:2]
        entry['weeks'].add(week)
        entry['waiting'] += not row[f'return_{final}w']
        for weeks in GUIDE_WEEKS:
            if row[f'excess_{weeks}w']:
                entry['cases'][weeks].setdefault(week, []).append(float(row[f'excess_{weeks}w']))
        if row.get(f'low_{final}w'):
            entry['lows'].setdefault(week, []).append(float(row[f'low_{final}w']))
    for entry in stats.values():
        entry['weeks'] = len(entry['weeks'])
        entry['assets'] = len(entry['assets'])
        lows = [sum(values) / len(values) for values in entry.pop('lows').values()]
        entry['low'] = sum(lows) / len(lows) if lows else None   # mean lowest close on the way to the last result
        for weeks in GUIDE_WEEKS:
            weekly = [sum(values) / len(values) for values in entry['cases'][weeks].values()]
            entry[f'done_{weeks}w'] = len(weekly)
            entry[f'excess_{weeks}w'] = sum(weekly) / len(weekly) if weekly else None
        del entry['cases']
    first = min((pd.to_datetime(row['date'], format='%d/%m/%Y') for row in rows), default=None)
    return stats, first


def guide_journal_report(path=GUIDE_JOURNAL_PATH):
    """Telegram text (HTML) with the Guide journal statistics, '' while no verdict is recorded."""
    stats, first = guide_journal_stats(path)
    if not stats:
        return ''
    final = max(GUIDE_WEEKS)
    number = lambda value: f"{value:+.1f}" if value is not None else '–'
    short = {'Attractive': 'Attract.', 'Unattractive': 'Unattr.', 'Insufficient data': 'No data'}   # 36 characters a line
    rated = [rating for rating in GUIDE_RATINGS if rating in stats]   # method 2: the opportunity rating
    words = [v for v in GUIDE_VERDICTS if v in stats] + sorted(set(stats) - set(GUIDE_VERDICTS) - set(rated))
    lines = []
    if rated:
        lines.append(f"{'Rating':<8}{'n':>4} {'weeks':>5}{'4w':>6}{'13w':>6}{'low':>6}")
        for rating in rated:
            e = stats[rating]
            weeks = f"{e[f'done_{final}w']}/{e['weeks']}"
            lines.append(f"{short.get(rating, rating):<8}{e['count']:>4} {weeks:>5}{number(e['excess_4w']):>6}"
                         f"{number(e['excess_13w']):>6}{number(e['low']):>6}")
    if words:
        lines += ([''] if rated else []) + [f"{'Verdict':<8}{'n':>4} {'weeks':>5}{'4w':>6}{'13w':>6}"]
        for verdict in words:
            e = stats[verdict]
            weeks = f"{e[f'done_{final}w']}/{e['weeks']}"
            lines.append(f"{verdict[:8]:<8}{e['count']:>4} {weeks:>5}{number(e['excess_4w']):>6}"
                         f"{number(e['excess_13w']):>6}")
    waiting = sum(e['waiting'] for e in stats.values())
    text = (f"<b>Guide journal</b> since {first:%d/%m/%Y}\n<pre>" + '\n'.join(lines) + "</pre>\n"
            f"{waiting} answers still waiting for their {final}-week result.")
    stops = [row.get('stop_hit') for row in read_guide_journal(path)
             if row.get('method') == '2' and row.get('stop') and row.get('stop_hit')]
    if stops:   # a good end result can hide a plan that ended on the way
        text += (f"\nStop-plan: {sum(hit != 'no' for hit in stops)} of {len(stops)} rated answers with a stop-plan "
                 f"saw a daily close below it within {final} weeks (the plan would have ended).")
    plans = [row.get('plan') for row in read_guide_journal(path) if row.get('plan')]
    if plans:   # how often an answer comes with a plan (recorded since 0.1.40)
        count = lambda word: sum(plan == word for plan in plans)
        text += (f"\nPlans: of {len(plans)} answers {count('suggested')} suggested a plan, {count('unchanged')} kept "
                 f"your plan, {count('none')} gave none"
                 + (f", {count('not usable')} had a block that could not be saved" if count('not usable') else '')
                 + '. The reasons are in guide_journal.csv (column plan_reason).')
    if rated:   # several answers for one asset follow the same price: they are not independent cases
        repeated = sum(stats[rating]['count'] - stats[rating]['assets'] for rating in rated)
        if repeated:
            text += (f"\n{repeated} rated answers are repeats for an asset with the same rating: their results "
                     f"overlap and count for less than their number.")
    if min(e[f'done_{final}w'] for e in stats.values()) < JOURNAL_MIN_WEEKS:
        text += (f"\n<i>Still few results: wait for about {JOURNAL_MIN_WEEKS} weeks with a result per verdict "
                 f"before drawing conclusions.</i>")
    return f"{text}\n{ds.below(func.GUIDE_JOURNAL_HELP, journal_sources(read_guide_journal(path), 'price'))}"


def apply_transactions(asset, rows):
    matching = split_adjusted([row for row in rows   # in today's shares (stock splits)
                               if row['type'] == asset.type and row['symbol'].lower() == asset.symbol.lower()
                               and row['action'] != 'watchlist'])
    # Sort late-entered buys by date; for the same date the CSV order applies.
    matching.sort(key=lambda row: datetime.strptime(row['date'], '%d/%m/%Y'))
    asset.trades = matching   # for the position on an earlier day (loss_since)
    return book_trades(asset, matching)


def book_trades(asset, rows):
    """Books these buys and sales (split-adjusted, sorted by date) into the asset."""
    for row in rows:
        amount, qty = valid_numbers(row['amount'], row['qty'])
        if row['action'] == 'buy':
            asset.buy(amount, qty, row['date'])
        else:
            asset.sell(amount, qty, row['date'])
    return asset


def update_plan_header(path=PLAN_FILE):
    """Replace the explanation at the top of planalert.ini (comment lines before the first plan) with the
    current PLAN_HEADER; the plans stay as they are. Returns True when something changed."""
    try:
        with open(path, encoding='utf-8-sig') as file:
            lines = file.read().splitlines()
    except FileNotFoundError:
        return False
    first = next((i for i, line in enumerate(lines) if line.strip().startswith('[')), len(lines))
    if not all(not line.strip() or line.lstrip().startswith(('#', ';')) for line in lines[:first]):
        return False   # something else than comments before the first plan: leave the file alone
    header = PLAN_HEADER.splitlines()
    if lines[:len(header)] == header:
        return False
    _write_lines(path, header + [''] + lines[first:])
    return True


def update_plan_keys(path=PLAN_FILE):
    """planalert.ini of 0.1.13 and before (support, max_entry, target, stop) -> buy-zone, sell-zone,
    stop-plan. support + max_entry % becomes buy-zone (its upper end: the same messages as before);
    note, start and status stay. Returns the number of converted plans."""
    try:
        with open(path, encoding='utf-8-sig') as file:
            lines = file.read().splitlines()
    except FileNotFoundError:
        return 0
    converted = 0
    for symbol, (start, end) in sorted(_plan_sections(lines).items(), key=lambda item: -item[1][0]):
        values = {line.split('=', 1)[0].strip().lower(): line.split('=', 1)[1].strip()
                  for line in lines[start + 1:end] if '=' in line and not line.lstrip().startswith(('#', ';'))}
        if not any(key in values for key in OLD_PLAN_KEYS):
            continue
        number = lambda key: parse_price(values[key]) if values.get(key, '') else None
        first = datetime.strptime(values['start'], '%d/%m/%Y').date() if values.get('start') else datetime.now().date()
        new = plan_lines(lines[start].strip()[1:-1], number('support'), parse_percent(values.get('max_entry') or '0'),
                         number('target'), number('stop'), values.get('note', ''), first,
                         values.get('status') or 'waiting')
        if not values.get('start'):
            new = [line for line in new if not line.startswith('start')]
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        lines[start:end] = new
        converted += 1
    if converted:
        _write_lines(path, lines)
    return converted
