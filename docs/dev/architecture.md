# Architecture

Developer notes. File overview for users: [project-structure.md](../project-structure.md).

## Processes
- `main.py` `run_program()` starts the main program and `telegram_bot.run_standalone` as a separate process
  (`multiprocessing`). Two queues: `notify_q` (messages and images to send) and `command_q` (commands from
  Telegram, e.g. `{'cmd': 'reload_transactions'}`), handled in `CryptoStockManager.handle_command`.
- Sending: `func.pushover` / `func.pushover_image` / `func.pushover_album` (several images as one
  Telegram media group) put messages into the queue (`func.set_message_queue`).
- Scheduling with `schedule` in `run_program`: hourly crypto analysis, daily analyses at the times of
  `config.ini [schedule]`, evening summary, date reminders, hourly plan check, 6-hourly health check,
  update check, the figures of the comparison list at night (`update_quality_list`); on a Raspberry Pi 5 the board power every 5 minutes (`board_power`, `power_sample`: watt-hours
  since the start for /status).

## Main program (`main.py`, class `CryptoStockManager`)
- Start (`__init__`): bring files up to date (`cl.update_config`, `update_ai_prompt`,
  `cl.update_transactions_header`, `cl.update_plan_header`, `cl.update_plan_keys`, `cl.convert_value_alerts`),
  then `load_config_items`.
- Analyses: `hundred_day_analysis`, `hundred_hour_analysis` → `_analyse_items` (first `process_data` of all
  assets, then `plot_send`, journal and summary: target weights need all `cl.position_values`); one asset:
  `single_daily_analysis` / `_daily_analysis`; its buttons "Yearly chart" and "Hourly chart" (`func.chart_buttons`, callbacks `year|` and `hour|`,
  `telegram_bot._cb_chart` -> commands `year_chart`, `hour_chart`) -> `year_chart`: the 250 days of the zones as one chart;
  `hour_chart`: the `100h` data as candles (`func.crypto_candles`: Binance, else CoinGecko's prices as a line; `plot_and_save(candles=True)`).
- AI: `_ai_question` fills `ai_prompt.txt` (placeholders `{...}`; the plan line has the 5-year view from
  `cl.plan_long_text`); `guide_request` adds the Guide task (one text for both ways); `ai_prompt` (as a text file, `func.pushover_file`; its plan block starts with `/plan_alert <symbol>`,
  read by `cl.split_plan_command` and `cl.parse_plan_block`), `ai_api`
  (Claude API with `AI_API_TASKS['decision'|'plan']`), `save_ai_plan`.
- Risk at a glance (20/12/2026): `_risk_view` (price now, the plan from `find_plan`, the share from
  `portfolio_share`) -> `personal_risk` (euro to stop-plan, the planned loss without holdings, a fall like the
  largest of five years); `glance_lines` + `ladder_lines` -> `glance_html` in `single_daily_analysis` (before
  Bitcoin's Fear & Greed line) and `glance_text`, which `_ai_question` puts into `extras['glance']` and `ai_api`
  inserts after the short verdict (`with_glance`; the journal keeps the AI's text). Part A of the prompt:
  `personal_prompt_text`, `func.risk_prompt_text`, `func.stress_prompt_text` / `fear_greed_prompt_text`. The File
  request replaces the part FORM by `FILE_FORM` (`file_task`): the lists `FILE_CHANGES`, `FILE_POINTS` and `FILE_STYLE` name each passage that differs; one that is gone from `AI_API_TASKS` stops the start and the tests.
- Plans: `plan_alert_check`, `_plan_turn`, `_plan_stop`, `_plan_message`; `_plan_closes` gives the finished closes (stocks from an analysis of today, otherwise loaded again once a day: `daily_prices_day`, `plan_closes`); `plan_stop_checked` / `plan_turn_checked` keep the last finished day checked.
- Evening: `send_summary`, `send_pnl`, `send_pnl_chart`, monthly `send_journal_report`. The button Alarm Journal (`journal_button`) names its rows of `alarm_journal.csv` (`jrn|kind|page|start|end|since|until`);
  the bot gives `journal_seen` back when the message has arrived.
- Updates: `check_for_update`, `update_casa` (on the Pi; only a version tag whose commit is in `origin/main`, older ones only with
  `back`; then checkout, pip and `python -c "import main"`; a fault brings the old commit and its packages back).
  `casa-update` of the image has the same steps in Bash. Both are tested with real Git in `test_update_git.py`.
- Guide (API) double tap: `handle_command` skips an `ai_decision` whose `asked` (time of the tap, set by
  `telegram_bot._cb_ai_language`) is older than `guide_answered[(type, symbol)]` (end of the last request).

## Pictures (`style.py`)
- Colours by meaning, sizes, lines and shared parts (table, small price line, logo) for light and dark; guide: `docs/design/style-guide.md`. The drawing functions stay in
  `func.py` and hold no colour or text size of their own (`tests/test_pictures.py`). The mode is a variable of the process: `cl.use_picture_mode` sets it at the start,
  before every analysis, after `reload_pictures`, and in the bot process before the picture of `/transactions`.
- `daily_last` in `daily_results.pkl` holds the last row of each asset with its time and the day of its price: the daily P&L keeps a position whose analysis failed (`main.pnl_rows`)
- The closes of the small lines are not a column of the daily tables but `daily_lines` in `daily_results.pkl`: other columns would make CaSa throw away the stored results
  after an update or a way back.

## Data and analysis (`func.py`)
- Stocks quoted outside the euro (20/12/2026): `exchange_prices` right after `finished_days` (in `classes.process_data` and `main._daily_analysis`) gives the analysis the prices of the exchange times the last rate; the euro frame at each day's rate goes to `calc_state_fuctions(eur=)` and `live_state` (position, profit, day change), `PriceEUR` keeps it for the AI's euro day change, `chart_currency` sets the chart's axis.
- Prices: `get_stock` (Yahoo, converted to EUR with `_fx_rates` per local day; an empty answer while Yahoo can
  be reached waits `YAHOO_EMPTY_WAITS` and gives up after the third), `get_crypto` (CoinGecko); `crypto_day_range` adds the daily high/low of Binance's public day candles to a crypto
  chart, only for `volume_profile` (not for the analysis). `chart_volume_bars` gives the chart's hourly bars for the
  profile (`hourly_bars`: Yahoo 1h for stocks, Binance 1h klines for crypto, cache `data/hourly_bars/`, refreshed
  after an hour), in the chart's prices and each day scaled to its daily volume; `plot_and_save(volume_bars=...)`
  spreads them (`spread_volume`, rows by `profile_rows`, `value_area`). The pair is the third field of the crypto line in
  `assets.ini` (`cl.read_binance_pairs` -> `func.binance_pairs_ini`); `load_config_items` fills empty ones with
  `cl.fill_binance_pairs` (`func.find_binance_pairs`: tickers of all cryptos in one CoinGecko request, then Binance).
- Data quality (20/12/2026): `filler_rows` / `_drop_filler_rows` leave out Yahoo's days without trading in daily
  data (open = high = low = close = the close before, volume 0; only for data with volume). `get_stock` and
  `get_crypto` mark a running trading day in `df.attrs` (`provisional`, `as_of`; `running_day` with
  `currentTradingPeriod` + `RUNNING_DAY_DELAY`, without it today counts as running; crypto: a last value not at
  midnight). `finished_days(df)` returns the finished days and `live` (date, price, as_of): `process_data`,
  `_daily_analysis`, the plan closes and `backtests/common.load_prices` use only finished days; `live_state` puts
  the current price into the position, `alarm(live=...)` marks the loss limit `Intraday`, `live_text` writes
  the line "Figures on the close of ..."; `price_is_intraday` labels the sell-zone of a plan.
  `daily_prices` (with the current price, P&L) and `daily_closes` (finished days, plans) in `main.py`.
- Scheduled jobs: every `schedule...do(...)` in `main.run_program` gets `main.guarded(job)` (also the calls at
  the start): an exception is logged with its traceback and sent once a day per job (`job_failures`), the loop
  goes on. Telegram commands had their own `try` already. The bot process: `run_polling(bootstrap_retries=-1)`
  retries network errors at the start for ever (a wrong token still raises); when the bot process ends later,
  the main program still stops (systemd restarts it on the Pi).
- Features in test: config.ini `[beta]` (`cl.read_beta`: `patterntraining` -> `func.help_training_pattern`,
  `phases` -> `func.beta_phases`; an old `[patterns]` helptrainingpattern is moved there by `cl.update_config`,
  the old file kept as config.ini.bak). Phase band: `phases.chart_phases(history, shown)` (version 6,
  since 24/12/2026: `Chains` draws candidates, `reading` gives them points, `voted` lets seven days vote; results of finished days are kept in
  `_known`; the rules before it are in `backtests/phase_old.py`, those of 0.1.42b8 in `backtests/phases_b8.py`) on `item.phase_days()`: all loaded
  days (two years), `phase_df` of `plot_and_save`; drawn by `func.draw_phases` in an inset above `ax1`; daily charts only, nothing without a daily range
  or when the history ends on another day.
- Data sources (26/12/2026): `data_sources.py`, pure, the only place with their words and links. The callers work out keys from the data (`of_chart`, `of_table`, `of_kinds`, `of_risk`), `style.source_line` draws them
  (`chart_frame`, `table`, `func.create_pnl_chart`), `pushover_image(sources=)` carries them through the outbox and `telegram_bot._deliver` puts them below the chart link; `ds.below(link, keys)` makes this end for every output. AI files: `main.ai_sources`, `main.review_sources`.
- Measurement of the daily prices (26/12/2026, `[beta] pricecheck`): `price_log.py`. `observe` is called at the end of `get_stock` (daily, price in the currency of the
  exchange) and `get_crypto`, `observe_factor` in `crypto_day_range`. Only the analysis process switches it on (`price_log.enabled`). It never changes a frame, asks nothing and catches every error (`_safely`).
- Data checks, stage 2 (20/12/2026): `data_quality.py` (pure functions, no network). `check_prices(df, kind,
  unit, now)` at the end of `get_stock` / `get_crypto` (so `backtests/common.load_prices` gets the same data):
  sort, rows after now + 1 day out, one row per local day (stocks, daily; else per time stamp), high/low per
  row (missing or beyond `WICK_SPIKE` -> the body, inside the body -> corrected, `WICK_TOLERANCE` for the euro
  rounding), volume gaps (`volume_usable`: > 20 % of the last 20 zero/NaN, assets without any volume excluded),
  the age of the last price (stocks `np.busday_count`, crypto from the end of the labelled UTC day). Returns
  `(clean, Report)`; the report goes to `df.attrs['quality']`. `Report.level/blocks/note` with the scopes
  price, wicks, volume, today. `calc_indicator_fuctions` needs finite prices only (volume may be NaN) and sets
  `VOLUME_COLUMNS` to NaN when `volume_usable` is false. `process_data` / `_daily_analysis` keep the report in
  `item.quality`; `blocks('today')` empties the alarms (log WARN) and makes `_ai_question` raise `dq.Blocked`
  (`ai_api` / `ai_prompt` send its text, no API call). The note: `cl.with_note` (alarms), below the trigger in
  `single_daily_analysis`, after `last_day` in the AI request, `data_notes` -> `operation_checks`.
- `/status` (25/12/2026): `_status_checks` joins `file_checks`, `service_checks`, `operation_checks`, `optional_checks` (lists of `Check`), `status_text` writes the message.
  Settings: `cl.check_config` calls the readers of the start with `problems=[]` (`cl._found`: raise, or collect); `cl.check_transactions`, `cl.check_strategy`. A new setting: its reader gets
  `problems` and a line in `check_config`, and a case in `WRONG` of `test_system_check.py`.
- Update messages (20/12/2026): `_cb_update` edits the offer (`text_html` + status, no buttons; a reply only
  when Telegram refuses the edit); `update_casa` sends nothing on success; `update_report()` returns the result
  for the top of `startup_message(update)`.
- Indicators and score: `score_signals` with `calc_stat_limits` (outer 30, 20, 10 % = 1 to 3 points with a sign: sentences, bar colours), `activity_points` / `activity_of` (Chart Activity 0 to 15: outer 10, 5, 2 % without a sign, and the side of the day), `activity_word` / `activity_text`,
  `find_situations` (all of the day in their order: number, name, direction, distance, kind, percent, since; `main_situation` = the one at the top (`situation_short`), `situation_details` = the block of the folded part; early stages from
  `early_stages` / `shown_stages`; stored by `classes.store_situations` in `situations.csv` after each daily run; from the long history with `situation_zones`, `zone_breaks`, `break_held`, `second_turn` and
  `chart_pattern`; no alarm reads it; the old rules with points are in `backtests/old_situation.py`), `percentile_bar` (the rating in five squares),
  `analysis_details` (message, traffic lights, figure list), `support_resistance`, `chart_pattern`, `trend_phase`, `market_index`/`market_text`,
  `weekly_averages_text` (50/200 weeks for the AI).
- Risk profile: `classes.RISK_PROFILES` and the line in `strategy.txt` -> `main.profile_text` / `PROFILE_TASK` (request) -> the Guide's line
  `Profile fit: ...` -> `classes.checked_fit` -> `main._profile_line` in "At a glance".
- Alarms: `ALERTS` (switches, backtest values), `alarm()`, `decision_note` (last line).
- Quality figures of stocks: `fetch_quality` (Yahoo accounts; `financial_kind` = None, 'bank' or 'exchange' for
  Yahoo's sector Financial Services (industry, rows, revenue / total assets), saved as `financial`, old `True` =
  bank and loaded again once; `_strength` = profit and Altman Z'' of one year, also the year before, with the
  balance sheet of the same year-end (`_same_year`); `cash_conversion`, `past_valuation`, `statement_valuation` = EV/EBITDA now on the same
  rows of the accounts) cached by `quality_figures` in
  `fundamentals_cache.json` (7 days; the investment risk of the user's assets is kept the same way in
  `risk_cache.json`: `update_risks` at night, `stored_risk` for alarms, `/analyse` and the Guide); the comparison group is `quality_list.txt` (`read_quality_list`,
  loaded at night by `refresh_quality_list`); `quality` ranks within the stock's sector (fewer than
  `QUALITY_MIN_PEERS` with the figure: all companies of the list, `groups` per figure; banks' EV/EBITDA never
  counts), moves `price` and `past_now` to today's price (`_at_today_price` with the saved `ebitda` /
  `statement_ebitda` and `_change_since`) and builds the rows,
  the sentence and the AI line (with
  `implied_growth` + `base_rate` -> `implied_text`, `lynch_type`).
- Images: charts, `create_pnl_image`, `create_pnl_chart`, `create_transactions_image`, `create_journal_image`, table image.
- Claude API: `claude()`, `claude_usage_text`.
- Risk and mood (20/12/2026): `long_prices` (Yahoo, 10 years requested, the last six kept: daily closes in EUR,
  finished days, no filler rows; crypto only with `YAHOO_CRYPTO`; kept a day), `risk_figures`,
  `class_of_volatility` (`RISK_CLASS_LIMITS`), `steady_class` (four-month rule), `investment_risk` (+ the world
  ETF `WORLD_MARKET`), `risk_prompt_text`, `risk_short`; `fear_greed_history` (Alternative.me `limit=0`, kept an
  hour), `fear_greed_facts`, `fear_greed_line` / `_short` / `_prompt_text`; `financial_stress` (OFR FSI CSV, kept
  12 hours), `stress_facts`, `stress_word` (percentile since 2000), `stress_prompt_text`, `stress_short`.

## Files and portfolio (`classes.py`)
- `CryptoStock` (data, FIFO buys/sells, state), `apply_transactions`.
- Readers/writers with checks: `read_assets`, `read_events`, `read_plans`/`add_plan`, `read_transactions`,
  `read_schedule`, `read_alert_settings`, alarm journal (`journal_*`), Guide journal (`guide_journal_*`),
  target weights (`read_targets`, `set_target`, `target_text`).
- Portfolio maths: `realized_trades`, `open_lots`, `pnl_history`, `weekly_pnl`, `transaction_fee`.
- Migrations at the start: `update_*`, `ensure_alert_section`, `take_ai_prompt_from_config`.

## Telegram (`telegram_bot.py`)
- Commands registered at the end of the file (`app.add_handler(CommandHandler(...))`); old names stay as aliases.
  Before all of them `TypeHandler(Update, _only_own_chat)` in group -1 stops updates from other chats
  (`ApplicationHandlerStop`, logged once per chat in `_strangers`); the handlers keep their own `_authorized`.
- Keys never in the log: `func.mask_secrets` in `log_print` and `ConsoleFormat` replaces `telegram_token`,
  `coingecko_api_key`, `anthropic_api_key` and the patterns `TELEGRAM_TOKEN`, `CLAUDE_KEY`.
- Analysts' estimates: `func.estimate_trend` reads Yahoo's raw `earningsTrend` module through yfinance
  (`Ticker._analysis._fetch_earnings_trend`, private: the public tables drop the end of each period) only when a
  Guide request is made; the line `{estimates}` of `AI_PROMPT_TEMPLATE`. Tests replace it in `conftest.py`.
- Next results date: `func.results_date_text` takes `next_earnings_date` (Yahoo's calendar, also used for the
  reminder) and adds the days and whether the date falls inside the 3-month horizon (91 days); the line
  `{results_date}`. Tests replace it in `conftest.py`.
- Claude: `func.claude(..., with_usage=True)` also returns `cut_off`, `search_errors` (codes of
  `web_search_tool_result_error`, not `max_uses_exceeded`) and `sources` (citations of the final answer);
  `func.claude_notes` turns them into lines above the cost line of the Guide.
- Commodities: section `[commodities]` in `assets.ini` (`cl.STOCK_SECTIONS`, type 'stock'); `cl.read_commodities` ->
  `func.commodities`, `func.is_commodity`: no quality (`func.quality`), no earnings date, MSCI World
  (`automatic_index`), `Type` 'commodity' (`TYPE_LABELS`, `SPLIT_GROUPS` in `table_groups`), own research
  lines and type in `_ai_question`.
- Guided inputs keep their state in `context.user_data` (`trade`, `plan`); typed answers go to `_on_text`.
- Sending: `_notify_worker` takes the queue in order; `_send_item` logs "sent" or "not sent". A network error
  (`func.is_network_error`) after the pauses of `_with_retry` keeps the message in memory (`_keep`, charts renamed
  to `kept_<n>_<name>.png`), tried again every `TELEGRAM_KEEP_PAUSE` s with one try; newer messages queue behind it.
- Sending (26/12/2026): `_notify_worker` takes loss limit alarms first (`_is_loss`, `_next_kept`). After a network error `_send_item` asks `get_me`: no answer keeps the message, an answer means that this
  message is the problem (`_deliver_again`: one more try, then the text without its picture).
- Outbox (`data/outbox/`, 25/12/2026): a message that must arrive is sent with `durable=True` (`func.pushover`,
  `func.pushover_image`: the alarms and infos of `classes.plot_send`, plan and date alerts of
  `main._alert_with_analysis` / `single_daily_analysis` with a trigger, the 5-year view). `func.outbox_add` writes
  `<id>.json` (the queue item with `outbox` and `written`) before the item goes into the queue; `_send_item` removes
  it after Telegram's answer ('sent', or 'failed' after a short note `_refused_text`: only when Telegram refuses the message itself, `BadRequest`, or CaSa cannot build it; every other Telegram error keeps it like a missing connection, `_passes`). The main process creates a
  file, the bot removes it. `_outbox_waiting` loads what is left at the start of `_notify_worker` (held `restart`,
  ids in `known` so that the same item from the queue is skipped); at a stop these stay, the other kept messages are
  dropped as before. Tried for `func.OUTBOX_DAYS`, then `_given_up_text` (itself in the outbox). A file that cannot
  be read gets `.unreadable` and one note (`_unreadable_text`); `_outbox_entry` takes only known fields (no path).
  `main._end_plan` writes the short form of a stop message as `<id>.reserve` before `planalert.ini` gets "ended" and
  removes it when the full message is queued; `func.outbox_recover` (before the bot starts) turns a leftover into a
  message. `_plan_stop` marks a day as checked only after the check went through. `_analyse_items` writes
  `sent_alarms.json` after each asset whose alarms were handed over, without the alarms of the assets still to come
  (`pending`): a stop in the middle of sending neither loses them nor sends the first ones twice.
  Order of every durable message (25/12/2026, `func.outbox_step`, `_hand_over`): its file with `about` (which alarm or reminder) and
  `replaces` (its prepared short form), then the mark (`sent_alarms.json`), then the queue. `cl.read_sent` adds the `about` of waiting
  files. Plans: `main.mark_then_send` for every alert that marks a plan and for the 5-year view: `.reserve` with `step` [plan, name, value],
  mark, message; `outbox_recover(cl.plan_step_done)` drops it when the full message is there or the plan was not marked.
  `<id>.sending` stands while the bot sends (content `chart`: the chart arrived, its long text not yet); left at a start: held `unsure`, "Sent again".
  An older CaSa ignores the new fields and `.sending`.
- Log level `NETWORK` (`func.level_of`, `func.is_network_error`): a server not reachable; `func.no_data` turns a
  download without data into `NoConnection` when every try failed for lack of a connection (`func.unreachable`).
- Positions (package 3): `func.position_balances` (value, day and total P&L; units bought after the previous
  row's day start at their cost), used by `calc_state_fuctions` and `cl.position_pnl` (the daily P&L recomputes
  each position from the transactions as they are now and `daily_prices`). `cl.split_adjusted` puts trades into
  today's shares with `func.stock_splits` (Yahoo, once a day); called at the start of `apply_transactions`,
  `held_assets`, `dividend_payments`, `pnl_history`, `realized_trades`, `open_lots`, `trading_statement`,
  `weekly_pnl` (adjusted rows carry `split`, so a second call changes nothing). `read_transactions` stays raw:
  the bot writes those rows back to the file.
- Guide language: `_language_question` before every Guide (`ail|<f|a>|<language>|<type>|<symbol>`), the command
  gets `language`, `main.guide_request` adds `GUIDE_LANGUAGE_NOTE` at the end (the template is unchanged).
- Button callback data: prefixes like `tr|`, `rec|`, `aibtn|`, `aidbtn|`, `aipbtn|`, `ail|`, `alarm|` (`/smart_alert`,
  only on/off), `acfg|` (`/smart_alert_config`: `_alert_config_keyboard`, `_alert_detail`; `acfg|label` names a
  row and does nothing), `alrt|` (`/notifications`: `_alerts_view` with the state per button from `_alert_state`; a tap shows the page in the same
  message through `_show_page`), `plg|list`, `plg|o|<key>`, `evg|list`, `evg|o|<key>` (the short lists of plans and dates and one entry: `_list_view`,
  `_entry_view`; the typed commands keep the full list), `rep|` (Reports: `rep|<key>|open`,
  `rep|<key>|<on, silent or off>`, `rep|back`), `set|` (`/settings`: `/status`, `/update`, `/restart`,
  `/pause`; like `/portfolio` through `_reply_menu` and `_run_menu_choice`), `pause|<minutes or cancel>`. Target weights
  only in `/strategy`. Its picture (`func.create_strategy_image`) takes the shares and the missing shares from `cl.positions_last` (holdings of now, prices of `daily_results.pkl`): the bot reads the file, only the analysis writes it.
- Own calculations (01/01/2027): `portfolio_math.py` (plain functions, no file, no net). `strategy_form.limits` reads the figures of the tapped answers, `cl.positions_last` gives the bot process holdings of now with the prices of `daily_results.pkl`, `cl.target_status` uses `pm.gap` for the line in alerts. Bot: the column Missing (`pm.to_buy`, `_strategy_rows`) and `strat|+money` (`_targets_result`, `_targets_picture`, `func.create_targets_image`). Guide: `main.size_check`; file of the Strategy Guide: `main.rules_checked`.
- Strategy in questions (01/01/2027): `strategy_form.py` holds the 25 places of an answer (`QUESTIONS`: `stored` is the word in the file, the same as in 0.1.48b3, `label` the word for files and AIs; the short names in Telegram stand in `PAGES` and `sf.name_of`) and the 14 pages with two details (`DETAILS`: loss budget, price decline) that ask for them, and three old ones that are only shown and deleted (`PAGES`: level 1 to 3, `EARLIER`, options, `one_of` and `clash` for answers that contradict each other, `only` for stocks or crypto), `parse` / `compose` (text of `[strategy]` <-> answers and other rules) and `for_ai` (what an AI gets: no other rules
  the user has not shared, and My financial situation (stored as Financial safety) only with `files=True`, for the two strategy files). `cl.read_own` gives all of it as `sf.Own`; what is kept back stands in lines with `#>`, `cl.protect_strategy` moves unshared text at the start and before a change of the version. `cl.set_answers` writes them, `cl.save_strategy` takes a block with `Rules:` or `Changes:`; answers it does not name stay. Before that `cl.strategy_changes` lists what it would change, the bot asks about each (`_strategy_change_view`, `strat|+block|keep or take|<step>|<number>`) and `cl.strategy_block_for` takes out what was kept.
  Bot: `strat|+p|<page>[|<number of an option, own, noown, only, both, keep, save, del, delete, skip, prev, back, diff, c0 to c3, done, same, reset>[|<number>]]` (`_cb_strategy_page`, the state in `user_data['strategy']`), `+q|0` (guided path, `_next_page` takes the next open page that fits), `+q|more`, `+g|<topic>`, `+text` (Edit strategy), `+other`, `+targets`, `+full`, `+example`; the buttons of 0.1.48b3 (`+a`, `+q|n|x`, `+adv`) still open a fitting page.
  The button Explain below a question (`_help_button`, `func.doc_url`) opens its part of `docs/strategy-questions.md` (place `q-<key>`).
  Different by asset class: `sf.BY_CLASS`; the answer is own words with one line for each kind (`sf.by_class` reads, `sf.for_classes` writes), `sf.valid_for(answers, name)` gives the answers that hold for one kind (Guide, `size_check`, `entry_lines`). AI access: `sf.access`, shown by `_ai_access` and `_no_rules_note`.
- Reports (`config.ini [reports]`, 25/12/2026): the four messages that come by the schedule alone, each on, silent
  or off. `cl.REPORTS` (key, name, what it holds, the key of its time), `read_reports` (a missing line or a wrong
  value is on; wrong values go to `problems` without the value), `set_report` (through `_set_line`, which also
  serves `_set_switch`), `report_when`. `CryptoStockManager.report_state(key)` reads the file when a message is
  due, so there is no reload command: `send_summary(scheduled=True)` (only the schedule passes it),
  `send_journal_report(scheduled)`, `send_trading_result`, `check_for_update(manual=False)`. "Silent" is
  `silent=True` in `func.pushover`, `pushover_album` and `pushover_image`, which becomes `disable_notification` in
  the bot (`_send_text`, `_send_album`). The page in the bot: `_reports_view`, `_report_detail`, `_cb_reports`.
- Strategy Guide (File) (25/12/2026 as Strategy check; 01/01/2027 joined with the Strategy Builder, whose old button `strat|+define` opens the same page): `strat|+file` (page), `strat|+file|<language>` -> command `strategy_file` ->
  `start_strategy_review` (reads the files, builds the header with `review_header`, keeps the job in `self.review`, in memory only). The main
  loop calls `strategy_review_step` once per turn: one `_daily_analysis` (about 5 seconds) and `review_row` per asset, at the end
  `review_request` and `func.pushover_file`. The task is `strategy_task(gaps)`: `REVIEW_TASK`, and `OPEN_TASK` only when `open_points` finds something open; it is not part of `ai_prompt.txt`.
  Monthly (`[reports] strategy_check`, default off, `cl.REPORT_DEFAULTS`): the evening run of `send_summary` on the 1st calls
  `monthly_strategy_check`, also when the summary is off; the language is `strategy_check_language` (`rep|strategy_check|<language>`).
- Assets in the bot (25/12/2026): several symbols go through `_assets_check` (each with `_asset_look`, one that fails is
  left out), are kept in `user_data['asset']` (`step` `several`) and saved by `ast|all|<on or off>` with
  `cl.add_assets`, which writes the file once. Remove: `ast|rm`, `ast|rm|<type>|<symbol>` (question),
  `ast|rmok|<type>|<symbol>` -> `cl.remove_asset`; `_remove_question` refuses a held asset and runs again at the last tap.
- Telegram pause (`/pause`): `_start_pause` starts `_pause_telegram` as a task (`bot_data['_pause_task']`, cancelled
  in `_post_stop`): `app.updater.stop()` (its last getUpdates marks the tap read, so the PC does not get it), sleep,
  `bot_data['paused_until']` removed, `updater.start_polling(drop_pending_updates=True, error_callback=...)` as
  `run_polling` does, retried every minute. `_notify_worker` holds every message while `_paused(app)` (`_keep(...,
  pause=True)`, item key `held`, INFO line) and sends them when the pause is over (`_late_note(..., paused=True)`);
  before them the note `_pause_over_text` (silent), when `_pause_telegram` set `bot_data['pause_over']` (its time
  over; not when CaSa stops or a new pause replaces it). `_paused` is "`paused_until` in bot_data".
  In memory only: a restart ends the pause. The typed minutes: `user_data['pause']` (time of the question, valid
  `TELEGRAM_PAUSE_ASKED` seconds, ended by another guided input).

## User files (all private, in the folder `data`)
`main.run_program` first moves them from the program folder (where they were up to 0.1.18, and where an old setup
wizard or the user may still put them) to `data` (`cl.move_to_data_folder`: never replaces a file in `data`,
copies one that cannot be moved), then makes `data` the working folder: every relative path (`config.ini`,
`logfile.txt`, `plots` ...) means `data`, in the bot process too (`telegram_bot._run_bot`). Program files by
`func.PROGRAM_DIR` (`logo.png`, `quality_list.txt`). An old copy next to `main.py`: `cl.doubled_user_files`, named
in the start message and `/status`. `install_casa.bat` and `casa-setup` write a new file to `data` only when the
downloaded release has `move_to_data_folder` in `main.py` (the newest tag may be older), otherwise next to it.
`config.ini`, `assets.ini` (`symbol = Name; on|off; index`), `strategy.txt` (`[targets]`, `[strategy]`),
`events.ini`, `planalert.ini`, `transactions.csv`
(`type;symbol;name;action;qty;price;net amount;date;wallet`), `alarm_journal.csv`, `guide_journal.csv`, `ai_prompt.txt`,
`logfile.txt` (`func.log_print`: date, time, level DEBUG/INFO/WARNING/ERROR/CRITICAL, message; library errors through
`func.log_library_errors`, console lines in the same layout through `func.ConsoleFormat`), `daily_results.pkl`
(`save_daily_results` / `load_daily_results`), `strategy_fit.json` (last strategy fit per company, `cl.read_strategy_fits`), `sent_alarms.json` (`cl.save_sent` after each analysis run and
reminder, `cl.read_sent` at the start: `state.alarm_prev` per asset and period, `events_done` of the same day; `cl.read_told_new`: the new listings already named),
`version_history.csv` (`cl.note_version` in `run_program`: `date;time;version;previous`, a line only when the last line
names another version; an older CaSa ignores the file and writes no line). Formats: [configuration.md](../configuration.md).
`pattern_labels/`: the user's verdicts on chart patterns (three buttons below every chart with a pattern when
`config.ini [beta] patterntraining = yes`, read by `cl.read_beta` into
`func.help_training_pattern`; in
`classes.plot_send` and `main.single_daily_analysis`): `cl.pattern_buttons` saves the values and the image of a
sent chart in `pending/` (one per analysis run, deleted after 30 days); a tap (`telegram_bot._cb_pattern`,
`pat|<id>|c/b/w`) moves them with the verdict to `clear/`, `borderline/` or `wrong/` and adds a line to
`labels.csv` (`cl.save_pattern_label`). A daily chart without a pattern (crypto too, not searched) gets "There is a pattern"
(`patm|<id>`: the six patterns of `cl.MISSED_PATTERNS` as buttons, `patx|<id>` = Cancel); the chosen one
(`pat|<id>|dt` ...) goes to `missed/`; "No pattern" (`pat|<id>|n`) to `no_pattern/`. After an answer "Revise: <answer>" (`patr|<id>`,
`cl.revise_pattern_label`) moves the chart back to `pending/` without the answer and drops its line from
`labels.csv`. `pattern_prices` is set for every daily chart; the JSON
says `searched` (`func.pattern_charts`).

## Tests
`tests/` (local only): `conftest.py` with the `sandbox` fixture (own folder, sample `assets.ini` and
`transactions.csv`, messages collected in `sandbox.sent`). Network and API are replaced by monkeypatch.

## /screening and what can be added to it

The bot puts `{'cmd': 'screening'}` into the queue; `main.send_screening` draws the rows of `main.screening_table` with `func.create_table_image`. `screening_table` only reads what the last
daily analysis and `load_others_step` (assets outside the Watchlist, `daily_others`) left (`df_crypto_hd`, `df_stock_hd`, `daily_runs`, `daily_stale`, `daily_ratings`) and never loads anything. Built so that later steps have their place (25/12/2026, none of them built):

- **Filter and order:** between `screening_table` and the picture, with a further key in the queue command. The plain `/screening` stays one tap. `create_table_image` sorts by the day itself today.
- **Further figures:** they go into `item.ratings` (`classes.process_data`) and from there into `daily_ratings`, as Investment Risk and Company do. The phase stands in the column Situation only when there is no situation. The rows hold the name, not the symbol; a
  button for one asset needs `symbol`. A new column in `cols` instead makes the stored file of the version before unreadable once: until the next daily analysis there is no table.
- **New investments:** a source of its own with its own rows, not mixed with the tracked assets. It loads data, so it never runs with the plain `/screening`.
- **To the watchlist:** the way of `/new_asset` (`cl.add_asset`: check, question, backup), always on the user's tap.
