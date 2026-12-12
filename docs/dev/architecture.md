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
  `single_daily_analysis` / `_daily_analysis`.
- AI: `_ai_question` fills `ai_prompt.txt` (placeholders `{...}`; the plan line has the 5-year view from
  `cl.plan_long_text`); `guide_request` adds the Guide task (one text for both ways); `ai_prompt` (as a text file, `func.pushover_file`; its plan block starts with `/plan_alert <symbol>`,
  read by `cl.split_plan_command` and `cl.parse_plan_block`), `ai_api`
  (Claude API with `AI_API_TASKS['decision'|'plan']`), `save_ai_plan`.
- Plans: `plan_alert_check`, `_plan_turn`, `_plan_stop`, `_plan_message`.
- Evening: `send_summary`, `send_pnl`, `send_pnl_chart`, monthly `send_journal_report`.
- Updates: `check_for_update`, `update_casa` (git checkout of the newest tag on the Pi).

## Data and analysis (`func.py`)
- Prices: `get_stock` (Yahoo, converted to EUR with `_fx_rates` per local day), `get_crypto` (CoinGecko); `crypto_day_range` adds the daily high/low of Binance's public day candles to a crypto
  chart, only for `volume_profile` (not for the analysis). The pair is the third field of the crypto line in
  `assets.ini` (`cl.read_binance_pairs` -> `func.binance_pairs_ini`); `load_config_items` fills empty ones with
  `cl.fill_binance_pairs` (`func.find_binance_pairs`: tickers of all cryptos in one CoinGecko request, then Binance).
- Indicators and score: `score_signals`, `calc_stat_limits`, `analysis_details` (score 1–10, traffic
  lights, figure list), `support_resistance`, `chart_pattern`, `trend_phase`, `market_index`/`market_text`,
  `weekly_averages_text` (50/200 weeks for the AI).
- Alarms: `ALERTS` (switches, backtest values), `alarm()`, `decision_note` (last line).
- Quality figures of stocks: `fetch_quality` (Yahoo accounts; `_strength` = profit and Altman Z'' of one year,
  also the year before; `cash_conversion`, `past_valuation`) cached by `quality_figures` in
  `fundamentals_cache.json` (7 days); the comparison group is `quality_list.txt` (`read_quality_list`,
  loaded at night by `refresh_quality_list`); `quality` builds the rows, the sentence and the AI line (with
  `implied_growth` + `base_rate` -> `implied_text`, `lynch_type`).
- Images: charts, `create_pnl_image`, `create_pnl_chart`, `create_transactions_image`, table image.
- Claude API: `claude()`, `claude_usage_text`.

## Files and portfolio (`classes.py`)
- `CryptoStock` (data, FIFO buys/sells, state), `apply_transactions`.
- Readers/writers with checks: `read_assets`, `read_events`, `read_plans`/`add_plan`, `read_transactions`,
  `read_schedule`, `read_alert_settings`, alarm journal (`journal_*`), Guide journal (`guide_journal_*`),
  target weights (`read_targets`, `set_target`, `target_text`).
- Portfolio maths: `realized_trades`, `open_lots`, `pnl_history`, `weekly_pnl`, `transaction_fee`.
- Migrations at the start: `update_*`, `ensure_alert_section`, `take_ai_prompt_from_config`.

## Telegram (`telegram_bot.py`)
- Commands registered at the end of the file (`app.add_handler(CommandHandler(...))`); old names stay as aliases.
- Guided inputs keep their state in `context.user_data` (`trade`, `plan`); typed answers go to `_on_text`.
- Button callback data: prefixes like `tr|`, `rec|`, `aibtn|`, `aidbtn|`, `aipbtn|`, `alarm|` (`/smart_alert`,
  only on/off), `acfg|` (`/smart_alert_config`: `_alert_config_keyboard`, `_alert_detail`; `acfg|label` names a
  row and does nothing), `alrt|` (`/alert`: one menu item, its buttons run `/smart_alert`, `/smart_alert_config`,
  `/event_alert`, `/plan_alert` through `_run_command`). Target weights only in `/strategy`.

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
(`save_daily_results` / `load_daily_results`). Formats: [configuration.md](../configuration.md).

## Tests
`tests/` (local only): `conftest.py` with the `sandbox` fixture (own folder, sample `assets.ini` and
`transactions.csv`, messages collected in `sandbox.sent`). Network and API are replaced by monkeypatch.
