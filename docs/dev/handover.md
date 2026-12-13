# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (log of all changes), [decisions.md](decisions.md) (why),
[backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet vs.
Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names, amounts):
the repo is public. Last update: 13/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs and crypto.
- Current focus:
  - a Guide that a beginner understands on the phone, keeps to the user's strategy (`strategy.txt`) and whose
    calls are checked against the market over time (Guide journal);
  - honest backtests (Aronson: count every trial, random test of the best);
  - a CaSa that tells clearly when something is wrong (`/status`, log levels).

## 2. Current state

- All 602 tests pass with pandas 3.1 in the `.venv` (`.venv/Scripts/python.exe -m pytest`, local only; CaSa
  needs pandas 3 and Python 3.11 since 13/12). **Released as 0.1.19** (12/12/2026,
  all in `CHANGELOG.md`): the user's files in the folder `data`, quality figures against a fixed list of 99
  companies (night job), messages for beginners ("In short", coloured squares, plain words), RSI as TradingView,
  only clear chart patterns without a target, exchange rate at the end of the day, volume profile as TradingView
  (crypto: Binance pair in `assets.ini`), `/status` checks Python and the packages and can clear the log.
  Commit and push only when the user says so. `/update` and `casa-update` take the newest tag.
- Not seen in real use yet (status.md): the move into `data` on the Pi, the Binance pairs written into
  `assets.ini`, the volume profile and the squares line in a real alarm, the empty square in Telegram for Windows.
  The TradingView connector had reached its daily limit: the profile was compared with hourly bars of Yahoo and
  Binance instead.
- After 0.1.19 (committed and pushed 12/12, not on the Pi yet): the line that explained the squares is gone (the user's wish). The Pi runs 0.1.19
  from `~/Python` (no git checkout there: the user copies the program files over the share `Z:`); `requirements.txt`
  was missing there and was copied on 12/12. A CaSa 0.1.18 on the PC (started 21:47) ran at the same time as the Pi
  (Telegram Conflict in both logs); it sent the old "Bars:" line.
- `/status` tests Binance (13/12): one price and every pair of `assets.ini` (status.md).
- Quality sentence in the colour's words (13/12): "more expensive" / "cheaper", growth "better" /
  "worse than most large companies" (the user found "valued higher" positive next to a red bar).
- Telegram sends again after a network error or "too many requests", and an info arrives without a sound
  (13/12; from reading freqtrade and five other projects at the user's request, decisions.md:
  what was built and what not, and why).
- Compared with commercial apps (13/12, decisions.md); the user then wanted both proposals: dividends from Yahoo
  count in the total P&L, the Loss limit alarm and the weekly result; below the daily P&L the split of the stocks
  and ETFs by sector and currency (13/12, not seen in Telegram yet).
- Quality figures within the sector (13/12, the user's wish): `quality_list.txt` 330 companies,
  30 per sector; the own past compared on the same profit figure (Netflix and Siemens had turned round).
  The first night after the update loads the new companies; until then "not compared".
- A ChatGPT review of CaSa (13/12, the user's zip, not in the repo): all 12 findings are real; my assessment
  is in `_archiv/` (private). Package 1 is built (the user's go): the 22:30 run analyses
  stocks again, the plan stop and turn up use finished closes only (decisions.md). Package 2 is built too
  (13/12): Telegram keeps a message while it cannot be reached and sends it later, network
  problems are their own log level `NETWORK` and a line in `/status` (the user's wish). Package 3 too (13/12): daily P&L with the quantity of now, buys of today from their cost, stock splits from Yahoo
  (decisions.md). The rest waits. A second
  ChatGPT message on security: assessed (in `_archiv/`), a small package 6 proposed, nothing built (status.md).
- Guide language (13/12, the user's wish): the bot asks English, Deutsch or Français before every
  Guide; one line at the end of the request, the template unchanged (decisions.md). No real answer seen yet.
- `docs/comparison.md` (13/12, the user's wish): CaSa compared with 11 tools in the style of a
  consumer test, linked from the readme; graded by CaSa's author, which the page says.
- 300 days loaded for crypto and stocks (13/12): the vsSMA200 bar compared only 50 days before
  (Itochu >14% instead of >42%); the analysis still uses the last 250 (decisions.md).
- CaSa stays English only (the user had a language setting taken back, 10/12/2026).
- `strategy.txt` rewritten with the user (11/12/2026, private, backup in `backup/`); not seen in a real Guide
  answer yet. Several Guide changes of 0.1.17 and after are not seen in a real answer yet either (status.md).
- Model comparison done: Opus won 13.5 of 16 blind cases; about 1.4 USD per Guide answer with Opus, 0.3 with
  Sonnet. **The user has not chosen yet** (`config.ini [anthropic] model`, private).

## 3. Files involved

- Last change (13/12, evening): the Guide answer only with what is relevant or serious for the asset (FORM in
  `AI_API_TASKS['decision']`, the relevance rule moved from part C), "answer each warning of Plan check" back;
  `func.claude_usage_text` without cost; user docs without old versions (alerts, commands, configuration,
  installation, roadmap, features); `LICENSE` GPLv3 (gnu.org text), readme, CHANGELOG. Not committed; the new
  answer rule is not seen in a real answer (a test of 3 answers costs about 1 USD, ask first).
- Before (13/12): Guide request tidied up (not committed) - `main.py` (part C of `AI_PROMPT_TEMPLATE`
  without the rules the Guide task gives, the line `{results_date}`, `AI_API_TASKS['decision']`: repeats out,
  big players optional, results clause; word limit 350 kept), `func.results_date_text`, `tests/conftest.py`,
  `tests/test_estimates.py`, `tests/test_review.py`, `tests/test_ai_api.py`; docs CHANGELOG, features,
  decisions, model-comparison, architecture. 9 real Guide answers in the scratchpad `guide_eval/` (not kept).
- Before (13/12): the analysts' estimates for the Guide (not committed) - `func.estimate_trend`,
  `main.py` (`{estimates}` in `AI_PROMPT_TEMPLATE`, hash `66bbb...` of 0.1.19 in `OLD_AI_PROMPT_HASHES`, a
  sentence in `AI_API_TASKS['decision']`, the research line), `tests/test_estimates.py`, `tests/conftest.py`;
  docs CHANGELOG, features, architecture, decisions.
- Then (13/12): Guide review - fixed "1 touches" (`zone_text` in `_ai_question`) and the place of the estimates
  sentence in `AI_API_TASKS['decision']`; the larger proposal was built afterwards (Last change).
- Before (13/12): packages 5 and 6 and gold (not committed) - `func.py` (`YAHOO_EMPTY_WAITS` in
  `get_stock`, `mask_secrets`, `claude` returns `cut_off`/`search_errors`/`sources`, `claude_notes`, `commodities`,
  `is_commodity`, `TYPE_LABELS`, `SPLIT_GROUPS`), `main.py` (`update_casa` with version check and way back,
  `guide_answered` in `handle_command`, `guide_name`, commodity research in `_ai_question`), `telegram_bot.py`
  (`_only_own_chat`, `asked` in `_cb_ai_language`), `classes.py` (`[commodities]`, `read_commodities`),
  `requirements.txt` (upper bounds), installers (empty `[commodities]`); tests `test_commodities.py` (new),
  `test_update.py`, `test_ai_api.py`, `test_claude.py`, `test_bot.py`, `test_telegram_retry.py`,
  `test_dividends.py`; docs CHANGELOG, configuration, commands, features, installation, architecture, decisions.
  The user's `assets.ini` (PC and Pi share) got the section `[commodities]` (backups in `backup/`).
- Before (13/12): the pause reply is one sentence (`_start_pause`), and the note "Telegram active again"
  at the end of the pause (`_pause_telegram` sets `pause_over`, `_notify_worker` sends `_pause_over_text` before
  the held messages; `_paused` is now "`paused_until` in bot_data") in `telegram_bot.py`; tests in `test_bot.py`,
  `test_telegram_retry.py`; docs commands, CHANGELOG. Not committed.
- Before (13/12): pandas 3 only, Python 3.11 or newer (not committed) - `requirements.txt`,
  `install_casa.bat` (`find_python`, `install_packages` makes an older `.venv` again), `main.py`
  (`version_checks`, `update_casa` stops on an older Python), `func.py` (`day_of_week`); tests
  `test_installer.py` (new), `test_update.py`, `test_bot_ui.py`, `test_pnl_history.py`; docs CHANGELOG,
  installation, decisions; CLAUDE.md (tests in the `.venv`).
- Before (13/12): package 4, committed and pushed - `func.py` (`financial_kind`, `FINANCIAL_ORDINARY`,
  `FINANCIAL_TURNOVER`, `_same_year`, `_financial`, `_at_today_price`; `fetch_quality` saves `financial` as
  False/'bank'/'exchange', `ebitda`, `statement_ebitda`; `quality` with `groups` per figure), tests in
  `test_quality.py`; docs CHANGELOG, alerts, features, architecture, decisions.
- Before (13/12, committed and pushed): `/settings` menu (Status, Update, Restart, Pause) and the Telegram pause `/pause` -
  `telegram_bot.py` (`_SETTINGS_MENU`, `_reply_menu`, `_run_menu_choice`, `_cmd_pause`, `_cb_pause`, `_start_pause`,
  `_pause_telegram`, `_paused`; `_notify_worker` and `_keep` hold messages during the pause; `_late_note` names the
  pause), tests in `test_bot.py` and `test_telegram_retry.py`, `test_ai_api.py` (menu); docs CHANGELOG, commands,
  features, installation, configuration, architecture, decisions. Not yet tried with the real Telegram.
- Before (13/12): package 3 - `func.py` (`position_balances`, `stock_splits`, `NO_SPLITS`), `classes.py`
  (`pnl_fields`, `position_pnl`, `split_adjusted` at the start of the P&L functions), `main.py` (`send_pnl`),
  tests `test_positions.py` (new), `conftest.py` (`func.stock_splits` stubbed); docs CHANGELOG, configuration,
  features, architecture, decisions.
- Before (13/12): package 2 and the Guide language - `telegram_bot.py` (`_with_retry` pauses, `_deliver`,
  `_send_item`, `_keep`, `_drop`, `_notify_worker`, `_language_question`, `_cb_ai_language`), `func.py`
  (`is_network_error`, `level_of`, `reachable`, `no_data`, `get_stock`, `get_crypto`, `log_message`), `main.py`
  (`log_errors`, `/status` line, `_analyse_items`, `guide_request`, `ai_prompt`, `ai_api`), `classes.py` (journal
  log levels); tests `test_telegram_retry.py`, `test_ai_api.py`, `test_bot_ui.py`, `test_bot.py`, `test_album.py`,
  `conftest.py` (`func.reachable` stubbed); docs CHANGELOG, readme, commands, configuration, features, alerts,
  architecture, decisions.
- Before (13/12): `docs/comparison.md` (new), `readme.md` (two links), CHANGELOG; the assessment of the
  second ChatGPT message in `_archiv/` (private).
- Before (13/12): package 1 of the review - `main.py` (`_is_stock_trading_hours`, `_plan_closes`,
  `_plan_stop`, `_plan_turn`, `plan_alert_check`, `daily_prices_day`, `plan_closes`, restart carry-over),
  `classes.py` (`PLAN_HEADER`: replaced in planalert.ini at the start), `telegram_bot.py` (two plan texts),
  `tests/test_plans.py`; docs configuration, CHANGELOG, decisions, architecture.
- Before (13/12): quality within the sector - `quality_list.txt` (330), `backtests/quality_list.py`,
  `func.py` (`statement_valuation`, `fetch_quality`, `_quality_due`, `quality`, `past_text`), `main.py`
  (`_broken_reasons`), `tests/test_quality.py`; docs alerts, features, configuration, readme, project-structure,
  CHANGELOG, decisions, architecture. The ChatGPT review: my assessment in `_archiv/`, nothing of it built.
- Before (13/12): dividends and split - `func.py` (`get_stock`, `dividends_per_share`, `lot_dividends`,
  `calc_state_fuctions`, `trading_statement_text`, `portfolio_split`), `classes.py` (`GroupedState`,
  `get_API_data`, `get_summary`, `dividend_payments`, `weekly_pnl`, `trading_statement`), `main.py` (`send_pnl`,
  `send_pnl_chart`, `daily_dividends`), `tests/test_dividends.py`; docs alerts, features, CHANGELOG, decisions.
- Before (13/12): `telegram_bot.py` (`_with_retry`, `_send_photo`, `_send_text(silent)`, `_send_album`,
  `_send_document`, `_notify_worker`), `func.py` (`binance_check`, `LONG_HISTORY`, `indicators_long`,
  `quality`, `pushover_image(silent)`), `classes.py` (`get_API_data`, `process_data`, `plot_send`), `main.py`
  (`_status_checks`, `_daily_analysis`), tests `test_telegram_retry.py`, `test_bot_ui.py`, `test_analysis.py`,
  `test_quality.py`; docs alerts, commands, configuration, features, CHANGELOG, decisions.
- Before: `func.py` (`volume_profile`, `crypto_day_range`, `_binance_pair`, `crypto_tickers`,
  `find_binance_pairs`, `binance_pairs_ini`, `PERCENTILE_EMPTY`, the squares
  line in `analysis_details`), `classes.py` (`plot_send`, `read_binance_pairs`, `fill_binance_pairs`, `set_alarm`), `main.py` (`single_daily_analysis`,
  `load_config_items`),
  `tests/test_analysis.py`, `tests/conftest.py` (Binance stubbed), docs alerts, features, readme, architecture. Before: `classes.py` (`DATA_DIR`, `USER_FILES`, `move_to_data_folder`, `doubled_user_files`), `main.py`
  (`run_program`: move, then `data` as working folder; start message, `_status_checks`, logo by
  `func.PROGRAM_DIR`), `func.py` (`PROGRAM_DIR`, `read_quality_list`), `telegram_bot.py` (`_run_bot`),
  `install_casa.bat` (`user_file`, `uses_data_folder`), `image/` (`casa-setup`, `motd`, `casa-update`,
  `casa_config.py`, `build_image.sh`), `.gitignore`, backtests and evals (`chdir` to `data`), `tests/conftest.py`,
  `tests/test_data_folder.py`; docs configuration, installation, project-structure, readme, architecture.
- Before: `quality_list.txt` (new, public), `backtests/quality_list.py` (builds it), `func.py`
  (`read_quality_list`, `refresh_quality_list`, `_quality_due`, `quality`), `main.py` (`update_quality_list`,
  schedule, template line + old hash), `classes.py` (`SCHEDULE_DEFAULTS`, `QUALITY_LIST_LINE`, `update_config`),
  `tests/test_quality.py`, `tests/test_review.py`; docs alerts, configuration, features, project-structure.
- Before: `main.py` (CRLF: `_status_checks`, `send_status`, `log_errors`, `process_memory`,
  `board_power`, `power_sample`, `save_daily_results` / `load_daily_results`, `DAILY_RESULTS_FILE`),
  `func.py` (`log_print` levels, `ConsoleFormat`, `log_library_errors`, `coingecko_check`, `next_earnings_date`,
  `format_euro_short`, `ai_buttons`, `decision_note`), `telegram_bot.py` (CRLF: logging setup, `_ALERT_MENU`,
  `_strategy_view`, critical log lines), `tests/test_bot_ui.py`, `tests/test_bot.py`, `.gitignore`.
- Docs: `commands.md` (/status, /alert, /strategy, /portfolio), `configuration.md` (log levels, private files),
  `features.md` (section Operation), `roadmap.md`, `readme.md`, `architecture.md`, `decisions.md`.

## 4. What changed

- 0.1.19 (12/12/2026): files in `data`, quality against a fixed list, messages for beginners, RSI as TradingView,
  clear chart patterns, exchange rate at the day's end, volume profile with Binance's day range (point 2).
- 0.1.18 (12/12/2026): `/status` health check with power on the Pi 5, log levels, dates block of the Guide,
  `/analyse`, Guide (File), daily results over a restart (point 2, CHANGELOG.md).
- 0.1.17 (11/12/2026): quality figures for the Guide, business or risk, `/alert` menu, `/event_alert`, test mode
  removed.

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **`main.py` and `telegram_bot.py` are CRLF:** patch with `newline=''`, check the endings with `file`.
- **A patch with the wrong indentation** failed on 12/12 (nothing written): copy the old text from the file.
- **Running CaSa on the PC while the Pi runs** gives Telegram "Conflict" (two instances, now CRITICAL).
- **Tests only with the global Python (pandas 2.3)** missed an error of the FX fix that CaSa's `.venv` (pandas
  3.1) showed at once: daily and hourly Yahoo bars have different date units. Since 13/12 only pandas 3 counts: run
  the tests in the `.venv` (CLAUDE.md).
- **Ideas without an edge** (chart pattern breakouts, also with stock-pattern's recognition, the stricter rules and an exit at the turn, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

00. The ChatGPT review: packages 1 to 4 are pushed; 5 and 6 (without the service unit lines) are built, with
   pandas 3 only, the pause reply and note, and gold as `[commodities]` (13/12, not committed). Next: commit and
   push on the user's word, then copy the program files to the Pi share (the Pi has no Git copy) and restart it;
   there check `/pause`, the "Telegram active again" note, a commodity in the analysis and a Guide answer.
0. On the Pi after the update: `/status` (power lines of the Pi 5, temperature, the log counts, the CoinGecko and
   Claude checks), the new log layout, `/portfolio` right after a restart. After the 13/12 changes are on the
   Pi: an info comes without a sound, an alarm with one; NETWORK lines "Telegram: network error ... try 2 of 4",
   "/status" with "Network problems from ...", the language question before a Guide and a German or French answer.
   Offered, not answered: the 200-day distance in the native currency in part A of the prompt (the dollar move
   is part of CaSa's euro trend). Check the coloured bars on the phone (line width) and the Growth bar after Monday's
   stock analysis.
1. The bot stopped 7 times on the Pi between 21/11 and 12/12 ("Telegram bot stopped with an error"): look at the
   tracebacks in the Pi log (offered, not asked yet).
2. Guide model of the API: Sonnet or Opus (not answered). Are all stocks and ETFs in `transactions.csv` (asked)?
3. Word limit: tested 13/12 - 500 made the answers longer, 350 stays; answers are about 650 words.
4. `/transactions` table: header "AMOUNT" could be "NET AMOUNT" (offered, not answered).
5. Packages: the PC `.venv` was upgraded on 12/12 (pandas 3.1.2, anthropic 2.20.0; all tests pass, a paid
   Claude call was not tried). The Pi has pandas 3.1.0 and gets the new ones with the next `casa-update` / update button.
6. Alarm message for beginners: built (12/12). Check on the phone after the update: the "In
   short" line, the "Bars: …" line, a pattern message without a target. The screenshot `docs/telegram_message.png`
   shows the old head (new one only with the user's message).
7. Comparison list of the quality figures: released in 0.1.19. After the update on the Pi: the log
   line "Comparison list: figures of 99 stocks loaded" the next morning, then the bars and "large companies" in
   a stock message. The list is fixed: to renew it (e.g. once a year) run `backtests/quality_list.py` again.
   Test run on the PC: 97 companies in 5 minutes, no failure. The user chose the night job over fixed comparison
   values shipped with CaSa (12/12). Offered: a backtest of Magee's Basing Points stop as an exit against
   Cross-EMA Sell.
8. Folder `data`: released in 0.1.19. The PC moved its files on 12/12; the Pi moves them at its first start
   after `/update` (check the start message and that the network share shows them under `data`). An old
   image's `casa-setup` does not find the keys in `data` (installation.md says how to install the new one).
   New image built 12/12 (`image/deploy/casa-raspberry-pi.img.xz`, it installs 0.1.19 now): not flashed, not
   uploaded to the GitHub release `pi-image` (the user uploads it; `gh` is not logged in on the PC).
9. The next release only when the user asks ("Yes, 0.1.x"). Compare the volume profile with the TradingView
   connector when its daily limit allows (the user asked for it on 12/12; its limit was reached).
