# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (log of all changes), [decisions.md](decisions.md) (why),
[backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet vs.
Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names, amounts):
the repo is public. Last update: 12/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs and crypto.
- Current focus:
  - a Guide that a beginner understands on the phone, keeps to the user's strategy (`strategy.txt`) and whose
    calls are checked against the market over time (Guide journal);
  - honest backtests (Aronson: count every trial, random test of the best);
  - a CaSa that tells clearly when something is wrong (`/status`, log levels).

## 2. Current state

- All 515 tests pass (pandas 2.3 and 3.1) (`python -m pytest -q`, local only). **Released as 0.1.18** (12/12/2026, all in
  `CHANGELOG.md`): Guide examples, dates block, Guide journal fix, `/status` health check, `/analyse`, and the
  list below. Commit and push only when the user says so. `/update` and `casa-update` take the newest tag.
- In 0.1.18, from 12/12 (not yet seen on the Pi):
  - `/status`: short lines for the phone, one fact per line; checks for disk (free of total), memory (from 1 GB),
    CPU load (from 90 %), CPU temperature, the log of 3 weeks per level (critical ⚠ from one, errors, warnings),
    the CoinGecko key (free `/ping`: price requests ignore a wrong key); on a Raspberry Pi 5 power and energy
    since the start (`board_power`, `vcgencmd pmic_read_adc`, parsing not tried on the device).
  - Log levels DEBUG (unused), INFO, WARNING, ERROR, CRITICAL, column 8 wide, same layout in the console
    (`func.ConsoleFormat`, no more "[BOT]"); library errors also in the log (`func.log_library_errors`).
  - "🤖 Prompt" is "🤖 Guide (File)"; `/alert` menu lines in the user's words; `/strategy` buttons sorted by target.
  - Daily results kept over a restart (`daily_results.pkl`, private); no earnings request for ETFs; SMA7 as
    "43.38 k€" in the figure list; docs checked against the code.
- After 0.1.18 (not committed): exchange rate at the end of the day (Yahoo's daily FX bar is the midnight value
  at its start; found by an AI review, checked with hourly bars and TradingView), the same for the plan alerts and
  EUR/USD; weekly averages with the change over 13 and 4 weeks; the Guide writes no plan without prices (user's
  decision); /status button "🗑 Clear log file" (asks first); coloured bars in the messages (green good, yellow
  neutral, red bad; user's wish) and sentences that say what the figures measure (momentum = trend line with the
  real price change, 7-day level, trend only with a rising average, RSI limit and rank, market "in line" first,
  EV/EBITDA vs. its own past year-ends); the RSI with Wilder's smoothing as TradingView (backtest first:
  Score>8 and Oversold not worse, also split by Lynch type, `backtests/rsi_method.py`); /status checks Python and
  the packages of requirements.txt in two lines ("Python version ok", "Libs version ok"; ⚠ with the names when
  one is missing or a newer one is out, PyPI); chart patterns compared with stock-pattern (backtest only: neither
  has an edge); then stricter chart patterns (user's wish: closing prices, larger swings, a prior trend, breakout
  soon after the pattern; blind check 12 of 16 clear, none wrong; about 1 forming pattern per stock and year); then the alarm message for beginners (user's
  choice "all four": "In short: …" first, "Price score … not the company", a line that explains the bars, no price
  target for chart patterns in text and chart); then the quality figures against a fixed list of 99 large US and
  European companies (`quality_list.txt`, figures loaded at night, `[schedule] quality_list = 03:00`) instead of
  the user's own stocks (user's wish); Lo, Mamaysky & Wang (2000) read in full: nothing to change, the earlier
  note in decisions.md corrected; Edwards & Magee (11th edition) read: nothing to change; then the user's files in
  the folder `data` (user's wish: moved at the start, never replacing a file there; Windows wizard, Pi wizard,
  login text and `.gitignore` adapted; a new image built from the working tree, point 6); committed and pushed
  12/12 (no release). After it, not committed: the empty square with the emoji sign (Windows Telegram drew it
  small), the squares line in plain words, the chart's volume profile over each day's low-high as TradingView
  (crypto: high/low from Binance's public day candles, only for the chart; the pair as third field in
  assets.ini, written by CaSa at the start). Not compared with the TradingView connector yet (its daily limit
  was reached). The user's own assets.ini gets the pairs at the next start of this code.
  Details in status.md and decisions.md.
- CaSa stays English only (the user had a language setting taken back, 10/12/2026).
- `strategy.txt` rewritten with the user (11/12/2026, private, backup in `backup/`); not seen in a real Guide
  answer yet. Several Guide changes of 0.1.17 and after are not seen in a real answer yet either (status.md).
- Model comparison done: Opus won 13.5 of 16 blind cases; about 1.4 USD per Guide answer with Opus, 0.3 with
  Sonnet. **The user has not chosen yet** (`config.ini [anthropic] model`, private).

## 3. Files involved

- Last change: `func.py` (`volume_profile`, `crypto_day_range`, `_binance_pair`, `crypto_tickers`,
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
  3.1) showed at once: daily and hourly Yahoo bars have different date units. Run the tests with both (CLAUDE.md).
- **Ideas without an edge** (chart pattern breakouts, also with stock-pattern's recognition, the stricter rules and an exit at the turn, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

0. On the Pi after the update: `/status` (power lines of the Pi 5, temperature, the log counts, the CoinGecko and
   Claude checks), the new log layout, `/portfolio` right after a restart.
   Offered, not answered: the 200-day distance in the native currency in part A of the prompt (the dollar move
   is part of CaSa's euro trend). Check the coloured bars on the phone (line width) and the Growth bar after Monday's
   stock analysis.
1. The bot stopped 7 times on the Pi between 21/11 and 12/12 ("Telegram bot stopped with an error"): look at the
   tracebacks in the Pi log (offered, not asked yet).
2. Guide model of the API: Sonnet or Opus (not answered). Are all stocks and ETFs in `transactions.csv` (asked)?
3. The 350-word limit is ignored by both models: raise it or shorten the task (prompt change).
4. `/transactions` table: header "AMOUNT" could be "NET AMOUNT" (offered, not answered).
5. Packages: the PC `.venv` was upgraded on 12/12 (pandas 3.1.2, anthropic 2.20.0; all tests pass, a paid
   Claude call was not tried). The Pi has pandas 3.1.0 and gets the new ones with the next `casa-update` / update button.
6. Alarm message for beginners: built (12/12, not committed). Check on the phone after the update: the "In
   short" line, the "Bars: …" line, a pattern message without a target. The screenshot `docs/telegram_message.png`
   shows the old head (new one only with the user's message).
7. Comparison list of the quality figures: built (12/12, not committed). After the update on the Pi: the log
   line "Comparison list: figures of 99 stocks loaded" the next morning, then the bars and "large companies" in
   a stock message. The list is fixed: to renew it (e.g. once a year) run `backtests/quality_list.py` again.
   Test run on the PC: 97 companies in 5 minutes, no failure. The user chose the night job over fixed comparison
   values shipped with CaSa (12/12). Offered: a backtest of Magee's Basing Points stop as an exit against
   Cross-EMA Sell.
8. Folder `data`: built (12/12, not committed). Not tried yet: a real start (it moves the real files: on the PC
   at the next `start_casa.bat`, on the Pi after an update to a version with it). The Pi takes the newest tag:
   until a release the Pi and a new image get 0.1.18, whose files stay next to `main.py` (the wizards handle
   both). An old image's `casa-setup` does not find the keys in `data` (installation.md says how to install
   the new one). New image built (`image/deploy/image_2026-12-12-casa.img.xz`): not flashed, not uploaded to
   the GitHub release `pi-image` (installation.md links `casa-raspberry-pi.img.xz` there; `gh` is not logged
   in on the PC). It still installs the newest release (0.1.18) at the first login.
9. A release only when the user asks ("Yes, 0.1.x").
