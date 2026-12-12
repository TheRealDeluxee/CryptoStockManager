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

- All 477 tests pass (`python -m pytest -q`, local only). **Released as 0.1.18** (12/12/2026, all in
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
- CaSa stays English only (the user had a language setting taken back, 10/12/2026).
- `strategy.txt` rewritten with the user (11/12/2026, private, backup in `backup/`); not seen in a real Guide
  answer yet. Several Guide changes of 0.1.17 and after are not seen in a real answer yet either (status.md).
- Model comparison done: Opus won 13.5 of 16 blind cases; about 1.4 USD per Guide answer with Opus, 0.3 with
  Sonnet. **The user has not chosen yet** (`config.ini [anthropic] model`, private).

## 3. Files involved

- This session: `main.py` (CRLF: `_status_checks`, `send_status`, `log_errors`, `process_memory`,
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
- **Ideas without an edge** (chart pattern breakouts, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

0. On the Pi after the update: `/status` (power lines of the Pi 5, temperature, the log counts, the CoinGecko and
   Claude checks), the new log layout, `/portfolio` right after a restart.
1. The bot stopped 7 times on the Pi between 21/11 and 12/12 ("Telegram bot stopped with an error"): look at the
   tracebacks in the Pi log (offered, not asked yet).
2. Guide model of the API: Sonnet or Opus (not answered). Are all stocks and ETFs in `transactions.csv` (asked)?
3. The 350-word limit is ignored by both models: raise it or shorten the task (prompt change).
4. `/transactions` table: header "AMOUNT" could be "NET AMOUNT" (offered, not answered).
5. A release only when the user asks ("Yes, 0.1.x").
