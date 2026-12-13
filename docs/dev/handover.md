# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md)
(why), [backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet
vs. Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names,
amounts): the repo is public. Last update: 13/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus:
  - a Guide that a beginner understands on the phone, keeps to the user's strategy (`strategy.txt`), shows only
    what matters for the asset and whose calls are checked against the market over time (Guide journal);
  - honest backtests (Aronson: count every trial, random test of the best);
  - a CaSa that tells clearly when something is wrong (`/status`, log levels).

## 2. Current state

- **Released as 0.1.20** (13/12/2026, tag `v0.1.20`, all in `CHANGELOG.md`). Nothing on `main` after it.
- All 602 tests pass in the `.venv` (pandas 3.1; `.venv/Scripts/python.exe -m pytest`, local only). CaSa needs
  Python 3.11 and pandas 3.
- **The Pi still runs 0.1.19** until the six program files are copied over `Z:` and the process is restarted in
  full (status.md "Released": which files; `/restart` in Telegram is not enough). Its packages already fit.
- License GPLv3 since 0.1.20 (`LICENSE` = gnu.org text).
- User docs (`readme.md`, `docs/*.md`) describe the current CaSa only: no old versions, old names or conversions
  (the user's wish); history in `CHANGELOG.md` and `docs/dev/`.
- Guide: the tidied request was checked with 9 real Sonnet answers (13/12); the later rule "only what is relevant
  or serious for the asset" is not seen in a real answer. The Telegram line below the answer shows tokens, no
  cost. The model is set in `config.ini [anthropic] model` (the user's file has Sonnet).
- Many 0.1.20 features are not seen in real use yet (list in status.md).

## 3. Files involved

- Last session (13/12): `main.py` (Guide template and task, `results_date`, `estimates`, commodities, update way
  back, double tap, VERSION), `func.py` (`estimate_trend`, `results_date_text`, `claude_usage_text`,
  `mask_secrets`, commodities, Yahoo waits), `classes.py` (`[commodities]`), `telegram_bot.py` (pause note,
  `_only_own_chat`), `requirements.txt`, `install_casa.bat`, `image/.../casa-setup`, `LICENSE`; tests (private)
  `test_estimates.py`, `test_commodities.py`, `test_installer.py` and others; all user docs, CHANGELOG, readme,
  decisions, architecture, status, model-comparison.
- Scratch tools (not in the repo): `scratchpad/guide_eval.py` builds the real Guide request for three cases in a
  copy of the user's files and can send it (costs money).

## 4. What changed

- 0.1.20 (13/12/2026): gold as `[commodities]`; Guide with analysts' estimates, results date, each rule once and
  only what matters; dividends and the split by sector and currency; quality within the sector, financial
  companies; Telegram keeps messages and `/pause`; Yahoo, update and security fixes; pandas 3 and Python 3.11;
  GPLv3; docs without old versions.
- 0.1.19 (12/12/2026): files in `data`, quality against a fixed list, messages for beginners, RSI as TradingView,
  clear chart patterns, exchange rate at the day's end, volume profile with Binance's day range.

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **CRLF files** (`main.py`, `telegram_bot.py`, `CHANGELOG.md`, `readme.md`, `status.md`): patch with
  `newline=''`, check the endings with `file`.
- **Running CaSa on the PC while the Pi runs** gives Telegram "Conflict"; use `/pause` on the Pi first.
- **"/update brings the push to the Pi"** was wrong twice: the Pi has no Git copy, only copying over `Z:` works.
- **A higher word limit for the Guide** (500 instead of 350) made the answers longer (13/12): keep 350.
- **Private details in the dev docs:** a held stock and the user's commodity were named in decisions, status and
  handover; found before the commit (13/12). Check the diff for holdings before every commit.
- **Ideas without an edge** (chart pattern breakouts, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

1. Copy the six program files to the Pi over `Z:` (asked, not answered; back up the old ones first), then the
   user restarts the Pi in full. Then check there: the start line "CaSa 0.1.20", `/pause` and the "Telegram active
   again" note, a commodity in the analysis, a Guide answer (language question, estimates, results date, length).
2. A test of the new Guide answer rule with 3 real answers (about 1 USD) - only on the user's go.
3. `/portfolio` stays (the user asked for alternatives: `/holdings`, `/pnl`; no choice yet).
4. Offered, not answered: the tracebacks of the 7 bot stops on the Pi (21/11-12/12); "NET AMOUNT" in
   `/transactions`; the 200-day distance in the native currency in the prompt; a backtest of Magee's Basing Points
   stop against Cross-EMA Sell.
5. New screenshots for `docs/telegram_message.png` and `docs/trading_result.jpg`; the Pi image of 12/12 is not
   flashed or uploaded (`gh` is not logged in on the PC).
6. The next release only when the user asks ("Yes, 0.1.x").
