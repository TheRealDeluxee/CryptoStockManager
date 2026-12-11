# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (log of all changes), [decisions.md](decisions.md) (why),
[backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet vs.
Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names, amounts):
the repo is public. Last update: 11/12/2026 (late).

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs and crypto.
- Current focus:
  - a Guide that a beginner understands on the phone, keeps to the user's strategy (`strategy.txt`) and whose
    calls are checked against the market over time (Guide journal);
  - honest backtests (Aronson, Evidence-Based Technical Analysis: count every trial, random test of the best).

## 2. Current state

- All 465 tests pass (`python -m pytest -q`, local only). **Released as 0.1.17** (11/12/2026); on `main` after it,
  committed and pushed, not released: Guide examples, dates block, Guide journal fix, `/status` health check,
  `/analyse`, doc fixes (below and in status.md). Commit and push only when the user says so. `/update` and `casa-update` take the newest tag.
- CaSa stays English only: a German/English setting was started and taken back at the user's wish (10/12/2026).
- `strategy.txt` rewritten with the user (11/12/2026, private, backup in `backup/`): retest welcome but not required,
  stop below a confirmed low, loss budget filled in, ETF savings plan outside the rules. Guide examples neutral
  (on `main` after 0.1.17, not released). Not seen in a real Guide answer yet.
- In 0.1.17: the Guide says whether a move comes from the business or only from a smaller risk
  and what would bring the risk back (`AI_API_TASKS["decision"]`); the AI quality line has free cash flow / net
  income and EV/EBITDA at past year-ends (`func.cash_conversion`, `func.past_valuation`); fix of the revenue row
  (`Operating Revenue`: growth was missing for almost all stocks, so `growth below 0` never held); the growth the
  price assumes against the base rate of sales growth (`func.implied_growth`, `func.base_rate`) and a figure behind
  the 5-year reason (Damodaran); after four more papers (decisions.md) Profit and Safety of the year before
  (`func._strength`), the saved 5-year view in the Guide's plan line (news checked against it) and a sentence on
  EV/EBITDA across different businesses. None of it seen in a real Guide answer yet.
- Framing test run (4.97 USD, `docs/dev/framing-test.md`): wording the figures from the good or the bad side
  changed none of the 96 Sonnet verdicts; nothing changed in CaSa. No case was close to a buy.
- Model comparison done (13.43 USD): Opus won 13.5 of 16 blind cases and meets the fixed rule; a Guide answer
  costs about 1.4 USD with Opus and 0.3 USD with Sonnet. **The user has not chosen yet**; the model is
  `config.ini [anthropic] model` (private file, on the PC and on the Pi).
- Both models write about 550-600 words although the task allows 350 (every answer, both models).
- The Guide has 20 web searches and a budget sentence; the Guide journal records every verdict (API only).
- 🤖 Prompt sends one text file for an AI app (Claude, ChatGPT ...) with exactly the Guide's text (no API
  costs). The file arrives in Telegram; the user got answers from ChatGPT and Claude with it (10/12/2026).
- Share above the target weight: excess in euro and shares in the line "Share / Target", rule in the Guide task
  (`classes.target_text`, `AI_API_TASKS`); not seen in a real answer yet.
- Dates block: the Guide writes the confirmed dates of the next 4 weeks as a block; file:
  `/event_alert <symbol>` + one date per line to paste, API: button "📅 Save dates"; `/event_alert` takes several
  dates, a day the asset already has is skipped. Not seen in a real answer yet.
- Guide journal fix: verdicts on assets off in `assets.ini` were never recorded;
  prices are now loaded (`_load_daily_prices`).
- `/status`: a small health check with only real tests in the checklist (live prices, free Claude
  check, CPU temperature), facts below, button "📄 Log file". `/check` renamed `/analyse`; `/check`, `/event`,
  `/termin` no longer accepted. Docs checked against the code (details in status.md).
- The plan of the file answer is a block starting with `/plan_alert <symbol>` to paste into the bot (with the 5-year
  view); the API keeps its button. Not tried with a real answer yet.
- New in the Guide task (API and file): one action per price level, a sale below the average cost is named as a loss;
  CaSa's sell-zone message is then "Partial sale". Not seen in a real answer yet.
- Last line of alarms and infos (`func.decision_note`): not a buy decision, AI request for more information, the user
  decides. The user keeps the buy signals as alarms: they choose what to look at, then Prompt or Guide checks it.

## 3. Files involved

- This session: `main.py` (`EVENT_*_HEAD`, `split_event_answer`, `save_ai_events`, `_load_daily_prices`,
  `_status_checks`, `_send_with_logo`), `classes.py` (`split_event_lines`, `add_events`, `events_saved_text`),
  `telegram_bot.py` (`_cmd_event`, `_cb_ai_plan` for both save buttons), `tests/test_event_block.py`.
- `main.py` (CRLF): `AI_API_SEARCHES`, `AI_API_TASKS['decision']`, `ai_api` -> `_journal_guide`,
  `update_journal` and `send_journal_report` (both journals); `guide_request` (one text for API and file),
  `ai_prompt` -> `func.pushover_file` -> `telegram_bot._send_document` (CRLF).
- `classes.py`: alarm journal and Guide journal (`guide_verdict`, `guide_journal_add/update/stats/report`,
  `GUIDE_WEEKS = (4, 13)`); new private file `guide_journal.csv` (`.gitignore`, installer list, CLAUDE.md).
- `backtests/common.py`: `MIN_CLUSTERS_HALF = 30`, `read_trials` / `trials_total` with `backtests/trials.csv`
  (13 tests, 125 trials), `best_of_random` / `trade_pools` / `event_pools` / `print_best_of_random`, `release(...,
  random_p)`, `judge(..., random_test=True)`; `dip_vs_trend.py` prints the random test as information only.
- `evals/` (only local, not on GitHub): `model_compare.py` and `results/` (grades, blind files, key, report).

## 4. What changed (in 0.1.17, all of it in `CHANGELOG.md`)

- This session: more quality figures for the Guide (cash conversion, past EV/EBITDA, the growth the price assumes,
  the year before), business or risk, the 5-year view checked against news, revenue row fix, review fixes;
  framing test (no effect); Telegram: `/alert` menu, `/event_alert`, `/smart_alert` only on/off,
  `/smart_alert_config` in words; test mode removed.
- 0.1.16 (10/12/2026): `strategy.txt` targets, Guide journal, prompt as one file, Guide for the phone, honest
  backtests.

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **`main.py` is CRLF:** patch script with `newline=''`, check the endings; most docs and `classes.py` are LF.
- **`grep -c $'\r'` in a Bash loop** reported CR in LF files: check line endings with Python (`count(b'\r\n')`).
- **Opus runs of the comparison hung** once (requests stuck): stop, check the process, resume the missing cases.
- **12 web searches were used up** in every research call of the comparison: a search batch over `max_uses`
  fails as a whole; hence 20 searches and the budget sentence.
- **Grading claims:** two answers stated wrong price facts ("never closed above"); check such claims in the frozen
  case data (`evals/results/cases/*.json`) before grading.
- **Ideas without an edge** (chart pattern breakouts, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

0. On the Pi after the update: check `/status` (temperature, CPU load, the Claude check with the real key, 📄 Log
   file) and a Guide answer with dates (button and pasted block). Model for new users: the installers write Sonnet,
   the code default is Opus (user to decide with point 1).

1. Are all stocks and ETFs in `transactions.csv`? Asked, not answered; otherwise the shares are too high. Guide
   model of the API: Sonnet or Opus, not answered either (Opus works in the app).
2. The 350-word limit is ignored by both models: raise it to what is needed or shorten the task (prompt change).
3. After the update on the Pi: the `/alert` menu in Telegram (appears after the restart), the log line
   "config.ini: test_mode removed"; from 0.1.16 still: `assets.ini` converted, the new last line of the alarms.
4. `strategy.txt`: some lines are still empty (asked, not answered).
5. Quality test stage 1 needs a contact for the SEC User-Agent (user's OK, environment variable `SEC_USER_AGENT`).
6. Which stop the user really uses (CaSa's evening message or a stop order at the broker).
7. Ideas not chosen yet (status.md, open points): balance-sheet warning signs, hit rate in the journals.
