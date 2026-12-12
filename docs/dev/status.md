# Status

Update this file when a task ends or the plan changes. Last update: 11/12/2026.

## Released
- Newest tag: `v0.1.17` (11/12/2026). `/update`, `casa-update` and the installers take the newest tag;
  `casa-update origin/main` takes the newest commit (read from the script, not tried). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- `docs/trading_result.jpg` still shows the old header with the big number (new screenshot needed).
- CaSa stays English only: a German/English setting was started on 10/12/2026 and taken back at the user's wish.
- The user rewrote `strategy.txt` (private) on 11/12/2026: the retest is welcome but no longer required (the
  backtest of 09/12 found no edge for it, nor for the breakout or the trend turn), stop only below a confirmed swing
  low (not "provisional" in A), a loss budget per position, the ETF savings plan outside the entry, stop and size
  rules. Guide task: the two examples no longer assume a required retest ("# Wait: no clear move up from the bottom
  yet"; `AI_API_TASKS`, no hash). Left as it is: the template sentence "My retest is a fall back to a zone the price
  broke upwards ..." (still true for a welcome retest; a change would replace every unchanged `ai_prompt.txt`).

- Dates block (11/12/2026): the Guide task asks for the confirmed dates of the next 4 weeks as a block
  (```events, one `DD/MM/YYYY text` per line) instead of the "Dates:" line; the prompt file gets `/event_alert TT`
  as its first line (`EVENT_BLOCK_HEAD` / `EVENT_COMMAND_HEAD`, like the plan block), the API answer shows a
  "Dates: ..." line in its place and the button "📅 Save dates" (`split_event_answer`, `pending_events`,
  `save_ai_events`, callback `aievok|`). `/event_alert` takes several dates (`cl.split_event_lines`: each event
  starts at its date, so lost line breaks do not matter; `cl.add_events` skips a day the asset already has).
  `AI_API_TASKS` only, no hash. Not seen in a real answer yet.
- Guide journal: assets off in `assets.ini` had no prices, so their verdicts were never recorded (seen with
  such an asset in the Pi log); `_load_daily_prices` loads them for the verdict and in `update_journal`.
- `/status` as a small health check (the user wanted only real tests in the checklist, facts below): head of the
  start message (`_send_with_logo`), `_status_checks` -> (checks, facts): bot, analyses, files readable, disk, CPU
  temperature (`cpu_temperature`, Linux), live price Yahoo/CoinGecko (`func.current_price`), Claude key and model
  (`func.claude_check`: `models.retrieve`, free). Info: transactions, active plans, upcoming dates; memory of the
  total (`system_memory_total`), CPU load (`cpu_load`), minutes in the running time (also in the log line). Button
  "📄 Log file" (`logfile|send`, `telegram_bot._cb_logfile` sends the file itself). Not tried on the Pi yet.
- The button "🤖 Prompt" is now "🤖 Guide (File)" (user's wish: one name for both ways, file or API): button
  (`func.ai_buttons`), last line of alarms and infos "More information: 🤖 Guide (File or API)"
  (`func.decision_note`), file caption, /help, the replies of the asset choice; docs. `/ai_prompt` and the
  callback data `aibtn|` stay.
- Docs checked against the code (user's wish, 12/12): commands, config keys and signal table matched. Fixed:
  roadmap (own comparison index per asset is done; European sector ETFs stay open), features (new section
  Operation: /status, log levels, daily results kept, updates; no quarterly results for ETFs), readme (AI research
  = the Guide request as a file), configuration (daily_results.pkl is private; /status checks the CoinGecko key),
  architecture (log functions, daily_results.pkl). Online the docs change only with the next push.
- Figure list: SMA7 as a short euro amount (`func.format_euro_short`: 43.38 k€ instead of 43,384.68 €, at most 8
  characters like the volume 26.1B), so the bar stays in its column (user's wish).
- Log levels with Python's names (user's wish: every line date, time, level, message): DEBUG (not used), INFO,
  WARNING (written instead of WARN; `log_print` still accepts 'WARN'), ERROR, CRITICAL; the column is 8 wide,
  further lines indented by 31. CRITICAL where CaSa or a part of it does not work until you act: program error,
  bot stopped, Telegram Conflict (two instances), update failed, planalert.ini not readable, Claude key rejected
  or model not found. The console uses the same layout.
- Errors of libraries in the log (user's question why the 404 was not there): `func.log_library_errors()` (main
  program and bot) writes ERROR and above of library loggers (yfinance, telegram, httpx ...) to logfile.txt as
  ERROR with the library's name, a bot token replaced by `<token>`; CaSa's own `logging` calls (root logger) are
  skipped (they come with log_print), library warnings stay in the console. Console lines of Python logging now
  look like the log (`func.ConsoleFormat`: time, INFO/WARN/ERROR, library name) instead of "[BOT]", which was
  wrong anyway: the main program imports telegram_bot and used the same format.
- No earnings date request for an ETF (`func.next_earnings_date`): Yahoo answered 404 "No fundamentals data
  found for symbol: VWCE.DE" in the console at every start (harmless, but looked like an error).
- `/portfolio` right after a restart (user's report "No daily results yet"): every daily analysis saves its
  results in `daily_results.pkl` (private, in .gitignore); a start loads them ("Data as of" shows their time),
  not if the columns changed (other version) or the file is damaged.
- `/strategy`: buttons sorted by target weight, highest first; assets without a target after them in the order of
  `assets.ini` (user's wish).
- `/status` checklist (user's wish): memory of CaSa (warning from 1 GB) and CPU load (from 90 %) moved from Info
  to the checks; new checks "Critical errors from dd/mm: n" (⚠ from one), "Errors from dd/mm: n" and "Warnings from
  dd/mm: n" (always ✅) (`main.log_errors`: entries of the last 21 days per level in logfile.old.txt and
  logfile.txt, since the first day of the log when it is shorter; the old level WARN counts as WARNING); the log size left Info (the 📄 Log file button shows it). New check of the CoinGecko key with a free
  `/ping` (`func.coingecko_check`): the price requests ignore a wrong key (tested: wrong key 401 on /ping, 200 on
  /simple/price); without a key "no CoinGecko API key" in Info, as for Claude.
- `/status` on a Raspberry Pi 5 (user's wish): "Power about 3.1 W" and "Energy about 41 Wh since start" in the
  Info block. `main.board_power()` sums voltage x current of the board's supply rails (`vcgencmd pmic_read_adc`,
  only rails with both values); `power_sample()` every 5 minutes adds the mean of two readings times the time
  between them; a failed reading leaves a gap. Also in the 6-hourly health line. Nothing on Windows, a Pi 4 or
  without access to vcgencmd. Not yet tried on the Pi: the parsing follows the documented output format.
- `/alert` in the user's own words, a line per button (chosen by the user although they wrap on a phone):
  "Assets: Which assets do you want to watch?", "Signals: Which signals should trigger an alarm or info?",
  "Dates: Which events do you want a reminder for?", "Plans: Which buy, sell and stop prices should alert you?";
  buttons Assets, Signals, Dates, Plans (`_ALERT_MENU` holds button, line and command).
- `/status` shorter for the phone (user's wish: no line break on an iPhone, about 32 characters): short
  `RUN_NAMES` ("Crypto hourly 12:39, 2/2 ok", the day only when it is not today), "All 5 files readable" (names only
  of a file that cannot be read), "Disk: 53.3 of 59 GB free" (user's wish: with the total), "Yahoo: ...",
  "Claude API: <model>"; Info one fact per line with a label (`labels` in `send_status`: Running, Alarms since
  start, Memory, CPU load, Log file), "1 active plan" without "s". The test checks the 32 characters.
- `/check` is now `/analyse`; `/check`, `/event` and `/termin` are no longer accepted (user's wish). Docs checked
  against the code: help example of `/plan_alert` fixed, Guide example headline, guide journal note, roadmap
  (backtests in the repo done, sideways filter not planned), installers write Sonnet while the code default is Opus.

## Open points / ideas
- Share of the portfolio in the prompt: only when `transactions.csv` is complete.
- Max. risk per position: would need a new setting in `config.ini`.
- Backtest after 60 days with number of cases: needs a new backtest.
- Market comparison over 100 days (vsIndex / vsSector as quantiles, "market-driven" vs. "stock-specific"),
  altcoins vs. Bitcoin: proposed, not built yet.
- Plan expiry `valid-until` (set by the Guide from the setup: pattern duration, next event, at most 3 months)
  and the pattern duration in A: discussed, postponed by the user.
- Momentum sentence: "strong" (slope vs. 100 days) can meet a small real 5-day change (TSM: +0.4 %).
- More balance-sheet warning signs for the AI (Schilit, Financial Shenanigans: receivables or inventory growing
  much faster than sales, large one-off items, growth bought with acquisitions): proposed 11/12/2026, not chosen.
  Yahoo has Accounts Receivable, Inventory, Total Unusual Items and Purchase Of Business for 4 years (Inventory
  missing for some software firms, Stock Based Compensation for some).
- Guide and alarm journals: hit rate and average win / loss per verdict (Mauboussin, batting average and
  slugging) - not built, the average result is the measure that counts; only worth it with many weeks of results.
- Personal data (holdings, missing transactions) is not noted here: this file is public on GitHub.
- Roadmap: [roadmap.md](../roadmap.md).
