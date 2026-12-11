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
