# Status

Update this file when a task ends or the plan changes. Last update: 11/12/2026.

## Released
- Newest tag: `v0.1.16` (10/12/2026). `/update`, `casa-update` and the installers take the newest tag;
  `casa-update origin/main` takes the newest commit (read from the script, not tried). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- `docs/trading_result.jpg` still shows the old header with the big number (new screenshot needed).
- CaSa stays English only: a German/English setting was started on 10/12/2026 and taken back at the user's wish.
- Guide (API and file): says whether a move comes from a changed business or only from a smaller or larger risk
  (rates, tariffs, a lawsuit, a conflict); "What speaks against it" names what would bring that risk back
  (`AI_API_TASKS["decision"]` DECISION and FORM; no template change, no hash). Not seen in a real answer yet.
- Quality line of the AI request (not the message): free cash flow / net income over the last years
  (`func.cash_conversion`) and EV/EBITDA at the past year-ends (`func.past_valuation`, rough), plus one sentence in
  READING THE DATA. Cache entries without `fcf` are loaded again once (two more Yahoo requests per stock).
- The AI quality line also has the growth the price assumes (`func.implied_growth`: reverse DCF on last year's
  free cash flow, 8 % return, 10 years, then 2.5 %; today's price via `func._change_since`) against the base rate
  of sales growth by size (`func.base_rate`, Base Rate Book 2016). Guide (API and file): one sentence in Why, a
  sentence in READING THE DATA; the 5-year reason names the figure it moves (sales growth, margin, investment,
  risk), also in `thesis-5y`. No template change, no hash. Not seen in a real answer yet.
- After four more papers (decisions.md): the AI quality line has Profit and Safety of the year before
  (`func._strength`; cache entries without `safety_before` are loaded again once); the Guide's plan line has the
  saved 5-year view (`cl.plan_long_text`) and the Guide says which of its assumptions news or figures changed;
  READING THE DATA: EV/EBITDA across different businesses. No template change, no hash. Not seen in a real
  answer yet.
- `/smart_alert` buttons show only on/off, no target weight any more (user's wish: targets only in `/strategy`,
  clearer); the typed `/smart_alert <asset> target <%>` still works (`telegram_bot._alarm_keyboard`).
- `/smart_alert_config` in words instead of symbols (user's wish, too cluttered): the overview is a short text
  and one button per signal (`Positive-5: Alarm`, `Score>8: Stocks Info · Crypto Alarm`); the signal's page
  explains it and has the rows Stocks / Crypto - Alarm / Info / Off and All assets / Only mine
  (`telegram_bot._alert_status`, `_alert_detail`; the row names answer nothing).
- After a review of these changes: the 5-year break `profit lower third` also needs gross profit / assets below
  the year before (a new, more profitable stock in `assets.ini` alone no longer breaks a reason; without the year
  before the rank alone, as before; `main._broken_reasons`, Guide task, configuration.md); a failed Yahoo load
  keeps the old figures and waits a day (`tried` in `fundamentals_cache.json`); READING THE DATA: rising figures of a
  cyclical can mean a late cycle; alerts.md: the Price row compares different businesses. Not changed: the
  growth the price assumes compares with the close of the fetch day (a fetch during trading hours can be off by
  the rest of that day - rough anyway).
- Command menu: `/alert` replaces the four items `/smart_alert`, `/smart_alert_config`, `/event` and
  `/plan_alert` (user's wish: one item; `/event` is now `/event_alert`, the old name and `/termin` still work);
  its buttons run these commands (`_ALERT_MENU`, `_cmd_alerts`,
  `_cb_alerts`, prefix `alrt|`), which still work typed. /help shows the group, without the target weight in
  `/smart_alert`. The new menu appears after the bot restarts (`set_my_commands` in `_post_init`).
- Test mode removed (user's wish, not needed any more): no `test_mode` in config.ini, the installer and the Pi
  image; the analyses always run at their times, sent alarms and Guide answers are always recorded in the
  journals, `/status`, the start message and the log line no longer name it. An old `test_mode` line is removed
  at the start (`cl.update_config`, logged as "config.ini: test_mode removed ...").
- Framing test of the Guide run (`docs/dev/framing-test.md`, `evals/framing_test.py`, local; 4.97 USD): the same
  figures worded from the good or the bad side changed none of the 96 verdicts (all Wait or Hold, the 3 answers
  never disagreed), so CaSa stays as it is. No case was close to a buy: borderline cases are not tested.
- Fix: Yahoo's revenue row is `Operating Revenue` now (`Total Revenue` missing): the growth figure was "no data" for
  43 of 44 stocks, so the Growth line, the revenue sentence, the Lynch type and the plan condition `growth below 0`
  did not work. Now both rows are read.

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
