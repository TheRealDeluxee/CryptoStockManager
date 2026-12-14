# Status

Update this file when a task ends or the plan changes. Last update: 14/12/2026.

## Released
- Newest tag: `v0.1.21` (14/12/2026). `/update`, `casa-update` and the installers take the newest tag;
  `casa-update origin/main` takes the newest commit (read from the script, not tried). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.
- The user's Pi has no Git copy: it gets a new version only when `main.py`, `func.py`, `classes.py`,
  `telegram_bot.py`, `quality_list.txt` and `requirements.txt` are copied over the share `Z:`, followed by a full
  restart of the process (`sudo systemctl restart casa` or a reboot): `/restart` in Telegram starts the manager
  again in the same process, so the old code stays in memory. Its packages fit the new `requirements.txt`
  (pandas 3.1.2, checked 13/12).
- 0.1.21, not seen in real use yet: the Guide (File) section "# Details" in a real answer (free in the user's app);
  crypto and hourly messages without a pattern sentence; the pattern buttons in Telegram (they need
  `helptrainingpattern = yes`) and the first files in `data/pattern_labels`; `update_config` adding `[patterns]`
  to the Pi's config.ini.
- 0.1.20, not seen in real use yet: the Telegram pause and its "active again" note with the real bot; retries and
  kept messages after a network error, the level `NETWORK`; silent infos; dividends and the split by sector and
  currency below the daily P&L; quality within the sector (330 companies: the first night loads them, until then
  "not compared"); stock splits; the 22:30 stock run; a commodity in Telegram; the Guide's language question, the
  analysts' estimates, the results date and the rule "only what is relevant" in a real answer (the tidied request
  was checked with 9 answers, the relevance rule not: a test of 3 costs about 1 USD); the update button's way back;
  the Windows setup with an old Python. Not built: the service unit hardening of package 6 (needs a Pi test).
- 0.1.19, still not seen: the volume profile and the squares in a real alarm, the empty square in Telegram for
  Windows, the comparison list at night (log line the next morning). The image built on 12/12
  (`image/deploy/casa-raspberry-pi.img.xz`) contains 0.1.19: not flashed, not uploaded to the release `pi-image`.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- Pattern buttons below crypto daily charts too (14/12, the user's choice): "There is a pattern" and "No
  pattern"; CaSa does not search there (`searched` False in the JSON). `classes.process_data` keeps
  `pattern_prices` for every daily chart, `main.single_daily_analysis` passes `full`.
- "Revise: <answer>" instead of "Saved: <answer>" (14/12, the user's wish): a tap takes the answer back
  (`cl.revise_pattern_label`: back to `pending/`, the line out of `labels.csv`) and shows the choices again.
  632 tests. Not seen in Telegram yet.

## Open points / ideas
- Chart patterns (14/12, details in backtesting.md and decisions.md): the rule "the pattern marks the top of the
  trend before it" is not built (in the review it lost more clear charts than allowed, in the four-variant test it
  dropped 3 of 7 wrong test charts where 4 were needed); a double bottom in a sideways range (the second judge's
  chart 42) still passes. A pattern model only after stage 2: about 300-500 answers from the buttons, then a
  registered blind test against CaSa's rules.
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- `docs/trading_result.jpg` still shows the old header with the big number (new screenshot needed).
- CaSa stays English only: a German/English setting was started on 10/12/2026 and taken back at the user's wish.
- Growth bar "–" for nearly all stocks until the next daily stock analysis (Monday 14/12): the cached figures
  from before 11/12 have no revenue growth (Yahoo row 'Operating Revenue', fixed on 11/12) and no 'safety_before',
  so `refresh_quality` loads them again; the bar needs 10 stocks with the figure (`QUALITY_MIN_PEERS`).
- Open from an AI review of a Microsoft message (not changed): CaSa's daily figures are in euro, so the dollar move is part of the trend
  (MSFT: -1.9 % below the 200-day average in USD, +3.8 % above it in EUR; market phase neutral in USD, bullish in EUR).
- Guide answers are still about 650 words against "at most 350" (13/12 test, 9 answers); a higher limit made them
  longer, so shorter answers would need fewer or shorter sections, not a new limit.
- ChatGPT review of 13/12 (the user's file; my assessments in `_archiv/`): packages 1 to 6 are built and released
  in 0.1.20, apart from `NoNewPrivileges`/`PrivateTmp`/`ProtectSystem` in the service unit (only after a test on
  the Pi). Not worth it: JSON instead of the pickle (whoever can write it can write `main.py`).
- Share of the portfolio in the prompt: only when `transactions.csv` is complete.
- Max. risk per position: would need a new setting in `config.ini`.
- Backtest after 60 days with number of cases: needs a new backtest.
- Market comparison over 100 days (vsIndex / vsSector as quantiles, "market-driven" vs. "stock-specific"),
  altcoins vs. Bitcoin: proposed, not built yet.
- Plan expiry `valid-until` (set by the Guide from the setup: pattern duration, next event, at most 3 months)
  and the pattern duration in A: discussed, postponed by the user.
- Momentum sentence: "strong" (slope vs. 100 days) can meet a small real 5-day change (TSM: +0.4 %); since
  12/12 the real change is in brackets next to the trend line.
- More balance-sheet warning signs for the AI (Schilit, Financial Shenanigans: receivables or inventory growing
  much faster than sales, large one-off items, growth bought with acquisitions): proposed 11/12/2026, not chosen.
  Yahoo has Accounts Receivable, Inventory, Total Unusual Items and Purchase Of Business for 4 years (Inventory
  missing for some software firms, Stock Based Compensation for some).
- Guide and alarm journals: hit rate and average win / loss per verdict (Mauboussin, batting average and
  slugging) - not built, the average result is the measure that counts; only worth it with many weeks of results.
- Personal data (holdings, missing transactions) is not noted here: this file is public on GitHub.
- Roadmap: [roadmap.md](../roadmap.md).
