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
