# Status

Update this file when a task ends or the plan changes. Last update: 12/12/2026.

## Released
- Newest tag: `v0.1.19` (12/12/2026). `/update`, `casa-update` and the installers take the newest tag;
  `casa-update origin/main` takes the newest commit (read from the script, not tried). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.
- 0.1.19, not seen in real use yet: the move into `data` on the Pi (the network share then shows the files under
  `data`), the Binance pairs written into `assets.ini` at the start, the volume profile and the squares line in a
  real alarm, the empty square in Telegram for Windows, the comparison list at night (log line the next morning).
  The PC moved its files on 12/12. The image built on 12/12 (`image/deploy/casa-raspberry-pi.img.xz`) installs
  0.1.19 now: not flashed, not uploaded to the release `pi-image` yet.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- Guide request tidied up (13/12, the user's go; not committed): each rule once (part C of the template vs. the
  Guide task), big players only when notable, the research line asks for the results date confirmed by the
  company; new line `Next quarterly results` in A (`func.results_date_text`: Yahoo's date, the days, inside or
  after the 3 months) and one clause in the decision. The word limit stays 350 (500 made the answers longer).
  Checked with 9 real Sonnet answers (two stocks, Bitcoin; about 3.50 USD). 602 tests.
  Then: the answer holds only what is relevant or serious for the asset (sections are candidates, a core is always
  in it), "answer each warning of Plan check" is back - not seen in a real answer yet.
- Telegram line below the Guide answer: tokens, no cost (13/12, the user's wish; the log keeps the cost).
- User docs without earlier versions, old command names or conversions (13/12, the user's wish).
- License GPLv3 instead of MIT (13/12, the user's choice): `LICENSE` from gnu.org, readme, CHANGELOG.
- Analysts' estimates for the Guide (13/12, after the two Mauboussin papers the user brought; not committed):
  `func.estimate_trend` (this and next fiscal year, change in 90 days, Yahoo), new line `{estimates}` in
  `AI_PROMPT_TEMPLATE` (hash of the 0.1.19 template added), one merged sentence in `AI_API_TASKS['decision']`, the
  research line asks for later years instead of the P/E. 600 tests; checked with Yahoo data (Rheinmetall, Nvidia,
  ASML, Xetra-Gold "not applicable"). Not seen in a real Guide answer.
- Packages 5 and 6 of the ChatGPT review and gold (13/12, the user's go; not committed): Yahoo gives up after three
  empty answers (15 s, 60 s); update button: only `v<n>.<n>.<n>`, back to the old commit when checkout or pip fails;
  Guide (API): no second paid request from a double tap, notes for "cut off", failed searches and the cited sites;
  keys masked in log and console (`mask_secrets`); one chat check before all handlers (`_only_own_chat`); upper
  bounds in `requirements.txt`. New section `[commodities]` (added to the user's `assets.ini`
  on the PC and on the Pi share, backups in `backup/`). 596 tests; 11 of the 12 new ones fail on the old code (the 12th checks the setup examples). Real
  check: Xetra-Gold analysed with Yahoo data in a scratch folder (MSCI World, no quality line, "commodity" in the
  Guide request). Not seen in Telegram; the service unit hardening of package 6 is not built (needs a Pi test).
- pandas 3 only, Python 3.11 or newer (13/12, the user's wish; not committed): `requirements.txt` `pandas>=3.0`,
  `numpy>=2.0`; `install_casa.bat` looks for Python 3.11 and makes an older `.venv` again (`install_packages`);
  `/status` warns below 3.11; the update button stops before `git checkout` on an older Python; `day_of_week`
  instead of `dayofweek`. pytest is now in the PC `.venv`: the tests run there (584, pandas 3.1.2); the new
  installer tests fail on the old `install_casa.bat`. The Windows setup with an old Python is not tried for real.
- Package 4 of the ChatGPT review (13/12, the user's go): `func.financial_kind` (Visa, Mastercard, PayPal, S&P Global
  get all four figures; exchanges with a clearing house "exchange"; banks, insurers and asset managers "bank" also in
  Price), the comparison with all companies when fewer than 10 of the sector have a figure, EV/EBITDA at today's
  price (`_at_today_price`), the same year-end (`_same_year`) and two following years for growth. Real check on a
  copy of the cache (13/12): Visa Profit 39 % (85 %), Safety 3.1 safe, Price 25x, Growth +13 %; Deutsche Börse
  "exchange", Price 18x; Allianz and JPMorgan "bank". The financial entries of the cache (old `financial: true`)
  are loaded again once (the list's at night). 579 tests (pandas 2.3 and 3.1); 9 of them fail on the old code.
- The reply to a pause is one sentence, "Telegram paused for 1 min, until 21:32.", and at its end CaSa sends
  "Telegram active again: the pause is over, CaSa on <host> reads commands again. N held messages follow." without
  a sound, before the held messages; not when CaSa stops during the pause (13/12, the user's wishes; not
  committed). commands.md still says to stop CaSa on the PC before the pause ends.
- Telegram menu **Settings** (`/settings`: Status, Update, Restart, Pause) and the Telegram pause `/pause` (13/12,
  the user's wish: test CaSa on the PC while the Pi runs). 571 tests (pandas 2.3 and 3.1). Not tried with the real
  Telegram yet: stopping and starting polling follows the code of python-telegram-bot 22 (`Updater.stop` marks the
  fetched updates read); first real test on the Pi after the next push.
- Package 3 of the ChatGPT review (13/12, the user's go): F04 the daily P&L recomputes each position with the
  quantity of now (`cl.position_pnl` in `send_pnl`), F05 units bought today start the day at their cost
  (`func.position_balances`), F10 trades before a stock split count in today's shares (`cl.split_adjusted`,
  `func.stock_splits` from Yahoo once a day, an empty answer checks the connection). Yahoo has the splits of the
  German listings too (NVD.DE 4:1 2021 and 10:1 2024, 1YD.DE 10:1 2024; checked 13/12). The user's file: no split
  after any trade. 564 tests (pandas 2.3 and 3.1); the partial-sale test fails on the old `main.py` (1200 € instead
  of 720 €).
- Guide language (13/12, the user's wish): before every Guide (File) and Guide (API) the bot asks English, Deutsch
  or Français (`_language_question`, buttons `ail|...`); the command carries `language`, `main.guide_request` adds
  `GUIDE_LANGUAGE_NOTE` at the end for German or French. The template and `ai_prompt.txt` are unchanged (no hash).
  The decision word stays English for the Guide journal, the code blocks keep their key words. Not seen in a real
  answer yet (a paid API answer was not run).
- Package 2 of the ChatGPT review (13/12, the user's go) with the user's wish of a separate group for network
  problems: Telegram tries again after 5, 15 and 45 s (`TELEGRAM_NETWORK_PAUSES`), then keeps the message in memory
  (`_keep`, charts renamed `kept_<n>_...png`) and tries every 2 minutes for 24 hours, newer messages behind it,
  a line "Sent late: written at ..." below it; dropped with ERROR after 24 h, beyond 100 messages or when CaSa
  stops. The log says "Telegram chart sent: ..." after sending (before: at queueing). New level `NETWORK`
  (`func.is_network_error`, `func.level_of`): Telegram, Yahoo (an empty answer checks the connection to Yahoo,
  then 30 s instead of up to 15 min), CoinGecko (no connection, HTTP 502/503/504), Claude "no connection",
  library errors, an analysis that failed only for lack of a connection (`func.no_data` -> `NoConnection`), the
  run line when all its failures were such. `/status`: "Network problems from ...". 556 tests (pandas 2.3 and
  3.1), all with artificial failures; not seen on the Pi yet.
- `docs/comparison.md` (13/12, the user's wish): CaSa next to six open-source projects and five commercial apps,
  graded like a consumer test (weights, grading key, "how we tested", what only CaSa combines and where others
  are better); linked from the readme (Contents and Learn More). Facts from the plan pages and READMEs read on
  13/12; claims that could not be checked were left out (Morningstar, Aktienfinder, TipRanks, getquin, CoinStats
  not graded). It says that CaSa's author graded it.
- Package 1 of the ChatGPT review (13/12, the user's go): the 22:30 run analyses stocks again
  (`_is_stock_trading_hours`: weekdays from 08:00 until midnight); `_plan_closes` gives only finished closes
  (stocks: analysis of today or loaded again once a day), the stop and turn marks keep the last finished day, a
  failed load is tried again next hour and the zone check still runs. 7 new tests in `tests/test_plans.py`
  (they fail on the old code). Real plans read-only: the stock plan's last finished day Fri 11/12, stop never
  below. Not seen on the Pi yet.
- Quality figures within the sector and the own past on the same profit basis (13/12, decisions.md):
  `quality_list.txt` 330 companies (30 per sector, `backtests/quality_list.py` with Yahoo's screener),
  `func.quality` ranks within the sector (`group` in the result, also in the 5-year break text),
  `func.statement_valuation` -> `past_now` in the cache (old entries are loaded again once), "not compared"
  without a rank. Real check on the PC: the night job loaded all 330 in 16 minutes without a failure; Netflix
  now "cheaper than at its past year-ends (9x against 12x)", Siemens "about as expensive". Not
  seen in Telegram yet.
- Dividends and the split by sector and currency (13/12, the user's wish after the comparison with commercial
  apps, decisions.md): `func.get_stock` keeps the column `Dividend` (EUR per share), `get_API_data` takes
  `func.dividends_per_share` before the cut, `func.lot_dividends` in `calc_state_fuctions`, `cl.dividend_payments`
  in `weekly_pnl` / `trading_statement`, `func.portfolio_split` below the daily P&L; summary column
  `Dividends [€]` (an old `daily_results.pkl` is not loaded once). Real check: two US stocks with 4 and 3
  dividends since the buy, the sums match the payments. Not seen in Telegram yet.
- Telegram retries and silent infos (13/12, after reading freqtrade and other projects at the user's request,
  decisions.md): `telegram_bot._with_retry` around every send (RetryAfter: Telegram's wait, up to 3 times;
  NetworkError/TimedOut: one more try after 5 s; BadRequest: none); `_send_photo` opens the file for each try;
  an info goes out with `disable_notification` (`pushover_image(..., silent=True)` from `plot_send`).
  Not seen in Telegram yet.
- Quality sentence in the bar's words (13/12, the user: "the sentences sound positive although the bars are red",
  Itochu): `func.quality` says cheaper / more expensive (also against its past year-ends) and better / worse growth
  than most large companies, "but" between a green and a red part (not twice in one sentence).
- 300 days for crypto and stocks (13/12, the user's question on Itochu's vsSMA200 bar): figure 1 compared only
  50 days because the 200-day average needs 200 of the 250 loaded ones. `func.indicators_long` (decisions.md).
- `/status` tests Binance (13/12, the user's wish): `func.binance_check` asks Binance's whole price list once
  (about 160 KB, 0.6 s; a request for several pairs fails as a whole when one is wrong) and checks every pair of
  `assets.ini`; the line shows the pair of the first crypto with its price. ➖ without pairs.
- No line below the figure list that explains the squares (12/12, the user: "can be deleted", after seeing the old
  "Bars:" wording from a CaSa 0.1.18 still running on the PC): `func.analysis_details` no longer adds it; the
  sentences name the figure numbers.
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- `docs/trading_result.jpg` still shows the old header with the big number (new screenshot needed).
- CaSa stays English only: a German/English setting was started on 10/12/2026 and taken back at the user's wish.
- Growth bar "–" for nearly all stocks until the next daily stock analysis (Monday 14/12): the cached figures
  from before 11/12 have no revenue growth (Yahoo row 'Operating Revenue', fixed on 11/12) and no 'safety_before',
  so `refresh_quality` loads them again; the bar needs 10 stocks with the figure (`QUALITY_MIN_PEERS`).
- Open from an AI review of a Microsoft message (not changed): CaSa's daily figures are in euro, so the dollar move is part of the trend
  (MSFT: -1.9 % below the 200-day average in USD, +3.8 % above it in EUR; market phase neutral in USD, bullish in EUR).

## Open points / ideas
- Guide answers are still about 650 words against "at most 350" (13/12 test, 9 answers); a higher limit made them
  longer, so shorter answers would need fewer or shorter sections, not a new limit.
- From the ChatGPT review of 13/12 (the user's file; my assessment in `_archiv/`; package 1, the 22:30 run and
  the stop/turn check, is built, the rest waits for the user): Telegram drops a message
  after the retries; daily P&L after a partial sale or a buy on the same day; no stock splits; long Yahoo waits
  (18 min per symbol without data); /update has no way back when pip fails; Visa and exchanges count as banks.
  The Pi lost a Telegram message on 12/12 22:58 (NetworkError, before the retries of 13/12). ChatGPT's answer to
  my assessment: keep a failed message and its chart for later, splits also for sales before the split and twice in a row, /update after a
  failed pip only partly back. Packages 2 and 3 are built (see above). ChatGPT's second message (security, 13/12; my assessment in `_archiv/`, not built):
  worth a small package 6 - one masking of keys in `log_print` and the console (only library errors are masked
  now; no key found in the logs), one chat check before all Telegram handlers (38 of 39 check it, `/help` not;
  the configured chat is private), the version format before `git checkout` and no `pip --upgrade` with open
  ranges, `NoNewPrivileges`/`PrivateTmp`/`ProtectSystem` in the service unit (only after a test on the Pi), a
  guard against a double tap on a paid AI button, "cut off" visible in an AI answer. Not worth it: JSON instead
  of the pickle (whoever can write it can write `main.py`, the Pi share holds both). Packages 5 and 6 are built
  (13/12, see above), apart from the service unit lines.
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
