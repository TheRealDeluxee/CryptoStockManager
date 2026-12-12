# Status

Update this file when a task ends or the plan changes. Last update: 12/12/2026.

## Released
- Newest tag: `v0.1.18` (12/12/2026). `/update`, `casa-update` and the installers take the newest tag;
  `casa-update origin/main` takes the newest commit (read from the script, not tried). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- `docs/trading_result.jpg` still shows the old header with the big number (new screenshot needed).
- CaSa stays English only: a German/English setting was started on 10/12/2026 and taken back at the user's wish.
- Exchange rate at the end of the day (an AI review of a Microsoft Guide answer found it; checked on 12/12 with Yahoo's
  hourly bars, 5 pairs over 6 months, and TradingView): Yahoo's daily FX bar of day D holds the rate at midnight London
  at its start (open = close almost), i.e. the close of the day before, so a US close was converted with the rate of the
  evening before (MSFT 10/12: 405.43 € instead of about 410.3 €; 11/12 +0.8 % instead of -0.6 % in euro).
  `func.fx_day_closes`: a day gets the value of the next bar, the weekdays of the last 5 days their last hourly rate;
  used by `_fx_rates` (stock prices, `_eur_rate`), the inverse pair in `benchmark_eur_closes`, EUR/USD in `macro_text`.
  `current_price` (plan alerts, /status) used Yahoo's live FX price (`fast_info`), also the midnight value: now
  `_eur_rate`. After the fix MSFT 10/12 410.29 € (TradingView close 1.07622: 410.33 €), 11/12 407.66 € (Yahoo's last
  Friday hour 1.0791, TradingView 1.07828: 407.97 €). One more Yahoo request per currency and hour.
  With pandas 3 (CaSa's `.venv` on the PC) Yahoo's daily bars have datetime64[s], the hourly bars [us]: the rates
  got [us] and `merge_asof` in `stock_prices_in_eur` failed ("incompatible merge keys", /analyse of every stock in
  another currency, PC log 12/12 18:34). `local_days` now always returns nanoseconds and the merge sets the unit;
  test `test_daily_and_hourly_bars_with_different_units`. All tests pass with pandas 2.3 and 3.1.
- Weekly averages for the AI (`func.weekly_averages_text`): the change over 13 and 4 weeks instead of only "rising" over
  13 weeks (the same review: MSFT's 50-week average +0.3 % in 13 weeks but -0.3 % in 4). Values checked against
  TradingView (50-week 445.58, 200-week 415.79 USD).
- `/status`: Python and the packages in two lines (user's wish 12/12: first one line per package, then one line,
  then "... matches requirement", then "Python version ok" / "Libs version ok", short on the iPhone): `main.version_checks` reads `requirements.txt` next to main.py, the installed version with `importlib.metadata`, the newest release that the line allows (no
  pre-release, `packaging` comes with matplotlib) from `func.pypi_releases` (PyPI's release feed, about 10 KB per
  package instead of up to 4 MB JSON, kept 6 hours; first /status about 3 s longer). Python 3.10 or newer;
  ⚠ "Libs: ..." names what is missing, does not fit or has a newer release ("update pandas"); optional packages
  (comment "optional") may be missing; no answer from PyPI: only requirements.txt counts (a note in the log). The
  tests replace `func.pypi_releases` in the sandbox (no internet).
- Backtest only: chart patterns with the user's exit (user's remark "60 days is not good, I sell when the price
  turns"): `backtests/pattern_exit.py`, up breakouts sold at the Cross-EMA Sell or at a close below the pattern's
  low, against matched random days: no edge (+1.4 % vs. +1.6 % per trade, 507 trades). `func.chart_pattern` returns
  the price that ends the pattern as `stop` (for the test; the sentence already named it).
- Alarm message for beginners (outside review 12/12, user's choice "all four"): `func.analysis_details` starts
  with "In short: …" (trend of figure 1 from `trend_tone`, the price over five values, `relative_5d` against the
  index unless `stale`), the head is "Price score N/10 – rates today's chart against the last 100 days, not the
  company", below the figure list one line "Bars: …" (numbers of R1/S1 and of the quality lines from the groups);
  `chart_pattern` sentences without "may rise/fall to about" (the target stays in the result for
  `backtests/patterns.py`), with "It no longer counts if the price closes below …" and "In CaSa's backtests chart
  patterns gave no reliable advantage."; `plot_and_save` without the target line, the "T" tag and its legend entry.
  The screenshot `docs/telegram_message.png` still shows the old head. Tests: 493 (pandas 2.3 and 3.1).
- Quality figures against a fixed comparison list (user's question 12/12: "is the Growth bar based on my stocks?",
  then "about 100 large stocks of all sectors in the USA and Europe, in a separate file"): `quality_list.txt`
  (99 companies: per Yahoo sector 5 US and 4 European, the largest by market value in euro on 12/12 from about 280
  candidates, `backtests/quality_list.py`; Roche is `RO.SW`, Yahoo does not find `ROG.SW`). `func.read_quality_list`,
  `func.quality` leaves the stock itself out, `func.refresh_quality_list` (night job: due figures only, 2 s pause,
  stop after 5 failures in a row, one log line), `_quality_due` shared with `quality_figures`; `refresh_quality`
  removed (the analysed stock loads its own figures in `quality`). `main.update_quality_list` at
  `config.ini [schedule] quality_list` (default 03:00; `cl.update_config` adds the line). Texts "large companies"
  instead of "your stocks" (sentence, legend, plan break, AI line and template: old hash in `OLD_AI_PROMPT_HASHES`).
  Tests: 498 (pandas 2.3 and 3.1). On the Pi the bars show a position from the first night after the update.
  Test run of the night job on the PC (12/12 20:27): 97 companies in 4.8 minutes, no failure (about 5 Yahoo
  requests each). The user's stocks moved by 9 points on average against the list (decisions.md).
- Read: Edwards & Magee, Technical Analysis of Stock Trends (11th edition, the user's PDF): nothing changed, one
  backtest idea offered (Basing Points stop as exit vs. Cross-EMA Sell; decisions.md).
- Stricter chart patterns (user's wish 12/12): `func.chart_pattern` with `swing_points` (zigzag on closing prices,
  a turning point after a move back of 2 ATR) instead of `zigzag` (5 values each side, day's high/low; removed:
  `backtests/patterns_close.py` of 28/11 needs it from v0.1.18), constants `PATTERN_*`: peaks within 3 %, double
  peaks 20 values apart, height 3 ATR, head > 3 % and 1 ATR beyond the shoulders, prior trend (a close on the other
  side of the neckline within 60 values), neckline change ≤ half the height, breakout ≥ 0.5 ATR within 20 values,
  invalid at a close beyond the extreme, "forming" only within 1 ATR of the neckline. Blind check 12/16 clear, 0
  wrong; forming 7.8 -> 1.1 per stock and year; returns slightly below an average day (backtesting.md). Tests:
  six new ones in `tests/test_review.py` (weak, far, small, late, invalid, head too low).
- Backtest only, nothing changed in CaSa: chart patterns compared with stock-pattern (BennyThadikaran, GPL-3, not
  included; `backtests/pattern_compare.py` loads its `src/utils.py` from a path), 126 stocks and ETFs, 9 years.
  Neither has an edge; the two find mostly different patterns; a blind check by eye of 32 charts: about one in five
  wrong for both (backtesting.md, decisions.md "Chart patterns: CaSa's own recognition stays").
- `/status`: second button "🗑 Clear log file" (user's wish): `logfile|clear` asks (size, cannot be undone, tip:
  📄 Show log file first), `logfile|clearok` runs `func.clear_log` (removes logfile.old.txt, empties logfile.txt, first
  line "Log file cleared ..."), `logfile|clearno` keeps it; handled in `telegram_bot._cb_logfile` (bot process).
- No plan without prices (user's decision 12/12: "no alert is sent, that is illogical"): `AI_API_TASKS['decision']`
  no longer allows a 5-year plan alone in the plan block (no hash: not the template); without a good 3-month setup
  "No plan: ..." and the 5-year view only in its section. The Save button refuses a block without any price
  (`ai_api`); the preview for a 5-year view alone is gone. By hand (`/plan_alert`, planalert.ini) a 5-year view
  alone still works (reminder every 3 months, message when a breaks-if condition holds).
- Message sentences say what the figures measure (AI reviews of a Microsoft and a Porsche message, 12/12; all in
  `func.analysis_details`): momentum = trend line of five values (ROC5 is a regression, MSFT line -5.3 %, price
  -2.0 %) with the real price change in brackets; the 7-day sentence is a level ("The 7-day average price is lower
  than on 81% of the last 100 days"), not "fell over seven days"; "trend is up/down" only when the 200-day average
  goes the same way, otherwise "..., but the average is still falling, so the trend is not clearly up"; RSI: "RSI is
  35, above the usual oversold limit of 30, but lower than on 88% of the last 100 days" instead of "not oversold ...
  low"; market: "in line" (1 point) before "fell while" (as the prompt verdict), plus "Over five days X did 0.9 points
  better than the S&P 500" (vsIndex); volume: "changed within its usual range (trend line +13.8%)" instead of a
  second "normal"; quality: "Relative to its operating profit (EV/EBITDA)" and "lower/higher than at its past
  year-ends (median 24x)" from `own['past']`. Positive-5 / Sharp drop triggers: "5-day trend line" (texts in
  `func.ALERTS` and the `emit` calls).
- Coloured bars (user's wish 12/12): `percentile_bar(percent, label, tone)` with 🟩/🟨/🟥 and ⬜, 5 squares
  (`PERCENTILE_STEPS`), at least one filled. Tone: score figures by their effect on the score (`sign`,
  `volume_tone` as in `tech_analyse2/3`), vsSMA200 by the trend sentence, R1/S1 from 2:1 / below 0.9:1, vsIndex
  more than 1 point, quality rows: a fifth value (top/bottom third, Safety by zone). Not seen on a phone yet: a line
  is about 36 characters with emoji two characters wide.
- Growth bar "–" for nearly all stocks until the next daily stock analysis (Monday 14/12): the cached figures
  from before 11/12 have no revenue growth (Yahoo row 'Operating Revenue', fixed on 11/12) and no 'safety_before',
  so `refresh_quality` loads them again; the bar needs 10 stocks with the figure (`QUALITY_MIN_PEERS`).
- RSI with Wilder's smoothing (Porsche review, user's decision "test and switch"): `func.calculate_rsi` now uses
  `func.wilder_average` (simple mean of the first 14 changes, then weight 1/14, as `ta.rma`): P911.DE 50.0 and MSFT
  in USD 31.8 as TradingView (before 64.2 and 32.8). Backtest first (`backtests/rsi_method.py`, rule written down
  before, results in backtesting.md): Score>8 and Oversold not at least 1 point worse in both halves in any
  universe, so switched; about 15 % fewer of these signals. The score and its rank move a little (Porsche 2/10 ->
  3/10 on 11/12). Split by today's Lynch type (`rsi_method.py lynch`, user's wish): no type with enough weeks clearly
  worse; turnaround Score>8 worse in both halves but only 5 stocks (described only).
- Explained, not changed (same reviews): MACD below its signal line (no tested edge); XLY as sector for a
  European carmaker (European sector ETFs are on the roadmap); the double bottom line above the highest close
  (patterns use daily highs and lows, as TradingView); "7-day trend" in the prompt is `seven_day_slope_pct`
  (regression over 7 values).
- Open from the same review (not changed): CaSa's daily figures are in euro, so the dollar move is part of the trend
  (MSFT: -1.9 % below the 200-day average in USD, +3.8 % above it in EUR; market phase neutral in USD, bullish in EUR).

- Your files in the folder `data` (12/12, the user's wish): `cl.move_to_data_folder` at the start of
  `main.run_program` (config, assets, strategy, events, plans, transactions, journals, AI prompt, log, caches, the
  charts and their .bak copies; never replaces a file in `data`, copies a locked one), then `data` is the working
  folder (also in the bot process). Program files by `func.PROGRAM_DIR`. An unused old copy: start message
  "⚠ Not used: …" and a /status warning; the move once: "📁 Your files … are now in the folder data".
  `install_casa.bat`, `casa-setup`, `motd`, `casa-update`, `casa_config.py`, `.gitignore` (`/data/`), backtests
  and evals adapted. The wizards write to `data` only when the downloaded release knows it. Dry run with the
  real file names of the PC folder: 12 files moved, all program files stayed. 504 tests pass (pandas 2.3 and
  3.1). First real start on the PC (12/12, 21:09): 12 files moved, the start message named it once. A CaSa
  still running from before kept writing `logfile.txt` next to `main.py` (only one CaSa per folder and bot).
  New image built on the PC (12/12, `image/deploy/image_2026-12-12-casa.img.xz`, 711 MB, pi-gen in Docker; the
  build now copies only `config` and `stage-casa`, not the old images in `deploy`): not flashed yet, not on the
  release `pi-image` yet (that file is still the one of 22/11).
- Final check (12/12): the R1/S1 bar is coloured by the ratio as shown (1.96 is shown as 2.0:1 and is green,
  was yellow); no crash without a ratio.
- After the commit (12/12, not committed): empty square `⬜` with the emoji sign U+FE0F (Telegram on Windows drew
  it small next to the coloured squares; not seen on the PC yet); the line below the figures in plain words
  ("Squares: … the more squares the higher (e.g. >40%: higher than on 40 % of the days …)", the user: "what is
  this text?"); volume profile in the chart spread over each day's low-high (`func.volume_profile`, decisions.md);
  crypto charts take the day's high/low from Binance (`func.crypto_day_range`, user's wish; 0.99 similar to hourly
  bars, before 0.85–0.97); the tickers for the Binance pairs in one CoinGecko request for all cryptos when
  assets.ini is loaded, once more after 15 s at "too many requests"; the pair as third field of the crypto line in
  assets.ini (user's wish: `cl.fill_binance_pairs` writes it at the start, backup assets.ini.bak; `set_alarm`
  keeps it). The check with the TradingView connector failed (its daily limit); not seen in a real alarm yet.

## Open points / ideas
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
