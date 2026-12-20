# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md)
(why), [backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet
vs. Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names,
amounts): the repo is public. Last update: 20/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus:
  - clean data: signals only on finished trading days, Yahoo's gaps and filler rows handled, the loaded prices
    checked before any calculation (data-quality review of 20/12, stages 1 and 2 done, 3 and 4 open);
  - a Guide a beginner understands, with risk in plain numbers that CaSa computes (the AI explains, it does not
    estimate amounts);
  - honest backtests (Aronson: count every trial, random test of the best).

## 2. Current state

- **Released: 0.1.24** (20/12/2026, tag `v0.1.24`, the user's "Ja, 0.1.24"); the Pi runs 0.1.23 since 20/12
  13:15 and gets 0.1.24 by `/update` and the button "Update now".
- **Local, not committed (20/12, after 0.1.24; `CHANGELOG.md` [Unreleased]):**
  - stage 2 of the data checks: new module `data_quality.py` (public; stage it by name), called at the end of
    `get_stock` / `get_crypto`; report in `df.attrs['quality']`, `item.quality`; the line "Data note" in alarms
    (`cl.with_note`), `/analyse`, plan alerts, the AI request (after `last_day`) and `/status`
    (`data_notes`); old prices block today's alarms and the Guide request (`dq.Blocked`); volume NaN instead
    of 0, `calc_indicator_fuctions` sets the volume indicators NaN with gaps. Real check: 103 loads of the
    user's assets without a note;
  - `func.span_title(currency=)`: a chart in the prices of a foreign exchange names its currency; no label
    "volume profile estimated" any more;
  - an update sends two messages: `_cb_update` edits the offer, `update_casa` is silent on success,
    `update_report()` goes to the top of `startup_message(update)`.
- **New in 0.1.24:** the chart's volume profile counts the 250 days / 450 hours of the zones and
  shows the rows of the chart's prices (the user's wish; `plot_and_save(profile_df=)`, `CryptoStock.profile_history`,
  Yahoo hourly bars for a year, Binance 260 days; status.md, decisions.md), and the button "1 year chart" below
  `/analyse` (`main.year_chart`, `tests/test_year_chart.py`), the time spans above each chart (`func.span_title`),
  no POC line or label any more (the user's wish). After the user's AI review of a Guide answer: the growth the
  price assumes starts from the free cash flow of the last 12 months when newer (`func.latest_free_cash`), with a
  warning below half the net income; the Guide's 5-year plan asks why a single stock rather than more of the
  world stock market. Real charts and real Yahoo figures checked on the PC only; no real Guide answer yet.
- **New in 0.1.23** (released 20/12/2026 on the user's word; everything in `CHANGELOG.md`):
  - stage 1 of the data-quality review: finished trading days (`func.finished_days`, `live_state`, `live_text`,
    `price_is_intraday`), loss limit and sell-zone `Intraday`, crypto plan stop on the 00:00 UTC close, VROC5 on
    the mean, filler rows dropped. Backtest again (`backtests/data_correction.py compare`): no decision of
    rule 10 changed (backtesting.md);
  - the AI evaluation (the user's go 20/12 after the review
    `_archiv/ki_auswertung/KI_Auswertung_Konzeptpruefung_2026-12-20.md`): risk class 1-7 (EU limits on five-year
    volatility, four-month rule), factor against VWCE.DE, largest fall, OFR stress index for stocks, Fear & Greed
    history, the position in euro, "At a glance" + "Price levels" in `/analyse`, plan/date alerts and the Guide
    (API), prompt part A, short verdict with a review date, File appendix. Fear & Greed backtest
    (`backtests/fear_greed.py`): too few cases, described worse than average days - stays background.
  - after that (the user's wish): the Guide names checks without a relevant result only in a short last section
    "Checked, nothing relevant"; the Fear & Greed prompt line says that 74 % of its daily moves follow
    Bitcoin's own price; the big players are weighed by the evidence (insider purchases count most; decisions.md).
  - the chart (the user's wish after comparing with TradingView): volume profile from hourly bars (Yahoo / Binance,
    cache `data/hourly_bars/`), 40-150 rows, value area (no POC line or label since 20/12), "estimated" without hourly bars; R1/S1 as a band
    across the chart, R2/S2 as dashed lines, a price axis on the right. Checked with real charts on the PC only.
  - the analysis in the trading currency (the user's question): the first registered comparison held it back, a
    second one on 81 new non-euro stocks (`currency_basis.py fresh`) hit no criterion, so it is switched on
    (`func.exchange_prices`; money stays in euro at each day's rate), with the user's idea: the chart in the
    exchange's currency, the euro value in the legend.
- All 725 tests pass in the `.venv` (pandas 3.1; local only). New: `tests/test_ai_risk.py`,
  `tests/test_backtest_fear_greed.py`, `tests/test_data_quality.py`, `tests/test_volume_profile.py`, `tests/test_exchange_prices.py`.
- Nothing of the local work is seen in real use (Telegram, a real Guide answer).

## 3. Files involved

- Code: `func.py` (finished days, filler rows, VROC5; `long_prices`, `risk_figures`, `class_of_volatility`,
  `steady_class`, `investment_risk`, `fear_greed_history` / `_facts`, `financial_stress` / `stress_facts`),
  `main.py` (template + hash, `personal_risk`, `glance_lines`, `ladder_lines`, `with_glance`, `_risk_view`,
  `GLANCE_*_RULE`, `FILE_DETAILS`, `FILE_BLOCK_PLACES`), `classes.py`, `backtests/common.py` (price cache `_v3`).
- Chart: `func.py` `spread_volume`, `profile_rows`, `value_area`, `hourly_bars` (`_yahoo_hourly`,
  `_binance_hourly`), `chart_volume_bars`, `plot_and_save(volume_bars=)`, zone `core_low`/`core_high`/`next` in
  `support_resistance`; callers in `classes.plot_send` and `main.py` (`/analyse` chart); sandbox in
  `tests/conftest.py` (`hourly_bars` -> None).
- Currency: `func.exchange_prices`, `chart_currency`, `calc_state_fuctions(eur=)`; `classes.process_data` and
  `main._daily_analysis` (euro frame for the position), `cl.daily_prices` (`PriceEUR`), `main.closes_text` and the
  AI's day change.
- New: `backtests/data_correction.py`, `backtests/fear_greed.py`, `backtests/currency_basis.py`, lines in
  `backtests/trials.csv`. Private results: `backtests/results/volume_profile/` (proposal, measurements, pictures).
- Docs: readme, CHANGELOG, `docs/alerts.md`, `commands.md`, `configuration.md`, `features.md`, `roadmap.md`,
  `docs/dev/architecture.md`, `backtesting.md`, `decisions.md`, `status.md`, `backtests/README.md`.
- Private: the tests above, `backtests/results/` (compare output, `fear_greed_result.txt`, the index history),
  `_archiv/ki_auswertung/` and `_archiv/data_quality/` (the two reviews).

## 4. What changed

- 0.1.23 (20/12/2026): see point 2.
- 0.1.22 (14/12/2026): pattern buttons below crypto daily charts, "Revise: <answer>".

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **CRLF files** (`main.py`, `telegram_bot.py`, `CHANGELOG.md`, `readme.md`, `status.md`, `tests/conftest.py`):
  patch with `newline=''`, check the endings with `file`.
- **Running CaSa on the PC while the Pi runs** gives Telegram "Conflict"; use `/pause` on the Pi first.
- **The Pi takes releases, not pushes:** since 20/12 it runs the image (Git copy); the update button and
  `casa-update` take the newest tag, never `main`. Before 20/12 it had no `.git` (copying over `Z:`).
- **Private details in the dev docs:** check the added lines for holdings before every commit
  (`scratchpad/check_holdings.py`); VWCE.DE is the world-market yardstick, never "your" ETF.
- **New `_ai_question` argument `extras`:** test lambdas with two arguments broke (TypeError); mocks need
  `extras=None`.
- **OFR stress words from the value's sign:** the median is about -1.3, so "below average" at the median was
  wrong; the words come from the percentile.
- **New function names:** `func.market_prices` already exists (the index for a stock); grep a name before using
  it, a second `def` silently replaces the first.
- **Ideas without an edge** (chart pattern breakouts, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop, Crypto Fear & Greed below 20
  or its recovery, a steep or slow rise with or without volume (slope ranks, 20/12), a base at support and
  then a close above resistance (20/12)): do not offer them as signals.

## 6. Next step

Done 20/12 after the release of 0.1.24 (the user's list): stage 2 of the data checks, two update messages,
the currency above a foreign chart (all local, not committed), `backtests/base_breakout.py` again (no edge,
recorded).

Waiting for the user - ask, do not assume:

0. Commit of the local work only on the user's word (`data_quality.py` is new: stage it by name); a release
   only on "Yes, 0.1.25". The two update messages show only from the update after the one that brings them.
4. 0.1.24 is released (tag pushed 20/12/2026); the Pi runs it since 14:11 (logfile). Not seen in real use: the 1-year
   chart, the 250-day profile, the 12-month growth base and the world-market question in a real Guide answer.
5. Phase strip below the chart (beta): round 4 of 20/12 (`phase_strip.py`, T 6, S 20) fits the user's five
   examples and 81 % of the blind eye check, but fails the right-edge limit (2.75 newest changes in 60 days,
   limit 2) only through its grey "unclear" step: not built (status.md, backtesting.md). The user's design:
   one band above the price, no gaps, light fills with a line at the bottom, arrows, the grey newest part named "Unknown" (prototype `phase_proto5.py`
   in the scratchpad, pictures in results/phase_strip/proto5). Bull/bear rules and other projects read: nothing to
   add (status.md). Built into CaSa the same day (not committed): the chart line short and below the chart ("100 day
   chart in USD, 250 day zones and volume profile"), every axis label in the font of R1/S1. The user decides: build it as it is (beta) or leave it. The beta mark for the chart patterns (chart tag and the "Pattern:"
   line) is still open.
   External review of 20/12 (a Claude Doc of the user): the user goes through its proposals one by one. Done:
   H1, the release hurdle (spread under "no edge", `backtests/power_check.py`, `tests/test_backtest_power.py`,
   backtesting.md, decisions.md) and H2, the baseline outside the signal windows (`common.outside_windows`,
   market figure for information; the eight alarms judged again with `backtests/rejudge_alarms.py`: none
   released, all t below 3). The user said no (20/12) to tests in the repo with GitHub Actions and to a waiting
   time before the Pi takes a new version and to a lock file. Done (M8): sent alarms and today's reminders
   in `data/sent_alarms.json` (`cl.save_sent` / `cl.read_sent`), the journal skips a repeat of the same day.
   Splits in plans and the journal: the user said no. Done (M1): the stock's dividends count against a market
   with dividends (`func.with_dividends`, `func.total_return`, both journals). M3 (a cleaned score in a backtest): the user said no.
   Done (M4): comparisons of two methods by the difference with a 95 % range over weeks
   (`common.compare_methods`); the currency comparisons rechecked: no alarm worse in the trading currency.
   Done (M5): the result rows of the ranking test and the earnings drift of 01/12 written down from the saved files
   (both no edge). N2 (stale texts) corrected (comment of Score>8, roadmap, file sizes in CLAUDE.md); N1 (unused
   code): the user said no (20/12). The review is done.
6. A blind comparison of old and new Guide answers (a few real answers, about 1 USD) - only on the user's go.
7. On the Pi: check an alarm chart with hourly bars, a chart of a non-euro stock and "At a glance"
   in Telegram (crypto daily analysis from 20/12 17:45, the first stock run Monday 21/12 09:30).
8. Still open from before: the risk/return picture of the portfolio (roadmap), new screenshots for the docs,
   `/portfolio` alternatives, the next release only on "Yes, 0.1.x".
