# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md)
(why), [backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet
vs. Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names,
amounts): the repo is public. Last update: 20/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus:
  - clean data: signals only on finished trading days, Yahoo's gaps and filler rows handled (data-quality review
    of 20/12, stage 1 done, stage 2 open);
  - a Guide a beginner understands, with risk in plain numbers that CaSa computes (the AI explains, it does not
    estimate amounts);
  - honest backtests (Aronson: count every trial, random test of the best).

## 2. Current state

- **Released: 0.1.24** (20/12/2026, tag `v0.1.24`, the user's "Ja, 0.1.24"); the Pi runs 0.1.23 since 20/12
  13:15 and gets 0.1.24 by `/update` and the button "Update now".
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
- All 702 tests pass in the `.venv` (pandas 3.1; local only). New: `tests/test_ai_risk.py`,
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
  or its recovery, a steep or slow rise with or without volume (slope ranks, 20/12)): do not offer them as
  signals.

## 6. Next step

In work (the user's list of 20/12/2026, after the release of 0.1.24):

1. Stage 2 of the data-quality review (`_archiv/data_quality/`, DQ-04 to DQ-07: sort, duplicates, future and
   stale rows, OHLC repair, missing volume) - the user's go of 20/12.
2. Fewer messages at an update (the user's wish of 20/12: six messages today).
3. `backtests/base_breakout.py` again (the entry rule, registered 01/12; its first result was never recorded):
   the run of 20/12 stopped at an empty 52-week window (fixed), running again; record the result.

Waiting for the user - ask, do not assume:

4. 0.1.24 is released (tag pushed 20/12/2026); the Pi gets it by `/update`. Not seen in real use: the 1-year
   chart, the 250-day profile, the 12-month growth base and the world-market question in a real Guide answer.
5. A blind comparison of old and new Guide answers (a few real answers, about 1 USD) - only on the user's go.
6. On the Pi: check an alarm chart with hourly bars, a chart of a non-euro stock and "At a glance"
   in Telegram (crypto daily analysis from 20/12 17:45, the first stock run Monday 21/12 09:30).
5. Still open from before: the risk/return picture of the portfolio (roadmap), new screenshots for the docs,
   `/portfolio` alternatives, the next release only on "Yes, 0.1.x".
