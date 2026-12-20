# Status

Update this file when a task ends or the plan changes. Last update: 20/12/2026.

## Released
- Newest tag: `v0.1.24` (20/12/2026). `/update`, `casa-update` and the installers take the newest tag;
  `casa-update origin/main` takes the newest commit (read from the script, not tried). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.
- The user's Pi runs the CaSa image since 20/12/2026 (a Git copy, Python 3.13, service `casa`; set up with 0.1.22;
  checked over `Z:`: `.git` there, every program file equal to the tag). So it updates itself: the daily check
  (`update_check`, 19:30) or `/update` sends "New CaSa version" with the button "Update now" (`git checkout` of
  the newest tag, pip, restart by the service, then "Update complete"); `casa-update` on the Pi does the same.
  Copying over `Z:` is no longer needed. The check stays daily (the user's choice 20/12, not hourly): after a
  release the user sends `/update`.
- 0.1.23 (20/12/2026) runs on the Pi since 20/12 13:15: the first update by the button worked ("Update complete",
  `ai_prompt.txt` replaced by the new template, the first `data/hourly_bars` file with a stock chart). Not seen in
  real use yet:
  - Stage 1 of the data-quality review (20/12): signals only on finished trading days (`func.finished_days`,
    `live_state`, `live_text`, `price_is_intraday`), loss limit and sell-zone `Intraday` with the current price,
    the crypto plan stop on the 00:00 UTC close, VROC5 on the mean, Yahoo's filler rows dropped; tests
    `tests/test_data_quality.py`. Backtest again (`backtests/data_correction.py`): no decision of rule 10
    changed. Not seen in real use.
  - AI evaluation (20/12, the user's go after the review of their concept, `_archiv/ki_auswertung/`): risk class
    1-7 with the four-month rule, the factor against VWCE.DE, the largest fall of five years, the OFR stress
    index for stocks, the Fear & Greed history, the position in euro, "At a glance" and "Price levels" in
    `/analyse`, plan and date alerts and the Guide (API); prompt part A (old template hash added), the short
    verdict with a review date, the File appendix; tests `tests/test_ai_risk.py`. Fear & Greed backtest
    (`backtests/fear_greed.py`): stays background. Not seen in real use: the blocks in Telegram, a real Guide
    answer with the new rules (a blind old/new comparison costs API money - only on the user's word), the new
    downloads (Yahoo 10 years per asset once a day, VWCE.DE, the OFR CSV, the whole Fear & Greed history).
  - Not built from that review: the risk/return picture of the whole portfolio (roadmap); a picture of the price
    levels (text lines instead, decisions.md).
  - Guide: a check without a relevant result (e.g. big investors) is only named in a short last section "Checked,
    nothing relevant" (the user's wish 20/12); Bitcoin's Fear & Greed prompt line says what CaSa measured (74 %
    of its daily moves follow Bitcoin's own price); big players weighed by the evidence (insider purchases count
    most, index funds, 13F changes and ARK's daily trades hardly). Not seen in a real answer.
  - Chart (the user's wish 20/12 after comparing with TradingView; measurements and pictures local in
    `backtests/results/volume_profile/`): the volume profile from hourly bars (`hourly_bars`: Yahoo 1h for
    stocks, Binance 1h for crypto, cache `data/hourly_bars/`; `chart_volume_bars`), each day scaled to its full
    volume, 40-150 rows (`profile_rows`), value area and POC line (`value_area`), "estimated from daily ranges"
    without hourly bars; R1/S1 as a band across the chart (the zone's core: `core_low`/`core_high`), R2/S2 as dashed
    lines (`next` in the zone dicts), prices on the right axis. Tests `tests/test_volume_profile.py`.
    Checked with real charts on the PC (Oracle, SAP, Bitcoin daily and hourly, Microsoft hourly); not seen in
    Telegram, not on the Pi (the first chart of each asset loads its hourly bars, about 0.3 s).
  - Analysis in the trading currency (the user's question 20/12): the first registered comparison held it back
    (one rule-10 decision from edge to no edge), a second one on 81 new non-euro stocks (the user's wish) hit no
    criterion, so stocks quoted outside the euro are now analysed on the prices of their exchange
    (`func.exchange_prices`), the chart in that currency with the euro in the legend; money (position, P&L, plans,
    risk class) stays in euro at each day's rate. Tests `tests/test_exchange_prices.py`. Checked with real charts on
    the PC; not seen in Telegram, not in a real Guide answer.
- 0.1.22, not seen in real use yet: "There is a pattern" / "No pattern" below a crypto daily chart (`searched`
  False in the JSON) and "Revise: <answer>" in Telegram. Answers given with 0.1.21 keep their old button "Saved:
  ..." (no action).
- 0.1.21 (runs on the Pi since 14/12 22:38, logfile), not seen in real use yet: the Guide (File) section "# Details" in a real answer (free in the user's app);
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

- 0.1.24 (20/12/2026, the user's "Ja, 0.1.24"): not on the Pi yet (the user sends `/update`), not seen in
  real use:
  - Volume profile over the long history of the zones (250 days / 450 hours, the user's wish 20/12): rows of the
    same height beyond the shown price range, only the shown rows drawn, the value area of the whole profile; no
    POC line or label any more (the user's wish 20/12: the longest row shows it); Yahoo hourly bars for a year (then a month to add), Binance 260 days (a
    shorter cache is loaded again); `spread_volume` in parts of 1000 bars. `plot_and_save(profile_df=)`,
    `CryptoStock.profile_history`. Checked with real charts on the PC (Oracle, SAP, Bitcoin, a US stock hourly
    and others); not seen in Telegram.
  - Button "1 year chart" below `/analyse` (the user's choice after the question on best practice: a long
    profile is read with the long price line): `main.year_chart` draws the 250 days of the zones with the
    profile of the whole time; the tap answers with a note on the button, no extra message. Tests
    `tests/test_year_chart.py`; real charts on the PC; not seen in Telegram.
  - Growth the price assumes from the free cash flow of the last 12 months when newer (`func.latest_free_cash`,
    `ttm_cashflow`; cache keys `fcf_end`, `fcf_kind`, `fcf_net`, old entries say "the last year" until their
    weekly reload), with a warning below half the net income; the Guide's 5-year plan asks "why this stock
    rather than more of the world stock market" (the user's AI review of a Guide answer). Not seen in a real
    Guide answer.
  - Backtest `backtests/slope_volume.py` (the user's idea, slopes and volume): no edge, nothing built
    (backtesting.md, decisions.md).
  - Above each chart its time spans (`func.span_title`, the user's wish): "Chart: 100 days · zones and volume
    profile: 250 days", hours for hourly charts, one span for the 1-year chart.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- Nothing yet.

## Open points / ideas
- `backtests/base_breakout.py` (base at support, then a close above resistance - the entry rule of many
  strategies; registered 01/12/2026, 12 trials in the ledger) ran on 01/12/2026 (result files local), but its
  result was never written into backtesting.md. To do: run it again with today's code and record it (no new
  trial).
- Data-quality review (20/12, report and reproduction scripts local in `_archiv/data_quality/`): stage 1 done
  (local, above). Stage 2 waits for the user's go: medium - duplicate/unsorted/future/stale stock rows, no
  OHLC check (one missing high switches every wick off), missing volume -> 0, backtests without these checks;
  low - FX `merge_asof(nearest)` (no measurable effect), crypto details, silent 0.0 values. Proposed:
  `data_quality.py` (OK/WARNING/ERROR by scope: price, volume, wicks, today, fx) in `get_stock`/`get_crypto`.
- Raspberry Pi Imager 2.x (20/12, the user's test of the image): customisation (user, password, Wi-Fi, SSH) is
  only offered for images that declare support (`init_format` in a repository JSON), not for "Use custom" -
  the step is greyed out, and the image (pi-gen, no password for casa-user) cannot be used headless without it.
  `docs/installation.md` and readme now name Imager 1.8.5 (with the user's screenshot of the settings, Wi-Fi
  name and passwords hidden: `docs/imager_settings.png`). Open (only if 1.8.5 stops working): a repository
  JSON so that Imager 2 offers the settings for the CaSa image.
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
