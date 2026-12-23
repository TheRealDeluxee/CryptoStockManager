# Backtests

Scripts that test an idea before it becomes a CaSa signal. They are not part of the program and never run
in CaSa. Method, success rule and all results so far: [docs/dev/backtesting.md](../docs/dev/backtesting.md).

| Script | Tests |
|---|---|
| `common.py` | information in every table since 20/12/2026: `t overlap` (`overlap_t`, the t value with the overlap of the weekly windows) and `needed for DSR 0.95` (`needed_excess`); shared parts: universes (`assets`, `neutral`, `crypto`), prices with cache, baseline, independent cases, two halves, costs, success rule; for the pattern tests (09/12/2026): the retest pattern with stored level and ATR (`retest_entries`), the stop types `close_alert` and `stop_market` and the discard of entries at or below the stop (`simulate_trade`), the matched random control (`control_stop`, `matched_control`, `matched_table`), the data report with split check (`data_report`, `KNOWN_SPLITS`), the release lock (`release`, `data_ok`), the depot with 1 % risk per buy (`portfolio`), the depot hurdle (`depot_hurdle`), split-adjusted SEC share counts (`split_adjusted_shares`, `split_jumps`) |
| `patterns.py` | breakouts of chart patterns (double/triple top/bottom, head and shoulders) |
| `patterns_close.py` | patterns from closing prices instead of the day's high/low (needs `func.zigzag` of v0.1.18; since 12/12/2026 CaSa's patterns use closing prices anyway) |
| `sma200_pullback.py` | pull-back to the rising 200-day / 200-week average |
| `cross_ema_filter.py` | sideways filters for Cross-EMA |
| `momentum.py` | momentum ranking 12-1 and 6-1 months |
| `cyclical_alarms.py` | the alarms for cyclical and other stocks; rough Lynch types from Yahoo |
| `rank_52w_momentum.py` | planned: ranking by nearness to the 52-week high, momentum 12-1, both |
| `base_breakout.py` | base at the support, then a close above the resistance; as trades A/B/C/D (run 20/12/2026: no edge) |
| `earnings_drift.py` | planned: drift after a positive or negative earnings surprise |
| `risk_warnings.py` | the three warnings as information about risk (20/12/2026): the lowest point of the 60 days after the signal against the usual one of the same asset; no risk information |
| `slope_volume.py` | price slope and volume (20/12/2026): a steep rise with falling or rising volume, a slow rise with rising volume, on CaSa's own ranks of ROC5 and VROC5 |
| `trend_turns.py` | not a signal: real and failed trend turns after a downtrend (23/12/2026), seven marks known on the day the price is 10 % above the low, among them a steady rise with volume; 8 trials, no mark tells them apart |
| `chart_activity.py` | not a signal: how often each value of the older Chart Activity (-15 to +15, beta 0.1.42b2) comes for stocks, ETFs and crypto, old scale against new; counts and a picture, no return |
| `situation.py` | Chart Activity from 0 to 15 and the situation (23/12/2026): how often both come, on real and on coin-flip prices, the result after the six situations, the two alarms before and after the change; 8 trials |
| `old_score.py` | not a test: the score of -15 to +15 the program used until 0.1.42b2, for the tests made with it |
| `before_a_rise.py` | not a signal: which ranges of 32 figures, which combinations and which models stand before a rise (23/12/2026); searched to 2021, checked once from 2022; 18 trials, none holds |
| `rsi_cross.py` | RSI14 above 60 / below 40 with the EMA20, a public TradingView indicator (23/12/2026); 2 trials, no edge |
| `phase_strip.py` | not a signal: the phase strip of the chart (rising / sideways / falling, the user's idea 20/12/2026), how stable it is from day to day (four rounds of variants), blind eye checks of 30 charts and charts with the strip for the user |
| `quality_data.py`, `quality_filter.py`, `quality_retest.py` | planned: quality figures as known at the time (SEC data, US companies), the filter alone, then with the retest pattern, stop and depot |
| `power_check.py` | not a signal: synthetic events with and without a built-in edge; the release rule (`common.judge`) must find the edge and nothing else (external review 20/12/2026, finding H1); used by `tests/test_backtest_power.py`, run directly it prints the share released over 12 seeds |
| `method_compare.py` | not a signal: the two currency comparisons of 20/12/2026 again with the rule for comparing two methods (difference per alarm with a 95 % range over weeks, `common.compare_methods`) |
| `rejudge_alarms.py` | not a signal: the eight alarms judged again on the saved events of `data_correction.py` after the repairs of the external review (release hurdle, baseline outside the signal windows, market figure) |
| `dip_vs_trend.py` | buying after a clear fall vs. at the trend turn (Cross-EMA Buy), both with a stop; exits Cross-EMA Sell or 60 days; 16 trials; runs the function tests and the data check first |
| `rsi_method.py` | the RSI with Wilder's smoothing vs. simple 14-day means for Score>8 and Oversold (check before the switch on 12/12/2026); 4 trials |
| `pattern_compare.py` | CaSa's chart patterns vs. [stock-pattern](https://github.com/BennyThadikaran/stock-pattern) (double bottom/top, head and shoulders), detected and at the breakout; 4 trials. stock-pattern (GPL-3) is not included: download it and pass the path of its `src/utils.py`; `strict_run`, `strict`, `strict_blind`: the stricter CaSa patterns of 12/12/2026 against the old ones; 2 more trials |
| `pattern_exit.py` | CaSa's clear breakouts of the up patterns with the user's exit: sold at the turn (Cross-EMA Sell) or at a close below the pattern's low, against matched random days with the same stop distance and exit; 1 trial |
| `data_correction.py` | not a new signal: all alarms with the code of v0.1.22 and with the corrected data (VROC5 on the mean of the volumes, Yahoo's filler rows dropped) on the same prices; `compare` prints the differences per alarm and universe; no trial |
| `volume_correction.py` | not a new signal: all alarms with the score of v0.1.33 and with the corrected score (heavy volume next to a neutral price signal no longer counts as a rise) on the same prices; `compare` prints the differences per alarm and universe; no trial |
| `currency_basis.py` | not a new signal: the alarms of the stocks quoted outside the euro on the prices of their exchange (signals in the trading currency) against the same alarms on euro prices, the outcome in euro both times; `run` computes the events, `compare` judges them (rule 10, all stocks and non-euro stocks); `fresh` and `fresh-compare`: the second test, the same comparison on new stocks outside the euro (`FRESH_FX`, both sides computed in parallel); 2 trials in all |
| `fear_greed.py` | Bitcoin after the Crypto Fear & Greed index falls below 20 or rises above 25 again after fear, against average days and days of the same market phase; 2 trials |
| `quality_list.py` | not a test: builds `quality_list.txt`, the comparison list of the quality figures (per Yahoo sector the 5 largest US and 4 largest European companies of about 280 candidates by market value in euro); run again to renew the list (no trial) |
| `trials.csv` | the trial ledger (rule 9): every test run so far with its number of trials; a new test adds a line and uses the total for the deflated Sharpe ratio (`common.trials_total`) |

Run from the CaSa folder, e.g. `python backtests/momentum.py` (Windows with € in the output:
`set PYTHONIOENCODING=utf-8` first). The scripts read your `assets.ini` and load prices from Yahoo; output,
charts and price caches go to `backtests/results/`, which stays on your computer (`.gitignore`). A run takes
from a few minutes to about half an hour.

New tests should use `common.py` (`setup`, `universe`, `load_prices`, `entry_price`, `forward`,
`simulate_trade`, `evaluate`, `trade_report`, `verdict`) so that every
test follows the same rules; the older scripts above were written before it and use their own copies.
Since 09/12/2026 `common.release` releases nothing without a data report that meets the requirements
(at most 5 % missing asset-months, split check passed), and a new test runs only after the function tests
with hand-made price paths have passed (`tests/`, local only; docs/dev/backtesting.md, shared rules point 12).
Since 10/12/2026 a decision needs 30 independent weeks in each half, and `common.judge` adds the random test of
the best variant (`best_of_random`, with the mean of all variants next to the best); a new test takes its number
of trials from `trials_total` (docs/dev/backtesting.md, rule 9).
