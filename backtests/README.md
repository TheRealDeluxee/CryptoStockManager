# Backtests

Scripts that test an idea before it becomes a CaSa signal. They are not part of the program and never run
in CaSa. Method, success rule and all results so far: [docs/dev/backtesting.md](../docs/dev/backtesting.md).

| Script | Tests |
|---|---|
| `common.py` | shared parts: universes (`assets`, `neutral`, `crypto`), prices with cache, baseline, independent cases, two halves, costs, success rule; for the pattern tests (09/12/2026): the retest pattern with stored level and ATR (`retest_entries`), the stop types `close_alert` and `stop_market` and the discard of entries at or below the stop (`simulate_trade`), the matched random control (`control_stop`, `matched_control`, `matched_table`), the data report with split check (`data_report`, `KNOWN_SPLITS`), the release lock (`release`, `data_ok`), the depot with 1 % risk per buy (`portfolio`), the depot hurdle (`depot_hurdle`), split-adjusted SEC share counts (`split_adjusted_shares`, `split_jumps`) |
| `patterns.py` | breakouts of chart patterns (double/triple top/bottom, head and shoulders) |
| `patterns_close.py` | patterns from closing prices instead of the day's high/low |
| `sma200_pullback.py` | pull-back to the rising 200-day / 200-week average |
| `cross_ema_filter.py` | sideways filters for Cross-EMA |
| `momentum.py` | momentum ranking 12-1 and 6-1 months |
| `cyclical_alarms.py` | the alarms for cyclical and other stocks; rough Lynch types from Yahoo |
| `rank_52w_momentum.py` | planned: ranking by nearness to the 52-week high, momentum 12-1, both |
| `base_breakout.py` | planned: base at the support, then a close above the resistance; as trades A/B/C |
| `earnings_drift.py` | planned: drift after a positive or negative earnings surprise |
| `quality_data.py`, `quality_filter.py`, `quality_retest.py` | planned: quality figures as known at the time (SEC data, US companies), the filter alone, then with the retest pattern, stop and depot |
| `dip_vs_trend.py` | buying after a clear fall vs. at the trend turn (Cross-EMA Buy), both with a stop; exits Cross-EMA Sell or 60 days; 16 trials; runs the function tests and the data check first |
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
