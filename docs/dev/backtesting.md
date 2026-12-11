# Backtesting – method and results

How CaSa tests an idea before it becomes a signal, and what has been tested so far. The scripts are in
[`backtests/`](../../backtests/); their output (CSV, charts, price caches) stays local in `backtests/results/`
(in `.gitignore`).

## Rules for every new test

1. **Write the test down first.** Before running it, add a line to the table below: the signal in one sentence,
   the horizon and what counts as a success. Change the rule only with a new line, never after seeing the result.
2. **Walk forward as CaSa sees it live.** Every day is computed only from the data up to that day (e.g. 250
   values history, 100-value window, `score_rank`), never with later prices.
   **2a. Buy at the next open:** CaSa reports after the close, so a purchase is simulated at the opening price
   of the next trading day (`common.entry_price`), not at the close of the signal day. Without an opening price
   (crypto) at the close of the next day, and then only the days after it count for highs, lows, targets and
   stops (`common.path_start`) – never the high of the purchase day before the purchase.
   **2b. Sell as it would really happen** (`common.simulate_trade`, checked on 01/12/2026 with hand-made price
   paths in `tests/test_backtest_execution.py`): a target is a sell order waiting at the exchange – sold at the
   target when the day's high reaches it, at the open when the price opens above it; a stop is CaSa's stop-plan
   on the daily close – the message comes in the evening, so sold at the *next open* (a gap down costs extra);
   breakeven (variant D) moves the stop only after the close of the day that reached +1R; dividends with their
   ex-date while held are added (`div`). Before 01/12/2026 the stop sold at the close of the stop day, the target
   never better than the target and breakeven the same day – slightly too good.
3. **Horizon:** 20 and 60 trading days (CaSa's horizon is about 60 trading days); 3 and 6 months for monthly
   rankings.
4. **Baseline:** an average day of the *same* asset (`common.baseline`), executed exactly like the signal
   (next open, same holding period, same costs) and taken from the *same part* of the period (all, first half,
   second half – a strong half has a strong baseline). A signal is compared with its own asset, not with zero.
5. **Two halves:** the result is shown for the first and the second half of the period. An edge that shows up in
   one half only counts as no edge.
6. **Independent cases decide** (`common.validation_cases`): all signals are only *described* (`n`,
   `avg all %`); the decision uses only cases that do not overlap per asset (at least one horizon apart), and
   cases of several stocks in the same calendar week count as one cluster (they move together, e.g. in a crash).
   At least 30 clusters in each half (60 in all), otherwise no conclusion (since 10/12/2026; before 15 per half
   and 30 in all - with so few cases the best variant is mostly luck, Aronson 2007, ch. 6).
7. **Two universes:**
   - `assets`: the stocks of your `assets.ini` (the ones CaSa really watches; chosen today, so winners are
     over-represented),
   - `neutral`: a fixed list of large companies (DAX 40 and large US companies, see `backtests/common.py`),
     not chosen by performance.
   An idea should work in both.
8. **Costs:** 0.2 % for buying and selling together, deducted from the signal's return. It covers fees and the
   normal spread, not worse fills in hectic markets (shared rules below, point 10).
9. **Several variants of one idea:** report all of them, not only the best; with many variants the best one is
   likely luck – only a variant that holds in both halves and both universes counts. Count every variant ever
   tried for an idea (also earlier ones) as a trial and correct for it:
   - **Deflated Sharpe ratio** (Bailey & López de Prado 2014, `common.deflated_sharpe`): the probability that
     the chosen variant beats what the best of N variants reaches by luck, corrected for the number of periods,
     skewness and fat tails. At least **0.95** counts as an edge. (Their example: a Sharpe ratio of 2.5 after
     100 trials is only 0.90 – no discovery.)
   - **Probability of backtest overfitting** (Bailey, Borwein, López de Prado & Zhu, `common.pbo`, CSCV with 16
     blocks) when the variants are versions of one idea (base breakout: 3 signals; rankings: 6), on the monthly
     excess of each variant: share of cases where the best variant of one half of the
     data is below the median in the other half. Up to **0.05** fine, from 0.5 the choice is no better than chance.
   - **Trial ledger** (since 10/12/2026, [`backtests/trials.csv`](../../backtests/trials.csv),
     `common.trials_total`): every test that was run gets a line with its number of trials (estimated where the
     script is lost, marked as such). A new test uses its own variants **plus all trials of the ledger** as N for
     the deflated Sharpe ratio, not only those of its idea: ideas from books or the strategy were already chosen
     by someone, and the same ten years of prices are used again and again (Aronson 2007, ch. 6 and 9). The
     hurdle grows only slowly with N, so a test with many cases can still pass. Tests frozen before keep their
     planned number.
   - **Best next to the mean** (since 10/12/2026, `common.print_best_of_random`): the best variant is always
     shown with the mean of all variants; its true value is probably in between, because choosing the best
     makes it look better.
   - **Random test of the best variant** (since 10/12/2026, `common.best_of_random`, Monte Carlo permutation as
     in Aronson 2007, ch. 6 and 9, like White's reality check): 1,000 times every case takes the result of one
     of its own random days instead (a trade: one of its matched control days; an event: a baseline day of the
     same asset), the same place for all variants with the same signal, and the best variant of the draw is
     noted. p = share of draws whose best reaches the real value; at most **0.05** needed, for every variant
     against the best of the draws. It needs no assumption about the distribution (fat tails, few cases), so it
     adds to the DSR.
10. **Success rule** (`common.verdict`, on exact values – rounded only for printing): on the independent
    cases of the longest horizon (rule 6), an economic edge after costs: in both halves the excess over the
    baseline (`excess %`, mean over the weekly clusters) at least 1 percentage point and the average after costs
    (`avg %`) above 0; *or* a clear risk edge: excess not below −0.5 points with a lowest point in between
    (`mean worst %`) at least 2 points less deep than the baseline (`normal worst %`). Being right more often is
    only extra information: many small gains can be wiped out by a few large losses.
    **Release** (`common.release`, `common.judge`): an alarm only when rule 10 finds an edge **and** the deflated
    Sharpe ratio of the weekly excess series is at least 0.95 (number of trials as planned, Sharpe variance over
    the variants of the same test at the same frequency) **and**, where computed, the PBO is at most 0.05 **and**
    (since 10/12/2026, `common.judge` and new tests) the random test of rule 9 gives p at most 0.05. The DSR
    alone only shows that the result is not a lucky pick among the variants, not that it beats the baseline.
    Otherwise the idea stays information (or nothing), never an alarm.
    (Changed on 01/12/2026 after an external review: before, "3 points more often right *or* 1 point better"
    on all cases, against the baseline of the whole period, rounded, without DSR in the decision.)
11. **Write the result down:** one line in the table below and a short entry in `decisions.md`.
12. **As a trade, like a CaSa plan** (`common.simulate_trade`): besides fixed holding periods, buy signals are
    played day by day: A = stop at a daily close below the support (as `stop-plan`), sell at the next resistance;
    B = the same, but only half at the resistance (as "Take partial profits"), the rest at the stop or after
    60 days; C = no stop, sell after 60 days; D = like A, but once the day's high is one risk unit above the
    entry (entry + (entry − stop), "+1R") the stop moves to the entry (breakeven). A target at or below the entry
    or a stop at or above it is ignored.
13. **Not only the average:** every table also shows the median, the profit factor (sum of gains / sum of
    losses), the largest loss and how far the price fell in between (lowest point before the end); trades also
    the holding days, the return per month held, how often the target, the stop or the time limit ended them,
    and buying and holding the same stocks for comparison. No hour/weekday/month patterns: too easy to find by
    chance.
14. **Rankings like alphalens** (`common.ranking_report`): for a monthly ranking also the rank correlation (IC)
    between the factor and the return of the next month per month, its mean, the share of months with IC > 0,
    its t value (months do not overlap), and whether the low, middle and high third are in order.
15. **Theory first, few tests:** only test ideas with a reason from research or behaviour (e.g. under-reaction,
    the 52-week high as an anchor); plan the number of variants in advance and stop – every further variant
    makes a lucky hit more likely (Bailey & López de Prado: "investment theory, not computational power").
16. **How much depends on a few cases** (`common.robustness`): the average also without the best year and
    without the best 5 % of the cases, and a table per year (cases, average, total, right %). If the edge
    disappears without them, that shows dependence, not automatically chance: some strategies live from a few big
    winners (e.g. trend following). Then check whether this fits the idea written down in advance and whether the
    big winners come again in independent periods (both halves, several years) – not only in one year.
17. **Can you sit it out?** Longest time below the previous peak (days, equal stake per case in date order,
    the start counts as the first peak) and the longest losing streak. Monte Carlo: the cases drawn again 1000
    times with replacement: share of runs that end in a loss, and the losing streak not exceeded in 95 % of the
    runs. Descriptive only – cases one after another, not a depot. A rule that is 2 years under water will not
    be followed in real life.
18. **Against the simple alternative:** only as a depot (rule 18b). The former "% per year while invested"
    (sum of returns per day held × 252) was removed: two one-day trades of +1 % gave 252 % a year.
19. **Look at examples** (`common.sample_cases`): 5 random cases with date and stock are checked by hand in
    the chart – does the signal look like what was meant? Catches errors in the code that no table shows.
18b. **As a depot** (`common.portfolio`, `print_portfolio`): all trades of a variant played as one depot,
    day by day: capital in 10 equal parts, a signal is bought only when a part is free (otherwise skipped and
    counted), each position gets a tenth of the current depot value, positions valued at the daily close,
    uninvested cash earns 3 %, dividends included. Compared with the MSCI World ETF (accumulating, so with
    dividends) over the same days: % per year, largest fall from a peak, Sharpe ratio. This is the honest
    answer to "would I have done better than an ETF?" – the averages per case ignore that money waits and that
    signals come at the same time.
20. **Expectations:** cases per month and average holding days, so it is clear in advance how often the alarm
    would come and how long the money is tied up.

21. **Final test on data nobody has looked at** (`common.holdout_universe`): an idea that passes rule 10 on
    `assets` and `neutral` is run once, with exactly the same settings, on `holdout` – about 80 large European
    stocks outside Germany (France, Switzerland, Netherlands, Spain, Italy, the Nordics; `common.HOLDOUT`), not
    used by any test before 01/12/2026. Each test may use it only once: the use is written to
    `backtests/holdout_log.csv` before any price is loaded, a second run stops. Its result is final, also when
    it is bad – no new variant afterwards on the same data. After that, only the future is new data: an alarm
    built in is followed in the alarm journal (`alarm_journal.csv`) from the day it starts.

## Report format

Every script prints a table with these columns (per signal and group, `common.evaluate` via `common.judge`):
described on all signals: `n`, `avg all %`; validated on the independent cases: `independent`, `clusters`,
`right %` (share in the expected direction), `normal %` (baseline), `avg %`, `normal avg %`, `excess %`, `t`,
`median %`, `profit factor`, `largest loss %`, `mean worst %`, `normal worst %`, after 20 and 60 days (or 3 and
6 months), for all and for the first and the second half; then rule 10, the DSR and the decision; for trades (`common.trade_report`):
`trades`, `right %`, `avg %`, `median %`, `profit factor`, `largest loss %`, `avg days`, `% per month held`,
`mean worst %`, `worst %`, `target %`, `stop %`, `buy&hold % per month`; then for every trade variant
(`common.print_robustness`, rules 16-20) the robustness figures, the table per year and 5 cases to check.

## Sources of the method

- Bailey, Borwein, López de Prado, Zhu: "The Probability of Backtest Overfitting" (CSCV, PBO) – read 11/12/2026:
  `common.pbo` follows its Algorithm 2.3 (16 blocks, half of them in sample, rank out of sample / (N + 1), logit
  at most 0 counts, PBO above 0.05 rejected); it picks the best variant by its mean (the paper allows any measure)
- Bailey, López de Prado: "The Deflated Sharpe Ratio" (expected maximum Sharpe ratio of N trials, DSR ≥ 0.95)
- alphalens (Quantopian, now stefan-jansen/alphalens-reloaded, Apache-2.0): IC, quantile returns, turnover
- Aronson: "Evidence-Based Technical Analysis" (2006), chapter 6 data-mining bias – not read yet (only legal copies)

## Data limits

- Yahoo: daily prices for stocks and ETFs over 10+ years; yearly accounts only about 4 years, so quality
  figures cannot be backtested properly with Yahoo.
- SEC (XBRL company facts): yearly accounts of US companies from about 2009/2010 with their filing date, so
  the quality figures can be computed as they were known on each day – US companies only (planned quality test
  below).
- CoinGecko (crypto in CaSa): about one year; for backtests crypto prices come from Yahoo (`BTC-EUR` …).
- `assets.ini` is chosen today: survivorship bias, results tend to look too good.
- Prices are split-adjusted but without dividends (as on TradingView). Signal vs. baseline (rules 4, 10) is fair,
  both without dividends; trades and the depot add the dividends (`DividendEUR` from Yahoo, rule 18b), the
  MSCI World ETF is accumulating.

## Tests so far

| Date | Test | Universe | Result | Script |
|---|---|---|---|---|
| 0.1.5 | Six alarms (Cross-EMA Buy/Sell, Positive-5, Negative-5, 100-day min/max) | 9 assets, 7-14 years | Cross-EMA Buy, Negative-5, 100-day min/max no advantage, removed | – (lost) |
| 0.1.11 | All alarms and infos, 20 days | 54 other assets, up to 14 years | small edges only, e.g. Positive-5 stocks 54 % vs. 52 %; numbers in `func.ALERTS` | – (lost) |
| 28/11/2026 | Chart pattern breakouts | 48 stocks + 6 crypto, 10 years | stocks 50.6 % vs. 50.4 % – no edge; crypto 58.6 % vs. 50 % after 20 days, not after 60 | `patterns.py` |
| 28/11/2026 | Pull-back to the rising 200-day / 200-week average | 48 stocks + 6 crypto | 56.6 % vs. 55.5 % (20 days), worse after 60 – no edge | `sma200_pullback.py` |
| 28/11/2026 | Sideways filter for Cross-EMA (efficiency, cross counter) | 54 assets | filter drops 70-90 % of the signals, kept ones not better – no filter | `cross_ema_filter.py` |
| 28/11/2026 | Patterns from closing prices instead of high/low | 48 stocks | 49.7 % vs. 50.0 % – no better | `patterns_close.py` |
| 30/11/2026 | Momentum 12-1 and 6-1 months, best third vs. all | 38 stocks of assets.ini, 2016-2026 | +1.5 to +1.8 points per 3 months, 57-58 % of months, only 36 independent periods, near zero in the first half – not proven | `momentum.py` |
| 30/11/2026 | Alarms for cyclical vs. other stocks | 37 stocks of assets.ini, 5 years | buy signals 3-4 points better for cyclicals, sell signals no edge in either group; strong period for chips/defence – not built in | `cyclical_alarms.py` |
| 09/12/2026 | Buying the dip vs. the trend turn, both with a stop: D1 first close 15 % (crypto 30 %) below the 60-day high, D2 retest pattern after a fall, T1 Cross-EMA Buy, T2 Cross-EMA Buy after a fall; exits E (Cross-EMA Sell) and H (60 days); both stop types; matched random control; 16 trials | assets 43 stocks (2.5 % asset-months missing), neutral 102 DAX + US stocks (1.0 %), crypto 6 (described only); 10 years; split check passed | **nothing released.** Rule 10: no edge, except D1 · E · stop_market in neutral (+1.4 points per trade over the control in both halves) – DSR 0.00 and depot hurdle not passed (11.5 % a year vs. ETF 12.2 %, same largest fall). The retest pattern is rare (18 / 48 / 3 trades in 10 years, about 2 a year in the own stocks): assets −7 points vs. the control (too few cases), neutral +1.9 points only in the second half. T2 like random days (−0.3 to −0.7 points), T1 slightly worse. Exit E better than H in the depots. High depot returns in assets (up to 25 % a year) come from today's stock choice: the same stocks held gave 24.9 % a year | `dip_vs_trend.py` |

## Planned

Written down on 01/12/2026, before running (rule 1). Universes `assets` and `neutral`, rules 2a, 12, 13 and
16-20. Number of trials for the deflated Sharpe ratio (rule 9), fixed in advance: 52-week/momentum 8
(3 rankings × 2 holding periods + 2), base breakout 12 (3 signals × trades A-D), earnings drift 6
(2 directions × trades A, C, D).

| Test | Signal | Success rule | Script |
|---|---|---|---|
| 52-week high | month end: ranking by price / highest high of 252 days, best third bought at the next open vs. all | rule 10: best third at least 1 point per 3 months ahead in both halves, 30 independent periods | `rank_52w_momentum.py` |
| Momentum 12-1 | the same with the return of 12 months without the last month | as above | `rank_52w_momentum.py` |
| Momentum + 52-week high | average of both ranks | as above | `rank_52w_momentum.py` |
| Earnings drift | surprise ≥ +5 % (rise) / ≤ −5 % (fall, warning only) from Yahoo `get_earnings_dates`; buy at the open after the reaction day; 20/60 days; trades A (stop 2 average daily ranges), C and D | rule 10 | `earnings_drift.py` |
| Base at support, break of resistance | support zone S1 touched within 60 days without a close more than 0.5 ATR below it, then the first daily close more than 0.5 ATR above R1 (zones from the 250 values up to the day before); control "break only"; variant R1 near the 52-week high; 20/60 days; trades A, B, C, D | rule 10 | `base_breakout.py` |
| All alarms and infos again | every CaSa alarm/info except chart patterns and loss limit, day by day as the program sees it (func.alarm + func.filter); rise expected for Positive-5, Score>8, Oversold, Cross-EMA Buy, 100-day low; fall for Cross-EMA Sell, Negative-5, 100-day high; 20/60 days; buy signals also as trades A, C, D; universes assets, neutral, crypto; 24 trials | rule 10 | `all_alerts.py` |
| Quality filter with entry pattern and stop | see the sections below (three stages, 12 trials) | stage 2: rule 10 as for rankings; stage 3: both hurdles of the shared rules | `quality_data.py`, `quality_filter.py`, `quality_retest.py` |
| Buying the dip vs. the trend turn, both with a stop | see the sections below (4 entries × 2 exits × 2 stop types, 16 trials) | both hurdles of the shared rules, per entry against matched random days | `dip_vs_trend.py` |

### Shared rules of the two tests below

Written down on 09/12/2026 after an external review, before running (rule 1); they apply to the dip vs. trend
test and to the quality test (stage 3). All parameters and thresholds are test assumptions fixed before the first
run, not proven best values.

1. **One implementation:** both tests use the same functions in `backtests/common.py` for the entry pattern
   (`retest_entries`), the stop types and the execution (`simulate_trade`), the matched control and the depot;
   the quality test only adds its quality filter. Differences between the tests can then not come from different
   pattern rules.
2. **Data report first** (printed before any result): the universe at each time, every asset left out and why
   (no prices, no accounts, bankrupt, taken over, delisted), and for figures from accounts the filing date from
   which each value counts. Missing data never silently removes an asset. When more than 5 % of the asset-months
   lack prices or figures, every result of the test is marked **preliminary**.
   **Binding (09/12/2026): a preliminary result blocks any release, technically in the release logic**
   (`common.release` with `common.data_ok`). A release needs a data report (`common.data_report`) whose own
   counts show at most 5 % missing asset-months and whose split check found no problem. A flag, a note or a new
   run on the same data never lifts the lock; only data that really meet the requirements do. This holds for
   every script that uses `common.release`: the older scripts have no data report and print "no data report".
   *Split check of the prices* (part of the data report): around the known splits (`common.KNOWN_SPLITS`: AAPL
   2020, NVDA 2021 and 2024, AMZN and GOOGL 2022, a few more) the price must be on one basis – the change on the
   split day must stay below the square root of the split ratio (a 4-for-1 split not adjusted shows −75 %); a
   split day without a price counts as not passed.
3. **The entry pattern (retest pattern)**; support S1 and resistance R1 as `func.support_resistance` gives them
   from the 250 values up to the day before (as `base_breakout.py`):
   - *Base:* within the 60 trading days before the breakout S1 was touched at least twice (a daily low within
     0.5 ATR14 of S1, touches at least 5 trading days apart) without a close more than 0.5 ATR14 below it.
   - *Rise (breakout):* the first daily close more than 0.5 ATR14 above R1. On this day the **breakout level
     (R1), the ATR14 and the date are stored**; they stay fixed for this attempt, also when the daily zones move
     afterwards.
   - *Retest:* within 20 trading days after the breakout the first daily low within 0.5 stored ATR of the stored
     breakout level (= the stored retest day); a close more than 0.5 stored ATR below the level ends the attempt.
   - *Confirmation:* within 10 trading days after the retest day the first close above the high of the retest
     day. Bought at the next open (rule 2a).
   - One attempt per breakout; a new attempt needs a new breakout. Double bottoms or head and shoulders are not
     required.
4. **Stop:** for the retest pattern the lowest low between the retest day and the confirmation − 1 stored ATR14
   (other entries: their own rule), never moved. Two stop types in `common.simulate_trade`:
   - `close_alert` – CaSa's stop-plan: a daily close below the stop, sold at the next open (a gap down costs
     extra). The provisional reference.
   - `stop_market` – a stop order at the exchange: sold during the day when the low reaches the stop, at the stop,
     or at the open when the price opens below it. Where a target exists and a day reaches both, the stop counts
     first (the order within the day is unknown). Filled exactly at the stop is a **model assumption**: a real
     stop order becomes a market order and can be filled lower in a fast market, so `stop_market` results are
     slightly too good.
   - **Entry at or below the stop (binding 09/12/2026):** when the entry (the next open) is at or below the stop –
     a gap below the stop before the purchase, or a stop distance of zero, which would make the position size
     (risk / stop distance) invalid – the attempt is discarded and logged as *not bought (entry at or below the
     stop)* (`simulate_trade(skip_invalid=True)`). It is never bought with an ignored stop, and the depot buys no
     trade without a stop below its entry.
   Both count as trials, because the final stop type is not decided yet. **Before a release** it has to be fixed
   which one is really used (selling after CaSa's evening message or a stop order at the broker); the release
   applies only to that one. A trailing stop (raised to new confirmed lows) is a separate test later.
5. **Matched random control:** for every signal trade 20 random entry days of the same asset from the same half
   of the period, each with the same stop distance **in ATR14 units**, the same exit, the same stop type and the
   same costs (`common.matched_control`). **Binding (09/12/2026):**
   - *Only known ATR values:* the ATR14 is always that of the last completed trading day before the purchase –
     the signal day t for the signal (bought at the open of t + 1), the drawn day u for a control (bought at the
     open of u + 1, `common.control_stop`); never an ATR that contains the purchase day or later days.
   - *One comparison value per real trade:* the 20 control trades are averaged (mean return, share of gains,
     mean lowest point) into the baseline of rule 10 for that trade; they are not 20 independent cases. The cases
     of rule 6 are the real trades, clustered by calendar week (`common.matched_table`).
   - A drawn day whose entry would be at or below its stop is replaced by the next drawn day. The halves are split
     at the middle date of the price period.
6. **Position size in the depot**, the same rule for signals and controls: 1 % of the depot value at risk per
   buy (shares = 1 % of the depot / (entry − stop)), at most a tenth of the depot per position and at most 10
   positions; the number of shares follows from it and may differ. Rule 18b with 10 equal parts is shown in
   addition.
7. **Two hurdles, both needed:**
   - *Statistics:* rule 10 and the release rule (DSR at least 0.95 over all trials of the test, PBO at most
     0.05), then the hold-out once (rule 21 or the test's own hold-out).
   - *Depot* (fixed now as a personal requirement): in euro, over the same days, after comparable costs (the ETF
     pays 0.2 % once, the strategy per trade): % per year at least that of the MSCI World ETF, **or** a risk
     advantage – (largest fall of the ETF − largest fall of the strategy) / largest fall of the ETF at least 1/3,
     with at most 1 percentage point per year less. Shown as well: buying and holding the same universe with
     equal weights, the longest time below the previous peak and the trades per year.
8. **Variants count when they can change a choice:** every variant whose result may influence the rule chosen
   is a trial, also when it is called extra information. New variants after the run only as a new test.
9. **After passing:** the rule runs unchanged as a virtual depot (local file `backtests/results/forward_log.csv`):
   signal date, data available that day, proposed buy and stop, the further course, and also skipped signals (no
   free slot).
10. **Costs and execution assumptions (binding 09/12/2026), named with every result:** 0.2 % per trade (rule 8)
    covers fees and the normal spread, **not** worse fills in hectic markets (gaps, fast or thin markets).
    `close_alert` sells at the next open, gaps included; `stop_market` at the stop, or at the open after a gap
    below it – filled at the stop is a model assumption (point 4); stop before target on the same day.
11. **Frozen on 09/12/2026:** the variants are fixed – **16 trials** for the dip vs. trend test, **12** for the
    quality test. No further variants, thresholds or parameters on these data; a change is a new test with a new
    line in the table (rule 1).
12. **Order (binding):** first the data check (data report with split check, point 2) and the function tests with
    hand-made price paths – `tests/test_backtest_shared_rules.py` (retest pattern with stored level and ATR, both
    stop types, price gaps and entries at or below the stop, matched control with only known ATR values and one
    value per trade, historical splits, data report and release lock, depot sizing) and
    `tests/test_backtest_execution.py`. The backtests run only when both have passed: `dip_vs_trend.py` runs the
    function tests itself first and stops when one fails or the tests are missing.

### Buying the dip vs. the trend turn, both with a stop

Written down on 09/12/2026, before running (rule 1). The question: is it better to buy after a clear fall
(anticyclical, as in the strategy) or only at CaSa's trend turn (Cross-EMA Buy), when both trades have a stop?
Research expects the trend to help over 3-12 months (Jegadeesh & Titman 1993; Moskowitz, Ooi & Pedersen 2012),
and a stop to help with trends and to hurt with rebounds (Kaminski & Lo 2014). It replaces the retest test
proposed on 09/12/2026 (entry after the breakout or after the retest; exits A, C and E).

- **Universes:** `assets` and `neutral` (rule 7), 10 years of Yahoo prices; `crypto` (BTC-EUR …) described
  separately. Rules 2a, 2b, 3-6, 8, 9, 12, 13, 16-21.
- **A clear fall:** a daily close at least 15 % below the highest close of the last 60 trading days (crypto: 30 %,
  it moves about twice as much). Fixed in advance, no other thresholds.
- **Entries** (bought at the next open; a new entry of the same asset only after the last trade has ended):
  - **D1 dip:** the first close that meets "a clear fall" – buying into the fall.
  - **D2 dip with the strategy's pattern:** the retest pattern of the shared rules (point 3), with the breakout
    within 60 trading days after a clear fall.
  - **T1 trend turn:** CaSa's Cross-EMA Buy (EMA12 crosses above EMA26 on the daily close), with or without a fall
    before – as CaSa sent it before.
  - **T2 trend turn after a fall:** Cross-EMA Buy within 60 trading days after a clear fall.
- **Stop:** D2 as in the shared rules (point 4); D1, T1 and T2: the lowest low of the last 10 trading days before
  the entry − 1 ATR14. Never moved; both stop types (`close_alert`, `stop_market`).
- **Exits:** **E** – the stop, otherwise Cross-EMA Sell on the daily close (sold at the next open), at most
  250 trading days; **H** – the stop, otherwise sold after 60 trading days (the three-month horizon).
- **Baseline** (rules 4, 10): the matched random control of the shared rules (point 5) – same asset, same half,
  same stop distance in ATR14 units, same exit, stop type and costs – so the comparison shows the entry, not the
  exit rule.
- **Report:** the data report first; for every entry, exit and stop type the trade table (rule 13), robustness
  (rules 16-20) and the depot with the position size of the shared rules (point 6) against the MSCI World ETF and
  against buying and holding the universe; in addition D1/D2 against T1/T2 directly (difference per trade and of
  the depots), how often the stop ended a trade, and the cases per year (rule 20).
- **Success:** an entry counts only if it passes both hurdles of the shared rules (point 7) in both universes,
  then the hold-out (rule 21). "Better than the other entry" alone is no result: if neither passes, both have no
  proven edge.
- **Trials for the DSR (rule 9):** 16 = 4 entries × 2 exits × 2 stop types. No further variants on these data.
- **Implementation details** (`dip_vs_trend.py`, fixed before the first run on 09/12/2026; no trials):
  - "Highest close of the last 60 trading days" includes the day itself; D1 is the day the close first gets
    15 % (30 %) below it after a day that was not. "Within 60 trading days after a clear fall": a day of a clear
    fall among the 61 days up to the Cross-EMA Buy (T2) or up to the breakout of the pattern (D2).
  - All entries start on the 251st trading day of an asset (the pattern needs 250 days of history), so every
    entry covers the same period.
  - "The lowest low of the last 10 trading days before the entry": the 10 days up to the signal day; minus the
    ATR14 of the signal day.
  - D2 takes the attempts of `common.retest_entries` whose breakout lies within 60 days after a clear fall.
  - Trades that reach the end of the data are valued at the last close but one ("end of data"), not dropped.
  - Halves (rule 5) and the halves of the control days are split at the middle date of the price period.
  - Each variant (entry × exit × stop type) is its own sequence of trades; a signal while a trade of that variant
    is open is not bought (counted).
  - The DSR uses the weekly excess over the control of each variant and the Sharpe variance over the 16 variants
    of the universe; the PBO the monthly excess of the 16 variants.
- **Known limits:** the 15 % / 30 % threshold and the 60-day window are one choice among many; Cross-EMA Buy
  had no edge at a fixed horizon before (0.1.5) – here it is tested as a trade with a stop and a trend exit.

### Quality filter with entry pattern and stop

Written down on 09/12/2026, before running (rule 1). The question: how much would a depot have earned that buys
only stocks that looked good *at that time* by CaSa's quality figures, enters with the retest pattern of the
strategy and sells at a stop or at a trend turn – compared with the MSCI World ETF? Three stages; each one starts
only when the one before has passed.

**Data, as known at the time**

- Figures from the SEC's XBRL company facts (yearly accounts, form 10-K, US companies from about 2009/2010). A
  value counts from the trading day after its first filing; later corrections are ignored. The contact for the
  SEC's User-Agent comes from the environment variable `SEC_USER_AGENT`, never from the repo; at most 10 requests
  per second.
- The four figures as in CaSa (`func.fetch_quality`), from the last fiscal year:
  - Profit = gross profit / total assets (gross profit, or revenue − cost of revenue);
  - Safety = Altman Z'' = 6.56 × working capital / assets + 3.26 × retained earnings / assets + 6.72 × EBIT /
    assets + 1.05 × equity / liabilities;
  - Price = EV/EBITDA: market value at the month end (close × shares outstanding of the latest filing) + debt −
    cash, divided by operating income + depreciation and amortisation (CaSa uses Yahoo's last 12 months – a small
    difference); EBITDA ≤ 0 counts as "loss";
  - Growth = revenue of the last fiscal year / revenue of the year before − 1.
- Universe: the members of the S&P 500 at each month end (historical list, source fixed in stage 1), without
  financials (SIC 6000-6799: no Profit and Safety, as in CaSa). Thirds and medians are taken among these members at
  the same month end; Safety keeps its fixed zones (above 2.6 safe, 1.1-2.6 grey, below 1.1 risk).
- Prices from Yahoo (split-adjusted; dividends added in trades and depot). Members without Yahoo prices (mostly
  bankrupt or taken over) are counted and reported: they make the result look too good.
- One universe instead of the two of rule 7, and a hold-out of its own instead of rule 21 (there are no SEC data
  for European stocks): the companies whose SEC number (CIK) is divisible by 3 are put aside, written to
  `backtests/holdout_log.csv` before any price is loaded and used once in the final run. Stages 2 and 3 use the
  other two thirds.
- Period: from the first month end with at least 300 members with all four figures (expected 2011) to 11/2026.
  The halves (rule 5) are split at the middle month.

**Groups (fixed; no other thresholds)**

| Group | Rule at the month end | Why |
|---|---|---|
| V1 growth at a fair price | Safety safe **and** Growth above the median and above 0 % **and** Price not in the most expensive third and no loss | the figures the strategy looks at (Peter Lynch: growth at a reasonable price); high growth alone tends to do worse (Lakonishok, Shleifer & Vishny 1994) |
| V2 profitable and safe | Profit in the best third **and** Safety not risk **and** Price not in the most expensive third and no loss | the best documented combination (Novy-Marx 2013; Asness, Frazzini & Pedersen, "Quality minus Junk"); distress does worse (Campbell, Hilscher & Szilagyi 2008) |
| All (comparison) | every member of the universe | does the filter help at all? |
| Counter-check | Safety risk **or** Price in the most expensive third **or** loss | must do worse than "All" if the filter works |

**Stage 1 – data check** (`quality_data.py`, with the data report of the shared rules). Passes only when all
of these hold, otherwise stop and write the reason into the table "Tests so far":
- Splits: the SEC reports the number of shares as filed (not adjusted for later splits), Yahoo's prices are
  split-adjusted. The share counts are put on Yahoo's basis with Yahoo's split history before any market value is
  computed (`common.split_adjusted_shares`); check: for the stocks of `US_LARGE` the recomputed market value of the
  latest day within 5 % of Yahoo's, and **around the known splits (AAPL 2020, NVDA 2021 and 2024, AMZN and GOOGL
  2022)** price and share count on the same basis – the market value must not jump by the split factor, neither
  on the split day nor on the first filing after it (`common.split_jumps`; the function is tested with these
  dates and ratios).
- For the non-financial stocks of `US_LARGE` (`backtests/common.py`) the figures of the latest fiscal year agree
  with CaSa's Yahoo figures: Profit within 2 points, Safety in the same zone and within 0.5, Growth within
  1 point, EV/EBITDA within 20 % (Yahoo uses the last 12 months and today's price).
- At every month end of the period at least 90 % of the members have all four figures.
- The source of the historical S&P 500 list is fixed and written into this section.

**Stage 2 – quality filter alone** (`quality_filter.py`). At every month end each stock of a group is bought at the
next open with equal weights and held 3 and 6 months; compared with "All" (rules 3, 5, 6, 13, 14, 16).
Success: rule 10 as for the rankings – V1 or V2 at least 1 point per 3 months ahead of "All" in both halves, with
at least 30 independent periods. The counter-check must be behind "All" in both halves, otherwise the result is
not trusted.

**Stage 3 – entry pattern, stop and depot** (`quality_retest.py`)
- Entry: the retest pattern of the shared rules (point 3), with the same functions as the dip vs. trend test;
  bought only when the stock is in the group at the last month end before the confirmation.
- Stop: as in the shared rules (point 4), never moved; both stop types (`close_alert`, `stop_market`).
- Exit E (trend): the stop, otherwise CaSa's Cross-EMA Sell (EMA12 below EMA26) on the daily close, sold at the
  next open; held at most 250 trading days.
- Exit Q (5 years): the stop, otherwise the quality break at a month end – Safety risk or Growth below 0 % after a
  new filing – sold at the next open; held at most 5 years.
- Baseline: the matched random control of the shared rules (point 5), drawn from the stocks of the same group
  (does the pattern help?).
- Comparisons: the same pattern in "All" (does the filter help?) and in the counter-check. They are no candidate
  rules here – the pattern without a filter is a candidate of the dip vs. trend test (D2) – so they are not
  counted as trials.
- Depot (in euro with the EUR/USD close, costs 0.2 %, dividends), with the position size of the shared rules
  (point 6); compared with the MSCI World ETF and with "All" bought with equal weights and rebalanced at every
  month end: end value in euro, % per year, worst calendar year, largest fall, longest time below the previous
  peak, buys per year; also after a rough German tax (26.375 % on realised gains per calendar year, losses offset,
  no allowance).
- Success: both hurdles of the shared rules (point 7), then the hold-out of this test (CIK divisible by 3).

**Trials for the DSR (rule 9):** 12 – stage 2: 2 groups × 2 holding periods; stage 3: 2 groups × 2 exits × 2 stop
types. No further variants on these data: another threshold is a new test with a new line.

**Known limits:** US stocks only, so a result carries over to European or Japanese stocks only with care; missing
prices of failed companies (survivorship); the S&P 500 rose unusually strongly in 2011-2026, so absolute results
look good – only the comparisons count.
