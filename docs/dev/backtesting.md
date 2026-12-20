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
- Euro prices of non-euro stocks before 12/12/2026 used the exchange rate of the evening before (Yahoo's daily FX
  bar holds the rate at midnight at its start, `decisions.md`): a daily noise of about 0.2 % that favours no signal;
  the results above were not run again.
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
| 12/12/2026 | RSI method: Wilder's smoothing (as TradingView) instead of simple 14-day means, for the two alarms built on the score (Score>8, Oversold); 4 trials | assets 43 stocks, neutral 102, crypto 6 (described only); 10 years | **switched to Wilder** (rule written down before: not at least 1 point worse in both halves). Excess over the baseline after 60 days, independent cases, simple → Wilder: Oversold assets −1.9 → +1.3 / −1.2 → +0.7 (first / second half), neutral −0.3 → −0.6 / +1.0 → +0.3; Score>8 assets +0.1 → −0.4 / −1.6 → −1.0, neutral −1.1 → −1.1 / −0.7 → +0.2. No edge with either method (rule 10), about 15 % fewer signals with Wilder. Crypto Score>8 +5.3 → +10.8 points, but only about 100 cases and DSR 0.83 – no edge proven | `rsi_method.py` |
| 12/12/2026 | RSI method by Lynch type (today's rough type, look-ahead over 10 years); 28 trials | the events of the RSI test, assets and neutral together (125 stocks: stalwart 35, slow grower 34, cyclical 31, fast grower 8, unclear 7, turnaround 5, asset play 5) | **no type clearly worse with Wilder**: stalwart, slow grower, cyclical and unclear for both alarms, fast grower for Score>8 (−4.0 / +2.6 points, 8 stocks). Too few weeks (described only): asset play, turnaround, fast grower Oversold; turnaround Score>8 was worse in both halves (−2.6 / −3.2 points) with only 5 stocks and the type that changes most over time. Differences between the types change sign between the halves – no reason for limits per type | `rsi_method.py lynch` |
| 12/12/2026 | Pattern recognition: CaSa vs. stock-pattern (BennyThadikaran, GPL-3, not included), double bottom/top and (inverse) head and shoulders, each tool as live; 4 trials | 126 stocks and ETFs of assets and neutral, 30/11/2017-17/09/2026 | **neither has an edge** (rule 10, DSR ≤ 0.01 with 161 trials, random test p ≥ 0.63). Excess over the baseline, 60 days, halves: CaSa detected +0.3 / +0.8 points (8,318 events), stock-pattern detected −1.3 / −0.6 (593) – by the rule written down before CaSa is better here, but only because stock-pattern is below zero; breakouts CaSa +0.2 / −2.1 (1,234), stock-pattern +0.5 / −0.7 (254): no clear difference. They find different patterns: 2.8 % of CaSa's are also found by stock-pattern, 38 % of stock-pattern's by CaSa (same stock and pattern, ≤ 10 days). CaSa reports about 7 forming patterns per stock and year, stock-pattern one every two years. Blind check by eye (32 charts, tool hidden, verdicts saved before the key was read): CaSa 6 clear / 7 borderline / 3 wrong, stock-pattern 5 / 7 / 4; CaSa's forming patterns 7 of 8 borderline (points on one-day wicks, small swings), its wrong breakouts: no real left shoulder, a neckline rising 10 %, a breakout 7 weeks after a double bottom whose low was undercut; stock-pattern's: a head not above a shoulder, a breakout on a neckline extended for weeks. Nothing changed | `pattern_compare.py` |
| 12/12/2026 | Stricter chart patterns (rules 1-6 of `func.chart_pattern`, written down before building, user's wish); 2 trials | the same 126 stocks and ETFs and days as the comparison above | **goal reached and built in**: second blind check of 32 charts (closing prices only for all, so the drawing did not tell the rules; verdicts saved before the key was read): new rules 12 clear / 4 borderline / 0 wrong of 16 (forming 8 / 0 / 0, breakouts 4 / 4 / 0), old rules 0 / 3 / 13. The old ones did much worse than in the first check (6 / 7 / 3): judged on closing prices and with the textbook prior trend in mind, so only the difference within this check counts, and the judge also wrote the rules. Patterns per stock and year: forming 7.8 -> 1.1, breakouts 1.16 -> 0.73. Returns (described, rule 10 no edge, DSR 0.00 with 163 trials): the clearer patterns did slightly worse than an average day after 60 days, forming −0.9 / −0.7 points in the halves, breakouts −1.5 / −1.2 (t −2.1 over all; right 42 % vs. normal 49 %); the old rules +0.3 / +0.8 and +0.2 / −2.1. Not a signal in either direction (the random test and the DSR count all trials) | `pattern_compare.py strict` |
| 14/12/2026 | Pattern peaks level compared with the pattern's height (rule written down before running, user's remark on a Bitcoin hourly triple top); no trial (no returns) | the saved stricter patterns of 12/12 (126 stocks and ETFs, nine years), Bitcoin hourly 24/11-14/12/2026 | **goal reached and built in**: of the 16 blind-check charts of the stricter rules all 12 clear ones stay, 2 of 4 borderline ones drop out (a shallow W with the second low lower, a shallow M of 4 %); of 1,373 distinct daily patterns 87 % stay (double top 81 %, double bottom 84-87 %, head and shoulders 100 %; no triple in nine years); Bitcoin hourly: the triple top of 14/12 and all 32 triple hours of the 20 days drop out, the 14 head-and-shoulders hours stay | scratchpad (`pattern_level_check.py` on `pattern_compare_events_strict.csv`) |
| 14/12/2026 | A trained pattern model from synthetic charts (the user's package "CaSa_Charts_5000": 5,000 generated 100-value charts, an ExtraTrees model on the line read back from the picture, 98.8 % on its own synthetic test) against CaSa's rules; not a signal, no trial (no returns); set up during the session, the fitted window and the scan were added after the first result to give the model its best chance | synthetic test (500); the 88 real charts judged by eye on 12/12 and 14/12 (double/triple: 21 clear, 21 borderline, 12 wrong; 34 head and shoulders); random real windows every 20th value (126 daily stocks/ETFs, 10 cryptos daily and hourly, 30 stocks hourly) | synthetic: the same model on the 100 values directly 99.0 % (the picture adds nothing); CaSa agrees with the generator's labels in 63 % (shape only; 31 % as live, which reports only near the neckline) and reports a triple in 5 of 20 sideways ranges as live. Real clear double/triple charts recognised: model on the last 100 values 0 of 21, on a window fitted to the pattern 8, scanning six window lengths 7 (but a double/triple in 18 of 34 head and shoulders charts), CaSa today 14 (11 of them chosen because CaSa found them; on the 7 clear daily charts of other finders: model fitted 3, CaSa 0 on the same day). Wrong daily ones confirmed: model fitted 1 of 8, CaSa 1. On random real windows (every 20th value) the model reported a double/triple in 9-15 % on the last 100 values and in 47-57 % when scanning six window lengths (daily stocks 10.6 % and 49.7 %), CaSa's rules in 1-6 % (daily stocks 3.9 %). Not built in (the user's wish): the model learns the generator, sees no size (every picture is scaled to full height) and needs the pattern to fill the window | `scratchpad/ml_compare.py`, `ml_random.py` (not in the repo) |
| 14/12/2026 | Review of all chart pattern rules for size errors (rules written down before running, user's wish); no trial (no returns) | hourly: 10 large cryptos (CoinGecko, 90 days) and 30 stocks of `neutral` (Yahoo, 6 months); daily: the same cryptos since 2017 (Yahoo closes); the saved patterns and blind charts of 12/12 | blind check of 24 charts (8 hourly crypto, 8 hourly stocks, 8 daily crypto): **6 clear / 8 borderline / 10 wrong** (crypto 5 / 1 / 10, hourly stocks 1 / 7 / 0; daily stocks on 12/12: 12 / 4 / 0). Reasons: a bounce inside a bigger trend, the pattern not the top (bottom) of the stretch before it (in all 10 wrong the first point was not the extreme of the 60 values before); peaks that are one-value spikes; a triple whose second dip is much deeper (really a double top and a bounce); a tiny right shoulder (1); a pattern tiny against the chart (1). **Built (B)**: the two troughs of a triple within 0.3 times the height like its peaks: removes 1 wrong and 3 borderline, no clear chart here or of 12/12. **Not built (A)**, rule 3 missed: no close beyond the pattern's peak (bottom) before it, over 60 values: here 9 of 10 wrong, 5 of 8 borderline and 1 of 6 clear removed, of 12/12 5 of 12 clear; with the first point instead of the peak 2 of 6 clear here; over as many values as the pattern is wide: here 7 of 10 wrong, 5 of 8 borderline, 0 of 6 clear, of 12/12 2 of 12 clear and 2 of 4 borderline (3 variants). Described: (a) head beyond the shoulders as a share of the height: clear 0.35-0.58, wrong 0.30-0.69, no difference; (b) shoulders above the neckline: clear 0.32-0.63, the one tiny shoulder 0.15; (e) Yahoo's range from high/low / range from closes: crypto hourly 1.89, daily 1.93 (10 coins, 1.74-2.17), so crypto's yardstick is about half that of stocks; (f) first point older than the 100 values of the chart: 0-2 % of the patterns, none in the blind check; (g) height / range of the chart: wrong 0.06-0.66, clear 0.15-0.71, no clear limit | scratchpad (`pattern_review_*.py`) |
| 14/12/2026 | Chart patterns: CaSa's rules (V1), ExtraTrees on the user's synthetic package plus real dev charts (V2), the same on FinChaPS-1D (V2f), CaSa plus a trained filter (V3), CaSa plus two fixed rules (V3r); registered before collecting, details fixed before the key was opened; 4 trials, no returns | 126 stocks and ETFs of assets and neutral, nine years: 260 charts (200 of CaSa's doubles and triples, 60 days only the package model found), 150 dev / 110 test; judged blind by Claude (all) and by the user with their other AI (charts 1-60: 60 % agreement, kappa 0.36; a disagreement counts as borderline): 84 clear, 138 borderline, 38 wrong | **none passes, CaSa's rules stay.** Test (85 CaSa and 25 model-only charts): V1 reports 85 - 31 clear, 47 borderline, 7 wrong (clear share 82 %). V2 reports 31 and V2f 26, all of them CaSa charts, none wrong, but only 17 / 18 clear (fewer than V1) and no model-only chart; their threshold could not keep 90 % of the clear dev charts (only 50 % / 40 % had the claimed pattern as the most likely class, so p = 0), and on random days (every 20th day, 13,322 days) they report 55 % / 19 % of the days against CaSa's 3.7 %. V3 and V3r each drop 3 of the 7 wrong ones (4 needed) and 3 of the 31 clear ones (at most 3 allowed): both fail by one wrong chart. Description, not a trial: the 60 model-only charts were 4 clear, 35 borderline, 21 wrong; CaSa's 200 were 80 / 103 / 17, triples weaker than doubles (clear / borderline / wrong: triple tops 6 / 14 / 3, triple bottoms 5 / 8 / 4, double tops 36 / 51 / 4, double bottoms 33 / 30 / 6); every point of CaSa's patterns already stands out at least 0.4 times the height, so V3r's prominence rule dropped nothing. The second judge's cases: 37 (a triple bottom only the model saw) CaSa does not report, 48 CaSa reports as forming and as a breakout 5 days later, 42 (a double bottom in a sideways range, both judges: wrong) CaSa still reports and no variant drops. Small sample: 7 wrong CaSa test charts; a pass would only have been a reason to test again | `backtests/results/pattern_ml_test/` (`pattern_ml_test.py`, `pattern_ml_fit.py`, `pattern_ml_describe.py`; not in the repo) |
| 12/12/2026 | Chart patterns with the user's exit (up breakouts of the stricter patterns, bought at the next open, sold at the turn = Cross-EMA Sell or at a close below the pattern's low, at most 250 days); 1 trial | the same 126 stocks and ETFs, 12/2016-12/2026 | **no edge**: 507 trades (double bottom 268, inverse head and shoulders 129, triple bottom 110), +1.4 % per trade vs. +1.6 % on matched random days with the same stop distance and exit; 37 % of the trades gained (random days 41 %), the gains were larger than the losses (profit factor 1.4); excess over the control −1.3 / −0.5 points in the halves (t −1.1), DSR 0.16 (164 trials), random test p 0.89. Held 41 days on average (median 33); 93 % ended at the turn, 5 % at the stop. By pattern (described, not a choice): double bottom +2.5 % vs. +1.6 %, the others +0.2 to +0.3 % vs. about +1.5 %. The exit at the turn made trades slightly positive on any day of these years; the pattern added nothing | `pattern_exit.py` |
| 09/12/2026 | Buying the dip vs. the trend turn, both with a stop: D1 first close 15 % (crypto 30 %) below the 60-day high, D2 retest pattern after a fall, T1 Cross-EMA Buy, T2 Cross-EMA Buy after a fall; exits E (Cross-EMA Sell) and H (60 days); both stop types; matched random control; 16 trials | assets 43 stocks (2.5 % asset-months missing), neutral 102 DAX + US stocks (1.0 %), crypto 6 (described only); 10 years; split check passed | **nothing released.** Rule 10: no edge, except D1 · E · stop_market in neutral (+1.4 points per trade over the control in both halves) – DSR 0.00 and depot hurdle not passed (11.5 % a year vs. ETF 12.2 %, same largest fall). The retest pattern is rare (18 / 48 / 3 trades in 10 years, about 2 a year in the own stocks): assets −7 points vs. the control (too few cases), neutral +1.9 points only in the second half. T2 like random days (−0.3 to −0.7 points), T1 slightly worse. Exit E better than H in the depots. High depot returns in assets (up to 25 % a year) come from today's stock choice: the same stocks held gave 24.9 % a year | `dip_vs_trend.py` |
| 20/12/2026 | Data correction (VROC5 against the mean of the five volumes; Yahoo's filler rows dropped): all alarms with the code of v0.1.22 and the corrected code on the same prices; no trial | assets 43 stocks, neutral 102, crypto 6; 10 years (price files of 12/12/2026) | **no decision of rule 10 changed**, nothing released before or after (the DSR moved by at most 0.03). Signals: Score>8 about 2 % fewer (assets 1,494 → 1,467, neutral 3,107 → 3,089, crypto 343 → 334), Oversold about 1 % fewer (assets 1,062 → 1,052, neutral 2,994 → 2,970), the other alarms ±0-10 (filler rows); crypto otherwise unchanged. Excess over the baseline after 60 days (independent cases): Score>8 assets −0.27 → +0.11, neutral −0.12 → −0.06 points, the other stock alarms within ±0.13; crypto Score>8 +10.8 → +11.7 (still too few cases) | `data_correction.py` |
| 20/12/2026 | Crypto Fear & Greed (Alternative.me): V1 the index falls below 20, V2 it rises above 25 after a value below 20 within 30 days; bought at the open after the publication; 2 trials | Bitcoin (BTC-EUR), 02/2018-12/2026 (3,241 index values, 4 days missing; 68 falls below 20, 86 recoveries) | **stays background, no conclusion** (rule 6: 20 and 19 independent weeks of the 60 needed; DSR 0.00 with 166 trials; random test p 0.99). Described, 60 days: V1 −1.6 % against +8.1 % on an average Bitcoin day (excess −11.5 / −9.0 points in the halves), V2 −3.5 % (−20.3 / −3.6); against days of the same market phase (close below or above the 200-day average; 15 of 20 and 14 of 19 cases in falling markets) still −8.5 and −10.5 points. 20 days: V2 +1.6 points (65 % right against 52 %), V1 −1.6. The index crosses 20 often: a single value below 20 is no rare event | `fear_greed.py` |
| 20/12/2026 | Analysis in the trading currency: the alarms of the stocks quoted outside the euro on the prices of their exchange instead of the euro prices at each day's rate, the outcome in euro both times; 1 trial | assets 43 stocks (32 outside the euro), neutral 102 (60); 10 years (price files of 12/12/2026) | **held back by the rule written down before**: one decision of rule 10 went from edge to no edge (100-day low, neutral, non-euro stocks: excess 1.19 / 1.74 points in the two halves in euro, 0.53 / 2.87 in the trading currency), the opposite in assets (100-day low: no edge to edge). No alarm with at least 1 point less in both halves; the excess over all cases was higher in 11 of the 16 non-euro rows (e.g. Cross-EMA Buy -2.84 to -1.58 points in assets, Positive-5 -1.92 to -0.60 in neutral), lower e.g. for Cross-EMA Sell (1.22 to 0.12 in assets; the excess of a sell alarm is signed, lower is worse); no alarm released either way (DSR < 0.95). CaSa stays in euro at each day's rate; the code of the switch is kept locally, not in CaSa | `currency_basis.py` |
| 20/12/2026 | Analysis in the trading currency, second test on new data (registered after the first was held back, the user's wish); 1 trial | `fresh_fx`: 81 stocks outside the euro in no other universe (US, UK, Japan, Canada, Hong Kong, Australia; one without 10 years of Yahoo data left out), 10 years, both sides with today's code | **no criterion hit, switched**: no alarm with at least 1 point less in both halves (closest: Oversold -0.90 / -0.05, Cross-EMA Buy -0.75 / -0.52), no decision of rule 10 changed (no edge on either side for every alarm). The excess over all cases was higher for 4 alarms, lower for 3, the same for 1 (from -0.62 points for Cross-EMA Buy to +0.53 for Positive-5): no measurable difference either way, so the switch is made on principle as written down. Since 20/12/2026 CaSa analyses stocks on the prices of their exchange | `currency_basis.py fresh` |
| 20/12/2026 | Price slope and volume (the user's idea: a steep rise without volume may be a fake, a slow rise with rising volume a good sign); 3 trials: F steep rise, falling volume (fall expected), C steep rise, rising volume, S slow rise, rising volume - CaSa's own ranks of ROC5 and VROC5 among 100 values (checked against `func.score_signals` on 200 random days per universe: 0 differences) | assets 45 stocks, neutral 102, crypto 6 (described only); 10 years (price files of the day, data report passed) | **no edge in any variant** (rule 10, DSR <= 0.01 with 171 trials, random test p >= 0.6). Excess over the baseline after 60 days, independent cases, first / second half: F assets -0.2 / +0.9 points, neutral -0.1 / +0.4 - after a steep rise with falling volume the stocks rose about as much as on an average day (+5.9 % vs. +5.8 % in 60 days in assets), so no sign of a fake; C assets -1.7 / -0.8, neutral -0.8 / -1.0; S assets -1.8 / -0.9, neutral -1.1 / -0.4 - rising volume did not help, if anything slightly worse than an average day (t about -1.5, not significant). After 20 days the same picture (all within +-0.5 points). Crypto (described, too few weeks for F): C +7.2 / +0.9, F +4.2 / +0.6 (after a steep rise with falling volume the coins rose 11 % vs. 18 % on average days), S -10.0 / -1.5 | `slope_volume.py` |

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
| RSI method (written down 12/12/2026, before running) | not a new signal, a check before a change: the RSI with Wilder's smoothing (running average with weight 1/14, started with the simple mean of the first 14 changes, as TradingView) instead of simple 14-day means (Cutler, CaSa until now). The score contains the RSI rank, so the two alarms built on the score – Score>8 and Oversold – are run with both methods, otherwise exactly as `all_alerts.py` (walk forward day by day, func.alarm + func.filter, 20/60 days from the next open, baseline of the same asset, independent cases), on the same prices; universes assets and neutral, crypto only described | switch to Wilder unless one of the two alarms in one universe has, with Wilder, an excess over the baseline (independent cases, 60 days) at least 1 point lower than with the simple means in **both** halves; reasons for the switch are the same number as TradingView and fewer jumps, not an edge (neither method has one: Score>8 and Oversold had none on 02/12). 4 trials (2 methods × 2 alarms) | `rsi_method.py` |
| Pattern recognition: CaSa vs. stock-pattern (written down 12/12/2026, before running, user's question "which is better?") | the same four patterns both know – double bottom, double top, head and shoulders, inverse head and shoulders (CaSa's triple top/bottom not counted) – found by CaSa (`func.chart_pattern`, zigzag, 250 values as live) and by [stock-pattern](https://github.com/BennyThadikaran/stock-pattern) (BennyThadikaran, GPL-3, `src/utils.py` of the main branch downloaded 12/12/2026, last change 02/12/2025, not copied into CaSa; its defaults: 160 daily bars, pivots `get_max_min` 6/6, `find_double_bottom`, `find_double_top`, `find_hns`, `find_reverse_hns`), walking forward day by day on the stocks and ETFs of `assets` and `neutral` together (each once, 126; no crypto: CaSa has no highs/lows for crypto), as live: CaSa reports only its youngest pattern, stock-pattern each of the four finders. Two events per tool, bottoms and inverse head and shoulders = rise, tops and head and shoulders = fall: **detected** = the first day a pattern is reported (same pattern = same type and same first point; CaSa: status forming), **breakout** = CaSa its own clear breakout on the day it happens (as in the message); stock-pattern reports only before the breakout, so: the first close beyond its neckline (double: level B; head and shoulders: the line through B and D) by at least 0.5 ATR14 (CaSa's rule for a clear breakout), within 20 trading days after its last detection, not after a close beyond the pattern's extreme (lower/higher of A and C, the head C). 20/60 days, rules 2a, 4-6, 8; 4 trials (2 tools × 2 events) plus the ledger | which is better: per event, on the independent cases of 60 days (rule 6), a tool whose excess over the baseline is at least 1 point higher than the other's in both halves, with at least 30 weekly clusters per half for both; otherwise no clear difference. Whether either has an edge at all: rule 10 and the release of `common.judge` per tool. Added during the run, before any result was seen (user's wish): a blind check by eye of 8 random events per kind, charts up to the event day only, tool hidden; each judged clear (the named pattern as in the textbook: two (three) swings at about the same level with a clear swing between them, a head clearly beyond both shoulders, points on the turning points, visible at the scale of the chart; breakout: the close clearly beyond the neckline), borderline or wrong (no such shape, noise within a trend, points beside the turning points); described only | `pattern_compare.py` |
| Chart patterns with the user's exit (written down 12/12/2026, before running, user's remark on the test above: "60 days is not good, I sell when the price turns again") | entries: CaSa's clear breakouts of the up patterns (double and triple bottom, inverse head and shoulders) with the stricter rules, as CaSa reports them live (`func.chart_pattern` on the last 250 values, the day of the breakout), bought at the next open (rule 2a); stop: the price the Pattern line names – a daily close below the lowest point of the pattern, sold at the next open (`close_alert`, CaSa's stop-plan; it fits the user's rule "stop below a confirmed low"); exit: the turn = CaSa's Cross-EMA Sell (EMA12 crosses below EMA26 at the close, sold at the next open), at most 250 trading days; 0.2 % costs; a new trade of an asset only after its last one ended. Baseline: the matched random control of the shared rules (point 5: 20 random days of the same asset and half, the same stop distance in ATR14 units, the same exit, stop type and costs). The same 126 stocks and ETFs and prices as the comparison above; no crypto (no highs and lows). Down patterns not tested (the exit rule is for buys). 1 trial | rule 10 on the matched cases (`common.matched_table`, both halves, at least 30 weekly clusters per half), DSR over all trials of the ledger, random test (`trade_pools`); a release would also need the data report of the shared rules and then the depot hurdle (point 7) before anything is built. Described: holding days, how the trades ended (turn, stop, time limit), by pattern | `pattern_exit.py` |
| Stricter chart patterns (written down 12/12/2026, before building, user's wish after the blind check above: "not all patterns are clearly visible") | not a new signal: fewer and clearer patterns. Sources: StockCharts ChartSchool (double top/bottom reversal, head and shoulders top/bottom; read 12/12/2026; Bulkowski's own site refuses automated reading): a prior trend of several months, the two peaks (troughs) within about 3 %, about a month apart at least, a move of 10-20 % between them, the break below (above) the trough (peak) between them, necklines may slope; head and shoulders without figures. New rules of `func.chart_pattern` (both asset types): (1) turning points from a zigzag that needs a move back of 2 ATR14 from a high (low) before it counts (own choice: removes the small swings); (2) closing prices for all points and levels (no one-day wicks); (3) the pattern height (peak to neckline) at least 3 ATR, the head more than 3 % and at least 1 ATR beyond the higher shoulder, peaks (troughs, shoulders) within 3 % (shoulders 4.5 %); (4) a prior trend: within the 60 values before the first point a close beyond the neckline on the other side (from below for tops, from above for bottoms), the neckline of a head and shoulders changing by at most half the height, double peaks at least 20 values apart; (5) breakout = the first close at least 0.5 ATR beyond the neckline within 20 values after the last point, the pattern invalid at the first close beyond its peak (bottom) without a margin, expired after 20 values without a breakout; (6) 'forming' only when all rules hold and the last close is within 1 ATR of the neckline. The 3 % and the month are ChartSchool's; the ATR multiples were chosen without looking at returns and are not tuned afterwards. Kept: 250 values as live, the youngest pattern only, the 10% height of ChartSchool is not used (it would drop most patterns of calm stocks) | goal by eye, decided on a new blind check of 32 charts: 8 forming and 8 breakouts of the new rules mixed with 8 + 8 of the old rules (not the charts judged before), tool hidden, verdicts saved before the key is read, same criteria as above. Reached when of the 16 new charts at least 11 are clear and at most 1 is wrong; the old ones show whether the judging stayed the same. Described only: patterns per stock and year, and the returns as in the comparison (rule 10, two halves; no edge expected); 2 trials (forming, breakout) | `pattern_compare.py` |
| Pattern peaks at the same level compared with the pattern's size (written down 14/12/2026, before running, user's remark on a Bitcoin hourly triple top whose middle high was clearly above the other two) | not a new signal: fewer wrong patterns. Source: StockCharts ChartSchool (read 14/12/2026): double top peaks "within 3%" and the low between them at least 10 % lower; triple top highs "reasonably equivalent", support drawn from the lowest low. CaSa kept the 3 % but replaced the 10 % with 3 ATR, so on hourly charts and calm stocks a 3 % difference can be as big as the pattern itself (Bitcoin 14/12, hourly: peaks 44,552 / 45,101 / 44,208 EUR, lowest trough 43,769 EUR, height 1,332 EUR: the middle peak 41 % and 67 % of the height above the others). New rule of `func.chart_pattern`: peaks (troughs, shoulders) must also be within 0.3 times the pattern height of each other (ChartSchool's 3 % next to at least 10 %), shoulders 0.45 and the two troughs of a triple 0.6 times (the factors 1.5 and 2 the percent limits already use); the neckline of a triple starts at its lowest trough. Nothing else changes | by eye, decided on the saved patterns of the blind check of 12/12 (the 16 charts of the new rules: 12 clear, 4 borderline): reached when at most 1 clear one drops out and the Bitcoin pattern of 14/12 drops out. Described: share of the saved stricter patterns (126 stocks and ETFs, nine years) that drop out, Bitcoin hourly over the last 20 days before/after. No returns (patterns are a description, not a signal), so no trial | `pattern_compare.py` events, scratchpad script |
| Chart patterns: CaSa's rules, a trained model and both together (written down 14/12/2026, before collecting the charts, the user's proposal after the comparison with their synthetic package: three variants under the same conditions, Python, scikit-learn, ExtraTrees) | not a signal: which method marks double and triple tops and bottoms that a person calls clear. Charts: the 126 stocks and ETFs (daily, Yahoo, cached 12/12/2026), the only charts CaSa searches now. Candidates: (C) every distinct double/triple pattern CaSa reports today (`func.chart_pattern` on 250 values, day by day; the first day it is reported, forming or breakout), without the patterns judged before (same stock, first point within 5 days); (M) days where the package model (synthetic training only) names a double/triple with probability at least 0.5 on one of six window lengths (40-200 days, every 10th day) while CaSa reports none on that stock within 10 days; one per stock and 20 days. Random sample (seed 2026): 200 C and 60 M, shuffled into sheets of four. Each chart shows the closing prices from 1.4 times the pattern's span before the day (C: from its first point, M: the window length; at least 60 days) up to the day, and the name of the claimed pattern - no points, no source, the same look for both. Question to the judges: is there a clear pattern of that name that ends at the right edge? clear / borderline / wrong. Judges: Claude all charts, blind (the key is written to a separate file and read only after judging); a second judge (the user or another AI) at least 60 random charts; where both judged and disagree, the chart counts as borderline. Split before any fitting: 150 charts to build (dev), 110 to test, in proportion to C and M. Variants: V1 CaSa's rules as today (C reported, M not). V2 ExtraTrees (500 trees, at least 5 cases per leaf) on the package's 100-value shape features plus the size (height in %, height / ATR14, days) and the trend before the window (return over the 60 days before, the window's start within the range of those 60 days); trained on the 4,000 synthetic charts and the dev charts (clear: their pattern, wrong: other, borderline left out; the dev charts weighted to as much as all synthetic ones together); it reports the claimed pattern when that is its most likely class with probability at least p. V3 CaSa plus an ExtraTrees filter trained on CaSa's dev charts (clear 1, wrong 0, borderline left out) with the shape, the size, the structure from CaSa's points (difference of the peaks, depth of each dip, distance of the peaks, how far each point stands out - all relative to the height) and the trend before; it keeps a pattern with a score of at least s. p and s: chosen on the dev charts by five-fold cross-validation as the highest value that keeps 90 % of the clear ones; below them the method says nothing (its way to decline). V3r CaSa plus two fixed rules without fitting: every pattern point stands out at least 0.3 times the height, and the trend-before rule over the pattern's own width (`pattern_review/func_with_A.py`). Added 14/12/2026 on the user's wish, before the download and before the key was opened: V2f as V2, but trained on FinChaPS-1D instead of the package (Mendeley Data, DOI 10.17632/h9nb3bdntg.1, CC BY 4.0; 271,180 synthetic closing-price series in nine classes; how its classes are made is not public in readable form): a random sample (seed 2026) of up to 4,000 series per FinChaPS class; DT = Double Top, IDT = Double Bottom, TT = Triple Top, ITT = Triple Bottom, the other five (single tops and bottoms, head and shoulders both ways, normal) = other; each series drawn as 100 values like the package (FinChaPS has 200 values per series and classes Double, Inverse Double, Triple, Inverse Triple, Single, Inverse Single, Head And Shoulder, Inverse Head And Shoulder, Other; series with a value of 0 or below - 537 of 271,180 - are left out, a height in % means nothing there); plus the dev charts weighted to as much as all FinChaPS ones together. For synthetic series (V2 and V2f) the trend-before features are left empty (they have no history) and the days are the number of values. Details fixed 14/12/2026 after both judgings, before the key was opened: labels = Claude's verdicts, on charts 1-60 merged with the second judge (the user with their other AI, their "Arbeitsurteil"; 60 % agreement, kappa 0.36, one chart clear against wrong) - 84 clear, 138 borderline, 38 wrong. Every model sees a chart as the judges saw it (from 1.4 times the span before the day, at least 60 days, up to the day); the trend before = the 60 days before that window; height / ATR14 is taken from closes only (the height over the mean absolute day-to-day change in the window, as synthetic series have no high and low); the package's train split are the synthetic charts of V2. Prominence (V3, V3r) = scipy's peak prominence of each peak of the pattern (each low of a bottom, from the negated prices) within the shown window, as the earlier analysis measured it for the tops; height = the distance between the mean of the peaks (lows) and the farthest neckline point; V3's structure features are exactly the registered ones (peak difference, smallest and largest dip, days from the first to the last peak and the shortest gap, smallest and mean prominence). p and s: from the out-of-fold scores of the clear dev charts (V2: the probability of the claimed pattern if it is the most likely class, else 0; V3: the filter's probability of clear), the highest value that keeps at least 90 % of them. "Share of clear ones" = clear / (clear + wrong) among the reports; the counts with borderline are shown too. Random daily windows (V2 rule): every 20th day of the 126 stocks, windows of 60, 80, 100, 140, 200 and 280 days ending on that day; a model reports a day when one window has a double or triple as its most likely class with probability at least p; CaSa reports a day when `func.chart_pattern` (250 values) gives a double or triple. | On the 110 test charts only, after all judging (4 trials: V2, V2f, V3, V3r; no returns). V3 and V3r count if on the C test charts they drop at least half of the wrong ones and at most one in ten of the clear ones; if both count, the simpler V3r. V2 counts if among the test charts it reports the share of clear ones is at least V1's, it reports more clear test charts than V1 (M included), and on random daily windows (every 20th day) it reports at most twice as often as CaSa. V2f counts by the same rule; if V2 and V2f both count, the one with more clear test charts (equal: the higher share of clear ones). Otherwise CaSa's rules stay. Borderline charts are shown, never counted as clear or wrong. Small numbers (about 25 wrong test charts): a pass is a reason to test again on new charts, not proof | `scratchpad/pattern_ml_test.py` (uses the user's package and scikit-learn outside CaSa's venv; not in the repo) |
| Review of all chart pattern rules for size errors (written down 14/12/2026, before running, user's wish after the Bitcoin triple top above: "check all other patterns very carefully for similar errors") | not a signal: wrong or unclear patterns. Rules of `func.chart_pattern` whose limit is not tied to the pattern's own size or to the chart, found by reading the code: (a) the head of a head and shoulders more than 3 % beyond the higher shoulder (percent, not the height), (b) no rule how far a shoulder stands out from the neckline, (c) the two troughs of a triple may differ by 0.6 times the height (the dip before point 3 may be shallow), (d) no rule on the spacing of the points (a point right after the one before), (e) crypto's average range from closing prices only (stocks: high and low), so a smaller yardstick, (f) a pattern whose first point is older than the 100 values of the chart (drawn cut off), (g) no minimum height compared with the price range of the chart. Data, each as live (`chart_pattern` on 250 daily or 450 hourly values, hour by hour or day by day): hourly 10 large cryptos (CoinGecko, 90 days, closes only as CaSa) and 30 stocks of `neutral` (Yahoo, 6 months as CaSa); daily the same 10 cryptos (Yahoo closes, since 2017) and the saved stricter events of 12/12 (stocks). Measured for every distinct pattern: (a) head beyond the higher shoulder / height, (b) each shoulder above the neckline / height, (c) each peak above its neighbouring troughs / height, (d) shortest leg / width in values, (e) for crypto the average range from Yahoo's hourly and daily high/low against the one from closes, and which patterns change with it, (f) share with the first point older than 99 values, (g) height / range of the 100 values shown | by eye, blind check of 24 charts not judged before: 8 hourly crypto, 8 hourly stocks, 8 daily crypto (half forming, half breakout where there are enough; random, fixed seed), drawn as CaSa's chart (the last 100 values up to the event, closes, pattern points and neckline), verdicts (clear / borderline / wrong with the reason) saved before the measurements of the charts are read. A rule is changed only when (1) wrong or borderline charts name it as the reason, (2) the new limit is a share of the pattern's height or width (the textbook's figure where it gives one) and (3) on the 16 blind charts of 12/12 and the clear ones of this check at most 1 clear chart drops out; otherwise the rule stays and is described. No returns (description, not a signal), so no trial | scratchpad scripts on `pattern_compare_events_strict.csv` and new downloads |
| RSI method by Lynch type (written down 12/12/2026, before running, user's wish) | the events of the RSI test above (no new run), split by the rough Lynch type of each stock as CaSa sets it today (`func.lynch_type` on `func.fetch_quality` of 12/12/2026: fast grower, stalwart, slow grower, cyclical, turnaround, asset play; "unclear" as its own group, ETFs left out). **Look-ahead:** the type of today is used for all 10 years; types from the growth of the last year or a loss today (fast/slow grower, stalwart, turnaround) change over time, only "cyclical" (sector and industry) is stable | decided on assets and neutral together (each stock once, duplicates dropped), described also per universe: a group counts only with at least 30 independent weekly clusters in each half with both methods (rule 6), otherwise described only. A type where one alarm is at least 1 point worse with Wilder in both halves is reported to the user; a different RSI per type is not planned (it would be fitted to the data). 28 trials (2 methods × 2 alarms × 7 groups) | `rsi_method.py lynch` |
| Data correction of 20/12/2026 (written down 20/12/2026, before running; the user's wish after the data-quality review) | not a new signal: the alarms again after two corrections of the data, (1) VROC5, the 5-day slope of the volume, relative to the mean volume of the five values instead of the start of its regression line (the old value turned its sign at a volume spike: [10, 10, 10, 10, 200] gave −543 %), which enters the score and with it Score>8 and Oversold; (2) Yahoo's filler rows dropped (open = high = low = close = the close before and volume 0 on a trading day, 33 days in 2025 for one DAX stock), which touches every alarm of the stocks that have them. Old code (v0.1.22) and new code on the same prices (the price files of 12/12/2026 of `assets`, `neutral` and `crypto`, no new download), otherwise exactly as `all_alerts.py` (walk forward day by day, func.alarm + func.filter, all alarms switched on, Positive-5 at 10 %, 20/60 days from the next open, baseline of the same asset, independent cases; no trades) | reported per alarm and universe: signals old and new, how many came, went or stayed, and the excess over the baseline after 60 days (independent cases, all and both halves) with the decision of rule 10, old and new. No trial and no choice between variants: the corrections are made because the old values were wrong, not because of a result. If a decision of rule 10 changes, it is reported to the user and no alarm setting changes without their word | `data_correction.py` |
| Crypto Fear & Greed (written down 20/12/2026, before running; step 5 of the review of the AI evaluation, the user's go of 20/12/2026) | is the Alternative.me Crypto Fear & Greed index more than background? Bitcoin (BTC-EUR, Yahoo daily bars of the price file of 12/12/2026) and the whole history of the index (`limit=0`, one call, saved in `backtests/results/`; daily since 01/02/2018, a few days missing). The value dated d is published at 00:00 UTC of d, when Bitcoin's bar d−1 closes: the signal row is bar d−1, bought at the open of bar d (rule 2a). Two variants, fixed: **V1 extreme fear** – the value falls below 20 (below 20 on d, at least 20 on the value before); **V2 recovery** – the value rises above 25 (above 25 on d, at most 25 before) after a value below 20 within the 30 days before d. Rise expected for both. 20/60 values (decision on 60, rules 3 and 10), 0.2 % costs, the baseline of Bitcoin in the same half (rule 4), independent cases and weekly clusters (rule 6), data report, DSR with 2 trials plus the ledger, random test (`common.judge`). In addition the **same market phase**: each independent case of 60 days also against the mean of the baseline days of the same half on which Bitcoin's close was on the same side of its 200-day average (the index is about half built from Bitcoin's own price, so fear comes mostly in falling markets) | Fear & Greed becomes more than background only when `common.judge` releases a variant (rule 10, DSR, random test, data) AND its excess over the same-phase days is at least 1 point in both halves; then it is reported to the user, nothing is built in without their word. Otherwise it stays background (prompt and Telegram line as they are). Expected before running: rule 6 needs 60 independent weeks (30 per half), but Bitcoin since 2018 has at most about 50 non-overlapping 60-day windows and only 19 separate phases below 20, so "too few independent cases – no conclusion" is likely whatever the returns; the returns are then only described | `fear_greed.py` |
| Analysis in the trading currency (written down 20/12/2026, before running; the user's question: the whole evaluation in the original currency and euro only in the last step?) | not a new signal: the alarms of the stocks computed on the prices in the currency of their exchange (USD, CHF, GBP ...: `PriceNative`, open, high and low with the day's factor) instead of the euro prices at each day's rate; the outcome stays in euro (the investor's return, with the currency): 20/60 days from the next open in euro, baseline of the same asset in euro. Price files of 12/12/2026 without filler rows, otherwise exactly as `data_correction.py`; its "new" events are the euro side and are reused (same code and prices), euro stocks give the same signals in both and are not run again. Crypto is not part of it (its price files have no trading currency) | reported per alarm and universe, for all stocks and for the non-euro ones only: signals, came / went / stayed, the excess over the baseline after 60 days (independent cases, all and both halves) and the decision of rule 10. The switch is made on principle (the price levels of the market, no exchange-rate noise in the analysis) and is held back only if the run shows it worse: for an alarm with at least 30 independent cases among the non-euro stocks the excess at least 1 point lower in both halves, or a decision of rule 10 from edge to no edge. 1 trial (ledger). Nothing changes in CaSa before the user's word | `currency_basis.py` |
| Analysis in the trading currency, second test on new data (written down 20/12/2026, before any price of these stocks was loaded; the user's wish after the first test was held back) | the same comparison as the first test (alarms on the euro prices at each day's rate vs. on the prices of the exchange, the outcome in euro both times, the same code of all alarms, 250-day history, 20/60 days from the next open), both sides computed here with today's code (`get_stock` without filler rows, VROC5 on the mean). New universe `fresh_fx` (`currency_basis.FRESH_FX`), only stocks outside the euro and in no universe of `backtests/` (not `assets`, `neutral` or `holdout`): the S&P 100 members not in `neutral` (42), 20 of the largest of the FTSE 100, 10 of the Nikkei 225, 5 of the TSX, 5 of the Hang Seng, 3 of the ASX, minus the stocks of assets.ini; 10 years of Yahoo. The hold-out stocks (rule 21) are not used: their non-euro part is 20 Swiss, 4 Swedish and 3 Danish stocks (the krone is tied to the euro), a weak test of the exchange rate, and they stay for final tests of alarms | reported per alarm as the first test (all stocks of `fresh_fx` are non-euro). The same rule as the first test: switched unless the run shows it worse - an alarm with at least 30 independent cases whose excess is at least 1 point lower in both halves, or a decision of rule 10 from edge to no edge. This run decides: no criterion hit = CaSa analyses stocks on the prices of their exchange (one rate, today's; position, profit and day change in euro at each day's rate; the chart in the exchange's currency, the euro in the legend, the user's wish); a criterion hit = CaSa stays in euro for good, no third variant of this question. The first test's result stays as reported. 1 trial | `currency_basis.py fresh` |
| Price slope and volume (written down 20/12/2026, before running; the user's idea: an unusually steep rise may be one big candle and a fake when the volume does not follow, a slow rise with rising volume a good sign) | CaSa's own ranks as in the score (`func.score_signals`: today's value among the last 100 values, signal -3..+3 at 10/20/30 % and 70/80/90 %), from the prices up to the day (`calc_indicator_fuctions` on the price file: ROC5 = 5-day regression slope of the price, VROC5 = the same of the volume against its mean); an event on the first day the condition holds (not on the day before). Three variants, fixed: **F** steep rise, falling volume: ROC5 > 0, ROC5 signal +3, VROC5 signal <= -1, fall expected (a warning, like CaSa's "possible fake-out"); **C** steep rise, rising volume: ROC5 > 0, ROC5 signal +3, VROC5 signal >= +1, rise expected; **S** slow rise, rising volume: ROC5 > 0, ROC5 signal 0 or +1, VROC5 signal >= +2, rise expected. 20/60 days from the next open, baseline of the same asset, independent cases (rules 2a-6); universes `assets` and `neutral` decide, `crypto` described only; price files of the day (`load_prices` v3) with a data report (`common.data_report`). 3 trials, DSR with all trials of the ledger (`trials_total`). Before the results: a check that the vectorised ranks equal `func.score_signals` on 200 random days | rule 10 on 60 days and the release (DSR, random test, data); F counts only with a real fall (avg % above 0 in its direction), like CaSa's other warnings. A variant that is released in both universes becomes one sentence in the message (the score stays unchanged); otherwise the idea goes to the list without an edge | `slope_volume.py` |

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
