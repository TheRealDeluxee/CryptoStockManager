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
   Since 20/12/2026 (external review, H2; `common.outside_windows`) the baseline leaves out the days from each
   event of the test on that asset up to one horizon after it, so a real edge does not raise its own baseline
   (a very frequent signal with fewer than 250 days left keeps all days). Next to it, for information only, the
   market figure of the event study (`market excess %`, `market t`; since 21/12/2026 a condition of the release,
   see "The market figure as a condition of the release"): the result minus the mean of all assets of
   the universe bought the same day.
   The days *before* an event stay in the baseline: leaving them out uses the future (tried on 21/12/2026,
   see "The release counts the overlap" below).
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
     not chosen by today's performance of the single stock, but it is today's index list: companies that are
     large now survived and mostly rose, so dips in them recovered more often than dips will in future members
     (survivorship; it favours "buy after a low", see "Limits of the method").
   An idea should work in both.
8. **Costs:** 0.2 % for buying and selling together, deducted from the signal's return. It covers fees and the
   normal spread, not worse fills in hectic markets (shared rules below, point 10).
9. **Several variants of one idea:** report all of them, not only the best; with many variants the best one is
   likely luck – only a variant that holds in both halves and both universes counts. Count every variant ever
   tried for an idea (also earlier ones) as a trial and correct for it:
   - **Deflated Sharpe ratio** (Bailey & López de Prado 2014, `common.deflated_sharpe`): the probability that
     the chosen variant beats what the best of N variants reaches by luck, corrected for the number of periods,
     skewness and fat tails. At least **0.95** counts as an edge. (Their example: a Sharpe ratio of 2.5 after
     100 trials is only 0.90 – no discovery.) The spread of the Sharpe ratios that luck alone gives is, since
     20/12/2026, the spread under "no edge": 1 / (number of periods) (Bailey & López de Prado; Harvey,
     Liu & Zhu correct for the number of tests too, but end at a lower hurdle of about t 3). Before, it was the spread over the variants of the running test: an external review
     showed with synthetic prices that a strong variant then raises its own hurdle to about its own Sharpe ratio
     (a built-in edge of 6 points in 60 days passed in 2 of 12 runs), and a test with one variant was not
     corrected at all. With about 180 trials the hurdle now is a t-value of about 4.4 of the weekly series.
   - **Probability of backtest overfitting** (Bailey, Borwein, López de Prado & Zhu, `common.pbo`, CSCV with 16
     blocks) when the variants are versions of one idea (base breakout: 3 signals; rankings: 6), on the monthly
     excess of each variant: share of cases where the best variant of one half of the
     data is below the median in the other half. Up to **0.05** fine, from 0.5 the choice is no better than chance.
   - **Trial ledger** (since 10/12/2026, [`backtests/trials.csv`](../../backtests/trials.csv),
     `common.trials_total`): every test that was run gets a line with its number of trials (estimated where the
     script is lost, marked as such). A new test uses its own variants **plus all trials of the ledger** as N for
     the deflated Sharpe ratio, not only those of its idea: ideas from books or the strategy were already chosen
     by someone, and the same ten years of prices are used again and again (Aronson 2007, ch. 6 and 9). The
     hurdle grows only slowly with N, but it is high: with ten years of prices an edge of 1-3 points cannot pass
     it ("Limits of the method" below). Tests frozen before keep their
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
    Sharpe ratio of the weekly excess series is at least 0.95 (number of trials as planned, Sharpe variance
    under "no edge", rule 9; since 21/12/2026 the weeks counted with their overlap,
    `common.effective_weeks`) **and**, where computed, the PBO is at most 0.05 **and**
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
18c. **The order of the signals of one day is random** (`common.portfolio_orders`; since 22/12/2026, for every
    depot test run from that day on, not for earlier results). The depot of rule 18b gave a free part to the
    signal that stood first in the list of the universe (DAX before US). With more signals than free parts
    - in the dip test about half of the signals were skipped - the order of the list decided what was bought:
    the same trades in 100 random orders moved the result by 3 to 6 points a year (recomputed 22/12/2026 on
    the saved trades of `dip_vs_trend.py`; the price file of that run is gone, so only the size of the spread
    counts, not the figures). The rule: 100 orders with the fixed seed 1; **the depot hurdle (shared rules
    point 7) uses the middle run** (the median of % per year, with the largest fall of that run); the 5 % and
    95 % points and the result of the list order are printed next to it. No earlier "not released" becomes a
    release by this rule: every such test also failed rule 9 or rule 10. Since 24/12/2026 the older scripts with
    a depot (`dip_vs_trend.py`, `all_alerts.py`, `base_breakout.py`, `earnings_drift.py`) use it too, so a new run
    of them follows this rule; their written results were not computed again. A test keeps `common.portfolio` (the
    order of the list) out of the scripts.
18d. **Two extra lines per trade test** (`common.extra_lines`, `break_even_costs`, `later_entry`; since
    22/12/2026, description only, no rule decides on them and they are no variants): the costs per trade at
    which the average return is zero, and the average return when the purchase comes one day later (the
    open of the second day after the signal, same stop and exit; kept per trade as `later_ret`). Not shown: the highest value a trade
    reached on its way (`best`, in the trade files) - it invites trying new exits.
20. **Expectations:** cases per month and average holding days, so it is clear in advance how often the alarm
    would come and how long the money is tied up.

21. **Final test on data nobody has looked at** (`common.holdout_universe`): an idea that passes rule 10 on
    `assets` and `neutral` is run once, with exactly the same settings, on `holdout` – about 80 large European
    stocks outside Germany (France, Switzerland, Netherlands, Spain, Italy, the Nordics; `common.HOLDOUT`), not
    used by any test before 01/12/2026. Each test may use it only once: the use is written to
    `backtests/holdout_log.csv` before any price is loaded, a second run stops. Its result is final, also when
    it is bad – no new variant afterwards on the same data. After that, only the future is new data: an alarm
    built in is followed in the alarm journal (`alarm_journal.csv`) from the day it starts.

22. **First look: the same figure on coin-flip prices** (since 23/12/2026, before a new figure, signal or public
    script gets a test of its own). The real days keep their order, size, high-low range and volume, but a coin
    decides whether each day goes up or down (the day mirrored around the asset's average daily change). The figure
    is counted on both: how often it comes, how long it lasts, how often it changes, and on how many days it says
    the same as a figure CaSa already has. Counts only, no return after a signal, so no trial. If it looks the same
    on both, it describes chance and gets no backtest without another reason, written down first. That is a filter,
    no proof: equal counts do not rule out an edge, and a difference shows none - only rule 10 decides that.

23. **A comparison inside a state that the price itself makes: the same day, and first on prices without memory**
    (since 25/12/2026). A phase, a trend, a zone or a drawdown lasts as long as the price allows: a fall that goes on adds
    days to "falling", a quick recovery ends it. The mean over a stock's days in such a state (comparison B of the phase
    test) is therefore not what a day chosen that evening can expect, and the mean over the stock's whole period (rule 4)
    is tilted the other way for a stock that fell. Found on 25/12/2026: on coin-flip prices up signals in a falling phase
    stood half a point to a point below B (four worlds; means of the candidates 1, 2, 3 and 5 of the phase test: -0.52, -0.87, -0.65, -1.36), and on random walks (`phase_signals_toy.py`, 300 worlds, a state made
    by the price) B read -0.06 to -0.34 points and A +0.18 to +0.29 where zero is right. For a signal inside such a state
    the comparison is the other stocks in the same state on the same day (`phase_signals_judge.same_day`: at least five,
    each as the difference to its own A; -0.01 to -0.11 in the toy, -0.11, -0.52, -0.31, +0.07 on the coin-flip prices: smaller, not zero,
    because A is still in it), and the planned comparison is counted on coin-flip prices or on the toy before a real result
    is read: what it shows there is its own tilt.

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
- Aronson: "Evidence-Based Technical Analysis" (2006), chapters 6 and 9 (data-mining bias, Monte Carlo
  permutation) – read 10/12/2026 (decisions.md)
- Newey & West (1987): a standard error that allows for autocorrelation (`common.overlap_t`) – the formula is
  textbook knowledge, the paper itself was not read
- Sullivan, Timmermann & White (1999) and Bajgrowicz & Scaillet (2012), read in part on 20/12/2026 (project
  review): about 7,800 rules of moving averages, filters, breakouts and support/resistance on the Dow Jones have
  no edge out of sample after 1986 once the search is corrected for; the best rules could not have been chosen
  in advance. The expected result for CaSa's signal family is therefore "no edge"

## Limits of the method

Written on 20/12/2026 after the project review (an independent recalculation on the saved events of
`rejudge_alarms.py`; private report). None of this changes a rule or a decision; it says how to read "no edge".

- **"No edge" means "no large edge", not "proved zero".** With about 180 trials the release needs a t value of
  about 4.4 of the weekly series. With the weekly spread of the eight alarms that is a mean excess of roughly
  2-5 points in `neutral` and 4-7 points in `assets` after 60 days. The line `needed for DSR 0.95` of every table
  shows it since 20/12/2026; for the eight alarms, judged with their planned 24 trials (a t value of about 3.6),
  it says 1.7-3.8 points in `neutral` and 3.0-6.2 in `assets`, against a measured −1.5 to +1.4 and −2.1 to +2.0. A true edge of 2 points passes both universes in fewer than 1 of 1,000 cases, one of
  3 points in about 1 of 100. `power_check.py` is a best case: independent cases, about 600 per kind, one
  universe, no random test.
- **The measured values are at zero anyway.** The mean 60-day excess of the eight alarms is +0.4 points in
  `assets` and −0.1 in `neutral`; no alarm reaches |t| 3; the largest value (Cross-EMA Buy) points the wrong way.
  A lower hurdle would release nothing either.
- **The hurdle is stricter than its source asks.** Bailey & López de Prado count *independent* trials; the trials
  of the ledger share the same prices and similar rules, and the ledger also holds method comparisons and
  subgroup rows. The 180 are an upper bound. A family-wise 5 % level for 180 independent tests would be about
  t 3.5. Kept as it is: nothing measured is near either figure.
- **The weekly t is too high.** Neighbouring weeks share most of a 60-day window. `t overlap` (information,
  since 20/12/2026) allows for it and is the figure to read.
- **The baseline of the same asset does not remove the market.** Signals bunch in sell-offs and rallies; the
  column `market excess %` shows what is left against the other assets bought the same day. The one "economic
  edge" of rule 10, the 100-day low, is +0.3 points there (t 0.5): timing of the market after a few sell-offs,
  in a list of survivors, not a signal of the stock.
- **Warnings are judged as trades.** Rule 10 asks a sell signal for a fall after costs (`avg %` above 0), in
  stocks that rise about 5 % in 60 days on average. A warning that only says "more risk than usual" cannot pass
  it; that would need its own rule (deeper lowest point or higher volatility than the baseline), written down
  before it is run.
- **Every week counts the same**, with one case or fifty. That guards against one crash week, and adds noise.
- **The literature expects this result** (sources above): rules of this family on daily prices of large stocks
  have had no edge out of sample since the 1980s. The better documented effects (12-month momentum, 52-week
  high, quality) belong to baskets of hundreds of stocks over months and cannot be shown on ten years of Yahoo
  prices of 50-100 survivors either (the ranking test of 01/12/2026 had 35 quarters).

What follows from it (the review's advice, the user decides): no further search for a return edge in signals on
one asset's daily prices - each new trial raises the hurdle and the power stays near zero. Alarms can be judged
by what they can show instead: how rare they are, whether risk is higher after a warning, whether they serve the
user's own plan.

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
| 21/12/2026 | The internal score without the second ROC5 term (range -15..+15, the user's word; decisions.md) | **not tested**: every result above this row used the sum with ROC5 counted twice | – |
| 23/12/2026 | What stands before a rise (the user's question: which conditions of the technical figures, in which ranges, come most often before a rise; with ratios, combinations and new approaches); 32 figures in five ranges, 160 conditions, 9,170 pairs, sets of three, a weighted model, learning trees, similar days; searched to 2021, checked once from 2022; 18 trials, 208 with the ledger before the next row (`before_a_rise.py`, rule below) | `neutral` 102 stocks, 107 other stocks, crypto 6 and ETFs 12 described; weekly days 12/2017-09/2026 | **no condition, no combination and no model holds; CaSa shows no frequency.** The best in the search part shrank to 3-5 points more rises than usual: best set of three (weak 12 months, way down, volatility 35 % and more) 85 % rises against 53 % usual in the search part, later 53 % against 50 % (same stocks) and 57 % against 51 % (others); model +15.8 → +3.5 / +3.9 points, trees +15.4 → +2.4 / +0.9, similar days +11.3 → +2.4 / +3.7. Nearest to the rule: fallen over 20 and 60 days with little volume on rising days, +19.2 → +4.8 / +7.9, range over quarters -10 to +18. Most of the search result was one event (the recovery of 2020): against the other stocks of the same week the conditions were only 0-6 points better. By luck alone the best single condition is as good in 24 % of the shifted draws, the best pair in 26 %. **The rest is mostly built in:** with the trading days in random order (200 draws, one-off script) the conditions "after a fall" show +2.1 to +2.8 points as well, because a low price is measured against the mean of its own later course; the real +4.4 to +6.3 lie inside or at the edge of what this order gives (90 %: up to +4.9 to +6.5). **Before large rises** (+20 %) volatility of 35 % and more stands 2.1 times as often as usual - before large falls 1.6 times: it announces a large move, not its direction |
| 23/12/2026 | RSI14 crosses 60 or 40 with the EMA20 (a public TradingView indicator the user asked about); 2 trials, judged with 192 (`rsi_cross.py`, rule below) | assets 45, neutral 102; 10 years | **no edge in either direction** (rule 10, DSR <= 0.02). Up: 60-day excess -0.8 points in `assets`, -1.2 in `neutral` (rises 58 % against 65 % and 56 % against 60 % usual); down: -0.8 / +0.5. **The EMA20 filter left out 0 of 26,953 crosses:** a RSI14 above 50 is the same statement as a price above the EMA27 (Wilder's average has the weight 1/14 = 2 / (27 + 1); checked on 66,717 days, no exception), so at 60 the price is above the EMA20 anyway. Two conditions, one piece of information |
| 23/12/2026 | Three public TradingView scripts checked at the user's request (counts only, no purchase, no trial, one-off scripts not kept) | `neutral` and `fresh_fx`, 183 stocks, 10 years; synthetic series | **Hurst exponent (rescaled range, 100 days):** the snippet adds the same return in every step of its loop (the index `[i]` is missing), so it shows only how large today's move is (rank correlation 0.99) and reads "trending" on 89 % of pure chance. Repaired it says nothing about these stocks either: 4,533 separate windows, mean 0.492 against 0.491 with the same days in random order, above 0.55 on 11.2 % against 11.4 %, and no relation to the next window (-0.02). **Volume-weighted price zone (20 days):** the formula is right, but the place in the band is that of the Bollinger Bands (correlation 0.99, the same answer on 97 % of the days). **Swing leg statistics (a leg ends after 3 ATR back):** the "typical" and "strong" legs come from the rule itself: median 5.15 ATR and P75 7.37 in real prices, 5.10 and 7.32 when a coin decides the direction of every day, 5.08 and 7.16 in theory (3 x (1 + ln 2), 3 x (1 + ln 4)). A leg that has reached its typical size goes on as far as a new one (2.2 ATR), its size says nothing about the next (-0.01), and the turn is known 6 days late, with 57 % of the leg given back |
| 23/12/2026 | Four public TradingView scripts checked at the user's request (counts only, no purchase, no trial, one-off scripts not kept; the first look of rule 22, then 60 random hits drawn alike and judged by Claude before the source was read) | `neutral`, 102 stocks, 1,011 years of daily prices; coin-flip prices in eight draws; scripts 1 and 3 rebuilt in a simplified form (the original of 1 ran for one stock only, there the rebuild found another shape) | **nothing is built** (real / mean of the coin). **1. Auto Chart Patterns (Trendoscope), triangles, wedges, channels:** 2,892 / 2,866 shapes; as a drawing good: 10 clear, 2 borderline, 0 wrong of 12 - partly built in, the lines run through the turning points. The user keeps it as an idea in the roadmap only; the code is CC BY-NC-SA 4.0 and must not be copied. **2. Double Top, Double Bottom & Head and Shoulders (ArionSoteTrader):** faulty, it compares the prices ten days after the turning points: never a double top or bottom, a "head and shoulders" at every second turning point; 0 / 2 / 6 of 8 (CaSa's head and shoulders 4 / 3 / 1 of 8, doubles and triples 4 / 4 / 0). **3. Wyckoff Range Engine (WillyAlgoTrader):** 478 / 388 ranges, but the target is reached before the middle line in 40 / 41 %; as a range 2 / 3 / 7 of 12, CaSa's sideways phase 7 / 5 / 0. **4. Anchored VWAP:** the price is on the same side as the plain average since the same day (low or high of 250 days) on 97-98 % of the days |
| 23/12/2026 | Five public TradingView scripts by QuantAlgo checked at the user's request (counts only, no purchase, no trial, one-off script not kept; the first look of rule 22) | `neutral`, 102 stocks, 913 years of daily prices (price file of 20/12/2026), against the same days with a coin for the direction; default settings, rebuilt in Python in a simplified form; no crypto, no hourly prices | **nothing differs from the coin, nothing is built** (real / coin). **Auto Range Detector:** 3.9 / 3.8 new ranges a year, 37 / 35 % of the days in a range, 64 / 63 % of the breaks closed back inside within 10 days (a range that was revived can count several times). **CUSUM Drift Trend:** 6.2 / 6.2 changes a year (EMA 12/26: 8.7 / 8.5), the same side as EMA 12/26 on 80 % of the days: calmer, not better. **Volume Clock Trend:** the same state with and without volume on 95 % of the days, as EMA 12/26 on 92 %; 9.1 / 8.9 changes a year. **Value Zone Trend:** the same state with and without volume on 90 % of the days, 8.6 / 8.5 changes a year; its buying and selling volume is only estimated from the place of the close in the day's range. **Swing Leg Statistics:** see the row above. The code is CC BY-NC-SA 4.0 and must not be copied into CaSa (GPL-3) |
| 23/12/2026 | What a trend turn looks like, real and failed (the user's question: a steady rise supported by volume?); decision day = first close 10 % above the low of a downtrend of 20 %, real = +25 % before a new low; 7 marks known on that day, the user's idea also as a purchase; 8 trials, 190 with the ledger (`trend_turns.py`, rule below) | assets 45 stocks, neutral 102; 10 years (price files of 20/12/2026) | **no mark tells real from failed turns, nothing is built.** 641 / 1,096 decision days (12 / 25 open), real 57 % / 56 % (a random price with 2 % a day: 48 %; stocks that rose and survived do better). Share of real turns with minus without the mark, `assets` / `neutral`, in points (99.3 % range about ±8 to ±16): steady and with volume (the user's idea) +2.7 / −0.9; steady rise −2.8 / −9.2; volume above usual +6.7 / +5.0; more volume on rising days −2.0 / −0.1; selling climax +2.6 / +2.2; RSI divergence +7.8 / −0.1; rising 200-day average −2.9 / −2.6. Every range holds 0. The user's idea bought at the next open: 60-day excess −2.6 / −0.8 points, rule 10 no edge, DSR 0.00, random test p 0.84 / 0.75. **Described** (hindsight, both lists together, 813 real and 630 failed): the volume peaks at the low (about 1.45 times usual, real and failed alike), is back to usual after about two weeks and slightly below it from the fifth week of a real turn on; in 38 % of the real turns (43 % of the failed) the 20 days after the low had more volume than the 20 days before. The start is a jump, not a steady rise: +10 % after a median of 5 to 8 days, about half of it on one day; the median real turn is +8 % after 5 days, +16 % after 20, +22 % after 40. Cross-EMA Buy comes 16 days after the low (15 to 19 % above it), the 200-day average is crossed after 22 to 30 days (20 % above). Only 11 to 13 % of the real turns came back to within 3 % of the low. The volume figures of the later weeks and the shares of days were not named in the rule; they decide nothing | `trend_turns.py` |
| 23/12/2026 | How often each value of Chart Activity comes (-15 to +15; counts only, no return, no trial; the first counts were made before this row was written; `chart_activity.py`) | 127 stocks, 13 ETFs, 6 crypto; 330,352 days | 0 on 19.6 % of the days; +1/+2 20.3 %, -1/-2 20.1 %; +3/+4 13.8 %, -3/-4 12.7 %; +5/+6 5.2 %, -5/-6 4.3 %; +7 to +9 2.1 %, -7 to -9 1.7 %; +10 and more 0.2 %, -10 and less 0.1 %; seen from -12 to +13. Stocks and ETFs alike, crypto leans high (+7 and more 4.2 %, -7 and less 0.7 %). +7 and more: 3.2 times a year per asset, mostly for one day. At +5 and more the 5-day line falls on 24 % of the days. 300 random days equal to the program |
| 23/12/2026 | What stands behind a high chart score (the user's question after an internal score of +2 with 9 of 10; counts only, no return, no trial, one-off script not kept) | 128 stocks of both lists, 247,315 days | the chart score is 8 to 10 on 40 % of the days (equal totals count in full). Of these days the internal score is at most +2 on 53 % and at most 0 on 24 %, the 5-day line falls on 37 %. Figures and rank over 250 days: 49 %, 21 %, 37 %. Ranked among the other stocks of the same day instead: 46 %, 13 %, 38 % (on 62 weak market days 57 % of the "high" ones stood at 0 or less). A longer window or a comparison with other stocks changes little: every rank has a best third. Equal totals left out and "above" / "below" from 70 days on (built the same day): above 25 % of the days (internal score at most +2 on 37 %, at most 0 on 9 %, 5-day line falling on 33 %), usual 50 %, below 24 %; an internal score of exactly +2 is usual on 58 % and above on 41 % of its days | – |
| 22/12/2026 | Comparison window of the score: 100 days (A), five years (D), five years of the same phase (E), 0.2 A + 0.3 D + 0.5 E (G); rise above the limit and oversold with a turn; 8 trials, 182 with the ledger (`score_window.py`, rule below) | **no window released, nothing changes.** 60-day excess over the baseline, independent cases, `assets` / `neutral`: rise A +2.9 / +0.2, D +2.2 / +1.6, E +3.0 / +1.0, G +1.9 / +0.8; oversold A +0.4 / +0.9, D +0.8 / +0.9, E −2.0 / +0.5, G −0.4 / +0.3; DSR at most 0.12 (needed 0.95), no signal passes rule 10 in both lists, the market excess is below 1 point or negative in a half everywhere. The same-phase window is not better for the anti-cyclical signal (oversold): it is the worst of the four in `assets`. Limits by count: D 5 / −6, E 4 / −6, G 5 / −5. Information: phases in the stocks 55 % bullish, 30 % bearish, 16 % transition; median RSI 55 / 47 / 50 (the proposal's example said 57 / 38 / 49: the phases differ far less); the RSI points of A and E differ on 44 % of the days, never with opposite signs; the rank correlation of every score with the return of the next 60 days is slightly negative (A −0.08, D −0.05, E −0.05, G −0.05). Crypto: too few independent cases | no edge: do not offer another comparison window (250 days, three years, phases) as a signal |
| 21/12/2026 | Limit of Score>8 for the score without the second ROC5 term (`score_limit.py`, counts only, no return, no trial; rule below) | signal days in the stocks (147 assets, 279,571 days): old score above 8: 3,621; new score above 5: 5,878, above 6: 3,458, above 7: 2,017, above 8: 1,013 (72 % fewer). **Nearest: limit 6** (64 % of its signal days were old signal days too); the same in each list alone (assets 1,432 against 1,376, neutral 2,814 against 2,674) and in crypto (315 against 341). Information for Oversold: days with a score at or below -8, old 8,950; new at or below -6: 10,033, -7: 5,069, -8: 2,908 | limits 6 and -6 since 22/12/2026 (the user's yes; decisions.md) |
| 21/12/2026 | Volume without a price direction (the score no longer counts heavy volume next to a neutral price signal as a rise; released in 0.1.34 before this result, as registered: kept whatever comes out): all alarms with the score of v0.1.33 and the corrected score on the same prices; no trial | assets 45, neutral 102, crypto 6; 10 years (price files of 20/12/2026) | **nothing released before or after.** Only the two alarms built on the score moved. Score>8: about 11-13 % fewer signals (assets 1,568 → 1,398: 210 went, 40 came; neutral 3,098 → 2,711: 490 went, 103 came; crypto 334 → 314). Oversold: 3-4 % more (assets 1,093 → 1,132, neutral 2,970 → 3,057, crypto +1), because the score is lower on these days. Excess over the baseline after 60 days (independent cases): Score>8 assets +0.29 → +0.55 points (halves −0.09/−0.16 → −0.53/+1.02), neutral −0.25 → −0.45, crypto +12.5 → +7.2 (first half +12.1 → −3.7; its decision text changed from "no data report" to "rule 10: no edge"); Oversold assets +0.32 → +0.40, neutral −0.05 → −0.18. DSR at most 0.14. The correction neither found nor lost an edge: the signals stay information | `volume_correction.py` |
| 20/12/2026 | Crypto Fear & Greed (Alternative.me): V1 the index falls below 20, V2 it rises above 25 after a value below 20 within 30 days; bought at the open after the publication; 2 trials | Bitcoin (BTC-EUR), 02/2018-12/2026 (3,241 index values, 4 days missing; 68 falls below 20, 86 recoveries) | **stays background, no conclusion** (rule 6: 20 and 19 independent weeks of the 60 needed; DSR 0.00 with 166 trials; random test p 0.99). Described, 60 days: V1 −1.6 % against +8.1 % on an average Bitcoin day (excess −11.5 / −9.0 points in the halves), V2 −3.5 % (−20.3 / −3.6); against days of the same market phase (close below or above the 200-day average; 15 of 20 and 14 of 19 cases in falling markets) still −8.5 and −10.5 points. 20 days: V2 +1.6 points (65 % right against 52 %), V1 −1.6. The index crosses 20 often: a single value below 20 is no rare event | `fear_greed.py` |
| 20/12/2026 | Analysis in the trading currency: the alarms of the stocks quoted outside the euro on the prices of their exchange instead of the euro prices at each day's rate, the outcome in euro both times; 1 trial | assets 43 stocks (32 outside the euro), neutral 102 (60); 10 years (price files of 12/12/2026) | **held back by the rule written down before**: one decision of rule 10 went from edge to no edge (100-day low, neutral, non-euro stocks: excess 1.19 / 1.74 points in the two halves in euro, 0.53 / 2.87 in the trading currency), the opposite in assets (100-day low: no edge to edge). No alarm with at least 1 point less in both halves; the excess over all cases was higher in 11 of the 16 non-euro rows (e.g. Cross-EMA Buy -2.84 to -1.58 points in assets, Positive-5 -1.92 to -0.60 in neutral), lower e.g. for Cross-EMA Sell (1.22 to 0.12 in assets; the excess of a sell alarm is signed, lower is worse); no alarm released either way (DSR < 0.95). CaSa stays in euro at each day's rate; the code of the switch is kept locally, not in CaSa | `currency_basis.py` |
| 20/12/2026 | Analysis in the trading currency, second test on new data (registered after the first was held back, the user's wish); 1 trial | `fresh_fx`: 81 stocks outside the euro in no other universe (US, UK, Japan, Canada, Hong Kong, Australia; one without 10 years of Yahoo data left out), 10 years, both sides with today's code | **no criterion hit, switched**: no alarm with at least 1 point less in both halves (closest: Oversold -0.90 / -0.05, Cross-EMA Buy -0.75 / -0.52), no decision of rule 10 changed (no edge on either side for every alarm). The excess over all cases was higher for 4 alarms, lower for 3, the same for 1 (from -0.62 points for Cross-EMA Buy to +0.53 for Positive-5): no measurable difference either way, so the switch is made on principle as written down. Since 20/12/2026 CaSa analyses stocks on the prices of their exchange | `currency_basis.py fresh` |
| 20/12/2026 | Price slope and volume (the user's idea: a steep rise without volume may be a fake, a slow rise with rising volume a good sign); 3 trials: F steep rise, falling volume (fall expected), C steep rise, rising volume, S slow rise, rising volume - CaSa's own ranks of ROC5 and VROC5 among 100 values (checked against `func.score_signals` on 200 random days per universe: 0 differences) | assets 45 stocks, neutral 102, crypto 6 (described only); 10 years (price files of the day, data report passed) | **no edge in any variant** (rule 10, DSR <= 0.01 with 171 trials, random test p >= 0.6). Excess over the baseline after 60 days, independent cases, first / second half: F assets -0.2 / +0.9 points, neutral -0.1 / +0.4 - after a steep rise with falling volume the stocks rose about as much as on an average day (+5.9 % vs. +5.8 % in 60 days in assets), so no sign of a fake; C assets -1.7 / -0.8, neutral -0.8 / -1.0; S assets -1.8 / -0.9, neutral -1.1 / -0.4 - rising volume did not help, if anything slightly worse than an average day (t about -1.5, not significant). After 20 days the same picture (all within +-0.5 points). Crypto (described, too few weeks for F): C +7.2 / +0.9, F +4.2 / +0.6 (after a steep rise with falling volume the coins rose 11 % vs. 18 % on average days), S -10.0 / -1.5 | `slope_volume.py` |
| 20/12/2026 | Base at support, break of resistance (registered 01/12/2026, 12 trials; run then, but its result was never written down - run again with today's code and data, the signals unchanged; a fix for an empty 52-week window at the first possible day) | assets 45 stocks, neutral 102; 10 years (price files of the day, data report passed) | **no edge** (rule 10; DSR <= 0.16 with 12 trials, PBO 0.99 / 0.83, random test p >= 0.56). Excess over the baseline after 60 days, independent cases, first / second half: base+break assets -3.2 / +1.0 points (96 signals, 73 weeks), neutral -0.4 / -1.1 (224, 143); break only assets +0.2 / -2.1, neutral -0.3 / -1.6; base+break near the 52-week high too few weeks (24 / 44). As trades (described): A (stop below S1, sold at the next resistance) right 77-78 %, +2.1 % / +1.5 % per trade, held about 20 days; C (60 days) +4.8 % / +3.2 % - an average day of the same stocks brought +5.7 % / +3.0 % in 60 days. The close above resistance after a base, the entry rule of many strategies (and of the user's), is not better than buying on any day | `base_breakout.py` |
| 20/12/2026 | 52-week high and momentum as a ranking (registered 01/12/2026, 8 trials; run then, its result written down only now after finding M5 of the external review - judged from the saved monthly results `rank_52w_momentum_*.csv` as the script does, with the repaired DSR; nothing run again) | assets, neutral; 11-12/2017 to 08/2026, 35-36 independent 3-month periods | **no edge** (rule 10 for all three rankings in both universes; DSR at most 0.32, PBO 0.11 / 0.19). Best third minus all per 3 months, independent periods, first / second half: 52-week high -1.4 / -2.2 (assets), +0.4 / -0.2 (neutral); momentum 12-1 -0.7 / +3.1 and -0.4 / +1.6; both -0.7 / +0.3 and +0.1 / +0.4. Momentum worked only in the second half | `rank_52w_momentum.py` |
| 20/12/2026 | Earnings drift after a surprise of at least 5 % (registered 01/12/2026, 6 trials; run then, its result written down only now after finding M5 - read from the saved output `run_earnings.txt`, nothing run again) | assets, neutral; Yahoo's earnings dates reach back only a few years, so the first half has 8-50 independent cases | **no conclusion, no edge in the second half** (rule 10: too few independent cases in the first half; DSR at most 0.44). Excess over the baseline after 60 days, independent cases, second half: positive surprise -0.5 (assets) and -0.4 points (neutral), negative surprise (sell direction) +1.7 (t 1.1) and +0.2 | `earnings_drift.py` |
| 20/12/2026 | Phase strip in the chart (rules written down before running, the user's idea; display only); no trial (no returns) | `neutral` 102 and `assets` 45 stocks, 3 stretches of 61 trading days each within the last 3 years (158,760 day pairs over the 6 variants); blind eye check of 30 `neutral` charts | **not stable enough, not built**: all 6 variants fail. (a) 3.7-4.3 % of the shown days change their label from one day to the next (rule at most 3 %), (b) on 7-10 % of the days more than a fifth of the strip changes (at most 5 %), (c) the newest day's label changes 3.6-4.8 times in 60 days (at most 2); (d) 2.3-2.8 pieces per chart passes. Eye check (Claude's phases, written blind before any strip): 68-72 % of the days agree (penalty 20, length 15 best, 20 of 30 charts at least 70 %). Seen in real charts with the strip: a piece cut by the left edge keeps the label of its older part ("rising +1 %" over a flat start), a boundary can sit before a peak instead of at it, a dip shorter than the minimum length is swallowed by the trend around it | `phase_strip.py` |
| 20/12/2026 | Phase strip, round 2 (rules written down before running, after round 1 and the user's verdict "sideways and then rising, without the many changes"): coarser, boundaries at the nearest high or low, the left piece labelled from its shown days, the newest label held back (6 of the last 20 splits); no trial (no returns) | the same stocks and stretches as round 1; eye check on 30 new `neutral` charts (seed 3) in the user's coarse style; the user's two examples | **again not stable enough, not built**: (c) the newest label now changes 1.6-2.1 times in 60 days (passes from penalty 70), but (a) 3.3-4.1 % of the shown days still change from one day to the next and (b) on 6-8 % of the days more than a fifth of the strip changes. A look at where (penalty 45, length 25, 40 stocks): about three quarters of the changed days are whole stretches that change their label, spread evenly over the strip, not boundaries moving by a few days - the best split over a 250-day window that moves by one day is recomputed every day and can turn out differently. Eye check 69-75 %. The user's two examples: only penalty 45, length 25 shows both as described (falling until 28/09, then sideways; sideways until 01/10, then rising); its agreement 74 %. Cost of the coarser split: a fresh move needs about a month before it gets its own box (a stock up 20 % in the last three weeks still shows one sideways box) | `phase_strip.py` (round 2) |
| 20/12/2026 | Phase strip, round 3 (rules written down before running, after round 2 and the user's verdict on a third sample chart "rising and then falling"): a new method that works day by day from the swings of the closes (rising: a chain of higher lows that moved T ATR; it ends when its latest low breaks, after a fall of T ATR from its high or after S days without progress); no trial (no returns) | the same universes and seed (the stretches start at day 350 or later); eye check on 30 new `neutral` charts (seed 4); the user's three examples | **stable for the first time, but the eye check misses its bar: not built**: (a) 1.7-1.9 % of the shown days change from one day to the next (round 2: 3.3-4.1 %), (b) on 2.9-3.9 % of the days more than a fifth of the strip changes, (c) the newest label changes 1.5-1.9 times in 60 days (T 5, S 20: 2.2, fails), (d) 2.2-3.1 pieces; three of the four variants pass the stability rule. The user's three examples fit with T 6 (with T 5 the one they judged first gets an extra falling piece). Eye check 64-68 % (T 6, S 20: 68 %, 18 of 30 charts at least 70 %), the bar was 70 %. Where it differs from the eye: a fall of 12 % in a week on a calm stock is missed because the ATR of the day grows with the fall itself; on very volatile stocks a leg of 14-15 % stays under 6 ATR; a long phase cut by the left edge also covers a flat start (two flat months, then +17 %: "rising" from the first day). On some charts the algorithm's reading is as plausible as the eye labels (Claude's own) | `phase_strip.py` (round 3) |
| 20/12/2026 | Phase strip, round 4 (rules written down before running, after round 3, the user's go for its two corrections and the user's verdicts on two more sample charts: "only rising, with a slump" and "sideways, then maybe rising if there is enough data, otherwise unknown"): round 3 with the ATR as a 250-day median, the cut piece judged on its shown part, pauses under 15 days inside a trend and trend phases under 25 days dropped, the newest phase "unclear" while younger than 25 days; no trial (no returns) | as round 3; eye check on 30 new `neutral` charts (seed 5); the user's five examples | **eye check and examples passed, but the newest label changes too often: not built**: (a) 1.7-2.1 % of the shown days change from one day to the next, (b) 4.0-5.2 % (T 5, S 20 fails), (c) the newest label changes 2.09-3.11 times in 60 days - all four variants fail the limit of 2, (d) 2.2-2.5 pieces. The cause is the grey step: every new phase first shows "unclear", so the newest label changes twice for each new phase; not counting that step (information only, not the rule) it changes 1.2-1.5 times, 0.2-0.3 of them back to the label before. Eye check 71-81 % (T 6, S 20: 81 %, 21 of 30 charts at least 70 %; 6 % of the days left out as unclear). The user's five examples all fit only with T 6, S 20 (with S 30 or T 5 the fifth shows a rise from late September) | `phase_strip.py` (round 4) |
| 23/12/2026 | Phase band, earlier end at a turn (rules written down before running, the user's idea; display only); no trial (no returns) | `neutral` 102 and `assets` 45 stocks, 3 stretches of 61 days each (26,460 day pairs per variant) | **no variant passes, the band stays as it is**: after 45-68 % of the interruptions, depending on the variant and the direction, the phase made a new high (or low) within 60 days; for every variant more than half were wrong over both directions (EMA12 below EMA26 best in `neutral`: 52 % of the rises, 51 % of the falls; in `assets` 64 % and 45 %). The turn is seen 3-7 days after the high with the swing or the falling EMA12, 12-13 days with the EMA cross, 16-17 days today. Price of it: the newest day is "unclear" on 36-41 % of the days (EMA cross 24-25 %) instead of 19 %, and its label changes 3.2-3.6 times in 60 days (EMA cross 2.9) instead of 2.8. The end of a phase is put back to the real high already today | `phase_turn.py` |
| 23/12/2026 | Phase band, earlier end without progress (rules written down before running; the user's two charts); no trial (no returns) | as above | **no variant passes**: the newest label changes 3.4-4.6 times in 60 days instead of 2.8 (S 15: 3.4, the only one within the limit), after 43-51 % (`neutral`) and 50-57 % (`assets`) of the ends the phase went on by at least 2.5 ATR, on an ordinary day of a trend phase 52 % and 59 %. One of the two charts stays "falling" in every variant: a low 0.3 ATR below the one before and a first lower swing high count as progress | `phase_progress.py` |
| 23/12/2026 | Phase band, stricter progress (rules written down before running); no trial (no returns) | as above | **no variant passes the written rule**: went on 47-52 % (`neutral`) and 55-60 % (`assets`, limit half), label changes 3.2-4.1 in 60 days (S 10 and 12 above the limit of +1), (b) up to 0.3 points above today (limit 0.1). As a description it does what the user sees: with S 10 or 12 both charts end "unclear" from the day after their last clear low; S 15 and 20 only one of them. Cost of S 12: the newest day is "unclear" on 34-35 % of the days instead of 19 %. The end says nothing about what comes next: the phase goes on about as often as on an ordinary day | `phase_progress.py strict` |
| 23/12/2026 | Phase band, a sideways phase that forms (rules written down before running; the wait of C days added on the user's word before the run); no trial (no returns) | as above; eye check on 30 `neutral` charts (seed 6) | **no variant passes the written rule: the band moves too often**, nothing is built. R 5, L 25, C 3 / C 5 against today's band (`neutral`; `assets` alike): (a) 3.0 / 2.9 % instead of 2.3 % (limit 3), (b) 7.2 / 6.7 % instead of 5.2 % (limit 5.7), (c) 5.0 / 4.6 label changes in 60 days instead of 3.8 (limit 4.3). What it is for works: the newest day is "unclear" on 20 / 24 % of the days instead of 34 %; of the "forming" 80 / 79 % (`assets` 75 / 73 %) become sideways, the rest leaves the range, mostly in the old direction. Eye check (Claude's labels, hard cases only: the band ends flat after a trend): 63 % of the last 60 days agree instead of 57 %, better on 7 charts, worse on 2, the newest day right on 17 / 16 of 26 instead of 11. R 6 agrees best (66 / 64 %) but is worse on 5 charts; L 20, 25 or 30 makes almost no difference to the eye check. The user's chart is sideways from 29/10, seen on 10/12 (C 3) or 14/12 (C 5). Weak point: a slow rise that fits into 5 ATR is called sideways too early. Not tried: a range that, once shown, stays until the price leaves it | `phase_forming.py` |
| 23/12/2026 | Situations that announce themselves, with a percentage (rules written down before running, the user's wish); no trial (no returns) | 128 stocks (both lists without doubles), 150 days each, 19,200 days | **only the phases pass the written rule** (at least half of the early stages end complete): rising 90 % of 41, falling 79 % of 61, sideways 63 % of 302. Below it: double bottom 33 % of 16, double top 32 % of 26, turn at support 47 % of 60, at resistance 43 % of 55, breakout 40 % of 10, fall below support 29 % of 7, breakout held 15 % of 23, fall confirmed 24 % of 30, higher low 48 % of 29, lower high 40 % of 41; triple patterns and head and shoulders 1 to 7 cases each, too few. All with cases enough come more often than on an ordinary day (double bottom within 10 days 29 % against 0.5 %, turn at support 51 against 10 %, breakout 60 against 12 %). Three days in a row hide most breakouts and leave turns one day. The name in the line changes 15.9 times in 60 days instead of 14.9; an early stage stands in it on 14 % of the days | `situation_stages.py` |
| 23/12/2026 | Phase band, the start of a range after a jump (rules written down before running); no trial (no returns) | the stretches of the tests above | **V2 (the range stays until the price leaves it) is calm enough apart from the new step** (`neutral` / `assets`): (a) 2.6 / 2.6 %, (b) 5.6 / 5.4 % (today 5.2 / 5.1), (c) 5.0 / 5.2 changes in 60 days with "forming" as a label of its own (today 3.8 / 4.0: above the limit), 3.8 / 3.9 without that step. The newest day is "unclear" on 19 / 20 % of the days instead of 34 / 35 %. V1 a little worse (b 5.7). Ten new pictures: the user's verdicts led to V4 (found on these pictures, so they are no check of it): the old trend goes on until 2 ATR below its highest close; the range never starts before the last trend; a short trend stays from 7 ATR on; a pause of up to 30 days between two rises belongs to them; a trend that stays in the range of the sideways phase before it belongs to that phase. V4 on two of the three stretches: (a) 2.7 / 2.9 %, (b) 5.9 / 5.8 % against today's 5.1 / 4.8 on the same days, **above the limit of 0.5 points**, (c) without "forming" 3.8 / 4.1 as today. With the user's next wish (a short way out of a sideways range and back into it within 60 days belongs to that phase): (a) 2.8 / 3.0 %, (b) 6.0 / 6.1 %, (c) 3.9 / 4.1. **Last form of V4** (the user's rule: a short breakout does not change the phase, the old phase stays until the new one fulfils its rule; the exception from 7 ATR on is gone, a sideways phase stays until the new trend is 25 days old): (a) 3.0 / 2.8 %, (b) 6.1 / 5.5 %, (c) 4.8 / 5.0, without "forming" 3.7 / 3.9 and so below today; (b) still above the limit. **Check on ten random charts nobody had judged** (7 of 17 drawn did not change): by Claude's eye two clear mistakes, a rise of 62 and a fall of 61 days called sideways, because the rule "stays in the old range" has no limit in days. The cause was a range that held a crash before it; since then a range is at most 9 ATR high. Then (a) 2.9 / 3.0 %, (b) 6.1 / 5.9 %, (c) without "forming" 3.8 / 4.3; ten more charts were shown to the user: nine right, one wrong (a steep rise after a pause was still "sideways", because the rule looked only at the age of the new rise, not at its strength). Since then a rise, a pause of up to 40 days and a rise that climbs 6 ATR above the pause are one rise at once; of the 36 judged charts only this one changed. Final form (`neutral` / `assets`): (a) 2.9 / 3.1 %, (b) 6.1 / 6.1 % (limit 5.6: **above it**), (c) without "forming" 3.8 / 4.2 (today 3.8 / 4.1). Built on the user's word (`phases.py`, calm=True) | `situation_stages.py band` |
| 23/12/2026 | Phases for crypto (rules written down before running); no trial (no returns) | 24 large coins, three stretches of 61 days, 4,320 days; 51 `neutral` stocks, 9,180 days | **not built: the eye check fails.** Calm enough: (a) 2.2 %, (b) 4.4 %, (c) 2.6 changes in 60 days (stocks 3.3 %, 6.7 %, 3.9); (d) sideways on 64 % of the newest days (stocks 38 %); (e) 365 and up to 1,000 days give the same band; (f) only four of eight coins loaded (CoinGecko's request limit): three agree fully, one on 79 %, so not decided; closing prices only agree on 58 %: no fallback. (g) Of 12 random charts at least three are clearly wrong by Claude's eye: a fall of 36 % called sideways, two levels with a jump between them called one sideways phase, 50 flat days and then a jump called rising from the first flat day. The last one is no matter of crypto: a stock chart of the user shows it too (48 quiet days before a fall called falling). The cause: the rules date a trend back to the first high or low of its chain of swings, so they swallow the quiet weeks before it. A flat stretch of more than 30 days within 3 ATR lies inside a rise or fall on 18 % of 306 `neutral` bands | `phase_crypto.py` |
| 23/12/2026 | Phase band as flat pieces and ramps, **first look only** (no rules written down, chosen by looking at six charts, so no proof); no trial (no returns) | 34 `neutral` stocks, two stretches of 61 days | Best split by dynamic programming (squared distance plus a penalty per piece, as in PELT and CPOP): flat pieces of at least 25 days, ramps with a move of at least 6 ATR and **no minimum length** (Pagan and Sossounov drop a short phase unless the price change is large; in Kole and van Dijk 2013, appendix A, step 5), a ramp between two flat pieces, and yesterday's split stays until a new one is better by a margin (the idea of the jump penalty of the statistical jump model, arXiv 2402.05272, moved from one day of the series to the next evaluation). Penalty 45, margin 20: (a) 1.4 %, (b) 2.9 %, (c) 2.8, 2.3 pieces; without the margin 2.0 / 3.9 / 3.4; today's rules 3.3 / 6.7 / 3.9 on a larger sample of the same list. Flattering: the ATR of the last day and a fixed first day were used for all 61 days. The user's chart and Bitcoin come out as the eye reads them; a piece cut by the left edge is still judged on its hidden part. Next: write the rules down, then the stability test, the 36 judged charts and new ones | `phase_ramps.py` (method only) |
| 23/12/2026 | Phase band as flat pieces and ramps, round 1 (rules written down before running); no trial (no returns) | 36 judged charts, 300 made-up price series; the count of the changes was stopped unfinished (too slow, and overtaken by the user's verdicts) | **does not pass:** 67-70 % of the days as in the bands the user had accepted (rule 75 %). Made-up prices: 65-67 % of the days right, today's band 54 %. The user's verdicts: one candle must be no phase, and chart A cannot fall without having risen, because it ends where it began. They led to round 2 | `phase_ramps.py` |
| 23/12/2026 | Phase band as flat pieces and ramps, round 2 (rules written down before the counts); no trial (no returns) | 102 `neutral` stocks and 24 coins, 3 stretches of 61 days each, 22,680 days; today's band on every fifth stock and fourth coin; 300 made-up series; new charts | **clearly better pictures, but the stability rule is missed.** H 20: all six charts as the user named them (H 50 misses chart A). Made-up prices: 66.6 % of the days right, the newest day 61 % (today 54 / 54 %). Stocks: (a) 2.9 % (passes), (b) 5.8 % (limit 5; today 6.1), (c) 5.1 changes in 60 days (today 3.9: fails). Coins: 2.3 / 4.5 % (pass), 3.6 (today 2.6: fails). H 50: stocks 2.5 / 5.1 / 4.1, coins 2.3 / 5.0 / 3.4. Most changes go through "unclear": without that step 2.0 instead of 1.6 per 60 days (51 stocks, two stretches), so the newest label goes grey too often (on a third of the days). Ten new stock charts: by Claude's eye one mistake (a rise before a crash called falling at the left edge). Twelve new coin charts: three (a rise and fall of 40-60 % called sideways), above the limit of 2. Next: the grey step (keep the old phase until the new one is clear), coins, then the user's verdict on the new charts | `phase_ramps.py` |
| 23/12/2026 | Phase band, stress test with made-up courses (rules and every change of them written down before the runs); no trial (no returns) | 23 shapes (nine redrawn from real charts), eight disturbances in three strengths; choice on seeds 0-2, confirmation once on the unused seeds 1000-1015; 34 stocks and 12 coins, 61 days each; new charts | **much better readings, but not calm enough on stocks and the goal of 90 % is missed.** Final version `view` in `phase_rebuild.py`: rebuild the course as straight strokes, read the phases from that line, nine finer and coarser lines vote, a calm counts in proportion to its surroundings instead of 25 days, there and back is no phase, and the levels must fit (sideways, falling, sideways only with a clearly lower second level, otherwise the missing rise is put in or all is sideways; the user's rule). Order of the phases right on the new seeds, strengths 1 and 2: 76.6 % (today 40.2, round 2 59.5), days 89.1 % (67.7 / 84.5), newest day 92.1 % (79.6 / 86.6); undisturbed 96, hectic 95, candles 96, like real 47 %; strength 1 / 2 / 3: 82 / 71 / 65 %. The true phases are visible at all in 89.4 % of these courses. Lengths: a quick move that stays 90-96 % from 5 to 25 days; a calm between two leaps 42 % at 12 days, 92 % at 18; there and back of 12-18 days left out in 85-96 %. Real prices: stocks (a) 6.0 % (b) 10.4 % (limits 3 / 5, today 2.4 / 5.4), (c) 6.9 changes in 60 days (today 3.5), with the old phase kept 5.2: **fails**; coins 2.1 / 3.6 %, 2.3 (today 2.6): **passes**. The user's named charts: 4 of 7 exactly right; in new charts the user found chart C (repaired by the levels), coin D (levels still wrong), coin E (a slow drift called falling) and chart F (rise too long) wrong. The hold of round 2 is not in this version; it is the first thing to add. **Afterwards (same day, seeds 0-1 only, not confirmed on new ones):** levels checked on the prices (median of 3 days) between the real high and low, a move of fewer than 8 ATR at less than 0.1 ATR a day is a drift = sideways, only the shown part of the left piece counts: coin D and coin E read as the user does, orders 79.2 % (before 78.5). Calmness with the old phase kept: stocks (a) 4.4 (b) 8.1 (c) 4.9 (before 5.7 / 10.3 / 5.2; still fails), coins 1.5 / 1.9 / 1.8 (passes). Side effect: slow falls such as AAVE and ETC (5 ATR in 60-70 days) are sideways now. Smallest phase 6 instead of 4 ATR: 79.8 %, stocks 4.0 / 6.8 / 3.6, but chart A, chart B, chart C and coin D become sideways throughout; the user decides | `phase_stress.py`, `phase_rebuild.py` |
| 23/12/2026 | Phase band, version of a second model against `view` (rules above, written before the run) | seeds 2000-2003 of the 23 shapes, 70 random courses that are none of them, 34 stocks and 12 coins of 61 days | **better on the known shapes, a tie on unknown ones, narrowly fails the rule.** Known shapes, strengths 1 and 2: orders 87.5 % (its own report 91.2 on the seeds it was tuned with), `view` 76.7 / 77.9 (smallest phase 4 / 6), today 39.1; days 91.7, newest day 93.9; like real 68 (48 / 52); no disturbance worse. Random courses, seeds 3000-3019: 61.8 against 68.8 / 69.1 (fails); 3020-3069 added afterwards: 73.9 against 71.6 / 73.5 (difference 0.4 points, standard error 5.4). With four or five phases 22 / 38 % against 71 / 56 % (only 12 courses). Stocks (a) 3.1 (b) 5.1 (c) 3.0, limits 3 / 5 / 3.5: narrowly missed (`view` with 6 ATR 4.0 / 6.8 / 3.6); coins 2.3 / 3.6 / 1.8: passes. Closes moved by 0.1 ATR change 5.3 % of the days of stocks (`view` 2.7, today 5.7). The user's ten charts 10 of 10, but they were used for tuning. In new charts a trend often runs on into the calm behind it. Needs scipy, which CaSa does not have | scratch scripts, not in the repository |
| 23/12/2026 | Phase band, free segmentation (`phase_free.py`) against `view` (6 ATR) and the second model, reserved test opened once | 2550 courses `wild`, 1700 `curved`, 1564 of the 23 shapes, 34 stocks and 12 coins of 61 days, all unused before | **best on unknown courses and the only one that is calm enough for stocks and coins; 90 % is missed.** Order right, free / `view` / second / today: `wild` 81.0 / 69.5 / 39.5 / 22.7, `curved` 69.2 / 61.2 / 38.2 / 20.1, shapes 76.3 / 76.3 / 90.2 / 41.6. `wild` with four / five / six / seven phases: free 84 / 81 / 75 / 68, second 39 / 9 / 1 / 0. `curved` with one or two phases: free 42 / 54, second 83 / 92: a long bent move is cut up. Like real: free 60 / 56 / 52. Borders in courses with the right order (`wild`): trends start 0.2 days late and end 0.1 early on average, typical miss 1.0 and 1.1 days, 9 of 10 within 2 and 3 (second 1.8 / 2.3, view 1.3 / 1.4). Calmness stocks (a) 2.8 (b) 2.8 (c) 3.2, coins 2.0 / 2.2 / 1.8: passes; second 3.4 / 5.7 / 2.7 and 2.5 / 3.8 / 1.2, `view` 4.4 / 8.1 / 4.3 and 2.9 / 4.7 / 1.4. The user's ten charts (information only): free 5, view 4, second 10 (tuned with them). `wild` was also the generator of the development, so `curved` is the fairer number. No scipy | `phase_free.py`, `phase_compare.py` |
| 24/12/2026 | Phase band, second version of the second model (V2, `phase_v2.py`, not in the repository) against the free segmentation; rules written down before running | new seeds: 1700 courses `wild`, 1700 `curved`, 1564 of the 23 shapes; 46 real series of 61 days | **V2 is better on unknown courses, the rule is met; 90 % is missed by both.** Order right, V2 / free / `view` / V1: `curved` 73.7 / 62.1 / 54.4 / 36.5 (V2 leads by 11.6 points, standard error 3.1), `wild` 82.5 / 80.3 / 67.7 / 38.7 (2.2, error 2.2: a tie), shapes 89.3 / 76.9 / 75.8 / 87.1. `curved` with one or two phases 84 / 82, free 39 / 54. Later changes: stocks 2.7 / 2.8, coins 2.5 / 2.0: both keep the goal; the figures of its report (2.81 and 2.42) come out exactly the same here. Borders alike (typical miss 1 day in `wild`, 2 in `curved`). **Weak: small moves.** Courses with moves of only 4.5 to 10 ATR (612, added afterwards, for information; the free version was developed on this kind): V2 43.6, free 56.4. The ten judged charts: V2 4, free 5, V1 10 (tuned on them); V2 leaves three of them sideways from end to end and calls one falling from end to end | `phase_compare.py` |
| 24/12/2026 | Phase band, third version of the second model (V3, sensitivity 1.0) against 1.2, V2 and the free segmentation; rules written down before running | 4692 new courses, 1038 more with the noise like real, 1020 sideways courses; 46 series of group A in another stretch of 61 days | **V3 at 1.0 is the best version so far, 90 % is missed.** Order right, V3 / 1.2 / V2 / free: small moves 56.8 / 60.3 / 47.0 / 55.1, `curved` 77.2 / 74.2 / 77.8 / 62.5, `wild` 82.7 / 83.2 / 82.8 / 81.1, shapes 87.3 / 82.2 / 88.9 / 76.9. With the noise like real: small 38.9 / 36.4 / 37.7 / 38.0, shapes 61.6 / 51.4 / 68.1 / 50.0: the gain on small moves is gone and 1.2 is worse everywhere. In 21 % of these courses the line V3 read fits the prices at least as well as the true one with no more moves: they cannot be decided from the prices, so 90 % is out of reach there. False alarms on sideways courses 4.1 / 6.4 / 1.8 / 5.2 %: more than V2 in four of five kinds (rule missed; the report's advantage comes from ranges wider than 4.5 ATR). Later changes: stocks 2.6 / 2.8 / 3.1 / 2.6, coins 2.3 / 2.4 / 2.5 / 2.4. Its report is reproduced except one of 80 windows: there rounding in the 13th digit decides (a tie in `clean`; 3 of 2430 views, all of one series). Band and Situation agree on 467 of 467 days in the example adapter; the first day of the newest phase moves on about a third of the days (today a fifth on stocks), and "forming", "unclear", number 31 and the early percentages would be gone. Judged charts: 3 of 10; `_select` throws away the whole finer reading when one of its moves is too weak | `phase_compare.py` |
| 24/12/2026 | **Phase band, version 6 (built in, beta).** Rules written down before the first run; no trial (no returns) | 30 real charts of 100 days, chosen by chance (22 stocks, 8 coins) and split by chance into 15 for choosing and 15 for one final test; the target is a proposal by eye that the user confirmed for all 30; ten earlier judged charts; made-up courses with new seeds; group A of the real prices | **whole order right on the final charts: V6 9 of 15, V4 8, the method up to 0.1.42b11 4** (days right 77 / 76 / 65 %). All 40 judged charts: 24 / 23 / 16. The rule asked for 3 more than the old method and not fewer than V4: met. V6 = V4 plus one change: of all proposals with the same order the one that agrees best with the others is taken, not the most frequent. Tried for the choice: 5 windows, 5 single settings, 56 grid settings, 3 with the middle band; every setting ended at 11 to 16 of 25, so the settings hold no more. Later changes 2.6 % of the days for stocks (V4 3.5), 3.1 % for coins (limit 3: missed); prices moved by 0.01 %: another band on 13 / 14 % of the views (stocks / coins; V4 15 / 3: not better, missed); false alarms 2.4 %. V5 (a second model): 3 of the ten charts, 8 of the 15 development charts, newest phase turned over most often. Limits: 15 charts are few, the target began as a proposal, the four final coins came from a group used before. **The made-up courses had misled the choice:** there the new methods reach 80 to 90 %, on real charts about 60 %. The 15 final charts are used up |
| 24/12/2026 | Phase band against public methods (the user's question; rules written down before running; no trial, no returns, nothing tuned) | the 30 confirmed charts of the version 6 test, 15 of them not used to choose it; rebuilt in Python | **Whole order right, final 15 / all 30, and share of days right on all 30:** CaSa 9 / 18, 80 %; best split into straight lines 7 / 11, 75 %; ADX 14 with the usual limit of 25 1 / 5, 58 %; the idea of the LuxAlgo Range Detector (20 days, 1 range) 2 / 3, 47 %; hidden Markov model with 3 states 1 / 2, 33 %; always "sideways" 1 / 2, 58 %. The lead over the straight lines is within chance (4.4 points of the days, standard error 4.6), over the others it is not. **Limits:** the target began as Claude's proposal, half of the charts were used to choose version 6, and ADX, Range Detector and Markov model are made for another question (the state of today, ranges only). No page read (six scripts, three GitHub projects, TrendSpider, Deepvue) names a test against human judgement. This is no proof of a market leader |
| 24/12/2026 | Phase band against two original TradingView scripts (source from the user; rules written down before running; no trial, no returns, defaults, nothing goes into CaSa) | the same 30 confirmed charts, final 15 / all 30 | **Weinstein Stage Cycle Tracker (MarkitTick):** order right 0 / 0, days right 52 / 54 %, newest phase 19 of 30 (CaSa 25), 6.0 pieces per chart (CaSa 2.5). CaSa minus script 26 points of the days, standard error 5; better on 25 charts, worse on 5. Moved back by the best number of days, chosen afterwards (15): 65 %. No label changes later. **Range Detector (LuxAlgo):** the original rule gives the same as the rebuild of the first look (2 / 3, 47 %); with its own colours outside the boxes 2 / 2, 46 %. Sideways days alone: found 29 %, right 72 % (CaSa 83 and 83 %). ATR over all days so far, the charts have 350 days instead of its 500. **Limits** as in the entry above; Weinstein's method is meant for weekly charts, not tested |
| 23/12/2026 | What the line Situation shows after the build (counts, no returns, no trial; the program's own functions, each day with the data up to it) | 128 stocks, 50 days each, 6,400 days | a complete situation on 36 % of the days, an early stage on 2.5 %, the phase alone on 61 % (a fifth of it forming); two or more at once on 10.5 %; the number changes 15.8 times in 60 days; longest line 108 characters; higher high on 50 %, lower low on 37 % (stored only). Phase: rising 23, falling 11, sideways 36, not clear 9 %, forming 21 %. **Look-ahead check:** 36 charts, prices after the day tripled or doubled: no situation and no phase changed; the early stages equal the tested version on 540 of 540 days. With 250 days of history instead of two years 11 of 36 bands differ: the phases get all loaded days | `situation_line.py` |
| 20/12/2026 | Repair of the release hurdle (finding H1 of the external review; rules written down before running): the DSR with the Sharpe spread under "no edge" instead of the spread over the kinds of the running test; power check on synthetic data; not a signal, no trial | 50 synthetic assets, 10 years, 8 kinds (one with a built-in edge), 179 trials, 12 seeds | **repaired**: a built-in edge of 4 or 6 points in 60 days is released in 12 of 12 runs (before: 0 of 12), 2 points in 1 of 12, 0 points never; none of the 84 kinds without an edge per level is released (before neither). Earlier tests: no decision changes - every test whose rule 10 found an edge also failed the PBO or had no data report (method comparisons); all others already failed rule 10 | `power_check.py`, `tests/test_backtest_power.py` |
| 20/12/2026 | Baseline outside the signal windows, market figure (finding H2 of the external review; rules written down before running): the baseline of an asset without the days up to 60 after each of its signals; the result minus the mean of all assets bought the same day for information; then the eight alarms judged again on the saved events of `data_correction.py` (new), also with the repaired hurdle; no trial | synthetic prices (50 assets, 10 years, 3 signals per asset and year, drift of 6 points after each); `assets`, `neutral`, `crypto` | **repaired, no alarm changes**: the drift is measured as 6.8 points on average over 4 seeds (before 4.5; without a drift 0.1). The alarms: none released; the t-values of the excess stay below 3 (largest: 100-day low in `neutral`, +1.4 points, t 2.1, DSR 0.56, random test p 0.11). Rule 10 sees an economic edge for the 100-day low (`assets`, `neutral`) and in `crypto` for Cross-EMA Sell, Negative-5 and Score>8, but the DSR (at most 0.56) and the random test (p at least 0.11) do not. The market figure is small too (at most +2.6 points, t at most 2.2). The review's statement "no proven edge" holds with the repaired method | `power_check.py`, `rejudge_alarms.py` |
| 20/12/2026 | Comparing two methods (finding M4 of the external review; rule written down before running): difference of the mean excess with a 95 % range over calendar weeks (`common.compare_methods`), checked on synthetic data, then the two currency comparisons of 20/12/2026 again (euro = A, trading currency = B), information only; no trial | synthetic (10 seeds); non-euro stocks of `assets` and `neutral`, `fresh_fx`; 60 days | **rule in force**: synthetic 3-point gain found 10/10, two sides without a difference 10/10 without one. Currency: no alarm measurably worse in the trading currency in 24 rows; 22 without a measurable difference, 2 better (Positive-5 in `neutral` +1.7 points, range +0.1 to +3.5; Cross-EMA Sell in `fresh_fx` +0.8, +0.1 to +1.4) - about what chance gives in 24 rows (1.2 expected). The flip that held back the first test (100-day low, `neutral`) is +0.3 points, range -0.9 to +1.5: no measurable difference. The switch to the trading currency stays | `method_compare.py`, `power_check.py` |
| 20/12/2026 | What a test can see (project review; written down before the code): `t overlap` (Newey-West over 12 weeks) and `needed for DSR 0.95` as information in every table; checked on synthetic series; then `rejudge_alarms.py` again; no trial | the events of 20/12/2026, 60 days | every decision as before (none released). `t overlap` is lower than `t` everywhere, in `neutral` by about a third: 100-day low 2.14 → 1.44, 100-day high 1.44 → 0.88, Cross-EMA Buy −2.90 → −1.78; in `assets` Cross-EMA Buy −2.49 → −1.88, the others below 1.2. Needed with 24 trials: 1.7-3.8 points (`neutral`), 3.0-6.2 (`assets`); measured between −2.1 and +2.0. The tests could not have seen an edge of 1-3 points ("Limits of the method") | `common.overlap_t`, `common.needed_excess`, `rejudge_alarms.py` |
| 20/12/2026 | Warnings as information about risk (the user's go; rule written down before the script): is the lowest point of the 60 trading days after Cross-EMA Sell, Negative-5 and the 100-day high deeper than usual for the same asset? 3 trials, 174 in the ledger | the saved events of `data_correction.py` (`new`), `assets` and `neutral` decide, `crypto` described | **no risk information for any of the three.** Deeper than usual over the whole period, in points (`assets` / `neutral`): Cross-EMA Sell 1.4 / 1.0, Negative-5 2.0 / 1.2, 100-day high 1.0 / 0.7; `t overlap` 0.9-1.9, DSR 0.12-0.62, needed for DSR 0.95: 1.4-3.3 points. All of it comes from the first half (1.1-2.6 points); in the second half −0.4 to +0.3 (Negative-5 in `assets` 1.6). After Negative-5 in `neutral` the highest point was 3.0 points higher than usual too (`t overlap` 3.3): a wider range, not a one-sided danger - not in `assets` (−1.5). The buy signals look the same (Cross-EMA Buy 1.6 / 1.5 deeper), so the lowest point does not tell warnings from buy signals. No sentence about risk is added to the messages; not tried again with another horizon or threshold | `risk_warnings.py` |
| 21/12/2026 | Company figures as a filter of the alarms (a study of the user outside this repository; its scripts and data are not here, so the figures were not recomputed; 48 variants, not in `trials.csv`): do the sector ranks of profit, safety, growth and price tell good alarms from bad ones? | the user's alarms, 2023–2026 | **no figure and no combination did.** Consequence: the line "Company" of the messages is information only (`func.company_summary`), never a filter, a score or a condition of an alarm. Do not offer it as a signal again; if a release is ever tried, the 48 variants count as trials | – (external) |
| 23/12/2026 | Chart Activity from 0 to 15 and the six situations, with the two alarms built on them; 8 trials, judged with 218 (rule below) | assets 45, neutral 102, crypto 6 (described only); 10 years; every day computed with the functions of the program, 500 days identical to `func.alarm` | **no edge** (rule 10; DSR <= 0.06 in `assets`, 0.00 in `neutral`; random test p >= 0.28). 60-day excess in the direction of the name, `assets` / `neutral`: Activity>6 +1.8 / -1.5, Oversold -1.0 / -0.2, turn at support -1.5 / -1.5, breakout -0.3 / -0.5, strong rise +1.6 / -0.5, turn at resistance +0.4 / -0.1, fall below support -3.2 / -0.7, sharp fall -0.6 / -1.3. More points did not help (first days with 8 / 9 / 10 points, upward, `neutral`: -0.9 / -0.9 / +0.3). **First look:** a situation stands on 11.7 % of the real days and on 10.9 % of the coin-flip days: the pictures describe a day, chance makes nearly as many. Only "fall below support" (2.2 against 1.6 %) and "turn at resistance" (2.6 against 2.2 %) come more often on real prices. Chart Activity: normal 47.7, slightly unusual 28.6, noticeable 17.4, unusual 4.9, very unusual 1.5 % of the days (coin 46.0, 29.7, 18.4, 4.6, 1.2). **Old against new alarms** (60 days, independent cases, difference with its 95 % range): Activity>6 `assets` +0.5 (-1.8 to 2.7), `neutral` +0.3 (-0.8 to 1.4); Oversold `assets` -1.0 (-3.0 to 1.1), **`neutral` -1.3 (-2.4 to -0.2): worse in B**; crypto too few cases to tell. The old Oversold had no edge either (`neutral` +1.4, `t overlap` 1.7, DSR 0.14; market excess +0.4). One of six such comparisons falls outside its range by luck in about one of four tests. Alarms a year per asset, old -> new: Activity>6 3.2 -> 2.6 (23 % on the same day), Oversold 3.3 -> 3.2 (48 % on the same day). Correction after the first count, before any result was read: the alarm columns read the days before from the full window, the program from the shortened one (1 of 500 days differed); only these columns were computed again | `situation.py` |
| 25/12/2026 | Phases, phase changes and phase age with the alarms, chart patterns and situations (the user's question; rules, parts and twelve candidates written down before the test parts were opened, section below); 18 trials | `neutral` 102, `assets` (26 stocks and ETFs with enough days) and `fresh_fx` 81: 209 in all, 434,805 evenings from 05/2018 to 12/2026, each from the days up to it with the program's functions (400 days equal to `func.alarm`); search to 09/2021, test 1 the same stocks from 2022 on, test 2 other stocks; `holdout` not used | **the phase adds nothing to an alarm, a chart pattern or a situation.** Search: no table beats tables with moved results (p 0.13 to 0.85), the weighted model sorts like chance. Final test, once: 11 of 12 candidates fail - "fall alarms only in a falling phase / after a change to falling" won 6.8 and 8.8 points of "right" in the search and lost 5.4 to 7.1 in both tests; nothing about risk holds (lowest point 0.4 to 0.9 points deeper from 2022 on); one holds the written rule (5-day trend line first above +5 % in a falling phase: 2.2 and 1.6 points less than an ordinary day of the phase after 20 days, t 3.4) but not rule 10 (the price still rose 1.0 and 0.6 %), and against the other stocks in the same phase on the same day it misses the hurdle (1.9 and 0.7 points, t 2.9). The comparison inside a phase was tilted by half a point to a point (four worlds of coin-flip prices; new rule 23). The band reads the same in all three parts: 12 changes per stock and year, "rising" first shown about 12 % above the start, a falling label kept 20 days later in one case of three. Nothing changes in the program. | `phase_signals.py`, `phase_signals_judge.py`, `phase_signals_tables.py`, `phase_signals_toy.py` |
| 25/12/2026 | A chain before a fall (the user's idea: a new high, then unusual activity, then lost momentum, then a fall alarm, then the end of the rising phase, within 30 trading days; one fixed chain, rules written down before any count, section below); 2 trials | the saved evenings of the phase test, 209 stocks and ETFs, 05/2018 to 12/2026, in its three parts (search to 09/2021, test 1 the same stocks from 2022, test 2 the 81 other stocks); a second look at the two test parts; four coin-flip worlds of the search period first | **the chain is no early warning.** It is common and comes by itself: 321 / 408 / 421 chains in the three parts (0.8 / 0.65 / 0.6 per stock and year), 22 / 19 / 18 % of all ends of a rising phase, in coin-flip prices 21 to 27 %. Against the other stocks in the same phase on the same day (D) the price fell +0.56 / +0.71 / +0.27 points more after 20 days (rule: 1.0 in every part) and +2.07 / +1.27 / +0.51 after 60 days (rule: 1.5 in every part); `t overlap` over all parts 1.7 and 1.6 (rule: 3.0). The order adds nothing: chain minus "a fall alarm and the end of the phase without the story" +0.09 (20 days) and +0.40 (60 days), the sign changes between the parts; chain minus "other order" +0.13 and +0.45. Rule 10 fails as well: the price did not fall afterwards, mean result +0.2 / +2.0 / +0.5 % after 20 days and +2.6 / +6.2 / +2.1 % after 60 days, 53 to 58 % of the cases stood higher at the end. It comes late: the fall alarm stands 2 days before the end of the phase (median), the high 8 to 9 days, and at the end the close is already 5 to 6 % below the highest close since the high (median; a quarter 8 to 9 % and more), about as in coin-flip prices (5 to 6 %). Coin-flip check of the measure: D of the chain -0.20 / +0.63 / -0.18 / -0.45 (20 days) and -0.44 / -0.24 / +0.50 / -0.22 (60 days), no t above 1. Described only: after a chain the lowest point of the next 60 days was -11 to -13 % on average and 43 to 46 % of the cases fell 10 % or deeper in between, after every end of a rising phase -10 % and 34 to 42 %. "Fails" is final (second look); nothing was varied. Do not offer the order of these observations as a warning again | `phase_chain.py` |
| 25/12/2026 | Which entry rule of the profile "balanced" protects and which only prevents purchases (rules written down before the script, section below); 16 trials | the price files of 20/12/2026: `neutral` 102 stocks, random days in a fall 03/2018 to 06/2026, results after 120 days in R (profit or loss / planned loss); two coin-flip worlds first; `holdout` not used | **no rule shows a protection of its own.** Against the other stocks in the same state on the same day: confirmed low +0.12 R (interval 0.00 to 0.21), holds the written rule in `neutral`, but coin-flip prices show +0.13 and +0.03: not proven. Fall, breakout, near stop, ratio: open (+0.00, +0.07, +0.03, -0.03); first recovery "only prevents" (-0.02). All rules together buy in 1 % of 1,943 cases, miss 99 % of the rises of 15 % and avoid 98 % of such falls. Per case: all rules 0.00 R, without the ratio +0.12, without the breakout +0.25, low and first recovery +0.53, at once +0.57 (coin-flip prices: at once +0.40 and +0.70, so this is being invested in a rising market, no skill). **In steps (25/50/25) fails:** +0.25 R, 0.28 less than low and first recovery, its worst 5 % -1.08 instead of -1.90 R: a smaller position in effect. Not measured: company figures, news, the money kept in an ETF meanwhile, stocks that left the index | `entry_rules.py` |
| 25/12/2026 | Entry rules, extension (written down after the first run, before the second script; section below); 14 trials | the same files, check on `fresh_fx` (81 stocks, new for this question), 1,943 and 1,590 random days in a fall; two coin-flip worlds first; `holdout` and the European reserve not used | **for every rule the data are not sufficient** (no "keep", no "no benefit seen"). Confirmed low +0.12 R (0.00 to 0.21) / +0.06 (-0.11 to 0.24), breakout +0.07 / -0.10, near stop +0.03 / +0.04, ratio 2:1 -0.10 / -0.02, first recovery -0.02 / +0.02. Breakout with 2:1: 20 and 10 purchases. **Against the world ETF over the same days no way differs from zero** in either list (-0.04 to +0.14 R per case, every interval holds 0). In steps against half the planned loss at once: no gain (0.25 / 0.20 R against 0.26 / 0.22), worst 5 % not better. Phases, described only: the confirmed low looks better above the SMA200 (+0.29 / +0.18), nothing in a falling phase; about 80 comparisons | `entry_rules_more.py` |
| 25/12/2026 | Why the loss can be larger than planned (written down before the script, section below); 5 trials | purchases of the test above: C 1,834 / 1,488, "low, 2:1" 959 / 814 (`neutral` / `fresh_fx`), 120 days | C: 33 % of the purchases lose more than planned, 28 % by more than 5 %, 11 % by more than 25 %, 1 % more than twice; largest loss 5.1 R (Intel, 01/08/2024: a close 0.04 R below the stop, the results the same evening, sold at the next open; a stop order would have lost 1.0 R; the next ones are Nike after results). All sales at the stop end 0.22 / 0.21 R beyond the plan: 63 / 62 % from waiting for the close, 29 / 26 % opening gap of that day, 12 % costs, the night after it about nothing. The worst 5 %: 38 / 39 % close, 35 / 27 % gap, 24 / 31 % night. Stop order at the exchange: worst 5 % -1.93 to -1.38 / -1.84 to -1.33, mean -0.07 / -0.10 R: fails the written limit. **Emergency order a quarter of the planned loss below the stop holds it for C** (-1.64 / -1.49, mean -0.02 / -0.04), not for "low, 2:1" (mean -0.06 / -0.14). Half below: too little. Smaller size lowers gain and loss alike | `stop_excess.py` |

**Cross-check with TradingView** (reported by the user on 24/12/2026, run on 23/12/2026; no trial, no new rule): "trend turn, stop at
the daily close" on SAP, March 2018 to November 2026. All 31 trades have the same day of purchase and of sale as
in CaSa; the result per trade differs by at most 0.07 points (the costs are deducted a little differently), the
average is 3.65 % in both. It confirms signals, purchase and sale of this one rule on this one stock. Not checked by
it: price targets, stop orders at the exchange, the depot; only one of the 31 trades ended at the stop. Taken over
from the user's report, not computed again here. For own tests in TradingView: with 100 % of the capital per purchase
it leaves out purchases when the stock opens above the close of the signal day (the money is not enough); a fixed number of
shares avoids that.

## Research options: more situations

Proposed by a review on 23/12/2026 (33 more names), not built; the user's decision: the 31 stay for now. A name may describe without an
edge; a name that adds nothing to the others, or that random prices show as often **and** that says nothing new, is not worth a line. Counted
from "recognised" in `situations.csv`, never from "begin".

- **Higher high, lower low:** stored as marks without a number (`func.find_situations`), for the structure of a trend.
- **RSI divergence, selling climax:** tested on 23/12/2026 (`trend_turns.py`): neither tells a real turn from a failed one. The buying climax
  and bearish divergence were not tested.
- **Triangles, wedges, channels:** as often in coin-flip prices as in real ones (23/12/2026). Flags: not counted. In the roadmap as an idea.
- **Rectangle:** the sideways phase (25) with R1/S1 says nearly the same. **V-bottom, V-top:** known only afterwards. **Rounding bottom / top, cup and
  handle, bottom / top formation:** no fixed rule read yet; the Guide gets measured facts instead (`formation_facts`).
- **Trend reversal, pullback, rally in a downtrend:** a combination of what is there (phase + turn, higher low, breakout); first look at the file.
- **Trendline break:** needs a rule for the line; many lines fit the same prices.
- **Volatility expansion / contraction, volume dry-up, gap fill:** simple to count, not tested; close to 26, 17 / 18 and VMA7.
- **Relative strength / weakness:** vsIndex says it already, with its rank.
- **Support regained early / late:** 13 names the days when it took longer than ten; two numbers would need a reason.
- **What follows what:** with `situations.csv`, once there are many months. It is a test with many combinations: write the rule down first and count
  every pair as a trial.

## Planned

### Open research, no rules written yet (25/12/2026)

Both change nothing in the program until a test shows a gain; the rules are written here before a script runs.
- **Ratio 1.5:1 against 2:1, side by side.** Known: only 2 % of 1,830 stored evenings (183 stocks, ten evenings each, stop one ATR14 below the confirmed low) reach 2:1 at the price of that day.
  In the entry-rule test no limit showed a provable difference. "Low, 1.5:1" was positive in both lists, every interval holds 0. The two lists have been seen: a proof needs new data, e.g. a
  forward count of both limits from now on.
- **Losses above the plan.** Known: the row "Why the loss can be larger than planned" below: a third of the purchases. To test: a size from the risk that knows the next quarterly results and the
  opening gaps of the past. Needed first: past dates of quarterly results (CaSa has none) and gaps known only up to the day of the purchase. The emergency order is not taken over.

### Which entry rule protects and which only prevents purchases (written down on 25/12/2026, before the script and before any result; the user's question; run, see "Tests so far")

**Why:** a count of the same day (102 stocks, 750 days, no returns) showed that the entry rules of the profile "balanced" almost exclude
each other: after a breakout the stop is far away and the next resistance near, so all rules together came 0.02 times per stock and year.
Question: what does each rule cost and what does it save? Not a search for a signal; no alarm can come from it. Expected: no entry
beats a purchase on another day after a fall by a provable margin.

**Data:** the price files of 20/12/2026 of `neutral` (decides), no download; a private list was looked at as well, its results are not public; `holdout` and other kept-back lists are not opened.
Survivors only (limits 1), so buying after falls looks better than it was. No company figures, news, results dates: only price rules.

**Definitions, every day from the data up to it:** fall = the lowest close of 60 days at least 20 % below the highest close of the 250 days before it. Confirmed low = the
latest close that is the lowest within 5 days on each side, at most 30 days old, no lower close since. Stop = that low minus one ATR14; without a
confirmed low the lowest close of 60 days minus one ATR14. Breakout = within the last 5 days a close above the resistance zone of the evening before,
today still above it. Near stop = at most 15 %. Ratio = room to the centre of the next resistance at least twice the distance to the stop. First recovery = close
at least 1.5 ATR14 above the confirmed low and SMA7 higher than the day before. Retest = within 20 days after a breakout a low at or below the top of
the broken zone and a close above it.

**Result of a purchase:** next open, stop at the daily close (sold at the next open), no target, sold after 120 trading days at the latest
(decides; 60 and 250 only described), 0.2 % costs, dividends. Counted in R: profit or loss divided by the planned loss, stop distance at least 5 %
(limits the position). Percent next to it.

**Part 1, each rule alone (6 trials):** every 10th trading day, all stocks in a fall with a confirmed low (for "confirmed low": all in a fall; for "fall": all stocks), each bought that
day. Each result minus the mean of the others on the same day (rule 23, at least five). Rule met against rule not met: confirmed low, fall, breakout,
near stop, ratio, first recovery.
- **protects:** at least 0.10 R better in both halves, and the 95 % interval (half-years drawn 2,000 times) above 0.
- **only prevents:** the whole interval below +0.10 R. Otherwise: **open**.

**Part 2, ways to buy (10 trials):** per stock and quarter one random day in a fall (seed 1). From it: (N) buy at once; wait at most 60 days for the first day with (A) all rules,
A without the ratio, A without the breakout, A without the near stop, A without the confirmed low, (C) low, near stop and first recovery, (T) retest with near stop
and no ratio, (TR) retest with ratio, (E) in steps: 25 % of the planned loss at C, 50 % at a breakout, 25 % at a retest or a higher confirmed low, one common stop
that only rises. All end 120 days after the random day. No purchase counts 0. Shown: share bought, R and % per case, mean of the worst 5 %, share stopped, missed
rises (at least +15 % without a purchase), falls avoided (at least -15 %).
- **E is better** only when it has at least 0.05 R more per case than C and than A without the ratio in both halves, both intervals above 0, and the worst 5 % are not worse.

**First** both parts on coin-flip prices (one coin per day for all stocks, two seeds): what they show there is the tilt of the comparison. Then the real run, once.

**Extension** (written down on 25/12/2026 after the first run was read and before the second script; the user's order: research and report only). The definitions
above stay as they are, the target of a trade too (the centre of the next resistance). `neutral` was seen, so it only describes; **the check is `fresh_fx`**, 81 stocks
outside the euro, used by other tests, never for this question. `holdout` and the European reserve stay closed. 14 further trials.
- **Ways to buy:** breakout asked for or not, times no ratio, 1:1, 1.5:1, 2:1 (always fall, confirmed low, near stop); C; T; E; N (a random day after a comparable fall); C with half the
  planned loss, the fair comparison for E. Each against money that does nothing (result in R) and against the same amount in the world ETF over the same days (the
  money is in the ETF before the purchase and after the sale, no cost for the change). Also the worst point on the way in R.
- **Each rule on the evenings of part 1:** purchases refused, how many of them would have lost and how many won, mean result and worst point of the refused and the
  accepted, occasions (a new one after 60 days without) and half-years, further days of waiting on the random days.
- **Verdict:** keep = at least 0.10 R better in `neutral` and `fresh_fx`, interval above 0 in both. No benefit seen = the interval ends below +0.10 R in both; then "loosen" (a preference) when
  the text can prefer it, "remove" when it only refuses. Replace = another tested condition of the same purpose holds "keep". Everything else = the data are not
  sufficient. Rules that limit the loss by themselves (size from the stop, loss budget, no buying more after a fall) are not judged by this test.
- **Market phases** (stored phases of the phase test, rising, sideways, falling; above or below the SMA200): the same differences inside each, described only, no rule from it.
- Coin-flip prices first, then once.

### Why the loss can be larger than planned (written down on 25/12/2026, before the script; the user's question)

The worst 5 % of the purchases of the test above lost about 1.9 times the planned loss. Purchases: the way C (low and first recovery) and "low, 2:1" of the random days, `neutral` and
`fresh_fx`, price files as above, at most 120 days. Planned loss = entry minus stop, stop distance at least 5 % for the size.
**Counted:** share of purchases above the planned loss (by more than 5, 25, 50, 100 %), the largest loss, and for every sale at the stop where the part beyond the plan arose: opening
below the stop on the day that breaks it (no order helps against it), from there to the close (waiting for the daily close), from the close to the next open (the sale after the
message), costs.
**Measures (5 trials):** a stop order at the exchange at the stop; today's stop plus an emergency order half a planned loss below it; the same a quarter below; a stop distance of at least 10 % for the size; two thirds of
the size. **Worth naming:** the worst 5 % at least 0.25 R smaller in both lists and the mean at most 0.05 R lower in both. The size measures lower gain and loss
alike and are named as that. An order at the exchange fills at the stop or at a lower opening (no further slippage: too good in hectic markets).

### A chain before a fall: high, unusual activity, lost momentum, fall alarm, end of the rising phase (written down on 25/12/2026, before any count; the user's idea and yes; run, see "Tests so far")

The user's idea of 25/12/2026, after the phase test: before a fall a stock (1) reaches a new high, (2) its trading activity
gets unusual, (3) the price loses momentum, (4) the first negative alarms come, (5) the rising phase ends. The single
observations were counted before; whether this order is an early warning was not. One fixed chain and nothing searched, so
every part is read once, for it alone.

**Data:** the saved evenings of the phase test (`results/phase_signals/panel_real_*.pkl`: 209 stocks and ETFs, every evening
with the program's functions and the prices up to it), in the three parts of that test: `search` (to 30/09/2021), `test 1`
(the same stocks from 03/01/2022) and `test 2` (the other 81 stocks, their whole period). The test parts were opened on
25/12/2026 for the phase candidates, and the idea leans on that report. So this is a second look at these parts: "fails" is
final; "holds" needs stocks that were never loaded before anything is built. `holdout` stays closed (the user, 25/12/2026).

**The five steps (the program's own figures, no new limit):**

1. high: an evening with the alarm "100-day high" or the first day of No. 21 (new 52-week high);
2. activity: an evening with a Chart Activity of 4 or more ("noticeable" and above);
3. momentum: an evening with the 5-day trend line (ROC5) below zero;
4. fall alarm: an evening with Negative-5 or Cross-EMA Sell;
5. end: the evening on which the newest label of the band changes from rising to sideways or falling.

The chain is complete on the evening of step 5 when evenings t1 <= t2 <= t3 <= t4 <= t5 of the same stock exist, one per
step, with t5 at most 30 trading days after t1.

**Groups, each judged from the evening of step 5** (rule 2a: from the next open; a fall counts as right):

- **chain:** as above;
- **other order:** the observations 1 to 4 all stand in the 30 trading days up to the evening of step 5, but in no such order;
- **without the story:** a fall alarm stands in those 30 days, but at least one of the steps 1 to 3 is missing;
- **every end of a rising phase** (how often and what follows in general). Described as well: a fall alarm in a rising
  phase, from its own evening.

**Measures** at 20 and 60 trading days, independent cases per stock (rule 6), weeks as clusters with `t overlap`: the share
of falls after costs, mean and median result, lowest and highest point, the share with a lowest point of -10 % or deeper, the
share of false alarms (the price higher at the end). Comparison D decides (the other stocks in the same phase on the same
day, rule 23); A and B are shown. The chain is also set against "other order" and "without the story" (difference of the D
values, t from the weeks of both). Without a return: chains per stock and year, the days from the high to step 5 and from
the fall alarm to step 5, and how far the close of step 5 already stands below the highest close since the high.

**Coin-flip prices** (rules 22 and 23), the four worlds of the search period: how often the chain comes there, and what D
shows where zero is right.

**Rule, written before:** the chain holds when D shows at least 1 point (20 days) or 1.5 points (60 days) more fall than the
other stocks in each of the three parts, with a `t overlap` of at least 3.0 over all parts together, and when it is at least
1 point better than "without the story" over all parts together with the same sign in each part (otherwise the story adds
nothing to the fall alarm and the end of the phase). An alarm would need rule 10 as well: the price fell after costs on
average. Fewer than 60 independent cases in a part: no conclusion for it. 2 trials (20 and 60 days). Nothing is varied
afterwards: no other window, limit, step or order.

### Phases, phase changes and phase age with the alarms, chart patterns and situations (written down on 25/12/2026, while the days were counted and before any result was read; the user's question; run, see "Tests so far")

The user's question: does CaSa tell chances and risks more reliably, and send fewer false alarms, when it looks at the phase
of the band (`phases.py`, version 6), at a change of the phase and at the age of the phase? Expected from "Limits of the
method" and the tests so far: no. It is examined anyway, as a search with a test on data kept back. Nothing in the program
changes.

**Days** (`phase_signals.py days`, no result in it): every stock of `neutral` (102), `assets` (45) and `fresh_fx` (81), every
day from day 350 on, each from the days up to it only and with the program's functions: the figures from the last 300 days as
loaded, the phases from the last 500, all situations of the day (`find_situations`), the chart pattern, Chart Activity, the
alarms (`check`: equal to `func.alarm`). No crypto: the program shows no phase without a daily high and low.

**What a day knows** (only this can become a rule):
- phase: the label of the newest piece of that evening's band;
- age: days since the first day of the newest piece, as that evening's band dates it (100 = it began before the shown days);
- change: the first evening whose newest label differs from the evening before, with its kind (six: rising to sideways ...),
  and the days since the last change.

"Before a change" and "the phase as it is drawn later" are hindsight: the price move that changes the phase is the result
that is measured. They are described, marked as hindsight, and never tested as a rule. What can be asked honestly instead:
how often a change follows a signal, against days of the same phase without it (counts, no return).

**Signals** (the first day each): the ten alarms (Positive-5, Activity>6, Oversold, Cross-EMA Buy and Sell, Negative-5,
100-day high and low, Pattern up and down), the situations No. 1 to 30 (complete; early stages apart), a chart pattern that
is forming. Direction: as in `all_alerts.py` for the alarms (Activity>6: the side of the day), the `direction` of a
situation; without a direction only the size of the move and the lowest point.

**Results:** bought at the next open (rule 2a), costs 0.2 %, after 5, 10, 20 and 60 trading days: share right (in the
direction, after costs), mean and median, the lowest point in between (the highest for a fall signal) as a mean and as its
worst tenth, the number of cases, of independent cases (rule 6) and of weeks. 20 and 60 days decide, 5 and 10 are information.

**Three comparisons, always all three:** (A) an ordinary day of the same stock in the same part of the period (rule 4);
(B) an ordinary day of the same stock **in the same phase**: a rising phase may go on by itself, then the signal adds
nothing; (C) the same signal in the other phases. "The phase helps a signal" means: its excess over B in this phase
differs from its excess over B in the other phases.

**Chance:** (1) the results moved against the days by a random number of trading days, the same for all stocks, 500 draws:
p = the share of draws whose best cell of a table reaches the real best one; (2) the whole count on coin-flip prices of
`neutral` (rule 22; one coin per calendar day for all stocks, so they still move together): what the same tables show on
prices without memory.

**Parts, fixed now:**
- search: `neutral` and `assets`, the days up to 30/09/2021 (their 60 days end in 2021). Everything is looked at, chosen and
  tuned here, as often as wished; what is tried is listed with the result.
- test 1: the same stocks from 03/01/2022 on. test 2: `fresh_fx`, other stocks, all years (2022 on shown apart).
- The test parts are opened once, at the end, for a frozen list of at most 12 candidates (signal, condition, horizon,
  direction, kind of statement), written into this file before. No change afterwards; a candidate that fails stays failed.
- `holdout` (rule 21) stays closed unless a candidate passes both tests and rule 10.

**A candidate holds** when in test 1 and in test 2 each there are at least 30 weeks, the effect has the sign of the search
part, and:
- a statement about returns: the excess over B is at least 1 point (20 days) or 1.5 points (60 days), and over both tests
  together `t overlap` is at least 3.0 (12 candidates at 5 %, one-sided, need about 2.9);
- a filter against false alarms: the kept alarms are right at least 3 points more often than all alarms of that kind, their
  excess over A is not lower, and the left-out alarms are not better than an ordinary day (A);
- a statement about risk: the lowest point is at least 2 points deeper (or less deep) than B.

A candidate that holds is a proposal for the user's decision, not an alarm: a release still needs rule 10, the DSR with all
trials and the random test.

**Trials:** the candidates opened on the test parts, plus the ledger.

**The search part and the frozen candidates (written down on 25/12/2026 between 03:15 and 03:30, before a test part was opened;
only the number of days of test 1 had been seen):**

Search part: 122 stocks, 07/05/2018 to 30/09/2021, 100,876 days. Looked at there (`phase_signals_tables.py`, all tables in
`results/phase_signals/tables_real`): the band itself; the phase alone, by age, days since the change, share of falling
stocks and daily range, and the evening of a change by its six kinds; 62 signals and groups of signals by phase (5, 10, 20,
60 days), by days since the change, by kind of the change, by phase and age and by the share of falling stocks (20 and 60
days; 1,482 cells with enough cases at 20 and 60 days); twelve filters; Chart Activity above 4 to 9 and the 5-day trend
line beyond 5 to 15 %; a weighted model (logistic, four levels, two penalties); the striking cells in three pieces of the
search part (to 12/2019, from 01/2020, without 15/02 to 30/06/2020) and against the mean of all stocks of the day.

What it showed, in short: no table has a best cell that tables with moved results do not reach (shift test, 500 draws:
p 0.13 to 0.85; a first version of the test drew only 28 different shifts, because the shortest stock set the range, and
had read p = 0.00 at 60 days: corrected before the candidates were chosen). The phase alone, its age and the evening of a
change say nothing about the return: one of 57 cells per horizon reaches |t| 2 against A, where chance expects three (a
rising phase that began before the shown 100 days: -1.3 points after 20 days, t -2.0). The weighted model sorts the alarms
no better than chance (order within a kind of alarm 0.47 to 0.51 where 0.50 is chance). The deeper low after a falling phase comes from
15/02 to 30/06/2020 (-2.1 points in all, -0.1 without those months). The one theme that keeps its sign in all three pieces:
up signals at a support in a falling phase are followed by less than an ordinary day of a falling phase.

The twelve candidates, the best of the search and the user's own hypotheses (filters, age, change). "Search" is the figure
of the search part with its three pieces; the sign of it is the sign a test part must show:

| No. | Kind | Signal | Condition (known that evening) | Days | Search (to 12/2019 / from 01/2020 / without 02-06/2020) |
|---|---|---|---|---|---|
| 1 | return | up situations at a support (No. 7, 13, 28, the first day each), expected up | newest phase falling | 20 | excess B -2.19, t -3.20, 528 cases (-2.43 / -1.79 / -2.25) |
| 2 | return | as 1 | newest phase falling | 60 | excess B -4.88, t -2.56, 416 cases (-3.55 / -4.50 / -3.06) |
| 3 | return | all rise alarms (Positive-5, Oversold, Cross-EMA Buy, 100-day low, Pattern up) | newest phase falling | 60 | excess B -4.43, t -2.26, 463 cases (-2.15 / -6.64 / -2.53) |
| 4 | return | all fall alarms (Negative-5, Cross-EMA Sell, 100-day high, Pattern down) | newest phase falling and younger than 20 days | 60 | excess B +4.89, t 2.46, 201 cases (+2.63 / +8.27 / +2.09) |
| 5 | return | 5-day trend line first above +5 %, price above the 200-day average, expected up | newest phase falling | 20 | excess B -3.15, t -2.98, 142 cases (-3.55 / -3.38 / -3.38) |
| 6 | return | No. 21 new 52-week high, expected up | newest phase sideways | 20 | excess B -1.15, t -2.05, 363 cases (-1.17 / -1.73 / -1.34) |
| 7 | filter | all rise alarms | keep when the newest phase is not falling | 20 | kept right 55.9 % against 56.3 % of all: -0.4 points (-0.9 / 0.0 / -0.7) |
| 8 | filter | all fall alarms | keep when the newest phase is falling | 20 | kept right 48.8 % against 42.0 %: +6.8 points (-5.4 / +14.5 / -1.5) |
| 9 | filter | all fall alarms | keep when the phase changed to falling within the last 10 days | 20 | kept right 50.8 % against 42.0 %: +8.8 points (-7.4 / +17.9 / -2.7) |
| 10 | risk | every day, no signal | newest phase falling | 20 | lowest point 2.14 points deeper than A (-0.13 / -4.20 / -0.13) |
| 11 | risk | every day, no signal | newest phase falling and younger than 15 days | 20 | lowest point 5.62 points deeper than A (-0.59 / -10.67 / -0.72) |
| 12 | risk | as 1 | newest phase falling | 60 | lowest point 2.86 points deeper than B (-1.43 / -5.42 / -1.40) |

Fixed with the list: a statement about the phase alone (10, 11) is measured against A, because B would be the phase itself.
Candidates 7 to 11 are expected to fail: their search figures come from one episode or have the wrong sign already; they are
tested because they are the plain form of the user's question. Shown in addition, without a say in the verdict: test 2 from
2022 on, each candidate per calendar year, and for the lowest point its mean over the weeks with a t (the rule reads the mean
over the cases, where one crash week with many stocks counts many times). Run: `phase_signals_judge.py candidates` (list in
`CANDIDATES`), once.
Different from the plan above: the coin-flip count runs on `neutral` and `assets` (the search period), not on `neutral` alone.

**The final test (25/12/2026; the test parts opened once at 04:01, every opening in `results/phase_signals/test_opened.txt`):**
test 1 has 128 stocks and 159,368 days, test 2 81 stocks and 174,561 days (100,645 of them from 2022 on); 209 stocks and
434,805 evenings in all; 400 random days were equal to `func.alarm`. Effect: excess over B in points (1 to 6), points of
"right" the filter wins (7 to 9), lowest point against the comparison (10 to 12).

| No. | Search | Test 1 | Test 2 (from 2022 on) | t of both tests | Verdict of the rule |
|---|---|---|---|---|---|
| 1 | -2.19 | -1.40 | -1.09 (-1.42) | -2.20 | fails: t below 3.0 |
| 2 | -4.88 | -0.83 | -2.52 (-1.65) | -2.01 | fails: below 1.5 points, t |
| 3 | -4.43 | -0.63 | -2.03 (-1.59) | -1.45 | fails: below 1.5 points, t |
| 4 | +4.89 | +1.87 | +2.72 (+2.50) | 2.39 | fails: t |
| 5 | -3.15 | -2.24 | -1.58 (-1.86) | -3.38 | **holds** |
| 6 | -1.15 | +0.13 | -0.57 (-0.44) | -0.89 | fails: sign |
| 7 | -0.40 | +0.57 | -1.38 (-0.64) | | fails |
| 8 | +6.81 | -6.55 | -5.38 (-9.13) | | fails: reversed |
| 9 | +8.76 | -7.08 | -4.61 (-7.65) | | fails: reversed |
| 10 | -2.14 | -0.40 | -0.56 (-0.05) | | fails: less than 2 points |
| 11 | -5.62 | -0.85 | -2.33 (-0.90) | | fails: less than 2 points in test 1 |
| 12 | -2.86 | -0.52 | -0.74 (-0.49) | | fails: less than 2 points |

Eleven of twelve fail. The two filters by phase kept the worse alarms in both tests (8: right 39.0 and 37.9 % against 45.5
and 43.3 % of all fall alarms); what they won in the search part came from the months 02 to 06/2020. Nothing about risk
holds. Candidate 5 holds the written rule: after the 5-day trend line first rose above +5 % in a falling phase (price above
the 200-day average) the price was higher 20 days later in 49.5 % (293 cases) and 53.2 % (254) of the cases, against 57.1
and 59.2 % on an ordinary day of a falling phase, with the same sign in each of the 18 year cells. It is no alarm: the
average after it stayed above zero (+0.97 and +0.61 %), so rule 10 is met in neither direction, and `holdout` stays closed.
It concerns a limit CaSa does not use: Positive-5 starts at +10 % and had 33 independent cases in a falling phase in the
search part.

**The coin-flip count, and a comparison that was not neutral (found after the final test):** the whole count on coin-flip
prices of the search period (122 stocks; four worlds with coins of their own, `phase_signals.py days coin` to `coin4`) gave the candidates in a falling phase the sign they have on real
prices. Excess over B there, where zero is right: 1: -1.07 / -1.05 / -0.80 / +0.86; 2: -0.89 / -1.25 / -0.29 / -1.03; 3: -1.11 / -1.09 / +0.61 / -1.04; 4: +3.77 / +0.04 / -0.65 / +0.38; 5: -1.67 / +0.20 / -0.67 / -3.30; 6: -0.63 / -0.95 / -0.37 / -1.06 (means -0.52, -0.87, -0.65, +0.88, -1.36, -0.75). The reason is rule 23, written for it: B is the mean over a
stock's days in the phase, and how many days a phase has depends on what followed. Comparison D was added (the other stocks
in the same phase on the same day, `phase_signals_judge.py neutral`) and the test parts were read a second time for it: the
six return candidates only, no new candidate, no say in the verdict above.

| No. | D: search | D: test 1 | D: test 2 | D: both tests (t) | D on coin-flip prices |
|---|---|---|---|---|---|
| 1 | -1.44 | -0.38 | -0.36 | -0.28 (-0.99) | -0.69 / -0.33 / +0.06 / +0.54 (mean -0.11) |
| 2 | -2.50 | +0.07 | -1.12 | -0.92 (-1.63) | -1.45 / -0.15 / -0.17 / -0.33 (mean -0.52) |
| 3 | -0.70 | +0.80 | -0.69 | +0.09 (0.16) | -1.29 / +0.15 / +0.89 / -0.98 (mean -0.31) |
| 4 | +1.45 | +1.76 | +2.29 | +1.95 (2.06) | +2.20 / -0.98 / -1.15 / +0.73 (mean +0.20) |
| 5 | -2.64 | -1.93 | -0.67 | -1.46 (-2.87) | -1.74 / +0.40 / +1.05 / +0.57 (mean +0.07) |
| 6 | -0.15 | +0.20 | -0.74 | -0.41 (-1.27) | -0.25 / -0.43 / -0.40 / -0.95 (mean -0.51) |

Against D candidate 5 misses the written hurdle as well (test 2 below 1 point, t of both tests below 3.0), and against A it
shows nothing in test 2 (-0.22, t -0.34): the finding is borderline, not robust. Cells with |t| of 2 or more in the five
tables at 20 and 60 days: with D 59 of 1,284 on real prices (4.6 %) against 5.9 / 2.9 / 5.4 / 5.6 % on coin-flip prices; with B 4.7 %
against 2.9 / 1.0 / 1.8 / 1.6 %, the difference being the falling phase at 60 days (the months of 2020). The filters and the risk
statements on coin-flip prices: filter 8 +9.0 / -1.0 / -7.2 / +7.8 points, filter 9 +12.9 / -0.2 / -9.2 / +2.9 (a filter by phase swings by ten points from one
world to the next, because the kept alarms stand in a few weeks); the lowest point after a day in a falling phase -1.1 / -0.5 / -0.2 / -1.6
points, in a young one -4.3 / -1.5 / -0.8 / -2.8: a deeper low after a falling phase also comes without memory (the size of the days stays).

**The band itself (counts, no return; search / test 1 / test 2):** share of the days sideways 53.4 / 53.8 / 54.9 %, rising
31.9 / 26.5 / 27.4, falling 14.6 / 19.7 / 17.6; the newest label changes 11.5 / 12.3 / 11.8 times per stock and year, in
the middle 15 days after the change before. A change is shown late: "sideways to rising" on the evening the new piece is
dated 30 / 22 / 25 days old and the price stands 12.4 / 12.1 / 11.6 % above its start (medians), "sideways to falling" 16 /
21 / 20 days and -9.4 / -10.6 / -9.6 %, "rising to falling" 6 / 5 / 6 days and -8.9 / -6.7 / -7.4 %. The label is the same
20 days later for falling in 30.4 / 34.7 / 31.4 %, rising 48.2 / 42.2 / 43.3, sideways 61.7 / 59.0 / 60.5. An alarm is
quicker than the band: ten days after Cross-EMA Sell in a rising phase the band shows sideways or falling in 87 / 90 / 85 %
(usual 31 / 36 / 35), after Negative-5 in a sideways phase falling in 37 / 42 / 46 % (usual 10 to 13), after Positive-5 in a
sideways phase rising in 53 / 55 / 49 % (usual 15 to 16). An alarm against the phase is therefore no contradiction, and by
the final test no worse alarm.

**Reading (25/12/2026):** the phase, a change of it and its age add nothing to an alarm, a chart pattern or a situation:
no filter, no other limit, no weight, no minimum age, no risk hint for a falling phase. The band stays a description.
Offered to the user, texts only: how often and how late the band changes, and a sentence for an alarm against the phase.
Not to be offered again: a filter or a weight by phase. The test parts of this question are used up; a new idea about
phases needs new data.

### Chart Activity from 0 to 15 and the situation (written down on 23/12/2026, before the run; run, see "Tests so far")

The user's design of 23/12/2026: the points of the five figures are added up without a sign, only for places at the outer edge
of the last 100 days (outer 10, 5, 2 % = 1, 2, 3 points; volume only when high), so nothing cancels out; a second line names
the situation of the day with its own ten points (distance to support or resistance 0-3, move of five days 0-3, volume up
to 2, falling volume takes up to 2 away, what came before 0-2). Definitions: `func.activity_of`, `func.situation`. The two
alarms built on the old score stand on both now: **Activity>6** = first day with Chart Activity above 6 and an upward
situation, price above the SMA200; **Oversold** = a day above 6 whose figures point down within the last 10 days, then the
EMA12 turns up. The limits (6, 8, the edges, the daily ranges) were set by counting days only, before any result was seen.
Two corrections from counting days, also before any result: a value that many days share is no edge (279 of 337,978 days one
point less), and no picture contradicts the last five days (on about 10 % of the days called "strong rise" the 5-day line
was falling: such a day now has no situation).

Expected before the run: no edge ("Limits of the method"; breakouts and turns had none in earlier tests).

- **Script:** `situation.py`. Every day is computed with the functions of the program (250 values, the last 100 as the window),
  on the prices of the exchange, crypto without daily high and low as in the program. 300 random days and 200 days with
  an alarm are compared with `func.alarm`: the two alarms must be the same.
- **First look (rule 22):** the same counts on coin-flip prices: how often each value of Chart Activity and each situation comes and how
  long it lasts. If a situation looks the same on both, it describes chance. The test is run anyway, for a reason
  written down here: two alarms change with it, so old and new have to be compared.
- **Signals (8 trials):** the two alarms, and the first day of each of the six situations (the day before showed another one or
  none). Turn at support, breakout and strong rise expect a rise, the other three a fall. Bought at the next open, 20 and
  60 trading days, result in euro, `common.judge` with all trials of the ledger; `assets` and `neutral` decide, `crypto` is described.
- **Old against new alarms:** `common.compare_methods` per alarm (A = the score until 0.1.42b2, `old_score.py`, limit 6; B = the
  new definition). The switch is made because one number should explain message and alarm, not because of a gain. An alarm
  measurably worse in B is shown to the user before a release.
- **For information, nothing is chosen from it:** the result of the first days with 8, 9 and 10 points.
- The ledger counts 10: the old form of the two alarms stands next to the new one and could change the user's choice.
- No other limits, points or pictures are tried on these results.

### Further situations from the books (written down on 23/12/2026, before counting; counted, no result looked at)

The user's wish of 23/12/2026: the line Situation always stands in the message, a chart pattern can be a situation, and the
literature is searched for more. They are **descriptions**: no returns are computed, so nothing here is a trial, and none
of them starts an alarm. They have no points: a gap
is there or not. They are looked for only on days when none of the six fits, in this order, the first one that fits is shown.
Definitions: `func.other_situation`. "Range" = average daily range (ATR14).

| Name | Rule | Source |
|---|---|---|
| double bottom (top, ...) completed | `func.chart_pattern`: broken out within the last 5 days, the price still beyond the neckline | ChartSchool; rules of 14/12/2026 |
| failed breakout / support regained | one of the 5 closes before today was beyond the zone (as it was 10 days ago), today's close is back on the near side of it | Wyckoff's upthrust and spring (ChartSchool, "The Wyckoff Method") |
| gap up / gap down | today's low above yesterday's high (high below the low less the dividend) by at least half a range, volume at least 1.5 times the usual; not for crypto (no daily high and low) | ChartSchool, "Gaps and Gap Analysis": common gaps come on low volume or with a dividend |
| new 52-week high / low | highest (lowest) close of 250 days, the last one at least 20 days ago | George and Hwang 2004 (ranking by nearness to the 52-week high) |
| record volume | the highest volume of the last 100 days | Gervais, Kaniel and Mingelgrin 1998 (volume of the day among the top 10 % of 50 days); Wyckoff's climax |
| back at the old resistance / support | the zone as it was 30 days ago was passed by at least one range since; now the close is inside it or within half a range beyond, and it never closed on the other side again | ChartSchool, "Support and Resistance"; Bulkowski's throwback (30 days; his pages refuse automated reading, only search summaries read) |
| double top (bottom, ...) forming | `func.chart_pattern`: all points there, the price within one range of the neckline | as above; no direction, because it is not confirmed |
| narrow price range | the Bollinger bands (20 days) are narrower than on each of the last 125 days | ChartSchool, "Bollinger Band Squeeze" (near the low of six months); says nothing about the direction |

- **Check (counting only):** share of the days per name on real and on coin-flip prices (rule 22), `situation.py more`. A name that
  stands on more than 5 % of the days is no news: its limit is tightened or it is left out, and that is written here.
- **Counted on 23/12/2026** (134 assets, 296,344 days; real / coin-flip days in %): completed pattern 0.9 / 0.9, failed breakout
  2.7 / 2.6, support regained 1.8 / 1.9, gap up 0.15 / 0.17, gap down 0.15 / 0.15, 52-week high 0.35 / 0.34, 52-week low 0.13 /
  0.18, record volume 0.3 / 0.35, back at the old resistance 2.8 / 3.0, old support 3.0 / 2.8, pattern forming 1.4 / 1.5, narrow
  range 2.0 / 2.0. None above 5 %, no limit was changed. One of the six stands on 11.7 % of the days, a further one on 15.6 %:
  on about 27 of 100 days the line has a name. The coin-flip days show the same shares: the names describe a day, chance makes
  them just as often. 48 random real cases (four per name) were looked at as charts: the name fits the picture.
- **Left out:** RSI divergence, island reversal, outside day and NR7 (no original with a rule read), flags and triangles (CaSa
  does not detect them), the price crossing its SMA200 (line 1 of the table and the alarms say it).
- Expected if someone tests them: no edge. Patterns, breakouts, the retest and the ranking by the 52-week high had none here.

### The situation without points (23/12/2026, on the user's word; counted, no result looked at)

Replaces both sets of rules above in the program (`func.find_situation`); they stay in `backtests/old_situation.py` for the
tests made with them. Reason: faults found by counting 296,344 days. The high or low of the whole period counted as a zone even
when it was days old (33 % of the breakouts, 56 % of the failed ones); a breakout with clearly falling volume could not reach its 8
points; only 15 % of the failed breakouts had a shown breakout before, because each looked at another zone.

- **Level:** a zone of `support_resistance` where the price has turned at least once; the high (low) of the whole period only when
  it is 20 days old. The 20 days are an assumption set by looking at charts and counting, not a finding.
- **Range:** ATR14 of the evening before the event, so that a very large day does not raise its own limit.
- **Breakout / fall below support:** a close at least 0.5 ranges beyond the zone as it was 1 to 5 days before, no close beyond it in
  the 20 days before the move. **Failed / regained:** within 10 days a close on the old side of the same zone.
- **Turn:** 4 ranges away from the zone within the 20 days before, a low (high) within a quarter range of it, no close on its far side,
  within 10 days a close 1.5 ranges away again. Looser limits (3 ranges, 1 range) gave 9.3 turns a year per asset and were not taken.
- **Strong rise / sharp fall:** 4 ranges within 5 days. **Gap:** as before, but without a condition for the volume (it is named).
- **Crypto:** 250 values are about eight months, so "250-day high". The other names and sources: as above.
- **Shown:** the newest event, for up to 5 days while the price confirms it; states (back at an old zone, forming, narrow) only
  without an event.
- **Counted** (`situation.py now`, 134 assets, 250 days each, 33,500 days; real / coin-flip days in %): breakout 4.5 / 4.0, fall below support 2.9 / 3.1, turn at support 4.3 / 4.2, turn at resistance 4.3 / 4.4, strong rise 0.9 / 1.3, sharp fall 0.7 / 0.8, failed breakout 1.1 / 1.0, support regained 1.0 / 0.7, pattern completed 1.0 / 1.0, gap up 0.5 / 0.5, gap down 0.5 / 0.4, new 52-week high 0.4 / 0.4, new 52-week low 0.1 / 0.2, new 250-day high 0.0 / 0.0, new 250-day low 0.0 / 0.0, record volume 0.6 / 0.7, back at the old resistance 2.0 / 2.6, back at the old support 2.2 / 1.8, pattern forming 1.6 / 1.5, narrow price range 2.1 / 2.0. The line has a name on
  31 of 100 days. 92 % of the failed breakouts follow a shown breakout. No returns were computed, so this is no trial; the
  equal shares say that chance makes the names as often, not that a test for gains was run.
- **Known gaps:** a breakout that falls back after the tenth day gets no name; whether the names fit what a person sees was not measured.

### The full life of a breakout, higher low (written down on 23/12/2026, before counting; no result looked at)

The user's go for step 2. All limits use the range of the evening before the break (it stays the same for the whole life). Up; down is the
same turned round.

- **Failed breakout:** as above, a close on the old side of the whole zone within 10 days.
- **Breakout lost** (down: support regained): the same close on day 11 to 40. The line names the days since the break.
- **Breakout held** (down: fall below support confirmed, because "support held" would read as the opposite): after the break a close at least one range beyond the zone, within 30 days of the break a close at
  most half a range beyond it or inside it, never one on its old side, then within 10 days a close one range beyond it again.
- **Run out:** none of this within its time: no name, the watch ends.
- **Higher low / lower high:** turning points of the closes (`swing_points`: a low counts once the price has risen two ranges from it). The first low was
  the lowest close of 60 days after a fall of at least 6 ranges; the second one at most 60 days later and at least half a range higher. It is
  named from the day the second low counts, for up to 5 days, while the price stays above it.
- **Check (counting only):** share of the days on real and coin-flip prices, `situation.py now`; no name above 5 % of the days; random real cases
  looked at as charts.

**Counted** (134 assets, 250 days each, real / coin flip, % of the days): breakout held 1.2 / 1.5, fall below support confirmed 1.0 / 0.8, breakout lost
0.8 / 1.0, support regained 1.7 / 1.4 (with day 11 to 40; before 1.0), higher low 1.4 / 1.3, lower high 1.5 / 1.1. A name on 35.5 / 35.2 % of the
days (before 31). Each comes about once a year per asset. 18 random real cases looked at: each showed what its name says, one (a breakout held at a
lower zone while a higher one was just lost) is hard to read. `find_situation` takes 11 instead of 23 ms (smaller slices, `has_daily_range`), 432
windows with identical zones. No return computed.

### Activity>6 without the situation (counted on 23/12/2026, no result looked at)

The user's word: Chart Activity triggers in general, the user judges the day by the line Situation. Activity>6 is now the
first day above 6, without a direction, a situation or the SMA200. Counted on the days of `situation.py` (134 assets, ten
years), starts a year per asset: before 2.6; now **6.8** (stocks 6.8, crypto 6.9), the figures point up on 47 % and down on
50 % of them, one of the six situations stands on 92 %. For comparison: only above the SMA200 4.0; with a pause of five days
5.8. No returns were computed, so this is no trial; without a direction there is nothing to predict. 500 days compared with
`func.alarm`: none different (`situation.py check`). The results above ("Activity>6") belong to the earlier rule.
**Scripts that call `func.alarm`** (`all_alerts.py`, `cyclical_alarms.py`, `rsi_method.py` and others) count code 141 as a rise signal: run
again they would mix the new rule with the old expectation. Take 141 out of their lists first.

### RSI14 crosses 60 or 40 with the EMA20 (written down on 23/12/2026, before the script; run, see "Tests so far")

The user's question: can CaSa learn something from a public TradingView indicator ("RSI Cross & EMA Alert")? Its rules,
unchanged: **up** = the RSI14 crosses above 60 and the close is above the EMA20; **down** = the RSI14 crosses below 40 and the
close is below the EMA20. It reads the RSI as momentum (Cardwell, Brown), not as "overbought".

- Figures from the prices of the exchange, at the close of the day; bought at the next open, 20 and 60 trading days,
  result in euro, against the usual day of the same asset (`common.judge`); `assets` and `neutral` decide.
- Counted without a result: how many signals the EMA20 leaves out (when the RSI14 crosses 60, the price should almost
  always stand above the EMA20 anyway), and how many signals a year an asset gives.
- 2 trials (up, down). No other limits (55, 65 ...) are tried.

### What stands before a rise (written down on 23/12/2026, before the script; run, see "Tests so far")

The user's question: which conditions of the technical figures come most often before a rise, and in which ranges
must they be, so that a message could name the frequency of a rise? Expected before the run: no usable difference
("Limits of the method"); a frequency is asked here, not an alarm.

- **Rise:** bought at the next open, the close after 60 trading days is more than the costs (0.2 %) higher. For
  information: after 20 days, the mean change, and how often +10 % and -10 % (daily closes) were reached first.
- **A frequency alone says nothing:** most days are followed by a rise. So every share is compared with the share of
  the same asset over the same years ("usual"), and the days before large rises (+20 % and more in 60 days) with
  the days before large falls (-20 % and more).
- **Figures (20), known at the close of the day:** RSI14; price against SMA200, SMA7; slope of the SMA200 (20 days);
  EMA12 against EMA26; place in the Bollinger Bands and their width; ROC5; change over 20, 60 and 250 days; distance
  to the 52-week high and to the 100-day low; VMA7 against the 60 days before; VROC5; volatility (60 days); Chart
  Activity; 60-day change against the mean of all stocks of the list; place between S1 and R1; the market (SPY)
  against its SMA200. Each in five ranges with about the same number of days, limits from the search part, rounded
  before use, without looking at a result. Not included: chart patterns, trend turns, base breakouts, Fear & Greed,
  company figures (tested before).
- **Ratios between figures (12 more; added the same day, still before the first run: the user asked for combinations,
  ratios and new approaches):** 5-day change in its own usual moves; 12-month change per volatility (Barroso &
  Santa-Clara 2015); volatility of 20 against 120 days; how straight the way of 60 days was (net change against the sum
  of all moves); many small or a few large steps in 12 months (Da, Gurun & Warachka 2014); share of the volume on rising
  days (20 days); how closely volume and price change go together (60 days); where the close lies between low and high
  (10 days); change of the RSI14 in 5 days; pace of 20 against 60 days; days since the 52-week high; share of all stocks above
  their SMA200. Together 32 figures, 160 conditions.
- **Days:** the last trading day of every week (the 60-day windows overlap anyway).
- **Search part:** `neutral`, results that end before 01/01/2022. Chosen there, by the t value of the excess over
  calendar quarters: the 5 best single conditions, the 5 best pairs and the 5 best sets of three (the 200 best pairs with
  every third condition), each set of figures once, at least 500 days in at least 12 quarters. Plus three ways to use all
  figures at once, each with the top fifth of its days: (a) a model that weighs all conditions (logistic regression with a
  penalty), (b) learning trees that also see combinations (200 small trees of two questions, one after the other), both with
  their setting chosen by leaving out one year at a time, (c) similar days: the 500 days of the search part that are most
  alike in all 32 figures, and how often a rise followed them.
- **Luck in the search:** 500 times the results are moved against the figures by a random number of weeks, the same
  for all stocks; how often is the best single condition (the best pair) of such a draw at least as good?
- **Check part, looked at once:** from 01/01/2022, (1) the same stocks, (2) other stocks: `fresh_fx` and the stocks of
  `assets` that are not in `neutral`. Crypto and ETFs are described only (too few).
- **A condition holds** when in both check groups the share of rises is at least 5 points above usual and the
  lower end of the range over drawn calendar quarters (level 1 - 0.05 / 18) is above 0. Only a condition that holds is judged
  as a purchase (`common.judge`). Otherwise CaSa shows no frequency.
- **For information**, nothing is chosen from it: the rank correlation of the excess of all 160 conditions between the search part and
  the check groups.
- **Trials:** 18 in the ledger (what is taken to the check part). The 160 single conditions, all pairs and sets of three were looked
  at only in the search part; the check part was used by earlier tests, so it is not untouched.

### Warnings as information about risk (written down on 20/12/2026, before the script; run, see "Tests so far")

The project review's advice ("Limits of the method"): a warning cannot pass rule 10, which asks for a fall after
costs. It can still say something true: after it, the price fell deeper on the way than usual. That is a
statement about risk, not about direction, and nothing is bought or sold on it.

- **Signals, 3 trials:** the three warnings Cross-EMA Sell, Negative-5 and 100-day high. One measure each, no
  variants. The five buy signals are printed for comparison and decide nothing (no trial).
- **Events:** the saved events of `data_correction.py` (`new`: the program's code and prices of 20/12/2026).
  Nothing is searched again. Independent cases per asset (rule 4), `assets` and `neutral`; `crypto` is described
  only.
- **Measure:** the lowest point = the lowest daily low of the 60 trading days after the entry (next open),
  against the entry price, in % - the raw low, whatever direction the signal expects. Baseline: the mean lowest
  point of all days of the same asset in the same half outside the 60 days after each of these signals
  (`common.outside_windows`). Per case: deeper = baseline minus case, in points (positive = the price fell
  deeper than usual). One value per calendar week (rule 6).
- **Rule (risk information, all four must hold):**
  1. `deeper` is at least **2 points** on average in **both halves**, in `assets` **and** in `neutral`;
  2. at least 30 weeks per half (otherwise "too few independent cases - no conclusion");
  3. the deflated Sharpe ratio of the weekly `deeper` series over the whole period is at least 0.95 with all
     trials of the ledger including these three (174), in both universes;
  4. `t overlap` of the whole period is at least 2 in both universes.
- **Printed for the reading, deciding nothing:** the same for the highest point of the 60 days (`higher`). When
  the highest point is higher than usual too, the signal marks a wider range of prices (more volatility), not a
  one-sided danger, and any text built on it must say so.
- **Expected:** volatility comes in clusters (Engle 1982 and Bollerslev 1986, textbook knowledge, not read), so a
  wider range after a sharp fall (Negative-5) would be no surprise; for the two trend signals the review's
  recalculation saw little.
- **What follows:** a passed signal may get one sentence in its message, e.g. "after this warning the lowest
  point of the next 60 days was on average x points deeper than usual" - built only on the user's go, never a
  sell recommendation. A failed one stays as it is and is not tried again with another horizon or threshold.

### What a test can see: overlap-robust t and the excess needed (written down on 20/12/2026, before the code)

From the project review of 20/12/2026 (an independent recalculation on the saved events). Two figures for
information; they change no decision, no rule and no hurdle, so this is no trial.

- **`t overlap`** next to `t` in every table (`common.overlap_t`). The weekly excess series is not independent:
  a 60-day result of one week shares most of its days with the next weeks (lag-1 autocorrelation 0.2-0.3 in
  `neutral`), and the baseline of the same asset does not remove a market move. `t overlap` is the mean divided
  by a Newey-West standard error with Bartlett weights over horizon / 5 weeks (12 for 60 days), the
  autocovariances taken by calendar distance (weeks without a case are gaps, not neighbours); never larger than
  the plain spread allows, i.e. `|t overlap| <= |t|`. Expected: lower t values, e.g. the 100-day low in
  `neutral` from 2.14 to about 1.4.
- **`needed`** in the decision line (`common.needed_excess`): the mean weekly excess this kind would need for
  DSR 0.95 with its number of weeks, its weekly spread and the number of trials: spread x (expected best Sharpe
  ratio of N trials under "no edge" + 1.645 / sqrt(weeks - 1)). An approximation (skewness and fat tails left
  out). It says what the test could have seen: an alarm with `needed` 4 points cannot show an edge of 2.
- Check: synthetic series with a known first-order autocorrelation (the robust standard error must be larger
  than the plain one by about sqrt((1 + rho) / (1 - rho))), a series without it (about equal), and `needed`
  against `deflated_sharpe` (a series shifted to `needed` gives a DSR of about 0.95). Then
  `rejudge_alarms.py` again for the printed figures; the decisions must be the same as before.

### Comparing two methods (written down on 20/12/2026, before running)

Finding M4 of the external review, the user's go: rule 10 alone does not tell chance from effect (a decision of
rule 10 can flip with a tiny change, e.g. the 100-day low in `assets`: +2.1 / +2.4 points in the halves, +0.8 over
all at t 0.6), but the two comparisons of methods so far (data correction, trading currency) used such a flip as
their criterion. From now on a comparison of two ways to compute the same signals (method A against method B, not
a new signal, no trial) is judged like this:

1. Per alarm, both sides as `common.validation_cases` gives them (independent cases, excess over the baseline
   after the horizon, 60 days).
2. **Difference B minus A** of the mean excess, with a **95 % range** from a bootstrap over calendar weeks
   (`common.compare_methods`): the weeks with a case on either side are drawn with replacement (2000 draws, the
   same weeks for both sides, so a market move that hits both counts once), and the range is the 2.5 and 97.5 %
   point of the drawn differences.
3. **Verdict:** a range above 0 = B is better, below 0 = B is worse, with 0 inside = no measurable difference.
   An alarm with fewer than 30 independent cases on a side: no conclusion. A switch to B needs no alarm with B
   measurably worse; whether a switch without a measurable gain is made is said beforehand in the test's own line.
4. **Check first:** synthetic data, one side with a built-in edge of 3 points more on the same events: the range
   must lie above 0 in at least 9 of 10 seeds; two sides with the same distribution: the range must contain 0 in
   at least 8 of 10 seeds (tests/test_backtest_power.py).
5. **Then, for information only:** the two currency comparisons of 20/12/2026 again with this rule (euro = A,
   trading currency = B). Their decisions stay; the result goes into the table below.

### Baseline without the signal windows, market figure (written down on 20/12/2026, before running)

Finding H2 of the external review: the baseline of rule 2a (every day of the same asset) also contains the days
after each signal, so a real edge raises its own baseline and is measured too small (in the review's model by 20
to 25 %). Two changes in `common.validation_cases`, so for every test that uses it:
1. The baseline of an asset leaves out the days from each event of the same test (all events of the kind, not
   only the independent ones) up to `horizon` trading days after it. The rest is unchanged (same part of the
   period, same execution and costs). An asset with no baseline day left gives no case, as before.
2. For information, next to it: the **market figure** of the event study - the result of the case minus the mean
   result of all assets of the universe bought on the same day (`market excess %` and its t in the table). It
   does not decide: rule 10 and the DSR stay on the asset's own baseline. Whether it should decide is a later
   question with its own registration.

Check before it counts (a test in `tests/`, `backtests/power_check.py`): synthetic prices of 50 assets over 10
years with about 3 signals per asset and year, each followed by a built-in drift of 6 points over 60 days, the
baseline computed from the same prices with `common.baseline`. Passed when the measured excess is at least 5.4
points (90 % of 6) with the new baseline; for information the old baseline's figure.

Then the eight alarms of the program are run again (`all_alerts.py`, universes `assets`, `neutral`, `crypto`)
with the repaired hurdle and the new baseline: a decision that changes is reported; nothing is released or
switched on without the user's word. No new trial: the alarms are the same, only the measurement is corrected.

### The release counts the overlap; the days before a signal stay (21/12/2026)

From the external re-check of 21/12/2026 (H2 rest, NEU-2), the user's go of 21/12/2026. No new signal, no trial.
Written down before the code; the first part was tried, failed on real data and was taken back.

**Kept: overlap in the release** (NEU-2; `common.effective_weeks`, used by `judge`). The 60-day results of
neighbouring weeks share most of their days, so the weeks are not independent. The DSR and `needed` count the
weeks as weeks x (t overlap / t)^2 - both the spread of the Sharpe ratio under "no edge" (1 / weeks) and the
root in the DSR; never more than the plain number. Scripts that call `deflated_sharpe` themselves
(`dip_vs_trend.py`, `pattern_exit.py`, `rank_52w_momentum.py`) keep their figure until they are run again.
Check (`tests/test_backtest_power.py`): a weekly series with a first-order autocorrelation of 0.5 gets a lower
DSR than with the plain count, a series without one the same within 0.02. The eight alarms again from the
saved events (`rejudge_alarms.py`): the weeks count as 45 to 75 % of their number (e.g. 277 as 142), the
needed excess rises (stocks 2.5 to 8 points), **no decision changes, nothing is released.**

**Tried and taken back: a comparison without the days before a signal** (H2 rest). The re-check is right that
the baseline still contains the `horizon` days before each event, whose result reaches into the signal window:
on synthetic prices with a built-in drift of 6 points and signals at least 60 days apart (about 3 a year) the
own baseline measures 1.7. Two repairs were built: (1) the mean of the assets with no event within one horizon
before or after the day - for such a signal no asset is left; (2) the universe's result read at "no signal
window in the next `horizon` days" (a line through all assets, result against the share of those days inside a
window). (2) passed the synthetic check (5.8 of 6; 0.3 and -0.4 without a drift) and **failed on the real
events**: Cross-EMA Sell +12.3 points with t 11.5 in `assets` and +7.5 with t 16 in `neutral`, Score>8 +5.6
and +3.7 - where the own baseline, the plain market figure and the random test (p 0.75 to 1.0) all show
nothing. The reason is look-ahead: in the synthetic prices a signal comes by chance, in real prices it is
caused by the price move the comparison is about. An asset "without a sell signal in the next 60 days" is one
that did not fall. Any rule that leaves out days because a signal follows them selects by the outcome.
So rule 4 stays as it is since 20/12 (the days after an event are left out, the days before it stay), the
plain market figure stays information, and the synthetic case is a known limit (test
`test_known_limit_a_regular_frequent_signal_is_measured_too_small`): a signal that comes regularly and often
is measured too small, because a day far from the last signal is close to the next one. For a trader that is
also true: buying on such a day is nearly as good as waiting for the signal. Do not offer this repair again.
(The figures of the failed attempt: local `rejudge_clear_market_failed.csv`, not kept in the repository.)

### The market figure as a condition of the release (written down on 21/12/2026, before the code and the run)

From the external re-check of 21/12/2026 (H2 rest), the user's go of 21/12/2026. No new signal, no trial: the
release gets one more condition, so it can only become stricter.

**Rule.** An alarm is released only when it also holds against the market. Next to rule 10 (the asset's own
baseline), the market figure of the longest horizon (`market excess %`: the result in the alarm direction minus
the mean of all assets of the universe bought on the same day, mean over the calendar weeks) must be, in both
halves of the period,

- at least 1 point when rule 10 found an economic edge (the same limit as rule 10),
- not below -0.5 points when rule 10 found a risk edge (the same limit as rule 10).

A half without a market figure (fewer than three weeks, or no other asset on the day) counts as not passed.
The days before a signal stay in every comparison (tried and taken back, see the section above): the market
figure compares assets on the same day and selects nothing by what follows.

**Why.** The own baseline answers "better than an ordinary day of this asset". A signal that fires when the
whole market is about to rise passes it without any edge of its own; the market figure is then near zero.

**Known cost.** In a small universe the market mean is mostly the asset itself: for crypto (few coins) a
release becomes close to impossible. That is accepted: a signal that cannot be told from its market is not
released.

**Check before the run** (`backtests/power_check.py`, `tests/test_backtest_power.py`): (1) `decisions()` of
the power check counts the weeks with their overlap as `judge` does (it did not since 21/12/2026, so the check
did not test the rule in force); (2) a synthetic signal that rises only with the market (all assets share a
market move, the signal fires before the strong ones; about 6 points over the own baseline, none over the
market) must not be released in any of 12 seeds; (3) a built-in own edge of 6 points must still be released in
at least 10 of 12 seeds, an edge of 0 in none.

**Then** the eight alarms again from the saved events (`rejudge_alarms.py`); every changed decision is
reported to the user, nothing is switched on or off without the user's word. Expected: no change, because no
alarm is released today.

**Result (21/12/2026, after the code; `common.market_check`, `release(..., market=)`, `judge`).** Power check
over 12 seeds, now with the overlap and the market condition: an edge of 0 points released 0/12, of 2 points
1/12, of 4 points 11/12, of 6 points 12/12; kinds without an edge 0/84. The signal that only rises with the
market (+5.4 points over its own baseline) released 0/12 - rule 10 alone calls it an economic edge in both
halves. The eight alarms again (`rejudge_alarms.py`): no figure changed, **all 24 decisions stay "not
released"**; in 4 of them the text now also names the market figure (e.g. crypto Score>8: market excess
+0.0 in one half).

**Noted, not changed:** `dip_vs_trend.py`, `pattern_exit.py`, `rank_52w_momentum.py` and `risk_warnings.py`
call `deflated_sharpe` without the overlap and `release` without the market figure; they keep their results
until they are run again, and then use both.

### Repair of the release hurdle (written down on 20/12/2026, before running)

The external review of 20/12/2026 (finding H1) showed that `common.judge` took the spread of the Sharpe ratios
from the variants of the running test, but the number of trials from the whole ledger. Repair (rule 9 above):
`common.deflated_sharpe` takes the spread under "no edge", 1 / (number of weekly values), unless a script gives
its own; `judge` and the scripts that called it with their own spread (`dip_vs_trend.py`, `pattern_exit.py`
with 0) use it. `rank_52w_momentum.py` (yearly figures) stays as it is until that test is run again.

Check with synthetic prices before it counts (a test in `tests/`, run at every change of the release logic):
50 assets over 10 years, 8 kinds of signal, each with about 12 cases per asset, 60-day results drawn from a
normal distribution with a spread of 15 points, the baseline 0; one kind with a built-in edge, seven without;
179 trials. Passed when (1) a built-in edge of 6 points is released, (2) none of the seven kinds without an edge
is released, both for two different seeds; (3) for information: how often edges of 0, 2, 4 and 6 points are
released over 12 seeds, with the old and the new spread.

Earlier tests: no test is run again for this. From the saved results the decisions are read whose only failed
point was the DSR; a test that also failed rule 10, the PBO, the random test or had no data report stays as it
is. No new trial (no new signal).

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
| Volume without a price direction (written down 20/12/2026, before running; found in a review of a message: price score 10/10 with a flat price) | not a new signal: the alarms again after a correction of the score. In `tech_analyse2` (5-day move and its volume) and `tech_analyse3` (7-day average and its volume) the volume strengthens the direction of the price: plus with a rise, minus with a fall, 0 with low volume. With a neutral price signal (0) the code took the rise branch, so high volume alone gave up to +3 points per pair. Counted before the change on the price files of 20/12/2026 (no result of a signal looked at): 14.7 % of the days in `assets`, 15.3 % in `neutral`, 13.8 % in `crypto`, on average 2 points; about one Score>8 signal in seven comes from it. New: a neutral price signal gives 0 volume points. Old code (v0.1.33) and new code on the same prices (the price files of 20/12/2026 of `assets`, `neutral` and `crypto`, no new download), otherwise exactly as `all_alerts.py` and `data_correction.py` (walk forward day by day, func.alarm + func.filter, all alarms switched on, Positive-5 at 10 %, 20/60 days from the next open, baseline of the same asset, independent cases; no trades) | reported per alarm and universe: signals old and new, how many came, went or stayed, and the excess over the baseline after 60 days (independent cases, all and both halves) with the decision of rule 10, old and new. No trial and no choice between variants: the correction is made because volume without a direction is not a rise, not because of a result; it is kept whatever comes out. If a decision of rule 10 changes, it is reported to the user and no alarm setting changes without their word | `volume_correction.py` |
| Limit of Score>8 after the second ROC5 term left the score (written down 21/12/2026, before running; the user's word "determine Score > 8 anew with a backtest") | not a new signal and no search for a return: the score lost up to 3 points (range -15..+15 instead of -18..+18), so the same limit 8 is reached less often. The question is only which limit keeps the alarm about as frequent as before. Prices: the files of 20/12/2026 (`prices_*_v3.pkl`, no download). Per asset and day, as the alarm does it: the score of the last 100 values and of the 99 before today (`func.score_signals`, `tech_analyse1-3`); old score = the sum plus the points of ROC5, new score = the sum. A signal day: the score is above the limit, the value before was not, and the price is not at or below its SMA200 (`func.alarm`; the once-a-day filter is left out, it is the same for all variants). Counted: old score with limit 8, new score with the limits 5, 6, 7 and 8; in the same way, as information, the days with a score at or below -8 (old) and -5 to -8 (new) for "Oversold, turning up" (its turn of the 12-day average is not rebuilt) | **the limit whose number of signal days in `assets` and `neutral` together is nearest to the old number** (each stock once; a tie: the higher limit); `crypto` and the share of the new signal days that were old ones too are information. **No return is computed**, so it is no trial and no result can favour a limit; the limits of the method say that a return could not decide between them anyway. The Oversold limit and the limit of "important" (above 5) are not changed by this test: the user decides after the numbers | `backtests/score_limit.py` |
| Comparison window of the score: 100 days, five years, five years of the same market phase (written down 22/12/2026, before running; the user's word "check with a backtest" on a proposal from another AI chat: the 100-day window takes on the character of the running phase, e.g. an RSI of 45 counts as high inside a downtrend) | the internal score as CaSa builds it (points -3..+3 from the position of RSI14, SMA7, VMA7, ROC5, VROC5; sum without the second ROC5 term), with four windows for the position: **A** the last 100 values (CaSa today, the reference); **D** the last five years (1,260 values, crypto 1,825); **E** the days of these five years in the same phase as today (`func.trend_phase`: bullish = price and SMA50 above SMA200, bearish = both below, else transition; with fewer than 60 such days: as D); **G** the weighted position 0.2 A + 0.3 D + 0.5 E, as the proposal names it. In the long windows SMA7 is taken as SMA7 / SMA200 - 1 and VMA7 as VMA7 / mean volume of 60 days (absolute prices and volumes of five years cannot be compared); A stays as it is. Every position uses only values up to its day. Prices: `prices_*_v3.pkl` of 20/12/2026, no download; judged are the days that have a full five-year window, the same days for all four. Two signals per window, as in CaSa: **rise** = the score is above the limit and was not the day before, price not at or below its SMA200; **oversold** = the 12-day average turns up and the lowest score of the ten days before was at or below minus the limit (the scores of the full windows of these days; CaSa shortens today's window instead - the same for all four). Limits: A 6 and -6 (the count of 21/12/2026); D, E, G the whole number whose count of signal days in the stocks is nearest to A's, fixed before a return is read. **Not run** (each would be more trials): 250 days and three years (between A and D), the mix of 100 days and five years without phases, new indicators of the proposal (ATR, drawdown, AVWAP: own tests), six phases, a 120-day horizon | rules 9 and 10 with `common.judge`: 60 days from the next open, baseline of the same asset, independent cases, `assets` and `neutral`; crypto as information. Trials: 4 windows x 2 signals = 8 (A counted too: its score and limit are new). **A window replaces the 100 days only if one of its signals is released in both stock lists and the same signal of A is not**; otherwise nothing changes. Information without a decision: the share of the three phases, the median RSI per phase, how often the RSI points of A and E have opposite signs, and the rank correlation of each score with the plain return of the next 60 days. **Expected, said before the run ("Limits of the method"): no release** - an advantage of 1-3 points cannot pass the hurdle with these prices, and every alarm built on this score measured about zero | `backtests/score_window.py` |
| What a trend turn looks like, real and failed (written down 23/12/2026, before running; the user's question: "what typically happens at a trend turn - a steady rise supported by volume?") | a description with a control group, no signal. **Decision day** = the first close at least 10 % above the lowest close of a downtrend; a downtrend = a close at least 20 % below the highest close of the last 120 days (counted from the last turn on). **Real turn** = the close reaches 25 % above that low before a close below it; **failed** = the close falls below the low first (the downtrend goes on, a new low can give a new decision day); neither within 250 days or before the data end: left out and counted. A rise of 25 % on the decision day itself is left out. **Seven marks, all known on the decision day:** (1) *the user's idea*: steady and with volume = (2) and (3) together; (2) steady = the largest single day's share of the rise since the low is at or below the median; (3) volume = mean volume of the days after the low / mean volume of the 60 days up to the low, above the median; (4) buyers' days = mean volume of the rising days / mean volume of all days after the low, above the median; (5) selling climax = the highest volume of the five days up to the low / mean of the 60 days up to the low, above the median; (6) RSI divergence = RSI14 at the low at least 3 above its lowest value since the high of the downtrend; (7) the 200-day average is higher than 20 days before. Medians over all decision days of both lists, fixed without looking at the outcome. Prices: `prices_*_v3.pkl` of 20/12/2026 (no download), `assets` and `neutral`; no crypto (six coins). **Described without a decision** (hindsight, no trial): the median path of price and volume from 40 days before to 60 days after the low, days from the low to the decision day, to Cross-EMA Buy and to the 200-day average with the rise by then, how often a real turn came back to within 3 % of its low after the decision day. For comparison: a price without memory and without drift reaches +25 % before the low from +10 % in 43 % of the cases | a mark "tells real from failed" only when the share of real turns with it is at least **10 points** above the share without it in **both halves** and in **both lists**, and the 95 % range over calendar months, widened for seven marks (99.3 %, bootstrap of whole months), leaves out 0 in both lists. Mark (1) is also judged as a purchase at the next open (rules 9 and 10, `common.judge`, 60 days). 8 trials. **Nothing is built from a passed mark without the user's word**; a failed one is not tried again with other limits. **Expected, said before the run:** no mark passes - the slope and volume test (20/12/2026) and the test of the trend turn (09/12/2026) found nothing, and months with many turns (2020, 2022) count as one case each | `trend_turns.py` |
| Crypto Fear & Greed (written down 20/12/2026, before running; step 5 of the review of the AI evaluation, the user's go of 20/12/2026) | is the Alternative.me Crypto Fear & Greed index more than background? Bitcoin (BTC-EUR, Yahoo daily bars of the price file of 12/12/2026) and the whole history of the index (`limit=0`, one call, saved in `backtests/results/`; daily since 01/02/2018, a few days missing). The value dated d is published at 00:00 UTC of d, when Bitcoin's bar d−1 closes: the signal row is bar d−1, bought at the open of bar d (rule 2a). Two variants, fixed: **V1 extreme fear** – the value falls below 20 (below 20 on d, at least 20 on the value before); **V2 recovery** – the value rises above 25 (above 25 on d, at most 25 before) after a value below 20 within the 30 days before d. Rise expected for both. 20/60 values (decision on 60, rules 3 and 10), 0.2 % costs, the baseline of Bitcoin in the same half (rule 4), independent cases and weekly clusters (rule 6), data report, DSR with 2 trials plus the ledger, random test (`common.judge`). In addition the **same market phase**: each independent case of 60 days also against the mean of the baseline days of the same half on which Bitcoin's close was on the same side of its 200-day average (the index is about half built from Bitcoin's own price, so fear comes mostly in falling markets) | Fear & Greed becomes more than background only when `common.judge` releases a variant (rule 10, DSR, random test, data) AND its excess over the same-phase days is at least 1 point in both halves; then it is reported to the user, nothing is built in without their word. Otherwise it stays background (prompt and Telegram line as they are). Expected before running: rule 6 needs 60 independent weeks (30 per half), but Bitcoin since 2018 has at most about 50 non-overlapping 60-day windows and only 19 separate phases below 20, so "too few independent cases – no conclusion" is likely whatever the returns; the returns are then only described | `fear_greed.py` |
| Analysis in the trading currency (written down 20/12/2026, before running; the user's question: the whole evaluation in the original currency and euro only in the last step?) | not a new signal: the alarms of the stocks computed on the prices in the currency of their exchange (USD, CHF, GBP ...: `PriceNative`, open, high and low with the day's factor) instead of the euro prices at each day's rate; the outcome stays in euro (the investor's return, with the currency): 20/60 days from the next open in euro, baseline of the same asset in euro. Price files of 12/12/2026 without filler rows, otherwise exactly as `data_correction.py`; its "new" events are the euro side and are reused (same code and prices), euro stocks give the same signals in both and are not run again. Crypto is not part of it (its price files have no trading currency) | reported per alarm and universe, for all stocks and for the non-euro ones only: signals, came / went / stayed, the excess over the baseline after 60 days (independent cases, all and both halves) and the decision of rule 10. The switch is made on principle (the price levels of the market, no exchange-rate noise in the analysis) and is held back only if the run shows it worse: for an alarm with at least 30 independent cases among the non-euro stocks the excess at least 1 point lower in both halves, or a decision of rule 10 from edge to no edge. 1 trial (ledger). Nothing changes in CaSa before the user's word | `currency_basis.py` |
| Analysis in the trading currency, second test on new data (written down 20/12/2026, before any price of these stocks was loaded; the user's wish after the first test was held back) | the same comparison as the first test (alarms on the euro prices at each day's rate vs. on the prices of the exchange, the outcome in euro both times, the same code of all alarms, 250-day history, 20/60 days from the next open), both sides computed here with today's code (`get_stock` without filler rows, VROC5 on the mean). New universe `fresh_fx` (`currency_basis.FRESH_FX`), only stocks outside the euro and in no universe of `backtests/` (not `assets`, `neutral` or `holdout`): the S&P 100 members not in `neutral` (42), 20 of the largest of the FTSE 100, 10 of the Nikkei 225, 5 of the TSX, 5 of the Hang Seng, 3 of the ASX, minus the stocks of assets.ini; 10 years of Yahoo. The hold-out stocks (rule 21) are not used: their non-euro part is 20 Swiss, 4 Swedish and 3 Danish stocks (the krone is tied to the euro), a weak test of the exchange rate, and they stay for final tests of alarms | reported per alarm as the first test (all stocks of `fresh_fx` are non-euro). The same rule as the first test: switched unless the run shows it worse - an alarm with at least 30 independent cases whose excess is at least 1 point lower in both halves, or a decision of rule 10 from edge to no edge. This run decides: no criterion hit = CaSa analyses stocks on the prices of their exchange (one rate, today's; position, profit and day change in euro at each day's rate; the chart in the exchange's currency, the euro in the legend, the user's wish); a criterion hit = CaSa stays in euro for good, no third variant of this question. The first test's result stays as reported. 1 trial | `currency_basis.py fresh` |
| Price slope and volume (written down 20/12/2026, before running; the user's idea: an unusually steep rise may be one big candle and a fake when the volume does not follow, a slow rise with rising volume a good sign) | CaSa's own ranks as in the score (`func.score_signals`: today's value among the last 100 values, signal -3..+3 at 10/20/30 % and 70/80/90 %), from the prices up to the day (`calc_indicator_fuctions` on the price file: ROC5 = 5-day regression slope of the price, VROC5 = the same of the volume against its mean); an event on the first day the condition holds (not on the day before). Three variants, fixed: **F** steep rise, falling volume: ROC5 > 0, ROC5 signal +3, VROC5 signal <= -1, fall expected (a warning, like CaSa's "possible fake-out"); **C** steep rise, rising volume: ROC5 > 0, ROC5 signal +3, VROC5 signal >= +1, rise expected; **S** slow rise, rising volume: ROC5 > 0, ROC5 signal 0 or +1, VROC5 signal >= +2, rise expected. 20/60 days from the next open, baseline of the same asset, independent cases (rules 2a-6); universes `assets` and `neutral` decide, `crypto` described only; price files of the day (`load_prices` v3) with a data report (`common.data_report`). 3 trials, DSR with all trials of the ledger (`trials_total`). Before the results: a check that the vectorised ranks equal `func.score_signals` on 200 random days | rule 10 on 60 days and the release (DSR, random test, data); F counts only with a real fall (avg % above 0 in its direction), like CaSa's other warnings. A variant that is released in both universes becomes one sentence in the message (the score stays unchanged); otherwise the idea goes to the list without an edge | `slope_volume.py` |
| Phase strip in the chart (written down 20/12/2026, before running; the user's idea after a sideways chart: rising / sideways / falling stretches shown below the price, display only, marked beta) | not a signal, no trial (no returns). The 100 shown daily closes, split over the last 250 finished days into straight pieces of at least L days (optimal piecewise straight lines by dynamic programming, closes in units of the median ATR14 of the 250 days, a penalty P per piece); a piece is rising / falling when its fitted move is at least 3 ATR and at least half of its own high-low range, otherwise sideways; neighbours with the same label merged; a piece cut by the chart's left edge keeps the label of the whole piece and is not drawn with fewer than 5 shown days. 6 variants fixed in advance: P 20 / 30 / 45 x L 15 / 20. Universes `neutral` and `assets`, per stock 3 stretches of 61 trading days in a row (random start, seed 1) within the last 3 years. Measured per variant: (a) the share of shown days whose label changes from one day to the next, (b) the share of days on which more than 20 % of the shown days change, (c) label changes of the newest day per 60 days, (d) pieces per chart. Then a blind eye check: 30 random charts of `neutral` (seed 2) drawn as a bare price line; Claude reads each picture and writes its own phases before any strip is drawn; agreement per shown day. Last, a few charts with the strip to the user for their verdict | stable enough: (a) at most 3 % on average, (b) at most 5 %, (c) at most 2 on average, (d) at most 4 on average; of the variants that pass, the one with the best agreement in the eye check, which must be at least 70 % of the days (ties: fewer pieces). If none passes: not built | `phase_strip.py` |
| Phase strip, round 2 (written down 20/12/2026, before running; after round 1 failed its stability rule and the user's verdict on a sample chart: "sideways and then rising, without the many changes") | as round 1 (the same split over 250 days, the same labels: 3 ATR and half of the piece's own range), changed: (1) coarser: 6 new variants, penalty 45 / 70 / 100 x minimum length 25 / 30 days; (2) each boundary moved to the highest close (after a rise or before a fall) or the lowest close (after a fall or before a rise) within a third of the minimum length on both sides, the labels kept; (3) the piece cut by the left edge labelled from its shown days only (and merged with its neighbour when the label is the same); (4) the newest piece's label held back: the label of the last day is taken from the splits of the last 20 days run through a debounce (a new label counts once the last day carried it in 6 splits in a row, until then the older one stays). The same stability test (universes, stretches, seed 1, measures (a)-(d)). Eye check on 30 new charts of `neutral` (seed 3), bare price lines; Claude writes its phases blind in the user's coarse style before any strip is drawn: only the big legs, a pause or a swing inside a trend belongs to the trend, a stretch whose swings are larger than its net move is sideways, rarely more than 3 phases in 100 days. The user's two examples of 20/12/2026 (today's 100-day charts): the one they drew must show falling, then sideways; the one they judged must show sideways, then rising, the boundary within 10 days of the turn they named (late September / early October) | the stability rule of round 1 unchanged ((a) at most 3 %, (b) at most 5 %, (c) at most 2, (d) at most 4), the user's two examples as they described them, and at least 70 % agreement in the eye check; of the variants that pass the best agreement (ties: fewer pieces). If none passes: not built | `phase_strip.py` (round 2) |
| Phase strip, round 3 (written down 20/12/2026, before running; after round 2 failed its stability rule because the best split of a window that moves by one day is recomputed every day, and the user's verdict on a third sample chart: "rising and then falling", not sideways) | a new method that works day by day like a chart reader, so a phase only changes at the moment something happens: swings are a zigzag of the closes that turns after a move of 2.5 ATR (Wilder ATR14 of that day). Sideways until the close is T ATR above the first low of the chain of rising swing lows that ends at the latest low (rising from that low; a range whose lowest low lies far back starts its rise at the last low, a staircase at its first one), or T ATR below the first high of the chain of falling swing highs (falling from there). A rising phase ends when the close is T ATR below its highest close, when it falls more than 1 ATR below its latest swing low, or when it made no progress for S days (progress: a close 1 ATR above the last progress close, or a swing low 1 ATR above the one before); it ends at the last progress close, or a higher close after it before the first pullback of 2.5 ATR; the days after it are sideways until the next phase starts. Falling the same way round. It runs over the last 350 finished days (as CaSa would, the window moves every day). The piece cut by the left edge keeps its direction only if its shown part moves at least 3 ATR that way; slivers under 5 days at the left edge are not drawn. 4 variants: T 5 / 6 ATR x S 20 / 30 days; they were chosen by looking at the user's three examples and three more samples, so the examples are no longer an independent check - the stability test and the new eye check are. The same stability test (universes, seed 1, measures (a)-(d); the stretches start at day 350 or later). Eye check on 30 new charts of `neutral` (seed 4), bare price lines, labelled blind before any strip is drawn in the user's style: only the big legs; a clear leg that is large compared with the chart's usual swings is rising or falling even when it is reversed later; a drift no larger than the usual swings is sideways. The user's three examples (today's 100-day charts): the one they drew falling, then sideways; the one they judged first sideways, then rising, the boundary within 10 days of 01/10; the third rising, then falling, the boundary within 10 days of its high in late September | the stability rule unchanged ((a) at most 3 %, (b) at most 5 %, (c) at most 2, (d) at most 4), the user's three examples as they described them, and at least 70 % agreement in the eye check; of the variants that pass the best agreement (ties: fewer pieces). If none passes: not built | `phase_strip.py` (round 3) |
| Phase strip, round 4 (written down 20/12/2026, before running; after round 3 was stable but missed the eye check (68 %), the user's go for the two corrections found there and the user's verdicts on two more sample charts: "only rising, with a slump" and "sideways, then maybe rising if there is enough data, otherwise unknown") | round 3's day-by-day phases with four changes: (1) the ATR is the median of the daily ATR over the last 250 days, so a fast fall does not raise its own bar; (2) the piece cut by the left edge is judged on its shown part: it starts at the lowest (rising) or highest (falling) close before its first move of T ATR there, sideways before; without such a move it is sideways; (3) a sideways stretch under 15 days between two phases of the same direction belongs to them (a pause or a slump inside a trend), then a trend phase under 25 days that is not the newest becomes sideways, then the pauses again; (4) the newest phase is "unclear" while it is younger than 25 days. The same 4 variants (T 5 / 6 ATR x S 20 / 30 days), the same stability test (seed 1, the stretches start at day 350 or later; "unclear" is a label like the others). The four changes were chosen by looking at the user's five examples, so the examples are no independent check. Eye check on 30 new charts of `neutral` (seed 5), bare price lines, labelled blind before any strip is drawn in the user's style: only legs that last more than about 5 weeks; a slump or pause of up to about 3 weeks inside a trend belongs to it when the trend goes on; a rise given back within a few weeks is part of a sideways stretch; a fresh move at the right edge shorter than about 5 weeks is "unclear". Days that the eye or the algorithm calls "unclear" are left out of the agreement (their share reported). The user's five examples (today's 100-day charts): the one they drew falling, then sideways; the one they judged first sideways, then rising, the boundary within 10 days of 01/10; the third rising, then falling, the boundary within 10 days of its late-September high; the fourth rising throughout, its September slump inside; the fifth sideways until late November (within 10 days), then rising or unclear | the stability rule unchanged ((a) at most 3 %, (b) at most 5 %, (c) at most 2, (d) at most 4), the user's five examples as they described them, and at least 70 % agreement in the eye check; of the variants that pass the best agreement (ties: fewer pieces). If none passes: not built | `phase_strip.py` (round 4) |
| Phase band, earlier end at a turn (written down 23/12/2026, before running; the user's idea: when a turning point shows, by the EMA or a local high or low, end the phase at the real high or low of the chart and show "Unknown" after it) | not a signal, no trial (no returns). The band as it is (round 4, T 6, S 20) already puts the end of a phase at the real high or low; only the moment it is noticed changes. When the newest phase is rising (falling mirrored) and the turn shows after its highest close, the days after that close are "unclear" until a higher close. 4 variants fixed in advance: EMA12 falls three days in a row; EMA12 below EMA26; a close 2.5 ATR below the high (the swing of round 3); that swing and a falling EMA12. `neutral` and `assets`, 3 stretches of 61 days per stock (seed 1). Measured: (a)-(c) as in round 1, the days from the high to the change of the label, and the share of interruptions that were wrong (a new high of the phase within 60 days) | worth building: at most half of the interruptions wrong, (a) at most 3 %, (b) at most 5 %, and (c) not more than 1 change in 60 days above the band of today; of several the one with the fewest wrong interruptions | `phase_turn.py` |
| Phase band, earlier end without progress (written down 23/12/2026, before running; after the test above and two charts of the user whose newest phase "falling" had run sideways for weeks: "better unknown or sideways, or a bottom") | not a signal, no trial (no returns). The test above counted any new low, also one 1 % lower, as "the phase went on"; one of the user's charts shows that this is too strict. New trigger: the newest phase made no progress for S days (progress as in round 3: a close 1 ATR beyond the last progress close, or a swing 1 ATR beyond the one before); the days after its last progress low or high (`ext` of round 3) are "unclear", from 25 days on "sideways", until there is progress again. Older phases stay as they are (S 20). 4 variants: S 8 / 10 / 12 / 15. The same stocks and stretches. Measured: (a)-(c), the days from the low or high to the change, the share that went on (a close at least 2.5 ATR beyond that low or high within 60 days; also any new extreme, for comparison) and the same share for all days with a running trend phase. The user's two charts are examples the idea came from, no independent check | worth building: at most half went on and less often than on an ordinary day of a trend phase, (a) at most 3 %, (b) not above today's band, (c) at most 1 change in 60 days above it, both charts no longer "falling" at the end; of several the smallest S | `phase_progress.py` |
| Phase band, stricter progress (written down 23/12/2026, before running; after no variant of the test above passed and a look at the user's first chart day by day: a low only 0.3 ATR below the one before and a first lower swing high both counted as progress and started the 20 days again) | as above, but for the newest phase progress is only a close 1 ATR beyond the last progress close or, after a pullback of 2.5 ATR, 1 ATR beyond the low or high before that pullback; a swing alone is none. 4 variants: S 10 / 12 / 15 / 20 | as above, with (b) at most 0.1 points above today's band (0.02 points decided above, which is noise); of several that pass the smallest S | `phase_progress.py strict` |
| Phase band, a sideways phase that forms (written down 23/12/2026, before running; the user's chart: a price that has moved between two levels for 37 days is called "unclear" for 21 days, because one low a little deeper restarts the count; the user's idea: say that a sideways phase may be forming) | not a signal, no trial (no returns). Only the newest phase, when today's band (0.1.42b8) ends "unclear" or "sideways" after a rise or fall: look back for the earliest day from which the closes stay in a range - highest minus lowest close at most R ATR (median ATR of 250 days), the straight line through them moves at most half of that height - that reaches at least to the end of the rise or fall. Found: the range starts there and the rise or fall ends the day before; from L days on "sideways", from 12 days on "sideways forming", younger or not found: as today. The change shows only after the range was found on C days in a row (the user, before running: not at once, only after a few days). 18 variants: R 4 / 5 / 6 x L 20 / 25 / 30 x C 3 / 5; C 1 only for comparison. The same stocks and stretches as above. Measured: (a)-(c) ("forming" is a label like the others); what comes first after a "forming" appears: L days in the range, or a close 1 ATR outside it in the old direction or in the other one. Eye check: 30 random charts of `neutral` (seed 6) whose band ends "unclear" or "sideways" after a rise or fall, bare price lines; Claude writes the newest phase and its first day before any band is drawn; agreement over the last 60 days, "forming" counts as sideways, days unclear to the eye left out. The user's two charts are examples the idea came from | worth building: (a) at most 3 % and (b), (c) not above today's band by more than 0.5 points and 0.5 changes; the eye check at least 5 points better than today's band; at least half of the "forming" become sideways; the user's chart shows sideways or forming from the turn of October to November (within 5 days). Of several the best eye check, ties: L 25, then the smaller R, then C 5 | `phase_forming.py` |
| Situations that announce themselves, with a percentage (written down 23/12/2026, before running; the user's wish: "Potential sideways phase (50 %)", 100 % = fully formed) | not a signal, no trial (no returns). The percentage is the part of the rule that is fulfilled, the weakest condition decides; it is no probability. Units: the average daily range. **Patterns** (all rules of the shape met, not at the neckline yet): the way from the last low (high) to the close that counts as completed. **Breakout, fall below support** (no close beyond the zone for 20 days): from 2 ranges before the edge to half a range beyond it. **Breakout held, fall confirmed:** 33 % left the zone by one range, 67 % back at it, the rest on the way to one range away again. **Turn** (touched within 10 days, no close through the zone, a move of 4 ranges before): the way to 1.5 ranges away. **Higher low, lower high** (the first low counts as in the program, the lowest close since the high between is half a range higher): the rebound to 2 ranges. **Rising, falling phase:** days of the new trend of 25. **Sideways phase:** days since the end of the last trend of 25, while the closes stay within 5 ranges. Shown from 50 % on three days in a row, until it is complete, below 40 % or gone. Measured per kind: how many end complete; how often the same event comes within 10 days after the first shown day, next to an ordinary day without it; the changes of the name in the line in 60 days. 147 stocks, one stretch of 150 days each (seed: the letters of the symbol) | a kind gets its early stage when at least half end complete and the event comes at least twice as often as on an ordinary day (phases: only the first); the line changes at most half as often again as today | `situation_stages.py` |
| Phase band, third version of the second model (V3, sensitivity 1.0; written down 24/12/2026, before running) | No file is changed. V3 at 1.0 against V3 at 1.2, V2 and `phase_free` on the same new courses. Seeds: `wild` 80000-80062, `curved` 70000-70062, the 23 shapes 7000-7002, small moves 61000-61026 in three sizes (4.5-6, 6-8, 8-10 ATR), strengths 1 and 2; more courses with the noise like real prices, seeds + 500 (81 each of `wild`, `curved`, small). Sideways courses of five kinds (flat, wide, waves, drift, waves with drift) 62000-62011: one directed day counts as a false alarm. Calmness: the 46 series of group A in another stretch of 61 days than before; group B and `real(2)` stay untouched. Also: the same prices with a change too small to see (one part in a billion, one in ten thousand) must give the same phases; where a course with the noise like real is read wrongly, does the true line fit the prices better than the line that was read (if not, the case cannot be decided from the prices)? Band and Situation: name and first day of the newest phase from the example adapter on the same days, and how the first day moves from one day to the next. Success as before: 90 % right, at most 3 % later changes each for stocks and coins, no more false alarms than V2 in any kind. Not a signal, no trial |
| Phase band, second version of the second model (V2) against the free segmentation (written down 24/12/2026, before running) | Neither file is changed. New seeds: `wild` 40000-40099, `curved` 50000-50099 (V2 has not seen this generator, `phase_free` was not developed on it), the 23 shapes 6000-6003; strengths 1 and 2. Calmness on the prices of `real(1)`: V2 was developed on those of `real(0)`, `phase_free` as well, so both are new to them. The ten judged charts for information. Compared pair by pair, the error drawn by whole seeds. A version is better on unknown courses when it leads on `curved` by more than two standard errors; the goals stay 90 % and at most 3 % later changes for stocks and for coins. Not a signal, no trial |
| Phase band as flat pieces and ramps (written down 23/12/2026, before running; the user's idea "dynamically sample and segment the price", a look at the literature, "Ja" to a full test without building) | not a signal, no trial (no returns). The method of the first look: the best split of the last 310 closes (in ATR, the median of 250 days) into flat pieces (at least 25 days) and ramps (a line that moves at least 6 ATR, no minimum length), a penalty P per piece, a ramp between two flat pieces, and yesterday's split stays until a new one is better by H; the last 60 days are walked through for that. New: everything is worked out again for each day from the prices up to it (its own ATR, its own window); a ramp cut by the left edge keeps its direction only if its shown part moves at least 3 ATR that way; the newest flat piece is "unclear" up to day 12, "forming" up to day 24. 8 variants: P 30 / 45 x H 20 / 50 x a flat piece of up to 30 days between two ramps of the same direction belongs to them (J) or not | Per variant, today's band measured on the same days: (1) `neutral` 102 stocks, 3 stretches of 61 days: (a) at most 3 %, (b) at most 5 %, (c) not above today's; (2) 24 coins the same; (3) 300 made-up prices with known phases (flat 25-70 days, ramps of 7-14 ATR in 8-60 days, daily noise as large as in stocks): more days right than today's band; (4) the 36 charts the user has judged: at least 75 % of the days as in the band they accepted, and the charts below 60 % looked at one by one; (5) the user's chart of today: sideways, falling, sideways. Of the variants that pass all, the one with the most days right in (3); within 1 point the one closer to (4). Then ten new stock charts and twelve coin charts (seed 11): at most 2 clear mistakes each by Claude's eye, then the user judges | `phase_ramps.py` |
| Phase band, stress test with made-up courses (written down 23/12/2026, before running; the user's idea: make the data, so the right answer is known, then add disturbances) | 12 clean shapes of 100 days in ATR after 250 days of history: rectangle; rectangle with a breakout; symmetric, rising and falling triangle with a breakout; wedge; channel; V; waves of 8 ATR and more; stairs; steep jump between two flat stretches; trend with a short pause. The truth: a swing inside a range of at most 4.5 ATR is sideways, a move of at least 8 ATR is a phase, a pause of at most 15 days belongs to the trend; nothing between is generated. On top one disturbance each: none, hectic (noise through a high-pass, only waves shorter than 10 days), slow (low-pass, only longer ones), mixed, single candles of 3-5 ATR, short false breakouts of 3-5 days, turbulent days (fat tails, doubled in parts), all together. The shape is scaled to the ATR after the disturbance. Compared: today's band, round 2 and changes of it: smoothing (none, median 5, median 5 and mean 3, low-pass of 8 and of 15 days, both directions, only days up to the shown one), penalty 20 / 30 / 45, move 5 / 6, and the old phase kept while a new flat piece is younger than 13 days instead of grey | measured: order of the phases exactly right; share of days right; newest day right; changes of the newest label over the last 30 days against the true number. Phases of fewer than 4 days are left out of the order, for every method. Choice on seeds 0-11 (first planned 0-19, too slow; changed before a result was seen), the kept phase afterwards on the best variant only: most orders right over all disturbances, within 1 point the calmer one. Confirmed once on the new seeds 1000-1039: better than round 2 in the orders, not worse by more than 1 point in the days, and no disturbance worse by more than 3 points. Then real prices as in round 2: the six named charts keep their order, stability rules (1) and (2) of round 1. **Changed after the first strength was seen (round 2: 81 % of the orders right, P 45 / M 6 86-88 %, today 61 %), before the next run, on the user's word (stronger disturbances; redraw real courses first):** real prices have daily changes of 0.9 ATR without a rhythm (autocorrelation 0), fat tails, jumps that stay and restless days after a shock; the first disturbances were too tame. Added: nine shapes redrawn by eye from random real stocks and coins (changed in height and length, also upside down), the disturbance "like real", and three strengths (1 / 2 / 3 for what comes back at once, 1 / 1.5 / 2 for the persistent ones). New variants: smoothing median and mean or low-pass 15, penalty 45 / 70 / 100, move 6, level 1.5 / 2.5, a flat piece of up to 28 days inside a trend joined or not. The disturbance "like real" was doubled after the comparison with 126 real assets (daily change 0.84 ATR against 0.90, days with an odd candle 4.7 against 5.0 %). "Calculated back" (the user's idea: what can be built can be taken apart): the cost of a piece counts only the new part of the disturbance of each day, 50 or 80 % of yesterday's taken off, penalty 15 / 25 / 45. Choice on seeds 0-2, strengths 1 and 2; the third is only reported, there a disturbance can be as large as a phase. **Second step (written down before its run):** one step was not enough (best variant: low-pass 15, penalty 70: 64 % of the orders right, round 2 54 %, today 42 %; calculating back 80 % is worse, it takes real trends out as well; most redrawn real shapes stay below 60 %). New, the user's idea: first rebuild the course as a line of straight strokes, then read the phases from that line only: sideways = stays within a tolerance of its level, trend = moves 6 ATR or more with limited ways back and pauses. 54 variants: cost of a stroke 5 / 10 / 20, of a phase 10 / 20 / 40, tolerance 1.5 / 2 / 2.5 ATR, way back 3 / 4.5 ATR; same seeds, same rule of choice. Result: 62 % at best, so two different methods stop at the same height, even without a disturbance (71-78 %). Cause suspected before the next run: a flat piece counts from 25 days, but the calm stretches of the redrawn real charts last 20-25 days and the pauses of a trend at most 15; third run with sideways from 18 days (22 variants, same seeds and rule). Result: 68 % at best (smoothing low-pass 15, stroke 20). **A mistake of the test found in the pictures of undisturbed shapes:** in the redrawn courses a few days of the random history stood at the left edge and counted as a phase of their own; now they fill the 100 days exactly and a piece of fewer than 10 days at the left edge does not count, for every method. All numbers above are before that and too low. Fourth run: 16 variants (penalty 20 / 40, tolerance 1.5 / 2.5, pause 20 days or stricter 16, sideways from 18 / 25 days), same seeds and rule. **Dynamic days (the user, 23/12/2026: loosen the 25 days, they may rather mark a long phase; the days shall be dynamic, only no candles; written down before its run):** a calm stretch has no fixed length any more: inside a trend it is a pause while it lasts at most a share (25 / 40 %) of the days the trend moves, otherwise a phase of its own from 6 / 10 days. A new shape checks it: quick stairs (leaps of 5-9 days, calms of 13-20 days are phases), against the trend of about 85 days with a pause of 8-15 days. 32 variants on seeds 0-1, the best five on 0-2. Results: run 4 77 %, run 5 (dynamic) 79 % of the orders right, today 44 %, round 2 63 %; quick stairs 0 %. **Quick moves (the user: quick rises and falls count, only candles do not; written down before its run):** new shape quick up and down (5-9 days there, 5-9 days back, 9-13 ATR). New: a calm between two moves that are trends of their own is a phase when it lasts longer than 70 % of the shorter one; smoothing low-pass 15, 8, median 5 and then low-pass 8 or 12; stroke 10 / 20; penalty 30, from 8 days. **Corrected by the user before a result was seen (the run was stopped):** up and at once down again is no phase; only a quick move that stays is one. The truth of that shape is sideways throughout. A running median of 11 / 15 / 21 days before the low-pass 8 takes out what comes back within half of that time and keeps a leap that stays (20 variants, seeds 0-1). Result: 71 % (today 41 %, round 2 61 %). **Length series (the user: 5 to 25 days or more)**, 48 courses each: a quick move that stays is seen from 5 days (92-100 %), a calm between two leaps only from 18 days (83 %; 12 days 23 %), there and back is wrongly shown as phases from 12 days on (73-90 %). **Next run, written down before it:** there and back within 20 days (at least 5 ATR, back within 1.5) is cut off the line; a calm = the line does not get on by 2 ATR, it is a phase when longer than 30 % of the trend or 70 % of the shorter leap beside it; a trend may be uneven (weight of the straight line 0.1 / 0.3 / 1); 24 variants, seeds 0-1. These limits resemble the definition of the truth, so the check with real charts decides more than this score. Result: 74 %; there and back of 8-25 days is no longer shown (0-6 %), calms count from 12 days (92 %), quick moves 98 %. **Goal of the user: 90 %.** Four faults seen in the pictures and changed: there and back is cut only between two calm stretches, a large trend may be uneven (share of its move), calms at the edge of a trend count, lighter smoothing. Then a random search over the settings (seeds 0-2, strengths 1 and 2); so many settings can fit the seeds by chance, therefore only the confirmation on 1000-1039 counts, and the shapes and their truth are not changed any more. Search: 78-79 %. A disturbance can hide the truth: measured on the prices alone, the true phases are visible in 92 / 84 / 78 % of the courses (strength 1 / 2 / 3), so 90 % over all is out of reach at strength 2 and 3; reported in addition for the visible ones. Added: the reading most of nine finer and coarser rebuilt lines agree with (79.2 %), and as the last step a calm between two moves of the same direction is joined when shorter than 80 % of the shorter move beside it (80.9 %; trend with a pause 38 -> 91 %). That version was wrong on real charts (chart A, chart B sideways throughout) although its rebuilt line was right; its confirmation was stopped unread. Cause: calm was "does not get on by 2 ATR", so a small steady rise counted as calm; now a fifth of the move itself. With it and moves from 5 ATR 81.5 % (undisturbed, hectic, candles 98 %), from 4 ATR and a tolerance of 1 ATR 78.9 %, but four instead of three of the six named charts right; the user's charts decide, so this one. After the user's verdict on a new chart (sideways, falling, sideways at almost the same level is not plausible) the levels are checked as a last step (78.3 instead of 78.5 %); that confirmation was stopped unread too. **Frozen here (`view` in `phase_rebuild.py`), then confirmed once on 1000-1015.** **Version of a second model (`phase_new.py`, written with the package, seeds 0-3), rules before the run:** against `view` with a smallest phase of 4 and 6 ATR, on seeds 2000-2003 (used by nobody), on random courses that are none of the 23 shapes (1-5 phases of random length and height, seeds 3000-3019) and on real prices (calmness as before, 61 days). It replaces `view` if orders are better on both kinds of courses, days not worse by more than 1 point, no disturbance worse by more than 3 points, and (a) <= 3 %, (b) <= 5 %, (c) not above today's. Also shown: how much a reading changes when every close moves by 0.1 ATR at random. **Free segmentation (`phase_free.py`), rules before it is written (the user):** the ideas of the second model that proved good (votes of the last days, levels in ATR) with a free number of phases instead of its list of shapes; no rule for a single chart or shape, no scipy. Development: seeds 0-9 of the shapes, random courses `wild` (1-7 phases) from seed 10000, stocks `jobs('neutral')[::3]`, coins `[::2]`, the user's ten charts only as information. Reserved, opened once at the end (`phase_compare.py final`): shapes 5000-5003, `wild` 20000-20149 (two thirds with four or more phases), `curved` 30000-30099 (a second generator with bent trends and round waves, not looked at before), stocks `[1::3]` and coins `[1::2]`. Measured for all three: order, days, newest day, by number of phases; borders of trends in courses with the right order (days too early or too late at the start and the end); (a) at most 3 % for stocks and for coins, (b) <= 5 %, (c) not above today's. Unknown courses come before the 23 shapes. Added during the development: courses `small` (moves of 4.5-10 ATR, seeds from 11000), because the ten real charts showed that `wild` has only large moves; the reserved test stays as it is. Tried in the development (about 700 settings, only on development seeds): votes of one shared window, a cost for changing the reading (no gain, removed), separate windows per day (kept). **Frozen here (fee 25 / 20, smallest move 4 ATR, slow drift below 0.1 ATR a day, 7 votes), then the reserved test once.** The six charts were used for the choice and are no check any more. Real prices (written down before): the six named charts, rules (1) and (2) of round 1 with one stretch of 61 days per asset, once with the grey newest piece and once with the old phase kept. Made-up courses only show what the method does with clear shapes; they do not replace the user's eye | `phase_stress.py` |
| Phase band as flat pieces and ramps, round 2 (written down 23/12/2026, before the counts; after the user's verdicts on round 1: one candle is no phase; what falls must have risen before when it ends where it began; chart A sideways, rising, falling; chart B rising, falling, sideways; Henkel sideways, rising, sideways; Medtronic sideways, rising, falling) | as round 1, changed: (1) the closes smoothed by a median of 5 days, so one or two odd days count for nothing; (2) the pieces hang together: a ramp runs from the price at its first to the price at its last day, a flat piece begins and ends within 2.5 ATR of its level; (3) a ramp needs 5 ATR; (4) the ramp cut by the left edge is measured from its lowest (highest) shown price; penalty 30. The numbers were chosen on the six named charts, where nearly every setting gives the same order (penalty 15-45, move 4-5.5, level 2-3), so these charts are no check. 2 variants: H 20 / 50 | (1), (2) and (3) of round 1 unchanged (today's band on every third stock and coin only, it takes long); (4) the six charts as the user named them; (5) ten new stock charts (seed 23) and twelve coin charts (seed 23): at most 2 clear mistakes each by Claude's eye, then the user judges. The agreement with the 36 judged charts is only reported: the user has judged some of the old bands anew. Of two passing variants the calmer one | `phase_ramps.py` |
| Phases for crypto (written down 23/12/2026, before running; the user's word "Phasen für Krypto testen") | not a signal, no trial (no returns). Can the rules of `phases.py` be used unchanged for coins, with the daily high and low of Binance? 24 large coins (fixed list in the script, not the user's), in euro, finished days, three stretches of 61 days each within the last 600 days (seed 1). A: the program's rules on 365 days (as many as CoinGecko gives). B: closing prices only (high and low = the larger and smaller of the close and the one before), for coins without a Binance pair. C: as A with all loaded days (up to 1,000). Beside them every second of the 102 `neutral` stocks measured the same way (51; all of them took too long, changed before any result was seen). Also eight coins through the program's own loader (CoinGecko's price, `crypto_day_range`). No number of the rules is changed for coins | (a) shown days whose label changes until the next day and (b) days on which more than 20 % of the band changes: A at most 1 point above the stocks each; (c) changes of the newest label in 60 days, "forming" counted as "unclear": A at most 0.5 above the stocks; (d) no label on more than 70 % of the newest days; (e) A and C agree on at least 95 % of the shown days; (f) the program's loader and A agree on at least 95 %; B is good enough as a fallback from 90 % agreement with A, otherwise no phase without a pair; (g) 12 random charts: at most 2 clear mistakes by eye, then the user judges | `phase_crypto.py` |
| Phase band, the start of a range after a jump (written down 23/12/2026, before running; found after the user's verdicts on five pictures of the test above, so those are no check) | as "a sideways phase that forms" with R 5, L 25, C 3, but the start moves back only when one of the five days up to it moved at least 3 ATR in the direction of the old trend; otherwise the old trend ends as today. "Forming" from day 13 on while the closes stay within 5 ATR. V1: this rule. V2: a range once found keeps its start until a close is 1 ATR outside it. The same stretches and measures (a)-(c); ten pictures the user has not seen, old and new band | (a) at most 3 %, (b) and (c) not above today's band by more than 0.5 points and 0.5 changes, not counting the step to "forming" in (c) for information; the user prefers the new band on more pictures than the old one | `situation_stages.py band` |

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
  - The DSR uses the weekly excess over the control of each variant (until 20/12/2026 with the Sharpe variance
    over the 16 variants of the universe; since then with the variance under "no edge", rule 9); the PBO the monthly excess of the 16 variants.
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
