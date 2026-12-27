# Do the alerts predict anything? What the backtest says

[← Back to the README](../readme.md)

*This page contains AI-generated content. [Learn more](../readme.md#how-ai-is-used-in-casa)*

This page answers one question: how reliable are CaSa's signals? The first two sections give the answer and the
few statistical words in plain language; they are enough for most readers. The sections after them show the
method, every result, the limits and the research, for readers who want to check it.

**In short: the tests found no reliable evidence that the price moves better (or worse) after one of CaSa's signals
than after an ordinary market day. Smaller effects may exist that these tests could not detect. An alert points
you to a change worth looking into. This page shows how that was tested, what came out, what research says about
it, and why CaSa is still useful.**

> **About this page.** CaSa's author tested CaSa's own signals, with the help of an AI assistant. It is not an
> independent study and not investment advice. The scripts, the rules and every single test are public:
> [backtests/](../backtests/README.md) and [the full method and result log](dev/backtesting.md). Figures as of
> 25/12/2026.
>
> **How the author uses CaSa, in the author's own words:** "I use CaSa to tell me when a position falls below my
> loss limit or when a price moves in an unusual way. Whether I buy or sell I decide myself, with the help of the
> Guide, CaSa's request to an AI. The tests on this page check the alerts alone: on their own they show no edge.
> They are meant to point to something, not to predict. The ratings of the AI are not tested here. CaSa notes
> every rating of the Guide and checks it 4 and 13 weeks later."

## On this page

- [The main results and what they mean for you](#the-main-results-and-what-they-mean-for-you)
- [Words used on this page](#words-used-on-this-page)
- [The question](#the-question)
- [How it was tested](#how-it-was-tested)
- [The result for the eight alerts](#the-result-for-the-eight-alerts)
- [What else was tried](#what-else-was-tried)
- [What this result can and cannot say](#what-this-result-can-and-cannot-say)
- [What research says](#what-research-says)
- [Conclusion: what CaSa is for](#conclusion-what-casa-is-for)
- [Sources](#sources)

## The main results and what they mean for you

A backtest tries a signal on past prices. Here it covers ten years of daily prices.

**No alert passed.** Averaged over the eight alerts, the price was +0.4 points (one group of stocks) and −0.3 points (the other group) away from an ordinary day after 60 trading days<br>
After an alert the price did about what it does after any ordinary day. An alert is a reason to look, not a reason to buy or sell

**The largest value points the wrong way.** After a Cross-EMA Buy the price did slightly worse than on an ordinary day<br>
The word "Buy" in the name of a signal is not a recommendation

**The best-looking signal dissolves.** The 100-day low shows +1.4 points; compared with the other stocks bought on the same day, +0.3 is left<br>
A figure that looks good can come from the whole market and not from the signal

**Twelve further ideas** were tested with the same rules, among them chart patterns, six situations in an earlier version, the phase of the price and an order of events before a fall. None showed an edge<br>
A chart pattern or a situation in a message describes the chart. It is not a forecast

**Crypto:** too few cases that do not overlap<br>
For cryptocurrencies the test allows no conclusion either way

**The test has limits.** With ten years of prices it could only have seen an edge of roughly 2 to 6 points in 60 days<br>
"No proven edge" is not "proved useless". A smaller effect may exist, in either direction; this test cannot show it

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_tip.png">
  <img src="figures/knobit_tip.gif" align="right" width="64" alt="">
</picture>

**Knobit's tip: how to use CaSa with this result.** Read an alert as a notice: something changed in an asset you care about.
Use the Guide as the next step. It is a second opinion to read critically, not an order.
Decide yourself. No signal, no score and no AI answer in CaSa has earned the right to decide for you.

More on this: [Conclusion: what CaSa is for](#conclusion-what-casa-is-for).

## Words used on this page

**Backtest**<br>
Trying a signal on past prices: what happened after each time it appeared?

**Point**<br>
A percentage point of return. "+1.4 points" means: 1.4 percentage points more than the comparison

**Excess**<br>
How many points better (or worse) the price did after a signal than on an average day of the same stock in the same years

**Edge**<br>
A proven advantage over an ordinary day. "No edge" on this page means: none could be shown

**Variant, attempt**<br>
One version of a rule that was tried. Every one counts, also those that showed nothing

**Hurdle**<br>
How good a result must be to count as more than luck. It grows with the number of attempts

**The value in brackets**<br>
The excess divided by its own uncertainty (statisticians call it the t value). Below about 2 a result cannot be told from chance; CaSa's rule asks for more than 4

**Deflated Sharpe ratio**<br>
The Sharpe ratio sets a return against how much it swings. "Deflated" means: it is compared with the result that the best of all attempts reaches by luck alone

**Probability of backtest overfitting**<br>
How likely it is that the variant chosen as "best" on one part of the data does badly on the rest

**Permutation test**<br>
The same test with randomly chosen days in place of the signal days. A real signal must do clearly better than the random days

**Out of sample**<br>
On prices that were not used to find or to choose the rule

**Survivorship bias**<br>
A list of companies that are large today holds only the ones that survived and mostly rose. That makes past results look better than they were for an investor at the time

## The question

An alert like "100-day low, turning up" sounds like an opportunity. A "Cross-EMA Sell" (the fast average of the
price falls below the slow one) sounds like a warning. A backtest tries a signal on past prices. The honest question
is: **after such a signal, does the price really do better (or worse) than on any ordinary day?**

If the answer is yes, a signal carries information about what comes next. If no such effect can be shown, an alert
is a notice: "look here, something changed". Even a proven effect would not make an alert a recommendation: whether
an investment makes sense also depends on the company, its valuation and your own situation. Still, the difference
decides how you should use CaSa, so it was worth testing properly.

## How it was tested

A backtest is easy to do badly. Try enough ideas on the same prices and one of them will look brilliant by pure
luck (Sullivan et al. 1999; Aronson 2006; Bailey et al. 2017). The rules below exist to keep that from
happening. They were written down **before** each test was run. Sources are cited as author and year; the full
list is at the end.

- **As CaSa really sees it.** Every day of the last ten years is replayed with only the prices known on that day.
  The buy is at the next day's open, and costs are taken off.
- **Compared with an ordinary day of the same stock.** Stocks rise most of the time, so "the price rose after the
  signal" proves nothing. What counts is the *excess*: how many points better than an average day of the same
  stock in the same years.
- **Two groups of stocks.** A neutral group of 102 large companies (the DAX 40 and large US companies) and a
  private watch list of about 45 stocks. An idea has to work in both.
- **Two halves.** The ten years are cut in two. An effect that shows up in only one half does not count.
- **No double counting.** Signals that overlap in time count once, and a week with fifty signals counts like a
  week with one. A market crash is one event, not fifty. Results over 60 days of neighbouring weeks still share
  most of their days; the uncertainty is therefore widened with the standard correction for such series
  (Newey & West 1987).
- **A hurdle that grows with every attempt.** About 320 variants have been tried so far, and each is in a public
  list. The more you try, the better the winner must be to count as more than luck. Three checks have to agree:
  the deflated Sharpe ratio (Bailey & López de Prado 2014), the probability of backtest overfitting (Bailey et
  al. 2017) and a comparison with randomly chosen days (the permutation test in Aronson 2006).

## The result for the eight alerts

Excess after 60 trading days, in points. For a sell signal a fall counts as plus. The value in brackets says how
far the excess is from zero in units of its own uncertainty: below about 2 it cannot be told from chance, and
because so many ideas were tried, CaSa's rule asks for more than 4.

| Signal (expected) | Neutral group | Private watch list |
|---|---|---|
| Positive-5 (rise) | −0.1 (−0.1) | +0.3 (0.1) |
| Activity>6 (rise) | −1.5 (−1.7) | +1.8 (1.3) |
| Oversold (rise) | −0.2 (−0.2) | −1.0 (−0.8) |
| 100-day low (rise) | +1.4 (1.4) | +0.8 (0.6) |
| Cross-EMA Buy (rise) | −1.5 (−1.8) | −2.1 (−1.9) |
| Cross-EMA Sell (fall) | −0.3 (−0.4) | +1.1 (1.0) |
| Negative-5 (fall) | −1.2 (−0.9) | +2.0 (1.1) |
| 100-day high (fall) | +0.7 (0.9) | +0.2 (0.1) |

Activity>6 was tested in its earlier form: upward days above the 200-day average only. Today it comes on unusual days
up and down and names no direction, so there is no expected rise or fall to test.

CaSa has two more signals that are not in this table: the pattern breakout
(chart patterns were tested on their own, see [What else was tried](#what-else-was-tried)) and the Loss limit,
which is a mark you set yourself and not a forecast.

### What the table shows

- **No signal passed.** On average the eight alerts are near zero: +0.4 points in one group, −0.3 in the other.
- **The largest value points the wrong way.** After a Cross-EMA Buy the price did slightly worse than on an
  ordinary day.
- **The best-looking signal dissolves.** The 100-day low shows +1.4 points. Compared with the other stocks bought
  on the same day, +0.3 is left. It marks days after the whole market fell, in a list of companies that are large
  today because they recovered.
- **Crypto:** too few cases that do not overlap. No conclusion either way.

## What else was tried

The alerts were not the only idea. Each of these was tested with the same rules:

**Chart patterns (double bottom, head and shoulders, triple bottom; 126 stocks and ETFs, 507 trades; rules after Edwards & Magee 2019)**<br>
+1.4 % per trade, random days with the same exit +1.6 %. No edge, as Lo et al. (2000) lead one to expect

**Six situations in their earlier version, with points (turn at support, breakout, strong rise, turn at resistance, fall below support, sharp fall)**<br>
Between −3.2 and +1.6 points after 60 days in the direction of the name. No edge. Today's situations have simpler rules
without points. They were only counted, not tested for gains: on made-up prices, where a coin decides whether a day goes
up or down, they come about as often as on real ones

**Buying the dip against buying the trend turn, both with a stop**<br>
Nothing passed; as a portfolio it did not beat a plain index fund

**Pull-back to the rising 200-day average**<br>
56.6 % right against 55.5 % on ordinary days. No edge

**Break of a resistance after a base at a support**<br>
No edge

**Steep rise without volume ("a fake?"), slow rise with rising volume**<br>
The price behaved as on ordinary days. No edge

**Ranking by 12-month momentum (Jegadeesh & Titman 1993) and by nearness to the 52-week high (George & Hwang 2004)**<br>
Momentum worked in one half only, nearness to the high in neither group in both halves. No edge; with 35 quarters and about 100 stocks the test is far smaller than the studies

**Drift after an earnings surprise**<br>
Too few cases in the first half, nothing in the second, as in Martineau (2022)

**Crypto Fear & Greed index below 20**<br>
Too few cases; the few there are point the wrong way

**A filter that removes Cross-EMA signals in sideways markets**<br>
Removes most signals, the rest are no better

**The phase of the price (rising, sideways, falling) with the alerts, chart patterns and situations: as a filter, with other limits or as a weight (209 stocks and ETFs, 2018 to 2026; twelve rules fixed on the years to 2021, then checked once on the later years and on other stocks)**<br>
Eleven of the twelve failed. Fall alerts kept only in a falling phase were right 7 points more often in the years to 2021 and 5 to 7 points
less often on the data kept back. The one rule that held is no alert, and it missed the hurdle against the other stocks in the same phase on
the same day. No reliable improvement of the alerts from the phase

**An order of events before a fall: a new high, then unusual activity, then lost momentum, then a fall alert, then the end of the rising phase, all within 30 trading days (the same 209 stocks and ETFs; one order, fixed before anything was counted)**<br>
The order is common and comes by itself: about one in five rising phases ended this way, in real prices (18 to 22 %)
as in coin-flip prices (about 21 to 27 %). Afterwards the price did 0.3 to 0.7 points worse in 20 days than other
stocks in the same phase on the same day, and 0.5 to 2.1 points worse in 60 days. The hurdle was 1 and 1.5
points in every part of the data; only one part passed it, and only for 60 days. On average it stood higher than before. The order added nothing to a fall alert
alone, and it comes late: when the phase ends, the price is already 5 to 6 % below its high. No early warning

## What this result can and cannot say

"No proven edge" is not the same as "proved useless". Three limits belong on the table:

- **Ten years of daily prices are not much.** With this amount of data the test could only have seen an edge of
  roughly 2 to 6 points in 60 days. A smaller one stays invisible, whether it exists or not.
- **The neutral group is a list of winners.** Companies that are large today survived and mostly rose
  (survivorship bias). That flatters every "buy after a fall" idea, and still none passed.
- **The author tested their own program.** That is why the rules were fixed before each run, why every attempt is
  counted, and why everything is public and can be run again.

Even with a far lower hurdle nothing would have passed: no alert reaches even the usual threshold for a single
test (about 2), let alone the 3 that Harvey et al. (2016) ask of a new finding.

## What research says

The result is not a surprise. It is what the literature predicts for signals of this kind.

- **Technical trading rules.** Sullivan, Timmermann and White (1999) tested about 7,800 rules (moving averages, filters,
  breakouts, support and resistance) on a hundred years of the Dow Jones and corrected for having searched
  through so many. The best rules looked good until 1986 and showed nothing in the ten years after. Bajgrowicz and
  Scaillet (2012) repeated the test with a newer method and with trading costs: an investor could not have picked the
  future winners in advance, and after costs nothing was left. Aronson (2006) reaches the same verdict on 6,400
  rules for the S&P 500 and explains why: search long enough and luck looks like skill.
- **Chart patterns.** Lo, Mamaysky and Wang (2000) let a computer find ten classic patterns in 35 years of US
  stock prices (1962-1996). The patterns do change the behaviour of prices in a measurable way, but the change is tiny, mostly in
  how widely prices scatter and hardly in their direction, and double bottoms showed nothing on the main
  exchanges. Edwards and Magee (2019), the classic textbook of patterns, calls true double tops rare and clear only
  afterwards; its own evidence is one index without costs. CaSa's pattern test above fits both.
- **Well-known effects fade.** The drift of prices after an earnings surprise was one of the best documented
  effects in finance. Martineau (2022) shows that for all but the smallest US companies it has been gone since about
  2006: prices now react on the day itself. Cederburg et al. (2020) find that portfolios steered by recent
  volatility, impressive on paper, do not reliably beat their plain versions when they are run as an investor
  really could.
- **Why the hurdle must be high.** Bailey and López de Prado (2014) show how to work out the result that the best of N
  attempts reaches by luck alone, and the paper on backtest overfitting (Bailey et al. 2017) shows how quickly a chosen "best"
  strategy turns out to be the worst one out of sample. Harvey, Liu and Zhu (2016) count hundreds of published "factors"
  and conclude that a new finding needs far stronger evidence than the usual threshold. CaSa's hurdle follows
  these papers.
- **Alerts can do harm.** Arnold, Pelster and Subrahmanyam (2022) studied push messages a broker sent after large price
  moves: investors who received them took more risk afterwards. And in a field experiment by Larson, List and
  Metcalfe (2016), professional traders who saw prices *less often* invested more calmly and earned more. For a tool
  that sends alerts, this is the most important finding of all.

## Conclusion: what CaSa is for

**An alert is not a recommendation.** It is a notice that something changed in an asset you care about. That is
why every alert that points up or down ends with a reminder, for example: *"Not a buy decision: no proven edge in the backtest. More
information: 🤖 Guide. You decide."*

**The Guide is the next step, not the answer.** It gives you the research an alert cannot: the company's
figures, its valuation against its sector, the news, your own plan and target weights, and the arguments for and
against. It is a second opinion to read critically, not an order.

**The decision stays with you.** No signal, no score and no AI answer in CaSa has earned the right to decide for
you, and CaSa says so instead of pretending otherwise.

**What CaSa really takes off your shoulders is the watching.** You do not have to open the broker app five times a
day to know whether something happened. If nothing arrives, nothing needs you. If something arrives, you know
what, you can read up on it in a minute, and you decide with a clear head. Looking less often is itself a good
habit (Larson et al. 2016), and because alerts can push investors towards more risk (Arnold et al. 2022), CaSa
sends few of them and ends each signal that points up or down with such a reminder. CaSa cannot tell you the future. It can take away the stress of watching and of
not knowing what is going on.

## Sources

Read in full unless marked. "Summary only" means the abstract or a summary was read; "not read" means the work
is named as the origin of a method or an effect and its content is known here only from textbooks or from the
other sources.

- Sullivan, R., Timmermann, A., White, H. (1999): *Data-Snooping, Technical Trading Rule Performance, and the
  Bootstrap.* Journal of Finance 54.
- Bajgrowicz, P., Scaillet, O. (2012): *Technical trading revisited: False discoveries, persistence tests, and
  transaction costs.* Journal of Financial Economics 106.
- Aronson, D. (2006): *Evidence-Based Technical Analysis.* Wiley. (Chapters 6 and 9.)
- Lo, A., Mamaysky, H., Wang, J. (2000): *Foundations of Technical Analysis: Computational Algorithms,
  Statistical Inference, and Empirical Implementation.* Journal of Finance 55.
- Edwards, R., Magee, J., Bassetti, W. (2019): *Technical Analysis of Stock Trends.* 11th edition. (The chapters
  on head and shoulders, double and triple tops, support and resistance, and stops.)
- Martineau, C. (2022): *Rest in Peace Post-Earnings Announcement Drift.* Critical Finance Review 11.
- Cederburg, S., O'Doherty, M., Wang, F., Yan, X. (2020): *On the performance of volatility-managed portfolios.*
  Journal of Financial Economics 138.
- Bailey, D., López de Prado, M. (2014): *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest
  Overfitting, and Non-Normality.* Journal of Portfolio Management 40.
- Bailey, D., Borwein, J., López de Prado, M., Zhu, Q. (2017): *The Probability of Backtest Overfitting.* Journal
  of Computational Finance 20.
- George, T., Hwang, C.-Y. (2004): *The 52-Week High and Momentum Investing.* Journal of Finance 59. (Not read.)
- Harvey, C., Liu, Y., Zhu, H. (2016): *… and the Cross-Section of Expected Returns.* Review of Financial Studies
  29. (Summary only.)
- Jegadeesh, N., Titman, S. (1993): *Returns to Buying Winners and Selling Losers: Implications for Stock Market
  Efficiency.* Journal of Finance 48. (Not read.)
- Newey, W., West, K. (1987): *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation
  Consistent Covariance Matrix.* Econometrica 55. (Not read.)
- Arnold, M., Pelster, M., Subrahmanyam, M. (2022): *Attention Triggers and Investors' Risk-Taking.* Journal of
  Financial Economics 143. (Summary only.)
- Larson, F., List, J., Metcalfe, R. (2016): *Can Myopic Loss Aversion Explain the Equity Premium Puzzle?
  Evidence from a Natural Field Experiment with Professional Traders.* NBER Working Paper 22605. (Summary only.)

More detail: [the table per signal and how to read an alert](alerts.md) ·
[method, rules and every test](dev/backtesting.md) · [the scripts](../backtests/README.md)

**Next:** [Understanding alerts and charts](alerts.md)
