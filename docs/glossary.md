# Glossary: the terms in CaSa's messages

[← Back to the README](../readme.md)

This page explains every short name and every figure that appears in a message or a chart of CaSa: what it
means, how to read it and where it can mislead. You do not need to read it from top to bottom: the underlined
words in a Telegram message open their entry here, and each entry can be read on its own. The exact calculation is
folded at the end of each entry, for readers who want to check it.

**How an entry is built.** Every figure follows the same six steps:

1. **What it means** – first *in general* (how the term is used in finance), then *in CaSa* (what CaSa does with
   it). The two often differ.
2. **Why it is useful**
3. **How to read it** – high and low values, with a small table where it helps
4. **Example**
5. **When it can mislead**
6. **How is it calculated?** – folded; tap or click the line to open it

Terms that are words and not figures (Trigger, FIFO, Edge …) have a short entry without these steps.

CaSa gives notices, not advice. No figure on this page is a forecast, and no signal of CaSa had a proven advantage
in the tests on past prices ([Do the alerts predict anything?](backtest.md)).

## On this page

The terms in the order in which a message shows them:

- **The first lines:** [Lynch type](#lynch-type) · [Trigger](#trigger) · [100d and 100h](#100d-and-100h)
- **The scores:** [Chart score](#chart-score) · [Internal score](#internal-score) · [Score > 6](#score--6) ·
  [Oversold](#oversold) · [Company](#company) · [Investment risk](#investment-risk)
- **How CaSa compares:** [Compared with its own history (percentiles)](#compared-with-its-own-history) ·
  [The bars](#the-bars)
- **The table of figures:** [vsSMA200](#vssma200) · [R1/S1](#r1s1) · [RSI14](#rsi14) ·
  [SMA7 and VMA7](#sma7-and-vma7) · [ROC5 and VROC5](#roc5-and-vroc5) · [vsIndex](#vsindex) ·
  [Profit, Safety, Price, Growth](#profit-safety-price-growth) (with [Altman Z''](#safety-altman-z) and
  [EV/EBITDA](#price-evebitda))
- **In the chart:** [EMA 12 and 26](#ema-12-and-26) · [Bollinger Bands](#bollinger-bands) ·
  [Volume profile](#volume-profile) · [Chart patterns](#chart-patterns) · [Phases (beta)](#phases-beta)
- **Your own position:** [FIFO](#fifo) · [P&L](#pl) · [Loss limit](#loss-limit) ·
  [Buy zone, sell zone, stop](#buy-zone-sell-zone-stop)
- **The tests:** [Backtest](#backtest) · [Edge](#edge)
- [Other lines of a message](#other-lines-of-a-message)

## Three numbers that are easy to mix up

**[Chart score](#chart-score)**<br>
The rank of today's internal score among up to 100 past scores of the same asset. In every message<br>
Range: 1 to 10

**[Internal score](#internal-score)**<br>
The sum of points behind the chart score. The signals Score>6 and Oversold use it with the limits 6 and −6. Never shown as a number<br>
Range: −15 to +15

**[Investment risk](#investment-risk)**<br>
How strongly the price moved over five years. It has nothing to do with the two scores. In every message<br>
Range: 1 to 7

The three are never added up. A fourth line, [Company](#company), is made of words and is no score either.

## The first lines

### Lynch type

Example: `Lynch type: stalwart`.

**What it means.** *In general:* the investor Peter Lynch sorted stocks into six kinds, because each kind is
judged differently. *In CaSa:* a rough guess from the yearly accounts and from Yahoo's data on the company. CaSa
checks the kinds in this order and takes the first that fits:

**Turnaround**<br>
A loss now, a profit expected for next year

**Cyclical**<br>
A business that rises and falls with the economy: raw materials, energy, chips, cars, machines, chemicals, building, travel

**Asset play**<br>
Priced below its book value (what the company owns minus what it owes)

**Fast grower**<br>
Revenue grew 20 % or more last year

**Stalwart**<br>
A large company (over 50 billion €) with revenue growth of 5 % or more

**Slow grower**<br>
Revenue grew less than 5 % last year

**Why it is useful.** It tells you which questions fit the company: a cyclical is judged by where the economy
stands, a fast grower by whether the growth lasts.

**How to read it.** It is a label, not a rating: no type is better than another.

**When it can mislead.** The guess is rough. It rests on one year of revenue and on the sector name, not on the
business itself; the AI Guide judges the type more exactly. The line is left out for ETFs, commodities and crypto
and when the type is unclear (for example a smaller company with revenue growth between 5 % and 20 %).

More: [Understanding alerts and charts](alerts.md).

### Trigger

Example: `Trigger: High chart figures together (RSI, momentum, volume), price above the 200-day average (100d) – worth a look`

The trigger says what happened in the chart and caused the message. The words at the end say what the signal asks
of you: "worth a look" after a rise signal, "review your position" after a fall signal for an asset you hold, "a
warning" for one you only watch. It is never advice to buy or sell. All triggers:
[Understanding alerts and charts](alerts.md).

### 100d and 100h

The time span of the analysis. `100d` is the daily analysis: the last 100 finished trading days. `100h` is the
hourly analysis of cryptocurrencies: the last 100 hours. `Manual request (100d)` means you asked for the analysis
yourself with `/analyse`.

In the hourly analysis every figure counts hours where this page says days: RSI14 covers 14 hours, SMA7 seven
hours, the "200-day average" is a 200-hour average. The line vsIndex, the company lines and chart patterns exist
only in the daily analysis.

## The scores

### Chart score

Example: `Chart score: 3/10 (low)`.

**What it means.** *In general:* there is no such figure in finance; the chart score is CaSa's own. *In CaSa:* it
says how today's chart figures rate compared with the last 100 days of the same asset (hourly analysis: the last
100 hours). CaSa first adds up points for five figures on price and trading volume: this sum is the
[internal score](#internal-score). The chart score is the rank of today's sum among up to 100 past sums. 10
means: today's rating is among the highest 10 % of this period.

**Why it is useful.** One number tells you whether the chart of this asset looks unusual today, measured by its
own habits. You do not have to read five bars first.

**How to read it.**

| Chart score | Word in the message | Meaning |
|---|---|---|
| 1 to 3 | low | today's rating is among the lower ones of the last 100 days |
| 4 to 7 | medium | nothing unusual |
| 8 to 10 | high | today's rating is among the higher ones of the last 100 days |

The word names the number, not the price and not the company. Only the lines 3 to 7 of the table of figures count
for the score, in three parts:

**RSI**<br>
Raises the score: a low RSI (the price fell a lot lately)<br>
Lowers the score: a high RSI

**7-day average with its volume**<br>
Raises the score: a high average on heavy trading<br>
Lowers the score: a low average on heavy trading

**5-day move with its volume**<br>
Raises the score: a rise on rising volume<br>
Lowers the score: a fall on rising volume

Volume strengthens the direction of the price. Without a clear direction it counts nothing, and with low volume
the move counts nothing. In the message, the descriptions of the lines 3 to 7 say what raises or lowers the
score today.

**Example.** `Chart score: 9/10 (high)`: today's internal score is as high as or higher than on most of the last
100 days of this asset. It does not say that the price will rise.

**When it can mislead.**

- A general "good" or "bad" is not possible. A score of 9/10 is not a 90 % chance that the price rises. It says
  nothing about the company and is no forecast.
- The score mixes two things: a price that is rising, and a price that fell so far that the RSI is low. A high
  score can therefore stand above a falling price. It is no confirmed turn of the price: for that CaSa has its
  own signals, which wait until the 12-day average turns up.
- A trend that is up with a low score is no contradiction: the trend looks at 200 days, the score at the last
  days.
- It compares an asset only with itself. A 9/10 of one asset is not "better" than a 6/10 of another.
- Days with the same internal score as today count as "at or below". When many days share one value, the rank
  moves in steps.
- With too little history the line says `not available yet (too little history)`.

The chart score is not the [investment risk](#investment-risk):

| Figure | Range | A high number means |
|---|---|---|
| Chart score | 1 to 10 | today's chart figures rate high compared with the last 100 days |
| Investment risk | 1 to 7 | the price moved a lot over five years |

More: [Understanding alerts and charts](alerts.md).

<details>
<summary>How is the chart score calculated?</summary>

CaSa computes the [internal score](#internal-score) for today and for each of the days before, up to 100 scores
in all (with fewer than 20 there is no chart score). Each of these past scores is computed the same way as
today's, from the 100 values up to its own day. Today's rank among them:

```math
\text{Chart score} = 10 \times \left[ \frac{\text{Scores at or below today's score}}{\text{All scores}} \right]
```

rounded up to the next whole number, at least 1.

Example: 100 scores, and 83 of them are at or below today's. 10 × 83 / 100 = 8.3, rounded up: 9.

</details>

### Internal score

**What it means.** *In general:* no such figure exists in finance; it is CaSa's own. *In CaSa:* the sum of points
that stands behind the [chart score](#chart-score). It runs from −15 to +15. A message never shows this number.

**Why it is useful.** CaSa needs one number per day that it can compare with other days. Three things use it:

| Use | Rule |
|---|---|
| [Chart score](#chart-score) | the rank of today's internal score among up to 100 past ones, as a number from 1 to 10 |
| Signal [Score > 6](#score--6) | the internal score rises above 6 for the first time |
| Signal [Oversold](#oversold) | the internal score was −6 or lower within the last 10 days, and the 12-day average now turns up |

An alarm is also marked as important when the internal score is above +5 for a rise signal or below −5 for a
fall signal.

**How to read it.** Each of the five figures [RSI14](#rsi14), [SMA7 and VMA7](#sma7-and-vma7) and
[ROC5 and VROC5](#roc5-and-vroc5) first gets points from −3 to +3. The points do not come from fixed limits. They
come from where today's value stands among the asset's own last 100 values
([compared with its own history](#compared-with-its-own-history)):

| Today's value is … | Points |
|---|---|
| among the highest 10 % of the last 100 values | +3 |
| among the highest 20 % | +2 |
| among the highest 30 % | +1 |
| in between | 0 |
| among the lowest 30 % | −1 |
| among the lowest 20 % | −2 |
| among the lowest 10 % | −3 |

For the RSI the table is turned round: a low RSI gets plus points, a high one minus points.

**Example** (invented numbers). The RSI is among the lowest 20 % of the last 100 days: +2. The 5-day move is
among the highest 30 % (+1) on volume among the highest 20 % (+2): together +3. The 7-day average is among the
highest 30 % (+1), but its volume is among the lowest 30 %: this part counts 0. Internal score: 2 + 3 + 0 = 5.

**When it can mislead.**

- A general "good" or "bad" is not possible: the points say "unusual for this asset", not "good".
- It is not the chart score. An internal score of 7 does not mean "7/10".
- A fall on heavy volume and a low RSI pull in opposite directions; the sum can hide both.
- Without usable volume data the volume points are 0 and only the price points count.

<details>
<summary>How is the internal score calculated?</summary>

Each of the five figures first gets points from −3 to +3: where today's value stands
within the last 100 values (the position = the share of these values at or below today's, in percent; for the
RSI 100 minus it, because a high RSI counts against the asset).

| Position in % | Points |
|---|---|
| up to 10 | −3 |
| up to 20 | −2 |
| up to 30 | −1 |
| between | 0 |
| from 70 | +1 |
| from 80 | +2 |
| from 90 | +3 |

A price figure and its volume figure together give one part of the score:

```math
\text{Part} =
\begin{cases}
\text{Price points} + \text{Volume points} & \text{price points above 0, volume points not below 0} \\[6pt]
\text{Price points} - \text{Volume points} & \text{price points below 0, volume points not below 0} \\[6pt]
0 & \text{price points 0 (no direction) or volume points below 0 (low volume)}
\end{cases}
```

and the internal score is the sum

```math
\text{Score} = \text{RSI14 points} + \text{Part}_{\text{ ROC5 with VROC5}} + \text{Part}_{\text{ SMA7 with VMA7}}
```

It runs from −15 to +15 (3 + 6 + 6).

When all of the last 100 values of a figure are the same, it gets 0 points.

</details>

### Score > 6

The name of a signal in the settings and in the tables (written `Score>6`). In a message its trigger line says it
in words: "High chart figures together (RSI, momentum, volume), price above the 200-day average".

**What it means.** CaSa's [internal score](#internal-score) (−15 to +15, the sum of points for the lines 3 to 7
of the table: RSI, 7-day average, momentum, volume) rose above 6 for the first time: it was 6 or lower the day
before. The signal exists only in the daily analysis and only comes while the price is above its 200-day average
([vsSMA200](#vssma200)).

**How to read it.** Several chart figures of this asset are unusually high at the same time. The number 6 belongs
to the internal score. It is not a chart score of 6/10: the [chart score](#chart-score) from 1 to 10 says how
today's internal score ranks among the last 100 days.

**When it can mislead.** In the [backtest](#backtest) this signal had no proven [edge](#edge). It tells you what
happened in the chart, not what comes next.

More: [Understanding alerts and charts](alerts.md). The formula:
[How is the internal score calculated?](#internal-score)

### Oversold

The name of a signal ("Oversold, turning up"). Its trigger line reads "Strong sell-off, the 12-day average turns
up".

**What it means.** *In general:* "oversold" usually means an RSI below 30 ([RSI14](#rsi14)). *In CaSa:* the
signal does not use this limit. It comes when the [internal score](#internal-score) was −6 or lower on one of the
last 10 days and the 12-day average ([EMA 12 and 26](#ema-12-and-26)) turns up today. It exists only in the daily
analysis and has no filter for the 200-day average.

**How to read it.** After a strong sell-off the short average has stopped falling. The message comes on the day
of the turn, not on the day of the lowest price.

**When it can mislead.** A turn of the 12-day average is no proof that the fall is over. In the
[backtest](#backtest) the signal had no proven [edge](#edge). By default it is switched off for cryptocurrencies.

The word "oversold" also appears in the sentence of line 3 (RSI14): there it means the usual limit, an RSI of 30
or lower.

### Company

Example: `Company: strong quality, high valuation`. Stocks only, in the daily analysis.

**What it means.** *In general:* investors tell the quality of a business (does it earn well, is it financially
safe, does it grow?) from its valuation (how much does the market pay for it?). *In CaSa:* two words for the four
lines [Profit, Safety, Growth and Price](#profit-safety-price-growth) of the table of figures, so you do not have
to read four bars. It is no third score and is not added to the other two.

**Why it is useful.** You see at a glance what kind of company stands behind the chart: a good business that is
expensive reads differently from a weak one that is cheap.

**How to read it.**

**Strong, average or weak quality**<br>
How the company ranks among the large companies of its sector on Profit, Safety and Growth. Each gets a rank from 0 (the worst) to 100 (the best), and CaSa takes the average of the three (at least two must be known).<br>
**60 and above: strong. 40 and below: weak.**

**Low, average or high valuation**<br>
How expensive the company is next to the same large companies of its sector. The measure is [Price (EV/EBITDA)](#price-evebitda): what the whole company costs, divided by what it earns in a year.<br>
**Cheaper than two thirds of them or more: low. Cheaper than only one third or fewer: high.**

`(weak balance sheet)` stands behind the quality when Safety is in its "risk" zone: a mean must not hide that.
`n/a` means the figures are missing (valuation also with an operating loss: `valuation n/a (loss)`). A bank,
insurer or asset manager shows `not rated (bank)`, because three of the four figures do not fit it. An exchange
with a clearing house has only Growth, which is not enough for a quality word.

**Example.** `Company: strong quality, high valuation` means: among the large companies of its sector the
business ranks high on profit, safety and growth taken together, and its price is high against its earnings.

**When it can mislead.** "Strong quality" is no reason to buy and "low valuation" does not prove a stock cheap.
The words are positions in a comparison list, not absolute verdicts. The line describes the business. In CaSa's
test (2023–2026) these figures did not tell good alarms from bad ones, so the line starts, stops and rates no
alarm and is part of no score.

<details>
<summary>How is the line Company calculated?</summary>

Each company line has a rank from 0 to 100 (see
[Profit, Safety, Price, Growth](#profit-safety-price-growth)). The quality word comes from their mean:

```math
\text{Quality} = \frac{\text{Rank of Profit} + \text{Rank of Safety} + \text{Rank of Growth}}{3}
```

(the mean of two when one is missing). The valuation word comes from the rank of Price alone.

</details>

### Investment risk

Example: `Investment risk: 6 of 7 (high risk)`.

**What it means.** *In general:* investment products sold in the EU carry a risk class from 1 to 7. *In CaSa:*
how much the price of the asset moved over the last five years, sorted into seven classes with the limits of that
EU indicator. It is CaSa's own estimate from past prices, not the official risk class of a product.

**Why it is useful.** It tells you how large the swings of this asset usually are, before you decide how much of
it you want to hold. Two assets with the same chart score can swing very differently.

**How to read it.** 1 is the lowest class, 7 the highest. The words are: 1 lowest, 2 low, 3 medium-low, 4 medium,
5 medium-high, 6 high, 7 highest. The folded block **Risk** of a message adds how many times as volatile the
asset is as the world stock market and the largest fall of the five years.

**Example.** `Investment risk: 5 of 7 (medium-high risk)`: measured over five years, the yearly volatility of
the price (how far it swings) is between 20 % and 30 %.

**When it can mislead.**

- It looks back. A future loss can be larger than anything in the last five years.
- It has nothing to do with the chart score. Chart score and investment risk stand side by side and are not
  added up: one rates today's chart, the other the swings of five years.
- It measures swings in both directions, not only losses. A class says nothing about whether the price rose or
  fell.
- `not available` means that there are less than two years of prices, that there is no long price history for
  this coin, or that Yahoo did not answer.

More: [Features](features.md#stock-and-crypto-analysis).

<details>
<summary>How is the investment risk calculated?</summary>

From the daily closes in euro of the last five years (at least two):

```math
\text{Daily change} = \ln \left[ \frac{\text{Close today}}{\text{Close of the day before}} \right]
```

```math
\text{Volatility a year} = \text{Standard deviation of the daily changes} \times \sqrt{\frac{\text{Number of daily changes}}{\text{Years of the history}}} \times 100
```

The standard deviation says how far the daily changes scatter around their mean; the root turns it into a value
for a year (about 252 trading days for a stock, 365 for a cryptocurrency). The class follows from the
volatility, with the limits of the EU's risk indicator for funds:

| Class | Volatility in % a year | Word |
|---|---|---|
| 1 | below 0.5 | lowest |
| 2 | from 0.5 | low |
| 3 | from 5 | medium-low |
| 4 | from 12 | medium |
| 5 | from 20 | medium-high |
| 6 | from 30 | high |
| 7 | from 80 | highest |

The class shown changes only after four month ends in a row gave another class, so it does not flicker at a
limit. The two figures of the block "Risk":

```math
\text{Times as volatile as the world market} = \frac{\text{Volatility of the asset}}{\text{Volatility of the world market}}
```

```math
\text{Fall on a day} = \left[ \frac{\text{Close of the day}}{\text{Highest close up to that day}} - 1 \right] \times 100
```

The world market is the FTSE All-World (the ETF VWCE.DE). The largest fall is the lowest of these daily values.
The classes are computed once a night.

</details>

## How CaSa compares

### Compared with its own history

Words such as "higher than on 77 % of the last 100 days", `>77%` or "percentile" all mean the same thing.

**What it means.** *In general:* a percentile says what share of a set of values lies below a given value.
*In CaSa:* most figures are not judged by fixed limits. CaSa asks instead: how does today's value stand among the
last 100 values of the same asset? `>77%` means: today's value is higher than on 77 % of them. In the daily
analysis these are 100 trading days ([100d](#100d-and-100h)), in the hourly analysis of cryptocurrencies 100
hours (100h).

**Why it is useful.** Assets differ. A trading volume that is normal for one stock is huge for another, and an
RSI of 60 can be high for one asset and ordinary for another. Measured against its own history, a value shows
whether today is unusual *for this asset*.

**How to read it.**

| Position | Meaning |
|---|---|
| near `>99%` | the highest value of the last 100 |
| around `>50%` | the middle: nothing unusual |
| a small number such as `>1%` | the lowest value of the last 100 |

High is not "good" and low is not "bad". What a position means depends on the figure: a high RSI lowers the
chart score, a high 7-day average raises it. The colour of [the bars](#the-bars) says which.

Not every line compares with the same thing:

| Line | Compared with |
|---|---|
| vsSMA200 | the distance to the 200-day average on the 100 days before |
| R1/S1 | no history: the share of the room up within the range from S1 to R1 |
| RSI14, SMA7, VMA7, ROC5, VROC5 | the asset's own last 100 values, today's included |
| vsIndex | the strength against the index on the 100 days before |
| Profit, Safety, Growth, Price | the large companies of the same sector, not the past |

**Example.** `03 RSI14 45.4 🟩⬜⬜⬜⬜ >17%`: the RSI of 45.4 is higher than on only 17 % of the last 100 days,
so lower than on 83 % of them. For this asset that is a low RSI, although 45 lies in the middle of the scale from
0 to 100.

**When it can mislead.**

- 100 values are a short memory. After calm months a small move looks extreme; after a crash the crash is the
  yardstick.
- It says nothing about other assets, and nothing about whether the value is high or low in general.
- In a long rise, a figure that follows the price level (SMA7) stands near the top most of the time.
- A general "good" or "bad" is not possible from a position alone.

<details>
<summary>How is the position calculated?</summary>

For the lines 3 to 7 (RSI14, SMA7, VMA7, ROC5, VROC5) the calculation is the one of [the bars](#the-bars): the
share of the last 100 values at or below today's value, shown as at most 99. The points of the
[internal score](#internal-score) use the same share.

For vsSMA200 and vsIndex CaSa counts the share of the 100 values before today that are lower than today's value.
For the company lines see the rank in [Profit, Safety, Price, Growth](#profit-safety-price-growth).

CaSa loads 300 daily and 450 hourly values; the last 100 are evaluated.

</details>

### The bars

Example: `🟩🟩🟩🟩⬜ >77%`.

**What it means.** The squares and the percentage show where today's value stands within the last 100
values: `>77%` means higher than on 77 % of them (the highest of the 100 shows `>99%`). The colour says what this
position means for the asset: green good, yellow neutral, red bad.

**Why it is useful.** Length and colour answer two different questions. The length: is today's value high or low
for this asset? The colour: does CaSa count that for or against the asset?

**How to read it.** A long bar is not a good sign by itself. A high RSI has a long red bar; heavy volume is
green only with a rising price and yellow without a clear direction. One square stands for 20 %.

**VsSMA200**<br>
Green: trend up<br>
Red: trend down

**R1/S1**<br>
Green: from 2.0:1<br>
Red: below 0.9:1

**RSI14**<br>
Green: among the lowest 30 % of its last 100 values<br>
Red: among the highest 30 %

**SMA7, ROC5**<br>
Green: among the highest 30 %<br>
Red: among the lowest 30 %

**VMA7, VROC5**<br>
Green: heavy volume while the price figure is green, or light volume while it is red<br>
Red: heavy volume while the price figure is red, or light volume while it is green

**VsIndex**<br>
Green: more than 1 point better than the index over five days<br>
Red: more than 1 point worse

**Profit, Growth, Price**<br>
Green: in the top third of its sector<br>
Red: in the bottom third

**Safety**<br>
Green: zone "safe"<br>
Red: zone "risk"

Everything in between is yellow: an unclear or mixed trend, a middle position, normal volume, a volume line
whose price figure is yellow, the zone "grey".

"Heavy" and "light" volume mean the highest and the lowest 30 % of the last 100 values; the price figure of VMA7
is SMA7, that of VROC5 is ROC5. For the lines 3 to 7 the colours follow the [chart score](#chart-score): a
price line is green when its own points are plus and red when they are minus; a volume line is green when the
volume works for the asset and red when it works against it. Light volume during a rise is red because the move
is less convincing.

**Example.** `03 RSI14 45.4 🟩⬜⬜⬜⬜ >17%`: a short bar (the RSI is low for this asset) in green (a low RSI
raises the chart score).

**When it can mislead.** Green is not "buy" and red is not "sell": the colours describe single figures, and no
figure of CaSa had a proven [edge](#edge). At least one square is always filled so that the colour shows, also
for a position of 0 %. A line without a position shows five white squares, for example Growth when fewer than ten
companies of the comparison have the figure. The bar of R1/S1 ends with `↑` and is no position in the past (see
[R1/S1](#r1s1)); the bars of the company lines compare with other companies.

More: [Understanding alerts and charts](alerts.md).

<details>
<summary>How is a bar calculated?</summary>

For the lines 3 to 7, from the last 100 values (today's included):

```math
\text{Position} = \left[ \frac{\text{Values at or below today's value}}{\text{All values}} \right] \times 100
```

shown as at most 99. One square stands for 20 %, and at least one is filled so that the colour shows.

The number of filled squares is the position divided by 20, rounded to the nearest whole number (at least 1, at
most 5).

</details>

## The table of figures

Each line of the table has a number. The folded part **What do these indicators mean?** of a message has one
description per line under the same number. The usual order for a stock: 1 vsSMA200, 2 R1/S1, 3 RSI14, 4 SMA7,
5 VMA7, 6 ROC5, 7 VROC5, 8 vsIndex, 9 Profit, 10 Safety, 11 Growth, 12 Price. When a line is missing, the numbers
move up. Only the lines 3 to 7 count for the chart score.

### vsSMA200

Line 1. SMA200 is the 200-day average ("simple moving average"): the mean of the last 200 daily closes.
vsSMA200 says how far the price is above or below it, in percent.

**The idea.** A price jumps around from day to day. To see the long direction, add up the closes of the last
200 trading days (about ten months) and divide by 200. Do that every day and you get a smooth line that a single
day can hardly move. It answers one question: is the price higher or lower than it was on average over these ten
months? A price above the line is usually read as a long uptrend, a price below it as a downtrend. vsSMA200 is
the distance between price and line in percent.

**What CaSa does with it.** CaSa is stricter than this custom. It calls the trend "up" only when the price is
above a *rising* average, and "down" only below a *falling* one. Within 1 % of the average, or above a falling
average, the trend counts as unclear. The line puts a short move into its long frame: a fall of five days inside
an uptrend is something else than the same fall in a downtrend. CaSa also uses it as a filter: the signals
Positive-5 and Score>6 only come while the price is above its 200-day average.

**How to read it.**

| Value | Sentence in the message and colour |
|---|---|
| more than 1 % above a rising average | the trend is up<br>**Colour:** green |
| more than 1 % below a falling average | the trend is down<br>**Colour:** red |
| within 1 % of the average | trading right at its average, the trend is unclear<br>**Colour:** yellow |
| above a falling or below a rising average | the trend is not clearly up (or down)<br>**Colour:** yellow |

The bar does not show the trend. It shows how today's distance compares with the distance on the 100 days
before.

**Example.** `01 vsSMA200 +8.7% 🟩⬜⬜⬜⬜ >5%`: the price is 8.7 % above its rising 200-day average: the trend
is up (green). The short bar says that the price is closer to its average than on 95 % of the last 100 days.

**When it can mislead.**

- An average of 200 days reacts slowly. After a turn of the price it still points the old way for weeks.
- "Trend up" is no reason to buy. A price far above its average is good for the trend and less attractive for an
  anti-cyclical entry; a fall is interesting for such a buyer only after a bottom and a confirmed recovery.
- With fewer than 200 values the line shows `no data`. The filter of the signals does not block then.

<details>
<summary>How is vsSMA200 calculated?</summary>

```math
\text{SMA200} = \frac{\text{Sum of the last 200 closes}}{200}
```

```math
\text{vsSMA200} = \left[ \frac{\text{Close today}}{\text{SMA200}} - 1 \right] \times 100
```

The average counts as rising when it is higher than 20 days before.

The bar: the share of the 100 days before today on which the price divided by its SMA200 was lower than today.

</details>

### R1/S1

Line 2. Example: `1.2:1`.

**The idea.** Prices often turn at places where they turned before. An area above the price where earlier
rises stopped is called a resistance: sellers were stronger there. An area below the price where earlier falls
stopped is called a support: buyers were stronger there. With both you can ask two questions: how far can the
price rise before it meets the next resistance, and how far can it fall before it meets the next support? The
ratio of the two answers is often called risk/reward.

**What CaSa does with it.** R1 is the nearest resistance, S1 the nearest support. The figure compares the room
up to R1 with the room down to S1: `2.0:1` means twice as much room up as down. R1 and S1 are drawn in the chart
as light bands. You see at which prices the asset turned before and how close today's price is to them. That
helps when you think about a stop or a target of your own.

**How to read it.**

| Ratio | Sentence in the message and colour |
|---|---|
| 2.0:1 or more | at least twice as much room to resistance as to support<br>**Colour:** green |
| above 1.1:1 | more room to resistance than to support<br>**Colour:** yellow |
| 0.9:1 to 1.1:1 | about as much room<br>**Colour:** yellow |
| below 0.9:1 | less room to resistance than to support<br>**Colour:** red |

The bar is no comparison with the past. It shows the room up as a share of the whole range from S1 (0 %) to R1
(100 %) and ends with `↑`.

**Example.** R1 is 6.9 % above the price and S1 5.4 % below it: the ratio is `1.3:1` and the bar shows `56%↑`.

**When it can mislead.** It is information only: in the backtest a "good" ratio did not lead to better results.
A price near its resistance is usually a strong one, and a resistance can break. A price near its high has no
resistance above it: the line then shows `no R1` (near its low: `no S1`) and has no ratio.

<details>
<summary>How is R1/S1 calculated?</summary>

R1 and S1 are the middle of their price areas:

```math
\text{Room up} = \left[ \frac{\text{R1}}{\text{Price}} - 1 \right] \times 100
\qquad
\text{Room down} = \left[ 1 - \frac{\text{S1}}{\text{Price}} \right] \times 100
```

```math
\text{R1/S1} = \frac{\text{Room up}}{\text{Room down}} : 1
```

The price areas come from the turning points of the last 250 days (hourly analysis: 450 hours): a day whose high
is the highest, or whose low is the lowest, of the five days before and the five days after it. Stocks use the
daily high and low, cryptocurrencies the closing prices. Turning points close to each other are merged into one
area. R1 is the nearest area above the price, S1 the nearest below.

The bar: room up divided by the sum of room up and room down, times 100.

</details>

### RSI14

Line 3. RSI is the Relative Strength Index, here over 14 days: a number from 0 to 100.

**The idea.** No price rises or falls in a straight line. There are days with a rise and days with a fall. The RSI
asks one question: over the last 14 days, were the rises stronger than the falls? It compares the average rise
with the average fall. That is the "relative strength" of its name: the rises of an asset against its own
falls, not one asset against another. J. Welles Wilder published it in 1978.

**What the number says.**

- **50:** rises and falls were equally strong.
- **Towards 100:** almost only rises. **Towards 0:** almost only falls. The ends are rarely reached; most of the
  time the RSI moves between 30 and 70.
- **70 or higher** is called "overbought": the price rose a lot in a short time, so some holders may take their
  profit.
- **30 or lower** is called "oversold": the price fell a lot, so those who wanted to sell may have sold.

These limits are customs of chart reading, not laws.

**The trap.** "Oversold" does not mean "now it turns". In a long fall the RSI can reach 30 weeks before the
lowest price and stay there. The reason: the price still makes new lows, but each fall is a little smaller than
the one before, so the RSI stops falling. In a long rise it is the other way round, and the RSI stays above 70
while the price climbs on. Read 30 and 70 as "look closer", not as "buy" or "sell".

**What CaSa does with it.** The sentence of line 3 names the usual limits of 30 and 70. For the
[chart score](#chart-score) and for the colour of the bar CaSa does **not** use them. It ranks today's RSI among
the asset's own last 100 values ([compared with its own history](#compared-with-its-own-history)), because many
assets rarely reach 30 or 70. So two readings stand side by side in a message:

**In general (the sentence)**<br>
Low: 30 or lower: "oversold"<br>
Middle: between 30 and 70<br>
High: 70 or higher: "overbought"

**In CaSa (score and colour)**<br>
Low: among the lowest 30 % of its last 100 values: raises the chart score, green<br>
Middle: no effect, yellow<br>
High: among the highest 30 %: lowers the chart score, red

The lower the RSI stands among its last 100 values, the more points it gives: +1, +2 or +3 for the lowest 30 %,
20 % or 10 %, and −1, −2 or −3 for the highest.

**Example.** `03 RSI14 45.4 🟩⬜⬜⬜⬜ >17%`. By the usual limits an RSI of 45 is neither oversold nor
overbought. For this asset it is low: lower than on 83 % of the last 100 days. So the bar is green and the line
raises the chart score. The message says: "Apple's RSI is 45, above the usual oversold limit of 30, but lower
than on 83% of the last 100 days."

**When it can mislead.**

- A low RSI is no confirmed turn (the trap above): the price can keep falling.
- The two readings can disagree. An RSI of 65 can be green for an asset whose RSI was mostly higher in the last
  100 days, and an RSI of 40 can be red for one whose RSI was mostly lower.
- A high RSI lowers the chart score even while the price keeps rising.

<details>
<summary>How is RSI14 calculated?</summary>

As J. Welles Wilder defined it (the same values as on TradingView). The gain of a day is
its rise and 0 on a falling day, the loss is its fall and 0 on a rising day.

```math
\text{RSI14} = 100 - \left[ \frac{100}{1 + \frac{\text{Average gain}}{\text{Average loss}}} \right]
```

Both averages are running averages over 14 days. The first one is the plain mean of 14 days; after that, for the
gains and in the same way for the losses:

```math
\text{Average gain} = \frac{13 \times \text{Average gain of the day before} + \text{Gain today}}{14}
```

A price that did not move at all has an RSI of 50.

The points for the score: the share of the last 100 RSI values at or below today's, turned round (100 minus it),
then the table in [How is the internal score calculated?](#internal-score)

</details>

### SMA7 and VMA7

Lines 4 and 5. SMA7 is the 7-day average of the price ("simple moving average"), VMA7 the 7-day average of the
trading volume (how much was traded).

**The idea.** One day says little: a price can jump on a piece of news and be back the day after. The mean of
the last seven closes smooths such days out and shows the level of the past week. The same is done with the
trading volume, the number of shares or coins that changed hands. Volume is the weight behind a move: when many
take part, chart readers find a move more convincing, when few take part, less.

**What CaSa does with it.** The value is the average itself (SMA7 in euro, VMA7 as a quantity). The bar shows
where today's average stands within the asset's own last 100 values. It is a level, not a move: "higher than on
80 % of the last 100 days", not "rose for seven days". Together the two say whether the price is high or low for
the last months, and whether much or little trading stands behind it.

**How to read it.**

| SMA7 among its last 100 values | VMA7 among its last 100 values | Effect on the chart score |
|---|---|---|
| among the highest 30 % | normal or heavy | raises it; heavy volume adds to it |
| among the lowest 30 % | normal or heavy | lowers it; heavy volume adds to it |
| in the middle | any | none: without a direction, volume counts nothing |
| high or low | light (lowest 30 %) | none: the level is "less convincing" |

**Example.** "The 7-day average price is higher than on 85% of the last 100 days, on heavy trading": SMA7 gives
+2 points and the heavy volume adds its own points. Both bars are green.

**When it can mislead.**

- A general "good" or "bad" is not possible. A high level raises the chart score, but it also means the asset is
  more expensive than in most of the last 100 days.
- A low level lowers the chart score, also after a rise of a few days: the average is still low for the period.
- In a long rise SMA7 stands near the top most of the time, in a long fall near the bottom.
- Heavy volume does not say whether buyers or sellers drive the price.
- When too many of the last 20 volume values are missing, the volume lines show `no data` and count nothing.

<details>
<summary>How are SMA7 and VMA7 calculated?</summary>

```math
\text{SMA7} = \frac{\text{Sum of the last 7 closes}}{7}
\qquad
\text{VMA7} = \frac{\text{Sum of the last 7 daily volumes}}{7}
```

SMA7 and VMA7 together give one part of the score: see
[How is the internal score calculated?](#internal-score)

</details>

### ROC5 and VROC5

Lines 6 and 7. ROC stands for "rate of change": ROC5 is the change of the price over five days, VROC5 the change
of the trading volume over five days. The messages also call ROC5 "momentum".

**The idea.** How fast does the price move? A rate of change compares today's value with the value some days
ago: 110 € today after 100 € five days ago is +10 %. This speed is also called momentum. Chart readers watch it
because a move that gains speed looks strong to them and a move that loses speed looks tired. The same figure
for the volume shows whether trading grows or shrinks during the move.

**What CaSa does with it.** Both are the change of a trend line, a straight line fitted through the last five
values. A fitted line is less driven by one single day than the plain change from one day to another. So the
figure can differ from the plain price change, which the sentence gives in brackets: "the trend line of the last
five days points 10.3% up (price +9.1%)". For the chart score CaSa again ranks today's value among the asset's
own last 100 values. With the volume next to it you see whether more or less trading stands behind the move.

**How to read it.**

| ROC5 among its last 100 values | VROC5 among its last 100 values | Effect on the chart score |
|---|---|---|
| among the highest 30 % (a rise) | normal or rising | raises it; rising volume adds to it |
| among the lowest 30 % (a fall) | normal or rising | lowers it; rising volume adds to it |
| in the middle | any | none |
| rise or fall | among the lowest 30 % (volume falling) | none: the move is "less convincing" |

The signals Positive-5 and Negative-5 use the value of ROC5 itself, not its rank: they come when the 5-day trend
line first rises above, or falls below, the threshold `seven_day_price_change` of `config.ini` (10 % by default).
Positive-5 only comes above the 200-day average.

**Example.** "(6) ROC5 – positive: Momentum is now strong: the trend line of the last five days points 10.3% up
(price +9.1%). It raises the chart score." and "(7) VROC5 – negative: However, trading volume fell sharply (trend
line −35.0%), making the rally less convincing." Here the falling volume takes the points of line 6 away.

**When it can mislead.**

- ROC5 is not the price change. The two can differ by several points; read the value in brackets.
- "Strong" means strong for this asset: a rise of 3 % can be among the highest of a calm asset's last 100 days.
- A rising price with falling volume is called less convincing (a possible fake-out: the price moves, but volume
  does not support it). That is a custom of chart reading, no proof.
- Five days are short: one or two days can turn the figure.
- A general "good" or "bad" is not possible; in the [backtest](#backtest) Positive-5 and Negative-5 had no proven
  [edge](#edge).

<details>
<summary>How are ROC5 and VROC5 calculated?</summary>

A straight line is fitted through the last five values (least squares: the line with
the smallest distance to all five). The line starts at the first of the five days and ends today:

```math
\text{Rise of the line} = \text{Line today} - \text{Line at its start}
```

The price is measured against the start of the line, the volume against the mean (one day with a very high
volume would pull the start of the line to zero):

```math
\text{ROC5} = \left[ \frac{\text{Rise of the line}}{\text{Line at its start}} \right] \times 100
\qquad
\text{VROC5} = \left[ \frac{\text{Rise of the line}}{\text{Mean of the five volumes}} \right] \times 100
```

A rare special case: when the line of the price starts at or below zero (a price that rose to several times its
level within the five days), ROC5 is measured against the mean as well.

ROC5 and VROC5 together give one part of the score: see
[How is the internal score calculated?](#internal-score)

</details>

### vsIndex

Line 8. Stocks, ETFs and commodities, in the daily analysis: the change of the asset over five days minus that of
its index (e.g. the S&P 500 or the DAX).

**The idea.** When the whole market rises, most stocks rise with it. So a rising price alone does not say
whether the company did well or was only carried along. Take the market out: subtract the change of the index
from the change of the stock. What is left is the stock's own part: a stock that falls 3 % while its index falls
4 % did better than its market. Comparing a stock with its market this way is called relative strength. It is
not the [RSI](#rsi14), which compares the rises of a stock with its own falls.

**What CaSa does with it.** One number in percentage points (`pp`). `+7.9pp` means the stock did 7.9 points
better than the index over five days. The index is the leading index of the home country (German companies: the
DAX, MDAX or SDAX they belong to; ETFs and commodities: the MSCI World), or the comparison index you set in
`assets.ini`.

**How to read it.**

| vsIndex | Meaning and colour |
|---|---|
| above +1pp | the stock did better than its index over five days<br>**Colour:** green |
| −1pp to +1pp | about in line with the index<br>**Colour:** yellow |
| below −1pp | the stock did worse than its index<br>**Colour:** red |

The bar shows the strength of the stock against the index (the price of the stock divided by the index) compared
with the 100 days before.

**Example.** "Over five days Microsoft (+2.1%) did 0.9 points better than the S&P 500": vsIndex is `+0.9pp`, the
bar is yellow.

**When it can mislead.**

- It is information only and counts for no score.
- "Better than the index" can still be a loss.
- Five days are short, and the index of a country is not always the right yardstick for a company that sells
  worldwide.
- Yahoo sends some indices a day late (the Nikkei in the European evening). The comparison then covers the last
  day that has both values, and the message names it.
- The sentence above it in the message ("On the last trading day …") is about one day; vsIndex is about five.

<details>
<summary>How is vsIndex calculated?</summary>

From the closes of the stock and of the index, both on the last day that has a value of
each:

```math
\text{Change over five days} = \left[ \frac{\text{Close today}}{\text{Close five days before}} - 1 \right] \times 100
```

```math
\text{vsIndex} = \text{Change of the stock} - \text{Change of the index}
```

The result is in percentage points (`pp`).

Against an index that includes the dividends (DAX, MDAX, SDAX, TecDAX, OBX) or a fund (MSCI World), the stock
counts its dividends too, so it does not look weaker on its ex-date; against a price index (S&P 500, FTSE 100,
CAC 40 …) only its price. A stock quoted outside the euro is compared in the currency of its exchange.

The bar: the share of the 100 days before today on which the price of the stock divided by the index was lower
than today.

</details>

### Profit, Safety, Price, Growth

Lines 9 to 12, in the order of the message: Profit, Safety, Growth (the three quality lines), then Price (the
valuation). Stocks only, in the daily analysis, from the yearly accounts at Yahoo. The line
[Company](#company) in the head sums them up in two words.

**What it means.** *In general:* four common questions about a company: does it earn well, can it pay its debts,
does it grow, and how expensive is it? *In CaSa:* one figure for each question. The value is the figure itself;
the bar compares the stock with the large companies of the same sector in CaSa's comparison list (about 30 per
sector, 330 in all), not with its own past.

**Profit**<br>
Gross profit divided by everything the company owns (total assets)

**Safety**<br>
The Altman Z''-score, a model's estimate of the insolvency risk, no guarantee: "safe" above 2.6, "risk" below 1.1

**Growth**<br>
Revenue growth of the last year

**Price**<br>
The valuation EV/EBITDA: company value divided by the earnings before interest, tax, depreciation and amortisation of the last 12 months; "loss" when these earnings are negative. The sentence also compares the stock with its own past year-ends: that value comes from the last yearly accounts and can differ

**Why it is useful.** The chart figures say nothing about the business. These four lines show whether a company
is robust enough to recover from a drop. Sectors have different normal margins, growth and valuations (a utility
is never as profitable per asset as a software company), so CaSa compares within the sector.

**How to read it.**

**Profit**<br>
`>97%` = more profitable than 97 % of the companies of its sector<br>
Green: top third<br>
Red: bottom third

**Safety**<br>
The word of the zone: `safe`, `grey` or `risk`<br>
Green: safe<br>
Red: risk

**Growth**<br>
`>60%` = grew faster than 60 % of them<br>
Green: top third<br>
Red: bottom third

**Price**<br>
`>12%` = cheaper than 12 % of them: more bar is cheaper<br>
Green: top third (cheap)<br>
Red: bottom third (expensive)

Special values: `bank` for banks, insurers and asset managers in Profit, Safety and Price (these figures do not
fit them); `exchange` for exchanges with a clearing house in Profit and Safety (the margins of their members are
on their balance sheet); `loss` in Price with an operating loss; `no data` when Yahoo has no figure. Card,
payment and data companies get all four lines.

**Example.** "(9) Profit – positive: Gross profit is 74% of total assets, more than at most large Technology
companies. The business earns well on what it owns." and `12 Price 28x 🟥⬜⬜⬜⬜ >12%`: at 28 times its
EBITDA the stock is cheaper than only 12 % of the large companies of its sector, so more expensive than most.

**When it can mislead.**

- Profit, Price and Growth are positions in a comparison list, not absolute verdicts. A general "good" or "bad"
  is not possible: "cheaper than most" does not prove a stock cheap.
- The figures come from the last yearly accounts and are loaded again after 7 days. They can be many months
  behind the business.
- In CaSa's test (2023–2026) these figures did not tell good alarms from bad ones. They are information only:
  they change no alarm and no score. The studies behind them measure about 12 months, so they are no timing
  signal.
- When fewer than ten companies of the sector have a figure, the bar compares with all companies of the list
  and the words say "large companies".
- Not for ETFs, commodities and crypto.

#### Safety (Altman Z'')

*In general:* the Altman Z''-score is a model that estimates from the balance sheet how likely a company is to
become unable to pay its debts. It uses book values and is meant for all industries. *In CaSa:* the line Safety
shows the score and its zone:

| Z''-score | Zone | Sentence in the message |
|---|---|---|
| above 2.6 | safe | a low estimated insolvency risk |
| above 1.1 up to 2.6 | grey | a moderate estimated insolvency risk |
| 1.1 or lower | risk | a high estimated insolvency risk |

Example: "(10) Safety – positive: The Altman Z''-score is 13.2: a low estimated insolvency risk. A good sign, no
guarantee."

Where it misleads: it is the estimate of a model, no forecast. Losses weigh heavily in this model, also for a
company with much cash: a high insolvency risk next to an operating loss gets this note in the message. The zone
decides the colour and the word; the length of the bar is the position among the companies of the sector. In
the line [Company](#company) the zone "risk" adds `(weak balance sheet)`.

#### Price (EV/EBITDA)

*In general:* EV/EBITDA is a common valuation figure. EV (enterprise value) is the company value: the market
value of all shares plus debt minus cash. EBITDA is the earnings before interest, tax, depreciation and
amortisation. `28x` means: the company costs 28 times its EBITDA of one year. A lower figure is a cheaper
valuation. *In CaSa:* the line Price shows this figure on the last 12 months and today's price, and ranks it
within the sector.

Example: "(12) Price – positive: Measured by EV/EBITDA, it is cheaper than most large Technology companies (15x
on the last 12 months) and cheaper than at its past year-ends (on its last yearly accounts 18x now against a
median of 24x)."

Where it misleads:

- It compares different businesses: one with many factories and machines has a lower EV/EBITDA at the same
  value, so a low figure alone does not prove a stock cheap.
- With an operating loss (`loss`) the figure says nothing: CaSa cannot tell from it whether the stock is cheap
  or expensive, and the line has no rating.
- The comparison with its own past year-ends uses the yearly accounts on both sides, so its value now can differ
  from the line Price. "Cheaper" or "more expensive" is said from more than 10 % away from the median of the past
  year-ends. Against its own past a valuation mostly shows how the mood of the market changed.
- A high valuation is not "too expensive" by itself: it needs growth to justify it.

<details>
<summary>How are Profit, Safety, Price and Growth calculated?</summary>

From the last yearly accounts (Price: the last 12 months and today's market value):

```math
\text{Profit} = \left[ \frac{\text{Gross profit}}{\text{Total assets}} \right] \times 100
\qquad
\text{Growth} = \left[ \frac{\text{Revenue of the last year}}{\text{Revenue of the year before}} - 1 \right] \times 100
```

```math
\text{Safety} = 6.56 \times \frac{\text{Working capital}}{\text{Total assets}} + 3.26 \times \frac{\text{Retained earnings}}{\text{Total assets}} + 6.72 \times \frac{\text{EBIT}}{\text{Total assets}} + 1.05 \times \frac{\text{Equity}}{\text{Total liabilities}}
```

```math
\text{Price} = \frac{\text{Market value} + \text{Debt} - \text{Cash}}{\text{EBITDA}}
```

Working capital is what the company can turn into money within a year minus what it must pay within a year;
EBIT is the earnings before interest and tax. The **rank** behind a bar (and behind the line
[Company](#company)) compares the stock with the other large companies of its sector (with fewer than ten of
them: with all companies of the list):

```math
\text{Rank} = \left[ \frac{\text{Companies with a worse value}}{\text{Companies with the figure}} \right] \times 100
```

"Worse" is a lower value for Profit, Safety and Growth and a higher EV/EBITDA for Price: a high rank of Price
means cheap.

The stock itself is left out of the comparison. The comparison list (`quality_list.txt`) comes with CaSa and is
the same for everyone: companies listed in the USA or in Europe. Growth is only computed when the two latest
yearly accounts are about one year apart. More: [Understanding alerts and charts](alerts.md) and
[Configuration](configuration.md).

</details>

## In the chart

These terms have no line in the table of figures. You see them in the chart below a message. How to read a
whole chart: [Understanding alerts and charts](alerts.md).

### EMA 12 and 26

The two dotted lines of the chart. EMA stands for "exponential moving average": an average that weights recent
days more than older ones. CaSa draws a fast one over 12 days and a slow one over 26 days and calls them the
12-day and the 26-day average.

**The idea.** A moving average follows the price with a delay: the more days it covers, the slower it is. Put a
fast and a slow average into one chart. When the price turns up, the fast one turns first and after a while
crosses the slow one from below. Chart readers take this crossover as a sign that the short trend has turned
up; a cross from above as a sign that it has turned down.

**What CaSa does with it.** The two averages are drawn in the chart and stand behind several signals:

| What happens | Signal in CaSa |
|---|---|
| the 12-day average crosses the 26-day average upwards | Cross-EMA Buy ("Trend turns up") |
| the 12-day average crosses it downwards | Cross-EMA Sell ("Trend turns down"), only for assets you hold |
| the 12-day average turns up after a strong sell-off | [Oversold](#oversold) |
| the 12-day average turns up after a 100-day low, or down after a 100-day high | 100-day low, 100-day high |
| the 12-day average rises when the price closes above your buy zone again | "Turn up" of a plan ([buy zone](#buy-zone-sell-zone-stop)) |

CaSa uses the turn of the 12-day average to wait: a message after a 100-day low comes when the average turns up,
not on the day of the low while the price may still keep falling.

**How to read it.** The fast average above the slow one: the short trend points up; below it: down. Triangles in
the chart mark the crossovers. Dots mark the highest (red) and lowest (green) value of the 12-day average within
the 100 days shown; they are hidden when a chart pattern is drawn.

**Example.** `Trigger: 12 > 26-day average (100d)`: today the fast average closed above the slow one, the day
before it was below.

**When it can mislead.** An average follows the price with a delay, so a crossover comes after a part of the
move. In the [backtest](#backtest) neither crossover had a proven [edge](#edge); after
Cross-EMA Buy the price did slightly worse than on an average day. A general "good" or "bad" is not possible.

<details>
<summary>How are the EMAs calculated?</summary>

Each day the average moves a fixed share of the way towards the new close:

```math
\text{EMA today} = \text{EMA of the day before} + \frac{2}{\text{Days} + 1} \times \left[ \text{Close today} - \text{EMA of the day before} \right]
```

with 12 days for the fast and 26 days for the slow average (shares of 2/13 and 2/27). The first value is the
first close of the loaded history.

"Turns up" means: the 12-day average is higher today than the day before, and the day before it was not higher
than two days before. "Turns down" is the mirror of it.

</details>

### Bollinger Bands

Two thin grey lines in the chart with a light grey area between them.

**The idea.** How far does a price usually move away from its average? Take the 20-day average and measure how
much the closes of these 20 days scattered around it. Draw one line twice that scatter above the average and one
twice below it: most closes of the period lie between the two lines. After calm weeks the lines are close
together, after restless weeks far apart. The bands are named after John Bollinger, who introduced them in the
1980s.

**What CaSa does with it.** The bands are drawn in every chart with the usual setting (20 days, 2 standard
deviations). They belong to no signal, no score and no line of the table. The request to the AI Guide names
where the price stands between the two bands. You see at a glance whether today's price is inside its usual
range or at its edge, and whether the asset is calm (narrow bands) or restless (wide bands).

**How to read it.**

| Price | Meaning |
|---|---|
| near the upper band | high for the last 20 days |
| in the middle | near its 20-day average |
| near the lower band | low for the last 20 days |

**When it can mislead.** A price at the upper band is not "too high" and one at the lower band is not "cheap":
the bands only describe the last 20 days. A general "good" or "bad" is not possible.

<details>
<summary>How are the Bollinger Bands calculated?</summary>

```math
\text{Middle} = \frac{\text{Sum of the last 20 closes}}{20}
```

```math
\text{Upper band} = \text{Middle} + 2 \times \text{Standard deviation of the last 20 closes}
\qquad
\text{Lower band} = \text{Middle} - 2 \times \text{Standard deviation of the last 20 closes}
```

The standard deviation says how far the 20 closes scatter around their mean.

</details>

### Volume profile

The grey bars on the right of the chart.

**The idea.** The usual volume bars answer the question "how much was traded on each day?". A volume profile
turns the question round: "how much was traded at each price?". Its bars lie sideways, each at the height of its
price. A long bar marks a price at which much changed hands, a short one a price that was passed quickly.

**What CaSa does with it.** The profile covers the same history as R1 and S1 (the last 250 trading days in a
daily chart, 450 hours in an hourly chart) and is shown for the prices of the chart. You see where the volume
formed and how the price passed the zones R1 and S1.

**How to read it.** The longest row is the price with the most volume. The darker part is the value area: the
rows around it that hold 70 % of the volume.

**When it can mislead.** It is only to look at: alarms, the scores and the AI do not use it. It looks back over
many months and says nothing about where the price goes next. Without hourly data each day's volume is spread
evenly from its low to its high; the chart does not mark this.

<details>
<summary>How is the volume profile calculated?</summary>

Daily charts use hourly bars (stocks from Yahoo, crypto from Binance, the pair in `assets.ini`), each day
weighted with its full daily volume (Yahoo's hourly bars miss the opening and closing auctions); hourly charts
use their own bars (crypto: Binance's hourly volume, as CoinGecko's is a 24-hour sum). Without hourly bars each
day's volume is spread from its low to its high (crypto: Binance's day candles; without a Binance pair or answer
from the previous to the current price). The profile has as many rows as the data carry: 40 to 150, a row about
a third of a bar's normal range.

The value area starts at the row with the most volume. The larger of the two neighbouring rows is added again
and again until the area holds 70 % of the volume.

</details>

### Chart patterns

Pink lines in the chart, with the name of the pattern, and the line `Pattern: …` below the figures.

**What it means.** *In general:* chart patterns are shapes in a price line that chart readers take as a sign of
a turn, for example two peaks at the same height (a double top). *In CaSa:* six patterns are searched: double top
and double bottom, triple top and triple bottom, head and shoulders and inverse head and shoulders. The
**neckline** is the line the price must break to complete the pattern. Only clear patterns are shown. CaSa
searches the daily charts of stocks, ETFs and commodities; cryptocurrencies and hourly charts are not searched.

**Why it is useful.** A pattern names a price that matters: the neckline, and the closing price that ends the
pattern.

**How to read it.**

| In the message | Meaning |
|---|---|
| "A possible double bottom is forming, not confirmed yet." | all rules of the shape are met and the price is near the neckline, but has not broken it |
| "The price broke up out of a double bottom." | a clear close beyond the neckline |
| "No chart pattern was found." | searched, nothing clear |

A bottom pattern breaks upwards, a top pattern downwards. The signals "Pattern breakout up" and "Pattern
breakout down" report a fresh breakout.

**When it can mislead.** In CaSa's backtest (126 stocks and ETFs, 9 years) chart patterns gave no advantage; after
60 days the result was slightly worse than on an average day. CaSa therefore shows no price target. A pattern
that "is forming" often does not complete. A general "good" or "bad" is not possible.

<details>
<summary>Which rules make a pattern?</summary>

- Closing prices only, no one-day spikes.
- A turning point counts once the close has moved back 2 average daily ranges from it. The average daily range
  (ATR) is the mean of the last 14 daily ranges between high and low, a gap to the close before included.
- The peaks (and the two troughs of a triple) lie within 3 % of each other and within 0.3 times the pattern's
  height.
- The two peaks of a double (the first and last of a triple) are at least 20 days apart, about a month.
- The pattern is at least 3 average daily ranges high. A head is more than 3 % beyond the shoulders.
- There was a trend before the pattern.
- A breakout counts with a close at least half an average daily range beyond the neckline, within 20 days after
  the pattern. Weaker or later breakouts are not reported.

With `patterntraining = yes` in `[beta]` of `config.ini`, buttons below a chart ask whether the pattern is clear,
borderline or wrong. More: [Understanding alerts and charts](alerts.md) and [Configuration](configuration.md).

</details>

### Phases (beta)

A flat band above the daily chart. Beta: it only appears with `phases = yes` in `[beta]` of `config.ini`.

**What it means.** *In general:* a price history can be cut into stretches in which the price rose, fell or
moved sideways. *In CaSa:* the band marks these stretches of the shown days as **↗ Rising**, **→ Sideways** or
**↘ Falling**, side by side and each as wide as its days. A rise or fall of 22 days or more also shows its
change. The newest stretch is **? Unknown** while it is younger than 25 days, because it can still turn.

**Why it is useful.** You see how the last months were made up without measuring the chart yourself.

**When it can mislead.** It is display only, not a signal: it describes what happened and forecasts nothing. A
stretch is only named after the fact. Hourly charts have no band.

<details>
<summary>How is a phase found?</summary>

A rise starts when the price climbs 6 times its usual daily range (the median of 250 days) from a low. It ends
after a fall of that size or after 20 days without a new high. A pause of less than 15 days inside a trend and a
trend of less than 25 days count as sideways. A fall is found the same way, mirrored. More:
[Configuration](configuration.md).

</details>

## Your own position

### FIFO

"First in, first out": when you sell a part of a position, CaSa counts the oldest buy as sold first. That decides
which buy price a sale is compared with, and so your profit or loss. CaSa reads your buys and sales from
`transactions.csv`. More: [Configuration](configuration.md).

### P&L

Profit and loss: what your position is worth now compared with what you paid for it (by [FIFO](#fifo), dividends
included), in euro or percent.

**How to read it.** A plus is a profit, a minus a loss. It is a profit or loss on paper until you sell. The
[loss limit](#loss-limit) watches this figure.

**When it can mislead.** The dividends are an estimate from Yahoo, before tax. The fee of a later sale is not
known yet and not included.

<details>
<summary>How is P&L calculated?</summary>

"Cost" is what you paid, fees included, for the units you still hold; the dividends are
those of these units:

```math
\text{Profit or loss} = \text{Units} \times \text{Price now} - \text{Cost} + \text{Dividends}
```

```math
\text{Profit or loss in percent} = \left[ \frac{\text{Profit or loss}}{\text{Cost}} \right] \times 100
```

</details>

### Loss limit

A percentage you set in `config.ini` (`total_loss_limit`, e.g. −5). When the loss ([P&L](#pl)) of a position you
hold crosses it, CaSa sends an alarm: on the day it crosses the limit, and again after a recovery above it. The
alarm uses the current price and says "Intraday" while the trading day runs. It is a risk alarm for your own
limit, not a forecast. It is a message; nothing is sold.

### Buy zone, sell zone, stop

The prices of your own plan for an asset (`/plan_alert`):

**Buy zone**<br>
After the price was in your buy zone: a daily close above it again with a rising 12-day average ("Turn up"). The buy zone itself sends no message

**Sell zone**<br>
When the hourly check finds the price at or above your sell zone (for an asset you hold)

**Stop of your plan**<br>
After a daily close below your stop; the plan ends

**Break-above (optional)**<br>
After the first daily close above a level you set over the price, e.g. a resistance ("Breakout"). Your own reminder, not a tested signal

**Loss limit**<br>
When the loss of a position you hold crosses the percentage you set, in the daily analysis

A plan can sleep until a day (`active-from`), for example until the day after the yearly results: before it
CaSa checks none of the three prices. A stop in CaSa is a message after the daily close, not an order at your
broker. More: [Configuration](configuration.md) and [Features](features.md#investment-planning).

## The tests

### Backtest

A test of a signal on past prices: what happened after every day on which the signal would have come? CaSa's
signals were tested on ten years of prices. More: [Do the alerts predict anything?](backtest.md)

### Edge

A proven advantage: after the signal the price does measurably better (or worse) than after an ordinary day, by
more than chance can explain. "No proven edge" means the tests could not show such an advantage. It does not prove
that there is none: a small effect can be too small for these tests to see.

## Other lines of a message

These lines are explained where they belong:

**In short**<br>
One or two plain sentences from the figures: what happened, no forecast<br>
More: [Understanding alerts and charts](alerts.md)

**Crypto Fear & Greed (Bitcoin only)**<br>
The mood of the whole crypto market, from 0 (extreme fear) to 100 (extreme greed). Background only, no buy or sell signal<br>
More: [Understanding alerts and charts](alerts.md)

**Market stress (stocks)**<br>
The OFR Financial Stress Index: low, normal, raised or high compared with all days since 2000. Background only<br>
More: [Features](features.md#stock-and-crypto-analysis)

**Share / Target**<br>
The share of a stock or ETF in your stocks against your target weight<br>
More: [Features](features.md#investment-planning)

**Amount >1 year (crypto)**<br>
The part of your holding that is older than one year<br>
More: [Understanding alerts and charts](alerts.md)

**Data note**<br>
What CaSa found when it checked the loaded prices<br>
More: [Understanding alerts and charts](alerts.md)

**Next:** [Understanding alerts and charts](alerts.md)
