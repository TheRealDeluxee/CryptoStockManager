# Glossary: the terms in CaSa's messages

[← Back to the README](../readme.md)

*This page contains AI-generated content. [Learn more](../readme.md#how-ai-is-used-in-casa)*

Tap an underlined term in Telegram to jump straight to its explanation. Open the calculation at the end of an entry if you want to check the maths. You do not have to read this page from top to bottom: look up one term when it appears in a message, and you learn them along the way.

**Why is my RSI green at 45?** The number measures recent gains against losses. The bar rates it: 45 is low for this asset, and a low RSI is rated positive. So the bar is long and green. [See the example](#rsi14).

**Does a high Chart Activity mean that the price rises?** No. It says how unusual the day is. The direction stands in the line [Situation](#situation) below it. [See what gives points](#chart-activity).

**Did CaSa tell me to trade?** No. CaSa gives notices, not advice: an alert means a rule was met and no figure on this page is a forecast. CaSa's [historical tests](backtest.md) found no proven advantage for the signals tested.

Examples illustrate the rules. Where a chart uses simulated prices, the text gives the same lesson without the image.

## On this page

The terms in the order in which a message shows them:

- **The first lines:** [Lynch type](#lynch-type) · [Trigger](#trigger) · [100d and 100h](#100d-and-100h)
- **The head of the message:** [Chart Activity](#chart-activity) · [Situation](#situation) (with
  [more situations](#more-situations)) · [Activity > 6](#activity--6) · [Oversold](#oversold) ·
  [Company](#company) · [Investment Risk](#investment-risk)
- **How CaSa compares:** [Compared with its own history (percentiles)](#compared-with-its-own-history) ·
  [The bars](#the-bars) · [Ratings](#ratings)
- **The table of figures:** [vsSMA200](#vssma200) · [R1/S1](#r1s1) · [RSI14](#rsi14) ·
  [SMA7 and VMA7](#sma7-and-vma7) · [ROC5 and VROC5](#roc5-and-vroc5) · [vsIndex](#vsindex) ·
  [Profit, Safety, Price, Growth](#profit-safety-price-growth) (with [Altman Z''](#safety-altman-z) and
  [EV/EBITDA](#price-evebitda))
- **In the chart:** [EMA 12 and 26](#ema-12-and-26) · [Bollinger Bands](#bollinger-bands) ·
  [Volume profile](#volume-profile) · [Chart patterns](#chart-patterns) · [Phases (beta)](#phases-beta)
- **Your own position:** [Transactions](#transactions) · [FIFO](#fifo) · [P&L](#pl) · [Loss limit](#loss-limit) ·
  [Buy zone, sell zone, stop](#buy-zone-sell-zone-stop) · [Share and target](#share-and-target) ·
  [Potential/risk ratio](#potentialrisk-ratio) · [Risk profile](#risk-profile) · [Strategy fit](#strategy-fit)
- **The tests:** [Backtest](#backtest) · [Edge](#edge)
- [Other lines of a message](#other-lines-of-a-message)

## Two numbers that are easy to mix up

**[Chart Activity](#chart-activity)**<br>
How unusual are today's chart figures, compared with the last 100 days of the same asset? In every message<br>
Range: 0 to 15, 0 is an ordinary day

**[Investment Risk](#investment-risk)**<br>
How strongly did the price swing over five years? In every message<br>
Range: 1 to 7

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_tip.png">
  <img src="figures/knobit_tip.gif" align="left" width="64" alt="">
</picture>

**Knobit's tip.** The two numbers answer different questions and are never added up. Two more lines have no such number: [Situation](#situation) names what is happening, and [Company](#company) is made of words.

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
business itself; the AI Guide can offer another interpretation. The line is left out for ETFs, commodities and crypto
and when the type is unclear (for example a smaller company with revenue growth between 5 % and 20 %).

More: [Understanding alerts and charts](alerts.md).

### Trigger

Example: `Trigger: 12 > 26-day average (100d) – worth a look`

The trigger says what happened in the chart and caused the message. The words at the end of an alarm say what the signal asks
of you: "worth a look" after a rise signal, "review your position" after a fall signal for an asset you hold, "a
warning" for one you only watch. [Activity > 6](#activity--6) has no direction: it says "look at the Situation". It is
never advice to buy or sell. Several signals of one analysis stand below each other in one message, a silent one with
"(info)" at its end. All triggers:
[Understanding alerts and charts](alerts.md#trigger).

### 100d and 100h

The time span of the analysis. `100d` is the daily analysis: the last 100 finished trading days. `100h` is the
hourly analysis of cryptocurrencies: the last 100 hours. `Manual request (100d)` means you asked for the analysis
yourself with `/analyse`.

In the hourly analysis every figure counts hours where this page says days: RSI14 covers 14 hours, SMA7 seven
hours, the "200-day average" is a 200-hour average. The line vsIndex, the company lines and chart patterns exist
only in the daily analysis.

## The head of the message

<a name="chart-score"></a>

### Chart Activity

Example: `Chart Activity: 8/15 (unusual)`.

**The idea.** Every asset moves in its own way. A rise of 3% in five days is an ordinary week for one stock and a rare one for another. So CaSa takes five figures of today's chart and asks: is this one of the highest or lowest values of the last 100 days of the same asset (hourly analysis: the last 100 hours)? Each figure at such an edge gives points. The sum is a number from 0 to 15. 0 is an ordinary day. The higher the number, the more unusual the day.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/activity_scale.png">
    <img src="figures/activity_scale.png" width="480" alt="The scale of Chart Activity from 0 to 15: 0 and 1 normal on 48 of 100 days, 2 and 3 slightly unusual on 29, 4 to 6 noticeable on 17, 7 to 9 unusual on 5, 10 to 15 very unusual on 1 to 2 of 100 days">
  </picture>
</p>

The days in the picture were counted over ten years and 134 assets, almost all of them stocks.

<a name="activity-direction"></a>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_tip.png">
  <img src="figures/knobit_tip.gif" align="left" width="64" alt="">
</picture>

**Does 12/15 mean that the price rises?** No. The number has no direction. A crash and a rally, both on heavy trading, can show the same 12. What happens and in which direction says the line below it: [Situation](#situation).

**Which figures give points?** The lines 3 to 7 of the table, each 0 to 3 points:

- **[RSI14](#rsi14), [SMA7](#sma7-and-vma7) and [ROC5](#roc5-and-vroc5):** when they are unusually high or unusually low. Both sides count the same.
- **[VMA7](#sma7-and-vma7) and [VROC5](#roc5-and-vroc5)**, the trading volume: only when they are unusually high. Little trading is no activity.

| Among the last 100 days | Points |
|---|---|
| highest or lowest 10 % | 1 |
| highest or lowest 5 % | 2 |
| highest or lowest 2 % | 3 |

The [200-day trend](#vssma200), [support and resistance](#r1s1), the [index](#vsindex), the company and the Investment Risk do not count.

**Why are the points only added, never subtracted?** Because every edge is a reason to look. An example with invented points, a price that bounces after a sell-off:

- RSI14 is still unusually low → **2**
- SMA7 is unusually low → **3**
- ROC5 is unusually high, because the price jumped → **3**
- VROC5 is unusually high, because many traded → **2**

Together **10/15 (very unusual)**. If low counted as minus and high as plus, the parts would cancel each other out, and one of the rarest days would look like a quiet one.

**Why does a green or red bar give no points?** The [colour of a bar](#the-bars) starts earlier than the points: among the highest or lowest 30 % of the 100 days, the points only among the outer 10 %. So `>85%` is coloured and gives 0 points. The folded part of the message names the figures that count, for example: "One of the five values (3–7) counts as unusual (highest or lowest 10% of the last 100 days). High: average volume (5)."

**Does "Activity" mean trading volume?** Only partly. In stock trading "unusual activity" often means heavy trading. Here at most 6 of the 15 points come from the volume. Nor does the number measure how strongly the price swings: that is the Investment Risk.

**Can I compare two assets?** Only in one way: 8/15 is a rare day for both. The moves behind it can be very different, 2% for a quiet stock and 20% for a coin, because each is measured against its own past.

**Chart Activity or Investment Risk?** The first looks at today, the second at five years. All combinations are possible:

- `Chart Activity: 1/15` with `Investment Risk: 6/7`: an ordinary day of an asset that swings a lot.
- `Chart Activity: 11/15` with `Investment Risk: 2/7`: a rare day of an asset that is usually calm.

**What CaSa does with it.**

- The signal [Activity > 6](#activity--6) comes when the number rises above 6, on days up and down. It asks for nothing else.
- The signal [Oversold](#oversold) needs a day above 6 with figures that point down, and within ten days a turn upwards.
- Positive-5, Cross-EMA Sell and the Loss limit are marked as important when the number is above 6 and the figures point the same way as the signal.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Reading 12 as "80% chance" or as a grade. It is neither: CaSa's [backtest](#backtest) found no proven [edge](#edge) for the alerts built on this number. Look closer instead: read the line [Situation](#situation) first, then the lines 3 to 7.

With fewer than 49 days (hours) of prices the line says `not available yet (too little history)`. Without usable volume data only the three price figures count, so the number ends at 9.

More: [Understanding alerts and charts](alerts.md).

<a name="internal-score"></a>

<details>
<summary>How is it calculated?</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/activity_steps.gif">
    <img src="figures/activity_steps.gif" width="480" alt="Animation in three steps with sample figures: 1. five figures of today among their last 100 days, 2. the places at the edge give points: RSI14 0, SMA7 2, VMA7 1, ROC5 3, VROC5 2, 3. the sum is 8 of 15, unusual">
  </picture>
</p>

**Step 1: the place.** For each of the five figures CaSa sorts the last 100 values, today's included, and counts today's place from the nearer edge. The highest value has place 1 from the top, the lowest has place 1 from the bottom. Equal values count as if they stood in front of today's: a value that many days share is no edge.

**Step 2: the points.**

- Place 1 or 2: **3 points**
- Place 3 to 5: **2 points**
- Place 6 to 10: **1 point**
- From place 11 on: **0 points**

For VMA7 and VROC5 only the places from the top count.

**Step 3: the sum.** Five figures with at most 3 points each: 0 to 15.

**Example** (the animation, invented numbers). RSI14 has place 24 from the top: 0. SMA7 has place 4: 2. VMA7 has place 8: 1. ROC5 is the highest of the 100 days: 3. VROC5 has place 5: 2. Together 0 + 2 + 1 + 3 + 2 = **8/15**.

**The direction.** CaSa does not show it as a number, but uses it for [Oversold](#oversold) and for the mark "important" of an alarm: the points of RSI14, SMA7 and ROC5 at the upper edge minus those at the lower edge. Above 0 the figures point up, below 0 down, at 0 they contradict each other.

</details>

### Situation

Example: `Situation (beta): No. 9 Breakout`.

**The idea.** Chart Activity says *how unusual* the day is. This line says *what has happened*: a number and a name. The figures behind it are in the folded part of the message, in the block **Situation**. The line stands in every daily analysis, and it is still in test (beta).

**All names at a glance.** Every situation has a fixed number. Tap a name for a picture, an example and the typical mistake. From 1 to 24 an odd number points up and an even one points down. That says where the price has gone, not where it will go.

**Chart patterns**

- **1** [Double bottom](situations.md#no-1-double-bottom)
- **2** [Double top](situations.md#no-2-double-top)
- **3** [Triple bottom](situations.md#no-3-triple-bottom)
- **4** [Triple top](situations.md#no-4-triple-top)
- **5** [Inverse head and shoulders](situations.md#no-5-inverse-head-and-shoulders)
- **6** [Head and shoulders](situations.md#no-6-head-and-shoulders)

**Support and resistance**

- **7** [Turn at support](situations.md#no-7-turn-at-support)
- **8** [Turn at resistance](situations.md#no-8-turn-at-resistance)
- **9** [Breakout](situations.md#no-9-breakout)
- **10** [Fall below support](situations.md#no-10-fall-below-support)
- **11** [Breakout held](situations.md#no-11-breakout-held)
- **12** [Fall confirmed](situations.md#no-12-fall-confirmed)
- **13** [Support regained](situations.md#no-13-support-regained)
- **14** [Failed breakout](situations.md#no-14-failed-breakout)

**Highs, lows and large moves**

- **15** [Higher low](situations.md#no-15-higher-low)
- **16** [Lower high](situations.md#no-16-lower-high)
- **17** [Strong rise](situations.md#no-17-strong-rise)
- **18** [Sharp fall](situations.md#no-18-sharp-fall)
- **19** [Gap up](situations.md#no-19-gap-up)
- **20** [Gap down](situations.md#no-20-gap-down)
- **21** [New 52-week high](situations.md#no-21-new-52-week-high)
- **22** [New 52-week low](situations.md#no-22-new-52-week-low)

**Phases**

- **23** [Rising phase](situations.md#no-23-rising-phase)
- **24** [Falling phase](situations.md#no-24-falling-phase)
- **25** [Sideways phase](situations.md#no-25-sideways-phase)

**Without a counterpart**

- **26** [Narrow price range](situations.md#no-26-narrow-price-range)
- **27** [Back at the old resistance](situations.md#no-27-back-at-the-old-resistance)
- **28** [Back at the old support](situations.md#no-28-back-at-the-old-support)
- **29** [Breakout lost](situations.md#no-29-breakout-lost)
- **30** [Record volume](situations.md#no-30-record-volume)
- **31** [Phase not clear](situations.md#no-31-phase-not-clear): reserved, no longer given

**The block Situation also names the phase.** For example `Phase: No. 24 Falling phase, since 05/11`. So you see whether a breakout goes with the last weeks or against them.

**A percentage is an early stage.** `No. 1 Potential double bottom (60%)` means: 60% of the way to the finished shape is done. The folded part says what is missing: `complete above 101.00 €`. An early stage appears from 50% on, once it has lasted three days, and goes away below 40%. It is **not** a probability: in CaSa's test about a third of the early double bottoms were completed.

On about 61 of 100 days no event has happened. The line then names only the newest [phase](#phases-beta) of the price (23, 24 or 25).

When the phase is not known either, the line says `no situation detected`, for example for crypto, which CaSa analyses by closing prices only.

**The six main names as pictures.** The left column points up, the right one down.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/situation.png">
    <img src="figures/situation.png" width="480" alt="Six small price charts with simulated data. Up: turn at support, breakout, strong rise. Down: turn at resistance, fall below support, sharp fall">
  </picture>
</p>

- **Turn at support:** the price fell to a [support](#r1s1), did not close below it and has clearly left it upwards.
- **Breakout:** the price closed clearly above a [resistance](#r1s1) that had held before.
- **Strong rise:** within five days the price rose as far as it usually moves in four whole days.
- **Turn at resistance:** the price rose to a resistance, did not close above it and has clearly left it downwards.
- **Fall below support:** the price closed clearly below a support that had held before.
- **Sharp fall:** the opposite of the strong rise.

There are also [more situations](#more-situations), for example a price gap, a failed breakout or a higher low.

**What does "clearly" mean?** That depends on the asset. 3% is a lot for a calm stock and an ordinary day for a coin. So CaSa measures in average daily ranges: the usual distance between the high and the low of a day. An example with a resistance at €100:

- A calm stock moves about €2 a day. A breakout needs half of that: a close at €101 or higher.
- A coin moves about €6 a day. It needs a close at €103 or higher.

**Why is there no word about the volume?** Because the volume does not decide whether a breakout is there: the price has closed above the resistance, or it has not. Whether much was traded is a second question. The lines [VMA7](#sma7-and-vma7) and [VROC5](#roc5-and-vroc5) and the volume bars in the chart answer it.

**The price made a new high a week ago. Why is that no resistance?** Because nothing has happened there yet. A price counts as an area here once the price has turned at it, or as the highest price of the whole period after 20 days. Otherwise every small dip below a fresh high would be a "failed breakout".

**How long does a name stay?** A breakout or a fall below support (also held, confirmed, failed, lost or regained), a turn, a strong move, a completed pattern, a higher low and a lower high stay up to five days, as long as the price still confirms them. All others are named only on days they fit. When several fit, the newest one stands at the top, and the folded part explains each of them in a line of its own. CaSa keeps them all: [situations.csv](configuration.md#situationscsv-created-automatically).

**Read two lines together.** `Chart Activity: 11/15 (very unusual)` and `Situation (beta): No. 7 Turn at support`: a rare day for this asset. The price fell to its support and has left it upwards. The folded part adds how far: `4.2% above support`, and `Phase: No. 24 Falling phase`. The last weeks went down, so this is a move against them. Whether the turn holds is open.

An hourly analysis is not searched: its line says `only in the daily analysis`.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Taking a name for a forecast. A breakout often falls back, and on made-up prices, where a coin decides whether a day goes up or down, the names come about as often as on real ones. An earlier version of the six main names had no proven [edge](#edge) in CaSa's [backtest](#backtest); today's rules were only counted, not tested for gains. Look closer instead: where does the area lie in the chart, was much traded, and is there news?

<details>
<summary>What are the exact rules?</summary>

The price areas are found like those of [R1/S1](#r1s1), from the last 250 days. An area counts when the price has turned there at least once, or when it is the highest (lowest) price of the period and at least 20 days old. Distances count from the nearer edge. A "range" is the average daily range of 14 days (ATR14), always as it was before the event, so that a very large day does not raise its own limit. Behind each name: on how many of 100 days it stands in the message (134 assets, 250 days each).

**Breakout** (4.3), **fall below support** (2.7)<br>
A close at least half a range beyond the area, as it was one to five days before<br>
In the 20 days before this move no close beyond the area<br>
The volume and Chart Activity play no part

**Turn at support** (4.0), **turn at resistance** (3.9)<br>
Before: within 20 days the price was at least four ranges away from the area<br>
Then a low (high) in the area or at most a quarter of a range away from it, and no close on its far side<br>
Within ten days a close at least 1.5 ranges away from it again

**Strong rise** (0.8), **sharp fall** (0.7)<br>
The close is at least four ranges higher (lower) than five days ago. The volume and Chart Activity play no part

**Which one is shown?** The newest event. On the same day: failed or lost breakout or support regained, completed pattern, breakout or fall below support, breakout held or fall confirmed, turn, gap, 52-week high or low, strong rise or sharp fall, higher low or lower high, record volume. Without an event: back at an old area, then the early stage with the highest percentage (on a tie the lower number), then a narrow price range. The phase is added to all of them

**Early stages** (No. 1 to 10, 15 and 16)<br>
Chart pattern: all rules of the shape are met; the way from the last low (high) to half a range beyond the neckline<br>
Breakout, fall below support: the way from two ranges before the area to half a range beyond it<br>
Turn: the way from the area to 1.5 ranges away from it<br>
Higher low, lower high: the way from the second low (high) to two ranges away from it<br>
Shown from 50% on 3 days in a row, until complete or below 40%. The other numbers have none: they are phases, they happen on one day, or too few early stages were completed (No. 11 and 12)

Cryptocurrencies are measured by closing prices only. That is a limit of the prices CaSa loads for them (CoinGecko), not of crypto itself: for the volume profile of the chart it already uses the daily highs and lows of Binance.

</details>

### More situations

Example: `Situation (beta): No. 19 Gap up`, in the folded part with its figures: `3.2% on 2.4x the usual volume`.

**The idea.** Books on charts describe more than six pictures. CaSa looks for these as well. Blue names point up, orange ones down. Grey names have no direction: it is still open.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/situation_more.png">
    <img src="figures/situation_more.png" width="480" alt="Twelve small price charts with simulated data: double bottom completed, gap up, failed breakout, support regained, new 52-week high, record volume, breakout held, breakout lost, higher low, lower high, back at the old resistance, narrow price range">
  </picture>
</p>

- **A chart pattern:** for example a double top or head and shoulders ([chart patterns](#chart-patterns)). `Potential` with a percentage means: the shape is there, but the price has not passed the neckline yet. Without it: it has, within the last five days. Stocks, ETFs and commodities only.
- **Failed breakout:** a [breakout](#situation) that did not last. Within ten days the price closed below the same area again. Whoever bought the breakout now mostly sits on a loss.
- **Support regained:** the opposite. After a fall below support the price is back above the same area. When that took longer than ten days, the line names the days.
- **Breakout lost:** the price stayed above the area for more than ten days and then closed below it after all, at most 40 days after the breakout.
- **Breakout held:** after the breakout the price moved away, came back to the old resistance and turned up there. The old resistance has now worked as a support.
- **Fall below support confirmed:** the opposite. The price came back up to the old support and turned down there.
- **Higher low:** after a large fall the price made a low, rose, fell again and turned *above* the first low. The sellers no longer pushed it as far down.
- **Lower high:** the opposite after a large rise. The second high is lower than the first: the buyers no longer pushed it as far up.
- **Gap up, gap down:** the whole day was traded clearly above (below) everything of the day before. Often there is news behind it. The line also names the volume. Not for crypto, which is traded day and night.
- **New 52-week high, new 52-week low:** the highest (lowest) closing price of 250 trading days, the first one for at least 20 days. Crypto is traded every day of the week, so 250 days are only about eight months: there the line says `new 250-day high`.
- **Record volume:** the most trading of the last 100 days. It says that something moved many people, not who wins.
- **Back at the old resistance, back at the old support:** the price broke through the area within the last 30 days and has come back to it. Now it shows whether the area holds from the other side.
- **Narrow price range:** the [Bollinger Bands](#bollinger-bands) are narrower than on any of the last 125 days. The price hardly moves.

**What happens to a breakout afterwards?** CaSa watches it for 40 days. An example with a resistance at €100 and a stock that moves about €2 a day:

- Day 1: a close at €101.50. The line says `No. 9 Breakout`.
- Day 6: €104. The price has clearly left the area.
- Day 12: back at €100.50. The line says `No. 27 Back at the old resistance`: it is open what comes next.
- Day 15: €102.50. The line says `No. 11 Breakout held`. With a close below the area instead it would say `No. 29 Breakout lost`.

**Is a higher low the bottom?** Nobody knows that on this day. The low is named only once the price has risen clearly from it, often about a week later. And the price can still fall below both lows. For a buyer after a large fall it is a reason to look closer, not a reason to buy.

**A quiet range means a big move is coming, does it not?** Many books say so: after calm days the price often swings more again. But nobody can read from it whether it goes up or down. That is why the name is grey.

**What CaSa does with it.** It names the situation in the message, in the evening table and in the request of the [AI Guide](commands.md#ai-guide). No situation starts an alert.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Reading a name as a forecast. On made-up prices, where a coin decides whether a day goes up or down, these situations come about as often as on real ones. Chart patterns, breakouts and the return to an old level had no [edge](#edge) in CaSa's tests; the other names were only counted, not tested for gains. Look closer instead: is there news, and where is the next area of [R1/S1](#r1s1)?

<details>
<summary>What are the exact rules?</summary>

"Range", areas and the order are explained in the rules of [Situation](#situation). Behind each name: on how many of 100 days it stands in the message.

**Pattern completed** (1.0)<br>
A close beyond the neckline by at least half a range within the last five days, the price still beyond it

**Failed breakout** (1.1), **breakout lost** (0.8), **support regained** (1.7)<br>
First a breakout (a fall below support) by the rules above, then a close on the old side of the whole area. The price is still there<br>
Failed: within ten days. Lost: on day 11 to 40. Support regained: within 40 days

**Breakout held** (1.2), **fall below support confirmed** (1.0)<br>
After the breakout (the fall) a close at least one range beyond the area<br>
Within 30 days of the breakout a close inside the area or at most half a range away from it, never one on its old side<br>
Then within ten days a close one range beyond it again. The range is always the one before the breakout

**Higher low** (1.4), **lower high** (1.5)<br>
The first low is the lowest close of 60 days, after a fall of at least six ranges<br>
The second low comes at most 60 days later and is at least half a range higher<br>
A low counts once the price has closed two ranges above it. The price is still above the second low. For the highs the other way round

**Gap up** (0.5), **gap down** (0.5)<br>
The gap between today's low and yesterday's high (or today's high and yesterday's low) is at least half a range. A fall by the dividend on its day does not count

**New 52-week high** (0.4), **new 52-week low** (0.1)<br>
Closing prices of 250 trading days, the last high (low) at least 20 days ago

**Record volume** (0.6)<br>
More volume than on each of the 99 days before. "Usual" is the middle value of these 100 days

**Back at the old resistance** (1.9), **at the old support** (2.0)<br>
A breakout (a fall below support) of the last 30 days; the price was at least one range beyond the area since then and never closed on its other side again; now it is inside the area or at most half a range away

**Narrow price range** (2.0)<br>
The distance between the Bollinger Bands (20 days) in % of their middle is the smallest of 125 days

</details>

<a name="score--6"></a>

### Activity > 6

The name of a signal in the settings and in the tables (written `Activity>6`). In a message its trigger line reads
"Unusual chart activity" or, from 10 on, "Very unusual chart activity". As an alarm it ends with "look at the Situation", as an info (the default for stocks) with nothing.

**What it means.** [Chart Activity](#chart-activity) is above 6 today and was not the day before. 7 is the first value
called "unusual". Nothing else is asked for: the message comes on days up and down, in an uptrend and in a downtrend. The
signal exists only in the daily analysis.

**Two steps.** The number calls you, you judge the day:

1. **The alert:** Chart Activity says *that* something unusual happens.
2. **Your look:** the line [Situation](#situation) says *what* it is, for example `No. 9 Breakout` or `No. 18 Sharp fall`. Then read the
   lines 3 to 7 and the chart.

**Example.** On Monday Chart Activity is 5. On Tuesday it is 8 with `sharp fall`: the message comes. On Wednesday it is
9 with `sharp fall`: no second message. On Thursday it is 4, on Friday 7 with `strong rise`: a new message.

**How often does it come?** About seven times a year per asset. The figures point down about as often as up (counted over ten years).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Reading the alert as a rise signal. The word "alert" and a high number feel like good news, but in
about half of the cases the figures point down. The signal has no direction, so CaSa never marks it as important and never calls it "worth a look".
Tests of the figures behind it found no proven [edge](#edge).

More: [Understanding alerts and charts](alerts.md).

### Oversold

The name of a signal ("Oversold, turning up"). Its trigger line reads "Strong sell-off, the 12-day average turns
up".

**What it means.** *In general:* "oversold" usually means an RSI below 30 ([RSI14](#rsi14)). *In CaSa:* the
signal does not use this limit. It comes when [Chart Activity](#chart-activity) was above 6 on one of the last 10
days, with figures that point down, and the 12-day average ([EMA 12 and 26](#ema-12-and-26)) turns up today. It exists
only in the daily analysis and has no filter for the 200-day average.

**How to read it.** After a strong sell-off the short average has stopped falling. The message comes on the day
of the turn, not on the day of the lowest price.

**Can the alert arrive with RSI at 45?** Yes. Suppose Chart Activity was 8/15 four sessions ago, in a sharp fall. The 12-day EMA fell yesterday and rises today. That meets the two conditions even if RSI never reached 30. Conversely, RSI at 25 alone cannot trigger this alert.

**When it can mislead.** A turn of the 12-day average is no proof that the fall is over. In the
[backtest](#backtest) the signal had no proven [edge](#edge). By default it is switched off for cryptocurrencies.

The word "oversold" also appears in the text of line 3 (RSI14): there it means the usual limit, an RSI of 30
or lower.

### Company

Example: `Company: strong quality, high valuation`. Stocks only, in the daily analysis.

**What it means.** *In general:* investors tell the quality of a business (does it earn well, is it financially
safe, does it grow?) from its valuation (how much does the market pay for it?). *In CaSa:* two words for the four
lines [Profit, Safety, Growth and Price](#profit-safety-price-growth) of the table of figures, so you do not have
to read four bars. It is not added to Chart Activity or Investment Risk.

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
insurer or asset manager shows `not rated (financial)`, because three of the four figures do not fit it. An exchange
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

### Investment Risk

Example: `Investment Risk: 6/7 (high)`.

**What it means.** *In general:* investment products sold in the EU carry a risk class from 1 to 7. *In CaSa:*
how much the price of the asset moved over the last five years, sorted into seven classes with the limits of that
EU indicator. It is CaSa's own estimate from past prices, not the official risk class of a product.

**Why it is useful.** It tells you how large the swings of this asset usually are, before you decide how much of
it you want to hold. Two assets with the same Chart Activity can swing very differently.

**How to read it.** 1 is the lowest class, 7 the highest. The words are: 1 lowest, 2 low, 3 medium-low, 4 medium,
5 medium-high, 6 high, 7 highest. The folded part of a message adds how many times as much the
price fluctuates as the world stock market and the largest fall of the five years.

**Example.** `Investment Risk: 5/7 (medium-high)`: measured over five years, the yearly volatility of
the price (how far it swings) is between 20 % and 30 %.

**What could that mean in euros?** If a €2,000 position falls 15%, its value drops by €300. This is a hypothetical loss. The risk class tells you neither the probability of that fall nor the largest loss you could face.

**When it can mislead.**

- It looks back. A future loss can be larger than anything in the last five years.
- It has nothing to do with Chart Activity. The two lines stand below each other and are not
  added up: one looks at today's chart, the other at the swings of five years.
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
limit. The two figures in the folded part:

```math
\text{Times as volatile as the world market} = \frac{\text{Volatility of the asset}}{\text{Volatility of the world market}}
```

```math
\text{Fall on a day} = \left[ \frac{\text{Close of the day}}{\text{Highest close up to that day}} - 1 \right] \times 100
```

The world market is the FTSE All-World (the ETF VWCE.DE). The largest fall is the lowest of these daily values.
The classes are computed once a night.

</details>

**Read more:** [Volatility](https://en.wikipedia.org/wiki/Volatility_%28finance%29) and [Drawdown](https://en.wikipedia.org/wiki/Drawdown_%28economics%29) (Wikipedia). The largest fall in CaSa is the maximum drawdown there. The seven classes are not in these articles.

## How CaSa compares

### Compared with its own history

**Is this value unusual for this asset?** On lines 3–7, CaSa counts usable readings at or below today's value, including today, in a window of up to 100. In a full window, `>77%` normally means 77 readings were at or below today's. Equal values count too. The symbol is shorthand for a rounded rank. Words such as "higher than on 77 % of the last 100 days" or "percentile" mean the same rank. In the daily analysis the window is 100 trading days ([100d](#100d-and-100h)), in the hourly analysis of cryptocurrencies 100 hours (100h).

**Try five readings.** For 10, 12, 12, 15 and today's 12, four of five are at or below 12. The rank is 80%, although only one value is strictly lower. If all indicator values are identical, CaSa assigns a neutral 50% and zero points.

**Why it is useful.** Assets differ. A trading volume that is normal for one stock is huge for another, and an
RSI of 60 can be high for one asset and ordinary for another. Measured against its own history, a value shows
whether today is unusual *for this asset*.

**How to read it.**

A rank near 99% is near the top of the comparison. The displayed rank is capped at 99% on lines 3–7. A rank near 50% is in the middle. Near 1% is at the bottom. Whether a high or a low rank is the good one depends on the figure: [the bars](#the-bars) show it.

Not every line compares with the same thing:

| Line | Compared with |
|---|---|
| R1/S1 | no history: the share of the room up within the range from S1 to R1 |
| RSI14, SMA7, VMA7, ROC5, VROC5 | the asset's own last 100 values, today's included |
| Profit, Growth, Price | the large companies of the same sector, not the past |
| vsSMA200, vsIndex, Safety | fixed limits, the result is a word such as `up` |

**Example.** `RSI14 45.4 <83%` means: lower than on 83 of the last 100 days. The sign shows the direction: `>` higher than, `<` lower than. Such a low place can occur well above the usual oversold threshold of 30.

**When it can mislead.**

- 100 values are a short memory. After calm months a small move looks extreme; after a crash the crash is the
  yardstick.
- It says nothing about other assets, and nothing about whether the value is high or low in general.
- In a long rise, a figure that follows the price level (SMA7) stands near the top most of the time.
- A general "good" or "bad" is not possible from a position alone.

<details>
<summary>How is the position calculated?</summary>

For the lines 3 to 7 (RSI14, SMA7, VMA7, ROC5, VROC5) the calculation is the one of [the bars](#the-bars): the
share of the last 100 values at or below today's value, shown as at most 99. [Chart Activity](#chart-activity) looks
at the same 100 values, but only the outer 10 % give points.

The text of vsSMA200 ("unusually close to it for the last 100 days") counts the share of the 100 values before
today that are lower than today's value: it appears for the highest and the lowest 10 %.
For the company lines see the rank in [Profit, Safety, Price, Growth](#profit-safety-price-growth).

CaSa loads 300 daily and 450 hourly values; the last 100 are evaluated.

</details>

### The bars

Example: `🟩🟩🟩🟩⬜ >88%`.

**The idea.** A bar is a rating in five steps. The fuller the bar, the better, on every line. The colour always fits the length:

- `🟩🟩🟩🟩🟩` clearly positive
- `🟩🟩🟩🟩⬜` positive
- `🟨🟨🟨⬜⬜` neutral
- `🟥🟥⬜⬜⬜` negative
- `🟥⬜⬜⬜⬜` clearly negative

**Why can a low value have a full bar?** Because the bar rates the value, it does not draw it. For some figures the low side is the good one. An RSI of 45.4 that is lower than on 83 of the last 100 days is rated positive, so its bar is long and green: `RSI14 45.4 🟩🟩🟩🟩⬜ <83%`.

**What does the text behind the bar say?** The same as the bar, in a number or a word:

- `>88%`: higher than on 88% of the last 100 days. In the company lines: better than 88% of the companies.
- `<83%`: lower than on 83% of the last 100 days. You see it where low is good: always at the RSI, and at the volume when the price line above it is red.
- `50%↑`: the room up in the line [R1/S1](#r1s1).
- A word: `up`, `mixed`, `down` for the trend, `above`, `equal`, `below` for the index, `safe`, `grey`, `risk` for Safety. These lines know only three lengths: full, half and one square.

**What makes a line green or red?**

**VsSMA200**<br>
Green: trend up<br>
Red: trend down

**R1/S1**<br>
Green: from 2.0:1<br>
Red: below 0.9:1

**RSI14**<br>
Green: among the lowest 30 % of its last 100 values, because the price fell a lot lately<br>
Red: among the highest 30 %

**SMA7, ROC5**<br>
Green: among the highest 30 %<br>
Red: among the lowest 30 %

**VMA7, VROC5**<br>
Green: a high volume rank while the price figure is green, or a low volume rank while it is red<br>
Red: a high volume rank while the price figure is red, or a low volume rank while it is green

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

**Read volume with its partner.** VMA7 belongs to SMA7, VROC5 to ROC5. High volume strengthens the price line above it, low volume makes it less convincing. If the price bar is yellow, the volume bar is yellow too.

**Two examples.**

- ROC5 green, VROC5 red: the price rose more than on most of the last 100 days, but the trading volume fell. The red bar says that the rise is less convincing, not that the price falls.
- SMA7 red, `VMA7 305.8M 🟥🟥⬜⬜⬜ <14%`: the price is low, and that on heavy trading. The volume was lower than now on 86 of 100 days. It counts against the asset, so the bar is short and red.

**Colours are no points.** A bar gets its colour among the highest or lowest 30 % of the 100 days, [Chart Activity](#chart-activity) counts only the outer 10 %. A coloured bar often gives 0 points.

**When it can mislead.** Green is not "buy" and red is not "sell": the colours describe single figures, and no
figure of CaSa had a proven [edge](#edge). A line without a rating has no bar but a dash, for example `no data –`,
`n/a –` or `no R1 –`. The company lines compare with other companies, not with the past.

More: [Understanding alerts and charts](alerts.md).

<details>
<summary>How is a bar calculated?</summary>

For the lines 3 to 7, from the last 100 values (today's included):

```math
\text{Position} = \left[ \frac{\text{Values at or below today's value}}{\text{All values}} \right] \times 100
```

shown as at most 99. When the low side is the good one, the text shows 100 minus this position, with `<`.

The colour comes first, from the limits above. Then the percentage behind the bar sets the length:

- Green: from 90 % on five squares, below four.
- Yellow: always three squares.
- Red: up to 10 % one square, above two.

</details>

### Ratings

**In short:** the three small numbers below the price in the screening tables. They count the bars of the last daily analysis: green, yellow, red.

**An example to count yourself.** The table of an invented stock has eight bars: vsSMA200, SMA7 and ROC5 are green, RSI14 is yellow, R1/S1, VMA7, VROC5
and vsIndex are red. Its four company lines show a dash. The table then says `3 · 1 · 4`; the four lines with a dash do not count.

**How not to read it.** The numbers are no score and no advice. Some lines measure nearly the same thing, and stocks have more lines than ETFs or cryptocurrencies.
No backtest has tested the three numbers. They only say where a look at `/analyse` is worth it
([the table of the evening](alerts.md#daily-watchlist-screening)).

## The table of figures

Each line of the table has a number. In the folded part **What do these indicators mean?** lines that belong together share
one short text, and its headline names their numbers: `Momentum (6–7)`. The usual order for a stock: 1 vsSMA200, 2 R1/S1, 3 RSI14, 4 SMA7,
5 VMA7, 6 ROC5, 7 VROC5, 8 vsIndex, 9 Profit, 10 Safety, 11 Growth, 12 Price. When a line is missing, the numbers
move up. Only the lines 3 to 7 count for Chart Activity.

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
an uptrend is something else than the same fall in a downtrend. CaSa also uses it as a filter: the signal
Positive-5 only comes while the price is above its 200-day average.

**How to read it.**

| Value | Sentence in the message and colour |
|---|---|
| more than 1 % above a rising average | the trend is up<br>**Colour:** green |
| more than 1 % below a falling average | the trend is down<br>**Colour:** red |
| within 1 % of the average | trading right at its average, the trend is unclear<br>**Colour:** yellow |
| above a falling or below a rising average | the trend is not clearly up (or down)<br>**Colour:** yellow |

The word behind the bar says the same: `up`, `mixed` or `down`.

**Example.** `01 vsSMA200 +8.7% 🟩🟩🟩🟩🟩 up`: the price is 8.7 % above its rising 200-day average, the trend is up. When
the distance is unusual for the asset, the folded part says so: "It is unusually close to it for the last 100 days."

**When it can mislead.**

- An average of 200 days reacts slowly. After a turn of the price it still points the old way for weeks.
- "Trend up" is no reason to buy. A price far above its average is good for the trend and less attractive for an
  anti-cyclical entry; a fall is interesting for such a buyer only after a bottom and a confirmed recovery.
- With fewer than 200 values the line shows `no data`. The filter of the signals does not block then.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_example.png">
  <img src="figures/knobit_example.gif" align="left" width="64" alt="">
</picture>

**Why does the average lag?** When a €90 close leaves the 200-day window and a €110 close enters, the average rises by just €0.10. Compare today's close with the one that dropped out to understand the slope. A daily gain can coincide with a falling average.

<details>
<summary>How is vsSMA200 calculated?</summary>

```math
\text{SMA200} = \frac{\text{Sum of the last 200 closes}}{200}
```

```math
\text{vsSMA200} = \left[ \frac{\text{Close today}}{\text{SMA200}} - 1 \right] \times 100
```

The average counts as rising when it is higher than 20 days before.

"It is unusually close to it for the last 100 days": CaSa counts on how many of the 100 days before today the price divided by its SMA200 was lower
than today. It says so only among the outer 10 %.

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
| 2.0:1 or more | The next resistance is at least twice as far away as the next support.<br>**Colour:** green |
| above 1.1:1 | The next resistance is further away than the next support.<br>**Colour:** yellow |
| 0.9:1 to 1.1:1 | The next resistance and the next support are about equally far away.<br>**Colour:** yellow |
| below 0.9:1 | The next resistance is closer than the next support.<br>**Colour:** red |

The number behind the bar is no comparison with the past. It is the room up as a share of the whole range from S1 (0 %) to
R1 (100 %) and ends with `↑`.

**Example.** R1 is 6.9 % above the price and S1 5.4 % below it: the ratio is `1.3:1`, the line ends with `56%↑`, and the bar
is yellow.

**When it can mislead.** It is information only: in the backtest a "good" ratio did not lead to better results.
A price near its resistance is usually a strong one, and a resistance can break. At the highest price of the loaded period there is no
resistance above: the line then shows `no R1` (at the lowest: `no S1`) and has no ratio.

**What happens at a breakout?** Suppose the price is €100, resistance is €106 and support is €97. The ratio is €6 ÷ €3 = **2:1**. It measures distance. It cannot tell you which level will be reached first.

A close at €107 breaks above the old zone. If the price later returns to €106 and holds, traders call that a successful retest. A close back below the zone would weaken that interpretation. These are ways to read a chart, not additional CaSa alerts.

<details>
<summary>How is R1/S1 calculated?</summary>

R1 and S1 are the middle of their price areas:

```math
\text{Room up} = \left[ \frac{\text{R1}}{\text{Price}} - 1 \right] \times 100
```

```math
\text{Room down} = \left[ 1 - \frac{\text{S1}}{\text{Price}} \right] \times 100
```

```math
\text{R1/S1} = \frac{\text{Room up}}{\text{Room down}} : 1
```

The price areas come from the turning points of the last 250 days (hourly analysis: 450 hours): a day whose high
is the highest, or whose low is the lowest, of the five days before and the five days after it. Stocks use the
daily high and low, cryptocurrencies the closing prices. Turning points close to each other are merged into one
area. R1 is the nearest area above the price, S1 the nearest below.

The number behind the bar: room up divided by the sum of room up and room down, times 100.

</details>

**Read more:** [Support and resistance](https://en.wikipedia.org/wiki/Support_and_resistance) (Wikipedia). It says that prices tend to turn at such levels. That is a common view of chart readers, not a proof.

### RSI14

Line 3. RSI is the Relative Strength Index, here over 14 days: a number from 0 to 100. J. Welles Wilder published it in 1978.

**Why can the price make a new low while RSI rises?** The price tells you where the asset trades. The Relative Strength Index compares the size of its recent gains with the size of its losses. A rebound between two lows can change that balance even if the second low is lower.

**Read the scale.** Wilder's RSI14 smooths changes in closing prices over 14 periods. Earlier changes gradually lose weight. A few large gains can outweigh many small losses.

- **50:** smoothed gains and losses are equal.
- **Above 50:** gains outweigh losses. At 75, gains are three times as large.
- **Below 50:** losses outweigh gains. At 25, losses are three times as large.

**What do 30 and 70 mean?** CaSa uses *oversold* at 30 or below and *overbought* at 70 or above in the explanation. Both limits are customs of chart reading, not laws. In a strong trend, RSI can stay near an extreme for weeks: read 30 and 70 as "look closer", not as "buy" or "sell". In a range, compare the reading with what the price does near [support or resistance](#r1s1).

**Read two lows together.** Suppose a share falls to €100 with RSI near 22, rebounds, then slips to €98 with RSI near 29. Price made a lower low while RSI made a higher low. This is a **bullish divergence**. A higher price peak with a lower RSI peak is a **bearish divergence**.

A divergence is a reason to check the price again. Has it recovered above the high between the two lows? A weaker decline can still continue. Smaller losses alone do not make RSI rise on a falling day. CaSa does not search for divergences and has not tested them.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/rsi.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/rsi.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/rsi.gif">
    <img src="figures/rsi.gif" width="480" alt="A simulated lower price low coincides with a higher RSI after a rebound.">
  </picture>
</p>

**Why is 45.4 green?** In `03 RSI14 45.4 🟩🟩🟩🟩⬜ <83%`, the RSI is above 30. Yet it was higher on 83 of the last 100 days. So the RSI is among the lowest 30 % of this asset's last 100 days, and CaSa rates that as positive. The message explains the colour: "The bar is green because the RSI is lower than on most of the last 100 days."

- Lower than on 70% of the days or more → green.
- Between 30% and 70% → yellow.
- Lower than on only 30% or fewer → red.

**Does it count for Chart Activity?** Not at `<83%`. Only the outer 10% give points, and an unusually high RSI gives as many as an unusually low one: [Chart Activity](#chart-activity) asks how unusual the day is, not whether it is good.

Even RSI 65 can be green if most recent readings were higher. A low rank describes the asset's own history. [vsIndex](#vsindex) answers a different question by comparing the asset with a market index.

**Three different events.** RSI reaching 30, the bar turning green and the [Oversold alert](#oversold) can happen on different days. The alert requires a recent day with Chart Activity above 6 whose figures point down, and an upward turn in the 12-period EMA. Divergence is a visual example here, not part of that rule.

<details>
<summary>How is RSI14 calculated?</summary>

As J. Welles Wilder defined it (values can differ across data feeds and starting dates). The gain of a day is
its rise and 0 on a falling day, the loss is its fall and 0 on a rising day.

```math
\text{RSI14} = 100 - \left[ \frac{100}{1 + \frac{\text{Average gain}}{\text{Average loss}}} \right]
```

Both averages are running averages over 14 days. The first one is the plain mean of 14 days; after that, for the
gains and in the same way for the losses:

```math
\text{Average gain} = \frac{13 \times \text{Average gain of the day before} + \text{Gain today}}{14}
```

When both smoothed averages are zero, CaSa sets RSI to 50. With gains alone it is 100, with losses alone it is 0.

The points for Chart Activity: today's place among the last 100 RSI values, from the top or from the bottom, see
[Chart Activity: How is it calculated?](#internal-score)

</details>

**Read more:** [Relative strength index](https://en.wikipedia.org/wiki/Relative_strength_index) (Wikipedia). The same calculation. The article speaks of signals to buy and sell; in CaSa the figure alone is none.

### SMA7 and VMA7

Lines 4 and 5. SMA7 is the 7-day average of the price ("simple moving average"), VMA7 the 7-day average of the
trading volume (how much was traded).

**How can the price rebound while the average falls?** Suppose the seven closes are €110, €106, €102, €98, €94, €90 and €93. The latest close rose €3. The average is €99.

Tomorrow the share closes at €100. That replaces €110 in the window, so the new average is €97.57. The price has risen twice, but the average has fallen. Compare the incoming close with the one leaving the window.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/level.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/level.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/level.gif">
    <img src="figures/level.gif" width="480" alt="The close rises from €93 to €100 while SMA7 falls from €99 to €97.57.">
  </picture>
</p>

**What does volume add?** VMA7 measures the average quantity traded. A high reading means many units changed hands. Every trade has a buyer and a seller. The quantity alone cannot tell you who initiated the trades or how many people took part.

**What gives points?** CaSa ranks each average separately against its own history. It looks at the **level** of the averages. Their slopes play no part here. For [Chart Activity](#chart-activity) each figure counts on its own:

- SMA7 at rank 97 and VMA7 at 92 → 2 and 1 point.
- SMA7 at rank 4 and VMA7 at 92 → 2 and 1 point as well: unusually low counts like unusually high.
- SMA7 at rank 85 → **0 points**, although its bar is green.
- VMA7 at rank 5 → **0 points**: little trading is no activity.

**What to check next.** During a long decline the level can remain low after a rebound. Compare [ROC5](#roc5-and-vroc5) for the recent direction. In a long rally a high level alone says little about whether the business is expensive. See [Price](#price-evebitda) for valuation.

If too many of the last 20 volume readings are missing, the volume rows show `no data`. Missing volume gives 0 points, the price figures count as usual.

<details>
<summary>How are SMA7 and VMA7 calculated?</summary>

```math
\text{SMA7} = \frac{\text{Sum of the last 7 closes}}{7}
```

```math
\text{VMA7} = \frac{\text{Sum of the last 7 daily volumes}}{7}
```

How a rank becomes points for Chart Activity: [How is it calculated?](#internal-score)

</details>

**Read more:** [Moving average](https://en.wikipedia.org/wiki/Moving_average) and [Volume](https://en.wikipedia.org/wiki/Volume_%28finance%29) (Wikipedia). The first article is mathematical.

### ROC5 and VROC5

Lines 6 and 7. ROC stands for "rate of change": ROC5 is the change of the price over five days, VROC5 the change of the trading volume over five days. The messages also call ROC5 "momentum".

**Is the price gaining ground? Is trading picking up?** A conventional rate of change compares two endpoints. CaSa fits a straight line through the last five observations. ROC5 measures the percentage change along the price line. VROC5 measures the volume line's change relative to average volume.

**Why can the line disagree with the price?** Take five closes of €100, €110, €106, €99 and €102. The first and last closes show a 2% gain. The fitted line slopes down from €104.80 to €102, about −2.67%. The high second close and weak fourth close influence the slope. A message therefore names both: "The 5-day trend line of the price rises much more than usual (+10.3%); the price itself is 9.1% higher than five days ago." That change is measured from the close five days before, one day more than the line covers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/roc.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/roc.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/roc.gif">
    <img src="figures/roc.gif" width="480" alt="Five closes rise from €100 to €102 but the fitted line drops 2.67%.">
  </picture>
</p>

**Read the sign before the rank.** A positive ROC5 means the fitted price line rises. A negative one means it falls. A single reading does not tell you whether the move is accelerating. Compare it with earlier readings.

Imagine a long decline. ROC5 is −1%, yet its rank is 85 because most readings were worse. The line still slopes down, although the bar is green. The message then says "falls (−1.0%), which is little compared with the last 100 days", and the [situation](#situation) is never called a rise. Similarly, a volume trend of +5% can rank low after a series of much larger increases.

**Read a message.** Suppose ROC5 is +10.3% at rank 97, and VROC5 is −35% at rank 15. The price rose more than on almost every one of the last 100 days, while trading dried up.

- For [Chart Activity](#chart-activity) ROC5 gives 2 points and VROC5 none. Low volume takes nothing away there: the move is unusual either way.
- The [situation](#situation) does not look at VROC5 either: a breakout is a breakout, whether much was traded or little.

**What triggers a separate alert?** Positive-5 and Negative-5 use the signed move itself. With the default `seven_day_price_change` setting, look for a crossing above +10% or below −10%. Positive-5 also uses the [200-day filter](#vssma200). The configuration name is historical.

**Where it can mislead.** A single news day can change the slope for several sessions. A rising price on falling volume does not prove a false breakout. Compare the subsequent closes with the level the price crossed. Neither five-day alert showed a proven [edge](#edge) in CaSa's tests.

<details>
<summary>How are ROC5 and VROC5 calculated?</summary>

A straight line is fitted through the last five values (least squares: the line with
the smallest sum of squared vertical errors). The line starts at the first of the five days and ends today:

```math
\text{Rise of the line} = \text{Line today} - \text{Line at its start}
```

The price is measured against the start of the line, the volume against the mean (one day with a very high
volume would pull the start of the line to zero):

```math
\text{ROC5} = \left[ \frac{\text{Rise of the line}}{\text{Line at its start}} \right] \times 100
```

```math
\text{VROC5} = \left[ \frac{\text{Rise of the line}}{\text{Mean of the five volumes}} \right] \times 100
```

A rare special case: when the line of the price starts at or below zero (a price that rose to several times its
level within the five days), ROC5 is measured against the mean as well.

How a rank becomes points for Chart Activity: [How is it calculated?](#internal-score)

</details>

**Read more:** [Momentum and rate of change](https://en.wikipedia.org/wiki/Momentum_%28technical_analysis%29) (Wikipedia). It compares two closes, CaSa uses a line through five: the figures differ. The article speaks of signals to buy and sell; in CaSa the figure alone is none.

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

The word behind the bar says the same: `above`, `equal` or `below`.

**Example.** "Over five days Microsoft did about as well as the S&P 500 (+2.1% against +1.2%)": vsIndex is `+0.9pp`, the
bar is yellow.

**When it can mislead.**

- It is information only and counts for no score.
- "Better than the index" can still be a loss.
- Five days are short, and the index of a country is not always the right yardstick for a company that sells
  worldwide.
- Yahoo sends some indices a day late (the Nikkei in the European evening). The comparison then covers the last
  day that has both values, and the message names it.
- A second sentence in the message ("On the last trading day …") is about one day; vsIndex is about five.

**Can I outperform and still lose money?** If the share loses 2% and its index loses 5%, the difference is +3 percentage points. Your €1,000 holding is still worth only €980 before costs. The bar is full and green all the same: it rates the difference to the index, not your result.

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

</details>

### Profit, Safety, Price, Growth

**Start with the business.** Imagine two companies that each earn €10 million in gross profit. One uses €50 million in assets, the other €100 million. Their ratios are 20% and 10%. The first generates more gross profit per euro of assets. You still need to ask how much it owes, how fast it is growing and what investors pay for it.

Lines 9 to 12, in the order of the message: Profit, Safety, Growth (the three quality lines), then Price (the
valuation). Stocks only, in the daily analysis, from the yearly accounts at Yahoo. The line
[Company](#company) in the head sums them up in two words.

**What it means.** *In general:* four common questions about a company: does it earn well, can it pay its debts,
does it grow, and how expensive is it? *In CaSa:* one figure for each question. The value is the figure itself;
the bar rates the stock among the large companies of the same sector in CaSa's comparison list (about 30 per
sector, 330 in all), not against its own past.

**Profit**<br>
Gross profit divided by everything the company owns (total assets)

**Safety**<br>
The Altman Z''-score, a model's estimate of the insolvency risk, no guarantee: "safe" above 2.6, "risk" below 1.1

**Growth**<br>
Revenue growth of the last year

**Price**<br>
The valuation EV/EBITDA: company value divided by the earnings before interest, tax, depreciation and amortisation of the last 12 months; "loss" when these earnings are zero or negative. The sentence also compares the stock with its own past year-ends: that value comes from the last yearly accounts and can differ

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
`>12%` = cheaper than 12 % of them: the fuller the bar, the cheaper<br>
Green: top third (cheap)<br>
Red: bottom third (expensive)

Special values: `n/a` for banks, insurers and asset managers in Profit, Safety and Price (these figures do not
fit them); `exchange` for exchanges with a clearing house in Profit and Safety (the margins of their members are
on their balance sheet); `loss` in Price when the EBITDA is zero or negative; `no data` when Yahoo has no figure. Card,
payment and data companies get all four lines.

**Example.** `09 Profit 74%` with a full green bar: gross profit is 74 % of total assets, more than at most large Technology
companies. The folded part says: "earns more on what it owns than most". And `12 Price 28x 🟥🟥⬜⬜⬜ >12%`: at 28 times its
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
become unable to pay its debts. It uses book values. Its usefulness varies by industry. *In CaSa:* the line Safety
shows the score and its zone:

| Z''-score | Zone | Sentence in the message |
|---|---|---|
| above 2.6 | safe | The figures suggest a low risk of bankruptcy. |
| above 1.1 up to 2.6 | grey | The figures suggest a moderate risk of bankruptcy. |
| 1.1 or lower | risk | The figures suggest a high risk of bankruptcy. |

Example: `10 Safety 13.2` with `safe`. The folded part says: "The figures suggest a low risk of bankruptcy." A good sign, no
guarantee.

Where it misleads: it is the estimate of a model, no forecast. Losses weigh heavily in this model, also for a
company with much cash: a high insolvency risk next to an operating loss gets this note in the message. The zone
decides the colour, the length of the bar and the word. In the line [Company](#company) the zone "risk" adds `(weak balance sheet)`.

**Read more:** [Altman Z-score](https://en.wikipedia.org/wiki/Altman_Z-score) (Wikipedia). It has several formulas. CaSa uses the one for non-manufacturers; the article also names the criticism of the model.

#### Price (EV/EBITDA)

*In general:* EV/EBITDA is a common valuation figure. EV (enterprise value) is the company value: the market
value of all shares plus debt minus cash. EBITDA is the earnings before interest, tax, depreciation and
amortisation. `28x` means: the company costs 28 times its EBITDA of one year. A lower figure is a cheaper
valuation. *In CaSa:* the line Price shows this figure on the last 12 months and today's price, and ranks it
within the sector.

Example: `12 Price 15x` with a green bar. The folded part says: "Compared with its earnings (EBITDA), the stock is cheaper than
most large Technology companies and than in its own past." Its own past are the last year-ends: for example 18x now against
a median of 24x, both from the yearly accounts.

Where it misleads:

- It compares different businesses: one with many factories and machines has a lower EV/EBITDA at the same
  value, so a low figure alone does not prove a stock cheap.
- With an EBITDA of zero or below (`loss`) the figure says nothing: CaSa cannot tell from it whether the stock is cheap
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
```

```math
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

**Read more:** [EV/EBITDA](https://en.wikipedia.org/wiki/EV/EBITDA) (Wikipedia).

## In the chart

These terms have no line in the table of figures. You see them in the chart below a message. How to read a
whole chart: [the animation, step by step](alerts.md#the-chart-step-by-step).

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
the chart mark the crossovers. A small T marks the highest value of the 12-day average (red), a T upside down the lowest (green), both within
the 100 days shown; they are hidden when a chart pattern is drawn.

**Example.** `Trigger: 12 > 26-day average (100d)`: today the fast average closed above the slow one, the day
before it was below.

<a name="ema-misleading"></a>

**When it can mislead.** An average follows the price with a delay, so a crossover comes after a part of the
move. In the [backtest](#backtest) neither crossover had a proven [edge](#edge); after
Cross-EMA Buy the price did slightly worse than on an average day. A general "good" or "bad" is not possible.

**A turn is different from a crossover.** If the fast average rises from €96 to €97 while the slow average stays near €100, the fast line has turned up but remains below the slow one. In a sideways market the lines can cross repeatedly as the price moves back and forth. This is called a *whipsaw*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/ema.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/ema.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/ema.gif">
    <img src="figures/ema.gif" width="480" alt="EMA12 turns upward before crossing EMA26.">
  </picture>
</p>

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

**Read more:** [Exponential moving average](https://en.wikipedia.org/wiki/Moving_average#Exponential_moving_average) (Wikipedia). Mathematical, for readers who want the background of the formula.

### Bollinger Bands

Two thin grey lines in the chart with a shaded area between them.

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

**Why do the bands narrow?** At a €100 average and a standard deviation of €2, the bands sit at €96 and €104. If the spread of closes shrinks to €0.50 while the average stays unchanged, the bands move to €99 and €101.

**Which way will the price break?** Narrow bands tell you the closes have clustered together. They give no direction for the next move. In a strong trend the price can follow one band for several days. Check the slope of the middle line and whether later closes stay near the edge.

**When it can mislead.** A price at the upper band is not "too high" and one at the lower band is not "cheap": the bands only describe the last 20 days.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/bands.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/bands.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/bands.gif">
    <img src="figures/bands.gif" width="480" alt="Bands contract as prices cluster and widen as prices spread out again.">
  </picture>
</p>

<details>
<summary>How are the Bollinger Bands calculated?</summary>

```math
\text{Middle} = \frac{\text{Sum of the last 20 closes}}{20}
```

```math
\text{Upper band} = \text{Middle} + 2 \times \text{Standard deviation of the last 20 closes}
```

```math
\text{Lower band} = \text{Middle} - 2 \times \text{Standard deviation of the last 20 closes}
```

The standard deviation says how far the 20 closes scatter around their mean.

</details>

**Read more:** [Bollinger Bands](https://en.wikipedia.org/wiki/Bollinger_Bands) (Wikipedia). It also describes how traders buy and sell with the bands. CaSa only draws them.

### Volume profile

The grey bars on the right of the chart.

**The idea.** The usual volume bars answer the question "how much was traded on each day?". A volume profile
turns the question round: "how much was traded at each price?". Its bars lie sideways, each at the height of its
price. A long bar marks a price at which much changed hands, a short one a range with less estimated trading.

**What CaSa does with it.** The profile covers the same history as R1 and S1 (the last 250 trading days in a
daily chart, 450 hours in an hourly chart) and is shown for the prices of the chart. You see where the volume
formed and how the price passed the zones R1 and S1.

**How to read it.** The longest row is the price with the most volume. The more strongly coloured part is the value area: the
rows around it that hold 70 % of the volume.

**Example.** A long row near €100 means the profile allocates a large share of past trading to that price area. It cannot show how many investors still hold those shares or how many orders are waiting there today.

**When it can mislead.** It is only to look at: alarms, Chart Activity and the AI do not use it. It looks back over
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

Pink lines in the chart (purple in a dark chart), with the name of the pattern, and the line `Chart pattern: …` in the block Situation of the folded part.

**What it means.** *In general:* chart patterns are shapes in a price line that chart readers take as a sign of
a turn, for example two peaks at the same height (a double top). *In CaSa:* six patterns are searched: double top
and double bottom, triple top and triple bottom, head and shoulders and inverse head and shoulders. The
**neckline** is the line the price must break to complete the pattern. Only clear patterns are shown. CaSa
searches the daily charts of stocks, ETFs and commodities; cryptocurrencies and hourly charts are not searched.

**Why it is useful.** A pattern names a price that matters: the neckline, and the closing price that ends the
pattern.

**Example.** A share rebounds from €90 to €100, falls back near €90, then rallies. The two lows suggest a possible double bottom. The peak between them gives you the neckline near €100. A close above that level is a different event from simply touching €90 twice.

**How to read it.**

| In the message | Meaning |
|---|---|
| "Potential double bottom, not confirmed yet." | all rules of the shape are met and the price is near the neckline, but has not broken it |
| "Double bottom … the price broke up." | a clear close beyond the neckline |
| no such line | nothing clear was found, or the chart is not searched |

When nothing newer has happened, the line [Situation](#more-situations) at the top names the pattern too: `No. 1 Potential double bottom (80%)`. It needs three days in a row for that, so the line in the folded part can come first.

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

**Read more:** [Chart pattern](https://en.wikipedia.org/wiki/Chart_pattern) (Wikipedia). It names many more patterns than CaSa searches, and the criticism of them.

### Phases (beta)

A flat band above the daily chart. Beta: it only appears with `phases = yes` in `[beta]` of `config.ini`. The newest phase always stands in the block [Situation](#situation) of the folded part, with or without the band.

**What it means.** *In general:* a price history can be cut into stretches in which the price rose, fell or
moved sideways. *In CaSa:* the band marks these stretches of the shown days as **↗ Rising**, **→ Sideways** or
**↘ Falling**, side by side and each as wide as its days. A rise or fall of 22 days or more also shows its
change. The yearly chart shows the phases of its last 100 days.

**The price still stands far below its high. Why does the band no longer say "Falling"?** Because the fall has stopped. An example: a stock falls from €100 to €70 and then moves between €69 and €74 for four weeks. The fall is over, and the four weeks are a sideways phase of their own, at a lower level.

**The price has just left its range. Why does the band still say "Sideways"?** Because a short way out and back is no phase. An example: a stock swings between €95 and €105 for two months, climbs to €112 in two weeks and is back at €100 two weeks later. The band says "Sideways" all the time. Had it stayed at €112, the quick climb would be a phase, however few days it took. A single candle never is one.

**And when a rise pauses and then goes on?** A few calm days belong to the rise. A calm of several weeks between two rises is a sideways phase.

**Why it is useful.** You see how the last months were made up without measuring the chart yourself.

**When it can mislead.** It is display only, not a signal: it describes what happened and forecasts nothing. A
stretch is only named after the fact. Hourly charts have no band.

**Why did the last stretch change afterwards?** The newest days are the hardest to judge: nobody knows yet whether a small rise goes on. A new close can turn the newest phase over, and now and then a new trend is named some days late. In CaSa's test the older days of the band hardly changed: on average about 3 of 100 from one day to the next. Never assume that the band you see on an old chart was already visible on that day.

**How should you read the band?** As a description of the past weeks. CaSa's test on past prices (209 stocks and ETFs, 2018 to 2026) counted two things. The phase shown for the newest day changed about 12 times a year per stock, on average. And when "Sideways" turned into "Rising", the price already stood about 12 % above the first day of the new phase (the median: in half of the cases more, in half less). So "Rising" says that the price has risen, not that it will rise. These are results of the past, not a forecast: [the test of the phases](backtest.md#what-else-was-tried).

**Why can an alert and the phase disagree?** Because an alert can react faster to a change of the price than the band. An alert comes on the day its rule is met. The band names a new phase only once a move has stayed: a short way out and back is no phase. In the same test, ten trading days after a [Cross-EMA Sell](#ema-12-and-26) in a rising phase the band showed another phase in 87 of 100 cases (after an ordinary day of a rising phase: 34 of 100). No reliable statement on where the price goes next follows from this: the test found no reliable improvement of the alerts from the phase. This is a result of the past as well, not a forecast.

**How good is it?** On 40 real charts whose phases a person had judged, CaSa found the whole order on 24. On the others at least one phase was missing, too many or different. A short, very high peak is easily missed.

<details>
<summary>How is a phase found?</summary>

CaSa measures the closing prices in usual daily ranges (the median of 250 days), so a calm and a lively stock are judged alike.

**1. Many proposals.** It draws up many ways to cut the last months into rising, falling and flat pieces. The random numbers behind them are fixed: the same prices always give the same band.<br>
**2. Simple rules.** A short calm inside a trend is a pause. A short way up and at once back to the old level is no phase. The same holds downwards.<br>
**3. Points.** Every proposal gets points: how well straight lines fit the prices, how few pieces it needs, how large its moves are. Its borders are moved to the days that fit best.<br>
**4. Seven days vote.** All of it is done as of today and as of each of the six days before. The proposal that agrees best with these seven looks is shown, so that one new close rarely turns the band over.

All of it uses only the prices up to the shown day, in the currency of the exchange. It needs at least 100 days with a daily high and low. More:
[Configuration](configuration.md).

</details>

**Read more:** [Market trend](https://en.wikipedia.org/wiki/Market_trend) (Wikipedia). It explains bull and bear markets, and why a trend is only certain afterwards. CaSa's phases follow their own rules.

## Your own position

### Transactions

Your buys and sales as you recorded them. The table comes with [`/transactions`](commands.md#transactions), newest first (invented figures):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/transactions.png">
    <img src="figures/transactions.png" width="480" alt="Transactions: five invented rows, newest first. Example Software sold once and bought twice, Bitcoin and World ETF bought once each, with date, action, quantity, amount and price per unit">
  </picture>
</p>

**How to read a row**

- **Action:** `BUY` or `SELL`.
- **Quantity:** how many shares or coins.
- **Amount:** the money that was moved. For a buy it is what you paid with the fee, for a sale what you received after the fee.
- **Price/unit:** the price of one share or coin. Did you record no price? Then it is the amount divided by the quantity, so the fee is in it.
- **Small line below the name:** the wallet or broker and the fee, when you recorded them.

**An example.** World ETF: 10 shares at €50 are €500. The fee was €1. The amount is €501.

**The line at the top** adds up the amounts of all buys and all sales, and the fees.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Reading "bought" minus "sold" as your loss. What you still hold is missing in it. Your result is in the table [My Daily P&L](alerts.md#your-daily-pl).

### FIFO

"First in, first out": when you sell a part of a position, CaSa counts the oldest buy as sold first. That decides
which purchase cost is used to calculate the realised result. CaSa reads your buys and sales from
`transactions.csv`. More: [Configuration](configuration.md).

**Example without fees** (Example Software in the [table above](#transactions)). Buy two shares at €80 and one at €100. Sell one for €110. FIFO assigns €80 to the sale, a realised gain of €30. The two remaining shares cost €180 altogether.

**Read more:** [FIFO and LIFO accounting](https://en.wikipedia.org/wiki/FIFO_and_LIFO_accounting) (Wikipedia). It explains the method with the goods of a company; the counting is the same.

### P&L

Profit and loss: what your position is worth now compared with what you paid for it (by [FIFO](#fifo), dividends
included), in euro or percent.

**How to read it.** A plus is a profit, a minus a loss. It is a profit or loss on paper until you sell. The
[loss limit](#loss-limit) watches this figure.

**When it can mislead.** The dividends are an estimate from Yahoo, before tax. The fee of a later sale is not
known yet and not included.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_example.png">
  <img src="figures/knobit_example.gif" align="left" width="64" alt="">
</picture>

**Example.** Two remaining shares worth €95 each, with a combined cost of €180 and €4 in estimated dividends, show €190 − €180 + €4 = **€14**, or **7.78%**. The gain on a share already sold is separate.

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
alarm uses the current price and says "Intraday" while the trading day runs. Was CaSa off on that day, the alarm comes later
and [names the day](alerts.md#the-signals) if it lies within the last seven days. It is a risk alarm for your own limit, not a forecast. It is a message; nothing is sold.

**Example.** At a −5% limit, a move from −4% to −7% crosses the threshold. On a €1,000 cost basis the loss is already €70. A notification cannot cap it at €50.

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

**[Loss limit](#loss-limit)**<br>
A separate percentage alert on a position you hold. It can fire during the trading day.

A plan can sleep until a day (`active-from`), for example until the day after the yearly results: before it
CaSa checks none of the three prices. A stop in CaSa is a message after the daily close, not an order at your
broker. More: [Configuration](configuration.md) and [Features](features.md#investment-planning).

**Why did I get no stop alert at noon?** Suppose the plan stop is €90. The price dips to €88 and closes at €92. The daily close did not trigger that stop. A separate [loss limit](#loss-limit) may still have been crossed during the day.

**Read more:** [Stop order](https://en.wikipedia.org/wiki/Order_%28exchange%29#Stop_orders) (Wikipedia). That is an order at the exchange, which sells. The stop of a plan in CaSa is only a message.

### Share and target

Example: `Share / Target: 13.0 % / 10 %`. The line stands in messages about a stock or ETF with a target; the picture
[Portfolio balance](commands.md#strategy) in `/strategy` shows all of them.

**What it is.** The **target** is the part you want an asset to have, chosen by you. The **share** is the part it has now. Both count
within your stocks and ETFs only: crypto and the money in your bank account are not in it.

**An example.** Your stocks and ETFs are worth €10,000 together. €1,300 of it is one company. Its share is 13%. Your target is 10%.
The difference is **+3**: you hold more than you planned.

**Why "percentage points" and not "percent"?** From 10% to 13% is 3 percentage points. But €1,300 is 30% more than the planned
€1,000. Both are true. CaSa shows the points.

**How can a share grow when I bought nothing?** The price did it. You hold €1,000 of a company and €9,000 of other assets: 10%. The
company doubles, the rest stays. Now it is €2,000 of €11,000: about 18%. It also works the other way: when the others fall, the share
grows too.

**How to read the difference**

- **Plus:** you hold more than planned.
- **Minus:** you hold less than planned.
- **0.0:** share and target are the same.

The daily profit and loss says it in one word (column **Status**): `ABOVE`, `BELOW`, or `ON TARGET` when the difference is at most half a
percentage point. With a target of 4%, a share of 4.4% is on target, 4.6% is above. With a target of 99% (a single ETF), 100% is on target too. The word is no order to buy or sell.
- **`–`:** something is missing, for example you never set a target.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Reading a plus as "sell" and a minus as "buy". The difference only compares today with your own plan. It does not know whether
the company is good or the price is fair. You also do not have to sell to get closer to a target: new money for the other assets lowers
the share as well. In the first example €3,000 more in the others makes it €1,300 of €13,000: 10%.

**Read more:** [Rebalancing investments](https://en.wikipedia.org/wiki/Rebalancing_investments) (Wikipedia): ways to bring shares back to their targets, and why that does not always pay.

### Potential/risk ratio

Example: `Potential/risk ratio: 2.0:1`. The line stands in an answer of the [AI Guide](commands.md#ai-guide) when there is a plan with
a stop.

**What it is.** How much you could gain if your plan works, compared with how much you could lose if it does not. `2.0:1` means:
twice as much room up as down.

**An example.** You would buy at €100. You want to sell at €112. Your [stop](#buy-zone-sell-zone-stop) is at €94.

- Room up: €112 − €100 = €12
- Room down: €100 − €94 = €6
- €12 ÷ €6 = 2, so **2:1**

**Why does a higher price make it worse?** Take the same plan, but buy at €104. Now there is €8 room up and €10 room down: 0.8:1. The
company is the same, only your entry is worse. That is one reason why the Guide can say "no purchase yet".

**What the number says.** At 1:1 you risk as much as you can gain. At 2:1 one plan that works makes up for two that end at the stop,
before costs: +€12 − €6 − €6 = €0. Many investors ask for 2:1 or more. That is a custom, not a law.

**What CaSa does with it.** CaSa works out the number itself, the AI does not. With a [risk profile](#risk-profile) it compares the number with
the limit of the profile. The exact value counts: 1.96:1 is not 2:1.

**How is that different from R1/S1?** [R1/S1](#r1s1) measures the way to the next price areas in the chart. This ratio uses the prices of your plan:
its entry, its sell zone and its stop. Without a sell zone the next resistance takes its place.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Taking 5:1 for a good chance. The ratio measures distances, not how likely they are. A sell zone far away makes the
number look great, but the price may never get there. And a price can jump below your stop overnight: then you lose more than planned.

### Risk profile

Example: `For your profile (balanced): a small first part fits`. The line stands in an answer of the [AI Guide](commands.md#ai-guide).

**What it is.** A choice of yours: how careful should a new purchase be? There are three: cautious, balanced and risk-taking. You choose
it in `/strategy`. Without a choice the line does not come.

**How is that different from Investment Risk?** [Investment Risk](#investment-risk) describes the asset: how much its price moved. The risk profile
describes you: how much of that you want to accept.

**What each profile asks for**

| Profile | Investment Risk | [Potential/risk](#potentialrisk-ratio) |
|---|---|---|
| Cautious | up to 4 of 7 | 2.5:1 or more |
| Balanced | up to 5 of 7 | 2:1 or more |
| Risk-taking | up to 7 of 7 | 1.5:1 or more |

Each profile also says what the chart should show first and what to do shortly before quarterly results:
[all rules](configuration.md#risk-profile).

**An example.** A stock has risk class 6. The ratio of the plan is 2.2:1. With "balanced" the ratio is enough, but class 6 is above 5: at
most a small first part fits. With "cautious" the purchase does not fit.

**What is a "small first part"?** You buy only a part of what you planned and keep the rest of the money. If the price falls, less is at
stake. How large the part is, you decide.

**What it does not change.** The Guide rates the opportunity the same for everyone. Alerts come as before. Your own rules win over the
profile.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Choosing "risk-taking" because prices are rising just now. Ask instead: what if half of this money were gone for some years? The
limits are rules of thumb. CaSa has not tested whether they lead to better results.

### Strategy fit

Example: `Strategy fit: Limited (worth following only for a special opportunity)`. The line stands in an answer of the
[AI Guide](commands.md#ai-guide), for single companies only.

**What it is.** The Guide's answer to the question: do you want to own this company at all, and is it worth your time to follow it?

**How is that different from `Opportunity`?** An example: a very good company costs far too much today. `Opportunity` can be
Unattractive, because it looks at the next three months. `Strategy fit` can still be Good, because it looks at the business, for
years. The other way round, a cheap price does not make a company suit you.

**The three lines, three questions**

- **Opportunity:** is the situation attractive for the next three months?
- **For your profile:** does a purchase today agree with your [risk profile](#risk-profile) and your rules?
- **Strategy fit:** does the company belong into your portfolio?

**What it says**

- **Good:** a candidate for your target portfolio. The company adds something your world ETF does not give you.
- **Limited:** worth following only for a special opportunity, for example after a large fall. Not a lasting position.
- **Poor:** hardly worth following.
- **Insufficient data:** essential information is missing.

**What the Guide looks at.** The business, its debts and its growth; what the company adds to your stocks and ETFs or doubles in
them; and whether it offers more than your own world ETF. It may name one alternative as "worth checking". With Guide (File) the
answer compares at most two companies that are not in your list yet, or none when none convinces.

**Why does the answer stay the same next time?** A company does not change every week. CaSa keeps the last answer of Guide (API)
and gives it to the next request. A change needs a reason, and the line then also shows the earlier word.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Reading `Good` as "buy now". It says nothing about today's price. And it is the opinion of an AI: how reliable it is
has not been tested. The line comes only when you have written down rules or targets (`/strategy`).

**Read more:** [Diversification](https://en.wikipedia.org/wiki/Diversification_%28finance%29) (Wikipedia): why several different assets can lower the risk, and where that ends.

## The tests

### Backtest

A test of a signal on past prices: what happened after every day on which the signal would have come? CaSa's
signals were tested on ten years of prices. More: [Do the alerts predict anything?](backtest.md)

**Why compare with ordinary days?** Imagine the price rose after 60 of 100 alerts. If it also rose after 65 of 100 comparable ordinary days, the 60% figure alone makes the alerts look more useful than they were. Use the same horizon and a comparable market period. These numbers illustrate the question, not CaSa's results.

**Read more:** [Backtesting](https://en.wikipedia.org/wiki/Backtesting) (Wikipedia). It also says why a rule that worked in the past can fail later.

### Edge

A proven advantage: after the signal the price does measurably better (or worse) than after an ordinary day, by
more than chance can explain. "No proven edge" means the tests could not show such an advantage. It does not prove
that there is none: a small effect can be too small for these tests to see.

**Does a second indicator confirm the first?** RSI and ROC5 both use closing prices. They can agree because the same large move affects both. Test the combined rule against the original rule on fresh data before claiming a benefit. Fewer alerts alone tell you nothing about profitability.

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
More: [Share and target](#share-and-target)

**Amount >1 year (crypto)**<br>
The part of your holding that is older than one year<br>
More: [Understanding alerts and charts](alerts.md)

**Data note**<br>
What CaSa found when it checked the loaded prices<br>
More: [Understanding alerts and charts](alerts.md)

**Next:** [Understanding alerts and charts](alerts.md)

## Further reading

- The lines **Read more** in the entries lead to Wikipedia. Others write these articles and can change them; the notes next to the links describe them as of 26/12/2026. Where they differ from this page, CaSa works as described here.
- J. Welles Wilder Jr., *New Concepts in Technical Trading Systems* (1978). Original RSI method.
- [StockCharts · RSI and divergences](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/relative-strength-index-rsi)
- [John Bollinger · Rules for reading the bands](https://www.bollingerbands.com/bollinger-band-rules)
- [CaSa calculations](../func.py) and [the project's backtest](backtest.md). The scoring rules and alert names are specific to CaSa.
