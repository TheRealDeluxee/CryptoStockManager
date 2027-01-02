# Understanding alerts and charts

[← Back to the README](../readme.md)

*This page contains AI-generated content. [Learn more](../readme.md#how-ai-is-used-in-casa)*

## The short version

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_read.png">
  <img src="figures/knobit_read.gif" align="left" width="64" alt="">
</picture>

Start with **Trigger** and **In short**. They tell you why the message arrived and what the price did. For example, an alert can arrive on an otherwise quiet day because two averages crossed.

<br clear="left">

- [Chart Activity](#chart-activity) measures how unusual the day was.
- [Situation](#situation) names the price move or phase.
- [Investment Risk](#investment-risk) measures past fluctuations.

An alarm sounds, an info arrives silently. Neither tells you what to trade. [Past tests](backtest.md) found no reliable edge. Crypto results were inconclusive.

[Example](#example-one-alarm) · [Read the chart](#the-chart) · [All fields](#the-message-at-a-glance) · [Signals](#the-signals) · [Schedule](#when-casa-sends-what) · [Evening summary](#evening-summary-1900)

## Example: one alarm

Send `/demo` and choose **10 s**. The trigger is simulated. This example includes illustrative figures. Your demo uses the latest available Apple data.

> **Demo – not a real signal**<br>
> **Apple (AAPL)**<br>
> *[Lynch type](glossary.md#lynch-type): stalwart*<br>
> Trigger: 12 > 26-day average (100d) – worth a look
>
> In short: Apple is in an uptrend and moved little over the last five days (−0.3%), 3.6 points worse than the S&P 500.
>
> **[Chart Activity](glossary.md#chart-activity): 1/15 (normal)**<br>
> **[Situation](glossary.md#situation) (beta): No. 25 Sideways phase**<br>
> **[Company](glossary.md#company): strong quality, high valuation**<br>
> **[Investment Risk](glossary.md#investment-risk): 5/7 (medium-high)**
>

<details>
<summary>See the full table and the rest of the message</summary>

> ```
> 01 vsSMA200   +8.7% 🟩🟩🟩🟩🟩 up
> 02 R1/S1      1.0:1 🟨🟨🟨⬜⬜ 50%↑
> 03 RSI14       45.4 🟩🟩🟩🟩⬜ <83%
> 04 SMA7    232.40 € 🟩🟩🟩🟩⬜ >88%
> 05 VMA7       52.4M 🟩🟩🟩🟩🟩 >92%
> 06 ROC5       -0.4% 🟨🟨🟨⬜⬜ >46%
> 07 VROC5      -4.1% 🟨🟨🟨⬜⬜ >52%
> 08 vsIndex   -3.6pp 🟥⬜⬜⬜⬜ below
> 09 Profit       54% 🟩🟩🟩🟩⬜ >83%
> 10 Safety       7.2 🟩🟩🟩🟩🟩 safe
> 11 Growth       +6% 🟨🟨🟨⬜⬜ >58%
> 12 Price        28x 🟥🟥⬜⬜⬜ >12%
> ```
>
> **What do these indicators mean?** (folded: tap to open, shown opened below)
>
> *Watched asset – not in your portfolio.*
>
> *Not a buy decision: no proven edge in the backtest. More information: 🤖 Guide (File). You decide.*

After a tap on **What do these indicators mean?** the message opens this part, between the table and the last
lines:

> **[Long-term trend](glossary.md#vssma200) (1–2)**<br>
> Apple is in an uptrend: the price is above its rising 200-day average. It is unusually close to it for the last 100
> days. The next [resistance](glossary.md#r1s1) and the next support are about equally far away.
>
> **[RSI](glossary.md#rsi14) (3)**<br>
> Losses slightly outweigh gains, but Apple is not oversold. The bar is green because the RSI is lower than on most of
> the last 100 days.
>
> **[Average price and volume](glossary.md#sma7-and-vma7) (4–5)**<br>
> Compared with the last 100 days, the 7-day average price is high and the 7-day average trading volume very high; a
> single day can differ. More trading than usual makes the high price more convincing.
>
> **[Momentum](glossary.md#roc5-and-vroc5) (6–7)**<br>
> The 5-day trend line of the price is almost flat (−0.4%); the price itself is 0.3% lower than five days ago. In
> between, closing prices were up to 1.9% apart. The trend line of trading volume falls by a usual amount.
>
> **[Chart Activity](glossary.md#chart-activity)**<br>
> One of the five values (3–7) counts as unusual (highest or lowest 10% of the last 100 days). High: average volume (5).
>
> **[Market comparison](glossary.md#vsindex) (8)**<br>
> Over five days Apple did worse than the S&P 500 (−0.3% against +3.3%).
>
> **[Company quality: strong](glossary.md#profit-safety-price-growth) (9–11)**<br>
> Apple earns more on what it owns than most large Technology companies. The figures suggest a low risk of bankruptcy.
> Its revenue grew last year, about as much as at these companies.
>
> **[Valuation: high](glossary.md#price-evebitda) (12)**<br>
> Compared with its earnings (EBITDA), the stock is more expensive than most large Technology companies and than in its
> own past. A high valuation needs growth to justify it.
>
> **[Situation](glossary.md#situation) (beta)**<br>
> Phase: [No. 25 Sideways phase](situations.md#no-25-sideways-phase), for 100 days or longer. The price moves up and down
> without getting anywhere. The trend (1) uses the 200-day average, the phase at most the last 100 days.
>
> **[Investment Risk: medium-high](glossary.md#investment-risk)**<br>
> The price fluctuates 1.7 times as much as the world stock market. Its largest fall in 5 years was 33%.

Where the numbers come from: the company, the risk, the sentence "In short" and the lines 1 to 3 and 12 are the demo
alarm of 20/12/2026. The lines 4 to 11, the words "in between ... apart" and the two figures below "Investment Risk" are
sample values that fit them; they show the wording, not Apple's real figures. The trigger of a demo did not
happen: `/demo` picks one that fits the trend of the day.

</details>

On an unusual day the first two lines look like this, for example:

> **[Chart Activity](glossary.md#chart-activity): 8/15 (unusual)**<br>
> **[Situation](glossary.md#situation) (beta): No. 9 Breakout**

In Telegram the chart is the picture on top, the text stands below it and the buttons below the text. This is
the text of an alarm as a phone shows it, drawn with an invented stock:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dark/telegram_message.jpg">
  <img src="telegram_message.jpg" alt="The text of a message in Telegram on a phone: name and Lynch type, trigger, the sentence In short, the chart figures in one number, the situation, company and investment risk, the table of twelve figures with their bars, and the folded explanation">
</picture>

The chart above the text and the buttons below it are not in the picture. Fonts and colours differ a little from Telegram.
The pictures on this page follow the light or dark mode of GitHub. In Telegram the colours of the text follow your app;
the charts and tables CaSa sends are light or dark as chosen in [`/settings`](commands.md#settings-1).

### The message at a glance

| Part | The question it answers |
|---|---|
| Asset and Lynch type | Which asset is it, and what kind of company? |
| Trigger | What happened in the chart? |
| In short | What did the price do lately, in one sentence? |
| Chart Activity | How unusual are today's chart figures for this asset's last 100 days? |
| Situation | What is happening, and in which direction? |
| Company (stocks) | How good is the business, and how expensive is the share? |
| Investment Risk | How much did the price swing over five years? |
| Table and bars | Which figures are behind all this, and is each one good or bad? |
| What do these indicators mean? | What does each line of the table say in words? |
| Last lines | Do I hold it, how does it fit my target, and who decides? |
| Chart | How did the price get here? |
| Guide buttons | Where do I get a second opinion? |

## Reading the message step by step

Each part below answers the same questions: what it means, how to read it, what the example says, and when it
can mislead.

### Asset and Lynch type

**What it means.** The first bold line is the asset as "Name (TICKER)". For a stock the line below it gives the
Lynch type: the investor Peter Lynch sorted stocks into six kinds (turnaround, cyclical, asset play, fast grower,
stalwart, slow grower), because each kind is judged differently. CaSa makes a rough guess from the yearly
accounts and from Yahoo. The six types and their limits: [glossary](glossary.md#lynch-type).

**How to read it.** It is a label, not a rating: no type is better than another. It tells you which questions fit
the company. A fall of a cyclical company in a weak economy is something different from a fall of a stalwart.

**In the example.** Apple is a "stalwart": a large company (over 50 billion €) whose revenue grew 5 % or more
last year, but less than 20 %.

**When it can mislead.** The type follows from a few figures of one year, so it can change with the next yearly
accounts. The line is left out for ETFs, commodities and crypto and when the type is unclear. The AI Guide judges the type more exactly from the business.

### Trigger

**What it means.** The trigger says what happened in the chart and caused the message. `(100d)` is the time span
of the analysis: the last 100 finished trading days (`100h` in the hourly analysis of cryptocurrencies: the last
100 hours).

**How to read it.** The words after the dash say what the signal asks of you:

| End of the trigger line | When |
|---|---|
| `– worth a look` | an alarm after a rise signal |
| `– review your position` | an alarm after a fall signal for an asset you hold |
| `– a warning` | an alarm after a fall signal for an asset you only watch |
| `– look at the Situation` | an alarm after unusual activity: it has no direction |
| nothing | an info: the trigger stays neutral |

**Links to learn from.** The term in the trigger leads to its entry in the [glossary](glossary.md). Below the explanations
some messages hold one question, for example "Why can a crossover be misleading?". It appears when two things in the message
seem to disagree, and the link leads to the answer. Fixed rules choose it, no AI, and the same question comes
at most once in 30 days (after a restart of CaSa it can come earlier). It is no signal, and there is none
below a loss limit or the stop of a plan.

It is never advice to buy or sell. Which signals exist and what each one checks:
[Alarms and infos](#alarms-and-infos).

**In the example.** "12 > 26-day average": the average price of the last 12 days has risen above the one of the last 26
days, the trigger of the signal Short-term trend up. "Worth a look" is all it asks.

**When it can mislead.** A trigger reports one event of one day, mostly the first day a limit was crossed. It
says nothing about the days after it: in the backtest no trigger had a proven advantage over an ordinary day
([what the backtest found](#what-the-backtest-found)).

**Several signals at once.** When one analysis finds several signals for the same asset, they come in one message, alarms
first:

> Triggers (100d):<br>
> • Strong sell-off, the 12-day average turns up – worth a look<br>
> • 100-day low, the 12-day average turns up (info)

The message rings when at least one of them is an alarm. Several signals can describe the same price move: more signals
do not mean a better opportunity. The Loss limit always comes first, in a message of its own. A signal from a later
analysis, the hourly analysis of crypto, a plan alert and a date reminder are messages of their own too.

<details>
<summary>The trigger line of every kind of message</summary>

**Positive-5**<br>
`Trigger: 5-day trend line +12.3 % > +10 % (100d) – worth a look`

**Activity>6**<br>
`Trigger: Unusual chart activity (100d) – look at the Situation`

**Oversold**<br>
`Trigger: Strong sell-off, the 12-day average turns up (100d) – worth a look`

**Short-term trend down**<br>
`Trigger: 12 < 26-day average (100d) – review your position`

**Loss limit**<br>
`Trigger: Total P&L -8.8 % < -5 % (100d) – review your position`

**Short-term trend up**<br>
`Trigger: 12 > 26-day average (100d)`

**Negative-5**<br>
`Trigger: 5-day trend line -11.2 % < -10 % (100d)`

**100-day high**<br>
`Trigger: 100-day high, the 12-day average turns down (100d)`

**100-day low**<br>
`Trigger: 100-day low, the 12-day average turns up (100d)`

**Pattern breakout**<br>
`Trigger: Price broke up out of a double bottom (100d)`

**Your own analysis (`/analyse`)**<br>
`Trigger: Manual request (100d)`

**Date reminder**<br>
`Trigger: Event tomorrow, Wednesday, 03/12/2026 – <your text>`

**Results reminder**<br>
`Trigger: Quarterly results tomorrow`

**Plan alert**<br>
`Plan: <title>` and below it `Trigger: <prices>`, e.g. `Trigger: Price 121.00 € ≥ sell-zone 120.00 €`

The examples show Activity>6 as an alarm, its default for crypto (for stocks it is an info), and the other signals in their default for stocks; set as an alarm it gets the ending, set as an info it has
none. The titles of a plan alert are "Turn up" ("Turn up (add-on)" when you hold the asset), "Sell zone reached" (below your average buy price "Partial
sale"), "Breakout" ("Breakout (add-on)" when you hold the asset; the first daily close above your level `break-above`), "Exit", "Ended before buying" and "Plan active" (a plan that slept until a day starts); below the trigger stand what your plan foresees and, in italics, your
plan. When each one comes: [buy zone, sell zone, stop](glossary.md#buy-zone-sell-zone-stop).

</details>

### In short

**What it means.** One or two plain sentences built from the figures below: the trend (line 1 of the table), the
price over the last five days and, for stocks, the five days against the index.

**How to read it.** It describes what happened. It is no forecast. The parts are fixed:

**"is in an uptrend" / "a downtrend"**<br>
Line 1 is green or red: the price is above a rising 200-day average, or below a falling one

**"has no clear trend"**<br>
Line 1 is yellow: the direction is open or mixed

**"rose" / "fell" / "moved little"**<br>
The price change over five days; "moved little" is less than 0.5 %

**"3.6 points worse than the S&P 500"**<br>
Five days of the stock minus five days of its index; "in line with" up to 1 point apart

**"Falling trading volume makes the rally less convincing." (or "the drop")**<br>
A second sentence, when the 5-day move is clear and its volume trend ranks low. It says "Weak" instead of
"Falling" when the volume rose, but less than on most of the last 100 days

**In the example.** Apple is in an uptrend, the price hardly moved in five days (−0.3 %), and the S&P 500 rose
3.6 points more in the same time.

**When it can mislead.** It speaks of the price of five days only. A day can be unusual although the price "moved
little", for example with very heavy trading: that says the line Chart Activity below it
([Reading figures together](#reading-figures-together)). The comparison with the index is left out when the
index is a day behind. The Guide does not get this sentence; it gets the figures themselves.

### Chart Activity

**What it means.** One number from 0 to 15 that says how unusual today is for this asset. CaSa looks at five figures
and asks for each one: is it among the highest or lowest 10 % of the last 100 days (hourly analysis: the last 100
hours)? Each such figure gives 1 to 3 points. The word behind the number:

- **0, 1:** normal (48 of 100 days)
- **2, 3:** slightly unusual (29 of 100 days)
- **4 to 6:** noticeable (17 of 100 days)
- **7 to 9:** unusual (5 of 100 days)
- **10 to 15:** very unusual (1 to 2 of 100 days)

With too little history the line says "not available yet (too little history)".

**How to read it.** The number has no direction. A crash and a rally can both show 12. The direction stands in the next
line, [Situation](#situation). Only the lines 3 to 7 of the table give points:

**RSI, 7-day average, 5-day move (lines 3, 4, 6)**<br>
When they are unusually high or unusually low: 0 to 3 points each

**Trading volume (lines 5, 7)**<br>
Only when it is unusually high: 0 to 3 points each

The points are added, nothing is subtracted. The folded part says which of the lines 3 to 7 are unusual today and whether
they are high or low.

**In the example.** 1/15 (normal): only the average trading volume of seven days is among the highest 10 % of the last
100 days. The other four figures are nowhere near an edge.

**When it can mislead.**

- 12/15 is **not** an 80 % chance and no grade. It says that the day is rare, not that it is good or bad.
- **Two assets cannot be ranked by it.** Each one is measured only against itself.
- **A coloured bar often gives no points.** The colour starts among the outer 30 % of the last 100 days, the points only
  among the outer 10 %.
- **"Activity" is not only trading volume.** At most 6 of the 15 points come from the volume. For the volume alone look at
  the lines 5 and 7.
- The trend over 200 days (line 1) is not part of it.

How it is calculated, with pictures: [glossary](glossary.md#chart-activity).

### Situation

**What it means.** The line below Chart Activity says what has happened. Tap the number and name for its entry with a picture and an example. It is in test (beta) and always stands there. It is short on purpose:

- **A number and a name:** `No. 9 Breakout`.
- **An early stage** with a percentage: `No. 1 Potential double bottom (60%)`. 60% of the way is done.
  It is no probability. It appears from 50% on, after three days.
- **The phase alone,** when none of the names fits: `No. 23 Rising phase`, `No. 24 Falling phase` or
  `No. 25 Sideways phase`. That is the usual answer, on about 61 of 100 days.
- **`no situation detected`:** there is no phase either, for example for crypto, which CaSa analyses by closing prices only.

**The details** stand in the folded part of the message, in the block **Situation**:

> **Situation (beta)**<br>
> Phase: [No. 24 Falling phase](situations.md#no-24-falling-phase), since 05/11. The price falls, with small rebounds in between.<br>
> Event: [No. 17 Strong rise](situations.md#no-17-strong-rise), 11.4% up in 5 days. Within five days the price rose as far as it
> usually moves in four whole days.<br>
> Event: [No. 9 Breakout](situations.md#no-9-breakout), 1.8% above resistance, since 21/12. The price closed clearly above a resistance
> that had held for at least 20 days.

- **Phase** says whether the last weeks went up, down or sideways. A breakout in a falling phase goes against them.
- **Trend and phase can differ.** The trend (line 1) is measured against the 200-day average. The phase is the newest stretch within
  the last 100 days, often only a few weeks. The message says so when the two point in different directions.
- **Event** names what has happened in the last days, one line for each, with its figures, its first day and what it means.
- **Chart pattern** is added only when CaSa has found one, finished or on its way ([more](#the-explanations-below-the-table)).
- What there is not is left out.
- In an early stage the line says what is missing: `complete above 101.00 €`.
- Tap a name for its picture and an example.

[Browse the numbered situations with pictures](situations.md#all-numbers).

When several fit, the newest one stands at the top and the others in the folded part. All of them are kept on your device
([situations.csv](configuration.md#situationscsv-created-automatically)). A breakout, a turn or a strong move stays in the line for up to five days, as long as
the price still confirms it.

**In the example.** Nothing on this list has happened, so the line names the phase: "No. 25 Sideways phase". The folded part adds "for 100 days or longer".

**In an hourly message** the line says `only in the daily analysis`: the situations are defined for daily prices.

**When it can mislead.**

- A name describes the past days, it is **not** a chance of a gain. The names come about as often on made-up prices as on
  real ones.
- No situation starts an alert. The signal Activity>6 looks at the number alone; the situation is there for your own judgement.
- The volume does not decide whether a breakout is named. Whether much was traded, the lines 5 and 7 and the volume bars say.
- The limits depend on the asset: they are measured in average daily ranges (the usual distance between the high and the low
  of a day). For a calm stock that is about 2 %, for a coin often more than 5 %.

Every name with its number, a picture and an example: [Situations from 1 to 31](situations.md). The exact rules: [Situation](glossary.md#situation) and [more situations](glossary.md#more-situations).

### Company: quality and valuation

**What it means.** Stocks only, in the daily analysis. Two words sum up the four company lines 9 to 12 of the
table, so you do not have to read four bars:

**Strong, average or weak quality**<br>
Comes from: Profit, Safety and Growth together<br>
Compared with: the large companies of the same sector

**Low, average or high valuation**<br>
Comes from: Price: the company value against its earnings (EV/EBITDA)<br>
Compared with: the same companies

**How to read it.** Quality says how good the business is, valuation how expensive the share is. They are kept
apart on purpose: a good business can be expensive, and a cheap share can belong to a weak business. The line is
information only. It is not added to Chart Activity or Investment Risk, and it starts, stops and rates no
alarm.

**In the example.** "Strong quality": on Profit, Safety and Growth together Apple ranks at 71 of 100 among large
Technology companies. "High valuation": measured by EV/EBITDA it is more expensive than most of them (line 12:
cheaper than only 12 %).

**When it can mislead.**

- "Strong quality" is no reason to buy and "high valuation" no reason to sell. "Low valuation" does not prove a
  stock cheap. In CaSa's test (2023–2026) the company figures did not tell good alarms from bad ones.
- The words are positions in a comparison list of about 30 companies per sector, not absolute verdicts. "Weak"
  means weaker than most of these companies.
- The figures come from the yearly accounts and are loaded again after 7 days. News of today is not in them.
- `(weak balance sheet)` behind the quality means that Safety is in its risk zone: a mean must not hide that.
  `n/a` means the figures are missing (the valuation also with an operating loss). A bank, insurer or asset
  manager shows `not rated (financial)`, because three of the four figures do not fit it.

The limits of the words: [glossary](glossary.md#company). The four lines:
[Profit, Safety, Price, Growth](glossary.md#profit-safety-price-growth).

### Investment Risk

**What it means.** A class from 1 (lowest) to 7 (highest): how much the price of this asset moved over the last
five years. The line stands below Chart Activity in every message: alarms and infos, `/analyse`, plan and date
alerts.

**How to read it.** A high class means large swings in both directions. It is CaSa's own estimate from past
prices, not the official risk class of a product. The folded part adds two figures: how
many times as much the price fluctuated as the world stock market, and the largest fall of the five years.

**In the example.** 5/7 (medium-high). In the folded part: 1.7 times as much as the world stock
market, largest fall in 5 years 33%.

**When it can mislead.**

- It looks back. A future loss can be larger than the largest fall so far.
- It says how far the price swung, not in which direction it will go, and nothing about today's chart.
- It does not change from day to day: the classes are computed once a night, and a class changes only after four
  month ends in a row gave another class.
- "Investment Risk: not available" means that CaSa could not compute a class: the asset has less than two years
  of prices, or Yahoo did not answer.

How it is calculated: [glossary](glossary.md#investment-risk).

### The table of figures

**What it means.** Every figure behind the message, one per line: number, short name, today's value, a bar and a
label.

**1 · [vsSMA200](glossary.md#vssma200)**<br>
How far the price is above or below its 200-day average, in %<br>
Counts for Chart Activity: no

**2 · [R1/S1](glossary.md#r1s1)**<br>
Room up to the nearest resistance against room down to the nearest support<br>
Counts for Chart Activity: no

**3 · [RSI14](glossary.md#rsi14)**<br>
How strongly the price rose compared with how it fell over 14 days (0 to 100)<br>
Counts for Chart Activity: yes

**4, 5 · [SMA7, VMA7](glossary.md#sma7-and-vma7)**<br>
The 7-day averages of price and trading volume<br>
Counts for Chart Activity: yes

**6, 7 · [ROC5, VROC5](glossary.md#roc5-and-vroc5)**<br>
The 5-day trend lines of price and trading volume<br>
Counts for Chart Activity: yes

**8 · [vsIndex](glossary.md#vsindex)**<br>
Five days of the stock minus five days of its index (stocks, ETFs and commodities)<br>
Counts for Chart Activity: no

**9–12 · [Profit, Safety, Growth, Price](glossary.md#profit-safety-price-growth)**<br>
The company figures from the yearly accounts (stocks)<br>
Counts for Chart Activity: no

**How to read it.** Read the value first, then the bar. Three groups of lines have three different meanings:
the lines 1 and 2 describe the trend and the price levels, the lines 3 to 7 make Chart Activity, and the lines 8
to 12 are information about the market and the company.

**In the example.** Line 1: the price is 8.7 % above its 200-day average. Line 2: as much room up as down
(1.0:1). Line 3: an RSI of 45.4. Line 8: 3.6 percentage points (`pp`) behind the S&P 500 over five days. Line
12: an EV/EBITDA of 28 (`28x`).

**When it can mislead.**

- ROC5 is the change of a trend line (a straight line fitted through the last five closes), not the price
  change. The description names the real price change next to it.
- R1/S1 is information only: in the backtest a "good" ratio did not lead to better results.
- A low figure in line 12 alone does not prove a stock cheap: EV/EBITDA compares different businesses, and one
  with many factories and machines has a lower figure at the same value.
- The list is shorter for some assets. ETFs, commodities and crypto have no company lines, crypto and the hourly
  analysis have no vsIndex, and without support and resistance zones R1/S1 is left out. The numbers then move
  up, so line 3 is not always the RSI: go by the short name.

<details>
<summary>More on single lines of the table</summary>

- **vsSMA200** (200-day trend): the word is the trend: `up`, `mixed` or `down`. The folded part says so when the distance is
  unusual.
- **R1/S1** (risk and reward): R1 is the nearest resistance (a price area where rises stopped before), S1 the
  nearest support (where falls stopped before), e.g. `1.3:1`. The number behind the bar is the room up as a share of the
  whole range from S1 (0 %) to R1 (100 %): R1 +6.9 % and S1 −5.4 % give `56%↑`. The prices of R1 and S1 are drawn in
  the chart. With only one of the two zones the line says `no R1` or `no S1`.
- **RSI14, SMA7, VMA7, ROC5, VROC5** (3–7): the real value first (the RSI with Wilder's smoothing, the same
  values as on TradingView; the 7-day average in €; the average volume; the 5-day changes in %, for VROC5 the
  change of the volume's trend line against the average volume of the five days), then the bar and the position
  within the last 100 values. Values in the top or bottom 10 % give points for Chart Activity.
- **vsIndex**: `above`, `equal` or `below` the index over five days (equal = at most 1 point apart).
- **Profit, Safety, Growth, Price**: here the bar rates the position among the large companies of the same
  sector, not the last 100 days: `>97%` = more profitable than 97 % of them. For Price a fuller bar means cheaper.
  Safety has fixed limits and shows its zone as a word: `safe`, `grey` or `risk`.
- Hourly analysis: the averages and moves are counted in hours ("200-hour average", "7-hour average", "five
  hours").
- A line without data shows `no data`.

</details>

### Bars and colours

**What it means.** A bar rates the value in front of it in five steps. The fuller the bar, the better, on every line. The
colour always fits the length:

- `🟩🟩🟩🟩🟩` clearly positive
- `🟩🟩🟩🟩⬜` positive
- `🟨🟨🟨⬜⬜` neutral
- `🟥🟥⬜⬜⬜` negative
- `🟥⬜⬜⬜⬜` clearly negative

The text behind the bar says why, for example `>88%`: higher than on 88 % of the last 100 days. `<83%` means lower than on
83 % of them. Some lines have a word instead, such as `up` or `safe`.

**How to read it.** Look for the full and the empty bars first, then read their lines. The value itself can be low and the bar
full: a low RSI is rated positive. The volume lines (VMA7, VROC5) are green or red only together with a clear direction of
the price, and yellow without one. The folded part explains a colour when it is
easy to get wrong, for example a green bar at a low RSI.

**In the example.** Line 3 has four green squares and `<83%`: the RSI was higher on 83 % of the last 100 days, so it is low,
and a low RSI is rated positive. Line 5 is full: very heavy trading together with a high 7-day average. Line 7 is yellow:
the 5-day move has no clear direction, so its volume counts for neither side. Line 8 has one red square: the stock did
worse than its index.

**When it can mislead.**

- Green means "rated good by CaSa's rule", not "the price will rise". A green RSI stands for a price that fell.
- Not every percentage is a position within 100 days. Line 2 shows the room up within the range from S1 to R1 (`50%↑`), the
  company lines show the position within the sector.
- A short red bar at a volume line does not mean little trading. When the price line above it is red, heavy trading counts
  against the asset. The value and the text in the folded part say how much was traded.
- A dash instead of a bar means that the line has no rating, e.g. `no data –` or `no R1 –`.

<details>
<summary>What decides each colour</summary>

**VsSMA200**<br>
Green: trend up: the price above a rising average<br>
Red: trend down: the price below a falling average<br>
Yellow: unclear or mixed

**R1/S1**<br>
Green: from 2:1<br>
Red: below 0.9:1<br>
Yellow: in between

**RSI14, SMA7, ROC5**<br>
Green: among the highest 30 % of the last 100 days (RSI: the lowest)<br>
Red: among the lowest 30 % (RSI: the highest)<br>
Yellow: in between

**VMA7, VROC5**<br>
Green: heavy volume with a rise; light volume with a fall<br>
Red: heavy volume with a fall; light volume with a rise (less convincing)<br>
Yellow: the price has no clear direction, or the volume is normal

**VsIndex**<br>
Green: more than 1 point better than the index over five days<br>
Red: more than 1 point worse<br>
Yellow: in between

**Profit, Growth, Price**<br>
Green: top third of its sector in the comparison list<br>
Red: bottom third<br>
Yellow: in between

**Safety**<br>
Green: safe<br>
Red: risk<br>
Yellow: grey

How the percentage and the squares are calculated: [glossary](glossary.md#the-bars).

</details>

### The explanations below the table

**What it means.** The line **What do these indicators mean?** is folded; tap it to open it. It holds short texts.
Lines of the table that belong together share one, and the headline names their numbers: `Momentum (6–7)`.

**How to read it.** Each text says what has happened and what that means for the price. The figures themselves stand in
the table; they are repeated only where they help. Tap a headline for the explanation in the glossary.

**Long-term trend**<br>
The 200-day average, the next resistance and support<br>
Lines: 1, 2

**RSI**<br>
Whether gains or losses outweigh, and why the bar has its colour<br>
Lines: 3

**Average price and volume**<br>
Two averages of seven days: they say nothing about today alone<br>
Lines: 4, 5

**Momentum**<br>
The trend line of the last five days, and next to it the change of the price itself<br>
Lines: 6, 7

**Chart Activity**<br>
Which of the lines 3 to 7 are unusual, and whether they are high or low

**Market comparison**<br>
Five days against the index; the last trading day only when the two were more than one point apart<br>
Lines: 8

**Company quality and Valuation**<br>
The two words of the line Company, each over its lines<br>
Lines: 9–11 and 12

Below them stand the block **Situation** and the **Investment Risk**, in `/analyse`, plan and date alerts for stocks also the
**Market stress**.

**Good for the trend is not the same as a good entry.** A price far above its 200-day average is good for the trend and
less attractive for an anti-cyclical entry (buying after a fall instead of after a rise). A fall is interesting only after
a bottom and a confirmed recovery.

**In the example.** Bar 3 is green because the RSI is low for Apple. Line 8 is red: Apple did worse than its index.

**When it can mislead.** The colours follow fixed rules. They are no verdict on the asset, and no advice follows from a
single line.

<details>
<summary>How the sentences are built</summary>

- **Trend (line 1):** "uptrend" only above a rising 200-day average, "downtrend" only below a falling one. Otherwise there is "no
  clear trend". Within 1 % of the average the trend is "unclear". "Unusually far" or "unusually close" appears only when the
  distance is in the top or bottom 10 % of the last 100 days.
- **Room (line 2):** "at least twice as far away" from a ratio of 2, "about equally far away" from 0.9 to 1.1. It is
  information only: in the backtest a "good" ratio did not lead to better results.
- **RSI (line 3):** 30 or lower counts as "oversold", 70 or higher as "overbought". Up to 5 points from 50 gains or losses
  outweigh "slightly", from 20 points "clearly". The colour of the bar is explained when the value alone does not suggest it.
- **7-day averages (lines 4, 5):** where the average price and the average volume stand within the last 100 days: a level, not a
  move. With an unusual volume the text adds that a single day can differ.
- **Momentum (lines 6, 7):** the trend line is a straight line fitted through the last five closes. It can be flat although the
  price moved a lot in between; then the text says how far the closing prices were apart. "More than usual" compares with
  the last 100 days. When the line falls, but less than on most of these days (or rises, but less), the text says "which
  is little compared with the last 100 days".
- **Volume:** less trading makes a move "less convincing". This is called a *fake-out*: the price moves, but volume does not
  support the move.
- **Chart Activity:** "unusual" means the highest or lowest 10 % of the last 100 days. Trading volume counts only when it is high.
- **Market (line 8):** "about as well as" means at most 1 percentage point apart over five days.
- **Hourly analysis:** "200-hour average", "7-hour average", "five hours".
- The signals Activity>6 and Oversold and the Guide use the same number as the line Chart Activity.

</details>

<details>
<summary>Market comparison: which index, a missing index value, dividends</summary>

Stocks, ETFs and commodities, information only. The index is the leading index of the home country (e.g. S&P 500, FTSE 100;
German companies the index they belong to: DAX, MDAX or SDAX, e.g. Lufthansa MDAX; ETFs and commodities the MSCI World; or the
comparison index you set in `assets.ini`). The sector is the US sector ETF of the company (e.g. Industrials XLI,
Semiconductors SOXX).

The text compares five days: "better than", "worse than" or "about as well as" (at most 1 percentage point apart), with
both changes in brackets. The last trading day follows only when the two were more than 1 point apart on it, with the
change of the stock, the index and the sector.

When Yahoo has no value of the index for the last day yet (the Nikkei often only the next day), the comparison
is for the last day with both values and the message names it ("Compared up to 08/12"). Against an index that includes
the dividends (DAX, MDAX, SDAX, TecDAX, OBX) or a fund (MSCI World, sector ETF), the stock counts its dividends
too, so it does not look weaker on its ex-date; against a price index (S&P 500, FTSE 100, CAC 40 …) only its
price.

The figure **vsIndex**: the 5-day change of the stock minus that of the index, in the text e.g. "Over five
days Microsoft did about as well as the S&P 500 (+2.1% against +1.2%)". The same values go to the Guide request
("Market move"), so the Guide does not need to search for them.

</details>

<details>
<summary>Company lines: the sentences, the comparison list, banks and exchanges</summary>

Stocks, in the daily analysis and `/analyse`; not for ETFs, commodities and crypto. Information only.

**The headlines.** The two words of the line Company stand as headlines over their lines: "Company quality: strong" over
Profit, Safety and Growth, "Valuation: high" over Price. The figures did not tell good alarms from bad ones in CaSa's
test. The limits of the words (60 and 40 for the quality, 67 % and 33 % for the valuation) are in the
[glossary](glossary.md#company).

**The four lines.**

**Profit**<br>
Gross profit / total assets<br>
In the text: "Nvidia earns more on what it owns than most large Technology companies."

**Safety**<br>
Altman Z'': safe above 2.6, grey 1.1–2.6, risk below<br>
In the text: "The figures suggest a low risk of bankruptcy."

**Growth**<br>
Revenue growth of the last year<br>
In the text: "Its revenue grew last year, more than at most of these companies."

**Price**<br>
EV/EBITDA, the fuller the bar, the cheaper; "loss" with an operating loss<br>
In the text: "Compared with its earnings (EBITDA), the stock is cheaper than most large Technology companies and than in its own past."

- Profit, Price and Growth are positions in the comparison list, not absolute verdicts, and the risk of
  bankruptcy is the estimate of a model. The sector has the same name as in the market comparison.
- The words say what the colour says: cheaper or better for a green bar, more expensive or worse for a red one;
  without a position "not compared".
- With an operating loss line 12 has no rating, and the text says that the figure cannot tell whether the stock is cheap or
  expensive. A high risk of bankruptcy next to such a loss gets the note that losses weigh heavily in this estimate.
- "In its own past" means the past year-ends: "cheaper" or "more expensive" when more than 10 % away from their median, otherwise "about
  as expensive as". Both values come from the yearly accounts, so the value now can differ from the Price line,
  which uses Yahoo's last 12 months. It is an addition: against its own past a valuation mostly shows how the
  mood of the market changed.
- EV/EBITDA compares different businesses: one with many factories and machines has a lower EV/EBITDA at the
  same value, so a low figure alone does not prove a stock cheap.

**The comparison list.** The bar rates the position among the large companies of the same sector in CaSa's
comparison list, about 30 per sector (`quality_list.txt`, 330 companies listed in the USA or European, the same
for everyone; the stock itself is left out), because sectors have different normal margins, growth and
valuations (a utility is never as profitable per asset as a software company). The figures come from the yearly
accounts at Yahoo and are loaded again after 7 days (the list's at night, see `quality_list` in
[Configuration](configuration.md)). Price uses today's price. When fewer than 10 companies of the sector have a
figure (Visa: its sector in the list are mostly banks), the bar compares with all companies of the list and the
words say "large companies". A line without a position shows a dash, e.g. before the first night in
which the list was loaded.

**Financial companies.** Card, payment and data companies (Visa, Mastercard, PayPal, S&P Global) get all four
lines. Exchanges with a clearing house (Deutsche Börse, CME) show "exchange" in Profit and Safety (the margins
of their members are on their balance sheet). Banks, insurers and asset managers show "n/a" in Profit, Safety
and Price (EV/EBITDA does not fit them).

**More for the Guide.** The Guide request gets figures that are not in the message: Profit and Safety a year
before (is the company getting stronger or weaker?), free cash flow / net income over the last years (does the
profit arrive as money?), EV/EBITDA at each past year-end (cheap against its own past, not only against other
companies; rough, from year-end prices; the message shows only their median) and the growth the price assumes
(how fast free cash flow would have to grow for 10 years at an expected return of 8 % a year, and how many
companies of that size reached such sales growth from 1950 to 2015; rough, from last year's free cash flow).

**What it is good for.** The company lines say whether a company is robust enough to recover from a drop. The
studies behind them measure about 12 months, so they are no timing signal.

</details>

<details>
<summary>Chart pattern: the line in the block "Situation"</summary>

Daily charts of stocks, ETFs and commodities only. Crypto and hourly charts are not searched, and the Guide is told so.

- When CaSa has found a pattern, the block **Situation** of the folded part ends with a line **Chart pattern:** the number and name, what
  it means in plain words, and the price that would complete it (forming) or the closing price that ends it (after a breakout).
- In CaSa's backtests chart patterns gave no reliable advantage.
- Without a pattern there is no such line.
- There is no price target: the patterns had no edge in the backtests, also the stricter ones.
- The pattern is drawn in pink in the chart, in purple in a dark chart.

</details>

### The chart

**What it means.** The picture above the text shows the last 100 days (hourly analysis: 100 hours), made for the
phone. Weekends and nights without trading leave no gaps. The link **ℹ️ How to read this chart** below the picture leads to
[the animation](#the-chart-step-by-step) that explains it.

Hourly charts show **candles** instead of a line. One candle is one hour: the thick part goes from the opening to the
closing price, the thin line from the lowest to the highest. Green: the hour closed at or above its opening, red:
below. Without prices from Binance it stays a line.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dark/telegram_message_diag.jpg">
  <img src="telegram_message_diag.jpg" alt="A chart from CaSa: the solid price line between two grey Bollinger lines, the dotted averages with triangles and T marks, a red band R1 above and a green band S1 below the price, the grey volume profile on the right, the phases on top, the volume bars below and the legend with the prices of A, R1 and S1">
</picture>

A chart with invented prices of a stock that is watched, not held. The strip at the very top
is the phase band, a function in test that is off unless you switch it on.

**Solid line**<br>
The price: dark grey in a light chart, white in a dark one ([light or dark](commands.md#settings-1)), with a dot at the current price (not in charts with candles). For an asset you hold it is red below your average buy price

**Left axis**<br>
The deviation in % from your average buy price (0 % is your buy price); for an asset you do not hold, from the average price of the shown period

**Right axis**<br>
The prices in euro; a stock quoted outside the euro in the currency of its exchange

**Tag "A" on the left**<br>
The current price, with its deviation in % left of it

**Dotted lines**<br>
The fast and the slow average (EMA 12 green, EMA 26 red)

**Triangles**<br>
Crossovers of the two averages: green pointing up, red pointing down

**T and T upside down**<br>
The 100-day high (red T) and low (green, upside down) of the fast average

**Two thin grey lines with a shaded area**<br>
Bollinger Bands: the usual range of the price around its 20-day average

**Shaded bands with the tags R1 and S1**<br>
The nearest resistance above (red) and support below (green) the price

**Thin dashed lines R2, S2**<br>
The next zone beyond R1 and S1

**Grey bars on the right**<br>
Volume profile: how much was traded at each price; the more strongly coloured part holds 70 % of the volume, the longest row is the price with the most volume

**Bars below the chart**<br>
The trading volume of each day: green when the close was higher than the one before, red when not<br>
Left: how many times the usual volume, e.g. `2×` = twice as much as usual<br>
Next to the last bar: the traded amount at the same height<br>
Dashed line "usual": the middle of the shown days, half of them had more volume and half had less<br>
Hourly charts show only the amount, on the left. A high bar says that much was traded, not where the price goes next.
The `2×` behind R1 or S1 in the legend is something else: how often the price touched that zone

**Pink line** (purple in a dark chart)<br>
A chart pattern, with its name and the dashed neckline

**Legend at the bottom right**<br>
The prices of the tags A, R1, S1 and, for an asset you hold, "E": your average buy price

**Above the chart**<br>
The logo of CaSa and the name of the asset, below the name the time the chart shows, e.g. "100 day chart, 250 day zones and volume profile"

**Small text below the chart**<br>
Where the data come from

#### The chart, step by step

The animation builds the chart above in twelve steps, one element at a time (one minute, then
it starts again):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="telegram_message_diag_animation.gif">
  <img src="light/telegram_message_diag_animation.gif" alt="Animation How to read a CaSa chart, twelve steps: the price line, the latest price, support, resistance, Bollinger Bands, moving averages, crossings, highs and lows, daily volume, volume by price, market phases, putting it together">
</picture>

**How to read it.** Start with the solid line and the tag A: where is the price, and how did it get there? Then
look at the bands: S1 below and R1 above are the price areas where falls and rises stopped before. If you hold
the asset, the colour of the line shows at once whether the price is above or below your buy price.

**In the example.** The price of 117 € lies 2.0 % above the average of the shown period, because the stock is not held. R1 at 128.7 € is the area
where two rises ended. For a US stock the chart is in US dollars; the text below its name then says "100 day chart in USD, …", and the euro values
are in the legend.

**When it can mislead.**

- The left axis is not today's change. It is the distance from your average buy price, or from the average
  price of the period for an asset you do not hold.
- The percentages next to the tags R1 and S1 are on the same axis scale. The table shows only the ratio of the two
  distances (R1/S1).
- R1 and S1 are price areas of the past. In the backtest a good ratio of the two did not lead to better
  results.
- The volume profile is only to look at: alarms, Chart Activity and the Guide do not use it.
- With a chart pattern in the picture, the triangles and T marks are hidden.
- The chart shows finished trading days; while a day runs, the price in the text can be newer
  ([special cases](#alarms-and-infos)).

<details>
<summary>Details of the chart: tags, zones, pattern, currencies, phases (beta)</summary>

- **Text above the chart:** the name of the asset (a long one is shortened with …), the time the chart shows and, when longer, the time of the zones and the volume profile,
  e.g. "100 day chart, 250 day zones and volume profile" (hourly charts in hours; the yearly chart: "250 day
  chart, zones and volume profile"). A stock quoted outside the euro also names the currency of its prices, e.g.
  "100 day chart in USD, …".
- **R1 / S1:** a light band across the chart and the volume profile. The band is the core of the zone: its
  centre ± half a normal day's range; a stronger colour means at least 2 touches. The tag stands outside the
  chart (▲/▼ = the zone is outside the visible range); left of the tag is its value on the axis scale in % (like
  A: from your average buy price). The prices are in the legend at the bottom right.
- **R2 / S2:** a thin dashed line with a lighter tag and its value in %, only when it is inside the chart.
- **Tag "A" and the legend:** left of A its deviation in % (from your average buy price, as the axis); the price
  itself is in the legend at the bottom right, next to the volume bars. The legend has the same tags A, R1, S1
  and, for an asset you hold, a grey tag "E" with your average buy price. E has no line in the chart: the price
  line turns red below it. Each entry has the price in € and the price in the own currency below it, smaller
  and in italics; a stock quoted outside the euro the other way round: first the price of its exchange, as on
  the axis, the euro value below.
- **Right axis:** a stock quoted outside the euro is drawn in the currency of its exchange, as on TradingView.
  CaSa analyses it on these prices, converted with today's rate; the euro values are in the legend.
- **T marks:** the 100-day high (T) and low (T upside down) of the fast EMA; hidden when a chart pattern is drawn.
- **Chart pattern (pink, purple in a dark chart):** the pattern line with labels and its name ("Possible double bottom" while it is
  only forming), the pattern points at the closing prices, the neckline as a dashed line as thick as the pattern
  with the label "Neckline" until the breakout (for a triple top or bottom from its lowest trough or highest peak; the line
  "Chart pattern" explains it: CaSa confirms the pattern only with a close at least half a normal day's move beyond
  it), a star at the breakout. There is no target line or tag: the patterns had no edge in the backtests.
- **Volume profile:** as on TradingView, over the same history as R1/S1 (the last 250 trading days in a daily
  chart, 450 hours in an hourly chart), shown for the prices of the chart.
- **Phases (beta, with `phases = yes` in `[beta]` of `config.ini`, daily charts):** above the chart a flat band
  with the rising, sideways and falling stretches of the shown days, each as wide as its days and in a light
  colour. The newest one can still change with the next days. The yearly chart shows them for its last 100 days. Display only
  ([configuration.md](configuration.md)).

</details>

<details>
<summary>How the volume profile is calculated</summary>

Daily charts use hourly bars (stocks from Yahoo, crypto from Binance, the pair in `assets.ini`), each day
weighted with its full daily volume (Yahoo's hourly bars miss the opening and closing auctions); hourly charts
their own bars (crypto: Binance's hourly volume, as CoinGecko's is a 24-hour sum). Without hourly bars each
day's volume is spread from its low to its high (crypto: Binance's day candles; without a Binance pair or
answer from the previous to the current price); the chart does not mark this. As many rows as the data carry
(40 to 150: a row about a third of a bar's normal range). The more strongly coloured part is the value area (70 % of the
volume).

</details>

<details>
<summary>The buttons below a pattern, if you help to train</summary>

If you take part (`config.ini` `[beta]` `patterntraining = yes`), below every chart with a pattern there
are three buttons **Pattern: clear**, **borderline** and **wrong**: your verdict on the drawn pattern keeps the
chart in the folder `pattern_labels` ([Configuration](configuration.md#pattern_labels-folder-created-automatically)),
as real judged charts for a pattern model later. Below a daily chart without a pattern (crypto too, where CaSa
does not look for one) there are two buttons, **There is a pattern** (then which one: six patterns and Cancel)
and **No pattern**. After a tap one button **Revise: <your answer>** lets you take the answer back and choose
again; the chart and its text stay the same.

</details>

### The Guide buttons

**What they are.** Below every alarm, info and `/analyse` there are one or two buttons for a second opinion from
an AI:

**🤖 Guide (File)**<br>
CaSa sends the Guide request for this asset as a text file (the same as `/ai_prompt`). You give it to an AI app such as Claude or ChatGPT. No API costs

**🤖 Guide (API)**<br>
Only with a Claude API key (the same as `/ai_api_guide`): the answer arrives in the chat, with the decision and, when there is a sensible level to watch, a plan to save, also while the advice is to wait

Both first show a [notice about AI](commands.md#what-to-know-about-ai-answers); its button sets the language of the answer (English or German).

**How to use them.** The message gives you the figures; the Guide puts them into words, with the news of the
day and your own situation. What the answer contains and what is sent to the AI:
[AI Guide](features.md#ai-guide). Not sure what an alert means? Use [Guide (File)](commands.md#ask-follow-up-questions) to ask
about it in your AI app.

**In the example.** A demo alarm has the same buttons, but a tap only explains what the button does below a real
alarm: no file is sent and no paid request is made.

**When it can mislead.** The Guide's rating is a judgement, never an instruction to buy or sell. Its answer
starts nothing: a plan or a date it proposes is saved only when you tap the button below the answer.

Other buttons can stand next to them: **Yearly chart** and **Hourly chart** below `/analyse`, buttons to record the trade below a
plan alert, and the pattern buttons if you help to train.

### Your own position and plan

**What it means.** The end of a message is about you: whether you hold the asset, how it fits your target, and
who decides.

In an alarm, in this order (each line only when it applies; in an info the reminder stands before the line
"Watched asset"):

**`Watched asset – not in your portfolio.`**<br>
When: you only watch the asset<br>
Meaning: the message is not about your money

**`Amount >1 year: …`**<br>
When: a cryptocurrency you hold<br>
Meaning: the holdings older than one year; in Germany a sale of crypto held longer than one year is tax-free. Not shown for stocks

**`Not a buy decision: no proven edge in the backtest. More information: 🤖 Guide (File or API). You decide.`**<br>
When: every alarm<br>
Meaning: the signal is no decision. Fall signals say "Not a sell decision"; infos start at "No proven edge"; Activity>6 has no direction and says "It says how unusual the day is, not where the price goes"; "Guide (File or API)" only with a Claude API key, otherwise "Guide (File)"

**`Data note: …`**<br>
When: CaSa found something in the loaded prices<br>
Meaning: what was cleaned or how old the last price is ([details](#alarms-and-infos))

**`Share / Target: 3.0 % / 5 % (about 420 € below the target)`**<br>
When: a stock or ETF with a target weight in `strategy.txt`<br>
Meaning: its share of your stocks against your target

**`Crypto Fear & Greed: …`**<br>
When: Bitcoin only<br>
Meaning: the mood of the crypto market today; context only

The Loss limit has its own last line instead of the reminder: "Your position is now more than 5 % below your buy
price (FIFO). Check your plan: stop loss, hold or buy more? Risk alarm for your own limit, not a forecast."

`/analyse`, plan alerts and date alerts add two blocks at the end when they apply (sample figures):

```
Your position
Your position: 1,150.00 € (+4.5 %) · 3.2 % of your portfolio
Loss to stop-plan -92.00 € (-8.0 %) · in a fall like the largest of 5 years: -379.50 €

Price levels
Sell-zone 125.00 € (+8.7 %, +100.00 €)
Price now 115.00 €
Buy-zone (top) 108.00 € (-6.1 %, -70.00 €)
Stop-plan 105.80 € (-8.0 %, -92.00 €)
The stop-plan is a message after the
daily close, not an order: after a
price gap the loss can be larger.
```

**How to read it.** "Your position" gives the value, the total profit or loss in percent and the share of your
portfolio, then what you would lose down to the stop of your plan and in a fall like the largest of the last
five years. "Price levels" lists the prices of your plan from the highest to the lowest around the price now,
each with its distance in % and, when you hold the asset, the change of your position in euro. Without a plan
there is no block "Price levels"; when you have a plan but do not hold the asset, the headline is "Your plan".

**In the example.** "Watched asset – not in your portfolio." A demo never shows anything from your portfolio,
your plans or your targets.

**When it can mislead.**

- The euro figures are arithmetic on your own numbers, no forecast. A real fall can be larger than the largest
  of five years.
- A stop in CaSa is a message after the daily close, not an order at your broker.
- "Share / Target" counts only what is recorded in CaSa.
- The last line is the same for every alarm that points up or down; Activity>6 and the Loss limit have their own. It does not rate this signal against others.

<details>
<summary>Share / Target and Crypto Fear & Greed in detail</summary>

**Share / Target:** for a stock or ETF with a target weight in `strategy.txt` the share against the target:
`Share / Target: 3.0 % / 5 % (about 420 € below the target)`; above it with the shares:
`Share / Target: 9.0 % / 5 % (about 840 € above the target: 4 of 9 shares)`.

**Crypto Fear & Greed:** for **Bitcoin only**, the index of the day with its source, e.g.
`Crypto Fear & Greed: 13 (Extreme Fear for 38 days, 20/12/2026; lower on 6 % of the days since 02/2018) · Source: Alternative.me`.
0 = extreme fear, 100 = extreme greed. It is the mood of the whole crypto market, about half built from
Bitcoin's own price and volume, so context only and no buy or sell signal: in the backtest of 20/12/2026 Bitcoin
did not do better after a fall of the index below 20 than on an average day. Bitcoin's `/analyse` and its plan
and date alerts show the same line (before the plan conditions). Other cryptos and stocks do not get it. If
Alternative.me does not answer, the line is left out.

**Investment Risk and Market stress:** at the end of the folded part. The market stress stands only in `/analyse`,
plan and date alerts of stocks ([features](features.md#stock-and-crypto-analysis)).

</details>

## Reading figures together

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_read.png">
  <img src="figures/knobit_read.gif" align="left" width="64" alt="">
</picture>

A message holds figures that measure different things over different time spans. They often point in different
directions. That is no error. The list shows what each one looks at:

**Chart Activity**<br>
RSI, 7-day average, 5-day move and trading volume: how unusual the day is<br>
Time span: today against the last 100 days

**Situation**<br>
The price at its support and resistance, chart patterns and single events: what is happening, and in which direction<br>
Time span: mostly the last five to ten days, price areas of 250 days

**VsSMA200 (line 1)**<br>
The long trend<br>
Time span: 200 days

**Company**<br>
The business and its valuation<br>
Time span: the last yearly accounts, the last 12 months

**Investment Risk**<br>
How far the price swung<br>
Time span: five years

**VsIndex (line 8)**<br>
The stock against its market<br>
Time span: five days

The cases below say only what follows from how CaSa computes the figures. None of them is a rule for buying or
selling, and no combination of figures was shown to predict returns.

### High Chart Activity, high Investment Risk

The two do not contradict each other, because they answer different questions. Chart Activity compares today's
chart figures with 100 days of this asset. The risk says how far its price swung over five years. That is why CaSa
never adds them up.

- Chart Activity says nothing about the usual swings of the asset. With a class of 6 or 7 the price
  moved a lot in the past, whatever today's number says.
- The risk class says nothing about the direction. A low class is no protection, and a high class no forecast
  of a fall.
- If you hold the asset, `/analyse` shows under "Your position" what a fall like the largest of the last five
  years would cost in euro. That figure is arithmetic on the past, not a limit.

### Strong company, high valuation

The line Company keeps the two apart on purpose. Quality is the position of Profit, Safety and Growth among the
large companies of the sector; valuation is the position of Price (EV/EBITDA) in the same list. A business can
rank high on quality and be expensive at the same time, as Apple in the example.

- CaSa does not weigh one against the other. The text of line 12 says only: "A high valuation needs
  growth to justify it."
- The Guide request also holds the growth the price assumes, so the Guide can judge whether that growth is
  plausible. The message itself does not.
- Both words are positions in a comparison list, and the quality figures come from the last yearly accounts.
- In CaSa's test (2023–2026) the company figures did not tell good alarms from bad ones. The studies behind
  them measure about 12 months: they describe the business, they do not time a purchase.

### Low RSI, but a continuing downtrend

A low RSI gets a green bar, because the price fell a lot lately and a rebound is possible. Line 1 can be red at the same time: the price is below a falling 200-day average. Both are true, and
they do not cancel each other.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** Taking the green bar for a turn. At an RSI of 30 or lower the message says so itself: "A rebound is
possible, but this is no forecast." In a downtrend a fall is interesting only after a bottom and a confirmed recovery.

- A high Chart Activity in a falling market is normal: a sharp fall is an unusual day too. The line Situation then
  names it, for example `No. 18 Sharp fall`.
- For a turn CaSa has its own signals, Oversold and 100-day low. They wait until the 12-day average turns up
  instead of reporting the day of the low. Even these had no proven edge in the backtest.
- The limits of 30 and 70 are customs of chart reading, not laws. An RSI can stay low while the price keeps
  falling.

### Rising price with falling volume

CaSa reads volume as the support behind a move. When the 5-day rise is strong for the last 100 days but its
volume is at the low end of its last 100 values, line 7 is red, its text says "which makes the rally less
convincing", and the sentence "In short" adds "Falling trading volume makes the rally less convincing." The same holds for the 7-day average with its volume (lines 4 and 5).

- Chart Activity does not fall because of it: the move is unusual either way. The Situation does not change
  either: a breakout is named with little volume too. Look at lines 6 and 7 together, never at line 6 alone.
- "Less convincing" is a rating by CaSa's rule, not a forecast that the rise ends.
- Volume says how much was traded, not who traded: more trading does not say whether buyers or sellers drive
  it.
- "Low" means low for this asset's last 100 values, not low in absolute terms.
- When too many volumes are missing in the loaded prices, the volume signals are off and rated neutral; a "Data
  note" then says so.

### Strong long-term trend, weak short-term momentum

Line 1 can be green (the price is above a rising 200-day average) while the lines 4 and 6 are red, because the 5-day
move is down and the 7-day average is low for the last 100 days. This is no contradiction: the trend looks at 200 days,
the lines 3 to 7 and the Situation look at the last days.

- `Situation (beta): No. 18 Sharp fall` inside an uptrend describes the last days. It does not say that the trend has ended.
- `Situation (beta): No. 17 Strong rise` inside a downtrend works the same way round.
- The signal Positive-5 only comes above the 200-day average. That filter uses the long trend; it does not make the
  signal more reliable in the backtest. Activity>6 has no such filter: it comes in every trend.

### What the example says, read together

- **Trigger and Chart Activity:** the short average has crossed the longer one, on an ordinary day: 1/15 (normal). Only
  the trading volume of the last seven days is unusual.
- **Situation:** none of the pictures CaSa knows is there, so the line names the phase: No. 25 Sideways phase.
- **In short and line 6:** the price itself hardly moved in five days.
- **Line 1:** the trend over 200 days is up although the last 100 days went sideways, but the price is closer to its average than on 95 % of the last
  100 days.
- **Line 8:** over five days Apple did 3.6 points worse than the S&P 500.
- **Company:** a strong business at a high valuation.
- **Investment Risk:** 5/7, so larger swings than the world stock market.

Taken together the message says: an ordinary day in an uptrend, on heavier trading than usual. The price moved little
and lagged its market. The company is strong but expensive, with medium-high swings.
It does not say what comes next. That is why the trigger ends with "worth a look" and the message with "You
decide."

### Limits that hold for every message

- **Everything is relative.** Bars and Chart Activity compare an asset with its own last 100 values, company bars
  with about 30 companies of its sector. "High" is high for this asset or this list.
- **Finished days.** Signals, Chart Activity and figures use the closes of finished trading days, the hourly analysis of
  cryptocurrencies hourly prices. Data from Yahoo can be a day late.
- **Information-only lines.** R1/S1, vsIndex, the company lines, the chart pattern and the volume profile
  change neither Chart Activity nor any alarm. The Situation uses the same price areas as R1/S1, but not the ratio.
- **No proven edge.** In the backtest no signal was told from chance, and "no proven edge" is not "proved
  useless" ([Do the alerts predict anything?](backtest.md)).
- **Not in the message.** News, results dates, your whole portfolio and your tax situation are not part of the
  figures. The Guide adds news and your own rules.

## Where the data come from

CaSa names the sources in small print at the bottom of each chart and table with market data. Only sources whose data are really in the picture stand there: without an answer
from Binance, for example, Binance is not named.

**Stocks, ETFs, commodities: Yahoo Finance**<br>
In the picture: `Source: Yahoo Finance`; in the message: `Market data · Yahoo Finance`

**Cryptocurrencies: CoinGecko**<br>
In the picture and, with a link, in the message: `Powered by CoinGecko`

**Volume profile and candles of cryptocurrencies: Binance**<br>
In the picture: `Volume profile: Binance (adapted), CC BY-NC-SA 4.0`; in the message: `Market data · Binance (CC BY-NC-SA 4.0)`. "Adapted" means: CaSa converts the values into euro and
works out the profile from them. CC BY-NC-SA 4.0 is the licence of these data: name the source, no commercial use, share changed versions under the same licence.

**Investment Risk: Yahoo Finance**<br>
In the message: `Risk data · Yahoo Finance`, also for a cryptocurrency, because the class needs five years of prices. For a stock both stand in one line: `Market & risk data · Yahoo Finance`

Below every chart and table stands first the link to the explanation, then, after an empty line, one source per line. The names lead to the provider, the licence to its text. The files for an AI app name the sources in the line `Data sources`. Your own entries (transactions, targets, plans) have
no source. The sample pictures on these pages show invented figures, so no source stands there.

**Before you pass a picture or a file on:** a named source is no permission. The providers' terms decide what you may publish or give to others, an AI provider included; this is not settled for every case. More on what an
AI app may do with a file: [privacy](../PRIVACY.md).

## When CaSa sends what

**Every hour**<br>
Crypto: 100-hour analysis (alarms and infos) and the plans of your cryptos; plans of stocks Monday to Friday from 08:00 until midnight

**08:00**<br>
Reminder for tomorrow's dates (`events.ini`) and quarterly results, with chart

**09:30, 17:45 and 22:30**<br>
Daily analysis of all assets with `on` in `assets.ini` and of every asset you hold (stocks Monday to Friday). 09:30: Asian stocks with the current day; 17:45: European stocks after the close of their exchanges; 22:30: US stocks after the close in New York

**19:00**<br>
Evening summary: ranking and daily profit and loss (P&L)

**Sunday 12:00**<br>
Trading result of the last 13 weeks (once a week)

**19:30**<br>
Check for a new CaSa version

The times can be changed in `config.ini` `[schedule]` (see [Configuration](configuration.md#configini)). Started
after the second analysis time (17:45), the daily analysis runs at once.

The evening summary, the weekly trading result, the monthly report and the note about a new version can each come
with sound, without sound or not at all: `/notifications` → **Reports** ([Telegram commands](commands.md#reports)).
There you can also switch on a [Strategy Guide](commands.md#strategy-guide) that comes once a month as a file.

## Alarms and infos

CaSa sends two kinds of messages. You choose for every signal, separately for stocks and crypto, whether it
comes as an alarm, as an info or not at all: in Telegram with `/smart_alert_config` or in `config.ini`
`[alerts]` (required, created automatically).

**On the phone**<br>
Alarm: rings<br>
Info: arrives without a sound (silent message)

**Trigger line**<br>
Alarm: with a direction at the end: "– worth a look", "– review your position". Only Activity>6 has none: "– look at the Situation"<br>
Info: neutral, without a direction

**Marked as important**<br>
Alarm: possible<br>
Info: never

**Alarm journal (monthly report)**<br>
Alarm: recorded, except the late note about a loss limit that has already recovered<br>
Info: not recorded

**Last line**<br>
Alarm: "Not a buy decision: …" or "Not a sell decision: …"; Activity>6: "It says how unusual the day is, …"<br>
Info: the same reminder from "No proven edge" on, in italics

Every message with a chart starts the same way: the asset in bold as "Name (TICKER)", for stocks the Lynch type
below it, then the line "Trigger: …" ([all trigger lines](#trigger)).

The defaults (alarm or info) say how loud a message is, not how good its signal is: no signal has a proven
advantage over an ordinary day (an edge, see [what the backtest found](#what-the-backtest-found)). Set each one
as you like in `/smart_alert_config`.

### The signals

"Default" is the setting for stocks; for crypto; and who gets it (`all` = every asset of the analysis,
`portfolio_only` = only assets you hold).

**Positive-5** (`positive5`)<br>
The price rose strongly over five days: the 5-day trend line (ROC5) rises above `seven_day_price_change` for the first time. Only above the 200-day average (SMA200)<br>
Default: alarm; alarm; all

**Activity>6** (`score8`)<br>
An unusual day, up or down: the first day with Chart Activity above 6. The line Situation says what is happening. Daily only<br>
Default: info; alarm; all

**Oversold, turning up** (`oversold`)<br>
After a strong sell-off the 12-day average turns up. Daily only<br>
Default: alarm; off; all

**Short-term trend down** (`cross_ema_sell`)<br>
The fast average of 12 days crosses the slow one of 26 days downwards. Daily only, only for assets you hold<br>
Default: alarm; alarm; portfolio_only

**Loss limit** (`loss_limit`)<br>
The total P&L (profit and loss) of a position you hold falls below your limit `total_loss_limit`, e.g. −5 %. A risk alarm for your own limit, not a forecast<br>
Default: alarm; alarm; portfolio_only

**Short-term trend up** (`cross_ema_buy`)<br>
The fast average (12) crosses the slow one (26) upwards. Daily only<br>
Default: info; info; all

**Sharp drop** – Negative-5 (`negative5`)<br>
The 5-day trend line falls more than `seven_day_price_change` (first value below it)<br>
Default: info; info; portfolio_only

**100-day high, turning down** (`high100`)<br>
After the highest closing price of the last 100 days the 12-day average turns down. Daily only<br>
Default: info; alarm; portfolio_only

**100-day low, turning up** (`low100`)<br>
After the lowest closing price of the last 100 days the 12-day average turns up. Daily only<br>
Default: info; info; all

**Pattern breakout up / down** (`pattern_up` / `pattern_down`)<br>
A clear close through the neckline of a chart pattern. Only in daily charts of stocks, ETFs and commodities<br>
Default: info; info; all / info; info; portfolio_only

Oversold, 100-day low and 100-day high wait for the turn: the message comes when the 12-day average (the fast
EMA of the chart) turns, not on the day of the extreme while the price may still keep falling or rising.

<details>
<summary>The exact rule of each signal</summary>

- **Positive-5:** ROC5 is the change of a straight line fitted through the last 5 closes, not the price change.
  The signal comes on the first value above `seven_day_price_change`, and only above the 200-day average.
- **Activity>6:** the first day on which Chart Activity (0 to 15) is above 6. Daily only, on days up and down, no SMA200
  filter, never marked as important. The Situation plays no part: it stands in the message so that you can judge the
  day. On a second such day in a row no message comes. About seven messages a year per asset.
- **Oversold, turning up:** a strong sell-off is a day with Chart Activity above 6 whose figures (RSI, 7-day average, 5-day
  move) point down, within the last 10 days; then the 12-day average turns up. Daily only, no SMA200 filter, never marked
  as important.
- **Short-term trend down / up:** the averages are EMAs (EMA 12 and EMA 26): averages that weight recent days more.
- **Loss limit:** the total P&L is the value of the position against its buy price with the oldest buy sold
  first (FIFO), dividends included. `total_loss_limit` is in `[alertsconfig]` of `config.ini`. The alarm uses
  the current price and comes on the day the P&L crosses the limit, and again after a recovery above it. Daily
  only.
  - **CaSa was off or had no prices?** The next daily analysis checks the closes since the last check, up to 7 days back, with
    the units you held on each day. Still below the limit: the alarm names the day it was crossed. Recovered: one late note
    with the lowest and the current P&L. Nothing crossed: no message.
  - **Off for longer?** One message names the days that stay unchecked. A loss that is over the limit today is reported all
    the same.
  - **First check of a position:** only the loss of today counts, never the past.
- **100-day high / low:** the extreme must be within the last 10 days.
- **Pattern breakout:** the patterns are Double and Triple Bottom and Top and (Inverse) Head and Shoulders. The
  neckline is the line the price must break to complete the pattern. A breakout counts with a close at least
  half an average daily range between high and low (0.5 ATR) beyond it, within 20 days after the pattern;
  weaker or later breakouts are not reported. Only clear patterns count: closing prices, turning points after a
  move back of 2 average daily ranges, peaks (and the two troughs of a triple) within 3 % of each other and
  within 0.3 times the pattern's height, about a month apart, a height of 3 daily ranges, a head more than 3 %
  beyond the shoulders, a trend before the pattern. Crypto and hourly charts are not searched (in blind checks
  their patterns were mostly unclear), so the crypto setting has no effect.
- **Marked as important:** an alarm is marked as important when the chart figures point clearly the same way:
  Chart Activity above 6, and the figures point up for a rise signal or down for a fall signal. Activity>6, Oversold, Short-term trend up, Negative-5,
  100-day high, 100-day low and pattern breakouts are never marked.

</details>

**Who gets a signal.** By default CaSa sends rise signals for every asset with `on` in `assets.ini`, also for
assets you only watch (marked in the message), and most fall signals only for assets you hold. You can change
this per signal: the third value in `config.ini` `[alerts]` is `all` or `portfolio_only` (the line "Default"
above; `/smart_alert_config`). Short-term trend down and the Loss limit need your position and always come only for
assets you hold. The trigger line of an info stays neutral (no buy or sell).

**Finished trading days.** Signals, Chart Activity and figures are calculated from the closes of finished trading days.
Only the hourly analysis of cryptocurrencies uses hourly prices; Positive-5 and Negative-5 can come from it.
While a trading day runs (a stock during the trading hours of its exchange and 15 minutes after the close,
crypto until 00:00 UTC) its price is not a close yet: such a signal comes with the first daily analysis after
the close.

<details>
<summary>Special cases: a running trading day, days without trading</summary>

Without trading hours from Yahoo, today's price counts as not finished. The Loss limit and the sell zone of a
plan are price alarms: they use the current price and say `Intraday` while the day runs
(`Trigger: Intraday: total P&L -6.0 % < -5 % (100d) – review your position`,
`Trigger: Intraday: price 121.00 € ≥ sell-zone 120.00 €`). A message during a running day has below the trigger
the line `Figures on the close of Thu 17/12/2026 · price now 71.20 € (+0.8 %, intraday 15:02)`; the value of
your position and the daily P&L use the current price. Days that Yahoo fills without trading (open = high = low
= close = the close before, volume 0, e.g. exchange holidays) are left out; the log names them once.

</details>

**Data note.** Before any calculation CaSa checks the loaded prices and says what it found in one italic line,
e.g. `Data note: 1 doubled day merged (the last value counts).`

<details>
<summary>What is checked and what follows from it</summary>

The checks: rows in date order, one row per day (Yahoo sometimes gives the last day twice while the exchange
trades; the last value counts), no rows from the future, a daily high and low around the day's open and close
(a missing or implausible one, e.g. a high of three times the close, is replaced by open and close for that day
only, so the zones and the average daily range keep all other days), the volume (a missing volume stays
unknown; with more than 4 of the last 20 values missing or 0 the volume signals are off and rated neutral in
Chart Activity) and the age of the last price. All findings stand in one italic line, e.g.
`Data note: 1 doubled day merged (the last value counts).` – at the end of an alarm, below the trigger of
`/analyse` and plan alerts, in the Guide request and in `/status`. A last price more than 5 working days old is
named; more than 10 working days (crypto: 2 days) sends no alarms and no Guide request for it, while the chart,
the value of your position and the summary stay:
`Data note: last price of 03/12/2026, 12 working days old - no alarms and no AI request today.` Indices and
exchange rates have no volume: no note for them.

</details>

<details>
<summary>Other things about messages</summary>

- The figure descriptions are collapsed (tap the quote to open them); the lines of the head, the sentence "In short" and
  the table stay visible.
- Wrong or incomplete input (e.g. an unknown name in `/analyse`, `/transactions` with an unknown asset) is
  answered with buttons to choose from instead of only the format.
- The same alarm of the day is not sent a second time, also after a restart ([features](features.md#smart-alerts)).

</details>

### What the backtest found

**Backtest of 12/2026** (a test on past prices; all alarms and infos except chart patterns and Loss limit, day
by day as CaSa sees them, stocks of `assets.ini`, a neutral group of stocks and crypto, after 20 and 60 days,
after costs): **no signal had a proven edge.** A signal is a reason to look at an asset, never a decision. Every
alarm (except the Loss limit and Activity>6, which have their own line) therefore ends with "Not a buy decision: no proven edge in
the backtest. More information: 🤖 Guide (File or API). You decide."

The figures per signal, 60 trading days after it:

| Signal (expected direction) | Neutral group of large stocks: excess (t) | Watched stocks: excess (t) |
|---|---|---|
| Positive-5 (rise) | −0.1 (−0.1) | +0.3 (0.1) |
| Activity>6 (rise) | −1.5 (−1.7) | +1.8 (1.3) |
| Oversold (rise) | −0.2 (−0.2) | −1.0 (−0.8) |
| 100-day low (rise) | +1.4 (1.4) | +0.8 (0.6) |
| Short-term trend up (rise) | −1.5 (−1.8) | −2.1 (−1.9) |
| Short-term trend down (fall) | −0.3 (−0.4) | +1.1 (1.0) |
| Negative-5 (fall) | −1.2 (−0.9) | +2.0 (1.1) |
| 100-day high (fall) | +0.7 (0.9) | +0.2 (0.1) |

**What the columns mean.** The test looked 60 trading days after the signal, bought at the next open, after
costs. "Excess" = points more than an average day of the same stock in the same years; for a sell signal a fall
counts as plus; cases that overlap count once. t = how far the excess is from zero in units of its uncertainty,
with the overlap of neighbouring weeks. Below about 2 it is not told from chance, and CaSa's rule asks for far
more because many signals were tried.

How to read it:

- **No signal is told from chance.** The largest value, Short-term trend up, points the wrong way: after it the price
  did slightly worse than on an average day.
- **Activity>6 was tested in its earlier form:** upward days above the 200-day average only. Today it comes on days up
  and down. It names no direction, so there is no expected rise or fall to test.
- **"No proven edge" is not "proved useless".** With ten years of prices the test could only have seen an edge
  of roughly 2 to 6 points in 60 days. A smaller one – and research finds none for signals of this kind on large
  stocks since the 1980s (Sullivan, Timmermann & White 1999; Bajgrowicz & Scaillet 2012) – stays invisible
  either way.
- **The 100-day low** looks best, but compared with the other stocks bought on the same day nothing is left
  (+0.3): it marks days after a sell-off of the whole market, in a list of companies that are large today.
- **Crypto:** too few cases that do not overlap – no conclusion.
- **Chart patterns** (126 stocks and ETFs, 9 years, test of 12/12/2026): no advantage, slightly worse than an
  average day after 60 days. That fits Lo, Mamaysky & Wang (2000), who found only tiny effects of ten classic
  patterns in 35 years of US prices.

So a signal tells you what happened in the chart and that it may be worth a look. It does not tell you what
comes next. The whole story with the research behind it and the full references:
[Do the alerts predict anything?](backtest.md) Method, rules and every test: [backtesting.md](dev/backtesting.md).

## Evening summary (19:00)

Two pictures come one after the other: your daily P&L first, without a sound, then the Daily Watchlist Screening. Below the second one stand "Data as of …", the link to the explanation, the [data sources](#where-the-data-come-from)
and the button [Alarm Journal](#the-button-alarm-journal). The values come from the last daily analysis.

### The button Alarm Journal

**📔 Alarm Journal (3 new)** says how many alarms came since the last evening message. Without a new one the number is left out. A tap
sends them as a table in a new message, the newest first. An example with invented assets:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dark/figures/alarm_journal.png">
  <img src="figures/alarm_journal.png" width="480" alt="Alarm Journal with three alarms: name and kind of alarm, what triggered it, the price at the alarm, day and time of sending. The oldest one has no trigger and no time">
</picture>

- **Each alarm has its own line**, also when one asset had several. Infos are not in the journal, so they do not count here
- **Name:** the asset, below it the kind of alarm. `hourly`: the alarm came from the hourly analysis
- **Trigger:** what set off the alarm, in the words of its message. For the Loss limit this is your profit or loss in percent at that time and your
  limit. It also stands there when **Privacy** hides the amounts: it is a percentage, no amount
- **Price at alarm:** the price in euro at the alarm, not the price of now. Most alarms look at the close of the last finished trading day, so an
  alarm of this morning shows the close of the day before
- **Sent:** the day and the time CaSa recorded the alarm, right after handing its message to Telegram
- **Alarms of version 0.1.48b2 and before** have a `–` as their trigger and no time: CaSa did not store the trigger and the day of sending then. Their
  day is the day of the price
- **Show all** shows the last 50 alarms, ten on a page. **Newer** and **Older** turn the pages, **Back** leads to the new ones
- **What counts as new:** the alarms after the last evening message that reached Telegram. When a message does not arrive, its alarms
  count again the next evening. The first time it is the last 24 hours
- An old button still shows the alarms of its own evening. What became of your alarms later stands in the [monthly report](configuration.md#alarm_journalcsv-created-automatically)

### Your daily P&L

The profit and loss of each position you hold, with a total row. The animation explains it step by step (one minute, then it starts again):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/daily_pnl.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/daily_pnl.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/daily_pnl.gif">
    <img src="figures/daily_pnl.gif" width="480" alt="Animation How to read My Daily P&amp;L, seven steps with invented figures: one row per position, Share and Target, Status, P&amp;L 1D, the dash, Total P&amp;L, the total row">
  </picture>
</p>

<details>
<summary>The seven steps as text</summary>

1. **One row per position.** What you hold: stocks and ETFs with the largest share first, then crypto. The last row adds everything up.
2. **Share and Target.** Share is the part of your stocks and ETFs. Target is the weight you set yourself. Crypto does not count here: a dash.
3. **Status.** Example Software has 30% and its target is 40%: BELOW. It names the difference and is no order to buy or sell.
4. **P&L 1D.** What the position gained or lost today, in euro and in percent. Example Software is up 2.04%, Bitcoin down 1.96%.
5. **The dash.** There is no price of today yet, for example at the weekend or on a holiday. 0.00 € would mean: the price has not moved.
6. **Total P&L.** Your gain or loss since you bought, with estimated dividends. Example Software is up today and still down 7.69%.
7. **The total row.** 1D: 3 of 4 means: today counts three of your four positions, one has no price of today yet. Total P&L counts all four.

</details>

**Some columns in detail**

**Share**<br>
The share of each stock and ETF in your stocks, orange when the status is `BELOW`; `–` for crypto (not part of your stocks)

**Target**<br>
Your target weight for it (`strategy.txt`), `–` without one

**Status**<br>
Where the share stands against your target: `BELOW`, `ABOVE`, or `ON TARGET` within half a percentage point; `–` without a target. With a target of 99% (a single ETF), 100% also counts as on target. It only names the difference to the target you set yourself. It is not a signal, no order to buy or sell, and says nothing about the price. A share above the target also falls when you buy other assets

**P&L 1D in %**<br>
The change of the position today (same sign as the €)

The rows are sorted by share (largest first), crypto after the stocks by value.

<details>
<summary>Details: sales, dividends, days without stock analysis</summary>

- An asset you sold after the last daily analysis (entered in `transactions.csv`) is left out of the daily P&L
  at once, also with `/portfolio`.
- Below the image stand only the time of the data, the link to the explanation and the data sources.
- The total P&L includes the dividends (estimated from Yahoo: dividend per share × your shares before the ex-date,
  before tax, last two years).
- A position you do not hold (only a target weight) shows `–` for P&L 1D and Total P&L.
- `–` as P&L 1D means: there is no price of today yet. `0.00 €` means: the price has not moved. You see `–` at the weekend, on a
  holiday of the exchange, for a US stock before New York opens and after a failed analysis. A coin counts from midnight UTC.
- The total row adds up only the P&L 1D that is there, and its % belongs to these positions alone. `1D: 1 of 3` below "Total" says
  how many they are. When there is none, the total shows `–` too.
- When the analysis of a position fails, it stays in the table with its last known value; its time stands below the image. A position
  that never had a result shows `–` as value. If it is a stock, an ETF or a commodity, no share is shown then, and the portfolio value names how many positions are in it.
- At the weekend the stocks keep the values of the last stock analysis. The line "Data as of" then names both times; the table of the evening
  then shows only crypto (`/screening` shows the stocks too, with their date).

</details>

<a name="daily-screening"></a>

### Daily Watchlist Screening

One table for crypto and stocks together: the assets that are on in your [Watchlist](commands.md#smart_alert) and everything you hold, the type (Stock, ETF, Crypto) below each
name; on days without stock analysis only crypto. An asset whose analysis failed stays in the table with `–`. `/screening` shows this table at any time, with the title Portfolio & Watchlist;
the button **Other Assets** below it shows all other assets of your list ([Telegram commands](commands.md#screening)).

The animation explains the table column by column (a good minute, then it starts again):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/daily_screening.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/daily_screening.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/daily_screening.gif">
    <img src="figures/daily_screening.gif" width="480" alt="Animation How to read the Daily Watchlist Screening, nine steps with invented figures: one row per asset, the dot for what you own, price and 30 days, ratings, today and seven days, Chart Activity, alerts in seven days, Situation, putting it together">
  </picture>
</p>

<details>
<summary>The nine steps as text</summary>

1. **One row per asset.** Every evening you see all assets CaSa watches: stocks by sector, then ETFs, commodities, crypto. (At the weekend only crypto.)
2. **The dot: you own it.** Red: more than 2% below what you paid. Green: more than 2% above. Yellow: in between. No dot: you do not hold it.
3. **Price and 30 days.** The price in the currency of its exchange, crypto in euro, and its last 30 closes. Every line has its own scale: compare the shape, not the height.
4. **Ratings.** Lines of the analysis with a green, yellow and red bar. Example Chips has 3, 2 and 7. It is no score and no advice.
5. **Today and seven days.** Example Software rose 1.24% today but is down 3.1% over seven days. One good day does not make a good week.
6. **Chart Activity.** 12 of 15 is a very unusual day for this stock. The number has no direction: here the price fell 5.8%.
7. **Alerts in seven days.** How many alarms this asset had in the last seven days, without infos. More is neither better nor worse: the message says what happened.
8. **Situation.** What has just happened in the chart, with a number to look up. It describes the past, it is no forecast.
9. **Putting it together.** Up today, down for the week, still a loss for you: each column answers another question. None says buy or sell.

</details>

**Every column in detail**

- **Dot before the name**: you hold this asset. Its colour shows your total profit or loss with dividends: green above
  +2 %, red below −2 %, yellow in between, grey when the profit is not known at the moment. A red dot next to a green
  change of the day means: up today, but still a loss since you bought. A buy or sale counts at once. The key stands at
  the bottom of the picture
- **Groups**: the sectors of the stocks by name, then ETFs, commodities and crypto. `Sector unknown` holds stocks without
  a sector at Yahoo. With one group only there is no heading
- **Order inside a group**: today's change, the largest gain first. It says nothing about which asset is the better one
- **Price**: the current price in the currency of the exchange, for example `318.40 $`, as in the chart. Stocks traded in euro and
  crypto stand in euro. Right after the update to this version all prices are in euro until the next daily analysis
- **Ratings**, the three small numbers below the price: how many lines of the [analysis](commands.md#analyse) have a green, a yellow and a red [bar](glossary.md#ratings).
  Example: `7 · 3 · 2` means seven lines rated green, three yellow and two red. The key at the bottom calls them Positive, Neutral and Negative.
  - A line without a bar does not count (`no data`, `no R1`). A stock has up to twelve lines; an ETF or a cryptocurrency has fewer, because it has no yearly accounts.
    Compare the three numbers of one asset with each other, not one asset with another.
  - They are no score, no recommendation and no forecast: the lines measure different things, some of them nearly the same one, and an alert does not depend on them. No backtest
    has tested the three numbers. They say where a look at `/analyse` is worth it.
  - They come from the last daily analysis, on finished trading days; the price above them can be newer. Without a price, and right after the update until the next daily analysis, the line stays empty
- **30 days**: the closes of the last 30 days as a small line, today as a dot. Each line has its own scale: it shows form and
  direction, the heights of two lines cannot be compared. After an update the lines come with the next daily analysis
- **P&L 1D**: today's change of this price in %. My Daily P&L shows the change of your money in euro: for a stock in dollars the
  two can differ by the change of the exchange rate. Example: the stock rises 1 % in dollars and the dollar loses 1 % against the
  euro, so it says +1 % here and about 0 % there. `–` when there is no price of today yet, for example on a holiday of the exchange
- **7D**: change of the straight line that fits the last 7 closing prices best, in %; the price itself can have changed by more or less
- **Chart Activity**: the number of the line [Chart Activity](#chart-activity), blue from 4 and bold from 7, up or down; `–`
  when not available. Each row is measured against its own last 100 days, so the numbers do not rank the assets
- **Alerts 7D**: the number of alarms of this asset on the last seven calendar days, today included. Infos do not count; the
  same alarm counts once a day (for crypto once each for the daily and the hourly analysis). Example: Activity > 6 on Monday and Oversold on Thursday make 2. It comes from the [alarm journal](configuration.md#alarm_journalcsv-created-automatically).
  `0` means none, `–` that the journal could not be read. The number has no direction and is no rating, and assets whose price
  moves a lot often have more alarms
- **Below the name**: the type and the [Situation](#situation) with its number, for example `Stock · No. 9 Breakout`:
  blue for up, orange for down, grey for still open or sideways. Without one the phase stands there. A percentage
  is an early stage: `Stock · No. 1 Double bottom 60%`

### Trading result of the last 13 weeks

Once a week (Sunday 12:00, `config.ini` `[schedule]` `trading_result`) and with `/portfolio`: your profit or
loss from sales, week by week (from `transactions.csv`, FIFO: the oldest buy counts as sold first).

The animation explains the picture step by step (one minute, then it starts again):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/trading_result.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/trading_result.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/trading_result.gif">
    <img src="figures/trading_result.gif" width="480" alt="Animation How to read the trading result, six steps with invented figures: the whole picture, one bar per week, several sales in one week, the column Now, the three figures, putting it together">
  </picture>
</p>

<details>
<summary>The six steps as text</summary>

1. **Your trading at a glance.** What your sales brought in the last 13 weeks, and what your open positions would bring today.
2. **One bar per week.** The result of sales and dividends: a gain points up, a loss down. The date is the Monday. No bar: nothing was realised.
3. **Several sales in one week.** In the week of 09/11 two sales won 210 € and one lost 30 €. The lines split the bar, +180 is the sum.
4. **The column Now.** Your open positions if sold today, one part per asset. It counts since you bought them, not only these 13 weeks.
5. **The three figures.** Realised is the sum of the bars, Unrealised is the column Now. The sign ≈ means: it rests on the latest prices.
6. **Putting it together.** Of the total of 548 € only 338 € are realised. The other 210 € can still change every day. It is no forecast.

</details>

**In detail**

- **Three figures on top**: *Realised* is the sum of the bars of these 13 weeks. *Unrealised* is the profit or
  loss of your open positions if sold today, counted since their buys (not only these 13 weeks). *Total* is the
  sum of both. `≈` marks a figure that rests on today's prices and is not final
- **Bars**: one bar per week (Monday to Sunday, the date is the Monday; every second week has its date); full
  colour = realised from sales and dividends (green gain, red loss), the white lines split the bar into the
  single sales; the number at the bar is the sum of the week
- **Column "Now"**, light with a dashed border, apart from the weeks: your open positions if sold today, one part
  per asset, gains upwards and losses downwards
- **Text below the chart**: the block **Details**, folded (tap to open), like the profit and loss statement of a
  company. Opened it reads (example):

```
Realised (sales)
Gains · 2 sales: +250.00
Losses · 1 sale: −40.00
Fees (buy + sale): −30.00
Net result: +180.00
Capital was tied up: 4,000
Return: +4.5%

Unrealised (if sold today)
In profit · 2 assets: +300.00
In loss · 1 asset: −120.00
Fees (buy): −30.00
Net result: +150.00
Capital tied up: 10,000
Return: +1.5%

Total
Fees: −60.00
Net result: +330.00
Return: +2.4%
```

  With dividends in these weeks a block "Dividends (before tax)" stands before the total.

<details>
<summary>How fees, capital and return are counted</summary>

Gains and losses are before fees (quantity × price of your statement); the fees are listed on their own and are
part of the net result. A sale carries its sale fee and the buy fee of the sold units (FIFO, also of buys older
than 13 weeks); open positions carry their buy fees, the fee of a later sale is not known yet. "Capital was
tied up" is what you paid for the sold units, "Capital tied up" what is in your open positions now; the return
is the net result on it. The total return refers to both together (money used again after a sale counts
twice). Rows without a price in `transactions.csv` have an unknown fee (noted below the text), assets without a
price in the daily analysis are listed there too.

</details>

**Next:** [Glossary: what each figure means and how it is calculated](glossary.md)
