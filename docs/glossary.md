# Glossary: the terms in CaSa's messages

[← back to the README](../readme.md)

**In short:** every short name that appears in a message, in plain words. Each entry says what the term means and
what it does not mean, and links to the page with the details.

- The first lines: [Lynch type](#lynch-type) · [Trigger](#trigger) · [100d and 100h](#100d-and-100h) ·
  [Score > 8](#score--8)
- The two scores: [Price score](#price-score) · [Investment risk](#investment-risk)
- The figure list: [vsSMA200](#vssma200) · [R1/S1](#r1s1) · [RSI14](#rsi14) · [SMA7 and VMA7](#sma7-and-vma7) ·
  [ROC5 and VROC5](#roc5-and-vroc5) · [vsIndex](#vsindex) · [Profit, Safety, Price, Growth](#profit-safety-price-growth)
  · [The bars](#the-bars)
- Your own position: [FIFO](#fifo) · [P&L](#pl) · [Loss limit](#loss-limit) ·
  [Buy zone, sell zone, stop](#buy-zone-sell-zone-stop)
- The tests: [Backtest](#backtest) · [Edge](#edge)

## The first lines

### Lynch type

Example: `Lynch type: stalwart`. The investor Peter Lynch sorted stocks into six kinds, because each kind is judged
differently. CaSa makes a rough guess from the yearly accounts:

| Type | What CaSa looks at |
|---|---|
| turnaround | a loss now, a profit expected for next year |
| cyclical | a business that rises and falls with the economy: raw materials, energy, chips, cars, machines, chemicals, building, travel |
| asset play | priced below its book value (what the company owns minus what it owes) |
| fast grower | revenue grew 20 % or more last year |
| stalwart | a large company (over 50 billion €) with revenue growth of 5 % or more |
| slow grower | revenue grew less than 5 % last year |

It is a label, not a rating: no type is better than another. The line is left out for ETFs, crypto and when the
type is unclear. More: [alerts](alerts.md).

### Trigger

Example: `Trigger: Several chart figures turned strong, price above the 200-day average (100d) – worth a look`. The trigger says what happened in the chart and caused the
message. The words at the end say what the signal asks of you: "worth a look" after a rise signal, "review your
position" after a fall signal for an asset you hold, "a warning" for one you only watch. It is never advice to buy
or sell. All triggers: [alerts](alerts.md).

### 100d and 100h

The time span of the analysis. `100d` is the daily analysis: the last 100 finished trading days. `100h` is the
hourly analysis of cryptocurrencies: the last 100 hours. `Manual request (100d)` means you asked for the analysis
yourself with `/analyse`.

### Score > 8

The name of a signal in the settings and in the tables. In a message its trigger line says it in words: "Several
chart figures turned strong, price above the 200-day average". Behind it is CaSa's internal score: it runs from
−18 to +18, adds up the figures 3 to 7 of the list (RSI, 7-day average, momentum, volume) and rose above 8 for the
first time. A message never shows this number; the [price score](#price-score) from 1 to 10 says how today's
internal score ranks among the last 100 days. In the
[backtest](#backtest) this signal had no proven [edge](#edge). More: [alerts](alerts.md).

## The two scores

### Price score

Example: `Price score 3/10 (weak)`. It compares today's chart with the last 100 days of the same asset (hourly analysis:
the last 100 hours). 10 means: today's rating is among the strongest 10 % of this period. The word says how to read
the number: weak (1–3), medium (4–7), strong (8–10). Only the figures 3 to 7 count for it.

| Figure | Range | A high number means |
|---|---|---|
| Price score | 1 to 10 | today's chart is strong compared with the last 100 days |
| Investment risk | 1 to 7 | the price moved a lot over five years |

A trend that is up with a weak score is no contradiction: the trend looks at 200 days, the score at the last
days. The message says so in one sentence when it happens.

What it does not mean: a score of 9/10 is not a 90 % chance that the price rises. It says nothing about the company
and is no forecast. More: [alerts](alerts.md).

### Investment risk

Example: `Investment risk 6 of 7 (high)`. How much the price of the asset moved over the last five years: 1 is the
lowest class, 7 the highest. It is CaSa's own estimate from past prices, not the official risk class of a product,
and a future loss can be larger. Price score and investment risk stand side by side and are not added up: one rates
today's chart, the other the swings of five years. More: [features](features.md).

## The figure list

Each line has a number. The sentences above the list name these numbers in brackets.

### vsSMA200

How far the price is above or below its 200-day average, in percent. The 200-day average (SMA200, "simple moving
average") is the mean of the last 200 daily closes and a common measure of the long trend. CaSa calls the trend
"up" only when the price is above a rising average, and "down" only below a falling one.

### R1/S1

Example: `1.2:1`. R1 is the nearest resistance (a price area above, where rises stopped before), S1 the nearest
support (a price area below, where falls stopped before). The figure compares the room up to R1 with the room down
to S1: `2.0:1` means twice as much room up as down. It is information only: in the backtest a "good" ratio did not
lead to better results.

### RSI14

The Relative Strength Index over 14 days, from 0 to 100: how strongly the price rose compared with how it fell.
Above 70 an asset is usually called overbought (a pull-back is possible), below 30 oversold (a rebound is possible).
These are customs of chart reading, not laws.

### SMA7 and VMA7

The 7-day averages of the price (SMA7) and of the trading volume (VMA7). The bar shows where today's value stands
within the last 100 days. Heavy volume makes a move more convincing, light volume less.

### ROC5 and VROC5

The change over five days ("rate of change"): ROC5 for the price, VROC5 for the trading volume. Both are the change
of a trend line, a straight line fitted through the last five values, so they can differ from the plain price
change, which the sentence gives in brackets. Rising price with falling volume is called less convincing.

### vsIndex

Stocks only: the change of the stock over five days minus that of its index (e.g. the S&P 500 or the DAX).
`+7.9%` means the stock did 7.9 points better than the index.

### Profit, Safety, Price, Growth

Stocks only, from the yearly accounts. The bars of Profit, Price and Growth compare the stock with large companies
of the same sector; Safety has fixed limits:

| Line | What it is |
|---|---|
| Profit | gross profit divided by everything the company owns (total assets) |
| Safety | the Altman Z''-score, an estimate of the insolvency risk: safe above 2.6, risk below 1.1 |
| Price | the valuation: company value divided by operating profit (EV/EBITDA); "loss" when there is an operating loss |
| Growth | revenue growth of the last year |

### The bars

Example: `🟩🟩🟩🟩⬜️ >77%`. The squares and the percentage show where today's value stands within the last 100
values: `>77%` means higher than on 77 % of them. The colour says what it means for the asset: green good, yellow
neutral, red bad. Details per line: [alerts](alerts.md).

## Your own position

### FIFO

"First in, first out": when you sell a part of a position, CaSa counts the oldest buy as sold first. That decides
which buy price a sale is compared with, and so your profit or loss. CaSa reads your buys and sales from
`transactions.csv`. More: [configuration](configuration.md).

### P&L

Profit and loss: what your position is worth now compared with what you paid for it (by [FIFO](#fifo), dividends
included), in euro or percent.

### Loss limit

A percentage you set in `config.ini` (`total_loss_limit`, e.g. −5). When the loss of a position you hold crosses
it, CaSa sends an alarm. It is a message; nothing is sold.

### Buy zone, sell zone, stop

The three prices of your own plan for an asset (`/plan_alert`):

| What CaSa watches | When you get a message |
|---|---|
| Buy zone | After the price was in your buy zone: a daily close above it again with a rising 12-day average ("Turn up"). The buy zone itself sends no message |
| Sell zone | When the hourly check finds the price at or above your sell zone (for an asset you hold) |
| Stop of your plan | After a daily close below your stop; the plan ends |
| Loss limit | When the loss of a position you hold crosses the percentage you set, in the daily analysis |

More: [configuration](configuration.md).

## The tests

### Backtest

A test of a signal on past prices: what happened after every day on which the signal would have come? CaSa's
signals were tested on ten years of prices. More: [Do the alerts predict anything?](backtest.md)

### Edge

A proven advantage: after the signal the price does measurably better (or worse) than after an ordinary day, by
more than chance can explain. "No proven edge" means the tests could not show such an advantage. It does not prove
that there is none: a small effect can be too small for these tests to see.
