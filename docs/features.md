# Features

[← Back to the README](../readme.md)

## What can CaSa do for you?

CaSa watches the stocks, ETFs, commodities and cryptocurrencies you list. When something changes, it sends you a
message in Telegram with a chart and a short explanation. In the same chat you record your buys, keep your plans
and dates, and can ask an AI for a second opinion.

CaSa gives notices, not advice. It cannot buy or sell, and no alert is a forecast: you decide.

| I want to … | Feature |
|---|---|
| hear when something changes, without watching prices | [Smart alerts](#smart-alerts) |
| understand how an investment is doing | [Stock and crypto analysis](#stock-and-crypto-analysis) |
| see the price history at a glance | [Charts](#charts) |
| know what my investments are worth | [Portfolio](#portfolio) |
| stick to my own rules | [Investment planning](#investment-planning) |
| get a second opinion in plain words | [AI Guide](#ai-guide) |
| learn the terms and how to read a price move | [Learn along the way](#learn-along-the-way) |
| not miss quarterly results or my own dates | [Events and reminders](#events-and-reminders) |
| let it run without looking after it | [Monitoring and reliability](#monitoring-and-reliability) |
| know where my data goes and what CaSa cannot do | [Privacy and limitations](#privacy-and-limitations) |

New to the short names in the messages? The [glossary](glossary.md) explains each one, and the [FAQ](faq.md) is
the shortest start.

---

## Smart alerts

*Know when something changes.*

CaSa analyses your assets by itself: cryptocurrencies every hour, everything once after the close in Asia, Europe
and the USA. When one of ten signals appears, you get a message. You do not have to open a chart.

**What you get from it:** you look at an investment when there is a reason, not all day.

| You can | How |
|---|---|
| choose the assets CaSa watches | `/smart_alert` |
| set each signal to alarm, info or off | `/smart_alert_config` |
| get fall signals only for assets you hold | the same menu, per signal |
| see a sample alert | `/demo` |

An **alarm** rings on your phone, an **info** arrives silently. The same alarm is never sent twice in a row.

Every alarm that points up or down ends with the same honest line: *"Not a buy decision: no proven edge in the backtest."* In the
test on ten years of prices no signal had a proven advantage over an ordinary day; for cryptocurrencies there were too few cases
to tell ([the backtest](backtest.md)). An alert tells you that something happened, not what to do.

<details>
<summary>The ten signals and their rules</summary>

- The signals: Positive-5, Activity>6, Oversold, Cross-EMA Buy, Cross-EMA Sell, Negative-5, 100-day high, 100-day
  low, pattern breakout and Loss limit. What each one means and how it did in the backtest:
  [Alarms and infos](alerts.md#alarms-and-infos).
- Each signal is set separately for stocks and for crypto, in `/smart_alert_config` or in `config.ini`
  `[alerts]`. Who gets it is `all` or `portfolio_only`: by default rise signals also come for assets you only
  watch, most fall signals only for assets you hold.
- Signals of the daily analysis use finished trading days only (crypto: the close at 00:00 UTC). For cryptocurrencies
  Positive-5 and Negative-5 also come from the hourly analysis, with hourly prices. The loss limit and the sell zone of a
  plan use the current price and say "Intraday" while the day runs.
- Trend filter: Positive-5 only comes above the 200-day average (in the hourly analysis the 200-hour average). Oversold, 100-day low and 100-day high report when the
  12-day average turns.
- Activity>6 comes on unusual days up and down. It asks only for the number; the line Situation tells you what is
  happening, so that you can judge the day.
- Infos end with the same reminder without the words "buy" or "sell".
- The times of the analysis (default 09:30, 17:45 and 22:30) are in `config.ini` `[schedule]`:
  [When CaSa sends what](alerts.md#when-casa-sends-what).

</details>

---

## Stock and crypto analysis

*Understand your investments.*

Every message, and `/analyse` for one asset at any time, shows the same short picture. A plain first sentence
("In short: …") comes first, then a few lines and a table of figures. Each figure has a bar: full and green is good, half and yellow neutral,
almost empty and red bad.

**Chart Activity** (0 to 15)<br>
How unusual today's chart is, compared with the asset's own last 100 days. 0 is a normal day, 15 a very unusual one. The number has no direction: a strong rise and a sharp fall can both show 12

**Situation**<br>
What is happening, with a fixed number: for example "No. 9 Breakout". The folded part of the message explains it: the figures, the first day, the phase of the price and a chart pattern. Shapes announce themselves with a percentage: "No. 1 Potential double bottom (60%)". On most days only the phase stands there, for example "No. 25 Sideways phase". It describes the day and is no forecast (beta, [all 31 numbers](situations.md))

**Company** (stocks)<br>
Two words: how good the business is (strong, average, weak) and how expensive it is (low, average, high), compared with about 30 large companies of its sector

**Investment Risk** (1–7)<br>
How strongly the price moved over five years. 1 is calm, 7 very volatile

**vsIndex** (stocks, ETFs, commodities)<br>
Whether it did better or worse than its market over the last five days

**Fear & Greed** (Bitcoin)<br>
The mood of the crypto market today. Background only

**Example:** *"Chart Activity: 5/15 (noticeable) · Company: strong quality, high valuation ·
Investment Risk: 5/7 (medium-high)"* reads as: today is a noticeable day for this share, the business is good, the share is
not cheap, and it swings more than the world stock market.

Each message has a folded part **What do these indicators mean?** that explains its table in short,
plain texts: what has happened, and what it means for the price. More: [Understanding alerts and charts](alerts.md) and the [glossary](glossary.md).

<details>
<summary>What is different for stocks, ETFs, commodities and crypto?</summary>

| Feature | Available for |
|---|---|
| Daily analysis, Chart Activity, Situation, Investment Risk | all assets |
| Hourly analysis | crypto only |
| Company line and company figures, quarterly results | stocks |
| Market comparison | stocks (home index and US sector ETF); ETFs and commodities are compared with the MSCI World |
| Chart patterns | stocks, ETFs and commodities, in daily charts |
| Target weight | stocks and ETFs |
| Crypto Fear & Greed | Bitcoin |
| Market stress (OFR Financial Stress Index) | stocks, ETFs, commodities |

Commodities such as gold have their own section `[commodities]` in `assets.ini` (for example Xetra-Gold) and are
analysed like stocks, without company figures.

</details>

<details>
<summary>How the figures are calculated</summary>

- **Data:** stocks, ETFs and commodities from Yahoo Finance, cryptocurrencies from CoinGecko. 300 daily and 450
  hourly values are loaded; the last 100 are evaluated.
- **Chart Activity:** the sum of points from five calculations on price and volume: RSI14, the 7-day averages of price and volume
  (SMA7/VMA7) and the 5-day trend of price and volume (ROC5/VROC5). Each gives 1, 2 or 3 points among the outer 10, 5 or
  2 % of the last 100 days; for the volume only a high value counts. Formulas: [glossary](glossary.md#chart-activity).
- **Situation:** fixed conditions for what has happened: breakouts and whether they held, turns at support and resistance, higher lows and
  lower highs, moves
  of several daily ranges, chart patterns, price gaps, 52-week highs and lows, record volume, the return to an old level, a
  narrow range ([rules](glossary.md#situation)). The newest one stands at the top; the figures, the phase of the price and all others of the day are in the folded part. Patterns, breakouts,
  and turns also have an early stage with a percentage. All situations of a day are kept in `data/situations.csv`.
- **Other signals:** crossovers of the 12-day and 26-day average (EMA 12/26), Bollinger Bands (20, 2) and the
  7-day trend slope.
- **Company:** profitability, financial safety (Altman Z''), price (EV/EBITDA) and growth from the yearly
  accounts, each ranked against about 30 companies of the same sector from a fixed list of 330 that comes with
  CaSa. Card, payment and data companies get all four figures, banks and insurers only Growth. Information only:
  it changes neither an alarm nor Chart Activity ([glossary](glossary.md#company)).
- **Investment Risk:** CaSa's own class 1–7. It applies the limits of the EU risk classes for investment products
  to five years of daily closes in euro; it is not the official class of a fund, and a class changes only after
  four months in another class. The folded part adds
  the comparison with the world stock market (FTSE All-World) and the largest fall of five years. The classes are
  computed once a night. Without two years of prices the line says "not available" and why
  ([glossary](glossary.md#investment-risk)).
- **Market comparison:** the leading index of the home country and the US sector ETF
  ([vsIndex](glossary.md#vsindex)).
- **Market stress** (stocks, ETFs and commodities, in `/analyse`, plan and date alerts): the OFR Financial Stress Index of the US
  Office of Financial Research: low, normal, raised or high compared with all days since 2000. Background only.
- **Fear & Greed:** for Bitcoin, with the days in the same zone and how often it was lower since 2018 (source:
  Alternative.me). Buying after a fall below 20 showed no proven edge in the backtest.
- **Other currencies:** a stock can be watched at its home exchange (NVDA, ASML.AS …) with its real volume.
  Signals, zones, patterns and Chart Activity use the prices of that exchange, so a move of the exchange rate is not taken
  for a move of the stock. Your position, profit and loss are in euro.
- **Data checks:** CaSa checks the loaded prices (order, doubled days, missing volume, age). A problem appears as
  one line "Data note". With a last price older than 10 working days (crypto: 2 days) no alarm and no Guide
  request is sent.

</details>

---

## Charts

*Understand price movements.*

Every alarm, info and `/analyse` comes with a chart of the last 100 days, made for the phone.

| In the chart | What it shows |
|---|---|
| Price line with price tag | Where the price is now |
| Red price line | For an asset you hold: the price is below your average buy price. Otherwise the line is dark, or white in a dark chart |
| Bands R1 and S1 | Resistance and support: price areas where rises and falls stopped before |
| Bollinger Bands | The usual range of the price around its 20-day average |
| Bars on the right | Volume profile: at which prices most was traded |
| Chart pattern | Double or triple top and bottom, head and shoulders, with the line the price must break |
| Triangles and T marks | Crossovers of the two averages, and the 100-day high and low |

The button **Yearly chart** below `/analyse` shows 250 days, **Hourly chart** the last 100 hours as candles. How to read a chart, with a picture and an animation
that builds it step by step: [The chart](alerts.md#the-chart).

<details>
<summary>Details: zones, patterns, currencies, phases (beta)</summary>

- No weekend gaps. Prices are on the right axis in euro; a stock quoted outside the euro is drawn in the currency
  of its exchange, with the euro values in the legend.
- Also drawn: the 12-day and 26-day averages (EMA), R2 and S2 as lines, and the volume bars (in daily charts also as
  a multiple of the usual volume).
- Support and resistance come from the turning points of 250 days (stocks: daily high and low).
- The volume profile uses hourly bars over the same 250 days. For crypto they come from Binance.
- **Chart patterns** are searched in daily charts of stocks, ETFs and commodities. Only clear patterns are shown,
  with the price that ends the pattern. There is no price target: it showed no edge in the backtests.
- **Help train the pattern search (optional):** with `patterntraining = yes` in `[beta]` of `config.ini`, buttons below a
  chart ask whether the pattern is clear, borderline or wrong. Your answers stay in `data/pattern_labels`.
- **Phases (beta):** a band above the daily chart with its rising, sideways and falling stretches. Display only,
  not a signal. Switched on with `phases = yes` in `[beta]` of `config.ini`.

</details>

---

## Portfolio

*Track your investments.*

Tell CaSa what you bought and sold, and it keeps the books. Nothing is connected to a bank or broker: the list is
yours.

| You can | How |
|---|---|
| record a buy or a sale | `/portfolio` → **Transactions**, `/record`, or the buttons below a plan alert |
| see today's profit and loss per position | `/portfolio` → **Profit and loss**, and every evening by itself |
| look through your transactions | `/portfolio` → **Transactions** |

**Every evening (19:00)** one message with two images arrives: the profit and loss of your positions with a total row, and the assets of your Watchlist by sector with
today's change (at the weekend only crypto). `/screening` shows what you hold and watch at any time, and with the button **Other Assets** the rest of your list; the button **🤖 Screening Guide (File, Beta)** makes a file with which your AI app questions what you watch: what belongs on the Watchlist, what is new, what can go. A coloured dot marks what you hold.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/daily_summary.jpg">
    <img src="daily_summary.jpg" width="420" alt="The Daily Watchlist Screening: assets by sector with a small price line, today's change, the 7-day change, Chart Activity and the alarms of the last seven days (sample figures)">
  </picture>
</p>

**Once a week (Sunday 12:00)** the trading result of the last 13 weeks follows: what your sales earned or lost per
week, dividends included.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/trading_result.jpg">
    <img src="trading_result.jpg" width="420" alt="The trading result of the last 13 weeks as weekly bars (sample figures)">
  </picture>
</p>

Each of these regular messages can come with sound, without sound or not at all: `/notifications` → **Reports**
([Telegram commands](commands.md#reports)).

More: [Evening summary](alerts.md#evening-summary-1900) and [transactions.csv](configuration.md#transactionscsv).

<details>
<summary>How profit, dividends and shares are counted</summary>

- Transactions are saved in `transactions.csv`, amounts in euro. The oldest buy is sold first
  ([FIFO](glossary.md#fifo)).
- **Daily profit and loss:** value, the day's change in € and %, total profit or loss. Shares bought today count
  from their price; trades before a stock split are shown in today's shares.
- **Shares:** for stocks and ETFs their share of your stocks and, with a target, the target weight.
- **Dividends:** each dividend per share from Yahoo (in euro, before tax) times the shares you held before its
  ex-date, for the last two years. They are part of the total profit and loss, the Loss limit and the weekly
  result.
- **Trading result:** realised profit or loss per week in full colour, one part per sale. The separate column "Now"
  shows in light colour the gains and losses of your open positions since you bought them, if sold today. Below it a short statement: fees,
  dividends, net result, capital tied up, return.
- **Holding period:** for crypto, the amount held longer than one year is shown (tax-relevant in Germany).
- The results of the last daily analysis are kept over a restart: **Profit and loss** in `/portfolio` works right away.

</details>

---

## Investment planning

*Follow your own strategy.*

Decide in a calm moment what you want to do, and let CaSa remind you when the moment comes.

**Target weights**<br>
Say how much of each stock or ETF you want to own. Alerts then show how many euros are missing or above the target, and a picture shows targets and shares side by side<br>
How: `/portfolio` → Strategy

**Trading plan**<br>
A buy zone, a sell zone and a stop for one asset. CaSa tells you when the price turns up after your buy zone, reaches your sell zone or closes below your stop. A plan can sleep until a day you name, for example until after the yearly results, and it can tell you when the price closes above a level you set<br>
How: `/plan_alert`

**Loss limit**<br>
One message when a position you hold has lost more than the percentage you set<br>
How: `config.ini`

**Your own rules**<br>
How you buy, how long you hold, how much you may lose. Every Guide answer takes them into account<br>
How: `/strategy` → Edit manually

**Strategy fit**<br>
For a single company the Guide also says whether it belongs into your portfolio at all: Good, Limited or Poor. It compares the company with your stocks and ETFs and your world ETF ([what it means](glossary.md#strategy-fit))<br>
How: your rules or targets in `/strategy`

**Strategy check**<br>
One file about your whole list for an AI app: it checks whether your strategy, your targets and what you hold fit together, and is asked to advise a change only for a strong reason. With the **Strategy Builder (File, Beta)** the AI works one out with you, question by question. You decide what changes<br>
How: `/strategy` → 🤖 Strategy check (File, Beta). A new strategy: `/strategy` → 🤖 Strategy Builder (File, Beta). The check also once a month by itself: `/notifications` → Reports

**Risk profile**<br>
Cautious, balanced or risk-taking. The Guide rates an asset the same for everyone; a second line says whether a purchase fits your profile ([what it means](glossary.md#risk-profile))<br>
How: `/strategy` → Edit manually → Risk profile

A stop in CaSa is a message after the daily close, **not an order** at your broker.

CaSa keeps two horizons per asset: a plan for the next three months and a reason to own it for five years. It
reminds you every three months to check whether that reason still holds.

More: [strategy.txt](configuration.md#strategytxt), [planalert.ini](configuration.md#planalertini-optional) and
[buy zone, sell zone, stop](glossary.md#buy-zone-sell-zone-stop).

<details>
<summary>When exactly does a plan send a message?</summary>

CaSa checks your buy and sell zones every hour (stocks Monday to Friday from 08:00 until midnight). Each message comes with the chart and figures of the daily
analysis and depends on whether you hold the asset.

**Buy zone**<br>
After the price was in your buy zone: a daily close above it again with a rising 12-day average ("Turn up"). The buy zone itself sends no message

**Sell zone**<br>
When the hourly check finds the price at or above your sell zone (for an asset you hold)

**Stop of your plan**<br>
After a daily close below your stop; the plan ends

**Loss limit**<br>
When the loss of a position you hold crosses the percentage you set (`total_loss_limit`), in the daily analysis; also later when CaSa was off on that day

With a plan, `/analyse` and plan alerts also show **Price levels**: sell zone, price now, buy zone and stop, each
with its distance in % and in euro for your position, and **Your position** with the loss to your stop in euro.
For the five-year reason CaSa checks the figure it rests on (for example sales growth) in the yearly accounts of
stocks.

</details>

---

## AI Guide

*Get a second opinion.*

Below every alarm, info and `/analyse` a button asks an AI to look at the asset with your situation in mind. The
answer is written for beginners: a short verdict first, then why, what speaks against it, a plan for three months
and a view for five years.

**What you get from it:** the figures put into plain words, with the news of the day, in the language you choose
(English or German). The Guide rates the situation (Attractive, Balanced, Unattractive or Insufficient
data). That is a judgement, never an instruction to buy or sell.

### Two ways to ask an AI

**How it works**<br>
Guide (File): CaSa sends you a text file; you upload it to an AI app<br>
Guide (API): The answer arrives in Telegram

**Which AI**<br>
Guide (File): ChatGPT, Claude or another assistant that reads a file<br>
Guide (API): Claude

**Costs**<br>
Guide (File): None from CaSa<br>
Guide (API): Anthropic bills each request

**The answer**<br>
Guide (File): An article. Short at the top, everything explained below. [How it is built](commands.md#how-the-answer-is-built)<br>
Guide (API): Short, for a message in Telegram

**Follow-up questions**<br>
Guide (File): Yes, in your AI app. [See an example conversation.](commands.md#ask-follow-up-questions)<br>
Guide (API): No, one reply per request

**Setup**<br>
Guide (File): None<br>
Guide (API): Your own Claude API key in `config.ini`

**Your data:** the request holds the figures of the asset and, to fit the answer to you, your position in it,
your target weight, your plan, your own rules and your risk profile. For a single
company also the list of your stocks and ETFs in percent. With Guide (File) you can read all of it first. With Guide (API)
it goes to Anthropic. See [Privacy](../PRIVACY.md#the-guide-and-ai-services).

A plan or a date the AI proposes is saved only when you tap the button below the answer.

<details>
<summary>What the answer of Guide (API) contains</summary>

- **Short verdict:** a headline with the main finding and three or four sentences: how attractive the situation
  is, why, what your plan foresees and when to check again (a condition and a date at the latest).
- **At a glance:** CaSa's own figures below the verdict: the rating, the risk and the price levels of your plan.
- **Why:** for a stock its [Lynch type](glossary.md#lynch-type), the long-term trend, the news, and whether a move
  comes from a changed business or only from a changed risk. Notable moves of big investors and insiders in the
  last four weeks, weighed by how much they say.
- **What speaks against it:** the risks, the confirmed dates of the next four weeks, and "Still open: …" for up to
  three gaps.
- **3-month plan** and **5-year plan**. A trading plan whenever there is a price worth watching, with
  "No purchase yet:" and the reason while your rules do not allow a purchase; it is saved as a plan alert with
  one tap. "No plan:" only when nothing sensible can be watched.
- **Checked, nothing relevant:** checks that brought nothing, named without details.
- Guide (API) searches the web (up to 20 searches). Every answer shows its tokens and searches, the sites it
  cited, and a note when it was cut off.
- Buttons below the answer record a buy or a sale, save the plan and save the dates (📅 Save dates).

</details>

<details>
<summary>What CaSa sends to the AI</summary>

`/ai_prompt` creates the same request as a file, without a limit on web searches and with an answer in the form of an article;
`/ai_api_guide` asks the Guide (API) with the same data. The request holds: technical data, support and resistance with risk and reward, chart pattern, Chart Activity, every situation of the day, the phase of the price, the market
phase of the asset and its market, the long-term trend (50- and 200-week averages, distance to the all-time
high), the measured facts behind a bottom or top formation, the last 10 daily closes with the largest one-day
move and the typical daily range (ATR14), rates and dollar (US yields, dollar index,
EUR/USD), the investment risk, for stocks, ETFs and commodities the market stress, for stocks the company figures with the analysts' profit
estimates, free cash flow against net income and the next results date, for cryptos the Bitcoin dominance and
for altcoins the change against Bitcoin over 30 and 100 days, for Bitcoin Fear & Greed, your position,
your plan with a plan check, your risk in euro, your saved dates, the last Guide rating, your rules from `strategy.txt` and common investment rules.
CaSa gives the figures; the AI judges them.

Every AI analysis gets your current plan. The AI keeps it unless something changed, and gives every change as old
value → new value with its trigger.

The 50- and 200-week averages of cryptos come from Yahoo, so far only for Bitcoin, Ethereum, Solana, XRP,
Chainlink and NEAR.

</details>

---

## Learn along the way

*Get to know stocks while you use CaSa.*

You need no knowledge of the stock market to begin. Every daily analysis is also a small lesson, on an investment you follow
yourself.

**The key terms**<br>
Trend, support, resistance, RSI, trading volume, valuation: the underlined headings in the message lead to the
[glossary](glossary.md), which explains these terms for beginners.

**Reading a price move**<br>
The line Situation gives what happened a name, for example a breakout or a falling phase. All of them with a picture, an
example, the opportunity or risk that could follow, what would strengthen or contradict this view, and the typical mistake:
[Situations from 1 to 31](situations.md).

**Judging a company**<br>
Profit, growth and price are compared with other large companies of the same sector; safety estimates the risk of
bankruptcy. A sentence says what each result means.

**Dealing with your own investments**<br>
With a [plan](#investment-planning) you decide in advance when you would buy or sell. The
[alarm journal](#monitoring-and-reliability) shows what happened after earlier alarms.

**What you get from it:** the same terms come back again and again, so you get to know them by using them. CaSa has no lessons
and no tests, and knowing the terms is no promise of better returns.

---

## Events and reminders

*Never miss an important date.*

| What | How |
|---|---|
| **Quarterly results** of your stocks with `on` in `assets.ini` | Automatic: a reminder one day before, with the analysis of the day. Nothing to set up |
| **Your own dates**, such as a central bank meeting | `/event_alert`, or the button 📅 Save dates below a Guide answer |

Reminders arrive on the day before, at 08:00 unless you set another time. More: [events.ini](configuration.md#eventsini-optional).

<details>
<summary>Limits of the dates</summary>

Results dates come from Yahoo, for all stocks with `on` in `assets.ini`; ETFs have none. Right after a report Yahoo
often does not know the next date yet; CaSa picks it up as soon as it is announced. Some stocks have no date on
Yahoo. Dates from a Guide (File) answer are saved by pasting its dates block into the chat.

</details>

---

## Monitoring and reliability

*Let CaSa run in the background.*

CaSa is built to run for weeks on a small computer such as a Raspberry Pi without attention.

| You can | How |
|---|---|
| check that everything works | `/status`: a system check that names each issue and what to do |
| update, restart or pause | `/settings` |
| see whether the alerts were worth it | A report on the 1st of each month |

If one job fails, CaSa tells you once and carries on with the next. After a restart, an update or a power cut
the same alarm of the day is not sent again. CaSa looks for a new version every day and tells you when there is
one.

<details>
<summary>Details: status, journals, log</summary>

- **`/status`** checks your settings and files with the rules of the start, the services and keys, the analyses, the computer and the packages.
  What you have not set up is no issue ([every line](commands.md#status)).
- **Alarm journal:** every alarm is checked 20 and 60 days later against the market (index or Bitcoin, in euro,
  after costs). **Guide journal:** every rating of the Guide is checked 4 and 13 weeks later. The monthly report
  shows both. Activity>6 has no direction, so the report shows only its number, no result.
- **Errors:** "Scheduled job failed: …" comes once a day per job, the details are in `logfile.txt`. Without a
  network at the start the bot keeps trying to connect.
- **`/settings`** holds Status, Update, Restart, Pause, Demo, Privacy (hide the amounts of your positions in
  messages or in the Guide request, see [Privacy](../PRIVACY.md#how-to-send-less)) and Dark mode / Light mode (one tap switches all charts and tables). Pause stops Telegram on this CaSa for 1 to 720
  minutes; its messages follow afterwards. Demo sends a sample alarm marked "Demo – not a real signal", with
  nothing from your portfolio.
- **`/restart`** reloads your files, not the program code. A new version: on the CaSa image `/update` installs it
  and restarts by itself; on Windows start `install_casa.bat` again, on a Mac or Linux `install_casa.sh`.
- **`logfile.txt`:** one line per event with date, time and level; a health check line every 6 hours.

</details>

All commands: [Telegram commands](commands.md). Settings: [Configuration](configuration.md).

---

## Privacy and limitations

**Your files stay on your computer.** Everything is in the folder `data`; there is no CaSa server. The price
services get the symbols of your assets and your IP address, not quantities or amounts. What CaSa shows you
travels through Telegram. What goes where: [Privacy](../PRIVACY.md). How your keys are protected:
[Security and your data](security.md).

**What the alerts can and cannot do.** The signals were tested on ten years of prices, and none showed a proven
edge. CaSa says so in every alarm that points up or down, apart from your own Loss limit. Use an alert as a reason to look, and decide yourself
([the backtest](backtest.md)).

### Known limitations

- **Prices are not real time.** Signals use finished trading days, for cryptocurrencies also hourly prices. Data from Yahoo can be late.
- **Stocks are analysed daily**, only cryptocurrencies every hour.
- **Crypto uses closing prices only.** The free CoinGecko data has no daily high and low and about one year of
  history.
- **Your money is shown in euro.** For a stock quoted outside the euro, the chart and the prices of the screening tables are in the
  currency of its exchange.
- **One thing at a time.** While an analysis runs, Telegram commands are answered afterwards.
- **Some dates are missing.** Yahoo does not have a results date for every stock.
- If the file of sent alarms (`data/sent_alarms.json`) is missing or damaged, an alarm of the day can come once
  more.
- **The loss limit is made up for, other signals are not.** After a time without a check CaSa looks at the daily closes of the last
  7 days again. A fall within one day that recovered before the close stays unseen. A signal such as Oversold or a crossing
  is not sent later when CaSa did not run on its day.

**Next:** [Installation](installation.md)
