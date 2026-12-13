# Compared: CaSa and eleven other tools for private investors

**Alert, explain, plan, check: which tool does the whole job? CaSa next to six open-source projects from GitHub and
five commercial apps, graded like a consumer product test.**

> **About this comparison.** This is CaSa's own comparison, written by CaSa's author in the style of a consumer
> product test. It is not a test by an independent testing organisation. The criteria and their weights follow what
> CaSa is made for: a private investor with stocks, ETFs and crypto who wants to be alerted, understand why, keep to
> a plan and check the results. Tools made for another job score lower here without being bad tools; their
> sub-grades show where they are better. Facts as of 13/12/2026, from the providers' plan and feature pages and the
> projects' READMEs and source code. The paid plans were not used hands-on. Corrections are welcome as a
> [GitHub issue](https://github.com/TheRealDeluxee/CryptoStockManager/issues).

## Contents

- [Our advice](#our-advice)
- [What only CaSa combines](#what-only-casa-combines)
- [Where others are better](#where-others-are-better)
- [Test table: open-source projects](#test-table-open-source-projects)
- [Test table: commercial apps](#test-table-commercial-apps)
- [Grading key](#grading-key)
- [How we tested](#how-we-tested)

## Our advice

> **Test winner: CaSa – GOOD (1.8).** The only tool in the comparison that does the whole job in one place: it
> alerts you in Telegram with chart and reason, keeps your plan, says how good its signals really are and checks
> its own calls. It runs at home, without a subscription.
>
> **Best charts and data: TradingView – GOOD (2.5).** Its free plan is a good companion to CaSa when you want to
> draw on a chart yourself.
>
> **Best portfolio overview: Parqet** (commercial, portfolio 1.2) and **Ghostfolio** (open source, portfolio 1.8):
> many accounts, dividends and a clear view of the whole portfolio; Parqet also syncs with your broker. Neither
> sends price alerts.
>
> **Trading by itself: freqtrade – SATISFACTORY (2.9).** A different job: it buys and sells crypto on its own. The
> strongest tool here for testing and running your own crypto strategy.

### Open source: CaSa clearly ahead

Among the free projects, CaSa is the only one that alerts, explains, keeps your plan and checks its own signals.
freqtrade tests and runs your own crypto strategy very well, but it trades by itself and does not know your stocks.
AI Hedge Fund and TradingAgents research well with AI, but they send no alerts and do not know your holdings.
Ghostfolio is the best portfolio tracker of this group, but without alerts or signals.

### Commercial apps: better data, only part of the job

TradingView, Seeking Alpha and Simply Wall St each reach GOOD (2.5). They have the better data and charts, ratings
within the sector or a public analysis model. None of them combines alerts with your own plan and tested signals.
Each needs a subscription for its full features. Parqet gives the best overview of a portfolio, but has no price
alerts or signals.

## What only CaSa combines

Each of these exists somewhere else. No other tool in this comparison has all six:

1. **One message says it all.** The alert, the chart, the reason in plain words and buttons to act (record a buy,
   ask the AI) arrive together in one Telegram chat. The same chat controls CaSa.
2. **Signals that admit their limits.** Every signal was backtested, and each message says whether it had an edge.
   Journals grade CaSa's own alarms and AI verdicts against the market, after costs.
3. **Your plan, not a generic one.** Buy zone, sell zone and stop are checked every hour. Your strategy and target
   weights are part of every AI answer.
4. **Stocks and crypto with your own buys.** Stocks at their home exchange, ETFs and crypto together, in euro, with
   your buys, dividends and profit (FIFO).
5. **At home and open.** CaSa runs on your PC or a Raspberry Pi. Your holdings and keys stay with you, and anyone can
   read the code.
6. **No subscription.** The data sources are free. The AI is optional and paid per answer.

## Where others are better

- **Data:** analyst estimates and price targets, more markets, faster prices (TradingView, Seeking Alpha). CaSa uses
  free data that can be a day late.
- **Charts and search:** charts you can draw on, screeners over thousands of stocks (TradingView, TrendSpider). CaSa
  sends a finished chart as an image and analyses the assets you choose (about 30 stocks are recommended).
- **Portfolio:** automatic sync with your broker (Parqet), many accounts (Parqet, Ghostfolio), an X-ray of the
  whole portfolio (Parqet). In CaSa you record buys yourself with `/record`.
- **Handling:** polished apps that need no setup (all commercial apps). CaSa needs a computer or a Raspberry Pi and
  your own Telegram bot; its settings are text files and Telegram menus, in English only.

## Test table: open-source projects

| Product | Price | **Quality rating** | Alerts (25 %) | Signals you can trust (20 %) | Your portfolio and plan (20 %) | Data and analysis (15 %) | AI second opinion (10 %) | Handling (10 %) |
|---|---|---|---|---|---|---|---|---|
| **CaSa** | free ¹ | **GOOD (1.8)** | ++ (1.3) | ++ (1.2) | + (1.8) | ○ (3.0) | ++ (1.5) | ○ (2.7) |
| **freqtrade** | free | **SATISFACTORY (2.9)** | + (2.3) | + (2.0) | ⊖ (4.0) | + (2.5) | ⊖ (4.0) | ○ (3.5) |
| **AI Hedge Fund** | free ² | **SATISFACTORY (3.5)** | − not offered | ○ (2.8) | ⊖ (4.0) | + (2.5) | + (2.0) | ○ (3.5) |
| **intelligent-trading-bot** | free | **SATISFACTORY (3.5)** | ○ (3.0) | + (2.5) | − not offered | ○ (3.0) | ⊖ (4.0) | ⊖ (4.0) |
| **Ghostfolio** | free ³ | **ADEQUATE (3.6)** | − not offered | − not offered | + (1.8) | + (2.3) | ○ (3.5) | + (2.5) |
| **Telegram Crypto Alerts** | free ⁴ | **ADEQUATE (3.8)** | + (2.5) | ⊖ (4.5) | − not offered | ○ (3.3) | − not offered | ○ (3.0) |
| **TradingAgents** | free ² | **ADEQUATE (4.1)** | − not offered | − not offered | − not offered | + (2.0) | + (2.0) | ○ (3.0) |

¹ The AI answers through the Claude API are optional and cost about 0.30 USD (Sonnet) to 1.40 USD (Opus) each; the
Guide as a file for ChatGPT or Claude in the browser is free.
² Needs API keys: AI Hedge Fund for its data (Financial Datasets, paid) and a model; TradingAgents for Tauric or a
model provider.
³ Free to run yourself (Docker); Ghostfolio Premium is a paid cloud offering.
⁴ Free to run yourself; managed hosting by its author for a fee.

**In short:**

- **CaSa** – alerts and decisions for private investors. One Telegram message with chart, reason and buttons; alarms
  ring, infos arrive silently. Every signal backtested, journals of its own calls. Your buys in euro for stocks, ETFs
  and crypto, dividends, plans checked every hour; buys recorded by hand. Free data that can be a day late. Setup
  with a Windows installer (2–5 minutes) or a Raspberry Pi image (about 20 minutes) and your own Telegram bot.
- **freqtrade** – a crypto trading bot that buys and sells by itself. Controlled through Telegram or a web UI, with
  messages about its own trades. Backtesting, dry-run and tools that find lookahead bias; whether a strategy works
  is up to you. Live data from many exchanges, crypto only. FreqAI is machine learning for strategies, not an AI that
  explains. Docker or Python; strategies are written in Python.
- **AI Hedge Fund** – AI investor agents, for learning only (its own words). Paper trading
  with fake money and backtests show how its funds would have done; no alerts, your real holdings are not part of
  it. Terminal app; data and model need API keys.
- **intelligent-trading-bot** – machine-learning signals, mainly crypto. Short Telegram texts with a score; scripts
  for backtests with walk-forward prediction. No portfolio. A framework: models must be trained, set up in
  configuration files and Python.
- **Ghostfolio** – a portfolio tracker as a web app. Transactions on several accounts, total return with dividends,
  checks for risks in the portfolio, import and export. No price alerts or signals in its feature list; an
  experimental server lets an AI client read the portfolio.
- **Telegram Crypto Alerts** – crypto price and indicator alerts in Telegram (RSI, MACD, Bollinger Bands, averages;
  prices from Binance). Its README says nothing about what the indicator alerts are worth. No portfolio, no AI.
- **TradingAgents** – an AI research agent in the terminal. Every figure in an answer names its source. No alerts,
  no portfolio, no signals.

## Test table: commercial apps

| Product | Price | **Quality rating** | Alerts (25 %) | Signals you can trust (20 %) | Your portfolio and plan (20 %) | Data and analysis (15 %) | AI second opinion (10 %) | Handling (10 %) |
|---|---|---|---|---|---|---|---|---|
| **CaSa** | free ¹ | **GOOD (1.8)** | ++ (1.3) | ++ (1.2) | + (1.8) | ○ (3.0) | ++ (1.5) | ○ (2.7) |
| **Seeking Alpha** | about 300 USD a year ⁵ | **GOOD (2.5)** | ○ (3.0) | + (2.0) | ○ (3.0) | + (1.8) | ○ (3.0) | + (2.0) |
| **Simply Wall St** | 0 to about 21.50 USD a month ⁵ | **GOOD (2.5)** | ○ (2.8) | ○ (2.8) | + (2.0) | + (2.0) | ○ (3.3) | + (1.8) |
| **TradingView** | 0 to 199.95 € a month ⁶ | **GOOD (2.5)** | + (2.0) | ○ (3.3) | ○ (3.3) | ++ (1.2) | ○ (3.0) | + (1.8) |
| **TrendSpider** | about 82 to 321 USD a month ⁷ | **SATISFACTORY (2.9)** | + (2.5) | + (2.5) | ⊖ (4.5) | + (2.0) | ○ (3.0) | ○ (3.0) |
| **Parqet** | 0 to 29.99 € a month ⁶ | **SATISFACTORY (3.2)** | − not offered | − not offered | ++ (1.2) | + (2.3) | + (2.5) | ++ (1.5) |

⁵ From reviews. ⁶ From the pricing page, with yearly payment. ⁷ List price; the page showed discounts.

**In short:**

- **Seeking Alpha** – ratings and research on US-listed stocks. Its quant ratings grade a stock within its sector,
  every day, and a page shows how they did. Analyst estimates and news. Alerts by e-mail on news and rating changes.
  The AI report is not checked by an editor and does not know your plan. Stocks outside the USA only as ADR.
- **Simply Wall St** – the "snowflake": a public model of 30 pass/fail checks, data from S&P Global, worldwide. Its
  fair value comes from a cash-flow model that reacts strongly to the assumed growth; we found no record of how its
  scores did. Alerts on results, dividends, valuation and insider buys. Portfolio tracker (free: one portfolio with
  10 holdings). Charlie AI, limited in every plan.
- **TradingView** – the best charts and the widest coverage, screeners for stocks, ETFs and crypto. Alerts in the app,
  by e-mail or a paid webhook (not in Telegram): 3 price alerts free, 20 to 1,000 in the paid plans, alerts on
  indicators only in paid plans. A strategy tester for your own scripts; its ratings and automatic patterns come
  without a record. AI Copilot only in the top plan, otherwise a paid add-on.
- **TrendSpider** – automatic chart patterns and trend lines, mainly US stocks. 10 to 400 alerts that expire after
  30 to 365 days; backtests of your own rules built in. We found no tracking of your own buys on its plan page.
  An AI assistant with 25 messages a month.
- **Parqet** – a portfolio tracker in German. Split by sector, region and currency, an X-ray, a dividend
  calendar, automatic sync with your broker; your portfolio can be connected to Claude or ChatGPT. No price alerts
  in its plan table and no signals (not its job).

## Grading key

| Symbol | Grade | Range |
|---|---|---|
| ++ | very good | 0.5 – 1.5 |
| + | good | 1.6 – 2.5 |
| ○ | satisfactory | 2.6 – 3.5 |
| ⊖ | adequate | 3.6 – 4.5 |
| − | poor | 4.6 – 5.5 |

"not offered" counts as poor (5.0). Products with the same quality rating are listed in alphabetical order.

## How we tested

**The question.** How well does a tool cover the whole job of a private investor who holds stocks, ETFs and crypto:
be alerted, understand why, keep to a plan, check the results?

**Selection.** Open-source projects that send alerts, analyse with AI or track a portfolio, and whose source was
read for CaSa on 13/12/2026; commercial apps whose plan pages could be read. Not in the test: Morningstar Investor and
Aktienfinder (their pages gave no text, only reviews), TipRanks, getquin and CoinStats (not every criterion could be
checked from their public pages).

**Alerts: 25 %.** Alerts on your phone about your assets: what a message contains (chart, reason, what to do), the
channel, limits on the number of alerts and whether they expire.

**Signals you can trust: 20 %.** Were the signals or ratings tested, does the tool show how they did, does it say when
a signal has no proven edge, does it check its own calls against the market later?

**Your portfolio and plan: 20 %.** Your buys with profit and loss, stocks and crypto together, dividends, a split of
the portfolio, a plan with buy zone, sell zone and stop that is watched for you, import from a broker.

**Data and analysis: 15 %.** How complete and how fast the data is, which markets, fundamentals, charts, screeners.

**AI second opinion: 10 %.** An AI that knows your holdings, plan and rules, reads current news, and whose cost is
clear.

**Handling: 10 %.** Setup, daily use, help texts, language.

**Grades.** From 0.5 (very good) to 5.5 (poor); the quality rating is the weighted mean. A function a tool does not
offer counts as poor (5.0), because the job then needs a second tool. No devaluations were used. The price is listed
but not part of the quality rating.

**Limits.** Graded from documentation, plan pages and source code, not from weeks of use. Prices as shown on
13/12/2026, rounded. CaSa is graded by its own author. Every release of any tool can change the facts.
