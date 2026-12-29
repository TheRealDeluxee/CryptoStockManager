# Compared: CaSa and fifteen other tools for private investors

[← Back to the README](../readme.md)

*This page contains AI-generated content. [Learn more](../readme.md#how-ai-is-used-in-casa)*

This page shows what CaSa does differently from other tools, and where other tools are better. In a hurry? Read
[Which tool fits you?](#which-tool-fits-you). The two large tables and the method behind the grades follow for
readers who want to check each grade.

**CaSa next to seven open-source projects from GitHub and eight commercial apps, graded by seven criteria. CaSa itself is
not ranked, because its own author gave the grades.**

> **About this comparison.** This is CaSa's own comparison, made by CaSa's author with the help of AI, in the style of a consumer
> product test. It is not a test by an independent testing organisation. The criteria and their weights follow what
> CaSa is made for: a private investor with stocks, ETFs and crypto who wants to be alerted, understand why, keep to
> a plan and check the results. Tools made for another job score lower here without being bad tools; their
> sub-grades show where they are better. Facts as of 20/12/2026, from the providers' plan, feature and help pages,
> press releases and the projects' READMEs, release notes and source code. The paid plans were not used hands-on.
> Corrections are welcome: [report it on GitHub](https://github.com/GreenKnobit/CaSa/issues/new/choose).

## On this page

- [Which tool fits you?](#which-tool-fits-you)
- [How to read the grades](#how-to-read-the-grades)
- [Our advice](#our-advice)
- [What only CaSa combines](#what-only-casa-combines)
- [Where others are better](#where-others-are-better)
- [Finding rising, sideways and falling phases](#finding-rising-sideways-and-falling-phases)
- [Follow-up questions to an AI](#follow-up-questions-to-an-ai)
- [Test table: open-source projects](#test-table-open-source-projects)
- [Test table: commercial apps](#test-table-commercial-apps)
- [Grading key](#grading-key)
- [How we tested](#how-we-tested)

## Which tool fits you?

**CaSa fits you if …**

- you hold stocks, ETFs or crypto and want a message in Telegram when something changes, with a chart and the
  reason in plain words;
- you want your own plan watched: buy zone, sell zone and stop;
- you want a tool that says openly that none of its signals has a proven advantage over an ordinary day (an
  "edge");
- you want it to run at home, with open code and without a subscription;
- you accept what that costs: a computer or a Raspberry Pi that stays on, your own Telegram bot, buys recorded by
  hand, free data that can be a day late, settings in text files and Telegram menus, in English only.

**Another tool fits better if …**

**Charts you can draw on, screeners over thousands of stocks, faster prices, more markets**<br>
TradingView; TrendSpider (automatic chart patterns, mainly US stocks)

**Ratings with a public record of how they did, analyst estimates**<br>
Seeking Alpha

**Research with a fair value per stock and alerts on it**<br>
Simply Wall St

**Your broker or bank synced automatically, many accounts, an X-ray of the whole portfolio**<br>
Parqet, getquin, Finanzfluss Copilot; open source: Portfolio Performance (PDF import from many brokers) and Ghostfolio

**Your holdings readable by any AI assistant (MCP server)**<br>
Scalable Capital (only its own broker), TradingView, Parqet, getquin, Portfolio Performance, Ghostfolio (experimental)

**A program that trades crypto by itself, or to test your own crypto strategy**<br>
Freqtrade

**AI research in the terminal, without alerts**<br>
TradingAgents; AI Hedge Fund (for learning only, its own words)

**Only crypto price and indicator alerts in Telegram**<br>
Telegram Crypto Alerts

**A polished app that needs no setup**<br>
Any of the commercial apps

These tools do not exclude each other. The reasons for each line are in
[Where others are better](#where-others-are-better) and in the two test tables.

## How to read the grades

- **Lower is better.** A grade runs from 0.5 (very good) to 5.5 (poor). The symbols are in the
  [grading key](#grading-key).
- **Seven criteria, each with a weight.** The quality rating is the weighted mean of the seven sub-grades. A
  function a tool does not offer counts as 5.0. The price is listed but not graded.
- **Who graded.** CaSa's author, from the providers' pages, the projects' READMEs and source code, not from weeks
  of use.
- **CaSa is not ranked.** Its author gave the grades, so CaSa gets a grade per criterion, but no quality rating and no
  place in the order.
- **The weights follow CaSa's job** (be alerted, understand why, keep to a plan, check the results). Alerts weigh
  25 %, your portfolio and plan 20 %. A tool made for another job scores lower here without being a bad tool, so
  look at the sub-grade of the criterion you care about, not only at the quality rating.
- **How firm a grade is.** For "Proven effect" the page states which finding gives which grade. For the other six
  criteria it names what was looked at; the grade itself is the author's judgement.

All of it in detail: [How we tested](#how-we-tested).

## Our advice

> **Best charts and data: TradingView – GOOD (2.5).** Its free plan is a good companion to CaSa when you want to
> draw on a chart yourself; the paid plans add AI Copilot and an MCP server for AI assistants.
>
> **Best research app with alerts: Simply Wall St – GOOD (2.5).** Your own "Narrative" with a fair value per stock,
> and Smart Updates when it becomes actionable.
>
> **Best portfolio overview: Parqet, getquin** (commercial) and **Ghostfolio, Portfolio Performance** (open source):
> many accounts, dividends and a clear view of the whole portfolio. None of them sends alerts you set yourself.
>
> **Trading by itself: freqtrade – SATISFACTORY (3.1).** A different job: it buys and sells crypto on its own. The
> strongest tool here for testing and running your own crypto strategy.

### Open source: each strong in its own job

freqtrade tests and runs your own crypto strategy very well, but it trades by itself and does not know your stocks.
AI Hedge Fund and TradingAgents research well with AI, but they send no alerts. TradingAgents now checks its own past
decisions against the market, as CaSa's journals do. Ghostfolio and Portfolio Performance are the best portfolio
trackers of this group, but without alerts or signals. Among the free projects, CaSa is the only one that alerts, explains,
keeps your plan and checks its own signals.

### Commercial apps: better data, only part of the job

Simply Wall St, Seeking Alpha and TradingView each reach GOOD (2.5). They have the better data and charts, ratings
within the sector or a public analysis model. None of them combines alerts with your own plan and signals that say
how they did. Each needs a subscription for its full features. Scalable Capital lets an AI assistant read your
holdings and set price alerts, but only for its own broker. Parqet, getquin and Finanzfluss Copilot give the best
overview of a portfolio, but have no price alerts you set yourself, and no signals.

### CaSa: alerts with your own plan, not ranked

CaSa alerts you in Telegram with chart and reason, keeps your plan, says openly how good its signals are and checks its own
calls. It runs at home, without a subscription. Its weak points:

- **No proven effect:** its own tests on past prices (backtests) found no signal for stocks and ETFs with a proven advantage over an ordinary day
  (edge). For cryptocurrencies there were too few cases to tell.
- **Data:** free prices that can be a day late.
- **Handling:** a setup with your own computer and Telegram bot.

It has no quality rating and no rank here. Its grades per criterion stand last in the folded tables, so that you can
compare them.

## What only CaSa combines

Each of these exists somewhere else. No other tool in this comparison has all six:

1. **One message says it all.** The alert, the chart, the reason in plain words and a button to ask the AI (below a plan alert also
   one to record the trade) arrive together in one Telegram chat. The same chat controls CaSa.
2. **Signals that admit their limits.** The price signals were backtested, Activity>6 in an earlier form and chart patterns in a test of their own
   ([method, results and references](backtest.md)), and every alarm that points up or down says that none had a proven edge. The loss limit
   and your plan are your own marks, not signals.
   Journals grade CaSa's own alarms and AI verdicts against the market, after costs.
3. **Your plan, not a generic one.** Buy zone and sell zone are checked every hour, the stop at each daily close.
   Your strategy and target
   weights are part of every AI answer.
4. **Stocks and crypto with your own buys.** Stocks at their home exchange, ETFs and crypto together, in euro, with
   your buys, dividends and profit (the oldest buy is sold first, FIFO).
5. **At home and open.** CaSa runs on your PC or a Raspberry Pi. Your files and keys are stored with you, messages
   travel through Telegram, and anyone can read the code.
6. **No subscription.** The data sources are free. The AI is optional and paid per answer.

## Where others are better

- **Proven effect:** Seeking Alpha publishes how its quant ratings did. These are the provider's own figures, not an independent proof. CaSa's backtests found no signal with a proven
  edge, and every alarm that points up or down says so. The method, the figures per signal and the research behind them are
  public: [Do the alerts predict anything?](backtest.md)
- **Data:** more complete analyst estimates and price targets, more markets, faster prices (TradingView, Seeking Alpha). CaSa uses
  free data that can be a day late. Current analyst estimates from Yahoo and their change in 90 days go into its Guide for stocks.
- **Charts and search:** charts you can draw on, screeners over thousands of stocks (TradingView, TrendSpider). CaSa
  sends a finished chart as an image and analyses the assets you choose (about 30 stocks are recommended).
- **Portfolio:** automatic sync with your broker or bank (Parqet, getquin, Finanzfluss Copilot), PDF import from many
  brokers (Portfolio Performance), many accounts, an X-ray of the whole portfolio. In CaSa you record buys yourself
  with `/record`.
- **AI with your holdings in any assistant:** Scalable Capital, TradingView, Parqet, getquin and Portfolio Performance offer an
  MCP server, so ChatGPT, Claude and others can read your data directly. With CaSa you upload a file for each analysis, or one answer comes to Telegram.
- **Handling:** polished apps that need no setup (all commercial apps). CaSa needs a computer or a Raspberry Pi and
  your own Telegram bot; its settings are text files and Telegram menus, in English only.

## Finding rising, sideways and falling phases

CaSa names the [phase](glossary.md#phases-beta) a price is in: rising, sideways or falling (beta). Many public scripts do
something similar. How close does each method come to what a person sees in the chart?

**The test (24/12/2026).** 30 real charts of 100 days, 22 stocks and 8 cryptocurrencies. The right phases were proposed by eye by the
AI that helps to build CaSa and confirmed by CaSa's author. The other methods were rebuilt with their usual settings,
nothing was tuned for the test.

| Method | All phases right ¹⁰ | Days right |
|---|---|---|
| **CaSa** | **18 of 30** | **80 %** |
| Straight lines | 11 of 30 | 75 % |
| ADX | 5 of 30 | 58 % |
| Range detector | 3 of 30 | 47 % |
| Markov model | 2 of 30 | 33 % |
| Always "sideways" | 2 of 30 | 58 % |
| Weinstein stages | 0 of 30 | 54 % |

¹⁰ The right phases in the right order. A border may lie some days off.

<details>
<summary>What the methods do</summary>

**Straight lines**<br>
Splits the price into the straight pieces that fit best. A piece that hardly moves counts as sideways.

**ADX**<br>
A figure for the strength of a trend, common in TradingView scripts. Up to 25 counts as sideways.

**Range detector**<br>
Looks for 20 days in which the price stays close to its average. The rule of the script
[Range Detector](https://www.luxalgo.com/library/indicator/range-detector/) by LuxAlgo. It has no rising and falling
phases, so the change over 20 days gives the direction of the other days. The script averages the daily range over 500 days, the test
charts have only 350.

**Markov model**<br>
Sorts the days into three groups by daily change and range. Common in projects on GitHub.

**Always "sideways"**<br>
No method at all. It shows what is reached without looking at the price.

**Weinstein stages**<br>
Four stages from a 30-day average and breakouts from the range of the last 30 days. The rule of the script
[Weinstein Stage Cycle Tracker](https://www.tradingview.com/script/FyDa5AFy-Weinstein-Stage-Cycle-Tracker-MarkitTick/) by
MarkitTick. Its stages 1 and 3 count as sideways.

</details>

**What the result does not say:**

- **It is not an independent test.** 15 of the 30 charts had helped to choose CaSa's method. On the other 15 CaSa got 9 fully
  right and the straight lines 7.
- **The lead over the straight lines is small.** In the days it can be chance.
- **The others have another job.** ADX and the Markov model describe the state of a single day. The range detector only looks for
  sideways ranges, mostly narrow ones. The Weinstein stages change late and are meant mainly for weekly charts, which were not
  tested.
- **CaSa is often wrong too.** On 12 of 30 charts at least one phase was missing, too many or different.
- **A phase is no forecast.** It describes what the price has done.

TrendSpider and several TradingView scripts colour the stages of a trend by a moving average. None of the pages we read
names a test against the judgement of a person. The grades in the tables below do not include the phases.

## Follow-up questions to an AI

**Can I ask a follow-up question about the same analysis?** This part is not graded and changes no rating below. It rests on the
providers' pages and the projects' documentation (24/12/2026). We did not hold the same conversation in every tool.

**Yes, in the tool itself**<br>
TradingAgents: a session in the terminal is kept and can be continued; needs a model provider<br>
TrendSpider: the chat of its assistant Sidekick; 25 free messages a month with every plan

**Yes, in an AI app of your choice**<br>
CaSa, Guide (File), Strategy check, Strategy Builder and Screening Guide: you upload a file and [ask on in the same chat](commands.md#ask-follow-up-questions)<br>
getquin: ChatGPT or Claude reads your holdings; its page names follow-up questions. Transactions and allocation need a paid plan

**An AI app can read the data, follow-up questions: not verified**<br>
TradingView, Parqet, Scalable Capital, Ghostfolio (experimental), Portfolio Performance (experimental). The chat belongs to the
AI app, so they probably work there; the pages we read do not say so

**AI in the product, follow-up questions: not verified**<br>
TradingView (AI Copilot), Simply Wall St (Charlie), getquin (its own AI agents), Seeking Alpha (AI report)

**No**<br>
CaSa, Guide (API): one answer per request in Telegram

**No chat with an AI found**<br>
freqtrade, intelligent-trading-bot, AI Hedge Fund, Telegram Crypto Alerts, Finanzfluss Copilot

**What this does not say**

- A connected AI app can fetch new figures by itself. CaSa's file is a picture of one moment: for new prices you make a new one.
- Being able to ask does not make an answer right, and no signal better.

## Test table: open-source projects

| Product and price | Quality rating |
|---|---|
| **freqtrade**<br>free | **SATISFACTORY**<br>(3.1) |
| **TradingAgents**<br>free ² | **SATISFACTORY**<br>(3.5) |
| **Ghostfolio**<br>free ³ | **ADEQUATE**<br>(3.6) |
| **intelligent-trading-bot**<br>free | **ADEQUATE**<br>(3.6) |
| **AI Hedge Fund**<br>free ² | **ADEQUATE**<br>(3.7) |
| **Portfolio Performance**<br>free ⁴ | **ADEQUATE**<br>(3.7) |
| **Telegram Crypto Alerts**<br>free ⁵ | **ADEQUATE**<br>(3.8) |
| **CaSa**<br>free ¹ | not ranked: graded by its own author |

<details>
<summary>The grades per criterion (its weight in brackets)</summary>

**What the symbols mean:** ++ very good · + good · ○ satisfactory · ⊖ adequate · − poor.<br>
The number is the grade from 0.5 (best) to 5.5; "not offered" counts as 5.0. [Grading key](#grading-key)

**Alerts (25 %)**

| Product | Grade |
|---|---|
| freqtrade | + (2.3) |
| TradingAgents | − not offered |
| Ghostfolio | − not offered |
| intelligent-trading-bot | ○ (3.0) |
| AI Hedge Fund | − not offered |
| Portfolio Performance | − not offered |
| Telegram Crypto Alerts | + (2.5) |
| CaSa | ++ (1.3) |

**Openness about signals (10 %)**

| Product | Grade |
|---|---|
| freqtrade | ++ (1.5) |
| TradingAgents | + (2.5) |
| Ghostfolio | − not offered |
| intelligent-trading-bot | + (2.0) |
| AI Hedge Fund | + (2.5) |
| Portfolio Performance | − not offered |
| Telegram Crypto Alerts | ⊖ (4.5) |
| CaSa | ++ (1.0) |

**Proven effect (10 %)**

| Product | Grade |
|---|---|
| freqtrade | ⊖ (4.0) |
| TradingAgents | ⊖ (4.0) |
| Ghostfolio | − not offered |
| intelligent-trading-bot | ⊖ (4.0) |
| AI Hedge Fund | ⊖ (4.5) |
| Portfolio Performance | − not offered |
| Telegram Crypto Alerts | ⊖ (4.5) |
| CaSa | ○ (3.5) |

**Your portfolio and plan (20 %)**

| Product | Grade |
|---|---|
| freqtrade | ⊖ (4.0) |
| TradingAgents | ⊖ (4.0) |
| Ghostfolio | + (1.8) |
| intelligent-trading-bot | − not offered |
| AI Hedge Fund | ⊖ (4.0) |
| Portfolio Performance | ++ (1.5) |
| Telegram Crypto Alerts | − not offered |
| CaSa | + (1.8) |

**Data and analysis (15 %)**

| Product | Grade |
|---|---|
| freqtrade | + (2.5) |
| TradingAgents | + (2.0) |
| Ghostfolio | + (2.3) |
| intelligent-trading-bot | ○ (3.0) |
| AI Hedge Fund | + (2.5) |
| Portfolio Performance | ○ (3.0) |
| Telegram Crypto Alerts | ○ (3.3) |
| CaSa | ○ (3.0) |

**AI second opinion (10 %)**

| Product | Grade |
|---|---|
| freqtrade | ⊖ (4.0) |
| TradingAgents | + (2.0) |
| Ghostfolio | ○ (3.5) |
| intelligent-trading-bot | ⊖ (4.0) |
| AI Hedge Fund | + (2.0) |
| Portfolio Performance | ⊖ (4.0) |
| Telegram Crypto Alerts | − not offered |
| CaSa | ++ (1.5) |

**Handling (10 %)**

| Product | Grade |
|---|---|
| freqtrade | ○ (3.5) |
| TradingAgents | ○ (3.0) |
| Ghostfolio | + (2.5) |
| intelligent-trading-bot | ⊖ (4.0) |
| AI Hedge Fund | ○ (3.5) |
| Portfolio Performance | ○ (3.0) |
| Telegram Crypto Alerts | ○ (3.0) |
| CaSa | ○ (2.7) |

</details>

¹ The AI answers through the Claude API are optional and cost about 0.30 USD (Sonnet) to 1.40 USD (Opus) each; the
Guide as a file for an AI app of your choice (ChatGPT, Claude or another provider) costs nothing in CaSa; the app may have fees or limits.
² Needs API keys: AI Hedge Fund for its data (Financial Datasets, paid) and a model; TradingAgents for a model
provider.
³ Free to run yourself (Docker); Ghostfolio Premium is a paid cloud offering.
⁴ The desktop program is free; the mobile app has an optional paid Premium for dashboards.
⁵ Free to run yourself; managed hosting by its author for a fee.

**In short:**

- **freqtrade** – a crypto trading bot that buys and sells by itself. Controlled through Telegram or a web UI, with
  messages about its own trades. Backtesting, dry-run and tools that find lookahead bias; whether a strategy works
  is up to you. Live data from many exchanges, crypto only. FreqAI is machine learning for strategies, not an AI that
  explains. Docker or Python; strategies are written in Python.
- **TradingAgents** – an AI research assistant in the terminal (version 1.0 since November 2026). Every figure in an
  answer names its source. It settles each past decision against the S&P 500 after a fixed time and recalls the
  lesson before the next analysis; a portfolio review works on holdings it has read. It does not trade and sends no
  alerts.
- **Ghostfolio** – a portfolio tracker as a web app. Transactions on several accounts, total return with dividends,
  checks for risks in the portfolio, import and export. No price alerts or signals in its feature list; an
  experimental server lets an AI client read the portfolio, import activities and update cash balances.
- **intelligent-trading-bot** – machine-learning signals, mainly crypto. Short Telegram texts with a score; scripts
  for backtests with walk-forward prediction. No portfolio. A framework: models must be trained, set up in
  configuration files and Python.
- **AI Hedge Fund** – AI investor agents, for learning only (its own words). Paper trading with fake money and
  backtests show how its funds would have done; no alerts, your real holdings are not part of it. Terminal app; data
  and model need API keys.
- **Portfolio Performance** – a desktop program for your portfolio (Windows, Mac, Linux) with a mobile app. Imports
  the PDF statements of many brokers, performance with dividends, many accounts. No price alerts or stop and target
  prices. An experimental MCP endpoint (off by default) lets an AI assistant read and change parts of the data.
- **Telegram Crypto Alerts** – crypto price and indicator alerts in Telegram (RSI, MACD, Bollinger Bands, averages;
  prices from Binance). Its README says nothing about what the indicator alerts are worth. No portfolio, no AI.
- **CaSa** – alerts and decisions for private investors. One Telegram message with chart, reason and buttons; alarms
  ring, infos arrive silently. The price signals were backtested (Activity>6 in an earlier form), and every alarm that points up or down says that none had a
  proven edge; journals of its own calls against the market. Your buys in euro for stocks, ETFs and crypto,
  dividends, plans checked every hour (the stop at the daily close); buys recorded by hand. Free data that can be a day late. Setup with a Windows
  installer (2–5 minutes), one line in the terminal on Linux and Mac, or a Raspberry Pi image (about 20 minutes) and your own Telegram bot.

## Test table: commercial apps

| Product and price | Quality rating |
|---|---|
| **Seeking Alpha**<br>about 300 USD a year ⁶ | **GOOD**<br>(2.5) |
| **Simply Wall St**<br>0 to about 21.50 USD a month ⁶ | **GOOD**<br>(2.5) |
| **TradingView**<br>0 to 199.95 € a month ⁷ | **GOOD**<br>(2.5) |
| **Scalable Capital**<br>app free ⁸ | **SATISFACTORY**<br>(2.9) |
| **TrendSpider**<br>about 82 to 321 USD a month ⁹ | **SATISFACTORY**<br>(3.0) |
| **getquin**<br>0 to 149.99 € a year ⁷ | **SATISFACTORY**<br>(3.1) |
| **Parqet**<br>0 to 29.99 € a month ⁷ | **SATISFACTORY**<br>(3.2) |
| **Finanzfluss Copilot**<br>0 to 69.99 € a year ⁷ | **ADEQUATE**<br>(3.6) |
| **CaSa**<br>free ¹ | not ranked: graded by its own author |

<details>
<summary>The grades per criterion (its weight in brackets)</summary>

**What the symbols mean:** ++ very good · + good · ○ satisfactory · ⊖ adequate · − poor.<br>
The number is the grade from 0.5 (best) to 5.5; "not offered" counts as 5.0. [Grading key](#grading-key)

**Alerts (25 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | ○ (3.0) |
| Simply Wall St | + (2.5) |
| TradingView | + (2.0) |
| Scalable Capital | ○ (3.0) |
| TrendSpider | + (2.5) |
| getquin | ⊖ (4.5) |
| Parqet | − not offered |
| Finanzfluss Copilot | − not offered |
| CaSa | ++ (1.3) |

**Openness about signals (10 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | + (2.0) |
| Simply Wall St | + (2.5) |
| TradingView | ○ (3.0) |
| Scalable Capital | − not offered |
| TrendSpider | + (2.0) |
| getquin | − not offered |
| Parqet | − not offered |
| Finanzfluss Copilot | − not offered |
| CaSa | ++ (1.0) |

**Proven effect (10 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | + (2.0) |
| Simply Wall St | ⊖ (4.5) |
| TradingView | ⊖ (4.5) |
| Scalable Capital | − not offered |
| TrendSpider | ⊖ (4.0) |
| getquin | − not offered |
| Parqet | − not offered |
| Finanzfluss Copilot | − not offered |
| CaSa | ○ (3.5) |

**Your portfolio and plan (20 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | ○ (3.0) |
| Simply Wall St | + (1.8) |
| TradingView | ○ (3.3) |
| Scalable Capital | + (2.0) |
| TrendSpider | ⊖ (4.5) |
| getquin | ++ (1.3) |
| Parqet | ++ (1.2) |
| Finanzfluss Copilot | ++ (1.5) |
| CaSa | + (1.8) |

**Data and analysis (15 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | + (1.8) |
| Simply Wall St | + (2.0) |
| TradingView | ++ (1.2) |
| Scalable Capital | + (2.5) |
| TrendSpider | + (2.0) |
| getquin | + (2.3) |
| Parqet | + (2.3) |
| Finanzfluss Copilot | + (2.5) |
| CaSa | ○ (3.0) |

**AI second opinion (10 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | ○ (3.0) |
| Simply Wall St | ○ (3.0) |
| TradingView | + (2.5) |
| Scalable Capital | + (2.0) |
| TrendSpider | ○ (3.0) |
| getquin | + (2.0) |
| Parqet | + (2.5) |
| Finanzfluss Copilot | − not offered |
| CaSa | ++ (1.5) |

**Handling (10 %)**

| Product | Grade |
|---|---|
| Seeking Alpha | + (2.0) |
| Simply Wall St | + (1.8) |
| TradingView | + (1.8) |
| Scalable Capital | ++ (1.5) |
| TrendSpider | ○ (3.0) |
| getquin | ++ (1.5) |
| Parqet | ++ (1.5) |
| Finanzfluss Copilot | ++ (1.5) |
| CaSa | ○ (2.7) |

</details>

⁶ From reviews. ⁷ From the pricing page, with yearly payment. ⁸ A broker: the app, its price alerts and quotes are
free with an account; the page names no price for Agentic Investing, and the AI assistant has its own cost.
⁹ List price; the page showed discounts.

**In short:**

- **Seeking Alpha** – ratings and research on US-listed stocks. Its quant ratings grade a stock within its sector,
  every day, and a page shows how they did. Analyst estimates and news. Alerts by e-mail on news and rating changes.
  The AI report is not checked by an editor and does not know your plan. Stocks outside the USA only as ADR.
- **Simply Wall St** – the "snowflake": a public model of 30 pass/fail checks, data from S&P Global, worldwide. Your
  own Narrative per stock links a story to a forecast and a fair value; Smart Updates tell you when it becomes
  actionable, and daily alerts cover results, dividends, valuation and insider trades. The Portfolio Command Center
  (since February 2026) brings tracking, performance and risk together. Its fair value comes from a cash-flow model
  that reacts strongly to the assumed growth; we found no record of how its scores did.
- **TradingView** – the best charts and the widest coverage, screeners for stocks, ETFs and crypto. Alerts in the app
  or by a paid webhook (not in Telegram): 3 price alerts free, 20 to 1,000 in the paid plans, alerts on indicators
  only in paid plans. AI Copilot (included in the top plan, a paid add-on in the others) creates and changes alerts
  and suggests them; an MCP server (public beta since September 2026, 10 to 500 requests a day in paid plans) lets AI
  assistants read data and manage watchlists and alerts. A strategy tester for your own scripts; its ratings and
  automatic patterns come without a record.
- **Scalable Capital** – a broker. Price alerts by push in the app and the browser. Since August 2026 "Agentic
  Investing": an AI assistant (ChatGPT, Claude and others) reads holdings and cash, sets price alerts, edits
  watchlists and prepares orders, each order approved in the app. Only your holdings at Scalable; no signals.
- **TrendSpider** – automatic chart patterns and trend lines, mainly US stocks. 10 to 400 alerts that expire after
  30 to 365 days; backtests of your own rules built in. We found no tracking of your own buys on its plan page.
  An AI assistant with 25 messages a month.
- **getquin** – a portfolio app with broker sync for many providers. An AI analysis of your
  portfolio comes with Premium, unlimited use of its AI agents with Wealth, and ChatGPT or Claude can read them. No price alerts you set yourself, only automatic push messages on
  large moves (its help page).
- **Parqet** – a portfolio tracker in German. Split by sector, region and currency, an X-ray, a dividend
  calendar, automatic sync with your broker; your portfolio can be connected to Claude or ChatGPT. No price alerts
  in its plan table and no signals (not its job).
- **Finanzfluss Copilot** – a portfolio and finance overview in German. Connects 350+ banks and brokers, PDF import,
  dividend dashboard and calendar. We found no price alerts and no AI on its pages.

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
read for CaSa; commercial apps whose plan or help pages could be read, including portfolio apps and a broker that
lets AI assistants work with your account. Not in the test: Morningstar Investor and Aktienfinder (their pages gave no
text, only reviews), TipRanks and CoinStats (not every criterion could be checked from their public pages).

**Alerts: 25 %.** Alerts on your phone about your assets: what a message contains (chart, reason, what to do), the
channel, limits on the number of alerts and whether they expire.

**Openness about signals: 10 %.** Does the tool explain how its signals or ratings are made, and does it say when a
signal has no proven edge?

**Proven effect: 10 %.** Is there evidence that the signals help: 1–1.5 for an edge shown on data not used to build
the signal, with a public record; 2 for a public record of how the ratings did; 3.5 for signals that were tested
without an edge and calls that are tracked against the market; 4–4.5 for untested signals or no record; 5 for no
signals. A tool's own record counts, not the user's strategies. CaSa's 3.5 rests on its published backtest
([backtest.md](backtest.md)): eight alerts and twelve further ideas tested on up to ten years of prices with rules fixed
in advance, none with an edge.

**Your portfolio and plan: 20 %.** Your buys with profit and loss, stocks and crypto together, dividends, a split of
the portfolio, a plan with buy zone, sell zone and stop that is watched for you, import from a broker.

**Data and analysis: 15 %.** How complete and how fast the data is, which markets, fundamentals, charts, screeners.

**AI second opinion: 10 %.** An AI that knows your holdings, plan and rules, reads current news, and whose cost is
clear.

**Handling: 10 %.** Setup, daily use, help texts, language.

**Grades.** From 0.5 (very good) to 5.5 (poor); the quality rating is the weighted mean. A function a tool does not
offer, or that we found nowhere on its pages, counts as poor (5.0), because the job then needs a second tool. No
devaluations were used. The price is listed but not part of the quality rating.

**Limits.** Graded from documentation, plan and help pages, press releases and source code, not from weeks of use.
Prices as shown on 20/12/2026, rounded. Checked again on 26/12/2026: the prices of TradingView, TrendSpider, Parqet, getquin and
Finanzfluss Copilot; Simply Wall St and Seeking Alpha show no prices on their pages. CaSa is graded by its own author, so it has no quality rating and no rank. Every release of any
tool can change the facts.

**Next:** [Do the alerts predict anything? What the backtest says](backtest.md)
