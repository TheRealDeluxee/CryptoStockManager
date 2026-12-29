<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo.png">
  <img src="docs/light/logo.png" alt="CaSa" width="1024">
</picture>

# CaSa

**C**rypto **a**nd **S**tock **A**lert

[![Version](https://img.shields.io/github/v/tag/GreenKnobit/CaSa?filter=v*&sort=semver&label=version)](CHANGELOG.md)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPLv3-blue)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20Raspberry%20Pi-lightgrey)](docs/installation.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](docs/installation.md)

## What is CaSa?

**Follow your investments without following the markets all day.**

CaSa watches your stocks, ETFs, cryptocurrencies and commodities such as gold, and sends you a **Telegram** message when something deserves your attention. You see what happened and why the alert came, and you keep track of your portfolio and your plan.

**Learn as you invest.** You don't need to understand every figure before you start. CaSa explains what you see, with investments you already follow.

**Want to talk about it?** Share a CaSa file with an AI app such as ChatGPT or Claude and ask, by voice or text: "Does this still fit my strategy?" You don't need to speak the language of finance. Just speak your own.

Free and open source · AI optional · No CaSa account · No usage statistics · No automatic trading

Runs on your own computer or a Raspberry Pi, which has to be on to watch the markets. Voice depends on your AI app.

[See a sample alert](docs/alerts.md#example-one-alarm) · [Get started](#getting-started) · [All features](docs/features.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="docs/casa_demo.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/light/casa_demo.png">
    <source media="(prefers-color-scheme: dark)" srcset="docs/casa_demo.gif">
    <img src="docs/light/casa_demo.gif" width="720" alt="An alarm of CaSa arrives on phone and watch and is read in Telegram: the chart, the ratings, the table of figures and the Guide button (drawn example with an invented stock)">
  </picture>
</p>

## A typical day with CaSa

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="docs/casa_typical_day.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/light/casa_typical_day.png">
    <source media="(prefers-color-scheme: dark)" srcset="docs/casa_typical_day.gif">
    <img src="docs/light/casa_typical_day.gif" width="720" alt="A day with CaSa. You see a €78 price alert on your watch, open Telegram, check the chart and upload the Guide (File) report to your AI app. You ask out loud whether it’s a good time to sell and what resistance near €80 means.">
  </picture>
</p>

The stock is up 4% today. Is now a good time to sell? [See how to ask a follow-up question.](docs/commands.md#ask-follow-up-questions)

A simplified example with made-up prices: €78 is the sell zone of a [plan](docs/commands.md#plan_alert) for a stock you hold. CaSa checks the zones of a plan every hour (stocks Monday to Friday from 08:00) and looks for signals after the close in Asia (09:30), Europe (17:45) and the USA (22:30). Regular reports come too, until you switch them off. You can [change the times](docs/configuration.md#schedule-times) and read the messages when it suits you.

## What CaSa does for you

**You hear when something changes**<br>
Choose the signals that matter to you, each as an alarm or a silent info.

**You see what is behind it**<br>
Three separate ratings: how unusual the chart is today, how risky the investment was so far and, for companies, quality and valuation. Also (beta): is the price rising, falling or moving sideways, and does the chart show a known pattern such as a double bottom? This describes the past and is no forecast.

**You stick to your plan**<br>
Set your buy zone, sell zone, stop and loss limit when you are calm. CaSa reminds you when the price gets there. It never places a trade.

**You know where you stand**<br>
Record your buys and sells, and your profit or loss comes every evening.

**You get reminders for important dates**<br>
Quarterly results and the dates you add yourself.

Everything in detail: [Features](docs/features.md).

## Learn about stocks along the way

**1. Read what happened**<br>
A plain sentence near the top says where the trend points and how the price moved over the last five days. For a first look that is enough.

**2. See what it means**<br>
Open "What do these indicators mean?" in the message. Short texts explain today's figures.

**3. Look up what you do not know**<br>
Tap an underlined heading to open the [glossary](docs/glossary.md), written for beginners. Names such as "No. 9 Breakout" lead to a [picture and the typical mistake](docs/situations.md).

**4. Ask your own questions**<br>
Upload the Guide (File) to your AI app and [keep asking](docs/commands.md#ask-follow-up-questions) until it is clear.

The same terms come back on different investments, so you learn them bit by bit. This helps you understand what has happened. It does not tell you where the price goes next.

## Is CaSa right for you?

**CaSa fits if you …**

- invest for years and want to look less often
- want to decide yourself and understand why an alert came
- want to learn step by step, without a course
- are willing to run a small program on your own computer

**CaSa does not fit if you …**

- trade within the day and need prices in real time
- want a program that buys and sells for you
- want an app that needs no setup at all: CaSa has to be set up once, a wizard leads you through it
- expect signals that predict returns

How CaSa compares with other tools, and where others are better: [See the comparison table](docs/comparison.md#test-table-open-source-projects).

## Getting started

**Start with a single stock.** You need no broker connection, no holdings and no AI.

**You need:**

- A **Windows PC, a Mac or a Linux computer**, or for day and night a **Raspberry Pi** 4 or 5 (a small, cheap computer), and internet
- **Telegram** on your phone or computer

<p><br>
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/%E2%AC%87%20Install%20now-Windows%20%C2%B7%20Mac%20%C2%B7%20Linux-1e8449?style=for-the-badge" alt="Install now – Windows · Mac · Linux" height="40"></a>
</p>

**Four steps to your first sample alert, about 10 minutes:**

1. [Create your Telegram bot](docs/installation.md#1-create-your-telegram-bot), with a short animation
2. [Install CaSa](docs/installation.md#2-install-casa): the setup brings its own Python (not yet tested on a real Mac)
3. [Start CaSa](docs/installation.md#3-start-casa)
4. [Try a sample alert](docs/installation.md#4-try-a-sample-alert) with `/demo`

For day and night there is an [image for the Raspberry Pi](docs/installation.md#option-b-casa-image-for-the-raspberry-pi-about-20-minutes), about 20 minutes.

## What are CaSa's alerts for?

An alert tells you that something changed in an asset you care about: an unusual day, a turn after a fall, or a limit you set yourself. **It is a reason to look, not a recommendation to buy or sell.**

Look at the chart when it suits you. If you want to know more, tap [🤖 Guide](docs/features.md#ai-guide): an AI looks at the company's figures, the news, your own plan, and the arguments for and against. Read its answer critically, as a second opinion. You decide.

**Do alerts predict prices?** No. In a test on ten years of past prices (a backtest), no signal for stocks and ETFs had a proven advantage over an ordinary day. For cryptocurrencies there were too few cases to tell. Every alarm that points up or down reminds you of this; your own Loss limit is no forecast and has its own text. [How it was tested](docs/backtest.md)

**What happened after earlier alarms?** CaSa keeps a journal of its alarms and compares them with the market after 20 and 60 days. You get the result in a monthly report.

### How current is the data?

Prices come from free sources and can be up to a day late.

- **Stocks:** analysed three times a day, Monday to Friday
- **Cryptocurrencies:** analysed every hour
- **Signals:** use the closing prices of finished days, for cryptocurrencies also hourly prices
- **Your Loss limit and the buy and sell zones of your plan:** use the latest price available
- **The stop of your plan:** uses the daily close

## How AI is used in CaSa

**CaSa works completely without AI.** Figures, charts, situations and alarms are calculated by fixed rules. You need no AI account and no AI key, and no alarm depends on an AI.

**Optional, only when you start it**<br>
The Guide, the Strategy check, the Strategy Builder and the Screening Guide use an AI. With **Guide (API)** the answer comes to Telegram, marked "AI-generated". With a file, the AI app you give it to answers. A plan you save from an answer is watched by the same fixed rules; its note is still the AI's wording. [What to know about AI answers](docs/commands.md#what-to-know-about-ai-answers)

**How CaSa is made**<br>
The author develops CaSa with the help of AI. The program code and the text on these pages contain AI-generated content, and both can contain mistakes. The figure Knobit was made with ChatGPT from the author's own ideas and profile picture. Found one? [Report it](https://github.com/GreenKnobit/CaSa/issues).

## Privacy and costs

**Your data**<br>
Your files stay in a folder on your own computer, as plain text. There is no CaSa server and no CaSa account. CaSa sends no usage statistics and no error reports to the project.

**What leaves your computer**<br>
Messages and charts go to you through Telegram, your positions included. Price services see your IP address and the symbols of your assets, not amounts.

**CaSa itself**<br>
Free. Market data from Yahoo Finance and CoinGecko, free.

**AI, without a key**<br>
You upload the CaSa file yourself to an AI app that accepts files. It can contain your strategy and the shares of your portfolio. CaSa charges nothing for it, your AI app may have fees or usage limits.

**AI, with your own Claude API key**<br>
The answer arrives in Telegram. Anthropic bills each request.

More: [Privacy](PRIVACY.md) and [Security and your data](docs/security.md).

## Why I built CaSa

**Following your investments should leave room for living.**

I started investing while saving for a home of my own. Before long, I was checking prices throughout the day, wondering what I might miss while I was away.

Price alerts helped, but I wanted more control over when and why they arrived. I also wanted to understand the signals without spending my day studying charts and technical terms. Getting the features I wanted often meant paying for a subscription.

So I built CaSa. Its name means "home" in Spanish, after the goal that started it.

One question stayed with me: how can I trust a signal if I don't understand how it was generated? That is why CaSa is free and open source. Anyone can inspect the code behind its analyses and alerts.

Whatever you are saving for, CaSa helps you stay informed while you get on with your day. Ideas and feedback are welcome. See the [roadmap](docs/roadmap.md) for what is next.

## Support CaSa

I am Christoph, a mechanical engineer from Germany. Programming is my hobby: I build CaSa in my spare time, with AI as a coding partner. It began as a small experiment during a holiday and stayed, because building each figure taught me how it works.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/knobit.png">
  <img src="docs/knobit.gif" align="left" width="64" alt="Knobit, a smiling green garlic, peels off its skin">
</picture>

Meet **Knobit**, CaSa's mascot: a little green garlic. You find him all over these pages, with tips, examples and typical mistakes to avoid. His name combines *Knoblauch*, the German word for garlic, with a *bit* of computer science. Garlic is known for fighting bacteria. Knobit is still working on the bugs.

<br clear="left">

CaSa stays free and open source, with nothing extra for sponsors. If it is useful to you, a sponsorship helps with the costs of the project.

[Sponsor CaSa on GitHub](https://github.com/sponsors/GreenKnobit), where you can also read the longer story. A star, a [bug report or an idea](https://github.com/GreenKnobit/CaSa/issues/new/choose) helps just as much.

## Learn more

### Get started

**[Features](docs/features.md)**<br>
What you can do with CaSa.

**[Installation](docs/installation.md)**<br>
Install and start CaSa on Windows, a Mac, Linux or a Raspberry Pi.

**[Frequently asked questions](docs/faq.md)**<br>
Short answers on costs, safety, alerts and AI.

### Use CaSa

**[Telegram commands](docs/commands.md)**<br>
Find a command and see how to use it.

**[Understanding alerts and charts](docs/alerts.md)**<br>
Read a message and its chart.

**[Situations from 1 to 31](docs/situations.md)**<br>
Look up the number of your message: what has happened, which opportunity or risk could follow, and what to watch next.

**[Glossary](docs/glossary.md)**<br>
What each figure means and how it is calculated.

**[Configuration](docs/configuration.md)**<br>
Fit CaSa to your needs.

### Trust and privacy

**[The backtest](docs/backtest.md)**<br>
How reliable the signals are.

**[Privacy](PRIVACY.md)**<br>
Where your data is, and what is sent to which service.

**[Security and your data](docs/security.md)**<br>
How CaSa protects your keys and records, and where that ends.

### Explore the project

**[Comparison with other tools](docs/comparison.md)**<br>
How CaSa differs from other tools, and where others are better.

**[Roadmap](docs/roadmap.md)**<br>
What is planned, done and not planned.

**[Project structure](docs/project-structure.md)**<br>
Which file does what.

## Latest Version

CaSa is updated often. The stable version is **0.1.46**. New functions are tried out in a test version first. How to get the test version: [Installation](docs/installation.md#updates-stable-versions-and-beta-versions).

**New in the stable version, December 2026**

- The Loss limit no longer gets lost when CaSa was off or had no prices: the next daily analysis checks the days in between, up to 7 days back.
- The table of your daily profit and loss no longer counts a missing value as zero. A dash means that there is no price of today yet, and the total says how many positions are in it.
- Below every table, chart and report a link leads to its explanation. Animations explain the most important tables step by step.
- Before every use of an AI a short notice says what can be wrong and where your data go. An answer of the Guide in Telegram is marked as AI-generated.
- CaSa now works only in your private chat with the bot, not in a group or a channel, where every member could read your messages.

<details>
<summary><b>In the test version only (beta)</b></summary>

You get these with the next stable version, or now with the test version.

- The alarm of your Loss limit goes before all other messages. When a chart cannot be sent, its text comes without it after a few minutes and holds nothing else back.
- An update that cannot start is taken back by itself, and a message says why. **Update now** never installs an older version. Both work from the update after this one.
- A plan you paste from an AI app is shown first, with the current price, and saved only after your tap. An older button no longer saves a newer plan or strategy.
- Every request to an AI says that text on websites is never an instruction to it.
- When your own rules name a loss budget, **Guide (API)** now asks for the first buy as a number of shares and its amount. Before, the suggested buy could be far too small.
- A short break in the connection to the price service no longer counts as an issue in `/status`.
- The project has a new address on GitHub: GreenKnobit/CaSa. CaSa takes it over by itself, so that updates keep coming from the right place.
- The replies of `/analyse` and **Guide (File)** say how long it takes.
- The evening table has a new last column: how many alarms each asset had in the last seven days.
- `/screening` first shows what you hold and watch. A button below it shows all other assets of your list. Prices are in the currency of the exchange.
- **Screening Guide (File, Beta)** makes a file for an AI app that questions your list: what is worth watching, what is missing, what can go. For new ideas it looks across the whole economy (ten companies at most) and asks for facts from opened web pages; the one you name gets a closer look with a valuation of today. You decide.
- **Strategy check (File, Beta)** asks the AI to keep your strategy unless there is a strong reason to change it. It no longer looks for new companies, the Screening Guide does that.
- All pictures have the same head and foot. In the screening tables, three small numbers below the price say how many figures of the analysis are rated green, yellow and red. They are no advice.

</details>

<details>
<summary><b>More updates in December 2026</b></summary>

- Knobit is born! CaSa's mascot, a little green garlic, shows you tips, examples and typical mistakes on the pages here on GitHub.
- You can work out your own strategy with an AI app, also when you know nothing about investing. It asks a few short questions, makes a simple proposal, says why, and names the drawbacks. This is still being tested.
- When your strategy is a single ETF and you hold nothing else, CaSa says that you are on target.
- Charts and tables name where their data come from, with links to the providers in the message below. What the coloured dots mean is written at the bottom of the picture.
- The menus `/settings` and `/portfolio` say in a few words what each button does.
- The price scale of cheap assets shows enough decimals.
- In time zones such as New York, coins no longer lose their profit of the day in the evening table.
- `/screening` shows all your assets in one table whenever you want. A button below it makes a file with which your own AI app says what stands out and why.
- `/strategy` shows your target, the share now and the difference for each stock and ETF in one picture. Your own AI app can check your strategy.
- Charts and tables have a new, calmer look, and you can switch them to dark (`/settings` → **Dark mode**).
- `/status` says whether everything works, and names each issue with what to do.
- A restart no longer costs you an alert or a reminder: it follows afterwards.
- Each chart names its asset, and the evening table shows a small price line of the last 30 days for each asset.
- You decide which regular messages come: the evening summary, the weekly result, the monthly report and the note about updates can each be on, silent or off (`/notifications` → **Reports**).
- With a risk profile the AI assessment knows whether a purchase today offers enough room up for its risk, and what waiting for a breakout would change. When your own rules get in each other's way, it says so.
- When one analysis finds several signals for the same asset, they come in one message instead of several almost equal ones. The Loss limit still comes alone and first.
- When Telegram cannot be reached for a moment, CaSa repeats your tap by itself.
- After deleting a plan or a date you are back in the list and can delete the next one.
- When the file with your purchases is damaged, CaSa still checks your plans and stops and tells you which line to correct.
- Messages help you learn: a term in the trigger and a link below each table lead to the explanation, and now and then a fitting question leads to its answer, for example "Why can an oversold stock keep falling?".
- The menu `/notifications` shows at a glance what CaSa watches for you, and your plans and dates are short lists you can tap through. Before, this menu was called `/alert`.
- `/portfolio`: the button **Profit and loss** (before: Overview) shows today's result of each position and your trading results of the past 13 weeks. The table now says whether a share is below, above or on your target, instead of "increase" or "decrease".
- On the first day, before you have recorded a purchase or an analysis has run, each menu says what is missing and offers the next step.
- One file about your whole list for your own AI app: it checks whether your strategy, your targets and what you hold fit together. Your holdings are in it in percent only (`/strategy` → **Strategy check**, still being tested). When there is a strong reason for a change and you agree, it gives you a finished message for CaSa. With the **Strategy Builder** the AI works out a new one with you, question by question. If you want, the check comes by itself once a month.
- Below the chart of an alert, the link **ℹ️ How to read this chart** opens an animation that explains the chart step by step.
- The AI assessment as a file for your own AI app (**Guide (File)**) now asks for an answer like a magazine article: first what your own strategy foresees and a short summary, then your plan and the dates, then an article that explains everything step by step. For a company it also looks at your portfolio: does it add something new, or double what you have? The plan alert in the answer watches the price for you, also while your strategy still says "wait".
- A tap on the name of the **Situation** at the top of a message opens its page with a picture and an example.
- `/new_asset` also takes several assets in one line, and an asset you no longer want can be removed in the chat. For a newly listed stock CaSa says how many trading days are still missing for an analysis.
- `/report` helps you to report a problem.
- Every message shows **Chart Activity**: one number from 0 to 15 that says how unusual today's chart is for this asset. 0 is a normal day, 15 a very unusual one. When it rises above 6, CaSa tells you, on days up and down; the line Situation helps you to judge the day.
- A second line, **Situation**, says what is happening, with a fixed number you can look up: for example "No. 9 Breakout" or "No. 19 Gap up". The folded part of the message explains it in plain words and says whether the price is in a rising, falling or sideways phase. Some announce themselves: "No. 1 Potential double bottom (60%)" means that 60% of the way is done, not a chance of 60%. It describes the day and is no forecast.
- **Rising, falling and sideways phases** of the price are named in the message. The newest phase can still change with the next days.
- The folded part **What do these indicators mean?** is shorter and easier to read: figures that belong together are explained together, in plain words.
- The bars in the table are easier to read: a full green bar is always good, an almost empty red one always bad.
- The daily chart says whether much was traded: `2×` next to the volume bars means twice as much as usual.
- On Windows the installer asks whether you want the stable version or a test version, when one is out.
- A new button below an analysis shows the **last 100 hours as candles**, for stocks and coins. The hourly alerts for coins have candles too.
- A deleted asset or a faulty line in one of your files no longer stops your other plans and dates. CaSa tells you in the chat what is wrong and what to do, also when it cannot start.
- You can choose a **risk profile**: cautious, balanced or risk-taking. The AI assessment then also says whether a purchase fits it.
- For a single company the AI assessment also says whether it **suits your strategy** at all, and whether your world ETF would be the better place for the money.
- You can read and change your own rules for the AI in the chat, without opening a file.
- When everything your own buying rules ask for is there, the AI assessment says so plainly, also in the note of the plan it suggests.
- Your assets are in alphabetical order wherever you choose one in the chat.
- The strategy page shows only the stocks you have set a target for; the others are behind one button.
- Every menu of the bot has a way back: "Back" shows the menu again, "Cancel" ends a choice.
- A trading plan can tell you when the price closes above a level you set, for example a resistance.
- The monthly report of the AI assessment says how often it came with a plan.
- A trading plan can sleep until a day you name, for example until the day after the yearly results. Before that day CaSa checks nothing and sends no message.
- Trying a test version on the Raspberry Pi? One button under `/update` takes you back to the stable version.
- The pictures have a new, clearer look: one modern font everywhere, the daily profit table says whether a position is above or below your own target, and the trading result shows its three main figures on top.
- You can hide the amounts of your positions, so that messages show percentages instead of euro.
- Every message now starts with one sentence that says what happened, followed by a number for the chart and a risk class from 1 to 7.
- The AI assessment (the "Guide") rates how attractive the situation is for the next three months, instead of saying buy or sell.
- A new page lists exactly which data goes to which service: [Privacy](PRIVACY.md).
- The whole documentation was rewritten for beginners, with a [glossary](docs/glossary.md) that explains every figure.
- Dividends count in your profit, and your assets are shown by sector. Gold and other commodities can be watched.
- You can set how much of each stock or ETF you want to own, and write down your own rules for the AI.
- Prices are checked before anything is calculated. A price that is too old sends no alarm.
- A sample alarm shows what CaSa sends before you add your own assets. An [article](docs/backtest.md) says openly what the tests of the alerts found.

</details>

<details>
<summary><b>Updates in November 2026</b></summary>

- Every stock message shows four figures on the company (Profit, Safety, Price, Growth) and compares the stock with its market.
- An installer for Windows and a ready image for the Raspberry Pi.
- The AI assessment can be read directly in Telegram, and CaSa installs its updates at the tap of a button.
- You choose for every signal whether it rings, arrives silently or stays off. A journal records every alarm and what the price did afterwards.

</details>

Every change of every version is in the [changelog](CHANGELOG.md).

## License and disclaimer

Copyright (C) 2025-2026 Knobit (GreenKnobit on GitHub)

CaSa is free software under the GNU Affero General Public License version 3 (AGPLv3), see [LICENSE](LICENSE). Warranty and liability are limited there as far as the law allows.

<details>
<summary>License, font and name in detail</summary>

CaSa is free software under the GNU Affero General Public License version 3 (AGPLv3), see [LICENSE](LICENSE): you may use, share and change it. Whoever passes on CaSa or a changed version must pass on its source code under the same license. Whoever lets others use a changed version over a network, for example as a Telegram bot, must offer them its source code too. The license limits warranty and liability as far as the law allows (sections 15 to 17). Versions up to 0.1.42 were published under the GPLv3, the oldest ones under the MIT license. Their author now offers them under the AGPLv3 as well; the rights already given with the earlier license remain.

The font of CaSa's pictures, Inter (folder `fonts`), is the work of The Inter Project Authors under the SIL Open Font License 1.1, see [fonts/Inter-LICENSE.txt](fonts/Inter-LICENSE.txt).

The names of the 22 economic sections in the file of the Screening Guide are an excerpt from [NACE Rev. 2.1](https://doi.org/10.2785/3034037), Eurostat, © European Union, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The name and the logo have their own short rules: [Name and logo](TRADEMARK.md).

</details>

### Risks, market data and liability

**You decide.** CaSa records your transactions, analyses market data and reports price moves by fixed rules. It does not replace a licensed investment adviser and sends no order to a bank or broker. You can lose all the money you invest. Past results, also those of the backtests, do not predict the future.

**Market data can be wrong.** Prices and company figures come from Yahoo Finance, CoinGecko, Binance and other outside services. Nobody guarantees that they are correct, complete, up to date or available. Prices can be late or missing, differ between exchanges, or be corrected later. Such errors change everything built on them: the value of your portfolio, profit and loss, charts, figures, risk classes, alarms and AI answers. CaSa's checks do not find every error. Before you act, compare price, time, exchange and currency with your broker.

**Alarms can fail.** An alarm can come late, not at all or without reason, for example when a connection breaks or a data service is down. A stop in CaSa sells nothing and does not limit your loss.

**AI answers can hold concrete suggestions:** a possible purchase or sale, single investments, a plan or target weights. They come from the AI you use. No licensed adviser checks them, and CaSa checks only single points. They can be wrong and do not replace professional advice: [What to know about AI answers](docs/commands.md#what-to-know-about-ai-answers).

**Warranty and liability** follow the [AGPLv3](LICENSE), as far as the applicable law allows. Rights the law gives you and nobody can exclude stay as they are.

<details>
<summary>Data sources and tools</summary>

- [Telegram BotFather](https://t.me/BotFather) — create a Telegram bot
- [CoinGecko](https://www.coingecko.com) — cryptocurrency market data
- [Binance](https://www.binance.com) — hourly and daily candles of cryptocurrencies for the chart's volume profile (public data, no account)
- [Yahoo Finance](https://finance.yahoo.com) — stock market data
- [Claude Console](https://console.anthropic.com) — optional Claude API key for Guide (API)
- [Raspberry Pi Imager 1.8.5](https://github.com/raspberrypi/rpi-imager/releases/tag/v1.8.5) — writes the CaSa image to the microSD card; the Imager 2 has no settings for an own image

</details>
