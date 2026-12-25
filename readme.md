<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo.png">
  <img src="docs/light/logo.png" alt="CaSa" width="1024">
</picture>

# CaSa

**C**rypto **a**nd **S**tock **A**lert

[![Version](https://img.shields.io/github/v/tag/TheRealDeluxee/CryptoStockManager?filter=v*&sort=semver&label=version)](CHANGELOG.md)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPLv3-blue)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20Raspberry%20Pi-lightgrey)](docs/installation.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](docs/installation.md)

## What is CaSa?

**Understanding your investments can be as simple as using Telegram.**<br>
Once CaSa is set up, all you need to do is read and send messages.

CaSa is for long-term investors who want to stop checking prices all day. It monitors your stocks, ETFs and cryptocurrencies, keeps track of your portfolio and alerts you when something deserves your attention. All in a familiar **Telegram** chat.

No complicated dashboards. No financial background required. No AI subscription needed.

**Want to talk about it?** If you like, take the conversation further with an AI app such as ChatGPT or Claude. Upload a CaSa file with your figures, chart data and investment strategy, then simply speak or type:\*

- "Why did my stock fall today?"
- "Is this an opportunity or a warning sign?"
- "Does this company fit my strategy?"
- "Can you explain that in simpler terms?"

**You don't need to speak the language of finance. Just speak your own.** Learn at your own pace, with your own investments, without spending hours on websites, tables or tutorials.

**CaSa keeps watch. You ask questions. You make the decisions.**

Free and open source · AI optional · Runs on your own computer or a Raspberry Pi · No account, no usage statistics · No automatic trading

\*Voice input depends on your AI app. You decide what you upload; the file can contain your strategy and the shares of your portfolio.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/casa_demo.gif">
  <img src="docs/light/casa_demo.gif" alt="A CaSa alert arrives on iPhone and Apple Watch and is opened in Telegram: chart, figures and the Guide buttons (demo alarm)">
</picture>

## What can CaSa do for you?

**Hear when something changes**<br>
CaSa sends an alert for the signals you chose, as an alarm or a silent info.

**Understand an investment**<br>
Every message shows in one number how unusual the chart is for this asset, the company's quality and valuation, and a risk class from 1 to 7.

**Keep track of your money**<br>
CaSa records your buys and sells and sends your profit or loss every evening.

**Stick to your plan**<br>
CaSa watches your buy zone, sell zone, stop and loss limit. It never places a trade.

**Miss no date**<br>
CaSa reminds you of quarterly results and your own dates.

**Get a second opinion**<br>
CaSa prepares a request for an AI of your choice, in plain words.

**Stay up to date**<br>
CaSa tells you when a new version is out. On the Raspberry Pi one tap installs it, your files stay.

Everything in detail: [Features](docs/features.md).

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

This is a simplified example with made-up prices and the times CaSa starts with. The price alert at €78 is the sell zone of a [plan](docs/commands.md#plan_alert) for a stock you hold; the real message has a chart of 100 days and more figures. The checks after the close in Asia (09:30), Europe (17:45) and the USA (22:30) send a message only when a signal you chose appears. You read the messages when you have time, and the times are yours to change ([configuration](docs/configuration.md)).

## Learn about stocks along the way

You do not have to know the terms before you start. CaSa explains them when they come up, using an investment you follow yourself.

**1. Read what happened**<br>
A plain sentence stands near the top of each analysis: where does the trend point, and how did the price move over the last five days?

**2. See what it means**<br>
Open "What do these indicators mean?" in the message. Short texts explain today's figures, for example why a low RSI has a green bar.

**3. Look up what you do not know**<br>
Tap an underlined heading in the message to open its entry in the [glossary](docs/glossary.md). Terms such as RSI or resistance are explained there for beginners. Names such as "No. 9 Breakout" lead to a [picture and the typical mistake](docs/situations.md).

**4. Ask your own questions**<br>
Upload the Guide (File) to your AI app and [keep asking](docs/commands.md#ask-follow-up-questions) until it is clear.

The same terms come back day after day, on different investments. So you gradually learn how to deal with stocks, what the main terms mean and how to interpret market moves. This helps you understand what has happened. It does not tell you where the price goes next.

## Is CaSa right for you?

**CaSa fits if you …**

- invest for years and want to look less often
- want to understand why an alert came
- want to learn about stocks step by step, without a course
- are willing to run a small program yourself
- prefer your data on your own computer

**CaSa does not fit if you …**

- trade within the day and need prices in real time
- want a program that buys and sells for you
- want an app that works without any setup
- expect signals that predict returns

How CaSa compares with other tools, and where others are better: [Comparison](docs/comparison.md).

## Getting started

**You need:**

- A **Windows or Linux computer**, or for day and night a **Raspberry Pi** 4 or 5 (a small, cheap computer), and internet
- **Telegram** on your phone
- Optional: a **Claude API key** for AI answers directly in Telegram, and a free **CoinGecko key** if you watch many cryptocurrencies

<p><br>
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/%E2%AC%87%20Install%20now-Windows%20%C2%B7%20Linux-1e8449?style=for-the-badge" alt="Install now – Windows · Linux" height="40"></a>
</p>

Try it out: installed in 2–5 minutes, once Telegram is installed and your bot is created (with @BotFather). The [installation guide](docs/installation.md) leads you through it step by step.

## Can I trust the signals?

Use them as a reason to look, not as advice. CaSa's signals were tested on ten years of past prices (a backtest). **No signal had a proven advantage over an ordinary day**, and every alarm that points up or down says so.

What a signal does give you: you learn that something happened, with the context to judge it. An alarm journal records every alarm and reports each month how the price moved afterwards compared with the market.

- Prices come from free sources and can be a day late. Signals use the closing prices of finished trading days.
- Stocks are analysed three times a day, cryptocurrencies also every hour.

The method and the result per alert: [Do the alerts predict anything?](docs/backtest.md)

## Privacy and costs

**Your data**<br>
Your files stay in a folder on your own computer, as plain text. There is no CaSa server and no CaSa account. CaSa sends no usage statistics and no error reports to the project.

**What leaves your computer**<br>
Messages and charts go to you through Telegram, your positions included. Price services see your IP address and the symbols of your assets, not amounts.

**CaSa itself**<br>
Free. Market data from Yahoo Finance and CoinGecko, free.

**AI, without a key**<br>
Upload the CaSa file to ChatGPT, Claude or another AI app that accepts files. You can ask follow-up questions in the same chat. CaSa charges nothing for the file. Your AI app may have fees or usage limits.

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

CaSa stays free and open source, with nothing extra for sponsors. If it is useful to you, a sponsorship helps with the costs of the project.

[Sponsor CaSa on GitHub](https://github.com/sponsors/TheRealDeluxee), where you can also read the longer story. A star, a [bug report or an idea](https://github.com/TheRealDeluxee/CryptoStockManager/issues/new/choose) helps just as much.

## Learn more

### Get started

**[Features](docs/features.md)**<br>
What you can do with CaSa.

**[Installation](docs/installation.md)**<br>
Install and start CaSa on Windows, Linux or a Raspberry Pi.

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

CaSa is updated often. The stable version is **0.1.42**. New functions are tried out in a test version first. How to get the test version: [Installation](docs/installation.md#updates-stable-versions-and-beta-versions).

**New in the stable version, December 2026**

- **Chart Activity** in every message: one number from 0 to 15 that says how unusual today's chart is for this asset.
- **Situation** says in plain words what is happening, for example "No. 9 Breakout". The page [Situations](docs/situations.md) explains each one.
- `/new_asset` adds a stock, ETF, commodity or coin in the chat, without opening a file.
- `/portfolio` shows your profit and loss, your transactions and your strategy in one menu.
- `/report` helps you to report a problem.

<details>
<summary><b>In the test version only (beta)</b></summary>

You get these with the next stable version, or now with the test version.

- Charts and tables have a new, calmer look, and you can switch them to dark (`/settings` → **Dark mode**). Each chart names its asset. The evening table shows a small price line of the last 30 days for each asset.
- `/screening` shows all your assets in one table whenever you want, not only in the evening. The assets are grouped by sector, and a coloured dot marks what you hold. The button **Screening Guide (File)** makes a file with which your own AI app says what stands out and why, your own positions first.
- With a risk profile the AI assessment knows whether a purchase today offers enough room up for its risk, and what waiting for a breakout would change. When your own rules get in each other's way, it says so.
- When one analysis finds several signals for the same asset, they come in one message instead of several almost equal ones. The Loss limit still comes alone and first.
- `/status` starts with the result: "No problems found." or what needs a look. It now also checks the data CaSa loads at night and the daily jobs.
- When Telegram cannot be reached for a moment, CaSa repeats your tap by itself.
- After deleting a plan or a date you are back in the list and can delete the next one.
- The menu `/notifications` shows at a glance what CaSa watches for you, and your plans and dates are short lists you can tap through. In the stable version this menu is still called `/alert`.
- You decide which regular messages come: the evening summary, the weekly result, the monthly report and the note about updates can each be on, silent or off (`/notifications` → **Reports**).
- `/strategy` opens with a picture: your target, the share now and the difference for each stock and ETF. Everything about your strategy is on this page: check it, change it or develop a new one.
- One file about your whole list for your own AI app: it checks your strategy and your assets and looks for a few new ones. Your holdings are in it in percent only (`/strategy` → **Strategy check**). At the end it asks whether you want to change something together and gives you a finished message for CaSa. With **Develop strategy** the AI works out a new one with you, question by question. If you want, the check comes by itself once a month.
- An alert is no longer lost when CaSa restarts (an update, a power cut) while Telegram cannot be reached: it follows after the restart, with a note that it comes late.
- The AI assessment as a file for your own AI app (**Guide (File)**) now asks for an answer like a magazine article: first what your own strategy foresees and a short summary, then your plan and the dates, then an article that explains everything step by step. For a company it also looks at your portfolio: does it add something new, or double what you have? The plan alert in the answer watches the price for you, also while your strategy still says "wait".
- A tap on the name of the **Situation** at the top of a message opens its page with a picture and an example.
- `/new_asset` also takes several assets in one line, and an asset you no longer want can be removed in the chat. For a newly listed stock CaSa says how many trading days are still missing for an analysis.

</details>

<details>
<summary><b>More updates in December 2026</b></summary>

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
- Dividends count in your profit, and your stocks are shown by sector and currency. Gold and other commodities can be watched.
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

Copyright (C) 2025-2026 TheRealDeluxee

The font of CaSa's pictures, Inter (folder `fonts`), is the work of The Inter Project Authors under the SIL Open Font License 1.1, see [fonts/Inter-LICENSE.txt](fonts/Inter-LICENSE.txt).

CaSa is free software under the GNU Affero General Public License version 3 (AGPLv3), see [LICENSE](LICENSE): you may use, share and change it. Whoever passes on CaSa or a changed version must pass on its source code under the same license. Whoever lets others use a changed version over a network, for example as a Telegram bot, must offer them its source code too. CaSa comes without any warranty. Versions up to 0.1.42 were published under the GPLv3, the oldest ones under the MIT license. Their author now offers them under the AGPLv3 as well; the rights already given with the earlier license remain.

The name and the logo have their own short rules: [Name and logo](TRADEMARK.md).

**Disclaimer.** This application generates alerts based on technical indicators and market data analysis. All alerts are purely informational and require independent user evaluation. Users are solely responsible for their own investment decisions. CaSa does not recommend buying or selling any assets, nor does it provide personalized investment advice. Answers of AI tools to the 🤖 Guide (File) (`/ai_prompt`), 🤖 Guide (API) (`/ai_api_guide`, with its plan suggestion) are not investment advice either.

<details>
<summary>Data sources and tools</summary>

- [Telegram BotFather](https://t.me/BotFather) — create a Telegram bot
- [CoinGecko](https://www.coingecko.com) — cryptocurrency market data
- [Binance](https://www.binance.com) — hourly and daily candles of cryptocurrencies for the chart's volume profile (public data, no account)
- [Yahoo Finance](https://finance.yahoo.com) — stock market data
- [Claude Console](https://console.anthropic.com) — optional Claude API key for Guide (API)
- [Raspberry Pi Imager 1.8.5](https://github.com/raspberrypi/rpi-imager/releases/tag/v1.8.5) — writes the CaSa image to the microSD card; the Imager 2 has no settings for an own image

</details>
