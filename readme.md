![CaSa](logo.png)

# CaSa

**C**rypto **a**nd **S**tock **A**lert

[![Version](https://img.shields.io/github/v/tag/TheRealDeluxee/CryptoStockManager?filter=v*&sort=semver&label=version)](CHANGELOG.md)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20Raspberry%20Pi-lightgrey)](docs/installation.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](docs/installation.md)

**For long-term investors who want to stop checking prices all day.**

CaSa watches your stocks, ETFs and cryptocurrencies and sends you a **Telegram** message when something worth your attention happens.

Each alert says in plain words what changed and, for stocks, how the asset did against its market. Charts and a daily summary help you keep track of your portfolio.

From the same Telegram chat you run analyses on demand, record buys and sells, switch alerts on and off, and plan important dates. For a second opinion CaSa writes a prepared analysis file that you upload to ChatGPT or Claude (free in CaSa). With an optional Claude API key the answer comes directly in Telegram (Anthropic charges for each request).

Free and open source. No subscription. No automatic trading.

![A CaSa alert arrives on iPhone and Apple Watch and is opened in Telegram: chart, figures and the Guide buttons (demo alarm)](docs/casa_demo.gif)

## Contents

- [Why CaSa?](#why-casa)
  - [A typical day with CaSa](#a-typical-day-with-casa)
- [How does CaSa work?](#how-does-casa-work)
- [What does CaSa do?](#what-does-casa-do)
- [Latest Version](#latest-version)
- [Learn More](#learn-more)
  - [Features](docs/features.md)
  - [Installation](docs/installation.md)
  - [Telegram commands](docs/commands.md)
  - [Understanding alerts and charts](docs/alerts.md)
  - [Do the alerts predict anything? The backtest](docs/backtest.md)
  - [Configuration](docs/configuration.md)
  - [Project structure](docs/project-structure.md)
  - [Roadmap](docs/roadmap.md)
  - [Comparison with other tools](docs/comparison.md)
  - [Glossary](docs/glossary.md)
  - [Frequently asked questions](docs/faq.md)
- [Known Limitations](#known-limitations)
- [Versioning](#versioning)
- [License, Disclaimer and Links](#license)

## Why CaSa?

**Following your investments should leave room for living.**

I started investing while saving for a home of my own. Before long, I was checking prices throughout the day, wondering what I might miss while I was away.

Price alerts helped, but I wanted more control over when and why they arrived. I also wanted to understand the signals without spending my day studying charts and technical terms. Getting the features I wanted often meant paying for a subscription.

So I built CaSa. Its name means "home" in Spanish, after the goal that started it.

CaSa is free and open source. Trust matters when money is involved, so anyone can inspect the code behind its analyses and alerts.

Whatever you are saving for, CaSa helps you stay informed while you get on with your day. Ideas and feedback are welcome. See the [roadmap](docs/roadmap.md) for what is next.

### A typical day with CaSa

<p align="center">
  <img src="docs/casa_typical_day.gif" width="720" alt="An example day with CaSa in seven steps: a timeline shows when the markets are open (Japan, Europe, USA, crypto), a watch shows the time, and each step is marked as a message, on request or a background check. 08:00, message: a company reports its quarterly results tomorrow. 09:30, background check after the Tokyo close: CaSa checks your Asian stocks, a message only if a signal you chose happened. 14:20, message: an alarm, a stock you watch turned up after a long fall. 14:35, on request: you tap Guide and get a second opinion on the alarm. 17:45, background check after Europe closes. 19:00, message: how your positions did today. 22:30, background check after the US close: no signal today, so no message.">
</p>

This is an example with the times CaSa starts with. You read the messages when you have time, and the times are yours to change ([configuration](docs/configuration.md)).

## How does CaSa work?

**More context. Clearer messages. No subscription.**

CaSa checks your chosen stocks and cryptocurrencies at scheduled times and sends the results to Telegram.

- **Put moves in context.** CaSa analyses the trend, how fast the price is rising or falling (momentum) and the trading volume. For stocks, it also compares performance with the index and sector.
- **Understand the alert.** Each message shows what triggered it, with a chart, a short summary and a numbered list of the underlying figures.
- **Choose what reaches you.** Set each signal to an alarm, an informational update or off, separately for stocks and crypto.
- **Run it yourself.** CaSa runs on your Windows or Linux PC or a Raspberry Pi, with free market data from Yahoo Finance and CoinGecko. No CaSa account, no subscription.

In the latest test on past prices (backtest) no signal had a proven advantage over an ordinary day (edge), and every message says so: a signal is a reason to look closer, the AI request gives more information, and the decision is always yours. An alarm journal records every alarm and reports monthly how the price moved afterwards compared with the market. See [alerts and backtests](docs/alerts.md) for results and limitations.

## What does CaSa do?

- **Alerts:** your chosen signals, plus buy zone, sell zone, stop and loss limit. CaSa never places trades.
- **Risk in plain numbers:** a risk class from 1 to 7 and what your position could lose, in euro.
- **Portfolio:** record buys and sells in Telegram; an evening summary with your profit or loss.
- **Dates:** earnings reminders and your own events.
- **Optional AI:** a prepared file for ChatGPT or Claude, or with a Claude API key the answer directly in Telegram (billed by Anthropic); save a suggested plan with one tap.

Your records stay on your computer. Messages and charts reach you through Telegram, and only optional Claude requests go to Anthropic (billed by Anthropic). All
features: [docs/features.md](docs/features.md). CaSa provides signals and context, not investment advice. You decide
how to act.

**You need:**

- A **Windows or Linux computer**, or for day and night a **Raspberry Pi** 4 or 5 (a small, cheap computer), and internet
- **Telegram** on your phone
- Optional: a **Claude API key** for the AI answers in Telegram (billed by Anthropic)

<p><br>
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/%E2%AC%87%20Install%20now-Windows%20%C2%B7%20Linux-1e8449?style=for-the-badge" alt="Install now – Windows · Linux" height="40"></a>
</p>
Try it out: installed in 2–5 minutes, once Telegram is installed and your bot is created (with @BotFather).

## Latest Version

**Version 0.1.37** – all changes in [CHANGELOG.md](CHANGELOG.md)

- Calmer charts: the Bollinger Bands as two thin grey lines, the phase band (beta) flatter with a thin line between two phases
- From 0.1.36: beta versions for those who want new functions earlier (`betaupdates = yes` in `config.ini`, see [Configuration](docs/configuration.md)); everyone else gets stable versions only
- From 0.1.34: the score is now called **Chart score** and says what raises and lowers it today; heavy trading without a clear price direction no longer raises it
- From 0.1.34: clearer sentences on the market (each number with its time span) and on the company (compared with its sector, both valuation figures named)
- From 0.1.32: messages with a headline per paragraph (Trend, Chart score, Market, Company); new page [Glossary](docs/glossary.md): the short names of the messages in plain words
- From 0.1.31: messages without "buy" or "sell" for CaSa's own signals; new page [Frequently asked questions](docs/faq.md)
- From 0.1.28: demo alarm (Settings → **Demo** or `/demo 30`), a sample alarm marked as a demo, to show or record CaSa
- From 0.1.28: new page [Do the alerts predict anything?](docs/backtest.md): the backtest of the alerts, its limits and the research behind it

Earlier versions: [CHANGELOG.md](CHANGELOG.md)

## Learn More

| Page | Content |
|---|---|
| [Features](docs/features.md) | Everything CaSa can do: analysis, alarms, charts and messages, portfolio, planning and research |
| [Installation](docs/installation.md) | Option A: manual installation (2–5 minutes on Windows), to try CaSa out or run it on a computer you already have · Option B: CaSa image for the Raspberry Pi (about 20 minutes; hardware, step by step, daily use) |
| [Telegram commands](docs/commands.md) | Every command with its options |
| [Understanding alerts and charts](docs/alerts.md) | When CaSa sends what, score 1–10, the short sentences, figure list, chart, alarms and infos with their backtest results, evening summary and trading result |
| [Do the alerts predict anything? The backtest](docs/backtest.md) | How CaSa's signals were tested on ten years of prices, the result per alert, what research says, and what an alert is therefore for: a notice, not a recommendation |
| [Configuration](docs/configuration.md) | Your files in the folder `data`: `config.ini`, `assets.ini`, `strategy.txt`, `events.ini`, `planalert.ini`, `transactions.csv`, `ai_prompt.txt`, `alarm_journal.csv`, `guide_journal.csv`, `pattern_labels`, `logfile.txt` |
| [Project structure](docs/project-structure.md) | The program files and folders and what each one does |
| [Roadmap](docs/roadmap.md) | What is planned next, what is done and what is not planned |
| [Glossary](docs/glossary.md) | The short names in the messages in plain words: Lynch type, Score > 6, RSI14, vsSMA200, R1/S1, FIFO, backtest, edge and the rest of the figure list |
| [Security and your data](docs/security.md) | Where your data is, what is sent to which service, how CaSa protects your keys, and what remains your part; how to report a security problem |
| [Frequently asked questions](docs/faq.md) | Short answers: costs, safety, what the alerts and the score mean, AI and where your data is |
| [Comparison with other tools](docs/comparison.md) | CaSa next to seven open-source projects and eight commercial apps, graded like a consumer test: what only CaSa combines and where others are better |

## Known Limitations

- Free market data: prices can be a day late, and crypto is analysed on closing prices only.
- Stocks are analysed three times a day (09:30, 17:45 and 22:30, your choice) on the closing prices of finished trading days; crypto also every hour.
- No signal had a proven edge in the backtests; see [alerts and backtests](docs/alerts.md).
- Details: [features, known limitations](docs/features.md#known-limitations).

## Versioning

CaSa uses [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`). The version is set in `main.py` (`VERSION`) and shown in the start message; each release is tagged in Git (e.g. `v0.1.10`). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

Copyright (C) 2025-2026 TheRealDeluxee

CaSa is free software under the GNU General Public License version 3 (GPLv3), see [LICENSE](LICENSE): you may use, share and change it; whoever passes on CaSa or a changed version must pass on its source code under the same license. CaSa comes without any warranty.

## Disclaimer

This application generates alerts based on technical indicators and market data analysis. All alerts are purely informational and require independent user evaluation. Users are solely responsible for their own investment decisions. CaSa does not recommend buying or selling any assets, nor does it provide personalized investment advice. Answers of AI tools to the 🤖 Guide (File) (`/ai_prompt`), 🤖 Guide (API) (`/ai_api_guide`, with its plan suggestion) are not investment advice either.

## Links

- [Telegram BotFather](https://t.me/BotFather) — create a Telegram bot
- [CoinGecko](https://www.coingecko.com) — cryptocurrency market data
- [Binance](https://www.binance.com) — hourly and daily candles of cryptocurrencies for the chart's volume profile (public data, no account)
- [Yahoo Finance](https://finance.yahoo.com) — stock market data
- [Claude Console](https://console.anthropic.com) — optional Claude API key for Guide (API)
- [Raspberry Pi Imager 1.8.5](https://github.com/raspberrypi/rpi-imager/releases/tag/v1.8.5) — writes the CaSa image to the microSD card (Option B); the Imager 2 has no settings for an own image
