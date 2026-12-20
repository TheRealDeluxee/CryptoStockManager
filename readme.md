![CaSa](logo.png)

# CaSa

**C**rypto **a**nd **S**tock **A**lert

CaSa watches your cryptocurrencies and stocks, analyses them with technical indicators and sends alerts, charts and daily summaries to **Telegram**. The same Telegram chat is used to control the program: run analyses on demand, record buys and sells, switch alarms on and off, plan important dates and, if you like, ask ChatGPT or Claude for a second opinion.

## Contents

- [Why CaSa?](#why-casa)
- [How does CaSa work?](#how-does-casa-work)
- [What does CaSa do?](#what-does-casa-do)
- [Latest Version](#latest-version)
- [Learn More](#learn-more)
  - [Features](docs/features.md)
  - [Installation](docs/installation.md)
  - [Telegram commands](docs/commands.md)
  - [Understanding alerts and charts](docs/alerts.md)
  - [Configuration](docs/configuration.md)
  - [Project structure](docs/project-structure.md)
  - [Roadmap](docs/roadmap.md)
  - [Comparison with other tools](docs/comparison.md)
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

![CaSa alert in Telegram on iPhone and Apple Watch](docs/telegram_phone_watch.png)

## How does CaSa work?

**More context. Clearer messages. No subscription.**

CaSa checks your chosen stocks and cryptocurrencies at scheduled times and sends the results to Telegram.

- **Put moves in context.** CaSa analyses trend, momentum and trading volume. For stocks, it also compares performance with the index and sector.
- **Understand the alert.** Each message shows what triggered it, with a chart, a short summary and a numbered list of the underlying figures.
- **Choose what reaches you.** Set each signal to an alarm, an informational update or off, separately for stocks and crypto.
- **Run it yourself.** CaSa runs on your Windows or Linux PC or a Raspberry Pi, with free market data from Yahoo Finance and CoinGecko. No CaSa account, no subscription.

In the latest backtest no signal had a proven edge, and every message says so: a signal is a reason to look closer, the AI request gives more information, and the decision is always yours. An alarm journal records every alarm and reports monthly how the price moved afterwards compared with the market. See [alerts and backtests](docs/alerts.md) for results and limitations.

## What does CaSa do?

- **Market alerts:** notifications when your chosen signals are triggered.
- **Plans and limits:** alerts for buy zones, sell zones, stop levels and position loss limits. CaSa never places trades.
- **Risk in plain numbers:** `/analyse`, plan alerts and the Guide show a risk class from 1 to 7 based on five years of prices, compared with the world stock market, and what your position would lose at its stop or in a fall like the largest of five years, in euro.
- **Portfolio tracking:** record purchases and sales in Telegram and receive evening summaries of your holdings and profit or loss.
- **Dates and reminders:** upcoming earnings where dates are available, plus your own events.
- **Optional AI research:** the Guide request as one file for ChatGPT or Claude (🤖 Guide (File)), the answer in English, German or French. With your own Claude API key, Claude interprets CaSa's data, researches relevant news and the industries driving demand for a company's products and services, and suggests plans directly in Telegram. Save a suggested plan or the coming dates with one tap. Each API answer shows its usage cost.

Prices are displayed in EUR (the chart of a stock quoted outside the euro in the currency of its exchange, the euro values in the legend). Portfolio records are stored locally; commands and notifications pass through Telegram. Optional Claude API requests send asset analysis and position details to Anthropic. API usage is billed separately by Anthropic.

CaSa provides signals and context, not investment advice. You decide how to act.

**You need:**

- A **Windows or Linux computer**, or for day and night a **Raspberry Pi** 4 or 5 (a small, cheap computer), and internet
- **Telegram** on your phone
- Optional: a **Claude API key** for the AI answers in Telegram (billed by Anthropic)

<p><br>
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/%E2%AC%87%20Install%20now-Windows%20%C2%B7%20Linux-1e8449?style=for-the-badge" alt="Install now – Windows · Linux" height="40"></a>
</p>
Try it out: installed in 2–5 minutes, once Telegram is installed and your bot is created (with @BotFather).

## Latest Version

**Version 0.1.23** – all changes in [CHANGELOG.md](CHANGELOG.md)

- **At a glance** in `/analyse`, plan and date alerts and below the Guide's short verdict: CaSa's own risk class 1–7, the largest fall of five years, market stress or mood, your position in euro and the price levels of your plan
- Signals and figures only on finished trading days; the price of a running day is shown as `Intraday`
- Chart: a finer volume profile from hourly bars with the value area and the price with the most volume (POC); support and resistance as bands, the next zones as lines
- Stocks quoted outside the euro are analysed and charted in the currency of their exchange; position, profit and loss stay in euro

Earlier versions: [CHANGELOG.md](CHANGELOG.md)

## Learn More

| Page | Content |
|---|---|
| [Features](docs/features.md) | Everything CaSa can do: analysis, alarms, charts and messages, portfolio, planning and research |
| [Installation](docs/installation.md) | Option A: manual installation (2–5 minutes on Windows), to try CaSa out or run it on a computer you already have · Option B: CaSa image for the Raspberry Pi (about 20 minutes; hardware, step by step, daily use) |
| [Telegram commands](docs/commands.md) | Every command with its options |
| [Understanding alerts and charts](docs/alerts.md) | When CaSa sends what, score 1–10, the short sentences, figure list, chart, alarms and infos with their backtest results, evening summary and trading result |
| [Configuration](docs/configuration.md) | Your files in the folder `data`: `config.ini`, `assets.ini`, `strategy.txt`, `events.ini`, `planalert.ini`, `transactions.csv`, `ai_prompt.txt`, `alarm_journal.csv`, `guide_journal.csv`, `pattern_labels`, `logfile.txt` |
| [Project structure](docs/project-structure.md) | The program files and folders and what each one does |
| [Roadmap](docs/roadmap.md) | What is planned next, what is done and what is not planned |
| [Comparison with other tools](docs/comparison.md) | CaSa next to six open-source projects and five commercial apps, graded like a consumer test: what only CaSa combines and where others are better |

## Known Limitations

- The free CoinGecko API has rate limits and no daily candles (open/high/low); crypto analysis uses closing prices only (only the volume profile in the chart takes hourly and daily candles from Binance's free public data). It also gives only about one year of history: the 50- and 200-week averages for the AI come from Yahoo, so far only for Bitcoin, Ethereum, Solana, XRP, Chainlink and NEAR (other cryptos: "not available").
- The hourly analysis is only scheduled for crypto; stocks are analysed daily.
- `/restart` reloads the files (config, assets, dates, transactions), but not the program code. A new version: with the CaSa image `/update` installs it and restarts CaSa by itself; on Windows start `install_casa.bat` again, then CaSa with `start_casa.bat`.
- The program remembers sent alarms and date reminders only while it is running; after a full restart (not `/restart`), an alarm or reminder of the same day can be sent again.
- Quarterly results dates come from Yahoo. Right after a report Yahoo often does not know the next date yet; it is picked up automatically as soon as it is announced. Some stocks (e.g. BAE Systems) have no date on Yahoo.
- While an analysis is running, Telegram commands are processed afterwards.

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
