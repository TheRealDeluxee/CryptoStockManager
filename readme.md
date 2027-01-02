<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo.png">
  <img src="docs/light/logo.png" alt="CaSa" width="1024">
</picture>

# CaSa

**C**rypto **a**nd **S**tock **A**lert

[![Version](https://img.shields.io/github/v/tag/GreenKnobit/CaSa?filter=v*&sort=semver&label=version)](CHANGELOG.md)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPLv3-blue)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Mac%20%7C%20Linux%20%7C%20Raspberry%20Pi-lightgrey)](docs/installation.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](docs/installation.md)

<a name="what-is-casa"></a>

**Follow your investments without following the markets all day.**

CaSa watches stocks, ETFs, crypto and commodities on your computer. When a rule you choose is met, your Telegram bot sends a chart and explains what changed.

**[Install CaSa and try a sample alert](docs/installation.md)** · [See an example](docs/alerts.md#example-one-alarm)

Free and open source. CaSa works without AI, has no broker connection and never trades. It only watches while it runs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="docs/casa_demo.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/light/casa_demo.png">
    <source media="(prefers-color-scheme: dark)" srcset="docs/casa_demo.gif">
    <img src="docs/light/casa_demo.gif" width="720" alt="An alarm of CaSa arrives on phone and watch and is read in Telegram: the chart, the ratings, the table of figures and the Guide button (drawn example with an invented stock)">
  </picture>
</p>

<a name="get-started"></a><a name="is-casa-right-for-you"></a>

## Getting started

You need Telegram, internet access and a computer. The installer handles Python.

- [Windows, Mac or Linux](docs/installation.md) · About 10 minutes. Not yet tested on a real Mac.
- [Raspberry Pi](docs/raspberry-pi.md) · About 20 minutes for a setup that starts automatically.
- [Already installed?](docs/setup-help.md) · Add your first stock, update or troubleshoot.

<a name="use-casa"></a><a name="learn-about-stocks-along-the-way"></a><a name="what-are-casas-alerts-for"></a>

## What CaSa does for you

- **Choose alerts.** Set price zones and reminders, or choose which changes deserve a notification.
- **Read the chart.** Tap a term to see an example and learn what the numbers mean.
- **Track your portfolio.** Record trades to see profit, loss and progress towards your targets.

<a name="how-current-is-the-data"></a>

**An alert is a reason to look, not a recommendation to buy or sell.** In [tests on past prices](docs/backtest.md) no signal for stocks and ETFs had a proven advantage. For cryptocurrencies there were too few cases to tell.

Prices can be a day late. Alerts can fail. A stop sends a message and cannot limit a loss. CaSa is not made for trading within the day, and you have to set it up once.

<a name="a-typical-day-with-casa"></a>

<details>
<summary>A typical day with CaSa</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="docs/casa_typical_day.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/light/casa_typical_day.png">
    <source media="(prefers-color-scheme: dark)" srcset="docs/casa_typical_day.gif">
    <img src="docs/light/casa_typical_day.gif" width="720" alt="A day with CaSa. You see a €78 price alert on your watch, open Telegram, check the chart and upload the Guide (File) report to your AI app. You ask out loud whether it’s a good time to sell and what resistance near €80 means.">
  </picture>
</p>

In this example, a stock reaches the €78 sell zone you set. Your phone shows the alert. You can [ask a follow-up question](docs/commands.md#ask-follow-up-questions) in your AI app. Prices are illustrative. CaSa never places an order.

</details>

## How AI is used in CaSa

Alerts and charts use fixed rules. For an optional second opinion, share a file with your AI app or use the paid Claude API in Telegram. [How to check an AI answer](docs/commands.md#what-to-know-about-ai-answers).

The author uses AI to help write code and documentation. Both may contain errors. Knobit was created with ChatGPT from the author's ideas and profile picture.

<a name="trust-and-privacy"></a>

## Privacy and costs

Your records are plain text files on your computer. CaSa has no central server or usage tracking. Telegram carries your messages, including position details. Price providers see your IP address and symbols. AI requests can include your strategy and holdings.

CaSa is free. Your AI app may charge fees. Anthropic bills each Guide (API) request.
[Privacy](PRIVACY.md) · [Security](docs/security.md)

<a name="explore-the-project"></a>

## Learn more

- [Features](docs/features.md) · [FAQ](docs/faq.md) · [Comparison](docs/comparison.md)
- [Telegram commands](docs/commands.md) · [Settings](docs/configuration.md)
- [Read an alert](docs/alerts.md) · [Situations](docs/situations.md) · [Glossary](docs/glossary.md)
- [The questions of your strategy, explained](docs/strategy-questions.md)
- [Roadmap](docs/roadmap.md) · [Project structure](docs/project-structure.md)

## Latest Version

Stable **0.1.48** · [What changed](CHANGELOG.md) · [Update instructions](docs/setup-help.md#updates-stable-versions-and-beta-versions)

- Your strategy is ready after six short questions. [See how](docs/commands.md#strategy).
- CaSa shows how many shares are missing to your targets and spreads new money over them.
- **Screening Guide** and **Strategy Guide** (both still being tested) help you use your own AI app. [See how](docs/commands.md#screening-guide).
- A button below the evening message shows the new alarms of the day.

**Once after the update:** if you already had a strategy, decide under `/strategy` whether an AI may get your text.

On Windows, if you come from 0.1.46 or older, use the new installer and choose your existing CaSa folder.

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

CaSa stays free and open source. If it is useful to you, a sponsorship helps with the costs of the project.

[Sponsor CaSa on GitHub](https://github.com/sponsors/GreenKnobit), where you can also read the longer story. A star, a [bug report or an idea](https://github.com/GreenKnobit/CaSa/issues/new/choose) helps just as much.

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
