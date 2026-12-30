# Which tool fits you?

[← Back to the README](../readme.md)

**CaSa sends alerts for stocks, ETFs and crypto to Telegram.** When something changes, you get a chart and the reason in plain words.

You can also set your own prices. CaSa then tells you when the price turns up after your buy zone or closes below your stop, and when an asset you hold reaches your sell zone.

| I want to… | Try |
| --- | --- |
| Get alerts with a chart in Telegram | [CaSa](alerts.md#example-one-alarm) |
| See upcoming dividends | [Parqet](https://faq.parqet.com/en/articles/870896-dividend-calendar-see-upcoming-dividends-and-sync-them-with-your-calendar) |
| Import PDF statements from my bank or broker | [Portfolio Performance](https://help.portfolio-performance.info/en/reference/file/import/pdf-import/) |
| Draw trend lines and set alerts on them | [TradingView](https://www.tradingview.com/support/solutions/43000763315-getting-started-with-technical-alerts/) |
| Compare a stock's price with its estimated value | [Simply Wall St](https://support.simplywall.st/hc/en-us/articles/18704502231055-Understanding-the-Portfolio-Holdings-Page) |
| Let a program trade crypto by itself | [freqtrade](https://www.freqtrade.io/en/stable/) |

CaSa's author chose these examples. This is not a test by an independent organisation. Some functions of the other tools may need a paid plan.

**Already use a portfolio tracker?** Use CaSa beside it. Most alerts work without recording your buys. Alerts about your own position need them, such as the sell zone.

## Your data

- **Stored on your computer.** There is no central CaSa server and no usage tracking. The files are not encrypted, so keep the folder private.
- **AI is optional.** Alerts, charts and your own price plans work without it.
- **You decide what an AI gets.** A request can include your holdings and strategy. **Guide (File)** gives you a file to read and edit before you share it. **Guide (API)** sends the request straight to Anthropic when you ask for it.
- **You can hide amounts.** `/settings` → **Privacy** replaces quantities, average costs and position values with percentages. It has one switch for messages and one for AI requests, both off at first. Asset names, your strategy text and what you type or ask for with `/record` and `/transactions` stay as they are. [What stays visible](../PRIVACY.md#how-to-send-less)
- **Telegram carries the messages.** Chats with a bot are not end-to-end encrypted, so Telegram can read them.

Price services see your IP address and the assets you look up, not how much you own. All details: [Privacy](../PRIVACY.md) · [Security](security.md)

## More details

As of December 2026, from the providers' pages and the projects' documentation, not from weeks of use. Functions and plans can change.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dark/figures/comparison.png">
  <img src="figures/comparison.png" width="720" alt="Table of six tools. Grades by CaSa's author. Alerts: Parqet poor or not offered, Portfolio Performance poor or not offered, TradingView good, Simply Wall St good, freqtrade good, CaSa very good. Portfolio: Parqet very good, Portfolio Performance very good, TradingView satisfactory, Simply Wall St good, freqtrade adequate, CaSa good. Data: Parqet good, Portfolio Performance satisfactory, TradingView very good, Simply Wall St good, freqtrade good, CaSa satisfactory. Functions found. Alerts on your own prices: TradingView, CaSa. Messages in Telegram: freqtrade, CaSa. Shows profit and dividends: Parqet, Portfolio Performance, Simply Wall St, CaSa. AI explains a stock: TradingView, Simply Wall St, CaSa. Loads buys from a broker: Parqet, Portfolio Performance, TradingView, Simply Wall St. Drawing on charts: TradingView. Search of the whole market: TradingView, Simply Wall St. Estimated fair value: Simply Wall St. Tests your own strategy: TradingView, freqtrade. Trades by itself: freqtrade. Own phone app: Parqet, Portfolio Performance, TradingView, Simply Wall St. Open source: Portfolio Performance, freqtrade, CaSa.">
</picture>

CaSa's author gave the grades, also for CaSa. They follow what CaSa is made for, so there is no overall winner. [How they were given](https://github.com/GreenKnobit/CaSa/blob/6daef5b37993483c768860d7f70bf70ef9be6c3c/docs/comparison.md#how-we-tested)

<details>
<summary>What the tools in the table can do</summary>

**Parqet** (app)<br>
Good at: your whole portfolio in one place, loaded from many brokers, split by sector, region and currency<br>
Alerts: no price alerts found

**Portfolio Performance** (open source)<br>
Good at: exact performance with dividends and many accounts, on your own computer<br>
Alerts: no price alerts found

**TradingView** (app)<br>
Good at: charts to draw on, many markets, search across thousands of stocks<br>
Alerts: on prices, trend lines and indicators; how many depends on the plan. They come in the app; no direct way to Telegram found

**Simply Wall St** (app)<br>
Good at: a company's figures as a picture, with a fair value from a public model<br>
Alerts: on results, dividends, valuation and insider trades

**freqtrade** (open source)<br>
Good at: testing your own crypto strategy and letting it trade. Its makers advise starting without real money and knowing some Python<br>
Alerts: about its own trades, also in Telegram

</details>

<details>
<summary>More tools for other tasks</summary>

**See all accounts in one app**<br>
getquin, Finanzfluss Copilot; open source: Ghostfolio

**Read ratings of stocks**<br>
Seeking Alpha, mainly for stocks listed in the USA. It publishes how its ratings did

**Find chart patterns automatically**<br>
TrendSpider, mainly for US stocks

**Let an AI assistant read your broker account**<br>
Scalable Capital, only for what you hold there. It also has price alerts

**Research stocks with several AI agents**<br>
TradingAgents, AI Hedge Fund (open source, no alerts)

**Get only crypto alerts in Telegram**<br>
Telegram Crypto Alerts (open source)

</details>

<details>
<summary>Where CaSa is strong and where others are better</summary>

**What CaSa brings together**

- Alert, chart and reason arrive in one Telegram message. The same chat controls CaSa.
- Stocks, ETFs and crypto stand side by side in euro, with your buys, dividends and profit.
- Your own plan is watched: buy zone and sell zone every hour, the stop at the daily close.
- CaSa says how its signals did in the past, and a journal checks later what became of its alerts.

**Where others are better**

- **Prices and data:** TradingView and Seeking Alpha have more markets, faster prices or more estimates by analysts.
- **Charts and search:** CaSa sends finished charts and watches the assets you choose. It does not search the whole market.
- **Recording buys:** many other tools load them from your broker. In CaSa you enter buys yourself.
- **Setup:** an app is ready at once. CaSa needs a computer or Raspberry Pi that stays on and your own Telegram bot. Its menus are in English only.

</details>

## Before you start

- CaSa is free and open source. It works only while your computer or Raspberry Pi is on.
- Prices can be up to a day late.
- An alert is a reason to look, not a recommendation. Our [backtests](backtest.md) found no signal for stocks and ETFs with a proven advantage over an ordinary day. For cryptocurrencies there were too few cases to tell.
- CaSa never buys or sells for you.

**Next:** [Install CaSa and get a sample alert](installation.md)

*Earlier version: [16 tools with grades](https://github.com/GreenKnobit/CaSa/blob/6daef5b37993483c768860d7f70bf70ef9be6c3c/docs/comparison.md), as of December 2026, no longer updated.*

*This page contains AI-generated content. [Learn more](../readme.md#how-ai-is-used-in-casa)*
