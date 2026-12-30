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

## Before you start

- CaSa is free and open source. It works only while your computer or Raspberry Pi is on.
- Prices can be up to a day late.
- An alert is a reason to look, not a recommendation. Our [backtests](backtest.md) found no signal for stocks and ETFs with a proven advantage over an ordinary day. For cryptocurrencies there were too few cases to tell.
- CaSa never buys or sells for you.

**Next:** [Install CaSa and get a sample alert](installation.md)

*Earlier version: [16 tools with grades](https://github.com/GreenKnobit/CaSa/blob/6daef5b37993483c768860d7f70bf70ef9be6c3c/docs/comparison.md), as of December 2026, no longer updated.*

*This page contains AI-generated content. [Learn more](../readme.md#how-ai-is-used-in-casa)*
