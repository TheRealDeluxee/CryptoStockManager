# Frequently Asked Questions

[← Back to the README](../readme.md)

[Install CaSa](installation.md) · [Money and safety](#money-and-safety) · [Telegram and privacy](#telegram-and-privacy) · [Market data and alerts](#market-data-and-alerts) · [AI](#ai) · [Troubleshooting](#troubleshooting)

## Getting started

**Is CaSa free?**
Yes. No CaSa account or subscription is needed. Optional AI services may charge fees. [License](../LICENSE)

**Do I need technical or financial experience?**
No. The [installation](installation.md) leads you step by step, and you use CaSa in Telegram. Underlined headings in the messages
lead to plain explanations, so you [learn along the way](features.md#learn-along-the-way).

**Does CaSa need to run all the time?**
Only while it runs can it watch and send messages. It works on a Windows PC, a Linux computer or a Mac (not yet tested on a real one).
A Raspberry Pi is the easy way to let it run day and night, but you do not need one.

**Can I use CaSa without sharing my portfolio?**
Yes. Alerts and charts work without any recorded trades. Profit and loss, the loss limit, the sell zone of a plan, your shares against your targets and some signals for falling prices need them ([who gets a signal](alerts.md)).
To try CaSa after the setup, send `/demo` and tap **10 s**.

**Is CaSa designed for day trading?**
No. Prices can be up to a day late, and most signals use daily closing prices. CaSa watches your investments so you don't have to check
prices all the time. It tells you when something notable has changed, up or down, but does not predict what happens next.

## Money and safety

**Can CaSa access my broker or place trades?**
No. CaSa has no connection to a bank or broker and never places an order. You trade yourself and can record it with `/record`.

**Does CaSa protect me against losses?**
No. CaSa can warn you when a position loses more than the percentage you set (the loss limit) or closes below the stop of your plan.
Both are only messages: CaSa sells nothing, and a message can fail or come late.

**When does CaSa send a message about my plan or loss limit?**

- **Buy zone:** after the price was in it, a daily close above it again with a rising 12-day average ("Turn up"). The zone itself sends
  no message.
- **Break-above** (optional): the first daily close above the level you set.
- **Sell zone:** the hourly check finds the price at or above it, for an asset you hold.
- **Stop:** a daily close below it. The plan then ends.
- **Loss limit:** the loss of a position crosses the percentage you set.

[More about plans](features.md#investment-planning)

**How reliable are the alerts?**
In tests on ten years of past prices no signal for stocks and ETFs had a proven advantage over an ordinary day; for cryptocurrencies
there were too few cases to tell. An alert is a reason to look, not a recommendation to buy or sell.
[Do the alerts predict anything?](backtest.md)

## Telegram and privacy

**Why does CaSa use Telegram and how does it work?**
So you can use CaSa on your phone without a separate app. [BotFather](https://t.me/BotFather), Telegram's official tool, creates your own
bot and gives you a token that connects it to CaSa. BotFather is not involved in your chats with your bot, and CaSa never needs your
Telegram password or login code.

**Why Telegram and not WhatsApp?**
Telegram lets you create your own bot for free. CaSa can send you alerts at any time, even if you haven't used it for weeks. Your computer
does not need to be accessible from the internet.

WhatsApp's [official API](https://developers.facebook.com/documentation/business-messaging/whatsapp/about-the-platform/) is designed for
businesses. It requires a business account and a web server. After 24 hours without a message from you, only approved message templates
can be sent, which may incur fees.

**Privacy:** Unlike personal WhatsApp chats, Telegram bot chats are [not end-to-end encrypted](../PRIVACY.md).

**Can CaSa read my other Telegram chats?**
No. Your bot receives what you send to it, along with public details such as your name and username. It cannot see your chats with
other people.

**Can strangers use my bot?**
They can find it and write to it, but CaSa ignores every chat except yours.

**What if someone gets my bot token?**
They can control the bot: read new messages you send to it and write to you in its name. This does not give them access to your
Telegram account. Create a new token with `/revoke` at @BotFather and enter it in `config.ini`.

**Who can see my Telegram messages?**
You and Telegram. The messages are stored on Telegram's servers, and bot chats are not end-to-end encrypted.

**Can I hide my amounts?**
Yes. `/settings` → **Privacy** has two switches, **Messages** and **Guide request**. Switch on both: with only **Messages** on, an AI
answer can still repeat an amount. `/record` and `/transactions` always show what you recorded. [Details](../PRIVACY.md#how-to-send-less)

**Where is my data stored and who can access it?**
In the folder `data` on your own computer, as plain text and not encrypted. There is no CaSa server, and the project receives nothing from
your installation. Price services see your IP address and which assets you ask about, not how much you own.

**Is CaSa safe?**
CaSa answers only your chat and uses encrypted connections. Your keys are in `config.ini` and its backup copies, so protect your computer
and never share these files. No program can promise complete security. [What CaSa does and where it ends](security.md)

**Want more control over your data?** Learn what CaSa stores, what it sends and how to hide your amounts in [Privacy and security](../PRIVACY.md).

## Market data and alerts

**Where do prices come from and how often are they updated?**
Stocks, ETFs and commodities come from Yahoo Finance, cryptocurrencies from CoinGecko; Binance adds details for crypto charts. Stocks are
analysed three times a day, crypto also every hour, and the zones of your plan are checked every hour. Prices can be up to a day late, and the
services can fail or change.

**What does a high Chart Activity mean?**
That the chart is unusual today, compared with the last 100 days of the same asset. It has no direction: a crash and a rally can both
show 12 of 15. It is no reason to buy; look at the Situation to see what is happening. [Chart Activity](glossary.md#chart-activity)

**What does the Situation in an alert mean?**
It describes what the price has done, for example a breakout or a rising phase, and does not say what comes next. A percentage such as
"Potential double bottom (60%)" is no chance: 60% of the shape is done. [All situations with pictures](situations.md)

**What do the short names and bars mean?**
A bar rates one figure: the fuller, the more positive that figure. It does not rate the asset and is no recommendation to buy.
The [glossary](glossary.md) explains every short name and [the bars](glossary.md#the-bars).

**What does the Investment Risk from 1 to 7 mean?**
How much the price moved over the last five years: 1 is the lowest class, 7 the highest. It is not the official risk class of a product,
and a future loss can be larger. [Investment Risk](glossary.md#investment-risk)

**Why does `/screening` show other figures than `/analyse`?**
`/screening` shows the latest saved results. `/analyse` makes a fresh analysis of one asset.

## AI

**Do I need AI and does it cost money?**
No, everything except the AI answers works without it, also when you reach a limit of your AI service. **Guide (File)** gives you a file for
an AI app of your choice; CaSa charges nothing. **Guide (API)** answers in Telegram with your own Claude key, and Anthropic bills each
request. [Compare both](features.md#two-ways-to-ask-an-ai)

**What does the AI get to see?**
For the Guide: the figures of the asset, your position in it, your plan and your own rules. You can read the file before you upload it to
your AI app; Guide (API) sends the request to Anthropic. [Everything it contains](../PRIVACY.md#the-guide-and-ai-services)

**Can I ask follow-up questions?**
Yes, with Guide (File), in the chat of your AI app. Guide (API) gives one reply per request. [Example](commands.md#ask-follow-up-questions)

**Does a good rating from the AI mean that I should buy?**
No. AI answers can be wrong, and you decide. "Strategy fit: Good" only says that a company suits your portfolio in the long run, not that
today is a good moment. [Strategy fit](glossary.md#strategy-fit)

**Can CaSa help me find new companies?**
Yes, with the optional Screening Guide (File, Beta). CaSa creates a file that asks your AI app to search the web across 22 sections of the
economy. The result is a snapshot of companies worth a closer look, not a ranking of the whole market and not a recommendation to buy.
[How it works](commands.md#screening-guide)

## Troubleshooting

**Why didn't I receive an alert?**
Often nothing you switched on has happened. Check `/status` to see whether CaSa works, and `/notifications` to see whether the asset is on
your Watchlist and the signal is on. A newly listed stock needs at least 26 trading days of prices first, a cryptocurrency 26 calendar days.

**What happens to alerts while CaSa is off?**
At the next daily analysis CaSa checks the closing prices of up to 7 days again for your loss limit. Other signals of those days are not sent later.
If only the connection to Telegram was down, CaSa tries to deliver finished alerts for 7 days, and loss limit warnings
until they arrive.

**Can I get fewer messages?**
Yes. `/notifications` → **Signals** sets alarms and infos, **Reports** the summaries and reports: with sound, without sound or off.

**How do I report a problem?**
Send `/report`. You get a link to a public form on GitHub (free account needed) and a file with technical details. The file can name your
assets: read it before you upload it. Without Telegram: [choose a form](https://github.com/GreenKnobit/CaSa/issues/new/choose).
Report security problems [privately](../SECURITY.md).

**How do I delete everything?**
Delete the folder `data`, the chat with your bot and the bot itself (`/deletebot` at @BotFather). [Details](../PRIVACY.md#deleting-your-data)

**Next:** [Features](features.md)
