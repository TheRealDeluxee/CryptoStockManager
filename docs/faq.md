# Frequently Asked Questions

[← Back to the README](../readme.md)

[Install CaSa](installation.md) · [Money and safety](#money-and-safety) · [Alerts](#alerts-and-figures) · [AI](#ai) · [Telegram](#telegram) · [Your data](#your-data)

## Getting started

**Is CaSa free?** Yes. No CaSa account or subscription is needed. Optional AI services may charge fees. [License](../LICENSE)

**Do I need programming experience?** No. [Install CaSa](installation.md) and manage your watchlist in Telegram.

**Do I need to know about stocks?**
No. CaSa explains its figures in plain words, and the underlined headings in the messages lead to the [glossary](glossary.md). If you read
the messages regularly, you learn the main terms and how to read a price move along the way.
See [Learn along the way](features.md#learn-along-the-way).

**Is CaSa designed for day trading?**
No. Prices can be up to a day late, and most signals use daily closing prices. CaSa watches your investments so you don't have to check
prices all the time. It tells you when something notable has changed, up or down, but does not predict what happens next.

**Do I need a Raspberry Pi?**
No. CaSa runs on a Windows PC, a Linux computer or a Mac (not yet tested on a real one). A Raspberry Pi is the easy way to let it run day and night.

**What happens when I switch off my computer?**
CaSa stops watching. It sends nothing while the computer is off and analyses again after the next start.

**Can I try it without entering my portfolio?** Yes. After setup, send `/demo` and tap **10 s**. You can use alerts and charts without recording trades. Profit and loss and the loss limit require transaction records.

## Money and safety

**Can CaSa access my bank account or broker?**
No. CaSa has no connection to a bank or broker. You record your buys and sells yourself with `/record`.

**Can CaSa buy or sell automatically?**
No. CaSa never places trades. It sends messages; you decide and trade yourself.

**Does CaSa protect me against losses?**
No. CaSa can warn you when a position you hold loses more than a percentage you have chosen (the loss limit), or
when the daily closing price falls below the stop of your plan. Both are messages. CaSa never places an order and
never sells anything for you.

**When does CaSa send a message about my plan or my loss limit?**

**Buy zone**<br>
After the price was in your buy zone: a daily close above it again with a rising 12-day average ("Turn up"). The buy zone itself sends no message

**Sell zone**<br>
When the hourly check finds the price at or above your sell zone (for an asset you hold)

**Stop of your plan**<br>
After a daily close below your stop; the plan ends

**Loss limit**<br>
When the loss of a position you hold crosses the percentage you set, in the daily analysis

Details: [Configuration](configuration.md).

## Alerts and figures

**How reliable are the alerts?**
In tests on ten years of past prices (backtests) no signal had a proven advantage over an ordinary day; for
cryptocurrencies there were too few cases to tell. An alert is a reason to look at an asset, never a recommendation to buy or sell. See [Do the alerts predict anything?](backtest.md).

**Does a high Chart Activity mean I should buy?**
No. Chart Activity (0 to 15) says how unusual today's chart is, compared with the last 100 days of the same asset or, in the
hourly analysis of cryptocurrencies, with the last 100 hours. It has no direction: a crash and a rally can both show 12. It is no
chance in percent, says nothing about the company and does not rank two assets. See
[Understanding alerts and charts](alerts.md).

**Does "Situation: breakout" mean that the price goes on rising?**
No. It says what has happened: the price closed clearly above a resistance. Many breakouts fall back, and CaSa's tests found no
advantage in buying them. See the [glossary](glossary.md#situation).

**What does "rising phase" or "sideways phase" in the line Situation mean?**
CaSa has looked for the pictures it knows, for example a breakout, a chart pattern or a price gap, and none is there. That is the
usual answer, on about 61 of 100 days. The line then names the newest phase of the price: it climbs, falls or moves up and down without getting anywhere. The
newest phase can still change with the next days. "No situation detected" stands there when the phase is not known
either, for example for crypto. None of it says anything about tomorrow. All names with a picture and an
example: [Situations from 1 to 31](situations.md).

**What does "Potential double bottom (60%)" mean? Is that a chance of 60%?**
No. It is an early stage: 60% of the way to the finished shape is done. The folded part of the message says what is missing, for example "complete
above 101.00 €". Many early stages end without a result: in CaSa's test about a third of the early
double bottoms were completed.

**An alert says "look at the Situation". Is that good or bad news?**
Neither yet. The signal Activity>6 only says that the day is unusual for this asset; in about half of the
cases the figures point down. The line Situation in the message says what is happening. See [Activity > 6](glossary.md#activity--6).

**Why is the bar full when the value in front of it is low?**
Because the bar rates the value. A full green bar is always good, a short red one always bad. For the RSI the low side is the
good one, for example. See [The bars](glossary.md#the-bars).

**What do RSI14, vsSMA200, R1/S1, FIFO or "Lynch type" mean?**
The [glossary](glossary.md) explains every short name of the messages in plain words.

**What does the Investment Risk from 1 to 7 mean?**
How much the price of the asset moved over the last five years: 1 is the lowest class, 7 the highest. CaSa
calculates it from past prices; it is not the official risk class of a product, and a future loss can be larger.

**Why is there no analysis for a newly listed stock?**
CaSa needs the closing prices of at least 26 trading days (a coin: 26 days). Until then it says so once and sends no signals of
the daily analysis for this asset. You do not have to do anything: the analysis starts by itself. Some lines need more
days and stay empty for longer, for example the 200-day average.

**Where does CaSa get its market data?**
Prices of stocks, ETFs and commodities come from Yahoo Finance, prices of cryptocurrencies from CoinGecko. Binance adds details for
crypto charts. None of this needs an AI: if you reach a limit of your AI service, price updates and alerts continue. The outside
services can fail or change, and CaSa cannot guarantee that they stay available.

**Are prices updated in real time?**
No. The free data can be late, up to a day for some exchanges. Signals are calculated from the closing prices of
finished trading days: stocks three times a day, crypto also every hour. Your Loss limit and the buy and sell zones of your plan use the latest
price available; the zones are checked every hour. The stop of your plan uses the daily close.

**Can I switch off the evening summary or make it silent?**
Yes: `/notifications` → **Reports**. The evening summary, the weekly trading result, the monthly report and the note
about a new version can each come with sound, without sound or not at all. Alarms and infos are set under
**Signals**.

## AI

**Do I need ChatGPT, Claude or another AI?**
No. Everything except the AI answers works without them.

**Does using AI cost money?**
The button **Guide (File)** creates a text file that you upload to an AI app of your choice; CaSa charges nothing
and needs no key. The button **Guide (API)** answers inside Telegram and needs your own Claude API key; Anthropic
bills each request. The table is in [Features](features.md#two-ways-to-ask-an-ai).

**Can I ask the AI another question in Telegram?**
Guide (API) gives you one reply per request. To ask follow-up questions, choose Guide (File) and continue in the same chat in
your AI app. See the [example](commands.md#ask-follow-up-questions).

**Can CaSa help me find new companies?**
Yes, with the optional Screening Guide (File, Beta). CaSa creates a file for your AI app, which asks the AI to search the web across 22
sections of the economy and to check key figures in company reports or official sources. The result is a snapshot of companies worth a
closer look, not a ranking of the whole market and not a recommendation to buy. [How it works](commands.md#screening-guide)

**Does a "risk-taking" profile make the Guide more optimistic?**
No. The line `Opportunity` is the same for every profile. Only the second line changes: it says whether a purchase fits the limits
of your profile. See [Risk profile](configuration.md#risk-profile).

**Does "Strategy fit: Good" mean that I should buy?**
No. It says that the company suits your portfolio in the long run. Whether today is a good moment is a question of its own: see
the lines above it and [Strategy fit](glossary.md#strategy-fit).

**What does the AI get to see?**
The request contains the figures of the asset and, to fit the answer to you, your position in it (quantity, average
cost, profit or loss), your target weight, your plan, your own rules and your risk profile from `strategy.txt`. For a single
company it also contains the list of your stocks and ETFs with target and share in percent, without amounts. With Guide (File) you
see the whole text before you upload it, and it goes to the AI app you choose. With Guide (API) it goes to Anthropic.

The files of the strategy check (`/strategy`) and of the Screening Guide (File, Beta) below `/screening` are about your list: your rules and targets, the assets, and for what
you hold the share in percent. Only the file of the strategy check also holds your profit or loss in percent. Both hold no quantities and no euro amounts of your positions.

## Telegram

**Why does CaSa use Telegram?**
So you can use CaSa on your phone without a separate app. CaSa itself runs on your own computer. You create your own bot; there is no
shared CaSa bot.

**What is BotFather and why do I need it?**
[BotFather](https://t.me/BotFather) is Telegram's official tool for creating and managing bots. It gives you a unique token that connects your own bot to CaSa.
You do not need to share your Telegram password, login code or portfolio details with CaSa. BotFather is not involved in your
day-to-day conversations with your bot.

**Can CaSa read my other Telegram chats?**
No. Your bot receives what you send to it, along with public details such as your name and username. It cannot see your chats with
other people.

**Can strangers use my bot?**
They can find it and write to it, but CaSa ignores every chat except yours.

**What if someone gets my bot token?**
They can control the bot: read new messages you send to it and write to you in its name. This does not give them access to your
Telegram account. Create a new token with `/revoke` at @BotFather and enter it in `config.ini`.

**Want more control over your data?** Learn what CaSa stores, what it sends and how to hide your amounts in [Privacy and security](../PRIVACY.md).

## Your data

**Where is my financial information stored?**
In the folder `data` of your CaSa folder, on your own computer, as plain text. There is no CaSa server, and the
project gets nothing from your installation. The files are not encrypted: protect the computer. See
[Privacy](../PRIVACY.md).

**Who can see my Telegram messages?**
You, in the chat with your own bot, and Telegram: the messages travel through Telegram's servers and are stored
there. Bot chats are not end-to-end encrypted. CaSa only accepts commands from your chat.

**Can I keep my amounts out of Telegram?**
Yes, for what CaSa sends by itself: `/settings` → **Privacy** replaces quantities, average cost and euro amounts
by percentages, in the messages, in the Guide request, or both. `/record` and `/transactions` still show what
you recorded. Details: [Privacy](../PRIVACY.md#how-to-send-less).

**How do I report a problem?**
In Telegram: send `/report` (it is in the command menu). CaSa sends you a link that opens a form on GitHub with your
version already filled in; you write what happened and add a picture. You need a free GitHub account, and the
report is public. Without Telegram: [choose a form on GitHub](https://github.com/GreenKnobit/CaSa/issues/new/choose). A security problem is reported
privately, see the [security policy](../SECURITY.md).

**What do the price services learn about me?**
Which assets you ask about, and your IP address, as with any website. Not whether or how much you own. The table
of all services is in [Privacy](../PRIVACY.md#what-leaves-your-computer).

**Does the project collect anything?**
No. CaSa has no statistics, no error reports and no account. Only if you write to the project on GitHub does the
maintainer see what you wrote.

**How do I delete everything?**
Delete the folder `data` (or the whole CaSa folder), the chat with your bot in Telegram, and the bot itself at
@BotFather. Details: [Privacy](../PRIVACY.md#deleting-your-data).

**Is CaSa safe?**
It answers only your chat, keeps your keys in one file and uses encrypted connections. It cannot protect files
on a computer that others can open. What it does and where that ends: [Security and your data](security.md).

**Next:** [Features](features.md)
