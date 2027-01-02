# Privacy

CaSa is a program that you install and run yourself. This page says in plain words which of your data it keeps,
what it sends to which service, and what you can do to send less. The technical protection is described in
[Security and your data](docs/security.md).

**In short**

- **There is no CaSa server.** The project gets nothing from your installation: no account, no statistics, no
  error reports.
- **Your files stay on your computer**, as plain text in the folder `data`. They are not encrypted.
- **What CaSa shows you travels through Telegram**, your holdings and your profit or loss included. Bot chats are
  not end-to-end encrypted.
- **Every service CaSa asks for prices sees your IP address** and which assets you ask about, but not how much you
  own.
- **An AI gets your position only when you ask for it**: when you tap a Guide button.

This page describes how the program works. It is not legal advice.

## Who is responsible for what

**You**<br>
You run CaSa, you choose the services and the keys, and you decide what you record. Your data is under your control

**The CaSa project**<br>
Publishes the program. CaSa sends it no data of your installation. It sees only what you send yourself, for example a report on GitHub

**Telegram, Yahoo, CoinGecko and the others**<br>
Each receives what the list below names and handles it under its own privacy policy

If you use CaSa only for your own or your family's money, European data protection law treats that as a private
activity ([GDPR Article 2(2)(c)](https://eur-lex.europa.eu/eli/reg/2016/679/oj)). The services you use remain
bound by it. If you record the holdings of other people, or use CaSa for a business, that is no longer a purely
private use: then the duties of the law are yours.

## What CaSa keeps on your computer

All of it is in the folder `data` of your CaSa folder ([the files one by one](docs/configuration.md)). The pictures of `/strategy`, `/transactions` and the Alarm Journal are drawn in the temporary folder of your system and deleted after sending.

**Your keys: bot token, chat id, optional CoinGecko and Claude keys**<br>
File: `config.ini`<br>
Kept until: you change or delete it

**The assets you watch**<br>
File: `assets.ini`<br>
Kept until: you change it

**Your buys and sells: asset, quantity, amount, date, wallet name**<br>
File: `transactions.csv`<br>
Kept until: you delete it

**Your plans, dates, target weights and own rules**<br>
File: `planalert.ini`, `events.ini`, `strategy.txt`, and its copies `strategy.txt.bak` (the file before the last change of your answers or other rules) and `strategy.txt.old` (written once, when CaSa moved text you had not shared)<br>
Kept until: you delete them. Text you delete in `/strategy` can still stand in the two copies: `strategy.txt.bak` is overwritten by the next such change, `strategy.txt.old` stays until you delete it

**A record of sent alarms and Guide ratings, with prices, the trigger of each alarm (for the Loss limit your profit or loss in percent), whether you held the asset, the stop of your plan, and the Guide's reason when it suggested no plan**<br>
File: `alarm_journal.csv`, `guide_journal.csv`, `strategy_fit.json` (the last strategy fit per company)<br>
Kept until: you delete them

**The situations of the price per asset: number, days, percentage, closing price**<br>
File: `situations.csv`<br>
Kept until: you delete it. The file itself is not sent; the situations of the day also stand in CaSa's messages and in the Guide request

**Only with `pricecheck = yes`: the closing prices of the assets you watch and what stood out in them, no amount of yours**<br>
File: `price_log.csv`, `price_log.json`<br>
Kept until: you delete them. CaSa stops writing after 28 days. The files are not sent

**The log: what CaSa did, with the total value of your positions in the evening line**<br>
File: `logfile.txt`<br>
Kept until: about 1 MB, then one older file; or the button below `/status`

**What CaSa remembers between two runs: the plan before the current one and its alerts, alarms already sent, the last evening message that arrived, the last check of your loss limit per position, the last daily results, the risk classes, the last start error, your verdicts on chart patterns**<br>
File: `plan_meta.json`, `sent_alarms.json`, `daily_results.pkl`, `risk_cache.json`, `start_error.txt`, `pattern_labels`<br>
Kept until: replaced by newer ones, or you delete them

**Alarms and plan alerts on their way to your chat: the full text of the message, with your figures in it, and its chart**<br>
File: the folder `outbox` (the chart in `plots`)<br>
Kept until: Telegram has confirmed the message, usually seconds. Without a connection CaSa tries for 7 days and
then deletes it, a loss limit alarm only once it has arrived; while CaSa is not running the file stays. A file CaSa cannot read stays, with the ending
`.unreadable`, until you delete it. The messages go only to your own chat

**The versions of CaSa that ran here: date, time and version number**<br>
File: `version_history.csv`<br>
Kept until: you delete it. The file is not sent

**The template of the request to the AI, with your changes**<br>
File: `ai_prompt.txt`<br>
Kept until: you change or delete it

**Prices and company figures loaded from the services**<br>
File: cache files<br>
Kept until: replaced by newer ones

CaSa keeps a copy with the ending `.bak` of a file before it converts it, of `assets.ini` also before it adds or removes an asset, and of `strategy.txt` before it changes your answers. A `config.ini.bak` holds your keys too.

## What leaves your computer

Every request goes directly from your computer to the service. So every service sees your **IP address**, the
time and technical details of the request, as any website does. The list names what CaSa sends on top of that.

**Telegram** (Telegram Messenger Inc., British Virgin Islands)<br>
Every message, chart and file for you: alarms, your positions with value and profit or loss, your transactions when you ask for them, the log when you ask for it and confirm. What you answer and read in `/strategy` passes through Telegram too, also your **Financial situation**. Your commands come back the same way<br>
When: Always<br>
Privacy policy: [telegram.org/privacy/eu](https://telegram.org/privacy/eu)

**Yahoo Finance** (Yahoo International Limited, Ireland)<br>
The symbols of your stocks, ETFs, commodities and indices; for some cryptocurrencies (e.g. Bitcoin and Ethereum) their symbols too<br>
When: Every analysis, every hour for your plans, when you add an asset or save a plan, at night for the risk class and the comparison list, once a day for the other assets of your list, for a Guide request, for the files of the Strategy Guide and Screening Guide, and at `/status` and `/report`<br>
Privacy policy: [Yahoo privacy](https://legal.yahoo.com/ie/en/yahoo/privacy/index.html)

**CoinGecko** (Gecko Labs Pte. Ltd., Singapore)<br>
The names of your cryptocurrencies; your CoinGecko key if you entered one<br>
When: Every analysis, every hour for your plans, when you add an asset or save a plan, once a day for the other assets of your list, for a Guide request, for the files of the Strategy Guide and Screening Guide, and at `/status` and `/report`<br>
Privacy policy: [coingecko.com/en/privacy](https://www.coingecko.com/en/privacy)

**Binance** (public market data, no account)<br>
The trading pairs of your cryptocurrencies<br>
When: For the volume profile of a chart, for the candles of an hourly chart, to find the trading pair of a coin, and at `/status` and `/report`<br>
Privacy policy: [binance.com/en/privacy](https://www.binance.com/en/privacy)

**Alternative.me** (tobieskrambs GmbH, Germany)<br>
Nothing beyond the request: the Fear & Greed index is loaded<br>
When: For a message or a Guide request about Bitcoin, at most once an hour<br>
Privacy policy: [alternative.me/privacy](https://alternative.me/privacy/)

**U.S. Office of Financial Research**<br>
Nothing beyond the request: the Financial Stress Index is loaded<br>
When: For `/analyse`, a plan or date alert and a Guide request about a stock, ETF or commodity, at most every 12 hours<br>
Privacy policy: [financialresearch.gov/privacy-policy](https://www.financialresearch.gov/privacy-policy/)

**GitHub**<br>
Nothing beyond the request: CaSa asks for the newest version. When there is one, it may load the program files already then, to tell you how long the update takes; they are installed only after your tap. The setup on Windows, Mac and Linux loads CaSa and Python from there. When Python does not come from there on Windows, Microsoft's `winget` installs it<br>
When: At the setup, daily, and at an update<br>
Privacy policy: [GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)

**PyPI** (Python Software Foundation)<br>
Nothing beyond the request: package versions for `/status`; the setup and an update load packages<br>
When: At the setup, `/status`, `/report` and an update<br>
Privacy policy: [PyPI privacy notice](https://policies.python.org/pypi.org/Privacy-Notice/)

**Anthropic** (Claude API; Anthropic Ireland, Limited for customers in Europe)<br>
The Guide request (see below) and your Claude key<br>
When: When you tap **Guide (API)** or send `/ai_api_guide` or `/ai_api_plan`. `/status` and `/report` also test your key and the name of the model, without any of your data. Both only with your own key<br>
Privacy policy: [Commercial terms](https://www.anthropic.com/legal/commercial-terms), [how long data is kept](https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data)

**No amounts to the price services.** Yahoo, CoinGecko and Binance learn which assets you ask about, not whether
or how much you own. From the list of symbols and your IP address a service could still guess what you follow.

**Outside the EU.** Telegram, CoinGecko, Binance, the U.S. Office of Financial Research, GitHub, PyPI and Anthropic
process data outside the European Union, at least in part. Which safeguards each one uses is in its policy.

<details>
<summary>What the providers say about storage (read on 22 December 2026)</summary>

These are short notes from the providers' own pages. They can change; the linked page counts.

- **Telegram:** the Bot API works with cloud chats. They are encrypted between your device and Telegram and stored
  on Telegram's servers, not end-to-end. For users who signed up in Europe the data is stored in data centres in
  the Netherlands. Telegram keeps IP addresses and device data for up to 12 months. Messages stay until you delete
  them.
- **Yahoo:** collects IP address and device data; no storage period is named for it. Yahoo's terms of service
  restrict automated access to its pages without permission. CaSa reads Yahoo's public price pages through the
  open-source library `yfinance`; there is no agreement between CaSa and Yahoo.
- **CoinGecko:** names IP address and browser details; no storage period for requests is named.
- **Binance:** limits requests per IP address. Its privacy notice could not be read automatically for this page:
  read it yourself.
- **GitHub:** unauthenticated requests are counted per IP address. GitHub names EU standard contractual clauses and
  the EU-U.S. Data Privacy Framework for transfers.
- **PyPI:** logs IP address and the program that asks; downloads run through a content delivery network.
- **Anthropic (API):** does not train its models on what API customers send, unless they opt in or send feedback.
  Requests and answers are deleted within 30 days, with exceptions for misuse checks and legal duties. The
  request can be processed outside Europe; an EU-only setting is not offered. The web search of the Guide runs on
  Anthropic's side.

</details>

## The Guide and AI services

The Guide request is the most personal thing CaSa sends. It holds the figures of the asset and, to fit the answer
to you:

- your position in this asset: quantity, average cost, value, profit or loss, and its share of your holdings;
- your target weight, your plan with buy zone, sell zone and stop, and your stored notes;
- the plan before the current one, the last alerts of the plan, the last Guide rating and your saved dates for this asset;
- for crypto also how much of it you have held for more than a year;
- your answers and your risk profile from `strategy.txt`, without the topic **Financial situation**, and your **Other rules** only if you shared them with a tap. From your tapped limits CaSa adds how large a purchase they allow and how much of your loss budget the position uses already, in percent, for a cryptocurrency also the share of all your crypto when you have set a limit for it. An answer to another topic that mentions your own reserves or debts is kept back too, as far as CaSa recognises it: it knows the usual English and German words, not every wording;
- for a single company, when you have set targets or given answers the Guide may see: the list of your stocks and ETFs, each with its target and its
  share now in percent, and the last strategy fit of this company. The Guide needs it to judge whether the company
  [fits your strategy](docs/glossary.md#strategy-fit). No amounts, no quantities and no crypto stand in this list.

CaSa adds no name, no address and no account number. What you wrote yourself, in your rules or notes, goes in word for word.

**The file of the Strategy Guide** (`/strategy` → 🤖 Strategy Guide (File, Beta)) is a file of its own about your whole list. It
holds:

- your answers, also those under **Financial situation**, your risk profile and all your targets from `strategy.txt`, and your **Other rules** only if you shared them;
- which of the basic questions have no answer, where you chose "Not sure yet", and whether you have no targets;
- the names of all your assets, stocks, ETFs, commodities and crypto, with CaSa's figures and whether their alarms are on;
- for each asset whether you hold it, and your profit or loss in percent; for stocks and ETFs also the share now in percent;
- the share of all your crypto together in percent of everything you hold, whether your tapped limits are kept, and which companies are above your largest position.

No quantity, no average cost and no euro amount of a position stand in it, and no plans and dates. An amount you wrote
into your own rules is in it, because the text goes in word for word. From a profit in percent and the price, the
average cost can be worked out. CaSa sends the file to your chat only; you upload it yourself.
The file of **🤖 Screening Guide (File, Beta)** below `/screening` holds the same part of your rules as the Guide request, whether your tapped entry conditions are met for each asset, your risk profile and targets, all assets of your list with CaSa's figures,
which of them you hold, watch, have only saved or traded before, and the share of what you hold in percent. It holds no profit or loss.
When something in your strategy is still open, the Strategy Guide offers a talk about it. If you want it, the AI app asks for example about your goals, your time, your reserve in months, your debts and the losses you can
afford, and it is told not to ask for amounts. This conversation stays between you and the AI app; CaSa gets only the messages you send to the bot yourself, such as `/strategy`, `/new_asset`, `/smart_alert` or `/remove_asset`.
It comes when you ask for it. Under `/notifications` → **Reports** you can switch on that it also comes once a month; at first
this is off.

**Where the request goes**<br>
Guide (File): To you, as a file in Telegram. You upload it to an AI app of your choice<br>
Guide (API): To Anthropic, with your own key

**Can you read it first?**<br>
Guide (File): Yes, all of it<br>
Guide (API): No. It holds the same data as the file; only a few instructions for the answer differ

**Who may use it for training**<br>
Guide (File): Depends on the app. ChatGPT and claude.ai may use chats to improve their models unless you switch that off in the app's settings<br>
Guide (API): Not used for training under Anthropic's commercial terms

Nothing is sent to an AI without your tap. Before each one CaSa shows a notice; your "Yes" is not saved. What to keep in mind:
[What to know about AI answers](docs/commands.md#what-to-know-about-ai-answers). An answer starts nothing either: a plan or a date it proposes is saved
only when you tap the button below it.

## How to send less

- **Hide the amounts.** `/settings` → **Privacy** has two switches, both off at first:

  **Messages**<br>
  With it on: No quantity, no average cost and no euro amount of a position in what CaSa sends you: profit or loss and the share of your portfolio in percent instead. Charts are drawn as for a watched asset (no line at your average cost), the evening table shows percentages, the weekly trading result is not sent, and the log no longer names the value of your positions

  **Guide request**<br>
  With it on: The request (file and API) says that you hold a position, your profit or loss in percent and its share of your holdings. No quantity, no average cost, no amount. The list of your stocks and ETFs has percentages only and stays

  What stays: `/record` and `/transactions` show what you recorded, because you ask for exactly that. Messages already in the chat are not changed. From a profit in percent and the price, the average cost can be worked out. With only **Messages** on, an AI answer can repeat an amount it got in the request: switch on both. What you wrote yourself and share from `strategy.txt` is sent as it is.
- **Do not record your buys.** CaSa then works as an alert tool: no positions, no profit or loss in any message.
- **Use Guide (File)** and read the file before you upload it. Remove what you do not want to share.
- **Leave out the Claude key.** Then nothing can go to Anthropic.
- **Keep `strategy.txt` free of personal details.** What you wrote about reserves and debts belongs under **Financial situation** in `/strategy`: of the files and requests for an AI, only the file of the Strategy Guide holds it. The chat with the bot runs through Telegram all the same. **Other rules** go to no AI until you share them; **Stop sharing** ends that. What was sent before cannot be taken back. [Who gets what](docs/commands.md#ai-access)
- **Going back to an older CaSa:** it does not send what you have not shared, and not **Financial situation** either. But it knows no release: a text you write there goes into every Guide request.
- **Only a private chat:** CaSa does not start with the chat id of a group or a channel.
- **Switch on a passcode for Telegram** on your phone and computer, and hide message previews on the lock screen:
  alarms can show amounts.
- **Switch on two-step verification in Telegram** (Settings → Privacy and Security). A new login then needs your password as well as the code. Add a recovery e-mail in case you forget the
  password.

## Deleting your data

**Everything CaSa keeps**<br>
Delete the folder `data`, or the whole CaSa folder. Also the copies you made and, on the Raspberry Pi, the microSD card

**The messages in Telegram**<br>
Delete the chat with your bot in Telegram. Telegram describes in its policy what it removes. The files for an AI (Guide, Strategy Guide, Screening Guide) stay in the chat too until you delete them: you can delete a single one after you have used it

**The bot**<br>
`/deletebot` at @BotFather. With `/revoke` you get a new token and the old one stops working

**What an AI service has**<br>
Guide (API): deleted by Anthropic within the period it names. AI apps: delete the chat in the app

**A key**<br>
Delete or renew it at the service that issued it

## If you get in touch with the project

Issues, discussions and security reports run on GitHub; a sponsorship runs through GitHub Sponsors, with payments
handled by Stripe. GitHub processes this data under its own
[privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement). The
maintainer sees what GitHub shows: your GitHub user name, what you wrote, and for a sponsorship that it exists.
This is used only to answer you and to work on the project; no separate list is kept. What you write in a public
issue is public: never post a key, a token or your holdings there.

**Reporting a problem from Telegram.** `/report` helps you to write a bug report; CaSa
itself sends nothing to GitHub. It gives you two things, and you decide what you pass on:

**A link to the bug report form**<br>
What is in it: CaSa version, operating system, type of processor, Python version, the Python packages with their versions<br>
Where it goes: Into the address of the form when you tap the link: GitHub and your browser see it before you send the report

**The file `casa_report.txt`**<br>
What is in it: The same, plus memory, free disk space and temperature of the computer, the result of the system check (which parts have an issue and which optional features work, by name only) and the last 150 lines of the log<br>
Where it goes: Into your Telegram chat, like every message. To GitHub only if you upload it

In the file, CaSa replaces keys and tokens, and amounts, prices, percentages and quantities by `***`. The names
of your assets stay, because an error is often not understood without them. The replacement is a filter that
can miss an unusual line, so read the file before you upload it. A file uploaded to a public repository can be
opened by anyone who has its address.

**Next:** [Security and your data](docs/security.md)
