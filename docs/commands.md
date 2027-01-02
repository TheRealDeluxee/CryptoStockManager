# Telegram commands

[← Back to the README](../readme.md)

## How you operate CaSa

Open the private chat with your bot. Tap **Menu** next to the message field or type a command. If CaSa is busy analysing an asset, some replies arrive afterwards.

[Find a task](#what-would-you-like-to-do) · [All commands](#all-commands-at-a-glance) · [AI Guide](#ai-guide)

<details>
<summary>How to type an asset</summary>

Where a command takes `<symbol or name>`, the asset must be in your `assets.ini`
([Configuration](configuration.md)). You can write:

- its symbol, for example `RHM.DE` or `bitcoin` (upper or lower case does not matter),
- its full name as in `assets.ini`, also with several words, for example `Example Software`,
- the beginning of its name with at least three letters, for example `Example`.

If the text fits several assets, CaSa names them and asks for the symbol. If a stock and a cryptocurrency have the
same symbol or name, add the word `stock` or `crypto` after the asset in `/analyse`, `/smart_alert`,
`/record buy`, `/record sell`, `/ai_prompt` and `/ai_api_guide`.

If CaSa does not find the asset, it says so. Most commands then show your assets as buttons.

Numbers can be written with a point or a comma (`312.15` or `312,15`). Dates are written `DD/MM/YYYY`.

</details>

<details>
<summary>Step-by-step inputs (guided inputs)</summary>

Recording a transaction, adding a plan, adding an event, setting a target weight and choosing the pause are
step-by-step inputs: CaSa asks, you tap a button or send the value as a normal message. Every step has
**✖ Cancel**. Only one such input is active at a time; starting another one ends the earlier one. If you tap a
button of an input that is no longer active, CaSa tells you to start again.

</details>

## Your first five commands

Type [`/demo`](#demo) and tap **10 s**. You can also tap **Menu** → `/settings` → **Demo**. Then use [`/notifications`](#notifications) → **Watchlist** to choose assets and [`/analyse`](#analyse) to see a chart. [`/portfolio`](#portfolio) is optional. [`/help`](#help) lists the menus.

## What would you like to do?

| Task | Tap **Menu**, then choose |
|---|---|
| See a chart | [`/analyse`](#analyse) |
| Compare assets | [`/screening`](#screening) |
| Add an asset | `/notifications` → **Watchlist** → [**➕ New asset**](#new_asset) |
| Adjust signals or reports | [`/notifications`](#notifications) → **Signals** or [**Reports**](#reports) |
| Set a price alert or reminder | `/notifications` → [**Buy and sell plans**](#plan_alert) or [**Dates**](#event_alert) |
| Record a trade | `/portfolio` → [**Transactions**](#record) |
| See results or targets | `/portfolio` → [**Profit and loss**](#overview) or [**Strategy**](#strategy) |
| Check, update or restart CaSa | [`/settings`](#settings-1) |
| Report a problem | [`/report`](#report) |

**Optional AI tools** · [Review my watchlist](#screening-guide) · [Check my strategy](#strategy-guide) · [Ask about one asset](#ai-guide)

## Analysis

### `/analyse`

The daily analysis of one asset, now and without an alarm.

```
/analyse
```

CaSa asks "Which daily analysis (without alarm)?" and shows your assets as buttons, in alphabetical order. With
the asset in the same line it starts at once:

```
/analyse Rheinmetall
```

**What you get back:** first the reply "Daily analysis for … queued (without alarm)." with the time it takes. Then one message with the
chart of the last 100 days, the line "In short", Chart Activity, the Situation, for stocks the Company line, the
Investment Risk and the table of figures. How to read it: [Understanding alerts and charts](alerts.md).

A long text follows the chart as its own message. Below it are the same buttons as below an alarm: **🤖 Guide (File)**, with a Claude API key also
**🤖 Guide (API)** (see [AI Guide](#ai-guide)). Only here there are also **Yearly chart** and **Hourly chart**.

<details>
<summary>Details: the yearly chart, the hourly chart, your position, a new asset</summary>

- **Yearly chart** sends the chart of the last 250 trading days (crypto: 250 days). That is the time the zones
  R1/S1 come from. It shows the volume profile (how much was traded at each price) of the whole time, so you can
  see where the volume formed and how the price passed the zones. It is only the chart, without figures. After the
  tap a short note on the button says that the chart follows in a few seconds.
- **Hourly chart** sends the last 100 hours as candles: for a stock the last 100 trading hours (about two to three
  weeks), for a coin about four days. One candle is one hour. The thick part goes from the opening to the closing
  price, the thin line from the lowest to the highest. Green: the hour closed at or above its opening, red: below.
  The rest is built like the [daily chart](alerts.md#the-chart). R1/S1 and the volume profile come from the last 450
  hours, so they differ from those of the daily chart. The band with the phases and the chart patterns are left out:
  they are made for daily prices. For a coin without a price at Binance the chart is a line, because only one price per
  hour is available. It is only a picture: no signal, no alarm.
- The folded part **What do these indicators mean?** of the message also holds the **Investment Risk** and,
  for stocks, the **Market stress**.
- At the end of the text comes **Your position** (its value and the loss down to your stop in euro) and, when the
  asset has a plan, **Price levels**: the prices of your plan with their distance. Support, resistance and your
  average cost are in the chart. See [Features](features.md#investment-planning).
- For a new asset the reply "queued" adds that the night data of the asset is not loaded yet. CaSa then loads five
  years of prices for the Investment risk first, which can take about a minute longer.
- With `patterntraining = yes` in `[beta]` of `config.ini`, more buttons below a daily chart ask whether the chart pattern
  is right ([Features](features.md#charts)).

</details>

### `/screening`

Your Watchlist and what you hold in one table, whenever you want it. A button below it shows all other assets of your list.

```
/screening
```

**What you get back:** the table **Portfolio & Watchlist**: what you hold and your Watchlist, also what you hold and have switched off there. It is the
table of the evening. Below it are two buttons:

- **Other Assets (number):** the same table for all other assets you have saved. CaSa sends no alerts for them.
- **🤖 Screening Guide (File, Beta):** a file for your AI app, always about the whole list ([how it works](#screening-guide)).

No asset stands in both tables. Both show the price in the currency of the exchange (crypto in euro), the ratings of the analysis, 30 days, P&L 1D, 7D and Chart Activity, the first one
also Alerts 7D. They are grouped by sector and inside a group sorted by the change of the day. A table with more than 20 assets comes in several pictures.

**[What each column means](alerts.md#daily-watchlist-screening)**, with an animation.

**Other Assets** has no column Alerts 7D, because CaSa looks for no alerts there, and no coloured dots, because you hold none of these assets.

The figures of the first table come from the last daily analysis. Those of the second are loaded once a day after the last daily analysis.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_tip.png">
  <img src="figures/knobit_tip.gif" align="left" width="64" alt="">
</picture>

**Knobit's tip.** `/screening` shows the latest saved results. For a fresh analysis of one asset, with its [Investment Risk](glossary.md#investment-risk) and [Company](glossary.md#company), use `/analyse`.

<br clear="left">

Below a picture stand the time of the last daily analysis, the link to this page and the data sources. When stocks and
crypto were analysed at different times, for example at the weekend, both times are named. Other Assets has a time of its own.

The small print at the bottom names [where the data come from](alerts.md#where-the-data-come-from).

`–` means that a figure is missing: for a new asset with too few days of prices, when the prices could not be loaded, or
when the last price was already several days old. In P&L 1D it also stands when the asset had no price of the day of the analysis, for
example on a holiday of its exchange.

<details>
<summary>Details: which assets are in the table</summary>

- The table holds every asset of your list. One that is off in the [Watchlist](#smart_alert) and not held gets no alerts; its figures are
  as old as the time below the table Other Assets. Until they were loaded for the first time its row holds `–`: after an
  update or for a new asset they come after the next daily analysis, about 4 seconds per asset.
- The evening summary leaves the stocks out on days without stock analysis. `/screening` shows them with their date.
- `/status` says when an analysis is overdue.
- An asset you took off the list since the last analysis is left out.
- After a restart the table is still there. Before the first daily analysis CaSa says that there is none yet.
- During a running analysis the table comes after it.

</details>

#### Screening Guide

**What is worth watching?** An AI app such as ChatGPT or Claude looks at your list with fresh eyes: which assets deserve attention, which can go, and which
companies you may never have heard of.

*Another question: does my strategy fit my goals and what I hold? That is the [Strategy Guide](#strategy-guide).*

**How it works**

You need an AI app that can read a file and search the web.

1. In the chat with your bot, tap **Menu** next to the text field and choose `/screening` (typing it works too). Below the table, tap **🤖 Screening Guide (File, Beta)**
2. Read the notice. If you agree, tap **Start, in English** or **Start, in German**. The file comes after a few minutes
3. Tap the short sentence below the file. That copies it
4. Share the file with your AI app, or save it and attach it there. Best in a new, temporary chat: earlier chats can influence the ideas
5. Switch on the web search, paste the sentence and send it with the file

<details>
<summary>Watch the five steps (20 seconds)</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/screening_guide.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/screening_guide.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/screening_guide.gif">
    <img src="figures/screening_guide.gif" width="480" alt="Send /screening, tap Screening Guide, read the notice and choose Start in your language. Copy the short sentence, share the file and send both with the web search on">
  </picture>
</p>

A simplified example with invented companies. The share menu and the web search look different in each app.

</details>

**When the answer is there**

Read the first part, it takes about a minute. Curious about one of the new companies? Name it in the same chat, and the AI takes a closer look.

You want to keep one in your list? Copy the line `/new_asset …` below it, send it to CaSa and choose **Save: off**. You can do that with or without the closer look. For alerts switch it on in `/notifications` → **Watchlist**.

A proposal for an asset you have saved comes with a line too: `/smart_alert … on` or `off` for your Watchlist, `/remove_asset …` to take it out of your list. Send one line at a time. CaSa asks before it changes anything, and the answer itself changes nothing.

**What an answer can look like** (shortened, all companies are invented)

> **2 new ideas, 1 change: 1 off the Watchlist**
>
> Many lifts in old apartment blocks have to be replaced in the coming years. No company on your list earns money from that.
>
> **New: Example Lifts**<br>
> Repairs and replaces lifts. Most of its sales come from service contracts that run for years.<br>
> *Against it:* fewer new buildings mean fewer new lifts.<br>
> `/new_asset stock EXLIFT Example Lifts`
>
> **New: Example Seeds**<br>
> Breeds grain that needs less rain.<br>
> *Against it:* one bad harvest year can cost much of the profit.<br>
> `/new_asset stock EXSEED Example Seeds`
>
> **Off the Watchlist: Example Cinemas**<br>
> You already watch a very similar company.<br>
> `/smart_alert EXCINE off`
>
> Which of the new companies should I look at closely?

"Nothing needs to change" is a good result too.

**Before you act**

- **Check it yourself.** An AI can be wrong or invent something, even with a source. Open the most important source before you save a new asset.
- **Interesting does not mean "buy".** The ideas are a snapshot, not the best of the whole market. Another AI can find others, so comparing two or three answers is worthwhile. Each provider then gets your file.
- **Your data:** the company behind the AI app receives the file. Look through it first. In it are your list, your strategy as you wrote it (without **Financial situation** and without **Other rules** you have not shared), your targets and how many percent each holding makes up. Not in it are your profit or loss, quantities and euro amounts of your positions.

More: [What to know about AI answers](#what-to-know-about-ai-answers)

<details>
<summary>Details: how the answer is built, and what is in the file</summary>

**The answer** has a short part and a detailed one with reasons, risks and sources. It covers up to five points:

1. **Summary:** the most important points in a few sentences.
2. **Worth a closer look:** at most three saved assets that stand out, and why. They are candidates for a [Guide](#-guide-file), no result. Three things are judged apart, because a good company can still be a poor fit for you:
   - **Quality and situation:** how good it is and how it stands now, the same for everyone
   - **My strategy:** which of your rules it meets or breaks
   - **My entry conditions:** [what you wait for before you buy](strategy-questions.md#q-moment), each as met, not met, does not apply or cannot be checked. CaSa checks it, not the AI
3. **Watchlist Review:** what to put on your Watchlist or take off it.
4. **Discover New Assets:** the AI is asked to look once across the whole economy, for developments first and for companies afterwards. Ten companies at most, often fewer, each with what it makes, why watching it fits your strategy
   or not, the strongest point against it, one figure from its own report and the line that saves it in CaSa.
5. **Clean Up:** what you can remove, for example a duplicate or an asset that is no longer traded.

<a id="watching-is-not-buying"></a>

**Watching is not buying.** Your rules say what you buy, not what you watch. So a high risk class alone is no reason to take an asset off. The AI is told to give a reason you can check, to switch off before it removes, and never to propose either for what you hold or what has a target.

At most five changes to your saved assets, each with why, what speaks against it, what to watch and when to look again. What you hold, what has a target and what you traded before is marked, and the AI is told never to propose to delete it.

**The closer look at one company** says how the business works, how the price compares with the profit today, what could go wrong, which of your assets is most like it and what would end the reason to watch it.
"Valuation open" means that the AI found no figure it could rely on.

**The figures:** each should come from the original report. What the AI could not check there is marked "not checked in the original". CaSa cannot check whether it really read a report or searched everywhere;
"Search and sources" at the end of the answer names what it found.

**"Careful" in the file:** a company figure of CaSa is more than three times away from its second value (the profit from the year before, the price compared with earnings from the one on the yearly accounts). This can be an error of the data or a real change. Other errors can remain.

**The file** holds all assets of your list with CaSa's figures and their group, the next date of company results, your checked entry conditions, your strategy text, risk profile and targets, and the share of what you hold in percent. It loads fresh prices, about 4 seconds per asset (50 assets: about 4 minutes).

**Good to know**

- Repeat it regularly with a fresh file. Once a month is often enough. The AI does not remember its last answer; ask on in the same chat.
- The same company can come back: an AI often thinks of names it already knows.
- An AI app that cannot open web pages is asked to say so.
- "Temporary chat" has a different name in each app. A sentence in the file alone cannot rule out that earlier chats play a part.
- The whole economy means the 22 sections of the official European classification, NACE Rev. 2.1 (Eurostat, © European Union, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). A section may stay without a result.

</details>

---

## Alerts

### `/notifications`

One menu, headed **Notifications**, for everything that makes CaSa write to you. Each button shows how it is set right
now, for example **Watchlist: 24 of 32 on**.

```
/notifications
```

**Watchlist**<br>
The assets CaSa watches: tap one to switch its alarms on or off. What you hold is checked even when it is off ([why](configuration.md#assetsini)). Above the list: **➕ New asset** and **🗑 Remove asset**<br>
Same as typing: `/smart_alert`

**Signals**<br>
Which signals should trigger an alarm or an info? The button counts every signal that is not off.<br>
Same as typing: `/smart_alert_config`

**Buy and sell plans**<br>
Your plans as a short list, each with its state, for example **SAP: waiting**. Tap one to see it in full or to delete it.<br>
All plans in full: `/plan_alert`

**Dates**<br>
The dates you want a reminder for, the next one first. Tap one to see it in full or to delete it.<br>
All dates in full: `/event_alert`

**Reports**<br>
Which regular messages do you want, with or without a sound?<br>
Only as a button: [Reports](#reports)

A page opens in the same message, and **⬅ Back** shows the menu again: your chat stays tidy. An entry CaSa cannot use
stands on the button, for example **Dates: 3 upcoming, 1 problem**; tap through to it to read what is wrong. The four
commands are not in the command menu, but they work when typed.
`/plan_alert` is described under [Investment planning](#investment-planning).

### `/new_asset`

Adds an asset to `assets.ini`, so that you do not have to open the file.

```
/new_asset
```

**What happens:**

1. CaSa asks what it is: **Stock**, **ETF**, **Commodity** or **Crypto**.
2. You send the symbol: for stocks, ETFs and commodities the Yahoo Finance symbol (`NVDA`, `RHM.DE`, `BA.L`), for
   a coin its CoinGecko id in small letters (`cardano`).
3. CaSa asks Yahoo Finance or CoinGecko for a price. Without a price nothing is saved and you can send the symbol
   again. With one, CaSa shows the price in euro, the currency it is traded in and a name.
4. Send another name if you like (at most 15 characters), then tap **✔ Save: on** (CaSa watches it and sends
   alarms) or **✔ Save: off** (only `/screening`, `/analyse` and the Guide).

**⬅ Back** in steps 2 to 4 lets you choose the kind again, **✖ Cancel** ends without saving.

CaSa writes one line into the fitting section of the file, keeps the file from before as `assets.ini.bak` and
reloads. In the menu you find it as the button **➕ New asset** above the list of assets: `/notifications` → **Watchlist**.

**Several at once.** Send the symbols in one line, at most 10:

```
/new_asset SAP.DE TSM EUNL.DE
```

CaSa checks each one and shows a list: what it found, with the price, and what it leaves out, with the reason. One
wrong symbol does not stop the others. It also says how many assets would then be on and how many are recommended.
Then you save all of them with one tap, on or off. The names of stocks and ETFs come from Yahoo Finance; a coin is named after its
CoinGecko id.

<details>
<summary>In one line, the right symbol, what stays in the file</summary>

```
/new_asset stock SAP.DE
/new_asset stock SAP.DE SAP
/new_asset crypto cardano
/new_asset crypto cardano, polkadot
```

Format: `/new_asset <stock|etf|commodity|crypto> <symbol> [name]`; CaSa continues with step 3. Without a name it
suggests the one of Yahoo Finance; you can still change it before saving.

- **The right exchange.** The ending of a Yahoo symbol names the exchange (`.DE` Xetra, `.L` London, none = USA).
  Take the one you trade on; a listing in euro needs no exchange rate. The line "traded in USD" shows when it is
  another currency.
- **Several with the kind in front** need a comma between them. Without a comma the words behind the symbol are its
  name.
- **Without the kind** Yahoo Finance says whether a symbol is a stock or an ETF. For a commodity or a coin write the
  word in front.
- **Gold, oil and other futures** (symbols with `=`, such as `GC=F`) cannot be stored. Take an exchange-traded
  commodity, for example `4GLD.DE`.
- **Already listed.** A symbol that is in the file is refused, also one that is hidden with `#` at the start of
  its line.
- **Only in the file:** the comparison index of a stock and names longer than 15 characters
  ([assets.ini](configuration.md#assetsini)).

</details>

### Remove an asset

`/notifications` → **Watchlist** → **🗑 Remove asset**, or typed with a symbol or name:

```
/remove_asset SAP.DE
```

1. Tap the asset or send the line. CaSa shows what will happen and asks once more.
2. Tap **🗑 Yes, remove**. CaSa takes the line out of `assets.ini`, keeps the file from before as `assets.ini.bak`
   and reloads.

- **Your history stays:** transactions, results of earlier sales and the alarm journal. Only open results in the alarm journal are no longer filled in, because CaSa loads no more prices for the asset. The question tells you when there are any.
- **Only no more alerts?** Switch it off instead. It then stays saved under Other Assets.
- **An asset you still hold is not removed:** CaSa would no longer check your loss limit for it. Record the sale
  first. To get no more alarms, switch the asset off instead.
- **Your other files stay as they are.** A plan, a date or a target weight of the asset is named before you
  confirm; it is no longer checked, and you delete it with its own command.
- The last asset cannot be removed: CaSa does not start without one.

### `/smart_alert`

Switches an asset on or off for the automatic analysis that sends alarms.

```
/smart_alert
```

**What you get back:** the page **Watchlist** with the number of assets that are on, and one button per asset, in alphabetical order, with **on** or
**off**, and above them **➕ New asset** ([`/new_asset`](#new_asset)). A tap switches it; the buttons stay for the next change. The buttons show only on and off. Target weights
are set in [`/strategy`](#strategy).

<details>
<summary>Typed form</summary>

```
/smart_alert goog on
/smart_alert goog off
```

Format: `/smart_alert <symbol or name> <on|off>` (`1` and `0` work as well). CaSa asks first and changes it only after your tap on **✔ Yes**. With a wrong input it shows the buttons.

</details>

### `/smart_alert_config`

Sets each signal to **Alarm** (rings), **Info** (silent) or **Off**, separately for stocks and for crypto.

```
/smart_alert_config
```

**What you get back:** an overview with one button per signal and its setting in words, for example
`Positive-5: Alarm`, or `Activity>6: Stocks Info · Crypto Alarm` when the two differ. A tap opens the signal: what it
means and all choices at once.

| Row of buttons | Choices |
|---|---|
| Stocks | Alarm, Info, Off |
| Crypto | Alarm, Info, Off |
| For whom | **All assets** or **Only mine** (only the assets you hold) |

The current choice is marked ✓. A tap saves at once. **⬅ Back** returns to the overview. The settings are saved in
`config.ini`, section `[alerts]` (the last row is the value `for`); see [Configuration](configuration.md). What
each signal means: [Understanding alerts and charts](alerts.md).

### `/event_alert`

Your own dates, such as a central bank meeting. CaSa reminds you one day before, at 08:00 unless you [set another time](configuration.md#schedule-times), with the
daily analysis of the asset. Quarterly results of your stocks are reminded automatically and need no entry
([Features](features.md#events-and-reminders)).

```
/event_alert
```

**What you get back:** the upcoming dates, each in a box with the asset, how many days are left, the date and the
description. Below the list:

- **➕ Add event** asks step by step: asset, date, description.
- **🗑 Delete event** lets you choose the date and asks for confirmation. Then the list is shown again, for the next one.

<details>
<summary>Typed form, several dates at once, special cases</summary>

One date in one line:

```
/event_alert Nvidia 17/11/2026 Q3 earnings after market close
```

Format: `/event_alert <symbol or name> <DD/MM/YYYY> <description>`. CaSa answers "Event saved: …" and when the
reminder comes.

Several dates at once: the asset, then one date per line.

```
/event_alert Nvidia
17/11/2026 Q3 earnings after market close
09/12/2026 Investor day
```

- The dates block of a Guide answer can be pasted as it is, also when Telegram shows it as code. It starts with
  `/event_alert <symbol>`.
- When you send several dates at once, a day on which the asset already has an event is skipped, and CaSa lists each date
  with its result. A single date is saved in addition.
- A date in the past is rejected. For a date today there is no reminder (reminders come one day before). For a
  date tomorrow the reminder and the daily analysis follow right away.
- The dates are saved in `events.ini` ([Configuration](configuration.md)).

</details>

### Reports

The regular messages CaSa sends by itself. Each one can come with sound, without sound or not at all. There is no
command for it: `/notifications` → **Reports**.

**Evening summary**<br>
Your daily profit and loss and the table Daily Watchlist Screening, every day<br>
Off: `/overview` still shows your daily profit and loss

**Weekly trading result**<br>
The chart of your trading result of the last 13 weeks, once a week<br>
Off: `/overview` still shows it

**Monthly report**<br>
How the alarms and the ratings of the Guide did afterwards, on the first day of a month

**Update note**<br>
Tells you that a new version of CaSa is out<br>
Off: `/update` still shows whether there is a newer version

**Strategy Guide (File, Beta)**<br>
The file about your whole list for an AI app, the same as in [`/strategy`](#strategy), on the first day of a month. It
comes into your chat only; you give it to an AI app yourself. A second row of buttons sets the language of the answer<br>
Off (the setting at first): the file comes only when you ask for it in `/strategy`

A tap on a message opens it with three choices:

- **On**: with sound. This is the setting until you change it, only the Strategy Guide starts with **Off**.
- **Silent**: the message comes without a sound.
- **Off**: the message is not sent.

The choice is saved at once and applies to the next message; no `/restart` is needed.

Not set here: alarms and infos (**Signals**), plan alerts (**Buy and sell plans**) and date reminders (**Dates**). A message
about a problem always comes.

File: `[reports]` in [config.ini](configuration.md#reports-the-regular-messages)

---

## Portfolio

### `/portfolio`

One menu for everything about your own positions, each button explained in one short line.

```
/portfolio
```

**Profit and loss**<br>
Today's profit and loss for each position, and your trading results over the last 13 weeks<br>
Same as typing: `/overview`

**Transactions**<br>
Your buys and sales: view them or record a new one<br>
Same as typing: `/transactions`

**Strategy**<br>
Your rules and targets: how you invest, and how much of each stock or ETF you want to own<br>
Same as typing: `/strategy`

A tap shows the same as the command. **⬅ Back** below Transactions and Strategy shows this menu again; Profit and loss
is an answer with pictures and has no button. The three commands, and `/record`, are not in the command menu, but
they work when typed. `/strategy` is described under [Investment planning](#investment-planning).

### `/overview`

Your positions now, instead of waiting for the evening. The button **Profit and loss** of `/portfolio` does the same.

```
/overview
```

**What you get back:** the reply "Creating your profit and loss table and chart …", then the daily
table of profit and loss per position and the trading result of the last 13 weeks as a chart with a short
statement. Without the command the daily table comes with the evening summary and the trading result on Sundays
([Features](features.md#portfolio)).

<details>
<summary>Which data is shown?</summary>

The figures are those of the last daily analysis; the line "Data as of" gives their time. They are kept over a
restart (in `daily_results.pkl`), so `/overview` works right away and shows them until the next daily analysis
runs. If there are none yet, CaSa says that they come with the next daily analysis.

</details>

<details>
<summary>No transactions yet, or the file cannot be read</summary>

- **No transactions yet:** CaSa says so and shows **🟢 Record a buy**, the guided input of [`/record`](#record).
  Target weights alone give no table here: without a position there is no profit or loss. They are in
  [`/strategy`](#strategy).
- **`transactions.csv` cannot be read:** CaSa names the line and what to do. It never changes the file itself.
  When a regular check finds it, the message comes once. Your plans and stops are still checked, with your last known positions.

</details>

### `/record`

Records a buy or a sale. CaSa has no connection to a broker: you enter what you did.

```
/record
```

**What you get back:** "What do you want to record?" with the buttons **🟢 Buy** and **🔴 Sell**.

Buy and Sell ask step by step:

1. The asset, as a button. For a sale only the assets you hold are offered.
2. The net amount in euro: for a buy what you paid including the fee, for a sale what you received after the fee.
   You sold everything? Tap **Record full sale** instead.
3. The quantity (shares or coins).
4. The price per unit from your statement. CaSa works out the fee from it. Or tap **Skip**.
5. The wallet or broker: a button of an earlier one, a new name as a message, or **No wallet**.
6. The date: **Today**, **Yesterday** or **Other date**.
7. A summary with **✔ Save**.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_example.png">
  <img src="figures/knobit_example.gif" align="left" width="64" alt="">
</picture>

**Example.** You buy 10 shares at €50 and pay a €1 fee. Enter €501 as the amount, 10 as the quantity and €50 as the price per unit.

<br clear="left">

After saving, CaSa confirms the transaction and offers **↩ Undo**, which removes it again.

**Record full sale** notes your full position of one asset as sold at the current price. CaSa sells nothing: you sell at your broker. CaSa shows the quantity and
the amount and asks for confirmation (**Save sale** or **Cancel**).

Below a plan alert and below an answer of the Guide (API) the buttons **🟢 Record buy** and **🔴 Record sell**
start the same input for that asset, without the choice of the asset. Some plan alerts also have **Record full sale** as a button of their own.

<details>
<summary>In one line</summary>

```
/record buy Qualcomm 300 2 14/11/2026
/record sell bitcoin 650 0.01
/record sellall Qualcomm
/record sellall Qualcomm 312
```

**`/record buy <symbol or name> <amount €> <qty> <DD/MM/YYYY>`**<br>
A buy on that date. The date is needed

**`/record sell <symbol or name> <amount €> <qty>`**<br>
A sale with today's date

**`/record sellall <symbol or name> [amount €]`**<br>
The full position as a sale today, after confirmation. Without an amount the current price is used; with an amount, your real proceeds

- The one-line forms save no price per unit and no wallet. Use the buttons when you want the fee and the wallet
  recorded.
- If values are missing, CaSa starts the step-by-step input instead. With a name of several words a missing date gives an
  error, and nothing is saved.
- A date in the future is rejected.
- `/record` followed by another word answers "Unknown: …" and shows the two buttons.
- `/buy`, `/sell` and `/sellall` do the same as `/record buy`, `/record sell` and `/record sellall`.
- The transactions are saved in `transactions.csv` ([Configuration](configuration.md)).

</details>

### `/transactions`

Shows your recorded transactions as a table image.

```
/transactions
```

**What you get back:** all your transactions as a table in the style of the daily screening, newest first, with
the number of transactions and the sums bought and sold (and the fees, when recorded). 40 rows fit on one image;
more are sent as several images. Below the table are a link to this explanation and the buttons **🟢 Buy** and **🔴 Sell** (the
same as [`/record`](#record)), **History by asset** (then one button per asset you have traded) and **⬅ Back** to the
menu `/portfolio`. Without a transaction CaSa offers **🟢 Buy** for the first one.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/transactions.png">
    <img src="figures/transactions.png" width="480" alt="Transactions: five invented rows, newest first. Example Software sold once and bought twice, Bitcoin and World ETF bought once each, with date, action, quantity, amount and price per unit">
  </picture>
</p>

What each column means, with an example: [Transactions](glossary.md#transactions) in the glossary.

<details>
<summary>Typed form</summary>

```
/transactions all
/transactions Rheinmetall
```

The buttons and the typed name also work for an asset that is no longer in `assets.ini`. When nothing is found for
the name, CaSa says so and shows the buttons.

</details>

---

## Investment planning

### `/strategy`

What your money is for and by which rules you invest. CaSa's AI functions then look at assets with your goals in mind, and the targets show how your stocks and ETFs
should be divided.

```
/strategy
```

**What you get back:** your risk profile, goal, time horizon, assets, savings plan and loss tolerance, one short line each. Only what you have answered stands there. CaSa shortens your answers only on this page;
**In my own words** means that you have typed the answer. With targets or holdings the picture **Portfolio balance** stands above it. Below it the buttons:

- **✏️ Edit strategy**: [view or change your answers](#edit-my-strategy)
- **🎯 Targets**: how much of each stock and ETF you want to own ([Targets](#targets-of-my-strategy)), and [Split new money](#split-new-money)
- **🤖 Strategy Guide**: an AI app checks your strategy and talks with you about what is still open, if you want ([how it works](#strategy-guide))
- **ℹ️ Help**: this page
- **⬅ Back**: the menu `/portfolio`

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/portfolio_balance.png">
    <img src="figures/portfolio_balance.png" width="480" alt="Portfolio balance: four assets with target, share now and difference and missing shares. World ETF 5 points below its target with 33 shares missing, Example Software 3 points above, Example Pharma on target, Example Energy without a target (sample figures)">
  </picture>
</p>

**How to read the picture:** one row for each stock and ETF, with the holdings of now and the prices of the last daily analysis. **(1 older)** at the top means that one of the prices is from an earlier day. The bar is the share now, the upright line your target ([explained with an example](glossary.md#share-and-target)).

- **Diff**: the difference in percentage points. Plus means you hold more than planned, minus less
- **Missing**: how many shares are missing to your target, when the total of your stocks and ETFs stays the same. Only whole shares are counted, unless you hold parts of a share already. **<1** means that less than one share is missing, **0** that you are on your target (up to half a percentage point below it counts as on target) or above it
- **`–`**: not known, for example without a target or before the first price

**Example:** your stocks and ETFs are worth €100,000 and the World ETF at €150 a share has a target of 70 %. You hold 65 %, so €5,000 are missing. That is 33 whole shares.

**A distance to a target is no reason to buy.** It does not say whether the price is good or the company is healthy.

The figures come from the last daily analysis. When the price of something you hold is missing, the column **Missing** is left out, because all numbers in it would be wrong. It is also left out with hidden amounts (`/settings` → **Privacy**).

**No strategy yet?** Then the page offers:

- **Create my strategy**: six questions to tap. Your answers are saved as you go, and you can skip every question
- **See an example**: a made-up strategy of a beginner. It is no recommendation

After that the [Strategy Guide](#strategy-guide) can look at it, also when you have answered only some of them.

| The six questions | For example |
|---|---|
| **Goal** | Save for retirement |
| **Time horizon** | In over 15 years |
| **Assets** | ETFs |
| **Loss tolerance** | Up to 25 % |
| **Savings plan** | Every month |
| **Risk profile** | Balanced |

A question is not clear? **ℹ️ Explain** below it opens [a simple explanation with an example](strategy-questions.md).

**After the sixth question your strategy is ready.** With an ETF savings plan you need nothing more. **More questions (optional)** goes on with what is still open, one question at a time. **Stop here** ends it at any point, and your answers stay:

- **For everyone**: your financial situation
- **Only when you invest in single stocks or crypto, or your answer to Assets leaves that open**: your limits, and your own rules for buying and selling

CaSa asks only what fits. With ETFs alone it asks nothing about companies or loss limits.

<a id="edit-my-strategy"></a>

#### Edit strategy

All topics stand on one page. Tap a topic and then the question.

| Topic | What it is about |
|---|---|
| **Basics** | The six questions above. They are enough |
| **Financial situation** | Emergency savings, loans, larger expenses |
| **Limits** | **Portfolio limits**: how much one company and all your crypto may make up. **Risk limits**: when you sell to limit a loss |
| **Buying & selling** | Holding period, company quality, what you avoid, entry conditions, buying in parts, selling conditions |
| **Other rules** | Your own text that fits no question |

**Limits** and **Buying & selling** appear when you have chosen single stocks or crypto under **Basics** → **Assets**, and also as long as that answer is open, **Not sure yet** or only in your own words. Own words beside a tapped answer bring no further questions. An answer that is there never disappears.

**Basics · 4/6** means that four of six questions are answered. Inside a topic, ✓ marks the answered ones. 🔒 at **Other rules** means that no AI gets this text. Everything except **Basics** is optional, and a full count does not make a strategy better.

1. Tap your answer. Where several are possible, tap each one and then **✅ Save**. Answers that contradict each other cannot stand together: a new tap takes the other one out
2. **Custom** takes your own words, at most 1,000 characters. They can stand alone or beside the answers you have ticked
3. **Different by asset class** is there for some questions when you have several kinds of investments, for example a savings plan for ETFs only ([how it works](strategy-questions.md#different-by-asset-class))
4. When there is an answer already, the new one stands there as **Not saved yet**. Only **✅ Save** or **✅ Done** changes it, **✖ Cancel** leaves everything as it was

**Loss tolerance** is about your money: how much could you lose without having to change your plans? CaSa never derives a [risk profile](#risk-profile-of-my-strategy) from it.

CaSa no longer asks for the time you want to spend, your reaction to losses and your reviews, because nothing in CaSa depended on them. What you answered earlier stays as it is. You find it under **Basics**, where it is not counted, and can delete it there.

**Three limits that work together** (only for single stocks and crypto):

- **Portfolio limits**: how much of your portfolio one company may make up
- **Risk limits**: when you sell to limit a loss, for example 20 % below your buying price
- **Loss budget per purchase**: how much of your whole portfolio one purchase may lose. You find it as a button under **Risk limits**. When CaSa leads you from question to question, it asks for it right after the loss limit

The loss budget divided by the distance to your loss limit is the largest purchase the budget allows. The limit for one company caps it. **CaSa calculates this itself** from the answers you have tapped, and what you already hold of the same asset counts too ([example](strategy-questions.md#q-budget)). An example for a first purchase with a loss budget of 0.75 % and a limit of 5 % for one company:

| Loss limit below the buying price | Largest purchase by the budget | What you may buy |
|---:|---:|---:|
| 10 % | 7.5 % | 5 % |
| 15 % | 5 % | 5 % |
| 25 % | 3 % | 3 % |

These are rules for you and the AI. CaSa sells nothing and sets no alarm from them, and a price that jumps can cost more than the limit.

**Other rules** holds text that belongs to no question, for example a strategy you wrote before. CaSa keeps it word for word and never sorts it into the questions by itself. **Show my whole strategy** on this page shows everything you have written down.

**No AI gets your Other rules until you share them:**

1. Open **Other rules** and tap **Share with AI …**. CaSa shows the text that would go out, and points to sentences that seem to be about your reserves or debts
2. **Yes, share this text** releases exactly this text. **Stop sharing** ends it at any time. What was sent before cannot be taken back
3. When you change the text, CaSa asks again: **Save, only for me** or **Save and share with AI**

<a id="ai-access"></a>

**AI access**, at the end of **Other rules** → **Show my whole strategy**, says who gets which part when you start an AI feature:

- 🟢 **All AI features you start**: these answers also go into the Guide and the Screening Guide
- 🟡 **Only the Strategy Guide**: these answers never go into the Guide and the Screening Guide
- 🔴 **Guide and Screening Guide: none of your rules**: they answer without them
- 🔒 **No AI**: your own text under **Other rules** that you have not shared. After an update from a version without these questions your old text stands here until you share it

When you have not shared your **Other rules**, CaSa says so again before every Guide and Screening Guide.

**Who gets what** (each only when you start it, or switched on the Strategy Guide once a month)

| | Guide, Screening Guide | Strategy Guide |
|---|:---:|:---:|
| **Financial situation** | No | Yes |
| All other answers | Yes | Yes |
| **Other rules**, shared | Yes | Yes |
| **Other rules**, not shared | No | No |

Write about your own reserves, loans and debts only under **Financial situation**. When another answer mentions them, CaSa keeps this answer out of Guide and Screening Guide too and says so below it. It looks for usual
English and German words and can miss one.

<a id="targets-of-my-strategy"></a>

#### Targets

**Targets** opens one button per stock and ETF that has one, with its %, the highest first.

1. Tap an asset to change its target, or **➕ Add target** (**Set targets** while there is none) and then one of the assets without a target.
   CaSa asks "How many % for …?" and names what is free. A number above that is rejected.
2. Send the number as a message, for example `3`. `0` removes the target; the asset is then behind
   **➕ Add target** again.
3. The page comes back for the next asset. Every change is saved at once. The picture shows the new targets when you go back to `/strategy`,
   messages show them from the next analysis on.

<a id="split-new-money"></a>

**Split new money:** *I have €500. How could I put them into my targets?* Tap it on the page **Targets** and send an amount, for example `500`. CaSa shows how many shares that is for each asset and what is left over. Nothing is sold, bought or saved.

- Each asset below its target gets a part of what it misses. Whole shares only, unless you hold parts of a share already
- **Limit for one company** below a name: your [portfolio limit](strategy-questions.md#q-limits) allows less than your target, so CaSa stops there. Only a limit you have tapped counts; CaSa does not calculate with one in your own words and says so below the table
- **Price of …** below a name: the last price is from an earlier day
- Fees and taxes are not included

<details>
<summary>Details: two bases, missing prices, privacy</summary>

- Targets are percent of your **stocks and ETFs**, without crypto. Commodities you hold through exchange-traded products count with them. Your limit for one company and your loss budget are percent of **everything you hold in CaSa**, with crypto. CaSa does not know your cash.
- The numbers of shares are those of now, after sales and share splits. The prices are those of the last daily analysis.
- When the price of something you hold is missing, CaSa calculates nothing and names it: all other shares would be wrong. A missing price of a cryptocurrency stops it only when you have set a limit for one company, because that limit counts on everything you hold.
- With hidden amounts (`/settings` → **Privacy**) the button is not there, because amounts and numbers of shares are all the table holds.

</details>

<a id="risk-profile-of-my-strategy"></a>

**Risk profile** (under **Edit strategy** → **Basics**) opens three profiles: cautious, balanced, risk-taking. Tap one to choose it, **No profile** removes
it. CaSa never chooses one from your answers. What they mean: [in simple words](glossary.md#risk-profile) and [all rules](configuration.md#risk-profile).

<a id="strategy-check"></a>

#### Strategy Guide

**Does my strategy fit my goals and what I hold?** An AI app such as ChatGPT or Claude compares your rules, your targets and what you hold. It looks for things that are easy to miss, for example a company you own twice: as a share and
inside a fund.

*Another question: what is worth watching? That is the [Screening Guide](#screening-guide).*

**How it works**

You need an answer, a target or shared **Other rules** in `/strategy`, and an AI app that can read a file and search the web. No strategy yet? Tap **Create my strategy** first and answer at least one question.

1. In the chat with your bot, tap **Menu** next to the text field, choose `/portfolio` and tap **Strategy** (or type `/strategy`). Then tap **🤖 Strategy Guide**
2. Read the notice. If you agree, tap **Yes, in English** or **Yes, in German**. The file comes after a few minutes
3. Tap the short sentence below the file. That copies it
4. Share the file with your AI app, or save it and attach it there. Best in a new, temporary chat: earlier chats can influence the answer
5. Switch on the web search, paste the sentence and send it with the file

<details>
<summary>Watch the five steps (20 seconds)</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/strategy_check.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/strategy_check.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/strategy_check.gif">
    <img src="figures/strategy_check.gif" width="480" alt="Send /strategy, tap Strategy Guide, read the notice and choose Yes in your language. Copy the short sentence, share the file and send both with the web search on">
  </picture>
</p>

A simplified example with invented companies. The share menu and the web search look different in each app.

</details>

**When the answer is there**

Read the first part: the result and the advice. Only when you agree to a change: the AI asks what it needs to know and then gives you a message that begins with `/strategy`. Check it, send it to CaSa and tap **✅ Save**.
The answer changes nothing by itself.

The AI may also name assets you only watch that you could switch off or remove, each with a line to copy. The same rules hold as in the Screening Guide: [watching is not buying](#watching-is-not-buying).

**Keeping your strategy is the normal case.** A change costs effort, taxes and fees, so the AI is asked to advise one only for a strong reason.

**What an answer can look like** (shortened, all companies are invented)

Nothing to do:

> **Keep your strategy.** Your rules, your targets and what you hold fit together. The money is for your retirement in 20 years, and your reserve is in a savings account.
>
> *Good to know:* Example Pharma is 12 % down. The business is sound, and by your own rule a falling price alone is no reason to sell.
>
> You don't need to do anything.

A strong reason for a change:

> **Keep the core, change one thing.** In five years you need a third of the money for a flat, but all of it is in shares. If prices fall shortly before, it is missing.
>
> **Proposal:** put a part of your monthly savings into a separate savings account.<br>
> *Benefit:* the money for the flat no longer depends on share prices.<br>
> *Drawback:* this part does not grow when shares rise.
>
> Do you want to change this?

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake:** changing the strategy after every check. Falling prices, news or a small distance to a target are no strong reason. In doubt, keep it.

**Before you act**

- **Check it yourself.** An AI can calculate wrongly, overlook something or advise a change too easily. Compare the figures, open the sources, and ask a second AI before a larger change.
- **You decide.** This is no investment advice. If you are not convinced, keep your strategy. When much is at stake, ask a licensed adviser.
- **Your data:** the company behind the AI app receives the file. Look through it first. In it are your answers word for word, also those under **Financial situation**, which basic questions are open, **Other rules** only if you shared them, your targets, all your assets, and for what you hold its share and your profit or loss in percent. Not in it are quantities and euro amounts of your positions, your plans and dates.

More: [What to know about AI answers](#what-to-know-about-ai-answers)

<details>
<summary>Details: strong reasons, the file, once a month</summary>

- **Strong reasons** hold for years: money you need soon is at risk, your rules contradict each other, or a risk is far larger than you describe.
- **No new companies:** for that there is the [Screening Guide](#screening-guide).
- **The answer** begins with the result and the advice; the reasons, calculations and sources stand below.
- **The new message** `/strategy …` holds only the answers that change, below the word `Changes`. CaSa [shows each one beside your old answer](#proposed-changes) and you choose; everything else stays.
- **The file** also holds your risk profile and CaSa's figures for all your assets, also for those whose alarms are off. That takes about 4 seconds per asset, so about 4 minutes for 50 assets. CaSa names the time; alarms and commands go on meanwhile.
- After a restart of CaSa in these minutes no file comes: tap the button again.
- The button is there as soon as you have a strategy. When only **Other rules** hold something and you have not shared them, CaSa says so and sends no file.
- **Once a month by itself:** `/notifications` → **Reports**. It is off until you switch it on.

</details>

<a id="strategy-builder"></a>

**When something is still open**

You do not need a finished strategy: one answer is enough. CaSa writes into the file which of the basic questions are open, where you chose "Not sure yet", and whether you have targets.

1. The AI first checks what is there. Then it names what is open and offers to talk about it. That is voluntary, and the points can stay open
2. When you say yes, it asks one question at a time and nothing you have answered already. "I don't know" is a good answer. It does not ask for amounts of money
3. When you want to talk about dividing your money, it shows two or three variants, each with its advantage, its drawback and what would be left after an assumed fall, for example when shares lose half. That is an example and no forecast, and it can get worse.
   The AI is asked to prefer none of them: you choose, mix them or leave it open
4. At the end you get the message for CaSa

**Having no targets is no mistake.** The file only offers to talk about them, and you can say no. When you have answered everything and set targets, it holds nothing about such a talk.

<a id="proposed-changes"></a>

**Proposed changes.** When the block holds other words for an answer you have, CaSa shows yours and the proposed one, one question at a time: **Keep mine** or **Take the new one**. A translation counts as a change too. The same holds
for your targets, your risk profile and shared **Other rules**. Answers the block does not name always stay.

```
/strategy
Risk profile: balanced
Targets: VWCE.DE 90, IBM 5
Changes:
== My basic strategy ==
Time horizon: In over 15 years
Savings plan: Every month, always into the world ETF.
END
```

The words `Risk profile`, `Targets`, `Changes` and `END`, the headings and the words before the colons stay in English. To delete an answer, tap **Delete answer** below it in **Edit strategy**. The headings of older versions, such as `== My goals ==`, still work. Text without headings is fine too: it then stands under **Other rules** and goes to no AI until you share it. Only below `Changes:` each answer needs its heading, or CaSa refuses the message; what fits no question stands there below `== My other rules ==`. Rules there you have not shared always stay: the AI did not know them. `END` shows CaSa that nothing was cut off; text below it is left out. `Targets:` replaces all old targets; without this line, or without the risk profile, the old
ones stay. A single target must be below 100 %: for a strategy with one ETF write 99. CaSa then shows `ON TARGET` also when you hold nothing else.

To get the file once a month by itself, switch it on under `/notifications` → [**Reports**](#reports).

<details>
<summary>Details: where it is saved, your own rules, typed form</summary>

- The targets are saved in `strategy.txt`. In the same file, section `[strategy]`, are your own rules
  for the AI Guide ([Configuration](configuration.md)).
- Target weights exist for stocks, ETFs and exchange-traded commodities, not for crypto.
- `/strategie` does the same as `/strategy`.
- A target can also be set in one line: `/smart_alert <symbol or name> target <%>`, for example
  `/smart_alert nike target 3`. `0` removes the target.

</details>

### `/plan_alert`

A trading plan for one asset: a buy zone, a sell zone and a stop. CaSa watches the prices and tells you when the
price turns up again after your buy zone, reaches your sell zone (only for an asset you hold) or closes below your stop. A stop in CaSa is a message after the daily close, not an order at your broker. When exactly a plan
sends a message: [Features](features.md#investment-planning).

```
/plan_alert
```

**What you get back:** your plans with their status, each in its own box with its values as in `planalert.ini`
(`buy-zone`, `sell-zone`, `stop-plan`, the note and the 5-year view). Below the list:

- **➕ Add plan** guides you step by step: the asset (CaSa shows its current price), buy zone, sell zone, stop,
  note. Each of them can be skipped with **Skip**. Then a summary with **✔ Save**.
- **🗑 Delete plan** asks which plan and then for confirmation. Then the list is shown again, for the next one.

After saving, CaSa checks the new plan right away. The buy zone and the sell zone are checked every hour (stocks
Monday to Friday from 08:00), the stop with the daily close.

<details>
<summary>In one line, the plan block of an AI answer, replacing a plan</summary>

```
/plan_alert TSMC 312.15 358.93 305.00 1/4 of the position after a rebound
/plan_alert TSMC 312.15 358.93 - 1/4 of the position after a rebound
```

Format: `/plan_alert <symbol or name> <buy-zone> <sell-zone> <stop-plan> <note>`. Write `-` for a value you do not
use (the second example has no stop). CaSa answers "Plan saved: …" with the values and the current price.

**The plan block of an AI answer.** An answer to 🤖 Guide (File) can contain a block that starts with
`/plan_alert <symbol>` and continues with lines such as `buy-zone = …`. Copy the whole block and send it to the
bot. CaSa shows the plan with the current price and saves it, with the 5-year view, only after a tap on **✔ Save**. A line you
type yourself is saved at once. It also works when Telegram shows the block as code.

**A plan that sleeps until a day.** Results or another date are coming and you want the plan to count only after
them? Add `active-from = DD/MM/YYYY` to the line or to the block:

```
/plan_alert TSMC 312.15 358.93 305.00 after the yearly results active-from = 11/03/2027
```

- Before that day CaSa checks none of the three prices and sends no message. The list shows "sleeps until
  11/03/2027".
- On that day you get one message "Plan active" with the current price and where it stands to your three prices.
  Stocks: at the first check from 08:00 on a weekday; a day at the weekend becomes the Monday.
- What happened before does not count. A price that jumped above the buy zone sends no "Turn up": the price has
  to visit the buy zone again first. A last daily close below the stop ends the plan at once ("Ended before
  buying").
- Only for a purchase plan of an asset you do not hold: with holdings the stop is your exit and must be watched
  from today. If you buy while the plan sleeps, it becomes active at the next check.
- The same line or block with another day moves the day. Without `active-from` the plan is active at once.
- Take the trading day after the date, so that the first close after the news already counts.

The prices of a sleeping plan are from before the date. Look at them again when the plan wakes up.

**A message when the price breaks out upward.** Is your entry a close above a resistance instead of a fall into a
buy zone? Add `break-above = <price>` to the line or to the block:

```
/plan_alert TSMC - 358.93 305.00 after the base break-above = 330.00
```

- The first finished daily close above that price sends one message "Breakout". A price above it inside the
  day sends nothing.
- It needs a stop below it: without a price that says when the idea has failed, CaSa saves no such plan. It
  lies above the buy zone and below the sell zone. A price that is already above it is refused.
- The buy zone may stay empty (`-`), or you use both: "Turn up" after a visit of the buy zone and "Breakout"
  later.
- With `active-from`: if the close is already above the level when the plan wakes up, "Plan active" says so and
  no "Breakout" follows.
- CaSa keeps this price next to `planalert.ini`, not in it. Change it here in Telegram.

"Breakout" reminds you of your own level. It is not a signal with a proven advantage: in CaSa's
[tests](backtest.md) a close above a resistance after a base was not better than buying on any other day.
Many breakouts out of a sideways phase fall back within the first days, however convincing they look in the chart.

**Rules for the prices.** A plan needs a buy zone or a sell zone. The sell zone must be above the buy zone. The
stop must be below the sell zone and not above the buy zone. Otherwise CaSa names the reason and saves nothing.

**One plan per asset.** A new plan takes the place of the old one of the same asset, but never silently:

- Sent in one line or as a block while the asset has an active plan: CaSa shows what would change (old → new) and
  asks **✅ Replace plan** or **Keep the old plan**. The same plan again saves nothing ("Plan unchanged").
- With **➕ Add plan**: the summary before saving says that it replaces the current plan of this asset.

**Status of a plan** in the list: sleeps until a day, waiting, in the buy-zone, turned up after the buy-zone, closed above break-above, at the sell-zone, or
ended (with the reason).

**Buttons below a plan alert.** Depending on the alert: 🟢 Record buy, 🔴 Record sell, Record full sale and, when the
plan has ended, 🗑 Delete plan.

The file: `planalert.ini` ([Configuration](configuration.md)).

</details>

---

## AI Guide

The Guide is a second opinion from an AI on one asset, with your situation in mind. It is started with a button
below every alarm, info and `/analyse`. It judges the situation and can name what your own strategy foresees, up to a purchase or a sale. That is no order: you decide.
What it is for and what it costs: [Features](features.md#ai-guide).

Before every use of an AI, CaSa shows a short notice. **Yes, in English** or **Yes, in German** (Screening Guide: **Start, in …**) confirms it and sets the language of
the answer. The request itself stays English; for German the file says so at its beginning and at its end.

### What to know about AI answers

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_tip.png">
  <img src="figures/knobit_tip.gif" align="left" width="64" alt="">
</picture>

**Knobit's tip.** CaSa follows fixed rules. An AI writes an answer that sounds likely.<br>
Both can be wrong, but in different ways.

**Where does CaSa end, and where does the AI begin?**<br>
CaSa calculates figures and alerts: the same data and settings give the same result. CaSa also writes the request, so it decides what the AI is asked.
The conclusions are the AI's own. CaSa checks the form of a plan or a strategy before it saves one, not whether it is a good idea.

**Why do two AIs answer differently?**<br>
Two people upload the same file. One AI writes "wait for the results", the other "buy a small part". Neither got other figures. The difference can come from:

- **The model.** Each one learned from different texts and weighs things differently. An update can change its answers.
- **Chance.** An AI picks its words partly at random. Even the same AI can answer differently the second time.
- **Your settings.** With an instruction such as "be bold", the answer can turn out bolder.
- **Memory and earlier chats.** Some apps remember what you wrote. If you often said that you like a stock, the AI may agree too readily.
- **The web search.** It can find other pages today than tomorrow.

**Guide (API)** knows no earlier chats and no settings of an app. The model, chance and the web search still make a difference.

**Why should you question an answer?**<br>
An AI can misread a figure, calculate wrongly or invent a source, and still sound sure. An exact target price or "70% likely" is no proof.

1. Compare the important figures with the file or with `/analyse`.
2. Open the sources. Do they exist, do they say this, and how old are they?
3. Ask: "What speaks against it?"
4. Ask once more in a new chat, or ask another AI. If the answers differ a lot, the question is open.
5. Never decide because of an AI answer alone. When much is at stake, ask a licensed adviser.

**Are the data right?**<br>
Not always. Prices from Yahoo Finance, CoinGecko and other services can be wrong, incomplete, out of date or missing, and an AI builds on them. More: [Risks, market data and
liability](../readme.md#risks-market-data-and-liability).

**No investment advice**<br>
An AI does not replace professional investment advice. You decide, and you can lose money, up to all you invested.

**Where do your data go?**<br>
CaSa sends a file only to your own chat. When you upload it, the provider of the AI app gets what is in it: depending on the file your holdings, your profit
or loss and your strategy. With **Guide (API)**, CaSa sends the request to Anthropic. What each one holds: [Privacy](../PRIVACY.md#the-guide-and-ai-services).

**What does "Yes" do?**<br>
It starts only this one request. CaSa does not save that you agreed and asks again next time. The Strategy Guide that comes once a month brings the notice in its
message, without a question: nobody taps, and nothing goes to an AI.

### 🤖 Guide (File)

CaSa sends you the complete request as **one text file** for an AI app such as Claude or ChatGPT. There are no API
costs, and you do not have to copy several messages.

How to use it:

1. Tap **🤖 Guide (File)**, read the notice and tap **Yes** in your language. CaSa answers "Creating the Guide file for … …" with the time
   it takes and sends the file.
2. Share the file with the AI app, or save it and attach it there.
3. Choose a strong model (Claude: Opus, ChatGPT: a thinking model) and switch on the web search.
4. Send it with the short text from the message (tap to copy). It is written in the language you chose, in English:
   "Follow the instructions in the attached file."

The answer stays in the AI app. To take a suggested plan or the dates over into CaSa, copy the block from the
answer and send it to the bot:

| Block in the answer starts with | What it saves |
|---|---|
| `/plan_alert <symbol>` | the suggested plan (instead of the button **Save as plan** of the API answer) |
| `/event_alert <symbol>` | the confirmed dates of the next 4 weeks and the day to check again (instead of the button **Save dates**) |

#### How the answer is built

You can stop reading at any point.

**10 seconds**<br>
A headline with the main question, and one line with what **your own strategy** foresees today, for example
`Your strategy foresees: wait`. Without a strategy, a target or a plan of yours this line is left out.

**One minute**<br>
A short summary: why, what speaks against it and what would change the judgement. Directly below it your **3-month plan**
with the block to copy. While your rules do not allow a purchase yet, a line "No purchase yet:" above it says why, and the plan
watches the price for you. "No plan:" stands there only when nothing sensible can be watched. Then the **dates** of the next
four weeks, also as a block to copy: its last line reminds you to check again. Then **At a glance** with the most important figures.

**About ten minutes**<br>
An article about the asset: the whole answer has about 2,000 words. It leaves out what does not help your decision. Its headlines already tell the main results. It explains the business, the price, what speaks
against it, how the plan is calculated and how the next three months could go. Then come the five years, whether the
company fits your strategy, open questions and the sources.

**A short look at your portfolio**<br>
For a single company, and with rules or targets of yours in `/strategy`, the part on your strategy also asks: does the company
add something new, or does it double what you have? Could it replace a target or take over a part of it? Your shares today and
your targets are judged separately. The result is either "Keep the targets" or a possible change that adds up to 100% again.
Keeping them is as good a result. It is a proposal: CaSa changes nothing in your strategy.

New terms are explained first and named in brackets: "the price fell unusually fast lately (RSI 28)".

#### Ask follow-up questions

With **Guide (File)**, upload the file to your AI app. After the first answer, stay in the same chat and ask about
anything you don't understand. You can also speak your question if your app or phone supports voice input.

**Guide (API)** sends one answer to Telegram per request. You can't continue that conversation in CaSa.

**Example with made-up prices**

**AI**<br>
The stock is up 4% to €78 today.

**You**<br>
Is now a good time to sell?

**AI**<br>
One day isn't enough to tell. There's resistance near €80.

**You**<br>
What's resistance?

**AI**<br>
It's where a rise often stalls. This stock has fallen back near €80 several times.

**Other questions to try**

- "What would suggest the stock is recovering after weeks of losses?"
- "I think the worst is over. What might I be missing?"
- "What would it mean if the stock closed above €80?"

If you've changed a plan, ask for the complete updated CaSa block. Check the prices and details before sending it to
the bot.

**Good to know**

- The file shows what CaSa knew when it was created. Make a new one if prices or circumstances change.
- AI can make mistakes and may agree too readily: [What to know about AI answers](#what-to-know-about-ai-answers).
- When you use an online AI app, you share the file and your messages with its provider.
- This is not personal investment advice. You decide what to do.

<details>
<summary>Details: what the file asks for, typed command</summary>

- The file holds the same data, checks and rules as the Guide (API). Only the form of the answer differs. The AI may search
  the web as often as it needs.
- CaSa does not see the answer. So the AI itself compares the plan with your risk profile, and no button saves it.
- Any AI app that takes text files and can search the web works. The request was written for and tested with
  Claude.
- An answer in an AI app makes no entry in the Guide journal.
- Typed: `/ai_prompt` shows your assets as buttons, `/ai_prompt <symbol or name>` asks for the language at once.
  The command is not in the command menu.

```
/ai_prompt Rheinmetall
```

</details>

### 🤖 Guide (API)

The same request is answered directly in Telegram by Claude. This needs your own Claude API key in `config.ini`;
Anthropic bills each request. Without a key the button is not shown.

How to use it: tap **🤖 Guide (API)**, read the notice and tap **Yes** in your language. CaSa answers that Claude checks news, market and
trend (about 1 minute). The question loses its buttons after the tap, so a second tap starts nothing.

**What you get back:**

- On top a short verdict: the main finding, its reason and when to check again (a condition and a date at the
  latest).
- **At a glance** and **Price levels**: CaSa's own figures, not the AI's.
- Open sections: why, what speaks against it, the 3-month plan and the 5-year plan. For a single company also whether it fits
  your strategy.
- A trading plan with the values for `planalert.ini` whenever there is a price worth watching. While your rules
  do not allow a purchase yet, a line "No purchase yet:" above it says why. "No plan:" only when nothing
  sensible can be watched.

Buttons below the answer:

| Button | What it does |
|---|---|
| **✅ Save as plan** | Saves the suggested plan. Not tapping keeps nothing |
| **📅 Save dates** | Saves the confirmed dates as events with a reminder one day before |
| **🟢 Record buy** | Starts recording a buy of this asset |
| **🔴 Record sell** | The same for a sale; shown when you hold the asset |

The two Record buttons stay after saving.

<details>
<summary>The answer in detail</summary>

- **AI-generated** stands above the answer: the text comes from an AI and can be wrong. Check important figures.
- **At a glance** starts with `Opportunity:` Attractive, Balanced, Unattractive or Insufficient data. That is the
  Guide's rating for the next three months. With a [risk profile](configuration.md#risk-profile) a second line says whether a
  purchase fits it (with Guide (File) it reads `Profile fit:` and CaSa cannot check it). For a single company
  `Strategy fit:` says whether it belongs into your portfolio at all ([what it means](glossary.md#strategy-fit)). Then CaSa's own figures follow: the Investment risk, and
  `Price condition:` No plan, Not yet met, Met, Invalidated or Unable to verify, with the condition CaSa watches.
  With a stop in the plan also `Potential`, `Downside to stop`, `Risk distance` in daily ranges and the
  `Potential/risk ratio`.
- **The sections.** "Why" and "what speaks against it" each have their own headline that says what was found
  for this asset; the second one names the confirmed dates of the next 4 weeks in one line. Then the 3-month plan
  and the 5-year plan. Claude searches the web for news.
- **Does it fit your strategy?** For a single company, when you have written down rules or targets: what it adds to your stocks
  and ETFs, its drawbacks, at most one alternative and whether following it is worthwhile.
- **Checked, nothing relevant.** When needed, a short last section names the checks that brought nothing for the
  rating (for example big investors), without details, so the text stays short.
- **Follow-up.** When the asset already has a plan or an earlier Guide answer, the answer is a follow-up: what was
  expected, what happened since (also after a plan alert or a saved date), what that confirms and what is still
  open. A plan that stays as it is gets "Plan unchanged:" and no new plan. A Guide opened from the button of an
  older plan alert starts from that alert and says what happened since.
- **Notes and sources.** Below the answer a note appears when it was cut off at its length limit or a web search
  failed. The sites Claude cited follow as links ("Sources: reuters.com, …"). Without citations CaSa lists the
  pages of the web search whose publisher the answer names ("Sources named in the answer: …").
- **Several assets.** Requests for several assets are answered one after the other: the next one starts when the
  one before is done, so the second answer takes longer.
- **No double costs.** A second request for the same asset made while the answer is still coming is not sent,
  because each answer costs money.

</details>

<details>
<summary>Saving the plan and the dates, the Guide journal, typed commands</summary>

- **Save as plan.** With an active plan the message first shows what would change (old → new). The same plan
  again offers nothing to save. An answer written before you changed the plan does not overwrite it.
- **Save dates.** A day on which the asset already has an event is skipped.
- **Guide journal.** The rating is recorded in `guide_journal.csv` and checked against the market after 4 and 13
  weeks. This also happens for assets that are off in `assets.ini`: their prices are loaded for it
  ([Configuration](configuration.md)).
- **Typed.** `/ai_api_guide` shows your assets as buttons, `/ai_api_guide <symbol or name>` asks for the language
  at once. It is not in the command menu. `/ai_api_plan` does the same: the Guide includes the plan. Without a
  Claude API key both answer that a key is needed and that `/ai_prompt` works without one.

```
/ai_api_guide Rheinmetall
```

</details>

---

## Settings

### `/settings`

One menu for seven buttons, each explained in one short line.

```
/settings
```

**Status**<br>
Checks for issues: does everything work, and what needs you?<br>
Same as typing: `/status`

**Update**<br>
Finds and installs updates<br>
Same as typing: `/update`

**Restart**<br>
Restarts CaSa<br>
Same as typing: `/restart`

**Pause**<br>
Telegram stops here for some minutes (to test CaSa on a PC)<br>
Same as typing: `/pause`

**Demo**<br>
Sends you a sample alert after some seconds (to show or record CaSa)<br>
Same as typing: `/demo`

**Privacy**<br>
Hides the amounts of your positions in messages or in the Guide request<br>
Same as typing: –

**Dark mode** / **Light mode**<br>
One tap switches all charts and tables, from the next picture on; the button then names the other mode. CaSa cannot see whether your phone is in dark mode<br>
Same as typing: –

**Privacy** shows two switches, **Messages** and **Guide request**. With a switch on, CaSa writes no quantity,
no average cost and no euro amount of a position there, percentages instead. A tap changes it; it applies to
the next message. What it covers and what not: [Privacy](../PRIVACY.md#how-to-send-less).

Why hide amounts in your own chat? In Telegram, chats with a bot are not end-to-end encrypted, so Telegram can read them. This stays so with the
switch on: the amounts are then only missing from CaSa's messages. What you record or ask for with `/record` and
`/transactions` still goes through the chat.

**⬅ Back** below Pause, Demo and Privacy shows this menu again. The first five also work as typed commands.
Status, Update, Restart and Pause are described under
[Administration](#administration).

Where the other settings are changed:

| Setting | Where |
|---|---|
| Which assets are watched | [`/smart_alert`](#smart_alert) |
| Alarm, info or off per signal | [`/smart_alert_config`](#smart_alert_config) |
| On, silent or off per regular message | `/notifications` → **Reports**: [Reports](#reports) |
| Target weights | [`/strategy`](#strategy) |
| Everything else (times, loss limit, keys, beta versions) | the files in the folder `data`: [Configuration](configuration.md) |

### `/demo`

A sample alarm, to show CaSa to someone or to record it.

```
/demo
/demo 30
```

Without a number CaSa asks "after how many seconds?" with the buttons **10 s**, **30 s** and **60 s**. The seconds
give you time to start the recording or to lock the phone. With a number (0 to 120) it starts at once.

**What you get back:** "Demo alarm in about … seconds", then an alarm for one well-known stock (Apple) with its
real chart and figures of the day.

<details>
<summary>What the demo shows and what it leaves out</summary>

- The first line says **Demo – not a real signal**: the trigger shown did not happen.
- Nothing of yours appears. The stock does not come from `assets.ini` and counts as watched, so there is no
  position, no plan and no target weight. Nothing is written to the alarm journal.
- The Guide buttons below it look like those of an alarm. A tap only explains what they do: no file, no paid
  request.
- During a running analysis the demo comes after it.

</details>

### `/help`

A short start: the most important menus, and links to this page, to the alerts and to the glossary. It is not in the command menu; typing
it works.

```
/help
```

---

## Administration

### `/status`

The system check of CaSa: does everything work, and what needs you?

```
/status
```

**What you get back:** at once "Bot running (…). Status of the main program follows (after a running analysis)."
Then one message:

1. **Computer:** name, operating system, disk, memory, CPU load, running time and the alarms since the start.
2. **The result:** "All required checks passed", or the number of issues. Each issue names what is wrong and, after →, what to do. What stops
   your alarms or the next start comes first, what passes by itself last.
3. **The checklist** in four groups: Configuration, Services, Operation and Optional features.
4. **Log:** how many errors, warnings and network problems it holds.
5. **Last checked:** the time of the check, and a link to this explanation.

| Mark | Meaning |
|---|---|
| ✅ | works |
| ⚠ | needs a look: something you set up is faulty, or a service does not answer |
| ➖ | not set up or not run yet; this is no problem |

An example with two issues:

```
⚠ 2 issues found

Schedule
config.ini [schedule] evening_summary: '25:30' is not a time like 09:30
→ Use a time between 00:00 and 23:59. Then send /restart.

Claude API key
Claude refuses the key.
→ Enter a valid key in config.ini [anthropic], or leave it empty. Then send /restart.
```

The check changes none of your files, costs nothing and never shows a key.

Two buttons below the status:

- **📄 Show log file** asks first and then sends `logfile.txt` for your own look. It can hold your assets, holdings and amounts: to report a problem, take the file of
  [`/report`](#report).
- **🗑 Clear log file** asks first and then empties the log (also its older part `logfile.old.txt`), so the error
  counts start again.

<details>
<summary>Every line of the checklist</summary>

**Configuration**

**Settings**<br>
Every value of `config.ini` that CaSa reads, with the same rules as at the start: Telegram, privacy, reports, language of the Strategy Guide, dark mode, features in test. A misspelled name of a setting is not noticed: CaSa then uses the default

**Alerts and schedules**<br>
The alarm limits, the signals in `[alerts]` and every time in `[schedule]`

**Assets**<br>
Every line of `assets.ini`

**Transactions**<br>
Every line of `transactions.csv`, that you never sold more than you bought, and that each position has its asset in `assets.ini`. ➖ without a transaction

**Old copies of your files**<br>
Only when there is one: a file next to `main.py` that CaSa does not use, because it takes the one in the folder `data`

**Services**

**Telegram**<br>
Whether the bot process runs

**Yahoo Finance, CoinGecko, Binance**<br>
One current price from each that your assets need. "Does not answer right now" passes by itself. "Gave no price for …" or "pair unknown" needs a look at the symbol or the pair in `assets.ini`

**CoinGecko API key, Claude API key**<br>
Tested with free requests that use no tokens, for Claude also the name of the model. "Refuses the key" means the key is wrong; "could not be tested" says nothing about the key. ➖ without a key

**Operation**

**Analyses**<br>
One line for each: the last run and how many assets were analysed, for example `Stocks daily · 21:05 · 3/3`, with the date when it was not today. Before the first run since the start: `next run` and its time. ⚠ when an asset failed or a run is overdue. Stocks are analysed Monday to Friday, so a weekend is no delay

**Watchlist**, **Too many assets**<br>
Only as an issue: when no asset is watched, because CaSa then analyses nothing and sends no signals, or when there are more than the free data services allow

**Prices**<br>
The check of the loaded prices in the last runs; one line per asset with its data note ([Understanding alerts and charts](alerts.md))

**Night data**<br>
Every night CaSa loads the risk classes of your assets, for example `Night data 03:01, 24/24 ok`. ⚠ when some could not be loaded, ➖ when CaSa was off at that time. `Quality list` appears only when more than a tenth of the comparison list has no current figures

**Daily jobs**<br>
Whether the last run of every job worked since CaSa started, for example the evening summary, the date reminders, the hourly check of your plans and the update check. An issue names the job and its time

**Computer**<br>
⚠ with less than 1 GB of free disk space, from 1 GB of memory used by CaSa, from 90 % CPU load, from 80 °C (Raspberry Pi). When CaSa cannot write to its folder, the issue is called **Files**

**Journals**<br>
Only when one cannot be read: `alarm_journal.csv` or `guide_journal.csv`

**Log**<br>
⚠ with critical errors, or errors in the last 24 hours. All counts stand at the end under **Log**

**Python and packages**<br>
Python 3.11 or newer, and every package in the version CaSa was tested with (`requirements.txt`)

**Optional features**

**Investment strategy**<br>
Whether `strategy.txt` can be read, the targets stay within 100 % and have their asset in `assets.ini`, and the risk profile is one CaSa knows

**Trading plans, events**<br>
How many are active. An entry that cannot be used is named; the others are checked as usual

**Guide template**<br>
`standard` or `your own` (`ai_prompt.txt`). ⚠ when it cannot be read or has no placeholder at all, because the Guide then gets no figures

**The four levels of the log file:**

| Level | Meaning | In the result |
|---|---|---|
| Critical errors | CaSa or a part of it does not work until you act | from one |
| Errors | One task failed, the rest runs | from one in the last 24 hours |
| Warnings | CaSa gets over them by itself | never |
| Network problems | No internet, a timeout, a server or Telegram not reachable; CaSa tries again by itself | never |

The levels are explained with `logfile.txt` in [Configuration](configuration.md).

**Packages.** A ⚠ names the packages that are missing or have another version than the tested one, for example
`Libs: update pandas`; a version newer than the tested one (installed by hand) is named as
`Libs: newer than tested: pandas`, because a too new package can cause errors as well. With such a line the
status has a third button, **🔧 Install tested versions**: on the CaSa image for the Raspberry Pi one tap
installs the versions of `requirements.txt` and restarts CaSa (1 to 3 minutes; the CaSa version stays).
Elsewhere the button names the way: `casa-update` on the Pi, `install_casa.bat` on Windows, `install_casa.sh` on a Mac or Linux. Python itself is
not changed by it: on the Pi it comes with the CaSa image, elsewhere with the setup. A newer version on PyPI is no point to check, and optional packages may be missing. When PyPI does not
answer, only `requirements.txt` is checked.

**Power (Raspberry Pi 5).** Three more lines under **Computer** show the power of the board now, its average since the start and
the energy since the start, for example `Power about 3.1 W`, `Avg power since start about 2.6 W` and
`Energy about 41 Wh since start`. The average is the energy divided by the hours it was measured over. It is an estimate from the board's power chip,
read every 5 minutes. USB devices, the fan and the losses of the power supply are not included, so a meter at the
plug shows a bit more.

</details>

### `/update`

Looks for a new CaSa release on GitHub now. Without the command CaSa looks once a day at 19:30.

```
/update
```

**What you get back:** "Looking for a new CaSa version on GitHub …", then either that CaSa is up to date or the
new version with a link to its changes. On the CaSa image for the Raspberry Pi the message has the buttons
**⬆ Update now** and **Later**. After **Update now** CaSa installs the version and restarts; the start message
follows in 1 to 3 minutes. Your files stay. A version that cannot be loaded is taken back before the restart, and
**⬆ Update now** never installs a version older than the running one.

While a beta version runs there, the answer also has the button **↩ Back to stable**. After one question CaSa
switches beta versions off, installs the newest stable version and restarts
([Configuration](configuration.md)).

When there is nothing newer, the answer names your update channel: stable versions only, or with `betaupdates = yes` also beta versions
([Configuration](configuration.md)). Where CaSa cannot update itself, the message names the way instead:
`casa-update` on the Pi, otherwise start the setup again (`install_casa.bat` on Windows, `install_casa.sh` on a Mac or Linux, see
[Installation](installation.md)).

### `/report`

Helps you to report a problem. It is in the command menu.

```
/report
```

**What you get back:** two things. First a link that opens the bug report form on GitHub with your CaSa
version, your computer and the Python packages already filled in: you write what happened and add a picture.
Second the file `casa_report.txt`, for the report if you like: the same details, the result of the system check and the last 150 lines of
CaSa's log. For the check CaSa asks the services as with [`/status`](#status); the file names only the parts with an issue and the optional
features that work, for example `Issues: Schedule, Claude API key`. In the
file, keys and tokens are replaced, and so are amounts, prices and percentages; the names of your assets are
not.

CaSa itself sends nothing to GitHub. A report there is public and needs a free GitHub account, so look at the
file before you upload it ([Privacy](../PRIVACY.md#if-you-get-in-touch-with-the-project)).

### `/restart`

Restarts the main program and reloads all your files.

```
/restart
```

**What you get back:** "Restarting the main program …". A restart does not load new program code: after a
program update, stop and start CaSa completely.

### `/pause`

A Telegram pause. It is meant for testing CaSa on a PC with the same bot while the Raspberry Pi keeps running:
the paused CaSa reads no commands and sends no messages for 1 to 720 minutes.

```
/pause
/pause 45
```

Without a number CaSa asks and offers the buttons **15 min**, **30 min**, **60 min** and **120 min**; you can
also type the minutes as a message.

**What you get back:** "Telegram paused for … min, until …".

<details>
<summary>What happens during and after the pause</summary>

- The messages of the pause (alarms, summaries) are held and follow afterwards with the note "Sent late: written
  at …, during the Telegram pause".
- Commands sent while no CaSa reads them are dropped.
- Stop CaSa on the PC before the pause ends. Otherwise both report a Conflict.
- When the time is over, the paused CaSa says so without a sound: "Telegram active again: the pause is over, …",
  with the number of held messages that follow.
- A restart of the paused CaSa ends the pause, then without this note.

</details>

---

## All commands at a glance

**In the command menu** (the button next to the text field)

- [`/analyse`](#analyse) – Daily analysis of one asset, without an alarm
- [`/screening`](#screening) – Table of your Watchlist and what you hold; a button shows all other assets
- [`/notifications`](#notifications) – Menu: Watchlist, Signals, Buy and sell plans, Dates, Reports
- [`/portfolio`](#portfolio-1) – Menu: Profit and loss, Transactions, Strategy
- [`/settings`](#settings-1) – Menu: Status, Update, Restart, Pause, Demo, Privacy, Dark mode / Light mode
- [`/report`](#report) – Report a problem: the form on GitHub, filled in

**Typed, or reached through a button**

- [`/smart_alert`](#smart_alert) – Assets on or off for the alarm analysis. Also: button Watchlist
- [`/new_asset`](#new_asset) – Add an asset to `assets.ini`. Also: button New asset below Watchlist
- [`/remove_asset`](#remove-an-asset) – Take an asset out of `assets.ini`, after a question. Also: button Remove asset below Watchlist
- [`/smart_alert_config`](#smart_alert_config) – Alarm, info or off per signal. Also: button Signals
- [`/event_alert`](#event_alert) – Show, add and delete dates. Also: button Dates
- [`/plan_alert`](#plan_alert) – Show, add and delete trading plans. Also: button Buy and sell plans
- [`/overview`](#overview) – Daily profit and loss, 13-week trading result. Also: button Profit and loss
- [`/transactions`](#transactions) – All transactions or those of one asset, with the buttons to record one. Also: button Transactions
- [`/record`](#record) – Record a buy, a sale or the sale of a full position. Also: buttons below Transactions
- [`/strategy`](#strategy) – Target weights of your stocks and ETFs. Also: button Strategy
- [`/ai_prompt`](#-guide-file) – The Guide request as a file (button 🤖 Guide (File))
- [`/ai_api_guide`](#-guide-api) – The Guide answered in Telegram (button 🤖 Guide (API))
- [`/status`](#status) – Health check and log file. Also: button Status
- [`/update`](#update) – Look for a new version. Also: button Update
- [`/restart`](#restart) – Restart the main program. Also: button Restart
- [`/pause`](#pause) – Telegram pause of 1 to 720 minutes. Also: button Pause
- [`/demo`](#demo) – A sample alarm. Also: button Demo
- [`/help`](#help) – Overview of the commands

<details>
<summary>Other command names that work as well</summary>

| Typed | Does the same as |
|---|---|
| `/alert`, `/alerts` | `/notifications` |
| `/alarm` | `/smart_alert` |
| `/price_alert` | `/plan_alert` |
| `/strategie` | `/strategy` |
| `/buy`, `/sell`, `/sellall` | `/record buy`, `/record sell`, `/record sellall` |
| `/ai` | `/ai_prompt` |
| `/ai_api_plan`, `/ai_api_decision3s` | `/ai_api_guide` |

</details>

**Next:** [Understanding alerts and charts](alerts.md)
