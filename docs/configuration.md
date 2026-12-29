# Configuration

[← Back to the README](../readme.md)

This page answers one question: how do I fit CaSa to my needs? Most things are set in Telegram with a command;
the files behind them are plain text and are described here in full. Beginners need the first table and
[Basic settings](#basic-settings). Everything after that is a reference to look things up in.

**On this page**

- [What do you want to change?](#what-do-you-want-to-change)
- [Basic settings](#basic-settings): where your files are, the one file you edit, keys and tokens, examples
- [Advanced settings](#advanced-settings): [config.ini](#configini), [assets.ini](#assetsini),
  [strategy.txt](#strategytxt), [events.ini](#eventsini-optional), [planalert.ini](#planalertini-optional),
  [transactions.csv](#transactionscsv)
- [Technical reference](#technical-reference): when a change applies, what CaSa checks, how plans are checked
- [Automatically generated files](#automatically-generated-files)
- [Backup and recovery](#backup-and-recovery)
- [Troubleshooting](#troubleshooting)

## What do you want to change?

**Change which signals I get, as alarm (rings) or info (silent)**<br>
`/notifications` → **Signals** (the same as `/smart_alert_config`)<br>
File: `[alerts]` in [config.ini](#configini)

**Switch a listed asset on or off**<br>
`/notifications` → **Watchlist** (the same as `/smart_alert`)<br>
File: [assets.ini](#assetsini)

**Add a new asset**<br>
`/notifications` → **Watchlist** → **➕ New asset** (the same as `/new_asset`)<br>
File: [assets.ini](#assetsini)

**Remove an asset**<br>
`/notifications` → **Watchlist** → **🗑 Remove asset**<br>
File: [assets.ini](#assetsini)

**Set the comparison index of an asset**<br>
Only in the file: [assets.ini](#assetsini)

**Record a purchase or a sale**<br>
`/portfolio` → **Transactions** (the same as `/record`)<br>
File: [transactions.csv](#transactionscsv)

**Set how much of each stock or ETF I want to own**<br>
`/portfolio` → **Strategy** (the same as `/strategy`) → **Edit manually**<br>
File: `[targets]` in [strategy.txt](#strategytxt)

**Choose my risk profile for the Guide**<br>
`/strategy` → **Edit manually** → **Risk profile**<br>
In the file: a line in `[strategy]` of [strategy.txt](#strategytxt)

**Write down my own rules for the AI**<br>
`/strategy` → **Edit manually** → **Change text**<br>
In the file: `[strategy]` in [strategy.txt](#strategytxt)

**Create a plan with buy zone, sell zone and stop**<br>
`/plan_alert`<br>
File: [planalert.ini](#planalertini-optional)

**Add an important date**<br>
`/event_alert`<br>
File: [events.ini](#eventsini-optional)

**Change my loss limit or the times of the analyses**<br>
Only in the file: `[alertsconfig]` and `[schedule]` in [config.ini](#configini)

**Use the AI answer inside Telegram**<br>
Only in the file: `[anthropic]` in [config.ini](#configini)

**Make the evening summary or another regular message silent, or switch it off**<br>
`/notifications` → **Reports**<br>
File: `[reports]` in [config.ini](#configini)

**Get dark charts and tables**<br>
`/settings` → **Dark mode**<br>
File: `[pictures]` in [config.ini](#configini)

**Hide the amounts of my positions**<br>
`/settings` → **Privacy**<br>
File: `[privacy]` in [config.ini](#configini)

Every command is explained in [Telegram commands](commands.md).

## Basic settings

### Where your files are

Your files are in the folder `data` of your CaSa folder (on the Raspberry Pi `~/Python/data`, on the network
drive `\\casa-pi\Python\data`), apart from the program files: an update never touches them, and for a backup
you copy this one folder.

All files are plain text and can be edited with any editor. After a change by hand, send `/restart`.

### Which files do I have to edit?

Only one. The setup wizard writes `config.ini`, and the Telegram commands write the rest.

**`assets.ini`**<br>
Written by: you (the wizard creates an example)<br>
Do you edit it?: **Yes: your list of assets**

**`config.ini`**<br>
Written by: the setup wizard; CaSa adds missing sections<br>
Do you edit it?: Only to look up or change a setting

**`transactions.csv`**<br>
Written by: `/record`<br>
Do you edit it?: No

**`strategy.txt`**<br>
Written by: `/strategy` (target weights, risk profile and your own rules)<br>
Do you edit it?: Not needed

**`planalert.ini`**<br>
Written by: `/plan_alert`<br>
Do you edit it?: No

**`events.ini`**<br>
Written by: `/event_alert`<br>
Do you edit it?: No

**Everything else in `data`**<br>
Written by: CaSa<br>
Do you edit it?: No: [Automatically generated files](#automatically-generated-files)

### The least you need

To watch Apple and Bitcoin, `assets.ini` needs these lines (the stock by its Yahoo symbol, the coin by its
CoinGecko id; `on` = watch it; the index after the stock is optional):

```ini
[crypto]
bitcoin = Bitcoin; on

[stocks]
AAPL = Apple; on; S&P 500
```

Save the file and send `/restart`. CaSa analyses both at the next analysis time and sends an alarm or info when a
signal happens; `/analyse` shows either one at once. Everything else on this page is optional. The calculations
and special cases are in the parts you can unfold.

### Keys and tokens

`config.ini` holds your Telegram bot token and, if you use them, your CoinGecko and Claude API keys. Treat the
file like a password: never post it, never send it to anyone, and do not put it into a public folder or
repository. In the log, on the console and in every message to Telegram CaSa replaces a key or token by `<key>` or
`<token>`, so the log can be shared; your holdings and amounts in it are not replaced. If the bot token was shown
anywhere, create a new one with @BotFather (`/revoke`) and enter it in `config.ini`. More:
[Security and your data](security.md).

### Example configurations

The placeholders in angle brackets stand for your own values.

**A `config.ini` with the least it needs.** CaSa adds the sections `[alerts]`, `[anthropic]`, `[schedule]`,
`[beta]`, `[privacy]`, `[reports]` and `[pictures]` with their defaults at the start.

```ini
[telegram]
token = <your bot token>
chat_id = <your chat id>

[alertsconfig]
seven_day_price_change = 10
previous_alarm_change = 3
total_loss_limit = -5
```

**Fewer messages.** Signals for assets you only watch are limited to the ones you want: set the third value of a
line in `[alerts]` to `portfolio_only`, or the signal to `off`. The same is done in Telegram on the signal's page
in `/smart_alert_config` (All assets / Only mine).

```ini
[alerts]
cross_ema_buy  = info;  info;  portfolio_only
low100         = info;  info;  portfolio_only
pattern_up     = off;   off;   all
```

**A wider loss limit.** One message when a position you hold is more than 10 % below what you paid:

```ini
[alertsconfig]
total_loss_limit = -10
```

**A PC that is switched off at night.** The night job needs a time when the computer is on, and the daily
analysis can run at the times you choose:

```ini
[schedule]
daily_analysis = 18:00, 22:30
quality_list   = 20:00
```

**The AI answer inside Telegram (Guide (API)).** Anthropic bills each request.

```ini
[anthropic]
api_key = <your Claude API key>
model = claude-sonnet-5-5
```

## Advanced settings

Each file has its own chapter: what a setting does, its default, the possible values and their effect.

### config.ini

The settings of the program. The setup wizard writes the file; a section that is missing is added by CaSa at the
start. A comment after a value (`#` or `;`) is not part of the value; in `[alerts]` only `#`, because `;` separates the values there. Changes apply after `/restart`, except
`[alerts]`, `[privacy]` and `[pictures]`, which apply from the next analysis on, and `[reports]`, which applies to the next
message.

```ini
[telegram]
token = <your bot token>
chat_id = <your chat id>

[alertsconfig]
seven_day_price_change = 10     # threshold for Positive-5 / Negative-5 (%), default 10
previous_alarm_change = 3       # minimum change before the same alarm is sent again
total_loss_limit = -5           # loss limit alarm: total P&L of an own position in % (e.g. -5 = alarm when it falls below -5 %)

[coingecko]
# optional: free demo key from coingecko.com/en/developers/dashboard (empty = free public access)
api_key =

[alerts]
# name = <stocks>; <crypto>; <for>: alarm, info or off for stocks and crypto; for = all (every asset) or
# portfolio_only (only assets you hold). Explained in the README; also /smart_alert_config
#                stocks crypto for
positive5      = alarm; alarm; all
score8         = info;  alarm; all
oversold       = alarm; off;   all
cross_ema_sell = alarm; alarm; portfolio_only
loss_limit     = alarm; alarm; portfolio_only
cross_ema_buy  = info;  info;  all
negative5      = info;  info;  portfolio_only
high100        = info;  alarm; portfolio_only
low100         = info;  info;  all
pattern_up     = info;  info;  all
pattern_down   = info;  info;  portfolio_only

[anthropic]
# optional: key for the Claude API (https://console.anthropic.com), empty = Claude API not used
api_key =
model = claude-opus-5-5

[schedule]
# times of the day (24 h, time of this computer); after a change: /restart
daily_analysis  = 09:30, 17:45, 22:30   # daily analysis: stocks Monday to Friday, crypto every day
evening_summary = 19:00                 # ranking and daily P&L
event_reminder  = 08:00                 # tomorrow's dates (events.ini) and quarterly results
update_check    = 19:30                 # new CaSa version on GitHub
trading_result  = Sunday 12:00          # trading result chart once a week (day and time)
quality_list    = 03:00                 # figures of the comparison list (Profit, Safety, Price, Growth), each once a week

[beta]
# Features in test: yes = on, no = off. After a change: /restart
# patterntraining: buttons below daily charts - your verdict on a chart pattern (clear, borderline, wrong) or,
#   when CaSa found none, "There is a pattern" (and which one) or "No pattern"; saved in the folder
#   pattern_labels to train a pattern model later
# phases: a band above the daily chart with the rising, sideways and falling stretches of the shown days
#   (display only, not a signal; the newest stretch can still change with the next days)
# betaupdates: yes = the update check also offers beta versions: new functions earlier,
#   they may still change or have errors; no = only stable versions
# pricecheck: yes = CaSa writes down odd and later corrected daily prices for four weeks (price_log.csv);
#   nothing else changes, nothing is sent
patterntraining = no
phases = no
betaupdates = no
pricecheck = no

[privacy]
# Hide the amounts of your positions (also: /settings -> Privacy): yes = on, no = off
# telegram: no quantity, average cost or euro amount of a position in the messages and images CaSa sends;
#   percentages instead. /record and /transactions still show what you recorded
# guide: the same for the Guide request (file and API): the AI gets your profit or loss and the share of
#   your holdings in percent, no quantity and no amount
telegram = no
guide = no

[reports]
# The regular messages CaSa sends by itself (also: /notifications -> Reports):
# on = with sound, silent = without sound, off = not sent. A change applies to the next message.
# Alarms, plan alerts and date reminders are not set here, and a message about a problem always comes
evening_summary = on
trading_result = on
monthly_report = on
update_note = on
strategy_check = off
strategy_check_language = en

[pictures]
# Charts and tables with a light or a dark background (also: /settings -> Dark mode / Light mode): light or dark
mode = light
```

P&L means profit and loss.

#### `[telegram]`: your bot

**`token`**<br>
The token of your bot from @BotFather. Without it CaSa cannot send anything<br>
Default: none, required

**`chat_id`**<br>
The id of your private chat with the bot, a number without a minus. With the id of a group or a channel CaSa does not start. CaSa answers only this chat; a message from any other chat is ignored<br>
Default: none, required

The setup wizard asks for both ([Installation](installation.md)).

#### `[alertsconfig]`: thresholds

**`seven_day_price_change`**<br>
A number of 0 or more, in %. Positive-5 comes when the 5-day trend line rises above this value, Negative-5 when it falls below minus this value. A higher number means fewer of these signals. No signal had a proven edge in the backtest, also not with 10<br>
Default: `10` (written by the wizard)

**`previous_alarm_change`**<br>
A number of 0 or more. The line must be there, but the usual values make no difference today: every alarm carries the day it belongs to, and the same alarm of an asset is not repeated on the same day<br>
Default: `3` (written by the wizard)

**`total_loss_limit`**<br>
A negative number, in %. The Loss limit comes when the total P&L of a position you hold falls below it: with `-5`, when the position is more than 5 % below what you paid. `-10` warns later, `-3` earlier<br>
Default: `-5`

A missing `total_loss_limit` is added with -5. The other two have no built-in default: the wizard writes them, and
CaSa does not start without them. A wrong value stops the start: the two thresholds must not be negative, and
`total_loss_limit` must be negative.

#### `[alerts]`: alarms and infos

The section is required. Each line is `name = <stocks>; <crypto>; <for>`.

**`alarm` as the first value (stocks) or the second (crypto)**<br>
The message rings. Its trigger line ends in "– worth a look" or "– review your position" (Activity>6: "– look at the Situation"), it can be marked important (Activity>6 never), and it is counted in the alarm journal

**`info` as the first or the second value**<br>
The message arrives silently. Its trigger line has no buy or sell word, it is never important and not in the journal

**`off` as the first or the second value**<br>
No message

**`all` as the third value (for)**<br>
Every asset of the analysis gets the signal. A message for an asset you only watch carries the note "Watched asset – not in your portfolio"

**`portfolio_only` as the third value**<br>
Only assets you hold get it

The signals, their rules and their defaults (in the order stocks; crypto; for):

**`positive5`**<br>
Positive-5: the 5-day trend line is above +10 % (the value of `seven_day_price_change`) and the price is above its 200-day average<br>
Default: alarm; alarm; all

**`score8`**<br>
Activity>6: the first day with Chart Activity above 6, up or down. It asks you to look at the Situation<br>
Default: info; alarm; all

**`oversold`**<br>
Oversold: after a strong sell-off (Chart Activity above 6 with falling prices) the 12-day average turns up<br>
Default: alarm; off; all

**`cross_ema_sell`**<br>
Cross-EMA Sell: the 12-day average falls below the 26-day average (the trend turns down). Only for positions you hold<br>
Default: alarm; alarm; portfolio_only

**`loss_limit`**<br>
Loss limit: the total P&L of a position you hold falls below `total_loss_limit` in `[alertsconfig]`<br>
Default: alarm; alarm; portfolio_only

**`cross_ema_buy`**<br>
Cross-EMA Buy: the 12-day average rises above the 26-day average (the trend turns up)<br>
Default: info; info; all

**`negative5`**<br>
Negative-5: the 5-day trend line is below -10 %<br>
Default: info; info; portfolio_only

**`high100`**<br>
100-day high: after a new highest price of 100 days the 12-day average turns down<br>
Default: info; alarm; portfolio_only

**`low100`**<br>
100-day low: after a new lowest price of 100 days the 12-day average turns up<br>
Default: info; info; all

**`pattern_up`**<br>
Pattern breakout upwards (double or triple bottom, inverse head and shoulders). Daily stock charts only; the second value (crypto) has no effect<br>
Default: info; info; all

**`pattern_down`**<br>
Pattern breakout downwards (double or triple top, head and shoulders). Daily stock charts only; the second value (crypto) has no effect<br>
Default: info; info; portfolio_only

The key of Activity>6 is called `score8`: the name stays so that existing files keep working. The
default follows one idea: buy-relevant signals for `all`, sell-relevant ones `portfolio_only`. `cross_ema_sell`
and `loss_limit` need your position and only come for assets you hold anyway.

No signal showed a proven edge in the backtest; an alarm is a reason to look, not a decision. What each signal
means and how it did: [Understanding alerts and charts](alerts.md) and [the backtest](backtest.md).

**In Telegram:** `/smart_alert_config` has one button per signal. A tap opens its page with a short explanation and
all choices at once: Alarm, Info or Off for stocks and for crypto, and All assets or Only mine. A choice rewrites
only that line. The change applies from the next analysis on, without `/restart`.

**Fewer messages:** set the infos you do not want for watched assets to `portfolio_only`, in the file or on the
signal's page in `/smart_alert_config` (All assets / Only mine).

If the section or a line is missing, CaSa adds it at the start with the defaults.

#### `[schedule]`: times

Times of the day in 24-hour form, in the time of the computer CaSa runs on.

**`daily_analysis`**<br>
One or more times, separated by commas. The daily analysis: stocks Monday to Friday, crypto every day. The defaults run after the close in Asia (09:30), Europe (17:45) and the USA (22:30)<br>
Default: `09:30, 17:45, 22:30`

**`evening_summary`**<br>
One time. The ranking of your assets and the daily P&L<br>
Default: `19:00`

**`event_reminder`**<br>
One time. The reminders for tomorrow's dates (`events.ini`) and quarterly results<br>
Default: `08:00`

**`update_check`**<br>
One time. CaSa looks for a new version on GitHub<br>
Default: `19:30`

**`trading_result`**<br>
A weekday in English and a time (e.g. `Saturday 18:00`). The trading result chart, once a week<br>
Default: `Sunday 12:00`

**`quality_list`**<br>
One time. The night job: first the investment risk of your assets, then the figures of the comparison list<br>
Default: `03:00`

A missing line uses its default. A wrong time (e.g. `25:00`) stops the start with a clear message. Changes apply
after `/restart`. Besides these times CaSa analyses cryptocurrencies every hour and checks your plans every hour;
these two have no setting.

<details>
<summary>More on the schedule</summary>

`quality_list`: at this time CaSa loads the yearly figures of its comparison list (330 large companies,
`quality_list.txt`) that are older than 7 days: each company about once a week, about 20 minutes with a short
pause between the companies so that Yahoo does not slow CaSa down; after 5 failures in a row the rest follows the
next night. Before it, at the same time, CaSa computes the investment risk of every asset of `assets.ini` (about
a minute). On a PC that is switched off at night, set a time when it is on.

CaSa adds the section at the start if it is missing, and the lines `trading_result` and `quality_list` if they are
missing.

The daily analysis at 22:30 has the US closing prices of the same day.

</details>

#### `[coingecko]`: CoinGecko key (optional)

**`api_key`**<br>
Empty: the free public access. With a key (free demo key from coingecko.com/en/developers/dashboard) CaSa uses it<br>
Default: empty

With a key, the limit (30 requests per minute, 10,000 per month) applies per key instead of per internet
connection. That is useful for more cryptos (about 12 instead of about 8) or several CaSa instances on one
network. `/status` checks the key with a free request (the price requests ignore a wrong key).

#### `[anthropic]`: Claude API key (optional)

**`api_key`**<br>
Empty: the Claude API is not used, the button 🤖 Guide (File) still works. With a key the button 🤖 Guide (API) and `/ai_api_guide` answer inside Telegram. Each request costs money, billed by Anthropic<br>
Default: empty

**`model`**<br>
The Claude model that answers. See the comparison below<br>
Default: `claude-opus-5-5` when the line is missing or empty; the setup wizards write `claude-sonnet-5-5`

In a blind comparison of 16 cases (10/12/2026, [docs/dev/model-comparison.md](dev/model-comparison.md)) Opus gave the better
Guide answers, but with web search a Guide answer costs about 1.4 USD with Opus and about 0.3 USD with
`claude-sonnet-5-5`.

CaSa adds the empty section at the start if it is missing.

<details>
<summary>Claude API: package, costs in the log, refusals</summary>

- The Claude API needs the Python package `anthropic`. It is installed together with CaSa (`requirements.txt`).
- The function `func.claude(prompt)` sends a prompt to Claude and returns the answer as text (`web_search=True`:
  Claude may search the web, at most 5 searches by default; the Guide allows 20). Without a key the Claude API is
  not used (`func.claude_available()` is False).
- Each request is billed by Anthropic per token. The answers of `/ai_api_guide` end with a line showing tokens
  in/out, web searches, duration and model, e.g.
  `12,345 tokens in · 678 out · 3 web searches · 41 s · claude-sonnet-5-5`.
- The log shows the same with the cost at list price in USD, never the key. The list prices for the log are in
  `func.CLAUDE_PRICES`.
- Refusal fallbacks are on (not for Haiku): if the model refuses a request, the API retries it once with a
  fallback model.

</details>

#### `[beta]`: features in test

All four are off until you switch them on (CaSa adds the section with `no`). Possible values: `yes` or `no`
(also `on`/`off`, `true`/`false`, `1`/`0`). Another value for `patterntraining` or `phases` stops the start with a
message; another value for `betaupdates` or `pricecheck` counts as `no` and is noted in the log.

**`patterntraining`**<br>
With `yes`: Buttons below the daily charts ask for your verdict on a chart pattern<br>
Default: `no`

**`phases`**<br>
With `yes`: A band above every daily chart marks rising, sideways and falling stretches (beta)<br>
Default: `no`

**`betaupdates`**<br>
With `yes`: The update check also offers beta versions<br>
Default: `no`

**`pricecheck`**<br>
With `yes`: CaSa writes down odd and later corrected daily prices for four weeks<br>
Default: `no`

**Helping to train patterns (`patterntraining = yes`):** puts buttons below the daily charts: three verdicts below
a chart pattern, **There is a pattern** and **No pattern** below a chart without one (crypto too, where CaSa does
not look for patterns). Only who wants to take part switches it on. The charts and their text are the same either
way. What a tap saves: [pattern_labels](#pattern_labels-folder-created-automatically).

**Phases (`phases = yes`, beta):** a flat band above every daily chart (alarms, infos, `/analyse`, plan and date
alerts, the yearly chart) marks the stretches of the shown days as **↗ Rising** (light green), **→ Sideways**
(light blue) or **↘ Falling** (light red), side by side and each as wide as its days, with the change of a rise or
fall of 22 days or more. The newest stretch can still change with the next days. The yearly chart shows the phases of
its last 100 days only. The band needs at least 100 days of prices with a daily high and low, so cryptocurrencies have
none. It is a display only, not a signal. The newest phase
always stands in the block [Situation](glossary.md#situation) of the folded part of a message, also with `phases = no`.

<details>
<summary>How a phase is found</summary>

CaSa tries many ways to cut the last months into rising, falling and flat pieces and takes the one that fits the prices
best with few pieces. A single candle, or a short way up and at once back, is no phase. All steps:
[glossary](glossary.md#phases-beta). Hourly charts have no band. A text that is wider than its stretch is
shortened: without the change, then the arrow alone. It describes what happened and forecasts nothing. How it was
chosen: tests with real charts whose phases a person had judged ([backtesting.md](dev/backtesting.md), "Phase band, version 6").

</details>

**Price check (`pricecheck = yes`):** a measurement, to see how often a price is odd and how often a provider corrects one
later. CaSa looks at the daily closes it loads anyway and writes what stands out into
[price_log.csv](#price_logcsv-created-automatically). No figure, no alarm and no message changes, and no service gets a
request more. It ends by itself after 28 days. If your `[beta]` section does not have the line, add it yourself, then `/restart`.

**Beta versions (`betaupdates = yes`):** CaSa has stable versions and, before them, beta versions with new
functions to try out. Without this line, with `no` or with a value CaSa cannot read you only get stable versions.
With `yes` the update check (daily and `/update`) offers the newest version of all: a beta, and later the stable
version that follows it.

<details>
<summary>Beta versions: what is shown, and how to go back</summary>

- CaSa never goes back to an older version by itself and never offers the running one again. If you switch back to `no`
  while a beta runs, it stays until a newer stable version comes.
- While a beta version runs, the start message and `/status` show `(beta)` behind the version.
  `/update` names the update channel.
- If your `config.ini` has a `[beta]` section without the line `betaupdates`, add the line yourself (CaSa does not
  change the file for it), then `/restart`.
- Back to a stable version at once: while a beta runs on the CaSa image for the Raspberry Pi, the answer of
  `/update` has the button **↩ Back to stable**. CaSa asks once, sets `betaupdates = no` (otherwise the update
  check would offer the beta again), installs the newest stable version and restarts. Without the button: on
  the Pi `casa-update v<version>` with the version you want, on Windows
  `install_casa.bat`, on a Mac or Linux `install_casa.sh`: choose the stable version and answer `y` when it asks whether to go back to the older
  version. Your files stay.
- Files a newer version changed are not overwritten by an older one. An older version can refuse a
  `guide_journal.csv` with newer columns: the Guide journal pauses there and continues after the next update
  (`guide_journal.csv.bak` is the file from before). It ignores `plan_meta.json`.

</details>

### assets.ini

All assets known to the program. You add an asset with [`/new_asset`](commands.md#new_asset) in Telegram or by
writing a line into this file, and remove one with `/notifications` → **Watchlist** → **🗑 Remove asset** or in the
file. The comparison index is set only in the file. Crypto symbols are CoinGecko ids, stock
symbols are Yahoo Finance symbols. Names should have at most about 15 characters; longer names are shortened with
"…" in the daily screening.

```ini
# Format: symbol = Name; on|off; comparison index
#   on   = in the alarm analysis, also when you don't hold it
#   off  = no alarms, only /screening (Other Assets), /analyse and the files for an AI; assets you hold (transactions.csv) are analysed anyway
#   comparison index = not for crypto, optional (e.g. DAX, MDAX, S&P 500, MSCI World or a Yahoo symbol such as ^NDX)
#   # at the start hides the entry completely

[crypto]
# third field: the Binance pair (e.g. BTCEUR), only for the daily high/low of the chart; CaSa fills it in, you can change it
bitcoin        = Bitcoin; on; BTCEUR
cardano        = Cardano; off; ADAEUR

[stocks]
RHM.DE         = Rheinmetall; on; DAX
NVDA           = Nvidia; on; Nasdaq-100
BA.L           = BAE Systems; off

[etf]
VWCE.DE        = Vanguard; on; MSCI World

[commodities]
4GLD.DE        = Xetra-Gold; on; MSCI World
```

**Section**<br>
Decides the type of the asset<br>
Values: `[crypto]`, `[stocks]`, `[etf]`, `[commodities]`

**Symbol (before `=`)**<br>
The asset CaSa loads prices for<br>
Values: CoinGecko id (crypto) or Yahoo symbol (all others)

**Name**<br>
Shown in messages and tables; commands also find the asset by it<br>
Values: free text, best up to 15 characters

**Switch**<br>
`on`: Part of the automatic alarm analysis, also when you do not hold it<br>
`off` or empty: No alarms, only `/screening` (Other Assets), `/analyse` and the files for an AI. An asset you hold is analysed anyway

**Third field, crypto**<br>
Only for the volume profile of the chart. CaSa fills it in<br>
Values: a Binance pair such as `BTCEUR`, or empty

**Third field, others**<br>
The market the asset is compared with. Empty: CaSa chooses<br>
Values: an index name, a Yahoo symbol such as `^NDX`, or empty

**`#` at the start of a line**<br>
Hides the entry completely

`on`/`off` can also be switched in Telegram with `/smart_alert`; that change applies at once, without `/restart`.
Target weights and your own strategy for the AI are in [strategy.txt](#strategytxt).

**Assets you hold are always analysed:** everything you hold according to `transactions.csv` (bought minus sold
above zero) is part of the analysis even with `off`. So it is in the daily P&L, gets the Loss limit and Cross-EMA
Sell (the fast average of the price falls below the slow one). The symbol in `transactions.csv` must be the same
as in `assets.ini` (e.g. `TSM`, not `TSFA.F`). If a held asset is missing in `assets.ini`, CaSa sends one Telegram
message "Positions without prices" with the symbols.

**How many assets with `on`?** The free data services limit the requests:

- **Crypto (CoinGecko): at most about 8, with your own key about 12.** Each coin needs about 26 requests a day
  (hourly analysis); more coins cause "too many requests" errors.
- **Stocks (Yahoo): 30–40 are fine.** About 3 requests per stock and day; the real limit is the number of alarms.
- The start message shows how many are in use, e.g. `6/12 crypto, 12/30 stocks`, and warns when there are more
  than recommended (8 cryptos, 12 with a key, and 30 stocks).

**Which symbol?** Prefer the **home exchange** of each company, where most of it is traded: e.g. `NVDA` for
Nvidia, `ASML.AS` for ASML, `RHM.DE` for Rheinmetall. Small German listings of foreign companies (e.g. `.F`,
`.MU`) often have days without trading and wrong single prices. CaSa converts USD, GBP, CAD, HKD, JPY, NOK, SEK
and other currencies to EUR with the exchange rate at the end of each day.

<details>
<summary>ETFs and commodities</summary>

**ETFs** go into their own section `[etf]` (Yahoo symbols like stocks). Inside CaSa they are handled like stocks
(prices, trading hours, euro conversion); CaSa recognises an ETF itself and shows "ETF" below its name, compares
it with the MSCI World and asks the AI about index, rates and fund instead of company figures. In
`transactions.csv` an ETF can be written as `stock` or `etf`.

**Commodities** (gold, silver, oil ...) go into `[commodities]` as exchange-traded commodities with a Yahoo
symbol, e.g. `4GLD.DE` (Xetra-Gold, in euro, backed by physical gold). Inside CaSa they are handled like stocks
(prices, trading hours, euro conversion); CaSa shows "Commodity" below the name, shows no company figures (no
quality line, no quarterly results), compares them with the MSCI World, puts them into a group "Commodities" in
the split below the daily P&L (not in the currencies) and asks the AI about rates, the dollar, supply and demand
instead of a company. In `transactions.csv` a commodity is written as `stock` (the guided `/record` does it by
itself).

</details>

<details>
<summary>Comparison index: the names CaSa knows</summary>

The comparison index (last field, stocks, ETFs and commodities, optional) is the market a stock is compared with
in the line "Market" and in the AI prompt. Names CaSa knows: S&P 500, Nasdaq-100, DAX, MDAX, SDAX, TecDAX, EURO
STOXX 50, MSCI World, FTSE 100, FTSE MIB, CAC 40, AEX, SMI, IBEX 35, OMX Stockholm 30, OBX, Nikkei 225, TAIEX, Hang
Seng, S&P/TSX; anything else is used as a Yahoo symbol (e.g. `^NDX`). Empty: CaSa chooses the index of the home
country, for German companies DAX, MDAX or SDAX by membership, for ETFs the MSCI World. A change applies at the
next analysis.

</details>

<details>
<summary>Binance pair: what it is for and how CaSa finds it</summary>

The Binance pair (last field, crypto) is the market on Binance whose hourly and daily candles the chart uses for
its volume profile, how much was traded at each price (CoinGecko's free data has one price a day), e.g. `BTCEUR`,
or `NEARUSDT` when there is no euro pair. Nothing else uses it: prices, alarms and analysis stay on CoinGecko.

CaSa fills it in by itself when the line has none (at the start and when `assets.ini` changes; the file before is
kept as `assets.ini.bak`): the coin's ticker from CoinGecko in euro, else in USDT. A coin that Binance does not
list stays empty; its chart spreads each day's volume from the previous to the current price. You can change the
pair; a wrong one shows a warning in the log and the chart works as without it. `/status` checks every pair:
⚠ "Binance pair unknown: …" names the wrong ones. A change applies at the next analysis.

</details>

### strategy.txt

Your buying strategy (private file, never uploaded). CaSa creates it with a short explanation when it is missing.

```ini
[targets]
# share of my stocks and ETFs in %, at most 100 together
VWCE.DE    = 60
MSFT       = 5

[strategy]
Risk profile: balanced
A world ETF is the base.
Single stocks are additions.
I buy quality after a clear fall,
when the price has turned up again.
Holding period: at least one year.
Loss budget per position in EUR: 100
```

**`[targets]`**<br>
The target weight in %. Alarms, infos, the daily P&L and the AI get the line "Share / Target"<br>
Values: `symbol = number`, above 0 and below 100, for stocks and ETFs only. All together at most 100

**`[strategy]`**<br>
Your own rules in plain words. CaSa adds the text to every AI prompt. Empty = "none given"<br>
Values: free text; a line starting with `#` is a comment

**[strategy]**: CaSa adds the text to every AI prompt (`/ai_prompt`, Guide) under "My strategy"; the AI uses it
for the decision and says when a buy would break it. With a loss budget, the Guide works out the size of a first
buy: loss budget / (entry − stop) is the number of shares, times the entry the amount. With €100, an entry at €50 and a stop at €45
that is 20 shares for €1,000. Without a loss budget it gives no euro amount. Comment lines are not sent.

#### Risk profile

One line in `[strategy]`: `Risk profile: cautious`, `balanced` or `risk-taking`. Easiest with `/strategy` → **Edit manually** → **Risk profile**.
Without the line the Guide answers without a profile. In simple words, with an example: [Risk profile](glossary.md#risk-profile) and
[Potential/risk ratio](glossary.md#potentialrisk-ratio).

**What it changes.** The Guide rates the opportunity the same for everyone. Below it stands a second line, for example
`For your profile (balanced): a small first part fits`. The four answers: a purchase fits, a small first part fits, no purchase
yet, a purchase does not fit.

**Cautious**<br>
Investment risk: up to class 4 of 7<br>
Potential/risk ratio: at least 2.5:1<br>
Entry: after a daily close above a resistance and a dip back that held above it<br>
Quarterly results within 14 days: wait for them

**Balanced**<br>
Investment risk: up to class 5 of 7, above it a small first part<br>
Potential/risk ratio: at least 2:1<br>
Entry: after a daily close above a resistance<br>
Quarterly results within 14 days: only a small first part before them

**Risk-taking**<br>
Investment risk: all classes<br>
Potential/risk ratio: at least 1.5:1<br>
Entry: a small first part already after a confirmed low and a clear rise from it<br>
Quarterly results within 14 days: a small first part before them is possible

**What stays the same.** Your own rules and your loss budget come first: a profile never raises the amount you risk. When the
opportunity is unattractive, the data are not sufficient or there is no stop, a new purchase never fits. CaSa checks the risk
class and the ratio of a purchase at today's price itself and can only make the Guide's answer stricter; the reason stands in brackets. The exact ratio counts: 1.96:1 does not reach 2:1.

**Breakout and ratio can exclude each other.** After a breakout the stop is further away and the next resistance is often near. CaSa
therefore works out the potential/risk ratio of a purchase today and after a breakout, up to the next resistance and down to a stop
one typical daily range below the last confirmed low (or with the levels of your active plan). The Guide mentions it when it
matters, for example that the ratio is enough only at or below a certain price. With the same stop and target a later, higher entry
always has the smaller ratio. After a breakout it can be better only because the target moves up to the next level. When your own text says that you only *prefer* a
breakout, a missing breakout is no reason to wait. When your text says nothing about it, the entry of the profile counts.

**A risk class above your profile does not stop a plan.** The Guide still suggests a plan alert when there are clear levels and a
stop. It adds a hint that the risk is above your limit, also in the note of the plan. So CaSa can watch the prices for you, and
you decide later. Without a clear stop there is no plan, whatever the risk class.

The limits are rules of thumb, not tested values. Choose the profile that fits what you can afford to lose, not only what you
dare. An older CaSa passes the line on to the AI as part of your text.

#### Comparison ETF

For a single company the Guide asks whether it offers more than your world ETF ([Strategy fit](glossary.md#strategy-fit)). It takes
the ETF with your largest target. To choose another one, write a line of its own into `[strategy]`:

```ini
Comparison ETF: VWCE.DE
```

**[targets]**: for a buying strategy such as "World ETF 60 %, Microsoft 5 %, …". Targets and alarms are
independent: a target does not switch the alarms on or off. Each alarm and info of the asset ends with the line
`Share / Target: 3.0 % / 5 % (about 420 € below the target)`, or without the amount when the target is reached
(the amount is what you would have to buy so that it has exactly its target weight). It is not a buy or sell
signal: whether it is a good moment is up to you.

**In Telegram:** the target weights are easiest to set with `/strategy` → **Edit manually** (your targets as buttons, the other stocks and ETFs behind **➕ Add target**; it shows
how much of the 100 % is still free and rejects more). A single one also works with
`/smart_alert <symbol or name> target <%>`, e.g. `/smart_alert nike target 3`; `target 0` removes it. Both write
`strategy.txt` and keep its comments and your strategy text. Your own rules in `[strategy]` are
read and changed with `/strategy` → **Edit manually**; the file before the change is kept as `strategy.txt.bak`. A
strategy worked out with an AI app is sent as one [`/strategy` message](commands.md#strategy).

<details>
<summary>Details: above the target and special cases</summary>

- Above the target the line names the excess and how many of your shares that is, e.g.
  `Share / Target: 9.0 % / 5 % (about 840 € above the target: 4 of 9 shares)`: what you would have to sell to be
  exactly at the target if the money leaves your stocks and ETFs; less than one share is not shown.
- The share counts only what is recorded in `transactions.csv`: positions missing there make it too high.
- The share is counted against the value of all stocks and ETFs you hold, crypto not counted, so stocks without a
  target count in the base too.
- The AI prompt and the Guide get the same in the line "Position"; the Guide (`/ai_api_guide`) then ends its
  5-year view with a clear sentence: buy the missing amount now, a first part now (amount in EUR) and the rest
  later, or nothing yet, and why; above the target the same for the excess (sell all, a part with the number of
  shares and the reason for it, or keep it for now).
- The daily P&L has a column "Share" with the share of each stock and ETF in your stocks. With a target it also
  shows the target in its own column and the column "Status" with `BELOW`, `ABOVE` or `ON TARGET` (within half a
  percentage point); share and target are orange when it says `BELOW` ([Understanding alerts and charts](alerts.md#your-daily-pl)). Assets with a target
  appear there also before the first buy (value 0), as soon as you hold at least one asset.
- In each analysis CaSa first analyses all assets and then sends the alarms, so the share comes from the values
  of the same run, also right after a start; only if a stock you hold could not be analysed, the share shows `–`.

</details>

### events.ini (optional)

Your own dates, each for one asset of `assets.ini`. Written by `/event_alert`.

```ini
# Format: name = symbol; DD/MM/YYYY; description
[events]
nvda_20261117  = NVD.DE; 17/11/2026; Q3 earnings after US market close
```

**Name (before `=`)**<br>
Only tells the entries apart<br>
Values: any name, once per file

**Symbol**<br>
The asset the reminder and its analysis are for<br>
Values: a symbol from `assets.ini`

**Date**<br>
The reminder comes one day before, at the time of `event_reminder` (default 08:00). Past dates are ignored<br>
Values: `DD/MM/YYYY` or `DD.MM.YYYY`

**Description**<br>
Shown in the reminder<br>
Values: free text, optional

Entries can also be added with `/event_alert` (typed, with **➕ Add event**, as a dates block copied from a Guide
answer or with **📅 Save dates** below it) and deleted with **🗑 Delete event** in the `/event_alert` list.
Quarterly results of your stocks need no entry: CaSa reminds you of them by itself
([Features](features.md#events-and-reminders)).

### planalert.ini (optional)

Simple trading plans, one per asset, for example from "🤖 Guide (API)" (✅ Save as plan). CaSa watches three
prices: the buy zone, the sell zone and the stop. Everything else (tranche size, "higher low", news) stays in your
note, which comes at the end of every message. A stop in CaSa is a message after the daily close, not an order at
your broker. The file is created with explanations by the first `/plan_alert`.

```ini
[TSM]
buy-zone  = 318.39
sell-zone = 358.93
stop-plan = 305.00
note      = 1/4 of the position after a rebound; also cancel if revenue guidance is cut
start     = 19/11/2026
status    = waiting
thesis-5y = Leading chip maker for AI; build up in small purchases every quarter.
breaks-if = safety risk, growth below 0
review    = 28/02/2027
```

**`buy-zone`**<br>
Buy at or below this price

**`sell-zone`**<br>
Take partial profits at or above this price (below your average cost it is a partial sale at a loss)

**`stop-plan`**<br>
A daily close below this price ends the plan (may be the same as `buy-zone`)

**`note`**<br>
Your own conditions in words; CaSa does not check them. The explanation in the file names at most 160 characters

**`start`, `status`**<br>
Set by CaSa: daily closes from `start` on count for the stop-plan; `status` = waiting, buy_zone, turn_up, target or ended. A `start` in the future is a plan that sleeps until that day (see below)

**`thesis-5y`**<br>
5-year view (optional, also alone without prices): why you want to own it for five years and how to build up; an investment, not trading. The explanation in the file names at most 200 characters

**`breaks-if`**<br>
Stocks: conditions CaSa checks once a day in the yearly accounts (quality figures): `safety risk` (Altman Z'' below 1.1), `growth below 0` (revenue fell last year), `profit lower third` (gross profit per assets in the lower third of the large companies of its sector in CaSa's comparison list and lower than the year before); comma-separated or empty

**`review`**<br>
Date of the next review: CaSa reminds you, then again in 3 months (after the quarterly results)

**`long-status`**<br>
Set by CaSa: "broken …" with the reason when a `breaks-if` condition holds, "ok again …" when it no longer holds

`buy-zone` or `sell-zone` is required (not for a 5-year view alone, which you can only enter yourself: the Guide
suggests no plan without prices, because CaSa could not send a price alert for it); best fill in all three. The
sell-zone must be above the buy-zone, and the stop-plan must be below the sell-zone and not above the buy-zone.
The section name is the symbol as in `assets.ini`. A setting CaSa does not know makes the plan unreadable.

**Two horizons:** the three prices are the 3-month plan (when to buy, when to take profits, when the setup has
failed); `thesis-5y` is the 5-year view (why you own it at all). The 5-year view has no price stop: it ends when
its reason breaks, not when the price falls. When the 3-month plan has ended (stop-plan), the 5-year view stays
and is still checked. A new 3-month plan from `/plan_alert` keeps the 5-year view; the Guide replaces both.
Messages of the 5-year view: "📅 Review your 5-year plan" on the review date and "⚠ 5-year plan: the reason may no
longer hold" once per change.

**When does a plan send a message?** In short:

**Buy zone**<br>
After the price was in your buy zone: a daily close above it again with a rising 12-day average ("Turn up"). The buy zone itself sends no message

**Sell zone**<br>
When the hourly check finds the price at or above your sell zone, for an asset you hold

**Stop**<br>
After a daily close below your stop; the plan ends

The exact rules, by whether you hold the asset, are in
[How plans are checked](#how-plans-are-checked).

**As a block in Telegram:** the answer to the 🤖 Guide (File) gives a plan as this block; copy it as a whole and
send it to the bot (the symbol or the name after `/plan_alert`, empty values stay empty). CaSa shows the plan and saves it after
a tap on **✔ Save**:

```
/plan_alert MSFT
buy-zone = 380.00
sell-zone = 450.00
stop-plan = 365.00
note = Small first part after a turn up above the buy-zone.
thesis-5y = Leading software company; build up slowly after falls.
breaks-if = growth below 0, profit lower third
```

If the asset already has an active plan, CaSa first shows what would change (`stop-plan: 365.00 € → 372.00 €`)
and asks: **✅ Replace plan** or **Keep the old plan**. The same plan again saves nothing, so its start and status
stay. A plan that has ended is not compared: the block is shown as a new plan, starting today. With an empty
`thesis-5y` the 5-year view of the old plan stays. A block with an error (e.g. stop-plan above the sell-zone) is
not saved, the answer names the reason.

**A plan that sleeps until a day:** add the line `active-from = 11/03/2027` to the block (or to the one-line
form of [`/plan_alert`](commands.md#plan_alert)). CaSa saves the day as `start` of the plan and checks no price
and sends no message before it. On that day one message "Plan active" comes with the current price; a last daily
close below the stop-plan ends the plan at once, and a price above the buy-zone waits for a new visit of the
zone. It works only for a purchase plan of an asset you do not hold; when you buy it in the meantime, the plan
becomes active at the next check. The file has no line `active-from`: write it in Telegram, not into the file.

**A fourth price, break-above:** `break-above = 330.00` in the block or in the one-line form of
[`/plan_alert`](commands.md#plan_alert) is a level above the price, e.g. a resistance. The first finished daily
close above it sends "Breakout". It needs a stop-plan below it. CaSa keeps it in `plan_meta.json`, not in this
file, so a line `break-above` typed into the file makes the plan unreadable: set and change it in Telegram. When
you change one of the three prices by hand, the level is dropped and has to be sent again.

**Stock splits:** after a split the prices are per new share. CaSa converts the prices of your plan (10:1:
a tenth), sends one message with the old and the new prices and keeps the plan before it as `planalert.ini.bak`.
If you already typed new prices yourself, CaSa changes nothing.

**plan_meta.json (created automatically):** next to each plan CaSa keeps the price and time when the plan was
saved, the last message it sent for the plan (title, day, trigger) and the prices of the plan it replaced. The
Guide uses them to say what changed since the plan was made. It also holds the level `break-above` of a plan.
You never need to edit this file; without it this comparison and the levels `break-above` are missing (send
those plans again).

### transactions.csv

Written by `/record` (buy, sell, sell all); the columns are the same as on a broker statement:

```
type;symbol;name;action;qty;price;net amount;date;wallet
crypto;bitcoin;Bitcoin;buy;0.01;;500.0;01/01/2024;
stock;ACME;Acme;buy;10;150.00;1507.50;02/03/2026;ING
stock;ACME;Acme;sell;4;160.25;633.10;09/03/2026;ING
```

**`type`**<br>
An ETF can be written as `stock` or `etf`, a commodity as `stock`<br>
Values: `crypto`, `stock` or `etf`

**`symbol`**<br>
The asset<br>
Values: as in `assets.ini`

**`name`**<br>
The name, as saved by `/record`<br>
Values: text

**`action`**<br>
What you did<br>
Values: `buy` or `sell`

**`qty`**<br>
Quantity (shares or coins), as on your statement<br>
Values: a number above 0

**`price`**<br>
Price per unit in EUR from your statement (ING: "Kurs"). Empty = not known<br>
Values: a number above 0, or empty

**`net amount`**<br>
What you paid for a buy **including the fee** or received for a sale **after the fee**, in EUR (ING: "Gegenwert" or "Endbetrag")<br>
Values: a number above 0

**`date`**<br>
The day of the trade<br>
Values: `DD/MM/YYYY` or `DD.MM.YYYY`, not in the future

**`wallet`**<br>
Broker or wallet, e.g. `ING` or `Bitvavo`, only for your overview<br>
Values: text, or empty

<details>
<summary>Stock splits, fees, other currencies, empty lines</summary>

- **Stock splits:** after a split you change nothing. CaSa counts a buy or sale before the split in today's shares
  (Yahoo's prices and dividends are per today's share; the splits come from Yahoo), e.g. 10 shares bought before
  Nvidia's 10:1 split count as 100. A sale after the split is entered in new shares, as the broker shows it.
- **Other currencies:** the net amount is in EUR also for stocks quoted in USD or another currency. CaSa compares
  it with the price converted to EUR, so profit and loss already contain the fees.
- **Fee:** it follows from both: buy = net amount − quantity × price (1507.50 − 10 × 150.00 = 7.50), sale =
  quantity × price − net amount. It is shown and summed in `/transactions`. A buy below or a sale above quantity ×
  price is rejected (more than one cent apart).
- Completely empty lines (e.g. `;;;;;;;;` from a spreadsheet) are ignored.
- The first line with the column names must stay as it is. A faulty line is named with its line number and the
  reason.

</details>

#### `[privacy]`: hide the amounts of your positions

Two switches, both `no` until you change them; the easy way is `/settings` → **Privacy**.

**`telegram`**<br>
With `yes`: Messages and images from CaSa show no quantity, no average cost and no euro amount of a position: percentages instead, charts as for a watched asset, no weekly trading result, no value in the log

**`guide`**<br>
With `yes`: The Guide request (file and API) names your profit or loss and the share of your holdings in percent, no quantity and no amount

A change applies from the next analysis on, with the buttons at once. A value other than yes or no hides the
amounts and is noted in the log. What the switches do not cover: [Privacy](../PRIVACY.md#how-to-send-less).

#### `[reports]`: the regular messages

Five messages can come by themselves; the strategy check is off until you switch it on. Each has one line with `on` (with sound), `silent` (without sound) or `off`
(not sent); the easy way is `/notifications` → **Reports**.

**`evening_summary`**<br>
The evening summary: your daily profit and loss and the Daily Watchlist Screening. With `off`, `/overview` still shows your daily profit and loss and `/screening` all your assets<br>
Default: `on`

**`trading_result`**<br>
The trading result chart, once a week. With `off`, `/overview` still shows it<br>
Default: `on`

**`monthly_report`**<br>
The report on the first day of a month: how the alarms and the ratings of the Guide did afterwards<br>
Default: `on`

**`update_note`**<br>
The note that a new version of CaSa is out. With `off`, `/update` still shows whether there is a newer version<br>
Default: `on`

**`strategy_check`**<br>
The [strategy check](commands.md#strategy) as a file, on the first day of a month after the time of the evening summary. It holds your
strategy text and, for what you hold, your share and your profit or loss in percent. It comes into your chat only. Without a strategy a short message comes instead, with the button for the
[Strategy Builder](commands.md#strategy-builder)<br>
Default: `off`

**`strategy_check_language`**<br>
The language in which the AI answers to that file: `en` or `de`<br>
Default: `en`

A change applies to the next message, with the buttons and by hand, without `/restart`. A missing line counts as
its default. So does a value that is none of the three: CaSa does not switch a message off because of a typing mistake,
and the page **Reports** names the line. The times of the messages are in `[schedule]`.

Alarms, plan alerts and date reminders are not set here, and a message about a problem always comes. An older
version of CaSa ignores the section and sends every message with its sound.

#### `[pictures]`: light or dark

**`mode`**<br>
`light` or `dark`: the background of all charts and tables. The easy way is `/settings` → **Dark mode** or **Light mode**<br>
Default: `light`

With the button it applies to the next picture, by hand from the next analysis on. Any other value counts as `light`; `/settings`
names it. Pictures already in the chat stay as they are. An older version of CaSa ignores the section.

## Technical reference

### When a change applies

| What you changed | When it applies |
|---|---|
| Anything with a Telegram command | No `/restart` needed. A signal setting from `/smart_alert_config` applies from the next analysis on |
| `[alerts]`, `[privacy]` or `[pictures]` in `config.ini`, by hand | From the next analysis on |
| `[reports]` in `config.ini`, by hand | With the next message |
| Comparison index or Binance pair in `assets.ini`, by hand | At the next analysis |
| Everything else by hand | After `/restart` |

`/restart` reloads all your files, not the program code. Sending it after any change by hand is always right.

### What CaSa checks at the start

CaSa reads `config.ini`, `assets.ini` and `transactions.csv` at the start and does not start with a value it cannot use. The reason is
written to `logfile.txt` and the console as a `CRITICAL` line "Program error: …".

`/status` uses the same rules while CaSa runs and names all wrong values at once: send it after a change by hand, before `/restart`.

<details>
<summary>The checks and what CaSa completes by itself</summary>

**Stops the start:**

- `[alertsconfig]` is missing, or `seven_day_price_change` or `previous_alarm_change` is missing or not a number.
- A threshold is negative, or `total_loss_limit` is not negative.
- A line in `[alerts]` is not `<stocks>; <crypto>; <for>` with `alarm`, `info` or `off` and `all` or
  `portfolio_only`.
- A time in `[schedule]` is not a time like `09:30`, `daily_analysis` has no time, or `trading_result` is not a
  day and time like `Sunday 12:00`.
- `patterntraining` or `phases` in `[beta]` is not yes or no.
- `token` or `chat_id` in `[telegram]` is missing, or `chat_id` is not the id of a private chat.
- `assets.ini` is missing, has no asset, has a switch other than `on` or `off`, or a symbol with one of the
  characters `/ \ : * ? " < > |`.
- `transactions.csv` has a wrong header or a line CaSa cannot read.

**Completed by CaSa at the start** (your token, your keys and your comments stay, except comments behind a value in
`[alerts]`; only the missing lines are written):

- `total_loss_limit = -5` in `[alertsconfig]`.
- The section `[alerts]`, or single lines of it, with the defaults.
- The empty section `[anthropic]`.
- The section `[schedule]`, or its lines `trading_result` and `quality_list`.
- The section `[beta]` with all four switches on `no`.
- The section `[privacy]` with both switches on `no`.
- The section `[reports]` with four messages `on`, `strategy_check = off` and `strategy_check_language = en`.
- The section `[pictures]` with `mode = light`.
- `strategy.txt` and `ai_prompt.txt` when they are missing.
- The Binance pair of a crypto line in `assets.ini` that has none.

**A file next to `main.py`:** a file of yours that you put next to `main.py` is moved to `data` at the start,
unless `data` already has one. Then CaSa uses the one in `data`, and the start message and `/status` name the copy
next to `main.py` as "Not used".

</details>

### How plans are checked

Whether you hold the asset according to `transactions.csv` decides the message of a plan in
[planalert.ini](#planalertini-optional):

**Price at or below the buy-zone**<br>
Checked: every hour<br>
Not held: no message: CaSa notes it, the price may still fall<br>
Held: no message

**After the buy-zone: daily close above it again and the 12-day average rising (like the turning point of the 100-day low)**<br>
Checked: once a day<br>
Not held: Plan: Turn up – `Trigger: Daily close 103.50 € on 20/11/2026 > buy-zone 102.00 €, 12-day average rising`<br>
Held: Plan: Turn up (add-on)

**Price at or above the sell-zone (the current price; while the trading day runs the trigger says `Intraday: price …`)**<br>
Checked: every hour<br>
Not held: –<br>
Held: Plan: Sell zone reached, with "Take partial profits as planned"; below your average cost Plan: Partial sale, with the note that this sale is a loss

**Daily close below the stop-plan**<br>
Checked: with the daily closes<br>
Not held: Plan: Ended before buying (no purchase)<br>
Held: Plan: Exit – "Your planned exit level has been breached: review your position and decide whether to follow your planned exit."

Each message comes once and again only after the price has left the zone, at most once per day and plan (a price
moving around the mark does not send a message every hour). Like an alarm it is one message with chart, Chart Activity and
figures; at the top what happened and "Your plan: …", your note at the end. Buttons: turn up and breakout **🟢 Record buy**,
target **🔴 Record sell** (the asset is already chosen, the input starts at the amount), plan ended
**🗑 Delete plan** (when you hold the asset also Record sell and Record full sale).

<details>
<summary>More cases: trading hours, daily closes, date reminders</summary>

- Date reminders from `events.ini` and the quarterly results come the same way with "Trigger: Event tomorrow,
  <date>" or "Trigger: Quarterly results tomorrow".
- At the stop-plan the plan ends; it stays in the file and in `/plan_alert` until you delete it.
- A plan with `break-above`: "Plan: Breakout" ("Breakout (add-on)" when you hold the asset) after the first
  finished daily close above it since the start of the plan, once per plan, with the distance of that close to
  the level and to the stop-plan.
- A plan saved with `active-from` is not checked before its day. On that day: "Plan: Plan active" with the price
  and its distance to the three prices, or "Plan: Ended before buying" when the last daily close is already
  below the stop-plan.
- Buy-zone and sell-zone of stocks are checked Monday to Friday from 08:00 until midnight.
- The stop-plan and the turn up use only finished daily closes: a stock price from an earlier day's analysis can
  be a price during that day (a US stock at 17:45), so after midnight CaSa loads the closes again before it checks
  them.
- Crypto: the close at 00:00 UTC of each day (CoinGecko's value at midnight); while CoinGecko does not have it
  yet, CaSa loads again every hour.
- Each new close is checked once; if no prices come, an hour later again.

</details>

## Automatically generated files

CaSa writes these files and folders in `data` by itself. You never have to edit them. Only `ai_prompt.txt` is
meant to be changed, if you want to.

| File or folder | What it holds |
|---|---|
| [ai_prompt.txt](#ai_prompttxt-created-automatically) | The template of the request to the AI |
| [alarm_journal.csv](#alarm_journalcsv-created-automatically) | Every alarm and what the price did afterwards |
| [guide_journal.csv](#guide_journalcsv-created-automatically) | Every Guide (API) answer and what the price did afterwards |
| `plan_meta.json` | What CaSa remembers next to each plan ([planalert.ini](#planalertini-optional)) |
| `strategy_fit.json` | The last [strategy fit](glossary.md#strategy-fit) of each company |
| [situations.csv](#situationscsv-created-automatically) | Every situation CaSa found, with its early stage and its end |
| [price_log.csv](#price_logcsv-created-automatically) | Odd and later corrected prices, only with `pricecheck = yes`; `price_log.json` holds the closes seen first |
| [pattern_labels](#pattern_labels-folder-created-automatically) | Your verdicts on chart patterns |
| [hourly_bars](#hourly_bars-folder-created-automatically) | Hourly prices for the volume profile of the chart |
| [logfile.txt](#logfiletxt) | What CaSa did and what went wrong |
| `start_error.txt` | The last error that stopped the start, so that Telegram names it only once |
| `daily_results.pkl` | The last daily analysis, so that `/overview` and `/screening` work right after a restart |
| `sent_alarms.json` | The alarms, today's date reminders and the notes about newly listed assets already sent, so that a restart sends nothing twice; for each position the last check of the loss limit |
| `outbox` | Alarms and plan alerts that Telegram has not confirmed yet; they are sent after a restart |
| `version_history.csv` | One line each time CaSa starts with another version; never cut |
| `risk_cache.json` | The investment risk of your assets, computed at night |
| `plots` | The pictures of the charts |
| `logfile.old.txt` | The log before the current one |
| `*.bak` | The copy of a file before CaSa changed it ([Backup and recovery](#backup-and-recovery)) |

Company figures already loaded are in `fundamentals_cache.json`.

### ai_prompt.txt (created automatically)

Template with the data and rules for the AI, used by the `/ai_prompt` file and by `/ai_api_guide`. Both use the
same data and rules, the file asks for a longer answer: the Guide's task and answer format replace the part "D. Output" of the template (changes there have no
effect), an own template without this part is sent in full with the Guide's task at the end. CaSa creates the file
at the start if it is missing; it can be edited freely:

```
Assess {name} ({symbol}, {type}) for a three-month horizon ...

A. My program's data (daily values, {date})
...
```

Placeholders in curly brackets such as `{name}`, `{price}`, `{support}`, `{bottom}` or `{market}` are filled in by
the program, also `{signals}` (alarms and infos the analysis would send today for this asset) and `{evidence}`
(the result of the backtest: no signal had a proven edge).

An unchanged default template is replaced by the current one after an update; your own changes are never
overwritten.

<details>
<summary>The other placeholders</summary>

- `{current_plan}`: your plan for this asset from `planalert.ini` (or "none"), with the price and time when the
  plan was saved, the distances to sell-zone and stop-plan then and today, the Guide's rating when the plan was
  saved, the plan's last alert, the plan it replaced, the last rating of the Guide (API) from the Guide journal
  and, when the Guide was opened from the button of a plan alert, that alert and the alerts after it.
- `{plan_check}`: the price condition CaSa watches (No plan, Not yet met, Met, Invalidated, Unable to verify),
  with a stop-plan the potential, the downside to the stop and their ratio, and what CaSa noticed about the plan
  (price already in a zone, sell-zone below your average cost or well below the resistance).
- `{largest_move}`: the largest one-day change of the last 10 days with its date.
- `{personal_risk}`: your position in euro (loss to stop-plan, a fall like the largest of five years).
- `{investment_risk}`: CaSa's risk class 1–7 with the comparison with the world stock market.
- `{stress}`: the market stress (stocks) or the Crypto Fear & Greed index (Bitcoin).
- `{horizon}`: the time span (stocks: 60 trading days, crypto: 90 days).
- `{lookback}`: only the unit, "trading days" or "days"; the number 100 stands in the template before it.
- `{score}`: Chart Activity, every situation of the day with its number and first day, and the phase of the price.
- `{volume_basis}`: where the volume comes from, and how many times the usual volume was traded on the last day.
- Your own template does not get new data by itself: after an update the log names the placeholders it does not have
  (`ai_prompt.txt is your own version without: ...`). Delete the file and restart CaSa for the current template.
- Your own template without `{current_plan}` still gets the plan and the rule for changes (old value → new value,
  concrete trigger) at the end.
- The leading market is chosen by the company's home country (Nvidia on Xetra: S&P 500), not by the exchange.

</details>

### alarm_journal.csv (created automatically)

Every sent alarm is recorded with date, asset, alarm, price and Chart Activity, the same alarm of the same asset, period
and day once. This shows over time whether the alarms also work on new data and not only in the backtest. On the
1st of each month the report comes at the time of the evening summary (silent or off: `/notifications` → **Reports**):

```text
Alarm            n weeks   20d   60d
Oversold        17   2/3  +1.4  +2.0
```

**`n`**<br>
Number of alarms

**`weeks`**<br>
Weeks with a 60-day result / weeks with alarms. Alarms of one calendar week count once, as their mean: they often come from the same market move

**`20d` / `60d`**<br>
Average change compared with the market after 0.2 % costs, in percentage points. + = better than the market; for sell alarms + = fell more than the market. Activity>6 has no direction, so a rise or a fall after it is neither right nor wrong: `–`

**`(old)`**<br>
Activity>6 and Oversold recorded by a version before 0.1.42. Their rules were different, so they have a line of their own

Conclusions only from about 30 weeks with a result per alarm. The file is private and not part of the repository.

<details>
<summary>How the results are filled in</summary>

After 20 and after 60 trading days (crypto: days) CaSa fills in the price, the change in % and the change
compared with the market over the same days (`excess_20`, `excess_60`; stocks: their leading index as in the
analysis, crypto: Bitcoin, both in euro; Bitcoin itself has no market to compare with, `index` = `-`). Against a
market that includes dividends (DAX, MDAX, SDAX, TecDAX, OBX, a fund) the comparison counts the dividends of the
stock in between too; the change in % (`return_20`, `return_60`) is the price alone.

</details>

### situations.csv (created automatically)

Everything the search for [situations](situations.md) finds in the daily analysis, also what a message does not show. One
line per situation, updated once per finished trading day. The file itself stays on your device; the situations of the
day also stand in the messages and in the Guide request. It lets you look up later what followed what. Delete it whenever you like; CaSa starts a new one.

**`number`, `situation`**<br>
The number and the name. Two marks have no number, because no message shows them: `higher high` and `lower low`. They say
that the newest turning point of the price is above (below) the one before

**`state`**<br>
`forming`: an early stage<br>
`complete`: finished and still valid<br>
`broken off`: the early stage ended without being completed<br>
`over`: it was complete and is no longer valid

**`begin`, `recognised`**<br>
The day it began, and the first day CaSa could say so. The first one is only known afterwards. To judge what would have been
possible, count from `recognised`

**`completed`, `ended`, `last_day`**<br>
The day an early stage was completed, the first day it was gone, and the last day it was there

**`price`**<br>
The closing price in euro on the day it was recognised

**`days`**<br>
The percentage of every day of the early stage: `2026-03-04=60 2026-03-05=80`

An older version of CaSa ignores the file. On days CaSa was off, nothing is written.

### guide_journal.csv (created automatically)

Every answer of the 🤖 Guide (API) is recorded with its opportunity rating (Attractive, Balanced, Unattractive or
Insufficient data). 4 and 13 weeks later CaSa fills in what the price did. On the 1st of each month the report
follows the alarm journal:

```text
Rating     n weeks    4w   13w   low
Attract.   3   1/2  +2.1  +4.0  -6.5
Balanced  11   4/7  -0.8  -1.5  -9.0
```

**`n`**<br>
Number of Guide answers

**`weeks`**<br>
Weeks with a 13-week result / weeks with answers. Answers of one calendar week count once, as their mean

**`4w` / `13w`**<br>
Average change compared with the market, in percentage points

**`low`**<br>
The average lowest close on the way to the 13-week result, in % of the price of the answer: the loss you would have had to sit through

A useful rating shows Attractive above Balanced above Unattractive. Conclusions only from about 30 weeks with a
result per rating.

Below the table the report says how often an answer came with a plan, e.g. "Plans: of 12 answers 3 suggested a
plan, 2 kept your plan, 7 gave none." Answers you read in an AI app (🤖 Guide (File)) are not counted: CaSa
never sees them. The file is private and not part of the repository.

<details>
<summary>What a row holds and how the results are filled in</summary>

- A row also holds: whether it was a first answer or a follow-up, the price condition and the potential/risk ratio
  at that time, whether you held the asset, the last close CaSa has for it (date and price) and the Claude model
  that answered.
- What the answer did about a plan (`plan`: suggested, unchanged, none, or not usable when its block could not
  be saved) and why (`plan_reason`: the Guide's own sentence behind "No plan:" or "Plan unchanged:", at most
  160 characters).
- A second answer for the same asset and the same close replaces the first, so asking twice on one day counts
  once.
- 4 and 13 weeks later (the first close on or after that day) CaSa fills in the price, the change in %, the lowest
  and highest close on the way there in % (`low_4w`, `high_4w`, `low_13w`, `high_13w`), for stocks also the lowest
  low and highest high inside the trading days (`daylow_…`, `dayhigh_…`; empty for crypto, where CaSa has one
  price per day) and the change compared with the market over the same days (`excess_4w`, `excess_13w`; as in the
  alarm journal: stocks their leading index, crypto Bitcoin, both in euro, dividends counted against a market with
  dividends).
- With an active plan the row keeps its stop-plan (`stop`); `stop_hit` is the day of the first daily close below
  it within 13 weeks or `no` (only a daily close ends a plan, a low inside a day does not), and the report says
  how many rated answers saw one: a good 13-week result can hide a plan that ended on the way.
- Several answers for one asset with the same rating follow the same price: the report says how many such repeats
  it holds.
- The column `method` tells the rows apart: `2` is the rating; rows with `1` hold a decision word (Buy, Wait,
  Hold ...) and the report lists them in a table of their own. Useful calls show Buy and Add above Wait, and Reduce below Hold.
- Assets outside the alarm analysis (off in `assets.ini`) are recorded too: CaSa loads their prices for the answer
  and for the results.
- An answer is not recorded when it has no line `Opportunity: ...` or no prices can be loaded.

</details>

### price_log.csv (created automatically)

Only with [`pricecheck = yes`](#beta-features-in-test). One line for each thing that stands out in the daily closes of the
assets you watch, for four weeks. The file stays on your device. Delete it and `price_log.json` whenever you like; with the
switch on, the four weeks then start again.

**`found`, `type`, `symbol`, `day`**<br>
When CaSa saw it, stock or crypto, the symbol, and the trading day it is about

**`check`**<br>
`jump`: 20 % or more from one close to the next (crypto 25 %)<br>
`jump back`: the next close is back where the price was before the jump<br>
`same close`: three or more equal closes in a row<br>
`corrected`: a close is no longer the one CaSa saw first<br>
`day gone`, `day added`: a day the provider took back or delivered later<br>
`old`: no new close for 6 calendar days (crypto 2)<br>
`other source`: on one day the ratio of CoinGecko to Binance is 3 % or more away from the days around it; compared only when CaSa draws a crypto chart

**`before`, `value`, `detail`**<br>
The two closes, as far as there are two (`other source`: none), and their difference. `near factor 100` can be a wrong unit, `near factor 2` a split. `all days` means that every
stored day changed by the same factor: a split or a new adjustment, no single wrong price

A line is no proof of a fault: a real jump looks the same. Stocks are in the currency of their exchange, crypto in euro.

### pattern_labels (folder, created automatically)

With `patterntraining = yes` in `[beta]` there are three buttons below every chart that shows a chart pattern
(alarms, infos, `/analyse`, plan and date alerts): **Pattern: clear**, **borderline** and **wrong**. They ask about
the pink pattern as it is drawn: is it a clear pattern of that name? Your answers are real judged charts to train
and test a pattern model later; CaSa itself does not use them yet.

<details>
<summary>What is stored and how to change an answer</summary>

When the chart is sent, CaSa keeps the closing prices the pattern was found in, its points and a copy of the image
in `pattern_labels/pending`. A tap moves them with your verdict to `pattern_labels/clear`,
`pattern_labels/borderline` or `pattern_labels/wrong` and adds one line to `pattern_labels/labels.csv`; the
buttons then become one button with your answer, **Revise: clear**. Changed your mind? A tap on it takes the
answer back (out of its folder and `labels.csv`) and shows the choices again.

Below a daily chart without a pattern there are two buttons instead, **There is a pattern** and **No pattern**,
also below crypto daily charts, in which CaSa does not look for patterns itself (its rules were not good enough
there), so your answers are the only pattern data for crypto. Hourly charts get no buttons. **There is a
pattern**: a tap shows the six patterns CaSa knows (Double Top, Double Bottom, Triple Top, Triple Bottom, Head and
Shoulders, Inverse Head and Shoulders) and **Cancel**; the one you choose keeps the chart in
`pattern_labels/missed` (verdict `missed`, no status, no points: CaSa did not see it). **No pattern** keeps it in
`pattern_labels/no_pattern` (verdict `no_pattern`): a chart without a pattern, confirmed by you. The same chart
below several messages of one analysis counts once. Charts you do not answer within 30 days are deleted from
`pending`.

```text
judged;id;type;symbol;name;pattern;status;chart_date;verdict;file
2026-12-14 18:02;0e457642d758;stock;NESN.SW;Nestle;Double Bottom;forming;2026-12-14;clear;clear/2026-12-14_NESN.SW_Double-Bottom_0e457642d758
2026-12-15 18:05;5b1f09c2a7e3;stock;NESN.SW;Nestle;Triple Top;;2026-12-15;missed;missed/2026-12-15_NESN.SW_Triple-Top_5b1f09c2a7e3
2026-12-16 18:01;9c40d2e61f8a;stock;NESN.SW;Nestle;;;2026-12-16;no_pattern;no_pattern/2026-12-16_NESN.SW_no-pattern_9c40d2e61f8a
```

Each answered chart is a JSON file (all closing prices with their dates, CaSa's pattern points and neckline with
date and price, the pattern's state, the asset type (`stock` or `crypto`, also a column of `labels.csv`), whether
CaSa looked for a pattern, who found it and your answer) and the chart image with the same name.

</details>

### hourly_bars (folder, created automatically)

The hourly bars of the chart's volume profile, one file per asset (`stock_SAP.DE.csv`, `crypto_bitcoin.csv`):
stocks from Yahoo (a year), crypto from Binance (the pair in `assets.ini`, 260 days). CaSa adds new bars when the
file is older than an hour and drops bars older than about two years. Nothing to edit; a deleted file is loaded
again at the next chart.

### logfile.txt

Written by the program for error analysis and monitoring, one line per event: date, time, level, message.

```text
2026-11-15 16:39:00  INFO      CaSa 0.1.19 started on raspberrypi (Linux 6.12, Python 3.13.5), CoinGecko key yes
2026-11-15 16:39:59  WARNING   CoinGecko ripple: too many requests (attempt 1/5), waiting 60 s
2026-11-15 16:40:12  INFO      Analysis crypto 100d done: 6/6 ok, 1 alarms, 0 failed, 23 s
2026-11-15 16:41:02  ERROR     Analysis NVD.DE (100d) failed: no data received (symbol unknown to the source, source unavailable or too many requests)
2026-12-13 22:58:10  NETWORK   Telegram: network error (httpx.ReadError: ), try 2 of 4 in 5 s
```

The keys of `config.ini` (Telegram token, CoinGecko and Claude keys) never appear in the log or the console: CaSa
writes `<key>` or `<token>` instead, also inside error messages of libraries, but your assets, holdings
and amounts can stand in it: read it before you share it, or use the file of `/report`. Above 1 MB the file is renamed to `logfile.old.txt` and a new log starts.

| Level | Meaning |
|---|---|
| `CRITICAL` | CaSa or a part of it does not work until you act |
| `ERROR` | One task failed, the rest runs (one asset, one message, one command) |
| `WARNING` | A problem CaSa gets over by itself (a busy server, a retry) |
| `NETWORK` | A server could not be reached; CaSa tries again by itself |
| `INFO` | Status: start with version and device, analyses, each Telegram message as "sent" once it arrived |

<details>
<summary>The levels of the log in detail, and messages that could not be sent</summary>

- `CRITICAL` (Python's name) covers: program or bot stopped, two instances with the same bot (for tests on a PC:
  `/pause` on the other one first), update failed, `planalert.ini` not readable, Claude key or model rejected.
- `NETWORK` is CaSa's own level: no internet, a timeout, a gateway or Telegram that does not answer. Too many
  requests are a `WARNING`.
- `DEBUG` is not used.
- Errors that a library (e.g. yfinance) only shows in the console are written as well, with the library's name.
- Lines of an older log can say `WARN` instead of `WARNING` and have no `CRITICAL`.
- Errors include the full details below the line.
- Short Telegram connection problems are only one `NETWORK` line per try (the bot retries on its own; a tap or a command after 1 and
  3 seconds).
- A message that cannot be sent after three more tries (5, 15 and 45 seconds) is kept with its chart and tried
  again every 2 minutes for up to 24 hours ("not sent, no connection: kept"); newer messages wait behind it, a late
  message says when it was written, and one older than 24 hours is dropped with an `ERROR` line. Kept messages
  are lost when CaSa stops, with one exception: alarms, infos, plan alerts and date reminders stand in the folder
  `outbox` until Telegram has confirmed them. They are sent first after the next start ("Sent late: written at …,
  CaSa was restarted before it could be sent") and tried for 7 days; then one message names what was given up. A loss limit alarm is never given up.
- A loss limit alarm goes before all other waiting messages.
- When Telegram answers but a picture or file does not get through (too large, an upload that breaks off), the text is sent alone
  after a few minutes, with a line that says so and a `WARNING` in the log. If Telegram did not confirm the picture, it can be
  there already: the line then says that too.
- If CaSa stops at the very moment a message is being sent, nobody can say whether it arrived: Telegram cannot be asked. The
  message then comes again with the note "Sent again: … CaSa stopped while it was being sent, so you may have it already".
- Two instances with the same bot (e.g. PC and Raspberry Pi) are reported as one clear `CRITICAL` line.

</details>

Every 6 hours a **health check** is written to the log (not sent to Telegram): uptime, Telegram bot, last run of
each analysis, alarms since the start, plan alerts, memory, free disk space and log size. If something looks
wrong (bot stopped, hourly analysis older than 2 h, analyses failing, less than 1 GB disk space), the line is a
`WARNING` with the problems at the end:

```text
2026-11-19 12:00:00  INFO      Health check: up 3 d 5 h, bot ok, crypto 100h 19/11 11:43 6/6 ok, stocks 100d 19/11 09:30 14/14 ok, alarms since start 2, plan alerts 1, memory 172 MB, disk free 21.4 GB, log 42 KB
```

Useful searches, e.g. on a Raspberry Pi: `grep -a "CaSa 0" logfile.txt | tail` (starts and versions),
`grep -a "Health check" logfile.txt | tail` (state), `grep -a -E "CRITICAL|ERROR" logfile.txt | tail` (errors),
`grep -a NETWORK logfile.txt | tail` (network problems).

The button **🗑 Clear log file** below `/status` empties `logfile.txt` and removes `logfile.old.txt` after a
question (it cannot be undone; tap **📄 Show log file** first to keep a copy). The new log starts with the line
"Log file cleared with the button below /status.", and `/status` counts errors from then on.

## Backup and recovery

**One folder holds everything.** All your files are in `data`. For a backup, copy this one folder to another
place. An update never touches it.

**CaSa keeps one copy, not a history.** In the cases of this table CaSa keeps the file from
before next to it with `.bak` at the end. Other changes, such as a new section or the status of a plan, make no copy:

| Copy | Written when |
|---|---|
| `assets.ini.bak` | You add an asset with `/new_asset` or remove one with **🗑 Remove asset**, or CaSa fills in the Binance pair of a crypto line |
| `strategy.txt.bak` | You change the strategy text in Telegram |
| `config.ini.bak` | The setup wizard on Windows, Mac or Linux changes your settings |
| `planalert.ini.bak` | CaSa converts the prices of a plan after a stock split |
| `<file>.bak` of another file | An update brought a new format for this file and CaSa converted it |

The next change overwrites the copy. To go back to it, keep the current file under another name, give the copy
the name of the file and send `/restart`.

**A crash leaves no half-written file.** CaSa writes a complete new file first and then replaces the old one.

**Files CaSa builds again.** `strategy.txt` and `ai_prompt.txt` are created again when they are missing. A
deleted file in `hourly_bars` is loaded again at the next chart. Without `plan_meta.json` only the Guide's
comparison with the saved plan is missing. If `sent_alarms.json` is missing or damaged, an alarm of the day can
come once more, and the loss limit is checked for today only, not for the days before. Without the folder `outbox` an alarm that still waited for Telegram when CaSa stopped is not sent; a
damaged file in it is named once in Telegram and kept with the ending `.unreadable`. A deleted
`version_history.csv` begins again with the version that runs.

**Private data.** `config.ini`, `assets.ini`, `events.ini`, `planalert.ini`, `transactions.csv`, `strategy.txt`, `guide_journal.csv`, `plan_meta.json`, the log files,
`daily_results.pkl`, `sent_alarms.json` and the folder `outbox` contain personal data. The folder `data` is excluded from Git via
`.gitignore`. A copy of the folder holds your keys: keep it as safe as the original
([Security and your data](security.md)).

## Troubleshooting

Two tools show what is wrong. `/status` checks your files, the services and the running analyses right now, and says for each issue what to do. Below it, **📄 Show log file** sends `logfile.txt`; lines with `CRITICAL` or `ERROR` name the reason.

**CaSa does not start after you changed a file**<br>
A value cannot be used. The log has a `CRITICAL` line "Program error: …" with the reason, e.g. `config.ini [schedule] daily_analysis: '25:00' is not a time like 09:30` or `total_loss_limit must be negative, e.g. -5`<br>
What to do: Correct the line and start CaSa again ([What CaSa checks at the start](#what-casa-checks-at-the-start))

**"Positions without prices"**<br>
You hold an asset according to `transactions.csv` that is missing in `assets.ini`. It is not in the daily P&L and gets no Loss limit<br>
What to do: Add the symbol again with `/new_asset` or in `assets.ini`, or use the same symbol in both files

**"Plan not checked: …" or "Date not checked: …"**<br>
This one plan or date cannot be used: its asset was deleted from `assets.ini`, or a value in it is missing or wrong. All others are checked as usual. The message comes once, not every hour; `/plan_alert`, `/event_alert` and `/status` show it too<br>
What to do: Add the asset again with `/new_asset`, correct the entry in the file, or delete it with `/plan_alert` or `/event_alert`

**"CaSa cannot start"**<br>
A file CaSa needs for the start is damaged or missing, e.g. a line in `assets.ini` without `=`. No prices are checked. The message comes once per error. When `config.ini` itself is missing or cannot be read, CaSa cannot write to Telegram: then the reason is only in `logfile.txt`<br>
What to do: Correct the file and line named in the message. On the Raspberry Pi CaSa then starts by itself, on Windows start it again

**"… not saved as UTF-8"**<br>
An editor saved the file in an older format, so letters such as ä or é cannot be read<br>
What to do: In Notepad choose "Save as" and the encoding "UTF-8"

**"⚠ Not used: … in the CaSa folder"**<br>
A file of yours is next to `main.py` and in `data`. CaSa uses the one in `data`<br>
What to do: Delete the old one or move your changes to `data`

**"events.ini faulty: …" in the start message, or "events.ini could not be read"**<br>
The whole file cannot be read, e.g. the heading `[events]` was deleted. No date is checked until it is corrected<br>
What to do: Correct the line named in the message

**"planalert.ini could not be read"**<br>
The whole file cannot be read, e.g. the heading of a plan such as `[TSM]` was deleted. No plan is checked until it is corrected<br>
What to do: Correct the line named in the message

**"transactions.csv could not be read"**<br>
A line is wrong, or more is sold than was bought. Your plans and stops are still checked, with your last known positions. Profit and loss is missing or wrong, and CaSa cannot start again until the file is corrected<br>
What to do: Correct the line named in the message before you use `/restart` or `/update`

**"assets.ini could not be read: …"**<br>
A line in `assets.ini` is wrong<br>
What to do: Correct the line named in the message

**`/status`: "… issues found"**<br>
The message names the file and the place; for `transactions.csv` with the line number<br>
What to do: What stands after →

**`/status`: "Binance pair unknown: …"**<br>
A pair in `assets.ini` does not exist on Binance. The chart works without it<br>
What to do: Correct or remove the pair

**"⚠ More cryptos than recommended" or `/status`: "Too many assets"**<br>
More assets are `on` than the free data services allow; analyses may fail<br>
What to do: Switch some off with `/smart_alert`, or enter a CoinGecko key

**"Error: … Not changed." or "Not saved." after a command**<br>
The command was not carried out; the message names the reason<br>
What to do: Correct what the reason names; nothing was changed

**"⚠ Scheduled job failed: …"**<br>
One job failed. CaSa goes on with the next; the message comes once a day per job<br>
What to do: The details are in `logfile.txt`

**A setting in `[alerts]` seems to have no effect**<br>
The log has "config.ini [alerts] could not be read, previous settings stay"<br>
What to do: Correct the line; it applies at the next analysis

**A `CRITICAL` line about two instances with the same bot**<br>
CaSa runs twice with the same bot, e.g. on a PC and a Raspberry Pi<br>
What to do: Send `/pause` to one of them first, or stop it

Still unclear? The [FAQ](faq.md) has short answers, and [Telegram commands](commands.md) describes `/status` in
full.

**Next:** [Telegram commands](commands.md)
