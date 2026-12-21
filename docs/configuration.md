# Configuration

[← back to the README](../readme.md)

Your files are in the folder `data` of your CaSa folder (on the Raspberry Pi `~/Python/data`, on the network
drive `\\casa-pi\Python\data`), apart from the program files: an update never touches them, and for a backup
you copy this one folder. A file you put next to `main.py` is moved to `data` at the start, unless `data`
already has one (then the start message and `/status` name the copy next to `main.py` as "Not used").

All files are plain text and can be edited with any editor. After changes, send `/restart`.

**In short:** most of these files you never edit by hand. The setup wizard writes `config.ini`, and the Telegram
commands write the rest (`/record` your buys, `/plan_alert` your plans, `/event_alert` your dates, `/strategy` your
target weights). You need this page to list your assets in `assets.ini` and to look up a setting.

## Example: the least you need

To watch Apple and Bitcoin, `assets.ini` needs these lines (the stock by its Yahoo symbol, the coin by its CoinGecko
id; `on` = watch it; the index after the stock is optional):

```ini
[crypto]
bitcoin = Bitcoin; on

[stocks]
AAPL = Apple; on; S&P 500
```

Save the file and send `/restart`. CaSa analyses both at the next analysis time and sends an alarm or info when a
signal happens; `/analyse` shows either one at once. Everything else on this page is optional. The calculations and
special cases are in the parts you can unfold.

## config.ini

```ini
[telegram]
token = YOUR_TELEGRAM_BOT_TOKEN
chat_id = YOUR_CHAT_ID

[alertsconfig]
seven_day_price_change = 10     # threshold for Positive-5 / Negative-5 (%), 10 recommended by the backtest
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
#   (display only, not a signal; the newest stretch stays "Unknown" until it is 25 days old)
# betaupdates: yes = the update check also offers beta versions (e.g. 0.1.38b1): new functions earlier,
#   they may still change or have errors; no = only stable versions
patterntraining = no
phases = no
betaupdates = no
```

**Features in test (`[beta]`):** both are off until you switch them on (CaSa adds the section with `no`).

**Beta versions (`betaupdates = yes`):** CaSa has stable versions (`0.1.38`) and, before them, beta versions (`0.1.38b1`, `0.1.38b2` ...) with new functions to try out. Without this line, with `no` or with a value CaSa cannot read you only get stable versions. With `yes` the update check (daily and `/update`) offers the newest version of all - a beta, and later the stable version that follows it. CaSa never goes back to an older version and never offers the running one again; if you switch back to `no` while a beta runs, it stays until a newer stable version comes. While a beta version runs, the start message and `/status` show `(beta)` behind the version and the update channel; with a stable version they show neither (`/update` names the channel). Add the line yourself to an existing `config.ini` (CaSa does not change the file for it), then `/restart`. Back to a stable version at once: on the Pi `casa-update v0.1.37` (the version you want), on Windows `install_casa.bat`, which always takes the newest stable version. Your files stay. Files a newer version changed are not overwritten by an older one: CaSa up to 0.1.37 refuses a `guide_journal.csv` with the newer columns (the Guide journal pauses there and continues after the next update; `guide_journal.csv.bak` is the file from before), and it ignores `plan_meta.json`.

**Phases (`phases = yes`):** a flat band above every daily chart (alarms, infos, `/analyse`, plan and date alerts, the 1-year chart) marks the stretches of the shown days as **↗ Rising** (light green), **→ Sideways** (light blue) or **↘ Falling** (light red), side by side and each as wide as its days, with the change of a rise or fall of 22 days or more, and the newest stretch as **? Unknown** while it is younger than 25 days (it can still turn). A text that is wider than its stretch is shortened: without the change, then the arrow alone.

<details>
<summary>How a phase is found</summary>

A rise starts when the price climbs 6 times its usual daily range (the median of 250 days) from a low and ends after a fall of that size or 20 days without a new high; a pause of less than 15 days inside a trend and a trend of less than 25 days count as sideways. Hourly charts have no band. It describes what happened and forecasts nothing. How it was chosen: four rounds of tests with an eye check of real charts ([backtesting.md](dev/backtesting.md), "Phase strip").

</details>


**Helping to train patterns (`patterntraining = yes`):** puts buttons below the daily charts - three verdicts below a chart pattern, **There is a pattern** and **No pattern** below a chart without one (crypto too, where CaSa does not look for patterns); only who wants to take part switches it on (CaSa adds the section with `no`). The charts and their text are the same either way. What a tap saves: [pattern_labels](#pattern_labels-folder-created-automatically).

**Times (`[schedule]`):** `daily_analysis` takes one or more times, separated by commas; the defaults run after the close in Asia (09:30), Europe (17:45) and the USA (22:30). `trading_result` takes a weekday in English and a time (e.g. `Saturday 18:00`); CaSa adds the line at the start if it is missing.

<details>
<summary>More on the schedule</summary>

`quality_list`: at this time CaSa loads the yearly figures of its comparison list (330 large companies, `quality_list.txt`) that are older than 7 days – each company about once a week, about 20 minutes with a short pause between the companies so that Yahoo does not slow CaSa down; after 5 failures in a row the rest follows the next night. CaSa adds the line at the start if it is missing. On a PC that is switched off at night, set a time when it is on. CaSa adds the section at the start if it is missing; a wrong time (e.g. `25:00`) stops the start with a clear message. Changes apply after `/restart`.

</details>


**Section names:** `[alertsconfig]` holds the thresholds (a missing `total_loss_limit` is added with -5).

**Fewer messages:** the third value per signal in `[alerts]` decides who gets it: `all` = every asset of the analysis, `portfolio_only` = only assets you hold (watched assets: "Watched asset – not in your portfolio"). Set the infos you do not want for watched assets to `portfolio_only`, also in Telegram on the signal's page in `/smart_alert_config` (All assets / Only mine).

**Alarms and infos:** the `[alerts]` section is required. Each line is `name = <stocks>; <crypto>; <for>`. The third value says who gets the signal: `all` = every asset of the analysis, `portfolio_only` = only assets you hold. Default: buy-relevant signals `all`, sell-relevant ones `portfolio_only` (`cross_ema_sell` and `loss_limit` need your position and only come for assets you hold anyway). The first two values: each one of `alarm` (trigger line ending in "– worth a look" or "– review your position", can be marked important, counted in the alarm journal), `info` (trigger line without buy/sell, never important, not in the journal) or `off` (no message); the backtest: [Understanding alerts and charts](alerts.md). If the section or a line is missing, CaSa adds it at the start with the defaults. `/smart_alert_config` in Telegram explains each signal in one line and has one button per signal; a tap opens it with all choices at once (📈 / 🪙 alarm, info, off; 👁 all assets or 💼 only yours), a choice rewrites only that line. The change applies from the next analysis on, without `/restart`.

| Name | Meaning |
|---|---|
| `positive5` | 5-day trend line +10 % (uptrend) |
| `score8` | score above 8 for the first time (uptrend) |
| `oversold` | score -8 or lower: strong sell-off |
| `cross_ema_sell` | trend turns down (only own positions) |
| `loss_limit` | total P&L of an own position falls below total_loss_limit in [alertsconfig] |
| `cross_ema_buy` | trend turns up |
| `negative5` | 5-day trend line -10 % |
| `high100` | new highest price of 100 days |
| `low100` | new lowest price of 100 days |
| `pattern_up` | chart pattern breaks up (double/triple bottom, inverse head and shoulders); daily stock charts only, the crypto column has no effect |
| `pattern_down` | chart pattern breaks down (double/triple top, head and shoulders); daily stock charts only, the crypto column has no effect |

**CoinGecko key (optional):** if `api_key` is set, CaSa uses it; otherwise the free public access. With a key, the limit (30 requests per minute, 10,000 per month) applies per key instead of per internet connection – useful for more cryptos or several CaSa instances on one network. `/status` checks the key with a free request (the price requests ignore a wrong key).

**Claude API key (optional):** with an `api_key` in `[anthropic]`, `/ai_api_guide` works and the function `func.claude(prompt)` sends a prompt to Claude and returns the answer as text (`web_search=True`: Claude may search the web, at most 5 searches by default; the Guide allows 20); without a key the Claude API is not used (`func.claude_available()` is False). It needs the Python package `anthropic` (`python -m pip install anthropic`, also on the Raspberry Pi). Each request costs money (billed by Anthropic per token); the answers of `/ai_api_guide` end with a line showing tokens in/out, web searches, duration and model, e.g. `12,345 tokens in · 678 out · 3 web searches · 41 s · claude-sonnet-5-5`. The log shows the same with the cost at list price in USD, never the key. `model` chooses the Claude model: in a blind comparison of 16 cases (10/12/2026, [docs/dev/model-comparison.md](dev/model-comparison.md)) Opus gave the better Guide answers, but with web search a Guide answer costs about 1.4 USD with Opus and about 0.3 USD with `claude-sonnet-5-5`. Without a `model` line CaSa uses `claude-opus-5-5`; the installers write `claude-sonnet-5-5`. The list prices for the log are in `func.CLAUDE_PRICES`. Refusal fallbacks are on: if the model refuses a request, the API retries it once with a fallback model. CaSa adds the empty section at the start if it is missing.

## assets.ini

All assets known to the program. Crypto symbols are CoinGecko IDs, stock symbols are Yahoo Finance symbols. Names should have at most about 15 characters; longer names are shortened with "…" in the daily screening.

```ini
# Format: symbol = Name; on|off; comparison index
#   on   = in the alarm analysis, also when you don't hold it
#   off  = only /analyse and the AI prompt; assets you hold (transactions.csv) are analysed anyway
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

The section decides the type: `[crypto]`, `[stocks]`, `[etf]` or `[commodities]`. Target weights and your own strategy for the AI are in [strategy.txt](#strategytxt).

**ETFs** go into their own section `[etf]` (Yahoo symbols like stocks). Inside CaSa they are handled like stocks (prices, trading hours, euro conversion); CaSa recognises an ETF itself and shows "ETF" below its name, compares it with the MSCI World and asks the AI about index, rates and fund instead of company figures. In `transactions.csv` an ETF can be written as `stock` or `etf`.

**Commodities** (gold, silver, oil ...) go into `[commodities]` as exchange-traded commodities with a Yahoo symbol, e.g. `4GLD.DE` (Xetra-Gold, in euro, backed by physical gold). Inside CaSa they are handled like stocks (prices, trading hours, euro conversion); CaSa shows "Commodity" below the name, shows no company figures (no quality line, no quarterly results), compares them with the MSCI World, puts them into a group "Commodities" in the split below the daily P&L (not in the currencies) and asks the AI about rates, the dollar, supply and demand instead of a company. In `transactions.csv` a commodity is written as `stock` (the guided `/record` does it by itself).

**Binance pair** (last field, crypto): the market on Binance whose hourly and daily candles the chart uses for its volume profile, how much was traded at each price (CoinGecko's free data has one price a day), e.g. `BTCEUR`, or `NEARUSDT` when there is no euro pair. Nothing else uses it: prices, alarms and analysis stay on CoinGecko.

<details>
<summary>How CaSa finds the pair</summary>

CaSa fills it in by itself when the line has none (at the start and when assets.ini changes; the file before is kept as `assets.ini.bak`): the coin's ticker from CoinGecko in euro, else in USDT. A coin that Binance does not list stays empty; its chart spreads each day's volume from the previous to the current price. You can change the pair; a wrong one shows a warning in the log and the chart works as without it. `/status` checks every pair: ⚠ "Binance pair unknown: …" names the wrong ones.

</details>


**Comparison index** (last field, stocks, ETFs and commodities, optional): the market a stock is compared with in the line "Market" and in the AI prompt. Names CaSa knows: S&P 500, Nasdaq-100, DAX, MDAX, SDAX, TecDAX, EURO STOXX 50, MSCI World, FTSE 100, FTSE MIB, CAC 40, AEX, SMI, IBEX 35, OMX Stockholm 30, OBX, Nikkei 225, TAIEX, Hang Seng, S&P/TSX; anything else is used as a Yahoo symbol (e.g. `^NDX`). Empty: CaSa chooses – the index of the home country, for German companies DAX, MDAX or SDAX by membership, for ETFs the MSCI World. A change applies at the next analysis.

`on`/`off` can also be switched in Telegram with `/smart_alert`.

**Assets you hold are always analysed:** everything you hold according to `transactions.csv` (bought minus sold above zero) is part of the analysis even with `off` – so it is in the daily P&L, gets the loss limit alarm and Cross-EMA Sell (the fast average of the price falls below the slow one). The symbol in `transactions.csv` must be the same as in `assets.ini` (e.g. `TSM`, not `TSFA.F`). If a held asset is missing in `assets.ini`, CaSa sends one Telegram message "Positions without prices" with the symbols.

**How many assets with `on`?** The free APIs limit the requests:
- **Crypto (CoinGecko): at most about 8, with own key about 12.** Each coin needs about 26 requests a day (hourly analysis); more coins cause "too many requests" errors.
- **Stocks (Yahoo): 30–40 are fine.** About 3 requests per stock and day – the real limit is the number of alarms.
- Prefer the **home exchange** of each company, where most of it is traded: e.g. `NVDA` for Nvidia, `ASML.AS` for ASML, `RHM.DE` for Rheinmetall. Small German listings of foreign companies (e.g. `.F`, `.MU`) often have days without trading and wrong single prices. CaSa converts USD, GBP, CAD, HKD, JPY, NOK, SEK and other currencies to EUR with the exchange rate at the end of each day. The daily analysis at 22:30 has the US closing prices of the same day.

## strategy.txt

Your buying strategy (private file, never uploaded). CaSa creates it with a short explanation when it is missing.

```ini
[targets]
# share of my stocks and ETFs in %, at most 100 together
VWCE.DE    = 60
MSFT       = 5

[strategy]
A world ETF is the base, single stocks are additions.
I buy quality companies after a clear fall, when the price has turned up again.
Holding period: at least one year. No leverage.
Loss budget per new position in EUR: 100
```

**[strategy]**: your own rules in plain words. CaSa adds the text to every AI prompt (`/ai_prompt`, Guide) under "My strategy"; the AI uses it for the decision and says when a buy would break it. With a loss budget, the Guide works out the size of a first buy (loss budget / (entry − stop)); without one it gives no euro amount. Lines starting with `#` are comments and are not sent. Empty = "none given".

**[targets]** – the target weight in % (stocks and ETFs only): for a buying strategy such as "World ETF 60 %, Microsoft 5 %, …". Targets and alarms are independent: a target does not switch the alarms on or off. Each alarm and info of it ends with the line `Share / Target: 3.0 % / 5 % (about 420 € below the target)`, or without the amount when the target is reached (the amount is what you would have to buy so that it has exactly its target weight).

<details>
<summary>Details: above the target and special cases</summary>

Above the target it names the excess and how many of your shares that is, e.g. `Share / Target: 9.0 % / 5 % (about 840 € above the target: 4 of 9 shares)` – what you would have to sell to be exactly at the target if the money leaves your stocks and ETFs; less than one share is not shown. The share counts only what is recorded in `transactions.csv`: positions missing there make it too high. The AI prompt and the Guide get the same in the line "Position"; the Guide (`/ai_api_guide`) then ends its 5-year view with a clear sentence: buy the missing amount now, a first part now (amount in EUR) and the rest later, or nothing yet, and why; above the target the same for the excess (sell all, a part with the number of shares and the reason for it, or keep it for now). The daily P&L has a column "Share / Target" with the share of each stock and ETF in your stocks, with a target also the target (e.g. `3.0 % / 5 %`, orange while below it); assets with a target appear there also before the first buy (value 0). The share is counted against the value of all stocks and ETFs you hold, crypto not counted, so stocks without a target count in the base too. The weights should add up to at most 100. In each analysis CaSa first analyses all assets and then sends the alarms, so the share comes from the values of the same run, also right after a start; only if a stock you hold could not be analysed, the share shows `–`. Not a buy or sell signal: whether it is a good moment is up to you.

</details>


The target weights are easiest to set with `/strategy` in Telegram (all stocks and ETFs as buttons, it shows how much of the 100 % is still free and rejects more); a single one also with the older `/smart_alert <symbol or name> target <%>`, e.g. `/smart_alert visa target 3`; `target 0` removes it. Both write `strategy.txt` and keep its comments and your strategy text. Only for stocks and ETFs, a number above 0 and below 100.
- The start message shows how many are in use, e.g. `6/12 crypto, 12/30 stocks`, and warns when there are more than recommended.

## events.ini (optional)

```ini
# Format: name = symbol; DD/MM/YYYY; description
[events]
nvda_20261117  = NVD.DE; 17/11/2026; Q3 earnings after US market close
```

Entries can also be added with `/event_alert` (typed, with **➕ Add event**, as a dates block copied from a Guide answer or with **📅 Save dates** below it) and deleted with **🗑 Delete event** in the `/event_alert` list. The reminder comes at 08:00 one day before. Past dates are ignored.

## planalert.ini (optional)

Simple trading plans, one per asset – for example from "🤖 Guide (API)" (✅ Save as plan). CaSa watches three prices; everything else (tranche size, "higher low", news) stays in your note, which comes at the end of every message.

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

| Setting | Meaning |
|---|---|
| `buy-zone` | Buy at or below this price |
| `sell-zone` | Take partial profits at or above this price (below your average cost it is a partial sale at a loss) |
| `stop-plan` | A daily close below this price ends the plan (may be the same as `buy-zone`) |
| `note` | Your own conditions in words – CaSa does not check them |
| `start`, `status` | Set by CaSa: daily closes from `start` on count for the stop-plan; `status` = waiting, buy_zone, target or ended |

**Stock splits:** after a split the prices are per new share. CaSa converts the three prices of your plan (10:1: a tenth), sends one message with the old and the new prices and keeps the plan before it as `planalert.ini.bak`. If you already typed new prices yourself, CaSa changes nothing.
| `thesis-5y` | 5-year view (optional, also alone without prices): why you want to own it for five years and how to build up – an investment, not trading |
| `breaks-if` | Stocks: conditions CaSa checks once a day in the yearly accounts (quality figures) – `safety risk` (Altman Z'' below 1.1), `growth below 0` (revenue fell last year), `profit lower third` (gross profit per assets in the lower third of the large companies of its sector in CaSa's comparison list and lower than the year before); comma-separated or empty |
| `review` | Date of the next review: CaSa reminds you, then again in 3 months (after the quarterly results) |
| `long-status` | Set by CaSa: "broken …" with the reason when a `breaks-if` condition holds, "ok again …" when it no longer holds |

**Two horizons:** the three prices are the 3-month plan (when to buy, when to take profits, when the setup has failed); `thesis-5y` is the 5-year view (why you own it at all). The 5-year view has no price stop: it ends when its reason breaks, not when the price falls. When the 3-month plan has ended (stop-plan), the 5-year view stays and is still checked. A new 3-month plan from `/plan_alert` keeps the 5-year view; the Guide replaces both. Messages of the 5-year view: "📅 Review your 5-year plan" on the review date and "⚠ 5-year plan: the reason may no longer hold" once per change.

`buy-zone` or `sell-zone` is required (not for a 5-year view alone, which you can only enter yourself: the Guide suggests no plan without prices, because CaSa could not send a price alert for it); best fill in all three. Whether you hold the asset according to `transactions.csv` decides the message:

| Event | Checked | Not held | Held |
|---|---|---|---|
| Price at or below the buy-zone | every hour | no message: CaSa notes it, the price may still fall | no message |
| After the buy-zone: daily close above it again and the 12-day average rising (like the turning point of the 100-day low) | once a day | Plan: Turn up – `Trigger: Daily close 103.50 € on 20/11/2026 > buy-zone 102.00 €, 12-day average rising` | Plan: Turn up (add-on) |
| Price at or above the sell-zone (the current price; while the trading day runs the trigger says `Intraday: price …`) | every hour | – | Plan: Sell zone reached, with "Take partial profits as planned"; below your average cost Plan: Partial sale, with the note that this sale is a loss |
| Daily close below the stop-plan | with the daily closes | Plan: Ended before buying (no purchase) | Plan: Exit – "Your planned exit level has been breached: review your position and decide whether to follow your planned exit." |

Each message comes once and again only after the price has left the zone, at most once per day and plan (a price moving around the mark does not send a message every hour). Like an alarm it is one message with chart, score and figures; at the top what happened and "Your plan: …", your note at the end. Buttons: buy zone **🟢 Record buy**, target **🔴 Record sell** (the asset is already chosen, the input starts at the amount), plan ended **🗑 Delete plan** (when you hold the asset also Record sell and Sell all).

<details>
<summary>More cases</summary>

Date reminders from `events.ini` and the quarterly results come the same way with "Trigger: Event tomorrow, <date>" or "Trigger: Quarterly results tomorrow". At the stop-plan the plan ends; it stays in the file and in `/plan_alert` until you delete it. Buy-zone and sell-zone of stocks are checked Monday to Friday from 08:00 until midnight. The stop-plan and the turn up use only finished daily closes: a stock price from an earlier day's analysis can be a price during that day (a US stock at 17:45), so after midnight CaSa loads the closes again before it checks them. Crypto: the close at 00:00 UTC of each day (CoinGecko's value at midnight); while CoinGecko does not have it yet, CaSa loads again every hour. Each new close is checked once; if no prices come, an hour later again. The file is created with explanations by the first `/plan_alert`.

</details>


**As a block in Telegram:** the answer to the 🤖 Guide (File) gives a plan as this block; copy it as a whole and send it to the bot (the symbol or the name after `/plan_alert`, empty values stay empty):

```
/plan_alert MSFT
buy-zone = 380.00
sell-zone = 450.00
stop-plan = 365.00
note = Small first part after a turn up above the buy-zone.
thesis-5y = Leading software company; build up slowly after falls.
breaks-if = growth below 0, profit lower third
```

If the asset already has an active plan, CaSa first shows what would change (`stop-plan: 365.00 € → 372.00 €`) and asks: **✅ Replace plan** or **Keep the old plan**. The same plan again saves nothing, so its start and status stay. A plan that has ended is replaced without a question: that is a new plan, starting today. With an empty `thesis-5y` the 5-year view of the old plan stays.

**plan_meta.json (created automatically):** next to each plan CaSa keeps the price and time when the plan was saved, the last message it sent for the plan (title, day, trigger) and the prices of the plan it replaced. The Guide uses them to say what changed since the plan was made. You never need to edit this file; without it only this comparison is missing. A block with an error (e.g. stop-plan above the sell-zone) is not saved, the answer names the reason.

## transactions.csv

Written by `/record` (buy, sell, sell all); the columns are the same as on a broker statement:

```
type;symbol;name;action;qty;price;net amount;date;wallet
crypto;bitcoin;Bitcoin;buy;0.01;;500.0;01/01/2024;
stock;TTWO;Take-Two;buy;15;200.00;3012.40;18/11/2026;ING
stock;TTWO;Take-Two;sell;11;188.10;2059.03;09/11/2026;ING
```

- `qty`: quantity (shares or coins), as on your statement. After a stock split you change nothing: CaSa counts a buy or sale before the split in today's shares (Yahoo's prices and dividends are per today's share; the splits come from Yahoo), e.g. 10 shares bought before Nvidia's 10:1 split count as 100. A sale after the split is entered in new shares, as the broker shows it.
- `price` (optional): price per unit in EUR from your statement (ING: "Kurs"). Empty = not known.
- `net amount`: what you paid for a buy **including the fee** or received for a sale **after the fee**, in EUR (ING: "Gegenwert" or "Endbetrag"). Also for stocks quoted in USD or another currency: CaSa compares it with the price converted to EUR, so profit and loss already contain the fees.
- The fee follows from both: buy = net amount − quantity × price (3012.40 − 15 × 200.00 = 12.40), sale = quantity × price − net amount. It is shown and summed in `/transactions`. A buy below or a sale above quantity × price is rejected (more than one cent apart).
- `wallet` (optional): broker or wallet, e.g. `ING` or `Bitvavo`, only for your overview.
- Dates as `DD/MM/YYYY` or `DD.MM.YYYY`; completely empty lines (e.g. `;;;;;;;;` from a spreadsheet) are ignored.

## ai_prompt.txt (created automatically)

Template with the data and rules for the AI, used by the `/ai_prompt` file and by `/ai_api_guide`. Both send the same text: the Guide's task and answer format replace the part "D. Output" of the template (changes there have no effect), an own template without this part is sent in full with the Guide's task at the end. CaSa creates the file at the start if it is missing; it can be edited freely:

```
Assess {name} ({symbol}, {type}) for a three-month horizon ...

A. My program's data (daily values, {date})
...
```

Placeholders in curly brackets such as `{name}`, `{price}`, `{support}`, `{bottom}` or `{market}` are filled in by the program, also `{signals}` (alarms and infos the analysis would send today for this asset) and `{evidence}` (the backtest findings for stocks or crypto, e.g. that stocks recovered slightly after strong sell-offs while crypto tended to keep falling).

<details>
<summary>The other placeholders</summary>

`{current_plan}` is your plan for this asset from `planalert.ini` (or "none"), with the price and time when the plan was saved, the distances to sell-zone and stop-plan then and today, the Guide's rating when the plan was saved, the plan's last alert, the plan it replaced, the last rating of the Guide (API) from the Guide journal and - when the Guide was opened from the button of a plan alert - that alert and the alerts after it, `{plan_check}` the price condition CaSa watches (No plan, Not yet met, Met, Invalidated, Unable to verify), with a stop-plan the potential, the downside to the stop and their ratio, and what CaSa noticed about the plan (price already in a zone, sell-zone below your average cost or well below the resistance), `{largest_move}` the largest one-day change of the last 10 days with its date, `{personal_risk}` your position in euro (loss to stop-plan, a fall like the largest of five years), `{investment_risk}` CaSa's risk class 1–7 with the comparison with the world stock market, `{stress}` the market stress (stocks) or the Crypto Fear & Greed index (Bitcoin), `{horizon}` and `{lookback}` the time spans (stocks: 60 and 100 trading days, crypto: 90 and 100 days); your own template without it still gets the plan and the rule for changes (old value → new value, concrete trigger) at the end. The leading market is chosen by the company's home country (Nvidia on Xetra: S&P 500), not by the exchange. An unchanged default template is replaced by the current one after an update; your own changes are never overwritten.

</details>


## alarm_journal.csv (created automatically)

Every sent alarm is recorded with date, asset, alarm, price and score, the same alarm of the same asset, period and day once. After 20 and after 60 trading days (crypto: days) CaSa fills in the price, the change in % and the change compared with the market over the same days (`excess_20`, `excess_60`; stocks: their leading index as in the analysis, crypto: Bitcoin, both in euro; Bitcoin itself has no market to compare with, `index` = `-`). Against a market that includes dividends (DAX, MDAX, SDAX, TecDAX, OBX, a fund) the comparison counts the dividends of the stock in between too; the change in % (`return_20`, `return_60`) is the price alone. This shows over time whether the alarms also work on new data and not only in the backtest. On the 1st of each month the report comes with the evening summary:

```text
Alarm            n  weeks    20d    60d  test
Oversold        17    2/3   +1.4   +2.0  +1.2
```

`n` = alarms, `weeks` = weeks with a 60-day result / weeks with alarms (alarms of one calendar week count once, as their mean: they often come from the same market move), `20d` / `60d` = average change compared with the market after 0.2 % costs in percentage points (+ = better than the market; sell alarms: + = fell more than the market), `test` = the same after 60 days in the backtest (compared with a normal day of the asset). Conclusions only from about 30 weeks with a result per alarm. The file is private and not part of the repository.

## guide_journal.csv (created automatically)

Every answer of the 🤖 Guide (API) is recorded with its opportunity rating (Attractive, Balanced, Unattractive or Insufficient data), whether it was a first answer or a follow-up, the price condition and the potential/risk ratio at that time, whether you held the asset, the last close CaSa has for it (date and price) and the Claude model that answered. A second answer for the same asset and the same close replaces the first, so asking twice on one day counts once. 4 and 13 weeks later (the first close on or after that day) CaSa fills in the price, the change in %, the lowest and highest close on the way there in % (`low_4w`, `high_4w`, `low_13w`, `high_13w`), for stocks also the lowest low and highest high inside the trading days (`daylow_…`, `dayhigh_…`; empty for crypto, where CaSa has one price per day) and the change compared with the market over the same days (`excess_4w`, `excess_13w`; as in the alarm journal: stocks their leading index, crypto Bitcoin, both in euro, dividends counted against a market with dividends). On the 1st of each month the report follows the alarm journal:

```text
Rating       n  weeks     4w    13w    low
Attractive   3    1/2   +2.1   +4.0   -6.5
Balanced    11    4/7   -0.8   -1.5   -9.0
```

`n` = Guide answers, `weeks` = weeks with a 13-week result / weeks with answers (answers of one calendar week count once, as their mean), `4w` / `13w` = average change compared with the market in percentage points, `low` = the average lowest close on the way to the 13-week result in % of the price of the answer (the loss you would have had to sit through). With an active plan the row keeps its stop-plan (`stop`); `stop_hit` is the day of the first daily close below it within 13 weeks or `no` - only a daily close ends a plan, a low inside a day does not - and the report says how many rated answers saw one (a good 13-week result can hide a plan that ended on the way). A useful rating shows Attractive above Balanced above Unattractive. Several answers for one asset with the same rating follow the same price: the report says how many such repeats it holds. Conclusions only from about 30 weeks with a result per rating. The column `method` tells the rows apart: `2` is the rating; rows with `1` hold a decision word (Buy, Wait, Hold ...) and the report lists them in a table of their own. Assets outside the alarm analysis (off in `assets.ini`) are recorded too: CaSa loads their prices for the answer and for the results. An answer is not recorded when it has no line `Opportunity: ...` or no prices can be loaded. The file is private and not part of the repository.

## pattern_labels (folder, created automatically)

With `patterntraining = yes` in `[beta]` there are three buttons below every chart that shows a chart pattern (alarms, infos, `/analyse`, plan and date alerts): **Pattern: clear**, **borderline** and **wrong**. They ask about the pink pattern as it is drawn: is it a clear pattern of that name?

<details>
<summary>What is stored and how to change an answer</summary>

When the chart is sent, CaSa keeps the closing prices the pattern was found in, its points and a copy of the image in `pattern_labels/pending`. A tap moves them with your verdict to `pattern_labels/clear`, `pattern_labels/borderline` or `pattern_labels/wrong` and adds one line to `pattern_labels/labels.csv`; the buttons then become one button with your answer, **Revise: clear**. Changed your mind? A tap on it takes the answer back (out of its folder and `labels.csv`) and shows the choices again. Below a daily chart without a pattern there are two buttons instead, **There is a pattern** and **No pattern** - also below crypto daily charts, in which CaSa does not look for patterns itself (its rules were not good enough there), so your answers are the only pattern data for crypto. Hourly charts get no buttons. **There is a pattern**: a tap shows the six patterns CaSa knows (Double Top, Double Bottom, Triple Top, Triple Bottom, Head and Shoulders, Inverse Head and Shoulders) and **Cancel**; the one you choose keeps the chart in `pattern_labels/missed` (verdict `missed`, no status, no points: CaSa did not see it). **No pattern** keeps it in `pattern_labels/no_pattern` (verdict `no_pattern`): a chart without a pattern, confirmed by you. The same chart below several messages of one analysis counts once. Charts you do not answer within 30 days are deleted from `pending`.

</details>


```text
judged;id;type;symbol;name;pattern;status;chart_date;verdict;file
2026-12-14 18:02;0e457642d758;stock;NESN.SW;Nestle;Double Bottom;forming;2026-12-14;clear;clear/2026-12-14_NESN.SW_Double-Bottom_0e457642d758
2026-12-15 18:05;5b1f09c2a7e3;stock;NESN.SW;Nestle;Triple Top;;2026-12-15;missed;missed/2026-12-15_NESN.SW_Triple-Top_5b1f09c2a7e3
2026-12-16 18:01;9c40d2e61f8a;stock;NESN.SW;Nestle;;;2026-12-16;no_pattern;no_pattern/2026-12-16_NESN.SW_no-pattern_9c40d2e61f8a
```

Each answered chart is a JSON file (all closing prices with their dates, CaSa's pattern points and neckline with date and price, the pattern's state, the asset type (`stock` or `crypto`, also a column of `labels.csv`), whether CaSa looked for a pattern, who found it and your answer) and the chart image with the same name. They are real judged charts to train and test a pattern model later; CaSa itself does not use them yet.

## hourly_bars (folder, created automatically)

The hourly bars of the chart's volume profile, one file per asset (`stock_SAP.DE.csv`, `crypto_bitcoin.csv`):
stocks from Yahoo (a year), crypto from Binance (the pair in `assets.ini`, 260 days). CaSa adds new bars when the
file is older than an hour and drops bars older than about two years. Nothing to edit; a deleted file is loaded
again at the next chart.

## logfile.txt

Written by the program for error analysis and monitoring – one line per event:

```text
2026-11-15 16:39:00  INFO      CaSa 0.1.19 started on raspberrypi (Linux 6.12, Python 3.13.5), CoinGecko key yes
2026-11-15 16:39:59  WARNING   CoinGecko ripple: too many requests (attempt 1/5), waiting 60 s
2026-11-15 16:40:12  INFO      Analysis crypto 100d done: 6/6 ok, 1 alarms, 0 failed, 23 s
2026-11-15 16:41:02  ERROR     Analysis NVD.DE (100d) failed: no data received (symbol unknown to the source, source unavailable or too many requests)
2026-12-13 22:58:10  NETWORK   Telegram: network error (httpx.ReadError: ), try 2 of 4 in 5 s
```

The keys of `config.ini` (Telegram token, CoinGecko and Claude keys) never appear in the log or the console: CaSa writes `<key>` or `<token>` instead, also inside error messages of libraries, so the log can be shared (e.g. **📄 Show log file**). Every line: date, time, level, message.

<details>
<summary>The levels of the log</summary>

The levels (Python's names): `CRITICAL` = CaSa or a part of it does not work until you act (program or bot stopped, two instances with the same bot (for tests on a PC: `/pause` on the other one first), update failed, `planalert.ini` not readable, Claude key or model rejected); `ERROR` = one task failed, the rest runs (one asset, one message, one command); `WARNING` = a problem CaSa gets over by itself (a busy server, a retry); `NETWORK` (CaSa's own level, since 13/12/2026) = a server could not be reached (no internet, a timeout, a gateway or Telegram that does not answer), CaSa tries again by itself – too many requests are a `WARNING`; `INFO` = status (start with version and device, analyses, each Telegram message as "sent" once it arrived); `DEBUG` is not used. Errors that a library (e.g. yfinance) only shows in the console are written as well, with the library's name. Lines written before 12/12/2026 say `WARN` instead of `WARNING` and have no `CRITICAL`. Errors include the full details below the line. Short Telegram connection problems are only one `NETWORK` line (the bot retries on its own). A message that cannot be sent after three more tries (5, 15 and 45 seconds) is kept with its chart and tried again every 2 minutes for up to 24 hours ("not sent, no connection: kept"); newer messages wait behind it, a late message says when it was written, and one older than 24 hours is dropped with an `ERROR` line (kept messages are lost when CaSa stops); two instances with the same bot (e.g. PC and Raspberry Pi) are reported as one clear `CRITICAL` line. Above 1 MB the file is renamed to `logfile.old.txt` and a new log starts.

</details>


Every 6 hours a **health check** is written to the log (not sent to Telegram): uptime, Telegram bot, last run of each analysis, alarms since the start, price alerts, memory, free disk space and log size. If something looks wrong (bot stopped, hourly analysis older than 2 h, analyses failing, less than 1 GB disk space), the line is a `WARNING` with the problems at the end:

```text
2026-11-19 12:00:00  INFO      Health check: up 3 d 5 h, bot ok, crypto 100h 19/11 11:43 6/6 ok, stocks 100d 19/11 09:30 14/14 ok, alarms since start 2, price alerts 1, memory 172 MB, disk free 21.4 GB, log 42 KB
```

Useful searches, e.g. on a Raspberry Pi: `grep -a "CaSa 0" logfile.txt | tail` (starts and versions), `grep -a "Health check" logfile.txt | tail` (state), `grep -a -E "CRITICAL|ERROR" logfile.txt | tail` (errors), `grep -a NETWORK logfile.txt | tail` (network problems).

The button **🗑 Clear log file** below `/status` empties `logfile.txt` and removes `logfile.old.txt` after a question (it cannot be undone; tap **📄 Show log file** first to keep a copy). The new log starts with the line "Log file cleared with the button below /status.", and `/status` counts errors from then on.

`config.ini`, `assets.ini`, `events.ini`, `planalert.ini`, `transactions.csv`, the log files, `daily_results.pkl` (the last daily analysis, so that `/portfolio` works right after a restart) and `sent_alarms.json` (the alarms and today's date reminders already sent, so that a restart sends nothing twice) contain personal data and are excluded from Git via `.gitignore`.
