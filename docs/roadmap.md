# Roadmap

[← Back to the README](../readme.md)

<a name="on-this-page"></a>

[Partly built](#partly-built) · [Planned](#planned) · [Considered](#considered) · [Done](#done) · [Not planned](#not-planned)

Plans can change. There are no promised dates. [Suggest an idea or report a problem](https://github.com/GreenKnobit/CaSa/issues/new/choose).

One rule applies to every new signal: it is tried on past prices first (a backtest), and the result
is published. So far no signal showed a proven advantage over an ordinary day
([Do the alerts predict anything?](backtest.md)).

## Partly built

- [ ] **Pattern detection (beta).** Works today as an algorithm with fixed rules: double and triple top and bottom, head and
  shoulders, in the daily charts of stocks, ETFs and commodities. It is still in test: with `patterntraining = yes` in
  `[beta]` of `config.ini`, buttons below a chart collect your verdict on a pattern
  ([Configuration](configuration.md)). Open: a small trained model that also runs on the Raspberry Pi. It replaces the
  rules only if it beats them in the backtest.
- [ ] **Phases band (beta).** A band above the daily chart with its rising, sideways and falling stretches. Display
  only, not a signal. It is still in test and switched on with `phases = yes` in `[beta]` of `config.ini`
  ([Charts](features.md#charts)).
- [ ] **Tighter file permissions on Linux.** Planned: all files with your keys and records are readable for your user only.
  Today the setup wizard of the CaSa image does this for `config.ini` ([Security](security.md)).
- [ ] **Risk management.** Works today for one purchase: from your loss limit, your loss budget and your largest position CaSa works
  out how large it can be, and counts what you already hold of the asset ([explained](strategy-questions.md#q-budget)). Open: the
  risk of all positions added up, and how much of a budget for the whole portfolio is left.
- [ ] **Dates of the economy** (Fed, CPI, ECB). Planned: an automatic import without manual entry; it needs a
  calendar source. Today such dates can be saved with one tap after a Guide answer (📅 Save dates).

## Planned

**Indicators and charts**

- [ ] **European sector ETFs** for European stocks (the sector comparison uses US sector ETFs today).

**Alerts and events**

- [ ] **Options expiry and market holidays:** the major expiry date (third Friday of March, June, September and
  December) is calculated automatically. Exchange holidays come from a fixed list.
- [ ] **Crypto events:** known dates such as Bitcoin halvings in `events.ini`.

**Data**

- [ ] **Risk and return of the whole portfolio:** one picture of all holdings (risk class against return).
- [ ] **Regulatory news via RSS:** press releases from SEC and BaFin, flagged when an asset from the watchlist is
  mentioned.

**Portfolio**

- [ ] **Read-only exchange API for crypto (ccxt):** loads holdings directly from the major exchanges. Read-only keys
  only, never with trading rights.
- [ ] **Core and tactical part of a position:** both parts of one asset kept apart, each with its own quantity and its own stop.
  Today CaSa has one plan with one stop per asset, and the loss limit is one value for all positions.
- [ ] **Portfolio against a benchmark:** the development of your whole portfolio next to an index. Today CaSa
  compares single stocks with their index, and the trading result covers 13 weeks without a benchmark.

**Telegram**

- [ ] **More languages in Telegram:** messages, buttons and menus in other languages, chosen in the settings. Today they
  are in English. Only the AI answers can also be in German.

## Considered

Ideas that are only built when a test or a precondition allows it.

- [ ] **Buying after a fall and a recovery:** a price falls from €100 to €70 and rises to €85 again. It had fallen 30 %, is now 15 % below its high
  and 21 % above its low. With "20 % or more" as your [significant decline](strategy-questions.md#q-decline) CaSa says "not met" today, because
  it compares the price of now with the high. It could show the fall that has happened, the distance to the high and the recovery from the low
  apart, and let you choose which one counts. To be settled first: how long a past fall counts, and after how much recovery it no longer does.
- [ ] **Split new money as close to the targets as possible:** CaSa counts in whole shares, so the last euros cannot always go where they are
  missing. Compared with every possible split of 1,500 made-up portfolios, 61 % of CaSa's splits were the best possible one. On average they were
  1.2 % of the new money away from it, in the worst case 25 % (a small amount and expensive shares). To be looked at: whether trying all
  splits is worth it, above all for small amounts.
- [ ] **Fair Value Gaps:** price gaps between candles that the price may return to. Popular but unproven, so they
  are tested in the backtest before any alarm is added.
- [ ] **Insider trades:** purchases and sales by executives from free official sources: SEC EDGAR (Form 4) for US
  stocks, Directors' Dealings for German stocks. Studies find information in some of these purchases; CaSa has
  not tested it. Today the Guide is asked to check notable moves of insiders and big investors in the news; CaSa
  loads no such data itself.
- [ ] **Alarm for unusual news volume:** triggers when an asset gets far more news than usual (source: yfinance
  `Ticker.news`). It shows that something is happening, not in which direction.
- [ ] **More chart patterns:** triangles, wedges, channels and flags in addition to the existing patterns. In a first count
  triangles, wedges and channels came as often in random prices as in real ones, so they would only describe the chart.
- [ ] **More situations:** for example a trend that turns, a bottom that forms, fading volume or a closed price gap. Those of
  today are tried first. A new one must describe something the others do not say yet; it need not forecast anything.
- [ ] **What follows what:** a look at the kept situations: which one was followed by which other one, and how often. It needs
  many months of records first.
- [ ] **Market Flows – where is the money going?** Once a month one small picture: how much money went into or out of equity, bond
  and money market funds in the last three months, in percent of their assets and next to what is usual. The source would be the
  European Central Bank: free, without a key, but only funds based in the euro area and about two months old. Gold,
  other commodities and crypto follow only with a source whose terms allow it. It would describe the market, not forecast it, and change
  no alarm and no Chart Activity.
- [ ] **Google Trends:** search interest as a sentiment indicator, especially for crypto. It needs the extra package
  `pytrends`, which CaSa does not install; nothing of it is in the code today.
- [ ] **Regular AI reviews (optional)**<br>
  An AI assistant could periodically review your strategy, check whether your watchlist still fits it and reassess your
  original reasons for watching each asset. It could also suggest new assets worth exploring.<br>
  Using CaSa's analyses, current news and other relevant sources, for example through an MCP interface, it would explain each
  suggestion and highlight the main risk.<br>
  "Everything still fits" is a valid outcome, too.<br>
  Nothing changes without your confirmation.<br>
  Off by default. You decide.<br>
  Today **Strategy Guide (File, Beta)** in `/strategy` makes the file for such a review, when you ask for it or once a month (`/notifications` → **Reports**).
  The Screening Guide (File, Beta) below `/screening` asks what is worth watching. You give both files to an AI yourself; an automatic answer is not built.
- [ ] **One result page per backtest:** today all results are in one long log for developers.
- [ ] **More setup in Telegram:** set the comparison index of an asset and change the other settings of
  `config.ini` in the chat, for example the times. Adding and removing assets, signals, the regular messages, target weights, your strategy text, the
  privacy switches and light or dark pictures already work there.
- [ ] **Reminder after one year:** a message on the day a crypto position has been held for more than one year
  (the holding period that matters for tax in Germany). Today CaSa shows which part of a position is older
  than one year, but sends no reminder.

**Privacy and security**

- [ ] **Safer updates:** checksums for the Python packages and signed versions, so that an update can be checked
  before it is installed. Today an update comes from the main line of CaSa's own repository over an encrypted connection, but
  it is not signed ([Security](security.md)).
- [ ] **A messenger with end-to-end encryption (optional, low priority):** Telegram can read the chat with a bot. A small trial would show
  whether [Delta Chat](https://delta.chat/) suits as a second way: free, open source, end-to-end encrypted, with a server you choose. Telegram stays.<br>
  To be tried first: setup by QR code, Windows and Raspberry Pi, alerts that arrive reliably on iPhone and Android, charts and files, who may write to CaSa,
  and getting back in after a lost phone.<br>
  For the buttons: a small [Webxdc](https://webxdc.org/) mini app as a remote control, only to navigate and to enter something. It would show the
  menus CaSa already has. Charts, analyses and answers stay in the chat. There is an [example](https://github.com/deltachat-bot/webxdcbot) of a bot with such an app.<br>
  The speed of its buttons is tried first: a noticeable delay at every tap rules it out. It is built only if each menu is still written once, for both
  messengers, the Telegram part stays as simple as it is, and the gain is worth the upkeep.

## Done

<details>
<summary>What is already part of CaSa (60 entries)</summary>

**Usability**

- [x] **One-line summary** at the top of every alarm and analysis: "In short: …" says what happened, without a recommendation.
  The details follow below for anyone who wants them.
- [x] **Chart Activity:** one number from 0 to 15, with a word, says how unusual today is for the asset itself.
- [x] **Situation:** a line in every daily analysis that says what is happening: a breakout and whether it held, a turn at support,
  a higher low, a price gap and more, always with a fixed number from 1 to 30. The folded part explains it and names the phase of the price. Patterns, breakouts and
  turns announce themselves with a percentage. All situations of a day are kept on your device.
- [x] **Volume compared with usual:** the daily chart shows the volume bars also as a multiple of the usual volume
  (`1×`, `2×`, `3×`).
- [x] **Simpler figures:** one compact numbered table of the figures with bars that rate them: full and green is good,
  almost empty and red is bad.
- [x] **Links to learn from:** a term in the trigger, a link below each table and each chart lead to the explanation; now and then a
  message holds one fitting question with a link to its answer.

**Setup**

- [x] **Raspberry Pi image:** write the image, answer a wizard at the first login; CaSa runs as a service.
- [x] **Windows setup wizard** (`install_casa.bat`): brings Python and CaSa, asks for the keys and, when a test
  version is out, whether you want the stable version or the test version.
- [x] **The same setup for Mac and Linux** (`install_casa.sh`): one line in the terminal, brings its own Python; not yet tested on a
  real Mac.
- [x] **Portfolio menu:** `/portfolio` bundles Profit and loss, Transactions (with the buttons to record a buy or a sale)
  and Strategy.
- [x] **A way back in every menu:** "Back" below the pages of `/notifications` and `/settings` shows the menu again, "Cancel"
  ends a choice.
- [x] **Add and remove assets in Telegram:** `/new_asset` checks that prices come for a symbol and writes the line into
  `assets.ini`, also for several symbols in one line. `/remove_asset` takes one out again, but not one you still hold.
- [x] **Notifications at a glance:** the buttons of `/notifications` show how everything is set, and plans and dates are
  short lists you tap through in one message.
- [x] **Reports:** the evening summary, the weekly trading result, the monthly report and the note about a new
  version can each come with sound, without sound or not at all: `/notifications` → **Reports**. There the Strategy Guide can also be
  switched on as a monthly file.
- [x] **Updates in Telegram:** a daily check for a new version and `/update`. On the CaSa image one tap installs it, and while a test version
  runs, one button goes back to the stable version. A new version that cannot be loaded is taken back by itself.
- [x] **Tested package versions:** when a Python package is not the tested version, `/status` says so and offers a
  button that installs the tested ones (CaSa image).
- [x] **Report a problem:** the command `/report` opens the bug report form on GitHub with your version filled
  in and gives you the last log lines as a file, with keys and amounts replaced.
- [x] **Disclaimer in the README:** what CaSa does and does not do, the limits of market data, alarms and AI answers ([readme](../readme.md#risks-market-data-and-liability)).

**Guide**

- [x] **The Guide:** a button below a message asks Claude for an assessment in plain language. It rates the
  situation for the next three months (Attractive, Balanced, Unattractive or Insufficient data), looks back at
  its earlier answer and your plan, and its plan can be saved with one tap. A plan pasted from an AI app is shown first, too. Without a Claude key the request
  comes as a file for any AI chat, which then answers like a magazine article.
- [x] **Risk profile:** cautious, balanced or risk-taking. The Guide's answer says in a line of its own whether a purchase fits it.
  CaSa works out the potential/risk ratio of a purchase today and after a breakout for it.
- [x] **Strategy fit:** for a single company the Guide also says whether it belongs into your portfolio at all, compared with your
  stocks and ETFs and your world ETF. Guide (File) adds a short review of your portfolio and your targets.
- [x] **Your own rules in Telegram:** answer the questions of `/strategy` by tapping or in your own words; each has [an explanation for beginners](strategy-questions.md).
  An answer can differ by asset class, for example a savings plan only for ETFs.
- [x] **Your entry conditions, checked by CaSa:** in the file of the Screening Guide each one is met, not met, does not apply or cannot be
  checked ([what each one means](strategy-questions.md#q-moment)).
- [x] **You decide on each change an AI proposes:** CaSa shows your answer and the new one; without your tap yours stays.
- [x] **Strategy Guide (File, Beta):** one file about your whole list for an AI app, which checks whether your strategy, your targets and what you hold
  fit together. Keeping it is the normal case. When something is still open, or you want a change, the AI app talks about it with you, and it comes back to CaSa in one message.
- [x] **Journals:** CaSa checks later what became of its alarms and of the Guide's ratings, compared with the
  market, and sends a monthly report.

**Privacy and security**

- [x] **Privacy switches** (`/settings` → Privacy): hide quantities, average cost and euro amounts of your
  positions, separately for CaSa's messages and for the Guide request.
- [x] **Notice before every use of an AI:** what can be wrong, who does not check it and where your data go; your "Yes" is the choice of the language.
- [x] **Pages on privacy and security:** what CaSa keeps, what it sends to which service, and where the protection
  ends ([Privacy](../PRIVACY.md), [Security](security.md)).

**Backtesting**

- [x] **Backtest scripts in the repo** (`backtests/`, rules and results in `docs/dev/backtesting.md`): every rule
  change can be checked against historical data.
- [x] **Backtest result in alarm messages:** every alarm and info that points up or down ends with "no proven edge in the
  backtest" and points to the 🤖 Guide; you decide. The Loss limit has its own text. Activity>6 has no direction, its last line says that the number
  shows how unusual the day is, not where the price goes.

**Indicators and charts**

- [x] **Relative strength vs. index:** the daily analysis of a stock compares it with its leading index and its sector ("Market
  comparison") and shows the figure vsIndex: how many points better or worse than the index in five days. The same
  values go to the AI.
- [x] **Long-term trend for the AI:** 50- and 200-week averages (whole history of weekly closes from Yahoo, one
  request only when an AI button is used, kept for a day) in part A of the AI prompt, with the distance of the
  price and the change of the average over 13 and 4 weeks; stocks and the cryptos Bitcoin, Ethereum, Solana,
  XRP, Chainlink, NEAR. The Guide reads the long-term trend from them instead of searching. Also the
  all-time high (highest weekly high) with month and distance of the price; for cryptos the Bitcoin dominance
  (CoinGecko, today only) and the change of an altcoin against Bitcoin (30 and 100 days).
- [x] **Own comparison index per asset:** the last field in `assets.ini` (e.g. `NVDA = Nvidia; on; Nasdaq-100`, also
  a Yahoo symbol such as `SMH` for a theme) replaces the automatic index in the market comparison and in the AI
  prompt.
- [x] **Second resistance and support (R2/S2):** the next zones beyond R1 and S1, drawn in the chart as thin dashed lines with
  their value in %. For a message when the price breaks such a level, use `break-above` or the stop of a plan.
- [x] **Volume profile and yearly chart:** the chart shows at which prices most was traded; a button below `/analyse` sends
  the chart of about one year.
- [x] **Hourly chart:** a second button below `/analyse` sends the last 100 hours of a stock or a coin as candles. Display
  only, not a signal.

**Alerts and events**

- [x] **Own price alarms:** user-defined price levels, independent of the indicators; part of the trading plans
  (`/plan_alert`).
- [x] **Simple trading plans** (`planalert.ini`, `/plan_alert`): buy zone, sell zone and stop per asset.
- [x] **Turn up after the buy zone:** after a visit of the buy zone CaSa waits for the turn ("Turn up": a daily close above the zone
  again with a rising 12-day average).
- [x] **Breakout level in a plan** (`break-above`): one message after the first daily close above a level you set,
  e.g. a resistance or the last rebound high. A reminder of your own level, not a tested signal.
- [x] **Plans that sleep until a day** (`active-from`): a plan made before the results is checked only from the day
  after them.
- [x] **One message for several signals:** what one analysis finds for the same asset comes in one message, alarms first. The Loss limit
  stays a message of its own.
- [x] **Alarm Journal below the evening message:** a button says how many alarms are new since the evening before and shows them as
  a table with trigger, price and time; **Show all** shows the last 50.
- [x] **Delete dates directly in Telegram:** remove entries from `events.ini` via chat.

**Data and risk**

- [x] **Fear & Greed index** for Bitcoin: Bitcoin alarms and the AI prompt for Bitcoin get the Crypto Fear & Greed
  index of Alternative.me (with the source, the days in the same zone and how often it was lower since 2018).
  Not for other cryptos (it describes the whole crypto market); for stocks, ETFs and commodities the OFR Financial Stress Index
  instead (CNN's index has no official access). Background only: no proven edge in the backtest.
- [x] **Risk at a glance:** risk class 1–7 from five years of prices, compared with the world stock market, the loss
  to stop-plan and in a fall like the largest of five years in euro, and the price levels of the plan
  (`/analyse`, plan and date alerts, Guide; the risk class in every alarm).
- [x] **Company at a glance:** stock messages have a line "Company" with two words for quality and valuation, and
  the Lynch type of the company. For information: these figures did not tell good alarms from bad ones.
- [x] **Checks of the loaded prices:** wrong order, doubled days, future dates and old prices are found before CaSa
  calculates; too old a price sends no alarm.
- [x] **Data sources named** in charts, tables, messages and the files for an AI app ([where the data come from](alerts.md#where-the-data-come-from)).
- [x] **Gold and other commodities** next to stocks, ETFs and cryptocurrencies.

**Portfolio**

- [x] **Total value and daily P&L** (profit and loss) in the evening summary.
- [x] **One look for all pictures:** one font, one set of colours, the same head and foot; the daily P&L says whether a position is
  above or below your target, the trading result shows realised, unrealised and total.
- [x] **Light or dark pictures:** all charts and tables, switched with one tap in `/settings` → **Dark mode** or **Light mode**.
- [x] **Your assets in one table by sector:** what you hold and watch, in the evening and with `/screening` at any time; a button there shows all
  other assets of your list. A coloured dot marks what you hold. A column counts the alarms of the last seven days, and three
  small numbers below the price count the green, yellow and red bars of the analysis. With the Screening Guide (File, Beta)
  below `/screening` an AI app questions what you watch and proposes at most five changes. For new ideas it is asked to look
  across the whole economy, for developments first and companies afterwards, and to name ten companies at most.
- [x] **Target weights:** say how much of each stock or ETF you want to own; the daily P&L, the alerts and a picture in
  `/strategy` show the difference. CaSa works out how many shares are missing, and splits new money over your targets ([how](commands.md#split-new-money)).
- [x] **Stock splits:** after a split CaSa converts the prices of your plan to the new shares and tells you.

**Reliability**

- [x] **Keep known alarms after a full restart:** sent alarms and today's reminders are kept in `sent_alarms.json`.
- [x] **No alarm lost in a restart:** an alarm, plan alert or date reminder stays in the folder `outbox` until Telegram
  has confirmed it, for up to 7 days (a Loss limit alarm without this limit). If CaSa restarts while Telegram cannot be reached, the message follows afterwards. It can come twice when CaSa stops
  while it is being sent or Telegram does not confirm its chart; it then says so. A chart that cannot be sent holds no other message back. The Loss limit is also made up for after up to 7 days without an
  analysis.
- [x] **Health check:** a status line in the log every 6 hours, with a warning when an analysis is overdue or
  failing, and `/status` as a system check that names each issue with what to do.

</details>

What CaSa can do today is described in [Features](features.md); what changed in which version is in the
[changelog](../CHANGELOG.md).

## Not planned

- **Opening/closing volatility:** needs minute data, while CaSa works with daily and hourly data.
- **X/Twitter tracking:** the API is expensive and the posts are hard to evaluate.
- **Sideways market filter:** tested in the backtest without an edge (see
  [the method and result log](dev/backtesting.md)).
- **Alerts that depend on the phase of the price** (a filter, other limits or a weight for a rising, sideways or falling
  phase): tested on past prices without a reliable improvement
  ([What else was tried](backtest.md#what-else-was-tried)). The band stays a description.
- **A warning from an order of events before a fall** (a new high, then unusual activity, lost momentum, a fall alert
  and the end of the rising phase): tested on past prices. The order comes about as often in coin-flip prices, and
  the price did not fall afterwards ([What else was tried](backtest.md#what-else-was-tried)).
- **A "chance of a rise" in percent:** 160 conditions were tested on past prices, and nothing held in later years. A
  percentage would promise something CaSa cannot know ([the method and result log](dev/backtesting.md)).
- **A stop from a fixed formula** (e.g. two usual daily ranges below the price): it knows neither the support nor your reason
  for buying. The Guide suggests a stop only with a reason, and shows how many daily ranges away it is.
- **A paid version or functions only for sponsors:** CaSa stays free and the same for everyone. Sponsoring is
  a voluntary thank-you ([Support CaSa](../readme.md#support-casa)).

**Next:** [Features](features.md)
