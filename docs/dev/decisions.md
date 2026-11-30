# Decisions

Why things are the way they are. Newest first; add an entry when a choice is not obvious from the code.

- **No "Buy zone" message** (after 0.1.14): a plan reports only the turn ("Turn up"), not the price entering
  the buy-zone; the status `buy_zone` is still kept because "Turn up" needs it. Reason: the user wants a
  message only when the price turns. Not backtested for plans.
- **Messages as sentences, triggers with numbers** (after 0.1.14): the summary is one text block of short
  sentences without traffic-light symbols; the header shows the kind ("Potential buy", "Info", "Plan: Turn up",
  "Date: ...") and "Trigger: ..." with the numbers that caused it. Reason: easier to read for beginners.
  Score > 8 still fires only on the day the score crosses 8 (not every day above it).
- **AI prompt: only values CaSa can compute** (after 0.1.14): plan check, day change in EUR and exchange
  currency, largest one-day move, risk/reward to the stop-plan are computed; share of portfolio, max. risk
  per position and a 60-day backtest were left out because CaSa cannot fill them reliably (an empty or wrong
  value misleads the AI). Horizon stays three months (about 60 trading days) – the backtest measures 20 days
  and the plans work on daily closes; the 100 days are the look-back of the figures, not the horizon.
- **Current trading plan in every AI analysis** (after 0.1.14): `{current_plan}` in part A; a change to
  buy-zone, sell-zone, stop-plan or position building only as "old -> new, because <trigger>". Own templates
  without the placeholder get it appended. Reason: plans changed without a visible reason.
- **Trading result: open positions "if sold today"** (after 0.1.14): value minus FIFO cost of the remaining
  buys instead of the change of the week. Reason: the user wants to see what a sale now would bring, like the
  "return since purchase" of the broker. The fee of the sale is not included.
- **`transactions.csv` like the broker statement** (after 0.1.14): `qty;price;net amount;date;wallet`.
  `net amount` = "Gegenwert" (buy incl. fee, sale after fee), the fee follows from price and net amount.
  Profit/loss keeps using the net amount, so fees are never counted twice. Column 5 is `qty`, not
  "gross amount" (that would be qty × price). Old files are converted at the start, copy in `.bak`.
- **`/ai_api_guide` instead of `/ai_api_decision3s`** (after 0.1.14); the old name stays as alias.
- **50/200-week averages computed by CaSa** (after 0.1.14): one Yahoo request (5 years weekly) only when an
  AI button is used, cached a day. Reason: the AI ran out of web searches for the long-term trend. Cryptos
  only Bitcoin, Ethereum, Solana, XRP, Chainlink, NEAR (CoinGecko free gives about one year).
- **Market move in A, not searched by the AI** (0.1.14): index and US sector ETF from CaSa saves web
  searches and tokens.
- **Turn rule for Oversold / 100-day low / 100-day high** (0.1.14): report at the turn of the 12-day average,
  not at the extreme. Not backtested – the messages say so. Own backtest for stocks: waiting for a confirmed
  bottom did not help, so do not advertise the rule as a strength.
- **Backtest line in every alarm** (0.1.11/0.1.14): honesty about small edges; the numbers are in
  `func.ALERTS` (54 assets, 20 days, "normal" = an average day of the same assets).
- **No sideways filter for Cross-EMA** (backtest 28/11/2026, 54 assets, whole Yahoo history, 10,774 crosses):
  efficiency over 20 days (< 0.2 / 0.3) and "2 crosses in 30 days", alone and combined. The efficiency is low
  at almost every cross (a cross comes when the price turns), so it drops 70-90 % of the signals; the kept sell
  crosses of stocks were worse (42 % vs. 45 % normal), the dropped ones as good as all. The counter alone
  changed nothing (stock sell 44.9 % kept and dropped). Choppy crosses are not worse on average - no filter.
- **No signal for a pull-back to the 200-day / 200-week average** (backtest 28/11/2026, 48 stocks + 6 cryptos,
  whole Yahoo history in the exchange currency): rising 200-day average, price was 10 % above, now -3 %..+2 %:
  stocks 56.6 % up after 20 days vs. 55.5 % on an average day, 58.7 % vs. 59.3 % after 60 days, average
  +4.6 % vs. +5.9 % (1,351 cases, better in only 42 % of the assets); with the turn of the 12-day average
  no better; falling average (control) the same; 200-week average (price was 20 % above) 56.7 % vs. 59.7 %
  after 60 days (194 cases); crypto worse or too few cases (13). No edge, results change by period. The
  long-term sentence only says when the price is unusually close to the average.
- **Pattern backtest again** (28/11/2026, 48 stocks + 6 cryptos from Yahoo, up to 10 years, walk forward with
  250 values as live, 663 clear breakouts): stocks 50.6 % in breakout direction after 20 days vs. 50.4 % on an
  average day (60 days 49.1 % vs. 50.4 %) – no edge; crypto 58.6 % vs. 50.0 % after 20 days but 48.9 % after
  60 days (133 cases, 6 coins). So the pattern stays an info. Script only in the scratchpad, charts in
  `plots/pattern_backtest/` (local).
- **Patterns of stocks stay on the day's high/low** (28/11/2026, same 48 stocks, walk forward): with closing prices
  instead of high/low 515 clear breakouts, 49.7 % in breakout direction after 20 days vs. 50.0 % on an average day
  (60 days 50.5 % vs. 50.1 %); with high/low 530, 50.6 % vs. 50.4 % (60 days 49.1 % vs. 50.4 %). Only 202 breakouts on
  the same day in both; the ones only one variant finds are just as plain. Neither variant has an edge, so nothing
  changes; the chart draws the pattern points at the high/low the pattern uses.
- **Guide: back from the earlier prompt** (28/11/2026): a similar earlier event and the price reaction in the 4 weeks
  after it (always searched, shown when reliably found), the long-term trend as "a dip within a rising trend" or
  "a break of it", the next confirmed date of 4 weeks in "When to check again"; 250-350 words.
- **Plan note in plain English** (28/11/2026): no labels "Size | Buy when | Not if"; one or two sentences, at
  most 160 characters: what to do now and when CaSa sends an alert, and that the investor decides on the order
  (e.g. "Hold, no new buys. CaSa alerts after a daily close below the stop; you decide whether to sell.").
- **Second Take-Two review** (28/11/2026): "Risk/reward" in A renamed to "Room up vs. down" (it is room to
  resistance / distance to support; support is no loss limit); the Guide names exactly one reassessment level and
  says whether CaSa sends a message there; reassessment level and stop-plan differing without a reason -> no
  plan block; a move far from the market is explained by the market only for its part; company statements in
  time order with the events; business first, technical figures only when they change the action.
- **Guide review Take-Two** (28/11/2026): the decision rests on outlook and risks, not on the past gain or a
  backtest without edge; every plan level and confirmation rule is derived or called a proposed rule; a stop
  below the average cost "limits the downside" (no level moved to fit a headline; a daily-close exit is no
  guaranteed price); the note matches the action ("Buy when: no new purchases"); business figures named
  exactly (sales to customers ≠ revenue ≠ net bookings); "Not confirmed" only for gaps that change the decision.
- **Guide rules in the API task, not in the template** (28/11/2026): the detailed rules for reading the data
  (a contradiction needs the same figure/period/currency, 8/10 is not 80 %, support is no floor, analyst targets
  are opinions), position/plan, decision, plan and form (220-320 words, headlines, "Not confirmed: ...") are in
  `AI_API_TASKS['decision']`; the template (`ai_prompt.txt`, also the copy prompt) only got a new intro and a
  shorter research part B, so that the copy prompt still fits into two Telegram messages.
- **Guide for beginners** (28/11/2026): no "A"/jargon, at most two business figures per section, conditions
  as "two daily closes above x €", reports and rumours marked as such in the headline, "not verifiable" only
  once at the end ("Not found: ..."), order: data check -> current plan (an ended plan stays ended) ->
  decision -> reason -> what would change it (an expected event is a reason to check again, not a signal) ->
  plan. The plan check now reports an ended plan.
- **Guide includes the plan, no Plan (API) button** (after 0.1.14): one request gives the decision and a plan
  only when it has a real chance ("No plan: ..." otherwise); the AI decides, CaSa does not add its own
  risk/reward check (user choice). `/ai_api_plan` and old `aipbtn` buttons run the Guide.
- **Telegram is the only interface**: no web UI, no cloud; CaSa runs on the user's own computer.
- **Releases are git tags**: `/update` on the Pi and `install_casa.bat` take the newest `v*` tag; a GitHub
  release page is not needed (only the Pi image is attached to the release `pi-image`).
- **German stocks compared with their own index** (28/11/2026): DAX only for DAX members, otherwise MDAX or
  SDAX (Lufthansa moves with the mid caps, not with SAP or Siemens). Yahoo has no index membership, so the DAX
  members are a list in `func.DAX_MEMBERS` (40 companies, as of 22/06/2026) that has to be updated after a DAX
  change; MDAX or SDAX by market value (2 bn €), because their lists change more often and a wrong one of the two
  matters less.
- **Quality figures for stocks** (30/11/2026): asked "is the company robust, do I pay too much, will it recover
  after a crisis?". Literature: Piotroski F-Score was built for cheap stocks and changes over one year (Nvidia
  4/9 although very healthy), later tests are mixed; Mohanram G-Score is the growth counterpart but needs
  industry medians; the original Altman Z lost its power, Z'' (book values, all industries) still works;
  gross profitability (Novy-Marx 2013) predicts returns about as well as book-to-market, also for growth
  stocks; quality stocks fall less in crises (Asness/Frazzini/Pedersen, Quality minus Junk); Rule of 40 only
  explains valuations, not returns. So four simple lines: Profit (gross profit / assets), Safety (Z''), Price
  (EV/EBITDA with the market value converted into the currency of the accounts), Growth (revenue), each ranked
  against the stocks of assets.ini (bars like the other figures, at least 10 stocks). Information only, no
  alarm: the studies measure about 12 months, and Yahoo has only about 4 years of accounts, too few for an
  own backtest. Cache `fundamentals_cache.json`, 7 days; refreshed before the daily stock analysis.
- **3-month plan and 5-year view** (30/11/2026): the user wants a medium and a long horizon, no trading. 5 years
  instead of 3: "long-term" usually means at least 5 years (holding period of equity funds, Lynch: a story needs
  3-5 years); over 3 years a healthy company can still be in the red. The 5-year view is a reason with break
  conditions, not a price forecast and no price stop; CaSa checks only what it can measure (quality figures of
  stocks) and otherwise reminds to review it every 3 months.
- **Alarms for cyclical stocks and momentum** (30/11/2026, backtests with the stocks of assets.ini, not built in):
  momentum (best third by 12-1 or 6-1 month return, 38 stocks 2016-2026) +1.5 to +1.8 points per 3 months vs.
  the average, best third ahead in 57-58 % of the months, but only 36 independent periods, near zero in
  2017-2021 – not proven. Alarms by Yahoo sector (22 cyclical vs. 15 other stocks, last 5 years): buy signals
  (Positive-5, Score>8, Cross-EMA Buy, Oversold) about 3-4 points more often right for cyclicals than their
  normal day, for the others not better than normal; sell signals (Negative-5, 100-day high, Cross-EMA Sell) no
  better than normal in either group. Overlapping days, a strong period for chips and defence, the sector rule is
  broad (Amazon, McDonald's count as cyclical) – no separate settings per type yet. A Lynch type from Yahoo
  data was unreliable (Google, Spotify as slow growers).
