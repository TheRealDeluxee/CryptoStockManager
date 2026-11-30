# Status

Update this file when a task ends or the plan changes. Last update: 26/11/2026.

## Released
- Newest tag: `v0.1.14` (22/11/2026). The Raspberry Pi still ran 0.1.13 at that time.

## On `main`, not released yet (goes into the next CHANGELOG entry)
- 50- and 200-week averages for the AI ("Long-term trend" in part A).
- README: Why / How / What, new phone and watch picture, features page brought up to date.
- `/ai_api_decision3s` renamed to `/ai_api_guide` (old name still works).
- `transactions.csv` in the broker format (`qty;price;net amount;date;wallet`), `/record` asks for price
  and wallet, `/transactions` shows real price, wallet and fee.
- Trading result: open positions "if sold today".
- Current trading plan in every AI analysis with the rule "old -> new, because <trigger>".
- AI prompt: horizon "about 60 trading days" / lookback "last 100 trading days" (crypto 90 / 100 days),
  contradictions first, plan check line, day change in EUR and exchange currency with the rate, largest
  one-day move of 10 days, risk/reward to the stop-plan, plain meaning of the score, targeted search for the
  cause of the largest move and monthly sales, backtest marked "20 days – shorter than my horizon";
  Guide/Plan API without part D.
- Developer notes in `docs/dev/`; `CLAUDE.md` is local only (in `.gitignore`).
- Messages: summary as one block of short sentences without symbols (figure numbers in brackets);
  every alarm, info, plan and date message with the kind in one line and "Trigger: ..." below
  (e.g. "Trigger: Price +12.3 % > +10 % in 5 days (100d)", "Plan: Turn up / Trigger: Daily close ... > buy-zone ...").
- Plans: no "Buy zone" / "Add-on zone" message any more, only "Turn up" (status `buy_zone` kept).
- Evening summary and `/portfolio` as one Telegram album (`func.pushover_album`, `tb._send_album`).
- Guide (API) includes the plan (only when it has a real chance); Plan (API) button removed; the answer in
  sections with newspaper-like headlines ("# ..." from Claude, bold in Telegram, `guide_html`).
- `[alerts]` with a third value per signal: `all` or `portfolio_only` (default: buy-relevant all,
  sell-relevant portfolio_only); `pattern` split into `pattern_up` / `pattern_down` (converted at the start);
  /smart_alert_config with a third button; `infos_for` removed (converted at the start). "Amount >1 year" only for crypto (message and AI prompt).
- Summary in three paragraphs with name and numbers (long-term sentence with rising/falling average and
  the unusual distance); chart: percentages left of the tags A, R1, S1, the legend only with prices, bottom right next to the volume bars; neckline as thick dashed line "Neckline", the rule in the pattern sentence; pattern points at the day's high/low; 100-day high red, low green; background of own positions only on the side of the buy price the price is on (green above in profit, red below in loss).
- AI prompt: Long-term trend with the all-time high (month, distance); for cryptos Bitcoin dominance (CoinGecko /global, today only) and the change of an altcoin against Bitcoin (30/100 days) in the market phase line; Guide rule how to read them. Backtest: patterns from closing prices no better than from high/low (decisions.md).
- assets.ini: optional fifth field "comparison index" per stock (`cl.read_benchmarks` -> `func.benchmarks`,
  `func.index_by_name`); ETFs (Yahoo quoteType ETF) compared with the MSCI World (EUNL.DE) and with ETF topics
  in the AI prompt (index, macro, fund) instead of earnings and analysts.
- Market comparison: German companies with the index they belong to (`func.german_index`: DAX list `DAX_MEMBERS` as of 22/06/2026, update after each DAX change; otherwise MDAX from 2 bn € market value, below SDAX), e.g. Lufthansa MDAX instead of DAX.
- Trading result chart once a week instead of with every evening summary: `[schedule] trading_result = Sunday 12:00`
  (`send_trading_result`, added to old config.ini files at the start). The chart has only title, legend and
  bars; below it a P&L statement as text (`cl.trading_statement`, `func.trading_statement_text`): realised and
  unrealised before fees, fees, net result, capital (was) tied up, return, total. `/portfolio` sends the
  daily P&L album and the trading result as its own message (HTML caption).
- Telegram command menu with shorter descriptions; `/analyse`, `/history` removed (`/transactions` has buttons
  "All transactions" or one asset), `/help` no longer in the menu (still works).
- Summary and daily P&L tables: "ETF" below the name of an ETF (instead of "Stock"); trading result text 28 characters wide (phone), title "Trading result in €".
- /ai_prompt too long for one message: as many parts as needed (`prompt_parts`), each a copy block (before: two parts, a too long half without formatting).
- Quality block for stocks (`func.quality`, `fetch_quality`, `refresh_quality`, cache `fundamentals_cache.json`): sentence and four lines in alarm and /check, line "Quality vs. my stocks" in the AI prompt (template changed, old hash added), Guide reading rule.
- Guide: short check of big players (whales, funds, insiders, central banks) in the research rules and section 5a.
- 5-year view in plans: Guide section 8 and block keys thesis-5y/breaks-if; planalert.ini keys thesis-5y, breaks-if, review, long-status (`cl.parse_breaks`, `plan_long_text`); `_long_term_check` once a day (review reminder every 3 months, break conditions from `func.quality`); /plan_alert shows both. Guide 300-400 words.
- assets.ini section [etf] (`cl.STOCK_SECTIONS`, internally type 'stock'); transactions.csv type `etf` read as stock.
- Evening album starts with the daily P&L; figure list numbered 01, 02 … when it has 10 or more lines; the five-day sentence uses the ROC5 value of figure 6 (before: simple change from 5 days ago, "flat" with "+15.5 %").
- Guide: Lynch type of a stock (judged by the AI with its search, not from Yahoo) in DECISION, section 3 and the 5-year view.
- Guide answer sent in full (`send_guide`, several messages when longer than 4096; before: cut at 2500 characters); a 5-year view alone is previewed without the empty price lines.
- Bot process ignores Ctrl+C and stops via the main program: no "Event loop stopped" error in the log at a stop.
- `.gitignore`: `/.serena/`.
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- `docs/trading_result.jpg` still shows the old header with the big number (new screenshot needed).

## Not committed yet
- nothing

## Open points / ideas
- Share of the portfolio in the prompt: only when `transactions.csv` is complete.
- Max. risk per position: would need a new setting in `config.ini`.
- Backtest after 60 days with number of cases: needs a new backtest.
- Market comparison over 100 days (vsIndex / vsSector as quantiles, "market-driven" vs. "stock-specific"),
  altcoins vs. Bitcoin: proposed, not built yet.
- Plan expiry `valid-until` (set by the Guide from the setup: pattern duration, next event, at most 3 months)
  and the pattern duration in A: discussed, postponed by the user.
- Momentum sentence: "strong" (slope vs. 100 days) can meet a small real 5-day change (TSM: +0.4 %).
- Personal data (holdings, missing transactions) is not noted here: this file is public on GitHub.
- Roadmap: [roadmap.md](../roadmap.md).
