# Features

[← back to the README](../readme.md)

**Analysis**
- Crypto data from CoinGecko, stock data from Yahoo Finance; stocks can be watched at their home exchange (e.g. NVDA, TT, ASML.AS) with real volume and are converted to EUR with the exchange rate of the same day (USD, GBp, JPY, HKD, CAD, NOK, SEK, ...)
- 250 daily / 450 hourly values are loaded, indicators are calculated on the full history and the last 100 values are evaluated
- Scoring system from RSI14, SMA7/VMA7, ROC5/VROC5 with volume support and fake-out detection, shown as an easy score 1–10 with reasons
- EMA 12/26 crossovers, Bollinger Bands (20,2), 7-day trend slope
- Support/resistance zones from pivot points of the full history (stocks: daily high/low, like on TradingView)
- Chart pattern detection: Double/Triple Top/Bottom and (Inverse) Head and Shoulders with neckline, target and invalidation level
- Market comparison for stocks: the leading index of the home country and the US sector ETF today, and whether the stock moved in line with, weaker or stronger than the market (figure vsIndex)
- Quality of a company (stocks): profitability, financial safety (Altman Z''), price (EV/EBITDA) and growth from the yearly accounts, each compared with your own stocks, in alarms, /check and the AI prompt

**Alarms**
- Automatic analysis of all assets marked with `on` in `assets.ini`: crypto every hour, stocks and crypto daily at the times in `config.ini` `[schedule]` (default 09:30, 17:45, 22:30)
- **Buying strategy** (`/strategy`, file `strategy.txt`): a target weight per stock and ETF, set with buttons; CaSa shows how much of the 100 % is still free, and later the share against the target in alarms, the daily P&L and the Guide. Your own rules in plain words (how you buy, holding period, loss budget) go to every AI prompt
- Bitcoin alarms, its `/check` and its plan and date alerts end with the Crypto Fear & Greed index of the day (source: Alternative.me); other cryptos and stocks do not get it
- Every signal can be an **alarm**, an **info** or **off**, separately for stocks and crypto (`config.ini` `[alerts]` or `/smart_alert_config`): Positive-5, Score>8, Oversold, Cross-EMA Sell, Loss limit, Cross-EMA Buy, Negative-5, 100-day high, 100-day low, pattern breakout
- Each alarm ends with a reminder: "Not a buy decision: no proven edge in the backtest. More information: 🤖 Prompt or Guide (API). You decide." (infos without "buy" or "sell"); Oversold, 100-day low and 100-day high report at the turn of the 12-day average (since 0.1.14)
- Trend filter: Positive-5 and Score>8 only above the 200-day average
- Buy alarms also for watched assets you do not own yet; sell alarms only for your portfolio
- Duplicate filter: the same alarm is not sent twice in a row
- Alarm journal: every alarm is checked 20 and 60 days later against the market (index or Bitcoin, in euro, after costs, counted by week); on the 1st of each month a report shows how the alarms did compared with the backtest
- Guide journal: every Guide verdict (Buy, Wait, Hold, ...) is stored with the price and checked 4 and 13 weeks later against the market; the monthly report shows per verdict whether Buy calls did better than Wait calls

**Charts and Messages**
- Chart without weekend gaps: price with price tag, EMAs, Bollinger Bands, signals, support/resistance (R1/S1), chart pattern, volume bars and volume profile; values in EUR and in the currency of the home exchange (e.g. "352.14 € (386.29 $ · -11.4 %)")
- Compact Telegram messages for the phone: header with the asset, the kind of message and a "Trigger:" line (e.g. `Trigger: Total P&L -8.8 % < -5 % (100d)`), score 1–10 with one text block of short sentences, a short backtest line, a collapsed numbered figure list with bars and the market line
- Buttons below every alarm and info: 🤖 Prompt, and with a Claude API key 🤖 Guide (API)
- Daily ranking of all assets by 1-day P&L
- Evening summary as one Telegram message (album of two images: daily P&L and daily screening (crypto and stocks in one table)); the trading result once a week (Sunday 12:00, changeable)
- Daily P&L of your own positions (crypto and stocks together) after the summary: value, 1-day profit/loss in € and %, total profit/loss, total row; for stocks and ETFs their share of your stocks and, with a target in `strategy.txt`, the target weight
- Target weights for a buying strategy (`strategy.txt`, e.g. Microsoft 5 %): alarms and infos of such an asset show the target, the current share and how many euros are missing or how many euros and shares are above it
- P&L chart of the last 13 weeks as weekly bars, below it the figures as a short P&L statement (realised and unrealised before fees, fees, net result, capital tied up, return): the realised profit/loss of your sales in each week (from `transactions.csv`, FIFO) in full colour, one part per sale (white line between them; gains upwards, losses downwards); for the current week also the profit or loss of your open positions if you sold them today (value minus what you paid, since the buy) in light colour, one part per open asset (gains upwards, losses downwards). Values only for the realised parts. At the top the realised total of the 13 weeks, below it in brackets the gains and losses of the open positions if sold today, e.g. (+400.00 | −700.00) € open positions

**Portfolio**
- Buys and sells with `/record` or the 🟢 Record buy / 🔴 Record sell buttons, saved in `transactions.csv` (FIFO bookkeeping, amounts in EUR)
- Profit/loss per asset, the chart colours the side of your buy price the price is on (green above in profit, red below in loss)
- Holding period: amount held longer than one year (tax-relevant for crypto in Germany)

**Planning and Research**
- `/ai_prompt` creates the complete Guide request as one text file for an AI app such as Claude or ChatGPT, with the same text as the Guide (API): technical data, support/resistance with risk/reward, chart pattern, the measured facts behind a bottom/top formation (swing lows/highs with RSI, volume peak – CaSa gives figures, the AI judges them), score, market phase of the asset and its leading market, the market move today (index and sector), the long-term trend (50- and 200-week averages and the distance to the all-time high), for cryptos the Bitcoin dominance and, for altcoins, the change against Bitcoin over 30 and 100 days, your position, your current trading plan from `planalert.ini` with a plan check (e.g. sell-zone below your average cost), the largest one-day move of the last 10 days, the daily closes of the last 10 days, the typical daily range (ATR14), rates and dollar (US yields over 10 and 2 years, dollar index and EUR/USD from Yahoo with their change over 5 and 20 days – measured by CaSa, the AI only searches what the market expects from the central banks and uses them only when they change the decision), for Bitcoin the Crypto Fear & Greed index (source: Alternative.me), your own strategy from `strategy.txt`, the day change in EUR and in the currency of the exchange, and common investment rules – no AI API needed, just share the file
- With a Claude API key (billed by Anthropic; every answer shows its tokens, web searches and cost):
  - **🤖 Guide (API)** (`/ai_api_guide`): written for beginners (plain words, no jargon, no "X, not Y" contrasts, conditions you can check yourself, reports marked as reports). On top a **short verdict** that stands on its own: a bold headline with the decision and its main reason (e.g. "Wait: no retest of the broken zone yet") and two or three sentences – what to do today, why, and what would change it; a data conflict or a plan that ended is named there too. Below, **four sections with fixed headlines**, nothing to open (one or two paragraphs each, easy to read on the phone): **Why** (for a stock its Lynch type, the long-term trend from the 50- and 200-week averages, the news, the business or network, a similar earlier event and what big players did in the last 4 weeks; web search, up to 20 searches), **What speaks against it** (the dates of the next 4 weeks in German time in one line, and "Still open: …" for up to three important gaps, each marked as not checked, not found or not confirmed), the **3-month plan** (in one short paragraph which part of your entry pattern CaSa's data already shows and which confirmation is missing; then when to check again, the stop, what CaSa watches for you and what you check yourself) and the **5-year plan** (why to own it for five years, how to build up, what would break the reason – or "No 5-year plan:"). A trading plan only when it has a real chance of success (buy-zone, sell-zone, stop-plan and a short note; saved as plan alert with one tap below the answer), otherwise "No plan:" and why. Buttons below the answer record a buy (and a sale when you hold the asset)
  - The Guide sends the data without the answer format of the copy prompt (shorter, cheaper)
  - Every AI analysis (Prompt, Guide, Plan) gets your current trading plan. The AI keeps it unless something changed; every change to buy-zone, sell-zone, stop-plan or the position building is given as old value → new value with its concrete trigger (e.g. a daily close below a support or a news item with date)
- Important dates (earnings, central bank meetings, ...) in `events.ini` or via `/event`: reminder one day before, plus daily analysis
- Two horizons per asset: a 3-month plan (below) and a 5-year view from the Guide (why to own it, how to build up, what would break the reason; CaSa checks the reason in the yearly accounts of stocks and reminds you to review it every 3 months)
- Trading plans in `planalert.ini` or via `/plan_alert`: buy-zone, sell-zone, stop-plan and a note per asset, checked every hour; messages "Turn up" (after the buy-zone a daily close above it again with a rising 12-day average – the buy-zone itself sends no message), sell-zone reached and stop-plan (a daily close below ends the plan); they depend on whether you hold the asset, plus daily analysis
- Quarterly results: automatic reminder one day before for all stocks in the alarm analysis (date from Yahoo), plus daily analysis
