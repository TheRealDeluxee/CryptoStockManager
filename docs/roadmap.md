# Roadmap

[← back to the README](../readme.md)

## Usability
- [ ] **One-line summary** at the top of every message, e.g. "Uptrend with strong buying interest, close to the resistance R1" - what happened, without a recommendation. The details follow below for anyone who wants them.
- [x] **Easier score**: The −18…+18 score was hard to read. Now a score 1–10 with the assessments as traffic-light confirmation (🟢 🔴 🟡).
- [x] **Simpler score blocks**: one compact numbered list with bars (position within the last 100 days) and plain names in the summary (200d trend, 7d trend, 5d mom.).
- [ ] **`/explain` command**: Explains terms like RSI, SMA200 or neckline in two sentences.

## Setup
- [x] **Raspberry Pi image**: write the image, answer a wizard at the first login; CaSa runs as a service.
- [x] **Windows setup wizard** (`install_casa.bat`): installs Python and CaSa, asks for the keys.
- [x] **Updates in Telegram**: `/update` and a daily check for a new release (CaSa image).
- [x] **Disclaimer in the README**: CaSa provides technical signals only, no investment advice.
- [ ] **Disclaimer in the start message** as well.

## Backtesting
- [x] **Backtest scripts in the repo** (`backtests/`, rules and results in `docs/dev/backtesting.md`): every rule change can be checked against historical data.
- [x] **Backtest result in alarm messages**: every alarm and info ends with the result of the backtest. No signal has a proven edge for stocks or crypto, so the line says so ("no proven edge in the backtest") and points to the 🤖 Guide; you decide.

## Indicators & charts
- [ ] **ATR-based stop-loss suggestion**, e.g. "Stop around 142 € (2× ATR)". Adapts the stop to how much the asset usually moves. (The AI already gets the ATR14 and compares the stop distance with it.)
- [x] **Relative strength vs. index**: every stock message has a line "Market" (leading index and sector ETF today) and the figure vsIndex (5 days vs. the index, bar = position within the last 100 days); the same values go to the AI.
- [x] **Long-term trend for the AI**: 50- and 200-week averages (whole history of weekly closes from Yahoo, one request only when an AI button is used, kept for a day) in part A of the AI prompt, with the distance of the price and the change of the average over 13 and 4 weeks; stocks and the cryptos Bitcoin, Ethereum, Solana, XRP, Chainlink, NEAR. Guide and Plan read the long-term trend from them instead of searching. Also the all-time high (highest weekly high) with month and distance of the price; for cryptos the Bitcoin dominance (CoinGecko, today only) and the change of an altcoin against Bitcoin (30 and 100 days).
- [ ] **Market overview in the evening summary**: the main indices (DAX, EURO STOXX 50, S&P 500, Nasdaq-100, Nikkei 225, MSCI World) with 1 and 7 days, plus 1–2 theme ETFs (e.g. AI, data centres).
- [x] **Own comparison index per asset**: the last field in `assets.ini` (e.g. `NVDA = Nvidia; on; Nasdaq-100`, also a Yahoo symbol such as `SMH` for a theme) replaces the automatic index in the line "Market" and in the AI prompt.
- [ ] **European sector ETFs** for European stocks (the sector comparison uses US sector ETFs today).
- [ ] **R2/S2 zones**: A second resistance and support zone, plus an alarm when the price breaks through a zone.
- [ ] **More chart patterns**: Triangles, wedges and flags in addition to the existing patterns.
- [ ] **Pattern detection with a trained model**: A small model trained on the PC with historical charts recognises patterns instead of the fixed rules of today (double top/bottom, head and shoulders); it runs on the Raspberry Pi without an AI accelerator. Only used if it beats the current rules in the backtest.
- [ ] **Fair Value Gaps**: Price gaps between candles that the price may return to. Popular but unproven, so they are tested in the backtest before any alarm is added.

## Alerts & events
- [x] **Own price alarms**: user-defined price levels, independent of the indicators; part of the trading plans (`/plan_alert`).
- [x] **Simple trading plans** (`planalert.ini`, `/plan_alert`): buy zone, target and stop per asset.
- [ ] **Plan conditions**: higher low, close above the first rebound high, above EMA12/SMA200; the AI prompt writes a ready plan line.
- [ ] **Options expiry and market holidays**: The major expiry date (third Friday of March, June, September and December) is calculated automatically. Exchange holidays come from a fixed list.
- [ ] **Crypto events**: Known dates such as Bitcoin halvings in `events.ini`.
- [ ] **Automatic import of economic dates**: Fed, CPI and ECB dates without manual entry. Needs a calendar source. (Since the dates block of the Guide they can be saved with one tap after a Guide answer.)
- [x] **Delete dates directly in Telegram**: Remove entries from `events.ini` via chat.

## Data & sentiment
- [x] **Fear & Greed index** for Bitcoin: Bitcoin alarms and the AI prompt for Bitcoin get the Crypto Fear & Greed index of Alternative.me (with the source, the days in the same zone and how often it was lower since 2018). Not for other cryptos (it describes the whole crypto market); for stocks the OFR Financial Stress Index instead (CNN's index has no official access). Background only: no proven edge in the backtest.
- [x] **Risk at a glance**: risk class 1–7 from five years of prices, compared with the world stock market, the loss to stop-plan and in a fall like the largest of five years in euro, and the price levels of the plan (`/analyse`, plan and date alerts, Guide; the risk class in every alarm).
- [ ] **Risk and return of the whole portfolio**: one picture of all holdings (risk class against return), as proposed in the review of 20/12/2026.
- [ ] **Google Trends**: Search interest as a sentiment indicator, especially for crypto. A `google_trends` function already exists but is not used yet; `pytrends` is not installed by default (`python -m pip install pytrends`).
- [ ] **Alarm for unusual news volume**: Triggers when an asset gets far more news than usual (source: yfinance `Ticker.news`). It shows that something is happening, not in which direction.
- [ ] **Insider trades**: Purchases and sales by executives from free official sources: SEC EDGAR (Form 4) for US stocks, Directors' Dealings for German stocks. Large insider purchases are a documented signal.
- [ ] **Regulatory news via RSS**: Press releases from SEC and BaFin, flagged when an asset from the watchlist is mentioned.

## Portfolio
- [ ] **Read-only exchange API for crypto (ccxt)**: Loads holdings directly from the major exchanges. Read-only keys only, never with trading rights.
- [x] **Total value and daily P&L** in the evening summary.
- [ ] **Position size suggestion**: Based on ATR, e.g. max. 2 % of the portfolio at risk per position.

## Reliability
- [x] **Keep known alarms after a full restart**: sent alarms and today's reminders are kept in `sent_alarms.json` (0.1.25).
- [x] **Health check**: A status line in the log every 6 hours, with a warning when an analysis is overdue or failing.

## Not planned
- **Opening/closing volatility**: Needs minute data, while CaSa works with daily data.
- **X/Twitter tracking**: The API is expensive and the posts are hard to evaluate.
- **Sideways market filter**: tested in the backtest without an edge (see `docs/dev/backtesting.md`).
