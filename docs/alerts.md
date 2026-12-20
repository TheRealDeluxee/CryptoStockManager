# Understanding Alerts and Charts

[← back to the README](../readme.md)

## When CaSa sends what

| Time | What happens |
|---|---|
| every hour | Crypto: 100-hour analysis (alarms and infos) and plan alerts (buy zone, target) |
| 08:00 | Reminder for tomorrow's dates (`events.ini`) and quarterly results, with chart |
| 09:30, 17:45 and 22:30 | Daily analysis of all assets with `1` (stocks Monday to Friday). 09:30: Asian stocks with the current day; 17:45: European stocks after the close of their exchanges; 22:30: US stocks after the close in New York |
| 19:00 | Evening summary: ranking and daily P&L |
| Sunday 12:00 | Trading result of the last 13 weeks (once a week) |
| 19:30 | Check for a new CaSa version |

The times can be changed in `config.ini` `[schedule]` (see [Configuration](configuration.md#configini)). Started after the second analysis time (17:45), the daily analysis runs at once.

## Alarms and infos

Every message with a chart starts the same way: the asset in bold as "Name (TICKER)", for stocks the Lynch
type below it, then the line "Trigger: …" with what caused it (for alarms with "– potential buy" or
"– potential sell" at the end; plans have the line "Plan: <title>" above it). Manual analysis (`/analyse`): `Trigger: Manual request (100d)`; date reminders:
`Trigger: Event tomorrow, Wednesday, 03/12/2026 – <your text>` and `Trigger: Quarterly results tomorrow`;
plans: `Plan: <title>` and `Trigger: <prices>`.

CaSa sends two kinds of messages, and you choose for every signal – separately for stocks and crypto – whether it comes as an alarm, as an info or not at all: in `config.ini` `[alerts]` (required, created automatically) or in Telegram with `/smart_alert_config`.

- **🔔 Alarm**: the asset in bold ("Name (TICKER)"), below it the line "Trigger: …" with the direction (e.g. `Trigger: 5-day trend line +12.3 % > +10 % (100d) – potential buy`, `Trigger: Total P&L -8.8 % < -5 % (100d) – potential sell`), can be marked as important, recorded in the alarm journal (monthly report)
- **ℹ️ Info**: the asset in bold ("Name (TICKER)"), below it the line "Trigger: …" without a direction (e.g. `Trigger: 12 > 26-day average (100d)`), a short note in italics at the end, never marked as important, not part of the alarm journal, arrives without a sound on the phone (silent message)

| Signal | Switch | Default stocks; crypto; for | Meaning |
|---|---|---|---|
| Positive-5 | `positive5` | alarm; alarm; all | the 5-day trend line (ROC5: change of a straight line fitted through the last 5 closes, not the price change) rises above `seven_day_price_change` (first value above it); only above the SMA200 |
| Score>8 | `score8` | info; alarm; all | Internal score (-18 to +18) rises above 8 for the first time (daily only); only above the SMA200 |
| Oversold, turning up | `oversold` | alarm; off; all | After a strong sell-off (internal score -8 or lower within the last 10 days) the 12-day average turns up (daily only, no SMA200 filter, never marked as important) |
| Trend turns down | `cross_ema_sell` | alarm; alarm; portfolio_only | Fast EMA (12) crosses the slow EMA (26) downwards (daily only, only for assets you own) |
| Loss limit | `loss_limit` | alarm; alarm; portfolio_only | The total P&L of a position you own (value vs. FIFO buy price, dividends included) falls below `total_loss_limit` in `[alertsconfig]` (e.g. -5 %), with the current price; on the day it crosses the limit, again after a recovery above it (daily only). A risk alarm for your own limit, not a forecast |
| Trend turns up | `cross_ema_buy` | info; info; all | Fast EMA (12) crosses the slow EMA (26) upwards (daily only) |
| Sharp drop | `negative5` | info; info; portfolio_only | the 5-day trend line falls more than `seven_day_price_change` (first value below it) |
| 100-day high, turning down | `high100` | info; alarm; portfolio_only | After the highest closing price of the last 100 days (within the last 10 days) the 12-day average turns down (daily only) |
| 100-day low, turning up | `low100` | info; info; all | After the lowest closing price of the last 100 days (within the last 10 days) the 12-day average turns up (daily only) |
| Pattern breakout up / down | `pattern_up` / `pattern_down` | info; info; all / info; info; portfolio_only | Clear close through the neckline of a chart pattern (Double/Triple Bottom/Top, (Inverse) Head and Shoulders): at least half an average daily range (0.5 ATR) beyond it, within 20 days after the pattern; weaker or later breakouts are not reported. Only clear patterns count: closing prices, turning points after a move back of 2 average daily ranges, peaks (and the two troughs of a triple) within 3 % of each other and within 0.3 times the pattern's height, about a month apart, a height of 3 daily ranges, a head more than 3 % beyond the shoulders, a trend before the pattern. Only in daily charts of stocks, ETFs and commodities: crypto and hourly charts are not searched (in blind checks their patterns were mostly unclear), so the crypto setting has no effect |

The third value (`for`): `all` = every asset of the analysis, `portfolio_only` = only assets you hold. Buy-relevant signals come for all assets by default, sell-relevant ones only for your portfolio; the trigger line of an info stays neutral (no buy/sell).

**Finished trading days:** signals, score and figures are calculated from the closes of finished trading days. While a trading day runs – a stock during the trading hours of its exchange and 15 minutes after the close, crypto until 00:00 UTC – its price is not a close yet: such a signal comes with the first daily analysis after the close. Without trading hours from Yahoo, today's price counts as not finished. The loss limit and the sell-zone of a plan are price alarms: they use the current price and say `Intraday` while the day runs (`Trigger: Intraday: total P&L -6.0 % < -5 % (100d) – potential sell`, `Trigger: Intraday: price 121.00 € ≥ sell-zone 120.00 €`). A message during a running day has below the trigger the line `Figures on the close of Thu 17/12/2026 · price now 71.20 € (+0.8 %, intraday 15:02)`; the value of your position and the daily P&L use the current price. Days that Yahoo fills without trading (open = high = low = close = the close before, volume 0, e.g. exchange holidays) are left out; the log names them once.

**Data note:** before any calculation CaSa checks the loaded prices: rows in date order, one row per day (Yahoo sometimes gives the last day twice while the exchange trades; the last value counts), no rows from the future, a daily high and low around the day's open and close (a missing or implausible one, e.g. a high of three times the close, is replaced by open and close for that day only, so the zones and the average daily range keep all other days), the volume (a missing volume stays unknown; with more than 4 of the last 20 values missing or 0 the volume signals are off and rated neutral in the score) and the age of the last price. Each finding is one italic line, e.g. `Data note: 1 doubled day merged (the last value counts).` – at the end of an alarm, below the trigger of `/analyse` and plan alerts, in the Guide request and in `/status`. A last price more than 5 working days old is named; more than 10 working days (crypto: 2 days) sends no alarms and no Guide request for it, while the chart, the value of your position and the summary stay: `Data note: last price of 03/12/2026, 12 working days old - no alarms and no AI request today.` Indices and exchange rates have no volume: no note for them.

Oversold, 100-day low and 100-day high wait for the turn: the message comes when the 12-day average (the fast EMA of the chart) turns, not on the day of the extreme while the price may still keep falling or rising. The backtests of 9 and 54 assets below measured the day of the extreme.

The defaults follow the earlier backtests: an alarm where the signal showed an advantage for that asset type (for example Score>8 and the 100-day high only for crypto, Oversold only for stocks), otherwise an info.

**Backtest of 12/2026** (all alarms and infos except chart patterns and loss limit, day by day as CaSa sees them, stocks of `assets.ini`, a neutral group of stocks and crypto, after 20 and 60 days, after costs): no signal had a proven edge. A signal is a reason to look at an asset, never a decision. Every alarm (except the loss limit, which has its own line) therefore ends with "Not a buy decision: no proven edge in the backtest. More information: 🤖 Guide (File or API). You decide." (sell-relevant alarms "Not a sell decision", infos only from "No proven edge" on, Guide (API) only with a Claude API key). Below are the figures per signal of two earlier backtests.

**Last line of an alarm or info:** for a stock or ETF with a target weight in `strategy.txt` the share against the target (`Share / Target: 3.0 % / 5 % (about 420 € below the target)`, above it with the shares: `Share / Target: 9.0 % / 5 % (about 840 € above the target: 4 of 9 shares)`); for **Bitcoin only** the Crypto Fear & Greed index of the day with its source, e.g. `Crypto Fear & Greed: 13 (Extreme Fear for 38 days, 20/12/2026; lower on 6 % of the days since 02/2018) · Source: Alternative.me` (0 = extreme fear, 100 = extreme greed; the mood of the whole crypto market, about half built from Bitcoin's own price and volume, so context only and no buy or sell signal: in the backtest of 20/12/2026 Bitcoin did not do better after a fall of the index below 20 than on an average day). Bitcoin's `/analyse` and its plan and date alerts show the same line (before the plan conditions); there the blocks **At a glance** and **Price levels** stand above it ([features](features.md)). Other cryptos and stocks do not get it. If Alternative.me does not answer, the line is left out.

Buy alarms and infos are sent for all assets with `1` in `assets.ini`, also for watched assets you do not own yet (marked in the message). Sell alarms are only sent for assets you own. Alarm messages with a score above +5 (buy) or below -5 (sell) are marked as important.

The selection is based on a backtest with 9 assets (Bitcoin, Ethereum, DAX and six stocks, 7–14 years of daily data): Cross-EMA Buy, Negative-5 and 100-Minimum/-Maximum showed no advantage over an average day: Cross-EMA Buy and Negative-5 are infos by default, and the 100-day high and low of the price replaced 100-Minimum/-Maximum. Positive-5 only works with a high threshold (about 10 %); the score was the strongest signal. Both buy alarms only worked in an uptrend (price above the 200-day average), so they are filtered by it. SMA200 breakout and golden cross were also tested as separate alarms, but added little beyond the existing ones.

A second backtest (11/2026) checked the alarms on 54 other assets (47 stocks, 7 cryptocurrencies, up to 14 years, about 555 asset-years) – assets that were not used to choose the rules. "Excess" is the price change 20 days after the alarm compared with an average day of the same asset; hits = share of buy alarms followed by a rise (sell: a fall) after 20 days, compared with an average day.

| Alarm | Hits | Average day | Excess 20 days | Assets in the right direction | Note |
|---|---|---|---|---|---|
| Positive-5 (buy) | 54 % | 52 % | +2.7 % | 34 of 54 | mainly crypto (+5.3 %); stocks +1.5 % |
| Score>8 (buy) | 55 % | 52 % | +1.2 % | 24 of 54 | crypto +7.6 % (7 of 7), stocks 0.0 % |
| Oversold (buy, stocks) | 58 % | 52 % | +1.3 % | 38 of 47 | positive in 2013–19, 2020–22 and 2023–26 |
| Cross-EMA (sell) | 46 % | 43 % | −1.5 % | 33 of 54 | most stable signal since 2020 |
| Pattern-Breakout (info, only clear breakouts) | stocks 51 % / crypto 56 % | 51 % / 50 % | stocks ±0 %, crypto +4.7 % | 22 of 47 / 6 of 7 | only clear breakouts count (≥ 0.5 ATR beyond the neckline); all breakouts: +0.3 % / −0.2 %, no advantage. Test of 12/12/2026 with the stricter patterns (126 stocks and ETFs, 9 years): no advantage either, slightly worse than an average day after 60 days; sold at the turn (Cross-EMA Sell) instead of after 60 days: +1.4 % per trade vs. +1.6 % on random days with the same exit (docs/dev/backtesting.md) |

The infos in the same backtest (excess after 20 days; stocks / crypto): Trend turns up ±0.0 % / +2.2 %, Sharp drop +1.2 % / −1.8 % (afterwards clearly more volatile), New 100-day high −0.1 % / +9.1 % (7 of 7 cryptos), New 100-day low +0.8 % / −1.0 %. They describe what happened; only the 100-day high for crypto points clearly in one direction.

The averages come from a few large moves: for most buy alarms the median is slightly negative, so a single alarm is a hint, not a forecast. Following all buy alarms (hold 60 days) earned less than buying and holding in 36 of 54 assets. Popular TradingView indicators (SuperTrend, Squeeze Momentum, WaveTrend, RSI divergence) showed no advantage on stocks either.

**Message content**

Below every alarm and info a **🤖 Guide (File)** button sends the `/ai_prompt` file for this asset (the Guide request for an AI app such as Claude or ChatGPT, no API costs); with a Claude API key there is also **🤖 Guide (API)** (as `/ai_api_guide`): the decision and, only when it has a real chance, a plan to save. Both first ask for the language of the answer (English, Deutsch, Français). The figure blocks are **collapsed** (tap the quote to open them); the score and the short sentences stay visible. Wrong or incomplete input (e.g. an unknown name in `/analyse`, `/transactions` with an unknown asset) is answered with buttons to choose from instead of only the format.

![Alarm message in Telegram: score 1–10 with traffic-light lines and the numbered figure list](telegram_message.png)

- **Last line** of an alarm or info: how often the signal was right in the backtest for this asset type, e.g. `Backtest: price rose in 57 % of cases (after 20 days).` The details (compared with an average day) are in the tables above
- **In short**: the first line, one plain sentence from the figures below – the trend (figure 1), the price over the last five days and, for stocks, five days against the index (left out when the index is a day behind), e.g. "In short: Alphabet is in a downtrend and fell further over the last five days (−5.5%), 2.6 points worse than the S&P 500." It describes what happened, no forecast; not in the AI prompt (the Guide gets the figures themselves)
- **Price score 1–10** ("rates today's chart against the last 100 days, not the company"): today's rating compared with the last 100 days of the same asset (10 = among the strongest 10 %); it rates the price chart, the company is in the Quality paragraph. It is followed by three short paragraphs with the name of the asset and real numbers, each sentence with the numbers of its figures in brackets – trend and position, momentum, market and pattern, e.g. "Take-Two's trend is up, with the price 10.2% above its rising 200-day average (1). There is more room to resistance than to support (2). Take-Two's RSI is 60, below the usual overbought limit of 70 (3). / The 7-day average price is in the middle of the last 100 days, despite very heavy trading (4, 5). Momentum is now strong: the trend line of the last five days points 10.3% up (price +9.1%). However, trading volume fell sharply (trend line −35.0%), making the rally less convincing (6, 7). / Take-Two moved in line with the S&P 500 (+1.6%) and the Communication sector (+2.0%). Over five days Take-Two did 4.2 points better than the S&P 500 (8). No chart pattern was found." Rules: the trend sentence says whether the 200-day average is rising or falling; "up" only above a rising average and "down" only below a falling one (above a falling average: "…, but the average is still falling, so the trend is not clearly up"); only when the distance is unusual (top or bottom 10 % of the last 100 days, as the bar of figure 1) it adds e.g. "closer to it than on 97% of the last 100 days"; room to resistance vs. support "at least twice" from a ratio of 2, "about as much" from 0.9 to 1.1; RSI ≤30 oversold, ≥70 overbought, in between the distance to the usual limit of 30 or 70 and, only when unusual (top or bottom 20 % of the last 100 days), e.g. "but lower than on 88% of the last 100 days"; the 7-day sentence says where the 7-day average stands within the last 100 days (a level, not a move); momentum is the change of a trend line (a straight line fitted through the last five closes, figure 6), the real price change follows in brackets; the volume sentence gives the change of the volume's trend line (figure 7); lower volume against a move makes it "less convincing" (possible fake-out); the market sentence checks "in line" first (at most 1 percentage point apart, as the verdict in the AI prompt), then opposite moves ("fell while the S&P 500 rose"), a sector that moved differently gets its own clause, then the figure vsIndex in words. Room to resistance and support is information only: in the backtest a "good" ratio did not lead to better results. Hourly analysis: "200-hour average", "7-hour average", "five hours". The numbered list below shows the figures behind each line. Internally CaSa still calculates a score from -18 to +18 (used for the Score>8 alarm and the AI prompt).
- **Pattern** (daily charts of stocks, ETFs and commodities only; crypto and hourly analyses have no pattern sentence, and the Guide is told that patterns were not searched): in the summary only one short sentence without buy or sell signal (e.g. "A possible head and shoulders is forming, not confirmed yet." – only when the price is near the neckline, "The price broke up out of a double bottom.", "There is no chart pattern."); below the figures one line "Pattern: …" with the detected chart pattern (forming or breakout, the price that would complete it, the closing price that ends it, and that chart patterns gave no reliable advantage in CaSa's backtests); no price target since 12/12/2026 (no edge, also with the stricter patterns); drawn in pink in the chart
- **Market** (stocks, ℹ️ information only): the leading index of the home country (e.g. S&P 500, FTSE 100; German companies the index they belong to: DAX, MDAX or SDAX, e.g. Lufthansa MDAX; ETFs the MSCI World; or the comparison index you set in `assets.ini`) and the US sector ETF of the company (e.g. Industrials XLI, Semiconductors SOXX) today: "moved in line with" (at most 1 percentage point apart, checked first), "rose while" / "fell while" (opposite moves), otherwise "rose more than", "fell less than" and so on. When Yahoo has no value of the index for the last day yet (the Nikkei often only the next day), the comparison is for the last day with both values and the message names it ("On 08/12 …"). Against an index that includes the dividends (DAX, MDAX, SDAX, TecDAX, OBX) or a fund (MSCI World, sector ETF), the stock counts its dividends too, so it does not look weaker on its ex-date; against a price index (S&P 500, FTSE 100, CAC 40 …) only its price. The figure **vsIndex**: 5-day change of the stock minus that of the index, in the sentence e.g. "Over five days Microsoft did 0.9 points better than the S&P 500"; the bar = relative strength vs. the index within the last 100 days. The same values go to the AI prompt ("Market move"), so Guide and Plan do not need to search for them
- **Quality** (stocks, daily analysis and /analyse, ℹ️ information only): below the name in the header a rough
  **Lynch type** (Peter Lynch's six kinds of stocks, from the yearly accounts and Yahoo, e.g. "Lynch type:
  cyclical"): turnaround (loss now, profit expected), cyclical (raw materials, energy,
  chips, cars, machines, chemicals, building, travel), asset play (priced below book value), fast grower (revenue
  +20 % or more), stalwart (large, over 50 billion €, revenue +5 % or more), slow grower (revenue below +5 %);
  left out when unclear. The AI Guide judges the type more exactly from the business. Then two plain sentences such as "… is highly profitable for its asset base (9) and has a low insolvency risk (10). Relative to its operating profit (EV/EBITDA), it is cheaper than most large Technology companies and cheaper than at its past year-ends (on its yearly accounts 18x now against a median of 24x) (11), and its revenue grew 65% last year, better than most large Technology companies (12)." (each number right after its statement; the words say what the colour says: cheaper or better for a green bar, more expensive or worse for a red one, "but" between a good and a bad part; without a position "not compared"; the past year-ends: cheaper or more expensive when more than 10 % away from their median, otherwise "about as expensive as" – both values from the yearly accounts, so the value now can differ from the Price line, which uses Yahoo's last 12 months; it is an addition: against its own past a valuation mostly shows how the mood of the market changed) and four lines – **Profit** (gross profit / total assets), **Safety** (Altman Z'': safe above 2.6, grey 1.1–2.6, risk below), **Price** (EV/EBITDA, more bar = cheaper; "loss" with an operating loss; it compares different businesses: one with many factories and machines has a lower EV/EBITDA at the same value, so a low figure alone does not prove a stock cheap) and **Growth** (revenue growth of the last year). Here the bar shows the position among the large companies of the same sector in CaSa's comparison list, about 30 per sector (`quality_list.txt`, 330 companies listed in the USA or European, the same for everyone; the stock itself is left out), because sectors have different normal margins, growth and valuations (a utility is never as profitable per asset as a software company), e.g. `>97%` = more profitable than 97 % of them, not the last 100 days. From the yearly accounts at Yahoo, loaded again after 7 days (the list's at night, see `quality_list` in [Configuration](configuration.md)); not for ETFs and crypto. Financial companies: card, payment and data companies (Visa, Mastercard, PayPal, S&P Global) get all four lines; exchanges with a clearing house (Deutsche Börse, CME) show "exchange" in Profit and Safety (the margins of their members are on their balance sheet); banks, insurers and asset managers show "bank" in Profit, Safety and Price (EV/EBITDA does not fit them). When fewer than 10 companies of the sector have a figure (Visa: its sector in the list are mostly banks), the bar compares with all companies of the list and the words say "large companies". Price uses today's price (the yearly figures are kept up to 7 days). The AI request gets more figures that are not in the message: Profit and Safety a year before (is the company getting stronger or weaker?), free cash flow / net income over the last years (does the profit arrive as money?), EV/EBITDA at each past year-end (cheap against its own past, not only against other companies; rough, from year-end prices; the message shows only their median) and the growth the price assumes (how fast free cash flow would have to grow for 10 years at an expected return of 8 % a year, and how many companies of that size reached such sales growth from 1950 to 2015; rough, from last year's free cash flow). It says whether a company is robust enough to recover from a drop – the studies behind it measure about 12 months, so it is no timing signal
- **Figures** below the summary: one compact numbered list without headers (1 vsSMA200, 2 R1/S1, 3 RSI14, 4 SMA7, 5 VMA7, 6 ROC5, 7 VROC5; without support/resistance zones R1/S1 is left out and the numbers move up), then the line "Pattern: …"
- **R1/S1** (Risk/Reward): the ratio of the room up to the nearest resistance R1 and the room down to the nearest support S1 (e.g. `1.3:1`); the bar shows the room up as share of the whole range S1 (0 %) to R1 (100 %), e.g. R1 +6.9 % and S1 -5.4 % → `56%↑`. The prices of R1 and S1 are drawn in the chart
- **vsSMA200** (1, 200d trend): how far the price is above or below the 200-day average in %, with the same bar: this distance compared with the last 100 days (e.g. `>10%` = the distance was lower on only 10 % of the days)
- **RSI14**, **SMA7**, **VMA7**, **ROC5**, **VROC5** (3–7): the real value first (RSI with Wilder's smoothing as on TradingView, since 12/12/2026; 7-day average in €, average volume, 5-day change in %: for VROC5 the change of the volume's trend line against the average volume of the 5 days), then a bar with its position within the last 100 values (e.g. `🟩🟩🟩🟩⬜ >88%` = higher than on 88 % of the last 100 days). Values in the top or bottom 30 % raise or lower the score.
- **Colours of the bars**: green = good for the asset, yellow = neutral, red = bad. RSI14, SMA7, VMA7, ROC5, VROC5: the effect on the score (a low RSI is green: a rebound is possible; light volume during a rise is red: less convincing; heavy volume during a fall is red); vsSMA200: green trend up, red trend down, yellow unclear or mixed (as the sentence); R1/S1: green from 2:1, red below 0.9:1; vsIndex: green or red when the stock did more than 1 point better or worse than the index over five days; Profit, Price, Growth: green in the top third of its sector in the comparison list, red in the bottom third; Safety: safe green, grey yellow, risk red. At least one square is filled, so the colour always shows; a line without a position (e.g. Growth with fewer than 10 companies of its sector that have the figure, as before the first night after the update that brought the list) shows five white squares.
- **Amount >1 year** (crypto only): holdings older than one year – in Germany a sale of crypto held longer than one year is tax-free; not shown for stocks

*Fake-out*: the price moves, but volume does not support the move.

**Chart**
- Above the chart (beta, with `phases = yes` in `[beta]` of config.ini, daily charts): a band with the rising,
  sideways and falling stretches of the shown days, the newest one "Unknown" until it is 25 days old (display only,
  [configuration.md](configuration.md))
- Below the chart: the time it shows and, when longer, the time of the zones and the volume profile, e.g.
  "100 day chart, 250 day zones and volume profile" (hourly charts in hours; the 1-year chart: "250 day chart, zones
  and volume profile"); a stock quoted outside the euro also names the currency of its prices, e.g. "100 day chart
  in USD, …" (the euro values are in the legend)
- Black line: price; dotted lines: fast/slow EMA; grey band: Bollinger Bands
- Triangles: EMA crossovers; dots: 100-day high (red) and low (green) of the fast EMA (hidden when a chart pattern is drawn)
- **R1 / S1**: nearest resistance above and support below the price, as a light band across the chart and the volume profile (the core of the zone: its centre ± half a normal day's range; stronger colour = at least 2 touches) with a tag outside the chart (▲/▼ = zone outside the visible range); left of the tag its value on the axis scale in % (like A: from your average buy price), the prices in the legend at the bottom right; the distance from today's price is in the sentences and the figure list
- **Chart pattern** (pink): pattern line with labels and its name ("Possible double bottom" while it is only forming), the pattern points at the closing prices, the neckline as dashed line as thick as the pattern with the label "Neckline" (for a triple top or bottom from its lowest trough or highest peak; the Pattern line explains it: CaSa confirms the pattern only with a close at least half a normal day's move beyond it), star at the breakout; no target line or tag (the patterns had no edge in the backtests). If you take part (`config.ini` `[patterns]` `helptrainingpattern = yes`), below every chart with a pattern three buttons **Pattern: clear**, **borderline** and **wrong**: your verdict on the drawn pattern keeps the chart in the folder `pattern_labels` ([Configuration](configuration.md#pattern_labels-folder-created-automatically)), as real judged charts for a pattern model later; below a daily chart without a pattern (crypto too, where CaSa does not look for one) two buttons, **There is a pattern** (then which one: six patterns and Cancel) and **No pattern**; after a tap one button **Revise: <your answer>** lets you take the answer back and choose again; the chart and its text stay the same
- Black tag "A" on the left: current price, left of it its deviation in % (from your average buy price, as the axis); the price itself in the legend (bottom right next to the volume bars: the same tags A, R1, S1 with the price in € and the price in the own currency below it, smaller and in italics; a stock quoted outside the euro the other way round: first the price of its exchange, as on the axis, the euro value below)
- **R2 / S2**: the next zone beyond R1 and S1, a thin dashed line with a lighter tag and its value in % (only when
  it is inside the chart)
- Grey bars on the right: volume profile, as on TradingView: how much was traded at each price - over the same
  history as R1/S1 (the last 250 trading days in a daily chart, 450 hours in an hourly chart), shown for the prices
  of the chart. Daily charts use hourly bars (stocks from Yahoo, crypto from Binance, the pair in `assets.ini`), each day weighted
  with its full daily volume (Yahoo's hourly bars miss the opening and closing auctions); hourly charts their own
  bars (crypto: Binance's hourly volume, as CoinGecko's is a 24-hour sum). Without hourly bars each day's volume is
  spread from its low to its high (crypto: Binance's day candles; without a Binance pair or answer from the previous
  to the current price); the chart does not mark this. As many rows as the data carry
  (40 to 150: a row about a third of a bar's normal range). Darker part = value area (70 % of the volume); the
  longest row is the price with the most volume. Only to look at: alarms, score and the AI do not
  use it
- Right axis: prices in euro; a stock quoted outside the euro in the currency of its exchange, as on TradingView (CaSa analyses it on these prices, converted with today's rate; the euro values are in the legend)
- Left axis: deviation in % from your average buy price (or from the average price if you don't own the asset)
- Background (own positions): in profit green above your average buy price, in loss red below it, the other side white; watched assets grey

## Evening summary (19:00)

All images of the evening come as **one Telegram message** (an album: one notification, each image opens on its own): your daily P&L first, then the daily screening, below them "Data as of …". The values come from the last daily analysis; an asset you sold after it (entered in `transactions.csv`) is left out of the daily P&L at once, also with `/portfolio`. Column "Share / Target": the share of each stock and ETF in your stocks, with a target weight (`strategy.txt`) also the target, e.g. `3.0 % / 5 %`, orange while below it; `12.0 % / –` without a target, `– / –` for crypto (not part of your stocks). Column "1D contribution": the bars show each position's share of today's change in €. The rows are sorted by share (largest first), crypto after the stocks by value; the 1d P&L in % is the change of the position (same sign as the €). Below the image: the dividends included in the total P&L (estimated from Yahoo: dividend per share × your shares before the ex-date, before tax, last two years) and the split of your stocks and ETFs by sector and by currency (from Yahoo; ETFs are one group and are left out of the currencies). A position you do not hold (only a target weight) shows `–` for 1d and total P&L. On days without stock analysis (weekend, holiday) the stocks stay in the daily P&L with the values of the last stock analysis and `–` as 1d P&L (note below the image); the daily screening then shows only crypto.

**Daily Screening** – one table for crypto and stocks together, all assets of the analysis, the type (Stock, ETF, Crypto) below each name; on days without stock analysis only crypto:

![Daily Screening of the cryptos: ranking by today's change with bar, 7-day change and score](daily_summary.jpg)

- **#**: rank, sorted by today's change (best first); the best row is tinted green when it gained
- **Price**: current price in €
- **Bar and 1D P&L**: today's change in % – the bar goes right (green) for a gain and left (red) for a loss; the largest move of the day fills half of the bar column
- **7D**: change over the last 7 days in %
- **Score**: score 1–10 of the asset (see above) – green from 8, red up to 3, grey in between, `–` when not available

**Trading result · last 13 weeks** – once a week (Sunday 12:00, `config.ini` `[schedule]` `trading_result`) and with `/portfolio`: your profit or loss from sales, week by week (from `transactions.csv`, FIFO):

![Trading result of the last 13 weeks: realised profit per week as bars](trading_result.jpg)

- **Bars**: one bar per week (Monday to Sunday, "this wk" = the current week); full colour = realised from sales (green gain, red loss), the white lines split the bar into the single sales; the number above is the sum of the week
- **Light bars with a dashed border** (only this week): the same profit or loss of your open positions if sold today, one part per asset
- **Text below the chart**, like the profit and loss statement of a company (example):

```
REALISED (sales)
Gains · 2 sales      +250.00
Losses · 1 sale       −40.00
Fees (buy + sale)     −30.00
Net result           +180.00
Capital was tied up    4,000
Return                 +4.5%

UNREALISED (if sold today)
In profit · 2 assets +300.00
In loss · 1 asset    −120.00
Fees (buy)            −30.00
Net result           +150.00
Capital tied up       10,000
Return                 +1.5%

TOTAL
Fees                  −60.00
Net result           +330.00
Return                 +2.4%
```

  Gains and losses are before fees (quantity × price of your statement); the fees are listed on their own and are part of the net result. A sale carries its sale fee and the buy fee of the sold units (FIFO, also of buys older than 13 weeks); open positions carry their buy fees, the fee of a later sale is not known yet. "Capital was tied up" is what you paid for the sold units, "Capital tied up" what is in your open positions now; the return is the net result on it. The total return refers to both together (money used again after a sale counts twice). Rows without a price in `transactions.csv` have an unknown fee (noted below the text), assets without a price in the daily analysis are listed there too
