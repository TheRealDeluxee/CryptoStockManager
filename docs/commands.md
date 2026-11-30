# Telegram Commands

[← back to the README](../readme.md)

| Command | Function |
|---|---|
| **Analysis** | |
| `/check` | Daily analysis of one asset without alarm (choose via buttons or `/check <symbol or name>`); below the chart the same buttons as below alarms: 🤖 Prompt, with a Claude API key also 🤖 Guide (API) |
| 🤖 Prompt (button) | AI prompt to copy into ChatGPT or Claude; below every alarm, info and `/check`. Typing `/ai_prompt <symbol or name>` (or the old `/ai`) still works, it is just not in the command list any more |
| 🤖 Guide (API) (button, `/ai_api_guide`; the old `/ai_api_decision3s` still works) | Claude API (key needed): the same data as `/ai_prompt`, answered directly in short sections with bold headlines (decision, main reason, what would change it; with web search for news) and, only when it has a real chance of success, a trading plan with the values for `planalert.ini` – otherwise "No plan:" and why. **✅ Save as plan** saves the plan (replaces an existing plan of the asset) – not tapping keeps nothing; below also 🟢 Record buy (🔴 Record sell when you hold the asset), they stay after saving |
| `/ai_api_plan` | Old command: now the same as the Guide (the Guide includes the plan) |
| **Alarms and Dates** | |
| `/smart_alert` | Switch assets on/off for the alarm analysis (buttons or `/smart_alert <symbol or name> <on\|off>`); the old `/alarm` still works |
| `/smart_alert_config` | Alarm, info or off per signal, separately for stocks and crypto (buttons); saved in `config.ini` `[alerts]`; the third button per signal: 👁 all assets or 💼 only assets you hold (`for` in `[alerts]`) |
| `/event` | List upcoming dates with a 🗑 button to delete each one (with confirmation), or add one: `/event <symbol or name> <DD/MM/YYYY> <text>` |
| `/plan_alert` | Your trading plans with status and the buttons **➕ Add plan** and **🗑 Delete plan**. Add plan guides you step by step: asset (with its current price), buy-zone, sell-zone, stop-plan, note – each price can be skipped – then a summary to save. Delete plan asks which plan, then for confirmation. In one line still possible: `/plan_alert <symbol or name> <buy-zone> <sell-zone> <stop-plan> <note>` (`-` for a value you do not use). A new plan replaces the old one of the same asset. The old `/price_alert` still works |
| **Portfolio** | |
| `/portfolio` | Daily P&L table and the 13-week trading result (chart with P&L statement) now (otherwise the daily P&L with the evening summary, the trading result on Sundays) |
| `/update` | Look for a new CaSa release on GitHub now (otherwise daily at 19:30); with the CaSa image the answer has the button **⬆ Update now** |
| `/record` | Record a transaction: buttons **🟢 Buy**, **🔴 Sell** and **Sell all**. Buy and sell go step by step: choose the asset with a button (sell: only assets you hold), then the net amount (buy: including the fee, sale: after the fee), quantity, price per unit from your statement (CaSa works out the fee; or **Skip**), wallet (a button of an earlier wallet, a new name or **No wallet**) and date (today, yesterday or other), confirm; afterwards ↩ Undo. Sell all records the full position at the current price (confirmation required). In one line: `/record buy <symbol or name> <amount €> <qty> <DD/MM/YYYY>`, `/record sell <symbol or name> <amount €> <qty>` (today), `/record sellall <symbol or name> [amount €]`. The old `/buy`, `/sell` and `/sellall` still work |
| `/transactions` | Transactions as a table like the daily summary (newest first, 40 per image): buttons **📋 All transactions** or one asset, or directly `/transactions all` / `/transactions <symbol or name>` (replaces `/history`) |
| **System** | |
| `/status` | Status of the main program: last analyses, next scheduled runs, alarms since the start, memory, disk space, problems (during a running analysis it follows afterwards) |
| `/restart` | Restart the main program (reloads all files; after a program update stop and start CaSa completely) |
| `/help` | Overview of all commands (not in the command menu, typing it still works) |

Only messages from the chat id in `config.ini` are accepted.
