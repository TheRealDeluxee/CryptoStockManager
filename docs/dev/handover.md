# Handover for the next session

Read this first; overwrite it at the end of a session. About 80 lines are the aim; an open point leaves only when it is proven done, dropped by the
user, or in another file that stays (name file and heading). History: `CHANGELOG.md`. Details: [status.md](status.md) (state),
[decisions.md](decisions.md) (why), [backtesting.md](backtesting.md) (tests), [architecture.md](architecture.md) (where things are). Nothing
personal here (holdings, names, amounts): the repo is public. Last update: 02/01/2027.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Focus: clean data, a Guide and pages a beginner understands, honest backtests, new functions behind `[beta]` while they are tried, and no more
  code, tests and rules than needed.

## 2. Current state

- Newest stable release: 0.1.48 (`v0.1.48`, 02/01/2027: the betas b1 to b8; what was not checked before: status.md, first entry), before it 0.1.47 (`v0.1.47`, 29/12/2026: the betas b1 to b13 and a repair of the setup; status.md, first entry), before it 0.1.46 (`v0.1.46`, 26/12/2026: shorter menu texts), the same day 0.1.45 (Strategy check marked as beta, three small faults) and 0.1.44 (the betas b1 to b8). Newest beta: 0.1.48b8 (`beta-0.1.48b8`, 02/01/2027: five topics in Edit strategy, "<1" in the column Missing), before it 0.1.48b7 (`beta-0.1.48b7`, 02/01/2027: shorter `/strategy` with six basic questions, answers per asset class, missing shares), before it 0.1.48b6 (`beta-0.1.48b6`, 02/01/2027: commands to copy in both guides, `/remove_asset`, a question before switching, Commodities), before it 0.1.48b5 (`beta-0.1.48b5`, 01/01/2027: CaSa calculates, checked entry conditions, 14 questions; the practice test of the user begins with it), before it 0.1.48b4 (`beta-0.1.48b4`, 01/01/2027: strategy by tapping, Strategy Guide, an explanation for every question), before it 0.1.48b3 (`beta-0.1.48b3`, 01/01/2027: strategy in questions, each AI change confirmed, AI access, Alarm Journal as a table), before it 0.1.48b2 (`beta-0.1.48b2`, 30/12/2026: button Alarm Journal), before it 0.1.48b1 (`beta-0.1.48b1`, 30/12/2026: see the next entry), before it 0.1.47b13 (`beta-0.1.47b13`, 29/12/2026: Strategy check keeps the strategy unless there is a strong reason), before it 0.1.47b12 (`beta-0.1.47b12`, 29/12/2026: Screening Guide across all 22 sections of the economy), before it 0.1.47b11 (`beta-0.1.47b11`, 28/12/2026: new assets in the Screening Guide on opened sources, setup for Mac and Linux), before it 0.1.47b10 (`beta-0.1.47b10`, 28/12/2026: no words beside the band of the phases), before it 0.1.47b9 (`beta-0.1.47b9`, 28/12/2026: time spans below the name of a chart, all sources in one size), before it 0.1.47b8 (`beta-0.1.47b8`, 28/12/2026: smaller head, one foot line when there is room), before it 0.1.47b7 (`beta-0.1.47b7`, 28/12/2026: one head and foot for all pictures, ratings in the screening tables, T marks), before it 0.1.47b6 (`beta-0.1.47b6`, 28/12/2026: `/screening` with two buttons, new Screening Guide, prices in the currency of the exchange), before it 0.1.47b5 (columns Alerts 7D and P&L 1D, to see in the real Telegram), before it 0.1.47b4 (the repository is called CaSa), 0.1.47b3 (new account name, waiting times), 0.1.47b2 (next points) and 0.1.47b1 (`beta-0.1.47b1`, 26/12/2026: the four points below and the broken connection to Yahoo). To see in the real Telegram: `/portfolio` at the weekend (a dash for stocks), the log after Monday's analyses.
- **Beta 0.1.48b1** (30/12/2026, the user's "Yes, 0.1.48b1"; status.md, first entries): Strategy check without a strategy, Guide texts (sell zone without holdings, short note and 5-year reason), Privacy page names the missing end-to-end encryption. To see: a real
  Guide answer with the new texts, the message with the button for the Strategy Builder and the Privacy page on the phone.
- **Button Alarm Journal below the evening message** (30/12/2026, status.md, first entry): in beta 0.1.48b2. To see on the phone: two pictures with one sound, the button, the list, Show all.
- **CaSa calculates, 14 questions, Distance to my targets** (01/01/2027, status.md and decisions.md, "CaSa calculates"; the table is replaced since 02/01/2027): in beta 0.1.48b5. The user (01/01/2027): the tables My Daily P&L and Alarm Journal are not to be changed; drawn old and new, every pixel the same. To see on the phone: the picture of Split new money, the lines below Risk limits, a real Guide with "Size check by CaSa".
- **Screening Guide with three judgements and checked entry conditions** (01/01/2027, status.md, first entry): built in, in beta 0.1.48b5. The user's seven points before the push are worked in (definitions, own percentage for a decline, four states, Watchlist rule, shorter answers; decisions.md, first entries). To see: a real file and answer. **The user closes the functions here (01/01/2027):** further changes come from real use. To judge there: the length of the answers (the user finds the short part of about 275 words too long, aim in the long run 100 to 150), the 14 questions, the case "fall and recovery" (roadmap, Considered; no change of the calculation without the user). No tuning on old prices.
- **Strategy by tapping** (01/01/2027, status.md and decisions.md, first entries): in beta 0.1.48b4. Next: a practice test with two or three people. Old backups and concept: `_archiv/konzept_strategie_auswahl_2027-01-01.md`.
- **Strategy Guide instead of Strategy check and Strategy Builder**, and an explanation for every question (01/01/2027, status.md and decisions.md, first entries): in beta 0.1.48b4. To see there: a real answer of the AI app, the links below the questions.
- **Strategy in eight topics with single questions** (01/01/2027, status.md and decisions.md, first entries): in beta 0.1.48b3, with the two roadmap entries (open total risk, core and tactical part). After the update the old text goes to no AI until the user taps **Share with AI …** under Other
  rules; CaSa says so at the first start. To see on the phone: this message, `/strategy`, Other rules, a real AI answer to both files. Persons and AI answers so far were agents (`evals/strategy_questions/plan.md`, local).
- **Strategy Builder completes, each change is confirmed, AI access** (01/01/2027, status.md, first entry): in beta 0.1.48b3. Next: a practice test with two or three people.
  To see on the phone: the questions "Keep mine / Take the new one", AI access, the note before a Guide. The user deletes the "Test:" messages in the chat.
- **Alarm Journal as a table with trigger and time** (01/01/2027, status.md): in beta 0.1.48b3. To see on the phone: the table, Show all, Older, Back, and the first new alarm with its trigger.
- **Loss limit comes again after a tiny recovery** (01/01/2027, the user asked "too often?"): proposed is a comparison of today's rule with "again only after a recovery of one point above the limit"; waits for the user's word, nothing built.
- **Button "History by asset"** below the transactions, **"Record full sale" behind Sell** (30/12/2026, status.md): in beta 0.1.48b3.
- **Comparison page** (30/12/2026): short, by task, a part on privacy, grades and functions as a picture (private `draw_comparison.py`). The grades are the old ones, no overall grade.
- **AI, robots and automation as a risk rule in the AI requests** (30/12/2026): tested on twelve answers, not recommended, nothing changed (`evals/technology_change/plan.md`, local). When an answer misses such a risk: ask on in the chat.
- **Delta Chat as an optional second messenger** (30/12/2026): idea on the roadmap, low priority; facts and open questions: decisions.md, first entry. No trial without the user's word.
- **Roadmap check:** last one 30/12/2026, all 27 open entries searched for in the program, none is built; the 57 done ones compared by their main statements; one number corrected (situations 1 to 30, No. 31 is no longer given). For 0.1.48b2 the same day: entry for the Alarm Journal added (58 done).
- **Four points of the external overall report** (26/12/2026, status.md, first entry): in beta 0.1.47b1, one commit per point; installed on the Pi by **Update now** (26/12/2026), first night without an error, pasted plan and strategy tried by the user (27/12/2026). Changed: `main.py`, `telegram_bot.py`, `casa-update`, `casa-setup`, the docs and, in the private store, the tests. No stable version before the user has seen the beta on the Pi and said so.
  Still to see on the Pi: an alarm with chart arrives once (log after Monday 28/12/2026, 22:45), the next update (first one with the trial load), "Back to stable", an old "Update now" button.
- **Beta 0.1.47b2** (`beta-0.1.47b2`, 27/12/2026, the user's "Yes, 0.1.47b2"): two sentences of the Guide (API) request, no update channel in the start message and `/status`, what an alert is for (status.md, first entries). To see on the Pi: this update is the first with the trial load.
- **Shorter pages for beginners** (29/12/2026, status.md, first entry): pushed on the user's word, no new version. Open: do beginners manage it (BotFather to the own bot, setup file to start file)?
- **Strategy check without a strategy** (29/12/2026, the user's word): says that the Strategy Builder comes first (status.md, first entries). In beta 0.1.48b1, to see on the phone: the message and its button.
- **Screening Guide, hint on a second AI** (29/12/2026, the user's wish): on the page before the file and in `docs/commands.md`; in beta 0.1.47b13.
- **Strategy check, keep is the normal case** (29/12/2026, the user's word): in beta 0.1.47b13 (status.md and decisions.md, first entries). No further test rounds; judged in real use: does it advise a
  change without a strong reason, or hide one? Practice files and answers: `evals/strategy_check_practice/` (local). Watch too: the length, and whether it proposes to sell something. To see on the phone: the page and the message with the file.
- **Knobit** (27/12/2026): in the readme and, with a fixed meaning per animation, on seven learning pages (decisions.md, first entry; the typical mistake is on the setup help page, the jump on the installation page). Not in Telegram: tried and declined by the user (status.md).
- **New address of the project** (27/12/2026, status.md, first entry): in beta 0.1.47b3. To see on the Pi: the log line "Updates now come from the new address". Open: the stable version (0.1.46 depends on GitHub's forwarding), `/usr/local/bin/casa-update` on the Pi, a new image.
- **Broken connection to Yahoo shown as an error in `/status`:** repaired, in beta 0.1.47b1 (status.md).
- **Public pages checked and corrected (26/12/2026):** pushed. Three open points: status.md, first entry.
- **Shorter texts of `/settings` and `/portfolio`:** in 0.1.46. To see on the phone: both menus.
- **Three small faults found by the review before 0.1.44:** repaired in 0.1.45 (status.md).
- `pip-audit` 26/12/2026: Pillow 13.0.0, CVE-2026-137940 (ImageMath, crafted TIFF), no newer version yet; CaSa does not use ImageMath and opens no foreign pictures. **Next beta:** raise it to 13.1.0 (holds the repair; not out yet on 02/01/2027).
- **Renaming of the repository to `GreenKnobit/CaSa`** (27/12/2026): done on GitHub and in both stores, in beta 0.1.47b4. Open: the user changes `casa-update` on the Pi once. Never create a repository `CryptoStockManager` in the account: it would end the forwarding.
- **Pi image `pi-image-3`** (27/12/2026, the user's word): final address, checked (files, 49 package versions, nothing private), tried by the user on a real Pi, works (28/12/2026). The file of `pi-image-2` is taken off GitHub; copies of both are in `image/deploy/` on the PC. `installation.md` follows the new wizard (question about hiding the amounts, two messages).
- **New in 0.1.44b2:** only the time of the data below every table, the key in the picture, an own animation for `/screening` (status.md, first entries). 2,132 tests. To see in the real Telegram. Open question: shorten the text below the hourly chart.
- **New in 0.1.44b3:** animations for the daily P&L and the trading result, the link to the explanation below every picture, table and report, shorter monthly reports (status.md, first entry). 2,146 tests. To see in the real Telegram and on GitHub.
- **After that beta, pages only:** glossary entry and picture for Transactions (status.md, first entry), pushed 26/12/2026 without a new version.
- **Asked, not answered yet:** EMA cross as situation No. 32 (up) and 33 (down), last in the order before the phase, five days, no alarm. Counted on 203 stocks and funds, 169,635 evenings to 09/2021: it would stand on 8.7 % of all evenings, 90 % of them instead of "Sideways"; about 9 crosses a year per stock, 21 % turned back within 5 days, 33 % within 10. Build only on the user's "Ja".
- **Notice before every use of an AI, French removed** (status.md, first entry): in beta 0.1.44b6. To see on the phone: all five, also with an old button. Its link stands above the question on the user's wish. Open for a lawyer or BaFin: decisions.md, first entry.
- **Private chat only, question before the log, Record full sale, liability texts** (status.md, first entry): in beta 0.1.44b6. To see on the phone: `/status` → log, `/record`, `/transactions`, a plan alert.
- **Five privacy points, two prompt corrections, price check** (status.md, first entry): in beta 0.1.44b6. The price check is off; it needs the update and `pricecheck = yes` on the Pi (each the user's word), then 28 days, then the evaluation of `price_log.csv`.
- **Data sources named** (status.md, first entry): in beta 0.1.44b6. To see on the phone: a crypto alarm, the evening message, `/screening`, a Guide file. Open: whether data may go into an AI app (decisions.md, first entry).
- **AI answers marked, AI named on GitHub** (status.md, first entry): in beta 0.1.44b8. To see on the phone: the next Guide (API).
- **One form below every picture, AI notice only in English, shorter pages** (status.md, first entry): in beta 0.1.44b7. The sample pictures `telegram_message*.jpg` still show the link without ℹ️: redraw with the stable version. To see on the phone: a stock and a crypto alarm, the evening message, all five AI pages.
- **Price scale of cheap assets repaired** (status.md, first entry): in beta 0.1.44b6. To see on the phone: the hourly chart of a coin below 10 €.
- **Waits for the user** (26/12/2026, `_archiv/vorschlaege_2026-12-26/`, private): the study on Yahoo (file 4; no change of provider), the larger changes of the AI functions one by one with before and after (file 1; the personal use is to be kept as fully as possible).
- **The larger changes of the prompts still wait for the user's word (file 1 above).** Known: the Guide asks for "the whole planned position" or "sell everything", while `docs/commands.md` says it never gives an instruction to buy or sell. In the same step: the own rules in `DEVELOP_TASK`
  (loss budget in euro, up to 2,800 characters; the shorter draft was tested and not recommended, `evals/develop_dialog/plan.md`).
- **Fault in beta 0.1.44b4, repaired in 0.1.44b5:** the button Strategy in `/portfolio` (status.md, first entry). To see on the phone.
- **Develop strategy (File): four faults repaired, "Beta" on it and on the Screening Guide (File)** (26/12/2026, status.md, first entry): in beta 0.1.44b4. To see on the phone: both buttons, the page behind them, a pasted `/strategy` block.
- **The new prompt of Develop strategy (File) is in beta 0.1.44b4** (status.md, first entry; test, limits and weak points in `evals/develop_dialog/plan.md`, only local). Open: a real beginner without help, a real voice conversation, ChatGPT, and
  the way with an old strategy. "Beta" stays until then. Known: many rules of the daily life get one single yes; the split between two goals is not checked against the need.
- New in 0.1.43b13: `/screening` and the Daily Screening without rank and green first row (status.md, first entry). To see in the real Telegram: the menu entry and both pictures on the phone.
- New in 0.1.43b15: a dot before own positions in both tables (status.md). To see in the real Telegram on the phone.
- New in 0.1.43b14: Daily Screening by sector, the button Strategy overview removed, the time of the strategy check, dashes and a short text in `/screening` (status.md, first entries).
- New in beta 0.1.43b19: brilliant white as the light page, name and logo below the charts, the time of an update that fits it
  (status.md). Not seen yet on the iPhone and the Pi. The new time shows from the second update on: the text comes from the running version.
- New in 0.1.43b16: two faults of the strategy check and the word for insurers (status.md, first entries). To see on the Pi: the shares in the file, also right after an update.
- On GitHub: the notes and two scripts of the test "Falls from the high and the early turn at a support" (backtesting.md, trials.csv, status.md). The new task of the strategy check is dropped, the old one is back; a copy is in
  `evals/dropped_strategy_task/` (only local). The next backtest on the stored evenings: run the prices through `data_quality.check_prices` first
  (wrong lows of the source, K6).
- New in 0.1.43b12: eleven packages raised (status.md). To see on the Pi: **Update now** installs them, `/status` then says "Libs version ok".
- New in 0.1.43b10: several signals of one asset in one message (status.md, "Several signals"). To see in the real Telegram: a message with two signals.
- New in 0.1.43b9: `/status` with night data, daily jobs, overdue stocks and new errors; deleting a plan or date ends in the list (status.md, first entry).
- New in 0.1.43b9: shorter `/help`, `/status` with the result first, no message after a reload that worked, corrected texts (status.md).
- New in 0.1.43b9: a tap or command is tried again after a short network problem (status.md). To see on the Pi: `grep -a "try 2 of 3" data/logfile.txt`.
- New in 0.1.43b8: `/notifications` with the state on each button and short lists for plans and dates (status.md); the plan rule "the plan alert does the watching" also for Guide (API); `/restart` keeps four notes that are said once
  (status.md, 25/12/2026, "Guide (API): the plan alert does the watching").
- New in beta 0.1.43b28 (status.md, first entries; to see on the phone): the daily P&L with the name first and Status instead of Action, only "Data as of" below it, the first day without data. A damaged `transactions.csv` no longer stops plans and stops: in beta 0.1.43b33 (status.md, first entry).
- `/status` as system check (status.md, first entry): in beta 0.1.43b29; to see in the real Telegram on the phone. The start reads `config.ini` with the same functions.
- `/status` rearranged: in beta 0.1.43b30 (status.md).
- `/status` with the computer on top and the log open at the end (status.md, first entry): in beta 0.1.43b32; to see on the phone.
- `/report` with the system check (status.md): in beta 0.1.43b31; to see on the Pi: the file.
- **My Daily P&L corrected** (26/12/2026, beta 0.1.44b1): total row, holidays, failed analyses and the Daily Screening with them (status.md, first entries).
- **Setup for Mac and Linux** (28/12/2026, status.md, first entry): pushed without a new version. Open: a trial on a Mac, e.g. a macOS runner of GitHub Actions (only on the user's word).
- **Not released yet** (02/01/2027, status.md, first entry): the tip to repeat the Screening Guide, four repairs from the review after 0.1.48 and the corrected help pages. Committed 02/01/2027 without a version; meant for 0.1.49b1. Also committed 02/01/2027: seven points after an outside review (status.md, same entry). Short-term trend up / down instead of Cross-EMA Buy / Sell (status.md). To watch in the practice test: a long button in the alarm settings may be cut when stocks and crypto differ.
- **In beta 0.1.48b8** (02/01/2027, status.md), not yet on the Pi: five topics with a count in Edit strategy, "<1" in the column Missing, Guide (API) says that requests wait for each other, no "[]" below a picture without text. To see on the Pi: `/screening` with two pictures. Open: why the user missed a second Guide (log of the Pi, time from the user).
- **In beta 0.1.48b7** (02/01/2027, status.md, second entry), on the Pi since 02/01/2027 (the user's picture of 10:33 shows its pages), with everything of the betas b1 to b6: `/strategy` shorter, six basic questions, **Different by asset class**, the column **Missing** instead of the table Distance to my targets; the question on the savings plan asks for the automatic one, and all three guides judge it apart. To see on the phone: the new pages and the picture; a real answer about an ETF with a savings plan and about a stock with answers per asset class.
- **Waits for the user's word** (02/01/2027): three notes with sources on `strategy-questions.md` (reserve: Verbraucherzentrale; five years: the same page; few single stocks: SEC, total loss of crypto: BaFin). General rules of thumb belong on the help page, what they mean for the user into the Strategy Guide; nothing in Telegram.
- **In beta 0.1.48b6** (02/01/2027, status.md, third entry): no card below the link of Risk profile, shorter topic pages of the strategy, a `/new_asset` line for every new idea of the Screening Guide, `/remove_asset`, a question before every `/smart_alert … on|off`, the same rules for watching in both guides, **Commodities** as an answer to "What I invest in" (02/01/2027; decisions.md, first entries) (**next, right after the update on the Pi and before any stable version:** a real AI answer with each of the two guides; look too at whether the Guide explains, for a fallen stock, if it is valued lower or the business is getting weaker: decisions.md, "Historical Valuation"). The user collects more points in the practice test before the next beta.
- 2,831 tests pass (02/01/2027, nine processes, about 60 seconds; the number of `pytest --collect-only`). When the parts are added up: delete the result files of older runs first, or they are counted too.
- **In beta 0.1.47b9 (28/12/2026):** the time spans of a chart stand below the name, all sources in 10 points and paler (status.md, first entry). To see on the phone: a stock, a crypto, an hourly and a yearly chart.
- **Installation page and Windows setup (28/12/2026):** pushed on the user's word, no new version (status.md, first entry). Raspberry Pi OS on a real Pi: tried by the user, works (28/12/2026; `setup-help.md`, "What was tested", pushed; version and model not named). Open: a real new user, a real Mac.
- **Screening Guide, all 22 sections, ten finds at most (the user, 29/12/2026), in beta 0.1.47b12:** the practice file word for word in `main.py`; status.md and decisions.md, first entries. **The user wants no further change of the text for now:** experience in real use comes first, no automatic test rounds. To look at in real answers: were all sections searched, are figures and objections right, would the user watch one. Not built, only on a real need (`evals/screening_discovery/plan.md`, local): Guided Discovery, ways of searching in turn, an answer that comes back to CaSa. To see on the phone: the page behind the button of `/screening`, the file and the steps below it.
- **Screening Guide, new text for "Discover New Assets" (28/12/2026):** in beta 0.1.47b11; tests, `docs/commands.md`, changelog, status and decisions (first entry: figures, limits) are changed with it. Plan, texts and answers: `evals/screening_scouting/` (local). The cycle is closed: no further test rounds without the user; judged in real use, above all whether an old figure hides a newer, weaker one. Nothing in the Guide is changed for now (the user, 28/12/2026). Look at three things in real answers: does it find interesting companies the user did not know; are sources and figures current and traceable; does it bring a concrete new insight. For later: status.md, "Open points / ideas", first entry.
- **In beta 0.1.47b8 (28/12/2026):** smaller head and one foot line when there is room (status.md, first entry). To see on the phone: a stock chart, a crypto chart, `/screening`.
- **In beta 0.1.47b7 (28/12/2026):** one head and one foot for every picture, ratings below the price in the screening tables, T marks and a dot for the price in the charts (status.md, first entries). The log of the Pi with 0.1.47b6 is not checked yet: the share did not open, the user sends it through `/status`.
- **In beta 0.1.47b6 (28/12/2026):** `/screening` with two buttons, the new Screening Guide, Daily Watchlist Screening, prices in the currency of the exchange, all assets in the Screening Guide file (status.md, first entries). To see on the Pi: how long the assets outside the Watchlist take, the button Other Assets, the page before the Guide starts.
- **`/screening` and Screening Guide (28/12/2026):** (not used any more, for the spring cleaning: the columns Risk and Company in `func.create_table_image`) The Guide: five parts, at most five changes (status.md). `/screening` sends only Portfolio & Watchlist, with the buttons Other Assets (n) and Screening Guide below it (the user, 28/12/2026). Open: a block that switches or deletes several assets at once, only on the user's word.
- New in beta 0.1.43b25: `comparison.md` without a rank for CaSa (status.md, "Readme rebuilt").
- New in beta 0.1.43b25: the rebuilt readme (status.md, "Readme rebuilt").
- New in beta 0.1.43b24 (only pages, the program is unchanged): the new opening of the readme ("... as simple as using Telegram", AI optional; to try: the voice mode of an AI app with a CaSa file), three glossary entries (Share and target, Potential/risk ratio, Risk profile) and a picture of Portfolio balance in commands.md.
- New in beta 0.1.43b23: the picture "Portfolio balance" with its legend, Edit manually / Set manually, and `DEVELOP_AGAIN` shows the new strategy whole before the comparison (not tried with a real AI).
- New in beta 0.1.43b22: `/strategy` as one page with a picture, Develop starts afresh, two additions to the AI files (Screening Guide, Strategy check); status.md, first entries. To see on the phone: the picture, Edit strategy;
  with a real AI app: the talk at the end of the strategy check and its `/strategy` message.
- New in beta 0.1.43b21: the logos on the new page colours, names and pages of `/strategy` and the Screening Guide (status.md, first entries). To see on the phone: the page without a strategy, Edit strategy.
- New in beta 0.1.43b20: **Guide (File)** below `/screening` with a task of its own, **Define new strategy (File)** in `/strategy` (status.md). To see: a real AI answer to each; the user discusses both with ChatGPT.
- Built, in no version yet: the chosen language stands out in the files for an AI app (status.md, first entry).
- Does the Guide say "wait" too often? The rules explain much of it (25/12/2026, `decisions.md` "Entry rules"). The entry check is in 0.1.43b11: look at a real Guide answer with it.
- Open research, nothing to build yet: 1.5:1 against 2:1 side by side, and a size from the risk that knows quarterly results and gaps (`backtesting.md`, "Open research").
- **Delivery of alarms, known limits** (read in the code 25/12/2026):
  - After "Back to stable" to a version without the outbox, waiting messages stay until a newer version runs; older than 7 days they are given
    up with a note.
  - The loss limit is made up for since 26/12/2026 (status.md, "Not released yet"; beta 0.1.44b1). The other alarms are not: overview given to the user, they decide.
- **Animated help for the tables** (26/12/2026): twelve GIFs from outside are redrawn tables that differ from CaSa. Instead CaSa's own table is animated: the Daily Screening is built into alerts.md beta 0.1.44b1 (status.md, first entry). Next in the order, each on the user's word: Profit and loss, the list of figures of `/analyse`, Portfolio balance, trading result, FIFO.
- GitHub (22/12/2026): secret scanning, push protection, Dependabot alerts, private vulnerability reporting and the rule sets for `main` and the tags
  are on. Text of the sponsor page: `docs/dev/sponsors-profile.md`.

## 3. Files of the last session

- `telegram_bot.py` (`_deliver`, `_deliver_again`, `_send_item`, `_notify_worker`, `_ask_plan`, `_plan_ask`, `_cb_strategy`), `main.py` (`update_casa`, `AI_API_TASKS`, the three file tasks), `casa-update`, `casa-setup`.
- Tests (private): new `test_picture_fails.py`, `test_update_git.py`, `test_start_check.py`; changed `test_plan_command.py`, `test_plans.py`, `test_strategy_develop.py`, `test_strategy_fit.py`, `test_update.py`, `test_outbox.py`, `test_telegram_retry.py`, `test_prompt_file.py`, `conftest.py`.

## 4. What changed in the last session

- The four points above. The sessions before it:
- The second alarm of an asset is no longer lost; the alarms of a run no longer come twice after a stop while they go out (0.1.43b7).
- An alarm study from outside was checked: its figures hold, its proposals were not taken over.
- Clean-up review of code, tests and rules; the rules were split, reviewed from outside, compared with the old ones in 28 scenarios (243 against 238 of 263
  points, a small lead that can be chance) and corrected. The four corrections after that test were not tested themselves.

## 5. What failed and why (do not repeat)

- Shortening this file by hand lost open points twice (25/12/2026): go through the old one point by point, and search the target file before a point is
  called "documented elsewhere".
- Ideas not to offer again, and data that stay closed: the private rules `backtests.md` and `messages.md`. Usage statistics: not wanted (decisions.md).

## Spring cleaning (rule in CLAUDE.md)

Sizes of 25/12/2026, the first count: program 19,932 lines (six main files), tests 19,404 lines, `readme.md` and `docs/*.md` 95,791 words, `docs/dev/*.md`
100,027 words, rules 8,400 words. Done: the rules and the tests (19,631 -> 19,432 lines).
Before 0.1.44 (26/12/2026, only counted): program 22,790 lines (nine files; new are data_quality, data_sources, phases, price_log and style), tests 24,546 lines, pages 104,862
words, `docs/dev` 114,140 words, rules with CLAUDE.md 10,033 words. Unused in the program: seven small functions, 63 lines (`plan_zone_text`, `pnl_history`, `read_help_training_pattern`, `reset_alarm_duplicates`, `newest_release`, `_parse_floats`, `_cmd_reports`; some only in tests). The clean-up itself is open.
Before 0.1.47 (29/12/2026, only counted): program 23,451 lines (nine files), tests 26,178 lines, pages 110,457 words, `docs/dev` 120,986 words, rules with CLAUDE.md 11,444 words.
Not looked at yet: dead code of the program, the pages, `docs/dev`. Before the next round on the tests: status.md, "Tests tidied"; its tools are in
`backup/Testvergleich_Werkzeuge/` (only on the PC).

## 6. Next step

Ask before every commit, push, tag, **copy to the Pi** and paid call; show what goes out.

0. **Link "How to read this chart" below the chart:** in beta 0.1.43b25 (status.md, first entry). To see on the phone: the link, the text of the lock screen.
1. **Messages twice or lost at a stop: fixed in beta 0.1.43b25** (status.md, "No message twice, none lost at a stop"). Known limits: decisions.md, "A stop at any moment".
   To see on the Pi: the folder `data/outbox` is empty after an alarm.
2. **Clean-up, an own "Ja" for each step:** the split rules are in use since 25/12/2026; the tests are tidied (status.md, "Tests tidied"); open are
   (3) remove dead code of the program, (5) an age limit for the conversions of old files, only when the user sets it.
3. **Before a stable version (0.1.43 asked for by the user on 25/12/2026, not released):** level 3 of the private `release.md`; done so far: tests, security review, keys, packages, files of the PC and the Pi. commands, configuration, installation, faq and project-structure against the program (eleven places corrected), the other pages as well (twelve). the review of the code (five faults, corrected in beta 0.1.43b26, status.md, first entry). Pi log read 26/12/2026: no error, but it still ran 0.1.43b30 and no alarm had come. 0.1.43b34 ran on the Pi from 26/12/2026 13:48, without a trading day. Released before the check of a trading day; still to do: read the log of the Pi after Monday 28/12/2026, 22:45 (alarms exactly once, `data/outbox` empty, evening message, links and questions). Pillow has an open finding in `ImageMath` without a fix (22/12/2026); CaSa uses Pillow only through
   matplotlib and not that part. Look again and raise it when a fix is out.
4. **Real Guide answers, read with the user** (API about 0.30 USD each, nine answers about 2.70 USD, ask first). API: plan block, "No purchase yet:", the day to
   check again, the line about the risk profile. File: one for a held stock, with a complete entry pattern (an optional retest is never a missing part). Then
   decide whether Guide (API) gets the form of the article.
5. **Two wrong sentences in the API request:** corrected 27/12/2026 (status.md, "Not released yet"). To see in the next real Guide (API) answer with a loss budget.
6. **To look at in the real Telegram, on the phone and on the Pi** (Claude saw none of it):
   - Since 0.1.43: the new pages of `/notifications` (width of the buttons, the way back), Reports, several assets in one line, Remove asset, Strategy check with its language row; its monthly file comes first on 01/01/2027
     when it is on; the notes of the outbox (late, refused, given up, unreadable, "No chart", the short form of a stop).
   - On the Pi after the update: the first line of `data/version_history.csv`, the folder `data/outbox` with the first alarm; the time of the night job and
     of the first analysis of a day.
   - Until 0.1.42, no proof that it was seen: line Situation, phase band, evening table, `/new_asset`, "Breakout", "Plan active", the folded "Details" below the
     trading result, `/report` with its file, "Install tested versions", "Back to stable", the version question of `install_casa.bat`.
   - On GitHub, in both designs and with a GitHub theme that differs from the system: pictures, formulas, checkboxes of the roadmap, animations.
7. **Waiting for the user's decision:**
   - **Links to learn from, stage 1** (26/12/2026, status.md, first entry): in beta 0.1.43b34 on the user's word,
     so part of 0.1.43 (before: planned for the first beta after it). The copy `.claude/worktrees/learn-links` is no longer needed. To see on the phone. Stage 2 (basics) not begun. Stage 3: the links to Wikipedia are in the glossary (26/12/2026, status.md "Not released yet").
   - **The look of the pictures** (status.md, first entry): in 0.1.43b17 (night blue as the dark page in 0.1.43b18), waits for the user's look on the phone (light, dark, `/transactions`, evening table with the small lines). Second step, the pictures of
     the docs (blue price line, status.md): done, on GitHub. `telegram_message.jpg` and `casa_demo.gif` are drawn since 26/12/2026 (status.md, first entry; beta 0.1.44b1). Scripts and comparison pictures: `_archiv/design/` (only local).
   - **The strategy conversation** (status.md): in 0.1.43b17; a real conversation with an AI app was not seen yet. The first question "write or speak" is in 0.1.43b18; the user tries it in ChatGPT, what they find comes next.
   - A reminder before the known results date of a held stock ("Was denkst du?" first).
   - Large falls: one descriptive count (what stood before them, how many of 100 warnings were followed by one). The chain of events was a different
     question and is dropped.
   - Company figures with alarms: needs the dated figures of the SEC and a contact address for the download (backtesting.md, "Quality filter with entry
     pattern and stop").
   - The borderline finding of the phase test, counted again in half a year with new prices.
   - Situations, version 3 of the concept (`_archiv/`, private): marks in the chart, buttons for a verdict, whether Pattern up/down stay messages of their own, all
     situations of a day to the Guide, about 200 charts judged by the user before any model.
   - `>77%` where ties count (reads as "more than"); the split planned / considered in the roadmap; "Why I built CaSa" further up in the readme; the asset names
     in `casa_report.txt`.
8. New recordings of the phone pictures: not needed any more, they are drawn (`draw_message.py`, 26/12/2026).
   Personal open points: `_archiv/open_private.md` (private).
9. **Known small gaps, not fixed:** the list "Suspected small faults" in status.md; a US-traded share compared with an Asian index can look strong by the time shift
   alone; an analysis needs 26 finished trading days (`MIN_PRICES`, the user knows it); no GIF for situation No. 14; more than 30 stocks that are on: a
   warning, no block.
10. **Backlog, only on the user's word:** the points put off from the security review and the overall report are in `_archiv/open_private.md`, "Task list" (private); data-quality stages 3 and 4, tighter file permissions on Linux, share only `data` on the Pi, the
   Lynch type "turnaround" for a fast grower with losses, the beta mark for the chart patterns, outdated Serena notes, an optional
   MCP interface.
