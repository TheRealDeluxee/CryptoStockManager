# Status

Update this file when a task ends or the plan changes. Last update: 02/01/2027.

## Not released yet (02/01/2027)

- **Screening Guide, tip to repeat it regularly** (the user's wish): on the page before the file, with the time `docs/commands.md` named already (once a month).
- **Four faults found by the review after the tag of 0.1.48, repaired, each with a test that failed before:** `portfolio_math.split` took a single target of 99 as 99 % and not as "only this one"; `cl.positions_last` runs in the bot process, which never had `func.commodities` and read the company figures only once (both are read anew there now); `main._ai_question` read `strategy.txt` a second time outside its `try`; a typed text at the questions "Share with AI" and "Delete text" ended in a `KeyError`.
- **Help pages:** the places the review named, each compared with the code (`commands.md`, `configuration.md`, `strategy-questions.md`, `features.md`, `faq.md`, `glossary.md`, `PRIVACY.md`).
- **Seven points after an outside review (02/01/2027, the user's order):** `sf.NOT_COUNTED` at Limits, Risk limits, Loss budget and below the split when a limit stands in own words (`sf.not_counted`); New and Remove asset above the Watchlist, one text for all its ways (`_watchlist_view`); "Alarm analysis" and "Set your target weights" replaced; `_strategy_rows` takes Now and Missing from `cl.positions_last` (before: Now from the value table of the last analysis, so after a trade the two columns disagreed), ⬅ Back draws again when a row has changed, older prices are counted in the head, `cl.last_values` is gone; own words beside a tapped answer under Assets open no questions (`sf.invests_in`); no button Split new money with hidden amounts (`_amounts_hidden`). Kept on purpose: a tap in the Watchlist acts at once, a copied command asks (the user). Not taken over: three groups in the Watchlist, a welcome at the first start. Not seen on a phone.
- **FAQ: why Telegram and not WhatsApp** (02/01/2027, the user's question): checked on Meta's pages the same day ([platform](https://developers.facebook.com/documentation/business-messaging/whatsapp/about-the-platform/), [pricing](https://developers.facebook.com/documentation/business-messaging/whatsapp/pricing)): business portfolio required, incoming messages by webhook, outside the 24-hour window only approved templates, which may cost something (Meta has exceptions, so "may incur fees"). No price is named, because prices change. Wording: the user; the sentence on encryption stays.
- **Two signals renamed (02/01/2027, the user's order):** Cross-EMA Buy and Sell are called Short-term trend up and down wherever they are seen, because no signal had a proven edge. Keys (`cross_ema_*`), codes, rules and saved rows are the same: `cl.RENAMED` shows the new name for old rows of the journal, `cl.REPORT_NAMES` the short one in the monthly report. `docs/dev/`, `backtests/` and older entries of the changelog keep the old names as history.
- **Help pages checked against the program (02/01/2027, the user's question):** all 35 commands stand in `commands.md`; `features.md` and the roadmap ("Done") lacked functions of 0.1.48 (by asset class, size of a purchase, entry conditions, your word on each change), added; `figures/transactions.png` still had the look before 28/12/2026, drawn anew.

## Stable version 0.1.48

- **Stable version 0.1.48** (02/01/2027, the user's "Yes, 0.1.48", then "release now, small risk"): the program is beta 0.1.48b8 with another number. Checked before: whole suite, packages, keys. **Not done before the tag, on the user's word:** the user's look at
  b8 on the Pi, a real AI answer of either guide, the files of the Pi; the review of the code and of the pages against the program was still running. What it finds goes into the next beta.

## New in beta 0.1.48b8 (02/01/2027, the user's first look at beta 0.1.48b7 on the phone)

- **Edit strategy, five topics with a count each** (the user asked why some had a number and some a tick): `Limits` joins two questions, the three old questions stand under Basics and are not counted (`_SECTIONS`, `_section_pages`).
  Financial situation stays apart: only the Strategy Guide gets it, and an ETF saver has no limits.
- **Missing: "<1" instead of 0** when less than a whole share is missing (`pm.PART`). The help page had called 0 "on or above the target".
- **Guide (API), several requests:** the reply says that the next one starts when the one before is done (`_ONE_BY_ONE`); the order of work is unchanged. The user had the feeling that a second Guide is not
  carried out. In the code nothing is dropped because of time: a second request for the same asset during the first one, a second Guide file while one is collected and an error of the provider each get a message. Not checked:
  the log of the Pi (share not reachable on 02/01/2027).
- **"[]" below a picture without text** (the user's picture of `/screening`, 02/01/2027): CaSa sent an empty field `caption` with the first of several pictures; now no field (`_deliver`, `_send_album`, `_send_document`).
  CaSa itself writes "[]" nowhere (looked at what goes over the line, against a local stand-in server), so Telegram seems to make it of the empty field: a conclusion, to be seen after the update.

## New in beta 0.1.48b7 (02/01/2027, the user's first look at beta 0.1.48b6 on the phone)

- **Pillow** stays 13.0.0: 13.1.0 was still not out (PyPI, 02/01/2027, 10:25).
- **The animation of the Strategy Guide** showed the old first page of `/strategy` (step 1): new words and buttons, `_archiv/docs_tools/menu_strategy_gif.py`.

- **Savings plan: a new question, a rule for the AI** (the user's order; decisions.md, third entry): `strategy_form.PAGES['saving']`, `sf.savings_rule` in the Guide request and both files. Not tried with a real answer yet.
- **`/strategy` shorter and for beginners** (the user's sketch; decisions.md, first entry): new first page (`_strategy_view`, `_overview_lines`), "Edit strategy" with numbers and ✓ (`_answered_of`), short question pages, six basic questions with the risk profile (`_next_page`, `_risk_profile_view(first=True)`).
- **Different by asset class** for six questions and two details: `sf.BY_CLASS`, `sf.by_class`, `sf.valid_for`; bot `_classes_view`, `_one_class_view`, `_class_tap`. Tests: `test_strategy_classes.py`. Not tried with a real answer yet.
- **Portfolio balance with the column Missing** (`pm.to_buy`); the table "Distance to my targets" is gone (`pm.distances`, `target_distance.png`). Old button `strat|+gap` opens the first page.
- *Not checked:* a real phone (width of the buttons, scrolling), real people, a real AI answer.

## New in beta 0.1.48b6 (02/01/2027, the user's first look at beta 0.1.48b5 on the phone)

- **Released before the test with real AI answers** (the user's "Yes, 0.1.48b6"): the new texts for the AI are in this version only, so the Pi can write the files only after the update. Both guides are tested right after it, and no stable version before that.
- **Pillow** stays 13.0.0: 13.1.0 was not out on 02/01/2027 (PyPI). Raise it in the next beta.
- **No card below a link:** the page "Risk profile" was sent without the switch for the preview. It is now set once for the whole bot (`Defaults` in `_run_bot`), so no new page can miss it. Of 19 strategy pages tapped in a test only this one showed the card.
- **Screening Guide, a command line for every new idea** (the user, after a real answer with six ideas), one for each, with its name: `/new_asset stock SYMBOL Name`. The word for the kind has to stand there: without it the bot takes the name for a second symbol. `SCREENING_TASK`, the step 4 below the file, commands.md. Before, only the company looked at closely had one. Not tried with a real answer yet.
- **Commands for saved assets, always with a question** (the user, 01/01/2027: "Immer eine Frage stellen, nie direkt ausführen"): new `/remove_asset SYMBOL` (`_cmd_remove_asset`, the question of the button), `/smart_alert SYMBOL on|off` asks too (`_switch_question`, `ast|sw|…`). Not changed: a tap in the list Watchlist and `/smart_alert … target` act at once. Transactions, journals and results stay (test); only open results of the alarm journal are no longer filled in, and the question says so when there are any (`cl.journal_waiting`). Both guides hold the same words, `main.WATCH_RULES` and `main.WATCH_COMMANDS`. One difference: only the Screening Guide knows "traded before", the file of the Strategy Guide does not hold it. Not tried with a real answer yet.
- **Commodities in "What I invest in"** (02/01/2027; decisions.md, first entries): one more answer in `strategy_form.PAGES['approach']`, its line on the help page. The file of the Strategy Guide now says that exchange-traded commodities count for the targets; CaSa always counted them (`cl.target_status`), the task said "stocks and ETFs only". Not tried with a real answer yet.
- **A test that failed only shortly after midnight** (`test_price_log.py`, 02/01/2027, 00:53): its made-up last day was still the running day at the exchange. The test data end a day earlier now, the program is unchanged.
- **Shorter topic pages** in "Edit my strategy" (the user: "Sehr lang"): about 70 characters of each answer instead of 200, cut at a word, with "…" (`_strategy_group_view`). The question shows the whole answer; what is saved and what an AI gets is unchanged.

## New in beta 0.1.48b5 (01/01/2027, the user's word: every question needs a use, CaSa calculates)

- **Number of tests:** 2,754. The 2,892 to 2,908 named on 01/01/2027 were wrong: an old result file with 154 tests was added to the sum by the script that starts the parts. GitHub has the same list: 3 run only on Windows, 4 (an old backtest study) needed `scipy`, which its workflow installs now.
- **Pillow 13.0.0, CVE-2026-137940:** no fixed version yet. The repair is merged and planned for 13.1.0 (milestone 02/01/2027). CaSa uses no `ImageMath`. Raise it in the next beta when 13.1.0 is out.

- **Distance to my targets and Split new money** in `/strategy`: `portfolio_math.py`, `cl.positions_last`, `func.create_targets_image`, `strat|+gap` and `strat|+money`. Same total as the standard; partial sales, limits, missing and old prices, whole shares and the rest are in `tests/test_portfolio_math.py`.
- **Size of a purchase worked out by CaSa** from the tapped limits, with the risk the position carries already (`main.size_check`); in the Guide request and below "How I limit losses", in percent only. The Strategy Guide file gets `main.rules_checked` with the share of all crypto.
- **Three questions dropped** (time to spend, reaction to losses, review): five basic ones, 14 pages. Old answers stay readable and can be deleted. The holding period is now a yardstick in the requests.
- **The amount in Share / Target** counts with the same total (decisions.md, first entry).
- *Shown with three made-up investors and the same market data* (`evals/strategy_use/plan.md`, local): each of the 14 questions changes something, six of them only a text for the AI. SIMULATED, one model, one run each.
- *Split new money, the rest after whole shares* (the user's question): against every possible split of 1,500 made-up portfolios no money was left that a fitting share could have taken; 61 % were the best possible one, on average 1.2 % of the new money away from it (with little money and dear shares up to 25 %). Left as it is, on the roadmap (`evals/strategy_use/split_check.py`, local).
- *Found on the way and repaired:* a position already below the loss limit counted only the planned loss.
- **Screening Guide, Worth a closer look with three judgements apart** (the user's "Ja"): quality and situation, my strategy, my entry conditions. `main.entry_lines` checks the tapped conditions and names the next results.
  Four states: met, not met, does not apply, cannot be checked. The detail question `decline` (`sf.DETAILS`, `sf.decline`) gives a significant decline a percentage of one's own, from the highest close of 250 trading days; without one CaSa assumes none.
  `func.recent_breakout(old_high=True)`: only zones with an earlier high. Watchlist Review: watching is not buying. About 200 words for each candidate. "Discover New Assets" is unchanged, word for word.
  - *Two rounds with the three made-up investors:* the old task never kept the three apart and never named the Guide as the next step, the new one always did. An ETF saver got three single stocks before, now only the two ETFs.
  - *Repaired between the rounds:* "The price has stopped falling" was met for nine of nine assets; now a price must have fallen first, and a falling phase never counts as met. Support, resistance and potential/risk ratio were left out again: used for one of eight candidates.
  - *The price:* answers 18 % longer. An ETF saver was advised twice of two to take two single stocks off the Watchlist, before never.
- *Not checked:* real people, other AI apps, a real phone.

## New in beta 0.1.48b4 (01/01/2027, "Yes, 0.1.48b4")

- **Strategy Guide (File, Beta)** (the user's order): one button, `main.OPEN_TASK`, `open_points`, `strategy_task`, `strategy_form.open_points`; `DEVELOP_TASK` and its parts are gone. File `CaSa_strategy_guide_<date>.txt`. Help pages, privacy page and animation (private `rename_strategy_gif.py`) changed.
  - *Compared with SIMULATED persons and one model* (`evals/strategy_guide/plan.md`, local): five made-up strategies old and new, a beginner's talk old and new, one beginner only new. Three sound strategies: kept in all eight runs of the new one, two of them with the final text, no change and no talk offered. The planted faults were found by both alike. Answers 6 % shorter on average.
  - *Repaired after the first trial:* with a change advised, the answer ended with the offer of a talk; a nearly empty strategy got a long check and the advice to keep it. Tried once more: both right.
  - *Not checked:* real people, ChatGPT and other apps, the message on a real phone; one or two runs per case leave room for chance.
- **Every question with an explanation** (the user's wish): `docs/strategy-questions.md`, `func.question_help`, a test that each question has its place. The links work only after the page is on GitHub.
- **Strategy by tapping** (the user's concept with seven corrections): `strategy_form.PAGES` (17 pages and the detail Loss budget), six questions for everyone, the others optional and only when they fit what the user invests in. Ticks and own words side by side, old and new before a change.
  - *Files unchanged:* the words in `strategy.txt` are those of 0.1.48b3. Checked there and back with the real program of 0.1.48b3, also with a long strategy of 18 answers on a copy: same answers, same rest, nothing private in the Guide text.
  - *Contradictions:* every combination that can be tapped was worked out by a script; none holds two answers that exclude each other.
  - *Repaired:* `/strategy` said "Strategy not shared with AI" when only the questions on reserves and loans were answered; an answer hidden by hand with `#>` stays hidden when it is changed.
  - *Tried with SIMULATED persons (agents, one run each), no real ones:* six tasks old against new, five made-up investors create a strategy. Tasks done 18 of 18 in both. **The new pages need more taps (99 against 82 for five tasks, three persons), the aim was not more: missed.** The reason: every replacement is shown old
    and new and needs Save. Typed: 119 characters against 645. Who gets what: 9 of 9 facts. The loss budget was missed by two of two in round 1; since CaSa asks for it right after the loss limit, two of two have it. All three looked for it under How I handle risk in round 2: a signpost stands there now, not tried again.
  - *Not checked:* real people, a real phone, the quality of real AI answers with these texts.

## New in beta 0.1.48b3 (01/01/2027, "Yes, 0.1.48b3")

- **Strategy Builder completes, each change is confirmed, AI access** (01/01/2027, the user's order before this beta).
  - `main.DEVELOP_AGAIN`, `DEVELOP_KNOWN`, `DEVELOP_RESULT`: an existing strategy is completed, answers stay word for word. `cl.strategy_changes` and `cl.strategy_block_for`, in the bot `_strategy_change_view` and `_cb_strategy_change`: "Keep mine" or "Take the new one" for every answer, the
    targets, the risk profile and shared Other rules. A block drops nothing any more. `sf.access`, `_ai_access`, `_no_rules_note`: status on `/strategy`, a note before Guide and Screening Guide.
  - *Checked:* four real AI answers to made-up data (agents): 0 answers changed without a yes, 1 with one; a block translated on purpose changes nothing when the user keeps theirs. Eight built-in faults found by the tests. Sent and changed in the real chat of the bot with harmless buttons ("Test:").
  - *Open:* real taps in the real bot (the PC must not run with the bot of the Pi), ChatGPT, people who do not know CaSa.
  - *Repaired on the way:* a block with only targets or a risk profile was refused when the AI left out the empty line `Changes:`.
- **Strategy in eight topics with single questions** (01/01/2027, the user's order and release): new `strategy_form.py`; `cl.set_answers`, `cl.parse_strategy_block` (`Changes:`), the pages `_strategy_*` and `_cb_strategy_quick` / `_cb_strategy_answer` of the bot,
  `REVIEW_TASK`, `DEVELOP_TASK`. Five first questions, example, short overview, Edit strategy. Old texts stay word for word as Other rules.
  - *Privacy:* Financial safety goes only into the files of Strategy check and Strategy Builder. Other rules go to no AI until the user shares exactly the shown text (`_cb_strategy_share`); every change of the text ends that. What is kept back stands in lines with `#>`, which every older CaSa
    takes for comments: tried there and back with the real program of 0.1.47. It sends only what is shared and loses nothing. `cl.protect_strategy` runs at the start and before a change of the version. Seven faults built into the code on purpose were all found by the tests.
  - *Measured:* to change one rule of a strategy of 3,430 characters the whole text had to be sent, now only the answer (28 to 437, in the middle 134); four or five taps instead of three. A new user: seven taps without typing.
  - *Tried with agents as persons* (a beginner, an ETF saver, an experienced investor; each skipped questions): all got to a saved strategy, none lost a rule, all named correctly who gets Financial safety. Changed after it: names of two questions (loans, pause), a shorter page Risk profile with a link,
    Other rules directly under Edit strategy, a way on after Cancel, a hint when the same words stand in two places, each question names the four functions that get its answer.
  - *Tried with agents as AI app* (both files, a beginner and an experienced investor each, saved with CaSa's own code): nothing answered was asked again, no answer was lost. The planted contradiction (a target above the own limit) was found and only the two targets changed. Strategy Builder changed eight of 17 answers
    and told the person before the block, except one answer that it only translated. One run each.
  - *Not checked:* the real Telegram, ChatGPT or another real AI app, real beginners. The list of words for reserves and debts is only a second net and misses wordings.
  - The animation of the Strategy check shows the new page (private `patch_strategy_gif.py`).
- **Alarm Journal as a table with trigger and time** (01/01/2027, the user's wish and "Ja"): `func.create_journal_image`, `cl.journal_entry`, `cl.journal_sent`, `telegram_bot._journal_view`, `_cb_journal` (pages turn with `edit_message_media`, which also turns
  an old text list into the table). `alarm_journal.csv` keeps its columns, because CaSa up to 0.1.48b2 refuses unknown ones: the trigger stands behind the name in `alarm` ("Loss limit: Total P&L ..."), the day of sending before the time in `time`. What an older version does with
  such a row: the report and the results work as before; only 0.1.48b2 without its mark of the last evening does not count it as new. Picture on the page: private `draw_journal.py`. Tests: `tests/test_alarm_list.py`. Not seen in the real Telegram.
- **"Record full sale" behind Sell** (30/12/2026, the user's idea): no longer on the page Transactions and in `/record`, but below the question for the amount (`_amount_keyboard`, `tr|full`), also after Record sell below an alert or a Guide answer. The full sale itself (`_cmd_sellall`), the button below plan alerts and old buttons (`rec|sellall`) are unchanged.
- **Transactions: "History by asset" instead of "One asset"** (30/12/2026, the user's word): button, the sentence above it and the question after it ("Transactions of which asset?"); only words.

## New in beta 0.1.48b2

- **Button Alarm Journal below the evening message** (30/12/2026, the user's order; beta 0.1.48b2, "Yes, 0.1.48b2"): `main.journal_button`, `_send_album(buttons=, confirm=)`, `cl.journal_news`, `cl.journal_entry`, `telegram_bot._journal_view`, `_cb_journal` (`jrn|`). The evening pictures
  come one by one (no button below an album; `/overview` stays an album). Rows come only from `alarm_journal.csv`. What is new is counted from the last row of the last evening message, not from a time: the journal holds the day of the price, not the day of sending. That mark
  (`journal` in `sent_alarms.json`) moves only when Telegram has the message (`confirm` of `func.pushover_image`, command `journal_seen`); an older CaSa drops it, then the last 24 hours count. Tests: `tests/test_alarm_list.py`. Not seen in the real Telegram.

## New since 0.1.47 (beta 0.1.48b1)

- **FAQ shortened** (30/12/2026, a proposal from outside, checked and corrected; the user saw the draft; page only): 33 questions and about 1,550 words, before about 44 and 2,240. In the order a new user asks. Joined what belongs together, details only behind a link (they stand in the glossary, `docs/alerts.md`, `docs/configuration.md` or `PRIVACY.md`). New: why no alert came, what happens while CaSa is off, fewer messages. Corrected: both privacy switches, `break-above`, the file of `/report`, the copies of `config.ini`, the bars rate one figure and not the asset.
- **FAQ: a part on Telegram** (30/12/2026, the user's draft with corrections; pages only): five questions (why Telegram, BotFather, other chats, strangers, a token in wrong hands) and a link to `PRIVACY.md`; there the hint on two-step verification with a recovery e-mail. Checked against the program and Telegram's own pages. Left out: a diagram, and what stands in the installation guide or on the privacy page already. The same day three more, also corrected: day trading, where the market data come from (no AI needed), new companies (Screening Guide).
- **Comparison page: short, by task, without grades** (30/12/2026, the user's draft with corrections; page only, the user saw it before the push): `docs/comparison.md`, 5,368 words before, about 490 now. The buy zone sends no message by itself, the sell zone only for an asset you hold; the own choice of the author and the result of the backtests stay on the page; privacy has its own part (the user's word). The old page is linked as a fixed version of December 2026. The links to the other tools were opened on 30/12/2026. After the user's word on the same day a table as a picture (`docs/figures/comparison.png`, light and dark, drawn by the private `draw_comparison.py`: the grades of the old page for alerts, portfolio and data without an overall grade, and twelve functions read at the providers on 30/12/2026) and three folded parts were added.
- **Privacy page of the bot: the chat is not end-to-end encrypted** (30/12/2026, the user's wish; beta 0.1.48b1): one sentence in `telegram_bot.PRIVACY_TEXT`; the same in `docs/commands.md` and `docs/configuration.md` (already pushed).
- **Shorter pages for beginners** (29/12/2026, the user's draft and word "Weniger ist mehr"; pages only): `docs/installation.md` holds only the way to the sample alert; details, help, updates and the way by hand are in the new `docs/setup-help.md`, the Raspberry Pi in the new `docs/raspberry-pi.md`. Shorter readme ("Latest Version": five points, no folded lists) and introductions. Kept against the draft: what an alert is for, crypto with too few cases, no independent test, situation No. 31, "Why I built CaSa". The introduction of `docs/situations.md` is changed in `draw_situations.py` too.
- **Guide: note and thesis-5y short and plain** (29/12/2026, the user's word after a real answer; beta 0.1.48b1): the examples of the note in `AI_API_TASKS` (the AI had copied "turn up above the buy zone"), at most three short sentences each; a figure of the 5-year reason stands in the text of the answer. Not tried with a real AI answer.
- **Guide: a plan without holdings is not explained as a sale** (29/12/2026, the user's words; beta 0.1.48b1): one passage of `AI_API_TASKS`, the same for API and file. Declined with reasons: other names for sell-zone and stop-plan by holdings ("Potential target" sounds like a forecast, "Stop loss" like an order). Logic, fields and displays unchanged. Not tried with a real AI answer.
- **Strategy check without a strategy** (29/12/2026, the user's word; beta 0.1.48b1): `cl.NO_STRATEGY` with a button for the Strategy Builder instead of its file without a word: an old button (`_strategy_file_view`), the check of the month and every other start (`start_strategy_review`). The page of `/strategy` without a strategy says that the check comes after that.

All the rest is in 0.1.47 (29/12/2026, `v0.1.47`), the betas b1 to b13 as a stable version. The entries below say in which beta each came.

- **Stable version 0.1.47** (29/12/2026, the user's "Yes, 0.1.47"): the program is beta 0.1.47b13 with one repair in `install_casa.bat`: the mark `finished` in `.casa_backup` (`drop_old`), so that an old file in use no longer turns a good installation into an interrupted one. Checked: whole suite, `pip-audit` (Pillow CVE-2026-137940 in `ImageMath`, not used, no fix yet), keys, security review since 0.1.46, all pages against the program by three readers (about 25 places corrected). Not checked: the log of a trading day on the Pi with this version. Known: the setup does not check that a version tag belongs to `main` (docs/security.md says so; the update does); the texts of `/help` and of the command menu for `/screening` still say "all your assets" in one table.
- **Strategy check: keep is the normal case** (29/12/2026, the user's word after three practice files; beta 0.1.47b13): `main.REVIEW_TASK`, step 4 of the message with the file, the page before it. No search for companies, figures from opened pages, the result first. Reasons and limits: decisions.md, first entry.
- **Screening Guide: hint on a second AI** (29/12/2026, the user's wish; beta 0.1.47b13): page before the file, `docs/commands.md`.
- **Screening Guide: all 22 sections, ten finds at most** (29/12/2026, the user's word after two trials; beta 0.1.47b12): `main.SCREENING_TASK` is word for word the practice file of the user, `SCREENING_LANGUAGE`, the message with the file and the page before it (`telegram_bot`) follow it. `main.AI_INDEPENDENT` in all four files. The rotation of the 87 divisions is taken out completely, it was never published. The text stays as it is; it is judged in real use. Reasons and limits: decisions.md, first entry.
- **Short start on the installation page, own folder on Windows** (28/12/2026, the user's order after a review and a draft of two animations; pushed, no new version): `docs/installation.md` begins with "Get started" (240 visible words, before: about 1,000 words before the quick start, which is part of it now). `docs/figures/setup_telegram.gif` and `setup_windows.gif`, drawn by the private `draw_setup.py`. `choose_folder` in `install_casa.bat`: `<folder>\CaSa` unless the folder is called CaSa or holds one. Tried on Windows 11 in a folder Downloads with a stand-in for Telegram: 70 seconds. "About 10 minutes" is an estimate. The links lead to `main`, so it reaches new users at once, without a version.
- **Screening Guide: new text for "Discover New Assets"** (28/12/2026, the user's order; beta 0.1.47b11): where to look, real business, independent sources, facts only from opened pages, a valuation of today or "valuation open", an economic end of watching. `main.SCREENING_TASK`, 1,681 instead of 1,311 words. Test, figures and limits: decisions.md, first entry.
- **Setup for Mac and Linux, own Python, way back after a failed installation** (28/12/2026, the user's order; beta 0.1.47b11): `install_casa.sh` new, the wizard in `install_casa.bat` now for all systems (`install_program`, `keep_old`, `take_back`, `check_program`). Reasons, trials and limits: decisions.md, first entry. Tested systems: installation.md, "What was tested". Open: a real Mac (a macOS runner of GitHub Actions could do it), Raspberry Pi OS on a real Pi. The line in the guide loads `install_casa.sh` from `main`, so a change there reaches new users at once.
- **Installation checked** (28/12/2026, the user's order; pages and installer only; beta 0.1.47b11): the way by hand cloned `main`, that is the newest beta; now it checks out the newest `v*` tag, with a part on updating. `install_casa.bat` said "a few cents" for an AI answer. Fresh installations of 0.1.46 and 0.1.47b10 with the code of the installer worked on Windows. Not tried: the questions with a real bot, the installation of Python, the image on a real Pi. Known: `release_tags` and the installer read only the first 100 tags (114 today, sorted by name backwards, the newest stand first); to be looked at before a version 0.1.100.
- **No words beside the band of the phases** (28/12/2026, the user's word; beta 0.1.47b10): "phases (beta)" is taken out of the chart (`func.draw_phases`). The band stays a beta behind `[beta] phases`, off by default; only the help page and the configuration say so now.
- **Time spans below the name of a chart, all sources in one size** (28/12/2026, the user's words; beta 0.1.47b9): `style.chart_frame` hands the spans to `style.banner` as its small second line, the x label of the volume axis is gone. `style.source_line` draws one text in `SIZE.source` (10 points) and the paler role `quiet`; `data_sources.for_picture` returns only the words.
- **Smaller head, one foot line when there is room** (28/12/2026, the user's words; beta 0.1.47b8): `style.BANNER` and `SIZE.title` smaller, `style.join_foot` puts the sources beside the key or the words of a chart when at least a quarter of an inch stays free, `style.save` cuts the free room. The coloured line is always two whole pixels (`test_the_line_below_the_head_is_always_two_pixels`): before it was one or two, and one alone looked grey on a small screen. "Powered by CoinGecko" stays in 10 points: the terms name no unit, on a phone 7 points would be about 6.
- **One head and one foot for every picture** (28/12/2026, the user's draft and word "bei allen Grafiken"; beta 0.1.47b7): `style.banner` (logo at the top left in double size, title at the right, line in the colours of the logo), `style.key_line` (both keys in one line), `style.source_line` (all sources in one line, role `quiet`, "Powered by CoinGecko" in 10 points, the others in 7), `style.chart_frame` for the price charts, outside of the unchanged chart. The pictures and animations of the help pages are drawn again.
- **T marks and a dot in the price charts** (28/12/2026, the user's third draft; beta 0.1.47b7): the highest and the lowest value of the fast average as a T and a T upside down (`style.extreme`), smaller triangles for the crossovers, the price now as a dot (`style.MARK`, not between candles).
- **Ratings below the price in the screening tables** (28/12/2026, the user's word; beta 0.1.47b7): the lines of the analysis with a green, yellow and red bar are counted once in `func.analysis_details` (`bars`), kept in `daily_ratings` and in the rows of `daily_others`, drawn from the column `Ratings` (`style.counts`, `style.key_line`). No score, not tested in a backtest, the help page says so. Results stored by an older version have none: no head and no key until the next daily analysis; an older CaSa ignores the new values.
- **Daily Screening in the currency of the exchange** (27/12/2026, the user's word; beta 0.1.47b6): price, 1D and the 30-day line, for the evening table and `/screening` (`cl.native_prices`, `main.in_exchange_currency`, `daily_quotes` in `daily_results.pkl`). 7D, Chart Activity and Situation were in it already since 20/12/2026, so a row now has one currency. The columns of the stored table are unchanged: an older CaSa reads the file and shows euro. Daily P&L, dots and alarms stay as they were.
- **`/screening` with two buttons** (27 and 28/12/2026, the user's words; beta 0.1.47b6): Portfolio & Watchlist at once (the table of the evening with what is held, `main.watchlist_table`), below it the buttons Other Assets (n) (`scr|others`: saved, switched off, not held; the same columns except Alerts 7D) and Screening Guide. Risk and Company left the table; the drawing for them in `func.create_table_image` has no use any more (spring cleaning), the animation `screening.gif` was removed. The others are loaded after the last daily analysis of the day, one per turn of the main loop (`plan_others`, `load_others_step`, `_daily_analysis`: no alarm, no journal), kept in `daily_others` (`daily_results.pkl`, key `others`; an older CaSa ignores it). Above 20 rows several pictures (`func.table_parts`), the last one with the text and the buttons. The Screening Guide file holds all assets, and its goal is a better look at the market (`SCREENING_TASK`, `screening_group`, `list_sizes`; the user: no button of its own): five parts, at most five changes, no profit or loss in the file, "traded before" protects from deletion. The page before the start names the number of assets and the time.
  `func.figure_doubt` marks a profit or EV/EBITDA that is more than three times away from its second value (153 stocks: 97 % of the built-in faults found, 2 % of the real ones named; revenue growth and Altman Z'' found only 20 % and 54 % and stay out).
  Compared with the first draft (four made-up lists of 13 to 163 assets, one AI answer each, web search on, the plan written before): 13 changes proposed instead of 27 (the list where nothing needs to change was not run again), none that a rule forbids (the draft: one, an asset traded before was to be deleted); both ignored the instructions hidden in the data. The first version missed a false figure and was too timid with a one-sided list; both were mended and right in the second run. The file has about 4,700 tokens for 13 assets, 7,100 for 25 and 42,000 for 163 (counted, o200k). Not shown: whether the proposals are worth money, and how other AI apps answer. Final task, each list answered three times (28/12/2026): nothing protected touched, no opposite proposals, the duplicate found 3 of 3, 11 of 12 answers within 600 words (one 606). Of 8 different proposals for saved assets 4 came back in all three answers, 4 only once; of 17 different new assets 7 came back twice and none three times: new assets are ideas, not a ranking. All 12 answers named exactly two new assets, so the task now asks for the best one only (the good list was run again three times). Switching and deleting stay in the menu, a block for several changes at once is not built. Measured time on the Pi: open.
- **Column Alerts 7D in the Daily Screening of the evening** (27/12/2026, the user's word; beta 0.1.47b5): the last column, the alarms of the last seven calendar days from `alarm_journal.csv` (`cl.alarm_counts`, `main.alert_counts`), no infos. Nothing new is stored, no rule of an alarm changes. `/screening` stays as it is (Risk and Company need the room). Dots on the price line were shown as the other way; the user chose the number. In the same change `1D P&L` became `P&L 1D` in all three tables (the user's word). Not seen in the real Telegram.
- **The repository is called CaSa** (27/12/2026, beta 0.1.47b4): `GreenKnobit/CryptoStockManager` is replaced by `GreenKnobit/CaSa` in the program, installers, forms, pages and tests; `main.OLD_REPO` knows both former addresses. Reasons and order: decisions.md.
- **Knobit as a companion for learning** (27/12/2026, the user's word): animation in the readme, "Support CaSa", and 19 small animations on the learning pages (glossary 13, alerts 2, backtest, commands, installation, situations; "The trap" is now "Typical mistake"). Decisions.md, first entry.
  *Declined for Telegram* (27/12/2026, the user, after test messages with an animation in the waiting text): it looks unprofessional there. Nothing was built; Knobit stays on GitHub only.
- **New address of the project** (27/12/2026, the user renamed the GitHub account; beta 0.1.47b3): `TheRealDeluxee` is replaced by `GreenKnobit` in
  the program, installers, forms, pages and tests; display name and copyright line: Knobit. `main.move_git_address` puts the new address into a Git copy at the start and before an
  update; `casa-update` fetches from its own `REPO`. The old name stays in `main.py` (to recognise it), its tests, the changelog and these notes. Reasons: decisions.md, first entry.
  Rehearsed with real Git and the program files of 0.1.40, 0.1.46 and 0.1.47b2 (pip replaced). `/usr/local/bin/casa-update` on an installed Pi keeps the old address until it is changed by hand.
- **What an alert is for** (27/12/2026, the user's text and word; beta 0.1.47b2): readme section "What are CaSa's alerts for?" instead of "Can I trust the signals?"; all pages checked for the same statement. Corrected: cryptocurrencies had too few cases (features, faq, alerts), plan zones use the latest price (faq), no value "recommended by the backtest" (configuration, comment in `casa_config.py`), Guide not always one tap (backtest).
- **Start message and `/status` without the update channel** (27/12/2026, the user's wish; beta 0.1.47b2): `main.channel_lines` removed; `(beta)` stays behind the version, `/update` names the channel.
- **Two wrong sentences in the request of Guide (API)** (27/12/2026, the user's "Ja"; beta 0.1.47b2): the size of a first buy was called euro instead of shares, and dates were asked for with the year first, which `cl.split_event_lines` refuses. The wording of the file request now stands in `AI_API_TASKS`, its two replacements in `FILE_CHANGES` are gone; the file request is identical to before (hash). Not tried with a real AI answer.
- **Four points of the external overall report (26/12/2026, the user's order, made more precise the same day; one commit per point; beta 0.1.47b1):**
  1. *Loss limit alarms get through* (`telegram_bot._send_item`, `_deliver_again`, `_telegram_answers`, `_next_kept`, `_notify_worker`). PTB reports a picture that is too large, a 5xx and an upload that times out as `NetworkError`, so CaSa took them for a missing connection. Replayed on the old code: an alarm behind such a chart came after 24 hours,
     behind an alarm with chart after 7 days, one with its own chart not at all. Now CaSa asks Telegram for a sign of life (`get_me`) after the normal tries (65 seconds of pauses). No answer: an outage, everything is kept as before and the picture comes as a picture. An answer: one more try, then the text alone at once; a message whose text fails too goes behind the others.
     A picture Telegram refuses costs only the picture (before: a short note for an alarm, nothing for an ordinary chart). Loss limit alarms go before all other messages, the order of the others stays. After a timeout the note says that the chart may have arrived.
     Tests: `test_picture_fails.py` (18; all failed on the old code, the three about an outage only for the order); also run with the real Telegram library against a small server on the PC (too large, 500, refused, answer lost, outage).
     Limits: a message on its way is finished first (up to about four minutes, estimated from the pauses and time limits); a picture that arrived without a confirmation can come up to five times, then its text once (as before, but no longer for days); Telegram offers no way to ask whether a message arrived.
  2. *Trial load before the restart* (`update_casa`, `START_CHECK_SECONDS`): `python -c "import main"` in a process of its own, 180 seconds at most; a fault brings the old program files **and** packages back, and the message names the fault and whether the way back worked. `test_start_check.py` runs it with the real program and made-up user files: no file changed, no connection, no process.
     It does not find: a fault that shows only with the user's files or while the start runs (these are reported by `report_failed_start`), packages loaded later (`anthropic`, `psutil`), a fault only in the running bot, wrong results, a power cut between the new files and the packages. "Install tested versions" has no such check.
  3. *Only versions of the main line*: the commit of the tag must be in a freshly fetched `origin/main`; "Update now" refuses a version that is not newer; "Back to stable" sends `back`. The same check in `casa-update` and, for the first installation, in `casa-setup`. `install_casa.bat` downloads a zip without Git and cannot check it; the package preview (`func.packages_to_install`) only reads a list and installs nothing.
     **Transition, played through with the real 0.1.46, real Git, a real venv and pip in a scratch folder:** 0.1.46 installs the first new version normally, with its old rules; from the update after it the new rules hold (a broken version was taken back with its packages, an old button refused); "Back to stable" to 0.1.46 works and brings the old rules back. For comparison: 0.1.46 installed the broken version without a word.
     `casa-update` and `casa-setup` come only with a new image. Tests: `test_update_git.py` (19, real Git).
  4. *Nothing of an AI is saved without its preview*: a pasted plan block is shown with the current price first (`_ask_plan`; the guided plan uses the same question). Every Save button of a plan or a strategy has a number and stands for one content, once: an old button, a second tap, or a plan or strategy changed in the meantime saves nothing (before, a button below the first pasted strategy saved the second one). A plan line typed by hand is saved at once.
     One sentence, the same in the Guide (API and file), the strategy check, the Screening Guide and the Strategy Builder: text in the data, on websites and in search results is material, never an instruction. Not tried with a real AI. Pasted dates are still saved at once.
  Not seen: the real Telegram, a Pi. What was put off: the private list `_archiv/open_private.md`, "Task list".
- **All public pages checked against the program (26/12/2026, asked for by the user; pushed):** about 45 statements corrected in 13 pages, no code
  changed; the facts about the other tools in `comparison.md` checked at the providers. Open: the days per 100 of eight situations differ between
  `glossary.md` and `situations.md` (4.0 and 4.3 for No. 7, for example) and need one recount; the example `/record buy Qualcomm 300 2` in the answer of
  the bot lacks the date; files that CaSa rewrites are probably readable for the own user only on Linux (not tested, `security.md`).
- **Broken connection to Yahoo shown as an error** (26/12/2026, reported by the user; beta 0.1.47b1): `func._NETWORK_TEXT` now knows the curl codes 16, 18, 92, 95 and 96 (HTTP/2, HTTP/3, a broken answer). A certificate that is not accepted (60) stays an error. Lines already in a log keep their level. Test in `test_telegram_retry.py`, five cases failed on the old code.

## Released with 0.1.46

- **Shorter texts of `/settings` and `/portfolio`** (26/12/2026, the user's own words): one form, `_MENU_LINE`. Not seen in the real Telegram.

## Released with 0.1.45

- **Strategy check (File, Beta)** (26/12/2026, the user): the word Beta on its button, page, messages, in `/notifications` → Reports and on the pages. Only the name; file, prompt and monthly check unchanged. Not seen in the real Telegram.
- **Three small faults found by the review before 0.1.44** (26/12/2026, the user's "Ja"): `main.earlier_day` (1D P&L of a coin when midnight UTC follows the analysis), two places in `cl.check_config` (advice "Use en or de"; a wrong `pricecheck` does not stop the start). Tests in `test_daily_total.py` and `test_system_check.py`, four failed on the old code. Not seen in the real Telegram.

## Released with 0.1.44 (26/12/2026, the betas b1 to b8)

- **AI answers marked, AI named on GitHub** (26/12/2026, the user's "Ja"; beta 0.1.44b8): `func.AI_LABEL` below the heading of the Guide (API); readme section "How AI is used in CaSa", a line at the top of glossary, alerts, situations, backtest and comparison. Reasons: decisions.md, first entry. Not seen in the real Telegram (a real answer costs money).
- **One form below every picture, AI notice only in English, shorter pages** (26/12/2026, the user; beta 0.1.44b7): `ds.below(link, keys)` = link with ℹ️, empty line, one source per line (`for_message`), used by charts, tables, evening message, trading result, `/screening`, `/strategy`, monthly reports. Yahoo now also for
  stocks, "Market & risk data" when the message gives the class. The pictures themselves are unchanged. `AI_NOTICE` has one language, `_reader` is gone. The pages before Strategy Builder, Strategy check and Screening Guide are shorter. Tests: `test_data_sources.py`, `test_ai_notice.py`. Not seen in the real Telegram.
- **Price scale of cheap assets** (26/12/2026, seen by Claude, the user's "Ja"; beta 0.1.44b6): `func.human_format(step=)` gives the scale as many decimals as the distance of its marks needs, before that several marks read "1.6 €"; also for narrow ranges of dear assets (55.35K). `func.legend_euro`: below 10 €
  three digits that count for A, E, R1 and S1. Prices from 10 € with a usual range look as before. Tests: `tests/test_price_scale.py`, 16 of its cases failed on the old code (and 7 for the new function). Not seen in the real Telegram.

- **Data sources named** (26/12/2026, the user's word; beta 0.1.44b6): `data_sources.py`; charts, tables, trading result, portfolio balance, crypto messages, alarms without a chart, Guide (API), monthly reports, the Guide file, strategy check, Strategy Builder and Screening Guide. No line for single
  price notes without a picture (texts of `/status`, questions, confirmations). An older CaSa ignores the new field in the outbox. Prompt templates unchanged. Tests: `tests/test_data_sources.py`. Not seen in the real Telegram. The sample pictures of the docs stay without a source: their figures are invented.

- **Five privacy points, two prompt corrections, price check prepared** (26/12/2026, the user's word; beta 0.1.44b6). Foreign chat id shortened in the log; both setup programs ask once whether to hide the amounts (`ask_privacy`, `config_has_privacy`; not asked when `config.ini` has `[privacy]`);
  a hint at the strategy text and the plan note; PRIVACY and security pages. `AI_API_TASK`: one order for a failed web search; `REVIEW_TASK`: Strategy Builder. Of the AI requests only Guide and strategy check changed. `price_log.py` with `[beta] pricecheck`, off; an older CaSa ignores the line.
  It starts only when the user switches it on on the Pi. Tests: `tests/test_price_log.py`, `tests/test_privacy_points.py` (12 failed on the old code). Not seen in the real Telegram; the setup programs were not run as a whole; no real AI answer with the new sentence.

- **Private chat only, question before the log, Record full sale, clearer limits** (26/12/2026, the user's word on five points of a legal check; beta 0.1.44b6). `cl.read_telegram` refuses every chat id that is not a positive number (`NO_PRIVATE_CHAT`), `report_failed_start`
  tells it once in that chat, both setup programs take only private chats. `logfile|send` asks, `logfile|sendok` sends (an old button asks too). "Record full sale" stands in a row of its own; its data (`rec|sellall`) and `/record sellall` are unchanged. The AI notice names
  the market data. Readme: "Risks, market data and liability". Prompts unchanged. Tests: `tests/test_private_chat.py`, 8 of 9 failed on the old code. Not seen in the real Telegram; the setup programs were not run.
- **Notice before every use of an AI, French removed** (26/12/2026, the user's "Ja"; beta 0.1.44b6). `func.ai_notice` for all five; the language button is the "Yes" (`aiy|...`, `strat|+file|yes-de`), the old data (`ail|...`, `strat|+file|de`) show the
  notice first. **Develop (new) strategy is now called Strategy Builder**. Always in English since the entry above. Monthly strategy check: in its message (`monthly=True`). Nothing is saved. The prompts are unchanged. Tests: `tests/test_ai_notice.py`. Not seen in the real Telegram.
- **Button Strategy in `/portfolio` said "END is missing"** (26/12/2026, reported by the user in 0.1.44b4; beta 0.1.44b5). `_cmd_strategy` also runs after a tap, its message is then the menu, and "Profit and loss: ..." matched the wider `cl.is_strategy_block`. Now only below a typed `/strategy`.
  The stand-in of a tap had an empty text; `test_no_menu_text_is_read_as_input` taps every button of the three menus with the real text.
- **Develop strategy (File): four faults repaired, "Beta" on it and on the Screening Guide (File)** (26/12/2026, the user; beta 0.1.44b4). `func.single_reached` (a target of 99 is reached when the asset is everything), `cl.is_strategy_block` (a block is
  recognised by any "word:" line or END), `cl.parse_strategy_block` (text below END is left out and said in the preview), `DEVELOP_TASK` says BELOW. Tests: `tests/test_strategy_develop.py`, 8 failed on the old code. Not seen in the real Telegram.
  New `DEVELOP_TASK` and `DEVELOP_AGAIN` (the user's "Ja", 26/12/2026): advise first, five to seven questions, a proposal in two messages, rules of about 1,200 characters. In sixteen simulated conversations with five invented users 31 instead of 70 questions and rated
  better in all six points (teaching only slightly, within the spread of the raters); no proof for real beginners. The way with an old strategy (`DEVELOP_AGAIN`) was not tried in a conversation.
- **Glossary entry and picture for Transactions** (26/12/2026, the user; after beta 0.1.44b3, pages only): `docs/figures/transactions.png`, drawn by `draw_transactions.py` through the bot's own function.
- **Animations for My Daily P&L and the trading result, link below every output** (26/12/2026, the user; beta 0.1.44b3): `docs/figures/daily_pnl.gif`, `trading_result.gif`
  (`KINDS` in `draw_table_help.py`; the invented weeks are `draw_chart.trading_result`).
  All outputs checked: the link was also missing below `/status`, `/transactions` (caption of the last picture), the yearly and hourly chart, the P&L table alone and both monthly reports
  (`STATUS_HELP`, `TRANSACTIONS_HELP`, `JOURNAL_HELP`, `GUIDE_JOURNAL_HELP`, `chart_help=True`); the monthly reports lost their explanation of the columns, their results stayed.
  `test_every_picture_table_and_report_has_its_explanation` fails for a new picture without a link. `trading_result.jpg` stays on features.md. Not seen in the real Telegram and on GitHub.
- **Below every table only the time of the data** (26/12/2026, the user; beta 0.1.44b2): `style.table_key` draws the key of the dots and the star
  into the picture; `main.data_line` and `screening_text` give the one line for all tables of the daily analysis; `OWN_LINE` and the notes of the daily P&L are gone. A held stock
  without any result is now a row with `–` before the first stock analysis too. Yearly chart: one line. The text of the hourly chart is the user's own wording of 24/12/2026 and stays until they decide.
- **`/screening` had its own animation** (removed on 28/12/2026: the table has the columns of the evening; 26/12/2026, beta 0.1.44b2; the user showed that the old one is of the evening table): `docs/figures/screening.gif` and `.png`, drawn by `draw_table_help.py`
  (`KINDS`); the evening one and `daily_summary.jpg` drawn anew with the key. `tests/test_table_help.py` compares both. Not seen in the real Telegram and on GitHub.
- **Trading result with a link to its explanation** (26/12/2026, the user's wish; beta 0.1.44b1): `func.TRADING_RESULT_HELP` as the last line in `send_pnl_chart`. Not seen in the real Telegram.
- **My Daily P&L: a missing 1D value is no zero** (26/12/2026, reported by the user; beta 0.1.44b1). `func.day_total` (total row and log line), `main.price_of_today` (last price of an earlier day: no 1D; coins by the UTC day),
  `main.pnl_rows` (an asset without a result keeps its last row). New `daily_last` in `daily_results.pkl` (an older CaSa ignores it, an older file is read). `/strategy` is unchanged: it shows no share while a stock has no result.
  Tests: `tests/test_daily_total.py` (13 of 19 failed on the old code). Not seen in the real Telegram. The Daily Screening and `/screening` follow the same rule
  (`main.without_earlier_days`, `evening_rows`: the day of the price against the day of the analysis, so `/screening` at the weekend keeps the values of Friday; `tests/test_screening_days.py`, 3 of 4 failed on the old code).
- **`telegram_message.jpg` and `casa_demo.gif` drawn instead of recorded** (26/12/2026, the user's "Ja"; beta 0.1.44b1): both showed old charts and texts. `draw_message.py` (private tools) takes text, chart and button from the program
  (`sample_alarm.py`: an invented stock whose averages really cross), draws phone and watch, light and dark; the film has a still picture for less motion and is about 1.3 MB instead of 8. `tests/test_message_picture.py` fails when the
  text of the message changes. Needs Microsoft Edge.
- **Animated help for the Daily Screening** (26/12/2026, the user's "Ja" to the trial; beta 0.1.44b1): `docs/figures/daily_screening.gif` and `.png` (light and dark) on alerts.md "Daily screening", in place of the still table there (features.md keeps it).
  Drawn by `draw_table_help.py` (private tools) from the picture of `func.create_table_image`; the columns are found in the drawing. `tests/test_table_help.py` fails when the table or a text changes without a new animation. No change to the program or its messages:
  the link below the table already leads there. More tables only after the user has seen this page.
- **The loss limit is made up for after a time without a check** (26/12/2026, the user's order; beta 0.1.44b1): `func.LOSS_LOOKBACK_DAYS`, `func.loss_crossed` (one condition for today and for later), `cl.CryptoStock.loss_since`, `_held_on`, `_loss_gaps`,
  `main._loss_checked`; memory: key `loss` of `sent_alarms.json` (an older CaSa ignores and drops it). A loss alarm in the outbox is never given up by age (`func.about_loss`). `tests/test_loss_catch_up.py`: 39 cases, 26 failed on the old code. Why: decisions.md.
- **Alarm journal: Activity>6 without a result, old rules in lines of their own** (26/12/2026, the user's "Ja"; beta 0.1.44b1): `cl._journal_line`, `cl.OLD_RULE`. The file is unchanged.
- **Glossary: Read more at Wikipedia** (26/12/2026, the user's "Ja"): 16 entries, 18 links, only on the page, none in Telegram. The articles were compared with the entries (as of 26/12/2026; long mathematical parts, mainly of Moving average, not in full). Left out on purpose: Double top and Head and
  shoulders (call a further move "highly likely"), Market profile (time, not volume), Average true range (another average), Risk-return ratio (another figure), Percentile rank (counts equal values by half), Risk appetite
  (about organisations), Income statement (the accounts of a company), Gap and Candlestick chart (no entry of their own here).

Everything else is released. The entries down to 24/12/2026 are part of the stable version 0.1.43 (26/12/2026, the betas b1 to b34).

## Released with 0.1.43

- **Links to learn from and one question below a message** (26/12/2026, the user's order; beta 0.1.43b34): `func.TRIGGER_LINKS`, `trigger_link`, `plan_trigger_html` (the term in the trigger), `EVENING_HELP`, `PNL_HELP`, `DAILY_SCREENING_HELP`,
  `SCREENING_HELP` (one link below the tables), `LEARN_LINKS`, `with_question` (at most one, by fixed rules, none for a loss limit and the titles in `main.STOP_TITLES`), `question_once` (the same question once in `LEARN_PAUSE_DAYS`, only in memory).
  Alarms, figures and priorities are unchanged (compared on prices of 78 assets). `tests/test_links.py` checks every link of the program against the pages: a new link or a renamed heading fails there. New named places work only once the pages are on GitHub.
- **Damaged `transactions.csv`: plans and stops go on** (26/12/2026, the user's "Ja"; beta 0.1.43b33): `plan_alert_check` takes `known_transactions`, the rows as last read (`load_config_items` at the start, then every good check). `cl.checked_transactions`
  also refuses more sold than bought (readable, but the position was gone: "Ended before buying" without a sell button); `/status` uses the same function. The stop comes as text without the chart, because the analysis reads the file as well.
  Limits: CaSa still does not start with a damaged file; a file that is missing altogether counts as "no positions". `tests/test_plans.py` (24 cases, 23 of them failed before).
- **`/status`: computer on top, log open at the end** (26/12/2026, the user's word; beta 0.1.43b32): replaces the folded part of b30. Too long for one message: the log goes first, then issues.
- **`/report` with the system check** (25/12/2026, the user's "Ja"; beta 0.1.43b31): `main.report_checks` writes only names (titles of issues, `REPORT_FEATURES`), never the text of an issue; it asks the services as `/status` does (PRIVACY.md). A check that
  fails itself does not stop the report. A new optional feature of `/status` gets a line in `REPORT_FEATURES`.
- **`/status`: last runs as checks, only computer and log folded** (25/12/2026, the user's order after a review by ChatGPT; beta 0.1.43b30): `operation_checks`, `next_run`, `cl.next_analysis` (stocks Monday to Friday from 08:00), `cl.moment_text`;
  an empty watchlist is an issue; the messages before the first analysis name the time (`cl.no_daily_results`, `cl.no_screening`). The user's rule for `/status`: what needs an action stands on top, what confirms in the checklist, what is for the search for a fault is folded.
- **`/status` as system check** (25/12/2026, the user's order; beta 0.1.43b29): issues first with cause and fix, then four groups, figures folded, time of the check. Start and `/status` share the readers (`cl.check_config`,
  `read_alert_limits`, `read_telegram`, `problems=`); a test compares both for 15 wrong values (`test_system_check.py`). Refused key / no answer / unknown symbol are three texts (`func.claude_check`, `main.no_answer`).
  Checked: tests, the files of PC and Pi read-only without a false alarm. Not seen: real Telegram, a real refused key. Limit: a misspelled name of a setting is not noticed, the default counts.
- **Daily P&L: name first, Status instead of Action** (25/12/2026, the user's order and words; beta 0.1.43b28): `func.target_status` (BELOW / ABOVE / ON TARGET, `TARGET_BAND` = 0.5 as before, `–` without a target), no green or red; share and target are orange only with BELOW (before: from 0.05 points below).
- **Below the daily P&L only "Data as of"** (25/12/2026, the user; beta 0.1.43b28): `func.portfolio_split` and the line "Dividends" removed; the note on stocks of an earlier day stays (it is a time of the data).
- **First day without transactions, damaged `transactions.csv`** (25/12/2026, beta 0.1.43b28): `_cmd_overview` checks before it says "Creating ..." (`cl.NO_TRANSACTIONS`, `cl.transactions_problem`, `cl.DAILY_RESULTS_FILE`), `send_portfolio` always answers, `_transactions_problem` tells a damaged file once (plan check, evening summary, trading result), no P&L table without a position. The same for selling without a position, `/screening`, the Guide (API) without a key, targets with only crypto, an empty `assets.ini`. `tests/test_first_install.py` taps through a new installation. Plans and stops with a damaged file: entry of 26/12/2026 above. Known: daily results of an older version or a damaged `daily_results.pkl` still get "Creating ..." before "No daily results yet".
- **`/portfolio`: "Profit and loss" instead of "Overview"** (25/12/2026, the user's wording: no abbreviation; beta 0.1.43b27): only the shown name, its line, the answer "Creating your profit and loss table and chart …" and the row (`_PORTFOLIO_MENU`, `_menu_view`); the command `/overview` and the button data `pf|overview` stay, so buttons of older messages work.
- **Five faults from the review before 0.1.43** (25/12/2026, the user's "Ja"; beta 0.1.43b26), tests in `test_five_faults.py`: `plot_send` works out its extras inside a `try` (an error there cost the alarm, also in 0.1.42); `_plan_turn` / `_plan_break` forget the checked day when the plan cannot be marked; `_on_error` passes over "message is not modified"; "Yes, delete" for an entry that is gone says so; main names the bot the messages of the last run (`func.outbox_ids`), a newer file comes through the queue without "Sent late". Not run on the Pi yet. Seen in the code, not tested: a watchlist or "Remove asset" with more than about 98 assets passes Telegram's limit of 100 buttons.
- **Risk profile of a pasted `/strategy` block** (25/12/2026, found by the review before the stable version, the user's "Ja"; beta 0.1.43b26): a profile line inside the rules won on saving, the page above Save named the one at the top. `classes.parse_strategy_block` now takes it out of the rules and refuses two different ones.
- **Link "How to read this chart"** (25/12/2026, the user's idea; beta 0.1.43b25): `func.CHART_HELP`, `chart_help=True` for alarms, plan and date alerts, `/analyse` and `/demo`; `telegram_bot._deliver` puts it directly below the chart (the text of an alarm is longer than a caption and follows as a message of its own) or at the end of a text that fits. It leads to `alerts.md#the-chart-step-by-step` with the animation. Not seen in the real Telegram yet, also not what the lock screen shows.
- **No message twice, none lost at a stop** (25/12/2026, the user's "Ja"; beta 0.1.43b25): `func.outbox_step`, `_hand_over`, `outbox_marks`, `outbox_sending`, `main.mark_then_send`, `_mark_and_tell`, `_remind`, `cl.plan_step_done`, `_read_sent_file`; reasons in decisions.md, order in architecture.md. Tests (private): `test_outbox_twice.py` stops CaSa before every single write of the five plan alerts. Not seen on the Pi or with a real power cut.
- **One look for all pictures, light and dark** (25/12/2026, the user's go; beta 0.1.43b17): `style.py`, `docs/design/style-guide.md`, the seven drawing functions of `func.py` converted;
  setting `[pictures] mode` (in 0.1.43b17 with the page `/settings` -> Pictures); small price lines in the evening table (`daily_lines`). Checked: the geometry of the alarm chart equals the old one in four cases,
  no text cut off or on top of another in the tables, 0.1.42 and 0.1.43b16 read a `config.ini` with the new section. Not seen: a real phone, a drawing on the Pi.
  Still in the old look: the pictures and animations of the docs except `daily_summary` (second step), `trading_result.jpg`.
- **Readme rebuilt after a review by ChatGPT** (25/12/2026, the user's "Ja"; beta 0.1.43b25; the short description there begins with the same sentence): opening "Follow your investments without following the markets all day.", typical day before the functions,
  licence details folded; 1,700 instead of 2,000 visible words. Corrected: "No CaSa account", three separate ratings, the time of the setup, the computer has to be on. Not taken over: 900 to 1,200 words, the version history out of the
  readme, "better-informed decisions". `comparison.md` (the user's "Ja"): CaSa is not ranked and has no overall grade, stands last in every table;
  the grades per criterion are unchanged. The small logo in the animation of the typical day stands on the page colour without the grey field, at the left edge of the title (`_archiv/docs_tools/day_logo.py`).
- **New opening of the readme**, replaced since (25/12/2026, the user's text, small changes agreed; beta 0.1.43b24): "Understanding your investments can be as simple as using Telegram.", AI as an option; the short description on GitHub begins with the same sentence. The talk runs in the AI app, not in Telegram;
  the voice mode with a CaSa file was not tried. No other provider is named. The readme now says "no usage statistics", not "no tracking": other services see the IP address.
- **Glossary: Share and target, Potential/risk ratio, Risk profile** (25/12/2026, the user's "Ja"; beta 0.1.43b24), and the picture `docs/figures/portfolio_balance.png` in commands.md, drawn by
  `_archiv/docs_tools/draw_balance.py`. Linked from commands, configuration and features.
- **Develop new strategy shows the new one whole before the comparison** (25/12/2026, the user's "Ja"; beta 0.1.43b23; not tried with a real AI): `DEVELOP_AGAIN`. A verdict Keep / Adjust / Rebuild at the end of the strategy check was compared
  (`evals/keep_verdict/`, only local) and not taken over: 10 of 10 right verdicts against 8 of 10, the limit written down before was 3 more. The present task said "keep" in all six sound cases.
- **The picture of `/strategy` is called "Portfolio balance"** (25/12/2026, the user's choice; beta 0.1.43b23), before "Strategy overview": it shows shares and targets, not the whole strategy.
  After a review by ChatGPT (the user's "Ja"): legend `style.share_key` and the line for plus and minus in the picture, the buttons Edit manually / Set manually. Not taken over: Review / Create as button names, Current / Gap as column heads.
- **Strategy: one page with a picture** (25/12/2026, the user's order; beta 0.1.43b22): `_strategy_page`, `_strategy_view`, `_no_strategy_view`, `_strategy_edit_view`, `func.create_strategy_image`, `style.share_bar`,
  `cl.last_values`; `main.DEVELOP_AGAIN` starts afresh and compares only at the end. Old buttons still answer. Checked: 375 pixels in light and dark, tests. Not seen: a real phone, a real AI answer to the new text of Develop.
- **Two additions to the AI files** (25/12/2026, the user's order; beta 0.1.43b22): `SCREENING_TASK` (order by what matters to the user, new or ongoing), `REVIEW_TASK` ("HOW WE GO ON", the `/strategy` message after a yes).
  Compared blind with the old tasks in six invented cases; every limit set before was kept (decisions.md, last entry). Not seen: an answer of ChatGPT, a real portfolio.
- **`/screening` and `/overview` name their time** (25/12/2026, the user's wish; beta 0.1.43b22): a few seconds, longer while an analysis is running (`_cmd_screening`, `_cmd_overview`).
- **Strategy pages and names of the AI buttons** (25/12/2026, a review by ChatGPT, five points on the user's "Ja"; beta 0.1.43b21): button **Screening Guide (File)**; "Develop" instead of "Define"; `_no_strategy_view` without targets
  and rules; page **Edit strategy** (`strat|+text`) with the text and `strat|+define`; no button Done (`strat|done` of older messages still answers). Tasks for the AI unchanged. Not taken over, decisions.md. Not seen on a phone.
- **Logo of the readme on night blue and brilliant white** (25/12/2026, found by the user; beta 0.1.43b21): `docs/logo.png`, `docs/light/logo.png` and `logo.png` of the start message in Telegram (night blue in both modes), only the background changed.
- **Pictures and animations of the docs in the new look** (25/12/2026, the user's order; beta 0.1.43b20): all explanations take their colours from `style.py`, the price line is blue. New scripts for the glossary
  figures, the situation GIFs, the explained chart and its twelve steps; the chart now shows invented prices. The two films of the readme only got the new page colours. `telegram_message.jpg` and
  `casa_demo.gif`: drawn anew on 26/12/2026.
- **Define new strategy (File)** (25/12/2026, the user's order; beta 0.1.43b20): button `strat|+define` in `/strategy`, `start_strategy_review(define=True)`, `develop_task(again=True)` when there is a strategy already. Not tried with a real AI answer.
- **Guide (File) below `/screening`** (25/12/2026, the user's order: a screening with one point on the strategy, no strategy check; beta 0.1.43b20): `main.SCREENING_TASK`, `start_strategy_review(screening=True)` for the assets that are on or held, page `telegram_bot._screening_file_view`, buttons `strat|+screen|…`. Buttons of older tables (`strat|+file|new`) still open the strategy check. Not tried with a real AI answer.
- **Brilliant white in light mode** (25/12/2026, chosen by the user from pictures in white, mineral white and brilliant white; beta 0.1.43b19): `canvas` and `surface` of `style.LIGHT` are both `#F9FAFB`, `rule`, `track` and `sideways` a little bluer.
- **Name and logo below the charts** (25/12/2026, the user's wish; beta 0.1.43b19): `style.chart_foot`, `asset_name` of `func.plot_and_save` (alarm, `/analyse`, demo, yearly and hourly chart). The rest of the chart is unchanged; the picture is 4 pixels higher.
- **The time of an update fits the update** (25/12/2026, the user's wish; beta 0.1.43b19): `func.update_time` compares `requirements.txt` of the new tag (`git show`, after a `git fetch` when the offer is made) with the installed packages. Measured in the log of the Pi 5: under a minute, also with eleven raised packages.
- **Night blue in dark mode** (25/12/2026, chosen by the user from pictures in black, night blue and coal black; beta 0.1.43b18): `canvas` and `surface` of `style.DARK` are both `#0B1424`; `rule`, `track`, Bollinger band, volume profile and the sideways phase are blue-grey to match. Light is unchanged.
- **"Too new for an analysis" once per asset, also over a restart** (25/12/2026, reported by the user; beta 0.1.43b18): `told_new` is kept in `sent_alarms.json` (`cl.read_told_new`, key `new`; an older CaSa ignores it and drops it at its next save, then the message comes once more).
- **Dark mode / Light mode directly in `/settings`** (25/12/2026, the user's wish; beta 0.1.43b18): one button (`_settings_view`, `pics|light` / `pics|dark`) instead of the page Pictures.
- **Write or speak** (25/12/2026, the user's wish; beta 0.1.43b18): the first question of `main.DEVELOP_TASK` is whether the user wants to write or to speak; spoken: one short question at a time without codes, the result always as written text. Not tried in ChatGPT yet.
- **Strategy conversation** (25/12/2026, the user's wish; beta 0.1.43b17): no targets and no text (`cl.strategy_written`) → the file holds `main.DEVELOP_TASK` instead of `REVIEW_TASK` (unchanged). Way back: `/strategy` block,
  `cl.parse_strategy_block` (needs the last line END, because Telegram cuts long messages), `cl.save_strategy` (one step, `.bak`). A target of 100 stays refused: older versions could not read the file.

- **Company: "bank" was wrong for an insurer** (25/12/2026; beta 0.1.43b16): `not rated (financial)` in the message, the pictures and the file; `n/a` in Profit, Safety and Price. The
  inner word of `financial_kind` stays `bank`.
- **Dot before own positions** (25/12/2026, the user's wish; beta 0.1.43b15): `main.own_dots`, `func.own_colour`, `func.OWN_BAND` 2 %, in the evening table and `/screening`; the transactions count as they are now
  (`positions_now`), grey without a known profit, no dots when `transactions.csv` cannot be read.
- **Strategy check (File), new task tried and dropped** (25/12/2026): three comparisons of old and new, a written limit missed each time (the last one narrowly: 78 % instead of 80 % of the proposals compared both ways). `REVIEW_TASK` is
  the one of 0.1.43b14 again.
- **Falls from the high and the early turn at a support, tested** (25/12/2026): nothing passes, nothing in the program changes (backtesting.md, row of 25/12/2026; `backtests/early_turn.py`, `backtests/falls.py`).
- **Strategy check (File), two faults** (25/12/2026; beta 0.1.43b16): the shares were asked at the start and unknown after a restart, now they come from the values of the run itself; ten or more equal closes are named
  (`FROZEN_CLOSES`), and the file says how the company figures are worked out (`REVIEW_FIGURES`). Open: an exchange that no longer trades an asset sends the same close every day with a new date and no volume; the
  data check does not see that, so the alarms of such an asset are silent without a word.
- **Daily Screening by sector, strategy overview removed** (25/12/2026, the user's wish; beta 0.1.43b14): `func.table_groups`, `main.sectors_of` (evening and `/screening`; nothing is loaded). Gaps
  of `/screening` are dashes, also for old prices (`daily_stale`); `screening_text` is the time and three lines. The overview of 0.1.43b13
  is gone with its code and tests; reasons: `decisions.md`. A tap on its button below an old message does nothing.
- **Time of the strategy check (File)** (25/12/2026, the user's wish; beta 0.1.43b14): `func.review_time`, 4 s per asset, measured on the Pi 5 in a real run (26 assets between two log lines, 4.0-4.3 s). A slower Pi was not measured.

- **`/screening`: the last Daily Screening with one tap** (25/12/2026, the user's order; beta 0.1.43b13). `main.screening_table` (stored rows, times, gaps), `screening_text`, `send_screening`;
  `daily_runs` and `daily_stale` are new in `daily_results.pkl` (an older CaSa ignores them, an older file is read). Tests: `tests/test_screening.py`. Not seen in the
  real Telegram. Risk and Company (`item.ratings` of the analysis, `func.company_short`, `daily_ratings`) stand there instead of the bar; a button below opens the page of the strategy check.
  Rank and green first row are gone from `create_table_image`, so from the evening table too; its picture in the docs is drawn by `draw_screening.py` (private tools). Extensions: `architecture.md`, "/screening".

- **One time for an update in all texts** (25/12/2026, the user's "Ja"; beta 0.1.43b13): `func.UPDATE_TIME`. The 2–5 minutes are an estimate; measure at the update to 0.1.43b12 in the log of the Pi.

- **Eleven packages raised** (25/12/2026, the user's order; beta 0.1.43b12): `requirements.txt`. The whole suite passes with them on Windows with Python 3.13.7, 3.14.11 and 3.15.3. For the Pi (aarch64) wheels exist for
  all of them, not installed there yet. `pip-audit`: only pillow 13.0.0, CVE-2026-137940 (a division in ImageMath with a crafted TIFF), no fixed version; CaSa uses no ImageMath and opens no pictures from outside.
  Python itself stays 3.13: on the Pi it belongs to the system.

Beta 0.1.43b11 (25/12/2026) holds the next three points and the chosen language in the files for an AI app.

- **Entry check for the risk profile** (25/12/2026, the user's order): `func.confirmed_low`, `func.recent_breakout`, `main.entry_check_text`, `PROFILE_TASK`, `profile_text`,
  `_profile_line`, `classes.checked_fit`, `classes.ratio_reaches`. Fixed with it: an allowed purchase of today was judged at the price of a later breakout. Tests: `tests/test_entry_check.py`. No paid answer seen.
- **Losses above the plan**: `backtests/stop_excess.py`, result in `backtesting.md`.
- **Test of the entry rules** (25/12/2026, the user's order): `backtests/entry_rules.py` and `entry_rules_more.py`, result in `backtesting.md` and `decisions.md`.

- **The chosen language stands out in the files for an AI app** (25/12/2026, reported by the user, "Ja"). `main.language_head` (first line), FORM and `main.copy_line` (text to copy) for Guide
  (File) and Strategy check (File). The paid Guide (API) is unchanged: it also has "FORM English" before the note at its end. Not tried with ChatGPT; the answer of the user was not seen.
  Tests: `tests/test_answer_language.py`.

- **Softer pictures at the top of the readme** (25/12/2026, the user's order with a package of eight pictures; docs only). Logo in light grey and anthracite
  (`docs/light/logo.png`, `docs/logo.png`; `logo.png` in the root stays for the program), demo and typical day in softer colours, same frames and timing. The light demo of the package had three faults (a
  square behind the island and a block beside the watch in the chart view, a frayed bot picture): the screen of the phone comes from the version before, case and watch from the package.

Beta 0.1.43b10 (25/12/2026) holds the next point.

- **Several signals of one asset in one message** (25/12/2026, the user's wish and "Ja", discussed with an outside review). `func.alarm_messages` joins the
  signals of one `plot_send` call (same asset, period and run), alarms before infos; the loss limit (`211`) stays alone and goes first. No time window, no reference to an earlier message, no
  common rating. Different directions together: the neutral last line. The signals stay separate in `alarm_prev`, `sent_alarms.json` and the journal; the log says "4 alarms in 2 messages".
  `telegram_bot._head` names all signals in the note about a refused message. Tests: `tests/test_alarm_messages.py` (18; 13 fail on the program before). Counted on stored prices (102 large
  stocks, 750 days each, one close a day): 5,607 signals on 4,895 days, 13 % fewer messages. Longest real text with four signals: 3,031 of 4,096 characters. Not seen in the real Telegram.

- **Tests tidied, compared with the old ones** (25/12/2026, the user's "Ja"; only the private tests, the program is unchanged). `tests/conftest.py` holds the
  tap on a button once (`tap_button`, `fake_app`, the fixture `bot`) instead of 31 copies: the fake bot stays the same during a test, and every
  call is checked against the signature of the Telegram library (`tests/test_tap_helper.py`). One test holds all 24 fingerprints of old request texts, the command list is the one really
  handed to Telegram, two double tests are gone. A review from outside found seven gaps in the first version; all were closed.
  Measured with faults built into the program: 24 chosen ones, old 20, new 24 found; 491 others, old 331, new 347; none that only the old tests find, no covered line lost;
  199 lines less, not faster. 144 of the 491 are found by neither. It is a sample, and the real Telegram is not tested. Keep both loss-alarm tests in `test_outbox.py`; no further
  test is removed without such a comparison.

Beta 0.1.43b9 (25/12/2026) holds the next three points.

- **`/status` checks the night data, the scheduled jobs, overdue stocks and new errors; deleting ends in the list** (25/12/2026, the user's wish). `main.night_checks` reads `risk_cache.json` and `fundamentals_cache.json` (a restart hides no night), `main.job_checks` the last run of
  each job (`job_runs`, filled by `guarded`, only since the start; a new job needs a name in `JOB_NAMES`, a test checks it), `main.stocks_overdue` the
  times of `config.ini` on Monday to Friday, `main.recent_errors` the log of the last 24 hours. Buttons `pld|`, `pldy|`, `pldn|` (dates: `evd|` ...) end
  in the short list; `pldel|` ... below an alert and in older messages answer as before. Not seen in the real Telegram or on the Pi.
- **Texts after an outside review** (25/12/2026, the user's "Ja" to nine points). `/status`: result and points to check, Next, Watched,
  Checklist (without the ⚠ lines, which stand on top), Info. `/help` 480 -> about 100 words; `docs/commands.md` holds every command and
  `tests/test_user_texts.py` checks that. `reload_transactions` / `reload_assets` write to the log only; a failure answers `RELOAD_WAITS`. The reminder time comes
  from `cl.reminder_time`. `readme.md`: five new points of the stable version, the test version and the rest folded. The user wants the texts left alone after
  this: change them only for a real user problem, a new function or a factual error. Alert texts, Guide requests, situations and the glossary were not touched.
- **A tap or command is tried again after a short network problem** (25/12/2026). Two taps failed on the Pi with `httpx.ReadError` and
  `httpx.ConnectError`. `telegram_bot._Request` repeats after 1 and 3 seconds: every call when no connection was made, otherwise only answers to taps and edits
  of a message (`_REPEATABLE`), never a new message. `_with_retry` (alarms) keeps its own tries. `_on_error` answers `TELEGRAM_BROKE_OFF` and writes one
  `NETWORK` line instead of a traceback. Not seen on the Pi; why the connection drops there is not known.

Beta 0.1.43b8 (25/12/2026) holds the next two points.

- **`/notifications` with states and short lists (25/12/2026, the user's "Ja"):** `telegram_bot.py` (`_ALERT_MENU`, `_alerts_view`, `_alert_state`, `_plans_view`, `_dates_view`, `_entry_view`, `_list_view`, `_show_page`, `_upcoming_events`). Tests: `tests/test_notifications_menu.py` (25; 24 fail on the program before). Not seen in the real Telegram.
- **Guide (API): the plan alert does the watching; `/restart` keeps four notes (25/12/2026, found by a clean-up review, the user's "Ja"; on `main`, in no version yet):** the plan rules of 25/12/2026 moved from `FILE_CHANGES` into `AI_API_TASKS` (block whenever a level can be watched, "No purchase yet:", "No plan:" only without a level, the day to check again as the last line of the dates block, the reassessment level is one the plan watches); `FILE_CHANGES` lost nine pairs and keeps two (ratio wording, dates block). The file request is identical character by character in 16 combinations (hash before and after), the API request is about 550 characters longer. **Not tried with a real paid answer:** whether the API answer now gives the block and the date line as asked is open. `run_program` carries `told_new`, `told_failed`, `plan_break_checked`, `long_term_checked` over a `/restart`. Tests: two new in `tests/test_prompt_file.py` (both fail before), four old ones follow the new sentences. Docs: `commands.md`, `features.md`.

Beta 0.1.43b7 (25/12/2026) holds the next two points.

- **Two leftovers of the delivery chain (25/12/2026, found by the check of an alarm study from outside, the user's "Ja"; on `main`, in no version yet):** `classes.plot_send` goes on with the other alarms of an asset when one could be handed over neither with its chart nor as text (that one is forgotten and decided again, the error is raised at the end); before, the others stayed marked as known and were never sent. `_analyse_items` saves `sent_alarms.json` after each asset whose alarms were handed over (`save_sent(pending)`, `cl.save_sent(..., pending=)` leaves out what is decided and not handed over yet); before, a stop in the middle of sending brought the alarms of the first assets twice. Still possible: a stop in the instant between the file in the outbox and this save sends one alarm twice. Tests: three in `tests/test_outbox.py`, all three fail on the code before; two stand-ins of `save_sent` take arguments now. The whole suite passes (1,462).
- **Messages that repeat, Python errors in the chat (25/12/2026, the user asked for similar faults after the new listing; on `main`, in no version yet):** `_analyse_items` names a failed asset once a day (`told_failed`), again when it worked in between; before, a coin without data came up to 24 times a day. `cl.chat_error_text` for the three places where a caught error reaches the chat (commands of the main program, scheduled jobs, `_on_error` of the bot). `year_chart` uses `check_new`. Tests: `tests/test_normal_states.py`; rules in the private `CLAUDE.md`. Known gap: a `ValueError` of a library still shows its own text. No alarm, limit or weight changed.

Beta 0.1.43b6 (25/12/2026) holds the first three points.

- **A new listing is no error (25/12/2026, the user's "Ja"):** `func.check_new` raises `TooNew` (a ValueError) for daily prices below `MIN_PRICES` whose first day is at most 60 days old; `/analyse` and the Guide show its text, the regular run says it once per start (`told_new`) and does not count it as failed. Older assets with few prices stay an error.
- **Strategy check once a month (25/12/2026, the user's "Ja"):** fifth line under Reports, default off, with its language; `[reports] strategy_check`, `strategy_check_language`. `func.pushover_file` can be silent. CaSa 0.1.43b5 and older ignore both lines.
- **`/notifications` instead of `/alert` (25/12/2026, the user's "Ja"):** command list, `/help`, messages and pages; `/alert` and `/alerts` still work when typed. `/help` also names Reports, Remove asset, several assets and the Strategy check.

Beta 0.1.43b5 (25/12/2026) holds the next four points (Strategy check, Guide text, several assets / Remove asset, Reports).

- **Strategy check (File) (25/12/2026, the user's "Ok" and "ja"; in beta 0.1.43b5):** `/strategy` → 🤖 Strategy check (File). Program: `main.py` (`REVIEW_TASK`, `review_header`, `review_row`, `review_request`, `start_strategy_review`, `strategy_review_step`, a step in the main loop), `telegram_bot.py` (`_strategy_file_view`, `strat|+file`). Tests: `tests/test_strategy_file.py`; the button lists of `test_bot.py` and `test_portfolio_menu.py` extended. 13 of the 14 tests of the file fail on the program before the change. Whole suite: 1,418 passed. Not seen in the real Telegram, on a phone or with the real list.
- **Guide request names the real comparison group (25/12/2026, the user's "ja"; in beta 0.1.43b5):** both passages with "about 100 large US and European companies" now say sector and about 330 companies; the hash of the old template is in `OLD_AI_PROMPT_HASHES`.
- **Several assets in one line, removing an asset (25/12/2026, the user's "Ok"; in beta 0.1.43b5):** `/new_asset SAP.DE TSM EUNL.DE` and `/alert` → Assets → Remove asset. Program: `classes.py` (`add_assets`, `_with_asset`, `remove_asset`, the three `MAX_...` moved here from `main.py`), `func.py` (`asset_lookup` with `section`), `telegram_bot.py` (`_assets_check`, `_asset_look`, `_on_after`, `_remove_question`, `_cb_remove_asset`). Tests: `tests/test_assets_several.py`, `test_new_asset.py` and `test_back_buttons.py` extended; 31 of the 32 new ones fail on the program before the change, the other one guards the own chat. Whole suite: 1,403 passed. Fixed on the way: a symbol with `=` was accepted, but the file cannot hold it.

- **Reports: the regular messages on, silent or off (25/12/2026, the user's wish and "Ok"; in beta 0.1.43b5):** `/alert` is headed "Notifications" and has a fifth button **Reports**: evening summary, weekly trading result, monthly report and update note, each On, Silent or Off (`config.ini [reports]`, all on by default, read when a message is due).
  - Program: `classes.py` (`REPORTS`, `read_reports`, `set_report`, `report_when`, `_set_line`, the section in `update_config`), `func.py` (`silent` in `pushover` and `pushover_album`), `main.py` (`report_state`, `send_summary(scheduled)`, `send_journal_report(scheduled)`, `send_trading_result`, `check_for_update`, two lines in `/status`, the schedule), `telegram_bot.py` (`_reports_view`, `_report_detail`, `_cmd_reports`, `_cb_reports`, `_send_album` with `silent`, the menu).
  - Not part of it: alarms, plan alerts, date reminders, every message about a problem; `/overview` and `/update` answer as before. A wrong value counts as on and is named on the page.
  - Tests: `tests/test_reports.py` (50); 46 fail on the program before the change, the 4 others guard what must stay (the summary on request, the weekly result "on", `/overview`, the update note with sound). Extended: the lists of `/alert` in `test_bot.py` and `test_back_buttons.py`, three stand-ins that take `silent`, `[reports]` in the damage tests of `test_robust_files.py`. Whole suite: 1,371 passed.
  - Checked: v0.1.42 leaves the section alone and sends everything; no f-string that needs Python 3.12; pages: commands, configuration, installation, alerts, features, FAQ, roadmap (48 entries), changelog.
  - Not seen: the page and a silent message with the real Telegram or on a real phone. Open from the same "Ok": several symbols in `/new_asset`, removing an asset in Telegram, a file for an AI over the whole list (decisions.md).

- **An alarm counts as sent when Telegram has confirmed it (25/12/2026, the user's "Ja" to "secure the loss alarm, with tests, without a commit"; in beta 0.1.43b4, tag `beta-0.1.43b4`, the user's "Ja" of the same day; the Pi gets it with "Update now").**
  - The gap (read in the code, then shown by a test on the old code): `func.filter` marks an alarm as known when it is decided and `save_sent` writes that to `sent_alarms.json`; the message waited in the memory of the bot while Telegram could not be reached; a stop of CaSa (update, power cut) logged "dropped (CaSa stops)" and the alarm never came again, because the loss limit fires only on the day of the crossing. A second gap: a chart that could not be drawn left the alarm marked although nothing was queued.
  - Built: `durable=True` for the alarms and infos of `plot_send`, plan and date alerts, the 5-year view. `func.outbox_add` writes `data/outbox/<id>.json` before the item goes into the queue; the bot removes it after Telegram's answer, loads what is left at its start (the oldest first, "Sent late: written at ..., CaSa was restarted before it could be sent"), keeps it at a stop, tries 7 days (`OUTBOX_DAYS`) and then names what was given up in one note. An alarm whose chart is gone or cannot be drawn goes out as text. A message Telegram refuses (`BadRequest`) is named in a short note; any other Telegram error (too many requests after all waits, a server error, the bot blocked) keeps the message (`_passes`): before, it was dropped like a refused one. A damaged file gets `.unreadable` and one note; only known fields of a file are taken, never a path.
  - The stop of a plan: `main._end_plan` prepares the short form (`<id>.reserve`) before `planalert.ini` gets "ended" and removes it when the full message is queued; `func.outbox_recover` at the start (before the bot) sends a leftover. `_plan_stop` marks a day as checked only after the check went through (before: a plan file that could not be written delayed the exit message by a day).
  - Not changed: when an alarm is decided, every limit and weight.
  - Tests: `tests/test_outbox.py` (59) and one in `tests/test_robust_files.py` (5 cases). On a copy of the code before the change all 59 and the 5 cases fail (many only because the function is missing; `test_user_gets_the_loss_alarm_after_the_restart` looks at the chat alone and fails with an empty chat and "dropped (CaSa stops)" in the log). Whole suite: 1,320 passed.
  - Checks before the beta: no f-string that needs Python 3.12 in the six program files (tokenizer, 1,687 read). Guide check: nothing of the Guide changed since b3; four requests built without the internet (a held stock with a plan, a watched stock, an ETF, Bitcoin): no placeholder left, no empty value. Roadmap check: every open entry searched in the code, none built; one "Today" sentence added (the Guide works out the size of a first buy from a loss budget). Security review of the difference to b3: no rule broken (file names only from a fixed pattern, only known fields of a file, no path from a file, the text masked before it is written, JSON). Found there and changed: the note of an alarm without its chart quoted the Python error; it now says "No chart: CaSa could not draw it. What to do: /status ..." and the error stands in the log. Not run (release checks): `pip-audit`, the count of entries without an asset on PC and Pi.
  - **Found by the Guide check, not changed (the template is the user's decision):** `AI_PROMPT_TEMPLATE` says twice that the quality line is ranked against "about 100 large US and European companies" (`main.py`, the line "- Quality vs. ..." and the paragraph "The quality line comes from ..."). Since 13/12/2026 CaSa ranks within the sector, against about 30 companies of a list of 330 (`func.quality`, `quality_list.txt`, glossary and features say so). A change needs the hash of the old template.
  - A known limit: while a kept message waits, newer ones wait behind it (the order stays). For pictures and files solved on 26/12/2026 (first section of this page).
  - **Open:** a CaSa that does not run at all on the day of the crossing never reports the loss limit (closing that changes the rule of the alarm: the user's decision). A stop between Telegram's answer and the removal of the file sends a message twice. After "Back to stable" to a version without the outbox, waiting messages stay until a newer version runs (given up after 7 days with a note). Not seen on a real phone: the new notes. Before a beta: the release checks of `CLAUDE.md`.

- **Backtest: phases with the alarms, chart patterns and situations (25/12/2026, the user's question; nothing in the program changed):** backtesting.md, section "Phases, phase changes and phase age ..." and the row in "Tests so far". 209 stocks, 434,805 evenings, twelve candidates frozen before the test parts were opened once: eleven fail (the filters by phase kept the worse alarms, nothing about risk), one holds the written rule but neither rule 10 nor the comparison with the same day. New rule 23 there (a comparison inside a phase: the same day, first on prices without memory). Scripts `backtests/phase_signals.py`, `phase_signals_judge.py`, `phase_signals_tables.py`, `phase_signals_toy.py`, a line in `trials.csv` (18 trials). The report for the user (German, private): `backtests/results/phase_signals/Bericht_Phasen_Backtest.html`, written by `_archiv/phasen_backtest/bericht.py`. `holdout` was not used. The user's wording of the result (25/12/2026), to be used from now on: "in the backtest no reliable improvement of the alert quality could be shown by taking the phase into account", not "the phase makes no alarm better".

- **Glossary: two answers on the phases band (25/12/2026, the user's word and wording; nothing in the program changed):** `docs/glossary.md`, "Phases (beta)": "How should you read the band?" (the newest phase changed about 12 times a year per stock; when "Sideways" turned into "Rising" the price stood about 12 % above the first day of the new phase, median) and "Why can an alert and the phase disagree?" (ten trading days after Cross-EMA Sell in a rising phase another phase in 87 of 100 cases, 668 cases of all three parts, after an ordinary day of a rising phase 34). Both marked as results of the past and linked to a new entry of `docs/backtest.md` ("What else was tried": eleven further ideas now, figures as of 25/12/2026). With it: `docs/comparison.md` (the count), `docs/roadmap.md` ("Not planned": alerts that depend on the phase), `CHANGELOG.md` (Unreleased, Documentation). Checked: links (`check_doc.py`), the new paragraphs measured at 375 pixels and looked at at 390 (`preview.py`; plain text that wraps, only code blocks are wider; the browser pane had no network, so without GitHub's stylesheet), not on a real phone. `docs/situations.md` still says "Tested for gains? No" for the phases No. 23 to 25: still right, the test asked what signals do inside a phase.

- **Data package for an independent backtest by ChatGPT (25/12/2026, the user's wish; nothing counted, nothing in the program changed):**
  `backtests/results/datenpaket/` (private, ignored): `CaSa_Backtest_Datenpaket.zip` (77 MB, the groups `neutral` and `fresh_fx`; the same in four
  parts below 30 MiB, because the single file does not reach a phone) and `CaSa_Backtest_Datenpaket_eigene_Liste.zip` (the group `assets`: tickers,
  prices, evenings; a separate file so that the user decides whether the own list is passed on). In it: the prices the tests used (12/2016 to
  12/2026); prices from 2010, split events and index prices loaded from Yahoo for the package (no test used or checked them); one row per stock and
  evening with 139 columns (the saved evenings through `judge.derive`, the results that followed marked as the future); Yahoo's yearly statements
  with CaSa's Profit, Safety and Growth per fiscal year; the dates of the earnings releases; today's sector; the tables of the phase test; `func.py`,
  `phases.py`, `classes.py`, all scripts of `backtests/`, backtesting.md, `trials.csv`; a README with every column, the groups, the parts and an exact
  list of what is missing. **Missing:** company figures as they were known on a past day with a real date of publication (Yahoo has about four fiscal
  years, period ends 2021 to 2026, in today's version, no filing dates; the SEC's data would give both for US companies but were not loaded: the SEC
  asks for a contact address in every request, the user's decision), the history of a sector, an adjusted close, EMA, SMA, VMA, VROC, R1/S1 and
  vsIndex per evening. `holdout` was not loaded and is not in it (one stock of the own list is named in `HOLDOUT`; rule 21 takes own stocks out of the
  reserved group). Checked: no key or token (two hits of the pattern were the argument name `api_key=` in `func.py`), no private file name, no path of
  the PC, own tickers only in files that are the same in the public repository, every archive opens without a fault. Build scripts:
  `_archiv/datenpaket_chatgpt/` (private).

- **Backtest page: the author's own words (25/12/2026, the user's text, Claude's opinion, then "Ja"):** the box "About this page" of `docs/backtest.md` says what the author uses CaSa for (a report when a position falls below the loss limit or a price moves in an unusual way; the decision with the Guide) and that the ratings of the AI are not part of the tests (the Guide journal: 4 and 13 weeks). Not taken from the user's draft, with the reason given: "loss brake" (no test shows that an alarm limits a loss) and "early warning system" (the chain test: the alarms come late).

- **Backtest: the chain before a fall (25/12/2026, the user's idea and yes; run once):** a new high, unusual activity, lost momentum, a fall alarm and the end of the rising phase in this order within 30 trading days (backtesting.md, "A chain before a fall ..." and the row in "Tests so far"; `backtests/phase_chain.py`; 2 trials). Fails at 20 and 60 days, final (a second look at the test parts): the chain is 18 to 22 % of all ends of a rising phase and 21 to 27 % in coin-flip prices; against the other stocks in the same phase on the same day +0.56 / +0.71 / +0.27 points (rule 1.0 in every part) and +2.07 / +1.27 / +0.51 (rule 1.5), `t overlap` 1.7 and 1.6 (rule 3.0); not better than a fall alarm without the story; the price stood higher afterwards on average; at the end of the phase the close is already 5 to 6 % below the high. Public pages: `backtest.md` (twelve further ideas), `comparison.md`, `roadmap.md` ("Not planned"), changelog.

- **Version changes: `data/version_history.csv` (25/12/2026, the user's yes).** The user's question "do the log and the alarm journal say when the version changed?": the log does, but it is cut at 1 MB (on the Pi it reached back three days); the journals have no column for the version. `cl.note_version(VERSION)` in `run_program` writes `date;time;version;previous` when the last line names another version; never cut; a file that cannot be read stays as it is (a WARN), CaSa starts without it. Not a new journal column: an older CaSa pauses a journal with other columns. A CaSa before this file writes no line.

- **Open (25/12/2026):** a share traded in New York but compared with an Asian index (TAIEX): Taipei closes before New York opens, so "stronger than the market" of one day can be a mere time shift. Found by a trial answer, not changed.

- **Guide (File): plan block whenever a level can be watched, day to check again as a date, four answers for a holding, about 2,000 words, growth with its fiscal year (25/12/2026; beta 0.1.43b3, tag `beta-0.1.43b3`):** decisions.md, `FILE_CHANGES`, `FILE_FORM`, `FILE_POINTS`, `fetch_quality`.

- **Guide (File): portfolio review, no plan below 1:1; profit estimates fixed (25/12/2026; beta 0.1.43b2, tag `beta-0.1.43b2`):** decisions.md, `FILE_STRATEGY`, `FILE_CHANGES`, `func.estimate_trend`. Not seen in a real answer.

- **Situations page rewritten (24/12/2026, the user's form; on GitHub, no new version):** `TEXT` in `draw_situations.py`, two folded blocks per entry (rules, tests), decisions.md. Pictures unchanged. Tests: `test_every_entry_has_the_form_the_user_chose`, `test_the_rules_on_the_page_are_those_of_the_program`.

- **Guide (File) as an article (24/12/2026, the user's concept and word; beta 0.1.43b1, tag `beta-0.1.43b1`):** decisions.md, last entry. Every sentence of the API task outside FORM is in the file task (test). The API request is identical to before. A trial answer (24/12/2026, a subagent with web search, a sample stock, made-up strategy) had the wanted form; corrected after it: the order of the profile check, fixed words in the language of the answer, two sentences that are wrong in the API request too and still stand there (open, ask the user): the size of a first buy (loss budget / distance gives shares, not euro) and "the full date with the year first" next to DD/MM/YYYY.
- **Light and dark pictures of the docs (24/12/2026, the user's package and order; on GitHub, no new version):** 51 embeddings on 6 pages through `themes.picture_tag`, 58 pairs. `draw_activity.py` and `draw_situations.py` draw both designs (light ones pixel-equal to before). Fixed in the package: an empty blue field in the first 14 frames of the light chart animation. Checked at 360 to 1280 pixels in both designs. No script exists for the pictures of RSI, levels, ROC, EMA, bands, the animations and the sample tables: a change needs both versions by hand. Seen on GitHub itself: not yet.
- **Guide: risk class above the limit = hint, plan alert all the same (24/12/2026, the user's word; on GitHub, no new version):** decisions.md, last entry; docs in `configuration.md`. Real answer: not tried.
- **Link in the top line Situation (24/12/2026, the user's wish):** number and name lead to their entry in `situations.md` (`situation_link` in `analysis_details`),
  as in the folded part. Not seen in Telegram.
- **Buttons, hourly text, five animated pictures (24/12/2026, the user's words; beta 0.1.42b15, tag `beta-0.1.42b15`):** buttons "Yearly chart" and "Hourly chart"; the
  user's text below the hourly chart (crypto: "hours" instead of "trading hours"); `rsi`, `level`, `roc`, `ema`, `bands` as GIF in the glossary, the PNG
  stays for `prefers-reduced-motion`; `docs/daily_summary.jpg` drawn anew with numbers. 41 other GIFs were left out (motion without a use). Three-step
  GIFs for No. 11, 12 and 29 are in `situations.md` (`ANIMATED` in `draw_situations.py`); No. 13 and 27 stay pictures. `situations/14.png` was wrong
  (back below €100 after 12 days, by `FAILED_WITHIN` = 10 that is No. 29) and is drawn anew: 8 days. Its GIF draft fits the old picture: a new one is needed.
  Outdated, only the user can record them: `telegram_message.jpg`, `telegram_message_diag.jpg`, `casa_demo.gif`.
- **Hourly chart (24/12/2026, the user's word "einbauen", "erst mal nur eine neue Beta"; beta 0.1.42b14, tag `beta-0.1.42b14`):** button below `/analyse`,
  `main.hour_chart`, `func.crypto_candles`, `draw_candles`, `plot_and_save(candles=True)`, `tests/test_hour_chart.py`; the hourly messages (crypto) too (`func.alarm_candles`, picture only). Built like the daily chart (the user's wish), zones
  and volume profile of 450 hours, no phases, no chart pattern, no signal. Seen as
  pictures of real prices at 375 pixels, not in Telegram.
- **Check before the stable version (24/12/2026; beta 0.1.42b14):** the stable 0.1.42 came on the user's "Ja, 0.1.42" the same day. Every page was checked against the program by separate readers, about 40 wrong sentences corrected (mostly message texts from
  before the shorter folded part); security review of the difference to v0.1.41: two low findings, both fixed (`telegram_bot._error_place`: no text of the user in
  the log; the reason of an earlier strategy fit marked as an AI answer). `pip-audit`: pillow 13.0.0, CVE-2026-137940 (ImageMath, moderate, no fixed version yet);
  CaSa does not use ImageMath and opens no pictures from outside: raise pillow when a fix is out. Open, unchanged: in a group chat every member can control CaSa.
- **Guide request complete (24/12/2026, the user's word):** `func.situation_prompt_text` (all situations and the phase with their days), rank of the RSI,
  volume of the last day, dividends in the profit; own `ai_prompt.txt`: missing data named in the log. `tests/test_guide_data.py` compares message and request.
- **Deleted or damaged entries in the user's files (24/12/2026, the user's question and word; beta 0.1.42b14):** `read_plans` / `read_events` take `problems=[]`: a faulty
  entry is left out and described there; without the list they raise as before. `classes.entry_problem_text`, `file_error_text` (never quotes a line),
  `NotInAssets`, `unreadable_files`; `main._notify_once`, `_file_problem`, `_entry_problems`, `report_failed_start` (`start_error.txt`; one direct
  request to Telegram because the bot does not run yet). The conversions of the journals, plans and the AI prompt at the start are guarded one by one. Tests:
  `tests/test_robust_files.py`. Known limit: a deleted heading in `planalert.ini` still stops the whole file (told with the line), because the values can no
  longer be matched to an asset. Not seen in Telegram.

- **Folded part by groups (24/12/2026, the user's text and word; beta 0.1.42b13, tag `beta-0.1.42b13`):** `func.analysis_details` builds `paragraphs` (headline, glossary anchor, names of the
  table lines, text); the numbers are looked up by the name of the line and every line must be told once, or it raises. `quality()['short']` holds the
  two company texts (`sentences` and `descriptions` are gone), `situation_details(situations, phase, pattern, last, brief, trend)` phase / event / chart
  pattern, `pattern_details` the pattern without `PATTERN_CAVEAT`, `risk_folded(risk, stress)` risk and market stress for alarms, demo and `/analyse`
  (`main.glance_html` returns only the open part). Compared on real data of 42 assets: head, table, score and the Guide's texts identical before and
  after, median 480 -> about 335 words. Not seen in Telegram.

- **Phases, version 6 (24/12/2026, the user's "Ja, einbauen", then "Ja, veröffentlichen"; beta 0.1.42b12, tag `beta-0.1.42b12`):** `phases.py` new (numpy only), `chart_phases` and `newest` with the same callers; `classes.phase_days` gives the prices of the exchange; `func.PHASE_STYLES`, `situation_text`, `situation_details` without "forming", "unclear" and the early stage of a phase; No. 31 reserved. Old method: `backtests/phase_old.py`. Equal to the frozen test version on 504 of 506 views (the two others by the rounding to seven digits). Looked at with real prices of four assets on the PC. About 0.15 to 0.3 seconds per asset and new day on the PC, then kept; **not measured on the Pi**, not seen in Telegram. The recordings `telegram_message*.jpg` and the animation may show other phases.

- **Lists of assets by name (24/12/2026, the user's word; beta 0.1.42b11, tag `beta-0.1.42b11`):** `_by_name` in `telegram_bot.py` sorts the buttons of `/analyse`, Guide,
  `/smart_alert`, the pickers of `_asset_keyboard` and the assets with the same or no target in `/strategy`. `assets.ini` is not touched. Not seen in Telegram.
- **Guide: complete pattern and honest plan note (24/12/2026, the user's word; beta 0.1.42b11, tag `beta-0.1.42b11`):** two sentences of `AI_API_TASKS['decision']` (section 4 and the
  note). Reason and test: [caution-test.md](caution-test.md) - 24 answers before, 36 after the change: pattern called complete in 16 of 16 good answers,
  bad cases 0 of 16 Attractive. Test: `test_guide_names_a_complete_pattern_and_an_allowed_first_part`.
- **Depot tests: random order in the older scripts too (24/12/2026, the user's word; beta 0.1.42b11, tag `beta-0.1.42b11`):** `common.print_portfolio` and
  `dip_vs_trend.depot_figures` use `portfolio_orders` (rule 18c) and print the span and the two extra lines (rule 18d, `later_ret` per trade).
  The depot is prepared once per test (`_depot_plan`, `_play_depot`): about 25 times faster, the same figures as before (30 depots compared). The
  trades of all four scripts are unchanged on a few stocks; no full run, no earlier result computed again. The cross-check with TradingView (SAP, 31 trades) is
  noted in backtesting.md. Seen, not changed: a depot of coins leaves out purchases on a weekend (the calendar has only weekdays).
- **Short line Situation, block "Situation" in the folded part (23/12/2026, the user's word after b9; beta 0.1.42b10, tag `beta-0.1.42b10`):** `func.situation_short` (top line), `func.situation_details` with `SITUATION_MEANINGS` and `situation_link`, `analysis_details(situations=)`, `DETAILS_MAX`; `phases.newest` has `longer`. The line "Pattern:" and "No chart pattern was found." are gone. `situation_text` (long form) only for the Guide request. Tests: end of `tests/test_situation_stages.py`. Looked at with six real assets on the PC, not in Telegram.
- **Numbers, early stages, phases V4, `situations.csv` (23/12/2026, the user's go "einbauen und testen, noch ohne etwas hochzuladen", then "Ja"; beta 0.1.42b9, tag `beta-0.1.42b9`):**
  `func.SITUATION_NUMBERS`, `find_situations` (all, in order), `main_situation`, `early_stages`, `shown_stages`, `situation_name`, `situation_text(found, phase)`;
  `chart_pattern(statuses=)`; `phases.newest` (replaces `newest_text`), `range_start`, `phases4(calm=, note=)`; `classes.phase_days` (two years instead of 250
  days: 11 of 36 judged charts looked different with 250), `store_situations`, `main.store_situations`. Band: "Sideways?" (`PHASE_STYLES['forming']`). Evening
  table: number, percentage, else the phase. Checked: equal to the tested version on 540 of 540 days, no look-ahead, real prices of six assets. 1097 tests.
  Open: Telegram on the phone; the pictures `telegram_message.jpg`, `telegram_message_diag.jpg`, its animation and `casa_demo.gif` show the old line.

- **Phase in the line Situation, newest phase ends earlier (23/12/2026, the user's wish and two charts, "Ja, beides einbauen"; beta 0.1.42b8, tag `beta-0.1.42b8`):** `phases.last_progress`, `phases.QUIET` (12 days), `phases4(quiet=)`, `phases.newest_text`; `func.situation_text(found, phase)`, `state.phase`; "Situation (beta)". The phase stands there also with `phases = no`. The evening table and the Guide request show situations only, no phase. Tests `tests/test_phases.py`. Glossary: numbered list of the 32 names (with patterns and phases). Not seen in Telegram.

- **Roadmap check (23/12/2026, the user's word, on `main`):** all entries read against the code; five corrected (ATR, plan conditions now partly built, setup in Telegram, backtest line, relative strength), three done entries added (43), "chance of a rise" under "Not planned". The check is a rule in `CLAUDE.md`. Afterwards, on the user's word: R2/S2 is done (44; no alarm of its own), the ATR stop suggestion moved to "Not planned". The user took out: `/explain`, disclaimer in the start message, market overview, Docker image, cross-check with TradingView (do not offer them again); plan conditions are done (45).
- **`/strategy` without the list (23/12/2026, the user's word, beta 0.1.42b7, tag `beta-0.1.42b7`):** the buttons show name and %; `_strategy_view` names only targets without a button.
- **Idea (23/12/2026, the user's word: documentation only):** optional MCP interface, roadmap "Considered". Nothing built; no code before a clear go.
- **Strategy fit in the Guide, strategy text in Telegram (23/12/2026, on the user's word, beta 0.1.42b6, tag `beta-0.1.42b6`):** `classes.stock_shares`, `comparison_etf_line`, `strategy_fit`, `save_strategy_fit`, `set_strategy_text`; `main.portfolio_text`, `comparison_etf`, `STRATEGY_TASK`, `STRATEGY_FORM`, `STRATEGY_SEARCHES`, `STRATEGY_DETAILS`, `_fit_line`; `/strategy` -> Strategy text (`telegram_bot._strategy_text_view`). Only for single companies and only with rules or targets. Tests `tests/test_strategy_fit.py`. Open: no real Guide answer read (nine answers, about 2.70 USD, ask first), whether the verdict repeats is not tested; not seen in Telegram.
- **Mobile check (23/12/2026, the user's wish, beta 0.1.42b6):** all 15 pages measured in a local rendering at 360 to 430 pixels and on a desktop; three tables were too wide (comparison, installation). Telegram: `func.PIC_SMALL`, journals at most 36 characters, `telegram_bot._half_button`, Back on its own row, `docs/daily_summary.jpg` and `docs/trading_result.jpg` drawn again. Limits: `CLAUDE.md`, `tests/test_mobile.py`. Not seen on a real phone. Still old: `docs/telegram_message_diag.jpg`, its animation and `docs/casa_demo.gif` (only the user can record them).
- **Full life of a breakout, higher low / lower high (23/12/2026, step 2 of the concept, on the user's word, beta 0.1.42b5, tag `beta-0.1.42b5`):** `func.break_held`, `func.second_turn`, `find_situation` (kinds `held`, `second turn`; `breakout lost` is kind `failed`), constants `BREAK_WATCH`, `HELD_*`, `SWING_*`; `has_daily_range`. A name on 36 of 100 days. Rules and counts: backtesting.md "The full life of a breakout, higher low". Picture `docs/figures/situation_more.png` with twelve cases. Not seen in Telegram.

- **Risk profile for the Guide (23/12/2026, on the user's word, beta 0.1.42b4, tag `beta-0.1.42b4`):** `classes.RISK_PROFILES`, `read_risk_profile`, `set_risk_profile`, `profile_fit`, `checked_fit`; `main.profile_text`, `PROFILE_TASK` (in the request only with a profile), `_profile_line` ("At a glance"); page "Risk profile" of `/strategy` (`telegram_bot._risk_profile_view`); `tests/test_risk_profile.py`. No real Guide answer read: nine paid requests (three assets, three profiles, about 2.70 USD) only on the user's word. Not seen in Telegram.
- **The situation without points, step 1 of the concept (23/12/2026, on the user's word, beta 0.1.42b4):** `func.find_situation` replaces `situation`, `other_situation` and `earlier_zones` (now in `backtests/old_situation.py`); `situation_zones`, `zone_breaks`; `support_resistance` computes the same zones faster. Head line, evening table, Guide request without points. A name on 31 of 100 days. About 35 ms per asset and analysis on the PC (before 7), not measured on the Pi. Not seen in Telegram; no Guide answer read.
- **The line Situation always, and more names (23/12/2026, the user's wish, beta 0.1.42b4; its rules were replaced by the entry above):** `func.other_situation`, `find_situation(history, pattern)`, `situation_text(None)` = "no situation detected"; `classes`, `main` (pattern before the situations; Guide request), evening table (grey = still open, long names end with "…"). Rules, sources and counts: backtesting.md "Further situations from the books"; `backtests/situation.py more`. **Activity>6 separated from it on the user's word:** first day with Chart Activity above 6, up or down, no direction, never important (`alarm`, `signal_word(None)`, `decision_note(…, None)`, `classes.NO_DIRECTION`); about 6.8 instead of 2.6 a year per asset; 500 days identical to `func.alarm`. Glossary entry "More situations" with `docs/figures/situation_more.png`; `docs/telegram_message.jpg` has the new line drawn in, a new screenshot by the user would be better; `docs/casa_demo.gif` has no such line. 1030 tests pass. Not seen in Telegram; no Guide answer read.
- **Chart Activity 0 to 15, the line Situation, the bars as a rating (23/12/2026, on the user's word, beta 0.1.42b3, tag `beta-0.1.42b3`):** `func.activity_points`, `activity_of`, `situation`, `situation_days`, `earlier_zones`, `percentile_bar`; `classes` (`state.situations`, evening table), `main` (`AI_API_TASKS`, journal "8/15"). Activity>6 and Oversold stand on the new number. Backtest: no edge, Oversold worse than before in the neutral group (backtesting.md, decisions.md). Pictures of the glossary drawn anew (`_archiv/docs_tools/draw_activity.py`), `docs/daily_summary.jpg` with sample figures, `docs/telegram_message.jpg` edited (head line and bars); `docs/casa_demo.gif` still shows the old bars: needs a new recording by the user. 1017 tests pass. Not seen in Telegram; no Guide answer read.
- **Volume axis in multiples (23/12/2026, on the user's word, in beta 0.1.42b2):** daily charts and the 1-year chart: left `1×`, `2×` ..., next to the last bar the amount, dashed line "usual" = median of the shown days with volume (`func.usual_volume`, `volume_ticks`, `tests/test_volume_axis.py`). Hourly charts keep the amount: some hours always trade more. Display only. Not seen in Telegram; the animation in `docs/alerts.md` shows the new axis; `docs/telegram_message_diag.jpg`, `docs/telegram_message.jpg` and `docs/casa_demo.gif` are real recordings of the user, those with a chart still show the old one.
- **Five public scripts by QuantAlgo (23/12/2026, no change of the program):** nothing differs from coin-flip prices, nothing is built; row in backtesting.md, and rule 22 there (first look on coin-flip prices before a new test). `docs/commands.md`: one sentence that many breakouts fall back.
- **Trend turns examined (23/12/2026, no change of the program):** the user asked what typically happens at a trend turn and whether 250 days or a comparison with other stocks would make the chart score better. Result in backtesting.md (two rows of 23/12/2026): no mark tells a real turn from a failed one on the day it matters, and neither the longer window nor the comparison with other stocks changes what stands behind a "high". New: `backtests/trend_turns.py`, `tests/test_backtest_trend_turns.py`.
- **Chart Activity instead of the chart score (23/12/2026, beta 0.1.42b2, prepared):** `Chart Activity: +8 (unusually high)` and `Investment Risk: 5/7 (medium-high)`. The number is the internal score itself, -15 to +15 (decisions.md); the rank among 100 days is gone (`func.score_rank`). New: `CHART_ACTIVITY_WORDS`, `chart_activity`, `activity_number`, `activity_text`; the signal is called Activity>6 (key `score8`, code 141). Evening table: column Chart Activity, blue and orange. Guide request: `score_text` and two rules, "Program score" left the template (hash of the old one added). Checked: 3,074 alarms over 15,840 cases identical before and after; 300 random days of the statistics equal to the program; 992 tests passed. Glossary: the head of the message rewritten, `docs/figures/activity_scale.png` and `activity_steps.gif` (drawn by `_archiv/docs_tools/draw_activity.py`). In `docs/telegram_message.jpg` and `docs/casa_demo.gif` (the user's recordings) only the two lines were replaced, the values computed from the table in the same picture (-4 and +5); real recordings are better when the user makes new ones. Not seen in a real message. Known: the demo alarm picks its trigger line by the trend only, so "High chart figures together" can stand above a low Chart Activity.
- **What stands before a rise, and four public scripts (23/12/2026, no change of the program):** `backtests/before_a_rise.py`, `rsi_cross.py`; nothing holds, results in backtesting.md, decisions.md ("no chance of a rise").
- **Sentences of the lines 3 to 7 (22/12/2026, on `main`, not released):** on the user's word (points 1 to 3 of the glossary review), only texts in `analysis_details`: `price_meaning` (a price line whose volume line is low), the RSI meaning by rank, ROC5 and VROC5 when rank and sign disagree (also "In short": "Weak" instead of "Falling"). VROC5 had the same fault as ROC5 and was corrected with it. No change to points, colours or alarms. Four new tests, 946 passed; not seen with a real message.
- **Glossary revised (22/12/2026, on `main`, no version needed):** the user handed in a revised `docs/glossary.md` with five teaching pictures (`docs/figures/*.png`, simulated prices). Taken over after a check of every new figure and rule against `func.py` (`calc_stat_limits`, `score_rank`, `tech_analyse1-3`, `calculate_rsi`, the sentences of `analysis_details`): all of them hold. Restored what the revision had dropped (the line numbers and names of RSI14 and ROC5, the example line of the chart score, `not available yet`, the price change in brackets, the 100h window, "When it can mislead" of the bands) and kept the page's straight quotes and the width of the pictures (480). Headings and anchors are unchanged, so the links of the Telegram messages still fit. The entries RSI14, SMA7/VMA7 and ROC5/VROC5 now teach with questions instead of "The idea / The trap" (the model named in `CLAUDE.md`; not changed there without the user's word). Six points were put up for discussion; the first three (texts of the messages) are built, see above.
- **Docs for phones (22/12/2026, on `main`, no version needed):** 95 of 137 tables of the readme and the user docs became blocks (`**Title**<br>` and text), numbered steps or lists; "Learn more" in the readme, a checklist in the roadmap, the test tables of the comparison split. Measured in a local rendering at 375, 390, 430 and 1280 pixels: no table or picture wider than the screen. Not seen on GitHub or a real phone; code blocks and formulas still scroll sideways. Rule and tools: `CLAUDE.md`.
- **Beta 0.1.42b1 (22/12/2026, tag `beta-0.1.42b1`)** (the user's idea, built after "Ja" to the design): **`/strategy` lists only the assets with a target.** `_strategy_view(unused=False)`: buttons for the assets with a target, `strat|+add` ("➕ Add target") when others exist, Done and Back; `unused=True` (the page behind it): the assets without a target and `strat|+back`. No target at all: all assets at once. The user's name "add new assets" was not taken (too close to "➕ New asset", which writes into `assets.ini`). Tests: `test_strategy_shows_only_targets_and_add_target`, `test_strategy_guided_targets_with_free_percent`. Not seen in Telegram.
- **Stable 0.1.41 (22/12/2026, tag `v0.1.41`)**, on the user's word "Committe eine neue stabile Version": beta 0.1.41b1 below as a stable version. The user had not reported seeing it in Telegram.
- **Beta 0.1.41b1 (22/12/2026, tag `beta-0.1.41b1`)** (the user's proposal, critically reviewed, then "Ja, bitte genau nach deinem Gegenvorschlag umsetzen"): **`/portfolio` is a menu.** `_PORTFOLIO_MENU` (Overview → `_cmd_overview` = the old `/portfolio`, also `/overview`; Transactions → `_cmd_transactions`; Strategy → `_cmd_strategy`), `_cb_portfolio` (`pf|<key>`, `pf|asset`), `_transactions_page` (all transactions, then `rec|buy`, `rec|sell`, `rec|sellall`, `pf|asset`, `nav|pf`), `_BACK_PORTFOLIO` in `_strategy_view`, `nav|pf` in `_cb_nav` (ends an open target-weight question), `_menu_view` puts up to three buttons in one row. Command menu: five entries. Not built (roadmap, Planned → Portfolio): risk management, investment rules in Telegram, a benchmark for the portfolio; the user's "Record → Transactions" rename became one page that shows and records. Overview has no Back (pictures from the main process). Tests: `tests/test_portfolio_menu.py` (7). Not seen in Telegram.
- **Stable 0.1.40 (22/12/2026, tag `v0.1.40`)**, on the user's word "Committe eine neue stabile Version": the betas 0.1.40b1-b4 below as one version, one entry in `CHANGELOG.md`, no "(beta)" left in the readme. The user had not reported seeing b2-b4 in Telegram.
- **Beta 0.1.40b4 (22/12/2026, tag `beta-0.1.40b4`)**; also `/new_asset <kind> <symbol> [name]` (the user's question; `_asset_check_symbol(own_name=)`). The user: "Gucke ob in allen Menüs immer ein zurück Button ist wenn sinnvoll", then "Ja" to seven points): **A way back in every menu.** `telegram_bot._cb_nav` (`nav|alrt`, `nav|set`: the menu again in the same message via `_menu_view`; `nav|close`: "Cancelled."), `_BACK_ALERTS` below Assets, Signals, Dates and Plans, `_BACK_SETTINGS` below Pause, Demo and Privacy, `_CLOSE_ROW` below the asset choices (`_reply_asset_buttons`, `_asset_keyboard(close=True)`) and the Guide's language question, a Cancel row in "Delete which plan / event?" (`pldelno|`, `evdelno|`), `ast|back` in `/new_asset`. Not built on purpose: a step back inside the guided inputs (Cancel and start again), a Back below answers (status, update, an analysis). Tests: `tests/test_back_buttons.py` (8). Not seen in Telegram.
- **Beta 0.1.40b3 (22/12/2026, tag `beta-0.1.40b3`)**, the user's word: "New asset" is out of `_ALERT_MENU` (four buttons again, the user's wording unchanged); it stays as the last row of `_alarm_keyboard` and as `/new_asset`; the text above the list names it.
- **Beta 0.1.40b2 (22/12/2026, tag `beta-0.1.40b2`)**, the user's wish, built after the "Ja" to the proposal: **`/new_asset`**. `telegram_bot._cmd_new_asset`, `_cb_new_asset` (`ast|new`, `ast|kind|<section>`, `ast|save|on|off`, `ast|cancel`), `_on_asset_text` (state `user_data['asset']`, ended by another guided input), a fifth entry in `_ALERT_MENU` and a last row in `_alarm_keyboard`. `classes.asset_symbol` (strict patterns: the symbol comes from a chat message and goes into a file and into requests), `asset_name` (no ; = # [ ] < > &, 15 characters), `add_asset` (one line at the end of its section, refuses a listed or hidden symbol, `assets.ini.bak`); `func.asset_lookup` (price via `current_price`, Yahoo name and currency; a coin's name from its id - no new endpoint, no new service, so `PRIVACY.md` is unchanged). No search by name, no removing, no comparison index (file). Tests: `tests/test_new_asset.py` (19). Not seen in Telegram; the lookup never ran against Yahoo or CoinGecko here.
- **Beta 0.1.40b1 (22/12/2026, tag `beta-0.1.40b1`)**, the user's word "Ausbruchs-Feld jetzt bauen" after an analysis: **breakout plans**. `break-above` in a plan block or behind the three prices of `/plan_alert` (`telegram_bot._BREAK_ABOVE`; not in the guided dialog). Kept in `plan_meta.json` (`break_above`, `break_done`), not in `planalert.ini`: CaSa up to 0.1.39 refuses a file with an unknown line; the status after the message is the existing `turn_up` (an unknown status would break older versions too). The entry belongs to the three prices: a price changed by hand drops the level. `classes.check_break_above` (stop below it required, above buy-zone, below sell-zone, price below it - the price check in the bot command and the Guide path), `plan_text`, `plan_changes`, `plan_signature`, `split_adjust_plans`. `main._plan_break`: first finished close above the level since the start, once (`plan_break_checked`), title "Breakout" / "Breakout (add-on)"; `_plan_wake` names a breakout that happened asleep and sets `break_done`; `potential_risk` takes the level as base of a pure breakout plan; `plan_check_text`, `price_condition`; Guide rule in `AI_API_TASKS` (only with a confirmed low, else "No plan:" with the day of confirmation - the user's word; never as a signal: backtest of 20/12/2026 found no edge for base + break). Tests: `tests/test_breakout_plans.py` (17). Not seen in Telegram; no real Guide answer.
- **Beta 0.1.40b1 (22/12/2026, tag `beta-0.1.40b1`)** (the user asked how often the Guide suggests a plan - nothing recorded it): `guide_journal.csv` gets `plan` (`classes.GUIDE_PLANS`: suggested, unchanged, none, not usable) and `plan_reason` (`classes.guide_plan_reason`: the sentence behind "No plan:" / "Plan unchanged:", 160 characters); `GUIDE_JOURNAL_HEADER_0139`, `update_guide_journal_header` converts both older headers; `main.ai_api` journals once per answer at each of its six exits (closure `journal`); a line "Plans: of n answers ..." in `guide_journal_report`. Answers of Guide (File) are never seen by CaSa and not counted. Finding behind it: the user's entry pattern is a breakout (confirmed low, then a close above resistance), the plan block only knows "buy-zone, then turn up" - an analysis for a breakout field was given to the user, nothing built.
- **Beta 0.1.39b7 (22/12/2026, tag `beta-0.1.39b7`)**, the user's word "Erweiterung so bauen" after an analysis: **sleeping plans**. `active-from = DD/MM/YYYY` in a plan block or behind the three prices of the one-line `/plan_alert` (`classes.parse_active_from`, `telegram_bot._ACTIVE_FROM`); not in the guided dialog. Saved as `start` in the future - no new line in `planalert.ini`, because CaSa up to 0.1.38 refuses a file with an unknown line (after "Back to stable" the plans must still be read; there such a plan only nearly sleeps: the old version notes a visit of the buy-zone silently). `classes.plan_sleeping` / `plan_sleep_text` / `check_active_from` (refused with holdings and without a buy-zone); `plan_meta.json` gets `wake` (the message is due), `saved` and `split_until` (a split while it sleeps). `main.plan_alert_check` skips a sleeping plan; `_plan_wake` on its day (stocks: first check in the trading hours) or at once after a purchase: start = today, last finished close below stop-plan -> "Ended before buying", otherwise "Plan active" with price and distances; the stop and turn checks of that day are marked as done, so nothing before the day counts. Guide: line `active-from` in the block and its rule in `AI_API_TASKS`, `plan_check_text`, `price_condition`, "My current trading plan"; a Guide plan with `active-from` for a held asset gets no save button. Tests: `tests/test_sleeping_plans.py` (18). Not seen on the Pi or in Telegram; no real Guide answer with the new line.
- **Beta 0.1.39b7 (22/12/2026, tag `beta-0.1.39b7`)**: Guide request (`AI_API_TASKS`, PLAN, section 4 and the appendix of the file request) - an answer in an AI app wrote "no plan block, as no plan"; the request now says that no saved plan is never a reason against a new one and that "No plan:" names its reason. Not checked with a real answer (costs money).
- **Beta 0.1.39b6 (22/12/2026, tag `beta-0.1.39b6`)**, the user's words: the dividend line below the daily P&L reads "Dividends: 76.83 €" (with hidden amounts "Dividends: in Total P&L"); the trading statement is a folded block "Details" (`<blockquote expandable>`) with lines "label: amount" - no `<pre>` in it (Telegram's nesting rule as Claude knows it; not tried with a real message), so the amounts are no longer in a column; warnings stay below it.
- **Beta 0.1.39b5 (22/12/2026, tag `beta-0.1.39b5`)**: transactions picture 7.6 instead of 6.4 inches wide, the name column from 0.185 to the badge at 0.535 (the user's word).
- **Beta 0.1.39b4 (22/12/2026, tag `beta-0.1.39b4`)**: picture style in one place at the top of `func.py` (`PIC_GREEN/RED/GREY/DARK/ORANGE`, `picture_style()` loads `fonts/Inter-Regular.ttf` and `Inter-Bold.ttf` - Inter 4.1 from the release zip of rsms/inter, OFL 1.1, licence next to them - and sets `font.family`; fallback DejaVu Sans; `minus()`). All five pictures use it; the chart keeps its bold axis labels (the user's wish 20/12/2026). Not changed: the narrow name column of the transactions picture.
- **Beta 0.1.39b4 (22/12/2026, tag `beta-0.1.39b4`)**: trading result picture after the user's design (white): three figures in the head (sum of the weekly bars, `unrealized` of the last row, both), the open positions as the column "Now" apart from the weeks (they are the result since the buys, not of the week), a date under every second week, legend below; this replaces the decision "figures only in the text below". `docs/trading_result.jpg` drawn anew with invented figures.
- **Beta 0.1.39b4 (22/12/2026, tag `beta-0.1.39b4`)**: daily P&L picture on the user's word - columns SHARE and TARGET apart, column ACTION (`func.pnl_action`: INCREASE / DECREASE outside `PNL_ACTION_BAND` = 0.5 points around the target; the band is Claude's choice), the bars "1D contribution" removed.
- **Beta 0.1.39b3 (22/12/2026, tag `beta-0.1.39b3`)**: `/update` while a beta runs in the CaSa image has a button "Back to stable" (`updback|<tag>` -> question -> `updbackok|<tag>`: `classes.set_beta_setting('betaupdates', False)`, then the normal update command with the stable tag); the power line reads "Avg power since start about" (energy / measured hours).
- **Beta 0.1.39b2 (22/12/2026, tag `beta-0.1.39b2`)**, built after beta 0.1.39b1: the average power since the start and "crypto hourly analysis" in `/status`; `/report` is a command of its own in the command menu (no longer a button of `/settings`; the menu text of `/settings` names privacy), the start message has a third link "Suggest an idea" (`main.IDEA_URL`), `/status` says "newer than tested" for a package ahead of `requirements.txt` (`main.version_checks`), and with such a line a button "Install tested versions" (`libs|install` -> `telegram_bot._cb_libs` -> queue command `install_packages` -> `main.install_packages`: the pip step of the update alone, only where `can_update_itself`; decided with the user: no change of Python itself, shown only with the warning). The form `bug_report.yml` of b1 could not be read by GitHub (a colon in an unquoted text) - corrected on `main`, a test looks for it now. The packages the Pi reported in its report link (0.1.39b1) were compared with `requirements.txt`: 49 of 49 the same.
- **Beta 0.1.39b1 (22/12/2026, tag `beta-0.1.39b1`)** holds the two points below. **Report a problem** (the user's wish): `/settings` has a seventh button (`telegram_bot._cmd_report` -> queue command `report` -> `main.send_report`). A message with a link to the issue form (`main.report_url`: `template=bug_report.yml` and the fields `version`, `system`, `packages` by their id) and the file `casa_report.txt` (`func.report_log`: last 150 log lines, `mask_secrets` and `hide_amounts`; `main.report_hardware`). Forms in `.github/ISSUE_TEMPLATE/` (`bug_report.yml`, `idea.yml`, `config.yml`: no blank issue, links to the security policy and the FAQ; `/.github/` is in `.git/info/exclude`, add with `-f`). Read before: the forms of Home Assistant, Uptime Kuma, Immich, yfinance, python-telegram-bot and Paperless-ngx and GitHub's pages on issue forms (prefill by field id, files in a textarea, uploaded files of a public repository can be opened without sign-in). Decided: CaSa sends nothing itself (no telemetry); asset names stay in the file (said in the message, the caption and `PRIVACY.md`) - the user was asked and has not answered yet; no Windows event log, driver list or system journal (large, private, rarely the cause). Not seen: the form on GitHub (templates work only after a push), the link from Telegram, the YAML was not checked by a parser (no PyYAML in `.venv`).
- `install_casa.bat` (22/12/2026, the user's wish): `newest_releases` / `choose_release` ask "1 = stable, 2 = test version" only when a `beta-` tag is newer than the newest `v` tag; an older version over a newer CaSa only after "Go back ...? (y/N)". Checked by tests only (`tests/test_installer.py`), not by a real run on Windows; the first real trial is possible with the next beta.

## Released
- **Documentation (24/12/2026, the user's package V13, no new version):** follow-up questions with Guide (File) in readme, features, commands, FAQ, alerts; new part of `comparison.md` (not graded, from the providers' pages); new `casa_typical_day.gif` with a still picture for reduced motion. The "price alert" of the animation is the sell zone of a plan for a held stock (the only message during the day), so the question in it is "a good time to sell" (the package had "buy").
- **License (24/12/2026, no new version):** AGPLv3 instead of GPLv3 from the next version on (`LICENSE`, readme, FAQ, changelog "Unreleased"), new page `TRADEMARK.md`. Older versions are offered under it as well, their earlier license remains; tags unchanged (decisions.md).
- **0.1.42 (24/12/2026, stable, tag `v0.1.42`)**: the betas 0.1.42b1-b15 as one version (one entry in the changelog); the readme names 0.1.42 as the stable version and the marks "(beta)" behind its points are gone.
- **0.1.39 (22/12/2026, stable, tag `v0.1.39`)**: the betas 0.1.39b1-b7 as one version (one entry in the changelog; the form fault of b1 and the first name of the power line are left out as steps inside the betas); the readme names 0.1.39 and the marks "(beta)" are gone; roadmap: 31 done entries (back to stable, tested package versions, one look for all pictures). Released on the user's word the same day as b7: sleeping plans, the folded "Details" and the pictures with Inter were not seen on the Pi or in Telegram by Claude.
- 22/12/2026, no tag: the old GitHub issue 2 "New Features ideas" (the roadmap of 10/2025) closed with a pointer to `docs/roadmap.md`; its three points the roadmap did not have are under "Considered" (Docker image, setup in Telegram, reminder after one year).
- **0.1.38 (22/12/2026, stable, tag `v0.1.38`)**: the betas 0.1.38b1-b14 as one version (one entry in the changelog); the readme names 0.1.38 as the stable version and the marks "(beta)" are gone. With it: `docs/telegram_message.jpg`, `telegram_message_diag.jpg` and `telegram_message_diag_animation.gif` in `docs/alerts.md`, and the roadmap brought up to date (27 done entries, safer updates, no paid version; "beta versions on Windows" was taken out again on the user's word - not planned by him). The privacy switches: the user tried them on the Pi before the release ("läuft"); Claude did not see them in Telegram.
- 0.1.38b14 (22/12/2026, beta, tag `beta-0.1.38b14`): `func.PERCENTILE_EMPTY` is U+2B1C with U+FE0F again, as up to b10 (the user's choice after a real bot message with nine candidates on the Windows PC: only U+1F533, which has a border, and the brown square U+1F7EB were in line there; the white square is not, and the user keeps it). Since b13 also the readme sections "Support CaSa" and "Latest Version" (updates per month) and `docs/dev/sponsors-profile.md`; the About text and topics of the repository were changed on GitHub.
- Not committed (22/12/2026): readme section "Support CaSa" (first name, profession, AI as coding partner - the user's wish), the question "How can I trust a signal ..." in "Why I built CaSa"; `docs/dev/sponsors-profile.md` holds the text and tiers of the GitHub Sponsors page (not yet copied to GitHub). Left out on purpose: a TradingView cross-check (not recorded), promises of future work.
- 0.1.38b13 (22/12/2026, beta, tag `beta-0.1.38b13`): `func.PERCENTILE_EMPTY` is the black large square U+2B1B without U+FE0F - the user tried it in Telegram on Windows (in line, no border); U+1F533 of b11 had a border. Not seen on the Pi.
- 0.1.38b12 (22/12/2026, beta, tag `beta-0.1.38b12`; not seen on the Pi or in Telegram): privacy switch. `config.ini [privacy] telegram / guide` (added by `update_config`, both no) -> `func.privacy_telegram`, `func.privacy_guide`, set by `CryptoStockManager.load_privacy` at the start, before every analysis (`load_alert_settings`) and on the queue command `reload_privacy` the bot sends after a tap (`telegram_bot._cmd_privacy`, `_cb_privacy`, sixth button of `/settings`). An unreadable value hides. telegram hides: `glance_lines`, `ladder_lines`, `func.older_text`, `target_text(amounts=False)`, the average cost in `plot_and_save` (zero_line None) and in "Partial sale", `create_pnl_image(amounts=False)`, subtitle, dividend note and log line of `send_pnl`; `send_pnl_chart` returns (trading result in euro only). guide hides: the position line and `target_line` of `_ai_question`, `personal_prompt_text`, the average cost in `plan_check_text`. Not covered on purpose: `/record`, `/transactions`, `/sellall` (the user's own entries), old messages, `strategy.txt`; with only telegram on, an AI answer can repeat an amount of the request. Tests: `tests/test_privacy.py` (15) and additions in `test_ai_risk.py`, `test_plans.py`, `test_bot.py`. Not seen in Telegram.
- 0.1.38b11 (22/12/2026, beta, tag `beta-0.1.38b11`; not seen on the Pi or in Telegram): the security review (keys masked in every message, the bot reads config.ini like main.py, button data checked), the reworked user documentation, `PRIVACY.md` with the new `docs/security.md` and `SECURITY.md`, the new empty square of the bars.
- In beta 0.1.38b11 (22/12/2026, the user's tasks): (1) the whole user documentation reworked (features, alerts, glossary, commands, configuration, installation, backtest, comparison, roadmap, readme; frame "Back to the README" / "Next:"; check script for links and word counts in the session scratchpad, no broken link). (2) `PRIVACY.md` new, `docs/security.md` and `SECURITY.md` rewritten after a privacy and legal review (sources: `decisions.md`); section "Privacy rules" in `CLAUDE.md`. (3) `func.PERCENTILE_EMPTY` is the white square button U+1F533 (Telegram on Windows drew U+2B1C narrow); not seen in Telegram. Open from the reviews, not changed: the example message of `alerts.md` uses sample values in lines 4-11 and `docs/telegram_message.png` shows an old layout (a new screenshot and a real `/demo` text from the user); the glossary has about 9,000 visible words, alerts 8,400, installation 5,600; the split planned / considered of the roadmap is the reviewer's, not the user's; `comparison.md` has a written scale only for "Proven effect". Suspected small faults in the program, reported, not fixed: the hint `/record buy Qualcomm 300 2` without a date (`telegram_bot._cmd_record`); `CLAUDE_NO_KEY` names `/ai_api_plan` and HELP_TEXT says "target" for the sell zone; `install_casa.bat` says "AI decision (API) and AI plan (API)" and "/check"; "Your position" twice at the start of the position block (`main.py` about 493 and 559); the bars of vsSMA200 and vsIndex can show ">100%"; `_asset_name` leaves out commodities in its error text; the note and thesis limits (160 / 200) of a plan are not enforced; comments with the old name `helptrainingpattern`; a beta cannot be installed on Windows by the installer; `git clone` by hand takes `main`, not a tag. Proposed, not built: a privacy mode (no amounts in messages and Guide requests), checksums for packages (`--require-hashes`), `config.ini.bak` and the data folder with tighter permissions on Linux.
- In beta 0.1.38b11 (22/12/2026, the user's task): `docs/features.md` rewritten for beginners (nine topics, tables, ten `<details>` blocks; about 1,700 visible and 2,000 folded words instead of 4,400; anchors `#two-ways-to-ask-an-ai` and `#known-limitations` kept). No program logic changed. Checked against the code: commands, default times, signal names, silent infos, links and anchors (script in the scratchpad); the other statements were taken from the old page and not checked one by one. Open: the user docs describe `main` (beta), the stable 0.1.37 has no Company line, no risk in every alarm and "Score>8"; the README's "Known Limitations" and `faq.md` repeat parts of the page.
- In beta 0.1.38b11 (22/12/2026, the user's word): security review of the code against the section "Security rules" of `CLAUDE.md` (two read-only passes: secrets/log/network, and escaping/AI answer/bot input). Fixed: `telegram_bot._load_config` reads config.ini like `main.py` (`interpolation=None`, inline comments); `func.mask_secrets` in `pushover*` and `telegram_bot._safe` around every error text of the bot (a test scans the source for an unmasked `{error}`), pattern `COINGECKO_KEY`; `telegram_bot._button_asset` and the check in `_cb_strategy` for button data; installation guide (private window). New: `SECURITY.md`, `docs/security.md`. On GitHub switched on: secret scanning, push protection, Dependabot alerts. `pip-audit` is a reporting job of the private workflow (one finding, pillow ImageMath, not used by CaSa). Left as they are, known: bare URLs of an AI answer are clickable in Telegram; `/plan_alert` pasted from Guide (File) saves without a preview; a group as chat lets every member control CaSa; updates are not signed (`--force` in the fetch still open); the Pi share shows the whole folder. Not a finding: the Yahoo calls without `timeout=` use the library's 30 seconds. Not seen in Telegram.
- 0.1.38b10 (22/12/2026, beta, tag `beta-0.1.38b10`; not seen on the Pi or in Telegram): the score counts ROC5 once with the limit 6 / -6 ("Score>6"), formulas in the glossary, the link "Support CaSa" in the start message (`main.SPONSOR_URL`, `.github/FUNDING.yml`, Sponsorships switched on in the repository), the readme GIF at its full width; backtest rules 18c and 18d.
- In beta 0.1.38b10 (22/12/2026, the user's word after a review of a proposal "what the backtest can learn from TradingView"): rule 18c, the depot with the signals of one day in 100 random orders (`common.portfolio_orders`, the hurdle uses the middle run), and rule 18d, two extra lines (`common.extra_lines`); for tests from now on, no earlier result changes. **Postponed until a test passes:** a result page per test (curves, distribution, trade list) and a cross-check of one stock in TradingView. Not adopted: the sentence "a message needs no hurry" (a signal without an edge is as good a day later), the highest interim value as a line.
- In beta 0.1.38b10 (22/12/2026): backtest "Comparison window of the score" (the user's word on a proposal for five-year and same-phase quantiles): no window released, CaSa keeps the 100 days; backtesting.md, `backtests/score_window.py`, 8 trials in the ledger. The limits are 6 / -6 since 22/12/2026 (`func.SCORE_LIMIT`, the user's yes; shown name "Score>6", key `score8`). Not seen in Telegram.
- In beta 0.1.38b10 (21/12/2026, the user's word): the internal score without the second ROC5 term, range -15..+15 (`func.score_only`, `analysis_details`; decisions.md). The alarms were not judged again with the new sum.
- In beta 0.1.38b10 (21/12/2026, the user's wish): formulas in `docs/glossary.md` as GitHub math blocks (` ```math `), each checked against func.py. Not seen rendered on GitHub (only after a push).
- 0.1.38b9 (21/12/2026, beta, tag `beta-0.1.38b9`; not seen in Telegram): the reply to `/analyse` names a
  missing entry of the risk file (`telegram_bot._queued_reply`, `func.risk_is_stored`, `RISK_WAIT_NOTE`); the
  line Company without "(info only)" (the user's word).
- 0.1.38b8 (21/12/2026, beta, tag `beta-0.1.38b8`; not seen on the Pi or in Telegram): the investment risk in
  every alarm, from `data/risk_cache.json` that a night job writes. The time of the night job on the Pi is
  measured at the first start on the Pi (its log, 21/12/2026 19:33): 69 seconds for about 50 assets, none not
  loaded; the first run at night was not read yet. Seen by the user in Telegram on the Pi (21/12/2026): `/analyse` of a
  stock with the Company line, the table order, the risk class and the block Risk; an alarm was not seen.
- 0.1.38b7 (21/12/2026, beta, tag `beta-0.1.38b7`; not seen on the Pi or in Telegram): the line "Company (info
  only)" in the head of stock messages and the table order Profit, Safety, Growth, Price; exact package
  versions in `requirements.txt` (an update on the Pi with them was not seen); the market figure as a condition
  of the backtest release; unused code removed. Becomes stable only after the user has seen it on the Pi.
- 0.1.37 (21/12/2026, stable, tag `v0.1.37` on a side commit of 0.1.36, merged into `main` with "ours"): the
  update button accepts beta tags (`update_casa` let only `v0.1.x` through, found on the Pi with the first
  beta: "is not a version such as v0.1.20"); the channel line only while a beta runs.
- 0.1.38b6 (21/12/2026, beta, tag `beta-0.1.38b6`; not seen in Telegram): the paragraph "Why is the chart score …?" left the messages
  (`func.analysis_details`; the user: it is in the glossary), with it the sentence about trend and score
  looking at different time spans. Decided by the user on 21/12/2026: the names "Chart score" and
  "Investment risk" stay, although a high number is good in one and bad in the other ("Chart strength"
  would be wrong: a low RSI after a fall raises the score; an inverted "Investment score" would read like a
  verdict on the investment). Do not offer a rename again.
- 0.1.38b5 (21/12/2026, beta, tag `beta-0.1.38b5`): a dates block pasted as code reaches `/event_alert`
  (`telegram_bot._on_text`, as for `/plan_alert`). The user's block got no answer on the Pi; that the code
  formatting was the cause is likely, not seen. Not seen in Telegram.
- 0.1.38b4 (21/12/2026, beta, tag `beta-0.1.38b4`): stock splits in plans and both journals, the Guide's source
  links and four sentences of its task, the backtest release with the overlap, the new animation. Not seen on
  the Pi or in Telegram; no real Guide answer since the change.
- 0.1.38b3 (21/12/2026, beta, tag `beta-0.1.38b3`): the chart legend shows the average buy price as a grey
  tag "E" for a held asset (`func.plot_and_save`, only in the legend). Seen on one rendered chart.
- 0.1.38b2 (21/12/2026, beta, tag `beta-0.1.38b2`, the user's wishes after the first messages of 0.1.36): the
  price levels only with the plan's prices, no block without a plan (`main.ladder_lines`); the investment risk
  and market stress lines inside the folded explanation, the own position open under "Your position"
  (`main.glance_html`, `with_risk`). Not seen in Telegram.
- 0.1.38b1 (21/12/2026, beta, tag `beta-0.1.38b1`; first released as 0.1.37b1, which no installation could
  load by the button and which is older than the stable 0.1.37): the Guide work (rating, follow-up, plan protection,
  journal method 2), the new message layout, the chart of an own position; `main.channel_lines` names the
  channel only while a beta runs (the user's wish after the first start message of 0.1.36). Not seen in
  Telegram yet: the message layout, the update of a Pi to a beta tag.
- 0.1.36 (21/12/2026): beta and stable versions (`main.version_key`, `release_tags`, `check_for_update`,
  `cl.read_beta` with `betaupdates`; a beta tag is `beta-0.1.37b1`, never `v…b1`). Tested with replaced GitHub
  answers; no real beta tag exists yet, the update button with such a tag was not run on a Pi.
- Newest tag: `v0.1.35` (20/12/2026; the version tags before 0.1.29 are no longer on GitHub, see "History rewritten" below). `/update`, `casa-update` and the installers take the newest tag;
  the newest commit can no longer be taken with `casa-update origin/main` (26/12/2026). The changes of each version
  are in `CHANGELOG.md`, the reasons in `decisions.md`, the details in the commits.
- The user's Pi runs the CaSa image since 20/12/2026 (a Git copy, Python 3.13, service `casa`; set up with 0.1.22;
  checked over `Z:`: `.git` there, every program file equal to the tag). So it updates itself: the daily check
  (`update_check`, 19:30) or `/update` sends "New CaSa version" with the button "Update now" (`git checkout` of
  the newest tag, pip, restart by the service, then "Update complete"); `casa-update` on the Pi does the same.
  Copying over `Z:` is no longer needed. The check stays daily (the user's choice 20/12, not hourly): after a
  release the user sends `/update`.
- 0.1.23 (20/12/2026) runs on the Pi since 20/12 13:15: the first update by the button worked ("Update complete",
  `ai_prompt.txt` replaced by the new template, the first `data/hourly_bars` file with a stock chart). Not seen in
  real use yet:
  - Stage 1 of the data-quality review (20/12): signals only on finished trading days (`func.finished_days`,
    `live_state`, `live_text`, `price_is_intraday`), loss limit and sell-zone `Intraday` with the current price,
    the crypto plan stop on the 00:00 UTC close, VROC5 on the mean, Yahoo's filler rows dropped; tests
    `tests/test_data_quality.py`. Backtest again (`backtests/data_correction.py`): no decision of rule 10
    changed. Not seen in real use.
  - AI evaluation (20/12, the user's go after the review of their concept, `_archiv/ki_auswertung/`): risk class
    1-7 with the four-month rule, the factor against VWCE.DE, the largest fall of five years, the OFR stress
    index for stocks, the Fear & Greed history, the position in euro, "At a glance" and "Price levels" in
    `/analyse`, plan and date alerts and the Guide (API); prompt part A (old template hash added), the short
    verdict with a review date, the File appendix; tests `tests/test_ai_risk.py`. Fear & Greed backtest
    (`backtests/fear_greed.py`): stays background. Not seen in real use: the blocks in Telegram, a real Guide
    answer with the new rules (a blind old/new comparison costs API money - only on the user's word), the new
    downloads (Yahoo 10 years per asset once a day, VWCE.DE, the OFR CSV, the whole Fear & Greed history).
  - Not built from that review: the risk/return picture of the whole portfolio (roadmap); a picture of the price
    levels (text lines instead, decisions.md).
  - Guide: a check without a relevant result (e.g. big investors) is only named in a short last section "Checked,
    nothing relevant" (the user's wish 20/12); Bitcoin's Fear & Greed prompt line says what CaSa measured (74 %
    of its daily moves follow Bitcoin's own price); big players weighed by the evidence (insider purchases count
    most, index funds, 13F changes and ARK's daily trades hardly). Not seen in a real answer.
  - Chart (the user's wish 20/12 after comparing with TradingView; measurements and pictures local in
    `backtests/results/volume_profile/`): the volume profile from hourly bars (`hourly_bars`: Yahoo 1h for
    stocks, Binance 1h for crypto, cache `data/hourly_bars/`; `chart_volume_bars`), each day scaled to its full
    volume, 40-150 rows (`profile_rows`), value area and POC line (`value_area`), "estimated from daily ranges"
    without hourly bars; R1/S1 as a band across the chart (the zone's core: `core_low`/`core_high`), R2/S2 as dashed
    lines (`next` in the zone dicts), prices on the right axis. Tests `tests/test_volume_profile.py`.
    Checked with real charts on the PC (Oracle, SAP, Bitcoin daily and hourly, a US stock hourly); not seen in
    Telegram, not on the Pi (the first chart of each asset loads its hourly bars, about 0.3 s).
  - Analysis in the trading currency (the user's question 20/12): the first registered comparison held it back
    (one rule-10 decision from edge to no edge), a second one on 81 new non-euro stocks (the user's wish) hit no
    criterion, so stocks quoted outside the euro are now analysed on the prices of their exchange
    (`func.exchange_prices`), the chart in that currency with the euro in the legend; money (position, P&L, plans,
    risk class) stays in euro at each day's rate. Tests `tests/test_exchange_prices.py`. Checked with real charts on
    the PC; not seen in Telegram, not in a real Guide answer.
- 0.1.22, not seen in real use yet: "There is a pattern" / "No pattern" below a crypto daily chart (`searched`
  False in the JSON) and "Revise: <answer>" in Telegram. Answers given with 0.1.21 keep their old button "Saved:
  ..." (no action).
- 0.1.21 (runs on the Pi since 14/12 22:38, logfile), not seen in real use yet: the Guide (File) section "# Details" in a real answer (free in the user's app);
  crypto and hourly messages without a pattern sentence; the pattern buttons in Telegram (they need
  `helptrainingpattern = yes`) and the first files in `data/pattern_labels`; `update_config` adding `[patterns]`
  to the Pi's config.ini.
- 0.1.20, not seen in real use yet: the Telegram pause and its "active again" note with the real bot; retries and
  kept messages after a network error, the level `NETWORK`; silent infos; dividends and the split by sector and
  currency below the daily P&L; quality within the sector (330 companies: the first night loads them, until then
  "not compared"); stock splits; the 22:30 stock run; a commodity in Telegram; the Guide's language question, the
  analysts' estimates, the results date and the rule "only what is relevant" in a real answer (the tidied request
  was checked with 9 answers, the relevance rule not: a test of 3 costs about 1 USD); the update button's way back;
  the Windows setup with an old Python. Not built: the service unit hardening of package 6 (needs a Pi test).
- 0.1.19, still not seen: the volume profile and the squares in a real alarm, the empty square in Telegram for
  Windows, the comparison list at night (log line the next morning). The image built on 12/12
  (`image/deploy/casa-raspberry-pi.img.xz`) contains 0.1.19: not flashed, not uploaded to the release `pi-image-2`.

- 0.1.26 (20/12/2026, the user's "Ja, 0.1.26"): not on the Pi yet (the user sends `/update`), not seen in real
  use: the move of `[patterns]` to `[beta]` on the Pi's config.ini, the phase band with `phases = yes` in Telegram,
  the short update link (shows from the update after 0.1.26).
- 0.1.25 (20/12/2026, the user's "Ja, 0.1.25"): on the Pi since 20/12 ("Update complete"), not seen in real
  use: the data checks and `Data note` lines, no alarm on an old price, the volume without zeros, the chart line
  below the chart and the axis font, the two update messages, `sent_alarms.json` after a real restart, the
  dividends in the line "Market" on an ex-date. Backtest repairs of the external review (hurdle, baseline, method
  comparison) are not part of the program.
- 0.1.24 (20/12/2026, the user's "Ja, 0.1.24"): not on the Pi yet (the user sends `/update`), not seen in
  real use:
  - Volume profile over the long history of the zones (250 days / 450 hours, the user's wish 20/12): rows of the
    same height beyond the shown price range, only the shown rows drawn, the value area of the whole profile; no
    POC line or label any more (the user's wish 20/12: the longest row shows it); Yahoo hourly bars for a year (then a month to add), Binance 260 days (a
    shorter cache is loaded again); `spread_volume` in parts of 1000 bars. `plot_and_save(profile_df=)`,
    `CryptoStock.profile_history`. Checked with real charts on the PC (Oracle, SAP, Bitcoin, a US stock hourly
    and others); not seen in Telegram.
  - Button "1 year chart" below `/analyse` (the user's choice after the question on best practice: a long
    profile is read with the long price line): `main.year_chart` draws the 250 days of the zones with the
    profile of the whole time; the tap answers with a note on the button, no extra message. Tests
    `tests/test_year_chart.py`; real charts on the PC; not seen in Telegram.
  - Growth the price assumes from the free cash flow of the last 12 months when newer (`func.latest_free_cash`,
    `ttm_cashflow`; cache keys `fcf_end`, `fcf_kind`, `fcf_net`, old entries say "the last year" until their
    weekly reload), with a warning below half the net income; the Guide's 5-year plan asks "why this stock
    rather than more of the world stock market" (the user's AI review of a Guide answer). Not seen in a real
    Guide answer.
  - Backtest `backtests/slope_volume.py` (the user's idea, slopes and volume): no edge, nothing built
    (backtesting.md, decisions.md).
  - Below each chart its time spans (`func.span_title`, the user's wish, short since 20/12): "100 day chart in
    USD, 250 day zones and volume profile", hours for hourly charts; every axis label in the font of the zone
    labels (bold, 7 points, grey; the percent axis written like them, "+10%").

## The last releases, and what is on `main` after them
- **Not committed, after 0.1.35 (21/12/2026, the user's rules for the messages):** the new layout in
  `func.analysis_details` (table visible, `notes` with one description per line folded, "Why is the chart
  score", the word low/medium/high, `glossary_link`, `GLOSSARY_URL`), `func.quality` (`descriptions`),
  `func.lynch_line` (link), vsIndex in `pp`. Docs: alerts.md, features.md, glossary.md, CHANGELOG,
  decisions.md. The result of the volume backtest in backtesting.md. Not seen in Telegram.
- **Not committed, Guide (21/12/2026):** follow-up of a plan (`plan_meta.json`, `cl.set_plan_meta`,
  `plan_follow_up`, `last_guide_text`, `saved_dates_text` in main.py), protection of plans (`cl.plan_changes`,
  `cl.plan_signature`, the question in `/plan_alert`, the check in `save_ai_plan`), editorial rules in
  `AI_API_TASKS`. No real Guide answer was requested with the new text (costs money): the wording is untested.
- **Not committed, Guide step 3 (21/12/2026):** the opportunity rating instead of the decision words (line
  `Opportunity: ...`, `cl.guide_rating`, `main.RATING_LINE` in "At a glance"), the price condition and the
  potential/risk lines computed by CaSa (`price_condition`, `potential_risk`, `potential_lines`,
  `potential_prompt_text`), the alert a Guide button belongs to (`origin_text`; the bot passes the time of the
  message in the language buttons, `plan_meta.json` keeps the last six alerts of a plan), the Guide journal
  method 2 (`cl.update_guide_journal_header`, columns method, kind, condition, ratio, low and high), `rating =`
  in the plan block. The Guide task was read as a whole afterwards (duplicates merged; 27,096 characters in
  0.1.35, 32,132 now). Tested with replaced AI answers only; two request files for one asset were built
  without an API call. No real answer yet: whether the model keeps the rating line and the neutral wording is
  open. After the user's review the same day: the alert number in the Guide button instead of the sending time
  (`func.ai_buttons(alert=)`, `_plan_message`, `origin_text`), journal columns `stop`, `stop_hit`, `daylow_*`,
  `dayhigh_*` (`cl.daily_ranges`, `self.daily_ranges`), the Guide task without passages that cannot apply
  (`GUIDE_OPTIONAL`, `guide_request(context=)`).
- **Not committed, chart (21/12/2026, the user's design):** own positions: price line red below the buy price
  and black above it (`func.split_at_level`), no coloured area, no line at the buy price, EMA lines alpha
  0.55, no vertical lines at the date marks. Seen on one rendered chart, not in Telegram.
- **Released in 0.1.35 (the user's "Ja, 0.1.35"; 20/12/2026, the user's design):** the phase band flatter (`func.PHASE_BAND_HEIGHT`
  0.05, no dark lower edge, no rounded outline, text not bold, a thin line between two phases; `func.draw_phases`), the Bollinger Bands as two
  thin grey lines over a lighter fill (`func.plot_and_save`). Looked at on one rendered chart, not in Telegram.
- **Released in 0.1.34 (the user's "Ja, 0.1.34"; 20/12/2026, a fourth and fifth review of a message, the user's "Ja"):** the score no longer
  counts heavy volume with a neutral price signal as a rise (`func.tech_analyse2`, `tech_analyse3`; the bars of
  VMA7 and VROC5 yellow then, `volume_tone` in `analysis_details`); the figure list shows at most `>99%`; "Price score" renamed
  to "Chart score", no word behind it, instead the sentence "Raises the score: … Lowers it: … No effect: …"; the trigger of
  Score>8 reworded (`func.SCORE8_TRIGGER`); the market paragraph names the last trading day and both 5-day
  changes; the company sentences are relative, with "estimated" insolvency risk, EBITDA named correctly, the
  value of line Price with its basis and one sector name (`func.quality`). Docs: alerts.md, glossary.md,
  features.md, installation.md (quick start with 8 steps), readme, CHANGELOG. Backtest of the correction:
  `backtests/volume_correction.py` (backtesting.md). Not seen in Telegram.
- **Released in 0.1.33** (20/12/2026, the user's "Ja, 0.1.33"; a third review, the user's messages): the trigger of
  Score>8 in words (`func.SCORE8_TRIGGER`, also the demo), a word behind the price score, the sentence when trend
  and score clash, "not available yet" without a rank (`func.analysis_details`); readme introduction, quick start
  in installation.md, alerts.md (`on`, who gets a signal), features.md (when plan messages come), glossary.md;
  decisions.md. Not seen in Telegram.
- **Released in 0.1.32** (20/12/2026, the user's "Ja, 0.1.32"): the layout of the
  messages with one headline per paragraph (Trend, Price score, Market, Company; `func.analysis_details` with the
  new argument `risk`, `main._daily_analysis`, `main.glance_html` "Risk"), the stop message of a held asset
  (`main._plan_stop`), and texts after a second review: docs/backtest.md (first sentence, "recommendation"),
  docs/faq.md (GPLv3, loss limit and stop, 100 hours, the table of plan messages), docs/features.md (the same
  table), alerts.md, commands.md, configuration.md; decisions.md; new `docs/glossary.md` (the terms of the messages, the
  user's wish "explain in a wiki with a link": a page of the docs, not GitHub's wiki, so it is versioned with the
  code). 767 tests pass. Not seen in Telegram. The demo
  animation in the readme and `docs/telegram_message.png` show the old layout.
- **History rewritten, released as 0.1.29** (20/12/2026, the user's "Historie umschreiben und die alten
  Bilder ganz entfernen" and "Ja, mit 0.1.29"): the old `docs/trading_result.jpg` (real amounts) and the four
  versions of `docs/example_summary.png` were stripped from every commit with git-filter-repo
  (`--strip-blobs-with-ids`) in a mirror copy; `main` pushed with force. All commit ids changed. The version tags
  v0.1.0-v0.1.28 were deleted on GitHub instead of moved: a moved tag makes `git fetch --tags` fail on every
  installed CaSa ("would clobber existing tag"; the update and casa-update stop there). For the same reason the
  release of the Pi image moved from the tag `pi-image` to `pi-image-2` (docs/installation.md), and the branch
  `casa-telegram-bugfixes` was deleted on GitHub (it held the pictures). The update now fetches with `--force`
  (main.py, casa-update). Backup of the old repository: `backup/casa_before_history_rewrite_2026-12-20.bundle`
  (private). GitHub may still serve the old commits by their id until it cleans up; only its support can purge
  them at once.
- **Released in 0.1.31** (20/12; an external review of the texts, the user's "Ja"): contradictions
  corrected - readme: stocks three times a day on finished closes, Telegram named as the way of the messages;
  comparison.md: "every price signal" (chart patterns tested apart, loss limit and plan are no signals), the stop
  at the daily close; CHANGELOG: PATCH also brings features while at 0; roadmap example without "buy signal";
  installation.md: macOS not tested, the step "Get CaSa" for Linux. Added on the user's word: `docs/faq.md` (16 questions,
  linked in the readme), the task table above the commands, the table Guide (File) / Guide (API) in features.md
  with what the request holds (position, target weight, plan, strategy.txt - read in `_ai_question`). Technical terms: explained in plain
  words at the first use on each page, the term in brackets or the other way round (the user's rule 20/12; quoted
  messages and code blocks are left as CaSa writes them). Layers (the user's word 20/12): "In short" on
  features, commands, alerts and configuration; alerts.md opens with the demo alarm of 20/12 as an example and how
  to read it, configuration.md with the least for two assets; 8 `<details>` blocks on each of the two pages hold
  calculations and special cases - the headings and the settings stay outside (a link to an anchor must not land in
  a closed block; closed text is not found by the browser's search). The text inside was moved, not rewritten. Not
  looked at on GitHub after the push. Wording (the user's "Nach deinen Vorschlag" 20/12):
  CaSa's signals neutral, the user's own plan clear - `func.signal_word` ends the trigger line ("worth a look",
  "review your position", "a warning" when only watched) instead of "potential buy/sell"; plan titles "Sell zone
  reached" and "Ended before buying"; "Exit" and "Partial sale" unchanged; the Guide task text names the new
  titles (AI_PROMPT_TEMPLATE itself did not change, no new hash). Was open from that review: the wording "potential buy" / "Exit - sell" in the messages (a change of the program).
- **Released in 0.1.30** (20/12): phase band - a text wider than its phase is shortened
  (name without the change, then the arrow alone, then nothing; measured with the renderer in `func.draw_phases`;
  the user's picture of a 1-year chart with overlapping texts); the risk test of the warnings
  (`backtests/risk_warnings.py`, trials.csv, backtesting.md, backtests/README.md): no risk information. 766 tests.
- **In 0.1.29**: `.gitignore` also covers `sent_alarms.json`, `pattern_labels/`, `logfile*.txt`, `backup*/`
  and `*.ini.bak*` / `*.csv.bak*` next to `main.py` (the user's word 20/12; checked: no tracked file is hit).
- **In 0.1.29, before the rewrite** (docs only): `docs/casa_demo.gif` in the readme instead of
  `docs/telegram_phone_watch.png` (the user's screen recording of the demo alarm inside their phone picture,
  waits shortened; the user's own 720 x 900 version is the one in the repo, 9 MB), and the sample
  `docs/trading_result.jpg`. The demo alarm was seen in Telegram in that recording (0.1.28 on the phone).
- **Released in 0.1.28** (20/12/2026, the user's "Ja, 0.1.28"): **demo alarm** (the user's wish 20/12 "Demo Mode under settings, delayed, for the gif or
  to show the program"; the user chose the proposal with a fixed asset instead of a random one of assets.ini,
  because a recording is public): `main.demo_alarm` (DEMO_ASSET, `_daily_analysis(demo_name=...)` reads neither
  assets.ini nor the transactions; trigger by the trend of the day, DEMO_TRIGGERS; prepared at once, sent at the
  time `at`, at most 120 s), `telegram_bot._cmd_demo` / `_cb_demo` (Settings -> Demo, `/demo 45`; the buttons
  below the demo only explain themselves: the real Guide file would hold the user's rules and plan).
  `tests/test_demo_alarm.py`, `tests/test_bot.py`. Tried on the PC with real prices without Telegram; not seen
  in Telegram.
- **Released in 0.1.28** (after 0.1.27; `CHANGELOG.md` [Unreleased]; from the project review of 20/12, the
  user's "Doku und backtest verbessern nach Bericht"): `common.overlap_t` and `common.needed_excess` as
  information in every backtest table (`tests/test_backtest_overlap.py`), `rejudge_alarms.py` run again (every
  decision as before); backtesting.md with "Limits of the method" and corrected statements; `docs/alerts.md`
  with the current result table instead of the tables of 9 and 54 assets; CLAUDE.md facts corrected (private).
  New user page `docs/backtest.md` (the user's wish 20/12: an article under "Learn More" with the results, the
  literature read and the conclusion "an alert is no recommendation, the Guide is further research, you decide,
  CaSa takes the watching off you"); it cites only sources noted as read in decisions.md / backtesting.md and
  marks three read as summaries. Hudson & Urquhart (crypto trading rules) could not be read (Springer login,
  Reading repository refuses) and is not cited.
- **Released in 0.1.27** (20/12/2026, the user's "Ja, 0.1.27"): scheduled jobs guarded
  (`main.guarded`, one Telegram message a day per failing job) and the bot's start without a network
  (`bootstrap_retries=-1`); `tests/test_guarded_jobs.py`. Not seen in real use. From the project review of
  20/12 (private report in `_archiv/`); its other points are open, see "Open points".
- **Released in 0.1.26** (20/12/2026):
  - config.ini `[beta]` (the user's wish 20/12: one place to switch on the features in test):
    `patterntraining` (before `[patterns] helptrainingpattern`, moved by `cl.update_config` with its value,
    config.ini.bak) and `phases`. Both `no` by default. `cl.read_beta`.
  - The phase band above daily charts (`phases = yes`): new public module `phases.py` (round 4 of
    `backtests/phase_strip.py`, T 6, S 20, copied unchanged; equal on 30 stocks), drawn by
    `func.draw_phases` in the design of prototype 5 on the chart's long history (`profile_df`); nothing
    without a daily range or 60 days. Tests `tests/test_phases.py`. Drawn on the PC for two real stocks;
    not seen in Telegram.
  - Update messages: a short link "What's new in 0.1.x" (`main.changes_link`) instead of the bare address
    (the user's wish).
  - `docs/comparison.md`: the signal grade split into openness (10 %) and proven effect (10 %), CaSa 2.0;
    four products added (Portfolio Performance, getquin, Finanzfluss Copilot, Scalable Capital), facts of
    TradingView, TradingAgents and Simply Wall St updated (as of 20/12/2026); "best overall solution for
    this task" instead of "test winner".
  - roadmap: "Keep known alarms after a full restart" ticked (0.1.25).

## Open points / ideas
- **Screening Guide:** the three wishes of 28/12/2026 (more varied finds, search without a company name first, old figures beside the latest ones) are in the text of beta 0.1.47b12. It stays as it is and is judged in
  real use; look in every answer at old figures that hide newer, weaker ones.
- **Open findings of the external re-check of 21/12/2026** (checked against the code the same day; nothing of it
  is built, each only on the user's go):
  - Releases outrun use (H4): 16 versions in 17 hours, the first beta could not be installed by the button.
    Proposal: only betas until the user has seen one on the Pi; a beta becomes stable when its "not seen" list
    is empty.
  - GitHub (NEU-1), partly done on 21/12/2026: two rule sets are active (repository settings, "Rules"):
    "Protect main" (no delete, no forced push) and "Protect tags" (all tags: no delete, no move). Nobody
    is exempt, also not the owner: to delete a tag or rewrite history, switch the rule set off first and on
    again afterwards. Read back from the API; a forbidden push was not tried. Still open: two-factor
    sign-in (only the user can check it); the update fetches tags with `--force` (without it a moved tag
    stops the update with an error).
  - Tests and CLAUDE.md only local (H3): no automatic check on GitHub. **Scan done 21/12/2026** (57 files: the
    values of config.ini, the numbers of the user's own files near the same asset, broker, paths, names, key
    shapes): the example booking of `docs/configuration.md` and of one test now has made-up values; no key,
    token or chat id; the keys in the tests are made up. Many tests use names of assets as examples, with made-up numbers. The user's decision: a private second
    repository for the tests and CLAUDE.md, with a workflow that runs them against `main` of this one.
  - Investment risk in every alarm (the user's task of 21/12/2026), **in beta 0.1.38b8**: `func.stored_risk`, `compute_risk`, `update_risks`, `risk_folded`, `with_folded`; `data/risk_cache.json`; night job `main.update_risks` at the time of `quality_list` and at the first start without the file (the time it took is in the log); `classes.process_data` passes the class to `func.alarm`. decisions.md "The investment risk in every alarm". Not measured: the night job on the Pi (about 50 assets, estimated one to two minutes; the task said 330, that is the comparison list). Not seen in Telegram. The workflow of the private test repository runs (first run 21/12/2026: all tests passed with Python 3.13 and 3.11).
  - No number in the line "Company" (the user's decision of 21/12/2026): the quality rank stays in the folded
    part; in the head it would look like a third score, and the figures did not tell good alarms from bad ones.
    Do not offer it again.
  - Line "Company" (the user's task of 21/12/2026, built with the changes proposed in the check): `func.company_summary` (quality word from the mean sector rank of Profit, Safety, Growth: 60/40; valuation word from the rank of Price: 67/33; "(weak balance sheet)" in the Altman zone "risk"; bank "not rated"), shown in the head of every daily stock message (alarm, `/analyse`, plan and date alerts) as "Company (info only): …", as two headlines in the folded part and in the quality line of the AI request (no change of the template). Table order now Profit, Safety, Growth, Price. Not in "At a glance" (the head already has it). Information only: no alarm, score or backtest reads it (test in `tests/test_quality.py`). Words differ from the task: "low/high valuation" instead of cheap/expensive, "weak balance sheet" instead of "insolvency warning". Not seen in Telegram.
  - Backtest, market figure (H2 rest), **done 21/12/2026**: a release now also needs the market figure in both
    halves (`common.market_check`, rule in backtesting.md before the code); the power check decides like
    `judge` (overlap, market); a signal that only rises with the market is released 0/12, an edge of 6 points
    12/12; all 24 alarm decisions stay "not released". Four older scripts keep their figure until run again.
  - Backtest baseline (H2 rest): **tried and taken back on 21/12** - a comparison without the days before a
    signal passed the synthetic check and failed on the real events (look-ahead: Cross-EMA Sell +12 points, t
    11.5). Rule 4 stays; backtesting.md "The release counts the overlap". Do not offer it again.
  - Backtest release (NEU-2): **done in 0.1.38b4** - `judge` counts the weeks with their overlap
    (`common.effective_weeks`); the eight alarms again: no decision changed.
  - Splits (M2): **done in 0.1.38b4** - `cl.split_adjust_plans` (plans, with a message and a backup),
    `cl.split_ratio` in both journal updates. Not seen with a real split.
  - Score (rest of M3): the 5-day slope counts twice, "trend" is the height of the price, the fixed 10 % limit.
  - One data source, open package versions (M7), **package versions done 21/12/2026**: requirements.txt
    holds the exact versions of the user's Pi (Python 3.13) for all packages, also the ones that come
    along, so all four ways of installing follow it without a new command (decisions.md "Exact package
    versions"; first built with a second file constraints.txt, merged at the user's wish). All tests pass with these versions in a fresh environment on Windows. Not seen: an
    update on the Pi with the file; a new image build. Open: one data source (Yahoo).
  - Unused code (N1), **done 21/12/2026** (removed, also the column "test"): columns Mom10, VMom10, VWMA20, Fast EMA Slope, Diff EMA; `google_trends`, `load_csv`,
    `save_csv` in func.py; the field `promt` in classes.py; `ALARM_BACKTEST_EXCESS` is empty, so the column
    "test" of the monthly report stays empty.
  - Phase band (NEU-3): built as a beta although its own rule ended four times with "not built" - a known
    exception on the user's wish (display only, off by default, the chart said "phases (beta)" until 28/12/2026).
  - Guide (NEU-5): **partly done in 0.1.38b4** - links for the sources the answer names
    (`func.named_sources`), and four merged sentences of the task (address "you", source as publisher and
    date, a share of the 350 words per section, a named break outside the three of `breaks-if`). No paid call
    since: whether the answers got shorter is not known. Still open: the two runs differed on facts.
  - Notes: handover.md was shortened on 21/12/2026 (from 13.7 KB to about 6 KB; history only in
    `CHANGELOG.md`). Still open: `.serena/memories/` is of 26/11/2026 and outdated (private, the user
    decides about deleting it).
- Project review of 20/12/2026 (four independent reviewers and the chat; private report
  `_archiv/Projektpruefung_2026-12-20.md`). Done: guarded jobs. Open, each only on the user's go:
  permission rules in `.claude/settings.json` (ask before commit/push, no reading of config.ini), a private repository for `tests/`,
  `CLAUDE.md` and `evals/`; release and backtest as skills (the facts of CLAUDE.md are corrected); the alarms judged
  by risk information, rarity and plan discipline instead of return (the hurdle of t 4.4 cannot be passed by an
  edge of 1-3 points: backtesting.md "Limits of the method") - the warnings as risk information were tested on
  20/12 (rule written down first, `backtests/risk_warnings.py`): none of the three passed, the lowest point after
  them was 0.7-2.0 points deeper than usual, all of it from the first half, and the buy signals look the same;
  rarity and plan discipline are untested; pinned library versions for updates; no lock between the two processes'
  writes to the INI files; no timeout of a Guide request. Done 20/12: `docs/trading_result.jpg` showed real
  amounts (the user's word) and is now a sample drawn by `func.create_pnl_chart` from invented figures; the old
  image is still in the git history (commit 59047c1) - removing it there needs a rewritten history and a forced
  push, only on the user's word. `docs/example_summary.png` (linked nowhere, a list of stocks by name) was
  deleted on the user's word; it is in the history too.
- Phase band rising / sideways / falling above the chart (the user's idea 20/12, display only, beta;
  built behind `[beta] phases`): four rounds checked 20/12 with rules written down first (backtesting.md,
  `backtests/phase_strip.py`, prototype pictures only local). Rounds 1-2 (straight lines over 250 days) were
  not stable. Round 3 (day by day from the swings of the closes) was stable but missed the eye check (68 %).
  Round 4 (ATR as a 250-day median, short pauses and short phases dropped, the newest phase "unclear" while
  younger than 25 days) meets the eye check (81 % with T 6, S 20) and the user's five examples, but its
  newest label changes 2.75 times in 60 days (limit 2), because each new phase first shows "unclear" (1.4
  without that step). The user's design (20/12, prototype only): one band above the price without gaps,
  light fills with a stronger line at the bottom (towards the price), an arrow before the name. Read 20/12: the classic bull/bear rules (Lunde-Timmermann: 20 % from the last turning point;
  Pagan-Sossounov: monthly data, phases of at least 4 months; only through a summary in a Toronto working
  paper, the papers are paywalled) are too coarse for 100 days, and their ideas - a threshold from the last
  turning point, a minimum length, an open newest part - are in round 4 already; GitHub projects
  (smart-money-concepts, Weinstein stage scripts, Pyquant fmcycle, HMM regimes) offer no stable
  rising/sideways/falling band.
  Built 20/12 as a beta behind config.ini `[beta] phases = no` (the user's wish, see above). No signal filter: the
  sideways filter for Cross-EMA had no edge (28/11/2026). The beta mark for the chart patterns (the user's wish) is still open.
- Data-quality review (20/12, report and reproduction scripts local in `_archiv/data_quality/`): stages 1 and 2
  done. Open, only on the user's go: stage 3 - `backtests/common.data_report` counts the issues of
  `df.attrs['quality']` per code (the backtests already get the checked data); stage 4 (low) - FX
  `merge_asof(nearest)` (no measurable effect), a crypto row without price (today the asset stops), a
  one-day move > 40 % named, silent 0.0 values.
- Raspberry Pi Imager 2.x (20/12, the user's test of the image): customisation (user, password, Wi-Fi, SSH) is
  only offered for images that declare support (`init_format` in a repository JSON), not for "Use custom" -
  the step is greyed out, and the image (pi-gen, no password for casa-user) cannot be used headless without it.
  `docs/installation.md` and readme now name Imager 1.8.5 (with the user's screenshot of the settings, Wi-Fi
  name and passwords hidden: `docs/imager_settings.png`). Open (only if 1.8.5 stops working): a repository
  JSON so that Imager 2 offers the settings for the CaSa image.
- Chart patterns (14/12, details in backtesting.md and decisions.md): the rule "the pattern marks the top of the
  trend before it" is not built (in the review it lost more clear charts than allowed, in the four-variant test it
  dropped 3 of 7 wrong test charts where 4 were needed); a double bottom in a sideways range (the second judge's
  chart 42) still passes. A pattern model only after stage 2: about 300-500 answers from the buttons, then a
  registered blind test against CaSa's rules.
- `docs/telegram_message.png` still shows the old traffic-light lines (new screenshot needed).
- CaSa stays English only: a German/English setting was started on 10/12/2026 and taken back at the user's wish. On 24/12/2026 the
  user put more languages for the Telegram output on the roadmap (Planned): only the entry, nothing is built, languages not chosen.
- Growth bar "–" for nearly all stocks until the next daily stock analysis (Monday 14/12): the cached figures
  from before 11/12 have no revenue growth (Yahoo row 'Operating Revenue', fixed on 11/12) and no 'safety_before',
  so `refresh_quality` loads them again; the bar needs 10 stocks with the figure (`QUALITY_MIN_PEERS`).
- Open from an AI review of a Microsoft message (not changed): CaSa's daily figures are in euro, so the dollar move is part of the trend
  (MSFT: -1.9 % below the 200-day average in USD, +3.8 % above it in EUR; market phase neutral in USD, bullish in EUR).
- Guide answers are still about 650 words against "at most 350" (13/12 test, 9 answers); a higher limit made them
  longer, so shorter answers would need fewer or shorter sections, not a new limit.
- ChatGPT review of 13/12 (the user's file; my assessments in `_archiv/`): packages 1 to 6 are built and released
  in 0.1.20, apart from `NoNewPrivileges`/`PrivateTmp`/`ProtectSystem` in the service unit (only after a test on
  the Pi). Not worth it: JSON instead of the pickle (whoever can write it can write `main.py`).
- Share of the portfolio in the prompt: only when `transactions.csv` is complete.
- Max. risk per position: would need a new setting in `config.ini`.
- Backtest after 60 days with number of cases: needs a new backtest.
- Market comparison over 100 days (vsIndex / vsSector as quantiles, "market-driven" vs. "stock-specific"),
  altcoins vs. Bitcoin: proposed, not built yet.
- Plan expiry `valid-until` (set by the Guide from the setup: pattern duration, next event, at most 3 months)
  and the pattern duration in A: discussed, postponed by the user.
- Momentum sentence: "strong" (slope vs. 100 days) can meet a small real 5-day change (TSM: +0.4 %); since
  12/12 the real change is in brackets next to the trend line.
- More balance-sheet warning signs for the AI (Schilit, Financial Shenanigans: receivables or inventory growing
  much faster than sales, large one-off items, growth bought with acquisitions): proposed 11/12/2026, not chosen.
  Yahoo has Accounts Receivable, Inventory, Total Unusual Items and Purchase Of Business for 4 years (Inventory
  missing for some software firms, Stock Based Compensation for some).
- Guide and alarm journals: hit rate and average win / loss per verdict (Mauboussin, batting average and
  slugging) - not built, the average result is the measure that counts; only worth it with many weeks of results.
- Personal data (holdings, missing transactions) is not noted here: this file is public on GitHub.
- Roadmap: [roadmap.md](../roadmap.md).
