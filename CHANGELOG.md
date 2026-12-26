# Changelog

All notable changes to CaSa are documented here.
Versions follow [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`

- **PATCH** (0.1.**1**): bug fixes and, while the version starts with 0, also new features that need nothing from you (CaSa converts its own files at the start)
- **MINOR** (0.**2**.0): a larger step; while the version starts with 0, this can also include changes to commands or files that you have to follow
- **MAJOR** (**1**.0.0): first stable release, after that only for changes that require adjustments by the user

## [Unreleased]

## [0.1.43b34] – 2026-12-26 (beta)

### Added

- Terms of the trigger line in alarms and plan alerts lead to their entry in the glossary
- Below the tables of the evening message, of the daily P&L and of `/screening`: a link that explains how to read them
- Below some messages one question that fits the figures, for example "Why can an oversold stock keep falling?", as a link to its answer. At most one, each question at most once in 30 days, chosen by fixed rules without AI, never below a loss limit or a stop. Calculations and alarms are unchanged

## [0.1.43b33] – 2026-12-26 (beta)

### Fixed

- A damaged `transactions.csv` no longer stops the check of your plans and stops: CaSa goes on with your last known positions and names the line once. This also holds when a typing error sells more than you bought: before, a stop could then say that you do not hold the asset

## [0.1.43b32] – 2026-12-26 (beta)

### Changed

- `/status`: the computer with its figures stands on top, the counts of the log are open below the checklist; nothing is folded any more

## [0.1.43b31] – 2026-12-25 (beta)

### Added

- `/report`: the file `casa_report.txt` names the parts of the system check with an issue and the optional features that work, without the texts of the issues

## [0.1.43b30] – 2026-12-25 (beta)

### Changed

- `/status`: the last runs of the analyses are lines of the checklist, with the date when a run was not today; before the first run the next one is named. Only the computer and the log are still folded; the next runs and the number of watched assets are gone
- The messages "No daily results yet" and "No screening yet" name the time of the next daily analysis themselves

### Fixed

- `/status` said that all checks passed when no asset was watched. This is now an issue

## [0.1.43b29] – 2026-12-25 (beta)

### Changed

- `/status` is a system check: issues first, each with its cause and what to do; then Configuration, Services, Operation and Optional features; the figures are folded. It shows the time of the check
- `/status` checks all of `config.ini` with the rules of the start and names every wrong value at once, and looks into `assets.ini`, `transactions.csv`, `strategy.txt`, plans, events and `ai_prompt.txt` instead of saying "All 5 files readable"
- A function that is not set up (key, strategy, plans, events) is marked ➖ and no issue; one that is set up but faulty is named
- `/status` tells a refused key or an unknown symbol from a service that does not answer right now
- An empty `token` or `chat_id` in `config.ini` is named at the start

## [0.1.43b28] – 2026-12-25 (beta)

### Changed

- Daily profit and loss: the name stands first, then share, target and the new column **Status** (`BELOW`, `ABOVE`, `ON TARGET`). It replaces **Action** with `INCREASE` / `DECREASE`, which read like advice to buy or sell; the limit of half a percentage point is the same
- Below the table of the daily profit and loss stands only the time of the data: the lines with the dividends and the split by sector and currency are gone. The dividends still count in the total profit and loss

### Fixed

- **Profit and loss** without a transaction gave no answer after "Creating …". CaSa now leads to the first purchase, and says "Creating …" only when there is a daily analysis to show
- A damaged `transactions.csv`: **Profit and loss** names the line and what to do; the regular checks name the right file (before: `planalert.ini`), once. CaSa does not change the file
- A new installation: selling without a position, `/screening` before the first analysis, the Guide (API) without a key and targets with only cryptos in the list now say what is missing and offer the next step as a button. Without any asset in `assets.ini` the start message shows an example
- With target weights but no position the evening summary no longer holds a profit and loss table of dashes

## [0.1.43b27] – 2026-12-25 (beta)

### Changed

- `/portfolio`: the button **Overview** is now called **Profit and loss** and has a row of its own; its description names the 13 weeks of the trading results. The command `/overview` stays

## [0.1.43b26] – 2026-12-25 (beta)

### Fixed

- An alarm still comes when an extra of its chart or text cannot be worked out. Before, it could be lost.
- The plan messages "Turn up" and "Breakout" are tried again an hour later when the file of the plans could not be written. Before, "Turn up" could be lost.
- A quick second tap on a menu button no longer brings "The command failed", and one on "Yes, delete" no longer says "Not deleted".
- A message written right at the start of CaSa is no longer called late.
- A pasted `/strategy` message with two different risk profiles is refused. Before, CaSa showed one of them above the Save button and saved the other.

### Documentation

- [Privacy](PRIVACY.md): the program files of a new version may be loaded already with the note about it; they are installed only after your tap
- [Telegram commands](docs/commands.md#strategy): the limit of a target stands where targets are explained
- Telegram commands, Configuration, FAQ and Installation: eleven outdated places corrected after a comparison with the program, for example names of buttons and how to remove an asset
- Readme, Alerts, Features, Glossary, Situations, Roadmap, Privacy and Security: twelve statements made exact, for example which signals of cryptocurrencies use hourly prices and when the two mood indexes are loaded

## [0.1.43b25] – 2026-12-25 (beta)

### Added

- Below the chart of an alarm, a plan alert and `/analyse`: the link "How to read this chart" to the animation that explains it step by step.

### Fixed

- A stop or restart of CaSa at an unlucky moment no longer sends an alarm, the end of a plan or a 5-year review twice, and no longer loses a date reminder, a results reminder or a plan alert.
- A message that was being sent when CaSa stopped comes again with the note that you may have it already. Before, it said it could not be sent.
- A chart with a long text no longer comes twice when the connection breaks between the two.

### Documentation

- [Comparison](docs/comparison.md): CaSa is no longer ranked and has no overall grade, because its own author gave the grades. Its grades per criterion are still there, last in each table
- [Readme](readme.md): shorter, and it begins with what you get from CaSa. The typical day stands before the functions. Clearer: how long the setup takes, that the computer has to be on, and that you can start with a single stock

## [0.1.43b24] – 2026-12-25 (beta)

Only pages and notes, the program is the same as in 0.1.43b23.

### Documentation

- [Readme](readme.md): a new opening. CaSa needs only a Telegram chat; if you like, you talk about your investments with an AI app of your choice, by voice or text. It also says that CaSa sends no usage statistics
- [Glossary](docs/glossary.md): three new entries for beginners, each with an example to recalculate: Share and target, Potential/risk ratio, Risk profile
- [Telegram commands](docs/commands.md#strategy): a picture of **Portfolio balance** with sample figures, light and dark

## [0.1.43b23] – 2026-12-25 (beta)

### Changed

- `/strategy`: the picture is called **Portfolio balance** (before: Strategy overview). A legend explains the bar and the line, a short line below what plus and minus mean
- `/strategy`: the button for changes by hand is called **Edit manually** (before: Edit strategy), without a strategy **Set manually**
- **Develop new strategy (File)**: the AI app shows the new strategy complete before it compares it with your present one

## [0.1.43b22] – 2026-12-25 (beta)

### Changed

- `/strategy` opens with a picture: target, share now and difference for each stock and ETF. Below it Strategy check, Edit strategy and **Develop new strategy (File)**, which is no longer hidden behind Edit strategy
- `/strategy`: targets, text and risk profile are changed on one page, **Edit strategy**. Without a strategy it is called **Set strategy**
- **Develop new strategy (File)**: the AI app starts afresh and compares the new strategy with your present one and your assets only at the end
- **Screening Guide (File)**: the AI app names first what matters to you, critical developments in your own positions before everything else, and says whether something is new or has gone on for some time
- **Strategy check (File)**: at the end the AI app asks whether you want to keep the strategy, adjust the weights or improve the rules together, and gives you the finished `/strategy` message after your yes
- `/screening` and `/overview`: the first answer says how long the pictures take

## [0.1.43b21] – 2026-12-25 (beta)

### Changed

- `/screening`: the button below the table is now called **Screening Guide (File)**, so that it is not mixed up with the Guide of a single asset
- `/strategy` without a strategy: a page of its own with **Develop my strategy (File)** first, and the ways to enter one yourself
- `/strategy` with a strategy: **Edit strategy** holds your text and **Develop new strategy (File)** (before: Define new strategy); the strategy check stays on the first page
- The logo in the start message has the night blue of the pictures
- `/strategy`: the button Done is gone. Every change was saved at once already

## [0.1.43b20] – 2026-12-25 (beta)

### Changed

- `/screening`: the button below the table is called **Guide (File)** and makes a file of its own. The AI app says what stands out in the table and why, whether it touches your strategy, and what deserves a closer look with `/analyse`. The strategy check stays under `/strategy`
- `/strategy`: the new button **Define new strategy (File)** works out a strategy with you in your AI app, also when you have one already. **Strategy check (File)** is shown once there is a strategy to check

## [0.1.43b19] – 2026-12-25 (beta)

### Changed

- Light charts and tables have one brilliant white background, almost white with a touch of blue. The price area of a watched asset is no longer grey
- The charts name the asset in the line below and show the small logo on the right, so a chart can be told apart when it is passed on or saved
- The messages about an update name one time that fits this update: about 1 minute, or 1–3 minutes with the number of new Python packages. CaSa compares the packages of the new version with the installed ones first

## [0.1.43b18] – 2026-12-25 (beta)

### Changed

- Strategy check (File) without a strategy: the AI app first asks whether you want to write or to speak. When you speak, it asks one short question at a time
- `/settings`: the button **Dark mode** or **Light mode** switches charts and tables with one tap; it replaces the page **Pictures**
- Dark charts and tables have one night blue background; the chart of a watched asset had two dark tones

### Fixed

- The message that a newly listed asset is too new for an analysis came again after every start of CaSa. It now comes once for each asset

## [0.1.43b17] – 2026-12-25 (beta)

### Added

- Strategy check (File) without a strategy: the file asks your AI app to work out a strategy with you, one to three questions at a time. The result comes back as one `/strategy` message with risk profile, targets and rules; CaSa shows it and saves it only after a tap
- Dark charts and tables: `/settings` → **Pictures** switches between light and dark (`config.ini`, new section `[pictures]`; an older version ignores it)
- Daily Screening in the evening: a small price line of the last 30 days for each asset instead of the bar of the day; the figure of the day stays. After the update the lines come with the next daily analysis

### Changed

- One look for all pictures: the same colours, sizes and thin lines in every table, the CaSa logo at the bottom right, words in colour instead of filled boxes. The alarm chart keeps its arrangement and its texts, only the colours are new

## [0.1.43b16] – 2026-12-25 (beta)

### Fixed

- Strategy check (File): right after a restart the file did not know the share of any asset. It now works the shares out from its own run
- Strategy check (File): it says what the company figures are, and names an asset whose price has not moved for ten days or more
- Company: an insurer or asset manager was called a bank. It now says `not rated (financial)`, and the figures that do not fit show `n/a`

## [0.1.43b15] – 2026-12-25 (beta)

### Added

- Daily Screening and `/screening`: a dot before each asset you hold, green in profit, red in loss, yellow within 2 % of it

## [0.1.43b14] – 2026-12-25 (beta)

### Changed

- Daily Screening, in the evening and with `/screening`: the assets are grouped by sector, then ETFs, commodities and crypto. Inside a group the change of the day sorts as before
- `/screening`: an asset without a result, or with an old price, stands in the table with `–`. Below the table are only the time and one line each for Risk, Company and Chart Activity
- Strategy check (File): the message at the start says how long it takes for your number of assets, for example about 4 minutes for 57

### Removed

- The button **Strategy overview** below `/screening` and its picture (only in 0.1.43b13)

## [0.1.43b13] – 2026-12-25 (beta)

### Added

- `/screening` in the command menu, below `/analyse`: the table Daily Screening of the last daily analysis with one tap, without new prices, with Investment Risk and Company instead of the bar. It says from when stocks and crypto are, what is outdated and which assets have no result. A button below it opens the Strategy check (File)
- **Strategy overview**, a button below that table: your stocks, ETFs and commodities by sector with your share, your target and the difference in percentage points, the combined target of a sector and at most three plain observations. No prices of the day, no request to buy or sell
- The file of the strategy check also holds Chart Activity and the line through the last 7 prices of each asset

### Changed

- Daily Screening, also in the evening: no rank and no green first row any more, they looked like a list of the best
- The messages about an update say how long it takes: usually about 1 minute, with new Python packages 2–5 minutes. Before, one said 1 minute, the next 1–3, and none named the packages

## [0.1.43b12] – 2026-12-25 (beta)

### Changed

- Eleven Python packages are newer (small steps, among them `anthropic` and `urllib3`). **Update now** installs them together with the new version

## [0.1.43b11] – 2026-12-25 (beta)

### Added

- With a risk profile the Guide request holds an **entry check** by CaSa: the potential/risk ratio of a purchase today and after a breakout, both against the limit of your profile. The Guide says in one sentence when a breakout and the ratio exclude each other, and from which price a purchase would fit

### Changed

- A breakout that your own strategy text only prefers no longer counts as a condition of the risk profile, and its absence is no reason to wait. The rating of the opportunity stays independent of the profile
- The exact potential/risk ratio decides whether your profile's limit is reached. Before, 1.96:1 was rounded and counted as 2:1; now it is shown as 1.96:1 and is too small
- "For your profile: no purchase yet" names the potential/risk ratio of the suggested plan when it is below your limit

### Fixed

- "For your profile" judged a purchase of today by the price the plan waits for. An allowed purchase could become "no purchase yet" because of a later breakout, and a price above the buy-zone looked better than it was. Now today's price counts
- **Guide (File)** and **Strategy check (File)** in German or French: the file now names the language at its beginning too, no longer says "English" in the middle, and the text to copy is written in the chosen language. Before, the AI could answer in English

## [0.1.43b10] – 2026-12-25 (beta)

### Changed

- Several signals of one asset from the same analysis come as **one message** instead of one each: "Triggers (100d):" with one line per signal, then the chart, the figures and the buttons once. It rings when an alarm is among them. The Loss limit stays a message of its own and comes first. Which signals come, your settings and the alarm journal do not change

## [0.1.43b9] – 2026-12-25 (beta)

### Added

- `/status` checks more: the **night data** (the risk classes CaSa loads every night, and the figures of the comparison list when many are missing) and the **daily jobs**, such as the evening summary, the date reminders and the update check. A job whose last run failed is named with its time

### Changed

- `/status` starts with the result and the points to check, then the next runs and what CaSa watches; the technical part comes last. The counts of the log say "since", because they are a look back and not what is wrong now
- `/help` is a short start with links to all commands, the alerts and the glossary, instead of a list of everything
- After a recorded transaction or a changed watchlist no second, technical message follows. When CaSa cannot take over a change, it says so and names what to do
- The file from **Show log file** comes with a word on the personal data in it, and names the file of `/report` for a problem report
- After deleting a plan or a date in its list, or after Cancel, the list is shown again, so you can delete the next one at once. Below an alert nothing changes

### Fixed

- A tap or a command ended with "The command failed: httpx.ConnectError" when Telegram could not be reached for a moment. CaSa now tries again after 1 and 3 seconds, but never when a message could come twice. If it still fails, a plain sentence says what to do
- Texts that did not match what CaSa does: the page of the plans promised a message at the buy zone (it comes when the price turns up after it), the Guide said it suggests a plan only with a real chance, and saved dates always named 08:00, also with another time in `config.ini`
- `/status` never said that the daily analysis of the stocks was overdue. It does now, and a weekend does not count as a delay
- `/status` showed ✅ for errors in the log, however many there were. New errors of the last 24 hours are now marked with ⚠

## [0.1.43b8] – 2026-12-25 (beta)

### Changed

- **`/notifications` shows the state at a glance:** each button says how it is set ("Watchlist: 24 of 32 on", "Dates: 3 upcoming"), and the pages open in the same message. **Buy and sell plans** and **Dates** are short lists now: a tap shows the whole entry, with a button to delete it. An entry CaSa cannot use stands on the button
- The buttons **Assets** and **Plans** are now called **Watchlist** and **Buy and sell plans**. The typed commands `/smart_alert`, `/smart_alert_config`, `/plan_alert` and `/event_alert` answer as before
- **Guide (API)** now gives a plan to save whenever there is a price worth watching, as Guide (File) already does. While your rules do not allow a purchase, a line "No purchase yet:" says why; a weak ratio or a high risk class no longer removes the plan, and the answer no longer asks you to watch a price yourself. A day to check again comes as a date to save

### Fixed

- After `/restart` a note that is meant to come once could come again: a new listing, a failed asset, the breakout of a plan and the yearly check of the 5-year plans

## [0.1.43b7] – 2026-12-25 (beta)

### Fixed

- An asset without data was reported after every analysis, a coin up to 24 times a day. CaSa now names it once a day, and again when it had worked in between; the message says what is missing meanwhile and what to do
- A fault in the program itself reached the chat as a Python error such as `KeyError`. The message is now in plain words and names `/report`; the details stay in the log
- Two alarms of one asset in the same run: when the first could be sent neither with its chart nor as text, the second was never sent. It goes out now, and the first is decided again with the next analysis
- A stop of CaSa while the alarms of a run went out (an update, a power cut) could bring the first of them a second time after the restart. CaSa now notes an alarm as sent when it is handed over, asset by asset

## [0.1.43b6] – 2026-12-25 (beta)

### Added

- The **Strategy check (File)** can come by itself on the first day of a month: `/notifications` → **Reports** → **Strategy check (File)**, on, silent or off, with the language of the answer. It is off at first, and the file comes into your own chat only

### Changed

- The menu command `/alert` is now called `/notifications`, like the page it opens. `/alert` and `/alerts` still work when typed

### Fixed

- `/help` still said that this menu has four buttons, and did not name Reports, Remove asset, several assets in one line and the Strategy check
- A newly listed asset with fewer than 26 trading days was reported as a failed analysis after every run, and `/analyse` answered "Command failed". CaSa now says once how many days are missing and that it works by itself afterwards

## [0.1.43b5] – 2026-12-25 (beta)

### Added

- **Reports** (`/alert` → **Reports**): the regular messages of CaSa can each come with sound (**On**), without sound (**Silent**) or not at all (**Off**): the evening summary, the weekly trading result, the monthly report and the note about a new version. All four are on, as before. A choice is saved in the new section `[reports]` of `config.ini` and applies to the next message, without `/restart`. `/overview` and `/update` still answer when you ask. Alarms, plan alerts, date reminders and messages about a problem are not part of it. An older version of CaSa ignores the section
- `/new_asset` takes several symbols in one line, for example `/new_asset SAP.DE TSM EUNL.DE` (at most 10): CaSa checks each one, shows what it found and what it leaves out, says how many assets would be on, and saves all of them with one tap. Without the kind in front, Yahoo Finance says whether a symbol is a stock or an ETF; with the kind, a comma separates the symbols (`/new_asset crypto cardano, polkadot`)
- **Strategy check (File)** (`/strategy`): one file about your whole list for an AI app, with your strategy text, your risk profile, your targets and CaSa's figures for every asset. The AI checks the strategy and the list and looks for at most five new assets, which you can add with `/new_asset`. Shares, profit and loss are in percent only; no quantities and no euro amounts of your positions are in it. CaSa collects the figures one asset at a time, so alarms and commands go on meanwhile
- **Remove asset** (`/alert` → **Assets**): takes an asset out of `assets.ini` after a question, with the file from before kept as `assets.ini.bak`. An asset you still hold is not removed, because its loss limit would no longer be checked; a plan, a date or a target weight of the asset is named and stays

### Fixed

- `/new_asset` accepted symbols with `=` (futures such as `GC=F`), but `assets.ini` read them as another symbol. They are now refused with a hint at an exchange-traded commodity
- The Guide request said that the company figures are compared with "about 100 large US and European companies". It now names the real group: the companies of the same sector in CaSa's list of about 330, about 30 per sector. An unchanged `ai_prompt.txt` is updated by itself

### Changed

- The menu `/alert` is headed "Notifications" and has a fifth button, **Reports**. The buttons Assets, Signals, Dates and Plans are unchanged
- The monthly report has its own switch: it comes on the first day of a month also when the evening summary is switched off
- `/status` names a regular message that is switched off instead of its next run

## [0.1.43b4] – 2026-12-25 (beta)

### Added

- A small file `version_history.csv` in the folder `data`: one line each time CaSa starts with another version (date, time, the version and the one before). It is never cut, so a later look at the alarm journal can tell which version was running on a day

### Fixed

- **An alarm can no longer get lost in a restart.** While Telegram could not be reached, an alarm waited only in memory. An update or a power cut in that time dropped it, and because CaSa had already noted it as sent it did not come again (the loss limit reports only on the day it is crossed). Alarms, infos, plan alerts and date reminders now stand in the folder `data/outbox` until Telegram has confirmed them. After a restart they go out first, with the line "Sent late". After 7 days without a connection CaSa gives them up and names them in one message
- An alarm whose chart cannot be drawn (a full disk, for example) now comes as text instead of not at all
- Plan alert: when a plan ends at its stop, a short form of the message is saved before the plan is marked as ended, so the exit is reported even if CaSa stops in that moment. If `planalert.ini` cannot be written just then, the stop is checked again at the next hourly check instead of a day later
- An alarm that Telegram refuses is now named in a short note with its first lines instead of only in the log; an alarm that could not be sent for a reason that passes (too many messages at once, a fault at Telegram, the bot blocked) is tried again instead of being dropped

### Documentation

- [Backtest](docs/backtest.md): the box at the top now says in the author's own words what CaSa is used for, and that the ratings of the AI are not part of these tests (the Guide journal checks each one 4 and 13 weeks later)
- [Backtest](docs/backtest.md#what-else-was-tried): one more idea tested without a result: an order of events before a fall (a new high, unusual activity, lost momentum, a fall alert, the end of the rising phase). It comes about as often in coin-flip prices, and the price did not fall afterwards
- [Glossary](docs/glossary.md#phases-beta): two new answers on the phases band: how to read it (it describes the past weeks and names a new phase late) and why an alert and the phase can disagree. The figures come from a new test on past prices. It found no reliable improvement of the alerts from the phase ([What else was tried](docs/backtest.md#what-else-was-tried)), so nothing changes in the alerts

## [0.1.43b3] – 2026-12-25 (beta)

### Changed

- **Guide (File)**: the plan alert watches the price for you again. Whenever there is a sensible level to watch, the answer has the block to copy, also when your strategy still says "wait". A line "No purchase yet:" above it names what is missing. This replaces the rule of 0.1.43b2 that left the block out
- Guide (File): the day to check again is now a line of the dates block, so CaSa reminds you
- Guide (File): the summary says at once what is attractive and which rule does not allow a purchase yet. At most three tables, the phase of the price with its first day, and alternatives only from companies that are not in your list yet
- Guide (File): shorter, about 2,000 words in all. The AI still checks everything, but the article only takes what matters for the chance, the risk, your plan or your portfolio
- Guide (File), for an asset you hold: keeping, buying more, selling a part and selling everything are kept apart, each with its own condition. When the note of your plan is unclear, the answer brings the same prices with a corrected note
- Guide (API and File): the growth of the revenue names its fiscal year

## [0.1.43b2] – 2026-12-25 (beta)

### Changed

- **Guide (File)**: the part "Does it fit your strategy?" is now a short review of your portfolio. It keeps your shares today and your targets apart, says whether the company adds something or doubles what you have, and ends with "Keep the targets" or a possible change that adds up to 100% again
- Guide (File): no plan block "only to watch" any more when the possible loss is larger than the room up; then the answer says "No plan" with the reason

### Fixed

- Guide: after the yearly results of a company the profit estimate of the finished year could stand under the new year. CaSa now compares Yahoo's two tables and takes the right figure

### Documentation

- [Situations from 1 to 31](docs/situations.md): every entry is written anew for beginners. It says in plain words what has happened, which opportunity or risk could follow, what would strengthen this view and what speaks against it. Two folded blocks hold the exact rules and what the tests on past prices showed, also when there was no test

## [0.1.43b1] – 2026-12-24 (beta)

### Changed

- **Guide (File)** now asks for an answer that reads like a magazine article: at the top what your own strategy foresees, a short summary, your plan, the dates and the most important figures; below it an article that explains everything step by step ([how the answer is built](docs/commands.md#how-the-answer-is-built)). Data, checks and rules are the same as before. Guide (API) is unchanged
- The line Situation at the top of a message: a tap on the number and name, for example `No. 9 Breakout`, opens their entry with picture and example, as in the folded part
- Guide: an investment risk class above your limit no longer stops a plan alert. The Guide suggests the plan as usual when levels and stop are clear, and adds a hint that the risk is above your limit. Whether a purchase fits your risk profile still stands in its own line
- License: GNU Affero General Public License version 3 (AGPLv3) instead of GPLv3. New: whoever lets others use a changed version over a network must offer them its source code. Nothing changes for using CaSa yourself. Versions up to 0.1.42 are now offered under the AGPLv3 as well; the rights given with their earlier license (GPLv3, the oldest MIT) remain

### Documentation

- New page [Name and logo](TRADEMARK.md): which versions are official, and when a changed version needs a name of its own
- Guide (File): the pages now show that you can ask follow-up questions in your AI app, with an [example](docs/commands.md#ask-follow-up-questions)
- The readme, the features and the FAQ now show how you learn the terms and how to read price moves while you use CaSa
- Situations from 1 to 31: each entry now also says how to read it, what may be behind it, what would support this and what would speak against it
- Situations from 1 to 31: "What 60% means" stands only where a situation has an early stage
- All pictures and animations of the pages have a light and a dark version and follow the light or dark mode of GitHub. The logo stays as it is
- New animation "A typical day with CaSa"; the comparison names which tools allow follow-up questions to an AI (not graded)

## [0.1.42] – 2026-12-24

The test versions 0.1.42b1 to 0.1.42b15 as one stable version.

### Added

- **Chart Activity** replaces the chart score: one number from 0 to 15, for example `Chart Activity: 8/15 (unusual)`, says how unusual today's chart is compared with the last 100 days of the same asset. It has no direction and is no rating. It adds up how far RSI14, SMA7, VMA7, ROC5 and VROC5 are at the edge of these 100 days (outer 10, 5, 2 % = 1, 2, 3 points; volume only when high)
- **Situation (beta)**: a line in the daily analysis names what is happening, with a fixed number from 1 to 31: `No. 9 Breakout`. The folded part has the figures, the first day, what the name means and all other situations of the day. Some announce themselves with a percentage: the part of the way that is done, not a probability. Each name has its picture and example in [Situations from 1 to 31](docs/situations.md). Situations are descriptions, no signals, and start no alert
- **Phases (beta)**: the line Situation and the band above the chart say whether the price is in a rising, falling or sideways phase. On 15 real charts kept for the final test the method named the whole order of the phases on 9. The newest phase can still change with the next days
- `situations.csv`: all situations of every finished trading day. It stays on your device
- **Risk profile** for the Guide: cautious, balanced or risk-taking, chosen with `/strategy` → Risk profile. The rating stays the same for every profile; a second line says whether a purchase fits yours. Your own rules and your loss budget come first
- **Strategy fit** in the Guide, for single companies and only with rules or targets in `/strategy`: Good, Limited, Poor or Insufficient data. It says whether the company belongs into your portfolio at all and compares it with your world ETF. For this the Guide request holds the list of your stocks and ETFs with target and share **in percent** (no amounts, no crypto), see PRIVACY.md. A line `Comparison ETF: ...` in the strategy text chooses the ETF. The last answer is kept in `strategy_fit.json`
- `/strategy` → **Strategy text**: read your own rules in the chat and change them. The file before the change stays as `strategy.txt.bak`
- **Hourly chart**: a button below `/analyse` sends the last 100 hours of a stock or a coin as candles, built like the daily chart, with support, resistance and volume profile of the last 450 hours. For a coin without a price at Binance it is a line. Only a picture, no signal
- **"CaSa cannot start"**: when a damaged file stops the start, one Telegram message names the file, the line and what to do. Before, only the log had it

### Changed

- **The bars** are a rating in five steps: a full green bar is always good, an almost empty red one always bad. The text behind the bar says the same, for example `<83%` = lower than on 83 % of the days. The lines vsSMA200 and vsIndex end with a word; a line without a rating shows a dash
- **What do these indicators mean?** (folded part of a message) is shorter: lines that belong together share one text, and a colour is explained where it surprises
- The signal "Score>6" is called **Activity>6**. It looks at Chart Activity alone, on days up and down and in every trend, and has no direction: no "worth a look", never marked as important; the alarm journal writes `none` as its direction. It comes about 7 instead of 2.6 times a year per asset. The key `score8` in `config.ini` and its settings stay (stocks: info, crypto: alarm)
- **Oversold** follows a day with Chart Activity above 6 whose figures point down. It comes about as often as before, but often on other days
- The mark "important" of an alarm looks at Chart Activity and the direction of its figures
- Daily charts: the volume bars show on the left how many times the usual volume was traded (`1×`, `2×`, `3×`) and next to the last bar the amount. A dashed line marks the usual volume
- The button "1 year chart" below `/analyse` is called **Yearly chart**
- The chart of an hourly message (crypto) shows candles instead of a line when Binance has the coin. Figures, zones and alarms are unchanged
- The risk line has the form `Investment Risk: 5/7 (medium-high)`
- The evening table "Daily Screening" shows Chart Activity and the situation. This table and `/portfolio` are complete again with the first daily analysis after the update
- `/strategy` shows a button with name and % only for the stocks and ETFs that have a target; **➕ Add target** opens the list of the others
- Every list of assets to tap is in alphabetical order; the order of `assets.ini` stays as it is
- Pictures and tables in Telegram are readable on a phone without zooming: larger small print, narrower journals, shortened names in button lists
- **The Guide request holds everything a message shows**: every situation of the day with its first day, since when the phase lasts and why it can differ from the market phase, the place of the RSI among the last 100 days, and how many times the usual volume was traded on the last day. It says when the profit includes dividends
- Guide: when your entry pattern has everything your strategy requires, the answer says "Your entry pattern is complete". The note of a suggested plan says when your rules already allowed a small first part
- With your own `ai_prompt.txt` the log names the data your version leaves out
- Entries of the alarm journal from before keep their old number. After "Back to stable" to 0.1.41 or older, the monthly report counts an entry of Activity>6 as a sell alarm

### Security

- A failed command is written to the log without its text: it could hold your own rules or a purchase, and the last lines of the log are part of a problem report (`/report`)
- The reason of an earlier strategy fit is marked in the Guide request as an earlier AI answer, not as one of your rules

### Fixed

- **An asset deleted from `assets.ini` no longer stops all plans and dates.** Its plan in `planalert.ini` or date in `events.ini` made CaSa leave out every plan (with its stop) and every reminder, and Telegram could not delete the entry. Now only this entry is left out, one message says what to do, and `/plan_alert` and `/event_alert` show it with its delete button. The same for a plan or date with a missing or wrong value
- The message about a file that cannot be read comes once instead of every hour, in plain words with the line and the solution
- A damaged journal, `ai_prompt.txt` or `plan_meta.json` no longer stops the start or the plans
- `plan_meta.json` is written as a whole: a power cut cannot leave half a file

### Documentation

- The pages on GitHub are laid out for phones, and the glossary answers the questions a message raises with small examples and pictures
- Backtest of Chart Activity and its two signals (8 variants, ten years, 134 assets): no edge, as before. The older depot tests also play the signals of one day in random order
- Some pictures of the glossary and of the situations show their course as an animation; with reduced motion the still picture stays
- Comparison: a new part on finding rising, sideways and falling phases, measured on 30 charts against public methods, with its limits
- Every page was checked against the program for this version; outdated examples and settings were corrected

## [0.1.41] – 2026-12-22

The test version 0.1.41b1 as a stable version.

### Changed
- `/portfolio` is a menu with three buttons, in the look of `/alert` and `/settings`: **Overview** (what `/portfolio` sent before, typed: `/overview`), **Transactions** and **Strategy**. **⬅ Back** below Transactions and Strategy shows the menu again
- **Transactions** (`/transactions` without an asset) shows all transactions at once, below them the buttons **Buy**, **Sell** and **Sell all** (as `/record`), **One asset** and **⬅ Back**. Before, it asked "Which transactions?" first
- The command menu lists five commands instead of eight: `/analyse`, `/alert`, `/portfolio`, `/settings`, `/report`. `/record`, `/transactions` and `/strategy` still work when typed

## [0.1.40] – 2026-12-22

The test versions 0.1.40b1 to 0.1.40b4 as a stable version.

### Added
- `/new_asset` (also the button **➕ New asset** below the list of assets: `/alert` → **Assets**): adds a stock, ETF, commodity or coin to `assets.ini` in Telegram. CaSa asks for the kind and the symbol, saves only a symbol it gets a price for, shows price, currency and name, and asks whether the alarm analysis is on or off. In one line: `/new_asset stock SAP.DE SAP` (the name is optional). The file from before is kept as `assets.ini.bak`
- A way back in the menus of the bot: **⬅ Back** below the pages of `/alert` (Assets, Signals, Dates, Plans) and of `/settings` (Pause, Demo, Privacy) shows the menu again; in `/new_asset` it leads back to the choice of the kind
- **✖ Cancel** where a choice had none: "Delete which plan?" and "Delete which event?", the language question before a Guide, and the choice of an asset for `/analyse`, the Guide and `/transactions`
- Plans can watch a breakout: `break-above = <price>` in the one-line form or the block of `/plan_alert` (and in a plan the Guide suggests) sends one message "Breakout" after the first finished daily close above that price. It needs a stop-plan below it, lies above the buy-zone and below the sell-zone, and a price already above it is refused. CaSa keeps it next to `planalert.ini` (in `plan_meta.json`), so an older CaSa still reads the plans
- Guide: it may suggest a breakout plan only when the stop rests on a confirmed low; with a low that is still provisional it writes "No plan:" and names the day from which the low would count as confirmed. Room and risk of such a plan are computed from `break-above`
- Guide journal: every answer of the Guide (API) records what it did about a plan (suggested, unchanged, none, or a block that could not be saved) and the Guide's reason; the monthly report says how often a plan was suggested. An older `guide_journal.csv` gets the two columns at the start (`guide_journal.csv.bak` is the file from before)

## [0.1.39] – 2026-12-22

### Added
- Plans can sleep until a day: `active-from = DD/MM/YYYY` in the one-line form or the block of `/plan_alert` (and in a plan the Guide suggests). Before that day CaSa checks none of the three prices and sends no message; the list shows "sleeps until …". On that day one message "Plan active" comes with the current price and its distance to the three prices
- A plan that wakes up starts fresh: a price above the buy-zone sends no "Turn up" until it has visited the zone again, and a last daily close below the stop-plan ends the plan at once ("Ended before buying")
- Only a purchase plan of an asset you do not hold can sleep; when you buy the asset in the meantime, the plan becomes active at the next check
- **Report a problem:** the command `/report` gives a link that opens the bug report form on GitHub with your CaSa version, computer and Python packages filled in, and the file `casa_report.txt` with the last 150 log lines, in which keys, amounts, prices and percentages are replaced. CaSa itself sends nothing to GitHub
- GitHub: forms "Report a problem" and "Suggest an idea" instead of an empty issue; a security problem is led to the security policy. The start message ends with a third link, "Suggest an idea"
- Windows: `install_casa.bat` asks whether you want the stable version or the test version (beta) when a beta newer than the stable version is out; Enter takes the stable one
- `/update` while a beta version runs (CaSa image for the Raspberry Pi): a button **↩ Back to stable** goes back to the newest stable version after one question and switches beta versions off (`betaupdates = no`)
- `/status`: when a Python package is not the tested version, a button **🔧 Install tested versions** installs the versions of `requirements.txt` and restarts CaSa (CaSa image for the Raspberry Pi; the CaSa version stays)
- `/status` on a Raspberry Pi 5: a line with the average power since the start, e.g. "Avg power since start about 2.6 W"

### Changed
- All pictures (chart, daily screening, daily P&L, trading result, transactions) use one font, Inter, which is part of CaSa (folder `fonts`), the same green and red, a real minus sign and a space before the currency sign; a shortened name keeps a clear gap to the value next to it
- Trading result picture: three figures on top (realised, unrealised, total), and the open positions as their own column "Now" next to the weeks instead of on top of the current week; the figures below the picture are folded as "Details" (tap to open)
- Daily P&L picture: share and target weight in two columns, and a new column **Action** with INCREASE or DECREASE when the share is more than half a percentage point away from your own target; the bars of the 1D contribution are gone. The line about the dividends below the picture is short, e.g. "Dividends: 76.83 €"
- Transactions picture: wider, with more room for the name, so that fewer names are shortened
- Guide: the request says that having no saved plan is never a reason against a new plan, and that a "No plan:" sentence names its reason (also in the appendix of the request for an AI app)
- `/status`: the next run of the hourly analysis is named "crypto hourly analysis", because it runs for cryptocurrencies only; a Python package that is newer than the tested version is named as "newer than tested" instead of "update"
- The command menu describes `/settings` with "Status, update, restart, pause, privacy"
- Windows: `install_casa.bat` no longer puts an older version over a newer CaSa without asking ("Go back to the older version …?", Enter keeps the program files)
- Roadmap: three ideas of the old list on GitHub taken over (Docker image, setup in Telegram, reminder after one year)

## [0.1.38] – 2026-12-22

### Added

- Guide, follow-up: when an asset already has a plan or an earlier Guide answer, the Guide says what was expected, what happened since, what that confirms or refutes and what is still open. For this CaSa keeps, in the new file `plan_meta.json`, the price and time when a plan was saved, the plan's last message with day and trigger and the prices of the plan it replaced (`planalert.ini` is unchanged, so an older version still reads it), and passes the last Guide verdict and your saved dates (also those of the last 14 days). A plan that stays as it is gets "Plan unchanged:" instead of a new plan
- Plans are not overwritten silently: `/plan_alert` and "Save as plan" show old → new first and `/plan_alert` asks (Replace plan / Keep the old plan); the same plan again saves nothing; a Guide answer written before the plan was changed does not overwrite it
- Guide, opportunity rating: the Guide rates the situation for the next three months as Attractive, Balanced, Unattractive or Insufficient data instead of answering Buy, Wait, Hold, Add or Reduce - a judgement from four questions (business, valuation, room up, risk), never an instruction; a ratio above 1 alone does not make a situation attractive. "At a glance" shows it with CaSa's own lines: `Price condition` (No plan, Not yet met, Met, Invalidated, Unable to verify) and, with a stop-plan, `Potential`, `Downside to stop`, `Risk distance` in daily ranges and `Potential/risk ratio` - computed by CaSa, also for a suggested plan
- A Guide opened from the button of an older plan alert keeps that alert: every plan alert has a number of its own in its Guide button, the answer starts from exactly this alert and names what happened since; when CaSa no longer has the alert (the plan was replaced), the answer says so and links nothing
- The Guide request leaves out rules that cannot apply: no crypto rules for a stock, no company rules (quality line, Lynch type, insiders) for a cryptocurrency or an ETF, no follow-up rules for a first answer, no buying-strategy rules without one
- Guide journal, method 2: `guide_journal.csv` records the rating, first answer or follow-up, the price condition, the ratio, the lowest and highest close on the way to the 4- and 13-week result, for stocks also the lowest low and highest high inside the trading days, and whether a daily close fell below the stop-plan of that day's plan within 13 weeks; the report shows the ratings with the average interim loss, counts repeats and says how many plans would have ended on the way. Old rows stay (method 1, their own table); the file is converted at the start, the old one is kept as `guide_journal.csv.bak`
- A saved plan keeps the Guide's rating of the day it was saved (`plan_meta.json`; Guide (File): optional line `rating =` in the plan block)
- Chart: the legend at the bottom right shows your average buy price as "E" for an asset you hold (only there, no line in the chart)
- Stock splits and plans: after a split CaSa converts buy-zone, sell-zone and stop-plan of a plan to the new shares and tells you (the plan before it stays as `planalert.ini.bak`); a plan you changed by hand since CaSa last saw it is left alone
- Guide (API): below the answer "Sources named in the answer" with links to the pages of the web search whose publisher the answer names, when the answer carries no citations
- Stocks: a line "Company" in the head of alarms, `/analyse`, plan and date alerts, e.g. "strong quality, high valuation": two words for the four company lines (Profit, Safety, Growth, Price). The same words stand as headlines over these lines in the folded part. Information only: it changes no alarm and no score, and the folded part says that these figures did not tell good alarms from bad ones in CaSa's test
- A "Sponsor" button on the GitHub page of CaSa, and a link "Support CaSa" next to "CaSa on GitHub" at the end of the start message
- A page [Privacy](PRIVACY.md): what CaSa keeps on your computer, what it sends to which service (with the privacy policy of each one), what the Guide request holds, how to send less and how to delete everything
- A page [Security and your data](docs/security.md) and a security policy (`SECURITY.md`): how CaSa protects your keys and records, where that ends, and how to report a problem in private
- `/settings` → **Privacy**: two switches that hide the amounts of your positions, one for CaSa's messages and one for the Guide request. With a switch on there is no quantity, no average cost and no euro amount of a position: profit or loss and the share of your portfolio in percent instead, charts as for a watched asset, the evening table in percent, no weekly trading result, no value in the log. Both are off at first (`config.ini` `[privacy]`). `/record` and `/transactions` still show what you recorded

### Changed

- Guide: the two middle sections get their own headline for the asset instead of "Why" and "What speaks against it"; one main judgement runs through the answer; a term of CaSa's messages may follow its plain description once in brackets ("fell unusually fast lately (RSI 28)")
- New layout of every analysis message: "In short", then `Chart score: 3/10 (low)` and - in `/analyse`, plan and date alerts - `Investment risk: 6 of 7 (high risk)` below each other, then the whole table of figures, visible. The paragraphs of sentences moved into a folded part "What do these indicators mean?": one description per line of the table under the same number, with the value, where it stands, a rating in a word (positive, neutral, negative: the colour of its bar) and what it means. Below it "Why is the chart score 3/10?" says what raises and lowers the score today
- Chart of an own position: the price line is red below your average buy price and black above it; the red or green area and the line at the buy price are gone. The two EMA lines are lighter, and the vertical lines at the date marks are gone
- The chart score has a word again, for the number: low (1–3), medium (4–7), high (8–10)
- Trend and entry are told apart in line 1: a price far above its 200-day average is good for the trend and less attractive for an anti-cyclical entry; a fall is interesting only after a bottom and a confirmed recovery
- Lynch type, Chart score, Investment risk and the name of each line link to their part of the glossary
- Company lines: an operating loss says that EV/EBITDA cannot tell whether the stock is cheap or expensive ("no rating"); a high insolvency risk next to such a loss says that losses weigh heavily in this model
- The market figure vsIndex is shown in percentage points (`+7.9pp`)
- **Price levels** below `/analyse`, plan and date alerts and the Guide answer: only the prices of your plan (sell-zone, buy-zone, stop-plan) around the price now. Resistance, support and your average cost are left out - they are in the chart - so an asset without a plan has no such block
- `/analyse`, plan and date alerts: the lines on the investment risk and the market stress moved into the folded **What do these indicators mean?**; your position (value, loss to the stop-plan) stays open at the end under **Your position**
- Guide: the answer addresses you as "you", names a source as publisher and date, keeps a share of the 350 words per section, and says when a break it names is not one of the three CaSa checks
- Readme: the animation "A typical day with CaSa" with the Guide's assessment
- Backtests: the release counts the overlap of the weekly results (fewer independent weeks, a higher hurdle); no decision on the alarms changed
- Messages: the paragraph "Why is the chart score …?" below the table is gone. The descriptions of the lines of the score still say whether each raises or lowers it today, and the [glossary](docs/glossary.md#chart-score) explains the score
- The company lines of the table stand in the order Profit, Safety, Growth, Price (quality first, then the valuation)
- Backtests: an alarm is released only when it also holds against the market on the same days, not only against an ordinary day of the same asset. No decision changed: no alarm is released
- Python packages: every installation and update now installs the exact versions CaSa was tested with (they now stand in `requirements.txt`) instead of the newest ones, so an update brings no untested package. `/status` compares with these versions and no longer reports a newer release on PyPI
- The monthly report of the alarm journal has no column "test" any more: it was always empty, because no alarm passed the backtest
- Unused code removed: five indicator columns that nothing read (Diff EMA, Fast EMA Slope, Mom10, VMom10, VWMA20), the functions `google_trends`, `load_csv` and `save_csv`, a field of the asset data
- The investment risk (class 1–7) stands below the chart score in every alarm and info, also for watched assets and in the hourly alarms of cryptos; before only in `/analyse`, plan and date alerts. The folded part has the block "Risk" with the comparison with the world stock market and the largest fall of five years
- CaSa computes the investment risk of all assets once a night and keeps it in `data/risk_cache.json`; it survives a restart, and an alarm loads nothing for it. Without a class the line says "not available" (with the reason when the price history is too short), and the alarm is sent anyway
- `/analyse`: the reply "Daily analysis for … queued" says when the night data of the asset is not loaded yet and the answer can therefore take about a minute longer
- The internal score counts the 5-day move (ROC5) once instead of twice and runs from -15 to +15 (before -18 to +18). So that the two signals built on it come about as often as before, their limit is 6 instead of 8: "Score>8" is now called "Score>6" (the setting `score8` in config.ini keeps its name), and "Oversold, turning up" asks for a score of -6 or lower. The chart score 1–10 can shift by a step
- Backtests: a depot test now plays the signals of one day in 100 random orders and decides on the middle run (the order of the list decided before which signals were bought); two new lines describe a trade test: the costs at which nothing is left, and the result when bought one day later
- Glossary: every computed figure ends with "How it is computed", the formula as CaSa uses it (chart score, investment risk, the figure list, the company lines, P&L)
- The whole documentation reworked for beginners: each page starts with a short overview, examples and tables follow, calculations and special cases are folded. [Features](docs/features.md) by what you want to do, [alerts](docs/alerts.md) along one example message, the [glossary](docs/glossary.md) with one scheme per figure and nine new entries, [commands](docs/commands.md) by topic with an example each, [configuration](docs/configuration.md) with a table "what do you want to change?", [installation](docs/installation.md) with the expected result after each step and "your first 10 minutes", a shorter readme
- Readme: "Latest Version" lists what the updates of the last two months brought, in plain sentences; the optional CoinGecko key and the update check are named
- Readme: a short section "Support CaSa" about who builds CaSa and how to support it
- docs/alerts.md: a new picture of a message in Telegram with today's layout, and, in the section on the chart, a picture of a chart and an animation that builds it in twelve steps; roadmap: what was built in December, and four new ideas

### Fixed

- Alarm journal and Guide journal: a result after a stock split is computed from the start price in today's shares (a 10:1 split was booked as -90 %; the Guide journal also saw a broken stop)
- `/event_alert`: a dates block pasted with its code formatting (as copied from a Guide answer) got no answer, because Telegram does not see a command in it. CaSa now reads it like a typed command, as it already did for `/plan_alert`
- Security review of the whole program, nothing was found that was used or could be used from outside; tightened:
  - The Telegram bot read `config.ini` with other rules than the main program: a comment after the token in the same line became part of the token
  - A key or token is now also replaced in every message to Telegram, not only in the log (an error text of a faulty `config.ini` quotes the line); CoinGecko keys are recognised by their form as well
  - What a button sends back (asset of a transaction or of a target weight) is checked against your assets before anything is written
- Installation guide: open the address with the bot token in a private browser window

## [0.1.37] – 2026-12-21

### Fixed
- The button **⬆ Update now** refused a beta version ("is not a version such as v0.1.20"): it now accepts beta tags such as `beta-0.1.38b1`

### Changed
- The start message and `/status` name the update channel only while a beta version runs; with a stable version the line is left out, also with `betaupdates = yes` (`/update` still names the channel)

## [0.1.36] – 2026-12-21

### Added
- Beta and stable versions: a beta is called `0.1.37b1`, `0.1.37b2` ... and comes before its stable version `0.1.37`. Everyone gets stable versions only; with `betaupdates = yes` in `[beta]` of `config.ini` the update check also offers beta versions and, later, the stable version that follows. Never a step back to an older version. The start message, `/status` and `/update` show `(beta)` and the update channel

## [0.1.35] – 2026-12-20

### Changed
- Chart: the Bollinger Bands are two thin grey lines with a lighter area between them, so they no longer compete with the price line and the red area below the buy price
- Phase band (beta, `phases = yes`): flatter and calmer - no dark lower edge, no rounded ends, lighter text, a thin line where one phase ends and the next begins; the phases are found as before

## [0.1.34] – 2026-12-20

### Fixed
- Score: heavy volume with a price that has no clear direction no longer counts as a rise. Until now it added up to 3 points for the 5-day move and up to 3 for the 7-day average (on about 15 % of the days, on average 2 points); one stock reached a chart score of 10/10 with a flat price this way. Now volume counts only together with a direction of the price, and the bars of VMA7 and VROC5 stay yellow without one. About one in seven Score>8 signals came from this and no longer appears
- Figure list: the highest value of the last 100 shows `>99%` instead of `>100%`

### Changed
- The "Price score" is now called **Chart score**: it rates the chart figures RSI, momentum and volume against the last 100 days, not the price itself. Nothing else about it changed
- No word behind the score any more (0.1.33: weak, medium, strong) - a low RSI after a fall also raises the score, so "10/10 (strong)" could stand above a falling price. Instead the last sentence of its paragraph says what counts today: "Raises the score: … Lowers it: … No effect: …"
- Trigger line of Score>8: "High chart figures together (RSI, momentum, volume), price above the 200-day average"
- Market paragraph: every number with its time span - "On the last trading day …", then "Over five days Apple (−0.8%) did 4.2 points worse than the S&P 500 (+3.4%)"
- Company paragraph: positions in the comparison list are worded as such ("earns less gross profit on its assets than most large … companies" instead of "has low profitability"), the insolvency risk is called estimated, EBITDA is no longer called operating profit, the valuation of line Price is named with its basis ("25x on the last 12 months") next to the value on the last yearly accounts, and the sector has one name in the whole message
- Readme and docs: the two ways to ask an AI (free file, paid Claude API) told apart; quick start for Windows with an example line for `assets.ini`, the demo explained and a first real analysis as step 8; data sources and currencies in features.md in short separate points

## [0.1.33] – 2026-12-20

### Added
- docs/installation.md: a quick start for Windows in seven steps above the full guide

### Changed
- The trigger line of the signal Score>8 says it in words: "Several chart figures turned strong, price above the 200-day average" instead of "Score > 8" - next to "Price score 10/10" it read like one figure with two values. The signal keeps its name in the settings and tables
- A word behind the price score says how to read it: weak (1–3), medium (4–7), strong (8–10), as the investment risk has one (`Price score 3/10 (weak) · Investment risk 6 of 7 (high)`)
- When trend and price score seem to contradict each other (trend up with a weak score, trend down with a strong one), one sentence below the scores says that they look at different time spans
- Without enough history for the price score the message says "not available yet" instead of showing the internal score
- Readme: a shorter introduction that names ETFs and says "no automatic trading"
- docs/alerts.md and Features: who gets a signal is described as the default that can be changed per signal (`all` or `portfolio_only`), assets are switched with `on`; Features says clearly that a sell-zone message can come during the trading day while the turn up and the stop need a finished daily close

## [0.1.32] – 2026-12-20

### Added
- Readme: "A typical day with CaSa" below "Why CaSa?" - the reminder at 08:00, a signal after the European close, the evening summary and the check after the US close
- docs/glossary.md, linked under "Learn More", in the FAQ and in docs/alerts.md: the short names of the messages in plain words (Lynch type, trigger, 100d/100h, Score > 8, price score, investment risk, every line of the figure list, FIFO, P&L, loss limit, the plan's prices, backtest, edge)

### Changed
- Layout of the messages: one headline per paragraph with the numbers of its figures - Trend (1, 2), Price score (3–7), Market (8), Company (9–12). The price score now stands above the figures that count for it (RSI14 to VROC5) alone; above all paragraphs "Price score 3/10" next to "the trend is up" read like a contradiction. Below "In short" the score stands on its own line, in `/analyse`, plan and date alerts with the investment risk next to it (`Price score 3/10 · Investment risk 6 of 7 (high)`); the block at the end of these messages is called "Risk" (was "At a glance"; the Guide answer keeps "At a glance")
- Stop of a plan for an asset you hold: the message says "Your planned exit level has been breached: review your position and decide whether to follow your planned exit." instead of "Plan failed: sell as planned, do not average down." - CaSa names what happened and leaves the decision to you
- docs/backtest.md: the first sentence says what the tests found (no reliable evidence of an effect; smaller effects may exist) instead of "Short answer: no", and no longer calls an alert with a proven effect a recommendation
- FAQ and Features: one table of when a message comes for buy zone, sell zone, stop and loss limit (the stop counts at the daily close, the loss limit is a percentage loss of a position); the price score compares with 100 days or, in the hourly crypto analysis, 100 hours, and 9/10 is not a 90% chance

### Fixed
- FAQ: the licence is GPLv3 (it said MIT)

## [0.1.31] – 2026-12-20

### Added
- docs/faq.md, linked under "Learn More": short answers on costs, safety, the alerts and the score, AI and your data
- docs/commands.md: a table "What would you like to do?" above the list of commands
- docs/features.md: Guide (File) and Guide (API) side by side, and what data leaves your computer

### Changed
- Wording of the messages: an alarm no longer ends with "potential buy" or "potential sell" but with "worth a look" (rise signal) or "review your position" (fall signal; "a warning" for an asset you only watch) - no signal had a proven edge. Plan messages: "Sell zone reached" instead of "Take partial profits" as the title (the sentence below still names your plan), "Ended before buying" instead of "Setup cancelled". "Exit - sell, do not average down" stays: it is your own stop
- docs/alerts.md and the FAQ say in plain words what the price score and the investment risk class mean and what they do not (the messages themselves are unchanged)
- docs: a short summary ("In short") at the top of Features, Telegram commands, Alerts and Configuration; Alerts starts with a sample alarm and how to read it, Configuration with the least you need for two assets; on these two pages calculations and special cases can be unfolded
- Readme and docs: technical terms are explained in plain words where a page first uses them (e.g. support and resistance, EMA, volume profile, P&L, backtest, edge)
- Texts corrected where two pages said different things: stocks are analysed three times a day; the stop of a plan counts at the daily close; "every price signal" was backtested (chart patterns apart); macOS is not tested; the manual installation names the download step

## [0.1.30] – 2026-12-20

### Fixed
- Phase band (beta): the texts no longer overlap in the 1-year chart - a text that is wider than its phase is shortened (without the change, then the arrow alone)

## [0.1.29] – 2026-12-20

### Changed
- The version tags before 0.1.29 are no longer on GitHub: two old pictures were taken out of the repository's history, and the tags pointed at it. Installed versions update as before; an older version can no longer be installed by its tag. The Pi image is now under the release `pi-image-2`
- The update also takes a tag that was moved on GitHub (`git fetch --tags --force`)
- docs/alerts.md: the picture of the trading result is a sample with invented figures, in the current layout
- Readme: a short animation of an alert on phone and watch (recorded with the demo alarm) instead of the still picture

## [0.1.28] – 2026-12-20

### Added
- Demo alarm: Settings → **Demo** (or `/demo 30`) sends a sample alarm after 10, 30 or 60 seconds, to show CaSa or to record it. One well-known stock with its real chart and figures, the first line "Demo – not a real signal"; nothing from your portfolio, plans or journal, and the Guide buttons below it only explain themselves
- docs/backtest.md, linked under "Learn More": an article on the backtest of the alerts - how it was tested, the result per signal, the other ideas tried, the limits, what research says, and the conclusion (an alert is a notice, the Guide is further research, you decide)

### Changed
- docs/alerts.md: the backtest part shows the current result per signal (60 days, with the overlap of neighbouring weeks) and how to read "no proven edge"; the tables of the two earlier backtests are gone
- Backtests (not part of the program): every table also shows `t overlap` (the t value with the overlap of the weekly windows) and the excess a signal would have needed for the release; docs/dev/backtesting.md has a section "Limits of the method"

## [0.1.27] – 2026-12-20

### Fixed
- An error in a scheduled job (an analysis, the plan check, the evening summary, a reminder ...) no longer ends CaSa without a message: the error goes to the log, Telegram says "Scheduled job failed: ..." (once a day per job) and CaSa goes on with the next job
- Without a network at the start (e.g. the Raspberry Pi is faster than the router after a power cut) the Telegram bot keeps trying to connect; before, it gave up and CaSa stopped

## [0.1.26] – 2026-12-20

### Added
- `[beta]` in config.ini for features in test, both off until switched on: `patterntraining` (the pattern buttons, before `[patterns] helptrainingpattern`, moved at the start with its value; the old file stays as config.ini.bak) and `phases`: a band above daily charts with the rising, sideways and falling stretches of the shown days, the newest one "Unknown" until it is 25 days old (display only)

### Changed
- Update messages: a short link "What's new in 0.1.x" instead of the bare GitHub address
- docs/comparison.md: "Signals you can trust" split into openness about signals and proven effect (CaSa: 2.0 instead of 1.8, its backtests found no proven edge); Portfolio Performance, getquin, Finanzfluss Copilot and Scalable Capital added; TradingView, TradingAgents and Simply Wall St updated (facts as of 20/12/2026)

## [0.1.25] – 2026-12-20

### Added
- Checks of the loaded prices before any calculation: rows in date order, a day that Yahoo gives twice merged, rows dated in the future left out, a missing or implausible daily high or low replaced by the day's open and close for that day only, the age of the last price. Each finding is one line `Data note: …` in the message, in the AI request and in `/status`
- A last price more than 10 working days old (crypto: 2 days) sends no alarms and no Guide request; chart, value and summary stay, with the note

### Changed
- A missing volume stays unknown instead of 0 (no trade); with too many gaps in the last 20 days the volume signals are off and the score rates them neutral, the price signals run on
- Chart: the line with its time spans is shorter and stands below the chart, e.g. "100 day chart in USD, 250 day zones and volume profile" (a stock quoted outside the euro names the currency of its prices); every axis label in the font of the zone labels R1/S1
- Chart: no label "volume profile estimated …" any more when the profile comes from the daily ranges
- Sent alarms and today's date reminders are kept over a restart, an update or a power cut (`sent_alarms.json`, private): the same alarm of the same day is not sent twice, and the alarm journal records it once
- Market comparison (line "Market", vsIndex, the alarm and Guide journals): against an index that includes dividends (DAX, MDAX, SDAX, TecDAX, OBX) or a fund the stock counts its dividends too; it no longer looks weaker than the market on its ex-date
- Update: two messages instead of five - the message with **⬆ Update now** shows that the update runs, the start message of the new version begins with "✅ Update complete"

## [0.1.24] – 2026-12-20

### Added
- `/analyse`: the button **1 year chart** below the chart sends the chart of the last 250 trading days (crypto: 250 days), the time the zones R1/S1 come from, with the volume profile of the whole time – to see where the volume formed and how the price passed the zones
- Above each chart the time it covers, and the longer time of the zones and the volume profile, e.g. "Chart: 100 days · zones and volume profile: 250 days"

### Changed
- Guide: the growth the price assumes starts from the free cash flow of the last 12 months when they are newer than the last yearly accounts, names that period and says when this free cash flow was below half the net income (then the figure overstates the growth needed); the 5-year plan of a single stock says why it rather than more of the world stock market
- Chart: the volume profile counts the same history as the zones R1/S1 – the last 250 trading days in a daily chart, 450 hours in an hourly chart – and shows the rows of the chart's prices, so its peaks can be compared with the zones. The line and label of the price with the most volume (POC) are gone: the longest row shows it. The hourly bars are loaded for a year (stocks) or 260 days (crypto) the first time

## [0.1.23] – 2026-12-20

### Added
- **At a glance** at the end of `/analyse`, plan and date alerts and below the short verdict of the Guide (API): CaSa's own risk class 1–7 (the limits of the EU risk classes applied to the volatility of five years of daily closes in EUR; a class changes only after four months in another class), how many times as volatile as the world stock market (FTSE All-World, VWCE.DE), the largest fall of five years; for stocks the OFR Financial Stress Index; your position with the loss to stop-plan and in a fall like the largest of five years, in euro
- **Price levels**: sell-zone, resistance, your average cost, the price now, support, buy-zone and stop-plan, highest first, with the distance in % and in euro for your position
- AI prompt part A: the lines Personal risk, Investment risk and Market stress and mood (placeholders `{personal_risk}`, `{investment_risk}`, `{stress}`); an unchanged `ai_prompt.txt` is updated

### Changed
- Crypto Fear & Greed line: how many days the index has been in the same zone and how often it was lower since 2018
- Guide: the short verdict (at most 80 words) ends with when to check again – a condition and a date at the latest; the File version adds At a glance, keeps Details to at most six subsections and puts the plan block, the dates block, the last close and the sources into an appendix at the end
- Guide: checks that brought nothing relevant (e.g. big investors) are no longer described; a short last section "Checked, nothing relevant" names them
- Guide: big players weighed by the evidence - insider purchases outside the usual pattern count most, a new Berkshire position a little; index funds, hedge-fund 13F changes and ARK's daily trades are mentioned only when unusually large
- AI prompt for Bitcoin: the Fear & Greed line says what CaSa measured - about three quarters of its daily ups and downs follow Bitcoin's own price, and after a fall below 20 Bitcoin did no better over 60 days than on an average day
- Signals, score and figures use only finished trading days: the price of a running day (a stock during the trading hours of its exchange and 15 minutes after the close; crypto until 00:00 UTC; without trading hours from Yahoo: today) is no longer taken as a close. The value of the position and the daily P&L still use the current price; messages during a running day name the last close and the current price (`Figures on the close of … · price now … (intraday 15:02)`)
- Loss limit and the sell-zone of a plan stay price alarms with the current price and are marked `Intraday` while the trading day runs
- Stop-plan and turn up of crypto plans: the close at 00:00 UTC of each day (CoinGecko's value at midnight), no longer the last analysed price of a day
- Chart: the volume profile is built from hourly bars (stocks from Yahoo, crypto from Binance; kept in `data/hourly_bars/`) with as many rows as the data carry (40–150) instead of 24 rows from daily ranges; no gaps and no black ticks, the value area (70 % of the volume) darker, the price with the most volume (POC) as a blue line; without hourly bars it says "estimated from daily ranges"
- Chart: R1/S1 as a light band across the chart (the core of the zone), the next zones R2/S2 as thin dashed lines with lighter tags; prices on the right axis
- Stocks quoted outside the euro: signals, support/resistance, patterns, score and the chart use the prices of their exchange, converted with one rate (today's), so an exchange-rate move is no longer taken for a price move; the chart shows the exchange's currency on its axis and first in the legend, the euro value below; position, profit and loss stay in EUR at each day's rate

### Fixed
- VROC5 (volume trend over 5 days) is measured against the average volume of the 5 days: a sudden high volume could give a negative value and lower the score
- Days that Yahoo fills without trading (open = high = low = close = the close before, volume 0) are left out of the daily data; they lowered averages, volume figures and RSI

## [0.1.22] – 2026-12-14

### Changed
- Pattern buttons (`helptrainingpattern = yes`): **There is a pattern** and **No pattern** also below crypto daily charts. CaSa itself still does not look for patterns there; your answers are kept with the type `crypto`, so a pattern model can later be checked with and without crypto
- Pattern buttons: after an answer the button reads **Revise: <answer>** (before "Saved: ..."); a tap takes the answer back and shows the choices again

## [0.1.21] – 2026-12-14

### Added
- Chart patterns, for users who want to help train a pattern model: with `helptrainingpattern = yes` in the new section `[patterns]` of `config.ini` (added with `no` at the start) three buttons **Pattern: clear**, **borderline** and **wrong** below every chart with a pattern, and below a daily stock chart without one **There is a pattern** (it asks which of the six patterns you see) and **No pattern**. Your verdict keeps the chart (closing prices, pattern points and the image) in the folder `data/pattern_labels` – real judged charts to make a pattern model better over time. The chart and its text stay as before.

### Changed
- 🤖 Guide (File): no limit on web searches, and below the short answer a section "Details" without a length limit – every check with its result, the news with links, the figures used and the scenarios for three months (the file costs nothing per search or word). The Guide (API) stays as it is
- Chart patterns only in daily charts of stocks, ETFs and commodities: crypto and hourly charts are no longer searched. In blind checks most of their patterns were unclear or wrong (crypto 10 of 16 wrong), the daily stock patterns not (none of 16 wrong); hourly patterns are also far smaller than the patterns of the textbooks. Crypto and hourly analyses have no pattern sentence any more, and the Guide is told that patterns were not searched

### Fixed
- Chart patterns: the peaks (troughs, shoulders) must also be level compared with the pattern's height, not only within 3 % – on hourly charts a 3 % gap could be as big as the whole pattern (a Bitcoin triple top whose middle high stood clearly above the other two). The neckline of a triple top (bottom) starts at its lowest trough (highest peak)
- Chart patterns: a triple top (bottom) needs its two troughs (peaks) at the same level as well – with a much deeper second dip, point 3 is only a bounce after a double top

## [0.1.20] – 2026-12-13

### Added
- Guide and 🤖 Guide (File): the analysts' profit estimates of a stock for this and the next fiscal year and how they changed in 90 days (from Yahoo, e.g. "fiscal year to 12/2027: 46.38 EUR per share (90 days ago 53.68, -14 %)"); prices move when these expectations change, so the AI looks at the direction instead of searching a P/E of the next 12 months, and searches the years after
- Guide and 🤖 Guide (File): the date of a stock's next quarterly results (from Yahoo, often an estimate until the company confirms it) and whether it falls inside the three months; the answer says whether a purchase should wait for the results
- Gold and other commodities: their own section `[commodities]` in `assets.ini` (e.g. `4GLD.DE = Xetra-Gold; on`). Prices from Yahoo like stocks; "Commodity" below the name in the tables, no company figures, compared with the MSCI World, a group "Commodities" in the split below the daily P&L, and the AI is asked about rates, the dollar, supply and demand instead of a company
- Guide (API): a note below the answer when it was cut off at its length limit or a web search failed (Claude may then have answered without the news), and the sites Claude cited as short links ("Sources: reuters.com, ft.com")
- Dividends count in your profit: CaSa takes each dividend per share from Yahoo (in euro, before tax) and multiplies it by the shares you held before its ex-date (`transactions.csv`). They are part of the total P&L of a position (daily P&L, alarms, the Loss limit alarm), of the day's P&L on the ex-date (the price falls by about the dividend, which is no loss) and of the weekly trading result ("DIVIDENDS (before tax)", realised in the week of the ex-date). Counted for the last two years; a note below the daily P&L names the sum
- Daily P&L: two lines below it show how your stocks and ETFs are split by sector and by currency (e.g. "By sector: Technology 40 %, Industrials 32 %, ETFs 28 %"; sector and currency from Yahoo; ETFs are one group and are left out of the currencies, because the currency they trade in says little about what they hold)
- Documentation: [comparison with other tools](docs/comparison.md) – CaSa next to six open-source projects and five commercial apps, graded like a consumer test (CaSa's own comparison)
- Guide: before each 🤖 Guide (File) and 🤖 Guide (API) you choose the language of the answer – English, Deutsch or Français. The request itself stays English; for German or French one line at its end asks for the answer in that language (the decision word at the start, e.g. "Wait", and the plan and dates blocks stay as CaSa reads them). The question also keeps a paid Guide from starting twice by a double tap
- `logfile.txt` and `/status`: network problems are their own group `NETWORK` (no internet, a timeout, a server that does not answer, Telegram not reachable) instead of warnings and errors; `/status` shows "Network problems from …" in its own line
- `/status`: a Binance line with one current price (e.g. "Binance: BTCEUR 44,914.69 €"); ⚠ when Binance does not answer or does not know a pair of `assets.ini`
- Telegram menu **Settings** (`/settings`): Status, Update, Restart and the new Pause behind one menu item, as with Alert; the commands still work when typed
- Telegram pause (`/pause`, or Settings → Pause): this CaSa reads no commands and sends no messages for 1 to 720 minutes (buttons 15, 30, 60, 120 or a typed number), so CaSa can be tested on a PC with the same bot while the Raspberry Pi waits. When the time is over it says "Telegram active again" (without a sound). Its messages of the pause follow afterwards with the note "Sent late"; commands sent while no CaSa reads them are dropped; a restart ends the pause

### Fixed
- Yahoo: a symbol Yahoo does not know (any more) holds up the analysis about 1 minute instead of 18 (two short waits after an empty answer, then no more tries; a limit of Yahoo still waits longer)
- Update button: when the packages cannot be installed after the new version was fetched, the program files go back to the running version, so a restart does not start the new version with the old packages
- Guide (API): a second request for the same asset made while the first answer is still coming (a double tap, or a tap on a second language question) is not sent again; each answer costs money
- Quality figures of financial companies: Visa, Mastercard, PayPal, S&P Global, Moody's and other card, payment and data companies get all four figures (Profit, Safety, Price, Growth); before, every company of Yahoo's sector "Financial Services" was called "a bank or insurer". Exchanges with a clearing house (e.g. Deutsche Börse, CME) keep Price and Growth; a sentence says why Profit and Safety are left out (the margins of their members are on their balance sheet). Banks, insurers and asset managers no longer get a Price (EV/EBITDA does not fit them). When fewer than 10 companies of the sector have a figure, it is compared with all large companies of the list
- Price (EV/EBITDA) at today's price: the yearly figures are kept up to 7 days, and the market value in them is now moved to today's price (also for the comparison with the past year-ends). Before, a move of 10 % since the figures were loaded gave a value about 10 % off
- Quality figures: profit and safety take the balance sheet of the same year-end as the income statement (by date), and the revenue growth needs two years that follow each other; before, a missing year could mix two years (not found in the list, a safeguard)
- Daily P&L: a buy or a partial sale after the last analysis counts at once (value, day and total P&L from the quantity you hold now). Before, only a sale of the whole position was taken into account; after a partial sale the table showed the old quantity until the next analysis (at the weekend until Monday)
- Day P&L after a buy on the same day: the shares bought today count from what they cost, not from yesterday's close. Before, a buy on a falling day showed the whole fall of the day as a loss (also in the comparison with yesterday of the Loss limit alarm)
- Stock splits: a buy or sale before a split counts in today's shares, because Yahoo's prices and dividends are per today's share. Before, a position bought before a 10:1 split showed a tenth of its value, and a sale after the split (in new shares) was rejected. CaSa takes the splits from Yahoo (once a day); `transactions.csv` stays as you entered it
- The daily analysis at 22:30 analyses stocks again: since 0.1.14 it skipped them (stocks only until 22:00), so US stocks did not get their close in the evening
- Trading plans: the stop-plan and the turn up use finished daily closes only. A stock price loaded during an earlier day (e.g. a US stock at 17:45) is no longer taken as that day's close after midnight: CaSa loads the closes again (once a day). Before, a plan could end with "Exit" on an intraday price below the stop while the close was above it. Each new close is checked once, also when it comes later that day (Yahoo a day late), and after a failed load the check runs again an hour later
- Quality figures: the comparison with a stock's own past year-ends uses the same profit figure on both sides (the yearly accounts). Before, today's value came from Yahoo's 12-month figure, which is more than 20 % away from the accounts for a third of large companies and could turn the sentence round (Netflix "more expensive than at its past year-ends", although it was cheaper on the same basis). The sentence now shows both values: "on its yearly accounts 9x now against a median of 12x"
- Quality figures: without enough companies to compare with (e.g. before the first night after an update) the sentence says "not compared" instead of "average" or "about as expensive as large companies"
- Telegram: a message is no longer lost when Telegram cannot be reached. After a network error CaSa tries again after 5, 15 and 45 seconds; then it keeps the message (with its chart) and tries again every 2 minutes, for up to 24 hours. Newer messages wait behind it, so the order stays, and a late message says when it was written. Too many messages: CaSa waits as long as Telegram asks, up to three times; a message Telegram rejects is not sent again. Kept messages are lost when CaSa stops or restarts
- `logfile.txt`: each Telegram message is logged once it is sent ("Telegram chart sent: …") or could not be sent ("not sent", with the reason); before, the line was written when the message was handed to the bot, also when it never arrived
- Yahoo: when Yahoo cannot be reached at all (no internet), CaSa waits 30 seconds before the next try instead of up to 15 minutes (yfinance reports a lost connection as empty prices; CaSa now checks the connection)
- Figure 1 (vsSMA200): the squares compare today's distance to the 200-day average with the last 100 days, as the message says; before they compared only the last 50 (the average needs 200 of the 250 loaded days; Itochu: one square >14% instead of two >42%). CaSa now loads 300 days for crypto and stocks; support, resistance, chart patterns and the AI figures still use the last 250

### Changed
- License: GNU General Public License version 3 (GPLv3) instead of MIT. Whoever passes on CaSa or a changed version must pass on its source code under the same license; copies of earlier versions keep the MIT license
- Guide: the answer holds only what is relevant or serious for judging this asset – which points these are differs from asset to asset; every check is still made. Each rule of the request is given once (before, the rules and the Guide task repeated several of them, some word for word), so the request is about 200 words shorter; big players (large holders, funds, insiders) are named only when they did something notable
- Guide (API): the line below the answer shows tokens, web searches, duration and model, no cost any more (the log keeps it)
- Documentation: it describes the current CaSa only, without notes on earlier versions, old command names or the conversion of old files (CaSa still converts them, and the old command names still work)
- Security: the keys of `config.ini` (Telegram, CoinGecko, Claude) never appear in `logfile.txt` or the console – CaSa writes `<key>` instead, also inside error messages of libraries, so the log can be shared
- Security: one check before every command, button and text lets only the chat of `config.ini` through (each command checked it before, `/help` answered everyone); a message from another chat is noted once in the log
- Security: the update button installs only a version such as v0.1.20, and `requirements.txt` has upper bounds for the large libraries (e.g. `pandas<4`), so an update never brings a new major version of a library untested
- CaSa now needs pandas 3 and therefore Python 3.11 or newer (`requirements.txt`). The Windows setup installs Python 3.13 when only an older Python is there and makes the Python environment `.venv` again when it was made with an older one (it holds only the packages, none of your files); `/status` warns below 3.11; the update button does not start on an older Python and says why. The CaSa image (Raspberry Pi OS 13) has Python 3.13 and pandas 3 already
- Quality figures within the sector: Profit, Safety, Price and Growth rank a stock against the large companies of its own Yahoo sector, as Seeking Alpha does (sectors have different normal margins, growth and valuations). `quality_list.txt` now has 330 companies, 30 per sector (the 17 largest listed in the USA, also Asian ones with a US listing such as TSMC, and the 13 largest European ones), chosen from all stocks of the sector on the main exchanges. The sentences name the sector ("cheaper than most large Industrials companies"). The first night after the update loads the new companies (about 20 minutes)
- An info arrives without a sound on the phone (it is still in the chat and in the list of new messages); alarms and all other messages ring as before
- Messages: the price and growth sentence says what the colour of its bar says – "more expensive than most large companies" instead of "valued higher" (which read like praise next to a red bar), "cheaper" for a green one; growth "better" or "worse than most large companies"; "but" between a good and a bad part

### Removed
- Messages: the line below the figures that explained the squares ("Squares: …"); the sentences above the list already name the figure numbers

## [0.1.19] – 2026-12-12

### Added
- `/status`: the button **🗑 Clear log file** (asks first) empties the log, so the error counts start again; **📄 Log file** is now **📄 Show log file**
- `/status`: one line each for Python and the packages of `requirements.txt` (`Python version ok`, `Libs version ok`); ⚠ with the package names when one is missing or too old, or a newer version is out (newest versions from PyPI, at most every 6 hours)

### Fixed
- Stocks in another currency (USD, GBP ...) were converted to euro with the exchange rate of the evening before: Yahoo's daily exchange rate of a day is the rate at midnight at its start. Now each day gets the rate at its end, the last days the latest hourly rate; this changes euro prices, daily changes and the figures computed from them a little (e.g. a day of −0.6 % instead of +0.8 % when the euro moved strongly). The live price for the trading plans and the EUR/USD line of the Guide had the same delay
- Guide: the 50- and 200-week averages show their change over 13 and 4 weeks, so a turn is visible (before: "rising" for an average that had fallen for 4 weeks)

### Changed
- Your files (`config.ini`, `assets.ini`, `transactions.csv`, plans, journals, `ai_prompt.txt`, the log and the charts) are now in the folder `data` of the CaSa folder, apart from the program files. CaSa moves them there at its first start and never replaces a file that is already in `data`: an old copy is named in the start message and in `/status`. The Windows setup wizard, the CaSa image and its setup wizard use the folder too. Going back to 0.1.18 or older: move the files of `data` back next to `main.py` first
- Quality figures (Profit, Safety, Price, Growth) are ranked against a fixed list of 99 large companies from all sectors in the USA and Europe (`quality_list.txt`, comes with CaSa) instead of your own stocks: a rank no longer depends on which stocks you watch, and the texts say "large companies". CaSa loads their figures at night, each about once a week (new line `quality_list = 03:00` in `config.ini [schedule]`, added at the start); the bars show a position from the first night after the update
- Messages easier for beginners: a plain first sentence ("In short: Alphabet is in a downtrend and fell further over the last five days (−5.5%), 2.6 points worse than the S&P 500."), "Price score 1/10 – rates today's chart against the last 100 days, not the company" instead of "Score 1/10 – weakest 10 % of 100 days", and one line below the figures that explains the bars
- Chart patterns without a price target, in the text and the chart (no "T" tag): in the backtests the patterns gave no reliable advantage, and the Pattern line now says so
- Chart patterns only when they are clearly visible: closing prices instead of single-day highs/lows, larger swings, peaks within 3 % and about a month apart, a trend before the pattern, a breakout only soon after it, "forming" only near the neckline. In a blind check 12 of 16 new patterns were clear and none wrong (before: most were unclear); a forming pattern now comes about once per stock and year instead of eight times
- RSI as on TradingView (Wilder's smoothing) instead of simple 14-day means: the same number as in other apps and no jumps when an old day leaves the window (Porsche: 50 instead of 64). Checked first in a backtest: the Score>8 and Oversold alarms do not get worse
- Messages: the figure bars are coloured – green good for the asset, yellow neutral, red bad (for RSI, 7-day and 5-day figures: their effect on the score); five squares per bar
- Messages say what the figures measure: momentum is the trend line of five days with the real price change next to it (Microsoft: line −5.3 %, price −2.0 %); the 7-day sentence describes where the 7-day average stands, not a move; "trend is up" only above a rising 200-day average; the RSI sentence names the usual limit (30/70) and the rank of the last 100 days; "in line with the market" (1 point) wins over "fell while", and the 5-day figure vsIndex gets its own sentence; the volume sentence gives the change of the volume line; the valuation names EV/EBITDA and compares it with the median of its own past year-ends
- Alarm Positive-5 / Sharp drop: the trigger says "5-day trend line" instead of "Price … in 5 days"
- Chart: the volume profile on the right spreads each day's volume over the prices of that day (low to high) as TradingView does, instead of putting the whole day at its closing price – clear peaks instead of random rows (crypto: the day's high and low from Binance's free public data, CoinGecko's free API has none)
- `assets.ini`: the third field of a crypto line is its Binance pair for the chart (e.g. `bitcoin = Bitcoin; on; BTCEUR`); CaSa fills it in at the start, you can change it (the file before is kept as `assets.ini.bak`)
- Messages: the line below the figures explains the squares in plain words ("Squares: today's value against the last 100 days, the more squares the higher (e.g. >40%: higher than on 40 % of the days …)"); the empty square is as large as the coloured ones in Telegram on Windows too
- Guide: no plan without prices – without a good 3-month setup it writes "No plan:" and keeps the 5-year view in its section (a plan with only a 5-year view could never send a price alert); the **Save as plan** button refuses such a block

## [0.1.18] – 2026-12-12

### Added
- Guide: the confirmed dates of the next 4 weeks come as a block – in the 🤖 Guide (File) it starts with `/event_alert <symbol>` to paste into the bot, the Guide (API) answer has the button **📅 Save dates**; a day the asset already has an event is skipped
- `/event_alert` takes several dates at once: the asset, then one date per line
- `/status` on a Raspberry Pi 5: the power of the board and the energy since the start
- The results of the last daily analysis are kept over a restart (`daily_results.pkl`, private): `/portfolio` works right away

### Changed
- `/check` is now `/analyse`; the old names `/check`, `/event` and `/termin` are no longer accepted (use `/analyse` and `/event_alert`)
- `/status` is a small health check: the head of the start message, then a checklist of real tests (bot, each analysis, files readable, disk, memory, CPU load and temperature, the errors in the log of the last 3 weeks, a live price from Yahoo and CoinGecko, the CoinGecko and Claude keys with a free request), short lines for the phone, the running time with minutes and the button **📄 Log file**
- Log file and console: every line has date, time, level (INFO, WARNING, ERROR, CRITICAL) and message; CRITICAL when CaSa or a part of it does not work until you act (e.g. two CaSa with the same bot); errors of libraries such as yfinance are written to the log too
- The button "🤖 Prompt" is now "🤖 Guide (File)"
- `/alert`: one line per button that says what it is for
- `/strategy`: the buttons are sorted by target weight, highest first
- Figure list: SMA7 as a short amount (e.g. 43.38 k€), so the bars stay in their column
- Guide: the examples no longer assume that a retest is required

### Fixed
- Help text: the one-line `/plan_alert` example had an old fourth number and would have been rejected
- Guide journal: verdicts on assets that are off in `assets.ini` were never recorded (no prices); their prices are now loaded for the verdict and for the results
- No request for the next quarterly results of an ETF: Yahoo answered with an error (404) at every start

## [0.1.17] – 2026-12-11

### Added
- `/alert`: one item in the Telegram command menu for the four alert settings, as buttons: assets on/off (`/smart_alert`), signal settings (`/smart_alert_config`), dates (`/event_alert`) and trading plans (`/plan_alert`). The four commands still work when typed
- Guide and 🤖 Prompt: more about the quality of a company – free cash flow against net income over the last years, EV/EBITDA at past year-ends, the growth the price assumes compared with how often companies of that size reached it, and profit and safety of the year before
- Guide: says whether a move comes from a change in the business or only from a smaller or larger risk, and what would bring that risk back; checks the saved 5-year reason of your plan against the news and the figures

### Changed
- `/event` is now `/event_alert` (like `/plan_alert`); `/event` and `/termin` still work
- `/smart_alert`: the buttons show only on or off; target weights are only in `/strategy` (the typed `/smart_alert <asset> target <%>` still works)
- `/smart_alert_config` in words instead of symbols: one button per signal with its setting (e.g. `Positive-5: Alarm`), a tap opens a page with what the signal means and all choices
- 5-year view: `profit lower third` breaks the reason only when gross profit / assets also fell against the year before
- The test mode is gone: the analyses always run at their times. An old `test_mode` line in `config.ini` is removed at the start

### Fixed
- The growth of a company was missing for almost all stocks (Yahoo renamed the revenue row): the Growth line, the Lynch type and the plan condition `growth below 0` work again
- A failed download of the yearly accounts keeps the old figures and is tried again after a day, not at every analysis

## [0.1.16] – 2026-12-10

### Added
- `strategy.txt` (private, created at the start): target weights of your stocks and ETFs (`[targets]`) and your own rules in plain words (`[strategy]`), which go to every AI request. `/strategy` in Telegram sets the targets with buttons and shows how much of the 100 % is still free; a single one with `/smart_alert <asset> target <%>`
- Line "Share / Target" in the alarms and infos of an asset with a target, in the daily P&L and in the AI request: the share now, the target and the missing amount in euro, above the target the excess in euro and shares
- 🤖 Prompt (`/ai_prompt`) sends one text file for an AI app such as Claude or ChatGPT instead of several messages to copy: exactly the request of the 🤖 Guide (API), without API costs. A plan in the answer comes as a block for `/plan_alert`, to paste into the chat with the bot; it saves the 5-year view too
- Guide journal (`guide_journal.csv`): every verdict of the Guide (API) is compared with the market after 4 and 13 weeks, shown in the monthly report
- Guide and prompt: the last 10 closes, the usual daily move (ATR14), interest rates and the dollar, your strategy, and dates of the next weeks; the stop distance is compared with the usual daily move
- Crypto Fear & Greed index (Alternative.me) below alarms, `/check` and plan messages of Bitcoin and in its AI request
- Rough Lynch type (e.g. "cyclical") below the name of a stock
- Backtest scripts with rules and all results: `backtests/` and [docs/dev/backtesting.md](docs/dev/backtesting.md)

### Changed
- `assets.ini` is simpler: `symbol = Name; on|off; comparison index`; the section `[crypto]`, `[stocks]` or `[etf]` gives the type, target weights are in `strategy.txt`. Converted at the start, the old file is kept as `assets.ini.bak`
- Alarms and infos end with one short line: a signal is no buy or sell decision, no signal had a proven edge in the backtest of 12/2026, the AI request gives more information, you decide. The old hit rates are gone
- Every message starts with "Name (TICKER)" and one line "Trigger: …", for alarms with "potential buy" or "potential sell"; shorter sentences about trend and momentum, the quality in two sentences
- Guide: made for the phone (short verdict, then Why / What speaks against it / 3-month plan / 5-year plan), up to 20 instead of 12 web searches, one action per price level, holding and adding judged separately, a sale below your average cost is named as a loss. The AI gets measured values instead of CaSa's own verdicts. Unchanged older AI prompt templates are replaced
- Plans: the sell-zone message is "Partial sale" when the price is below your average cost, with a note about the loss
- Alarm journal: results after 20 and 60 days compared with the market in euro, after costs and counted by week (old file converted at the start)
- `/smart_alert_config`: one button per signal, a tap shows all its choices; `/event` and `/plan_alert`: every entry in its own box, buttons to add and delete
- Evening summary: one table "Daily Screening" for crypto and stocks; the daily P&L with the column "Share / Target", sorted by share
- Installer and Raspberry Pi setup: new `assets.ini` format, real costs of the Claude models per answer

### Fixed
- Crypto: the daily values of CoinGecko were dated one day too late (largest move, volume peak, highs and lows in the AI request, chart)
- Market comparison: when Yahoo has no index value for the last day yet (e.g. the Nikkei in the European evening), the message names the day it compares
- Daily P&L: an asset you sold disappears at once, not only after the next analysis
- Guide: no big gap where the plan was taken out of the answer

## [0.1.15] – 2026-11-30

### Added
- Quality of a company in every stock message, /check and the AI prompt (information only): one sentence and four lines – Profit (gross profit / total assets), Safety (Altman Z'': safe, grey, risk), Price (EV/EBITDA) and Growth (revenue of the last year), each with a bar for the position among the stocks in your `assets.ini`. From the yearly accounts at Yahoo, kept 7 days in `fundamentals_cache.json`; not for ETFs and crypto, Profit and Safety not for banks and insurers
- Plans with two horizons: the 3-month plan (buy-zone, sell-zone, stop-plan) and a 5-year view (`thesis-5y`, `breaks-if`, `review` in `planalert.ini`) – why to own it and what would break the reason. CaSa checks `safety risk`, `growth below 0` and `profit lower third` once a day in the yearly accounts and reminds you to review the view every 3 months; the 5-year view has no price stop and stays when the 3-month plan ends
- Guide (API): the Lynch type of a stock (slow grower, stalwart, fast grower, cyclical, turnaround, asset play) and what it means; a short check of big players (large holders, funds, insiders, central banks) of the last 4 weeks; a section "5-year view"
- Trading result once a week (`config.ini` `[schedule]` `trading_result = Sunday 12:00`, added at the start) with a profit and loss statement below the chart: realised and unrealised before fees, fees, net result, capital (was) tied up, return, total
- `assets.ini`: comparison index per stock as fifth field (e.g. `DAX`, `MDAX`, `S&P 500`, `MSCI World` or a Yahoo symbol), filled in with CaSa's choice; section `[etf]` for exchange-traded funds; "ETF" below the name in the tables
- AI prompt: all-time high and its distance in the long-term trend; for crypto the Bitcoin dominance and the change of an altcoin against Bitcoin (30 and 100 days)
- Chart: the pattern points at the day's high/low, neckline as dashed line "Neckline", target tag T with percentage, 100-day high red and low green, legend bottom right with the tags A, R1, S1, T

### Changed
- Market comparison: German companies with the index they belong to (DAX, MDAX or SDAX; e.g. Lufthansa MDAX), ETFs with the MSCI World
- `transactions.csv` in the format of the broker statement: `type;symbol;name;action;qty;price;net amount;date;wallet` (converted at the start, backup kept); `/record` asks for price and wallet, CaSa works out the fee
- Messages: summary in three paragraphs of short sentences with the asset name and real numbers; every message with its kind and "Trigger: …"; figure list numbered 01, 02 … from 10 lines on
- `[alerts]` in `config.ini` with a third value per signal: `all` or `portfolio_only`; `pattern` split into `pattern_up` and `pattern_down`; `infos_for` removed (all converted at the start)
- Plans: no "Buy zone" message any more, only "Turn up"; the current plan goes into every AI analysis ("old -> new, because …")
- Guide (API) includes the plan (only when it has a real chance) and answers in short sections with headlines; the Plan (API) button is gone (`/ai_api_plan` still works); `/ai_api_decision3s` renamed to `/ai_api_guide`
- Evening summary as one Telegram album, starting with your daily P&L; the trading result no longer comes every evening
- Chart background of own positions only on the side of the buy price the price is on (green above in profit, red below in loss)
- Telegram: shorter command menu; `/transactions` asks for all or one asset (replaces `/history`); `/analyse` removed; `/help` not in the menu (still works)

### Fixed
- The five-day sentence used the change from five days ago and could say "flat" with "+15.5 %"; it now uses the same value as the figure
- Long AI prompts and Guide answers are no longer cut off: as many messages as needed, each AI prompt part as a copy block
- No "Telegram bot stopped with an error" in the log when CaSa is stopped

## [0.1.14] – 2026-11-22

### Added
- Windows setup wizard `install_casa.bat` (replaces `install_venv.bat`): installs Python if needed, downloads the newest release, installs the packages, asks for the Telegram bot (token checked, chat id found) and the API keys, writes `config.ini`, an example `assets.ini` and `start_casa.bat`. CaSa only starts by hand with `start_casa.bat`; started again the wizard changes the keys or updates CaSa, your files stay
- Plans: message "🟢 Turn up" after the buy-zone – a daily close above the buy-zone again with a rising 12-day average (checked once a day); "Buy zone" now means "watch, the price may still fall"
- Market comparison in every stock message (information only): line "Market" with the leading index of the home country and the US sector ETF today, and whether the stock moved in line with, weaker or stronger than the market; figure vsIndex (5 days vs. the index, bar = relative strength within 100 days). The same values go to the AI prompt ("Market move")
- Chart: value in the currency of the home exchange next to the EUR values (e.g. "352.14 € (386.29 $ · -11.4 %)"); the current price as first line "A" of the legend, on the axis only a short "A" tag; legend in two columns
- Guide (API): buttons 🟢 Record buy (and 🔴 Record sell when you hold the asset) below the answer
- `config.ini` `[schedule]`: times of the daily analyses (default 09:30, 17:45, 22:30 – after the close in Asia, Europe and the USA), the evening summary (19:00), the date reminders (08:00) and the update check (19:30); added at the start
- `assets.ini`: optional currency as fourth field, e.g. `TT = Trane Technologies; stock; 1; USD` (only for your overview)
- Start message shows the computer and its operating system (e.g. "🖥 casa-pi", "💿 Debian GNU/Linux 13 (trixie)")
- MIT `LICENSE` file; Raspberry Pi image as download in the release `pi-image` (since 0.1.29: `pi-image-2`)

### Changed
- Stocks can be watched at their home exchange (e.g. NVDA, TT, ASML.AS, BA.L) with real volume; prices are converted to EUR with the exchange rate of the same day (also GBp, JPY, HKD, CAD, NOK, SEK)
- Plans: `buy-zone` (buy at or below), `sell-zone` (partial profits at or above) and `stop-plan` (a daily close below ends the plan) instead of support, max_entry, target and stop – converted at the start, the messages stay the same; clearer texts ("The price … is in your buy-zone"), your note at the end of the message, new explanation in `planalert.ini`; `/plan_alert` asks buy-zone, sell-zone, stop-plan, note
- Oversold, 100-day low and 100-day high report only when the 12-day average turns (up after a low, down after a high) instead of on the day of the extreme; this turn rule is not backtested yet and the messages say so
- Messages: a short backtest line ("Backtest: price rose in 57 % of cases (after 20 days)"); compact numbered figure list with bars (at most 30 characters per line for the phone) instead of headed blocks; summary lines "200d trend", "Risk/Reward", "RSI", "7d trend", "5d mom.", "Market", "Pattern" with the numbers of their figures; shorter texts (fake-out notes kept); pattern only as information; header in two lines (asset, then kind and trigger)
- AI buttons: 🤖 Prompt, 🤖 Guide (API), 🤖 Plan (API). Guide: decision with the long-term trend of 3 to 5 years, the main reason from news, business or customer industries, what would change it – must use the web search (up to 12 searches), does not repeat CaSa's figures; only the final answer text is shown. Plan: fields buy-zone, sell-zone, stop-plan, note as "Size | Buy when | Not if", warning when a field stays empty. Unchanged older AI prompt templates are replaced
- AI prompt template back in the file `ai_prompt.txt` (0.1.13: `config.ini` `[ai_prompt]`, moved at the start)
- `config.ini`: shorter explanation in `[alerts]`, no comments behind the alert lines; the old `[version]` section and unused settings are removed at the start
- `transactions.csv`: column `amount_eur` instead of `amount` (renamed at the start)
- P&L chart title "Trading result · last 13 weeks", below it only "Data as of"
- README and docs reworked (installation options, evening summary explained, Install now button)

### Fixed
- Daily prices of European and Asian exchanges were dated one day too early (stop check of plans, alarm journal, P&L history); the exchange rate now belongs to the same local day
- Trading result: this week's unrealised change was missing after a start on the weekend (stock prices are now loaded)
- Guide (API) sometimes answered without a news check and showed Claude's working notes

## [0.1.13] – 2026-11-22

### Added
- `infos_for` in `config.ini` `[alertsconfig]`: `all` (default, as before) or `portfolio` – infos only for assets you hold, no infos for watched assets (alarms are not affected). Added at the start if missing; also switchable with the last button of `/smart_alert_config`, used from the next analysis on without a restart
- Plan alerts and date reminders (events.ini, quarterly results) come as one message like the alarms: chart, score and figures, at the top the trigger (📋 Plan alert or 📅 Event tomorrow) with your note, below the AI buttons. Buttons by situation: buy zone 🟢 Record buy, target 🔴 Record sell (the asset is already chosen, the input starts at the amount), plan ended 🗑 Delete plan (when held also Record sell and Sell all)
- `/plan_alert` shows the buttons ➕ Add plan and 🗑 Delete plan. Add plan is a guided input (asset with current price, support, max_entry, target, stop, note; prices can be skipped; summary before saving); Delete plan asks which plan. The one-line form still works
- After an update by button, the new version sends "✅ Update complete: CaSa 0.1.12 → 0.1.13" with the link to the changes (only after an update, not after a normal start); if the old version is still running, a warning instead
- `/update`: look for a new CaSa release on GitHub at once (e.g. right after publishing one); answers also "up to date" or "GitHub not reachable", with a new release the same message and buttons as the daily check
- Update message: every day at 19:00 CaSa checks GitHub for a newer release and sends one message per new version with the buttons ⬆ Update now and Later. Update now (CaSa image, running as service): git fetch and checkout of the release, pip install of requirements.txt, then CaSa ends and the service starts the new version; on an error CaSa keeps running with the old version
- CaSa image for the Raspberry Pi (`image/build_image.sh`, pi-gen): Raspberry Pi OS Lite 64-bit (Debian 13 Trixie) with the Python packages of CaSa, Samba and tmux, without CaSa itself. At the first login the wizard `casa-setup` asks for the keyboard layout, whether to set up the network drive `\\casa-pi\Python` (optional, with password; later keep, new password or remove) and the Telegram and API keys, downloads the newest CaSa release from GitHub to `~/Python` and starts CaSa as service `casa` (at boot and after an error). `casa-update` gets the newest release later

### Changed
- 13-week P&L chart: each bar is now the profit/loss of that week – realised from the sales in `transactions.csv` (FIFO) in full colour, split into one part per sale with a white line between them, without names (gains upwards, losses downwards), for the current week also the unrealised price change of the open positions in light colour (dashed), one part per open asset (gains on top of the realised gains, losses below the realised losses); values only for the realised parts; header with the realised total and below it the unrealised gains and losses of this week, e.g. (+400.00 | −700.00) €
- The AI prompt template is now in `config.ini` as last section `[ai_prompt]` (every line indented by two spaces) instead of the file `ai_prompt.txt`. At the start CaSa moves an existing `ai_prompt.txt` there, your own text stays; the old file is kept as `ai_prompt.old.txt`
- `install_venv.bat` installs the packages from `requirements.txt` (one list instead of two, with the version limits, e.g. python-telegram-bot below 23); `psutil` added to `requirements.txt`
- The automatic tests (`tests/`, `pytest.ini`) are only kept locally and are no longer part of the repository; the README no longer describes them

### Fixed
- Stocks: a day without price from Yahoo no longer fails the analysis with "Missing or invalid values in Price" (e.g. the daily analysis after a plan alert). The last day, when it was already traded, gets its current price until the closing price comes; a day without trades yet (night, before the opening) or a gap in the history is skipped; both with a line in the log
- When the Telegram bot stops with an error, the reason is now written to logfile.txt (before only in the console); the main program names the exit code

## [0.1.12] – 2026-11-19

### Added
- Optional Claude API: `func.claude(prompt, system, max_tokens, effort)` returns Claude's answer as text, only with a key in the new `config.ini` section `[anthropic]` (`api_key`, `model`, default `claude-opus-5-5`); without a key the API is not used. CaSa adds the empty section at the start. Needs the package `anthropic`; the start log line shows "Claude API yes/no", the key is never logged
- Plan alerts replace the price alerts: `planalert.ini` holds one simple trading plan per asset (support with `max_entry` %, target, stop, note). Hourly: buy zone and target; with the daily closes: stop. The message depends on whether you hold the asset (buy zone or add-on zone, take partial profits, setup cancelled or exit; buy zone and target at most once per day and plan); at the stop the plan ends. `/plan_alert` shows plans with status, saves one (`/plan_alert <asset> <support> <max_entry %> <target> <stop> <note>`) or deletes it with 🗑; `/price_alert` still works. `valuealert.ini` is converted at the first start (old file kept as `valuealert.old.ini`)
- `/ai_api_decision3s` and `/ai_api_plan` (Claude API key needed, otherwise a message that no key is set): the same data as the AI prompt, answered by Claude with web search. Decision: only the decision in three sentences. Plan: a short trading plan plus the values for `planalert.ini`; ✅ Save as plan saves it as plan alert, Discard drops it. With a key, buttons for both are below every alarm, info and `/check` (🤖 AI decision (API), 🤖 AI plan (API)); without a key they are not shown
- Claude answers end with tokens in/out, web searches and the cost (list price in USD, roughly in EUR), duration and model; `func.claude(..., with_usage=True)` returns these values
- `func.claude(..., web_search=True)`: Claude may search the web (at most 5 searches); answers are streamed and a paused long search is continued

### Changed
- `/ai` is now `/ai_prompt` (the old name still works)
- `/check`: the AI buttons are directly below the chart, the same as below alarms (no separate question any more)
- `/ai_prompt`, `/ai_api_decision3s` and `/ai_api_plan` are no longer in the Telegram command list (they are buttons); typing them still works
- `/record` replaces `/buy`, `/sell` and `/sellall` in the command list: buttons Buy, Sell and Sell all, or in one line `/record buy|sell|sellall ...`; the old commands still work

### Removed
- `/menu`, `/start` and `/journal`; the alarm journal report still comes on the 1st of each month with the evening summary

### Fixed
- Daily P&L, loss limit alarm and Cross-EMA Sell missed positions you hold when the asset had no `1` in `assets.ini`: assets you hold according to `transactions.csv` are now always analysed. Held assets missing in `assets.ini` (e.g. a different listing symbol) are reported once in Telegram ("Positions without prices") instead of only in the log; the log names inactive transactions once per symbol instead of once per line

## [0.1.11] – 2026-11-19

### Added
- `/menu`: all functions as buttons (Analysis · Portfolio · Alarms & dates · System)
- `/buy` and `/sell` step by step: asset via button (sell: only assets you hold), then amount, quantity and date (today/yesterday/other), confirmation; after saving ↩ Undo. The one-line input still works
- 🤖 AI prompt button below every alarm and info
- `/portfolio`: daily P&L table and 13-week chart at any time
- `/status` with the status of the main program: last analyses, next scheduled runs, alarms, memory, disk space, problems
- Wrong or incomplete input is answered with buttons: unknown asset in `/check`/`/ai`, `/history` and `/sellall` without asset, wrong `/smart_alert`; incomplete `/buy`/`/sell` start the step-by-step input
- Loss limit alarm (`loss_limit`): message when the total P&L of a position you own falls below `total_loss_limit` (new in `[alertsconfig]`, default -5 %); on the day it crosses the limit, again after a recovery above it. Like all signals switchable as alarm, info or off for stocks and crypto
- Alarms and infos separated: 🔔 alarms ("Potential buy/sell", can be important, in the alarm journal) and ℹ️ infos ("Info", never important, not in the alarm journal)
- Infos: trend turns up (Cross-EMA Buy) and sharp drop (Negative-5) are back as infos; new 100-day high and 100-day low of the price (replace the former 100-Minimum/-Maximum of the fast EMA); each info names its backtest result
- Every signal is set to alarm, info or off, separately for stocks and crypto: `config.ini` `[alerts]` with lines `name = <stocks>; <crypto>` or in Telegram with `/smart_alert_config` (two buttons per signal); changes apply from the next analysis on without a restart. The section is required: CaSa creates it (or missing lines) at the start, with an explanation of the format and per line a comment with the meaning and the backtest probability for stocks and crypto. Defaults follow the backtest (e.g. Score>8 and the 100-day high as alarm only for crypto, Oversold only for stocks)
- Alarm journal (`alarm_journal.csv`): every sent alarm is recorded with its price; 20 trading days later (crypto: days) the change and whether it moved in the alarm direction are filled in. `/journal` shows the hit rate per alarm next to the backtest value; monthly report on the 1st with the evening summary. Not recorded in test mode
- Oversold alarm (buy, stocks only): the score falls to -8 or lower for the first time – after a strong sell-off stocks often recover a little (backtest 47 stocks: 58 % hits, +1.3 % vs. an average day after 20 days, positive in all periods); not for crypto, never marked as important
- README: results of the second backtest (54 assets) per alarm
- P&L chart after the daily P&L table: total profit/loss of all positions over the last 13 weeks (Monday to Sunday, current week up to today) as weekly bars with the value on each bar (sales included, not the portfolio value), green above zero, red below; positions without prices are named in the message
- Automatic function tests in `tests/` (pytest, 79 tests, without internet and without touching your own files): files, FIFO, alarm rules, bot commands, images, log; run with `python -m pytest`
- Daily P&L as an extra table image after the daily summary (`My Daily P&L`): your own positions from crypto and stocks together, sorted by 1-day profit in €, with value, bar, 1-day P&L (€ and %), total P&L (€ and %, open position vs. FIFO cost) and a total row; on days without stock analysis only crypto (noted in the message)
- Bot commands accept the symbol or the name from `assets.ini`, e.g. `/buy RHM.DE …` or `/buy Rheinmetall …`; names with spaces and the beginning of a name (at least 3 letters, e.g. `Trane`) work too
- `crypto|stock` no longer needed in the bot commands (`/buy`, `/sell`, `/check`, `/ai`): the type comes from `assets.ini`; the old format still works
- `/transactions` and `/history` as a table image like the daily summary: date, name, BUY/SELL, quantity, amount and price per unit, newest first; totals bought/sold at the top
- Health check every 6 hours in `logfile.txt` only (not sent to Telegram): uptime, bot, last analyses, alarms, price alerts, memory, disk space, log size; WARN with the problems if something looks wrong

### Changed
- Alarm, info and `/check` messages: the figure blocks are collapsed (Telegram expandable quote), score and traffic lights stay visible; if Telegram ever rejects the formatting, the message is sent as plain text instead of being lost
- `/ai` prompt: the fixed rules "buy only after a confirmed bottom" and "after a strong rise wait for a pullback" are replaced by the backtest findings for the asset type (stocks: slight rebound after strong sell-offs, waiting for a bottom did not help; crypto: strength continued, sell-offs often continued); the score gets a short note what it meant for stocks/crypto; new line "Signals today" with the alarms and infos of the day; leading market by the company's home country (US companies on German exchanges: S&P 500 instead of DAX); risk/reward line shortened to the ratio. An unchanged `ai_prompt.txt` from an earlier version is updated automatically, own changes stay
- Faster analysis with identical results: 5-day slope (ROC5/VROC5) for all values in one step instead of one regression per value (about 60x faster), score rank and alarms calculate only the score instead of the whole message, the score of the previous value is calculated at most once
- Exchange rates (e.g. USD/EUR) are fetched once per currency and hour instead of once per stock: fewer Yahoo requests
- Fewer packages to install: `scipy`, `plotly` and `pytrends` are no longer needed (`install_venv.bat` also without `mplfinance` and `ruptures`); `pytrends` is only needed for the unused `google_trends` function
- `config.ini`: section `[alarm]` renamed to `[alertsconfig]` (renamed automatically at the start, comments, token and key stay); `one_day_price_change` and `one_day_profit_limit` are no longer read
- Chart patterns: a breakout counts only when the close is clearly beyond the neckline (at least half an average daily range, 0.5 ATR); weaker breakouts are no longer reported. Backtest 54 assets: half as many messages, crypto +4.7 % instead of +2.8 % vs. an average day after 20 days (all periods positive), stocks unchanged (±0 %). Rule tested with ideas from the open-source projects stock-pattern and chart_patterns (own code)
- Pattern breakout is now an info instead of a buy/sell alarm (no advantage in the backtest with 54 assets)
- `logfile.txt`: clear start line with version, device, operating system, Python version, test mode and CoinGecko key (also for `/restart`)
- `logfile.txt`: short Telegram connection problems as one WARN line instead of an ERROR with traceback (the bot retries on its own); two instances with the same bot as one clear ERROR line

### Fixed
- After `/restart` the daily prices and tables are kept: summary, P&L chart and alarm journal work right away instead of only after the next daily analysis
- AI prompt: stocks from all German exchanges (`.SG`, `.MU`, `.DU`, `.BE`, `.HM`, `.HA`) use the DAX as leading market, not the S&P 500
- Charts are deleted even if sending fails (the `plots` folder no longer fills up during network problems)
- Long HTML messages (over 4,096 visible characters) are sent as plain text in several parts instead of being cut inside a tag and rejected by Telegram
- Chart captions: the 1,024-character limit counts the visible text only, so more charts arrive together with their text

## [0.1.10] – 2026-11-15

### Changed
- Figure blocks: comparison with the last 100 values as `(>73% of days)` = higher than on 73 % of the days
- Figure blocks without the +/- signal marks (the traffic light at the top shows the effect on the score)
- Long-term-Analysis: the distance to the 200-day average is shown at the price (`+4.4 % vs SMA200`), not at the average

### Fixed
- RSI14 line showed the inverted rank (27 % instead of 73 %); now the same direction as all other lines

## [0.1.9] – 2026-11-15

### Changed
- Risk/Reward line at the top only as a very short sentence (e.g. "Less room up than down."); prices and distances stay in the block below
- README: names in `assets.ini` should have at most about 15 characters

### Fixed
- Daily summary: long names (e.g. "Trane Technologies") no longer run into the price; they are shortened with "…" only as far as needed
- Start message without logo on Linux/Raspberry Pi when the file was copied from Windows as `logo.PNG`: the logo is now found regardless of upper/lower case
- Plain-text Telegram messages were not sent since 0.1.7 ("object of type 'generator' has no len()"), e.g. the confirmation after `/smart_alert`, "Transactions were reloaded" and the error summary of an analysis

## [0.1.8] – 2026-11-15

### Added
- Delete events in Telegram: `/event` lists the upcoming dates with a 🗑 button each; deleting asks for confirmation first
- Start message with the CaSa logo (text as caption below it); the "next event" line is gone (list with `/event`); assets shown as used/recommended maximum (crypto 8, with CoinGecko key 12; stocks 30) with a warning above it
- Price alerts (`valuealert.ini`, `/price_alert`): message with your note and the daily analysis when a price reaches your mark; checked every hour, removed after triggering; list with 🗑 buttons to delete

### Changed
- Confirmation lines as traffic light (🟢 🔴 🟡), one line per block below in the same order: new Long-term-Analysis (price vs. 200-day average) and Risk/Reward-Analysis (R1/S1 with ratio, information only ℹ️ – a "good" ratio did not predict better results in the backtest) with their own figure blocks; RSI line from the real RSI value (30/70), the comparison with the last 100 days only in brackets
- Figure blocks show the real value first and the position within the last 100 values in brackets, e.g. `ROC5  +6.1 %  (88 %)`
- `/ai` prompt: same chart pattern as the message (double bottom/top removed from the formation list), risk/reward line, score as 1–10 (no own conversion by the AI); shortened so that it still fits into one Telegram message
- `/alarm` renamed to `/smart_alert` (clearly different from the new `/price_alert`); `/alarm` still works
- Alarm headline "Potential buy" / "Potential sell" instead of "Buy" / "Sell": a signal, not a recommendation
- Score shown as 1–10 (rank vs. the last 100 days of the asset), confirmed by the long-term trend (200-day average), the three assessments (RSI-Analysis, Trend-Analysis, Short-term-Analysis) and the chart pattern (Pattern-Analysis) as short status (full pattern description as its own paragraph below), each line labeled and marked with a traffic light: 🟢 good, 🔴 bad, 🟡 neutral; the figure blocks below without repeating the sentences; also in the daily summary (column SCORE). Internally the score stays at -18 to +18.
- `logfile.txt` reworked: one line per event with level (ERROR, WARN, INFO), Telegram messages only as one short line instead of the full text, a status line after each analysis (ok, alarms, failed, duration), full details for errors; above 1 MB the log continues in a new file (`logfile.old.txt`)

### Fixed
- No more pandas 3.1 deprecation notices ("The inplace keyword … is deprecated") in the console: removed from CaSa's own code, hidden for yfinance
- Failed Telegram commands: the reply names the cause, and the full error is written to `logfile.txt` (before only to the console window, although the message pointed to the log)
- README: `/restart` reloads files but not the program code; after an update CaSa has to be stopped and started again

## [0.1.7] – 2026-11-15

### Added
- After `/check` the bot asks with two buttons whether an AI prompt should be created for the same asset

## [0.1.6] – 2026-11-15

### Added
- Optional free CoinGecko demo key (`config.ini` `[coingecko] api_key`): used if set, otherwise the free public access; an invalid key is reported immediately
- README: roadmap with planned features

### Changed
- Buy alarms (Positive-5, Score>8, pattern breakout up) also for watched assets with `1` that you do not own yet; the message marks them as watched. Sell alarms stay limited to your portfolio.
- Event reminders from `events.ini` now come one day before instead of on the day, with daily analysis; `/event` replies accordingly
- One error message per analysis run instead of one per retry and asset (e.g. when Yahoo blocks requests); retries are only logged
- Quarterly results already in `events.ini` are not reminded twice

### Fixed
- README: hourly stock data in foreign currencies is converted to EUR correctly (outdated limitation removed)

## [0.1.5] – 2026-11-15

### Added
- Chart pattern detection: Double/Triple Top/Bottom and (Inverse) Head and Shoulders, drawn in pink with neckline and target
- "Pattern:" sentence in alarms and `/check` messages
- Pattern-Breakout alarm (Buy 131 / Sell 231) on a fresh close through the neckline, never high priority
- Score>8 alarm (Buy 141): score rises above 8 for the first time
- Reminder one day before quarterly results for stocks in the alarm analysis (date from Yahoo), with daily analysis
- Chart: current price as a black tag on the percentage axis, like TradingView
- Start message with a link to the GitHub repository
- README: recommended number of assets for the free API limits

### Changed
- Alarms reworked after a backtest (9 assets, 7–14 years of daily data)
- Positive-5 only on the first value above the threshold; recommended threshold `seven_day_price_change = 10`
- Trend filter: Positive-5 and Score>8 only when the price is above the SMA200
- Pattern sentence in plain language for users without trading experience
- R1/S1 as tags outside the chart on the left; zones only as a short band at the left edge
- Turning points and max/min are hidden when a pattern is drawn
- Stock prices without dividend adjustment (as on TradingView/Xetra); support/resistance for stocks from daily high/low
- AI prompt shorter so that it fits into one Telegram message; the length check counts the visible text
- Text messages without link preview
- Reminders are not sent again after `/restart`

### Removed
- 100-Minimum / 100-Maximum, Cross-EMA Buy and Negative-5 alarms (no advantage in the backtest)

## [0.1.0] – 2026-11-14

### Added
- Telegram bot for notifications, charts and commands (replaces Pushover)
- `/check` and `/ai` with buttons, `/alarm`, `/event`, `/sellall`
- `assets.ini` as the list of all assets; `; 1` marks assets for the alarm analysis
- `events.ini` with reminders and automatic daily analysis
- AI prompt (`ai_prompt.txt`) with support/resistance, bottom/top formation, market phase and position
- Support/resistance zones and volume profile in the chart
- Daily summary as a ranking by 1-day P&L
- Longer history in the background (250 daily / 450 hourly values)

### Changed
- `watchlist.ini` renamed to `assets.ini`
- Whole program in English; `/termin` is now `/event`, `/alarm` uses `on/off` (old inputs still work)
- Chart: trading-day axis, 200 dpi, percentage axis on the left
- Version number is now kept in `main.py`; the `[version]` section in `config.ini` is no longer needed

### Fixed
- No duplicate daily crypto alarms
- Price no longer cut off at Bollinger breakouts
- Evening summary kept after `/buy` / `/sell`
- `requirements.txt` was missing a line break

## [0.0.3] and earlier

Pushover version with watchlist and basic technical analysis.
