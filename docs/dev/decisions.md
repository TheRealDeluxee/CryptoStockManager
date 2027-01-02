# Decisions

Why things are the way they are. Newest first; add an entry when a choice is not obvious from the code.

- **Six basic questions, short pages, answers per asset class (02/01/2027, the user's sketch: a beginner with an ETF savings plan is finished after six questions).**
  - *The risk profile is the sixth basic question* and no answer of `strategy_form`: it stays its own line in `strategy.txt`, never derived.
  - *"Different by asset class"* replaces an earlier idea with a general answer and exceptions ("Different for …"), which the user found too complicated. One tap is enough for everybody else, and the button is there only with two kinds of investments.
    Not for goal, time and loss tolerance (they are about the money as a whole), not for company quality and the limits (they name their kind already).
  - *Stored as own words* (`Different by asset class`, then one line for each kind): a CaSa from before keeps them word for word and sends them to the AI as they are.
  - *The Guide for one asset gets only the answer for its kind* (`sf.valid_for`), the two files all of them with the names. CaSa's own calculation uses the same answer.
  - *No cut answers on the pages:* long own words are "In my own words" on the first page; the whole text stands on the page of the question. The text below a question moved to the help page behind "Explain".
- **No table "Distance to my targets" any more, a column "Missing" in Portfolio balance (02/01/2027, the user's word).** The table repeated share and target. Called "Missing" and not "To buy": a distance to a target is no reason to buy. Nothing is shown for what is above the target.
  The column is left out when a price of a holding is missing or amounts are hidden. "Split new money" moved to Targets.
- **The savings plan is the automatic one, and the AI judges it apart (02/01/2027, the user's order).** "Do you invest regularly?" mixed up a plan that runs by itself with purchases after an alert. Both can stand side by side.
  - *The rule goes to all three guides* (`strategy_form.savings_rule`), not only to the Strategy Guide: entry conditions are checked above all in the Screening Guide and the Guide. Without a plan the line is missing.
  - *Left out:* "Whenever I have money left" and "Not regularly". Saved, they stay as own words; for own words alone the rule holds only if they describe a plan.
  - *"Every month" from before* now counts as an automatic plan. That was the meaning of the help page, but CaSa cannot know it: the changelog says so.
  - *Which assets the plan covers, by tapping:* "Different by asset class" (entry above).
- **Numbers on the topics of "Edit my strategy" (02/01/2027, the user's wish after looking at beta 0.1.48b6).** "Basics · 4/6" (first "My basic strategy · 3/5") shows at a glance what is open. Before, a count was left out because nothing has to be filled in; one sentence above the buttons now says that the rest is optional.
  - *Counted* is what stands behind the button and fits what the user invests in; the risk profile as one point (the targets no longer, they have a button of their own). A topic with a single question shows 0/1 or 1/1 (first a ✓; two kinds of marks side by side were not understood). "Not sure yet" is an answer. Details (loss budget, significant decline), questions no longer asked and My other rules do not count.
  - *No total over all topics:* it would make the optional questions look like a duty.
- **No "Historical Valuation" (02/01/2027, a proposal from outside, checked; the user agrees).** Nothing is built: no new figure, no new line in a message.
  - *Mostly there already:* the line "Company" names the valuation, its details compare it with the sector and with the company's own past year-ends, and the Guide gets these values with the growth and the analysts' estimates.
  - *The data do not carry more:* Yahoo gives about four years of accounts. A longer series of profit per share mixes adjusted and accounting profit, is in the wrong currency for some companies and is missing for others.
  - *Little use, easy to misread:* in a rough rebuild for a few companies, "cheaper than on nearly all days of the last years" stood on healthy companies and on one with falling estimates alike. A beginner would read it as a bargain.
  - *Instead:* the test of real Guide answers before the next beta looks at whether the Guide explains, for a fallen stock, if the valuation has come down or the business is getting weaker. Only if it does not, its text is changed.
- **Commodities as an answer to "What I invest in" (02/01/2027, the user asked why they were missing).** An oversight of the concept, no decision. Gold in own words brought eight questions on single stocks and crypto, because CaSa does not guess what own words mean.
  - *No limit of its own, unlike crypto* (the user: not needed for now). Commodities alone or with ETFs bring no further question.
  - *Own words stay own words:* "Commodities such as gold" typed before is not turned into the new answer. CaSa 0.1.47 to 0.1.48b5 keep the new answer as text and lose nothing (tried with five versions).
  - *Help text:* the product can move differently from the raw material (futures), so no "you only gain if the price rises" (the user's correction).
- **CaSa calculates, the AI explains (01/01/2027, the user's order).** `portfolio_math.py` holds the only formulas for the distance to the targets, the split of new money and the size of a purchase; alerts, `/strategy` and the Guide use the same ones.
  - *Same total instead of new money for one asset:* the old amount (share · base − value) / (1 − share) was right only when new money goes into this one asset. The amounts of several assets could not be added (made-up portfolio of 100,000 €, world ETF 72 % with the target 75 %: 12,000 € before, 3,000 € now).
  - *Two bases stay apart:* targets are percent of stocks and ETFs, limits and the loss budget percent of everything held. One base would change the meaning of targets users have set.
  - *A missing price stops the whole calculation,* because every share would be wrong. An old price is used and named with its day.
  - *Only tapped limits are calculated with.* A figure in own words can mean anything; it is left to the AI.
  - *A loss that is already larger than the loss limit counts as it is,* found with a made-up investor: before, CaSa allowed a further purchase of a position far below the limit.
  - *The AI gets the size in percent only.* Percent and euro together give away the value of everything held.
  - *The alarm "Loss limit" and the strategic loss limit stay two settings.* The question shows the alarm, it changes nothing.
  - *Nothing here is a reason to buy or sell;* the page says so, and a target alone gives no size of a purchase.
- **Three questions are no longer asked (01/01/2027, the user's order: every question needs a use).** Time to spend, reaction to losses and review changed nothing in CaSa. Their places stay readable, so an old answer, an older CaSa and a pasted block lose nothing (`strategy_form.EARLIER`).
  The holding period stays because the requests now say which time counts (`strategy_form.holding_rule`).
- **Entry conditions: what each one means, and four states (01/01/2027, the user's order).** Counted on stored prices of 102 stocks and funds, measures written down before (`evals/strategy_use/plan_conditions.md`, local). Says nothing about a gain.
  - *Significant decline:* the user's own percentage below the highest close of 250 trading days. Without one it cannot be checked; the distance is shown.
  - *Stopped falling, starts to rise again:* only after a fall of at least 3.5 average daily ranges (the least move of a phase). "Stopped" needs no falling phase and a lowest close at least 5 trading days old. Against the first rule (phases alone), 2,448 evenings:
    near the high "does not apply" in 100 instead of 80 %, a long calm after a deep fall "met" in 100 instead of 43 %, wrongly "met" in the middle of a fall in 12 instead of 28 %. **One measure was missed:** the answer changes on 6.1 instead of 3.7 of 100 evenings
    (at most 5.7 was allowed), nearly all at the border between "no fall" and "fall". Not tuned afterwards; told to the user.
  - *Limits:* of the prices that had stopped falling, 18 % went below the old low again within 20 trading days. No phases for crypto and new listings.
  - *Passes an earlier high:* 122 of 199 cases were only an old low that had become a resistance. Now the zone must hold an earlier high.
  - *After a recovery* (the user's example, 100, then 70, then 85 €): "not met" with 20 %, while "stopped falling" and "starts to rise again" are met, so the points can hardly all be true late in a recovery. Known, on the roadmap; the calculation is changed only on the user's word. The missed measure is accepted by the user for now; no tuning on the old prices.
  - *An older CaSa* (tried with 0.1.48b4) keeps the percentage as own words of the same question. Only when the strategy is changed there, it has to be tapped again afterwards.
- **Screening Guide: shorter answers, and watching is not buying (01/01/2027, the user's order).** Three made-up persons, simulated, one answer each: 1,279 words on average instead of 1,746 (1,483 before the three judgements), nothing of the fixed points missing; the short upper part grew to about 275 words. The ETF saver was no longer advised to take single stocks off the Watchlist.
- **Screening Guide: three judgements, never one mark (01/01/2027, the user's order and "Ja").** It names candidates for a single Guide, never something to buy.
  - *CaSa checks the entry conditions with measures it already has:* the phases of the last 100 days, a daily close above a resistance, the 14 days of the risk profile. No new threshold. "A significant decline" stays not checkable without a figure of the user.
  - *No support, resistance or ratio in the file:* the AI hardly used them, and the single Guide has them.

- **One Strategy Guide instead of Strategy check and Strategy Builder (01/01/2027, the user's word).** With questions to tap nobody needs an AI to begin; what remained of the Builder is the talk, and it belongs to what is still open.
  - *The program decides what is open, not the AI:* `open_points` lists unanswered basic questions, "Not sure yet" and missing targets. Nothing open: the task is the check alone, without a word about a talk. Optional questions are never named as open.
  - *Variants instead of a proposal:* the Builder recommended one division of the money. Now two or three with the same assumed fall, none preferred: possible options, no personal recommendation.
  - *Kept:* the keys `strategy_check` and `strategy_check_language` in `config.ini` (an older CaSa reads them), the old button, the old places on the help page.
  - *Help per question on one page* (`strategy-questions.md`, the user's wish) instead of longer messages: a link costs one line. Examples with round figures, no recommendation.
- **Strategy by tapping: three levels, the file keeps its words (01/01/2027, the user's concept and corrections).**
  - *Words for people and words in the file are kept apart* (`label`, `stored`): the names could become clearer without an older CaSa losing an answer.
  - *Loss budget, loss limit and largest position are three limits* (the user, against the first proposal): with a changing distance to the limit the budget does not follow from the other two. It is a detail of the loss limit, asked right after it, no main question.
  - *What one can afford to lose and how one reacts to a loss are two questions.* No risk profile is derived from either.
  - *A tap that replaces something is shown old and new and needs Save*, the first answer to a single question does not. It costs one or two taps per change and was kept on purpose: an answer must not change in silence.
  - *Contradictions inside a page are impossible; those between pages are not checked by CaSa* (e.g. money needed in three years and only crypto). Judging them is the matter of the Strategy Guide.
  - *"Not sure yet" goes to no Guide*, because it is no rule; the two strategy files hold it.

- **The strategy stays one text in `[strategy]`, with headings (01/01/2027, the user's "Ja").** A section or file of its own per topic would break `[targets]` or be invisible for an older CaSa. Further lines of an answer are indented, so none can look like a question.
  - *Old texts are not sorted in*, neither by CaSa nor by a button: a wrong place changes the meaning. No "1 of 3 answered": nothing has to be filled in (changed 02/01/2027 on the user's wish, see "Numbers on the topics"). The risk profile is never derived from an answer.
  - *What no AI may get stands in lines with `#>`* (the user, 01/01/2027: recognising words is not enough, and a change of the version must not send anything). Every older CaSa skips and keeps lines with `#`, tried with the program of 0.1.47 itself. So the protection lies in the file, not in the
    version that reads it. Rejected: a second file (an older CaSa would not save it with a backup, and two files can part), and a switch in `config.ini` (an older CaSa does not know it).
  - *Other rules need a release by tap for exactly the text that was shown;* any change of the text by typing or by a pasted block ends it. Text without a heading was never released, so it is moved at the start and the user is told once. The price: until this tap the Guide answers without the old rules.
  - *A pasted whole strategy never replaces unshared rules:* the AI did not know them. They stay until the user deletes them.
  - *The list of words stays only as a second net* for answers outside Financial safety and as a hint before sharing. It misses wordings; the docs say so.
  - *The AI is told that there are rules it does not get* (`main.NOT_SHARED_NOTE`), or it would call them missing.
  - *Strategy check answers with `Changes:`* instead of the whole text, because a whole text can lose a rule without a word. `Rules:` still works, but it drops nothing any more.
  - *Strategy Builder completes, it does not start afresh* (the user, 01/01/2027, after a trial in which it changed 8 of 17 answers; the task had asked for a fresh start since 25/12/2026). No choice between "new" and "complete": what is there decides. Who wants a new one changes the answers one by one.
  - *The program holds the promise, not the AI:* `cl.strategy_changes` finds every answer a block would change, also a translated one, and the bot asks about each. Only line breaks and spaces are no change. No button "take all": it would be tapped without reading.
  - *AI access has three states for what the Guide gets.* Financial safety alone makes it yellow on the page, because it is true, but brings no note before a Guide, because it never goes there.

- **Alarm Journal: trigger and day of sending without a new column (01/01/2027, the user's "Ja" to the table).** A new column would stop the journal of every older CaSa after "Back to stable" (`read_journal` compares the whole header), and a second file would need its
  own link to the rows. So the two stand in the columns `alarm` and `time`. Old rows get no trigger and no guessed day: `–` and the day of the price. For the Loss limit the trigger holds the profit or loss in percent, which the alarm message shows too (the user's word; `PRIVACY.md`).

- **Delta Chat as an optional second messenger: an idea on the roadmap, low priority, nothing built (30/12/2026, the user's order).** Reason: Telegram can read chats with a bot. Telegram stays. First a small trial and its gain, no second complete set of
  menus. A layer that does not depend on one messenger comes only when the trial shows a gain and the effort is acceptable.
  - *Read on 30/12/2026:* all messages are end-to-end encrypted, the server still sees size and random addresses; free and open source ([help](https://delta.chat/en/help)). Python: `deltabot-cli`, an account and an invite by QR code or link
    ([quick start](https://bots.delta.chat/quickstart.html)). PyPI has files of `deltachat-rpc-server` 2.73.0 for Windows and for 64-bit ARM (Raspberry Pi); nothing was installed.
  - *Server [chat.adminforge.de](https://chat.adminforge.de/), run privately:* 30 MB per message, messages deleted after 20 days, accounts after 90 days without use, no recovery of an account. Its place was not found on the page.
  - *Open, decides about the gain:* buttons (none found for bots; [Webxdc](https://webxdc.org/) mini apps run without internet), alerts on time (iPhone: Apple's push service; Android without Google's service: minutes to hours late), recovery after
    a lost phone or a broken Raspberry Pi, the only allowed contact, silent and loud messages. Order of the trial (the user, 30/12/2026): first how fast Webxdc reacts, then one alarm with chart on both phones, the menus last.
  - *Webxdc as a remote control (the user, 30/12/2026; a technical option, nothing built):* the mini app only navigates and takes input; logic, charts, analyses and answers stay shared, no menu is kept twice.
    - *Feasible from the code, not tried:* every button of CaSa is already a label with a short text (`pf|...`), sorted to its function by the start of this text, and `func.pushover` takes buttons as plain rows. So no second description of the menus is needed: the app sends the
      text of the tapped button, the same function runs, its answer comes back as text and rows of buttons, and one general page draws them. An adapter would take the place of the Telegram objects (`edit_message_text`, `reply_text`, `answer`), as `tap_button` in the tests does.
    - *The work is there:* the functions speak to Telegram directly (about 100 changed messages and 115 answers in `telegram_bot.py`), some wait for a typed text or a pasted block, texts hold Telegram's HTML. A rebuild of all menus into one data structure would be larger and has no gain for Telegram alone.
    - *[Example](https://github.com/deltachat-bot/webxdcbot):* MIT, Python, a bot that gets a message from its app and answers into it; last change 02/2024, made for `deltabot-cli` 3 (today 9). A pattern to read, no base to build on.
    - *Main risk:* by the [specification](https://webxdc.org/docs/spec/sendUpdate.html) an app may by default send only every 10 seconds, sooner taps can wait much longer, and an update holds 128 KB. What Delta Chat really allows is measured before anything else. A noticeable delay at every choice in a menu rules it out for CaSa (the user, 30/12/2026).
    - *Smallest trial:* one existing menu without a typed text (`/settings`) through the adapter, on iPhone and Android: seconds per tap, lines of code, changed lines in the menu functions (aim: none). Fails one of these, it ends there. The Telegram part must not become more complex for this option (the user, 30/12/2026).
  - *Before anything is built:* the user's word, terms and `PRIVACY.md` (a new service), `pip-audit` for the packages.

- **Strategy check: keep unless there is a strong reason, no search for companies (29/12/2026, the user's word).** Who already owns the assets pays for every change with effort, taxes and fees; a check that proposes something at every call does harm.
  - *Changed:* keep is the normal case; a change needs a strong reason that holds for years and a concrete benefit, sorted by importance, without a fixed number (a limit could hide something important). After "keep" there is no question. The
    result stands first. New companies are the matter of the Screening Guide.
  - *Trial, invented strategies, one answer each:* a sound one: "keep, nothing needs to be done"; one with seven planted weaknesses: all found, none of four traps taken, the calculations right. It proved that the targets break the limit for
    technology but proposed nothing for it: the words "the one change" were the likely cause and are gone.
  - *Final text, three answers for each strategy (one in the user's app, two by Claude):* the sound one kept three times, all seven weaknesses and a way out for the limit found three times, the part to read first 109 to 210 words. The whole
    answers got longer than before (in the app 887 instead of 572 and 1,081 instead of 934 words). Both answers of Claude proposed to sell a part of an asset for a goal near in time; the app did not.
  - *Limits:* few runs; not compared directly with the text before on the same data. An AI can still advise a change too easily. To watch in real use.
- **Screening Guide: one look across all 22 sections, ten finds at most (29/12/2026, the user's word after two trials of their own).** The search part names the 22 sections of NACE Rev. 2.1; at least one search each, no choice of themes, no
  quota, about 20 candidates, a list of ten at most, briefly checked. An article only for the one the user names. `/new_asset` too until 01/01/2027: in practice the user missed it, so each idea has its own line now. It saves an asset without alerts, and CaSa checks the symbol first. Since the same day on, off and remove have their line in both guides, and CaSa asks before each: a copied line must not change anything by itself. An asset is removed only as a duplicate, when it is no longer traded, or when another saved one shows all of it; a high risk class is a rule for buying, not for watching.
  - *Why:* an AI that chooses its fields itself chose the same ones again and again (water in 18 of 20 answers, in no text of the task). A first broad text let it pick four themes: a narrowing nobody wanted.
  - *Trial with the final text* (one answer, made-up list and strategy): a finding of its own for each of the 22 sections, 15 candidates named and left out, five finds; the main figures compared by web search, none wrong, one weak point left out.
    The user would watch one of the five of their own will, the measure fixed before. One good answer promises nothing for the next one; whether a section was really searched cannot be seen from outside.
  - *Taken out before it was ever published:* four of the 87 divisions in turn with a saved state, a line in `/screening` and a message back from the bot. The broad search needs none of it and is easier to understand.
  - *From the trials:* the list is called a snapshot (two answers, no name in both); the figure comes from the latest original report that contains it, else it is marked; falling business, organic against bought growth, and a lowered forecast
    against an expected decline are looked for on purpose.
  - *Source and terms of the names, read on 28/12/2026:* the EU vocabulary ([SPARQL](https://publications.europa.eu/webapi/rdf/sparql), `data.europa.eu/ux2/nace2.1`), word for word as in
    [Regulation (EU) 2023/137](http://data.europa.eu/eli/reg_del/2023/137/oj) and in the manuals of 2025 and [2026](https://ec.europa.eu/eurostat/web/products-manuals-and-guidelines/w/KS-01-26-047). Both manuals: CC BY 4.0, credit and
    a word on changes; [Eurostat's notice](https://ec.europa.eu/eurostat/web/main/help/copyright-notice) says the same. The legal notice of EUR-Lex could not be opened. Named in the file for the AI, the readme and commands.md.

- **Screening Guide: new assets on opened sources and a valuation of today (28/12/2026, the user's order).** Criteria fixed before the answers, made-up lists, answers and ratings without knowing which text was which.
  - *First version against the old text* (24 answers, search only): 12.2 against 9.0 of 14 points, better on all four lists with both raters. Not taken over: three times an old valuation carried an argument (once a price/earnings ratio of 86, that day it was about 44).
  - *Second version* (6 answers, search only; valuation at most a month old): no old valuation, but open in 6 of 6 answers, 10.4 points. Not taken over.
  - *Third version* (6 answers, now with opened pages): 43 of 44 statements checked stand in the source named (second version 28 of 36), no old valuation, open in 1 of 6, at most 574 words, 13.3 against 9.9 points for old answers on the same lists. Taken over.
  - *Limits:* text and means changed together, so the gain is not the text's alone. Two borderline cases: a profit growth of 2025 was used although the newer one was much lower; a sentence on a competitor held only for one of its divisions. Six answers, half of them on the same company, are no proof of lasting reliability. Only one AI was tried; one that cannot open pages was not tried with this text.
  - *Discovery hardly changed:* in the first 24 answers the AI named every candidate in a search before a result showed it, and it looked for the same company in 16 of 18. The text makes the reasons better, not the finds. Idea for later: let it search first without a company's name.

- **Setup for Mac and Linux with an own Python, without uv (28/12/2026, the user's order to check uv).** `install_casa.sh` loads one fixed file of python-build-standalone, compares its SHA-256 and starts the Python part of `install_casa.bat`; Windows does the same when no Python is there.
  - *Why not uv:* it installs the very same Python builds. Measured on a clean Debian 13: uv 10 seconds, this way 40 for the whole setup; uv adds a program of 38 MB that itself must be loaded, checked and kept up to date, its environments have no pip (the update button uses pip), Linux on ARM is only its tier 2 ("guaranteed to build", tests not run there; [platforms](https://docs.astral.sh/uv/reference/policies/platforms/)). It would replace about ten lines of the script. Look again when the installation of the packages gets slow or CaSa gets a lock file.
  - *Why not the system's Python on Mac and Linux:* often too old or without `venv`, needs administrator rights, and an update of the system can break `.venv`. On Windows a Python that is there is still used, so nothing changes for existing installations.
  - *Licence:* python-build-standalone MPL-2.0, CPython under the PSF licence (GitHub, read 28/12/2026). CaSa does not redistribute the file: the user's computer loads it from GitHub.
  - *Duty:* the Python stands still until version, date and five checksums are changed in both files (a test compares them). Look at it before every stable release.
  - *Compared with the way by hand, criteria fixed before:* commands and files by hand on Linux and Mac: 2 programs to install, 6 commands, chat id looked up, 2 files written; now one line and the questions. Windows: the same double-click. After a break-off in the middle of the packages: before a broken mixture, now the folder was byte for byte as before. Own files unchanged in every trial.
  - *Limits:* no Mac; Telegram was a replica; ARM was emulated. No checksums of the packages (`pip --require-hashes` would change `requirements.txt` for the Pi too: not done).

- **Market Flows: an idea on the roadmap, nothing built (27/12/2026, the user's order).** Asked for: monthly flows between seven asset classes, a pie of the invested wealth, bars, a comparison with prices.
  - *Source for a first version:* the ECB, `https://data-api.ecb.europa.eu/service/data/`, no key, tried on 27/12/2026. Monthly outstanding amounts (type 1) and transactions (type 4): `IVF.M.U2.N.10.L30.A.4.Z5.0000.Z01.E` equity funds, `.20.` bond funds (both since 01/2009), `.80.` commodity funds (only since 01/2026, 21 billion euro), `.TE.` ETFs (contained in the others, never added to them); money market funds `BSI.M.U2.Y.V.L30.A.4.U2.2300.Z01.E`. Latest month on that day: 10/2026. Reuse is free when the ECB is named and own calculations are stated ([terms](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html)).
  - *Limits:* the place is that of the fund, not of the investor or of the money; direct purchases are missing; funds that hold funds can count twice; no split into government and corporate bonds by type of fund, none into private and institutional investors in these series.
  - *Measured on these data:* equity funds had inflows in 76 % of 214 months, bond funds in 81 %. "Money flows in" is therefore the normal case: only the comparison with the usual flow says something.
  - *Not usable as they are:* World Gold Council (terms forbid automatic reading without permission), BlackRock (PDF, copying needs approval), CoinShares (pictures), ETFGI (data for subscribers), Morningstar and ICI (refused automatic reading; terms not read). SEC N-PORT: 400 MB per quarter, without money market funds. Fed Z.1: quarterly.
  - *Flow and price:* a flow and the price move together in the same month; in US funds 1984-2008 85 % of that was reversed within four months ([Ben-Rephael, Kandel, Wohl 2012](https://en-coller.tau.ac.il/sites/nihul_en.tau.ac.il/files/RP_219_Wohl_0.pdf)). ETFs with high inflows did worse later than those with low ones ([Brown, Davies, Ringgenberg 2021](https://ideas.repec.org/a/oup/revfin/v25y2021i4p937-972..html), abstract only). No source was found for a meaning of the four combinations of price and flow: they stay out.
  - *Left out of a first version:* the pie (assets of funds are not the invested wealth), the four combinations, "risk-on" or "risk-off" as a verdict, any influence on alarms.
- **Knobit, the figure of the author, only on GitHub and only small** (27/12/2026, the user's word). It stands for the author, the logo for CaSa: one animation in the personal section of the readme (with a still for less motion), and small
  animations on the learning pages, each with one fixed meaning (the user's wish the same day: nine times one still was too static): yellow warning triangle = typical mistake (glossary 9, alerts 1, setup help 1), light bulb = tip (glossary 2, backtest, commands 2), calculator = worked example
  (glossary 2, commands 1), magnifier = how to read it (alerts 2, situations), jump = done (installation, Raspberry Pi; places of 29/12/2026: the user's choice). Size 64 pixels, 2.4 seconds of motion, then 8 seconds still, a still for less motion, never two moving pictures on one phone screen (measured at 375 pixels, at least 846 apart; only an opened "How is it calculated?" of Chart
  Activity is nearer). Always to the left of the text; the user saw it on the right, in a table, in a line of its own and beside a heading only, and chose the left with the text flowing around it. Beside texts that were there already. Bulb, sign and tick were drawn for this, large (the user: the first ones were hard to recognise); the sign took the place of a bug hunt, because a "bug" is a fault of the program and not a wrong reading; each one must be understood at 64 pixels without motion too. Not used: spin, sprint, laptop (decoration). None beside a picture that already moves, on the comparison, security, privacy and configuration pages, none in alarms, reports, charts or tables. `/screening` only draws the last table again (about 2 seconds), so a search animation would claim a search that is none. Origin: made with ChatGPT from the
  user's ideas and profile picture, the GIFs written by a JavaScript program (the user's statement); said in the readme, "How CaSa is made". Terms: OpenAI's Europe Terms of Use give the user the rights in the output as far as the law allows
  (https://openai.com/policies/eu-terms-of-use/, read as a search result on 27/12/2026, not in full). Whether such a picture is protected by copyright is unsettled.
- **New address of the project on GitHub (27/12/2026, the user renamed the account to GreenKnobit).** GitHub forwards the old address, but the old account name can be taken by anybody, and a repository of the same name there ends
  the forwarding (docs.github.com, "Username changes"). A Git copy keeps its address for ever, so a new version alone does not help: the rehearsal showed that an old CaSa installs from whoever owns the old address. Therefore CaSa replaces exactly
  this one address at its start and before every update, and does not update when that fails; forks and other addresses stay. GitHub retires the old pair of owner and name for good when a public repository had more than 100 clones in the week
  before the renaming ("Username reference"); CaSa had far more by GitHub's own count, but this cannot be tested without taking the name, so nothing relies on it. Holding the old name with an empty account is no way: GitHub forbids name
  squatting. The releases and the history are not changed.
- **The repository is called CaSa (27/12/2026, the user's wish).** `GreenKnobit/CryptoStockManager` becomes `GreenKnobit/CaSa`, before the stable 0.1.47 and the new Pi image, so that both carry the final address. GitHub forwards the former name inside the same
  account; that ends only when a new repository of that name is created there: never do that. CaSa recognises both former addresses (`main.OLD_REPO`). The order matters: first rename on GitHub, then push, because the new address does not exist before.
  Not renamed: the class `CryptoStockManager`, old entries of the changelog, the folder of an installation (no user gains from it). An older `casa-update` follows GitHub's forwarding.
- **What was taken from the external overall report and what not** (26/12/2026, the user's "Ja" to four points). A failing picture is told from an outage by asking Telegram for a sign of life, not by a list of error codes: the error does not say whether the upload or the connection failed. A loss limit alarm goes before other messages; a picture that may come twice was preferred to an alarm that comes late. The trial load runs in the old version before the restart instead of
  a starter program of its own that rolls back: no second program that can fail, and the way back is the same as for a failed pip. The check of `main` is cheap and stops a tag on foreign code, but not a stolen account; that needs two-factor sign-in, the rules on GitHub or signed tags (a separate decision of the user). A pasted block gets
  a preview because nobody typed its prices; a typed line is the user's own word and stays direct. A Save button has a number instead of a time limit: it is right or worthless, without a clock. Later, each on its own: checksums of the packages, a new Pi image.
- **AI answers are marked, charts and alarms are not** (26/12/2026, the user's "Ja"; not legal advice). Read: the Commission's guidelines on Article 50 of the AI Act, C(2026) 7702 of 05/11/2026 (https://ec.europa.eu/newsroom/dae/redirection/document/131215). Open source is not exempt (point 23); a single
  prompt with a single reply can be an interaction (point 30); source code needs no marking (68); a provider may rely on the marking of the model's provider but stays responsible (74); a text is published only when many unrelated readers can reach it, and financial matters can be of public interest (131). Anthropic says that text of its current models
  carries a watermark, also through the API (https://support.claude.com/en/articles/16266773-how-claude-marks-ai-generated-content). So: `func.AI_LABEL` above the Guide (API), the only AI answer CaSa shows itself; one section in the readme and a line at the top of five pages, because no expert review of the texts is claimed. The line names no share of the AI, because none can be proven (a co-author in a commit does not show it).
  What CaSa does to an answer: the sentences stay word for word (`test_the_sentences_of_the_ai_arrive_word_for_word`); short lines (Opportunity, Profile fit, Strategy fit) and the plan block are taken out and shown again in CaSa's form, CaSa's own figures are put in between, long answers are split. Open, only for a lawyer or the
  authority: whether a free project that takes donations counts as a provider.
- **The AI notice is only in English** (26/12/2026, the user): the first version followed the language of the Telegram app, so one message mixed two languages. The language of the answer stays a choice.
- **All sources in one line, "Powered by CoinGecko" in 10 points** (28/12/2026, the user's word): the draft had 7 points for the whole line. CoinGecko's API terms 4.3 (read on 28/12/2026) ask for a legible font of at least size 10 and name no unit; in points this is met for sure. The other sources stood there in 7 points; since later that day all have 10 points in a paler grey (contrast at least 3:1, so that the line stays legible), on the user's wish.
- **The data sources stand in pictures, messages and AI files** (26/12/2026, the user's word; not legal advice). Wording and size after CoinGecko's API terms (https://www.coingecko.com/en/api_terms, 4.3: "Powered by CoinGecko", at least size 10) and the terms of Binance (entry "Market data").
  Only sources that really delivered are named. In messages (the user's form, the same day): the link to the explanation, an empty line, one source per line with links, Yahoo for stocks too. The word that Binance's data were changed stands in the picture. **Files for an AI, unsettled:** Yahoo asks for permission before its data are passed on. CoinGecko's API terms say nothing about AI; its support page (https://support.coingecko.com/articles/1043089972-what-are-the-differences-between-commercial-and-custom-licenses,
  read 26/12/2026) excludes training of AI models under the current licences and does not mention handing data to an AI for an analysis. An AI app may use chats for training unless the user switches it off (PRIVACY.md says so). AI files hold no Binance data. A named source is no permission. Public display with attribution is described there for
  the paid licence, so public examples stay invented.
- **A group id stops the start instead of being ignored** (26/12/2026, the user's word): silence would leave the user without alarms and without a reason. One message goes to that chat, with the way out and without private data. An installation
  that ran in a group on purpose stops with the update; that is wanted, because every member could control it. Telegram gives private chats positive ids, groups and channels negative ones or names.
- **Market data: what was read about their use** (26/12/2026, not legal advice): Yahoo's terms (section 2(d)) forbid automated access without express prior permission, no exception for private use was found; the readme of yfinance speaks of personal use. CoinGecko's API terms (4.3)
  ask for a visible attribution, legible, close to the data, with a link. CaSa shows it since 26/12/2026 (next entry). **Binance API Market Data Terms**, version 1.0 of 04/12/2026, read in full the same day
  (https://bin.bnbstatic.com/static/cms/cg08ou2ak0tn7mcplvfg/file/357e770240217327e18cb0709bffb5012253c00efaa7b52eb96add4d2fdb99c9.pdf): derived charts and indicators are covered (2.4); CC BY-NC-SA 4.0 (3.1), commercial use excluded (3.4); a redistributed derived work names Binance
  and keeps that licence (4.5); no impression of a partnership, the name not used to market consumer software (8.2, 8.3). The licence is about the data and pictures drawn with them, not about CaSa's code (AGPL): the code holds no Binance data. In CaSa: volume profile of crypto charts, candles and zones of the hourly crypto chart.
- **Four-week measurement of the prices first, rules later** (26/12/2026, the user's word): `price_log.py` only writes down. A second request to the same provider is no confirmation; for crypto Binance is the second source, for stocks there is none.
  The first close CaSa saw is kept for 30 days, so that a later correction shows. A changed threshold or a new rule needs the result and the user's word.
- **A notice before every use of an AI, joined with the choice of the language** (26/12/2026, the user's wish for a deliberate "Yes" without an extra tap; not legal advice): read were ESMA's supervisory briefing on advice (ESMA35-43-3861: paragraph 65, a clear
  disclaimer does not prevent that something counts as advice; 64 and 66, it can be of some use; 24, automated systems count too) and BaFin's leaflet on investment advice (Anlageberatung, version 02/2025).
  Advice is a personal recommendation of a named instrument that rests on the personal circumstances or appears to; naming only a kind of investment is not enough. A licence is needed among others when it is done
  commercially, and free of charge does not help when it promotes income indirectly. The leaflet was searched for AI apps and for the effect of a disclaimer: nothing found. So no wording is called legally safe; the notice says what is
  true: what can be wrong, who does not check, where the data go, who decides. Declined: a second question, a page of its own, a line in the file (the AI reads it, not the user), saving the "Yes". Open, only for a lawyer or BaFin: whether the task CaSa writes counts, as the answer often names one ETF. Letting the user pick the fund would help more, but is a hard step for beginners.
- **Big players weighed by the evidence** (20/12/2026, the user's question whether the Guide looks at Cathie Wood and Warren Buffett; research read the same day): opportunistic insider purchases carry information (Cohen, Malloy & Pomorski 2012, full text: 0.82 % a month value-weighted for opportunistic trades, about zero for routine ones; Lakonishok & Lee 2001: purchases, not sales; German directors' dealings after spreads hardly, Dickgiesser & Kaserer 2008); copying Berkshire's disclosed buys beat the S&P 500 in 1976-2006 with a shrinking reaction (Martin & Puthenpurackal 2008); hedge funds' hidden positions beat their disclosed ones (Agarwal et al. 2013), a 13F is up to 45 days late and shows longs only (SEC FAQ); no study found that following ARK's trades or celebrity managers helps. The Guide keeps the check but weighs it so; Citadel and Bridgewater left the examples. No own data source for insiders yet (roadmap: insider trades).
- **Guide: checks without a result only named** (20/12/2026, the user's wish: "say that you analysed it, but nothing relevant happened"): before, a point that changed nothing was left out silently, so the reader could not tell whether it was checked; describing every check (as the File Details did) made the text long. Now a short last section "Checked, nothing relevant" names such checks (e.g. big investors) without details; a check that failed stays under "Still open".
- **What Fear & Greed is made of** (20/12/2026, descriptive, no returns, so no trial; script in the session scratchpad, data = `backtests/results/fear_greed_history.csv` and the BTC-EUR price file of 12/12/2026):
  Bitcoin's own price figures of the day before explain 74 % of the index's daily ups and downs since 2018
  (linear; distance from the 200-day average alone 56 %, 30-day change 50 %, fall from the 365-day high 49 %;
  first half 75 %, second half 82 %). 95 % of the extreme-fear days (below 20; 378 days in 19 phases, median 34
  days, up to 79) were below the 200-day average, median -48 % from the 365-day high, with a higher volatility
  (72 % against 52 % a year); extreme greed (above 80; 149 days, 7 phases) never was. So the index mostly repeats
  what CaSa's figures already show; the rest (social media, dominance, searches) is about half its spread. The
  prompt now says this instead of only the weights of the method. Research read the same day agrees: price alone
  explains about 75 % of the level, the correlation with the past 30 days is 0.72 and with the next 30 days 0.12,
  and two "buy fear" rules lost against buy and hold (Shah, QuantInsti 2026); forecasts with past data only were
  worse than the plain average and extreme greed, not fear, came before the highest returns - momentum, not a
  reversal (Szeberenyi & Kovacs, Digital Finance 2026); investor sentiment works mainly across speculative, hard
  to value stocks and over longer horizons, not as timing of one asset (Baker & Wurgler 2006); survey extremes are
  a prompt to review, not a timing tool (AAII, Rotblut 2014). What it can give: risk context (higher volatility
  at both extremes) and discipline - fear alone is no reason to sell, and none to buy. The surveys (15 % of the
  method) are paused and the formulas are not published.
- **The close above resistance after a base is no proven entry** (20/12/2026, `backtests/base_breakout.py`,
  registered 01/12/2026, its first run never written down): a touch of the support zone S1 within 60 days,
  then the first close half a daily range above R1 - the entry rule of many strategies and the user's - gave
  no edge over an average day of the same stock after 60 days (assets -3.2 / +1.0 points in the halves,
  neutral -0.4 / -1.1), neither did the break alone. Nothing changes in CaSa; the Guide keeps following the
  user's strategy, which says itself that its rules are not proven. Waiting for the break costs room to the
  stop (the user's AI review of 20/12), and this test does not show a benefit that pays for it.
- **No slope ranks in the score** (20/12/2026, `backtests/slope_volume.py`, the user's idea): the score already
  ranks the 5-day slope of the price (ROC5) and of the volume (VROC5); slopes of the other figures would count
  the same move again. The user's two hypotheses were tested on CaSa's own ranks, written down before running:
  a steep rise (top 10 % of 100 values) with falling volume was followed by an average 60 days (no fake), and
  rising volume after a steep or a slow rise brought no edge either (slightly below average days, not
  significant) - in both universes and both halves, DSR <= 0.01. So no new score part and no new sentence; the
  "possible fake-out" wording of the score is description, not a tested warning.
- **Crypto Fear & Greed stays background** (20/12/2026, `backtests/fear_greed.py`): for Bitcoin neither a fall of the index below 20 nor its recovery above 25 showed an edge (too few independent cases: 20 and 19 weeks of the 60 needed; described: after 60 days 9-12 points worse than an average Bitcoin day, also against days of the same market phase). The line stays information; do not offer it as a signal again without new data.
- **AI evaluation: CaSa computes the risk, the AI explains it** (20/12/2026, the user's go after the review of their concept). (1) Risk class 1-7 = the limits of the EU PRIIPs classes (0.5/5/12/20/30/80 % a year) applied to the plain volatility of the daily closes in EUR over five years: CaSa's own class, not a product's official one. Volatility, downside deviation and expected shortfall ranked the assets almost alike (Spearman 0.99) and volatility was the most persistent between the first and the last five years (0.73; the largest fall 0.11). As in the EU rule a class changes only after four month ends in another class: check of 124 assets of the backtest price files, 0.18 -> 0.13 changes per asset and year, the most 9 -> 3 in five years. Less than two years of history: no class. (2) The yardstick is the world stock market, VWCE.DE (FTSE All-World, in EUR): "x times as volatile" (Finanztest's idea of a factor against the world market). (3) Stocks: the OFR Financial Stress Index (free CSV of the US Office of Financial Research, about two business days late) instead of CNN's Fear & Greed (no official access); its words come from the percentile since 2000, because its median is about -1.3, not 0. (4) The position in euro only from CaSa's figures (stop-plan, the largest fall); the AI must not estimate other amounts. (5) Price levels as text lines, not a second picture: exact numbers, the chart already draws support and resistance. (6) No risk block below alarms: it needs five years of prices per asset in every daily run; `/analyse`, plan and date alerts and the Guide have it. (7) The Guide (API) gets the block from CaSa after the short verdict (the AI is told not to repeat it); the File version asks the AI app to write it, keeps Details to six subsections and moves the blocks to an appendix. (8) The short verdict ends with a review date. A blind comparison of old and new Guide answers costs API money: only with the user's word. The risk/return picture of the whole portfolio is left for later (roadmap).
- **Data checks before any calculation, by scope** (20/12/2026, stage 2 of the data-quality review, the user's
  go): one module `data_quality.py` with pure functions at the end of `get_stock` / `get_crypto`, so live runs
  and backtests see the same data. A finding names what it touches instead of stopping the asset: WARNING =
  cleaned and named (doubled day -> the last value, a future row out, high/low repaired per day), ERROR =
  that scope is off (volume: the volume signals rated neutral; today: no alarms and no AI request, while
  chart, value and summary stay - an old price is still the best value of a position). Thresholds from the
  review's scan: stock prices > 5 working days old named, > 10 block (holidays and Golden Week reach 5);
  crypto > 2 days after the end of its last UTC day; volume off with > 20 % of the last 20 values zero or
  missing (one large DAX stock had about 13 % filler days in 2025, cleaned by the filler rule); a wick above
  2x the body is a bad tick (only the wick goes, the day stays). A missing volume stays NaN: 0 means no trade
  and made the gaps invisible. Indices and exchange rates never have volume: no note. Not built: a second
  price source, z-scores on returns (fire on real news days), a market calendar, a switch per threshold.
  Real check 20/12 with the assets of the user's file (daily and hourly): see status.md.
- **An update sends two messages** (20/12/2026, the user's wish): the offer with "⬆ Update now" changes in
  place to "⏳ Updating …" (no reply, no "installed" message) and the start message of the new version begins
  with "✅ Update complete" (before: offer, reply, "installed. Restarting", start message, "Update complete").
  Failures keep their own message. `/update` keeps its short "Looking for …" reply: the check can wait behind
  a running analysis.
- **The chart names its currency** (20/12/2026, the user's question): a chart in the prices of a foreign
  exchange says so in the line below it ("100 day chart in USD, …"; first above the chart, shortened and moved
  down on the user's wish the same day); a euro chart says nothing (the default). Before, only the axis signs and the legend showed it. The label "volume profile estimated from
  daily ranges" is gone (the user's wish the same day): the profile is only to look at, the docs explain it.
- **Finished trading days for signals, the current price for price alarms** (20/12/2026, stage 1 of the
  data-quality review, the user's rules): indicators, score, zones, patterns and every close-based alarm use only
  finished days; a running day (exchange hours + 15 minutes, crypto until 00:00 UTC) is cut off with
  `func.finished_days`. Missing trading hours count as a running day ("to be safe"). Loss limit and sell-zone
  keep the current price and are marked `Intraday`; position and P&L use the current price. Crypto plan stop:
  the 00:00 UTC close (before: the last analysed price of a day). Price ROC5 keeps its basis (start of the
  line, so the ±10 % thresholds of Positive-5/Negative-5 keep their meaning; a start ≤ 0 falls back to the mean);
  VROC5 is measured on the mean, because a volume line often starts near or below zero. Hourly data is not cut.
  The alarm backtest again with old and new code on the same prices (`backtests/data_correction.py`): no
  decision of rule 10 changed; Score>8 about 2 % fewer signals; the excess after 60 days moved by at most
  0.4 points for stocks.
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
  Looked at again on 26/12/2026 (backtesting.md, two rows): still no better signals. A quieter Cross-EMA Buy message (from a distance of 12 % of the average daily
  range on) missed the goal written before the count for stocks and saves only 8.4 % of all Cross-EMA messages: Cross-EMA stays as it is (the user, 26/12/2026).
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
  60 days (133 cases, 6 coins). So the pattern stays an info. Script `backtests/patterns.py`, charts in
  `backtests/results/` (local).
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
  release page is not needed (only the Pi image is attached to a release: `pi-image-3` since 27/12/2026, before it `pi-image-2` and `pi-image`).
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
  against the stocks of assets.ini (bars like the other figures, at least 10 stocks; since 12/12/2026 against a
  fixed list, see "Quality figures against a fixed list"). Information only, no
  alarm: the studies measure about 12 months, and Yahoo has only about 4 years of accounts, too few for an
  own backtest. Cache `fundamentals_cache.json`, 7 days; refreshed before the daily stock analysis.
  Added 11/12/2026, for the AI only (after an article with AI prompts for stock analysis): free cash flow / net
  income over the years Yahoo has (profit that arrives as money; accruals) and EV/EBITDA at the past year-ends
  (cheap against its own past). Not ranked and not in the message: 4 years and rough market values (market value
  now times close then / close now, buybacks and old exchange rates ignored) are enough as context, not for a bar.
  Not for banks and insurers. Not tested whether it improves decisions.
- **What the price assumes, and a figure behind the 5-year reason** (11/12/2026): after Expectations Investing
  (Mauboussin & Rappaport; the authors' tutorials, not the book), the Base Rate Book (Mauboussin, Callahan & Majd,
  2016) and Damodaran's Narrative and Numbers (slides). A fall alone says little; the question is what the price
  still expects. CaSa reads it like a reverse DCF: the yearly growth of free cash flow for 10 years (then 2.5 %)
  at which the cash flows, discounted at 8 %, equal today's market value. The AI compares it with the share of
  the 1,000 largest companies of the same size (sales in dollars of 2015) whose sales grew that fast after
  inflation over 10 years (1950-2015; above 25 billion dollars of sales the median was 1.8 % a year), because the
  book finds the base rate should get most of the weight from 3 years on. Rough on purpose, and the prompt says
  so: last year's free cash flow (the figure is too high after heavy investment, at a cyclical low or with a
  financing arm), one return for all, free cash flow growth taken as sales growth. With today's price (the cached
  market value moved by the price change since loading), for the AI only, not for banks and insurers.
  Since 20/12/2026 (the user's AI review of a Guide answer) the start is the free cash flow of the last 12 months
  (Yahoo's trailing cash flow, one more request) when they end after the last yearly accounts: for one large US
  company the positive year 2025 gave "43 % a year", while the 12 months to 30/09/2026 were clearly negative ("not
  computable"). The line names the period and adds a warning when that free cash flow was below half the net
  income of the same period (the 12 months: Yahoo's netIncomeToCommon; a year: the income statement) - a rough
  threshold, not tested (another large US company: 42 %). The 5-year plan of a single stock also says why it rather than more of the world stock market
  (Bessembinder 2018: most single stocks did worse than the market over their listed life).
  Damodaran: a story that moves no value driver (sales growth, margin, investment, risk) cannot move the value,
  so the 5-year reason and `thesis-5y` name their figure and the break is a figure where possible.
  Read at the same time, nothing built: the CFA report on LLM bias (Tait & Pisaneschi, 2026: framing changed the
  scores, a definition of the bias in the prompt did not help, both views side by side helped most; CaSa's prompt
  has no "avoid bias" sentence; own framing test on 11/12/2026, see framing-test.md: all 96 verdicts the same
  in both wordings, so no change) and Bailey et al. on PBO
  (see backtesting.md). Not tested whether it improves decisions.
- **Four more papers** (11/12/2026, the user's summaries checked against the texts): Piotroski 2000 and Tetlock,
  Saar-Tsechansky & Macskassy 2006 (working paper) read in full, Mauboussin & Callahan "Valuation Multiples" (2024)
  in full from a mirror of the PDF, their "Probabilities and Payoffs" (2025) only from two summaries (the original
  refuses automated reading). Built, all for the AI only:
  - Piotroski: changes in financial strength, not only levels; the gain sat in small and medium firms without
    analysts, hardly among the largest. So Profit and Safety of the year before go into the AI quality line
    (getting stronger or weaker, telling for a turnaround or a cyclical), not into the message and not as a
    signal; no F-Score (decided on 30/11/2026, still valid).
  - Valuation Multiples: a multiple misses return on capital and the investment a business needs; a firm with
    much depreciation has a lower EV/EBITDA at the same value, and research or marketing booked as costs makes a
    firm look dearer (Microsoft 2023: 24.2 reported, 16.9 adjusted). CaSa ranks EV/EBITDA across different
    businesses, so READING THE DATA says a low multiple is cheap only with similar profit and growth. No new
    figure (EBITDA/EBIT, return on capital): the AI knows the business, and the growth the price assumes already
    starts from free cash flow after investment.
  - Tetlock: negative words in the news predict lower earnings, but prices take it in within one or two days,
    and costs of 0.1 % per round trip ate the gain. CaSa already treats news as a reason to check, not as a signal.
    The user's point "which assumption did the news change" had a gap: the Guide did not see the saved 5-year
    reason. Now the plan line has it (`plan_long_text`) and the Guide names which assumption news or figures
    changed, or that none did.
  - Probabilities and Payoffs: nothing built. The Guide gives no probabilities, a first buy follows from the
    loss budget (no Kelly bet), the decision is never based on the past gain or loss, and the journals measure
    the average result (hit rate times win minus misses times loss), which is what counts.
  - The user's idea of four separate questions (robust, improving, priced in, entry pattern) was not built as
    a new display: the message has Profit and Safety, the Guide answers the other three in Why and the 3-month
    plan.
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
- **AI prompt: measured values, no CaSa verdicts** (03/12/2026): the user wants the AI to interpret, not CaSa.
  Part A gives figures (positions among the last 100 values, swing lows/highs with RSI, volume peak, score with
  its range) instead of words like "Strong down" or a checklist count "3/4", which the AI could misread
  ("Strong down" was a level, not a direction; "3/4" no probability). Raw price series are not sent: language
  models calculate badly, CaSa calculates. Facts the AI cannot find itself stay (data source, backtest result).
- **CoinGecko daily values belong to the day before** (09/12/2026): the value at 00:00 UTC is the close of the
  previous UTC day, its volume the 24 hours before. CaSa now dates it that way, so the largest move and the
  volume peak match the news (a Guide could not link the Bitcoin drop of 04/12 to the news of 03-04/12).
  Hourly data and Yahoo data are not shifted; crypto prices are not stored, so nothing has to be converted.
- **Targets and own strategy in strategy.txt, simpler assets.ini** (09/12/2026): the user wanted the target
  weights next to the strategy text and a clearer assets.ini. assets.ini now only says which assets exist and
  whether they have alarms (`on|off`, index); targets and alarms are independent (before, a target switched the
  alarms on). The type field was doubled by the section, the currency field was never used (Yahoo gives it).
  Old files are converted at the start, so the Pi needs no manual change. The strategy text goes to every AI
  prompt, because ChatGPT's review showed the AI judged buys without knowing the user's entry pattern.
- **Fear & Greed only for Bitcoin** (09/12/2026, user decision): the Crypto Fear & Greed index of Alternative.me
  describes the whole crypto market and is closest to Bitcoin; for altcoins it would add noise, for stocks there
  is only an unofficial CNN source. Always shown with the source "Alternative.me" (user decision); in the prompt
  as context only (it is partly built from price and volume, so no independent confirmation).
- **5-year view follows the entry rules** (09/12/2026): the Guide suggested quarterly buys right after saying
  that without a retest no buy fits the strategy (found by ChatGPT). The fixed-quarter example came from CaSa's
  own task text; now a long horizon never replaces the entry rules of `strategy.txt`. Personal entry and stop
  rules (e.g. the stop below the retest low) belong in `strategy.txt`, not in the general template.
- **Rates and dollar measured by CaSa, not searched** (09/12/2026): yields and the dollar from the web are easy
  to copy wrongly and cost searches that are needed for company news; Yahoo has them as daily series, so CaSa
  sends them as measured values like the market comparison. Only the market's expectations for the central banks
  stay a search task. Macro is background: 1-3 sentences only when it changes the decision, never a signal.
- **Guide: short verdict, then four open sections** (09/12/2026): the decision first (the notification shows the
  start); every former check keeps a fixed place, so nothing drops out when the sections are merged. The first
  version folded the sections in Telegram's expandable quotes - awkward to open on the phone, so the same day the
  sections became open with fixed headlines (Why, What speaks against it, 3-month plan, 5-year plan; only the
  verdict headline states the fact) and one or two paragraphs each. The two plans got their own headlines because
  they answer different questions; the dates of the next 4 weeks are one line under the counter-evidence (risks
  with a date) instead of a list inside the plan.
- **Quality backtest with SEC data and two fixed groups** (09/12/2026): today's figures would pick today's
  winners, and Yahoo has only about 4 years of accounts, so the figures come from the SEC with their filing date
  (US companies only). Thresholds are ranks at each month end, not fixed numbers (valuations and growth change
  with the years); only V1 (the strategy's figures) and V2 (the best documented quality) are tested, with a
  counter-check that must do worse, so that a good result is not one lucky pick among many.
- **Two hurdles for pattern tests: statistics and depot** (09/12/2026): a single depot path over 10 years can
  be decided by a few lucky trades, so the statistical test (rule 10, DSR, PBO, hold-out) shows whether an edge is
  real; the depot rule (at least the ETF's return, or a third less largest fall with at most 1 point less a year)
  shows whether it is worth it. The breakout level is stored on the breakout day, because daily recomputed zones
  can move during a pattern; both stop types count as trials while it is open which one is really used.
- **Binding test rules in the code, not only in the text** (09/12/2026, after an external review): a preliminary
  result (more than 5 % missing asset-months or a failed split check) blocks a release inside `common.release`,
  computed from the counts of the data report - a flag or a new run cannot lift it, only better data. An entry at
  or below the stop is not bought (a stop that is ignored would turn a stop trade into a trade without a stop, and
  the position size would divide by zero). The control uses only ATR values known before its purchase, and its 20
  days are one comparison value per trade (otherwise one trade would count 20 times). The variants are frozen
  (16 and 12 trials), and a test runs only after the function tests with hand-made price paths have passed - a
  mistake in the rules would otherwise only show up after the result was seen.
- **Dip vs. trend turn: no new alarm** (09/12/2026, `docs/dev/backtesting.md`): with a stop, none of the four
  entries beat random entry days of the same assets with the same stop distance, exit and costs, and no variant
  passed the release rules or the depot hurdle against the MSCI World ETF. The retest pattern of the strategy came
  about twice a year in the own stocks - too rare for a verdict, and without a sign of an advantage there; the simple
  trend turn after a fall was not better either. The strategy may keep the retest as a rule of caution, but CaSa
  presents it as unproven; the ETF savings plan stays the benchmark.
- **Retest no longer required** (11/12/2026): after the dip vs. trend test the user dropped the retest as a
  condition for a buy in `strategy.txt`; it stays welcome. The breakout that replaces it as the preferred
  confirmation had no edge either (chart pattern breakouts, 28/11/2026), so no entry rule is presented as a
  forecast; the stop rests only on a confirmed swing low, and the size follows the user's loss budget. CaSa's Guide
  examples were made neutral; personal rules stay in `strategy.txt`, not in the template.
- **Entry rules: no new rule, but a conflict to name** (25/12/2026, `docs/dev/backtesting.md`): breakout, near stop and a ratio of 2:1 almost exclude
  each other (all rules in 1 % of the random days in a fall). No single rule showed a protection beyond the stop and the size of the position, and buying in steps
  was only a smaller position; 81 new stocks and the comparison with the world ETF gave no other picture. So no entry is presented as better; the limits of the profiles stay; a breakout or retest that the own text only prefers
  is no condition, CaSa works the conflict out (`main.entry_check_text`, one line below the profile in the request) and the Guide names it when it matters. A purchase today is judged at
  today's price (`_profile_line`), "not yet" at the level the plan waits for. The rating never sees the profile's limits as a reason. Not tried with a paid answer.
  The exact ratio decides (`classes.ratio_reaches`), 1.96:1 is not 2:1. With the same stop and target a later entry only has a smaller ratio; "enough after a breakout" exists only with a new
  target, the level above the broken resistance, and the line says so.
- **Losses above the plan** (25/12/2026, `docs/dev/backtesting.md`): mostly the wait for the daily close, in the worst cases also gaps. stop-plan stays a daily close; an emergency order at the
  exchange below it was tested and not taken over (25/12/2026). Open research: `backtesting.md`, "Open research".
- **Hold needs its own reason** (10/12/2026, after an external review of a Bitcoin answer): the Guide justified
  "Hold" only with the missing entry pattern, which says nothing about keeping a position. Holding and adding are
  now judged apart; a long-term reason is checked by the AI itself, because the user's strategy does not name one
  for every asset. A rise back to a broken support is named as a test from below (weakness), so it is never read as
  the bullish retest of the strategy. The plan format stays: CaSa watches one stop per asset, so a stop for a later
  add is explained in the text, not saved.

**Guide: 20 web searches** (10/12/2026). 12 searches were too few: a quarter of the Guides in the logs used all
12, and the research for the model comparison hit the limit in all 16 cases. With dynamic filtering
(`web_search_20260209`) Claude runs several searches at once from code; a batch that goes over `max_uses` fails as
a whole (Anthropic docs), so even searches that worked are lost and the answer says "not checked". The research
texts showed that the model did not plan for the limit, so the prompt now names the budget: combine topics, the
most important first, never more at once than are left. A search costs about 1 cent, so 8 more cost at most
8 cents per Guide; the stop rule (main reason, strongest counter-evidence and next event supported) still ends
the research early.

**Backtests: total trials, random test, 30 weeks per half** (10/12/2026, after reading Aronson, Evidence-Based
Technical Analysis, ch. 6 and 9). His case study tested 6,402 simple rules on the S&P 500: the best one looked
highly significant in a normal test, but the best of 6,402 useless rules does about as well, so nothing passed.
Four changes follow: (1) a trial ledger of every test run so far; a new test counts all of them for the DSR,
because the same ten years of prices are reused and ideas from books were already selected; the hurdle grows
only with the logarithm of N, so many cases can still pass. (2) The best variant is shown next to the mean of
all variants; its true value is probably in between. (3) A random test of the best variant (Monte Carlo
permutation over the matched control or baseline days) in addition to the DSR, which assumes a distribution;
p <= 0.05 for a release. (4) 30 independent weeks in each half instead of 15: the number of observations is the
strongest factor against luck. Frozen tests keep their trial numbers; the random test is information there.

**Release hurdle: the spread under "no edge"** (20/12/2026, finding H1 of an external review, the user's go).
The deflated Sharpe ratio needs the spread of the Sharpe ratios that luck gives. CaSa took it from the kinds of the
running test, but the number of trials from the whole ledger: a strong kind then raised its own hurdle to about
its own Sharpe ratio, and a test with one kind had a spread of 0 and no correction at all. Now the spread under
"no edge", 1 / number of weekly values (the null case of Bailey & López de Prado); with about 180 trials that is
a t-value of about 4.4 - strict, but reachable. Checked with synthetic prices (`backtests/power_check.py`, a test
in `tests/`) before it counts. The other way of the review (the spread over all trials of the ledger) needs a
Sharpe value per trial that the old tests did not keep. No earlier decision changes: every test whose rule 10
found an edge also failed the PBO or had no data report (method comparisons).

**Demo alarm: a fixed asset, a marked message, buttons that only explain** (20/12/2026, the user's wish; they
asked whether a random asset of assets.ini would do). Not a random asset of the user: a recording is public and
an alarm shows what is watched or held (position, target weight). So one well-known stock that is never read
from assets.ini and counts as watched. The trigger is forced (today there is mostly no real one) and the first
line says so - an unmarked sample would look like a buying opportunity and contradict docs/backtest.md. The
Guide buttons do not send the real request: its file contains the user's own rules (strategy.txt) and plan, and
the API costs money. The delay is waited in the main program after the chart is ready, so the message comes at
the chosen moment (at most 120 s, the loop is blocked no longer than by an analysis). Not built: replaying a
past day on which the signal really fired - more honest still, but the news, fundamentals and market figures of
the message are today's, so the message would mix two dates.

**Backtests: say what a test could have seen** (20/12/2026, project review, the user's "Doku und backtest
verbessern nach Bericht"). Built: `t overlap` and `needed for DSR 0.95` as information, "Limits of the method" in
backtesting.md, the current result table in docs/alerts.md. Not changed: the hurdle (t about 4.4 with the whole
ledger), although it is stricter than Bailey & López de Prado ask for correlated trials - lowering it after
seeing the results would be choosing the rule by the outcome, and nothing measured is near t 3 either. Not
built: a rule for warnings (risk instead of return) and thresholds in the asset's own volatility; both change
what an alarm is and need the user's decision. One claim of the review was not confirmed in the tables: after
Negative-5 the column `mean worst %` is 4 points larger than the baseline in `neutral`, but for a fall signal
that column is the highest point, not the lowest - it shows a wider range of prices, not deeper lows.

**A failing scheduled job must not end CaSa** (20/12/2026, first improvement of the project review of that
day, the user's go). `schedule.run_pending()` was unguarded: one exception (e.g. a plan deleted in the bot while
the hourly plan check ran) ended the program without a message, on Windows for good. Now `main.guarded`: log,
one Telegram message a day per job, go on. Once a day, because an hourly job with a lasting cause would send 24
messages. Not done: running a missed job again, and restarting a dead bot process from the main loop (bigger
change; the Pi's service restarts CaSa). The bot retries its first connection without limit, since a Pi after a
power cut is up before the router.

**Features in test in config.ini [beta]** (20/12/2026, the user's wish: one place to switch on the test features,
pattern training and phases). `[patterns] helptrainingpattern` became `[beta] patterntraining` (moved at the start,
value kept, config.ini.bak); the phase band of round 4 (T6 S20, design of prototype 5 that the user approved: above
the chart, light fills, line at the bottom, "? Unknown" for a newest phase under 25 days) is built in behind
`phases = no`. It runs on the 250 days of the chart's long history; the tests worked through up to 350 days, so the
oldest shown days can differ slightly - acceptable for a display in test.

**Comparing two methods: a difference with a range** (20/12/2026, finding M4 of the external review, the user's
go). Comparisons of two ways to compute the same signals used a flip of a rule-10 decision as their criterion, and
such a flip can be chance. Now they are judged by the difference of the mean excess with a 95 % range from a
bootstrap over calendar weeks (`common.compare_methods`, rule in backtesting.md "Comparing two methods"); a range
with 0 inside means no measurable difference.

**Dividends in the market comparison** (20/12/2026, finding M1 of the external review, the user's go). Stock
prices are loaded without dividends (`auto_adjust=False`), but DAX, MDAX, SDAX, TecDAX and OBX are performance indices
at Yahoo and the funds (sector ETFs, MSCI World) come with their dividends: a German stock looked weaker than the
market on every ex-date, by its dividend. Now the side of the stock counts its dividends when the market does
(`func.with_dividends`; in `market_context` as a reinvested series, `func.total_return`; in both journals the
dividends between start and end). Against price indices (S&P 500, CAC 40, FTSE 100 ...) nothing changes; the
journals' `return_*` stays the price change. Results already filled in are kept.

**Sent alarms over a restart** (20/12/2026, finding M8 of the external review, the user's go). Since the Pi
updates itself by a button, CaSa restarts more often, and a restart sent the alarms of the day again and recorded
them twice in the alarm journal. Now `sent_alarms.json` keeps the value (the day) of each alarm last sent per asset
and period and today's reminders; it is written after each analysis run and read at the start. JSON and not the
pickle of the daily results: small, readable, and a damaged file only means an alarm can come once more. The journal
also skips the same alarm of the same asset, period and day, so the statistics count it once even without the file.

**Baseline outside the signal windows; market figure for information** (20/12/2026, finding H2 of the
external review, the user's go). The baseline of an asset contained the days right after its signals, so a real
edge raised its own baseline: on synthetic prices a drift of 6 points was measured as about 4.5. Now those days are
left out (`common.outside_windows`; with fewer than 250 days left all days count, a mean of a few days is noise),
and the drift is measured as about 6.8. The review's second proposal, the market-adjusted result of the event study,
is printed next to it but does not decide: it is a different question (better than the market, not better than
the asset's normal day), and changing what decides needs its own registration.

**Guide journal** (10/12/2026). The model comparison judges how the Guide writes, not whether its calls are
right. Like the alarm journal, every Guide verdict is now stored with the last close and compared with the
market 4 and 13 weeks later (a 3-month plan is the Guide's shortest horizon). The verdict is the first word of
the first headline; a second answer for the same asset and close replaces the first, so repeated questions on
one day count once. The report shows the change per verdict, not a hit rate: a useful Guide has Buy and Add
above Wait and Reduce below Hold. The model is stored too, so Sonnet and Opus can be told apart later. Few
answers per month: conclusions only after about 30 weeks with a result per verdict, as for the alarms.

**Guide model after the comparison** (10/12/2026). Opus won 13.5 of 16 blind cases and meets the rule fixed
before the run, mainly through more precise use of the retest strategy and plainer words; each model made one
clear fact error in part B. A Guide answer costs about 1.4 USD with Opus and 0.3 USD with Sonnet. The rule says
the switch is justified; whether it is worth the price is the user's choice, so the default stays as it is
until the user decides.

**Prompt as one file with the Guide's text** (10/12/2026). The user wants Opus without API costs and without
pasting several messages. `/ai_prompt` now sends one text file to share with the Claude app; its text is built by
the same function as the API request (`main.guide_request`), so data, rules and layout are identical. Before, the
prompt had the shorter answer format D of the template. What the app adds itself (its own system text, memory,
thinking setting) is outside CaSa, so answers can differ a little. Rejected: Telegram's copy button (at most 256
characters); Claude Code on the Pi with the user's subscription (`claude -p`: no copying, "Save as plan" possible,
but a bigger change, needs 4 GB RAM, a login on the Pi, and the subscription rule for it is only "for now").

**Share above the target weight** (10/12/2026). Two answers to the same request (ChatGPT and Claude, a holding far
above its target) showed a gap: the task only said what to do below the target. One answer gave no number of shares,
the other one named a number without a reason. CaSa now works out the excess in euro and in shares (the same formula
as for the missing amount, the money leaves the stocks and ETFs), and the task asks whether, when and in which steps
to sell, with a reason for every partial number; a share above the target alone is no reason to sell at any price.
Less than one share is not shown. The share rests on `transactions.csv` only: positions missing there make it too
high, so the AI says so once.

**Plan of the app answer as a command** (10/12/2026). The answer of the Claude or ChatGPT app has no button "Save as
plan", so the file asks for the plan as a code block that starts with `/plan_alert <symbol>`: copy it, send it to
the bot, done. `/plan_alert` reads the whole block (also the 5-year view, which the short form with prices only
cannot carry) with the same `classes.parse_plan_block` as the API answer. Lost line breaks and text pasted as code
are accepted, because phones do both. The API request stays as it was (block ```` ```planalert ````, button). Only the
head of the block differs between file and API; data, rules and layout stay one text (`main.guide_request`).

**One action per price level, "Partial sale"** (10/12/2026). In a real answer the same level was "sell down to the
target" at the top and "check again" further down, and a sell-zone below the average cost was presented without
saying that it is a loss. The task now asks for exactly one action per price level in the whole answer and for one
sentence when a sale is below the average cost (a fact, no reason for or against selling: decisions never rest on
the past gain or loss). CaSa's own message follows: at the sell-zone with a price below the average cost of the
remaining shares (`classes.open_lots`) it says "Partial sale" and names the loss instead of "Take partial profits".

**Alarms choose, the AI checks, the user decides** (10/12/2026). No signal had a proven edge in the backtest of
12/2026, so the idea came up to turn the buy alarms into infos. The user keeps them as alarms: "potential buy" is a
reason to look at the asset, then 🤖 Prompt or Guide (API) judges it with news, levels and the strategy. The last line
of every alarm says exactly this, short: no buy decision, where to get more information, the decision is the user's.
Whether the AI chooses better than the alarm alone is not proven; the Guide journal measures it (API answers only).

**Business or only a smaller risk?** (11/12/2026). A price can rise because a risk got smaller (rates, tariffs, a
lawsuit, a conflict) while the business has not improved yet; such a rise lasts only while the risk stays small.
The alarm cannot tell this (it sees price, volume and score; the line "Market" only shows whether index and
sector moved too), and a new signal for it would first need a backtest. So the Guide task (API and file) asks
for it inside the existing sentence on business and news, and "What speaks against it" names what would bring
the risk back. Task text only, no template change; not tested whether it improves decisions.

**Power in /status: measured, not a fixed figure** (12/12/2026). The Raspberry Pi 5 has a power chip that reports
voltage and current of the supply rails on the board; CaSa reads it every 5 minutes and sums it up to watt-hours.
A fixed figure (e.g. "3 W" times the running time) would only repeat an assumption and not show when the Pi works
harder. The value stays an estimate ("about"): USB devices, the fan and the losses of the power supply are not
included, and no correction factor is invented. Older Pis and Windows have no such chip: no line there.

**Log levels and /status** (12/12/2026). Counting all ERROR lines of the log mixed one lost message with a
stopped bot. The log now uses Python's level names, so each line says how serious it is: CRITICAL (CaSa or a
part of it does not work until you act: program or bot stopped, a second CaSa with the same bot, a failed update,
an unreadable planalert.ini, a rejected Claude key or model), ERROR (one task failed, the rest runs), WARNING (a
problem CaSa gets over by itself), INFO; DEBUG is not used (the details of an error are already below its line).
The level is set where the error happens, not guessed from the text afterwards. /status counts the three levels
for the last 3 weeks and warns only for CRITICAL. Lines written before this change keep their old level (ERROR,
WARN) until they leave the 3 weeks.

**Exchange rate at the end of the day** (12/12/2026, after an AI review of a Guide answer). Yahoo's daily FX bar of
day D holds the rate at midnight London at its start, not the close of D (checked with Yahoo's hourly bars, 5 pairs
over 6 months, and TradingView). A stock close of day D is converted with the rate at the end of D: the next daily
bar, for the last 5 days the last hourly rate of the day. The rate at midnight is up to 3 hours after the US close
and 7.5 hours after the European close; exact hourly rates for all days would need hourly data for the whole history
(Yahoo keeps it for about 2 years), so the next bar is used for older days. Backtests before this date used the old
conversion: for non-euro stocks a daily noise of about 0.2 % that favours no signal; they were not run again.

**No Guide plan without prices** (12/12/2026, user's decision). The Guide suggested a block with only a 5-year view
("No 3-month setup yet, only watch") for a stock. Such a plan sends no price alert; its only messages are the review
every 3 months and a break of a yearly-accounts condition, which changes about once a year. The user found a plan
that sends no alert illogical: the Guide now writes "No plan:" and keeps the 5-year view in its answer. Entering a
5-year view alone by hand still works.

**RSI with Wilder's smoothing** (12/12/2026, AI review of a Porsche message, user's decision after a backtest).
CaSa's RSI used simple 14-day means (Cutler); TradingView, broker apps and Wilder (1978), for whom the limits 30/70
were made, use running averages. Porsche on 11/12: 64 in CaSa, 50 on TradingView; over three days 67, 58, 64
against 55, 49, 50, because a big day jumped out of the 14-day window. Now `func.calculate_rsi` = Wilder (the first
average the simple mean of 14 changes, then weight 1/14, as `ta.rma`; checked: P911.DE 50.0, MSFT in USD 31.8 as
TradingView). The score uses the RSI rank, so the switch was tested first (backtesting.md "RSI method", rule written
down before): Score>8 and Oversold not clearly worse in any universe, neither has an edge with either method. The
reason is the same number as elsewhere and fewer jumps, not a better forecast. Split by today's Lynch type (user's
question): no type with enough cases clearly worse; different quantile limits per type were not built (the quantiles
already compare each stock with its own last 100 days, the types change over the years, and many variants on few
stocks would find chance).

**Comparison with commercial apps** (13/12/2026, the user asked for a detailed comparison). Read: the plan pages
of TradingView, Simply Wall St, Parqet, getquin and CoinStats, Seeking Alpha's Quant FAQ, Simply Wall St's public
analysis model (5 areas x 6 pass/fail checks), TrendSpider's pricing and LLM page, TipRanks' plan table; Morningstar
and Aktienfinder only from reviews (their pages gave no text). CaSa's own ground: one Telegram chat for alarms with
chart, text and buttons (TradingView delivers by app, e-mail or a paid webhook, TipRanks by e-mail only), stocks at
their home exchange and crypto together with your own buys, signals that were backtested and say so, journals that
grade CaSa's own alarms and Guide verdicts against the market, your plan and target weights in every AI answer,
data at home, no subscription. Their ground: better and wider data (analyst estimates, real time), broker sync,
dividends, a breakdown of the portfolio by sector, region and currency, screeners over thousands of stocks,
interactive charts and alerts on any indicator. Not taken: a fair value from a discounted cash flow model
(Seeking Alpha's FAQ itself calls it too sensitive to the assumed growth), one overall score (no backtest of it),
user-run backtests and screeners (scope, Yahoo limits, signals without an edge), broker sync (bank interfaces,
privacy). Seeking Alpha ranks within the sector because sectors trade at different valuations; CaSa ranks against
all 99 companies of `quality_list.txt` (9 per sector), so a sector rank would rest on 8 companies: not changed
then; changed the same day at the user's wish, see "Quality figures within the sector".
Proposed, then built at the user's wish ("Beides einbauen"): (1) dividends from Yahoo's daily history (the
column `Dividends` is in the unit of the price, pence in London, checked with ULVR.L and SHEL.L, so the price's
euro factor converts it; a dividend above 25 % of the price is taken for a unit mistake and left out). A buy
gets the dividends with an ex-date after its buy day (FIFO lots of `df_buy_history`), estimate before tax, as the
gains are before tax too. They count in the total P&L and so in the Loss limit alarm (total return, as in
portfolio apps), in the day's P&L on the ex-date (the price falls by about the dividend: without it the day
would show a loss that is none), and in the weekly result as realised in the week of the ex-date (Yahoo has no
pay date). Only the two loaded years: an older holding misses its older dividends. (2) The split of the stocks
and ETFs by sector and currency below the daily P&L, from `yahoo_info` (kept a day, already asked by `is_etf`);
ETFs as one group and not in the currencies, since their trading currency says nothing about their holdings. Removed on 25/12/2026 (the user: only "Data as of"
below the table), with the line of the dividends; they still count in the total P&L.

**What other open-source projects taught** (13/12/2026, the user asked to read the source of comparable projects).
Read: freqtrade's Telegram module (GPL-3, so the idea only, no code copied), ai-hedge-fund (virattt), TradingAgents
(TauricResearch), Ghostfolio's portfolio rules, Telegram-Crypto-Alerts, intelligent-trading-bot, TA-Lib. Built:
(1) retries when sending to Telegram as in freqtrade: "too many requests" waits as long as Telegram asks (up to
three times), a network error or timeout gets one more try after 5 seconds, a rejected message none (the Pi lost a
message on 12/12 on `httpx.ReadError`); a retry after a timeout can double a message, which is better than losing
an alarm. (2) An info without a sound (freqtrade's "silent" messages): an info is by definition a signal without a
proven edge, so it should not interrupt; alarms ring as before. Not built: Ghostfolio's concentration warnings
(one currency, region or account above a limit) - `strategy.txt` already holds the user's target weights, a second
limit would be a second place for the same setting; score bands that only report a change (intelligent-trading-bot)
- CaSa's alarms already fire on the first value past a threshold; Telegram-Crypto-Alerts' price and indicator
alerts - CaSa has plan alerts and its signals; ai-hedge-fund's grading of each view against the market at its
horizon - the alarm and Guide journals already do this after costs; an earnings-surprise signal (PEAD) and a
pre-mortem section for the Guide - the first needs a backtest with the rules written down first, the second
overlaps with "# What speaks against it" and "breaks if". TradingAgents' technical spec states the same limit
that was fixed on 13/12: a year of bars gives the 200-day average for only its last ~50 sessions.

**300 days loaded, the analysis on 250** (13/12/2026, the user asked why Itochu's vsSMA200 bar was green with one
square). With 250 loaded days the 200-day average existed only for the last 51, so figure 1 compared today's
distance with 50 days, not 100 (Itochu: >14% instead of >42%). Crypto and stocks now load 300 days (the user's
wish: the same for both; CoinGecko 310, Yahoo 2 years cut to 300); `func.indicators_long` calculates the
indicators on all of them and keeps the last 250 for everything else, so support/resistance, chart patterns,
the score rank and the AI figures ("250-day high/low") see the same days as before. Colour and length of
figure 1 stay as they are: the colour is the trend (above a rising average = green), the length is the distance
against the last 100 days, which is no good or bad by itself (the pull-back to the rising average had no edge).

**Alarm message for beginners** (12/12/2026, an outside review of an Alphabet message that the user pasted; the
user chose all four changes). (1) A plain first sentence "In short: …" from figures already in the message (trend
of figure 1, the price over five days, five days against the index; no index comparison when the index is a day
behind). (2) "Price score 1/10 – rates today's chart against the last 100 days, not the company": "Score 1/10" read
like a bad company next to the sentences about high profits. (3) One line below the figure list explains the bars (taken out again the same evening at the user's
wish: "can be deleted").
(4) No price target for chart patterns, in the text and in the chart: the patterns had no edge (the stricter ones
did slightly worse than an average day), so the line names the price that ends the pattern and says that patterns
gave no reliable advantage in CaSa's backtests. Not taken from the review: "the price keeps falling – recovery not
confirmed" (a forecast; CaSa describes what happened), a sentence on the user's entry strategy in every alarm (that
is the Guide's job and would need an AI call per alarm), the double top as a warning sign (no edge). The first
sentence is not in the AI prompt: the Guide gets the figures themselves.

**Stricter chart patterns** (12/12/2026, user's wish after looking at the blind charts: "not all patterns are
clearly visible"). `func.chart_pattern` now works on closing prices, counts a turning point only after a move back
of 2 average daily ranges, needs peaks (troughs) within 3 % and about a month apart (StockCharts ChartSchool), a
height of 3 average daily ranges, a head more than 3 % beyond the shoulders, a prior trend from the other side of
the neckline and a gently sloping neckline; a breakout counts only within 20 values after the pattern, a close
beyond its peak (bottom) ends it, and "forming" is shown only near the neckline. In a blind check the new patterns
were 12 of 16 clear and none wrong (old rules in the same check: none clear, 13 wrong); CaSa shows a forming pattern
about once per stock and year instead of eight times. The returns did not get better: the clear breakouts did
slightly worse than an average day (about −1.5 points after 60 days, not proven). So the patterns are kept as
description, not as a signal, and the message should not promise a target. Also with the user's exit (sell at the
turn, Cross-EMA Sell, or at a close below the pattern's low; user's remark "60 days is not good") the up breakouts
were not better than random days with the same stop distance and exit (+1.4 % vs. +1.6 % per trade, 507 trades).

**Chart patterns: peaks level compared with the pattern's height** (14/12/2026, the user's remark on a Bitcoin
hourly triple top whose middle high was clearly above the other two). The 3 % of ChartSchool go with a fall of at
least 10 % between the peaks; CaSa replaced the 10 % with 3 average daily ranges, so on hourly charts a 3 % gap could
be as big as the pattern (Bitcoin: the middle high 41 % and 67 % of the pattern's height above the others). Peaks
(troughs, shoulders) must now also be within 0.3 times the height (3 % / 10 %; shoulders 0.45, the troughs of a
triple 0.6, the factors the percent limits already use), and the neckline of a triple starts at its lowest trough
(ChartSchool: support from the lowest low). Checked on the saved patterns of 12/12 (docs/dev/backtesting.md): all
12 clear charts of the blind check stay, 2 of 4 borderline ones drop out, 13 % of the daily patterns drop out (no
triple ever appeared there); on 20 days of Bitcoin hourly all 32 triple hours drop out, the head and shoulders stay.

**Chart patterns: review of all rules for size errors** (14/12/2026, the user's wish after the Bitcoin triple top).
A blind check of 24 patterns not seen before (hourly crypto, hourly stocks, daily crypto) gave 6 clear, 8 borderline
and 10 wrong - much worse than the daily stocks of 12/12 (12 / 4 / 0). Built: the two troughs of a triple must be at
the same level as its peaks (a deeper second dip made point 3 a bounce after a double top; removes 1 wrong and 3
borderline charts, no clear one). Not built, by the rule written down before (at most 1 clear chart may drop out):
the main cause of the wrong charts, a pattern that is only a bounce inside a bigger trend. ChartSchool says the first
peak marks the highest point of the current trend; checking that over 60 values dropped 5 of 12 clear daily charts,
over the pattern's own width 2 of 18 clear ones (while removing 7 of 10 wrong). Crypto's average range from closing
prices is about half the one from high/low (Yahoo, 10 coins: factor 1.9), so crypto patterns may be smaller and
noisier than stock patterns (crypto 10 wrong of 16, hourly stocks 0 of 8); described, not changed. Details in
docs/dev/backtesting.md.

**Chart patterns only in daily stock charts** (14/12/2026, the user's choice after an analysis of the double and
triple detection). `func.pattern_charts`: crypto and hourly charts are not searched any more (stocks, ETFs and
commodities, daily: yes). Reasons: (1) the blind checks - crypto 10 of 16 wrong, hourly stocks 7 of 8 borderline,
daily stocks 0 of 16 wrong; (2) the scale - possible double/triple patterns per asset and year: hourly crypto 26,
hourly stocks 10, daily 0.5-0.8; Edwards & Magee (9th ed., ch. 9) call true double tops "exceedingly rare", with the
tops about a month or more apart (most 2-3 months) and a reaction of 15-20 %, while an hourly pattern may be a few
days wide with a 4 % dip; (3) crypto's average range from closing prices is about half the one from high/low.
No new limit was needed. Not built: the prior-trend rule (it removed 2 of 12 clear daily stock charts, and there
were no wrong ones there). Other ideas of the analysis (prominence of the pattern points at the pattern's scale,
choosing the best instead of the youngest pattern, alerts only for confirmed patterns - half of the possible daily
stock patterns were confirmed later) wait for a fresh, pre-registered blind check. Crypto and hourly analyses say
nothing about patterns; the Guide's request says they were not searched.

**A pattern model trained on synthetic charts: not built in** (14/12/2026, the user's package "CaSa_Charts_5000"
from another AI, with the wish to compare it with CaSa and not to build it in yet). The package holds a generator,
5,000 drawn charts and a script that trains an ExtraTrees model on the line read back from the picture (no saved
model). Its 98.8 % hold only for the generator's own shapes: a model on the 100 values directly scores the same, so
the picture adds nothing. On the 88 real charts judged by eye it recognised none of 21 clear double/triple patterns
on the last 100 values and 7-8 when the window fitted the pattern, while scanning several window lengths reported
a double/triple in 18 of 34 head and shoulders charts. On random real windows (every 20th value) the model reported a double/triple in 9-15 % on the last 100 values and in 47-57 % when scanning six window lengths (daily stocks 10.6 % and 49.7 %), CaSa's rules in 1-6 % (daily stocks 3.9 %). Reasons: every picture is scaled to full height (no
size, the main problem of the hourly patterns), the pattern always fills the picture, the labels come from the
generator's own limits, and "other" is 20 % of the pictures while most real windows hold no pattern. A model would
need real charts labelled by eye, the pattern's size as an input and a test on real charts not used in training.
Details in docs/dev/backtesting.md.

**Chart patterns: CaSa's own recognition stays** (12/12/2026, user's question "which is better?"). Compared
with stock-pattern (github.com/BennyThadikaran/stock-pattern, a well-known open-source scanner) on 126 stocks and
ETFs over nine years, each as it runs live (docs/dev/backtesting.md). Neither tool's patterns had an edge after 20
or 60 days. CaSa's forming patterns were about neutral, stock-pattern's slightly worse than an average day; at the
breakout no clear difference. The two find mostly different patterns, and a blind check by eye found clear,
borderline and wrong patterns in about the same share for both (about one in five wrong). Switching would bring a
GPL-3 dependency and no better signal, so nothing changed. The check showed where CaSa's recognition is weak
(points on one-day wicks, small swings, a breakout long after the pattern); fixing that would make the messages
more convincing to read but, after this test, not more profitable, and each variant would count as a new trial.

**Two free papers read: nothing to change** (12/12/2026, user's question for books on indicators).
- Park & Irwin, "The Profitability of Technical Analysis: A Review" (AgMAS 2004-04, 92 modern studies): simple
  rules earned money in US stocks until the late 1980s, not after; in currencies and emerging markets longer. Most
  positive studies are open to data snooping, rules chosen after the fact, and costs or risk set too low. Their
  RSI definition is Wilder's (first average the simple mean, then weight 1/n), as CaSa uses now. What they ask of a
  test, CaSa's backtests already do: rules written down first, every variant counted, entry at the next open, costs
  0.2 %, two halves.
- Lo, Mamaysky & Wang, "Foundations of Technical Analysis" (Journal of Finance 2000; the journal version with the
  discussion read in full on 12/12/2026 from a course copy, NBER refuses automated reading): ten patterns (head and
  shoulders, double tops/bottoms, rectangles, triangles, broadenings) found automatically in smoothed prices, five
  turning points within 38 days, in 350 random NYSE/AMEX and 350 Nasdaq stocks 1962-1996. Their test: is the return
  of one day, three days after the pattern, distributed differently from all days (standardised returns, deciles
  and Kolmogorov-Smirnov)? NYSE/AMEX: 7 of 10 patterns differ in one test, 5 in the other, double bottoms in
  neither; Nasdaq: all 10. The difference is mostly a narrower spread; the means move by a few hundredths of a
  day's standard deviation. Simulated random prices give as many triangles and broadenings, but far fewer head and
  shoulders, rectangles and double tops/bottoms. The authors say themselves that this does not show a trading
  profit; volume added little. This fits CaSa's tests (20 and 60 days, and the user's exit at the turn: no edge),
  so patterns stay a description; nothing to change. (An earlier note here named a UK study of 2003 as cited in
  the paper; a paper of 2000 cannot cite it, so it was removed.)

**Coloured bars and exact sentences** (12/12/2026, user's wish and AI reviews of a Microsoft and a Porsche
message). Telegram cannot colour text, so the bars are emoji squares: green = good for the asset, yellow = neutral,
red = bad; for the score figures their effect on the score (a low RSI is green), for the others the same limits as
their sentences. Five squares instead of six characters: an emoji is about two characters wide, a line stays at
about 36 characters. The sentences without symbols stay (see "Messages as sentences"). In the same change the
sentences say what the figures measure: ROC5 and VROC5 are trend lines (regression over five values; MSFT: line
-5.3 %, price -2.0 %), SMA7 is a level within 100 days, "trend is up" needs a rising average, the RSI sentence names
the usual limit and the rank, "in line" (1 point) is checked before opposite moves, and the valuation names
EV/EBITDA with the median of its own past year-ends.

**Quality figures against a fixed list** (12/12/2026, user's question about the Growth bar of Alphabet: "is this
based on my stocks? Doesn't that distort the result?"). Up to now Profit, Safety, Price and Growth ranked a stock
against the stocks of assets.ini: a small, one-sided group (mostly industry and technology), and a rank changed when
the user added or removed another stock. Now against `quality_list.txt`, a fixed list that comes with CaSa: per
Yahoo sector (11) the 5 largest companies listed in the USA and the 4 largest listed in Europe by market value in
euro on 12/12/2026, chosen by `backtests/quality_list.py` from about 280 candidates (a hand-made list of large
companies per sector, so "largest" means largest of these). The stock itself is left out of its ranking. The
figures are loaded at night (`[schedule] quality_list`, default 03:00), each about once a week, 2 seconds between
two stocks and a stop after 5 failures in a row (Yahoo slows down many fast requests); about 5 requests per stock,
about 10 minutes once a week. A file, not a setting: the user wanted the assets in a separate file; it changes only
with an update (run the script again, e.g. once a year). Limits: large companies are usually more profitable and
safer than small ones, so a small company often ranks low; the sectors count equally, not as in an index; until
the first night after the update the bars show no position (fewer than 10 figures). Test run on the PC (12/12): 97
companies in 5 minutes, no failure. Against the list the user's stocks moved by 9 points on average (3 of 103 bars
by more than 20): they look more profitable, dearer and faster growing than against each other, which was the
distortion the user suspected. Not weighted like a World ETF (user's question): the 99 largest candidates by value
would be 69 US and 30 European companies with 2 utilities and 1 real-estate company; a rank counts each company
once, so equal sectors describe "typical large companies" better. Whether a stock beats the ETF is a question of
returns, which the trading result already compares. Fixed comparison values shipped with CaSa (no Yahoo requests)
were offered as the alternative; the user kept the night job, so EV/EBITDA stays current.

**Financial companies by Yahoo's industry and their accounts** (13/12/2026, ChatGPT review package 4). The
studies behind Profit and Safety (Novy-Marx 2013, Altman) leave financial companies out because their balance
sheet is mostly money of customers; Yahoo's sector "Financial Services" also holds card networks and data
companies with the accounts of an ordinary company. Checked with Yahoo on 13/12: Visa, Mastercard, PayPal,
S&P Global, Moody's, MSCI, Nasdaq and Cboe have gross profit and working capital and revenue of 25-62 % of total
assets; American Express, Capital One, the banks, insurers, Goldman Sachs and Blackstone have no such rows;
exchanges with a clearing house (CME, ICE, Deutsche Börse, LSEG) have the rows but revenue of 1-9 % of total
assets, which gave Profit 1-5 % and Altman Z'' 0.1-1.1 ("risk"), so they keep only Price (their EV/EBITDA was
normal, 17-23x) and Growth. The industry alone was not enough ("Credit Services" holds Visa and American Express,
"Financial Data & Stock Exchanges" S&P Global and CME). EV/EBITDA is left out for banks, insurers and asset
managers (debt is their raw material; it would have compared Visa with Allianz). Visa's sector in the list has
almost only banks, so a figure with fewer than 10 companies of the sector is ranked against all companies of the
list (the words say "large companies") instead of "not compared". EV/EBITDA moves to today's price with the
saved EBITDA (F08); profit and safety use the balance sheet of the same year-end, growth two following years (F09,
not seen in the list; a safeguard).

**Telegram pause instead of a second bot for tests** (13/12/2026, the user's wish). Two CaSa with the same bot
take each other's commands away (Telegram Conflict), so the Pi stops reading commands (`updater.stop()`) and holds its
messages for the chosen minutes, then starts again by itself: it cannot be woken by Telegram, because the PC reads
the commands meanwhile. Held messages are sent afterwards (nothing lost; the late note says why). Commands sent while
nothing read them are dropped at the end (`drop_pending_updates`): a late tap on a button of the PC's messages would
otherwise run on the Pi (e.g. a paid Guide). At most 720 minutes, so held messages stay below the 24 hours after
which kept messages are dropped. Not saved in a file: a restart ends the pause (simple; the PC test is short).
Status, Update, Restart and Pause are one menu item `/settings`, as `/alert`.

**Positions with the quantity of now, buys of today at cost, splits from Yahoo** (13/12/2026, ChatGPT review
package 3). The daily P&L recomputes each position from `transactions.csv` and the stored daily closes instead of
taking the quantity of the last analysis (a partial sale showed the old quantity until the next analysis). Units
bought after the previous price row start the day at their cost; with hourly prices that is only the first hour
after midnight (a buy has a date, no time). Same-day sales are not changed: their move until the sale is part of
the realized result, not of the day P&L, as before. Splits: Yahoo's prices and dividends are per today's share, so
CaSa multiplies the quantity of earlier trades by the split ratios instead of asking the user to enter a split
(no new row type, no file conversion); `read_transactions` stays raw because the bot writes its rows back. Checked
on the user's file: no split after any of their trades, so their values do not change.

**Telegram keeps a message while it cannot be reached; network problems are their own level** (13/12/2026,
ChatGPT review package 2 and the user's wish). On 12/12 the Pi lost a message on one network error. Now a network
error gets three more tries with growing pauses (5, 15, 45 s, as freqtrade retries); after that the message is kept
in memory and tried every 2 minutes for 24 hours, newer messages behind it (the order stays). Not on disk: a file
queue would survive a restart, but restarts during an outage are rare and a file adds a format to convert; said in
the docs. A retry can double a message whose answer was lost - accepted, a lost alarm is worse. A partly sent message
(chart sent, its long text not) is sent whole again. The level `NETWORK` (the user: network problems on their own,
not mixed with the errors) is told from the error type and its cause (`func.is_network_error`), for yfinance (which hides the error
as empty prices) by opening a connection to Yahoo. HTTP 429 stays a `WARNING`: a limit, not a lost connection.

**The Guide's answer language as one line at the end** (13/12/2026, the user's wish: one prompt, not three).
The bot asks English, German or French before every Guide; the request stays English and gets one line at its end.
The decision word stays English (`cl.guide_verdict` reads it for the journal) and the code blocks keep their key
words and number format (the bot reads them). No setting: asked each time, and the tap removes the buttons, which
also stops a paid Guide from starting twice.

**Plan stop and turn up only with finished closes** (13/12/2026, ChatGPT review, package 1). After midnight the hourly check took the last analysis price of the day before as its close; for US stocks that was the 17:45 price (the 22:30 run analysed no stocks since 0.1.14: hour < 22). Both are fixed: stocks are analysed until midnight, and a stock's daily prices count for the stop and the turn only when they were loaded today; otherwise they are loaded again, once a day per plan. Not built: the close time of each exchange (more data and more cases for the same result; a day before today plus loaded today is always finished). Crypto keeps the analysis prices of any day: it runs every day and its last price of a day is that day's close, as in the charts. Checked marks are the last finished day, not the day of the check: a close that comes later (Yahoo a day late) is checked that day.

**Quality figures within the sector** (13/12/2026, user's wish after the comparison with commercial apps). Seeking
Alpha grades against the sector because sectors have different normal margins, growth and valuations; with 9
companies per sector a rank would have rested on 8. Now `quality_list.txt` has 30 per sector (330): the 17
largest listed in the USA and the 13 largest European companies by market value in euro, chosen by
`backtests/quality_list.py` from all stocks of the sector on the main US and European exchanges (Yahoo's
screener, at least 43 per sector above 10 bn on US exchanges alone), one listing per company. Asian, Canadian
or Australian companies with a US listing (TSMC, Toyota) count as USA: the list gets more global without Asian
exchanges. A European company counts as European with its home listing; with a seat in Europe but traded mainly
in New York it counts as USA (Accenture, Medtronic, Linde: the first run took them in through Vienna and
Frankfurt listings). All four bars rank within the sector (Seeking
Alpha does so for all its grades; profit per asset and growth differ by sector as much as the valuation); the
Altman zones stay absolute. Without a sector (rare) the whole list. A sector with fewer than 10 companies with
a figure gives no rank, and the sentence then says "not compared" (before: "average", ChatGPT review of the
same day). Not finer than the sector (Yahoo's industry, e.g. conglomerates for Itochu): too few large companies.
Same day: the comparison with the own past year-ends compared Yahoo's 12-month EBITDA (info, Yahoo's own
definition) with the EBITDA rows of the yearly accounts - more than 20 % apart for 33 of 92 companies of the
old list (Itochu 0.6x, Netflix 0.5x, Nvidia 1.7x); Netflix read "more expensive than its past" (16.5x vs. a
median of 11.3x) though it was cheaper on the same basis (8.6x), Siemens "more expensive" though about the
same. Now `statement_valuation` gives today's value on the same rows (market value now, debt and cash of the
last year-end), and the sentence shows both numbers. The Price bar keeps Yahoo's 12-month figure: newer, and the
same definition for every company of the list. The own past stays an addition, as Seeking Alpha warns that it
mostly shows the mood of the market.

**Edwards & Magee, Technical Analysis of Stock Trends** (11th edition 2019, read 12/12/2026 from the user's PDF:
head and shoulders, double and triple tops, support and resistance, stop orders, Basing Points and the editor's
Basing Points study). CaSa already works as the book asks: a reversal pattern needs a trend before it, it counts
only after the break, the target is not promised, volume is judged against the stock's own recent average. The
book's double tops are larger than CaSa's: peaks more than a month (mostly two to three months) apart, a valley about
15-20 % below them, a close about 3 % beyond the valley, rising volume on an upward break; it calls true ones rare
and clear only afterwards. Not changed: CaSa's patterns had no edge (Lo/Mamaysky/Wang: double bottoms not
informative on NYSE/AMEX either), and each variant is one more trial. The book's own evidence is one index (Dow)
without costs, so it does not count as a test. One new idea worth a test, offered to the user: Magee's Basing
Points stop as an exit (a low counts once three days trade entirely above that day's high; the stop goes a
volatility-dependent distance below it and only moves up) against CaSa's Cross-EMA Sell.

**Volume profile over each day's range** (12/12/2026, the user: the profile "looks random, without clear peaks",
compare with TradingView). CaSa put each day's whole volume into the row of its closing price: 100 days in 24
rows, about 4 days per row, one heavy day (earnings) decided a row, 6 of 24 rows empty (Snowflake). TradingView's
volume profile spreads the volume over the prices traded (from lower-timeframe bars). Checked with Yahoo's
hourly bars spread over their high-low as the TradingView stand-in (the TradingView connector had reached its
daily limit), 100 days, 24 rows, correlation of the rows: close only 0.81–0.95, each day over its high-low
0.92–0.98, from the previous close to the close 0.87–0.96 (SNOW, BTC, ETH, NVDA, SAP). So stocks use the daily
low-high (`PriceHigh`/`PriceLow`, already loaded for support/resistance); crypto from CoinGecko has no high and
low and uses the previous close to the close (a little better than the close alone). Rows stay over the chart's
price axis (volume outside it is left out).
Then crypto with Binance (the user's wish after this): CoinGecko's free candles are 4 days wide over 100 days and
without volume, Binance's public day candles are free, without a key, and had a euro pair for each of six large
coins checked (Yahoo: one missing). Only the chart's profile uses them (`crypto_day_range`: ProfileHigh/ProfileLow, scaled
by CoinGecko's price / Binance's close of the same UTC day); the analysis, support/resistance and patterns stay on
CoinGecko's closing prices, which their backtests used. Checked with real data, 100 days, reference = Binance hourly
candles with each day's volume scaled to CoinGecko's: close only 0.85–0.97, previous close 0.89–0.97, Binance day
range 0.99 (BTC, ETH, SOL, XRP, NEAR; LINK 0.95 in a first run with unscaled volume). A coin without a pair, an
error or a price more than 10 % off CoinGecko's (another coin with the same ticker) keeps the chart as before.
The ticker for the pair (solana -> SOL) first came from one CoinGecko request per coin at its first chart: in the
check it hit CoinGecko's limit once (Solana, without a key). Now one request for all cryptos of assets.ini when
they are loaded (start, change), once more after 15 s on "too many requests"; a coin still missing is asked at
its next chart. Then the pair into `assets.ini` (the user's wish): the third field of a crypto line, which was
unused (stocks: the comparison index), so old files stay valid without a conversion. CaSa writes the found pair
into empty lines (backup `assets.ini.bak`, a comment under `[crypto]`); the user sees it and can change it, and a
chart then needs no lookup. `set_alarm` keeps the field.

**The user's files in the folder `data`** (12/12/2026, the user's wish): the program folder held about 20 private
files next to the code. Now one folder to open, copy for a backup and share; Git and updates never touch it.
CaSa works in `data` (working folder) instead of building every path: the file functions, the tests and the
backtests stay as they were, only the program files (`logo.png`, `quality_list.txt`) need `func.PROGRAM_DIR`. The
move runs at every start, so a file put next to `main.py` (by hand or by an old setup wizard) still arrives; it
never replaces a file in `data`, because a silent choice between two versions of `config.ini` or
`transactions.csv` could lose data: both stay and CaSa names the unused one. A file that cannot be moved (open in
Excel on Windows) is copied, so CaSa starts with the user's data. The setup wizards take the newest release, which
may not know `data` yet: they write next to `main.py` then and CaSa moves the file later. Going back to 0.1.18
or older needs the files moved back by hand (documented in configuration.md and CHANGELOG.md).

**Only pandas 3, Python 3.11 or newer** (13/12/2026, the user's wish): CaSa ran on pandas 2 and 3, and the tests had
to run with both (an FX error showed only with pandas 3 on 12/12). Every device of the user has pandas 3 (PC `.venv`
3.1.2, Pi 3.1.0) and the CaSa image has Python 3.13, so pandas 2 only cost a second test run. pandas 3 needs
Python 3.11, so the Windows setup and `/status` ask for 3.11 too. A `.venv` made with an older Python cannot get
pandas 3, so the setup makes it again (only packages, no user files). The update button stops before
`git checkout` on an older Python: pip would fail after it and leave new program files with old packages. The code
had no branch for pandas 2 to remove; `dayofweek` became `day_of_week` (pandas 3 marks the old name as deprecated).

**Gold as its own category `[commodities]`** (13/12/2026, the user's wish: "Stock, ETF, Crypto and ..."): Xetra-Gold
(`4GLD.DE`) is in euro, backed by physical gold and has Yahoo prices like a stock, but Yahoo calls it EQUITY, so it
got empty company figures and a DAX comparison. The section, not Yahoo, says what it is: inside CaSa it stays type
'stock' (prices, hours, euro conversion, transactions as `stock`), and `func.is_commodity` switches off what only
fits a company. Compared with the MSCI World, as an ETF: the question for gold is whether it did better than the
stock market. PAX Gold (crypto) was not chosen: a token, not the gold itself.

**Analysts' estimates and their change instead of a searched P/E** (13/12/2026, the user's question about a post
on semiconductor stocks and 2028 profit forecasts): read in full Rappaport & Mauboussin, "The Trouble with Earnings
and Price/Earnings Multiples" (2001, from expectationsinvesting.com) and Mauboussin & Callahan, "Market-Expected
Return on Investment" (2021, a copy on investacus.com; morganstanley.com is not read automatically). Both say the
price reflects many years of expected cash flows and moves when these expectations are revised; a P/E, PEG or
EV/EBITDA of one year derives the value instead of explaining it. CaSa already reads what the price assumes
(11/12) and warns that a low EV/EBITDA is cheap only with similar profit and growth and that expensed research
makes a company look dearer (MEROI's point on intangibles); free cash flow, which the implied growth uses, does not
change when such costs are capitalized. Missing was the direction of the expectations: the Guide searched the
"trailing and forward P/E", and in the local model test (18 answers) the AI reported it "not found" or "not
checked" in 9 and found it only undated or for a past year in 2. So CaSa now gives the analysts' estimates for this and the next fiscal
year with their change in 90 days (Yahoo, free, one request per Guide), and the search asks for the years after
and the reason for large changes. Information for the AI, not a signal (no backtest; estimates are often too
optimistic and come late, the prompt says so). Not built: MEROI itself (needs a full DCF of the expected
investments and a split of SG&A into expenses and investment that Yahoo's figures do not give).

**Guide request: each rule once, the word limit stays, the results date in A** (13/12/2026, the user's question
whether the request is consistent): it had about 6,300 words, and part C of the template and the Guide task gave
several rules twice (the plan stays unless a trigger, the buy-zone is only watched, the stop-plan is a message, the
size from the portfolio, no backtest edge, "use CaSa's data" word for word); the big-players sentence was mandatory
even when nothing was found. Now part C (the user's editable `ai_prompt.txt`) keeps the analysis rules and the
Guide task the plan, entry and answer rules, each once. CaSa knew the next results date (Yahoo, for the reminder)
but did not give it: now a line in A with the days and inside/after the 3-month horizon, and the decision says
whether a purchase should wait for it. Word limit: all 40 answers of the model test were longer than 350 words, so
"an honest limit" of 500 was tried - 3 cases (a held stock with a plan, a stock not held, Bitcoin), Sonnet, each with the old
request, with 500 and with 350: on average 671 words without the blocks before, 786 with 500, 649 with 350. The
model writes about twice the limit, so 350 stays as a brake. Test cost about 3.50 USD (9 answers; the files only
in the scratchpad). The answers with the new request used the results date ("an estimate",
"waiting for the results is sensible") and named big players only briefly.
The same evening, the user's wish: the answer holds only what is relevant or serious for judging this asset, which
differs from asset to asset. The FORM part said "every check stays, only its place changes", which pushed every
check into the answer; now the sections list candidates with their place, every check is still made, and only the
core is always in it (decision and main reason, strongest counter-evidence, condition for checking again, a warning
that changes the decision, plan block or "No plan:", the 5-year view). The relevance rule moved from part C to the
Guide task (one home). "Answer each warning of Plan check" is back (lost in the clean-up as "Address the plan check
in A first"). Not seen in a real answer yet.

**Guide (File): no search limit and a section "Details" in the same answer, no PDF** (14/12/2026, the user's
question whether the file could drop the limits, with a summary first and the details after it or as a PDF): the
file costs nothing per search or word in the user's AI app, so the 20 searches and the stop rule are replaced, and
a section "# Details" without a word limit follows the 5-year plan (every check with its result, news with links,
the figures used, scenarios, what was not found). The short answer keeps its form and the 350 words: it is what the
user reads on the phone, and the plan and dates blocks stay in it to copy. Not a PDF: the AI app writes the answer,
and a PDF needs its file feature (not in every app or model, extra taps on the phone), a block inside a PDF cannot
be copied to the bot, and text can be searched and asked about in the same chat; a PDF can still be asked for
afterwards. The API request is unchanged (each search and word is paid there).

**Tokens instead of costs below the Guide answer** (13/12/2026, the user's wish): the Telegram line shows tokens,
web searches, duration and model. The cost stays in the log and in `usage['cost']`: the local test scripts in
`evals/` use it as their spending limit.

**User docs describe the current CaSa only** (13/12/2026, the user's wish): `readme.md` and `docs/*.md` no longer
explain earlier versions, old command names or the conversion of old files; the code still converts old files and
accepts the old command names. `CHANGELOG.md` and `docs/dev/` keep the history (the alarm history is in
`backtesting.md`).

**License AGPLv3 instead of GPLv3, and rules for name and logo** (24/12/2026, the user's wish; not legal advice): the text from GitHub's
license list in `LICENSE`. One author, so the license of new versions can change. The gain is small: only a changed version offered over a network must now
show its source. The user asked to change older versions too: not possible. GPLv3 section 2 grants its rights
irrevocably and copies are in circulation. Moved tags would change nothing about that and only cause trouble (`casa-setup` fetches
tags without `--force` and would stop); so history and tags stay.
Instead the readme offers the older versions under the AGPLv3 as well (a second offer, it takes nothing back).
`TRADEMARK.md` adds no condition to the license; no registration.

**License GPLv3 instead of MIT** (13/12/2026, the user's choice): the text of gnu.org in `LICENSE` (checked word for
word against the GNU copy in Git for Windows), the copyright line in the readme. The dependencies allow it
(python-telegram-bot LGPLv3, yfinance Apache 2.0, the others BSD, MIT or PSF). Copies of earlier versions keep MIT.

**Package 5 and 6 of the ChatGPT review** (13/12/2026, the user's go): an empty Yahoo answer while Yahoo can be
reached is almost always an unknown symbol (yfinance raises "Too Many Requests" for its limit), so two short waits
instead of 18 minutes. The update goes back with `git checkout` of the old commit when a step after the fetch fails
(packages that pip already changed stay; the old code ran with them before the update too). A double tap on the paid
Guide is told apart by the time of the tap against the end of the last request, not by a fixed window: a new
question right after an answer is still sent. Upper bounds in `requirements.txt` instead of dropping `--upgrade`:
`/status` names newer releases and the installer, `casa-update` and the update button install them, which needs
`--upgrade`; the bounds keep it within one major version. Not built: `NoNewPrivileges`/`PrivateTmp`/`ProtectSystem`
in the service unit (needs a test on the Pi, no SSH key on 13/12) and JSON instead of the pickle (see the
assessment in `_archiv/`).

**Chart patterns stay rule-based** (14/12/2026, the registered test of four variants, backtesting.md): neither a model trained on synthetic charts (the user's package or FinChaPS, each with the real dev charts) nor a trained or fixed filter on CaSa's patterns beat CaSa's rules on 110 blind-judged test charts. The models reported no wrong pattern but found only about half of the clear ones and would report on 19-55 % of all days (CaSa: 3.7 %); the filters missed the bar by one wrong chart. Synthetic training charts are clean waveforms without a trend before them and without noise, so they teach little about real charts. Kept in mind for a later round (the second judge's list): judge form, trend before, the move after the last point and the breakout separately; sideways ranges like the one that still gives a wrong double bottom; triples are judged weaker than doubles.

**Verdict buttons below chart patterns, stage 1** (14/12/2026, the user's wish after the pattern test): the trained
models stay out of the alarms (they found about half of the clear patterns and would report on 19-55 % of all
days); first CaSa collects real judged charts, which the test lacked most. Three buttons below every chart with a
pattern; a tap keeps the closing prices, the pattern points and the image with the verdict in
`data/pattern_labels/`. The user chose: only below the charts CaSa sends anyway, the pattern drawn and described as
before, no practice charts from the past, and only for users who take part (`config.ini [patterns]
helptrainingpattern = yes`; older files get `no`, so nobody gets buttons without asking for them). Below a daily stock chart without a pattern
"There is a pattern" lets the user name a pattern CaSa missed and "No pattern" confirms a chart without one (the user's wish), so the labels also hold misses and confirmed negatives, though only in charts CaSa sends anyway. The answers are not blind: good labels for training, but a later model needs a fresh blind test as before. Stage 2 (train
on the PC from about 300-500 verdicts, a registered blind test against CaSa's rules) and stage 3 (the model in CaSa,
"rules and model agree / disagree" in the alarm, only if it passes) are not started.

**Pattern buttons below crypto daily charts too** (14/12/2026, the user's choice after asking why Bitcoin had none): only
"There is a pattern" and "No pattern"; CaSa still does not search crypto (its rules failed there, mostly on hourly
charts). Nothing speaks against crypto patterns in theory (the same crowd behaviour at price levels), but daily
crypto patterns are rare (about 0.5 per coin and year), the coins move with Bitcoin and crypto has no real closing
price. Each answer keeps `type` and `searched`, so a later model can be tested with and without crypto. Hourly
charts stay without buttons (patterns far smaller than in the books).

**Volume profile from hourly bars, zones as bands** (20/12/2026, the user compared CaSa's chart with TradingView's
Oracle profile: finer rows, clear peaks). Measured first (SAP, Microsoft, Nestle, VWCE, Bitcoin; 100/250/480 days):
a profile from daily ranges matches one from hourly bars at 24 rows (correlation 0.98) but less with finer rows
(100 rows 0.95, worst 0.81): finer rows from daily ranges draw peaks that are not in the data. Hourly bars match
5-minute bars at 100-150 rows (0.98, worst 0.96). So daily charts use hourly bars (Yahoo 1h for stocks, 730 days
available; Binance 1h for crypto; free, cached per asset in `data/hourly_bars/`), each day scaled to its full daily
volume: Yahoo's hourly bars miss the auctions (median share of the day's volume: SAP 0.51, Nestle 0.48, Microsoft
0.73, Oracle 0.86; expiry days less), so unscaled they would underweight auction-heavy days. Rows: a row about a third
of a bar's median range, 40-150 (TradingView picks its lower timeframe so that it has under 5000 bars and does not
document its rows; Sierra Chart uses 2 ticks a row and calls a profile from daily bars an estimation). The value area
(70 %, grown from the POC by the larger neighbouring row) and the POC line as TradingView. No high/low-volume nodes:
every threshold found was arbitrary and a free test of volume-based levels found no edge (0 of 20 significant), so
the profile stays a picture and is not used by alarms, score or AI. Without hourly bars the daily ranges as before,
marked "estimated". Zones: nearby pivots can make a zone wide (Oracle's R1 118-134 EUR), a 13 % block across the
chart hid the price, so the band shows the core (centre ± half a median daily range, inside the zone); alarms and
texts keep the zone and its centre. R2/S2 as thin lines: only for orientation, the backtests tested R1/S1.

**Analysis stays in euro at each day's rate** (20/12/2026, the user's question: the whole evaluation in the
currency of the exchange and euro only in the last step; then the chart in that currency with the euro values in the
legend). Right in principle: an exchange-rate move is not a price move (Oracle: EUR/USD moved 9.5 % in 100 days; its
250-day volume profile in euro at each day's rate and in dollars correlated only 0.56), and the chart would show the
levels traders watch. Written down before running (backtesting.md): switch on principle, held back if the run shows
it worse by two fixed criteria. One criterion was hit - a decision of rule 10 from edge to no edge (100-day low,
neutral, non-euro stocks; the opposite in assets) - so CaSa was not switched, although the excess was higher in 11
of the 16 non-euro rows and no alarm is released either way. The switch was built on trial (one rate for the
analysis: the exchange's prices times the last rate; position, profit and day change in euro at each day's rate;
the AI's euro day change; the chart axis in the exchange's currency) and taken out again; it is kept locally in
`backtests/results/currency_basis_held_back/`. The chart in the exchange's currency needs it (the zones are found on
the euro line), so the chart stays in euro too, the exchange's price below it in the legend. Trying again would be a
new trial, on data not used here (rule 21).

**Analysis in the trading currency after all** (20/12/2026, the user's wish after the entry above: a new test on new
data). Registered before any of its prices was loaded (backtesting.md): the same comparison and the same two criteria
on 81 stocks outside the euro that no CaSa test had used (US, UK, Japan, Canada, Hong Kong, Australia; not the
hold-out stocks of rule 21: their non-euro part is mostly Swiss and Danish, a weak test of the exchange rate, and they
stay for final tests of alarms), with "this run decides". No criterion was hit and the differences were small both
ways, so CaSa switched on principle: stocks quoted outside the euro are analysed on the prices of their exchange
(`func.exchange_prices`: the exchange's prices times the last rate, so today's price is the euro price), and the chart
shows that currency on its axis and first in the legend (the user's idea), the euro value below. What is money stays
in euro at each day's rate: position, profit and loss, the day change, the weekly P&L and the plans' closes
(`calc_state_fuctions(eur=)`, `live_state`, `cl.daily_prices` on `PriceEUR`), the AI's euro day change, the risk
class (`long_prices`). Crypto stays on CoinGecko's euro prices (a dollar analysis would need another source). The
first test's result stays as reported.

**Volume profile over the history of the zones** (20/12/2026, the user: the 250 days of the zones for the profile
too, the rows outside the chart cut off, so that its peaks can be compared with support and resistance). The profile
counted the shown 100 values (TradingView's "visible range"); now the 250 days / 450 hours the zones come from,
drawn for the chart's prices (a "fixed range" profile cut to the chart). The axis stays the chart's: a wider axis
for old prices would squeeze the price line. Rows keep the height of the shown range (40-150) and continue beyond
it, so the value area belongs to the whole profile; the shown rows are scaled to the longest shown row. No POC
line or label (the user's wish 20/12/2026, after seeing it: it cluttered the chart; the longest row shows the price
with the most volume, and a POC outside the chart is not named). Only a picture, as before: a free test of volume-based levels found no edge, so
alarms, score and AI do not use it. Real charts 20/12: the POC moved for Bitcoin (74.2K to 56.0K EUR) and one
European stock (closer to its R1), stayed for Oracle and SAP, and lies above the chart in one US stock's hourly chart.
Hourly bars: Yahoo a year (then a month to add), Binance 260 days. Practitioners read a long profile with the
long price line (where and when the volume formed), so `/analyse` also has the button "1 year chart": the 250
days as one chart with the whole profile, only on request (no extra message below alarms).

**Wording: signals neutral, the user's plan clear (20/12/2026).** An external review of the texts found "potential
buy" next to "no proven edge" contradictory. Two kinds of messages are told apart: CaSa's own signals (no edge in
the backtest) end with what the signal asks of you - "worth a look", "review your position", "a warning" for an
asset only watched (`func.signal_word`) - never with buy or sell. Messages about the user's own plan may say what
the user planned: the title names what happened ("Sell zone reached", "Ended before buying"), the sentence below
names the planned action, and "Exit - sell, do not average down" stays as it is, because its purpose is to hold the
user to their own stop in a weak moment. The review's longer sentences ("Your planned exit level has been breached")
were not taken: too long for the trigger line and the watch, and harder to understand than "sell".
Changed the same day on the user's word (a second review: the sentence sounds like an order of the program): the
title "Exit" stays (short, and named in the Guide task text of AI_PROMPT_TEMPLATE - no new hash), the sentence
below it is now "Your planned exit level has been breached: review your position and decide whether to follow
your planned exit. The plan has ended." The trigger line above it already names the close and the stop.

**Layout of the messages: one headline per paragraph (20/12/2026, the user's layout).** Only RSI14, SMA7, VMA7,
ROC5 and VROC5 count for the price score, but its headline stood above all paragraphs: "Price score 3/10" next to
"the trend is up, +11 %" read like a contradiction. Now each paragraph has its headline with its figure numbers
(`func.analysis_details`: Trend, Price score, Market - "Chart pattern" without a market figure -, Company), and
the RSI sentence moved from the trend paragraph to the score paragraph. Price score and investment risk stand
side by side below "In short" but are not added up: one rates today's chart against 100 days, the other the
fluctuation of five years, and one number would hide which part is good or bad. The risk is shown only where it
is loaded (`/analyse`, plan and date alerts; alarms would need five years of prices for every asset in every
analysis). The closing block of these messages is "Risk" (`main.glance_html`); the Guide answer keeps "At a
glance" (`glance_text`, named in the prompt rules: a change there would need a new template hash).

**Guide: follow-up of a plan and protection of plans (21/12/2026, the user's work order for the Guide, reviewed first).** Built: (1) the follow-up - the new file `plan_meta.json` (`cl.set_plan_meta`, read into each plan by `read_plans`) holds per plan `ref_price` and `ref_time` (set by the plan check that runs right after every saving, for stocks also outside the trading hours), `last_alert` (written in `_plan_message`: title, day, trigger) and `previous` (text, start and status of the plan it replaced); an entry counts only while its three prices match the plan, so a plan edited by hand loses the reference instead of getting a wrong one. Not in `planalert.ini`: the first version of this change wrote two new lines there, and CaSa up to 0.1.35 refuses a plan with an unknown line - after a step back no plan would have been read; `plan_follow_up`, `last_guide_text` (guide_journal.csv) and `saved_dates_text` (events.ini, the last 14 days marked "passed") are appended to the existing fields `{current_plan}` and `{results_date}`, so the template and its hash did not change. (2) Protection - `cl.plan_changes` (old → new) and `cl.plan_signature`: an identical plan is not saved again (it would reset start and status), `/plan_alert` asks before replacing an active plan, a pending Guide proposal or question is refused when the plan changed after it. An ended plan is replaced without a question: a new plan with a new start, not a reactivation. (3) Editorial rules in the Guide task: own headlines for sections 2 and 3 (the code places "At a glance" by position, not by headline), one main judgement, fact / estimate / interpretation told apart, a CaSa term once in brackets. Not built, with the reasons given to the user: a JSON return (the code blocks do the job, and the file variant is copied by hand), 25 quality questions in the prompt (it has about 26,000 characters; rules are merged, not appended), a second trigger per plan (buy-zone plus "Turn up" already is early and confirmed; a new file format and new alerts for little gain) and tables in the Telegram answer. Open, a concept first: the decision word (Buy, Wait ...) against an opportunity rating in three steps, a potential/risk line computed by CaSa, and the journal that measures either.

**Guide: an opportunity rating instead of decision words (21/12/2026, step 3 of the user's work order, concept agreed first).** The Guide no longer answers Buy, Wait, Hold, Add or Reduce: it rates the situation for three months as Attractive, Balanced, Unattractive or Insufficient data in a line `Opportunity: ...` below the first headline. Reasons: a decision word reads as an instruction, and it mixed two things - how good the situation is and whether the price condition of the plan is met. They are apart now: the rating is the AI's judgement from four questions (business, valuation, room up, risk); the price condition (No plan, Not yet met, Met, Invalidated, Unable to verify) and potential, downside, distance in daily ranges and ratio are computed by CaSa from the plan (`price_condition`, `potential_risk`) and shown in "At a glance" - the AI gets them in Plan check and writes no ratio of its own. Base of the ratio: the top of the buy-zone while a purchase is planned there (not held, plan waiting or in the zone), otherwise today's price; up to the sell-zone, without one to the nearest resistance; nothing without a stop-plan. The user's condition: a ratio above 1 alone never makes a situation attractive, and a missing risk level is said openly instead of lowering the rating of the company. Two entry conditions (early turn up, later confirmation) are compared in the text only - no second alert type. No JSON answer format: one line is enough for CaSa to read (the user's wish: as simple as possible). Rejected: five rating steps (no data to tell them apart) and a rating computed by CaSa (it would be a score without a tested edge, backtesting.md). The journal keeps the old rows as method 1 and records the rating as method 2 with kind, price condition, ratio and the lowest and highest close on the way: the aim is to see after some months whether attractive ratings did better than the others and what interim loss came with them; repeats for one asset are counted in the report because their periods overlap. The rating of the day a plan was saved stays in `plan_meta.json`, so a follow-up can tell it from the last and the current rating. A Guide button of an older plan alert keeps its trigger by a number: `_plan_message` stores each alert with its time as number (one more when two come in the same second) in `plan_meta.json` (the last six) and puts the same number into the Guide buttons of that message (`func.ai_buttons(alert=)`, passed on in the language buttons); `origin_text` names only the alert with exactly this number and the later ones. A first version matched the sending time of the tapped message; the user's review asked for several alerts close together, late delivery, a resend, a replaced plan and a restart - a time window could link an ordinary alarm sent minutes after a plan alert to that alert, so it was dropped. A replaced plan starts without the old alerts: an old button then gets "CaSa no longer has stored" and no link. Buttons of ordinary alarms and of alerts sent before this version carry no number: nothing is said about them. Journal after the same review: closes alone understate the loss inside a day, so for stocks the lowest low and highest high of the trading days are kept too (`cl.daily_ranges`, scaled to the euro close; crypto has one price per day and stays empty), and the row keeps the stop-plan of the active plan with `stop_hit` (the first daily close below it within 13 weeks): three different things - loss on closes, loss inside a day, a broken plan condition. The stop is the saved plan's, not the one of a plan the answer suggests. Prompt length: the Guide task had grown from 27,096 to 32,139 characters; passages that cannot apply are left out per request (`GUIDE_OPTIONAL`, conditions crypto, company, follow_up, strategy; 25,900 to 30,300 characters depending on the case); the rules for holdings stay in every request because they are woven into the common sentences - cutting them would need a rewrite with a risk for the protections.

**Layout of the messages: the table visible, one description per line folded (21/12/2026, the user's rules with an example message).** Order: name, Lynch type, trigger, "In short" (at most two sentences), chart score and investment risk below each other with a word, the whole table, a folded part "What do these indicators mean?" (Telegram's expandable blockquote, as before for the table), then "Why is the chart score …?", then the unchanged blocks (risk, market stress, position, plan, buttons). Before, the sentences were visible and the table folded: the user wants to see the figures at once and learn the lines by opening the text. Each description has value, place, rating and meaning; the rating is the word of the bar's colour (one source: the tone of the row), so text and bar cannot disagree, and a test checks number, order, name and rating of every line (`check_descriptions`). The word of the chart score is low/medium/high, not the weak/neutral/strong of the user's example: it names the number, and "strong" above a falling price was the reason to take the word out in 0.1.34. Trend and entry are told apart in the meaning of line 1, in general words and for everybody: the strategy file is free text for the AI and cannot be read by rule. Corrected against the example: "20% more room" for 1.2:1 is kept as the existing sentence with the ratio; "indicating positive momentum" is not said of a rank near the middle; the note on the safety model appears by rule (high risk and an operating loss), not for one company. The labels are the short names of the table, linked to the glossary; longer labels made a message with 12 lines about 3,250 characters, too close to Telegram's 4,096 with risk, position and plan below (now about 2,950; longer HTML is sent as plain text, as before). The calculation is unchanged. Open, the user decides: the Lynch type "turnaround" for a fast grower with losses, and line 4 (a level, counted with its volume like a direction).

**The score: volume needs a direction; no word behind the number (20/12/2026, after a message with a price score of 10/10 above a flat price).** The internal score of that message was +8: +3 for a low RSI and +5 for heavy volume next to a neutral price signal. `tech_analyse2` and `tech_analyse3` took a neutral price (0) into the branch of a rise; a count on ten years of prices showed it on about 15 % of the days (2 points on average, one Score>8 signal in seven). It was corrected as an error of logic, not as a new weight: volume strengthens a direction, and without one it counts nothing. The alarms were run again with the old and the new rule (backtesting.md, `volume_correction.py`; no trial). Not changed, because nothing justifies a new weight: the RSI still counts inverted next to momentum (the score mixes "fell far" and "is rising"), the 5-day move still counts twice, and the rank is still against the asset's own last 100 days (39 % of the days with 10/10 had an internal score of 5 or less). Because of this mix the word behind the number (0.1.33: weak, medium, strong) was taken out again: "10/10 (strong)" above a falling price said something the score does not measure. Instead the paragraph ends with what raises and lowers the score today, in words and without the internal points (they would be a second scale again). The name changed from "Price score" to "Chart score" on the user's yes the same day: it rates chart figures, not the price (messages, docs, glossary; the Guide prompt and the evening summary never used the name; older entries here and in the CHANGELOG keep the old name). Other points of the same reviews: every number of the market paragraph has its time span (one day next to five days read like a wrong sum); the company sentences say a position in the comparison list as one, call the insolvency risk estimated and EBITDA what it is, and name the basis of both valuation figures (last 12 months, last yearly accounts) instead of making them one (both are right, they answer different questions). Not done: a button "Show figures" (the list is already folded in the message and keeps its values; a button would need every analysis stored), coloured dots in front of the company lines (the user's rule: words, not symbols), a shorter alarm with the paragraphs folded (offered, the user decides).

**One score in the message, with a word (20/12/2026, a third review).** "Trigger: Score > 8" next to "Price
score 10/10" read like one figure with two values. The internal score (-18..+18) is no longer named in a message:
the trigger of Score>8 is written in words (`func.SCORE8_TRIGGER`), and without a rank the message says "not
available yet" instead of the internal number. The signal keeps its name Score>8 in `[alerts]`, the journal and
the tables (a rename would split the journal and the backtest tables). "Price score" was not renamed to "Price
strength" as the review proposed: with the trigger in words the clash in the message is gone, and the name is in
the docs, the evening summary and the Guide. A word behind the number (weak 1-3, medium 4-7, strong 8-10, the
limits of the colours in the evening summary) answers "is a high number good?"; no coloured dots, as the user
had the traffic lights taken out. A third line "Long-term trend" was not added: "In short" and the Trend
paragraph say it. Only when trend and score clash (up and weak, down and strong) one sentence says that they
look at different time spans; a fixed sentence on the risk was left out (the word "high" and the Risk block say it).

**Beta and stable versions (21/12/2026, the user's wish: try new functions on the own Pi before everyone gets them).** A beta is `0.1.37b1`, `0.1.37b2` ..., before its stable `0.1.37` (the order of PEP 440; `main.version_key`, an own small parser instead of the package `packaging`: no new requirement on the Pi, the tests compare it with `packaging`). Tags: stable `v0.1.37`, beta `beta-0.1.37b1`. Not `v0.1.37b1`: `casa-update` and `casa-setup` on the Pi take the last `v*` tag of `sort -V`, which puts `v0.1.37b1` after `v0.1.36` - every Pi and every new image installation would have got a beta (CaSa up to 0.1.35 reads such a tag as 0.1.0 and `install_casa.bat` accepts digits only: both would have been safe). With the prefix nothing old sees a beta. Channel: `[beta] betaupdates = yes`; missing, `no` or unreadable = stable (unreadable is only logged, unlike the other beta keys, which stop the start). The beta channel takes the newest of all tags, so it also gets the stable version after a beta; nothing older than the running version is ever offered, so switching the channel off keeps the beta until a newer stable version. An existing `config.ini` is not changed (the user adds the line). No switch in Telegram: the beta keys have none so far. `casa-update` without a version would go back from a beta to the newest stable release: the script in the repo now stops there and names the choices (only new images get this script; on an existing Pi use `/update` while a beta runs). 0.1.36 holds only this channel, so that the next functions can go out as a beta first.

**Stock splits in plans and journals (21/12/2026, external review M2).** Yahoo's prices are per today's share, so a price CaSa stored before a split is divided by the ratio of the splits after its day (`cl.split_ratio`). The journals do it when they compute a result and leave the stored price as it was. A plan is rewritten in `planalert.ini` (the user reads and edits that file, and the plan check compares its prices with every new close), once per split: the entry in `plan_meta.json` keeps the day up to which splits are counted, and only a plan whose prices are the ones CaSa last saw is converted - prices typed by hand may already be the new ones. A plan CaSa has not checked yet (no entry) is not converted.

**Guide: links from the names of the sources (21/12/2026).** The task forbids links in the answer (it is read on the phone) and asks for publisher and date, so the API returns no citations and the line "Sources" stayed empty. CaSa now links the pages of the web search whose site name stands in the answer and says so ("Sources named in the answer"): it shows where the search found the publisher, not that each sentence was checked.

**The internal score counts the 5-day move once (21/12/2026, the user's word).** Writing the formulas into the glossary showed that the points of ROC5 were added twice: inside the part "ROC5 with VROC5" and once more alone at the end (`score + signals['ROC5']`, from an early version; no reason was written down anywhere). The second term is gone: the score runs from -15 to +15 instead of -18 to +18, and a 5-day move on low volume counts nothing, as the docs already said. With the old limits (above 8, -8 or lower) the two signals built on the score would have come about 70 % less often, so the limit is 6 and -6 since 22/12/2026 (`func.SCORE_LIMIT`; the user's yes): a count on the saved prices (`backtests/score_limit.py`, no return computed, no trial) gave 3,458 signal days in the stocks against 3,621 before, and 10,033 days at or below -6 against 8,950 at or below -8. The signal is shown as "Score>6"; its key in config.ini stays `score8`, so no file of a user changes. "Important" stays above 5 (not examined). The chart score 1-10 is a rank and keeps its meaning, its values can shift by a step. All backtests up to this day used the old sum; the alarms were not judged again with the new one (no signal had an edge before, and a re-judgement is one more trial).

**The investment risk in every alarm, from a file (21/12/2026, the user's task).** A loss-limit alarm is a question of risk, and alarms did not show the class: computing it needs up to ten years of daily prices per asset, kept in memory for a day only, so it was left to `/analyse`. Now `update_risks` computes all assets of assets.ini once a night (and at the first start without the file) into `data/risk_cache.json`, and `stored_risk` reads it: alarms take an entry up to three days old, `/analyse` and the Guide one day. A missing or older entry is computed once; after a failed load CaSa does not try again for an hour, so an alarm never waits twice, and it is sent with "Investment risk: not available". The file holds the result of `investment_risk` (class with the four-month rule, volatility, world-market factor, largest fall) and no month-end classes: every night computes from the full prices, so there is one way to the class. "No class because the history is short" is kept in the file and said in words; "Yahoo did not answer" is not kept. Alarms get the class in the head and the investment risk in the folded block Risk; market stress, the position in euro and the price levels stay in `/analyse` (they need the plan and the portfolio). The demo alarm computes its class directly and writes nothing.

**The line "Company" is information, not a score (21/12/2026).** The four company lines of the table (Profit, Safety, Growth, Price) were hard to read at a glance, so the head of a stock message sums them up in two words: quality (mean sector rank of Profit, Safety and Growth) and valuation (rank of Price). Kept apart on purpose: a good business at a high price and a weak one at a low price would look the same in one number. A study of the user found that these figures did not tell good alarms from bad ones (backtesting.md, "Tests so far"), so the folded part says so below the company lines ("(info only)" also stood in the line itself in 0.1.38b7 and b8; the user had it removed on 21/12/2026: it read like a riddle in the head), and nothing in the alarms, the chart score, the risk class or a backtest reads `company_summary`. Words: "low/high valuation" instead of cheap/expensive (CaSa's own text says a low valuation does not prove a stock cheap) and "weak balance sheet" instead of an insolvency warning (the Altman zone is a model's estimate and also hits young companies with losses). The AI request gets the same line inside its quality text, so the default template did not change.

**Exact package versions (21/12/2026, external re-check M7).** Every update ran `pip install --upgrade -r requirements.txt` with ranges, so it could bring package releases nobody had tested. Now requirements.txt holds exact versions (`==`) for the nine packages CaSa needs and for the about forty that come along with them. Why in this file: the update button runs the command of the version that is still running, and `casa-update` on an installed Pi changes only with a new image - both read requirements.txt, so the fixed versions work from the first update without a new command. A second file (constraints.txt, named by a line `-c`) was built first and merged on the same day at the user's wish: one file is easier to understand, and `/status` works with it (an exact line has no newer release to report; another installed version reads "update <name>"). The versions are the ones of the user's Pi (read from its `.venv`), because they ran in real use; they were installed into a fresh environment on Windows and all tests passed. numpy and contourpy in these versions need Python 3.12, CaSa's minimum is 3.11: their lines carry a marker (`python_version >= "3.12"`), numpy has a second line with its range for Python 3.11. The price: a fix of a package (yfinance after a change at Yahoo) reaches the Pi only with a CaSa release, and the file has about 50 lines. New versions: change the file, run the tests, look at CaSa on the Pi, release.

**Security: rules in CLAUDE.md, masking where messages leave (22/12/2026, the user's question how OWASP-like rules get into Claude's memory).** A short section "Security rules" in `CLAUDE.md` with only the rules that fit a program without a web server, a login or a database, and a check that runs without Claude (`pip-audit` in the nightly private workflow, reporting only: a finding is judged by whether CaSa uses the affected part). Keys are masked at the two places where text leaves: the five `pushover*` functions of the main program and `_safe` in the bot; the bot process does not know every key, so a pattern per key type covers that. Button data is checked against the user's assets although only a changed Telegram app of the own account could forge it: the check is cheap and the rule stays simple.

**Privacy and law: what was checked and what stays open (22/12/2026, the user's task; not legal advice).** Read in the primary texts: GDPR Art. 2(2)(c) and recital 18 (a user who keeps only the own or the family's finances is outside the GDPR; the providers of the means stay bound; CJEU Lindqvist C-101/01, Rynes C-212/13, C-25/17; the BGH asked the CJEU about the border on 17/09/2026, pending), Art. 4(7)/(8) and 25 with recital 78 and EDPB guidelines 4/2019 and 07/2020 (a publisher of self-hosted software decides neither purposes nor means of the users' processing: no controller, no processor; Art. 25 addresses controllers - common reading, no ruling), Art. 33/34 (only a controller notifies; a weakness in the code or a user's leaked token is no breach of the project). Cyber Resilience Act (EU) 2024/2847 recitals 15, 18, 20, Art. 3(13)/(14)/(22) and the Commission guidance C/2026/6013 (example 27: an individual developer with a donation link has no obligations; different when a donation is in fact a price: access, functions, updates or exclusive advantages for donors). Product liability: directive (EU) 2024/2853 Art. 2(2) and the new ProdHaftG § 2 exclude free and open-source software outside a business activity. Open and written down as open: an imprint (§ 5 DDG needs a "geschaeftsmaessig, in der Regel gegen Entgelt" service; § 18 MStV has a lower threshold; nothing decided for a private person's repository or a sponsor button), the project's own role for issues, reports and sponsor data on GitHub, liability under the GPL in German law (gift: intent and gross negligence, §§ 521 ff. BGB - opinion, not a ruling), whether a Guide rating could count as a recommendation once CaSa were sold or hosted, the tax treatment of sponsorships (GitHub: the developer evaluates and pays the own taxes). Yahoo's terms restrict automated access; CaSa uses `yfinance` without an agreement. Therefore: `PRIVACY.md` describes and promises nothing absolute, `SECURITY.md` promises no time, donations stay without rewards (`CLAUDE.md` "Privacy rules").

**Sleeping plans are a start in the future (22/12/2026, the user's task).** A plan with `active-from` is saved with `start` on that day, not with a new line in `planalert.ini`: CaSa up to 0.1.38 refuses a file with a line it does not know, and after "Back to stable" all plans would be unreadable. The stop and the turn already count only daily closes from `start` on, so the old rule does most of the work. A fixed day, not a link to an entry of `events.ini`: a date can be deleted or renamed, and a plan must not depend on something that can vanish. A moved date is one message with the new day. Only for a purchase plan of an asset that is not held (the user's proposal): with holdings stop-plan is the exit, and a sleeping exit would watch nothing. A purchase while it sleeps wakes the plan. Waking up starts fresh: no "Turn up" for a jump above the buy-zone, an end at once for a last close below the stop-plan. The guided dialog does not ask for the day (one more question for a rare case).

**The breakout level lives next to the plan file (22/12/2026, the user's task).** `break-above` is the fourth price of a plan: the user's entry pattern is a close above a resistance after a confirmed low, and the three prices could only express "buy-zone, then turn up", so the Guide ended at "No plan" and left the level to the user. It is stored in `plan_meta.json` and the plan stands at the existing status `turn_up` after the message: a new line or a new status in `planalert.ini` would make all plans unreadable for 0.1.39 and older after a step back. The price: the level is not visible in the file and is dropped when a price is changed by hand. CaSa never calls it a signal - the backtest of 20/12/2026 (base at support, break of resistance, 12 trials) found no edge; it is a reminder of the user's own level. The Guide suggests it only with a confirmed low (the user: a breakout without a confirmed base is risky); a third state "plan, but risky" was not built, because CaSa cannot check it.


**Chart Activity is the internal score, from -15 to +15 (23/12/2026, the user's word after three steps on one day).** The old "Chart score" (1 to 10) was the rank of the internal score among the last 100 days. Step 1, a comparison in words ("score above 83 of its last 100 days"), and step 2, a rank from -5 to +5 with half of the ties, were built or designed and dropped; neither was released. The user wanted the number of the message to be the internal one, and of the two ways to get there the direct one was taken: the message shows the sum of the points itself. Reasons: (1) one number instead of two - the message, the signals Activity>6 and Oversold, the evening table and the Guide say the same; (2) it can be recalculated from the lines 3 to 7; (3) a rank hides the size: +2 was anything from 5 to 10 of 10, and "10 of 10" came on 16 % of all days, on 22 % of the old "high" days the sum was 0 or lower. A rank stretched to -15..+15 would equal the sum on only 4 % of the days.
**The words.** Only high and low, never positive/negative, good/bad or bullish/bearish: the sign names the side, the distance from 0 says how unusual the day is. By the counts over 330,352 days (backtesting.md): 0 normal (20 %), 1-2 slightly above/below normal (40 %), 3-4 above/below normal (27 %), 5-6 high/low (10 %), 7-9 unusually (4 %), 10 and more extremely (0.3 %). "Unusually high" starts at +7, exactly where Activity>6 starts. The evening table uses blue and orange, not green and red.
**What it costs.** (a) 0 can hide two strong opposite signs (on 23 % of the days with 0 one part stands at its limit); the glossary shows such a day. (b) The scale ends at 15, but nothing beyond +13 or -12 was seen. (c) Crypto leans high (unusually high 4.2 %, unusually low 0.7 %). (d) "Activity" can be read as trading volume; the glossary answers that. No return was computed and no alarm changed: 3,074 alarms over 15,840 cases are identical before and after.
**Names.** `Score>6` became `Activity>6`; the key `score8` and the code 141 stay, old rows of the journal appear under the new name. "Investment Risk: 5/7 (medium-high)" has the same form. The column of the daily results is `Chart Activity`: a file with another column is not loaded and written anew by the next daily analysis, in both directions. The anchors `chart-score`, `internal-score` and `score--6` of the glossary stay for messages already sent.

**CaSa shows no "chance of a rise" (23/12/2026, after the user's question which conditions stand before a rise).** 160 conditions, 9,170 pairs, sets of three and three models found nothing that held from 2022 on (backtesting.md). A percentage in a message would look like a probability and would be the luck of 2020. The one thing that held is no direction: a high volatility comes before large moves, up and down - Investment Risk already says it.

**Chart Activity adds up without a sign, the situation says what happens (23/12/2026, the user's design, "ja" to the plan).** From -15 to +15 plus and minus cancelled each other: a very unusual day could show 0. Now every figure counts only its distance from the middle (outer 10, 5, 2 % = 1, 2, 3 points; little trading counts nothing), so 0 is a normal day and 7 the first "unusual" one. The direction moved into a line of its own with six names and ten points (distance in average daily ranges, move, volume, what came before). It appears from 8 points or with Chart Activity above 6. The limits come from counting days, never from results. The points say how complete a picture is; on coin-flip prices the pictures come nearly as often (backtesting.md), so they are never called a chance or a signal.

**The two alarms follow the shown number (same day).** Activity>6 = first day above 6 with an upward situation, above the SMA200; Oversold = a day above 6 pointing down, then the EMA12 turns up. Reason: the number in the message explains the alarm. No edge before or after. Oversold is measurably worse than its old form in the neutral group (-1.3 points, range -2.4 to -0.2), not in the watch list. Keeping the old Oversold would need the old, hidden score next to the shown one. Shown to the user before the release, as the rule asks: the user keeps the new form (23/12/2026).

**A bar is a rating (23/12/2026, the user's words: a full bar is always positive and green, an empty one always red and negative).** Until 0.1.42b2 the length was the position and the colour the rating, so a high RSI had a long red bar. Now five steps: red 1 or 2 squares, yellow 3, green 4 or 5 (the outer ones from 90 % or up to 10 %). The text behind the bar always says the same as the bar: `>88%` higher than, `<83%` lower than (the RSI, and heavy volume with a red price line). vsSMA200 and vsIndex are rated by fixed limits, so they show a word instead of a rank that could contradict the bar. Lines without a rating have a dash and no squares: five white squares would now read as "very bad".

**The line Situation always stands there, and more names (23/12/2026, the user's wish: "no situation detected", patterns, more from the literature).** Twelve further kinds without points (`func.other_situation`): chart pattern forming or completed, failed breakout, support regained, gap up and down, 52-week high and low, record volume, back at the old resistance or support, narrow range. They are looked for only when none of the six fits: so the six stay exactly as they were. No points, because an event is there or not; three points of ten for a gap would mean nothing. No direction (grey) where the books themselves say that it is open: a pattern that is only forming, record volume, the return to an old level, a narrow range. The rules were written down before counting and none was changed; no name stands on more than 3 of 100 days, on about 73 of 100 days the line says "no situation detected". They come as often on coin-flip prices, so they start no alarm and no test for gains was run (the related ideas had no edge). In the evening table the place stays empty without a situation: the same words in every row would hide the rows that have one. Left out: RSI divergence, island reversal, outside day, NR7, flags and triangles, crossing the SMA200 (backtesting.md).

**Risk profile: a second line, not another rating (23/12/2026, the user's wish, "Ja" to the proposal).** The user asked for a more generous recommendation with a higher risk tolerance. The rating `Opportunity` stays independent of it: otherwise the same asset would look better without any change, and the Guide journal would mix two scales. The profile decides only what fits the user (`classes.RISK_PROFILES`: risk class, potential/risk ratio, entry, results ahead). The limits are assumptions. The Guide writes `Profile fit: ...` (four fixed answers), CaSa checks what it can compute (`classes.checked_fit`: rating, class, ratio of the suggested or saved plan) and only makes it stricter; entry pattern and results date rest on the Guide. No "buy" returns. The profile never changes the loss budget: more risk tolerance means an earlier entry, not more money at risk. One line in `[strategy]` instead of a section of its own, because an older CaSa refuses unknown lines behind `[targets]`. Not recorded in `guide_journal.csv`: a new column would stop CaSa up to 0.1.39 from using the file.

**The situation has no points (23/12/2026, the user's go for step 1 after a review of the concept).** The points mixed three things: whether an event is there, how strong it is and what usually comes before it. So a clear breakout on falling volume was never named, and a reader took 9 of 10 for a grade. Now every name has conditions that hold or not, and the figures behind the name say how far. The newest event is shown: without points an order was needed, and "newest" is one a reader can check. The volume is named only with a gap and record volume; VROC5 and VMA7 show it otherwise. A fresh high is no resistance (backtesting.md, "The situation without points"). The limit is measured with the range of the evening before (a second review pointed out that a large day raised its own limit). Not built yet, for the user to decide: new names, the full life of a breakout, several situations at once, marks in the chart.

**What the situations are for (23/12/2026, the user's words).** They are a core part of CaSa and in test (beta). They let the user recognise what is happening and start no alarm. To them belong the names with and without points, the chart patterns and possibly the phases as context. Later a model may learn to recognise them from the user's verdicts, as tried with the patterns: recognition, not a forecast. The user checks a written concept with another AI first; until then nothing more is built. The gap to this aim (Activity>6 needed an upward situation) was closed on the same day, see the next entry.

**Activity>6 needs the number only (23/12/2026, the user's word: activity should trigger in general, to judge the day the user looks at the situation).** The first day with Chart Activity above 6, up or down, in every trend. Direction, situation and SMA200 filter are gone: each of them is a judgement, and that is the user's part. So the message has no direction either: the trigger ends with "look at the Situation", the last line says that the number does not tell where the price goes, and it is never marked as important (otherwise every one of them would be, because all are above 6). It comes about 6.8 instead of 2.6 times a year per asset; the defaults stay (stocks info, crypto alarm), because the user was told the number and can switch it. A pause of some days between two messages was counted (5.8 with five days) and not built: it would hide a second unusual day. The journal writes `none` as the direction and counts plain "better than the market"; an older CaSa reads the file and counts such a row as a sell alarm. The mark "important" of the other alarms no longer looks at the situation: `direction` of `analysis_details` comes from the figures alone.

**A breakout is followed to its end, and the higher low (23/12/2026, step 2, "Ja" of the user).** A price that fell back on day 11 or later had no name. "Lost" is a name of its own next to "failed": after two weeks above a level it was a breakout. "Held", not "successful": it says what the price did at the level, not that it goes on. The other direction is called "fall below support confirmed", because "support held" reads as the opposite. No name for a watch that runs out: nothing has happened. The higher low fits the user's entry (a large fall, then signs of a bottom), but it is known only days later and the counts are the same on coin-flip prices: a description.

**Strategy fit: a third question, in a small form (23/12/2026, the user's concept, "Ja" to the smaller proposal).** `Opportunity` looks at three months, the profile at a purchase today, the strategy fit at the company itself. Three steps and "Insufficient data" instead of a number: a number would claim a precision nobody measured. The request holds targets and shares in percent only, because the judgement needs the weights and not the amounts. The last verdict goes into the next request, so that it does not change with the wording of an answer; "Insufficient data" never replaces it. Target weights change only as proposals; the user's limits are never loosened. No company, weight or preference stands in the code. The comparison ETF is the user's own (line in the strategy text, else the largest target). Not for ETFs, commodities and crypto.

**The newest phase ends without clear progress, against the written rule of its test (23/12/2026, the user's "Ja").** Three tests of an earlier end failed their limits (label changes, "went on" in about half of the cases). Built all the same: the band describes, it does not forecast, and "Falling" over weeks of sideways prices is a wrong description, while "Unknown" fits a move that goes on in about half of the cases. S 12, because S 15 leaves one of the user's two charts wrong and S 10 changes its label more often. "Bottom" is never written by CaSa: only `no clear new low since`. The minimum of 20 days between the lows of a double bottom stays (one chart with 16 days is no reason to loosen it).

**Reports: the regular messages on, silent or off; `/alert` is headed "Notifications" (25/12/2026, the user's wish and "Ok").** The user wanted every message of the program to be switchable like the signals, and the place named as on a phone (looked up: iPhone Settings → Notifications; Android Settings → Notifications with "Default" or "Silent" per category). Built for the four messages that come by the schedule alone: evening summary, weekly trading result, monthly report, update note; three states as on a phone. Kept out on purpose: alarms and infos (Signals), plan alerts and date reminders (a plan or a date the user wrote is switched off by deleting it), and every message about a problem (a failed job, a damaged file, an alarm that could not be sent): a switch there would hide what the quality rules want said. The first level of `/alert` keeps its four buttons and their wording (the rule of 22/12/2026); the heading and the fifth button are the user's word. A new section `[reports]` and no word "off" in `[schedule]`: a CaSa before this change stops the start at a time that is no time, but leaves an unknown section alone (checked with v0.1.42: the section stays as written, every message comes). A wrong value counts as on (a message too many is the smaller mistake) and is named on the page without quoting the line. The setting is read when a message is due: no restart, no command to the main program. What the user asks for always answers, with its sound (`/overview`, `/update`). The monthly report got its own switch and no longer hangs on the summary. From the screening proposal of the same day (a document from outside, checked against the code and the rules): fits as the roadmap entry "Regular AI reviews"; no command `/screening_import`, `/new_asset` gets several symbols instead; still to build on the user's "Ok": several symbols in `/new_asset`, removing an asset in Telegram, a file for an AI over the whole list. Not built: an automatic handover to an AI (personal figures go to an AI only on the user's tap, and the API costs per request), a second level of list, the AI checking its own old proposals (CaSa never sees the answer of an AI app).

**`/notifications` shows states instead of questions (25/12/2026, the user's proposal and "Ja").** The first page said everything twice (a question and a button) and showed no state. Now one button per row with its state, the explanation on the page, pages in the same message, plans and dates as short lists. This replaces the rule of 22/12/2026 that the first level keeps its buttons and wording. Measured with 25 made-up plans and 25 dates: first page 48 instead of 317 characters; after a look at all five pages 1 instead of 7 messages in the chat; the page of the plans 124 instead of 5,774 characters. Left out: symbols in front of the names (words are enough and stay short on a phone), On / Silent / Off for the signals (Alarm and Info differ in content, not only in sound), a main menu item for the watchlist. "4, 1 with a problem" became "4, 1 problem": the longer one does not fit a phone. The typed commands keep the full lists: all plans at once is still useful.

**The strategy check once a month, off at first (25/12/2026, the user's "Ja").** The user looked for the screening and for its switch under Reports. Only messages that come by themselves have a switch there, so the file got a monthly run. Monthly, not weekly: a strategy for years hardly changes in a week. Default off, also for a wrong or unreadable value: the file holds shares and profit in percent, so it comes only when somebody chose it (all other messages count as on). Nothing goes to an AI by itself.

**The command is `/notifications`, `/alert` stays as a typed name (25/12/2026, the user's "Ja").** Only the heading had been renamed; the user looked for the new name in Telegram's command list. The command now has the name of its page. The buttons and the single commands (`/smart_alert`, `/event_alert`, `/plan_alert`) keep their names.

**Strategy check as a file over the whole list (25/12/2026, the user's "Ok"; shares and profit in percent: the user's "ja").** From the screening proposal: the task for the AI and the search for new assets. Not taken over: an automatic handover to an AI (the file goes out only by the user's own hand), a research list beside `assets.ini`, the AI checking its earlier proposals, a proof that proposals add value. Own rules in the task: "Everything still fits" is a good result, at most five candidates, no entry price and no price to watch (the plan alert of the Guide does that), CaSa's signals and company figures named as untested or without an edge. Plans and dates are left out: the user agreed to shares and profit in percent, and the check is about years. One asset per turn of the main loop, because 50 assets take four to five minutes and alarms must not wait; not saved over a restart, since a new tap is enough.

**No usage statistics (25/12/2026).** The user's text about a voluntary count was not written: CaSa counts nothing, so it would have been untrue. The user: CaSa goes on counting nothing; perhaps later, with more users. It would then need the rule "No telemetry", `PRIVACY.md` and the FAQ changed first.

**Several assets in one line, and removing one (25/12/2026, the user's "Ok").** Instead of `/screening_import` of the screening proposal. The line without a kind is the list, because `/new_asset stock SAP.DE SAP` already means a symbol and its name; with the kind a comma makes the list. Everything is checked before one question for all: a wrong symbol would only show at night. The recommended number (30 stocks) is named, not enforced, as before. Removing: a held asset is refused, since its loss limit would silently stop; plans, dates and targets are named and stay (CaSa deletes no entry by itself); the last asset stays, since CaSa does not start without one. The line is deleted, not hidden with `#`: a hidden symbol cannot be added again. Symbols with `=` are refused: `assets.ini` splits a line at the first `=`.

**Several signals of one asset in one message, the loss limit alone (25/12/2026, the user's "Ja" after an outside review).** Only the signals of the same analysis: a time window would hold alarms back and need rules for restarts. Not taken over: a common rating (several signals describe the same move), a reference to or an edit of an earlier message (an edit does not ring), sending each asset at once (the share of the portfolio needs the values of the whole run). The loss limit is the user's own limit and must not stand between signals that say "worth a look".

**A stop at any moment neither doubles nor loses a message (25/12/2026, the user's "Ja").** The message file says what it is about, and the mark follows it, so the next start can tell what is on its way. Marking before the message lost reminders, marking after it doubled alarms. One gap stays, because Telegram has no way to ask whether a message arrived: it comes again and says so ("you may have it already"), better twice than never. Also left: an answer of Telegram that is lost by a timeout while CaSa runs (`_with_retry` repeats the message), and a text above 4,096 characters whose first part arrived. When an alarm is decided did not change.

**The loss limit is made up for, other alarms not yet (26/12/2026, the user's order).** The condition needs the day before, so a day without an analysis lost the alarm for good; the same happened when the data check blocked it (it counted as known). Now each position
remembers its last successful check. The closes since then are tested with the units held on each day and the same condition; a trade alone never crosses it. Recovered days need the limit of then and that of today: when a limit was changed is not known. The check
counts only when its alarm was handed over. Not covered: a fall within a day that recovers before the close; the exact day when it lies more than 7 days back. A stock without prices on up to two working days in a row counts as a holiday
(`LOSS_HOLIDAYS`), so a real gap of that length is not named. The other alarm types: the user decides next.

**An alarm counts as sent when Telegram has confirmed it (25/12/2026, the user's "Ja").** Found by reading the code: `func.filter` marks an alarm as known when it is decided, `save_sent` writes that to `sent_alarms.json`, the message waits in the memory of the bot while Telegram cannot be reached, and a stop drops it ("dropped (CaSa stops)"). The loss limit fires only on the day of the crossing, so it never came again. Chosen: the message itself is kept (a file per message in `data/outbox`, removed by the bot after Telegram's answer) instead of marking the alarm later - with a later mark the next hourly run would decide the same alarm again, and a loss limit of yesterday could not be decided again at all. Sent at least once: a stop between Telegram's answer and the removal of the file sends it twice, which is the better mistake. Kept 7 days, then one note; the other kept messages (summaries) keep their 24 hours and are dropped at a stop as before. The stop of a plan had the same gap in a smaller form (status "ended" first, the message seconds later): its short form is prepared before. Not changed: when an alarm is decided, any limit or weight (the user: no changes to the alarm logic). Left open and told to the user: a CaSa that does not run at all on the day of the crossing never reports the loss limit - closing that would change the rule of the alarm. `version_history.csv` is a file of its own because an older CaSa pauses a journal with unknown columns.

**Guide (File) reviews the portfolio (25/12/2026, the user's word after the first real answer).** `FILE_STRATEGY`: actual shares and targets in separate sentences, what the company doubles, whether it could take over a target, then exactly one result: "Keep the targets" or "Possible change of the targets" with a sum of 100 %. Limits: at most the weight of the largest single-stock target, no change with "Limited", "Poor" or "Insufficient data", no reason from the latest price move. Same data as before. From the same answer: "Limited" means no 5-year plan (it said "yes, as a small position"), at most three tables. The API request is unchanged.

**The same plan rule for Guide (API) (25/12/2026, the user's "Ja" after a clean-up review).** The rule below stood only in `FILE_CHANGES`; the paid request still said "check it myself", "so that I ask again then" and "the risks outweigh the setup". The sentences now stand once in `AI_API_TASKS`; the file keeps its own wording only where CaSa does not read the answer (the ratio). Not compared with real answers (cost).

**The plan alert does the watching, never the user (25/12/2026, the user's word; replaces the rule of 0.1.43b2).** 0.1.43b2 gave no block below 1:1 and told the user to watch the level: a wrong reading of "no separate watch plan". Now `FILE_CHANGES` asks for a block whenever a level can be watched (`break-above` or buy-zone, stop below a confirmed low); ratio, risk class and open conditions are a hint before it ("No purchase yet:"). The day to check again is the last line of the dates block. With the same change: three named tables, chance and feasibility in the first sentence, phase with its day, alternatives outside the list, four answers for a holding. The article is a selection of about 1,800 to 2,000 words (the second real answer had 3,300; 900 to 1,300, proposed from outside, would cost the outlook, the plan calculation or the portfolio review). Passages that said the same twice were cut, so the task kept its length. Guide (API) keeps its rules; only the data line of the growth names the fiscal year (`year_end`, old cache entries are loaded again once).

**Profit estimates: two tables of Yahoo (25/12/2026).** `epsTrend` (with the change in 90 days) held the finished year under the new one after the results of 09/12; `earningsEstimate` was right. More than 3 % apart (`ESTIMATE_DIFFERS`): the latter counts, without a change. Found by the AI answer, checked at Yahoo.

**Situations name the opportunity or the risk (24/12/2026, the user's word; replaces the entry below).** The user found the entries too short and too technical: a beginner should see within seconds why a situation can matter. So each entry of `situations.md` asks "What opportunity could arise?", "What risk could arise?" or, for names without a direction, "Why is it interesting?", then what would strengthen the view and what speaks against it (the typical mistake stands there). Limits: only "could" and "may", no advice to buy or sell, and the last folded block of every entry says whether it was tested for gains and with what result. Rules, meaning of 60% and results stand in the two folded blocks. This holds for the page only: in messages and in the Guide request a situation stays a description, no chance, no signal. Texts: `TEXT` in `draw_situations.py`; the limits of the program are tied to the page by a test.

**Situations say how to read them, without "opportunity" and "risk" (24/12/2026, the user's proposal, "Ja" to the changed form).** Each entry of `situations.md` has the reading, what may be behind it, what would support it and what would speak against it (`READ` in `draw_situations.py`). The proposed words "Potential opportunity" and "Increased downside risk" were replaced by what the picture shows ("Early sign of recovery"): no situation had an edge. The note on the backtest stands once at the top. The phases have no "behind it"; No. 31 has none of it.

**Names of the situations are sorted by direction, not as chances (23/12/2026).** The user asked for "positive and negative chances" in the docs; the list says "points up: good for the price so far", "points down" and "still open", because no name had an edge in the tests.

**Phone limits for messages (23/12/2026, the user's wish).** 36 characters for fixed-width lines, from the user's screenshot of a real message (35 characters fit with room to spare). Pictures keep all columns; the print grew and the daily P&L became narrower instead. A longer transactions name is cut, not the figures.

**Situations: numbers, early stages, one line with the phase (23/12/2026, the user's design).** A number is a name that can be looked up, so it never changes. The percentage is the part of the way (or of the days) that is done; what is missing stands behind it, because a price and a number of days are different things. It is shown after three days in a row and stays down to 40 %, so it does not flicker. No early stage where too few were completed (11, 12) or where the thing happens on one day. The phase is always added: a breakout in a falling phase is something else than one in a rising phase.

**Short at the top, details in the folded part (23/12/2026, the user's word after b9).** The top line is number and name only; the block "Situation" (`func.situation_details`) holds figures, first day, one sentence on the meaning, phase, the others of the day ("Also") and the pattern. A sentence "nothing found" told the reader nothing, so it is gone. The Guide request still gets the long line (`situation_text`). Above 3,500 visible characters the block drops the sentences (`DETAILS_MAX`), because a message over 4,096 loses its formatting.

**One situation in the message, all in the file (same day).** Telegram shows the first of a fixed order (newest event, return to an old zone, most complete early stage, narrow range) plus the phase; a list of five would ask the reader to weigh them. `situations.csv` keeps everything per finished day, on the device only. "begin" is known only afterwards, so an evaluation counts from "recognised". Higher high and lower low are stored as marks without a number: they are for the later look at the structure of a trend, not for the message.

**A description needs no edge (the user's words, same day).** A situation may be named because it helps to understand what happened. Whether it is fit as a signal is a separate question with its own test; none of them starts an alarm.

**The old phase stays until the new one fulfils its rule (same day, the user's rule after 36 charts).** Exception on the user's word: a steep rise after a pause is one rise at once. The band still changes afterwards a little more often than the limit I had set (6.1 instead of at most 5.6 % of the days); built all the same, because it describes and the user judged 9 of the last 10 charts right. Not to be fitted further to single charts.

**Phases: version 6 replaces the rules, "unknown" and the early stages of a phase are gone (24/12/2026, the user's "Ja, einbauen").** On 15 real charts kept for one final test the new method named the whole order on 9, the old one on 4 (backtesting.md, "Phase band, version 6"). It replaces the two entries above ("ends without clear progress", "the old phase stays"). Consequences: every day has one of three names, so the band has no "? Unknown" and no "Sideways?"; No. 23 to 25 have no percentage (there is no 25-day rule any more whose part could be done); No. 31 is reserved, not given again, because older rows of `situations.csv` hold it. The phases are worked out in the currency of the exchange: the daily range is rounded in fixed steps, and a new exchange rate could have moved the phases of old days. The 1-year chart shows them for its last 100 days, the length the method was tested on. Known and accepted: the newest phase can turn over, a short high peak is missed, tiny changes of the prices can move a border. No further tuning of its settings: the grid was flat.

**The folded part explains groups, not lines (24/12/2026, the user's design after a proposal from outside).** One description per line (21/12/2026) meant about 480 words, a third of them repeats: value and rating stand in the table, "No points for Chart Activity" came up to five times. Now each text answers what has happened and what it means. Kept against the proposal: only sentences a fixed rule supports (no "the recovery has not yet established an uptrend"), "suggest a low risk of bankruptcy" instead of "financially strong", the number of a situation written as at the top. The aim was 170 to 250 words; real messages have about 335 because accuracy goes first (both a trend line and the price itself, an average is not today, 200 days against the phase). The colour is explained only where it surprises.

**Pictures of the docs in two designs (24/12/2026, the user's order with a package of 58 pictures).** `<picture>` with `prefers-color-scheme`; the light version is the `<img>`, so a reader without a preference and every old viewer gets it. Old addresses stay: the dark versions are in `docs/dark/`, only five pictures that were dark first have their light version in `docs/light/`. With less motion two still pictures come first, because the browser takes the first source that fits. The Markdown of the package was not copied (older than ours), only its ideas for wording: a text next to a picture must be true in both designs ("solid line" instead of "black line"). 35 of the pictures are drawn by our own scripts in both designs (`themes.py`), so a changed rule changes both. Known limits: about 14 MB more in the repository; the Telegram, Windows and Imager pictures are recoloured examples, no recordings; CaSa's own charts in Telegram are always light. Links to a picture and the raw file open one version only.

**A risk class above the limit is a hint, no reason against a plan alert (24/12/2026, the user's word).** A plan only watches prices, it buys nothing. So the Guide gives the block as usual, says once that the class is above the limit and begins the note with "Risk above your limit.". Unchanged: `checked_fit` (the line "For your profile"), the loss budget, and no plan without reliable levels or a defensible stop. No profile or limit of the user is loosened. A separate watch plan (`/watch`) was discussed and declined by the user the same day.

**Guide (File) answers as an article, Guide (API) stays as it is (24/12/2026, the user's concept, "Ja, zuerst nur für Guide (File) bauen").** Three reading depths: what my strategy foresees, the upper part of one minute, the article. It replaces the short answer with "Details" and "Appendix" (14/12/2026 and 20/12/2026); the blocks to copy stand at the top now. Changed against the concept, with the user's yes: (1) "Your strategy foresees: ..." with fixed answers instead of "Recommendation: ...": the Guide judges, the user's rules say what follows (decision of 21/12/2026), and a sale needs a rule that is met. (2) No "strong" or "cheap" as a mark: the figures say with what they are compared. (3) No watch alarm: "No plan:" names the level to watch yourself. (4) The API answer stays short, because Telegram allows 4096 characters a message and every word is paid; it follows only when the user likes the file. The rules are not copied: the file task is the API task with named passages replaced, so a later change of a rule reaches both. New in the file: the ratio of a suggested plan is calculated in the answer (CaSa does not read it), and rules for follow-up questions.

**`/screening` in the command menu, below `/analyse` (25/12/2026, the user's wish and order).** The evening table could not be seen again: `/overview` holds only the own positions. A sixth entry in the menu and not a button below Portfolio, because the table shows all tracked assets. One tap, no choice, nothing loaded. Unlike the evening summary it shows the stocks at the weekend too, so both times stand below the picture and, when they differ, in it. Investment Risk and Company replace the bar, which only repeated the number beside it (the user's wish and "Ja", the same day); the change of the day stays, because the table is sorted by it. No total score: the figures had no edge in the backtests. The AI file is a button and not attached every time: it loads all prices and takes minutes. Filters, sorting, a search for new investments and the way to the watchlist are only prepared. For a search the reasons against screeners written above (scope, limits of Yahoo, signals without an edge) still have to be answered before it is built.

**No rank and no green first row in the Daily Screening (25/12/2026, the user's word).** Both made the order of one day look like a list of the best. The order stays.

**Daily Screening by sector, no strategy overview (25/12/2026, the user's word).** A picture with share, target and difference by sector stood behind a button in 0.1.43b13. The user looked at it on the phone: not relevant to them, only the grouping is wanted. Removed with its code, not hidden: code without a use has to be tested and kept. Not to offer again; the daily P&L already shows share and target. (Back in a simpler form on the user's order the same day, last entry.) The groups have a fixed order (sectors by name, then ETFs, commodities, crypto), so an asset is found at the same place every day; the change of the day sorts inside a group. Everything else of the table stays.

**Few words below a table (25/12/2026, the user's word).** Below `/screening` stood up to eight lines: outdated, old prices, missing assets, two times, a legend. Now an asset without a result has a row of dashes, and the text holds the time and one line per column with the real scale. An old price is a dash too: without a message it would look like a price of today. An overdue analysis is seen at the time and in `/status`.

**Screening and strategy: names and places of the AI buttons (25/12/2026, a review by ChatGPT, checked, "Ja" to five points).** Taken over: the button below `/screening` has a name of its own (Screening Guide), "Develop" instead of
"Define", checking and developing a strategy no longer stand next to each other (Edit strategy), a page of its own without a strategy, no Done. Not taken over: an overview with target, share and difference (removed on the user's word the
same day); a summary with horizon and approach (CaSa has only free text and would have to guess); "which assets fit your strategy best" in the screening (reads like a list to buy); a remembered language and an introduction shown only once
(both are on one page and cost one tap together, and the question protects from an accidental paid Guide); Record transaction in the menu (it is under Transactions).

**Everything about the strategy on one page, with a picture (25/12/2026, the user's order).** `/strategy` opens with target, share now and difference. This takes back two older points: the picture that was removed on the user's word, and
Develop new strategy behind Edit strategy. The picture is simpler than the old one (no sector, no risk, no company); no green or red, because a share above its target is no order to sell. Checking, editing and developing stand next to
each other again: the names and the text of the page now say what each does, and it saves a tap. Text, risk profile and targets share one page, so no two buttons lead to the same thing. Develop starts afresh: the AI does not ask what to
keep and compares with the old strategy only at the end, before the user agrees. The old one stays in force until Save. The shares come from the last daily analysis (`cl.last_values`), because the bot must not load prices for a page.

**Screening Guide by what matters, Strategy check goes on together (25/12/2026, the user's order, compared before it was taken over).** Six invented cases, the same model, answers rated blind by two raters each; the limits were written down
before. Screening, four cases: 4.38 instead of 4.04 of 5 points, 10 % fewer words, no more faults. Strategy check, two cases with the talk that follows: the first answer is as good as before (4.24 and 4.18) and not longer, the whole
talk better (4.53 instead of 3.86), because the old task knew no `/strategy` message and rewrote rules that should stay. Known weakness: with a sound strategy the new task advises to improve the rules rather than simply to keep it; the
old one proposed such additions too. Two earlier rounds did not count, because the helper agents knew the wish. Small test: it shows no gain for other models or for returns.

**`/status` as system check (25/12/2026, the user's order).** One set of rules: the readers of the start collect their errors in a list for `/status` instead of a second check that could drift apart. A fourth group **Operation** was added to the
three the user named, because analyses, night data, jobs and the computer are neither settings nor services. A service that does not answer counts as an issue but stands last, with "Nothing to do". Figures (disk, memory, log counts) are
folded: they need a judgement only when a limit is crossed. The next runs and the number of watched assets were removed on the same day (the user): they do not say whether CaSa works. Not built: a check for misspelled names of settings (an old section left in the file is allowed, so it would raise false alarms), and a paid test question to Claude.
