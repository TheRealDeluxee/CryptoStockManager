# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md)
(why), [backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet
vs. Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names,
amounts): the repo is public. Last update: 21/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus: clean data (data-quality stages 3 and 4 open), a Guide a beginner understands, honest backtests
  (count every trial, random test of the best), features in test behind config.ini `[beta]`.

## 2. Current state

- **Newest stable release: 0.1.37** (21/12/2026, tag `v0.1.37`): 0.1.36 plus the update button for beta tags.
  **Newest beta: 0.1.38b4** (tag `beta-0.1.38b4`, `main` is at it; b4: splits in plans and journals, Guide
  source links, backtest overlap). Before it 0.1.38b3 (b3: "E" = average buy price in the chart
  legend). Before it 0.1.38b2: the Guide, chart and journal work
  (0.1.38b1) and a shorter end of `/analyse` and the plan alerts (b2: price levels only for a plan, the
  general risk lines folded; the reason: the chart already shows resistance, support and the average cost).
- **0.1.36** (21/12/2026, tag `v0.1.36`): only the update channel for beta versions
  (`[beta] betaupdates = yes`, tags `beta-0.1.37b1`; decisions.md "Beta and stable versions"). Not seen on
  the Pi: an update to a beta tag.
- **New in 0.1.35:** the phase band flatter with thin lines between the phases, the Bollinger Bands as thin
  lines (`func.draw_phases`, `func.plot_and_save`). Seen on one rendered chart, not in Telegram.
- **New in 0.1.34** (two more reviews of a message, the user's "Ja"): the score no
  longer counts heavy volume next to a neutral price as a rise (`func.tech_analyse2/3`), `>99%` instead of
  `>100%`, "Price score" renamed to "Chart score" (the user's yes), no word behind it but a sentence "Raises the score: …", a new trigger text of Score>8,
  the market paragraph with its time spans, relative company sentences (`func.quality`), docs and CHANGELOG
  "Unreleased". Reasons: decisions.md "The score: volume needs a direction". The backtest of the correction
  (`backtests/volume_correction.py`) changed no decision (backtesting.md "Tests so far", 21/12/2026).
- **New in 0.1.33** (a third review): the trigger
  of Score>8 in words, a word behind the price score (weak, medium, strong), one sentence when trend and score
  clash, "not available yet" without a rank; readme introduction, a quick start in installation.md, alerts.md
  and features.md made exact. Reasons: decisions.md "One score in the message, with a word".
- **New in 0.1.32:** the layout of the messages
  with one headline per paragraph (Trend, Price score, Market, Company, at the end "Risk"; price score and
  investment risk side by side), the stop message of a held asset without "sell", texts after a second review
  (backtest.md, faq.md, features.md), the new `docs/glossary.md` and "A typical day with CaSa" in the readme.
  Not seen in Telegram.
- **On the Pi: 0.1.36** is the last version seen there (the user's start message of 21/12/2026). What the
  versions 0.1.26 to 0.1.38b3 changed was not looked at on the Pi one by one; status.md lists it as not seen.
- **The tags before 0.1.29 are gone from GitHub:** the history was rewritten on 20/12/2026 to remove two old
  pictures, so all old commit ids are gone. The backup bundle is in `backup/` (private); the Pi image is under
  the release `pi-image-2`. Details in status.md.
- **All 767 tests pass** in the `.venv` (20/12/2026, about 1 minute).
- **Seen in Telegram:** the demo alarm. **Not seen yet:** the phase band with `phases = yes`, the move of
  `[patterns]` to `[beta]` on the Pi, the short update link, the new wording of the messages.
- **Not looked at on GitHub in a browser:** `docs/alerts.md` and `docs/configuration.md` with their folded
  blocks (the HTML from GitHub's API was checked: 16 folded blocks, none as raw text).

## 3. Files involved

- 0.1.26: `phases.py`, `func.py` (`draw_phases`, `PHASE_STYLES`, `beta_phases`), `classes.py` (`BETA_COMMENTS`,
  `beta_section`, `read_beta`, `update_config`), `main.py` (`read_beta` at the start, `changes_link`).
- 0.1.27: `main.py` (`guarded`), `telegram_bot.py` (`bootstrap_retries=-1`).
- 0.1.28: `main.py` (`demo_alarm`), `telegram_bot.py` (`_cmd_demo`, `_cb_demo`), `backtests/common.py`
  (`overlap_t`, `needed_excess`), `docs/backtest.md`.
- 0.1.29: `main.py` and `casa-update` (`git fetch --tags --force`), `.gitignore`.
- 0.1.30: `func.py` (`draw_phases` shortens texts), `backtests/risk_warnings.py`.
- 0.1.33: `func.py` (`SCORE8_TRIGGER`, `analysis_details`: the word, the clash sentence), `main.py`
  (`DEMO_TRIGGERS`), readme, `docs/installation.md`, `alerts.md`, `features.md`, `glossary.md`.
- 0.1.32: `func.py` (`analysis_details` with `risk`, the headlines), `main.py` (`_daily_analysis`,
  `glance_html`, `_plan_stop`), `docs/glossary.md`, `faq.md`, `backtest.md`, `features.md`, `alerts.md`,
  `commands.md`, `configuration.md`, readme, `tests/test_analysis.py`, `test_plans.py`, `test_ai_risk.py`.
- 0.1.31: `func.py` (`signal_word`), `docs/faq.md`, `docs/alerts.md`, `configuration.md`, `features.md`,
  `commands.md`, readme.
- Tests (private): `tests/test_phases.py`, `test_guarded_jobs.py`, `test_backtest_overlap.py`,
  `test_pattern_labels.py`, `test_update.py`.

## 4. What changed

All released on 20/12/2026; the full lists are in `CHANGELOG.md`.

- **0.1.25:** findings of the external review (H1, H2, M1, M4, M5, M8, N2).
- **0.1.26:** config.ini `[beta]` with `patterntraining` (moved from `[patterns] helptrainingpattern` with its
  value, config.ini.bak) and `phases`, both `no`; the phase band above daily charts; update messages with the
  link "What's new in 0.1.x"; `docs/comparison.md` regraded.
- **0.1.27:** scheduled jobs guarded; the bot retries its first connection.
- **0.1.28:** demo alarm (Settings -> Demo, `/demo`); backtesting.md "Limits of the method"; the article
  `docs/backtest.md`.
- **0.1.29:** history rewritten (see point 2); the update also takes a moved tag; readme with a short animation
  of an alert.
- **0.1.30:** phase band texts no longer overlap in the 1-year chart; the risk test of the warnings (failed).
- **0.1.31:** neutral wording of the messages ("worth a look" / "review your position" instead of "potential
  buy/sell", plan titles "Sell zone reached" and "Ended before buying"; decisions.md); `docs/faq.md`; "In
  short", examples and `<details>` in the docs; terms explained at first use.
- **0.1.32 and 0.1.33:** see point 2; the reasons are in decisions.md ("Layout of the messages", "Wording", "One score in the message").

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **CRLF files** (`main.py`, `telegram_bot.py`, `CHANGELOG.md`, `readme.md`, `status.md`): patch with
  `newline=''`, check the endings with `file`.
- **Running CaSa on the PC while the Pi runs** gives Telegram "Conflict"; use `/pause` on the Pi first.
- **The Pi takes releases, not pushes:** the update button and `casa-update` take the newest tag, never `main`.
- **A moved tag stops the update** on installed versions ("would clobber existing tag"): delete old tags
  instead of moving them (the update fetches with `--force` only since 0.1.29).
- **Private details in the docs:** check the added lines for holdings before every commit.
- **A flat test series for the phases** still had a daily range from the test's highs and lows: a test without a
  range needs high = low = price.
- **Ideas without an edge** (backtesting.md): do not offer them as signals. The warnings as risk information
  were tested on 20/12 and failed (`backtests/risk_warnings.py`): do not offer it again with another horizon or
  threshold.
- **The project review of 20/12** (private: `_archiv/Projektpruefung_2026-12-20.md`): stop searching a return
  edge; judge alarms by risk information, rarity and plan discipline (rarity and plan discipline are untested).

- **A comparison that leaves out days because a signal follows them** (backtest, 21/12/2026): it uses the
  future. It passed the check on synthetic prices (signals by chance) and gave nonsense on real events (a
  signal is caused by the move). After a change of the measurement always judge the real alarms again before
  believing the synthetic check.
- **A higher word limit for the Guide** made the answers longer (13/12/2026, a test reminds of it): keep 350.

## 6. Next step

**State of 21/12/2026, afternoon - released as beta 0.1.38b4, 807 tests pass:**
stock splits in plans and both journals; the backtest release with the overlap (the market comparison was
tried and taken back, see point 5 and backtesting.md); the Guide's source links and four sentences of its task
(untested with a real answer - ask before a paid call); a new `docs/casa_typical_day.gif` from the user (186
frames, 21.5 s, with a Guide scene) and its description in the readme; the open findings of the re-check in
status.md. The user's order of the remaining points: GitHub protection (asked, no answer yet), tests into a
private repository, handover.md shorter.

Waiting for the user - ask, do not assume:

- Guide, steps 1 to 3 are built and not committed (the user: "noch nicht committen"): editorial rules,
  follow-up, plan protection, and on 21/12/2026 the opportunity rating, the price condition, potential and
  ratio from CaSa, the alert of a Guide button, the journal method 2 (decisions.md "Guide: an opportunity
  rating instead of decision words", status.md). The user checks the two request files for one asset (built
  without an API call by a script in the scratchpad, in a copy of the data) and then decides on two paid
  answers (about 1.4 USD each with Opus, 0.3 USD with Sonnet): ask before any API call. Open after that: read
  the real answers for the rating line, neutral wording and length.
- First two real Guide answers with the new request (21/12/2026, Sonnet, one stock, initial and an invented
  follow-up, in a private copy; 0.30 and 0.33 USD, 47 and 55 s, 9 searches each; files in the private
  `data/guide_preview/`). Worked: the line "Opportunity:" was read both times, no buy/hold advice, the follow-up
  named the alert it was opened from and gave "Plan change: old -> new", plan and event blocks were parsed.
  Weak, not fixed yet: sources only as a name in brackets (the `sources` list of the usage stayed empty); "I
  check it myself" (the model copies the first person of the request); `breaks-if = growth below 0` next to
  "below about 20%" in the text; angle brackets around an explained term reached the message; 646 and 841 words;
  terms without explanation (Altman Z'', net revenue retention); the two runs differed on facts (insider sales,
  reaction after the results, macro dates offered to save in one run and called unchecked in the other). No fact
  was checked against the web by hand. The user decides what to change before an Opus comparison.
- Beta 0.1.38b1 is released (21/12/2026, `main` is at it): the Guide, chart, layout and journal work. It was
  0.1.37b1 first: the update button of 0.1.36 refused the beta tag (a check in `update_casa` that was not
  read before the release - read a path to its end before saying it is free), so the stable 0.1.37 carries
  the fix and the beta got the next number. The user's Pi: 0.1.36 with `betaupdates = yes`; the way
  0.1.36 -> 0.1.37 -> beta 0.1.38b1 by the button was not seen yet.
  The stable 0.1.37 follows on "Yes, 0.1.37" (then also "Latest Version" in the readme).
- The user wants the first two real answers with Sonnet (initial and follow-up for one asset), after checking
  the request files; an Opus comparison only after that. The Guide runs with the model of config.ini: tell the
  user how the model is chosen for these two calls before starting them.
- Chart (21/12/2026, the user's design after two previews): the price line of an own position is red below
  the buy price and black above it, the coloured area is gone (`func.split_at_level`, `func.plot_and_save`: both
  the line "Price" on ax1 and "Deviation (%)" on ax2 are drawn in two parts); the EMA lines are more
  transparent (alpha 0.55), the line at the buy price and the vertical date lines are gone. Seen on one rendered chart, not
  in Telegram; not committed.
- Not committed, after 0.1.35: the new message layout (21/12/2026: table visible, one description per line
  folded, decisions.md "Layout of the messages: the table visible") and the result of the volume backtest.
  Look at it in Telegram before a release: the links and the folded part were only checked as text.
- Open from the review of a message: the Lynch type "turnaround" for a fast grower with losses
  (`func.lynch_type` checks the loss before the growth); line 4 counts a level with its volume like a
  direction (a change of the score: rule in backtesting.md first).


- The backtest of the volume correction is done (21/12/2026, backtesting.md "Tests so far"): no decision
  changed, Score>8 about 12 % fewer signals. Result written, not committed.
- Asked, not answered: fold the paragraphs of automatic alarms; a
  test of the score groups 1-3, 4-6, 9-10 (rules first; a return edge is unlikely, the risk per group is the
  question); the rest of the test clean-up (done 20/12/2026: the test that failed from 26/12/2026,
  the shared Yahoo info, `/status` without this computer's disk and packages, two empty lines, a tighter
  portfolio check; not done: the tests on the wording of the AI prompt, weak chart tests, possible duplicates).

0. After the update to 0.1.35: look at a real `/analyse` and a plan
   alert in Telegram (the new headlines, the line with both scores). The demo animation in the readme and
   `docs/telegram_message.png` still show the old layout.
1. The Pi takes 0.1.35 with `/update`; check that config.ini there has `[beta] patterntraining = yes` (moved)
   and that config.ini.bak exists.
2. Switch on `phases = yes` on the Pi and look at real alarm and `/analyse` charts in Telegram.
3. Look at `docs/alerts.md` and `docs/configuration.md` on GitHub once in a browser.
4. The point of the project review the user chooses (status.md "Open points").
5. The beta mark for the chart patterns (chart tag and the "Pattern:" line) is still open.
6. Still open from before: data-quality stages 3 and 4, a blind comparison of old and new Guide answers (about
   1 USD, only on the user's go), the risk/return picture of the portfolio, new screenshots for the docs.
