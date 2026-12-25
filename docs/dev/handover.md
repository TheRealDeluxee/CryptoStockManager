# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short - about one
screen each at most; history belongs in `CHANGELOG.md`, not here). The details stay in the other files:
[status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md) (why),
[backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet vs.
Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names, amounts):
the repo is public. Last update: 25/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus: clean data (data-quality stages 3 and 4 open), a Guide a beginner understands, honest backtests
  (count every trial, random test of the best), features in test behind config.ini `[beta]`.
- Since 22/12/2026 also: the pages on GitHub (documentation, privacy, security, sponsor page) for beginners.

## 2. Current state

- **Independent check of an alarm study from outside (25/12/2026, a package the user brought; nothing in the program changed, nothing
  committed):** the study looked at 503bbae (beta 0.1.43b3). Its first finding, an alarm lost by a send error or a restart, is real there and
  closed since b4 (the outbox): the same scratch test fails on 503bbae and passes on `main`. The mark before the check for old prices is harmless
  (the block ends only with a new day, which is another value). Two small leftovers were reproduced and fixed on the user's "Ja" (on `main`,
  in beta 0.1.43b7; status.md, first entry): the second of two alarms of an asset was never sent when chart and text of the first
  failed (`plot_send`); a stop in the middle of sending brought the first alarms twice (`save_sent(pending)`). No kept, dropped or blocked message in the logs of the PC and
  the Pi (a few days only). The study's figures were recounted (its `replay.py`, `shadow.py` and an own count): they hold. Claude's verdict: the
  "quarter echo" rule (a notice 58 to 65 trading days after a large opening gap) is an imprecise earnings calendar: about two thirds of the
  notices followed by a new gap hit, the others hit less often than the comparison; nine tenths of its "fewer false notices" are simply fewer
  notices. Not as an alarm and not worth a silent log; the known results date (`next_earnings_date`) is the better source. The four company
  limits as a filter: worse than no filter, discard. One message per stock and evening: a change of the look only, on the user's word.
- **Beta 0.1.43b7 is out (tag `beta-0.1.43b7`, 25/12/2026):** fixes only. A failed asset is named once a day instead of after every run; no
  Python error in the chat; the second of two alarms of an asset is no longer lost; no double alarm after a stop while sending (status.md,
  first entries). Not seen in the real Telegram or on the Pi.
- **Beta 0.1.43b6 is out (25/12/2026):** strategy check once a month under Reports (default off), `/notifications` instead of `/alert`, a clear
  text for a new listing with fewer than 26 trading days (status.md, first entries). Not seen in the real Telegram yet: the page of the strategy
  check with its language row, the monthly file (first possible run: 01/01/2027, when it is switched on).
- **Beta 0.1.43b5 is out (25/12/2026):** Reports, several assets in one line, Remove asset, Strategy check (File), the corrected comparison text of the Guide.
  Before a stable version still to do: `pip-audit`, the count in the files of the Pi, a look at the new pages in the real Telegram.
- **Strategy check (File) and the corrected comparison text of the Guide (25/12/2026): built, tested, on `main`** (status.md, first entries). With it all
  four builds of the "Ok" of 25/12/2026 are done. Usage statistics: the user wants none for now (decisions.md).
- **Several assets in one line and Remove asset (25/12/2026, the user's "Ok"; built, tested, in beta 0.1.43b5):** status.md, first entry.
- **Reports (25/12/2026, the user's "Ok"; built, tested, in beta 0.1.43b5):** `/alert` is headed "Notifications", its fifth button **Reports** sets the
  evening summary, the weekly trading result, the monthly report and the update note to On, Silent or Off (`config.ini [reports]`, all on; read when
  a message is due). Alarms, plan alerts, date reminders and messages about a problem are not part of it. Details: status.md (first entry),
  decisions.md, architecture.md.
- **An alarm counts as sent when Telegram has confirmed it (25/12/2026, the user's "Ja"; in beta 0.1.43b4, the Pi gets it with "Update now").** The gap: an alarm is marked
  as known when it is decided, its message waited in the memory of the bot while Telegram could not be reached, and a stop of CaSa dropped it; the loss
  limit fires only on the day of the crossing, so it never came again. Now alarms, infos, plan alerts, date reminders and the 5-year view are sent with
  `durable=True`: a file per message in `data/outbox`, removed by the bot after Telegram's answer, loaded at the next start, tried for 7 days, then one
  note. Also: an alarm without its chart goes out as text; the stop of a plan prepares its short message before the plan is marked as ended and is
  tried again in an hour when `planalert.ini` cannot be written; a refused alarm is named in a short note, and an alarm that met another Telegram error (too many requests, the bot blocked) is kept and tried again. New file `data/version_history.csv` (one
  line per change of the version). Details: architecture.md ("Outbox"), decisions.md (first entry of 25/12/2026). Alarm logic, limits and weights are
  untouched. Tests: `tests/test_outbox.py` (59) and one in `test_robust_files.py`; all 59 fail on the code before the change (many only because the
  function is missing there; the one that looks at the chat alone fails with "dropped (CaSa stops)"); the whole suite passes (1,320).
  **Left open, told to the user:** a CaSa that does not run at all on the day the loss limit is crossed never reports it (closing that would change the
  alarm's rule); a stop between Telegram's answer and the removal of the file sends a message twice; a "Back to stable" to a version without the
  outbox leaves waiting messages until a newer version runs again (given up after 7 days, with a note).
- **Backtest of the phases (25/12/2026, the user's question; nothing in the program changed):** the phase, a change of it and its age add
  nothing to an alarm, a chart pattern or a situation (backtesting.md, "Tests so far" and the section in "Planned"; status.md, first entry). The report for
  the user is `backtests/results/phase_signals/Bericht_Phasen_Backtest.html` (private). The user's wording of the result: "in the backtest no reliable
  improvement of the alert quality could be shown by taking the phase into account". On the user's word the glossary ("Phases (beta)") got two answers
  with the figures of the test (status.md, second entry); `backtest.md`, `comparison.md`, `roadmap.md` and the changelog follow. Alarms, limits and
  weights stay as they are; `holdout` stays closed (the user, 25/12/2026).
- **Guide (File) as an article (24/12/2026):** `file_task`, `FILE_FORM` in `main.py`; docs in `commands.md`. In beta 0.1.43b1. Next: the user tries it in the AI app; then decide about Guide (API).
- **Light and dark pictures (24/12/2026):** all 58 pictures of the docs, `docs/dark/`, `docs/light/`, tools `themes.py` and `check_themes.py`, test `test_doc_themes.py`. On GitHub, no new version; look at GitHub in both modes, also with a GitHub theme that differs from the system.
- **Guide: a risk class above the limit is only a hint (24/12/2026):** `AI_API_TASKS` and `PROFILE_TASK` in `main.py`. On GitHub, goes into the next version; not tried with a real answer (paid, ask first).
- **After the second real answer (25/12/2026):** the plan block is back as the normal case, the article has about 2,000 words, four answers for a holding (status.md). In beta 0.1.43b3. Next: a real answer from the user for a holding.
- **After the first real answer of Guide (File) (25/12/2026):** portfolio review, "No plan:" below 1:1, estimates of the finished year (status.md, first entry). In beta 0.1.43b2. Next: the user reads a new answer.
- **Situations page (24/12/2026):** all 31 entries rewritten with opportunity or risk, rules and tests folded (decisions.md). On GitHub.
- **Learning along the way (24/12/2026, the user's wish):** own part in the readme and `features.md`, a question in the FAQ. On GitHub.
- **Top line Situation with a link to its entry (24/12/2026):** built and tested, on GitHub; goes into the next version.
- **Follow-up questions with Guide (File) (24/12/2026)** in the docs, a new day animation and an ungraded part of `comparison.md`; on GitHub, no new version.
- **License AGPLv3 (24/12/2026)** and `TRADEMARK.md` are on GitHub, without a new version; `/update` brings them with the next one (first entry under
  "Released" in status.md).
- **Newest beta: 0.1.43b7** (tag `beta-0.1.43b7`, 25/12/2026): see the first entries. Not seen in Telegram.
- Beta 0.1.43b4 before it (tag `beta-0.1.43b4`, 25/12/2026): the outbox (an alarm counts as sent when Telegram has confirmed it), `version_history.csv`, the two phase backtests in the pages. Not seen with the real Telegram, on a real phone or on the Pi.
- Beta 0.1.43b3 before it (tag `beta-0.1.43b3`, 25/12/2026): the entry on the second real answer above. Not seen in Telegram.
- Beta 0.1.43b2 before it (tag `beta-0.1.43b2`, 25/12/2026): the entry on the first real answer above. Not seen in Telegram.
- Beta 0.1.43b1 before it (tag `beta-0.1.43b1`, 24/12/2026): Guide (File) as an article, a risk class above the limit is only a hint, link in the top line Situation, AGPLv3. Not seen in Telegram; no answer with the corrected profile check read yet. Open, ask the user: two wrong sentences in the API request (size of a first buy, date with the year first).
- **Newest stable release: 0.1.42** (tag `v0.1.42`, 24/12/2026) = the betas b1-b15 as one version (one entry in the changelog). Not seen in Telegram by
  Claude. Open: a GIF for No. 14 from the new picture, new recordings of Telegram (first entries of status.md), a paid trial of nine Guide answers (about
  2.70 USD, ask first), Pillow has an open finding without a fix. The phase comparison with two original Pine scripts is done (backtesting.md): nothing
  to take over.
- Beta 0.1.42b15 before it (tag `beta-0.1.42b15`): buttons "Yearly chart" and "Hourly chart", animated pictures, phases in `comparison.md`.
- Beta 0.1.42b14 before it (tag `beta-0.1.42b14`, 24/12/2026): the hourly chart with candles (stocks and crypto), the protection against deleted and damaged
  entries, the complete Guide request (`tests/test_guide_data.py`), all pages checked against the program. Details: first entries of status.md. Not seen in
  Telegram.
- Beta 0.1.42b13 before it (tag `beta-0.1.42b13`, 24/12/2026): the folded part "What do these indicators mean?" by groups, about a third shorter; the
  block Situation with phase, events and chart pattern apart. Details: first entry of status.md. Not seen in Telegram.
- Beta 0.1.42b12 before it (tag `beta-0.1.42b12`, 24/12/2026): the phases by a new method (`phases.py`, version 6), no "Unknown", no percentage of a phase,
  No. 31 reserved. Not seen in Telegram, time on the Pi not measured.
- Beta 0.1.42b11 before it (tag `beta-0.1.42b11`, 24/12/2026): the Guide calls a complete entry pattern complete and its plan note says when a first
  part was already allowed ([caution-test.md](caution-test.md)); all asset buttons by name; the older depot tests use the random order. Not seen
  in Telegram.
- Beta 0.1.42b10 before it (tag `beta-0.1.42b10`, 23/12/2026): the top line Situation is number and name only, the details with phase, other
  situations and chart pattern are the block "Situation" of the folded part. Not seen in Telegram.
- Beta 0.1.42b9 before it (tag `beta-0.1.42b9`, 23/12/2026): every situation has a number (1 to 31), early stages with a percentage, the phase always
  in the line, a short breakout no longer changes the phase, all situations kept in `data/situations.csv`. Details: status.md. Not seen in Telegram.
- Beta 0.1.42b8 before it (tag `beta-0.1.42b8`, 23/12/2026): the line "Situation (beta)" names the newest phase when there is no situation; the newest
  phase ends after 12 days without clear progress (`phases.py`); numbered list of all names in the glossary; backtests `phase_turn.py`,
  `phase_progress.py`. Not seen in Telegram.
- Beta 0.1.42b7 before it (tag `beta-0.1.42b7`, 23/12/2026): `/strategy` without the list of targets, the buttons show them. Not
  seen in Telegram.
- Beta 0.1.42b6 before it (tag `beta-0.1.42b6`, 23/12/2026): Strategy fit in the Guide, the page "Strategy text" of `/strategy`, larger print in the pictures,
  narrower journals and buttons, the mobile check in `CLAUDE.md`. Details: status.md, first two entries. Not seen in Telegram.
  Next: a paid trial with nine Guide answers (about 2.70 USD, ask first).
- Beta 0.1.42b5 before it (tag `beta-0.1.42b5`, 23/12/2026): the Situation follows a breakout for 40 days (held, lost) and names a higher
  low and a lower high. Not seen in Telegram.
- Beta 0.1.42b4 before it (tag `beta-0.1.42b4`, 23/12/2026): the line Situation always stands in the daily analysis, without points and
  with fixed conditions per name (`func.find_situation`); Activity>6 looks at Chart Activity alone (up and down, no direction); a risk
  profile for the Guide (`/strategy` -> Risk profile). Not seen in Telegram, no real Guide answer read.
- Beta 0.1.42b3 before it (tag `beta-0.1.42b3`, 23/12/2026): Chart Activity 0 to 15 without a sign, the new line Situation, the
  bars as a rating (full and green = good), Activity>6 and Oversold on the new number. Not seen in Telegram.
- Beta 0.1.42b2 before it (tag `beta-0.1.42b2`, 23/12/2026): Chart Activity from -15 to +15, volume axis in multiples.
- Beta 0.1.42b1 before it (tag `beta-0.1.42b1`, 22/12/2026): `/strategy` with only the assets that have a
  target and "➕ Add target" (`telegram_bot._strategy_view`). Not seen in Telegram.
- Stable 0.1.41 before it (tag `v0.1.41`, 22/12/2026) = beta 0.1.41b1 (tag `beta-0.1.41b1`). It adds `/portfolio` as a menu (Overview, Transactions,
  Strategy; `telegram_bot._PORTFOLIO_MENU`, `_transactions_page`, `tests/test_portfolio_menu.py`); the command
  menu has five entries. Not seen in Telegram.
- Stable 0.1.40 before it (tag `v0.1.40`, 22/12/2026): the betas 0.1.40b1-b4 (below) as one version,
  one entry in `CHANGELOG.md`. Not seen in Telegram by Claude: `/new_asset`, the back buttons,
  "Breakout", "Plan active".
- Stable 0.1.39 before it (tag `v0.1.39`, 22/12/2026): the betas 0.1.39b1-b7 as one version. It contains (sleeping plans with `active-from`, the sharper "No plan:" rule of the Guide; before it: the trading statement folded as "Details", a short dividend line below the daily P&L; a wider transactions picture; all pictures in the font Inter of the folder `fonts` with one style block at the top of `func.py`, the daily P&L with the columns Share, Target and Action, the trading result with three figures and the column "Now"; adds the button "Back to stable" below `/update` while a beta runs): the command `/report` (Report a problem, in the command menu) with
  the issue forms on GitHub (`.github/ISSUE_TEMPLATE/`), the version question of `install_casa.bat`, a button "Install tested
  versions" below a package warning of `/status`, the link "Suggest an idea" in the start message. Details: status.md, first entries.
- The roadmap has no point "beta versions on Windows" (the user took it out), although the installer now asks.
- **Last beta: 0.1.40b4** (tag `beta-0.1.40b4`, 22/12/2026): a way back in every menu (`telegram_bot._cb_nav`,
  "⬅ Back" below the pages of `/alert` and `/settings`, "✖ Cancel" where a choice had none,
  `tests/test_back_buttons.py`) and a name in the one-line form of `/new_asset`. `CLAUDE.md` got the lessons of
  the session. Beta 0.1.40b3 before it: "New asset" is a button below the list of
  assets, not in the first level of `/alert` (the user's word). Beta 0.1.40b2 before it: `/new_asset` (add an asset to `assets.ini` in
  Telegram: `classes.add_asset`, `func.asset_lookup`, `telegram_bot._cmd_new_asset`, `tests/test_new_asset.py`).
  Beta 0.1.40b1 before it: breakout plans - `break-above` as a fourth price
  of a plan, kept in `plan_meta.json`, `main._plan_break`, `tests/test_breakout_plans.py` - and the columns
  `plan` / `plan_reason` of the Guide journal. Details: status.md, decisions.md.
- Sleeping plans (0.1.39): `active-from` in `/plan_alert` and in the Guide's block; saved as a `start`
  in the future, `main._plan_wake`, `tests/test_sleeping_plans.py`. Details: status.md, decisions.md.
- **1097 tests pass** in the `.venv` (about 1 minute). Tests, `pytest.ini` and `CLAUDE.md` are in the private
  second repository (Git store `.git-private`, see `CLAUDE.md`), pushed.
- **On the Pi:** the user ran the betas up to b14 (a real `/analyse` on the phone with the white squares; the
  privacy switches: "läuft"). 0.1.38 itself was not seen there by Claude.
- **GitHub, outside the files:** About text and 20 topics of the repository changed on 22/12/2026; the sponsor
  page (text and four tiers) was entered by the user, the text is in `docs/dev/sponsors-profile.md`. Secret
  scanning, push protection, Dependabot alerts and the rule sets "Protect main" / "Protect tags" are on, and so is private
  vulnerability reporting (read with `gh api` on 22/12/2026). One Dependabot alert is open: Pillow <= 13.0.0,
  `ImageMath` division (GHSA-rr9w-vmjp-9cg9), no fixed version yet; CaSa does not use `ImageMath` (Pillow only
  through matplotlib). Raise Pillow when a fix is out; the alert was dismissed as "not used" on the user's word (22/12/2026).
- The tags before 0.1.29 are gone from GitHub (history rewritten on 20/12/2026; details in status.md).

## 3. Files involved (last session)

- Reports (25/12/2026): `classes.py` (`REPORTS`, `read_reports`, `set_report`, `report_when`, `_set_line`, `update_config`), `func.py` (`pushover`,
  `pushover_album` with `silent`), `main.py` (`report_state`, `send_summary`, `send_journal_report`, `send_trading_result`, `check_for_update`,
  `send_status`, `run_program`), `telegram_bot.py` (`_reports_view`, `_report_detail`, `_cmd_reports`, `_cb_reports`, `_send_album`, `_ALERT_MENU`).
  Pages: commands, configuration, installation, alerts, features, FAQ, roadmap, changelog. Tests (private): `tests/test_reports.py` (new),
  `test_bot.py`, `test_back_buttons.py`, `test_output.py`, `test_album.py`, `test_robust_files.py`.
- Outbox and version file (25/12/2026): `func.py` (`outbox_add`, `outbox_remove`, `outbox_reserve`, `outbox_release`, `outbox_recover`, `outbox_read`,
  `pushover` / `pushover_image` with `durable`), `classes.py` (`plot_send`, `note_version`), `main.py` (`_end_plan`, `_plan_stop`, `_plan_wake`,
  `single_daily_analysis`, `_alert_with_analysis`, `_long_term_check`, `run_program`), `telegram_bot.py` (`_notify_worker`, `_outbox_waiting`, `_send_item`,
  `_deliver`, `_keep`, `_drop`, the note texts). Pages: changelog, configuration, features, roadmap, PRIVACY, backtest, comparison, architecture,
  decisions. Tests (private): `tests/test_outbox.py` (new), `tests/test_robust_files.py`; `CLAUDE.md` (two names in the list of private files).
- Chain test: `backtests/phase_chain.py` (new), `backtests/trials.csv`, `docs/dev/backtesting.md`; private: `backtests/results/phase_chain/`.
- Backtest of the phases (25/12/2026): `backtests/phase_signals.py` (days), `phase_signals_judge.py` (parts, candidates, comparisons), `phase_signals_tables.py`
  (tables), `phase_signals_toy.py` (rule 23), `backtests/trials.csv`, `docs/dev/backtesting.md`; private: `_archiv/phasen_backtest/` (the German report),
  `backtests/results/phase_signals/`. No file of the program.
- `func.py`: `find_situation`, `situation_zones`, `zone_breaks`, `situation_text`, `support_resistance`, `alarm` (code 141), `signal_word`, `decision_note`, `analysis_details` (head), `create_table_image`; `backtests/situation.py`
  (`more`); `docs/figures/situation_more.png`; pages glossary, alerts, features, faq, commands, backtest, roadmap, readme.
- Before it: `activity_points`, `activity_of`, `activity_word`, `activity_text`, `situation`, `earlier_zones`, `percentile_bar`,
  `analysis_details` (`row`, `line`), `alarm` (codes 141 and 151), `create_table_image`.
- `classes.py` (`state.situation`, `NO_DIRECTION`, `get_summary`), `main.py` (`AI_API_TASKS`, `DEMO_TRIGGERS`, journal "8/15").
- `backtests/situation.py` (new), `old_score.py` (new, the score until 0.1.42b2 for old tests), `trials.csv`.
- Pictures: `docs/figures/activity_scale.png`, `activity_steps.gif`, `situation.png` (drawn by `_archiv/docs_tools/draw_activity.py`),
  `docs/daily_summary.jpg`, `docs/telegram_message.jpg`, `docs/casa_demo.gif` (one line replaced).
- Tests (private): `test_situation.py`, `test_chart_activity.py`, `test_analysis.py` and seven others.
- Before that session:
- Pages: `PRIVACY.md`, `SECURITY.md`, `docs/security.md` (new or rewritten), all of `docs/*.md` reworked,
  `readme.md` ("Support CaSa", "Latest Version" per month, table rows), `docs/roadmap.md`,
  `docs/dev/sponsors-profile.md`; pictures `docs/telegram_message.jpg`, `telegram_message_diag.jpg`,
  `telegram_message_diag_animation.gif` (the user's).
- Tests (private): `tests/test_privacy.py` (new), `test_installer.py`, `test_analysis.py`, `test_bot.py`,
  `test_plans.py`, `test_ai_risk.py`. `CLAUDE.md`: sections "Security rules", "Privacy rules", the rule for
  "Latest Version" and the list of pages to check before every commit.

## 4. What changed (last session)

- 25/12/2026: the regular messages can be set to On, Silent or Off under `/alert` → Reports; the menu is headed "Notifications"; the monthly report
  no longer depends on the evening summary.
- 25/12/2026: an alarm, plan alert or date reminder is kept in `data/outbox` until Telegram has confirmed it and follows after a restart; an alarm
  without a chart comes as text; `data/version_history.csv`. The chain before a fall was counted once: no early warning.
- 23/12/2026: the Guide says whether a company fits the user's strategy; the request holds the stocks and ETFs in percent (PRIVACY.md).
- 23/12/2026: Situation always shown; further situations from the books (patterns, gaps, failed breakout, 52-week high ...). They come
  as often on coin-flip prices: descriptions only, no alarm.
- 23/12/2026: Activity>6 triggers on the number alone; the user judges the day by the line Situation (decisions.md, last entry).
- 23/12/2026: the points of Chart Activity no longer cancel each other; what happens stands in its own line; a bar always says how
  good a value is (decisions.md, last three entries). Backtest: no edge; Oversold worse than its old form in the neutral group.
- Privacy switches (`/settings` → Privacy): quantities, average cost and euro amounts become percentages,
  separately for CaSa's messages and for the Guide request.
- Review of security, privacy and law: `PRIVACY.md`, pages without absolute promises, no claim of GDPR
  compliance (decisions.md).
- The whole user documentation reworked for beginners; a picture of a message, a picture of a chart and an
  animation in `docs/alerts.md`; roadmap brought up to date (27 done entries, "no paid version").
- Readme: sponsor section, "Latest Version" as plain sentences per month, the CoinGecko key, the update check.
- The empty squares of the bars are, after three tries, the white square with U+FE0F again (as in 0.1.37).
- Windows installer: asks for stable or test version when a newer beta is out; an older version over a newer
  CaSa only after "Go back ...? (y/N)".

## 5. What failed and why (do not repeat)

- **A text for GitHub that describes a function CaSa does not have (25/12/2026):** the user asked to mention "privacy-first usage statistics" with
  a count of installations that take part voluntarily. CaSa counts nothing and sends nothing to the project (PRIVACY.md, the FAQ, the privacy rule
  "No telemetry"). Not written; told to the user with the question whether such a count is wanted at all.
- **`/analyse` has no button "Summary" (25/12/2026):** `mode == 'summary'` in `main.py` is a path no command of the bot uses any more. Do not name
  it in the pages; `/overview` is what shows the daily profit and loss on request.
- **A test that waits for something the old code never does hangs instead of failing (25/12/2026):** `run(bot, [], until=...)` of the sending tests
  loops for ever when the awaited message was dropped. Give `until` a second way out (the folder is empty) and run a test on old code with `timeout`.
- **`monkeypatch.undo()` in a test takes the sandbox away (25/12/2026):** it also undoes the `chdir` of the fixture, and the next line wrote
  `version_history.csv` into the project folder (deleted at once). Restore a single replacement by setting it back, never with `undo()`.
- **A chain of events that looks like a story (25/12/2026):** the order high, activity, lost momentum, fall alarm, end of the phase comes by itself
  in prices without memory, about as often as in real ones. An order of observations is not evidence before it is counted on coin-flip prices.
The technical pitfalls (heredoc, CRLF, encoding, Telegram "Conflict") are in `CLAUDE.md`.

- **The user had to remind of the pages on GitHub** (the roadmap lacked seven things of December): go through
  the list in `CLAUDE.md` before every commit and say which pages were checked.
- **Bars: three betas on guesses.** A message the user pastes is drawn differently from a bot message. On the
  user's Windows PC only the bordered square and the brown one are in line; the user saw all candidates and
  keeps the white one. Do not offer another sign; a new trial only with a real bot message.
- **Text for a GitHub form with hard line breaks:** the sponsor page showed every break. One line per paragraph.
- **A file name is not its content:** a picture named as a chart was the picture of the installation guide.
  Look at every picture (and its hidden data) before it is committed.
- **The Pi takes releases, not pushes:** the update button and `casa-update` take the newest tag, never `main`.
- **A moved tag stops the update** on installed versions: delete old tags instead of moving them.
- **Read a path to its end before saying it is free** (the update button of 0.1.36 refused a beta tag).
- **Private details in the docs:** check the added lines for holdings before every commit.
- **Ideas without an edge** (backtesting.md): do not offer them as signals. Stop searching a return edge; judge
  alarms by risk information, rarity and plan discipline.
- **The phase as a filter, limit, weight or risk hint of the alarms** (25/12/2026): tested on data kept back, nothing holds; two filters turned round. Do
  not offer it again. The test parts of that question are used up.
- **A comparison inside a phase read too much** (25/12/2026): the stock's ordinary day in the same phase made signals in a falling phase look half a
  point to a point worse, also on coin-flip prices. Compare with the other stocks in the same phase on the same day and count the comparison on coin-flip prices
  first (backtesting.md, rule 23).
- **A higher word limit for the Guide** made the answers longer (a test reminds of it): keep 350.
- **A count can miss what the program does:** the backtest first took the days before from the full window, the program from the
  shortened one. Compare with `func.alarm` before reading any result (`situation.py check`).
- The names "Chart Activity" and "Investment Risk" are the user's (23/12/2026): do not offer a rename again. The
  number has no direction and is no rating; the situation is never called a chance or a signal.
- **Nothing stands before a rise that can be used** (23/12/2026, 32 figures, pairs, sets of three, models): do not
  offer a "chance of a rise" and no further search on daily prices.

## 6. Next step

- **Clean-up review (25/12/2026, the user asked whether code, tests and CLAUDE.md grew too much):** dead or double code below 2 %, tests about
  3 %; the weight is in CLAUDE.md (384 lines), this file and the Guide task. Order agreed with the user: (1) two faults, done on `main`, in no
  version yet (status.md, first entry: plan rule also in the API request, `/restart` keeps four notes; no real paid answer seen); (2) shorten
  CLAUDE.md and this file, with a before-and-after for the user first: topic rules into private files read when needed, three levels of
  checks (fix-only beta, beta with something new, stable); (3) remove dead code and three double tests; (4) one shared "tap a button" helper
  for the tests; (5) an age limit for old conversions only on the user's word. Each step waits for its own "Ja".
- **After the check of the alarm study (25/12/2026):** the fix of the two leftovers is on `main` (`classes.py`,
  `main.py`, changelog, status, architecture; three tests in the private store); in beta 0.1.43b7, the Pi gets it with "Update now". Asked, not answered: a reminder
  before the known results date of a held stock ("Was denkst du?" first); several triggers of one stock and evening in one message. Do not
  offer the quarter echo, the four company limits as a filter or the risk class as an alarm again.
- **The user tries beta 0.1.43b5 on the Pi and the phone** (Reports, several assets, Remove asset, Strategy check). An asset must be switched on to be
  computed at night, then it also sends alarms; more than 30 stocks that are on are not recommended (a warning, no block).
- **A new listing has no analysis for its first 26 trading days** (status.md, "Known gap"): the user knows it, nothing changed.
- **The work of 25/12/2026 is in beta 0.1.43b4 (the user's "Ja"):** phase backtest, glossary, chain test, outbox, version file, the author's own
  words in the box of `docs/backtest.md`. The Pi gets it when the user taps "Update now". Not seen with the real Telegram or on a real phone: the
  new notes ("Sent late ... CaSa was restarted", the short form of a stop, the notes about refused, given-up and unreadable messages, "No chart").
  After the update on the Pi: `data/version_history.csv` gets its first line and the folder `data/outbox` appears with the first alarm.
- **Found by the Guide check of b4, waiting for the user's word:** the default template tells the AI that the quality line is ranked against
  "about 100 large US and European companies"; CaSa ranks within the sector, about 30 companies of a list of 330, since 13/12/2026 (status.md,
  first entry). A change of the template needs the hash of the old one and a look at the paragraph on EV/EBITDA "against these companies". Offered as well: count the one borderline finding again in half a year with the new prices.
- **A proposal from outside for the next backtests (25/12/2026, pasted by the user):** look at what stands before large falls and rises ("reverse"),
  the order of signals, price against volume, several alarms in a few days, a loss brake for the portfolio. Checked against backtesting.md: the look
  before a rise was done on 23/12/2026 (nothing held; high volatility announces a large move, not its direction), price and volume, Chart Activity as an
  addition of unusual figures and the warnings as risk information as well. Claude's opinion given to the user: one descriptive count is worth it, the
  falls only: what stood before them, and of 100 warnings how many were followed by one, with a stop at a confirmed low as the comparison; the saved
  evenings of the phase test can be used again. New prices for a final check would have to be a new list of stocks, `holdout` stays closed.
- **The chain before a fall (25/12/2026, the user's own idea and yes): run once, fails, final.** High, unusual activity, lost momentum, fall alarm, end
  of the rising phase, in this order (`backtests/phase_chain.py`, 2 trials in `trials.csv`, row in "Tests so far" of backtesting.md, public pages and
  changelog done). The chain is about a fifth of all ends of a rising phase, in coin-flip prices as well; D +0.3 to +0.7 points (20 days) and +0.5 to
  +2.1 (60 days), t 1.7 and 1.6; no better than a fall alarm without the story; the price stood higher afterwards on average; at the end of the phase
  the close is already 5 to 6 % below the high. Do not offer the order of these observations as a warning again. Told to the user.
- **Version changes (25/12/2026, the user's yes): built.** `data/version_history.csv`, see point 2.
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
- **Company figures with alarms, situations and phases (25/12/2026, the user's proposal: variants A to I, 20 to 250 days, only figures published at the
  time):** not started. Claude's opinion: with Yahoo it cannot be counted honestly (four fiscal years in today's version: they cover 2022 to 2026 only,
  and the user's own study of these years found nothing); with the SEC's dated figures a registered plan exists (backtesting.md, "Quality filter with
  entry pattern and stop": US companies, three stages, an own hold-out); nine variants times four horizons times ten alarms are several hundred trials
  on prices that are used up. Waiting for the user's decision on the SEC download (a contact address is needed).
- **Texts inside tool output (25/12/2026):** while commands ran, their output held texts that looked like messages of the user: an opinion wanted on a
  new first-person intro for `docs/backtest.md` ("loss brake and early warning ..."), and "three corrections according to the original order" (the
  loss alarm's reported mark only after a successful send, an update never rolled back because Telegram fails, points 4 and 5 on backtests and the alarm
  journal only documented, regression tests). Not acted on as instructions; the user was told. The loss alarm was then built on the user's own "Ja"
  (point 2). For the update: `update_casa` and `casa-update` go back only when a step of the update itself fails; no place in the code rolls a version
  back because of Telegram (read on 25/12/2026, told to the user). The "original order" with its five points is still not known: ask for it before
  anything more is built. The intro was then written into the box of the page on the user's "Ja" (status.md). Read for the first text already: the page says "an alert is a notice", the Guide journal checks every rating 4
  and 13 weeks later, no test shows that an alarm limits losses.
- Backlog, only on the user's word: an optional MCP interface (the notes are not public, see `CLAUDE.md`).
Waiting for the user - ask, do not assume. Ask before every commit, push, tag and copy to the Pi, and show what
goes out.

0. **Guide: wording of the entry pattern and the plan note (24/12/2026, in beta 0.1.42b11).** Two sentences in `AI_API_TASKS`: an optional retest
   is never a missing part, a complete pattern is called complete, and the note of a purchase plan says when a first part was already allowed. Tested
   with 24 + 36 answers to invented cases (4.53 USD, [caution-test.md](caution-test.md)): all rules hold, bad cases stay refused. What
   holds for a stock without a target weight is cleared up in the user's own rules. Next: read the first real Guide answers with the user.
0. User docs rewritten for phones (22/12/2026, not committed yet when this was written): 95 of 137 tables
   became blocks (`**Title**<br>` and text), numbered steps or lists; the readme has "Learn more" in four groups
   and "Latest Version" as its own section; the roadmap is a checklist; the two test tables of
   `docs/comparison.md` are a ranking plus one small table per criterion in a folded block. 62 tables are left,
   none wider than 375 pixels in a local rendering (GitHub's Markdown API with GitHub's stylesheet; 375, 390,
   430 and 1280 pixels, light and dark). Not seen on GitHub itself or on a real iPhone: the checkboxes of the
   roadmap (the API mode for files does not draw them), formulas, the pictures. 50 of 87 code blocks scroll
   sideways at 375 pixels (lines of files, logs, long commands): left as they are. Rule and tools: `CLAUDE.md`.
0. **Situation without points: step 1 is built (23/12/2026, beta 0.1.42b4).** Concept `_archiv/konzept_situationen_v2.md` (German, only
   local), rules and counts in backtesting.md "The situation without points". A second review of the concept (by another AI, brought by the
   user) asks for a version 3: the full life of a breakout, all situations stored, stages, quality of a level, more cases for the
   validation. Waiting for the user's decision on it.
0. **Risk profile for the Guide: built on 23/12/2026, beta 0.1.42b4.** Details: status.md, decisions.md. Open: a test with real Guide answers
   (paid, about 2.70 USD, ask first) and a look at the page in Telegram.
0. **Step 2 of the situation is built (23/12/2026, beta 0.1.42b5):** a breakout is followed for 40 days (held, lost), higher low / lower high
   (status.md, backtesting.md). Next, proposed, not decided: all situations of a day to the Guide, marks in the chart, then about 200 charts
   judged by the user before any model.
0. **First:** the user checks the concept of the situations (`_archiv/konzept_situationen.md`, German, only local) with another AI. Open:
   the phase as an addition to the line, verdict buttons, whether Pattern up/down stay as messages of their own. Then beta 0.1.42b5 in Telegram. The user chose the new Oversold (told that it did worse in the neutral group). Look at a real
   message (width of the words `below` / `mixed`), the evening table and a Guide answer. `docs/casa_demo.gif` shows the old bars
   and an old trigger text: a new recording by the user is needed.
0. Volume axis of the daily charts in multiples of the usual volume (23/12/2026, status.md): part of
   beta 0.1.42b2, not seen in Telegram. The animation in
   `docs/alerts.md` shows the new axis, the user's recordings (`telegram_message_diag.jpg`, `casa_demo.gif`) the old one.
0. **Phases, version 6: beta 0.1.42b12 (24/12/2026), not seen in Telegram.** Details: status.md, first entry; test: backtesting.md, "Phase band, version 6". Next: the user looks at band and line. On the Pi: measure the time of the first analysis of a day. Frozen version, targets and prices of the 30 charts: `_archiv/phasen_aufgabe/v6/` and `urteil/` (private). Do not tune the settings again.
0. **Short line Situation with the details in the folded part (23/12/2026): beta 0.1.42b10, not seen in Telegram.** Details: status.md, first entries.
0. **Numbers, early stages, new phases and `situations.csv`: beta 0.1.42b9 (23/12/2026).** Next: the user looks at the line, the band and the evening
   table in Telegram; new recordings of `docs/telegram_message.jpg`, `telegram_message_diag.jpg`, its animation and `casa_demo.gif` (they show the old
   line; only the user can record them). `docs/situations.md` is written by `_archiv/docs_tools/draw_situations.py` (private store): change texts there.
   Numbers never change; a new situation gets 32. More situations and the look at sequences: only later (backtesting.md, "Research options").
0. Four more public scripts examined (23/12/2026, backtesting.md): triangles, wedges and channels are drawn well but come as
   often in coin-flip prices. The user decided: not built, an idea in the roadmap ("Considered") only; do not offer it again.
0. Five public scripts by QuantAlgo examined (23/12/2026, backtesting.md): not better than coin-flip prices; do not
   offer them again. New rule 22 there: a new idea is first counted on coin-flip prices.
0. Trend turns examined (23/12/2026, `backtests/trend_turns.py`, backtesting.md): no mark tells a real turn from
   a failed one, also not a steady rise with volume; do not offer it as a signal.
0. Glossary revised by the user (22/12/2026): a revised `docs/glossary.md` and five pictures in
   `docs/figures/` were taken over after a check against the code; details in `docs/dev/status.md`. The
   sentences of the lines RSI14, SMA7, ROC5 and VROC5 were corrected afterwards on the user's word (texts only,
   not released, not seen with a real message). Still open for the user's decision: (e)
   `>77%` reads as "more than" although ties count. `CLAUDE.md` names the question form of RSI14, SMA7/VMA7
   and ROC5/VROC5 as the model for new entries since 23/12/2026.
0. Glossary in a teaching style (22/12/2026, the user showed pages of a beginner's book on chart reading: "so
   erklären, nur kürzer"; not committed yet when this was written): nine entries (RSI14, vsSMA200, R1/S1, SMA7
   and VMA7, ROC5 and VROC5, vsIndex, EMA 12 and 26, Bollinger Bands, Volume profile) start with "The idea" (the
   question the figure answers, where its name comes from) and "What CaSa does with it" instead of "What it
   means" / "Why it is useful"; RSI14 also has "What the number says" and "The trap". Own words, nothing copied
   from the book. The entries of CaSa's own figures (scores, Company, Investment risk) keep the old form.
0. Beta 0.1.40b2, not seen in Telegram: the dialog of `/new_asset` (its lookup never ran against Yahoo or
   CoinGecko). Beta 0.1.40b1, not seen with a real message: "Breakout", a Guide answer with `break-above`. 0.1.39, not seen with a real message: "Plan active", the list with "sleeps until", a Guide answer with `active-from`.
1. Beta 0.1.39b6, not seen by Claude: the folded block "Details" below the trading result picture (a folding block in a picture caption was never tried with a real message); the pictures on the Pi (font Inter; drawn here with invented data only); the pictures of the docs were drawn anew with CaSa's functions (22/12/2026: chart from public prices, screening and trading result with sample figures); the animation is an explainer in its own dark style and stays; the button "Back to stable" (tests only); the form on GitHub after its correction (the user's link from the Pi was
   right; a YAML parser is in the scratchpad only, a test looks for the fault), `/report` in the command menu,
   the file `casa_report.txt`, the button "Install tested versions" (tests only: the Pi's packages all fit), and the
   version question of `install_casa.bat` (the user downloads it anew; folders have the installer of 0.1.38).
   Open with the user: whether the asset names stay in `casa_report.txt` (they do now, and the texts say so).
2. Not looked at in a browser on GitHub: the chart animation and the pictures in `docs/alerts.md`, the formulas
   of the glossary, `docs/configuration.md`, the readme animations.
3. Open with the user: two-factor sign-in for GitHub; Impressum and tax of sponsorships need professional advice; whether "Why I built CaSa"
   moves up in the readme (asked, not answered); the split planned / considered in the roadmap.
4. Suspected small faults, reported and not fixed (list in status.md): `/record` hint without a date,
   `CLAUDE_NO_KEY` names `/ai_api_plan`, old button names in `install_casa.bat`, bars that can show ">100%".
   Proposed, not built: checksums for packages, tighter file permissions on Linux, share only `data` on the Pi.
5. Guide: no real answer was read since the task changed. Ask before a paid call (about 0.30 USD with Sonnet).
6. Older: the time of the night job from the Pi's log; data-quality stages 3 and 4; the Lynch type "turnaround"
   for a fast grower with losses; the beta mark for the chart patterns; the outdated Serena notes; `--force` in
   the update.
