# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short - about one
screen each at most; history belongs in `CHANGELOG.md`, not here). The details stay in the other files:
[status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md) (why),
[backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet vs.
Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names, amounts):
the repo is public. Last update: 22/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus: clean data (data-quality stages 3 and 4 open), a Guide a beginner understands, honest backtests
  (count every trial, random test of the best), features in test behind config.ini `[beta]`.

## 2. Current state

- **Newest stable release: 0.1.38** (tag `v0.1.38`, 22/12/2026 = beta 0.1.38b14 plus docs: pictures of a message and a chart, chart animation, roadmap). No beta is open (last: `beta-0.1.38b14`; the empty squares of the bars are the white square of b10 again - do not change them on a guess, see the comment at `func.PERCENTILE_EMPTY`): the Guide
  with the opportunity rating, the chart and message layout, the journals, stock splits in plans and journals,
  the Guide's source links, the backtest release with the overlap; b5: a dates block pasted as code reaches
  `/event_alert` (`telegram_bot._on_text`). What each version changed: `CHANGELOG.md`.
- b6: the paragraph "Why is the chart score" removed from the messages (`func.analysis_details`, the user's
  word). **b7 (21/12/2026):** unused code removed; exact package versions in
  `requirements.txt` (one file, the user's wish); the market figure as a condition of the backtest release;
  the line "Company" in the head of stock messages. `main` is at the beta tag. It becomes stable
  only when the user has seen it on the Pi. The animation `docs/casa_typical_day.gif` is the user's (a timeline of the markets, seven steps,
  233 frames, 28.6 s, 720x900); the readme describes it in the alt text.
- **On the Pi: 0.1.38b4** (its log of 21/12/2026, `[beta] betaupdates = yes`): the update to a beta by the
  button worked. What the versions since 0.1.26 changed was not looked at there one by one (the list is in
  status.md).
- **b12 (22/12/2026), committed and pushed: the privacy switch** (`/settings` -> Privacy, `config.ini [privacy]`; details and what it does not cover: `status.md`, first entry).
- **b11 (22/12/2026), committed and pushed:** the reworked user documentation (all pages), `PRIVACY.md` with the rewritten `docs/security.md` and `SECURITY.md`, and the new empty square of the bars (`func.PERCENTILE_EMPTY`, test changed; 834 pass). `CLAUDE.md` has a new section "Privacy rules". Open questions to the user and the list of suspected small faults: `status.md`, first entry.
- **Committed and pushed after b10 (22/12/2026): security review.** Section "Security rules" in `CLAUDE.md` (private repository, pushed) and `pip-audit` as a reporting job of the private workflow. Fixed in the code: the bot reads config.ini like main.py, keys masked in every message to Telegram (`func.pushover*`, `telegram_bot._safe`), button data checked (`_button_asset`). New `SECURITY.md`, `docs/security.md`. Four new tests in `tests/test_bot.py`, `tests/conftest.py` keeps the real send functions (834 pass). GitHub: secret scanning, push protection and Dependabot alerts are on; private vulnerability reporting is off although `SECURITY.md` names it - ask the user. The list of what was left as it is: `status.md`.
- **b10 (22/12/2026):** the internal score counts ROC5 once
  (-15..+15) with the limit 6 / -6 (`func.SCORE_LIMIT`; shown "Score>6", key `score8`); formulas in
  `docs/glossary.md` (GitHub math blocks, not seen rendered); backtests: limit by count (`score_limit.py`),
  comparison window of the score (`score_window.py`: no window released, 8 trials), rule 18c (depot with 100
  random orders, `common.portfolio_orders`) and 18d (two extra lines). decisions.md, backtesting.md.
  Postponed until a test passes: a result page per backtest, a cross-check in TradingView.
- **b9 (21/12/2026):** the reply to `/analyse` says when the night data of the asset is missing; the line
  Company without "(info only)". **On the Pi: 0.1.38b8** (a real `/analyse` of a stock seen in Telegram by
  the user: Company line, table order, risk class, block Risk).
- **b8 (21/12/2026):** the investment risk in every alarm, from the file
  `data/risk_cache.json` that a night job writes (`func.stored_risk`, `update_risks`, `main.update_risks`,
  `classes.process_data`; decisions.md "The investment risk in every alarm"). `main` is at the beta tag.
  On the PC the first run took 77 seconds for about 50 assets; on the Pi it was not measured.
- **830 tests pass** in the `.venv` (22/12/2026, about 1 minute). The tests, `pytest.ini` and `CLAUDE.md` are
  in a private second repository (Git store `.git-private` in this folder, see `CLAUDE.md`); its workflow runs
  them on GitHub against `main` (first run: all passed with Python 3.13 and 3.11).
- The tags before 0.1.29 are gone from GitHub (history rewritten on 20/12/2026; backup bundle in the private
  `backup/`, details in status.md).

## 3. Files involved (last session)

- `func.py`: `quality` (order Profit, Safety, Growth, Price; `shares`, `zone`), `company_summary`,
  `COMPANY_NOTE`, `analysis_details` (head line, two headlines in the folded part).
- `main.py`: `version_checks` (compares with the exact versions of `requirements.txt`).
- `backtests/common.py`: `market_check`, `release(..., market=)`, `judge`; `backtests/power_check.py`:
  `decisions`, `market_only`.
- `requirements.txt` (exact versions; `constraints.txt` existed for a few hours and is gone).
- Docs: `glossary.md` (section Company), `alerts.md`, `features.md`, `configuration.md`, `backtesting.md`,
  `decisions.md`, `status.md`, `CHANGELOG.md`.
- Tests (private): `tests/test_quality.py`, `test_constraints.py`, `test_backtest_power.py`,
  `test_review.py`, `test_installer.py`.

## 4. What changed (last session)

- Four points of the external re-check: unused code removed (N1); exact package versions (M7); a backtest
  release needs the market figure in both halves, the power check decides like `judge` (H2 rest; all 24 alarm
  decisions stay "not released"); tests on GitHub (H3) scanned for private data, the rest waits for the user.
- Stocks get a line "Company: strong quality, high valuation" between chart score and investment
  risk; it changes no alarm and no score (decisions.md "The line Company is information").
- The names "Chart score" and "Investment risk" stay (the user's decision): do not offer a rename again.

## 5. What failed and why (do not repeat)

The technical pitfalls (heredoc, CRLF, encoding, Telegram "Conflict") are in `CLAUDE.md`.

- **The Pi takes releases, not pushes:** the update button and `casa-update` take the newest tag, never `main`.
- **A moved tag stops the update** on installed versions: delete old tags instead of moving them.
- **Read a path to its end before saying it is free:** the update button of 0.1.36 refused a beta tag because
  of a check in `update_casa` that was not read before the release.
- **Private details in the docs:** check the added lines for holdings before every commit.
- **Ideas without an edge** (backtesting.md): do not offer them as signals, also not the warnings as risk
  information with another horizon or threshold. The project review of 20/12/2026: stop searching a return
  edge; judge alarms by risk information, rarity and plan discipline (the last two are untested).
- **A comparison that leaves out days because a signal follows them** uses the future: it passed on synthetic
  prices and gave nonsense on real events. After a change of the measurement judge the real alarms again
  before believing the synthetic check.
- **A higher word limit for the Guide** made the answers longer (a test reminds of it): keep 350.

## 6. Next step

Waiting for the user - ask, do not assume:

1. The readme animation on the GitHub page was not looked at in a browser.
2. GitHub: the rule sets "Protect main" and "Protect tags" are active since 21/12/2026 (no delete, no forced
   push, no moved tag; nobody exempt - switch a rule set off in the settings before deleting a tag). Open:
   two-factor sign-in, only the user can check it.
3. Ask before every commit, push, tag and copy to the Pi, and show what goes out (the user's rule for the
   risk task). After the beta with the risk file: read the time of the night job from the Pi's log ("Investment
   risk of N assets ... seconds") and tell the user. Still open from the re-check: the outdated Serena notes,
   `--force` in the update.
4. Guide: no real answer was read since the task changed (length, "you", source links). Ask before a paid call
   (about 0.30 USD with Sonnet) and say how the model is chosen; an Opus comparison only after that. Facts that
   differ between two runs are not fixed.
5. On the Pi and in Telegram, after the update to the beta: a real `/analyse` of a stock (the line Company,
   the table order, the two headlines), `/status` ("Libs version ok" after the update installed the exact
   versions), a plan alert and a chart with `phases = yes`; config.ini there has `[beta] patterntraining = yes` and config.ini.bak exists.
6. Still open: data-quality stages 3 and 4; the Lynch type "turnaround" for a fast grower with losses; the beta
   mark for the chart patterns; new screenshots for the docs (the readme pictures show an older layout; light
   and dark mode unchecked); `docs/alerts.md` and `docs/configuration.md` once in a browser on GitHub.
