# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short - about one
screen each at most; history belongs in `CHANGELOG.md`, not here). The details stay in the other files:
[status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md) (why),
[backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet vs.
Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names, amounts):
the repo is public. Last update: 21/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus: clean data (data-quality stages 3 and 4 open), a Guide a beginner understands, honest backtests
  (count every trial, random test of the best), features in test behind config.ini `[beta]`.

## 2. Current state

- **Newest stable release: 0.1.37** (tag `v0.1.37`). **Newest beta: 0.1.38b6** (tag `beta-0.1.38b6`): the Guide
  with the opportunity rating, the chart and message layout, the journals, stock splits in plans and journals,
  the Guide's source links, the backtest release with the overlap; b5: a dates block pasted as code reaches
  `/event_alert` (`telegram_bot._on_text`). What each version changed: `CHANGELOG.md`.
- b6: the paragraph "Why is the chart score" removed from the messages (`func.analysis_details`, the user's
  word). `main` is at the beta tag; nothing is unreleased. The animation `docs/casa_typical_day.gif` is the user's (a timeline of the markets, seven steps,
  233 frames, 28.6 s, 720x900); the readme describes it in the alt text.
- **On the Pi: 0.1.38b4** (its log of 21/12/2026, `[beta] betaupdates = yes`): the update to a beta by the
  button worked. What the versions since 0.1.26 changed was not looked at there one by one (the list is in
  status.md).
- **808 tests pass** in the `.venv` (21/12/2026, about 1 minute).
- The tags before 0.1.29 are gone from GitHub (history rewritten on 20/12/2026; backup bundle in the private
  `backup/`, details in status.md).

## 3. Files involved (last session)

- `classes.py`: `split_ratio`, `split_text`, `split_adjust_plans`, `journal_update`, `guide_journal_update`.
- `main.py`: `_plan_splits` (at the start of `plan_alert_check`), the Guide task `AI_API_TASKS`.
- `func.py`: `named_sources`, `claude`, `claude_notes`.
- `backtests/common.py`: `effective_weeks`, `deflated_sharpe`, `needed_excess`, `judge`;
  `backtests/power_check.py`.
- Docs: `backtesting.md`, `decisions.md`, `status.md`, `docs/configuration.md`, `docs/commands.md`, readme.
- Tests (private): `tests/test_plans.py`, `test_backtest_power.py`, `test_claude.py`, `test_ai_api.py`.

## 4. What changed (last session)

- A stock split converts the prices of a plan (message in Telegram, `planalert.ini.bak` before it) and both
  journals count per today's share (decisions.md "Stock splits in plans and journals").
- The Guide's sources get their links below the answer from the names in the text; four sentences of the task
  were merged ("you" instead of "I", words per section, own breaks named as the reader's check).
- The backtest release counts the overlap of the weeks; all 24 alarm decisions stay "not released".
- The open findings of the external re-check of 21/12/2026 are a list in status.md.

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
3. The rest of the re-check (status.md "Open findings"): tests into a private repository, a lock file for the
   packages, dead code, the outdated Serena notes, `--force` in the update.
4. Guide: no real answer was read since the task changed (length, "you", source links). Ask before a paid call
   (about 0.30 USD with Sonnet) and say how the model is chosen; an Opus comparison only after that. Facts that
   differ between two runs are not fixed.
5. On the Pi and in Telegram, after the update to the beta: a real `/analyse`, a plan alert and a chart with
   `phases = yes`; config.ini there has `[beta] patterntraining = yes` and config.ini.bak exists.
6. Still open: data-quality stages 3 and 4; the Lynch type "turnaround" for a fast grower with losses; the beta
   mark for the chart patterns; new screenshots for the docs (the readme pictures show an older layout; light
   and dark mode unchecked); `docs/alerts.md` and `docs/configuration.md` once in a browser on GitHub.
