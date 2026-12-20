# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md)
(why), [backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet
vs. Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names,
amounts): the repo is public. Last update: 20/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus: clean data (data-quality stages 3 and 4 open), a Guide a beginner understands, honest backtests
  (count every trial, random test of the best), features in test behind config.ini `[beta]`.

## 2. Current state

- **Released: 0.1.25** (20/12/2026, tag `v0.1.25`); the Pi took it with "Update now" (the user's message
  "Update complete: CaSa 0.1.24 → 0.1.25"). The external review of 20/12 is done (decisions.md).
- **Released: 0.1.26** (20/12/2026, tag `v0.1.26`, the user's "Ja, 0.1.26"), not on the Pi yet:
  - config.ini `[beta]` with `patterntraining` (was `[patterns] helptrainingpattern`, moved at the start with its
    value, config.ini.bak) and `phases`, both `no`; `cl.read_beta`;
  - the phase band above daily charts: new public module `phases.py` (stage it by name), `func.draw_phases`;
  - update messages with a short link "What's new in 0.1.x" (`main.changes_link`);
  - `docs/comparison.md` regraded (openness and proven effect split, CaSa 2.0, four products added);
  - roadmap tick for 0.1.25.
- **Released: 0.1.27** (20/12/2026, tag `v0.1.27`, the user's "Ja, 0.1.27"), not on the Pi yet: scheduled jobs guarded (`main.guarded`), the bot retries its first connection
  (`telegram_bot.py`, `bootstrap_retries=-1`), `tests/test_guarded_jobs.py`; CHANGELOG [Unreleased].
- **Released: 0.1.28** (20/12/2026, tag `v0.1.28`, the user's "Ja, 0.1.28"), not on the Pi yet: demo alarm (Settings -> Demo, `/demo`; `main.demo_alarm`,
  `telegram_bot._cmd_demo`/`_cb_demo`; details in status.md). Not seen in Telegram yet.
- **Also in 0.1.28**: `common.overlap_t`, `common.needed_excess`,
  `tests/test_backtest_overlap.py`, backtesting.md "Limits of the method", docs/alerts.md with the current result
  table, CLAUDE.md facts (private), CHANGELOG [Unreleased]; new `docs/backtest.md` (article, linked in the
  readme under "Learn More").
- **Project review of 20/12** (private: `_archiv/Projektpruefung_2026-12-20.md`): its open points are listed in
  status.md "Open points"; the main one: stop searching a return edge, judge alarms by risk information, rarity
  and plan discipline.
- All 750 tests pass in the `.venv` (about 1 minute). Nothing of 0.1.26 is seen in Telegram.

## 3. Files involved

- `phases.py` (new), `func.py` (`draw_phases`, `PHASE_STYLES`, `beta_phases`), `classes.py` (`BETA_COMMENTS`,
  `beta_section`, `read_beta`, `update_config`), `main.py` (`read_beta` at the start, `changes_link`).
- Tests (private): `tests/test_phases.py` (new), `tests/test_pattern_labels.py`, `tests/test_update.py`.
- Docs: `docs/comparison.md`, `configuration.md`, `alerts.md`, `features.md`, `installation.md`,
  `project-structure.md`, `roadmap.md`, readme, CHANGELOG, `docs/dev/architecture.md`, `decisions.md`,
  `status.md`.

## 4. What changed

- 0.1.25 (20/12/2026): review findings H1, H2, M1, M4, M5, M8, N2 (CHANGELOG).
- After it: see point 2.

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **CRLF files** (`main.py`, `telegram_bot.py`, `CHANGELOG.md`, `readme.md`, `status.md`): patch with
  `newline=''`, check the endings with `file`.
- **Running CaSa on the PC while the Pi runs** gives Telegram "Conflict"; use `/pause` on the Pi first.
- **The Pi takes releases, not pushes:** the update button and `casa-update` take the newest tag, never `main`.
- **Private details in the docs:** check the added lines for holdings before every commit.
- **A flat test series for the phases** still had a daily range from the test's highs and lows: a test without a
  range needs high = low = price.
- **Ideas without an edge** (backtesting.md): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

0. Released in 0.1.31 (the Pi takes it with `/update`; not checked on the Pi): the wording of the messages ("worth a look" /
   "review your position" instead of "potential buy/sell", plan titles "Sell zone reached" and "Ended before
   buying"; decisions.md), `docs/faq.md`, the layers of the docs ("In short", examples, `<details>` on alerts.md and
   configuration.md) and terms explained at first use. Look at alerts.md and configuration.md on GitHub once in a
   browser (the rendered HTML from GitHub's API was checked: 16 folded blocks, none as raw text). 0.1.31 is the
   newest tag (phase band texts shortened); the tags before 0.1.29 are gone from GitHub (history rewritten on 20/12/2026 to remove two old pictures, see status.md; old commit ids are gone, the backup bundle is in `backup/`). The Pi takes 0.1.30 with `/update` as usual (not checked on the Pi). The demo alarm was seen in Telegram. Next: the point of the project review the
   user chooses (status.md "Open points"). The warnings as risk information were tested on 20/12 and failed
   (backtesting.md "Tests so far", `backtests/risk_warnings.py`): do
   not offer it again with another horizon or threshold.
1. The Pi takes 0.1.27 with `/update`; check that config.ini there has `[beta] patterntraining = yes` (moved)
   and config.ini.bak. The short update link shows from the update after 0.1.26.
2. Switch on `phases = yes` on the Pi and look at real alarm and `/analyse` charts in Telegram.
3. The beta mark for the chart patterns (chart tag and the "Pattern:" line) is still open.
4. Still open from before: data-quality stages 3 and 4, a blind comparison of old and new Guide answers (about
   1 USD, only on the user's go), the risk/return picture of the portfolio, new screenshots for the docs.
