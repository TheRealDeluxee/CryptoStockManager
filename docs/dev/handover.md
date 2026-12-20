# Handover for the next session

Read this first in a new session; overwrite it at the end of every session (six points, short). The details
stay in the other files: [status.md](status.md) (state, not seen yet, open points), [decisions.md](decisions.md)
(why), [backtesting.md](backtesting.md) (tests and results), [model-comparison.md](model-comparison.md) (Sonnet
vs. Opus), [architecture.md](architecture.md) (where things are). Nothing personal here (holdings, names,
amounts): the repo is public. Last update: 14/12/2026.

## 1. Goal

- CaSa: alerts, charts and an AI Guide in Telegram for stocks, ETFs, commodities and crypto.
- Current focus:
  - a Guide that a beginner understands on the phone, keeps to the user's strategy (`strategy.txt`), shows only
    what matters for the asset and whose calls are checked against the market over time (Guide journal);
  - honest backtests (Aronson: count every trial, random test of the best);
  - a CaSa that tells clearly when something is wrong (`/status`, log levels).

## 2. Current state

- **Released as 0.1.22** (14/12/2026, tag `v0.1.22`; 0.1.21 the same day, all in `CHANGELOG.md`). New in them:
  - the Guide (File) has no search limit and a section "# Details" below the short answer (`FILE_SEARCH_RULE`,
    `FILE_DETAILS`, `guide_request(details=True)` in `main.py`; `tests/test_prompt_file.py`). Not seen in a real
    answer yet;
  - chart patterns: peaks level also compared with the pattern's height (`PATTERN_LEVEL_HEIGHT` in `func.py`,
    `tests/test_review.py`), after a wrong Bitcoin hourly triple top; checked on the saved patterns;
  - review of all pattern rules (blind check of 24 hourly/crypto charts: 6 clear, 8 borderline, 10 wrong): the
    troughs of a triple at the same level built; the prior-trend rule not built (lost 2 clear charts, the rule
    written down allows 1) - not built;
  - chart patterns only in daily charts of stocks, ETFs and commodities (`func.pattern_charts`, the user's choice
    after an analysis with Edwards & Magee and Lo/Mamaysky/Wang; `tests/test_analysis.py`);
  - the user's trained pattern model from synthetic charts compared with CaSa: not better on real charts, not
    built in (decisions.md, backtesting.md);
  - the pattern test of four variants (backtesting.md, the user's wish: V2 ExtraTrees on their package, V2f on
    FinChaPS, V3 a trained filter, V3r fixed rules, each against CaSa's rules) is done: 260 charts judged blind
    by Claude and, for charts 1-60, by the user with their other AI (60 % agreement; a disagreement counts as
    borderline); run once on 110 test charts - none passes, CaSa's rules stay, nothing changed in the code;
  - verdict buttons below chart patterns (stage 1, the user's wish): **Pattern: clear / borderline / wrong** below
    every chart with a pattern, only with `config.ini [patterns] helptrainingpattern = yes` (added with `no` at
    the start); a tap keeps the chart in `data/pattern_labels/<verdict>/` (`cl.pattern_buttons`,
    `cl.save_pattern_label`, `telegram_bot._cb_pattern`; `tests/test_pattern_labels.py`); below a daily stock
    chart without a pattern "There is a pattern" and the six patterns to choose (`missed/`) or "No pattern"
    (`no_pattern/`). Chart and text as before, no practice charts from the past (the user's choice). Not seen in
    Telegram yet.
  - 0.1.22: "There is a pattern" / "No pattern" also below crypto daily charts (the user's choice; CaSa does
    not search there, the JSON says `searched` False); "Revise: <answer>" takes an answer back
    (`cl.revise_pattern_label`).
  Nothing unreleased on `main`.
- All 632 tests pass in the `.venv` (pandas 3.1; `.venv/Scripts/python.exe -m pytest`, local only). CaSa needs
  Python 3.11 and pandas 3.
- **The Pi runs 0.1.21** (started 14/12 22:38, logfile) with `helptrainingpattern = yes`; the first answer
  ("No pattern" on a stock) is in its `data/pattern_labels`. It has no `.git`, so `/update` does not work there:
  0.1.22 comes only by copying `classes.py`, `main.py` and `telegram_bot.py` over `Z:` and a full restart
  (`/restart` in Telegram is not enough).
- License GPLv3 since 0.1.20 (`LICENSE` = gnu.org text).
- User docs (`readme.md`, `docs/*.md`) describe the current CaSa only: no old versions, old names or conversions
  (the user's wish); history in `CHANGELOG.md` and `docs/dev/`.
- Guide: the tidied request was checked with 9 real Sonnet answers (13/12); the later rule "only what is relevant
  or serious for the asset" is not seen in a real answer. The Telegram line below the answer shows tokens, no
  cost. The model is set in `config.ini [anthropic] model` (the user's file has Sonnet).
- Many 0.1.20 and 0.1.21 features are not seen in real use yet (list in status.md).

## 3. Files involved

- Last session (13/12): `main.py` (Guide template and task, `results_date`, `estimates`, commodities, update way
  back, double tap, VERSION), `func.py` (`estimate_trend`, `results_date_text`, `claude_usage_text`,
  `mask_secrets`, commodities, Yahoo waits), `classes.py` (`[commodities]`), `telegram_bot.py` (pause note,
  `_only_own_chat`), `requirements.txt`, `install_casa.bat`, `image/.../casa-setup`, `LICENSE`; tests (private)
  `test_estimates.py`, `test_commodities.py`, `test_installer.py` and others; all user docs, CHANGELOG, readme,
  decisions, architecture, status, model-comparison.
- This session (14/12): `main.py` (Guide File, `_daily_analysis`), `func.py` (`chart_pattern`, `pattern_charts`,
  `analysis_details`), `classes.py` (`process_data`), tests `test_prompt_file.py`, `test_review.py`,
  `test_analysis.py`, the docs above.
- The user's package `CaSa_Charts_5000` is unpacked in `scratchpad/casa_charts_5000`; scikit-learn for it lives in
  `scratchpad/pylibs` (not in CaSa's `.venv`); `scratchpad/ml_compare.py` and `ml_random.py` run the comparison.
- The pattern test lives in `backtests/results/pattern_ml_test/` (private): `pattern_ml_test.py` (`collect`,
  `sample`), `pattern_ml_fit.py` (the one run; needs `PYTHONPATH=scratchpad/pylibs`), `pattern_ml_describe.py`,
  `cases_37_42_48.py`, `key.pkl`, `sheets/`, `verdicts_claude.csv`, `verdicts_second.csv` (from the user's
  `CaSa_Bewertungen.xlsx`, with the source of each verdict), `labels_final.csv`, `fit_report.txt`,
  `fit_results.csv`, `charts_1-60_map.csv` (chart number to stock and date), `finchaps_sample.npz`.
- Scratch tools (not in the repo): `scratchpad/guide_eval.py` builds the real Guide request for three cases in a
  copy of the user's files and can send it (costs money); `scratchpad/btc_triple.py` and `btc_before_after.py`
  rebuild Bitcoin's hourly patterns from CoinGecko; `pattern_level_check.py` checks a rule on the saved patterns.

## 4. What changed

- 0.1.20 (13/12/2026): gold as `[commodities]`; Guide with analysts' estimates, results date, each rule once and
  only what matters; dividends and the split by sector and currency; quality within the sector, financial
  companies; Telegram keeps messages and `/pause`; Yahoo, update and security fixes; pandas 3 and Python 3.11;
  GPLv3; docs without old versions.
- 0.1.19 (12/12/2026): files in `data`, quality against a fixed list, messages for beginners, RSI as TradingView,
  clear chart patterns, exchange rate at the day's end, volume profile with Binance's day range.

## 5. What failed and why (do not repeat)

- **Python in a Bash heredoc:** `\n` inside strings was mangled. Write the script with the Write tool.
- **Printing € or emoji** without `PYTHONIOENCODING=utf-8` stopped a script (cp1252).
- **CRLF files** (`main.py`, `telegram_bot.py`, `CHANGELOG.md`, `readme.md`, `status.md`): patch with
  `newline=''`, check the endings with `file`.
- **Running CaSa on the PC while the Pi runs** gives Telegram "Conflict"; use `/pause` on the Pi first.
- **"/update brings the push to the Pi"** was wrong twice: the Pi has no Git copy, only copying over `Z:` works.
- **A higher word limit for the Guide** (500 instead of 350) made the answers longer (13/12): keep 350.
- **Private details in the dev docs:** a held stock and the user's commodity were named in decisions, status and
  handover; found before the commit (13/12). Check the diff for holdings before every commit.
- **Absolute limits on hourly charts:** a 3 % "same level" taken from daily charts let a pattern through whose
  peaks differed by half its height (Bitcoin, 14/12). Limits need to fit the pattern's own size.
- **Mendeley Data files** (`data.mendeley.com/public-files/...`) refuse automated reading (403); the dataset page
  and `public-api/datasets/<id>` work.
- **Pattern models trained on synthetic charts** (the user's package, FinChaPS): clean waveforms without a trend
  before them; on real charts they found about half of the clear patterns and would report on 19-55 % of all days
  (14/12). Do not offer them again without a new idea.
- **Ideas without an edge** (chart pattern breakouts, pull-back to the 200-day average, sideways filters,
  Cross-EMA Buy, Negative-5, 100-day low/high, dip buying, trend turn with a stop): do not offer them as signals.

## 6. Next step

Waiting for the user - ask, do not assume:

-1. Data-quality review of 20/12 (status.md, report in `_archiv/data_quality/`): stage 1 (VROC5, filler rows,
   running trading day) only on the user's go. Imager 2.x greys out customisation for the custom image:
   the guide now names Imager 1.8.5 with a screenshot of its settings (20/12, pushed on the user's word).
0. 0.1.22 is committed, tagged and pushed (the user's word, 14/12). The Pi collects answers with 0.1.21
   (crypto buttons and Revise after its update to 0.1.22, point 1); stage 2 (train on the PC from about
   300-500 verdicts, registered blind test) only when enough are collected. The trained models stay out of CaSa
   (decisions.md). The second judge's handover (`CaSa_Gesamt.pdf`, user's Downloads) also asks for a later round: judge form, trend
   before, the move after the last point and the breakout separately; regression cases 37 (CaSa does not report
   it - fine), 42 (CaSa still reports a double bottom in a sideways range, both judges: wrong) and 48 (forming,
   breakout 5 days later - fine); fresh charts, no overlap with these. Not started: a new rule needs its own
   registered test (backtesting.md).
1. The Pi to 0.1.22 (the three files over `Z:`, only when the user asks, then a full restart; no `/update`). Then check there: the start
   line "CaSa 0.1.22", the buttons below a crypto daily chart and "Revise", `/pause` and the "Telegram active
   again" note, a commodity in the analysis, a Guide answer (language question, estimates, results date, length).
2. A test of the new Guide answer rule with 3 real answers (about 1 USD) - only on the user's go.
3. `/portfolio` stays (the user asked for alternatives: `/holdings`, `/pnl`; no choice yet).
4. Offered, not answered: the tracebacks of the 7 bot stops on the Pi (21/11-12/12); "NET AMOUNT" in
   `/transactions`; the 200-day distance in the native currency in the prompt; a backtest of Magee's Basing Points
   stop against Cross-EMA Sell.
5. New screenshots for `docs/telegram_message.png` and `docs/trading_result.jpg`; the Pi image of 12/12 is not
   flashed or uploaded (`gh` is not logged in on the PC).
6. The next release only when the user asks ("Yes, 0.1.x").
