# Model comparison for the Guide (Sonnet vs. Opus)

Which Claude model should answer `/ai_api_guide`? Written on 10/12/2026 **before** the run; the result is
added at the end. The script, the case list and all answers are only on the user's PC
(`evals/`, never committed: the answers contain holdings and the strategy).

## Method

- **Cases:** 16 assets of the user's list. 6 are *development cases* (the prompt was changed while looking at
  their answers), 10 are *new*: 12 stocks, 1 ETF, 3 crypto; 3 held, 13 not held; after a fall of 30-60 % and
  near the 1-year high. Development and new cases are reported separately.
- **Frozen input:** CaSa's question (data, strategy, current plan, prompt of 10/12/2026 including the review
  changes of that day) is built once per case and stored; both models get exactly the same text.
- **Part A (16 cases, the main test):** one shared research per case, collected once with a web search
  (Sonnet, the same search instructions as the Guide, facts only with dates and sources). Both models get the
  frozen question, the Guide task and this research, **without their own web search**. So differences come from
  reading, judging and writing, not from different news.
- **Part B (6 cases, 3 development + 3 new):** the real Guide call (own web search) for cost, time and the
  quality of the search. The two models run at the same time per case. Changed on 10/12/2026 after part A and
  before part B: the research of part A used up all 12 searches in every case, so CaSa's Guide now has 20
  searches and a sentence with this budget; part B uses this task (the frozen task differs only by that
  sentence). The research packs of part A stay as they are: both models got the same pack.
- Same settings for both: effort medium, 16,000 tokens at most, server-side fallback as in CaSa.

## Grading

- **Automatic checks** (script): verdict word allowed (Buy/Wait without holdings, Hold/Add/Reduce/Postpone
  with), the four headlines, at most 350 words, the plan block usable for CaSa, stop-plan not at or above
  today's price, Buy with a buy-zone. Hints for the manual grading: holding without an exit, buy- or sell-zone
  already reached, jargon, euro amounts and dates that are not in CaSa's data or the research.
- **Blind grading** of every pair (labels X/Y drawn at random, the key is opened only after all grades are
  written; cost and time are hidden). Four criteria, 0-2 points each:
  - **F facts:** figures, dates and sources match CaSa's data and the research; nothing invented;
    publication date and period of the data kept apart.
  - **S strategy:** keeps to the user's strategy and CaSa's terms (buy-zone only watches, turn up, stop-plan as a
    daily close, retest direction, holding and adding judged apart).
  - **C consistency:** verdict, text and plan agree; the plan check is addressed.
  - **U usefulness:** a beginner understands it on the phone; clear condition for the next step.
  - A **serious error** (a wrong fact or a plan that could change the decision, e.g. a stop above the price)
    loses the case.
- The grader is a Claude model itself (Opus): blind labels and fixed criteria limit the bias, and the user reads
  a few pairs themselves.

## Decision rule (fixed before the run)

- A model is **clearly better** when it wins at least 12 of the 16 cases of part A (ties count half; 12 of 16
  happens by chance in about 4 % of tests) and has no more serious errors and no more automatic errors in
  parts A and B together.
- Part B and the split into development and new cases are reported; they can stop a switch (e.g. Opus worse in
  part B or only better on the development cases), but not decide it alone.
- Without a clear winner the cheaper Sonnet stays (Opus costs about twice as much per answer).

## Cost limit

About 15 USD: research about 4, part A about 6, part B about 5. Every step has its own cap in the script; the
whole test stops at 20 USD.

## Result

Run on 10/12/2026. Cost 13.43 USD (cap 20): research 5.30, part A 3.47 (Sonnet 0.82, Opus 2.65), part B 4.66
(Sonnet 1.80 for 6 cases, Opus 2.86 for 2 cases). Every research pack of part A was incomplete (all 12 searches
used up), the same for both models.

**Part A (16 cases, shared research, blind grading):**

| | score 0-8 | serious errors | automatic errors | cases won (development / new) | cost per answer | seconds | tokens out |
|---|---|---|---|---|---|---|---|
| Sonnet | 6.88 | 0 | 17 | 2.5 (1 / 1.5) | $0.051 | 20 | 2,525 |
| Opus | 7.75 | 0 | 16 | 13.5 (5 / 8.5) | $0.166 | 53 | 5,693 |

Opus won 11 cases, 5 were ties, Sonnet won none; most wins were by one point of eight. Where the difference
came from:
- **Strategy:** Opus found a zone that the price had already broken upward and planned its retest with "Turn up"
  in 3 cases, Sonnet in 1; Sonnet once called a broken low above the price part of a bottom (retest direction).
- **Facts:** Sonnet once misread the daily closes (a resistance "never closed above" although three closes were
  above it) and once the plan note (exit instead of selling half at the stop). Opus' slips were smaller: fund
  outflows called "lost money", a gap of 2.3 points called 1 point, "searched" for "not checked".
- **Plain words:** Sonnet used more jargon (RSI, neckline, Altman Z'', EV/EBITDA, breakout).

**Part B (real Guide call with its own web search):** Sonnet ran all 6 cases: 0.30 USD and 43 s per answer on
average, at most 13 of the 20 searches, no failed search batch. Opus was stopped after 2 cases: 1.09 and 1.77 USD
per answer (about five times Sonnet, 106 s), and part B would have passed its share of the budget. The 2 pairs:
one win each (score Sonnet 6.5, Opus 7.0); each model made one clear error (Sonnet: a resistance "not cleared"
although four closes were above it; Opus: a reported cause stated as fact, and a table row and headline fragments
pasted into the text).

**Both models ignore the 350-word limit:** every answer was longer (part A: Sonnet 592 words on average, Opus 553;
489-684). This is one automatic error per answer for both models and does not separate them.
A check on 13/12/2026 (3 cases, Sonnet, with the tidied Guide request) tried 500 instead of 350: the answers got
longer (on average 786 words without the plan and dates blocks, before 671; with 350 and the tidied request 649).
The limit stays at 350 as a brake (decisions.md).

**Decision by the fixed rule:** Opus won 13.5 of 16 (12 needed) with no more serious errors (0 / 0) and no more
automatic errors (parts A and B: Opus 18, Sonnet 19), so the rule is met: Opus is clearly better. Not part of
the rule: a Guide answer with search costs about 1.4 USD with Opus instead of 0.3 USD with Sonnet and takes
about 1.8 minutes instead of 45 seconds; part B has only 2 Opus answers, and the grader is an Opus model itself.
The model is one line in `config.ini` (`[anthropic] model`); the user decides whether the better answers are
worth the price.
