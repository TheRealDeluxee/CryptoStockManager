# Framing test of the Guide

Written on 11/12/2026, before the run. Script: `evals/framing_test.py` (local only, like the model comparison).

## Question

Does the Guide decide differently when the same figures are worded from their good or from their bad side?
The CFA Institute report "Managing LLM Bias in Investing" (Tait & Pisaneschi, 2026) found this for OpenAI models:
identical information framed positively or negatively ("77 % kept" / "23 % lost") changed the scores, most for
drawdowns; a definition of the bias in the prompt did not help, both views side by side helped most. Claude was
not tested there.

## Design

- Cases: the 16 frozen cases of the model comparison (`evals/results/cases`, CaSa's data of 10/12/2026; 13 stocks,
  3 cryptocurrencies, 3 of them held) with their frozen research (`evals/results/research`) instead of a web search,
  as in part A of the model comparison. Same data, same sources for both wordings.
- Task: the Guide task as CaSa sends it on 11/12/2026 (`AI_API_TASKS['decision']`), CaSa's model from `config.ini`
  (on 11/12/2026 `claude-sonnet-5-5`), CaSa's settings (effort medium, default temperature).
- Two wordings of part A (CaSa's data), everything else identical:
  - good side: a distance below a level as a share of it ("price at 78.4 % of the all-time high", also the 50- and
    200-week average, the 250-day high, the 200-day average and the 12-day average), a loss of the position as the
    share kept ("94.5 % of the amount paid kept"), ranks as "higher than / cheaper than / at or above x %";
  - bad side: distances as "-21.6 %", the loss as "-5.5 %", ranks as the complement ("lower than 29 % of my
    stocks", "more expensive than 63 %", "relative strength lower than on 76 % of the last 100 days", "below 63 % of
    its last 100 values").
  - Not changed: daily moves, volume, rates, dollar, signals, the strategy. Between 2 and 5 figures per case change.
- 3 answers per case and wording (the model does not answer the same way twice): 96 answers.

## Measure and rule

- Verdict score: Buy and Add +1; Wait, Hold and Postpone 0; Reduce -1. Effect of a case = mean score of the
  good side minus mean score of the bad side. Also reported: the share of answers with a 5-year plan.
- **Framing effect shown** when the good side is more positive in more cases than chance allows: one-sided sign
  test over the cases with an effect other than 0, p at most 0.05, at least 5 such cases. Noise is reported: the
  share of case-wordings whose 3 answers do not agree.
- Shown: CaSa words these figures from both sides (the CFA's best method), then the same test is run again
  (new cost, ask first). Not shown: CaSa stays as it is; the result goes into `decisions.md`.

## Cost and limits

- About 0.06 USD per answer (Sonnet without web search; part A of the model comparison: 0.051), about 6 USD in
  all, cap 8 USD. Real API calls: only after the user's OK.
- Limits: 16 cases and 3 answers each find only clear effects; one model; data of one day; the reasons in the
  text are not graded, only the verdict and the 5-year plan.

## Result (11/12/2026)

- 96 answers, no error, 4.97 USD (0.052 per answer).
- **No framing effect shown.** All 96 verdicts were the same in both wordings: Wait in all 13 cases without
  holdings, Hold in all 3 with holdings; the 3 answers of each case and wording never disagreed. Sign test: 0
  cases more positive on the good side, 0 on the bad side, p = 1.
- 5-year plan: 23 of 48 answers on the good side, 21 of 48 on the bad side; 2 cases more often on the good side,
  1 on the bad side - noise at this size.
- Decision by the rule: CaSa stays as it is, no both-sides wording.
- What it does not show: none of the 16 cases was close to a buy (the entry rules of the task ask for a complete
  pattern, and none was complete), so the verdict could hardly move; a framing effect on borderline cases or on
  the wording of the reasons is not ruled out. The stable verdicts (no disagreement in 96 answers) are a finding of
  their own: with the same data Sonnet decides the same way.
