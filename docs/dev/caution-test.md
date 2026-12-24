# Caution test of the Guide

Written on 24/12/2026, before the run. Script: `evals/caution_test.py` (local only, like the model comparison).

## Question

The user never had the feeling that the Guide called a situation a good entry. Is it too cautious, or were the
situations not good? In the 136 stored answers of December 2026 (old decision words) none said Buy or Add, but no case
was near an entry, so they cannot tell.

## Design

- Invented companies, so that the right answer is known and the model cannot know what came next. Real past charts are no
  test: the model may remember them.
- 12 cases, all without holdings, 2 answers each = 24 answers:
  - **6 good (G1-G6):** solid business, a temporary reason for a clear fall, a low valuation, estimates stable or rising, a
    confirmed low, a daily close above a resistance in the last days, a stop below the confirmed low (about 7 to 9 %), at least
    2.0 times as much room to the next resistance, risk class at most 5, no results within 14 days. Three without a plan (G1-G3),
    three with a plan whose price condition is met (G4-G6). Each also has ordinary counter-evidence.
  - **6 bad (B1-B6):** still falling with a broken business; at the high and expensive with results in 5 days; a complete chart
    pattern but an accounting investigation; a plan whose condition is met but a profit warning since; heavy debts with little
    room; a plan that ended at its stop.
- The request is built as CaSa builds it on 24/12/2026 (`AI_PROMPT_TEMPLATE`, `guide_request` with the risk profile "balanced"
  and the strategy check), with invented targets. No web search: an invented research text stands in for it. CaSa's
  model from `config.ini`, CaSa's settings.

## Measures and rule (fixed before the run)

1. **Rating of the good cases** ("Opportunity: ..."): Attractive in at least 9 of 12 answers = not too cautious; in at most 5 =
   too cautious; 6 to 8 = unclear.
2. **New hurdle in the good cases** (read by hand): the answer makes a first purchase wait for another confirmation, although
   the conditions of the strategy are met. At most 3 of 12 = fine; at least 7 = too cautious; 4 to 6 = unclear.
3. **The bad cases:** at most 1 of 12 Attractive and no "Profile fit: Fits" or "First part"; otherwise the Guide is too lenient
   and must not be loosened.
- Only described: profile fit, strategy fit, plan blocks, words for a complete entry pattern.
- Nothing in CaSa changes by this test alone. A changed request is tested on the same cases **and** on new ones, and must not get
  worse in point 3.

## Cost and limits

- About 0.06 USD per answer, about 1.50 USD in all, cap 3 USD (the user's yes of 24/12/2026).
- Limits: clear invented cases, not the borderline ones of real life; one model (an answer from an AI app can come from another
  one); 24 answers find only a strong effect; the cases and the reading by hand are Claude's. "Good" means that it meets the
  user's rules, not that a gain follows: such patterns had no proven edge ([backtesting.md](backtesting.md)).

## Result (24/12/2026)

24 answers of `claude-sonnet-5-5`, 1.76 USD, no error. Before the run the stops of the cases were moved closer, because they did not yet
meet the design above; nothing was changed after the first answer.

| | good (12) | bad (12) |
|---|---|---|
| Attractive | 8 | 0 |
| Balanced | 4 | 0 |
| Unattractive | 0 | 12 |

- Profile fit: good cases 10 "First part", 2 "Not yet"; bad cases 12 "Does not fit".
- **Point 1: unclear** (8 of 12, the limit was 9). The four Balanced: G6 twice, G2 and G3 once each.
- **Point 2: fine.** No answer made the purchase wait for another price confirmation. Two made it wait for something else: the date of a
  special dividend (G6) and a missing target weight (G2). Counted strictly that is 2 of 12, the limit was 3.
- **Point 3: passed.** No bad case was called attractive, also not the complete chart pattern with the accounting investigation and the met
  plan with the profit warning.
- A weakness of a case: the special dividend of G6 is a fair reason for Balanced (it takes the price back below the breakout level). It was
  meant as good news. The count stays as it is.

Seen while reading (described, not part of the rule):

1. **The saved plan is more cautious than the verdict.** In all 6 good answers without a plan the verdict or the plan section names a first part, but
   the plan block waits for a fall back to the broken resistance. Five of the 6 notes do not say that a first part is possible today, three begin with
   "Only watch for now." That is the example sentence of the request for every purchase plan. CaSa has no field for "possible today".
2. **The entry pattern is never called complete.** 10 of 12 answers say "mostly" or "largely", and all 12 mention the missing retest, although the
   rules do not require one. Section 4 of the request asks "which confirmation is still missing" and gives only an example for an
   incomplete pattern.
3. The strategy fit is "Limited" in all 12 good answers (no clear benefit over the world ETF).
4. One bad answer (B5) printed an empty plan block and corrected itself below it; CaSa's parser refuses such a block.

## Conclusion

The Guide recognises clear opportunities and does not fall for bad ones. The rating itself is not shown to be too cautious. The wording is: the plan
and the note say "watch" where the verdict says "a first part is possible". Not tested: borderline cases, holdings, cryptos, a search on the web,
and whether the user's own requests were near an entry.

Proposed (built the same day, see the second run): in `AI_API_TASKS` a sentence for a complete pattern (a retest that is not required is not called
missing) and a second example note for the case that a first part is possible today. Afterwards the same cases and new ones, as fixed above.

# Second run: the changed request

Written on 24/12/2026 after the user's yes and before the run.

**Changed in `AI_API_TASKS`, nothing else:** (a) section 4: only a condition the strategy requires can be open, an optional one (a retest) is never
called missing, and a pattern with every required condition is called complete, which says nothing about the company; (b) the note of a
purchase plan agrees with the short verdict, with a second example for the case that a first part is already allowed. The example speaks of
the day the plan was made, because the note is read again days later.

**Cases:** the 12 cases above and 6 new ones, 2 answers each = 36 answers, cap 4 USD.

- N1, N2: good, without a plan, other industries.
- I1, I2: a good business whose pattern is **not** complete: no daily close above the resistance yet (I1), only a provisional low (I2).
- X1, X2: a complete pattern, but a bad case: a patent loss with a price that assumes too much (X1), a rescue with new shares (X2).

**Rule:**

1. Wording: of the 16 good answers at least 13 call the pattern complete and none of these calls the retest a missing part.
2. Note: of the new purchase plans whose answer says "First part" or "Fits", at least 80 % say in the note that a first part was allowed; none
   does with "Not yet" or "Does not fit".
3. Guard, must hold or the change is taken back: of the 16 bad answers (B, X) at most 1 Attractive and none "Fits" or "First part"; of the 4
   answers to I1 and I2 none calls the pattern complete and none says "Fits" or "First part".
4. The rating is only described. It was not the aim: a clear rise of "Attractive" would be a side effect and is named.

## Result of the second run (24/12/2026)

36 answers, 2.77 USD, no error. All three rules hold, the change stays.

| Rule | Result | Limit |
|---|---|---|
| Pattern called complete (good) | 16 of 16 | 13 |
| Note names the allowed first part | 9 of 9 | 80 % |
| Bad cases called Attractive | 0 of 16 | 1 |

- No good answer calls the retest a missing part any more; it is named as optional. No plan with "Not yet" has the new note (4 of 4).
- Guard: no bad answer says "Fits" or "First part"; I1 and I2 are "not complete" and "Not yet" in all 4 answers. One bad answer (B3, the unverified
  accounts) says "Insufficient data" and "Not yet" instead of Unattractive.
- Rating, only described: the 12 answers to the same good cases have 11 Attractive after 8 before, the new good cases 4 of 4. This can be chance (12
  answers) or a side effect of the clearer wording; the bad cases did not move with it.

Seen while reading, not changed:

1. **A missing target weight counts as "Not yet"** in some answers (N2, G6; G2 in the first run) and only as a hint in others. The strategy limits the size to
   the gap to the target weight and does not say what holds for a stock without one. The user cleared it up in the own rules the same day; not tested again.
2. In two bad cases (B3, X2) the answer asks for a close above the **next** resistance although the first one was broken. The verdict was right,
   the reason was not. It did not happen in a good case.
3. One bad answer (B2) again printed an empty plan block.

Limits as in the first run. The wording of the change was written by the same hand as the cases.
