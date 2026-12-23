# Concept: MCP interface and Analysis Diary

[← Back to the roadmap](../roadmap.md)

**Status:** idea, backlog<br>
**Priority:** a later extension<br>
**Written down:** 23/12/2026<br>
**Built so far:** nothing. No code, no dependency and no decision about the technology.

This page keeps the idea so that work can start here later, also by someone who does not know the conversation behind it.
Sections 1 to 10 are the idea of CaSa's author. Sections 11 to 14 are the review: what exists already, open questions, risks
and suggestions. They are proposals, not decisions.

## 1. The idea

MCP (Model Context Protocol) is an open standard: an AI assistant can call functions of another program through it. CaSa could
offer its analysis this way, so that assistants such as Claude or ChatGPT can read it.

- **CaSa calculates.** All figures and all detection stay in CaSa.
- **The external AI judges.** It checks, researches, compares and gives a second opinion.
- **The diary remembers.** Every comparison is kept and checked against what happened later.

The aim is a loop: analyse → compare → document → check → learn → improve → test again.

The question behind it: do an extra AI review, outside analysts and new detection rules bring a **measurable** benefit over the
CaSa of today? CaSa's principle stays: it supports the user, and the user makes the decision.

## 2. The first version: one function

`get_analysis(ticker)`, for example `get_analysis("SAP.DE")`, returns:

- the existing AI Guide request with all its figures;
- CaSa's own chart with all marks;
- a neutral chart: price and volume, no interpreting marks;
- the time of the analysis and the date of the data;
- the version of CaSa and of the detection rules.

It reuses the existing Guide and chart code and adds as little calculation as possible. Another function comes only when there is
a concrete need.

## 3. Use 1: an independent check of CaSa's detection

**What is checked:** market phases, trend, chart patterns, situations, bottoms and tops, support and resistance, breakouts and
failed breakouts, retests, volume and Chart Activity.

**The order matters:**

1. The AI sees only the neutral chart and writes down what it finds.
2. Only then does it get the full Guide request and the chart with CaSa's marks.
3. Both results are compared.

Otherwise the AI would lean towards CaSa's answer. How this order can be enforced is open (section 12).

**The comparison answers:**

- What did both find?
- What did CaSa miss, what did the AI miss?
- Where do they read the same chart differently?
- Which reading is better supported by the data?
- Which improvement of a rule could follow from it?

The AI is a second opinion, not the correct answer.

## 4. Use 2: outside analysts

Selected finance channels on YouTube, analysts and perhaps later other media such as TikTok could be evaluated regularly. The
external AI would read the transcripts through other connectors; CaSa does not fetch them.

1. Check the selected channels for new videos.
2. Read the available transcripts.
3. Find the companies and securities discussed.
4. Extract statements, arguments and forecasts.
5. Get CaSa's analysis through the interface.
6. Compare both.
7. Write the result into the diary.
8. Follow the price and the business afterwards.

**What is recorded:** arguments for buying and selling, the investment thesis, valuation, chart reading, price targets, time
horizon, chances and risks, assumptions and possible errors, and information CaSa does not consider yet.

These statements are judged on their own. They have no influence on CaSa's scores or alarms.

## 5. The Analysis Diary

Every check is saved automatically in a fixed structure. Over time this becomes a record of experience.

- **Two forms:** one for programs (JSONL or SQLite are candidates) and one for people (Markdown summaries). Open.
- **Nothing is overwritten.** The first judgement stays as it was; later findings are added as a new entry.
- **Traceable:** the original data, charts, sources, model versions and prompt versions are kept.
- **Local only:** the diary never goes into the public repository.

**Example of an entry** (invented figures)

```text
date         23/12/2026
company      SAP (SAP.DE)
price        200.00 EUR
source       YouTube / external AI
version      0.1.42b6
CaSa         possible bottom
AI           bottom not confirmed yet
outside view turn expected
agreement    partly
differs in   what "confirmed" means
horizon      3 months
result       open
idea         check the conditions
```

### The check afterwards

After 5, 20, 60, 120 and 250 trading days, always measured against the **horizon named at the start**:

- Which judgement was closer? What did the situation become?
- Was a pattern confirmed or did it fail? Was a price target reached?
- How large were the losses and gains on the way?
- How did the asset do against a suitable index?
- Would the AI review have improved the first decision?
- Was the outside information helpful, neutral or harmful?

## 6. Statistics

Questions for later:

- How reliable is CaSa per phase, pattern and situation? What does it often get wrong or miss?
- In which situations is the AI more reliable?
- Which outside sources help, and which add nothing?
- Do CaSa and the AI together lead to better decisions?
- Which changes of a rule are worth a test?

**Two things are never mixed:**

**Detection quality**<br>
Was the situation described correctly, with the data of that day?

**Forecast quality**<br>
Did the judgement bring a measurable benefit for what came later, or for the decision?

A correctly detected pattern can still go wrong, and a wrong analysis can be lucky. So the statistics need comparison groups,
large enough samples, comparison with chance and data held back for the final test. Failed forecasts are recorded in full.

## 7. Machine learning

A later option, once there are enough good and independent data. Possible uses: better detection of situations and phases, typical
misreadings, the value of further factors, the reliability of sources, the comparison of rule versions, unknown relations.

The first stage stays with rules that can be explained. The AI **never changes CaSa's rules by itself**: a proposal is checked,
tested and released by a person.

## 8. Security and privacy

The interface would be part of the public version of CaSa. The conditions:

- optional and switched off by default; nothing to install for users without it, no extra infrastructure;
- each user connects only their own CaSa;
- read only, and only the released analysis functions; no buying or selling;
- no access to keys, tokens or settings files;
- holdings and strategy are left out unless the user releases them explicitly;
- no free commands and no access to arbitrary files;
- limited access, a log and safe authentication;
- Telegram works as before.

The external AI gets no free write access through the reading interface. How a result gets into the diary needs a separate,
controlled way (section 12).

Transcripts and other outside texts are untrusted data. Instructions inside them must not start anything.

## 9. Ways to run it

**A. Local (preferred first step)**<br>
For Claude Desktop or another local MCP program. Not reachable from the internet, simple to set up.

**B. Remote (optional)**<br>
On a Raspberry Pi or an own server, for automatic analyses by a cloud AI without a PC that is always on. Needs authentication and,
if possible, no open port in the router.

**C. CaSa calls the AI**<br>
CaSa starts the review itself through the provider's API. No reachable interface; costs, privacy and upkeep are judged separately.

What each AI provider really supports is checked before anything is built.

## 10. Possible stages

1. Optional local MCP adapter
2. Guide request and charts
3. Independent check by the AI
4. Analysis Diary
5. Automatic check afterwards
6. Video transcripts
7. Statistics and comparison of sources
8. Optional automatic remote operation
9. Machine learning

The order is a proposal.

## 11. What CaSa has already

Checked in the code on 23/12/2026 (beta 0.1.42b6). Reuse these instead of building them a second time.

**Guide request**<br>
`_ai_question` and `guide_request` in `main.py` build one text for the API and for the file for an AI app. The text can hold the
position, the target weight, the plan, the user's rules, the risk profile and the shares of other stocks. The privacy switch hides
amounts, not these parts. A version without personal data does not exist yet.

**Chart**<br>
`plot_and_save` in `func.py` draws the chart with averages, bands, zones and marks. A neutral version does not exist yet.

**Alarm journal**<br>
`alarm_journal.csv`: the result of each alarm after 20 and 60 trading days against its index, after costs.

**Guide journal**<br>
`guide_journal.csv`: rating, model, price and plan of each Guide (API) answer, with the result after 4 and 13 weeks, the lowest and
the highest price on the way. The diary should extend this idea, not run a second calculation next to it.

**Verdicts on patterns**<br>
`pattern_labels/`: the user's own verdicts on drawn chart patterns (beta). They are human references for detection quality.

**Rules for tests**<br>
[backtesting.md](../dev/backtesting.md): rules written down first, every trial counted, comparison with chance, costs. The same rules
apply to the diary.

**Comparison of two AI models**<br>
[model-comparison.md](../dev/model-comparison.md): frozen input, blind grading, criteria fixed before the run. A model for section 3.

**Related entries of the [roadmap](../roadmap.md):** "Pattern detection with a trained model" and "Cross-check with TradingView".
Under "Not planned", tracking X/Twitter was turned down because posts are hard to evaluate. Section 4 has the same
difficulty and needs an answer to it.

## 12. Open questions

**How is the order "neutral first" enforced?**<br>
A request to the AI is not enough: it can call the full version at any time. Candidates: two modes of the function where the full
version is given only after a first judgement was handed in, or two separate conversations.

**One function or two?**<br>
"Only one function", "read only" and "saved automatically" do not fit together. Someone has to write the AI's judgement down.

**What does "neutral" mean exactly?**<br>
Averages and bands are calculated, not interpreted: in or out? Are name, symbol and dates hidden? With an old chart the
AI may know what happened next.

**How does CaSa answer without side effects?**<br>
`single_daily_analysis` sends messages to Telegram. A request from outside needs a way that only calculates, and must not disturb the
two running processes or use up the limits of the data providers.

**What is the version of a detection rule?**<br>
CaSa has one version for the program, none for single rules. Is that enough?

**Which clients work with which way of running it?**<br>
Local or remote, pictures in the answer, time limits, scheduled runs, costs: to be checked with the provider's documentation at that
time.

**Which package?**<br>
A new dependency must be optional, pinned to a version and checked with `pip-audit`.

**How much space does it need?**<br>
Charts and data of every check on the memory card of a Raspberry Pi, and how long they are kept.

**May transcripts be used?**<br>
Terms of the platforms, copyright and the data protection of named persons. A ranking of real people would need special care.

## 13. Risks

- **Too few cases.** Situations of one week often belong to the same market move and count as one. For one asset or one channel,
  years can pass before a result means anything. The backtests show how small an effect can stay invisible
  ([Limits of the method](../dev/backtesting.md#limits-of-the-method)).
- **Many questions at once.** Many sources, patterns and horizons always produce an apparent winner by luck.
- **Agreement is not proof.** CaSa and the AI see the same prices. Both can share the same error.
- **The AI varies.** The same chart can get another answer tomorrow or after a change of the model.
- **Reading a picture is imprecise.** An AI can misread prices and lines in a chart; figures as text would help.
- **Hidden instructions.** A transcript can try to steer the AI. The AI may have other tools connected that CaSa does not control.
- **Personal data leaves the house.** What the AI reads goes to its provider. New data or a new receiver need the user's consent
  and an entry in [PRIVACY.md](../../PRIVACY.md).
- **Remote access is the largest step.** Until now CaSa accepts no connection from outside. Way B would change this and needs its
  own security review.
- **Upkeep.** Standard, clients and platforms change; an optional part must not hold up CaSa itself.

## 14. Suggestions

1. **Try it by hand first, without MCP.** Give an AI about 30 neutral charts, note its answers, then compare them with CaSa and
   with a person's verdict. This costs little and shows whether the idea is worth an interface.
2. **Write the test down before it starts:** questions, criteria, number of cases, and the result at which the idea is dropped.
3. **Diary before interface.** The records are the valuable part, and only cases from that day on count. Start with few
   fields.
4. **Measure detection against people, not against the AI:** a person's verdict without CaSa's names, as with the pattern
   buttons.
5. **Ask some charts twice.** If the AI contradicts itself, its second opinion is worth less.
6. **A narrow way to save:** a second function that can only add an entry with fixed fields and a maximum length. It cannot
   change or delete anything, and it is switched on separately.
7. **Personal data out by construction:** build the text for the interface from market data only, instead of removing parts from the
   Guide request.
8. **Same horizons as the journals first** (20 and 60 trading days), more only when a question needs them.
9. **Outside analysts last,** after the check of CaSa's own detection has shown a benefit.

## 15. How to continue

1. Read this page, then "Limits of the method" in [backtesting.md](../dev/backtesting.md#limits-of-the-method).
2. Ask CaSa's author whether the trial by hand (section 14, point 1) should come first.
3. Answer the open questions of section 12 that the chosen step needs, and note them in [decisions.md](../dev/decisions.md).
4. Build nothing before a clear go for that step.

[← Back to the roadmap](../roadmap.md)
