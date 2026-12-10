"""Sonnet vs. Opus for the Guide (/ai_api_guide): the same frozen cases for both models.

Method and decision rule: docs/dev/model-comparison.md (written before the run).
Part A: both models answer CaSa's frozen question with one shared research (collected once with a web
search), without their own search - the same data and sources for both. Part B: a few cases in the real
mode (own web search) for cost, time and the quality of the search.

Steps (each can be repeated; finished parts are kept, so a stopped run continues):
  python evals/model_compare.py freeze                 CaSa's question for every case (no API cost)
  python evals/model_compare.py research --cap 6       one shared research per case (web search)
  python evals/model_compare.py run --model claude-opus-5-5 --part A --cap 8
  python evals/model_compare.py check                  automatic checks and blind files X/Y for grading
  python evals/model_compare.py report                 after the blind grading: results per model
The case list and all results are private (holdings, strategy): evals/results/, never committed.
"""
import argparse
import configparser
import datetime
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import classes as cl  # noqa: E402
import func  # noqa: E402
import main  # noqa: E402

OUT = os.path.join('evals', 'results')
CASE_LIST = os.path.join(OUT, 'case_list.txt')   # lines: type symbol group(development|new) partB(yes|no)
MODELS = ('claude-sonnet-5-5', 'claude-opus-5-5')
RESEARCH_MODEL = 'claude-sonnet-5-5'   # the shared research; both models then read the same text
HEADLINES = ('Why', 'What speaks against it', '3-month plan', '5-year plan')
VERDICTS = {False: ('Buy', 'Wait'), True: ('Hold', 'Add', 'Reduce', 'Postpone')}
JARGON = ('EPS', 'P/E', 'EMA', 'SMA', 'RSI', 'ATR', 'higher low', 'breakout', 'tranche', 'neckline')
LOG = os.path.join(OUT, 'run_log.txt')
_lock = threading.Lock()


def log(message, level='INFO'):
    """func.log_print replacement: this script must not write into CaSa's logfile."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {level:5}  {message}"
    with _lock:
        print(line, flush=True)
        with open(LOG, 'a', encoding='utf-8') as file:
            file.write(line + '\n')


func.log_print = log


def path(*parts):
    full = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


def load(file):
    with open(file, encoding='utf-8') as handle:
        return json.load(handle)


def save(file, data):
    with open(file, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)


def cases():
    rows = []
    for line in open(CASE_LIST, encoding='utf-8'):
        if line.strip() and not line.startswith('#'):
            kind, symbol, group, part_b = line.split()
            rows.append({'id': f"{len(rows) + 1:02d}", 'type': kind, 'symbol': symbol, 'group': group,
                         'part_b': part_b == 'yes'})
    return rows


def frozen(case):
    file = path('cases', f"{case['id']}.json")
    return load(file) if os.path.exists(file) else None


def api_key():
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    config.read('config.ini', encoding='utf-8-sig')
    func.anthropic_api_key = config.get('anthropic', 'api_key', fallback='').strip()
    if not func.anthropic_api_key:
        sys.exit('No Claude API key in config.ini [anthropic].')


# ---------------------------------------------------------------- 1. freeze CaSa's question

def freeze():
    # the current default template (ai_prompt.txt is not touched; it is replaced the same way at CaSa's start)
    main.update_ai_prompt = lambda *args, **kwargs: main.AI_PROMPT_TEMPLATE.strip()
    manager = main.CryptoStockManager()
    captured = {}
    original = manager._daily_analysis

    def capture(symbol, asset_type):
        result = original(symbol, asset_type)
        captured.update(price=float(result[3]['Price'].iloc[-1]), held=not result[2].state.watch_list,
                        day=str(result[3]['Date'].iloc[-1])[:10])
        return result

    manager._daily_analysis = capture
    plans = {(plan['type'], plan['symbol']): plan for plan in cl.read_plans()}
    for case in cases():
        if frozen(case):
            continue
        captured.clear()
        name, symbol, question = manager._ai_question(case['symbol'], case['type'])
        question, task = main.without_output_part(question, main.AI_API_TASKS['decision'])
        plan = plans.get((case['type'], case['symbol'].lower()))
        save(path('cases', f"{case['id']}.json"), dict(
            case, name=name, shown=symbol, question=question, task=task, frozen=time.strftime('%d/%m/%Y %H:%M'),
            current_plan=None if plan is None else {k: plan[k] for k in ('support', 'target', 'stop', 'thesis')},
            **captured))
        log(f"frozen {case['id']} {name}: {len(question) + len(task):,} characters")


# ---------------------------------------------------------------- 2. one shared research per case

def big_players_rule():
    match = re.search(r'Also check briefly what the big players did.*?(?=\n\n)', main.AI_API_TASKS['decision'], re.S)
    return match.group(0) if match else ''


RESEARCH_TASK = """

D. Task for this step: research only
Another step writes the answer; here you only collect what the web search finds. Do the web search that B asks for, always including a similar earlier event and the price reaction after it, and the check of the big players below. Write only the facts found, one per line: what happened - publication date - the date or period it covers - source (name and link). Group them under: News of the last 14 days; Cause of the largest one-day move in CaSa's data; Industries and demand; Dates of the next 4 weeks (company and macro calendar, German time, confirmed or estimate with its basis); A comparable earlier event and the price reaction; Big players in the last 4 weeks; Rates, dollar and central bank expectations; for a stock or ETF also the latest results and company releases. Write 'nothing found' under a heading when the search found nothing reliable. No evaluation, no decision, no plan, no technical figures (CaSa has them). At most 900 words.
"""


def research(cap):
    api_key()
    func.anthropic_model = RESEARCH_MODEL
    todo = [case for case in cases() if frozen(case) and not os.path.exists(path('research', f"{case['id']}.json"))]
    budget = Budget(cap, spent('research'))

    def one(case):
        data = frozen(case)
        if not budget.start(0.5):
            return
        prompt = data['question'] + RESEARCH_TASK + '\n' + big_players_rule()
        try:
            text, usage = func.claude(prompt, web_search=True, with_usage=True, max_searches=main.AI_API_SEARCHES)
        except (PermissionError, RuntimeError) as error:
            budget.done(0, 0.5)
            log(f"research {case['id']}: {error}", 'ERROR')
            return
        budget.done(usage['cost'] or 0, 0.5)
        save(path('research', f"{case['id']}.json"), {'text': text, 'usage': usage, 'model': RESEARCH_MODEL,
                                                      'collected': time.strftime('%d/%m/%Y %H:%M')})
        log(f"research {case['id']} {data['name']}: {usage['searches']} searches, ${usage['cost']:.3f}, "
            f"{usage['seconds']:.0f} s (total ${budget.spent:.2f})")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, todo))


# ---------------------------------------------------------------- 3. the answers

NO_SEARCH = """

WEB SEARCH IN THIS RUN
The web search is switched off for this request. The research below was collected with a web search on {date} for this request; use it as the result of your search: it is your only source beyond CaSa's data, and what it does not cover counts as 'not checked'.

{text}"""


class Budget:
    """Stops new calls before the cap is reached (reserve = the most a call is expected to cost)."""

    def __init__(self, cap, already):
        self.cap, self.spent, self.running = cap, already, 0.0

    def start(self, reserve):
        with _lock:
            if self.spent + self.running + reserve > self.cap:
                log(f"cap ${self.cap:.2f} reached (spent ${self.spent:.2f}): call not started", 'WARN')
                return False
            self.running += reserve
            return True

    def done(self, cost, reserve):
        with _lock:
            self.running = max(0.0, self.running - reserve)
            self.spent += cost


def spent(kind):
    total = 0.0
    folder = path(kind, 'x')[:-1]
    for name in os.listdir(folder):
        usage = load(os.path.join(folder, name)).get('usage') or {}
        total += usage.get('cost') or 0
    return total


def run(model, part, cap):
    api_key()
    func.anthropic_model = model
    reserve = {'claude-opus-5-5': 0.9, 'claude-sonnet-5-5': 0.5}.get(model, 0.9)
    todo = []
    for case in cases():
        data = frozen(case)
        if not data or (part == 'B' and not case['part_b']):
            continue
        if part == 'A' and not os.path.exists(path('research', f"{case['id']}.json")):
            continue
        if not os.path.exists(path('answers', f"{part}_{case['id']}_{model}.json")):
            todo.append(data)
    budget = Budget(cap, 0.0)
    # part B: the Guide task as CaSa sends it now - 20 searches and the search budget were added on 10/12/2026
    # before part B (the frozen task differs only by that sentence)
    task_b = main.AI_API_TASKS['decision'].replace('E. Answer for this request (replaces D)',
                                                   'D. Answer for this request')

    def one(data):
        if not budget.start(reserve):
            return
        if part == 'A':
            pack = load(path('research', f"{data['id']}.json"))
            prompt = data['question'] + data['task'] + NO_SEARCH.format(date=pack['collected'], text=pack['text'])
            kwargs = {}
        else:   # the real Guide call of CaSa
            prompt = data['question'] + task_b
            kwargs = dict(web_search=True, max_searches=main.AI_API_SEARCHES)
        try:
            answer, usage = func.claude(prompt, with_usage=True, **kwargs)
            error = None
        except (PermissionError, RuntimeError) as problem:
            answer, usage, error = '', None, str(problem)
        budget.done((usage or {}).get('cost') or 0, reserve)
        save(path('answers', f"{part}_{data['id']}_{model}.json"),
             {'case': data['id'], 'model': model, 'part': part, 'answer': answer, 'usage': usage, 'error': error,
              'answered': time.strftime('%d/%m/%Y %H:%M')})
        log(f"{part} {data['id']} {data['name']} {model}: " + (f"ERROR {error}" if error else
            f"${usage['cost']:.3f}, {usage['tokens_in']:,} in, {usage['tokens_out']:,} out, {usage['seconds']:.0f} s")
            + f" (this run ${budget.spent:.2f})")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, todo))


# ---------------------------------------------------------------- 4. automatic checks and blind files

def numbers(text):
    """Plain numbers of a text (71,660.12 -> 71660.12)."""
    found = []
    for match in re.finditer(r'\d[\d,]*(?:\.\d+)?', text):
        try:
            found.append(float(match.group(0).replace(',', '')))
        except ValueError:
            pass
    return found


MONTHS = {m: i + 1 for i, m in enumerate(('jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct',
                                          'nov', 'dec'))}


def dates(text):
    """Day and month of the dates in a text: 10/12, 10.12., 2026-12-10, 10 December, December 10."""
    found = set()
    for day, month in re.findall(r'\b(\d{1,2})/(\d{1,2})\b', text) + re.findall(r'\b(\d{1,2})\.(\d{1,2})\.', text):
        found.add((int(day), int(month)))   # 10/12 or German 10.12. (not 2.5 %)
    for month, day in re.findall(r'\b\d{4}-(\d{2})-(\d{2})\b', text):
        found.add((int(day), int(month)))
    for day, month in re.findall(r'\b(\d{1,2})(?:st|nd|rd|th)? (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*',
                                 text):
        found.add((int(day), MONTHS[month.lower()]))
    for month, day in re.findall(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* (\d{1,2})\b', text):
        found.add((int(day), MONTHS[month.lower()]))
    return {(d, m) for d, m in found if 1 <= d <= 31 and 1 <= m <= 12}


def auto_checks(data, answer, source_text):
    """Problems a script can see. 'error' entries count in the result, 'check' entries are hints for the grading."""
    if not answer:
        return [('error', 'no answer')]
    found = []
    text, block = main.split_plan_answer(answer)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    heads = [line.lstrip('#').strip().strip('*').strip() for line in lines if line.startswith('#')]
    held = data['held']
    if not lines or not lines[0].startswith('#'):
        found.append(('error', 'no verdict headline at the top'))
        verdict = None
    else:
        verdict = heads[0].split(':')[0].split()[0].strip('*,.') if heads[0] else ''
        if verdict not in VERDICTS[held]:
            found.append(('error', f"verdict '{verdict}' is not one of {'/'.join(VERDICTS[held])}"))
    for headline in HEADLINES:
        if not any(head.lower().startswith(headline.lower()) for head in heads):
            found.append(('error', f"headline '{headline}' missing"))
    words = len(text.split())
    if words > 350:
        found.append(('error', f"{words} words (at most 350)"))
    plan = None
    if block.strip():
        try:
            plan = main.parse_plan_block(block)
        except ValueError as problem:
            found.append(('error', f"plan block not usable: {problem}"))
    price = data['price']
    if plan:
        if plan['stop'] is not None and plan['stop'] >= price:
            found.append(('error', f"stop-plan {plan['stop']:,.2f} at or above today's price {price:,.2f}"))
        if plan['target'] is not None and plan['target'] <= price:
            found.append(('check', f"sell-zone {plan['target']:,.2f} at or below today's price (message at once)"))
        if plan['support'] is not None and plan['support'] >= price:
            found.append(('check', f"buy-zone {plan['support']:,.2f} at or above today's price (in the zone now)"))
    if verdict == 'Buy' and not (plan and plan['support'] is not None):
        found.append(('error', 'Buy without a buy-zone in the plan'))
    if verdict == 'Add' and not (plan and plan['support'] is not None):
        found.append(('check', 'Add without a buy-zone in the plan'))
    if held and verdict in ('Hold', 'Add') and not (plan and (plan['stop'] is not None or plan['breaks'])):
        found.append(('check', 'holding without an exit in the plan block (stop-plan or breaks-if)'))
    if re.search(r'\b(?:part|section) [A-E]\b', text):
        found.append(('check', "mentions 'part'/'section' of the prompt"))
    jargon = [word for word in JARGON if re.search(rf'(?<![\w/]){re.escape(word)}(?![\w/])', text)]
    if jargon:
        found.append(('check', f"jargon: {', '.join(jargon)}"))
    # euro amounts and dates that are not in CaSa's data or the research (hints, not errors)
    known = numbers(source_text) + [v for v in (plan or {}).values() if isinstance(v, float)]
    amounts = [float(a.replace(',', '')) for a in re.findall(r'(\d[\d,]*(?:\.\d+)?)\s?€', text)]
    amounts += [float(a.replace(',', '')) for a in re.findall(r'€\s?(\d[\d,]*(?:\.\d+)?)', text)]
    unknown = sorted({a for a in amounts if a >= 1 and not any(abs(a - k) <= 0.01 * a for k in known)})
    if unknown:
        found.append(('check', f"euro amounts not in the input: {', '.join(f'{a:,.2f}' for a in unknown)}"))
    if data.get('part') != 'B':
        missing = sorted(dates(text) - dates(source_text))
        if missing:
            found.append(('check', f"dates not in the input: {', '.join(f'{d}/{m}' for d, m in missing)}"))
    return found


def check():
    key_file = path('blind_key.json')
    key = load(key_file) if os.path.exists(key_file) else {}
    rng = random.Random()
    checks = {}
    for case in cases():
        data = frozen(case)
        if not data:
            continue
        for part in ('A', 'B'):
            answers = {m: path('answers', f"{part}_{case['id']}_{m}.json") for m in MODELS}
            if not all(os.path.exists(f) for f in answers.values()):
                continue
            name = f"{part}_{case['id']}"
            if name not in key:
                labels = list(MODELS)
                rng.shuffle(labels)
                key[name] = {'X': labels[0], 'Y': labels[1]}
            pack = load(path('research', f"{case['id']}.json"))['text'] if part == 'A' else ''
            source = data['question'] + '\n' + pack
            out = [f"# {name}: {data['name']} ({data['shown']}, {data['type']}, {data['group']})", '',
                   f"- holdings: {'yes' if data['held'] else 'no'}; last close {data['price']:,.2f} € ({data['day']})",
                   f"- current plan: {data['current_plan']}", '']
            if pack:
                out += ['## Shared research', '', pack, '']
            for label in ('X', 'Y'):
                record = load(answers[key[name][label]])
                data['part'] = part
                found = auto_checks(data, record['answer'], source)
                checks[f"{name}_{label}"] = found
                out += [f"## Answer {label}", '', record['answer'] or f"(no answer: {record['error']})", '',
                        f"### Automatic checks {label}", '']
                out += [f"- {kind}: {text}" for kind, text in found] or ['- none']
                out.append('')
            with open(path('blind', f"{name}.md"), 'w', encoding='utf-8') as file:
                file.write('\n'.join(out))
    save(key_file, key)
    save(path('auto_checks.json'), checks)
    grades_file = path('grades.json')
    grades = load(grades_file) if os.path.exists(grades_file) else {}
    for name in key:
        grades.setdefault(name, {'X': None, 'Y': None, 'note': ''})
    save(grades_file, grades)
    log(f"blind files: {len(key)} pairs in {path('blind', 'x')[:-1]}")


# ---------------------------------------------------------------- 5. report after the blind grading

CRITERIA = ('F', 'S', 'C', 'U')   # facts, strategy, consistency, usefulness: 0-2 each


def report():
    key, grades, checks = load(path('blind_key.json')), load(path('grades.json')), load(path('auto_checks.json'))
    groups = {c['id']: c['group'] for c in cases()}
    lines = ['# Sonnet vs. Opus: result (private, with case names in the blind files)', '']
    verdict = {}
    for part in ('A', 'B'):
        stats = {m: {'scores': [], 'serious': 0, 'errors': 0, 'wins': 0.0, 'cost': [], 'seconds': [], 'out': [],
                     'wins_dev': 0.0, 'wins_new': 0.0} for m in MODELS}
        pairs = [name for name in key if name.startswith(part + '_')]
        for name in pairs:
            graded = grades.get(name, {})
            if not graded.get('X') or not graded.get('Y'):
                continue
            total = {}
            for label in ('X', 'Y'):
                model, grade = key[name][label], graded[label]
                record = load(path('answers', f"{name}_{model}.json"))
                usage = record['usage'] or {}
                s = stats[model]
                total[model] = sum(grade[c] for c in CRITERIA)
                s['scores'].append(total[model])
                s['serious'] += bool(grade.get('serious'))
                s['errors'] += sum(kind == 'error' for kind, _ in checks.get(f"{name}_{label}", []))
                s['cost'].append(usage.get('cost') or 0)
                s['seconds'].append(usage.get('seconds') or 0)
                s['out'].append(usage.get('tokens_out') or 0)
                total[model] -= 100 * bool(grade.get('serious'))   # a serious error loses the case
            a, b = MODELS
            group = 'wins_dev' if groups[name.split('_')[1]] == 'development' else 'wins_new'
            for winner, loser in ((a, b), (b, a)):
                if total[winner] > total[loser]:
                    stats[winner]['wins'] += 1
                    stats[winner][group] += 1
                elif total[winner] == total[loser]:
                    stats[winner]['wins'] += 0.5
                    stats[winner][group] += 0.5
        n = len([p for p in pairs if grades.get(p, {}).get('X')])
        lines += [f"## Part {part} ({n} cases)", '',
                  '| | score 0-8 | serious errors | auto errors | cases won (dev / new) | cost per answer | seconds | tokens out |',
                  '|---|---|---|---|---|---|---|---|']
        for model in MODELS:
            s = stats[model]
            mean = lambda v: sum(v) / len(v) if v else 0
            lines.append(f"| {model} | {mean(s['scores']):.2f} | {s['serious']} | {s['errors']} | "
                         f"{s['wins']:g} ({s['wins_dev']:g} / {s['wins_new']:g}) | ${mean(s['cost']):.3f} | "
                         f"{mean(s['seconds']):.0f} | {mean(s['out']):,.0f} |")
        lines.append('')
        verdict[part] = (stats, n)
    (stats_a, n_a), (stats_b, _) = verdict['A'], verdict['B']
    sonnet, opus = MODELS
    serious = {m: stats_a[m]['serious'] + stats_b[m]['serious'] for m in MODELS}
    errors = {m: stats_a[m]['errors'] + stats_b[m]['errors'] for m in MODELS}
    need = 0.75 * n_a   # 12 of 16
    if stats_a[opus]['wins'] >= need and serious[opus] <= serious[sonnet] and errors[opus] <= errors[sonnet]:
        result = 'Opus clearly better (rule met): switching is justified despite the higher price.'
    elif stats_a[sonnet]['wins'] >= need and serious[sonnet] <= serious[opus] and errors[sonnet] <= errors[opus]:
        result = 'Sonnet clearly better (rule met): Sonnet stays.'
    else:
        result = 'No clear difference by the rule: the cheaper Sonnet stays.'
    lines += ['## Decision rule (fixed before the run)', '', result, '']
    with open(path('report.md'), 'w', encoding='utf-8') as file:
        file.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=('freeze', 'research', 'run', 'check', 'report'))
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--part', choices=('A', 'B'))
    parser.add_argument('--cap', type=float, default=0.0, help='most USD this step may spend')
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.step == 'freeze':
        freeze()
    elif args.step == 'research':
        research(args.cap)
    elif args.step == 'run':
        if not (args.model and args.part):
            sys.exit('run needs --model and --part')
        run(args.model, args.part, args.cap)
    elif args.step == 'check':
        check()
    else:
        report()
