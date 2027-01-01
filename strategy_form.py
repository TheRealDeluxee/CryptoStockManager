"""The questions of the user's investment strategy (the user, 01/01/2027): eight groups, the same in strategy.txt, in Telegram ("Edit strategy")
and in the answers of the Strategy Builder. Only texts and plain functions: reading and writing the file is in classes.py.

In the file, section [strategy]:
    == My goals ==
    Goal: Build wealth
    == Other rules ==
    Free text the user has shared with an AI.
    #> == Financial safety ==
    #> Reserve: Yes, for several months
    #> == Other rules ==
    #> Free text that is not shared.
A further line of an answer is indented by two spaces. What no AI or not every AI may get stands in lines with #>. For every CaSa, also one from before
these questions, a line with # is a comment: it is never sent and never deleted. So "Back to stable" cannot send it either (the user, 01/01/2027)."""
import re
from collections import namedtuple

# key: button data; label: the word in the file; ask, help: the page of the question; options: answers to tap (saved as they stand there)
Question = namedtuple('Question', 'key label ask help options')
Group = namedtuple('Group', 'key title basic about questions')

ANSWER_MAX = 1000   # characters of one answer
OTHER = 'Other rules'
HIDDEN_LINE = '#>'   # a comment for an older CaSa
HIDDEN_HEAD = '#> Kept from Guide and Screening Guide. Other rules in these lines: kept from every AI.'
# the whole strategy of the user. hidden: the questions whose answers only Strategy check and Strategy Builder get; unshared: other rules no AI gets
Own = namedtuple('Own', 'answers hidden shared unshared')
PRIVATE = 'safety'   # the group that is always hidden

GROUPS = (
    Group('goals', 'My goals', True, '', (
        Question('goal', 'Goal', 'What do you want to achieve?', 'Several goals? Write them in your own words, the most important one first.',
                 ('Build wealth', 'Save for retirement', 'Extra income', 'A larger purchase')),
        Question('time', 'Time', 'When will you need the money?',
                 'The sooner you need it, the less it should depend on prices that go up and down.',
                 ('In under 3 years', 'In 3 to 7 years', 'In 7 to 15 years', 'In over 15 years', 'At several times')),
        Question('effort', 'Effort', 'How much do you want to look after your investments?', 'Little effort is a good choice too. It keeps the strategy simple.',
                 ('As little as possible', 'Now and then', 'Regularly', 'Very actively')))),
    Group('safety', 'Financial safety', True,
          'These answers go only into the files of Strategy check and Strategy Builder that you start. Guide (one asset) and Screening Guide (your list) never get them. Words are enough, please no amounts.', (
              Question('reserve', 'Reserve', 'Do you have money set aside for emergencies?',
                       'For example for a broken washing machine or some months without income. It keeps you from having to sell at a bad moment.',
                       ('Yes, for several months', 'I am building it up', 'Not yet')),
              Question('plans', 'Planned expenses and loans', 'Should your strategy take planned expenses or loans into account?',
                       'For example a car in two years or a loan you pay back. You can leave this out.', ('Nothing to consider',)),
              Question('pause', 'When I pause saving', 'When would you stop saving or buying for a while?', 'For example: "While my emergency money is used up."',
                       ('While my reserve is used up',)))),
    Group('risk', 'My risk', True, '', (
        Question('fall', 'If it loses half its value',
                 'Imagine your investment falls from €10,000 to €5,000 and needs years to recover. What would you most likely do?',
                 'There is no right or wrong answer. Choose what you would really do. Shares have fallen this far before.',
                 ('Sell everything', 'Sell some', 'Wait and hold', 'Invest more', 'Not sure')),
        Question('loss', 'Loss I can bear', 'How much could you lose without having to change your life?',
                 'This is not about courage, but about what you can afford. Of €10,000, a loss of 10 % is €1,000.',
                 ('Up to 10 %', 'Up to 25 %', 'Up to 50 %', 'Not sure')))),
    Group('portfolio', 'My portfolio', True, '', (
        Question('approach', 'How I invest', 'What would you like to invest in?',
                 'An ETF is a fund that holds many companies at once. A single stock is a part of one company. Crypto means digital coins such as Bitcoin; '
                 'their prices move very much.', ('ETFs', 'Single stocks', 'Crypto', 'A mix', 'Not sure yet')),
        Question('saving', 'Savings plan', 'Do you invest regularly?', 'For example: "Every month, only into my world ETF." Please no amounts.',
                 ('Every month', 'Now and then', 'No')),
        Question('limits', 'Limits', 'What should never become too large?',
                 'For example: "One company at most 10 %, crypto at most 5 %." So a single mistake cannot cost you too much.', ()))),
    Group('what', 'What I invest in', False, '', (
        Question('quality', 'Quality', 'What must a company offer before you buy it?', 'For example: "It earns money and has little debt as a company."', ()),
        Question('price', 'Price', 'When is the price right for you?',
                 'For example: "Not much more expensive than similar companies." A price that has fallen is not cheap for that reason alone.', ()),
        Question('never', 'Not for me', 'What do you not want to do or own?', 'For example: "No weapons, no borrowed money, no buying and selling within a day."', ()))),
    Group('buy', 'When I buy', False, '', (
        Question('purpose', 'Purpose', 'Do you buy to keep, or only for some time?',
                 'Decide it before you buy. Otherwise a failed short idea easily becomes "I will just keep it".',
                 ('To keep for many years', 'For some months', 'Both, kept apart')),
        Question('steps', 'Steps', 'Do you buy at once or in parts, and what are you waiting for?',
                 'For example: "A first part when the price stops falling, the rest when it rises again."', ('All at once', 'In two or three parts')),
        Question('more', 'Buying more', 'When do you buy more of something you already own?', 'For example: "Only when my reason for buying still holds."', ()))),
    Group('sell', 'When I sell', False, 'These are rules for you and the AI. CaSa sells nothing and sets no alarm from them.', (
        Question('maxloss', 'Largest loss', 'At what loss do you sell?', 'For example: "At 20 % below what I paid." The loss can be larger when a price jumps.', ()),
        Question('budget', 'Risk of one purchase', 'How much of all your investments may one purchase cost you at most?',
                 'For example 1 %: if it goes wrong, of €10,000 you lose €100. The further away your selling price, the smaller the purchase.', ()),
        Question('stop', 'Stop', 'How do you choose the price at which you get out?',
                 'This price is called a stop. For example: "A little below the last low."', ()),
        Question('profit', 'Profits', 'What do you do when the price has risen a lot?', 'For example: "I let it run and sell a part when it gets too expensive."', ()))),
    Group('review', 'My review routine', False, '', (
        Question('often', 'Review', 'How often do you look at your strategy?', 'Once or twice a year is enough for many people.',
                 ('Once a year', 'Twice a year', 'Every quarter', 'Every month')),
        Question('results', 'Company results', 'What do you do before a company reports its results?',
                 'Companies report four times a year as a rule. Prices can jump on that day.', ('I wait for the results', 'Nothing special')),
        Question('changes', 'Changes', 'When may you change your rules?', 'For example: "Only when my life changes, not because prices fall."', ()))))

BY_KEY = {group.key: group for group in GROUPS}
QUESTIONS = {question.key: question for group in GROUPS for question in group.questions}
GROUP_OF = {question.key: group for group in GROUPS for question in group.questions}
QUICK = ('goal', 'time', 'approach', 'fall', 'effort')   # "Create my strategy": five questions, each can be skipped

_HEADING = re.compile(r'\s*==\s*(.+?)\s*==\s*')
_GROUP_TITLES = {group.title.lower(): group for group in GROUPS}


def heading(line):
    """The Group of a line '== My goals ==', OTHER for '== Other rules ==', None for any other line."""
    match = _HEADING.fullmatch(line)
    title = match.group(1).lower() if match else None
    return OTHER if title == OTHER.lower() else _GROUP_TITLES.get(title)


def _parts(text):
    """(answers, text below "Other rules", text below no heading and no question) of lines without #>."""
    answers, other, loose, group, key = {}, [], [], None, None
    for line in (text or '').splitlines():
        found = heading(line)
        if found:
            group, key = found, None
            continue
        if group == OTHER:
            other.append(line)
            continue
        if group:
            label, colon, rest = line.partition(':')
            question = next((q for q in group.questions if colon and label.rstrip().lower() == q.label.lower()), None)
            if question and question.key not in answers:
                key = question.key
                answers[key] = [rest.strip()]
                continue
            if key:
                answers[key].append(line[2:] if line.startswith('  ') else line)
                continue
        loose.append(line)
    answers = {key: '\n'.join(lines).strip() for key, lines in answers.items()}
    return {key: answer for key, answer in answers.items() if answer}, '\n'.join(other).strip(), '\n'.join(loose).strip()


def join(*texts):
    return '\n\n'.join(text.strip() for text in texts if text.strip())


def parse(text):
    """({question key: answer}, other rules) of a text. Nothing is lost: what belongs to no question is in the other rules."""
    answers, other, loose = _parts(text)
    return answers, join(loose, other)


def read(plain, hidden=''):
    """Own of the file: plain = the lines of [strategy], hidden = those with #> without this mark. Text below no heading was never shared on
    purpose, e.g. a strategy from before these questions: unshared."""
    answers, shared, loose = _parts(plain)
    answers_hidden, other_hidden, loose_hidden = _parts(hidden)
    answers = {**answers, **answers_hidden}
    return Own(answers, {key for key, answer in answers.items() if key in answers_hidden or must_hide(key, answer)}, shared, join(loose_hidden, other_hidden, loose))


def write(own):
    """(plain, hidden) of Own, the other way of read."""
    return (compose({key: answer for key, answer in own.answers.items() if key not in own.hidden}, own.shared, always=True),
            compose({key: answer for key, answer in own.answers.items() if key in own.hidden}, own.unshared, always=True))


def for_ai(own, files=False):
    """The text an AI gets: Guide and Screening Guide without the hidden answers; files: Strategy check and Strategy Builder with them. Never the
    unshared text."""
    return compose({key: answer for key, answer in own.answers.items() if files or key not in own.hidden}, own.shared)


def access(own):
    """(what Guide and Screening Guide get of the strategy: 'all', 'part', 'none' or '' without own words, [what they do not get])."""
    private = list(dict.fromkeys(GROUP_OF[key].title if GROUP_OF[key].key == PRIVATE else question.label for key, question in QUESTIONS.items() if key in own.hidden))
    private += [OTHER] if own.unshared else []
    return ('' if not everything(own) else 'none' if not for_ai(own) else 'part' if private else 'all'), private


def everything(own):
    """All of it as one text, for the user's own chat and for checks. Never for an AI."""
    return compose(own.answers, join(own.unshared, own.shared))


def compose(answers, other='', always=False):
    """The answers in the order of the groups, below them the other rules. always: these with their heading also when there is no answer (the file)."""
    parts = []
    for group in GROUPS:
        lines = [f"{q.label}: " + '\n'.join(('  ' + line) if number and line.strip() else line for number, line in enumerate(answers[q.key].strip().splitlines()))
                 for q in group.questions if (answers.get(q.key) or '').strip()]
        if lines:
            parts.append(f'== {group.title} ==\n' + '\n'.join(lines))
    if other.strip():
        parts.append((f'== {OTHER} ==\n' if parts or always else '') + other.strip())
    return '\n\n'.join(parts)


# A second net below the group Financial safety and the release of the other rules: an answer to another question that speaks of own reserves or debts is
# hidden as well, and the page warns before such a text is shared. A list of words finds the usual wordings, not every one. The debts of a company are no secret.
_RESERVE = re.compile(r'\b(emergency (?:money|funds?|reserves?|savings)|rainy[- ]day|(?<!federal )reserven?|reserves|notgroschen|rücklagen?|notfall\w*|liquiditätsreserve|'
                      r'monats(?:ausgaben|gehälter|gehältern)|months? of (?:expenses|income)|overdrawn|overdraft|überzogen|dispo|dispokredit)\b', re.IGNORECASE)
_DEBT = re.compile(r'\b(debts?|loans?|mortgages?|credit|schulden|kredite?[ns]?|darlehens?|hypothek(?:en)?|raten(?:zahlung|kredit)|\w+kredit|\w+finanzierung|'
                   r'verbindlichkeiten|verpflichtungen|obligations?|liabilities)\b', re.IGNORECASE)
_MINE = re.compile(r"\b(i|i'm|i've|my|me|mine|we|our|ich|mir|mein\w*|wir|uns|unser\w*|pay(?:ing)? (?:off|back)|paid (?:off|back)|repay\w*|(?:zurück|ab)(?:ge)?(?:zu)?zahl\w*|"
                   r'abbezahl\w*|(?:ge)?tilg\w*)\b', re.IGNORECASE)
_COMPANY = re.compile(r'\b(compan(?:y|ies)\w*|business(?:es)?|firms?|firm(?:a|en)\w*|unternehmen\w*|konzern\w*|balance sheets?|bilanz\w*|cash ?flows?|verschuldung\w*)\b',
                      re.IGNORECASE)


def private_sentences(text):
    """The sentences of a text that seem to be about the user's own reserves or debts."""
    return [sentence.strip() for line in text.splitlines() for sentence in re.split(r'(?<=[.!?;])\s+', line)
            if not _COMPANY.search(sentence) and (_RESERVE.search(sentence) or (_DEBT.search(sentence) and _MINE.search(sentence)))]


def must_hide(key, answer):
    """Does this answer stay out of Guide and Screening Guide?"""
    return GROUP_OF[key].key == PRIVATE or bool(private_sentences(answer))


def form():
    """The groups and questions as the Strategy Builder has to write them."""
    return '\n'.join(f'== {group.title} ==\n' + '\n'.join(f'{question.label}: ...' for question in group.questions) for group in GROUPS)


# made up, no recommendation: what a beginner can decide without any figures of a company
EXAMPLE = {'goal': 'Save for retirement', 'time': 'In over 15 years', 'effort': 'As little as possible', 'reserve': 'Yes, for several months',
           'fall': 'Wait and hold', 'approach': 'One ETF with companies from all over the world. Later perhaps one or two single stocks.',
           'saving': 'Every month, always into the ETF.', 'limits': 'Single stocks together at most 10 %.', 'often': 'Once a year'}
