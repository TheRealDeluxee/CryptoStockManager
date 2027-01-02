"""The questions of the user's investment strategy (the user, 01/01/2027): 14 pages to tap, five of them for a first strategy, and two details (the loss budget, what a significant decline is).
Every question has a use in CaSa (USES). Three of 0.1.48b4 had none and are no longer asked (level EARLIER): an answer stays, can be seen and deleted.
Only texts and plain functions: reading and writing the file is in classes.py.

Behind the pages stand 25 places (QUESTIONS), those of 0.1.48b3 and the price decline: a page shows up to three of them together, and who gets an answer is decided for each place.
strategy.txt keeps the words of 0.1.48b3 (stored), so that this beta reads the file after a step back; files for an AI and its answers use the clearer names
(label). Both are read everywhere. In the file, section [strategy]:
    == My goals ==
    Goal: Build wealth; Extra income
      Own words of the user.
    == Other rules ==
    Free text the user has shared with an AI.
    #> == Financial safety ==
    #> Reserve: Emergency savings for 3+ months
    #> == Other rules ==
    #> Free text that is not shared.
The first line of an answer holds the tapped answers, joined by "; "; own words stand below it or alone. A further line of an answer is indented by two
spaces. What no AI or not every AI may get stands in lines with #>. For every CaSa, also one from before these questions, a line with # is a comment: it is
never sent and never deleted. So "Back to stable" cannot send it either (the user, 01/01/2027)."""
import re
from collections import namedtuple

ANSWER_MAX = 1000   # characters of one place
OTHER = 'My other rules'
OTHER_STORED = 'Other rules'
HIDDEN_LINE = '#>'   # a comment for an older CaSa
HIDDEN_HEAD = '#> Kept from Guide and Screening Guide. Other rules in these lines: kept from every AI.'
# the whole strategy of the user. hidden: the places whose answers only the Strategy Guide gets; unshared: other rules no AI gets
Own = namedtuple('Own', 'answers hidden shared unshared')

# ── the 25 places ──
Place = namedtuple('Place', 'key label stored group topic')   # label: the word for people and AIs, stored: the word in the file
Group = namedtuple('Group', 'key title')
PRIVATE = 'finances'   # the topic that never goes to Guide and Screening Guide
TOPICS = (Group('basic', 'My basic strategy'), Group(PRIVATE, 'My financial situation'), Group('portfolio', 'My portfolio and reviews'), Group('rules', 'Rules for stocks and crypto'))
_STORED_GROUPS = (Group('goals', 'My goals'), Group('safety', 'Financial safety'), Group('risk', 'My risk'), Group('portfolio', 'My portfolio'), Group('what', 'What I invest in'),
                  Group('buy', 'When I buy'), Group('sell', 'When I sell'), Group('review', 'My review routine'))
QUESTIONS = {place.key: place for place in (
    Place('goal', 'My goal', 'Goal', 'goals', 'basic'),
    Place('time', 'Time horizon', 'Time', 'goals', 'basic'),
    Place('approach', 'What I invest in', 'How I invest', 'portfolio', 'basic'),
    Place('loss', 'Loss I can afford', 'Loss I can bear', 'risk', 'basic'),
    Place('saving', 'Savings plan', 'Savings plan', 'portfolio', 'basic'),
    Place('effort', 'Time I want to spend', 'Effort', 'goals', 'basic'),
    Place('reserve', 'My financial situation', 'Reserve', 'safety', PRIVATE),
    Place('plans', 'Planned expenses and loans', 'Planned expenses and loans', 'safety', PRIVATE),
    Place('pause', 'When I pause saving', 'When I pause saving', 'safety', PRIVATE),
    Place('fall', 'How I react to losses', 'If it loses half its value', 'risk', 'portfolio'),
    Place('limits', 'Largest position', 'Limits', 'portfolio', 'portfolio'),
    Place('often', 'When I review my strategy', 'Review', 'review', 'portfolio'),
    Place('changes', 'When I change my rules', 'Changes', 'review', 'portfolio'),
    Place('purpose', 'Holding period', 'Purpose', 'buy', 'rules'),
    Place('quality', 'What a company must offer', 'Quality', 'what', 'rules'),
    Place('price', 'Fair price', 'Price', 'what', 'rules'),
    Place('never', 'What I avoid', 'Not for me', 'what', 'rules'),
    Place('steps', 'What I wait for before I buy', 'Steps', 'buy', 'rules'),
    Place('decline', 'Significant decline', 'Price decline', 'buy', 'rules'),
    Place('results', 'Before company results', 'Company results', 'review', 'rules'),
    Place('more', 'Buying in parts', 'Buying more', 'buy', 'rules'),
    Place('maxloss', 'How I limit losses', 'Largest loss', 'sell', 'rules'),
    Place('stop', 'Stop price', 'Stop', 'sell', 'rules'),
    Place('budget', 'Loss budget per purchase', 'Risk of one purchase', 'sell', 'rules'),
    Place('profit', 'Other reasons to sell', 'Profits', 'sell', 'rules'))}

# ── the pages ──
# label: the short name in Telegram (the user, 02/01/2027); files and AIs keep the word of the place. Why a question matters stands on its help page only.
# text: what is saved, word for word what the button says or a longer form of the same statement; button: only when the text is too long for it.
# one_of: of these only one at a time, ALONE: no other answer beside it; only: shown to those who invest in this ('stocks', 'crypto')
Option = namedtuple('Option', 'text button one_of only', defaults=('', '', ''))
# places: the first one holds the tapped answers; level: 1 first strategy, 2 and 3 optional, 0 a detail of another page, EARLIER no longer asked; only: as above, 'either' = stocks or crypto;
# clash: pairs of answers that contradict each other without being in one one_of; ask_for: another question when only 'stocks' or only 'crypto' are meant;
# together: several answers all have to be true (an AI reads it from the label, e.g. "What a company must offer")
Page = namedtuple('Page', 'key level label ask options places several only clash ask_for together', defaults=(False, '', (), {}, False))
ALONE = 'alone'
EARLIER = -1
NOT_SURE = Option('Not sure yet', one_of=ALONE)


def _plain(*texts, **more):
    return tuple(Option(text, **more) for text in texts)


_SIGNALS = ('A significant price decline', 'The price has stopped falling', 'The price starts to rise again', 'The price passes an earlier high')
PAGES = {page.key: page for page in (
    Page('goal', 1, 'Goal', 'What do you want to achieve by investing?',
         _plain('Build wealth', 'Save for retirement', 'Extra income', 'A larger purchase', 'Keep the value of my money'), ('goal',), True),
    Page('time', 1, 'Time horizon', 'When will you need most of this money?',
         _plain('In under 3 years', 'In 3 to 7 years', 'In 7 to 15 years', 'In over 15 years', 'At several times') + (NOT_SURE,), ('time',)),
    Page('approach', 1, 'Assets', 'What do you want to invest in?',
         _plain('ETFs', 'Single stocks', 'Crypto', 'Commodities', 'Bonds or savings accounts') + (NOT_SURE,), ('approach',), True),
    Page('loss', 1, 'Loss tolerance', 'How much could your investments lose without affecting your daily life or your plans?',
         (Option('No loss at all'), Option('Up to 10 % of what I invest', 'Up to 10 % (€1,000 of €10,000)'), Option('Up to 25 % of what I invest', 'Up to 25 % (€2,500 of €10,000)'),
          Option('Up to 50 % of what I invest', 'Up to 50 % (€5,000 of €10,000)'), Option('More than 50 % of what I invest', 'More than 50 %'), NOT_SURE), ('loss',)),
    Page('saving', 1, 'Savings plan', 'Do you invest regularly through a savings plan?',
         _plain('Every week', 'Every month', 'Every quarter', 'No savings plan'), ('saving',)),
    Page('effort', EARLIER, 'Time I want to spend', 'How much time do you want to spend on your investments?',
         _plain('As little as possible', 'About an hour a month', 'About an hour a week', 'More than an hour a week'), ('effort',)),
    Page('finances', 2, 'Financial situation', 'What should your strategy take into account?',
         _plain('Emergency savings for 3+ months', 'Emergency savings are still growing', 'No emergency savings yet', one_of='savings')
         + _plain('I am paying back a loan', 'A large expense is coming up', 'I stop buying when money is tight'), ('reserve', 'plans', 'pause'), True),
    Page('fall', EARLIER, 'How I react to losses', 'Your investments fall by half and take years to recover. What would you most likely do?',
         _plain('Sell everything', 'Sell some', 'Wait and hold', 'Invest more') + (NOT_SURE,), ('fall',)),
    Page('limits', 2, 'Portfolio limits', 'How much of your portfolio may one company make up at most, and how much all your crypto?',
         tuple(Option(f'One company at most {share} %', f'One company {share} %', 'company', 'stocks') for share in (2, 5, 10, 15))
         + (Option('No fixed limit for one company', 'One company: no limit', 'company', 'stocks'),)
         + tuple(Option(f'Crypto at most {share} %', f'All crypto {share} %', 'crypto', 'crypto') for share in (2, 5, 10, 20))
         + (Option('No fixed limit for crypto', 'All crypto: no limit', 'crypto', 'crypto'), NOT_SURE), ('limits',), True, 'either', (),
         {'stocks': 'How much of your portfolio may one company make up at most?', 'crypto': 'How much of your portfolio may all your crypto make up at most?'}),
    Page('review', EARLIER, 'When I review my strategy', 'How often do you check your strategy, and what could change it?',
         _plain('Every month', 'Every quarter', 'Twice a year', 'Once a year', one_of='often')
         + _plain('If my life or my goals change', 'If laws or taxes change', 'No change just because prices fall'), ('often', 'changes'), True),
    Page('purpose', 3, 'Holding period', 'How long do you want to hold single investments?',
         _plain('To keep for many years', 'For some months', 'Some for years, some for months') + (NOT_SURE,), ('purpose',), False, 'either'),
    Page('criteria', 3, 'Company quality', 'What must a company offer before you buy it?',
         _plain('It is profitable', 'It has little debt', 'Its sales are growing', 'It is stronger than its competitors', 'It pays a dividend', 'Its price looks fair'),
         ('quality', 'price'), True, 'stocks', together=True),
    Page('never', 3, 'What I avoid', 'What do you not want to do or own?',
         _plain('Investing with borrowed money', 'Buying and selling within a day') + _plain('Weapons', 'Tobacco and gambling', 'Coal, oil and gas', only='stocks')
         + _plain('I rule nothing out', one_of=ALONE), ('never',), True, 'either'),
    Page('moment', 3, 'Entry conditions', 'What do you wait for before you buy?',
         _plain(*_SIGNALS) + _plain('Not shortly before company results', only='stocks') + (Option('I wait for no price signal'), NOT_SURE), ('steps', 'results'), True, 'either',
         tuple((signal, 'I wait for no price signal') for signal in _SIGNALS), together=True),
    Page('decline', 0, 'Significant decline', 'What is a significant decline for you?',
         tuple(Option(f'{number} % or more below the highest close of 250 trading days', f'{number} % or more') for number in (10, 20, 30, 40)) + (Option('No fixed percentage'),),
         ('decline',), False, 'either'),
    Page('more', 3, 'Buying in parts', 'Do you buy all at once or in parts, and when do you buy more?',
         _plain('All at once', 'In two or three parts', one_of='way') + _plain('More if my reason still holds', 'More when the price rises', 'More when the price falls', 'I never buy more'),
         ('more',), True, 'either', tuple((text, 'I never buy more') for text in
                                          ('In two or three parts', 'More if my reason still holds', 'More when the price rises', 'More when the price falls'))),
    Page('maxloss', 3, 'Risk limits', 'When do you sell to limit a loss?',
         _plain('10 % below my buying price', '20 % below my buying price', '30 % below my buying price', one_of='percent') + (Option('Below the last low'), Option('No fixed limit', one_of=ALONE), NOT_SURE),
         ('maxloss', 'stop'), True, 'either'),
    Page('budget', 0, 'Loss budget per purchase', 'How much of your whole portfolio may one purchase lose at most?',
         _plain('At most 0.5 % of my portfolio', 'At most 1 % of my portfolio', 'At most 2 % of my portfolio', 'No fixed budget') + (NOT_SURE,), ('budget',), False, 'either'),
    Page('profit', 3, 'Selling conditions', 'When do you sell, apart from your loss limit?',
         _plain('My reason for buying is gone') + _plain('It has become too expensive', only='stocks') + _plain('Its share has grown too large', 'After a strong rise, I sell a part')
         + _plain('The dividend is cut', only='stocks') + _plain('Only when I need the money', one_of=ALONE), ('profit',), True, 'either'))}
PAGE_OF = {place: page for page in PAGES.values() for place in page.places}


def name_of(key):
    """The name of a place for the user: that of its question, a further place of a question has its own."""
    return PAGE_OF[key].label if PAGE_OF[key].places[0] == key else QUESTIONS[key].label


BASIC = tuple(page.key for page in PAGES.values() if page.level == 1)
RULES = tuple(page.key for page in PAGES.values() if page.level == 3)
OLD = tuple(page.key for page in PAGES.values() if page.level == EARLIER)   # shown only where there is an answer


_OLD_TEXTS = {'Not sure': NOT_SURE.text, 'Both, kept apart': 'Some for years, some for months'}   # buttons of 0.1.48b3 with the same meaning


def chosen(page, answer):
    """(tapped answers, own words) of the text in the first place of a page. What is not exactly an answer to tap is own words."""
    first, _, rest = (answer or '').partition('\n')
    texts = {**{old: new for old, new in _OLD_TEXTS.items() if new in [option.text for option in page.options]}, **{option.text: option.text for option in page.options}}
    for parts in (first.split('; '), first.rstrip('.').split('. ')):   # also typed as sentences: "One company at most 10 %. Crypto at most 5 %."
        found = [texts.get(part) for part in parts]
        if all(found) and not any(clash(page, one, two) for one in found for two in found):
            return found, rest
    return [], answer or ''


def page_answer(page, answers):
    """(tapped answers, own words) of a page, over all its places. Own words of a further place begin with its name."""
    picked, own = chosen(page, answers.get(page.places[0]))
    return picked, '\n'.join([own] * bool(own) + [f'{QUESTIONS[place].label}: {answers[place]}' for place in page.places[1:] if place in answers])


def page_places(page, picked, own, answers):
    """{place: text} to save for a page, '' = no answer. Own words the user has not changed stay in their places, word for word."""
    before = chosen(page, answers.get(page.places[0]))[1]
    parts = {page.places[0]: [before] if before else []}
    if own != page_answer(page, answers)[1]:
        names, place = {f'{QUESTIONS[place].label}:': place for place in page.places[1:]}, page.places[0]
        parts = {place: []}
        for line in own.splitlines():
            name = next((name for name, other in names.items() if line.startswith(name) and other not in parts), None)
            if name:
                place = names[name]
                line = line[len(name):].strip()
            parts.setdefault(place, []).append(line)
        parts = {**{place: [] for place in page.places}, **parts}
    texts = {place: '\n'.join(lines).strip('\n') for place, lines in parts.items()}
    first = page.places[0]
    texts[first] = '\n'.join(part for part in ('; '.join(picked), texts[first]) if part)
    return texts


def tapped(page, picked, text):
    """The tapped answers after a tap on one more, or on one that was tapped already: what contradicts the new one is taken out. In the order of the page."""
    if text in picked:
        left = {other for other in picked if other != text}
    elif not page.several:
        left = {text}
    else:
        left = {other for other in picked if not clash(page, other, text)} | {text}
    return [option.text for option in page.options if option.text in left]


def clash(page, one, two):
    """Do two answers of a page exclude each other?"""
    a, b = ({option.text: option.one_of for option in page.options}[text] for text in (one, two))
    return one != two and (not page.several or ALONE in (a, b) or bool(a and a == b) or (one, two) in page.clash or (two, one) in page.clash)


def invests_in(answers):
    """{'stocks', 'crypto'}: what the questions for single investments are for. Unanswered, not sure or only in own words: both, nothing is held back.
    Own words beside a tapped answer explain it and bring no further questions (the user, 02/01/2027)."""
    picked, _own = page_answer(PAGES['approach'], answers)
    if not picked or NOT_SURE.text in picked:
        return {'stocks', 'crypto'}
    return {kind for kind, text in (('stocks', 'Single stocks'), ('crypto', 'Crypto')) if text in picked}


def fits(page, answers):
    """Is this page of use for what the user invests in?"""
    kinds = invests_in(answers)
    return not page.only or bool(kinds) if page.only in ('', 'either') else page.only in kinds


# ── another answer for each asset class (the user, 02/01/2027) ──
# In the file the first line of the answer says so and each class has a line "Crypto: 30 % below my buying price". An older CaSa keeps that word for word as own words.
DIFFERENT = 'Different by asset class'
_CLASSES = {'ETFs': 'ETFs', 'Single stocks': 'Stocks', 'Crypto': 'Crypto', 'Commodities': 'Commodities'}   # answer of "approach" -> name of the class
CLASS_NAMES = tuple(_CLASSES.values())
BY_CLASS = ('saving', 'purpose', 'moment', 'decline', 'more', 'maxloss', 'budget', 'profit')   # the other questions are about all the money


def classes(answers):
    """The names of the asset classes I have chosen, all of them when I describe them in own words only."""
    picked, own = page_answer(PAGES['approach'], answers)
    return [name for text, name in _CLASSES.items() if text in picked or (own and not picked)]


def can_differ(page, answers):
    return page.key in BY_CLASS and len(classes(answers)) > 1


def by_class(page, answers):
    """({class: its answer}, own words for all of them) of a page with an answer for each asset class, (None, '') for any other answer."""
    first, _, rest = answers.get(page.places[0], '').partition('\n')
    if first.strip() != DIFFERENT or page.key not in BY_CLASS:
        return None, ''
    parts, extra = {}, []
    for line in rest.splitlines():
        name, colon, text = line.partition(':')
        if colon and name.strip() in _CLASSES.values() and name.strip() not in parts and text.strip():
            parts[name.strip()] = text.strip()
        else:
            extra.append(line)
    return parts, '\n'.join(extra)


def for_classes(parts, extra=''):
    """The text of by_class for the file, the classes always in the same order."""
    return '\n'.join([DIFFERENT, *(f'{name}: {parts[name]}' for name in _CLASSES.values() if parts.get(name))] + [extra] * bool(extra))


def valid_for(answers, name):
    """The answers that count for an asset of this class. name None: unchanged."""
    found = dict(answers)
    for key in BY_CLASS if name else ():
        place = PAGES[key].places[0]
        parts, extra = by_class(PAGES[key], answers)
        if parts is not None:
            found[place] = '\n'.join(text for text in (parts.get(name, ''), extra) if text)
            if not found[place]:
                del found[place]
    return found


def options_for(page, answers, picked=(), name=None):
    """[(number, Option)] to show: those that fit what the user invests in, and always the ones that are tapped. Opened without stocks and crypto: all. name: for this asset class."""
    kinds = {name.lower()} if name else invests_in(answers) or {'stocks', 'crypto'}
    return [(number, option) for number, option in enumerate(page.options) if not option.only or option.only in kinds or option.text in picked]


def one_only(options):
    """Do all these options exclude each other, e.g. the shares of one company without those of crypto?"""
    groups = {option.one_of for _number, option in options} - {ALONE}
    return len(groups) == 1 and groups != {''}


DECLINE = 'A significant price decline'
DETAILS = {'maxloss': 'budget', 'moment': 'decline'}   # page -> the detail that belongs to it


def detail_for(key, picked, own):
    """The key of the detail that belongs to these answers of a page, or None. The loss budget: together with a loss limit it says how much to buy, without one
    nothing. A significant decline: only for those who wait for one."""
    waits = [DECLINE in line.partition(':')[2] for line in own.splitlines()[1:]] if own.startswith(DIFFERENT) else []
    there = DECLINE in picked or any(waits) if key == 'moment' else bool(own) or any(text not in ('No fixed limit', NOT_SURE.text) for text in picked)
    return DETAILS[key] if key in DETAILS and there else None


def open_detail(key, answers):
    """The detail to ask for right after a page, None when there is none or it has an answer."""
    detail = detail_for(key, *page_answer(PAGES[key], answers))
    return detail if detail and not answered(PAGES[detail], answers) else None


def decline(answers):
    """What a significant decline is for the user, in %: tapped, or typed as nothing but a percentage. None: not said, or in words CaSa does not calculate with."""
    picked, own = page_answer(PAGES['decline'], answers)
    number = re.match(r'\d+', picked[0]) if picked else re.fullmatch(r'(\d{1,2}(?:[.,]\d)?) ?%(?: or more)?\.?', own.strip())
    return float(number.group(number.re.groups).replace(',', '.')) if number and float(number.group(number.re.groups).replace(',', '.')) > 0 else None


def question_for(page, answers):
    kinds = invests_in(answers)
    return page.ask_for.get(next(iter(kinds)), page.ask) if len(kinds) == 1 else page.ask


def answered(page, answers):
    return any(place in answers for place in page.places)


def open_pages(answers):
    """The keys of the pages without an answer that fit, those of the first strategy first."""
    return [page.key for page in PAGES.values() if page.level > 0 and fits(page, answers) and not answered(page, answers)]


def open_points(answers):
    """(basic questions without an answer, questions with "Not sure yet") as the words for the AI: what the Strategy Guide can offer to talk about."""
    return ([QUESTIONS[PAGES[key].places[0]].label for key in open_pages(answers) if key in BASIC],
            [place.label for key, place in QUESTIONS.items() if answers.get(key) in ('Not sure', NOT_SURE.text) and PAGE_OF[key].key not in OLD])


# ── what CaSa itself works with ──
# company, crypto: the largest share of everything held in %; loss: % below the buying price; budget: % of everything held; low: sell below the last low;
# own: the places with own words, which CaSa does not calculate with
Limits = namedtuple('Limits', 'company crypto loss budget low own')
_NUMBER = re.compile(r'\d+(?:\.\d+)?')


def limits(answers):
    """The figures of the tapped answers (Limits), None for a limit that is not set. Own words are left to the AI: a guess would be worse than no figure."""
    found, own = {}, []
    for key in ('limits', 'maxloss', 'budget'):
        picked, words = page_answer(PAGES[key], answers)
        own += [key] * bool(words)
        for text in picked:
            number, word = _NUMBER.search(text), {'limits': text.split(' ')[0].lower().replace('one', 'company'), 'maxloss': 'loss', 'budget': 'budget'}[key]
            if number:
                found[word] = float(number.group())
            elif text == 'Below the last low':
                found['low'] = True
    return Limits(found.get('company'), found.get('crypto'), found.get('loss'), found.get('budget'), found.get('low', False), tuple(own))


NOT_COUNTED = 'ℹ️ CaSa uses selected limits for calculations. Custom rules are only considered by the Guides.'   # the user's words, 02/01/2027


def not_counted(key, answers):
    """Does this limit hold own words, for one asset class or for all, which CaSa passes over in its calculations?"""
    differs = key in PAGES and by_class(PAGES[key], answers)[0] is not None
    return any(key in limits(valid_for(answers, name)).own for name in (CLASS_NAMES if differs else (None,)))


# How long I hold decides which judgement counts (the user, 01/01/2027: a stock can be interesting for years and a poor fit for some months). One line in the
# requests, only with an answer.
_HOLDING = {
    'To keep for many years': 'many years. Whether an asset suits me follows from the business and the years ahead; the coming three months only say whether today is a good '
                              'moment. A weak quarter of a year is no reason against it, a good one none for it.',
    'For some months': 'some months. Whether an asset suits me follows from the coming three months, its entry and its exit; a good business for the years ahead does not '
                       'make up for a missing entry or exit.',
    'Some for years, some for months': 'some for years, some for months. Say for which of the two an asset suits me, or for neither, and never turn a short idea that failed '
                                       'into a long one.'}


def holding_rule(own):
    """What the holding period means for a judgement, '' without an answer or when it is kept from the Guide."""
    picked, words = page_answer(PAGES['purpose'], own.answers)
    if 'purpose' in own.hidden or not (picked or words) or picked == [NOT_SURE.text]:
        return ''
    return ('How my holding period counts: ' + ('as I describe it above. ' if words else _HOLDING[picked[0]] + ' ')
            + 'When the years ahead and the coming three months point in different directions, say both and which one counts for me.')


# ── the text ──
def _topics(stored):
    """[(heading, [(word, key)])]: how the answers are written, for people and AIs or for the file."""
    if stored:
        return [(group.title, [(place.stored, place.key) for place in QUESTIONS.values() if place.group == group.key]) for group in _STORED_GROUPS]
    return [(topic.title, [(place.label, place.key) for place in QUESTIONS.values() if place.topic == topic.key]) for topic in TOPICS]


_HEADING = re.compile(r'\s*==\s*(.+?)\s*==\s*')
# heading -> {word: key}: both sets of names are read, also in a block an AI wrote from a file of an older CaSa
_WORDS = {}
for _stored in (False, True):
    for _title, _places in _topics(_stored):
        _words = _WORDS.setdefault(_title.lower(), {})
        for _key in (key for _word, key in _places):
            _words.update({QUESTIONS[_key].label.lower(): _key, QUESTIONS[_key].stored.lower(): _key})


def heading(line):
    """'my goals' for a line '== My goals ==', also with a title for people and AIs; OTHER for '== My other rules =='; None for any other line."""
    match = _HEADING.fullmatch(line)
    title = match.group(1).lower().replace('&amp;', 'and').replace('&', 'and') if match else None
    return OTHER if title in (OTHER.lower(), OTHER_STORED.lower()) else title if title in _WORDS else None


def _parts(text):
    """(answers, text below "My other rules", text below no heading and no question) of lines without #>."""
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
            named = _WORDS[group].get(label.rstrip().lower()) if colon else None
            if named and named not in answers:
                key = named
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
    """({place: answer}, other rules) of a text. Nothing is lost: what belongs to no question is in the other rules."""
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
    """(plain, hidden) of Own for the file, the other way of read."""
    return (compose({key: answer for key, answer in own.answers.items() if key not in own.hidden}, own.shared, always=True, stored=True),
            compose({key: answer for key, answer in own.answers.items() if key in own.hidden}, own.unshared, always=True, stored=True))


def savings_rule(own, files=False):
    """How an AI judges a savings plan (the user, 02/01/2027): it runs by itself, so my rules for buying say nothing about it. '' without a plan or when the answer
    is kept from the Guide. files: as in for_ai. Own words alone can mean anything, also an answer to the question of before: the AI reads them."""
    picked, words = page_answer(PAGES['saving'], own.answers)
    picked = list((by_class(PAGES['saving'], own.answers)[0] or {}).values()) or picked
    if ('saving' in own.hidden and not files) or not (picked or words) or set(picked) == {'No savings plan'}:
        return ''
    return ('How my savings plan counts: ' + ('' if picked else 'Only if my words above describe a plan that runs by itself: ')
            + 'It buys on fixed days, whatever the market, a chart or a CaSa alert does. Judge it apart from the purchases I decide on myself. A missing entry signal, an entry '
            'condition that is not met or a high price is no breach of my strategy by the plan and no reason to pause it. Ask of the plan only whether it fits my goal, '
            'my time horizon, my targets and the loss I can afford. My rules for buying count for every purchase beyond it. What the plan covers stands only in my '
            'words above; when it does not stand there, say so where it matters and never guess.')


def for_ai(own, files=False):
    """The text an AI gets: Guide and Screening Guide without the hidden answers and without "Not sure yet", which is no rule; files: the Strategy
    Guide with them. Never the unshared text."""
    return compose({key: answer for key, answer in own.answers.items() if files or (key not in own.hidden and answer not in ('Not sure', NOT_SURE.text))}, own.shared)


def access(own):
    """Who gets what of the strategy, as names for the user: {'all': every AI feature, 'files': only the Strategy Guide, 'none': no AI}.
    'answers' stands for the answers that go everywhere."""
    files = list(dict.fromkeys(PAGE_OF[key].label for key, place in QUESTIONS.items() if key in own.hidden))
    return {'all': (['answers'] if set(own.answers) - own.hidden else []) + ([OTHER_STORED] if own.shared else []), 'files': files, 'none': [OTHER_STORED] if own.unshared else []}


def everything(own):
    """All of it as one text, for the user's own chat and for checks. Never for an AI."""
    return compose(own.answers, join(own.unshared, own.shared))


def compose(answers, other='', always=False, stored=False):
    """The answers in the order of the topics, below them the other rules. always: these with their heading also when there is no answer (the file).
    stored: with the words of the file."""
    parts = []
    for title, places in _topics(stored):
        lines = [f"{word}: " + '\n'.join(('  ' + line) if number and line.strip() else line for number, line in enumerate(answers[key].strip().splitlines()))
                 for word, key in places if (answers.get(key) or '').strip()]
        if lines:
            parts.append(f'== {title} ==\n' + '\n'.join(lines))
    if other.strip():
        parts.append((f'== {OTHER_STORED if stored else OTHER} ==\n' if parts or always else '') + other.strip())
    return '\n\n'.join(parts)


# A second net below the topic My financial situation and the release of the other rules: an answer to another question that speaks of own reserves or debts is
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
    return QUESTIONS[key].topic == PRIVATE or bool(private_sentences(answer))


def form():
    """The headings and words as the AI has to write them."""
    return '\n'.join(f'== {title} ==\n' + '\n'.join(f'{word}: ...' for word, key in places if PAGE_OF[key].key not in OLD) for title, places in _topics(False))


# made up, no recommendation: what a beginner can decide without any figures of a company
EXAMPLE = {'goal': 'Save for retirement', 'time': 'In over 15 years', 'approach': 'ETFs', 'loss': 'Up to 25 % of what I invest', 'saving': 'Every month',
           'finances': 'Emergency savings for 3+ months; I stop buying when money is tight'}
