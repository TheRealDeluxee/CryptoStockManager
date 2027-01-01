"""Distance to the target weights, the split of new money and the size of a purchase, worked out by CaSa itself (the user, 01/01/2027: CaSa calculates, the AI
explains). Only plain functions: no file, no internet, no text for a message. Nothing here is a reason to buy or to sell.

Two bases, never mixed:
- base: the value of all stocks and ETFs held. Target weights are percent of it, crypto is not counted.
- whole: everything held in CaSa, with crypto. The largest position, the crypto limit and the loss budget are percent of it. Cash is not known to CaSa."""
import math
from collections import namedtuple

BAND = 0.5   # percentage points around a target that count as "on target", as in the daily P&L (func.TARGET_BAND)
SINGLE = 99   # a target has to be below 100: from here on it means "only this one" (func.SINGLE_TARGET)

# target: % of base or None; qty: what is held now (after partial sales, in the shares of today); price: € or None = not known; company: a single
# company, for which the largest position counts (no ETF, no commodity)
Position = namedtuple('Position', 'key name target qty price company')


def value_of(position):
    """€ of a position, None when its price is not known, 0 when nothing is held."""
    return 0.0 if position.qty <= 0 else None if position.price is None else position.qty * position.price


def gap(target, value, base):
    """€ to the target weight when the total stays the same: above 0 = missing, below 0 = too much."""
    return target / 100 * base - value


def on_target(share, target):
    return abs(share - target) <= BAND or (target >= SINGLE and share > target)


def pieces(amount, position):
    """How many shares an amount is, never more than it pays: whole ones, or hundredths where parts of a share are held already. None without a price."""
    if not position.price:
        return None
    step = 1 if float(position.qty).is_integer() else 100
    return math.copysign(math.floor(abs(amount) / position.price * step + 1e-9) / step, amount) if amount else 0.0


def _most(position, whole, company):
    """€ the position may have at most by the largest position, infinite without a limit."""
    return company / 100 * whole if company is not None and position.company else math.inf


def distances(positions, whole, company=None):
    """Each target beside what is held, with the same total as today. None when the price of a holding is not known: then no share is known.
    {'base', 'rows': [{'position', 'value', 'now', 'points', 'euro', 'pieces', 'limited'}], 'buy', 'sell': € of the shares, 'assigned': % with a target,
    'free': % held without a target}. limited: the largest position allows less than the target."""
    values = [value_of(position) for position in positions]
    if None in values or sum(values) <= 0:
        return None
    base, rows = sum(values), []
    for position, value in zip(positions, values):
        if position.target is None:
            continue
        now, most = value / base * 100, _most(position, whole, company)
        euro = gap(position.target, value, base)
        limited = value + euro > most + 1e-9
        if limited:
            euro = most - value
        elif on_target(now, position.target):
            euro = 0.0
        rows.append({'position': position, 'value': value, 'now': now, 'points': now - position.target, 'euro': euro, 'pieces': pieces(euro, position),
                     'limited': limited})
    paid = [row['euro'] if row['pieces'] is None else row['pieces'] * row['position'].price for row in rows]
    return {'base': base, 'rows': rows, 'buy': sum(euro for euro in paid if euro > 0), 'sell': -sum(euro for euro in paid if euro < 0),
            'assigned': sum(row['position'].target for row in rows),
            'free': sum(value for position, value in zip(positions, values) if position.target is None) / base * 100}


def split(positions, money, whole, company=None):
    """New money on the positions below their target, nothing is sold. Each gets the same part of what it misses at the new total; what is too little for
    a whole share goes, share by share, to the one that misses most. None as in distances, also with nothing held: then the targets are the split.
    {'rows': [{'position', 'euro', 'pieces', 'after', 'limited'}] only with a part of the money, 'left': € that stay}."""
    values = [value_of(position) for position in positions]
    if None in values or money <= 0:
        return None
    base, missing, limited = sum(values) + money, {}, {}
    for number, (position, value) in enumerate(zip(positions, values)):
        if position.target is not None:
            goal, most = position.target / 100 * base, _most(position, whole + money, company)
            missing[number], limited[number] = max(0.0, min(goal, most) - value), goal > most
    total = sum(missing.values())
    part = min(1.0, money / total) if total > 0 else 0.0
    count = {number: pieces(euro * part, positions[number]) for number, euro in missing.items()}
    spent = {number: missing[number] * part if count[number] is None else count[number] * positions[number].price for number in missing}
    left = money - sum(spent.values())
    while True:
        able = [number for number in missing if count[number] is not None and float(positions[number].qty).is_integer()
                and positions[number].price <= left + 1e-9 and spent[number] + positions[number].price <= missing[number] + 1e-9]
        if not able:
            break
        number = max(able, key=lambda number: missing[number] - spent[number])
        count[number] += 1
        spent[number] += positions[number].price
        left -= positions[number].price
    invested = sum(values) + sum(spent.values())
    rows = [{'position': positions[number], 'euro': spent[number], 'pieces': count[number], 'after': (values[number] + spent[number]) / invested * 100,
             'limited': limited[number]} for number in missing if spent[number] > 0]
    return {'rows': rows, 'left': left if left > 0.005 else 0.0}


def purchase(budget=None, distance=None, risk=0.0, most=None, share=0.0, to_target=None):
    """How large a purchase the own rules allow, all in percent of everything held in CaSa. budget: the loss budget; distance: % from the price of the
    purchase down to the loss limit or stop; risk: what the position already held would lose down to its limit; most: the largest position (crypto: the
    limit for all crypto), share: what counts for it now; to_target: what is missing to the target weight.
    {'alone': the purchase by itself, 'together': with the risk already carried, 'room': up to the largest position, 'target', 'allowed': the smallest of
    together, room and target}; None = this rule is not there. {} without any of them."""
    found = {}
    if budget is not None and distance:
        found['alone'] = min(100.0, budget / distance * 100)
        found['together'] = min(100.0, max(0.0, budget - risk) / distance * 100)
    if most is not None:
        found['room'] = max(0.0, most - share)
    if not found:
        return {}
    if to_target is not None:
        found['target'] = max(0.0, to_target)
    found['allowed'] = min(found[key] for key in ('together', 'room', 'target') if key in found)
    return found
