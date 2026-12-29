"""Where the figures CaSa shows come from: the one place for the names, the wording and the links of the data sources. A changed
condition of a provider is changed here (what was read, with its date: docs/dev/decisions.md).

A picture, a message or a file for an AI names only the sources whose data are in it. The callers hand over keys of SOURCES, taken from
the data themselves: Binance is named only when its candles arrived, a table names CoinGecko only when a coin in it has a price.
A pure module: no network, no file."""
import html
import re

def _link(address, words):
    return f'<a href="{address}">{html.escape(words)}</a>'


COINGECKO = _link('https://www.coingecko.com/en/api', 'Powered by CoinGecko')
BINANCE = 'Binance (adapted), CC BY-NC-SA 4.0'
BINANCE_LINKS = f"{_link('https://www.binance.com', 'Binance')} ({_link('https://creativecommons.org/licenses/by-nc-sa/4.0/', 'CC BY-NC-SA 4.0')})"
NACE = 'Source: NACE Rev. 2.1, Eurostat, © European Union, CC BY 4.0, excerpt'   # with the 22 sections in the Screening Guide
YAHOO = _link('https://finance.yahoo.com', 'Yahoo Finance')
# key: words in the picture. "Powered by CoinGecko" is the wording of CoinGecko's terms (4.3), which also ask for a font size of at least 10
# without a unit: 10 points (style.SIZE.source), for all sources (the user, 28/12/2026); Binance's data are under a Creative Commons licence, which asks for the source, the licence and a word that
# the data were changed. The order is the order in the picture.
SOURCES = {
    'yahoo': 'Source: Yahoo Finance',
    'coingecko': 'Powered by CoinGecko',
    'binance-profile': f'Volume profile: {BINANCE}',
    'binance-candles': f'Candles: {BINANCE}',
    'binance-both': f'Candles, volume profile: {BINANCE}',
    'binance': f'Source: {BINANCE}',   # the hourly chart on request: every value
    'yahoo-risk': 'Risk: Yahoo Finance',   # the Investment Risk rests on five years; for coins CoinGecko's free data have one
}
NAMES = {'yahoo': 'Yahoo Finance', 'coingecko': 'Powered by CoinGecko', 'alternative': 'Alternative.me',
         'ofr': 'U.S. Office of Financial Research'}   # in a file for an AI


def known(keys):
    """The keys of SOURCES among keys, each once, in the order of the line. Anything else (a field of an outbox file) is left out."""
    keys = [key for key in keys if isinstance(key, str)] if isinstance(keys, (list, tuple, set)) else []
    return [key for key in SOURCES if key in keys]


def of_chart(asset_type, chart, history=None, volume_bars=None):
    """The sources of a price chart. chart: the drawn values, history and volume_bars: what its volume profile counts."""
    if asset_type != 'crypto':
        return ['yahoo']
    candles = chart is not None and 'PriceOpen' in chart   # func.alarm_candles
    profile = volume_bars is not None or (history is not None and 'ProfileHigh' in history)   # hourly bars, func.crypto_day_range
    return ['coingecko'] + (['binance-both'] if candles and profile else ['binance-candles'] if candles else
                            ['binance-profile'] if profile else [])


def of_table(frame, column):
    """The sources of a table with the columns Type and `column` (the price or the value): only rows with a figure count."""
    if frame is None or frame.empty or 'Type' not in frame:
        return []
    kinds = frame.loc[frame[column].notna() & (frame[column] != 0), 'Type']
    keys = (['yahoo'] if (kinds != 'crypto').any() else []) + (['coingecko'] if (kinds == 'crypto').any() else [])
    return known(keys + (['yahoo-risk'] if keys and 'Risk' in frame and frame['Risk'].notna().any() else []))


def of_kinds(kinds):
    """The sources for the asset types ('stock', 'crypto') whose prices are used."""
    return known((['yahoo'] if 'stock' in kinds else []) + (['coingecko'] if 'crypto' in kinds else []))


def of_risk(message):
    """The source of the Investment Risk, when a message gives the class."""
    return ['yahoo-risk'] if re.search(r'Investment Risk(?:</\w+>)*: \d', message or '') else []


def for_picture(keys):
    """The words for style.source_line, CoinGecko first. Yahoo stands there once."""
    keys = known(keys)
    return [SOURCES[key] for key in sorted((key for key in keys if key != 'yahoo-risk' or 'yahoo' not in keys), key=lambda key: key != 'coingecko')]


def for_message(keys):
    """The sources of a message (Telegram HTML), one a line and with links; '' without any (the user's form, 26/12/2026)."""
    keys = known(keys)
    lines = [COINGECKO] if 'coingecko' in keys else []
    if any(key.startswith('binance') for key in keys):
        lines.append(f'Market data · {BINANCE_LINKS}')
    what = {(True, False): 'Market data', (True, True): 'Market &amp; risk data', (False, True): 'Risk data'}.get(('yahoo' in keys, 'yahoo-risk' in keys))
    if what:
        lines.append(f'{what} · {YAHOO}')
    return '\n'.join(lines)


def below(link, keys):
    """The end of every output with a picture, table or chart: the link to its explanation, an empty line, the sources."""
    return '\n\n'.join(filter(None, [link, for_message(keys)]))


def for_ai(uses):
    """The line in a request or file for an AI. uses: [(key of NAMES, [what comes from it])]; a source without a use is left out."""
    parts = [f"{NAMES[key]} ({', '.join(what)})" for key, what in uses if what]
    return f"Data sources: {'; '.join(parts)}." if parts else ''
