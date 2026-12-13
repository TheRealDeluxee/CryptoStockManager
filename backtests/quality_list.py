"""Builds quality_list.txt, the fixed comparison list of the quality figures (written down on 12/12/2026,
docs/dev/decisions.md "Quality figures against a fixed list"; widened on 13/12/2026 at the user's wish so that a stock
is ranked within its sector, as Seeking Alpha does: 9 companies per sector were too few for a rank).
Rule: per Yahoo sector (11) the 17 largest companies listed in the USA and the 13 largest listed in Europe, by market
value in euro on the day of the run. Candidates: every stock of the sector on the main US and European exchanges
from Yahoo's screener. A company counts once (one share class and listing). Europe = a European company (Yahoo's
country) listed at home, or without a home listing traded more in Europe than in the USA; USA = every other
company with a US listing: Asian, Canadian or Australian ones (e.g. TSMC, Toyota) and companies with a seat in
Europe that trade in New York (Accenture, Medtronic, Linde). 11 x 30 = 330 companies. Not part of the program.
Run: python -I backtests/quality_list.py  (writes quality_list.txt and results/quality_list_candidates.csv)"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, setup   # noqa: E402

import pandas as pd   # noqa: E402

func, cl = setup()
US_COUNT, EUROPE_COUNT = 17, 13
OUT = os.path.join(ROOT, 'quality_list.txt')
SECTORS = ['Technology', 'Communication Services', 'Consumer Cyclical', 'Consumer Defensive', 'Healthcare',
           'Financial Services', 'Industrials', 'Energy', 'Basic Materials', 'Utilities', 'Real Estate']
US_EXCHANGES = ['NMS', 'NYQ', 'NGM', 'NCM', 'ASE']          # Nasdaq, NYSE, NYSE American (no OTC)
EUROPE_EXCHANGES = {'GER': 'Germany', 'PAR': 'France', 'LSE': 'United Kingdom', 'AMS': 'Netherlands',
                    'EBS': 'Switzerland', 'MCE': 'Spain', 'MIL': 'Italy', 'STO': 'Sweden', 'CPH': 'Denmark',
                    'HEL': 'Finland', 'OSL': 'Norway', 'BRU': 'Belgium', 'VIE': 'Austria', 'LIS': 'Portugal',
                    'ISE': 'Ireland'}                       # home exchanges (Xetra, not Frankfurt)
EUROPE_REGIONS = ['de', 'fr', 'gb', 'nl', 'ch', 'es', 'it', 'se', 'dk', 'fi', 'no', 'be', 'at', 'pt', 'ie']
EUROPE_COUNTRIES = set(EUROPE_EXCHANGES.values()) | {'Luxembourg', 'Jersey', 'Guernsey', 'Isle of Man', 'Poland',
                                                     'Greece', 'Czech Republic', 'Hungary', 'Iceland', 'Cyprus',
                                                     'Malta', 'Monaco', 'Gibraltar', 'Faroe Islands'}
MIN_CAP = 5e9   # first filter of the screener only; the order is by market value in euro


def screen(sector, region):
    """All quotes of the sector on the exchanges of the region (pages of 250)."""
    if region == 'USA':
        places = [func.yf.EquityQuery('is-in', ['exchange', *US_EXCHANGES]), func.yf.EquityQuery('eq', ['region', 'us'])]
    else:
        places = [func.yf.EquityQuery('is-in', ['exchange', *EUROPE_EXCHANGES]),
                  func.yf.EquityQuery('is-in', ['region', *EUROPE_REGIONS])]
    query = func.yf.EquityQuery('and', [func.yf.EquityQuery('eq', ['sector', sector]), *places,
                                        func.yf.EquityQuery('gt', ['intradaymarketcap', MIN_CAP])])
    quotes, offset = [], 0
    while True:
        result = func.yf.screen(query, offset=offset, size=250, sortField='intradaymarketcap', sortAsc=False)
        page = result.get('quotes', [])
        quotes += page
        offset += len(page)
        if not page or offset >= (result.get('total') or 0) or offset >= 1500:
            return quotes
        time.sleep(1)


def company(name):
    """Key of a company across its listings and share classes (Yahoo's long name, without punctuation)."""
    return re.sub(r'[^a-z0-9]+', ' ', (name or '').lower()).strip()


def quotes_of(sector, rates):
    """The listings of a sector on the US and European exchanges as a table: symbol, company key, name, region of
    the exchange, exchange, market value and daily trading in euro."""
    rows = []
    for region in ('USA', 'Europe'):
        for quote in screen(sector, region):
            symbol, cap, currency = quote.get('symbol', ''), quote.get('marketCap'), quote.get('currency') or ''
            if quote.get('quoteType') != 'EQUITY' or not cap or not currency:
                continue
            if re.match(r'^0[0-9A-Z]{3}\.L$', symbol):   # London's order book for foreign shares
                continue
            unit = 'GBP' if currency in ('GBp', 'GBX') else currency   # marketCap is in the main unit
            if unit not in rates:
                try:
                    rates[unit] = func._eur_rate(unit)
                except Exception:
                    rates[unit] = None
            if not rates[unit]:
                continue
            price = (quote.get('regularMarketPrice') or 0) * (0.01 if currency in ('GBp', 'GBX') else 1)
            rows.append({'symbol': symbol, 'key': company(quote.get('longName') or quote.get('shortName')),
                         'name': ' '.join((quote.get('longName') or quote.get('shortName') or symbol).split()),
                         'region': region, 'exchange': quote.get('exchange'), 'cap_eur': cap * rates[unit],
                         'turnover_eur': (quote.get('averageDailyVolume3Month') or 0) * price * rates[unit]})
        time.sleep(1)
    return pd.DataFrame(rows)


def best(listings, old):
    """The listing to use: one from the old list, else the one with the most trading."""
    known = listings[listings['symbol'].isin(old)]
    return (known if not known.empty else listings).sort_values('turnover_eur', ascending=False)['symbol'].iloc[0]


def sector_companies(sector, rates, old):
    """The US_COUNT largest companies of the sector listed in the USA and the EUROPE_COUNT largest European ones.
    A European company (Yahoo's country) counts as European when it is listed at home (an exchange of its country)
    or, without a home listing (e.g. Luxembourg), when it trades more in Europe than in the USA; otherwise as USA
    (Accenture, Medtronic, Linde: seat in Ireland, traded in New York). Every other company counts as USA when it
    has a US listing (TSMC, Toyota). One listing per company and share class."""
    frame = quotes_of(sector, rates)
    chosen = {'USA': [], 'Europe': []}
    wanted = {'USA': US_COUNT, 'Europe': EUROPE_COUNT}
    if frame.empty:
        return chosen
    caps = frame.groupby('key')['cap_eur'].max().sort_values(ascending=False)
    for key, cap in caps.items():
        if all(len(chosen[region]) >= wanted[region] for region in chosen):
            break
        listings = frame[frame['key'] == key]
        us, europe = listings[listings['region'] == 'USA'], listings[listings['region'] == 'Europe']
        try:
            info = func.yf.Ticker(best(listings, old)).info
        except Exception as error:   # one missing company does not stop the list
            print(f"{key}: no data ({error})", flush=True)
            continue
        time.sleep(0.4)
        country = info.get('country') or ''
        if info.get('sector') != sector or info.get('quoteType') != 'EQUITY':
            continue
        home = europe[europe['exchange'].map(EUROPE_EXCHANGES) == country]
        if home.empty and country in EUROPE_COUNTRIES:   # the home listing under another name (Saipem in Milan,
            # "Saipem SpA" in Vienna): same first word and nearly the same market value
            first = key.split(' ')[0]
            home = frame[(frame['exchange'].map(EUROPE_EXCHANGES) == country)
                         & (frame['key'].str.split(' ').str[0] == first) & ((frame['cap_eur'] / cap - 1).abs() < 0.05)]
        if country in EUROPE_COUNTRIES and (not home.empty or (not europe.empty and europe['turnover_eur'].max()
                                                                > (us['turnover_eur'].max() if not us.empty else 0))):
            region, symbol = 'Europe', best(home if not home.empty else europe, old)
        elif not us.empty:
            region, symbol = 'USA', best(us, old)
        else:
            continue   # e.g. a Japanese company only on Xetra
        if len(chosen[region]) >= wanted[region]:
            continue
        name = ' '.join((info.get('longName') or listings['name'].iloc[0]).split())
        # the same company under two names (e.g. "Siemens AG" / "Siemens Aktiengesellschaft"): same country, same
        # first word and nearly the same market value
        first = company(name).split(' ')[0]
        if any(row['country'] == country and company(row['name']).split(' ')[0] == first
               and abs(row['cap_eur'] / cap - 1) < 0.05 for rows in chosen.values() for row in rows):
            continue
        chosen[region].append({'symbol': symbol, 'name': name, 'sector': sector, 'region': region,
                               'country': country, 'cap_eur': cap})
    for region in chosen:
        if len(chosen[region]) < wanted[region]:
            print(f"{sector} {region}: only {len(chosen[region])} companies", flush=True)
    return chosen


def run():
    old = set(func.read_quality_list(OUT))
    rates, chosen = {}, []
    for sector in SECTORS:
        companies = sector_companies(sector, rates, old)
        for region in ('USA', 'Europe'):
            print(f"{sector} {region}: " + ', '.join(row['symbol'] for row in companies[region]), flush=True)
            chosen += companies[region]
    frame = pd.DataFrame(chosen)
    frame.to_csv(os.path.join(RESULTS, 'quality_list_candidates.csv'), sep=';', index=False)
    lines = [
        '# Comparison list of the quality figures (Profit, Safety, Price and Growth in the messages): CaSa ranks a',
        '# stock against the companies of its sector in this list, not against your own stocks. It comes with CaSa',
        '# and is changed only by an update: do not edit it (an update needs the file unchanged).',
        f"# Chosen on {time.strftime('%d/%m/%Y')} by backtests/quality_list.py: per Yahoo sector the {US_COUNT} largest "
        f"companies listed in the USA",
        f"# (also Asian and other companies with a US listing) and the {EUROPE_COUNT} largest European companies, "
        f"by market value in euro on",
        "# that day, from all stocks of the sector on the main US and European exchanges (Yahoo's screener).",
        '# CaSa loads their yearly figures at night (config.ini [schedule] quality_list), each once a week.',
        '# One Yahoo ticker per line; name, sector and region after "#" are only for reading.',
    ]
    for sector in SECTORS:
        lines.append(f"\n# {sector}")
        for row in frame[frame['sector'] == sector].itertuples():
            where = 'USA' if row.country == 'United States' else f"USA, {row.country}" if row.region == 'USA' \
                else f"Europe, {row.country}"
            lines.append(f"{row.symbol:<11} # {row.name} · {where}")
    with open(OUT, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(f"{len(frame)} companies written to {OUT}")


if __name__ == '__main__':
    run()
