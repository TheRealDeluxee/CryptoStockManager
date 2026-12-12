"""Builds quality_list.txt, the fixed comparison list of the quality figures (written down on 12/12/2026,
docs/dev/decisions.md "Quality figures against a fixed list"): the user's own stocks were a one-sided comparison
group (mostly industrials and technology). Rule: per Yahoo sector (11) the 5 largest companies listed in the USA and
the 4 largest listed in Europe, by market value in euro on the day of the run (Yahoo marketCap), chosen from the
candidates below (large companies of each sector, US and European home listings). 11 x 9 = 99 companies.
The sector is Yahoo's, not the one the candidate is listed under here. Not part of the program.
Run: python -I backtests/quality_list.py  (writes quality_list.txt and results/quality_list_candidates.csv)"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ROOT, setup   # noqa: E402

import pandas as pd   # noqa: E402

func, cl = setup()
US_COUNT, EUROPE_COUNT = 5, 4
OUT = os.path.join(ROOT, 'quality_list.txt')

# Candidates: large companies of each sector, US listings without suffix, European home listings with it
CANDIDATES = {
    'Technology': 'AAPL MSFT NVDA AVGO ORCL CRM AMD ADBE CSCO ACN IBM INTU TXN QCOM NOW AMAT '
                  'ASML.AS SAP.DE IFX.DE CAP.PA DSY.PA STMPA.PA ADYEN.AS NOKIA.HE ERIC-B.ST ASM.AS BESI.AS HEXA-B.ST',
    'Communication Services': 'GOOGL META NFLX TMUS DIS VZ T CMCSA CHTR EA '
                              'DTE.DE UMG.AS ORA.PA VOD.L TEF.MC PUB.PA BT-A.L TEL.OL CLNX.MC SCMN.SW KPN.AS PRX.AS',
    'Consumer Cyclical': 'AMZN TSLA HD MCD BKNG LOW TJX SBUX NKE ORLY GM F MAR '
                         'MC.PA RMS.PA ITX.MC CFR.SW RACE.MI MBG.DE BMW.DE P911.DE VOW3.DE STLAM.MI ADS.DE CPG.L KER.PA',
    'Consumer Defensive': 'WMT COST PG KO PEP PM MDLZ MO CL TGT KDP GIS KMB '
                          'NESN.SW OR.PA ULVR.L ABI.BR BATS.L DGE.L RI.PA HEIA.AS TSCO.L AD.AS RKT.L CARL-B.CO '
                          'BEI.DE BN.PA',
    'Healthcare': 'LLY UNH JNJ ABBV MRK TMO ABT ISRG DHR PFE AMGN BMY SYK GILD '
                  'NOVO-B.CO AZN.L NOVN.SW RO.SW SAN.PA GSK.L EL.PA BAYN.DE MRK.DE SHL.DE LONN.SW ALC.SW PHIA.AS '
                  'ARGX.BR UCB.BR',
    'Financial Services': 'JPM BRK-B V MA BAC WFC GS MS AXP SCHW BLK C SPGI '
                          'HSBA.L ALV.DE UBSG.SW SAN.MC BNP.PA ZURN.SW MUV2.DE CS.PA INGA.AS ISP.MI UCG.MI LSEG.L '
                          'DBK.DE BBVA.MC NDA-FI.HE G.MI DB1.DE HNR1.DE SREN.SW BARC.L LLOY.L ACA.PA GLE.PA',
    'Industrials': 'GE CAT RTX HON UNP UPS BA DE LMT ETN ADP GD NOC WM '
                   'SIE.DE SU.PA AIR.PA SAF.PA REL.L ABBN.SW RHM.DE DHL.DE VOLV-B.ST ATCO-A.ST DG.PA WKL.AS BA.L '
                   'RR.L MTX.DE DSV.CO KNEBV.HE EXPN.L LDO.MI AENA.MC',
    'Energy': 'XOM CVX COP EOG SLB MPC PSX OXY WMB KMI '
              'SHEL.L TTE.PA BP.L EQNR.OL ENI.MI REP.MC GALP.LS AKRBP.OL OMV.VI NESTE.HE',
    'Basic Materials': 'LIN SHW ECL APD FCX NEM DOW NUE CTVA DD '
                       'RIO.L GLEN.L AAL.L AI.PA BAS.DE SIKA.SW GIVN.SW DSFIR.AS HEI.DE HOLN.SW ANTO.L SY1.DE',
    'Utilities': 'NEE SO DUK CEG AEP SRE D EXC XEL '
                 'IBE.MC ENEL.MI EOAN.DE RWE.DE NG.L ENGI.PA EDP.LS SSE.L ELE.MC SRG.MI TRN.MI',
    'Real Estate': 'PLD AMT EQIX WELL SPG PSA O DLR CCI '
                   'VNA.DE SGRO.L URW.PA LEG.DE SPSN.SW PSPN.SW LAND.L BLND.L GFC.PA',
}


def candidate_rows():
    """Yahoo's sector, name, currency and market value of every candidate (a short pause between requests)."""
    rows, rates = [], {}
    for symbol in dict.fromkeys(s for text in CANDIDATES.values() for s in text.split()):
        try:
            info = func.yf.Ticker(symbol).info
        except Exception as error:   # one missing candidate does not stop the list
            print(f"{symbol}: no data ({error})")
            continue
        cap, currency = info.get('marketCap'), info.get('currency') or ''
        if not cap or not currency or info.get('quoteType') != 'EQUITY':
            print(f"{symbol}: no market value ({info.get('quoteType')})")
            continue
        unit = 'GBP' if currency in ('GBp', 'GBX') else currency   # marketCap is in the main unit
        if unit not in rates:
            rates[unit] = func._eur_rate(unit)
        rows.append({'symbol': symbol, 'name': ' '.join((info.get('longName') or info.get('shortName') or symbol).split()),
                     'sector': info.get('sector') or '', 'region': 'Europe' if '.' in symbol else 'USA',
                     'currency': currency, 'cap_eur': cap * rates[unit]})
        time.sleep(0.3)
    return pd.DataFrame(rows)


def run():
    frame = candidate_rows()
    frame.to_csv(os.path.join(RESULTS, 'quality_list_candidates.csv'), sep=';', index=False)
    chosen = []
    for sector in CANDIDATES:
        for region, count in (('USA', US_COUNT), ('Europe', EUROPE_COUNT)):
            group = frame[(frame['sector'] == sector) & (frame['region'] == region)]
            top = group.nlargest(count, 'cap_eur')
            if len(top) < count:
                print(f"{sector} {region}: only {len(top)} candidates")
            chosen.append(top)
    chosen = pd.concat(chosen)
    lines = [
        '# Comparison list of the quality figures (Profit, Safety, Price and Growth in the messages): CaSa ranks a',
        '# stock against these companies, not against your own stocks. It comes with CaSa and is changed only by an',
        '# update: do not edit it (an update needs the file unchanged).',
        f"# Chosen on {time.strftime('%d/%m/%Y')} by backtests/quality_list.py: per Yahoo sector the {US_COUNT} largest "
        f"companies listed in the USA",
        f"# and the {EUROPE_COUNT} largest listed in Europe, by market value in euro on that day, from about "
        f"{len(frame) // 10 * 10} large companies.",
        '# CaSa loads their yearly figures at night (config.ini [schedule] quality_list), each once a week.',
        '# One Yahoo ticker per line; name, sector and region after "#" are only for reading.',
    ]
    for sector in CANDIDATES:
        lines.append(f"\n# {sector}")
        for row in chosen[chosen['sector'] == sector].itertuples():
            lines.append(f"{row.symbol:<11} # {row.name} · {row.region}")
    with open(OUT, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(f"{len(chosen)} companies written to {OUT}")


if __name__ == '__main__':
    run()
