"""Backtest (written down 20/12/2026 before running, docs/dev/backtesting.md "Volume without a price direction"):
the alarms with the score as in v0.1.33 and with the corrected score - high volume with a neutral price signal no
longer counts as a rise in func.tech_analyse2 and func.tech_analyse3 - on the same prices (the price files of
20/12/2026, no new download), otherwise exactly as all_alerts.py and data_correction.py: walk forward day by day,
func.alarm + func.filter, all alarms switched on, 20/60 days from the next open, baseline of the same asset,
independent cases. No trades and no trial: the correction is made because volume without a direction is not a
rise, not because of a result. Not part of the program; method: docs/dev/backtesting.md.
It cannot be repeated with the program of today: since 23/12/2026 the alarms no longer stand on this score. Run it with
CaSa 0.1.42b2 or older.
Run: python backtests/volume_correction.py run <old|new> [assets neutral crypto]
     python backtests/volume_correction.py compare"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_correction as base   # noqa: E402  (its walk forward and its comparison)
from common import RESULTS   # noqa: E402

func = base.func
if not hasattr(func, 'tech_analyse2'):
    raise SystemExit('Run this test with CaSa 0.1.42b2 or older: the alarms no longer stand on this score.')
NEW2, NEW3 = func.tech_analyse2, func.tech_analyse3


def _old_points(price, volume):
    """The points of a price signal and its volume signal as in v0.1.33: a neutral price took the rise branch."""
    return 0 if volume < 0 else price + (-volume if price < 0 else volume)


def old_tech_analyse2(ROC5, VROC5, score):
    return NEW2(ROC5, VROC5, 0)[0], score + _old_points(ROC5, VROC5)


def old_tech_analyse3(SMA7, VMA7, score):
    return NEW3(SMA7, VMA7, 0)[0], score + _old_points(SMA7, VMA7)


def variant(universe_name, which):
    """The same prices for both variants (common.load_prices, version 3, of 20/12/2026); the score rule is set."""
    func.tech_analyse2, func.tech_analyse3 = ((old_tech_analyse2, old_tech_analyse3) if which == 'old'
                                              else (NEW2, NEW3))
    with open(os.path.join(RESULTS, f'prices_{universe_name}_v3.pkl'), 'rb') as file:
        return pickle.load(file)


def events_path(universe_name, which):
    return os.path.join(RESULTS, f'volume_correction_events_{universe_name}_{which}.csv')


base.variant, base.events_path = variant, events_path

if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'run' and len(sys.argv) > 2 and sys.argv[2] in ('old', 'new'):
        base.run(sys.argv[2], sys.argv[3:] or base.UNIVERSES)
    elif command == 'compare':
        # base.compare writes data_correction_compare.csv: keep that result and store this one under its own name
        written = os.path.join(RESULTS, 'data_correction_compare.csv')
        kept = open(written, 'rb').read() if os.path.exists(written) else None
        base.compare()
        os.replace(written, os.path.join(RESULTS, 'volume_correction_compare.csv'))
        if kept is not None:
            with open(written, 'wb') as file:
                file.write(kept)
    else:
        print(__doc__)
