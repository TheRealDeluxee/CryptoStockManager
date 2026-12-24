"""Phase band: end the newest phase when it makes no progress any more (the user's two charts, 23/12/2026). Display only,
no returns, no trial. Rules written down before running in docs/dev/backtesting.md (Planned, "Phase band, earlier end
without progress", and "Phase band, stricter progress" with the word strict in front of the other arguments).

    python backtests/phase_progress.py                 neutral, assets
    python backtests/phase_progress.py EUR EUR ...     the newest strip of the stocks of `assets` with these last prices
"""
import inspect
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import phase_old as phases  # noqa: E402  (the method up to 0.1.42b11)
from phase_turn import DAYS, LOOK, jobs  # noqa: E402

STRICT = 'strict' in sys.argv or os.environ.get('PHASE_STRICT') == '1'
os.environ['PHASE_STRICT'] = '1' if STRICT else '0'       # for the worker processes
VARIANTS = (0, 10, 12, 15, 20) if STRICT else (0, 8, 10, 12, 15)   # days without progress; 0 = the band as it is
_source = inspect.getsource(phases.structure)
assert _source.count('    return seg\n') == 1
_space = dict(vars(phases))
exec(_source.replace('    return seg\n', '    return seg, st\n'), _space)   # our own code: the state of the last day too
state_of = _space['structure']


def strict(close, unit, start, s):
    """(last progress, ext): progress is a close MARGIN ATR beyond the last progress close or, after a pullback of SWING
    ATR, beyond the extreme before it; ext is that extreme."""
    anchor = ext = progress = start
    locked = False
    for t in range(start + 1, len(close)):
        if s * (close[t] - close[ext if locked else anchor]) >= phases.MARGIN * unit[t]:
            anchor = ext = progress = t
            locked = False
        elif not locked and s * (close[t] - close[ext]) > 0:
            ext = t
        elif not locked and s * (close[ext] - close[t]) >= phases.SWING * unit[t]:
            locked = True
    return progress, ext


def strips(df):
    """{S: labels of the shown days}, and (direction, index of the low or high, days without progress, ATR) or None."""
    base = phases.phases4(df, quiet=None)   # the band before the change
    strip = np.full(phases.SHOWN, 'none', dtype=object)
    for a, b, word in base:
        strip[a:b + 1] = word
    found = {stall: strip for stall in VARIANTS}
    s = {'rising': 1, 'falling': -1}.get(base[-1][2], 0)
    part = df.tail(phases.WINDOW)
    unit = phases.atr(part).rolling(phases.MEDIAN, min_periods=20).median().bfill().to_numpy()
    if not s:
        return found, None
    seg, st = state_of(part['Price'].to_numpy(float), unit, phases.TURN, phases.STALL)
    if st['mode'] != s:
        return found, None
    n = len(part)
    if STRICT:
        st['progress'], st['ext'] = strict(part['Price'].to_numpy(float), unit, seg[-1][0], s)
    waited, since = n - 1 - st['progress'], n - 1 - st['ext']
    for stall in VARIANTS[1:]:
        if waited >= stall and since:
            cut = strip.copy()
            cut[max(0, phases.SHOWN - since):] = 'sideways' if since >= phases.LEAST else 'unclear'
            found[stall] = cut
    return found, (s, len(df) - 1 - since, waited, unit[-1])


def one(job):
    _, df, starts = job
    close = df['Price'].to_numpy(float)
    rows, cuts, usual = [], {}, []
    for start in starts:
        before = None
        for day in range(start, start + DAYS):
            now, info = strips(df.iloc[:day + 1])
            if info:
                s, ext, waited, unit = info
                ahead = s * (close[day + 1:day + 1 + LOOK] - close[ext])
                went = (bool((ahead >= 2.5 * unit).any()), bool((ahead > 0).any()))
                usual.append((s, *went))
                for stall in VARIANTS[1:]:
                    if waited >= stall:
                        cuts.setdefault((stall, s, ext), (day - ext, *went))
            if before:
                for stall in VARIANTS:
                    old, new = before[stall], now[stall]
                    changed = (old[1:] != new[:-1]).mean()
                    rows.append((stall, changed, changed > 0.2, old[-1] != new[-1], new[-1]))
            before = now
    return rows, [(k[0], k[1], *v) for k, v in cuts.items()], usual


if __name__ == '__main__':
    sys.argv = [word for word in sys.argv if word != 'strict']
    if len(sys.argv) > 1:
        prices = pd.read_pickle(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'prices_assets_v3.pkl'))
        prices = prices[1] if isinstance(prices, tuple) else prices
        for wanted in map(float, sys.argv[1:]):
            for _, df in prices.values():
                df = df.reset_index() if 'Date' not in df else df
                if abs(df['Price'].iloc[-1] / wanted - 1) < 0.02:
                    found, info = strips(df)
                    print(f"\n{wanted}: last {df['Date'].iloc[-1]:%d/%m} {df['Price'].iloc[-1]:.2f}, "
                          + (f"low/high on {df['Date'].iloc[info[1]]:%d/%m}, {info[2]} days without progress" if info else 'no running trend'))
                    for stall, strip in found.items():
                        marks = np.flatnonzero(np.r_[True, strip[1:] != strip[:-1]])
                        print(f"  S{stall}: " + ', '.join(f"{strip[m]} from {df['Date'].iloc[len(df) - 100 + m]:%d/%m}" for m in marks))
        sys.exit()
    for universe in ('neutral', 'assets'):
        with ProcessPoolExecutor(6) as pool:
            done = list(pool.map(one, list(jobs(universe)), chunksize=2))
        rows = pd.DataFrame([r for d in done for r in d[0]], columns=['S', 'a', 'b', 'c', 'label'])
        cuts = pd.DataFrame([r for d in done for r in d[1]], columns=['S', 'side', 'delay', 'went_on', 'any_new'])
        usual = pd.DataFrame([r for d in done for r in d[2]], columns=['side', 'went_on', 'any_new'])
        print(f"\n{universe}: {len(done)} stocks, {len(rows) // len(VARIANTS)} day pairs")
        print((rows.groupby('S').agg(a=('a', 'mean'), b=('b', 'mean'), c=('c', 'mean')) * [100, 100, 60]).round(2).to_string())
        print(rows.groupby('S')['label'].value_counts(normalize=True).unstack().mul(100).round(1).to_string())
        print(cuts.groupby(['S', 'side']).agg(n=('delay', 'size'), delay=('delay', 'median'), went_on=('went_on', 'mean'), any_new=('any_new', 'mean')).round(2).to_string())
        print(cuts.groupby('S')[['went_on', 'any_new']].mean().round(2).to_string())
        print('all days with a running trend:\n' + usual.groupby('side')[['went_on', 'any_new']].mean().round(2).to_string(), usual['went_on'].mean().round(2))
