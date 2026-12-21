"""Power check of the release rule (the external review of 20/12/2026, finding H1; rules in docs/dev/backtesting.md,
"Repair of the release hurdle"): synthetic events with a built-in edge must be released, events without an edge
must not. Used by tests/test_backtest_power.py at every change of the release logic; run directly it prints how
often edges of 0, 2, 4 and 6 points pass over 12 seeds, with the spread under "no edge" (now) and the spread over
the kinds of the test (before 20/12/2026), and (finding H2) how large a built-in drift after the signals is
measured on synthetic prices with the baseline outside the signal windows (now) and on all days (before).

    python backtests/power_check.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ASSETS, YEARS, KINDS, SPREAD, TRIALS = 50, 10, 8, 15.0, 179
HORIZON = 60
DATA_OK = {'expected asset-months': 100, 'missing asset-months': 0, 'split problems': []}


def synthetic(edge, seed, assets=ASSETS, years=YEARS, kinds=KINDS):
    """(events, base): kind 'k0' has a built-in edge of `edge` points in 60 days, kinds 'k1'.. none. About 12
    cases per asset and kind, 120-300 trading days apart; 60-day results normal with SPREAD points; baseline 0."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2014-01-01', periods=252 * years)
    rows = []
    for a in range(assets):
        for k in range(kinds):
            t = int(rng.integers(0, 120))
            while t < len(dates) - HORIZON:
                rows.append({'asset': f'A{a}', 't': t, 'date': dates[t], 'kind': f'k{k}', 'sign': 1,
                             f'r{HORIZON}': rng.normal(edge if k == 0 else 0.0, SPREAD)})
                t += int(rng.integers(120, 300))
    zero = pd.DataFrame({'date': dates, f'r{HORIZON}': 0.0, f'low{HORIZON}': 0.0, f'high{HORIZON}': 0.0})
    return pd.DataFrame(rows), {f'A{a}': zero for a in range(assets)}


def decisions(events, base, old_spread=False):
    """{kind: released?} as common.judge decides (rule 10, the market figure, the DSR with the weeks counted
    with their overlap, data report; no PBO, no random test). old_spread: the Sharpe spread over the kinds of
    the test and the plain number of weeks, as before 20/12/2026."""
    series, tables = {}, {}
    for kind, group in events.groupby('kind'):
        tables[kind] = common.evaluate(group, base, (HORIZON,))
        series[kind] = common.clusters(common.validation_cases(group, base, HORIZON))
    variance = None
    if old_spread:
        sharpes = [x.mean() / x.std(ddof=1) for x in series.values() if len(x) > 2 and x.std(ddof=1) > 0]
        variance = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0
    found = {}
    for kind, table in tables.items():
        rule10 = common.verdict(table)
        weeks = None if old_spread else common.effective_weeks(series[kind], HORIZON)
        dsr = common.deflated_sharpe(series[kind], TRIALS, variance, periods=weeks)
        market = None if old_spread else common.market_check(table, rule10)
        found[kind] = common.release(rule10, dsr, data=DATA_OK, market=market).startswith('RELEASED')
    return found


def market_only(seed, lift=6.0, assets=ASSETS, years=YEARS):
    """(events, base): a signal without an edge of its own that fires when the market is about to rise (H2
    rest, 21/12/2026). All assets share one market result per day (mean 0); the kind 'k0' fires on days whose
    market result is about `lift` points above the mean, its own result is the market plus noise. Against an
    ordinary day of the same asset it looks like an edge of `lift` points, against the market like none."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2014-01-01', periods=252 * years)
    market = rng.normal(0.0, 8.0, len(dates))
    market -= market.mean()
    good = np.flatnonzero((market > lift - 4) & (market < lift + 4) & (np.arange(len(dates)) < len(dates) - HORIZON))
    rows = []
    for a in range(assets):
        for t in np.sort(rng.choice(good, size=12, replace=False)):
            rows.append({'asset': f'A{a}', 't': int(t), 'date': dates[t], 'kind': 'k0', 'sign': 1,
                         f'r{HORIZON}': market[t] + rng.normal(0.0, SPREAD)})
    frame = pd.DataFrame({'date': dates, f'r{HORIZON}': market, f'low{HORIZON}': 0.0, f'high{HORIZON}': 0.0})
    return pd.DataFrame(rows), {f'A{a}': frame for a in range(assets)}


def drift_prices(edge, seed, assets=ASSETS, years=YEARS, per_year=3, apart=False):
    """(events, base) from synthetic prices (H2): random daily changes, about `per_year` signals per asset and
    year, each followed by a drift of `edge` % over the next HORIZON days; the baseline from the same prices.
    apart: the signals of an asset are at least HORIZON days apart (the re-check's case of 21/12/2026: a known
    limit - a day far from the last signal is then close to the next one and carries its drift)."""
    rng = np.random.default_rng(seed)
    n = 252 * years
    dates = pd.bdate_range('2014-01-01', periods=n)
    rows, base = [], {}
    for a in range(assets):
        steps = rng.normal(0.0003, 0.015, n)
        signals = np.sort(rng.choice(np.arange(10, n - HORIZON - 2), size=per_year * years, replace=False))
        if apart:
            signals, t = [], int(rng.integers(10, 80))
            while t < n - HORIZON - 2:
                signals.append(t)
                t += HORIZON + int(rng.integers(0, 2 * (252 // per_year - HORIZON) + 1))
            signals = np.array(signals)
        for t in signals:
            steps[t + 1:t + 1 + HORIZON] += np.log(1 + edge / 100) / HORIZON
        close = 100 * np.exp(np.cumsum(steps))
        frame = pd.DataFrame({'Date': dates, 'Price': close, 'PriceOpen': np.r_[close[0], close[:-1]],
                              'PriceHigh': close, 'PriceLow': close})
        base[f'A{a}'] = common.baseline(frame, (HORIZON,))
        rows += [{'asset': f'A{a}', 't': int(t), 'date': dates[t], 'kind': 'k0', 'sign': 1,
                  f'r{HORIZON}': base[f'A{a}'][f'r{HORIZON}'].iloc[t]} for t in signals]
    return pd.DataFrame(rows), base


def measured_drift(events, base):
    """(now, before): the measured excess of the drift kind over 60 days - the baseline outside the signal
    windows (common.validation_cases) and on all days of the asset (before 20/12/2026)."""
    cases = common.validation_cases(events, base, HORIZON)
    every_day = {asset: b[f'r{HORIZON}'].mean() - common.COSTS for asset, b in base.items()}
    before = (cases['signed'] - cases['asset'].map(every_day)).mean()
    return cases['excess'].mean(), before


def method_check(seed):
    """(verdict with a 3-point gain, verdict with none) of common.compare_methods (finding M4): B = the events of
    A plus 3 points, then B = other events of the same distribution."""
    events, base = synthetic(0, seed)
    a = events[events['kind'] == 'k1']
    better = common.compare_methods(a, base, a.assign(**{f'r{HORIZON}': a[f'r{HORIZON}'] + 3.0}), base, HORIZON)
    same = common.compare_methods(a, base, events[events['kind'] == 'k2'].assign(kind='k1'), base, HORIZON)
    return better['verdict'], same['verdict']


def study(seeds=12):
    print(f"{ASSETS} synthetic assets, {YEARS} years, {KINDS} kinds (one with an edge), {TRIALS} trials")
    for edge in (0, 2, 4, 6):
        counts = {False: [0, 0], True: [0, 0]}
        for seed in range(seeds):
            events, base = synthetic(edge, seed)
            for old in (False, True):
                found = decisions(events, base, old)
                counts[old][0] += found['k0']
                counts[old][1] += sum(found[k] for k in found if k != 'k0')
        print(f"edge {edge} points: released now {counts[False][0]}/{seeds} (no-edge kinds {counts[False][1]}/"
              f"{seeds * (KINDS - 1)}), before {counts[True][0]}/{seeds} (no-edge kinds {counts[True][1]})")
    released = sum(decisions(*market_only(seed))['k0'] for seed in range(seeds))
    own = np.mean([common.validation_cases(*market_only(seed), HORIZON)['excess'].mean() for seed in range(4)])
    print(f"a signal that only rises with the market ({own:+.1f} points over its own baseline): released "
          f"{released}/{seeds}")
    found = [method_check(seed) for seed in range(10)]
    print(f"method comparison over 10 seeds: 3 points better found {sum(f[0] == 'B better' for f in found)}/10, "
          f"no difference found {sum(f[1] == 'no measurable difference' for f in found)}/10")
    for edge in (0, 6):
        for apart in (False, True):
            found = [measured_drift(*drift_prices(edge, seed, apart=apart)) for seed in range(4)]
            print(f"drift of {edge} points, signals {'at least 60 days apart (known limit)' if apart else 'at random days'}: "
                  f"measured now {np.mean([f[0] for f in found]):.2f}, before {np.mean([f[1] for f in found]):.2f} (4 seeds)")


if __name__ == '__main__':
    study()
