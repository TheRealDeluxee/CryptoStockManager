"""A check of the comparisons of backtests/phase_signals_judge.py on made-up prices (rule 23 of docs/dev/backtesting.md):
random walks without drift and without memory, a state that the price itself makes (more than 12 % below the high of the
last 40 days) and three signals inside it. Whatever follows a signal here is chance, so every comparison should read zero:
A (the stock's ordinary day), B (the stock's ordinary day in that state), D (the other stocks in that state on that day).
Nothing of CaSa and no real price in it.

    python backtests/phase_signals_toy.py [worlds]"""
import sys

import numpy as np

H = 20


def world(seed, assets=120, days=900, common=0.008, own=0.015):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, common, days)
    logs = market[None, :] + rng.normal(0, own, (assets, days))
    price = np.exp(np.cumsum(logs, axis=1))
    forward = np.full((assets, days), np.nan)
    forward[:, :days - H - 1] = price[:, H + 1:] / price[:, 1:days - H] - 1      # bought at the next close, held H days
    high = np.full((assets, days), np.nan)
    for t in range(40, days):
        high[:, t] = price[:, t - 40:t + 1].max(axis=1)
    falling = price < 0.88 * high                                                   # a state that lasts as long as the price stays low
    move = np.full((assets, days), np.nan)
    move[:, 5:] = price[:, 5:] / price[:, :-5] - 1
    up = (move > 0.05) & falling
    down = (move < -0.05) & falling
    first = lambda m: m & ~np.c_[np.zeros((assets, 1), bool), m[:, :-1]]
    return forward * 100, falling, first(up), first(down), first(falling)


def excess(forward, falling, signal):
    known = np.isfinite(forward)
    base_a = np.nanmean(forward, axis=1, keepdims=True)
    in_state = np.where(falling & known, forward, np.nan)
    with np.errstate(all='ignore'):
        base_b = np.nanmean(in_state, axis=1, keepdims=True)
    own = forward - base_a
    state_sum = np.nansum(np.where(falling & known, own, 0.0), axis=0)
    state_n = (falling & known).sum(axis=0)
    rows, cols = np.nonzero(signal & known)
    if not len(rows):
        return np.nan, np.nan, np.nan, 0
    b = forward[rows, cols] - base_b[rows, 0]
    a = own[rows, cols]
    others = state_n[cols] - 1
    good = others >= 5
    d = own[rows, cols][good] - (state_sum[cols][good] - own[rows, cols][good]) / others[good]
    return np.nanmean(a), np.nanmean(b), np.nanmean(d), len(rows)


if __name__ == '__main__':
    worlds = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    found = {'up signal in the state': [], 'down signal in the state': [], 'first day of the state': []}
    for seed in range(worlds):
        forward, falling, up, down, first = world(seed)
        for name, signal in zip(found, (up, down, first)):
            found[name].append(excess(forward, falling, signal))
    print(f'{worlds} worlds; raw result of the signal days minus the comparison, points after {H} days (mean over the worlds, its standard error, spread of one world)')
    for name, values in found.items():
        values = np.array(values, float)
        line = [name.ljust(26), f'cases per world {np.nanmean(values[:, 3]):.0f}']
        for label, column in (('A', 0), ('B', 1), ('D', 2)):
            x = values[:, column]
            x = x[np.isfinite(x)]
            line.append(f'{label}: {x.mean():+.2f} (se {x.std(ddof=1) / np.sqrt(len(x)):.2f}, one world {x.std(ddof=1):.2f})')
        print('  '.join(line))
