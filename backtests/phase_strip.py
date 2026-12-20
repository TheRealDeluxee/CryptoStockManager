"""Phase strip of the chart (the user's idea 20/12/2026): rising / sideways / falling stretches below the price,
display only. Not a signal, no trial (no returns). Rules written down before running in docs/dev/backtesting.md
(Planned, "Phase strip in the chart", "Phase strip, round 2", "... round 3" and "... round 4").

    python backtests/phase_strip.py run [2|3|4]       stability of the variants of round 1 (or 2-4), neutral and assets
    python backtests/phase_strip.py blind [2|3|4]     30 bare price charts of neutral for the blind eye check
    python backtests/phase_strip.py compare [2|3|4]   agreement of the variants with the eye check (labels.csv)
    python backtests/phase_strip.py examples [3|4] TICKER ...   today's 100-day chart of each ticker in all variants
                                                                of round 2 (or 3, 4)
"""
import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

HISTORY, SHOWN, EDGE = 250, 100, 5        # days split, days shown, a cut piece needs this many shown days
MOVE, SHARE = 3.0, 0.5                    # a trend: fitted move >= 3 ATR and >= half of its own high-low range
VARIANTS = {1: [(penalty, length) for penalty in (20, 30, 45) for length in (15, 20)],
            2: [(penalty, length) for penalty in (45, 70, 100) for length in (25, 30)]}
DEBOUNCE, LOOKBACK = 6, 20                # round 2: a new newest label counts after 6 splits in a row, of 20
VARIANTS[3] = [(turn, stall) for turn in (5, 6) for stall in (20, 30)]   # round 3: T ATR x S days
WINDOW, SWING, MARGIN = 350, 2.5, 1.0     # round 3: days worked through, zigzag turn and margin in ATR
VARIANTS[4] = VARIANTS[3]
MEDIAN, GAP, LEAST = 250, 15, 25          # round 4: ATR median of 250 days; pause, shortest phase
OUT = os.path.join(common.RESULTS, 'phase_strip')
SEEDS = {1: 2, 2: 3, 3: 4, 4: 5}          # blind charts
FOLDERS = {1: 'blind', 2: 'blind2', 3: 'blind3', 4: 'blind4'}
NAMES = {1: 'rising', -1: 'falling', 0: 'sideways', 2: 'unclear'}


def atr(df, window=14):
    """Wilder's average true range."""
    close = df['Price'].astype(float)
    prev = close.shift(1)
    true_range = pd.concat([df['PriceHigh'] - df['PriceLow'], (df['PriceHigh'] - prev).abs(),
                            (df['PriceLow'] - prev).abs()], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False).mean()


def split(y, min_len, penalty):
    """[(start, end)] (end inclusive): optimal piecewise straight lines through y, each at least min_len values,
    the squared distances plus a penalty per piece as small as possible (dynamic programming)."""
    n = len(y)
    x = np.arange(n, dtype=float)
    sums = [np.concatenate([[0.0], np.cumsum(v)]) for v in (x, x * x, y, y * y, x * y)]
    best, prev = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=int)
    best[0] = 0.0
    for j in range(min_len, n + 1):
        i = np.arange(0, j - min_len + 1)
        k = (j - i).astype(float)
        sx, sxx, sy, syy, sxy = (s[j] - s[i] for s in sums)
        vxx, vyy, vxy = sxx - sx * sx / k, syy - sy * sy / k, sxy - sx * sy / k
        cost = best[i] + (vyy - vxy * vxy / vxx) + penalty
        m = int(np.argmin(cost))
        best[j], prev[j] = cost[m], i[m]
    if not np.isfinite(best[n]):
        return [(0, n - 1)]
    pieces, j = [], n
    while j > 0:
        pieces.append((prev[j], j - 1))
        j = prev[j]
    return pieces[::-1]


def label_of(piece):
    """rising / falling / sideways of closes in ATR units."""
    if len(piece) < 2 or piece.max() == piece.min():
        return 'sideways'
    move = np.polyfit(np.arange(len(piece)), piece, 1)[0] * (len(piece) - 1)
    share = move / (piece.max() - piece.min())
    return ('rising' if move >= MOVE and share >= SHARE else
            'falling' if move <= -MOVE and share <= -SHARE else 'sideways')


def merged(pieces):
    out = []
    for start, end, label in pieces:
        if out and out[-1][2] == label:
            out[-1] = (out[-1][0], end, label)
        else:
            out.append((start, end, label))
    return out


def scaled(df, history=HISTORY):
    part = df.tail(history)
    return part['Price'].to_numpy(float) / float(np.nanmedian(atr(part)))


def phases(df, penalty, min_len, shown=SHOWN, history=HISTORY):
    """Round 1. [(first, last, label)] in positions of the shown values (0 = the first shown), from the last
    `history` rows of df (Price, PriceHigh, PriceLow)."""
    y = scaled(df, history)
    pieces = merged([(start, end, label_of(y[start:end + 1])) for start, end in split(y, min_len, penalty)])
    first = len(y) - min(shown, len(y))
    out = []
    for start, end, label in pieces:
        if end < first:
            continue
        start = max(start, first) - first
        end -= first
        if start == 0 and end + 1 < EDGE and len(pieces) > 1:   # a sliver at the left edge is not drawn
            continue
        out.append((start, end, label))
    return out


def snapped(pieces, y, min_len):
    """Round 2: each boundary moved to the highest close (after a rise / before a fall) or the lowest close (after
    a fall / before a rise) within a third of the minimum length on both sides; labels kept."""
    pieces = [list(p) for p in pieces]
    reach = min_len // 3
    for k in range(1, len(pieces)):
        left, right = pieces[k - 1], pieces[k]
        top = left[2] == 'rising' or right[2] == 'falling'
        lo = max(left[0], right[0] - 1 - reach)          # candidates for the last day of the left piece
        hi = min(right[1] - 1, right[0] - 1 + reach)
        window = y[lo:hi + 1]
        last = lo + int(np.argmax(window) if top else np.argmin(window))
        left[1], right[0] = last, last + 1
    return [tuple(p) for p in pieces]


def base_phases(df, penalty, min_len, shown=SHOWN, history=HISTORY):
    """Round 2 without the held-back newest label: split, labels, merge, boundaries to the extremes, cut to the
    shown values; the piece cut by the left edge labelled from its shown values only."""
    y = scaled(df, history)
    pieces = merged([(start, end, label_of(y[start:end + 1])) for start, end in split(y, min_len, penalty)])
    pieces = snapped(pieces, y, min_len)
    first = len(y) - min(shown, len(y))
    out = []
    for start, end, label in pieces:
        if end < first:
            continue
        if start < first:                                  # cut by the left edge
            if end - first + 1 < EDGE and len(pieces) > 1:
                continue
            label = label_of(y[first:end + 1])
        out.append((max(start, first) - first, end - first, label))
    return merged(out)


def held(last_labels):
    """The newest label after the debounce: a new label counts once it was the last day's label in DEBOUNCE
    splits in a row; last_labels oldest first."""
    out = last_labels[0]
    for i in range(DEBOUNCE - 1, len(last_labels)):
        if len(set(last_labels[i - DEBOUNCE + 1:i + 1])) == 1:
            out = last_labels[i]
    return out


def with_newest(pieces, label):
    pieces = list(pieces)
    pieces[-1] = (pieces[-1][0], pieces[-1][1], label)
    return merged(pieces)


def phases2(df, penalty, min_len, shown=SHOWN, history=HISTORY):
    """Round 2 as it would run in CaSa: [(first, last, label)] of the shown values."""
    n = len(df)
    lasts = [base_phases(df.iloc[:n - k], penalty, min_len, shown, history)[-1][2]
             for k in range(LOOKBACK - 1, 0, -1)]
    pieces = base_phases(df, penalty, min_len, shown, history)
    return with_newest(pieces, held(lasts + [pieces[-1][2]]))


def structure(close, atr_, turn, stall):
    """Round 3: [[start, direction]] (1 rising, -1 falling, 0 sideways) worked out day by day from the swings of the
    closes (a zigzag that turns after SWING ATR). Sideways until the close is `turn` ATR above the first low of the
    chain of rising swing lows that ends at the latest one (rising from that low) or `turn` ATR below the first high
    of the chain of falling swing highs (falling from it). A rise ends when the close is `turn` ATR below its highest
    close, falls MARGIN ATR below its latest swing low, or made no progress for `stall` days (progress: a close
    MARGIN ATR above the last progress close, or a swing low MARGIN ATR above the one before); it ends at the last
    progress close or a higher one after it before the first pullback of SWING ATR, sideways after it."""
    n = len(close)
    seg = [[0, 0]]
    swings = {1: [], -1: []}                  # confirmed swing highs (1) and lows (-1)
    zz_dir, zz_ext, low, high = 0, 0, 0, 0
    st = {'mode': 0, 'base': 0}

    def chain_start(s, t):
        points = [i for i in swings[-s] if i >= st['base']]
        if not points:
            return st['base'] + int(np.argmin(s * close[st['base']:t + 1]))
        k = len(points) - 1
        while k > 0 and s * (close[points[k - 1]] - close[points[k]]) < 0:
            k -= 1
        return points[k]

    def begin(s, start, t):
        while seg and seg[-1][0] >= start:
            seg.pop()
        seg.append([start, s])
        ext = start + int(np.argmax(s * close[start:t + 1]))
        lows = [i for i in swings[-s] if i >= start]
        st.update(mode=s, peak=ext, anchor=ext, ext=ext, progress=ext,
                  last=close[lows[-1]] if lows else close[start],
                  locked=bool((s * (close[ext] - close[ext:t + 1])).max() >= SWING * atr_[t]))

    for t in range(1, n):
        c, a = close[t], atr_[t]
        new = None
        if zz_dir == 0:                       # the first swing
            low = t if c < close[low] else low
            high = t if c > close[high] else high
            if c - close[low] >= SWING * a:
                swings[-1].append(low)
                zz_dir, zz_ext = 1, t
            elif close[high] - c >= SWING * a:
                swings[1].append(high)
                zz_dir, zz_ext = -1, t
        elif zz_dir * (c - close[zz_ext]) >= 0:
            zz_ext = t
        elif zz_dir * (close[zz_ext] - c) >= SWING * a:
            swings[zz_dir].append(zz_ext)
            new = (zz_dir, zz_ext)
            zz_dir, zz_ext = -zz_dir, t
        s = st['mode']
        if s:
            if new and new[0] == -s:                                   # a swing low in a rise
                if s * (close[new[1]] - st['last']) >= MARGIN * a:
                    st['progress'] = t
                st['last'] = close[new[1]]
            if s * (c - close[st['peak']]) > 0:
                st['peak'] = t
            if s * (c - close[st['anchor']]) >= MARGIN * a:
                st.update(anchor=t, ext=t, locked=False, progress=t)
            elif not st['locked']:
                if s * (c - close[st['ext']]) > 0:
                    st['ext'] = t
                elif s * (close[st['ext']] - c) >= SWING * a:
                    st['locked'] = True
            if (s * (close[st['peak']] - c) >= turn * a or s * (st['last'] - c) > MARGIN * a
                    or t - st['progress'] >= stall):
                if st['ext'] + 1 <= t:
                    seg.append([st['ext'] + 1, 0])
                st.update(mode=0, base=st['ext'])
        if st['mode'] == 0:
            for s in (1, -1):
                start = chain_start(s, t)
                if s * (c - close[start]) >= turn * a:
                    begin(s, start, t)
                    break
    return seg


def phases3(df, turn, stall, shown=SHOWN, window=WINDOW):
    """Round 3 as it would run in CaSa: [(first, last, label)] of the shown values, worked out over the last
    `window` rows of df. The piece cut by the left edge keeps its direction only if its shown part moves MOVE ATR
    that way; a sliver under EDGE days at the left edge is not drawn."""
    part = df.tail(window)
    close = part['Price'].to_numpy(float)
    atr_ = atr(part).to_numpy()
    n = len(close)
    direction = [0] * n
    seg = structure(close, atr_, turn, stall)
    for k, (start, s) in enumerate(seg):
        end = seg[k + 1][0] if k + 1 < len(seg) else n
        direction[start:end] = [s] * (end - start)
    first = n - min(shown, n)
    pieces = []
    for i in range(first, n):
        if pieces and pieces[-1][2] == direction[i]:
            pieces[-1][1] = i
        else:
            pieces.append([i, i, direction[i]])
    out = []
    for k, (start, end, s) in enumerate(pieces):
        if k == 0:
            if end - start + 1 < EDGE and len(pieces) > 1:
                continue
            moved = s * close[start:end + 1]
            if s and moved.max() - moved[0] < MOVE * atr_[end]:
                s = 0
        if out and out[-1][2] == s:
            out[-1][1] = end
        else:
            out.append([start, end, s])
    return [(start - first, end - first, NAMES[s]) for start, end, s in out]


def phases4(df, turn, stall, shown=SHOWN, window=WINDOW):
    """Round 4: the phases of round 3 with four changes. (1) The ATR is the median of the daily ATR over the last
    MEDIAN days, so a fast fall does not raise its own bar. (2) The piece cut by the left edge is judged on its
    shown part: it starts at the lowest (rising) or highest (falling) close before its first move of `turn` ATR
    there, sideways before; without such a move it is sideways. (3) A trend phase shorter than LEAST days that is
    not the newest is sideways; a sideways stretch shorter than GAP days between two phases of the same direction
    belongs to them (pauses first, then short phases, then pauses again). (4) The newest phase is "unclear" while it is younger than LEAST days."""
    part = df.tail(window)
    close = part['Price'].to_numpy(float)
    unit = atr(part).rolling(MEDIAN, min_periods=20).median().bfill().to_numpy()
    n = len(close)
    first = n - min(shown, n)
    seg = structure(close, unit, turn, stall)
    pieces = [[start, (seg[k + 1][0] if k + 1 < len(seg) else n) - 1, s] for k, (start, s) in enumerate(seg)]
    for k, (start, end, s) in enumerate(pieces):                      # (2)
        if start < first <= end:
            if s:
                moved = s * close[first:end + 1]
                hit = np.nonzero(moved - np.minimum.accumulate(moved) >= turn * unit[first:end + 1])[0]
                if len(hit):
                    low = first + int(np.argmin(moved[:hit[0] + 1]))
                    pieces[k:k + 1] = ([[start, first - 1, s]] + ([[first, low - 1, 0]] if low > first else [])
                                       + [[low, end, s]])
                else:
                    pieces[k:k + 1] = [[start, first - 1, s], [first, end, 0]]
            break

    def joined(items):
        out = []
        for start, end, s in items:
            if out and out[-1][2] == s:
                out[-1][1] = end
            else:
                out.append([start, end, s])
        return out

    def paused(items):
        items = joined(items)
        for k in range(1, len(items) - 1):
            if (not items[k][2] and items[k][1] - items[k][0] + 1 < GAP
                    and items[k - 1][2] and items[k - 1][2] == items[k + 1][2]):
                items[k][2] = items[k - 1][2]
        return joined(items)

    pieces = paused(pieces)                                            # (3): pauses, short phases, pauses
    for piece in pieces[:-1]:
        if piece[2] and piece[1] - piece[0] + 1 < LEAST:
            piece[2] = 0
    pieces = paused(pieces)
    if pieces[-1][1] - pieces[-1][0] + 1 < LEAST:                       # (4)
        pieces[-1][2] = 2
    out = []
    for start, end, s in pieces:
        if end < first:
            continue
        start = max(start, first)
        if not out and end - start + 1 < EDGE and end < n - 1:
            continue
        out.append([start, end, s])
    return [(start - first, end - first, NAMES[s]) for start, end, s in joined(out)]


def found_by(round_, df, first, second):
    return (phases(df, first, second) if round_ == 1 else phases2(df, first, second) if round_ == 2
            else phases3(df, first, second) if round_ == 3 else phases4(df, first, second))


def per_day(pieces, shown=SHOWN):
    labels = [''] * shown
    for start, end, label in pieces:
        labels[start:end + 1] = [label] * (end - start + 1)
    return labels


def run(round_=1):
    common.setup()
    rng = np.random.default_rng(1)
    rows = []
    for name in ('neutral', 'assets'):
        data = common.load_prices(common.universe(name), name)
        for ticker, (_, df) in data.items():
            n = len(df)
            low = max({1: HISTORY, 2: HISTORY + LOOKBACK, 3: WINDOW, 4: WINDOW}[round_], n - 756)
            if n - 61 <= low:
                continue
            starts = rng.integers(low, n - 61, size=3)
            for penalty, min_len in VARIANTS[round_]:
                for stretch, start in enumerate(starts):
                    old, base = None, {}
                    for t in range(start, start + 61):
                        if round_ != 2:
                            found = found_by(round_, df.iloc[:t], penalty, min_len)
                        else:
                            for u in range(t - LOOKBACK + 1, t + 1):
                                if u not in base:
                                    base[u] = base_phases(df.iloc[:u], penalty, min_len)
                            found = with_newest(base[t], held([base[u][-1][2] for u in range(t - LOOKBACK + 1, t + 1)]))
                        labels, pieces = per_day(found), len(found)
                        if old is not None:
                            changed = np.mean([a != b for a, b in zip(labels[:-1], old[1:])])
                            rows.append({'universe': name, 'ticker': ticker, 'penalty': penalty, 'min_len': min_len,
                                         'stretch': stretch, 'changed': changed, 'newest': labels[-1] != old[-1],
                                         'pieces': pieces, 'newest_label': labels[-1]})
                        old = labels
            print(f"{name} {ticker} done", flush=True)
    table = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    suffix = '' if round_ == 1 else str(round_)
    table.to_csv(os.path.join(OUT, f'run{suffix}.csv'), index=False)
    report(table, suffix)


def report(table, suffix=''):
    """Columns penalty and min_len hold T and S in round 3."""
    lines = []
    names = ('T', 'S') if suffix in ('3', '4') else ('P', 'L')
    for (penalty, min_len), part in table.groupby(['penalty', 'min_len']):
        a = part['changed'].mean() * 100
        b = (part['changed'] > 0.2).mean() * 100
        c = part.groupby(['ticker', 'stretch', 'universe'])['newest'].sum().mean()
        d = part['pieces'].mean()
        ok = a <= 3 and b <= 5 and c <= 2 and d <= 4
        shares = (part['newest_label'].value_counts(normalize=True) * 100).round(0).to_dict()
        lines.append(f"{names[0]} {penalty:>3} {names[1]} {min_len}: (a) changed {a:.1f} %, (b) days > 20 % {b:.1f} %, (c) newest "
                     f"changes per 60 days {c:.2f}, (d) pieces {d:.2f} -> {'passes' if ok else 'fails'}; "
                     f"newest label {shares}")
    for universe, part in table.groupby('universe'):
        lines.append(f"  {universe}: {part['ticker'].nunique()} stocks, {len(part)} day pairs over all variants")
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(OUT, f'run{suffix}.txt'), 'w', encoding='utf-8') as file:
        file.write(text + '\n')


def blind(round_=1):
    """30 bare price charts (no strip, no name) of neutral; the key stays in key.csv."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    common.setup()
    data = common.load_prices(common.universe('neutral'), 'neutral')
    rng = np.random.default_rng(SEEDS[round_])
    tickers = sorted(data)
    folder = os.path.join(OUT, FOLDERS[round_])
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'key.csv'), 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file, delimiter=';')
        for number in range(1, 31):
            ticker = tickers[rng.integers(len(tickers))]
            df = data[ticker][1]
            low = {1: HISTORY, 2: HISTORY + LOOKBACK, 3: WINDOW, 4: WINDOW}[round_]
            t = int(rng.integers(max(low, len(df) - 756), len(df) + 1))
            shown = df['Price'].to_numpy(float)[t - SHOWN:t]
            fig, ax = plt.subplots(figsize=(8, 3.4))
            ax.plot(np.arange(SHOWN), shown, color='black', linewidth=1.4)
            ax.set_xticks(range(0, SHOWN + 1, 10))
            ax.set_xlim(-1, SHOWN)
            ax.grid(True, axis='x', alpha=0.4)
            ax.set_title(f"chart {number:02d}")
            fig.savefig(os.path.join(folder, f"chart_{number:02d}.png"), dpi=90, bbox_inches='tight')
            plt.close(fig)
            writer.writerow([number, ticker, t])
    print(folder)


def compare(round_=1):
    """labels.csv: number;0-38 falling|39-99 sideways (Claude's phases, written before any strip was drawn). Days
    that the eye or the algorithm calls unclear (round 4) are left out of the agreement."""
    common.setup()
    data = common.load_prices(common.universe('neutral'), 'neutral')
    folder = os.path.join(OUT, FOLDERS[round_])
    key = {int(r[0]): (r[1], int(r[2])) for r in csv.reader(open(os.path.join(folder, 'key.csv'), encoding='utf-8'),
                                                              delimiter=';')}
    eye = {}
    for row in csv.reader(open(os.path.join(folder, 'labels.csv'), encoding='utf-8'), delimiter=';'):
        labels = [''] * SHOWN
        for part in row[1].split('|'):
            span, label = part.split()
            first, last = (int(v) for v in span.split('-'))
            labels[first:last + 1] = [label] * (last - first + 1)
        eye[int(row[0])] = labels
    lines = []
    for penalty, min_len in VARIANTS[round_]:
        scores, pieces, unclear = [], [], []
        for number, labels in eye.items():
            ticker, t = key[number]
            df = data[ticker][1].iloc[:t]
            found = found_by(round_, df, penalty, min_len)
            algo = per_day(found)
            both = [(a, b) for a, b in zip(labels, algo) if a and b and 'unclear' not in (a, b)]
            scores.append(np.mean([a == b for a, b in both]))
            pieces.append(len(found))
            unclear.append(sum('unclear' in (a, b) for a, b in zip(labels, algo)) / SHOWN)
        lines.append(f"{'T' if round_ >= 3 else 'P'} {penalty:>3} {'S' if round_ >= 3 else 'L'} {min_len}: agreement "
                     f"{np.mean(scores) * 100:.0f} % (charts at least 70 %: "
                     f"{sum(s >= 0.7 for s in scores)} of {len(scores)}), pieces {np.mean(pieces):.2f}, days left out as "
                     f"unclear {np.mean(unclear) * 100:.0f} %; per chart "
                     + ' '.join(f"{n}:{s * 100:.0f}" for n, s in zip(eye, scores)))
    text = '\n'.join(lines)
    print(text)
    suffix = '' if round_ == 1 else str(round_)
    with open(os.path.join(OUT, f'compare{suffix}.txt'), 'w', encoding='utf-8') as file:
        file.write(text + '\n')


def examples(tickers, round_=2):
    """Today's 100-day chart (prices of the exchange, as CaSa draws it) of each ticker in all variants of a round."""
    func, _ = common.setup()
    for ticker in tickers:
        full = func.exchange_prices(func.finished_days(func.get_stock(ticker, '2y'))[0])
        dates = pd.to_datetime(full['Date']).dt.strftime('%d/%m').tolist()[-SHOWN:]
        for penalty, min_len in VARIANTS[round_]:
            found = found_by(round_, full, penalty, min_len)
            print(f"{ticker} {penalty:>3} {min_len}: " + ' | '.join(
                f"{label} {dates[first]}-{dates[last]}" for first, last, label in found), flush=True)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if command == 'examples':
        given = sys.argv[2:]
        examples(given[1:], int(given[0])) if given and given[0].isdigit() else examples(given)
    else:
        {'run': run, 'blind': blind, 'compare': compare}[command](int(sys.argv[2]) if len(sys.argv) > 2 else 1)
