"""Backtest (written down on 09/12/2026, docs/dev/backtesting.md "Buying the dip vs. the trend turn, both with a
stop" and its shared rules): is it better to buy after a clear fall or only at CaSa's trend turn, when every trade
has a stop?
Entries (signal after the close of day t, bought at the open of t + 1):
  D1 dip            - the first close at least 15 % (crypto 30 %) below the highest close of the last 60 days;
  D2 dip + pattern  - the retest pattern of the shared rules (common.retest_entries), breakout within 60 days
                      after a clear fall;
  T1 trend turn     - CaSa's Cross-EMA Buy (EMA12 crosses above EMA26);
  T2 turn after fall- Cross-EMA Buy within 60 days after a clear fall.
Stop: D2 as the pattern gives it; D1, T1, T2 the lowest low of the 10 days up to t - 1 ATR14 of day t. Never moved.
Exits: E = stop, otherwise Cross-EMA Sell on the close (next open), at most 250 days; H = stop, otherwise 60 days.
Stop types: close_alert (CaSa's evening message, next open) and stop_market (order at the exchange).
Baseline: the matched random control (20 days of the same asset and half, same stop distance in ATR14 units of the
last completed day, same exit, stop type and costs) - one comparison value per trade.
Trials (rule 9): 16 = 4 entries x 2 exits x 2 stop types, frozen on 09/12/2026.
Order (shared rules point 12): the function tests run first, then the data check; only when both pass, the test.
Not part of the program. Run: python backtests/dip_vs_trend.py [assets|neutral|crypto]"""
import os
import subprocess
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESULTS, ROOT, atr, benchmark_curve, best_of_random, clusters, cross_signals,   # noqa: E402
                    curve_exact, data_report, deflated_sharpe, depot_hurdle, extra_lines, hold_curve,
                    later_return, later_trades, load_prices, matched_control, matched_table, order_line, pbo,
                    portfolio_orders, print_best_of_random, print_data_report, print_robustness, release,
                    retest_entries, setup, simulate_trade, trade_report, trade_pools, universe, verdict)

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

func, cl = setup()
FALL = {'stock': 15.0, 'crypto': 30.0}       # % below the highest close of the last FALL_WINDOW days
FALL_WINDOW, AFTER_FALL, STOP_DAYS, HISTORY = 60, 60, 10, 250
EXITS = {'E': 250, 'H': 60}                  # E: Cross-EMA Sell, at most 250 days; H: 60 days
STOP_TYPES = ('close_alert', 'stop_market')
ENTRIES = ('D1', 'D2', 'T1', 'T2')
N_TRIALS = 16                                # frozen on 09/12/2026
CONTROL_DAYS = 20
TESTS = ('tests/test_backtest_shared_rules.py', 'tests/test_backtest_execution.py')
_etf = {}


def function_tests_pass():
    """Shared rules point 12: the function tests with hand-made price paths must pass before any backtest."""
    paths = [os.path.join(ROOT, p) for p in TESTS]
    if not all(os.path.exists(p) for p in paths):
        print('Function tests missing (tests/ is local only) - no backtest without them.')
        return False
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *paths], cwd=ROOT,
                            capture_output=True, text=True)
    lines = result.stdout.strip().splitlines()
    print(f"function tests: {lines[-1] if lines else result.returncode}")
    return result.returncode == 0


def signals_of(df, threshold):
    """{entry: [(t, stop)]} of one asset, from the day HISTORY + 1 on for all entries (the pattern needs 250 days
    of history; the same period for every entry)."""
    close = df['Price'].to_numpy(float)
    low = df['PriceLow'].to_numpy(float)
    daily_range = atr(df)
    peak = pd.Series(close).rolling(FALL_WINDOW, min_periods=FALL_WINDOW).max().to_numpy()
    fall = close <= peak * (1 - threshold / 100)
    recent = pd.Series(fall.astype(float)).rolling(AFTER_FALL + 1, min_periods=1).max().to_numpy() > 0
    buy, _sell = cross_signals(df)
    out = {kind: [] for kind in ENTRIES}
    for t in range(HISTORY + 1, len(df) - 1):
        if not np.isfinite(daily_range[t]):
            continue
        stop = float(np.nanmin(low[t - STOP_DAYS + 1:t + 1]) - daily_range[t])
        if fall[t] and not fall[t - 1]:
            out['D1'].append((t, stop))
        if buy[t]:
            out['T1'].append((t, stop))
            if recent[t]:
                out['T2'].append((t, stop))
    for attempt in retest_entries(df, history=HISTORY):
        if attempt['status'] == 'entry' and recent[attempt['breakout_t']]:
            out['D2'].append((attempt['t'], attempt['stop']))
    return out


def trades_of(ticker, df, signals, middle, seed):
    """Trades with their matched control for every variant of one asset; a new entry only after the last trade of
    the same variant has ended. Returns (trades, counts of signals not bought)."""
    _buy, sell = cross_signals(df)
    daily_range = atr(df)
    dates = pd.to_datetime(df['Date'])
    trades, not_bought = [], {}
    for kind in ENTRIES:
        for exit_name, max_days in EXITS.items():
            for stop_type in STOP_TYPES:
                variant = f"{kind} · {exit_name} · {stop_type}"
                kwargs = dict(max_days=max_days, stop_type=stop_type, open_end=True,
                              exit_signal=sell if exit_name == 'E' else None)
                last_exit, skipped, busy = -1, 0, 0
                for t, stop in signals[kind]:
                    if t < last_exit:
                        busy += 1
                        continue
                    trade = simulate_trade(df, t, stop=stop, skip_invalid=True, **kwargs)
                    if trade is None:
                        continue
                    if 'skipped' in trade:      # entry at or below the stop: not bought, logged
                        skipped += 1
                        continue
                    first_half = dates[t] < middle
                    control = matched_control(df, t, stop, n=CONTROL_DAYS, seed=seed, daily_range=daily_range,
                                              start=None if first_half else middle,
                                              end=middle if first_half else None, **kwargs)
                    last_exit = trade['exit_t']
                    trades.append(dict(trade, asset=ticker, date=pd.Timestamp(dates[t]), kind=kind,
                                       exit_rule=exit_name, stop_type=stop_type, variant=variant,
                                       control=control,
                                       later_ret=later_return(df, t, stop=stop, skip_invalid=True, **kwargs)))
                not_bought[variant] = (skipped, busy)
    return trades, not_bought


def etf_curve(start, end):
    if 'series' not in _etf:
        _etf['series'] = benchmark_curve('2000-01-01', '2100-01-01')
    series = _etf['series']
    return series[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]


def depot_figures(records, data, risk):
    """Depot of one variant (shared rules point 6 with risk, rule 18b with risk=None) against the ETF and the
    equal-weight universe over the same days. The hurdle uses the middle run of the random orders (rule 18c, for
    runs since 24/12/2026; the results of 09/12/2026 used the order of the list and stay as they are)."""
    result = portfolio_orders(records, data, slots=10, risk=risk)
    if result is None:
        return None
    figures, curve, strategy = result['figures'], result['curve'], result['middle']
    etf = curve_exact(etf_curve(curve.index[0], curve.index[-1]))
    hold = curve_exact(hold_curve(data, curve.index[0], curve.index[-1]))
    passed, reason = depot_hurdle(strategy, etf)
    return {'depot': strategy, 'etf': etf, 'hold': hold, 'passed': passed, 'reason': reason, 'figures': figures,
            'order': order_line(result)}


def run(universe_name):
    print(f"\n######## dip vs. trend · {universe_name} · {time.strftime('%d/%m/%Y %H:%M')} ########")
    expected = universe(universe_name)
    data = load_prices(expected, universe_name)
    first = min(df['Date'].iloc[0] for _n, df in data.values())
    last = max(df['Date'].iloc[-1] for _n, df in data.values())
    report = data_report(expected, data, first, last)
    print_data_report(report, universe_name)
    if report['preliminary']:
        print("Data check not passed - no backtest on these data (shared rules point 12).")
        return None
    middle = first + (last - first) / 2
    print(f"period {first:%d/%m/%Y} - {last:%d/%m/%Y}, halves split at {middle:%d/%m/%Y}")
    kinds = {ticker: kind for _n, kind, ticker in expected}
    trades, not_bought, hold = [], {}, []
    start = time.time()
    for ticker, (_name, df) in data.items():
        threshold = FALL['crypto' if kinds.get(ticker) == 'crypto' else 'stock']
        signals = signals_of(df, threshold)
        found, skipped = trades_of(ticker, df, signals, middle, zlib.crc32(ticker.encode()) % 100000)
        trades += found
        for variant, (s, b) in skipped.items():
            old = not_bought.get(variant, (0, 0))
            not_bought[variant] = (old[0] + s, old[1] + b)
        hold.append(float(np.mean(df['Price'].pct_change().dropna())) * 100)
        print(f"{ticker}: " + ', '.join(f"{k} {len(v)}" for k, v in signals.items())
              + f" signals ({time.time() - start:.0f} s)", flush=True)
    frame = pd.DataFrame(trades)
    if frame.empty:
        print('no trades')
        return None
    frame['control_ret'] = frame['control'].map(lambda c: c['ret'] if c else np.nan)
    frame.drop(columns='control').to_csv(os.path.join(RESULTS, f'dip_vs_trend_trades_{universe_name}.csv'),
                                         sep=';', index=False)
    buy_and_hold = float(np.mean(hold))
    pd.set_option('display.width', 250)

    # rules 9 and 10: the weekly excess over the matched control per variant, DSR over the 16, PBO over the 16
    tables, weekly = {}, {}
    for variant, group in frame.groupby('variant', sort=False):
        table, cases = matched_table(group.to_dict('records'), middle)
        tables[variant] = table
        weekly[variant] = clusters(cases) if not cases.empty else pd.Series(dtype=float)
    monthly = pd.DataFrame({k: x.groupby(x.index.asfreq('M')).mean() for k, x in weekly.items() if len(x)}).fillna(0.0)
    pbo_value = pbo(monthly)
    print(f"\nPBO over {monthly.shape[1]} variants (monthly excess over the control): {pbo_value:.2f}")
    # rule 9 since 10/12/2026 (best next to the mean, random test): information only - this test was frozen on
    # 09/12/2026 with 16 trials; a new run still uses the stricter 30 weeks per half of verdict()
    print_best_of_random(best_of_random({v: trade_pools(g.to_dict('records'))
                                         for v, g in frame.groupby('variant', sort=False)}),
                         f'{universe_name} (information only)')
    print("Assumptions (shared rules point 10): costs 0.2 % per trade cover fees and the normal spread, not worse "
          "fills in hectic markets; stop_market filled at the stop (or at the open after a gap) is a model "
          "assumption; stop before target on the same day.")

    summary = []
    for variant, group in frame.groupby('variant', sort=False):
        records = group.to_dict('records')
        table = tables[variant]
        rule10 = verdict(table)
        dsr = deflated_sharpe(weekly[variant], N_TRIALS)   # spread under "no edge" (since 20/12/2026)
        decision = release(rule10, dsr, pbo_value, report)
        print(f"\n== {universe_name} · {variant} ==")
        print(f"not bought: {not_bought[variant][0]} (entry at or below the stop), "
              f"{not_bought[variant][1]} (a trade of this variant still open)")
        print(table.round(2).to_string(index=False))
        print(f"rule 10: {rule10} · DSR ({N_TRIALS} trials): {dsr:.2f} · PBO {pbo_value:.2f} · decision: {decision}")
        report13 = trade_report(records, buy_and_hold)
        print(report13.round(2).to_string(index=False))
        print_robustness(records, variant)
        risk_depot = depot_figures(records, data, risk=1.0)
        equal_depot = depot_figures(records, data, risk=None)
        for title, depot in (('depot 1 % risk per buy', risk_depot), ('depot 10 equal parts', equal_depot)):
            if depot:
                d, e, h = depot['depot'], depot['etf'], depot['hold']
                print(f"   {title}: {d['% per year']:.2f} % a year, largest fall {d['largest fall %']:.1f} %, "
                      f"longest {d['longest days below peak']} days below the peak · MSCI World ETF "
                      f"{e['% per year']:.2f} % / {e['largest fall %']:.1f} % · universe held "
                      f"{h['% per year']:.2f} % / {h['largest fall %']:.1f} % · hurdle: "
                      f"{'passed' if depot['passed'] else 'not passed'} ({depot['reason']}) · "
                      f"{depot['figures']['trades taken']} taken, "
                      f"{depot['figures']['trades skipped (no free part)']} skipped (10 positions full), "
                      f"invested {depot['figures']['avg share invested %']} %")
                print(f"      {depot['order']}")
        for line in extra_lines(records, later_trades(records)):
            print(f"   {line}")
        all_row = table.set_index('part').loc['all'] if 'all' in set(table['part']) else None
        years = max(1e-9, (last - first).days / 365.25)
        summary.append({
            'variant': variant, 'trades': len(group), 'per year': len(group) / years,
            'avg %': group['ret'].mean(), 'control %': group['control_ret'].mean(),
            'excess % (weeks)': all_row['excess %'] if all_row is not None else np.nan,
            'stop %': group['exit'].str.endswith('stop').mean() * 100,
            'rule 10': rule10.replace(' in both halves', ''), 'DSR': dsr,
            'depot %/y': risk_depot['depot']['% per year'] if risk_depot else np.nan,
            'depot fall %': risk_depot['depot']['largest fall %'] if risk_depot else np.nan,
            'ETF %/y': risk_depot['etf']['% per year'] if risk_depot else np.nan,
            'ETF fall %': risk_depot['etf']['largest fall %'] if risk_depot else np.nan,
            'hurdle': ('passed' if risk_depot['passed'] else 'no') if risk_depot else '-',
            'released': decision.startswith('RELEASED')})
    summary = pd.DataFrame(summary)
    print(f"\n==== summary · {universe_name} (data: {report['missing %']:.1f} % asset-months missing, "
          f"{len(report['split problems'])} split problems) ====")
    print(summary.round(2).to_string(index=False))
    print("\nDips against trend turns (mean over the 4 variants of each entry):")
    summary['entry'] = summary['variant'].str[:2]
    print(summary.groupby('entry')[['trades', 'avg %', 'control %', 'excess % (weeks)', 'stop %', 'depot %/y',
                                    'depot fall %']].mean().round(2).to_string())
    if universe_name == 'crypto':
        print("crypto: described only (docs/dev/backtesting.md) - no release from these data.")
    return summary


if __name__ == '__main__':
    if not function_tests_pass():
        sys.exit("Function tests failed - no backtest (shared rules point 12).")
    for name in (sys.argv[1:] or ['assets', 'neutral']):
        run(name)
