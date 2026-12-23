"""The score CaSa used until 0.1.42b2, only for the backtests that were made with it (docs/dev/backtesting.md): points of
-3 to +3 from the place among the last 100 values (func.score_signals), a low RSI14 as a plus, the volume with the sign of
its price figure; low volume takes the points of its figure away. Sum -15 to +15. Since 23/12/2026 the program counts
Chart Activity instead (func.activity_of, 0 to 15), and its alarms stand on that. Not part of the program."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import func   # noqa: E402


def with_volume(price, volume):
    """The points of a price figure with its volume (was func.tech_analyse2 and tech_analyse3)."""
    if volume < 0 or price == 0:
        return 0
    return price + volume if price > 0 else price - volume


def score_only(df):
    signals, _ = func.score_signals(df)
    return (signals['RSI14'] + with_volume(signals['ROC5'], signals['VROC5'])
            + with_volume(signals['SMA7'], signals['VMA7']))
