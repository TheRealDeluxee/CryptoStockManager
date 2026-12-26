"""The look of every picture of CaSa (docs/design/style-guide.md): colours by their meaning, sizes, lines and the parts that
several pictures share. A drawing function names a role (c.up, SIZE.small, LINE.rule), never a colour or a number of its own; what is
missing is added here. Nothing in this file knows prices, alarms or files of the user."""
import os
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

FONT = 'Inter'   # part of CaSa (folder fonts), so that Windows and the Raspberry Pi draw the same letters
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')

# The colours of the logo. The gradient is for the logo only; the blue is also the colour of lines and bars.
BRAND = SimpleNamespace(blue='#0081FD', purple='#C801FD', pink='#F00794', red='#FE2944')

# One role = one meaning in both modes. Text roles reach a contrast of 4.5:1 on canvas and surface, lines 3:1 (tests).
LIGHT = SimpleNamespace(
    name='light',
    canvas='#F9FAFB', surface='#F9FAFB',             # brilliant white: the page; the plot area of a watched asset (the same tone)
    ink='#343A42', muted='#5B6572', on_colour='#FFFFFF',   # figures and names; labels; text on a coloured tag
    rule='#DCE1E7', track='#E4E8EE',                 # thin separating lines; the empty part of a scale
    accent='#0081FD', focus='#0062BF',               # CaSa blue: lines and bars; text (Chart Activity)
    up='#087757', down='#BE3030', caution='#A3510B',  # gain, buy; loss, sale; below a target, situation downwards
    middle='#D79A00',                                # own position near its buy price
    risk='#586471',                                  # Investment Risk: neutral, no rating
    price='#202327', tag='#30343A',                  # alarm chart: the price line (never blue) and its tag "A"
    band='#A4A4A4', band_edge='#989898',             # Bollinger
    profile='#B8B8B8', value_area='#8E8E8E',         # volume profile and its 70 %
    rising='#E3F4EC', falling='#FBE9E7', sideways='#E9EBEE',   # phases
    pattern='#C4067A')                               # chart pattern: the pink of the logo, darker
DARK = SimpleNamespace(
    name='dark',
    canvas='#0B1424', surface='#0B1424',             # night blue everywhere: two dark tones in one chart looked uneven
    ink='#F0F3F7', muted='#BCC5D0', on_colour='#121C28',
    rule='#2C3A52', track='#2A3850',
    accent='#53ADFF', focus='#70BBFF',
    up='#67E3BF', down='#FF8A80', caution='#FFB46B',
    middle='#F2C14E',
    risk='#BCC6CE',
    price='#F1F1F1', tag='#E3E4E5',
    band='#8794A8', band_edge='#8E9BAF',
    profile='#5F6E86', value_area='#94A3BA',
    rising='#23483F', falling='#4E302E', sideways='#2F3B4F',
    pattern='#B66DFF')                               # purple: a light pink was hard to tell from the white price line
MODES = {'light': LIGHT, 'dark': DARK}

# Points at the width of the picture; a phone shows a picture of WIDTH inches on about 375 pixels.
SIZE = SimpleNamespace(title=14, figure=16, name=9, body=8.5, small=7.5, chart=7, note=6.5, fine=6, source=10)   # source: the smallest size CoinGecko allows for its name
LINE = SimpleNamespace(rule=0.8, grid=0.6, price=1.5, second=1.0, thin=0.7, spark=1.3, pattern=3)
DASH = SimpleNamespace(level=(0, (2, 2)), further=(0, (4, 3)))
ALPHA = SimpleNamespace(band=0.17, profile=0.55, zone=0.13, weak_zone=0.08, average=0.7, further=0.7,
                        level=0.6, strong=0.9, volume=0.7, open=0.3)   # open: a result that is not final yet
MARK = SimpleNamespace(dot=5, star=12)  # an own position; the breakout of a chart pattern
WIDTH, MARGIN, ROW = 5.9, 0.17, 0.335   # inches: a table, its edge, one row of two lines
DPI = 200                               # 1,180 pixels for a table: Telegram scales down above 1,280
SPARK_FLOOR = 0.04                      # a small price line shows at least 4 % of height, so a calm ETF looks calm

_mode = 'light'


def use(mode):
    """Light or dark for all pictures from now on."""
    global _mode
    if mode not in MODES:
        raise ValueError(f"Unknown picture mode '{mode}' (one of {', '.join(MODES)}).")
    _mode = mode


def colours():
    """The palette of the chosen mode; read it when drawing, not at import."""
    return MODES[_mode]


def load_font(folder=None):
    """Inter as the font of all pictures, signs it does not have from DejaVu Sans. False: without the files DejaVu Sans alone."""
    loaded = False
    for name in ('Inter-Regular.ttf', 'Inter-Bold.ttf'):
        try:
            font_manager.fontManager.addfont(os.path.join(folder or FONT_DIR, name))
            loaded = True
        except (OSError, RuntimeError, ValueError):
            pass
    plt.rcParams['font.family'] = [FONT, 'DejaVu Sans'] if loaded else ['DejaVu Sans']
    return loaded


def signed(value):
    """Colour of a gain, a loss or no change."""
    c = colours()
    return c.up if value > 0 else c.down if value < 0 else c.muted


def activity(value):
    """(colour, weight) of a Chart Activity figure: grey 0-3, blue from 4, bold from 7. Blue, because it has no direction."""
    c = colours()
    return (c.muted if value < 4 else c.focus), ('bold' if value >= 7 else 'normal')


def tag(colour, pad=0.25):
    """The box behind the text of a tag (A, R1, S1, the name of a pattern)."""
    return dict(boxstyle=f'round,pad={pad}', facecolor=colour, edgecolor='none')


def fit(text, right, least=4):
    """Shortens a text with … until it ends left of the pixel right."""
    renderer, words = text.figure.canvas.get_renderer(), text.get_text()
    while len(words) > least and text.get_window_extent(renderer).x1 > right:
        words = words[:-1]
        text.set_text(words.rstrip() + '…')
    return text


def table(rows, title, columns, subtitle='', width=WIDTH, sources=(), key=False):
    """An empty table with title, column heads and logo -> (fig, ax, y of the upper edge of the first row). x runs from 0 to 1,
    y downwards in rows; every row has the same height in every table. columns: (x, alignment, text). sources: where the data come
    from (data_sources.for_picture), at the bottom left beside the logo; key=True: below the key of the table, one line lower."""
    c = colours()
    height = rows + 2.45 + (0.5 if sources and key else 0)   # title, heads, foot
    fig = plt.figure(figsize=(width, height * ROW + 2 * MARGIN), facecolor=c.canvas)
    ax = fig.add_axes([MARGIN / width, MARGIN / fig.get_figheight(), 1 - 2 * MARGIN / width, 1 - 2 * MARGIN / fig.get_figheight()])
    ax.set(xlim=(0, 1), ylim=(height, 0))
    ax.axis('off')
    ax.text(0, 0.32, title, fontsize=SIZE.title, fontweight='bold', color=c.ink, va='center')
    ax.text(1, 0.36, subtitle, fontsize=SIZE.small, color=c.muted, ha='right', va='center')
    for x, align, text in columns:
        for line, words in enumerate(reversed(text.split('\n'))):   # baseline: heads with and without a "p" stand on one line
            ax.text(x, 1.26 - line * 0.36, words, fontsize=SIZE.small, fontweight='bold', color=c.muted, ha=align, va='baseline')
    rule(ax, 1.55)
    rule(ax, rows + 1.6)
    logo(fig, 1 - MARGIN / width, MARGIN / fig.get_figheight())
    if sources:
        source_line(fig, 0, height - 0.29, sources, ax.transData)
    return fig, ax, 1.55


def source_line(fig, x, y, sources, place=None):
    """Where the data come from, small and grey in one line from x to the right, y: its baseline. sources: (words, large) as from
    data_sources.for_picture; place: the coordinates of x and y (None: shares of the picture)."""
    place, renderer = place or fig.transFigure, fig.canvas.get_renderer()
    for number, (words, large) in enumerate(sources):
        for text, size in ((('  ·  ', SIZE.chart),) if number else ()) + ((words, SIZE.source if large else SIZE.chart),):
            shown = fig.text(x, y, text, transform=place, fontsize=size, color=colours().muted, ha='left', va='baseline')
            x = place.inverted().transform((shown.get_window_extent(renderer).x1, 0))[0]


def rule(ax, y):
    """A thin separating line over the whole width of a table."""
    ax.plot([0, 1], [y, y], color=colours().rule, linewidth=LINE.rule, solid_capstyle='butt', zorder=1)


def spark(ax, left, right, y, closes, height=0.62):
    """A small price line without an axis, today as a dot: form and direction, not comparable in height between assets that move
    more than SPARK_FLOOR. Nothing is drawn with fewer than two closes."""
    closes = np.asarray(closes, float)
    closes = closes[np.isfinite(closes)]
    if len(closes) < 2:
        return
    span = max(closes.max() - closes.min(), SPARK_FLOOR * closes.mean())
    middle = (closes.max() + closes.min()) / 2
    xs, ys = np.linspace(left, right, len(closes)), y - (closes - middle) / span * height
    c = colours()
    ax.plot(xs, ys, color=c.accent, linewidth=LINE.spark, solid_joinstyle='round', zorder=3)
    ax.plot(xs[-1], ys[-1], 'o', color=c.accent, markersize=3, markeredgewidth=0, zorder=3)


def scale(ax, left, right, y, value, steps, colour, height=0.3):
    """A figure on a scale as separate fields: Chart Activity 0-15 (accent), Investment Risk 1-7 (risk)."""
    c, field = colours(), (right - left) / steps
    for i in range(steps):
        ax.add_patch(Rectangle((left + i * field, y - height / 2), field * 0.86, height, linewidth=0,
                               facecolor=colour if i < value else c.track))


def share_bar(ax, left, right, y, share, target, most, height=0.3):
    """A share as a bar from 0 to most (the end of the scale, the same for all rows), the target as an upright line. Blue: neither
    more nor less than the target is good or bad. None: nothing is drawn for it."""
    c, wide = colours(), (right - left) / most
    ax.add_patch(Rectangle((left, y - height / 2), right - left, height, linewidth=0, facecolor=c.track))
    if share:
        ax.add_patch(Rectangle((left, y - height / 2), share * wide, height, linewidth=0, facecolor=c.accent))
    if target:
        ax.plot([left + target * wide] * 2, [y - height * 0.95, y + height * 0.95], color=c.ink, linewidth=LINE.price, solid_capstyle='butt', zorder=3)


def share_key(ax, x, y, height=0.3):
    """The legend of share_bar in place of a column head: the bar is the share now, the upright line the target. y: baseline of the heads."""
    c, middle = colours(), y - 0.12
    words = dict(fontsize=SIZE.small, fontweight='bold', color=c.muted, va='baseline')
    ax.add_patch(Rectangle((x, middle - height / 2), 0.025, height, linewidth=0, facecolor=c.accent))
    ax.text(x + 0.035, y, 'Now', **words)
    ax.plot([x + 0.108] * 2, [middle - height * 0.95, middle + height * 0.95], color=c.ink, linewidth=LINE.price, solid_capstyle='butt')
    ax.text(x + 0.12, y, 'Target', **words)


def table_key(ax, y, title, dots, more=''):
    """The key at the bottom left of a table, beside the logo: what its coloured dots mean, then `more`. dots: (colour, words)."""
    c, renderer, x = colours(), ax.figure.canvas.get_renderer(), 0.0

    def words(text, gap, weight='normal'):
        nonlocal x
        end = ax.text(x, y, text, fontsize=SIZE.small, fontweight=weight, color=c.muted, va='center').get_window_extent(renderer).x1
        x = ax.transData.inverted().transform((end, 0))[0] + gap
    if dots:
        words(title, 0.02, 'bold')
    for colour, text in dots:
        ax.plot(x, y, 'o', markersize=MARK.dot, markeredgewidth=0, color=colour)
        x += 0.013
        words(text, 0.02)
    if more:
        words(more, 0)


def logo(fig, right, bottom, height=0.17):
    """The mark of CaSa with its name, small at the bottom right: right and bottom in shares of the picture, height in inches.
    Returns its left edge, also as a share."""
    wide, high = fig.get_size_inches()
    name = fig.text(right, bottom + height / high * 0.42, 'CaSa', fontsize=9, fontweight='bold', color=colours().focus, ha='right', va='center')
    left = fig.transFigure.inverted().transform((name.get_window_extent(fig.canvas.get_renderer()).x0, 0))[0]
    width = height * 576 / 436
    ax = fig.add_axes([left - (width + 0.05) / wide, bottom, width / wide, height / high], label='logo')
    ax.axis('off')
    # the outline of logo.png, moved to the corner
    arrow = Polygon([(0, 284), (316, 0), (446, 113), (489, 75), (461, 42), (576, 34), (576, 149), (535, 124), (443, 206), (316, 94), (47, 333)],
                    facecolor='none', edgecolor='none')
    ax.add_patch(arrow)
    gradient = LinearSegmentedColormap.from_list('casa', [BRAND.red, BRAND.pink, BRAND.purple])
    ax.imshow(np.linspace(0, 1, 64).reshape(-1, 1), extent=(0, 576, 333, 0), cmap=gradient, aspect='auto').set_clip_path(arrow)
    for x, top in ((152, 295), (280, 194), (405, 256)):
        ax.add_patch(Rectangle((x, top), 73, 436 - top, facecolor=BRAND.blue, linewidth=0))
    ax.set(xlim=(0, 576), ylim=(436, 0))
    return left - (width + 0.05) / wide


def chart_foot(fig, ax, name, words, sources=()):
    """The line below the alarm chart: the name of the asset and words on the left, the logo on the right, both between the edges of
    the chart. A long name is shortened with …, never the words. words = the x label of ax. sources: in a line of their own below it."""
    label, box, renderer = ax.xaxis.label, ax.get_position(), fig.canvas.get_renderer()
    label.set_parse_math(False)   # a $ in a name is a letter
    ax.set_xlabel(words, loc='left')
    ax.xaxis.get_tightbbox(renderer)   # moves the label below the dates
    place = label.get_window_extent(renderer)
    wide, high = fig.canvas.get_width_height()
    left = logo(fig, box.x1, (place.y0 + place.y1) / 2 / high - 0.17 * 0.42 / fig.get_figheight())
    if sources:
        source_line(fig, box.x0, (place.y0 - 17 * fig.dpi / 72) / high, sources)
    if not name:
        return
    shown = name
    while True:
        ax.set_xlabel(f"{shown}{'' if shown == name else '…'} · {words}", loc='left')
        if len(shown) <= 4 or label.get_window_extent(renderer).width <= (left - box.x0) * wide - 12:
            return
        shown = shown[:-1].rstrip()


def save(fig, path, tight=False):
    """Writes the picture on the page colour of the mode and closes it. tight: cut to the content (the alarm chart)."""
    fig.savefig(path, dpi=DPI, facecolor=colours().canvas, **({'bbox_inches': 'tight'} if tight else {}))
    plt.close(fig)
