"""The look of every picture of CaSa (docs/design/style-guide.md): colours by their meaning, sizes, lines and the parts that
several pictures share. A drawing function names a role (c.up, SIZE.small, LINE.rule), never a colour or a number of its own; what is
missing is added here. Nothing in this file knows prices, alarms or files of the user."""
import os
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.transforms import Bbox
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path

FONT = 'Inter'   # part of CaSa (folder fonts), so that Windows and the Raspberry Pi draw the same letters
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')

# The colours of the logo. The gradient is for the logo and the line below it only; the blue is also the colour of lines and bars.
BRAND = SimpleNamespace(blue='#0081FD', purple='#C801FD', pink='#F00794', red='#FE2944')

# One role = one meaning in both modes. Text roles reach a contrast of 4.5:1 on canvas and surface, lines 3:1 (tests).
LIGHT = SimpleNamespace(
    name='light',
    canvas='#F9FAFB', surface='#F9FAFB',             # brilliant white: the page; the plot area of a watched asset (the same tone)
    ink='#343A42', muted='#5B6572', quiet='#6B7582', on_colour='#FFFFFF',   # figures and names; labels; the sources; text on a coloured tag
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
    ink='#F0F3F7', muted='#BCC5D0', quiet='#8D99AA', on_colour='#121C28',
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
SIZE = SimpleNamespace(title=11, figure=16, name=9, body=8.5, small=7.5, chart=7, note=6.5, fine=6, source=10)   # source: the smallest size CoinGecko allows for its name
LINE = SimpleNamespace(rule=0.8, grid=0.6, price=1.5, second=1.0, thin=0.7, spark=1.3, pattern=3)
DASH = SimpleNamespace(level=(0, (2, 2)), further=(0, (4, 3)))
ALPHA = SimpleNamespace(band=0.17, profile=0.55, zone=0.13, weak_zone=0.08, average=0.7, further=0.7,
                        level=0.6, strong=0.9, volume=0.7, open=0.3)   # open: a result that is not final yet
# an own position; the breakout of a chart pattern; in a price chart (the user, 28/12/2026): the crossover of the averages, their highest and
# lowest value (a T, its lines as thick as bar) and the price now. small_...: between candles
MARK = SimpleNamespace(dot=5, star=12, cross=7.5, extreme=12, bar=2.1, now=6.5, small_cross=5, small_extreme=9, small_bar=1.6)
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


# The head and the foot of every picture (the user's draft, 28/12/2026). Inches: the logo, and from its top the line below it.
# Rows of a table: the baseline of the heads below that line, the key below the last row, the sources below the key.
BANNER = SimpleNamespace(logo=0.24, line=0.325, heads=0.82, key=0.8, sources=0.8, end=0.25)


def banner(fig, left, right, top, title, subtitle=''):
    """The head of a picture between left and right, from top downwards, in inches of fig: the logo at the left, the title at the right beside
    it (subtitle small below the title) and a line that fades from the colours of the logo into that of the other lines. A long title is shortened."""
    c, (wide, high) = colours(), fig.get_size_inches()
    end = logo(fig, None, (top - BANNER.logo) / high, BANNER.logo, left=left / wide)
    middle = top - BANNER.logo / 2
    name = fig.text(right / wide, (middle + 0.075 * bool(subtitle)) / high, title, fontsize=SIZE.title, fontweight='bold', color=c.ink, ha='right', va='center', parse_math=False)
    shown, edge = title, fig.transFigure.transform((end, 0))[0] + 0.15 * fig.dpi
    while len(shown) > 4 and name.get_window_extent(fig.canvas.get_renderer()).x0 < edge:
        shown = shown[:-1].rstrip()
        name.set_text(shown + '…')
    if subtitle:
        fig.text(right / wide, (middle - 0.085) / high, subtitle, fontsize=SIZE.small, color=c.muted, ha='right', va='center')
    ax = fig.add_axes([left / wide, (top - BANNER.line) / high, (right - left) / wide, 2 / DPI / high], label='accent')   # two whole pixels: one alone turns grey on a phone
    ax.axis('off')
    fade = LinearSegmentedColormap.from_list('accent', [(0, BRAND.pink), (0.1, BRAND.pink), (0.2, BRAND.blue), (0.32, BRAND.blue), (0.55, c.rule), (1, c.rule)])
    ax.imshow(np.linspace(0, 1, 512).reshape(1, -1), cmap=fade, aspect='auto', alpha=0.75)


def table(rows, title, columns, subtitle='', width=WIDTH, sources=(), key=False):
    """An empty table with head (banner), column heads and foot -> (fig, ax, y of the upper edge of the first row). x runs from 0 to 1,
    y downwards in rows; every row has the same height in every table. columns: (x, alignment, text). sources: where the data come
    from (data_sources.for_picture), at the bottom right. key=True: room for the line of the key above them, at key_place."""
    c, B = colours(), BANNER
    heads = B.line / ROW + B.heads + 0.3 * any('\n' in text for _, _, text in columns)   # baseline of the column heads
    top = heads + 0.29
    height = top + rows + 0.05 + B.key * bool(key) + (B.sources if key else B.key) * bool(sources) + B.end
    fig = plt.figure(figsize=(width, height * ROW + 2 * MARGIN), facecolor=c.canvas)
    high = fig.get_figheight()
    ax = fig.add_axes([MARGIN / width, MARGIN / high, 1 - 2 * MARGIN / width, 1 - 2 * MARGIN / high])
    ax.set(xlim=(0, 1), ylim=(height, 0))
    ax.axis('off')
    banner(fig, MARGIN, width - MARGIN, high - MARGIN, title, subtitle)
    for x, align, text in columns:
        for line, words in enumerate(reversed(text.split('\n'))):   # baseline: heads with and without a "p" stand on one line
            ax.text(x, heads - line * 0.36, words, fontsize=SIZE.small, fontweight='bold', color=c.muted, ha=align, va='baseline')
    rule(ax, top)
    rule(ax, top + rows + 0.05)
    source_line(fig, 1, key_place(top, rows) + B.sources * bool(key), sources, ax.transData)
    return fig, ax, top


def key_place(top, rows):
    """y of the key of a table, the first line of its foot."""
    return top + rows + 0.05 + BANNER.key


def key_line(ax, y, dots=(), counted=False, note=''):
    """The keys of a screening table in one line: at the left "Your total P&L" with its dots (colour, words), at the right the key of the
    counts (counted), a quiet upright line between the two. One alone begins at the left edge. note: a sign and its meaning, at the end of the left part."""
    c, renderer = colours(), ax.figure.canvas.get_renderer()

    def put(parts, x):   # parts: (text, colour, bold, colour of the dot before it, gap behind it) -> the right end
        end = x
        for text, colour, bold, dot, gap in parts:
            if dot:
                ax.plot(x + 0.004, y, 'o', markersize=MARK.dot, markeredgewidth=0, color=dot)
                x += 0.018
            shown = ax.text(x, y, text, fontsize=SIZE.small, fontweight='bold' if bold else 'normal', color=colour, va='center')
            end = ax.transData.inverted().transform((shown.get_window_extent(renderer).x1, 0))[0]
            x = end + gap
        return end
    left = [('Your total P&L', c.muted, True, None, 0.022)] * bool(dots) + [(text, c.muted, False, colour, 0.018) for colour, text in dots]
    left += [(note, c.muted, False, None, 0)] * bool(note)
    end = put(left, 0)
    if not counted:
        return
    before = len(ax.texts)
    width = put([('Ratings', c.muted, True, None, 0.022), ('Positive', c.up, False, None, 0.012), ('·', c.muted, False, None, 0.012),
                 ('Neutral', c.muted, False, None, 0.012), ('·', c.muted, False, None, 0.012), ('Negative', c.down, False, None, 0)], 0)
    if left:
        for text in ax.texts[before:]:
            text.set_x(text.get_position()[0] + 1 - width)
        ax.plot([(end + 1 - width) / 2] * 2, [y - 0.22, y + 0.22], color=c.rule, linewidth=LINE.rule)


def source_line(fig, x, y, sources, place=None):
    """Where the data come from: one line in a quiet grey that ends at x (at the bottom right in every picture), y: its middle.
    sources: (words, large) from data_sources.for_picture, large: in the size CoinGecko asks for (SIZE.source), on the same baseline;
    place: the coordinates of x and y (None: shares of the picture)."""
    place, renderer = place or fig.transFigure, fig.canvas.get_renderer()
    edge, middle = place.transform((x, y))
    gap, baseline = 0.075 * fig.dpi, middle - 0.035 * fig.dpi   # gap: from a name to the middle of the dot
    for number, (words, large) in enumerate(reversed(sources)):
        if number:
            fig.text(*place.inverted().transform((edge - gap, baseline)), '·', transform=place, fontsize=SIZE.chart, color=colours().quiet, ha='center', va='baseline', gid='source')
            edge -= 2 * gap
        shown = fig.text(*place.inverted().transform((edge, baseline)), words, transform=place, fontsize=SIZE.source if large else SIZE.chart,
                         color=colours().quiet, ha='right', va='baseline', gid='source')
        edge = shown.get_window_extent(renderer).x0


def join_foot(fig, *keys):
    """One line instead of two when there is room (the user, 28/12/2026): the sources move up beside the words of the foot. keys: what stands there
    (texts or legends). The room below becomes free: save() cuts it off."""
    renderer = fig.canvas.get_renderer()
    sources, boxes = [text for text in fig.texts if text.get_gid() == 'source'], [key.get_window_extent(renderer) for key in keys]
    if not sources or not boxes or min(text.get_window_extent(renderer).x0 for text in sources) < max(box.x1 for box in boxes) + 0.25 * fig.dpi:
        return
    place, baseline = sources[0].get_transform(), (boxes[-1].y0 + boxes[-1].y1) / 2 - 0.035 * fig.dpi
    fig.free = (baseline - place.transform(sources[0].get_position())[1]) / fig.dpi   # inches
    for text in sources:
        text.set_y(place.inverted().transform((0, baseline))[1])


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


def extreme(ax, x, y, highest, small=False):
    """A T with its bar at the highest value of the average, a T upside down at the lowest: quieter than a dot. small: between candles."""
    c, end = colours(), -1 if highest else 1
    sign = Path([(-0.6, 0), (0.6, 0), (0, 0), (0, end)], [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
    ax.plot(x, y, marker=sign, linestyle='', markersize=MARK.small_extreme if small else MARK.extreme, markerfacecolor='none',
            markeredgecolor=c.down if highest else c.up, markeredgewidth=MARK.small_bar if small else MARK.bar, label='Max' if highest else 'Min')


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


def counts(ax, right, y, values, widths):
    """Three counts (positive, neutral, negative) in small print that end at right, with quiet dots between them. widths: the room of each in
    pixels (count_widths), so that the numbers of all rows stand below each other. Returns the left edge in pixels."""
    c, renderer = colours(), ax.figure.canvas.get_renderer()
    place, edge = ax.transData, ax.transData.transform((right, 0))[0]
    gap = widths[3]
    for position, colour in ((2, c.down), (1, c.muted), (0, c.up)):
        shown = ax.text(place.inverted().transform((edge, 0))[0], y, f'{values[position]:,}', fontsize=SIZE.small, color=colour, ha='right', va='center')
        left = shown.get_window_extent(renderer).x0
        edge -= widths[position]
        if position:
            ax.text(place.inverted().transform((edge - gap / 2, 0))[0], y, '·', fontsize=SIZE.small, color=c.muted, ha='center', va='center')
            edge -= gap
    return left


def count_widths(ax, rows):
    """The width in pixels of the widest positive, neutral and negative count of a table and of the gap with the dot, for counts()."""
    def wide(text):
        probe = ax.text(0, 0, text, fontsize=SIZE.small)
        width = probe.get_window_extent(ax.figure.canvas.get_renderer()).width
        probe.remove()
        return width
    return [max(wide(f'{row[position]:,}') for row in rows) for position in range(3)] + [wide('0') * 1.5]


def logo(fig, right, bottom, height=0.17, left=None):
    """The mark of CaSa with its name: right and bottom in shares of the picture, height in inches; with left it begins there instead.
    Returns its other edge (the left one; with left the right one), also as a share."""
    wide, high = fig.get_size_inches()
    width, gap = height * 576 / 436, height * 0.05 / 0.17
    begin = right if left is None else left + (width + gap) / wide
    name = fig.text(begin, bottom + height / high * 0.42, 'CaSa', fontsize=9 * height / 0.17, fontweight='bold', color=colours().focus,
                    ha='right' if left is None else 'left', va='center')
    box = name.get_window_extent(fig.canvas.get_renderer())
    first, last = (fig.transFigure.inverted().transform((x, 0))[0] for x in (box.x0, box.x1))
    start = first - (width + gap) / wide if left is None else left
    ax = fig.add_axes([start, bottom, width / wide, height / high], label='logo')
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
    return start if left is None else last


def chart_frame(fig, ax, name, words, sources=()):
    """Head and foot of a price chart, outside of the finished drawing, which keeps its size and arrangement: above it the banner with the
    name of the asset, below it words (the x label of ax) and at the right the sources. The picture is saved cut to its content."""
    label, renderer = ax.xaxis.label, fig.canvas.get_renderer()
    ax.set_xlabel(words, loc='left')
    drawn = fig.get_tightbbox(renderer)   # inches
    banner(fig, drawn.x0, drawn.x1, drawn.y1 + 0.15 + BANNER.line, name)
    wide, high = fig.get_size_inches()
    source_line(fig, drawn.x1 / wide, (label.get_window_extent(renderer).y0 / fig.dpi - 0.17) / high, sources)
    join_foot(fig, label)


def save(fig, path, tight=False):
    """Writes the picture on the page colour of the mode and closes it. tight: cut to the content (the alarm chart), else only the room that join_foot made free."""
    box = 'tight' if tight else Bbox.from_extents(0, fig.free, *fig.get_size_inches()) if getattr(fig, 'free', 0) else None
    fig.savefig(path, dpi=DPI, facecolor=colours().canvas, bbox_inches=box)
    plt.close(fig)
