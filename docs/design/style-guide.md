# Style guide for pictures

Every picture of CaSa follows this page: charts and tables in Telegram, and the pictures on GitHub. The definitions are in
[`style.py`](../../style.py); this page explains them. When the two differ, `style.py` counts and this page is corrected.

## Principles

1. **Less is more.** No frame, shadow, zebra stripe or filled badge where a word, a colour or a thin line is enough.
2. **The figure first.** Names and figures are dark and large, labels grey and small.
3. **A colour has one meaning**, the same in light and dark. It never decorates.
4. **Readable on a phone** without zooming, in both modes.
5. **The style never changes data.** Same values, same scales, same texts.

## Colours

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../dark/design/palette.png">
  <img src="../design/palette.png" width="560" alt="The colour roles of CaSa with their meaning, and the scales of Chart Activity and Investment Risk">
</picture>

- **Green and red** only for up and down, gain and loss, buy and sale, support and resistance. There is one green and one red.
- **Blue** is the colour of CaSa: small price lines, bars without a direction, Chart Activity. Chart Activity is blue because it has no direction.
- **Grey** for Investment Risk: a high class is a description, no warning.
- **Orange** for a share below its target and for situations that point down; those that point up are blue. They are no rating.
- **The gradient of the logo** only in the logo; the line below it takes its pink and its blue.
- Text reaches a contrast of at least 4.5 : 1, a line that carries content 3 : 1. The tests check it.
- Do not rely on colour alone: a sign (`+`, `−`), a word or an arrow says the same.

## Type

One font, **Inter**, which is part of CaSa. So Windows and the Raspberry Pi use the same letters.

| Size (`style.SIZE`) | Points | For |
|---|---|---|
| `figure` | 16 | the main figures of a picture |
| `title` | 11 | the title, once per picture |
| `name` | 9 | names, the most important column |
| `body` | 8.5 | other figures |
| `small` | 7.5 | column heads, second lines; nothing in a table is smaller |
| `chart`, `note` | 7, 6.5 | only in the alarm chart |

Bold is for the title, names, column heads and the one figure that matters most in a row. Figures stand on the right of their column,
words on the left. A minus is `−`, not a hyphen. A missing figure is `–`.

## Layout

- **Tables** are 5.9 inches wide (1,180 pixels); each row has the same height in every table. Thin grey lines separate the rows.
- **Head** (`style.banner`), the same in every picture: the logo at the top left (`style.logo`), the title at the right at half its height, below both a thin line that begins in the pink and blue of the logo and fades into the grey of the other lines. A small line below the title for the portfolio of the daily P&L and the time spans of a chart. A title that is too long is shortened with `…`.
- **Foot:** below the last row some room, then the key in one line, below it the sources at the right in one line, all in 10 points and in a pale grey. When both fit side by side, they share one line (`style.join_foot`).
- **Page:** brilliant white or night blue, never transparent, one tone for the whole picture. Without a page Telegram would show another colour behind it.

## Kinds of pictures

### Alarm and analysis chart

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../dark/design/alarm.png">
  <img src="../design/alarm.png" width="560" alt="Alarm chart of an own position with phases, zones, volume profile and volume">
</picture>

This chart has rules of its own. Arrangement, sizes, indicators and texts stay as they are; the style gives the colours, the head above the chart and the lines below it.

- The price line is anthracite, white in dark mode, **never blue**. Below your buy price it is red.
- The price now is a dot at the end of the line, in its colour; not between candles, where it would hide the last one.
- Crossovers of the averages are triangles, their highest value is a small T, their lowest a T upside down (`style.extreme`, sizes in `style.MARK`).
- Bollinger bands, volume profile and the phase "Sideways" are grey, blue-grey in dark mode.
- The plot area has the colour of the page, for a watched asset too. An asset you hold has the tag E with your average buy price.
- A chart pattern has the darker pink of the logo, so that it differs from the green and red marks. In dark mode it is purple: a light pink is
  hard to tell from the white price line.
- **Head and foot** (`style.chart_frame`) are the same in every chart: alarm, `/analyse`, hourly, yearly and demo. They stand outside of the finished
  chart, which keeps its size.
  - Above: the logo and the name of the asset as the title, below the name the time spans, small and grey, never shortened. The name makes a chart
    that is passed on or saved clear without its message.
  - Below: at the right the sources.
- No other decoration.

### Tables

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../dark/design/screening.png">
  <img src="../design/screening.png" width="560" alt="Daily Watchlist Screening with a small price line and the alarms of the last seven days for each asset">
</picture>

- Group names are small grey headings, not coloured bars.
- **Small price lines** (`style.spark`) show the closes of the last 30 days without an axis. Each has its own scale, so the heights of two lines cannot
  be compared. A line shows at least 4 % of height: a calm ETF looks calm.
- **Share and target** (`style.share_bar`, the picture of `/strategy`): the blue bar is the share now, the upright line the target, one scale for all rows. `style.share_key` is the legend in place of the column head.
  No green or red: a share above or below the target is no order to trade. The same holds for the column Status of the daily P&L: `BELOW` in `caution`,
  `ABOVE` in `ink`, `ON TARGET` in `muted`.
- **What a colour or a sign means** stands in one line below the table (`style.key_line`): the key of the dots at the left, that of the counts at the right, a quiet upright line between them. It stands there only when the table holds it.
  The message below a table has only the time of the data and the link to the explanation.
- **The name comes first** in a table of assets, then the columns that belong together side by side.
- A long name is shortened with `…` (`style.fit`) and never runs into a figure.

### Results with bars

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../dark/design/result.png">
  <img src="../design/result.png" width="560" alt="Trading result with three main figures and one bar per week">
</picture>

- The main figures stand above the chart, the bars start at zero.
- What is not final yet is lighter and has a dashed outline.
- Grid lines are thin, at the values only.

### Scales

`style.scale` draws a figure on a scale as separate fields: Chart Activity 0–15 in blue, Investment Risk 1–7 in grey.

### Explanations in the docs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../dark/figures/ema.png">
  <img src="../figures/ema.png" width="420" alt="Explanation of the averages: a blue price line, a dark and a grey average">
</picture>

- **The price line is blue** (`accent`), as in the Daily Watchlist Screening. Only the alarm chart keeps its own colours, also where the docs explain it.
- The line it is compared with is dark (`ink`), a further one grey. A band is grey.
- In a situation the part that matters is thicker: a darker blue upwards, orange downwards, dark without a direction.
- The sentence that the picture proves is its title. The names of the lines stand in one row below it.
- At the bottom left "Simulated daily data", at the bottom right the logo. Small pictures in a row have no logo.
- Cards and boxes have a thin line around them, no second tone.
- **Animations** only where an order of events is the point. They begin and end with the complete picture, one dot moves, and they stop where the
  text explains something. The PNG stays for readers who want less motion.

## On a phone

A phone shows a table on about 375 pixels. Look at every new picture at this width, in light and dark: the smallest text must be readable, and
no text may touch another one. At most seven columns; what does not fit goes into the message or is left out.

## Light or dark

The user chooses in Telegram: `/settings` → **Dark mode** or **Light mode** (`config.ini`, `[pictures] mode`). Telegram does not tell a bot whether the phone is in dark
mode. `classes.use_picture_mode` sets it in both processes; a drawing function asks `style.colours()` and nothing else.

| Role | For | Light | Dark |
|---|---|---|---|
| `canvas`, `surface` | the page and the price area | `#F9FAFB` brilliant white | `#0B1424` night blue |
| `rule` | thin separating lines | `#DCE1E7` | `#2C3A52` |
| `track` | the empty part of a scale | `#E4E8EE` | `#2A3850` |
| `sideways` | the phase "Sideways" | `#E9EBEE` | `#2F3B4F` |

**The dark page is night blue** because it goes with the blue of the logo:

- One tone for the whole picture. No second dark tone behind a chart, a row or a table; what has to be separated gets a thin line.
- No black and no neutral grey: lines, scales, the Bollinger band, the volume profile and the sideways phase are blue-grey.

**The light page is brilliant white:** almost white with a touch of blue, the counterpart of the night blue.

- One tone for the whole picture here too: no pure white and no second grey behind a chart, a row or a table.
- The thin lines, the scales and the sideways phase have the same touch of blue. No warm or yellowish white: it does not go with the logo.

## Where the data come from

- `style.source_line` draws the sources at the bottom right in one line, separated by ` · `, CoinGecko first, all in one size, in the role `quiet`: pale, at least 3:1 on the page.
- Its words and which sources to name come only from `data_sources.py`, never from the drawing function. A picture without market data and a sample picture with invented figures have no such line.
- "Powered by CoinGecko" has size 10 (`SIZE.source`), as CoinGecko's terms ask; the other sources in the same line are smaller (`SIZE.chart`).

## Make a new picture

```python
import style

c = style.colours()                       # when drawing, not at import: the mode can change
fig, ax, top = style.table(len(rows), 'My table', [(0, 'left', 'Name'), (1, 'right', '1D')])
for i, (name, change) in enumerate(rows):
    y = top + i + 0.5
    if i:
        style.rule(ax, y - 0.5)
    ax.text(0, y, name, fontsize=style.SIZE.name, fontweight='bold', color=c.ink, va='center')
    ax.text(1, y, f'{change:+.1f} %', fontsize=style.SIZE.body, color=style.signed(change), ha='right', va='center')
style.save(fig, 'picture.png')
```

1. Work out the data first and pass finished values to the drawing function. It loads and calculates nothing.
2. Take colours, sizes and lines from `style.py`. **No colour code and no size of your own in a drawing function.**
3. Something is missing? Add a role or a part to `style.py`, for both modes, and describe it here.
4. Draw it with invented data in light and dark and look at both at 375 pixels.
5. Run the tests: contrast, texts outside the picture, texts on top of each other.
