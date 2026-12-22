# Project Structure

[← Back to the README](../readme.md)

| File | Purpose |
|---|---|
| `data/` | Your own files: settings, assets, transactions, plans, journals, your verdicts on chart patterns, the hourly bars of the volume profile, the log and the charts. Never on GitHub, never touched by an update; CaSa works in this folder (formats in [Configuration](configuration.md)) |
| `main.py` | Main program: loads the files, schedules analyses, handles commands from the bot |
| `classes.py` | `CryptoStock` class (data, transactions, analysis per asset), reading and writing `assets.ini`, `strategy.txt`, `events.ini`, `planalert.ini`, `transactions.csv` and the two journals |
| `func.py` | Data retrieval, indicators, support/resistance, bottom/top formation, market phase, alarms, charts, summary image |
| `phases.py` | Beta: the rising, sideways and falling stretches of a daily chart for the band above it (`[beta] phases`; the method of `backtests/phase_strip.py`, round 4) |
| `data_quality.py` | Checks of the loaded prices before any calculation (order, doubled days, future rows, daily high and low, missing volume, the age of the last price) and the line "Data note" |
| `backtests/` | Scripts that test ideas before they become signals (not part of the program); method in `docs/dev/backtesting.md`, output only local in `backtests/results/` |
| `telegram_bot.py` | Telegram bot, runs as a separate process: sends messages, forwards commands to `main.py` |
| `install_casa.bat` | Setup wizard for Windows: installs Python and CaSa, asks for the keys, writes `start_casa.bat` |
| `fonts/` | The font of CaSa's pictures (Inter, with its licence, the SIL Open Font License). Without the folder the pictures use the built-in font of the drawing library |
| `image/` | Building the CaSa image for the Raspberry Pi (pi-gen) |
| `docs/` | Manual pages and images of this README; `docs/dev/` notes for developers (handover of the last session, status, decisions, architecture, backtesting) |
| `data/risk_cache.json` | The investment risk of your assets, computed at night; alarms read it (created automatically, private) |
| `requirements.txt` | The Python packages CaSa needs, in the exact versions it was tested with: every installation and update gets these versions |
| `quality_list.txt` | Comparison list of the quality figures: 330 large companies, 30 per sector, listed in the USA or European (chosen by `backtests/quality_list.py`; changed only by an update) |

**Next:** [Configuration](configuration.md)
