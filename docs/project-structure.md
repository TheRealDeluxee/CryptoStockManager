# Project Structure

[← Back to the README](../readme.md)

[Desktop setup](installation.md) · [Raspberry Pi](raspberry-pi.md) · [Setup help](setup-help.md) · [Architecture](dev/architecture.md)

**`data/`**<br>
Your own files: settings, assets, transactions, plans, journals, your verdicts on chart patterns, the hourly bars of the volume profile, the log and the charts. Never on GitHub, never touched by an update; CaSa works in this folder (formats in [Configuration](configuration.md))

**`main.py`**<br>
Main program: loads the files, schedules analyses, handles commands from the bot

**`classes.py`**<br>
`CryptoStock` class (data, transactions, analysis per asset), reading and writing `assets.ini`, `strategy.txt`, `events.ini`, `planalert.ini`, `transactions.csv` and the two journals

**`strategy_form.py`**<br>
The questions of your strategy, how their answers stand in `strategy.txt`, and what of it stays out of the Guide

**`portfolio_math.py`**<br>
The calculations for your targets: missing shares, split of new money, size of a purchase

**`func.py`**<br>
Data retrieval, indicators, support/resistance, bottom/top formation, market phase, alarms, charts, summary image

**`style.py`**<br>
The look of all pictures: colours, sizes and shared parts, light and dark ([style guide](design/style-guide.md))

**`phases.py`**<br>
Beta: the rising, sideways and falling stretches of a daily chart for the band above it (`[beta] phases`), and the phase in the line Situation

**`data_quality.py`**<br>
Checks of the loaded prices before any calculation (order, doubled days, future rows, daily high and low, missing volume, the age of the last price) and the line "Data note"

**`data_sources.py`**<br>
The names, wording and links of the data sources, and which of them a picture, a message or a file for an AI has to name

**`price_log.py`**<br>
Beta: writes down odd and later corrected daily prices for four weeks (`[beta] pricecheck`); changes nothing else

**`backtests/`**<br>
Scripts that test ideas before they become signals (not part of the program); method in `docs/dev/backtesting.md`, output only local in `backtests/results/`

**`telegram_bot.py`**<br>
Telegram bot, runs as a separate process: sends messages, forwards commands to `main.py`

**`install_casa.bat`**<br>
Setup wizard for Windows: loads Python if it is missing, installs CaSa, asks for the keys, writes `start_casa.bat`. Its Python part is the wizard for all systems

**`install_casa.sh`**<br>
Setup for Mac and Linux: loads a Python only for CaSa and starts the same wizard; it writes `start_casa.command` (Mac) or `start_casa.sh` (Linux)

**`fonts/`**<br>
The font of CaSa's pictures (Inter, with its licence, the SIL Open Font License). Without the folder the pictures use the built-in font of the drawing library

**`image/`**<br>
Building the CaSa image for the Raspberry Pi (pi-gen)

**`docs/`**<br>
Manual pages and images of this README; `docs/dev/` notes for developers (handover of the last session, status, decisions, architecture, backtesting)

**`data/risk_cache.json`**<br>
The investment risk of your assets, computed at night; alarms read it (created automatically, private)

**`requirements.txt`**<br>
The Python packages CaSa needs, in the exact versions it was tested with: every installation and update gets these versions

**`quality_list.txt`**<br>
Comparison list of the quality figures: 330 large companies, 30 per sector, listed in the USA or European (chosen by `backtests/quality_list.py`; changed only by an update)

**Next:** [Configuration](configuration.md)
