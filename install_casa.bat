@echo off
rem CaSa setup for Windows - double-click this file.
rem It installs Python 3.13 (if no Python 3.11 or newer is there), downloads the newest CaSa release from GitHub, installs the Python packages,
rem asks for your Telegram bot and API keys, writes config.ini and assets.ini. CaSa itself: start_casa.bat
rem Started again: change the settings or update CaSa; your own files stay.
rem The wizard itself is the Python part at the end of this file.
setlocal EnableExtensions
chcp 65001 >nul
title CaSa setup
cd /d "%~dp0"

call :find_python
if defined PY goto wizard
echo Python 3.11 or newer is not installed yet. Installing Python 3.13 (about 2 minutes) ...
where winget >nul 2>&1
if errorlevel 1 goto no_python
winget install -e --id Python.Python.3.13 --scope user --silent --accept-package-agreements --accept-source-agreements
call :find_python
if not defined PY goto no_python

:wizard
set "WIZARD=%TEMP%\casa_setup_wizard.py"
"%PY%" -c "import sys; s = open(sys.argv[1], encoding='utf-8').read(); open(sys.argv[2], 'w', encoding='utf-8').write(s.split('\n:: ==PYTHON==\n', 1)[1])" "%~f0" "%WIZARD%"
if errorlevel 1 goto failed
"%PY%" "%WIZARD%" "%~dp0." "%~f0"
set "RC=%errorlevel%"
del "%WIZARD%" >nul 2>&1
echo.
pause
exit /b %RC%

:no_python
echo.
echo Python could not be loaded automatically.
echo Please install Python 3.11 or newer from https://www.python.org/downloads/
echo - tick "Add python.exe to PATH" - and start install_casa.bat again.
echo.
pause
exit /b 1

:failed
echo.
echo The setup could not be started.
pause
exit /b 1

:find_python
rem Python 3.11 or newer (pandas 3 needs it): on the PATH, via the launcher py, or where winget installs it
set "PY="
for /f "delims=" %%I in ('python -c "import sys; print(sys.executable * (sys.version_info >= (3, 11)))" 2^>nul') do set "PY=%%I"
if not defined PY for /f "delims=" %%I in ('py -3 -c "import sys; print(sys.executable * (sys.version_info >= (3, 11)))" 2^>nul') do set "PY=%%I"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PY call :own_python
exit /b 0

rem New lines only down here: an update replaces this file while Windows still reads it, and Windows goes on at the same place, so the
rem lines up to "exit /b %RC%" keep their length (tests/test_installer.py). No Python on this PC: CaSa gets its own, into %LOCALAPPDATA%\CaSa, without administrator rights and without
rem an entry in the system. A fixed file of https://github.com/astral-sh/python-build-standalone, taken only when its SHA-256 is right.
rem A new one: change it here and in install_casa.sh. When this fails, the lines above try winget.
:own_python
set "PYNAME=python-3.13.18-20261215"
set "PYSHA=8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932"
set "PYURL=https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "PYBASE=%LOCALAPPDATA%\CaSa"
if exist "%PYBASE%\%PYNAME%\python.exe" goto own_ready
echo Loading Python 3.13 for CaSa (about 25 MB) ...
if exist "%PYBASE%\loading" rmdir /s /q "%PYBASE%\loading"
mkdir "%PYBASE%\loading" >nul 2>&1
"%SystemRoot%\System32\curl.exe" -fsSL --retry 3 -o "%PYBASE%\loading\python.tar.gz" "%PYURL%"
if errorlevel 1 goto own_failed
"%SystemRoot%\System32\certutil.exe" -hashfile "%PYBASE%\loading\python.tar.gz" SHA256 | "%SystemRoot%\System32\findstr.exe" /i /x "%PYSHA%" >nul
if errorlevel 1 goto own_failed
"%SystemRoot%\System32\tar.exe" -xzf "%PYBASE%\loading\python.tar.gz" -C "%PYBASE%\loading"
if errorlevel 1 goto own_failed
"%PYBASE%\loading\python\python.exe" -c "import ssl, venv"
if errorlevel 1 goto own_failed
move "%PYBASE%\loading\python" "%PYBASE%\%PYNAME%" >nul
rmdir /s /q "%PYBASE%\loading"
:own_ready
if exist "%PYBASE%\%PYNAME%\python.exe" set "PY=%PYBASE%\%PYNAME%\python.exe"
exit /b 0
:own_failed
echo This Python could not be loaded, or its checksum is wrong: it is not used.
rmdir /s /q "%PYBASE%\loading" >nul 2>&1
exit /b 0

:: ==PYTHON==
"""CaSa setup wizard, started by install_casa.bat on Windows (which installs Python before, if needed) and by install_casa.sh on
Mac and Linux (which loads this part from GitHub).

Like the wizard of the CaSa image: asks for the folder, the Telegram bot and the API keys, then downloads the newest
CaSa release from GitHub, installs the Python packages, writes config.ini, assets.ini and the start file.
CaSa is not started: only by hand with the start file.
Started again, it keeps your keys (if you want) and updates the program files; your own files always stay. When an installation fails, the
program files and packages of before come back.
Keys are never shown, logged or passed as command arguments.
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

REPO = 'GreenKnobit/CaSa'
WINDOWS, MAC = os.name == 'nt', sys.platform == 'darwin'
SETUP = 'install_casa.bat' if WINDOWS else 'install_casa.sh'
START = 'start_casa.bat' if WINDOWS else 'start_casa.command' if MAC else 'start_casa.sh'   # .command: a double-click opens it on a Mac
PASTE = 'a right-click or Ctrl+V' if WINDOWS else 'Cmd+V' if MAC else 'Ctrl+Shift+V'
# your own files: never overwritten by a download
PRIVATE = {'config.ini', 'assets.ini', 'events.ini', 'planalert.ini', 'valuealert.ini', 'transactions.csv',
           'alarm_journal.csv', 'guide_journal.csv', 'logfile.txt', 'strategy.txt', 'ai_prompt.txt'}
MODELS = (('claude-sonnet-5-5', 'recommended: good and affordable'),
          ('claude-opus-5-5', 'strongest, about 3-5 times the cost per answer'),
          ('claude-haiku-5-5', 'fastest and cheapest'))
LINE = '-' * 72

CONFIG_TEMPLATE = """[telegram]
# from @BotFather (/newbot); chat_id: your chat with the bot
token =
chat_id =

[alertsconfig]
seven_day_price_change = 10     # threshold for Positive-5 / Negative-5 (%), default 10
previous_alarm_change = 3       # minimum change before the same alarm is sent again
total_loss_limit = -5           # loss limit alarm: total P&L of an own position in % (e.g. -5 = alarm when it falls below -5 %)

[coingecko]
# optional: free demo key from coingecko.com/en/developers/dashboard (empty = free public access)
api_key =

[anthropic]
# optional: key for the Claude API (https://console.anthropic.com), empty = Claude API not used
api_key =
model = claude-sonnet-5-5
"""

ASSETS_EXAMPLE = """# CaSa assets. Format: symbol = Name; on|off; comparison index (stocks, optional)
# on = watch with alarms, also when you don't hold it; off = only for /analyse and the AI prompt
# Crypto: CoinGecko IDs (e.g. bitcoin), stocks: Yahoo Finance symbols at the home exchange (e.g. RHM.DE, NVDA)
# Target weights and your own strategy for the AI: strategy.txt (or /strategy in Telegram)

[crypto]
bitcoin        = Bitcoin; on
ethereum       = Ethereum; on

[stocks]
RHM.DE         = Rheinmetall; on; DAX

[etf]

[commodities]
"""

START_BAT = """@echo off
rem Starts CaSa (written by install_casa.bat). Closing this window stops CaSa.
cd /d "%~dp0"
title CaSa
if exist .casa_backup if not exist .casa_backup\\finished echo An installation was interrupted. Please start install_casa.bat again: it brings CaSa back. & pause & exit /b 1
".venv\\Scripts\\python.exe" main.py
echo.
echo CaSa has stopped.
pause
"""

START_SH = """#!/bin/bash
# Starts CaSa (written by install_casa.sh). Ctrl+C or closing this window stops CaSa.
cd "$(dirname "$0")" || exit 1
if [ -d .casa_backup ] && [ ! -e .casa_backup/finished ]; then
    echo "An installation was interrupted. Please start  bash install_casa.sh  again: it brings CaSa back."
    exit 1
fi
.venv/bin/python main.py
echo
echo "CaSa has stopped."
"""


class Cancel(Exception):
    pass


class SetupError(Exception):
    pass


# ── questions ────────────────────────────────────────────────────────────────
def header(title):
    print()
    print(LINE)
    print('  ' + title)
    print(LINE)


def ask(prompt, default=''):
    try:
        answer = input(f'{prompt}{f" [{default}]" if default else ""}: ').strip()
    except EOFError:
        raise Cancel
    return answer or default


def ask_secret(prompt):
    """Normal input (so that pasting works); after Enter the key on the screen is replaced by *."""
    try:
        answer = input(prompt + ': ').strip()
    except EOFError:
        raise Cancel
    if answer and sys.stdout.isatty():
        # one line up, clear it, write it again with * instead of the key
        print(f'\x1b[1A\x1b[2K{prompt}: {"*" * min(len(answer), 20)}', flush=True)
    return answer


def yes(prompt, default=True):
    while True:
        answer = ask(prompt + (' (Y/n)' if default else ' (y/N)')).lower()
        if not answer:
            return default
        if answer in ('y', 'yes', 'j', 'ja'):
            return True
        if answer in ('n', 'no', 'nein'):
            return False


def wait_enter(text):
    try:
        input(text)
    except EOFError:
        raise Cancel


# ── internet ─────────────────────────────────────────────────────────────────
def fetch(url, timeout=30):
    request = urllib.request.Request(url, headers={'User-Agent': 'CaSa-setup'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def telegram(token, method):
    """Telegram API answer as dict ({} without internet or with a wrong token). The token is never printed."""
    try:
        return json.loads(fetch(f'https://api.telegram.org/bot{token}/{method}', timeout=20))
    except Exception:
        return {}


def last_chat_id(token):
    updates = telegram(token, 'getUpdates').get('result', [])
    chats = [u['message']['chat']['id'] for u in updates if 'message' in u and u['message']['chat'].get('type') == 'private']   # never a group
    return str(chats[-1]) if chats else ''


STABLE_TAG = re.compile(r'v(\d+(?:\.\d+)*)')                 # v0.1.38
BETA_TAG = re.compile(r'beta-(\d+(?:\.\d+)*)b(\d+)')          # beta-0.1.39b1
VERSION_LINE = re.compile(r'^VERSION = "(\d+(?:\.\d+)*)(?:b(\d+))?"', re.M)


def version_key(numbers, beta=None):
    """A version as a value to compare, as in main.py: 0.1.38b2 < 0.1.38 < 0.1.39b1."""
    release = [int(part) for part in numbers.split('.')]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    return (tuple(release), 0, int(beta)) if beta is not None else (tuple(release), 1, 0)


def tag_key(tag):
    """The value to compare of a version tag, None for any other name (only these two forms are downloaded)."""
    match = STABLE_TAG.fullmatch(tag) or BETA_TAG.fullmatch(tag)
    return version_key(*match.groups()) if match else None


def newest_releases():
    """(newest stable version tag, newest test version tag that is newer than it or '')"""
    tags = [str(t.get('name', '')) for t in json.loads(fetch(f'https://api.github.com/repos/{REPO}/tags?per_page=100'))]
    stable = [tag for tag in tags if STABLE_TAG.fullmatch(tag)]
    if not stable:
        raise SetupError('No CaSa release found on GitHub.')
    newest = max(stable, key=tag_key)
    betas = [tag for tag in tags if BETA_TAG.fullmatch(tag) and tag_key(tag) > tag_key(newest)]
    return newest, (max(betas, key=tag_key) if betas else '')


def tag_name(tag):
    """'0.1.38' for v0.1.38, '0.1.39b1 (test version)' for beta-0.1.39b1."""
    return tag[len('beta-'):] + ' (test version)' if tag.startswith('beta-') else tag[1:]


def installed_version(folder):
    """(version text, value to compare) of the CaSa in the folder, (None, None) without one."""
    try:
        with open(os.path.join(folder, 'main.py'), encoding='utf-8') as file:
            match = VERSION_LINE.search(file.read())
    except OSError:
        match = None
    if not match:
        return None, None
    return match.group(1) + (f'b{match.group(2)}' if match.group(2) else ''), version_key(*match.groups())


def choose_release(folder, stable, beta):
    """The tag to download: the stable version, or the test version when there is one and you ask for it.
    '' = keep the program files: the CaSa in the folder is newer and you did not ask to go back (Enter = keep)."""
    print(f'Newest stable version: {stable[1:]}')
    tag = stable
    if beta:
        print(f'A test version is also available: {beta[len("beta-"):]}')
        print('  Test versions bring new functions earlier and can still have errors.')
        while True:
            answer = ask('Which one do you want? 1 = stable (recommended), 2 = test version', '1')
            if answer in ('1', '2'):
                break
            print('Please type 1 or 2.')
        tag = beta if answer == '2' else stable
    installed, key = installed_version(folder)
    if key is not None and key > tag_key(tag):
        print(f'CaSa {installed} in this folder is newer than {tag.lstrip("v")}.')
        if not yes(f'Go back to the older version {tag.lstrip("v")}? Your own files stay.', default=False):
            print('The program files are kept as they are.')
            return ''
    return tag


def download(tag, folder):
    """Program files of the release into the folder; your own files stay. The whole file is loaded before the first one is written, and
    what is replaced is kept for take_back(): a damaged part (zipfile compares the checksums) changes nothing in the end."""
    archive = zipfile.ZipFile(io.BytesIO(fetch(f'https://github.com/{REPO}/archive/refs/tags/{tag}.zip', timeout=180)))
    root, files = os.path.normpath(folder), {}
    for info in archive.infolist():
        parts = info.filename.split('/', 1)          # first part: CaSa-<version>/
        if len(parts) < 2 or not parts[1] or info.is_dir():
            continue
        target = os.path.normpath(os.path.join(root, parts[1]))
        if not target.startswith(root + os.sep) or parts[1] in PRIVATE and os.path.exists(target):
            continue
        files[os.path.relpath(target, root)] = info
    if not {'main.py', 'requirements.txt'} <= set(files):
        raise ValueError('incomplete download')
    keep_old(folder, files)
    for name, info in files.items():
        target = os.path.join(root, name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with archive.open(info) as source, open(target, 'wb') as file:
            shutil.copyfileobj(source, file)


# ── the way back ─────────────────────────────────────────────────────────────
BACKUP = '.casa_backup'     # in the CaSa folder, only during an installation: replaced program files, the packages of before
FINISHED = 'finished'       # in it: the installation was good, only the deleting is not done


def keep_old(folder, names):
    """Before program files are written: copies of those that are there and the names of the new ones. The list comes last: without it
    nothing was changed yet."""
    backup = os.path.join(folder, BACKUP)
    os.makedirs(backup, exist_ok=True)
    new = []
    for name in names:
        if os.path.exists(os.path.join(folder, name)):
            copy = os.path.join(backup, 'files', name)
            os.makedirs(os.path.dirname(copy), exist_ok=True)
            shutil.copy2(os.path.join(folder, name), copy)
        else:
            new.append(name)
    with open(os.path.join(backup, 'new.tmp'), 'w', encoding='utf-8') as file:
        json.dump(new, file)
    os.replace(os.path.join(backup, 'new.tmp'), os.path.join(backup, 'new.json'))


def drop_old(folder):
    """After a good installation: the copies are deleted. A file in use (virus scanner, OneDrive) may stay: the mark "finished" goes last and
    says that nothing is to be taken back."""
    backup = os.path.join(folder, BACKUP)
    with open(os.path.join(backup, FINISHED), 'w', encoding='utf-8'):
        pass
    for name in ('new.json', 'files', 'venv'):
        path = os.path.join(backup, name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass            # next time
    if os.listdir(backup) == [FINISHED]:
        shutil.rmtree(backup, ignore_errors=True)


def take_back(folder):
    """Everything as before the installation that failed or was interrupted. True when there was something to take back."""
    backup = os.path.join(folder, BACKUP)
    if not os.path.isdir(backup):
        return False
    if os.path.exists(os.path.join(backup, FINISHED)):
        drop_old(folder)
        return False
    changed = False
    listed, old = os.path.join(backup, 'new.json'), os.path.join(backup, 'venv')
    if os.path.exists(listed):
        with open(listed, encoding='utf-8') as file:
            new = json.load(file)
        for path, _, names in os.walk(os.path.join(backup, 'files')):
            for name in names:
                copy = os.path.join(path, name)
                shutil.copy2(copy, os.path.join(folder, os.path.relpath(copy, os.path.join(backup, 'files'))))
        for name in new:
            if os.path.exists(os.path.join(folder, name)):
                os.remove(os.path.join(folder, name))
        changed = True
    if os.path.isdir(old):
        shutil.rmtree(os.path.join(folder, '.venv'), ignore_errors=True)
        os.replace(old, os.path.join(folder, '.venv'))
        changed = True
    shutil.rmtree(backup)
    return changed


def check_program(folder, python):
    """Can the installed CaSa be loaded with its packages? Only a look: nothing is started."""
    result = subprocess.run([python, '-c', 'import main'], cwd=folder, capture_output=True, text=True, errors='replace')
    if result.returncode:
        print(result.stderr.strip()[-600:])
        raise SetupError('This CaSa version cannot be started on this computer.')


# ── your files ───────────────────────────────────────────────────────────────
def uses_data_folder(folder):
    """Does the CaSa in the folder keep your files in its folder data (since 0.1.19; its main.py names the
    move)? The newest release may still be an older CaSa."""
    try:
        with open(os.path.join(folder, 'main.py'), encoding='utf-8') as file:
            return 'move_to_data_folder' in file.read()
    except OSError:
        return False


def user_file(folder, name):
    """Path of one of your files: where it is, otherwise where this CaSa expects it. CaSa moves older files
    from the CaSa folder to data at its start."""
    new, old = os.path.join(folder, 'data', name), os.path.join(folder, name)
    return new if os.path.exists(new) or (not os.path.exists(old) and uses_data_folder(folder)) else old


# ── config.ini ───────────────────────────────────────────────────────────────
def config_value(path, section, key):
    current = None
    try:
        with open(path, encoding='utf-8-sig') as file:
            for line in file:
                line = line.strip()
                if line.startswith('['):
                    current = line.strip('[]').lower()
                elif current == section and '=' in line and not line.startswith(('#', ';')):
                    name, value = line.split('=', 1)
                    if name.strip().lower() == key:
                        return value.split('#')[0].strip()
    except OSError:
        pass
    return ''


def set_value(lines, section, key, value):
    """key = value in [section]; comments and other lines stay. Missing: added."""
    start = next((i for i, line in enumerate(lines) if line.strip().lower() == f'[{section}]'), None)
    if start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += ['', f'[{section}]', f'{key} = {value}']
        return
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('[')), len(lines))
    for i in range(start + 1, end):
        if '=' in lines[i] and not lines[i].lstrip().startswith(('#', ';')) \
                and lines[i].split('=', 1)[0].strip().lower() == key:
            lines[i] = f'{key} = {value}'
            return
    insert = end
    while insert > start + 1 and not lines[insert - 1].strip():
        insert -= 1
    lines.insert(insert, f'{key} = {value}')


def write_config(path, values):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        shutil.copy2(path, path + '.bak')          # backup of the old config.ini
        with open(path, encoding='utf-8-sig') as file:
            lines = file.read().splitlines()
    else:
        lines = CONFIG_TEMPLATE.splitlines()
    for (section, key), value in values.items():
        set_value(lines, section, key, value)
    # write a complete new file first, then replace: never a half-written config.ini
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=os.path.dirname(path), suffix='.tmp',
                                     delete=False) as file:
        file.write('\n'.join(lines) + '\n')
    os.replace(file.name, path)


# ── the steps ────────────────────────────────────────────────────────────────
def choose_folder(here):
    """(folder, what to do with the program files: 'download' / 'keep')"""
    header('Step 1/3: Folder for CaSa')
    if os.path.exists(os.path.join(here, 'main.py')):
        folder = here
        print(f'CaSa is in this folder: {folder}')
    else:
        print('CaSa goes into the folder below, your files (config.ini, assets.ini, transactions.csv ...) into its '
              'folder data.')
        # the file often lies in Downloads, so a folder of its own; on Windows not inside one that is made for CaSa or holds one already
        used = any(os.path.exists(os.path.join(here, *name)) for name in (('data', 'config.ini'), (BACKUP,)))
        place = here if used or WINDOWS and os.path.basename(here).lower() == 'casa' else os.path.join(here, 'CaSa')
        words = 'Folder (Enter = this folder)'
        folder = os.path.abspath(os.path.expanduser(os.path.expandvars(ask(words, place))))
    if not os.path.exists(os.path.join(folder, 'main.py')):
        return folder, 'download'
    if os.path.isdir(os.path.join(folder, '.git')):
        print('This is a Git copy of CaSa: the program files are kept as they are.')
        return folder, 'keep'
    if yes('Update the program files to the newest CaSa release? Your own files stay.'):
        return folder, 'download'
    return folder, 'keep'


def ask_telegram(config):
    """(token, chat_id, bot name) or None to keep the current ones."""
    header('Step 2/3: Your Telegram bot')
    if config_value(config, 'telegram', 'token') and config_value(config, 'telegram', 'chat_id'):
        if yes('Your Telegram bot is already set. Keep it?'):
            return None
    print('New bot: in Telegram send /newbot to @BotFather and copy the token.')
    print(f'Paste it here with {PASTE}, then press Enter.')
    while True:
        token = re.sub(r'\s', '', ask_secret('Bot token'))
        if re.fullmatch(r'\d+:[\w-]+', token):
            bot = telegram(token, 'getMe').get('result', {}).get('username')
            if bot:
                break
        print('Telegram does not accept this token (or there is no internet). Please check it and enter it again.')
    print(f'\nToken OK: your bot is @{bot}')
    wait_enter(f'Now open Telegram, send @{bot} any message (e.g. hello), then press Enter here ... ')
    chat_id = last_chat_id(token)
    while not chat_id:
        answer = ask(f'No private message to @{bot} found. Send the bot a message and press Enter to try again, '
                     f'or type your chat id')
        chat_id = answer if re.fullmatch(r'[1-9]\d*', answer) else last_chat_id(token)
    print(f'Chat id found: {chat_id}')
    return token, chat_id, bot


def ask_keys(config, keep_telegram):
    """{'coingecko': ..., 'claude': ..., 'model': ...} or None to keep the current ones."""
    header('Step 3/3: API keys (optional)')
    if keep_telegram and (config_value(config, 'coingecko', 'api_key') or config_value(config, 'anthropic', 'api_key')):
        if yes('Your API keys are already set. Keep them?'):
            return None
    print('CoinGecko demo key (coingecko.com/en/developers/dashboard): CaSa can watch more cryptos with it.')
    coingecko = ask_secret('CoinGecko key, Enter = none')
    print('\nClaude API key (console.anthropic.com): for the button Guide (API);')
    print('an answer costs about 0.30 USD with Sonnet and about 1.40 USD with Opus.')
    claude = ask_secret('Claude key, Enter = none')
    model = MODELS[0][0]
    if claude:
        print('\nWhich Claude model should answer?')
        for number, (name, text) in enumerate(MODELS, 1):
            print(f'  {number}  {name:20} {text}')
        choice = ask('Model (1-3)', '1')
        model = MODELS[int(choice) - 1][0] if choice in ('1', '2', '3') else model
    return {'coingecko': coingecko, 'claude': claude, 'model': model}


def ask_privacy(config):
    """The two switches of [privacy] when the user wants to hide the amounts, otherwise {}. Not asked once config.ini has the
    section: chosen before, or CaSa has run already - /settings -> Privacy is the place then."""
    if config_value(config, 'privacy', 'telegram') or config_value(config, 'privacy', 'guide'):
        return {}
    print('\nCaSa can show percentages instead of quantities, costs and euro amounts, in Telegram and in requests')
    print('to an AI. The weekly trading result (amounts only) is not sent then. Change it: /settings -> Privacy.')
    return {('privacy', key): 'yes' for key in ('telegram', 'guide')} if yes('Hide your amounts?', default=False) else {}


def install_packages(folder):
    """The Python environment .venv with the packages of requirements.txt. It is made new when they changed, when its Python is too old
    or broken, and on Mac and Linux when CaSa has a newer Python; the one of before waits in BACKUP. Nothing of yours is in it."""
    place = os.path.join(folder, '.venv')
    python = os.path.join(place, *(('Scripts', 'python.exe') if WINDOWS else ('bin', 'python')))
    done = os.path.join(place, 'casa_packages.txt')     # the list that was installed completely
    with open(os.path.join(folder, 'requirements.txt'), encoding='utf-8') as file:
        wanted = file.read() + ('' if WINDOWS else f'\n# {sys.version}')
    if os.path.exists(done) and os.path.exists(python):
        with open(done, encoding='utf-8') as file:
            same = file.read() == wanted
        if same and not subprocess.call([python, '-c', 'import sys; sys.exit(sys.version_info < (3, 11))'], cwd=folder):
            print('  Nothing new: the packages are complete.')
            return python
    if shutil.disk_usage(folder).free < 10 ** 9:
        raise SetupError('There is too little free space on the disk: the packages need about 1 GB.')
    if os.path.exists(place):
        os.makedirs(os.path.join(folder, BACKUP), exist_ok=True)
        try:
            os.replace(place, os.path.join(folder, BACKUP, 'venv'))
        except OSError:
            raise SetupError('The old Python environment .venv could not be replaced. Is CaSa still running? '
                             f'Close its window and start {SETUP} again.')
    if subprocess.call([sys.executable, '-m', 'venv', '.venv'], cwd=folder):
        raise SetupError('The Python environment .venv could not be created.')
    pip = [python, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--only-binary=:all:', '-r', 'requirements.txt']   # never compiled here
    if subprocess.call(pip, cwd=folder):
        print('  Trying it once more ...')          # a short break of the connection; loaded packages are kept by pip
        if subprocess.call(pip, cwd=folder):
            raise SetupError('The Python packages could not be installed (internet?).')
    with open(done, 'w', encoding='utf-8') as file:
        file.write(wanted)
    return python


def install_program(folder, tag):
    """Program files and packages, both or nothing: when a step fails or is cancelled, everything is as before."""
    if os.path.exists(os.path.join(folder, BACKUP, FINISHED)):
        drop_old(folder)
        if os.path.exists(os.path.join(folder, BACKUP)):
            raise SetupError(f'Old files in the folder {BACKUP} could not be deleted: another program uses them. '
                             f'Restart the computer and start {SETUP} again.')
    try:
        if tag:
            print(f'[1/4] Downloading CaSa {tag} from GitHub ...')
            try:
                download(tag, folder)
            except Exception:
                raise SetupError('CaSa could not be downloaded from GitHub (internet?).')
        else:
            print('[1/4] Program files: kept')
        print('[2/4] Installing the Python packages (2-5 minutes) ...')
        check_program(folder, install_packages(folder))
    except BaseException:                           # also Ctrl+C
        if take_back(folder):
            print('\nThe program files and packages are as they were before.')
        raise
    if os.path.isdir(os.path.join(folder, BACKUP)):
        drop_old(folder)


def write_start_file(folder):
    """The start file: starts CaSa by hand (never automatically)."""
    path = os.path.join(folder, START)
    with open(path, 'w', encoding='utf-8', newline='\r\n' if WINDOWS else '\n') as file:
        file.write(START_BAT if WINDOWS else START_SH)
    if not WINDOWS:
        os.chmod(path, 0o755)


def main():
    if WINDOWS:
        os.system('')     # switches on the screen control codes of the Windows console (for the *)
    here = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
    this_file = sys.argv[2] if len(sys.argv) > 2 else ''
    print(LINE)
    print('  Welcome to the CaSa setup')
    print(LINE)
    print('This wizard sets up CaSa on this computer. It asks for:')
    print('  1. The folder for CaSa')
    print('  2. Your Telegram bot (token from @BotFather)')
    print('  3. Optional: CoinGecko and Claude API key')
    print('Then it downloads the newest CaSa from GitHub, installs the Python packages (2-5 minutes)')
    print(f'and writes {START}. Your own files (config.ini, assets.ini, transactions.csv ...) always stay.')
    wait_enter('\nPress Enter to start, or close this window to cancel ... ')

    folder, program = choose_folder(here)
    if take_back(folder):
        print('The last installation was interrupted: the program files and packages of before are back.')
    tag = ''
    if program == 'download':
        try:
            stable, beta = newest_releases()
        except SetupError:
            raise
        except Exception:
            raise SetupError('GitHub cannot be reached. Please check the internet connection.')
        tag = choose_release(folder, stable, beta)
    config = user_file(folder, 'config.ini')
    bot = ask_telegram(config)
    keys = ask_keys(config, bot is None)
    privacy = ask_privacy(config)

    header('Summary')
    print(f'Folder:              {folder}')
    print(f'CaSa:                {f"download version {tag_name(tag)}" if tag else "keep the program files"}')
    print(f'Telegram bot:        {f"@{bot[2]} (chat id {bot[1]})" if bot else "unchanged"}')
    if keys:
        print(f'CoinGecko key:       {"set" if keys["coingecko"] else "none"}')
        claude = 'set, model ' + keys['model'] if keys['claude'] else 'none'
        print(f'Claude key:          {claude}')
    else:
        print('API keys:            unchanged')
    if privacy:
        print('Your amounts:        hidden')
    if installed_version(folder)[0]:
        print('Please stop CaSa now if it runs from this folder (Ctrl+C in its window).')
    print()
    if not yes('Install CaSa?'):
        raise Cancel

    header('Installing')
    os.makedirs(folder, exist_ok=True)
    install_program(folder, tag)
    if this_file and os.path.exists(this_file) and not os.path.exists(os.path.join(folder, SETUP)):
        shutil.copy2(this_file, os.path.join(folder, SETUP))   # for later: settings and updates
    print('[3/4] Saving your settings ...')
    values = dict(privacy)
    if bot:
        values[('telegram', 'token')], values[('telegram', 'chat_id')] = bot[0], bot[1]
    if keys:
        values[('coingecko', 'api_key')] = keys['coingecko']
        values[('anthropic', 'api_key')] = keys['claude']
        values[('anthropic', 'model')] = keys['model']
    config = user_file(folder, 'config.ini')   # again: the downloaded CaSa may keep it in data
    if values or not os.path.exists(config):
        write_config(config, values)
    assets = user_file(folder, 'assets.ini')
    if not os.path.exists(assets):
        os.makedirs(os.path.dirname(assets), exist_ok=True)
        with open(assets, 'w', encoding='utf-8') as file:
            file.write(ASSETS_EXAMPLE)
    print(f'[4/4] Start file {START} ...')
    write_start_file(folder)

    header('Done - CaSa is set up!')
    print(f'Your files are in {os.path.dirname(assets)}')
    start = f'double-click {START} in the folder {folder}' if WINDOWS or MAC else f'bash "{os.path.join(folder, START)}"'
    print(f'  1. Start CaSa: {start}')
    print('     Your bot sends "CaSa started" within a minute. Closing that window stops CaSa. CaSa never starts by itself.')
    print('  2. In Telegram, send /demo to your bot for a sample alert, and /new_asset AAPL to add your first stock.')
    print('     Bitcoin, Ethereum and Rheinmetall are on your list as examples.')
    print(f'  Settings or a new CaSa version: {SETUP if WINDOWS else "bash " + SETUP} in the same folder')
    print('  Only one CaSa per Telegram bot: stop CaSa on other devices first (e.g. a Raspberry Pi).')
    print(LINE)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (Cancel, KeyboardInterrupt):
        print(f'\n\nSetup cancelled. Start {SETUP} again at any time.')
        sys.exit(1)
    except SetupError as error:
        print(f'\n\nError: {error}\nNothing is lost - start {SETUP} again when the problem is solved.')
        sys.exit(1)
