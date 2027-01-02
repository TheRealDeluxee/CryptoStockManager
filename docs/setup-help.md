# Setup help

[← Install CaSa](installation.md) · [Raspberry Pi](raspberry-pi.md)

- [The bot has started. What do I do next?](#your-first-10-minutes-with-casa)
- [Setup stopped or the bot is silent](#typical-problems-and-how-to-fix-them)
- [Updates and beta versions](#updates-stable-versions-and-beta-versions)
- [Optional keys](#optional-keys) · [Protect your token](#keep-your-token-and-keys-safe)
- [System requirements](#what-was-tested) · [Manual setup](#by-hand-with-git)

## Your first 10 minutes with CaSa

**Choose what to watch.** Open **Menu** next to the Telegram message field, choose `/notifications` and tap **Watchlist**. A new desktop setup already watches Bitcoin, Ethereum and Rheinmetall. Turn off any examples you don't want.

1. Tap **➕ New asset** and follow the prompts. For Apple, you can also send `/new_asset AAPL` directly.
2. Check the name and symbol. Tap **✔ Save: on** to receive alerts.
3. Open **Menu** → `/analyse` and choose the asset to see its chart now. The first analysis can take an extra minute.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake.** An alert means a rule was met. [Past tests](backtest.md) found no reliable advantage for the signals tested.

<br clear="left">

[Adjust alerts](commands.md#notifications) · [Record a purchase](commands.md#record) · [Try the demo again](commands.md#demo) · [Check CaSa](commands.md#status)

## Typical problems and how to fix them

[Desktop setup](#during-the-installation-on-windows-mac-or-linux) · [Raspberry Pi](#during-the-setup-on-the-raspberry-pi) · [After startup](#after-the-start)

Two helpers for every problem:

- **`/status`** in Telegram: checks your files, the services, the analyses and the packages right now and says for each issue
  what to do.
- **`logfile.txt`** in the folder `data`: one line per event, with every error. Keys do not appear in it; your
  holdings and amounts do, so look at it before you share it.

### During the installation on Windows, Mac or Linux

On a Mac or Linux "start the setup again" means `bash install_casa.sh`, on Windows a double-click on `install_casa.bat`.

**"Windows protected your PC"**<br>
The installer is unsigned. If you trust the source and confirmed the [project download](installation.md#2-install-casa), Windows may offer *More info* → *Run anyway*. If in doubt, cancel.

**`The loaded file is damaged or not the expected one (its checksum is wrong).`**<br>
Nothing was installed. Start the setup again. If it comes again, a program between you and the internet (a company network, a virus scanner) may change downloads

**`Python could not be loaded automatically.` (Windows)**<br>
Install Python 3.11 or newer from python.org/downloads, tick "Add python.exe to PATH" in its installer, then start `install_casa.bat` again

**`Telegram does not accept this token (or there is no internet).`**<br>
Copy the token from @BotFather again (the whole code) and check the internet connection. The wizard asks again

**`No private message to @… found.`**<br>
Send your bot a message in Telegram and press Enter to try again, or type your chat id

**`GitHub cannot be reached.`, `CaSa could not be downloaded from GitHub (internet?).` or `The Python packages could not be installed (internet?).`**<br>
Check the internet connection and start the setup again. The window adds: "Nothing is lost"

**`This CaSa version cannot be started on this computer.`**<br>
The lines above it name the reason. The version of before is back. Please [report it](https://github.com/GreenKnobit/CaSa/issues) with these lines

**`There is too little free space on the disk`**<br>
Make about 1 GB free and start the setup again

**`An installation was interrupted.` when you start CaSa**<br>
Start the setup again: it brings CaSa back

**`The old Python environment .venv could not be replaced. Is CaSa still running?`**<br>
Close the CaSa window and start the setup again

**`Setup cancelled.`**<br>
You answered `n` to `Install CaSa?` or pressed Ctrl+C. Start the setup again at any time

**`The setup could not be started.`**<br>
The setup program could not be prepared; the window names no reason. Start `install_casa.bat` again. A freshly downloaded file rules out a damaged one

### During the setup on the Raspberry Pi

**The Imager shows no settings for user, password, Wi-Fi and SSH**<br>
You use the Imager 2. Use version 1.8.5 ([Step 1](raspberry-pi.md#step-1-write-the-image))

**You cannot log in over the network**<br>
The card was written without the settings of step 6. Write it again with them, or connect a screen and a keyboard: the Pi then asks there for the keyboard, a user name and a password

**`Telegram does not accept this token (or there is no internet).`**<br>
Check the token and the network of the Pi. The wizard asks again

**`No message to @… found.`**<br>
Send your bot a message and leave the field empty to try again, or enter your chat id. If the wizard ends with "Still no private message …", send the message and start `casa-setup` again. "This is not the id of a private chat" means that you entered the id of a group: CaSa works only in your private chat with the bot

**`CaSa could not be downloaded from GitHub (internet?) …` or `The Python packages could not be installed (internet?).`**<br>
Start `casa-setup` again when the Pi is online. Details are in the file `casa-setup.log` in your home folder on the Pi

**`CaSa does not run.`**<br>
Look at the details the window names: `journalctl -u casa -n 50` and `logfile.txt`

**`Setup cancelled, nothing was changed.`**<br>
Start again at any time with `casa-setup`

**A warning in Windows that guest access is blocked**<br>
Normal at the first connection to the network drive: enter `casa-user` and the password of the drive

### After the start

**Waiting for the sample alert?** If an analysis is running, the demo arrives afterwards. Tap **Menu** → `/settings` → **Status** to check CaSa.

**No "CaSa started" within a minute (Windows, Mac, Linux)**<br>
Look at the CaSa window. If it says `CaSa has stopped.`, the lines above it and `logfile.txt` name the reason

**No "CaSa started" within a minute (Raspberry Pi)**<br>
`systemctl status casa` after `ssh casa-user@casa-pi`, and `logfile.txt`

**CaSa stops at once with `… config.ini not found.` (installation by hand)**<br>
`config.ini` is missing: create it in the folder `data` ([Configuration](configuration.md))

**Commands get lost, and the log says `another CaSa instance is running with the same bot (Conflict)`**<br>
Two CaSa use the same bot, e.g. on the PC and on the Raspberry Pi, and take each other's commands away. Stop one of them. To test on the PC while the Pi keeps running, send `/pause` to the Pi first and stop CaSa on the PC before the pause ends

**`⚠ More cryptos than recommended` or `⚠ More stocks than recommended` in the start message**<br>
More assets than the free data sources serve reliably: at most 8 cryptocurrencies (12 with a free CoinGecko key) and 30 stocks, otherwise analyses may fail

**`⚠ Not used: … in the CaSa folder` in the start message**<br>
An old copy of one of your files lies next to `main.py`. CaSa uses the files in the folder `data`: delete the old ones or move your changes there

**`/status` shows `Python …, needs 3.11 or newer`**<br>
CaSa needs Python 3.11 or newer. Windows: start `install_casa.bat` again (it loads Python 3.13 if needed and makes the Python environment again). Mac and Linux: start `install_casa.sh`. Raspberry Pi: install the current CaSa image

**`Update to … not started: CaSa now needs Python 3.11 or newer`**<br>
The same: the device has an older Python. CaSa keeps running with its version until then

**`/portfolio` → Profit and loss answers `No daily results yet.`**<br>
Wait for the next daily analysis; the message names its time

**`/analyse` takes longer for a new asset**<br>
Normal: CaSa first loads five years of prices for the investment risk (about a minute longer)

**`Update by button only works in the CaSa image`**<br>
On the CaSa image use `casa-update`. Otherwise rerun the desktop installer for your system.

**`/update` answers `GitHub not reachable – no update check possible.`**<br>
Check the internet connection and try again later

**Your token was visible somewhere**<br>
Create a new one: `/revoke` at @BotFather, then enter it again ([Keep your token and keys safe](#keep-your-token-and-keys-safe))

More questions: [FAQ](faq.md).

## Updates: stable versions and beta versions

Stop the desktop app before updating. On Windows, if you come from **0.1.46 or older**, use the [new installer](https://github.com/GreenKnobit/CaSa/raw/main/install_casa.bat) and select your existing CaSa folder. Keep only the new installer.

CaSa has two kinds of versions:

- **Stable versions** are the finished ones. This is what you get unless you choose otherwise.
- **Beta versions** come before a stable version, with new functions to try out. They may still change or have
  errors.

| Way | Which version it takes |
|---|---|
| `install_casa.bat` (Windows) | The newest stable version. When a newer beta is out, it asks: `1` = stable (Enter), `2` = the beta |
| `install_casa.sh` (Mac, Linux) | The same as on Windows |
| By hand, with Git | The newest stable version, with the commands [here](#by-hand-with-git). With a version it takes exactly that one |
| The wizard of the Raspberry Pi (`casa-setup`, first run) | The newest stable version |
| `casa-update` on the Raspberry Pi, without a version | The newest stable version. With a version it takes exactly that one, also an older one or a beta |
| The daily update check and `/update` in Telegram | Stable versions only. With `betaupdates = yes` in `config.ini` also beta versions |

To get beta versions, add the line `betaupdates = yes` to the section `[beta]` of `config.ini` and send `/restart`.
The update check then offers the newest version of all: a beta, and later the stable version that follows it. CaSa
never goes back to an older version by itself. While a beta version runs, the start message and `/status` show
`(beta)` behind the version. All details and the way back to a stable version: [Configuration](configuration.md).

The button **⬆ Update now** works with the CaSa image for the Raspberry Pi. On Windows, start `install_casa.bat`
again to get a new version, on a Mac or Linux `install_casa.sh`: it asks whether to update the program files and, when a beta is out, whether you
want the stable version or the beta. If the CaSa in the folder is newer than the version you chose, it keeps
the program files unless you answer `y` to going back.

<details>
<summary>Technical details: how the versions are chosen</summary>

- A stable version has a version tag (a name for one exact state of the program files on GitHub) of the form
  `v0.1.12`, a beta version one of the form `beta-0.1.38b1`.
- `casa-setup` and `casa-update` without a version look only at the tags that start with `v` and take the
  highest one. `install_casa.bat` does the same and offers a beta only when it is newer than that version.
- If a beta version runs and you start `casa-update` without a version, it changes nothing: the newest stable
  version can be older than your beta. It tells you to update with `/update` in Telegram or to name a version, e.g.
  `casa-update v0.1.12`.
- `casa-update` says `CaSa … is up to date.` when the version it would take is already running.
- An update loads a version tag from CaSa's own repository on GitHub, checks that it belongs to the main line of the project
  (the branch `main`) and installs the packages in the exact
  versions the project lists ([Security and your data](security.md)).
- `install_casa.bat` and `install_casa.sh` keep the program files as they are when the folder is a Git copy of CaSa ("This is a Git
  copy of CaSa: the program files are kept as they are.").

</details>

## Optional keys

Skip both during setup. To add them later, stop the desktop app and rerun its installer. On the CaSa image, use `casa-setup`.

- A free [CoinGecko demo key](https://www.coingecko.com/en/developers/dashboard) raises the recommended number of cryptocurrencies from 8 to 12.
- A [Claude API key](https://console.anthropic.com) enables **Guide (API)** in Telegram. Anthropic bills each request. [Guide (File)](features.md#two-ways-to-ask-an-ai) works without a key. Your AI app may charge fees.

## Keep your token and keys safe

The bot token and the API keys are like passwords. Whoever has the bot token can read what your bot receives and
send messages in its name.

- **They stay in one file.** The wizards write them into `config.ini` in the folder `data` of your CaSa folder, on
  your own computer. CaSa sends each key only to the service it belongs to. There is no CaSa server.
- **The wizards do not show them.** On Windows, Mac and Linux the key is replaced by `*` on the screen as soon as you press
  Enter. On the Raspberry Pi it is not shown while you type or paste. Keys and passwords are not written to a log.
- **Never share `config.ini`**, and do not post the token in a chat, a forum, an e-mail or a screenshot. When the
  wizard on Windows, Mac or Linux changes your keys, it keeps the previous file as `config.ini.bak` in the same folder: that copy
  holds keys too. The wizard of the Raspberry Pi keeps no copy.
- **By hand, use a private browser window.** If you look up your chat id yourself, the address
  `https://api.telegram.org/bot<TOKEN>/getUpdates` contains your token. Open it in a private browser window, so
  the token is not kept in the browser history.
- **If the token was shown anywhere**, create a new one: send `/revoke` to @BotFather and enter the new token
  (Windows: `install_casa.bat`, Mac and Linux: `install_casa.sh`, Raspberry Pi: `casa-setup`).
- **Use a private chat with your bot.** With the id of a group CaSa does not start: every member could control it.
- **On the Raspberry Pi** the network drive shows the whole CaSa folder, the keys included. Choose a password for
  it that you use nowhere else.

In CaSa's log and in its Telegram messages a key is replaced by `<key>` or `<token>`. What is sent to which
service, and what remains your part: [Security and your data](security.md).

## Desktop setup

### Windows: the setup wizard

Only one running copy of CaSa can use a bot at a time. Stop CaSa on any other device first.

The installer uses Python 3.11 or newer if available. Otherwise it downloads Python for CaSa into `%LOCALAPPDATA%\CaSa`. You do not need administrator rights. A new installation usually creates a `CaSa` folder next to the installer.

### Mac and Linux: the setup wizard

`install_casa.sh` is the same setup as on Windows. You do **not** have to install Python (the programming language CaSa is
written in): the setup loads one only for CaSa into a folder of its own. It needs no administrator rights, and a Python that
is already on your computer stays as it is.

**Made for** a Mac (not tested yet) with an Apple or Intel processor, and on 64-bit Linux with an Intel, AMD or ARM processor, also on
Raspberry Pi OS (64-bit). About 1 GB of free space is needed. [What was really tested](#what-was-tested)

The setup command is under **Mac or Linux** in [step 2](installation.md#2-install-casa). If `curl` is missing, install it with your system's package manager. On Debian or Ubuntu use `sudo apt install curl`.

Use the folder shown by setup. It normally creates `CaSa` beside `install_casa.sh`. With the installer in your home folder, the Linux start command is `bash ~/CaSa/start_casa.sh`.

**Keep the computer awake.** CaSa can only watch prices while it runs.

**Removing CaSa** · Back up the `data` folder first. Deleting the CaSa folder deletes your records too. The installer's Python is normally in `~/.local/share/casa`.

### What was tested

Last test: 28 December 2026. "Tested" means: on a clean system without Python, from the first command to the message "CaSa started" or to the
finished setup, with a replica of Telegram instead of a real bot.

**Tested**
- Windows 11, 64-bit Intel or AMD, with every Python hidden from the setup; up to the finished setup
- Linux on Intel or AMD: Debian 13, up to the message "CaSa started"; Ubuntu 22.04, up to the start of CaSa; Fedora 45, up to the finished setup
- Linux on ARM: Debian 13, on a simulated processor, up to the finished setup. Raspberry Pi OS is built on this system
- Raspberry Pi OS on a real Raspberry Pi, tried by the maintainer (December 2026). For day and night the [CaSa image](raspberry-pi.md) is the easier way: it starts CaSa by itself

**Not tested**
- **macOS:** no Mac was available. Checked were only the parts: the files of Python, the packages for macOS 11 to 15 on both kinds of
  processor, and the script with the old version of bash that a Mac has. Please [report](https://github.com/GreenKnobit/CaSa/issues) whether it works
- Windows on ARM

**Does not work:** 32-bit systems, and Linux without glibc 2.28 or newer (e.g. Alpine). The setup says so and changes nothing.

### When an installation or update fails

The setup writes the program files and packages together or not at all. If the internet breaks off, a package cannot be installed, the new version
cannot be loaded or you press Ctrl+C, the program files and packages of before come back. After a power cut or a closed
window, start the setup once more: it repairs this first. Until then CaSa does not start half installed.

Your own files in the folder `data` (settings, keys, assets, transactions) are not touched by any of this; only a change of your bot or keys
is written into `config.ini`, and the file of before is kept as `config.ini.bak`.

### By hand, with Git

Only for people who want to use their own Python or a Git copy of CaSa; the setup wizards above do all of this for you.

<details>
<summary>Show the steps (Linux and macOS)</summary>

1. **Install Python 3.11 or newer** (tested with Python 3.13; pandas 3, a package CaSa uses, needs 3.11) and
   **Git** (a program that downloads CaSa's program files from GitHub).

2. **Get CaSa:**

   ```bash
   git clone https://github.com/GreenKnobit/CaSa.git
   cd CaSa
   git checkout "$(git tag -l 'v*' --sort=-v:refname | head -n 1)"
   ```

   The third command chooses the newest **stable** version. Without it you would have the newest state of the project, which can
   be a beta version. Git then writes a note about a "detached HEAD": that is normal here. The next steps run in this folder.

3. **Install the dependencies** (the program packages CaSa needs). The first command creates the folder `.venv`,
   a Python environment only for CaSa, so nothing else on your computer changes:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

4. **Create a Telegram bot**
   - Send `/newbot` to [@BotFather](https://t.me/BotFather) and copy the token.
   - Send any message to your new bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a private
     browser window (so the token is not kept in the browser history) – the number at `"chat":{"id":...}` is your
     chat id. `<TOKEN>` stands for your own token.

5. **Create `config.ini` and `assets.ini`** in the folder `data` of the program folder, or next to `main.py`:
   CaSa moves them to `data` at the start. `config.ini` holds the token, the chat id and the settings,
   `assets.ini` your assets. What goes into them: [Configuration](configuration.md).

6. **Start CaSa:**

   ```bash
   .venv/bin/python main.py
   ```

   You should now get the start message from your bot: the CaSa logo and the line **CaSa started · version …**.

After the start, the bot sends the CaSa logo with a short message: the version, the number of monitored assets and
the computer CaSa runs on (network name and operating system in two lines, e.g. `casa-pi` and
`Debian GNU/Linux 13 (trixie)`). Send `/help` for a short overview.

**Update later:** stop CaSa (Ctrl+C in its window) and type in the CaSa folder:

```bash
git fetch --tags
git checkout "$(git tag -l 'v*' --sort=-v:refname | head -n 1)"
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

Your own files stay. This always takes the newest stable version, also when a newer beta version is running. For a
certain version or a beta, name it in the second command, e.g. `git checkout beta-0.1.38b1`.

</details>
