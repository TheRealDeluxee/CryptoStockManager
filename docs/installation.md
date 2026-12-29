# Installation

[← Back to the README](../readme.md)

**Your first sample alert in about 10 minutes.** You need a computer, internet and Telegram. No programming, no broker account, no AI
subscription.

## Get started

### 1. Create your Telegram bot

CaSa writes to you through a bot of your own, a contact in Telegram.

1. Open Telegram on your phone or computer. Using Telegram on your computer makes it easier to copy and paste the token during setup
2. Open [@BotFather](https://t.me/BotFather) and send `/newbot`
3. Choose a name, then a username that ends in `bot`
4. Copy the token. It is the password of your bot: keep it private

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/setup_telegram.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/setup_telegram.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/setup_telegram.gif">
    <img src="figures/setup_telegram.gif" width="480" alt="Five steps in Telegram: find BotFather, send /newbot, choose a name and a username, copy the token">
  </picture>
</p>

### 2. Install CaSa

**Windows:** download [`install_casa.bat`](https://github.com/GreenKnobit/CaSa/raw/main/install_casa.bat) and double-click it<br>
**Mac or Linux:** [copy one line into the terminal](#mac-and-linux-the-setup-wizard)<br>
**Raspberry Pi:** [the CaSa image](#option-b-casa-image-for-the-raspberry-pi-about-20-minutes)

<details>
<summary>"Windows protected your PC"?</summary>

The file has no digital signature. Continue only if it came from the link above, `github.com/GreenKnobit/CaSa`:
*More info* → *Run anyway*.

</details>

**When the setup asks:**

1. Paste the token
2. Open your new bot with the link from BotFather and tap **Start**. Back in the setup, press **Enter**
3. **Hide your amounts?** Enter keeps them visible, also in requests to an AI; `y` shows percentages instead. Later: `/settings` → Privacy
4. Everything else: press **Enter**

<details>
<summary>Watch the setup on Windows (shortened)</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/setup_windows.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/setup_windows.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/setup_windows.gif">
    <img src="figures/setup_windows.gif" width="480" alt="Nine steps on Windows: open the setup, folder, token, message to the bot, optional questions, waiting, start file, sample alert">
  </picture>
</p>

</details>

### 3. Start CaSa

In the folder `CaSa`, open:

**Windows:** `start_casa.bat`<br>
**Mac:** `start_casa.command`<br>
**Linux:** `bash ~/CaSa/start_casa.sh`

Within a minute your bot writes **CaSa started**.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_tip.png">
  <img src="figures/knobit_tip.gif" align="left" width="64" alt="">
</picture>

**Knobit's tip.** Keep the window open.<br>
CaSa only watches while it runs.

### 4. Try a sample alert

Send `/demo` to your bot and tap **10 s**. Then add your first stock: `/new_asset AAPL`, **✔ Save: on**.

**Next:** [Your first 10 minutes with CaSa](#your-first-10-minutes-with-casa) · **Stuck?** [Typical problems](#typical-problems-and-how-to-fix-them)

---

## Everything in detail

First choose where CaSa should run, then follow only the part for that computer.

- [Where should CaSa run?](#where-should-casa-run)
- [What you need in every case](#what-you-need-in-every-case)
- [Keep your token and keys safe](#keep-your-token-and-keys-safe)
- [Option A: Windows, Mac or Linux](#option-a-windows-mac-or-linux)
  - [Windows: the setup wizard](#windows-the-setup-wizard)
  - [Mac and Linux: the setup wizard](#mac-and-linux-the-setup-wizard)
  - [What was tested](#what-was-tested)
  - [When an installation or update fails](#when-an-installation-or-update-fails)
  - [By hand, with Git](#by-hand-with-git)
- [Option B: CaSa image for the Raspberry Pi (about 20 minutes)](#option-b-casa-image-for-the-raspberry-pi-about-20-minutes)
- [Your first 10 minutes with CaSa](#your-first-10-minutes-with-casa)
- [Updates: stable versions and beta versions](#updates-stable-versions-and-beta-versions)
- [Typical problems and how to fix them](#typical-problems-and-how-to-fix-them)

## Where should CaSa run?

CaSa is a program that has to run somewhere. It only watches your assets while that computer is on.

**Windows PC** ([Option A](#windows-the-setup-wizard))<br>
Good for: Trying CaSa out, or running it on a PC you already have<br>
You need: A Windows PC with internet. A setup program (the "wizard") installs everything and asks a few questions. **About 10 minutes** with the Telegram bot, also when Python is missing

**Mac, Linux PC, home server** ([Option A](#mac-and-linux-the-setup-wizard))<br>
Good for: Trying CaSa out, or a computer that runs all day<br>
You need: One line to copy into the terminal; the same setup as on Windows does the rest. **About 10 minutes** with the Telegram bot. Not yet tested on a real Mac ([what was tested](#what-was-tested))

**Raspberry Pi** ([Option B](#option-b-casa-image-for-the-raspberry-pi-about-20-minutes))<br>
Good for: A small computer of its own that runs CaSa day and night<br>
You need: A Raspberry Pi 4 or 5, a microSD card (32 GB or more), a power supply, network (LAN or Wi-Fi) and a PC with an SD card reader. **About 20 minutes**

Not sure? Start with Windows. You can move to a Raspberry Pi later and take your files with you
([Step 4 of the Pi part](#step-4-your-assets) says how).

On a PC, CaSa stops when you close its window or switch the PC off, and it never starts by itself. On the
Raspberry Pi it starts by itself, also after a power cut.

## What you need in every case

CaSa sends its messages through the messenger app **Telegram**, and you control CaSa in the same chat. For this you
need three things. The setup wizards ask for them and do most of the work.

**Telegram bot**<br>
An account in Telegram that belongs to a program instead of a person. CaSa writes to you as this bot. Each user creates an own bot; it is free<br>
Where you get it: In Telegram, send `/newbot` to [@BotFather](https://t.me/BotFather) (Telegram's official bot for creating bots) and answer its two questions (a name and a user name for the bot)

**Bot token**<br>
A long code that BotFather gives you for the new bot. It is the password of your bot: CaSa needs it to send messages as the bot<br>
Where you get it: BotFather shows it after `/newbot`. Copy it

**Chat id**<br>
The number of your chat with the bot. CaSa sends its messages to this chat and answers commands only from this chat<br>
Where you get it: Send your new bot any message. The wizards then find the number by themselves. By hand: see [By hand, with Git](#by-hand-with-git)

Two more keys are **optional**. An **API key** is a code that lets a program use an internet service in your name.
CaSa works without both:

**CoinGecko demo key** (free)<br>
CaSa can watch more cryptocurrencies: 12 instead of 8 are recommended<br>
Where you get it: coingecko.com/en/developers/dashboard

**Claude API key** (paid per request)<br>
The button **Guide (API)** answers inside Telegram. Anthropic bills each request. Without a key, **Guide (File)** still works and costs nothing ([two ways to ask an AI](features.md#two-ways-to-ask-an-ai))<br>
Where you get it: console.anthropic.com

You can leave both empty now and add them later: start the setup again (Windows: `install_casa.bat`, Mac and Linux:
`install_casa.sh`, Raspberry Pi: `casa-setup`).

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

## Option A: Windows, Mac or Linux

**Good for:** trying CaSa out, or running it on a computer you already have. CaSa only runs while that computer is on.

### Windows: the setup wizard

`install_casa.bat` is a small setup program. If no Python 3.11 or newer is there, it loads **Python** (the programming
language CaSa is written in; you do not have to use it yourself) only for CaSa, into the folder `%LOCALAPPDATA%\CaSa`: no
administrator rights, no change of your system. It downloads the newest stable CaSa version
from GitHub (the website where CaSa's program files are published), installs the program packages CaSa needs and
asks for your bot and keys.

1. **Create your Telegram bot.** In Telegram, send `/newbot` to [@BotFather](https://t.me/BotFather) and copy the
   token.

2. **Download [`install_casa.bat`](https://github.com/GreenKnobit/CaSa/raw/main/install_casa.bat)**
   (right-click the link → *Save link as*; or on the GitHub start page *Code* → *Download ZIP*, unpack it and use
   the file in it). **Double-click** it. If Windows warns "Windows protected your
   PC": [what to check first](#2-install-casa).

   You should now see a black window with the lines `Welcome to the CaSa setup`. If Python is missing, the window
   first says `Loading Python 3.13 for CaSa (about 25 MB) ...`.

3. **Answer the questions** in the window. Press Enter after each answer.

   **`Press Enter to start, or close this window to cancel ...`**<br>
   Press Enter

   **`Step 1/3: Folder for CaSa`**<br>
   Press Enter for the folder shown: a new folder `CaSa` beside `install_casa.bat`, so it can lie in your downloads. Or type another folder. A CaSa that is already there stays in its folder. The window then names the version it will load: `Newest stable version: …`. When a test version (beta) is out, it asks which one you want; Enter takes the stable one

   **`Step 2/3: Your Telegram bot`**<br>
   Paste the token with a right-click or Ctrl+V, then Enter. The token on the screen turns into `*`

   **`Token OK: your bot is @…`**<br>
   Open Telegram, send your bot any message (e.g. hello), then press Enter in the window. You should now see `Chat id found: …`

   **`Step 3/3: API keys (optional)`**<br>
   Paste the CoinGecko key and the Claude key, or press Enter for none. With a Claude key the wizard asks which Claude model should answer (1–3; 1 is the recommended one)

   **`Hide your amounts? (y/N)`**<br>
   Only at the first setup. With `y` CaSa shows percentages instead of quantities, costs and euro amounts, in Telegram and in requests to an AI; the weekly trading result is not sent. Later: `/settings` → Privacy

   **`Summary` and `Install CaSa? (Y/n)`**<br>
   Check the lines (folder, version, bot; keys are shown only as "set" or "none") and press Enter

   The wizard then works through four steps: `[1/4] Downloading CaSa …`, `[2/4] Installing the Python packages
   (2-5 minutes) ...`, `[3/4] Saving your settings ...`, `[4/4] Start file start_casa.bat ...`.

   You should now see `Done - CaSa is set up!` and below it `Your files are in …` with the folder `data` of your
   CaSa folder. Press a key to close the window.

4. **Start CaSa:** double-click `start_casa.bat` in your CaSa folder. A window with the title "CaSa" opens and
   stays open.

   You should now get a message from your bot in Telegram, within a minute: the CaSa logo and the line **CaSa
   started · version …** ([what the start message shows](#1-the-start-message)).

   Closing the window stops CaSa. CaSa never starts by itself (not after the setup, not with Windows, not as a
   service).

5. **Add your first asset in Telegram.** An asset is anything CaSa should watch: a stock, an ETF, a commodity or a
   cryptocurrency. Send its symbol to your bot, e.g. `/new_asset AAPL`. CaSa shows the price and a name; tap **✔ Save: on**.
   Bitcoin, Ethereum and Rheinmetall are on the list as examples. Switch them off or remove them: `/notifications` → **Watchlist**.

   You can also write the assets into the text file `assets.ini` in the folder `data`: [Configuration](configuration.md).

Later:

- After a change to the file `assets.ini`, send `/restart` to the bot. After `/new_asset` this is not needed.
- To change the keys or to get a new CaSa version, start `install_casa.bat` in your CaSa folder again. It asks
  whether to keep your bot and keys and whether to update the program files. Stop CaSa before. Your own files stay.
- Only one CaSa may use a Telegram bot at a time. Stop CaSa on other devices first (e.g. a Raspberry Pi).

### Mac and Linux: the setup wizard

`install_casa.sh` is the same setup as on Windows. You do **not** have to install Python (the programming language CaSa is
written in): the setup loads one only for CaSa into a folder of its own. It needs no administrator rights, and a Python that
is already on your computer stays as it is.

**Made for** a Mac (not tested yet) with an Apple or Intel processor, and on 64-bit Linux with an Intel, AMD or ARM processor, also on
Raspberry Pi OS (64-bit). About 1 GB of free space is needed. [What was really tested](#what-was-tested)

1. **Create your Telegram bot.** In Telegram, send `/newbot` to [@BotFather](https://t.me/BotFather) and copy the token.

2. **Open a terminal**, a window for typed commands. Mac: press Cmd+Space, type `Terminal`, press Enter. Linux: the
   program *Terminal* of your system.

3. **Copy this line, paste it into the terminal and press Enter:**

   ```bash
   curl -fsSLO https://raw.githubusercontent.com/GreenKnobit/CaSa/main/install_casa.sh && bash install_casa.sh
   ```

   You should now see `Loading Python … for CaSa` and then `Welcome to the CaSa setup`.

   If it says that `curl` was not found (on some Linux systems): `sudo apt install curl`, then the line again.

4. **Answer the questions.** They are the same as on Windows: [the questions one by one](#windows-the-setup-wizard) (step 3 there).
   One thing differs: you paste with Cmd+V (Mac) or Ctrl+Shift+V (Linux).

   You should now see `Done - CaSa is set up!`

5. **Start CaSa.** Mac: double-click `start_casa.command` in the folder `CaSa`. Linux: `bash ~/CaSa/start_casa.sh`

   You should now get the message **CaSa started · version …** from your bot, within a minute. Closing the window stops CaSa.
   It never starts by itself, and it only watches while the computer is awake: on a Mac, switch off the automatic sleep in
   the system settings if CaSa should run all day.

6. **Add your first asset in Telegram:** send `/new_asset AAPL` to your bot and tap **✔ Save: on**.

**Later:** `bash ~/CaSa/install_casa.sh` changes your keys or installs a new CaSa version. Stop CaSa before (Ctrl+C in its
window). Your own files stay.

**Remove CaSa:** delete the folder `CaSa` (it also holds your own files in `data`) and the folder `~/.local/share/casa` with its Python.

### What was tested

Last test: 28 December 2026. "Tested" means: on a clean system without Python, from the first command to the message "CaSa started" or to the
finished setup, with a replica of Telegram instead of a real bot.

**Tested**
- Windows 11, 64-bit Intel or AMD, with every Python hidden from the setup; up to the finished setup
- Linux on Intel or AMD: Debian 13, up to the message "CaSa started"; Ubuntu 22.04, up to the start of CaSa; Fedora 45, up to the finished setup
- Linux on ARM: Debian 13, on a simulated processor, up to the finished setup. Raspberry Pi OS is built on this system
- Raspberry Pi OS on a real Raspberry Pi, tried by the maintainer (December 2026). For day and night the [CaSa image](#option-b-casa-image-for-the-raspberry-pi-about-20-minutes) is the easier way: it starts CaSa by itself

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

For permanent use on a Raspberry Pi,
[Option B](#option-b-casa-image-for-the-raspberry-pi-about-20-minutes) is easier: no Python installation,
automatic start and updates in Telegram.

## Option B: CaSa image for the Raspberry Pi (about 20 minutes)

**Good for:** a small computer of its own that runs CaSa day and night – it starts by itself, also after a power
cut, and updates with one tap in Telegram.

A **Raspberry Pi** is a computer the size of a hand that needs little power. An **image** is a file with a
complete, prepared system that you copy ("write") to the Pi's memory card.

The easiest way to run CaSa: a ready **CaSa image** – Raspberry Pi OS Lite 64-bit (Debian 13 Trixie, without
desktop) with the Python packages of CaSa, Samba and tmux already installed. Write it with the Raspberry Pi Imager,
start the Pi, log in once: a wizard asks for the keyboard layout, whether you want the network drive (optional) and
your keys, then downloads the **newest stable CaSa release from GitHub**. From then on CaSa starts by itself, also
after a power cut.

CaSa itself is not in the image: it always comes from GitHub, so the same image works for every CaSa version.

You need: a Raspberry Pi 4 or 5, a microSD card (32 GB or more), a power supply, network (LAN or Wi-Fi) and a PC
with an SD card reader. And, as for every way, [your Telegram bot and its token](#what-you-need-in-every-case).

The four steps: [1 Write the image](#step-1-write-the-image) · [2 Log in once](#step-2-log-in-once--the-wizard-starts-by-itself)
· [3 Map the network drive](#step-3-map-the-network-drive-in-windows-if-set-up) · [4 Your assets](#step-4-your-assets)
· then [Daily use on the Pi](#daily-use-on-the-pi).

### Hardware

**Minimum**<br>
Raspberry Pi: Pi 4, 2 GB<br>
Storage: microSD 32 GB, A2<br>
Extras: official power supply

**Recommended**<br>
Raspberry Pi: Pi 5, 8 GB (room for an own AI model)<br>
Storage: NVMe SSD (M.2 HAT)<br>
Extras: official 27 W power supply, Active Cooler

64-bit only (Pi 3, 4, 5, Zero 2 W); the Zero 2 W (512 MB) is too small. An AI model trained on the PC runs on the
Pi 5 without an AI accelerator.

### Step 1: Write the image

1. **Download the CaSa image** [`casa-raspberry-pi.img.xz`](https://github.com/GreenKnobit/CaSa/releases/download/pi-image-3/casa-raspberry-pi.img.xz)
   (about 700 MB, also on the [release page of the image](https://github.com/GreenKnobit/CaSa/releases/tag/pi-image-3)
   under *Assets*). Do not unpack it – the Imager reads the `.xz` file directly.
2. Install and start the **Raspberry Pi Imager 1.8.5** on your PC, the program that writes an image to a memory
   card: on its [release page](https://github.com/raspberrypi/rpi-imager/releases/tag/v1.8.5) under *Assets*
   `imager-1.8.5.exe` (Windows), `Raspberry.Pi.Imager.1.8.5.dmg` (Mac) or `rpi-imager_1.8.5_amd64.deb` (Linux).

   > **Important: use version 1.8.5, not the Imager 2.** The Imager 2 offers the settings of step 6 (user, password, Wi-Fi, SSH) only for the operating systems of its own list: for an image you choose with *Use custom* the step *Customisation* stays grey and the card is written without them. Without these settings you cannot log in to the Pi over the network. If the Imager 1.8.5 offers a newer version at its start, choose **No**.
3. **Device**: your Raspberry Pi (4 or 5).
4. **Operating system**: scroll down to **Use custom** and choose `casa-raspberry-pi.img.xz`.
5. **Storage**: your SD card.
6. **Next** → **Edit settings**:
   - Tab *General* (picture below): user name **`casa-user`** and a password (note it down); Wi-Fi name and
     password (not needed with a LAN cable) and *Wireless LAN country* **DE**. Hostname `casa-pi` (the name of the
     Pi in your network), time zone Europe/Berlin and keyboard `de` as in the picture.
   - Tab *Services*: **Enable SSH** → *Use password authentication*. **SSH** is the way to type commands on the Pi
     from your PC, over the network; the Pi then needs no screen and no keyboard.

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="dark/imager_settings.png">
     <img src="imager_settings.png" alt="Tab General of the settings in Raspberry Pi Imager 1.8.5">
   </picture>
7. **Save** → **Yes** → **Yes**: the card is written (all data on it is deleted).
8. Put the card into the Pi, connect power (and LAN), wait 2–3 minutes.

Without the settings in step 6 the Pi asks on its own screen at the first start for the keyboard, a user name and a
password (screen and keyboard needed).

### Step 2: Log in once – the wizard starts by itself

On the PC in **PowerShell** (a program of Windows for typed commands: open the Start menu and type "PowerShell"),
or with screen and keyboard directly on the Pi:

```powershell
ssh casa-user@casa-pi
```

Type the password from step 6. It is not shown while you type.

You should now see the **CaSa setup wizard**: a window with the title "CaSa setup" and the text `Welcome to your
CaSa Raspberry Pi!`. It starts by itself. Keys: arrow keys and Tab, Enter to confirm.

1. **Welcome**<br>
   **Start**
2. **Keyboard (1/4)**<br>
   Your keyboard layout, e.g. **de** German (for a keyboard connected to the Pi)
3. **Network drive (2/4)**<br>
   Optional: **Set up** the drive `\\casa-pi\Python` (then a password of at least 6 characters, twice) or **No drive** – then you edit your files on the Pi (e.g. `nano ~/Python/data/assets.ini`). A **network drive** shows the CaSa folder of the Pi in the Windows Explorer, like a drive of your PC. Later again with `casa-setup`: keep, new password or remove
4. **Telegram (3/4)**<br>
   Paste the bot token (from [@BotFather](https://t.me/BotFather), right-click in PowerShell) – it is checked with Telegram. You should now see `Token OK: your bot is @…`. Then send your bot any message and press OK: the chat id is found automatically
5. **API keys (4/4)**<br>
   CoinGecko and Claude key (both optional, leave empty for none) and the Claude model. Then `Hide your amounts?`: **Hide** shows percentages instead of quantities, costs and euro amounts, in Telegram and in requests to an AI. You can change it later under `/settings` → Privacy
6. **Summary**<br>
   Check the lines (keys are shown only as "set" or "none"), then **Apply** – downloads the newest stable CaSa from GitHub (internet needed) and updates the Python packages (1–3 minutes). A bar shows the progress
7. **Done**<br>
   `CaSa v… is running and starts by itself from now on!`, with the address of the network drive and where your files are

You should now get the start message from your bot in Telegram, within a minute: the CaSa logo and the line
**CaSa started · version …**. Keys and passwords appear neither on the screen nor in a log.

### Step 3: Map the network drive in Windows (if set up)

1. Explorer → **This PC** → **Map network drive**
2. Folder: `\\casa-pi\Python` (or with the IP of the Pi, its number in your network: `\\192.168.x.x\Python`; the
   last window of the wizard shows it)
3. Tick **Connect using different credentials** → **Finish**
4. User `casa-user`, the password from the wizard (step 2/4), tick **Remember my credentials** (picture below). A
   warning that guest access is blocked is normal at the first connection: Windows tried your Windows user, which
   the Pi does not know – enter `casa-user` and the password there

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="windows_credentials.png">
     <img src="light/windows_credentials.png" alt="Windows asks for the user name and password of the network drive casa-pi">
   </picture>

You should now see your CaSa folder as a drive in the Explorer (`/home/casa-user/Python` on the Pi); your files are
in its folder `data`: `config.ini`, `assets.ini`, `transactions.csv`, `logfile.txt`, `plots` …

### Step 4: Your assets

Open `data\assets.ini` on the drive (an example with Bitcoin, Ethereum and Rheinmetall is there), enter your assets
(the format: [Configuration](configuration.md)), save and send `/restart` to the bot. Later `/new_asset` in
Telegram adds an asset without opening the file.

**Moving from an earlier installation:** stop CaSa on the old device first (only one CaSa per Telegram bot). Then copy
everything from its folder `data` into the folder `data` on the drive and send `/restart`. A very old CaSa has these files
next to `main.py`.

### Daily use on the Pi

On the Pi, CaSa runs as a **service** named `casa`: a program that the system starts by itself and keeps running. The commands below are typed after
`ssh casa-user@casa-pi`.

**Status**<br>
`systemctl status casa`

**Log**<br>
`logfile.txt` in the folder `~/Python/data` (also on the network drive)

**Stop / start / restart**<br>
`sudo systemctl stop casa` / `start casa` / `restart casa` – or `/restart` in Telegram

**Test CaSa on the PC with the same bot**<br>
Settings → **Pause** (or `/pause 60`) in Telegram: the Pi reads no commands and sends nothing for that long, its messages follow afterwards. Start CaSa on the PC, stop it before the pause ends

**Update to the newest CaSa release**<br>
`/update` in Telegram, or the button **⬆ Update now** of the daily message (see below), or `casa-update` on the Pi (a certain version, also back: `casa-update v0.1.12`; a beta version: `casa-update beta-0.1.38b1`; without a version it takes the newest stable one)

**Keyboard, drive password, keys**<br>
`casa-setup`

**Updates:** CaSa checks for a new release every day at 19:30, or at once with `/update`. If there is one, tap
**⬆ Update now**: CaSa updates itself, your files stay. The message says how long it usually takes: about
1 minute, or 1–3 minutes when the new version needs other Python packages. Please do not switch the device off meanwhile. The message itself then says
"⏳ Updating …", and the start message of the new version begins with "✅ Update complete" and a link "What's new in
0.1.x" – two messages in all. If something goes wrong, the old version keeps running: before the restart CaSa tries to load
the new version, and when that fails or a package cannot be installed, the program files and packages of the old
version come back. This works with the CaSa image; elsewhere the message shows how to update by hand.
An update always follows the rules of the version that is running: the first update to a version with this check is
installed without it.

CaSa starts at every boot and again 30 seconds after an error. `casa-update` gets the newest stable release from
GitHub, updates the Python packages and restarts CaSa; your files (`config.ini`, `assets.ini`, `transactions.csv`
…) stay.

## Your first 10 minutes with CaSa

CaSa runs and your bot has written to you. These five steps show the most important things. You type each command
into the chat with your bot; a tap on the **Menu** button of the chat lists the commands too.

### 1. The start message

After every start the bot sends the CaSa logo with a short message:

**CaSa started · version …**<br>
CaSa runs, and which version

**E.g. `2/8 crypto, 1/30 stocks`**<br>
How many assets CaSa watches, and the recommended maximum: 8 cryptocurrencies (12 with a CoinGecko key) and 30 stocks

**🖥 and 💿**<br>
The computer CaSa runs on: its network name and its operating system

**`All commands: /help`**<br>
`/help` shows the most important menus and links to the list of every command

**Three links in the last line**<br>
**CaSa on GitHub** (the project page), **Support CaSa** (the sponsor page) and **Suggest an idea** (a short form on GitHub for a function you miss; it needs a free GitHub account, and what you write there is public)

No start message? See [Typical problems](#typical-problems-and-how-to-fix-them).

### 2. A sample alert: `/demo`

Send `/demo`. CaSa asks after how many seconds the sample should come: tap **10 s**, **30 s** or **60 s** (or type
`/demo 30`).

You should now see the answer `Demo alarm in about 30 seconds. …`, and after that time an alarm for Apple with its
real chart and figures of the day. Its first line says **Demo – not a real signal**: the trigger shown did not
happen. Nothing of yours appears in it, and the Guide buttons below it (one, or two with a Claude API key) only explain what they would do (no
file, no paid request).

This is what a real alarm looks like. How to read it: [Understanding alerts and charts](alerts.md).

### 3. Your first analysis: `/analyse`

Send `/analyse`. CaSa shows the assets of your `assets.ini` as buttons; tap one. With a name or symbol it works
directly, e.g. `/analyse AAPL` (the asset must be in your `assets.ini`).

You should now see `Daily analysis for … queued (without alarm).` and shortly after it the chart and the text for
this asset. For a new asset the answer adds that it can take about a minute longer, because CaSa first loads five
years of prices. If chart and text arrive, your setup works.

The analysis shows Chart Activity (0 to 15: how unusual today is for the asset itself), the Investment Risk
(1–7) and a table of figures. A high number is no promise of rising prices; the [glossary](glossary.md#chart-activity) explains each figure.

### 4. Choose your alerts: `/notifications`

Send `/notifications`. Five buttons appear, each shows how it is set right now. If your version does not know this command yet, type `/alert`: this older name always works.

| Button | The question it answers |
|---|---|
| **Watchlist** | Which assets do you want to watch? |
| **Signals** | Which signals should trigger an alarm or info? |
| **Buy and sell plans** | Which buy, sell and stop prices should alert you? |
| **Dates** | Which events do you want a reminder for? |
| **Reports** | Which regular messages do you want, with or without a sound? |

An **alarm** rings on your phone, an **info** arrives silently. You do not have to change anything now: CaSa
already watches every asset that has `on` in `assets.ini`.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_mistake.png">
  <img src="figures/knobit_mistake.gif" align="left" width="64" alt="">
</picture>

**Typical mistake:** reading an alert as advice. It tells you that something happened, not what to do: in the test on ten years of past prices no signal had a proven advantage ([the backtest](backtest.md)).

### 5. Your portfolio: `/record` and `/portfolio`

This step is optional. Alerts, charts and analyses work without it; your buys and sells are only needed for profit
and loss (P&L), also in the evening summary, and for the loss limit. CaSa has no connection to a bank or broker: you record
your transactions yourself.

1. Send `/record` (or `/portfolio` → **Transactions**). CaSa asks `What do you want to record?` with the buttons **🟢 Buy**, **🔴 Sell** and
   **Record full sale**.
2. Tap **🟢 Buy** and follow the questions: the asset, the amount, the quantity, the price per unit, the wallet
   and the date. Confirm at the end. A wrong entry can be taken back with **↩ Undo**.
3. Send `/portfolio` and tap **Profit and loss**. CaSa answers `Creating your profit and loss table and chart …` and then sends the table of profit and loss
   and the trading result of the last 13 weeks.

Right after the first start **Profit and loss** may answer `No daily results yet. They come with the next daily analysis
(17:45).` Then try again after that time.

Every question of `/record` in detail, and all other commands: [Telegram commands](commands.md).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_done.png">
  <img src="figures/knobit_done.gif" align="left" width="64" alt="">
</picture>

**And then?** Send `/status` for a health check of CaSa at any time, and let CaSa run: it analyses by itself and
writes when one of its signals appears.

## Updates: stable versions and beta versions

CaSa has two kinds of versions:

- **Stable versions** are the finished ones. This is what you get unless you choose otherwise.
- **Beta versions** come before a stable version, with new functions to try out. They may still change or have
  errors.

| Way | Which version it takes |
|---|---|
| `install_casa.bat` (Windows) | The newest stable version. When a newer beta is out, it asks: `1` = stable (Enter), `2` = the beta |
| `install_casa.sh` (Mac, Linux) | The same as on Windows |
| By hand, with Git | The newest stable version, with the commands [above](#by-hand-with-git). With a version it takes exactly that one |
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

## Typical problems and how to fix them

Two helpers for every problem:

- **`/status`** in Telegram: checks your files, the services, the analyses and the packages right now and says for each issue
  what to do.
- **`logfile.txt`** in the folder `data`: one line per event, with every error. Keys do not appear in it; your
  holdings and amounts do, so look at it before you share it.

### During the installation on Windows, Mac or Linux

On a Mac or Linux "start the setup again" means `bash install_casa.sh`, on Windows a double-click on `install_casa.bat`.

**"Windows protected your PC"**<br>
Continue only if the file came from `github.com/GreenKnobit/CaSa`: *More info* → *Run anyway*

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
You use the Imager 2. Use version 1.8.5 ([Step 1](#step-1-write-the-image))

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
On the Pi use `casa-update`; on Windows start `install_casa.bat` again

**`/update` answers `GitHub not reachable – no update check possible.`**<br>
Check the internet connection and try again later

**Your token was visible somewhere**<br>
Create a new one: `/revoke` at @BotFather, then enter it again ([Keep your token and keys safe](#keep-your-token-and-keys-safe))

More questions: [FAQ](faq.md).

**Next:** [Telegram commands](commands.md)
