# Installation

[← back to the README](../readme.md)

## Quick start for Windows

| Step | What you do |
|---|---|
| 1 | Install **Telegram** on your phone |
| 2 | Create your own Telegram bot: send `/newbot` to [@BotFather](https://t.me/BotFather) and copy the token it gives you (a long code, the password of your bot) |
| 3 | Download [`install_casa.bat`](https://github.com/TheRealDeluxee/CryptoStockManager/raw/main/install_casa.bat) and double-click it |
| 4 | Answer the questions of the setup wizard (it asks for the token) |
| 5 | Enter your first stock: open `assets.ini` in the folder `data` with Notepad (the wizard names the folder). The file already has the line `[stocks]` with an example below it: write your stock into the next line, e.g. `AAPL = Apple; on; S&P 500`, and save. Do not add a second `[stocks]` line |
| 6 | Start CaSa: double-click `start_casa.bat` |
| 7 | Try a sample alert: send `/demo 30` to your bot. After 30 seconds a sample arrives with Apple's real chart and figures; its trigger is made up, and its buttons only explain what they would do |
| 8 | Run your first real analysis: send `/analyse AAPL`. If chart and text arrive, your setup works |

Each step in detail: [Windows: the setup wizard](#windows-the-setup-wizard). Words such as token or `assets.ini` are explained there and in the [glossary](glossary.md).

## Option A: Manual Installation (2–5 minutes on Windows)

**Good for:** trying CaSa out, or running it on a computer you already have (Windows, Linux, a home server; macOS works by the same steps as Linux but is not tested). CaSa only runs while that computer is on.

### Windows: the setup wizard

1. **Create your Telegram bot**: in Telegram, send `/newbot` to [@BotFather](https://t.me/BotFather) and copy the token
2. **Download [`install_casa.bat`](https://github.com/TheRealDeluxee/CryptoStockManager/raw/main/install_casa.bat)** (right-click the link → *Save link as*; or on the GitHub start page *Code* → *Download ZIP*, unpack it and use the file in it), put it into an empty folder and **double-click** it. The wizard always installs the newest CaSa version. If Windows warns "Windows protected your PC": *More info* → *Run anyway*
3. **Answer the questions** in the window
4. **Your assets**: enter them in `assets.ini` in the folder `data` (the wizard names the folder at the end; see [assets.ini](configuration.md#assetsini))
5. **Start CaSa**: double-click `start_casa.bat` in your CaSa folder. Your bot sends "CaSa started" within a minute; closing the window stops CaSa. CaSa never starts by itself (not after the setup, not with Windows, not as a service)

Later: after changes to `assets.ini` send `/restart` to the bot. To change the keys or get a new CaSa version, start `install_casa.bat` in your CaSa folder again – your files stay.

### Linux, macOS or by hand

1. **Install Python 3.11 or newer** (tested with Python 3.13; pandas 3 needs 3.11) and Git
2. **Get CaSa**: `git clone https://github.com/TheRealDeluxee/CryptoStockManager.git`, then `cd CryptoStockManager` (the next steps run in this folder)
3. **Install the dependencies**: `python3 -m venv .venv` and `.venv/bin/pip install -r requirements.txt`
4. **Create a Telegram bot**
   - Send `/newbot` to [@BotFather](https://t.me/BotFather) and copy the token
   - Send any message to your new bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a private browser window (so the token is not kept in the browser history) – the number at `"chat":{"id":...}` is your chat id
5. **Create `config.ini` and `assets.ini`** in the folder `data` of the program folder, or next to `main.py`: CaSa moves them to `data` at the start (see [Configuration](configuration.md#configuration))
6. **Start CaSa**: `.venv/bin/python main.py`

After the start, the bot sends the CaSa logo with a short message: the version, the number of monitored assets and the computer CaSa runs on (network name and operating system in two lines, e.g. `casa-pi` and `Debian GNU/Linux 13 (trixie)`). Send `/help` for all commands.

For permanent use on a Raspberry Pi, [Option B](#option-b-casa-image-for-the-raspberry-pi-about-20-minutes) is easier: no Python installation, automatic start and updates in Telegram.

## Option B: CaSa Image for the Raspberry Pi (about 20 minutes)

**Good for:** a small computer of its own that runs CaSa day and night – it starts by itself, also after a power cut, and updates with one tap in Telegram.

The easiest way to run CaSa: a ready **CaSa image** – Raspberry Pi OS Lite 64-bit (Debian 13 Trixie, without desktop) with the Python packages of CaSa, Samba and tmux already installed. Write it with the Raspberry Pi Imager, start the Pi, log in once: a wizard asks for the keyboard layout, whether you want the network drive (optional) and your keys, then downloads the **newest CaSa release from GitHub**. From then on CaSa starts by itself, also after a power cut.

CaSa itself is not in the image: it always comes from GitHub, so the same image works for every CaSa version.

You need: a Raspberry Pi 4 or 5, a microSD card (16 GB or more), a power supply, network (LAN or Wi-Fi) and a PC with an SD card reader.

### Hardware

| | Minimum | Recommended |
|---|---|---|
| Raspberry Pi | Pi 4, 2 GB | Pi 5, 8 GB (room for an own AI model) |
| Storage | microSD 32 GB, A2 | NVMe SSD (M.2 HAT) |
| Extras | official power supply | official 27 W power supply, Active Cooler |

64-bit only (Pi 3, 4, 5, Zero 2 W); the Zero 2 W (512 MB) is too small. An AI model trained on the PC runs on the Pi 5 without an AI accelerator.

### Step 1: Write the image

1. **Download the CaSa image** [`casa-raspberry-pi.img.xz`](https://github.com/TheRealDeluxee/CryptoStockManager/releases/download/pi-image-2/casa-raspberry-pi.img.xz) (about 700 MB, also on the [release page of the image](https://github.com/TheRealDeluxee/CryptoStockManager/releases/tag/pi-image) under *Assets*). Do not unpack it – the Imager reads the `.xz` file directly
2. Install and start the **Raspberry Pi Imager 1.8.5** on your PC: on its [release page](https://github.com/raspberrypi/rpi-imager/releases/tag/v1.8.5) under *Assets* `imager-1.8.5.exe` (Windows), `Raspberry.Pi.Imager.1.8.5.dmg` (Mac) or `rpi-imager_1.8.5_amd64.deb` (Linux)

   > **Important: use version 1.8.5, not the Imager 2.** The Imager 2 offers the settings of step 6 (user, password, Wi-Fi, SSH) only for the operating systems of its own list: for an image you choose with *Use custom* the step *Customisation* stays grey and the card is written without them. Without these settings you cannot log in to the Pi over the network. If the Imager 1.8.5 offers a newer version at its start, choose **No**.
3. **Device**: your Raspberry Pi (4 or 5)
4. **Operating system**: scroll down to **Use custom** and choose `casa-raspberry-pi.img.xz`
5. **Storage**: your SD card
6. **Next** → **Edit settings**:
   - Tab *General* (picture below): user name **`casa-user`** and a password (note it down); Wi-Fi name and password (not needed with a LAN cable) and *Wireless LAN country* **DE**. Hostname `casa-pi`, time zone Europe/Berlin and keyboard `de` as in the picture
   - Tab *Services*: **Enable SSH** → *Use password authentication*

   ![Tab General of the settings in Raspberry Pi Imager 1.8.5](imager_settings.png)
7. **Save** → **Yes** → **Yes**: the card is written (all data on it is deleted)
8. Put the card into the Pi, connect power (and LAN), wait 2–3 minutes

Without the settings in step 6 the Pi asks on its own screen at the first start for the keyboard, a user name and a password (screen and keyboard needed).

### Step 2: Log in once – the wizard starts by itself

On the PC in **PowerShell** (or with screen and keyboard directly on the Pi):

```powershell
ssh casa-user@casa-pi
```

After the password the **CaSa setup wizard** starts by itself (keys: arrow keys and Tab, Enter to confirm):

| Window | What you do |
|---|---|
| Welcome | **Start** |
| Keyboard (1/4) | Your keyboard layout, e.g. **de** German (for a keyboard connected to the Pi) |
| Network drive (2/4) | Optional: **Set up** the drive `\\casa-pi\Python` (then a password, twice) or **No drive** – then you edit your files on the Pi (e.g. `nano ~/Python/data/assets.ini`). Later again with `casa-setup`: keep, new password or remove |
| Telegram (3/4) | Paste the bot token (from [@BotFather](https://t.me/BotFather), right-click in PowerShell) – it is checked with Telegram. Then send your bot any message: the chat id is found automatically |
| API keys (4/4) | CoinGecko and Claude key (both optional, leave empty for none) and the Claude model |
| Summary | **Apply** – downloads the newest CaSa from GitHub (internet needed) and updates the Python packages (1–3 minutes) |
| Done | CaSa runs, with its version; the address of the network drive |

Your bot sends "CaSa started" within a minute. Keys and passwords appear neither on the screen nor in a log.

### Step 3: Map the network drive in Windows (if set up)

1. Explorer → **This PC** → **Map network drive**
2. Folder: `\\casa-pi\Python` (or with the IP of the Pi: `\\192.168.x.x\Python`)
3. Tick **Connect using different credentials** → **Finish**
4. User `casa-user`, the password from the wizard (step 2/4), tick **Remember my credentials** (picture below). A
   yellow note that guest access is blocked is normal at the first connection: Windows tried your Windows user, which
   the Pi does not know – enter `casa-user` and the password there

   ![Windows asks for the user name and password of the network drive casa-pi](windows_credentials.png)

The drive shows your CaSa folder (`/home/casa-user/Python` on the Pi); your files are in its folder `data`: `config.ini`, `assets.ini`, `transactions.csv`, `logfile.txt`, `plots` …

### Step 4: Your assets

Open `data\assets.ini` on the drive (an example with Bitcoin, Ethereum and Rheinmetall is there), enter your assets (see [assets.ini](configuration.md#assetsini)), save and send `/restart` to the bot. Moving from an earlier installation: copy your `config.ini`, `assets.ini`, `transactions.csv`, `events.ini`, `planalert.ini` and `alarm_journal.csv` into the folder `data` on the drive and send `/restart` – stop CaSa on the old device first (only one CaSa per Telegram bot).

### Daily use on the Pi

| What | Command (after `ssh casa-user@casa-pi`) |
|---|---|
| Status | `systemctl status casa` |
| Log | `logfile.txt` in the folder `~/Python/data` (also on the network drive) |
| Stop / start / restart | `sudo systemctl stop casa` / `start casa` / `restart casa` – or `/restart` in Telegram |
| Test CaSa on the PC with the same bot | Settings → **Pause** (or `/pause 60`) in Telegram: the Pi reads no commands and sends nothing for that long, its messages follow afterwards. Start CaSa on the PC, stop it before the pause ends |
| Update to the newest CaSa release | `/update` in Telegram, or the button **⬆ Update now** of the daily message (see below), or `casa-update` on the Pi (a certain version, also back: `casa-update v0.1.12`; a beta version: `casa-update beta-0.1.38b1`; without a version it takes the newest stable one) |
| Keyboard, drive password, keys | `casa-setup` |

**Updates:** CaSa checks for a new release every day at 19:30, or at once with `/update`. If there is one, tap **⬆ Update now**: CaSa updates itself in about a minute, your files stay. The message itself then says "⏳ Updating …", and the start message of the new version begins with "✅ Update complete" and a link "What's new in 0.1.x" – two messages in all. If something goes wrong, the old version keeps running (when the new packages cannot be installed, its program files go back too, so the next start runs the old version). This works with the CaSa image; elsewhere the message shows how to update by hand.

CaSa runs as the service `casa`: it starts at every boot and again 30 seconds after an error. `casa-update` gets the newest release from GitHub, updates the Python packages and restarts CaSa; your files (`config.ini`, `assets.ini`, `transactions.csv` …) stay.
