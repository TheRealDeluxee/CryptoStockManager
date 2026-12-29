# Raspberry Pi setup

[← Installation](installation.md) · [Troubleshooting](setup-help.md#during-the-setup-on-the-raspberry-pi)

**Allow about 20 minutes.** The CaSa image starts CaSa automatically when the Pi boots. It downloads the current stable release during setup.

You need a Raspberry Pi 4 or 5, a power supply, a microSD card (32 GB or larger), a card reader, a computer and a network connection.
**Writing the image erases the card.** Back up anything you want to keep first.

[Create your Telegram bot](installation.md#1-create-your-telegram-bot) and keep the token ready. Continue here instead of running the desktop installer.

<details>
<summary>Hardware options</summary>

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

</details>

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
     password (not needed with a LAN cable) and *Wireless LAN country* for your location (for example **DE** in Germany). Hostname `casa-pi` (the name of the
     Pi in your network), then select your time zone and keyboard. The picture shows an example for Germany.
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
   Optional: **Set up** the drive `\\casa-pi\Python` (then a password of at least 6 characters, twice) or **No drive** – you can still manage your watchlist in Telegram. A **network drive** shows the CaSa folder of the Pi in the Windows Explorer, like a drive of your PC. The drive also exposes your keys. Use a unique password. You can change or remove the share later with `casa-setup`.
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

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_done.png">
  <img src="figures/knobit_done.gif" align="left" width="64" alt="">
</picture>

**Try it now.** Send `/demo` to your bot and tap **10 s**. An Apple chart marked **Demo – not a real signal** means setup is complete.

<br clear="left">

[Watch your first stock](setup-help.md#your-first-10-minutes-with-casa) · [Daily use](#daily-use-on-the-pi) · [Updates](setup-help.md#updates-stable-versions-and-beta-versions)

### Optional Windows network drive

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

### Your assets

In Telegram, open **Menu** → `/notifications` → **Watchlist** → **➕ New asset**. No network drive or restart is needed.
If you prefer editing [assets.ini](configuration.md#assetsini) by hand, save it and send `/restart`.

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
`sudo systemctl stop casa` / `sudo systemctl start casa` / `sudo systemctl restart casa`. For a running bot, `/restart` in Telegram restarts the main program.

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
