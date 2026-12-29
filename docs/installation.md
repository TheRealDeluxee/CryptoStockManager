# Installation

<a name="get-started"></a><a name="where-should-casa-run"></a><a name="what-you-need-in-every-case"></a>

**Your first sample alert in about 10 minutes.** You need a computer, internet access and Telegram.

<a name="everything-in-detail"></a><a name="option-b-casa-image-for-the-raspberry-pi-about-20-minutes"></a><a name="hardware"></a><a name="step-1-write-the-image"></a><a name="step-2-log-in-once--the-wizard-starts-by-itself"></a><a name="step-3-map-the-network-drive-in-windows-if-set-up"></a><a name="step-4-your-assets"></a><a name="daily-use-on-the-pi"></a>
<a name="updates-stable-versions-and-beta-versions"></a><a name="typical-problems-and-how-to-fix-them"></a><a name="during-the-installation-on-windows-mac-or-linux"></a><a name="during-the-setup-on-the-raspberry-pi"></a><a name="after-the-start"></a>
<a name="keep-your-token-and-keys-safe"></a><a name="by-hand-with-git"></a><a name="when-an-installation-or-update-fails"></a><a name="what-was-tested"></a>

[Raspberry Pi setup](raspberry-pi.md) · [Updates and help](setup-help.md)

### 1. Create your Telegram bot

1. In Telegram, open [@BotFather](https://t.me/BotFather) and send `/newbot`.
2. Choose a name, then a username ending in `bot`.
3. Copy the **token**. Keep it private like a password.

<details>
<summary>Watch how to create a bot</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/setup_telegram.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/setup_telegram.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/setup_telegram.gif">
    <img src="figures/setup_telegram.gif" width="480" alt="Five steps in Telegram: find BotFather, send /newbot, choose a name and a username, copy the token">
  </picture>
</p>

</details>

<a name="option-a-windows-mac-or-linux"></a><a name="windows-the-setup-wizard"></a><a name="mac-and-linux-the-setup-wizard"></a>

### 2. Install CaSa

**Windows** · Download [install_casa.bat](https://github.com/GreenKnobit/CaSa/raw/main/install_casa.bat) and double-click it.

<details>
<summary>Windows shows a warning</summary>

The installer is unsigned. Continue only if you downloaded it from the link above: *More info* → *Run anyway*. [Setup help](setup-help.md#during-the-installation-on-windows-mac-or-linux)

</details>

<details>
<summary>Mac or Linux · Show the setup command</summary>

On a Mac, press **Cmd + Space**, type **Terminal** and press **Enter**. On Linux, open **Terminal**.
The installer needs about 1 GB of free space. It has not yet been tested on a real Mac.

Paste this command and press **Enter**. It downloads and runs the CaSa installer.

```bash
curl -fsSLO https://raw.githubusercontent.com/GreenKnobit/CaSa/main/install_casa.sh && bash install_casa.sh
```

[System requirements and tested platforms](setup-help.md#what-was-tested)

</details>

**In the setup window**

1. Press **Enter** to start and again to accept the folder. If asked, choose **1** (stable).
2. At **Bot token**, paste the token and press **Enter**.
3. **Token OK** → Open **your new bot** via BotFather's link. Tap **Start** or send `hello`. Back in setup, press **Enter**. You should see **Chat id found**.
4. Press **Enter** twice to skip both optional keys.
5. At **Hide your amounts?** choose `y` for percentages or **Enter** for visible amounts. This applies to Telegram and AI requests.
6. Check the folder and bot name. At **Install CaSa?** press **Enter**. This takes 2–5 minutes.

<details>
<summary>Watch the Windows setup</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="dark/figures/setup_windows.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/setup_windows.png">
    <source media="(prefers-color-scheme: dark)" srcset="dark/figures/setup_windows.gif">
    <img src="figures/setup_windows.gif" width="480" alt="Nine steps on Windows: open the setup, folder, token, message to the bot, optional questions, waiting, start file, sample alert">
  </picture>
</p>

</details>

<a name="1-the-start-message"></a>

### 3. Start CaSa

After **Done - CaSa is set up!**, follow the **Start CaSa** line in the setup window.

- **Windows** · Open the folder shown and double-click `start_casa.bat`.
- **Mac** · Open the folder shown and double-click `start_casa.command`.
- **Linux** · Run the `bash` command shown by setup.

Your bot should send **CaSa started** within a minute. [No message?](setup-help.md#after-the-start)

**Keep the new window open.** Closing it stops CaSa. CaSa never starts by itself: after a restart of the computer, open the file again.

<a name="2-a-sample-alert-demo"></a>

### 4. Try a sample alert

Send `/demo` to your bot and tap **10 s**.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="figures/knobit_done.png">
  <img src="figures/knobit_done.gif" align="left" width="64" alt="">
</picture>

When the Apple chart arrives with **Demo – not a real signal**, you're done.

<br clear="left">

<a name="your-first-10-minutes-with-casa"></a><a name="3-your-first-analysis-analyse"></a><a name="4-choose-your-alerts-notifications"></a><a name="5-your-portfolio-record-and-portfolio"></a>

[Watch your first stock](setup-help.md#your-first-10-minutes-with-casa) · [Read an alert](alerts.md#the-short-version) · [Home](../readme.md)
