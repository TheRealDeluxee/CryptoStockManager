# Security and your data

[← Back to the README](../readme.md)

This page describes how CaSa protects your keys and your records, where the protection ends, and what remains your
part. Which data goes to which service is on its own page: [Privacy](../PRIVACY.md).

**In short**

- CaSa answers only your own Telegram chat.
- Your keys are in one file on your computer and are replaced in the log, in alarms and in error texts.
- Every connection to a service on the internet is encrypted.
- Your files are plain text and **not encrypted**. Whoever can open your computer, your Raspberry Pi or its network
  share can read them.
- Updates come from the project's page on GitHub and are **not signed**.

No program can promise complete security. CaSa is a hobby project and has not been checked by an independent
security auditor.

## What CaSa does

**Only your chat**<br>
A command, a button or a text is answered only when it comes from the chat in `config.ini`. Anything else is ignored and noted once in the log, with the last three digits of the other chat id

**Keys in one place**<br>
The bot token and the optional CoinGecko and Claude keys are in `config.ini`, and in its copy `config.ini.bak` if CaSa has converted the file

**Keys replaced**<br>
In the log, on the console, in alarms and in error texts a key or token is replaced by `<key>` or `<token>`. A text you wrote yourself, for example your strategy, is shown as it is: never put a key there

**Encrypted connections**<br>
Requests to services use `https` with a checked certificate and a time limit

**Text from outside is text**<br>
Names and figures from the price services are never run as a command or used as a path on your computer. The Guide file you receive carries the name of the asset, reduced to letters, digits and `_`. What a button sends back is checked against your own assets before anything is written

**The AI answer starts nothing**<br>
A plan or a strategy from an AI answer is shown first and saved only when you tap the button below it, also when you paste it from an AI app. An older button saves nothing. Dates are saved with a button too; a block of dates that you paste yourself is saved at once

**Fixed program versions**<br>
An update takes a version tag from the main line of the project's repository, and the packages in the exact versions the project lists. The button **Update now** never goes back to an older version

**Checked at night**<br>
The project's tests run against the published code, and the listed package versions are compared with a public database of known vulnerabilities

## Where the protection ends

- **Your files are not encrypted.** `transactions.csv`, your plans and the log are plain text. Encrypt the disk of
  your computer if others can reach it (on Windows: BitLocker or device encryption).
- **The microSD card of a Raspberry Pi can be read by anyone who holds it,** with your keys and transactions, in any card
  reader and without a password. Keep the Pi where only you can reach it. Before you give the card away, overwrite it
  completely; is it lost, renew the bot token and the keys.
- **The bot token is the key to your bot.** Telegram's interface needs it as part of the web address of every
  request. The connection is encrypted, so it is not readable on the way, but Telegram sees it, and so does
  security software that opens encrypted connections on your computer or in a company network.
- **Telegram can read bot chats.** They are encrypted on the way and on Telegram's servers, but not end-to-end.
  Your messages with amounts are stored there until you delete them.
- **Updates are not signed.** They are as trustworthy as the project's GitHub account and the package index of
  Python. A package is fixed by its version number, not by a checksum.
- **The log names amounts.** Keys are replaced in the log; the total value of your positions is not. Read a log
  before you share it.
- **A copy keeps the keys too.** When CaSa converts `config.ini` it leaves `config.ini.bak` next to it.

<details>
<summary>Technical details: keys, connections, files, updates</summary>

- **Authorisation:** one check runs before every handler of the bot and stops an update from any chat other than
  the one in `config.ini`; the handlers check again. CaSa starts only with the id of a private
  chat, because in a group every member could control it.
- **Keys in requests:** the CoinGecko key and the Claude key travel in the header of the request. The Telegram bot
  token travels in the path of the address (`https://api.telegram.org/bot<token>/…`), as Telegram's Bot API
  requires.
- **Masking:** the exact values from `config.ini` and anything that has the form of a bot token, a Claude key or a
  CoinGecko key are replaced in every log line, on the console and in every message to Telegram. The chat id is
  not treated as a secret and is not replaced.
- **Connections:** all requests of CaSa use `https` with certificate checks. Before it reports missing prices CaSa
  tests whether Yahoo can be reached at all: it opens a connection and closes it without sending anything. Prices
  from Yahoo are loaded by the library `yfinance`, with its own time limit where CaSa sets none.
- **File permissions:** on the CaSa image for the Raspberry Pi the wizard writes `config.ini` readable only for
  your user. The other files get the standard permissions of the system. On Windows the permissions of your user
  folder apply. A file copied in over the network share is readable for other users of the Pi.
- **Temporary files:** charts are written to a folder and deleted after they were sent. While CaSa writes one of
  your files it first writes a complete new file (`.tmp`) and then replaces the old one; after a hard stop such a
  file can remain. `hourly_bars` holds public prices only.
- **Log:** `logfile.txt` starts again at about 1 MB; one older file is kept. The button below `/status` sends the
  log to your chat after a question, or clears it.
- **Update:** `git fetch` from the project's repository (a copy that still has its former address gets the new one first), `git checkout` of a version tag whose name is checked
  against a strict pattern and whose commit must be part of the branch `main`, then `pip install` with the versions of
  `requirements.txt` and a trial load of the new version. If one of the last two steps fails, the old program files and
  packages come back. The fetch takes a tag as GitHub has it now (`--force`); that a published tag is not moved is
  held by a rule of the repository on GitHub, not by CaSa. The check of `main` stops a tag on other code; it does not
  help against somebody who may write to `main`. No signature of a tag and no checksum of a package is verified. A
  `casa-update` from an older CaSa image does not check `main` and does not try to load the version, and `install_casa.bat`
  and `install_casa.sh` download the version without the check of `main`. An update follows the rules of the version that is running.
- **The setup on Windows, Mac and Linux:** Python comes as one fixed file from the project
  [python-build-standalone](https://github.com/astral-sh/python-build-standalone) and is used only when its SHA-256 checksum is the one
  written in the setup (on Windows only if no Python is there; if that fails, `winget` installs the official one). The setup itself, CaSa and the packages come over
  `https` without a checksum of ours. A failed or interrupted installation is taken back.
- **What the trial load does not find:** a fault that shows only with your own files or later while CaSa runs. If CaSa cannot start
  then, it says so in Telegram when it still can; the way back is `casa-update` with the older version. The button
  **Install tested versions** has no trial load.
- **Stored objects:** CaSa reads one file in Python's own storage format, `daily_results.pkl`, which it wrote
  itself. Such a file from someone else could run code: never copy one into `data`.

</details>

## On the Raspberry Pi

The CaSa image is set up for use inside your home network.

**SSH** (remote login)<br>
Switched on, with the user name and password you set in the Imager. Choose a long password that you use nowhere else

**Network share**<br>
Optional. It shows the whole CaSa folder, your keys and the program included. Whoever has its password can read your data and change the program. Give it its own password

**From the internet**<br>
Do not make the Pi reachable from outside (no port forwarding in your router). CaSa needs no incoming connection

## Your part

- **Keep the bot token to yourself.** If it was shown anywhere (a screenshot, a forum, a public issue), create a
  new one with `/revoke` at @BotFather and enter it in `config.ini`.
- **Lock your phone and Telegram.** Alarms and the evening summary show amounts, unless you hide them with
  `/settings` → **Privacy** ([what it covers](../PRIVACY.md#how-to-send-less)).
- **Keep a copy of the folder `data`** in a place only you can reach. The copy holds your keys and your
  transactions: protect it like the original.
- **Install updates.** Only the newest version gets fixes.
- **Before you give a device away**, delete the CaSa folder and renew the keys.

Found a security problem? See the [security policy](../SECURITY.md).

**Next:** [Privacy](../PRIVACY.md)
