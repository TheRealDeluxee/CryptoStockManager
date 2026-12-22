# Security and your data

[← Back to the readme](../readme.md)

CaSa is a program on your own computer or Raspberry Pi. There is no CaSa server and no account with CaSa: nobody
but you gets your holdings, your plans or your keys from CaSa. This page says where your data is, what leaves your
computer, how CaSa protects it and what remains your part.

## Where your data is

Everything of yours is in the folder `data` of the CaSa folder: the keys (`config.ini`), your assets, your
transactions, your plans, your dates, the journals and the log. The files are plain text and are never uploaded.
They are excluded from the program's Git repository, so an update does not touch or publish them.

## What leaves your computer

| To | What is sent | When |
|---|---|---|
| Telegram | Every message, chart and file CaSa sends you, and your commands | Always. Bot chats travel through Telegram's servers and are not end-to-end encrypted |
| Yahoo Finance | The symbols of your stocks, ETFs and indices | At every analysis |
| CoinGecko, Binance | The names or symbols of your cryptos; your CoinGecko key if you entered one | At every analysis |
| Alternative.me, U.S. Office of Financial Research | Nothing about you: public market figures are loaded (Fear & Greed, financial stress) | Daily |
| GitHub, PyPI | Nothing about you: CaSa asks for the newest version | Daily and at an update |
| Anthropic (Claude API) | The Guide request: the figures of the asset, your position in it (quantity, average cost, profit or loss), your target weight, your plan, your stored notes and your rules from `strategy.txt` | Only when you tap **Guide (API)**, and only with your own key |

The price services get symbols, never quantities or amounts. With **Guide (File)** CaSa sends the request only to
you, as a file in Telegram; you decide which AI app gets it, and you can read all of it first.

## What CaSa cannot do

- It has no access to a bank or a broker and cannot buy or sell. Transactions are a list you keep yourself.
- It does not act on an AI answer. A plan or a date that the AI proposes is saved only when you tap the button
  below it, and you see the exact lines first. The answer can never run a command or change a setting.

## How CaSa protects your data

- **Only your chat.** Every command, button and text is answered only for the chat of `config.ini`. A message from
  any other chat is ignored and noted once in the log.
- **Keys stay in `config.ini`.** They are sent only to the service they belong to, in an encrypted connection, and
  never as part of a web address. In the log, on the console and in every message to Telegram a key or token is
  replaced by `<key>` or `<token>`, also inside an error text. On the Raspberry Pi image `config.ini` is readable
  only for your user.
- **Encrypted connections only.** Every request uses `https` with a checked certificate and a time limit.
- **Text from outside is treated as text.** Names and figures from the price services are escaped before they are
  shown and are never used as a command or a file name. What a button sends back is checked against your own assets
  before anything is written.
- **Updates only from the project.** An update loads a version tag from the CaSa repository on GitHub, nothing
  else, and installs the packages in the exact versions the project lists. The version name is checked before it is
  used. The updates are not signed: they are as safe as the GitHub account of the project.
- **Checked every night.** The tests run against the published code, and the listed package versions are compared
  with the public database of known vulnerabilities.

## Your part

- **The bot token is the key to your bot.** Whoever has it can read what the bot receives and send messages in its
  name. If it was shown anywhere, create a new one with @BotFather (`/revoke`) and enter it in `config.ini`.
- **Use a private chat with your bot**, not a group: CaSa checks the chat, so in a group every member could
  control it.
- **The network share of the Raspberry Pi** shows the whole CaSa folder, the keys included. Choose a password for
  it that you use nowhere else, and keep the Pi inside your home network.
- **Keep a copy of the folder `data`** somewhere else. CaSa keeps one backup of a file it converts, not a history.
- **Before you share a log or a screenshot**, look at it: keys are replaced in the log, your holdings and amounts
  are not.

Found a security problem? See [SECURITY.md](../SECURITY.md).
