# Security policy

CaSa runs on your own computer or Raspberry Pi and holds your bot token, optional keys and your records. How it
protects them is described in [Security and your data](docs/security.md); what it sends to which service in
[Privacy](PRIVACY.md).

## Which case is yours?

| What happened | What to do |
|---|---|
| **You found a weakness in CaSa** (for example a way to control someone's bot, to read a key, or to make CaSa run something) | Report it in private, see below |
| **Your own token or key became known** (a screenshot, a public post, a lost device) | This is not a weakness of CaSa and needs no report. Renew it at once: the bot token with `/revoke` at @BotFather, a Claude or CoinGecko key at its provider. Then enter the new one in `config.ini` |
| **Someone read your data** (your computer, your Pi or your Telegram account was opened by someone else) | Renew all keys, end the other sessions in Telegram's settings, and change the passwords of the device and its network share. The project holds no data of yours and cannot help with the incident itself |

## Reporting a vulnerability

Please do not open a public issue for a security problem.

**Report it in private:**
[github.com/TheRealDeluxee/CryptoStockManager/security/advisories/new](https://github.com/TheRealDeluxee/CryptoStockManager/security/advisories/new)

The form is only visible to you and the maintainer. Please describe:

- what you found and what someone could do with it,
- the version of CaSa (first line of the start message or of `/status`),
- how to reproduce it.

Never include a real key, token, chat id or your holdings: replace them with a placeholder.

## What you can expect

CaSa is maintained by one person in their free time. Reports are read and answered as soon as that allows; there
is no guaranteed time for an answer or a fix. A confirmed problem is fixed in a following version and named in the
[changelog](CHANGELOG.md), with thanks to the reporter if wanted.

## Supported versions

Fixes go into the newest version only (see "Latest Version" in the [readme](readme.md)). Update with `/update` in
Telegram, with `casa-update` on the Raspberry Pi, or with the installer on Windows.

## What is not a vulnerability of CaSa

- Someone who has your bot token, your computer or the password of the network share of your Pi can read your data
  and control CaSa. The limits of CaSa's protection are listed openly in
  [Security and your data](docs/security.md#where-the-protection-ends).
- An alert or an AI answer that turns out wrong. CaSa gives notices, not advice
  ([the backtest](docs/backtest.md)).
- A known weakness in a package that CaSa does not use in the affected way. Report it anyway if you are unsure.
