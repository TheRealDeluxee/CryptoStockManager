# Security

CaSa runs on your own computer or Raspberry Pi. It holds the keys of your Telegram bot and, if you use them, of
CoinGecko and the Claude API, and it knows your holdings. What CaSa does to protect them, and what leaves your
computer, is described in [Security and your data](docs/security.md).

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it in private on GitHub: the tab **Security** of this repository, then **Report a vulnerability**. Describe
what you found, the version of CaSa (first line of the start message or `/status`) and how to reproduce it. Never
include a real key, token or chat id: replace them with a placeholder.

CaSa is a hobby project of one person. You get an answer as soon as possible, usually within a week; a confirmed
problem is fixed in the next version and named in the [changelog](CHANGELOG.md).

## Supported versions

Only the newest stable version gets fixes (see "Latest Version" in the [readme](readme.md)). Update with the button
below `/status` or with `casa-update` on the Raspberry Pi.

## What is not a vulnerability of CaSa

- Someone who has your bot token, your computer or the password of the network share of your Pi can read your data
  and control CaSa. Keep them to yourself, and create a new token with @BotFather if the old one was shown anywhere.
- An alert or an AI answer that turns out wrong. CaSa gives notices, not advice (see
  [the backtest](docs/backtest.md)).
