"""
telegram_bot.py
- Always-on Telegram bot
- Sends notifications from notify_queue (text/image) to Telegram
- Accepts commands (/help /status /analyse /screening /ai_prompt /ai_api_guide /ai_api_plan /smart_alert /new_asset /remove_asset /strategy /event_alert /plan_alert /portfolio /overview /record /transactions /restart)
  and sends them as dict via command_queue to main

Important:
- The bot is decoupled from main. No direct access to CryptoStockManager.
"""

import asyncio
import configparser
import contextvars
import csv
import functools
import html
import itertools
import logging
import os
import re
import tempfile
import signal
import socket
import time
import traceback
import types
from queue import Empty
import classes as cl
import data_sources as ds
import func
import httpx
import portfolio_math as pm
import strategy_form as sf
from datetime import datetime, timedelta
from multiprocessing import Queue
from typing import Dict

from telegram import (Update, BotCommand, BotCommandScopeChat, InlineKeyboardButton, InlineKeyboardMarkup,
                      InputMediaPhoto, LinkPreviewOptions)
from telegram.ext import (Application, ApplicationHandlerStop, CommandHandler, CallbackQueryHandler, ContextTypes,
                          Defaults, MessageHandler, TypeHandler, filters)
from telegram.error import BadRequest, Conflict, NetworkError, RetryAfter, TelegramError, TimedOut
from telegram.request import HTTPXRequest

# console lines like those of logfile.txt (time, INFO/WARN/ERROR, a library's name); main program and bot
_console = logging.StreamHandler()
_console.setFormatter(func.ConsoleFormat())
logging.basicConfig(level=logging.INFO, handlers=[_console])

_TRANSACTIONS_PATH = "transactions.csv"
CSV_HEADER = cl.CSV_HEADER   # qty, price, net amount, ...


def _load_config() -> Dict[str, str]:
    return cl.read_telegram()   # the same check as in /status


def _authorized(update: Update, chat_id: str) -> bool:
    return update.effective_chat is not None and str(update.effective_chat.id) == str(chat_id)


_strangers = set()   # chats that wrote to the bot without being the chat of config.ini (logged once each)


async def _only_own_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs before every command, button and text (handler group -1): an update from another chat stops here, so
    every handler - /help and future ones too - answers only the chat of config.ini. The handlers keep their own
    check as well."""
    if _authorized(update, context.application.bot_data['chat_id']):
        return
    chat = update.effective_chat.id if update.effective_chat else 'unknown'
    if chat not in _strangers:
        _strangers.add(chat)
        # only the last digits: the id belongs to somebody else, and the log can be sent on
        shown = f'…{str(chat)[-3:]}' if update.effective_chat else chat
        func.log_print(f"Telegram: a message from another chat ({shown}) ignored; CaSa answers only the chat of "
                       "config.ini", 'WARN')
    raise ApplicationHandlerStop


def _priority_prefix(priority: int) -> str:
    # text instead of symbols; silent messages (-1/-2) without prefix
    return {1: "IMPORTANT · ", 2: "URGENT · "}.get(int(priority), "")


# ────────────────────────────────────────────────
# CSV helpers (as before)
# ────────────────────────────────────────────────
def _ensure_csv_exists() -> None:
    if not os.path.exists(_TRANSACTIONS_PATH):
        with open(_TRANSACTIONS_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_HEADER, delimiter=";")
            w.writeheader()


def _append_transaction(asset_type, symbol, name, action, amount, qty, date, price=None, wallet=''):
    # Write a complete new file first, then replace it atomically.
    # This way main.py can never read a half-written CSV line.
    # amount = net amount in EUR (fee included); price per unit (optional) and wallet for your overview
    rows = cl.read_transactions(_TRANSACTIONS_PATH)
    row = {"type": asset_type, "symbol": symbol, "name": name,
           "action": action, "amount": str(amount), "qty": str(qty), "date": date,
           "price": f"{price:g}" if price else '', "wallet": wallet}
    asset = cl.CryptoStock(symbol, name, asset_type)
    cl.apply_transactions(asset, rows + [row])
    rows.append(row)
    _write_transactions(rows)
    return row


def _undo_transaction(row):
    """Remove the last transaction again (↩ Undo after /buy or /sell), only if it is still the given one."""
    rows = cl.read_transactions(_TRANSACTIONS_PATH)
    if not rows:
        raise ValueError('No transactions saved.')
    last = rows[-1]
    same = (last['type'] == row['type'] and last['symbol'].lower() == str(row['symbol']).lower()
            and last['action'] == row['action'] and last['date'] == row['date']
            and cl.valid_numbers(last['amount'], last['qty']) == cl.valid_numbers(row['amount'], row['qty']))
    if not same:
        raise ValueError('The last transaction is a different one (saved later?). Nothing undone.')
    _write_transactions(rows[:-1])


def _write_transactions(rows):
    directory = os.path.dirname(os.path.abspath(_TRANSACTIONS_PATH))
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8',
                                         dir=directory, suffix='.tmp', delete=False) as file:
            temp_path = file.name
            writer = csv.DictWriter(file, fieldnames=CSV_HEADER, delimiter=';')
            writer.writeheader()
            writer.writerows(cl.transaction_file_rows(rows))   # "amount" -> column "net amount"
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, _TRANSACTIONS_PATH)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _get_history(text):
    # By symbol or name; also for assets that are no longer in assets.ini (name as saved in transactions.csv)
    rows = cl.read_transactions(_TRANSACTIONS_PATH)
    wanted = ' '.join(text.lower().split())
    found = [row for row in rows if wanted in (row['symbol'].lower(), ' '.join((row.get('name') or '').lower().split()))]
    if found:
        return found
    try:
        _, symbol, _, _ = _find_asset(text.split())   # e.g. only the beginning of the name: "Example"
    except (OSError, ValueError, configparser.Error):
        return []
    return [row for row in rows if row['symbol'].lower() == symbol]


def _safe(error):
    """An error text for a Telegram message: without a key or token (the text of a faulty config.ini quotes
    the line). The log masks on its own (func.log_print)."""
    return func.mask_secrets(error)


def _asset_name(symbol, asset_type):
    entries = cl.read_assets()
    key = (asset_type, symbol.lower())
    if key not in entries:
        section = 'crypto' if asset_type == 'crypto' else 'stocks or etf'
        raise ValueError(f"Symbol {symbol} is not in assets.ini in section [{section}].")
    return entries[key]


_TYPES = ('crypto', 'stock')


def _find_asset(words, types=_TYPES, allow_rest=False):
    # Asset by symbol or name from assets.ini (e.g. RHM.DE or Rheinmetall); returns (type, symbol, name, rest)
    asset_type, symbol, name, rest = cl.take_asset(words, cl.read_assets(), types)
    if rest and not allow_rest:
        raise ValueError(f"Unexpected text after {name}: {' '.join(rest)}")
    return asset_type, symbol, name, rest


def _split_type(words):
    # Optional crypto|stock as the last word: returns (words without it, allowed types)
    if words and words[-1].lower() in _TYPES:
        return words[:-1], (words[-1].lower(),)
    return words, _TYPES


def _parse_floats(amount_str, qty_str):
    try:
        amount, qty = cl.valid_numbers(amount_str, qty_str)
        return amount, qty, None
    except ValueError as error:
        return 0.0, 0.0, str(error)


def _valid_date(s: str) -> bool:
    try:
        return datetime.strptime(s, "%d/%m/%Y").date() <= datetime.now().date()
    except ValueError:
        return False


# ────────────────────────────────────────────────
# Queue workers
# ────────────────────────────────────────────────
def _text_chunks(text, limit=4000):
    # Telegram limits the length; emojis are counted correctly as well.
    part, units = '', 0
    for char in str(text):
        size = len(char.encode('utf-16-le')) // 2
        if units + size > limit:
            yield part
            part, units = '', 0
        part += char
        units += size
    if part:
        yield part


async def _reply_long(update, text):
    for part in _text_chunks(text):
        await update.message.reply_text(part, parse_mode=None)


TELEGRAM_FLOOD_TRIES = 3     # "too many requests": wait as long as Telegram asks, at most this often
TELEGRAM_NETWORK_PAUSES = (5, 15, 45)   # seconds before each further try after a network error (growing)
TELEGRAM_KEEP_PAUSE = 120    # a message kept while Telegram cannot be reached: next try after this many seconds
TELEGRAM_KEEP_HOURS = 24     # a kept message older than this is dropped (ERROR in the log)
TELEGRAM_KEEP_MAX = 100      # at most this many kept messages; beyond it the oldest is dropped
TELEGRAM_PAUSE_MAX = 720             # longest Telegram pause in minutes (/pause)
TELEGRAM_PAUSE_CHOICES = (15, 30, 60, 120)   # buttons of the pause question; any other number can be typed
TELEGRAM_PAUSE_ASKED = 600           # a typed number counts as the pause this many seconds after the question
# the pauses of _with_retry; a kept message gets one try without pauses (see _notify_worker)
_network_pauses = contextvars.ContextVar('network_pauses', default=TELEGRAM_NETWORK_PAUSES)
_kept_numbers = itertools.count(1)   # file names of kept charts


def _retry_seconds(error):
    """The wait Telegram asks for: seconds or a timedelta, depending on the library version."""
    wait = error.retry_after
    return wait.total_seconds() if isinstance(wait, timedelta) else float(wait)


TELEGRAM_TAP_PAUSES = (1, 3)   # seconds before each further try of a tap or a command (the user is waiting)
# doing these twice changes nothing: safe to repeat even when Telegram may have carried out the first try
_REPEATABLE = ('answerCallbackQuery', 'editMessageText', 'editMessageMedia', 'editMessageCaption', 'editMessageReplyMarkup')
_own_retry = contextvars.ContextVar('own_retry', default=False)   # inside _with_retry, which repeats by itself


class _Request(HTTPXRequest):
    """The connection to Telegram for everything but asking for new commands: a short network problem is tried again after
    TELEGRAM_TAP_PAUSES (25/12/2026: a tap ended with "httpx.ConnectError"). Without a connection nothing was sent, so every
    call may be repeated; when the answer was lost only those of _REPEATABLE, or a message would come twice."""

    async def do_request(self, url, method, *args, **options):
        name = url.rsplit('/', 1)[-1]
        pauses = () if _own_retry.get() else TELEGRAM_TAP_PAUSES
        for number in range(len(pauses) + 1):
            try:
                code, content = await super().do_request(url, method, *args, **options)
            except NetworkError as error:
                not_sent = isinstance(error.__cause__, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
                if number == len(pauses) or not (not_sent or name in _REPEATABLE):
                    raise
                func.log_print(f"Telegram: network error ({error}) at {name}, try {number + 2} of {len(pauses) + 1} "
                               f"in {pauses[number]} s", 'NETWORK')
                await asyncio.sleep(pauses[number])
                continue
            if number and code == 400 and name in _REPEATABLE and (
                    name == 'answerCallbackQuery' or b'message is not modified' in content):
                return 200, b'{"ok":true,"result":true}'   # the first try had arrived, only its answer was lost
            return code, content


async def _with_retry(send):
    """One Telegram call with retries as in freqtrade's Telegram module: "too many requests" (RetryAfter) waits as
    long as Telegram asks, at most TELEGRAM_FLOOD_TRIES times; a network error or timeout is tried again after the
    growing TELEGRAM_NETWORK_PAUSES (13/12/2026: one try after 5 s was not enough on the Pi). A retry can double a
    message whose answer was lost: better than none. A rejected message (BadRequest) is not sent again.
    send: a function without arguments that makes the call (a file is opened again for each try)."""
    flood = network = 0
    pauses = _network_pauses.get()
    while True:
        own = _own_retry.set(True)
        try:
            return await send()
        except RetryAfter as error:
            if flood >= TELEGRAM_FLOOD_TRIES:
                raise
            flood += 1
            wait = _retry_seconds(error)
            func.log_print(f"Telegram: too many messages, next try in {wait:.0f} s", 'WARN')
            await asyncio.sleep(wait)
        except BadRequest:   # a subclass of NetworkError: the message itself was rejected
            raise
        except NetworkError as error:
            if network >= len(pauses):
                raise
            wait = pauses[network]
            network += 1
            func.log_print(f"Telegram: network error ({error}), try {network + 1} of {len(pauses) + 1} in {wait} s",
                           'NETWORK')
            await asyncio.sleep(wait)
        finally:
            _own_retry.reset(own)


async def _send_photo(app, path, **options):
    with open(path, 'rb') as photo:   # opened for each try: a retry must send the whole file again
        return await app.bot.send_photo(photo=photo, **options)


async def _send_text(app, chat_id, text, parse_mode, markup=None, silent=False):
    """Text message; HTML that fits (visible text <= 4096) is sent whole. Longer HTML cannot be split safely
    (a cut <pre> or <b> would be rejected by Telegram): it is sent as plain text in several parts.
    silent: without a sound on the phone (an info, see _notify_worker)."""
    if parse_mode == 'HTML' and func.telegram_length(text) > 4096:
        text, parse_mode = func._strip_telegram_html(text), None
    parts = [text] if parse_mode == 'HTML' else list(_text_chunks(text))   # list: number of parts is needed below
    for number, part in enumerate(parts, 1):
        # no link preview: keeps e.g. the start message with the GitHub link compact
        options = dict(chat_id=chat_id, link_preview_options=LinkPreviewOptions(is_disabled=True),
                       reply_markup=markup if number == len(parts) else None, disable_notification=silent)
        try:
            await _with_retry(lambda: app.bot.send_message(text=part, parse_mode=parse_mode, **options))
        except BadRequest as error:
            if parse_mode != 'HTML':
                raise
            # Telegram rejected the formatting: send the same text without it instead of losing it
            func.log_print(f"Telegram HTML rejected ({error}), sent as plain text", 'WARN')
            for plain in _text_chunks(func._strip_telegram_html(part)):
                await _with_retry(lambda: app.bot.send_message(text=plain, **options))


async def _send_album(app, chat_id, item, text, silent=False, parse_mode=None):
    """Several images as one Telegram message (media group, at most 10): one notification, each image can
    still be opened on its own. The text is the caption of the first image (longer than 1024 characters: as
    its own message after the album). The files are deleted by _notify_worker (see _message_files)."""
    paths = [os.path.join(item.get('output_dir', 'plots'), name + '.png') for name in item.get('symbols', [])]
    existing = [path for path in paths if os.path.exists(path)]
    if not existing:
        raise FileNotFoundError(f"Images missing: {', '.join(paths)}")
    caption_fits = func.telegram_length(text, parse_mode == 'HTML') <= 1024

    async def send(text=text, parse_mode=parse_mode):   # the files are opened again for each try
        files = [open(path, 'rb') for path in existing]
        try:
            media = [InputMediaPhoto(file, caption=(text or None) if number == 0 and caption_fits else None,
                                     parse_mode=parse_mode if number == 0 and caption_fits else None)
                     for number, file in enumerate(files)]
            return await app.bot.send_media_group(chat_id=chat_id, media=media, disable_notification=silent)
        finally:
            for file in files:
                file.close()
    try:
        await _with_retry(send)
    except BadRequest as error:
        if not (caption_fits and parse_mode == 'HTML'):
            raise
        func.log_print(f"Telegram HTML caption rejected ({error}), sent as plain text", 'WARN')
        await _with_retry(lambda: send(func._strip_telegram_html(text), None))
    if not caption_fits:
        _chart_arrived(item)
        await _send_text(app, chat_id, text, parse_mode, None, silent=silent)


async def _send_document(app, chat_id, item, text, parse_mode):
    """A text as a file (e.g. the AI prompt) with the message as its caption. UTF-8 with a byte order mark:
    without it some phone previews show € and umlauts wrongly."""
    silent = bool(item.get('silent'))
    options = dict(chat_id=chat_id, document=item['content'].encode('utf-8-sig'), filename=item['file_name'],
                   disable_notification=silent)
    if func.telegram_length(text, parse_mode == 'HTML') > 1024:   # too long for a caption: its own message
        await _with_retry(lambda: app.bot.send_document(**options))
        _chart_arrived(item)
        await _send_text(app, chat_id, text, parse_mode, silent=silent)
        return
    try:
        await _with_retry(lambda: app.bot.send_document(caption=text or None, parse_mode=parse_mode, **options))
    except BadRequest as error:
        if parse_mode != 'HTML':
            raise
        func.log_print(f"Telegram HTML caption rejected ({error}), sent as plain text", 'WARN')
        await _with_retry(lambda: app.bot.send_document(caption=func._strip_telegram_html(text), **options))


def _message_kind(item):
    """A message of the queue in the log: message, photo (a fixed file such as the logo), chart, file or album."""
    if item.get('type') == 'image':
        return 'photo' if item.get('path') else 'chart'
    return {'document': 'file', 'album': 'album'}.get(item.get('type'), 'message')


def _first_line(item):
    """The first visible line of a message, for the log."""
    return func._strip_telegram_html(item.get('message', '')).split('\n', 1)[0][:100]


def _message_files(item):
    """The chart files of a message that are deleted after sending (delete_after_send; not e.g. the logo)."""
    if not item.get('delete_after_send'):
        return []
    folder = item.get('output_dir', 'plots')
    if item.get('type') == 'album':
        return [os.path.join(folder, name + '.png') for name in item.get('symbols', [])]
    if item.get('type') == 'image' and not item.get('path'):
        return [os.path.join(folder, item.get('symbol', 'plot') + '.png')]
    return []


def _delete_files(item):
    """After sending, also when it failed: otherwise the plots folder slowly fills up."""
    for path in _message_files(item):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


def _clock(moment):
    """HH:MM, with the day when it is not today."""
    moment = datetime.fromtimestamp(moment)
    return f"{moment:%H:%M}" if moment.date() == datetime.now().date() else f"{moment:%d/%m %H:%M}"


def _late_note(written, held=None):
    """Line below a message that was kept: Telegram could not be reached, it was held during the pause (/pause,
    held 'pause') or it waited in the outbox while CaSa was not running (held 'restart'). held 'unsure': CaSa stopped while
    Telegram got it, and nobody can say whether it arrived."""
    if held == 'unsure':
        return (f"\n\nSent again: written at {_clock(written)}. CaSa stopped while it was being sent, so you may have it "
                f"already.")
    reason = {'pause': 'during the Telegram pause',
              'restart': 'CaSa was restarted before it could be sent'}.get(held, 'Telegram could not be reached before')
    return f"\n\nSent late: written at {_clock(written)}, {reason}."


def _head(item, lines=2):
    """The first visible lines of a message in one line, for a note about it (an alarm: its asset and its trigger)."""
    parts = [line.strip() for line in func._strip_telegram_html(item.get('message', '')).split('\n') if line.strip()]
    signals = [number for number, line in enumerate(parts) if line.startswith('• ')]
    if parts[1:] and signals and any(line.startswith('Triggers (') for line in parts[:3]):   # several signals: name all
        end = signals[0]
        while end < len(parts) and parts[end].startswith('• '):
            end += 1
        return f"{parts[0]} – {', '.join(line[2:] for line in parts[signals[0]:end])}"[:500]
    return ' – '.join(parts[:lines])[:200]


def _plural(count, word='message'):
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _refused_text(item):
    """Note for a message of the outbox that Telegram refused (too long, a formatting it does not accept)."""
    return ("CaSa could not send this message in full: Telegram refused it.\n\n" + _head(item, 3)
            + "\n\nWhat to do: open the asset with /analyse for its figures and chart. The reason is in logfile.txt.")


def _given_up_text(lost):
    """One note for the messages of the outbox that were given up; lost: (time written, message)."""
    lines = [f"• {_head(item)} (written {datetime.fromtimestamp(written):%d/%m/%Y %H:%M})" for written, item in lost[:10]]
    more = [f"… and {len(lost) - 10} more"] if len(lost) > 10 else []
    return (f"{_plural(len(lost))} of CaSa could not be sent for more than {func.OUTBOX_DAYS} days (no connection to "
            f"Telegram, or CaSa was not running):\n\n" + '\n'.join(lines + more)
            + "\n\nThey are not sent any more. What to do: open these assets with /analyse. All of them are in "
              "logfile.txt.")


def _unreadable_text(names):
    """Note for files of the outbox that could not be read after a start (damaged, cut off)."""
    return (f"CaSa could not read {_plural(len(names))} that waited to be sent (folder {func.OUTBOX_DIR}): an alarm "
            f"from before the restart may be missing.\n\nWhat to do: look at your assets with /analyse, or wait for "
            f"the evening summary. The damaged {'file stays' if len(names) == 1 else 'files stay'} in the folder with "
            f"the ending .unreadable; you may delete {'it' if len(names) == 1 else 'them'}.")


def _chart_arrived(item):
    """The chart (file, album) is in the chat, its long text follows on its own: when that finds no connection, the next try
    sends the text alone. The outbox keeps it for the next start."""
    item['chart_sent'] = True
    func.outbox_sending(item.get('outbox'), 'chart')


async def _send_without(app, chat_id, item, text, reason, parse_mode, markup):
    """The text of a message whose chart (file, album) cannot be sent: with its buttons, the reason and the data sources."""
    line = ds.for_message(item.get('sources')) if parse_mode == 'HTML' else ''
    await _send_text(app, chat_id, f"{text}\n\n({reason})" + (f'\n\n{line}' if line else ''), parse_mode, markup,
                     silent=bool(item.get('silent')))


async def _deliver(app, chat_id, item, written=None):
    """Sends one message of the queue; an error is raised to _send_item. written: the time a kept message was
    written (a line below it says so)."""
    text = _priority_prefix(item.get('priority', 0)) + str(item.get('message', ''))
    if written:
        text += _late_note(written, item.get('held'))
    parse_mode = 'HTML' if item.get('html') else None  # analysis messages with bold/italic/monospace
    # optional buttons (e.g. "AI prompt?" after /analyse, "🤖 AI prompt" under alarms) below the message
    markup = None
    if item.get('buttons'):
        markup = InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=data) for label, data in row]
                                       for row in item['buttons']])
    if item.get('chart_sent'):   # an earlier try brought the chart, file or album
        await _send_text(app, chat_id, text, parse_mode, markup, silent=bool(item.get('silent')))
    elif item.get('text_only'):   # the error of its chart (see _deliver_again)
        what = {'album': 'pictures', 'document': 'file'}.get(item['type'], 'chart')
        await _send_without(app, chat_id, item, text, f'Telegram did not confirm the {what} of this message. You may have received it already.'
                            if isinstance(item['text_only'], TimedOut) else f'The {what} of this message could not be sent. The reason '
                            f'is in {func.LOG_FILE}.', parse_mode, markup)
    elif item.get('type') == 'image':
        # fixed file (e.g. logo in the start message) or a chart from the plots folder
        path = item.get('path') or os.path.join(item.get('output_dir', 'plots'), item.get('symbol', 'plot') + '.png')
        if not os.path.exists(path):
            if not item.get('outbox'):
                raise FileNotFoundError(f"Chart missing: {path}")
            # a message that must arrive: without its chart (CaSa stopped while it was drawn, the folder emptied)
            # the text still goes out, with its buttons
            func.log_print(f"Chart missing: {path}; the message goes out as text", 'WARN')
            await _send_without(app, chat_id, item, text, 'The chart of this message is no longer available.', parse_mode, markup)
            return
        # Telegram allows 1024 visible characters as caption (HTML tags do not count);
        # longer texts follow as a separate message, nothing is cut off.
        # The link to the explanation of the chart stands directly below it: alone, or at the end of a text that fits.
        # Below it the data sources, one a line.
        chart_help = (ds.below(func.CHART_HELP, item.get('sources'))
                      if item.get('chart_help') and parse_mode == 'HTML' else None)
        whole = f"{text}\n\n{chart_help}" if chart_help else text
        caption_fits = func.telegram_length(whole, parse_mode == 'HTML') <= 1024
        # an info without a sound on the phone, as freqtrade's "silent" messages: a signal without a
        # proven edge (docs/alerts.md) need not interrupt; alarms and everything else ring as before
        silent = bool(item.get('silent'))
        try:   # without a text no caption at all: an empty one stood as "[]" below the picture (02/01/2027)
            await _with_retry(lambda: _send_photo(
                app, path, chat_id=chat_id, caption=(whole or None) if caption_fits else chart_help, parse_mode=parse_mode,
                reply_markup=markup if caption_fits else None, disable_notification=silent))
        except BadRequest as error:
            if not ((caption_fits or chart_help) and parse_mode == 'HTML'):
                raise
            # formatting of the caption rejected: chart without caption, text follows as plain text
            func.log_print(f"Telegram HTML caption rejected ({error}), sent as plain text", 'WARN')
            await _with_retry(lambda: _send_photo(app, path, chat_id=chat_id, disable_notification=silent))
            if caption_fits:
                caption_fits, text, parse_mode = False, func._strip_telegram_html(text), None
        if not caption_fits:
            _chart_arrived(item)
            await _send_text(app, chat_id, text, parse_mode, markup, silent=silent)
    elif item.get('type') == 'album':
        await _send_album(app, chat_id, item, text, silent=bool(item.get('silent')), parse_mode=parse_mode)
    elif item.get('type') == 'document':
        await _send_document(app, chat_id, item, text, parse_mode)
    elif item.get('type') == 'text':
        await _send_text(app, chat_id, text, parse_mode, markup, silent=bool(item.get('silent')))


def _passes(error):
    """A Telegram error that says nothing against the message itself: too many requests after all waits, a server
    error, the bot blocked, the token refused. Trying again later can work. BadRequest refuses the message itself,
    and any other error is a fault of CaSa: neither gets better by waiting."""
    return isinstance(error, TelegramError) and not isinstance(error, BadRequest)


async def _telegram_answers(app):
    """After a failure: tells a message that does not get through from a missing connection."""
    try:
        await app.bot.get_me()
        return True
    except Exception:
        return False


async def _deliver_again(app, chat_id, item, written, error):
    """Telegram answers, but this message did not get through: PTB reports a picture that is too large, a server error or an
    upload that times out like a missing connection, and everything behind it would wait. One more try (not when Telegram
    refused it), then the text goes out without its picture or file. Returns the error of the picture, None when it arrived.
    When nothing helps, the message counts one more failure and goes behind the other waiting ones."""
    pauses = _network_pauses.set(())
    try:
        if not isinstance(error, BadRequest):
            try:
                await _deliver(app, chat_id, item, written)
                return None
            except Exception as again:
                error = again
        if item.get('chart_sent') or item.get('type') not in ('image', 'album', 'document'):
            raise error
        await _deliver(app, chat_id, dict(item, text_only=error), written)
        return error
    except Exception:
        item['failed'] = item.get('failed', 0) + 1
        raise
    finally:
        _network_pauses.reset(pauses)


async def _send_item(app, chat_id, item, written=None):
    """Sends one message and writes the result to the log: 'sent', 'failed' (rejected or a file missing: ERROR,
    not tried again) or 'no connection' (Telegram could not be reached: the caller keeps it, its charts stay).
    A message of the outbox is given up only when Telegram refuses the message itself or CaSa cannot build it (a
    short note then names it); with every other answer of Telegram it is kept like one without a connection."""
    kind = _message_kind(item)

    def not_arrived():   # the mark stays when a part arrived, or perhaps all of it before the last start
        if item.get('outbox') and not item.get('chart_sent') and item.get('held') != 'unsure':
            func.outbox_not_sending(item['outbox'])
        return 'no connection'
    if not item.get('chart_sent'):
        func.outbox_sending(item.get('outbox'))
    picture_error = None
    try:
        try:
            await _deliver(app, chat_id, item, written)
        except Exception as error:
            if not isinstance(error, BadRequest) and not (func.is_network_error(error) and await _telegram_answers(app)):
                raise
            picture_error = await _deliver_again(app, chat_id, item, written, error)
    except Exception as error:
        if func.is_network_error(error):
            return not_arrived()
        if item.get('outbox') and _passes(error):
            if not item.get('waits'):   # the reason once, not at every try
                item['waits'] = True
                func.log_print(f"Telegram {kind} not sent ({type(error).__name__}: {error}): it stays in the folder "
                               f"{func.OUTBOX_DIR} and is tried again\n{_first_line(item)}", 'ERROR')
            return not_arrived()
        logging.exception('Telegram message could not be sent')
        func.log_print(f"Telegram {kind} not sent: {type(error).__name__}: {error}\n{_first_line(item)}", 'ERROR')
        if item.get('outbox'):   # an alarm must not vanish without a word: its first lines as plain text
            try:
                await _send_text(app, chat_id, _refused_text(item), None)
            except Exception as note_error:
                if func.is_network_error(note_error) or _passes(note_error):
                    return not_arrived()   # kept: the whole message is tried again
                func.log_print(f"Telegram note about the refused {kind} not sent: {type(note_error).__name__}: "
                               f"{note_error}", 'ERROR')
        func.outbox_remove(item.get('outbox'))
        _delete_files(item)
        return 'failed'
    late = f" late (written {datetime.fromtimestamp(written):%d/%m %H:%M})" if written else ''
    func.outbox_remove(item.get('outbox'))   # Telegram has it: only now it leaves the outbox (first the file, then the chart)
    if picture_error:
        func.log_print(f"Telegram {kind} given up, although Telegram answers ({type(picture_error).__name__}: {picture_error}); its "
                       f"text was sent alone{late}: {_first_line(item)}", 'WARN')
    else:
        func.log_print(f"Telegram {kind} sent{late}: {_first_line(item)}")
    if item.get('confirm'):   # the main program waits for this (the evening message: its alarms are no longer new)
        _cmdq(app).put(item['confirm'])
    _delete_files(item)
    return 'sent'


def _keep(kept, item, written=None, pause=False):
    """Keeps a message that could not be sent for lack of a connection; it is tried again every
    TELEGRAM_KEEP_PAUSE seconds, the oldest first. Its charts get their own file names: the next analysis of the
    same asset writes a new chart under the old name. pause: held during the Telegram pause (/pause), sent
    when it is over."""
    number = next(_kept_numbers)
    folder = item.get('output_dir', 'plots')
    # a message of the outbox keeps the name of its chart: it is one of its own (alarm_<uuid>), and the file in the
    # outbox names it for the next start
    if item.get('delete_after_send') and not item.get('outbox'):
        names = item.get('symbols', []) if item.get('type') == 'album' else \
            [item.get('symbol', 'plot')] if item.get('type') == 'image' and not item.get('path') else []
        new_names = []
        for name in names:
            new = f"kept_{number}_{name}"
            try:
                os.replace(os.path.join(folder, name + '.png'), os.path.join(folder, new + '.png'))
            except OSError:
                new = name   # the file is missing: sending it later reports that
            new_names.append(new)
        if item.get('type') == 'album':
            item['symbols'] = new_names
        elif new_names:
            item['symbol'] = new_names[0]
    kept.append((written or item.get('written') or time.time(), item))
    if pause:
        item['held'] = 'pause'
        func.log_print(f"Telegram {_message_kind(item)} held during the pause ({len(kept)} held)\n{_first_line(item)}")
    else:
        func.log_print(f"Telegram {_message_kind(item)} not sent, no connection: kept, next try in "
                       f"{TELEGRAM_KEEP_PAUSE // 60} min ({len(kept)} kept)\n{_first_line(item)}", 'NETWORK')
    # the limit counts the other messages: those of the outbox are few (one per alarm) and end by their age
    while sum(1 for _, entry in kept if not entry.get('outbox')) > TELEGRAM_KEEP_MAX:
        _drop(kept, f"more than {TELEGRAM_KEEP_MAX} messages kept",
              next(index for index, (_, entry) in enumerate(kept) if not entry.get('outbox')))


def _drop(kept, reason, index=0):
    """Gives up a kept message (the oldest without index): ERROR in the log, its charts and its file in the outbox
    are deleted. Returns (time written, message)."""
    written, item = kept.pop(index)
    func.log_print(f"Telegram {_message_kind(item)} written at {datetime.fromtimestamp(written):%d/%m %H:%M} "
                   f"dropped ({reason}): {_first_line(item)}", 'ERROR')
    func.outbox_remove(item.get('outbox'))
    _delete_files(item)
    return written, item


def _keep_seconds(item):
    """How long a kept message is tried: a day; a message of the outbox (an alarm, a plan alert) OUTBOX_DAYS days; a loss
    limit alarm until Telegram has it (it must not count as sent before, and it does not come a second time)."""
    if item.get('outbox') and func.about_loss(item.get('about')):
        return float('inf')
    return func.OUTBOX_DAYS * 86400 if item.get('outbox') else TELEGRAM_KEEP_HOURS * 3600


def _outbox_waiting(kept, before=None):
    """At the start of the worker: the messages an earlier run of CaSa could not send (folder outbox) go out first,
    the oldest first. Returns their ids. A folder that cannot be read never stops the sending of new messages.
    before: the ids that were there when CaSa started; a newer one is no message of the last run and comes through the queue."""
    try:
        waiting, problems = func.outbox_read()
    except Exception as error:
        func.log_print(f"Folder {func.OUTBOX_DIR} not read: {type(error).__name__}: {error}", 'ERROR')
        return set()
    waiting = [item for item in waiting if before is None or item['outbox'] in before]
    for item in waiting:
        state = func.outbox_was_sending(item['outbox'])
        item['held'] = 'restart' if state is None else 'unsure'
        if state == 'chart':
            item['chart_sent'] = True
        kept.append((item['written'], item))
    if waiting:
        func.log_print(f"{_plural(len(waiting))} not sent before CaSa stopped ({func.OUTBOX_DIR}): sent now", 'WARN')
    if problems:   # said in Telegram once, and kept like an alarm: a log line alone is not enough for an alarm that is missing
        note = func.outbox_add({'type': 'text', 'message': _unreadable_text(problems), 'priority': 0, 'html': False,
                                'buttons': None})
        kept.append((time.time(), dict(note, held='note')))
    return {item['outbox'] for item in waiting}


def _is_loss(item):
    return isinstance(item, dict) and func.about_loss(item.get('about'))


def _next_kept(kept):
    """Place of the kept message to try next: one that failed although Telegram answers goes behind the others; then the loss
    limit alarms, then the oldest."""
    return min(range(len(kept)), key=lambda place: (kept[place][1].get('failed', 0), not _is_loss(kept[place][1]), place))


async def _notify_worker(app: Application) -> None:
    """Sends the messages of the main program in their order, a loss limit alarm before all others (26/12/2026). When Telegram
    cannot be reached (after the pauses of _with_retry) a message is kept and tried again every TELEGRAM_KEEP_PAUSE seconds; newer messages wait
    behind it, so the order stays. Kept messages are held in memory: a stop or restart of CaSa drops them -
    except the messages that must arrive (alarms, plan and date alerts: func.outbox_add). Those stand in the folder
    outbox until Telegram has confirmed them, are tried for OUTBOX_DAYS days and go out first after a restart.
    During the Telegram pause (/pause) every message is held and sent when the pause is over."""
    notify_q = app.bot_data['notify_q']
    chat_id = app.bot_data['chat_id']
    kept, next_try, paused = [], 0.0, False   # kept: (time written, item), the oldest first
    known = _outbox_waiting(kept, app.bot_data.get('outbox_before'))   # their ids: never a second time from the queue
    fresh = []   # taken from the queue, not tried yet
    while True:
        was_paused, paused = paused, _paused(app)
        if was_paused and not paused:
            next_try = 0.0   # the pause is over: the held messages go out now
        if not paused and app.bot_data.pop('pause_over', False):   # first the note, then the held messages
            note = {'type': 'text', 'message': _pause_over_text(len(kept)), 'silent': True}
            if await _send_item(app, chat_id, note) == 'no connection':
                func.log_print('Telegram pause over: its note not sent, no connection', 'NETWORK')
        try:
            while None not in fresh:   # None: CaSa stops, nothing comes behind it
                item = notify_q.get_nowait()
                if item is None or isinstance(item, dict) and item.get('outbox') not in known:   # known: read from the outbox at the start
                    fresh.append(item)
        except Empty:
            pass
        loss = not paused and any(map(_is_loss, fresh))   # a new loss limit alarm does not wait behind what is kept
        if paused or (kept and time.monotonic() < next_try):   # held, or older messages first: these wait behind them
            for item in [item for item in fresh if item is not None and not (loss and _is_loss(item))]:
                fresh.remove(item)
                _keep(kept, item, pause=paused)
        if kept and not paused and not loss and time.monotonic() >= next_try:
            lost = []   # messages of the outbox that are given up: one note names them, itself kept in the outbox
            while kept and time.time() - kept[0][0] > _keep_seconds(kept[0][1]):
                if kept[0][1].get('outbox'):
                    lost.append(_drop(kept, f"not sent for {func.OUTBOX_DAYS} days"))
                else:
                    _drop(kept, f"no connection for {TELEGRAM_KEEP_HOURS} hours")
            if lost:
                note = func.outbox_add({'type': 'text', 'message': _given_up_text(lost), 'priority': 0, 'html': False,
                                        'buttons': None})
                kept.insert(0, (time.time(), dict(note, held='note')))
            if kept:
                place = _next_kept(kept)
                written, item = kept[place]
                pauses = _network_pauses.set(())   # one try: a kept message is tried again later anyway
                try:   # a note of this worker is new, not late
                    result = await _send_item(app, chat_id, item, None if item.get('held') == 'note' else written)
                finally:
                    _network_pauses.reset(pauses)
                if result == 'no connection':
                    next_try = time.monotonic() + TELEGRAM_KEEP_PAUSE
                else:
                    kept.pop(place)
                    if not kept and item.get('held') != 'note':
                        func.log_print({'pause': 'Telegram pause over: all held messages sent',
                                        'restart': 'All messages of the last run sent',
                                        'unsure': 'All messages of the last run sent'}.get(
                                            item.get('held'), 'Telegram can be reached again: all kept messages sent'))
            continue
        if not fresh:
            await asyncio.sleep(0.2)
            continue
        item = fresh.pop(next((place for place, item in enumerate(fresh) if _is_loss(item)), 0))
        if item is None:
            index = 0
            while index < len(kept):   # what is in the outbox stays there and goes out after the next start
                if kept[index][1].get('outbox'):
                    index += 1
                else:
                    _drop(kept, 'CaSa stops', index)
            if kept:
                func.log_print(f"{_plural(len(kept))} not sent yet: kept in the folder {func.OUTBOX_DIR}, sent after "
                               f"the next start", 'WARN')
            # stop() alone does not end run_polling().
            while not app.running:
                await asyncio.sleep(0.1)
            app.stop_running()
            return
        if await _send_item(app, chat_id, item) == 'no connection':
            _keep(kept, item)
            next_try = time.monotonic() + TELEGRAM_KEEP_PAUSE
        await asyncio.sleep(0)


# ────────────────────────────────────────────────
# Commands -> command_queue
# ────────────────────────────────────────────────
def _cmdq(app: Application) -> Queue:
    return app.bot_data["command_q"]  # type: ignore[return-value]


# Telegram HTML: commands as plain text are tappable, examples in monospace.
_DOCS_URL = func.GLOSSARY_URL.rpartition('/')[0]
HELP_TEXT = (   # short on purpose (the user, 25/12/2026): every command with its examples is in docs/commands.md
    "<b>CaSa – quick help</b>\n"
    "New here? /demo shows a sample alert.\n"
    "\n"
    "<b>Analysis</b>\n"
    "/analyse – check one of your assets now. Below the answer, 🤖 Guide gives you an AI assessment.\n"
    "/screening – all your assets: first the Watchlist, then the others.\n"
    "\n"
    "<b>Notifications</b>\n"
    "/notifications – what CaSa watches for you: your watchlist, signals, buy and sell plans, dates and reports.\n"
    "/new_asset – add a stock, ETF, commodity or coin.\n"
    "\n"
    "<b>Portfolio</b>\n"
    "/portfolio – your profit and loss, your transactions and your strategy.\n"
    "\n"
    "<b>Settings</b>\n"
    "/settings – status, update, restart, pause, privacy and dark pictures.\n"
    "\n"
    "<b>Something does not work?</b>\n"
    "/status checks CaSa, /report helps you to report a problem.\n"
    "\n"
    "<b>Read more</b>\n"
    f'<a href="{_DOCS_URL}/commands.md">All commands with examples</a>\n'
    f'<a href="{_DOCS_URL}/alerts.md">Understanding alerts and charts</a>\n'
    f'<a href="{func.GLOSSARY_URL}">Glossary: every figure explained</a>'
)


async def _cb_logfile(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "📄 Show log file" below /status: a question, then the bot sends logfile.txt itself (also while the main program is busy);
    # "🗑 Clear log file": first a question (it cannot be undone), then logfile.txt and logfile.old.txt are emptied
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    action = query.data.partition('|')[2]
    if action == 'clear':
        size = sum(os.path.getsize(name) for name in (func.LOG_FILE, func.LOG_OLD_FILE) if os.path.exists(name))
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('Yes, clear', callback_data='logfile|clearok'),
                                          InlineKeyboardButton('Cancel', callback_data='logfile|clearno')]])
        await query.message.reply_text(f"Clear the log file ({size / 1024:,.0f} KB with its older part)? This cannot "
                                       f"be undone; /status then counts errors from now on. To keep a copy, tap "
                                       f"📄 Show log file first.", reply_markup=keyboard)
        return
    if action == 'sendno':
        await query.edit_message_text('Log file not sent.')
        return
    if action == 'clearno':
        await query.edit_message_text('Log file kept.')
        return
    if action == 'clearok':
        try:
            func.clear_log()
        except OSError as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nLog file not cleared.')
            return
        await query.edit_message_text('Log file cleared. /status counts errors from now on.')
        return
    if not os.path.exists(func.LOG_FILE):
        await query.message.reply_text('No log file yet.')
        return
    size = os.path.getsize(func.LOG_FILE) / 1024
    if action != 'sendok':   # asked first (the user, 26/12/2026): once it is in the chat, Telegram has the file
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('Yes, send', callback_data='logfile|sendok'),
                                          InlineKeyboardButton('✖ Cancel', callback_data='logfile|sendno')]])
        await query.message.reply_text(f'Send the log file ({size:,.0f} KB) to this chat?\nIt can hold personal data: your assets, holdings and '
                                       'amounts. It is then also stored at Telegram.\nTo report a problem, use the file of /report: keys and '
                                       'amounts are replaced there, the names of your assets are not.', reply_markup=keyboard)
        return
    await query.edit_message_text('Sending the log file …')
    with open(func.LOG_FILE, 'rb') as file:
        await query.message.reply_document(file, filename=os.path.basename(func.LOG_FILE),
                                           caption=f'Log file ({size:,.0f} KB), for your own look.')


async def _cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT, parse_mode="HTML", link_preview_options=LinkPreviewOptions(is_disabled=True))


async def _cmd_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /update: look for a newer CaSa release on GitHub now; the answer with the button comes from the main program
    app = context.application
    if not _authorized(update, app.bot_data["chat_id"]):
        return
    _cmdq(app).put({'cmd': 'check_update'})
    await update.message.reply_text('Looking for a new CaSa version on GitHub …')


async def _cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = context.application
    if not _authorized(update, app.bot_data["chat_id"]):  # type: ignore[index]
        return

    # The bot answers at once; the details (checks, analyses, problems) come from the main program,
    # during a running analysis only after it.
    _cmdq(app).put({'cmd': 'status'})
    await update.message.reply_text(f"Bot running ({datetime.now():%d/%m/%Y %H:%M}). "
                                    "Status of the main program follows (after a running analysis).")


async def _cmd_portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /portfolio: one menu for everything about the own positions (the user, 22/12/2026)
    if not _authorized(update, context.application.bot_data["chat_id"]):
        return
    await _reply_menu(update, PORTFOLIO_MENU_TITLE, _PORTFOLIO_MENU, 'pf')


async def _cb_portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # a button of /portfolio; "History by asset" below the transactions: the choice of the asset
    query = update.callback_query
    if query.data == 'pf|asset':
        await query.answer()
        if not _authorized(update, context.application.bot_data['chat_id']):
            return
        await query.edit_message_reply_markup(reply_markup=None)
        await _reply_traded_buttons(query.message, 'Transactions of which asset?')
        return
    await _run_menu_choice(update, context, 'Portfolio', _PORTFOLIO_MENU)


async def _cmd_overview(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /overview (Portfolio -> Profit and loss): daily P&L table and 13-week chart now instead of only with the evening
    # summary
    if not _authorized(update, context.application.bot_data["chat_id"]):
        return
    # "Creating ..." only when there is something to create (the user, 25/12/2026: a new user got no answer at all)
    try:
        rows = cl.read_transactions(_TRANSACTIONS_PATH)
    except (OSError, ValueError) as error:
        await _reply_transactions_problem(update.message, error, 'Profit and loss cannot be shown')
        return
    if not cl.has_trades(rows):
        await update.message.reply_text(cl.NO_TRANSACTIONS, reply_markup=_rows_markup(cl.NO_TRANSACTIONS_BUTTONS))
        return
    if not os.path.exists(cl.DAILY_RESULTS_FILE):
        await update.message.reply_text(cl.no_daily_results(), reply_markup=InlineKeyboardMarkup([[_BACK_PORTFOLIO]]))
        return
    _cmdq(context.application).put({'cmd': 'portfolio'})
    await update.message.reply_text('Creating your profit and loss table and chart … (a few seconds, longer while an analysis is running)')


async def _cmd_screening(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /screening: all assets of the list, first the Watchlist, then the others; it starts no analysis
    if not _authorized(update, context.application.bot_data["chat_id"]):
        return
    # "Creating ..." only when there is something to create, as in /overview; a file that cannot be read: the main program answers
    try:
        listed = cl.read_assets()
    except (OSError, ValueError, configparser.Error):
        listed = True
    if not listed:
        await update.message.reply_text(cl.NOT_WATCHED, reply_markup=_rows_markup(cl.NOT_WATCHED_BUTTONS))
        return
    if not os.path.exists(cl.DAILY_RESULTS_FILE):
        await update.message.reply_text(cl.no_screening())
        return
    _cmdq(context.application).put({'cmd': 'screening'})
    # the time: about 2 seconds in the log of a Raspberry Pi 5 (25/12/2026); a command waits for a running analysis
    await update.message.reply_text('Creating the table of the last screening … (a few seconds, longer while an analysis is running)')


async def _cmd_check(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    # Without arguments: show the assets from assets.ini as buttons, tapping starts the analysis.
    if not context.args:
        await _reply_asset_buttons(update, 'check', 'Which daily analysis (without alarm)?')
        return
    try:
        asset_type, symbol, name, _ = _find_asset(*_split_type(list(context.args)))
    except (OSError, ValueError, configparser.Error) as error:
        # unknown asset: offer the assets as buttons instead of only the format
        await _reply_asset_buttons(update, 'check', f'{_safe(error)}\nWhich daily analysis (without alarm)?')
        return
    # The main program does the calculation.
    _cmdq(app).put({'cmd': 'check', 'symbol': symbol, 'type': asset_type})
    await update.message.reply_text(_queued_reply('check', name, asset_type, symbol))


def _by_name(entries):
    """Assets in the order of their names (small and capital letters alike) for the lists of buttons: assets.ini
    keeps its own order."""
    return dict(sorted(entries.items(), key=lambda item: item[1].casefold()))


async def _reply_asset_buttons(update, cmd, question):
    # Assets from assets.ini as buttons; callback_data = "<cmd>|<type>|<symbol>" (for /analyse and /ai)
    try:
        entries = cl.read_assets()
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'Error: {_safe(error)}')
        return
    buttons = [InlineKeyboardButton(('🪙 ' if asset_type == 'crypto' else '📈 ') + name,
                                    callback_data=f'{cmd}|{asset_type}|{symbol}')
               for (asset_type, symbol), name in _by_name(entries).items()]
    keyboard = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]  # 2 buttons per row
    await update.message.reply_text(question, reply_markup=InlineKeyboardMarkup(keyboard + [_CLOSE_ROW]))


# the time: 1.4 to 9.3 seconds on a PC (27/12/2026, four assets, twice); the Strategy Guide needs about 4 seconds per asset on a Raspberry Pi 5
_ONE_BY_ONE = '\nSeveral requests are answered one after the other: the next one starts when the one before is done.'
_BUTTON_REPLIES = {'check': 'Daily analysis for {name} queued (without alarm). It takes a few seconds, longer while an analysis is running.',
                   'ai': 'Creating the Guide file for {name} … (a few seconds, longer while an analysis is running)',
                   'ai_decision': '🤖 Guide for {name}: Claude checks news, market and trend and suggests a plan '
                                  'when there is a sensible level to watch … (about 1 minute)' + _ONE_BY_ONE,
                   'ai_plan': '🤖 Plan for {name}: Claude checks news, market and trend … (about 1 minute)' + _ONE_BY_ONE}


def _queued_reply(cmd, name, asset_type, symbol):
    """The reply to a started job. /analyse and the Guide file: with a note when the investment risk of the asset is not in the
    file of the night job yet (a new asset, the first day), because the answer then takes longer (the user,
    21/12/2026)."""
    text = _BUTTON_REPLIES[cmd].format(name=name)
    if cmd in ('check', 'ai') and not func.risk_is_stored(asset_type, symbol):
        text += '\n' + func.RISK_WAIT_NOTE
    return text


_AI_QUESTIONS = {'ai': 'Guide (File) for which asset?', 'ai_decision': 'Guide for which asset?',
                 'ai_plan': 'Plan for which asset?'}
# The answer language, asked before each Guide (the user's wish of 13/12/2026); the request stays English, the
# main program adds one line at its end (main.guide_request). Button: "aiy|<f: file, a: API>|<language>|<type>|<symbol>".
# The button is also the "Yes" to the notice about AI (func.ai_notice); "ail|" is the button of older messages, it shows the notice first.
_GUIDE_LANGUAGES = {'en': 'English', 'de': 'German'}
_YES = {'en': 'Yes, in English', 'de': 'Yes, in German'}
_LANGUAGE_CMDS = {'f': 'ai', 'a': 'ai_decision'}


def _language_question(cmd, asset_type, symbol, name, origin=None):
    """The question before a Guide: the notice about AI, with the language of the answer on the buttons. Returns (text as HTML, buttons).
    origin: the number of the plan alert whose Guide button was tapped (func.ai_buttons) - the Guide then knows
    which alert it belongs to, also when a later alert came. Left out when the button data would get too long."""
    code = 'f' if cmd == 'ai' else 'a'
    tail = f'|{int(origin)}' if origin else ''
    if len(f'aiy|{code}|de|{asset_type}|{symbol}{tail}'.encode()) > 64:   # Telegram's limit for button data
        tail = ''
    buttons = [[InlineKeyboardButton(label, callback_data=f'aiy|{code}|{language}|{asset_type}|{symbol}{tail}')
                for language, label in _YES.items()], [InlineKeyboardButton('✖ No, cancel', callback_data='nav|close')]]
    return (f"🤖 {'Guide (File)' if cmd == 'ai' else 'Guide (API)'} for {html.escape(name)}\n\n{_no_rules_note()}{func.ai_notice(api=cmd != 'ai')}",
            InlineKeyboardMarkup(buttons))


_QUESTION_FORM = {'parse_mode': 'HTML', 'link_preview_options': LinkPreviewOptions(is_disabled=True)}


def _claude_key_set():
    # The Claude API runs in the main program; the bot only checks that a key is there
    cfg = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
    cfg.read('config.ini', encoding='utf-8-sig')
    return bool(cfg.get('anthropic', 'api_key', fallback='').strip())


def _free_guide(asset_type, symbol):
    """The button below "No Claude API key": the Guide as a file for an AI app, which needs none."""
    return InlineKeyboardMarkup([[InlineKeyboardButton('🤖 Guide (File)', callback_data=f'ai|{asset_type}|{symbol}')]])


async def _cb_assets(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Tap on a button from /analyse or /ai
    query = update.callback_query
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        await query.answer()
        return
    await query.answer()
    cmd, asset_type, symbol = query.data.split('|', 2)
    if cmd in ('ai_decision', 'ai_plan') and not _claude_key_set():
        await query.edit_message_text(func.CLAUDE_NO_KEY, reply_markup=_free_guide(asset_type, symbol))
        return
    try:
        name = _asset_name(symbol, asset_type)  # assets.ini may have changed in the meantime
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}')
        return
    if cmd in ('ai', 'ai_decision', 'ai_plan'):   # a Guide: the language of the answer first
        text, markup = _language_question(cmd, asset_type, symbol, name)
        await query.edit_message_text(text, reply_markup=markup, **_QUESTION_FORM)
        return
    _cmdq(app).put({'cmd': cmd, 'symbol': symbol, 'type': asset_type})
    # Remove the buttons so that nothing is started twice by accident
    await query.edit_message_text(_queued_reply(cmd, name, asset_type, symbol))


# aipbtn: the Plan (API) button of messages before the Guide included the plan - now the same as the Guide
_AI_BUTTONS = {'aibtn': 'ai', 'aidbtn': 'ai_decision', 'aipbtn': 'ai_decision'}


async def _cb_ai_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "🤖 Guide (File)", "🤖 Guide (API)" below an alarm or info: the alarm message itself stays unchanged
    query = update.callback_query
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        await query.answer()
        return
    button, asset_type, symbol = query.data.split('|', 2)
    symbol, _, origin = symbol.partition('|')   # a plan alert: its number (func.ai_buttons)
    cmd = _AI_BUTTONS[button]
    if cmd != 'ai' and not _claude_key_set():   # key removed since the alarm was sent
        await query.answer(func.CLAUDE_NO_KEY[:200], show_alert=True)
        return
    try:
        name = _asset_name(symbol, asset_type)
    except (OSError, ValueError, configparser.Error) as error:
        await query.answer(f'Error: {_safe(error)}'[:200], show_alert=True)
        return
    await query.answer()
    text, markup = _language_question(cmd, asset_type, symbol, name,   # the alarm message stays as it is
                                      int(origin) if origin.isdigit() else None)
    await query.message.reply_text(text, reply_markup=markup, **_QUESTION_FORM)


async def _cb_chart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "Yearly chart" and "Hourly chart" below /analyse (main.year_chart, main.hour_chart); no message, only a short
    # note on the button
    query = update.callback_query
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        await query.answer()
        return
    kind, asset_type, symbol = query.data.split('|', 2)
    _cmdq(app).put({'cmd': f'{kind}_chart', 'symbol': symbol, 'type': asset_type})
    await query.answer(f"The {'yearly' if kind == 'year' else 'hourly'} chart follows in a few seconds")


async def _cb_ai_language(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # The language of a Guide answer was chosen: the request goes to the main program. The question loses its
    # buttons, so a second tap starts nothing (the Guide (API) costs money).
    query = update.callback_query
    app = context.application
    await query.answer()
    if not _authorized(update, app.bot_data['chat_id']):
        return
    button, code, language, asset_type, symbol = query.data.split('|', 4)
    symbol, _, origin = symbol.partition('|')   # the time of the message the Guide was asked from (optional)
    cmd = _LANGUAGE_CMDS[code]
    if cmd != 'ai' and not _claude_key_set():   # key removed in the meantime
        await query.edit_message_text(func.CLAUDE_NO_KEY, reply_markup=_free_guide(asset_type, symbol))
        return
    try:
        name = _asset_name(symbol, asset_type)
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}')
        return
    if button == 'ail' or language not in _GUIDE_LANGUAGES:   # a button from before the notice (or for French): the notice first
        text, markup = _language_question(cmd, asset_type, symbol, name, int(origin) if origin.isdigit() else None)
        await query.edit_message_text(text, reply_markup=markup, **_QUESTION_FORM)
        return
    command = {'cmd': cmd, 'symbol': symbol, 'type': asset_type, 'language': language}
    if origin.isdigit():
        command['origin'] = int(origin)
    if cmd != 'ai':   # the paid Guide: the time of the tap, so that a double tap is not answered twice (main.py)
        command['asked'] = time.time()
    _cmdq(app).put(command)
    await query.edit_message_text(f"{_BUTTON_REPLIES[cmd].format(name=name)}\n"
                                  f"Language of the answer: {_GUIDE_LANGUAGES.get(language, language)}")


async def _cb_noai(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "No" on the AI question after /analyse in messages from before 0.1.12: only remove the buttons
    query = update.callback_query
    await query.answer()
    if _authorized(update, context.application.bot_data['chat_id']):
        await query.edit_message_text('No Guide file.')


async def _run_ai(update: Update, context: ContextTypes.DEFAULT_TYPE, cmd) -> None:
    # /ai_prompt (cmd 'ai'): prompt as a file, no API; /ai_api_guide and /ai_api_plan: answer from the Claude API
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    if cmd != 'ai' and not _claude_key_set():
        try:   # the way without a key: for this asset, or the choice of one
            asset_type, symbol, _, _ = _find_asset(*_split_type(list(context.args or [])))
        except (OSError, ValueError, IndexError, configparser.Error):
            await _reply_asset_buttons(update, 'ai', f"{func.CLAUDE_NO_KEY}\n\n{_AI_QUESTIONS['ai']}")
            return
        await update.message.reply_text(func.CLAUDE_NO_KEY, reply_markup=_free_guide(asset_type, symbol))
        return
    if not context.args:
        await _reply_asset_buttons(update, cmd, _AI_QUESTIONS[cmd])
        return
    try:
        # The type may be omitted: it is looked up in assets.ini
        asset_type, symbol, name, _ = _find_asset(*_split_type(list(context.args)))
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_asset_buttons(update, cmd, f'{_safe(error)}\n{_AI_QUESTIONS[cmd]}')
        return
    text, markup = _language_question(cmd, asset_type, symbol, name)   # the notice and the language of the answer first
    await update.message.reply_text(text, reply_markup=markup, **_QUESTION_FORM)


async def _cmd_ai(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _run_ai(update, context, 'ai')


async def _cmd_ai_decision(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _run_ai(update, context, 'ai_decision')


async def _cmd_ai_plan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /ai_api_plan: the Guide now includes the plan (when there is a sensible level to watch)
    await _run_ai(update, context, 'ai_decision')


async def _cb_ai_plan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "✅ Save as plan" and "📅 Save dates" below a Guide answer (and "Discard" of older messages): the main
    # program keeps the proposal.
    # Not tapping has the same effect as discarding: nothing is saved.
    query = update.callback_query
    app = context.application
    await query.answer()
    if not _authorized(update, app.bot_data['chat_id']):
        return
    action, _, key = query.data.partition('|')
    prefix = action[:-2]   # 'aiplan' (Save as plan) or 'aiev' (Save dates)
    _cmdq(app).put({'cmd': 'ai_plan_save' if prefix == 'aiplan' else 'ai_events_save', 'key': key,
                    'save': action.endswith('ok')})
    # only the tapped save row disappears (no second tap); the other buttons stay usable
    markup = getattr(query.message, 'reply_markup', None) if getattr(query, 'message', None) else None
    rows = [list(row) for row in (markup.inline_keyboard if markup else [])
            if not any(str(button.callback_data).startswith(prefix) for button in row)]
    await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(rows) if rows else None)


_PATTERN_PREFIXES = ('pat|', 'patm|', 'patx|', 'patr|', 'patok|')   # the pattern buttons' callback data


async def _cb_pattern(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The pattern buttons below a chart (cl.pattern_buttons, helptrainingpattern = yes): a verdict on CaSa's pattern
    (pat|id|c/b/w) or, below a chart without one, "There is a pattern" (patm) with the six patterns to choose
    (pat|id|dt ...) and Cancel (patx), or "No pattern" (pat|id|n). The chart is kept with the answer in the folder
    pattern_labels, and the pattern rows become one button "Revise: <answer>" (patr: takes the answer back and shows
    the choices again); the other buttons stay. patok: an answer that could not be saved (no action)."""
    query = update.callback_query
    if not _authorized(update, context.application.bot_data['chat_id']):
        await query.answer()
        return
    if query.data.startswith('patok|'):
        await query.answer('Saved in the folder pattern_labels.')
        return
    action, pattern_id, code = (query.data.split('|') + ['', ''])[:3]
    markup = getattr(query.message, 'reply_markup', None) if getattr(query, 'message', None) else None
    rows = [list(row) for row in (markup.inline_keyboard if markup else [])
            if not any(str(button.callback_data).startswith(_PATTERN_PREFIXES) for button in row)]
    if action in ('patm', 'patx'):   # "There is a pattern": which one? Cancel: the one button again
        await query.answer()
        if not re.fullmatch(r'[0-9a-f]{12}', pattern_id):
            return
        new = cl.missed_pattern_rows(pattern_id) if action == 'patm' else cl.no_pattern_row(pattern_id)
        rows += [[InlineKeyboardButton(label, callback_data=data) for label, data in row] for row in new]
        await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(rows))
        return
    if action == 'patr':   # "Revise: ...": the answer is taken back, the buttons to answer again
        try:
            new = cl.revise_pattern_label(pattern_id)
        except (OSError, ValueError, KeyError) as error:
            func.log_print(f"Pattern answer not taken back: {error}", 'WARN')
            await query.answer(f'Not taken back: {_safe(error)}'[:200], show_alert=True)
            return
        if new is None:
            await query.answer('Nothing to revise: the answer is no longer in the folder pattern_labels.')
            return
        await query.answer('Answer taken back: choose again.')
        rows += [[InlineKeyboardButton(label, callback_data=data) for label, data in row] for row in new]
        await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(rows))
        return
    try:
        saved = cl.save_pattern_label(pattern_id, code)
    except (OSError, ValueError, KeyError) as error:
        func.log_print(f"Pattern verdict not saved: {error}", 'WARN')
        await query.answer(f'Not saved: {_safe(error)}'[:200], show_alert=True)
        return
    await query.answer(f'Saved: {saved}.' if saved else 'Not saved: answered already or older than 30 days.')
    rows.append([InlineKeyboardButton(f'Revise: {saved}', callback_data=f'patr|{pattern_id}') if saved else
                 InlineKeyboardButton('Answered already or older than 30 days', callback_data='patok|')])
    await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(rows))


BUTTON_HALF = 18   # so many characters of one of two buttons in a row are readable on a phone 375 pixels wide
BUTTON_ROW = 38    # the same for a button alone in its row


def _half_button(name, end=''):
    """Text of one of two buttons in a row: a long name is shortened, so that the end (the state, the %) stays readable."""
    room = BUTTON_HALF - len(end)
    return (name if len(name) <= room else name[:room - 1].rstrip() + '…') + end


def _alarm_keyboard():
    # All assets from assets.ini with their current alarm state; tapping toggles. Only on/off: the target weights
    # are shown and set in /strategy (clearer, the names stay readable on the phone)
    entries = cl.read_assets()
    active = cl.read_assets(alarm_only=True)
    buttons = [InlineKeyboardButton(_half_button(name, ': on' if key in active else ': off'),
                                    callback_data=f'alarm|{key[0]}|{key[1]}')
               for key, name in _by_name(entries).items()]
    rows = [[InlineKeyboardButton('➕ New asset', callback_data='ast|new'), InlineKeyboardButton('🗑 Remove asset', callback_data='ast|rm')]]   # first: in reach with many assets
    rows += [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
    rows.append([_BACK_ALERTS])
    return InlineKeyboardMarkup(rows), len(active)


# ── /new_asset: kind -> symbol (checked: do prices come?) -> name -> alarm analysis on or off -> assets.ini ──
_ASSET_CANCEL = [InlineKeyboardButton('✖ Cancel', callback_data='ast|cancel')]
_ASSET_STEP = [InlineKeyboardButton('⬅ Back', callback_data='ast|back'), _ASSET_CANCEL[0]]   # back: the kind again
_ASSET_WORDS = {'stock': 'stocks', 'stocks': 'stocks', 'aktie': 'stocks', 'etf': 'etf', 'commodity': 'commodities',
                'commodities': 'commodities', 'rohstoff': 'commodities', 'crypto': 'crypto', 'krypto': 'crypto'}
_ASSET_SYMBOL_HELP = {
    'crypto': 'Send the CoinGecko id of the coin in small letters, e.g. cardano or avalanche-2 (it is the last '
              'part of the address of its page on coingecko.com).',
    'stock': 'Send the Yahoo Finance symbol, e.g. NVDA, RHM.DE or BA.L. Take the exchange you trade on: the '
             'ending says which one (.DE Xetra, .L London, none = USA).'}


def _asset_kind_keyboard():
    kinds = [InlineKeyboardButton(word, callback_data=f'ast|kind|{section}') for section, word in cl.ASSET_KINDS.items()]
    return InlineKeyboardMarkup([kinds[:2], kinds[2:], _ASSET_CANCEL])


def _asset_start(context, section):
    for other in ('event', 'plan', 'trade', 'strategy'):   # one guided input at a time
        context.user_data.pop(other, None)
    context.user_data['asset'] = {'section': section, 'step': 'symbol'}
    return context.user_data['asset']


async def _asset_ask_symbol(message, context, section):
    _asset_start(context, section)
    await message.reply_text(f"New {cl.ASSET_KINDS[section].lower()}. "
                             + _ASSET_SYMBOL_HELP['crypto' if section == 'crypto' else 'stock'],
                             reply_markup=InlineKeyboardMarkup([_ASSET_STEP]))


# ── /new_asset with several symbols (25/12/2026): all are checked first, then one question for all of them ──
ASSETS_AT_ONCE = 10   # each symbol costs a few requests to Yahoo or CoinGecko


def _symbols(text):
    """The words of a list of symbols, without repeats: "NVDA, TSM SAP.DE" -> ['NVDA', 'TSM', 'SAP.DE']."""
    return list({word.lower(): word for word in re.split(r'[\s,;]+', text or '') if word}.values())


async def _asset_look(section, text, own_name=''):
    """One typed symbol: {'section', 'symbol', 'name', 'price', 'currency'}. section None: Yahoo says whether it is a
    stock or an ETF (a commodity needs the word: Yahoo has no kind for it). ValueError with a text for the user when it is listed, no symbol or without a
    price. own_name: a typed name instead of the one Yahoo gives."""
    asset_type = 'crypto' if section == 'crypto' else 'stock'
    symbol = cl.asset_symbol(section or 'stocks', text)
    if any(key[1] == symbol.lower() for key in cl.read_assets()):
        raise ValueError(f'{symbol} is already one of your assets.')
    try:
        found = await asyncio.to_thread(func.asset_lookup, asset_type, symbol)
        try:   # the typed name without the signs of the file; nothing left: the name Yahoo gives
            name = cl.asset_name(own_name)
        except ValueError:
            name = cl.asset_name(found['name'])
    except Exception as error:   # no prices: a typing mistake would only show at night as a failed analysis
        func.log_print(f"New asset: no price for {symbol} ({type(error).__name__})", 'WARN')
        source = 'CoinGecko' if asset_type == 'crypto' else 'Yahoo Finance'
        raise ValueError(f'{source} gives no price for {symbol}, so it is not saved.') from None
    section = section or found.get('section')
    if not section:
        raise ValueError(f'{symbol} is no stock or ETF at Yahoo Finance, so it is not saved. '
                         f'A coin: /new_asset crypto <its CoinGecko id>.')
    return {'section': section, 'symbol': symbol, 'name': name, 'price': found['price'], 'currency': found['currency']}


def _on_after(found):
    """How many assets would be on with the new ones, against the recommended number: one line per type."""
    active, lines = cl.read_assets(alarm_only=True), []
    for asset_type, word, limit in (('stock', 'stocks, ETFs and commodities', f'{cl.MAX_STOCKS}'),
                                    ('crypto', 'cryptos', f'{cl.MAX_CRYPTO} ({cl.MAX_CRYPTO_WITH_KEY} with a '
                                                          f'CoinGecko key)')):
        new = sum(1 for asset in found if (asset['section'] == 'crypto') == (asset_type == 'crypto'))
        if new:
            now = sum(1 for key in active if key[0] == asset_type)
            mark = '⚠ ' if now + new > (cl.MAX_STOCKS if asset_type == 'stock' else cl.MAX_CRYPTO) else ''
            lines.append(f'{mark}On now: {now} {word}, with these {now + new}. Recommended: at most {limit}.')
    return '\n'.join(lines)


async def _assets_check(message, context, section, words):
    """Several symbols: each is checked, then one list with what was found and one question for all."""
    if len(words) > ASSETS_AT_ONCE:
        context.user_data.pop('asset', None)
        await message.reply_text(f'At most {ASSETS_AT_ONCE} symbols at once, these are {len(words)}. Nothing was '
                                 f'checked or saved. Send them in smaller groups.')
        return
    asset = _asset_start(context, section)
    asset['step'] = 'checking'
    await message.reply_text(f'Checking {len(words)} symbols …')
    found, left_out = [], []
    for word in words:
        try:
            found.append(await _asset_look(section, word))
        except (OSError, ValueError, configparser.Error) as error:   # one symbol never stops the others
            left_out.append(f'✖ {word[:20]}: {_safe(error)}')
    if context.user_data.get('asset') is not asset:   # cancelled or another input started meanwhile
        return
    if not found:   # the next message is the next try, as with one symbol
        asset['step'] = 'symbol'
        await message.reply_text('\n'.join(['None of them can be added.', *left_out, '',
                                            _ASSET_SYMBOL_HELP['crypto' if section == 'crypto' else 'stock']]),
                                 reply_markup=InlineKeyboardMarkup([_ASSET_STEP]))
        return
    asset.update(step='several', found=found)
    lines = [f"✔ {item['symbol']}: {item['name']}, {cl.ASSET_KINDS[item['section']]}, {func.format_euro(item['price'])}"
             + (f" (traded in {item['currency']})" if item['currency'] not in ('', 'EUR') else '') for item in found]
    count = f"{len(found)} asset{'s' if len(found) > 1 else ''}"
    await message.reply_text(
        '\n'.join(['Found:', *lines, *(['', 'Left out:', *left_out] if left_out else []), '', _on_after(found), '',
                   f'Save {count} with the alarm analysis on (CaSa watches them and sends alarms) or off (only '
                   f'/analyse and the Guide)?']),
        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton('✔ Save all: on', callback_data='ast|all|on'),
                                            InlineKeyboardButton('✔ Save all: off', callback_data='ast|all|off')],
                                           _ASSET_CANCEL]))


# ── Remove an asset (/notifications -> Watchlist -> Remove asset): choose, read what stays, confirm ──
def _remove_keyboard():
    """All assets as buttons; a symbol too long for a button (Telegram: 64 bytes) can only be removed in the file."""
    buttons = [InlineKeyboardButton(_half_button(name), callback_data=f'ast|rm|{key[0]}|{key[1]}')
               for key, name in _by_name(cl.read_assets()).items() if len(f'ast|rmok|{key[0]}|{key[1]}'.encode()) <= 64]
    return InlineKeyboardMarkup([buttons[i:i + 2] for i in range(0, len(buttons), 2)]
                                + [[InlineKeyboardButton('⬅ Back', callback_data='ast|list'), *_CLOSE_ROW]])


def _asset_entries(symbol, asset_type):
    """What other files still hold about an asset that is removed: [(what, where it is deleted)]."""
    found, plans, events = [], [], []
    if any(plan['symbol'] == symbol and plan['type'] == asset_type and not plan.get('done')
           for plan in cl.read_plans(problems=plans)):
        found.append(('a plan', '/plan_alert'))
    dates = sum(1 for event in cl.read_events(problems=events) if event['symbol'] == symbol and event['type'] == asset_type)
    if dates:
        found.append((f"{dates} date{'s' if dates > 1 else ''}", '/event_alert'))
    if (asset_type, symbol) in cl.read_targets():
        found.append(('a target weight', '/strategy'))
    return found


def _remove_question(asset_type, symbol):
    """Text and buttons before an asset is removed. ValueError when it cannot be: not listed, or still held (its
    loss limit would no longer be checked)."""
    assets = cl.read_assets()
    if (asset_type, symbol) not in assets:
        raise ValueError(f'{symbol} is not in assets.ini.')
    name = assets[(asset_type, symbol)]
    if (asset_type, symbol) in cl.held_assets(cl.read_transactions()):
        raise ValueError(f'You still hold {name}. Without its line in assets.ini CaSa would no longer check your loss '
                         f'limit for it.\nWhat to do: record the sale first with /record. To get no more alarms, '
                         f'switch it off in the list.')
    if len(f'ast|rmok|{asset_type}|{symbol}'.encode()) > 64:   # Telegram takes no longer button data
        raise ValueError(f'The symbol of {name} is too long for a button: remove its line in assets.ini.')
    entries = _asset_entries(symbol, asset_type)
    text = (f"Remove {name} ({symbol.upper() if asset_type == 'stock' else symbol}) from your assets?\n"
            f"CaSa no longer analyses it, and the Guide no longer answers for it. Your recorded transactions, "
            f"your results and the alarm journal stay.")
    try:
        waiting = cl.journal_waiting(asset_type, symbol)
    except (OSError, ValueError):   # a damaged journal is no reason to keep the asset
        waiting = 0
    if waiting:
        text += (f"\n\n{waiting} {'alarms' if waiting > 1 else 'alarm'} in the alarm journal still "
                 f"{'wait for their' if waiting > 1 else 'waits for its'} {max(cl.JOURNAL_HORIZONS)}-day result. "
                 f"CaSa cannot fill it in while the asset is not in your list.")
    if (asset_type, symbol) in cl.read_assets(alarm_only=True):
        text += '\n\nOnly no more alerts? Then switch it off in the list instead: it stays saved.'
    if entries:
        text += ('\n\nStays in your files and is no longer checked: '
                 + ', '.join(f'{what} (delete it with {where})' for what, where in entries)
                 + '. It is easier to delete before you remove the asset.')
    return text, InlineKeyboardMarkup([[InlineKeyboardButton('🗑 Yes, remove', callback_data=f'ast|rmok|{asset_type}|{symbol}')],
                                       [InlineKeyboardButton('⬅ Back', callback_data='ast|rm'), *_CLOSE_ROW]])


async def _cb_remove_asset(query, context, parts):
    """The buttons of Remove asset: the list, the question, the removal."""
    action, key = parts[1], tuple(parts[2:4])
    try:
        if action == 'rm' and not key:
            await query.edit_message_text('Remove which asset? CaSa asks once more before it does.',
                                          reply_markup=_remove_keyboard())
            return
        if len(key) != 2 or key[0] not in ('stock', 'crypto'):
            raise ValueError('Unknown choice.')
        text, keyboard = _remove_question(*key)   # checked again at the tap on Yes: it may be held meanwhile
        if action == 'rm':
            await query.edit_message_text(text, reply_markup=keyboard)
            return
        name = cl.remove_asset(key[1], key[0])
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'{_safe(error)}\nNot removed.')
        return
    _cmdq(context.application).put({'cmd': 'reload_assets'})
    await query.edit_message_text(f'Removed from assets.ini: {name}. The main program reloads. The file before it: '
                                  f'assets.ini.bak.\nBack again: /new_asset.')


async def _asset_check_symbol(message, context, asset, text, own_name=''):
    """The typed symbol: only one CaSa gets a price for goes on; then the name and the question on or off.
    own_name: the name typed behind the symbol in the one-line form, instead of the one Yahoo gives."""
    try:
        found = await _asset_look(asset['section'], text, own_name)
    except (OSError, ValueError, configparser.Error) as error:
        await message.reply_text(f'{_safe(error)}\nCheck the spelling or send another symbol.',
                                 reply_markup=InlineKeyboardMarkup([_ASSET_STEP]))
        return
    asset.update(found, step='name')
    await _asset_ask_save(message, asset)


async def _asset_ask_save(message, asset):
    foreign = f" (traded in {asset['currency']})" if asset['currency'] not in ('', 'EUR') else ''
    text = (f"Found: {asset['symbol']} at {func.format_euro(asset['price'])}{foreign}\n"
            f"Name in CaSa: {asset['name']}\n"
            f"Another name? Send it as a message (at most {cl.ASSET_NAME_LENGTH} characters).\n\n"
            f"Save it with the alarm analysis on (CaSa watches it and sends alarms) or off (only /analyse and "
            f"the Guide)?")
    await message.reply_text(text, reply_markup=InlineKeyboardMarkup(
        [[InlineKeyboardButton('✔ Save: on', callback_data='ast|save|on'),
          InlineKeyboardButton('✔ Save: off', callback_data='ast|save|off')], _ASSET_STEP]))


async def _on_asset_text(update, context, asset):
    """Typed answers of /new_asset: the symbol, then (optional) another name."""
    text = (update.message.text or '').strip()
    if asset.get('step') == 'symbol':
        words = _symbols(text)
        if len(words) > 1:
            await _assets_check(update.message, context, asset['section'], words)
        else:
            await _asset_check_symbol(update.message, context, asset, text)
    elif asset.get('step') == 'several':
        await update.message.reply_text('Tap a button below the list: save all with on or off, or Cancel.')
    elif asset.get('step') == 'name':
        try:
            asset['name'] = cl.asset_name(text)
        except ValueError as error:
            await update.message.reply_text(f'{_safe(error)}\nPlease try again.')
            return
        await _asset_ask_save(update.message, asset)


async def _cmd_new_asset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /new_asset: add an asset to assets.ini; /new_asset <stock|etf|commodity|crypto> <symbol> [name] skips the
    # questions. Several at once: /new_asset NVDA TSM SAP.DE (Yahoo says what each one is) or, with the kind, separated by
    # commas (/new_asset crypto cardano, polkadot): without a comma the words behind the symbol are its name
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    args = context.args or []
    section = _ASSET_WORDS.get(args[0].lower()) if args else None
    behind = ' '.join(args[1:] if section else args)
    words = _symbols(behind)
    if len(words) > 1 and (not section or len(behind.split(',')[0].split()) == 1 and ',' in behind):
        await _assets_check(update.message, context, section, words)
    elif words and not section:
        await _asset_check_symbol(update.message, context, _asset_start(context, None), words[0])
    elif section and len(args) >= 2:
        await _asset_check_symbol(update.message, context, _asset_start(context, section), args[1],
                                  own_name=' '.join(args[2:]))
    elif section:
        await _asset_ask_symbol(update.message, context, section)
    else:
        await update.message.reply_text('New asset: what is it?', reply_markup=_asset_kind_keyboard())


async def _cb_new_asset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # buttons of /new_asset
    query = update.callback_query
    await query.answer()
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    action = parts[1] if len(parts) > 1 else ''
    asset = context.user_data.get('asset')
    if action == 'new':
        await query.message.reply_text('New asset: what is it?', reply_markup=_asset_kind_keyboard())
    elif action == 'back':   # from the symbol or the save question: choose the kind again
        context.user_data.pop('asset', None)
        await query.edit_message_text('New asset: what is it?', reply_markup=_asset_kind_keyboard())
    elif action == 'cancel':
        context.user_data.pop('asset', None)
        await query.edit_message_text('Cancelled: no asset added.')
    elif action in ('rm', 'rmok'):
        await _cb_remove_asset(query, context, parts)
    elif action == 'sw':
        await _cb_switch_asset(query, context, parts)
    elif action == 'list':   # from Remove asset back to the list of assets
        try:
            text, keyboard = _watchlist_view()
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}')
            return
        await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)
    elif action == 'all' and len(parts) > 2 and parts[2] in ('on', 'off'):
        if not asset or asset.get('step') != 'several':
            await query.edit_message_text('This question is no longer active. Start again with /new_asset.')
            return
        try:
            saved, problems = cl.add_assets([(item['section'], item['symbol'], item['name']) for item in asset['found']],
                                            parts[2] == 'on')
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nNot saved.')
            return
        context.user_data.pop('asset', None)
        lines = [f'✖ {_safe(problem)}' for problem in problems]
        if saved:
            _cmdq(app).put({'cmd': 'reload_assets'})
            names = ', '.join(symbol.upper() if kind == 'stock' else symbol for kind, symbol in saved)
            lines = [f'Saved in assets.ini, alarm analysis {parts[2]}: {names}. The main program reloads. The file '
                     f'before it: assets.ini.bak.', *lines, 'Next: /analyse and a symbol shows its chart.']
        await query.edit_message_text('\n'.join(lines))
    elif action == 'kind' and len(parts) > 2 and parts[2] in cl.ASSET_KINDS:
        await query.edit_message_text(f"New asset: {cl.ASSET_KINDS[parts[2]]}")
        await _asset_ask_symbol(query.message, context, parts[2])
    elif action == 'save' and len(parts) > 2 and parts[2] in ('on', 'off'):
        if not asset or asset.get('step') != 'name':
            await query.edit_message_text('This question is no longer active. Start again with /new_asset.')
            return
        try:
            cl.add_asset(asset['section'], asset['symbol'], asset['name'], parts[2] == 'on')
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nNot saved.')
            return
        context.user_data.pop('asset', None)
        _cmdq(app).put({'cmd': 'reload_assets'})
        await query.edit_message_text(
            f"Saved in assets.ini: {asset['symbol']} = {asset['name']}, alarm analysis {parts[2]}. The main program "
            f"reloads. The file before it: assets.ini.bak.\n"
            f"Next: /analyse {asset['symbol']} shows its chart; a comparison index can be added in the file.")


async def _cmd_alarm(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /smart_alert: the list to tap; /smart_alert <asset> <on|off> asks first
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    try:
        if not context.args:
            text, keyboard = _watchlist_view()
            await update.message.reply_text(text, parse_mode='HTML', reply_markup=keyboard)
            return
        if len(context.args) >= 3 and context.args[-2].lower() in ('target', 'ziel'):
            await _set_target(update, app, context.args)
            return
        switch = {'on': True, '1': True, 'an': True, 'off': False, '0': False, 'aus': False}
        try:
            if len(context.args) < 2 or context.args[-1].lower() not in switch:
                raise ValueError('Format: /smart_alert <symbol or name> <on|off>')
            active = switch[context.args[-1].lower()]
            asset_type, symbol, name, _ = _find_asset(*_split_type(list(context.args[:-1])))
        except ValueError as error:
            # wrong input: show the buttons to toggle instead
            text, keyboard = _watchlist_view()
            await update.message.reply_text(f'{html.escape(_safe(error))}\n\n{text}', parse_mode='HTML', reply_markup=keyboard)
            return
        text, keyboard = _switch_question(asset_type, symbol, active)   # a typed or copied command never changes anything by itself
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'Error: {_safe(error)}\nNot changed.')
        return
    await update.message.reply_text(text, reply_markup=keyboard)


def _switch_question(asset_type, symbol, active):
    """Text and buttons before /smart_alert switches an asset on or off (the user, 01/01/2027: always ask first); no buttons when it is so already."""
    name, shown = _asset_name(symbol, asset_type), symbol.upper() if asset_type == 'stock' else symbol
    word, now = 'on' if active else 'off', (asset_type, symbol) in cl.read_assets(alarm_only=True)
    if active == now:
        return f'{name} ({shown}) is {word} already. Nothing changed.', None
    data = f'ast|sw|{word}|{asset_type}|{symbol}'
    if len(data.encode()) > 64:   # Telegram takes no longer button data
        raise ValueError(f'The symbol of {name} is too long for a button: change on or off in assets.ini.')
    if active:
        text = (f'Put {name} ({shown}) on the Watchlist?\nCaSa then analyses it every day and sends its alerts.\n\n'
                + _on_after([{'section': 'crypto' if asset_type == 'crypto' else 'stocks'}]))
    else:
        text = f'Switch {name} ({shown}) off?\n' + (
            'You hold it, so CaSa goes on analysing it every day and checks your loss limit.' if (asset_type, symbol) in cl.held_assets(cl.read_transactions())
            else 'CaSa no longer looks at it every day. It stays saved under Other Assets.')
    return text, InlineKeyboardMarkup([[InlineKeyboardButton('✔ Yes, switch on' if active else '✔ Yes, switch off', callback_data=data)], _CLOSE_ROW])


async def _cb_switch_asset(query, context, parts):
    """The tap on Yes below _switch_question."""
    try:
        if len(parts) != 5 or parts[2] not in ('on', 'off') or (parts[3], parts[4]) not in cl.read_assets():
            raise ValueError('This asset is no longer in your list.')
        active, asset_type, symbol = parts[2] == 'on', parts[3], parts[4]
        text, keyboard = _switch_question(asset_type, symbol, active)
        if keyboard:   # not changed by another message meanwhile
            cl.set_alarm(symbol, asset_type, active)
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'{_safe(error)}\nNot changed.')
        return
    if keyboard:
        _cmdq(context.application).put({'cmd': 'reload_assets'})
        text = f"{_asset_name(symbol, asset_type)}: alarm {'on' if active else 'off'}. The main program reloads."
    await query.edit_message_text(text)


async def _cmd_remove_asset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /remove_asset <symbol or name>: the question of the button Remove asset; without an asset the list. Only the tap on Yes removes
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    try:
        if not context.args:
            await update.message.reply_text('Remove which asset? CaSa asks once more before it does.', reply_markup=_remove_keyboard())
            return
        asset_type, symbol, _name, _ = _find_asset(*_split_type(list(context.args)))
        text, keyboard = _remove_question(asset_type, symbol)
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'{_safe(error)}\nNot removed. One asset at a time: /remove_asset <symbol or name>')
        return
    await update.message.reply_text(text, reply_markup=keyboard)


async def _set_target(update, app, args):
    # /smart_alert <asset> target <%>: target weight of a stock or ETF (strategy.txt), 0 or off removes it
    text = args[-1].lower().replace(',', '.').rstrip('%')
    try:
        weight = 0.0 if text in ('off', 'aus', 'none') else float(text)
        asset_type, symbol, name, _ = _find_asset(*_split_type(list(args[:-2])))
        cl.set_target(symbol, asset_type, weight)
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f"Error: {_safe(error)}\nNot changed. Format: /smart_alert <symbol or name> target <%>, "
                                  f"e.g. /smart_alert nike target 3 (0 removes the target).")
        return
    _cmdq(app).put({'cmd': 'reload_assets'})
    if weight:
        await update.message.reply_text(f"{name}: target {weight:g} % of your stocks and ETFs. "
                                        f"The share is shown from the next analysis on.")
    else:
        await update.message.reply_text(f"{name}: target removed.")


async def _cb_alarm(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Tap on a button from /smart_alert: toggle the state, buttons stay for further changes
    query = update.callback_query
    app = context.application
    await query.answer()
    if not _authorized(update, app.bot_data['chat_id']):
        return
    _, asset_type, symbol = query.data.split('|', 2)
    try:
        name = _asset_name(symbol, asset_type)
        active = (asset_type, symbol) not in cl.read_assets(alarm_only=True)   # toggle
        cl.set_alarm(symbol, asset_type, active)
        text, keyboard = _watchlist_view()
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}\nNot changed.')
        return
    _cmdq(app).put({'cmd': 'reload_assets'})
    await query.edit_message_text(f"{html.escape(name)}: alarm {'on' if active else 'off'}.\n\n{text}", parse_mode='HTML', reply_markup=keyboard)


# ── /strategy: the overview of the strategy, its targets, the file for an AI app and "Edit strategy" with its questions (strategy_form.py) ──
# The user, 02/01/2027: one question per page, explanations behind ℹ️, no long previews, no scrolling; six basic answers are enough, everything else is optional.
_STRATEGY_CANCEL = [InlineKeyboardButton('✖ Cancel', callback_data='strat|cancel')]
_STRATEGY_BACK = InlineKeyboardButton('⬅ Back', callback_data='strat|+back')   # to the first page
_STRATEGY_EDIT_BACK = InlineKeyboardButton('⬅ Back', callback_data='strat|+text')   # from its pages to "Edit strategy"


def _help_button(text, page, anchor):
    """ℹ️: opens the explanation of a page in docs/."""
    return [InlineKeyboardButton(f'ℹ️ {text}', url=func.doc_url(page, anchor))]



def _strategy_rows():
    """([(name, target %, share now %, shares missing to the target or None)], time of the prices, number of older prices): every stock or ETF with a target or
    held, for the picture of /strategy. Share and missing shares from the same data: the holdings of now with the prices of the last daily analysis. The missing
    shares are left out when the privacy setting hides amounts."""
    found, names = cl.positions_last(transactions=_TRANSACTIONS_PATH), cl.read_assets()
    stocks, when = found['stocks'], found['when']
    held = {item.key for item in stocks if item.qty > 0}
    rows = cl.stock_shares(cl.read_targets(), {item.key: pm.value_of(item) for item in stocks if item.key in held and item.price is not None}, held)
    missing = {} if cl.read_privacy()['telegram'] else pm.to_buy(stocks)
    older = len({name for name, _day in found['old']} & {item.name for item in stocks})
    words = lambda count: None if count is None else '<1' if count == pm.PART else _shares_text(count, False) if count else '0'
    return [(names.get(key, key[1].upper()), target, now, words(missing.get(key))) for key, target, now in rows], when if any(now is not None for *_, now in rows) else '', older


def _balance_rows():
    """_strategy_rows for the page; nothing to show when it fails, the page comes all the same."""
    try:
        return _strategy_rows()
    except Exception as error:
        func.log_print(f'Portfolio balance not read: {_safe(error)}', 'WARN')
        return [], '', 0


def _in_short(text, most=70):
    """An answer in one line of the overview, cut at a word."""
    line = ' '.join(text.split()).removeprefix('- ')
    return line if len(line) <= most else line[:most].rsplit(' ', 1)[0].rstrip(' ,;:') + ' …'


def _page_short(page, answers, most=70):
    """The answer to a page in one line, cut at a word; '' without one."""
    picked, own = sf.page_answer(page, answers)
    return _in_short('. '.join(part for part in ('; '.join(picked), own) if part), most)


# tapped answers in the overview of /strategy (the user, 02/01/2027): shorter words for the eye only; the file, the AI and every other page keep the answer
_OVERVIEW_WORDS = {'Build wealth': 'wealth building', 'Save for retirement': 'retirement', 'Extra income': 'extra income', 'A larger purchase': 'larger purchase',
                   'Keep the value of my money': 'keeping the value', 'Single stocks': 'stocks', 'Crypto': 'crypto', 'Commodities': 'commodities', 'Bonds or savings accounts': 'bonds or savings',
                   'Every week': 'weekly', 'Every month': 'monthly', 'Every quarter': 'quarterly'}
_OWN_WORDS = 'in my own words'


def _in_words(text):
    return _OVERVIEW_WORDS.get(text) or re.sub(r'(\d) to (\d)', r'\1–\2', text.removeprefix('In ').removesuffix(' of what I invest'))


def _overview_answer(key, answers):
    """One answer as short as possible and never cut, '' without one: own words stand on the page of the question."""
    page = sf.PAGES[key]
    parts, _extra = sf.by_class(page, answers)
    if parts is not None:
        plans = [name for name, text in parts.items() if text != 'No savings plan']
        short = f'{_in_words(parts[plans[0]])}, {plans[0]} only' if len(plans) == 1 and parts[plans[0]] in _OVERVIEW_WORDS else 'different by asset class' if plans else 'no savings plan'
    else:
        picked, own = sf.page_answer(page, answers)
        short = (' & ' if key == 'goal' and len(picked) == 2 else ', ').join(map(_in_words, picked)) or _OWN_WORDS * bool(own)
    return short[:1].upper() + short[1:]


def _overview_lines(answers):
    """The six basic answers, one line each (HTML); what has no answer is left out."""
    found = {'Risk profile': (cl.read_risk_profile() or '').capitalize(), **{sf.PAGES[key].label: _overview_answer(key, answers) for key in ('goal', 'time', 'approach', 'saving', 'loss')}}
    return '\n'.join(f'<b>{label}</b> · {html.escape(text, quote=False)}' for label, text in found.items() if text)


def _ai_access(own):
    """The lines "AI access" at the end of "Show my whole strategy" (the user, 02/01/2027: where data are released, not on the first page): who gets which part when I start an AI feature. HTML."""
    access, lines = sf.access(own), []
    if not any(access.values()):
        return '<b>AI access</b>\nYou have no written rules yet, so the Guide answers without them.'
    shared = ['your other answers' if part == 'answers' and access['files'] else 'your answers' if part == 'answers' else part for part in access['all']]
    lines.append(f"🟢 All AI features you start: {html.escape(', '.join(shared))}" if shared else '🔴 Guide and Screening Guide: none of your rules')
    if access['files']:
        lines.append(f"🟡 Only the Strategy Guide: {html.escape(', '.join(access['files']))}")
    if access['none']:
        lines.append(f'🔒 No AI: {sf.OTHER_STORED}. To share them: Edit strategy → {sf.OTHER_STORED}.')
    return '<b>AI access</b>\n' + '\n'.join(lines)


def _no_rules_note():
    """Before a Guide or Screening Guide: a short line when it does not get my rules (the user, 01/01/2027). My financial situation alone is no news: it never gets that. HTML."""
    try:
        own = cl.read_own()
    except (OSError, ValueError):   # the start of the Guide names the fault
        return ''
    if not own.unshared:
        return ''
    way = f'\nTo share them: /strategy → Edit strategy → {sf.OTHER_STORED}.'
    if not sf.access(own)['all']:
        return f'🔴 <b>Your rules are not shared with AI.</b> The answer will not know them.{way}\n\n'
    return f'🟡 <b>Your {sf.OTHER_STORED} are private.</b> The answer will not know them.{way}\n\n'


def _strategy_view(sources=()):
    """Text (HTML) and buttons of /strategy, below the picture of _strategy_page (the user, 02/01/2027): the six basic answers, everything else behind the
    buttons. Without a strategy _no_strategy_view. sources: those of the picture above it."""
    own = cl.read_own()
    if not cl.strategy_written(cl.read_targets(), sf.everything(own)):
        return _no_strategy_view()
    lines = _overview_lines(own.answers)
    if not own.answers:
        lines += ('\n\n' if lines else '') + ('Your rules are saved as one text. You can also answer single questions; the text stays.' if own.shared or own.unshared
                                              else 'You have targets, but no answers yet. Six short questions are enough.')
    rows = [[InlineKeyboardButton(text, callback_data=data)] for text, data in (('✏️ Edit strategy', 'strat|+text'), ('🎯 Targets', 'strat|+targets'), ('🤖 Strategy Guide', 'strat|+file'))]
    return '\n\n'.join(filter(None, ['<b>Your strategy</b>', lines, ds.for_message(sources)])), InlineKeyboardMarkup(rows + [_help_button('Help', 'commands.md', 'strategy'), [_BACK_PORTFOLIO]])


async def _strategy_page(message, user_data):
    """The first page of /strategy as new messages: the picture with targets, shares now and differences, below it the text with the
    buttons (as Transactions). A picture that fails is logged and the page comes without it."""
    sources, balance = (), _balance_rows()
    path = os.path.join(tempfile.gettempdir(), f'casa_strategy_{os.getpid()}.png')
    try:
        rows, when, older = balance if cl.strategy_written(cl.read_targets(), sf.everything(cl.read_own())) else ([], '', 0)
        if any(target is not None or now for _name, target, now, _missing in rows):
            cl.use_picture_mode()   # this process draws for itself
            subtitle = f'Share of your stocks and ETFs · prices of {when[:16]}' + f' ({older} older)' * bool(older) if when else 'Now: after the next daily analysis'
            for start in range(0, len(rows), _TABLE_ROWS_PER_IMAGE):
                await asyncio.to_thread(func.create_strategy_image, rows[start:start + _TABLE_ROWS_PER_IMAGE], path, 'Portfolio balance', subtitle,
                                        ['yahoo'] if when else ())
                with open(path, 'rb') as photo:
                    await message.reply_photo(photo=photo)
            sources = ['yahoo'] if when else ()
    except Exception as error:
        func.log_print(f'Portfolio balance not drawn: {_safe(error)}', 'WARN')
    finally:
        if os.path.exists(path):
            os.remove(path)
    text, keyboard = _strategy_view(sources)
    user_data['strategy_sources'] = sources   # the way back keeps this picture above the text
    user_data['strategy_shown'] = balance   # the way back draws again only when something in the table has changed since
    await message.reply_text(text, parse_mode='HTML', reply_markup=keyboard, link_preview_options=LinkPreviewOptions(is_disabled=True))


# ── /strategy → Targets → Split new money: CaSa's own calculation (portfolio_math), no AI and no order ──
_TARGETS_BUTTONS = InlineKeyboardMarkup([[InlineKeyboardButton('Split new money', callback_data='strat|+money')], [_STRATEGY_BACK]])
_NO_ORDER = 'A distance to a target is no reason to buy.'
_SPLIT_HIDDEN = 'Your privacy setting hides amounts and numbers of shares, so there is nothing to show here. /settings → Privacy changes it. The picture of /strategy shows the percentages.'


def _amounts_hidden():
    """[privacy] telegram of config.ini; a word other than yes or no hides them too, as everywhere."""
    try:
        return cl.read_privacy()['telegram']
    except (ValueError, configparser.Error):
        return True


def _typed_euro(text):
    """A typed amount: 3000, 3.000, 3,000.50 or 1500,50 €. Three digits after a sign are thousands. ValueError for anything else."""
    number = re.fullmatch(r'(\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,](\d{1,2}))?', re.sub(r'\s|€|eur(?:o)?$', '', text.strip().lower()))
    if not number:
        raise ValueError('no amount')
    return cl.valid_numbers(f"{re.sub('[.,]', '', number[1])}.{number[2] or 0}", 1)[0]


def _shares_text(count, signed=True):
    """A number of shares: whole ones, or with two decimals where parts of a share are held."""
    text = f'{abs(count):,.0f}' if float(count).is_integer() else f'{abs(count):,.2f}'
    return ('+' if count > 0 else '−' if count < 0 else '') * signed + text


def _targets_result(money):
    """(rows for func.create_targets_image, subtitle, head, note) of the split of new money; ValueError with the words for the user when CaSa cannot calculate it."""
    if cl.read_privacy()['telegram']:
        raise ValueError(_SPLIT_HIDDEN)
    found, limits = cl.positions_last(transactions=_TRANSACTIONS_PATH), sf.limits(cl.read_own().answers)
    stocks, old = found['stocks'], dict(found['old'])
    unknown = [item.name for item in stocks if item.qty > 0 and item.price is None]
    if unknown:
        raise ValueError(f"CaSa cannot calculate this now: no price for {', '.join(unknown)}. Without it the shares of all others would be wrong. Please try again after the next daily analysis.")
    if not any(item.target for item in stocks):
        raise ValueError('You have no targets yet. Set them in /strategy → Targets.')
    base = sum(pm.value_of(item) for item in stocks)
    if limits.company is not None and found['crypto'] is None:   # the largest position counts on everything held, crypto too
        raise ValueError('CaSa cannot calculate this now: the price of a cryptocurrency you hold is missing, and your largest position counts on everything you hold. Please try again after the next daily analysis.')
    whole = base + (found['crypto'] or 0)

    def below(row):
        item = row['position']
        words = [f'limit for one company: {limits.company:g} %'] if row['limited'] else []
        return ' · '.join(words + ([f'price of {old[item.name]:%d/%m/%Y}'] if item.name in old else []))

    missing = [item.name for item in stocks if item.target and item.price is None]
    result = pm.split(stocks, money, whole, limits.company)
    if not result['rows']:
        raise ValueError(f"CaSa would put nothing of {func.format_euro(money)} into your targets: " + (
            'every target is reached, or the amount is too small for one share.' if not missing else f"no price yet for {', '.join(missing)}."))
    rows = [(row['position'].name, below(row), row['position'].target, row['after'], row['euro'], '–' if row['pieces'] is None else _shares_text(row['pieces']))
            for row in result['rows']]
    return rows, f"Nothing is sold · prices of {found['when'][:16]}", 'After', f"Not used: {func.format_euro(result['left'])} · without fees"


async def _targets_picture(message, money):
    """The split of new money as a message of its own; in words when CaSa cannot calculate it."""
    path = os.path.join(tempfile.gettempdir(), f'casa_targets_{os.getpid()}.png')
    try:
        rows, subtitle, head, note = await asyncio.to_thread(_targets_result, money)
        cl.use_picture_mode()   # this process draws for itself
        title, note_limits = f'Split of {func.format_euro(money)}', f'{sf.NOT_COUNTED}\n\n' * sf.not_counted('limits', cl.read_own().answers)
        for start in range(0, len(rows), _TABLE_ROWS_PER_IMAGE):
            await asyncio.to_thread(func.create_targets_image, rows[start:start + _TABLE_ROWS_PER_IMAGE], path, title, subtitle, head, note, ['yahoo'])
            last = start + _TABLE_ROWS_PER_IMAGE >= len(rows)
            with open(path, 'rb') as photo:
                await message.reply_photo(photo=photo, caption=f'{note_limits}{_NO_ORDER}\n\n{ds.below(func.TARGETS_HELP, ["yahoo"])}' if last else None, parse_mode='HTML',
                                          reply_markup=_TARGETS_BUTTONS if last else None)
    except (OSError, ValueError, configparser.Error) as error:
        await message.reply_text(_safe(error), reply_markup=_TARGETS_BUTTONS)
    finally:
        if os.path.exists(path):
            os.remove(path)


def _no_strategy_view():
    """/strategy without a strategy (the user, 01/01/2027): six questions to tap, or an example."""
    text = ("<b>Your strategy</b>\n"
            "You have no strategy yet. It says what your money is for and how you want to invest it. CaSa's AI features then look at assets with your goals in mind.\n\n"
            "Six short questions are enough. You only tap answers, can skip a question and change everything later.\n\n"
            "<i>Your answers are saved as you go. An AI gets them only when you start an AI feature.</i>")
    return text, InlineKeyboardMarkup([[InlineKeyboardButton('Create my strategy', callback_data='strat|+q|0')],
                                       [InlineKeyboardButton('See an example', callback_data='strat|+example')], [_BACK_PORTFOLIO]])


def _strategy_example_view():
    """The page "See an example": a made-up strategy of a beginner."""
    text = ("<b>An example</b>\n<i>Made up, to show what you can decide. No recommendation.</i>\n\n"
            + '\n'.join(f"<b>{html.escape(sf.PAGES[key].label)}:</b> {html.escape(answer)}" for key, answer in sf.EXAMPLE.items())
            + "\n\nMore rules are only useful if you want to choose single stocks or crypto yourself.")
    return text, InlineKeyboardMarkup([[InlineKeyboardButton('Create my strategy', callback_data='strat|+q|0')], [_STRATEGY_BACK]])


# the pages of "Edit strategy" with several questions: key -> (title, a line below it, questions). The other topics are one question each
_SECTIONS = {'basic': ('Basics', 'These six answers are enough.', (*sf.BASIC, *sf.OLD)),
             'limits': ('Limits', 'Optional. CaSa sells nothing and sets no alarm from these limits.', ('limits', 'maxloss')),
             'rules': ('Buying & selling', 'Optional. CaSa sells nothing and sets no alarm from these rules.', tuple(key for key in sf.RULES if key != 'maxloss'))}


def _parent(page):
    """The button data of the page a question belongs to."""
    if page.key in sf.DETAILS.values():
        return f"strat|+p|{next(key for key, detail in sf.DETAILS.items() if detail == page.key)}"
    section = next((key for key, (*_words, pages) in _SECTIONS.items() if page.key in pages), None)
    return f'strat|+g|{section}' if section else 'strat|+text'


def _open_page(user_data, key, trail=None, outer=None):
    """Opens a question with the saved answer. trail: the questions before it when CaSa asks one after the other. outer: the question whose detail it is."""
    for other in ('trade', 'event', 'plan'):   # only one guided input at a time
        user_data.pop(other, None)
    answers = cl.read_own().answers
    picked, own = sf.page_answer(sf.PAGES[key], answers)
    state = user_data['strategy'] = {'page': key, 'picked': picked, 'own': own, 'base': _strategy_now()}
    parts, extra = sf.by_class(sf.PAGES[key], answers)
    if parts is not None:
        state.update(classes=parts, extra=extra)
    if trail is not None:
        state['trail'] = trail
    if outer:
        state['outer'] = outer
    return state


def _answer_text(picked, own):
    return '\n'.join(part for part in ('; '.join(picked), own) if part)


def _as_saved(text, most):
    """An answer as it is saved, for the chat (HTML)."""
    return f"<pre>{html.escape(text if len(text) <= most else f'{text[:most]} … (cut here)', quote=False)}</pre>"


def _loss_notes(answers):
    """Below the loss limit and the loss budget: what the saved answers allow together, and CaSa's own alarm "Loss limit" when it is set to another figure. HTML."""
    notes, losses = [], set()
    differs = any(sf.by_class(sf.PAGES[key], answers)[0] for key in ('maxloss', 'budget'))
    for name in sf.classes(answers) if differs else [None]:
        limits = sf.limits(sf.valid_for(answers, name))
        losses |= {limits.loss} - {None}
        if limits.budget and limits.loss:
            most = None if name == 'Crypto' else limits.company
            size = pm.purchase(limits.budget, limits.loss, most=most)
            notes.append((f"<b>{name}:</b>" if name else '<b>Together:</b>') + f" one purchase can be {size['alone']:.1f} % of your portfolio at most ({limits.budget:g} % at risk, limit {limits.loss:g} %)"
                         + (f", and your portfolio limit allows {most:g} %." if most is not None and most < size['alone'] else '.'))
    try:
        alarm, kinds = cl.read_alert_limits()['total_loss_limit'], set(cl.read_alert_settings()['loss_limit'])
    except (OSError, ValueError, KeyError, configparser.Error):   # the start of CaSa names the fault
        return notes
    if losses and kinds != {'off'} and losses != {-alarm}:
        notes.append(f"CaSa's own alarm “Loss limit” comes at {-alarm:g} %. It is a setting of its own.")
    return notes


def _page_view(state, said=''):
    """One question: text (HTML) and buttons. What is tapped has a ✓ on its button; only own words stand in the text. said: a line above it."""
    page, answers = sf.PAGES[state['page']], cl.read_own().answers
    picked, own, guided = state['picked'], state['own'], 'trail' in state
    state['number'] = _new_number()
    data, rows = f'strat|+p|{page.key}|', []
    head = f'{said}<b>{html.escape(page.label)}</b>'
    if guided and page.level == 1:
        head += f' · {sf.BASIC.index(page.key) + 1} of {len(sf.BASIC) + (not cl.read_risk_profile())}'
    elif guided and page.level:
        later = [key for key in sf.open_pages(answers) if _ORDER.index(key) > _ORDER.index(page.key)]
        head += f' · {len(later)} more after this' if later else ' · last question'
    if 'classes' in state:
        return _one_class_view(state, page, answers, data) if state.get('class') else _classes_view(state, page, answers, data, head)
    saved = sf.page_answer(page, answers)
    changed = (picked, own) != saved
    options = sf.options_for(page, answers, picked)
    single = page.several and sf.one_only(options)   # e.g. only the shares of one company
    parts = [f'{head}\n{html.escape(sf.question_for(page, answers))}']
    if page.level == sf.EARLIER:
        parts.append('CaSa no longer asks this question. Your answer stays until you delete it.')
    elif page.several and not single:
        parts[0] += '\n<i>' + ('All the answers you tick must be true before you buy.' if page.together else 'Several answers are possible.') + '</i>'
    if changed and (own or saved[1]):   # own words are shown old and new; ticks speak for themselves
        parts += [f'<b>{name}</b>\n' + (_as_saved(words, 1200) if words else '<i>no answer</i>') for name, words in
                  (('Saved now', _answer_text(*saved)), ('New, not saved yet', _answer_text(picked, own)))]
    elif changed:
        parts.append('<i>Not saved yet.</i>')
    elif own:
        parts.append(f'<b>Your answer</b>\n{_as_saved(_answer_text(picked, own), 2400)}')
    if own and page.key in ('limits', 'maxloss', 'budget'):
        parts.append(sf.NOT_COUNTED)
    detail = sf.detail_for(page.key, picked, own) or ('budget' if page.key == 'maxloss' else None)
    if page.key in ('maxloss', 'budget') and not changed:
        parts += _loss_notes(answers)
    if sf.QUESTIONS[page.places[0]].topic == sf.PRIVATE:
        parts.append('<i>🔒 Only the Strategy Guide gets this answer.</i>')
    places = sf.page_places(page, picked, own, answers) if changed else {place: answers.get(place, '') for place in page.places}
    text = '\n\n'.join(parts) + next(filter(None, (_strategy_kept_back(place, answer) for place, answer in places.items())), '')
    for number, option in options:
        words = option.button or option.text
        if single and option.button:   # "5 %" is enough when nothing but a company is asked for
            words = words.removeprefix('One company').removeprefix('All crypto').lstrip(': ').capitalize()
        button = InlineKeyboardButton(('✓ ' if option.text in picked else '') + words, callback_data=f'{data}{number}')
        before = rows[-1] if rows else []   # short answers of which only one is possible stand in pairs
        if len(before) == 1 and (option.one_of not in ('', sf.ALONE) or not page.several) and option.one_of == last.one_of and max(len(one.button or one.text) for one in (last, option)) <= 16:
            before.append(button)
        else:
            rows.append([button])
        last = option
    if sf.can_differ(page, answers):
        rows.append([InlineKeyboardButton(sf.DIFFERENT, callback_data=f'{data}diff')])
    rows.append([InlineKeyboardButton('✓ Custom' if own else 'Custom', callback_data=f'{data}own')])
    if not page.several and changed and picked and own:   # one answer only: both together is a choice of its own, or "1 %" stands beside "2 %"
        rows.append([InlineKeyboardButton('Only my own words', callback_data=f'{data}only')])
    elif state.get('dropped') and not own:
        rows.append([InlineKeyboardButton('Keep my own words as well', callback_data=f'{data}both')])
    if detail and not (changed and detail == 'decline'):   # the decline is asked after Save: opened before, the ticks would be lost
        rows.append(_detail_row(detail, answers))
    if changed:
        rows.append([InlineKeyboardButton('✅ Save', callback_data=f"{data}save|{state['number']}")])
    elif any(saved) and not guided:
        rows[-1 if not detail else -2].append(InlineKeyboardButton('Delete answer', callback_data=f'{data}del'))
    return text, InlineKeyboardMarkup(rows + _page_end(page, guided, changed, any(saved)))


def _detail_row(detail, answers):
    """The button of the question that belongs to this one, with its tapped answer."""
    picked, own = sf.page_answer(sf.PAGES[detail], answers)
    short = re.match(r'(?:At most )?(\d+(?:\.\d+)? %)', picked[0])[1] if picked and re.match(r'(?:At most )?\d', picked[0]) else ''
    return [InlineKeyboardButton(sf.PAGES[detail].label + (f' · {short}' if short else ' ✓' if picked or own else ' …'), callback_data=f'strat|+p|{detail}')]


def _page_end(page, guided, changed, saved, back='back'):
    """The last rows of a question: its explanation and the way on or back. back: what Cancel does."""
    data, rows = f'strat|+p|{page.key}|', [] if page.level == sf.EARLIER else [_help_button('Explain', 'strategy-questions.md', f'q-{page.key}')]
    if not guided:
        return rows + [[InlineKeyboardButton('✖ Cancel' if changed else '⬅ Back', callback_data=data + (back if changed else 'back'))]]
    rows.append([InlineKeyboardButton('⬅ Back', callback_data=f'{data}prev'), InlineKeyboardButton('Skip' if changed or not saved else 'Next', callback_data=f'{data}skip')])
    if page.level != 1:
        rows.append([InlineKeyboardButton('Stop here without saving this one' if changed else 'Stop here, my answers are saved', callback_data='strat|+back')])
    return rows


# ── another answer for each asset class (the user, 02/01/2027): seen only by those who tap "Different by asset class" ──
def _class_short(page, text):
    """The answer of a class for its button: whole when it is short, else how many answers; never cut."""
    if not text:
        return 'not answered yet'
    picked, own = sf.chosen(page, text)
    words = '; '.join(next(option.button or option.text for option in page.options if option.text == one) for one in picked) or own
    return words if len(words) <= 26 else f'{len(picked)} answers' if len(picked) > 1 else 'answered' if picked else _OWN_WORDS


def _classes_view(state, page, answers, data, head):
    """The asset classes I have chosen with their answers, one button each. Saved only with Done."""
    parts, extra = state['classes'], state['extra']
    saved = sf.by_class(page, answers)
    changed = (parts, extra) != (saved[0] or {}, saved[1])
    names = sf.classes(answers) + [name for name in parts if name not in sf.classes(answers)]   # no longer chosen, but there is an answer
    shown = [f'{head}\n{html.escape(sf.question_for(page, answers))}\n<i>Tap an asset class to answer for it.</i>']
    shown += [f'<b>{name}</b>\n{html.escape(parts[name], quote=False)}' for name in names if parts.get(name) and _class_short(page, parts[name]) in
              (_OWN_WORDS, 'answered', *(f'{count} answers' for count in range(2, 9)))]
    if extra:
        shown.append(f'<b>For all of them</b>\n{_as_saved(extra, 900)}')
    if page.key in ('maxloss', 'budget') and not changed:
        shown += _loss_notes(answers)
    if page.key in ('maxloss', 'budget') and sf.not_counted(page.key, {**answers, page.places[0]: sf.for_classes(parts, extra)}):
        shown.append(sf.NOT_COUNTED)
    if changed and parts:
        shown.append('<i>Not saved yet. Done saves it.</i>')
    text = '\n\n'.join(shown) + _strategy_kept_back(page.places[0], sf.for_classes(parts, extra))
    rows = [[InlineKeyboardButton(f'{name} · {_class_short(page, parts.get(name))}', callback_data=f'{data}c{list(sf.CLASS_NAMES).index(name)}')] for name in names]
    if changed and parts:
        rows.append([InlineKeyboardButton('✅ Done', callback_data=f"{data}save|{state['number']}")])
    rows.append([InlineKeyboardButton('Same for all', callback_data=f'{data}same')])
    detail = sf.detail_for(page.key, [], sf.for_classes(parts))
    if detail and not changed:
        rows.append(_detail_row(detail, answers))
    return text, InlineKeyboardMarkup(rows + _page_end(page, 'trail' in state, changed, saved[0] is not None, 'reset'))


def _one_class_view(state, page, answers, data):
    """The question for one asset class."""
    name = state['class']
    text = state['classes'].get(name, '')
    picked, own = sf.chosen(page, text) if text else ([], '')
    shown = f"<b>{html.escape(page.label)} · {name}</b>\n{html.escape(page.ask)}" + (f'\n\n<b>Your answer</b>\n{_as_saved(own, 2400)}' if own else '')
    rows = [[InlineKeyboardButton(('✓ ' if option.text in picked else '') + (option.button or option.text), callback_data=f'{data}{number}')]
            for number, option in sf.options_for(page, answers, picked, name)]
    rows.append([InlineKeyboardButton('✓ Custom' if own else 'Custom', callback_data=f'{data}own')])
    return shown, InlineKeyboardMarkup(rows + [[InlineKeyboardButton('Done' if page.several else '⬅ Back', callback_data=f'{data}done')]])


def _class_tap(state, page, what):
    """A tap while the answers differ by asset class. True: the page is shown again; False: a tap as for every question."""
    answers, name = cl.read_own().answers, state.get('class')
    if what == 'diff' and 'classes' not in state:
        first = answers.get(page.places[0], '')
        words = sf.chosen(page, first)[1] if state['own'] == sf.page_answer(page, answers)[1] else state['own']
        fitting = {one: [option.text for _number, option in sf.options_for(page, answers, (), one)] for one in sf.classes(answers)}
        state.update(classes={one: '; '.join(text for text in state['picked'] if text in texts) for one, texts in fitting.items()}, extra=words)
        state['classes'] = {one: text for one, text in state['classes'].items() if text}   # what held for all is where each class begins
        return True
    if 'classes' not in state:
        if what in ('c0', 'c1', 'c2', 'c3', 'done', 'same'):
            raise KeyError(what)   # a button of an older message
        return False
    if re.fullmatch('c[0-3]', what):
        state['class'] = sf.CLASS_NAMES[int(what[1])]
    elif what == 'done':
        state.pop('class', None)
    elif what == 'same':   # one answer for all again: words that held for all of them stay
        place, extra = page.places[0], state['extra']
        rest = {key: text for key, text in answers.items() if key != place} | ({place: extra} if extra else {})
        state.update(picked=[], own=sf.page_answer(page, rest)[1])
        for key in ('classes', 'extra', 'class'):
            state.pop(key, None)
    elif what == 'noown' and name:
        state['classes'].pop(name, None)
    elif what.isdigit() and name:
        now = sf.chosen(page, state['classes'].get(name, ''))[0]
        picked = sf.tapped(page, now, page.options[int(what)].text) if page.several else [page.options[int(what)].text]
        state['classes'].pop(name, None)
        if picked:
            state['classes'][name] = '; '.join(picked)
        if not page.several:
            del state['class']
    elif what in ('', 'save', 'del', 'delete', 'skip', 'prev', 'back'):
        return False
    return True   # also an old button: the page is only shown again


_ORDER = [page.key for page in sf.PAGES.values()]   # a detail stands right after its question


def _custom_view(state):
    """The page after "Custom": a message typed now becomes the own words of this question, or of one asset class."""
    page, name = sf.PAGES[state['page']], state.get('class')
    own = sf.chosen(page, state['classes'].get(name, ''))[1] if name else state['own']
    text = (f"<b>{html.escape(page.label)}{f' · {name}' if name else ''}</b>\nSend your own words as a message."
            + (' They are added to the answers you have ticked.' if state['picked'] and not name else '') + ' You see the result before you save it.'
            + (f"\n\nTo change only a part of your words: tap them to copy, paste them here, edit and send.\n{_as_saved(own, 3000)}" if own else '\n\n')
            + f'<i>{_strategy_hint(page)}</i>')
    rows = [[InlineKeyboardButton('Delete my own words', callback_data=f'strat|+p|{page.key}|noown')]] if own else []
    return text, InlineKeyboardMarkup(rows + [[InlineKeyboardButton('✖ Cancel', callback_data=f'strat|+p|{page.key}|keep')]])


def _next_page(user_data, state, said=''):
    """After an answer or "Skip": the next open question that fits; after the basic ones the risk profile and the first strategy, after the last one the end."""
    page, answers = sf.PAGES[state['page']], cl.read_own().answers
    key = next((key for key in sf.open_pages(answers) if _ORDER.index(key) > _ORDER.index(page.key)), None)
    key = sf.open_detail(page.key, answers) or key   # a detail of this question, no question of its own
    if key and (page.level != 1 or sf.PAGES[key].level == 1):
        return _page_view(_open_page(user_data, key, state['trail'] + [page.key]), said)
    user_data.pop('strategy', None)
    if page.level != 1:
        return _all_asked_view()
    return _basic_ready_view(answers) if cl.read_risk_profile() else _risk_profile_view(first=True)


def _basic_ready_view(answers):
    """After the first questions: what is saved, and that this is enough."""
    lines = _overview_lines(answers)
    if not lines:
        return ('You skipped all questions, so nothing is saved.\nOne answer is enough to begin. The Strategy Guide can then talk about the rest with you.',
                InlineKeyboardMarkup([[InlineKeyboardButton('Look at the questions again', callback_data='strat|+q|0')], [_STRATEGY_BACK]]))
    more = any(key not in sf.BASIC for key in sf.open_pages(answers))
    return (f'✅ <b>Your strategy is ready</b>\n\n{lines}\n\nThis is enough. You can change it at any time.',
            InlineKeyboardMarkup([[InlineKeyboardButton('Go to my strategy', callback_data='strat|+back')]] + [[InlineKeyboardButton('More questions (optional)', callback_data='strat|+q|more')]] * more))


def _all_asked_view():
    """After the last optional question."""
    rows = [] if cl.read_risk_profile() else [[InlineKeyboardButton('Choose risk profile', callback_data='strat|+risk')]]
    return ('✅ <b>That was the last question</b>\nYour answers are saved. What you skipped stays open, and you can change everything under Edit strategy.'
            + ('\n\nA risk profile tells the Guide which new purchases suit you.' if rows else ''),
            InlineKeyboardMarkup(rows + [[InlineKeyboardButton('Go to my strategy', callback_data='strat|+back')]]))


def _target_buttons(items, targets):
    """Two buttons per row, one per stock or ETF with its target; a tap asks for the new %."""
    buttons = [InlineKeyboardButton(_half_button(name, f" · {targets[key]:g} %") if key in targets else name, callback_data=f"strat|{key[1]}")
               for key, name in items if len(f"strat|{key[1]}".encode()) <= 64]
    return [buttons[i:i + 2] for i in range(0, len(buttons), 2)]


def _strategy_add_view():
    """The page "Add target": the stocks and ETFs without a target. All have one: the page "Targets" again."""
    targets = cl.read_targets()
    without = [item for item in _by_name({key: name for key, name in cl.read_assets().items() if key[0] == 'stock'}).items() if item[0] not in targets]
    if not without:
        return _strategy_targets_view()
    assigned = round(sum(targets.values()), 2)
    return ("<b>Add a target</b> – for which stock or ETF?\n"
            f"Targets together: {assigned:g} % · <b>free: {100 - assigned:g} %</b>",
            InlineKeyboardMarkup(_target_buttons(without, targets) + [[InlineKeyboardButton('⬅ Back', callback_data='strat|+targets')]]))


# one picture from everyday life per profile (the user, 01/01/2027); the second sentence shows the potential/risk ratio of cl.RISK_PROFILES
_PROFILE_WORDS = {
    'cautious': 'Losing little matters more to you than gaining much. You rather miss a chance than buy too early.',
    'balanced': 'You accept ups and downs, but want a clear sign before you buy. Something that moves very much you buy only in a small part.',
    'risk-taking': 'You buy earlier and accept that it goes wrong more often and that prices move very much.'}


def _risk_profile_view(first=False):
    """The page "Risk profile" of /strategy: one button for each profile (classes.RISK_PROFILES), its limits on the help page. first: the last of the first questions."""
    now, data = cl.read_risk_profile(), 'strat|+risk|' + 'first|' * first
    text = (f"<b>Risk profile</b>{f' · {len(sf.BASIC) + 1} of {len(sf.BASIC) + 1}' * first}\nWhen does a new purchase fit you?\n\n"
            + '\n\n'.join(f'<b>{name.capitalize()}</b>\n{_PROFILE_WORDS[name]}' for name in cl.RISK_PROFILES))
    rows = [[InlineKeyboardButton(('✓ ' if name == now else '') + name.capitalize(), callback_data=f'{data}{name}')] for name in cl.RISK_PROFILES]
    if now:
        rows.append([InlineKeyboardButton('No profile', callback_data='strat|+risk|none')])
    return text, InlineKeyboardMarkup(rows + [_help_button('Explain', 'glossary.md', 'risk-profile'),
                                              [InlineKeyboardButton('Skip', callback_data=f'{data}skip') if first else InlineKeyboardButton('⬅ Back', callback_data='strat|+g|basic')]])


def _strategy_file_view():
    """The page "Strategy Guide (File, Beta)" of /strategy: what it does, what the file holds, and the language of the answer."""
    count = len(cl.read_assets())
    targets, own = cl.read_targets(), cl.read_own()
    if not cl.strategy_written(targets, sf.for_ai(own, files=True)):
        return (cl.NOT_SHARED, _rows_markup(cl.NOT_SHARED_BUTTONS)) if own.unshared else (cl.NO_STRATEGY, _rows_markup(cl.NO_STRATEGY_BUTTONS))
    open_questions = any(sf.open_points(own.answers)) and bool(own.answers)
    return ("<b>Strategy Guide (File, Beta)</b>\n"
            "The AI checks whether your strategy, your targets and what you hold fit together. Keeping it is the normal case; it is asked to advise a change only for a strong reason.\n\n"
            + ("Some of your questions are still open. When you want, the AI talks about them with you, one at a time.\n\n" if open_questions else '')
            + "CaSa shows you each proposed change, old and new, and saves only what you confirm.\n\n"
            f"<b>In the file:</b> your strategy word for word, also your Financial situation{f' and your shared {sf.OTHER_STORED}' if own.shared else ''}, which basic questions are open, your risk profile, your targets, "
            f"CaSa's figures for your {count} {'asset' if count == 1 else 'assets'}, and for what you hold its share and your profit or loss in percent, with the share of all your crypto.\n"
            f"<b>Not in it:</b> {f'your text under {sf.OTHER_STORED} that you have not shared, ' if own.unshared else ''}quantities and euro amounts of your positions, your plans and dates.\n\n"
            "The file takes a few minutes.\n\n"
            + func.ai_notice()), InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=f'strat|+file|yes-{language}') for language, label in _YES.items()],
                                                       [InlineKeyboardButton('⬅ No, back', callback_data='strat|+back')]])


_START = {'en': 'Start, in English', 'de': 'Start, in German'}


async def _cb_screening(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "Other Assets" below the picture of /screening: the second table comes as a message of its own, the first stays
    query = update.callback_query
    await query.answer()
    if _authorized(update, context.application.bot_data['chat_id']):
        _cmdq(context.application).put({'cmd': 'screening', 'others': True})


JOURNAL_PAGE, JOURNAL_LAST = 10, 50   # alarms on one page, alarms behind "Show all"


def _journal_view(kind, page, start, end, since, until):
    """(entries of the table, its title, its sources, text in HTML, buttons) of the alarm list, the newest first. kind 'new': the rows start to
    end of the journal, those of one evening message (from since to until); 'all': the last JOURNAL_LAST. Every button carries these
    numbers, so nothing is kept in memory. Without an alarm there is no table, only the text."""
    rows = cl.read_journal()
    shown = (rows[-JOURNAL_LAST:] if kind == 'all' else rows[start:end])[::-1]
    pages = max(1, -(-len(shown) // JOURNAL_PAGE))
    page = min(max(page, 0), pages - 1)
    count = f"{len(shown)} {'new ' if kind == 'new' else ''}{'alarm' if len(shown) == 1 else 'alarms'}"
    if kind == 'all':
        about = 'No alarms recorded yet.' if not shown else f'The last {count}' if len(rows) > len(shown) else f'All {count}'
    else:
        about = (count if shown else 'No new alarms') + f' · {datetime.fromtimestamp(since):%d/%m %H:%M} – {datetime.fromtimestamp(until):%d/%m %H:%M}'
    part = shown[page * JOURNAL_PAGE:(page + 1) * JOURNAL_PAGE]
    sources = cl.journal_sources(part, 'price')
    head = ('' if part else '<b>📔 Alarm Journal</b>\n') + about + (f'\nPage {page + 1} of {pages}' if pages > 1 else '')
    text = f'{head}\n{ds.below(func.ALARM_LIST_HELP, sources)}'
    title = 'Alarm Journal' + (f' · {len(shown)} new' if kind == 'new' else '')

    def button(label, kind, page):
        return InlineKeyboardButton(label, callback_data=f'jrn|{kind}|{page}|{start}|{end}|{since}|{until}')
    turn = ([button('Newer', kind, page - 1)] if page else []) + ([button('Older', kind, page + 1)] if page < pages - 1 else [])
    # Back leads to the new ones; without any there is no table to go back to
    last = ([button('⬅ Back', 'new', 0)] if end > start else []) if kind == 'all' else [button('Show all', 'all', 0)] if len(rows) > len(shown) else []
    return [cl.journal_entry(row) for row in part], title, sources, text, InlineKeyboardMarkup([row for row in (turn, last) if row])


async def _cb_journal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "Alarm Journal" below the evening message: the table comes as a message of its own; its buttons turn the pages in that message
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    _, kind, *numbers = query.data.split('|')
    try:
        entries, title, sources, text, keyboard = _journal_view('new' if kind == 'open' else kind, *map(int, numbers))
    except (OSError, ValueError) as error:
        func.log_print(f'Alarm journal not shown: {error}', 'WARN')
        entries, keyboard = [], None
        text = f'The alarm journal cannot be shown: {html.escape(_safe(cl.file_error_text(error)))}\nNew alarms still come. What to do: look at /status.'
    if not entries:   # a message with a picture cannot become a text: always a new one
        await query.message.reply_text(text, reply_markup=keyboard, **_QUESTION_FORM)
        return
    path = os.path.join(tempfile.gettempdir(), f'casa_journal_{os.getpid()}.png')
    try:
        try:
            cl.use_picture_mode()   # this process draws for itself
            await asyncio.to_thread(func.create_journal_image, entries, path, title, sources)
        except Exception as error:   # drawing must not leave the tap without an answer
            func.log_print(f'Alarm journal not drawn: {_safe(error)}', 'WARN')
            await query.message.reply_text('The table of the alarm journal could not be drawn. New alarms still come. What to do: tap the button again; '
                                           'if it stays, send /report.')
            return
        with open(path, 'rb') as photo:
            if kind == 'open':
                await query.message.reply_photo(photo=photo, caption=text, parse_mode='HTML', reply_markup=keyboard)
            else:   # also turns a list of 0.1.48b2, a text, into the table
                await query.edit_message_media(InputMediaPhoto(photo, caption=text, parse_mode='HTML'), reply_markup=keyboard)
    finally:
        if os.path.exists(path):
            os.remove(path)


def _screening_file_view():
    """The page "Screening Guide (File, Beta)" below /screening: what the file holds, and the language of the answer."""
    assets = cl.read_assets()
    count = len(assets)
    first = len(set(assets) & (set(cl.read_assets(alarm_only=True)) | cl.held_assets(cl.read_transactions())))   # the first table of /screening
    return ("<b>Screening Guide (File, Beta)</b>\n"
            "The AI questions what you watch, with your strategy in mind: what belongs on your Watchlist, what can go, and which new assets are worth a look (ten ideas at most, briefly checked). At most five changes to your list, often fewer. You decide on each.\n\n"
            "💡 Another AI can come to other results. It is worth giving the file to two or three of them and comparing the answers.\n"
            "💡 Repeat it regularly with a fresh file. Once a month is often enough.\n\n"
            f"<b>In the file:</b> fresh figures for all {count} assets of your list, which of them are on your Watchlist, your strategy (without your Financial situation and without other rules you have not shared), your risk profile, your targets, which assets "
            "you hold or traded before, and the share of what you hold in percent.\n"
            "<b>Not in it:</b> your profit or loss, quantities and euro amounts of your positions, your plans and dates.\n\n"
            f"Portfolio & Watchlist: {first} · Other Assets: {count - first}\nTotal: {count} assets, the file takes {func.review_time(count)}\n\n"
            + _no_rules_note() + func.ai_notice(),
            InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=f'strat|+screen|yes-{language}')
                                   for language, label in _START.items()],
                                  [InlineKeyboardButton('✖ Cancel', callback_data='nav|close')]])), count


def _section_pages(key, answers):
    """The questions a topic shows: those that fit, and always the ones with an answer, their own or that of their detail."""
    there = lambda page: page.key in sf.DETAILS and sf.answered(sf.PAGES[sf.DETAILS[page.key]], answers)
    return [page for page in map(sf.PAGES.get, _SECTIONS[key][2]) if sf.answered(page, answers) or there(page) or (page.level != sf.EARLIER and sf.fits(page, answers))]


def _answered_of(key, answers):
    """' · 4/6' for the button of a topic (the user, 02/01/2027): what stands behind it and has an answer. Questions no longer asked do not count."""
    there = [sf.answered(page, answers) for page in _section_pages(key, answers) if page.level != sf.EARLIER] + [bool(cl.read_risk_profile())] * (key == 'basic')
    return f' · {sum(there)}/{len(there)}'


def _strategy_edit_view():
    """The page "Edit strategy" (the user, 02/01/2027): every topic on one page. The rules for single investments are there for those who have some."""
    own = cl.read_own()
    topics = {key: (_SECTIONS[key][0] + _answered_of(key, own.answers), f'+g|{key}') for key in _SECTIONS if _section_pages(key, own.answers)}
    rules = len(topics) > 1
    topics = [topics.pop('basic'), (f"{sf.PAGES['finances'].label} · {int(sf.answered(sf.PAGES['finances'], own.answers))}/1", '+p|finances'), *topics.values(),
              (sf.OTHER_STORED + ' 🔒' * bool(own.unshared), '+other')]
    return ('<b>Edit strategy</b>\nThe basics are enough. Everything else is optional.'
            + ('' if rules else '\n\n<i>Rules for single stocks and crypto appear here when you choose them under Basics → Assets.</i>'),
            InlineKeyboardMarkup([[InlineKeyboardButton(title, callback_data=f'strat|{data}')] for title, data in topics] + [[_STRATEGY_BACK]]))


def _strategy_group_view(key):
    """A topic: one button per question, ✓ = answered. The answers stand on the pages of the questions, never cut here."""
    title, line, _keys = _SECTIONS[key]
    answers = cl.read_own().answers
    topics = [(page.label, sf.answered(page, answers), f'+p|{page.key}') for page in _section_pages(key, answers)] + [('Risk profile', bool(cl.read_risk_profile()), '+risk')] * (key == 'basic')
    return f'<b>{html.escape(title)}</b>\n{line}', InlineKeyboardMarkup(
        [[InlineKeyboardButton('✓ ' * done + label, callback_data=f'strat|{data}')] for label, done, data in topics] + [[_STRATEGY_EDIT_BACK]])


_SHARE_WHERE = 'Guide, Screening Guide and Strategy Guide'
# below every question that can be answered in own words
def _strategy_hint(page):
    """Who gets the answer, below a question."""
    if sf.QUESTIONS[page.places[0]].topic == sf.PRIVATE:
        return 'Only the Strategy Guide gets this answer, when you start it. Do not write names, account numbers or amounts here.'
    return 'The Guide and the other AI features get this answer when you start them. Do not write names, account numbers or amounts here.'


def _strategy_kept_back(key, answer):
    """HTML line below an answer that stays out of Guide and Screening Guide although its topic goes there, '' for the others."""
    if not answer or sf.QUESTIONS[key].topic == sf.PRIVATE or not sf.must_hide(key, answer):
        return ''
    return ('\n\n🔒 Only the Strategy Guide gets this answer, not Guide and Screening Guide, because it seems to be about your own reserves or debts: '
            f"<i>{html.escape(_in_short(sf.private_sentences(answer)[0], 200))}</i>\nWrite that part under {sf.PAGES['finances'].label}, then Guide and Screening Guide get the rest.")


def _strategy_other_view():
    """The page "Other rules": the own text that belongs to no question, and whether an AI may get it. Only the user's tap shares it
    (the user, 01/01/2027)."""
    own = cl.read_own()
    buttons, text = [], f"<b>{sf.OTHER_STORED}</b>\n"
    for part, state in ((own.shared, f'✅ <b>Shared:</b> goes into the requests of {_SHARE_WHERE}.'), (own.unshared, '🔒 <b>Only for you:</b> goes to no AI.')):
        if part:
            short = part if func.telegram_length(html.escape(part, quote=False)) <= 1700 else part[:1000] + ' …'
            text += f"{state}\n<pre>{html.escape(short, quote=False)}</pre>\n" + ('The beginning only; all of it: Show my whole strategy.\n' if short != part else '')
    other = sf.everything(own._replace(answers={}))
    if not other:
        text += 'Nothing written yet. Here you can write what fits no question. It goes to no AI unless you share it.\n'
    if len(other) > cl.STRATEGY_TYPED_MAX:   # written by hand: too long for one message
        text += f'\nThe text has {len(other)} characters, too many to change it here: please edit {cl.STRATEGY_FILE}.'
    else:
        buttons.append([InlineKeyboardButton('Change text' if other else 'Write text', callback_data='strat|+text|change')])
    if own.unshared:
        buttons.append([InlineKeyboardButton('Share with AI …', callback_data='strat|+share')])
    if own.shared:
        buttons.append([InlineKeyboardButton('Stop sharing', callback_data='strat|+share|stop')])
    if other:
        buttons.append([InlineKeyboardButton('Delete text', callback_data='strat|+other|del')])
    buttons.append([InlineKeyboardButton('Show my whole strategy', callback_data='strat|+full')])
    return text, InlineKeyboardMarkup(buttons + [[_STRATEGY_EDIT_BACK]])


def _strategy_private_warning(text):
    """HTML lines with the sentences that seem to be about reserves or debts, shown before a text is shared. '' without any."""
    found = sf.private_sentences(text)
    return ('\n⚠ <b>Please look at this first.</b> It seems to be about your own reserves or debts:\n'
            + '\n'.join(f'• {html.escape(_in_short(sentence, 150))}' for sentence in found[:5]) + (f'\n• and {len(found) - 5} more' if len(found) > 5 else '')
            + '\nSuch answers belong to Financial situation; Guide and Screening Guide never get that topic.\n' if found else '')


def _strategy_share_view(strategy):
    """The question before the other rules are shared. strategy keeps what was shown: another text needs another yes."""
    own = cl.read_own()
    strategy.update(share=own.unshared, number=_new_number(), base=_strategy_now())
    return (f"<b>Share {sf.OTHER_STORED} with AI?</b>\nCaSa then adds this text, {len(own.unshared)} characters, to every request of {_SHARE_WHERE} that you start, until you stop it. "
            "What was sent cannot be taken back. A changed text is asked about again.\n"
            f"<pre>{html.escape(own.unshared if func.telegram_length(html.escape(own.unshared, quote=False)) <= 1700 else own.unshared[:1000] + ' …', quote=False)}</pre>\n"
            + ('The beginning only; please read all of it under Show my whole strategy first.\n' if func.telegram_length(html.escape(own.unshared, quote=False)) > 1700 else '')
            + _strategy_private_warning(own.unshared),
            InlineKeyboardMarkup([[InlineKeyboardButton('Yes, share this text', callback_data=f"strat|+share|yes|{strategy['number']}")],
                                  [InlineKeyboardButton('⬅ No, back', callback_data='strat|+other')]]))


async def _cb_strategy_share(query, context, choice):
    """+share shows the question, |yes|<number> shares the text that was shown, |stop takes it back; +other|del and |delete|<number> remove the text."""
    page, _, rest = choice.partition('|')
    what, _, number = rest.partition('|')
    strategy, said, own = context.user_data.pop('strategy', None) or {}, '', cl.read_own()
    if what in ('yes', 'delete') and (not number or strategy.get('number') != number or strategy['base'] != _strategy_now()):
        said = 'This question is no longer waiting. Nothing changed.\n\n'
    elif what == 'yes':
        cl.set_answers(other=sf.join(own.shared, own.unshared), share=True)
        said = '✅ Shared.\n\n'
    elif what == 'delete':
        cl.set_answers(other='')
        said = 'Text deleted.\n\n'
    elif what == 'stop':
        cl.set_answers(other=sf.join(own.shared, own.unshared))
        said = '🔒 No longer shared. What was sent before cannot be taken back.\n\n'
    elif what == 'del' or (page == '+share' and own.unshared):
        strategy = context.user_data['strategy'] = {}
        if what == 'del':
            strategy.update(number=_new_number(), base=_strategy_now())
            text, keyboard = (f'<b>Delete your text under {sf.OTHER_STORED}?</b>\nIt has {len(sf.join(own.shared, own.unshared))} characters. Your answers stay.',
                              InlineKeyboardMarkup([[InlineKeyboardButton('Yes, delete', callback_data=f"strat|+other|delete|{strategy['number']}"),
                                                     InlineKeyboardButton('⬅ Back', callback_data='strat|+other')]]))
        else:
            text, keyboard = _strategy_share_view(strategy)
        await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)
        return
    text, keyboard = _strategy_other_view()
    await query.edit_message_text(said + text, parse_mode='HTML', reply_markup=keyboard)


def _strategy_full_messages():
    """The whole strategy as HTML messages, each below the limit of Telegram."""
    own = cl.read_own()
    answers = own.answers
    parts = [f"<b>Your strategy</b>\nRisk profile: {cl.read_risk_profile() or 'not chosen'}"]
    for topic in sf.TOPICS:
        places = [place for place in sf.QUESTIONS.values() if place.topic == topic.key and place.key in answers]
        parts += [(f'\n<b>{topic.title}</b>\n' if first else '') + (f'{html.escape(place.label)}: ' if place.label != topic.title else '') + html.escape(answers[place.key])
                  for first, place in _first_of(places)]
    for other, state in ((own.shared, 'shared with AI'), (own.unshared, '🔒 only for you, goes to no AI')):
        if other:
            parts.append(f'\n<b>{sf.OTHER_STORED}</b> ({state})')
            parts += [html.escape(line[i:i + 3000]) for line in other.splitlines() for i in range(0, max(1, len(line)), 3000)]
    parts.append('\n' + _ai_access(own))
    parts.append('\n' + func.STRATEGY_HELP)
    messages = ['']
    for part in parts:
        if func.telegram_length(f'{messages[-1]}\n{part}') > 4000:
            messages.append('')
        messages[-1] = f'{messages[-1]}\n{part}' if messages[-1] else part.lstrip('\n')
    return [message for message in messages if message.strip()]


def _first_of(items):
    """(is it the first?, item) of each."""
    return ((number == 0, item) for number, item in enumerate(items))


def _strategy_targets_view():
    """The page "Targets": one button per stock or ETF with a target, a tap asks for the new %; below them the split of new money."""
    targets = cl.read_targets()
    stocks = {key: name for key, name in cl.read_assets().items() if key[0] == 'stock'}
    assigned = round(sum(targets.values()), 2)
    ordered = sorted(((key, name) for key, name in _by_name(stocks).items() if key in targets), key=lambda item: -targets[item[0]])
    # a target without a button (not in assets.ini any more) still counts in the sum: name it
    lost = ', '.join(html.escape(f"{key[1]} {weight:g} %") for key, weight in targets.items() if key not in stocks)
    text = ("<b>Targets</b>\nHow many percent of your stocks and ETFs should each of them be?\n\n"
            + (f"Targets together: {assigned:g} % · <b>free: {100 - assigned:g} %</b>\n" if targets else 'No targets yet.\n')
            + (f"Not in assets.ini, but counted: {lost}\n" if lost else '')
            + ("Tap an asset to change its target (0 removes it)." if ordered else '')
            + ('' if stocks else "Targets are for stocks and ETFs, and your list holds none yet."))
    rows = _target_buttons(ordered, targets)
    if len(ordered) < len(stocks):
        rows.append([InlineKeyboardButton('➕ Add target' if targets else 'Set targets', callback_data='strat|+add')])
    if not stocks:
        rows.append([InlineKeyboardButton('➕ New asset', callback_data='ast|new')])
    if targets and not _amounts_hidden():   # its table holds only amounts and numbers of shares
        rows.append([InlineKeyboardButton('Split new money', callback_data='strat|+money')])
    return text, InlineKeyboardMarkup(rows + [_help_button('Explain', 'commands.md', 'targets-of-my-strategy'), [_STRATEGY_BACK]])


def _strategy_draft(strategy, text, old):
    """Keeps a typed text for the other rules and shows it once more: (HTML, buttons). Saved only after a tap, because it replaces the old one."""
    strategy.update(draft=text, number=_new_number(), base=_strategy_now())
    shown = (f"<b>Your new text under {sf.OTHER_STORED}</b>\n<pre>{html.escape(text, quote=False)}</pre>\n{len(text)} characters" + (f", before {len(old)}. It replaces the old text." if old else '.'))
    # the release is a choice of its own, never part of a plain "Save"
    warning = _strategy_private_warning(text)
    shown += (f"\n\nMay an AI get this text?{' The old one was shared; the new one needs your OK again.' if cl.read_own().shared else ''} Shared, it goes into every request of {_SHARE_WHERE} that you start."
              + (warning if func.telegram_length(shown + warning) < 3700 else '\n⚠ It seems to hold something about your own reserves or debts.'))
    return shown, InlineKeyboardMarkup([[InlineKeyboardButton('✅ Save, only for me', callback_data=f"strat|+text|save|{strategy['number']}")],
                                        [InlineKeyboardButton('Save and share with AI', callback_data=f"strat|+text|saveshare|{strategy['number']}")], _STRATEGY_CANCEL])


async def _on_strategy_rules(update, context, strategy):
    """Typed text for the strategy: the own words of the open question, or the other rules."""
    text, error = update.message.text.strip(), ''
    if 'page' in strategy:
        page = sf.PAGES[strategy['page']]
        line = ' '.join(text.split())
        places = (sf.page_places(page, strategy['picked'], text, cl.read_own().answers) if 'classes' not in strategy else
                  {page.places[0]: sf.for_classes({**strategy['classes'], strategy['class']: line}, strategy['extra']) if strategy.get('class') else sf.for_classes(strategy['classes'], text)})
        error = next(filter(None, (cl.strategy_text_error(answer, sf.ANSWER_MAX, answer=True) for answer in places.values() if answer)), '')
    else:
        error = cl.strategy_text_error(text, cl.STRATEGY_TYPED_MAX, answer=True)
    if error:
        cancel = [InlineKeyboardButton('✖ Cancel', callback_data=f"strat|+p|{strategy['page']}|keep")] if 'page' in strategy else _STRATEGY_CANCEL
        await update.message.reply_text(f"{_safe(error)}\nPlease send it again.", reply_markup=InlineKeyboardMarkup([cancel]))
        return
    if 'page' in strategy:
        if strategy.get('class'):   # own words for one asset class, in one line
            strategy['classes'][strategy.pop('class')] = line
        else:
            strategy['extra' if 'classes' in strategy else 'own'] = text
        text, keyboard = _page_view(strategy)
    else:
        own = cl.read_own()
        text, keyboard = _strategy_draft(strategy, text, sf.join(own.shared, own.unshared))
    await update.message.reply_text(text, parse_mode='HTML', reply_markup=keyboard)


def _save_page(state, picked, own):
    """Saves the answer of a question; only the places whose text changes are written. A line for the chat: '✅ Saved.' """
    page, answers = sf.PAGES[state['page']], cl.read_own().answers
    places = sf.page_places(page, picked, own, answers)
    cl.set_answers({place: text for place, text in places.items() if text != answers.get(place, '')})
    now = cl.read_own()
    if len(own) > 20 and any(own.rstrip('.') in part for part in (now.shared, now.unshared)):   # moved by hand out of an old text
        return f'✅ Saved. The same words still stand under {sf.OTHER_STORED}; you can take them out there.\n\n'
    return '✅ Saved.\n\n' if picked or own else 'Answer deleted.\n\n'


def _save_classes(state):
    """Saves an answer for each asset class; words in the other places of the question stay."""
    cl.set_answers({sf.PAGES[state['page']].places[0]: sf.for_classes(state['classes'], state['extra'])})
    return '✅ Saved.\n\n'


def _leave_page(user_data, state, said=''):
    """Where a question leads when it is answered or left: the question it is a detail of, the next one, or its topic."""
    if state.get('outer'):
        outer = user_data['strategy'] = state['outer']
        if said:   # only the detail has changed since: what is ticked there is still waiting
            outer['base'] = _strategy_now()
        return _page_view(outer, said)
    if 'trail' in state and said:
        return _next_page(user_data, state)
    if said and state['page'] == 'moment' and sf.open_detail('moment', cl.read_own().answers):   # "significant" says nothing without a figure: asked once, right away
        return _page_view(_open_page(user_data, 'decline'), said)
    user_data.pop('strategy', None)
    parent = _parent(sf.PAGES[state['page']]).split('|')[1:]
    if parent[0] == '+p':
        text, keyboard = _page_view(_open_page(user_data, parent[1]))
    else:
        text, keyboard = _strategy_group_view(parent[1]) if parent[0] == '+g' else _strategy_edit_view()
    return said + text, keyboard


def _page_tap(user_data, key, what, number):
    """A tap on the page of a question -> (text HTML, buttons), None when nothing changes. what: '' shows the saved answer, a number taps this answer, own, noown, only and both are
    for the own words, keep shows the page again, save, del, delete, skip, prev, back."""
    page, state = sf.PAGES[key], user_data.get('strategy') or {}
    if what.isdigit():
        page.options[int(what)]   # IndexError, KeyError: a button of another version
    elif what not in ('', 'own', 'noown', 'only', 'both', 'keep', 'save', 'del', 'delete', 'skip', 'prev', 'back', 'diff', 'same', 'done', 'reset', 'c0', 'c1', 'c2', 'c3'):
        raise KeyError(what)
    if state.get('page') != key:   # after a restart or in an older message: only what leads on works
        if what in ('skip', 'prev'):
            state = _open_page(user_data, key, trail=[])
        elif what not in ('', 'back', 'del', 'delete'):
            return _page_view(_open_page(user_data, key), 'This question was no longer open, so nothing was changed. Please choose again.\n\n')
    if what == '':
        outer = state if sf.DETAILS.get(state.get('page')) == key else None
        return _page_view(_open_page(user_data, key, outer=outer))
    if what == 'back':
        return _leave_page(user_data, state if state.get('page') == key else {'page': key})
    if what == 'skip':
        return _next_page(user_data, state)
    if what == 'prev':
        if not state['trail']:
            user_data.pop('strategy', None)
            return _strategy_view(user_data.get('strategy_sources', ()))
        return _page_view(_open_page(user_data, state['trail'][-1], state['trail'][:-1]))
    if what in ('del', 'delete'):
        saved = _page_short(page, cl.read_own().answers, 300)
        if what == 'del' or not saved or state.get('page') != key or state.get('number') != number:
            state = _open_page(user_data, key) if state.get('page') != key else state
            state['number'] = _new_number()
            return (f"<b>Delete this answer?</b>\n{html.escape(saved or '–')}",
                    InlineKeyboardMarkup([[InlineKeyboardButton('Yes, delete', callback_data=f"strat|+p|{key}|delete|{state['number']}"),
                                           InlineKeyboardButton('⬅ Back', callback_data=f'strat|+p|{key}|keep')]]))
        state.update(picked=[], own='')
        state.pop('classes', None)
        what, number = 'save', state['number']
    if what == 'reset':
        return _page_view(_open_page(user_data, key, state.get('trail'), state.get('outer')))
    if what == 'own':
        return _custom_view(state)
    if _class_tap(state, page, what):
        return _page_view(state)
    if what == 'noown':
        state['own'] = ''
    elif what == 'only':
        state['picked'] = []
    elif what == 'both':
        state['own'] = state.pop('dropped', state['own'])
    elif what == 'save':
        if state.get('number') != number:   # the button stands below an older version of the answer
            return _page_view(state, 'The answer was changed after that button. Please look at it again.\n\n')
        if state['base'] != _strategy_now():
            return _page_view(_open_page(user_data, key, state.get('trail')), 'Your strategy was changed in the meantime. Nothing was saved.\n\n')
        try:
            return _leave_page(user_data, state, _save_page(state, state['picked'], state['own']) if 'classes' not in state else _save_classes(state))
        except ValueError as error:   # too long: the answer is still waiting
            return _page_view(state, f'{html.escape(_safe(error))}\nNothing was saved.\n\n')
    elif what != 'keep':
        text, saved = page.options[int(what)].text, sf.page_answer(page, cl.read_own().answers)
        if not page.several and state['picked'] == [text]:
            return _next_page(user_data, state) if 'trail' in state and (state['picked'], state['own']) == saved else None
        state['picked'] = sf.tapped(page, state['picked'], text)
        if not page.several and state['own']:   # another answer takes the place of the own words; shown old and new, saved only with Save
            state['dropped'], state['own'] = state['own'], ''
        elif not page.several and not any(saved) and state['base'] == _strategy_now():   # the first answer, and one tap says it all
            return _leave_page(user_data, state, _save_page(state, state['picked'], ''))
    return _page_view(state)


async def _cb_strategy_page(query, context, choice):
    """+p|<question>[|<tap>[|<number>]], +q|0 and +q|more: the open questions one after the other. +a|<place> is the button of a beta before."""
    kind, key, *rest = choice.split('|')
    if kind == '+a':
        shown = _page_tap(context.user_data, sf.PAGE_OF[key].key, '', '')
    elif kind == '+q':
        if rest or key not in ('0', 'more'):   # an answer in a message of the beta before: its numbers meant other answers
            raise KeyError(choice)
        pages = sf.open_pages(cl.read_own().answers)
        first = next((page for page in pages if key == '0' or page not in sf.BASIC), None)
        shown = _page_view(_open_page(context.user_data, first, trail=[])) if first else _all_asked_view()
    else:
        what, number = (rest + ['', ''])[:2]
        shown = _page_tap(context.user_data, key, what, number)
    if shown:
        await query.edit_message_text(shown[0], parse_mode='HTML', reply_markup=shown[1], link_preview_options=LinkPreviewOptions(is_disabled=True))


def _strategy_free(symbol):
    """% still free for this asset: 100 minus the targets of all other assets."""
    targets = cl.read_targets()
    return round(100 - sum(weight for key, weight in targets.items() if key != ('stock', symbol)), 2)


def _strategy_block_view(block, number='', kept=()):
    """(text HTML, buttons) of a pasted /strategy block before it is saved, without what the user did not take (kept, cl.strategy_block_for)."""
    assets = cl.read_assets()
    targets, own = cl.read_targets(), cl.read_own()
    new, answers = block['targets'], sf.parse(block['text'])[0]
    _check_targets(new, assets)
    lines = [f"Risk profile: {block['profile'] or cl.read_risk_profile() or 'none'}" + ('' if block['profile'] else ' (stays)')]
    if new is None:
        lines.append('Targets: stay as they are')
    elif not new:
        lines.append('Targets: none')
    else:
        lines += [f"Targets, together {round(sum(new.values()), 2):g} %:"] + [
            f"• {html.escape(assets[key])}: {weight:g} %" for key, weight in sorted(new.items(), key=lambda item: -item[1])]
    gone = [key for key in targets if new is not None and key not in new]
    if gone:
        lines.append('No target any more: ' + html.escape(', '.join(assets.get(key, key[1].upper()) for key in gone)))
    lines += [f"Before, {html.escape(sf.name_of(key))}: {html.escape(_in_short(own.answers[key], 100))}" for key in answers if key in own.answers]
    if kept:
        lines.append(f"Yours stays: {html.escape(', '.join(_change_name(key) for key in kept))}")
    if own.answers or own.shared or targets:
        lines.append('Everything else stays word for word.')
    if own.unshared:
        lines.append(f'🔒 Your text under {sf.OTHER_STORED} that no AI got stays as it is.')
    if sf.parse(block['text'])[1] and not cl.no_answer(sf.parse(block['text'])[1]):
        lines.append(f'🔒 New text below {sf.OTHER_STORED} goes to no AI until you share it under Edit strategy → {sf.OTHER_STORED}.')
    if block.get('below'):
        lines.append('The text below END is left out.')
    return '\n'.join(lines), InlineKeyboardMarkup([[InlineKeyboardButton('✅ Save', callback_data=f'strat|+block|save|{number}')], _STRATEGY_CANCEL])


def _check_targets(new, assets):
    """ValueError for a target that is not in the list: without a line in assets.ini CaSa would never analyse it."""
    unknown = [key[1].upper() for key in new or {} if key not in assets]
    if unknown:
        raise ValueError(f"Not in your list yet: {', '.join(unknown)}. Send this line first, then the strategy once more:\n"
                         f"/new_asset {' '.join(unknown)}")


def _change_name(key):
    return {'other': sf.OTHER_STORED, 'targets': 'Targets', 'profile': 'Risk profile'}.get(key) or sf.name_of(key)


def _strategy_change_view(strategy):
    """(text HTML, buttons) of the next change a pasted block proposes: mine and the new one, one decision each (the user, 01/01/2027)."""
    block, key, step = strategy['block'], strategy['open'][0], len(strategy['kept']) + strategy['taken']
    targets, own, profile = strategy['base']
    answers, other = sf.parse(block['text'])
    if key == 'targets':
        assets, new = cl.read_assets(), block['targets']
        rows = [(name, targets.get(asset), new.get(asset)) for asset, name in assets.items() if targets.get(asset) != new.get(asset)]
        rows += [(asset[1].upper(), targets[asset], None) for asset in targets if asset not in assets]
        percent = lambda weight: 'no target' if weight is None else f'{weight:g} %'
        body = '\n'.join(f'• {html.escape(name)}: {percent(now)} → <b>{percent(then)}</b>' for name, now, then in rows)
    else:
        now, then = {'other': (own.shared, other), 'profile': (profile, block['profile'])}.get(key) or (own.answers[key], answers[key])
        cut = lambda text, most: html.escape(text if len(text) <= most else f'{text[:most]} … (the whole text stands {"in your message" if most > 1500 else "under Show my whole strategy"})', quote=False)
        body = f"Yours now:\n<pre>{cut(now, 1500)}</pre>\nProposed:\n" + ('<i>no answer any more</i>' if cl.no_answer(then) else f'<pre>{cut(then, 2000)}</pre>')
    number = f"{step}|{strategy['number']}"
    return (f"<b>Proposed change {step + 1} of {step + len(strategy['open'])}: {html.escape(_change_name(key))}</b>\n\n{body}\n\nNothing is saved yet.",
            InlineKeyboardMarkup([[InlineKeyboardButton('Keep mine', callback_data=f'strat|+block|keep|{number}'),
                                   InlineKeyboardButton('Take the new one', callback_data=f'strat|+block|take|{number}')], _STRATEGY_CANCEL]))


_NOTHING_NEW = 'Nothing to save: your strategy stays as it is.'


def _strategy_block_messages(strategy):
    """[(text HTML, buttons)] of a pasted block: the next change to decide, or what is saved after the tap."""
    if strategy['open']:
        return [_strategy_change_view(strategy)]
    targets, own, profile = strategy['base']
    block = strategy['block'] = cl.strategy_block_for(strategy['block'], targets, own, profile, strategy['kept'])
    if not block['text'] and block['targets'] is None and not block['profile']:
        return [(_NOTHING_NEW, InlineKeyboardMarkup([[_STRATEGY_BACK]]))]
    text, keyboard = _strategy_block_view(block, strategy['number'], strategy['kept'])
    head = '<b>Changes to your strategy</b>\n' if cl.strategy_written(targets, sf.everything(own)) else '<b>Your new strategy</b>\n'
    rules = f"<pre>{html.escape(block['text'], quote=False)}</pre>\n" if block['text'] else ''
    if func.telegram_length(head + rules + text) > 4000:   # the text first, the buttons below the rest
        return [(rules, None), (head + text, keyboard)]
    return [(head + rules + text, keyboard)]


async def _strategy_block(update, context, pasted):
    """A strategy worked out with an AI app, pasted as /strategy block. An answer the user has already is changed only after a tap for exactly this
    one; the rest is shown and saved after a tap."""
    try:
        block, base = cl.parse_strategy_block(pasted), _strategy_now()
        _check_targets(block['targets'], cl.read_assets())
        strategy = {'block': block, 'number': _new_number(), 'base': base, 'open': cl.strategy_changes(block, *base), 'kept': [], 'taken': 0}
        messages = _strategy_block_messages(strategy)
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'{_safe(error)}\nNothing changed.')
        return
    if messages[0][0] != _NOTHING_NEW:
        context.user_data['strategy'] = strategy
    for text, keyboard in messages:
        await update.message.reply_text(text, parse_mode='HTML', reply_markup=keyboard)


async def _cb_strategy_change(query, context, choice):
    """"Keep mine" or "Take the new one" below one proposed change."""
    _, said, step, number = choice.split('|')
    strategy = context.user_data.get('strategy') or {}
    if strategy.get('number') != number:
        await query.edit_message_text('This strategy is no longer waiting. Nothing changed. Please send it again.')
        return
    if strategy['base'] != _strategy_now():
        context.user_data.pop('strategy')
        await query.edit_message_text('Your strategy was changed in the meantime. Nothing was saved. Please send the message again.')
        return
    if not strategy['open'] or step != str(len(strategy['kept']) + strategy['taken']):   # a second tap on the same button decides nothing else
        return
    key = strategy['open'].pop(0)
    if said == 'keep':
        strategy['kept'].append(key)
    else:
        strategy['taken'] += 1
    (text, keyboard), *more = _strategy_block_messages(strategy)
    if text == _NOTHING_NEW:
        context.user_data.pop('strategy')
    await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)
    for text, keyboard in more:
        await query.message.reply_text(text, parse_mode='HTML', reply_markup=keyboard)


async def _cmd_strategy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /strategy: the overview with buttons; with the lines of an AI app below it: that strategy, to save
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    for other in ('trade', 'event', 'plan', 'strategy'):   # only one guided input at a time
        context.user_data.pop(other, None)
    first, _, pasted = (update.message.text or '').strip('` \n').partition('\n')
    # only below the typed command: after a tap in /portfolio the message is the menu, and its lines ("Profit and loss: ...") look like a block
    if first.lower().startswith('/strateg') and cl.is_strategy_block(pasted):
        await _strategy_block(update, context, pasted)
        return
    try:
        await _strategy_page(update.message, context.user_data)
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'Error: {_safe(error)}')


async def _cb_strategy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Tap in /strategy: an asset (then the % is asked), a page or Cancel
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    choice = query.data.split('|', 1)[1]
    if choice in ('done', 'cancel'):   # done: the button of messages up to beta 0.1.43b20; every change was saved at once
        context.user_data.pop('strategy', None)
        await query.edit_message_text('Closed. Your changes were saved right away.' if choice == 'done' else 'Cancelled. Nothing changed.', reply_markup=InlineKeyboardMarkup([[_STRATEGY_BACK]]))
        return
    if choice in ('+add', '+back'):   # the assets without a target, or the first page again (a symbol has no +)
        context.user_data.pop('strategy', None)
        try:
            if choice == '+back' and (getattr(query.message, 'photo', None) or context.user_data.get('strategy_shown') != _balance_rows()):
                # below a picture there is no text to change; or the picture above is outdated
                await query.edit_message_reply_markup(reply_markup=None)
                await _strategy_page(query.message, context.user_data)
                return
            text, keyboard = _strategy_add_view() if choice == '+add' else _strategy_view(context.user_data.get('strategy_sources', ()))
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}')
            return
        await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard, link_preview_options=LinkPreviewOptions(is_disabled=True))
        return
    if choice.startswith(('+block|keep|', '+block|take|')):
        try:
            await _cb_strategy_change(query, context, choice)
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nNothing changed.')
        return
    if choice.startswith(('+block|save', '+text|save')):
        choice, _, number = choice.rpartition('|') if choice.count('|') == 2 else (choice, '', '')
        if not number or (context.user_data.get('strategy') or {}).get('number') != number:   # an old button, a second tap
            await query.edit_message_text('This strategy is no longer waiting. Nothing changed. Please send it again.')
            return
        if context.user_data['strategy']['base'] != _strategy_now():   # what was shown no longer fits
            context.user_data.pop('strategy')
            await query.edit_message_text('Not saved: your strategy was changed in the meantime. Nothing changed. Please send it again.')
            return
    if choice == '+block|save':   # the strategy of an AI app
        block = (context.user_data.pop('strategy', None) or {}).get('block')
        try:
            _strategy_block_view(block)   # an asset removed meanwhile
            cl.save_strategy(block)
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nNothing changed.')
            return
        _cmdq(context.application).put({'cmd': 'reload_assets'})
        await query.edit_message_text('✅ Saved.')
        await _strategy_page(query.message, context.user_data)
        return
    if choice == '+text|change':
        for other in ('trade', 'event', 'plan'):   # only one guided input at a time
            context.user_data.pop(other, None)
        context.user_data['strategy'] = {'rules': True}
        await query.message.reply_text(
            f"Send your new text for {sf.OTHER_STORED} as one message. It replaces only this text; your answers, targets and risk profile stay.\n"
            + ("To change only a part: tap the text above to copy it, paste it here, change it and send it.\n" if cl.read_own().shared or cl.read_own().unshared else '') +
            f"At most {cl.STRATEGY_TYPED_MAX} characters.\n"
            "No AI gets it unless you share it. Do not write names, account numbers or amounts here.", reply_markup=InlineKeyboardMarkup([_STRATEGY_CANCEL]))
        return
    if choice in ('+text|save', '+text|saveshare'):   # the typed other rules; only the second button shares them
        draft = (context.user_data.pop('strategy', None) or {}).get('draft')
        try:
            cl.set_answers(other=draft, share=choice == '+text|saveshare')
            text, keyboard = _strategy_other_view()
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}')
            return
        await query.edit_message_text('✅ Saved.\n\n' + text, parse_mode='HTML', reply_markup=keyboard)
        return
    if choice.startswith(('+share', '+other|')):
        try:
            await _cb_strategy_share(query, context, choice)
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nNothing changed.')
        return
    if choice.startswith(('+p|', '+q|', '+a|')):   # a question, or the open ones one after the other
        try:
            await _cb_strategy_page(query, context, choice)
        except (KeyError, IndexError):   # button data is checked: no such question or answer
            await query.edit_message_text('This button is from another version of CaSa. Nothing changed.', reply_markup=InlineKeyboardMarkup([[_STRATEGY_BACK]]))
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nNothing changed.')
        return
    if choice == '+gap':   # the button of the betas before: the picture of the first page shows it now
        context.user_data.pop('strategy', None)
        await _strategy_page(query.message, context.user_data)
        return
    if choice == '+money':
        for other in ('trade', 'event', 'plan'):   # only one guided input at a time
            context.user_data.pop(other, None)
        if _amounts_hidden():   # a button from before the setting
            context.user_data.pop('strategy', None)
            await query.message.reply_text(_SPLIT_HIDDEN)
            return
        context.user_data['strategy'] = {'money': True}
        await query.message.reply_text('How much new money in €? Send the amount as a message, e.g. 500. CaSa splits it over your targets and sells nothing. It saves nothing.',
                                       reply_markup=InlineKeyboardMarkup([_STRATEGY_CANCEL]))
        return
    if choice == '+full':   # messages of their own, the overview stays
        try:
            messages = _strategy_full_messages()
        except (OSError, ValueError, configparser.Error) as error:
            messages = [f'Error: {html.escape(_safe(error))}']
        for message in messages:
            await query.message.reply_text(message, **_QUESTION_FORM)
        return
    section = {'+adv': 'rules', '+g|goals': 'basic', '+g|what': 'rules', '+g|buy': 'rules', '+g|sell': 'rules'}   # buttons of the beta before
    choice = {'+g|safety': '+text', '+g|review': '+text', '+g|risk': '+text', '+g|portfolio': '+text'}.get(choice) or (f'+g|{section[choice]}' if choice in section else choice)
    pages = {'+text': _strategy_edit_view, '+other': _strategy_other_view, '+targets': _strategy_targets_view,
             '+example': _strategy_example_view, **{f'+g|{key}': functools.partial(_strategy_group_view, key) for key in _SECTIONS}}
    if choice in pages:
        context.user_data.pop('strategy', None)
        try:
            text, keyboard = pages[choice]()
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}')
            return
        await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)
        return
    if choice.startswith('+screen'):   # Screening Guide (File, Beta) below the picture of /screening: a message of its own, the table stays
        said, _, language = choice.partition('|')[2].rpartition('-')   # "yes-de"; "de" is the button of a message from before the notice
        try:
            (text, keyboard), count = _screening_file_view()
        except (OSError, ValueError, configparser.Error) as error:
            await query.message.reply_text(f'Error: {_safe(error)}')
            return
        if said == 'yes' and language in _GUIDE_LANGUAGES:
            _cmdq(context.application).put({'cmd': 'strategy_file', 'language': language, 'screening': True})
            await query.edit_message_text(f'Screening Guide (File, Beta), answer in {_GUIDE_LANGUAGES[language]}: the figures of {count} assets are being '
                                          f'collected. The file comes here in {func.review_time(count)}, later when an analysis is running.')
        elif language == 'new':
            await query.message.reply_text(text, reply_markup=keyboard, **_QUESTION_FORM)
        elif language in ('en', 'de', 'fr'):
            await query.edit_message_text(text, reply_markup=keyboard, **_QUESTION_FORM)
        return
    if choice.startswith(('+file', '+define')):   # the page "Strategy Guide (File, Beta)", or its language; +define: the old button Strategy Builder
        context.user_data.pop('strategy', None)
        said, _, language = choice.partition('|')[2].rpartition('-')   # "yes-de"; anything else shows the page with the notice
        try:
            ready = cl.strategy_written(cl.read_targets(), sf.for_ai(cl.read_own(), files=True))
        except (OSError, ValueError, configparser.Error):   # the start of the check names the fault
            ready = True
        if said == 'yes' and language in _GUIDE_LANGUAGES and ready:
            _cmdq(context.application).put({'cmd': 'strategy_file', 'language': language})
            try:
                count = len(cl.read_assets())
            except (OSError, ValueError, configparser.Error):   # the start of the check names the fault
                count = 0
            await query.edit_message_text(f'Strategy Guide (File, Beta), answer in {_GUIDE_LANGUAGES[language]}: the figures of your '
                                          + (f'{count} assets are being collected. The file comes here in {func.review_time(count)}, '
                                             'later when an analysis is running.' if count else 'assets are being collected.'))
            return
        try:
            text, keyboard = _strategy_file_view()
        except (OSError, ValueError, configparser.Error) as error:
            await _show(query, f'Error: {_safe(error)}')
            return
        if language == 'new':   # the button below a table of beta 0.1.43b13 to b19: a message of its own, the table stays
            await query.message.reply_text(text, reply_markup=keyboard, **_QUESTION_FORM)
            return
        await query.edit_message_text(text, reply_markup=keyboard, **_QUESTION_FORM)
        return
    if choice.startswith('+risk'):   # the page "Risk profile", or one of its buttons
        context.user_data.pop('strategy', None)
        first, chosen = choice.startswith('+risk|first|'), choice.rpartition('|')[2] if '|' in choice else ''
        try:
            if chosen and not (first and chosen == 'skip'):
                cl.set_risk_profile(None if chosen == 'none' else chosen)   # refuses an unknown name
            text, keyboard = _basic_ready_view(cl.read_own().answers) if first else _strategy_group_view('basic') if chosen else _risk_profile_view()
            text = f'✅ Saved.\n\n{text}' if chosen and not first else text
        except (OSError, ValueError, configparser.Error) as error:
            await query.edit_message_text(f'Error: {_safe(error)}')
            return
        await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)
        return
    for other in ('trade', 'event', 'plan'):
        context.user_data.pop(other, None)
    try:
        assets = cl.read_assets()
        if ('stock', choice) not in assets:   # button data is checked: only a stock or ETF of assets.ini
            raise ValueError('This button names an asset that is not in assets.ini.')
        name = assets[('stock', choice)]
        now = cl.read_targets().get(('stock', choice))
        free = _strategy_free(choice)
    except (OSError, ValueError, configparser.Error) as error:
        await query.message.reply_text(f'Error: {_safe(error)}')
        return
    context.user_data['strategy'] = {'symbol': choice, 'name': name}
    await query.message.reply_text(
        f"How many % for {name}? Free: {free:g} %"
        + (f" (now {now:g} %)" if now else '') + ". 0 removes the target. Send it as a message.",
        reply_markup=InlineKeyboardMarkup([_STRATEGY_CANCEL]))


async def _on_strategy_text(update, context, strategy):
    """Typed % in /strategy: checked against the free %, saved, then the page "Targets" again. Or own words for a question, or the other rules."""
    if strategy.get('rules') or 'page' in strategy:
        await _on_strategy_rules(update, context, strategy)
        return
    if strategy.get('money'):
        try:
            money = _typed_euro(update.message.text)
        except ValueError:
            await update.message.reply_text(f"'{update.message.text.strip()}' is not an amount. Please send a number above 0, e.g. 500.", reply_markup=InlineKeyboardMarkup([_STRATEGY_CANCEL]))
            return
        context.user_data.pop('strategy', None)
        await _targets_picture(update.message, money)
        return
    if strategy.get('block'):   # nothing to type here
        await update.message.reply_text('The strategy from your message is not saved yet: please tap a button above.')
        return
    if 'symbol' not in strategy:   # "Share with AI" or "Delete text": a question for a tap
        await update.message.reply_text('Nothing changed: please tap a button above.')
        return
    text = update.message.text.strip().lower().replace(',', '.').rstrip('%').strip()
    keyboard = InlineKeyboardMarkup([_STRATEGY_CANCEL])
    try:
        weight = 0.0 if text in ('off', 'aus', '-', '–') else float(text)
        if not 0 <= weight < 100:
            raise ValueError
    except ValueError:
        await update.message.reply_text(f"'{update.message.text.strip()}' is not a valid %. "
                                         f"Please send a number from 0 to below 100, e.g. 3.", reply_markup=keyboard)
        return
    try:
        free = _strategy_free(strategy['symbol'])
        if weight > free + 1e-9:
            await update.message.reply_text(f"Only {free:g} % free. Please send a smaller number "
                                             f"(or lower another target first).", reply_markup=keyboard)
            return
        cl.set_target(strategy['symbol'], 'stock', weight)
        text, overview = _strategy_targets_view()
    except (OSError, ValueError, configparser.Error) as error:
        context.user_data.pop('strategy', None)
        await _reply_long(update, f'Error: {_safe(error)}\nNot changed.')
        return
    context.user_data.pop('strategy', None)
    _cmdq(context.application).put({'cmd': 'reload_assets'})
    done = f"{strategy['name']}: target {weight:g} %. The messages show it from the next analysis on." if weight else f"{strategy['name']}: target removed."
    await update.message.reply_text(f"{html.escape(done)}\n\n{text}", parse_mode='HTML', reply_markup=overview)


_KIND_NAME = {'alarm': 'Alarm', 'info': 'Info', 'off': 'Off'}
# Words, no symbols: the overview is one button per signal, the explanation is on the signal's page
_ALERT_CONFIG_TEXT = (
    "<b>Alarm settings</b> – tap a signal to change it.\n"
    "<i>In my backtest no signal could predict the price: they show what happened, not what will happen.</i>")


def _alert_status(stock, crypto):
    """'Alarm' when stocks and crypto are the same, else 'Stocks Info · Crypto Alarm'."""
    if stock == crypto:
        return _KIND_NAME[stock]
    return f"Stocks {_KIND_NAME[stock]} · Crypto {_KIND_NAME[crypto]}"


def _alert_config_keyboard():
    # One button per signal with its setting in words (who gets it: on the signal's page); a tap opens it
    settings = cl.read_alert_settings()
    return InlineKeyboardMarkup([[InlineKeyboardButton(f"{label}: {_alert_status(*settings[key])}",
                                                       callback_data=f"acfg|{key}|open")]
                                 for key, (_codes, label, *_rest) in cl.ALERTS.items()] + [[_BACK_ALERTS]])


def _alert_detail(key):
    """Text and buttons of one signal: all choices at once, the current one with ✓. The first button of the
    stock and crypto rows only names the row (a tap does nothing)."""
    _codes, label, _ds, _dc, _rule, plain = cl.ALERTS[key]
    stock, crypto = cl.read_alert_settings()[key]
    scope = cl.read_alert_settings(scopes=True)[key]

    def kind_row(asset_type, current):
        name = InlineKeyboardButton('Stocks' if asset_type == 'stock' else 'Crypto', callback_data='acfg|label')
        return [name] + [InlineKeyboardButton(f"{_KIND_NAME[kind]}{' ✓' if kind == current else ''}",
                                              callback_data=f"acfg|{key}|{asset_type}|{kind}")
                         for kind in cl.ALERT_KINDS]
    text = (f"<b>{html.escape(label)}</b> – {html.escape(plain)}.\n\n"
            "Alarm = detailed notification · Info = short notification · Off = no notification\n"
            "Last row: for all assets or only the ones you hold.")
    rows = [kind_row('stock', stock), kind_row('crypto', crypto),
            [InlineKeyboardButton(f"All assets{' ✓' if scope == 'all' else ''}",
                                  callback_data=f"acfg|{key}|scope|all"),
             InlineKeyboardButton(f"Only mine{' ✓' if scope == 'portfolio_only' else ''}",
                                  callback_data=f"acfg|{key}|scope|portfolio_only")],
            [InlineKeyboardButton('⬅ Back', callback_data='acfg|back')]]
    return text, InlineKeyboardMarkup(rows)


async def _cmd_alert_config(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /smart_alert_config: alarm, info or off per signal, separately for stocks and crypto (config.ini [alerts])
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    try:
        cl.ensure_alert_section()   # normally done at the start of CaSa
        text, keyboard = _ALERT_CONFIG_TEXT, _alert_config_keyboard()
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'Error in config.ini [alerts]: {_safe(error)}')
        return
    await _reply_long_markup(update, text, keyboard)


async def _reply_long_markup(update, text, keyboard):
    # The explanation can exceed one message: buttons go with the last part
    parts = list(_text_chunks(text, 3800))
    for part in parts[:-1]:
        await update.message.reply_text(part, parse_mode='HTML')
    await update.message.reply_text(parts[-1], parse_mode='HTML', reply_markup=keyboard)


async def _cb_alert_config(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Tap in /smart_alert_config: a signal opens its page; there a choice is saved at once; Back = the overview
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    if parts[1] == 'label':   # 'Stocks' / 'Crypto' only names the row
        return
    try:
        if parts[1] == 'back':
            await query.edit_message_text(_ALERT_CONFIG_TEXT, parse_mode='HTML', reply_markup=_alert_config_keyboard())
            return
        key, what = parts[1], parts[2]
        if len(parts) == 4 and what == 'scope' and parts[3] in cl.ALERT_SCOPES:
            cl.set_alert_setting(key, 'scope', parts[3])
        elif len(parts) == 4 and what in ('stock', 'crypto') and parts[3] in cl.ALERT_KINDS:
            cl.set_alert_setting(key, what, parts[3])
        elif len(parts) == 3 and what in ('stock', 'crypto', 'scope'):   # buttons of older messages: next value
            if what == 'scope':
                scope = cl.read_alert_settings(scopes=True)[key]
                cl.set_alert_setting(key, 'scope', 'portfolio_only' if scope == 'all' else 'all')
            else:
                stock, crypto = cl.read_alert_settings()[key]
                kinds = cl.ALERT_KINDS
                current = stock if what == 'stock' else crypto
                cl.set_alert_setting(key, what, kinds[(kinds.index(current) + 1) % len(kinds)])
        text, keyboard = _alert_detail(key)
    except (OSError, ValueError, KeyError, IndexError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}\nNot changed.')
        return
    await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)


async def _cmd_event(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /event_alert: show upcoming dates; /event_alert <symbol> <DD/MM/YYYY> <description>: add a date
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    try:
        if not context.args:
            # like /plan_alert: every event in its own box, the buttons below the last message
            today = datetime.now().date()
            upcoming, problems = _upcoming_events()
            row = [InlineKeyboardButton('➕ Add event', callback_data='evg|add')]
            if upcoming or problems:
                row.append(InlineKeyboardButton('🗑 Delete event', callback_data='evg|del'))
            messages, current = [], '<b>Events</b>' if upcoming else 'No upcoming events.'
            for box in [_event_box(event, today) for event in upcoming] + _problem_boxes(problems, 'event'):
                if func.telegram_length(current + '\n\n' + box) > 4000:
                    messages.append(current)
                    current = box
                else:
                    current += '\n\n' + box
            messages.append(current)
            for number, text in enumerate(messages):
                last = number == len(messages) - 1
                await update.message.reply_text(text, parse_mode='HTML',
                                                reply_markup=InlineKeyboardMarkup([row, [_BACK_ALERTS]]) if last else None)
            return
        # also a dates block copied from a Guide answer: the asset, then one date per line
        words = [word for word in context.args if word.strip('`')]
        _, symbol, name, rest = _find_asset(words, allow_rest=True)
        try:
            items = cl.split_event_lines(' '.join(rest))
        except ValueError:
            await update.message.reply_text(EVENT_FORMAT)
            return
        if len(items) == 1:
            _, name, date = cl.add_event(symbol, *items[0])
        else:
            results = cl.add_events(symbol, items)
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'Error: {_safe(error)}\nNot saved.')
        return
    if len(items) == 1:
        await update.message.reply_text(_event_saved(app, name, date))
        return
    if any(result == 'saved' and date == f"{datetime.now().date() + timedelta(days=1):%d/%m/%Y}"
           for date, _, result in results):
        _cmdq(app).put({'cmd': 'events'})   # a date tomorrow: reminder and analysis immediately
    await update.message.reply_text(cl.events_saved_text(name, results))


EVENT_FORMAT = ('Format: /event_alert <symbol or name> <DD/MM/YYYY> <description>\n'
                'Example: /event_alert Nvidia 17/11/2026 Q3 earnings after market close\n'
                'Several dates: one per line after the asset (as in the dates block of a Guide answer).')


def _event_when(date, today):
    days = (date - today).days
    return 'today' if days == 0 else 'tomorrow' if days == 1 else f"in {days} days"


def _event_box(event, today):
    """One event for the /event_alert list, like a plan in /plan_alert: name and when in bold, the values in a box."""
    lines = [f"date  = {event['date']:%A, %d/%m/%Y}"] + ([f"event = {event['text']}"] if event['text'] else [])
    return (f"<b>{html.escape(event['name'])}</b> – {_event_when(event['date'], today)}\n"
            f"<pre>{html.escape(chr(10).join(lines))}</pre>")


def _event_saved(app, name, date):
    """Answer after saving an event (typed /event_alert or the guided ➕ Add event)."""
    days_left = (date - datetime.now().date()).days
    if days_left == 1:
        _cmdq(app).put({'cmd': 'events'})   # event tomorrow: reminder and analysis immediately
        when = 'The event is tomorrow: reminder and daily analysis follow shortly.'
    elif days_left == 0:
        when = 'The event is today: no reminder (reminders come one day before).'
    else:
        when = f'Reminder with daily analysis one day before the event at {cl.reminder_time()}.'
    return f"Event saved: {date:%d/%m/%Y} {name}\n{when}"


# ── Guided event: asset -> date -> description -> save (state in context.user_data['event']) ──
_EVENT_CANCEL = [InlineKeyboardButton('✖ Cancel', callback_data='evg|cancel')]
_EVENT_QUESTIONS = {'date': 'Date of the event (DD/MM/YYYY, e.g. 17/12/2026)? Send it as a message.',
                    'text': 'Description (e.g. "Q3 earnings after market close")? Send it as a message.'}


async def _cb_event_guided(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Buttons of /event_alert: ➕ Add event (guided), 🗑 Delete event, cancel
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    action = parts[1]
    if action in ('list', 'o'):   # /notifications: the short list, one entry of it
        await _show_page(query, *((_dates_view,) if action == 'list' else (_entry_view, 'evg', query.data.split('|', 2)[2])))
        return
    try:
        if action == 'add':
            context.user_data.pop('trade', None)   # only one guided input at a time
            context.user_data.pop('plan', None)
            await query.edit_message_text('New event: for which asset?',
                                          reply_markup=_asset_keyboard(cl.read_assets(), 'evg|asset', cancel=False))
            await query.message.reply_text('Or cancel:', reply_markup=InlineKeyboardMarkup([_EVENT_CANCEL]))
        elif action == 'del':
            upcoming, problems = _upcoming_events()
            upcoming += problems   # also one whose asset was deleted
            # one button per event (Telegram allows at most 64 bytes of button data)
            buttons = [[InlineKeyboardButton(f"🗑 {_event_label(event, '%d/%m')}",
                                             callback_data=f"evd|{event['key']}")]
                       for event in upcoming if len(f"evdy|{event['key']}".encode()) <= 64]
            if buttons:
                buttons.append([InlineKeyboardButton('✖ Cancel', callback_data='evdn|')])
            await query.edit_message_text('Delete which event?' if buttons else 'No events to delete.',
                                          reply_markup=InlineKeyboardMarkup(buttons) if buttons else None)
        elif action == 'cancel':
            context.user_data.pop('event', None)
            await query.edit_message_text('Cancelled. No event saved.')
        elif action == 'asset':
            asset_type, symbol = parts[2], parts[3]
            name = cl.read_assets().get((asset_type, symbol), symbol)
            context.user_data['event'] = {'symbol': symbol, 'name': name, 'step': 'date'}
            await query.edit_message_text(f"New event: {name}")
            await query.message.reply_text(_EVENT_QUESTIONS['date'],
                                           reply_markup=InlineKeyboardMarkup([_EVENT_CANCEL]))
    except (OSError, ValueError, configparser.Error) as error:
        await query.message.reply_text(f'Error: {_safe(error)}')


async def _on_event_text(update, context, event):
    """Typed answers during the guided event: date, then description (then saved)."""
    text = ' '.join(update.message.text.split())
    keyboard = InlineKeyboardMarkup([_EVENT_CANCEL])
    if event['step'] == 'date':
        try:
            date = datetime.strptime(text.replace('.', '/'), '%d/%m/%Y').date()
            if date < datetime.now().date():
                raise ValueError('The date is in the past.')
        except ValueError as error:
            message = _safe(error) if 'past' in str(error) else f"Invalid date '{text}' (format DD/MM/YYYY)."
            await update.message.reply_text(f'{message}\nPlease try again.', reply_markup=keyboard)
            return
        event.update(date=f"{date:%d/%m/%Y}", step='text')
        await update.message.reply_text(_EVENT_QUESTIONS['text'], reply_markup=keyboard)
        return
    try:
        _, name, date = cl.add_event(event['symbol'], event['date'], text)
    except (OSError, ValueError, configparser.Error) as error:
        context.user_data.pop('event', None)
        await update.message.reply_text(f'Error: {_safe(error)}\nNot saved.')
        return
    context.user_data.pop('event', None)
    await update.message.reply_text(_event_saved(context.application, name, date))


async def _cb_event_delete(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # 🗑 in a list of dates: first ask, then delete (protects against an accidental tap). evd, evdy, evdn end in the short
    # list of /notifications, so that the next one can follow (the user, 25/12/2026); evdel...: buttons of older messages
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    action, _, key = query.data.partition('|')
    in_list = not action.startswith('evdel')

    async def done(text):
        await (_show_page(query, _dates_view, note=text) if in_list else query.edit_message_text(text))
    if action in ('evdn', 'evdelno'):
        await done('Not deleted.')
        return
    try:
        problems = []
        event = next((e for e in cl.read_events(problems=problems) + problems if e['key'] == key), None)
        if event is None:   # also a quick second tap on "Yes, delete"
            await done('This event no longer exists (already deleted).')
            return
        if action in ('evd', 'evdel'):
            text = f" – {event['text']}" if event['text'] and event not in problems else ''
            yes, no = ('evdy', 'evdn') if in_list else ('evdelok', 'evdelno')
            keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('Yes, delete', callback_data=f'{yes}|{key}'),
                                              InlineKeyboardButton('Cancel', callback_data=f'{no}|')]])
            await query.edit_message_text(f"Delete this event?\n{_event_label(event)}{text}",
                                          reply_markup=keyboard)
            return
        cl.delete_event(key)   # "Yes, delete"
    except (OSError, ValueError, configparser.Error) as error:
        await done(f'Error: {_safe(error)}\nNot deleted.')
        return
    await done(f'Event deleted: {_event_label(event)}')


def _event_label(event, form='%d/%m/%Y'):
    """'31/12/2026 Nvidia'; only the name for a faulty entry without a readable date."""
    return f"{event['date']:{form}} {event['name']}" if event['date'] else event['name']


def _problem_boxes(problems, kind):
    """The plans or dates CaSa leaves out, below the others: what is wrong and what to do."""
    boxes = []
    for problem in problems:
        if not problem['done']:
            title, text = cl.entry_problem_text(problem, kind)
            boxes.append(f"<b>{html.escape(title)}</b>\n{html.escape(text)}")
    return boxes


PLAN_FORMAT = ('Format: /plan_alert <symbol or name> <buy-zone> <sell-zone> <stop-plan> <note>\n'
               '- for a value you do not use, e.g. no stop-plan: ... 312.15 358.93 - note\n'
               'Example: /plan_alert TSMC 312.15 358.93 305 1/4 of the position after a rebound\n'
               'Or send the whole /plan_alert block of an AI answer (🤖 Guide (File)), also with the 5-year view.\n'
               'A plan that sleeps until a day (no check, no message before it; only without holdings): add '
               'active-from = DD/MM/YYYY, e.g. /plan_alert TSMC 312.15 358.93 305 active-from = 11/03/2027\n'
               'A message "Breakout" after the first daily close above a price (needs a stop-plan below it): add '
               'break-above = <price>, e.g. /plan_alert TSMC - 358.93 305 break-above = 330')
_BREAK_ABOVE = re.compile(r'(?<![\w-])break-above\s*=\s*(\S*)', re.IGNORECASE)
_ACTIVE_FROM = re.compile(r'(?<![\w-])active-from\s*=\s*(\S*)', re.IGNORECASE)


def _plan_status(plan):
    """The status of a plan in words; a plan saved with active-from sleeps until its day."""
    sleeps = cl.plan_sleep_text(plan)
    if sleeps:
        return f"💤 {sleeps} (no check before that day)"
    status = _PLAN_STATUS_TEXT[plan['status']]
    if plan['status'] == 'ended':
        status += plan['status_text'][len('ended'):]
    elif plan['status'] == 'turn_up' and plan.get('break_done'):
        status = '🔼 closed above break-above'
    return status
_PLAN_STATUS_TEXT = {'waiting': '⏳ waiting', 'buy_zone': '🟢 in the buy-zone', 'turn_up': '🔼 turned up after the buy-zone',
                     'target': '💰 at the sell-zone',
                     'ended': '⛔ ended'}


def _plan_line(plan):
    status = _plan_status(plan)
    note = f"\n   {plan['note']}" if plan['note'] else ''
    prices = cl.plan_text(plan) or 'no 3-month plan'
    long_term = cl.plan_long_text(plan)
    long_term = f"\n   {long_term}" if long_term else ''
    return f"• {plan['name']} – {status}\n   {prices}{note}{long_term}"


def _plan_box(plan):
    """One plan for the /plan_alert list: name and status in bold, the values in a box like in planalert.ini
    (only the fields that are filled in)."""
    status = _plan_status(plan)
    zone_top = cl.plan_zone_top(plan)
    fields = [('buy-zone', None if zone_top is None else f"{zone_top:.2f}"),
              ('sell-zone', None if plan['target'] is None else f"{plan['target']:.2f}"),
              ('stop-plan', None if plan['stop'] is None else f"{plan['stop']:.2f} (daily close)"),
              ('break-above', None if plan.get('break_above') is None else f"{plan['break_above']:.2f} (daily close)"),
              ('note', plan['note'] or None),
              ('thesis-5y', plan.get('thesis') or None),
              ('breaks-if', ', '.join(plan.get('breaks') or []) or None),
              ('review', f"{plan['review']:%d/%m/%Y}" if plan.get('review') else None),
              ('long-status', plan.get('long_status') or None)]
    lines = [f"{key:<9} = {value}" for key, value in fields if value]
    return (f"<b>{html.escape(plan['name'])}</b> – {html.escape(status)}\n"
            f"<pre>{html.escape(chr(10).join(lines) or 'no values')}</pre>")


def _new_number():
    """For a Save button: it stands for one content, once. An older button never saves what came after it."""
    return f'{time.time_ns():x}'


def _strategy_now():
    return cl.read_targets(), cl.read_own(), cl.read_risk_profile()


async def _ask_plan(message, user_data, text, new, old, yes, no):
    """Shows a plan and saves it only after a tap (plg|replace, plg|keep). Every question has a number of its own: with several
    blocks pasted one after the other, a button saves the plan it stands below."""
    asked, number = user_data.setdefault('plans_asked', {}), _new_number()
    asked[number] = dict(new, base=cl.plan_signature(old))
    for key in list(asked)[:-20]:
        del asked[key]
    await message.reply_text(text, reply_markup=InlineKeyboardMarkup([[
        InlineKeyboardButton(yes, callback_data=f'plg|replace|{number}'), InlineKeyboardButton(no[0], callback_data=f'plg|{no[1]}|{number}')]]))


async def _cmd_plan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /plan_alert: show plans (with 🗑 to delete); /plan_alert <asset> <buy-zone> <sell-zone> <stop-plan> <note>: save one;
    # also the block of an AI answer to 🤖 Guide (File): "/plan_alert <asset>", then "buy-zone = ..." with the 5-year view.
    # A block is shown first and saved with a tap (26/12/2026): nobody typed its prices, a website may have put them there
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    args = context.args or []
    try:
        if not args:
            problems = []
            plans = cl.read_plans(problems=problems)
            row = [InlineKeyboardButton('➕ Add plan', callback_data='plg|add')]
            if plans or problems:
                row.append(InlineKeyboardButton('🗑 Delete plan', callback_data='plg|del'))
            # every plan in its own box; several messages when they do not fit into one (4096 characters),
            # the buttons below the last one
            messages, current = [], '<b>Plan alerts</b>' if plans else 'No plan alerts yet.'
            for box in [_plan_box(plan) for plan in plans] + _problem_boxes(problems, 'plan'):
                if func.telegram_length(current + '\n\n' + box) > 4000:
                    messages.append(current)
                    current = box
                else:
                    current += '\n\n' + box
            messages.append(current)
            for number, text in enumerate(messages):
                last = number == len(messages) - 1
                await update.message.reply_text(text, parse_mode='HTML',
                                                reply_markup=InlineKeyboardMarkup([row, [_BACK_ALERTS]]) if last else None)
            return
        block = cl.split_plan_command(update.message.text or '')
        if block:
            asset_type, symbol, asset_name, _ = _find_asset(block[0])
            values = cl.parse_plan_block(block[1])
            new = {'symbol': symbol, 'support': values['support'], 'max_entry': 0.0, 'target': values['target'],
                   'stop': values['stop'], 'note': values['note'], 'thesis': values['thesis'] or None,
                   'breaks': values['breaks'], 'active_from': values['active_from'],
                   'break_above': values['break_above']}
        else:
            asset_type, symbol, _, rest = _find_asset(list(args), allow_rest=True)
            if len(rest) < 3:
                await update.message.reply_text(PLAN_FORMAT)
                return
            value = lambda text: None if text.strip() in ('-', '') else cl.parse_price(text)
            support, target, stop = value(rest[0]), value(rest[1]), value(rest[2])
            cl.check_plan(support, 0, target, stop)
            note = ' '.join(rest[3:])
            found = _ACTIVE_FROM.search(note)   # "active-from = 11/03/2027" anywhere behind the three prices
            active_from = cl.parse_active_from(found.group(1)) if found else None
            if found and active_from is None and not found.group(1).strip('<>- '):
                raise ValueError('active-from needs a date (format DD/MM/YYYY).')
            found = _BREAK_ABOVE.search(note)   # "break-above = 330" anywhere behind the three prices
            break_above = cl.parse_price(found.group(1)) if found else None
            note = ' '.join(_BREAK_ABOVE.sub(' ', _ACTIVE_FROM.sub(' ', note)).split())
            new = {'symbol': symbol, 'support': support, 'max_entry': 0.0, 'target': target, 'stop': stop,
                   'note': note, 'thesis': None, 'breaks': None, 'active_from': active_from,
                   'break_above': break_above}
        # a plan can only sleep for an asset you do not hold: said before any question
        cl.check_active_from(asset_type, symbol, new['support'], new['active_from'])
        if new['break_above'] is not None:   # a breakout that already happened is said before saving
            try:
                now = await asyncio.to_thread(func.current_price, symbol.upper() if asset_type == 'stock' else symbol,
                                              asset_type)
            except Exception:
                now = None
            cl.check_break_above(new['support'], 0, new['target'], new['stop'], new['break_above'], price=now)
        # an active plan is never replaced silently: the same plan again saves nothing (start and status
        # stay), a different one shows old -> new and asks
        old = next((p for p in cl.read_plans(problems=[]) if p['symbol'] == symbol.lower()), None)
        if old and old['status'] != 'ended':
            changes = cl.plan_changes(old, new)
            if not changes:
                await update.message.reply_text(f"Plan unchanged: {old['name']} already has exactly this plan. "
                                                "Nothing saved.")
                return
            starts = (f"it sleeps until {new['active_from']:%d/%m/%Y}" if new['active_from']
                      else 'it starts again today')
            await _ask_plan(update.message, context.user_data, f"This replaces your current plan for {old['name']} ({starts}):\n" + '\n'.join(changes),
                            new, old, '✅ Replace plan', ('Keep the old plan', 'keep'))
            return
        if block:
            lines = [f'New plan for {asset_name}, not saved yet:', cl.plan_text(new) or 'no 3-month plan',
                     f"Note: {new['note']}" if new['note'] else '', cl.plan_long_text(new)]
            try:
                now = await asyncio.to_thread(func.current_price, symbol.upper() if asset_type == 'stock' else symbol, asset_type)
                lines.append(f'Current price {func.format_euro(now)}.')
            except Exception:
                pass   # only an extra
            if new['active_from']:
                lines.append(f"The plan sleeps until {new['active_from']:%d/%m/%Y}.")
            await _ask_plan(update.message, context.user_data, '\n'.join(filter(None, lines)) + '\n\nCompare the prices with the answer of the AI. Save?',
                            new, old, '✔ Save', ('✖ Cancel', 'drop'))
            return
        name, _, replaced = cl.add_plan(symbol, new['support'], 0, new['target'], new['stop'], new['note'],
                                        thesis=new['thesis'], breaks=new['breaks'],
                                        active_from=new['active_from'], break_above=new['break_above'])
    except (OSError, ValueError, configparser.Error) as error:
        await _reply_long(update, f'Error: {_safe(error)}\nNot saved.\n\n{PLAN_FORMAT}')
        return
    plan = next(p for p in cl.read_plans(problems=[]) if p['symbol'] == symbol.lower())
    prices = cl.plan_text(plan)
    text = '\n'.join(part for part in (f"Plan {'replaced' if replaced else 'saved'}: {name}",
                                       prices or 'no 3-month plan', cl.plan_long_text(plan)) if part)
    try:
        now = await asyncio.to_thread(func.current_price, symbol.upper() if asset_type == 'stock' else symbol,
                                      asset_type)
        text += f"\nCurrent price {func.format_euro(now)}."
    except Exception:
        pass   # only an extra: the plan is saved
    sleeps = cl.plan_sleep_text(plan)
    if sleeps:
        text += (f"\nThe plan {sleeps}: CaSa checks no price and sends no message before that day. On that day "
                 f"you get \"Plan active\" with the price; a daily close below the stop-plan ends it at once.")
    elif prices:
        text += ('\nBuy-zone and sell-zone are checked every hour (stocks Mon–Fri from 08:00), '
                 'the stop-plan with the daily close.')
    if plan.get('break_above') is not None:
        text += ('\nBreak-above: "Breakout" comes after the first daily close above it. It is your own level; '
                 'CaSa keeps it next to planalert.ini, so change it here in Telegram.')
    _cmdq(app).put({'cmd': 'plan_alerts'})   # zone or target may already be reached: check right away
    await update.message.reply_text(text)


async def _cb_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "⬆ Update now" / "Later" below the message about a new CaSa version
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    action, _, version = query.data.partition('|')
    if action == 'updback':
        # "↩ Back to stable" below /update while a beta runs: a question first, an older version is a step back
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('Yes, go back', callback_data=f'updbackok|{version}'),
                                          InlineKeyboardButton('Cancel', callback_data='updno|')]])
        await query.message.reply_text(
            f"Go back to the stable version {html.escape(version.lstrip('v'))}?\n"
            "• What the beta added is gone until the next stable version.\n"
            "• Your files stay. A file the beta changed is not changed back; the Guide journal can pause "
            "until the next update.\n"
            "• Beta versions are switched off (config.ini [beta] betaupdates = no), so that the update check does "
            "not offer the beta again.", reply_markup=keyboard)
        return
    if action == 'updno':
        status = 'Not updated. Later: /update, or casa-update on the Pi.'
    elif action == 'updbackok':
        try:
            cl.set_beta_setting('betaupdates', False)
            note = 'Beta versions are off.'
        except (OSError, ValueError) as error:
            note = f'betaupdates could not be switched off ({_safe(error)}): set it to no in config.ini yourself.'
        takes = func.update_time(version)   # before the update starts: it changes the packages
        _cmdq(context.application).put({'cmd': 'update', 'version': version, 'back': True})
        status = (f"⏳ Going back to {html.escape(version.lstrip('v'))} … usually {takes}. "
                  f"Please do not switch the device off. The start message follows. {html.escape(note)}")
    else:
        takes = func.update_time(version)
        _cmdq(context.application).put({'cmd': 'update', 'version': version})
        name = version.removeprefix('beta-').lstrip('v')
        status = (f"⏳ Updating to {html.escape(name)} … usually {takes}. "
                  f"Please do not switch the device off. The start message follows.")
    # the message itself says what happens, without the buttons (no second tap) - no extra message (the user's
    # wish 20/12/2026: an update sends two messages, this one and the start message with the result)
    try:
        await query.edit_message_text(f"{query.message.text_html}\n\n{status}", parse_mode='HTML',
                                      link_preview_options=LinkPreviewOptions(is_disabled=True))
    except BadRequest:   # e.g. too old to change: the buttons go, the status as a reply
        await query.edit_message_reply_markup(reply_markup=None)
        await query.message.reply_text(status, parse_mode='HTML')


# ── Guided plan: asset -> buy-zone -> sell-zone -> stop-plan -> note -> save (state in context.user_data) ──
# (in the program: support = buy-zone, target = sell-zone, stop = stop-plan)
_PLAN_CANCEL = [InlineKeyboardButton('✖ Cancel', callback_data='plg|cancel')]
_PLAN_QUESTIONS = {
    'support': 'Buy-zone: you want to buy at or below which price in € (e.g. 312.15)? Send it as a message, '
               'or Skip for a plan with a sell-zone only.',
    'target': 'Sell-zone: take partial profits at or above which price in €? Send it as a message, or Skip.',
    'stop': 'Stop-plan: a daily close below which price in € ends the plan? Send it as a message, or Skip.',
    'note': 'Your note (tranche size, conditions, e.g. "1/4 after a rebound")? Send it as a message, or Skip.\n'
            'It goes into the AI request for this asset. Do not write names, account numbers or amounts here.',
}


def _plan_step_keyboard(step):
    skip = [InlineKeyboardButton('Skip', callback_data=f'plg|skip|{step}')]
    return InlineKeyboardMarkup([skip, _PLAN_CANCEL])


async def _plan_ask(message, user_data, plan, step):
    """Next question of the guided plan."""
    plan['step'] = step
    if step == 'confirm':
        try:
            cl.check_plan(plan['support'], plan['max_entry'], plan['target'], plan['stop'])
        except ValueError as error:
            plan.update(support=None, max_entry=0.0, target=None, stop=None)
            await message.reply_text(f'{_safe(error)}\nPlease enter the prices again.')
            await _plan_ask(message, user_data, plan, 'support')
            return
        user_data.pop('plan', None)   # nothing to type any more: the button has it all
        new = dict({key: plan[key] for key in ('symbol', 'support', 'max_entry', 'target', 'stop', 'note')}, thesis=None, breaks=None)
        old = next((p for p in cl.read_plans(problems=[]) if p['symbol'] == plan['symbol'].lower()), None)
        text = f"Plan for {plan['name']}:\n{cl.plan_text(new)}"
        if plan['note']:
            text += f"\nNote: {plan['note']}"
        if old:
            text += '\n\nThis replaces the current plan of this asset.'
        await _ask_plan(message, user_data, text + '\n\nSave?', new, old, '✔ Save', ('✖ Cancel', 'drop'))
    else:
        await message.reply_text(_PLAN_QUESTIONS[step], reply_markup=_plan_step_keyboard(step))


_PLAN_NEXT = {'support': 'target', 'target': 'stop', 'stop': 'note', 'note': 'confirm'}


async def _cb_plan_guided(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Buttons of /plan_alert: ➕ Add plan (guided), 🗑 Delete plan, and the steps of the guided input
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    action = parts[1]
    if action in ('list', 'o'):   # /notifications: the short list, one entry of it
        await _show_page(query, *((_plans_view,) if action == 'list' else (_entry_view, 'plg', query.data.split('|', 2)[2])))
        return
    plan = context.user_data.get('plan')
    try:
        if action == 'add':
            context.user_data.pop('trade', None)   # only one guided input at a time
            context.user_data.pop('event', None)
            await query.edit_message_text('New plan: for which asset?',
                                          reply_markup=_asset_keyboard(cl.read_assets(), 'plg|asset', cancel=False))
            await query.message.reply_text('Or cancel:', reply_markup=InlineKeyboardMarkup([_PLAN_CANCEL]))
        elif action == 'del':
            problems = []
            plans = cl.read_plans(problems=problems) + problems   # also one whose asset was deleted
            buttons = [[InlineKeyboardButton(f"🗑 {p['name']}", callback_data=f"pld|{p['key']}")] for p in plans
                       if len(f"pldy|{p['key']}".encode()) <= 64]
            if buttons:
                buttons.append([InlineKeyboardButton('✖ Cancel', callback_data='pldn|')])
            await query.edit_message_text('Delete which plan?' if buttons else 'No plans to delete.',
                                          reply_markup=InlineKeyboardMarkup(buttons) if buttons else None)
        elif action == 'cancel':
            context.user_data.pop('plan', None)
            await query.edit_message_text('Cancelled. No plan saved.')
        elif action == 'asset':
            asset_type, symbol = parts[2], parts[3]
            name = cl.read_assets().get((asset_type, symbol), symbol)
            plan = {'type': asset_type, 'symbol': symbol, 'name': name, 'support': None, 'max_entry': 0.0,
                    'target': None, 'stop': None, 'note': ''}
            context.user_data['plan'] = plan
            try:
                now = await asyncio.to_thread(func.current_price, symbol.upper() if asset_type == 'stock' else symbol,
                                              asset_type)
                price = f"Current price: {func.format_euro(now)}"
            except Exception:
                price = 'Current price not available right now.'
            await query.edit_message_text(f"New plan: {name}\n{price}")
            await _plan_ask(query.message, context.user_data, plan, 'support')
        elif action in ('replace', 'keep', 'drop'):   # the answer to a question of /plan_alert (_ask_plan)
            new = context.user_data.get('plans_asked', {}).pop(parts[2] if len(parts) > 2 else '', None)
            if new is None:
                await query.edit_message_text('This question is no longer active. Send the plan again.')
            elif action == 'keep':
                await query.edit_message_text('Nothing changed: your plan stays as it is.')
            elif action == 'drop':
                await query.edit_message_text('Cancelled. No plan saved.')
            else:
                saved = next((p for p in cl.read_plans(problems=[]) if p['symbol'] == new['symbol'].lower()), None)
                if cl.plan_signature(saved) != new['base']:   # changed in between (e.g. by a Guide answer)
                    await query.edit_message_text('Not saved: your plan was changed in the meantime. '
                                                  'Show it with /plan_alert and send the new plan again.')
                    return
                name, _, replaced = cl.add_plan(new['symbol'], new['support'], 0, new['target'], new['stop'], new['note'],
                                         thesis=new['thesis'], breaks=new['breaks'],
                                         active_from=new.get('active_from'), break_above=new.get('break_above'))
                _cmdq(context.application).put({'cmd': 'plan_alerts'})   # zone or target may already be reached
                saved = next(p for p in cl.read_plans(problems=[]) if p['symbol'] == new['symbol'].lower())
                sleeps = cl.plan_sleep_text(saved)
                await query.edit_message_text(f"Plan {'replaced' if replaced else 'saved'}: {name}\n{cl.plan_text(saved) or 'no 3-month plan'}"
                                              + (f"\nThe plan {sleeps}." if sleeps else ''))
        elif not plan or action == 'save':   # save: a button from before 26/12/2026
            await query.edit_message_text('This input is no longer active. Start again with /plan_alert.')
        elif action == 'skip':
            await query.edit_message_reply_markup(reply_markup=None)
            step = parts[2]
            await _plan_ask(query.message, context.user_data, plan, _PLAN_NEXT[step])
    except (OSError, ValueError, configparser.Error) as error:
        await query.message.reply_text(f'Error: {_safe(error)}')


async def _on_plan_text(update, context, plan):
    """Typed answers during the guided plan: prices and note."""
    text = update.message.text.strip()
    step = plan['step']
    try:
        if step == 'note':
            plan['note'] = ' '.join(text.split())
        elif step in ('support', 'target', 'stop'):
            plan[step] = cl.parse_price(text)
        else:
            return
    except ValueError as error:
        await update.message.reply_text(f'{_safe(error)}\nPlease try again.', reply_markup=_plan_step_keyboard(step))
        return
    await _plan_ask(update.message, context.user_data, plan, _PLAN_NEXT[step])


async def _show(query, text, reply_markup=None):
    """Answer to a button: a text message is changed; below a chart (photo) a new message follows and
    the chart with its analysis stays."""
    message = getattr(query, 'message', None)
    if message is not None and getattr(message, 'photo', None):
        await message.reply_text(text, reply_markup=reply_markup)
    else:
        await query.edit_message_text(text, reply_markup=reply_markup)


async def _cb_plan_delete(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # 🗑 in a list of plans or below a plan alert: first ask, then delete. pld, pldy, pldn end in the short list of
    # /notifications, so that the next one can follow (the user, 25/12/2026); pldel... (below an alert) keep the alert's place
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    action, _, key = query.data.partition('|')
    in_list = not action.startswith('pldel')

    async def done(text):
        await (_show_page(query, _plans_view, note=text) if in_list else _show(query, text))
    if action == 'pldelno':
        await query.edit_message_text('Not deleted.')
        return
    if action == 'pldn':
        await done('Not deleted.')
        return
    try:
        problems = []
        plan = next((p for p in cl.read_plans(problems=problems) + problems if p['key'].lower() == key.lower()), None)
        if plan is None:   # also a quick second tap on "Yes, delete"
            await done('This plan no longer exists (already deleted).')
            return
        if action in ('pld', 'pldel'):
            yes, no = ('pldy', 'pldn') if in_list else ('pldelok', 'pldelno')
            keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('Yes, delete', callback_data=f'{yes}|{key}'),
                                              InlineKeyboardButton('Cancel', callback_data=f'{no}|')]])
            await _show(query, f"Delete this plan?\n{plan['name'] if plan in problems else _plan_line(plan)}", reply_markup=keyboard)
            return
        cl.delete_plan(key)   # "Yes, delete"
    except (OSError, ValueError, configparser.Error) as error:
        await done(f'Error: {_safe(error)}\nNot deleted.')
        return
    await done(f"Plan deleted: {plan['name']}")



async def _cmd_restart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = context.application
    if not _authorized(update, app.bot_data["chat_id"]):  # type: ignore[index]
        return

    _cmdq(app).put({"cmd": "restart_main"})
    await update.message.reply_text("Restarting the main program …")


async def _save_trade(update, context, action):
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    # The name may have several words ("Example Software"): the fixed values are counted from the end
    # crypto|stock is optional (taken from assets.ini, still accepted for the old format)
    tail = 3 if action == 'buy' else 2   # amount, quantity [, date]
    args = list(context.args or [])
    if len(args) <= tail:
        # no or incomplete input: ask step by step with buttons instead of showing the format
        await _start_guided_trade(update.message, context, action)
        return
    words, (amount_text, qty_text, *date_arg) = args[:-tail], args[-tail:]
    words, types = _split_type(words)
    try:
        asset_type, symbol, name, _ = _find_asset(words, types)
    except (OSError, configparser.Error, ValueError) as error:
        await _start_guided_trade(update.message, context, action, note=f'{_safe(error)}\n')
        return
    date = date_arg[0] if action == 'buy' else datetime.now().strftime('%d/%m/%Y')
    try:
        if not _valid_date(date):
            raise ValueError('Invalid date or date in the future. Format: DD/MM/YYYY.')
        amount, qty = cl.valid_numbers(amount_text, qty_text)
        symbol = symbol.lower() if asset_type == 'crypto' else symbol.upper()
        row = _append_transaction(asset_type, symbol, name, action, amount, qty, date)
    except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
        await _reply_long(update, f'Error: {_safe(error)}\nTransaction not saved.')
        return
    await _trade_saved(update.message, context, row)


async def _cmd_buy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _save_trade(update, context, 'buy')


async def _cmd_sell(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _save_trade(update, context, 'sell')


_RECORD = {'buy': _cmd_buy, 'sell': _cmd_sell}   # sellall is added below its function


async def _cmd_record(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /record: buttons Buy / Sell (Record full sale stands behind Sell); /record buy|sell|sellall <...>: directly as before /buy, /sell, /sellall
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    args = list(context.args or [])
    action = args[0].lower() if args else ''
    if action in _RECORD:
        inner = types.SimpleNamespace(args=args[1:], application=context.application,
                                      user_data=context.user_data, bot_data=context.bot_data)
        await _RECORD[action](update, inner)
        return
    keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('🟢 Buy', callback_data='rec|buy'),
                                      InlineKeyboardButton('🔴 Sell', callback_data='rec|sell')],
                                     [InlineKeyboardButton('✖ Cancel', callback_data='rec|cancel')]])
    text = 'What do you want to record?'
    if action:
        text = f"Unknown: {args[0]}. Use buy, sell or sellall, e.g. /record buy Qualcomm 300 2\n{text}"
    await update.message.reply_text(text, reply_markup=keyboard)


async def _cb_record(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Button from /record: start the chosen input like /record buy, /record sell or /record sellall
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    action = parts[1]
    if action not in _RECORD:
        await query.edit_message_text('Nothing recorded.')
        return
    if len(parts) == 4:
        # below a plan alert: the asset is already known, the chart message stays
        asset_type, symbol = parts[2], parts[3]
        if action == 'sellall':
            await _run_command(_cmd_sellall, update, context, [symbol])
        else:
            await _start_trade_for_asset(query.message, context, action, asset_type, symbol)
        return
    await query.edit_message_text({'buy': 'Record a buy', 'sell': 'Record a sell',
                                   'sellall': 'Record a full sale'}[action])
    await _run_command(_RECORD[action], update, context)


# /notifications: everything that makes CaSa write to you, behind one menu item. One button per row with its state, the
# explanation is on the page behind it; the pages open in the same message (the user, 25/12/2026: _alerts_view)
ALERT_MENU_TITLE = 'Notifications – what should CaSa tell you about?'
SETTINGS_MENU_TITLE = '⚙️ Settings'
# the way back from a page of a menu, and out of a choice (_cb_nav)
_BACK_ALERTS = InlineKeyboardButton('⬅ Back', callback_data='nav|alrt')
_BACK_SETTINGS = InlineKeyboardButton('⬅ Back', callback_data='nav|set')
_BACK_PORTFOLIO = InlineKeyboardButton('⬅ Back', callback_data='nav|pf')
PORTFOLIO_MENU_TITLE = '💼 Portfolio'
_PORTFOLIO_MENU = {'overview': ('Profit and loss', 'Today & last 13 weeks', '_cmd_overview'),
                   'transactions': ('Transactions', 'View or record trades', '_cmd_transactions'),
                   'strategy': ('Strategy', 'Your rules and targets', '_cmd_strategy')}
_CLOSE_ROW = [InlineKeyboardButton('✖ Cancel', callback_data='nav|close')]
# the keys are the button data: the buttons of older messages keep working
_ALERT_MENU = {'assets': 'Watchlist', 'signals': 'Signals', 'plans': 'Buy and sell plans', 'dates': 'Dates', 'reports': 'Reports'}


# /settings: status, update, restart and the Telegram pause behind one menu item, as /notifications
_SETTINGS_MENU = {'status': ('Status', 'Check for issues', '_cmd_status'),
                  'update': ('Update', 'Find and install updates', '_cmd_update'),
                  'restart': ('Restart', 'Restart CaSa', '_cmd_restart'),
                  'pause': ('Pause', 'Pause Telegram for PC testing', '_cmd_pause'),
                  'demo': ('Demo', 'Get a sample alert', '_cmd_demo'),
                  'privacy': ('Privacy', 'Hide position values', '_cmd_privacy')}   # and the button for light or dark pictures (_settings_view)


_MENU_LINE = '\n{} · {}'   # a button and its few words; the user's texts and form, 26/12/2026


def _menu_view(title, menu, prefix):
    """Text and buttons of a menu (/portfolio, /settings): the commands as buttons, each with the line that explains it."""
    buttons = [InlineKeyboardButton(label, callback_data=f'{prefix}|{key}') for key, (label, _, _) in menu.items()]
    text = title + ''.join(_MENU_LINE.format(label, line) for label, line, _ in menu.values())
    if len(buttons) <= 3:   # /portfolio: "Profit and loss" is too long for three in a row on a phone
        rows = [buttons[:1], buttons[1:]]
    else:   # at most three buttons in a row
        rows = [buttons[start:start + 3] for start in range(0, len(buttons), 3)]
    return text, InlineKeyboardMarkup(rows)


def _with_problems(state, problems):
    """'4, 1 problem': an entry CaSa leaves out is named on the button."""
    return state + (f", {len(problems)} problem{'s' if len(problems) > 1 else ''}" if problems else '')


def _alert_state(key):
    """The state of one page of /notifications in a few words, for its button."""
    problems = []
    if key == 'assets':
        return f'{len(cl.read_assets(alarm_only=True))} of {len(cl.read_assets())} on'
    if key == 'signals':
        settings = cl.read_alert_settings()
        return f"{sum(kinds != ('off', 'off') for kinds in map(tuple, settings.values()))} of {len(settings)} on"
    if key == 'plans':
        plans = cl.read_plans(problems=problems)
        return _with_problems(str(len(plans) or 'none'), [p for p in problems if not p['done']])
    if key == 'dates':
        dates, problems = _upcoming_events()
        return _with_problems(f'{len(dates)} upcoming' if dates else 'none', problems)
    states = cl.read_reports(problems=problems)
    return _with_problems(f"{sum(state != 'off' for state in states.values())} of {len(states)} on", problems)


def _alerts_view():
    """Text and buttons of /notifications. A file that cannot be read stands on its button and never stops the menu."""
    rows = []
    for key, label in _ALERT_MENU.items():
        try:
            state = _alert_state(key)
        except (OSError, ValueError, KeyError, configparser.Error) as error:
            func.log_print(f'/notifications: the state of {label} cannot be read: {error}')
            state = 'cannot be read'
        rows.append([InlineKeyboardButton(f'{label}: {state}', callback_data=f'alrt|{key}')])
    return ALERT_MENU_TITLE, InlineKeyboardMarkup(rows)


LIST_BUTTONS = 40   # entries with a button of their own on one page (Telegram allows 100 buttons in a message)
_PLAN_SHORT = {'waiting': 'waiting', 'buy_zone': 'in the buy-zone', 'turn_up': 'turned up', 'target': 'at the sell-zone',
               'ended': 'ended'}


def _row_button(name, end, data):
    """One button alone in its row: a long name is shortened, so that the state at its end stays readable."""
    room = BUTTON_ROW - len(end)
    return [InlineKeyboardButton((name if len(name) <= room else name[:room - 1].rstrip() + '…') + end, callback_data=data)]


def _list_view(title, help_line, entries, add, command):
    """A short list for the menu: one button per entry (name, state, button data), then Add and Back. What gets no button
    (too many, or a key longer than the 64 bytes Telegram allows) is counted in the text with the command that shows all."""
    fitting = [entry for entry in entries if len(entry[2].encode()) <= 64][:LIST_BUTTONS]
    text = f'<b>{title}</b>\n{help_line}'
    if len(fitting) < len(entries):
        text += f'\n{len(entries) - len(fitting)} more: {command} shows all.'
    return text, InlineKeyboardMarkup([_row_button(*entry) for entry in fitting] + [[add], [_BACK_ALERTS]])


def _plans_view():
    problems = []
    plans = cl.read_plans(problems=problems)
    entries = []
    for plan in plans:
        state = 'sleeps' if cl.plan_sleep_text(plan) else _PLAN_SHORT[plan['status']]
        if plan['status'] == 'turn_up' and plan.get('break_done'):
            state = 'breakout'
        entries.append((plan['name'], f': {state}', f"plg|o|{plan['key']}"))
    entries = [(p['name'], ': problem', f"plg|o|{p['key']}") for p in problems if not p['done']] + entries
    return _list_view('Buy and sell plans', 'CaSa writes to you when a price turns up after your buy-zone, reaches your sell-zone or closes below your stop.'
                      + ('\nTap a plan to see it.' if entries else '\nNo plan yet.'), entries,
                      InlineKeyboardButton('➕ Add plan', callback_data='plg|add'), '/plan_alert')


def _upcoming_events():
    """(dates from today on, the next one first; the faulty entries that are not over)"""
    today, problems = datetime.now().date(), []
    upcoming = [event for event in cl.read_events(problems=problems) if event['date'] >= today]
    return upcoming, [problem for problem in problems if not problem['done']]


def _dates_view():
    upcoming, problems = _upcoming_events()
    entries = [(p['name'], ': problem', f"evg|o|{p['key']}") for p in problems]
    entries += [(_event_label(event), '', f"evg|o|{event['key']}") for event in upcoming]
    return _list_view('Dates', 'CaSa reminds you one day before a date, with an analysis.'
                      + ('\nTap a date to see it.' if entries else '\nNo date yet.'), entries,
                      InlineKeyboardButton('➕ Add event', callback_data='evg|add'), '/event_alert')


def _entry_view(kind, key):
    """One plan ('plg') or date ('evg') of the short list: the whole entry, Delete, and Back to the list."""
    problems = []
    entries = cl.read_plans(problems=problems) if kind == 'plg' else cl.read_events(problems=problems)
    back = [InlineKeyboardButton('⬅ Back', callback_data=f'{kind}|list')]
    entry = next((e for e in entries if e['key'] == key), None)
    if entry is not None:
        text = _plan_box(entry) if kind == 'plg' else _event_box(entry, datetime.now().date())
    else:
        text = ''.join(_problem_boxes([p for p in problems if p['key'] == key], 'plan' if kind == 'plg' else 'event'))
    if not text:
        return f"This {'plan' if kind == 'plg' else 'date'} no longer exists.", InlineKeyboardMarkup([back])
    delete = InlineKeyboardButton('🗑 Delete', callback_data=f"{'pld' if kind == 'plg' else 'evd'}|{key}")
    return text, InlineKeyboardMarkup([[delete], back])


def _watchlist_view():
    keyboard, count = _alarm_keyboard()
    return (f'<b>Watchlist</b>\nCaSa watches the assets that are on and sends their alarms: {count} of {len(cl.read_assets())}.\n'
            'Tap an asset to switch it on or off. What you hold is checked even when it is off.\n/analyse works for all of them.'), keyboard


def _signals_view():
    cl.ensure_alert_section()   # normally done at the start of CaSa
    return _ALERT_CONFIG_TEXT, _alert_config_keyboard()


def _reports_page():
    text, keyboard = _reports_view()
    return html.escape(text), keyboard


async def _show_page(query, view, *args, note=''):
    """A page of /notifications in the message of the menu (HTML). A file that cannot be read: the reason and the way back.
    note: what just happened, above the page ("Plan deleted: ...")."""
    try:
        text, keyboard = view(*args)
    except (OSError, ValueError, KeyError, configparser.Error) as error:
        text, keyboard = f'Error: {html.escape(_safe(error))}', InlineKeyboardMarkup([[_BACK_ALERTS]])
    text = f'{html.escape(note)}\n\n{text}' if note else text
    await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)


async def _reply_menu(update, title, menu, prefix):
    text, keyboard = _menu_view(title, menu, prefix)
    await update.message.reply_text(text, reply_markup=keyboard)


async def _cb_nav(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "⬅ Back" below a page of /notifications or /settings: the menu again, in the same message; "✖ Cancel" below a
    # choice that starts nothing by itself (an asset, the language of a Guide): the question goes
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    target = query.data.split('|', 1)[1]
    if target == 'alrt':
        text, keyboard = _alerts_view()
    elif target == 'set':
        context.user_data.pop('pause', None)   # the question "how many minutes" is no longer open
        text, keyboard = _settings_view()
    elif target == 'pf':
        context.user_data.pop('strategy', None)   # the question for a target weight is no longer open
        text, keyboard = _menu_view(PORTFOLIO_MENU_TITLE, _PORTFOLIO_MENU, 'pf')
    else:
        text, keyboard = 'Cancelled.', None
    await _show(query, text, reply_markup=keyboard)


async def _run_menu_choice(update, context, title, menu):
    """Button of a menu: the menu message names the choice, then the command answers below it."""
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    choice = menu.get(query.data.split('|', 1)[1])
    if choice is None:
        await query.edit_message_text('Unknown choice.')
        return
    label, _, command = choice
    await query.edit_message_text(f'{title}: {label}')
    await _run_command(globals()[command], update, context)


async def _cmd_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    text, keyboard = _alerts_view()
    await update.message.reply_text(text, reply_markup=keyboard)


async def _cb_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # a button of /notifications: its page opens in the same message, nothing stays behind in the chat
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    view = {'assets': _watchlist_view, 'signals': _signals_view, 'plans': _plans_view, 'dates': _dates_view,
            'reports': _reports_page}.get(query.data.split('|', 1)[1])
    await _show_page(query, view or _alerts_view)


async def _cmd_settings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    text, keyboard = _settings_view()
    await update.message.reply_text(text, reply_markup=keyboard)


async def _cb_settings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _run_menu_choice(update, context, 'Settings', _SETTINGS_MENU)


async def _cb_libs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "🔧 Install tested versions" below /status: the main program installs the package versions of
    # requirements.txt and ends, the service starts CaSa again (main.install_packages)
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    _cmdq(context.application).put({'cmd': 'install_packages'})
    await query.message.reply_text('⏳ Installing the tested package versions … the start message follows in '
                                   f'{func.UPDATE_PACKAGES}. The CaSa version stays the same.')


async def _cmd_report(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /report (in the command menu): the main program knows the version and the packages and sends the message
    # with the link to the form on GitHub and the file casa_report.txt (main.send_report)
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    _cmdq(app).put({'cmd': 'report'})
    await update.message.reply_text('The details for a bug report follow (after a running analysis).')


# ── Reports (/notifications -> Reports): config.ini [reports], each regular message on, silent or off ──
REPORT_STATE_NAMES = {'on': 'On', 'silent': 'Silent', 'off': 'Off'}
REPORT_STATES_LINE = 'On = with sound · Silent = without sound · Off = not sent'
REPORTS_TEXT = ('Reports – the regular messages of CaSa\n' + REPORT_STATES_LINE + '\n\n'
                'Alarms are set under Signals, plan alerts under Buy and sell plans and date reminders under Dates. '
                'A message about a problem always comes.\nTap a message to change it.')


def _reports_view():
    """Text and buttons of the overview: one button per regular message with its setting in words."""
    problems = []
    states = cl.read_reports(problems=problems)
    rows = [[InlineKeyboardButton(f"{cl.REPORTS[key][0]}: {REPORT_STATE_NAMES[states[key]]}",
                                  callback_data=f'rep|{key}|open')] for key in cl.REPORTS]
    text = REPORTS_TEXT + ''.join(f'\n\n⚠ {problem}.\nWhat to do: tap the message below and choose.'
                                  for problem in problems)
    return text, InlineKeyboardMarkup(rows + [[_BACK_ALERTS]])


def _report_detail(key):
    """Text and buttons of one regular message: what it is, when it comes, the three choices with ✓ at the
    current one."""
    label, what, *_rest, while_off = cl.REPORTS[key]
    state = cl.read_reports()[key]
    text = (f"<b>{html.escape(label)}</b> – {html.escape(what)}.\nComes: {html.escape(cl.report_when(key))}.\n\n"
            f"{REPORT_STATES_LINE}.\nA change applies to the next message."
            + (f"\n{html.escape(while_off)}" if while_off else ''))
    row = [InlineKeyboardButton(f"{REPORT_STATE_NAMES[choice]}{' ✓' if choice == state else ''}",
                                callback_data=f'rep|{key}|{choice}') for choice in cl.REPORT_STATES]
    rows = [row]
    if key == 'strategy_check':   # nobody is asked for the language when the file comes by itself
        now = cl.read_review_language()
        text += ("\n\nIn it: your strategy text, also what you wrote about reserves and debts, and for what you hold your share and your profit or loss in percent. It comes "
                 "into this chat only: you give it to an AI app yourself. CaSa needs a few minutes for it.\n\n"
                 "Second row: the language in which the AI answers.")
        rows.append([InlineKeyboardButton(f"{label}{' ✓' if language == now else ''}", callback_data=f'rep|{key}|{language}')
                     for language, label in _GUIDE_LANGUAGES.items()])
    return text, InlineKeyboardMarkup(rows + [[InlineKeyboardButton('⬅ Back', callback_data='rep|back')]])


async def _cmd_reports(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /notifications -> Reports: the regular messages (evening summary, weekly trading result, monthly report, update note)
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    try:
        text, keyboard = _reports_view()
    except (OSError, ValueError, configparser.Error) as error:
        await update.message.reply_text(f'Error in config.ini [reports]: {_safe(error)}')
        return
    await update.message.reply_text(text, reply_markup=keyboard)


async def _cb_reports(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Tap in /notifications -> Reports: a message opens its page; there a choice is saved at once (the main program reads
    # the setting when the message is due); Back = the overview
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    try:
        if parts[1:] == ['back']:
            text, keyboard = _reports_view()
            await query.edit_message_text(text, reply_markup=keyboard)
            return
        key, what = parts[1], parts[2]
        if key == 'strategy_check' and what in cl.REVIEW_LANGUAGES:
            if cl.read_review_language() == what:
                return   # the page shows this choice already
            cl.set_review_language(what)
            what = 'open'
        if key not in cl.REPORTS or what not in cl.REPORT_STATES + ('open',):
            raise ValueError('Unknown choice.')
        if what != 'open':
            problems = []
            same = cl.read_reports(problems=problems)[key] == what
            if same and not any(f'[reports] {key} ' in problem for problem in problems):
                return   # the page shows this choice already
            cl.set_report(key, what)
        text, keyboard = _report_detail(key)
    except (OSError, ValueError, IndexError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}\nNot changed.')
        return
    await query.edit_message_text(text, parse_mode='HTML', reply_markup=keyboard)


# ── Privacy (/settings -> Privacy): config.ini [privacy], one switch for the messages, one for the Guide ──
PRIVACY_LABELS = {'telegram': 'Messages', 'guide': 'Guide request'}
PRIVACY_TEXT = ('Privacy – hide the amounts of your positions\n'
                'Messages: {telegram}\n'
                'Guide request: {guide}\n\n'
                'Hidden means: no quantity, no average cost and no euro amount of a position, percentages '
                'instead. Charts are drawn as for a watched asset, and the weekly trading result is not sent.\n'
                'Not hidden: what you record or ask for with /record and /transactions, and messages already '
                'in this chat.\n'
                'This chat is not end-to-end encrypted: Telegram can read it, whatever you choose here.\n\nTap to switch.')


def _privacy_view():
    privacy = cl.read_privacy()
    words = {key: 'amounts hidden' if privacy[key] else 'amounts shown' for key in cl.PRIVACY_KEYS}
    keyboard = InlineKeyboardMarkup([[InlineKeyboardButton(
        f"{PRIVACY_LABELS[key]}: {'show' if privacy[key] else 'hide'} amounts", callback_data=f'priv|{key}')]
        for key in cl.PRIVACY_KEYS] + [[_BACK_SETTINGS]])
    return PRIVACY_TEXT.format(**words), keyboard


async def _cmd_privacy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    try:
        text, keyboard = _privacy_view()
    except (OSError, ValueError, configparser.Error) as error:
        await update.message.reply_text(f'Error: {_safe(error)}')
        return
    await update.message.reply_text(text, reply_markup=keyboard)


async def _cb_privacy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Tap on a switch: flip it in config.ini, the main program reads it before its next message
    query = update.callback_query
    app = context.application
    await query.answer()
    if not _authorized(update, app.bot_data['chat_id']):
        return
    key = query.data.split('|', 1)[1]
    try:
        if key not in cl.PRIVACY_KEYS:
            raise ValueError('Unknown choice.')
        cl.set_privacy_setting(key, not cl.read_privacy()[key])
        text, keyboard = _privacy_view()
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}\nNot changed.')
        return
    _cmdq(app).put({'cmd': 'reload_privacy'})
    await query.edit_message_text(text, reply_markup=keyboard)


# ── Dark mode / Light mode in /settings: config.ini [pictures], light or dark charts and tables ──
def _settings_view():
    """Text and buttons of /settings. The last button switches the charts and tables at once and names the other mode (the user,
    25/12/2026: no page of its own)."""
    problems = []
    try:
        mode = cl.read_picture_mode(problems=problems)
    except (OSError, ValueError, configparser.Error) as error:   # the menu has to open all the same
        mode = 'light'
        problems.append(f'config.ini could not be read: {_safe(error)}')
    other = 'light' if mode == 'dark' else 'dark'
    label = f'{other.capitalize()} mode'
    text, keyboard = _menu_view(SETTINGS_MENU_TITLE, _SETTINGS_MENU, 'set')
    text += _MENU_LINE.format(label, f'Charts & tables (now {mode})') + ''.join(f'\n\n⚠ {problem}' for problem in problems)
    rows = [list(row) for row in keyboard.inline_keyboard] + [[InlineKeyboardButton(label, callback_data=f'pics|{other}')]]
    return text, InlineKeyboardMarkup(rows)


async def _cb_pictures(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # "Dark mode" / "Light mode" in /settings. The button names the mode it sets: a second tap on an older message changes nothing
    query = update.callback_query
    app = context.application
    await query.answer()
    if not _authorized(update, app.bot_data['chat_id']):
        return
    try:
        cl.set_picture_mode(query.data.split('|', 1)[1])
    except (OSError, ValueError, configparser.Error) as error:
        await query.edit_message_text(f'Error: {_safe(error)}\nNot changed.')
        return
    _cmdq(app).put({'cmd': 'reload_pictures'})
    text, keyboard = _settings_view()
    await _show(query, text, reply_markup=keyboard)


# ── Demo alarm (/demo, /settings -> Demo): a sample alarm after some seconds, to show CaSa or to record it ──
DEMO_DELAYS = (10, 30, 60)   # seconds, as buttons
DEMO_DELAY_MAX = 120         # typed: /demo 45 (main.DEMO_MAX_WAIT)
DEMO_BUTTON_TEXT = {
    'file': "Demo: below a real alarm this button sends the Guide request for the asset as a text file. Give it "
            "to an AI app such as Claude or ChatGPT for a second opinion: the figures, the arguments for and "
            "against and a plan. It costs nothing.",
    'api': "Demo: below a real alarm this button asks Claude directly and answers here in the chat with a short "
           "verdict, the reasons and a plan you can save (needs a Claude API key, billed by Anthropic)."}


async def _queue_demo(message, context, seconds):
    _cmdq(context.application).put({'cmd': 'demo_alarm', 'at': time.time() + seconds})
    await message.reply_text(f"Demo alarm in about {seconds} seconds. It is a sample for a well-known stock, marked "
                             "as a demo: not a real signal and nothing from your portfolio. If an analysis is "
                             "running, it comes after it.")


async def _cmd_demo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/demo [seconds]: a sample alarm after that many seconds (main.demo_alarm). Without seconds it asks."""
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    if context.args:
        try:
            seconds = int(context.args[0].strip().lower().removesuffix('s'))
        except ValueError:
            seconds = -1
        if not 0 <= seconds <= DEMO_DELAY_MAX:
            await update.message.reply_text(f"Seconds from 0 to {DEMO_DELAY_MAX}, e.g. /demo 30")
            return
        await _queue_demo(update.message, context, seconds)
        return
    buttons = [InlineKeyboardButton(f'{seconds} s', callback_data=f'demo|{seconds}') for seconds in DEMO_DELAYS]
    await update.message.reply_text(
        "Demo alarm: after how many seconds? Time to start a recording or to lock the phone.\n"
        "CaSa sends a sample alarm for a well-known stock with its real chart and figures. It is marked as a demo: "
        "the signal did not happen, and nothing from your portfolio is shown.",
        reply_markup=InlineKeyboardMarkup([buttons, [_BACK_SETTINGS, InlineKeyboardButton('✖ Cancel', callback_data='demo|cancel')]]))


async def _cb_demo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Buttons of the demo: the delay, and the two buttons below the demo alarm (they only explain themselves)."""
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    choice = query.data.split('|', 1)[1]
    if choice in DEMO_BUTTON_TEXT:
        await query.message.reply_text(DEMO_BUTTON_TEXT[choice])
    elif choice == 'cancel':
        await query.edit_message_text('No demo alarm.')
    elif choice.isdigit() and int(choice) <= DEMO_DELAY_MAX:
        await query.edit_message_text(f'Demo alarm: {choice} s')
        await _queue_demo(query.message, context, int(choice))
    else:
        await query.edit_message_text('Unknown choice.')


# ── Telegram pause (/pause): CaSa on a PC can be tested with the same bot while this CaSa (e.g. the Pi) waits ──
def _paused(app):
    """True from the start of the pause until _pause_telegram ends it (its time over, or CaSa stops)."""
    return 'paused_until' in app.bot_data


def _pause_over_text(held):
    """Note at the end of the pause; held: the number of messages of the pause that follow it."""
    follow = (f" {held} held message follows." if held == 1 else f" {held} held messages follow." if held else '')
    return f"Telegram active again: the pause is over, CaSa on {socket.gethostname()} reads commands again.{follow}"


async def _cmd_pause(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/pause [minutes]: this CaSa reads no commands and sends no messages for that long (two CaSa with the same
    bot would take each other's commands away: Telegram Conflict). Without minutes it asks."""
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    if context.args:
        await _start_pause(update.message, context, ' '.join(context.args))
        return
    for other in ('event', 'plan', 'trade', 'strategy'):   # only one guided input at a time
        context.user_data.pop(other, None)
    context.user_data['pause'] = time.time()
    buttons = [InlineKeyboardButton(f'{minutes} min', callback_data=f'pause|{minutes}')
               for minutes in TELEGRAM_PAUSE_CHOICES]
    await update.message.reply_text(
        f"Pause Telegram for how many minutes? Tap or type a number from 1 to {TELEGRAM_PAUSE_MAX}.\n"
        "During the pause this CaSa reads no commands and sends no messages, so you can test CaSa on a PC with "
        "the same bot. Its messages follow after the pause. Commands sent while no CaSa reads them are dropped; "
        "a restart of this CaSa ends the pause.",
        reply_markup=InlineKeyboardMarkup([buttons, [_BACK_SETTINGS, InlineKeyboardButton('✖ Cancel', callback_data='pause|cancel')]]))


async def _cb_pause(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    choice = query.data.split('|', 1)[1]
    context.user_data.pop('pause', None)
    if choice == 'cancel':
        await query.edit_message_text('No pause.')
        return
    await query.edit_message_text(f'Pause: {choice} min')
    await _start_pause(query.message, context, choice)


async def _start_pause(message, context, text):
    """Starts the pause of `text` minutes; False (with a hint) when it is not a number from 1 to the maximum."""
    try:
        minutes = int(text.strip().lower().removesuffix('min').strip())
    except ValueError:
        minutes = 0
    if not 1 <= minutes <= TELEGRAM_PAUSE_MAX:
        await message.reply_text(f'Please type the minutes as a whole number from 1 to {TELEGRAM_PAUSE_MAX}.')
        return False
    context.user_data.pop('pause', None)
    app = context.application
    until = _clock(time.time() + minutes * 60)
    await message.reply_text(f"Telegram paused for {minutes} min, until {until}.")
    task = app.bot_data.get('_pause_task')
    if task and not task.done():
        task.cancel()
    app.bot_data['_pause_task'] = asyncio.get_running_loop().create_task(_pause_telegram(app, minutes))
    return True


async def _pause_telegram(app, minutes):
    """Stops reading commands for `minutes` minutes, then reads them again; meanwhile _notify_worker holds the
    messages. Stopping marks the commands read so far as done: the CaSa on the PC does not get the tap on Pause
    again. Commands sent during the pause that no CaSa read are dropped at its end (e.g. a tap on a button of a
    message of the PC after it was stopped)."""
    until = time.time() + minutes * 60
    app.bot_data['paused_until'] = until
    app.bot_data.pop('pause_over', None)
    func.log_print(f"Telegram paused for {minutes} min, until {_clock(until)}: no commands are read, "
                   "messages are held")
    try:
        if app.updater and app.updater.running:
            await app.updater.stop()
        await asyncio.sleep(max(0.0, until - time.time()))
        app.bot_data['pause_over'] = True   # _notify_worker says so: not when CaSa stops or a new pause replaces it
    finally:
        app.bot_data.pop('paused_until', None)   # also when CaSa stops during the pause
    while True:
        try:
            await app.updater.start_polling(
                drop_pending_updates=True,
                error_callback=lambda error: app.create_task(app.process_error(error=error, update=None)))
            break
        except Exception as error:
            func.log_print(f"Telegram pause over, but commands cannot be read yet ({type(error).__name__}: "
                           f"{error}): next try in 1 min", func.level_of(error))
            await asyncio.sleep(60)
    func.log_print('Telegram pause over: commands are read again')


async def _start_trade_for_asset(message, context, action, asset_type, symbol):
    """Guided buy/sell with the asset already chosen (button below a plan alert): starts at the amount."""
    try:
        name = _button_asset(asset_type, symbol)
    except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
        await message.reply_text(f'Error: {_safe(error)}\nNothing recorded.')
        return
    context.user_data.pop('event', None)
    context.user_data.pop('plan', None)
    context.user_data['trade'] = {'action': action, 'step': 'amount', 'type': asset_type, 'name': name,
                                  'symbol': symbol if asset_type == 'crypto' else symbol.upper()}
    verb = 'paid' if action == 'buy' else 'received'
    label = 'Record a buy' if action == 'buy' else 'Record a sell'
    await message.reply_text(f"{label}: {name}\nAmount in € {verb} (e.g. 1200 or 1200,50)? Send it as a message.",
                             reply_markup=_amount_keyboard(action))


# ── Guided /buy and /sell: asset -> amount -> quantity -> date -> confirm (state in context.user_data) ──
_CANCEL_ROW = [InlineKeyboardButton('✖ Cancel', callback_data='tr|cancel')]


def _amount_keyboard(action):
    """Below the question for the amount: for a sale also the whole position at the current price (the user, 30/12/2026)."""
    full = [[InlineKeyboardButton('Record full sale', callback_data='tr|full')]] if action == 'sell' else []
    return InlineKeyboardMarkup(full + [_CANCEL_ROW])


def _button_asset(asset_type, symbol):
    """The name of the asset a button names. Button data comes back from Telegram, and a changed app could
    send any text: only an asset of assets.ini or one with holdings counts (ValueError otherwise)."""
    known = {**_held_assets(), **cl.read_assets()}
    key = (asset_type, symbol.lower())
    if key not in known:
        raise ValueError('This button names an asset that is neither in assets.ini nor in your holdings.')
    return known[key]


def _held_assets():
    """Assets with holdings (for /sell and /sellall buttons): {(type, symbol): name}."""
    rows = cl.read_transactions(_TRANSACTIONS_PATH)
    held = {}
    for key in {(row['type'], row['symbol'].lower()) for row in rows if row['action'] in ('buy', 'sell')}:
        name = next((row.get('name') or key[1] for row in rows if (row['type'], row['symbol'].lower()) == key), key[1])
        symbol = key[1] if key[0] == 'crypto' else key[1].upper()
        asset = cl.apply_transactions(cl.CryptoStock(symbol, name, key[0]), rows)
        if asset.state.amount_crypto_stock > 1e-12:
            held[key] = name
    return dict(sorted(held.items(), key=lambda item: item[1].lower()))


def _asset_keyboard(entries, prefix, cancel=True, close=False):
    # two buttons per row: 🪙 crypto / 📈 stock with the name; cancel: the Cancel of a guided trade, close: the
    # Cancel of a choice that starts nothing by itself (_cb_nav)
    buttons = [InlineKeyboardButton(('🪙 ' if asset_type == 'crypto' else '📈 ') + name,
                                    callback_data=f'{prefix}|{asset_type}|{symbol}')
               for (asset_type, symbol), name in _by_name(entries).items()]
    rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
    return InlineKeyboardMarkup(rows + ([_CANCEL_ROW] if cancel else []) + ([_CLOSE_ROW] if close else []))


async def _start_guided_trade(message, context, action, note=''):
    """Step 1: choose the asset (buy: all assets, sell: only assets you hold)."""
    try:
        entries = cl.read_assets() if action == 'buy' else _held_assets()
    except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
        if action == 'sell':
            await _reply_transactions_problem(message, error, 'The sale cannot be recorded')
        else:
            await message.reply_text(f'Error: {_safe(error)}')
        return
    if not entries:   # only a sale: without an asset cl.read_assets has raised
        await message.reply_text(cl.NO_HOLDINGS, reply_markup=_rows_markup(cl.NO_TRANSACTIONS_BUTTONS))
        return
    context.user_data.pop('event', None)
    context.user_data.pop('plan', None)   # only one guided input at a time
    context.user_data['trade'] = {'action': action, 'step': 'asset'}
    question = 'Which asset did you buy?' if action == 'buy' else 'Which asset did you sell?'
    await message.reply_text(note + question, reply_markup=_asset_keyboard(entries, 'tr|asset'))


def _date_keyboard():
    today = datetime.now()
    yesterday = today - timedelta(days=1)
    return InlineKeyboardMarkup([[InlineKeyboardButton(f"Today ({today:%d/%m})", callback_data=f"tr|date|{today:%d/%m/%Y}"),
                                  InlineKeyboardButton(f"Yesterday ({yesterday:%d/%m})", callback_data=f"tr|date|{yesterday:%d/%m/%Y}")],
                                 [InlineKeyboardButton('Other date', callback_data='tr|date|other')], _CANCEL_ROW])


def _trade_summary(trade):
    label = 'Buy' if trade['action'] == 'buy' else 'Sell'
    price = trade.get('price')
    if price:
        fee = cl.transaction_fee(trade['action'], trade['amount'], trade['qty'], price)
        price_line = f"Price per unit: {func.format_euro(price)}\nFee: {func.format_euro(fee)}"
    else:   # no price: price per unit from the net amount (fee included)
        unit = trade['amount'] / trade['qty'] if trade.get('qty') else 0
        price_line = f"Price per unit (fee included): {func.format_euro(unit)}"
    return (f"{label}: {trade['name']} ({trade['symbol']})\nNet amount: {func.format_euro(trade['amount'])}\n"
            f"Quantity: {trade['qty']:g}\n{price_line}\n"
            f"Wallet: {trade.get('wallet') or '–'}\nDate: {trade['date']}")


def _known_wallets():
    """Wallets of earlier transactions, the last used first (at most 6, for buttons)."""
    try:
        rows = cl.read_transactions(_TRANSACTIONS_PATH)
    except (OSError, UnicodeError, csv.Error, ValueError):
        return []
    wallets = []
    for row in reversed(rows):
        wallet = row.get('wallet', '').replace('|', '').strip()
        if wallet and wallet not in wallets and len(wallet.encode()) <= 40:
            wallets.append(wallet)
    return wallets[:6]


def _price_keyboard():
    return InlineKeyboardMarkup([[InlineKeyboardButton('Skip', callback_data='tr|price|skip')], _CANCEL_ROW])


def _wallet_keyboard():
    buttons = [InlineKeyboardButton(wallet, callback_data=f'tr|wallet|{wallet}') for wallet in _known_wallets()]
    rows = [buttons[i:i + 3] for i in range(0, len(buttons), 3)]
    return InlineKeyboardMarkup(rows + [[InlineKeyboardButton('No wallet', callback_data='tr|wallet|')], _CANCEL_ROW])


_PRICE_QUESTION = ('Price per unit in € from your statement (e.g. 200 or 187,20)? CaSa works out the fee from '
                   'it. Send it as a message or tap "Skip".')
_WALLET_QUESTION = 'Wallet or broker (e.g. ING)? Tap one, send a new name as a message or tap "No wallet".'


async def _cb_trade(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Buttons of the guided /buy and /sell and ↩ Undo
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    parts = query.data.split('|')
    trade = context.user_data.get('trade')
    if parts[1] == 'cancel':
        context.user_data.pop('trade', None)
        await query.edit_message_text('Cancelled. Nothing saved.')
        return
    if parts[1] == 'undo':
        row = context.bot_data.get('last_trade')
        try:
            if not row or row.get('id') != parts[2]:
                raise ValueError('This transaction can no longer be undone.')
            _undo_transaction(row)
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            await query.edit_message_text(f'{query.message.text}\n\n{_safe(error)}')
            return
        context.bot_data.pop('last_trade', None)
        _cmdq(context.application).put({'cmd': 'reload_transactions'})
        await query.edit_message_text(f'{query.message.text}\n\n↩ Undone: the transaction was removed again.')
        return
    if not trade:
        await query.edit_message_text('This input is no longer active. Start again with /record.')
        return
    if parts[1] == 'asset':
        asset_type, symbol = parts[2], parts[3]
        try:
            name = _button_asset(asset_type, symbol)
        except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
            context.user_data.pop('trade', None)
            await query.edit_message_text(f'Error: {_safe(error)}\nNothing recorded.')
            return
        trade.update(type=asset_type, symbol=symbol if asset_type == 'crypto' else symbol.upper(), name=name,
                     step='amount')
        verb = 'paid' if trade['action'] == 'buy' else 'received'
        await query.edit_message_text(f"{name}: amount in € {verb} (e.g. 1200 or 1200,50)? Send it as a message.",
                                      reply_markup=_amount_keyboard(trade['action']))
    elif parts[1] == 'full' and trade.get('step') == 'amount' and trade['action'] == 'sell':
        context.user_data.pop('trade', None)   # no amount is asked any more
        await query.edit_message_text(f"Record a full sale: {trade['name']}")
        await _run_command(_cmd_sellall, update, context, [trade['symbol']])
    elif parts[1] == 'price' and trade.get('step') == 'price':
        trade.update(price=None, step='wallet')
        await query.edit_message_text(_WALLET_QUESTION, reply_markup=_wallet_keyboard())
    elif parts[1] == 'wallet' and trade.get('step') == 'wallet':
        trade.update(wallet=parts[2] if len(parts) > 2 else '', step='date_buttons')
        await query.edit_message_text('Date of the transaction?', reply_markup=_date_keyboard())
    elif parts[1] == 'date':
        if parts[2] == 'other':
            trade['step'] = 'date'
            await query.edit_message_text('Date of the transaction (DD/MM/YYYY)? Send it as a message.',
                                          reply_markup=InlineKeyboardMarkup([_CANCEL_ROW]))
            return
        trade.update(date=parts[2], step='confirm')
        await query.edit_message_text(_trade_summary(trade) + '\n\nSave?', reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton('✔ Save', callback_data='tr|save')], _CANCEL_ROW]))
    elif parts[1] == 'save' and trade.get('step') == 'confirm':
        context.user_data.pop('trade', None)
        try:
            row = _append_transaction(trade['type'], trade['symbol'], trade['name'], trade['action'],
                                      trade['amount'], trade['qty'], trade['date'],
                                      trade.get('price'), trade.get('wallet', ''))
        except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
            await query.edit_message_text(f'Error: {_safe(error)}\nTransaction not saved.')
            return
        await query.edit_message_text(_trade_summary(trade))
        await _trade_saved(query.message, context, row)


async def _on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Typed answers during the guided /buy or /sell (amount, quantity, other date) or the guided plan;
    # other texts are ignored
    pasted = (update.message.text or '').strip('` \n') if update.message is not None else ''
    for command, handler in (('/plan_alert', _cmd_plan), ('/event_alert', _cmd_event), ('/strategy', _cmd_strategy)):
        # a plan, dates or strategy block pasted with its formatting (code): Telegram does not see a command in it
        if pasted.split()[:1] == [command]:
            context.args = pasted.split()[1:]
            await handler(update, context)
            return
    asked = context.user_data.get('pause')
    if asked and update.message is not None and _authorized(update, context.application.bot_data['chat_id']):
        if (any(context.user_data.get(other) for other in ('event', 'plan', 'trade', 'strategy'))
                or time.time() - asked > TELEGRAM_PAUSE_ASKED):
            context.user_data.pop('pause', None)   # another guided input started since, or the question is old
        else:
            await _start_pause(update.message, context, update.message.text or '')
            return
    asset = context.user_data.get('asset')   # /new_asset; another guided input started since ends it
    if asset and any(context.user_data.get(other) for other in ('event', 'plan', 'trade', 'strategy')):
        context.user_data.pop('asset', None)
    elif asset and update.message is not None and _authorized(update, context.application.bot_data['chat_id']):
        await _on_asset_text(update, context, asset)
        return
    strategy = context.user_data.get('strategy')   # the other guided inputs end it when they start
    if (strategy and update.message is not None and _authorized(update, context.application.bot_data['chat_id'])
            and not any(context.user_data.get(other) for other in ('event', 'plan', 'trade'))):
        await _on_strategy_text(update, context, strategy)
        return
    event = context.user_data.get('event')
    if event and update.message is not None and _authorized(update, context.application.bot_data['chat_id']):
        await _on_event_text(update, context, event)
        return
    plan = context.user_data.get('plan')
    if plan and update.message is not None and _authorized(update, context.application.bot_data['chat_id']):
        await _on_plan_text(update, context, plan)
        return
    trade = context.user_data.get('trade')
    if not trade or trade.get('step') not in ('amount', 'qty', 'price', 'wallet', 'date') or update.message is None:
        return
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    text = update.message.text.strip()
    cancel = InlineKeyboardMarkup([_CANCEL_ROW])
    try:
        if trade['step'] == 'amount':
            trade['amount'] = cl.parse_price(text)
            trade['step'] = 'qty'
            unit = 'coins' if trade['type'] == 'crypto' else 'shares'
            await update.message.reply_text(f"Quantity ({unit}, e.g. 2 or 0,015)?", reply_markup=cancel)
        elif trade['step'] == 'qty':
            trade['qty'] = cl.valid_numbers(trade['amount'], text)[1]
            trade['step'] = 'price'
            await update.message.reply_text(_PRICE_QUESTION, reply_markup=_price_keyboard())
        elif trade['step'] == 'price':
            price = cl.parse_price(text.replace('€', ''))
            cl.transaction_fee(trade['action'], trade['amount'], trade['qty'], price)   # fee must not be negative
            trade.update(price=price, step='wallet')
            await update.message.reply_text(_WALLET_QUESTION, reply_markup=_wallet_keyboard())
        elif trade['step'] == 'wallet':
            wallet = text.replace('|', '').replace(';', '').strip()
            if not wallet or len(wallet) > 30:
                raise ValueError('The wallet name must have 1 to 30 characters.')
            trade.update(wallet=wallet, step='date_buttons')
            await update.message.reply_text('Date of the transaction?', reply_markup=_date_keyboard())
        else:
            date = text.replace('.', '/')
            if not _valid_date(date):
                raise ValueError('Invalid date or date in the future (format DD/MM/YYYY).')
            trade.update(date=datetime.strptime(date, '%d/%m/%Y').strftime('%d/%m/%Y'), step='confirm')
            await update.message.reply_text(_trade_summary(trade) + '\n\nSave?', reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton('✔ Save', callback_data='tr|save')], _CANCEL_ROW]))
    except ValueError as error:
        await update.message.reply_text(f'{_safe(error)}\nPlease try again.', reply_markup=cancel)


async def _trade_saved(message, context, row):
    """Confirmation after saving, with ↩ Undo (removes exactly this transaction if it is still the last one)."""
    row = dict(row, id=os.urandom(3).hex())
    context.bot_data['last_trade'] = row
    _cmdq(context.application).put({'cmd': 'reload_transactions'})
    label = 'Buy' if row['action'] == 'buy' else 'Sell'
    symbol = row['symbol'] if row['type'] == 'crypto' else row['symbol'].upper()
    await message.reply_text(
        f"{label} saved: {row['name']} ({symbol})\nAmount: {float(row['amount']):.2f} €\nQuantity: {float(row['qty']):g}\n"
        f"Date: {row['date']}\nThe main program reloads the transactions.",
        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton('↩ Undo', callback_data=f"tr|undo|{row['id']}")]]))


def _holding(symbol, asset_type, name):
    # Current holdings according to transactions.csv (FIFO as in the main program)
    asset = cl.apply_transactions(cl.CryptoStock(symbol, name, asset_type), cl.read_transactions(_TRANSACTIONS_PATH))
    return asset.state.amount_crypto_stock


def _current_price(symbol, asset_type, name):
    # Latest price in EUR; blocks during API retries -> only call via asyncio.to_thread
    df = cl.CryptoStock(symbol, name, asset_type).get_API_data('100d')
    if df is None or df.empty:
        raise ValueError('No current price available. Please add the amount: /record sellall <symbol> <amount>')
    return float(df['Price'].iloc[-1])


async def _cmd_sellall(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # /sellall <symbol> [amount]: record the full position as a sale (after confirmation)
    app = context.application
    if not _authorized(update, app.bot_data['chat_id']):
        return
    if not context.args:
        await _reply_held_buttons(update.message, 'sapick', 'Record the full sale of which asset? '
                                  '(the current price is used; with your own amount: /record sellall <name> <amount>)')
        return
    try:
        asset_type, symbol, name, rest = _find_asset(list(context.args), allow_rest=True)
    except (OSError, configparser.Error, ValueError) as error:
        # unknown asset: offer the assets you hold as buttons
        await _reply_held_buttons(update.message, 'sapick', f'{_safe(error)}\nRecord the full sale of which asset?')
        return
    try:
        if len(rest) > 1:
            raise ValueError(f"Unexpected text after {name}: {' '.join(rest)}")
        symbol = symbol.lower() if asset_type == 'crypto' else symbol.upper()
        qty = _holding(symbol, asset_type, name)
        if qty <= 0:
            raise ValueError(f'No holdings of {name}.')
        if rest:
            amount, _ = cl.valid_numbers(rest[0], qty)
            source = 'your amount'
        else:
            await update.message.reply_text(f'Fetching the current price for {name} …')
            price = await asyncio.to_thread(_current_price, symbol, asset_type, name)
            amount = round(price * qty, 2)
            source = f'current price {price:.2f} €'
    except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
        await _reply_long(update, f'Error: {_safe(error)}\nNothing saved.')
        return

    # Save only after confirmation; until then the order is kept in the bot
    pending_id = os.urandom(4).hex()
    app.bot_data.setdefault('sellall', {})[pending_id] = (asset_type, symbol, name, amount, qty)
    unit = 'coins' if asset_type == 'crypto' else 'shares'
    keyboard = InlineKeyboardMarkup([[InlineKeyboardButton('Save sale', callback_data=f'sellall|{pending_id}|ja'),
                                      InlineKeyboardButton('Cancel', callback_data=f'sellall|{pending_id}|nein')]])
    await update.message.reply_text(
        f"Record the full position of {name} as a sale?\n"
        f"Quantity: {qty:.8g} {unit}\nAmount: {amount:.2f} € ({source})\n"
        f"Date: {datetime.now().strftime('%d/%m/%Y')}\n"
        f"If your proceeds were different: /record sellall {symbol} <amount>",
        reply_markup=keyboard)


_RECORD['sellall'] = _cmd_sellall


async def _cb_sellall(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Confirmation from /sellall
    query = update.callback_query
    app = context.application
    await query.answer()
    if not _authorized(update, app.bot_data['chat_id']):
        return
    _, pending_id, answer = query.data.split('|', 2)
    order = app.bot_data.get('sellall', {}).pop(pending_id, None)
    if order is None:
        await query.edit_message_text('Order no longer available (already done or bot restarted). Nothing saved.')
        return
    if answer != 'ja':
        await query.edit_message_text('Cancelled. Nothing saved.')
        return
    asset_type, symbol, name, amount, qty = order
    date = datetime.now().strftime('%d/%m/%Y')
    try:
        _append_transaction(asset_type, symbol, name, 'sell', amount, qty, date)
    except (OSError, UnicodeError, csv.Error, configparser.Error, ValueError) as error:
        await query.edit_message_text(f'Error: {_safe(error)}\nNothing saved.')
        return
    _cmdq(app).put({'cmd': 'reload_transactions'})
    await query.edit_message_text(f'Sale saved: {name}\nAmount: {amount:.2f} €\nQuantity: {qty:.8g}\nDate: {date}\n'
                                  'The main program reloads the transactions.')


async def _cmd_transactions(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/transactions (Portfolio -> Transactions): all transactions, below them the buttons to record one or to
    see one asset; /transactions all or /transactions <asset> directly (up to 0.1.14 /history <asset>)."""
    app = context.application
    if not _authorized(update, app.bot_data["chat_id"]):
        return

    if not context.args:
        await _transactions_page(update)
        return
    symbol = ' '.join(context.args).strip()
    try:
        rows = (cl.read_transactions(_TRANSACTIONS_PATH) if symbol.lower() == 'all'
                else _get_history(symbol))
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        await _reply_transactions_problem(update.message, error)
        return
    if symbol.lower() == 'all':
        if not rows:
            await update.message.reply_text("No transactions saved yet.")
            return
        await _reply_transactions_table(update, rows, 'Transactions')
        return
    if not rows:
        await _reply_traded_buttons(update.message, f'No transactions found for {symbol}. Transactions of which asset?')
        return
    await _reply_transactions_table(update, rows, f"Transactions · {rows[0].get('name') or symbol.upper()}")


async def _transactions_page(update):
    """The page Transactions: the table of all transactions, then the buttons Buy, Sell (as /record),
    History by asset and the way back to /portfolio."""
    try:
        rows = cl.read_transactions(_TRANSACTIONS_PATH)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        await _reply_transactions_problem(update.message, error)
        return
    record = [InlineKeyboardButton('🟢 Buy', callback_data='rec|buy')]
    if rows:
        await _reply_transactions_table(update, rows, 'Transactions')
        record += [InlineKeyboardButton('🔴 Sell', callback_data='rec|sell')]
        second = [InlineKeyboardButton('History by asset', callback_data='pf|asset'), _BACK_PORTFOLIO]
        text = 'Record a new transaction, or see the history of one asset.'
    else:
        second = [_BACK_PORTFOLIO]
        text = 'No transactions saved yet. Record your first buy:'
    await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup([record, second]))


_TABLE_ROWS_PER_IMAGE = 40   # Telegram limits the image size: more rows are sent as several images


async def _reply_transactions_table(update, rows, title):
    """Transactions as a table image (style of the daily screening), newest first."""
    table = []
    for row in rows:
        amount, qty = cl.valid_numbers(row['amount'], row['qty'])
        table.append({'date': datetime.strptime(row['date'], '%d/%m/%Y'), 'name': row.get('name') or row['symbol'],
                      'type': row['type'], 'action': row['action'], 'amount': amount, 'qty': qty,
                      'price': float(row['price'].replace(',', '.')) if row.get('price') else None,
                      'fee': cl.transaction_fee(row['action'], amount, qty, row.get('price')) or 0.0,
                      'wallet': row.get('wallet', '')})
    table.sort(key=lambda row: row['date'], reverse=True)
    bought = sum(row['amount'] for row in table if row['action'] == 'buy')
    sold = sum(row['amount'] for row in table if row['action'] == 'sell')
    fees = sum(row['fee'] for row in table)
    subtitle = f"{len(table)} transactions · bought {func.format_euro(bought)} · sold {func.format_euro(sold)}"
    if fees:
        subtitle += f" · fees {func.format_euro(fees)}"
    parts = [table[i:i + _TABLE_ROWS_PER_IMAGE] for i in range(0, len(table), _TABLE_ROWS_PER_IMAGE)]
    for number, part in enumerate(parts, 1):
        name = f"{title} ({number}/{len(parts)})" if len(parts) > 1 else title
        path = os.path.join(tempfile.gettempdir(), f"casa_transactions_{os.getpid()}_{number}.png")
        try:
            # drawing takes a moment: in a thread, so that the bot stays responsive
            cl.use_picture_mode()   # this process draws for itself
            await asyncio.to_thread(func.create_transactions_image, part, path, name, subtitle)
            with open(path, 'rb') as photo:
                last = {'caption': func.TRANSACTIONS_HELP, 'parse_mode': 'HTML'} if number == len(parts) else {}
                await update.message.reply_photo(photo=photo, **last)
        finally:
            if os.path.exists(path):
                os.remove(path)


def _traded_assets():
    """All assets with transactions (also ones no longer in assets.ini): {(type, symbol): name}."""
    names = {}
    for row in cl.read_transactions(_TRANSACTIONS_PATH):
        if row['action'] in ('buy', 'sell'):
            names[(row['type'], row['symbol'].lower())] = row.get('name') or row['symbol']
    return dict(sorted(names.items(), key=lambda item: item[1].lower()))


async def _reply_traded_buttons(message, question):
    try:
        entries = _traded_assets()
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        await _reply_transactions_problem(message, error)
        return
    if not entries:
        await message.reply_text('No transactions saved yet.')
        return
    keyboard = _asset_keyboard(entries, 'hist', cancel=False, close=True)
    all_row = [InlineKeyboardButton('📋 All transactions', callback_data='hist|all|all')]
    await message.reply_text(question, reply_markup=InlineKeyboardMarkup([all_row] + list(keyboard.inline_keyboard)))


def _rows_markup(rows):
    """Buttons given as rows of (label, button data), as func.pushover takes them."""
    return InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=data) for label, data in row] for row in rows])


async def _reply_transactions_problem(message, error, title='Transactions cannot be shown'):
    """transactions.csv cannot be read: what is wrong, what to do and the way back."""
    await message.reply_text('\n'.join((title, *map(_safe, cl.transactions_problem(error)))),
                             reply_markup=InlineKeyboardMarkup([[_BACK_PORTFOLIO]]))


async def _reply_held_buttons(message, prefix, question):
    try:
        entries = _held_assets()
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        await _reply_transactions_problem(message, error)
        return
    if not entries:
        await message.reply_text(cl.NO_HOLDINGS, reply_markup=_rows_markup(cl.NO_TRANSACTIONS_BUTTONS))
        return
    await message.reply_text(question, reply_markup=_asset_keyboard(entries, prefix, cancel=False, close=True))


async def _cb_pick(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Asset chosen with a button: /transactions (hist|type|symbol, hist|all|all) or /sellall (sapick|type|symbol)
    query = update.callback_query
    await query.answer()
    if not _authorized(update, context.application.bot_data['chat_id']):
        return
    prefix, asset_type, symbol = query.data.split('|', 2)
    await query.edit_message_reply_markup(reply_markup=None)   # the choice is made: remove the buttons
    command = _cmd_transactions if prefix == 'hist' else _cmd_sellall
    await _run_command(command, update, context, [symbol])


async def _run_command(command, update, context, args=()):
    """Run a command handler from a button (asset choice, /record): replies go to the chat of the button."""
    fake_update = types.SimpleNamespace(message=update.callback_query.message, effective_chat=update.effective_chat)
    fake_context = types.SimpleNamespace(args=list(args), application=context.application,
                                         user_data=context.user_data, bot_data=context.bot_data)
    await command(fake_update, fake_context)


# ────────────────────────────────────────────────
# Entry
# ────────────────────────────────────────────────
async def _post_init(app: Application) -> None:
    # An event loop is already running in post_init -> no "no running loop"
    loop = asyncio.get_running_loop()
    app.bot_data["_notify_task"] = loop.create_task(_notify_worker(app))
    logging.info("Notify worker task started")

    # Register the menu only for the configured chat.
    commands = [
        # short and clear: the menu shows only the first words on a phone; /help (not in the menu) has the details
        BotCommand("analyse", "Analyse one asset now"),
        BotCommand("screening", "All assets of your list in one table"),
        BotCommand("notifications", "Watchlist, signals, plans, dates, reports"),   # /smart_alert, /smart_alert_config, /event_alert, /plan_alert
        BotCommand("portfolio", "Profit and loss, transactions, strategy"),   # /overview, /transactions (/record), /strategy
        BotCommand("settings", "Status, update, restart, pause, privacy, dark pictures"),   # /status, /update, /restart, /pause, /demo, Privacy, Pictures
        BotCommand("report", "Report a problem"),   # the bug report form on GitHub, filled in
    ]
    try:
        await app.bot.set_my_commands(
            commands, scope=BotCommandScopeChat(chat_id=int(app.bot_data["chat_id"]))
        )
    except Exception:
        logging.exception("Telegram command menu could not be updated")
    # No separate start message: the main program announces the start (version, assets, dates).



async def _post_stop(app):
    for name in ('_notify_task', '_pause_task'):
        task = app.bot_data.get(name)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


TELEGRAM_BROKE_OFF = ('The connection to Telegram broke off for a moment, so the answer is missing.\n'
                      'What you tapped or typed may already be done.\n'
                      'What to do: open the page again and look. If it is not done, do it once more.')


def _error_place(update):
    """Where an error happened, for the log: the command or the kind of button. Never the text itself: it can be a purchase, a
    plan or your own rules, and the last lines of the log are part of a problem report (/report)."""
    if not isinstance(update, Update):
        return ''
    if update.callback_query:
        return f"button {str(update.callback_query.data or '').partition('|')[0][:20]}"
    text = (update.effective_message.text or '') if update.effective_message else ''
    return text.split()[0][:30] if text.startswith('/') else 'a typed text' if text else ''


async def _on_error(update, context):
    error = context.error
    # Two CaSa instances with the same bot (e.g. PC and Raspberry Pi): one clear line instead of a traceback
    if isinstance(error, Conflict):
        func.log_print("Telegram: another CaSa instance is running with the same bot (Conflict). "
                       "Stop one of them (e.g. PC or Raspberry Pi).", 'CRITICAL')
        return
    # A quick second tap: the page shows this already
    if isinstance(error, BadRequest) and 'message is not modified' in str(error).lower():
        return
    # Short connection problems while asking Telegram for new commands: the bot retries on its own
    if isinstance(error, NetworkError) and not (isinstance(update, Update) and update.effective_message):
        func.log_print(f"Telegram connection problem, retrying automatically: {type(error).__name__}: "
                       f"{str(error).strip()[:120]}", 'NETWORK')
        return
    if isinstance(error, NetworkError) and not isinstance(error, BadRequest):   # all tries of _Request failed
        func.log_print(f"Telegram command {_error_place(update)!r} without an answer: {type(error).__name__}: "
                       f"{str(error).strip()[:120]}", 'NETWORK')
        if _authorized(update, context.application.bot_data['chat_id']):
            try:
                await update.effective_message.reply_text(TELEGRAM_BROKE_OFF)
            except NetworkError:   # still no connection: the line in the log says it
                pass
        return
    logging.error('Error in Telegram command', exc_info=error)
    # Also in logfile.txt (the console window is often not visible), with the full traceback
    details = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
    command = _error_place(update)
    try:
        func.log_print(f"Telegram command {command!r} failed:\n{details}", 'ERROR')
    except OSError:
        pass
    if isinstance(update, Update) and update.effective_message and _authorized(update, context.application.bot_data['chat_id']):
        # Name the cause directly so that it can be fixed without looking into the log
        await update.effective_message.reply_text(
            f'The command failed: {_safe(cl.chat_error_text(error))[:400]}')


def run_standalone(notify_q: Queue, command_q: Queue, outbox_before=None) -> None:
    """Bot process. An error that stops the bot is written to logfile.txt (otherwise it is only in the console)."""
    # Ctrl+C or the stop of the service reaches all processes: the bot ignores it and stops when the main
    # program says so (None in notify_q), otherwise polling is cut off in the middle
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):   # not possible outside the main thread (tests)
        pass
    func.log_library_errors()   # errors of python-telegram-bot, httpx ... also in logfile.txt
    try:
        _run_bot(notify_q, command_q, outbox_before)
    except KeyboardInterrupt:
        return   # stopped together with the main program: "Program stopped." is already in the log
    except RuntimeError as error:
        if 'Event loop stopped before Future completed' in str(error):
            return   # the same while stopping: polling was still waiting for Telegram, nothing is lost
        func.log_print(f"Telegram bot stopped with an error:\n{traceback.format_exc()}", 'CRITICAL')
        raise
    except BaseException:
        func.log_print(f"Telegram bot stopped with an error:\n{traceback.format_exc()}", 'CRITICAL')
        raise


def _run_bot(notify_q: Queue, command_q: Queue, outbox_before=None) -> None:
    os.chdir(os.path.join(func.PROGRAM_DIR, cl.DATA_DIR))   # the user's files, as in main.run_program
    cfg = _load_config()
    token = cfg["token"]
    chat_id = cfg["chat_id"]
    func.telegram_token = token   # only for func.mask_secrets

    _ensure_csv_exists()

    builder = Application.builder().token(token).request(_Request()).post_init(_post_init).post_stop(_post_stop)
    builder.defaults(Defaults(link_preview_options=LinkPreviewOptions(is_disabled=True)))   # no message shows a card of its link
    app = builder.build()

    app.bot_data["notify_q"] = notify_q
    app.bot_data["command_q"] = command_q
    app.bot_data["chat_id"] = chat_id
    app.bot_data["outbox_before"] = outbox_before

    app.add_handler(TypeHandler(Update, _only_own_chat), group=-1)   # before all others: only the own chat
    app.add_handler(CommandHandler("help", _cmd_help))
    app.add_handler(CommandHandler("portfolio", _cmd_portfolio))
    app.add_handler(CommandHandler("overview", _cmd_overview))
    app.add_handler(CallbackQueryHandler(_cb_portfolio, pattern=r"^pf\|"))
    app.add_handler(CommandHandler("status", _cmd_status))
    app.add_handler(CommandHandler("analyse", _cmd_check))
    app.add_handler(CommandHandler("screening", _cmd_screening))
    app.add_handler(CommandHandler(["ai_prompt", "ai"], _cmd_ai))   # /ai: old name
    app.add_handler(CommandHandler(["ai_api_guide", "ai_api_decision3s"], _cmd_ai_decision))   # /ai_api_decision3s: old name
    app.add_handler(CommandHandler("ai_api_plan", _cmd_ai_plan))
    app.add_handler(CommandHandler(["smart_alert", "alarm"], _cmd_alarm))   # /alarm still works as before
    app.add_handler(CommandHandler("event_alert", _cmd_event))
    app.add_handler(CommandHandler(["plan_alert", "price_alert"], _cmd_plan))   # /price_alert: old name
    app.add_handler(CallbackQueryHandler(_cb_alarm, pattern=r"^alarm\|"))
    app.add_handler(CommandHandler("new_asset", _cmd_new_asset))
    app.add_handler(CommandHandler("remove_asset", _cmd_remove_asset))
    app.add_handler(CallbackQueryHandler(_cb_new_asset, pattern=r"^ast\|"))
    app.add_handler(CommandHandler(["notifications", "alert", "alerts"], _cmd_alerts))   # /alert: the name until 0.1.43b5
    app.add_handler(CallbackQueryHandler(_cb_alerts, pattern=r"^alrt\|"))
    app.add_handler(CallbackQueryHandler(_cb_nav, pattern=r"^nav\|"))
    app.add_handler(CommandHandler("smart_alert_config", _cmd_alert_config))
    app.add_handler(CommandHandler(["strategy", "strategie"], _cmd_strategy))
    app.add_handler(CallbackQueryHandler(_cb_strategy, pattern=r"^strat\|"))
    app.add_handler(CallbackQueryHandler(_cb_screening, pattern=r"^scr\|"))   # below /screening: Other Assets
    app.add_handler(CallbackQueryHandler(_cb_journal, pattern=r"^jrn\|"))   # below the evening message: Alarm Journal
    app.add_handler(CallbackQueryHandler(_cb_alert_config, pattern=r"^acfg\|"))
    app.add_handler(CallbackQueryHandler(_cb_assets, pattern=r"^(check|ai|ai_decision|ai_plan)\|"))
    app.add_handler(CallbackQueryHandler(_cb_ai_plan, pattern=r"^ai(plan|ev)(ok|no)\|"))
    app.add_handler(CallbackQueryHandler(_cb_pattern, pattern=r"^pat(ok|m|x|r)?\|"))
    app.add_handler(CallbackQueryHandler(_cb_logfile, pattern=r"^logfile\|"))
    app.add_handler(CallbackQueryHandler(_cb_libs, pattern=r"^libs\|"))
    app.add_handler(CallbackQueryHandler(_cb_noai, pattern=r"^noai$"))
    app.add_handler(CallbackQueryHandler(_cb_ai_button, pattern=r"^ai[dp]?btn\|"))
    app.add_handler(CallbackQueryHandler(_cb_ai_language, pattern=r"^ai[ly]\|"))
    app.add_handler(CallbackQueryHandler(_cb_chart, pattern=r"^(year|hour)\|"))
    app.add_handler(CallbackQueryHandler(_cb_event_delete, pattern=r"^evd(y|n|el|elok|elno)?\|"))
    app.add_handler(CallbackQueryHandler(_cb_event_guided, pattern=r"^evg\|"))
    app.add_handler(CallbackQueryHandler(_cb_plan_delete, pattern=r"^pld(y|n|el|elok|elno)?\|"))
    app.add_handler(CallbackQueryHandler(_cb_plan_guided, pattern=r"^plg\|"))
    app.add_handler(CallbackQueryHandler(_cb_update, pattern=r"^upd(no|back|backok)?\|"))
    app.add_handler(CommandHandler("record", _cmd_record))
    app.add_handler(CallbackQueryHandler(_cb_record, pattern=r"^rec\|"))
    app.add_handler(CommandHandler("buy", _cmd_buy))     # old names, not in the command list any more
    app.add_handler(CommandHandler("sell", _cmd_sell))
    app.add_handler(CallbackQueryHandler(_cb_trade, pattern=r"^tr\|"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, _on_text))   # answers of the guided /buy, /sell
    app.add_handler(CommandHandler("sellall", _cmd_sellall))
    app.add_handler(CallbackQueryHandler(_cb_sellall, pattern=r"^sellall\|"))
    app.add_handler(CallbackQueryHandler(_cb_pick, pattern=r"^(hist|sapick)\|"))
    app.add_handler(CommandHandler("transactions", _cmd_transactions))
    app.add_handler(CommandHandler("update", _cmd_update))
    app.add_handler(CommandHandler("restart", _cmd_restart))
    app.add_handler(CommandHandler("settings", _cmd_settings))   # menu: status, update, restart, pause as buttons
    app.add_handler(CallbackQueryHandler(_cb_settings, pattern=r"^set\|"))
    app.add_handler(CallbackQueryHandler(_cb_privacy, pattern=r"^priv\|"))   # /settings -> Privacy
    app.add_handler(CallbackQueryHandler(_cb_pictures, pattern=r"^pics\|"))   # /settings -> Dark mode / Light mode
    app.add_handler(CallbackQueryHandler(_cb_reports, pattern=r"^rep\|"))   # /notifications -> Reports
    app.add_handler(CommandHandler("pause", _cmd_pause))
    app.add_handler(CommandHandler("demo", _cmd_demo))
    app.add_handler(CommandHandler("report", _cmd_report))
    app.add_handler(CallbackQueryHandler(_cb_demo, pattern=r"^demo\|"))
    app.add_handler(CallbackQueryHandler(_cb_pause, pattern=r"^pause\|"))

    app.add_error_handler(_on_error)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.info(f"Telegram bot started (chat_id={chat_id})")
    # bootstrap_retries=-1: without a network at the start (the Pi is faster than the router after a power cut)
    # the bot keeps trying to connect instead of ending, which ended CaSa too; a wrong token still stops it
    app.run_polling(stop_signals=None, bootstrap_retries=-1)
    logging.info("Telegram bot stopped")


if __name__ == '__main__':
    print('Please start main.py. telegram_bot.py is started by the main program.')
