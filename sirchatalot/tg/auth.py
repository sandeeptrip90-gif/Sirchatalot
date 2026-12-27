'''
Access control: banlist, whitelist with access codes, and rate limiting.
Lists are stored in MongoDB (settings collection). Legacy ./data/*.txt lists
are imported automatically on first use for backwards compatibility.
'''

import asyncio
import os
from functools import wraps

from telegram import Update
from telegram.ext import ContextTypes

from sirchatalot.logging_setup import get_logger
from sirchatalot.tg import ratelimit
from sirchatalot.tg.services import get_services

logger = get_logger('auth')

WHITELIST_PATH = './data/whitelist.txt'
BANLIST_PATH = './data/banlist.txt'

# commands that should not consume the rate limit
NO_RATE_CHECK = {'statistics_command', 'delete_command', 'limit_command'}

_whitelist_lock = asyncio.Lock()


def _read_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    try:
        with open(path, encoding='utf-8') as f:
            return {line.strip() for line in f if line.strip()}
    except OSError:
        logger.exception(f'Could not read {path}')
        return set()


LEGACY_PATHS = {'whitelist': WHITELIST_PATH, 'banlist': BANLIST_PATH}


async def _stored_ids(kind: str, db) -> set[str]:
    '''Read a list from MongoDB; import the legacy text file only once.'''
    ids = await db.get_id_set(kind)
    if not ids:
        legacy = _read_ids(LEGACY_PATHS[kind])
        if legacy:
            await db.set_id_set(kind, legacy)
            ids = await db.get_id_set(kind)
    return ids


async def _add_to_whitelist(user_id: int, db) -> None:
    async with _whitelist_lock:
        await db.add_to_id_set('whitelist', user_id)


def _configured_admin_ids(cfg) -> list[int]:
    ids: list[int] = []
    for value in (cfg.telegram.admin_id, *(cfg.telegram.admin_ids or [])):
        try:
            admin_id = int(value)
        except (TypeError, ValueError):
            continue
        if admin_id > 0 and admin_id not in ids:
            ids.append(admin_id)
    return ids


def _message_preview(update) -> str:
    '''Short one-line preview of an incoming Telegram message for the
    Audience "has a query" marker/log.'''
    message = getattr(update, 'message', None) or update.effective_message
    if message is None:
        return ''
    text = (getattr(message, 'text', None) or getattr(message, 'caption', None)
            or '').strip()
    if text:
        return ' '.join(text.split())[:160]
    if getattr(message, 'photo', None):
        return '[photo]'
    if getattr(message, 'document', None):
        name = getattr(message.document, 'file_name', '') or 'file'
        return f'[file: {name}]'
    if getattr(message, 'voice', None):
        return '[voice message]'
    if getattr(message, 'audio', None):
        return '[audio]'
    if getattr(message, 'video', None):
        return '[video]'
    if getattr(message, 'sticker', None):
        return '[sticker]'
    return '[message]'


async def _record_query_and_notify(update, context, services) -> None:
    '''Audience attention: a private message from a real (non-admin)
    user is a query the admin should notice — bump their unread counter
    (red dot in Audience) and, throttled per user, ping every configured
    admin on Telegram: "this person has a query, please check". Only
    real incoming messages count (not callbacks or group chatter).'''
    try:
        if getattr(update, 'message', None) is None:
            return
        user = update.effective_user
        chat = update.effective_chat
        if user is None or chat is None or chat.type != 'private':
            return
        if getattr(user, 'is_bot', False) or int(user.id) <= 0:
            return
        cfg = services.cfg
        if int(user.id) in _configured_admin_ids(cfg):
            return
        record = await services.db.record_user_query(
            int(user.id), _message_preview(update))
        if not record or not record.get('should_notify'):
            return
        admins = [a for a in _configured_admin_ids(cfg) if a != int(user.id)]
        if not admins:
            return
        who = user.full_name or f'User {user.id}'
        handle = f' @{user.username}' if getattr(user, 'username', None) else ''
        preview = record.get('last_query_preview') or ''
        text = (f'🔔 New query from {who}{handle} (id {user.id}) — please check '
                f'in the dashboard Audience section.\n'
                f'“{preview}”' if preview else
                f'🔔 {who}{handle} (id {user.id}) is trying to contact you — '
                f'please check in the dashboard Audience section.')
        sent = False
        for admin_id in admins:
            try:
                await context.bot.send_message(chat_id=admin_id, text=text)
                sent = True
            except Exception:
                logger.debug('Could not notify admin %s of user query',
                             admin_id, exc_info=True)
        if sent:
            await services.db.mark_admin_notified(int(user.id))
    except Exception:
        logger.debug('Could not record user query attention', exc_info=True)


async def check_user(update: Update, context: ContextTypes.DEFAULT_TYPE,
                     message: str | None = None, check_rate: bool = True) -> bool | None:
    '''
    True — access granted; False — denied; None — the user was just whitelisted
    via an access code (a welcome message has been sent, stop processing).
    '''
    services = get_services(context)
    cfg = services.cfg
    user = update.effective_user
    reply_target = update.effective_message

    if user is None:
        return False

    # keep the stored identity fresh for the system-prompt context block
    try:
        chat = update.effective_chat
        await services.db.set_user_identity(
            user.id, user.full_name, user.username,
            private=bool(chat and chat.type == 'private'))
    except Exception:
        logger.debug('Could not store user identity', exc_info=True)

    if (cfg.telegram.banlist_enabled
            and str(user.id) in await _stored_ids('banlist', services.db)):
        logger.warning(f'Restricted access to banned user: {user.id}')
        if reply_target is not None:
            await reply_target.reply_text('You are banned.')
        return False

    if cfg.telegram.access_codes:
        if str(user.id) not in await _stored_ids('whitelist', services.db):
            if message is not None and message.strip() in cfg.telegram.access_codes:
                await _add_to_whitelist(user.id, services.db)
                logger.info(f'Granted access to user {user.id} via access code')
                if reply_target is not None:
                    await reply_target.reply_text('You are now able to use this bot. Welcome!')
                    await services.chat.delete_chat(user.id)
                    outcome = await services.chat.process_text(
                        user.id, f"Hi! I'm {user.full_name}!")
                    await reply_target.reply_text(
                        outcome.text if outcome else 'Sorry, something went wrong.')
                return None
            logger.info(f'Restricted access to user: {user.id}')
            if reply_target is not None:
                await reply_target.reply_text(
                    f"Sorry, {user.full_name}, you don't have access to this bot.")
            return False

    if check_rate:
        allowed, _, limit = await ratelimit.check(cfg, services.db, user.id)
        if not allowed:
            logger.info(f'Rate limited user: {user.id} (limit {limit})')
            if reply_target is not None:
                await reply_target.reply_text(
                    'You are rate limited. Please wait a bit and try again.')
            return False
    # Granted private message from a real user = a query needing admin
    # attention (Audience red dot + throttled admin Telegram ping).
    await _record_query_and_notify(update, context, services)
    return True


async def _moderate_denied(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Denied users (no access / banned / rate-limited) never reach the
    handler body — and with it group moderation. Run the group gate once
    so their abusive, fraud or disallowed-link messages are still
    deleted instead of sitting in the group untouched.'''
    try:
        chat = update.effective_chat
        if chat is None or chat.type not in ('group', 'supergroup'):
            return
        from sirchatalot.tg.handlers import _group_message_allowed
        services = get_services(context)
        if services is None:
            return
        await _group_message_allowed(update, context, services)
    except Exception:
        logger.debug('Denied-user group moderation failed', exc_info=True)


def is_authorized(func):
    '''Handler decorator: run the handler only when access is granted.'''
    check_rate = func.__name__ not in NO_RATE_CHECK

    @wraps(func)
    async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        _em = update.effective_message
        text = _em.text if _em is not None else None
        access = await check_user(update, context, text, check_rate=check_rate)
        if access is not True:
            if access is False:
                await _moderate_denied(update, context)
            return None
        return await func(update, context, *args, **kwargs)
    return wrapped
