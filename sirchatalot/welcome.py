'''
Private + group welcome messages (Campaign/Audience features).

Configuration lives in MongoDB only — nothing about the bot's identity,
message text or media is baked into code:

- Private welcome: the ``private_welcome`` setting
  ({enabled, text, media}) plus a per-user ``private_welcome_at`` stamp
  on the users collection, claimed atomically so concurrent first
  messages can never double-send.
- Group welcome: one document per group in the ``group_welcomes``
  collection, keyed by chat id, completely independent per group. When
  no document exists for a group the legacy plain-text welcome from the
  group settings keeps working unchanged.

Both flows share variable rendering ({first_name}, {last_name},
{username}, {mention}, and for groups {group_name}/{member_count}) and
media sending (photo / video / GIF / document with the rendered text as
caption when it fits Telegram's 1024-char caption limit).
'''

from __future__ import annotations

import base64
import html
import re
from datetime import datetime, timezone
from io import BytesIO

from sirchatalot.logging_setup import get_logger

logger = get_logger('welcome')

PRIVATE_WELCOME_KEY = 'private_welcome'
GROUP_WELCOMES = 'group_welcomes'
DEFAULT_GROUP_BUTTON = 'Jazmin se baat kro 💬'
# How long a (chat, user) join is remembered to swallow duplicate
# chat_member deliveries for the same join event.
GROUP_JOIN_DEDUPE_SECONDS = 120.0
_recent_joins: dict = {}


def _user_field(user, name, default=''):
    value = getattr(user, name, default) if user is not None else default
    return value if value is not None else default


def render_welcome_text(template: str, *, user=None, group_name: str = '',
                        member_count=None, force_html: bool = False) -> tuple[str, bool]:
    '''Render one welcome template. Returns (text, html_mode).

    HTML mode is used when the template uses {mention} or simple HTML
    tags; variable values are always escaped in that mode so a crafted
    name cannot break the markup. ``force_html`` (used by the
    dashboard's Tag-in-group action) always renders {mention} as a
    tg://user?id= link so members without a username still get pinged;
    only the template's own text is escaped around it.'''
    # Operators often type literal "\n" sequences in the dashboard;
    # turn them into real line breaks so the sent message formats the
    # way the preview shows. Real newlines from the textarea pass through.
    raw_template = str(template or '').replace('\\n', '\n')
    template = raw_template
    first = str(_user_field(user, 'first_name'))
    last = str(_user_field(user, 'last_name'))
    username = str(_user_field(user, 'username'))
    user_id = _user_field(user, 'id', None)
    html_mode = force_html or '{mention}' in template or bool(
        re.search(r'<\/?(b|i|u|s|code|pre|a)\b', template))
    if force_html:
        # Operator text is plain text here: escape it so only the
        # mention links (and escaped values) form live markup.
        template = html.escape(raw_template)
    mention_name = first or username or 'there'
    if html_mode:
        mention = (f'<a href="tg://user?id={user_id}">'
                   f'{html.escape(mention_name)}</a>') if user_id \
            else html.escape(mention_name)
        values = {
            '{first_name}': html.escape(first),
            '{last_name}': html.escape(last),
            '{username}': html.escape(f'@{username}') if username else '',
            '{mention}': mention,
            '{group_name}': html.escape(str(group_name or '')),
            '{member_count}': html.escape(
                '' if member_count is None else str(member_count)),
        }
    else:
        values = {
            '{first_name}': first,
            '{last_name}': last,
            '{username}': f'@{username}' if username else '',
            '{mention}': f'@{username}' if username else mention_name,
            '{group_name}': str(group_name or ''),
            '{member_count}': '' if member_count is None else str(member_count),
        }
    text = template
    for token, value in values.items():
        text = text.replace(token, value)
    return text, html_mode


async def get_private_welcome(db) -> dict:
    cfg = await db.get_setting(PRIVATE_WELCOME_KEY) or {}
    if not isinstance(cfg, dict):
        cfg = {}
    return {'enabled': bool(cfg.get('enabled')),
            'text': str(cfg.get('text') or ''),
            'media': cfg.get('media') if isinstance(cfg.get('media'), dict) else None}


async def get_private_welcome_light(db) -> dict:
    '''Metadata-only private welcome (no media bytes pulled from Mongo).

    The stored setting embeds the welcome media as multi-MB base64, and
    maybe_send_private_welcome runs on every private message. The light
    read excludes ``value.media.data`` via a Mongo projection, so the
    hot path transfers a few hundred bytes instead of megabytes. Media
    metadata (filename/content_type) stays; ``data`` is absent.'''
    getter = getattr(db, 'get_setting_light', None)
    if getter is not None:
        cfg = await getter(PRIVATE_WELCOME_KEY,
                           exclude=('value.media.data',)) or {}
    else:
        cfg = await db.get_setting(PRIVATE_WELCOME_KEY) or {}
    if not isinstance(cfg, dict):
        cfg = {}
    return {'enabled': bool(cfg.get('enabled')),
            'text': str(cfg.get('text') or ''),
            'media': cfg.get('media') if isinstance(cfg.get('media'), dict) else None}


async def get_group_welcome(db, chat_id) -> dict | None:
    '''Per-group welcome document, or None when never configured (the
    legacy group-settings welcome then applies).'''
    return await db.collection(GROUP_WELCOMES).find_one(
        {'_id': str(chat_id)})


async def get_group_welcome_light(db, chat_id) -> dict | None:
    '''Group welcome without media bytes (metadata for dashboard views).'''
    return await db.collection(GROUP_WELCOMES).find_one(
        {'_id': str(chat_id)}, {'media.data': 0})


async def claim_private_welcome(db, user_id) -> bool:
    '''Atomically stamp the user as welcomed. True only for the caller
    that won the race (first message); False afterwards / on races.'''
    try:
        existing = await db.collection('users').find_one(
            {'_id': int(user_id)}, {'private_welcome_at': 1})
        if existing and existing.get('private_welcome_at'):
            return False
        result = await db.collection('users').update_one(
            {'_id': int(user_id), 'private_welcome_at': None},
            {'$set': {'private_welcome_at': datetime.now(timezone.utc)}},
            upsert=True)
    except Exception:
        logger.debug('Private welcome claim lost a race for a user',
                     exc_info=True)
        return False
    return bool(getattr(result, 'modified_count', 0)
                or getattr(result, 'upserted_id', None))


def _media_bytes(media: dict) -> tuple[bytes, str, str] | None:
    try:
        raw = base64.b64decode(str(media.get('data') or ''), validate=True)
    except Exception:
        return None
    if not raw:
        return None
    filename = str(media.get('filename') or 'welcome-media')
    ctype = str(media.get('content_type') or '')
    return raw, filename, ctype


def _sent_file_id(message, ctype: str) -> str:
    '''Telegram file_id of a just-sent media message ('' when unknown).

    Telegram caches uploaded files server-side: re-sending by file_id
    transfers no bytes, so welcome/broadcast media is uploaded only
    once instead of on every join/send.'''
    try:
        if message is None:
            return ''
        if ctype == 'image/gif':
            return str(getattr(getattr(message, 'animation', None),
                               'file_id', '') or '')
        if ctype.startswith('video/'):
            return str(getattr(getattr(message, 'video', None),
                               'file_id', '') or '')
        if ctype.startswith('image/'):
            photos = getattr(message, 'photo', None) or ()
            if photos:
                return str(getattr(photos[-1], 'file_id', '') or '')
            return ''
        return str(getattr(getattr(message, 'document', None),
                           'file_id', '') or '')
    except Exception:
        return ''


async def remember_private_media_file_id(db, file_id: str) -> None:
    '''Persist a Telegram file_id on the private-welcome media (cheap
    dotted update — the multi-MB data field is not rewritten).'''
    if not file_id:
        return
    try:
        await db.collection('settings').update_one(
            {'_id': f'cfg:{PRIVATE_WELCOME_KEY}'},
            {'$set': {'value.media.file_id': str(file_id)}})
        invalidate = getattr(db, '_invalidate_setting_caches', None)
        if callable(invalidate):
            invalidate(PRIVATE_WELCOME_KEY)
    except Exception:
        logger.debug('Could not store private welcome file_id',
                     exc_info=True)


async def remember_group_media_file_id(db, chat_id, file_id: str) -> None:
    '''Persist a Telegram file_id on a group-welcome media document.'''
    if not file_id:
        return
    try:
        await db.collection(GROUP_WELCOMES).update_one(
            {'_id': str(chat_id)},
            {'$set': {'media.file_id': str(file_id)}})
    except Exception:
        logger.debug('Could not store group welcome file_id',
                     exc_info=True)


async def get_group_welcome_for_send(db, chat_id) -> dict | None:
    '''Group welcome ready to SEND: light read (no media bytes) when a
    cached Telegram file_id can be re-sent, full read only for the
    first-ever upload of that media.'''
    doc = await get_group_welcome_light(db, chat_id)
    if doc is None:
        return None
    media = doc.get('media') if isinstance(doc.get('media'), dict) else None
    if media and not media.get('file_id') and not media.get('data'):
        full = await get_group_welcome(db, chat_id)
        if full is not None:
            return full
    return doc


async def send_media(bot, chat_id, media: dict, *, caption: str = '',
                     parse_mode: str | None = None, reply_markup=None):
    '''Send welcome media; returns the Telegram file_id on a fresh
    upload (so callers can cache it), True on a file_id re-send or when
    the bot double exposes no file_id, False on failure.

    With a cached file_id the media bytes never leave the server —
    Telegram serves its cached copy — which removes a multi-MB upload
    (and its NAT egress) from every subsequent welcome.'''
    media = media or {}
    file_id = str(media.get('file_id') or '')
    kwargs = {'caption': caption or None, 'parse_mode': parse_mode,
              'reply_markup': reply_markup}
    if file_id:
        ctype = str(media.get('content_type') or '')
        try:
            if ctype == 'image/gif':
                await bot.send_animation(chat_id, file_id, **kwargs)
            elif ctype.startswith('video/'):
                await bot.send_video(chat_id, file_id, **kwargs)
            elif ctype.startswith('image/'):
                await bot.send_photo(chat_id, file_id, **kwargs)
            else:
                await bot.send_document(chat_id, file_id, **kwargs)
        except Exception:
            logger.warning('Could not send welcome media by file_id',
                           exc_info=True)
            return False
        return True
    decoded = _media_bytes(media)
    if decoded is None:
        return False
    raw, filename, ctype = decoded
    from telegram import InputFile
    payload = InputFile(BytesIO(raw), filename=filename)
    try:
        if ctype == 'image/gif':
            message = await bot.send_animation(chat_id, payload, **kwargs)
        elif ctype.startswith('video/'):
            message = await bot.send_video(chat_id, payload, **kwargs)
        elif ctype.startswith('image/'):
            message = await bot.send_photo(chat_id, payload, **kwargs)
        else:
            message = await bot.send_document(chat_id, payload, **kwargs)
    except Exception:
        logger.warning('Could not send welcome media', exc_info=True)
        return False
    return _sent_file_id(message, ctype) or True


async def send_welcome(bot, chat_id, cfg: dict, *, user=None,
                       group_name: str = '', member_count=None,
                       button_label: str | None = None,
                       button_url: str | None = None) -> bool:
    '''Send one rendered welcome (optional media + caption, optional
    inline URL button). Text longer than a caption limit goes as its
    own message after the media.'''
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    text, html_mode = render_welcome_text(
        cfg.get('text') or '', user=user, group_name=group_name,
        member_count=member_count)
    parse_mode = 'HTML' if html_mode else None
    markup = None
    if button_url:
        label = (button_label or DEFAULT_GROUP_BUTTON)[:64]
        markup = InlineKeyboardMarkup(
            [[InlineKeyboardButton(label, url=button_url)]])
    media = cfg.get('media') if isinstance(cfg.get('media'), dict) else None
    try:
        if media:
            if text and len(text) <= 1024:
                return await send_media(
                    bot, chat_id, media, caption=text,
                    parse_mode=parse_mode, reply_markup=markup)
            sent = await send_media(bot, chat_id, media)
            if not text:
                return sent
            await bot.send_message(chat_id, text[:4096],
                                   parse_mode=parse_mode, reply_markup=markup)
            return sent
        if not text:
            return False
        await bot.send_message(chat_id, text[:4096], parse_mode=parse_mode,
                               reply_markup=markup)
        return True
    except Exception:
        logger.warning('Could not send welcome message', exc_info=True)
        return False


async def maybe_send_private_welcome(db, bot, user) -> bool:
    '''First-private-message welcome: sends the configured message once
    per user (atomic claim), then the caller continues normal chat.

    Hot path (every private message): check the LIGHT config first —
    no media bytes cross the wire. Only when this user actually wins
    the first-message claim do we fetch the full config (with media)
    to send it, once per new user.'''
    if user is None or getattr(user, 'is_bot', False):
        return False
    light = await get_private_welcome_light(db)
    if not light['enabled'] or not (light['text'] or light['media']):
        return False
    if not await claim_private_welcome(db, user.id):
        return False
    # With a cached Telegram file_id the light config is enough to send
    # (no media bytes at all); only a first-ever upload needs the full
    # config fetched from Mongo.
    light_media = light.get('media') if isinstance(
        light.get('media'), dict) else None
    if light_media and light_media.get('file_id'):
        cfg = light
    else:
        cfg = await get_private_welcome(db)
    if not cfg['enabled'] or not (cfg['text'] or cfg['media']):
        return False
    result = await send_welcome(bot, user.id, cfg, user=user)
    if isinstance(result, str) and result:
        await remember_private_media_file_id(db, result)
    return bool(result)


def group_join_seen(chat_id, user_id, now: float | None = None) -> bool:
    '''True when this (chat, user) join was already welcomed moments ago
    (duplicate chat_member delivery); otherwise records it.'''
    import time
    moment = time.time() if now is None else float(now)
    key = (str(chat_id), int(user_id))
    last = _recent_joins.get(key)
    _recent_joins[key] = moment
    for stale in [k for k, ts in _recent_joins.items()
                  if moment - ts > GROUP_JOIN_DEDUPE_SECONDS]:
        _recent_joins.pop(stale, None)
    return last is not None and moment - last <= GROUP_JOIN_DEDUPE_SECONDS


def forget_group_join(chat_id, user_id) -> None:
    '''Drop a dedupe record (used when the welcome send failed, so the
    sibling delivery path — chat_member vs new_chat_members service
    message — can still retry the welcome instead of being suppressed).'''
    _recent_joins.pop((str(chat_id), int(user_id)), None)
