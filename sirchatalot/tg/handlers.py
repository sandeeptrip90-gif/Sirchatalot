'''All Telegram command/message/callback handlers.'''

import asyncio
import os
import re
import time
import uuid
from functools import wraps
from io import BytesIO

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from sirchatalot import automation as automation_mod
from sirchatalot import leads as leads_mod
from sirchatalot import welcome as welcome_mod
from sirchatalot.commands import (ROLE_GROUP_OWNER, ROLE_MASTER,
                                  CommandContext)
from sirchatalot.groups import GroupStore
from sirchatalot.logging_setup import get_logger
from sirchatalot.tg import ratelimit
from sirchatalot.tg.auth import check_user, is_authorized
from sirchatalot.tg.services import get_services
from sirchatalot.tg.utils import (
    StatusReporter,
    resize_image_b64,
    send_message,
    split_reply_chunks,
    typing_action,
)

logger = get_logger('handlers')

VOICE_DIR = './data/voice'   # temporary downloads only; never permanent storage

# Jazmin-voice fallback for any failed turn (model down, generic
# exception, empty outcome). One wording everywhere — never expose a
# technical English error to Telegram users.
GENERIC_ERROR = 'Mai thodi der me baat karti hoon...'


def sanitize_filename(filename: str | None) -> str:
    '''Strip any path components and unsafe characters from an uploaded filename.'''
    name = os.path.basename(filename or '')
    name = re.sub(r'[^\w.() -]', '_', name, flags=re.UNICODE).strip('. ')
    if not name or name.startswith('.'):
        root, ext = os.path.splitext(filename or '')
        name = f'{uuid.uuid4().hex}{ext if len(ext) <= 10 else ""}'
    return name


def _status_reporter(update, services) -> StatusReporter:
    '''Live activity message only when the runtime setting allows it; off
    means the typing indicator alone (no status text before replies/media).'''
    chat_cfg = getattr(getattr(services, 'cfg', None), 'chat', None)
    enabled = bool(getattr(chat_cfg, 'show_activity_status', True))
    return StatusReporter(update, enabled=enabled)


def _track(context, user_id: int, messages) -> None:
    '''Remember the ids of the bot's answer messages for this user's last turn,
    so /retry and /undo can delete them (best effort, in-memory).'''
    ids = [m.message_id for m in messages if m is not None]
    context.application.bot_data.setdefault('answer_ids', {})[user_id] = ids


async def _delete_tracked(update, context, user_id: int) -> None:
    ids = context.application.bot_data.get('answer_ids', {}).pop(user_id, [])
    for message_id in ids:
        try:
            await context.bot.delete_message(chat_id=update.effective_chat.id,
                                             message_id=message_id)
        except Exception:
            logger.debug(f'Could not delete message {message_id}', exc_info=True)


async def _reply_outcome(update: Update, context, outcome) -> None:
    services = get_services(context)
    if outcome is None:
        await update.effective_message.reply_text(GENERIC_ERROR)
        return
    sent = []
    for image_bytes in outcome.media:
        sent.append(await update.effective_message.reply_photo(photo=image_bytes))
    if outcome.text:
        chat_cfg = getattr(getattr(services, 'cfg', None), 'chat', None)
        if getattr(chat_cfg, 'split_replies', False):
            max_bubbles = max(1, int(getattr(
                chat_cfg, 'max_reply_bubbles', 3) or 3))
            min_chars = max(1, int(getattr(
                chat_cfg, 'split_min_chars', 280) or 280))
            parts = (split_reply_chunks(
                outcome.text, max_parts=max_bubbles, min_chars=min_chars)
                if max_bubbles > 1 else [outcome.text])
        else:
            parts = [outcome.text]
        for index, part in enumerate(parts):
            if index > 0:
                # human-like pause between successive short messages
                try:
                    await context.bot.send_chat_action(
                        chat_id=update.effective_chat.id, action=ChatAction.TYPING)
                except Exception:
                    logger.debug('Typing indicator before split reply failed',
                                 exc_info=True)
                await asyncio.sleep(min(0.7 + len(part) / 220.0, 2.5))
            sent += await send_message(
                update, part,
                reply_to_message=(services.cfg.telegram.reply_to_message
                                  and index == 0))
    _track(context, update.effective_user.id, sent)
    # Sensitive tools paused for human approval: ask with buttons.
    for pending in getattr(outcome, 'pending_approvals', None) or []:
        token = pending.get('token')
        if not token:
            continue
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton(
                '✅ Approve', callback_data=f'tool_approve:{token}'),
            InlineKeyboardButton(
                '❌ Deny', callback_data=f'tool_deny:{token}')]])
        try:
            await update.effective_message.reply_text(
                '⚠️ <b>Approval required</b>\n'
                f'Tool: <code>{pending.get("tool") or ""}</code>\n'
                'Kuch abhi execute nahi hua. Sirf aap ya master admin '
                'approve kar sakte hain.',
                parse_mode='HTML', reply_markup=keyboard)
        except Exception:
            logger.debug('Could not send approval prompt', exc_info=True)


# ---- shared command adapter ----

GROUP_TYPES = ('group', 'supergroup')


def _is_group_chat(chat) -> bool:
    return chat is not None and chat.type in GROUP_TYPES


async def _is_group_admin(update, context) -> bool:
    chat = update.effective_chat
    if not _is_group_chat(chat):
        return False
    user = update.effective_user
    if user is None:
        # Anonymous admin: an admin posting as the group itself arrives
        # with no from_user but sender_chat set to this same group chat.
        # Only admins can post that way, so treat it as an admin message
        # (moderation-exempt) exactly like a named admin.
        message = _effective_message(update)
        sender_chat = getattr(message, 'sender_chat', None)
        return bool(sender_chat is not None
                    and int(getattr(sender_chat, 'id', 0) or 0) == int(chat.id))
    try:
        member = await context.bot.get_chat_member(chat.id, user.id)
        return member.status in ('administrator', 'creator')
    except Exception:
        logger.debug('Could not check group admin status', exc_info=True)
        return False


async def _bot_paused(services) -> bool:
    return (await services.db.get_meta('bot_paused')) == '1'


async def _actor_is_admin(update, context) -> bool:
    '''True only for administrators: configured admin ids (master),
    global owners and per-group owners — all resolved from config and
    MongoDB at call time, never from a hardcoded id list. Regular
    users are never admins; they simply chat.'''
    user = getattr(update, 'effective_user', None)
    if user is None:
        return False
    services = get_services(context)
    center = getattr(services, 'commands', None)
    if center is not None:
        try:
            chat = getattr(update, 'effective_chat', None)
            role = await center.role_for(
                user.id, chat.id if chat is not None else None)
            if role in (ROLE_MASTER, ROLE_GROUP_OWNER):
                return True
        except Exception:
            logger.debug('Could not resolve actor role', exc_info=True)
    return _actor_is_master(services, user.id)


def _admin_only(func):
    '''Gate a slash-command handler (or its inline buttons) to admins.

    Non-admins get no execution and no reply advertising the command;
    they can still chat normally — behaviour and tools are controlled
    from the dashboard. Callback queries are answered so the client's
    spinner stops.'''
    @wraps(func)
    async def wrapped(update, context, *args, **kwargs):
        if not await _actor_is_admin(update, context):
            query = getattr(update, 'callback_query', None)
            if query is not None:
                try:
                    await query.answer()
                except Exception:
                    pass
            return None
        return await func(update, context, *args, **kwargs)
    return wrapped


def _effective_message(update):
    '''The message this update is about, whatever its kind.

    update.message is None for edited messages, channel posts and several
    other update types, while effective_message always points at the
    relevant message. Handlers must never assume .message exists — doing
    so crashed live with "'NoneType' object has no attribute 'text'" when
    a photo caption was edited in a group.'''
    return (getattr(update, 'effective_message', None)
            or getattr(update, 'message', None))


def _reply_context(update) -> dict | None:
    '''Structured reference to the message this one replies to, if any.

    Role is 'assistant' for bot messages and 'user' otherwise; the quoted
    Telegram date is kept as ts so the bot can mention when it was sent.
    '''
    message = _effective_message(update)
    quoted = getattr(message, 'reply_to_message', None) if message else None
    if quoted is None:
        return None
    text = (getattr(quoted, 'text', None) or getattr(quoted, 'caption', None) or '').strip()
    if not text:
        if getattr(quoted, 'photo', None):
            text = '[photo]'
        elif getattr(quoted, 'document', None):
            text = '[file]'
        elif getattr(quoted, 'voice', None):
            text = '[voice message]'
        elif getattr(quoted, 'video', None) or getattr(quoted, 'video_note', None):
            text = '[video]'
        elif getattr(quoted, 'sticker', None):
            text = '[sticker]'
        else:
            text = '[message]'
    sender = getattr(quoted, 'from_user', None)
    result = {
        'role': 'assistant' if getattr(sender, 'is_bot', False) else 'user',
        'text': ' '.join(text.split())[:300],
    }
    date = getattr(quoted, 'date', None)
    if date is not None:
        try:
            result['ts'] = date.isoformat()
        except Exception:
            pass
    return result


async def _attach_quoted_photo(update, context, services) -> None:
    '''Attach the photo this message replies to, so the model sees the exact
    media being referenced (reply prefix carries only its caption text).'''
    message = _effective_message(update)
    quoted = getattr(message, 'reply_to_message', None) if message else None
    photos = getattr(quoted, 'photo', None) if quoted else None
    if not photos:
        return
    own_photos = getattr(message, 'photo', None) or []
    if own_photos and photos[-1].file_unique_id == own_photos[-1].file_unique_id:
        return  # the new photo already is the quoted one
    try:
        photo = photos[-1]
        tg_file = await context.bot.get_file(photo.file_id)
        image_bytes = await tg_file.download_as_bytearray()
        image_b64 = await resize_image_b64(bytes(image_bytes),
                                           services.cfg.chat.image_size)
        if image_b64:
            await services.chat.add_image(
                update.effective_user.id, image_b64, file_id=photo.file_id,
                file_unique_id=photo.file_unique_id,
                file_size=photo.file_size or len(image_bytes))
    except Exception:
        logger.warning('Could not attach quoted photo for reply', exc_info=True)


async def _record_media(services, **kwargs) -> None:
    '''Best-effort media-index entry (MongoDB vs Filebase/S3 tracking).'''
    try:
        await services.db.record_media(**kwargs)
    except Exception:
        logger.warning('Could not record media index entry', exc_info=True)


def _parse_command(text: str) -> tuple[str, list[str], str]:
    match = re.match(r'^/(\w+)(?:@\w+)?\s*(.*)$', text or '', re.DOTALL)
    if not match:
        return '', [], ''
    name = match.group(1).lower()
    rest = match.group(2).strip()
    return name, rest.split(), rest


async def run_ishani_command(update: Update, context: ContextTypes.DEFAULT_TYPE,
                             name: str | None = None) -> None:
    '''Telegram adapter: identical business logic to the dashboard executor.'''
    services = get_services(context)
    center = getattr(services, 'commands', None)
    if center is None:
        await update.effective_message.reply_text(
            'The command center is not available.')
        return
    _msg = _effective_message(update)
    parsed_name, args, rest = _parse_command(
        _msg.text if _msg and _msg.text else '')
    name = (name or parsed_name).lower()
    if not name:
        return
    if await _bot_paused(services) and name not in ('start', 'stop', 'help'):
        return
    confirmed = False
    if args and args[-1].casefold() in ('confirm', 'yes'):
        confirmed = True
        args = args[:-1]
        rest = ' '.join(args)
    chat = update.effective_chat
    user = update.effective_user
    reply_to = None
    if _msg and _msg.reply_to_message:
        reply_to = _msg.reply_to_message.from_user
    ctx = CommandContext(
        actor_id=user.id,
        actor_name=user.first_name or user.full_name or '',
        username=user.username or '',
        chat_id=chat.id if chat else None,
        chat_type=chat.type if chat else 'private',
        args=args,
        text=rest,
        is_group_admin=await _is_group_admin(update, context),
        confirmed=confirmed,
        origin='telegram',
        bot=context.bot,
        reply_to_user_id=(reply_to.id if reply_to and not reply_to.is_bot else None),
    )
    result = await center.execute(name, ctx)
    if result.needs_confirmation:
        await update.effective_message.reply_text(
            f'{result.text}\nSend /{name} ' +
            (' '.join(args) + ' ' if args else '') + 'confirm')
        return
    if result.text:
        await send_message(update, result.text,
                           reply_to_message=services.cfg.telegram.reply_to_message)


def command_handler(name: str):
    '''Build a PTB handler that routes one slash command through the executor.'''
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await run_ishani_command(update, context, name)
    handler.__name__ = f'{name}_command'
    return is_authorized(handler)


# ---- commands ----

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _msg = _effective_message(update)
    access = await check_user(update, context, _msg.text if _msg else None)
    if access is not True:
        return
    await run_ishani_command(update, context, 'start')


@is_authorized
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await run_ishani_command(update, context, 'help')


@is_authorized
@_admin_only
async def statistics_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    text = await services.chat.stats_text(update.effective_user.id)
    await update.effective_message.reply_text(text or 'There are no statistics yet.')


@is_authorized
@_admin_only
async def delete_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    deleted = await services.chat.delete_chat(update.effective_user.id)
    if deleted:
        await update.effective_message.reply_text('Chat history deleted')
    else:
        await update.effective_message.reply_text(
            'It seems like there is no history with you.')


@is_authorized
@_admin_only
async def limit_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    allowed, used, limit = await ratelimit.check(
        services.cfg, services.db, update.effective_user.id, record=False)
    if limit is None:
        await update.effective_message.reply_text('Unlimited')
        return
    window = services.cfg.rate_limit.window_seconds
    text = f'You have used {used}/{limit} messages per {window} seconds.'
    if not allowed:
        text += ' Please wait.'
    await update.effective_message.reply_text(text)


# ---- model selection ----

def _model_keyboard(services, current: str | None) -> InlineKeyboardMarkup:
    current = current or services.cfg.default_model
    buttons = []
    for spec in services.cfg.models:
        label = f'✅ {spec.name}' if spec.name == current else spec.name
        buttons.append([InlineKeyboardButton(label, callback_data=f'model:{spec.name}')])
    return InlineKeyboardMarkup(buttons)


@is_authorized
@_admin_only
async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    current = await services.db.get_selected_model(update.effective_user.id)
    lines = ['Choose the AI model. Current selection is marked with ✅.\n']
    for spec in services.cfg.models:
        caps = [c for c, on in (('vision', spec.vision), ('tools', spec.tools)) if on]
        lines.append(f'* {spec.name}' + (f' ({", ".join(caps)})' if caps else ''))
    await update.effective_message.reply_text(
        '\n'.join(lines), reply_markup=_model_keyboard(services, current))


@is_authorized
@_admin_only
async def model_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    query = update.callback_query
    await query.answer()
    name = query.data.removeprefix('model:')
    user_id = update.effective_user.id
    if not await services.registry.select(user_id, name):
        await query.edit_message_text('This model is not available anymore.')
        return
    logger.info(f'User {user_id} switched model to {name}')
    await query.edit_message_text(f'Model switched to {name}.')


# ---- memory ----

def _memory_keyboard(memories) -> InlineKeyboardMarkup | None:
    if not memories:
        return None
    rows = []
    row = []
    for index, memory in enumerate(memories, 1):
        row.append(InlineKeyboardButton(f'🗑 {index}',
                                        callback_data=f'memory:del:{memory["id"]}'))
        if len(row) == 4:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([InlineKeyboardButton('🧹 Clear all', callback_data='memory:clear')])
    return InlineKeyboardMarkup(rows)


def _memory_text(memories) -> str:
    if not memories:
        return 'I have no memories about you.'
    lines = ['What I remember about you:\n']
    lines += [f'{i}. {m["content"]}' for i, m in enumerate(memories, 1)]
    lines.append('\nUse the buttons to delete a memory by its number.')
    return '\n'.join(lines)


@is_authorized
@_admin_only
async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    if services.chat.memory is None:
        await update.effective_message.reply_text('Memory is not enabled.')
        return
    memories = await services.chat.memory.list(update.effective_user.id)
    await update.effective_message.reply_text(
        _memory_text(memories), reply_markup=_memory_keyboard(memories))


@is_authorized
@_admin_only
async def memory_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    query = update.callback_query
    await query.answer()
    if services.chat.memory is None:
        return
    user_id = update.effective_user.id
    action = query.data.removeprefix('memory:')
    if action == 'clear':
        await services.chat.memory.clear(user_id)
    elif action.startswith('del:'):
        await services.chat.memory.delete(user_id, int(action.removeprefix('del:')))
    memories = await services.chat.memory.list(user_id)
    await query.edit_message_text(_memory_text(memories),
                                  reply_markup=_memory_keyboard(memories))


# ---- per-user tool toggles ----

def _tool_groups(services) -> list[str]:
    from sirchatalot.tools import ToolContext, registry as tool_registry
    chat = services.chat
    probe = ToolContext(user_id=0, image_engine=chat.image_engine,
                        web_search=chat.web_search, url_opener=chat.url_opener,
                        files_rag=chat.files_rag, memory=chat.memory)
    return tool_registry.groups(probe)


def _tools_view(services, disabled: set[str]):
    groups = _tool_groups(services)
    mcp_names = {s.name for s in services.cfg.mcp_servers}
    if not groups:
        return 'No tools are available in this deployment.', None
    rows = []
    for group in groups:
        label = f'MCP: {group}' if group in mcp_names else group
        mark = '🚫' if group in disabled else '✅'
        rows.append([InlineKeyboardButton(f'{mark} {label}',
                                          callback_data=f'tools:{group}')])
    text = ('Tools available to the AI. Tap to enable/disable a tool '
            '(or a whole MCP server) for your chats.')
    return text, InlineKeyboardMarkup(rows)


@is_authorized
@_admin_only
async def tools_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    disabled = await services.db.get_disabled_tools(update.effective_user.id)
    text, keyboard = _tools_view(services, disabled)
    await update.effective_message.reply_text(text, reply_markup=keyboard)


@is_authorized
@_admin_only
async def tools_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    query = update.callback_query
    await query.answer()
    user_id = update.effective_user.id
    group = query.data.removeprefix('tools:')
    disabled = await services.db.get_disabled_tools(user_id)
    disabled ^= {group}
    await services.db.set_disabled_tools(user_id, disabled)
    logger.info(f'User {user_id} toggled tool group {group} '
                f'({"off" if group in disabled else "on"})')
    text, keyboard = _tools_view(services, disabled)
    await query.edit_message_text(text, reply_markup=keyboard)


# ---- styles ----

@is_authorized
@_admin_only
async def style_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    styles = (await services.persona.get_persona()).get('styles') or {}
    if not styles:
        await update.effective_message.reply_text('No styles are configured.')
        return
    keyboard = [[InlineKeyboardButton(name, callback_data=f'style:{name}')]
                for name in styles]
    keyboard.append([InlineKeyboardButton('[Default]', callback_data='style:default')])
    msg = ('Please choose a style for the bot.\n'
           'Your current chat session will be deleted.\n\n'
           'Styles description:\n')
    for name, style in styles.items():
        description = style.get('description', '') if isinstance(style, dict) else ''
        msg += f'* {name}: {description}\n'
    await update.effective_message.reply_text(msg, reply_markup=InlineKeyboardMarkup(keyboard))


@is_authorized
@_admin_only
async def style_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    query = update.callback_query
    await query.answer()
    name = query.data.removeprefix('style:')
    user = update.effective_user
    style = None if name == 'default' else name
    if not await services.chat.set_style(user.id, style):
        await query.edit_message_text('This style is not available.')
        return
    logger.info(f'User {user.id} switched style to {name}')
    outcome = await services.chat.process_text(
        user.id, f"Hi, I'm {user.full_name}! Please introduce yourself.")
    await query.edit_message_text(outcome.text if outcome and outcome.text
                                  else 'Style changed.')


# ---- messages ----

# Natural file-request language (no command needed): delivery verbs and
# generic type words a user might use in plain chat.
_ASSET_VERB_TOKENS = {
    'bhej', 'bhejo', 'bhejna', 'send', 'share', 'chahiye', 'provide',
    'forward', 'do', 'de', 'dedo', 'nikalo',
}
_ASSET_TYPE_GROUPS = {
    'image': {'photo', 'image', 'pic', 'picture', 'tasveer', 'screenshot'},
    'video': {'video'},
    'audio': {'audio', 'song', 'gaana', 'voice'},
    'document': {'file', 'document', 'doc'},
}
_ASSET_KIND_EXTS = {
    'image': {'png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp', 'tiff', 'tif',
              'heic', 'heif', 'avif', 'ico', 'svg'},
    'video': {'mp4', 'mov', 'webm', 'avi', 'mkv', 'm4v'},
    'audio': {'mp3', 'wav', 'ogg', 'aac', 'flac', 'm4a'},
    'document': {'pdf', 'doc', 'docx', 'ppt', 'pptx', 'xls', 'xlsx',
                 'txt', 'md', 'csv'},
}


def _strip_md_markers(text: str) -> str:
    '''Remove Markdown formatting syntax (**bold**, *italic*, `code`,
    headings, [text](url)) keeping the words — for plain-text contexts
    (photo captions, fallbacks) where Telegram would show raw markers.'''
    out = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', r'\1: \2', str(text or ''))
    out = re.sub(r'\*\*(.+?)\*\*', r'\1', out, flags=re.DOTALL)
    out = re.sub(r'__(.+?)__', r'\1', out, flags=re.DOTALL)
    out = re.sub(r'(?<!\*)\*([^*\n]+)\*(?!\*)', r'\1', out)
    out = re.sub(r'`([^`\n]+)`', r'\1', out)
    out = re.sub(r'(?m)^\s{0,3}#{1,6}\s+', '', out)
    return out


def _clean_asset_caption(value: str, limit: int = 200) -> str:
    '''One short caption line: whitespace collapsed, OCR labels stripped,
    cut at a word boundary so raw OCR dumps never reach the user.'''
    text = ' '.join(_strip_md_markers(str(value or '')).split()).strip()
    text = re.sub(r'^(TEXT|DESCRIPTION|CAPTION)\s*:\s*', '', text,
                  flags=re.IGNORECASE)
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(' ', 1)[0].rstrip()
    return cut or text[:limit]


def _caption_from_rag(value: str, limit: int = 160) -> str:
    '''Short caption derived from the file's RAG text: the TEXT section
    when present (OCR output), labels stripped, first sentence/line only,
    cut at a word boundary. Never a raw TEXT:/DESCRIPTION: dump.'''
    text = ' '.join(str(value or '').split()).strip()
    if not text:
        return ''
    match = re.search(r'\bTEXT:\s*(.*?)(?=\b(?:DESCRIPTION|CAPTION):|$)',
                      text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    text = re.sub(r'\b(TEXT|DESCRIPTION|CAPTION):\s*', '', text,
                  flags=re.IGNORECASE).strip()
    if not text:
        return ''
    sentence = re.split(r'(?<=[.!?])\s+', text)[0].strip()
    candidate = sentence if len(sentence) >= 40 else text
    if len(candidate) <= limit:
        return candidate
    return candidate[:limit].rsplit(' ', 1)[0].rstrip() or candidate[:limit]


def _asset_caption(best: dict, filename: str) -> str:
    '''Caption for a delivered company file, in priority order:
    1. control — admin caption (dashboard caption box / ✎ edit);
    2. RAG — first short line of the file's indexed text;
    3. tag; 4. filename. PDFs are never OCR'd, so for stored-only PDFs
    the caption is admin caption or tag.'''
    cleaned = _clean_asset_caption(str(best.get('caption') or ''))
    if cleaned:
        return cleaned
    rag_caption = _caption_from_rag(str(best.get('excerpt') or ''))
    if rag_caption:
        return rag_caption
    tag = _clean_asset_caption(str(best.get('tag') or ''))
    if tag:
        return tag
    stem = filename.rsplit('.', 1)[0] if '.' in filename else filename
    return _clean_asset_caption(stem.replace('_', ' ').replace('-', ' ')) \
        or filename


async def _maybe_deliver_learning_asset(update, context, services,
                                        text: str) -> bool:
    '''Deliver a saved company file when the user asks for it in plain
    chat — like Q&A, no command needed. Matching is by filename/tag
    tokens plus the file's type/extension: "company pdf" sends the
    matching PDF, "apk do" sends the saved APK. Returns True when a
    file was sent (caller skips the AI reply).'''
    try:
        db = services.db
        if getattr(services, 'persona', None) is not None:
            behaviour = await services.persona.get_behaviour()
            media = behaviour.get('media') or {}
            if isinstance(media, dict) and not media.get(
                    'auto_send_assets', True):
                return False
        assets = [doc async for doc in
                  db.collection('learning_assets').find({})
                  .sort('created_at', -1).limit(100)]
    except Exception:
        logger.debug('Could not list learning assets for delivery',
                     exc_info=True)
        return False
    if not assets:
        return False
    low = re.sub(r'\s+', ' ', str(text or '').casefold()).strip()
    if not low:
        return False
    tokens = set(re.findall(r'[a-z0-9]+', low))
    verb = bool(tokens & _ASSET_VERB_TOKENS) or 'de do' in low \
        or 'bhej do' in low
    type_groups_hit = {name for name, words in _ASSET_TYPE_GROUPS.items()
                       if tokens & words}

    best = None
    best_score = -1
    for doc in assets:
        filename = str(doc.get('filename') or '')
        if not filename:
            continue
        stem_full = filename.rsplit('.', 1)[0].casefold().strip()
        ext = filename.rsplit('.', 1)[-1].casefold().strip() \
            if '.' in filename else ''
        tag = str(doc.get('tag') or '').casefold().strip()
        stem_tokens = {w for w in re.findall(r'[a-z0-9]+', stem_full)
                       if len(w) > 2}
        tag_tokens = {w for w in re.findall(r'[a-z0-9]+', tag)
                      if len(w) > 2}
        overlap = len((stem_tokens | tag_tokens) & tokens)
        exact = bool(stem_full and stem_full in low) \
            or bool(tag and tag in low)
        ext_hit = bool(ext and ext in tokens)
        kind_hit = any(
            ext in exts for group, exts in _ASSET_KIND_EXTS.items()
            if group in type_groups_hit)
        score = overlap * 10 + (50 if ext_hit else 0) \
            + (30 if kind_hit else 0) + (100 if exact else 0)
        deliver = exact or (overlap >= 1 and (verb or ext_hit)) \
            or (verb and (ext_hit or kind_hit))
        if not deliver:
            continue
        if score > best_score:
            best = doc
            best_score = score
    if best is None and verb and type_groups_hit and len(assets) == 1:
        # Generic ask ("file bhej do") with a single saved file: send it.
        best = assets[0]
    if best is None:
        return False
    filename = str(best.get('filename') or '')
    from sirchatalot.db import COMMON_USER
    data = await db.get_document(COMMON_USER, filename)
    if not data:
        return False
    caption = _asset_caption(best, filename)
    ext = filename.rsplit('.', 1)[-1].casefold() if '.' in filename else ''
    is_image = (str(best.get('kind') or '').casefold() == 'image'
                or ext in _ASSET_KIND_EXTS['image'])
    chat_id = update.effective_chat.id
    try:
        if is_image:
            # Image assets go as a photo (with caption text); if Telegram
            # rejects the photo (size/format), fall back to a document.
            try:
                await context.bot.send_photo(
                    chat_id=chat_id, photo=BytesIO(data),
                    caption=caption or None)
            except Exception:
                logger.debug('send_photo failed for %s; sending document',
                             filename, exc_info=True)
                await context.bot.send_document(
                    chat_id=chat_id, document=BytesIO(data),
                    filename=filename, caption=caption or None)
        else:
            await context.bot.send_document(
                chat_id=chat_id, document=BytesIO(data),
                filename=filename, caption=caption or None)
    except Exception:
        logger.warning('Could not deliver learning asset %s', filename,
                       exc_info=True)
        return False
    return True


# ---- question-triggered reference image (screenshot style) ----
# When a user asks a topic question ("profit kya hai?") and a saved
# reference image matches that topic, the AI answer is sent AS the
# photo caption in one message. Caption length/emoji style follows the
# operator's behaviour settings (quality max_characters / max_emojis),
# with a short default cap so captions never become long dumps.

_QUESTION_STOPWORDS = {
    'kya', 'hai', 'hain', 'ka', 'ki', 'ke', 'ko', 'mein', 'me', 'par',
    'aur', 'kitna', 'kitni', 'kitne', 'kaise', 'kab', 'kahan', 'kyun',
    'batao', 'bata', 'bolo', 'tell', 'what', 'is', 'the', 'of', 'how',
    'much', 'does', 'you', 'mujhe', 'mera', 'mere', 'aap', 'tum', 'yeh',
    'woh', 'hota', 'hoti', 'hoga', 'honge', 'lagta', 'chahiye',
}


def _topic_tokens(text: str, ignore: set | None = None) -> set:
    tokens = {w for w in re.findall(r'[a-z0-9%]+', str(text or '').casefold())
              if len(w) > 2 and w not in _QUESTION_STOPWORDS}
    if ignore:
        tokens -= ignore
    return tokens


def _reference_image_doc(assets: list, question: str,
                         ignore_tokens: set | None = None):
    '''Best matching saved reference IMAGE for a chat question, or None.
    Weighted token match: tag/caption hits beat filename, which beats
    excerpt (RAG decode text) hits. Pure questions like "profit kya
    hai" match via the (auto-)tag; greetings match nothing. Brand tokens
    (the configured company name) are ignored so a generic company
    question does not attach a random image.'''
    ignore = {str(t).casefold() for t in (ignore_tokens or set())}
    q_tokens = _topic_tokens(question, ignore)
    if not q_tokens:
        return None
    low = str(question or '').casefold()
    best = None
    best_score = 0
    for doc in assets:
        filename = str(doc.get('filename') or '')
        if not filename:
            continue
        ext = filename.rsplit('.', 1)[-1].casefold() if '.' in filename else ''
        if not (str(doc.get('kind') or '').casefold() == 'image'
                or ext in _ASSET_KIND_EXTS['image']):
            continue
        score = 0
        score += 3 * len(_topic_tokens(doc.get('tag'), ignore) & q_tokens)
        score += 3 * len(_topic_tokens(doc.get('caption'), ignore) & q_tokens)
        stem = filename.rsplit('.', 1)[0] if '.' in filename else filename
        score += 2 * len(_topic_tokens(stem.replace('_', ' ')
                                       .replace('-', ' '), ignore) & q_tokens)
        score += len(_topic_tokens(doc.get('excerpt'), ignore) & q_tokens)
        tag = str(doc.get('tag') or '').strip()
        if tag and tag.casefold() in low:
            score += 50
        if score > best_score:
            best = doc
            best_score = score
    return best if best_score >= 3 else None


async def _find_reference_image(services, question: str):
    try:
        assets = [doc async for doc in
                  services.db.collection('learning_assets').find({})
                  .sort('created_at', -1).limit(100)]
    except Exception:
        logger.debug('Could not list learning assets for reference image',
                     exc_info=True)
        return None
    # The company name alone ("Spurs Live") is not a topic: every saved
    # company image mentions it. Ignore those brand tokens so a generic
    # "Spurs Live ke baare me batao" never attaches a random poster; a
    # specific topic word (income plan, profit, overview...) still matches.
    brand_tokens = set()
    try:
        persona_store = getattr(services, 'persona', None)
        if persona_store is not None:
            persona = await persona_store.get_persona()
            company = (persona or {}).get('company') or {}
            brand_tokens = _topic_tokens(company.get('name'))
    except Exception:
        logger.debug('Could not read company name for reference image',
                     exc_info=True)
    return _reference_image_doc(assets, question, brand_tokens)


async def _behaviour_caption_parts(services, text: str) -> tuple[str, str]:
    '''(caption, followup) for an AI answer attached to a photo. Short
    by design: behaviour quality limits apply (emoji cap from
    behaviour/quality, char cap = quality max_characters when under the
    Telegram 1024 limit, else a short 700-char default). The remainder
    goes out as a normal follow-up text, so nothing is lost.'''
    from sirchatalot.persona import _limit_emojis, emoji_limit

    # Captions/follow-ups go out as plain text: strip Markdown markers
    # first so **bold** never shows literally under a photo.
    cleaned = _strip_md_markers(str(text or '')).strip()
    limit = 700
    emoji_cap = 1
    try:
        behaviour = await services.persona.get_behaviour()
        quality = behaviour.get('quality') or {}
        emoji_cap = emoji_limit(behaviour)
        qmax = int(quality.get('max_characters') or 0)
        if 0 < qmax < 1024:
            limit = qmax
    except Exception:
        logger.debug('Could not read behaviour for caption limits',
                     exc_info=True)
    limited = (cleaned if emoji_cap is None
               else _limit_emojis(cleaned, max(0, emoji_cap)))
    if len(limited) <= limit:
        return limited, ''
    cut = limited[:limit]
    newline_at = cut.rfind('\n')
    if newline_at > limit // 2:
        caption = cut[:newline_at]
    else:
        caption = cut.rsplit(' ', 1)[0] or limited[:limit]
    caption = caption.rstrip()
    followup = limited[len(caption):].strip()
    return caption, followup


async def _maybe_attach_reference_image(update, context, services,
                                        question: str, answer_text: str) -> bool:
    '''Screenshot style: matched reference image as ONE photo message
    with the (behaviour-shortened) AI answer as its caption. Returns
    True when sent (caller skips the plain text reply).'''
    if not str(question or '').strip() or not str(answer_text or '').strip():
        return False
    try:
        behaviour = await services.persona.get_behaviour()
        media = behaviour.get('media') or {}
        if isinstance(media, dict) and not media.get(
                'attach_reference_image', True):
            return False
    except Exception:
        logger.debug('Could not read behaviour for reference image',
                     exc_info=True)
    doc = await _find_reference_image(services, question)
    if doc is None:
        return False
    filename = str(doc.get('filename') or '')
    from sirchatalot.db import COMMON_USER
    try:
        data = await services.db.get_document(COMMON_USER, filename)
    except Exception:
        logger.debug('Could not load reference image %s', filename,
                     exc_info=True)
        return False
    if not data:
        return False
    caption, followup = await _behaviour_caption_parts(services, answer_text)
    chat_id = update.effective_chat.id
    sent = []
    try:
        try:
            sent.append(await context.bot.send_photo(
                chat_id=chat_id, photo=BytesIO(data), caption=caption or None))
        except Exception:
            logger.debug('send_photo failed for %s; sending document',
                         filename, exc_info=True)
            sent.append(await context.bot.send_document(
                chat_id=chat_id, document=BytesIO(data), filename=filename,
                caption=caption or None))
    except Exception:
        logger.warning('Could not attach reference image %s', filename,
                       exc_info=True)
        return False
    if followup:
        # The photo + caption is bubble 1; the remainder is bubble 2 at
        # most (custom max_reply_bubbles stays under operator control).
        for chunk in split_reply_chunks(followup, max_parts=1, min_chars=1):
            try:
                sent.append(await context.bot.send_message(
                    chat_id=chat_id, text=chunk))
            except Exception:
                logger.debug('Could not send caption follow-up text',
                             exc_info=True)
    tracked = [m for m in sent if m is not None and hasattr(m, 'message_id')]
    if tracked:
        _track(context, update.effective_user.id, tracked)
    return True


@is_authorized
async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    chat = update.effective_chat
    # Natural-language teach: a master/admin message starting with a
    # configured teach phrase ("yaad rakho ke ...") becomes a
    # confirm-before-save lesson proposal instead of a normal reply.
    try:
        _auto_cfg = await automation_mod.get_config(services.db)
        _em = _effective_message(update)
        _lesson = automation_mod.extract_teach(
            (_em.text or _em.caption or '') if _em else '', _auto_cfg)
    except Exception:
        _lesson = None
    if _lesson:
        _allowed = _actor_is_master(services, update.effective_user.id)
        if not _allowed and _is_group_chat(chat):
            _allowed = await _is_group_admin(update, context)
        if _allowed:
            _token = uuid.uuid4().hex[:16]
            _pending_teach[_token] = {
                'actor_id': update.effective_user.id,
                'lesson': _lesson, 'ts': time.time()}
            _keyboard = InlineKeyboardMarkup([[
                InlineKeyboardButton(
                    '💾 Save lesson', callback_data=f'teach_save:{_token}'),
                InlineKeyboardButton(
                    '❌ Cancel', callback_data=f'teach_cancel:{_token}')]])
            await update.effective_message.reply_text(
                f'📚 Ye lesson save karun?\n\n“{_lesson}”\n\n'
                'Confirm karne par hi save hoga.',
                reply_markup=_keyboard)
            return
    scope = history_id = group = None
    if _is_group_chat(chat):
        if not await _group_message_allowed(update, context, services):
            return
        groups = getattr(services, 'groups', None)
        if groups is not None:
            group = await groups.effective_settings(chat.id)
        scope = f'group:{chat.id}'
        history_id = chat.id
    elif await _bot_paused(services):
        return
    _em = _effective_message(update)
    if _em is None:
        return
    _text = _em.text or _em.caption or ''
    # Direct file/photo requests are delivered first: no welcome or status
    # text is sent ahead of the requested media.
    if _text and await _maybe_deliver_learning_asset(
            update, context, services, _text):
        return
    if not _is_group_chat(chat):
        # Private welcome: fires once per user (atomic claim in MongoDB),
        # then the normal AI pipeline continues with the original message.
        try:
            await welcome_mod.maybe_send_private_welcome(
                services.db, context.bot, update.effective_user)
        except Exception:
            logger.debug('Private welcome failed', exc_info=True)
        try:
            await leads_mod.set_flag(services.db, update.effective_user.id,
                                     'dm_nudged')
        except Exception:
            logger.debug('Lead dm_nudged flag failed', exc_info=True)
    status = _status_reporter(update, services)
    async with typing_action(context, update.effective_chat.id):
        await _attach_quoted_photo(update, context, services)
        outcome = await services.chat.process_text(
            update.effective_user.id, _em.text or _em.caption or '', on_status=status,
            scope=scope, history_id=history_id, group=group,
            reply_to=_reply_context(update), include_sources=False,
            rag_grounded=bool(group and group.get('group_mode')
                              == 'all_except_admins'))
    await status.cleanup()
    # Topic question with a saved reference image: send the image with
    # the answer as its (behaviour-shortened) caption, screenshot-style.
    if (outcome is not None and outcome.text
            and not getattr(outcome, 'media', None)
            and not getattr(outcome, 'pending_approvals', None)):
        try:
            if await _maybe_attach_reference_image(
                    update, context, services, _text, outcome.text):
                return
        except Exception:
            logger.debug('Reference image attach failed', exc_info=True)
    await _reply_outcome(update, context, outcome)


# ---- group knowledge capture: transcript buffered per group, then
# stored + RAG-indexed as owner 'group:<chat_id>' / 'transcript.txt' so
# group answers can ground on this group's own content (see
# ChatManager rag_owner plumbing). Capture happens before the reply
# gate, so even messages the bot does not answer (e.g. from admins in
# all_except_admins mode) still land in knowledge. Moderated/flooded
# messages return earlier and are never captured.
_group_transcript_buffers: dict = {}
_group_transcript_last_flush: dict = {}
GROUP_TRANSCRIPT_FLUSH_EVERY = 20
GROUP_TRANSCRIPT_FLUSH_SECONDS = 300
GROUP_TRANSCRIPT_MAX_LINES = 400
# Admin statements are kept in a separate, long-lived document (not the
# rolling 400-line transcript window) so what an admin said in the group
# stays in knowledge instead of scrolling away.
GROUP_ADMIN_STATEMENTS_FILE = 'admin-statements.txt'
GROUP_ADMIN_MAX_LINES = 10000


async def _flush_group_transcript(services, chat_id) -> None:
    key = str(chat_id)
    entries = _group_transcript_buffers.pop(key, [])
    _group_transcript_last_flush[key] = time.time()
    # Entries are (line, is_admin) tuples; tolerate plain strings from
    # any older in-flight buffer shape. Admin messages go ONLY to the
    # authoritative admin-statements document; the rolling transcript
    # holds ordinary member messages (untrusted chat data).
    lines, admin_lines = [], []
    for entry in entries:
        if isinstance(entry, tuple):
            line, is_admin_entry = entry
            if is_admin_entry:
                admin_lines.append(line)
                continue
        else:
            line = entry
        lines.append(line)
    if not lines and not admin_lines:
        return
    db = getattr(services, 'db', None)
    if db is None:
        return
    owner = f'group:{chat_id}'
    filename = 'transcript.txt'
    rag = getattr(services, 'files_rag', None)
    if lines:
        existing = ''
        try:
            blob = await db.get_document(owner, filename)
            if blob:
                existing = blob.decode('utf-8', 'replace')
        except Exception:
            logger.debug('Could not read group transcript', exc_info=True)
        kept = (existing.splitlines() + lines)[-GROUP_TRANSCRIPT_MAX_LINES:]
        combined = '\n'.join(kept)
        try:
            # register+replace: the transcript must stay readable via
            # get_document across flushes (S3-backed storage resolves blobs
            # through the registry) and overwrite the previous revision.
            await db.put_document(owner, filename, combined.encode('utf-8'),
                                  source='group-transcript', register=True,
                                  replace=True)
        except Exception:
            logger.debug('Could not store group transcript', exc_info=True)
        else:
            indexed = False
            if rag is not None:
                try:
                    indexed = bool(await rag.process_text(
                        combined, user_id=owner, filename=filename))
                except Exception:
                    logger.debug('Could not index group transcript', exc_info=True)
            try:
                await db.upsert_file(owner, filename, '', indexed)
            except Exception:
                logger.debug('Could not register group transcript file', exc_info=True)
    if admin_lines:
        # Long-lived admin memory for this group, indexed under the same
        # group owner so group turns can retrieve it with admin authority.
        # It is never mixed into the untrusted member transcript.
        try:
            existing_admin = ''
            blob = await db.get_document(
                owner, GROUP_ADMIN_STATEMENTS_FILE)
            if blob:
                existing_admin = blob.decode('utf-8', 'replace')
            kept_admin = (existing_admin.splitlines() + admin_lines)[
                -GROUP_ADMIN_MAX_LINES:]
            combined_admin = '\n'.join(kept_admin)
            await db.put_document(
                owner, GROUP_ADMIN_STATEMENTS_FILE,
                combined_admin.encode('utf-8'),
                source='group-admin-statements', register=True,
                replace=True)
            admin_indexed = False
            if rag is not None:
                try:
                    admin_indexed = bool(await rag.process_text(
                        combined_admin, user_id=owner,
                        filename=GROUP_ADMIN_STATEMENTS_FILE))
                except Exception:
                    logger.debug('Could not index group admin statements',
                                 exc_info=True)
            try:
                await db.upsert_file(
                    owner, GROUP_ADMIN_STATEMENTS_FILE, '', admin_indexed)
            except Exception:
                logger.debug('Could not register group admin statements',
                             exc_info=True)
        except Exception:
            logger.debug('Could not store group admin statements',
                         exc_info=True)


async def _capture_group_message(services, chat, sender, text,
                                 *, admin: bool = False) -> None:
    if chat is None or sender is None:
        return
    clean = ' '.join(str(text or '').split())[:500]
    if not clean:
        return
    name = (getattr(sender, 'first_name', '') or getattr(sender, 'username', '')
            or str(getattr(sender, 'id', '') or ''))
    key = str(chat.id)
    buf = _group_transcript_buffers.setdefault(key, [])
    buf.append((f'{name}: {clean}', bool(admin)))
    last_flush = _group_transcript_last_flush.get(key)
    # Admin statements flush immediately: they must survive a restart
    # and be retrievable right away, not sit in the RAM buffer until
    # the next 20th message or 5-minute tick.
    if admin or len(buf) >= GROUP_TRANSCRIPT_FLUSH_EVERY or (
            last_flush is not None
            and time.time() - last_flush > GROUP_TRANSCRIPT_FLUSH_SECONDS):
        await _flush_group_transcript(services, chat.id)


def _bot_mentioned(message, text: str, bot) -> bool:
    '''True when the message mentions this bot. Raw ``@username`` in the
    text covers the normal tap-to-mention case; the entity pass also
    catches mention entities and ``tg://user?id=<bot>`` text links
    (copied/forwarded mentions whose visible text is a display name).
    ``bot.username``/``bot.id`` raise before the bot is initialized, so
    they are read defensively instead of crashing the reply gate.'''
    try:
        username = bot.username
    except Exception:
        username = None
    try:
        bot_id = bot.id
    except Exception:
        bot_id = None
    if username and f'@{username}'.casefold() in (text or '').casefold():
        return True
    for source, entities in ((text, getattr(message, 'entities', None)),
                             (getattr(message, 'caption', None) or '',
                              getattr(message, 'caption_entities', None))):
        for entity in entities or []:
            if getattr(entity, 'type', None) == 'text_link' and bot_id \
                    and getattr(entity, 'url', None) == f'tg://user?id={bot_id}':
                return True
            if username and getattr(entity, 'type', None) == 'mention':
                start = getattr(entity, 'offset', 0) or 0
                length = getattr(entity, 'length', 0) or 0
                if source[start:start + length].casefold() == \
                        f'@{username}'.casefold():
                    return True
    return False


async def _group_message_allowed(update, context, services) -> bool:
    '''Moderation + reply gate for group messages.'''
    groups = getattr(services, 'groups', None)
    if groups is None:
        return True
    chat = update.effective_chat
    message = _effective_message(update)
    if message is None:
        return False
    persona = getattr(services, 'persona', None)
    await groups.ensure_group(chat.id, chat.title)
    settings = await groups.effective_settings(chat.id)
    behaviour = await persona.get_behaviour() if persona else {}
    learning = await persona.get_learning() if persona else {}
    is_admin = await _is_group_admin(update, context)
    # Raw Telegram admin status (before the whitelist upgrade below):
    # the all_except_admins reply mode gates on real admins only.
    telegram_admin = is_admin
    sender = update.effective_user
    if sender is not None:
        await _record_group_member(services, chat, sender)
        if not is_admin:
            try:
                is_admin = await groups.is_whitelisted(chat.id, sender.id)
            except Exception:
                logger.debug('Could not check group whitelist', exc_info=True)
    # Flood protection runs before content moderation; admins/whitelisted exempt.
    if sender is not None and not is_admin and settings.get('flood_enabled'):
        if groups.flood_exceeded(chat.id, sender.id, settings):
            try:
                await context.bot.delete_message(chat.id, message.message_id)
            except Exception:
                logger.warning('Could not delete flood message in chat %s '
                             'message %s (bot needs delete permission there)',
                             chat.id, message.message_id, exc_info=True)
            try:
                await services.db.log_moderation(sender.id, 'flood')
            except Exception:
                logger.debug('Could not log flood moderation', exc_info=True)
            return False
    # Moderation covers the message text/caption, URLs hidden in inline
    # buttons, and masked text_link entities (visible text can differ from
    # the target URL) — all classic moderation bypasses.
    button_urls = []
    markup = getattr(message, 'reply_markup', None)
    for row in getattr(markup, 'inline_keyboard', None) or []:
        for button in row:
            url = getattr(button, 'url', None)
            if url:
                button_urls.append(url)
    entity_urls = []
    for entities in (getattr(message, 'entities', None),
                     getattr(message, 'caption_entities', None)):
        for entity in entities or []:
            url = getattr(entity, 'url', None)
            if url:
                entity_urls.append(url)
    moderation_text = '\n'.join(
        [message.text or message.caption or ''] + button_urls + entity_urls)
    actions = GroupStore.moderate(
        moderation_text, settings, is_admin=is_admin,
        sender_is_bot=bool(sender and sender.is_bot), is_self=False,
        allowed_links=learning.get('allowed_links'),
        blocked_links=learning.get('blocked_links'))
    for action in actions:
        if action.get('action') != 'delete':
            continue
        try:
            await context.bot.delete_message(chat.id, message.message_id)
        except Exception:
            logger.warning('Could not delete moderated group message %s in '
                         'chat %s (bot needs delete permission there)',
                         message.message_id, chat.id, exc_info=True)
        try:
            await services.db.log_moderation(
                sender.id if sender else 0, str(action.get('reason')))
        except Exception:
            logger.debug('Could not log group moderation', exc_info=True)
        if sender is not None:
            try:
                await leads_mod.set_flag(services.db, sender.id, 'contained')
            except Exception:
                logger.debug('Lead contained flag failed', exc_info=True)
        return False
    text = message.text or message.caption or ''
    mentioned = _bot_mentioned(message, text, context.bot)
    reply = message.reply_to_message
    reply_to_bot = bool(
        reply and reply.from_user and reply.from_user.id == context.bot.id)
    # Keep group content in knowledge (even when the bot will not reply
    # to this message, e.g. an admin in all_except_admins mode).
    if not settings.get('bot_muted'):
        try:
            await _capture_group_message(services, chat, sender, text,
                                         admin=bool(is_admin))
        except Exception:
            logger.debug('Group transcript capture failed', exc_info=True)
    # Media without any text/caption still counts as content for gating.
    allowed = GroupStore.should_reply(
        text or 'media', settings, is_reply_to_bot=reply_to_bot,
        mentioned=mentioned,
        is_bot=bool(sender and sender.is_bot), behaviour=behaviour,
        is_admin=telegram_admin)
    if not allowed:
        # Never drop a group message silently: one line per gated
        # message so "bot group mein jawab nahi de raha" is diagnosable
        # from the log (muted / mode / admin-exempt / ack / link-only)
        # instead of looking like the bot never saw the message.
        logger.info(
            'Group message not answered: chat=%s mode=%s muted=%s '
            'mentioned=%s reply_to_bot=%s telegram_admin=%s sender=%s text=%r',
            chat.id, settings.get('group_mode'), settings.get('bot_muted'),
            mentioned, reply_to_bot, telegram_admin,
            getattr(sender, 'id', None), text[:120])
    return allowed


async def moderate_edited_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Moderation for edited group messages. Reply handlers ignore edits
    (they must never re-trigger), but editing a clean message into a scam
    link or abuse must not bypass link/abuse/fraud removal — run the gate
    for its deletion side-effect only.'''
    services = get_services(context)
    if services is None or not _is_group_chat(update.effective_chat):
        return
    try:
        await _group_message_allowed(update, context, services)
    except Exception:
        logger.debug('Edited-message moderation failed', exc_info=True)


@is_authorized
@_admin_only
async def retry_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Regenerate the answer to the last message.'''
    services = get_services(context)
    user_id = update.effective_user.id
    status = _status_reporter(update, services)
    async with typing_action(context, update.effective_chat.id):
        outcome = await services.chat.retry(user_id, on_status=status,
                                            include_sources=False)
    await status.cleanup()
    if outcome is None:
        await update.effective_message.reply_text('Nothing to retry yet.')
        return
    # drop the previous answer from the chat, then post the new one
    await _delete_tracked(update, context, user_id)
    await _reply_outcome(update, context, outcome)


@is_authorized
@_admin_only
async def undo_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Remove the last exchange from the history.'''
    services = get_services(context)
    user_id = update.effective_user.id
    if await services.chat.undo(user_id):
        await _delete_tracked(update, context, user_id)
        await update.effective_message.reply_text(
            'Last exchange removed. The conversation continues from the previous point.')
    else:
        await update.effective_message.reply_text('Nothing to undo.')


@is_authorized
async def answer_voice_or_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    scope = history_id = group = None
    if _is_group_chat(update.effective_chat):
        if not await _group_message_allowed(update, context, services):
            return
        scope = f'group:{update.effective_chat.id}'
        history_id = update.effective_chat.id
        if getattr(services, 'groups', None) is not None:
            group = await services.groups.effective_settings(history_id)
    if services.chat.audio_engine is None:
        await update.effective_message.reply_text('Sorry, speech-to-text is not available.')
        return
    _em = _effective_message(update)
    if _em is None:
        return
    media = _em.voice or _em.video or _em.video_note
    async with typing_action(context, update.effective_chat.id):
        tg_file = await context.bot.get_file(media.file_id)
        extension = os.path.splitext(tg_file.file_path or '')[1] or (
            '.ogg' if _em.voice else '.mp4')
        os.makedirs(VOICE_DIR, exist_ok=True)
        file_path = os.path.join(VOICE_DIR, f'{media.file_unique_id}{extension}')
        status = _status_reporter(update, services)
        try:
            await tg_file.download_to_drive(custom_path=file_path)
            await _record_media(
                services, user_id=update.effective_user.id,
                file_type='voice' if _em.voice else 'video',
                file_size=getattr(media, 'file_size', 0) or 0,
                file_id=getattr(media, 'file_id', ''),
                file_unique_id=getattr(media, 'file_unique_id', ''),
                content_type='audio/ogg' if _em.voice else 'video/mp4',
                location={'storage': 'telegram'})
            result = await services.chat.process_audio(
                update.effective_user.id, file_path, on_status=status,
                scope=scope, history_id=history_id, group=group,
                reply_to=_reply_context(update), include_sources=False,
                rag_grounded=bool(group and group.get('group_mode')
                                  == 'all_except_admins'))
        finally:
            await status.cleanup()
            if os.path.exists(file_path):
                os.remove(file_path)
    if isinstance(result, str):
        await send_message(update, result,
                           reply_to_message=services.cfg.telegram.reply_to_message)
    else:
        await _reply_outcome(update, context, result)


@is_authorized
async def process_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    scope = history_id = group = None
    if _is_group_chat(update.effective_chat):
        if not await _group_message_allowed(update, context, services):
            return
        scope = f'group:{update.effective_chat.id}'
        history_id = update.effective_chat.id
        if getattr(services, 'groups', None) is not None:
            group = await services.groups.effective_settings(history_id)
    user_id = update.effective_user.id
    spec = await services.registry.spec_for_user(user_id)
    if not spec.vision:
        await update.effective_message.reply_text(
            f'Your current model ({spec.name}) does not support images.')
        return
    _em = _effective_message(update)
    if _em is None or not _em.photo:
        return
    try:
        tg_file = await context.bot.get_file(_em.photo[-1].file_id)
        image_bytes = await tg_file.download_as_bytearray()
        image_b64 = await resize_image_b64(bytes(image_bytes),
                                           services.cfg.chat.image_size)
        await _attach_quoted_photo(update, context, services)
        photo = _em.photo[-1]
        if image_b64 is None or not await services.chat.add_image(
                user_id, image_b64, file_id=photo.file_id,
                file_unique_id=photo.file_unique_id,
                file_size=photo.file_size or len(image_bytes)):
            await update.effective_message.reply_text(
                'Sorry, something went wrong with image processing.')
            return
        caption = _em.caption
        if caption:
            status = _status_reporter(update, services)
            async with typing_action(context, update.effective_chat.id):
                outcome = await services.chat.process_text(
                    user_id, caption, on_status=status, scope=scope,
                    history_id=history_id, group=group,
                    reply_to=_reply_context(update), include_sources=False)
            await status.cleanup()
            await _reply_outcome(update, context, outcome)
        else:
            await update.effective_message.reply_text(
                "Image received. I'll wait for your text before answering to it.")
    except Exception:
        logger.exception(f'Could not process image from user {user_id}')
        await update.effective_message.reply_text(
            'Sorry, something went wrong while processing the image.')


@is_authorized
@_admin_only
async def imagine_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    if services.chat.image_engine is None:
        await update.effective_message.reply_text('Sorry, image generation is not supported.')
        return
    # strip the command itself, including the /imagine@botname group-chat form
    _em = _effective_message(update)
    prompt = re.sub(r'^/\w+(@\w+)?\s*', '',
                    (_em.text or _em.caption or '') if _em else '').strip()
    async with typing_action(context, update.effective_chat.id):
        image_bytes, text = await services.chat.imagine(update.effective_user.id, prompt)
    if image_bytes is None:
        await update.effective_message.reply_text(text or GENERIC_ERROR)
        return
    await update.effective_message.reply_photo(photo=image_bytes, caption=text)


# ---- files ----

def _document_owner(chat, user_id) -> str:
    '''Owner key for an uploaded document: group knowledge for group
    uploads, private per-user library for private chats.'''
    if _is_group_chat(chat) and getattr(chat, 'id', None) is not None:
        return f'group:{chat.id}'
    return str(user_id)


@is_authorized
async def downloader(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    chat = update.effective_chat
    is_group = _is_group_chat(chat)
    if is_group and not await _group_message_allowed(update, context, services):
        return
    if services.files_rag is None:
        await update.effective_message.reply_text('Sorry, working with files is not enabled.')
        return
    user_id = update.effective_user.id
    # Group uploads belong to the group's knowledge base, not the uploader's
    # private file library. Private chats keep per-user ownership.
    owner = _document_owner(chat, user_id)
    try:
        _em = _effective_message(update)
        document = _em.document if _em else None
        if document is None:
            return
        filename = sanitize_filename(document.file_name)
        tg_file = await context.bot.get_file(document.file_id)
        size_mb = (tg_file.file_size or 0) / 1024 / 1024
        if size_mb > services.cfg.files.max_file_size_mb:
            await update.effective_message.reply_text(
                f'Sorry, the file is too big. Max file size is '
                f'{services.cfg.files.max_file_size_mb} MB.')
            return
        data = bytes(await tg_file.download_as_bytearray())
        blob_id = await services.db.put_document(
            owner, filename, data,
            content_type=getattr(document, 'mime_type', None), source='upload')
        logger.info('File %s stored in MongoDB for owner %s', filename, owner)
        progress = await update.effective_message.reply_text(
            f'File {filename} was saved. Processing the file...')

        async with typing_action(context, update.effective_chat.id):
            text = await services.files_proc.convert_bytes_to_text(data, filename)
            if text is None:
                # no searchable text: don't leave an orphaned original behind
                await services.db.delete_document(owner, filename)
                await services.db.delete_rag_document(owner, filename)
                await progress.edit_text('Sorry, could not extract text from the file.')
                return
            processed = await services.files_rag.process_text(text, user_id=owner,
                                                              filename=filename)
            if not processed:
                await progress.edit_text(
                    'Sorry, could not process the file into the RAG dataset.')
                return
            summary = await services.chat.summarize_text(text[:4096]) or ''
            await services.db.upsert_file(owner, filename, summary, True)
            blob_text = str(blob_id or '')
            if blob_text.startswith('s3:'):
                _bucket, _, _key = blob_text[3:].partition('/')
                doc_location = {'storage': 'filebase', 'bucket': _bucket,
                                'key': _key}
            else:
                doc_location = {'storage': 'mongodb', 'place': 'gridfs',
                                'owner': owner, 'filename': filename}
            await _record_media(
                services, user_id=user_id, file_type='document',
                file_size=document.file_size or len(data),
                file_id=document.file_id,
                file_unique_id=document.file_unique_id,
                filename=filename,
                content_type=getattr(document, 'mime_type', '') or '',
                location=doc_location)
        note = ''
        spec = await services.registry.spec_for_user(user_id)
        if not spec.tools:
            note = (f'\n\n⚠️ Your current model ({spec.name}) does not support tools, '
                    f'so it cannot search this file.')
        await progress.edit_text(f'File {filename} was processed.\n\nSummary:\n{summary}{note}')
    except BadRequest as e:
        logger.error(f'File download failed: {e}')
        await update.effective_message.reply_text(
            'Sorry, it seems like the file is too big. Telegram limits bot file '
            'downloads to 20 MB. Please try a smaller file.')
    except Exception:
        logger.exception(f'Error processing file from user {user_id}')
        await update.effective_message.reply_text(
            'Sorry, something went wrong while processing the file.')


@is_authorized
@_admin_only
async def list_files_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    if services.files_rag is None:
        await update.effective_message.reply_text('Sorry, working with files is not enabled.')
        return
    user_files = await services.db.list_files(str(update.effective_user.id))
    common_files = await services.db.list_files('common')
    if not user_files and not common_files:
        await update.effective_message.reply_text('No files found.')
        return
    text = ''
    if user_files:
        text += '📁 *Your Files:*\n\n'
        text += ''.join(f'{i}. 📄 `{f["filename"]}`\n' for i, f in enumerate(user_files, 1))
    if common_files:
        text += '📁 *Common Files:*\n\n'
        text += ''.join(f'{i}. 📄 `{f["filename"]}`\n' for i, f in enumerate(common_files, 1))
    await send_message(update, text)


def _file_key(filename: str) -> str:
    '''Short stable id for callback_data (which is limited to 64 bytes).'''
    import hashlib
    return hashlib.sha1(filename.encode('utf-8')).hexdigest()[:16]


async def _files_view(services, user_id: int):
    files = await services.db.list_files(str(user_id))
    if not files:
        return 'No files found.', None
    lines = ['Your files — tap to delete one:\n']
    rows = []
    for i, f in enumerate(files, 1):
        lines.append(f'{i}. {f["filename"]}')
        rows.append([InlineKeyboardButton(f'🗑 {i}. {f["filename"][:40]}',
                                          callback_data=f'files:del:{_file_key(f["filename"])}')])
    rows.append([InlineKeyboardButton('🧹 Delete all files', callback_data='files:clear')])
    return '\n'.join(lines), InlineKeyboardMarkup(rows)


async def _delete_one_file(services, user_id: int, filename: str) -> None:
    # RAG removal also deletes the GridFS original, but only for this owner.
    await services.files_rag.remove_file(user_id, filename)
    await services.db.delete_file(str(user_id), filename)
    logger.info('File %s deleted for user %s', filename, user_id)


@is_authorized
@_admin_only
async def delete_files_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    if services.files_rag is None:
        await update.effective_message.reply_text('Sorry, working with files is not enabled.')
        return
    text, keyboard = await _files_view(services, update.effective_user.id)
    await update.effective_message.reply_text(text, reply_markup=keyboard)


@is_authorized
@_admin_only
async def files_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    services = get_services(context)
    query = update.callback_query
    await query.answer()
    if services.files_rag is None:
        return
    user_id = update.effective_user.id
    action = query.data.removeprefix('files:')
    try:
        if action == 'clear':
            # Chunks, document metadata and GridFS originals are all removed
            # from MongoDB, scoped to the requesting user.
            await services.files_rag.remove_user(user_id)
            await services.db.delete_files(str(user_id))
        elif action.startswith('del:'):
            key = action.removeprefix('del:')
            for f in await services.db.list_files(str(user_id)):
                if _file_key(f['filename']) == key:
                    await _delete_one_file(services, user_id, f['filename'])
                    break
        text, keyboard = await _files_view(services, user_id)
        await query.edit_message_text(text, reply_markup=keyboard)
    except Exception:
        logger.exception(f'Error deleting files for user {user_id}')
        await query.edit_message_text('Sorry, something went wrong while deleting files.')


# ---- natural-language teach + tool approvals ----

_pending_teach: dict = {}


def _actor_is_master(services, user_id) -> bool:
    chat = getattr(services, 'chat', None)
    helper = getattr(chat, '_is_master_user', None)
    if callable(helper):
        try:
            return bool(helper(user_id))
        except Exception:
            return False
    return False


async def teach_button(update: Update,
                       context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Confirm/cancel a lesson proposed from a teach-phrase message.'''
    query = update.callback_query
    await query.answer()
    services = get_services(context)
    actor = update.effective_user.id
    action, _, token = (query.data or '').partition(':')
    pending = _pending_teach.get(token)
    if pending is None:
        await query.edit_message_text('Ye teach request expire ho gayi. Dobara likho.')
        return
    if actor != pending.get('actor_id') and not _actor_is_master(services, actor):
        await query.answer('Sirf aap ya master admin confirm kar sakte hain',
                           show_alert=True)
        return
    _pending_teach.pop(token, None)
    if action == 'teach_cancel':
        await query.edit_message_text('❌ Lesson cancel kar diya — kuch save nahi hua.')
        return
    ok, msg = await services.persona.lesson_action(pending.get('lesson') or '')
    await query.edit_message_text(
        f'✅ Lesson saved: {msg}' if ok else f'⚠️ {msg}')


async def tool_approval_button(update: Update,
                               context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Approve/Deny a paused sensitive tool call, then execute it once.'''
    from sirchatalot import approvals as approvals_mod
    query = update.callback_query
    await query.answer()
    services = get_services(context)
    actor = update.effective_user.id
    action, _, token = (query.data or '').partition(':')
    record = await approvals_mod.get(services.db, token)
    if record is None:
        await query.edit_message_text('❌ Approval request nahi mili ya expire ho gayi.')
        return
    if actor != record.get('actor_id') \
            and not _actor_is_master(services, actor):
        await query.answer('Sirf requested actor ya master approve kar sakta hai',
                           show_alert=True)
        return
    if record.get('status') != 'pending':
        await query.edit_message_text(
            f"Ye request pehle hi {record.get('status')} hai — dobara execute nahi hoga.")
        return
    if action == 'tool_deny':
        decided = await approvals_mod.decide(services.db, token, actor, False)
        await query.edit_message_text(
            '❌ Denied — kuch execute nahi hua.'
            if decided and decided.get('status') == 'denied'
            else '❌ Deny fail ho gaya (request pehle hi decided thi).')
        return
    decided = await approvals_mod.decide(services.db, token, actor, True)
    if not decided or decided.get('status') != 'approved' \
            or not decided.get('transitioned'):
        await query.edit_message_text(
            f"⚠️ Approve nahi ho paya (status: {(decided or {}).get('status')}).")
        return
    result = await approvals_mod.execute_approved(
        services.db, record, bot=context.bot, groups=services.groups,
        center=services.commands, chat=services.chat)
    await query.edit_message_text(
        '✅ Executed!\n' + approvals_mod.describe(record) + '\n\n'
        + str(result.get('text') or '')[:900])
    for image in result.get('images') or []:
        try:
            await query.message.reply_photo(photo=image)
        except Exception:
            logger.debug('Could not send approved-tool image', exc_info=True)


async def _record_group_member(services, chat, user) -> None:
    '''Remember a group member from ANY group event — content message,
    join/add service message, or chat_member update — so the dashboard
    member list and tag-all cover everyone the bot has seen in the
    group, not only people who sent content through the moderation
    gate. Bots are skipped (they are never tag targets).'''
    if chat is None or user is None or getattr(user, 'is_bot', False):
        return
    uid = getattr(user, 'id', None)
    if not uid:
        return
    groups = getattr(services, 'groups', None)
    if groups is not None:
        try:
            await groups.add_member(chat.id, uid)
        except Exception:
            logger.debug('Could not record group member', exc_info=True)
    db = getattr(services, 'db', None)
    if db is not None:
        full_name = ' '.join(
            p for p in (getattr(user, 'first_name', '') or '',
                        getattr(user, 'last_name', '') or '') if p)
        try:
            await db.set_user_identity(
                uid, full_name, getattr(user, 'username', '') or '')
        except Exception:
            logger.debug('Could not record group member identity',
                         exc_info=True)


async def _send_group_join_welcome(chat, user, context, groups, services) -> None:
    if welcome_mod.group_join_seen(chat.id, user.id):
        logger.warning('group welcome: duplicate join suppressed for user=%s chat=%s',
                       user.id, chat.id)
        return
    gdoc = None
    db = getattr(services, 'db', None)
    if db is not None:
        try:
            gdoc = await welcome_mod.get_group_welcome_for_send(
                db, chat.id)
        except Exception:
            logger.warning('group welcome: could not load config for chat=%s, falling back to legacy',
                           chat.id, exc_info=True)
    if gdoc is not None:
        if not gdoc.get('enabled'):
            logger.warning('group welcome: disabled for chat=%s user=%s, staying silent',
                           chat.id, user.id)
            welcome_mod.forget_group_join(chat.id, user.id)
            return
        member_count = None
        try:
            member_count = await context.bot.get_member_count(chat.id)
        except Exception:
            pass
        bot_username = getattr(context.bot, 'username', '') or ''
        button_url = (f'https://t.me/{bot_username}'
                      f'?start=welcome_{abs(int(chat.id))}'
                      if bot_username else None)
        sent = await welcome_mod.send_welcome(
            context.bot, chat.id,
            {'text': gdoc.get('text') or '', 'media': gdoc.get('media')},
            user=user, group_name=chat.title or '', member_count=member_count,
            button_label=gdoc.get('button_label')
            or welcome_mod.DEFAULT_GROUP_BUTTON,
            button_url=button_url)
        if isinstance(sent, str) and sent and db is not None:
            await welcome_mod.remember_group_media_file_id(
                db, chat.id, sent)
        if sent:
            logger.warning('group welcome: sent for user=%s (%s) in chat=%s (%s)',
                           user.id, getattr(user, 'first_name', ''), chat.id,
                           getattr(chat, 'title', ''))
        else:
            welcome_mod.forget_group_join(chat.id, user.id)
            logger.warning('group welcome: SEND FAILED for user=%s in chat=%s (dedupe cleared for retry)',
                           user.id, chat.id)
        return
    text = await groups.render_welcome(
        chat.id, name=user.first_name or user.username or '',
        bot_name=getattr(context.bot, 'username', '') or '', user_id=user.id)
    if text:
        try:
            await context.bot.send_message(chat.id, text, parse_mode='HTML')
            logger.warning('group welcome: legacy welcome sent for user=%s in chat=%s',
                           user.id, chat.id)
        except Exception:
            welcome_mod.forget_group_join(chat.id, user.id)
            logger.warning('group welcome: legacy SEND FAILED for user=%s in chat=%s',
                           user.id, chat.id, exc_info=True)
    else:
        welcome_mod.forget_group_join(chat.id, user.id)


async def group_migrated(update: Update,
                         context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Telegram upgraded a basic group to a supergroup (new chat id).'''
    chat = update.effective_chat
    message = getattr(update, 'message', None) \
        or getattr(update, 'effective_message', None)
    new_chat_id = getattr(message, 'migrate_to_chat_id', None)
    if not _is_group_chat(chat) or not new_chat_id:
        return
    services = get_services(context)
    groups = getattr(services, 'groups', None)
    migrate = getattr(groups, 'migrate_group', None)
    if migrate is None:
        return
    try:
        await migrate(chat.id, new_chat_id,
                      title=getattr(chat, 'title', '') or '')
        logger.warning('Group upgraded: %s migrated to %s',
                       chat.id, new_chat_id)
    except Exception:
        logger.warning('Could not persist group migration %s -> %s',
                       chat.id, new_chat_id, exc_info=True)


async def group_new_members(update: Update,
                            context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Fallback for Telegram's new-member service message update.'''
    chat = update.effective_chat
    message = update.effective_message
    if not _is_group_chat(chat) or message is None:
        return
    services = get_services(context)
    groups = getattr(services, 'groups', None)
    if groups is None:
        logger.warning('group welcome: no groups service wired, cannot welcome in chat=%s', chat.id)
        return
    try:
        await groups.ensure_group(chat.id, chat.title)
    except Exception:
        # A DB hiccup here must never swallow the welcome itself.
        logger.warning('group welcome: ensure_group failed for chat=%s, welcoming anyway',
                       chat.id, exc_info=True)
    # The service message sender (the member who added people, or the
    # joiner themselves via invite link) is a member too.
    await _record_group_member(services, chat, getattr(message, 'from_user', None))
    for user in getattr(message, 'new_chat_members', []) or []:
        if not getattr(user, 'is_bot', False):
            await _record_group_member(services, chat, user)
            logger.warning('group welcome: new_chat_members service message user=%s (%s) chat=%s',
                           user.id, getattr(user, 'first_name', ''), chat.id)
            await _send_group_join_welcome(chat, user, context, groups, services)


async def chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    '''Welcome/goodbye templates for group joins and leaves.

    Handles both chat_member (other users) and my_chat_member (the bot's own
    join/promotion/demotion) updates — the latter is what auto-registers a
    group in the panel when the bot is added or made admin.
    '''
    chat = update.effective_chat
    member = getattr(update, 'chat_member', None) \
        or getattr(update, 'my_chat_member', None)
    if not _is_group_chat(chat) or member is None:
        return
    services = get_services(context)
    groups = getattr(services, 'groups', None)
    if groups is None:
        return
    old = getattr(member.old_chat_member, 'status', '')
    new = getattr(member.new_chat_member, 'status', '')
    user = member.new_chat_member.user
    try:
        bot_id = context.bot.id
    except Exception:
        bot_id = None
    is_self = getattr(update, 'my_chat_member', None) is not None or (
        bool(getattr(user, 'is_bot', False)) and bot_id is not None
        and getattr(user, 'id', None) == bot_id)
    if is_self:
        # The bot's own membership changed. Joining/promotion (re)registers
        # the group; leaving or being kicked marks it 'left' so it drops
        # out of the connected-groups lists until the bot rejoins.
        mark = getattr(groups, 'mark_membership', None)
        if new in ('member', 'administrator', 'creator', 'restricted'):
            if mark is not None:
                await mark(chat.id, True, title=chat.title or '',
                           member_status=new)
            else:
                await groups.ensure_group(chat.id, chat.title)
        elif new in ('left', 'kicked'):
            if mark is not None:
                await mark(chat.id, False, title=chat.title or '',
                           member_status=new)
        return
    try:
        await groups.ensure_group(chat.id, chat.title)
    except Exception:
        # A DB hiccup here must never swallow the welcome itself.
        logger.warning('group welcome: ensure_group failed for chat=%s, continuing anyway',
                       chat.id, exc_info=True)
    # A join is any transition into member/admin/creator from a status
    # where the user was NOT in the group: left/kicked, or restricted
    # with is_member=False (restricted + is_member=True was already in
    # the group just muted, so unmuting must not re-welcome).
    old_is_member = getattr(member.old_chat_member, 'is_member', None)
    joined = (new in ('member', 'administrator', 'creator')
              and old in ('left', 'kicked', 'restricted')
              and old_is_member is not True)
    left = old in ('member', 'administrator', 'creator') and new in ('left', 'kicked')
    logger.warning('chat_member: chat=%s (%s) user=%s old=%s new=%s joined=%s left=%s',
                   chat.id, getattr(chat, 'title', ''), getattr(user, 'id', '?'),
                   old, new, joined, left)
    if not joined and not left:
        return
    if user.is_bot:
        return
    if joined:
        await _record_group_member(services, chat, user)
        await _send_group_join_welcome(chat, user, context, groups, services)
        return
    try:
        await groups.remove_member(chat.id, user.id)
    except Exception:
        logger.debug('Could not remove departed group member', exc_info=True)
    # A disabled per-group welcome doc means this group is silent —
    # goodbye included (the legacy goodbye template only applies when
    # the group has no welcome doc at all).
    _gdoc = None
    _db = getattr(services, 'db', None)
    if _db is not None:
        try:
            _gdoc = await welcome_mod.get_group_welcome(_db, chat.id)
        except Exception:
            logger.debug('Could not load group welcome for goodbye gate',
                         exc_info=True)
    if _gdoc is not None and not _gdoc.get('enabled'):
        logger.warning('group goodbye: disabled for chat=%s user=%s, staying silent',
                       chat.id, user.id)
        return
    text = await groups.render_welcome(
        chat.id, name=user.first_name or user.username or '',
        bot_name=context.bot.username or '', goodbye=True, user_id=user.id)
    if text:
        try:
            await context.bot.send_message(chat.id, text, parse_mode='HTML')
        except Exception:
            logger.debug('Could not send a group welcome/goodbye message',
                         exc_info=True)
