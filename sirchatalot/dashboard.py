'''
Lightweight same-port HTTP control center for SirChatalot.

Serves the single-file dashboard and a small JSON API from the same aiohttp
application as /health, on the same port as the Telegram process. Every endpoint
reuses the existing ChatManager / Database / FilesRAG / MemoryStore / registries;
no second AI engine or duplicated storage is created.

Access: the UI and API are intentionally open (no login token). Bind the port
to a trusted network / private service; `/health` stays public by design.
'''

import base64
import binascii
import asyncio
import json
from io import BytesIO
import mimetypes
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from aiohttp import web

from sirchatalot.broadcasts import (MEDIA_METHODS, BroadcastService,
                                    ScheduleService, new_schedule_id)
from sirchatalot.commands import (COMMAND_SPECS, CommandCenter,
                                  CommandContext)
from sirchatalot.db import COMMON_USER, Database
from sirchatalot.groups import DEFAULT_GROUP_SETTINGS, GroupStore
from sirchatalot.logging_setup import get_logger
from sirchatalot.persona import (DEFAULT_BEHAVIOUR, DEFAULT_LEARNING,
                                 DEFAULT_PERSONA, DEFAULT_PERSONAL,
                                 PersonaStore)

logger = get_logger('dashboard')

ADMIN_CHAT_USER_ID = -999        # reserved: never a real Telegram user id (negative = test/dashboard)
OVERRIDES_KEY = 'dashboard_overrides'
DEFAULT_DASHBOARD_PATH = Path(__file__).resolve().parent.parent / 'dashboard.html'
LOG_PATH = './logs/sirchatalot.log'


def _redact_url(url: str | None) -> str | None:
    if not url:
        return url
    parts = urlsplit(url)
    if parts.username:
        netloc = f'<redacted>@{parts.hostname or ""}'
        if parts.port:
            netloc += f':{parts.port}'
        return urlunsplit((parts.scheme, netloc, parts.path, '', ''))
    return url


def _message_text(message: dict) -> str:
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get('type') == 'text':
                parts.append(item.get('text', ''))
            elif item.get('type') == 'image_url':
                parts.append('[image]')
        return ' '.join(p for p in parts if p)
    return ''


def _json_safe(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (set, tuple)):
        return list(value)
    if hasattr(value, '__str__') and type(value).__name__ == 'ObjectId':
        return str(value)
    raise TypeError(f'cannot serialize {type(value).__name__}')


async def load_overrides(db: Database) -> dict:
    try:
        raw = await db.get_meta(OVERRIDES_KEY)
        data = json.loads(raw) if raw else {}
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


async def save_overrides(db: Database, data: dict) -> None:
    await db.set_meta(OVERRIDES_KEY, json.dumps(data, default=_json_safe))


async def apply_overrides(cfg, db: Database) -> None:
    '''Apply persisted dashboard settings before services are built at startup.'''
    overrides = await load_overrides(db)
    chat = overrides.get('chat') or {}
    for key in ('summarize_too_long', 'compact_threshold', 'keep_recent_messages',
                'moderation', 'image_size', 'end_user_id', 'max_session_length'):
        if key in chat:
            setattr(cfg.chat, key, chat[key])
    files = overrides.get('files') or {}
    if cfg.files is not None:
        for key in ('chunk_size', 'overlap_percent', 'max_distance', 'search_results'):
            if key in files:
                setattr(cfg.files, key, files[key])
    rate = overrides.get('rate_limit') or {}
    if cfg.rate_limit is not None:
        for key in ('window_seconds', 'general_limit'):
            if key in rate:
                setattr(cfg.rate_limit, key, rate[key])
        if 'user_overrides' in rate:
            cfg.rate_limit.user_overrides = {
                int(k): v for k, v in rate['user_overrides'].items()}
    # Dashboard-connected OpenAI-compatible models (local llama.cpp, LM Studio,
    # vLLM, Ollama...). Kept in MongoDB so they survive restarts.
    for data in overrides.get('models') or []:
        try:
            from sirchatalot.config import ModelSpec
            spec_data = {k: v for k, v in data.items() if k != 'default'}
            spec = ModelSpec.model_validate(spec_data)
        except Exception:
            logger.warning('Could not restore a dashboard-connected model')
            continue
        cfg.models = [m for m in cfg.models if m.name != spec.name] + [spec]
        if data.get('default'):
            cfg.default_model = spec.name
    if overrides.get('default_model') in {m.name for m in cfg.models}:
        cfg.default_model = overrides['default_model']
    telegram = overrides.get('telegram') or {}
    if isinstance(telegram.get('token'), str) and telegram['token'].strip():
        cfg.telegram.token = telegram['token'].strip()
    for key in ('reply_to_message', 'banlist_enabled', 'access_codes', 'admin_id'):
        if key in telegram:
            setattr(cfg.telegram, key, telegram[key])
    if 'admin_ids' in telegram and isinstance(telegram['admin_ids'], list):
        cfg.telegram.admin_ids = [int(item) for item in telegram['admin_ids']]
        if cfg.telegram.admin_ids:
            cfg.telegram.admin_id = cfg.telegram.admin_ids[0]
    elif cfg.telegram.admin_id is not None and not cfg.telegram.admin_ids:
        cfg.telegram.admin_ids = [cfg.telegram.admin_id]
    if 'network' in telegram and isinstance(telegram['network'], dict):
        try:
            from sirchatalot.config import TelegramNetworkConfig
            cfg.telegram.network = TelegramNetworkConfig.model_validate(
                {**cfg.telegram.network.model_dump(), **telegram['network']})
        except Exception:
            logger.warning('Could not restore telegram network settings')
    # Feature toggles are applied to the config object, so build_services()
    # naturally creates only the enabled services.
    features = overrides.get('features') or {}
    for name in ('files', 'memory', 'web', 'image_generation', 'audio'):
        if features.get(name) is False and getattr(cfg, name) is not None:
            setattr(cfg, name, None)


class DashboardServer:
    def __init__(self, db: Database, cfg, application, *,
                 path: str | None = None, setup_event=None):
        self.db = db
        self.cfg = cfg
        self.application = application
        self.setup_event = setup_event
        self.path = path or os.environ.get(
            'SIRCHATALOT_DASHBOARD_PATH', str(DEFAULT_DASHBOARD_PATH))
        self.started_at = time.time()
        self._runner = None
        self._site = None
        self._fallback_center = None
        # pristine sections, used to re-enable features toggled off at runtime
        self._base_cfg = cfg.model_copy(deep=True)

    # ---- helpers ----

    def _services(self):
        return self.application.bot_data.get('services')

    def _command_center(self):
        '''Reuse the application's CommandCenter; build one for isolated tests.'''
        services = self._services()
        center = getattr(services, 'commands', None) if services else None
        if center is not None:
            center.services = services
            return center
        if self._fallback_center is None:
            self._fallback_center = CommandCenter(
                self.cfg, self.db, PersonaStore(self.db), GroupStore(self.db),
                services=services)
        return self._fallback_center

    def _persona_store(self):
        services = self._services()
        store = getattr(services, 'persona', None) if services else None
        return store or self._command_center().persona

    def _group_store(self):
        services = self._services()
        store = getattr(services, 'groups', None) if services else None
        return store or self._command_center().groups

    def _broadcast_service(self):
        return BroadcastService(
            self.db, self._group_store(), self._command_center(),
            getattr(self.application, 'bot', None))

    def _schedule_service(self):
        return ScheduleService(
            self.db, self._group_store(),
            getattr(self.application, 'bot', None),
            admin_id=self.cfg.telegram.admin_id)

    async def _refresh_menu(self):
        '''Keep Telegram's command menu in sync with enable/disable changes.'''
        try:
            from sirchatalot.app import telegram_menu
            bot = getattr(self.application, 'bot', None)
            if bot is not None:
                await bot.set_my_commands(await telegram_menu(self.cfg, self.db))
        except Exception:
            logger.debug('Could not refresh the Telegram command menu',
                         exc_info=True)

    @staticmethod
    def _ok(**payload):
        payload.setdefault('ok', True)
        return web.json_response(payload, dumps=lambda o: json.dumps(
            o, default=_json_safe))

    @staticmethod
    def _fail(message: str, status: int = 400):
        # messages are generated by us; never echo driver errors to the browser
        return web.json_response({'ok': False, 'error': message}, status=status)

    async def _json(self, request) -> dict:
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    async def _ids_from(self, collection: str, field: str | None = None) -> set[str]:
        cursor = self.db.collection(collection).find(
            {}, {field: 1} if field else {'_id': 1})
        return {str(doc.get(field or '_id')) async for doc in cursor}

    async def _user_ids(self) -> set[str]:
        ids = await self._ids_from('users')
        ids |= await self._ids_from('chat_history')
        ids |= await self._ids_from('stats')
        ids |= await self._ids_from('memories', 'user_id')
        # Filter to positive numeric IDs only (real Telegram users)
        return {i for i in ids if i.isdigit() and int(i) > 0}

    async def _overrides_update(self, **changes):
        data = await load_overrides(self.db)
        data.update(changes)
        await save_overrides(self.db, data)

    async def _rebuild_services(self):
        from sirchatalot.app import (build_services, telegram_menu,
                                     ingest_common_files,
                                     reindex_if_embeddings_changed)
        services = build_services(self.cfg, self.db)
        self.application.bot_data['services'] = services
        try:
            await self.application.bot.set_my_commands(
                await telegram_menu(self.cfg, self.db))
        except Exception:
            logger.warning('Could not refresh the Telegram command menu')
        await reindex_if_embeddings_changed(services)
        await ingest_common_files(services)
        return services

    async def _ingest(self, owner, filename: str, data: bytes,
                      content_type: str | None = None) -> dict:
        from sirchatalot.tg.handlers import sanitize_filename
        services = self._services()
        if services is None or services.files_rag is None:
            raise RuntimeError('RAG is not enabled')
        filename = sanitize_filename(filename)
        await self.db.put_document(str(owner), filename, data,
                                   content_type=content_type, source='dashboard')
        text = await services.files_proc.convert_bytes_to_text(data, filename)
        if not text:
            await self.db.delete_document(str(owner), filename)
            await self.db.delete_rag_document(str(owner), filename)
            raise RuntimeError('Could not extract text from that document')
        if not await services.files_rag.process_text(
                text, user_id=owner, filename=filename):
            raise RuntimeError('Could not index that document')
        summary = ''
        if services.chat is not None:
            summary = await services.chat.summarize_text(text[:4096]) or ''
        await self.db.upsert_file(str(owner), filename, summary, True)
        return {'filename': filename, 'owner': str(owner), 'summary': summary}

    @staticmethod
    def _decode_data(value: str) -> bytes:
        try:
            return base64.b64decode(value.split(',', 1)[-1], validate=True)
        except (binascii.Error, ValueError):
            raise RuntimeError('Invalid file data')

    # ---- status / config ----

    async def status(self, request):
        from sirchatalot.app import bot_commands
        ids = await self._user_ids()
        model = (await self._services().registry.spec_for_user(ADMIN_CHAT_USER_ID)).name \
            if self._services() else self.cfg.default_model
        return self._ok(
            bot_online=True,
            users=len(ids),
            documents=await self.db.collection('files').count_documents({}),
            chunks=await self.db.count_chunks(),
            memories=await self.db.collection('memories').count_documents({}),
            conversations=await self.db.collection('chat_history').count_documents({}),
            model=model,
            default_model=self.cfg.default_model,
            storage='MongoDB Atlas (GridFS for originals)',
            health='ok' if await self.db.ping() else 'degraded',
            uptime_seconds=int(time.time() - self.started_at),
            authenticated=True,
            commands=[c[0] for c in bot_commands(self.cfg)],
            features={
                'rag': self.cfg.files is not None,
                'memory': self.cfg.memory is not None,
                'web': self.cfg.web is not None,
                'image': self.cfg.image_generation is not None,
                'audio': self.cfg.audio is not None,
                'mcp': len(self.cfg.mcp_servers) > 0,
            },
        )

    async def config(self, request):
        from sirchatalot.app import bot_commands
        from sirchatalot.config import WebSearchConfig
        from sirchatalot.tools.web import search_engine_settings, tavily_api_key
        persona = await self._persona_store().get_persona()
        search_cfg = (self.cfg.web.search if self.cfg.web and self.cfg.web.search
                      else WebSearchConfig(provider='duckduckgo'))
        saved_search_engines = await self.db.get_setting('web_search_engines')
        tavily_configured = bool(tavily_api_key(search_cfg) or
                                 (saved_search_engines or {}).get('tavily_api_key'))
        web_config = self.cfg.web.model_dump() if self.cfg.web else {}
        web_config['search'] = search_cfg.model_dump()
        web_config.setdefault('url_open', None)
        return self._ok(
            default_model=self.cfg.default_model,
            fallback_chain=self.cfg.fallback_chain,
            chat={
                'master_prompt': persona.get('master_prompt') or '',
                'summarize_too_long': self.cfg.chat.summarize_too_long,
                'compact_threshold': self.cfg.chat.compact_threshold,
                'keep_recent_messages': self.cfg.chat.keep_recent_messages,
                'moderation': self.cfg.chat.moderation,
                'image_size': self.cfg.chat.image_size,
                'end_user_id': self.cfg.chat.end_user_id,
                'max_session_length': self.cfg.chat.max_session_length,
            },
            styles=persona.get('styles') or {},
            files=(self.cfg.files.model_dump() if self.cfg.files else None),
            memory=(self.cfg.memory.model_dump() if self.cfg.memory else None),
            rate_limit=(self.cfg.rate_limit.model_dump() if self.cfg.rate_limit
                        else None),
            web=web_config,
            search_engines=search_engine_settings(
                saved_search_engines, tavily_available=tavily_configured),
            tavily_configured=tavily_configured,
            telegram={
                'token_tail': self.cfg.telegram.token[-4:] if self.cfg.telegram.token else '',
                'access_codes': len(self.cfg.telegram.access_codes),
                'admin_id': self.cfg.telegram.admin_id,
                'reply_to_message': self.cfg.telegram.reply_to_message,
                'banlist_enabled': self.cfg.telegram.banlist_enabled,
                'network': self.cfg.telegram.network.model_dump(),
            },
            commands=[{'name': name, 'description': desc}
                      for name, desc in bot_commands(self.cfg)],
        )

    # ---- users ----

    async def users(self, request):
        search = request.query.get('search', '').strip().lower()
        result = []
        for uid in sorted(await self._user_ids(), key=lambda x: int(x)):
            profile = await self.db.collection('users').find_one({'_id': int(uid)})
            history = await self.db.collection('chat_history').find_one({'_id': int(uid)})
            stats = await self.db.get_stats(int(uid))
            name = (profile or {}).get('full_name') or f'User {uid}'
            if search and search not in name.lower() and search not in uid:
                continue
            updated = (history or {}).get('updated_at')
            result.append({
                'id': uid, 'name': name,
                'username': (profile or {}).get('username'),
                'model': (profile or {}).get('selected_model'),
                'messages': (stats or {}).get('messages_sent', 0),
                'last_activity': _json_safe(updated) if updated else None,
                'files': len(await self.db.list_files(uid)),
            })
        return self._ok(users=result)

    async def user_detail(self, request):
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        profile = await self.db.collection('users').find_one({'_id': int(uid)})
        history = await self.db.get_history(int(uid)) or []
        return self._ok(
            user={
                'id': uid,
                'name': (profile or {}).get('full_name') or f'User {uid}',
                'username': (profile or {}).get('username'),
                'model': (profile or {}).get('selected_model'),
                'style': (profile or {}).get('style_name'),
                'stats': await self.db.get_stats(int(uid)),
                'memories': await self.db.list_memories(int(uid)),
                'files': await self.db.list_files(uid),
            },
            messages=[{'role': m.get('role'), 'text': _message_text(m),
                       'tool_calls': bool(m.get('tool_calls'))} for m in history],
        )

    async def user_file(self, request):
        uid = request.match_info['uid']
        filename = request.match_info['filename']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        files = await self.db.list_files(uid)
        if not any(item.get('filename') == filename for item in files):
            return self._fail('File not found', 404)
        data = await self.db.get_document(uid, filename)
        if data is None:
            return self._fail('File content not found', 404)
        return web.Response(
            body=data,
            content_type=mimetypes.guess_type(filename)[0] or 'application/octet-stream',
            headers={
                'Content-Disposition': f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
                'X-Content-Type-Options': 'nosniff',
            },
        )

    async def user_message(self, request):
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        body = await self._json(request)
        message = str(body.get('message', '')).strip()
        attachment = body.get('file')
        if not message and not isinstance(attachment, dict):
            return self._fail('Message or file is required')
        if len(message) > 4096:
            return self._fail('Message exceeds Telegram’s 4096 character limit')
        history = await self.db.get_history(int(uid)) or []
        if isinstance(attachment, dict):
            filename = str(attachment.get('filename') or 'attachment')[:255]
            try:
                data = self._decode_data(str(attachment.get('data') or ''))
            except RuntimeError as exc:
                return self._fail(str(exc))
            if not data:
                return self._fail('The selected file is empty')
            stream = BytesIO(data)
            stream.name = filename
            mime = str(attachment.get('content_type') or
                       mimetypes.guess_type(filename)[0] or '')
            bot = self.application.bot
            if mime.startswith('image/'):
                await bot.send_photo(chat_id=int(uid), photo=stream, caption=message or None)
            elif mime.startswith('video/'):
                await bot.send_video(chat_id=int(uid), video=stream, caption=message or None)
            elif mime.startswith('audio/'):
                await bot.send_audio(chat_id=int(uid), audio=stream, caption=message or None)
            else:
                await bot.send_document(chat_id=int(uid), document=stream, caption=message or None)
            record = message or f'Sent {filename}'
        else:
            await self.application.bot.send_message(chat_id=int(uid), text=message)
            record = message
        history.append({'role': 'assistant', 'content': record})
        await self.db.save_history(int(uid), history)
        await self.db.add_stats(int(uid), messages_sent=1)
        return self._ok(sent=True, filename=filename if isinstance(attachment, dict) else None)

    async def user_delete_history(self, request):
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        deleted = await self.db.delete_history(int(uid))
        return self._ok(deleted=deleted)

    async def user_memories(self, request):
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        user_id = int(uid)
        mid = request.match_info.get('mid')
        memory_id = None
        if mid is not None:
            try:
                memory_id = int(mid)
            except ValueError:
                return self._fail('Invalid memory id')
        if request.method == 'GET':
            return self._ok(memories=await self.db.list_memories(user_id))
        if request.method == 'DELETE':
            deleted = (await self.db.delete_memory(user_id, memory_id)
                       if memory_id is not None
                       else await self.db.clear_memories(user_id))
            return self._ok(deleted=deleted)
        body = await self._json(request)
        content = str(body.get('content') or '').strip()[:1000]
        if not content:
            return self._fail('Memory content is required')
        if memory_id is not None:
            updated = await self.db.update_memory(user_id, memory_id, content)
            return self._ok(updated=updated)
        max_items = self.cfg.memory.max_items if self.cfg.memory else 30
        await self.db.add_memory(user_id, content, max_items)
        return self._ok(memories=await self.db.list_memories(user_id))

    # ---- admin chat ----

    async def chat(self, request):
        uid = ADMIN_CHAT_USER_ID
        if request.method == 'GET':
            uid_raw = request.query.get('user_id')
            if uid_raw and uid_raw.isdigit():
                uid = int(uid_raw)
            history = await self.db.get_history(uid) or []
            return self._ok(
                user_id=uid,
                messages=[{'role': m.get('role'), 'text': _message_text(m),
                           'tool_calls': bool(m.get('tool_calls'))}
                          for m in history],
            )
        services = self._services()
        if services is None:
            return self._fail('Services are not ready', 503)
        body = await self._json(request)
        message = str(body.get('message', '')).strip()
        if not message:
            return self._fail('Message is required')
        try:
            outcome = await services.chat.process_text(uid, message)
        except Exception:
            logger.exception('Dashboard chat failed')
            return self._fail('Chat request failed', 500)
        if outcome is None:
            return self._fail('The assistant could not answer', 502)
        return self._ok(text=outcome.text, media=len(outcome.media or []))

    async def chat_action(self, request):
        services = self._services()
        action = request.match_info.get('action')
        if services is None:
            return self._fail('Services are not ready', 503)
        if action == 'retry':
            outcome = await services.chat.retry(ADMIN_CHAT_USER_ID)
            return self._ok(text=outcome.text if outcome else '',
                            found=outcome is not None)
        if action == 'undo':
            return self._ok(undone=await services.chat.undo(ADMIN_CHAT_USER_ID))
        return self._fail('Unknown action')

    async def chat_clear(self, request):
        services = self._services()
        if services is None:
            return self._fail('Services are not ready', 503)
        return self._ok(deleted=await services.chat.delete_chat(ADMIN_CHAT_USER_ID))

    async def chat_upload(self, request):
        body = await self._json(request)
        filename = str(body.get('filename', ''))
        if not filename or 'data' not in body:
            return self._fail('filename and data are required')
        services = self._services()
        if services is None or services.chat is None:
            return self._fail('Chat services are not ready', 503)
        try:
            raw = self._decode_data(str(body['data']))
            content_type = str(body.get('content_type') or
                               mimetypes.guess_type(filename)[0] or '')
            if content_type.startswith('image/'):
                spec = await services.registry.spec_for_user(ADMIN_CHAT_USER_ID)
                if not spec.vision:
                    return self._fail(f'Current model ({spec.name}) does not support images')
                from sirchatalot.tg.utils import resize_image_b64
                image = await resize_image_b64(raw, self.cfg.chat.image_size)
                if not image or not await services.chat.add_image(ADMIN_CHAT_USER_ID, image):
                    return self._fail('Could not attach this image to chat')
                return self._ok(filename=filename, attached=True, kind='image')
            text = await services.files_proc.convert_bytes_to_text(raw, filename)
            if not text:
                return self._fail('Unsupported or unreadable document. Try PDF, DOCX, PPTX, TXT, MD, or CSV.')
            outcome = await services.chat.process_text(
                ADMIN_CHAT_USER_ID,
                f'Please review the attached document “{filename}” and help me with it.\n\n{text[:100000]}')
            if outcome is None:
                return self._fail('The model could not process this document', 502)
            return self._ok(filename=filename, attached=True, kind='document',
                            text=outcome.text)
        except RuntimeError as exc:
            return self._fail(str(exc))
        return self._ok(**info)

    # ---- models ----

    async def models(self, request):
        services = self._services()
        current = ''
        if services is not None:
            spec = await services.registry.spec_for_user(ADMIN_CHAT_USER_ID)
            current = spec.name
        return self._ok(
            current=current,
            default=self.cfg.default_model,
            models=[{
                'name': m.name, 'model': m.model,
                'base_url': _redact_url(m.base_url),
                'vision': m.vision, 'tools': m.tools,
                'prompt_price': m.prompt_price,
                'completion_price': m.completion_price,
                'timeout_seconds': m.timeout_seconds,
            } for m in self.cfg.models],
            fallback_chain=self.cfg.fallback_chain,
        )

    async def model_select(self, request):
        body = await self._json(request)
        name = str(body.get('model', ''))
        uid = int(body.get('user_id') or ADMIN_CHAT_USER_ID)
        services = self._services()
        if services is None or not await services.registry.select(uid, name):
            return self._fail('Unknown model')
        if body.get('set_default'):
            self.cfg.default_model = name
            services.registry.default = name
            await self._overrides_update(default_model=name)
        return self._ok(model=name, user_id=uid)

    async def model_credentials(self, request):
        '''Set the model/embeddings API key from the control center. The value is
        stored only in the local, gitignored .env and applied immediately.'''
        body = await self._json(request)
        key = str(body.get('api_key', '')).strip()
        name = str(body.get('name') or self.cfg.default_model)
        spec = self.cfg.model_spec(name)
        if spec is None:
            return self._fail('Unknown model')
        if not key:
            return self._ok(model=name, configured=bool(spec.api_key))
        spec.api_key = key
        if self.cfg.files is not None:
            self.cfg.files.embeddings.api_key = key
        os.environ['MODEL_API_KEY'] = key
        env_path = Path('.env')
        try:
            lines = env_path.read_text(encoding='utf-8').splitlines() \
                if env_path.exists() else []
            out = []
            written = False
            for line in lines:
                if line.startswith('MODEL_API_KEY='):
                    out.append(f'MODEL_API_KEY={key}')
                    written = True
                else:
                    out.append(line)
            if not written:
                out.append(f'MODEL_API_KEY={key}')
            env_path.write_text('\n'.join(out) + '\n', encoding='utf-8')
        except OSError:
            return self._fail('Could not write the local .env file', 500)
        await self._rebuild_services()
        return self._ok(model=name, configured=bool(key))

    async def model_connect(self, request):
        '''Add/update an OpenAI-compatible model purely from the dashboard.'''
        from sirchatalot.config import ModelSpec
        body = await self._json(request)
        model_id = str(body.get('model', '')).strip()
        base_url = str(body.get('base_url', '')).strip()
        name = str(body.get('name') or 'local').strip()
        key = str(body.get('api_key') or 'not-needed').strip() or 'not-needed'
        parsed = urlsplit(base_url)
        if not model_id or parsed.scheme not in ('http', 'https') or not parsed.netloc:
            return self._fail('A valid endpoint URL and model name are required')
        try:
            spec = ModelSpec.model_validate({
                'name': name, 'model': model_id, 'base_url': base_url,
                'api_key': key,
                'vision': bool(body.get('vision', False)),
                'tools': bool(body.get('tools', True)),
                'prompt_price': float(body.get('prompt_price', 0) or 0),
                'completion_price': float(body.get('completion_price', 0) or 0),
            })
        except Exception:
            return self._fail('Invalid model settings')
        use_default = body.get('set_default', True) is not False
        self.cfg.models = [m for m in self.cfg.models if m.name != name] + [spec]
        if use_default:
            self.cfg.default_model = name
            services = self._services()
            if services is not None:
                services.registry.default = name
        overrides = await load_overrides(self.db)
        custom = [m for m in overrides.get('models', []) if m.get('name') != name]
        data = spec.model_dump()
        data['default'] = use_default
        custom.append(data)
        overrides['models'] = custom
        if use_default:
            overrides['default_model'] = name
        await save_overrides(self.db, overrides)
        await self._rebuild_services()
        return self._ok(model=name, endpoint=base_url, default=self.cfg.default_model)

    async def model_test(self, request):
        '''Verify an OpenAI-compatible endpoint/model without saving it.'''
        import aiohttp
        body = await self._json(request)
        base_url = str(body.get('base_url', '')).strip().rstrip('/')
        model_id = str(body.get('model', '')).strip()
        key = str(body.get('api_key', '')).strip()
        parsed = urlsplit(base_url)
        if not model_id or parsed.scheme not in ('http', 'https') or not parsed.netloc:
            return self._fail('A valid endpoint URL and model name are required')
        headers = {}
        if key and key != 'not-needed':
            headers['Authorization'] = f'Bearer {key}'
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(f'{base_url}/models',
                                       headers=headers) as response:
                    data = await response.json()
                    status = response.status
        except Exception:
            return self._ok(ok=False, error='Could not reach the endpoint')
        ids = [m.get('id') for m in (data.get('data') or [])
               if isinstance(m, dict)]
        return self._ok(ok=True, http_status=status, models=ids,
                        found=model_id in ids)

    # ---- behaviour / features / tools ----

    async def behaviour(self, request):
        profile = await self.db.collection('users').find_one(
            {'_id': ADMIN_CHAT_USER_ID}) or {}
        persona = await self._persona_store().get_persona()
        chat = self.cfg.chat.model_dump()
        # This legacy YAML field is accepted for config compatibility only;
        # the dashboard must never display it as an active persona prompt.
        chat.pop('system_message', None)
        return self._ok(
            master_prompt=persona.get('master_prompt') or '',
            chat=chat,
            styles=persona.get('styles') or {},
            admin_style=profile.get('style_name'),
        )

    async def behaviour_save(self, request):
        body = await self._json(request)
        if 'master_prompt' in body:
            message = str(body['master_prompt']).strip()
            await self._persona_store().save_persona({'master_prompt': message})
        elif 'system_message' in body:  # backward compatibility
            message = str(body['system_message']).strip()
            await self._persona_store().save_persona({'master_prompt': message})
        for key in ('summarize_too_long', 'compact_threshold', 'keep_recent_messages',
                    'moderation', 'image_size', 'end_user_id', 'max_session_length'):
            if key in body:
                setattr(self.cfg.chat, key, body[key])
        chat = self.cfg.chat.model_dump()
        chat.pop('system_message', None)
        await self._overrides_update(chat=chat)
        if 'style' in body:
            style = body['style'] or None
            persona = await self._persona_store().get_persona()
            if style and style not in (persona.get('styles') or {}):
                return self._fail('Unknown style')
            await self.db.set_style(ADMIN_CHAT_USER_ID, style)
        persona = await self._persona_store().get_persona()
        return self._ok(master_prompt=persona.get('master_prompt') or '')

    async def features(self, request):
        return self._ok(features={
            'rag': self.cfg.files is not None,
            'memory': self.cfg.memory is not None,
            'web': self.cfg.web is not None,
            'image': self.cfg.image_generation is not None,
            'audio': self.cfg.audio is not None,
        })

    async def features_save(self, request):
        body = await self._json(request)
        mapping = {
            'rag': 'files', 'files': 'files', 'memory': 'memory',
            'web': 'web', 'image': 'image_generation', 'audio': 'audio',
        }
        flags = {}
        for key, attr in mapping.items():
            if key not in body:
                continue
            enabled = bool(body[key])
            original = getattr(self._base_cfg, attr)
            setattr(self.cfg, attr, original if enabled else None)
            flags[attr] = enabled
        await self._overrides_update(features=flags)
        await self._rebuild_services()
        return await self.features(request)

    async def tools(self, request):
        from sirchatalot.tools import ToolContext, registry as tool_registry
        services = self._services()
        chat = services.chat if services else None
        probe = ToolContext(
            user_id=ADMIN_CHAT_USER_ID,
            image_engine=chat.image_engine if chat else None,
            web_search=chat.web_search if chat else None,
            url_opener=chat.url_opener if chat else None,
            files_rag=chat.files_rag if chat else None,
            memory=chat.memory if chat else None,
        )
        disabled = await self.db.get_disabled_tools(ADMIN_CHAT_USER_ID)
        groups = tool_registry.groups(probe)
        return self._ok(
            tools=[{'name': g, 'enabled': g not in disabled,
                    'mcp': g in {s.name for s in self.cfg.mcp_servers}}
                   for g in groups],
            mcp_servers=[{'name': s.name,
                          'transport': 'stdio' if s.command else 'http'}
                         for s in self.cfg.mcp_servers],
        )

    async def tools_save(self, request):
        body = await self._json(request)
        name = str(body.get('name', ''))
        if not name:
            return self._fail('Tool name is required')
        disabled = await self.db.get_disabled_tools(ADMIN_CHAT_USER_ID)
        enabled = bool(body.get('enabled', name not in disabled))
        if enabled:
            disabled.discard(name)
        else:
            disabled.add(name)
        await self.db.set_disabled_tools(ADMIN_CHAT_USER_ID, disabled)
        return self._ok(name=name, enabled=enabled)

    # ---- RAG ----

    async def rag(self, request):
        from sirchatalot.app import embeddings_fingerprint
        rag_service = self._services().files_rag if self._services() else None
        files = []
        for doc in await self.db.list_rag_documents():
            if doc.get('owner') == 'chatlogs':
                continue
            files.append({
                'owner': doc.get('owner'), 'filename': doc.get('filename'),
                'chunks': doc.get('chunk_count'),
                'source': doc.get('source'),
                'has_original': await self.db.get_document_id(
                    doc.get('owner'), doc.get('filename')) is not None,
            })
        return self._ok(
            files=files,
            config=(self.cfg.files.model_dump() if self.cfg.files else None),
            vector_index=(rag_service.index_name if rag_service else None),
            vector_mode=(rag_service.vector_search_mode if rag_service else None),
            vector_working=(rag_service._vector_search_working
                            if rag_service else None),
            chunks=await self.db.count_chunks(),
            fingerprint=embeddings_fingerprint(self.cfg) if self.cfg.files else None,
            stored_fingerprint=await self.db.get_meta('embeddings_fingerprint'),
        )

    async def rag_upload(self, request):
        body = await self._json(request)
        if 'data' not in body or not body.get('filename'):
            return self._fail('filename and data are required')
        owner = str(body.get('owner') or ADMIN_CHAT_USER_ID)
        if owner != COMMON_USER and not owner.isdigit():
            return self._fail('Invalid owner')
        try:
            info = await self._ingest(owner, str(body['filename']),
                                      self._decode_data(str(body['data'])),
                                      body.get('content_type'))
        except RuntimeError as exc:
            return self._fail(str(exc))
        return self._ok(**info)

    async def rag_delete(self, request):
        body = await self._json(request)
        owner = str(body.get('owner') or ADMIN_CHAT_USER_ID)
        filename = str(body.get('filename', ''))
        if not filename or (owner != COMMON_USER and not owner.isdigit()):
            return self._fail('Invalid owner or filename')
        services = self._services()
        if services is None or services.files_rag is None:
            return self._fail('RAG is not enabled')
        await services.files_rag.remove_file(owner, filename)
        await self.db.delete_file(owner, filename)
        return self._ok(deleted=True)

    async def rag_search(self, request):
        body = await self._json(request)
        query = str(body.get('query', '')).strip()
        if not query:
            return self._fail('Query is required')
        services = self._services()
        if services is None or services.files_rag is None:
            return self._fail('RAG is not enabled')
        hits = await services.files_rag.semantic_search(
            query, user_id=body.get('owner') or ADMIN_CHAT_USER_ID,
            n_results=int(body.get('top_k') or 0) or None,
            max_distance=body.get('max_distance'))
        return self._ok(hits=[{'text': h.document, 'filename': h.filename,
                               'distance': h.distance} for h in (hits or [])])

    async def rag_reindex(self, request):
        from sirchatalot.app import _document_text, embeddings_fingerprint
        services = self._services()
        if services is None or services.files_rag is None:
            return self._fail('RAG is not enabled')
        ok = failed = missing = 0
        for owner in await self.db.list_file_owners():
            if owner == 'chatlogs':
                continue
            for entry in await self.db.list_files(owner):
                filename = entry['filename']
                text = await _document_text(services, owner, filename,
                                            './data/files')
                if not text:
                    missing += 1
                    continue
                if await services.files_rag.process_text(
                        text, user_id=owner, filename=filename):
                    ok += 1
                else:
                    failed += 1
        if self.cfg.files:
            await self.db.set_meta('embeddings_fingerprint',
                                   embeddings_fingerprint(self.cfg))
        return self._ok(reindexed=ok, failed=failed, missing=missing)

    async def rag_config(self, request):
        if self.cfg.files is None:
            return self._fail('RAG is not enabled')
        if request.method == 'GET':
            return self._ok(config=self.cfg.files.model_dump())
        body = await self._json(request)
        data = self.cfg.files.model_dump()
        for key in ('chunk_size', 'overlap_percent', 'max_distance',
                    'search_results', 'max_file_size_mb'):
            if key in body:
                data[key] = body[key]
        try:
            updated = self.cfg.files.model_validate(data)
        except Exception:
            return self._fail('Invalid RAG settings')
        self.cfg.files = updated
        services = self._services()
        if services and services.files_rag:
            services.files_rag.cfg = updated
        overrides = await load_overrides(self.db)
        overrides['files'] = {k: data[k] for k in (
            'chunk_size', 'overlap_percent', 'max_distance', 'search_results')}
        await save_overrides(self.db, overrides)
        return self._ok(config=updated.model_dump())

    # ---- memory / rate limits / access ----

    async def memory(self, request):
        services = self._services()
        if services is None or services.chat.memory is None:
            return self._fail('Memory is not enabled')
        uid = request.query.get('user_id', str(ADMIN_CHAT_USER_ID))
        # Allow negative IDs for dashboard/admin users
        if not (uid.lstrip('-').isdigit()):
            return self._fail('Invalid user id')
        uid = int(uid)
        if request.method == 'GET':
            return self._ok(memories=await services.chat.memory.list(uid))
        body = await self._json(request)
        content = str(body.get('content', '')).strip()
        if not content:
            return self._fail('Memory content is required')
        return self._ok(saved=await services.chat.memory.save(uid, content),
                        memories=await services.chat.memory.list(uid))

    async def memory_delete(self, request):
        services = self._services()
        if services is None or services.chat.memory is None:
            return self._fail('Memory is not enabled')
        uid = request.query.get('user_id', str(ADMIN_CHAT_USER_ID))
        if not (uid.lstrip('-').isdigit()):
            return self._fail('Invalid user id')
        uid = int(uid)
        body = await self._json(request)
        if body.get('all'):
            return self._ok(deleted=await services.chat.memory.clear(int(uid)))
        return self._ok(deleted=await services.chat.memory.delete(
            int(uid), int(body.get('id', 0))))

    async def rate_limits(self, request):
        if self.cfg.rate_limit is None:
            return self._ok(enabled=False)
        if request.method == 'GET':
            return self._ok(enabled=True, **self.cfg.rate_limit.model_dump())
        body = await self._json(request)
        data = self.cfg.rate_limit.model_dump()
        for key in ('window_seconds', 'general_limit'):
            if key in body:
                data[key] = body[key]
        if 'user_overrides' in body:
            data['user_overrides'] = {
                int(k): int(v) for k, v in body['user_overrides'].items()}
        from sirchatalot.config import RateLimitConfig
        try:
            self.cfg.rate_limit = RateLimitConfig.model_validate(data)
        except Exception:
            return self._fail('Invalid rate limit settings')
        await self._overrides_update(rate_limit=self.cfg.rate_limit.model_dump())
        return self._ok(enabled=True, **self.cfg.rate_limit.model_dump())

    async def access(self, request):
        if request.method == 'GET':
            return self._ok(
                whitelist=sorted(await self.db.get_id_set('whitelist')),
                banlist=sorted(await self.db.get_id_set('banlist')),
                access_codes=self.cfg.telegram.access_codes,
                banlist_enabled=self.cfg.telegram.banlist_enabled,
            )
        body = await self._json(request)
        kind = body.get('kind')
        if kind not in ('whitelist', 'banlist'):
            return self._fail('Invalid list')
        uid = str(body.get('user_id', '')).strip()
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('A numeric Telegram user id is required')
        if body.get('remove'):
            ids = await self.db.get_id_set(kind)
            ids.discard(uid)
            await self.db.set_id_set(kind, ids)
        else:
            await self.db.add_to_id_set(kind, uid)
        return self._ok(kind=kind,
                        ids=sorted(await self.db.get_id_set(kind)))

    async def web_search_history(self, request):
        '''Get web search history for a user.'''
        uid = request.query.get('user_id')
        if not uid or not uid.lstrip('-').isdigit():
            return self._fail('Valid user_id query parameter required')
        user_id = int(uid)
        limit = int(request.query.get('limit', '50'))
        history = await self.db.get_web_search_history(user_id, limit)
        return self._ok(history=history)

    # ---- persona / behaviour / learning / personal chat ----

    async def _persona_payload(self) -> dict:
        store = self._persona_store()
        return {
            'persona': await store.get_persona(),
            'behaviour': await store.get_behaviour(),
            'learning': await store.get_learning(),
            'personal': await store.get_personal(),
            'defaults': {
                'persona': DEFAULT_PERSONA,
                'behaviour': DEFAULT_BEHAVIOUR,
                'learning': DEFAULT_LEARNING,
                'personal': DEFAULT_PERSONAL,
            },
        }

    async def persona(self, request):
        store = self._persona_store()
        if request.method == 'GET':
            return self._ok(**await self._persona_payload())
        body = await self._json(request)
        if isinstance(body.get('persona'), dict):
            store = self._persona_store()
            old_styles = (await store.get_persona()).get('styles') or {}
            style_patch = body['persona'].get('styles')
            removed_styles = ([name for name, style in style_patch.items()
                               if style is None]
                              if isinstance(style_patch, dict) else [])
            style_renames = body.get('style_renames')
            if not isinstance(style_renames, dict):
                style_renames = {}
            if any(not isinstance(old, str) or not isinstance(new, str)
                   or old not in removed_styles or old not in old_styles
                   or not isinstance(style_patch, dict) or new not in style_patch
                   or style_patch.get(new) is None
                   for old, new in style_renames.items()):
                return self._fail('Invalid response style rename')
            await store.save_persona(body['persona'])
            users = self.db.collection('users')
            for old_name in removed_styles:
                cursor = users.find({'style_name': old_name}, {'_id': 1})
                replacement = style_renames.get(old_name)
                async for user in cursor:
                    await users.update_one(
                        {'_id': user['_id']},
                        {'$set': {'style_name': replacement}})
        if isinstance(body.get('behaviour'), dict):
            await store.save_behaviour(body['behaviour'])
        if isinstance(body.get('learning'), dict):
            await store.save_learning(body['learning'])
        if isinstance(body.get('personal'), dict):
            await store.save_personal(body['personal'])
        return self._ok(**await self._persona_payload())

    async def persona_prompt_preview(self, request):
        body = await self._json(request)
        prompt = str(body.get('prompt') or '').strip()
        if not prompt:
            return self._fail('Paste a prompt to generate settings')
        services = self._services()
        if services is None or services.registry is None:
            return self._fail('Model services are not ready', 503)
        configured_styles = (await self._persona_store().get_persona()).get('styles') or {}
        schema = ('Return only a JSON object named patch. Include only explicitly stated settings. '
                  'Put general personality instructions in master_prompt only when they are not represented by another returned field; never repeat the same instruction in both places. '
                  'Allowed top-level keys: persona, behaviour, learning, personal, groups, runtime. '
                  'persona fields: name, age, language, master_prompt, company{name,role,join_link,platform_link,end_goal,notes,facts}, system_prompts{private,group}, keyword_responses (object of text replies), fallback, styles (object keyed by style name with description and system_message; use null only to remove a specifically named style), prewritten_messages{welcome,left,dm_welcome}. '
                  'behaviour fields: reply_mode (all|mentions), max_emojis (integer 0-10), ignore_bots, ignore_stickers, ignore_link_only, ignore_acknowledgements, ignore_endings, acknowledgements (array of strings), endings (array of strings), quality{enabled, max_emojis (integer 0-10), strip_markdown_tables, max_characters (integer 0-8000; 0 = no limit)}. '
                  'learning fields: lessons (array of {text}), allowed_links, blocked_links, link_policy (allow|block), auto_learn (true to learn automatically from chats). '
                  'groups fields (global group defaults): group_mode (all|mentions), bot_muted, links_allowed, link_removal, abuse_removal, fraud_removal, bot_removal, flood_enabled, flood_limit (integer 1-100), flood_window_seconds (integer 1-300), blocked_keywords (array of strings), name, join_link, welcome_message, goodbye_message, notes. '
                  'personal fields: first_dm_welcome,use_hinglish,natural_hinglish,learning_from_corrections,personalised_replies,isolated_private_memory,no_group_join_pressure,full_memory_note. '
                  'runtime fields: style (only an existing style name from this list, or null: '
                  + json.dumps(list(configured_styles)) + '), summarize_too_long (bool), moderation (bool), keep_recent_messages (integer 2-40), compact_threshold (number 0.1-1), image_size (integer > 0), end_user_id (bool), max_session_length (integer > 0 or null). '
                  'Omit every unspecified field. Use correct JSON types; facts, acknowledgements, endings, links and messages are arrays of strings. '
                  'Copy EVERY explicitly stated setting into its matching field, even when it appears in its own section of the instruction: include system_prompts when private or group instructions are stated, allowed_links when allowed links are listed, blocked_links when blocked links are listed, and set natural_hinglish separately from use_hinglish (a mirror-the-language instruction means natural_hinglish).')
        try:
            # Bounded extraction: without a token cap this model keeps
            # generating past the JSON (measured 2833 tokens for a ~950-token
            # patch), which is what made UPDATE take over a minute. The cap
            # bounds the worst case, the closing-fence stop sequence ends
            # generation right after the JSON, and raw_decode below tolerates
            # any trailing junk that still slips through.
            # One retry when the model returns undecodable JSON: a malformed
            # first attempt is common, and failing outright after a long
            # generation helps nobody.
            patch = None
            parse_error = None
            for _attempt in range(2):
                result, _ = await services.registry.complete(ADMIN_CHAT_USER_ID, [
                    {'role': 'system', 'content': schema},
                    {'role': 'user', 'content': prompt},
                ], primary=await services.registry.engine_for_user(ADMIN_CHAT_USER_ID),
                   max_tokens=2048, stop=[chr(10) + '```'])
                raw = result.message.get('content') or ''
                if isinstance(raw, list):
                    raw = ''.join(str(part.get('text') or '') if isinstance(part, dict) else str(part)
                                  for part in raw)
                raw = str(raw).strip()
                if raw.startswith('```'):
                    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.IGNORECASE).strip()
                try:
                    patch = json.loads(raw)
                except json.JSONDecodeError:
                    # Models often continue past the JSON object (a repeated
                    # object or trailing prose). Decode the first complete
                    # object and ignore the rest instead of slicing to the
                    # last brace.
                    start = raw.find('{')
                    if start < 0:
                        parse_error = json.JSONDecodeError('No JSON object found', raw, 0)
                        continue
                    try:
                        patch, _ = json.JSONDecoder().raw_decode(raw[start:])
                    except json.JSONDecodeError as exc:
                        parse_error = exc
                        continue
                break
            if patch is None:
                raise parse_error or ValueError('Expected JSON object')
            if not isinstance(patch, dict):
                raise ValueError('Expected JSON object')
            patch = patch.get('patch', patch)
            # Smaller models sometimes flatten persona fields to the top level
            # instead of nesting them under "persona". The meaning is
            # unambiguous, so fold them back before validation.
            persona_only = {
                'name', 'age', 'language', 'master_prompt', 'company',
                'system_prompts', 'keyword_responses', 'fallback', 'styles',
                'prewritten_messages',
            }
            if isinstance(patch, dict):
                moved = {key: patch.pop(key) for key in list(patch)
                         if key in persona_only}
                # Models also flatten the styles registry under the singular
                # key "style". A dict there can only mean the registry; a
                # plain string can only mean the runtime style selection.
                if isinstance(patch.get('style'), dict):
                    moved.setdefault('styles', patch.pop('style'))
                elif isinstance(patch.get('style'), str):
                    style_name = patch.pop('style')
                    runtime_patch = patch.get('runtime')
                    if not isinstance(runtime_patch, dict):
                        runtime_patch = {}
                        patch['runtime'] = runtime_patch
                    runtime_patch.setdefault('style', style_name)
                # The quality block is likewise sometimes flattened to the
                # top level instead of behaviour.quality.
                if isinstance(patch.get('quality'), dict):
                    quality_patch = patch.pop('quality')
                    behaviour_patch = patch.get('behaviour')
                    if not isinstance(behaviour_patch, dict):
                        behaviour_patch = {}
                        patch['behaviour'] = behaviour_patch
                    behaviour_patch.setdefault('quality', quality_patch)
                if moved:
                    persona_patch = patch.get('persona')
                    if not isinstance(persona_patch, dict):
                        persona_patch = {}
                        patch['persona'] = persona_patch
                    for key, value in moved.items():
                        persona_patch.setdefault(key, value)
            runtime_defaults = {
                key: value for key, value in self.cfg.chat.model_dump().items()
                if key != 'system_message'}
            runtime_defaults['style'] = ''
            defaults = {'persona': DEFAULT_PERSONA, 'behaviour': DEFAULT_BEHAVIOUR,
                        'learning': DEFAULT_LEARNING, 'personal': DEFAULT_PERSONAL,
                        'groups': DEFAULT_GROUP_SETTINGS,
                        'runtime': runtime_defaults}

            # Extraction from a language model is not a strict parser. Models
            # routinely return a bare string where a list was requested, a
            # number as text, or an extra descriptive key. None of that changes
            # what the operator clearly meant, so values are coerced where the
            # meaning is unambiguous and only genuinely unusable values are
            # dropped. Drop is a sentinel, not None: None is a real value for
            # nullable fields such as runtime.max_session_length.
            SKIP = object()

            def as_text(value):
                if isinstance(value, str):
                    return value
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return str(value)
                return SKIP

            def as_bool(value):
                if isinstance(value, bool):
                    return value
                if isinstance(value, (int, float)) and value in (0, 1):
                    return bool(value)
                if isinstance(value, str):
                    lowered = value.strip().casefold()
                    if lowered in ('true', 'yes', 'on', '1', 'enabled'):
                        return True
                    if lowered in ('false', 'no', 'off', '0', 'disabled'):
                        return False
                return SKIP

            def as_number(value, kind):
                if isinstance(value, bool):
                    return SKIP
                if isinstance(value, (int, float)):
                    return int(value) if kind is int else float(value)
                if isinstance(value, str):
                    try:
                        return int(float(value)) if kind is int else float(value)
                    except ValueError:
                        return SKIP
                return SKIP

            ranges = {
                'behaviour.max_emojis': (0, 10),
                'behaviour.quality.max_emojis': (0, 10),
                'behaviour.quality.max_characters': (0, 8000),
                'runtime.keep_recent_messages': (2, 40),
                'runtime.compact_threshold': (0.1, 1.0),
                'groups.flood_limit': (1, 100),
                'groups.flood_window_seconds': (1, 300),
            }

            def validate(value, default, path):
                if path == 'runtime.style' and value is None:
                    return None
                if path == 'runtime.max_session_length' and (
                        value in (None, '', False) or
                        (isinstance(value, str) and value.strip().casefold() in
                         ('none', 'no limit', 'unlimited', 'n/a'))):
                    return None
                if isinstance(default, dict):
                    if path.endswith('.keyword_responses'):
                        if not isinstance(value, dict):
                            return SKIP
                        clean_pairs = {}
                        for key, item in value.items():
                            text = as_text(item)
                            if (isinstance(key, str) and key.strip() and
                                    text is not SKIP and text.strip()):
                                clean_pairs[key.strip()] = text
                        return clean_pairs or SKIP
                    if path.endswith('.styles'):
                        if isinstance(value, list):
                            value = {
                                str(item.get('name') or item.get('style') or ''): item
                                for item in value if isinstance(item, dict)}
                        if not isinstance(value, dict):
                            return SKIP
                        clean_styles = {}
                        for name, style in value.items():
                            if not isinstance(name, str) or not name.strip():
                                continue
                            name = name.strip()
                            if style is None:
                                clean_styles[name] = None
                                continue
                            if isinstance(style, str):
                                clean_styles[name] = {'description': style,
                                                      'system_message': style}
                                continue
                            if not isinstance(style, dict):
                                continue
                            clean_style = {}
                            for key in ('description', 'system_message'):
                                if key in style:
                                    text = as_text(style[key])
                                    if text is not SKIP and text.strip():
                                        clean_style[key] = text
                            if clean_style:
                                clean_styles[name] = clean_style
                        return clean_styles or SKIP
                    if not isinstance(value, dict):
                        # A plain string is a natural way to give the company
                        # name; it maps to the only field it can mean.
                        if path == 'persona.company':
                            text = as_text(value)
                            return {'name': text} if text is not SKIP else SKIP
                        return SKIP
                    clean = {}
                    for key, item in value.items():
                        if key not in default:
                            # Extra descriptive keys are not settings; ignore
                            # them instead of rejecting the whole instruction.
                            continue
                        result = validate(item, default[key], f'{path}.{key}')
                        if result is not SKIP:
                            clean[key] = result
                    return clean or SKIP
                if isinstance(default, list):
                    if isinstance(value, str):
                        value = [value]
                    if not isinstance(value, list):
                        return SKIP
                    if path.endswith('.lessons'):
                        items = []
                        for item in value:
                            if isinstance(item, str):
                                text = item.strip()
                            elif isinstance(item, dict):
                                raw_text = item.get('text') or item.get('lesson') or ''
                                text = as_text(raw_text)
                            else:
                                text = SKIP
                            if text is not SKIP and text:
                                items.append({'text': text})
                        return items or SKIP
                    items = []
                    for item in value:
                        text = as_text(item)
                        if text is not SKIP and text.strip():
                            items.append(text)
                    return items or SKIP
                if default is None:
                    if value is None:
                        return None
                    number = as_number(value, int)
                    if number is not SKIP:
                        return number
                    # persona.age is the only other nullable field: a
                    # placeholder like "[optional age]" is not a usable age.
                    if path == 'persona.age':
                        return SKIP
                    text = as_text(value)
                    return text if text is not SKIP else SKIP
                if isinstance(default, bool):
                    return as_bool(value)
                if isinstance(default, int):
                    number = as_number(value, int)
                    if number is SKIP:
                        return SKIP
                    if path in ranges and not ranges[path][0] <= number <= ranges[path][1]:
                        return SKIP
                    if path in ('runtime.image_size',) and number <= 0:
                        return SKIP
                    return number
                if isinstance(default, float):
                    number = as_number(value, float)
                    if number is SKIP:
                        return SKIP
                    if path in ranges and not ranges[path][0] <= number <= ranges[path][1]:
                        return SKIP
                    return number
                if isinstance(default, str):
                    return as_text(value)
                return SKIP

            if not isinstance(patch, dict) or not patch:
                raise ValueError('Expected a non-empty settings patch')
            clean = {}
            for section, values in patch.items():
                if section not in defaults:
                    # Unknown top-level keys are model noise, not settings.
                    continue
                result = validate(values, defaults[section], section)
                if result is not SKIP and (not isinstance(result, dict) or result):
                    clean[section] = result
            if not clean:
                raise ValueError('No usable settings were found in the patch')
            if 'runtime' in clean:
                style = clean['runtime'].get('style')
                # A single prompt may create a style and select it in the same
                # patch, so accept styles introduced by this preview too.
                new_styles = {
                    name for name, value in
                    (clean.get('persona', {}).get('styles') or {}).items()
                    if value is not None}
                available = set(configured_styles) | new_styles
                if style not in available and style not in (None, ''):
                    raise ValueError('Unknown response style')
            return self._ok(patch=clean)
        except Exception as exc:
            logger.warning('Persona prompt preview failed: %s', exc)
            return self._fail('Could not generate valid settings; try a clearer prompt', 502)

    # ---- groups ----

    async def groups(self, request):
        store = self._group_store()
        if request.method == 'GET':
            records = []
            for record in await store.list_groups():
                chat_id = str(record.get('chat_id') or record.get('_id'))
                effective = await store.effective_settings(chat_id)
                records.append({
                    'chat_id': chat_id,
                    'title': record.get('title') or '',
                    'status': record.get('status') or 'active',
                    'owner_ids': record.get('owner_ids') or [],
                    'business': record.get('business') or {},
                    'settings': effective,
                    'created_at': _json_safe(record.get('created_at')),
                })
            return self._ok(groups=records,
                            defaults=await store.global_settings(),
                            owners=await store.global_owners(),
                            keys=list(DEFAULT_GROUP_SETTINGS))
        body = await self._json(request)
        return await self._apply_group_body(body)

    async def _apply_group_body(self, body: dict):
        store = self._group_store()
        if body.get('global'):
            saved = await store.save_global_settings(body.get('settings') or body)
            return self._ok(global_defaults=saved)
        chat_id = str(body.get('chat_id') or '').strip()
        if not chat_id:
            return self._fail('chat_id is required')
        action = str(body.get('action') or '').strip()
        if action == 'verify':
            ok = await store.verify(chat_id)
            return self._ok(verified=ok)
        if action == 'register':
            record = await store.register(
                chat_id, title=str(body.get('title') or ''),
                owner_id=int(body['owner_id']) if body.get('owner_id') else None,
                verified=bool(body.get('verified')))
            return self._ok(group=record)
        if action in ('owner_add', 'owner_remove'):
            owner = int(body.get('owner_id') or 0)
            if not owner:
                return self._fail('owner_id is required')
            owners = (await store.add_owner(chat_id, owner) if action == 'owner_add'
                      else await store.remove_owner(chat_id, owner))
            return self._ok(owner_ids=owners)
        await store.ensure_group(chat_id, body.get('title'))
        if isinstance(body.get('settings'), dict):
            await store.update_settings(chat_id, body['settings'])
        if isinstance(body.get('business'), dict):
            await store.update_business(chat_id, body['business'])
        record = await store.get_group(chat_id) or {}
        return self._ok(group=record,
                        settings=await store.effective_settings(chat_id))

    async def group_detail(self, request):
        chat_id = request.match_info['chat_id']
        store = self._group_store()
        if request.method == 'GET':
            record = await store.get_group(chat_id)
            if not record:
                return self._fail('Group not found', 404)
            return self._ok(group=record,
                            settings=await store.effective_settings(chat_id),
                            defaults=await store.global_settings())
        body = await self._json(request)
        body['chat_id'] = chat_id
        return await self._apply_group_body(body)

    # ---- command center ----

    async def commands(self, request):
        center = self._command_center()
        if request.method == 'GET':
            from sirchatalot.app import bot_commands
            return self._ok(
                commands=await center.all_view(),
                menu=await center.menu(),
                history=await self.db.list_audit(limit=100),
                invitations=await self.db.list_invitations(),
                legacy=[{'name': n, 'description': d}
                        for n, d in bot_commands(self.cfg)
                        if n not in COMMAND_SPECS],
            )
        body = await self._json(request)
        name = str(body.get('name') or '')
        if not name:
            return self._fail('Command name is required')
        try:
            updated = await center.update_settings(name, body)
        except KeyError:
            return self._fail('Unknown command')
        await self._refresh_menu()
        return self._ok(command=updated)

    async def command_update(self, request):
        name = request.match_info['name']
        center = self._command_center()
        if request.method == 'GET':
            try:
                return self._ok(command=await center.get_settings(name))
            except KeyError:
                return self._fail('Unknown command', 404)
        body = await self._json(request)
        try:
            if body.get('reset'):
                updated = await center.reset_settings(name)
            else:
                updated = await center.update_settings(name, body)
        except KeyError:
            return self._fail('Unknown command', 404)
        await self._refresh_menu()
        return self._ok(command=updated)

    async def command_run(self, request):
        name = request.match_info['name']
        body = await self._json(request)
        center = self._command_center()
        actor = body.get('actor_id')
        if actor in (None, ''):
            actor = self.cfg.telegram.admin_id
        if actor in (None, ''):
            actor = ADMIN_CHAT_USER_ID
        try:
            actor = int(actor)
        except (TypeError, ValueError):
            return self._fail('actor_id must be numeric')
        raw_args = body.get('args')
        if isinstance(raw_args, str):
            args = raw_args.split()
        elif isinstance(raw_args, list):
            args = [str(a) for a in raw_args]
        else:
            args = []
        text = str(body.get('text') or ' '.join(args)).strip()
        chat_id = body.get('chat_id')
        try:
            chat_id = int(chat_id) if chat_id not in (None, '') else None
        except (TypeError, ValueError):
            chat_id = None
        chat_type = str(body.get('chat_type') or
                        ('group' if body.get('group') else 'private'))
        ctx = CommandContext(
            actor_id=actor,
            actor_name=str(body.get('actor_name') or 'Dashboard'),
            username=str(body.get('username') or ''),
            chat_id=chat_id,
            chat_type=chat_type,
            args=args,
            text=text,
            is_group_admin=bool(body.get('is_group_admin')),
            confirmed=bool(body.get('confirmed')),
            origin='dashboard',
            bot=getattr(self.application, 'bot', None),
            reply_to_user_id=(int(body['reply_to_user_id'])
                              if body.get('reply_to_user_id') else None),
        )
        result = await center.execute(name, ctx)
        if result.needs_confirmation and body.get('confirm'):
            ctx.confirmed = True
            result = await center.execute(name, ctx)
        return self._ok(ok=result.ok, text=result.text,
                        needs_confirmation=result.needs_confirmation,
                        executed=result.executed, data=result.data,
                        command=result.command)

    async def command_history(self, request):
        limit = request.query.get('limit', '100')
        try:
            limit = max(1, min(int(limit), 500))
        except ValueError:
            limit = 100
        return self._ok(history=await self.db.list_audit(
            limit=limit, name=request.query.get('command') or None))

    async def invitations(self, request):
        if request.method == 'GET':
            return self._ok(invitations=await self.db.list_invitations())
        return self._fail('Use the /assign command to create invitations')

    # ---- broadcasts / scheduled messages (dashboard features) ----

    async def broadcasts(self, request):
        if request.method == 'GET':
            return self._ok(history=await self.db.list_broadcasts())
        body = await self._json(request)
        actor = body.get('actor_id')
        if actor in (None, ''):
            actor = self.cfg.telegram.admin_id
        if actor in (None, ''):
            actor = ADMIN_CHAT_USER_ID
        try:
            actor = int(actor)
        except (TypeError, ValueError):
            return self._fail('actor_id must be numeric')
        try:
            delete_after = float(body.get('delete_after_seconds') or 0)
        except (TypeError, ValueError):
            return self._fail('delete_after_seconds must be a number')
        if not 0 <= delete_after <= 86400:
            return self._fail('delete_after_seconds must be between 0 and 86400')
        result = await self._broadcast_service().send(
            actor_id=actor, kind=str(body.get('kind') or 'text'),
            text=str(body.get('text') or ''), group_ids=body.get('group_ids'),
            user_ids=body.get('user_ids'), all_users=bool(body.get('all_users')),
            media=body.get('media'), delete_after_seconds=delete_after)
        if not result.get('ok') and result.get('error'):
            return self._fail(result['error'])
        return self._ok(**result)

    async def schedule(self, request):
        if request.method == 'GET':
            return self._ok(schedules=await self.db.list_scheduled())
        body = await self._json(request)
        text = str(body.get('text') or '').strip()
        if not text:
            return self._fail('Message text is required')
        try:
            hour = int(body.get('hour'))
            minute = int(body.get('minute', 0))
        except (TypeError, ValueError):
            return self._fail('hour and minute must be numbers')
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            return self._fail('Invalid hour or minute')
        kind = str(body.get('kind') or 'text').casefold()
        if kind not in MEDIA_METHODS:
            return self._fail('Unsupported media type')
        run_date = str(body.get('date') or '').strip()
        if run_date:
            try:
                datetime.strptime(run_date, '%Y-%m-%d')
            except ValueError:
                return self._fail('date must be YYYY-MM-DD')
        try:
            delete_after = float(body.get('delete_after_seconds') or 0)
        except (TypeError, ValueError):
            return self._fail('delete_after_seconds must be a number')
        if not 0 <= delete_after <= 86400:
            return self._fail('delete_after_seconds must be between 0 and 86400')
        entry = {
            'id': str(body.get('id') or new_schedule_id()),
            'hour': hour,
            'minute': minute,
            'date': run_date,
            'kind': kind,
            'media': str(body.get('media') or ''),
            'delete_after_seconds': delete_after,
            'notify_admin': bool(body.get('notify_admin')),
            'text': text[:4000],
            'group_ids': [str(x) for x in (body.get('group_ids') or [])],
            'verified_only': bool(body.get('verified_only', True)),
            'enabled': body.get('enabled', True) is not False,
        }
        await self.db.save_scheduled(entry)
        return self._ok(schedule=entry)

    async def schedule_delete(self, request):
        deleted = await self.db.delete_scheduled(request.match_info['id'])
        return self._ok(deleted=deleted)

    async def learning_run(self, request):
        '''Run one automatic-learning pass over queued chat turns now.'''
        services = self._services()
        learning = getattr(services, 'learning', None) if services else None
        if learning is None:
            return self._fail('Learning service is not running', 503)
        learned = await learning.run_once()
        return self._ok(learned=learned, pending=learning.pending)

    async def learning_history(self, request):
        '''Append-only history of every automatic learning pass.'''
        cursor = self.db.collection('learning_history').find({}).sort('ts', -1).limit(100)
        out = []
        async for doc in cursor:
            item = dict(doc)
            item.pop('_id', None)
            item['ts'] = _json_safe(item.get('ts'))
            out.append(item)
        return self._ok(history=out)

    # ---- group member / message management ----

    async def _group_actor_scope(self, body):
        '''Resolve actor and the groups they may act on (broadcast scoping).'''
        actor = body.get('actor_id')
        if actor in (None, ''):
            actor = self.cfg.telegram.admin_id or ADMIN_CHAT_USER_ID
        try:
            actor = int(actor)
        except (TypeError, ValueError):
            return None, None, 'actor_id must be numeric'
        _, allowed = await self._broadcast_service()._allowed_group_ids(actor)
        return actor, allowed, None

    async def group_member_action(self, request):
        chat_id = str(request.match_info['chat_id'])
        try:
            user_id = int(request.match_info['user_id'])
        except ValueError:
            return self._fail('user_id must be numeric')
        body = await self._json(request)
        actor, allowed, error = await self._group_actor_scope(body)
        if error:
            return self._fail(error)
        if chat_id not in allowed:
            return self._fail('Group outside your scope')
        action = str(body.get('action') or '').casefold()
        store = self._group_store()
        if action == 'warn':
            await self.db.log_moderation(user_id, 'warning')
            bot = getattr(self.application, 'bot', None)
            if bot is not None:
                try:
                    await bot.send_message(
                        chat_id=user_id,
                        text='You received a warning in a group you belong to. '
                             'Please follow the group rules.')
                except Exception:
                    pass
            return self._ok(action=action, user_id=user_id,
                            warnings=await store.warning_count(user_id))
        if action in ('whitelist_add', 'whitelist_remove'):
            ids = await store.set_whitelisted(
                chat_id, user_id, action == 'whitelist_add')
            return self._ok(action=action, user_id=user_id, whitelist_ids=ids)
        bot = getattr(self.application, 'bot', None)
        if bot is None:
            return self._fail('Telegram bot is not available', 503)
        try:
            if action in ('mute', 'temp_mute'):
                from telegram import ChatPermissions
                try:
                    minutes = int(body.get('minutes') or 10)
                except (TypeError, ValueError):
                    return self._fail('minutes must be a number')
                kwargs = {'chat_id': int(chat_id), 'user_id': user_id,
                          'permissions': ChatPermissions(can_send_messages=False)}
                if minutes > 0:
                    kwargs['until_date'] = datetime.now() + timedelta(minutes=minutes)
                await bot.restrict_chat_member(**kwargs)
            elif action == 'kick':
                await bot.ban_chat_member(
                    chat_id=int(chat_id), user_id=user_id,
                    until_date=datetime.now() + timedelta(seconds=60))
            elif action == 'ban':
                await bot.ban_chat_member(chat_id=int(chat_id), user_id=user_id)
            elif action == 'unban':
                await bot.unban_chat_member(
                    chat_id=int(chat_id), user_id=user_id, only_if_banned=True)
            else:
                return self._fail('Unsupported member action')
        except Exception as exc:
            return self._fail(f'{type(exc).__name__}: {exc}', 502)
        return self._ok(action=action, user_id=user_id, chat_id=chat_id)

    async def group_message_action(self, request):
        chat_id = str(request.match_info['chat_id'])
        try:
            message_id = int(request.match_info['message_id'])
        except ValueError:
            return self._fail('message_id must be numeric')
        body = await self._json(request)
        actor, allowed, error = await self._group_actor_scope(body)
        if error:
            return self._fail(error)
        if chat_id not in allowed:
            return self._fail('Group outside your scope')
        action = str(body.get('action') or '').casefold()
        if action not in ('pin', 'unpin', 'delete'):
            return self._fail('Unsupported message action')
        bot = getattr(self.application, 'bot', None)
        if bot is None:
            return self._fail('Telegram bot is not available', 503)
        try:
            if action == 'pin':
                await bot.pin_chat_message(chat_id=int(chat_id),
                                           message_id=message_id)
            elif action == 'unpin':
                await bot.unpin_chat_message(chat_id=int(chat_id),
                                             message_id=message_id)
            else:
                await bot.delete_message(chat_id=int(chat_id),
                                         message_id=message_id)
        except Exception as exc:
            return self._fail(f'{type(exc).__name__}: {exc}', 502)
        if action == 'delete':
            await self.db.log_moderation(actor, f'group_message_delete:{message_id}')
        return self._ok(action=action, chat_id=chat_id, message_id=message_id)

    # ---- statistics / logs / files / commands ----

    async def statistics(self, request):
        totals = {k: 0 for k in ('messages_sent', 'voice_messages_sent',
                                 'speech2text_seconds', 'prompt_tokens',
                                 'completion_tokens', 'images_generated',
                                 'cost_usd')}
        users = []
        async for doc in self.db.collection('stats').find({}):
            uid = str(doc.get('_id'))
            if uid == str(ADMIN_CHAT_USER_ID):
                continue
            for key in totals:
                totals[key] += float(doc.get(key, 0) or 0)
            users.append({'id': uid, 'messages': doc.get('messages_sent', 0),
                          'cost': doc.get('cost_usd', 0)})
        users.sort(key=lambda u: u['messages'], reverse=True)
        return self._ok(
            totals=totals,
            users=len(await self._user_ids()),
            documents=await self.db.collection('files').count_documents({}),
            chunks=await self.db.count_chunks(),
            memories=await self.db.collection('memories').count_documents({}),
            conversations=await self.db.collection('chat_history').count_documents({}),
            rate_events=await self.db.collection('rate_events').count_documents({}),
            top_users=users[:10],
        )

    async def logs(self, request):
        lines = []
        try:
            with open(LOG_PATH, encoding='utf-8', errors='replace') as f:
                lines = f.readlines()[-200:]
        except OSError:
            pass
        moderation = []
        cursor = self.db.collection('moderation_log').find({}).sort('ts', -1).limit(20)
        async for doc in cursor:
            moderation.append({'user_id': doc.get('user_id'),
                               'flagged': doc.get('flagged'),
                               'ts': _json_safe(doc.get('ts'))})
        return self._ok(lines=[line.rstrip() for line in lines],
                        moderation=moderation)

    async def files(self, request):
        files = []
        for doc in await self.db.list_rag_documents():
            if doc.get('owner') == 'chatlogs':
                continue
            file_id = await self.db.get_document_id(doc.get('owner'),
                                                    doc.get('filename'))
            files.append({'owner': doc.get('owner'),
                          'filename': doc.get('filename'),
                          'chunks': doc.get('chunk_count'),
                          'stored': file_id is not None})
        return self._ok(files=files)

    async def web_search(self, request):
        body = await self._json(request)
        if body.get('action') == 'save_tavily_key':
            key = str(body.get('api_key') or '').strip()
            if not key:
                return self._fail('Tavily API key is required')
            saved = await self.db.get_setting('web_search_engines') or {}
            saved['tavily_api_key'] = key
            await self.db.set_setting('web_search_engines', saved)
            return self._ok(tavily_configured=True)
        if body.get('action') == 'save_engines':
            from sirchatalot.tools.web import tavily_api_key
            engines = body.get('engines')
            if not isinstance(engines, dict) or any(
                    type(engines.get(name)) is not bool
                    for name in ('duckduckgo', 'tavily')):
                return self._fail('Choose on/off values for both search engines')
            services = self._services()
            engine = services.web_search if services is not None else None
            saved_settings = await self.db.get_setting('web_search_engines') or {}
            tavily_configured = bool(saved_settings.get('tavily_api_key') or tavily_api_key(
                getattr(engine, 'cfg', None) or
                (self.cfg.web.search if self.cfg.web else None)))
            if engines['tavily'] and not tavily_configured:
                return self._fail('Configure TAVILY_API_KEY before enabling Tavily')
            saved = {'duckduckgo': engines['duckduckgo'],
                     'tavily': engines['tavily'],
                     'tavily_api_key': saved_settings.get('tavily_api_key')}
            await self.db.set_setting('web_search_engines', saved)
            return self._ok(engines=saved,
                            tavily_configured=tavily_configured)

        services = self._services()
        web_search = services.web_search if services is not None else None
        if web_search is None:
            from sirchatalot.tools.web import make_search_engine
            from sirchatalot.config import WebSearchConfig
            web_search = make_search_engine(WebSearchConfig(provider='duckduckgo'),
                                            proxy=self.cfg.proxies.search)
            web_search.settings_store = self.db
        query = str(body.get('query', '')).strip()
        if not query:
            return self._fail('Query is required')
        results = await web_search.search(query)
        provider = getattr(getattr(web_search, 'cfg', None), 'provider', None)
        if not provider:
            provider = type(web_search).__name__
        return self._ok(provider=provider,
                        results=results or [])

    async def telegram(self, request):
        if request.method == 'GET':
            return self._telegram_ok()
        body = await self._json(request)
        token_saved = False
        token_update = None
        for key in ('token', 'bot_token'):
            if key in body:
                raw_token = str(body[key] or '').strip()
                if raw_token:
                    token_update = raw_token
        token_saved = bool(token_update)
        for key in ('reply_to_message', 'banlist_enabled'):
            if key in body:
                setattr(self.cfg.telegram, key, bool(body[key]))
        if 'access_codes' in body:
            raw = body['access_codes']
            if isinstance(raw, str):
                raw = raw.replace('\r', '\n').replace(',', '\n').split('\n')
            if not isinstance(raw, list):
                return self._fail('access_codes must be a list of strings')
            codes = []
            for item in raw:
                for part in str(item).replace('\r', '\n').replace(',', '\n').split('\n'):
                    part = part.strip()
                    if part and part not in codes:
                        codes.append(part)
            self.cfg.telegram.access_codes = codes
        if 'admin_id' in body:
            raw_admin = body['admin_id']
            if raw_admin in (None, '', 'null'):
                self.cfg.telegram.admin_id = None
            else:
                try:
                    self.cfg.telegram.admin_id = int(raw_admin)
                except (TypeError, ValueError):
                    return self._fail('admin_id must be an integer or empty')
        if 'admin_ids' in body:
            raw_admins = body['admin_ids']
            if not isinstance(raw_admins, list):
                return self._fail('admin_ids must be a list of integers')
            try:
                admin_ids = list(dict.fromkeys(int(value) for value in raw_admins))
            except (TypeError, ValueError):
                return self._fail('admin_ids must contain only integers')
            if any(value <= 0 for value in admin_ids):
                return self._fail('admin_ids must contain positive Telegram user IDs')
            self.cfg.telegram.admin_ids = admin_ids
            self.cfg.telegram.admin_id = admin_ids[0] if admin_ids else None
        if 'network' in body and isinstance(body['network'], dict):
            from sirchatalot.config import TelegramNetworkConfig
            try:
                self.cfg.telegram.network = TelegramNetworkConfig.model_validate(
                    {**self.cfg.telegram.network.model_dump(), **body['network']})
            except Exception:
                return self._fail('Invalid telegram network settings')
        # Persist Telegram settings in MongoDB; never return the token in API responses.
        data = await load_overrides(self.db)
        tg = dict(data.get('telegram') or {})
        tg['reply_to_message'] = self.cfg.telegram.reply_to_message
        tg['banlist_enabled'] = self.cfg.telegram.banlist_enabled
        tg['access_codes'] = list(self.cfg.telegram.access_codes)
        tg['admin_id'] = self.cfg.telegram.admin_id
        tg['admin_ids'] = list(self.cfg.telegram.admin_ids)
        tg['network'] = self.cfg.telegram.network.model_dump()
        if token_update:
            tg['token'] = token_update
        await self._overrides_update(telegram=tg)
        if token_update:
            self.cfg.telegram.token = token_update
        if 'admin_id' in body or 'admin_ids' in body:
            notifier = self.application.bot_data.get('error_notifier')
            if notifier is not None:
                notifier.admin_ids = list(self.cfg.telegram.admin_ids)
                notifier.admin_id = self.cfg.telegram.admin_id
        restart_scheduled = False
        if token_update:
            if self.setup_event is not None:
                asyncio.get_running_loop().call_later(.5, self.setup_event.set)
                restart_scheduled = True
            watchdog = self.application.bot_data.get('watchdog')
            if watchdog is not None:
                watchdog.restart_requested = True
                self.application.create_task(self._restart_after_token_update())
                restart_scheduled = True
        return self._telegram_ok(token_saved=token_saved,
                                 restart_scheduled=restart_scheduled)

    async def _restart_after_token_update(self) -> None:
        '''Restart polling after the save response can reach the dashboard.'''
        await asyncio.sleep(0.5)
        try:
            self.application.stop_running()
        except RuntimeError:
            logger.warning('Telegram token saved; restart the process to apply it')

    def _telegram_ok(self, **extra):
        payload = dict(
            token_configured=bool(self.cfg.telegram.token),
            access_codes=len(self.cfg.telegram.access_codes),
            access_code_list=list(self.cfg.telegram.access_codes),
            admin_id=self.cfg.telegram.admin_id,
            admin_ids=list(self.cfg.telegram.admin_ids or
                           ([self.cfg.telegram.admin_id]
                            if self.cfg.telegram.admin_id is not None else [])),
            reply_to_message=self.cfg.telegram.reply_to_message,
            banlist_enabled=self.cfg.telegram.banlist_enabled,
            network=self.cfg.telegram.network.model_dump(),
        )
        payload.update(extra)
        return self._ok(**payload)

    async def system(self, request):
        port = (os.environ.get('PORT') or os.environ.get('SIRCHATALOT_HEALTH_PORT')
                or 'unset')
        return self._ok(
            port=port,
            host='0.0.0.0',
            storage='MongoDB Atlas',
            config_path=os.environ.get('SIRCHATALOT_CONFIG', './data/config.yaml'),
            uptime_seconds=int(time.time() - self.started_at),
            health='ok' if await self.db.ping() else 'degraded',
            python_min_version='3.10',
            dashboard_auth=False,   # direct access, no token
        )

    async def export(self, request):
        data = {
            'users': [dict(d) async for d in
                      self.db.collection('users').find({})],
            'chat_history': [dict(d) async for d in
                             self.db.collection('chat_history').find({})],
            'memories': [dict(d) async for d in
                         self.db.collection('memories').find({})],
            'files': [dict(d) async for d in
                      self.db.collection('files').find({})],
            'stats': [dict(d) async for d in
                      self.db.collection('stats').find({})],
        }
        return self._ok(data=data)

    async def reload(self, request):
        await self._rebuild_services()
        return await self.status(request)

    async def health(self, request):
        ok = await self.db.ping()
        return web.json_response({'status': 'ok' if ok else 'unavailable'},
                                 status=200 if ok else 503)

    async def index(self, request):
        try:
            text = Path(self.path).read_text(encoding='utf-8')
        except OSError:
            return web.Response(text='dashboard.html not found', status=404)
        return web.Response(text=text, content_type='text/html',
                            headers={'Cache-Control': 'no-store'})

    # ---- lifecycle / routing ----

    def _app(self) -> web.Application:
        app = web.Application()
        app.router.add_get('/', self.index)
        app.router.add_get('/dashboard.html', self.index)
        app.router.add_get('/health', self.health)

        def route(method, path, handler):
            async def wrapped(request):
                try:
                    return await handler(request)
                except Exception as exc:
                    logger.error('Dashboard %s %s failed (%s)', method, path,
                                 type(exc).__name__)
                    return self._fail('Request failed', 500)
            app.router.add_route(method, path, wrapped)

        for method, path, handler in [
            ('GET', '/api/status', self.status),
            ('GET', '/api/config', self.config),
            ('GET', '/api/users', self.users),
            ('GET', '/api/users/{uid}', self.user_detail),
            ('GET', '/api/users/{uid}/files/{filename}', self.user_file),
            ('POST', '/api/users/{uid}/message', self.user_message),
            ('DELETE', '/api/users/{uid}/history', self.user_delete_history),
            ('GET', '/api/users/{uid}/memories', self.user_memories),
            ('POST', '/api/users/{uid}/memories', self.user_memories),
            ('DELETE', '/api/users/{uid}/memories', self.user_memories),
            ('POST', '/api/users/{uid}/memories/{mid}', self.user_memories),
            ('DELETE', '/api/users/{uid}/memories/{mid}', self.user_memories),
            ('GET', '/api/chat', self.chat),
            ('POST', '/api/chat', self.chat),
            ('POST', '/api/chat/upload', self.chat_upload),
            ('POST', '/api/chat/{action}', self.chat_action),
            ('DELETE', '/api/chat', self.chat_clear),
            ('GET', '/api/models', self.models),
            ('POST', '/api/models/select', self.model_select),
            ('POST', '/api/models/credentials', self.model_credentials),
            ('POST', '/api/models/connect', self.model_connect),
            ('POST', '/api/models/test', self.model_test),
            ('GET', '/api/behaviour', self.behaviour),
            ('POST', '/api/behaviour', self.behaviour_save),
            ('GET', '/api/features', self.features),
            ('POST', '/api/features', self.features_save),
            ('GET', '/api/tools', self.tools),
            ('POST', '/api/tools', self.tools_save),
            ('GET', '/api/rag', self.rag),
            ('POST', '/api/rag/upload', self.rag_upload),
            ('DELETE', '/api/rag/file', self.rag_delete),
            ('POST', '/api/rag/search', self.rag_search),
            ('POST', '/api/rag/reindex', self.rag_reindex),
            ('GET', '/api/rag/config', self.rag_config),
            ('POST', '/api/rag/config', self.rag_config),
            ('GET', '/api/memory', self.memory),
            ('POST', '/api/memory', self.memory),
            ('DELETE', '/api/memory', self.memory_delete),
            ('GET', '/api/rate-limits', self.rate_limits),
            ('POST', '/api/rate-limits', self.rate_limits),
            ('GET', '/api/access', self.access),
            ('POST', '/api/access', self.access),
            ('GET', '/api/statistics', self.statistics),
            ('GET', '/api/logs', self.logs),
            ('GET', '/api/files', self.files),
            ('GET', '/api/persona', self.persona),
            ('POST', '/api/persona', self.persona),
            ('POST', '/api/persona/prompt-preview', self.persona_prompt_preview),
            ('GET', '/api/groups', self.groups),
            ('POST', '/api/groups', self.groups),
            ('GET', '/api/groups/{chat_id}', self.group_detail),
            ('POST', '/api/groups/{chat_id}', self.group_detail),
            ('POST', '/api/groups/{chat_id}/members/{user_id}', self.group_member_action),
            ('POST', '/api/groups/{chat_id}/messages/{message_id}', self.group_message_action),
            ('GET', '/api/commands', self.commands),
            ('POST', '/api/commands', self.commands),
            ('GET', '/api/commands/history', self.command_history),
            ('GET', '/api/commands/{name}', self.command_update),
            ('POST', '/api/commands/{name}', self.command_update),
            ('POST', '/api/commands/{name}/run', self.command_run),
            ('GET', '/api/invitations', self.invitations),
            ('GET', '/api/broadcasts', self.broadcasts),
            ('POST', '/api/broadcasts', self.broadcasts),
            ('GET', '/api/schedule', self.schedule),
            ('POST', '/api/schedule', self.schedule),
            ('DELETE', '/api/schedule/{id}', self.schedule_delete),
            ('POST', '/api/learning/run', self.learning_run),
            ('GET', '/api/learning/history', self.learning_history),
            ('POST', '/api/web-search', self.web_search),
            ('GET', '/api/web-search-history', self.web_search_history),
            ('GET', '/api/telegram', self.telegram),
            ('POST', '/api/telegram', self.telegram),
            ('GET', '/api/system', self.system),
            ('GET', '/api/export', self.export),
            ('POST', '/api/reload', self.reload),
        ]:
            route(method, path, handler)
        return app

    async def start(self) -> None:
        raw_port = (os.environ.get('PORT')
                    or os.environ.get('SIRCHATALOT_HEALTH_PORT') or '8090')
        try:
            port = int(raw_port)
        except ValueError:
            logger.warning('Invalid PORT, dashboard disabled')
            return
        self._runner = web.AppRunner(self._app(), access_log=None)
        try:
            await self._runner.setup()
            self._site = web.TCPSite(
                self._runner, os.environ.get('SIRCHATALOT_HEALTH_HOST', '0.0.0.0'),
                port)
            await self._site.start()
            logger.info('Dashboard + API + /health listening on 0.0.0.0:%s', port)
        except OSError:
            logger.warning('Could not bind dashboard port %s', port)
            await self.stop()

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
