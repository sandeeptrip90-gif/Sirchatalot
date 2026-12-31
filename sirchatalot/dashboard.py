'''
Lightweight same-port HTTP control center for SirChatalot.

Serves the single-file dashboard and a small JSON API from the same aiohttp
application as /health, on the same port as the Telegram process. Every endpoint
reuses the existing ChatManager / Database / FilesRAG / MemoryStore / registries;
no second AI engine or duplicated storage is created.

Access: the UI and API are intentionally open (no login). Bind the port
to a trusted network / private service; `/health` stays public by design.
'''

import base64
import binascii
import asyncio
import hashlib
import json
from collections import OrderedDict
from contextvars import ContextVar
from copy import deepcopy
from io import BytesIO
import mimetypes
import os
import random
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import aiohttp
from aiohttp import web

from sirchatalot import quick_replies as quick_mod
from sirchatalot import welcome as welcome_mod
from sirchatalot.broadcasts import (MEDIA_METHODS, BroadcastService,
                                    ScheduleService, new_schedule_id)
from sirchatalot.commands import (COMMAND_SPECS, CommandCenter,
                                  CommandContext)
from sirchatalot.db import (COMMON_USER, RAG_TOOL_GROUPS, WEB_TOOL_GROUPS,
                            Database, _parse_json_dict)
from sirchatalot.groups import (DEFAULT_GROUP_SETTINGS, GroupStore,
                                normalize_settings)
from sirchatalot.logging_setup import get_logger
from sirchatalot.multi_bot import PRIMARY_BOT_ID, BotManager, BotRuntime
from sirchatalot.persona import (DEFAULT_BEHAVIOUR, DEFAULT_LEARNING,
                                 DEFAULT_PERSONA, DEFAULT_PERSONAL,
                                 PersonaStore, compose_instruction_text)

logger = get_logger('dashboard')

ADMIN_CHAT_USER_ID = -999        # reserved: never a real Telegram user id (negative = test/dashboard)
OVERRIDES_KEY = 'dashboard_overrides'
# The exact plain-language instruction submitted in the Behaviour screen's
# "Describe your bot once" box. It used to live only in the browser's
# localStorage, so the textarea came back empty on any other browser/device
# (or after a cache clear) even though the generated settings were applied.
# Persisting it server-side makes the box always show the given prompt.
DESCRIBE_PROMPT_KEY = 'persona_describe_prompt'
DESCRIBE_PROMPT_UPDATED_KEY = 'persona_describe_prompt_updated'
DESCRIBE_PROMPT_MAX_CHARS = 20000
# Selected-bot cookie set by the switcher (see _current_bot_id below).
BOT_COOKIE = 'sc_bot'
# Active bot for the current request (set by the route wrapper from the
# X-Bot-Id header / ?bot_id= / sc_bot cookie). Dashboard db/cfg/application
# are properties resolving through this, so every existing handler runs
# against the selected bot's database and services.
_current_bot_id: ContextVar = ContextVar('sc_current_bot_id', default=None)
DEFAULT_DASHBOARD_PATH = Path(__file__).resolve().parent.parent / 'web' / 'dashboard.html'
LOG_PATH = './logs/sirchatalot.log'


@web.middleware
async def _gzip_middleware(request, handler):
    '''Gzip text/JSON dashboard responses (HTML page, /api payloads).

    The dashboard page (~480 KB) and hot JSON endpoints (/api/users
    ~126 KB, /api/persona ~112 KB) were served uncompressed on every
    load, costing seconds of transfer time and steady egress bandwidth
    on the India<->Render link. Already-prepared streaming responses
    (the NDJSON broadcast stream) and media/binary downloads are left
    untouched.'''
    response = await handler(request)
    try:
        if getattr(response, 'prepared', False):
            return response
        if 'gzip' not in (request.headers.get('Accept-Encoding')
                          or '').lower():
            return response
        if response.status in (204, 304) \
                or response.headers.get('Content-Encoding'):
            return response
        ctype = (response.content_type or '').lower()
        compressible = (
            ctype.startswith('text/')
            or ctype in ('application/json', 'application/javascript',
                         'application/xml', 'image/svg+xml')
            or ctype.endswith('+json') or ctype.endswith('+xml'))
        if not compressible:
            return response
        length = response.content_length
        if length is not None and length < 1024:
            return response
        from aiohttp.web_response import ContentCoding
        response.enable_compression(ContentCoding.gzip)
    except Exception:
        logger.debug('Could not gzip dashboard response', exc_info=True)
    return response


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


_MASTER_PROMPT_STOP_RE = re.compile(
    r'(?im)^\s*(company|private chat instructions|group chat instructions|'
    r'objection handling|keyword responses|fallback|behaviour|'
    r'personal chat|groups \(global defaults\)|runtime|learning|memory|'
    r'profit walkthrough|welcome message|goodbye message)\b[^:\n]*:')


def _extract_master_prompt(text: str) -> str:
    '''Pull the "Base persona:" section out of a Describe-your-bot prompt.

    The preview AI sometimes maps personality instructions only into
    styles/system_prompts and omits master_prompt, so "Base persona
    instructions" never changes. This deterministic fallback extracts the
    explicit base-persona section (up to the next top-level section such
    as Company:/Private chat instructions:) for use as master_prompt.'''
    match = re.search(
        r'(?im)^\s*(?:base\s+persona|persona\s+instructions|personality|'
        r'character(?:\s+instructions|\s+prompt)?|how\s+to\s+behave)'
        r'\s*:\s*(.*)$', text or '')
    if not match:
        return ''
    body = match.group(1) + '\n' + text[match.end():]
    stop = _MASTER_PROMPT_STOP_RE.search(body, len(match.group(1)) + 1)
    if stop:
        body = body[:stop.start()]
    return body.strip()[:12000]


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


def _message_reply(message: dict):
    '''Sanitized reply reference stored on a message, for the chat UI.'''
    from sirchatalot.chat_manager import clean_reply_to
    return clean_reply_to(message.get('reply_to'))


def _message_images(message: dict) -> list:
    '''Inline image data URLs stored in a message, for dashboard rendering.

    Only data: URLs are exposed (stored photos are downscaled JPEG data
    URIs); external image URLs are never passed through to the browser.
    '''
    content = message.get('content')
    if not isinstance(content, list):
        return []
    images = []
    for item in content:
        if not isinstance(item, dict) or item.get('type') != 'image_url':
            continue
        url = ((item.get('image_url') or {}).get('url') or '')
        if not isinstance(url, str):
            continue
        if url.startswith('data:image/'):
            images.append(url)
        elif url.startswith('s3://'):
            bucket, _, key = url[5:].partition('/')
            if bucket and key:
                images.append(
                    f"/api/storage/object?bucket={quote(bucket, safe='')}"
                    f"&key={quote(key, safe='/')}")
    return images


def _json_safe(value):
    if value is None or isinstance(value, str):
        return value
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


def _deep_diff(base, data):
    '''Minimal overlay that turns ``base`` into ``data``.

    Retained for compatibility; bot isolation means secondary bots no
    longer store diffs against the primary (see save_overrides).'''
    if isinstance(base, dict) and isinstance(data, dict):
        out = {}
        for key, value in data.items():
            if key not in base:
                out[key] = deepcopy(value)
            elif isinstance(base[key], dict) and isinstance(value, dict):
                diff = _deep_diff(base[key], value)
                if diff:
                    out[key] = diff
            elif base[key] != value:
                out[key] = deepcopy(value)
        return out
    return deepcopy(data)


async def save_overrides(db: Database, data: dict) -> None:
    '''Persist dashboard overrides for ONE bot.

    Bot isolation: a secondary bot stores its FULL own payload (never a
    diff against the primary, so primary edits can no longer propagate
    into it). The single shared exception is AI model connections
    (``models`` / ``default_model``): when present they are written to
    the PRIMARY bot's overrides document (single source of truth) and
    stripped from the secondary's own document, so every bot reads the
    same model connections while everything else stays separate.'''
    payload = deepcopy(data)
    parent = getattr(db, 'inherit_db', None)
    if parent is not None:
        shared = {key: payload.pop(key)
                  for key in ('models', 'default_model') if key in payload}
        if shared:
            read_raw = getattr(parent, '_read_raw_meta', None)
            parent_raw = (await read_raw(OVERRIDES_KEY)) if read_raw \
                else await parent.get_meta(OVERRIDES_KEY)
            parent_data = _parse_json_dict(parent_raw)
            await parent.set_meta(
                OVERRIDES_KEY,
                json.dumps({**parent_data, **shared}, default=_json_safe))
            # The secondary's merged read cache must not serve stale models.
            cache = getattr(db, '_meta_cache', None)
            if isinstance(cache, dict):
                cache.pop(OVERRIDES_KEY, None)
    await db.set_meta(OVERRIDES_KEY, json.dumps(payload, default=_json_safe))


async def persist_model_vision_off(db: Database, model_name: str) -> bool:
    '''Auto-disable vision for a dashboard-connected model whose server
    rejected image input at runtime (e.g. llama.cpp without --mmproj).

    Flips ``vision`` to false in the persisted overrides so the toggle
    stays OFF in the dashboard and on the next restart; only that one
    field of that one model changes. Returns True when a saved entry
    was actually flipped (models that live only in config.yaml have no
    override row — their spec is still disabled for this process).'''
    overrides = await load_overrides(db)
    models = overrides.get('models') or []
    changed = False
    for entry in models:
        if isinstance(entry, dict) and entry.get('name') == model_name \
                and entry.get('vision'):
            entry['vision'] = False
            changed = True
    if changed:
        overrides['models'] = models
        await save_overrides(db, overrides)
    return changed


async def apply_overrides(cfg, db: Database) -> None:
    '''Apply persisted dashboard settings before services are built at startup.'''
    overrides = await load_overrides(db)
    chat = overrides.get('chat') or {}
    for key in ('summarize_too_long', 'compact_threshold', 'keep_recent_messages',
                'moderation', 'image_size', 'end_user_id', 'max_session_length',
                'split_replies', 'max_reply_bubbles', 'split_min_chars',
                'show_activity_status'):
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
    # naturally creates only the enabled services. A "true" flag also
    # restores the default section when the env-only bootstrap config did
    # not carry it (e.g. web/files toggled on from the dashboard), so the
    # toggle still holds after a restart.
    features = overrides.get('features') or {}
    for name in ('files', 'memory', 'web', 'image_generation', 'audio'):
        if features.get(name) is False and getattr(cfg, name) is not None:
            setattr(cfg, name, None)
        elif features.get(name) is True and getattr(cfg, name) is None:
            from sirchatalot.config import default_feature_config
            default = default_feature_config(name)
            if default is not None:
                setattr(cfg, name, default)


class DashboardServer:
    # db/cfg/application resolve to the active bot's runtime (see
    # _active_runtime): the route wrapper sets _current_bot_id per request
    # from the bot cookie/header, so all existing handlers transparently
    # operate on the selected bot. Outside a request (startup, tests) they
    # fall back to the primary bot this server was constructed with.
    @property
    def db(self):
        runtime = self._active_runtime()
        return runtime.db if runtime is not None else self.__dict__['_primary_db']

    @db.setter
    def db(self, value):
        self.__dict__['_primary_db'] = value

    @property
    def cfg(self):
        runtime = self._active_runtime()
        return runtime.cfg if runtime is not None else self.__dict__['_primary_cfg']

    @cfg.setter
    def cfg(self, value):
        self.__dict__['_primary_cfg'] = value

    @property
    def application(self):
        runtime = self._active_runtime()
        return runtime.application if runtime is not None \
            else self.__dict__['_primary_application']

    @application.setter
    def application(self, value):
        self.__dict__['_primary_application'] = value

    def _active_runtime(self):
        bot_id = _current_bot_id.get()
        manager = self.__dict__.get('_bot_manager')
        if manager is not None and bot_id:
            return manager.runtimes.get(bot_id)
        return None

    def _cache_bot_key(self) -> str:
        '''Cache namespace for the request's active bot so short-lived
        response caches never leak data across bots.'''
        return str(_current_bot_id.get() or PRIMARY_BOT_ID)

    def _control_db(self):
        '''The primary/control database (platform users/bots registry) —
        never scoped to the selected bot.'''
        return self.__dict__.get('_primary_db')

    def __init__(self, db: Database, cfg, application, *,
                 path: str | None = None, setup_event=None, bot_manager=None):
        self.__dict__['_primary_db'] = db
        self.__dict__['_primary_cfg'] = cfg
        self.__dict__['_primary_application'] = application
        self._bot_manager = bot_manager or BotManager(db, cfg, application, db)
        if PRIMARY_BOT_ID not in self._bot_manager.runtimes:
            self._bot_manager.register_primary(cfg, db, application)
        self.setup_event = setup_event
        self.path = path or os.environ.get(
            'SIRCHATALOT_DASHBOARD_PATH', str(DEFAULT_DASHBOARD_PATH))
        self.started_at = time.time()
        self._runner = None
        self._site = None
        self._fallback_centers: dict = {}
        self._bot_username_cache: dict = {}
        self._ai_images: dict = {}
        # Short-lived uploads for broadcasts (in-memory, dropped after send).
        self._broadcast_media: dict = {}
        # Live group-membership sync (manual refresh + auto refresh on load).
        self._group_sync_lock = asyncio.Lock()
        self._group_sync_running = False
        self._group_sync_tasks: set = set()
        # InvokeAI (local image generation) discovery cache + HTTP client.
        self._invokeai_disc_cache: dict = {}
        self._invokeai_client = None
        self._invokeai_jobs: dict = {}
        # Short-TTL response caches for expensive list endpoints. These
        # rebuild from several Mongo collections on every call (~3s and a
        # cross-ocean round-trip each); the dashboard numbers only need
        # 30s freshness (same budget as /api/status counts).
        self._user_ids_cache: dict = {}
        self._stats_cache: dict = {}
        self._templates_cache: dict = {}
        self._status_cache: dict = {}
        # InvokeAI status (discovery + probe calls to the tunnel) and the
        # Settings live model-test are cached so frontend polling does not
        # re-download the OpenAPI spec / re-probe endpoints every tick.
        self._invokeai_status_cache: tuple | None = None
        self._model_test_cache: dict = {}
        # Bounded LRU cache for campaign/generated images (raw + resized
        # thumbnails) so the saved-campaigns grid doesn't re-fetch from
        # InvokeAI or re-decode base64 uploads on every page load.
        self._image_cache: OrderedDict = OrderedDict()
        self._image_cache_bytes = 0
        # Campaign Studio background pipelines (one task per campaign).
        self._campaign_tasks: set = set()
        self._campaign_running: set = set()
        # pristine sections, used to re-enable features toggled off at runtime
        self._base_cfg = cfg.model_copy(deep=True)
        # Payment Screenshot generator: lazy Playwright engine + batch task state.
        self._pay_service = None
        self._payment_task = None
        self._payment_running = False
        self._payment_active_mode = ''
        self._payment_sent = 0
        self._payment_errors = 0
        self._payment_last_sent = ''
        self._payment_last_error = ''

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
        scope = self._cache_bot_key()
        fallback = self._fallback_centers.get(scope)
        if fallback is None or fallback.db is not self.db or fallback.cfg is not self.cfg:
            fallback = CommandCenter(
                self.cfg, self.db, PersonaStore(self.db), GroupStore(self.db),
                services=services)
            self._fallback_centers[scope] = fallback
        return fallback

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
        services = self._services()
        engine = None
        web_search = getattr(services, 'web_search', None) if services else None
        if services is not None and getattr(services, 'registry', None) is not None:
            from sirchatalot.model_registry import summary_engine
            engine = summary_engine(services.registry)
        try:
            templates_coll = self.db.collection(self.BROADCAST_TEMPLATES)
        except Exception:
            templates_coll = None
        return ScheduleService(
            self.db, self._group_store(),
            getattr(self.application, 'bot', None),
            admin_id=self.cfg.telegram.admin_id,
            engine=engine, web_search=web_search,
            templates_coll=templates_coll)

    async def _refresh_menu(self):
        '''Keep Telegram's command menu in sync with enable/disable changes.'''
        try:
            from sirchatalot.app import set_command_menu
            bot = getattr(self.application, 'bot', None)
            if bot is not None:
                await set_command_menu(bot, self.cfg, self.db)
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

    @staticmethod
    async def _collect(cursor) -> list:
        return [doc async for doc in cursor]

    async def _user_ids(self) -> set[str]:
        # Cached for 30s: this fans out to four collections and backs the
        # users/status/statistics endpoints, but the identity set changes
        # slowly. (The users payload itself is NOT cached, so per-user
        # fields like can_dm stay fresh.)
        scope = self._cache_bot_key()
        cached = self._user_ids_cache.get(scope)
        if cached is not None and time.monotonic() - cached[0] < 30:
            return set(cached[1])
        # Identity sources only: a profile, a chat history, a memory, or
        # a recorded group membership/ownership. The stats collection is
        # deliberately NOT a source — it is a counter, not evidence of a
        # real Telegram identity, and a stats-only id (e.g. left behind
        # by a dashboard/API test call) would otherwise inflate every
        # audience number with a phantom user.
        async def _group_member_ids() -> set[str]:
            found: set[str] = set()
            try:
                async for doc in self.db.collection('groups').find(
                        {}, {'member_ids': 1, 'owner_ids': 1,
                             'whitelist_ids': 1}):
                    for field in ('member_ids', 'owner_ids',
                                  'whitelist_ids'):
                        for mid in doc.get(field) or []:
                            found.add(str(mid))
            except Exception:
                logger.debug('Could not collect group member ids',
                             exc_info=True)
            return found

        # Everyone the bot has ever seen in a group (member_ids, plus the
        # owner/whitelist ids recorded on group docs) also belongs in
        # the Audience list, even if they never opened a private chat.
        # All four sources run in parallel (was sequential after gather).
        parts = await asyncio.gather(
            self._ids_from('users'), self._ids_from('chat_history'),
            self._ids_from('memories', 'user_id'), _group_member_ids())
        ids = set().union(*parts)
        # Filter to positive numeric IDs only (real Telegram users)
        result = {i for i in ids if i.isdigit() and int(i) > 0}
        self._user_ids_cache[scope] = (time.monotonic(), set(result))
        return result

    async def _overrides_update(self, **changes):
        data = await load_overrides(self.db)
        data.update(changes)
        await save_overrides(self.db, data)

    async def _rebuild_services(self):
        from sirchatalot.app import (build_services, ingest_common_files,
                                     reindex_if_embeddings_changed,
                                     set_command_menu)
        services = build_services(self.cfg, self.db)
        self.application.bot_data['services'] = services
        try:
            await set_command_menu(self.application.bot, self.cfg, self.db)
        except Exception:
            logger.warning('Could not refresh the Telegram command menu')
        await reindex_if_embeddings_changed(services)
        await ingest_common_files(services)
        return services

    async def _propagate_models_to_all_bots(self) -> int:
        '''Multi-bot model sync: a model link/default updated under ANY
        bot account (primary or secondary) is shared (single source of
        truth in the primary overrides — see save_overrides), so push
        the active bot's model list/default into every other RUNNING
        bot's live config + registry immediately. Without this the other
        bots kept serving their stale in-memory registry until restart
        even though the persisted link was already shared. Bots that
        are stopped pick the shared link up on their next start via
        apply_overrides. Returns how many other bots were synced.'''
        manager = self.__dict__.get('_bot_manager')
        if manager is None:
            return 0
        source_cfg = self.cfg
        synced = 0
        for runtime in list(getattr(manager, 'runtimes', {}).values()):
            other_cfg = getattr(runtime, 'cfg', None)
            if other_cfg is None or other_cfg is source_cfg:
                continue
            try:
                other_cfg.models = [m.model_copy(deep=True)
                                    for m in source_cfg.models]
                other_cfg.default_model = source_cfg.default_model
                other_cfg.fallback_chain = list(source_cfg.fallback_chain or [])
                if other_cfg.files is not None and source_cfg.files is not None:
                    other_cfg.files.embeddings.api_key = \
                        source_cfg.files.embeddings.api_key
                application = getattr(runtime, 'application', None)
                if application is not None:
                    from sirchatalot.app import build_services
                    application.bot_data['services'] = build_services(
                        other_cfg, runtime.db)
                synced += 1
            except Exception:
                logger.warning('Could not propagate model update to bot %s',
                               getattr(runtime, 'bot_id', '?'), exc_info=True)
        return synced

    async def _ingest(self, owner, filename: str, data: bytes,
                      content_type: str | None = None) -> dict:
        from sirchatalot.tg.handlers import sanitize_filename
        services = self._services()
        if services is None or services.files_rag is None:
            raise RuntimeError('RAG is not enabled')
        filename = sanitize_filename(filename)
        # Re-uploading a corrected text (same filename) must replace the
        # stored original too, otherwise a later reindex restores the old text.
        blob_id = await self.db.put_document(str(owner), filename, data,
                                             content_type=content_type, source='dashboard',
                                             replace=True)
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
        try:
            blob_text = str(blob_id or '')
            if blob_text.startswith('s3:'):
                _bucket, _, _key = blob_text[3:].partition('/')
                location = {'storage': 'filebase', 'bucket': _bucket, 'key': _key}
            else:
                location = {'storage': 'mongodb', 'place': 'gridfs',
                            'owner': str(owner), 'filename': filename}
            await self.db.record_media(
                user_id=int(owner) if str(owner).lstrip('-').isdigit() else 0,
                file_type='document', file_size=len(data), filename=filename,
                content_type=content_type or '', location=location)
        except Exception:
            logger.warning('Could not record ingested media index entry', exc_info=True)
        return {'filename': filename, 'owner': str(owner), 'summary': summary}

    @staticmethod
    def _decode_data(value: str) -> bytes:
        raw = str(value or '').strip()
        if raw.startswith('data:') and ',' in raw:
            raw = raw.split(',', 1)[1]
        raw = ''.join(raw.split())
        if not raw:
            raise RuntimeError('Invalid file data')
        try:
            return base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError):
            pass
        try:
            padded = raw + '=' * (-len(raw) % 4)
            return base64.urlsafe_b64decode(padded)
        except Exception:
            raise RuntimeError('Invalid file data')

    @staticmethod
    def _data_url_content_type(value: str) -> str:
        '''Content type carried by a data: URL ('' when not a data URL).'''
        raw = str(value or '').strip()
        if not raw.startswith('data:') or ',' not in raw:
            return ''
        head = raw[5:].split(',', 1)[0]
        if ';' in head:
            head = head.split(';', 1)[0]
        head = head.strip().lower()
        return head if '/' in head else ''

    # ---- status / config ----

    # Dashboard status counters are cached for 30s per bot: the endpoint
    # runs several collection scans + a ping, and the UI polls it often.
    # On a cross-ocean DB link (Oregon -> Mumbai) each uncached call
    # cost seconds; counts are display-only, so 30s staleness is fine.

    async def status(self, request):
        from sirchatalot.app import bot_commands
        now = time.monotonic()
        scope = self._cache_bot_key()
        cached = self._status_cache.get(scope)
        if cached is not None and now - cached[0] < 30.0:
            counts = cached[1]
            healthy = cached[2]
        else:
            ids, documents, chunks, memories, conversations, healthy = \
                await asyncio.gather(
                    self._user_ids(),
                    self.db.collection('files').count_documents({}),
                    self.db.count_chunks(),
                    self.db.collection('memories').count_documents({}),
                    self.db.collection('chat_history').count_documents({}),
                    self.db.ping(),
                )
            counts = {
                'users': len(ids),
                'documents': documents,
                'chunks': chunks,
                'memories': memories,
                'conversations': conversations,
            }
            self._status_cache[scope] = (now, counts, healthy)
        model = (await self._services().registry.spec_for_user(ADMIN_CHAT_USER_ID)).name \
            if self._services() else self.cfg.default_model
        return self._ok(
            bot_online=True,
            users=counts['users'],
            documents=counts['documents'],
            chunks=counts['chunks'],
            memories=counts['memories'],
            conversations=counts['conversations'],
            model=model,
            default_model=self.cfg.default_model,
            storage='MongoDB Atlas (GridFS for originals)',
            health='ok' if healthy else 'degraded',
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
        uids = sorted(await self._user_ids(), key=lambda x: int(x))
        ids = [int(u) for u in uids]
        # Batched reads (one query per collection) instead of 3-4 queries
        # per user — the Audience page is the dashboard's hottest list.
        profiles, histories, stats_by_id, file_counts = {}, {}, {}, {}
        if ids:
            profile_docs, history_docs, stat_docs, file_docs = \
                await asyncio.gather(
                    self._collect(self.db.collection('users').find(
                        {'_id': {'$in': ids}})),
                    self._collect(self.db.collection('chat_history').find(
                        {'_id': {'$in': ids}}, {'_id': 1, 'updated_at': 1})),
                    self._collect(self.db.collection('stats').find(
                        {'_id': {'$in': ids}})),
                    self._collect(self.db.collection('files').find(
                        {'owner': {'$in': [str(i) for i in ids]}},
                        {'owner': 1})))
            for doc in profile_docs:
                try:
                    profiles[int(doc.get('_id'))] = doc
                except (TypeError, ValueError):
                    continue
            for doc in history_docs:
                try:
                    histories[int(doc.get('_id'))] = doc
                except (TypeError, ValueError):
                    continue
            for doc in stat_docs:
                try:
                    stats_by_id[int(doc.get('_id'))] = doc
                except (TypeError, ValueError):
                    continue
            for doc in file_docs:
                owner = str(doc.get('owner') or '')
                file_counts[owner] = file_counts.get(owner, 0) + 1
        from sirchatalot import leads as leads_mod
        try:
            lead_cfg = await leads_mod.get_config(self.db)
        except Exception:
            lead_cfg = leads_mod.DEFAULT_CONFIG
        result = []
        for uid, iid in zip(uids, ids):
            profile = profiles.get(iid)
            name = (profile or {}).get('full_name') or f'User {uid}'
            if search and search not in name.lower() and search not in uid:
                continue
            updated = (histories.get(iid) or {}).get('updated_at')
            _profile = profile or {}
            _seen = bool(_profile.get('private_seen_at')
                         or _profile.get('private_welcome_at'))
            _messages = int((stats_by_id.get(iid) or {}).get(
                'messages_sent', 0) or 0)
            result.append({
                'id': uid, 'name': name,
                'username': (profile or {}).get('username'),
                'model': (profile or {}).get('selected_model'),
                'messages': (stats_by_id.get(iid) or {}).get('messages_sent', 0),
                'last_activity': _json_safe(updated) if updated else None,
                'files': file_counts.get(str(iid), 0),
                # True only when this user has ever opened a private chat
                # with the bot (private history / seen stamp / welcome
                # stamp) — group-only users cannot receive DMs. The
                # dashboard badges them "Group only" so the distinction
                # is visible instead of surprising at broadcast time.
                # Blocked users (Forbidden on a past broadcast) are not
                # real recipients any more: can_dm=false keeps them out
                # of the broadcast pickers entirely.
                'can_dm': bool(
                    ((profile or {}).get('private_seen_at')
                     or (profile or {}).get('private_welcome_at')
                     or iid in histories)
                    and not (profile or {}).get('bot_blocked_at')),
                # Stricter recipient gate for pickers: the user actually
                # opened a private chat / pressed Start (seen/welcome
                # stamp) or has real bot replies (messages_sent > 0).
                # A lone history doc (e.g. created by a dashboard DM
                # attempt) is not enough to call someone bot-started.
                'bot_started': bool(
                    _seen or _messages > 0),
                'lead': leads_mod.snapshot(
                    (profile or {}).get('lead'), lead_cfg),
                # Telegram-style unread ("user has a query, please check"):
                # bumped on every incoming private message, cleared when
                # the admin opens/replies to that user in Audience.
                'unread_count': int((profile or {}).get(
                    'admin_unread_count') or 0),
                'has_query': bool(int((profile or {}).get(
                    'admin_unread_count') or 0)),
                'last_query_preview': (profile or {}).get(
                    'last_query_preview') or '',
                'last_user_message_at': _json_safe(
                    (profile or {}).get('last_user_message_at')),
                'admin_seen_at': _json_safe(
                    (profile or {}).get('admin_seen_at')),
            })
        return self._ok(users=result)

    async def user_detail(self, request):
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        profile = await self.db.collection('users').find_one({'_id': int(uid)})
        # Opening this user's chat in Audience = the admin has SEEN their
        # query (Telegram semantics): clear the red dot/unread counter.
        cleared = await self.db.mark_user_admin_seen(int(uid))
        history = await self._full_history(int(uid))
        return self._ok(
            user={
                'id': uid,
                'name': (profile or {}).get('full_name') or f'User {uid}',
                'username': (profile or {}).get('username'),
                'model': (profile or {}).get('selected_model'),
                'style': (profile or {}).get('style_name'),
                'unread_count': 0,
                'unread_cleared': cleared,
                'has_query': False,
                'last_query_preview': (profile or {}).get(
                    'last_query_preview') or '',
                'last_user_message_at': _json_safe(
                    (profile or {}).get('last_user_message_at')),
                'stats': await self.db.get_stats(int(uid)),
                'memories': await self.db.list_memories(int(uid)),
                'files': await self.db.list_files(uid),
            },
            messages=[{'role': m.get('role'), 'text': _message_text(m),
                       'images': _message_images(m), 'ts': m.get('ts'),
                       'reply_to': _message_reply(m),
                       'tool_calls': bool(m.get('tool_calls'))} for m in history],
        )

    async def audience_attention(self, request):
        '''Cheap poller endpoint: how many users are waiting with an
        unread query (sidebar Audience badge + red dots + sound).'''
        docs = await self.db.list_users_needing_attention()
        users = [{
            'id': str(doc.get('_id')),
            'name': doc.get('full_name') or f"User {doc.get('_id')}",
            'username': doc.get('username'),
            'unread_count': int(doc.get('admin_unread_count') or 0),
            'preview': doc.get('last_query_preview') or '',
            'last_user_message_at': _json_safe(
                doc.get('last_user_message_at')),
        } for doc in docs]
        return self._ok(
            waiting_users=len(users),
            unread_messages=sum(u['unread_count'] for u in users),
            users=users)

    async def user_seen(self, request):
        '''Mark one user's queries seen without opening the full chat.'''
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        cleared = await self.db.mark_user_admin_seen(int(uid))
        return self._ok(seen=True, cleared=cleared)

    @staticmethod
    def _toggles_from_disabled(disabled) -> dict:
        return {'rag': not bool(RAG_TOOL_GROUPS & disabled),
                'web': 'web_search' not in disabled}

    async def user_tool_toggles(self, request):
        '''RAG/Web toggles for one Telegram user (Audience chat window).

        Reads/writes that user's disabled_tools — the same set the Telegram
        /tools command manages — plus the shared new-user defaults.
        '''
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        user_id = int(uid)

        async def _state() -> dict:
            user = self._toggles_from_disabled(
                await self.db.get_disabled_tools(user_id))
            profile = await self.db.collection('users').find_one(
                {'_id': user_id}, {'behaviour_enabled': 1})
            user['behaviour'] = bool(
                (profile or {}).get('behaviour_enabled', True))
            return {'user_id': user_id, 'user': user,
                    'new_user': self._toggles_from_disabled(
                        await self.db.new_user_disabled_tools())}

        if request.method == 'GET':
            return self._ok(**await _state())
        body = await self._json(request)
        key = str(body.get('key') or '').strip()
        if key not in ('rag', 'web', 'behaviour'):
            return self._fail('key (rag/web/behaviour) is required')
        enabled = bool(body.get('enabled'))
        if key == 'behaviour':
            await self.db.collection('users').update_one(
                {'_id': user_id},
                {'$set': {'behaviour_enabled': enabled}}, upsert=True)
            return self._ok(**await _state())
        disabled = await self.db.get_disabled_tools(user_id)
        groups = RAG_TOOL_GROUPS if key == 'rag' else WEB_TOOL_GROUPS
        disabled = (disabled - groups) if enabled else (disabled | groups)
        await self.db.set_disabled_tools(user_id, disabled)
        return self._ok(**await _state())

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
        history.append({'role': 'assistant', 'content': record,
                        'ts': datetime.now(timezone.utc).isoformat()})
        await self.db.save_history(int(uid), history)
        await self.db.add_stats(int(uid), messages_sent=1)
        # Admin replied to this user from the dashboard: their query is
        # handled, so the Audience red dot clears.
        await self.db.mark_user_admin_seen(int(uid))
        return self._ok(sent=True, filename=filename if isinstance(attachment, dict) else None)

    async def user_delete(self, request):
        '''Delete a user entirely: profile, history, memories and files.'''
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        user_id = int(uid)
        await self.db.collection('users').delete_one({'_id': user_id})
        await self.db.collection('stats').delete_one({'_id': user_id})
        await self.db.delete_history(user_id)
        await self.db.clear_memories(user_id)
        services = self._services()
        if services is not None and getattr(services, 'files_rag', None) is not None:
            for entry in await self.db.list_files(str(user_id)):
                try:
                    await services.files_rag.remove_file(
                        str(user_id), entry['filename'])
                except Exception:
                    logger.debug('Could not remove file while deleting user',
                                 exc_info=True)
        return self._ok(deleted=True)

    async def user_delete_history(self, request):
        uid = request.match_info['uid']
        if not uid.isdigit() or int(uid) <= 0:
            return self._fail('Invalid user id')
        deleted = await self.db.delete_history(int(uid))
        await self.db.mark_user_admin_seen(int(uid))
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

    async def _full_history(self, user_id, scope=None) -> list:
        '''Current history plus the verbatim archive of compacted messages,
        so the dashboard shows the full conversation even after compaction
        folded older turns into the rolling summary for the model.'''
        current = await self.db.get_history(user_id, scope) or []
        archived = await self.db.get_archived_history(user_id, scope)
        return archived + current if archived else current

    # ---- admin chat ----

    async def chat(self, request):
        uid = ADMIN_CHAT_USER_ID
        if request.method == 'GET':
            uid_raw = request.query.get('user_id')
            if uid_raw and uid_raw.isdigit():
                uid = int(uid_raw)
            sid = str(request.query.get('session') or 'main')
            scope = self._session_scope(sid) if uid == ADMIN_CHAT_USER_ID else None
            if uid == ADMIN_CHAT_USER_ID and sid != 'main' \
                    and not await self._session_doc(sid):
                return self._fail('Session not found', 404)
            history = await self._full_history(uid, scope)
            return self._ok(
                user_id=uid, session_id=sid,
                messages=[{'role': m.get('role'), 'text': _message_text(m),
                           'images': _message_images(m), 'ts': m.get('ts'),
                           'reply_to': _message_reply(m),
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
        sid = str(body.get('session_id') or request.query.get('session') or 'main')
        scope = self._session_scope(sid) if uid == ADMIN_CHAT_USER_ID else None
        if uid == ADMIN_CHAT_USER_ID and sid != 'main' \
                and not await self._session_doc(sid):
            return self._fail('Session not found', 404)
        if uid == ADMIN_CHAT_USER_ID:
            disabled_tools, rag_grounded, behaviour_enabled = \
                await self._session_turn_tools(sid)
        else:
            disabled_tools, rag_grounded, behaviour_enabled = None, False, None
        try:
            from sirchatalot.chat_manager import clean_reply_to
            outcome = await services.chat.process_text(
                uid, message, scope=scope, disabled_tools=disabled_tools,
                rag_grounded=rag_grounded, behaviour_enabled=behaviour_enabled,
                reply_to=clean_reply_to(body.get('reply_to')))
        except Exception:
            logger.exception('Dashboard chat failed')
            return self._fail('Chat request failed', 500)
        if outcome is None:
            return self._fail('The assistant could not answer', 502)
        if uid == ADMIN_CHAT_USER_ID:
            count = None
            if outcome.messages:
                count = sum(1 for m in outcome.messages
                            if m.get('role') in ('user', 'assistant'))
            await self._touch_session(sid, first_text=message,
                                      message_count=count)
        return self._ok(text=outcome.text, media=len(outcome.media or []),
                        session_id=sid,
                        approvals=list(getattr(
                            outcome, 'pending_approvals', None) or []))

    async def chat_action(self, request):
        services = self._services()
        action = request.match_info.get('action')
        if services is None:
            return self._fail('Services are not ready', 503)
        body = await self._json(request)
        sid = str(body.get('session_id') or request.query.get('session') or 'main')
        scope = self._session_scope(sid)
        if sid != 'main' and not await self._session_doc(sid):
            return self._fail('Session not found', 404)
        if action == 'retry':
            turn_disabled, turn_grounded, turn_behaviour = \
                await self._session_turn_tools(sid)
            outcome = await services.chat.retry(
                ADMIN_CHAT_USER_ID, scope=scope,
                disabled_tools=turn_disabled, rag_grounded=turn_grounded,
                behaviour_enabled=turn_behaviour)
            await self._touch_session(
                sid, message_count=await self._session_message_count(sid))
            return self._ok(text=outcome.text if outcome else '',
                            found=outcome is not None)
        if action == 'undo':
            undone = await services.chat.undo(ADMIN_CHAT_USER_ID, scope=scope)
            if undone:
                await self._touch_session(
                    sid, message_count=await self._session_message_count(sid))
            return self._ok(undone=undone)
        return self._fail('Unknown action')

    async def chat_clear(self, request):
        services = self._services()
        if services is None:
            return self._fail('Services are not ready', 503)
        sid = str(request.query.get('session') or 'main')
        if sid != 'main' and not await self._session_doc(sid):
            return self._fail('Session not found', 404)
        deleted = await services.chat.delete_chat(
            ADMIN_CHAT_USER_ID, scope=self._session_scope(sid))
        await self._touch_session(sid, message_count=0)
        return self._ok(deleted=deleted)

    # ---- dashboard chat sessions (ChatGPT-style threads) ----
    # Each session is a fully separate conversation memory: its history and
    # compaction archive live under the ``session:<id>`` history scope, so
    # templates, research and experiments never bleed into one another.
    # The legacy main chat keeps the unscoped history (scope=None).

    CHAT_SESSIONS = 'chat_sessions'
    MAIN_SESSION_ID = 'main'

    @staticmethod
    def _session_scope(session_id) -> str | None:
        sid = str(session_id or 'main')
        return None if sid == 'main' else f'session:{sid}'

    async def _ensure_main_session(self) -> dict:
        coll = self.db.collection(self.CHAT_SESSIONS)
        doc = await coll.find_one({'_id': self.MAIN_SESSION_ID})
        if doc:
            if 'rag_enabled' not in doc or 'web_enabled' not in doc \
                    or 'behaviour_enabled' not in doc:
                # Migrate legacy behaviour: seed from the admin user's
                # existing per-user tool disables (old /tools toggles).
                # Bot Behaviour starts OFF in AI Studio unless the
                # operator explicitly enables it for this chat.
                disabled = await self.db.get_disabled_tools(ADMIN_CHAT_USER_ID)
                fields = {
                    'rag_enabled': not bool(RAG_TOOL_GROUPS & disabled),
                    'web_enabled': 'web_search' not in disabled,
                    'behaviour_enabled': bool(doc.get('behaviour_enabled', False)),
                }
                await coll.update_one(
                    {'_id': self.MAIN_SESSION_ID}, {'$set': fields})
                doc.update(fields)
            return doc
        now = datetime.now(timezone.utc)
        history = await self.db.get_history(ADMIN_CHAT_USER_ID) or []
        disabled = await self.db.get_disabled_tools(ADMIN_CHAT_USER_ID)
        doc = {'_id': self.MAIN_SESSION_ID, 'owner_id': ADMIN_CHAT_USER_ID,
               'title': 'Main chat', 'is_default': True, 'template': 'blank',
               'created_at': now, 'updated_at': now,
               'rag_enabled': not bool(RAG_TOOL_GROUPS & disabled),
               'web_enabled': 'web_search' not in disabled,
               'behaviour_enabled': False,
               'message_count': sum(
                   1 for m in history
                   if m.get('role') in ('user', 'assistant'))}
        await coll.insert_one(doc)
        return doc

    async def _session_doc(self, session_id) -> dict | None:
        sid = str(session_id or 'main')
        if sid == 'main':
            return await self._ensure_main_session()
        return await self.db.collection(self.CHAT_SESSIONS).find_one(
            {'_id': sid, 'owner_id': ADMIN_CHAT_USER_ID})

    @staticmethod
    def _session_view(doc: dict) -> dict:
        return {'id': doc['_id'], 'title': doc.get('title') or 'New chat',
                'is_default': bool(doc.get('is_default')),
                'template': doc.get('template') or 'blank',
                'rag': bool(doc.get('rag_enabled', True)),
                'web': bool(doc.get('web_enabled', True)),
                'behaviour': bool(doc.get('behaviour_enabled', False)),
                'message_count': int(doc.get('message_count') or 0),
                'created_at': _json_safe(doc.get('created_at')),
                'updated_at': _json_safe(doc.get('updated_at'))}

    async def _list_sessions(self) -> list:
        await self._ensure_main_session()
        docs = [doc async for doc in self.db.collection(
            self.CHAT_SESSIONS).find(
                {'owner_id': ADMIN_CHAT_USER_ID}).sort('updated_at', -1)]
        return [self._session_view(doc) for doc in docs]

    async def _touch_session(self, session_id, first_text: str = '',
                               message_count: int | None = None) -> None:
        sid = str(session_id or 'main')
        doc = await self._session_doc(sid)
        if not doc:
            return
        fields: dict = {'updated_at': datetime.now(timezone.utc)}
        if message_count is not None:
            fields['message_count'] = int(message_count)
        title = str(doc.get('title') or '')
        if first_text and title in ('', 'New chat') and (
                int(doc.get('message_count') or 0) == 0):
            clean = ' '.join(str(first_text).split())[:48]
            if clean:
                fields['title'] = clean
        await self.db.collection(self.CHAT_SESSIONS).update_one(
            {'_id': sid}, {'$set': fields})

    async def _session_message_count(self, session_id) -> int:
        history = await self.db.get_history(
            ADMIN_CHAT_USER_ID, self._session_scope(session_id)) or []
        return sum(1 for m in history
                   if m.get('role') in ('user', 'assistant'))

    async def chat_sessions(self, request):
        if request.method == 'GET':
            return self._ok(sessions=await self._list_sessions())
        body = await self._json(request)
        template = str(body.get('template') or 'blank').strip()[:32] or 'blank'
        template_titles = {'prompt': 'Prompt template',
                           'research': 'Research'}
        title = (str(body.get('title') or '').strip()[:80]
                 or template_titles.get(template, 'New chat'))
        coll = self.db.collection(self.CHAT_SESSIONS)
        sid = secrets.token_hex(6)
        while await coll.find_one({'_id': sid}):
            sid = secrets.token_hex(6)
        now = datetime.now(timezone.utc)
        doc = {'_id': sid, 'owner_id': ADMIN_CHAT_USER_ID, 'title': title,
               'is_default': False, 'template': template,
               'rag_enabled': True, 'web_enabled': True,
               'behaviour_enabled': False,
               'created_at': now, 'updated_at': now, 'message_count': 0}
        await coll.insert_one(doc)
        return self._ok(session=self._session_view(doc))

    async def chat_session_rename(self, request):
        sid = request.match_info['sid']
        if not await self._session_doc(sid):
            return self._fail('Session not found', 404)
        body = await self._json(request)
        title = str(body.get('title') or '').strip()[:80]
        if not title:
            return self._fail('Title is required')
        await self.db.collection(self.CHAT_SESSIONS).update_one(
            {'_id': str(sid)}, {'$set': {'title': title}})
        doc = await self._session_doc(sid)
        return self._ok(session=self._session_view(doc))

    async def chat_session_delete(self, request):
        sid = str(request.match_info['sid'])
        if not await self._session_doc(sid):
            return self._fail('Session not found', 404)
        services = self._services()
        if services is None or services.chat is None:
            return self._fail('Services are not ready', 503)
        await services.chat.delete_chat(
            ADMIN_CHAT_USER_ID, scope=self._session_scope(sid))
        await self.db.collection(self.CHAT_SESSIONS).delete_one({'_id': sid})
        return self._ok(deleted=sid, sessions=await self._list_sessions())

    # ---- RAG / Web tool toggles (per chat session, new-user defaults) ----

    @staticmethod
    def _disabled_for_toggles(rag: bool, web: bool) -> set[str]:
        disabled: set[str] = set()
        if not rag:
            disabled |= RAG_TOOL_GROUPS
        if not web:
            disabled |= WEB_TOOL_GROUPS
        return disabled

    async def _session_disabled_tools(self, session_id) -> set[str]:
        doc = await self._session_doc(session_id)
        if not doc:
            return set()
        return self._disabled_for_toggles(
            bool(doc.get('rag_enabled', True)),
            bool(doc.get('web_enabled', True)))

    async def _session_turn_tools(self, session_id) -> tuple[set[str], bool, bool]:
        '''(disabled tools, rag_grounded, behaviour_enabled) for one turn.

        With the session's RAG toggle ON the turn is RAG-grounded: the
        backend pre-retrieves source chunks and web search stays out of
        that turn, so answers come from the documents only until the
        operator toggles RAG off. Bot Behaviour (master prompt and all
        configured settings) applies to this chat only when its own
        per-session toggle is ON — it never leaks into other chats.
        '''
        doc = await self._session_doc(session_id)
        rag_on = bool(doc.get('rag_enabled', True)) if doc else True
        behaviour_on = bool(doc.get('behaviour_enabled', False)) if doc else False
        disabled = await self._session_disabled_tools(session_id)
        if rag_on:
            disabled = set(disabled) | WEB_TOOL_GROUPS
        return disabled, rag_on, behaviour_on

    async def _tool_toggle_state(self, sid: str) -> dict:
        doc = await self._session_doc(sid)
        session = {'rag': bool(doc.get('rag_enabled', True)) if doc else True,
                   'web': bool(doc.get('web_enabled', True)) if doc else True,
                   'behaviour': bool(doc.get('behaviour_enabled', False))
                   if doc else False}
        new_user = {'rag': True, 'web': False}
        try:
            raw = await self.db.get_meta('new_user_tool_defaults')
            data = json.loads(raw) if raw else {}
            if isinstance(data, dict):
                new_user = {'rag': bool(data.get('rag', True)),
                            'web': bool(data.get('web', False))}
        except (TypeError, ValueError):
            pass
        return {'session_id': sid, 'session': session,
                'new_user': new_user, 'effective': dict(session)}

    async def chat_tool_toggles(self, request):
        if request.method == 'GET':
            sid = str(request.query.get('session') or 'main')
            if sid != 'main' and not await self._session_doc(sid):
                return self._fail('Session not found', 404)
            return self._ok(**await self._tool_toggle_state(sid))
        body = await self._json(request)
        scope = str(body.get('scope') or '').strip()
        key = str(body.get('key') or '').strip()
        if scope not in ('session', 'new_user') \
                or key not in ('rag', 'web', 'behaviour'):
            return self._fail('scope and key (rag/web/behaviour) are required')
        if key == 'behaviour' and scope != 'session':
            return self._fail('Bot Behaviour toggle is per chat session only')
        enabled = bool(body.get('enabled'))
        sid = str(body.get('session_id') or 'main')
        if scope == 'session':
            if not await self._session_doc(sid):
                return self._fail('Session not found', 404)
            await self.db.collection(self.CHAT_SESSIONS).update_one(
                {'_id': sid}, {'$set': {f'{key}_enabled': enabled}})
        else:  # new_user defaults for brand-new Telegram users
            defaults = {'rag': True, 'web': False}
            try:
                current = json.loads(
                    await self.db.get_meta('new_user_tool_defaults') or '{}')
                if isinstance(current, dict):
                    defaults.update({k: bool(current.get(k, v))
                                     for k, v in defaults.items()})
            except (TypeError, ValueError):
                pass
            defaults[key] = enabled
            await self.db.set_meta(
                'new_user_tool_defaults', json.dumps(defaults))
        return self._ok(**await self._tool_toggle_state(sid))

    # ---- InvokeAI local image generation (dynamic discovery) ----
    # No endpoints or credentials are hardcoded: the server URL is
    # configurable in the Images settings, the API surface is discovered
    # from the server's own OpenAPI document, and generation runs through
    # a txt2img workflow template taken from the server itself.

    INVOKEAI_DEFAULT_URL = 'http://127.0.0.1:9090'
    GENERATED_IMAGES = 'generated_images'
    CAMPAIGNS = 'campaigns'
    BROADCAST_TEMPLATES = 'broadcast_templates'
    # Persistent staging for broadcast uploads / generated images. Tokens
    # used to live only in RAM, so any bot restart (or the 30-minute cache
    # sweep) made the next broadcast fail with "Staged media expired".
    # Bytes now go to Filebase first (GridFS fallback) with a Mongo registry
    # doc, so tokens survive restarts for up to STAGED_TTL_DAYS.
    STAGED_MEDIA = 'media_staging'
    STAGED_TTL_DAYS = 7
    # Campaign Studio pipeline phases, in execution order.
    CAMPAIGN_PHASES = ('understand', 'research', 'text', 'visual',
                       'image', 'compile')
    CAMPAIGN_PHASE_LABELS = {
        'understand': 'Understanding Request',
        'research': 'RAG & Research',
        'text': 'Promotional Text Generation',
        'visual': 'Visual Prompt Engineering',
        'image': 'Image Generation',
        'compile': 'Final Compilation',
    }
    # Campaign images are always generated square (1:1), regardless of the
    # aspect ratio the model suggests or older campaigns stored.
    CAMPAIGN_IMAGE_SIZE = '1024x1024'

    def _invokeai_session(self):
        if self._invokeai_client is None or self._invokeai_client.closed:
            self._invokeai_client = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=180))
        return self._invokeai_client

    @staticmethod
    def _parse_invokeai_spec(spec) -> dict | None:
        paths = (spec or {}).get('paths') or {}
        if not paths:
            return None

        def find(method, predicate, prefer=()):
            cands = sorted(p for p, ops in paths.items()
                           if method in (ops or {}) and predicate(p))
            if not cands:
                return None
            for pref in prefer:
                hits = [p for p in cands if pref in p]
                if hits:
                    return hits[0]
            return cands[0]

        generate = (find('post', lambda p: 'enqueue_batch' in p)
                    or find('post', lambda p: 'invoke' in p and 'image' in p))
        queue_item = (
            find('get', lambda p: '/queue/' in p and '/i/' in p,
                 prefer=('{item_id}',))
            or find('get', lambda p: 'queue' in p and '{item_id}' in p))
        queue_summary = find(
            'get',
            lambda p: 'queue' in p and 'status' in p and p.count('{') <= 1)
        # The bare /images/i/{image_name} endpoint returns metadata JSON;
        # the binary lives under the /full suffix on this server family.
        image = (find('get', lambda p: '/images/i/' in p
                      and p.rstrip('/').endswith('/full'))
                 or find('get', lambda p: '/images/i/' in p)
                 or find('get', lambda p: 'images' in p and '{image_name}' in p))
        workflows = find('get', lambda p: p.rstrip('/').endswith('/workflows'))
        workflow_detail = find('get', lambda p: '/workflows/i/' in p)
        models_path = find('get', lambda p: p.rstrip('/').endswith('/models'))
        model_id_fields: list[str] = []
        mi_schema = ((((spec.get('components') or {}).get('schemas') or {})
                      .get('ModelIdentifier')) or {})
        for sub in [mi_schema] + list(mi_schema.get('allOf') or []):
            props = (sub.get('properties') or {}) if isinstance(sub, dict) else {}
            for k in props:
                if k not in model_id_fields:
                    model_id_fields.append(k)
        schemes = (((spec.get('components') or {}).get('securitySchemes'))
                   or {})
        required = bool(spec.get('security')) or any(
            isinstance(op, dict) and 'security' in op
            for ops in paths.values() if isinstance(ops, dict)
            for op in ops.values())
        return {'generate': generate, 'queue_item': queue_item,
                'queue_summary': queue_summary, 'image': image,
                'workflows': workflows, 'workflow_detail': workflow_detail,
                'models': models_path, 'model_id_fields': model_id_fields,
                'auth_schemes': schemes, 'auth_required': required}

    async def _invokeai_discover(self, base: str) -> dict | None:
        now = time.time()
        cached = self._invokeai_disc_cache.get(base)
        if cached:
            # A successful discovery (full OpenAPI spec download) is reused
            # for 10 minutes; failures retry after 60s so a just-started
            # server is picked up quickly. Was 60s for both, which meant
            # re-downloading the whole spec every minute while Settings
            # was open.
            ttl = 600 if cached[1] else 60
            if now - cached[0] < ttl:
                return cached[1]
        disc = None
        session = self._invokeai_session()
        for suffix in ('/openapi.json', '/api/openapi.json'):
            try:
                async with session.get(
                        base.rstrip('/') + suffix,
                        timeout=aiohttp.ClientTimeout(total=6)) as resp:
                    if resp.status == 200:
                        spec = await resp.json(content_type=None)
                        disc = self._parse_invokeai_spec(spec)
                        if disc:
                            break
            except Exception:
                continue
        self._invokeai_disc_cache[base] = (now, disc)
        return disc

    async def _invokeai_auth_headers(self, disc) -> dict:
        token = (await self.db.get_meta('invokeai_auth_token') or '').strip()
        if not token:
            return {}
        for scheme in ((disc or {}).get('auth_schemes') or {}).values():
            if isinstance(scheme, dict) and scheme.get('type') == 'apiKey' \
                    and scheme.get('name'):
                return {scheme['name']: token}
        return {'Authorization': f'Bearer {token}'}

    @staticmethod
    def _normalize_invokeai_base(url) -> str:
        '''InvokeAI's API root is the server origin (paths start with
        /api/v1/...). Operators often paste an OpenAI-style base ending
        in /v1; strip it so /openapi.json discovery hits the server root
        instead of the web UI's catch-all HTML route.'''
        base = str(url or '').strip().rstrip('/')
        if base.endswith('/v1'):
            base = base[:-3].rstrip('/')
        return base

    async def _invokeai_resolve(self):
        configured = self._normalize_invokeai_base(
            await self.db.get_meta('invokeai_server_url') or '')
        bases = [configured] if configured else [self.INVOKEAI_DEFAULT_URL]
        for base in bases:
            disc = await self._invokeai_discover(base)
            if disc:
                return base, disc, configured
        return (configured or self.INVOKEAI_DEFAULT_URL), None, configured

    async def _invokeai_call(self, base, disc, method, path,
                             json_body=None, timeout=30):
        session = self._invokeai_session()
        headers = await self._invokeai_auth_headers(disc)
        async with session.request(
                method, base.rstrip('/') + path, json=json_body,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            text = await resp.text()
            try:
                data = json.loads(text) if text else {}
            except (TypeError, ValueError):
                data = {'detail': text[:300]}
            return resp.status, data

    @staticmethod
    def _upstream_error(data, status: int) -> str:
        if isinstance(data, dict):
            detail = data.get('detail') or data.get('error') \
                or data.get('message')
            if isinstance(detail, str) and detail:
                return detail[:300]
            if detail:
                return str(detail)[:300]
        return f'HTTP {status}'

    @staticmethod
    def _fill_path(template: str, **params) -> str:
        def repl(m):
            name = m.group(1)
            value = params.get(name, 'default' if name == 'queue_id' else '')
            return quote(str(value), safe='')
        return re.sub(r'\{(\w+)\}', repl, template)

    @staticmethod
    def _extract_job_state(payload) -> dict:
        '''Normalize any InvokeAI queue-item payload to a compact state.'''
        state = ''
        progress = None
        error = ''
        images: list[str] = []
        stack = [payload]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for k, v in cur.items():
                    if k in ('status', 'state') and isinstance(v, str) \
                            and v and not state:
                        state = v
                    elif k == 'progress' and isinstance(v, (int, float)) \
                            and progress is None:
                        progress = float(v) / 100.0 if v > 1 else float(v)
                    elif k == 'image_name' and isinstance(v, str) \
                            and v not in images:
                        images.append(v)
                    elif k in ('error', 'error_message', 'failure_reason') \
                            and isinstance(v, str) and v and not error:
                        error = v
                    stack.append(v)
            elif isinstance(cur, list):
                stack.extend(cur)
        upper = state.upper()
        if any(s in upper for s in ('COMPLET', 'SUCCEED', 'SUCCESS', 'DONE')):
            status = 'completed'
        elif any(s in upper for s in ('FAIL', 'ERROR', 'CANCEL')):
            status = 'failed'
        else:
            status = 'running'
        return {'status': status, 'raw_status': state,
                'progress': progress, 'images': images, 'error': error}

    @staticmethod
    def _find_graph(obj):
        if isinstance(obj, dict):
            if isinstance(obj.get('nodes'), (dict, list)) and 'edges' in obj:
                return obj
            for v in obj.values():
                found = DashboardServer._find_graph(v)
                if found:
                    return found
        elif isinstance(obj, list):
            for v in obj:
                found = DashboardServer._find_graph(v)
                if found:
                    return found
        return None

    @staticmethod
    def _clamp_image_dim(value, default: int = 1024) -> int:
        '''One image dimension: int, clamped 256–2048, multiple of 8
        (latent codecs need divisible sizes).'''
        try:
            v = int(value)
        except (TypeError, ValueError):
            return default
        v = max(256, min(2048, v))
        return max(256, (v + 4) // 8 * 8)

    @classmethod
    def _image_size(cls, body: dict) -> tuple:
        '''Requested output size from a generate body: explicit
        width/height win, then a "WxH" size string, else 1024×1024.'''
        width = cls._clamp_image_dim((body or {}).get('width'))
        height = cls._clamp_image_dim((body or {}).get('height'))
        raw = str((body or {}).get('size') or '').strip().casefold()
        if 'x' in raw and (body or {}).get('width') is None \
                and (body or {}).get('height') is None:
            try:
                w_raw, h_raw = raw.split('x', 1)
                width = cls._clamp_image_dim(w_raw.strip())
                height = cls._clamp_image_dim(h_raw.strip())
            except Exception:
                pass
        return width, height

    @staticmethod
    def _graph_output_size(graph, width, height) -> tuple:
        '''Dimensions the built graph will actually render. Our model-family
        builders round to their schema requirement (multiples of 16), so the
        recorded/persisted size must follow the graph rather than the
        pre-rounding request.'''
        try:
            nodes = graph.get('nodes') if isinstance(graph, dict) else None
            denoise = nodes.get('denoise') if isinstance(nodes, dict) else None
            if isinstance(denoise, dict):
                w, h = denoise.get('width'), denoise.get('height')
                if isinstance(w, int) and isinstance(h, int):
                    return w, h
        except Exception:
            pass
        return width, height

    @staticmethod
    def _adapt_invoke_graph(graph: dict, prompt: str,
                            negative: str = '', width: int = 1024,
                            height: int = 1024) -> dict:
        '''Normalize a workflow graph to the enqueue API format and apply
        the caller's prompt/negative/seed.

        Saved workflows use the frontend format (nodes as a list of
        invocation wrappers with data.inputs field descriptors), while
        enqueue_batch expects API format (nodes as a dict of flat
        invocation objects, edges with node_id/field connections).
        API-format graphs pass through unchanged apart from the fields
        substituted below.
        '''
        adapted = json.loads(json.dumps(graph))
        raw_nodes = adapted.get('nodes') or {}
        entries = (raw_nodes.values() if isinstance(raw_nodes, dict)
                   else raw_nodes if isinstance(raw_nodes, list) else [])
        nodes = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            data = entry.get('data')
            if isinstance(data, dict) and 'inputs' in data \
                    and 'type' in data:
                node = {'id': entry.get('id') or data.get('id'),
                        'type': data['type']}
                for fname, fval in (data.get('inputs') or {}).items():
                    if isinstance(fval, dict) and 'value' in fval:
                        node[fname] = fval['value']
                    elif not isinstance(fval, dict):
                        node[fname] = fval
            else:
                node = {k: v for k, v in entry.items()
                        if k not in ('position', 'selected', 'measured',
                                     'dragging', 'width', 'height', 'data')}
            if not node.get('id') or not node.get('type'):
                continue
            nodes[node['id']] = node
        edges = []
        for e in adapted.get('edges') or []:
            if not isinstance(e, dict) or e.get('type') == 'collapsed':
                # Collapsed frontend edges carry no handles and duplicate
                # the explicit default edges — the API rejects their
                # empty destination field, so they are not converted.
                continue
            src, dst = e.get('source'), e.get('destination') or e.get('target')
            if isinstance(src, dict) and isinstance(dst, dict):
                edges.append({'source': src, 'destination': dst})
                continue
            if src and dst:
                edges.append({
                    'source': {
                        'node_id': str(src),
                        'field': (e.get('sourceHandle')
                                  or e.get('sourceField') or 'value')},
                    'destination': {
                        'node_id': str(dst),
                        'field': (e.get('targetHandle')
                                  or e.get('targetField') or '')}})
        result = {'id': adapted.get('id') or 'graph',
                  'nodes': nodes, 'edges': edges}
        # Identify positive/negative conditioning producers from edges so
        # prompts wired through string nodes land in the right place.
        positive_compels = set()
        negative_compels = set()
        for e in edges:
            dest = e.get('destination') or {}
            src_id = (e.get('source') or {}).get('node_id')
            if dest.get('field') == 'positive_conditioning':
                positive_compels.add(src_id)
            elif dest.get('field') == 'negative_conditioning':
                negative_compels.add(src_id)
        for e in edges:
            dest = e.get('destination') or {}
            if dest.get('field') != 'prompt':
                continue
            producer = nodes.get((e.get('source') or {}).get('node_id'))
            if not isinstance(producer, dict):
                continue
            pfields = producer.get('fields') if isinstance(
                producer.get('fields'), dict) else producer
            if not isinstance(pfields.get('value'), str):
                continue
            if dest.get('node_id') in negative_compels:
                pfields['value'] = negative or ''
            elif dest.get('node_id') in positive_compels:
                pfields['value'] = prompt
        positive_set = False
        for nid, node in nodes.items():
            fields = node.get('fields') if isinstance(
                node.get('fields'), dict) else node
            label = f"{node.get('type', '')} {nid}".casefold()
            if 'negative_prompt' in fields:
                fields['negative_prompt'] = negative or ''
            if 'prompt' in fields and isinstance(fields.get('prompt'), str):
                if nid in negative_compels or 'neg' in label:
                    fields['prompt'] = negative or ''
                elif nid in positive_compels or not positive_set:
                    fields['prompt'] = prompt
                    positive_set = True
            if isinstance(fields.get('seed'), int):
                fields['seed'] = secrets.randbelow(2 ** 31)
            # Output size: set existing width/height fields; noise and
            # txt2img/img2img nodes carry the canvas size even when the
            # frontend graph omits the (default) values.
            if isinstance(fields.get('width'), int) \
                    or ('width' not in fields and (
                        'noise' in label and 'denoise' not in label
                        or 'txt2img' in label or 'img2img' in label)):
                fields['width'] = width
            if isinstance(fields.get('height'), int) \
                    or ('height' not in fields and (
                        'noise' in label and 'denoise' not in label
                        or 'txt2img' in label or 'img2img' in label)):
                fields['height'] = height
            size_field = fields.get('size')
            if isinstance(size_field, dict):
                if 'width' in size_field:
                    size_field['width'] = width
                if 'height' in size_field:
                    size_field['height'] = height
        return result

    @staticmethod
    def _workflow_prefer_for_base(conf_base: str) -> tuple:
        '''Saved-workflow template names matching a model family, so a
        FLUX-configured server picks the FLUX template (not SDXL).'''
        b = str(conf_base or '').casefold().replace('_', '-')
        if b.startswith('flux'):
            return ('text to image - flux',)
        if b.startswith('sd3'):
            return ('text to image - sd3.5',)
        if b.startswith('sdxl'):
            return ('text to image - sdxl',)
        if b.startswith('cogview'):
            return ('text to image - cogview4',)
        return ()

    async def _invokeai_workflow_graph(self, base, disc, prefer=()):
        '''(graph, error_code) from the server's own saved workflows.
        `prefer` holds exact template names for the configured model
        family (e.g. FLUX) and wins over the generic SDXL-first order.'''
        list_path = disc.get('workflows')
        if not list_path:
            return None, 'none'
        try:
            status, data = await self._invokeai_call(
                base, disc, 'GET', list_path, timeout=15)
        except Exception:
            return None, 'error'
        if status in (401, 403):
            return None, 'auth'
        if status >= 400:
            return None, 'error'
        items = []
        if isinstance(data, list):
            items = [x for x in data if isinstance(x, dict)]
        elif isinstance(data, dict):
            for k in ('workflows', 'items', 'results', 'data'):
                if isinstance(data.get(k), list):
                    items = [x for x in data[k] if isinstance(x, dict)]
                    break
        if not items:
            return None, 'none'
        picked = None
        for exact in tuple(prefer) + ('text to image - sdxl', 'text to image - sd1.5'):
            picked = next(
                (i for i in items
                 if (i.get('name') or '').strip().casefold() == exact), None)
            if picked:
                break
        if not picked:
            for pref in ('txt2img', 'text-to-image', 'text to image',
                         'stable diffusion', 'default'):
                for item in items:
                    label = f"{item.get('name', '')} {item.get('id', '')}".casefold()
                    if pref in label and 'control' not in label \
                            and 'lora' not in label \
                            and 'prompt from file' not in label:
                        picked = item
                        break
                if picked:
                    break
        picked = picked or items[0]
        graph = self._find_graph(picked)
        if graph is None and disc.get('workflow_detail'):
            wid = picked.get('id') or picked.get('workflow_id')
            if wid:
                try:
                    st2, data2 = await self._invokeai_call(
                        base, disc, 'GET',
                        self._fill_path(disc['workflow_detail'],
                                        workflow_id=wid), timeout=15)
                except Exception:
                    return None, 'error'
                if st2 in (401, 403):
                    return None, 'auth'
                if st2 < 400:
                    graph = self._find_graph(data2)
        return graph, (None if graph else 'none')

    @staticmethod
    def _gallery_view(doc: dict) -> dict:
        rid = str(doc.get('_id'))
        return {'id': rid, 'job_id': doc.get('job_id') or '',
                'image_name': doc.get('image_name') or '',
                'prompt': doc.get('prompt') or '',
                'negative_prompt': doc.get('negative_prompt') or '',
                'width': doc.get('width'), 'height': doc.get('height'),
                'created_at': _json_safe(doc.get('created_at')),
                'url': f'/api/images/file/{quote(rid, safe="")}'}

    async def _persist_generated(self, base, job_key, prompt, negative,
                                 image_names, width=None,
                                 height=None) -> list:
        coll = self.db.collection(self.GENERATED_IMAGES)
        views = []
        for name in image_names:
            doc = await coll.find_one(
                {'job_id': job_key, 'image_name': name})
            if not doc:
                rid = secrets.token_hex(8)
                while await coll.find_one({'_id': rid}):
                    rid = secrets.token_hex(8)
                doc = {'_id': rid, 'job_id': job_key, 'image_name': name,
                       'prompt': prompt, 'negative_prompt': negative,
                       'width': width, 'height': height,
                       'base_url': base,
                       'created_at': datetime.now(timezone.utc)}
                await coll.insert_one(doc)
            views.append(self._gallery_view(doc))
        return views

    async def images_status(self, request):
        base, disc, configured = await self._invokeai_resolve()
        token = (await self.db.get_meta('invokeai_auth_token') or '').strip()
        # The Settings page polls this every tick; the probe round-trips to
        # the InvokeAI tunnel each time. Cache the whole result for 30s
        # (force=1 bypasses for the manual Test button).
        cache_key = (self._cache_bot_key(), base, configured,
                     token[-4:] if token else '')
        if str(request.query.get('force') or '') not in ('1', 'true') \
                and self._invokeai_status_cache is not None \
                and self._invokeai_status_cache[1] == cache_key \
                and time.monotonic() - self._invokeai_status_cache[0] < 30:
            return self._ok(**self._invokeai_status_cache[2])

        def finish(payload):
            self._invokeai_status_cache = (
                time.monotonic(), cache_key, dict(payload))
            return self._ok(**payload)
        data = {'connected': bool(disc), 'server_url': configured,
                'base_url': base if disc else None,
                'auth_required': bool(disc and disc.get('auth_required')),
                'auth_configured': bool(token),
                'image_model': (await self.db.get_meta(
                    'invokeai_image_model') or '').strip(),
                'endpoints': ({k: disc.get(k) for k in (
                    'generate', 'queue_item', 'image', 'workflows')}
                    if disc else {}),
                'reachable': bool(disc), 'authenticated': None,
                'auth_failed': False,
                'queue': None, 'error': None}
        if not disc:
            data['error'] = (
                f'InvokeAI server not reachable at {base}. Make sure '
                'InvokeAI is running locally, check the server URL in '
                'Settings → Image generation (InvokeAI), then retry.')
            data['authenticated'] = False
            return finish(data)
        # "Live" must mean usable, not merely reachable: the public
        # OpenAPI document answers even when every real API call is
        # rejected (401). Probe an authenticated endpoint (workflows
        # list, then queue summary) and only report connected when
        # that probe actually succeeds.
        probe_ok = None
        auth_failed = False
        probe_paths = []
        if disc.get('workflows'):
            probe_paths.append(disc['workflows'])
        if disc.get('queue_summary'):
            probe_paths.append(self._fill_path(
                disc['queue_summary'], queue_id='default'))
        for probe_path in probe_paths:
            try:
                st, _qd = await self._invokeai_call(
                    base, disc, 'GET', probe_path, timeout=8)
            except Exception:
                continue
            if st < 400:
                probe_ok = True
                break
            if st in (401, 403):
                probe_ok = False
                auth_failed = True
                break
        if probe_ok is None:
            # No probeable endpoint discovered: only a no-auth server
            # may report live; an unverifiable auth server must not
            # show a fake Live.
            probe_ok = not disc.get('auth_required')
        data['connected'] = bool(probe_ok)
        data['authenticated'] = bool(probe_ok)
        data['auth_failed'] = auth_failed
        if not probe_ok:
            data['error'] = (
                'InvokeAI is reachable but the API token was rejected '
                '(expired or invalid) — sign in to InvokeAI again and paste '
                'a fresh token in Settings → Image generation (InvokeAI), '
                'then retry.' if auth_failed else
                f'InvokeAI API probe failed at {base}. '
                'Check the server, then retry.')
            return finish(data)
        if disc.get('queue_summary'):
            try:
                st, qd = await self._invokeai_call(
                    base, disc, 'GET',
                    self._fill_path(disc['queue_summary'],
                                    queue_id='default'), timeout=8)
                if st < 400 and isinstance(qd, dict):
                    data['queue'] = {
                        k: qd[k] for k in qd
                        if isinstance(qd.get(k), (int, float))} or None
            except Exception:
                pass
        return finish(data)

    async def images_settings(self, request):
        body = await self._json(request)
        # Partial saves must never clear fields they did not send: only
        # write a setting when its key is present (and, for the token,
        # non-blank — the form's token field is always blank after a save).
        if 'server_url' in body:
            url = self._normalize_invokeai_base(body.get('server_url'))
            if url and not url.startswith(('http://', 'https://')):
                return self._fail('Server URL must start with http:// or https://')
            await self.db.set_meta('invokeai_server_url', url)
        token_in = str(body.get('auth_token') or '').strip()
        if token_in:
            await self.db.set_meta('invokeai_auth_token', token_in)
        if 'image_model' in body:
            await self.db.set_meta(
                'invokeai_image_model',
                str(body.get('image_model') or '').strip())
        self._invokeai_disc_cache.clear()
        self._invokeai_status_cache = None
        token = (await self.db.get_meta('invokeai_auth_token') or '').strip()
        return self._ok(
            server_url=(await self.db.get_meta(
                'invokeai_server_url') or '').strip(),
            auth_configured=bool(token),
            image_model=(await self.db.get_meta(
                'invokeai_image_model') or '').strip())

    async def _invokeai_models_list(self, base, disc) -> list:
        '''Main models installed on the InvokeAI server (best effort).'''
        path = (disc or {}).get('models')
        if not path:
            return []
        try:
            status, data = await self._invokeai_call(
                base, disc, 'GET', path, timeout=15)
        except Exception:
            return []
        if status >= 400:
            return []
        items = data if isinstance(data, list) else []
        if isinstance(data, dict):
            for k in ('models', 'items', 'results', 'data'):
                if isinstance(data.get(k), list):
                    items = data[k]
                    break
        return [m for m in items if isinstance(m, dict)]

    async def _apply_configured_model(self, base, disc, graph) -> dict:
        '''Fill empty model-loader fields from the server's installed
        models: the operator-configured image model first, then the
        first main model matching the loader's family. Nothing about
        the model is hardcoded — keys come from the server's own
        models list and the discovered ModelIdentifier schema.'''
        loaders = []
        for node in (graph.get('nodes') or {}).values():
            if not isinstance(node, dict):
                continue
            fields = node.get('fields') if isinstance(
                node.get('fields'), dict) else node
            is_loader = 'model_loader' in str(
                node.get('type', '')).casefold()
            if (is_loader or 'model' in fields) \
                    and not fields.get('model'):
                loaders.append((node, fields))
        if not loaders:
            return graph
        models = await self._invokeai_models_list(base, disc)
        if not models:
            return graph
        mains = [m for m in models
                 if str(m.get('type') or 'main') == 'main'] or models
        configured = (
            await self.db.get_meta('invokeai_image_model') or '').strip()
        target = next((m for m in mains
                       if configured and str(m.get('key')) == configured),
                      None)
        if target is None:
            fam = ''
            lt = str(loaders[0][0].get('type', '')).casefold().replace('-', '').replace('_', '')
            for token, bases in (('sdxl', ('sdxl',)),
                                 ('sd3', ('sd3', 'stable-diffusion-3')),
                                 ('flux', ('flux',)),
                                 ('zimage', ('z-image', 'z_image')),
                                 ('wan', ('wan',))):
                if token in lt:
                    fam = bases
                    break
            target = next(
                (m for m in mains
                 if str(m.get('base') or '').casefold() in fam), None) \
                if fam else None
            target = target or mains[0]
        id_fields = (disc.get('model_id_fields') or []) if disc else []
        if not id_fields:
            id_fields = ['key', 'hash', 'name', 'type', 'base', 'format',
                         'description', 'subfolder']
        ident = {k: target[k] for k in id_fields if k in target}
        if not ident:
            ident = dict(target)
        for _node, fields in loaders:
            fields['model'] = dict(ident)
            lt = str(_node.get('type', '')).casefold()
            if 'zimage' in lt.replace('-', '').replace('_', ''):
                enc = self._zimage_encoder(models)
                vae = next(
                    (m for m in models
                     if str(m.get('type') or '').casefold() == 'vae'), None)
                if enc:
                    fields['qwen3_encoder_model'] = {
                        k: enc[k] for k in id_fields if k in enc} or dict(enc)
                if vae:
                    fields['vae_model'] = {
                        k: vae[k] for k in id_fields if k in vae} or dict(vae)
        return graph

    @staticmethod
    def _zimage_encoder(models):
        '''The Qwen3 text encoder Z-Image conditions on. Servers may also
        carry a Qwen3-VL encoder (for VL pipelines), which Z-Image
        rejects — so match the exact qwen3_encoder type first.'''
        def mtype(m):
            return str(m.get('type') or '').casefold()

        exact = next((m for m in models or []
                      if isinstance(m, dict) and mtype(m) == 'qwen3_encoder'),
                     None)
        if exact is not None:
            return exact
        return next((m for m in models or []
                     if isinstance(m, dict) and 'qwen3' in mtype(m)
                     and 'encoder' in mtype(m) and 'vl' not in mtype(m)),
                    None)

    @staticmethod
    def _build_zimage_graph(models: list, prompt: str, negative: str,
                            id_fields: list | None = None,
                            configured_key: str = '',
                            width: int = 1024,
                            height: int = 1024) -> dict | None:
        '''Minimal Z-Image txt2img graph built from the server's own
        installed models (main + Qwen3 encoder + VAE). Used when the
        selected/installed main model is a Z-Image model, for which
        InvokeAI ships no saved workflow template. Node types are the
        server's z_image_* invocation tags (verified against its
        OpenAPI schemas and live enqueue).'''
        def is_zimage(m):
            return str(m.get('base') or '').casefold().replace(
                '_', '-').startswith('z-image')

        mains = [m for m in models or [] if isinstance(m, dict)
                 and str(m.get('type') or 'main') == 'main']
        main = next((m for m in mains
                     if configured_key
                     and str(m.get('key')) == configured_key
                     and is_zimage(m)), None) \
            or next((m for m in mains if is_zimage(m)), None)
        if main is None:
            return None
        enc = DashboardServer._zimage_encoder(models or [])
        vae = next((m for m in models or []
                    if isinstance(m, dict)
                    and str(m.get('type') or '').casefold() == 'vae'), None)
        fields = id_fields or []

        def ident(m):
            if not m:
                return None
            out = {k: m[k] for k in fields if k in m}
            if not out:
                out = {k: m[k] for k in ('key', 'hash', 'name', 'type',
                                         'base', 'format', 'description',
                                         'subfolder') if k in m}
            return out

        loader = {'id': 'loader', 'type': 'z_image_model_loader',
                  'model': ident(main)}
        if enc:
            loader['qwen3_encoder_model'] = ident(enc)
            loader['qwen3_source_model'] = ident(enc)
        if vae:
            loader['vae_model'] = ident(vae)

        def dim16(v):
            # z_image_denoise width/height must be multiples of 16.
            return max(256, (int(v) + 8) // 16 * 16)

        nodes = {
            'loader': loader,
            'enc_pos': {'id': 'enc_pos', 'type': 'z_image_text_encoder',
                        'prompt': prompt},
            'enc_neg': {'id': 'enc_neg', 'type': 'z_image_text_encoder',
                        'prompt': negative or ''},
            'denoise': {'id': 'denoise', 'type': 'z_image_denoise',
                        'steps': 8, 'guidance_scale': 1.0,
                        'seed': secrets.randbelow(2 ** 31),
                        'width': dim16(width), 'height': dim16(height),
                        'scheduler': 'euler', 'add_noise': True},
            'l2i': {'id': 'l2i', 'type': 'z_image_l2i'},
            'save': {'id': 'save', 'type': 'save_image'},
        }

        def edge(sid, sfield, did, dfield):
            return {'source': {'node_id': sid, 'field': sfield},
                    'destination': {'node_id': did, 'field': dfield}}

        edges = [
            edge('loader', 'qwen3_encoder', 'enc_pos', 'qwen3_encoder'),
            edge('loader', 'qwen3_encoder', 'enc_neg', 'qwen3_encoder'),
            edge('enc_pos', 'conditioning', 'denoise', 'positive_conditioning'),
            edge('enc_neg', 'conditioning', 'denoise', 'negative_conditioning'),
            edge('loader', 'transformer', 'denoise', 'transformer'),
            edge('loader', 'vae', 'denoise', 'vae'),
            edge('loader', 'vae', 'l2i', 'vae'),
            edge('denoise', 'latents', 'l2i', 'latents'),
            edge('l2i', 'image', 'save', 'image'),
        ]
        return {'id': 'sirchatalot-zimage', 'nodes': nodes, 'edges': edges}

    @staticmethod
    def _build_flux3_graph(models: list, prompt: str, negative: str,
                           id_fields: list | None = None,
                           configured_key: str = '',
                           width: int = 1024,
                           height: int = 1024) -> dict | None:
        '''Minimal FLUX.3 (Klein) txt2img graph from the server's own
        installed models: flux3 main + Qwen3-VL encoder + the flux2-base
        VAE (FLUX.3 rejects other VAE bases, and its VAE must be decoded
        with flux2_vae_decode). Used when the configured/installed main
        model is FLUX.3 — the saved FLUX.1 template cannot drive it (its
        loader demands separate T5/CLIP encoders). Node tags verified
        against the server's OpenAPI schemas and a live enqueue.'''
        def is_flux3(m):
            return str(m.get('base') or '').casefold().replace(
                '_', '-').startswith('flux3')

        mains = [m for m in models or [] if isinstance(m, dict)
                 and str(m.get('type') or 'main') == 'main']
        main = next((m for m in mains
                     if configured_key
                     and str(m.get('key')) == configured_key
                     and is_flux3(m)), None) \
            or next((m for m in mains if is_flux3(m)), None)
        if main is None:
            return None
        vl_enc = next((m for m in models or []
                       if isinstance(m, dict)
                       and str(m.get('type') or '').casefold()
                       == 'qwen3_vl_encoder'), None)
        if vl_enc is None:
            return None
        vae = next((m for m in models or []
                    if isinstance(m, dict)
                    and str(m.get('type') or '').casefold() == 'vae'
                    and str(m.get('base') or '').casefold().replace(
                        '_', '-') == 'flux2'), None) \
            or next((m for m in models or []
                     if isinstance(m, dict)
                     and str(m.get('type') or '').casefold() == 'vae'), None)
        fields = id_fields or []

        def ident(m):
            if not m:
                return None
            out = {k: m[k] for k in fields if k in m}
            if not out:
                out = {k: m[k] for k in ('key', 'hash', 'name', 'type',
                                         'base', 'format', 'description',
                                         'subfolder') if k in m}
            return out

        def dim16(v):
            # flux3_denoise width/height must be multiples of 16.
            return max(256, (int(v) + 8) // 16 * 16)

        loader = {'id': 'loader', 'type': 'flux3_model_loader',
                  'model': ident(main),
                  'qwen3_vl_encoder_model': ident(vl_enc)}
        if vae:
            loader['vae_model'] = ident(vae)
        nodes = {
            'loader': loader,
            'enc_pos': {'id': 'enc_pos', 'type': 'flux3_text_encoder',
                        'prompt': prompt},
            'enc_neg': {'id': 'enc_neg', 'type': 'flux3_text_encoder',
                        'prompt': negative or ''},
            'denoise': {'id': 'denoise', 'type': 'flux3_denoise',
                        'steps': 8, 'cfg_scale': 1.0,
                        'seed': secrets.randbelow(2 ** 31),
                        'width': dim16(width), 'height': dim16(height),
                        'add_noise': True},
            'vdecode': {'id': 'vdecode', 'type': 'flux2_vae_decode'},
            'save': {'id': 'save', 'type': 'save_image'},
        }

        def edge(sid, sfield, did, dfield):
            return {'source': {'node_id': sid, 'field': sfield},
                    'destination': {'node_id': did, 'field': dfield}}

        edges = [
            edge('loader', 'qwen3_vl_encoder', 'enc_pos', 'qwen3_vl_encoder'),
            edge('loader', 'qwen3_vl_encoder', 'enc_neg', 'qwen3_vl_encoder'),
            edge('enc_pos', 'conditioning', 'denoise', 'positive_conditioning'),
            edge('enc_neg', 'conditioning', 'denoise', 'negative_conditioning'),
            edge('loader', 'transformer', 'denoise', 'transformer'),
            edge('loader', 'vae', 'denoise', 'vae'),
            edge('loader', 'vae', 'vdecode', 'vae'),
            edge('denoise', 'latents', 'vdecode', 'latents'),
            edge('vdecode', 'image', 'save', 'image'),
        ]
        return {'id': 'sirchatalot-flux3', 'nodes': nodes, 'edges': edges}

    async def images_models(self, request):
        base, disc, configured = await self._invokeai_resolve()
        saved = (await self.db.get_meta('invokeai_image_model') or '').strip()
        if not disc or not disc.get('models'):
            return self._ok(
                models=[], configured_model=saved, base_url=base,
                error=('InvokeAI server not reachable.' if not disc else
                       'Models endpoint not discovered on InvokeAI server.'))
        models = await self._invokeai_models_list(base, disc)
        mains = [m for m in models
                 if str(m.get('type') or 'main') == 'main'] or models
        return self._ok(
            models=[{'key': str(m.get('key') or ''),
                     'name': m.get('name') or m.get('key') or '',
                     'base': m.get('base') or '',
                     'type': m.get('type') or '',
                     'format': m.get('format') or ''}
                    for m in mains],
            configured_model=saved, base_url=base)

    async def images_generate(self, request):
        body = await self._json(request)
        prompt = str(body.get('prompt') or '').strip()
        if not prompt:
            return self._fail('Prompt is required')
        negative = str(body.get('negative_prompt') or '').strip()
        width, height = self._image_size(body)
        base, disc, _configured = await self._invokeai_resolve()
        if not disc:
            return self._fail(
                f'InvokeAI server not reachable at {base}. Make sure '
                'InvokeAI is running locally, check the server URL in '
                'Settings → Image generation (InvokeAI), then retry.', 502)
        if not disc.get('generate'):
            return self._fail(
                'InvokeAI generation endpoint not found via API discovery '
                f'on {base}.', 502)
        graph = None
        models = await self._invokeai_models_list(base, disc)
        configured_key = (
            await self.db.get_meta('invokeai_image_model') or '').strip()
        conf_model = next(
            (m for m in models
             if configured_key and str(m.get('key')) == configured_key),
            None)
        conf_base = str(
            (conf_model or {}).get('base') or '').casefold().replace('_', '-')
        want_zimage = conf_base.startswith('z-image') or (
            not configured_key and any(
                str(m.get('base') or '').casefold().replace('_', '-').startswith('z-image')
                for m in models if isinstance(m, dict)))
        want_flux3 = conf_base.startswith('flux3') or (
            not configured_key and not want_zimage and any(
                str(m.get('base') or '').casefold().replace('_', '-').startswith('flux3')
                for m in models if isinstance(m, dict)))
        if want_flux3:
            graph = self._build_flux3_graph(
                models, prompt, negative,
                disc.get('model_id_fields') or [], configured_key,
                width, height)
        if want_zimage and graph is None:
            graph = self._build_zimage_graph(
                models, prompt, negative,
                disc.get('model_id_fields') or [], configured_key,
                width, height)
        if graph is not None and (want_flux3 or want_zimage):
            width, height = self._graph_output_size(graph, width, height)
        if graph is None:
            graph, gerr = await self._invokeai_workflow_graph(
                base, disc, self._workflow_prefer_for_base(conf_base))
            if graph is None:
                if gerr == 'auth':
                    return self._fail(
                        'InvokeAI requires authentication — set a valid API '
                        'token in Settings → Image generation (InvokeAI), then retry.', 502)
                return self._fail(
                    'No text-to-image workflow template found on the InvokeAI '
                    'server. Save a text-to-image workflow in InvokeAI (or set '
                    'its API token in Settings → Image generation (InvokeAI)), then retry.', 502)
            graph = self._adapt_invoke_graph(
                graph, prompt, negative, width, height)
            graph = await self._apply_configured_model(base, disc, graph)
        queue_id = 'default'
        path = self._fill_path(disc['generate'], queue_id=queue_id)
        try:
            status, data = await self._invokeai_call(
                base, disc, 'POST', path,
                json_body={'batch': {'graph': graph, 'runs': 1}},
                timeout=60)
        except Exception as exc:
            return self._fail(
                f'Could not reach InvokeAI at {base}: '
                f'{type(exc).__name__}. Check the server, then retry.', 502)
        if status >= 400:
            detail = self._upstream_error(data, status)
            if status in (401, 403):
                detail = ('InvokeAI authentication failed — set a valid '
                          'API token in Settings → Image generation (InvokeAI). ' + detail)
            return self._fail(f'InvokeAI rejected the request ({status}): {detail}', 502)
        item_ids = data.get('item_ids') if isinstance(data, dict) else None
        if not item_ids:
            return self._fail(
                'InvokeAI did not return a job id for this generation.', 502)
        job_key = f'{queue_id}:{item_ids[0]}'
        now = time.time()
        for key in [k for k, v in self._invokeai_jobs.items()
                    if now - v.get('ts', now) > 3600]:
            self._invokeai_jobs.pop(key, None)
        self._invokeai_jobs[job_key] = {
            'prompt': prompt, 'negative_prompt': negative,
            'width': width, 'height': height,
            'base_url': base, 'ts': now}
        return self._ok(job_id=job_key, queue_id=queue_id,
                        item_id=item_ids[0], width=width, height=height)

    async def images_job(self, request):
        job_key = str(request.match_info['job_id'])
        base, disc, _configured = await self._invokeai_resolve()
        if not disc or not disc.get('queue_item'):
            return self._fail(
                'InvokeAI queue status endpoint not found via API '
                f'discovery on {base}.', 502)
        queue_id, _, item_id = job_key.partition(':')
        if not item_id:
            queue_id, item_id = 'default', queue_id
        path = self._fill_path(disc['queue_item'], queue_id=queue_id,
                               item_id=item_id)
        try:
            status, data = await self._invokeai_call(
                base, disc, 'GET', path, timeout=20)
        except Exception as exc:
            return self._fail(
                f'Could not reach InvokeAI at {base}: '
                f'{type(exc).__name__}. Check the server, then retry.', 502)
        if status >= 400:
            detail = self._upstream_error(data, status)
            if status in (401, 403):
                detail = ('InvokeAI authentication failed — set a valid '
                          'API token in Settings → Image generation (InvokeAI). ' + detail)
            return self._fail(
                f'InvokeAI status check failed ({status}): {detail}', 502)
        state = self._extract_job_state(data)
        images = []
        if state['status'] == 'completed' and state['images']:
            meta = self._invokeai_jobs.get(job_key) or {}
            images = await self._persist_generated(
                meta.get('base_url') or base, job_key,
                meta.get('prompt', ''), meta.get('negative_prompt', ''),
                state['images'], meta.get('width'), meta.get('height'))
        return self._ok(status=state['status'], progress=state['progress'],
                        error=state['error'] or None, images=images)

    async def images_gallery(self, request):
        docs = [doc async for doc in self.db.collection(
            self.GENERATED_IMAGES).find({}).sort('created_at', -1).limit(200)]
        return self._ok(images=[self._gallery_view(d) for d in docs])

    async def images_delete(self, request):
        '''Remove a generated image from the dashboard gallery/feed.

        Only the dashboard record is deleted; the source file stays on the
        InvokeAI server. Already-staged broadcast media keep their own
        copied bytes, so they are unaffected.'''
        rid = str(request.match_info['rid'])
        coll = self.db.collection(self.GENERATED_IMAGES)
        doc = await coll.find_one({'_id': rid})
        if not doc:
            return self._fail('Image not found', 404)
        await coll.delete_one({'_id': rid})
        return self._ok(id=rid, deleted=True)

    async def _invokeai_fetch_bytes(self, base, disc, image_name):
        template = (disc or {}).get('image')
        if not template:
            raise RuntimeError('InvokeAI image endpoint not discovered')
        path = self._fill_path(template, image_name=image_name,
                               queue_id='default')
        headers = await self._invokeai_auth_headers(disc)
        session = self._invokeai_session()
        for _attempt in range(2):
            async with session.get(
                    base.rstrip('/') + path, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status >= 400:
                    raise RuntimeError(
                        f'InvokeAI image fetch failed ({resp.status})')
                data = await resp.read()
                ctype = resp.content_type or mimetypes.guess_type(
                    str(image_name))[0] or 'application/octet-stream'
                if 'json' in ctype:
                    # Metadata endpoint: follow its image_url to the binary.
                    try:
                        meta = json.loads(data.decode('utf-8', 'replace'))
                    except Exception as exc:
                        raise RuntimeError(
                            'InvokeAI image fetch returned unexpected JSON') from exc
                    rel = meta.get('image_url') or meta.get('thumbnail_url') \
                        if isinstance(meta, dict) else None
                    if rel:
                        path = '/' + str(rel).lstrip('/')
                        continue
                    raise RuntimeError(
                        'InvokeAI image fetch returned JSON without an image URL')
                return data, ctype
        raise RuntimeError('InvokeAI image fetch returned unexpected JSON')

    _IMAGE_CACHE_MAX_BYTES = 64 * 1024 * 1024
    _IMAGE_CACHE_MAX_ITEMS = 240

    def _image_cache_scoped_key(self, key):
        # Keyed per active bot so identical ids (campaign/generated image)
        # from different bot databases never serve each other's bytes.
        return f'{self._cache_bot_key()}|{key}'

    def _image_cache_get(self, key):
        key = self._image_cache_scoped_key(key)
        item = self._image_cache.get(key)
        if item is not None:
            self._image_cache.move_to_end(key)
        return item

    def _image_cache_put(self, key, item):
        key = self._image_cache_scoped_key(key)
        size = len(item.get('data') or b'')
        old = self._image_cache.pop(key, None)
        if old is not None:
            self._image_cache_bytes -= len(old.get('data') or b'')
        if size > self._IMAGE_CACHE_MAX_BYTES:
            return
        self._image_cache[key] = item
        self._image_cache_bytes += size
        while (len(self._image_cache) > self._IMAGE_CACHE_MAX_ITEMS
               or self._image_cache_bytes > self._IMAGE_CACHE_MAX_BYTES):
            _key, dropped = self._image_cache.popitem(last=False)
            self._image_cache_bytes -= len(dropped.get('data') or b'')

    def _image_cache_drop_prefix(self, prefix: str):
        prefix = self._image_cache_scoped_key(prefix)
        for key in [k for k in self._image_cache
                    if str(k).startswith(prefix)]:
            dropped = self._image_cache.pop(key, None)
            if dropped is not None:
                self._image_cache_bytes -= len(dropped.get('data') or b'')

    @staticmethod
    def _image_width(request) -> int:
        raw = str(request.query.get('w') or '').strip()
        if not raw:
            return 0
        try:
            width = int(float(raw))
        except ValueError:
            return 0
        return max(32, min(width, 4096))

    @staticmethod
    def _image_resize(data: bytes, content_type: str, width: int):
        '''Downscale to at most `width` px (WebP) for fast grid thumbnails.
        Falls back to the original bytes when resizing isn't possible.'''
        if width <= 0 or not data:
            return data, content_type
        try:
            from PIL import Image
            with Image.open(BytesIO(data)) as img:
                if img.width <= width:
                    return data, content_type
                has_alpha = img.mode in ('RGBA', 'LA', 'PA') or (
                    img.mode == 'P' and 'transparency' in img.info)
                img = img.convert('RGBA' if has_alpha else 'RGB')
                height = max(1, round(img.height * width / img.width))
                img = img.resize((width, height), Image.LANCZOS)
                out = BytesIO()
                img.save(out, format='WEBP', quality=80, method=4)
                return out.getvalue(), 'image/webp'
        except Exception:
            logger.debug('Image resize failed; serving original',
                         exc_info=True)
            return data, content_type

    @staticmethod
    def _image_http_response(request, data: bytes, content_type: str,
                             etag_source: str):
        digest = hashlib.sha1()
        digest.update(etag_source.encode('utf-8', 'replace'))
        digest.update(b'|')
        digest.update(data)
        etag = '"' + digest.hexdigest()[:24] + '"'
        headers = {'Cache-Control': 'private, no-cache', 'ETag': etag}
        inm = request.headers.get('If-None-Match') or ''
        if etag in inm:
            return web.Response(status=304, headers=headers)
        return web.Response(body=data, content_type=content_type,
                            headers=headers)

    async def _generated_record(self, rid):
        return await self.db.collection(self.GENERATED_IMAGES).find_one(
            {'_id': str(rid)})

    async def _generated_image_bytes(self, rid: str):
        '''Return (bytes, content_type) for a generated image, cached in
        memory so repeated grid loads don't round-trip to InvokeAI.'''
        cache_key = f'gen:{rid}'
        cached = self._image_cache_get(cache_key)
        if cached is not None:
            return cached['data'], cached['ctype']
        doc = await self._generated_record(rid)
        if not doc:
            return None
        base = doc.get('base_url') or ''
        disc = await self._invokeai_discover(base) if base else None
        if not disc:
            base, disc, _c = await self._invokeai_resolve()
        data, ctype = await self._invokeai_fetch_bytes(
            base, disc, doc.get('image_name') or '')
        self._image_cache_put(
            cache_key, {'data': data, 'ctype': ctype})
        return data, ctype

    async def images_file(self, request):
        rid = str(request.match_info['rid'])
        width = self._image_width(request)
        cache_key = f'gen:{rid}:w{width}'
        cached = self._image_cache_get(cache_key)
        if cached is not None:
            data, ctype = cached['data'], cached['ctype']
        else:
            try:
                fetched = await self._generated_image_bytes(rid)
            except Exception as exc:
                return self._fail(str(exc), 502)
            if fetched is None:
                return self._fail('Image not found', 404)
            data, ctype = await asyncio.to_thread(
                self._image_resize, fetched[0], fetched[1], width)
            self._image_cache_put(
                cache_key, {'data': data, 'ctype': ctype})
        return self._image_http_response(request, data, ctype, cache_key)

    async def images_stage(self, request):
        rid = str(request.match_info['rid'])
        try:
            fetched = await self._generated_image_bytes(rid)
        except Exception as exc:
            return self._fail(str(exc), 502)
        if fetched is None:
            return self._fail('Image not found', 404)
        doc = await self._generated_record(rid)
        data, ctype = fetched
        filename = str((doc or {}).get('image_name') or 'generated-image') \
            .rsplit('/', 1)[-1]
        kind = 'photo' if ctype.startswith('image/') else 'document'
        return self._ok(**await self._stage_broadcast_data(
            data, filename, ctype, kind=kind))

    async def chat_upload(self, request):
        body = await self._json(request)
        sid = str(body.get('session_id') or 'main')
        scope = self._session_scope(sid)
        if sid != 'main' and not await self._session_doc(sid):
            return self._fail('Session not found', 404)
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
                if not image or not await services.chat.add_image(
                        ADMIN_CHAT_USER_ID, image, scope=scope):
                    return self._fail('Could not attach this image to chat')
                return self._ok(filename=filename, attached=True, kind='image')
            text = await services.files_proc.convert_bytes_to_text(raw, filename)
            if not text:
                return self._fail('Unsupported or unreadable document. Try PDF, DOCX, PPTX, TXT, MD, or CSV.')
            turn_disabled, turn_grounded, turn_behaviour = \
                await self._session_turn_tools(sid)
            outcome = await services.chat.process_text(
                ADMIN_CHAT_USER_ID, scope=scope,
                disabled_tools=turn_disabled, rag_grounded=turn_grounded,
                behaviour_enabled=turn_behaviour,
                text=f'Please review the attached document “{filename}” and help me with it.\n\n{text[:100000]}')
            if outcome is None:
                return self._fail('The model could not process this document', 502)
            await self._touch_session(
                sid, message_count=await self._session_message_count(sid))
            return self._ok(filename=filename, attached=True, kind='document',
                            text=outcome.text)
        except RuntimeError as exc:
            return self._fail(str(exc))
        return self._ok(**info)

    # ---- Campaign Studio (AI promotional campaign pipeline) ----
    # One idea in -> Qwen orchestrates six phases (understand, research,
    # text, visual prompt, image, compile) -> editable preview -> approval.
    # Everything reuses the existing model registry engine, FilesRAG, web
    # search engine and InvokeAI integration; state lives in MongoDB so a
    # failed phase can be retried without repeating successful ones.

    def _campaigns_coll(self):
        return self.db.collection(self.CAMPAIGNS)

    @classmethod
    def _campaign_new_phases(cls) -> dict:
        return {name: {'status': 'pending', 'output': None, 'error': '',
                       'updated_at': None}
                for name in cls.CAMPAIGN_PHASES}

    async def _campaign_doc(self, cid: str):
        if not cid:
            return None
        return await self._campaigns_coll().find_one({'_id': str(cid)})

    @staticmethod
    def _campaign_image_url(cid: str, final: dict) -> str:
        final = final or {}
        if final.get('image_source') == 'upload':
            return f'/api/campaigns/{quote(str(cid), safe="")}/image-bytes'
        if final.get('image_id'):
            return f'/api/images/file/{quote(str(final["image_id"]), safe="")}'
        return ''

    @staticmethod
    def _campaign_clean_final(final: dict) -> dict:
        '''Drop embedded base64 image payloads from API views — images are
        served through their own cacheable byte endpoints instead, otherwise
        the saved-campaigns list becomes megabytes of base64 per campaign.'''
        cleaned = dict(final or {})
        cleaned.pop('image_data', None)
        cleaned.pop('hashtags', None)
        return cleaned

    def _campaign_view(self, doc: dict, full: bool = True) -> dict:
        if not doc:
            return {}
        final = self._campaign_clean_final(doc.get('final') or {})
        links = self._campaign_parse_links(
            final.get('links') if 'links' in final else doc.get('links'))
        final['links'] = links
        view = {
            'id': str(doc.get('_id')),
            'prompt': doc.get('prompt') or '',
            'instructions': doc.get('instructions') or '',
            'links': links,
            'status': doc.get('status') or 'draft',
            'final': final,
            'image_url': self._campaign_image_url(str(doc.get('_id')), final),
            'approved': bool(doc.get('approved_snapshot')),
            'approved_snapshot': doc.get('approved_snapshot'),
            'has_reference': bool(doc.get('reference_data')),
            'has_logo': bool(doc.get('logo_data')),
            'reference_url': (f'/api/campaigns/{doc.get("_id")}/reference'
                              if doc.get('reference_data') else ''),
            'logo_url': (f'/api/campaigns/{doc.get("_id")}/logo'
                         if doc.get('logo_data') else ''),
            'created_at': _json_safe(doc.get('created_at')),
            'updated_at': _json_safe(doc.get('updated_at')),
            'phases': {},
        }
        raw_phases = doc.get('phases') or {}
        for name in self.CAMPAIGN_PHASES:
            ph = raw_phases.get(name) or {}
            entry = {'label': self.CAMPAIGN_PHASE_LABELS[name],
                     'status': ph.get('status') or 'pending',
                     'error': ph.get('error') or '',
                     'updated_at': _json_safe(ph.get('updated_at'))}
            if full:
                entry['output'] = ph.get('output')
            view['phases'][name] = entry
        if view['approved_snapshot']:
            snap = self._campaign_clean_final(view['approved_snapshot'])
            snap['links'] = self._campaign_parse_links(
                snap.get('links') if 'links' in snap else links)
            snap['image_url'] = snap.get('image_url') or \
                self._campaign_image_url(str(doc.get('_id')), snap)
            view['approved_snapshot'] = snap
        return view

    async def _campaign_set_phase(self, cid, phase, status, output=None,
                                  error=''):
        # Read-modify-write the whole phases dict (one pipeline runs per
        # campaign at a time, guarded by _campaign_running) instead of
        # deep dotted paths.
        doc = await self._campaign_doc(cid)
        if not doc:
            return
        now = datetime.now(timezone.utc)
        phases = {}
        for name in self.CAMPAIGN_PHASES:
            entry = dict((doc.get('phases') or {}).get(name) or {})
            entry.setdefault('output', None)
            entry.setdefault('error', '')
            entry.setdefault('updated_at', None)
            phases[name] = entry
        entry = phases[phase]
        entry['status'] = status
        entry['error'] = error or ''
        entry['updated_at'] = now
        if output is not None:
            entry['output'] = output
        await self._campaigns_coll().update_one(
            {'_id': str(cid)},
            {'$set': {'phases': phases, 'updated_at': now}})

    async def _campaign_set_status(self, cid, status):
        await self._campaigns_coll().update_one(
            {'_id': str(cid)},
            {'$set': {'status': status,
                      'updated_at': datetime.now(timezone.utc)}})

    # -- LLM (existing default model engine) --

    def _campaign_engine(self):
        services = self._services()
        registry = getattr(services, 'registry', None) if services else None
        if registry is None:
            return None
        from sirchatalot.model_registry import summary_engine
        return summary_engine(registry)

    async def _campaign_chat_text(self, system: str, user: str,
                                  max_tokens: int = 1200) -> str:
        engine = self._campaign_engine()
        if engine is None:
            raise RuntimeError(
                'AI model is not available right now (model service not '
                'ready). Check the model connection in Settings, then retry.')
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': user}]
        content = ''
        base_url = str(getattr(engine.spec, 'base_url', '') or '').casefold()
        if '127.0.0.1' in base_url or 'localhost' in base_url:
            # Local llama.cpp reasoning models can burn the whole token
            # budget (and the HTTP timeout) thinking before emitting any
            # content. Campaign phases need concise structured output, so
            # disable thinking for these calls only — chat is unaffected.
            try:
                response = await engine.client.chat.completions.create(
                    model=engine.spec.model, temperature=0.4,
                    messages=messages, max_tokens=max_tokens,
                    extra_body={'chat_template_kwargs':
                                {'enable_thinking': False}})
            except Exception as exc:
                raise RuntimeError(
                    f'The AI model call failed: {exc}') from exc
            message = response.choices[0].message if response.choices else None
            content = (getattr(message, 'content', None) or
                       getattr(message, 'reasoning_content', None) or '')
        else:
            result = await engine.complete(messages, max_tokens=max_tokens)
            try:
                content = result.message.get('content') or \
                    result.message.get('reasoning_content') or ''
            except Exception:
                content = str(result or '')
        if isinstance(content, list):
            content = ''.join(
                str(p.get('text') or '') if isinstance(p, dict) else str(p)
                for p in content)
        text = str(content).strip()
        if not text:
            raise RuntimeError(
                'The AI model returned an empty response. Retry this phase.')
        return text

    @staticmethod
    def _campaign_parse_json(raw: str) -> dict:
        text = str(raw or '').strip()
        if text.startswith('```'):
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        start, end = text.find('{'), text.rfind('}')
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end + 1])
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        raise RuntimeError(
            'The AI model returned an unusable response (expected JSON). '
            'Retry this phase.')

    async def _campaign_llm_json(self, system: str, user: str,
                                 max_tokens: int = 1200) -> dict:
        raw = await self._campaign_chat_text(
            system + '\nBe concise and keep reasoning minimal. Respond '
                     'with ONLY a valid JSON object. No markdown, '
                     'no code fences, no commentary outside the JSON.',
            user, max_tokens=max_tokens)
        return self._campaign_parse_json(raw)

    @staticmethod
    def _campaign_str(value) -> str:
        if isinstance(value, list):
            value = ' '.join(str(v) for v in value)
        return str(value or '').strip()

    @staticmethod
    def _campaign_str_list(value) -> list:
        if isinstance(value, list):
            items = [str(v).strip() for v in value]
        elif isinstance(value, str):
            items = [ln.strip(' -*•\t') for ln in value.splitlines()]
        else:
            items = []
        return [i for i in items if i]

    @staticmethod
    def _campaign_parse_links(value, limit: int = 12) -> list:
        '''Parse operator links (one per line as "Label | URL", or a list of
        {label, url}) into validated entries. Labels carry the relation shown
        in the post; URLs are never invented by the model.'''
        if isinstance(value, str):
            entries = [line.strip() for line in value.splitlines()
                       if line.strip()]
        elif isinstance(value, list):
            entries = value
        else:
            entries = []
        links, seen = [], set()
        for entry in entries:
            if isinstance(entry, dict):
                label = str(entry.get('label') or '').strip()
                url = str(entry.get('url') or '').strip()
            else:
                line = str(entry or '').strip()
                if not line:
                    continue
                label, url = '', line
                if '|' in line:
                    label, url = line.split('|', 1)
                else:
                    match = re.search(r'https?://\S+', line, re.IGNORECASE)
                    if match:
                        url = match.group(0)
                        label = line[:match.start()]
            label = str(label or '').strip(' -–—:|•\t')[:80]
            url = str(url or '').strip().rstrip(').,;')
            if not url:
                continue
            if not re.match(r'^[a-z][a-z0-9+.-]*://', url, re.IGNORECASE):
                # Accept a bare domain/path (e.g. t.me/group) and make it safe.
                if re.match(r'^[\w.-]+\.[a-z]{2,}(?:[/?#]\S*)?$', url,
                            re.IGNORECASE):
                    url = 'https://' + url
                else:
                    continue
            if not re.match(r'^https?://[^\s<>"\']+$', url, re.IGNORECASE):
                continue
            key = url.casefold()
            if key in seen:
                continue
            seen.add(key)
            links.append({'label': label, 'url': url[:500]})
            if len(links) >= limit:
                break
        return links

    _CAMPAIGN_URL_RE = re.compile(r'(?:https?://|www\.)\S+', re.IGNORECASE)
    _CAMPAIGN_EMOJI_RE = re.compile(
        '[\U0001F000-\U0001FAFF\u2190-\u21FF\u2300-\u23FF'
        '\u2600-\u27BF\u2B00-\u2BFF]')

    @classmethod
    def _campaign_has_emoji(cls, text) -> bool:
        return bool(cls._CAMPAIGN_EMOJI_RE.search(str(text or '')))

    @staticmethod
    def _campaign_strip_urls(value) -> str:
        '''Remove any URLs the model wrote; links come only from the
        operator-provided links block.'''
        text = DashboardServer._campaign_str(value)
        if not text:
            return ''
        text = DashboardServer._CAMPAIGN_URL_RE.sub('', text)
        text = re.sub(r'[ \t]{2,}', ' ', text)
        text = re.sub(r'[ \t]+([,.;:!?])', r'\1', text)
        text = re.sub(r'[ \t]+$', '', text, flags=re.MULTILINE)
        return text.strip()

    @staticmethod
    def _campaign_language_phrase(persona_language: str) -> str:
        '''Campaign copy defaults to simple everyday English. A specific
        configured language (e.g. "Hindi") is respected; vague multi-option
        persona placeholders are treated as unset.'''
        lang = str(persona_language or '').strip()
        low = lang.casefold()
        if (not lang or ',' in lang or ' or ' in low or 'regional' in low
                or 'same language' in low or len(lang) > 40):
            return 'simple, everyday English (short sentences, easy words)'
        return lang

    @staticmethod
    def _campaign_links_block(links: list) -> str:
        if not links:
            return ''
        return ('\nLinks the user wants included in the post (use these exact '
                'URLs; do not invent or change links):\n' +
                '\n'.join(f"- {link.get('label') or 'Link'}: {link['url']}"
                          for link in links) + '\n')

    # -- research sources (existing RAG + web search) --

    _CAMPAIGN_PLACEHOLDER_RE = re.compile(r'\[[^\[\]]*\]')
    _CAMPAIGN_PLACEHOLDER_VALUES = frozenset({
        'coming soon', 'tbd', 'tba', 'todo', 'to be announced',
        'placeholder', 'n/a', 'na', 'none', 'unknown', 'agent',
    })

    @staticmethod
    def _campaign_clean_company_text(value) -> str:
        '''Drop unfilled template placeholders (e.g. "[Company description]",
        "Coming soon") from operator-configured company settings so they are
        never presented to the model as verified facts. Real values pass
        through untouched.'''
        text = str(value or '').strip()
        if not text:
            return ''
        if DashboardServer._CAMPAIGN_PLACEHOLDER_RE.search(text):
            return ''
        if text.casefold().strip(' .:-') in \
                DashboardServer._CAMPAIGN_PLACEHOLDER_VALUES:
            return ''
        return text

    async def _campaign_rag_facts(self, queries: list) -> list:
        services = self._services()
        rag = getattr(services, 'files_rag', None) if services else None
        if rag is None:
            return []
        facts, seen = [], set()
        for query in queries[:3]:
            if not query:
                continue
            try:
                hits = await rag.semantic_search(
                    query, user_id=ADMIN_CHAT_USER_ID)
            except Exception:
                logger.debug('Campaign RAG search failed', exc_info=True)
                continue
            for hit in hits or []:
                text = self._campaign_str(getattr(hit, 'document', '') or
                                          (hit.get('document') if isinstance(hit, dict) else ''))
                key = text[:80]
                if text and key not in seen:
                    seen.add(key)
                    facts.append({
                        'text': text[:1200],
                        'filename': str(getattr(hit, 'filename', '') or
                                        (hit.get('filename') if isinstance(hit, dict) else ''))})
                if len(facts) >= 8:
                    return facts
        return facts

    async def _campaign_web_facts(self, query: str) -> list:
        services = self._services()
        web_search = getattr(services, 'web_search', None) if services else None
        if web_search is None:
            return []
        try:
            results = await web_search.search(query)
        except Exception:
            logger.debug('Campaign web search failed', exc_info=True)
            return []
        facts = []
        for item in (results or [])[:4]:
            if isinstance(item, dict):
                title, snippet, url = (item.get('title') or '', item.get('snippet') or '',
                                       item.get('url') or item.get('link') or '')
            else:
                title = getattr(item, 'title', '') or ''
                snippet = getattr(item, 'snippet', '') or ''
                url = getattr(item, 'url', '') or ''
            text = ' '.join(str(x).strip() for x in (title, snippet) if str(x or '').strip())
            if text:
                facts.append({'text': text[:600], 'url': str(url or '')})
        return facts

    # -- image generation (existing InvokeAI pipeline) --

    async def _campaign_generate_image(self, prompt, negative, width,
                                       height, persist_key):
        '''Enqueue on InvokeAI exactly like the Images section, then poll
        until the job completes and persist the result. Returns the first
        gallery view. Raises RuntimeError with a user-readable message.'''
        base, disc, _configured = await self._invokeai_resolve()
        if not disc:
            raise RuntimeError(
                f'InvokeAI server not reachable at {base}. Check Settings → '
                'Image generation (InvokeAI), then retry this phase.')
        if not disc.get('generate'):
            raise RuntimeError(
                'InvokeAI generation endpoint not found on the server.')
        graph = None
        models = await self._invokeai_models_list(base, disc)
        configured_key = (
            await self.db.get_meta('invokeai_image_model') or '').strip()
        conf_model = next(
            (m for m in models
             if configured_key and str(m.get('key')) == configured_key), None)
        conf_base = str(
            (conf_model or {}).get('base') or '').casefold().replace('_', '-')
        want_zimage = conf_base.startswith('z-image') or (
            not configured_key and any(
                str(m.get('base') or '').casefold().replace('_', '-').startswith('z-image')
                for m in models if isinstance(m, dict)))
        want_flux3 = conf_base.startswith('flux3') or (
            not configured_key and not want_zimage and any(
                str(m.get('base') or '').casefold().replace('_', '-').startswith('flux3')
                for m in models if isinstance(m, dict)))
        if want_flux3:
            graph = self._build_flux3_graph(
                models, prompt, negative,
                disc.get('model_id_fields') or [], configured_key,
                width, height)
        if want_zimage and graph is None:
            graph = self._build_zimage_graph(
                models, prompt, negative,
                disc.get('model_id_fields') or [], configured_key,
                width, height)
        if graph is not None and (want_flux3 or want_zimage):
            width, height = self._graph_output_size(graph, width, height)
        if graph is None:
            graph, gerr = await self._invokeai_workflow_graph(
                base, disc, self._workflow_prefer_for_base(conf_base))
            if graph is None:
                if gerr == 'auth':
                    raise RuntimeError(
                        'InvokeAI requires authentication — set a valid API '
                        'token in Settings → Image generation (InvokeAI).')
                raise RuntimeError(
                    'No text-to-image workflow template found on the '
                    'InvokeAI server.')
            graph = self._adapt_invoke_graph(
                graph, prompt, negative, width, height)
            graph = await self._apply_configured_model(base, disc, graph)
        queue_id = 'default'
        path = self._fill_path(disc['generate'], queue_id=queue_id)
        try:
            status, data = await self._invokeai_call(
                base, disc, 'POST', path,
                json_body={'batch': {'graph': graph, 'runs': 1}}, timeout=60)
        except Exception as exc:
            raise RuntimeError(
                f'Could not reach InvokeAI at {base}: '
                f'{type(exc).__name__}. Check the server, then retry.') from exc
        if status >= 400:
            detail = self._upstream_error(data, status)
            if status in (401, 403):
                detail = ('InvokeAI authentication failed — set a valid API '
                          'token in Settings → Image generation (InvokeAI). '
                          + detail)
            raise RuntimeError(f'InvokeAI rejected the image request ({status}): {detail}')
        item_ids = data.get('item_ids') if isinstance(data, dict) else None
        if not item_ids:
            raise RuntimeError('InvokeAI did not return a job id for this image.')
        if not disc.get('queue_item'):
            raise RuntimeError('InvokeAI queue status endpoint not found.')
        item_path = self._fill_path(
            disc['queue_item'], queue_id=queue_id, item_id=item_ids[0])
        for _attempt in range(72):
            await asyncio.sleep(5)
            try:
                pstatus, pdata = await self._invokeai_call(
                    base, disc, 'GET', item_path, timeout=30)
            except Exception:
                continue
            if pstatus >= 400:
                continue
            state = self._extract_job_state(pdata)
            if state['status'] == 'failed':
                raise RuntimeError(
                    state['error'] or 'Image generation failed on InvokeAI.')
            if state['status'] == 'completed' and state['images']:
                views = await self._persist_generated(
                    base, persist_key, prompt, negative,
                    state['images'], width, height)
                if views:
                    return views[0]
                raise RuntimeError('Generated image could not be saved.')
        raise RuntimeError(
            'Image generation timed out (InvokeAI did not finish in time). '
            'Retry this phase.')

    # -- pipeline phases --

    async def _campaign_persona_context(self):
        '''Configured (never hardcoded) identity/company/language from the
        persona settings stored in MongoDB. Empty lists/strings when the
        operator has not configured anything.'''
        try:
            persona = await self._persona_store().get_persona()
        except Exception:
            return [], '', ''
        company = persona.get('company') or {}
        lines = []
        for key, label in (('name', 'Company name'), ('role', 'About'),
                           ('notes', 'Notes')):
            value = self._campaign_clean_company_text(company.get(key))
            if value:
                lines.append(f'{label}: {value}')
        for fact in (company.get('facts') or []):
            fact = self._campaign_clean_company_text(fact)
            if fact:
                lines.append(f'Configured fact: {fact}')
        language = str(persona.get('language') or '').strip()
        bot_name = str(persona.get('name') or '').strip()
        return lines, language, bot_name

    async def _campaign_phase(self, cid, phase, doc) -> dict:
        prompt = doc.get('prompt') or ''
        instructions = doc.get('instructions') or ''
        phases = doc.get('phases') or {}
        extra = ''
        if instructions:
            extra += f'\nAdditional instructions from the user:\n{instructions}\n'
        if doc.get('reference_data'):
            extra += ('\nThe user also attached a reference image '
                      f'({doc.get("reference_name") or "reference"}); match its '
                      'style/subject where relevant.\n')
        if doc.get('logo_data'):
            extra += ('\nA real company logo image will be added separately '
                      'after generation; keep a clean, uncluttered top corner '
                      'and do not draw any logo or text in the image.\n')
        company_lines, persona_language, _bot_name = \
            await self._campaign_persona_context()
        company_block = ''
        if company_lines:
            company_block = ('\nConfigured company details (operator '
                             'settings — treat as verified):\n' +
                             '\n'.join(f'- {ln}' for ln in company_lines) + '\n')
        links = self._campaign_parse_links(doc.get('links'))
        links_block = self._campaign_links_block(links)

        def rag_knowledge_block(excerpts, max_len=400, limit=5):
            cleaned = []
            for item in excerpts or []:
                text = self._campaign_str(
                    item.get('text') if isinstance(item, dict) else item)
                text = text[:max_len].strip()
                if text:
                    cleaned.append(text)
            if not cleaned:
                return ''
            return ('\nCompany knowledge base excerpts (authoritative '
                    'company knowledge):\n' +
                    '\n'.join(f'- {t}' for t in cleaned[:limit]) + '\n')

        def knowledge_queries(brief=None):
            brief = brief or {}
            queries = []
            for q in (prompt, brief.get('product'), brief.get('objective'),
                      brief.get('audience')):
                q = self._campaign_str(q)
                if q and q not in queries:
                    queries.append(q)
            return queries

        if phase == 'understand':
            rag_facts = await self._campaign_rag_facts([prompt])
            knowledge = company_block + rag_knowledge_block(rag_facts) + \
                links_block
            data = await self._campaign_llm_json(
                'You are a senior advertising strategist. Analyse a '
                'promotional campaign request and return a brief. Configured '
                'company details and knowledge base excerpts are '
                'authoritative: resolve ambiguous names, abbreviations or '
                'product references from them rather than an unrelated '
                'industry, and never invent company facts. The post must have '
                'one clear motive a reader immediately understands.',
                f'User request: {prompt}{extra}{knowledge}\nIdentify the campaign '
                'objective, target audience, product/service, promotional '
                'angle and one key message. Return JSON keys: objective, '
                'audience, product, angle, key_message (short strings).',
                max_tokens=1200)
            return {k: self._campaign_str(data.get(k)) for k in
                    ('objective', 'audience', 'product', 'angle', 'key_message')}

        if phase == 'research':
            brief = (phases.get('understand') or {}).get('output') or {}
            queries = knowledge_queries(brief)
            rag_facts = await self._campaign_rag_facts(queries)
            web_facts = []
            if not rag_facts and not company_lines:
                # Fresh/external info only when no verified company
                # knowledge (RAG or configured settings) is available.
                web_facts = await self._campaign_web_facts(prompt)
            rag_block = '\n'.join(
                f"- {f['text'][:400]}" for f in rag_facts[:5]) or '(none found)'
            web_block = '\n'.join(
                f"- {f['text'][:250]}" for f in web_facts[:3]) or '(not used)'
            verified_block = ''
            if company_lines:
                verified_block += ('Configured company details:\n' +
                                   '\n'.join(f'- {ln}' for ln in company_lines) + '\n')
            verified_block += f'Company knowledge base (RAG):\n{rag_block}'
            data = await self._campaign_llm_json(
                'You separate verified company facts from external web '
                'information. Never invent features, pricing, offers or '
                'statistics. Verified facts must describe this company\'s '
                'actual business, not an unrelated industry.',
                f'Campaign request: {prompt}\nBrief: {json.dumps(brief)}\n\n'
                f'VERIFIED company facts:\n{verified_block}\n\n'
                f'EXTERNAL web information:\n{web_block}\n\n'
                'Return JSON keys verified_facts (list of strings, only '
                'from the verified blocks above), external_facts (list of strings, only from web, '
                'mark clearly as external), notes (one short string). If a '
                'source block is empty, its list must be empty.',
                max_tokens=2000)
            extracted = [self._campaign_clean_company_text(f) for f in
                         self._campaign_str_list(data.get('verified_facts'))]
            extracted = [f for f in extracted if f]
            authoritative = list(company_lines) + [
                f['text'][:300] for f in rag_facts]
            return {
                'verified_facts': extracted or authoritative,
                'external_facts': self._campaign_str_list(data.get('external_facts')) or
                    [f['text'][:300] for f in web_facts],
                'rag_excerpts': [f['text'][:600] for f in rag_facts[:5]],
                'notes': self._campaign_str(data.get('notes')),
                'rag_hits': len(rag_facts), 'web_used': bool(web_facts),
            }


        if phase == 'text':
            brief = (phases.get('understand') or {}).get('output') or {}
            research = (phases.get('research') or {}).get('output') or {}
            verified = [self._campaign_clean_company_text(f) for f in
                        self._campaign_str_list(research.get('verified_facts'))]
            verified = [f for f in verified if f]
            external = self._campaign_str_list(research.get('external_facts'))
            rag_excerpts = self._campaign_str_list(
                research.get('rag_excerpts'))
            if not rag_excerpts:
                rag_facts = await self._campaign_rag_facts(
                    knowledge_queries(brief))
                rag_excerpts = [f['text'][:600] for f in rag_facts[:5]]
            sections = []
            if company_lines:
                sections.append('Configured company details (authoritative — '
                                'use these):\n' +
                                '\n'.join(f'- {ln}' for ln in company_lines))
            rag_section = rag_knowledge_block(rag_excerpts)
            if rag_section:
                sections.append(rag_section.strip())
            if verified:
                sections.append('Verified company facts you MAY use:\n' +
                                '\n'.join(f'- {f}' for f in verified))
            if not sections:
                sections.append('Verified company facts you MAY use:\n'
                                '(none — do not invent any company features, '
                                'pricing or offers)')
            facts_block = '\n\n'.join(sections)
            if external:
                facts_block += ('\n\nExternal (unverified, general context '
                                'only):\n' +
                                '\n'.join(f'- {f}' for f in external))
            lang_phrase = self._campaign_language_phrase(persona_language)
            data = await self._campaign_llm_json(
                'You are a professional advertising copywriter. Write '
                f'polished promotional copy in {lang_phrase}. Company facts '
                'must come only from the authoritative details and verified '
                'facts given; never invent features, pricing, offers or '
                'statistics, and never switch the company into an unrelated '
                'industry. Write for a general audience: short sentences '
                '(under 18 words each), everyday words a 12-year-old can '
                'read, no jargon and no corporate buzzwords. Make the motive '
                'obvious in the first line — what this is, who it is for and '
                'what the reader gets. Add 3–6 relevant emojis naturally: '
                'at least one in the headline, one in the copy body and one '
                'in the CTA. Never write hashtags and never write URLs or '
                'domain names in any field; the exact links are appended '
                'automatically.',
                f'User request: {prompt}{extra}\nBrief: {json.dumps(brief)}\n\n'
                f'{facts_block}{links_block}\n\nReturn JSON keys: headline '
                '(short, punchy, may include one emoji), copy (2–4 short '
                'paragraphs of simple promotional text with emojis), benefits '
                '(list of 3–5 short benefit lines), cta (one clear call to '
                'action, may include an emoji). Do not return hashtags.',
                max_tokens=2000)
            headline = self._campaign_strip_urls(data.get('headline'))
            copy = self._campaign_strip_urls(data.get('copy'))
            cta = self._campaign_strip_urls(data.get('cta'))
            benefits = []
            for item in self._campaign_str_list(data.get('benefits')):
                item = self._campaign_strip_urls(item)
                if item:
                    benefits.append(item)
            if headline and not self._campaign_has_emoji(headline):
                headline += ' ✨'
            if copy and not self._campaign_has_emoji(copy):
                copy = '✨ ' + copy
            if cta and not self._campaign_has_emoji(cta):
                cta += ' ✨'
            return {'headline': headline, 'copy': copy,
                    'benefits': benefits, 'cta': cta}

        if phase == 'visual':
            brief = (phases.get('understand') or {}).get('output') or {}
            text_out = (phases.get('text') or {}).get('output') or {}
            research = (phases.get('research') or {}).get('output') or {}
            rag_excerpts = self._campaign_str_list(
                research.get('rag_excerpts'))
            if not rag_excerpts:
                rag_facts = await self._campaign_rag_facts(
                    knowledge_queries(brief))
                rag_excerpts = [f['text'][:600] for f in rag_facts[:5]]
            knowledge = company_block + rag_knowledge_block(rag_excerpts)
            data = await self._campaign_llm_json(
                'You are a visual creative director and image-prompt '
                'engineer for a text-to-image model. Create a rich, '
                'story-driven scene that a viewer understands at a glance — '
                'not an abstract diagram. Show the company\'s actual work, '
                'real people using the product or service, and the benefit in '
                'action. Include specific details: the main subject, clothing '
                'or uniform, tools and equipment, environment, background '
                'activity, time of day, weather, expressions, gestures and a '
                'clear focal point. The scene must explain the post without '
                'any words. Avoid glowing holograms, pyramids, charts, UI '
                'overlays, floating icons, screens full of writing, signs and '
                'gibberish text. The image must contain no text, letters, '
                'numbers, logos or brand marks at all; never describe '
                'typography, logos, posters or written labels. Leave a clean, '
                'uncluttered background area instead. The scene must reflect '
                'the company\'s actual business from the company details and '
                'knowledge base, never an unrelated industry.',
                f'Campaign request: {prompt}{extra}{knowledge}\nBrief: {json.dumps(brief)}\n'
                f'Promotional headline: {text_out.get("headline") or ""}\n'
                f'Main copy (for message context only, do not transcribe): '
                f'{(text_out.get("copy") or "")[:600]}\n\n'
                'Return JSON keys: image_prompt (one detailed prompt: main '
                'visual subject, storytelling/composition, background and '
                'environment, lighting and colour palette, camera '
                'perspective and framing arranged for a square 1:1 frame, '
                'clean uncluttered background area, visual style — make it '
                'concrete, human and specific; the image must contain no '
                'text or logo), negative_prompt (comma-separated things to '
                'avoid), style_notes (short string). Do not return '
                'aspect_ratio; campaign images are always square.',
                max_tokens=2000)
            return {
                'image_prompt': self._campaign_str(data.get('image_prompt')),
                'negative_prompt': self._campaign_str(data.get('negative_prompt')) or
                    'blurry, deformed, watermark, text, letters, logo, '
                    'abstract diagram, glowing hologram, pyramid, chart, '
                    'UI overlay, gibberish',
                'aspect_ratio': self.CAMPAIGN_IMAGE_SIZE,
                'style_notes': self._campaign_str(data.get('style_notes')),
            }

        if phase == 'image':
            visual = (phases.get('visual') or {}).get('output') or {}
            img_prompt = self._campaign_str(visual.get('image_prompt'))
            if not img_prompt:
                raise RuntimeError(
                    'No image prompt available — re-run Visual Prompt '
                    'Engineering first.')
            width, height = self._image_size(
                {'size': self.CAMPAIGN_IMAGE_SIZE})
            persist_key = f'campaign:{cid}:{secrets.token_hex(4)}'
            view = await self._campaign_generate_image(
                img_prompt, visual.get('negative_prompt') or '',
                width, height, persist_key)
            return {'image_id': view.get('id'), 'image_name': view.get('image_name'),
                    'width': width, 'height': height,
                    'image_prompt': img_prompt, 'job_id': persist_key}

        if phase == 'compile':
            text_out = (phases.get('text') or {}).get('output') or {}
            visual = (phases.get('visual') or {}).get('output') or {}
            image_out = (phases.get('image') or {}).get('output') or {}
            links = self._campaign_parse_links(doc.get('links'))
            final = {
                'headline': text_out.get('headline') or '',
                'copy': text_out.get('copy') or '',
                'benefits': text_out.get('benefits') or [],
                'cta': text_out.get('cta') or '',
                'links': links,
                'image_prompt': visual.get('image_prompt') or image_out.get('image_prompt') or '',
                'negative_prompt': visual.get('negative_prompt') or '',
                'image_id': image_out.get('image_id') or '',
                'image_source': image_out.get('image_source') or 'generated',
                'image_name': image_out.get('image_name') or '',
                'width': image_out.get('width'), 'height': image_out.get('height'),
            }
            await self._campaigns_coll().update_one(
                {'_id': str(cid)}, {'$set': {'final': final}})
            return {'headline': final['headline'],
                    'image_id': final['image_id'],
                    'image_source': final['image_source'],
                    'compiled_fields': ['headline', 'copy', 'benefits',
                                        'cta', 'links', 'image']}

        raise RuntimeError(f'Unknown campaign phase: {phase}')

    async def _run_campaign_pipeline(self, cid, start_idx: int = 0):
        cid = str(cid)
        if cid in self._campaign_running:
            return
        self._campaign_running.add(cid)
        try:
            doc = await self._campaign_doc(cid)
            if not doc:
                return
            await self._campaign_set_status(cid, 'generating')
            for idx in range(start_idx, len(self.CAMPAIGN_PHASES)):
                phase = self.CAMPAIGN_PHASES[idx]
                doc = await self._campaign_doc(cid) or doc
                await self._campaign_set_phase(cid, phase, 'processing')
                label = self.CAMPAIGN_PHASE_LABELS[phase]
                try:
                    output = await self._campaign_phase(cid, phase, doc)
                except Exception as exc:
                    message = str(exc)[:500] or f'{label} failed'
                    logger.warning('Campaign %s phase %s failed: %s',
                                   cid, phase, message)
                    await self._campaign_set_phase(
                        cid, phase, 'failed', error=message)
                    await self._campaign_set_status(cid, 'failed')
                    return
                await self._campaign_set_phase(
                    cid, phase, 'completed', output=output)
            await self._campaign_set_status(cid, 'ready')
        except Exception:
            logger.warning('Campaign pipeline crashed for %s', cid,
                           exc_info=True)
        finally:
            self._campaign_running.discard(cid)

    def _campaign_launch(self, cid, start_idx: int = 0):
        task = asyncio.get_running_loop().create_task(
            self._run_campaign_pipeline(cid, start_idx))
        self._campaign_tasks.add(task)
        task.add_done_callback(self._campaign_tasks.discard)
        return task

    async def _campaign_reset_phases(self, cid, start_idx: int):
        doc = await self._campaign_doc(cid)
        phases = dict(doc.get('phases') or {}) if doc else {}
        now = datetime.now(timezone.utc)
        for name in self.CAMPAIGN_PHASES[start_idx:]:
            phases[name] = {'status': 'pending', 'output': None, 'error': '',
                            'updated_at': now}
        await self._campaigns_coll().update_one(
            {'_id': str(cid)},
            {'$set': {'phases': phases,
                      'updated_at': now}})

    # -- campaign endpoints --

    @staticmethod
    def _campaign_decode_upload(value, field_label, max_bytes=4 * 1024 * 1024):
        '''Validate a {filename, data} upload (dataURL or base64). Returns
        the storage dict, or raises RuntimeError with a readable message.'''
        if not value:
            return None
        if isinstance(value, str):
            value = {'filename': '', 'data': value}
        if not isinstance(value, dict) or not value.get('data'):
            raise RuntimeError(f'{field_label} upload is invalid')
        try:
            raw = DashboardServer._decode_data(str(value['data']))
        except RuntimeError:
            raise RuntimeError(f'{field_label} upload could not be read') from None
        if len(raw) > max_bytes:
            raise RuntimeError(f'{field_label} is too large '
                               f'(max {max_bytes // 1024 // 1024} MB)')
        filename = str(value.get('filename') or '')
        content_type = str(value.get('content_type') or
                           mimetypes.guess_type(filename)[0] or '')
        if not content_type.startswith('image/'):
            content_type = content_type or 'image/png'
        return {'filename': filename, 'content_type': content_type,
                'data': base64.b64encode(raw).decode()}

    @staticmethod
    def _company_logo_url(stamp=None) -> str:
        return f'/api/company-logo/bytes?v={stamp or int(time.time() * 1000)}'

    async def _company_logo_raw(self):
        '''Saved company logo bytes from Filebase (preferred) or the legacy
        Mongo base64 meta copy. Returns (raw|None, filename, content_type).'''
        name = await self.db.get_meta('campaign_logo_name') or 'logo.png'
        ctype = await self.db.get_meta('campaign_logo_type') or ''
        key = (await self.db.get_meta('campaign_logo_key') or '').strip()
        if key:
            try:
                client = await self._media_storage_client()
                bucket = (await self.db.get_meta('campaign_logo_bucket') or '') \
                    or getattr(client, 'bucket', '')
                raw = await client.for_bucket(bucket).get_object(key)
                if raw:
                    return raw, name, ctype
            except Exception:
                logger.debug('Could not fetch company logo from storage',
                             exc_info=True)
        data = (await self.db.get_meta('campaign_logo_data') or '').strip()
        if data:
            try:
                return base64.b64decode(data), name, ctype
            except Exception:
                return None, name, ctype
        return None, name, ctype

    async def company_logo_info(self, request):
        raw, name, ctype = await self._company_logo_raw()
        if raw is None:
            return self._ok(saved=False, filename='', logo_url='')
        stamp = await self.db.get_meta('campaign_logo_updated') or ''
        return self._ok(
            saved=True, filename=name, content_type=ctype,
            logo_url=self._company_logo_url(stamp))

    async def company_logo_save(self, request):
        body = await self._json(request)
        try:
            upload = self._campaign_decode_upload(body, 'Company logo')
        except RuntimeError as exc:
            return self._fail(str(exc))
        if not upload:
            return self._fail('Choose a company logo file first')
        stamp = str(int(time.time() * 1000))
        filename = upload['filename'] or 'logo.png'
        ctype = upload['content_type']
        stored_filebase = False
        try:
            client = await self._media_storage_client()
            if client is not None and getattr(client, 'configured', False) \
                    and getattr(client, 'bucket', ''):
                key = f'company/logo-{stamp}-{filename}'
                await client.put_object(
                    key, base64.b64decode(upload['data']),
                    ctype or 'application/octet-stream')
                await self.db.set_meta('campaign_logo_key', key)
                await self.db.set_meta('campaign_logo_bucket', client.bucket)
                await self.db.set_meta('campaign_logo_storage', 'filebase')
                await self.db.set_meta('campaign_logo_data', '')
                stored_filebase = True
        except Exception:
            logger.warning('Filebase company logo put failed; keeping the '
                           'Mongo copy', exc_info=True)
        if not stored_filebase:
            await self.db.set_meta('campaign_logo_data', upload['data'])
            await self.db.set_meta('campaign_logo_key', '')
            await self.db.set_meta('campaign_logo_bucket', '')
            await self.db.set_meta('campaign_logo_storage', 'mongodb')
        await self.db.set_meta('campaign_logo_name', filename)
        await self.db.set_meta('campaign_logo_type', ctype)
        await self.db.set_meta('campaign_logo_updated', stamp)
        return self._ok(saved=True, filename=upload['filename'] or 'logo.png',
                       content_type=upload['content_type'],
                       logo_url=self._company_logo_url(stamp))

    async def company_logo_bytes(self, request):
        raw, _name, ctype = await self._company_logo_raw()
        if not raw:
            return self._fail('No company logo saved', 404)
        cleaned = self._campaign_logo_png_bytes(raw)
        if cleaned is not None:
            raw, ctype = cleaned, 'image/png'
        return web.Response(body=raw, content_type=ctype or 'image/png',
                            headers={'Cache-Control': 'private, max-age=300'})

    async def campaigns_create(self, request):
        body = await self._json(request)
        prompt = str(body.get('prompt') or '').strip()
        if not prompt:
            return self._fail('Describe what you want to promote first')
        try:
            reference = self._campaign_decode_upload(
                body.get('reference'), 'Reference image')
            logo = self._campaign_decode_upload(
                body.get('logo'), 'Logo')
        except RuntimeError as exc:
            return self._fail(str(exc))
        # Reuse the configured logo if none was uploaded with this campaign.
        if logo is None:
            logo_raw, meta_name, meta_type = await self._company_logo_raw()
            if logo_raw:
                try:
                    logo = self._campaign_decode_upload(
                        {'filename': meta_name, 'content_type': meta_type,
                         'data': base64.b64encode(logo_raw).decode()}, 'Logo')
                except RuntimeError:
                    logo = None
        now = datetime.now(timezone.utc)
        cid = secrets.token_hex(8)
        coll = self._campaigns_coll()
        while await coll.find_one({'_id': cid}):
            cid = secrets.token_hex(8)
        doc = {'_id': cid, 'prompt': prompt[:4000],
               'instructions': str(body.get('instructions') or '').strip()[:2000],
               'links': self._campaign_parse_links(body.get('links')),
               'status': 'generating', 'phases': self._campaign_new_phases(),
               'final': {}, 'approved_snapshot': None,
               'reference_data': reference['data'] if reference else None,
               'reference_name': reference['filename'] if reference else '',
               'reference_type': reference['content_type'] if reference else '',
               'logo_data': logo['data'] if logo else None,
               'logo_name': logo['filename'] if logo else '',
               'logo_type': logo['content_type'] if logo else '',
               'created_at': now, 'updated_at': now}
        await coll.insert_one(doc)
        self._campaign_launch(cid, 0)
        return self._ok(campaign=self._campaign_view(doc))

    async def campaigns_list(self, request):
        docs = [doc async for doc in self._campaigns_coll().find({})
                .sort('updated_at', -1).limit(100)]
        return self._ok(campaigns=[self._campaign_view(d, full=False)
                                   for d in docs])

    async def campaigns_get(self, request):
        doc = await self._campaign_doc(request.match_info['cid'])
        if not doc:
            return self._fail('Campaign not found', 404)
        return self._ok(campaign=self._campaign_view(doc))

    async def campaigns_update(self, request):
        '''Edit the final preview fields. Never regenerates text or image.'''
        body = await self._json(request)
        doc = await self._campaign_doc(request.match_info['cid'])
        if not doc:
            return self._fail('Campaign not found', 404)
        final = dict(doc.get('final') or {})
        final.pop('hashtags', None)
        for key in ('headline', 'copy', 'cta', 'image_prompt',
                    'negative_prompt'):
            if key in body:
                final[key] = self._campaign_str(body.get(key))
        if 'benefits' in body:
            final['benefits'] = self._campaign_str_list(body.get('benefits'))
        links = self._campaign_parse_links(
            body.get('links') if 'links' in body else
            (final.get('links') if 'links' in final else doc.get('links')))
        final['links'] = links
        # Keep phase outputs in sync with the edits so a later compile
        # (e.g. image-only regeneration) rebuilds `final` from the edited
        # draft instead of clobbering it with the original generation.
        phases = {}
        for name in self.CAMPAIGN_PHASES:
            entry = dict((doc.get('phases') or {}).get(name) or {})
            entry.setdefault('output', None)
            entry.setdefault('error', '')
            entry.setdefault('updated_at', None)
            phases[name] = entry
        text_out = phases['text'].get('output')
        if isinstance(text_out, dict):
            text_out.pop('hashtags', None)
            for key in ('headline', 'copy', 'benefits', 'cta'):
                if key in body:
                    text_out[key] = final.get(key)
            if 'links' in body:
                text_out['links'] = links
        visual_out = phases['visual'].get('output')
        if isinstance(visual_out, dict):
            for key in ('image_prompt', 'negative_prompt'):
                if key in body:
                    visual_out[key] = final.get(key)
        update = {'final': final, 'phases': phases, 'links': links,
                  'updated_at': datetime.now(timezone.utc)}
        if doc.get('status') == 'approved':
            # Edits after approval become a draft; the approved snapshot
            # stays untouched until the user approves again.
            update['status'] = 'ready'
        await self._campaigns_coll().update_one(
            {'_id': doc.get('_id')}, {'$set': update})
        doc.update(update)
        return self._ok(campaign=self._campaign_view(doc))

    async def campaigns_approve(self, request):
        doc = await self._campaign_doc(request.match_info['cid'])
        if not doc:
            return self._fail('Campaign not found', 404)
        final = dict(doc.get('final') or {})
        final.pop('hashtags', None)
        final['links'] = self._campaign_parse_links(
            final.get('links') if 'links' in final else doc.get('links'))
        if not (final.get('headline') or final.get('copy')) \
                or not (final.get('image_id') or final.get('image_source') == 'upload'):
            return self._fail(
                'This campaign is not ready to approve yet — generate the '
                'text and image first.')
        snapshot = dict(final)
        snapshot['image_url'] = self._campaign_image_url(str(doc['_id']), final)
        snapshot['approved_at'] = datetime.now(timezone.utc).isoformat()
        await self._campaigns_coll().update_one(
            {'_id': str(doc['_id'])},
            {'$set': {'approved_snapshot': snapshot, 'status': 'approved',
                      'updated_at': datetime.now(timezone.utc)}})
        doc['approved_snapshot'] = snapshot
        doc['status'] = 'approved'
        return self._ok(campaign=self._campaign_view(doc))

    async def _campaign_restart_from(self, request, start_idx: int):
        cid = request.match_info['cid']
        doc = await self._campaign_doc(cid)
        if not doc:
            return self._fail('Campaign not found', 404)
        if cid in self._campaign_running:
            return self._fail('This campaign is already generating', 409)
        await self._campaign_reset_phases(cid, start_idx)
        await self._campaign_set_status(cid, 'generating')
        self._campaign_launch(cid, start_idx)
        fresh = await self._campaign_doc(cid)
        return self._ok(campaign=self._campaign_view(fresh or doc))

    async def campaigns_retry(self, request):
        body = await self._json(request)
        phase = str(body.get('phase') or '').strip()
        if phase not in self.CAMPAIGN_PHASES:
            return self._fail('Unknown phase to retry')
        return await self._campaign_restart_from(
            request, self.CAMPAIGN_PHASES.index(phase))

    async def campaigns_regenerate(self, request):
        return await self._campaign_restart_from(request, 0)

    async def campaigns_image_regenerate(self, request):
        '''Re-run only the image (+ compile) using the (possibly edited)
        image prompt; promotional text is untouched.'''
        body = await self._json(request)
        cid = request.match_info['cid']
        doc = await self._campaign_doc(cid)
        if not doc:
            return self._fail('Campaign not found', 404)
        phases = doc.get('phases') or {}
        visual = dict((phases.get('visual') or {}).get('output') or {})
        if str(body.get('image_prompt') or '').strip():
            visual['image_prompt'] = str(body['image_prompt']).strip()
        if 'negative_prompt' in body:
            visual['negative_prompt'] = self._campaign_str(body.get('negative_prompt'))
        visual['aspect_ratio'] = self.CAMPAIGN_IMAGE_SIZE
        if not visual.get('image_prompt'):
            return self._fail(
                'No image prompt yet — run Visual Prompt Engineering first.')
        await self._campaign_set_phase(
            cid, 'visual', 'completed', output=visual)
        return await self._campaign_restart_from(
            request, self.CAMPAIGN_PHASES.index('image'))

    async def campaigns_image_upload(self, request):
        body = await self._json(request)
        cid = request.match_info['cid']
        doc = await self._campaign_doc(cid)
        if not doc:
            return self._fail('Campaign not found', 404)
        try:
            upload = self._campaign_decode_upload(
                {'filename': body.get('filename') or '',
                 'content_type': body.get('content_type') or '',
                 'data': body.get('data') or ''}, 'Image')
        except RuntimeError as exc:
            return self._fail(str(exc))
        if not upload:
            return self._fail('No image data received')
        final = dict(doc.get('final') or {})
        final.update({'image_source': 'upload',
                      'image_data': upload['data'],
                      'image_name': upload['filename'] or 'campaign-image',
                      'image_type': upload['content_type'],
                      'image_id': ''})
        now = datetime.now(timezone.utc)
        phases = {}
        for name in self.CAMPAIGN_PHASES:
            entry = dict((doc.get('phases') or {}).get(name) or {})
            entry.setdefault('output', None)
            entry.setdefault('error', '')
            entry.setdefault('updated_at', None)
            phases[name] = entry
        phases['image'].update({
            'status': 'completed', 'error': '', 'updated_at': now,
            'output': {'image_source': 'upload',
                       'image_name': final['image_name']}})
        phases['compile'].update({
            'status': 'completed', 'error': '', 'updated_at': now,
            'output': {'headline': final.get('headline') or '',
                       'image_source': 'upload'}})
        await self._campaigns_coll().update_one(
            {'_id': cid},
            {'$set': {'final': final, 'phases': phases,
                      'status': 'ready', 'updated_at': now}})
        self._image_cache_drop_prefix(f'camp:{cid}:')
        fresh = await self._campaign_doc(cid)
        return self._ok(campaign=self._campaign_view(fresh or doc))

    async def campaigns_duplicate(self, request):
        doc = await self._campaign_doc(request.match_info['cid'])
        if not doc:
            return self._fail('Campaign not found', 404)
        import copy as _copy
        new_doc = _copy.deepcopy(doc)
        cid = secrets.token_hex(8)
        coll = self._campaigns_coll()
        while await coll.find_one({'_id': cid}):
            cid = secrets.token_hex(8)
        now = datetime.now(timezone.utc)
        new_doc['_id'] = cid
        new_doc['approved_snapshot'] = None
        new_doc['status'] = 'ready' if new_doc.get('final') else 'draft'
        new_doc['created_at'] = now
        new_doc['updated_at'] = now
        await coll.insert_one(new_doc)
        return self._ok(campaign=self._campaign_view(new_doc))

    async def campaigns_delete(self, request):
        cid = request.match_info['cid']
        result = await self._campaigns_coll().delete_one({'_id': str(cid)})
        if not result.deleted_count:
            return self._fail('Campaign not found', 404)
        self._image_cache_drop_prefix(f'camp:{cid}:')
        return self._ok(deleted=True)

    async def _campaign_serve_bytes(self, request, field, type_field):
        doc = await self._campaign_doc(request.match_info['cid'])
        if not doc or not doc.get(field):
            return self._fail('File not found', 404)
        try:
            raw = base64.b64decode(doc[field])
        except Exception:
            return self._fail('File not found', 404)
        ctype = doc.get(type_field) or 'image/png'
        return web.Response(body=raw, content_type=ctype)

    async def campaigns_reference(self, request):
        return await self._campaign_serve_bytes(
            request, 'reference_data', 'reference_type')

    async def campaigns_logo(self, request):
        doc = await self._campaign_doc(request.match_info['cid'])
        if not doc or not doc.get('logo_data'):
            return self._fail('File not found', 404)
        try:
            raw = base64.b64decode(doc['logo_data'])
        except Exception:
            return self._fail('File not found', 404)
        ctype = doc.get('logo_type') or 'image/png'
        cleaned = self._campaign_logo_png_bytes(raw)
        if cleaned is not None:
            raw, ctype = cleaned, 'image/png'
        return web.Response(body=raw, content_type=ctype)

    @staticmethod
    def _campaign_logo_prepare(logo):
        '''RGBA logo ready to overlay: an opaque near-white background that
        touches the edges is flood-removed to transparent (interior white
        artwork on the badge itself is preserved), and empty transparent
        borders are trimmed so placement is tight. Returns (image, changed).
        '''
        from PIL import Image, ImageDraw
        img = logo.convert('RGBA')
        changed = False
        # Bound the (Python-level) flood-fill cost on slow CPUs: logos are
        # only ever displayed small, so work at a capped resolution.
        pixels = img.width * img.height
        if pixels > 900_000:
            scale = (900_000 / pixels) ** 0.5
            resample = getattr(Image, 'Resampling', Image).LANCZOS
            img = img.resize(
                (max(1, int(img.width * scale)),
                 max(1, int(img.height * scale))), resample)
            changed = True
        if img.getchannel('A').getextrema()[0] >= 250:
            corners = [img.getpixel((0, 0)),
                       img.getpixel((img.width - 1, 0)),
                       img.getpixel((0, img.height - 1)),
                       img.getpixel((img.width - 1, img.height - 1))]
            def _near_white(px):
                return px[0] >= 230 and px[1] >= 230 and px[2] >= 230
            if all(_near_white(px) for px in corners):
                original = img.copy()
                for xy in ((0, 0), (img.width - 1, 0),
                           (0, img.height - 1), (img.width - 1, img.height - 1)):
                    ImageDraw.floodfill(img, xy, (0, 0, 0, 0), thresh=40)
                hist = img.getchannel('A').histogram()
                transparent_px = sum(hist[:128])
                if transparent_px <= 0.92 * img.width * img.height:
                    changed = True
                else:
                    img = original
        bbox = img.getchannel('A').getbbox()
        if bbox and bbox != (0, 0, img.width, img.height):
            img = img.crop(bbox)
            changed = True
        return img, changed

    @staticmethod
    def _campaign_logo_png_bytes(raw: bytes):
        '''Cleaned/trimmed PNG bytes for serving a logo, or None when the
        original bytes are already fine (or anything fails). Results are
        cached by content hash so repeat serves don't re-clean.'''
        if not raw:
            return None
        cache = getattr(DashboardServer, '_logo_clean_cache', None)
        if cache is None:
            cache = DashboardServer._logo_clean_cache = OrderedDict()
        digest = None
        try:
            digest = hashlib.sha256(raw).hexdigest()
        except Exception:
            digest = None
        if digest is not None and digest in cache:
            cache.move_to_end(digest)
            return cache[digest]
        result = None
        try:
            from PIL import Image
            with Image.open(BytesIO(raw)) as im:
                prepared, changed = DashboardServer._campaign_logo_prepare(im)
                if changed:
                    out = BytesIO()
                    prepared.save(out, format='PNG')
                    result = out.getvalue()
        except Exception:
            result = None
        if digest is not None:
            cache[digest] = result
            while len(cache) > 4:
                cache.popitem(last=False)
        return result

    @staticmethod
    def _campaign_composite_logo(data, ctype, logo_b64, logo_type=''):
        '''Overlay the campaign's company logo at the top-left of the image
        sent to Telegram, matching the dashboard preview: the logo is pasted
        directly (no background card) with a soft drop shadow. Falls back to
        the original image if anything fails.'''
        if not data or not logo_b64:
            return data, ctype
        try:
            from PIL import Image, ImageFilter
            img = Image.open(BytesIO(data)).convert('RGBA')
            logo, _changed = DashboardServer._campaign_logo_prepare(
                Image.open(BytesIO(base64.b64decode(logo_b64))))
            if logo.width <= 0 or logo.height <= 0:
                return data, ctype
            w, h = img.size
            target_h = max(24, int(h * 0.12))
            target_w = max(1, int(logo.width * target_h / float(logo.height)))
            max_w = int(w * 0.34)
            if target_w > max_w:
                target_w = max_w
                target_h = max(1, int(logo.height * target_w
                                      / float(logo.width)))
            resample = getattr(Image, 'Resampling', Image).LANCZOS
            logo = logo.resize((target_w, target_h), resample)
            margin = max(10, int(min(w, h) * 0.03))
            shadow = Image.new('RGBA', logo.size, (0, 0, 0, 0))
            shadow.putalpha(
                logo.getchannel('A').point(lambda a: int(a * 0.35)))
            shadow = shadow.filter(
                ImageFilter.GaussianBlur(radius=max(2, int(target_h * 0.05))))
            img.alpha_composite(shadow, (margin + 2, margin + 3))
            img.alpha_composite(logo, (margin, margin))
            out = BytesIO()
            if str(ctype or '').lower() in ('image/jpeg', 'image/jpg',
                                            'image/webp'):
                img.convert('RGB').save(out, format='JPEG', quality=92)
                return out.getvalue(), 'image/jpeg'
            img.save(out, format='PNG')
            return out.getvalue(), 'image/png'
        except Exception:
            return data, ctype

    def _staged_coll(self):
        return self.db.collection(self.STAGED_MEDIA)

    async def _persist_staged_media(self, area: str, token: str, data: bytes,
                                    filename: str, ctype: str, kind: str) -> str:
        '''Persist staged bytes so the token survives restarts: Filebase
        first, Mongo GridFS fallback. Returns the storage used
        ('filebase' | 'gridfs' | 'memory').'''
        await self._cleanup_stale_staged()
        doc = {'_id': f'{area}:{token}', 'area': area, 'token': token,
               'filename': filename, 'content_type': ctype or '',
               'kind': kind, 'size': len(data),
               'created_at': datetime.now(timezone.utc)}
        client = None
        try:
            client = await self._media_storage_client()
        except Exception:
            logger.debug('Media storage client unavailable for staging',
                         exc_info=True)
        if client is not None and getattr(client, 'configured', False) \
                and getattr(client, 'bucket', ''):
            key = f'{area}/{token}/{filename}'
            try:
                await client.put_object(key, data, ctype or 'application/octet-stream')
                doc.update({'storage': 'filebase', 'bucket': client.bucket,
                            'key': key})
                await self._staged_coll().update_one(
                    {'_id': doc['_id']}, {'$set': doc}, upsert=True)
                return 'filebase'
            except Exception:
                logger.warning('Filebase staging put failed for %s; '
                               'falling back to MongoDB GridFS', token,
                               exc_info=True)
        gridfs_name = f'{area}-{token}'
        try:
            await self.db.put_document(
                'broadcast-staged', gridfs_name, data,
                content_type=ctype or None, source='broadcast-staged',
                replace=True, register=False)
            doc.update({'storage': 'gridfs', 'gridfs_name': gridfs_name})
            await self._staged_coll().update_one(
                {'_id': doc['_id']}, {'$set': doc}, upsert=True)
            return 'gridfs'
        except Exception:
            logger.warning('Persistent staging failed for %s; token will '
                           'live in memory only', token, exc_info=True)
            return 'memory'

    async def _load_staged_media(self, area: str, token: str) -> dict | None:
        '''Load persisted staged bytes (Filebase or GridFS) by token.'''
        if not token:
            return None
        try:
            doc = await self._staged_coll().find_one({'_id': f'{area}:{token}'})
        except Exception:
            logger.debug('Could not load staged media registry', exc_info=True)
            return None
        if not doc:
            return None
        created = doc.get('created_at')
        try:
            age_days = (datetime.now(timezone.utc) - created).days \
                if isinstance(created, datetime) else 0
        except Exception:
            age_days = 0
        if age_days > self.STAGED_TTL_DAYS:
            await self._delete_staged_media(area, token)
            return None
        data = None
        if doc.get('storage') == 'filebase' and doc.get('key'):
            try:
                client = await self._media_storage_client()
                bucket = doc.get('bucket') or getattr(client, 'bucket', '')
                data = await client.for_bucket(bucket).get_object(doc['key'])
            except Exception:
                logger.warning('Filebase staged fetch failed for %s', token,
                               exc_info=True)
        if data is None and doc.get('storage') == 'gridfs':
            try:
                data = await self.db.get_document(
                    'broadcast-staged', doc.get('gridfs_name') or f'{area}-{token}')
            except Exception:
                logger.debug('GridFS staged fetch failed', exc_info=True)
        if not data:
            return None
        return {'data': data, 'filename': doc.get('filename') or 'media',
                'content_type': doc.get('content_type') or '',
                'kind': doc.get('kind') or 'photo'}

    async def _delete_staged_media(self, area: str, token: str) -> None:
        if not token:
            return
        try:
            doc = await self._staged_coll().find_one(
                {'_id': f'{area}:{token}'})
            await self._staged_coll().delete_one({'_id': f'{area}:{token}'})
        except Exception:
            return
        if not doc:
            return
        try:
            if doc.get('storage') == 'filebase' and doc.get('key'):
                client = await self._media_storage_client()
                bucket = doc.get('bucket') or getattr(client, 'bucket', '')
                await client.for_bucket(bucket).delete_object(doc['key'])
            elif doc.get('storage') == 'gridfs':
                await self.db.delete_document(
                    'broadcast-staged',
                    doc.get('gridfs_name') or f'{area}-{token}')
        except Exception:
            logger.debug('Could not delete persisted staged media %s', token,
                         exc_info=True)

    async def _cleanup_stale_staged(self) -> None:
        '''Drop persisted staged media older than the TTL (best effort).'''
        try:
            from datetime import timedelta

            cutoff = datetime.now(timezone.utc) - timedelta(days=self.STAGED_TTL_DAYS)
            stale = [doc async for doc in self._staged_coll().find(
                {'created_at': {'$lt': cutoff}}).limit(50)]
        except Exception:
            return
        for doc in stale:
            await self._delete_staged_media(
                str(doc.get('area') or ''), str(doc.get('token') or ''))

    async def _resolve_staged_media(self, token: str) -> dict | None:
        '''Broadcast upload bytes: RAM first, then persisted storage.'''
        if not token:
            return None
        item = self._broadcast_media.get(token)
        if item is not None and item.get('data') is not None:
            return item
        loaded = await self._load_staged_media('broadcast-staged', token)
        if loaded is not None:
            self._broadcast_media[token] = {**loaded, 'ts': time.monotonic()}
        return loaded

    async def _resolve_ai_image(self, token: str) -> bytes | None:
        '''Generated-image bytes: RAM first, then persisted storage.'''
        if not token:
            return None
        raw = self._ai_images.get(token)
        if raw:
            return raw
        loaded = await self._load_staged_media('ai-images', token)
        if loaded is not None and loaded.get('data'):
            self._ai_images[token] = loaded['data']
            return loaded['data']
        return None

    async def _stage_broadcast_data(self, data, filename, ctype, kind=None) -> dict:
        '''Stage bytes for the broadcast composer and persist them so the
        token survives bot restarts (Filebase first, GridFS fallback). The
        RAM cache is only a fast path now; eviction never loses media.'''
        kind = kind or ('photo' if str(ctype or '').startswith('image/')
                        else 'document')
        now = time.monotonic()
        total = sum(len(item.get('data') or b'')
                    for item in self._broadcast_media.values())
        while self._broadcast_media and (
                len(self._broadcast_media) >= 40
                or total + len(data) > 96 * 1024 * 1024):
            key = next(iter(self._broadcast_media))
            total -= len(self._broadcast_media[key].get('data') or b'')
            self._broadcast_media.pop(key, None)
        token = secrets.token_hex(12)
        self._broadcast_media[token] = {
            'data': data, 'filename': filename,
            'content_type': ctype, 'kind': kind, 'ts': now}
        storage = await self._persist_staged_media(
            'broadcast-staged', token, data, filename, ctype or '', kind)
        return {'media_token': token, 'filename': filename,
                'content_type': ctype, 'kind': kind, 'size': len(data),
                'storage': storage}

    async def _campaign_snap_image_bytes(self, snap: dict):
        '''Final campaign image bytes from Filebase (migrated) or the legacy
        base64 copy in the document. Returns (bytes, content_type) | None.'''
        if not snap:
            return None
        if snap.get('image_key'):
            try:
                client = await self._media_storage_client()
                bucket = snap.get('image_bucket') or getattr(client, 'bucket', '')
                raw = await client.for_bucket(bucket).get_object(snap['image_key'])
                if raw:
                    return raw, snap.get('image_type') or 'image/png'
            except Exception:
                logger.debug('Could not fetch campaign image from storage',
                             exc_info=True)
        if snap.get('image_data'):
            try:
                raw = base64.b64decode(snap['image_data'])
            except Exception:
                return None
            if raw:
                return raw, snap.get('image_type') or 'image/png'
        return None

    async def _maybe_migrate_campaign_image(self, cid: str, final: dict,
                                            raw: bytes, ctype: str) -> None:
        '''Move a legacy base64 campaign image to Filebase (best effort).'''
        if not cid or not raw or (final or {}).get('image_key'):
            return
        try:
            client = await self._media_storage_client()
            if client is None or not getattr(client, 'configured', False) \
                    or not getattr(client, 'bucket', ''):
                return
            ext = {'image/png': '.png', 'image/jpeg': '.jpg',
                   'image/webp': '.webp'}.get(str(ctype or '').casefold(), '.png')
            key = f'campaigns/{cid}/image{ext}'
            await client.put_object(key, raw, ctype or 'image/png')
            await self._campaigns_coll().update_one(
                {'_id': str(cid)},
                {'$set': {'final.image_key': key,
                          'final.image_bucket': client.bucket,
                          'final.image_storage': 'filebase',
                          'final.image_data': ''}})
        except Exception:
            logger.debug('Campaign image migration skipped', exc_info=True)

    async def campaigns_image_stage(self, request):
        '''Stage a campaign's final image (generated or uploaded) for the
        broadcast composer — "Use in broadcast" on a campaign card.'''
        doc = await self._campaign_doc(request.match_info['cid'])
        final = (doc or {}).get('final') or {}
        snap = dict(final)
        if doc and doc.get('approved_snapshot'):
            # Broadcasting uses the approved version when one exists.
            snap = {**final, **doc['approved_snapshot']}
        try:
            fetched = await self._campaign_snap_image_bytes(snap)
            if fetched is not None:
                data, ctype = fetched
                filename = str(snap.get('image_name') or 'campaign-image') \
                    .rsplit('/', 1)[-1]
            elif snap.get('image_id'):
                gen = await self._generated_record(snap['image_id'])
                if not gen:
                    return self._fail('Campaign image not found', 404)
                base = gen.get('base_url') or ''
                disc = await self._invokeai_discover(base) if base else None
                if not disc:
                    base, disc, _c = await self._invokeai_resolve()
                data, ctype = await self._invokeai_fetch_bytes(
                    base, disc, gen.get('image_name') or '')
                filename = str(gen.get('image_name') or 'generated-image') \
                    .rsplit('/', 1)[-1]
            else:
                return self._fail(
                    'This campaign has no image to broadcast yet', 404)
        except Exception as exc:
            return self._fail(str(exc), 502)
        if doc and doc.get('logo_data'):
            data, ctype = self._campaign_composite_logo(
                data, ctype, doc.get('logo_data'), doc.get('logo_type') or '')
        return self._ok(**await self._stage_broadcast_data(data, filename, ctype))

    async def campaigns_image_bytes(self, request):
        cid = str(request.match_info['cid'])
        width = self._image_width(request)
        cache_key = f'camp:{cid}:w{width}'
        cached = self._image_cache_get(cache_key)
        if cached is not None:
            data, ctype = cached['data'], cached['ctype']
        else:
            doc = await self._campaign_doc(cid)
            final = (doc or {}).get('final') or {}
            if not doc or not (final.get('image_data') or final.get('image_key')):
                return self._fail('Image not found', 404)
            fetched = await self._campaign_snap_image_bytes(final)
            if fetched is None:
                return self._fail('Image not found', 404)
            raw, raw_type = fetched
            if final.get('image_data') and not final.get('image_key'):
                await self._maybe_migrate_campaign_image(cid, final, raw, raw_type)
            data, ctype = await asyncio.to_thread(
                self._image_resize, raw, raw_type, width)
            self._image_cache_put(
                cache_key, {'data': data, 'ctype': ctype})
        return self._image_http_response(request, data, ctype, cache_key)

    # ---- welcome messages (private + per-group) ----

    def _welcome_view(self, cfg: dict) -> dict:
        media = cfg.get('media') if isinstance(cfg.get('media'), dict) else None
        return {'enabled': bool(cfg.get('enabled')),
                'text': cfg.get('text') or '',
                'button_label': cfg.get('button_label')
                or welcome_mod.DEFAULT_GROUP_BUTTON,
                # Light reads exclude media.data; filename/content_type
                # metadata still proves media is configured.
                'has_media': bool(media and (media.get('data')
                                             or media.get('filename')
                                             or media.get('content_type'))),
                'media_filename': (media or {}).get('filename') or '',
                'media_content_type': (media or {}).get('content_type') or ''}

    def _welcome_media_from_body(self, body: dict) -> dict | None:
        media = body.get('media')
        if not media:
            return None
        if isinstance(media, str):
            media = {'data': media}
        if not isinstance(media, dict) or not media.get('data'):
            raise RuntimeError('Media upload is invalid')
        try:
            raw = self._decode_data(str(media['data']))
        except RuntimeError:
            raise RuntimeError('Media upload could not be read') from None
        if len(raw) > 10 * 1024 * 1024:
            raise RuntimeError('Media is too large (max 10 MB)')
        filename = os.path.basename(str(media.get('filename') or 'welcome-media'))
        content_type = str(media.get('content_type') or
                           mimetypes.guess_type(filename)[0] or '')
        if not content_type:
            content_type = 'image/gif' if filename.casefold().endswith('.gif') \
                else 'application/octet-stream'
        return {'filename': filename, 'content_type': content_type,
                'data': base64.b64encode(raw).decode()}

    async def _welcome_apply_media(self, body: dict, current: dict) -> dict:
        if body.get('media'):
            return self._welcome_media_from_body(body)
        if body.get('clear_media'):
            return None
        return current.get('media')

    async def welcome_private(self, request):
        if request.method == 'GET':
            return self._ok(**self._welcome_view(
                await welcome_mod.get_private_welcome_light(self.db)))
        body = await self._json(request)
        current = await welcome_mod.get_private_welcome(self.db)
        try:
            media = await self._welcome_apply_media(body, current)
        except RuntimeError as exc:
            return self._fail(str(exc))
        cfg = {'enabled': bool(body.get('enabled', current['enabled'])),
               'text': str(body.get('text', current['text']) or '')[:4096],
               'media': media}
        await self.db.set_setting(welcome_mod.PRIVATE_WELCOME_KEY, cfg)
        return self._ok(**self._welcome_view(cfg))

    async def welcome_private_media(self, request):
        cfg = await welcome_mod.get_private_welcome(self.db)
        media = cfg.get('media') or {}
        if not media.get('data'):
            return self._fail('No media configured', 404)
        try:
            raw = base64.b64decode(media['data'])
        except Exception:
            return self._fail('No media configured', 404)
        return web.Response(body=raw,
                            content_type=media.get('content_type')
                            or 'application/octet-stream')

    async def welcome_group(self, request):
        if request.method == 'GET':
            chat_id = str(request.query.get('chat_id') or '').strip()
            if not chat_id:
                return self._fail('chat_id is required')
            doc = await welcome_mod.get_group_welcome_light(
                self.db, chat_id) or {}
            return self._ok(chat_id=chat_id, **self._welcome_view(doc))
        body = await self._json(request)
        chat_id = str(body.get('chat_id') or '').strip()
        if not chat_id:
            return self._fail('chat_id is required')
        current = await welcome_mod.get_group_welcome(self.db, chat_id) or {}
        try:
            media = await self._welcome_apply_media(body, current)
        except RuntimeError as exc:
            return self._fail(str(exc))
        label = str(body.get('button_label')
                    or current.get('button_label')
                    or welcome_mod.DEFAULT_GROUP_BUTTON).strip() \
            or welcome_mod.DEFAULT_GROUP_BUTTON
        doc = {'_id': chat_id,
               'enabled': bool(body.get('enabled', current.get('enabled'))),
               'text': str(body.get('text', current.get('text') or ''))[:4096],
               'button_label': label[:64],
               'media': media,
               'updated_at': datetime.now(timezone.utc)}
        await self.db.collection(welcome_mod.GROUP_WELCOMES).update_one(
            {'_id': chat_id}, {'$set': doc}, upsert=True)
        return self._ok(chat_id=chat_id, **self._welcome_view(doc))

    async def welcome_group_media(self, request):
        chat_id = str(request.query.get('chat_id') or '').strip()
        doc = await welcome_mod.get_group_welcome(self.db, chat_id) \
            if chat_id else None
        media = ((doc or {}).get('media') or {})
        if not media.get('data'):
            return self._fail('No media configured', 404)
        try:
            raw = base64.b64decode(media['data'])
        except Exception:
            return self._fail('No media configured', 404)
        return web.Response(body=raw,
                            content_type=media.get('content_type')
                            or 'application/octet-stream')

    # ---- quick replies (instant answers for repeated questions) ----

    @staticmethod
    def _quick_view(doc: dict) -> dict:
        return {'id': str(doc.get('_id')),
                'triggers': doc.get('triggers') or [],
                'variants': doc.get('variants') or [],
                'category': doc.get('category') or '',
                'enabled': bool(doc.get('enabled', True)),
                'status': doc.get('status') or 'approved',
                'priority': int(doc.get('priority') or 0),
                'usage_count': int(doc.get('usage_count') or 0),
                'last_used_at': _json_safe(doc.get('last_used_at')),
                'created_from': doc.get('created_from') or 'manual',
                'source_count': int(doc.get('source_count') or 0),
                'created_at': _json_safe(doc.get('created_at')),
                'updated_at': _json_safe(doc.get('updated_at'))}

    async def _quick_doc(self, rid):
        coll = self.db.collection(quick_mod.COLLECTION)
        doc = await coll.find_one({'_id': str(rid)})
        if doc is None:
            # Older suggestion docs may carry a BSON ObjectId _id.
            try:
                from bson import ObjectId
                doc = await coll.find_one({'_id': ObjectId(str(rid))})
            except Exception:
                doc = None
        return doc

    async def quick_replies_list(self, request):
        docs = [doc async for doc in self.db.collection(
            quick_mod.COLLECTION).find({})]
        docs.sort(key=lambda d: str(d.get('updated_at')
                                    or d.get('created_at') or ''),
                  reverse=True)
        return self._ok(replies=[self._quick_view(d) for d in docs])

    async def quick_replies_create(self, request):
        body = await self._json(request)
        triggers = quick_mod.clean_lines(body.get('triggers'))
        variants = quick_mod.clean_lines(body.get('variants'))
        if not triggers or not variants:
            return self._fail(
                'Add at least one trigger question and one answer variant')
        now = datetime.now(timezone.utc)
        doc = {'triggers': triggers, 'variants': variants,
               'category': str(body.get('category') or '').strip()[:60],
               'enabled': bool(body.get('enabled', True)),
               'status': str(body.get('status') or 'approved').strip()
               .casefold(),
               'priority': int(body.get('priority') or 0),
               'usage_count': 0, 'last_used_at': None,
               'created_from': 'manual', 'source_count': 0,
               'created_at': now, 'updated_at': now}
        if doc['status'] not in ('approved', 'draft'):
            doc['status'] = 'approved'
        rid = secrets.token_hex(8)
        coll = self.db.collection(quick_mod.COLLECTION)
        while await coll.find_one({'_id': rid}):
            rid = secrets.token_hex(8)
        doc['_id'] = rid
        await coll.insert_one(doc)
        return self._ok(reply=self._quick_view(doc))

    async def quick_replies_suggest(self, request):
        created = await quick_mod.suggest_from_history(self.db)
        return self._ok(created=[self._quick_view(d) for d in created],
                        count=len(created))

    async def quick_replies_update(self, request):
        doc = await self._quick_doc(request.match_info['rid'])
        if not doc:
            return self._fail('Quick reply not found', 404)
        body = await self._json(request)
        update = {'updated_at': datetime.now(timezone.utc)}
        if 'triggers' in body:
            triggers = quick_mod.clean_lines(body.get('triggers'))
            if not triggers:
                return self._fail('At least one trigger question is required')
            update['triggers'] = triggers
        if 'variants' in body:
            variants = quick_mod.clean_lines(body.get('variants'))
            if not variants:
                return self._fail('At least one answer variant is required')
            update['variants'] = variants
        if 'category' in body:
            update['category'] = str(body.get('category') or '').strip()[:60]
        if 'enabled' in body:
            update['enabled'] = bool(body.get('enabled'))
        if 'priority' in body:
            try:
                update['priority'] = int(body.get('priority') or 0)
            except (TypeError, ValueError):
                return self._fail('priority must be a number')
        await self.db.collection(quick_mod.COLLECTION).update_one(
            {'_id': doc.get('_id')}, {'$set': update})
        doc.update(update)
        return self._ok(reply=self._quick_view(doc))

    async def quick_replies_approve(self, request):
        doc = await self._quick_doc(request.match_info['rid'])
        if not doc:
            return self._fail('Quick reply not found', 404)
        if not (doc.get('triggers') or []) or not (doc.get('variants') or []):
            return self._fail(
                'Add a trigger question and an answer variant before approving')
        update = {'status': 'approved', 'enabled': True,
                  'updated_at': datetime.now(timezone.utc)}
        await self.db.collection(quick_mod.COLLECTION).update_one(
            {'_id': doc.get('_id')}, {'$set': update})
        doc.update(update)
        return self._ok(reply=self._quick_view(doc))

    async def quick_replies_toggle(self, request):
        doc = await self._quick_doc(request.match_info['rid'])
        if not doc:
            return self._fail('Quick reply not found', 404)
        body = await self._json(request)
        update = {'enabled': bool(body.get('enabled', not doc.get('enabled'))),
                  'updated_at': datetime.now(timezone.utc)}
        await self.db.collection(quick_mod.COLLECTION).update_one(
            {'_id': doc.get('_id')}, {'$set': update})
        doc.update(update)
        return self._ok(reply=self._quick_view(doc))

    async def quick_replies_delete(self, request):
        rid = str(request.match_info['rid'])
        doc = await self._quick_doc(rid)
        if not doc:
            return self._fail('Quick reply not found', 404)
        coll = self.db.collection(quick_mod.COLLECTION)
        result = await coll.delete_one({'_id': doc.get('_id')})
        if not result.deleted_count:
            return self._fail('Quick reply not found', 404)
        await self.db.collection(quick_mod.USAGE_COLLECTION).delete_many(
            {'entry_id': rid})
        return self._ok(deleted=True)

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
        synced = 0
        if body.get('set_default'):
            self.cfg.default_model = name
            services.registry.default = name
            await self._overrides_update(default_model=name)
            # New default is global: every other bot account picks it up live.
            synced = await self._propagate_models_to_all_bots()
        return self._ok(model=name, user_id=uid, bots_synced=synced + 1)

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
        # One key per link: every model served from the same base_url
        # shares this key, so all users on those models use identical
        # credentials until someone explicitly changes a model's key.
        link = (spec.base_url or '').rstrip('/')
        affected = [m for m in self.cfg.models
                    if m is spec or (link and (m.base_url or '').rstrip('/') == link)]
        for model in affected:
            model.api_key = key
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
        # Persist into the saved model specs too: without this the key
        # only lives in memory (and .env) and a restart restores the old
        # per-model key from the overrides.
        overrides = await load_overrides(self.db)
        affected_names = {m.name for m in affected}
        changed = False
        for entry in overrides.get('models') or []:
            if isinstance(entry, dict) and entry.get('name') in affected_names:
                entry['api_key'] = key
                changed = True
        if changed:
            await save_overrides(self.db, overrides)
        await self._rebuild_services()
        synced = await self._propagate_models_to_all_bots()
        return self._ok(model=name, configured=bool(key),
                        shared_with=[m.name for m in affected],
                        bots_synced=synced + 1)

    async def model_connect(self, request):
        '''Add/update an OpenAI-compatible model purely from the dashboard.'''
        from sirchatalot.config import ModelSpec
        body = await self._json(request)
        model_id = str(body.get('model', '')).strip()
        base_url = str(body.get('base_url', '')).strip()
        name = str(body.get('name') or 'local').strip()
        existing = next((m for m in self.cfg.models if m.name == name), None)
        # Same endpoint + model id under a different name = a rename of
        # that model (see below); its saved key carries over.
        renamed_from = next(
            (m for m in self.cfg.models
             if m.name != name and m.model == model_id and base_url
             and (m.base_url or '').rstrip('/') == base_url.rstrip('/')),
            None)
        provided_key = str(body.get('api_key') or '').strip()
        # Same-link sharing: a model on an endpoint that already has a
        # saved key inherits it, even under a different model id, so the
        # same API key + link details serve every model/user by default.
        same_link_key = next(
            (m.api_key for m in self.cfg.models
             if base_url and m.api_key and m.api_key != 'not-needed'
             and (m.base_url or '').rstrip('/') == base_url.rstrip('/')),
            '')
        key = provided_key or (existing.api_key if existing else '') \
            or (renamed_from.api_key if renamed_from else '') \
            or same_link_key or 'not-needed'
        # The connect form has no chat-template-kwargs field: preserve the
        # saved spec's kwargs instead of wiping them to {} (losing e.g.
        # enable_thinking=false made every reply 3x slower).
        kwargs_in = body.get('chat_template_kwargs')
        if isinstance(kwargs_in, dict):
            template_kwargs = kwargs_in
        elif existing is not None:
            template_kwargs = dict(existing.chat_template_kwargs or {})
        elif renamed_from is not None:
            template_kwargs = dict(renamed_from.chat_template_kwargs or {})
        else:
            template_kwargs = {}
        parsed = urlsplit(base_url)
        if not model_id or parsed.scheme not in ('http', 'https') or not parsed.netloc:
            return self._fail('A valid endpoint URL and model name are required')
        try:
            spec = ModelSpec.model_validate({
                'name': name, 'model': model_id, 'base_url': base_url,
                'api_key': key,
                'vision': bool(body.get('vision', False)),
                'tools': bool(body.get('tools', True)),
                'chat_template_kwargs': template_kwargs,
                'prompt_price': float(body.get('prompt_price', 0) or 0),
                'completion_price': float(body.get('completion_price', 0) or 0),
            })
        except Exception:
            return self._fail('Invalid model settings')
        # A rename replaces the old entry in place instead of leaving a
        # stale duplicate that would resurface as the "current" model
        # after a refresh/restart.
        if renamed_from is not None:
            self.cfg.models = [m for m in self.cfg.models
                               if m.name != renamed_from.name]
            if self.cfg.default_model == renamed_from.name:
                self.cfg.default_model = name
        use_default = body.get('set_default', True) is not False
        self.cfg.models = [m for m in self.cfg.models if m.name != name] + [spec]
        # An explicitly provided key updates every sibling model on the
        # same link too (live specs; persisted entries below).
        if provided_key and base_url:
            for sibling in self.cfg.models:
                if sibling.name != name \
                        and (sibling.base_url or '').rstrip('/') == base_url.rstrip('/'):
                    sibling.api_key = key
        if use_default:
            self.cfg.default_model = name
            services = self._services()
            if services is not None:
                services.registry.default = name
        overrides = await load_overrides(self.db)
        custom = [m for m in overrides.get('models', [])
                  if m.get('name') != name
                  and (renamed_from is None
                       or m.get('name') != renamed_from.name)]
        if provided_key and base_url:
            for entry in custom:
                if isinstance(entry, dict) \
                        and (entry.get('base_url') or '').rstrip('/') == base_url.rstrip('/'):
                    entry['api_key'] = key
        data = spec.model_dump()
        data['default'] = use_default
        custom.append(data)
        overrides['models'] = custom
        if use_default or (renamed_from is not None
                            and self.cfg.default_model == name):
            overrides['default_model'] = name
        await save_overrides(self.db, overrides)
        await self._rebuild_services()
        # Shared link: every other bot account reflects this update live.
        synced = await self._propagate_models_to_all_bots()
        return self._ok(model=name, endpoint=base_url,
                        default=self.cfg.default_model, bots_synced=synced + 1)

    async def model_test(self, request):
        '''Verify an OpenAI-compatible endpoint/model without saving it.'''
        import aiohttp
        body = await self._json(request)
        # The Settings live indicator auto-tests with an empty body every
        # tick; cache those results (explicit tests always run fresh).
        auto_test = not (body.get('base_url') or body.get('model')
                         or body.get('api_key'))
        base_url = str(body.get('base_url', '')).strip().rstrip('/')
        model_id = str(body.get('model', '')).strip()
        key = str(body.get('api_key', '')).strip()
        if not base_url or not model_id:
            # No explicit target: fall back to the currently active model
            # (used by the Settings live indicator + Test connection).
            services = self._services()
            if services is not None:
                try:
                    spec = await services.registry.spec_for_user(
                        ADMIN_CHAT_USER_ID)
                    base_url = base_url or (spec.base_url or '').rstrip('/')
                    model_id = model_id or spec.model
                    if not key:
                        key = spec.api_key or ''
                except Exception:
                    pass
        parsed = urlsplit(base_url)
        if not model_id or parsed.scheme not in ('http', 'https') or not parsed.netloc:
            return self._fail('A valid endpoint URL and model name are required')
        cache_key = (self._cache_bot_key(), base_url, model_id, (key or '')[-4:])
        if auto_test:
            hit = self._model_test_cache.get(cache_key)
            if hit and time.monotonic() - hit[0] < 90:
                return self._ok(**hit[1])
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
        except Exception as exc:
            payload = {'ok': False, 'connected': False, 'model': model_id,
                       'base_url': base_url,
                       'error': f'Could not reach the endpoint ({type(exc).__name__})'}
            if auto_test:
                self._model_test_cache[cache_key] = (time.monotonic(), payload)
            return self._ok(**payload)
        ids = [m.get('id') for m in (data.get('data') or [])
               if isinstance(m, dict)]
        payload = {'ok': True, 'connected': status < 400, 'http_status': status,
                   'models': ids, 'model': model_id, 'base_url': base_url,
                   'found': model_id in ids}
        if auto_test:
            self._model_test_cache[cache_key] = (time.monotonic(), payload)
        return self._ok(**payload)

    # ---- media storage (any S3-compatible API, configured from the UI) ----

    async def _media_storage_stored(self) -> dict:
        overrides = await load_overrides(self.db)
        stored = overrides.get('media_storage')
        return stored if isinstance(stored, dict) else {}

    async def _media_storage_client(self, body: dict | None = None):
        from sirchatalot.storage import client_from_settings, decrypt_settings, merge_settings
        stored = await self._media_storage_stored()
        settings = decrypt_settings(merge_settings(stored, body)) if body else decrypt_settings(stored)
        return client_from_settings(settings)

    async def media_storage(self, request):
        from sirchatalot.storage import (DEFAULT_BUCKET, StorageError,
                                         S3Storage, merge_settings,
                                         public_settings)
        if request.method == 'GET':
            return self._ok(storage=public_settings(await self._media_storage_stored()))
        body = await self._json(request)
        stored = await self._media_storage_stored()
        merged = merge_settings(stored, body)
        if not merged.get('bucket'):
            merged['bucket'] = DEFAULT_BUCKET
        try:
            S3Storage(merged['endpoint'], merged['access_key_id'], 'x',
                      merged['region'], merged['bucket'])
        except StorageError as exc:
            return self._fail(str(exc))
        if not merged.get('access_key_id') or not merged.get('secret_access_key'):
            return self._fail('Endpoint, Access Key ID and Secret Access Key are required')
        overrides = await load_overrides(self.db)
        overrides['media_storage'] = merged
        await save_overrides(self.db, overrides)
        return self._ok(storage=public_settings(merged))

    async def media_storage_test(self, request):
        from sirchatalot.storage import StorageError
        body = await self._json(request)
        try:
            client = await self._media_storage_client(body or None)
        except StorageError as exc:
            return self._ok(ok=False, error=str(exc))
        if not client.configured:
            return self._ok(ok=False, error='Add the endpoint, Access Key ID and Secret Access Key first')
        if not client.bucket:
            client.bucket = 'sirchatalot-media'
        try:
            result = await client.test_connection()
        except StorageError as exc:
            return self._ok(ok=False, error=str(exc))
        except Exception:
            logger.exception('Media storage test failed')
            return self._ok(ok=False, error='Could not reach the storage endpoint')
        return self._ok(**result)

    async def storage_object(self, request):
        '''Stream one object from the configured S3/Filebase bucket.'''
        from sirchatalot.storage import StorageError
        bucket = str(request.query.get('bucket') or '')
        key = str(request.query.get('key') or '')
        if not bucket or not key or '..' in key.split('/'):
            return self._fail('A valid bucket and key are required', 400)
        # Bot isolation for profile pictures: only the active bot's own
        # per-bot key (`profile/<bot>/profile.jpg`) may be served here.
        # The legacy shared key (`profile/profile.jpg`) and every other
        # bot's key return 404, so one bot's pic can never leak into
        # another bot's dashboard/chat through a copied URL.
        if key.startswith('profile/') and \
                key != f'profile/{self._cache_bot_key()}/profile.jpg':
            return self._fail('Profile image not found for this bot', 404)
        try:
            client = await self._media_storage_client()
        except StorageError as exc:
            return self._fail(str(exc), 502)
        if client is None or not client.configured:
            return self._fail('Media storage is not configured', 503)
        try:
            data = await client.for_bucket(bucket).get_object(key)
        except StorageError as exc:
            return self._fail(str(exc), 404 if 'HTTP 404' in str(exc) else 502)
        content_type = mimetypes.guess_type(key)[0] or 'application/octet-stream'
        return web.Response(body=data, content_type=content_type,
                            headers={'Cache-Control': 'private, max-age=300'})

    async def storage_media(self, request):
        '''Media index: which media lives in MongoDB vs S3/Filebase.'''
        user_id = request.query.get('user_id')
        try:
            limit = min(200, max(1, int(request.query.get('limit', '50'))))
        except (TypeError, ValueError):
            limit = 50
        media = await self.db.list_media(
            user_id=int(user_id) if user_id and str(user_id).lstrip('-').isdigit() else None,
            limit=limit)
        return self._ok(media=media)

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
                    'moderation', 'image_size', 'end_user_id', 'max_session_length',
                    'split_replies', 'max_reply_bubbles', 'split_min_chars',
                    'show_activity_status'):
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

    def _feature_original(self, attr):
        '''Config object to restore when a feature is re-enabled.

        The _base_cfg snapshot may already have the feature stripped
        (boot applied a stored "off" flag), so fall back to a fresh
        load_config() and finally to bare defaults for web.'''
        original = getattr(self._base_cfg, attr, None)
        if original is not None:
            return original
        try:
            from sirchatalot.config import load_config
            original = getattr(load_config(), attr, None)
        except Exception:
            original = None
        if original is None:
            from sirchatalot.config import default_feature_config
            original = default_feature_config(attr)
        return original

    async def features_save(self, request):
        body = await self._json(request)
        mapping = {
            'rag': 'files', 'files': 'files', 'memory': 'memory',
            'web': 'web', 'image': 'image_generation', 'audio': 'audio',
        }
        stored = await load_overrides(self.db)
        flags = dict(stored.get('features') or {})
        for key, attr in mapping.items():
            if key not in body:
                continue
            enabled = bool(body[key])
            original = self._feature_original(attr)
            setattr(self.cfg, attr, original if enabled else None)
            flags[attr] = enabled
        await self._overrides_update(features=flags)
        await self._rebuild_services()
        return await self.features(request)

    # ---- payment screenshot ----

    def _pay_screenshot_service(self):
        key = self._cache_bot_key()
        cache = self.__dict__.setdefault('_pay_services', {})
        service = cache.get(key)
        if service is None or getattr(service, 'db', None) is not self.db:
            from sirchatalot.payment_screenshot import PaymentScreenshotService
            service = PaymentScreenshotService(self.db)
            cache[key] = service
        return service

    def _default_payment_target(self) -> str:
        admin = getattr(self.cfg.telegram, 'admin_id', None)
        if not admin:
            ids = getattr(self.cfg.telegram, 'admin_ids', None) or []
            admin = ids[0] if ids else None
        return str(admin) if admin else ''

    def _resolve_payment_target(self, cfg: dict, override=None):
        raw = (str(override or '').strip()
               or str(cfg.get('target_chat_id') or '').strip()
               or self._default_payment_target())
        if not raw:
            raise ValueError('Choose a Telegram target chat ID first')
        if raw.lstrip('-').isdigit():
            return int(raw)
        if raw.startswith('@'):
            return raw
        raise ValueError('Target chat ID must be numeric or an @username')

    async def _payment_payload(self) -> dict:
        svc = self._pay_screenshot_service()
        config = await svc.get_config()
        templates = svc.templates()
        if self._payment_task is not None and self._payment_task.done():
            self._payment_running = False
            self._payment_active_mode = ''
            self._payment_task = None
        running = self._payment_running
        # Show exactly where Start batch/continuous will deliver, so an
        # admin-DM target is never mistaken for a group (or vice versa).
        target_display = ''
        try:
            resolved = self._resolve_payment_target(config)
        except ValueError:
            resolved = None
        if resolved is not None:
            target_display = str(resolved)
            try:
                from sirchatalot.groups import GroupStore
                for grp in await GroupStore(self.db).list_groups():
                    if str(grp.get('chat_id') or grp.get('_id')) == str(resolved):
                        title = str(grp.get('title') or '').strip()
                        if title:
                            target_display = f'{title} ({resolved})'
                        break
            except Exception:
                logger.debug('Could not resolve payment target title',
                             exc_info=True)
        return {
            'config': config,
            'templates': templates,
            'overlay': await svc.overlay_public(),
            'payment_schedules': [
                s for s in await self.db.list_scheduled()
                if str(s.get('kind') or '').casefold() == 'payment_screenshot'
                or bool(s.get('payment_screenshot'))
            ],
            'default_target': self._default_payment_target(),
            'target_display': target_display,
            'presets': [
                {'label': '₹1k–10k', 'min': 1000, 'max': 10000},
                {'label': '₹5k–50k', 'min': 5000, 'max': 50000},
                {'label': '₹10k–1L', 'min': 10000, 'max': 100000},
                {'label': '₹25k–2L', 'min': 25000, 'max': 200000},
            ],
            'status': {
                'running': running,
                'mode': self._payment_active_mode or config.get('sending_mode', 'batch'),
                'delay': config.get('delay_between_receipts', 4),
                'batch_limit': int(config.get('batch_limit') or 0),
                'template_count': len(templates),
                'sent': self._payment_sent,
                'errors': self._payment_errors,
                'last_sent_at': self._payment_last_sent,
                'last_error': self._payment_last_error,
            },
        }

    async def payment_state(self, request):
        return self._ok(**await self._payment_payload())

    async def payment_config_save(self, request):
        body = await self._json(request)
        svc = self._pay_screenshot_service()
        try:
            await svc.save_config(body)
        except ValueError as exc:
            return self._fail(str(exc))
        return self._ok(**await self._payment_payload())

    async def payment_overlay_image(self, request):
        svc = self._pay_screenshot_service()
        record = await svc.overlay_record()
        if not record or not record.get('raw'):
            return self._fail('Overlay image is not set', 404)
        return web.Response(
            body=record['raw'],
            content_type=record.get('content_type') or 'image/png',
            headers={'Cache-Control': 'no-store'})

    async def payment_overlay_upload(self, request):
        body = await self._json(request)
        svc = self._pay_screenshot_service()
        try:
            await svc.save_overlay(body.get('data'), filename=body.get('filename'))
        except ValueError as exc:
            return self._fail(str(exc))
        return self._ok(**await self._payment_payload())

    async def payment_overlay_remove(self, request):
        svc = self._pay_screenshot_service()
        await svc.remove_overlay()
        return self._ok(**await self._payment_payload())

    async def payment_overlay_reset(self, request):
        svc = self._pay_screenshot_service()
        await svc.reset_overlay()
        return self._ok(**await self._payment_payload())

    async def payment_generate(self, request):
        body = await self._json(request)
        svc = self._pay_screenshot_service()
        try:
            result = await svc.generate(body.get('template') or None)
        except ValueError as exc:
            return self._fail(str(exc))
        except Exception as exc:
            logger.warning('Payment screenshot generation failed (%s)',
                           type(exc).__name__)
            return self._fail(str(exc) or 'Could not generate screenshot')
        return self._ok(image=result['image'], caption=result['caption'],
                        transaction=result['transaction'],
                        template=result['template'])

    async def payment_send(self, request):
        from telegram import InputFile
        body = await self._json(request)
        svc = self._pay_screenshot_service()
        bot = getattr(self.application, 'bot', None)
        if bot is None:
            return self._fail('Telegram bot is not connected')
        try:
            cfg = await svc.get_config()
            target = self._resolve_payment_target(cfg, body.get('chat_id'))
            result = await svc.generate(body.get('template') or None, config=cfg)
        except ValueError as exc:
            return self._fail(str(exc))
        except Exception as exc:
            logger.warning('Payment screenshot generation failed (%s)',
                           type(exc).__name__)
            return self._fail(str(exc) or 'Could not generate screenshot')
        try:
            await bot.send_photo(
                chat_id=target,
                photo=InputFile(BytesIO(result['jpeg']),
                                filename='payment-screenshot.jpg'),
                caption=result['caption'])
        except Exception as exc:
            self._payment_errors += 1
            self._payment_last_error = f'{type(exc).__name__}: {exc}'[:300]
            logger.warning('Could not send payment screenshot (%s)',
                           type(exc).__name__)
            return self._fail('Could not send screenshot to Telegram')
        self._payment_sent += 1
        self._payment_last_sent = datetime.now(timezone.utc).isoformat()
        return self._ok(sent=True, chat_id=str(target),
                        caption=result['caption'],
                        template=result['template'],
                        transaction=result['transaction'])

    async def payment_start(self, request):
        body = await self._json(request)
        if self._payment_running and self._payment_task is not None \
                and not self._payment_task.done():
            return self._fail('Payment screenshots are already being sent', 409)
        bot = getattr(self.application, 'bot', None)
        if bot is None:
            return self._fail('Telegram bot is not connected')
        svc = self._pay_screenshot_service()
        cfg = await svc.get_config()
        try:
            target = self._resolve_payment_target(cfg, body.get('chat_id'))
        except ValueError as exc:
            return self._fail(str(exc))
        mode = str(body.get('mode') or cfg.get('sending_mode') or 'batch').lower()
        if mode not in ('batch', 'continuous'):
            return self._fail('mode must be batch or continuous')
        if not svc.templates():
            return self._fail('No payment screenshot templates were found')
        self._payment_running = True
        self._payment_active_mode = mode
        self._payment_sent = 0
        self._payment_errors = 0
        self._payment_last_error = ''
        self._payment_task = asyncio.create_task(
            self._payment_run(mode, target, cfg, bot))
        return self._ok(**await self._payment_payload())

    async def _payment_send_batch(self, svc, bot, templates: list[dict],
                                  target, cfg: dict) -> None:
        '''Send `batch_limit` images (0 = every template once) as albums.

        With a positive limit the run sends exactly that many images:
        templates are shuffled and repeated (freshly generated each time)
        when the limit exceeds the template count. Albums split at
        Telegram's 10-photos-per-group maximum.'''
        from telegram import InputFile, InputMediaPhoto
        from sirchatalot.payment_screenshot import batch_template_order
        try:
            limit = int(cfg.get('batch_limit') or 0)
        except (TypeError, ValueError, AttributeError):
            limit = 0
        order = batch_template_order(templates, limit)
        for start in range(0, len(order), 10):
            chunk = order[start:start + 10]
            results = []
            for meta in chunk:
                try:
                    results.append((meta, await svc.generate(meta['id'], config=cfg)))
                except Exception as exc:
                    self._payment_errors += 1
                    self._payment_last_error = (
                        f"{meta.get('label') or meta.get('id')}: "
                        f'{type(exc).__name__}: {exc}')[:300]
                    logger.warning('Could not generate payment screenshot %s (%s)',
                                   meta.get('id'), type(exc).__name__)
            if not results:
                continue
            if len(results) == 1:
                _meta, result = results[0]
                try:
                    await bot.send_photo(
                        chat_id=target,
                        photo=InputFile(BytesIO(result['jpeg']),
                                        filename='payment-screenshot.jpg'),
                        caption=result['caption'])
                except Exception as exc:
                    self._payment_errors += 1
                    self._payment_last_error = (
                        f"Batch: {type(exc).__name__}: {exc}")[:300]
                    logger.warning('Could not send payment screenshot (%s)',
                                   type(exc).__name__)
                    continue
                self._payment_sent += 1
                self._payment_last_sent = datetime.now(timezone.utc).isoformat()
                continue
            media = []
            for index, (_meta, result) in enumerate(results):
                # Pass raw bytes/stream (not a pre-built InputFile): PTB
                # only sets attach=True via parse_file_input for raw input,
                # which media-group uploads need (attach:// multipart).
                # A bare InputFile(attach=False) sends no file part and
                # Telegram rejects it: "Can't parse inputmedia: media
                # not found".
                media.append(InputMediaPhoto(
                    media=BytesIO(result['jpeg']),
                    filename='payment-screenshot.jpg',
                    caption=result['caption'] if index == 0 else None))
            try:
                await bot.send_media_group(chat_id=target, media=media)
            except Exception as exc:
                # Never lose the whole album to one bad payload: fall back
                # to individual photos so the receipts still arrive.
                logger.warning('Payment screenshot album failed (%s: %s); '
                               'falling back to individual photos',
                               type(exc).__name__, exc)
                delivered = 0
                for _meta, result in results:
                    try:
                        await bot.send_photo(
                            chat_id=target,
                            photo=InputFile(BytesIO(result['jpeg']),
                                            filename='payment-screenshot.jpg'),
                            caption=result['caption'])
                        delivered += 1
                    except Exception as photo_exc:
                        self._payment_errors += 1
                        self._payment_last_error = (
                            f"{_meta.get('label') or _meta.get('id')}: "
                            f'{type(photo_exc).__name__}: {photo_exc}')[:300]
                        logger.warning(
                            'Could not send payment screenshot fallback %s (%s)',
                            _meta.get('id'), type(photo_exc).__name__)
                if delivered:
                    self._payment_sent += delivered
                    self._payment_last_sent = (
                        datetime.now(timezone.utc).isoformat())
                if delivered < len(results):
                    self._payment_last_error = (
                        f'Batch album: {type(exc).__name__}: {exc}')[:300]
                continue
            self._payment_sent += len(results)
            self._payment_last_sent = datetime.now(timezone.utc).isoformat()

    async def _payment_run(self, mode: str, target, cfg: dict, bot) -> None:
        svc = self._pay_screenshot_service()
        templates = svc.templates()
        delay = max(0, int(cfg.get('delay_between_receipts', 4)))
        try:
            if mode == 'batch':
                await self._payment_send_batch(svc, bot, templates, target, cfg)
                return
            while True:
                order = list(templates)
                random.shuffle(order)
                for meta in order:
                    if not self._payment_running:
                        return
                    await self._payment_send_one(svc, bot, meta, target, cfg)
                    if not self._payment_running:
                        return
                    if delay:
                        await asyncio.sleep(delay)
                if delay:
                    await asyncio.sleep(delay)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception('Payment screenshot run failed')
            self._payment_last_error = f'{type(exc).__name__}: {exc}'[:300]
            self._payment_errors += 1
        finally:
            self._payment_running = False
            self._payment_active_mode = ''
            self._payment_task = None

    async def _payment_send_one(self, svc, bot, meta: dict, target, cfg: dict) -> None:
        from telegram import InputFile
        try:
            result = await svc.generate(meta['id'], config=cfg)
            await bot.send_photo(
                chat_id=target,
                photo=InputFile(BytesIO(result['jpeg']),
                                filename='payment-screenshot.jpg'),
                caption=result['caption'])
            self._payment_sent += 1
            self._payment_last_sent = datetime.now(timezone.utc).isoformat()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._payment_errors += 1
            self._payment_last_error = (
                f"{meta.get('label') or meta.get('id')}: "
                f'{type(exc).__name__}: {exc}')[:300]
            logger.warning('Could not send payment screenshot %s (%s)',
                           meta.get('id'), type(exc).__name__)

    async def payment_stop(self, request):
        self._payment_running = False
        task = self._payment_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug('Payment screenshot task stopped with an error',
                             exc_info=True)
        self._payment_task = None
        self._payment_active_mode = ''
        return self._ok(**await self._payment_payload())

    async def automation_config(self, request):
        '''Operator automation settings (calculator, deterministic
        routing, chat teach, tool approvals) — all dashboard-editable.'''
        from sirchatalot import automation as automation_mod
        if request.method == 'GET':
            return self._ok(**await automation_mod.get_config(self.db))
        body = await self._json(request)
        return self._ok(**await automation_mod.save_config(self.db, body))

    async def lead_config(self, request):
        '''Lead funnel configuration (labels, detection phrases,
        prompt template) — see Audience → Lead Funnel.'''
        from sirchatalot import leads as leads_mod
        if request.method == 'GET':
            return self._ok(**await leads_mod.get_config(self.db))
        body = await self._json(request)
        return self._ok(**await leads_mod.save_config(self.db, body))

    async def chat_approve(self, request):
        '''Approve/deny a paused sensitive tool call from the dashboard
        (Telegram surfaces use inline buttons instead). The dashboard
        operator is master, so no extra actor check is needed here.'''
        from sirchatalot import approvals as approvals_mod
        body = await self._json(request)
        token = str(body.get('token') or '').strip()
        if not token:
            return self._fail('token is required')
        record = await approvals_mod.get(self.db, token)
        if record is None:
            return self._fail('Approval request not found', 404)
        if str(body.get('decision') or '').casefold() == 'deny':
            decided = await approvals_mod.decide(
                self.db, token, ADMIN_CHAT_USER_ID, False)
            return self._ok(
                status=(decided or {}).get('status'),
                text='Denied — kuch execute nahi hua.')
        decided = await approvals_mod.decide(
            self.db, token, ADMIN_CHAT_USER_ID, True)
        if not decided or decided.get('status') != 'approved' \
                or not decided.get('transitioned'):
            return self._ok(
                status=(decided or {}).get('status'),
                text=(f"Approve nahi ho paya (status: "
                      f"{(decided or {}).get('status')})."))
        services = self._services()
        result = await approvals_mod.execute_approved(
            self.db, record,
            bot=getattr(self.application, 'bot', None),
            groups=getattr(services, 'groups', None),
            center=getattr(services, 'commands', None),
            chat=getattr(services, 'chat', None))
        return self._ok(status='executed', text=result.get('text') or '',
                        images=len(result.get('images') or []))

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

    async def rag_text(self, request):
        '''Original text of a .txt/.md note, for direct editing in the UI.'''
        owner = str(request.query.get('owner') or ADMIN_CHAT_USER_ID)
        filename = str(request.query.get('filename') or '')
        if not filename or (owner != COMMON_USER and not owner.isdigit()):
            return self._fail('Invalid owner or filename')
        if not filename.casefold().endswith(('.txt', '.md', '.csv', '.log')):
            return self._fail('Direct text editing is only available for '
                              '.txt/.md notes')
        blob = await self.db.get_document(owner, filename)
        if blob is None:
            return self._fail('Original file not found', 404)
        return self._ok(text=blob.decode('utf-8', 'replace'),
                        filename=filename, owner=owner)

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
        from sirchatalot.app import embeddings_fingerprint, reindex_registered_documents
        services = self._services()
        if services is None or services.files_rag is None:
            return self._fail('RAG is not enabled')
        ok, missing, failed = await reindex_registered_documents(services)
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

    # ---- bots registry / switcher (multi-bot) ----

    @staticmethod
    def _request_is_secure(request) -> bool:
        proto = (request.headers.get('X-Forwarded-Proto', '')
                 .split(',')[0].strip().casefold())
        return proto == 'https' or getattr(request, 'scheme', '') == 'https'

    def _requested_bot_id(self, request) -> str:
        return str(request.headers.get('X-Bot-Id', '')
                   or request.query.get('bot_id', '')
                   or request.cookies.get(BOT_COOKIE, '') or '').strip()

    async def bots_list(self, request):
        await self._bot_manager.ensure_primary_bot()
        bots = []
        for record in await self._bot_manager.list_records():
            runtime = self._bot_manager.runtimes.get(str(record.get('_id')))
            bots.append(self._bot_manager.bot_view(record, runtime))
        current = self._requested_bot_id(request) or PRIMARY_BOT_ID
        if current not in {b['id'] for b in bots}:
            current = PRIMARY_BOT_ID
        return self._ok(bots=bots, current_bot_id=current)

    async def bots_current(self, request):
        await self._bot_manager.ensure_primary_bot()
        current = self._requested_bot_id(request) or PRIMARY_BOT_ID
        record = await self._bot_manager.get_record(current)
        if record is None:
            return self._fail('Bot not found', 404)
        bot = self._bot_manager.bot_view(
            record, self._bot_manager.runtimes.get(current))
        return self._ok(bot_id=current, bot=bot)

    async def bots_create(self, request):
        body = await self._json(request)
        token = str(body.get('token') or body.get('bot_token') or '').strip()
        if not token:
            return self._fail('Paste a BotFather token to create a bot')
        admins = ([self.cfg.telegram.admin_id]
                  if self.cfg.telegram.admin_id is not None else []) \
            + list(self.cfg.telegram.admin_ids or [])
        owner_id = str(admins[0]) if admins else 'operator'
        try:
            record = await self._bot_manager.create_bot(
                owner_id, token, str(body.get('name') or ''))
        except ValueError as exc:
            return self._fail(str(exc))
        bot_id = str(record.get('_id'))
        response = self._ok(bot=self._bot_manager.bot_view(
            record, self._bot_manager.runtimes.get(bot_id)))
        response.set_cookie(BOT_COOKIE, bot_id, httponly=True, samesite='Lax',
                            path='/', secure=self._request_is_secure(request))
        return response

    async def bots_switch(self, request):
        await self._bot_manager.ensure_primary_bot()
        body = await self._json(request)
        bot_id = str(body.get('bot_id') or body.get('id') or '').strip()
        record = await self._bot_manager.get_record(bot_id)
        if record is None:
            return self._fail('Bot not found', 404)
        if bot_id != PRIMARY_BOT_ID \
                and self._bot_manager.runtimes.get(bot_id) is None:
            try:
                await self._bot_manager.start_bot(record)
            except Exception as exc:
                return self._fail(f'Bot could not be started ({type(exc).__name__})', 502)
            record = await self._bot_manager.get_record(bot_id) or record
        response = self._ok(current_bot_id=bot_id, bot=self._bot_manager.bot_view(
            record, self._bot_manager.runtimes.get(bot_id)))
        response.set_cookie(BOT_COOKIE, bot_id, httponly=True, samesite='Lax',
                            path='/', secure=self._request_is_secure(request))
        return response

    async def bots_start(self, request):
        await self._bot_manager.ensure_primary_bot()
        bot_id = str(request.match_info.get('bid') or '')
        record = await self._bot_manager.get_record(bot_id)
        if record is None:
            return self._fail('Bot not found', 404)
        try:
            runtime = await self._bot_manager.start_bot(record)
        except Exception as exc:
            return self._fail(f'Bot could not be started ({type(exc).__name__})', 502)
        return self._ok(bot=self._bot_manager.bot_view(record, runtime))

    async def bots_stop(self, request):
        await self._bot_manager.ensure_primary_bot()
        bot_id = str(request.match_info.get('bid') or '')
        record = await self._bot_manager.get_record(bot_id)
        if record is None:
            return self._fail('Bot not found', 404)
        try:
            await self._bot_manager.stop_bot(bot_id)
        except ValueError as exc:
            return self._fail(str(exc))
        record = await self._bot_manager.get_record(bot_id) or record
        return self._ok(bot=self._bot_manager.bot_view(record))

    async def bots_delete(self, request):
        await self._bot_manager.ensure_primary_bot()
        bot_id = str(request.match_info.get('bid') or '')
        record = await self._bot_manager.get_record(bot_id)
        if record is None:
            return self._fail('Bot not found', 404)
        try:
            await self._bot_manager.delete_bot(bot_id)
        except ValueError as exc:
            return self._fail(str(exc))
        response = self._ok(deleted=True, bot_id=bot_id)
        if self._requested_bot_id(request) == bot_id:
            response.del_cookie(BOT_COOKIE, path='/')
        return response

    async def _resolve_bot_context(self, request):
        '''Resolve the requested bot for this request and set
        the contextvar handlers read through db/cfg/application properties.
        Returns (context_token, error_response). Bot-management paths are
        excluded (they operate on the control database).'''
        path = request.path
        if path.startswith('/api/bots'):
            return None, None
        requested = self._requested_bot_id(request)
        if not requested:
            return _current_bot_id.set(None), None
        await self._bot_manager.ensure_primary_bot()
        runtime = self._bot_manager.runtimes.get(requested)
        record = runtime.record if runtime is not None \
            else await self._bot_manager.get_record(requested)
        if record is None:
            return None, self._fail('Bot not found', 404)
        if runtime is None and requested != PRIMARY_BOT_ID:
            try:
                runtime = await self._bot_manager.start_bot(record)
            except Exception as exc:
                logger.warning('Could not start bot %s on demand', requested, exc_info=True)
                return None, self._fail(
                    f'Bot could not be started ({type(exc).__name__})', 502)
        return _current_bot_id.set(requested), None

    # ---- persona / behaviour / learning / personal chat ----

    async def _get_describe_prompt(self) -> str:
        return str(await self.db.get_meta(DESCRIBE_PROMPT_KEY) or '')

    async def _save_describe_prompt(self, prompt: str) -> str:
        text = str(prompt or '')[:DESCRIBE_PROMPT_MAX_CHARS]
        await self.db.set_meta(DESCRIBE_PROMPT_KEY, text)
        await self.db.set_meta(
            DESCRIBE_PROMPT_UPDATED_KEY, datetime.now(timezone.utc).isoformat())
        return text

    async def _persona_payload(self) -> dict:
        store = self._persona_store()
        return {
            'persona': await store.get_persona(),
            'behaviour': await store.get_behaviour(),
            'learning': await store.get_learning(),
            'personal': await store.get_personal(),
            # Last prompt given in "Describe your bot once" — rendered back
            # into that textarea on every load (see renderBehaviour).
            'describe_prompt': await self._get_describe_prompt(),
            # Canonical single-box instruction (composed from legacy
            # master_prompt/sections for bots not yet migrated).
            'instruction_text': compose_instruction_text(
                await store.get_persona()),
            'describe_prompt_updated_at': str(
                await self.db.get_meta(DESCRIBE_PROMPT_UPDATED_KEY) or ''),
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
        if 'describe_prompt' in body:
            # The Behaviour screen sends the exact instruction it applied (or
            # '' when the operator explicitly clears the box) so the textarea
            # can always show what prompt was given.
            if not isinstance(body['describe_prompt'], str):
                return self._fail('describe_prompt must be text')
            await self._save_describe_prompt(body['describe_prompt'])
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

    async def persona_profile_decode(self, request):
        '''Decode a profile photo once with the current vision model and save
        it (downscaled image + the AI's saved description) in the persona.'''
        body = await self._json(request)
        value = str(body.get('image') or body.get('data') or '')
        if not value:
            return self._fail('A profile photo is required')
        services = self._services()
        if services is None or services.chat is None:
            return self._fail('Chat services are not ready', 503)
        try:
            raw = self._decode_data(value)
        except RuntimeError as exc:
            return self._fail(str(exc))
        spec = await services.registry.spec_for_user(ADMIN_CHAT_USER_ID)
        if not spec.vision:
            return self._fail(
                f'Current model ({spec.name}) does not support images. '
                'Switch to a vision-capable model first.')
        from sirchatalot.tg.utils import resize_image_b64
        image_b64 = await resize_image_b64(raw, self.cfg.chat.image_size)
        if not image_b64:
            return self._fail('Could not read this image. '
                              'Upload a valid JPG, PNG, WebP or GIF photo.')
        description = await services.chat.describe_profile_image(
            ADMIN_CHAT_USER_ID, image_b64)
        if not description:
            return self._fail('The current model could not decode this photo. '
                              'Check the model endpoint and try again.', 502)
        saved_image = f'data:image/jpeg;base64,{image_b64}'
        jpeg_bytes = base64.b64decode(image_b64)
        profile_value = saved_image
        location = {'storage': 'mongodb', 'place': 'persona'}
        storage_key = None
        try:
            client = await self._media_storage_client()
        except Exception:
            client = None
        if client is not None and client.configured and client.bucket:
            try:
                import hashlib as _hashlib
                # Per-bot key + content-version query: a fixed shared key
                # made every bot serve (and browser-cache) the same URL,
                # so changing one bot's picture still showed the old one.
                storage_key = await client.put_object(
                    f'profile/{self._cache_bot_key()}/profile.jpg',
                    jpeg_bytes, 'image/jpeg')
                version = _hashlib.sha256(jpeg_bytes).hexdigest()[:12]
                profile_value = (
                    f"/api/storage/object?bucket={quote(client.bucket, safe='')}"
                    f"&key={quote(storage_key, safe='/')}&v={version}")
                location = {'storage': 'filebase', 'bucket': client.bucket,
                            'key': storage_key}
            except Exception:
                logger.warning('Profile media storage upload failed; '
                               'keeping the resized copy in MongoDB', exc_info=True)
        await self._persona_store().save_persona({
            'profile_image': profile_value,
            'profile_description': description,
        })
        try:
            import hashlib
            await self.db.record_media(
                user_id=ADMIN_CHAT_USER_ID, file_type='image',
                file_size=len(jpeg_bytes), filename='profile.jpg',
                file_unique_id='profile-' + hashlib.sha256(jpeg_bytes).hexdigest()[:32],
                content_type='image/jpeg', location=location)
        except Exception:
            logger.warning('Could not record profile media index entry', exc_info=True)
        return self._ok(profile_image=profile_value,
                        profile_description=description,
                        storage_key=storage_key)

    async def persona_prompt_preview(self, request):
        body = await self._json(request)
        prompt = str(body.get('prompt') or '').strip()
        if not prompt:
            return self._fail('Paste a prompt to generate settings')
        services = self._services()
        if services is None or services.registry is None:
            return self._fail('Model services are not ready', 503)
        configured_styles = (await self._persona_store().get_persona()).get('styles') or {}
        schema = ('Return only a JSON object named patch. Include only explicitly stated structured settings. '
                  'The exact instruction prompt is saved separately as instruction_text — never copy or paraphrase it into legacy prompt fields (master_prompt, instruction_sections, system_prompts, keyword_responses, fallback, styles, prewritten_messages, personal.first_dm_welcome); while instruction_text is set those legacy fields are ignored. '
                  'Allowed top-level keys: persona, behaviour, learning, personal, groups, runtime. '
                  'persona fields: name, age, language, company{name,role,join_link,platform_link,end_goal,notes,facts}. '
                  'behaviour fields: reply_mode (all|all_except_admins|mentions), max_emojis (integer 0-10), unlimited_emojis (bool; true = no emoji cap), media{auto_send_assets (bool; send matching saved file/photo directly when asked), attach_reference_image (bool; send matching saved image with the answer)}, ignore_bots, ignore_stickers, ignore_link_only, ignore_acknowledgements, ignore_endings, acknowledgements (array of strings), endings (array of strings), quality{enabled, max_emojis (integer 0-10), strip_markdown_tables (bool; strips table rows/headings only, keeps **bold**/*italic*), max_characters (integer 0-8000; 0 = no limit)}. '
                  'learning fields: lessons (array of {text}), allowed_links, blocked_links, link_policy (allow|block), auto_learn (true to learn automatically from chats). '
                  'groups fields (global group defaults): group_mode (all|all_except_admins|mentions), bot_muted, links_allowed, link_removal, abuse_removal, fraud_removal, bot_removal, flood_enabled, flood_limit (integer 1-100), flood_window_seconds (integer 1-300), blocked_keywords (array of strings), name, join_link, welcome_message, goodbye_message, notes. '
                  'personal fields: use_hinglish,natural_hinglish,learning_from_corrections,personalised_replies,isolated_private_memory,no_group_join_pressure,full_memory_note. '
                  'runtime fields: style (only an existing style name from this list, or null: '
                  + json.dumps(list(configured_styles)) + '), summarize_too_long (bool), moderation (bool), keep_recent_messages (integer 2-40), compact_threshold (number 0.1-1), image_size (integer > 0), end_user_id (bool), max_session_length (integer > 0 or null), split_replies (bool; split long Telegram replies into short successive messages), max_reply_bubbles (integer 1-5; maximum chat bubbles per answer, 1-2 = short human-like replies), split_min_chars (integer 20-4000; replies shorter than this stay one bubble), show_activity_status (bool; false = never send a live tool-status message before replies or media). '
                  'Omit every unspecified field. Use correct JSON types; facts, acknowledgements, endings, links and messages are arrays of strings. '
                  'Copy every explicitly stated structured setting into its matching field (company facts, links, reply mode, emoji limits, media toggles, allowed/blocked links, lessons, group defaults, runtime).')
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
                try:
                    result, _ = await services.registry.complete(ADMIN_CHAT_USER_ID, [
                        {'role': 'system', 'content': schema},
                        {'role': 'user', 'content': prompt},
                    ], primary=await services.registry.engine_for_user(ADMIN_CHAT_USER_ID),
                       max_tokens=2048, stop=[chr(10) + '```'])
                except Exception:
                    # Transient endpoint blip (tunnel hiccup, cold model
                    # load): one short retry before failing with a clear
                    # unreachable-endpoint error below.
                    if _attempt == 0:
                        await asyncio.sleep(3)
                        continue
                    raise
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
                'name', 'age', 'language', 'master_prompt',
                'instruction_text', 'instruction_sections', 'company',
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
                'runtime.max_reply_bubbles': (1, 5),
                'runtime.split_min_chars': (20, 4000),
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
                                entry = {'text': text} if text else None
                            elif isinstance(item, dict):
                                raw_text = item.get('text') or item.get('lesson') or ''
                                text = as_text(raw_text)
                                entry = {'text': text} if text is not SKIP and text else None
                                if entry is not None:
                                    # Preserve group scoping/source metadata so
                                    # saving from the dashboard never promotes
                                    # a group-scoped auto lesson to global.
                                    scope = str(item.get('scope') or '').strip()
                                    if scope.startswith('group:') and len(scope) <= 64:
                                        entry['scope'] = scope
                                    source = str(item.get('source') or '').strip()
                                    if source in ('auto', 'manual', 'operator'):
                                        entry['source'] = source
                            else:
                                entry = None
                            if entry is not None:
                                items.append(entry)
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
            # Deterministic master_prompt fallback: models often map the
            # base persona only into styles/system_prompts and omit
            # master_prompt, leaving "Base persona instructions" stale.
            # When the instruction has an explicit base-persona section,
            # extract it verbatim into persona.master_prompt.
            _persona_clean = clean.get('persona')
            if isinstance(_persona_clean, dict):
                if not str(_persona_clean.get('master_prompt') or '').strip():
                    _extracted = _extract_master_prompt(prompt)
                    if _extracted:
                        _persona_clean['master_prompt'] = _extracted
            elif 'persona' not in clean:
                _extracted = _extract_master_prompt(prompt)
                if _extracted:
                    clean['persona'] = {'master_prompt': _extracted}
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
            # Remember the exact instruction the operator gave, server-side,
            # so "Describe your bot once" shows it on every later load —
            # not only in the browser that happened to type it. A failed
            # save must not fail the preview itself.
            try:
                saved_prompt = await self._save_describe_prompt(prompt)
            except Exception:
                logger.warning('Could not persist describe prompt', exc_info=True)
                saved_prompt = prompt
            return self._ok(patch=clean, describe_prompt=saved_prompt)
        except Exception as exc:
            logger.warning('Persona prompt preview failed: %s', exc)
            detail = str(exc).casefold()
            if any(marker in detail for marker in (
                    'all models failed', 'connection error', 'timed out',
                    'timeout', 'getaddrinfo', 'name or service not known',
                    'temporary failure in name resolution')):
                # The model server itself is unreachable (e.g. the local
                # LM Studio tunnel is down) — that is not a prompt problem,
                # so say so instead of asking for a "clearer prompt".
                return self._fail(
                    'Model endpoint unreachable. Check that the model '
                    'server (local LM Studio) and its tunnel are running, '
                    'then click Update again.', 502)
            return self._fail('Could not generate valid settings; try a clearer prompt', 502)

    # ---- groups ----

    async def groups(self, request):
        store = self._group_store()
        if request.method == 'GET':
            # Defaults + records fetched in parallel (cross-ocean Mongo
            # latency dominates the list endpoint otherwise).
            defaults, all_groups = await asyncio.gather(
                store.global_settings(), store.list_groups())
            records = []
            for record in all_groups:
                chat_id = str(record.get('chat_id') or record.get('_id'))
                effective = normalize_settings(record.get('settings'), defaults)
                records.append({
                    'chat_id': chat_id,
                    'title': record.get('title') or '',
                    'status': record.get('status') or 'active',
                    'owner_ids': record.get('owner_ids') or [],
                    'business': record.get('business') or {},
                    'settings': effective,
                    'bot_member_status': record.get('bot_member_status') or '',
                    'last_checked_at': _json_safe(record.get('last_checked_at')),
                    'left_at': _json_safe(record.get('left_at')),
                    'migrated_to': str(record.get('migrated_to') or ''),
                    'created_at': _json_safe(record.get('created_at')),
                })
            last_sync, owners = await asyncio.gather(
                self.db.get_meta('groups_last_sync'),
                store.global_owners(),
            )
            self._maybe_auto_sync_groups(last_sync)
            return self._ok(groups=records,
                            defaults=defaults,
                            owners=owners,
                            last_group_sync=last_sync,
                            syncing=bool(self._group_sync_running
                                         or self._group_sync_lock.locked()),
                            keys=list(DEFAULT_GROUP_SETTINGS))
        body = await self._json(request)
        return await self._apply_group_body(body)

    # ---- group membership sync ----

    GROUP_SYNC_INTERVAL_SECONDS = 1800

    def _maybe_auto_sync_groups(self, last_sync: str | None) -> None:
        '''Kick off a background membership sync when the last one is stale.

        Groups only enter the database when the bot is added (or speaks),
        but nothing removed groups the bot later left or was kicked from —
        or groups belonging to a previous bot token. A periodic live check
        against Telegram (``getChatMember`` for the bot itself) marks those
        ``left`` so the connected-groups lists stay truthful.
        '''
        bot = getattr(self.application, 'bot', None)
        if bot is None or not hasattr(bot, 'get_chat_member') \
                or not hasattr(bot, 'get_me'):
            return
        if self._group_sync_running or self._group_sync_lock.locked():
            return
        try:
            last = datetime.fromisoformat(last_sync) if last_sync else None
        except ValueError:
            last = None
        if last is not None and last.tzinfo is not None and (
                datetime.now(timezone.utc) - last
        ).total_seconds() < self.GROUP_SYNC_INTERVAL_SECONDS:
            return
        self._group_sync_running = True
        task = asyncio.create_task(self._sync_groups_bg())
        self._group_sync_tasks.add(task)
        task.add_done_callback(self._group_sync_tasks.discard)

    async def _sync_groups_bg(self) -> None:
        try:
            await self._sync_groups()
        except RuntimeError:
            pass  # a manual refresh is already running
        except Exception:
            logger.warning('Background group sync failed', exc_info=True)
        finally:
            self._group_sync_running = False

    async def _sync_groups(self) -> dict:
        if self._group_sync_lock.locked():
            raise RuntimeError('Group refresh is already running')
        async with self._group_sync_lock:
            return await self._run_group_sync()

    async def _run_group_sync(self) -> dict:
        from telegram.error import BadRequest, ChatMigrated, Forbidden

        store = self._group_store()
        bot = getattr(self.application, 'bot', None)
        if bot is None or not hasattr(bot, 'get_chat_member'):
            raise RuntimeError('Bot is not connected yet')
        try:
            me = await asyncio.wait_for(bot.get_me(), timeout=15)
        except Exception as exc:
            raise RuntimeError(
                'Could not identify the bot on Telegram') from exc
        bot_id = int(me.id)
        permanent = ('chat not found', 'member not found', 'user not found',
                     'bot was kicked', 'chat_id is empty',
                     'group chat was upgraded', 'not enough rights')
        records = await store.list_groups()
        known_ids = {str(r.get('chat_id') or r.get('_id') or '')
                     for r in records}
        checked = present = removed = errors = 0

        async def _follow_migration(old_id: str, new_id, title: str = '') -> bool:
            '''Consolidate an upgraded basic group with its supergroup record.'''
            nonlocal present, removed
            new_id = str(new_id or '')
            if not new_id or new_id == old_id:
                return False
            await store.migrate_group(old_id, new_id, title=title or '')
            if new_id not in known_ids:
                known_ids.add(new_id)
                present += 1
            else:
                removed += 1
            logger.warning('Group %s migrated to %s; old record hidden',
                           old_id, new_id)
            return True

        for index, record in enumerate(records):
            chat_id = str(record.get('chat_id') or record.get('_id') or '')
            if record.get('migrated_to') and record.get('status') == 'left':
                # Old chat id already consolidated into its supergroup.
                continue
            if index:
                await asyncio.sleep(0.35)  # stay well under API flood limits
            try:
                chat_int = int(chat_id)
            except ValueError:
                errors += 1
                continue
            checked += 1
            try:
                member = await asyncio.wait_for(
                    bot.get_chat_member(chat_int, bot_id), timeout=15)
            except ChatMigrated as exc:
                try:
                    await _follow_migration(
                        chat_id, exc.new_chat_id,
                        title=record.get('title') or '')
                except Exception:
                    errors += 1
                    logger.warning('Could not migrate group %s',
                                   chat_id, exc_info=True)
                continue
            except (BadRequest, Forbidden) as exc:
                message = str(exc).casefold()
                if any(marker in message for marker in permanent):
                    await store.mark_membership(
                        chat_id, False, member_status='left')
                    removed += 1
                else:
                    errors += 1
                    logger.warning('Group check failed for %s: %s',
                                   chat_id, message)
                continue
            except Exception as exc:
                # Network/timeout/flood errors are transient: leave the
                # record untouched — only a definitive Telegram answer
                # (or a kicked/left status) may mark a group as removed.
                errors += 1
                logger.warning('Group check failed for %s: %s',
                               chat_id, type(exc).__name__)
                continue
            status = str(getattr(member, 'status', '') or '')
            is_present = status in ('creator', 'administrator', 'member',
                                    'restricted')
            title = ''
            returned_id = None
            if is_present:
                try:
                    chat = await asyncio.wait_for(
                        bot.get_chat(chat_int), timeout=15)
                    title = getattr(chat, 'title', '') or ''
                    returned_id = getattr(chat, 'id', None)
                    if returned_id is not None \
                            and str(returned_id) != chat_id:
                        try:
                            await _follow_migration(
                                chat_id, returned_id, title=title)
                        except Exception:
                            errors += 1
                            logger.warning('Could not migrate group %s',
                                           chat_id, exc_info=True)
                        continue
                except ChatMigrated as exc:
                    try:
                        await _follow_migration(
                            chat_id, exc.new_chat_id,
                            title=record.get('title') or title)
                    except Exception:
                        errors += 1
                        logger.warning('Could not migrate group %s',
                                       chat_id, exc_info=True)
                    continue
                except Exception as exc:
                    logger.warning('Could not refresh chat for group %s: %s: %s',
                                   chat_id, type(exc).__name__,
                                   str(exc)[:200])
            if is_present and not re.match(r'^-100\d{9,}$', chat_id):
                # getChat/getChatMember keep answering for an upgraded basic
                # group id, but member-count (like sending) raises
                # ChatMigrated with the supergroup's new chat id.
                try:
                    await asyncio.wait_for(
                        bot.get_chat_member_count(chat_int), timeout=15)
                except ChatMigrated as exc:
                    try:
                        await _follow_migration(
                            chat_id, exc.new_chat_id,
                            title=title or record.get('title') or '')
                    except Exception:
                        errors += 1
                        logger.warning('Could not migrate group %s',
                                       chat_id, exc_info=True)
                    continue
                except Exception:
                    pass
            await store.mark_membership(
                chat_id, is_present, title=title, member_status=status)
            if is_present:
                present += 1
            else:
                removed += 1
        if errors == 0:
            await self.db.set_meta(
                'groups_last_sync', datetime.now(timezone.utc).isoformat())
        logger.info('Group sync done: checked=%s present=%s removed=%s '
                    'errors=%s', checked, present, removed, errors)
        return {'checked': checked, 'present': present,
                'removed': removed, 'errors': errors, 'bot_id': bot_id}

    async def groups_refresh(self, request):
        try:
            result = await self._sync_groups()
        except RuntimeError as exc:
            message = str(exc)
            status = 409 if 'already running' in message else 502
            return self._fail(message, status)
        return self._ok(**result)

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

    async def group_tag_user(self, request):
        '''Tag a group member in the group with an operator-typed message
        plus a "Bot start karo" deep-link button, so group-only users can
        open a private chat with the bot (after which DMs work).'''
        chat_id = request.match_info['chat_id']
        try:
            chat_int = int(chat_id)
        except (TypeError, ValueError):
            return self._fail('Invalid group id')
        body = await self._json(request)
        uid_raw = str(body.get('user_id') or '').strip()
        text = str(body.get('text') or '').strip()
        if not uid_raw.isdigit() or int(uid_raw) <= 0:
            return self._fail('Invalid user id')
        if not text:
            return self._fail('Message text is required')
        if len(text) > 2000:
            return self._fail('Message is too long (max 2000 characters)')
        store = self._group_store()
        if not await store.get_group(chat_int):
            return self._fail('Group not found', 404)
        settings = await store.effective_settings(chat_int)
        if settings.get('bot_muted'):
            return self._fail('Bot is muted in this group')
        uid = int(uid_raw)
        profile = await self.db.collection('users').find_one(
            {'_id': uid}) or {}
        full_name = str(profile.get('full_name') or '')
        parts = full_name.split(' ', 1)
        from types import SimpleNamespace as _NS
        user_ns = _NS(id=uid, first_name=parts[0] if parts else '',
                      last_name=parts[1] if len(parts) > 1 else '',
                      username=str(profile.get('username') or ''))
        rendered, html_mode = welcome_mod.render_welcome_text(
            text, user=user_ns, group_name=str(
                (await store.get_group(chat_int) or {}).get('title') or ''),
            force_html=True)
        bot = getattr(self.application, 'bot', None)
        if bot is None:
            return self._fail('Telegram bot is not ready', 503)
        bot_username = self._bot_username_cache.get(self._cache_bot_key(), '') \
            or getattr(bot, 'username', '') or ''
        if not bot_username and hasattr(bot, 'get_me'):
            try:
                me = await asyncio.wait_for(bot.get_me(), timeout=5)
                bot_username = getattr(me, 'username', '') or ''
                if bot_username:
                    self._bot_username_cache[self._cache_bot_key()] = bot_username
            except Exception:
                bot_username = ''
        markup = None
        if bot_username:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
            markup = InlineKeyboardMarkup([[
                InlineKeyboardButton(
                    'Bot start karo 💬',
                    url=f'https://t.me/{bot_username}?start=dm_{uid}')]])
        try:
            await bot.send_message(
                chat_id=chat_int, text=rendered[:4096],
                parse_mode='HTML' if html_mode else None,
                reply_markup=markup)
        except Exception as exc:
            return self._fail(
                f'Could not tag the user in the group ({type(exc).__name__})')
        return self._ok(sent=True, chat_id=str(chat_int), user_id=uid)

    async def group_tag_all(self, request):
        '''Tag every known member of the selected group in ONE message
        (from the Group Welcome card): {mention} expands to all member
        mentions (or they are prefixed when the template has no
        {mention}), plus the card's inline button.'''
        import html as _html
        chat_id = request.match_info['chat_id']
        try:
            chat_int = int(chat_id)
        except (TypeError, ValueError):
            return self._fail('Invalid group id')
        body = await self._json(request)
        text = str(body.get('text') or '').strip()
        if not text:
            return self._fail('Message text is required')
        if len(text) > 2000:
            return self._fail('Message is too long (max 2000 characters)')
        store = self._group_store()
        group = await store.get_group(chat_int)
        if not group:
            return self._fail('Group not found', 404)
        settings = await store.effective_settings(chat_int)
        if settings.get('bot_muted'):
            return self._fail('Bot is muted in this group')
        bot = getattr(self.application, 'bot', None)
        if bot is None:
            return self._fail('Telegram bot is not ready', 503)
        # Resolve bot identity once (username for the button, id to
        # exclude the bot itself from the mentions).
        bot_username = self._bot_username_cache.get(self._cache_bot_key(), '') \
            or getattr(bot, 'username', '') or ''
        bot_id = getattr(bot, 'id', None)
        if (not bot_username or bot_id is None) and hasattr(bot, 'get_me'):
            try:
                me = await asyncio.wait_for(bot.get_me(), timeout=5)
                bot_username = bot_username or getattr(me, 'username', '') or ''
                bot_id = bot_id if bot_id is not None else getattr(me, 'id', None)
                if bot_username:
                    self._bot_username_cache[self._cache_bot_key()] = bot_username
            except Exception:
                pass
        raw_ids = (list(group.get('member_ids') or [])
                   + list(group.get('owner_ids') or [])
                   + list(group.get('whitelist_ids') or []))
        member_ids = []
        for raw in raw_ids:
            try:
                mid = int(raw)
            except (TypeError, ValueError):
                continue
            if mid > 0 and mid != bot_id and mid not in member_ids:
                member_ids.append(mid)
        if not member_ids:
            return self._fail(
                'No known members to tag in this group yet — jo members '
                'group mein bot se baat karenge, wo yahan tag honge')
        profiles = {}
        async for doc in self.db.collection('users').find(
                {'_id': {'$in': member_ids}}):
            profiles[doc.get('_id')] = doc
        template = text.replace('\\n', '\n')
        # Tag-all ALWAYS mentions by tg://user?id= link: a member with no
        # username gets name/ID label linked to their numeric id, so the
        # ping lands regardless of how the operator wrote the template.
        # Plain-text mentions (@username / bare names) never ping members
        # without usernames, which is exactly the bug this replaces.
        # The operator's own message text is still escaped in HTML mode
        # (values below are escaped too), simple <b>/<i>/<a> tags in the
        # template keep working, and {mention} still expands in place.
        has_mention = '{mention}' in template
        html_mode = True
        rendered_template = _html.escape(template)
        mentions = []
        for mid in member_ids:
            profile = profiles.get(mid) or {}
            name = str(profile.get('full_name') or '') \
                or str(profile.get('username') or '') or f'User {mid}'
            mentions.append(
                f'<a href="tg://user?id={mid}">{_html.escape(name)}</a>')
        group_name = str(group.get('title') or '')
        member_count = len(member_ids)
        get_count = getattr(bot, 'get_member_count', None)
        if callable(get_count):
            try:
                member_count = await asyncio.wait_for(
                    get_count(chat_int), timeout=5)
            except Exception:
                pass

        def render_chunk(chunk_mentions):
            values = {
                '{mention}': ', '.join(chunk_mentions),
                '{group_name}': _html.escape(group_name),
                '{member_count}': str(member_count),
                '{first_name}': '',
                '{last_name}': '',
                '{username}': '',
            }
            rendered = rendered_template
            for token, value in values.items():
                rendered = rendered.replace(token, value)
            if not has_mention:
                rendered = ', '.join(chunk_mentions) + '\n\n' + rendered
            return rendered

        # One Telegram message holds at most 4096 characters, which a
        # large group's mentions easily exceed — split into as many
        # templated messages as needed (usually exactly one).
        chunks = []
        current = []
        for mention in mentions:
            if current and len(render_chunk(current + [mention])) > 4096:
                chunks.append(current)
                current = [mention]
            else:
                current.append(mention)
        if current:
            chunks.append(current)
        gdoc = await welcome_mod.get_group_welcome(
            self.db, chat_int) or {}
        label = str(body.get('button_label')
                    or gdoc.get('button_label')
                    or welcome_mod.DEFAULT_GROUP_BUTTON).strip()[:64] \
            or welcome_mod.DEFAULT_GROUP_BUTTON
        markup = None
        if bot_username:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
            markup = InlineKeyboardMarkup([[
                InlineKeyboardButton(
                    label,
                    url=f'https://t.me/{bot_username}'
                        f'?start=welcome_{abs(chat_int)}')]])
        sent_messages = 0
        for chunk in chunks:
            try:
                await bot.send_message(
                    chat_id=chat_int, text=render_chunk(chunk),
                    parse_mode='HTML' if html_mode else None,
                    reply_markup=markup)
            except Exception as exc:
                return self._fail(
                    f'Could not tag all members in the group '
                    f'({type(exc).__name__}; {sent_messages}/{len(chunks)} '
                    'message(s) sent before the failure)')
            sent_messages += 1
        return self._ok(sent=True, tagged=len(member_ids),
                        messages=sent_messages, chat_id=str(chat_int))

    async def mtproto_settings(self, request):
        '''MTProto app credentials (api_id/api_hash from my.telegram.org)
        used to sync full group participant lists via bot-auth.
        Partial saves only; the hash is write-only and never returned.'''
        if request.method == 'POST':
            body = await self._json(request)
            if 'api_id' in body:
                await self.db.set_meta(
                    'mtproto_api_id',
                    str(body.get('api_id') or '').strip())
            hash_in = str(body.get('api_hash') or '').strip()
            if hash_in:
                await self.db.set_meta('mtproto_api_hash', hash_in)
        return self._ok(
            api_id=(await self.db.get_meta('mtproto_api_id') or '').strip(),
            api_hash_configured=bool(
                (await self.db.get_meta('mtproto_api_hash') or '').strip()))

    async def _mtproto_participants(self, chat_id, api_id, api_hash,
                                    bot_token):
        '''Fetch every participant of a supergroup over MTProto using
        BOT-token auth (channels.getParticipants — usable by bots, but
        requires the bot to be a group admin). The HTTP Bot API has no
        member-list method; this is the only way to enumerate silent
        members. Returns plain dicts so callers stay decoupled.'''
        from telethon import TelegramClient, utils
        from telethon.sessions import MemorySession
        client = TelegramClient(
            MemorySession(), int(api_id), str(api_hash),
            receive_updates=False, flood_sleep_threshold=0)
        try:
            started = client.start(bot_token=bot_token)
            if asyncio.iscoroutine(started):
                await started
            entity = None
            try:
                entity = await client.get_entity(chat_id)
            except Exception:
                entity = None
            if entity is None:
                async for dialog in client.iter_dialogs():
                    ent = dialog.entity
                    try:
                        if utils.get_peer_id(ent) == chat_id:
                            entity = ent
                            break
                    except Exception:
                        continue
            if entity is None:
                entity = utils.get_input_entity(chat_id)
            participants = []
            async for user in client.iter_participants(entity):
                participants.append({
                    'id': user.id,
                    'first_name': getattr(user, 'first_name', '') or '',
                    'last_name': getattr(user, 'last_name', '') or '',
                    'username': getattr(user, 'username', '') or '',
                    'is_bot': bool(getattr(user, 'bot', False)),
                })
            return participants
        finally:
            try:
                await client.disconnect()
            except Exception:
                pass

    async def group_sync_members(self, request):
        '''Sync the FULL Telegram participant list of a group (via
        MTProto bot-auth) into member_ids + user identities, so
        tag-all can target even members who never spoke/jailed after
        the bot arrived.'''
        chat_id = request.match_info['chat_id']
        try:
            chat_int = int(chat_id)
        except (TypeError, ValueError):
            return self._fail('Invalid group id')
        store = self._group_store()
        group = await store.get_group(chat_int)
        if not group:
            return self._fail('Group not found', 404)
        api_id = (await self.db.get_meta('mtproto_api_id') or '').strip()
        api_hash = (await self.db.get_meta('mtproto_api_hash') or '').strip()
        if not api_id or not api_hash:
            return self._fail(
                'MTProto api_id/api_hash configured nahi hai — Settings '
                '→ "Group member sync (MTProto)" me my.telegram.org se '
                'app bana kar daalo')
        bot_token = (self.cfg.telegram.token or '').strip()
        if not bot_token:
            return self._fail('Bot token configured nahi hai', 503)
        try:
            participants = await asyncio.wait_for(
                self._mtproto_participants(
                    chat_int, api_id, api_hash, bot_token), timeout=180)
        except Exception as exc:
            name = type(exc).__name__
            if 'FloodWait' in name:
                return self._fail(
                    f'Telegram rate limit — {getattr(exc, "seconds", "?")}s '
                    'baad dobara try karo', 429)
            if 'ChatAdminRequired' in name:
                return self._fail(
                    'Bot ko is group ka admin hona chahiye participants '
                    'list ke liye (CHAT_ADMIN_REQUIRED)')
            if 'ApiIdInvalid' in name or 'ApiHashInvalid' in name \
                    or 'ApiInvalid' in name:
                return self._fail(
                    'MTProto api_id/api_hash galat hai — my.telegram.org '
                    'se dobara copy karke save karo')
            if 'ChannelInvalid' in name or 'ChannelPrivate' in name:
                return self._fail(
                    'Group MTProto se nahi mila — bot is group ka '
                    'member/admin hai?')
            return self._fail(f'Member sync failed ({name})')
        merged = []
        for raw in (group.get('member_ids') or []):
            try:
                mid = int(raw)
            except (TypeError, ValueError):
                continue
            if mid not in merged:
                merged.append(mid)
        before = len(merged)
        synced = 0
        for person in participants or []:
            if person.get('is_bot'):
                continue
            try:
                uid = int(person.get('id') or 0)
            except (TypeError, ValueError):
                continue
            if uid <= 0:
                continue
            synced += 1
            if uid not in merged:
                merged.append(uid)
            full_name = ' '.join(
                p for p in (str(person.get('first_name') or ''),
                            str(person.get('last_name') or '')) if p)
            try:
                await self.db.set_user_identity(
                    uid, full_name, str(person.get('username') or ''))
            except Exception:
                logger.debug('Could not record synced member identity',
                             exc_info=True)
        await store.db.save_group(
            chat_int, {'member_ids': merged[-1000:]})
        return self._ok(sent=True, synced=synced, added=len(merged) - before,
                        known=len(merged), chat_id=str(chat_int))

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

    async def _prepare_broadcast(self, body: dict):
        '''Validate a broadcast body and build send() kwargs.
        Returns (send_kwargs, media_token, image_token, error_response).'''
        actor = body.get('actor_id')
        if actor in (None, ''):
            actor = self.cfg.telegram.admin_id
        if actor in (None, ''):
            actor = ADMIN_CHAT_USER_ID
        try:
            actor = int(actor)
        except (TypeError, ValueError):
            return None, [], '', self._fail('actor_id must be numeric')
        try:
            delete_after = float(body.get('delete_after_seconds') or 0)
        except (TypeError, ValueError):
            return None, [], '', self._fail('delete_after_seconds must be a number')
        if not 0 <= delete_after <= 86400:
            return None, [], '', self._fail(
                'delete_after_seconds must be between 0 and 86400')
        payment_payload = (bool(body.get('payment_screenshot'))
                           or str(body.get('kind') or '').casefold()
                           == 'payment_screenshot')
        if payment_payload:
            payment_template = str(body.get('payment_template') or '').strip()
            batch = bool(body.get('payment_batch')) \
                or payment_template.casefold() == 'all'
            if payment_template.casefold() in ('all', 'random'):
                payment_template = ''
            svc = self._pay_screenshot_service()
            if payment_template:
                known = {str(m.get('id')) for m in svc.templates()}
                if payment_template not in known:
                    return None, [], '', self._fail(
                        'Payment screenshot template not found', 404)
            try:
                if batch:
                    cfg = await svc.get_config()
                    # Per-broadcast override from the Send-to controls:
                    # "is baar kitne images jayenge" applies immediately
                    # without needing a separate config save first.
                    if body.get('batch_limit') is not None:
                        try:
                            bl = int(body['batch_limit'])
                        except (TypeError, ValueError):
                            return None, [], '', self._fail(
                                'batch_limit must be a whole number')
                        if not 0 <= bl <= 100:
                            return None, [], '', self._fail(
                                'batch_limit must be between 0 and 100 '
                                '(0 = all templates)')
                        cfg = {**cfg, 'batch_limit': bl}
                    results = await svc.generate_batch(
                        payment_template or None, config=cfg)
                else:
                    results = [await svc.generate(payment_template or None)]
            except Exception as exc:
                logger.warning('Payment screenshot broadcast generation failed '
                               '(%s)', type(exc).__name__)
                return None, [], '', self._fail(
                    str(exc) or 'Could not generate payment screenshot')
            if not results:
                return None, [], '', self._fail(
                    'Could not generate payment screenshots')
            streams = []
            for result in results:
                stream = BytesIO(result['jpeg'])
                stream.name = 'payment-screenshot.jpg'
                streams.append(stream)
            text = str(body.get('text') or '').strip() or results[0]['caption']
            return {
                'actor_id': actor, 'kind': 'photo', 'text': text,
                'buttons': BroadcastService.clean_inline_buttons(
                    body.get('buttons')),
                'group_ids': body.get('group_ids'),
                'user_ids': body.get('user_ids'),
                'all_users': bool(body.get('all_users')),
                'media': streams[0], 'media_list': streams,
                'delete_after_seconds': delete_after,
                'audience': str(body.get('audience') or 'all'),
                'allow_user_targets': True,
            }, [], '', None
        media = body.get('media')
        image_token = str(body.get('image_token') or '')
        if image_token:
            resolved_image = await self._resolve_ai_image(image_token)
            if resolved_image:
                media = resolved_image
        media_token = str(body.get('media_token') or '')
        # Multiple files: the composer can stage several photos and send
        # them as one Telegram album (media_list, chunked by the service
        # into groups of 10). media_tokens carries every staged token in
        # order (media_token above stays the first one for compatibility).
        media_tokens: list[str] = []
        raw_tokens = body.get('media_tokens')
        if isinstance(raw_tokens, (list, tuple)):
            for tok in raw_tokens:
                tok = str(tok or '').strip()
                if tok and tok not in media_tokens:
                    media_tokens.append(tok)
        media_tokens = media_tokens[:20]
        multi_streams = None
        if len(media_tokens) > 1:
            resolved_multi = []
            for tok in media_tokens:
                item = await self._resolve_staged_media(tok)
                if item is None:
                    return None, media_tokens, image_token, self._fail(
                        'Staged media not found (it may already have been '
                        'used or cleaned up). Please attach the files again.')
                resolved_multi.append(item)
            if any(str(i.get('kind') or '') != 'photo'
                   for i in resolved_multi):
                return None, media_tokens, image_token, self._fail(
                    'Multiple files are supported for photos only (one '
                    'album). Send documents/videos one file at a time.')
            multi_streams = []
            for item in resolved_multi:
                stream = BytesIO(item['data'])
                stream.name = item['filename']
                multi_streams.append(stream)
            media = multi_streams[0]
        # Peek, don't pop: the staged token is only consumed after a
        # successful send, so a failed broadcast can be retried as-is.
        # Resolution checks RAM first, then persisted Filebase/GridFS
        # storage, so a bot restart no longer loses the attachment.
        uploaded = await self._resolve_staged_media(media_token) \
            if media_token else None
        kind = str(body.get('kind') or 'text')
        if multi_streams:
            kind = 'photo'
        if uploaded is not None:
            stream = BytesIO(uploaded['data'])
            stream.name = uploaded['filename']
            media = stream
            if kind in ('', 'text'):
                kind = uploaded['kind']
        # Staged media is persisted (Filebase/GridFS), so reaching this
        # point means the token genuinely no longer exists (already used,
        # cleaned up after 7 days, or staged before persistent storage).
        # Fail loudly instead of sending a photo-kind broadcast with no
        # media, which fails cryptically on every single target.
        if media_token and uploaded is None and not media:
            return None, media_token, image_token, self._fail(
                'Staged media not found (it may already have been used or '
                'cleaned up). Please attach the image again.')
        if image_token and media is None:
            return None, media_token, image_token, self._fail(
                'Generated image not found. Please attach or generate it again.')
        send_kwargs = {
            'actor_id': actor, 'kind': kind,
            'text': str(body.get('text') or ''),
            'buttons': BroadcastService.clean_inline_buttons(
                body.get('buttons')),
            'group_ids': body.get('group_ids'),
            'user_ids': body.get('user_ids'),
            'all_users': bool(body.get('all_users')),
            'media': media, 'delete_after_seconds': delete_after,
            'audience': str(body.get('audience') or 'all'),
        }
        if multi_streams:
            send_kwargs['media_list'] = multi_streams
        consumed_tokens = media_tokens or ([media_token] if media_token else [])
        return send_kwargs, consumed_tokens, image_token, None

    async def _consume_broadcast_tokens(self, media_tokens, image_token, result):
        # Consume staged media only on a fully successful send. On any
        # failure (including partial delivery) the tokens stay valid so
        # the failed recipients can be resent with the same attachment.
        if result.get('sent') and not result.get('failed'):
            tokens = ([media_tokens] if isinstance(media_tokens, str)
                      else list(media_tokens or []))
            for media_token in tokens:
                if media_token:
                    self._broadcast_media.pop(media_token, None)
                    await self._delete_staged_media(
                        'broadcast-staged', media_token)
            if image_token:
                self._ai_images.pop(image_token, None)
                await self._delete_staged_media('ai-images', image_token)

    async def broadcasts(self, request):
        if request.method == 'GET':
            return self._ok(history=await self.db.list_broadcasts())
        body = await self._json(request)
        send_kwargs, media_token, image_token, err = \
            await self._prepare_broadcast(body)
        if err is not None:
            return err
        result = await self._broadcast_service().send(**send_kwargs)
        await self._consume_broadcast_tokens(media_token, image_token, result)
        if not result.get('ok') and result.get('error'):
            return self._fail(result['error'])
        # Attempted broadcasts (even partly failed) are successful requests:
        # report counts instead of an ok:false body the client turns into a
        # cryptic "HTTP 200" error.
        return self._ok(**{k: v for k, v in result.items() if k != 'ok'})

    async def broadcasts_stream(self, request):
        '''NDJSON streaming variant of POST /api/broadcasts: one
        {"type":"progress",...} line per target, then a final
        {"type":"result",...} line. Validation errors still return a
        plain JSON error before streaming starts — EXCEPT payment
        broadcasts: there _prepare_broadcast generates every receipt
        image first (tens of seconds on Render's free CPU), so the
        stream is prepared FIRST and heartbeat "preparing" lines keep
        the connection alive (otherwise the gateway's first-byte
        timeout kills it with a 502 mid-generation).'''
        body = await self._json(request)
        is_payment = bool(body.get('payment_screenshot')) \
            or str(body.get('kind') or '').casefold() \
            == 'payment_screenshot'
        queue: asyncio.Queue = asyncio.Queue()

        async def on_progress(payload):
            await queue.put({'type': 'progress', **payload})

        async def run():
            try:
                if is_payment:
                    prepare_task = asyncio.create_task(
                        self._prepare_broadcast(body))
                    while not prepare_task.done():
                        done, _pending = await asyncio.wait(
                            {prepare_task}, timeout=5)
                        if prepare_task not in done:
                            await queue.put({'type': 'preparing'})
                    send_kwargs, media_token, image_token, err = \
                        prepare_task.result()
                    if err is not None:
                        message = 'Broadcast failed'
                        try:
                            payload = json.loads(err.text)
                            message = payload.get('error') or message
                        except Exception:
                            pass
                        await queue.put({'type': 'error', 'error': message})
                        return
                else:
                    send_kwargs, media_token, image_token, err = \
                        await self._prepare_broadcast(body)
                    if err is not None:
                        return
                result = await self._broadcast_service().send(
                    **send_kwargs, on_progress=on_progress)
            except Exception:
                logger.exception('Streaming broadcast failed')
                await queue.put({'type': 'error',
                                 'error': 'Broadcast failed unexpectedly'})
                return
            await self._consume_broadcast_tokens(media_token, image_token, result)
            await queue.put({
                'type': 'result',
                'result': {k: v for k, v in result.items() if k != 'ok'},
                'ok': bool(result.get('ok')),
                'error': result.get('error') or ''})

        if not is_payment:
            # Preserve the plain-JSON validation contract for regular
            # broadcasts (fast validation, no generation phase).
            send_kwargs, media_token, image_token, err = \
                await self._prepare_broadcast(body)
            if err is not None:
                return err
            queue2 = queue

            async def run_prepared():
                try:
                    result = await self._broadcast_service().send(
                        **send_kwargs, on_progress=on_progress)
                except Exception:
                    logger.exception('Streaming broadcast failed')
                    await queue2.put({'type': 'error',
                                      'error': 'Broadcast failed unexpectedly'})
                    return
                await self._consume_broadcast_tokens(
                    media_token, image_token, result)
                await queue2.put({
                    'type': 'result',
                    'result': {k: v for k, v in result.items() if k != 'ok'},
                    'ok': bool(result.get('ok')),
                    'error': result.get('error') or ''})

            task = asyncio.create_task(run_prepared())
        else:
            task = asyncio.create_task(run())
        resp = web.StreamResponse(
            status=200, headers={'Content-Type': 'application/x-ndjson'})
        await resp.prepare(request)
        try:
            while True:
                item = await queue.get()
                await resp.write(
                    (json.dumps(item, default=_json_safe) + '\n').encode())
                if item.get('type') in ('result', 'error'):
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            task.cancel()
        finally:
            if not task.done():
                task.cancel()
        return resp

    async def broadcast_generate(self, request):
        '''Draft broadcast text (and optionally an AI image) from a topic.'''
        body = await self._json(request)
        topic = str(body.get('prompt') or body.get('text') or '').strip()
        if not topic:
            return self._fail('prompt is required')
        services = self._services()
        if services is None or getattr(services, 'registry', None) is None:
            return self._fail('Model services are not ready', 503)
        text = await self._schedule_service()._generate_text(topic)
        if not text:
            return self._fail('Could not generate a message, try again', 502)
        image_token = ''
        chat = getattr(services, 'chat', None)
        if body.get('with_image') and chat is not None \
                and getattr(chat, 'image_engine', None) is not None:
            try:
                image_bytes, _caption = await chat.imagine(
                    ADMIN_CHAT_USER_ID, topic)
            except Exception:
                image_bytes = None
            if image_bytes:
                image_token = secrets.token_hex(8)
                self._ai_images[image_token] = image_bytes
                await self._persist_staged_media(
                    'ai-images', image_token, image_bytes,
                    'ai-image.png', 'image/png', 'photo')
        return self._ok(text=text, image_token=image_token)

    async def broadcast_upload(self, request):
        '''Stage a local file for the next broadcast (persisted token).'''
        body = await self._json(request)
        filename = str(body.get('filename') or 'upload')[:255]
        if not str(body.get('data') or ''):
            return self._fail('File data is required')
        try:
            data = self._decode_data(str(body['data']))
        except RuntimeError as exc:
            return self._fail(str(exc))
        if not data:
            return self._fail('The selected file is empty')
        content_type = str(body.get('content_type') or
                           mimetypes.guess_type(filename)[0] or
                           'application/octet-stream')
        kind = str(body.get('kind') or '').casefold()
        if kind not in MEDIA_METHODS or kind == 'text':
            if content_type.startswith('image/'):
                kind = 'photo'
            elif content_type.startswith('video/'):
                kind = 'video'
            else:
                kind = 'document'
        limit_mb = self.cfg.files.max_file_size_mb if self.cfg.files else 20
        if len(data) > max(1, limit_mb) * 1024 * 1024:
            return self._fail(f'File exceeds the {limit_mb} MB limit')
        # Staging persists the bytes (Filebase first, GridFS fallback) so
        # the token survives bot restarts; RAM is only a fast-path cache.
        return self._ok(**await self._stage_broadcast_data(
            data, filename, content_type, kind=kind))

    # ---- broadcast templates (saved posts: text + optional media) ----

    def _templates_coll(self):
        return self.db.collection(self.BROADCAST_TEMPLATES)

    @staticmethod
    def _template_view(doc: dict) -> dict:
        if not doc:
            return {}
        return {
            'id': str(doc.get('_id')),
            'name': doc.get('name') or '',
            'text': doc.get('text') or '',
            'buttons': BroadcastService.clean_inline_buttons(
                doc.get('buttons')),
            'kind': doc.get('kind') or 'text',
            'has_media': bool(doc.get('media_data') or doc.get('media_key')),
            'media_name': doc.get('media_name') or '',
            'media_type': doc.get('media_type') or '',
            'media_kb': (int(doc.get('media_size') or 0) // 1024
                         if doc.get('media_size')
                         else (len(doc.get('media_data') or '') * 3 // 4) // 1024),
            'created_at': _json_safe(doc.get('created_at')),
            'updated_at': _json_safe(doc.get('updated_at')),
        }

    async def _store_template_media(self, tid: str, filename: str,
                                    ctype: str, raw: bytes) -> dict:
        '''Store template media in Filebase (Mongo base64 fallback).

        New templates never embed media in Mongo when Filebase works;
        the legacy media_data field remains the fallback so previews and
        scheduled sends keep working even while storage is unreachable.'''
        fields = {'media_data': '', 'media_name': filename or '',
                  'media_type': ctype or '', 'media_storage': '',
                  'media_bucket': '', 'media_key': '', 'media_size': len(raw)}
        try:
            client = await self._media_storage_client()
        except Exception:
            client = None
        if client is not None and getattr(client, 'configured', False) \
                and getattr(client, 'bucket', ''):
            key = f'broadcast-templates/{tid}/{filename}'
            try:
                await client.put_object(key, raw, ctype or 'application/octet-stream')
                fields.update({'media_storage': 'filebase',
                               'media_bucket': client.bucket, 'media_key': key})
                return fields
            except Exception:
                logger.warning('Filebase template media put failed for %s; '
                               'keeping the Mongo copy', tid, exc_info=True)
        fields.update({'media_data': base64.b64encode(raw).decode(),
                       'media_storage': 'mongo'})
        return fields

    async def _delete_template_media_object(self, doc: dict | None) -> None:
        if not doc or not doc.get('media_key'):
            return
        try:
            client = await self._media_storage_client()
            bucket = doc.get('media_bucket') or getattr(client, 'bucket', '')
            await client.for_bucket(bucket).delete_object(doc['media_key'])
        except Exception:
            logger.debug('Could not delete template media object', exc_info=True)

    async def _template_media_bytes(self, doc: dict, *,
                                    migrate: bool = False) -> bytes | None:
        '''Template media bytes from Filebase, else the legacy Mongo copy.

        With migrate=True a legacy Mongo copy is uploaded to Filebase and
        the doc switched over (bytes are still returned either way, so the
        dashboard preview works before and after migration).'''
        if not doc:
            return None
        if doc.get('media_key'):
            try:
                client = await self._media_storage_client()
                bucket = doc.get('media_bucket') or getattr(client, 'bucket', '')
                return await client.for_bucket(bucket).get_object(doc['media_key'])
            except Exception:
                logger.warning('Filebase template media fetch failed for %s',
                               doc.get('_id'), exc_info=True)
                if not doc.get('media_data'):
                    return None
        if doc.get('media_data'):
            try:
                raw = base64.b64decode(str(doc['media_data']))
            except Exception:
                return None
            if migrate and raw and not doc.get('media_key'):
                try:
                    fields = await self._store_template_media(
                        str(doc.get('_id') or ''),
                        str(doc.get('media_name') or 'media'),
                        str(doc.get('media_type') or ''), raw)
                    if fields.get('media_key'):
                        await self._templates_coll().update_one(
                            {'_id': doc.get('_id')}, {'$set': fields})
                except Exception:
                    logger.debug('Template media migration skipped', exc_info=True)
            return raw or None
        return None

    async def broadcast_templates(self, request):
        '''GET: list templates (no media bytes). POST: create/update one.

        Media arrives as {filename, content_type, data} (base64), from a
        fresh file upload or from a staged broadcast token. A template with
        media sends that media with its caption text.'''
        coll = self._templates_coll()
        if request.method == 'GET':
            scope = self._cache_bot_key()
            cached = self._templates_cache.get(scope)
            if cached is not None and time.monotonic() - cached[0] < 30:
                return self._ok(templates=cached[1])
            docs = [doc async for doc in coll.find({}).sort('updated_at', -1)
                    .limit(200)]
            views = [self._template_view(d) for d in docs]
            self._templates_cache[scope] = (time.monotonic(), views)
            return self._ok(templates=views)
        body = await self._json(request)
        name = str(body.get('name') or '').strip()[:120]
        text = str(body.get('text') or '')[:4000]
        buttons = BroadcastService.clean_inline_buttons(body.get('buttons'))
        kind_in = str(body.get('kind') or '').casefold()
        if kind_in and kind_in not in MEDIA_METHODS:
            return self._fail('Unsupported media type')
        media_upload = None
        media_token = str(body.get('media_token') or '')
        image_token = str(body.get('image_token') or '')
        if body.get('media'):
            try:
                media_upload = self._campaign_decode_upload(
                    body.get('media'), 'Template media',
                    max_bytes=20 * 1024 * 1024)
            except RuntimeError as exc:
                return self._fail(str(exc))
        elif media_token:
            staged = await self._resolve_staged_media(media_token)
            if staged is None:
                return self._fail(
                    'Staged media not found — attach the file again, then '
                    'save as template.')
            media_upload = {
                'filename': staged.get('filename') or 'media',
                'content_type': staged.get('content_type') or '',
                'data': base64.b64encode(staged.get('data') or b'').decode(),
            }
            if kind_in in ('', 'text'):
                kind_in = staged.get('kind') or 'photo'
        elif image_token:
            raw = await self._resolve_ai_image(image_token)
            if raw is None:
                return self._fail(
                    'Generated image not found — attach or generate it again.')
            media_upload = {
                'filename': 'ai-image.png',
                'content_type': 'image/png',
                'data': base64.b64encode(raw).decode(),
            }
            if kind_in in ('', 'text'):
                kind_in = 'photo'
        if not text.strip() and not media_upload and not body.get('id'):
            return self._fail('Write a message or attach media first')
        kind = kind_in or ('photo' if media_upload else 'text')
        tid = str(body.get('id') or '').strip()
        existing = None
        if tid:
            existing = await coll.find_one({'_id': tid})
            if not existing:
                return self._fail('Template not found', 404)
        now = datetime.now(timezone.utc)
        if existing:
            update = {'name': name or existing.get('name') or 'Untitled template',
                      'text': text, 'buttons': buttons,
                      'kind': kind, 'updated_at': now}
            if media_upload:
                old_key = (existing or {}).get('media_key')
                update.update(await self._store_template_media(
                    tid, media_upload['filename'],
                    media_upload['content_type'],
                    base64.b64decode(media_upload['data'])))
                if old_key and old_key != update.get('media_key'):
                    await self._delete_template_media_object(existing)
            elif body.get('clear_media'):
                await self._delete_template_media_object(existing)
                update.update({'media_data': '', 'media_name': '',
                               'media_type': '', 'media_storage': '',
                               'media_bucket': '', 'media_key': '',
                               'media_size': 0, 'kind': 'text'})
            await coll.update_one({'_id': tid}, {'$set': update})
            doc = await coll.find_one({'_id': tid})
            self._templates_cache.clear()
            return self._ok(template=self._template_view(doc or existing))
        tid = secrets.token_hex(8)
        while await coll.find_one({'_id': tid}):
            tid = secrets.token_hex(8)
        doc = {
            '_id': tid,
            'name': name or (text.strip().splitlines()[0][:60] if text.strip()
                             else 'Untitled template'),
            'text': text,
            'buttons': buttons,
            'kind': kind,
            'media_data': '',
            'media_name': media_upload['filename'] if media_upload else '',
            'media_type': media_upload['content_type'] if media_upload else '',
            'media_storage': '', 'media_bucket': '', 'media_key': '',
            'media_size': 0,
            'created_at': now, 'updated_at': now,
        }
        if media_upload:
            doc.update(await self._store_template_media(
                tid, media_upload['filename'], media_upload['content_type'],
                base64.b64decode(media_upload['data'])))
        await coll.insert_one(doc)
        self._templates_cache.clear()
        return self._ok(template=self._template_view(doc))

    async def broadcast_template_delete(self, request):
        tid = str(request.match_info.get('tid') or '')
        coll = self._templates_coll()
        doc = await coll.find_one({'_id': tid})
        result = await coll.delete_one({'_id': tid})
        self._templates_cache.clear()
        if result.deleted_count:
            await self._delete_template_media_object(doc)
        return self._ok(deleted=bool(result.deleted_count))

    async def broadcast_template_media(self, request):
        doc = await self._templates_coll().find_one(
            {'_id': str(request.match_info.get('tid') or '')})
        if not doc or not (doc.get('media_data') or doc.get('media_key')):
            return self._fail('No media for this template', 404)
        raw = await self._template_media_bytes(doc, migrate=True)
        if not raw:
            return self._fail('No media for this template', 404)
        return web.Response(
            body=raw, content_type=doc.get('media_type') or 'image/png',
            headers={'Cache-Control': 'private, max-age=300'})

    async def schedule(self, request):
        if request.method == 'GET':
            return self._ok(schedules=await self.db.list_scheduled())
        body = await self._json(request)
        text = str(body.get('text') or '').strip()
        ai_prompt_early = str(body.get('ai_prompt') or '').strip()
        kind = str(body.get('kind') or 'text').casefold()
        payment_schedule = (kind == 'payment_screenshot'
                            or bool(body.get('payment_screenshot')))
        template_id = str(body.get('template_id') or '').strip()[:64]
        template_doc = None
        if template_id and not payment_schedule:
            template_doc = await self._templates_coll().find_one(
                {'_id': template_id})
            if not template_doc:
                return self._fail('Template not found', 404)
            if not text:
                text = str(template_doc.get('text') or '').strip()
        payment_template = ''
        payment_template_name = ''
        payment_batch = False
        if payment_schedule:
            requested = str(body.get('payment_template') or '').strip()
            requested_batch = bool(body.get('payment_batch'))
            if requested.casefold() == 'random':
                # Random design per image (batch repeats random pool,
                # it must NOT become the all-templates batch).
                payment_template = ''
                payment_template_name = 'Random receipt'
                payment_batch = requested_batch
            elif requested and requested.casefold() not in ('', 'random', 'all'):
                meta = next(
                    (m for m in self._pay_screenshot_service().templates()
                     if str(m.get('id')) == requested), None)
                if meta is None:
                    return self._fail('Payment screenshot template not found', 404)
                # A chosen template + batch = repeat THAT design per
                # image (not all templates).
                payment_template = requested
                payment_template_name = str(meta.get('label') or requested)
                payment_batch = requested_batch
            elif requested_batch or requested.casefold() == 'all':
                payment_template = ''
                payment_template_name = 'All templates'
                payment_batch = True
            else:
                payment_template = ''
                payment_template_name = 'Random receipt'
            kind = 'payment_screenshot'
        try:
            schedule_batch_limit = int(body.get('batch_limit')
                                       if body.get('batch_limit') is not None
                                       else 0)
        except (TypeError, ValueError):
            return self._fail('batch_limit must be a whole number')
        if not 0 <= schedule_batch_limit <= 100:
            return self._fail(
                'batch_limit must be between 0 and 100 (0 = all templates)')
        if not payment_schedule and not text and not ai_prompt_early:
            return self._fail('Message text is required')
        # Inline buttons: explicit body buttons win; otherwise snapshot the
        # template's buttons so the schedule is stable if the template is
        # later edited.
        buttons = BroadcastService.clean_inline_buttons(body.get('buttons'))
        if not buttons and template_doc:
            buttons = BroadcastService.clean_inline_buttons(
                template_doc.get('buttons'))
        try:
            interval_minutes = int(body.get('interval_minutes') or 0)
        except (TypeError, ValueError):
            return self._fail('interval_minutes must be a whole number of minutes')
        if interval_minutes < 0 or interval_minutes > 43200:
            return self._fail(
                'interval_minutes must be between 0 and 43200 (30 days)')
        if interval_minutes > 0 and body.get('hour') in (None, ''):
            hour, minute = 0, 0
        else:
            try:
                hour = int(body.get('hour'))
                minute = int(body.get('minute', 0))
            except (TypeError, ValueError):
                return self._fail('hour and minute must be numbers')
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            return self._fail('Invalid hour or minute')
        if not payment_schedule and kind not in MEDIA_METHODS:
            return self._fail('Unsupported media type')
        run_date = str(body.get('date') or '').strip()
        if interval_minutes > 0:
            # Interval entries repeat forever; they never carry a one-off date.
            run_date = ''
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
        zone_name = str(body.get('timezone') or '').strip()
        if zone_name:
            try:
                from zoneinfo import ZoneInfo
                ZoneInfo(zone_name)
            except Exception:
                return self._fail('Invalid timezone')
        group_ids = [str(x) for x in (body.get('group_ids') or [])]
        user_ids = ([str(x) for x in (body.get('user_ids') or [])
                     if str(x).strip()] if payment_schedule else [])
        all_users = bool(body.get('all_users')) if payment_schedule else False
        audience = ''
        if payment_schedule:
            has_users = bool(user_ids or all_users)
            audience = ('all' if (group_ids and has_users)
                        else ('users' if has_users else 'groups'))
        entry = {
            'id': str(body.get('id') or new_schedule_id()),
            'hour': hour,
            'minute': minute,
            'date': run_date,
            # Template schedules carry their own kind/media resolution in
            # ScheduleService; plain schedules keep the submitted kind.
            'kind': ('payment_screenshot' if payment_schedule else
                     (str(template_doc.get('kind') or 'photo').casefold()
                      if template_doc and (template_doc.get('media_data')
                                           or template_doc.get('media_key'))
                      else kind)),
            'template_id': template_id,
            'template_name': str(template_doc.get('name') or '')[:120]
            if template_doc else '',
            'template_kind': str(template_doc.get('kind') or '')
            if template_doc else '',
            'payment_template': payment_template,
            'payment_template_name': payment_template_name,
            'payment_batch': payment_batch,
            'batch_limit': schedule_batch_limit if payment_schedule else 0,
            'payment_ai_prompt': str(body.get('payment_ai_prompt') or '').strip()[:500],
            'interval_minutes': interval_minutes,
            'created_at': str(body.get('created_at') or '')
            or datetime.now(timezone.utc).isoformat(),
            'last_run_at': str(body.get('last_run_at') or ''),
            'user_ids': user_ids,
            'all_users': all_users,
            'audience': audience,
            'media': str(body.get('media') or ''),
            'media_file_id': str(body.get('media_file_id') or ''),
            'delete_after_seconds': delete_after,
            'timezone': zone_name,
            'notify_admin': bool(body.get('notify_admin')),
            'ai_prompt': str(body.get('ai_prompt') or '').strip()[:500],
            'text': text[:4000],
            'buttons': buttons,
            'group_ids': group_ids,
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

    # ---- learning assets (PDF / image documents fed into learning) ----

    @staticmethod
    def _asset_view(doc: dict) -> dict:
        return {
            'id': str(doc.get('id') or doc.get('_id') or ''),
            'filename': doc.get('filename') or '',
            'kind': doc.get('kind') or '',
            'tag': doc.get('tag') or '',
            'caption': doc.get('caption') or '',
            'excerpt': doc.get('excerpt') or '',
            'storage': doc.get('storage') or '',
            'content_type': doc.get('content_type') or '',
            'size': doc.get('size') or 0,
            'chars': doc.get('chars') or 0,
            'status': doc.get('status') or '',
            'created_at': _json_safe(doc.get('created_at')),
        }

    @staticmethod
    def _clean_excerpt(text: str, limit: int = 300) -> str:
        '''Short preview text with OCR labels (TEXT:/DESCRIPTION:) removed.
        Used only for the dashboard list preview — never sent to users.'''
        cleaned = ' '.join(str(text or '').split()).strip()
        cleaned = re.sub(r'\b(TEXT|DESCRIPTION|CAPTION):\s*', '',
                         cleaned, flags=re.IGNORECASE).strip()
        if len(cleaned) > limit:
            cut = cleaned[:limit]
            dot = cut.rfind('. ')
            cleaned = (cut[:dot + 1] if dot > limit // 2
                       else cut.rsplit(' ', 1)[0].rstrip())
        return cleaned

    @staticmethod
    def _parse_auto_tag(text: str) -> str:
        '''The TAG: topic phrase from vision decode output ('' if the
        model did not produce one). Used when an image is saved bina tag.'''
        match = re.search(r'(?im)^TAG:\s*(.+)$', str(text or ''))
        if not match:
            return ''
        cleaned = ' '.join(match.group(1).split()).strip().strip('".\'')
        if len(cleaned) > 120:
            cleaned = cleaned[:120].rsplit(' ', 1)[0].rstrip()
        return cleaned

    @staticmethod
    def _strip_decode_labels(text: str) -> str:
        '''Vision decode output without the TAG:/CAPTION: lines — the
        TEXT/DESCRIPTION part is what gets indexed into RAG.'''
        kept = [line for line in str(text or '').splitlines()
                if not re.match(r'\s*(TAG|CAPTION)\s*:', line, flags=re.I)]
        return '\n'.join(kept).strip()

    async def _vision_ocr_text(self, services, image_b64: str) -> str:
        '''OCR/describe one image with the current vision model.'''
        engine = await services.registry.engine_for_user(ADMIN_CHAT_USER_ID)
        messages = [
            {'role': 'system',
             'content': 'Extract learning material from this image. '
                        'First transcribe ALL visible text verbatim '
                        '(OCR) under a TEXT: heading. Then under '
                        'DESCRIPTION: briefly describe anything else '
                        'useful for future answers (diagrams, tables, '
                        'products, layout). Do not guess identities. '
                        'Finally under TAG: give a short topic phrase '
                        '(3-6 words, keywords only) naming what this '
                        'image is about, e.g. "Spurs Live daily profit".'},
            {'role': 'user',
             'content': [
                 {'type': 'text',
                  'text': 'Extract the text and describe this image '
                          'for future learning.'},
                 {'type': 'image_url',
                  'image_url': {
                      'url': f'data:image/jpeg;base64,{image_b64}'}}]},
        ]
        result, _spec = await services.registry.complete(
            ADMIN_CHAT_USER_ID, messages, primary=engine,
            max_tokens=2048, temperature=0.2)
        content = result.message.get('content') or ''
        if isinstance(content, list):
            content = ''.join(
                str(part.get('text') or '') if isinstance(part, dict)
                else str(part) for part in content)
        return str(content).strip()

    async def learning_assets(self, request):
        '''Company file library: every uploaded file is stored with its
        tag (in Filebase/S3 when media storage is configured, else the
        MongoDB fallback) and delivered back to users on request. Text
        that can be extracted (embedded PDF/document text, image OCR) is
        also indexed into the shared knowledge base. PDFs are never
        OCR'd — scanned PDFs without embedded text are stored only.'''
        col = self.db.collection('learning_assets')
        if request.method == 'GET':
            docs = [self._asset_view(doc) async for doc in
                    col.find({}).sort('created_at', -1).limit(100)]
            return self._ok(assets=docs)
        body = await self._json(request)
        if 'data' not in body or not body.get('filename'):
            return self._fail('filename and data are required')
        from sirchatalot.tg.handlers import sanitize_filename
        filename = sanitize_filename(str(body['filename']))
        # Tag: required for files/PDFs, optional for images. An image
        # saved bina tag is auto-decoded by the vision model and gets an
        # auto-generated tag from its content (see below).
        tag = str(body.get('tag') or '').strip()[:200]
        # Optional admin caption: the exact short line users see with the
        # file. Blank = RAG text first line or tag is used instead.
        admin_caption = ' '.join(
            str(body.get('caption') or '').split()).strip()[:200]
        raw_data = str(body['data'])
        content_type = (str(body.get('content_type') or '').strip().lower()
                        or self._data_url_content_type(raw_data)
                        or (mimetypes.guess_type(filename)[0] or ''))
        try:
            data = self._decode_data(raw_data)
        except RuntimeError as exc:
            return self._fail(str(exc))
        if not data:
            return self._fail('The selected file is empty')
        limit_mb = self.cfg.files.max_file_size_mb if self.cfg.files else 20
        if len(data) > max(1, limit_mb) * 1024 * 1024:
            return self._fail(f'File exceeds the {limit_mb} MB limit')
        services = self._services()
        if services is None:
            return self._fail('Chat services are not ready', 503)
        ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
        # PDFs never need a vision model — their text is extracted directly.
        is_pdf = ext == 'pdf' or content_type == 'application/pdf'
        image_exts = ('png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp', 'tiff',
                      'tif', 'heic', 'heif', 'avif', 'ico', 'svg')
        is_image = not is_pdf and (
            ext in image_exts or content_type.startswith('image/'))
        if is_image and not content_type:
            content_type = (mimetypes.guess_type(filename)[0]
                            or 'application/octet-stream')
        doc_exts = ('pdf', 'docx', 'doc', 'pptx', 'ppt', 'txt', 'md', 'csv', 'log')
        # Every other file type (zip, xlsx, audio, video, ...) is stored
        # as-is for delivery; only text-bearing kinds get indexed text.
        kind = ('pdf' if is_pdf else 'image' if is_image
                else 'document' if ext in doc_exts else 'file')
        if not tag and not is_image:
            return self._fail('Tag is required — har file (image ke alawa) tag ke saath save hoti hai')
        text = ''
        if is_image:
            # Best-effort OCR for indexing; the file itself is kept for
            # delivery even when no vision model is available.
            try:
                if services.registry is not None and services.chat is not None:
                    spec = await services.registry.spec_for_user(
                        ADMIN_CHAT_USER_ID)
                    if spec.vision:
                        from sirchatalot.tg.utils import resize_image_b64
                        image_b64 = await resize_image_b64(
                            data, self.cfg.chat.image_size)
                        if image_b64:
                            text = await self._vision_ocr_text(
                                services, image_b64)
            except Exception:
                logger.warning('Learning image OCR failed; storing only',
                               exc_info=True)
                text = ''
        elif is_pdf or ext in doc_exts:
            if services.files_proc is not None:
                extract_name = (filename + '.pdf'
                                if is_pdf and ext != 'pdf' else filename)
                try:
                    extracted = await services.files_proc.convert_bytes_to_text(
                        data, extract_name)
                except Exception:
                    extracted = ''
                text = str(extracted).strip() if extracted else ''
            # PDFs are NEVER OCR'd: only embedded text is extracted.
            # Scanned/image-only PDFs have no embedded text and are
            # stored as-is (status 'stored') for delivery.
        # The file itself is the asset (delivered to users on request), so
        # a document with no extractable text is still stored — it just
        # carries a 'stored' status instead of 'indexed'.
        if is_image:
            # Auto-decode: bina tag wali image ka tag vision model ke
            # TAG: line se banta hai; vision na ho to filename stem hi
            # tag ban jata hai. TAG:/CAPTION: lines RAG text se hat jaati
            # hain taaki knowledge saaf rahe.
            if not tag:
                stem = filename.rsplit('.', 1)[0] if '.' in filename else filename
                tag = (self._parse_auto_tag(text)
                       or stem.replace('_', ' ').replace('-', ' ').strip()
                       or 'image')[:200]
            text = self._strip_decode_labels(text)
        if tag:
            indexed_text = (f'Topic: {tag}\nFilename: {filename}\n\n{text}'
                            if text else f'Topic: {tag}\nFilename: {filename}')
        elif text:
            indexed_text = text
        else:
            indexed_text = f'Filename: {filename}'
        try:
            blob_id = await self.db.put_document(
                COMMON_USER, filename, data,
                content_type=content_type or None, source='learning',
                replace=True)
            storage_kind = ('filebase' if str(blob_id or '').startswith('s3:')
                            else 'mongodb')
            if services.files_rag is not None:
                indexed_ok = await services.files_rag.process_text(
                    indexed_text, user_id=COMMON_USER, filename=filename)
                if text and not indexed_ok:
                    return self._fail('Could not index that asset')
            await self.db.upsert_file(
                COMMON_USER, filename, indexed_text[:300], True)
        except RuntimeError as exc:
            return self._fail(str(exc))
        asset_id = 'asset_' + secrets.token_hex(6)
        doc = {'_id': asset_id, 'id': asset_id, 'filename': filename,
               'kind': kind, 'tag': tag, 'caption': admin_caption,
               'storage': storage_kind,
               'content_type': content_type,
               'size': len(data), 'chars': len(indexed_text),
               'excerpt': self._clean_excerpt(text),
               'status': 'indexed' if text else 'stored',
               'created_at': datetime.now(timezone.utc)}
        # Re-uploading the same filename replaces the old library entry.
        await col.delete_many({'filename': filename})
        await col.insert_one(doc)
        return self._ok(asset=self._asset_view(doc),
                        extracted_chars=len(indexed_text),
                        preview=indexed_text[:240])

    async def learning_asset_delete(self, request):
        asset_id = request.match_info['id']
        col = self.db.collection('learning_assets')
        doc = (await col.find_one({'id': asset_id})
               or await col.find_one({'_id': asset_id}))
        if not doc:
            return self._fail('Learning asset not found', 404)
        filename = str(doc.get('filename') or '')
        services = self._services()
        if services is not None and services.files_rag is not None and filename:
            try:
                await services.files_rag.remove_file(COMMON_USER, filename)
            except Exception:
                logger.debug('Could not remove learning asset from RAG',
                             exc_info=True)
        if filename:
            await self.db.delete_file(COMMON_USER, filename)
            await self.db.delete_document(COMMON_USER, filename)
        await col.delete_one({'_id': doc.get('_id')})
        return self._ok(deleted=True)

    async def learning_asset_caption(self, request):
        '''Set/clear the admin caption shown with this file in chat.
        Empty caption clears it (RAG first line or tag is used instead).'''
        asset_id = request.match_info['id']
        col = self.db.collection('learning_assets')
        doc = (await col.find_one({'id': asset_id})
               or await col.find_one({'_id': asset_id}))
        if not doc:
            return self._fail('Learning asset not found', 404)
        body = await self._json(request)
        caption = ' '.join(str(body.get('caption') or '').split()).strip()[:200]
        await col.update_one({'_id': doc.get('_id')},
                             {'$set': {'caption': caption}})
        doc['caption'] = caption
        return self._ok(asset=self._asset_view(doc))

    # ---- training examples (reviewed Q/A pairs) ----

    def _training_view(self, doc: dict) -> dict:
        item = dict(doc)
        item.pop('_id', None)
        item['created_at'] = _json_safe(item.get('created_at'))
        return item

    async def training_examples(self, request):
        col = self.db.collection('training_examples')
        if request.method == 'GET':
            docs = [self._training_view(doc) async for doc in
                    col.find({}).sort('created_at', -1).limit(500)]
            counts = {'approved': 0, 'pending': 0, 'rejected': 0}
            for doc in docs:
                if doc.get('status') in counts:
                    counts[doc['status']] += 1
            wanted = str(request.query.get('status') or '')
            shown = [d for d in docs if not wanted or d.get('status') == wanted]
            return self._ok(examples=shown, total=len(docs), counts=counts,
                            auto_capture=(await self.db.get_meta(
                                'training_auto_capture')) != '0')
        body = await self._json(request)
        user_text = str(body.get('user_text') or '').strip()
        reply = str(body.get('model_reply') or '').strip()
        if not user_text or not reply:
            return self._fail('user_text and model_reply are required')
        example_id = 'train_' + secrets.token_hex(6)
        doc = {
            '_id': example_id, 'id': example_id, 'user_id': 0,
            'first_name': str(body.get('first_name') or 'Training')[:100],
            'user_text': user_text[:1000], 'model_reply': reply[:1000],
            'source': 'manual', 'status': 'approved',
            'created_at': datetime.now(timezone.utc),
        }
        await col.insert_one(doc)
        return self._ok(example=self._training_view(doc))

    async def training_example_status(self, request):
        example_id = request.match_info['id']
        body = await self._json(request)
        status = str(body.get('status') or '')
        if status not in ('approved', 'rejected', 'pending'):
            return self._fail('status must be approved, rejected or pending')
        result = await self.db.collection('training_examples').update_one(
            {'id': example_id}, {'$set': {'status': status}})
        if not getattr(result, 'matched_count', 0):
            return self._fail('Training example not found', 404)
        return self._ok(id=example_id, status=status)

    async def training_example_delete(self, request):
        result = await self.db.collection('training_examples').delete_one(
            {'id': request.match_info['id']})
        return self._ok(deleted=getattr(result, 'deleted_count', 0) > 0)

    async def training_settings(self, request):
        if request.method == 'GET':
            return self._ok(auto_capture=(await self.db.get_meta(
                'training_auto_capture')) != '0')
        body = await self._json(request)
        if 'auto_capture' in body:
            enabled = bool(body.get('auto_capture'))
        else:
            enabled = (await self.db.get_meta('training_auto_capture')) == '0'
        await self.db.set_meta('training_auto_capture', '1' if enabled else '0')
        return self._ok(auto_capture=enabled)

    async def training_export(self, request):
        wanted = str(request.query.get('status') or 'approved')
        docs = [doc async for doc in self.db.collection('training_examples')
                .find({'status': wanted}).sort('created_at', 1).limit(5000)]
        lines = [json.dumps({'user_text': doc.get('user_text') or '',
                             'model_reply': doc.get('model_reply') or ''},
                            ensure_ascii=False) for doc in docs]
        return self._ok(content=''.join(line + chr(10) for line in lines),
                        count=len(lines))

    # ---- AI group operator: plan (preview) then apply approved actions ----

    def _clean_ai_actions(self, raw_actions) -> tuple[list, int]:
        clean, dropped = [], 0
        for item in (raw_actions or [])[:10]:
            if not isinstance(item, dict):
                dropped += 1
                continue
            kind = str(item.get('action') or '').casefold()
            text = str(item.get('text') or '').strip()[:4000]
            media_kind = str(item.get('kind') or 'text').casefold()
            if media_kind not in MEDIA_METHODS:
                media_kind = 'text'
            media = str(item.get('media') or '')[:2000]
            if kind == 'post_message' and text:
                clean.append({'action': kind, 'text': text, 'kind': media_kind,
                              'media': media})
            elif kind == 'broadcast_groups' and text:
                clean.append({'action': kind, 'text': text, 'kind': media_kind,
                              'media': media})
            elif kind == 'schedule_post' and (text or str(item.get('ai_prompt') or '').strip()):
                try:
                    hour = int(item.get('hour'))
                    minute = int(item.get('minute', 0))
                except (TypeError, ValueError):
                    dropped += 1
                    continue
                if not (0 <= hour <= 23 and 0 <= minute <= 59):
                    dropped += 1
                    continue
                clean.append({
                    'action': kind, 'text': text, 'kind': media_kind,
                    'media': media, 'hour': hour, 'minute': minute,
                    'date': str(item.get('date') or '')[:20],
                    'timezone': str(item.get('timezone') or '')[:60],
                    'ai_prompt': str(item.get('ai_prompt') or '').strip()[:500],
                })
            elif kind == 'set_setting' and str(item.get('key') or '') in DEFAULT_GROUP_SETTINGS \
                    and 'value' in item:
                clean.append({'action': kind, 'key': str(item['key']),
                              'value': item['value']})
            else:
                dropped += 1
        return clean, dropped

    async def telegram_ai_plan(self, request):
        '''Ask the model for an action plan for one group. Executes nothing.'''
        body = await self._json(request)
        instruction = str(body.get('instruction') or '').strip()
        chat_id = str(body.get('chat_id') or '').strip()
        if not instruction or not chat_id:
            return self._fail('instruction and chat_id are required')
        actor, allowed, error = await self._group_actor_scope(body)
        if error:
            return self._fail(error)
        if chat_id not in allowed:
            return self._fail('Group outside your scope')
        services = self._services()
        if services is None or getattr(services, 'registry', None) is None:
            return self._fail('Model services are not ready', 503)
        store = self._group_store()
        record = await store.get_group(chat_id) or {}
        settings = await store.effective_settings(chat_id)
        try:
            history = await self.db.get_history(int(chat_id), f'group:{chat_id}') or []
        except (TypeError, ValueError):
            history = []
        recent = []
        for message in history[-8:]:
            if message.get('role') in ('user', 'assistant'):
                recent.append(f"{message.get('role')}: {_message_text(message)[:200]}")
        context = (
            f"Group: {record.get('title') or chat_id} ({chat_id})\n"
            f"Owners: {record.get('owner_ids') or []}\n"
            f"Effective settings: {json.dumps(settings, ensure_ascii=False)[:1500]}\n"
            f"Recent messages:\n" + '\n'.join(recent))
        system = (
            'You plan Telegram group-management actions for the operator. Return '
            'only a JSON object {"summary": str, "actions": [...]} and nothing '
            'else. Allowed actions only: '
            '{"action":"post_message","text":str,"kind":"text|photo|video|document","media":file_id_or_url}, '
            '{"action":"broadcast_groups","text":str,"kind":...,"media":...}, '
            '{"action":"schedule_post","text":str,"ai_prompt":str,"hour":int,"minute":int,"date":"YYYY-MM-DD or empty","timezone":str,"kind":...,"media":...}, '
            '{"action":"set_setting","key":one of ' + json.dumps(list(DEFAULT_GROUP_SETTINGS)) + ',"value":...}. '
            'Do not invent bans/kicks/deletes. Keep at most 5 actions. '
            'Write user-facing text in the language the instruction uses.')
        try:
            result, _ = await services.registry.complete(
                ADMIN_CHAT_USER_ID,
                [{'role': 'system', 'content': system},
                 {'role': 'user',
                  'content': f'Instruction: {instruction}\n\nGroup context:\n{context}'}],
                primary=await services.registry.engine_for_user(ADMIN_CHAT_USER_ID),
                max_tokens=1200)
        except Exception as exc:
            return self._fail(f'Model planning failed: {type(exc).__name__}', 502)
        raw = result.message.get('content') or ''
        if isinstance(raw, list):
            raw = ''.join(str(part.get('text') or '') if isinstance(part, dict)
                          else str(part) for part in raw)
        raw = str(raw).strip()
        if raw.startswith('```'):
            raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.IGNORECASE).strip()
        try:
            plan = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            start = raw.find('{')
            if start < 0:
                return self._fail('Could not generate a valid plan', 502)
            try:
                plan, _ = json.JSONDecoder().raw_decode(raw[start:])
            except (json.JSONDecodeError, ValueError):
                return self._fail('Could not generate a valid plan', 502)
        if not isinstance(plan, dict):
            return self._fail('Could not generate a valid plan', 502)
        actions, dropped = self._clean_ai_actions(plan.get('actions'))
        return self._ok(summary=str(plan.get('summary') or '')[:500],
                        actions=actions, dropped=dropped, chat_id=chat_id)

    async def telegram_ai_apply(self, request):
        '''Execute operator-approved actions through the existing services.'''
        body = await self._json(request)
        chat_id = str(body.get('chat_id') or '').strip()
        actions = body.get('actions')
        if not chat_id or not isinstance(actions, list) or not actions:
            return self._fail('chat_id and non-empty actions are required')
        actor, allowed, error = await self._group_actor_scope(body)
        if error:
            return self._fail(error)
        if chat_id not in allowed:
            return self._fail('Group outside your scope')
        actions, _ = self._clean_ai_actions(actions)
        bot = getattr(self.application, 'bot', None)
        store = self._group_store()
        results = []
        for action in actions:
            kind = action['action']
            item = {'action': kind, 'ok': False}
            try:
                if kind == 'post_message':
                    if bot is None:
                        raise RuntimeError('Telegram bot is not available')
                    method = getattr(bot, MEDIA_METHODS[action['kind']])
                    kwargs = {'chat_id': int(chat_id)}
                    if action['kind'] == 'text':
                        kwargs['text'] = action['text']
                    else:
                        kwargs[action['kind']] = action['media'] or None
                        if action['text']:
                            kwargs['caption'] = action['text'][:1024]
                    message = await method(**kwargs)
                    item['message_id'] = getattr(message, 'message_id', None)
                elif kind == 'broadcast_groups':
                    sent = await self._broadcast_service().send(
                        actor_id=actor, kind=action['kind'], text=action['text'],
                        group_ids=[chat_id], audience='groups',
                        media=action['media'] or None)
                    item.update(sent=sent.get('sent', 0),
                                failed=sent.get('failed', 0))
                    if not sent.get('sent'):
                        raise RuntimeError(sent.get('error') or 'Broadcast not delivered')
                elif kind == 'schedule_post':
                    await self.db.save_scheduled({
                        'id': new_schedule_id(), 'hour': action['hour'],
                        'minute': action['minute'], 'date': action['date'],
                        'kind': action['kind'], 'media': action['media'],
                        'timezone': action['timezone'],
                        'ai_prompt': action['ai_prompt'],
                        'text': action['text'], 'group_ids': [chat_id],
                        'verified_only': False, 'enabled': True,
                        'delete_after_seconds': 0, 'notify_admin': False,
                    })
                elif kind == 'set_setting':
                    await store.update_settings(chat_id, {action['key']: action['value']})
                item['ok'] = True
            except Exception as exc:
                item['error'] = f'{type(exc).__name__}: {exc}'[:300]
            results.append(item)
        return self._ok(results=results,
                        applied=sum(1 for r in results if r['ok']),
                        failed=sum(1 for r in results if not r['ok']),
                        chat_id=chat_id)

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
                raw_minutes = body.get('minutes')
                try:
                    # Missing/blank means the default 10 minutes; an explicit
                    # 0 means indefinite (no until_date) and must stay 0.
                    minutes = 10 if raw_minutes in (None, '') else int(raw_minutes)
                except (TypeError, ValueError):
                    return self._fail('minutes must be a number')
                if minutes < 0:
                    return self._fail('minutes must not be negative')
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
        scope = self._cache_bot_key()
        cached = self._stats_cache.get(scope)
        if cached is not None and time.monotonic() - cached[0] < 30:
            return self._ok(**cached[1])
        totals = {k: 0 for k in ('messages_sent', 'voice_messages_sent',
                                 'speech2text_seconds', 'prompt_tokens',
                                 'completion_tokens', 'images_generated',
                                 'cost_usd')}
        # Totals cover the audience only: the same _user_ids() set every
        # other dashboard number uses. Reserved dashboard actors (0/-999)
        # and stats-only phantom ids therefore never inflate the totals.
        audience = {str(x) for x in await self._user_ids()}
        users = []
        async for doc in self.db.collection('stats').find({}):
            uid = str(doc.get('_id'))
            if uid not in audience:
                continue
            for key in totals:
                totals[key] += float(doc.get(key, 0) or 0)
            users.append({'id': uid, 'messages': doc.get('messages_sent', 0),
                          'cost': doc.get('cost_usd', 0)})
        users.sort(key=lambda u: u['messages'], reverse=True)
        payload = {
            'totals': totals,
            'users': len(audience),
            'documents': await self.db.collection('files').count_documents({}),
            'chunks': await self.db.count_chunks(),
            'memories': await self.db.collection('memories').count_documents({}),
            'conversations': await self.db.collection('chat_history').count_documents({}),
            'rate_events': await self.db.collection('rate_events').count_documents({}),
            'top_users': users[:10],
        }
        self._stats_cache[scope] = (time.monotonic(), payload)
        return self._ok(**payload)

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
            return await self._telegram_ok()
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
            self._bot_username_cache.pop(self._cache_bot_key(), None)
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
        return await self._telegram_ok(token_saved=token_saved,
                                 restart_scheduled=restart_scheduled)

    async def _restart_after_token_update(self) -> None:
        '''Restart polling after the save response can reach the dashboard.'''
        await asyncio.sleep(0.5)
        try:
            self.application.stop_running()
        except RuntimeError:
            logger.warning('Telegram token saved; restart the process to apply it')

    async def _telegram_ok(self, **extra):
        token = self.cfg.telegram.token or ''
        bot_username = self._bot_username_cache.get(self._cache_bot_key(), '')
        bot = getattr(self.application, 'bot', None)
        if token and not bot_username and bot is not None and hasattr(bot, 'get_me'):
            try:
                me = await asyncio.wait_for(bot.get_me(), timeout=3)
                bot_username = getattr(me, 'username', '') or ''
                if bot_username:
                    self._bot_username_cache[self._cache_bot_key()] = bot_username
            except Exception:
                bot_username = ''
        payload = dict(
            token_configured=bool(token),
            token_masked=('••••' + token[-4:]) if token else '',
            bot_username=bot_username,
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
            dashboard_auth=False,   # open dashboard, no login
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

    # Dashboard HTML is ~370KB and was re-read from disk on every
    # request; cache the bytes in memory (refreshed when the file's
    # mtime changes, so deploys still pick up new pages immediately).
    _page_cache: dict = {}

    def _read_page(self, path: Path) -> str | None:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        key = str(path)
        cached = self._page_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        try:
            text = path.read_text(encoding='utf-8')
        except OSError:
            return None
        self._page_cache[key] = (mtime, text)
        return text

    def _page_response(self, request, text: str):
        # ETag revalidation: the page is ~380KB (~95KB gzipped on the wire)
        # and was re-downloaded in full on every load (no-store). Browsers
        # now keep it for 60s and then revalidate cheaply (304).
        etag = '"' + hashlib.sha256(text.encode('utf-8')).hexdigest()[:16] + '"'
        headers = {'Cache-Control': 'private, max-age=60', 'ETag': etag}
        # aiohttp/edges may serve it back as a weak validator (W/"..."), so
        # compare the token itself rather than the exact header form.
        if etag in (request.headers.get('If-None-Match') or ''):
            return web.Response(status=304, headers=headers)
        return web.Response(text=text, content_type='text/html', headers=headers)

    async def index(self, request):
        text = self._read_page(Path(self.path))
        if text is None:
            return web.Response(text='dashboard.html not found', status=404)
        return self._page_response(request, text)

    async def telegram_page(self, request):
        return await self._serve_page('telegram.html', request)

    async def behaviour_page(self, request):
        return await self._serve_page('behaviour.html', request)

    async def _serve_page(self, name: str, request=None):
        text = self._read_page(Path(self.path).parent / name)
        if text is None:
            return web.Response(text=f'{name} not found', status=404)
        if request is None:
            etag = '"' + hashlib.sha256(
                text.encode('utf-8')).hexdigest()[:16] + '"'
            return web.Response(
                text=text, content_type='text/html',
                headers={'Cache-Control': 'private, max-age=60',
                         'ETag': etag})
        return self._page_response(request, text)

    # ---- lifecycle / routing ----

    def _app(self) -> web.Application:
        # Uploads (chat images, RAG documents) arrive as base64 JSON, ~4/3 the
        # raw file size; aiohttp's 1 MB default would reject real photos.
        max_file_mb = self.cfg.files.max_file_size_mb if self.cfg.files else 20
        client_max_size = max(32, int(max_file_mb * 4 / 3) + 8) * 1024 * 1024
        app = web.Application(client_max_size=client_max_size,
                              middlewares=[_gzip_middleware])
        app.router.add_get('/', self.index)
        app.router.add_get('/dashboard.html', self.index)
        app.router.add_get('/telegram.html', self.telegram_page)
        app.router.add_get('/behaviour.html', self.behaviour_page)
        app.router.add_get('/health', self.health)

        def route(method, path, handler):
            async def wrapped(request):
                ctx_token = None
                try:
                    ctx_token, bot_err = await self._resolve_bot_context(request)
                    if bot_err is not None:
                        return bot_err
                    return await handler(request)
                except Exception as exc:
                    logger.error('Dashboard %s %s failed (%s)', method, path,
                                 type(exc).__name__)
                    return self._fail('Request failed', 500)
                finally:
                    if ctx_token is not None:
                        _current_bot_id.reset(ctx_token)
            app.router.add_route(method, path, wrapped)

        for method, path, handler in [
            ('GET', '/api/bots', self.bots_list),
            ('POST', '/api/bots', self.bots_create),
            ('POST', '/api/bots/switch', self.bots_switch),
            ('GET', '/api/bots/current', self.bots_current),
            ('POST', '/api/bots/{bid}/start', self.bots_start),
            ('POST', '/api/bots/{bid}/stop', self.bots_stop),
            ('DELETE', '/api/bots/{bid}', self.bots_delete),
            ('GET', '/api/status', self.status),
            ('GET', '/api/config', self.config),
            ('GET', '/api/users', self.users),
            ('GET', '/api/audience/attention', self.audience_attention),
            ('POST', '/api/users/{uid}/seen', self.user_seen),
            ('GET', '/api/users/{uid}', self.user_detail),
            ('GET', '/api/users/{uid}/tool-toggles', self.user_tool_toggles),
            ('POST', '/api/users/{uid}/tool-toggles', self.user_tool_toggles),
            ('GET', '/api/users/{uid}/files/{filename}', self.user_file),
            ('POST', '/api/users/{uid}/message', self.user_message),
            ('DELETE', '/api/users/{uid}', self.user_delete),
            ('DELETE', '/api/users/{uid}/history', self.user_delete_history),
            ('GET', '/api/users/{uid}/memories', self.user_memories),
            ('POST', '/api/users/{uid}/memories', self.user_memories),
            ('DELETE', '/api/users/{uid}/memories', self.user_memories),
            ('POST', '/api/users/{uid}/memories/{mid}', self.user_memories),
            ('DELETE', '/api/users/{uid}/memories/{mid}', self.user_memories),
            ('GET', '/api/chat', self.chat),
            ('POST', '/api/chat', self.chat),
            ('GET', '/api/chat/sessions', self.chat_sessions),
            ('POST', '/api/chat/sessions', self.chat_sessions),
            ('POST', '/api/chat/sessions/{sid}/rename', self.chat_session_rename),
            ('DELETE', '/api/chat/sessions/{sid}', self.chat_session_delete),
            ('GET', '/api/chat/tool-toggles', self.chat_tool_toggles),
            ('POST', '/api/chat/tool-toggles', self.chat_tool_toggles),
            ('GET', '/api/images/status', self.images_status),
            ('GET', '/api/images/models', self.images_models),
            ('POST', '/api/images/settings', self.images_settings),
            ('POST', '/api/images/generate', self.images_generate),
            ('GET', '/api/images/jobs/{job_id}', self.images_job),
            ('GET', '/api/images/gallery', self.images_gallery),
            ('GET', '/api/images/file/{rid}', self.images_file),
            ('POST', '/api/images/{rid}/stage', self.images_stage),
            ('DELETE', '/api/images/{rid}', self.images_delete),
            ('GET', '/api/company-logo', self.company_logo_info),
            ('POST', '/api/company-logo', self.company_logo_save),
            ('GET', '/api/company-logo/bytes', self.company_logo_bytes),
            ('POST', '/api/campaigns', self.campaigns_create),
            ('GET', '/api/campaigns', self.campaigns_list),
            ('GET', '/api/campaigns/{cid}', self.campaigns_get),
            ('POST', '/api/campaigns/{cid}', self.campaigns_update),
            ('POST', '/api/campaigns/{cid}/approve', self.campaigns_approve),
            ('POST', '/api/campaigns/{cid}/duplicate', self.campaigns_duplicate),
            ('DELETE', '/api/campaigns/{cid}', self.campaigns_delete),
            ('POST', '/api/campaigns/{cid}/retry', self.campaigns_retry),
            ('POST', '/api/campaigns/{cid}/regenerate', self.campaigns_regenerate),
            ('POST', '/api/campaigns/{cid}/image/regenerate', self.campaigns_image_regenerate),
            ('POST', '/api/campaigns/{cid}/image/upload', self.campaigns_image_upload),
            ('POST', '/api/campaigns/{cid}/image/stage', self.campaigns_image_stage),
            ('GET', '/api/campaigns/{cid}/reference', self.campaigns_reference),
            ('GET', '/api/campaigns/{cid}/logo', self.campaigns_logo),
            ('GET', '/api/campaigns/{cid}/image-bytes', self.campaigns_image_bytes),
            ('GET', '/api/welcome/private', self.welcome_private),
            ('POST', '/api/welcome/private', self.welcome_private),
            ('GET', '/api/welcome/private/media', self.welcome_private_media),
            ('GET', '/api/welcome/group', self.welcome_group),
            ('POST', '/api/welcome/group', self.welcome_group),
            ('GET', '/api/welcome/group/media', self.welcome_group_media),
            ('GET', '/api/quick-replies', self.quick_replies_list),
            ('POST', '/api/quick-replies', self.quick_replies_create),
            ('POST', '/api/quick-replies/suggest-from-chats', self.quick_replies_suggest),
            ('POST', '/api/quick-replies/{rid}', self.quick_replies_update),
            ('POST', '/api/quick-replies/{rid}/approve', self.quick_replies_approve),
            ('POST', '/api/quick-replies/{rid}/toggle', self.quick_replies_toggle),
            ('DELETE', '/api/quick-replies/{rid}', self.quick_replies_delete),
            ('POST', '/api/chat/upload', self.chat_upload),
            ('POST', '/api/chat/{action}', self.chat_action),
            ('DELETE', '/api/chat', self.chat_clear),
            ('GET', '/api/models', self.models),
            ('POST', '/api/models/select', self.model_select),
            ('POST', '/api/models/credentials', self.model_credentials),
            ('POST', '/api/models/connect', self.model_connect),
            ('POST', '/api/models/test', self.model_test),
            ('GET', '/api/storage', self.media_storage),
            ('POST', '/api/storage', self.media_storage),
            ('POST', '/api/storage/test', self.media_storage_test),
            ('GET', '/api/storage/media', self.storage_media),
            ('GET', '/api/storage/object', self.storage_object),
            ('GET', '/api/behaviour', self.behaviour),
            ('POST', '/api/behaviour', self.behaviour_save),
            ('GET', '/api/features', self.features),
            ('POST', '/api/features', self.features_save),
            ('GET', '/api/payment-screenshot', self.payment_state),
            ('POST', '/api/payment-screenshot/config', self.payment_config_save),
            ('GET', '/api/payment-screenshot/overlay', self.payment_overlay_image),
            ('POST', '/api/payment-screenshot/overlay', self.payment_overlay_upload),
            ('POST', '/api/payment-screenshot/overlay/remove', self.payment_overlay_remove),
            ('POST', '/api/payment-screenshot/overlay/reset', self.payment_overlay_reset),
            ('POST', '/api/payment-screenshot/generate', self.payment_generate),
            ('POST', '/api/payment-screenshot/send', self.payment_send),
            ('POST', '/api/payment-screenshot/start', self.payment_start),
            ('POST', '/api/payment-screenshot/stop', self.payment_stop),
            ('GET', '/api/automation', self.automation_config),
            ('POST', '/api/automation', self.automation_config),
            ('GET', '/api/leads/config', self.lead_config),
            ('POST', '/api/leads/config', self.lead_config),
            ('POST', '/api/chat/approve', self.chat_approve),
            ('GET', '/api/tools', self.tools),
            ('POST', '/api/tools', self.tools_save),
            ('GET', '/api/rag', self.rag),
            ('POST', '/api/rag/upload', self.rag_upload),
            ('GET', '/api/rag/text', self.rag_text),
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
            ('POST', '/api/persona/profile-decode', self.persona_profile_decode),
            ('GET', '/api/groups', self.groups),
            ('POST', '/api/groups', self.groups),
            ('POST', '/api/groups-refresh', self.groups_refresh),
            ('GET', '/api/groups/{chat_id}', self.group_detail),
            ('POST', '/api/groups/{chat_id}', self.group_detail),
            ('POST', '/api/groups/{chat_id}/tag-user', self.group_tag_user),
            ('POST', '/api/groups/{chat_id}/tag-all', self.group_tag_all),
            ('POST', '/api/groups/{chat_id}/sync-members', self.group_sync_members),
            ('GET', '/api/settings/mtproto', self.mtproto_settings),
            ('POST', '/api/settings/mtproto', self.mtproto_settings),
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
            ('POST', '/api/broadcasts/stream', self.broadcasts_stream),
            ('POST', '/api/broadcasts/generate', self.broadcast_generate),
            ('POST', '/api/broadcasts/upload', self.broadcast_upload),
            ('GET', '/api/broadcast-templates', self.broadcast_templates),
            ('POST', '/api/broadcast-templates', self.broadcast_templates),
            ('DELETE', '/api/broadcast-templates/{tid}',
             self.broadcast_template_delete),
            ('GET', '/api/broadcast-templates/{tid}/media',
             self.broadcast_template_media),
            ('GET', '/api/schedule', self.schedule),
            ('POST', '/api/schedule', self.schedule),
            ('DELETE', '/api/schedule/{id}', self.schedule_delete),
            ('POST', '/api/learning/run', self.learning_run),
            ('GET', '/api/learning/history', self.learning_history),
            ('GET', '/api/learning/assets', self.learning_assets),
            ('POST', '/api/learning/assets', self.learning_assets),
            ('DELETE', '/api/learning/assets/{id}', self.learning_asset_delete),
            ('POST', '/api/learning/assets/{id}/caption', self.learning_asset_caption),
            ('GET', '/api/training/examples', self.training_examples),
            ('POST', '/api/training/examples', self.training_examples),
            ('POST', '/api/training/examples/{id}/status', self.training_example_status),
            ('DELETE', '/api/training/examples/{id}', self.training_example_delete),
            ('GET', '/api/training/settings', self.training_settings),
            ('POST', '/api/training/settings', self.training_settings),
            ('GET', '/api/training/export', self.training_export),
            ('POST', '/api/telegram/ai-plan', self.telegram_ai_plan),
            ('POST', '/api/telegram/ai-apply', self.telegram_ai_apply),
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
        if self._runner is not None:
            # Already listening (started early before the bot booted).
            return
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
        self._payment_running = False
        task = self._payment_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        self._payment_task = None
        for service in list(self.__dict__.get('_pay_services', {}).values()):
            try:
                await service.close()
            except Exception:
                logger.debug('Could not close payment screenshot engine',
                             exc_info=True)
        self.__dict__.get('_pay_services', {}).clear()
        self._pay_service = None
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
