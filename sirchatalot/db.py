'''
MongoDB persistence for SirChatalot (official PyMongo Async API).

Drop-in replacement for the old SQLite storage layer: the public async methods
of ``Database`` are unchanged, so chat/RAG/Telegram code keeps working. All
permanent state (profiles, history, memories, statistics, rate limits, file
registry, RAG chunks and the original documents in GridFS) lives in MongoDB,
which makes the bot safe to run on an ephemeral filesystem such as Render Free.

Connection settings are read from the environment only:
  MONGODB_URI                mongodb+srv://... (required)
  MONGODB_DATABASE           database name (default: sirchatalot)
  MONGODB_COLLECTION_PREFIX  prefix for every collection/bucket (default: sirchatalot_)
                             so an existing database's collections are never touched
'''

import inspect
import json
import os
import time
from copy import deepcopy
from datetime import datetime, timezone
from functools import wraps

from gridfs import AsyncGridFSBucket
from pymongo import ASCENDING, AsyncMongoClient, DESCENDING, ReturnDocument
from pymongo.errors import OperationFailure, PyMongoError

from sirchatalot.logging_setup import get_logger

logger = get_logger('db')

DEFAULT_DATABASE = 'sirchatalot'
DEFAULT_COLLECTION_PREFIX = 'sirchatalot_'
COMMON_USER = 'common'

# Encryption for sensitive MCP server fields (headers, env vars with tokens)
_ENCRYPTION_KEY: bytes | None = None
# Stable per-database key generated once and stored in Mongo meta. The
# env/URI-derived key above changes whenever MONGODB_URI is rotated, which
# silently bricked every previously encrypted secret (live: the Filebase
# secret became undecryptable ciphertext and every S3 call returned 403).
# New encryptions use this persistent key; decryption still tries the
# legacy derived key so older values stay readable.
_PERSISTENT_KEY: bytes | None = None
PERSISTENT_KEY_META = 'sirchatalot_encryption_key'
_UNREADABLE_WARN_AT = 0.0
_ENCRYPTION_SALT = b'sirchatalot-mcp-salt-v1'


def _get_encryption_key() -> bytes:
    '''Derive encryption key from environment variable or generate a persistent one.'''
    global _ENCRYPTION_KEY
    if _ENCRYPTION_KEY is not None:
        return _ENCRYPTION_KEY
    import hashlib
    import base64
    # Use a key from environment or derive from MongoDB URI for consistency
    secret = os.environ.get('MCP_ENCRYPTION_KEY', '')
    if secret:
        _ENCRYPTION_KEY = hashlib.sha256(secret.encode()).digest()
    else:
        # Fallback: derive from MongoDB URI (which is already secret)
        uri = os.environ.get('MONGODB_URI', '')
        _ENCRYPTION_KEY = hashlib.sha256((uri + 'mcp-encryption').encode()).digest()
    return _ENCRYPTION_KEY


def _fernet(raw_key: bytes):
    import base64

    from cryptography.fernet import Fernet

    return Fernet(base64.urlsafe_b64encode(raw_key))


def _encrypt_value(value: str) -> str:
    '''Encrypt a sensitive string value. Returns base64 encoded ciphertext.'''
    if not value:
        return value
    try:
        return _fernet(_PERSISTENT_KEY or _get_encryption_key()).encrypt(
            value.encode()).decode()
    except Exception:
        logger.warning('Encryption failed, storing value unencrypted')
        return value


def _decrypt_value(value: str) -> str:
    '''Decrypt a sensitive string value. Returns plaintext or original if decryption fails.'''
    if not value:
        return value
    try:
        from cryptography.fernet import InvalidToken
    except Exception:
        return value
    candidates = []
    if _PERSISTENT_KEY is not None:
        candidates.append(_PERSISTENT_KEY)
    try:
        legacy = _get_encryption_key()
    except Exception:
        legacy = None
    if legacy is not None and legacy not in candidates:
        candidates.append(legacy)
    for raw_key in candidates:
        try:
            return _fernet(raw_key).decrypt(value.encode()).decode()
        except InvalidToken:
            continue
        except Exception:
            break
    if value.startswith('gAAAAA'):
        # Looks like a Fernet token but no candidate key opens it: the
        # stored secret is unreadable (e.g. encrypted under a rotated
        # Mongo URI) and must be re-entered. Warn throttled: this runs on
        # every media-storage operation, and a broken secret would
        # otherwise spam the log continuously.
        global _UNREADABLE_WARN_AT
        now = time.monotonic()
        if now - _UNREADABLE_WARN_AT > 300:
            _UNREADABLE_WARN_AT = now
            logger.warning('Stored encrypted value is unreadable '
                           '(encryption key changed); it must be re-entered')
    return value


def secret_unreadable(stored: str) -> bool:
    '''True when a stored secret looks encrypted but cannot be decrypted.'''
    return bool(stored) and stored.startswith('gAAAAA') and _decrypt_value(stored) == stored


def _redact_secrets(obj: dict, secret_keys: set[str] | None = None) -> dict:
    '''Recursively redact sensitive fields from a dictionary for logging/API responses.'''
    if secret_keys is None:
        secret_keys = {'headers', 'env', 'api_key', 'token', 'password', 'secret', 'authorization', 'bearer'}
    result = {}
    for k, v in obj.items():
        kl = k.lower()
        if any(sk in kl for sk in secret_keys):
            result[k] = '***REDACTED***'
        elif isinstance(v, dict):
            result[k] = _redact_secrets(v, secret_keys)
        elif isinstance(v, list):
            result[k] = [_redact_secrets(i, secret_keys) if isinstance(i, dict) else i for i in v]
        else:
            result[k] = v
    return result

# Logical names -> collection names inside MONGODB_DATABASE. Every physical name
# is prefixed, so the bot never writes to a collection that already existed.
COLLECTIONS = {
    'users': 'users',
    'chat_history': 'chat_history',
    'stats': 'stats',
    'rate_events': 'rate_events',
    'files': 'files',
    'memories': 'memories',
    'meta': 'meta',
    'settings': 'settings',
    'rag_documents': 'rag_documents',
    'rag_chunks': 'rag_chunks',
    'moderation_log': 'moderation_log',
    'groups': 'groups',
    'command_audit': 'command_audit',
    'invitations': 'invitations',
    'web_tokens': 'web_tokens',
    'broadcasts': 'broadcasts',
    'scheduled_messages': 'scheduled_messages',
    'learning_history': 'learning_history',
    'training_examples': 'training_examples',
    'web_search_history': 'web_search_history',
    'mcp_servers': 'mcp_servers',
    'media_index': 'media_index',
    'chat_history_archive': 'chat_history_archive',
    'chat_sessions': 'chat_sessions',
}

# Namespaced ids inside the shared ``settings`` collection. Prefixing keeps the
# whitelist/banlist documents (``_id`` = "whitelist"/"banlist") untouched.
SETTING_PREFIX = 'cfg:'

# Bot isolation: secondary bots share ONLY AI-model connections with the
# primary bot. Everything else (settings cfg:*, prompt/behaviour documents,
# dashboard overrides besides models, RAG/files, meta flags) is strictly
# per-bot — reads and writes stay in the bot's own database. The single
# exception is the model-connection meta below: the InvokeAI image-model
# endpoint/token/model and the dashboard_overrides models/default_model
# keys, which are merged from the primary on read (see _inherited_meta).
INHERITED_META_KEYS = frozenset({
    'invokeai_server_url', 'invokeai_auth_token', 'invokeai_image_model',
})
# Kept for backwards-compatible imports; inheritance is now allowlist-based.
NON_INHERITED_META = frozenset({
    'bot_paused', 'groups_last_sync', 'embeddings_fingerprint',
    'sirchatalot_encryption_key', 'rag_inherited_hidden',
})
OVERRIDES_META_KEY = 'dashboard_overrides'
RAG_HIDDEN_META_KEY = 'rag_inherited_hidden'


def _parse_json_dict(raw) -> dict:
    if isinstance(raw, dict):
        return deepcopy(raw)
    if not raw or not isinstance(raw, str):
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _deep_merge(base: dict, overlay: dict) -> dict:
    '''Recursively merge ``overlay`` onto ``base`` (dicts merge, everything
    else in the overlay replaces the base value).'''
    out = {key: deepcopy(value) for key, value in (base or {}).items()}
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _sanitize_inherited_overrides(data: dict) -> dict:
    '''The ONLY dashboard-override keys a secondary bot inherits from the
    primary: AI model connections (``models`` + ``default_model``). Every
    other override (chat, features, telegram, media_storage, ...) is
    per-bot and must never propagate between bots.'''
    data = data or {}
    return {key: deepcopy(data[key])
            for key in ('models', 'default_model') if key in data}

# Tool-group names controlled by the RAG / Web dashboard toggles. These are
# registry group keys (see tools/__init__.py: group defaults to tool name).
RAG_TOOL_GROUPS = frozenset({'semantic_search', 'read_file'})
WEB_TOOL_GROUPS = frozenset({'web_search'})


class MongoConfigurationError(RuntimeError):
    '''Raised when MongoDB environment variables are missing or invalid.'''


class VectorSearchUnavailable(RuntimeError):
    '''Raised when Atlas Vector Search cannot be used (fallback to cosine).'''


def registry_key(owner: str, filename: str) -> str:
    '''Stable document key that cannot be forged by combining separators.'''
    return f'{owner}\x1f{filename}'


def guard(default, *, write: bool = False):
    '''Swallow driver errors (never exposing connection details) and return a
    safe default for reads, so a MongoDB hiccup cannot break a Telegram command.

    Failed writes must propagate: returning a success-shaped default can make a
    caller tell the user that state was saved when MongoDB rejected the write.
    '''
    value = default

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except PyMongoError as exc:
                logger.error('%s failed (%s)', func.__name__, type(exc).__name__)
                if write:
                    raise
                return value() if callable(value) else value
        return wrapper
    return decorator


def _env_float(name: str, default: float) -> float:
    '''Float env override with a safe fallback (bandwidth/TTL knobs).'''
    try:
        return float(os.environ.get(name, '') or default)
    except (TypeError, ValueError):
        return default


class Database:
    '''
    One reusable async MongoDB client per application instance.

    ``client`` and ``bucket_factory`` exist for unit tests; production code
    simply calls ``Database()`` and lets connect() read the environment.
    '''

    def __init__(self, uri: str | None = None, db_name: str | None = None,
                 collection_prefix: str | None = None, *,
                 client=None, bucket_factory=None,
                 server_selection_timeout_ms: int | None = None,
                 inherit_db: 'Database | None' = None,
                 seed_collections: tuple[str, ...] = ()):
        self.uri = uri if uri is not None else os.environ.get('MONGODB_URI', '')
        self.db_name = db_name or os.environ.get('MONGODB_DATABASE', DEFAULT_DATABASE)
        # Secondary bots inherit ONLY AI model connections (dashboard
        # override models/default_model + InvokeAI meta keys) from this
        # primary/control database on read. Settings, prompt/behaviour,
        # RAG/files and all other meta are strictly per-bot (own database
        # only); every write always stays in the bot's own database.
        self.inherit_db = inherit_db
        self.seed_collections = tuple(seed_collections or ())
        self.prefix = (collection_prefix if collection_prefix is not None
                       else os.environ.get('MONGODB_COLLECTION_PREFIX',
                                           DEFAULT_COLLECTION_PREFIX))
        self.server_selection_timeout_ms = server_selection_timeout_ms or int(
            os.environ.get('MONGODB_SERVER_SELECTION_TIMEOUT_MS', '10000'))
        self._client = client
        self._mongo_db = None
        self._bucket = None
        self._bucket_factory = bucket_factory or AsyncGridFSBucket
        # In-memory caches for hot, rarely-changing reads (meta flags,
        # operator settings, the schedule list, group defaults feed off
        # settings). Every uncached call is a Mongo round-trip; the
        # scheduler ticks every 20s and message handlers read settings
        # per message, so without this the Atlas request rate is
        # dominated by metadata reads. Writes invalidate immediately;
        # TTL backstops any writer outside this process.
        self._meta_cache: dict = {}
        self._setting_cache: dict = {}
        self._setting_light_cache: dict = {}
        # Settings are operator-managed through this same process, and
        # set_setting() refreshes the cache immediately, so a long TTL
        # only bounds cross-process staleness (single-instance deploys
        # update instantly either way). The old 15s TTL re-fetched
        # multi-MB settings documents (welcome/payment media) from Atlas
        # constantly — that was a top bandwidth sink. Env-configurable.
        self._setting_ttl = _env_float(
            'SIRCHATALOT_SETTING_CACHE_SECONDS', 120.0)
        self._meta_ttl = _env_float('SIRCHATALOT_META_CACHE_SECONDS', 30.0)
        # Last identity write per user: (full_name, username, private,
        # monotonic_ts). set_user_identity is called on EVERY Telegram
        # message; skipping unchanged writes removes a Mongo write (and
        # a fresh private_seen_at stamp) from nearly every message.
        self._identity_writes: dict = {}
        self._identity_ttl = _env_float(
            'SIRCHATALOT_IDENTITY_WRITE_TTL_SECONDS', 43200.0)
        self._scheduled_cache: list[dict] | None = None
        self._scheduled_cached_at = 0.0

    # ---- lifecycle ----

    async def connect(self) -> None:
        '''Create the client if needed and verify connectivity with ping.'''
        if self._client is None:
            if not self.uri:
                raise MongoConfigurationError(
                    'MONGODB_URI is not set. Create .env from .env.example and '
                    'set a MongoDB Atlas connection string.')
            # Wire compression: JSON documents (chat history, persona,
            # settings) compress 50-80% on the wire, directly cutting
            # the service-initiated (NAT) bandwidth billed for every
            # Mongo read/write. Atlas servers support OP_MSG compression;
            # set MONGODB_COMPRESSORS='' to disable (e.g. local mongod).
            client_kwargs: dict = {
                'serverSelectionTimeoutMS': self.server_selection_timeout_ms,
                'appname': os.environ.get('MONGODB_APP_NAME', 'SirChatalot'),
            }
            compressors = [c.strip() for c in os.environ.get(
                'MONGODB_COMPRESSORS', 'zlib').split(',') if c.strip()]
            if compressors:
                client_kwargs['compressors'] = compressors
                if 'zlib' in compressors:
                    # NB: pymongo's camelCase option name — the snake_case
                    # form raises ConfigurationError at connect time.
                    # Level 1 (not 6): on Render's shared free CPU the
                    # level-6 pass over every operation cost more latency
                    # than the extra few % of ratio saved; level 1 keeps
                    # most of the wire saving at a fraction of the CPU.
                    client_kwargs['zlibCompressionLevel'] = int(
                        _env_float('MONGODB_ZLIB_LEVEL', 1))
            self._client = AsyncMongoClient(self.uri, **client_kwargs)
        await self._client.admin.command('ping')
        self._mongo_db = self._client[self.db_name]
        self._bucket = self._bucket_factory(
            self._mongo_db, f'{self.prefix}files')
        self._meta_cache.clear()
        self._setting_cache.clear()
        self._setting_light_cache.clear()
        self._identity_writes.clear()
        self._scheduled_cache = None
        await self._ensure_indexes()
        await self._load_persistent_encryption_key()
        await self._seed_inherited_collections()
        logger.info('MongoDB connected (database=%s, prefix=%s)',
                    self.db_name, self.prefix)

    async def _seed_inherited_collections(self) -> None:
        '''One-time copy of content collections from the inherited primary
        database (training examples, quick replies, MCP servers) into a new
        secondary bot database when it has none of its own yet.'''
        if self.inherit_db is None or not self.seed_collections:
            return
        for logical in self.seed_collections:
            try:
                if await self.collection(logical).count_documents({}) > 0:
                    continue
                parent = self.inherit_db.collection(logical)
                docs = [deepcopy(doc) async for doc in parent.find({})]
                if not docs:
                    continue
                await self.collection(logical).insert_many(docs)
                logger.info('Seeded %s document(s) into %s from %s',
                            len(docs), logical, self.db_name)
            except Exception:
                logger.warning('Could not seed inherited collection %s',
                               logical, exc_info=True)

    async def _load_persistent_encryption_key(self) -> None:
        '''Load (or generate once) the stable encryption key from meta.

        Stored values encrypted before this existed stay readable via the
        legacy URI/env-derived key fallback in _decrypt_value.'''
        global _PERSISTENT_KEY
        if _PERSISTENT_KEY is not None:
            return
        try:
            import base64
            import secrets as _secrets

            raw = await self.get_meta(PERSISTENT_KEY_META)
            if raw:
                try:
                    _PERSISTENT_KEY = base64.urlsafe_b64decode(raw.encode())
                    return
                except Exception:
                    logger.warning('Stored persistent encryption key is invalid; regenerating')
            _PERSISTENT_KEY = _secrets.token_bytes(32)
            await self.set_meta(
                PERSISTENT_KEY_META,
                base64.urlsafe_b64encode(_PERSISTENT_KEY).decode())
        except Exception:
            logger.warning('Could not load persistent encryption key', exc_info=True)

    async def close(self) -> None:
        if self._client is not None:
            close = getattr(self._client, 'close', None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result
        self._client = None
        self._mongo_db = None
        self._bucket = None
        self._meta_cache.clear()
        self._setting_cache.clear()
        self._setting_light_cache.clear()
        self._identity_writes.clear()
        self._scheduled_cache = None
        logger.info('MongoDB connection closed')

    @property
    def connected(self) -> bool:
        return self._client is not None and self._mongo_db is not None

    async def ping(self) -> bool:
        '''Health-check helper. Never raises and never logs connection details.'''
        try:
            if self._client is None:
                return False
            await self._client.admin.command('ping')
            return True
        except PyMongoError as exc:
            logger.warning('MongoDB ping failed (%s)', type(exc).__name__)
            return False
        except Exception:
            logger.warning('MongoDB ping failed')
            return False

    def collection(self, name: str):
        if self._mongo_db is None:
            raise RuntimeError('Database is not connected')
        return self._mongo_db[self._collection_name(name)]

    def _collection_name(self, name: str) -> str:
        return f'{self.prefix}{COLLECTIONS.get(name, name)}'

    async def _ensure_indexes(self) -> None:
        # _id is indexed automatically by MongoDB; don't try to recreate it.
        specs = (
            ('files', 'owner', False),
            ('files', [('owner', ASCENDING), ('filename', ASCENDING)], True),
            ('memories', [('user_id', ASCENDING), ('id', ASCENDING)], True),
            ('rate_events', [('user_id', ASCENDING), ('ts', ASCENDING)], False),
            ('rag_documents', 'owner', False),
            ('rag_documents', [('owner', ASCENDING), ('filename', ASCENDING)], True),
            ('rag_chunks', [('owner', ASCENDING), ('filename', ASCENDING),
                            ('chunk_number', ASCENDING)], False),
            ('rag_chunks', 'document_id', False),
            ('moderation_log', [('user_id', ASCENDING), ('ts', ASCENDING)], False),
            ('groups', 'owner_ids', False),
            ('command_audit', 'ts', False),
            ('invitations', 'token_hash', True),
            ('invitations', 'expires_at', False),
            ('web_tokens', 'token_hash', True),
            ('broadcasts', 'ts', False),
            ('learning_history', 'ts', False),
            ('training_examples', 'status', False),
            ('training_examples', 'created_at', False),
            ('scheduled_messages', 'enabled', False),
            ('web_search_history', [('user_id', ASCENDING), ('ts', ASCENDING)], False),
            ('mcp_servers', 'name', True),
            ('media_index', 'user_id', False),
            ('media_index', [('user_id', ASCENDING), ('file_unique_id', ASCENDING)], True),
            ('chat_history_archive', 'history_key', False),
            ('chat_sessions', [('owner_id', ASCENDING),
                               ('updated_at', DESCENDING)], False),
        )
        for logical, keys, unique in specs:
            await self.collection(logical).create_index(keys, unique=unique)

    # ---- meta (key-value) ----

    def _meta_inherits(self, key: str) -> bool:
        '''Allowlist inheritance: only AI model connections are shared
        (InvokeAI image-model keys + the models subset of dashboard
        overrides). All other meta is strictly per-bot.'''
        if self.inherit_db is None:
            return False
        return key == OVERRIDES_META_KEY or key in INHERITED_META_KEYS

    async def _read_raw_meta(self, key: str):
        '''Own meta document value, bypassing inheritance and the cache.'''
        doc = await self.collection('meta').find_one({'_id': key})
        return doc.get('value') if doc else None

    async def _inherited_meta(self, key: str):
        parent_raw = await self.inherit_db.get_meta(key)
        if key != OVERRIDES_META_KEY:
            return parent_raw
        base = _sanitize_inherited_overrides(_parse_json_dict(parent_raw))
        own = _parse_json_dict(await self._read_raw_meta(key))
        if not base and not own:
            return None
        return json.dumps(_deep_merge(base, own), default=str)

    @guard(None)
    async def get_meta(self, key: str) -> str | None:
        cached = self._meta_cache.get(key)
        if cached is not None and cached[1] > time.monotonic():
            return cached[0]
        if self._meta_inherits(key):
            value = await self._inherited_meta(key)
            self._meta_cache[key] = (value, time.monotonic() + self._meta_ttl)
            return value
        value = await self._read_raw_meta(key)
        self._meta_cache[key] = (value, time.monotonic() + self._meta_ttl)
        return value

    @guard(None, write=True)
    async def set_meta(self, key: str, value: str) -> None:
        await self.collection('meta').update_one(
            {'_id': key}, {'$set': {'value': value}}, upsert=True)
        if self._meta_inherits(key):
            # Inherited keys are merged with the primary layer on read; drop
            # the cached merged value so the next read recomputes it.
            self._meta_cache.pop(key, None)
        else:
            self._meta_cache[key] = (value, time.monotonic() + self._meta_ttl)

    # ---- JSON settings documents (persona, behaviour, groups, commands) ----

    @guard(None)
    async def get_setting(self, name: str) -> dict | None:
        '''Read a namespaced JSON document from the shared settings collection.

        Process-local cache (default 120s, SIRCHATALOT_SETTING_CACHE_SECONDS):
        settings are operator-managed (dashboard/persisted config only),
        never bot-written per message, and set_setting() refreshes the
        cache immediately, so the TTL only bounds cross-process
        staleness. The previous 15s TTL re-fetched multi-MB documents
        (welcome/payment media stored inside settings) from Atlas many
        times a minute — a major bandwidth sink. Callers get a deep copy
        so in-place mutation of the result cannot poison the cache.'''
        cached = self._setting_cache.get(name)
        if cached is not None and cached[1] > time.monotonic():
            return deepcopy(cached[0]) if cached[0] is not None else None
        doc = await self.collection('settings').find_one(
            {'_id': f'{SETTING_PREFIX}{name}'})
        value = None
        if doc:
            stored = doc.get('value')
            value = stored if isinstance(stored, dict) else None
        # Bot isolation: settings (persona, behaviour, learning, groups,
        # ...) NEVER fall back to the primary bot's database. A missing
        # document means "not configured for this bot" (safe defaults
        # upstream), never "copy the other bot's prompt/behaviour".
        self._setting_cache[name] = (value, time.monotonic() + self._setting_ttl)
        return deepcopy(value) if value is not None else None

    @guard(None)
    async def get_setting_light(self, name: str, exclude: tuple = ()) -> dict | None:
        '''Read a setting WITHOUT heavy subfields (Mongo exclusion projection).

        Some settings embed multi-MB base64 media (private welcome,
        payment overlay). Hot/polling paths only need the metadata
        (enabled, text, filename, size...), so fetch those with
        ``exclude=('value.media.data',)`` style paths and never pull the
        megabytes over the wire. Results are cached like get_setting
        (keyed by name + exclusions) and invalidated by set/delete.'''
        exclude = tuple(exclude or ())
        cache_key = (name, exclude)
        cached = self._setting_light_cache.get(cache_key)
        if cached is not None and cached[1] > time.monotonic():
            return deepcopy(cached[0]) if cached[0] is not None else None
        projection = {path: 0 for path in exclude} if exclude else None
        doc = await self.collection('settings').find_one(
            {'_id': f'{SETTING_PREFIX}{name}'}, projection)
        value = None
        if doc:
            stored = doc.get('value')
            value = stored if isinstance(stored, dict) else None
        self._setting_light_cache[cache_key] = (
            value, time.monotonic() + self._setting_ttl)
        return deepcopy(value) if value is not None else None

    def _invalidate_setting_caches(self, name: str) -> None:
        self._setting_cache.pop(name, None)
        for key in [k for k in self._setting_light_cache if k[0] == name]:
            self._setting_light_cache.pop(key, None)

    @guard(None, write=True)
    async def set_setting(self, name: str, value: dict) -> None:
        await self.collection('settings').update_one(
            {'_id': f'{SETTING_PREFIX}{name}'},
            {'$set': {'value': value, 'updated_at': self._now()}}, upsert=True)
        self._invalidate_setting_caches(name)
        self._setting_cache[name] = (
            deepcopy(value) if isinstance(value, dict) else None,
            time.monotonic() + self._setting_ttl)

    @guard(False, write=True)
    async def delete_setting(self, name: str) -> bool:
        result = await self.collection('settings').delete_one(
            {'_id': f'{SETTING_PREFIX}{name}'})
        self._invalidate_setting_caches(name)
        return result.deleted_count > 0

    # ---- users ----

    @guard(None)
    async def get_selected_model(self, user_id: int) -> str | None:
        doc = await self.collection('users').find_one({'_id': user_id})
        return doc.get('selected_model') if doc else None

    @guard(None, write=True)
    async def set_selected_model(self, user_id: int, model_name: str | None) -> None:
        await self.collection('users').update_one(
            {'_id': user_id}, {'$set': {'selected_model': model_name}}, upsert=True)

    # ---- admin attention (Audience unread / "user has a query") ----
    # Every incoming private Telegram message from a real user increments
    # ``admin_unread_count`` so the dashboard Audience section can show a
    # red dot + count (Telegram-style unread), and the admin gets one
    # throttled Telegram ping per burst. Opening that user's chat (or
    # replying to them from the dashboard) marks them seen.

    ADMIN_NOTIFY_THROTTLE_SECONDS = 90

    @guard(None, write=True)
    async def record_user_query(self, user_id: int, preview: str = '') -> dict | None:
        '''Record one incoming private message as needing admin attention.

        Returns ``{unread_count, should_notify, notified_at, last_user_message_at}``
        or None for non-real users. ``should_notify`` is True when this is a
        fresh burst (no admin ping in the throttle window); the caller
        sends the Telegram ping and then calls :meth:`mark_admin_notified`.
        '''
        if not user_id or int(user_id) <= 0:
            return None
        preview = ' '.join(str(preview or '').split()).strip()[:160]
        now = self._now()
        coll = self.collection('users')
        before = await coll.find_one(
            {'_id': int(user_id)},
            {'admin_notified_at': 1, 'admin_unread_count': 1})
        fields = {'last_user_message_at': now}
        if preview:
            fields['last_query_preview'] = preview
        await coll.update_one(
            {'_id': int(user_id)},
            {'$inc': {'admin_unread_count': 1}, '$set': fields},
            upsert=True)
        doc = await coll.find_one(
            {'_id': int(user_id)},
            {'admin_unread_count': 1, 'admin_notified_at': 1,
             'last_user_message_at': 1, 'last_query_preview': 1})
        notified_at = (before or {}).get('admin_notified_at')
        should_notify = True
        if isinstance(notified_at, datetime):
            should_notify = (
                (now - notified_at).total_seconds()
                >= self.ADMIN_NOTIFY_THROTTLE_SECONDS)
        return {
            'unread_count': int((doc or {}).get('admin_unread_count') or 0),
            'should_notify': should_notify,
            'notified_at': notified_at,
            'last_user_message_at': (doc or {}).get('last_user_message_at'),
            'last_query_preview': (doc or {}).get('last_query_preview') or preview,
        }

    @guard(None, write=True)
    async def mark_admin_notified(self, user_id: int) -> None:
        '''Stamp the last successful admin Telegram ping for this user.'''
        if not user_id or int(user_id) <= 0:
            return None
        await self.collection('users').update_one(
            {'_id': int(user_id)},
            {'$set': {'admin_notified_at': self._now()}}, upsert=True)

    @guard(0, write=True)
    async def mark_user_admin_seen(self, user_id: int) -> int:
        '''Clear a user's unread-query counters (admin opened/replied).

        Returns how many unread messages were cleared.'''
        if not user_id or int(user_id) <= 0:
            return 0
        coll = self.collection('users')
        doc = await coll.find_one(
            {'_id': int(user_id)}, {'admin_unread_count': 1})
        cleared = int((doc or {}).get('admin_unread_count') or 0)
        if cleared:
            await coll.update_one(
                {'_id': int(user_id)},
                {'$set': {'admin_unread_count': 0,
                          'admin_seen_at': self._now()}}, upsert=True)
        return cleared

    @guard(list)
    async def list_users_needing_attention(self) -> list[dict]:
        '''Users with unread queries, newest query first (for the
        Audience attention endpoint/poller).'''
        cursor = self.collection('users').find(
            {'admin_unread_count': {'$gt': 0}},
            {'_id': 1, 'full_name': 1, 'username': 1, 'admin_unread_count': 1,
             'last_query_preview': 1, 'last_user_message_at': 1,
             'admin_seen_at': 1}).sort('last_user_message_at', DESCENDING)
        return [doc async for doc in cursor]

    @guard(None)
    async def get_style(self, user_id: int) -> str | None:
        doc = await self.collection('users').find_one({'_id': user_id})
        return doc.get('style_name') if doc else None

    @guard(None, write=True)
    async def set_style(self, user_id: int, style_name: str | None) -> None:
        await self.collection('users').update_one(
            {'_id': user_id}, {'$set': {'style_name': style_name}}, upsert=True)

    @guard(None, write=True)
    async def set_user_identity(self, user_id: int, full_name: str | None,
                                username: str | None, *,
                                private: bool = False) -> None:
        # Brand-new users start with the dashboard-configured default tool
        # set (historically: RAG on, web search off). Existing documents
        # are untouched ($setOnInsert only fires on insert).
        # `private=True` (the update came from a private chat) also stamps
        # private_seen_at — proof the user has opened a DM with the bot
        # and can therefore receive broadcast DMs.
        #
        # Bandwidth: this runs on EVERY Telegram message. When the
        # identity is unchanged and the private_seen_at stamp is fresh
        # (< identity TTL, default 12h), skip the Mongo write entirely —
        # the stamp's exact value is display-only beyond "seen recently".
        cached = self._identity_writes.get(int(user_id))
        if cached is not None:
            prev_name, prev_username, prev_private, prev_ts = cached
            if prev_name == full_name and prev_username == username \
                    and (not private or (prev_private
                                         and time.monotonic() - prev_ts
                                         < self._identity_ttl)):
                return None
        disabled = sorted(await self.new_user_disabled_tools())
        fields = {'full_name': full_name, 'username': username}
        if private:
            fields['private_seen_at'] = self._now()
        await self.collection('users').update_one(
            {'_id': user_id},
            {'$set': fields,
             '$setOnInsert': {'disabled_tools': disabled}}, upsert=True)
        self._identity_writes[int(user_id)] = (
            full_name, username, bool(private), time.monotonic())

    @guard((None, None))
    async def get_user_identity(self, user_id: int) -> tuple[str | None, str | None]:
        doc = await self.collection('users').find_one({'_id': user_id})
        return (doc.get('full_name'), doc.get('username')) if doc else (None, None)

    @guard(set())
    async def new_user_disabled_tools(self) -> set[str]:
        '''Tool groups a brand-new Telegram user starts with disabled.

        Configurable in the dashboard (meta 'new_user_tool_defaults' as
        JSON {"rag": bool, "web": bool}); defaults preserve the historical
        policy: RAG on, web search off.
        '''
        rag_on, web_on = True, False
        try:
            raw = await self.get_meta('new_user_tool_defaults')
            data = json.loads(raw) if raw else {}
            if isinstance(data, dict):
                rag_on = bool(data.get('rag', True))
                web_on = bool(data.get('web', False))
        except (TypeError, ValueError):
            pass
        disabled: set[str] = set()
        if not rag_on:
            disabled |= RAG_TOOL_GROUPS
        if not web_on:
            disabled |= WEB_TOOL_GROUPS
        return disabled

    @guard(set())
    async def get_disabled_tools(self, user_id: int) -> set[str]:
        doc = await self.collection('users').find_one({'_id': user_id})
        if doc is None:
            # No user document yet: the configured new-user defaults apply.
            return await self.new_user_disabled_tools()
        if 'disabled_tools' not in doc:
            # Legacy user created before the default-off policy: keep their
            # existing (enabled) behaviour until they toggle it themselves.
            return set()
        disabled = doc.get('disabled_tools', [])
        try:
            return set(json.loads(disabled) if isinstance(disabled, str) else disabled)
        except (TypeError, ValueError):
            return set()

    @guard(None, write=True)
    async def set_disabled_tools(self, user_id: int, disabled: set[str]) -> None:
        await self.collection('users').update_one(
            {'_id': user_id},
            {'$set': {'disabled_tools': sorted(disabled)}}, upsert=True)

    # ---- user flags (full memory, personal-chat preferences) ----

    @guard(dict)
    async def get_user_flags(self, user_id: int) -> dict:
        doc = await self.collection('users').find_one({'_id': user_id})
        flags = doc.get('flags') if doc else None
        return flags if isinstance(flags, dict) else {}

    @guard(None, write=True)
    async def set_user_flag(self, user_id: int, key: str, value) -> None:
        await self.collection('users').update_one(
            {'_id': user_id}, {'$set': {f'flags.{key}': value}}, upsert=True)

    @guard(False, write=True)
    async def set_full_memory(self, user_id: int, enabled: bool,
                              actor_id: int | None = None) -> bool:
        await self.collection('users').update_one(
            {'_id': user_id},
            {'$set': {'flags.full_memory': bool(enabled),
                      'flags.full_memory_since': self._now() if enabled else None,
                      'flags.full_memory_actor': actor_id}}, upsert=True)
        return bool(enabled)

    @guard(False)
    async def is_full_memory(self, user_id: int) -> bool:
        return bool((await self.get_user_flags(user_id)).get('full_memory'))

    @guard(list)
    async def list_full_memory_users(self) -> list[dict]:
        cursor = self.collection('users').find({'flags.full_memory': True})
        out = []
        async for doc in cursor:
            out.append({
                'user_id': doc.get('_id'),
                'first_name': doc.get('full_name') or doc.get('username'),
                'since': self._iso((doc.get('flags') or {}).get(
                    'full_memory_since')),
            })
        return out

    # ---- id sets (whitelist / banlist) ----

    @guard(set())
    async def get_id_set(self, kind: str) -> set[str]:
        if kind not in ('whitelist', 'banlist'):
            return set()
        doc = await self.collection('settings').find_one({'_id': kind})
        return set(doc.get('ids', [])) if doc else set()

    @guard(False, write=True)
    async def add_to_id_set(self, kind: str, user_id: int | str) -> bool:
        if kind not in ('whitelist', 'banlist'):
            return False
        before = await self.get_id_set(kind)
        if str(user_id) in before:
            return False
        before.add(str(user_id))
        await self.collection('settings').update_one(
            {'_id': kind}, {'$set': {'ids': sorted(before)}}, upsert=True)
        return True

    @guard(None, write=True)
    async def set_id_set(self, kind: str, ids) -> None:
        if kind not in ('whitelist', 'banlist'):
            return
        await self.collection('settings').update_one(
            {'_id': kind}, {'$set': {'ids': sorted({str(i) for i in ids})}}, upsert=True)

    # ---- moderation log ----

    @guard(None, write=True)
    async def log_moderation(self, user_id: int, flagged: str) -> None:
        await self.collection('moderation_log').insert_one(
            {'user_id': user_id, 'flagged': flagged, 'ts': self._now()})

    # ---- web search history ----

    @guard(None, write=True)
    async def log_web_search(self, user_id: int, query: str, results_count: int,
                             source: str = 'agent') -> None:
        '''Record a web search performed by the agent or user.'''
        await self.collection('web_search_history').insert_one({
            'user_id': user_id,
            'query': query,
            'results_count': results_count,
            'source': source,  # 'agent', 'command', 'dashboard'
            'ts': self._now(),
        })

    @guard(list)
    async def get_web_search_history(self, user_id: int, limit: int = 50) -> list[dict]:
        '''Retrieve web search history for a user.'''
        cursor = self.collection('web_search_history').find(
            {'user_id': user_id}, {'_id': 0}
        ).sort('ts', -1).limit(limit)
        return [
            {
                'query': doc['query'],
                'results_count': doc['results_count'],
                'source': doc.get('source', 'agent'),
                'ts': self._iso(doc.get('ts')),
            }
            async for doc in cursor
        ]

    # ---- MCP servers ----

    @guard(list)
    async def list_mcp_servers(self) -> list[dict]:
        '''List all MCP server configurations (with secrets redacted).'''
        cursor = self.collection('mcp_servers').find({}, {'_id': 0}).sort('name', ASCENDING)
        servers = []
        async for doc in cursor:
            # Decrypt sensitive fields for internal use
            if 'headers' in doc and isinstance(doc['headers'], dict):
                doc['headers'] = {k: _decrypt_value(v) if isinstance(v, str) else v
                                  for k, v in doc['headers'].items()}
            if 'env' in doc and isinstance(doc['env'], dict):
                doc['env'] = {k: _decrypt_value(v) if isinstance(v, str) else v
                              for k, v in doc['env'].items()}
            servers.append(doc)
        return servers

    @guard(list)
    async def list_mcp_servers_public(self) -> list[dict]:
        '''List MCP servers for API responses (secrets redacted).'''
        servers = await self.list_mcp_servers()
        return [_redact_secrets(s) for s in servers]

    @guard(None)
    async def get_mcp_server(self, name: str) -> dict | None:
        '''Get a single MCP server configuration (with secrets decrypted).'''
        doc = await self.collection('mcp_servers').find_one({'name': name}, {'_id': 0})
        if not doc:
            return None
        if 'headers' in doc and isinstance(doc['headers'], dict):
            doc['headers'] = {k: _decrypt_value(v) if isinstance(v, str) else v
                              for k, v in doc['headers'].items()}
        if 'env' in doc and isinstance(doc['env'], dict):
            doc['env'] = {k: _decrypt_value(v) if isinstance(v, str) else v
                          for k, v in doc['env'].items()}
        return doc

    @guard(None, write=True)
    async def save_mcp_server(self, server: dict) -> dict:
        '''Save or update an MCP server configuration. Encrypts sensitive fields.'''
        name = server.get('name')
        if not name:
            raise ValueError('Server name is required')
        # Encrypt sensitive fields before storage
        to_store = dict(server)
        if 'headers' in to_store and isinstance(to_store['headers'], dict):
            to_store['headers'] = {k: _encrypt_value(v) if isinstance(v, str) else v
                                   for k, v in to_store['headers'].items()}
        if 'env' in to_store and isinstance(to_store['env'], dict):
            to_store['env'] = {k: _encrypt_value(v) if isinstance(v, str) else v
                               for k, v in to_store['env'].items()}
        to_store['updated_at'] = self._now()
        await self.collection('mcp_servers').update_one(
            {'name': name},
            {'$set': to_store, '$setOnInsert': {'created_at': self._now()}},
            upsert=True
        )
        return await self.get_mcp_server(name) or {}

    @guard(False, write=True)
    async def delete_mcp_server(self, name: str) -> bool:
        '''Delete an MCP server configuration.'''
        result = await self.collection('mcp_servers').delete_one({'name': name})
        return result.deleted_count > 0

    @guard(None, write=True)
    async def update_mcp_server_status(self, name: str, status: str, error: str | None = None,
                                       tool_count: int = 0, tools: list[dict] | None = None) -> None:
        '''Update the connection status of an MCP server.'''
        update = {
            'status': status,  # 'connected', 'disconnected', 'error', 'connecting'
            'status_updated_at': self._now(),
        }
        if error is not None:
            update['last_error'] = error
        if tool_count:
            update['tool_count'] = tool_count
        if tools is not None:
            update['tools'] = tools
        await self.collection('mcp_servers').update_one(
            {'name': name},
            {'$set': update}
        )

    # ---- memories ----

    @guard(list)
    async def list_memories(self, user_id: int) -> list[dict]:
        cursor = self.collection('memories').find(
            {'user_id': user_id}, {'_id': 0, 'id': 1, 'content': 1, 'created_at': 1}
        ).sort('id', ASCENDING)
        return [
            {'id': doc['id'], 'content': doc['content'],
             'created_at': self._iso(doc.get('created_at'))}
            async for doc in cursor
        ]

    @guard(None, write=True)
    async def add_memory(self, user_id: int, content: str, max_items: int) -> None:
        coll = self.collection('memories')
        last = await coll.find_one({'user_id': user_id}, sort=[('id', -1)])
        next_id = int(last['id']) + 1 if last else 1
        await coll.insert_one({
            'user_id': user_id, 'id': next_id, 'content': content,
            'created_at': self._now(),
        })
        # keep only the newest max_items entries
        cursor = coll.find({'user_id': user_id}, {'_id': 1}).sort('id', -1).skip(max_items)
        stale = [doc['_id'] async for doc in cursor]
        if stale:
            await coll.delete_many({'_id': {'$in': stale}})

    @guard(False, write=True)
    async def delete_memory(self, user_id: int, memory_id: int) -> bool:
        result = await self.collection('memories').delete_one(
            {'user_id': user_id, 'id': memory_id})
        return result.deleted_count > 0

    @guard(False, write=True)
    async def update_memory(self, user_id: int, memory_id: int,
                            content: str) -> bool:
        content = str(content or '').strip()[:1000]
        if not content:
            return False
        result = await self.collection('memories').update_one(
            {'user_id': user_id, 'id': memory_id},
            {'$set': {'content': content}})
        return result.matched_count > 0

    @guard(0, write=True)
    async def clear_memories(self, user_id: int) -> int:
        result = await self.collection('memories').delete_many({'user_id': user_id})
        return result.deleted_count

    # ---- chat history ----

    @staticmethod
    def history_key(user_id: int, scope: str | None = None):
        '''Private history keeps the legacy integer id; group history is
        namespaced so the same user can have separate group and private chats.'''
        if not scope:
            return user_id
        return f'{scope}:{user_id}'

    @guard(None)
    async def get_history(self, user_id: int, scope: str | None = None) -> list | None:
        key = self.history_key(user_id, scope)
        doc = await self.collection('chat_history').find_one({'_id': key})
        if doc is None:
            return None
        try:
            messages = doc['messages']
            return json.loads(messages) if isinstance(messages, str) else messages
        except (ValueError, TypeError, KeyError):
            logger.error('Corrupted chat history for %s, dropping it', key)
            await self.delete_history(user_id, scope)
            return None

    @guard(None, write=True)
    async def save_history(self, user_id: int, messages: list,
                           scope: str | None = None) -> None:
        key = self.history_key(user_id, scope)
        await self.collection('chat_history').update_one(
            {'_id': key},
            {'$set': {'messages': messages, 'user_id': user_id,
                      'scope': scope, 'updated_at': self._now()}},
            upsert=True)

    @guard(False, write=True)
    async def delete_history(self, user_id: int, scope: str | None = None) -> bool:
        key = self.history_key(user_id, scope)
        await self.collection('chat_history_archive').delete_many(
            {'history_key': key})
        result = await self.collection('chat_history').delete_one({'_id': key})
        return result.deleted_count > 0

    @staticmethod
    def _archive_message_hash(message: dict) -> str:
        import hashlib
        payload = json.dumps(message, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    @guard(0, write=True)
    async def archive_history(self, user_id: int, messages: list,
                              scope: str | None = None) -> int:
        '''Preserve verbatim messages that compaction/trimming is about to
        drop from the live history, so the full chat stays viewable in the
        dashboard even though the model only sees the rolling summary.
        Returns how many new messages were archived (deduplicated).'''
        if not messages:
            return 0
        key = self.history_key(user_id, scope)
        seen = set()
        async for doc in self.collection('chat_history_archive').find(
                {'history_key': key}):
            for msg in doc.get('messages') or []:
                seen.add(self._archive_message_hash(msg))
        fresh = []
        for msg in messages:
            digest = self._archive_message_hash(msg)
            if digest in seen:
                continue
            seen.add(digest)
            fresh.append(msg)
        if not fresh:
            return 0
        await self.collection('chat_history_archive').insert_one({
            'history_key': key, 'user_id': user_id, 'scope': scope,
            'messages': fresh, 'archived_at': self._now(),
        })
        return len(fresh)

    @guard(list)
    async def get_archived_history(self, user_id: int,
                                   scope: str | None = None) -> list:
        '''Verbatim messages archived from compaction/trimming, oldest first.'''
        key = self.history_key(user_id, scope)
        out = []
        async for doc in self.collection('chat_history_archive').find(
                {'history_key': key}).sort('archived_at', ASCENDING):
            out.extend(doc.get('messages') or [])
        return out

    # ---- stats ----

    @guard(None, write=True)
    async def add_stats(self, user_id: int, *, messages_sent: int = 0,
                        voice_messages_sent: int = 0, speech2text_seconds: float = 0,
                        prompt_tokens: int = 0, completion_tokens: int = 0,
                        images_generated: int = 0, cost_usd: float = 0) -> None:
        fields = (
            'messages_sent', 'voice_messages_sent', 'speech2text_seconds',
            'prompt_tokens', 'completion_tokens', 'images_generated', 'cost_usd',
        )
        values = (messages_sent, voice_messages_sent, speech2text_seconds,
                  prompt_tokens, completion_tokens, images_generated, cost_usd)
        update = {'$inc': dict(zip(fields, values))}
        await self.collection('stats').update_one({'_id': user_id}, update, upsert=True)

    @guard(None)
    async def get_stats(self, user_id: int) -> dict | None:
        doc = await self.collection('stats').find_one({'_id': user_id})
        if doc is None:
            return None
        return {key: doc.get(key, 0) for key in (
            'user_id', 'messages_sent', 'voice_messages_sent', 'speech2text_seconds',
            'prompt_tokens', 'completion_tokens', 'images_generated', 'cost_usd'
        ) if key != 'user_id'} | {'user_id': user_id}

    # ---- rate limiting ----

    @guard((False, 0), write=True)
    async def rate_check_and_record(self, user_id: int, window_seconds: int,
                                    limit: int, record: bool = True) -> tuple[bool, int]:
        '''
        Sliding-window rate limit. Returns (allowed, used_count_in_window).
        With record=False only reports the current usage without consuming it.
        '''
        coll = self.collection('rate_events')
        now = time.time()
        await coll.delete_many({'user_id': user_id, 'ts': {'$lte': now - window_seconds}})
        used = await coll.count_documents({'user_id': user_id})
        allowed = used < limit
        if allowed and record:
            await coll.insert_one({'user_id': user_id, 'ts': now})
            used += 1
        return allowed, used

    # ---- files registry ----

    @guard(list)
    async def list_files(self, owner: str) -> list[dict]:
        cursor = self.collection('files').find({'owner': str(owner)}).sort('added_at', ASCENDING)
        return [
            {'filename': doc['filename'], 'summary': doc.get('summary'),
             'processed': bool(doc.get('processed'))}
            async for doc in cursor
        ]

    @guard(None, write=True)
    async def upsert_file(self, owner: str, filename: str, summary: str | None,
                          processed: bool) -> None:
        owner = str(owner)
        now = self._now()
        await self.collection('files').update_one(
            {'_id': registry_key(owner, filename)},
            {'$set': {'owner': owner, 'filename': filename, 'summary': summary,
                      'processed': bool(processed), 'updated_at': now},
             '$setOnInsert': {'added_at': now, 'created_at': now}},
            upsert=True)

    @guard(list)
    async def list_file_owners(self) -> list[str]:
        return await self.collection('files').distinct('owner')

    @guard(False, write=True)
    async def delete_file(self, owner: str, filename: str) -> bool:
        result = await self.collection('files').delete_one(
            {'_id': registry_key(str(owner), filename)})
        return result.deleted_count > 0

    @guard(0, write=True)
    async def delete_files(self, owner: str) -> int:
        result = await self.collection('files').delete_many({'owner': str(owner)})
        return result.deleted_count

    # ---- original uploaded documents (S3/Filebase when configured, else GridFS) ----

    async def _media_client(self):
        '''Configured S3/Filebase client, or None to use MongoDB GridFS.'''
        try:
            from sirchatalot.storage import load_client
            return await load_client(self)
        except Exception:
            logger.warning('Media storage client unavailable; using MongoDB',
                           exc_info=True)
            return None

    @guard(None)
    async def _registry_blob_id(self, owner: str, filename: str):
        doc = await self.collection('rag_documents').find_one(
            {'_id': registry_key(str(owner), filename)})
        return doc.get('blob_id') if doc else None

    @staticmethod
    def _parse_s3_blob(blob_id: str) -> tuple:
        bucket, _, key = str(blob_id)[3:].partition('/')
        return bucket, key

    @guard(None, write=True)
    async def put_document(self, owner: str, filename: str, data: bytes,
                           content_type: str | None = None,
                           source: str = 'upload', *, replace: bool = False,
                           register: bool = True):
        '''Store an original document. Idempotent unless replace=True.

        When media storage (Filebase/S3) is configured in the dashboard the
        bytes go to the bucket and the registry blob_id is ``s3:bucket/key``;
        otherwise the existing GridFS behaviour is unchanged.
        '''
        owner = str(owner)
        if not replace and await self.get_document(owner, filename) is not None:
            return await self.get_document_id(owner, filename)
        client = await self._media_client()
        if client is not None:
            import mimetypes
            key = f'documents/{owner}/{filename}'
            try:
                await client.put_object(
                    key, data,
                    content_type or mimetypes.guess_type(filename)[0]
                    or 'application/octet-stream')
                blob_id = f's3:{client.bucket}/{key}'
                if register:
                    await self._upsert_rag_document(owner, filename,
                                                    blob_id=blob_id, source=source)
                return blob_id
            except Exception:
                # Broken/revoked storage credentials must not break uploads:
                # fall back to GridFS so the document is still stored.
                logger.warning('Media storage put failed for %s/%s; falling '
                               'back to MongoDB GridFS', owner, filename,
                               exc_info=True)
        file_id = await self._bucket.upload_from_stream(
            filename, data,
            metadata={'owner': owner, 'filename': filename,
                      'content_type': content_type, 'source': source,
                      'uploaded_at': self._now()},
        )
        if register:
            await self._upsert_rag_document(owner, filename,
                                            blob_id=str(file_id), source=source)
        return file_id

    @guard(None)
    async def get_document_id(self, owner: str, filename: str):
        async for doc in self._bucket.find({
                'metadata.owner': str(owner), 'filename': filename,
        }).sort('uploadDate', -1):
            return doc._id
        own_id = await self._registry_blob_id(owner, filename)
        if own_id is not None:
            return own_id
        # Bot isolation: documents are never read from the primary bot.
        return None

    @guard(None)
    async def get_document(self, owner: str, filename: str) -> bytes | None:
        '''Fetch a document only for its owner (or the shared "common" owner).'''
        blob_id = await self._registry_blob_id(owner, filename)
        # Bot isolation: another bot's uploaded documents are never
        # readable here; only this bot's own registry/blob is consulted.
        if blob_id and str(blob_id).startswith('s3:'):
            client = await self._media_client()
            if client is None:
                return None
            bucket, key = self._parse_s3_blob(str(blob_id))
            try:
                return await client.for_bucket(bucket).get_object(key)
            except Exception:
                logger.warning('Could not fetch document %s from media storage',
                               filename, exc_info=True)
                return None
        file_id = await self.get_document_id(owner, filename)
        if file_id is None or (isinstance(file_id, str) and file_id.startswith('s3:')):
            return None
        try:
            out = await self._bucket.open_download_stream(file_id)
        except (KeyError, PyMongoError):
            # The registry can still point at a blob that was already deleted
            # (e.g. a failed ingest cleanup); treat it as a missing document.
            logger.warning('Document %s is registered but its blob is gone',
                           filename)
            return None
        return await out.read()

    @guard(False, write=True)
    async def delete_document(self, owner: str, filename: str) -> bool:
        blob_id = await self._registry_blob_id(owner, filename)
        if blob_id and str(blob_id).startswith('s3:'):
            client = await self._media_client()
            if client is None:
                return False
            bucket, key = self._parse_s3_blob(str(blob_id))
            try:
                await client.for_bucket(bucket).delete_object(key)
                return True
            except Exception:
                logger.warning('Could not delete document %s from media storage',
                               filename, exc_info=True)
                return False
        file_id = await self.get_document_id(owner, filename)
        if file_id is None:
            return False
        try:
            await self._bucket.delete(file_id)
        except PyMongoError:
            return False
        return True

    @guard(0, write=True)
    async def delete_documents(self, owner: str) -> int:
        removed = 0
        client = await self._media_client()
        if client is not None:
            async for doc in self.collection('rag_documents').find(
                    {'owner': str(owner)}):
                blob_id = doc.get('blob_id') or ''
                if str(blob_id).startswith('s3:'):
                    bucket, key = self._parse_s3_blob(str(blob_id))
                    try:
                        await client.for_bucket(bucket).delete_object(key)
                        removed += 1
                    except Exception:
                        logger.error('delete_documents failed (media storage)')
        async for doc in self._bucket.find({'metadata.owner': str(owner)}):
            try:
                await self._bucket.delete(doc._id)
                removed += 1
            except PyMongoError:
                logger.error('delete_documents failed (PyMongoError)')
                raise
        return removed

    # ---- media index: which media lives in MongoDB vs S3/Filebase ----

    @guard(None, write=True)
    async def record_media(self, *, user_id, file_type, file_size=0,
                           file_id='', file_unique_id='', filename='',
                           content_type='', location=None) -> dict:
        '''Upsert one media-index entry keyed by (user_id, file_unique_id).

        Every entry carries the Telegram identifiers (file_id /
        file_unique_id) plus one ``locations`` item per concrete copy, e.g.
        ``{'storage': 'mongodb'}`` or
        ``{'storage': 'filebase', 'bucket': '...', 'key': '...'}``.
        Recording the same medium again merges locations by storage name.
        '''
        import uuid
        unique = str(file_unique_id or file_id or uuid.uuid4().hex)
        coll = self.collection('media_index')
        query = {'user_id': int(user_id), 'file_unique_id': unique}
        doc = await coll.find_one(query)
        locations = list((doc or {}).get('locations') or [])
        if location:
            locations = [loc for loc in locations
                         if loc.get('storage') != location.get('storage')]
            locations.append(dict(location))
        fields = {
            'user_id': int(user_id),
            'file_id': str(file_id or ''),
            'file_unique_id': unique,
            'file_type': str(file_type or ''),
            'file_size': int(file_size or 0),
            'filename': str(filename or ''),
            'content_type': str(content_type or ''),
            'locations': locations,
            'updated_at': self._now(),
        }
        if doc is None:
            fields['created_at'] = self._now()
            await coll.insert_one(fields)
        else:
            for key in ('file_id', 'filename', 'content_type'):
                if not fields[key]:
                    fields[key] = doc.get(key) or ''
            if not fields['file_size']:
                fields['file_size'] = doc.get('file_size') or 0
            await coll.update_one({'_id': doc['_id']}, {'$set': fields})
        saved = await coll.find_one(query) or fields
        return {k: v for k, v in saved.items() if k != '_id'}

    @guard(list)
    async def list_media(self, user_id=None, limit=100) -> list:
        '''Newest media-index entries first, optionally for one user only.'''
        query = {}
        if user_id is not None:
            query['user_id'] = int(user_id)
        out = []
        async for doc in self.collection('media_index').find(query).sort(
                'created_at', -1).limit(int(limit)):
            doc.pop('_id', None)
            out.append(doc)
        return out

    # ---- RAG documents / chunks ----

    async def _hidden_rag_keys(self) -> set[str]:
        '''Legacy tombstones for the old primary-RAG inheritance. Bots are
        isolated now (own documents only), so this is always empty; kept
        as a no-op for call-site compatibility.'''
        return set()

    async def _update_hidden_rag_keys(self, *, add=(), remove=()) -> None:
        '''No-op: no inherited documents exist to hide any more.'''
        return None

    @guard(None, write=True)
    async def _upsert_rag_document(self, owner: str, filename: str, *,
                                   chunk_count: int | None = None,
                                   blob_id: str | None = None,
                                   source: str | None = None,
                                   fingerprint: str | None = None) -> None:
        await self._update_hidden_rag_keys(
            remove=[registry_key(owner, filename)])
        set_fields = {'updated_at': self._now()}
        if chunk_count is not None:
            set_fields['chunk_count'] = chunk_count
        if fingerprint is not None:
            set_fields['fingerprint'] = fingerprint
        if blob_id is not None:
            set_fields['blob_id'] = blob_id
        insert_fields = {'owner': owner, 'filename': filename,
                         'added_at': self._now()}
        if source is not None:
            insert_fields['source'] = source
        await self.collection('rag_documents').update_one(
            {'_id': registry_key(owner, filename)},
            {'$set': set_fields, '$setOnInsert': insert_fields}, upsert=True)

    @guard(None, write=True)
    async def set_rag_document(self, owner: str, filename: str, *,
                               chunk_count: int | None = None,
                               source: str | None = None,
                               blob_id: str | None = None,
                               fingerprint: str | None = None,
                               replace: bool = True) -> None:
        await self._update_hidden_rag_keys(
            remove=[registry_key(owner, filename)])
        set_fields = {}
        if chunk_count is not None:
            set_fields['chunk_count'] = chunk_count
        if source is not None:
            set_fields['source'] = source
        if blob_id is not None:
            set_fields['blob_id'] = blob_id
        if fingerprint is not None:
            set_fields['fingerprint'] = fingerprint
        if replace:
            set_fields.update({'owner': owner, 'filename': filename,
                               'updated_at': self._now()})
            await self.collection('rag_documents').update_one(
                {'_id': registry_key(owner, filename)},
                {'$set': set_fields,
                 '$setOnInsert': {'added_at': self._now()}}, upsert=True)
        else:
            await self.collection('rag_documents').update_one(
                {'_id': registry_key(owner, filename)},
                {'$set': set_fields,
                 '$setOnInsert': {'owner': owner, 'filename': filename,
                                  'added_at': self._now()}}, upsert=True)

    @guard(list)
    async def list_rag_documents(self, owner: str | None = None) -> list[dict]:
        query = {'owner': str(owner)} if owner is not None else {}
        cursor = self.collection('rag_documents').find(query).sort('added_at', ASCENDING)
        # Bot isolation: only this bot's own documents, never the primary's.
        return [doc async for doc in cursor]

    @guard(None, write=True)
    async def delete_rag_document(self, owner: str, filename: str) -> None:
        key = registry_key(str(owner), filename)
        await self.collection('rag_documents').delete_one({'_id': key})

    @guard(0, write=True)
    async def delete_rag_documents(self, owner: str) -> int:
        result = await self.collection('rag_documents').delete_many({'owner': str(owner)})
        return result.deleted_count

    @guard(0, write=True)
    async def insert_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        result = await self.collection('rag_chunks').insert_many(chunks)
        return len(result.inserted_ids)

    @guard([])
    async def find_chunks(self, owners: list[str], filename: str | None = None) -> list[dict]:
        query = {'owner': {'$in': [str(o) for o in owners]}}
        if filename is not None:
            query['filename'] = filename
        cursor = self.collection('rag_chunks').find(query).sort('chunk_number', ASCENDING)
        # Bot isolation: only this bot's own chunks, never the primary's.
        return [doc async for doc in cursor]

    @guard(0)
    async def count_chunks(self) -> int:
        # Bot isolation: own chunks only.
        return await self.collection('rag_chunks').count_documents({})

    @guard(0, write=True)
    async def delete_chunks(self, query: dict) -> int:
        result = await self.collection('rag_chunks').delete_many(query)
        return result.deleted_count

    async def vector_search(self, vector: list[float], owners: list[str],
                            limit: int, index_name: str) -> list[dict]:
        '''Atlas Vector Search; raises VectorSearchUnavailable on any driver error.'''
        pipeline = [{'$vectorSearch': {
            'index': index_name,
            'path': 'embedding',
            'queryVector': vector,
            'numCandidates': max(limit * 10, 100),
            'limit': limit,
            'filter': {'owner': {'$in': [str(o) for o in owners]}},
        }}]
        try:
            cursor = await self.collection('rag_chunks').aggregate(pipeline)
            return [doc async for doc in cursor]
        except (PyMongoError, TypeError, ValueError) as exc:
            raise VectorSearchUnavailable(type(exc).__name__) from exc

    # ---- groups ----

    @guard(None)
    async def get_group(self, chat_id: int | str) -> dict | None:
        doc = await self.collection('groups').find_one({'_id': str(chat_id)})
        return dict(doc) if doc else None

    @guard(None, write=True)
    async def save_group(self, chat_id: int | str, fields: dict) -> None:
        await self.collection('groups').update_one(
            {'_id': str(chat_id)},
            {'$set': {**fields, 'chat_id': str(chat_id),
                      'updated_at': self._now()},
             '$setOnInsert': {'created_at': self._now()}}, upsert=True)

    @guard(False, write=True)
    async def delete_group(self, chat_id: int | str) -> bool:
        result = await self.collection('groups').delete_one(
            {'_id': str(chat_id)})
        return result.deleted_count > 0

    @guard(list)
    async def list_groups(self) -> list[dict]:
        return [dict(doc) async for doc in
                self.collection('groups').find({}).sort('created_at', ASCENDING)]

    # ---- command audit ----

    @guard(None, write=True)
    async def add_audit(self, entry: dict) -> None:
        await self.collection('command_audit').insert_one(
            {**entry, 'ts': self._now()})

    @guard(list)
    async def list_audit(self, limit: int = 100,
                         name: str | None = None) -> list[dict]:
        query = {'command': name} if name else {}
        cursor = self.collection('command_audit').find(query).sort(
            'ts', -1).limit(limit)
        out = []
        async for doc in cursor:
            item = dict(doc)
            item['ts'] = self._iso(item.get('ts'))
            out.append(item)
        return out

    # ---- one-time invitations / web tokens ----

    @guard(None, write=True)
    async def add_invitation(self, entry: dict) -> None:
        await self.collection('invitations').insert_one(
            {**entry, 'created_at': self._now()})

    @guard(None)
    async def find_invitation(self, token_hash: str) -> dict | None:
        doc = await self.collection('invitations').find_one(
            {'token_hash': token_hash})
        return dict(doc) if doc else None

    @guard(False, write=True)
    async def update_invitation(self, token_hash: str, fields: dict) -> bool:
        result = await self.collection('invitations').update_one(
            {'token_hash': token_hash}, {'$set': fields})
        return result.matched_count > 0

    @guard(list)
    async def list_invitations(self) -> list[dict]:
        out = []
        async for doc in self.collection('invitations').find({}).sort(
                'created_at', -1):
            item = dict(doc)
            item.pop('token_hash', None)
            item['created_at'] = self._iso(item.get('created_at'))
            item['expires_at'] = self._iso(item.get('expires_at'))
            out.append(item)
        return out

    @guard(None, write=True)
    async def add_web_token(self, entry: dict) -> None:
        await self.collection('web_tokens').insert_one(
            {**entry, 'created_at': self._now()})

    @guard(None)
    async def find_web_token(self, token_hash: str) -> dict | None:
        doc = await self.collection('web_tokens').find_one(
            {'token_hash': token_hash})
        return dict(doc) if doc else None

    # ---- broadcasts / scheduled messages (dashboard features) ----

    @guard(None, write=True)
    async def add_broadcast(self, entry: dict) -> None:
        await self.collection('broadcasts').insert_one(
            {**entry, 'ts': self._now()})

    @guard(list)
    async def list_broadcasts(self, limit: int = 50) -> list[dict]:
        cursor = self.collection('broadcasts').find({}).sort('ts', -1).limit(limit)
        out = []
        async for doc in cursor:
            item = dict(doc)
            item['ts'] = self._iso(item.get('ts'))
            out.append(item)
        return out

    @guard(None, write=True)
    async def save_scheduled(self, entry: dict) -> None:
        await self.collection('scheduled_messages').update_one(
            {'_id': str(entry['id'])},
            {'$set': {**entry, '_id': str(entry['id']), 'updated_at': self._now()}},
            upsert=True)
        # Patch the cached entry in place so the next scheduler tick
        # sees the change without a fresh query (writes are rare).
        if self._scheduled_cache is not None:
            for i, current in enumerate(self._scheduled_cache):
                if str(current.get('id') or current.get('_id')) == str(entry['id']):
                    self._scheduled_cache[i] = deepcopy(entry)
                    break
            else:
                self._scheduled_cache.append(deepcopy(entry))

    @guard(list)
    async def list_scheduled(self) -> list[dict]:
        now = time.monotonic()
        if (self._scheduled_cache is not None
                and now - self._scheduled_cached_at < 120.0):
            return deepcopy(self._scheduled_cache)
        entries = [dict(doc) async for doc in
                   self.collection('scheduled_messages').find(
                       {}).sort('hour', ASCENDING)]
        self._scheduled_cache = deepcopy(entries)
        self._scheduled_cached_at = now
        return entries

    @guard(False, write=True)
    async def delete_scheduled(self, entry_id: str) -> bool:
        result = await self.collection('scheduled_messages').delete_one(
            {'_id': str(entry_id)})
        if self._scheduled_cache is not None:
            self._scheduled_cache = [
                e for e in self._scheduled_cache
                if str(e.get('id') or e.get('_id')) != str(entry_id)]
        return result.deleted_count > 0

    # ---- helpers ----

    @staticmethod
    def _now():
        return datetime.now(timezone.utc)

    @staticmethod
    def _iso(value):
        if isinstance(value, datetime):
            return value.isoformat()
        return value
