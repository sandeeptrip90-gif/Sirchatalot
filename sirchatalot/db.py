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
from datetime import datetime, timezone
from functools import wraps

from gridfs import AsyncGridFSBucket
from pymongo import ASCENDING, AsyncMongoClient, ReturnDocument
from pymongo.errors import OperationFailure, PyMongoError

from sirchatalot.logging_setup import get_logger

logger = get_logger('db')

DEFAULT_DATABASE = 'sirchatalot'
DEFAULT_COLLECTION_PREFIX = 'sirchatalot_'
COMMON_USER = 'common'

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
}

# Namespaced ids inside the shared ``settings`` collection. Prefixing keeps the
# whitelist/banlist documents (``_id`` = "whitelist"/"banlist") untouched.
SETTING_PREFIX = 'cfg:'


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


class Database:
    '''
    One reusable async MongoDB client per application instance.

    ``client`` and ``bucket_factory`` exist for unit tests; production code
    simply calls ``Database()`` and lets connect() read the environment.
    '''

    def __init__(self, uri: str | None = None, db_name: str | None = None,
                 collection_prefix: str | None = None, *,
                 client=None, bucket_factory=None,
                 server_selection_timeout_ms: int | None = None):
        self.uri = uri if uri is not None else os.environ.get('MONGODB_URI', '')
        self.db_name = db_name or os.environ.get('MONGODB_DATABASE', DEFAULT_DATABASE)
        self.prefix = (collection_prefix if collection_prefix is not None
                       else os.environ.get('MONGODB_COLLECTION_PREFIX',
                                           DEFAULT_COLLECTION_PREFIX))
        self.server_selection_timeout_ms = server_selection_timeout_ms or int(
            os.environ.get('MONGODB_SERVER_SELECTION_TIMEOUT_MS', '10000'))
        self._client = client
        self._mongo_db = None
        self._bucket = None
        self._bucket_factory = bucket_factory or AsyncGridFSBucket

    # ---- lifecycle ----

    async def connect(self) -> None:
        '''Create the client if needed and verify connectivity with ping.'''
        if self._client is None:
            if not self.uri:
                raise MongoConfigurationError(
                    'MONGODB_URI is not set. Create .env from .env.example and '
                    'set a MongoDB Atlas connection string.')
            self._client = AsyncMongoClient(
                self.uri,
                serverSelectionTimeoutMS=self.server_selection_timeout_ms,
                appname=os.environ.get('MONGODB_APP_NAME', 'SirChatalot'),
            )
        await self._client.admin.command('ping')
        self._mongo_db = self._client[self.db_name]
        self._bucket = self._bucket_factory(
            self._mongo_db, f'{self.prefix}files')
        await self._ensure_indexes()
        logger.info('MongoDB connected (database=%s, prefix=%s)',
                    self.db_name, self.prefix)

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
            ('scheduled_messages', 'enabled', False),
        )
        for logical, keys, unique in specs:
            await self.collection(logical).create_index(keys, unique=unique)

    # ---- meta (key-value) ----

    @guard(None)
    async def get_meta(self, key: str) -> str | None:
        doc = await self.collection('meta').find_one({'_id': key})
        return doc['value'] if doc else None

    @guard(None, write=True)
    async def set_meta(self, key: str, value: str) -> None:
        await self.collection('meta').update_one(
            {'_id': key}, {'$set': {'value': value}}, upsert=True)

    # ---- JSON settings documents (persona, behaviour, groups, commands) ----

    @guard(None)
    async def get_setting(self, name: str) -> dict | None:
        '''Read a namespaced JSON document from the shared settings collection.'''
        doc = await self.collection('settings').find_one(
            {'_id': f'{SETTING_PREFIX}{name}'})
        if not doc:
            return None
        value = doc.get('value')
        return value if isinstance(value, dict) else None

    @guard(None, write=True)
    async def set_setting(self, name: str, value: dict) -> None:
        await self.collection('settings').update_one(
            {'_id': f'{SETTING_PREFIX}{name}'},
            {'$set': {'value': value, 'updated_at': self._now()}}, upsert=True)

    @guard(False, write=True)
    async def delete_setting(self, name: str) -> bool:
        result = await self.collection('settings').delete_one(
            {'_id': f'{SETTING_PREFIX}{name}'})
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
                                username: str | None) -> None:
        await self.collection('users').update_one(
            {'_id': user_id},
            {'$set': {'full_name': full_name, 'username': username}}, upsert=True)

    @guard((None, None))
    async def get_user_identity(self, user_id: int) -> tuple[str | None, str | None]:
        doc = await self.collection('users').find_one({'_id': user_id})
        return (doc.get('full_name'), doc.get('username')) if doc else (None, None)

    @guard(set())
    async def get_disabled_tools(self, user_id: int) -> set[str]:
        doc = await self.collection('users').find_one({'_id': user_id})
        disabled = doc.get('disabled_tools', []) if doc else []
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
        result = await self.collection('chat_history').delete_one({'_id': key})
        return result.deleted_count > 0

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

    # ---- GridFS: original uploaded documents ----

    @guard(None, write=True)
    async def put_document(self, owner: str, filename: str, data: bytes,
                           content_type: str | None = None,
                           source: str = 'upload', *, replace: bool = False,
                           register: bool = True):
        '''Store an original document. Idempotent unless replace=True.'''
        owner = str(owner)
        if not replace and await self.get_document(owner, filename) is not None:
            return await self.get_document_id(owner, filename)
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
        return None

    @guard(None)
    async def get_document(self, owner: str, filename: str) -> bytes | None:
        '''Fetch a document only for its owner (or the shared "common" owner).'''
        file_id = await self.get_document_id(owner, filename)
        if file_id is None:
            return None
        out = await self._bucket.open_download_stream(file_id)
        return await out.read()

    @guard(False, write=True)
    async def delete_document(self, owner: str, filename: str) -> bool:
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
        async for doc in self._bucket.find({'metadata.owner': str(owner)}):
            try:
                await self._bucket.delete(doc._id)
                removed += 1
            except PyMongoError:
                logger.error('delete_documents failed (PyMongoError)')
                raise
        return removed

    # ---- RAG documents / chunks ----

    @guard(None, write=True)
    async def _upsert_rag_document(self, owner: str, filename: str, *,
                                   chunk_count: int | None = None,
                                   blob_id: str | None = None,
                                   source: str | None = None,
                                   fingerprint: str | None = None) -> None:
        set_fields = {'updated_at': self._now()}
        if chunk_count is not None:
            set_fields['chunk_count'] = chunk_count
        if fingerprint is not None:
            set_fields['fingerprint'] = fingerprint
        insert_fields = {'owner': owner, 'filename': filename,
                         'added_at': self._now()}
        if blob_id is not None:
            insert_fields['blob_id'] = blob_id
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
        return [doc async for doc in cursor]

    @guard(None, write=True)
    async def delete_rag_document(self, owner: str, filename: str) -> None:
        await self.collection('rag_documents').delete_one(
            {'_id': registry_key(str(owner), filename)})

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
        return [doc async for doc in cursor]

    @guard(0)
    async def count_chunks(self) -> int:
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

    @guard(list)
    async def list_scheduled(self) -> list[dict]:
        return [dict(doc) async for doc in
                self.collection('scheduled_messages').find({}).sort('hour', ASCENDING)]

    @guard(False, write=True)
    async def delete_scheduled(self, entry_id: str) -> bool:
        result = await self.collection('scheduled_messages').delete_one(
            {'_id': str(entry_id)})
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
