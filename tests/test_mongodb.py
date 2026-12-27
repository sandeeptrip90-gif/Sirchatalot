'''MongoDB persistence, RAG and isolation tests.

Unit tests run the real Database/FilesRAG code against an in-memory async
MongoDB double. The last test is an optional integration test against a real
Atlas cluster (enable with SIRCHATALOT_MONGODB_INTEGRATION=1 and MONGODB_URI).
'''

import os
import uuid

import pytest
import pytest_asyncio
from pymongo.errors import OperationFailure

from sirchatalot.db import (Database, MongoConfigurationError,
                            VectorSearchUnavailable)
from sirchatalot.health import HealthServer
from sirchatalot.files.rag import FilesRAG, cosine_distance
from sirchatalot.tg.ratelimit import check as rate_check
from tests.conftest import make_config
from tests.fake_mongo import FakeGridFSBucket, FakeMongoClient
from tests.test_rag import FakeEmbeddings, files_config


@pytest_asyncio.fixture
async def mongo():
    client = FakeMongoClient()
    database = Database(
        uri='mongodb://example.invalid/', db_name='sirchatalot_test',
        client=client,
        bucket_factory=lambda db, bucket_name: FakeGridFSBucket(
            db, bucket_name=bucket_name))
    await database.connect()
    yield database, client
    await database.close()


def rag_for(db, **kwargs):
    return FilesRAG(files_config(), FakeEmbeddings(), db=db, **kwargs)


# ---- connection lifecycle ----

async def test_connect_ping_indexes_and_shutdown(mongo):
    db, client = mongo
    assert db.connected is True
    assert client.ping_count == 1
    assert any(len(keys) == 2 and unique for keys, unique in
               db.collection('files').indexes)
    assert any(unique for _, unique in db.collection('memories').indexes)
    assert await db.ping() is True
    await db.close()
    assert client.close_count == 1
    assert db.connected is False


async def test_async_client_close_is_awaited():
    '''PyMongo's AsyncMongoClient.close() is itself awaitable.'''

    class AsyncCloseClient(FakeMongoClient):
        async def close(self):
            self.close_count += 1

    client = AsyncCloseClient()
    db = Database(client=client,
                  bucket_factory=lambda d, bucket_name: FakeGridFSBucket(
                      d, bucket_name=bucket_name))
    await db.connect()
    await db.close()
    assert client.close_count == 1


async def test_async_client_is_created_once_and_reused(monkeypatch):
    import sirchatalot.db as db_module

    client = FakeMongoClient()
    created = []

    def make_client(*args, **kwargs):
        created.append((args, kwargs))
        return client

    monkeypatch.setenv('MONGODB_URI', 'mongodb://example.invalid/')
    monkeypatch.setenv('MONGODB_DATABASE', 'sirchatalot_connection_test')
    monkeypatch.setenv('MONGODB_SERVER_SELECTION_TIMEOUT_MS', '4321')
    monkeypatch.setattr(db_module, 'AsyncMongoClient', make_client)
    db = Database(bucket_factory=lambda d, bucket_name: FakeGridFSBucket(
        d, bucket_name=bucket_name))
    await db.connect()
    first_client = db._client
    await db.connect()
    assert len(created) == 1
    assert db._client is first_client is client
    assert created[0][0] == ('mongodb://example.invalid/',)
    assert created[0][1]['serverSelectionTimeoutMS'] == 4321
    # Wire compression on by default (bandwidth), with pymongo's
    # camelCase level option (snake_case raises ConfigurationError).
    assert created[0][1]['compressors'] == ['zlib']
    assert created[0][1]['zlibCompressionLevel'] == 1
    assert db._mongo_db.name == 'sirchatalot_connection_test'
    await db.close()


async def test_connection_failure_and_recovery(mongo):
    db, client = mongo
    client.ping_ok = False
    assert await db.ping() is False
    client.ping_ok = True
    assert await db.ping() is True
    client.fail_next_ping = True
    with pytest.raises(OperationFailure):
        await db.connect()          # startup check must fail loudly
    assert client.ping_failures >= 2
    await db.connect()              # and recover on the next attempt
    assert db.connected is True


async def test_health_endpoint_checks_mongodb(mongo, monkeypatch):
    db, client = mongo
    server = HealthServer(db)
    assert (await server._handle(None)).status == 200
    client.ping_ok = False
    response = await server._handle(None)
    assert response.status == 503
    assert b'status' in response.body
    assert b'example.invalid' not in response.body
    client.ping_ok = True
    monkeypatch.setenv('SIRCHATALOT_HEALTH_PORT', '0')
    await server.start()
    assert server._site is not None
    await server.stop()
    assert server._site is None


async def test_missing_uri_is_reported_without_secrets(monkeypatch):
    monkeypatch.setenv('MONGODB_URI', '')
    with pytest.raises(MongoConfigurationError, match='MONGODB_URI') as exc:
        await Database().connect()
    assert 'PASSWORD' not in str(exc.value)


async def test_collection_names_are_prefixed_and_configurable():
    client = FakeMongoClient()
    db = Database(uri='mongodb://example.invalid',
                  collection_prefix='tenant_a_', client=client,
                  bucket_factory=lambda d, bucket_name: FakeGridFSBucket(
                      d, bucket_name=bucket_name))
    await db.connect()
    names = set(client.databases['sirchatalot'].docs)
    assert 'tenant_a_rate_events' in names
    assert not any(name in names for name in ('users', 'rate_events', 'fs.files'))
    await db.close()


# ---- user data CRUD ----

async def test_user_profile_roundtrip(mongo):
    db, _ = mongo
    assert await db.get_selected_model(7) is None
    assert await db.get_style(7) is None
    assert await db.get_user_identity(7) == (None, None)
    # brand-new users default to web search OFF until explicitly enabled
    assert await db.get_disabled_tools(7) == {'web_search'}
    await db.set_selected_model(7, 'backup')
    await db.set_style(7, 'Knight')
    await db.set_user_identity(7, 'Alice', 'alice_tg')
    await db.set_disabled_tools(7, {'web_search'})
    assert await db.get_selected_model(7) == 'backup'
    assert await db.get_style(7) == 'Knight'
    assert await db.get_user_identity(7) == ('Alice', 'alice_tg')
    assert await db.get_disabled_tools(7) == {'web_search'}
    await db.set_selected_model(7, None)
    assert await db.get_selected_model(7) is None
    # another user is unaffected
    assert await db.get_user_identity(8) == (None, None)
    await db.set_selected_model(8, 'primary')
    assert await db.get_selected_model(7) is None


async def test_failed_writes_propagate_instead_of_reporting_success(mongo):
    db, _ = mongo
    from pymongo.errors import OperationFailure

    async def fail_write(*args, **kwargs):
        raise OperationFailure('simulated write failure')

    db.collection('users').update_one = fail_write
    with pytest.raises(OperationFailure):
        await db.set_style(7, 'Knight')

    # This path used to default to (True, 0), allowing a user through when the
    # rate event could not be persisted.
    db.collection('rate_events').insert_one = fail_write
    with pytest.raises(OperationFailure):
        await db.rate_check_and_record(7, 3600, 3)


async def test_id_sets_are_persistent(mongo):
    db, _ = mongo
    assert await db.get_id_set('whitelist') == set()
    assert await db.add_to_id_set('whitelist', 42) is True
    assert await db.add_to_id_set('whitelist', 42) is False  # idempotent
    assert await db.get_id_set('whitelist') == {'42'}
    assert await db.get_id_set('banlist') == set()


async def test_meta_roundtrip(mongo):
    db, _ = mongo
    assert await db.get_meta('embeddings_fingerprint') is None
    await db.set_meta('embeddings_fingerprint', 'local:onnx')
    assert await db.get_meta('embeddings_fingerprint') == 'local:onnx'
    await db.set_meta('embeddings_fingerprint', 'openai:m')
    assert await db.get_meta('embeddings_fingerprint') == 'openai:m'


# ---- chat history, memories, stats, rate limits ----

async def test_chat_history_roundtrip_and_isolation(mongo):
    db, _ = mongo
    messages = [{'role': 'system', 'content': 'sys'},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]},
                {'role': 'assistant', 'content': None,
                 'tool_calls': [{'id': 't1', 'type': 'function',
                                 'function': {'name': 'f', 'arguments': '{}'}}]}]
    await db.save_history(1, messages)
    assert await db.get_history(1) == messages
    assert await db.get_history(2) is None
    assert await db.delete_history(2) is False
    assert await db.delete_history(1) is True
    assert await db.get_history(1) is None


async def test_memories_eviction_and_isolation(mongo):
    db, _ = mongo
    for i in range(3):
        await db.add_memory(1, f'fact {i}', max_items=2)
    memories = await db.list_memories(1)
    assert [m['content'] for m in memories] == ['fact 1', 'fact 2']
    assert [m['id'] for m in memories] == [2, 3]
    assert await db.list_memories(2) == []
    assert await db.delete_memory(2, 3) is False
    assert await db.delete_memory(1, 2) is True
    assert [m['content'] for m in await db.list_memories(1)] == ['fact 2']
    assert await db.clear_memories(1) == 1
    assert await db.list_memories(1) == []


async def test_stats_accumulate_per_user(mongo):
    db, _ = mongo
    await db.add_stats(1, messages_sent=1, prompt_tokens=10, cost_usd=0.1)
    await db.add_stats(1, messages_sent=1, completion_tokens=5, cost_usd=0.2)
    stats = await db.get_stats(1)
    assert stats['messages_sent'] == 2
    assert stats['prompt_tokens'] == 10
    assert stats['completion_tokens'] == 5
    assert stats['cost_usd'] == pytest.approx(0.3)
    assert await db.get_stats(2) is None


async def test_rate_limit_records_and_isolates(mongo):
    db, _ = mongo
    cfg = make_config(rate_limit={'window_seconds': 3600, 'general_limit': 2})
    for expected_used in (1, 2):
        allowed, used, limit = await rate_check(cfg, db, 1)
        assert (allowed, used, limit) == (True, expected_used, 2)
    allowed, used, _ = await rate_check(cfg, db, 1)
    assert (allowed, used) == (False, 2)
    allowed, used, _ = await rate_check(cfg, db, 1, record=False)
    assert (allowed, used) == (False, 2)
    assert (await rate_check(cfg, db, 2))[0] is True


async def test_file_registry(mongo):
    db, _ = mongo
    await db.upsert_file('common', 'guide.pdf', 'A guide', True)
    await db.upsert_file('42', 'b.txt', None, False)
    await db.upsert_file('42', 'b.txt', 'summary B', True)  # upsert, no duplicate
    assert [f['filename'] for f in await db.list_files('42')] == ['b.txt']
    assert (await db.list_files('42'))[0]['summary'] == 'summary B'
    assert set(await db.list_file_owners()) == {'common', '42'}
    assert await db.delete_file('7', 'b.txt') is False  # ownership check
    assert await db.delete_file('42', 'b.txt') is True
    assert await db.delete_files('common') == 1


# ---- GridFS ----

async def test_gridfs_upload_download_delete_with_ownership(mongo):
    db, _ = mongo
    assert await db.put_document('42', 'report.pdf', b'%PDF-1.4 data',
                                 content_type='application/pdf') is not None
    assert await db.get_document('42', 'report.pdf') == b'%PDF-1.4 data'
    assert await db.get_document('7', 'report.pdf') is None
    # idempotent: re-running does not create a second copy
    await db.put_document('42', 'report.pdf', b'different bytes')
    assert len([doc async for doc in db._bucket.find({'owner': '42'})]) == 1
    assert await db.get_document('42', 'report.pdf') == b'%PDF-1.4 data'
    assert await db.delete_document('7', 'report.pdf') is False
    assert await db.delete_document('42', 'report.pdf') is True
    assert await db.get_document('42', 'report.pdf') is None


# ---- RAG ----

async def test_embeddings_and_semantic_retrieval_with_vector_search(mongo):
    db, _ = mongo
    rag = rag_for(db, vector_search='on')
    assert await rag.process_text('apple pie recipe', 'u1', 'apples.txt')
    assert await rag.process_text('banana bread recipe', 'u2', 'bananas.txt')
    assert await rag.process_text('apple orchard guide', 'common', 'orchard.txt')
    hits = await rag.semantic_search('apple', user_id='u1', n_results=3)
    assert hits is not None
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)
    assert {h.filename for h in hits} == {'apples.txt', 'orchard.txt'}
    assert all(h.filename != 'bananas.txt' for h in hits)
    # u2 sees its own document and common, but not u1's
    hits2 = await rag.semantic_search('apple', user_id='u2', n_results=5)
    assert 'bananas.txt' in {h.filename for h in hits2}
    assert 'apples.txt' not in {h.filename for h in hits2}
    assert await rag.count() == 3


async def test_cosine_fallback_when_vector_search_unavailable(mongo):
    db, _ = mongo
    rag = rag_for(db)  # auto mode
    assert await rag.process_text('apple pie recipe', 'u1', 'apples.txt')
    db.collection('rag_chunks').vector_search_supported = False
    with pytest.raises(VectorSearchUnavailable):
        await db.vector_search([1.0], ['u1'], 1, 'idx')
    hits = await rag.semantic_search('apple', user_id='u1')
    assert hits and hits[0].filename == 'apples.txt'
    assert rag._vector_search_working is False
    assert cosine_distance([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_distance([1.0, 0.0], [-1.0, 0.0]) == 2.0


async def test_rag_read_remove_and_document_ownership(mongo):
    db, _ = mongo
    rag = rag_for(db)
    await db.put_document('u1', 'secret.txt', b'top secret')
    await rag.process_text('secret document text', 'u1', 'secret.txt')
    page, current, total = await rag.read_file('u1', 'secret.txt', part=1,
                                               part_chars=100)
    assert 'secret' in page and current == 1 and total >= 1
    assert await rag.read_file('u2', 'secret.txt') is None
    assert await rag.user_files('u2') == []
    await rag.remove_file('u2', 'secret.txt')
    assert await rag.read_file('u1', 'secret.txt') is not None
    await rag.remove_file('u1', 'secret.txt')
    assert await rag.read_file('u1', 'secret.txt') is None
    assert await db.get_document('u1', 'secret.txt') is None


async def test_chat_turn_after_migration_uses_mongo_state(mongo):
    '''Existing bot behaviour is unchanged with the MongoDB persistence layer.'''
    from sirchatalot.memory import MemoryStore
    from tests.test_agent import text_result
    from tests.test_chat_manager import make_manager

    db, _ = mongo
    cfg = make_config(memory={'max_items': 3})
    manager, _ = make_manager(db, [text_result('greetings!')], cfg=cfg,
                              files_rag=rag_for(db),
                              memory=MemoryStore(cfg.memory, db))
    outcome = await manager.process_text(1, 'hello')
    assert outcome.text == 'greetings!'
    last = (await db.get_history(1))[-1]
    assert (last['role'], last['content']) == ('assistant', 'greetings!')
    # turns carry a display timestamp for the dashboard chat transcript
    assert last.get('ts')
    assert (await db.get_stats(1))['messages_sent'] == 1
    assert await manager.undo(1) is True
    assert [m for m in (await db.get_history(1)) if m['role'] == 'user'] == []


# ---- migration ----

async def test_migration_is_idempotent_and_keeps_originals(mongo, tmp_path):
    import aiosqlite

    from sirchatalot.migrate_to_mongodb import migrate

    db, _ = mongo
    sqlite_path = tmp_path / 'old.sqlite3'
    async with aiosqlite.connect(sqlite_path) as conn:
        await conn.executescript('''
            CREATE TABLE users (user_id INTEGER PRIMARY KEY, selected_model TEXT);
            CREATE TABLE chat_history (user_id INTEGER PRIMARY KEY,
                                       messages_json TEXT, updated_at TEXT);
            INSERT INTO users VALUES (7, 'backup');
            INSERT INTO chat_history VALUES (7, '[{"role":"user","content":"hi"}]', 'now');
        ''')
        await conn.commit()

    files_dir = tmp_path / 'files'
    (files_dir / '7').mkdir(parents=True)
    (files_dir / '7' / 'a.txt').write_text('apple pie', encoding='utf-8')

    first = await migrate(str(sqlite_path), str(tmp_path / 'no-chroma'),
                          str(files_dir), db=db)
    assert await db.get_selected_model(7) == 'backup'
    assert (await db.get_history(7))[0]['content'] == 'hi'
    assert await db.get_document('7', 'a.txt') == b'apple pie'
    second = await migrate(str(sqlite_path), str(tmp_path / 'no-chroma'),
                           str(files_dir), db=db)
    assert first['sqlite.users'] == second['sqlite.users']
    assert second['gridfs.inserted'] == 0  # nothing uploaded twice
    assert await db.collection('users').count_documents({}) == 1
    assert await db.collection('chat_history').count_documents({}) == 1
    assert len([d async for d in db._bucket.find({'metadata.owner': '7'})]) == 1
    # sources are never touched
    assert sqlite_path.exists()
    assert (files_dir / '7' / 'a.txt').exists()


# ---- bot isolation: secondary bots share ONLY AI model connections ----

@pytest_asyncio.fixture
async def inherited_pair():
    import json

    from sirchatalot.dashboard import load_overrides, save_overrides
    client = FakeMongoClient()
    buckets = lambda d, bucket_name: FakeGridFSBucket(d, bucket_name)
    primary = Database(uri='mongodb://example.invalid/', db_name='primary',
                       client=client, bucket_factory=buckets)
    await primary.connect()
    await primary.collection('training_examples').insert_one(
        {'_id': 'seed1', 'status': 'approved', 'user_text': 'hi',
         'model_reply': 'hello'})
    secondary = Database(uri='mongodb://example.invalid/', db_name='secondary',
                         client=client, bucket_factory=buckets,
                         inherit_db=primary)
    await secondary.connect()
    yield primary, secondary, client
    await secondary.close()
    await primary.close()


async def test_secondary_settings_meta_isolated_except_model_connections(
        inherited_pair):
    primary, secondary, _client = inherited_pair
    await primary.set_setting('persona', {'name': 'Jazmin', 'age': 24})
    await primary.set_setting('behaviour', {'master_prompt': 'HARD RULES'})
    # Prompt/behaviour settings NEVER transfer between bots.
    assert await secondary.get_setting('persona') is None
    assert await secondary.get_setting('behaviour') is None
    await secondary.set_setting('persona', {'name': 'Sharvari'})
    got = await secondary.get_setting('persona')
    assert got == {'name': 'Sharvari'}
    got['name'] = 'mutated'
    assert (await secondary.get_setting('persona'))['name'] == 'Sharvari'
    assert (await primary.get_setting('persona'))['name'] == 'Jazmin'
    # Deleting the secondary's own document does NOT fall back to primary.
    await secondary.delete_setting('persona')
    assert await secondary.get_setting('persona') is None

    # AI model connections ARE shared (InvokeAI image-model meta keys).
    await primary.set_meta('invokeai_server_url', 'http://invoke:9090')
    await primary.set_meta('invokeai_auth_token', 'tok')
    assert await secondary.get_meta('invokeai_server_url') == 'http://invoke:9090'
    assert await secondary.get_meta('invokeai_auth_token') == 'tok'
    # Everything else meta stays per-bot.
    await primary.set_meta('describe_prompt', 'PRIMARY PROMPT')
    assert await secondary.get_meta('describe_prompt') is None
    await primary.set_meta('bot_paused', '1')
    assert await secondary.get_meta('bot_paused') is None
    await primary.set_meta('sched:x', '1')
    assert await secondary.get_meta('sched:x') is None

    # Content collections are never seeded/copied between bots.
    examples = [doc async for doc in
                secondary.collection('training_examples').find({})]
    assert examples == []


async def test_secondary_shares_only_model_connections_via_overrides(
        inherited_pair):
    import json

    from sirchatalot.dashboard import load_overrides, save_overrides
    primary, secondary, _client = inherited_pair
    await primary.set_meta('dashboard_overrides', json.dumps({
        'models': [{'name': 'local', 'model': 'm', 'base_url': 'http://localhost'}],
        'default_model': 'local',
        'chat': {'compact_threshold': 0.5},
        'media_storage': {'bucket': 'media', 'access_key_id': 'ak',
                          'secret_access_key': 'secret'},
        'telegram': {'token': 'PRIMARY_SECRET_TOKEN', 'admin_id': 42},
    }))
    merged = await load_overrides(secondary)
    # Shared: AI model connections only.
    assert merged['models'][0]['name'] == 'local'
    assert merged['default_model'] == 'local'
    # Isolated: chat/media_storage/telegram never propagate.
    assert 'chat' not in merged
    assert 'media_storage' not in merged
    assert 'telegram' not in merged

    # Secondary save writes its FULL own payload (no diff vs primary);
    # model keys are redirected to the primary doc (single source).
    merged['chat'] = {'compact_threshold': 0.8}
    merged['models'] = [{'name': 'local', 'model': 'm2',
                         'base_url': 'http://localhost'}]
    await save_overrides(secondary, merged)
    raw = json.loads(await secondary._read_raw_meta('dashboard_overrides'))
    assert raw == {'chat': {'compact_threshold': 0.8}}
    praw = json.loads(await primary._read_raw_meta('dashboard_overrides'))
    assert praw['models'][0]['model'] == 'm2'

    after = await load_overrides(secondary)
    assert after['models'][0]['model'] == 'm2'
    assert after['chat']['compact_threshold'] == 0.8

    # Later primary chat changes do NOT leak into the secondary.
    await primary.set_meta('dashboard_overrides', json.dumps({
        'models': [{'name': 'local', 'model': 'm2', 'base_url': 'http://localhost'}],
        'chat': {'compact_threshold': 0.9},
    }))
    secondary._meta_cache.pop('dashboard_overrides', None)
    after = await load_overrides(secondary)
    assert after['chat']['compact_threshold'] == 0.8


async def test_secondary_rag_is_isolated_from_primary(inherited_pair):
    primary, secondary, _client = inherited_pair
    rag_primary = rag_for(primary)
    assert await rag_primary.process_text(
        'BTC Construction Partner Plan gives 2% to 3% daily returns.',
        'group:-100', 'plan.txt')
    await primary.put_document('group:-100', 'plan.txt', b'plan bytes')
    rag_secondary = rag_for(secondary)

    # Nothing transfers: the primary's documents are invisible here.
    assert await secondary.list_rag_documents() == []
    assert await secondary.count_chunks() == 0
    assert await secondary.find_chunks(['group:-100']) == []
    assert await secondary.get_document('group:-100', 'plan.txt') is None
    assert await secondary.get_document_id('group:-100', 'plan.txt') is None
    hits = await rag_secondary.semantic_search('BTC plan', user_id='group:-100')
    assert not hits

    # The secondary's own upload is visible only on the secondary.
    assert await rag_secondary.process_text(
        'Secondary own version about BTC.', 'group:-100', 'plan.txt')
    assert [d['filename'] for d in await secondary.list_rag_documents()] == [
        'plan.txt']
    assert await secondary.count_chunks() == 1
    assert [d['filename'] for d in await primary.list_rag_documents()] == [
        'plan.txt']
    assert await primary.count_chunks() == 1

    # Deleting on the secondary never touches the primary's copy.
    assert await rag_secondary.remove_file('group:-100', 'plan.txt')
    assert await secondary.list_rag_documents() == []
    assert [d['filename'] for d in await primary.list_rag_documents()] == [
        'plan.txt']
    assert await primary.count_chunks() == 1


# ---- optional live-cluster test ----

@pytest.mark.skipif(
    os.environ.get('SIRCHATALOT_MONGODB_INTEGRATION') != '1'
    or not os.environ.get('MONGODB_URI'),
    reason='set SIRCHATALOT_MONGODB_INTEGRATION=1 and MONGODB_URI to run')
async def test_real_mongodb_atlas_integration():
    db = Database(db_name=f'sirchatalot_it_{uuid.uuid4().hex[:8]}',
                  collection_prefix='it_')
    await db.connect()
    try:
        assert await db.ping() is True
        await db.set_selected_model(1, 'backup')
        assert await db.get_selected_model(1) == 'backup'
        await db.save_history(1, [{'role': 'user', 'content': 'hello'}])
        assert (await db.get_history(1))[0]['content'] == 'hello'
        await db.add_memory(1, 'fact', 5)
        assert len(await db.list_memories(1)) == 1
        await db.put_document('1', 'a.txt', b'apple pie')
        assert await db.get_document('1', 'a.txt') == b'apple pie'
        assert await db.get_document('2', 'a.txt') is None
        rag = rag_for(db)
        assert await rag.process_text('apple pie', '1', 'a.txt')
        hits = await rag.semantic_search('apple', user_id='1')
        assert hits and hits[0].filename == 'a.txt'
    finally:
        await db._client.drop_database(db.db_name)
        await db.close()
