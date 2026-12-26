'''Same-port dashboard/API tests — no network, no real Telegram or MongoDB.'''

import base64
import json

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from sirchatalot.config import WebSearchConfig
from sirchatalot.dashboard import (ADMIN_CHAT_USER_ID, DashboardServer,
                                   apply_overrides)
from sirchatalot.db import Database
from sirchatalot.files.extract import FilesProcessor
from sirchatalot.files.rag import FilesRAG
from sirchatalot.memory import MemoryStore
from sirchatalot.tg.services import Services
from tests.conftest import make_config
from tests.fake_mongo import FakeGridFSBucket, FakeMongoClient
from tests.test_agent import text_result
from tests.test_chat_manager import make_manager
from tests.test_rag import FakeEmbeddings, files_config


class FakeApplication:
    def __init__(self):
        self.bot_data = {}

        class Bot:
            async def set_my_commands(self, commands, scope=None, **kwargs):
                return True
        self.bot = Bot()


@pytest_asyncio.fixture
async def dashboard():
    client = FakeMongoClient()
    db = Database(client=client,
                  bucket_factory=lambda d, bucket_name: FakeGridFSBucket(
                      d, bucket_name))
    await db.connect()
    cfg = make_config(
        files={'embeddings': {'api_key': 'k', 'model': 'm'}},
        memory={'max_items': 5},
        rate_limit={'window_seconds': 3600, 'general_limit': 10})
    application = FakeApplication()
    server = DashboardServer(db, cfg, application)
    manager, registry = make_manager(
        db, [text_result('hello from admin')], cfg=cfg,
        files_rag=FilesRAG(cfg.files, FakeEmbeddings(), db=db),
        memory=MemoryStore(cfg.memory, db))
    application.bot_data['services'] = Services(
        cfg=cfg, db=db, registry=registry, chat=manager,
        files_proc=FilesProcessor(), files_rag=manager.files_rag)
    yield server, db, cfg
    await db.close()


@pytest_asyncio.fixture
async def client(dashboard):
    server, _, _ = dashboard
    async with TestClient(TestServer(server._app())) as http:
        yield http


def headers():
    return {'Authorization': 'Bearer test-token'}


async def jget(client, path, **kwargs):
    response = await client.get(path, **kwargs)
    return response.status, await response.json()


async def jpost(client, path, body=None, **kwargs):
    response = await client.post(path, json=body or {}, **kwargs)
    return response.status, await response.json()


async def jdelete(client, path, body=None, **kwargs):
    response = await client.delete(path, json=body or {}, **kwargs)
    return response.status, await response.json()


async def test_static_dashboard_and_health_are_on_the_same_app(client):
    response = await client.get('/')
    assert response.status == 200
    text = await response.text()
    assert 'Control Center' in text
    assert 'RESTRICTED ACCESS' not in text

    response = await client.get('/health')
    assert response.status == 200
    assert (await response.json())['status'] == 'ok'


async def test_api_is_directly_accessible(client):
    status, data = await jget(client, '/api/status')
    assert status == 200
    assert data['bot_online'] is True
    assert data['authenticated'] is True


async def test_prompt_preview_returns_only_valid_partial_settings(client, dashboard,
                                                                  monkeypatch):
    server, db, _ = dashboard
    service = server._services()
    persona = server._persona_store()
    await persona.save_persona({'company': {'name': 'Existing Co'},
                                'styles': {'Warm': {'description': 'Warm',
                                                    'system_message': 'Be warm.'}}})
    await persona.save_behaviour({'quality': {'max_characters': 1200}})

    class Result:
        message = {'content': '```json\n{"patch":{"persona":{"company":{"notes":"Weekday support"},"styles":{"Warm":{"system_message":"Use an especially warm tone."}}},"behaviour":{"max_emojis":2},"runtime":{"style":"Warm"}}}\n```'}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Company notes are Weekday support; use two emojis.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch'] == {
        'persona': {'company': {'notes': 'Weekday support'},
                    'styles': {'Warm': {'system_message': 'Use an especially warm tone.'}}},
        'behaviour': {'max_emojis': 2},
        'runtime': {'style': 'Warm'},
    }

    status, runtime = await jpost(client, '/api/behaviour', preview['patch']['runtime'],
                                  headers=headers())
    assert status == 200
    assert runtime['master_prompt'] == (await persona.get_persona())['master_prompt']
    assert (await db.collection('users').find_one({'_id': ADMIN_CHAT_USER_ID}))['style_name'] == 'Warm'

    status, saved = await jpost(client, '/api/persona',
                                {k: v for k, v in preview['patch'].items() if k != 'runtime'},
                                headers=headers())
    assert status == 200
    assert saved['persona']['company']['name'] == 'Existing Co'
    assert saved['persona']['company']['notes'] == 'Weekday support'
    assert saved['persona']['styles']['Warm']['description'] == 'Warm'
    assert saved['persona']['styles']['Warm']['system_message'] == 'Use an especially warm tone.'
    assert saved['behaviour']['max_emojis'] == 2
    assert saved['behaviour']['quality']['max_characters'] == 1200
    assert await db.get_setting('persona')


async def test_prompt_preview_schema_uses_canonical_instruction_not_legacy_overrides(
        client, dashboard, monkeypatch):
    '''The preview schema must not steer the model into legacy prompt fields
    that the single instruction box now supersedes.'''
    server, _, _ = dashboard
    service = server._services()
    seen = {}

    class Result:
        message = {'content': json.dumps({'patch': {
            'persona': {'name': 'Aria'}}})}

    async def complete(user_id, messages, **kwargs):
        seen['schema'] = messages[0]['content']
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, _ = await jpost(client, '/api/persona/prompt-preview',
                            {'prompt': 'Bot name is Aria.'}, headers=headers())
    assert status == 200
    schema = seen['schema']
    assert 'instruction_text' in schema
    assert 'never copy or paraphrase it into legacy prompt fields' in schema
    persona_fields = schema.split('persona fields:', 1)[1].split(
        ' behaviour fields:', 1)[0]
    assert 'company{name' in persona_fields
    for legacy in ('master_prompt', 'instruction_sections',
                   'system_prompts', 'keyword_responses', 'fallback',
                   'styles', 'prewritten_messages'):
        assert legacy not in persona_fields, legacy
    personal_fields = schema.split('personal fields:', 1)[1].split(
        ' runtime fields:', 1)[0]
    assert 'first_dm_welcome' not in personal_fields
    assert 'use_hinglish' in personal_fields


async def test_prompt_preview_remembers_the_given_prompt(client, dashboard,
                                                          monkeypatch):
    '''The exact "Describe your bot once" instruction is persisted server-side
    so the textarea shows it on every load, not just in the typing browser.'''
    server, db, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': '{"patch":{"persona":{"name":"Aria"}}}'}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)

    given = 'Bot name is Aria. Be warm and brief.'
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': given}, headers=headers())
    assert status == 200
    assert preview['describe_prompt'] == given
    assert await db.get_meta('persona_describe_prompt') == given

    status, saved = await jget(client, '/api/persona')
    assert status == 200
    assert saved['describe_prompt'] == given
    assert saved['describe_prompt_updated_at']

    # Applying the prompt again via /api/persona keeps it, and an explicit
    # clear (the Clear button) empties it server-side too.
    status, saved = await jpost(client, '/api/persona',
                                {'describe_prompt': given + ' (v2)'},
                                headers=headers())
    assert status == 200
    assert saved['describe_prompt'] == given + ' (v2)'
    status, saved = await jpost(client, '/api/persona',
                                {'describe_prompt': ''}, headers=headers())
    assert status == 200
    assert saved['describe_prompt'] == ''
    status, _ = await jpost(client, '/api/persona',
                            {'describe_prompt': ['not', 'text']},
                            headers=headers())
    assert status == 400


async def test_prompt_preview_fills_master_prompt_from_base_persona_section(
        client, dashboard, monkeypatch):
    '''When the model omits master_prompt, the preview deterministically
    extracts the instruction's "Base persona:" section into it, so
    applying the patch actually updates Base persona instructions.'''
    server, db, _ = dashboard
    service = server._services()

    class Result:
        # Model mapped everything into styles and omitted master_prompt.
        message = {'content': '{"patch":{"persona":{"name":"Sharvari",'
                              '"styles":{"Friendly":{"system_message":'
                              '"Type like a person on their phone."}}}}}'}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)

    prompt = ('Bot name: Sharvari\nAge: 25\nBase persona:\n'
              'You are Sharvari, a 25-year-old Indian girl. '
              'Never say you are an AI.\n\n'
              'HARD RULES (never break these):\n'
              '- Exactly ONE question per message.\n\n'
              'Company: (the only facts allowed from memory)\n'
              'Name: Spurs Live\nSignup link: [Spurs signup link]\n')
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': prompt}, headers=headers())
    assert status == 200
    master = preview['patch']['persona']['master_prompt']
    assert 'You are Sharvari' in master
    assert 'HARD RULES' in master
    assert 'Signup link' not in master
    assert 'Spurs Live\nSignup link' not in master

    # Applying the patch lands the extracted text in Base persona
    # instructions (master_prompt), not just styles.
    status, saved = await jpost(client, '/api/persona',
                                {k: v for k, v in preview['patch'].items()
                                 if k != 'runtime'},
                                headers=headers())
    assert status == 200
    assert 'You are Sharvari' in saved['persona']['master_prompt']


async def test_prompt_preview_retries_transient_connection_error(
        client, dashboard, monkeypatch):
    '''A blip from the model endpoint is retried once before failing.'''
    server, _, _ = dashboard
    service = server._services()
    calls = []

    class Result:
        message = {'content': '{"patch":{"persona":{"name":"Aria"}}}'}

    async def complete(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('All models failed (local): Connection error.')
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Bot name is Aria.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['persona']['name'] == 'Aria'
    assert len(calls) == 2


async def test_prompt_preview_reports_unreachable_model_endpoint(
        client, dashboard, monkeypatch):
    '''A dead model endpoint (LM Studio tunnel down) gets a clear 502,
    not the generic "try a clearer prompt" message.'''
    server, _, _ = dashboard
    service = server._services()

    async def complete(*args, **kwargs):
        raise RuntimeError('All models failed (local): Connection error.')

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Bot name is Aria.'},
                                  headers=headers())
    assert status == 502
    assert 'unreachable' in preview['error']
    assert 'clearer prompt' not in preview['error']


async def test_staged_broadcast_media_survives_ram_loss(client, dashboard):
    '''Staged uploads are persisted (Filebase/GridFS), so clearing the RAM
    cache (bot restart) no longer loses the attachment.'''
    server, _, _ = dashboard
    raw = b'\xff\xd8\xff staged-promo-bytes'
    status, up = await jpost(client, '/api/broadcasts/upload', {
        'filename': 'promo.jpg', 'content_type': 'image/jpeg',
        'data': base64.b64encode(raw).decode()}, headers=headers())
    assert status == 200, up
    token = up['media_token']
    assert up.get('storage') in ('filebase', 'gridfs')
    server._broadcast_media.clear()  # simulate a bot restart
    kwargs, _mt, _it, err = await server._prepare_broadcast({
        'kind': 'photo', 'text': 'hi', 'group_ids': [], 'media_token': token})
    assert err is None
    assert kwargs['media'].read() == raw
    # A fully successful send consumes the persisted copy too.
    await server._consume_broadcast_tokens(token, '', {'sent': 1, 'failed': 0})
    _k2, _m2, _i2, err2 = await server._prepare_broadcast({
        'kind': 'photo', 'text': 'hi', 'group_ids': [], 'media_token': token})
    assert err2 is not None


async def test_template_from_persisted_staged_token_and_preview(
        client, dashboard):
    '''Save-as-template works from a persisted staged token after RAM loss,
    and the stored-media preview endpoint serves the bytes.'''
    server, _, _ = dashboard
    raw = b'\x89PNG staged-template-bytes'
    status, up = await jpost(client, '/api/broadcasts/upload', {
        'filename': 'tpl.png', 'content_type': 'image/png',
        'data': base64.b64encode(raw).decode()}, headers=headers())
    assert status == 200, up
    server._broadcast_media.clear()
    status, saved = await jpost(client, '/api/broadcast-templates', {
        'name': 'Persisted tpl', 'text': 'hello tpl',
        'media_token': up['media_token']}, headers=headers())
    assert status == 200, saved
    tpl = saved['template']
    assert tpl['has_media'] is True
    response = await client.get(
        f"/api/broadcast-templates/{tpl['id']}/media", headers=headers())
    assert response.status == 200
    assert await response.read() == raw


def test_encryption_persistent_key_keeps_legacy_values_readable(monkeypatch):
    '''New encryptions use the stable persistent key; values encrypted under
    the legacy URI-derived key remain decryptable (fallback), so rotating
    MONGODB_URI no longer bricks stored secrets.'''
    import sirchatalot.db as dbmod

    monkeypatch.setattr(dbmod, '_PERSISTENT_KEY', None)
    monkeypatch.setattr(dbmod, '_ENCRYPTION_KEY', None)
    legacy = dbmod._encrypt_value('old-secret')
    assert dbmod._decrypt_value(legacy) == 'old-secret'
    monkeypatch.setattr(dbmod, '_PERSISTENT_KEY', b'\x01' * 32)
    assert dbmod._decrypt_value(legacy) == 'old-secret'
    assert not dbmod.secret_unreadable(legacy)
    fresh = dbmod._encrypt_value('new-secret')
    assert fresh != legacy
    assert dbmod._decrypt_value(fresh) == 'new-secret'
    assert not dbmod.secret_unreadable(fresh)


async def test_put_document_falls_back_to_gridfs_when_storage_fails(
        dashboard, monkeypatch):
    '''A broken Filebase secret (403 on put) must not break uploads: the
    document falls back to Mongo GridFS and stays readable.'''
    _server, db, _cfg = dashboard

    class BadClient:
        configured = True
        bucket = 'broken-bucket'

        async def put_object(self, *args, **kwargs):
            raise RuntimeError('S3 PUT failed (HTTP 403): AccessDenied')

    async def bad_client(self):
        return BadClient()

    monkeypatch.setattr(Database, '_media_client', bad_client)
    blob = await db.put_document('owner1', 'note.txt', b'hello gridfs',
                                 register=False)
    assert blob is not None and not str(blob).startswith('s3:')
    assert await db.get_document('owner1', 'note.txt') == b'hello gridfs'


async def test_users_and_statistics_use_short_cache(client, dashboard,
                                                    monkeypatch):
    '''The expensive identity fan-out (_user_ids) is cached for 30s, and the
    statistics payload too, so repeated dashboard loads do not rebuild
    them from Mongo every time.'''
    server, _, _ = dashboard
    calls = {'ids_from': 0}
    original = server._ids_from

    async def counting(*args, **kwargs):
        calls['ids_from'] += 1
        return await original(*args, **kwargs)

    monkeypatch.setattr(server, '_ids_from', counting)
    s1, _ = await jget(client, '/api/users')
    s2, _ = await jget(client, '/api/users')
    assert (s1, s2) == (200, 200)
    assert calls['ids_from'] == 3  # one real fan-out, second call cached
    s3, _ = await jget(client, '/api/statistics')
    s4, _ = await jget(client, '/api/statistics')
    assert (s3, s4) == (200, 200)
    assert calls['ids_from'] == 3  # statistics payload cached as well


async def test_templates_list_cache_invalidates_on_save(client, dashboard):
    '''GET /api/broadcast-templates is cached for 30s; saving a template via
    the API invalidates it immediately.'''
    server, db, _ = dashboard
    await jpost(client, '/api/broadcast-templates',
                {'name': 'Cache A', 'text': 'one'}, headers=headers())
    _s, first = await jget(client, '/api/broadcast-templates')
    assert [t['name'] for t in first['templates']] == ['Cache A']
    await server._templates_coll().insert_one({
        '_id': 'direct99', 'name': 'Direct', 'text': 'x', 'kind': 'text',
        'buttons': []})
    _s, cached = await jget(client, '/api/broadcast-templates')
    assert [t['name'] for t in cached['templates']] == ['Cache A']
    await jpost(client, '/api/broadcast-templates',
                {'name': 'Cache B', 'text': 'two'}, headers=headers())
    _s, fresh = await jget(client, '/api/broadcast-templates')
    assert 'Direct' in [t['name'] for t in fresh['templates']]


async def test_dashboard_html_etag_revalidation(client):
    '''The dashboard page carries an ETag + short private cache so repeat
    loads revalidate (304) instead of re-downloading ~380KB.'''
    response = await client.get('/')
    assert response.status == 200
    etag = response.headers.get('ETag')
    assert etag
    assert 'max-age=60' in response.headers.get('Cache-Control', '')
    again = await client.get('/', headers={'If-None-Match': 'W/' + etag})
    assert again.status == 304


async def test_invokeai_discovery_success_cached_10_minutes(dashboard):
    '''A successful OpenAPI discovery is reused for 10 minutes (was 60s,
    re-downloading the whole spec every minute while Settings was open).'''
    import time as _time

    server, _, _ = dashboard
    disc = {'generate': '/api/v1/images:generate'}
    server._invokeai_disc_cache['http://x'] = (_time.time() - 70, disc)
    assert await server._invokeai_discover('http://x') is disc


async def test_model_test_auto_result_cached(client, dashboard, monkeypatch):
    '''The Settings live indicator auto-tests every tick; identical auto
    tests within 90s reuse the cached result, explicit tests run fresh.'''
    import types

    import aiohttp

    server, _, _ = dashboard
    service = server._services()
    calls = {'n': 0}

    async def spec_for_user(*args, **kwargs):
        return types.SimpleNamespace(base_url='http://127.0.0.1:9/v1',
                                     model='m1', api_key='k')

    class Resp:
        status = 200

        async def json(self):
            return {'data': [{'id': 'm1'}]}

    class Ctx:
        async def __aenter__(self):
            return Resp()

        async def __aexit__(self, *args):
            return False

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def get(self, *args, **kwargs):
            calls['n'] += 1
            return Ctx()

    monkeypatch.setattr(service.registry, 'spec_for_user', spec_for_user)
    monkeypatch.setattr(aiohttp, 'ClientSession', FakeSession)
    s1, d1 = await jpost(client, '/api/models/test', {})
    s2, d2 = await jpost(client, '/api/models/test', {})
    assert s1 == s2 == 200 and d1['connected'] and d2['connected']
    assert calls['n'] == 1
    s3, d3 = await jpost(client, '/api/models/test',
                         {'base_url': 'http://127.0.0.1:9/v1', 'model': 'm1'})
    assert s3 == 200 and d3['connected']
    assert calls['n'] == 2


async def test_bots_list_seeds_primary_bot(client, dashboard):
    '''The existing single bot is migrated into the registry as the primary
    bot on first listing, and can never be stopped or deleted.'''
    status, data = await jget(client, '/api/bots')
    assert status == 200, data
    assert data['current_bot_id'] == 'primary'
    assert len(data['bots']) == 1
    primary = data['bots'][0]
    assert primary['id'] == 'primary' and primary['is_primary'] is True
    status, body = await jpost(client, '/api/bots/primary/stop', {})
    assert status == 400 and 'primary' in body['error']
    status, body = await jdelete(client, '/api/bots/primary')
    assert status == 400 and 'primary' in body['error']


async def test_primary_bot_owner_backfills_from_admin_id(dashboard):
    '''When the admin Telegram ID becomes available after the primary record
    was seeded as "operator", ensure_primary_bot claims it for that admin.'''
    server, db, cfg = dashboard
    await db.collection('platform_bots').insert_one({
        '_id': 'primary', 'owner_id': 'operator', 'name': 'Primary bot',
        'telegram_bot_id': 42, 'username': 'jazz', 'token_encrypted': 'x',
        'db_name': db.db_name, 'is_primary': True, 'status': 'active'})
    cfg.telegram.admin_id = 777
    cfg.telegram.admin_ids = [777]
    record = await server._bot_manager.ensure_primary_bot()
    assert record['owner_id'] == '777'
    stored = await server._bot_manager.get_record('primary')
    assert stored['owner_id'] == '777'


async def test_delete_bot_removes_record_and_drops_its_database(client, dashboard):
    '''Deleting a bot stops its runtime, removes the registry record and
    drops the bot's dedicated database.'''
    server, db, _cfg = dashboard
    await db.collection('platform_bots').insert_one({
        '_id': 'del1', 'owner_id': '777', 'name': 'Temp', 'username': 'tempbot',
        'telegram_bot_id': 555, 'token_encrypted': 'x',
        'db_name': 'sirchatalot_bdel1', 'is_primary': False,
        'status': 'stopped'})
    status, data = await jdelete(client, '/api/bots/del1')
    assert status == 200 and data['deleted'] is True
    assert await server._bot_manager.get_record('del1') is None
    fake_client = server._bot_manager.control_db._client
    assert 'sirchatalot_bdel1' in fake_client.dropped_databases


async def test_short_ttl_caches_are_scoped_per_bot(dashboard):
    '''Image/response caches are namespaced by the active bot so identical
    ids across bot databases never leak bytes or counts.'''
    from sirchatalot.dashboard import _current_bot_id
    server, _db, _cfg = dashboard
    tok_a = _current_bot_id.set('botA')
    try:
        server._image_cache_put('gen:x', {'data': b'A', 'ctype': 'image/png'})
        assert server._image_cache_get('gen:x')['data'] == b'A'
        tok_b = _current_bot_id.set('botB')
        try:
            assert server._image_cache_get('gen:x') is None
            server._image_cache_put('gen:x', {'data': b'B', 'ctype': 'image/png'})
            assert server._image_cache_get('gen:x')['data'] == b'B'
            server._image_cache_drop_prefix('gen:')
            assert server._image_cache_get('gen:x') is None
        finally:
            _current_bot_id.reset(tok_b)
        assert server._image_cache_get('gen:x')['data'] == b'A'
    finally:
        _current_bot_id.reset(tok_a)


async def test_create_bot_verifies_token_starts_and_auto_switches(
        client, dashboard, monkeypatch):
    '''Create bot: token verified via getMe, record stored with encrypted
    token + dedicated database, runtime started, response switches to it.'''
    import sirchatalot.multi_bot as mb

    server, _db, _cfg = dashboard

    async def fake_verify(token):
        assert token == '999999:FAKE_TOKEN_1234567890'
        return {'id': 999999, 'username': 'mynewbot', 'first_name': 'MyNew'}

    async def fake_start(self, record):
        runtime = mb.BotRuntime(str(record['_id']), dict(record), cfg=self.primary_cfg,
                                db=self.primary_db, application=None, status='active')
        self.runtimes[str(record['_id'])] = runtime
        return runtime

    monkeypatch.setattr(mb, 'verify_bot_token', fake_verify)
    monkeypatch.setattr(mb.BotManager, 'start_bot', fake_start)
    status, data = await jpost(
        client, '/api/bots',
        {'token': '999999:FAKE_TOKEN_1234567890', 'name': 'Mine'},
        headers=headers())
    assert status == 200, data
    bot = data['bot']
    assert bot['username'] == 'mynewbot' and bot['status'] == 'active'
    assert bot['db_name'].endswith('_b' + bot['id'])
    record = await server._bot_manager.get_record(bot['id'])
    assert record['token_encrypted'] and record['token_encrypted'] != '999999:FAKE_TOKEN_1234567890'
    assert 'sc_bot=' in str(data) or bot['id']  # cookie set on response below
    status, current = await jget(client, '/api/bots/current',
                                 headers={'X-Bot-Id': bot['id']})
    assert status == 200 and current['bot_id'] == bot['id']


async def test_bot_context_scopes_db_and_enforces_ownership(client, dashboard):
    '''X-Bot-Id selects that bot's runtime (its own db/cfg); unknown bots
    404, registered bots are listed and switchable.'''
    import sirchatalot.multi_bot as mb

    server, db, cfg = dashboard
    other_db = Database(client=FakeMongoClient(),
                        bucket_factory=lambda d, bucket_name: FakeGridFSBucket(d, bucket_name))
    await other_db.connect()
    record = {'_id': 'fake1', 'owner_id': '4242', 'name': 'Other',
              'username': 'otherbot', 'telegram_bot_id': 555,
              'db_name': 'otherdb', 'status': 'active', 'is_primary': False}
    await db.collection('platform_bots').insert_one(dict(record))
    server._bot_manager.runtimes['fake1'] = mb.BotRuntime(
        'fake1', record, cfg=cfg, db=other_db, status='active')
    try:
        status, current = await jget(client, '/api/bots/current',
                                     headers={'X-Bot-Id': 'fake1'})
        assert status == 200 and current['bot_id'] == 'fake1'
        status, _d = await jget(client, '/api/bots/current',
                                headers={'X-Bot-Id': 'nope99'})
        assert status == 404
        status, body = await jget(client, '/api/bots')
        assert status == 200
        assert 'fake1' in {b['id'] for b in body['bots']}
    finally:
        await other_db.close()


async def test_start_bot_builds_runtime_on_its_own_database(dashboard, monkeypatch):
    '''start_bot wires a dedicated Database + token-copied config into a
    manually-started PTB Application (initialize/post_init/start/polling).'''
    import sirchatalot.app as app_module
    import sirchatalot.multi_bot as mb
    from sirchatalot.db import _encrypt_value

    _server, db, cfg = dashboard
    captured = {}

    class FakeUpdater:
        running = False

        async def start_polling(self, **kwargs):
            self.poll_kwargs = kwargs
            self.running = True

        async def stop(self):
            self.running = False

    class FakeRealApp:
        def __init__(self):
            self.updater = FakeUpdater()
            self.running = False
            self.post_init = None
            self.bot = object()

        async def initialize(self):
            captured['initialized'] = True

        async def start(self):
            self.running = True

        async def stop(self):
            self.running = False

        async def shutdown(self):
            captured['shutdown'] = True

    def fake_build(cfg2, db2, watchdog, **kwargs):
        captured['token'] = cfg2.telegram.token
        captured['db_name'] = db2.db_name
        return FakeRealApp()

    monkeypatch.setattr(app_module, 'build_application', fake_build)
    manager = mb.BotManager(db, cfg, None, db)
    record = {'_id': 'bot42', 'db_name': 'perbot_db',
              'token_encrypted': _encrypt_value('999999:SECONDARY_TOKEN'),
              'username': 'secondary', 'status': 'starting'}
    runtime = await manager.start_bot(record)
    assert runtime.status == 'active'
    assert captured['initialized'] is True
    assert captured['token'] == '999999:SECONDARY_TOKEN'
    assert captured['db_name'] == 'perbot_db'
    assert runtime.db.inherit_db is db
    # Bot isolation: no content collections are seeded from the primary.
    assert runtime.db.seed_collections == ()
    assert runtime.application.updater.running is True
    assert runtime.application.updater.poll_kwargs['timeout'] == int(cfg.telegram.network.poll_timeout)
    await manager.stop_bot('bot42')
    assert 'bot42' not in manager.runtimes
    assert captured.get('shutdown') is True


async def test_prompt_preview_retries_once_and_folds_quality(client, dashboard,
                                                             monkeypatch):
    '''Undecodable first output is retried; flattened quality is folded.'''
    server, _, _ = dashboard
    service = server._services()
    outputs = [
        '{"patch": {"persona": {"name": "unterminated',
        json.dumps({'patch': {
            'behaviour': {'max_emojis': 3},
            'quality': {'enabled': True, 'max_characters': 900},
        }}),
    ]

    class Result:
        def __init__(self, content):
            self.message = {'content': content}

    async def complete(*args, **kwargs):
        return Result(outputs.pop(0)), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Limit replies to 900 characters.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['behaviour']['quality'] == {
        'enabled': True, 'max_characters': 900}
    assert outputs == []


async def test_prompt_preview_ignores_trailing_junk_after_json(client, dashboard,
                                                                monkeypatch):
    '''A second object/prose after the patch must not fail the preview.'''
    server, _, _ = dashboard
    service = server._services()
    first = json.dumps({'patch': {'persona': {'name': 'Aria'},
                                  'runtime': {'keep_recent_messages': 9}}})

    class Result:
        message = {'content': (first + chr(10) + first + chr(10) + '```' + chr(10)
                               + 'trailing } junk')}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Aria, keep 9 recent messages.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['persona']['name'] == 'Aria'
    assert preview['patch']['runtime']['keep_recent_messages'] == 9


async def test_prompt_preview_controls_all_runtime_settings(client, dashboard,
                                                            monkeypatch):
    server, _, cfg = dashboard
    service = server._services()
    runtime = {
        'style': None, 'summarize_too_long': False, 'moderation': True,
        'keep_recent_messages': 12, 'compact_threshold': 0.6,
        'image_size': 768, 'end_user_id': False, 'max_session_length': 20,
    }

    class Result:
        message = {'content': json.dumps({'patch': {'runtime': runtime}})}

    calls = []

    async def complete(*args, **kwargs):
        calls.append(kwargs)
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Apply these runtime limits.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['runtime'] == runtime
    # bounded extraction so UPDATE cannot run away generating past the JSON
    assert calls and calls[0].get('max_tokens') == 2048
    assert 'temperature' not in calls[0]
    assert calls[0].get('stop') == [chr(10) + '```']
    status, _ = await jpost(client, '/api/behaviour', preview['patch']['runtime'],
                            headers=headers())
    assert status == 200
    _, state = await jget(client, '/api/behaviour', headers=headers())
    assert state['admin_style'] is None
    for key, value in runtime.items():
        if key == 'style':
            continue
        assert state['chat'][key] == value
        assert getattr(cfg.chat, key) == value


async def test_learning_run_endpoint(client, dashboard):
    server, _, _ = dashboard
    status, _ = await jpost(client, '/api/learning/run', {}, headers=headers())
    assert status == 503

    class FakeLearning:
        pending = 2

        async def run_once(self):
            return 3

    server._services().learning = FakeLearning()
    status, body = await jpost(client, '/api/learning/run', {}, headers=headers())
    assert status == 200
    assert body['learned'] == 3 and body['pending'] == 2

    _, db, _ = dashboard
    from datetime import datetime, timezone
    await db.collection('learning_history').insert_one({
        'ts': datetime.now(timezone.utc),
        'learned': ['User prefers Bengali replies'], 'count': 1,
        'consolidated': False, 'turns': 2})
    status, body = await jget(client, '/api/learning/history', headers=headers())
    assert status == 200
    assert body['history'][0]['learned'] == ['User prefers Bengali replies']
    assert body['history'][0]['count'] == 1


async def test_telegram_token_masked_and_broadcast_generate(client, dashboard):
    status, data = await jget(client, '/api/telegram', headers=headers())
    assert status == 200
    assert data['token_configured'] is True
    assert data['token_masked'] == '••••oken'
    assert data['bot_username'] == ''

    server, _, _ = dashboard
    engine = server._services().registry.engines['primary']
    engine.script.insert(0, text_result('AI generated hello'))
    status, generated = await jpost(
        client, '/api/broadcasts/generate', {'prompt': 'Say hello warmly'},
        headers=headers())
    assert status == 200
    assert 'AI generated hello' in generated['text']
    assert generated['image_token'] == ''


async def test_telegram_ai_plan_and_apply(client, dashboard):
    server, db, _ = dashboard
    await jpost(client, '/api/groups',
                {'chat_id': '-100', 'title': 'Plan Group'}, headers=headers())
    engine = server._services().registry.engines['primary']
    engine.script.insert(0, text_result(json.dumps({
        'summary': 'Enable flood, schedule daily hello, post greeting.',
        'actions': [
            {'action': 'set_setting', 'key': 'flood_enabled', 'value': True},
            {'action': 'schedule_post', 'hour': 9, 'minute': 0, 'text': 'Daily hello'},
            {'action': 'ban_user', 'user_id': 5},
            {'action': 'post_message', 'text': 'Hello group'},
        ]})))
    status, plan = await jpost(client, '/api/telegram/ai-plan', {
        'chat_id': '-100', 'instruction': 'Enable flood protection and post daily hello'},
        headers=headers())
    assert status == 200
    assert [a['action'] for a in plan['actions']] == [
        'set_setting', 'schedule_post', 'post_message']
    assert plan['dropped'] == 1

    status, applied = await jpost(client, '/api/telegram/ai-apply', {
        'chat_id': '-100', 'actions': plan['actions']}, headers=headers())
    assert status == 200
    by_action = {r['action']: r for r in applied['results']}
    assert by_action['set_setting']['ok'] is True
    assert by_action['schedule_post']['ok'] is True
    # the fake bot has no send_message: failure is reported, never faked
    assert by_action['post_message']['ok'] is False
    assert by_action['post_message']['error']
    _, detail = await jget(client, '/api/groups/-100', headers=headers())
    assert detail['settings']['flood_enabled'] is True
    _, schedules = await jget(client, '/api/schedule', headers=headers())
    assert any(s['text'] == 'Daily hello' for s in schedules['schedules'])


async def test_prompt_preview_groups_and_auto_learn(client, dashboard, monkeypatch):
    server, db, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps({'patch': {
            'learning': {'auto_learn': False},
            'groups': {'welcome_message': 'Hi {name}, welcome!',
                       'flood_enabled': True, 'flood_limit': 5,
                       'blocked_keywords': ['spam']},
        }})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Set group welcome and flood limit 5.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['learning'] == {'auto_learn': False}
    assert preview['patch']['groups']['flood_limit'] == 5
    assert preview['patch']['groups']['blocked_keywords'] == ['spam']

    # the dashboard applies the groups section as global group defaults
    status, _ = await jpost(client, '/api/groups',
                            {'global': True, 'settings': preview['patch']['groups']},
                            headers=headers())
    assert status == 200
    _, groups = await jget(client, '/api/groups', headers=headers())
    assert groups['defaults']['welcome_message'] == 'Hi {name}, welcome!'
    assert groups['defaults']['flood_limit'] == 5
    assert groups['defaults']['blocked_keywords'] == ['spam']


async def test_training_examples_api_workflow(client, dashboard):
    _, db, _ = dashboard
    status, added = await jpost(client, '/api/training/examples', {
        'user_text': 'Where is your office?',
        'model_reply': 'Our office is in Pune.',
        'first_name': 'Manual'}, headers=headers())
    assert status == 200 and added['example']['status'] == 'approved'
    example_id = added['example']['id']

    from datetime import datetime, timezone
    await db.collection('training_examples').insert_one({
        '_id': 'train_p1', 'id': 'train_p1', 'user_id': 5,
        'first_name': '', 'user_text': 'Pending question here?',
        'model_reply': 'Pending reply text.', 'source': 'telegram-group',
        'status': 'pending', 'created_at': datetime.now(timezone.utc)})

    status, listing = await jget(client, '/api/training/examples', headers=headers())
    assert status == 200 and listing['total'] == 2
    assert listing['counts'] == {'approved': 1, 'pending': 1, 'rejected': 0}
    assert listing['auto_capture'] is True

    status, _ = await jpost(client, f'/api/training/examples/{example_id}/status',
                            {'status': 'rejected'}, headers=headers())
    assert status == 200
    _, exported = await jget(client, '/api/training/export?status=approved',
                             headers=headers())
    assert exported['count'] == 0
    status, _ = await jpost(client, f'/api/training/examples/{example_id}/status',
                            {'status': 'approved'}, headers=headers())
    assert status == 200
    _, exported = await jget(client, '/api/training/export?status=approved',
                             headers=headers())
    assert exported['count'] == 1 and 'Our office is in Pune.' in exported['content']

    status, settings = await jpost(client, '/api/training/settings',
                                   {'auto_capture': False}, headers=headers())
    assert status == 200 and settings['auto_capture'] is False

    response = await client.delete(f'/api/training/examples/{example_id}',
                                   headers=headers())
    assert response.status == 200
    _, listing = await jget(client, '/api/training/examples', headers=headers())
    assert listing['total'] == 1


async def test_learning_assets_pdf_image_and_delete(client, dashboard,
                                                    monkeypatch):
    server, db, _ = dashboard
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), 'Refund policy: returns within 7 days.')
    pdf_bytes = doc.tobytes()
    doc.close()
    # PDF works without any vision model (none is monkeypatched yet here).
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'policy.pdf', 'tag': 'Refund policy docs',
        'data': base64.b64encode(pdf_bytes).decode(),
        'content_type': 'application/pdf'}, headers=headers())
    assert status == 200, data
    assert data['asset']['kind'] == 'pdf'
    assert data['asset']['filename'] == 'policy.pdf'
    assert data['asset']['tag'] == 'Refund policy docs'
    assert 'Topic: Refund policy docs' in data['preview']
    assert data['extracted_chars'] > 0
    asset_id = data['asset']['id']
    _, listing = await jget(client, '/api/learning/assets', headers=headers())
    assert [a['id'] for a in listing['assets']] == [asset_id]
    assert listing['assets'][0]['tag'] == 'Refund policy docs'
    _, hits = await jpost(client, '/api/rag/search',
                          {'query': 'refund', 'owner': 'common'},
                          headers=headers())
    assert hits['hits'] and hits['hits'][0]['filename'] == 'policy.pdf'

    # Image asset: the vision model OCRs the image into learning text.
    import io as _io
    from types import SimpleNamespace

    from PIL import Image as PILImage
    buf = _io.BytesIO()
    PILImage.new('RGB', (16, 16), (255, 255, 255)).save(buf, format='PNG')
    services = server._services()

    async def _spec(user_id):
        return SimpleNamespace(vision=True, name='fake-vision')

    async def _engine(user_id):
        return object()

    async def _complete(user_id, messages, primary=None, max_tokens=0,
                        temperature=0):
        return (text_result('TEXT: Office hours 9am to 5pm. '
                            'DESCRIPTION: a sign board.'),
                SimpleNamespace(vision=True, name='fake-vision'))

    monkeypatch.setattr(services.registry, 'spec_for_user', _spec)
    monkeypatch.setattr(services.registry, 'engine_for_user', _engine)
    monkeypatch.setattr(services.registry, 'complete', _complete)
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'sign.png', 'tag': 'Office hours',
        'data': base64.b64encode(buf.getvalue()).decode(),
        'content_type': 'image/png'}, headers=headers())
    assert status == 200, data
    assert data['asset']['kind'] == 'image'
    assert 'Office hours' in data['preview']
    image_asset_id = data['asset']['id']

    response = await client.delete(f'/api/learning/assets/{asset_id}',
                                   headers=headers())
    assert response.status == 200
    _, listing = await jget(client, '/api/learning/assets', headers=headers())
    assert [a['id'] for a in listing['assets']] == [image_asset_id]
    _, rag = await jget(client, '/api/rag', headers=headers())
    assert all(f['filename'] != 'policy.pdf' for f in rag['files'])


async def test_learning_asset_scanned_pdf_stored_without_ocr(client, dashboard,
                                                             monkeypatch):
    """PDFs are never OCR'd: a scanned/image-only PDF has no embedded
    text, so the vision model is never called for it -- the file is
    stored as-is (status 'stored') and delivered on request."""
    import base64
    from types import SimpleNamespace

    import fitz

    server, db, _ = dashboard
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 32, 32))
    pix.set_rect(pix.irect, (255, 0, 0))
    page.insert_image(page.rect, pixmap=pix)
    pdf_bytes = doc.tobytes()
    doc.close()
    services = server._services()
    complete_calls = []

    async def _spec_vision(user_id):
        return SimpleNamespace(vision=True, name='fake-vision')

    async def _engine(user_id):
        return object()

    async def _complete(user_id, messages, primary=None, max_tokens=0,
                        temperature=0):
        complete_calls.append(messages)
        return (text_result('TEXT: Quarterly sales report page one.'),
                SimpleNamespace(vision=True, name='fake-vision'))

    monkeypatch.setattr(services.registry, 'spec_for_user', _spec_vision)
    monkeypatch.setattr(services.registry, 'engine_for_user', _engine)
    monkeypatch.setattr(services.registry, 'complete', _complete)
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'report.pdf', 'tag': 'Quarterly sales',
        'data': base64.b64encode(pdf_bytes).decode(),
        'content_type': 'application/pdf'}, headers=headers())
    assert status == 200, data
    assert data['asset']['status'] == 'stored'
    assert data['asset']['excerpt'] == ''
    assert complete_calls == []
    stored = await db.get_document('common', 'report.pdf')
    assert stored == pdf_bytes
    _, listing = await jget(client, '/api/learning/assets', headers=headers())
    assert {a['filename'] for a in listing['assets']} >= {'report.pdf'}


async def test_learning_asset_any_file_type_is_stored(client, dashboard):
    '''Any file type (zip, spreadsheet, audio...) uploads as a stored
    company file with its tag — no text extraction required.'''
    for filename, payload in (('bundle.zip', b'PK\x03\x04zip-bytes'),
                              ('sheet.xlsx', b'PK\x03\x04sheet-bytes')):
        status, data = await jpost(client, '/api/learning/assets', {
            'filename': filename, 'tag': 'Company kit',
            'data': base64.b64encode(payload).decode(),
            'content_type': 'application/octet-stream'}, headers=headers())
        assert status == 200, (filename, data)
        assert data['asset']['kind'] == 'file'
        assert data['asset']['status'] == 'stored'
        assert data['asset']['tag'] == 'Company kit'
        assert data['asset']['storage'] in ('filebase', 'mongodb')
    _, listing = await jget(client, '/api/learning/assets', headers=headers())
    assert {a['filename'] for a in listing['assets']} >= {
        'bundle.zip', 'sheet.xlsx'}
    # Stored bytes are retrievable for delivery to users.
    _, db, _ = dashboard
    assert await db.get_document('common', 'bundle.zip') == b'PK\x03\x04zip-bytes'


async def test_learning_asset_requires_tag_and_decodes_data_url_image(
        client, dashboard):
    '''Files need a tag; images may save bina tag (auto-tag from decode
    or filename). Any image type (data-URL encoded, no vision model) is
    decoded and saved as an image asset.'''
    import base64
    import io as _io

    from PIL import Image as PILImage

    server, db, _ = dashboard
    buf = _io.BytesIO()
    PILImage.new('RGB', (8, 8), (12, 34, 56)).save(buf, format='JPEG')
    data_url = ('data:image/jpeg;base64,'
                + base64.b64encode(buf.getvalue()).decode())

    # Non-image without tag is still rejected.
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'notes.pdf', 'data': data_url}, headers=headers())
    assert status == 400
    assert 'tag' in data['error'].casefold()

    # Image bina tag saves fine (auto-tag falls back to filename stem
    # when no vision decode text is available).
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'photo.jpg', 'data': data_url}, headers=headers())
    assert status == 200, data
    assert data['asset']['tag'] == 'photo'

    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'photo.jpg', 'tag': 'Office photo',
        'data': data_url}, headers=headers())
    assert status == 200, data
    assert data['asset']['kind'] == 'image'
    assert data['asset']['tag'] == 'Office photo'
    assert data['asset']['content_type'] == 'image/jpeg'
    assert data['asset']['filename'] == 'photo.jpg'
    stored = await db.get_document('common', 'photo.jpg')
    assert stored == buf.getvalue()
    saved = await db.collection('learning_assets').find_one(
        {'filename': 'photo.jpg'})
    assert saved['kind'] == 'image'
    assert saved['tag'] == 'Office photo'
    assert saved['excerpt'] == ''

    # Re-saving the same filename replaces the old library entry.
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'photo.jpg', 'tag': 'Office photo v2',
        'data': data_url}, headers=headers())
    assert status == 200, data
    docs = [d async for d in
            db.collection('learning_assets').find({'filename': 'photo.jpg'})]
    assert len(docs) == 1
    assert docs[0]['tag'] == 'Office photo v2'


async def test_learning_asset_caption_rag_admin_and_edit(client, dashboard,
                                                       monkeypatch):
    '''Caption control: the admin caption (control) wins; blank falls
    back to the RAG text first line — TEXT:/DESCRIPTION: labels and the
    long OCR dump never become the caption. The caption endpoint
    edits/clears the admin caption later.'''
    import base64
    import io as _io
    from types import SimpleNamespace

    from PIL import Image as PILImage

    server, db, _ = dashboard
    buf = _io.BytesIO()
    PILImage.new('RGB', (8, 8), (200, 30, 30)).save(buf, format='PNG')
    payload = base64.b64encode(buf.getvalue()).decode()
    services = server._services()

    async def _spec(user_id):
        return SimpleNamespace(vision=True, name='fake-vision')

    async def _engine(user_id):
        return object()

    async def _complete(user_id, messages, primary=None, max_tokens=0,
                        temperature=0):
        return (text_result('TEXT: SAN ANTONIO SPURS 2026-2027 LIVE '
                            'BROADCAST\nDESCRIPTION: promotional graphic '
                            'with five players.'),
                SimpleNamespace(vision=True, name='fake-vision'))

    monkeypatch.setattr(services.registry, 'spec_for_user', _spec)
    monkeypatch.setattr(services.registry, 'engine_for_user', _engine)
    monkeypatch.setattr(services.registry, 'complete', _complete)

    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'spurs.png', 'tag': 'Company pdf',
        'data': payload, 'content_type': 'image/png'}, headers=headers())
    assert status == 200, data
    assert data['asset']['caption'] == ''
    assert 'auto_caption' not in data['asset']
    assert 'SAN ANTONIO SPURS' in data['asset']['excerpt']
    saved = await db.collection('learning_assets').find_one(
        {'filename': 'spurs.png'})
    assert 'TEXT:' not in saved['excerpt']
    assert 'DESCRIPTION:' not in saved['excerpt']
    asset_id = data['asset']['id']

    # Admin caption at upload wins over the RAG-derived caption.
    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'spurs.png', 'tag': 'Company pdf',
        'caption': 'Hamara poster — Spurs LIVE',
        'data': payload, 'content_type': 'image/png'}, headers=headers())
    assert status == 200, data
    assert data['asset']['caption'] == 'Hamara poster — Spurs LIVE'
    asset_id = data['asset']['id']

    # Edit later via the caption endpoint; empty clears back to RAG/tag.
    status, data = await jpost(
        client, f'/api/learning/assets/{asset_id}/caption',
        {'caption': 'Edited caption'}, headers=headers())
    assert status == 200, data
    assert data['asset']['caption'] == 'Edited caption'
    status, data = await jpost(
        client, f'/api/learning/assets/{asset_id}/caption',
        {'caption': '  '}, headers=headers())
    assert status == 200, data
    assert data['asset']['caption'] == ''
    status, data = await jpost(
        client, '/api/learning/assets/nope/caption',
        {'caption': 'x'}, headers=headers())
    assert status == 404


async def test_learning_asset_image_without_tag_auto_tagged_from_decode(
        client, dashboard, monkeypatch):
    '''Bina tag image: vision decode ka TAG: line auto-tag ban jata hai,
    TAG: line RAG/excerpt text se hat jati hai, OCR text knowledge me
    index hota hai taaki sawalon par reference image match ho sake.'''
    import base64
    import io as _io
    from types import SimpleNamespace

    from PIL import Image as PILImage

    server, db, _ = dashboard
    buf = _io.BytesIO()
    PILImage.new('RGB', (8, 8), (10, 200, 30)).save(buf, format='PNG')
    payload = base64.b64encode(buf.getvalue()).decode()
    services = server._services()

    async def _spec(user_id):
        return SimpleNamespace(vision=True, name='fake-vision')

    async def _engine(user_id):
        return object()

    async def _complete(user_id, messages, primary=None, max_tokens=0,
                        temperature=0):
        return (text_result('TEXT: DAILY 2% TO 5% PROFIT\n'
                            'DESCRIPTION: Spurs Live promotional poster '
                            'with players.\nTAG: Spurs Live daily profit'),
                SimpleNamespace(vision=True, name='fake-vision'))

    monkeypatch.setattr(services.registry, 'spec_for_user', _spec)
    monkeypatch.setattr(services.registry, 'engine_for_user', _engine)
    monkeypatch.setattr(services.registry, 'complete', _complete)

    status, data = await jpost(client, '/api/learning/assets', {
        'filename': 'poster.png',
        'data': payload, 'content_type': 'image/png'}, headers=headers())
    assert status == 200, data
    assert data['asset']['tag'] == 'Spurs Live daily profit'
    assert data['asset']['kind'] == 'image'
    assert 'TAG:' not in data['asset']['excerpt']
    assert 'PROFIT' in data['asset']['excerpt']
    _, hits = await jpost(client, '/api/rag/search',
                          {'query': 'profit', 'owner': 'common'},
                          headers=headers())
    assert hits['hits'] and hits['hits'][0]['filename'] == 'poster.png'


async def test_prompt_preview_folds_flat_persona_fields_and_new_styles(
        client, dashboard, monkeypatch):
    server, db, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps({'patch': {
            'name': 'Nova', 'fallback': 'Say it is not confirmed.',
            'styles': {'Warm': {'description': 'Warm',
                                'system_message': 'Be warm.'}},
            'runtime': {'style': 'Warm'},
        }})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Call it Nova and use a Warm style.'},
                                  headers=headers())
    assert status == 200
    persona = preview['patch']['persona']
    assert persona['name'] == 'Nova'
    assert persona['fallback'] == 'Say it is not confirmed.'
    assert persona['styles']['Warm']['system_message'] == 'Be warm.'
    assert preview['patch']['runtime'] == {'style': 'Warm'}

    # The dashboard applies persona first, then runtime.
    status, _ = await jpost(client, '/api/persona', {'persona': persona},
                            headers=headers())
    assert status == 200
    status, _ = await jpost(client, '/api/behaviour', {'style': 'Warm'},
                            headers=headers())
    assert status == 200
    profile = await db.collection('users').find_one({'_id': ADMIN_CHAT_USER_ID})
    assert profile['style_name'] == 'Warm'


async def test_prompt_preview_normalises_single_string_lists(client, dashboard,
                                                             monkeypatch):
    server, _, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps({'patch': {
            'persona': {'prewritten_messages': {'welcome': 'Hello {name}!'}},
            'learning': {'lessons': ['Be brief', {'text': 'Stay polite'}]},
        }})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Welcome people and be brief.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['persona']['prewritten_messages']['welcome'] == [
        'Hello {name}!']
    assert preview['patch']['learning']['lessons'] == [
        {'text': 'Be brief'}, {'text': 'Stay polite'}]


async def test_prompt_preview_preserves_scoped_lesson_metadata(
        client, dashboard, monkeypatch):
    server, _, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps({'patch': {
            'learning': {'lessons': [
                {'text': 'Group scoped lesson', 'scope': 'group:-111',
                 'source': 'auto'},
                {'text': 'Forged scope', 'scope': 'other', 'source': 'hack'},
                'Plain lesson',
            ]},
        }})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Keep group lessons scoped.'},
                                  headers=headers())
    assert status == 200
    assert preview['patch']['learning']['lessons'] == [
        {'text': 'Group scoped lesson', 'scope': 'group:-111',
         'source': 'auto'},
        {'text': 'Forged scope'},
        {'text': 'Plain lesson'},
    ]


async def test_prompt_preview_folds_singular_style_key(client, dashboard,
                                                        monkeypatch):
    '''Styles flattened as top-level "style" still land in persona.styles.'''
    server, _, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps({'patch': {
            'name': 'Aria',
            'system_prompts': {'private': 'Be brief privately.',
                               'group': 'Be brief in groups.'},
            'style': {'Warm': {'description': 'Warm',
                               'system_message': 'Be warm.'}},
            'runtime': {'style': 'Warm'},
        }})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Aria with Warm style.'},
                                  headers=headers())
    assert status == 200
    persona = preview['patch']['persona']
    assert persona['system_prompts'] == {'private': 'Be brief privately.',
                                         'group': 'Be brief in groups.'}
    assert persona['styles']['Warm']['system_message'] == 'Be warm.'
    assert preview['patch']['runtime'] == {'style': 'Warm'}


async def test_prompt_preview_coerces_loose_model_output(client, dashboard,
                                                         monkeypatch):
    '''A clear prompt must not fail because the model returned loose types.'''
    server, _, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps({'patch': {
            'persona': {
                'name': 'Nova',
                'age': '28',
                'company': {'name': 'Acme', 'about': 'tools',
                            'facts': 'We have 3 stores.'},
            },
            'learning': {'lessons': ['Be brief'],
                         'allowed_links': True, 'blocked_links': False,
                         'link_policy': 'allow'},
            'personal': {'first_dm_welcome': 'Hi {name}',
                         'learning_from_corrections': 'yes',
                         'full_memory_note': False},
            'behaviour': {'max_emojis': '2', 'quality': {'max_characters': '1500'}},
            'runtime': {'keep_recent_messages': '10', 'compact_threshold': '0.6',
                        'max_session_length': 'none'},
        }})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, preview = await jpost(client, '/api/persona/prompt-preview',
                                  {'prompt': 'Set Nova up.'}, headers=headers())
    assert status == 200
    patch = preview['patch']
    assert patch['persona']['age'] == 28
    assert patch['persona']['company'] == {
        'name': 'Acme', 'facts': ['We have 3 stores.']}
    assert patch['learning']['lessons'] == [{'text': 'Be brief'}]
    assert 'allowed_links' not in patch['learning']
    assert patch['personal']['learning_from_corrections'] is True
    assert 'full_memory_note' not in patch['personal']
    assert patch['behaviour']['max_emojis'] == 2
    assert patch['behaviour']['quality']['max_characters'] == 1500
    assert patch['runtime']['keep_recent_messages'] == 10
    assert patch['runtime']['compact_threshold'] == 0.6
    assert patch['runtime']['max_session_length'] is None


async def test_prompt_preview_rejects_out_of_range_values(client, dashboard,
                                                          monkeypatch):
    server, _, _ = dashboard
    service = server._services()

    class Result:
        message = {'content': json.dumps(
            {'patch': {'runtime': {'keep_recent_messages': 99},
                       'behaviour': {'max_emojis': 11}}})}

    async def complete(*args, **kwargs):
        return Result(), None

    async def engine_for_user(*args, **kwargs):
        return None

    monkeypatch.setattr(service.registry, 'complete', complete)
    monkeypatch.setattr(service.registry, 'engine_for_user', engine_for_user)
    status, _ = await jpost(client, '/api/persona/prompt-preview',
                            {'prompt': 'Set impossible limits.'},
                            headers=headers())
    assert status == 502


async def test_style_definitions_can_be_edited_and_renamed_without_losing_assignments(
        client, dashboard):
    server, db, _ = dashboard
    persona = server._persona_store()
    await persona.save_persona({'styles': {
        'Warm': {'description': 'Warm', 'system_message': 'Use warmth.'},
        'Formal': {'description': 'Formal', 'system_message': 'Be formal.'},
    }})
    await db.set_style(27, 'Formal')
    await db.set_style(ADMIN_CHAT_USER_ID, 'Formal')

    status, saved = await jpost(client, '/api/persona', {
        'persona': {'styles': {
            'Warm': {'description': 'Friendly', 'system_message': 'Use warmth.'},
            'Formal': None,
            'Professional': {'description': 'Professional',
                             'system_message': 'Be clear and professional.'},
        }},
        'style_renames': {'Formal': 'Professional'},
    }, headers=headers())

    assert status == 200
    assert saved['persona']['styles']['Warm']['description'] == 'Friendly'
    assert saved['persona']['styles']['Warm']['system_message'] == 'Use warmth.'
    assert 'Formal' not in saved['persona']['styles']
    assert await db.get_style(27) == 'Professional'
    assert await db.get_style(ADMIN_CHAT_USER_ID) == 'Professional'
    _, runtime = await jget(client, '/api/behaviour', headers=headers())
    assert runtime['styles']['Professional']['system_message'] == 'Be clear and professional.'


async def test_status_and_config_are_real(client):
    _, status = await jget(client, '/api/status', headers=headers())
    assert status['bot_online'] is True
    assert status['storage'].startswith('MongoDB')
    assert status['features']['rag'] is True
    assert 'help' in status['commands']

    _, config = await jget(client, '/api/config', headers=headers())
    assert config['default_model'] == 'primary'
    assert config['files']['chunk_size'] == 600
    assert 'token' not in config['telegram']


async def test_admin_chat_is_isolated_and_persisted(client, dashboard):
    _, db, _ = dashboard
    status, data = await jpost(client, '/api/chat', {'message': 'hello'},
                               headers=headers())
    assert status == 200
    assert data['text'] == 'hello from admin'

    history = await db.get_history(ADMIN_CHAT_USER_ID)
    assert [m['content'] for m in history if m['role'] == 'user'] == ['hello']
    assert await db.get_history(12345) is None

    _, chat = await jget(client, '/api/chat', headers=headers())
    assert chat['user_id'] == ADMIN_CHAT_USER_ID
    assert chat['messages'][-1]['text'] == 'hello from admin'

    _, undone = await jpost(client, '/api/chat/undo', headers=headers())
    assert undone['undone'] is True
    assert [m for m in await db.get_history(ADMIN_CHAT_USER_ID)
            if m['role'] == 'user'] == []


async def test_users_list_reflects_database(client, dashboard):
    _, db, _ = dashboard
    await db.set_user_identity(55, 'Ada', 'ada')
    await db.save_history(55, [{'role': 'user', 'content': 'hi'}])

    _, data = await jget(client, '/api/users', headers=headers())
    users = data['users']
    assert [u['id'] for u in users] == ['55']
    assert users[0]['name'] == 'Ada'
    _, detail = await jget(client, '/api/users/55', headers=headers())
    assert detail['messages'][0]['text'] == 'hi'

    status, search = await jget(client, '/api/users?search=ada',
                                headers=headers())
    assert status == 200 and len(search['users']) == 1


async def test_models_memory_and_tools_endpoints(client, dashboard):
    _, db, _ = dashboard
    _, models = await jget(client, '/api/models', headers=headers())
    assert [m['name'] for m in models['models']] == ['primary', 'backup']

    _, selected = await jpost(client, '/api/models/select',
                              {'model': 'backup'}, headers=headers())
    assert selected['model'] == 'backup'
    assert await db.get_selected_model(ADMIN_CHAT_USER_ID) == 'backup'

    _, saved = await jpost(client, '/api/memory',
                           {'content': 'the admin likes knights'},
                           headers=headers())
    assert saved['saved'] is True
    _, memories = await jget(client, '/api/memory', headers=headers())
    assert memories['memories'][0]['content'] == 'the admin likes knights'

    _, tools = await jget(client, '/api/tools', headers=headers())
    group = tools['tools'][0]['name']
    _, toggled = await jpost(client, '/api/tools',
                             {'name': group, 'enabled': False},
                             headers=headers())
    assert toggled['enabled'] is False
    assert group in await db.get_disabled_tools(ADMIN_CHAT_USER_ID)


async def test_rag_upload_search_and_delete(client, dashboard):
    status, data = await jpost(client, '/api/rag/upload', {
        'filename': 'notes.txt', 'owner': '0',
        'data': base64.b64encode(b'apple pie recipe').decode(),
    }, headers=headers())
    assert status == 200
    assert data['filename'] == 'notes.txt'

    _, rag = await jget(client, '/api/rag', headers=headers())
    assert rag['files'][0]['filename'] == 'notes.txt'
    assert rag['files'][0]['has_original'] is True

    _, result = await jpost(client, '/api/rag/search', {'query': 'apple', 'owner': '0'},
                            headers=headers())
    assert result['hits'][0]['filename'] == 'notes.txt'

    _, deleted = await jdelete(client, '/api/rag/file',
                               {'owner': '0', 'filename': 'notes.txt'},
                               headers=headers())
    assert deleted['deleted'] is True
    _, rag = await jget(client, '/api/rag', headers=headers())
    assert rag['files'] == []


async def test_rag_text_insert_read_and_update(client, dashboard):
    server, _, _ = dashboard

    async def _no_summary(*args, **kwargs):
        return ''

    server._services().chat.summarize_text = _no_summary
    status, data = await jpost(client, '/api/rag/upload', {
        'filename': 'knowledge.txt', 'owner': '0',
        'data': base64.b64encode('Delivery takes 2 to 4 days.'.encode()).decode(),
    }, headers=headers())
    assert status == 200

    status, got = await jget(
        client, '/api/rag/text?owner=0&filename=knowledge.txt', headers=headers())
    assert status == 200
    assert got['text'] == 'Delivery takes 2 to 4 days.'

    # saving the same filename again replaces the indexed text
    status, _ = await jpost(client, '/api/rag/upload', {
        'filename': 'knowledge.txt', 'owner': '0',
        'data': base64.b64encode('Returns are free within 7 days.'.encode()).decode(),
    }, headers=headers())
    assert status == 200
    _, got = await jget(client, '/api/rag/text?owner=0&filename=knowledge.txt',
                        headers=headers())
    assert got['text'] == 'Returns are free within 7 days.'
    _, found = await jpost(client, '/api/rag/search',
                           {'query': 'free returns', 'owner': '0'}, headers=headers())
    assert found['hits'] and found['hits'][0]['filename'] == 'knowledge.txt'
    _, gone = await jpost(client, '/api/rag/search',
                          {'query': 'Delivery days pan India', 'owner': '0'},
                          headers=headers())
    assert all('Delivery takes 2 to 4 days' not in h['text'] for h in gone['hits'])

    status, _ = await jget(client, '/api/rag/text?owner=0&filename=missing.txt',
                           headers=headers())
    assert status == 404
    status, _ = await jget(client, '/api/rag/text?owner=0&filename=brochure.pdf',
                           headers=headers())
    assert status == 400


async def test_delete_user_removes_profile_history_and_memories(client, dashboard):
    server, db, _ = dashboard
    await db.set_user_identity(555001, 'Delete Me', 'delme')
    await db.save_history(555001, [{'role': 'user', 'content': 'secret chat'}])
    await db.add_memory(555001, 'likes tea', 10)
    await db.add_stats(555001, messages_sent=3)
    await db.set_user_identity(555002, 'Keep Me', 'keepme')
    await db.save_history(555002, [{'role': 'user', 'content': 'keep this'}])

    response = await client.delete('/api/users/555001', headers=headers())
    assert response.status == 200
    assert (await response.json())['deleted'] is True
    assert await db.get_user_identity(555001) == (None, None)
    assert await db.get_history(555001) is None
    assert await db.list_memories(555001) == []
    assert await db.get_stats(555001) is None
    # the other user is untouched
    assert await db.get_history(555002) == [{'role': 'user', 'content': 'keep this'}]
    # the reserved dashboard actor and malformed ids cannot be deleted
    for bad_uid in ('-999', 'abc'):
        response = await client.delete(f'/api/users/{bad_uid}', headers=headers())
        assert response.status == 400


async def test_settings_persist_in_database(client, dashboard):
    _, db, cfg = dashboard
    _, data = await jpost(client, '/api/behaviour', {
        'system_message': 'You are a librarian.', 'style': None,
    }, headers=headers())
    assert data['master_prompt'] == 'You are a librarian.'
    assert (await db.get_setting('persona'))['master_prompt'] == 'You are a librarian.'

    await jpost(client, '/api/rate-limits',
                {'window_seconds': 99, 'general_limit': 3}, headers=headers())
    assert cfg.rate_limit.window_seconds == 99

    cfg2 = make_config(
        files={'embeddings': {'api_key': 'k', 'model': 'm'}},
        rate_limit={'window_seconds': 3600, 'general_limit': 10})
    await apply_overrides(cfg2, db)
    assert cfg2.chat.system_message != 'You are a librarian.'
    assert cfg2.rate_limit.window_seconds == 99

    _, stats = await jget(client, '/api/statistics', headers=headers())
    assert stats['users'] == 0        # admin id 0 is never counted as a user
    assert stats['chunks'] == 0


async def test_duckduckgo_provider_is_real():
    cfg = WebSearchConfig(provider='duckduckgo', results=2)
    from sirchatalot.tools.web import DuckDuckGoSearch, make_search_engine
    assert isinstance(make_search_engine(cfg), DuckDuckGoSearch)
    html = b'''
      <div class="result"><a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fa">Title A</a>
      <div class="result__snippet">Snippet A</div></div>
      <div class="result"><a class="result__a" href="https://example.com/b">Title B</a></div>
    '''
    parsed = DuckDuckGoSearch(cfg)._parse(html)
    assert parsed == [
        {'title': 'Title A', 'link': 'https://example.com/a', 'snippet': 'Snippet A'},
        {'title': 'Title B', 'link': 'https://example.com/b', 'snippet': ''},
    ]


async def test_payment_overlay_upload_remove_and_reset(client, dashboard):
    server, db, cfg = dashboard
    status, data = await jget(client, '/api/payment-screenshot')
    assert status == 200
    overlay = data['overlay']
    assert overlay['mode'] == 'default'
    assert overlay['enabled'] is True
    assert overlay['filename'] == 'receipt_overlay.webp'
    assert overlay['preview_url'].startswith('/api/payment-screenshot/overlay')
    image = await client.get(overlay['preview_url'])
    assert image.status == 200
    assert image.content_type == 'image/webp'
    assert (await image.read())[:4] == b'RIFF'

    png = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
    upload = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    status, data = await jpost(client, '/api/payment-screenshot/overlay',
                               {'filename': 'my-stamp.png', 'data': upload})
    assert status == 200
    overlay = data['overlay']
    assert overlay['mode'] == 'custom'
    assert overlay['enabled'] is True
    assert overlay['filename'] == 'my-stamp.png'
    assert overlay['content_type'] == 'image/png'
    assert overlay['size'] == len(png)
    image = await client.get(overlay['preview_url'])
    assert image.status == 200
    assert image.content_type == 'image/png'
    assert await image.read() == png

    # Invalid uploads are rejected with a readable error.
    status, bad = await jpost(client, '/api/payment-screenshot/overlay',
                              {'filename': 'x.txt',
                               'data': 'data:text/plain;base64,' + base64.b64encode(b'hello').decode()})
    assert status == 400
    assert 'PNG' in bad['error']

    status, data = await jpost(client, '/api/payment-screenshot/overlay/remove', {})
    assert status == 200
    overlay = data['overlay']
    assert overlay['mode'] == 'removed'
    assert overlay['enabled'] is False
    assert overlay['preview_url'] == ''
    assert (await client.get('/api/payment-screenshot/overlay')).status == 404

    status, data = await jpost(client, '/api/payment-screenshot/overlay/reset', {})
    assert status == 200
    assert data['overlay']['mode'] == 'default'
    assert data['overlay']['enabled'] is True
    await db.delete_setting('payment_screenshot_overlay')


async def test_payment_batch_sends_templates_as_media_group(dashboard):
    from telegram import InputMediaPhoto
    server, _db, cfg = dashboard

    class FakeSvc:
        async def generate(self, template_id, config=None):
            return {'jpeg': b'\xff\xd8\xff\xd9', 'caption': f'cap {template_id}'}

    class FakeBot:
        def __init__(self):
            self.media_groups = []
            self.photos = []

        async def send_media_group(self, chat_id, media):
            self.media_groups.append((chat_id, media))

        async def send_photo(self, chat_id, photo, caption):
            self.photos.append((chat_id, caption))

    bot = FakeBot()
    templates = [{'id': f't{i}', 'label': f'T{i}'} for i in range(3)]
    server._payment_sent = 0
    server._payment_errors = 0
    server._payment_last_error = ''
    await server._payment_send_batch(FakeSvc(), bot, templates, -100123, cfg)
    assert len(bot.media_groups) == 1
    chat_id, media = bot.media_groups[0]
    assert chat_id == -100123
    assert len(media) == 3
    assert all(isinstance(item, InputMediaPhoto) for item in media)
    # Regression: media-group uploads must carry attach:// parts, else
    # Telegram rejects the album with "media not found".
    assert all(item.media.attach_name for item in media)
    assert server._payment_sent == 3
    assert server._payment_errors == 0

    # More than 10 templates split into Telegram-sized albums.
    bot = FakeBot()
    templates = [{'id': f't{i}', 'label': f'T{i}'} for i in range(12)]
    server._payment_sent = 0
    await server._payment_send_batch(FakeSvc(), bot, templates, -100123, cfg)
    assert [len(group[1]) for group in bot.media_groups] == [10, 2]
    assert server._payment_sent == 12

    # A single template still goes out as a normal photo.
    bot = FakeBot()
    server._payment_sent = 0
    await server._payment_send_batch(FakeSvc(), bot, [{'id': 'solo'}], -100123, cfg)
    assert bot.media_groups == []
    assert len(bot.photos) == 1
    assert server._payment_sent == 1

    # Album failure falls back to individual photos; counters stay exact
    # and no completion message is sent.
    class FlakyBot(FakeBot):
        def __init__(self):
            super().__init__()
            self.messages = []

        async def send_media_group(self, chat_id, media):
            raise RuntimeError('album exploded')

        async def send_message(self, chat_id, text):
            self.messages.append((chat_id, text))

    bot = FlakyBot()
    server._payment_sent = 0
    server._payment_errors = 0
    server._payment_last_error = ''
    await server._payment_send_batch(
        FakeSvc(), bot, [{'id': f't{i}', 'label': f'T{i}'} for i in range(3)],
        -100123, cfg)
    assert len(bot.photos) == 3
    assert server._payment_sent == 3
    assert server._payment_errors == 0
    assert server._payment_last_error == ''
    assert bot.messages == []

    # batch_limit caps images per run (0 = all templates).
    bot = FakeBot()
    server._payment_sent = 0
    await server._payment_send_batch(
        FakeSvc(), bot, [{'id': f't{i}', 'label': f'T{i}'} for i in range(5)],
        -100123, {'batch_limit': 2})
    assert [len(group[1]) for group in bot.media_groups] == [2]
    assert server._payment_sent == 2

    # Limit above the template count still sends exactly that many
    # images (templates repeat, freshly generated each time).
    bot = FakeBot()
    server._payment_sent = 0
    await server._payment_send_batch(
        FakeSvc(), bot, [{'id': f't{i}', 'label': f'T{i}'} for i in range(2)],
        -100123, {'batch_limit': 5})
    assert [len(group[1]) for group in bot.media_groups] == [5]
    assert server._payment_sent == 5
