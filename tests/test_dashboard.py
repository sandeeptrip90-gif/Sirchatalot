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
            async def set_my_commands(self, commands):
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
