'''Persona, group, command-center and dashboard integration tests.'''

import asyncio
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from sirchatalot.commands import (COMMAND_SPECS, CommandCenter, CommandContext,
                                  ROLE_GROUP_OWNER, ROLE_MASTER, ROLE_USER)
from sirchatalot.dashboard import DashboardServer
from sirchatalot.groups import DEFAULT_GROUP_SETTINGS, GroupStore
from sirchatalot.persona import PersonaStore
from sirchatalot.tg.services import Services
from tests.conftest import make_config
from tests.test_chat_manager import make_manager

EXPECTED_COMMANDS = {
    'start', 'help', 'pdf', 'document', 'details', 'websearch', 'panel', 'stop',
    'learn', 'assigngroup', 'unassigngroup', 'assign', 'verifygroup', 'owners',
    'fullmemory', 'memoryusers', 'webtoken', 'accept', 'registergroup',
    'mygroups', 'grouppanel', 'groupset',
}


def make_center(db, *, admin_id=999):
    cfg = make_config(telegram={'token': 't', 'admin_id': admin_id})
    persona = PersonaStore(db)
    groups = GroupStore(db)
    center = CommandCenter(cfg, db, persona, groups)
    return center, persona, groups, cfg


def ctx(actor_id, *, role='', chat_id=None, chat_type='private', args=None,
        text='', confirmed=False, is_group_admin=False):
    return CommandContext(actor_id=actor_id, actor_name='Tester',
                          username='tester', role=role, chat_id=chat_id,
                          chat_type=chat_type, args=args or [], text=text,
                          confirmed=confirmed, is_group_admin=is_group_admin,
                          origin='test')


# ---- registry ----


def test_all_22_commands_are_registered():
    assert set(COMMAND_SPECS) == EXPECTED_COMMANDS
    assert len(COMMAND_SPECS) == 22


def test_specs_have_roles_scope_and_usage():
    for name, spec in COMMAND_SPECS.items():
        assert spec.mandatory_roles
        assert spec.scope in ('private', 'group', 'both')
        assert spec.usage.startswith('/')
        assert spec.category


# ---- persona / behaviour ----


async def test_persona_defaults_are_safe_and_persist(db):
    persona = PersonaStore(db)
    data = await persona.get_persona()
    assert data['name'] == ''
    assert data['master_prompt'] == ''
    text = (data['master_prompt'] + ' ' + str(data['company'])).casefold()
    for forbidden in ('guaranteed return', 'risk-free', 'double your money'):
        assert forbidden not in text
    # no invented company facts by default
    assert data['company']['name'] == ''
    assert data['company']['facts'] == []

    await persona.save_persona({'name': 'Nova', 'language': 'Hinglish'})
    again = PersonaStore(db)
    assert (await again.get_persona())['name'] == 'Nova'
    assert (await again.get_persona())['language'] == 'Hinglish'


async def test_persona_prompt_includes_company_and_lessons(db):
    persona = PersonaStore(db)
    await persona.save_personal({'full_memory_note': 'Remember configured user preferences.'})
    await persona.save_persona({
        'name': 'Nova',
        'company': {'name': 'Acme', 'facts': ['Support is 24x7']},
    })
    await persona.lesson_action('Always greet politely')
    block = await persona.prompt_block(scope='private', full_memory=True)
    assert 'Nova' in block
    assert 'Acme' in block
    assert 'Support is 24x7' in block
    assert 'Always greet politely' in block
    assert 'Remember configured user preferences.' in block


async def test_language_toggle_uses_configured_language_only(db):
    '''The Hinglish toggle follows the configured persona language, not a literal.'''
    persona = PersonaStore(db)
    await persona.save_personal({'use_hinglish': True})
    await persona.save_persona({'language': 'Marathi'})
    block = await persona.prompt_block(scope='private')
    assert 'Marathi' in block
    assert 'Hinglish' not in block
    # with no configured language the prompt stays neutral
    await persona.save_persona({'language': ''})
    block = await persona.prompt_block(scope='private')
    assert 'Hinglish' not in block
    assert 'the language the user writes in' in block


async def test_language_mirroring_applies_in_group_scope(db):
    '''Mirror-the-user rule must reach group chats too, exactly once each.'''
    persona = PersonaStore(db)
    await persona.save_personal({'natural_hinglish': True})
    group_block = await persona.prompt_block(scope='group')
    assert group_block.count('the language the user writes in') == 1
    private_block = await persona.prompt_block(scope='private')
    assert private_block.count('the language the user writes in') == 1
    # and it stays off when both toggles are off
    await persona.save_personal({'natural_hinglish': False})
    assert 'the language the user writes in' not in await persona.prompt_block(scope='group')


async def test_empty_database_has_no_baked_in_persona_or_identity(db):
    persona = PersonaStore(db)
    data = await persona.get_persona()
    assert data['name'] == ''
    assert data['language'] == ''
    assert data['master_prompt'] == ''
    assert data['prewritten_messages'] == {'welcome': [], 'left': [], 'dm_welcome': []}
    block = await persona.prompt_block()
    assert 'SirChatalot' not in block
    assert 'Sir Chat-a-lot' not in block
    assert 'helpful, honest AI assistant' not in block


async def test_persona_partial_nested_saves_preserve_other_values(db):
    persona = PersonaStore(db)
    await persona.save_persona({'company': {'name': 'Acme', 'role': 'Support'}})
    await persona.save_persona({'company': {'notes': 'Open weekdays'}})
    await persona.save_persona({'keyword_responses': {'price': 'Check the catalog.'}})
    await persona.save_behaviour({'quality': {'max_characters': 900}})
    data = await persona.get_persona()
    behaviour = await persona.get_behaviour()
    assert data['company']['name'] == 'Acme'
    assert data['company']['role'] == 'Support'
    assert data['company']['notes'] == 'Open weekdays'
    assert behaviour['quality']['max_characters'] == 900
    assert behaviour['quality']['max_emojis'] == 1
    await persona.save_persona({'keyword_responses': {}})
    assert (await persona.get_persona())['keyword_responses'] == {}


async def test_behaviour_quality_limits_emojis(db):
    persona = PersonaStore(db)
    await persona.save_behaviour({'max_emojis': 1})
    out = await persona.apply_quality('Hi 😀😀😀 there')
    assert out.count('😀') == 1


async def test_prompt_and_quality_use_one_effective_emoji_limit(db):
    persona = PersonaStore(db)
    await persona.save_behaviour({'max_emojis': 3,
                                  'quality': {'max_emojis': 1, 'enabled': True}})
    prompt = await persona.prompt_block()
    assert prompt.count('Keep emojis to at most') == 1
    assert 'Keep emojis to at most 1.' in prompt
    assert (await persona.apply_quality('😀😀😀')).count('😀') == 1


async def test_lesson_actions_add_list_replace_forget(db):
    persona = PersonaStore(db)
    ok, _ = await persona.lesson_action('Never share prices')
    assert ok
    ok, listing = await persona.lesson_action('what have you learned?')
    assert ok and 'Never share prices' in listing
    ok, _ = await persona.lesson_action('replace Never share prices with Ask before pricing')
    assert ok
    learning = await persona.get_learning()
    assert learning['lessons'][0]['text'] == 'Ask before pricing'
    ok, _ = await persona.lesson_action('forget all')
    assert ok
    assert (await persona.get_learning())['lessons'] == []


async def test_learning_link_policy(db):
    persona = PersonaStore(db)
    ok, _ = await persona.lesson_action('no links please')
    assert ok
    assert (await persona.get_learning())['link_policy'] == 'block'
    ok, _ = await persona.lesson_action('allow links')
    assert ok
    assert (await persona.get_learning())['link_policy'] == 'allow'


# ---- groups ----


async def test_group_defaults_contain_required_keys(db):
    groups = GroupStore(db)
    defaults = await groups.global_settings()
    for key in ('group_mode', 'bot_muted', 'links_allowed', 'link_removal',
                'abuse_removal', 'fraud_removal', 'bot_removal', 'name',
                'join_link', 'welcome_message', 'notes'):
        assert key in defaults
    assert defaults['group_mode'] == 'mentions'


async def test_group_default_welcome_is_blank(db):
    '''A fresh install has no baked-in welcome text for groups.'''
    assert DEFAULT_GROUP_SETTINGS['welcome_message'] == ''
    groups = GroupStore(db)
    await groups.ensure_group(-2, 'Fresh group')
    assert await groups.render_welcome(-2, name='Asha') == ''


async def test_group_settings_update_and_business(db):
    groups = GroupStore(db)
    await groups.ensure_group(-100, 'Demo')
    saved = await groups.update_settings(
        -100, {'group_mode': 'all', 'name': 'Acme', 'join_link': 'https://t.me/x'})
    assert saved['group_mode'] == 'all'
    assert saved['name'] == 'Acme'
    effective = await groups.effective_settings(-100)
    assert effective['join_link'] == 'https://t.me/x'
    record = await groups.get_group(-100)
    assert record['business']['name'] == 'Acme'


async def test_group_moderation_links_abuse_fraud_threat():
    settings = dict(DEFAULT_GROUP_SETTINGS, links_allowed=False)
    link = GroupStore.moderate('visit https://spam.example now', settings)
    assert any(a['reason'] == 'disallowed link' for a in link)
    abuse = GroupStore.moderate('you are a chutiya', settings)
    assert any(a['reason'] == 'abuse' for a in abuse)
    fraud = GroupStore.moderate('guaranteed returns 100% sure', settings)
    assert any(a['reason'] == 'fraud claim' for a in fraud)
    threat = GroupStore.moderate('i will kill you', settings)
    assert any(a['reason'] == 'threat' for a in threat)
    # admins are exempt
    assert GroupStore.moderate('you are a chutiya', settings, is_admin=True) == []


async def test_group_reply_gating_modes():
    behaviour = {'ignore_bots': True, 'ignore_stickers': True,
                 'ignore_link_only': True, 'ignore_acknowledgements': True,
                 'ignore_endings': True, 'acknowledgements': ['ok'],
                 'endings': ['bye'], 'reply_mode': 'mentions'}
    mentions = dict(DEFAULT_GROUP_SETTINGS, group_mode='mentions')
    assert GroupStore.should_reply('hello', mentions, mentioned=True,
                                   behaviour=behaviour)
    assert not GroupStore.should_reply('hello', mentions, behaviour=behaviour)
    every = dict(DEFAULT_GROUP_SETTINGS, group_mode='all')
    assert GroupStore.should_reply('hello', every, behaviour=behaviour)
    assert not GroupStore.should_reply('ok', every, behaviour=behaviour)
    assert not GroupStore.should_reply('bye', every, behaviour=behaviour)
    assert not GroupStore.should_reply('https://x.com', every, behaviour=behaviour)
    muted = dict(every, bot_muted=True)
    assert not GroupStore.should_reply('hello', muted, behaviour=behaviour)


async def test_group_welcome_rendering(db):
    groups = GroupStore(db)
    await groups.ensure_group(-1, 'Team')
    await groups.set_setting(-1, 'welcome_message', 'Hi {name}, welcome to {group}')
    text = await groups.render_welcome(-1, name='Asha')
    assert text == 'Hi Asha, welcome to Team'


# ---- scoped history ----


async def test_scoped_history_isolation(db):
    await db.save_history(7, [{'role': 'user', 'content': 'private'}])
    await db.save_history(7, [{'role': 'user', 'content': 'group'}],
                          scope='group:-100')
    assert (await db.get_history(7))[0]['content'] == 'private'
    assert (await db.get_history(7, 'group:-100'))[0]['content'] == 'group'
    await db.delete_history(7, 'group:-100')
    assert await db.get_history(7, 'group:-100') is None
    assert await db.get_history(7) is not None


# ---- command center ----


async def test_enable_disable_is_persisted_and_affects_menu(db):
    center, *_ = make_center(db)
    assert await center.is_enabled('pdf')
    await center.update_settings('pdf', {'enabled': False})
    assert not await center.is_enabled('pdf')
    menu = dict(await center.menu())
    assert 'pdf' not in menu
    assert 'help' in menu
    result = await center.execute('pdf', ctx(999))
    assert not result.ok and not result.executed
    # reset restores the default
    await center.reset_settings('pdf')
    assert await center.is_enabled('pdf')


async def test_permission_narrowing_cannot_expand(db):
    center, *_ = make_center(db)
    # start is available to every role; narrowing to one role is allowed
    updated = await center.update_settings('start', {'roles': ['user']})
    assert updated['roles'] == ['user']
    # unknown roles are ignored
    updated = await center.update_settings('start', {'roles': ['admin', 'master']})
    assert updated['roles'] == ['master']
    # master-only command cannot be widened to users
    updated = await center.update_settings('stop', {'roles': ['user', 'master']})
    assert updated['roles'] == ['master']


async def test_master_only_command_denied_for_user(db):
    center, *_ = make_center(db)
    result = await center.execute('owners', ctx(42))
    assert not result.ok
    assert 'permission' in result.text.casefold()
    # a forged role in the request cannot bypass the real permission check
    forged = await center.execute('stop', ctx(42, role='master', confirmed=True))
    assert not forged.ok
    assert forged.executed is False


async def test_reserved_dashboard_actor_is_master_without_admin(db):
    center, *_ = make_center(db, admin_id=None)
    assert await center.role_for(0) == ROLE_MASTER
    result = await center.execute('owners', ctx(0))
    assert result.ok


async def test_sensitive_command_requires_confirmation(db):
    center, *_ = make_center(db)
    first = await center.execute('stop', ctx(999))
    assert first.needs_confirmation and not first.ok
    assert await db.get_meta('bot_paused') is None
    confirmed = await center.execute('stop', ctx(999, confirmed=True))
    assert confirmed.ok
    assert await db.get_meta('bot_paused') == '1'
    resumed = await center.execute('start', ctx(999, confirmed=True))
    assert resumed.ok
    assert await db.get_meta('bot_paused') == '0'


async def test_full_memory_and_memory_users(db):
    center, *_ = make_center(db)
    result = await center.execute('fullmemory',
                                  ctx(999, args=['123', 'on'], confirmed=True))
    assert result.ok
    assert await db.is_full_memory(123)
    listing = await center.execute('memoryusers', ctx(999))
    assert listing.ok
    assert any(u['user_id'] == 123 for u in listing.data['users'])
    off = await center.execute('fullmemory',
                               ctx(999, args=['123', 'off'], confirmed=True))
    assert off.ok
    assert not await db.is_full_memory(123)


async def test_invitation_assign_and_accept(db):
    center, _, groups, _ = make_center(db)
    invite = await center.execute('assign',
                                  ctx(999, args=['12345'], confirmed=True))
    assert invite.ok
    token = invite.data['token']
    accepted = await center.execute('accept', ctx(12345, args=[token]))
    assert accepted.ok
    assert await groups.is_global_owner(12345)
    # a token cannot be reused
    again = await center.execute('accept', ctx(12345, args=[token]))
    assert not again.ok


async def test_invitation_rejects_wrong_user(db):
    center, *_ = make_center(db)
    invite = await center.execute('assign',
                                  ctx(999, args=['12345'], confirmed=True))
    token = invite.data['token']
    wrong = await center.execute('accept', ctx(555, args=[token]))
    assert not wrong.ok


async def test_groupset_updates_group_setting(db):
    center, _, groups, _ = make_center(db)
    await groups.register(-100, title='Demo', owner_id=999, verified=True)
    result = await center.execute(
        'groupset', ctx(999, chat_id=-100, chat_type='group',
                        args=['group_mode', 'all'], confirmed=True))
    assert result.ok
    assert (await groups.effective_settings(-100))['group_mode'] == 'all'


async def test_registergroup_and_mygroups(db):
    center, _, groups, _ = make_center(db)
    registered = await center.execute(
        'registergroup', ctx(999, chat_id=-200, chat_type='group',
                             args=['My Group'], is_group_admin=True))
    assert registered.ok
    assert (await groups.get_group(-200))['status'] == 'verified'
    mine = await center.execute('mygroups', ctx(999))
    assert mine.ok and '-200' in mine.text


async def test_help_respects_role_and_enablement(db):
    center, *_ = make_center(db)
    user_help = await center.execute('help', ctx(42))
    assert '/start' in user_help.text
    assert '/stop' not in user_help.text
    master_help = await center.execute('help', ctx(999))
    assert '/stop' in master_help.text
    await center.update_settings('websearch', {'enabled': False})
    master_help = await center.execute('help', ctx(999))
    assert '/websearch' not in master_help.text


async def test_audit_log_records_runs(db):
    center, *_ = make_center(db)
    await center.execute('help', ctx(999))
    entries = await db.list_audit(limit=10)
    assert entries
    assert entries[0]['command'] == 'help'


# ---- dashboard API ----


class FakeApplication:
    def __init__(self):
        self.bot_data = {}

        class Bot:
            def __init__(self):
                self.menus = []
                self.moderation_calls = []

            async def set_my_commands(self, commands):
                self.menus.append(list(commands))
                return True

            async def restrict_chat_member(self, **kwargs):
                self.moderation_calls.append(('restrict_chat_member', kwargs))

            async def ban_chat_member(self, **kwargs):
                self.moderation_calls.append(('ban_chat_member', kwargs))

            async def unban_chat_member(self, **kwargs):
                self.moderation_calls.append(('unban_chat_member', kwargs))

            async def pin_chat_message(self, **kwargs):
                self.moderation_calls.append(('pin_chat_message', kwargs))

            async def unpin_chat_message(self, **kwargs):
                self.moderation_calls.append(('unpin_chat_message', kwargs))

            async def delete_message(self, **kwargs):
                self.moderation_calls.append(('delete_message', kwargs))

            async def send_message(self, **kwargs):
                self.moderation_calls.append(('send_message', kwargs))
                return type('M', (), {'message_id': 1})()

            async def send_photo(self, **kwargs):
                return type('M', (), {'message_id': 2})()

            async def send_video(self, **kwargs):
                return type('M', (), {'message_id': 3})()

            async def send_document(self, **kwargs):
                return type('M', (), {'message_id': 4})()
        self.bot = Bot()


@pytest_asyncio.fixture
async def api(db):
    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    application = FakeApplication()
    server = DashboardServer(db, cfg, application)
    persona = PersonaStore(db)
    groups = GroupStore(db)
    commands = CommandCenter(cfg, db, persona, groups)
    manager, registry = make_manager(db, [], cfg=cfg)
    services = Services(cfg=cfg, db=db, registry=registry, chat=manager,
                        persona=persona, groups=groups, commands=commands)
    commands.services = services
    application.bot_data['services'] = services
    async with TestClient(TestServer(server._app())) as http:
        http.menu_calls = application.bot.menus
        http.moderation_calls = application.bot.moderation_calls
        yield http


async def test_dashboard_persona_roundtrip(api):
    response = await api.get('/api/persona')
    assert response.status == 200
    data = await response.json()
    assert data['ok']
    assert data['persona']['name'] == ''
    assert data['persona']['master_prompt'] == ''
    assert 'behaviour' in data and 'learning' in data and 'personal' in data

    response = await api.post('/api/persona', json={'persona': {'name': 'Nova'}})
    assert response.status == 200
    assert (await response.json())['persona']['name'] == 'Nova'
    assert (await (await api.get('/api/persona')).json())['persona']['name'] == 'Nova'


async def test_dashboard_commands_list_and_legacy(api):
    response = await api.get('/api/commands')
    assert response.status == 200
    data = await response.json()
    assert {c['name'] for c in data['commands']} == EXPECTED_COMMANDS
    legacy = {c['name'] for c in data['legacy']}
    # All base menu commands are now in COMMAND_SPECS, so legacy is empty
    assert legacy == set()


async def test_dashboard_command_run_and_confirmation(api):
    response = await api.post('/api/commands/stop/run', json={'actor_id': 999})
    data = await response.json()
    assert data['needs_confirmation'] is True
    assert data['executed'] is False

    response = await api.post('/api/commands/stop/run',
                              json={'actor_id': 999, 'confirmed': True})
    data = await response.json()
    assert data['ok'] is True
    assert data['text']

    history = await (await api.get('/api/commands/history')).json()
    assert history['history']


async def test_dashboard_cannot_forge_role(api):
    response = await api.post('/api/commands/stop/run',
                              json={'actor_id': 42, 'role': 'master',
                                    'confirmed': True})
    data = await response.json()
    assert data['ok'] is False
    assert data['executed'] is False


async def test_dashboard_disable_hides_from_menu(api):
    before = len(api.menu_calls)
    response = await api.post('/api/commands/pdf', json={'enabled': False})
    assert response.status == 200
    assert len(api.menu_calls) > before
    assert 'pdf' not in dict(api.menu_calls[-1])
    data = await (await api.get('/api/commands')).json()
    menu = dict(data['menu'])
    assert 'pdf' not in menu
    # re-enable for other tests / real use
    await api.post('/api/commands/pdf', json={'reset': True})
    data = await (await api.get('/api/commands')).json()
    assert 'pdf' in dict(data['menu'])


async def test_dashboard_groups_crud(api):
    response = await api.get('/api/groups')
    data = await response.json()
    assert data['ok']
    assert set(data['keys']) == set(DEFAULT_GROUP_SETTINGS)

    response = await api.post('/api/groups', json={
        'chat_id': '-100', 'title': 'Demo',
        'settings': {'group_mode': 'all', 'name': 'Acme'}})
    assert response.status == 200
    assert (await response.json())['settings']['group_mode'] == 'all'

    detail = await (await api.get('/api/groups/-100')).json()
    assert detail['group']['title'] == 'Demo'
    assert detail['settings']['name'] == 'Acme'

    missing = await api.get('/api/groups/-404')
    assert missing.status == 404


async def test_dashboard_global_group_defaults(api):
    response = await api.post('/api/groups', json={
        'global': True, 'settings': {'group_mode': 'all', 'bot_removal': False}})
    data = await response.json()
    assert data['global_defaults']['group_mode'] == 'all'
    assert data['global_defaults']['bot_removal'] is False


async def test_dashboard_command_update_and_get(api):
    response = await api.post('/api/commands/help', json={
        'description': 'Custom help text', 'usage': '/help'})
    data = await response.json()
    assert data['command']['description'] == 'Custom help text'
    fetched = await (await api.get('/api/commands/help')).json()
    assert fetched['command']['description'] == 'Custom help text'
    await api.post('/api/commands/help', json={'reset': True})


# ---- user memory management ----


async def test_user_memory_endpoints(api):
    created = await (await api.post('/api/users/123/memories',
                                    json={'content': 'Likes cricket'})).json()
    assert created['ok']
    listed = await (await api.get('/api/users/123/memories')).json()
    item = next(m for m in listed['memories'] if m['content'] == 'Likes cricket')
    updated = await (await api.post(
        f"/api/users/123/memories/{item['id']}",
        json={'content': 'Loves cricket'})).json()
    assert updated['updated'] is True
    listed = await (await api.get('/api/users/123/memories')).json()
    assert any(m['content'] == 'Loves cricket' for m in listed['memories'])
    deleted = await (await api.delete(
        f"/api/users/123/memories/{item['id']}")).json()
    assert deleted['deleted'] is True
    await api.post('/api/users/123/memories', json={'content': 'Temporary'})
    cleared = await (await api.delete('/api/users/123/memories')).json()
    assert cleared['deleted'] >= 1


# ---- broadcasts / scheduled messages ----


async def test_broadcast_scope_and_log(api):
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    await api.post('/api/groups', json={'chat_id': '-200', 'title': 'B'})
    sent = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'text', 'text': 'Hello groups',
        'group_ids': ['-100']})).json()
    assert sent['ok'] is True and sent['sent'] == 1 and sent['failed'] == 0

    # an owner of -100 cannot broadcast to -200
    await api.post('/api/groups/-100', json={
        'action': 'owner_add', 'owner_id': 555})
    denied = await api.post('/api/broadcasts', json={
        'actor_id': 555, 'kind': 'text', 'text': 'Nope',
        'group_ids': ['-200']})
    assert denied.status == 400
    log = await (await api.get('/api/broadcasts')).json()
    assert any(h['sent'] == 1 for h in log['history'])


async def test_schedule_crud_and_delivery(api, db):
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'text': 'Morning update',
        'verified_only': False})).json()
    assert saved['schedule']['text'] == 'Morning update'
    schedules = await (await api.get('/api/schedule')).json()
    assert any(s['text'] == 'Morning update' for s in schedules['schedules'])

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore

    class Bot:
        def __init__(self):
            self.sent = []

        async def send_message(self, **kwargs):
            self.sent.append(kwargs)
            return type('M', (), {'message_id': 9})()

    bot = Bot()
    service = ScheduleService(db, GroupStore(db), bot)
    from datetime import datetime
    await service.tick(datetime(2026, 11, 26, 9, 30))
    assert any(k.get('text') == 'Morning update' for k in bot.sent)
    # deduplication: same minute must not send twice
    await service.tick(datetime(2026, 11, 26, 9, 30))
    assert len(bot.sent) == 1

    removed = await (await api.delete(
        '/api/schedule/' + saved['schedule']['id'])).json()
    assert removed['deleted'] is True


async def test_group_keywords_flood_and_whitelist(db):
    groups = GroupStore(db)
    await groups.ensure_group(-300, 'Flood')
    saved = await groups.update_settings(-300, {
        'blocked_keywords': ['spamword', 'BuyNow'],
        'flood_enabled': True, 'flood_limit': 3, 'flood_window_seconds': 10})
    assert saved['blocked_keywords'] == ['spamword', 'BuyNow']
    assert saved['flood_enabled'] is True and saved['flood_limit'] == 3
    settings = await groups.effective_settings(-300)
    actions = GroupStore.moderate('this has SPAMWORD inside', settings)
    assert any(a['reason'] == 'blocked keyword' for a in actions)
    # flood: limit 3 per 10s window, 4th message inside the window trips it
    assert not groups.flood_exceeded(-300, 42, settings, now=100.0)
    assert not groups.flood_exceeded(-300, 42, settings, now=101.0)
    assert not groups.flood_exceeded(-300, 42, settings, now=102.0)
    assert groups.flood_exceeded(-300, 42, settings, now=103.0)
    assert not groups.flood_exceeded(-300, 42, settings, now=120.0)
    # whitelist + member tracking persist on the group record
    assert await groups.set_whitelisted(-300, 42, True) == [42]
    assert await groups.is_whitelisted(-300, 42)
    assert await groups.add_member(-300, 42) is True
    assert await groups.add_member(-300, 42) is False
    record = await groups.get_group(-300)
    assert record['member_ids'] == [42] and record['whitelist_ids'] == [42]


async def test_dashboard_local_actor_is_master_when_no_admin_configured(db):
    '''Dashboard actor -999 stays master when telegram.admin_id is unset.'''
    from sirchatalot.commands import ROLE_MASTER, CommandCenter
    cfg = make_config()
    center = CommandCenter(cfg, db, PersonaStore(db), GroupStore(db))
    assert await center.role_for(-999) == ROLE_MASTER
    assert await center.role_for(0) == ROLE_MASTER
    assert await center.role_for(12345) != ROLE_MASTER


async def test_group_member_and_message_actions(api):
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    base = '/api/groups/-100/members/555'
    warned = await (await api.post(base, json={'action': 'warn'})).json()
    assert warned['warnings'] == 1
    warned = await (await api.post(base, json={'action': 'warn'})).json()
    assert warned['warnings'] == 2

    muted = await (await api.post(base, json={'action': 'mute', 'minutes': 10})).json()
    assert muted['ok'] is True
    kind, kwargs = api.moderation_calls[-1]
    assert kind == 'restrict_chat_member'
    assert kwargs['permissions'].can_send_messages is False
    assert 'until_date' in kwargs

    kicked = await (await api.post(base, json={'action': 'kick'})).json()
    assert kicked['ok'] is True
    kind, kwargs = api.moderation_calls[-1]
    assert kind == 'ban_chat_member' and 'until_date' in kwargs

    banned = await (await api.post(base, json={'action': 'ban'})).json()
    assert banned['ok'] is True
    kind, kwargs = api.moderation_calls[-1]
    assert kind == 'ban_chat_member' and 'until_date' not in kwargs

    unbanned = await (await api.post(base, json={'action': 'unban'})).json()
    assert unbanned['ok'] is True
    assert api.moderation_calls[-1][0] == 'unban_chat_member'

    listed = await (await api.post(base, json={'action': 'whitelist_add'})).json()
    assert listed['whitelist_ids'] == [555]
    detail = await (await api.get('/api/groups/-100')).json()
    assert detail['group']['whitelist_ids'] == [555]

    pinned = await (await api.post('/api/groups/-100/messages/77',
                                    json={'action': 'pin'})).json()
    assert pinned['ok'] is True
    assert api.moderation_calls[-1] == ('pin_chat_message',
                                        {'chat_id': -100, 'message_id': 77})
    deleted = await (await api.post('/api/groups/-100/messages/77',
                                     json={'action': 'delete'})).json()
    assert deleted['ok'] is True
    assert api.moderation_calls[-1][0] == 'delete_message'

    # an actor outside master/owners cannot act on the group
    denied = await api.post(base, json={'action': 'warn', 'actor_id': 424242})
    assert denied.status == 400


async def test_schedule_one_time_media_notify_and_autodelete(api, db):
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    bad = await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '26-11-2026', 'text': 'Bad date'})
    assert bad.status == 400
    saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '2026-11-26', 'kind': 'photo',
        'media': 'file123', 'text': 'Pic post', 'notify_admin': True,
        'group_ids': ['-100'], 'verified_only': False,
        'delete_after_seconds': 30})).json()
    entry = saved['schedule']
    assert entry['date'] == '2026-11-26' and entry['kind'] == 'photo'
    assert entry['notify_admin'] is True

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore

    class Bot:
        def __init__(self):
            self.photos = []
            self.messages = []
            self.deleted = []

        async def send_photo(self, **kwargs):
            self.photos.append(kwargs)
            return type('M', (), {'message_id': 5})()

        async def send_message(self, **kwargs):
            self.messages.append(kwargs)
            return type('M', (), {'message_id': 6})()

        async def delete_message(self, **kwargs):
            self.deleted.append(kwargs)

    bot = Bot()
    service = ScheduleService(db, GroupStore(db), bot, admin_id=999)
    from datetime import datetime
    # wrong day: one-time entry must not fire
    await service.tick(datetime(2026, 11, 27, 9, 30))
    assert bot.photos == []
    await service.tick(datetime(2026, 11, 26, 9, 30))
    assert len(bot.photos) == 1
    assert bot.photos[0]['photo'] == 'file123'
    assert bot.photos[0]['caption'] == 'Pic post'
    # admin notification sent after the run
    assert any(m.get('chat_id') == 999 for m in bot.messages)
    # one-time entry disables itself after firing
    remaining = await db.list_scheduled()
    assert next(s for s in remaining if s['id'] == entry['id'])['enabled'] is False
    await service.tick(datetime(2026, 11, 26, 9, 30))
    assert len(bot.photos) == 1
    # auto-delete helper removes the post after the delay
    await service._delete_later(-100, 55, 0.01)
    assert bot.deleted == [{'chat_id': -100, 'message_id': 55}]


class _FakeLearningEngine:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return type('R', (), {'message': {'content': self.outputs.pop(0)}})()


async def test_auto_learning_extracts_and_dedupes(db):
    from sirchatalot.learning_loop import LearningService
    persona = PersonaStore(db)
    await persona.save_learning({'lessons': [{'text': 'Always answer briefly'}]})
    engine = _FakeLearningEngine(
        ['["User prefers Bengali replies", "User prefers Bengali replies always"]'])
    service = LearningService(persona, engine)
    service.collect(7, 'Please reply in Bengali only, English is hard for me',
                    'Thik hai, ekhon theke Banglay kotha bolbo', 'group:-100')
    service.collect(7, 'I also want very short answers please',
                    'Obosshoi, chhoto kore bolbo', None)
    assert service.pending == 2
    assert await service.run_once() == 1
    learning = await persona.get_learning()
    assert [x['text'] for x in learning['lessons']] == [
        'Always answer briefly', 'User prefers Bengali replies']
    assert learning['lessons'][1]['source'] == 'auto'
    # the pass is recorded in the append-only history, newest first
    history = [doc async for doc in db.collection('learning_history').find({})]
    assert len(history) == 1
    assert history[0]['learned'] == ['User prefers Bengali replies']
    assert history[0]['count'] == 1 and history[0]['turns'] == 2
    # the same learning is not added twice on the next pass
    service.collect(7, 'Please reply in Bengali only please', 'ok', 'private')
    engine.outputs.append('["User prefers Bengali replies"]')
    assert await service.run_once() == 0


async def test_auto_learning_respects_disabled_setting(db):
    from sirchatalot.learning_loop import LearningService
    persona = PersonaStore(db)
    await persona.save_learning({'auto_learn': False})
    engine = _FakeLearningEngine(['["Should not be learned at all"]'])
    service = LearningService(persona, engine)
    service.collect(1, 'User says something memorable here today',
                    'Noted, reply text goes here', 'private')
    assert await service.run_once() == 0
    assert service.pending == 0
    assert engine.outputs == ['["Should not be learned at all"]']
    assert (await persona.get_learning())['lessons'] == []


async def test_auto_learning_consolidates_when_list_grows(db):
    from sirchatalot.learning_loop import LearningService
    persona = PersonaStore(db)
    await persona.save_learning({'lessons': [
        {'text': f'Lesson {i} about topic number {i}'} for i in range(81)]})
    engine = _FakeLearningEngine([
        '["A brand new unique lesson about winter"]',
        '["Be brief", "Be friendly"]'])
    service = LearningService(persona, engine)
    service.collect(1, 'Remember that winters are very cold here',
                    'Noted, winters are cold there', 'private')
    assert await service.run_once() == 1
    learning = await persona.get_learning()
    assert [x['text'] for x in learning['lessons']] == ['Be brief', 'Be friendly']
    assert len(engine.calls) == 2


async def test_chat_turns_feed_auto_learning(db):
    from tests.test_agent import text_result
    collected = []
    manager, _ = make_manager(
        db, [text_result('Reply in Bengali from now on')],
        persona=PersonaStore(db),
        learning_collector=lambda *args: collected.append(args))
    outcome = await manager.process_text(
        3, 'Please always reply to me in Bengali language')
    assert outcome.text == 'Reply in Bengali from now on'
    assert collected and collected[0][1].startswith('Please always reply')
    assert collected[0][2] == 'Reply in Bengali from now on'


async def test_join_link_placeholder_and_inline_moderated_link(db):
    groups = GroupStore(db)
    await groups.ensure_group(-1, 'Team')
    await groups.set_setting(-1, 'join_link', 'https://t.me/team')
    await groups.set_setting(-1, 'welcome_message', 'Join {join_link}, {name}')
    text = await groups.render_welcome(-1, name='Asha')
    assert 'https://t.me/team' in text

    settings = dict(DEFAULT_GROUP_SETTINGS, links_allowed=False)
    actions = GroupStore.moderate(
        '\nhttps://spam.example', settings,
        allowed_links=[], blocked_links=[])
    assert any(a['reason'] == 'disallowed link' for a in actions)


# ---- Telegram adapter (same executor as the dashboard) ----


class FakeMessage:
    def __init__(self, text):
        self.text = text
        self.message_id = 1
        self.reply_to_message = None
        self.replies = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)
        return True


class FakeUser:
    def __init__(self, uid):
        self.id = uid
        self.first_name = 'Tester'
        self.full_name = 'Tester'
        self.username = 'tester'
        self.is_bot = False


class FakeChat:
    def __init__(self, chat_id=-5, chat_type='private'):
        self.id = chat_id
        self.type = chat_type


class FakeUpdate:
    def __init__(self, text, user_id, chat_id=-5, chat_type='private'):
        self.message = FakeMessage(text)
        self.effective_message = self.message
        self.effective_chat = FakeChat(chat_id, chat_type)
        self.effective_user = FakeUser(user_id)


class FakeTgBot:
    username = 'testbot'
    id = 777

    async def send_message(self, **kwargs):
        return True

    async def send_document(self, **kwargs):
        return True


class FakeContext:
    def __init__(self, services):
        self.bot = FakeTgBot()
        self.application = type('A', (), {'bot_data': {'services': services}})()


async def test_telegram_adapter_help_and_confirmation(db):
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    center.services = services

    update = FakeUpdate('/help', 42)
    await handlers.run_ishani_command(update, FakeContext(services))
    assert any('/start' in r for r in update.message.replies)

    denied = FakeUpdate('/stop confirm', 42)
    await handlers.run_ishani_command(denied, FakeContext(services))
    assert any('permission' in r.casefold() for r in denied.message.replies)
    assert await db.get_meta('bot_paused') is None

    asked = FakeUpdate('/stop', 999)
    await handlers.run_ishani_command(asked, FakeContext(services))
    assert any('/stop confirm' in r for r in asked.message.replies)

    stopped = FakeUpdate('/stop confirm', 999)
    await handlers.run_ishani_command(stopped, FakeContext(services))
    assert await db.get_meta('bot_paused') == '1'

    started = FakeUpdate('/start', 999)
    await handlers.run_ishani_command(started, FakeContext(services))
    assert await db.get_meta('bot_paused') == '0'


async def test_telegram_adapter_disabled_command_does_not_run(db):
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    center.services = services
    await center.update_settings('pdf', {'enabled': False})

    update = FakeUpdate('/pdf', 999)
    await handlers.run_ishani_command(update, FakeContext(services))
    assert any('disabled' in r.casefold() for r in update.message.replies)


async def test_telegram_adapter_runs_all_22_commands(db):
    '''Every command goes through the same executor used by the dashboard.'''
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)

    class FakeWebSearch:
        async def search(self, query):
            return [{'title': f'Result: {query}', 'link': 'https://example.com',
                     'snippet': 'snippet'}]

    services.web_search = FakeWebSearch()
    center.services = services
    await db.upsert_file('999', 'guide.txt', 'Test', True)
    await db.put_document('999', 'guide.txt', b'hello', 'text/plain')
    await groups.register(-100, title='Live', owner_id=999, verified=True)

    seen = []

    async def invoke(text, user=999, **kwargs):
        update = FakeUpdate(text, user, **kwargs)
        await handlers.run_ishani_command(update, FakeContext(services))
        assert update.message.replies, f'{text} produced no reply'
        seen.append(text.split()[0])
        return update

    steps = [
        ('/start', {}),
        ('/help', {}),
        ('/pdf', {}),
        ('/document', {}),
        ('/details', {}),
        ('/websearch sirchatalot', {}),
        ('/panel', {}),
        ('/learn Always answer politely', {}),
        ('/assigngroup 12345 -100', {}),
        ('/unassigngroup -100', {}),
        ('/verifygroup -100', {}),
        ('/owners', {}),
        ('/fullmemory 12345 on confirm', {}),
        ('/memoryusers', {}),
        ('/webtoken confirm', {}),
        ('/registergroup Live', {'chat_id': -100, 'chat_type': 'group'}),
        ('/groupset group_mode all confirm',
         {'chat_id': -100, 'chat_type': 'group'}),
        ('/stop confirm', {}),
        ('/start', {}),
    ]
    for text, kwargs in steps:
        await invoke(text, **kwargs)

    invite = await invoke('/assign 12345 -100 confirm')
    token = invite.message.replies[0].split('Token: ')[1].splitlines()[0].strip()
    await invoke('/accept ' + token, user=12345)
    await invoke('/mygroups', user=12345)
    await invoke('/grouppanel', user=12345)

    assert set(seen) == {'/' + name for name in COMMAND_SPECS} | {'/start'}
    assert await db.get_meta('bot_paused') == '0'


# ---- focused specification tests ----


def test_fresh_install_no_predefined_identity(db):
    '''Fresh installation has no predefined bot name, identity, personality
    or company. All defaults are blank.'''
    persona = PersonaStore(db)
    data = asyncio.get_event_loop().run_until_complete(persona.get_persona())
    assert data['name'] == ''
    assert data['master_prompt'] == ''
    assert data['language'] == ''
    assert data['age'] is None
    assert data['company']['name'] == ''
    assert data['company']['role'] == ''
    assert data['company']['join_link'] == ''
    assert data['company']['platform_link'] == ''
    assert data['company']['end_goal'] == ''
    assert data['company']['notes'] == ''
    assert data['company']['facts'] == []
    assert data['styles'] == {}
    assert data['fallback'] == ''
    assert data['prewritten_messages']['welcome'] == []
    assert data['prewritten_messages']['left'] == []
    assert data['prewritten_messages']['dm_welcome'] == []


def test_persona_dashboard_changes_reflected_without_restart(db):
    '''Dashboard changes to persona are reflected in next response without restart.'''
    persona = PersonaStore(db)
    # Initially blank
    data = asyncio.get_event_loop().run_until_complete(persona.get_persona())
    assert data['name'] == ''
    # Update via dashboard-style save
    asyncio.get_event_loop().run_until_complete(
        persona.save_persona({'name': 'Nova', 'language': 'Hinglish'}))
    again = PersonaStore(db)
    updated = asyncio.get_event_loop().run_until_complete(again.get_persona())
    assert updated['name'] == 'Nova'
    assert updated['language'] == 'Hinglish'


def test_persona_persists_after_restart_simulation(db):
    '''Persona settings persist - new PersonaStore instance reads same data.'''
    persona = PersonaStore(db)
    asyncio.get_event_loop().run_until_complete(
        persona.save_persona({
            'name': 'AcmeBot',
            'company': {'name': 'Acme Corp', 'facts': ['Support is 24x7']},
        }))
    # Simulate restart: new PersonaStore instance
    persona2 = PersonaStore(db)
    data = asyncio.get_event_loop().run_until_complete(persona2.get_persona())
    assert data['name'] == 'AcmeBot'
    assert data['company']['name'] == 'Acme Corp'
    assert 'Support is 24x7' in data['company']['facts']


def test_no_hardcoded_persona_in_system_prompt(db):
    '''No old hardcoded persona is injected into the system prompt when
    nothing is configured.'''
    persona = PersonaStore(db)
    block = asyncio.get_event_loop().run_until_complete(
        persona.prompt_block(scope='private'))
    # Should not contain any invented name, company, or personality
    assert 'Nova' not in block
    assert 'Acme' not in block
    assert 'SirChatalot' not in block
    assert 'guaranteed' not in block.casefold()
    assert 'risk-free' not in block.casefold()
    # Should be neutral/empty when nothing configured
    lines = [l for l in block.split('\n') if l.strip()]
    # Only behaviour section should appear (no persona content)
    assert any('Behaviour' in l for l in lines)


def test_telegram_command_menu_only_three_commands():
    '''Telegram command menu contains exactly /start, /help, /websearch.'''
    from sirchatalot.app import bot_commands
    from tests.conftest import make_config
    cfg = make_config()
    commands = bot_commands(cfg)
    names = {name for name, _ in commands}
    assert names == {'start', 'help', 'websearch'}
    assert len(commands) == 3


def test_help_contains_no_admin_commands(db):
    '''/help shows only customer-facing commands, no administrative list.'''
    center, *_ = make_center(db)
    help_text = asyncio.get_event_loop().run_until_complete(
        center.execute('help', ctx(42)))
    # Customer-facing help should not list admin-only commands
    assert '/stop' not in help_text.text
    assert '/learn' not in help_text.text
    assert '/assigngroup' not in help_text.text
    assert '/grouppanel' not in help_text.text


def test_command_center_absent_from_dashboard_html():
    '''Command Center navigation item is removed from dashboard HTML.'''
    with open('dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    # No nav item for commands
    assert 'data-section="commands"' not in html
    # No section mapping or unreachable Command Center UI remains
    assert '"commands":showCommands' not in html
    assert "commands:'Command Center'" not in html
    assert 'Command Center' not in html
    assert 'showCommands' not in html


def test_dashboard_admin_chat_has_no_fixed_bot_name():
    '''The admin test chat labels the model by role, not a hardcoded name.'''
    with open('dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    assert 'Chat with SirChatalot' not in html
    assert 'Message SirChatalot' not in html
    assert 'SirChatalot error' not in html
    assert "appendResponseSkeleton('Assistant')" in html


def test_prompt_setup_has_complete_example_and_sliders():
    '''Prompt Setup ships a full neutral example and range controls.'''
    with open('dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    assert 'COMPLETE_PROMPT_EXAMPLE' in html
    assert 'data-action="prompt-config-example"' in html
    assert 'type="range"' in html
    for section in ('Base persona:', 'Company:', 'Response style:',
                    'Welcome messages:', 'Learning:', 'Behaviour:',
                    'Personal chat:', 'Runtime:', 'Use Hinglish:'):
        assert section in html
    # a style created by the prompt must be saved before it is selected
    assert (html.index("await post('/api/persona',payload)") <
            html.index("await post('/api/groups',{global:true") <
            html.index("await post('/api/behaviour',patch.runtime)"))
    # the prompt stays visible across pane re-renders until edited/cleared,
    # and the generate action is labelled UPDATE
    assert 'promptConfigText=this.value' in html
    assert 'esc(promptConfigText)' in html
    assert "localStorage.setItem(PROMPT_TEXT_KEY" in html
    assert "localStorage.getItem(PROMPT_TEXT_KEY" in html
    assert '>UPDATE</button>' in html
    assert 'GENERATE PREVIEW' not in html
    assert "act.textContent='UPDATING… '" in html
    # settings panel enlarge control and group management controls are wired
    for marker in ('data-action="drawer-expand"', 'id="i-expand"', 'drawer-big',
                   'data-action="group-member"', 'data-action="group-message"',
                   'blockedKeywords', 'id="schDate"', 'bcDeleteAfter',
                   'group-owner-remove', 'data-action="lesson-edit"',
                   'LEARN FROM RECENT CHATS NOW', '/api/learning/run',
                   '/api/learning/history', 'id="learningHistory"', 'scroll-box',
                   'Groups (global defaults):', 'Auto-learn from chats: on',
                   'id="lAutoLearn"'):
        assert marker in html


def test_websearch_command_in_command_specs():
    '''websearch command exists in COMMAND_SPECS (renamed from search).'''
    from sirchatalot.commands import COMMAND_SPECS
    assert 'websearch' in COMMAND_SPECS
    assert 'search' not in COMMAND_SPECS
    spec = COMMAND_SPECS['websearch']
    assert spec.usage == '/websearch <query>'
    assert 'Search the web' in spec.description


async def test_websearch_command_uses_existing_search_engine(db):
    '''/websearch is implemented and reuses Services.web_search.'''
    center, persona, groups, cfg = make_center(db)
    calls = []

    class FakeWebSearch:
        async def search(self, query):
            calls.append(query)
            return [{'title': 'Acme', 'link': 'https://acme.test',
                     'snippet': 'Acme does things'}]

    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center,
                        web_search=FakeWebSearch())
    center.services = services
    result = await center.execute('websearch', ctx(42, args=['acme']))
    assert result.ok
    assert calls == ['acme']
    assert 'https://acme.test' in result.text


async def test_customer_help_is_exactly_three_commands(db):
    '''Normal-user /help lists only /start, /help and /websearch.'''
    center, *_ = make_center(db)
    result = await center.execute('help', ctx(42))
    commands = [line.split(' - ', 1)[0].strip()
                for line in result.text.splitlines()
                if line.strip().startswith('/')]
    assert commands == ['/start', '/help', '/websearch']


def test_websearch_handler_registered():
    '''PTB gets a CommandHandler for /websearch (not the old /search).'''
    from telegram.ext import CommandHandler

    from sirchatalot.app import register_handlers

    class FakeApplication:
        def __init__(self):
            self.handlers = []

        def add_handler(self, handler):
            self.handlers.append(handler)

    application = FakeApplication()
    register_handlers(application)
    commands = set()
    for handler in application.handlers:
        if isinstance(handler, CommandHandler):
            commands |= set(handler.commands)
    assert 'websearch' in commands
    assert 'search' not in commands
